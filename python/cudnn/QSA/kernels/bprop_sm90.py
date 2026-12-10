# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Hopper (SM90) QSA backward compute kernels using primitive WGMMA and TMA.

Shares the planning, sequence scan, bitmap, partition, index scan/fill, prep,
and finalize kernels of ``bprop_sm100`` through ``cudnn.QSA._backward``. Provides
three SM90 WGMMA/TMA compute kernels:

- ``qsa_bwd_sparse_query_sm90``: query-major sparse S / dP / dQ and pair records.
- ``qsa_bwd_sparse_key_sm90``: key-major sparse dK / dV from pair records.
- ``qsa_bwd_dense_sm90``: key-tile dense-prefix backward with optional ordered
  deterministic reduction (same ticket / turn-counter protocol as SM100).
"""

import hashlib
from pathlib import Path
from typing import NamedTuple

import cutlass
import cutlass.cute as cute
import cutlass.experimental.cuda as cuda
from cutlass.base_dsl.typing import Pointer
from cutlass.experimental import primitives as prims
from cuda.bindings import driver as cuda_driver

from cudnn.frost.tile_dsl.barrier import MBarrier, PipelineState, Producer, advance
from cudnn.frost.tile_dsl.swizzle import swizzle_xor_128b
from cudnn.frost.tile_dsl.wgmma import wgmma_m64nNk16_f32, wgmma_smem_desc

from ._sm90_ops import _cp_async_16_l2_256b, _select_f32, _select_i32
from .bprop_sm100 import (
    D,
    DP_G,
    DP_SYNC,
    F32,
    GQ,
    I32,
    L2_EVICT_FIRST,
    LOG2E,
    PART_W,
    POS,
    _active_key,
    _band_groups,
    _dq_reduce_row,
    _item_meta,
    _publish,
    _query_load_row,
    _rec_w,
    _rot,
    _tile_groups,
    _unit_ticket,
)

I64 = cutlass.Int64
FROST_SOURCE_DIGEST = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16]


@cute.jit
def _wait_above_gpu(ptr, value):
    # Spin with relaxed loads, then emit a side-effecting GPU acquire-release fence so LLVM cannot DCE the ordering.
    x = prims.load_ext(ptr, order=prims.MemOrder.RELAXED, scope=prims.MemScope.GPU)
    while x <= value:
        x = prims.load_ext(ptr, order=prims.MemOrder.RELAXED, scope=prims.MemScope.GPU)
    prims.fence_acq_rel(prims.MemScope.GPU)


@cute.jit
def _sanitize_smem_half(smem_ptr, count_i32: cutlass.Constexpr[int], tid, nthreads: cutlass.Constexpr[int], exp16: I32):
    """Zero nonfinite 16-bit elements (Inf/NaN) in SMEM so masked dS=0 * K never produces NaN in dQ."""
    for it in cutlass.range_constexpr(count_i32 // (nthreads * 4)):
        off = (it * nthreads + tid) * 4
        w4 = (smem_ptr + off).load(count=4, alignment=16)
        out_w = []
        changed = I32(0)
        for e in cutlass.range_constexpr(4):
            w = w4[e]
            if (w & exp16) == exp16:
                w = w & I32(-65536)
                changed = I32(1)
            if (w & (exp16 << 16)) == (exp16 << 16):
                w = w & I32(0xFFFF)
                changed = I32(1)
            out_w.append(w)
        if changed != 0:
            (smem_ptr + off).store(cutlass.Vector.from_elements(out_w, I32), alignment=16)


# Sparse query-major backward

SQ_BLOCKS_PER_CHUNK = 16
SQ_KEYS_PER_CHUNK = SQ_BLOCKS_PER_CHUNK * 4
SQ_STAGES = 2
SQ_WG = 128
SQ_THREADS = 256


class _SqBars(NamedTuple):
    kv_full: MBarrier
    kv_empty: MBarrier


def _sq_bars():
    def alloc(n):
        return cutlass.Array(cutlass.Int64, n, alignment=16, space=cutlass.AddressSpace.smem)

    return _SqBars(
        # Each producer thread contributes one arrival for cp.async completion and one to publish the block metadata.
        MBarrier(alloc(SQ_STAGES), stages=SQ_STAGES, init_count=2 * SQ_WG, producer=Producer.THREAD, try_wait=True),
        MBarrier(alloc(SQ_STAGES), stages=SQ_STAGES, init_count=SQ_WG, producer=Producer.THREAD, try_wait=True),
    )


@cute.kernel
def qsa_bwd_sparse_query_sm90(
    q: cute.Tensor,
    k: cute.Tensor,
    v: cute.Tensor,
    do: cute.Tensor,
    lse: cute.Tensor,
    delta: cute.Tensor,
    dq_acc: cute.Tensor,
    sparse_blocks: cute.Tensor,
    sparse_pass_offsets: cute.Tensor,
    sparse_block_slots: cute.Tensor,
    pair_records: cute.Tensor,
    sparse_queries: cute.Tensor,
    lo: cute.Tensor,
    hi: cute.Tensor,
    window_count: cute.Tensor,
    nctas: I32,
    NP: I32,
    scale: F32,
    HKV: cutlass.Constexpr[int],
    GH: cutlass.Constexpr[int],
    DTYPE: cutlass.Constexpr,
):
    HQ = GH * HKV
    REC_W = _rec_w(HKV)
    EXP16 = I32(0x7F80 if cutlass.const_expr(DTYPE == cutlass.BFloat16) else 0x7C00)
    nsq = window_count.iterator.raw_ptr().load()
    if nsq > 0:
        tid = cute.arch.thread_idx()[0]
        bid = cute.arch.block_idx()[0]
        wg = cute.arch.make_warp_uniform(tid // SQ_WG)
        ltid = tid % SQ_WG
        lwarp = cute.arch.make_warp_uniform(ltid // 32)
        lane = ltid % 32

        q_smem = cutlass.Array(DTYPE, 16 * D, alignment=1024, space=cutlass.AddressSpace.smem)
        do_smem = cutlass.Array(DTYPE, 16 * D, alignment=1024, space=cutlass.AddressSpace.smem)
        k_smem = cutlass.Array(DTYPE, SQ_STAGES * SQ_KEYS_PER_CHUNK * D, alignment=1024, space=cutlass.AddressSpace.smem)
        v_smem = cutlass.Array(DTYPE, SQ_STAGES * SQ_KEYS_PER_CHUNK * D, alignment=1024, space=cutlass.AddressSpace.smem)
        ds_smem = cutlass.Array(DTYPE, 16 * SQ_KEYS_PER_CHUNK, alignment=1024, space=cutlass.AddressSpace.smem)
        blk_tok_smem = cutlass.Array(I32, SQ_STAGES * SQ_BLOCKS_PER_CHUNK, alignment=16, space=cutlass.AddressSpace.smem)
        blk_slot_smem = cutlass.Array(I32, SQ_STAGES * SQ_BLOCKS_PER_CHUNK, alignment=16, space=cutlass.AddressSpace.smem)
        bars = _sq_bars()

        if tid == 0:
            for st in cutlass.range_constexpr(SQ_STAGES):
                bars.kv_full[st].init()
                bars.kv_empty[st].init()
        prims.fence_mbarrier_init()
        prims.barrier_cta_sync(0, thread_count=SQ_THREADS)

        q_ptr = q.iterator.raw_ptr()
        do_ptr = do.iterator.raw_ptr()
        k_ptr = k.iterator.raw_ptr()
        v_ptr = v.iterator.raw_ptr()
        delta_ptr = delta.iterator.raw_ptr()
        dq_acc_ptr = dq_acc.iterator.raw_ptr()
        sparse_blocks_ptr = sparse_blocks.iterator.raw_ptr()
        sparse_pass_offsets_ptr = sparse_pass_offsets.iterator.raw_ptr()
        sparse_block_slots_ptr = sparse_block_slots.iterator.raw_ptr()
        pair_records_ptr = pair_records.iterator.raw_ptr()
        sparse_queries_ptr = sparse_queries.iterator.raw_ptr()
        lo_ptr = lo.iterator.raw_ptr()
        hi_ptr = hi.iterator.raw_ptr()
        T_k = I32(k.shape[0])

        zero8 = cutlass.Vector.from_elements((DTYPE(0),) * 8, DTYPE)
        zeros8 = cutlass.Vector.from_elements((F32(0.0),) * 8, F32)
        c_s = scale * F32(LOG2E)
        row_lo = 16 * lwarp + lane // 4
        row_hi = row_lo + 8
        c_quad = 2 * (lane % 4)

        state = PipelineState.start(phase=1 if wg == 0 else 0)
        for pp in cutlass.range(NP, unroll=1):
            for j in cutlass.range(bid, nsq, nctas, unroll=1):
                o0, nblk = _item_meta(sparse_pass_offsets_ptr, j, pp)
                if nblk > 0:
                    qrow = (sparse_queries_ptr + j).load()
                    qlo_val = (lo_ptr + qrow).load()
                    qhi_val = (hi_ptr + qrow).load()
                    nchunks = (nblk + (SQ_BLOCKS_PER_CHUNK - 1)) // SQ_BLOCKS_PER_CHUNK

                    for hk in cutlass.range_constexpr(HKV):
                        prims.barrier_cta_sync(0, thread_count=SQ_THREADS)
                        for step in cutlass.range_constexpr(16 * D // (SQ_THREADS * 8)):
                            idx = step * SQ_THREADS + tid
                            row = idx // 32
                            col = (idx % 32) * 8
                            slab = col // 64
                            c64 = col % 64
                            dst = slab * (16 * 64) + row * 64 + swizzle_xor_128b(row, c64)
                            vq = zero8
                            vdo = zero8
                            if row < GH:
                                src_off = (I64(qrow) * HQ + hk * GH + row) * D + col
                                vq = (q_ptr + src_off).load(count=8, alignment=16)
                                vdo = (do_ptr + src_off).load(count=8, alignment=16)
                            (q_smem.data_ptr() + dst).store(vq, alignment=16)
                            (do_smem.data_ptr() + dst).store(vdo, alignment=16)
                        prims.fence_proxy(prims.Proxy.ASYNC_SHARED, space=prims.SharedSpace.shared_cta)
                        prims.barrier_cta_sync(0, thread_count=SQ_THREADS)

                        if wg == 0:
                            row_group = ltid // 8
                            col_chunk = ltid % 8
                            for c in cutlass.range(nchunks, unroll=1):
                                bars.kv_empty[state.idx].wait(state.phase)
                                k_stage_smem = k_smem.subview(state.idx * SQ_KEYS_PER_CHUNK * D)
                                v_stage_smem = v_smem.subview(state.idx * SQ_KEYS_PER_CHUNK * D)
                                tok_stage_smem = blk_tok_smem.subview(state.idx * SQ_BLOCKS_PER_CHUNK)
                                slt_stage_smem = blk_slot_smem.subview(state.idx * SQ_BLOCKS_PER_CHUNK)
                                m_idx = c * SQ_BLOCKS_PER_CHUNK + row_group
                                btok = I32(-1)
                                bslt = I32(-1)
                                if m_idx < nblk:
                                    btok = (sparse_blocks_ptr + (j * PART_W + o0 + m_idx)).load()
                                    bslt = (sparse_block_slots_ptr + (j * PART_W + o0 + m_idx)).load()
                                if col_chunk == 0:
                                    tok_stage_smem[row_group] = btok
                                    slt_stage_smem[row_group] = bslt
                                for t_in in cutlass.range_constexpr(4):
                                    r = row_group * 4 + t_in
                                    tok = btok + t_in
                                    live = (btok >= 0) & (tok >= qlo_val) & (tok <= qhi_val) & (tok < T_k)
                                    copy_bytes = _select_i32(live, 16, 0)
                                    safe_tok = _select_i32(live, tok, 0)
                                    row_base = (I64(safe_tok) * HKV + hk) * D
                                    swz_col = swizzle_xor_128b(r, col_chunk * 8)
                                    for slab in cutlass.range_constexpr(4):
                                        src_off = row_base + slab * 64 + col_chunk * 8
                                        dst_off = slab * (SQ_KEYS_PER_CHUNK * 64) + r * 64 + swz_col
                                        _cp_async_16_l2_256b(k_stage_smem.subview(dst_off), k_ptr + src_off, copy_bytes)
                                        _cp_async_16_l2_256b(v_stage_smem.subview(dst_off), v_ptr + src_off, copy_bytes)
                                prims.cp_async_mbarrier_arrive(bars.kv_full[state.idx].smem_ptr, noinc=True)
                                bars.kv_full[state.idx].arrive()
                                state = advance(state, SQ_STAGES)
                        else:
                            q_desc = wgmma_smem_desc(q_smem, leading_byte_offset=16, stride_byte_offset=1024)
                            do_desc = wgmma_smem_desc(do_smem, leading_byte_offset=16, stride_byte_offset=1024)
                            ds_desc = wgmma_smem_desc(ds_smem, leading_byte_offset=16, stride_byte_offset=1024)

                            lse_vals = []
                            del_vals = []
                            for h_slot in cutlass.range_constexpr(4):
                                head_col = c_quad + (h_slot % 2) + 8 * (h_slot // 2)
                                lv = F32.inf
                                dv = F32(0.0)
                                if head_col < GH:
                                    lv = F32(lse[(I64(hk * GH + head_col), I64(qrow))])
                                    dv = (delta_ptr + (qrow * HQ + hk * GH + head_col)).load()
                                lse_vals.append(lv)
                                del_vals.append(dv)

                            dq0 = cutlass.Array(F32, 8, alignment=16)
                            dq1 = cutlass.Array(F32, 8, alignment=16)
                            dq2 = cutlass.Array(F32, 8, alignment=16)
                            dq3 = cutlass.Array(F32, 8, alignment=16)
                            dq0.store(zeros8)
                            dq1.store(zeros8)
                            dq2.store(zeros8)
                            dq3.store(zeros8)

                            for _ in cutlass.range(nchunks, unroll=1):
                                bars.kv_full[state.idx].wait(state.phase)
                                k_stage_smem = k_smem.subview(state.idx * SQ_KEYS_PER_CHUNK * D)
                                v_stage_smem = v_smem.subview(state.idx * SQ_KEYS_PER_CHUNK * D)
                                tok_stage_smem = blk_tok_smem.subview(state.idx * SQ_BLOCKS_PER_CHUNK)
                                slt_stage_smem = blk_slot_smem.subview(state.idx * SQ_BLOCKS_PER_CHUNK)

                                k_desc = wgmma_smem_desc(k_stage_smem, leading_byte_offset=16, stride_byte_offset=1024)
                                v_desc = wgmma_smem_desc(v_stage_smem, leading_byte_offset=16, stride_byte_offset=1024)

                                cs = zeros8
                                cdp = zeros8
                                prims.wgmma_fence_aligned()
                                for kk in cutlass.range_constexpr(D // 16):
                                    k_off = (kk // 4) * 512 + (kk % 4) * 2
                                    q_off = (kk // 4) * 128 + (kk % 4) * 2
                                    cs = wgmma_m64nNk16_f32(cs, k_desc + k_off, q_desc + q_off, DTYPE, accumulate=kk != 0)
                                    cdp = wgmma_m64nNk16_f32(cdp, v_desc + k_off, do_desc + q_off, DTYPE, accumulate=kk != 0)
                                prims.wgmma_commit_group_sync_aligned()
                                prims.wgmma_wait_group_sync_aligned(0)

                                k_stage_i32_ptr = Pointer(k_stage_smem.data_ptr(), dtype=I32)
                                _sanitize_smem_half(k_stage_i32_ptr, SQ_KEYS_PER_CHUNK * D // 2, ltid, SQ_WG, EXP16)

                                b_lo = row_lo // 4
                                t_lo = row_lo & 3
                                b_hi = row_hi // 4
                                t_hi = row_hi & 3
                                btok_lo = tok_stage_smem[b_lo]
                                btok_hi = tok_stage_smem[b_hi]
                                tok_lo = btok_lo + t_lo
                                tok_hi = btok_hi + t_hi
                                ok_lo = (btok_lo >= 0) & (tok_lo >= qlo_val) & (tok_lo <= qhi_val) & (tok_lo < T_k)
                                ok_hi = (btok_hi >= 0) & (tok_hi >= qlo_val) & (tok_hi <= qhi_val) & (tok_hi < T_k)
                                slt_lo = slt_stage_smem[b_lo]
                                slt_hi = slt_stage_smem[b_hi]

                                for h_slot in cutlass.range_constexpr(4):
                                    head_col = c_quad + (h_slot % 2) + 8 * (h_slot // 2)
                                    i_lo = (h_slot // 2) * 4 + (h_slot % 2)
                                    i_hi = i_lo + 2
                                    lv = lse_vals[h_slot]
                                    dv = del_vals[h_slot]
                                    h_ok = head_col < GH

                                    prob_lo = F32(0.0)
                                    ds_lo = F32(0.0)
                                    if ok_lo & h_ok:
                                        prob_lo = cute.math.exp2(cs[i_lo] * c_s - lv * F32(LOG2E), fastmath=True)
                                        ds_lo = prob_lo * (cdp[i_lo] - dv) * scale
                                    prob_hi = F32(0.0)
                                    ds_hi = F32(0.0)
                                    if ok_hi & h_ok:
                                        prob_hi = cute.math.exp2(cs[i_hi] * c_s - lv * F32(LOG2E), fastmath=True)
                                        ds_hi = prob_hi * (cdp[i_hi] - dv) * scale

                                    ds_smem[head_col * SQ_KEYS_PER_CHUNK + swizzle_xor_128b(head_col, row_lo)] = ds_lo.to(DTYPE)
                                    ds_smem[head_col * SQ_KEYS_PER_CHUNK + swizzle_xor_128b(head_col, row_hi)] = ds_hi.to(DTYPE)

                                    if cutlass.const_expr(True):
                                        rec_p_ptr = Pointer(pair_records_ptr, dtype=DTYPE)
                                        if head_col < GQ:
                                            if slt_lo >= 0:
                                                elem_off = I64(slt_lo) * (REC_W * 2) + (t_lo * (HKV * GQ) + hk * GQ + head_col)
                                                (rec_p_ptr + elem_off).store(prob_lo.to(DTYPE))
                                                (rec_p_ptr + elem_off + REC_W).store(ds_lo.to(DTYPE))
                                            if slt_hi >= 0:
                                                elem_off = I64(slt_hi) * (REC_W * 2) + (t_hi * (HKV * GQ) + hk * GQ + head_col)
                                                (rec_p_ptr + elem_off).store(prob_hi.to(DTYPE))
                                                (rec_p_ptr + elem_off + REC_W).store(ds_hi.to(DTYPE))

                                prims.fence_proxy(prims.Proxy.ASYNC_SHARED, space=prims.SharedSpace.shared_cta)
                                prims.barrier_cta_sync(1, thread_count=SQ_WG)

                                v0 = dq0.load(0, 8)
                                v1 = dq1.load(0, 8)
                                v2 = dq2.load(0, 8)
                                v3 = dq3.load(0, 8)
                                prims.wgmma_fence_aligned()
                                for s in cutlass.range_constexpr(4):
                                    kt_desc = wgmma_smem_desc(
                                        k_stage_smem.subview(s * SQ_KEYS_PER_CHUNK * 64),
                                        leading_byte_offset=SQ_KEYS_PER_CHUNK * 128,
                                        stride_byte_offset=1024,
                                    )
                                    for kk in cutlass.range_constexpr(SQ_KEYS_PER_CHUNK // 16):
                                        if cutlass.const_expr(s == 0):
                                            v0 = wgmma_m64nNk16_f32(v0, kt_desc + 128 * kk, ds_desc + 2 * kk, DTYPE, transpose_a=True, accumulate=True)
                                        elif cutlass.const_expr(s == 1):
                                            v1 = wgmma_m64nNk16_f32(v1, kt_desc + 128 * kk, ds_desc + 2 * kk, DTYPE, transpose_a=True, accumulate=True)
                                        elif cutlass.const_expr(s == 2):
                                            v2 = wgmma_m64nNk16_f32(v2, kt_desc + 128 * kk, ds_desc + 2 * kk, DTYPE, transpose_a=True, accumulate=True)
                                        else:
                                            v3 = wgmma_m64nNk16_f32(v3, kt_desc + 128 * kk, ds_desc + 2 * kk, DTYPE, transpose_a=True, accumulate=True)
                                prims.wgmma_commit_group_sync_aligned()
                                prims.wgmma_wait_group_sync_aligned(0)
                                dq0.store(v0)
                                dq1.store(v1)
                                dq2.store(v2)
                                dq3.store(v3)

                                bars.kv_empty[state.idx].arrive()
                                state = advance(state, SQ_STAGES)

                            if (sparse_pass_offsets_ptr + (j * POS + NP)).load() > 0:
                                for s in cutlass.range_constexpr(4):
                                    acc_s = (
                                        dq0.load(0, 8)
                                        if cutlass.const_expr(s == 0)
                                        else (
                                            dq1.load(0, 8) if cutlass.const_expr(s == 1) else (dq2.load(0, 8) if cutlass.const_expr(s == 2) else dq3.load(0, 8))
                                        )
                                    )
                                    dim_lo = s * 64 + row_lo
                                    dim_hi = s * 64 + row_hi
                                    for h_slot in cutlass.range_constexpr(4):
                                        head_col = c_quad + (h_slot % 2) + 8 * (h_slot // 2)
                                        if head_col < GH:
                                            i_lo = (h_slot // 2) * 4 + (h_slot % 2)
                                            i_hi = i_lo + 2
                                            gh = hk * GH + head_col
                                            base_dq = dq_acc_ptr + (I64(qrow) * HQ + gh) * D
                                            if o0 == 0:
                                                (base_dq + dim_lo).store(acc_s[i_lo])
                                                (base_dq + dim_hi).store(acc_s[i_hi])
                                            else:
                                                prims.red(
                                                    prims.ReductionOp.ADD,
                                                    prims.ReductionType.F32,
                                                    base_dq + dim_lo,
                                                    acc_s[i_lo],
                                                    mem_order=prims.MemOrder.RELAXED,
                                                    mem_scope=prims.MemScope.GPU,
                                                    cache_hint=I64(L2_EVICT_FIRST),
                                                )
                                                prims.red(
                                                    prims.ReductionOp.ADD,
                                                    prims.ReductionType.F32,
                                                    base_dq + dim_hi,
                                                    acc_s[i_hi],
                                                    mem_order=prims.MemOrder.RELAXED,
                                                    mem_scope=prims.MemScope.GPU,
                                                    cache_hint=I64(L2_EVICT_FIRST),
                                                )


qsa_bwd_sparse_query_sm90.set_name_prefix("cudnn", remove_cutlass_symbol=True)


@cute.jit
def _sparse_query_host(
    q: cute.Tensor,
    k: cute.Tensor,
    v: cute.Tensor,
    do: cute.Tensor,
    lse: cute.Tensor,
    delta: cute.Tensor,
    dq_acc: cute.Tensor,
    sparse_blocks: cute.Tensor,
    sparse_pass_offsets: cute.Tensor,
    sparse_block_slots: cute.Tensor,
    pair_records: cute.Tensor,
    sparse_queries: cute.Tensor,
    lo: cute.Tensor,
    hi: cute.Tensor,
    sparse_count: cute.Tensor,
    nctas: I32,
    NP: I32,
    scale: F32,
    HKV: cutlass.Constexpr[int],
    GH: cutlass.Constexpr[int],
    stream: cuda_driver.CUstream,
):
    qsa_bwd_sparse_query_sm90(
        q,
        k,
        v,
        do,
        lse,
        delta,
        dq_acc,
        sparse_blocks,
        sparse_pass_offsets,
        sparse_block_slots,
        pair_records,
        sparse_queries,
        lo,
        hi,
        sparse_count,
        nctas,
        NP,
        scale,
        HKV,
        GH,
        q.element_type,
    ).launch(grid=(nctas, 1, 1), block=(SQ_THREADS, 1, 1), stream=stream)


# Sparse key-major backward

SK_QPS = 4
SK_KROWS = SK_QPS * 16
SK_STAGES = 2
SK_WG = 128
SK_THREADS = 256


class _SkBars(NamedTuple):
    full: MBarrier
    empty: MBarrier


def _sk_bars():
    def alloc(n):
        return cutlass.Array(cutlass.Int64, n, alignment=16, space=cutlass.AddressSpace.smem)

    return _SkBars(
        # Each producer thread contributes one arrival for cp.async completion and one to publish the P/dS stage.
        MBarrier(alloc(SK_STAGES), stages=SK_STAGES, init_count=2 * SK_WG, producer=Producer.THREAD, try_wait=True),
        MBarrier(alloc(SK_STAGES), stages=SK_STAGES, init_count=SK_WG, producer=Producer.THREAD, try_wait=True),
    )


@cute.jit
def _accumulate_sparse_quad(dst_ptr, off0, off1, dim_lo, dim_hi, vals):
    prims.red(prims.ReductionOp.ADD, prims.ReductionType.F32, dst_ptr + off0 + dim_lo, vals[0], mem_order=prims.MemOrder.RELAXED, mem_scope=prims.MemScope.GPU)
    prims.red(prims.ReductionOp.ADD, prims.ReductionType.F32, dst_ptr + off1 + dim_lo, vals[1], mem_order=prims.MemOrder.RELAXED, mem_scope=prims.MemScope.GPU)
    prims.red(prims.ReductionOp.ADD, prims.ReductionType.F32, dst_ptr + off0 + dim_hi, vals[2], mem_order=prims.MemOrder.RELAXED, mem_scope=prims.MemScope.GPU)
    prims.red(prims.ReductionOp.ADD, prims.ReductionType.F32, dst_ptr + off1 + dim_hi, vals[3], mem_order=prims.MemOrder.RELAXED, mem_scope=prims.MemScope.GPU)


@cute.kernel
def qsa_bwd_sparse_key_sm90(
    q: cute.Tensor,
    do: cute.Tensor,
    pair_records: cute.Tensor,
    key_slot_offsets: cute.Tensor,
    key_pair_counts: cute.Tensor,
    slot_queries: cute.Tensor,
    dk_acc: cute.Tensor,
    dv_acc: cute.Tensor,
    active_keys: cute.Tensor,
    active_count: cute.Tensor,
    KR: I32,
    SK: cutlass.Constexpr[int],
    HKV: cutlass.Constexpr[int],
    GH: cutlass.Constexpr[int],
    DTYPE: cutlass.Constexpr,
):
    HQ = GH * HKV
    REC_W = _rec_w(HKV)
    n0 = active_count.iterator.raw_ptr().load()
    Ktot = n0 + (active_count.iterator.raw_ptr() + 1).load()
    if Ktot > 0:
        tid = cute.arch.thread_idx()[0]
        bid = cute.arch.block_idx()[0]
        nctas = cute.arch.grid_dim()[0]
        wg = cute.arch.make_warp_uniform(tid // SK_WG)
        ltid = tid % SK_WG
        lwarp = cute.arch.make_warp_uniform(ltid // 32)
        lane = ltid % 32

        q_smem = cutlass.Array(DTYPE, SK_STAGES * SK_KROWS * D, alignment=1024, space=cutlass.AddressSpace.smem)
        do_smem = cutlass.Array(DTYPE, SK_STAGES * SK_KROWS * D, alignment=1024, space=cutlass.AddressSpace.smem)
        p_smem = cutlass.Array(DTYPE, SK_STAGES * 8 * SK_KROWS, alignment=1024, space=cutlass.AddressSpace.smem)
        ds_smem = cutlass.Array(DTYPE, SK_STAGES * 8 * SK_KROWS, alignment=1024, space=cutlass.AddressSpace.smem)
        bars = _sk_bars()

        if tid == 0:
            for st in cutlass.range_constexpr(SK_STAGES):
                bars.full[st].init()
                bars.empty[st].init()
        prims.fence_mbarrier_init()
        prims.barrier_cta_sync(0, thread_count=SK_THREADS)

        q_ptr = q.iterator.raw_ptr()
        do_ptr = do.iterator.raw_ptr()
        pair_records_ptr = Pointer(pair_records.iterator.raw_ptr(), dtype=DTYPE)
        key_slot_offsets_ptr = key_slot_offsets.iterator.raw_ptr()
        key_pair_counts_ptr = key_pair_counts.iterator.raw_ptr()
        slot_queries_ptr = slot_queries.iterator.raw_ptr()
        dk_acc_ptr = dk_acc.iterator.raw_ptr()
        dv_acc_ptr = dv_acc.iterator.raw_ptr()
        active_keys_ptr = active_keys.iterator.raw_ptr()

        zeros4 = cutlass.Vector.from_elements((F32(0.0),) * 4, F32)
        row_lo = 16 * lwarp + lane // 4
        row_hi = row_lo + 8
        col_lo = 2 * (lane % 4)
        col_hi = col_lo + 1

        state = PipelineState.start(phase=1 if wg == 0 else 0)
        for i in cutlass.range(bid, Ktot, nctas, unroll=1):
            w = _active_key(active_keys_ptr, n0, KR, i)
            n = (key_pair_counts_ptr + w).load()
            if n > 0:
                base_slot = (key_slot_offsets_ptr + w).load()
                tok = w % KR
                nst = (n + (SK_QPS - 1)) // SK_QPS
                for hk in cutlass.range_constexpr(HKV):
                    if wg == 0:
                        row_group = ltid // 8
                        col_chunk = ltid % 8
                        for si in cutlass.range(nst, unroll=1):
                            bars.empty[state.idx].wait(state.phase)
                            q_stage_smem = q_smem.subview(state.idx * SK_KROWS * D)
                            do_stage_smem = do_smem.subview(state.idx * SK_KROWS * D)
                            p_stage_smem = p_smem.subview(state.idx * 8 * SK_KROWS)
                            ds_stage_smem = ds_smem.subview(state.idx * 8 * SK_KROWS)

                            for jq in cutlass.range_constexpr(SK_QPS):
                                slot_idx = si * SK_QPS + jq
                                valid_q = slot_idx < n
                                qrow = I32(0)
                                if valid_q:
                                    qrow = (slot_queries_ptr + (base_slot + slot_idx)).load()
                                r = jq * 16 + row_group
                                live = valid_q & (row_group < GH)
                                copy_bytes = _select_i32(live, 16, 0)
                                src_row = (I64(qrow) * HQ + hk * GH + _select_i32(live, row_group, 0)) * D
                                swz_col = swizzle_xor_128b(r, col_chunk * 8)
                                for slab in cutlass.range_constexpr(4):
                                    src_off = src_row + slab * 64 + col_chunk * 8
                                    dst_off = slab * (SK_KROWS * 64) + r * 64 + swz_col
                                    _cp_async_16_l2_256b(q_stage_smem.subview(dst_off), q_ptr + src_off, copy_bytes)
                                    _cp_async_16_l2_256b(do_stage_smem.subview(dst_off), do_ptr + src_off, copy_bytes)
                                p_val = DTYPE(0)
                                ds_val = DTYPE(0)
                                if live & (col_chunk < 4):
                                    rec_off = I64(base_slot + slot_idx) * (REC_W * 2) + (col_chunk * (HKV * GQ) + hk * GQ + row_group)
                                    p_val = (pair_records_ptr + rec_off).load()
                                    ds_val = (pair_records_ptr + rec_off + REC_W).load()
                                p_stage_smem[col_chunk * SK_KROWS + swizzle_xor_128b(col_chunk, r)] = p_val
                                ds_stage_smem[col_chunk * SK_KROWS + swizzle_xor_128b(col_chunk, r)] = ds_val

                            prims.fence_proxy(prims.Proxy.ASYNC_SHARED, space=prims.SharedSpace.shared_cta)
                            prims.cp_async_mbarrier_arrive(bars.full[state.idx].smem_ptr, noinc=True)
                            bars.full[state.idx].arrive()
                            state = advance(state, SK_STAGES)
                    else:
                        dv0 = cutlass.Array(F32, 4, alignment=16)
                        dv1 = cutlass.Array(F32, 4, alignment=16)
                        dv2 = cutlass.Array(F32, 4, alignment=16)
                        dv3 = cutlass.Array(F32, 4, alignment=16)
                        dk0 = cutlass.Array(F32, 4, alignment=16)
                        dk1 = cutlass.Array(F32, 4, alignment=16)
                        dk2 = cutlass.Array(F32, 4, alignment=16)
                        dk3 = cutlass.Array(F32, 4, alignment=16)
                        dv0.store(zeros4)
                        dv1.store(zeros4)
                        dv2.store(zeros4)
                        dv3.store(zeros4)
                        dk0.store(zeros4)
                        dk1.store(zeros4)
                        dk2.store(zeros4)
                        dk3.store(zeros4)

                        for _ in cutlass.range(nst, unroll=1):
                            bars.full[state.idx].wait(state.phase)
                            q_stage_smem = q_smem.subview(state.idx * SK_KROWS * D)
                            do_stage_smem = do_smem.subview(state.idx * SK_KROWS * D)
                            p_stage_smem = p_smem.subview(state.idx * 8 * SK_KROWS)
                            ds_stage_smem = ds_smem.subview(state.idx * 8 * SK_KROWS)

                            p_desc = wgmma_smem_desc(p_stage_smem, leading_byte_offset=16, stride_byte_offset=1024)
                            ds_desc = wgmma_smem_desc(ds_stage_smem, leading_byte_offset=16, stride_byte_offset=1024)

                            v0, v1, v2, v3 = dv0.load(0, 4), dv1.load(0, 4), dv2.load(0, 4), dv3.load(0, 4)
                            k0, k1, k2, k3 = dk0.load(0, 4), dk1.load(0, 4), dk2.load(0, 4), dk3.load(0, 4)
                            prims.wgmma_fence_aligned()
                            for s in cutlass.range_constexpr(4):
                                dot_desc = wgmma_smem_desc(
                                    do_stage_smem.subview(s * SK_KROWS * 64), leading_byte_offset=SK_KROWS * 128, stride_byte_offset=1024
                                )
                                qt_desc = wgmma_smem_desc(q_stage_smem.subview(s * SK_KROWS * 64), leading_byte_offset=SK_KROWS * 128, stride_byte_offset=1024)
                                for kk in cutlass.range_constexpr(SK_KROWS // 16):
                                    if cutlass.const_expr(s == 0):
                                        v0 = wgmma_m64nNk16_f32(v0, dot_desc + 128 * kk, p_desc + 2 * kk, DTYPE, transpose_a=True, accumulate=True)
                                        k0 = wgmma_m64nNk16_f32(k0, qt_desc + 128 * kk, ds_desc + 2 * kk, DTYPE, transpose_a=True, accumulate=True)
                                    elif cutlass.const_expr(s == 1):
                                        v1 = wgmma_m64nNk16_f32(v1, dot_desc + 128 * kk, p_desc + 2 * kk, DTYPE, transpose_a=True, accumulate=True)
                                        k1 = wgmma_m64nNk16_f32(k1, qt_desc + 128 * kk, ds_desc + 2 * kk, DTYPE, transpose_a=True, accumulate=True)
                                    elif cutlass.const_expr(s == 2):
                                        v2 = wgmma_m64nNk16_f32(v2, dot_desc + 128 * kk, p_desc + 2 * kk, DTYPE, transpose_a=True, accumulate=True)
                                        k2 = wgmma_m64nNk16_f32(k2, qt_desc + 128 * kk, ds_desc + 2 * kk, DTYPE, transpose_a=True, accumulate=True)
                                    else:
                                        v3 = wgmma_m64nNk16_f32(v3, dot_desc + 128 * kk, p_desc + 2 * kk, DTYPE, transpose_a=True, accumulate=True)
                                        k3 = wgmma_m64nNk16_f32(k3, qt_desc + 128 * kk, ds_desc + 2 * kk, DTYPE, transpose_a=True, accumulate=True)
                            prims.wgmma_commit_group_sync_aligned()
                            prims.wgmma_wait_group_sync_aligned(0)
                            dv0.store(v0)
                            dv1.store(v1)
                            dv2.store(v2)
                            dv3.store(v3)
                            dk0.store(k0)
                            dk1.store(k1)
                            dk2.store(k2)
                            dk3.store(k3)

                            bars.empty[state.idx].arrive()
                            state = advance(state, SK_STAGES)

                        # Different queries can select overlapping key spans, so their gradient updates must be atomic.
                        if col_lo < 4:
                            for s in cutlass.range_constexpr(4):
                                vv = (
                                    dv0.load(0, 4)
                                    if cutlass.const_expr(s == 0)
                                    else (dv1.load(0, 4) if cutlass.const_expr(s == 1) else (dv2.load(0, 4) if cutlass.const_expr(s == 2) else dv3.load(0, 4)))
                                )
                                kk_v = (
                                    dk0.load(0, 4)
                                    if cutlass.const_expr(s == 0)
                                    else (dk1.load(0, 4) if cutlass.const_expr(s == 1) else (dk2.load(0, 4) if cutlass.const_expr(s == 2) else dk3.load(0, 4)))
                                )
                                dim_lo = s * 64 + row_lo
                                dim_hi = s * 64 + row_hi
                                off0 = (I64(tok + col_lo) * HKV + hk) * D
                                off1 = (I64(tok + col_hi) * HKV + hk) * D
                                _accumulate_sparse_quad(dv_acc_ptr, off0, off1, dim_lo, dim_hi, vv)
                                _accumulate_sparse_quad(dk_acc_ptr, off0, off1, dim_lo, dim_hi, kk_v)


qsa_bwd_sparse_key_sm90.set_name_prefix("cudnn", remove_cutlass_symbol=True)


@cute.jit
def _sparse_key_host(
    q: cute.Tensor,
    do: cute.Tensor,
    pair_records: cute.Tensor,
    key_slot_offsets: cute.Tensor,
    key_pair_counts: cute.Tensor,
    slot_queries: cute.Tensor,
    dk_acc: cute.Tensor,
    dv_acc: cute.Tensor,
    active_keys: cute.Tensor,
    active_count: cute.Tensor,
    nctas: I32,
    KR: I32,
    SK: cutlass.Constexpr[int],
    HKV: cutlass.Constexpr[int],
    GH: cutlass.Constexpr[int],
    stream: cuda_driver.CUstream,
):
    qsa_bwd_sparse_key_sm90(
        q,
        do,
        pair_records,
        key_slot_offsets,
        key_pair_counts,
        slot_queries,
        dk_acc,
        dv_acc,
        active_keys,
        active_count,
        KR,
        SK,
        HKV,
        GH,
        q.element_type,
    ).launch(grid=(nctas, 1, 1), block=(SK_THREADS, 1, 1), stream=stream)


# Dense prefix backward

DP_K = 64
DP_N = DP_G * GQ
DP_STAGES = 2
DP_WG = 128
DP_THREADS = 3 * DP_WG

_DP_K_BYTES = DP_K * D * 2
_DP_V_BYTES = DP_K * D * 2
_DP_Q_SLAB = DP_N * 64 * 2
_DP_Q_BYTES = 4 * _DP_Q_SLAB
_DP_P_BYTES = DP_K * 64 * 2
_DP_DST_BYTES = DP_N * DP_K * 2
_DP_DQS_BYTES = DP_N * 128 * 4

_DP_OFF_K = 0
_DP_OFF_V = _DP_OFF_K + _DP_K_BYTES
_DP_OFF_Q = _DP_OFF_V + _DP_V_BYTES
_DP_OFF_DO = _DP_OFF_Q + DP_STAGES * _DP_Q_BYTES
_DP_OFF_P = _DP_OFF_DO + DP_STAGES * _DP_Q_BYTES
_DP_OFF_DSK = _DP_OFF_P + _DP_P_BYTES
_DP_OFF_DST = _DP_OFF_DSK + _DP_P_BYTES
_DP_OFF_DQS = _DP_OFF_DST + _DP_DST_BYTES

_DP_STATS_STRIDE = 2 * DP_N  # LSE followed by delta per stage
_DP_MASK_STRIDE = DP_G * 2  # two 32-bit mask words per query
_DP_OFF_STATS = _DP_OFF_DQS + _DP_DQS_BYTES
_DP_OFF_MASK = _DP_OFF_STATS + DP_STAGES * _DP_STATS_STRIDE * 4
_DP_OFF_META = _DP_OFF_MASK + DP_STAGES * _DP_MASK_STRIDE * 4

_DP_BAR_SPECS = (
    ("kv_full", 1, 1, Producer.TMA_LOAD),
    ("kv_empty", 1, 2 * DP_WG, Producer.THREAD),
    ("q_full", DP_STAGES, 1 + 56, Producer.THREAD),
    ("q_empty", DP_STAGES, 2 * DP_WG, Producer.THREAD),
    ("p_full", 1, DP_WG, Producer.THREAD),
    ("p_empty", 1, DP_WG, Producer.THREAD),
    ("ds_full", 1, DP_WG, Producer.THREAD),
    ("ds_empty", 1, DP_WG, Producer.THREAD),
)
_DP_OFF_BARS = _DP_OFF_META + 64
_DP_BAR_BYTES = 8 * sum(s for _, s, _, _ in _DP_BAR_SPECS)
_DP_SMEM_BYTES = (_DP_OFF_BARS + _DP_BAR_BYTES + 1023) // 1024 * 1024
_DP_PRODUCER_REGS = 40
_DP_CONSUMER_REGS = 232


class _DpBars(NamedTuple):
    kv_full: MBarrier
    kv_empty: MBarrier
    q_full: MBarrier
    q_empty: MBarrier
    p_full: MBarrier
    p_empty: MBarrier
    ds_full: MBarrier
    ds_empty: MBarrier


def _dp_view(cta_smem, offset, dtype, count, alignment=16):
    ptr = Pointer(cta_smem.data_ptr() + offset, dtype=dtype)
    return cutlass.Array(ptr.ir_value(), shape=count, dtype=dtype, alignment=alignment)


def _dp_bars(cta_smem):
    bars, off = [], _DP_OFF_BARS
    for _, stages, count, kind in _DP_BAR_SPECS:
        bars.append(MBarrier(_dp_view(cta_smem, off, cutlass.Int64, stages, alignment=8), stages=stages, init_count=count, producer=kind, try_wait=True))
        off += 8 * stages
    return _DpBars(*bars)


@cute.jit
def _dp_group_active(dense_block_bitmap_ptr, seq_start_ptr, g, a0, T, Q0, NW):
    """Return nonzero if any of the 4 queries in group g may select any key in [a0, a0 + 64)."""
    any_sel = I32(0)
    for qq in cutlass.range_constexpr(DP_G):
        qi = g * DP_G + qq
        if (qi < T) & (qi >= Q0):
            qr = qi - Q0
            rel0 = a0 - (seq_start_ptr + qi).load()
            w0 = rel0 >> 5
            # 64 keys can span at most 3 consecutive 32-bit mask words when seq_start is unaligned.
            for dw in cutlass.range_constexpr(3):
                wi = w0 + dw
                if (wi >= 0) & (wi < NW):
                    any_sel = any_sel | (dense_block_bitmap_ptr + (qr * NW + wi)).load()
    return any_sel


@cute.jit
def _accumulate_dense_row(dv_dst_ptr, dk_dst_ptr, row_base, dv_f, dk_f, frag_offset: cutlass.Constexpr[int]):
    for cg in cutlass.range_constexpr(16):
        prims.red(
            prims.ReductionOp.ADD,
            prims.ReductionType.F32,
            dv_dst_ptr + row_base + cg * 8,
            dv_f[4 * cg + frag_offset],
            mem_order=prims.MemOrder.RELAXED,
            mem_scope=prims.MemScope.GPU,
        )
        prims.red(
            prims.ReductionOp.ADD,
            prims.ReductionType.F32,
            dv_dst_ptr + row_base + cg * 8 + 1,
            dv_f[4 * cg + frag_offset + 1],
            mem_order=prims.MemOrder.RELAXED,
            mem_scope=prims.MemScope.GPU,
        )
        prims.red(
            prims.ReductionOp.ADD,
            prims.ReductionType.F32,
            dk_dst_ptr + row_base + cg * 8,
            dk_f[4 * cg + frag_offset],
            mem_order=prims.MemOrder.RELAXED,
            mem_scope=prims.MemScope.GPU,
        )
        prims.red(
            prims.ReductionOp.ADD,
            prims.ReductionType.F32,
            dk_dst_ptr + row_base + cg * 8 + 1,
            dk_f[4 * cg + frag_offset + 1],
            mem_order=prims.MemOrder.RELAXED,
            mem_scope=prims.MemScope.GPU,
        )


@cute.kernel
def qsa_bwd_dense_sm90(
    tma_k: cutlass.GridConstant[cuda.TensorMap],
    tma_v: cutlass.GridConstant[cuda.TensorMap],
    tma_q: cutlass.GridConstant[cuda.TensorMap],
    tma_do: cutlass.GridConstant[cuda.TensorMap],
    k: cute.Tensor,
    v: cute.Tensor,
    q: cute.Tensor,
    do: cute.Tensor,
    lse: cute.Tensor,
    delta: cute.Tensor,
    dense_block_bitmap: cute.Tensor,
    dq_acc: cute.Tensor,
    dense_dk_acc: cute.Tensor,
    dense_dv_acc: cute.Tensor,
    dense_done_count: cute.Tensor,
    seq_start: cute.Tensor,
    dense_hi: cute.Tensor,
    unit: cute.Tensor,
    first_group: cute.Tensor,
    dense_sync: cute.Tensor,
    sparse_dk_acc: cute.Tensor,
    sparse_dv_acc: cute.Tensor,
    T: I32,
    NW: I32,
    ntiles: I32,
    U: I32,
    nparts: I32,
    adapt: I32,
    Q0: I32,
    scale: F32,
    PDL: cutlass.Constexpr[int],
    HKV: cutlass.Constexpr[int],
    GH: cutlass.Constexpr[int],
    DET: cutlass.Constexpr[int],
):
    HQ = GH * HKV
    DTYPE = k.element_type
    EXP16 = I32(0x7F80 if cutlass.const_expr(DTYPE == cutlass.BFloat16) else 0x7C00)
    tid = cute.arch.thread_idx()[0]
    bid = cute.arch.block_idx()[0]
    wg = cute.arch.make_warp_uniform(tid // DP_WG)
    ltid = tid % DP_WG
    lwarp = cute.arch.make_warp_uniform(ltid // 32)
    lane = ltid % 32

    cta_smem = cutlass.Array(cutlass.Uint8, _DP_SMEM_BYTES, alignment=1024, space=cutlass.AddressSpace.smem)
    bars = _dp_bars(cta_smem)
    meta_smem = _dp_view(cta_smem, _DP_OFF_META, I32, 16, alignment=16)

    dense_sync_ptr = dense_sync.iterator.raw_ptr()
    if tid == 0:
        bars.kv_full.init()
        bars.kv_empty.init()
        bars.p_full.init()
        bars.p_empty.init()
        bars.ds_full.init()
        bars.ds_empty.init()
        for st in cutlass.range_constexpr(DP_STAGES):
            bars.q_full[st].init()
            bars.q_empty[st].init()
        if cutlass.const_expr(DET):
            meta_smem[0] = prims.atomicrmw("add", dense_sync_ptr, I32(1), mem_order=prims.MemOrder.RELAXED, syncscope=prims.MemScope.GPU)
    prims.fence_mbarrier_init()
    prims.barrier_cta_sync(0, thread_count=DP_THREADS)

    # Each CTA owns one 64-key half of a 128-key tile: ticket order is (band, sub_tile = 2*tile + half, hk).
    # In deterministic mode, sub_tile s waits on sub_tile s - 1 for step k (1-step pipelining across all tiles).
    pr = bid
    if cutlass.const_expr(DET):
        pr = meta_smem[0]
    if cutlass.const_expr(HKV == 2):
        hk = pr & 1
        rest = pr >> 1
    else:
        hk = I32(0)
        rest = pr
    nsub = ntiles * 2
    band = rest // nsub
    sub_tile = rest - band * nsub
    tile = sub_tile >> 1
    half = sub_tile & 1
    a0 = sub_tile * DP_K
    unit_idx = _unit_ticket(band, tile, hk, ntiles, HKV)

    seq_start_ptr = seq_start.iterator.raw_ptr()
    dense_hi_ptr = dense_hi.iterator.raw_ptr()
    first_group_ptr = first_group.iterator.raw_ptr()
    t_lo, t_top = _tile_groups(dense_hi_ptr, first_group_ptr, tile, ntiles, T, lane, Q0)
    Ut = U
    if adapt != 0:
        Ut = unit.iterator.raw_ptr().load()
        if Ut > U:
            Ut = U
    if cutlass.const_expr(not DET):
        need = (t_top - t_lo + nparts - 1) // nparts
        if need > Ut:
            Ut = need
    g_lo, g_top = _band_groups(t_lo, t_top, band, Ut, nparts)
    nk = g_top - g_lo

    if nk > 0:
        off = (sub_tile * 3) % nk
        if cutlass.const_expr(DET):
            off = I32(0)
            n_lo, n_top = _tile_groups(dense_hi_ptr, first_group_ptr, tile - 1, ntiles, T, lane, Q0)

        k_smem = _dp_view(cta_smem, _DP_OFF_K, DTYPE, DP_K * D, alignment=1024)
        v_smem = _dp_view(cta_smem, _DP_OFF_V, DTYPE, DP_K * D, alignment=1024)
        q_smem = _dp_view(cta_smem, _DP_OFF_Q, DTYPE, DP_STAGES * DP_N * D, alignment=1024)
        do_smem = _dp_view(cta_smem, _DP_OFF_DO, DTYPE, DP_STAGES * DP_N * D, alignment=1024)
        p_smem = _dp_view(cta_smem, _DP_OFF_P, DTYPE, DP_K * 64, alignment=1024)
        dsk_smem = _dp_view(cta_smem, _DP_OFF_DSK, DTYPE, DP_K * 64, alignment=1024)
        dst_smem = _dp_view(cta_smem, _DP_OFF_DST, DTYPE, DP_N * DP_K, alignment=1024)
        stats_smem = _dp_view(cta_smem, _DP_OFF_STATS, F32, DP_STAGES * _DP_STATS_STRIDE, alignment=16)
        mask_smem = _dp_view(cta_smem, _DP_OFF_MASK, I32, DP_STAGES * _DP_MASK_STRIDE, alignment=16)

        delta_ptr = delta.iterator.raw_ptr()
        dense_block_bitmap_ptr = dense_block_bitmap.iterator.raw_ptr()
        dq_acc_ptr = dq_acc.iterator.raw_ptr()
        dense_dk_acc_ptr = dense_dk_acc.iterator.raw_ptr()
        dense_dv_acc_ptr = dense_dv_acc.iterator.raw_ptr()

        # Band-ordered KV flush for this sub_tile's disjoint 64 key rows (word 4 + half of unit's DP_SYNC).
        kv_after = I32(-1)
        kv_first = I32(-1)
        kv_low = I32(0)
        if cutlass.const_expr(DET):
            if band > 1:
                if g_lo > t_lo:
                    kv_after = _unit_ticket(band - 1, tile, hk, ntiles, HKV) * DP_SYNC + 4 + half
                    if band == 2:
                        kv_first = _unit_ticket(I32(0), tile, hk, ntiles, HKV) * DP_SYNC + 4 + half
                else:
                    kv_low = I32(1)

        if wg == 0:
            prims.setmaxregister(_DP_PRODUCER_REGS, prims.SetMaxRegisterAction.DECREASE)
            # Zero padding rows [GH..11] of both Q and dO stages once when GH < GQ (TMA only writes rows [0..GH)).
            if cutlass.const_expr(GH < GQ):
                z4 = cutlass.Vector.from_elements((I32(0),) * 4, I32)
                q_smem_i32_ptr = Pointer(q_smem.data_ptr(), dtype=I32)
                do_smem_i32_ptr = Pointer(do_smem.data_ptr(), dtype=I32)
                for it in cutlass.range_constexpr((DP_STAGES * DP_N * D // 2) // (DP_WG * 4)):
                    off4 = (it * DP_WG + ltid) * 4
                    (q_smem_i32_ptr + off4).store(z4, alignment=16)
                    (do_smem_i32_ptr + off4).store(z4, alignment=16)
                prims.fence_proxy(prims.Proxy.ASYNC_SHARED, space=prims.SharedSpace.shared_cta)
                prims.barrier_cta_sync(1, thread_count=DP_WG)

            if ltid == 0:
                bars.kv_full.arrive(n_bytes=_DP_K_BYTES + _DP_V_BYTES)
                for s in cutlass.range_constexpr(4):
                    prims.cp_async_bulk_tensor_shared_cta_global(k_smem.subview(s * DP_K * 64), tma_k.get_ptr(), (s * 64, hk, a0), bars.kv_full.smem_ptr)
                    prims.cp_async_bulk_tensor_shared_cta_global(v_smem.subview(s * DP_K * 64), tma_v.get_ptr(), (s * 64, hk, a0), bars.kv_full.smem_ptr)

            q_state = PipelineState.start(phase=1)
            tx_qdo = 2 * 4 * DP_G * GH * 64 * 2
            for k_step in cutlass.range(nk, unroll=1):
                g = g_top - 1 - _rot(k_step, off, nk)
                if _dp_group_active(dense_block_bitmap_ptr, seq_start_ptr, g, a0, T, Q0, NW) != 0:
                    q_row0 = _query_load_row(g, Q0)
                    bars.q_empty[q_state.idx].wait(q_state.phase)
                    if ltid == 0:
                        prims.mbarrier_arrive_expect_tx(bars.q_full[q_state.idx].smem_ptr, tx_qdo)
                        q_stage_smem = q_smem.subview(q_state.idx * DP_N * D)
                        do_stage_smem = do_smem.subview(q_state.idx * DP_N * D)
                        for s in cutlass.range_constexpr(4):
                            if cutlass.const_expr(GH == GQ):
                                prims.cp_async_bulk_tensor_shared_cta_global(
                                    q_stage_smem.subview(s * DP_N * 64), tma_q.get_ptr(), (s * 64, hk * GQ, q_row0), bars.q_full[q_state.idx].smem_ptr
                                )
                                prims.cp_async_bulk_tensor_shared_cta_global(
                                    do_stage_smem.subview(s * DP_N * 64), tma_do.get_ptr(), (s * 64, hk * GQ, q_row0), bars.q_full[q_state.idx].smem_ptr
                                )
                            else:
                                for qq in cutlass.range_constexpr(DP_G):
                                    prims.cp_async_bulk_tensor_shared_cta_global(
                                        q_stage_smem.subview(s * DP_N * 64 + qq * GQ * 64),
                                        tma_q.get_ptr(),
                                        (s * 64, hk * GH, q_row0 + qq),
                                        bars.q_full[q_state.idx].smem_ptr,
                                    )
                                    prims.cp_async_bulk_tensor_shared_cta_global(
                                        do_stage_smem.subview(s * DP_N * 64 + qq * GQ * 64),
                                        tma_do.get_ptr(),
                                        (s * 64, hk * GH, q_row0 + qq),
                                        bars.q_full[q_state.idx].smem_ptr,
                                    )
                    st_base = q_state.idx * _DP_STATS_STRIDE
                    if ltid < DP_N:
                        qq = ltid // GQ
                        hh = ltid - qq * GQ
                        qi = g * DP_G + qq
                        qr = qi - Q0
                        lv = F32.inf
                        dv = F32(0.0)
                        if (qi < T) & (qi >= Q0) & (hh < GH):
                            lv = F32(lse[(I64(hk * GH + hh), I64(qr))]) * F32(LOG2E)
                            dv = (delta_ptr + (qr * HQ + hk * GH + hh)).load()
                        stats_smem[st_base + ltid] = lv
                        stats_smem[st_base + DP_N + ltid] = dv
                        bars.q_full[q_state.idx].arrive()
                    elif ltid < DP_N + DP_G * 2:
                        m_idx = ltid - DP_N
                        qq = m_idx >> 1
                        half_w = m_idx & 1
                        qi = g * DP_G + qq
                        mw = I32(0)
                        if (qi < T) & (qi >= Q0):
                            qr = qi - Q0
                            rel = a0 + half_w * 32 - (seq_start_ptr + qi).load()
                            sh = rel & 31
                            w_lo = rel >> 5
                            b_lo = I32(0)
                            b_hi = I32(0)
                            if (w_lo >= 0) & (w_lo < NW):
                                b_lo = (dense_block_bitmap_ptr + (qr * NW + w_lo)).load()
                            if (sh != 0) & (w_lo + 1 >= 0) & (w_lo + 1 < NW):
                                b_hi = (dense_block_bitmap_ptr + (qr * NW + w_lo + 1)).load()
                            if sh == 0:
                                mw = b_lo
                            else:
                                mw = I32((cutlass.Uint32(b_lo) >> cutlass.Uint32(sh)) | (cutlass.Uint32(b_hi) << cutlass.Uint32(32 - sh)))
                        mask_smem[q_state.idx * _DP_MASK_STRIDE + m_idx] = mw
                        bars.q_full[q_state.idx].arrive()
                    q_state = advance(q_state, DP_STAGES)
        else:
            prims.setmaxregister(_DP_CONSUMER_REGS, prims.SetMaxRegisterAction.INCREASE)
            is_wg1 = wg == 1
            d_half = 0 if is_wg1 else 128
            dqs_smem = _dp_view(cta_smem, _DP_OFF_DQS, F32, DP_N * 128, alignment=1024)
            row_lo = 16 * lwarp + lane // 4
            row_hi = row_lo + 8
            c_quad = 2 * (lane % 4)
            c_s = scale * F32(LOG2E)
            zeros24 = cutlass.Vector.from_elements((F32(0.0),) * 24, F32)
            zeros64 = cutlass.Vector.from_elements((F32(0.0),) * 64, F32)

            k_desc = wgmma_smem_desc(k_smem, leading_byte_offset=16, stride_byte_offset=1024)
            v_desc = wgmma_smem_desc(v_smem, leading_byte_offset=16, stride_byte_offset=1024)
            p_desc = wgmma_smem_desc(p_smem, leading_byte_offset=16, stride_byte_offset=1024)
            dsk_desc = wgmma_smem_desc(dsk_smem, leading_byte_offset=16, stride_byte_offset=1024)
            dst_desc = wgmma_smem_desc(dst_smem, leading_byte_offset=16, stride_byte_offset=1024)

            dv_acc = cutlass.Array(F32, 64, alignment=16)
            dk_acc = cutlass.Array(F32, 64, alignment=16)
            dv_acc.store(zeros64)
            dk_acc.store(zeros64)

            q_state = PipelineState.start(phase=0)
            p_phase = I32(1) if is_wg1 else I32(0)
            ds_phase = I32(0) if is_wg1 else I32(1)

            bars.kv_full.wait(I32(0))
            tok_lo = a0 + row_lo
            tok_hi = a0 + row_hi
            ok_tok_lo = tok_lo < T
            ok_tok_hi = tok_hi < T

            if is_wg1 & (ltid == 0):
                meta_smem[1] = I32(0)
            prims.barrier_cta_sync(3, thread_count=2 * DP_WG)
            k_smem_i32_ptr = Pointer(k_smem.data_ptr(), dtype=I32)
            bad_k = I32(0)
            for it in cutlass.range_constexpr((DP_K * D // 2) // (2 * DP_WG * 4)):
                off_k = (it * (2 * DP_WG) + (tid - DP_WG)) * 4
                w4 = (k_smem_i32_ptr + off_k).load(count=4, alignment=16)
                for e in cutlass.range_constexpr(4):
                    if ((w4[e] & EXP16) == EXP16) | ((w4[e] & (EXP16 << 16)) == (EXP16 << 16)):
                        bad_k = I32(1)
            if bad_k != 0:
                meta_smem[1] = I32(1)
            prims.barrier_cta_sync(3, thread_count=2 * DP_WG)
            has_nonfinite_k = meta_smem[1] != 0

            # Zero padding columns [48..63] of p_smem and dsk_smem once.
            if is_wg1:
                for it in cutlass.range_constexpr(DP_K * 16 // DP_WG):
                    idx = it * DP_WG + ltid
                    kr = idx // 16
                    kc = 48 + (idx % 16)
                    p_smem[kr * 64 + swizzle_xor_128b(kr, kc)] = DTYPE(0)
                    dsk_smem[kr * 64 + swizzle_xor_128b(kr, kc)] = DTYPE(0)
                prims.fence_proxy(prims.Proxy.ASYNC_SHARED, space=prims.SharedSpace.shared_cta)
                prims.barrier_cta_sync(2, thread_count=DP_WG)

            for k_step in cutlass.range(nk, unroll=1):
                g = g_top - 1 - _rot(k_step, off, nk)
                active_g = _dp_group_active(dense_block_bitmap_ptr, seq_start_ptr, g, a0, T, Q0, NW) != 0
                if active_g:
                    bars.q_full[q_state.idx].wait(q_state.phase)
                    q_stage_smem = q_smem.subview(q_state.idx * DP_N * D)
                    do_stage_smem = do_smem.subview(q_state.idx * DP_N * D)
                    q_desc = wgmma_smem_desc(q_stage_smem, leading_byte_offset=16, stride_byte_offset=1024)
                    do_desc = wgmma_smem_desc(do_stage_smem, leading_byte_offset=16, stride_byte_offset=1024)
                    q_mn_desc = wgmma_smem_desc(q_stage_smem.subview((d_half // 64) * DP_N * 64), leading_byte_offset=DP_N * 128, stride_byte_offset=1024)
                    do_mn_desc = wgmma_smem_desc(do_stage_smem.subview((d_half // 64) * DP_N * 64), leading_byte_offset=DP_N * 128, stride_byte_offset=1024)

                    if is_wg1:
                        cs = zeros24
                        prims.wgmma_fence_aligned()
                        for kk in cutlass.range_constexpr(D // 16):
                            k_off = (kk // 4) * 512 + (kk % 4) * 2
                            q_off = (kk // 4) * (DP_N * 8) + (kk % 4) * 2
                            cs = wgmma_m64nNk16_f32(cs, k_desc + k_off, q_desc + q_off, DTYPE, accumulate=kk != 0)
                        prims.wgmma_commit_group_sync_aligned()
                        prims.wgmma_wait_group_sync_aligned(0)

                        bars.p_empty.wait(p_phase)
                        st_base = q_state.idx * _DP_STATS_STRIDE
                        mk_base = q_state.idx * _DP_MASK_STRIDE
                        w_lo_idx = row_lo >> 5
                        b_lo_bit = row_lo & 31
                        w_hi_idx = row_hi >> 5
                        b_hi_bit = row_hi & 31
                        mk_lo0 = mask_smem[mk_base + 0 * 2 + w_lo_idx]
                        mk_hi0 = mask_smem[mk_base + 0 * 2 + w_hi_idx]
                        mk_lo1 = mask_smem[mk_base + 1 * 2 + w_lo_idx]
                        mk_hi1 = mask_smem[mk_base + 1 * 2 + w_hi_idx]
                        mk_lo2 = mask_smem[mk_base + 2 * 2 + w_lo_idx]
                        mk_hi2 = mask_smem[mk_base + 2 * 2 + w_hi_idx]
                        mk_lo3 = mask_smem[mk_base + 3 * 2 + w_lo_idx]
                        mk_hi3 = mask_smem[mk_base + 3 * 2 + w_hi_idx]
                        sel_lo = (
                            ok_tok_lo & (((mk_lo0 >> b_lo_bit) & 1) != 0),
                            ok_tok_lo & (((mk_lo1 >> b_lo_bit) & 1) != 0),
                            ok_tok_lo & (((mk_lo2 >> b_lo_bit) & 1) != 0),
                            ok_tok_lo & (((mk_lo3 >> b_lo_bit) & 1) != 0),
                        )
                        sel_hi = (
                            ok_tok_hi & (((mk_hi0 >> b_hi_bit) & 1) != 0),
                            ok_tok_hi & (((mk_hi1 >> b_hi_bit) & 1) != 0),
                            ok_tok_hi & (((mk_hi2 >> b_hi_bit) & 1) != 0),
                            ok_tok_hi & (((mk_hi3 >> b_hi_bit) & 1) != 0),
                        )
                        for col_g in cutlass.range_constexpr(6):
                            for sub in cutlass.range_constexpr(2):
                                col = col_g * 8 + c_quad + sub
                                qq = col // GQ
                                hh = col - qq * GQ
                                i_lo = col_g * 4 + sub
                                i_hi = i_lo + 2
                                lv = stats_smem[st_base + col]
                                h_ok = hh < GH
                                s_lo = sel_lo[0] if qq == 0 else (sel_lo[1] if qq == 1 else (sel_lo[2] if qq == 2 else sel_lo[3]))
                                s_hi = sel_hi[0] if qq == 0 else (sel_hi[1] if qq == 1 else (sel_hi[2] if qq == 2 else sel_hi[3]))
                                p_lo = _select_f32(s_lo & h_ok, cute.math.exp2(cs[i_lo] * c_s - lv, fastmath=True), F32(0.0))
                                p_hi = _select_f32(s_hi & h_ok, cute.math.exp2(cs[i_hi] * c_s - lv, fastmath=True), F32(0.0))
                                p_smem[row_lo * 64 + swizzle_xor_128b(row_lo, col)] = p_lo.to(DTYPE)
                                p_smem[row_hi * 64 + swizzle_xor_128b(row_hi, col)] = p_hi.to(DTYPE)
                        prims.fence_proxy(prims.Proxy.ASYNC_SHARED, space=prims.SharedSpace.shared_cta)
                        bars.p_full.arrive()
                        p_phase = p_phase ^ 1

                        dv_cur = dv_acc.load(0, 64)
                        prims.wgmma_fence_aligned()
                        for kk in cutlass.range_constexpr(DP_N // 16):
                            dv_cur = wgmma_m64nNk16_f32(dv_cur, p_desc + 2 * kk, do_mn_desc + 128 * kk, DTYPE, transpose_b=True, accumulate=True)
                        prims.wgmma_commit_group_sync_aligned()

                        bars.ds_full.wait(ds_phase)
                        dk_cur = dk_acc.load(0, 64)
                        prims.wgmma_fence_aligned()
                        for kk in cutlass.range_constexpr(DP_N // 16):
                            dk_cur = wgmma_m64nNk16_f32(dk_cur, dsk_desc + 2 * kk, q_mn_desc + 128 * kk, DTYPE, transpose_b=True, accumulate=True)
                        prims.wgmma_commit_group_sync_aligned()
                        prims.wgmma_wait_group_sync_aligned(0)
                        dv_acc.store(dv_cur)
                        dk_acc.store(dk_cur)
                    else:
                        cdp = zeros24
                        prims.wgmma_fence_aligned()
                        for kk in cutlass.range_constexpr(D // 16):
                            k_off = (kk // 4) * 512 + (kk % 4) * 2
                            q_off = (kk // 4) * (DP_N * 8) + (kk % 4) * 2
                            cdp = wgmma_m64nNk16_f32(cdp, v_desc + k_off, do_desc + q_off, DTYPE, accumulate=kk != 0)
                        prims.wgmma_commit_group_sync_aligned()
                        prims.wgmma_wait_group_sync_aligned(0)

                        bars.p_full.wait(p_phase)
                        bars.ds_empty.wait(ds_phase)
                        st_del_base = q_state.idx * _DP_STATS_STRIDE + DP_N
                        for col_g in cutlass.range_constexpr(6):
                            for sub in cutlass.range_constexpr(2):
                                col = col_g * 8 + c_quad + sub
                                i_lo = col_g * 4 + sub
                                i_hi = i_lo + 2
                                dv_val = stats_smem[st_del_base + col]
                                p_lo_f = F32(p_smem[row_lo * 64 + swizzle_xor_128b(row_lo, col)])
                                p_hi_f = F32(p_smem[row_hi * 64 + swizzle_xor_128b(row_hi, col)])
                                ds_lo = F32(0.0)
                                ds_hi = F32(0.0)
                                if p_lo_f != F32(0.0):
                                    ds_lo = p_lo_f * (cdp[i_lo] - dv_val) * scale
                                if p_hi_f != F32(0.0):
                                    ds_hi = p_hi_f * (cdp[i_hi] - dv_val) * scale
                                ds_lo_dt = ds_lo.to(DTYPE)
                                ds_hi_dt = ds_hi.to(DTYPE)
                                dsk_smem[row_lo * 64 + swizzle_xor_128b(row_lo, col)] = ds_lo_dt
                                dsk_smem[row_hi * 64 + swizzle_xor_128b(row_hi, col)] = ds_hi_dt
                                dst_smem[col * DP_K + swizzle_xor_128b(col, row_lo)] = ds_lo_dt
                                dst_smem[col * DP_K + swizzle_xor_128b(col, row_hi)] = ds_hi_dt
                        prims.fence_proxy(prims.Proxy.ASYNC_SHARED, space=prims.SharedSpace.shared_cta)
                        bars.ds_full.arrive()
                        ds_phase = ds_phase ^ 1

                        dv_cur = dv_acc.load(0, 64)
                        dk_cur = dk_acc.load(0, 64)
                        prims.wgmma_fence_aligned()
                        for kk in cutlass.range_constexpr(DP_N // 16):
                            dv_cur = wgmma_m64nNk16_f32(dv_cur, p_desc + 2 * kk, do_mn_desc + 128 * kk, DTYPE, transpose_b=True, accumulate=True)
                            dk_cur = wgmma_m64nNk16_f32(dk_cur, dsk_desc + 2 * kk, q_mn_desc + 128 * kk, DTYPE, transpose_b=True, accumulate=True)
                        prims.wgmma_commit_group_sync_aligned()
                        prims.wgmma_wait_group_sync_aligned(0)
                        dv_acc.store(dv_cur)
                        dk_acc.store(dk_cur)
                        bars.p_empty.arrive()
                        p_phase = p_phase ^ 1

                    bars.q_empty[q_state.idx].arrive()
                    q_state = advance(q_state, DP_STAGES)

                    dq_lo = zeros24
                    dq_hi = zeros24
                    if not has_nonfinite_k:
                        prims.wgmma_fence_aligned()
                        for ss in cutlass.range_constexpr(2):
                            s_idx = (d_half // 64) + ss
                            kt_desc = wgmma_smem_desc(k_smem.subview(s_idx * DP_K * 64), leading_byte_offset=DP_K * 128, stride_byte_offset=1024)
                            for kk in cutlass.range_constexpr(DP_K // 16):
                                if cutlass.const_expr(ss == 0):
                                    dq_lo = wgmma_m64nNk16_f32(dq_lo, kt_desc + 128 * kk, dst_desc + 2 * kk, DTYPE, transpose_a=True, accumulate=kk != 0)
                                else:
                                    dq_hi = wgmma_m64nNk16_f32(dq_hi, kt_desc + 128 * kk, dst_desc + 2 * kk, DTYPE, transpose_a=True, accumulate=kk != 0)
                        prims.wgmma_commit_group_sync_aligned()
                        prims.wgmma_wait_group_sync_aligned(0)
                    else:
                        for ss in cutlass.range_constexpr(2):
                            s_idx = (d_half // 64) + ss
                            k_slab_smem = k_smem.subview(s_idx * DP_K * 64)
                            acc_vals = [F32(0.0)] * 24
                            for kr in cutlass.range(DP_K, unroll=1):
                                k_lo_f = F32(k_slab_smem[kr * 64 + swizzle_xor_128b(kr, row_lo)])
                                k_hi_f = F32(k_slab_smem[kr * 64 + swizzle_xor_128b(kr, row_hi)])
                                fin_lo = (k_lo_f.bitcast(I32) & I32(0x7F800000)) != I32(0x7F800000)
                                fin_hi = (k_hi_f.bitcast(I32) & I32(0x7F800000)) != I32(0x7F800000)
                                k_lo_safe = _select_f32(fin_lo, k_lo_f, F32(0.0))
                                k_hi_safe = _select_f32(fin_hi, k_hi_f, F32(0.0))
                                for col_g in cutlass.range_constexpr(6):
                                    for sub in cutlass.range_constexpr(2):
                                        col = col_g * 8 + c_quad + sub
                                        ds_val = F32(dst_smem[col * DP_K + swizzle_xor_128b(col, kr)])
                                        i_lo = col_g * 4 + sub
                                        i_hi = i_lo + 2
                                        if ds_val != F32(0.0):
                                            acc_vals[i_lo] = acc_vals[i_lo] + ds_val * k_lo_safe
                                            acc_vals[i_hi] = acc_vals[i_hi] + ds_val * k_hi_safe
                            v_vec = cutlass.Vector.from_elements(tuple(acc_vals), F32)
                            if cutlass.const_expr(ss == 0):
                                dq_lo = v_vec
                            else:
                                dq_hi = v_vec

                    if is_wg1 & (not has_nonfinite_k):
                        bars.ds_empty.arrive()
                        ds_phase = ds_phase ^ 1

                    # Deterministic dQ turn wait: sub_tile s waits on sub_tile s - 1 to finish step k_step.
                    if cutlass.const_expr(DET):
                        if tid == DP_WG:
                            if half == 1:
                                _wait_above_gpu(dense_sync_ptr + (DP_SYNC + unit_idx * DP_SYNC), k_step)
                            elif (tile > 0) & (g >= n_lo) & (g < n_top):
                                dist = n_top - 1 - g
                                nb = dist // Ut
                                if nb >= nparts:
                                    nb = nparts - 1
                                n_hi = n_top - nb * Ut
                                nk_prev = n_hi - 1 - g
                                prev_unit = _unit_ticket(nb, tile - 1, hk, ntiles, HKV)
                                if prev_unit < unit_idx:
                                    _wait_above_gpu(dense_sync_ptr + (DP_SYNC + prev_unit * DP_SYNC + 1), nk_prev)
                        prims.barrier_cta_sync(3, thread_count=2 * DP_WG)

                    dq_row0 = _dq_reduce_row(g, Q0)
                    dqs_wg_smem = dqs_smem.subview(0 if is_wg1 else DP_N * 64)
                    bar_id = 4 if is_wg1 else 5
                    for ss in cutlass.range_constexpr(2):
                        dqv = dq_lo if cutlass.const_expr(ss == 0) else dq_hi
                        for col_g in cutlass.range_constexpr(6):
                            for sub in cutlass.range_constexpr(2):
                                col = col_g * 8 + c_quad + sub
                                i_lo = col_g * 4 + sub
                                i_hi = i_lo + 2
                                dqs_wg_smem[col * 64 + row_lo] = dqv[i_lo]
                                dqs_wg_smem[col * 64 + row_hi] = dqv[i_hi]
                        prims.barrier_cta_sync(bar_id, thread_count=DP_WG)
                        for it in cutlass.range_constexpr(DP_N * 16 // DP_WG):
                            idx4 = it * DP_WG + ltid
                            col = idx4 // 16
                            d4 = (idx4 % 16) * 4
                            qq = col // GQ
                            hh = col - qq * GQ
                            qi = g * DP_G + qq
                            if (qi < T) & (qi >= Q0) & (hh < GH):
                                dst_row = dq_row0 + qq
                                base_dq = dq_acc_ptr + (I64(dst_row) * HQ + hk * GH + hh) * D + d_half + ss * 64 + d4
                                v4 = (dqs_wg_smem.data_ptr() + col * 64 + d4).load(count=4, alignment=16)
                                prims.red(
                                    prims.ReductionOp.ADD,
                                    prims.ReductionType.F32,
                                    base_dq,
                                    v4,
                                    mem_order=prims.MemOrder.RELAXED,
                                    mem_scope=prims.MemScope.GPU,
                                    cache_hint=I64(L2_EVICT_FIRST),
                                )
                        prims.barrier_cta_sync(bar_id, thread_count=DP_WG)

                    # On the scalar nonfinite-K fallback, WG2 may overwrite dst_smem once ds_empty is signaled, so release it after dq_lo/dq_hi are consumed.
                    if is_wg1 & has_nonfinite_k:
                        bars.ds_empty.arrive()
                        ds_phase = ds_phase ^ 1

                    if cutlass.const_expr(DET):
                        prims.barrier_cta_sync(3, thread_count=2 * DP_WG)
                        if tid == DP_WG:
                            _publish(dense_sync_ptr + (DP_SYNC + unit_idx * DP_SYNC + half), k_step + 1)
                elif cutlass.const_expr(DET):
                    # Even when this sub_tile skips group g (adds 0), publish step k_step so sub_tile + 1 never stalls.
                    if tid == DP_WG:
                        if half == 1:
                            _wait_above_gpu(dense_sync_ptr + (DP_SYNC + unit_idx * DP_SYNC), k_step)
                        elif (tile > 0) & (g >= n_lo) & (g < n_top):
                            dist = n_top - 1 - g
                            nb = dist // Ut
                            if nb >= nparts:
                                nb = nparts - 1
                            n_hi = n_top - nb * Ut
                            nk_prev = n_hi - 1 - g
                            prev_unit = _unit_ticket(nb, tile - 1, hk, ntiles, HKV)
                            if prev_unit < unit_idx:
                                _wait_above_gpu(dense_sync_ptr + (DP_SYNC + prev_unit * DP_SYNC + 1), nk_prev)
                        _publish(dense_sync_ptr + (DP_SYNC + unit_idx * DP_SYNC + half), k_step + 1)

            dv_dst_ptr = dense_dv_acc_ptr
            dk_dst_ptr = dense_dk_acc_ptr
            if cutlass.const_expr(DET):
                if kv_low != 0:
                    dv_dst_ptr = sparse_dv_acc.iterator.raw_ptr()
                    dk_dst_ptr = sparse_dk_acc.iterator.raw_ptr()
                else:
                    # Bands shrink monotonically from t_top, so any active band's predecessor band - 1 is non-empty and publishes KV done.
                    if tid == DP_WG:
                        if kv_after >= 0:
                            _wait_above_gpu(dense_sync_ptr + (DP_SYNC + kv_after), I32(0))
                        if kv_first >= 0:
                            _wait_above_gpu(dense_sync_ptr + (DP_SYNC + kv_first), I32(0))
                    prims.barrier_cta_sync(3, thread_count=2 * DP_WG)

            dv_f = dv_acc.load(0, 64)
            dk_f = dk_acc.load(0, 64)
            if ok_tok_lo:
                row_base_lo = (I64(tok_lo) * HKV + hk) * D + d_half + c_quad
                _accumulate_dense_row(dv_dst_ptr, dk_dst_ptr, row_base_lo, dv_f, dk_f, 0)
            if ok_tok_hi:
                row_base_hi = (I64(tok_hi) * HKV + hk) * D + d_half + c_quad
                _accumulate_dense_row(dv_dst_ptr, dk_dst_ptr, row_base_hi, dv_f, dk_f, 2)

            if cutlass.const_expr(DET):
                prims.barrier_cta_sync(3, thread_count=2 * DP_WG)
                if tid == DP_WG:
                    if kv_low == 0:
                        _publish(dense_sync_ptr + (DP_SYNC + unit_idx * DP_SYNC + 4 + half), I32(1))


qsa_bwd_dense_sm90.set_name_prefix("cudnn", remove_cutlass_symbol=True)


@cute.jit
def _dpair_host(
    k: cute.Tensor,
    v: cute.Tensor,
    q: cute.Tensor,
    do: cute.Tensor,
    lse: cute.Tensor,
    delta: cute.Tensor,
    dense_block_bitmap: cute.Tensor,
    dq_acc: cute.Tensor,
    dense_dk_acc: cute.Tensor,
    dense_dv_acc: cute.Tensor,
    dense_done_count: cute.Tensor,
    seq_start: cute.Tensor,
    dense_hi: cute.Tensor,
    unit: cute.Tensor,
    first_group: cute.Tensor,
    dense_sync: cute.Tensor,
    sparse_dk_acc: cute.Tensor,
    sparse_dv_acc: cute.Tensor,
    NW: I32,
    ntiles: I32,
    U: I32,
    nparts: I32,
    adapt: I32,
    Q0: I32,
    scale: F32,
    PDL: cutlass.Constexpr[int],
    HKV: cutlass.Constexpr[int],
    GH: cutlass.Constexpr[int],
    DET: cutlass.Constexpr[int],
    stream: cuda_driver.CUstream,
):
    T = k.shape[0]
    tma_k = cuda.create_tensor_map_tiled_from_view(k, box_dims=(DP_K, 1, 64), stride_order=(2, 1, 0), swizzle=cuda.TensorMapSwizzle.s128b)
    tma_v = cuda.create_tensor_map_tiled_from_view(v, box_dims=(DP_K, 1, 64), stride_order=(2, 1, 0), swizzle=cuda.TensorMapSwizzle.s128b)
    qbox = (DP_G, GQ, 64) if cutlass.const_expr(GH == GQ) else (1, GH, 64)
    tma_q = cuda.create_tensor_map_tiled_from_view(q, box_dims=qbox, stride_order=(2, 1, 0), swizzle=cuda.TensorMapSwizzle.s128b)
    tma_do = cuda.create_tensor_map_tiled_from_view(do, box_dims=qbox, stride_order=(2, 1, 0), swizzle=cuda.TensorMapSwizzle.s128b)
    qsa_bwd_dense_sm90(
        tma_k,
        tma_v,
        tma_q,
        tma_do,
        k,
        v,
        q,
        do,
        lse,
        delta,
        dense_block_bitmap,
        dq_acc,
        dense_dk_acc,
        dense_dv_acc,
        dense_done_count,
        seq_start,
        dense_hi,
        unit,
        first_group,
        dense_sync,
        sparse_dk_acc,
        sparse_dv_acc,
        I32(T),
        NW,
        ntiles,
        U,
        nparts,
        adapt,
        Q0,
        scale,
        PDL,
        HKV,
        GH,
        DET,
    ).launch(grid=(nparts * ntiles * 2 * HKV, 1, 1), block=(DP_THREADS, 1, 1), min_blocks_per_mp=1, stream=stream)
