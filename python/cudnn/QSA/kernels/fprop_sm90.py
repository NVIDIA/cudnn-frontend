# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Hopper QSA sparse gathered forward.

Each CTA handles one query token and one KV head. Warpgroup 0 gathers K/V
blocks into shared memory while warpgroup 1 computes attention.
"""

import hashlib
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

import cutlass
import cutlass.cute as cute
from cutlass.cute.runtime import make_fake_compact_tensor, make_fake_stream
from cutlass.experimental import primitives as prims
from cuda.bindings import driver as cuda

from cudnn.frost.compiled_cache import compile_cached, template_key
from cudnn.frost.tile_dsl.barrier import MBarrier, PipelineState, Producer, advance
from cudnn.frost.tile_dsl.swizzle import swizzle_xor_128b
from cudnn.frost.tile_dsl.wgmma import wgmma_m64nNk16_f32, wgmma_smem_desc

from ._sm90_ops import _cp_async_16_l2_256b, _select_f32, _select_i32
from . import _sm90_ops

I32, I64, F32 = cutlass.Int32, cutlass.Int64, cutlass.Float32
D, NQ, TILE_N = 256, 16, 64
KV_STAGES = 2
WG_THREADS = 128
THREADS = 256
LOG2E, LN2 = 1.4426950408889634, 0.6931471805599453
FROST_SOURCE_DIGEST = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16]


class FpropSm90Bars(NamedTuple):
    kv_full: object
    kv_empty: object


def _bars():
    def alloc(n):
        return cutlass.Array(cutlass.Int64, n, alignment=16, space=cutlass.AddressSpace.smem)

    return FpropSm90Bars(
        # Each producer thread contributes one arrival for cp.async completion and one to publish keys_stage_smem.
        MBarrier(alloc(KV_STAGES), stages=KV_STAGES, init_count=2 * WG_THREADS, producer=Producer.THREAD, try_wait=True),
        MBarrier(alloc(KV_STAGES), stages=KV_STAGES, init_count=WG_THREADS, producer=Producer.THREAD, try_wait=True),
    )


@cute.jit
def _token(ids, counts, first, last, lo, hi, row, slot, key_rows):
    """Map a slot in the query's selected blocks to a K/V row, or return -1 if masked or out of bounds."""
    result = I32(-1)
    entry = slot // 4
    if entry < counts[row]:
        block = I32(ids[(I64(row), I64(entry))])
        if (block >= 0) & (block < first.shape[0]):
            key = I32(first[block]) + (slot & 3)
            if (key >= 0) & (key < key_rows) & (key >= lo[row]) & (key <= hi[row]) & (key <= last[block]):
                result = key
    return result


@cute.jit
def _gather_stage(k, v, k_stage_smem, v_stage_smem, keys_stage_smem, ids, counts, first, last, lo, hi, query, head, tile, key_rows, ltid):
    """Gather TILE_N=64 K and V rows into SW128 slabs [4 slabs][64 rows x 64 elems]."""
    row_group = ltid // 8
    col_chunk = ltid % 8
    hkv = k.shape[1]
    k_ptr, v_ptr = k.iterator.raw_ptr(), v.iterator.raw_ptr()
    for r_step in cutlass.range_constexpr(4):
        r = r_step * 16 + row_group
        tok = _token(ids, counts, first, last, lo, hi, query, tile * TILE_N + r, key_rows)
        if col_chunk == 0:
            keys_stage_smem[r] = tok
        live = tok >= 0
        copy_bytes = _select_i32(live, 16, 0)
        safe_tok = _select_i32(live, tok, 0)
        row_base = (I64(safe_tok) * hkv + head) * D
        swz_col = swizzle_xor_128b(r, col_chunk * 8)
        for slab in cutlass.range_constexpr(4):
            src_off = row_base + slab * 64 + col_chunk * 8
            dst_off = slab * (TILE_N * 64) + r * 64 + swz_col
            _cp_async_16_l2_256b(k_stage_smem.subview(dst_off), k_ptr + src_off, copy_bytes)
            _cp_async_16_l2_256b(v_stage_smem.subview(dst_off), v_ptr + src_off, copy_bytes)


@cute.jit
def _fprop_body(
    q: cute.Tensor,
    k: cute.Tensor,
    v: cute.Tensor,
    out: cute.Tensor,
    out_fp32: cute.Tensor,
    lse: cute.Tensor,
    ids: cute.Tensor,
    counts: cute.Tensor,
    lo: cute.Tensor,
    hi: cute.Tensor,
    first: cute.Tensor,
    last: cute.Tensor,
    scale: F32,
    group_size: cutlass.Constexpr[int],
):
    query, head, _ = cute.arch.block_idx()
    tid = cute.arch.thread_idx()[0]
    wg = cute.arch.make_warp_uniform(tid // WG_THREADS)
    ltid = tid % WG_THREADS
    lwarp = cute.arch.make_warp_uniform(ltid // 32)
    lane = ltid % 32
    dtype = q.element_type
    count = I32(counts[query])
    key_rows = I32(k.shape[0])
    tiles = cute.math.max((count + (TILE_N // 4 - 1)) // (TILE_N // 4), 1)

    q_smem = cutlass.Array(dtype, NQ * D, alignment=1024, space=cutlass.AddressSpace.smem)
    k_smem = cutlass.Array(dtype, KV_STAGES * TILE_N * D, alignment=1024, space=cutlass.AddressSpace.smem)
    v_smem = cutlass.Array(dtype, KV_STAGES * TILE_N * D, alignment=1024, space=cutlass.AddressSpace.smem)
    p_smem = cutlass.Array(dtype, NQ * TILE_N, alignment=1024, space=cutlass.AddressSpace.smem)
    pf_smem = cutlass.Array(F32, TILE_N * NQ, alignment=16, space=cutlass.AddressSpace.smem)
    keys_smem = cutlass.Array(I32, KV_STAGES * TILE_N, alignment=16, space=cutlass.AddressSpace.smem)
    red_smem = cutlass.Array(F32, 4 * NQ, alignment=16, space=cutlass.AddressSpace.smem)
    sink_smem = cutlass.Array(F32, WG_THREADS, alignment=16, space=cutlass.AddressSpace.smem)
    large_smem = cutlass.Array(I32, 1, alignment=4, space=cutlass.AddressSpace.smem)
    bars = _bars()

    if tid == 0:
        for st in cutlass.range_constexpr(KV_STAGES):
            bars.kv_full[st].init()
            bars.kv_empty[st].init()
    q_ptr = q.iterator.raw_ptr()
    hq = q.shape[1]
    zero8 = cutlass.Vector.from_elements((dtype(0),) * 8, dtype)
    for step in cutlass.range_constexpr(NQ * D // (THREADS * 8)):
        idx = step * THREADS + tid
        row = idx // 32
        col = (idx % 32) * 8
        slab = col // 64
        c64 = col % 64
        dst = slab * (NQ * 64) + row * 64 + swizzle_xor_128b(row, c64)
        val = zero8
        if row < group_size:
            src_off = (I64(query) * hq + head * group_size + row) * D + col
            val = (q_ptr + src_off).load(count=8, alignment=16)
        (q_smem.data_ptr() + dst).store(val, alignment=16)
    prims.fence_proxy(prims.Proxy.ASYNC_SHARED, space=prims.SharedSpace.shared_cta)
    prims.fence_mbarrier_init()
    prims.barrier_cta_sync(0, thread_count=THREADS)

    if wg == 0:
        state = PipelineState.start(phase=1)
        for tile in cutlass.range(tiles, unroll=1):
            bars.kv_empty[state.idx].wait(state.phase)
            _gather_stage(
                k,
                v,
                k_smem.subview(state.idx * TILE_N * D),
                v_smem.subview(state.idx * TILE_N * D),
                keys_smem.subview(state.idx * TILE_N),
                ids,
                counts,
                first,
                last,
                lo,
                hi,
                query,
                head,
                tile,
                key_rows,
                ltid,
            )
            prims.cp_async_mbarrier_arrive(bars.kv_full[state.idx].smem_ptr, noinc=True)
            bars.kv_full[state.idx].arrive()
            state = advance(state, KV_STAGES)
    else:
        q_desc = wgmma_smem_desc(q_smem, leading_byte_offset=16, stride_byte_offset=1024)
        p_desc = wgmma_smem_desc(p_smem, leading_byte_offset=16, stride_byte_offset=1024)

        o0 = cutlass.Array(F32, 8, alignment=16)
        o1 = cutlass.Array(F32, 8, alignment=16)
        o2 = cutlass.Array(F32, 8, alignment=16)
        o3 = cutlass.Array(F32, 8, alignment=16)
        zeros8 = cutlass.Vector.from_elements((F32(0.0),) * 8, F32)
        o0.store(zeros8)
        o1.store(zeros8)
        o2.store(zeros8)
        o3.store(zeros8)

        m_reg = cutlass.Array(F32, 4, alignment=16)
        l_reg = cutlass.Array(F32, 4, alignment=16)
        m_reg.store(cutlass.Vector.from_elements((-F32.inf,) * 4, F32))
        l_reg.store(cutlass.Vector.from_elements((F32(0.0),) * 4, F32))

        state = PipelineState.start(phase=0)
        row_lo = 16 * lwarp + lane // 4
        row_hi = row_lo + 8
        c_quad = 2 * (lane % 4)
        scale_log2 = scale * F32(LOG2E)
        is_norm = I32(0)

        for tile in cutlass.range(tiles, unroll=1):
            bars.kv_full[state.idx].wait(state.phase)
            k_stage_smem = k_smem.subview(state.idx * TILE_N * D)
            v_stage_smem = v_smem.subview(state.idx * TILE_N * D)
            keys_stage_smem = keys_smem.subview(state.idx * TILE_N)

            k_desc = wgmma_smem_desc(k_stage_smem, leading_byte_offset=16, stride_byte_offset=1024)
            cs = zeros8
            prims.wgmma_fence_aligned()
            for kk in cutlass.range_constexpr(D // 16):
                k_off = (kk // 4) * 512 + (kk % 4) * 2
                q_off = (kk // 4) * 128 + (kk % 4) * 2
                cs = wgmma_m64nNk16_f32(cs, k_desc + k_off, q_desc + q_off, dtype, accumulate=kk != 0)
            prims.wgmma_commit_group_sync_aligned()

            # Overlap extreme-V scan (BF16 only; FP16 max is 65504 < 1e30) with the in-flight QK WGMMA.
            if cutlass.const_expr(dtype == cutlass.BFloat16):
                if ltid == 0:
                    large_smem[0] = I32(0)
                prims.barrier_cta_sync(1, thread_count=WG_THREADS)
                v_stage_i32_ptr = cutlass.base_dsl.typing.Pointer(v_stage_smem.data_ptr(), dtype=I32)
                extreme = I32(0)
                # BF16 exponent >= 227 (0x7180 -> ~1.3e30) indicates |v| > 1e30; check two BF16 lanes per int32.
                for idx in cutlass.range_constexpr(TILE_N * D // (WG_THREADS * 8)):
                    w4 = (v_stage_i32_ptr + (idx * WG_THREADS + ltid) * 4).load(count=4, alignment=16)
                    for j in cutlass.range_constexpr(4):
                        lo16 = w4[j] & I32(0x7FFF)
                        hi16 = (w4[j] >> 16) & I32(0x7FFF)
                        if (lo16 > I32(0x7180)) | (hi16 > I32(0x7180)):
                            extreme = I32(1)
                if extreme != 0:
                    large_smem[0] = I32(1)

            prims.wgmma_wait_group_sync_aligned(0)

            valid_lo = keys_stage_smem[row_lo] >= 0
            valid_hi = keys_stage_smem[row_hi] >= 0

            s_vals = []
            for h_slot in cutlass.range_constexpr(4):
                i_lo = (h_slot // 2) * 4 + (h_slot % 2)
                i_hi = i_lo + 2
                v_lo = _select_f32(valid_lo, cs[i_lo] * scale_log2, -F32.inf)
                v_hi = _select_f32(valid_hi, cs[i_hi] * scale_log2, -F32.inf)
                s_vals.append((v_lo, v_hi))
                wmax = cute.arch.fmax(v_lo, v_hi)
                for sh in cutlass.range_constexpr(3):
                    peer = prims.shfl_sync(0xFFFFFFFF, wmax, 16 >> sh, 0x1F, prims.Shfl.BFLY)
                    wmax = cute.arch.fmax(wmax, peer)
                if lane < 4:
                    head_col = c_quad + (h_slot % 2) + 8 * (h_slot // 2)
                    red_smem[lwarp * NQ + head_col] = wmax
            prims.barrier_cta_sync(1, thread_count=WG_THREADS)

            m_old_v = m_reg.load(0, 4)
            l_old_v = l_reg.load(0, 4)
            m_new_list = []
            corr_list = []
            p_vals = []
            for h_slot in cutlass.range_constexpr(4):
                head_col = c_quad + (h_slot % 2) + 8 * (h_slot // 2)
                tile_max = cute.arch.fmax(
                    cute.arch.fmax(red_smem[0 * NQ + head_col], red_smem[1 * NQ + head_col]),
                    cute.arch.fmax(red_smem[2 * NQ + head_col], red_smem[3 * NQ + head_col]),
                )
                m_old = m_old_v[h_slot]
                m_new = cute.arch.fmax(m_old, tile_max)
                m_safe = _select_f32(m_new == -F32.inf, F32(0.0), m_new)
                corr = _select_f32(m_old == -F32.inf, F32(0.0), cute.math.exp2(m_old - m_safe, fastmath=True))
                v_lo, v_hi = s_vals[h_slot]
                p_lo = cute.math.exp2(v_lo - m_safe, fastmath=True)
                p_hi = cute.math.exp2(v_hi - m_safe, fastmath=True)
                m_new_list.append(m_new)
                corr_list.append(corr)
                p_vals.append((p_lo, p_hi))
            prims.barrier_cta_sync(1, thread_count=WG_THREADS)

            for h_slot in cutlass.range_constexpr(4):
                p_lo, p_hi = p_vals[h_slot]
                wsum = p_lo + p_hi
                for sh in cutlass.range_constexpr(3):
                    peer = prims.shfl_sync(0xFFFFFFFF, wsum, 16 >> sh, 0x1F, prims.Shfl.BFLY)
                    wsum = wsum + peer
                if lane < 4:
                    head_col = c_quad + (h_slot % 2) + 8 * (h_slot // 2)
                    red_smem[lwarp * NQ + head_col] = wsum
            prims.barrier_cta_sync(1, thread_count=WG_THREADS)

            is_large = (large_smem[0] != 0) if cutlass.const_expr(dtype == cutlass.BFloat16) else cutlass.Boolean(False)
            use_norm = (is_norm != 0) | is_large
            l_new_list = []
            o_scale_list = []
            p_scale_list = []
            for h_slot in cutlass.range_constexpr(4):
                head_col = c_quad + (h_slot % 2) + 8 * (h_slot // 2)
                tile_sum = red_smem[0 * NQ + head_col] + red_smem[1 * NQ + head_col] + red_smem[2 * NQ + head_col] + red_smem[3 * NQ + head_col]
                prev = l_old_v[h_slot] * corr_list[h_slot]
                total_sum = prev + tile_sum
                l_new_list.append(total_sum)
                inv = _select_f32(total_sum > F32(0.0), F32(1.0) / total_sum, F32(0.0))
                o_sc_norm = _select_f32(is_norm != 0, prev * inv, corr_list[h_slot] * inv)
                o_scale_list.append(_select_f32(use_norm, o_sc_norm, corr_list[h_slot]))
                p_scale_list.append(_select_f32(use_norm, inv, F32(1.0)))
            if use_norm:
                is_norm = I32(1)
            m_reg.store(cutlass.Vector.from_elements(tuple(m_new_list), F32))
            l_reg.store(cutlass.Vector.from_elements(tuple(l_new_list), F32))

            svec = cutlass.Vector.from_elements(
                (
                    o_scale_list[0],
                    o_scale_list[1],
                    o_scale_list[0],
                    o_scale_list[1],
                    o_scale_list[2],
                    o_scale_list[3],
                    o_scale_list[2],
                    o_scale_list[3],
                ),
                F32,
            )
            o0.store(o0.load(0, 8) * svec)
            o1.store(o1.load(0, 8) * svec)
            o2.store(o2.load(0, 8) * svec)
            o3.store(o3.load(0, 8) * svec)

            if not use_norm:
                for h_slot in cutlass.range_constexpr(4):
                    head_col = c_quad + (h_slot % 2) + 8 * (h_slot // 2)
                    p_lo, p_hi = p_vals[h_slot]
                    p_smem[head_col * TILE_N + swizzle_xor_128b(head_col, row_lo)] = p_lo.to(dtype)
                    p_smem[head_col * TILE_N + swizzle_xor_128b(head_col, row_hi)] = p_hi.to(dtype)
                prims.fence_proxy(prims.Proxy.ASYNC_SHARED, space=prims.SharedSpace.shared_cta)
                prims.barrier_cta_sync(1, thread_count=WG_THREADS)

                v0 = o0.load(0, 8)
                v1 = o1.load(0, 8)
                v2 = o2.load(0, 8)
                v3 = o3.load(0, 8)
                prims.wgmma_fence_aligned()
                for s in cutlass.range_constexpr(4):
                    v_desc = wgmma_smem_desc(v_stage_smem.subview(s * TILE_N * 64), leading_byte_offset=TILE_N * 128, stride_byte_offset=1024)
                    for kk in cutlass.range_constexpr(TILE_N // 16):
                        if cutlass.const_expr(s == 0):
                            v0 = wgmma_m64nNk16_f32(v0, v_desc + 128 * kk, p_desc + 2 * kk, dtype, transpose_a=True, accumulate=True)
                        elif cutlass.const_expr(s == 1):
                            v1 = wgmma_m64nNk16_f32(v1, v_desc + 128 * kk, p_desc + 2 * kk, dtype, transpose_a=True, accumulate=True)
                        elif cutlass.const_expr(s == 2):
                            v2 = wgmma_m64nNk16_f32(v2, v_desc + 128 * kk, p_desc + 2 * kk, dtype, transpose_a=True, accumulate=True)
                        else:
                            v3 = wgmma_m64nNk16_f32(v3, v_desc + 128 * kk, p_desc + 2 * kk, dtype, transpose_a=True, accumulate=True)
                prims.wgmma_commit_group_sync_aligned()
                prims.wgmma_wait_group_sync_aligned(0)
                o0.store(v0)
                o1.store(v1)
                o2.store(v2)
                o3.store(v3)
            else:
                for h_slot in cutlass.range_constexpr(4):
                    head_col = c_quad + (h_slot % 2) + 8 * (h_slot // 2)
                    p_lo, p_hi = p_vals[h_slot]
                    pf_smem[row_lo * NQ + head_col] = p_lo * p_scale_list[h_slot]
                    pf_smem[row_hi * NQ + head_col] = p_hi * p_scale_list[h_slot]
                prims.barrier_cta_sync(1, thread_count=WG_THREADS)
                for s in cutlass.range_constexpr(4):
                    v_slab_smem = v_stage_smem.subview(s * TILE_N * 64)
                    acc_s = (
                        o0.load(0, 8)
                        if cutlass.const_expr(s == 0)
                        else (o1.load(0, 8) if cutlass.const_expr(s == 1) else (o2.load(0, 8) if cutlass.const_expr(s == 2) else o3.load(0, 8)))
                    )
                    vals = [acc_s[i] for i in range(8)]
                    for k_row in cutlass.range(TILE_N, unroll=1):
                        v_lo_val = F32(v_slab_smem[k_row * 64 + swizzle_xor_128b(k_row, row_lo)])
                        v_hi_val = F32(v_slab_smem[k_row * 64 + swizzle_xor_128b(k_row, row_hi)])
                        for h_slot in cutlass.range_constexpr(4):
                            head_col = c_quad + (h_slot % 2) + 8 * (h_slot // 2)
                            pf_val = pf_smem[k_row * NQ + head_col]
                            i_lo = (h_slot // 2) * 4 + (h_slot % 2)
                            i_hi = i_lo + 2
                            vals[i_lo] = vals[i_lo] + pf_val * v_lo_val
                            vals[i_hi] = vals[i_hi] + pf_val * v_hi_val
                    new_v = cutlass.Vector.from_elements(tuple(vals), F32)
                    if cutlass.const_expr(s == 0):
                        o0.store(new_v)
                    elif cutlass.const_expr(s == 1):
                        o1.store(new_v)
                    elif cutlass.const_expr(s == 2):
                        o2.store(new_v)
                    else:
                        o3.store(new_v)
                # The producer may overwrite this stage as soon as kv_empty is signaled, so all V reads must finish first.
                sink_sum = F32(0.0)
                v0s, v1s, v2s, v3s = o0.load(0, 8), o1.load(0, 8), o2.load(0, 8), o3.load(0, 8)
                for j in cutlass.range_constexpr(8):
                    sink_sum = sink_sum + v0s[j] + v1s[j] + v2s[j] + v3s[j]
                sink_smem[ltid] = sink_sum

            bars.kv_empty[state.idx].arrive()
            state = advance(state, KV_STAGES)

        m_fin = m_reg.load(0, 4)
        l_fin = l_reg.load(0, 4)
        inv_list = []
        for h_slot in cutlass.range_constexpr(4):
            head_col = c_quad + (h_slot % 2) + 8 * (h_slot // 2)
            l_val = l_fin[h_slot]
            dead = l_val <= F32(0.0)
            inv = _select_f32(dead, F32(0.0), _select_f32(is_norm != 0, F32(1.0), F32(1.0) / l_val))
            inv_list.append(inv)
            if (ltid < 4) & (head_col < group_size):
                lse_val = _select_f32(dead, -F32.inf, (m_fin[h_slot] + cute.math.log2(_select_f32(dead, F32(1.0), l_val), fastmath=True)) * F32(LN2))
                lse[(I64(head * group_size + head_col), I64(query))] = lse_val

        for s in cutlass.range_constexpr(4):
            acc_s = (
                o0.load(0, 8)
                if cutlass.const_expr(s == 0)
                else (o1.load(0, 8) if cutlass.const_expr(s == 1) else (o2.load(0, 8) if cutlass.const_expr(s == 2) else o3.load(0, 8)))
            )
            dim_lo = s * 64 + row_lo
            dim_hi = s * 64 + row_hi
            for h_slot in cutlass.range_constexpr(4):
                head_col = c_quad + (h_slot % 2) + 8 * (h_slot // 2)
                if head_col < group_size:
                    i_lo = (h_slot // 2) * 4 + (h_slot % 2)
                    i_hi = i_lo + 2
                    val_lo = acc_s[i_lo] * inv_list[h_slot]
                    val_hi = acc_s[i_hi] * inv_list[h_slot]
                    gh = head * group_size + head_col
                    out_fp32[(I64(query), I64(gh), I64(dim_lo))] = val_lo
                    out[(I64(query), I64(gh), I64(dim_lo))] = val_lo.to(dtype)
                    out_fp32[(I64(query), I64(gh), I64(dim_hi))] = val_hi
                    out[(I64(query), I64(gh), I64(dim_hi))] = val_hi.to(dtype)


@cute.kernel
def frost_qsa_fprop_sm90(
    q: cute.Tensor,
    k: cute.Tensor,
    v: cute.Tensor,
    out: cute.Tensor,
    out_fp32: cute.Tensor,
    lse: cute.Tensor,
    ids: cute.Tensor,
    counts: cute.Tensor,
    lo: cute.Tensor,
    hi: cute.Tensor,
    first: cute.Tensor,
    last: cute.Tensor,
    mode,
    scale: F32,
    group_size: cutlass.Constexpr[int],
):
    active = True
    if cutlass.const_expr(mode is not None):
        active = mode[I64(cute.arch.block_idx()[0] // 128)] != 0
    if active:
        _fprop_body(q, k, v, out, out_fp32, lse, ids, counts, lo, hi, first, last, scale, group_size)


frost_qsa_fprop_sm90.set_name_prefix("cudnn", remove_cutlass_symbol=True)


@cute.jit
def _fprop_host(q, k, v, out, out_fp32, lse, ids, counts, lo, hi, first, last, mode, scale: F32, stream: cuda.CUstream):
    group_size = q.shape[1] // k.shape[1]
    frost_qsa_fprop_sm90(q, k, v, out, out_fp32, lse, ids, counts, lo, hi, first, last, mode, scale, group_size).launch(
        grid=(q.shape[0], k.shape[1], 1),
        block=(THREADS, 1, 1),
        stream=stream,
    )


@lru_cache(maxsize=None)
def _compile_args(dtype, query_heads, kv_heads):
    total, keys, capacity, blocks = (cute.sym_int64() for _ in range(4))

    def tensor(dt, shape, align=16):
        return make_fake_compact_tensor(dt, shape, stride_order=tuple(reversed(range(len(shape)))), assumed_align=align)

    q = tensor(dtype, (total, query_heads, D))
    kv = tensor(dtype, (keys, kv_heads, D))
    rows, spans = tensor(I32, (total,), 4), tensor(I32, (blocks,), 4)
    return (
        q,
        kv,
        kv,
        q,
        tensor(F32, (total, query_heads, D)),
        tensor(F32, (query_heads, total), 4),
        tensor(I32, (total, capacity), 4),
        rows,
        rows,
        rows,
        spans,
        spans,
        None,
        F32(1),
        make_fake_stream(use_tvm_ffi_env_stream=False),
    )


def compile_kernel(dtype, query_heads, kv_heads, arch=90):
    key = template_key(
        globals(),
        {"dtype": str(dtype), "hq": query_heads, "hkv": kv_heads, "arch": arch, "ops": _sm90_ops.FROST_SOURCE_DIGEST},
        "compile_kernel",
    )
    return compile_cached(
        _fprop_host,
        *_compile_args(dtype, query_heads, kv_heads),
        cache_key=key,
        symbol="qsa_forward_sm90",
        options=f"--enable-tvm-ffi --gpu-arch=sm_{arch}a",
    )


def launch(compiled, q, k, v, out, out_fp32, lse, ids, counts, lo, hi, first, last, scale, stream):
    compiled(q, k, v, out, out_fp32, lse, ids, counts, lo, hi, first, last, None, scale, stream)
