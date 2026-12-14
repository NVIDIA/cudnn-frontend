# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Dense 128-query tiles with exact masks and paired-key online softmax."""

import hashlib
import math
from pathlib import Path
from typing import NamedTuple

import cutlass
import cutlass.cute as cute
from cutlass.base_dsl.typing import Pointer
from cutlass.cute.runtime import make_fake_tensor, make_fake_stream
from cutlass.cute.typing import Float32, Int32, Int64, Uint32
from cutlass.experimental import primitives as nvvm
from cutlass.experimental.cuda import tensor_map as tmap
from cuda.bindings import driver as cuda

from cudnn.frost.compiled_cache import compile_cached, template_key
from cudnn.frost.tile_dsl.barrier import MBarrier, PipelineState, Producer, advance
from cudnn.frost.tile_dsl.handles import GmemTileTma, MmaDesc, SmemTile
from cudnn.frost.tile_dsl.mask import apply_mask_words
from cudnn.frost.tile_dsl.mma import mma_ss, mma_ts
from cudnn.frost.tile_dsl.pointwise import row_max_reduction, row_reduction_pair, vec_scale_pair
from cudnn.frost.tile_dsl.tma import ld_global_v4, tma_load_tile
from cudnn.frost.tile_dsl.tmem import tmem_alloc, tmem_dealloc

DIGEST = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
FROST_SOURCE_DIGEST = DIGEST
LOG2E, LN2 = math.log2(math.e), math.log(2.0)
TILE_M, TILE_N, HEAD_DIM = 128, 64, 256
TPC, WPC, WARP, WG = 2, 4, 32, 128
GROUP = 2
KV_STAGES, S_STAGES, P_STAGES, O_STAGES = 2, 2, 2, 1
NEG_BIG = Float32(-3.0e38)
TMEM_COLS = 512
TMEM_S_OFF, TMEM_P_OFF, TMEM_O_OFF = 0, 128, 256


class DenseBars(NamedTuple):
    q_full: object
    k_full: object
    k_empty: object
    v_full: object
    v_empty: object
    s_full: object
    s_empty: object
    p_full: object
    p_empty: object
    o_full: object
    o_empty: object


def _dense_bars():
    def alloc(n):
        return cutlass.Array(Int64, n, alignment=16, space=cutlass.AddressSpace.smem)

    return DenseBars(
        MBarrier(alloc(1), stages=1, init_count=1, producer=Producer.TMA_LOAD),
        MBarrier(alloc(KV_STAGES), stages=KV_STAGES, init_count=1, producer=Producer.TMA_LOAD),
        MBarrier(alloc(KV_STAGES), stages=KV_STAGES, init_count=1, producer=Producer.MMA_COMMIT),
        MBarrier(alloc(KV_STAGES), stages=KV_STAGES, init_count=1, producer=Producer.TMA_LOAD),
        MBarrier(alloc(KV_STAGES), stages=KV_STAGES, init_count=1, producer=Producer.MMA_COMMIT),
        MBarrier(alloc(S_STAGES), stages=S_STAGES, init_count=1, producer=Producer.MMA_COMMIT),
        MBarrier(alloc(S_STAGES), stages=S_STAGES, init_count=WG, producer=Producer.THREAD),
        MBarrier(alloc(P_STAGES), stages=P_STAGES, init_count=WG, producer=Producer.THREAD),
        MBarrier(alloc(P_STAGES), stages=P_STAGES, init_count=1, producer=Producer.MMA_COMMIT),
        MBarrier(alloc(O_STAGES), stages=O_STAGES, init_count=1, producer=Producer.MMA_COMMIT),
        MBarrier(alloc(O_STAGES), stages=O_STAGES, init_count=WG, producer=Producer.THREAD),
    )


@cute.jit
def _load_mask_words(mBitsF: cute.Tensor, base: Int64, word_off: Int32, aligned_v4):
    idx = base + Int64(word_off)
    w0, w1, w2, w3 = Int32(0), Int32(0), Int32(0), Int32(0)
    if aligned_v4:
        w0, w1, w2, w3 = ld_global_v4(Int64(mBitsF.iterator.toint()) + idx * Int64(4), Int32)
    else:
        w0, w1, w2, w3 = mBitsF[idx], mBitsF[idx + Int64(1)], mBitsF[idx + Int64(2)], mBitsF[idx + Int64(3)]
    return (w0, w1, w2, w3)


@cute.kernel
def frost_qsa_fprop_dense(
    q_desc: cutlass.GridConstant[tmap.TensorMap],
    k_desc: cutlass.GridConstant[tmap.TensorMap],
    v_desc: cutlass.GridConstant[tmap.TensorMap],
    o_desc: cutlass.GridConstant[tmap.TensorMap],
    o32_desc: cutlass.GridConstant[tmap.TensorMap],
    mBitsF: cute.Tensor,  # flat (T*nw,) int32
    mRanges: cute.Tensor,  # (n_tiles, 2) int32
    mMode: cute.Tensor,  # (n_tiles,) int32
    mOrder: cute.Tensor,  # (n_tiles,) int32
    mLSEF: cute.Tensor,  # flat (Hq*T,) f32
    scale_log2: Float32,
    t_total: Int32,
    nw: Int32,
    h_r: cutlass.Constexpr,
    mma_dtype: cutlass.Constexpr,
    use_pdl: cutlass.Constexpr[bool] = False,
):
    head, slot, _ = cute.arch.block_idx()
    if cutlass.const_expr(use_pdl):
        cute.arch.griddepcontrol_wait()
    tile = Int32(mOrder[slot])
    if mMode[tile] == 0:
        head_kv = Int32(head) // Int32(h_r)
        tidx = Int32(cute.arch.thread_idx()[0])
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        wg_idx = cute.arch.make_warp_uniform(tidx // WG)
        wg_tidx = tidx % WG

        tma_warp_qk_id = 0
        tma_warp_v_id = 1
        mma_warp_qk_id = 2
        mma_warp_pv_id = 3
        softmax_wg_id = 1

        t0 = tile * Int32(TILE_M)
        k_begin = Int32(mRanges[tile, 0])
        n_chunks = Int32(mRanges[tile, 1])
        n_tiles = n_chunks * Int32(TPC)
        tile0 = k_begin // Int32(TILE_N)

        # Contiguous 128 KiB at 1024 B alignment so the epilogue reuses it for 96 KiB SW128B TMA staging.
        qk_smem = cutlass.Array(mma_dtype, (TILE_M + KV_STAGES * TILE_N) * HEAD_DIM, alignment=1024, space=cutlass.AddressSpace.smem)
        v_smem = cutlass.Array(mma_dtype, KV_STAGES * TILE_N * HEAD_DIM, alignment=1024, space=cutlass.AddressSpace.smem)
        tmem_smem = cutlass.Array(Int32, 1, alignment=16, space=cutlass.AddressSpace.smem)
        bars = _dense_bars()

        q_smem = SmemTile(
            base=qk_smem,
            elems_per_stage=TILE_M * HEAD_DIM,
            stages=1,
            leading_byte_offset=0,
            stride_byte_offset=1024,
            layout=2,
            tma_loads_per_tile=4,
            tma_granu_elems=64,
            tma_subtile_stride_elems=TILE_M * 64,
        )
        k_smem = SmemTile(
            base=qk_smem.subview(TILE_M * HEAD_DIM),
            elems_per_stage=TILE_N * HEAD_DIM,
            stages=KV_STAGES,
            leading_byte_offset=0,
            stride_byte_offset=1024,
            layout=2,
            tma_loads_per_tile=4,
            tma_granu_elems=64,
            tma_subtile_stride_elems=TILE_N * 64,
        )
        v_tile_smem = SmemTile(
            base=v_smem,
            elems_per_stage=TILE_N * HEAD_DIM,
            stages=KV_STAGES,
            leading_byte_offset=TILE_N * 128,
            stride_byte_offset=1024,
            layout=2,
            tma_loads_per_tile=4,
            tma_granu_elems=64,
            tma_subtile_stride_elems=TILE_N * 64,
        )

        if warp_idx == 0:
            tmem_alloc(tmem_smem, TMEM_COLS, nvvm.CTAGroup.CTA_1)
            if nvvm.elect_sync():
                bars.q_full.init()
                for stage in cutlass.range_constexpr(KV_STAGES):
                    bars.k_full[stage].init()
                    bars.k_empty[stage].init()
                    bars.v_full[stage].init()
                    bars.v_empty[stage].init()
                for stage in cutlass.range_constexpr(S_STAGES):
                    bars.s_full[stage].init()
                    bars.s_empty[stage].init()
                for stage in cutlass.range_constexpr(P_STAGES):
                    bars.p_full[stage].init()
                    bars.p_empty[stage].init()
                bars.o_full[0].init()
                bars.o_empty[0].init()
        nvvm.fence_mbarrier_init()
        nvvm.barrier_cta_sync()

        tmem_base = tmem_smem.load()
        tmem_ptr = nvvm.make_tmem_ptr(tmem_base, cutlass.Int8)

        if warp_idx == tma_warp_qk_id:
            bars.q_full.arrive(n_bytes=TILE_M * HEAD_DIM * 2, pred=nvvm.elect_sync())
            tma_load_tile(q_smem, GmemTileTma(q_desc)(Int32(0), head, t0), bars.q_full.smem_ptr, cta_group=1)
            k_state = PipelineState.start()
            for s in cutlass.range(n_tiles, unroll=1):
                bars.k_empty[k_state.idx].wait(k_state.phase ^ 1)
                bars.k_full[k_state.idx].arrive(n_bytes=TILE_N * HEAD_DIM * 2, pred=nvvm.elect_sync())
                tma_load_tile(k_smem[k_state.idx], GmemTileTma(k_desc)(Int32(0), head_kv, (tile0 + s) * TILE_N), bars.k_full[k_state.idx].smem_ptr, cta_group=1)
                k_state = advance(k_state, KV_STAGES)

        elif warp_idx == tma_warp_v_id:
            v_state = PipelineState.start()
            for s in cutlass.range(n_tiles, unroll=1):
                bars.v_empty[v_state.idx].wait(v_state.phase ^ 1)
                bars.v_full[v_state.idx].arrive(n_bytes=TILE_N * HEAD_DIM * 2, pred=nvvm.elect_sync())
                tma_load_tile(
                    v_tile_smem[v_state.idx], GmemTileTma(v_desc)(Int32(0), head_kv, (tile0 + s) * TILE_N), bars.v_full[v_state.idx].smem_ptr, cta_group=1
                )
                v_state = advance(v_state, KV_STAGES)

        elif warp_idx == mma_warp_qk_id:
            qk = MmaDesc(
                M=TILE_M,
                N=TILE_N,
                K=HEAD_DIM,
                bpe_a=2,
                bpe_b=2,
                tile_k_hw=16,
                cta_group=1,
                idesc=nvvm.Tcgen05InstrDesc.build(c_dtype=Float32, a_dtype=mma_dtype, b_dtype=mma_dtype, n_dim=TILE_N, m_dim=TILE_M, k_dim=0),
                kind=nvvm.Tcgen05MMAKind.F16,
            )
            q_mma_desc = q_smem.desc()
            bars.q_full.wait(0)
            k_state, s_state = PipelineState.start(), PipelineState.start()
            for s in cutlass.range(n_tiles, unroll=1):
                bars.k_full[k_state.idx].wait(k_state.phase)
                bars.s_empty[s_state.idx].wait(s_state.phase ^ 1)
                nvvm.tcgen05_fence(nvvm.Tcgen05Fence.AFTER_THREAD_SYNC)
                mma_ss(qk, q_mma_desc, k_smem[k_state.idx].desc(), tmem_ptr.subview(TMEM_S_OFF + s_state.idx * TILE_N), elect_once=True)
                elected = nvvm.elect_sync()
                bars.k_empty[k_state.idx].arrive(cta_group=1, pred=elected)
                bars.s_full[s_state.idx].arrive(cta_group=1, pred=elected)
                k_state, s_state = advance(k_state, KV_STAGES), advance(s_state, S_STAGES)

        elif warp_idx == mma_warp_pv_id:
            pv = MmaDesc(
                M=TILE_M,
                N=HEAD_DIM,
                K=TILE_N,
                bpe_a=2,
                bpe_b=2,
                tile_k_hw=16,
                btranspose=True,
                k_subtile=64,
                cta_group=1,
                idesc=nvvm.Tcgen05InstrDesc.build(c_dtype=Float32, a_dtype=mma_dtype, b_dtype=mma_dtype, n_dim=HEAD_DIM, m_dim=TILE_M, b_major=1, k_dim=0),
                kind=nvvm.Tcgen05MMAKind.F16,
            )
            v_state, p_state, o_state = PipelineState.start(), PipelineState.start(), PipelineState.start()
            for step in cutlass.range(n_tiles // Int32(GROUP), unroll=1):
                bars.o_empty[o_state.idx].wait(o_state.phase ^ 1)
                for g in cutlass.range_constexpr(GROUP):
                    bars.v_full[v_state.idx].wait(v_state.phase)
                    bars.p_full[p_state.idx].wait(p_state.phase)
                    nvvm.tcgen05_fence(nvvm.Tcgen05Fence.AFTER_THREAD_SYNC)
                    accum = (step > 0) | (g > 0)
                    mma_ts(
                        pv,
                        tmem_ptr.subview(TMEM_P_OFF + p_state.idx * (TILE_N // 2)),
                        v_tile_smem[v_state.idx].desc(),
                        tmem_ptr.subview(TMEM_O_OFF),
                        accumulate=accum,
                    )
                    elected = nvvm.elect_sync()
                    bars.v_empty[v_state.idx].arrive(cta_group=1, pred=elected)
                    bars.p_empty[p_state.idx].arrive(cta_group=1, pred=elected)
                    v_state, p_state = advance(v_state, KV_STAGES), advance(p_state, P_STAGES)
                bars.o_full[o_state.idx].arrive(cta_group=1, pred=nvvm.elect_sync())
                o_state = advance(o_state, O_STAGES)
            bars.o_empty[o_state.idx].wait(o_state.phase ^ 1)
            tmem_dealloc(tmem_smem, TMEM_COLS, nvvm.CTAGroup.CTA_1)

        elif wg_idx == softmax_wg_id:
            row = t0 + wg_tidx
            row_safe = cute.math.min(row, t_total - Int32(1))
            bits_base = Int64(row_safe) * Int64(nw)
            aligned_v4 = (nw & Int32(3)) == Int32(0)

            prev_max = NEG_BIG
            row_sum = Float32(0.0)
            s_state, p_state, o_state = PipelineState.start(), PipelineState.start(), PipelineState.start()

            w_cur = _load_mask_words(mBitsF, bits_base, Int32(0), aligned_v4)

            for ch in cutlass.range(n_chunks, unroll=1):
                w_next = w_cur
                if ch + Int32(1) < n_chunks:
                    w_next = _load_mask_words(mBitsF, bits_base, (ch + Int32(1)) * Int32(WPC), aligned_v4)

                slots = []
                for g in cutlass.range_constexpr(GROUP):
                    bars.s_full[s_state.idx].wait(s_state.phase)
                    nvvm.tcgen05_fence(nvvm.Tcgen05Fence.AFTER_THREAD_SYNC)
                    s_raw = nvvm.tcgen05_ld("32x32b", nvvm.make_tmem_ptr(tmem_base + TMEM_S_OFF + s_state.idx * TILE_N, Float32), num=TILE_N)
                    nvvm.tcgen05_wait(kind=nvvm.Tcgen05Wait.LOAD)
                    nvvm.tcgen05_fence(nvvm.Tcgen05Fence.BEFORE_THREAD_SYNC)
                    bars.s_empty[s_state.idx].arrive()
                    s_state = advance(s_state, S_STAGES)

                    s_scaled = vec_scale_pair(s_raw, scale_log2, TILE_N)
                    words = (Uint32(w_cur[2 * g]), Uint32(w_cur[2 * g + 1]))
                    slots.append(apply_mask_words(s_scaled, words, mask_value=float("-inf"), n_cols=TILE_N))

                new_max = cute.math.max(prev_max, cute.math.max(row_max_reduction(slots[0]), row_max_reduction(slots[1])))
                m_use = cute.math.max(new_max, NEG_BIG)

                psum = Float32(0.0)
                for g in cutlass.range_constexpr(GROUP):
                    p_vec = cute.math.exp2(slots[g] - m_use, fastmath=True)
                    pair_sum = row_reduction_pair(p_vec)
                    psum = psum + pair_sum[0] + pair_sum[1]
                    p_half = p_vec.to(mma_dtype)
                    bars.p_empty[p_state.idx].wait(p_state.phase ^ 1)
                    nvvm.tcgen05_fence(nvvm.Tcgen05Fence.AFTER_THREAD_SYNC)
                    nvvm.tcgen05_st("32x32b", nvvm.make_tmem_ptr(tmem_base + TMEM_P_OFF + p_state.idx * (TILE_N // 2), Float32), p_half)
                    nvvm.tcgen05_wait(kind=nvvm.Tcgen05Wait.STORE)
                    nvvm.tcgen05_fence(nvvm.Tcgen05Fence.BEFORE_THREAD_SYNC)
                    bars.p_full[p_state.idx].arrive()
                    p_state = advance(p_state, P_STAGES)

                corr = Float32(1.0)
                if ch > 0:
                    corr = cute.math.exp2(prev_max - m_use, fastmath=True)
                    bars.o_full[o_state.idx].wait(o_state.phase)
                    nvvm.tcgen05_fence(nvvm.Tcgen05Fence.AFTER_THREAD_SYNC)
                    if Uint32(cute.arch.vote_ballot_sync(corr != Float32(1.0))) != Uint32(0):
                        for c in cutlass.range_constexpr(HEAD_DIM // TILE_N):
                            o_ptr = nvvm.make_tmem_ptr(tmem_base + TMEM_O_OFF + c * TILE_N, Float32)
                            o_old = nvvm.tcgen05_ld("32x32b", o_ptr, num=TILE_N)
                            nvvm.tcgen05_wait(kind=nvvm.Tcgen05Wait.LOAD)
                            nvvm.tcgen05_st("32x32b", o_ptr, vec_scale_pair(o_old, corr, TILE_N))
                        nvvm.tcgen05_wait(kind=nvvm.Tcgen05Wait.STORE)
                    nvvm.tcgen05_fence(nvvm.Tcgen05Fence.BEFORE_THREAD_SYNC)
                    bars.o_empty[o_state.idx].arrive()
                    o_state = advance(o_state, O_STAGES)

                prev_max = m_use
                row_sum = row_sum * corr + psum
                w_cur = w_next

            bars.o_full[o_state.idx].wait(o_state.phase)
            nvvm.tcgen05_fence(nvvm.Tcgen05Fence.AFTER_THREAD_SYNC)
            denom = cute.math.max(row_sum, Float32(1e-20))
            rcp = cute.arch.rcp_approx(denom)

            # All QK MMAs complete before o_full arrives, so qk_smem is dead and holds the 96 KiB TMA store buffers.
            wg_warp = wg_tidx // WARP
            lane = wg_tidx % WARP
            warp_row0 = t0 + wg_warp * WARP
            sw = lane & 7

            for c in cutlass.range_constexpr(HEAD_DIM // TILE_N):
                o_raw = nvvm.tcgen05_ld("32x32b", nvvm.make_tmem_ptr(tmem_base + TMEM_O_OFF + c * TILE_N, Float32), num=TILE_N)
                nvvm.tcgen05_wait(kind=nvvm.Tcgen05Wait.LOAD)
                if warp_row0 < t_total:
                    o_f32 = vec_scale_pair(o_raw, rcp, TILE_N)
                    o_f16 = o_f32.to(mma_dtype)
                    stage = c & 1
                    if c >= 2:
                        nvvm.cp_async_bulk_wait_group(1, read=True)
                        nvvm.bar_warp_sync(cute.arch.FULL_MASK)
                    s32_half_off = (stage * 4 + wg_warp) * (WARP * TILE_N * 2)
                    s16_half_off = 2 * WG * TILE_N * 2 + (stage * 4 + wg_warp) * (WARP * TILE_N)
                    s32_smem = qk_smem.subview(s32_half_off)
                    s16_smem = qk_smem.subview(s16_half_off)
                    s32_ptr = Pointer(s32_smem.data_ptr(), dtype=Float32)
                    s16_ptr = Pointer(s16_smem.data_ptr(), dtype=mma_dtype)
                    for box in cutlass.range_constexpr(2):
                        box_ptr = s32_ptr + box * (WARP * 32)
                        for v in cutlass.range_constexpr(8):
                            base_i = box * 32 + v * 4
                            vec4 = cutlass.Vector.from_elements((o_f32[base_i], o_f32[base_i + 1], o_f32[base_i + 2], o_f32[base_i + 3]), Float32)
                            (box_ptr + lane * 32 + (v ^ sw) * 4).store(vec4, alignment=16)
                    for v in cutlass.range_constexpr(8):
                        base_i = v * 8
                        vec8 = cutlass.Vector.from_elements(
                            (
                                o_f16[base_i],
                                o_f16[base_i + 1],
                                o_f16[base_i + 2],
                                o_f16[base_i + 3],
                                o_f16[base_i + 4],
                                o_f16[base_i + 5],
                                o_f16[base_i + 6],
                                o_f16[base_i + 7],
                            ),
                            mma_dtype,
                        )
                        (s16_ptr + lane * 64 + (v ^ sw) * 8).store(vec8, alignment=16)
                    nvvm.fence_proxy("async.shared", space="cta")
                    nvvm.bar_warp_sync(cute.arch.FULL_MASK)
                    if nvvm.elect_sync():
                        nvvm.cp_async_bulk_tensor_global_shared_cta(o32_desc.get_ptr(), s32_smem, [head * HEAD_DIM + c * TILE_N, warp_row0])
                        nvvm.cp_async_bulk_tensor_global_shared_cta(
                            o32_desc.get_ptr(), qk_smem.subview(s32_half_off + WARP * 64), [head * HEAD_DIM + c * TILE_N + 32, warp_row0]
                        )
                        nvvm.cp_async_bulk_tensor_global_shared_cta(o_desc.get_ptr(), s16_smem, [head * HEAD_DIM + c * TILE_N, warp_row0])
                        nvvm.cp_async_bulk_commit_group()
            if warp_row0 < t_total:
                nvvm.cp_async_bulk_wait_group(0, read=True)
            nvvm.tcgen05_fence(nvvm.Tcgen05Fence.BEFORE_THREAD_SYNC)
            bars.o_empty[o_state.idx].arrive()

            if row < t_total:
                lse = (prev_max + cute.math.log2(row_sum, fastmath=True)) * Float32(LN2)
                mLSEF[Int64(head) * Int64(t_total) + row] = lse


frost_qsa_fprop_dense.set_name_prefix("cudnn", remove_cutlass_symbol=True)


@cute.jit
def _attn_launch(
    mQ,
    mK,
    mV,
    mBitsF,
    mRanges,
    mMode,
    mOrder,
    mOF,
    mO32F,
    mLSEF,
    scale: Float32,
    nw: Int32,
    stream: cuda.CUstream,
    h_r: cutlass.Constexpr,
    n_heads: cutlass.Constexpr,
    use_pdl: cutlass.Constexpr[bool] = False,
):
    mma_dtype = mQ.element_type
    t_total = mQ.shape[0]
    h_kv = cutlass.const_expr(n_heads // h_r)
    q_desc = tmap.create_tensor_map_tiled(
        global_address=mQ.iterator.toint(),
        dtype=mma_dtype,
        global_dims=(HEAD_DIM, n_heads, t_total),
        global_strides=(Int64(HEAD_DIM * 2 // 16), Int64(n_heads * HEAD_DIM * 2 // 16)),
        box_dims=(64, 1, TILE_M),
        swizzle=tmap.TensorMapSwizzle.s128b,
        l2_promotion=tmap.TensorMapL2Promotion.l2_128b,
    )
    k_desc = tmap.create_tensor_map_tiled(
        global_address=mK.iterator.toint(),
        dtype=mma_dtype,
        global_dims=(HEAD_DIM, h_kv, t_total),
        global_strides=(Int64(HEAD_DIM * 2 // 16), Int64(h_kv * HEAD_DIM * 2 // 16)),
        box_dims=(64, 1, TILE_N),
        swizzle=tmap.TensorMapSwizzle.s128b,
        l2_promotion=tmap.TensorMapL2Promotion.l2_128b,
    )
    v_desc = tmap.create_tensor_map_tiled(
        global_address=mV.iterator.toint(),
        dtype=mma_dtype,
        global_dims=(HEAD_DIM, h_kv, t_total),
        global_strides=(Int64(HEAD_DIM * 2 // 16), Int64(h_kv * HEAD_DIM * 2 // 16)),
        box_dims=(64, 1, TILE_N),
        swizzle=tmap.TensorMapSwizzle.s128b,
        l2_promotion=tmap.TensorMapL2Promotion.l2_128b,
    )
    row_elems = Int64(n_heads * HEAD_DIM)
    o_desc = tmap.create_tensor_map_tiled(
        global_address=mOF.iterator.toint(),
        dtype=mma_dtype,
        global_dims=(n_heads * HEAD_DIM, t_total),
        global_strides=(row_elems * 2 // 16,),
        box_dims=(64, WARP),
        swizzle=tmap.TensorMapSwizzle.s128b,
        l2_promotion=tmap.TensorMapL2Promotion.l2_128b,
    )
    o32_desc = tmap.create_tensor_map_tiled(
        global_address=mO32F.iterator.toint(),
        dtype=Float32,
        global_dims=(n_heads * HEAD_DIM, t_total),
        global_strides=(row_elems * 4 // 16,),
        box_dims=(32, WARP),
        swizzle=tmap.TensorMapSwizzle.s128b,
        l2_promotion=tmap.TensorMapL2Promotion.l2_128b,
    )
    frost_qsa_fprop_dense(
        q_desc,
        k_desc,
        v_desc,
        o_desc,
        o32_desc,
        mBitsF,
        mRanges,
        mMode,
        mOrder,
        mLSEF,
        scale * Float32(LOG2E),
        Int32(t_total),
        nw,
        h_r,
        mma_dtype,
        use_pdl,
    ).launch(
        grid=[n_heads, cute.ceil_div(t_total, TILE_M), 1],
        block=[2 * WG, 1, 1],
        cluster=[1, 1, 1],
        min_blocks_per_mp=1,
        stream=stream,
        use_pdl=use_pdl,
    )


def compile_kernel(hq, hkv, arch):
    total, bits, tiles = cute.sym_int64(), cute.sym_int64(), cute.sym_int64()
    q = make_fake_tensor(cutlass.BFloat16, (total, 256, hq), (hq * 256, 1, 256), assumed_align=16)
    k = make_fake_tensor(cutlass.BFloat16, (total, 256, hkv), (hkv * 256, 1, 256), assumed_align=16)
    v = make_fake_tensor(cutlass.BFloat16, (256, total, hkv), (1, hkv * 256, 256), assumed_align=16)

    def flat(dtype, length):
        return make_fake_tensor(dtype, (length,), (1,), assumed_align=16)

    return compile_cached(
        _attn_launch,
        q,
        k,
        v,
        flat(Int32, bits),
        make_fake_tensor(Int32, (tiles, 2), (2, 1), assumed_align=4),
        flat(Int32, tiles),
        flat(Int32, tiles),
        flat(cutlass.BFloat16, total * hq * 256),
        flat(Float32, total * hq * 256),
        flat(Float32, total * hq),
        Float32(1),
        Int32(1),
        make_fake_stream(use_tvm_ffi_env_stream=False),
        hq // hkv,
        hq,
        cache_key=template_key(globals(), {"hq": hq, "hkv": hkv, "arch": arch, "source": DIGEST}, "dense"),
        symbol="qsa_hybrid_dense",
        options=f"--enable-tvm-ffi --gpu-arch=sm_{arch}a",
    )
