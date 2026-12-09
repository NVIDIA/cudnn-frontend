# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Hopper QSA dense-tile masked forward.

Each CTA handles 64 queries for one query head. Warpgroup 0 loads Q, K, and V;
warpgroups 1 and 2 share softmax weights and each compute half of the output
columns.
"""

import hashlib
from pathlib import Path
from typing import NamedTuple

import cutlass
import cutlass.cute as cute
from cutlass.base_dsl.typing import Pointer
from cutlass.experimental import primitives as prims
from cutlass.experimental.cuda import tensor_map as tmap
from cuda.bindings import driver as cuda

from cudnn.frost.tile_dsl.barrier import MBarrier, PipelineState, Producer, advance
from cudnn.frost.tile_dsl.handles import GmemTileTma, SmemTile
from cudnn.frost.tile_dsl.pointwise import fp32_to_fp16
from cudnn.frost.tile_dsl.tma import tma_load_tile
from cudnn.frost.tile_dsl.wgmma import wgmma_m64nNk16_f32, wgmma_smem_desc
from cudnn.sdpa.fwd.kernels.sm90._common_hopper import owned_row, quad_reduce, store_fragment

from ._sm90_ops import _select_f32

I32, I64, F32 = cutlass.Int32, cutlass.Int64, cutlass.Float32
TILE_M, TILE_N, D = 64, 64, 256
SLABS = D // 64
KV_STAGES = 2
P_STAGES = 2
WG_THREADS = 128
THREADS = 3 * WG_THREADS
LOG2E, LN2 = 1.4426950408889634, 0.6931471805599453
FROST_SOURCE_DIGEST = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16]

Q_BYTES = TILE_M * D * 2
KV_STAGE_BYTES = TILE_N * D * 2
P_STAGE_BYTES = TILE_M * TILE_N * 2

OFF_Q = 0
OFF_K = OFF_Q + Q_BYTES
OFF_V = OFF_K + KV_STAGES * KV_STAGE_BYTES
OFF_P = OFF_V + KV_STAGES * KV_STAGE_BYTES
OFF_ALPHA = OFF_P + P_STAGES * P_STAGE_BYTES
OFF_INV = OFF_ALPHA + P_STAGES * TILE_M * 4
OFF_BARS = OFF_INV + TILE_M * 4

# (barrier name, number of stages, expected arrivals per stage per phase, producer kind)
_BAR_SPECS = (
    ("q_full", 1, 1, Producer.TMA_LOAD),
    ("k_full", KV_STAGES, 1, Producer.TMA_LOAD),
    ("v_full", KV_STAGES, 1, Producer.TMA_LOAD),
    ("k_empty", KV_STAGES, WG_THREADS, Producer.THREAD),
    ("v_empty", KV_STAGES, 2 * WG_THREADS, Producer.THREAD),
    ("p_full", P_STAGES, WG_THREADS, Producer.THREAD),
    ("p_empty", P_STAGES, WG_THREADS, Producer.THREAD),
    ("inv_full", 1, WG_THREADS, Producer.THREAD),
)
BAR_BYTES = 8 * sum(s for _, s, _, _ in _BAR_SPECS)
SMEM_BYTES = (OFF_BARS + BAR_BYTES + 1023) // 1024 * 1024


class DenseBars(NamedTuple):
    q_full: MBarrier
    k_full: MBarrier
    v_full: MBarrier
    k_empty: MBarrier
    v_empty: MBarrier
    p_full: MBarrier
    p_empty: MBarrier
    inv_full: MBarrier


def _view(cta_smem, offset, dtype, count, alignment=16):
    ptr = Pointer(cta_smem.data_ptr() + offset, dtype=dtype)
    return cutlass.Array(ptr.ir_value(), shape=count, dtype=dtype, alignment=alignment)


def _bars(cta_smem):
    bars, off = [], OFF_BARS
    for _, stages, count, kind in _BAR_SPECS:
        bars.append(MBarrier(_view(cta_smem, off, cutlass.Int64, stages, alignment=8), stages=stages, init_count=count, producer=kind, try_wait=True))
        off += 8 * stages
    return DenseBars(*bars)


def _tile(cta_smem, offset, dtype, rows):
    return SmemTile(
        base=_view(cta_smem, offset, dtype, rows * D, alignment=1024),
        elems_per_stage=rows * D,
        leading_byte_offset=16,
        stride_byte_offset=1024,
        layout=2,
        tma_loads_per_tile=SLABS,
        tma_granu_elems=64,
        tma_subtile_stride_elems=rows * 64,
    )


@cute.jit
def _write_o_half(acc, inv0, inv1, out_ptr, out32_ptr, row0, row1, total, hq, head, col_base: cutlass.Constexpr[int], tid, dtype: cutlass.Constexpr):
    lane_quad = tid % 4
    row0_base = (I64(row0) * hq + head) * D + col_base + 2 * lane_quad
    row1_base = (I64(row1) * hq + head) * D + col_base + 2 * lane_quad
    if row0 < total:
        for g in cutlass.range_constexpr(16):
            v0 = acc[4 * g] * inv0
            v1 = acc[4 * g + 1] * inv0
            vec_f32 = cutlass.Vector.from_elements((v0, v1), F32)
            (out32_ptr + row0_base + g * 8).store(vec_f32, alignment=8)
            vec_dt = cutlass.Vector.from_elements((v0.to(dtype), v1.to(dtype)), dtype)
            (out_ptr + row0_base + g * 8).store(vec_dt, alignment=4)
    if row1 < total:
        for g in cutlass.range_constexpr(16):
            v0 = acc[4 * g + 2] * inv1
            v1 = acc[4 * g + 3] * inv1
            vec_f32 = cutlass.Vector.from_elements((v0, v1), F32)
            (out32_ptr + row1_base + g * 8).store(vec_f32, alignment=8)
            vec_dt = cutlass.Vector.from_elements((v0.to(dtype), v1.to(dtype)), dtype)
            (out_ptr + row1_base + g * 8).store(vec_dt, alignment=4)


@cute.kernel
def frost_qsa_fprop_dense_sm90(
    q_desc: cutlass.GridConstant[tmap.TensorMap],
    k_desc: cutlass.GridConstant[tmap.TensorMap],
    v_desc: cutlass.GridConstant[tmap.TensorMap],
    bits: cute.Tensor,
    ranges: cute.Tensor,
    modes: cute.Tensor,
    order: cute.Tensor,
    out: cute.Tensor,
    out_fp32: cute.Tensor,
    lse: cute.Tensor,
    scale: F32,
    group_size: cutlass.Constexpr[int],
):
    bx, head, _ = cute.arch.block_idx()
    tile128 = order[bx // 2]
    if modes[tile128] == 0:
        q_start = tile128 * 128 + (bx & 1) * TILE_M
        total = I32(out.shape[0])
        if q_start < total:
            tid = cute.arch.thread_idx()[0]
            wg = cute.arch.make_warp_uniform(tid // WG_THREADS)
            ltid = tid % WG_THREADS
            dtype = out.element_type
            hq = out.shape[1]
            kvh = head // group_size

            cta_smem = cutlass.Array(cutlass.Uint8, SMEM_BYTES, alignment=1024, space=cutlass.AddressSpace.smem)
            bars = _bars(cta_smem)
            if tid == 0:
                bars.q_full.init()
                bars.inv_full.init()
                for st in cutlass.range_constexpr(KV_STAGES):
                    bars.k_full[st].init()
                    bars.v_full[st].init()
                    bars.k_empty[st].init()
                    bars.v_empty[st].init()
                for st in cutlass.range_constexpr(P_STAGES):
                    bars.p_full[st].init()
                    bars.p_empty[st].init()
            prims.fence_mbarrier_init()
            prims.barrier_cta_sync(0, thread_count=THREADS)

            n_start = ranges[tile128, 0] // TILE_N
            n_tiles = ranges[tile128, 1] * 2
            first_word = (ranges[tile128, 0] // 128) * 4

            if wg == 0:
                if ltid < 32:
                    bars.q_full.arrive(n_bytes=Q_BYTES, pred=prims.elect_sync())
                    tma_load_tile(_tile(cta_smem, OFF_Q, dtype, TILE_M), GmemTileTma(q_desc)(I32(0), head, q_start), bars.q_full.smem_ptr)
                    kv_state = PipelineState.start(phase=1)
                    for step in cutlass.range(n_tiles, unroll=1):
                        n_blk = n_start + step
                        bars.k_empty[kv_state.idx].wait(kv_state.phase)
                        bars.k_full[kv_state.idx].arrive(n_bytes=KV_STAGE_BYTES, pred=prims.elect_sync())
                        tma_load_tile(
                            _tile(cta_smem, OFF_K + kv_state.idx * KV_STAGE_BYTES, dtype, TILE_N),
                            GmemTileTma(k_desc)(I32(0), kvh, n_blk * TILE_N),
                            bars.k_full[kv_state.idx].smem_ptr,
                        )
                        bars.v_empty[kv_state.idx].wait(kv_state.phase)
                        bars.v_full[kv_state.idx].arrive(n_bytes=KV_STAGE_BYTES, pred=prims.elect_sync())
                        tma_load_tile(
                            _tile(cta_smem, OFF_V + kv_state.idx * KV_STAGE_BYTES, dtype, TILE_N),
                            GmemTileTma(v_desc)(I32(0), kvh, n_blk * TILE_N),
                            bars.v_full[kv_state.idx].smem_ptr,
                        )
                        kv_state = advance(kv_state, KV_STAGES)
            elif wg == 1:
                bars.q_full.wait(0)
                q_smem = _view(cta_smem, OFF_Q, dtype, TILE_M * D, alignment=1024)
                q_smem_desc = wgmma_smem_desc(q_smem, leading_byte_offset=16, stride_byte_offset=1024)

                o_acc = cutlass.Array(F32, 64, alignment=16)
                o_acc.store(cutlass.Vector.from_elements((F32(0.0),) * 64, F32))
                m0, m1 = -F32.inf, -F32.inf
                l0, l1 = F32(0.0), F32(0.0)

                r0 = owned_row(ltid, 0)
                r1 = owned_row(ltid, 1)
                row0 = q_start + r0
                row1 = q_start + r1
                lane_quad = ltid % 4
                scale_log2 = scale * F32(LOG2E)
                zeros32 = cutlass.Vector.from_elements((F32(0.0),) * 32, F32)

                kv_state = PipelineState.start(phase=0)
                p_state = PipelineState.start(phase=1)

                for step in cutlass.range(n_tiles, unroll=1):
                    n_blk = n_start + step
                    bars.k_full[kv_state.idx].wait(kv_state.phase)
                    k_smem = _view(cta_smem, OFF_K + kv_state.idx * KV_STAGE_BYTES, dtype, TILE_N * D, alignment=1024)
                    k_smem_desc = wgmma_smem_desc(k_smem, leading_byte_offset=16, stride_byte_offset=1024)

                    cs = zeros32
                    prims.wgmma_fence_aligned()
                    for kk in cutlass.range_constexpr(D // 16):
                        off = (kk // 4) * 512 + (kk % 4) * 2
                        cs = wgmma_m64nNk16_f32(cs, q_smem_desc + off, k_smem_desc + off, dtype, accumulate=kk != 0)
                    prims.wgmma_commit_group_sync_aligned()
                    prims.wgmma_wait_group_sync_aligned(0)
                    bars.k_empty[kv_state.idx].arrive()

                    w_idx = n_blk * 2 - first_word
                    m0_lo = I32(bits[(I64(row0), I64(w_idx))]) if row0 < total else I32(0)
                    m0_hi = I32(bits[(I64(row0), I64(w_idx + 1))]) if row0 < total else I32(0)
                    m1_lo = I32(bits[(I64(row1), I64(w_idx))]) if row1 < total else I32(0)
                    m1_hi = I32(bits[(I64(row1), I64(w_idx + 1))]) if row1 < total else I32(0)

                    s0_vals = []
                    s1_vals = []
                    rm0, rm1 = -F32.inf, -F32.inf
                    for g in cutlass.range_constexpr(8):
                        c0 = g * 8 + lane_quad * 2
                        c1 = c0 + 1
                        w0 = m0_lo if cutlass.const_expr(g < 4) else m0_hi
                        w1 = m1_lo if cutlass.const_expr(g < 4) else m1_hi
                        b0 = c0 & 31
                        b1 = c1 & 31
                        v00 = _select_f32(((w0 >> b0) & 1) != 0, cs[4 * g] * scale_log2, -F32.inf)
                        v01 = _select_f32(((w0 >> b1) & 1) != 0, cs[4 * g + 1] * scale_log2, -F32.inf)
                        v10 = _select_f32(((w1 >> b0) & 1) != 0, cs[4 * g + 2] * scale_log2, -F32.inf)
                        v11 = _select_f32(((w1 >> b1) & 1) != 0, cs[4 * g + 3] * scale_log2, -F32.inf)
                        s0_vals.append((v00, v01))
                        s1_vals.append((v10, v11))
                        rm0 = cute.arch.fmax(rm0, cute.arch.fmax(v00, v01))
                        rm1 = cute.arch.fmax(rm1, cute.arch.fmax(v10, v11))

                    rm0 = quad_reduce(rm0, "max")
                    rm1 = quad_reduce(rm1, "max")
                    m0_new = cute.arch.fmax(m0, rm0)
                    m1_new = cute.arch.fmax(m1, rm1)
                    m0_safe = _select_f32(m0_new == -F32.inf, F32(0.0), m0_new)
                    m1_safe = _select_f32(m1_new == -F32.inf, F32(0.0), m1_new)
                    corr0 = _select_f32(m0 == -F32.inf, F32(0.0), cute.math.exp2(m0 - m0_safe, fastmath=True))
                    corr1 = _select_f32(m1 == -F32.inf, F32(0.0), cute.math.exp2(m1 - m1_safe, fastmath=True))
                    m0, m1 = m0_new, m1_new

                    p_words = []
                    sum0, sum1 = F32(0.0), F32(0.0)
                    for g in cutlass.range_constexpr(8):
                        v00, v01 = s0_vals[g]
                        v10, v11 = s1_vals[g]
                        p00 = cute.math.exp2(v00 - m0_safe, fastmath=True)
                        p01 = cute.math.exp2(v01 - m0_safe, fastmath=True)
                        p10 = cute.math.exp2(v10 - m1_safe, fastmath=True)
                        p11 = cute.math.exp2(v11 - m1_safe, fastmath=True)
                        sum0 = sum0 + p00 + p01
                        sum1 = sum1 + p10 + p11
                        p_words.append(fp32_to_fp16(p00, p01, dtype=dtype))
                        p_words.append(fp32_to_fp16(p10, p11, dtype=dtype))
                    l0 = l0 * corr0 + sum0
                    l1 = l1 * corr1 + sum1

                    bars.p_empty[p_state.idx].wait(p_state.phase)
                    p_vec = cutlass.Vector.from_elements(tuple(p_words), I32)
                    p_smem = _view(cta_smem, OFF_P + p_state.idx * P_STAGE_BYTES, dtype, TILE_M * TILE_N, alignment=1024)
                    store_fragment(p_vec, p_smem, ltid)
                    if lane_quad == 0:
                        alpha_smem = _view(cta_smem, OFF_ALPHA + p_state.idx * TILE_M * 4, F32, TILE_M, alignment=16)
                        alpha_smem[r0] = corr0
                        alpha_smem[r1] = corr1
                    prims.fence_proxy(prims.Proxy.ASYNC_SHARED, space=prims.SharedSpace.shared_cta)
                    bars.p_full[p_state.idx].arrive()

                    scale_vec = cutlass.Vector.from_elements((corr0, corr0, corr1, corr1) * 16, F32)
                    o_cur = o_acc.load(0, 64) * scale_vec
                    bars.v_full[kv_state.idx].wait(kv_state.phase)
                    v_smem = _view(cta_smem, OFF_V + kv_state.idx * KV_STAGE_BYTES, dtype, TILE_N * D, alignment=1024)
                    v0_desc = wgmma_smem_desc(v_smem, leading_byte_offset=TILE_N * 128, stride_byte_offset=1024)
                    prims.wgmma_fence_aligned()
                    for kk in cutlass.range_constexpr(TILE_N // 16):
                        o_cur = wgmma_m64nNk16_f32(o_cur, p_vec[4 * kk : 4 * kk + 4], v0_desc + 128 * kk, dtype, transpose_b=True, accumulate=True)
                    prims.wgmma_commit_group_sync_aligned()
                    prims.wgmma_wait_group_sync_aligned(0)
                    o_acc.store(o_cur)
                    bars.v_empty[kv_state.idx].arrive()

                    kv_state = advance(kv_state, KV_STAGES)
                    p_state = advance(p_state, P_STAGES)

                tot0 = quad_reduce(l0, "sum")
                tot1 = quad_reduce(l1, "sum")
                inv0 = _select_f32(tot0 > F32(0.0), F32(1.0) / tot0, F32(0.0))
                inv1 = _select_f32(tot1 > F32(0.0), F32(1.0) / tot1, F32(0.0))
                if lane_quad == 0:
                    inv_smem = _view(cta_smem, OFF_INV, F32, TILE_M, alignment=16)
                    inv_smem[r0] = inv0
                    inv_smem[r1] = inv1
                    if row0 < total:
                        lse_v0 = _select_f32(
                            (m0 == -F32.inf) | (tot0 <= F32(0.0)),
                            -F32.inf,
                            (m0 + cute.math.log2(_select_f32(tot0 > F32(0.0), tot0, F32(1.0)), fastmath=True)) * F32(LN2),
                        )
                        lse[(I64(head), I64(row0))] = lse_v0
                    if row1 < total:
                        lse_v1 = _select_f32(
                            (m1 == -F32.inf) | (tot1 <= F32(0.0)),
                            -F32.inf,
                            (m1 + cute.math.log2(_select_f32(tot1 > F32(0.0), tot1, F32(1.0)), fastmath=True)) * F32(LN2),
                        )
                        lse[(I64(head), I64(row1))] = lse_v1
                bars.inv_full.arrive()
                _write_o_half(o_acc.load(0, 64), inv0, inv1, out.iterator.raw_ptr(), out_fp32.iterator.raw_ptr(), row0, row1, total, hq, head, 0, ltid, dtype)
            else:
                o_acc = cutlass.Array(F32, 64, alignment=16)
                o_acc.store(cutlass.Vector.from_elements((F32(0.0),) * 64, F32))
                r0 = owned_row(ltid, 0)
                r1 = owned_row(ltid, 1)
                row0 = q_start + r0
                row1 = q_start + r1
                kv_state = PipelineState.start(phase=0)
                p_state = PipelineState.start(phase=0)

                for step in cutlass.range(n_tiles, unroll=1):
                    bars.p_full[p_state.idx].wait(p_state.phase)
                    alpha_smem = _view(cta_smem, OFF_ALPHA + p_state.idx * TILE_M * 4, F32, TILE_M, alignment=16)
                    corr0 = alpha_smem[r0]
                    corr1 = alpha_smem[r1]
                    scale_vec = cutlass.Vector.from_elements((corr0, corr0, corr1, corr1) * 16, F32)
                    o_cur = o_acc.load(0, 64) * scale_vec

                    bars.v_full[kv_state.idx].wait(kv_state.phase)
                    p_smem = _view(cta_smem, OFF_P + p_state.idx * P_STAGE_BYTES, dtype, TILE_M * TILE_N, alignment=1024)
                    p_desc = wgmma_smem_desc(p_smem, leading_byte_offset=16, stride_byte_offset=1024)
                    v1_smem = _view(cta_smem, OFF_V + kv_state.idx * KV_STAGE_BYTES + 2 * TILE_N * 128, dtype, TILE_N * 128, alignment=1024)
                    v1_desc = wgmma_smem_desc(v1_smem, leading_byte_offset=TILE_N * 128, stride_byte_offset=1024)

                    prims.wgmma_fence_aligned()
                    for kk in cutlass.range_constexpr(TILE_N // 16):
                        o_cur = wgmma_m64nNk16_f32(o_cur, p_desc + 2 * kk, v1_desc + 128 * kk, dtype, transpose_b=True, accumulate=True)
                    prims.wgmma_commit_group_sync_aligned()
                    prims.wgmma_wait_group_sync_aligned(0)
                    o_acc.store(o_cur)

                    bars.p_empty[p_state.idx].arrive()
                    bars.v_empty[kv_state.idx].arrive()
                    kv_state = advance(kv_state, KV_STAGES)
                    p_state = advance(p_state, P_STAGES)

                bars.inv_full.wait(0)
                inv_smem = _view(cta_smem, OFF_INV, F32, TILE_M, alignment=16)
                inv0 = inv_smem[r0]
                inv1 = inv_smem[r1]
                _write_o_half(o_acc.load(0, 64), inv0, inv1, out.iterator.raw_ptr(), out_fp32.iterator.raw_ptr(), row0, row1, total, hq, head, 128, ltid, dtype)


frost_qsa_fprop_dense_sm90.set_name_prefix("cudnn", remove_cutlass_symbol=True)


@cute.jit
def _host(q, k, v, bits, ranges, modes, order, out, out_fp32, lse, scale: F32, group_size: cutlass.Constexpr[int], stream: cuda.CUstream):
    q_desc = tmap.create_tensor_map_tiled_from_view(q, box_dims=(TILE_M, 1, 64), stride_order=(2, 1, 0), swizzle=tmap.TensorMapSwizzle.s128b)
    k_desc = tmap.create_tensor_map_tiled_from_view(k, box_dims=(TILE_N, 1, 64), stride_order=(2, 1, 0), swizzle=tmap.TensorMapSwizzle.s128b)
    v_desc = tmap.create_tensor_map_tiled_from_view(v, box_dims=(TILE_N, 1, 64), stride_order=(2, 1, 0), swizzle=tmap.TensorMapSwizzle.s128b)
    grid = (cute.ceil_div(q.shape[0], 128) * 2, q.shape[1], 1)
    frost_qsa_fprop_dense_sm90(q_desc, k_desc, v_desc, bits, ranges, modes, order, out, out_fp32, lse, scale, group_size).launch(
        grid=grid,
        block=(THREADS, 1, 1),
        stream=stream,
    )
