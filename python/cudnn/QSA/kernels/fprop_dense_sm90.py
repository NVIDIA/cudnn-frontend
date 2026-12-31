# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Hopper QSA dense-tile masked forward: one 128-query tile and query head per CTA, each compute warpgroup owning
64 rows and every output column."""

import hashlib
from pathlib import Path
from types import SimpleNamespace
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
from cudnn.frost.tile_dsl.tma import tma_load_tile, tma_store_commit, tma_store_tile, tma_store_wait
from cudnn.sdpa.fwd.kernels.sm90._common_hopper import mma_pv, mma_qk, owned_row, quad_reduce, rescale_output, store_fragment, wgmma_descriptor

from ._sm90_ops import _select_f32

I32, I64, F32 = cutlass.Int32, cutlass.Int64, cutlass.Float32
TILE_M, TILE_N, D = 128, 64, 256
WG_ROWS = 64
SLABS = D // 64
KV_STAGES = 2
WG_THREADS = 128
THREADS = 3 * WG_THREADS
# setmaxnreg budgets: 128 * (24 + 240 + 240) fits the SM's 65,536 registers.
PRODUCER_REGS, CONSUMER_REGS = 24, 240
LOG2E, LN2 = 1.4426950408889634, 0.6931471805599453
FROST_SOURCE_DIGEST = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16]

Q_BYTES = TILE_M * D * 2
KV_STAGE_BYTES = TILE_N * D * 2
KV_STAGE_UNITS = KV_STAGE_BYTES // 16
OFF_Q = 0
OFF_K = OFF_Q + Q_BYTES
OFF_V = OFF_K + KV_STAGES * KV_STAGE_BYTES
OFF_BARS = OFF_V + KV_STAGES * KV_STAGE_BYTES

_BAR_SPECS = (
    ("q_full", 1, 1, Producer.TMA_LOAD),
    ("k_full", KV_STAGES, 1, Producer.TMA_LOAD),
    ("v_full", KV_STAGES, 1, Producer.TMA_LOAD),
    ("k_empty", KV_STAGES, 2 * WG_THREADS // 32, Producer.THREAD),
    ("v_empty", KV_STAGES, 2 * WG_THREADS // 32, Producer.THREAD),
)
BAR_BYTES = 8 * sum(s for _, s, _, _ in _BAR_SPECS)
SMEM_BYTES = (OFF_BARS + BAR_BYTES + 1023) // 1024 * 1024


class DenseBars(NamedTuple):
    q_full: MBarrier
    k_full: MBarrier
    v_full: MBarrier
    k_empty: MBarrier
    v_empty: MBarrier


def _view(cta_smem, offset, dtype, count, alignment=16):
    ptr = Pointer(cta_smem.data_ptr() + offset, dtype=dtype)
    return cutlass.Array(ptr.ir_value(), shape=count, dtype=dtype, alignment=alignment)


def _bars(cta_smem):
    bars, off = [], OFF_BARS
    for _, stages, count, kind in _BAR_SPECS:
        bars.append(MBarrier(_view(cta_smem, off, cutlass.Int64, stages, alignment=8), stages=stages, init_count=count, producer=kind, try_wait=True))
        off += 8 * stages
    return DenseBars(*bars)


def _tile(cta_smem, offset, dtype, rows, slab_rows):
    return SmemTile(
        base=_view(cta_smem, offset, dtype, rows * D, alignment=1024),
        elems_per_stage=rows * D,
        leading_byte_offset=16,
        stride_byte_offset=1024,
        layout=2,
        tma_loads_per_tile=SLABS,
        tma_granu_elems=64,
        tma_subtile_stride_elems=slab_rows * 64,
    )


@cute.jit
def _release(barrier):
    prims.bar_warp_sync(cute.arch.FULL_MASK)
    if prims.elect_sync():
        barrier.arrive()


@cute.jit
def _softmax(state, s_regs, bits, row_base, n_blk, first_word, total, scale_log2, local_tid):
    """Scales before masking to -inf, so a zero or negative scale cannot turn a masked key into NaN or +inf."""
    quad = local_tid % 4
    w_idx = I64(n_blk * 2 - first_word)
    for row_half in cutlass.range_constexpr(2):
        row = row_base + owned_row(local_tid, row_half)
        lo, hi = I32(0), I32(0)
        if row < total:
            lo = I32(bits[(I64(row), w_idx)])
            hi = I32(bits[(I64(row), w_idx + 1)])
        row_max = -F32.inf
        for g in cutlass.range_constexpr(8):
            word = lo if cutlass.const_expr(g < 4) else hi
            for j in cutlass.range_constexpr(2):
                slot = 4 * g + 2 * row_half + j
                bit = (8 * g + 2 * quad + j) & 31
                s_regs[slot] = _select_f32(((word >> bit) & 1) != 0, s_regs[slot] * scale_log2, -F32.inf)
                row_max = cute.arch.fmax(row_max, s_regs[slot])
        old = state.m[row_half]
        new = cute.arch.fmax(old, quad_reduce(row_max, "max"))
        safe = _select_f32(new == -F32.inf, F32(0.0), new)
        state.alpha[row_half] = _select_f32(old == -F32.inf, F32(0.0), cute.math.exp2(old - safe, fastmath=True))
        state.m[row_half] = new
        total_p = F32(0.0)
        for g in cutlass.range_constexpr(8):
            for j in cutlass.range_constexpr(2):
                slot = 4 * g + 2 * row_half + j
                s_regs[slot] = cute.math.exp2(s_regs[slot] - safe, fastmath=True)
                total_p = total_p + s_regs[slot]
        state.l[row_half] = state.l[row_half] * state.alpha[row_half] + total_p


@cute.jit
def _pack(s_regs, p_words, dtype: cutlass.Constexpr):
    for g in cutlass.range_constexpr(8):
        for row_half in cutlass.range_constexpr(2):
            slot = 4 * g + 2 * row_half
            p_words[2 * g + row_half] = fp32_to_fp16(s_regs[slot], s_regs[slot + 1], dtype=dtype).bitcast(F32)


@cute.kernel
def frost_qsa_fprop_dense_sm90(
    q_desc: cutlass.GridConstant[tmap.TensorMap],
    k_desc: cutlass.GridConstant[tmap.TensorMap],
    v_desc: cutlass.GridConstant[tmap.TensorMap],
    o_desc: cutlass.GridConstant[tmap.TensorMap],
    bits: cute.Tensor,
    ranges: cute.Tensor,
    modes: cute.Tensor,
    order: cute.Tensor,
    lse: cute.Tensor,
    scale: F32,
    dtype: cutlass.Constexpr,
    group_size: cutlass.Constexpr[int],
):
    hq = lse.shape[0]
    item, _, _ = cute.arch.block_idx()
    head = item % hq
    tile128 = order[item // hq]
    total = I32(lse.shape[1])
    q_start = tile128 * TILE_M
    # A gathered tile belongs to the per-query kernel.
    if (modes[tile128] == 0) & (q_start < total):
        tid = cute.arch.thread_idx()[0]
        wg = cute.arch.make_warp_uniform(tid // WG_THREADS)
        ltid = tid % WG_THREADS
        kvh = head // group_size
        cta_smem = cutlass.Array(cutlass.Uint8, SMEM_BYTES, alignment=1024, space=cutlass.AddressSpace.smem)
        bars = _bars(cta_smem)
        if tid == 0:
            bars.q_full.init()
            for st in cutlass.range_constexpr(KV_STAGES):
                bars.k_full[st].init()
                bars.v_full[st].init()
                bars.k_empty[st].init()
                bars.v_empty[st].init()
        prims.fence_mbarrier_init()
        prims.barrier_cta_sync(0, thread_count=THREADS)

        n_first = ranges[tile128, 0] // TILE_N
        n_tiles = ranges[tile128, 1] * (TILE_M // TILE_N)
        first_word = (ranges[tile128, 0] // 128) * 4

        if wg == 0:
            prims.setmaxregister(PRODUCER_REGS, prims.SetMaxRegisterAction.DECREASE)
            if ltid < 32:
                bars.q_full.arrive(n_bytes=Q_BYTES, pred=prims.elect_sync())
                tma_load_tile(_tile(cta_smem, OFF_Q, dtype, TILE_M, TILE_M), GmemTileTma(q_desc)(I32(0), head, q_start), bars.q_full.smem_ptr)
                state = PipelineState.start(phase=1)
                for step in cutlass.range(n_tiles, unroll=1):
                    key = (n_first + step) * TILE_N
                    bars.k_empty[state.idx].wait(state.phase)
                    bars.k_full[state.idx].arrive(n_bytes=KV_STAGE_BYTES, pred=prims.elect_sync())
                    tma_load_tile(
                        _tile(cta_smem, OFF_K + state.idx * KV_STAGE_BYTES, dtype, TILE_N, TILE_N),
                        GmemTileTma(k_desc)(I32(0), kvh, key),
                        bars.k_full[state.idx].smem_ptr,
                    )
                    bars.v_empty[state.idx].wait(state.phase)
                    bars.v_full[state.idx].arrive(n_bytes=KV_STAGE_BYTES, pred=prims.elect_sync())
                    tma_load_tile(
                        _tile(cta_smem, OFF_V + state.idx * KV_STAGE_BYTES, dtype, TILE_N, TILE_N),
                        GmemTileTma(v_desc)(I32(0), kvh, key),
                        bars.v_full[state.idx].smem_ptr,
                    )
                    state = advance(state, KV_STAGES)
        else:
            prims.setmaxregister(CONSUMER_REGS, prims.SetMaxRegisterAction.INCREASE)
            w = wg - 1
            row_base = q_start + w * WG_ROWS
            q_smem = _view(cta_smem, OFF_Q, dtype, TILE_M * D, alignment=1024)
            q_desc_w = wgmma_descriptor(q_smem.subview(w * WG_ROWS * 64))
            k_desc_0 = wgmma_descriptor(_view(cta_smem, OFF_K, dtype, TILE_N * D, alignment=1024))
            v_desc_0 = wgmma_descriptor(_view(cta_smem, OFF_V, dtype, TILE_N * D, alignment=1024), mn_major=True, slab_rows=TILE_N)
            s_regs = cutlass.Array(F32, 32, alignment=16)
            p_words = cutlass.Array(F32, 16, alignment=16)
            output = cutlass.Array(F32, 128, alignment=16)
            output.store(cutlass.Vector.from_elements((F32(0.0),) * 128, F32))
            softmax = SimpleNamespace(m=cutlass.Array(F32, 2, alignment=8), l=cutlass.Array(F32, 2, alignment=8), alpha=cutlass.Array(F32, 2, alignment=8))
            softmax.m.store(cutlass.Vector.from_elements((-F32.inf, -F32.inf), F32))
            softmax.l.store(cutlass.Vector.from_elements((F32(0.0), F32(0.0)), F32))
            scale_log2 = scale * F32(LOG2E)
            bars.q_full.wait(0)
            # PV of each tile is issued one step later, overlapping the next tile's QK.
            k_state = PipelineState.start(phase=0)
            bars.k_full[k_state.idx].wait(k_state.phase)
            mma_qk(
                SimpleNamespace(q_desc=q_desc_w, k_desc=k_desc_0 + k_state.idx * KV_STAGE_UNITS),
                s_regs,
                ab_dtype=dtype,
                c_slots=32,
                k_steps=D // 16,
                q_slab_rows=TILE_M,
                k_slab_rows=TILE_N,
            )
            _release(bars.k_empty[k_state.idx])
            _softmax(softmax, s_regs, bits, row_base, n_first, first_word, total, scale_log2, ltid)
            _pack(s_regs, p_words, dtype)
            v_state = k_state
            k_state = advance(k_state, KV_STAGES)
            for step in cutlass.range(1, n_tiles, unroll=1):
                words = p_words.load(0, 16).bitcast(cutlass.Uint32)
                bars.k_full[k_state.idx].wait(k_state.phase)
                mma_qk(
                    SimpleNamespace(q_desc=q_desc_w, k_desc=k_desc_0 + k_state.idx * KV_STAGE_UNITS),
                    s_regs,
                    ab_dtype=dtype,
                    c_slots=32,
                    k_steps=D // 16,
                    q_slab_rows=TILE_M,
                    k_slab_rows=TILE_N,
                    wg_wait=-1,
                )
                # O is not in flight here: the previous step waited for its PV.
                rescale_output(output, softmax.alpha.load(0, 2))
                bars.v_full[v_state.idx].wait(v_state.phase)
                mma_pv(SimpleNamespace(v_desc=v_desc_0 + v_state.idx * KV_STAGE_UNITS, o_regs=output), words, False, ab_dtype=dtype, wg_wait=-1)
                prims.wgmma_wait_group_sync_aligned(1)
                _release(bars.k_empty[k_state.idx])
                _softmax(softmax, s_regs, bits, row_base, n_first + step, first_word, total, scale_log2, ltid)
                prims.wgmma_wait_group_sync_aligned(0)
                _release(bars.v_empty[v_state.idx])
                _pack(s_regs, p_words, dtype)
                v_state = k_state
                k_state = advance(k_state, KV_STAGES)
            words = p_words.load(0, 16).bitcast(cutlass.Uint32)
            rescale_output(output, softmax.alpha.load(0, 2))
            bars.v_full[v_state.idx].wait(v_state.phase)
            mma_pv(SimpleNamespace(v_desc=v_desc_0 + v_state.idx * KV_STAGE_UNITS, o_regs=output), words, False, ab_dtype=dtype)
            _release(bars.v_empty[v_state.idx])

            inv = cutlass.Array(F32, 2, alignment=8)
            for row_half in cutlass.range_constexpr(2):
                row_sum = quad_reduce(softmax.l[row_half], "sum")
                inv[row_half] = _select_f32(row_sum > F32(0.0), F32(1.0) / row_sum, F32(0.0))
                row = row_base + owned_row(ltid, row_half)
                if (ltid % 4 == 0) & (row < total):
                    m = softmax.m[row_half]
                    lse[(I64(head), I64(row))] = _select_f32(
                        (m == -F32.inf) | (row_sum <= F32(0.0)),
                        -F32.inf,
                        (m + cute.math.log2(_select_f32(row_sum > F32(0.0), row_sum, F32(1.0)), fastmath=True)) * F32(LN2),
                    )
            rescale_output(output, inv.load(0, 2))
            # Only this warpgroup's QK read these Q rows, so they can hold its O.
            store_fragment(output.load(0, 128).to(dtype).bitcast(cutlass.Uint32), q_smem.subview(w * WG_ROWS * 64), ltid, slab_elems=TILE_M * 64)
            prims.fence_proxy(prims.Proxy.ASYNC_SHARED, space=prims.SharedSpace.shared_cta)
            if w == 0:
                prims.barrier_cta_sync(1, thread_count=WG_THREADS)
            else:
                prims.barrier_cta_sync(2, thread_count=WG_THREADS)
            if ltid < 32:
                if row_base < total:
                    if prims.elect_sync():
                        tma_store_tile(_tile(cta_smem, OFF_Q + w * WG_ROWS * 64 * 2, dtype, WG_ROWS, TILE_M), GmemTileTma(o_desc)(I32(0), head, row_base))
                        tma_store_commit()
                        tma_store_wait(0)


frost_qsa_fprop_dense_sm90.set_name_prefix("cudnn")


@cute.jit
def _host(q, k, v, bits, ranges, modes, order, out, lse, scale: F32, stream: cuda.CUstream):
    def desc(x, rows):
        return tmap.create_tensor_map_tiled_from_view(x, box_dims=(rows, 1, 64), stride_order=(2, 1, 0), swizzle=tmap.TensorMapSwizzle.s128b)

    hq = q.shape[1]
    grid = (cute.ceil_div(q.shape[0], TILE_M) * hq, 1, 1)
    frost_qsa_fprop_dense_sm90(
        desc(q, TILE_M), desc(k, TILE_N), desc(v, TILE_N), desc(out, WG_ROWS), bits, ranges, modes, order, lse, scale, q.element_type, hq // k.shape[1]
    ).launch(grid=grid, block=(THREADS, 1, 1), min_blocks_per_mp=1, stream=stream)
