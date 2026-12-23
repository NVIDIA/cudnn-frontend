# Copyright 2026 Cursor Research
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Derived from Mixture-of-Kittens (https://github.com/cursor/mixture-of-kittens, commit 22fc95ae);
# ported to CuTe DSL and modified by NVIDIA.

"""Base of the MXFP8 backward megakernel: the task kinds and warp roles, the BF16 GEMM task of the
shared expert (geometry, operand waits, the mainloop on a six-stage A/B ring with one accumulator
stage, the epilogue; with the BF16 Gate / Up context the Down dgrad epilogue with the shared SwiGLU
backward fused in, ``_store_acc_shared_dswiglu``), and the
kernel zeroing the weight gradients of experts without rows.

A GEMM task waits on the readiness counters for its operands -- a dgrad before its first K tile, a
Wgrad as a K tile first touches a 256-row block or a minibatch -- and arrives on them after its
stores complete.  All sizes are runtime values; ``has_tail``, the clamp's presence and SiTU are
compile time.
"""

import cutlass
import cutlass.cute as cute
from cutlass import BFloat16, Boolean, Float32, Int32, Int64, Uint32
from . import _mxfp8_gemm_base as gemm
from ._bwd_device_helpers import (
    _counter_wait_gpu,
    _counter_poll_gpu,
    _fence_acquire_gpu,
    _counter_arrive_gpu,
    _ceil_div_i32,
    named_barrier_sync_unaligned,
)
from ._task_stream import swizzled_tile
from ._comm_stream import _fence_proxy_async_global, _red_release_add_gpu
from ._mxfp8_bwd_math import glu_forward, situ_bwd, swiglu_bwd_pair, swiglu_bwd_shared
from ._mxfp8_bwd_swiglu import (
    DSWIGLU_STAGE_TMEM_COLUMN,
    DSWIGLU_STAGE_TMEM_GAP,
    DSWIGLU_SUBTILES,
    _load_context_block,
    _tmem_load_32x32b_x16,
    _tmem_store_32x32b_x16,
    _tmem_wait_store,
)
from ._mxfp8_quant import BLOCK_ELEMENTS, PAIRS_PER_BLOCK, cvt_bf16x2
from ._persistent_mxfp8_fwd_mega import _counter_arrive_release_gpu, _store_global_v4

THREADS_PER_CTA = 256
EPILOGUE_WARP_LAST = 3
UMMA_PRODUCER_WARP = 4
SCHEDULER_WARP = 5
BF16_IDLE_WARP = 6
AB_TMA_PRODUCER_WARP = 7
MLP_TILE_M = 256
MLP_TILE_K = 64
SWIGLU_TILE_M = 128
SWIGLU_TILE_N = 128
SWIGLU_TMA_TRANSACTION_BYTES = 98304
CLAIM_RESPONSE_BYTES = 16

SHARED_DOWN_DGRAD = 0
SHARED_SWIGLU_BWD = 1
SHARED_GATE_UP_DGRAD = 2
SHARED_WGRAD_DOWN = 3
SHARED_WGRAD_GATE = 4
SHARED_WGRAD_UP = 5
REPLAY_GATE = 6
REPLAY_UP = 7
# 8 is REPLAY_SWIGLU (the MXFP8 backward defines it).
ROUTED_DOWN_DGRAD = 9
ROUTED_SWIGLU_BWD = 10
ROUTED_GATE_UP_DGRAD = 11
ROUTED_WGRAD_DOWN = 12
ROUTED_WGRAD_GATE = 13
ROUTED_WGRAD_UP = 14
REPLAY_SHARED_GATE = 15
REPLAY_SHARED_UP = 16


@cute.jit
def _is_wgrad_kind(kind: Int32) -> Int32:
    result = Int32(0)
    if kind >= Int32(SHARED_WGRAD_DOWN) and kind <= Int32(SHARED_WGRAD_UP):
        result = Int32(1)
    elif kind >= Int32(ROUTED_WGRAD_DOWN) and kind <= Int32(ROUTED_WGRAD_UP):
        result = Int32(1)
    return result


def _shared_glu_backward(gate: Float32, up: Float32, d_hidden: Float32, limit: Float32, clamped: bool, situ: bool, situ_beta1=None, situ_beta2=None):
    """``(d_gate, d_up)`` of one element of the shared expert's activation backward (``clamped`` and ``situ`` are
    compile time): ``situ_bwd`` for SiTU, ``swiglu_bwd_pair`` when clamped, ``swiglu_bwd_shared`` otherwise --
    the element math used by the fused Down dgrad epilogue (``_store_acc_shared_dswiglu``)."""
    if situ:
        d_gate, d_up, _ = situ_bwd(gate, up, d_hidden, situ_beta1, situ_beta2)
        return d_gate, d_up
    if clamped:
        d_gate, d_up, _ = swiglu_bwd_pair(gate, up, d_hidden, limit, True)
        return d_gate, d_up
    return swiglu_bwd_shared(gate, up, d_hidden)


@cute.jit
def _store_acc_shared_dswiglu(
    tiled_copy_t2r,
    tTR_tAcc,
    tTR_rAcc,
    acc_pipeline,
    acc_consumer_state,
    acc_tmem: Int32,
    thread: Int32,
    epilogue_barrier,
    cta_row_tile: Int32,
    tile_column: Int32,
    intermediate_size: Int32,
    outputs: list,
    limit: Float32,
    clamped: cutlass.Constexpr[bool],
    situ: cutlass.Constexpr[bool],
    has_tail: cutlass.Constexpr[bool],
    situ_beta1=None,
    situ_beta2=None,
    recompute_shared: cutlass.Constexpr[bool] = False,
    replayed_shared_ready=None,
):
    """The shared Down dgrad epilogue with the shared SwiGLU backward fused in (BF16 Gate / Up context), as the
    BF16 backward's ``_run_down_swiglu_epilogue``: no dH round trip through global memory and no SwiGLU task.
    Thread ``t`` (0-127) owns row ``t`` of this CTA's 128 x 256 dH tile -- local token ``128 cta_row_tile + t``
    -- and its 256 intermediate columns from ``256 tile_column`` (a tail tile: the first 128, four 32-column
    subtiles).  The accumulator goes back to the next task's MMA early, as in the routed Down dgrad's fused
    epilogue (``_mxfp8_bwd_swiglu.store_acc_dswiglu``): its eight subtiles are read as FP32, rounded to BF16 (the dH
    the unfused path stored) and written as packed pairs to the TMEM staging columns, then read back from there.
    Per subtile: the row's Gate / Up context (64 B each, plain loads one subtile ahead), d_gate / d_up by the
    element math of the SwiGLU-backward task this replaces (``_shared_glu_backward``), rounded to BF16 and stored
    by plain 16 B stores: every output is bit-identical to a BF16 dH store followed by that task.

    ``outputs``: gate, up (the forward's BF16 context, (T, I)), d_gate, d_up (BF16 (T, I)), and (when
    ``recompute_shared=True``) hidden_shared (BF16 (T, I)).  Ends with every thread's global stores fenced
    against the async proxy (the Gate / Up dgrad and the shared Wgrads load them by TMA) and an epilogue
    barrier: the caller's readiness arrival follows.
    """
    if cutlass.const_expr(recompute_shared):
        gate, up, d_gate, d_up, hidden_shared = outputs
    else:
        gate, up, d_gate, d_up = outputs
        hidden_shared = None
    warp = thread >> Int32(5)
    first_column = tile_column * Int32(DSWIGLU_SUBTILES * BLOCK_ELEMENTS)
    subtiles = Int32(DSWIGLU_SUBTILES)
    if cutlass.const_expr(has_tail):
        subtiles = cutlass.min(Int32(DSWIGLU_SUBTILES), (intermediate_size - first_column) // Int32(BLOCK_ELEMENTS))
    if cutlass.const_expr(recompute_shared):
        intermediate_blocks = _ceil_div_i32(intermediate_size, Int32(256)) if cutlass.const_expr(has_tail) else (intermediate_size // Int32(256))
        if thread == Int32(0):
            _counter_poll_gpu(replayed_shared_ready, (cta_row_tile >> Int32(1)) * intermediate_blocks + tile_column, Int32(4))
            _fence_acquire_gpu()
        named_barrier_sync_unaligned(epilogue_barrier)
    lane_tmem = acc_tmem + ((warp * Int32(32)) << Int32(16))  # this warp's 32 TMEM lanes
    row_bytes = (Int64(cta_row_tile * Int32(gemm.CTA_M) + thread) * Int64(intermediate_size) + Int64(first_column)) * Int64(2)
    gate_row = gate.iterator.toint() + row_bytes
    up_row = up.iterator.toint() + row_bytes
    d_gate_row = d_gate.iterator.toint() + row_bytes
    d_up_row = d_up.iterator.toint() + row_bytes
    hidden_row = hidden_pairs = None
    if cutlass.const_expr(recompute_shared):
        hidden_row = hidden_shared.iterator.toint() + row_bytes
    gate_next = cute.make_rmem_tensor((PAIRS_PER_BLOCK,), Uint32)
    up_next = cute.make_rmem_tensor((PAIRS_PER_BLOCK,), Uint32)
    # Subtile 0's context while the MMA still runs.
    _load_context_block(gate_row, gate_next)
    _load_context_block(up_row, up_next)

    acc_pipeline.consumer_wait(acc_consumer_state)
    for subtile in cutlass.range_constexpr(DSWIGLU_SUBTILES):
        cute.copy(tiled_copy_t2r, tTR_tAcc[(None, None, None, subtile)], tTR_rAcc)
        cute.arch.fence_view_async_tmem_load()
        _tmem_store_32x32b_x16(
            lane_tmem + Int32(DSWIGLU_STAGE_TMEM_COLUMN + 16 * subtile + DSWIGLU_STAGE_TMEM_GAP * (subtile // 4)),
            [cvt_bf16x2(tTR_rAcc[2 * pair], tTR_rAcc[2 * pair + 1]) for pair in range(PAIRS_PER_BLOCK)],
        )
    _tmem_wait_store()
    with cute.arch.elect_one():
        acc_pipeline.consumer_release(acc_consumer_state)

    gate_pairs = cute.make_rmem_tensor((PAIRS_PER_BLOCK,), Uint32)
    up_pairs = cute.make_rmem_tensor((PAIRS_PER_BLOCK,), Uint32)
    d_gate_pairs = cute.make_rmem_tensor((PAIRS_PER_BLOCK,), Uint32)
    d_up_pairs = cute.make_rmem_tensor((PAIRS_PER_BLOCK,), Uint32)
    if cutlass.const_expr(recompute_shared):
        hidden_pairs = cute.make_rmem_tensor((PAIRS_PER_BLOCK,), Uint32)
    for subtile in cutlass.range(subtiles, unroll=1):
        for k in cutlass.range_constexpr(PAIRS_PER_BLOCK):
            gate_pairs[k] = gate_next[k]
            up_pairs[k] = up_next[k]
        if subtile + Int32(1) < subtiles:
            _load_context_block(gate_row + Int64((subtile + Int32(1)) * Int32(2 * BLOCK_ELEMENTS)), gate_next)
            _load_context_block(up_row + Int64((subtile + Int32(1)) * Int32(2 * BLOCK_ELEMENTS)), up_next)
        dh = _tmem_load_32x32b_x16(lane_tmem + Int32(DSWIGLU_STAGE_TMEM_COLUMN) + subtile * Int32(16) + (subtile >> Int32(2)) * Int32(DSWIGLU_STAGE_TMEM_GAP))
        for pair in cutlass.range_constexpr(PAIRS_PER_BLOCK):
            g_lo = (gate_pairs[pair] << Uint32(16)).bitcast(Float32)
            u_lo = (up_pairs[pair] << Uint32(16)).bitcast(Float32)
            g_hi = (gate_pairs[pair] & Uint32(0xFFFF0000)).bitcast(Float32)
            u_hi = (up_pairs[pair] & Uint32(0xFFFF0000)).bitcast(Float32)
            d_gate_low, d_up_low = _shared_glu_backward(g_lo, u_lo, (dh[pair] << Uint32(16)).bitcast(Float32), limit, clamped, situ, situ_beta1, situ_beta2)
            d_gate_high, d_up_high = _shared_glu_backward(
                g_hi, u_hi, (dh[pair] & Uint32(0xFFFF0000)).bitcast(Float32), limit, clamped, situ, situ_beta1, situ_beta2
            )
            d_gate_pairs[pair] = cvt_bf16x2(d_gate_low, d_gate_high)
            d_up_pairs[pair] = cvt_bf16x2(d_up_low, d_up_high)
            if cutlass.const_expr(recompute_shared):
                if cutlass.const_expr(clamped):
                    g_lo = cute.arch.fmin(g_lo, limit)
                    g_hi = cute.arch.fmin(g_hi, limit)
                    u_lo = cute.arch.fmin(cute.arch.fmax(u_lo, -limit), limit)
                    u_hi = cute.arch.fmin(cute.arch.fmax(u_hi, -limit), limit)
                hidden_pairs[pair] = cvt_bf16x2(
                    glu_forward(g_lo, u_lo, situ, situ_beta1, situ_beta2),
                    glu_forward(g_hi, u_hi, situ, situ_beta1, situ_beta2),
                )
        subtile_bytes = Int64(subtile * Int32(2 * BLOCK_ELEMENTS))
        for chunk in cutlass.range_constexpr(4):
            _store_global_v4(d_gate_row + subtile_bytes + Int64(16 * chunk), [d_gate_pairs[4 * chunk + k] for k in range(4)])
            _store_global_v4(d_up_row + subtile_bytes + Int64(16 * chunk), [d_up_pairs[4 * chunk + k] for k in range(4)])
            if cutlass.const_expr(recompute_shared):
                _store_global_v4(hidden_row + subtile_bytes + Int64(16 * chunk), [hidden_pairs[4 * chunk + k] for k in range(4)])
    acc_consumer_state.advance()
    # Every thread's global stores before the caller's readiness arrival (async-proxy readers: the TMA loads).
    _fence_proxy_async_global()
    named_barrier_sync_unaligned(epilogue_barrier)
    return acc_consumer_state


class _Mxfp8BwdBase:
    # Compile time: H or I may end in a 128-wide tail tile; the MXFP8 backward sets it per variant.
    has_tail = True
    # Compile time: SiTU-GLU instead of SwiGLU; the MXFP8 backward sets it per variant.
    is_situ = False
    # Compile time: recompute shared FC1 inside the backward megakernel.
    recompute_shared_context = False

    def __init__(self, *, is_clamped: bool) -> None:
        # Only the presence of a clamp is compile time, never its value.
        self.is_clamped = is_clamped
        self.abt = gemm._Bf16Gemm()
        self.atb = gemm._Bf16Gemm()

    @cute.jit
    def _gemm_geometry(
        self,
        kind: Int32,
        macro: Int32,
        generation: Int32,
        local: Int32,
        num_tokens: Int32,
        tokens_per_expert: cute.Tensor,
        expert_prefix: cute.Tensor,
        expert_valid_end: cute.Tensor,
        use_prefix: Int32,
        *,
        num_local_tokens: Int32,
        hidden_size: Int32,
        intermediate_size: Int32,
        num_local_experts: Int32,
        macrobatch_size: Int32,
        minibatch_size: Int32,
    ):
        """Return valid, expert, macro-local M/N tile, global K range, first (shared tasks only)."""
        if cutlass.const_expr(self.has_tail):
            intermediate_blocks = _ceil_div_i32(intermediate_size, Int32(256))
            hidden_blocks = _ceil_div_i32(hidden_size, Int32(256))
        else:
            intermediate_blocks = intermediate_size // Int32(256)
            hidden_blocks = hidden_size // Int32(256)
        valid = Int32(0)
        expert = Int32(0)
        row = Int32(0)
        column = Int32(0)
        k_start = Int32(0)
        k_end = Int32(0)
        first = Int32(1)
        columns = intermediate_blocks
        if kind == Int32(SHARED_GATE_UP_DGRAD):
            columns = hidden_blocks
        if _is_wgrad_kind(kind) != Int32(0):
            rows = intermediate_blocks
            columns = hidden_blocks
            if kind == Int32(SHARED_WGRAD_DOWN):
                rows = hidden_blocks
                columns = intermediate_blocks
            k_end = Int32(num_local_tokens)
            if k_start < k_end:
                valid = Int32(1)
                row, column = swizzled_tile(rows, columns, local)
        else:
            rows = Int32(num_local_tokens // MLP_TILE_M)
            if local < rows * columns:
                valid = Int32(1)
                row, column = swizzled_tile(rows, columns, local)
        return valid, expert, row, column, k_start, k_end, first

    @cute.jit
    def _wait_task_operands(
        self,
        kind: Int32,
        macro: Int32,
        generation: Int32,
        row: Int32,
        num_tokens: Int32,
        d_y_ready,
        d_gate_up_ready,
        replayed_x_ready,
        *,
        num_local_tokens: Int32,
        hidden_size: Int32,
        intermediate_size: Int32,
        macrobatch_size: Int32,
        minibatch_size: Int32,
    ):
        swiglu_columns = intermediate_size // Int32(128)
        dispatch_columns = _ceil_div_i32(hidden_size, Int32(512))
        if kind == Int32(REPLAY_GATE) or kind == Int32(REPLAY_UP) or kind == Int32(ROUTED_DOWN_DGRAD):
            rows = cutlass.min(Int32(minibatch_size), num_tokens - generation * Int32(minibatch_size))
            required = _ceil_div_i32(rows, Int32(128)) * dispatch_columns
            if kind == Int32(ROUTED_DOWN_DGRAD):
                _counter_wait_gpu(d_y_ready, generation, required)
            else:
                _counter_wait_gpu(replayed_x_ready, generation, required)
        elif kind == Int32(SHARED_GATE_UP_DGRAD):
            _counter_wait_gpu(d_gate_up_ready, row, swiglu_columns * Int32(2))
        elif kind == Int32(ROUTED_GATE_UP_DGRAD):
            _counter_wait_gpu(d_gate_up_ready, Int32(num_local_tokens // 256) + macro * Int32(macrobatch_size // 256) + row, swiglu_columns * Int32(2))

    @cute.jit
    def _wait_wgrad_operands(
        self,
        kind: Int32,
        macro: Int32,
        wait_row_block: Int32,
        wait_minibatch: Int32,
        row: Int32,
        num_tokens: Int32,
        d_y_ready,
        d_gate_up_ready,
        replayed_x_ready,
        *,
        num_local_tokens: Int32,
        hidden_size: Int32,
        intermediate_size: Int32,
        minibatch_size: Int32,
    ):
        swiglu_columns = intermediate_size // Int32(128)
        if wait_row_block != Int32(0):
            if kind == Int32(SHARED_WGRAD_GATE) or kind == Int32(SHARED_WGRAD_UP):
                _counter_wait_gpu(d_gate_up_ready, row // Int32(256), swiglu_columns * Int32(2))
            elif cutlass.const_expr(self.recompute_shared_context):
                if kind == Int32(SHARED_WGRAD_DOWN):
                    _counter_wait_gpu(d_gate_up_ready, row // Int32(256), swiglu_columns * Int32(2))

    @cute.jit
    def _run_one_gemm(
        self,
        collective,
        tiled_mma,
        a_atom,
        a_tensor,
        b_atom,
        b_tensor,
        a2_atom,
        a2_tensor,
        b2_atom,
        b2_tensor,
        d_atom,
        d_tensor,
        sA,
        sB,
        sD,
        epi_tile,
        acc_ptr,
        ab_pipeline,
        acc_pipeline,
        ab_producer_state,
        ab_consumer_state,
        acc_producer_state,
        acc_consumer_state,
        thread: Int32,
        warp: Int32,
        cta_rank: Int32,
        kind: Int32,
        macro: Int32,
        generation: Int32,
        row: Int32,
        column: Int32,
        k_start: Int32,
        k_end: Int32,
        num_tokens: Int32,
        d_y_ready,
        d_gate_up_ready,
        replayed_x_ready,
        d_hidden_ready,
        d_x_ready,
        replayed_gate_up_ready,
        routed_buffers_done,
        is_wgrad: cutlass.Constexpr,
        second: cutlass.Constexpr,
        d_add_atom=None,
        d_add_tensor=None,
        first_contribution: Int32 = 1,
        dswiglu=None,
        *,
        num_local_tokens: Int32,
        hidden_size: Int32,
        intermediate_size: Int32,
        macrobatch_size: Int32,
        minibatch_size: Int32,
    ):
        """One BF16 GEMM task on the shared A/B ring and accumulator stage, by warp role: the AB
        producer warp waits for the operands and loads the K tiles, the UMMA warp of the leader CTA
        issues the MMAs, the epilogue warps store D and thread 0 arrives on the task's readiness
        counters after the stores complete.  ``second``: a second operand pair continues the same
        accumulator (dgrad Gate + Up).  ``d_add_atom`` / ``d_add_tensor``: a Wgrad's reduce-add
        destination, used for every contribution but a ``first_contribution``.  ``dswiglu`` (the shared
        Down dgrad with the BF16 Gate / Up context): gate, up, d_gate, d_up (``_store_acc_shared_dswiglu``'s
        outputs), the activation's limit and SiTU betas; dH is then never stored (``d_atom`` unused) and the task
        arrives on ``d_gate_up_ready`` for its row block instead of on ``d_hidden_ready``."""
        if cutlass.const_expr(self.has_tail):
            intermediate_blocks = _ceil_div_i32(intermediate_size, Int32(256))
        else:
            intermediate_blocks = intermediate_size // Int32(256)
        k_tiles = Int32(cute.size(a_tensor, mode=[1]) // 64)
        first_tiles = k_tiles
        if cutlass.const_expr(second):
            k_tiles = k_tiles * Int32(2)
        if cutlass.const_expr(is_wgrad):
            k_tiles = (k_end - k_start) // Int32(64)
        if warp == Int32(AB_TMA_PRODUCER_WARP):
            thr_mma = tiled_mma.get_slice(cta_rank)
            k_offset = Int32(0)
            if cutlass.const_expr(is_wgrad):
                k_offset = k_start
            a_base = cute.domain_offset((Int32(0), k_offset), a_tensor)
            b_base = cute.domain_offset((Int32(0), k_offset), b_tensor)
            a_tile = cute.local_tile(a_base, (256, 64), (row, None))
            b_tile = cute.local_tile(b_base, (256, 64), (column, None))
            copy_A = gemm._make_tma_block_load_fn(a_atom, thr_mma.partition_A(a_tile), sA)
            copy_B = gemm._make_tma_block_load_fn(b_atom, thr_mma.partition_B(b_tile), sB)
            if cutlass.const_expr(second):
                a2_tile = cute.local_tile(a2_tensor, (256, 64), (row, None))
                b2_tile = cute.local_tile(b2_tensor, (256, 64), (column, None))
                copy_A2 = gemm._make_tma_block_load_fn(a2_atom, thr_mma.partition_A(a2_tile), sA)
                copy_B2 = gemm._make_tma_block_load_fn(b2_atom, thr_mma.partition_B(b2_tile), sB)
            if cutlass.const_expr(not is_wgrad):
                with cute.arch.elect_one():
                    self._wait_task_operands(
                        kind,
                        macro,
                        generation,
                        row,
                        num_tokens,
                        d_y_ready,
                        d_gate_up_ready,
                        replayed_x_ready,
                        num_local_tokens=num_local_tokens,
                        hidden_size=hidden_size,
                        intermediate_size=intermediate_size,
                        macrobatch_size=macrobatch_size,
                        minibatch_size=minibatch_size,
                    )
                cute.arch.sync_warp()
            # QuACK load_tma form with the Wgrad boundary-wait hook per K64 tile.
            peek_empty_status = Boolean(True)
            if k_tiles > Int32(0):
                peek_empty_status = ab_pipeline.producer_try_acquire(ab_producer_state)
            # Shared Wgrad waits only when a K64 load first touches a producing M256 row block.
            row_block_tiles = Int32(256 // 64)
            origin_tile = k_start // Int32(64)
            next_row_block_tile = row_block_tiles - origin_tile % row_block_tiles
            operand_row = k_start
            for k in cutlass.range(k_tiles, unroll=1):
                if cutlass.const_expr(is_wgrad):
                    wait_row_block = Int32(0)
                    if k == Int32(0):
                        wait_row_block = Int32(1)
                    if k == next_row_block_tile:
                        wait_row_block = Int32(1)
                        next_row_block_tile = next_row_block_tile + row_block_tiles
                    if wait_row_block != Int32(0):
                        with cute.arch.elect_one():
                            self._wait_wgrad_operands(
                                kind,
                                macro,
                                wait_row_block,
                                Int32(0),
                                operand_row,
                                num_tokens,
                                d_y_ready,
                                d_gate_up_ready,
                                replayed_x_ready,
                                num_local_tokens=num_local_tokens,
                                hidden_size=hidden_size,
                                intermediate_size=intermediate_size,
                                minibatch_size=minibatch_size,
                            )
                        cute.arch.sync_warp()
                    operand_row = operand_row + Int32(64)
                ab_pipeline.producer_acquire(ab_producer_state, peek_empty_status)
                tma_bar_ptr = ab_pipeline.producer_get_barrier(ab_producer_state)
                stage = ab_producer_state.index
                if cutlass.const_expr(second):
                    if k < first_tiles:
                        copy_A(src_idx=k, dst_idx=stage, tma_bar_ptr=tma_bar_ptr)
                        copy_B(src_idx=k, dst_idx=stage, tma_bar_ptr=tma_bar_ptr)
                    else:
                        copy_A2(src_idx=k - first_tiles, dst_idx=stage, tma_bar_ptr=tma_bar_ptr)
                        copy_B2(src_idx=k - first_tiles, dst_idx=stage, tma_bar_ptr=tma_bar_ptr)
                else:
                    copy_A(src_idx=k, dst_idx=stage, tma_bar_ptr=tma_bar_ptr)
                    copy_B(src_idx=k, dst_idx=stage, tma_bar_ptr=tma_bar_ptr)
                ab_pipeline.producer_commit(ab_producer_state)
                ab_producer_state.advance()
                peek_empty_status = Boolean(True)
                if k + Int32(1) < k_tiles:
                    peek_empty_status = ab_pipeline.producer_try_acquire(ab_producer_state)
        elif warp == Int32(UMMA_PRODUCER_WARP) and cta_rank == Int32(0):
            fragment_A = tiled_mma.make_fragment_A(sA)
            fragment_B = tiled_mma.make_fragment_B(sB)
            fake = tiled_mma.make_fragment_C(cute.append(tiled_mma.partition_shape_C(collective.mma_tiler[:2]), 1))
            accumulator = cute.make_tensor(acc_ptr, fake.layout)[None, None, None, 0]
            # QuACK MMA mainloop (peek full, MMA, tcgen05.commit release, acc commit).
            if cutlass.const_expr(self.recompute_shared_context):
                ab_consumer_state, acc_producer_state, mma_after = gemm._Bf16Gemm.mma(
                    collective,
                    ab_pipeline,
                    acc_pipeline,
                    ab_consumer_state,
                    acc_producer_state,
                    tiled_mma,
                    fragment_A,
                    fragment_B,
                    accumulator,
                    k_tiles,
                    cta_rank == Int32(0),
                    cta_rank,
                )
            else:
                ab_consumer_state, acc_producer_state, mma_after = self.abt.mma(
                    ab_pipeline,
                    acc_pipeline,
                    ab_consumer_state,
                    acc_producer_state,
                    tiled_mma,
                    fragment_A,
                    fragment_B,
                    accumulator,
                    k_tiles,
                    cta_rank == Int32(0),
                    cta_rank,
                )
        elif warp <= Int32(EPILOGUE_WARP_LAST):
            fake = tiled_mma.make_fragment_C(cute.append(tiled_mma.partition_shape_C(collective.mma_tiler[:2]), 1))
            acc_tensor = cute.make_tensor(acc_ptr, fake.layout)
            t2r, acc_partition, r_acc = gemm._Bf16Gemm.epilog_tmem_copy_and_partition(collective, thread, acc_tensor, epi_tile, True)
            if cutlass.const_expr(dswiglu is not None):
                # The shared Down dgrad of the BF16 Gate / Up context: the SwiGLU backward in the epilogue, dH never
                # stored, no SwiGLU task.
                if cutlass.const_expr(self.recompute_shared_context):
                    gate, up, d_gate, d_up, hidden_shared, swiglu_limit, situ_beta1, situ_beta2 = dswiglu
                    dswiglu_outputs = [gate, up, d_gate, d_up, hidden_shared]
                else:
                    gate, up, d_gate, d_up, swiglu_limit, situ_beta1, situ_beta2 = dswiglu
                    dswiglu_outputs = [gate, up, d_gate, d_up]
                acc_consumer_state = _store_acc_shared_dswiglu(
                    t2r,
                    cute.group_modes(acc_partition[None, None, None, None, None, 0], 3, 5),
                    r_acc,
                    acc_pipeline,
                    acc_consumer_state,
                    Int32(acc_ptr.toint()),
                    thread,
                    collective.epilogue_barrier,
                    row * Int32(2) + cta_rank,
                    column,
                    intermediate_size,
                    dswiglu_outputs,
                    swiglu_limit,
                    self.is_clamped,
                    self.is_situ,
                    self.has_tail,
                    situ_beta1,
                    situ_beta2,
                    recompute_shared=self.recompute_shared_context,
                    replayed_shared_ready=d_hidden_ready,
                )
                if thread == Int32(0):
                    # This CTA's 128 x 128 SwiGLU blocks (two, one in a tail tile) on the row block, which the shared
                    # Gate / Up dgrad and Wgrads wait for (2 x I / 128 per row block, the SwiGLU task's one per tile).
                    blocks = Int32(2)
                    if cutlass.const_expr(self.has_tail):
                        if (column * Int32(2) + Int32(1)) * Int32(SWIGLU_TILE_N) >= intermediate_size:
                            blocks = Int32(1)
                    _red_release_add_gpu((d_gate_up_ready.iterator + row).toint(), blocks)
            else:
                r_d = cute.make_rmem_tensor(r_acc.shape, Float32)
                # The destination's dtype comes from the collective: a Wgrad accumulating into a
                # float32 main_grad writes the FP32 accumulator straight out, every other task
                # rounds to bfloat16.
                d_dtype = collective.d_dtype_expected
                r2s, r_d_partition, s_d_partition = gemm._Bf16Gemm.epilog_smem_store_and_partition(
                    collective, t2r, collective.d_layout, d_dtype, r_d, sD, thread
                )
                acc_partition = cute.group_modes(acc_partition[None, None, None, None, None, 0], 3, 5)
                acc_pipeline.consumer_wait(acc_consumer_state)
                if cutlass.const_expr(d_dtype is Float32):
                    # Accumulating into a float32 main_grad: every contribution is a reduce-add, and
                    # the accumulator goes out a subtile at a time rather than all eight at once.
                    assert d_add_atom is not None, "a float32 D is a main_grad, always accumulated"
                    copy_D_add, _, _ = gemm._Bf16Gemm.epilog_gmem_copy_and_partition(
                        collective,
                        d_add_atom,
                        d_add_tensor,
                        collective.cta_tile_shape_mnk[:2],
                        epi_tile,
                        sD,
                        (row * Int32(2) + cta_rank, column, Int32(0), Int32(0)),
                    )
                    gemm.store_acc_fp32(
                        collective, t2r, r2s, acc_partition, r_acc, r_d_partition, s_d_partition, copy_D_add, thread, acc_pipeline, acc_consumer_state
                    )
                    acc_consumer_state.advance()
                else:
                    # QuACK accumulator hand-off: wait full, load eight N32 fragments,
                    # release TMEM on the last one (per-warp elect, both CTAs), advance.
                    registers = cute.make_rmem_tensor(cute.append(r_d_partition.shape, 8), d_dtype)
                    for subtile in cutlass.range_constexpr(8):
                        if cutlass.const_expr(self.recompute_shared_context):
                            gemm._Bf16Gemm.epi_load_acc_subtile(
                                collective, t2r, r2s, acc_partition, r_acc, r_d_partition, (0, subtile), acc_pipeline, acc_consumer_state, 7
                            )
                        else:
                            self.abt.epi_load_acc_subtile(t2r, r2s, acc_partition, r_acc, r_d_partition, (0, subtile), acc_pipeline, acc_consumer_state, 7)
                        registers[None, None, None, subtile].store(r_d_partition.load().to(d_dtype))
                    acc_consumer_state.advance()
                    copy_D, _, _ = gemm._Bf16Gemm.epilog_gmem_copy_and_partition(
                        collective, d_atom, d_tensor, collective.cta_tile_shape_mnk[:2], epi_tile, sD, (row * Int32(2) + cta_rank, column, Int32(0), Int32(0))
                    )
                    if cutlass.const_expr(d_add_atom is not None):
                        copy_D_add, _, _ = gemm._Bf16Gemm.epilog_gmem_copy_and_partition(
                            collective,
                            d_add_atom,
                            d_add_tensor,
                            collective.cta_tile_shape_mnk[:2],
                            epi_tile,
                            sD,
                            (row * Int32(2) + cta_rank, column, Int32(0), Int32(0)),
                        )
                        gemm.store_acc_all(
                            collective, registers, r2s, s_d_partition, copy_D, thread, copy_D_add=copy_D_add, first_contribution=first_contribution
                        )
                    else:
                        gemm.store_acc_all(collective, registers, r2s, s_d_partition, copy_D, thread)
                if cutlass.const_expr(not is_wgrad):
                    if kind == Int32(SHARED_DOWN_DGRAD):
                        gemm.finish_store(thread)
                        if thread == Int32(0):
                            _counter_arrive_gpu(d_hidden_ready, row * intermediate_blocks + column)
                    elif cutlass.const_expr(self.recompute_shared_context):
                        if kind == Int32(REPLAY_SHARED_GATE) or kind == Int32(REPLAY_SHARED_UP):
                            gemm.finish_store(thread)
                            if thread == Int32(0):
                                _fence_proxy_async_global()
                                _counter_arrive_release_gpu(d_hidden_ready, row * intermediate_blocks + column)
        return ab_producer_state, ab_consumer_state, acc_producer_state, acc_consumer_state


@cute.kernel
def _zero_empty_routed_wgrads(
    gate: cute.Tensor,
    up: cute.Tensor,
    down: cute.Tensor,
    counts: cute.Tensor,
    hidden_size: Int32,
    intermediate_size: Int32,
    num_local_experts: Int32,
    fc1_rows: Int32,
):
    """Zeroes the routed weight gradients of experts without rows (grid y = expert, grid-stride
    over the elements along x).

    ``fc1_rows``: the rows per expert of the Gate and Up buffers -- ``intermediate_size``, or twice
    that when they are one combined FC1 buffer passed under both names (zeroed twice, harmlessly).
    Down's are always ``intermediate_size`` columns of ``hidden_size`` rows.
    """
    expert = cute.arch.block_idx()[1]
    if counts[expert] == Int32(0):
        fc1_elements = Int64(hidden_size) * Int64(fc1_rows)
        down_elements = Int64(hidden_size) * Int64(intermediate_size)
        flat_gate = cute.make_tensor(gate.iterator, cute.make_layout(Int64(num_local_experts) * fc1_elements))
        flat_up = cute.make_tensor(up.iterator, cute.make_layout(Int64(num_local_experts) * fc1_elements))
        flat_down = cute.make_tensor(down.iterator, cute.make_layout(Int64(num_local_experts) * down_elements))
        # CuTe 4.5.2 range lowering requires Int32; keep wide grid-stride math.
        idx = Int64(cute.arch.block_idx()[0]) * Int64(256) + Int64(cute.arch.thread_idx()[0])
        element = idx
        while element < fc1_elements:
            offset = Int64(expert) * fc1_elements + Int64(element)
            flat_gate[offset] = BFloat16(0)
            flat_up[offset] = BFloat16(0)
            element += Int64(128 * 256)
        element = idx
        while element < down_elements:
            flat_down[Int64(expert) * down_elements + Int64(element)] = BFloat16(0)
            element += Int64(128 * 256)
