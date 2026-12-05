# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Deterministic reduction kernel for safe-gate parameter gradients (d_a_log, d_dt_bias)
whose per-tile partials were accumulated directly inside ``kda_bprop_f16``'s
compute2 warp group.

Because ``dGate -> dg_raw`` is computed in registers before TMA-storing ``dG``,
the entire ``frost_channel_gate_bwd_partial`` kernel (3 full [T, H, D] HBM passes)
is eliminated. Only this tiny [HO] CTA reduction over ``1..16`` tile slots remains.
"""

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.experimental.primitives as nvvm

from cudnn.frost.tile_dsl.barrier import wait_on_dependent_grids
from cudnn.frost.tile_dsl.pointwise import lane_group_sum

USE_PDL = True

MODE_UNCUT = 0
MODE_CHAIN = 1
MODE_UNCUT_TAIL = 2
MODE_UNCUT_RAGGED = 3
MODE_UNCUT_TAIL_RAGGED = 4


@cute.kernel
def fused_channel_gate_bwd_sum(
    d_k: cutlass.Constexpr[int],
    mode: cutlass.Constexpr[int],
    mPartA: cute.Tensor | None,
    mPartDt: cute.Tensor | None,
    mDA: cute.Tensor | None,
    mDDt: cute.Tensor | None,
    h_o: cutlass.Int32,
    n_base_slots: cutlass.Int32,
    mChainMainRows: cute.Tensor | None,
    chain_num_seqs: cutlass.Int32,
    mTailEnable: cute.Tensor | None,
    tail_batch_base: cutlass.Int32,
    tail_first_head_lo: cutlass.Int32,
    mRaggedEnable: cute.Tensor | None,
    mRaggedMainRows: cute.Tensor | None,
    ragged_num_seqs: cutlass.Int32,
) -> None:
    """Grid (HO,), block (d_k,): deterministically reduces tile partials for
    head ``h = blockIdx.x``, channel ``d = threadIdx.x`` in strict slot order."""
    n_warps = (d_k + 31) // 32
    if cutlass.const_expr(USE_PDL):
        wait_on_dependent_grids()
    h = cutlass.Int32(cute.arch.block_idx()[0])
    d = cutlass.Int32(cute.arch.thread_idx()[0])
    warp_id = d // cutlass.Int32(32)
    lane_idx = d % cutlass.Int32(32)
    row_step = h_o * cutlass.Int32(d_k)
    col_off = h * cutlass.Int32(d_k) + d

    acc_a = cutlass.Float32(0.0)
    acc_dt = cutlass.Float32(0.0)

    if d < cutlass.Int32(d_k):
        if cutlass.const_expr(mode == MODE_UNCUT):
            s = cutlass.Int32(0)
            while s < n_base_slots:
                idx = s * row_step + col_off
                if cutlass.const_expr(mPartA is not None):
                    acc_a = acc_a + mPartA[idx]
                if cutlass.const_expr(mPartDt is not None):
                    acc_dt = acc_dt + mPartDt[idx]
                s = s + cutlass.Int32(1)
        elif cutlass.const_expr(mode == MODE_CHAIN):
            n_slots = cutlass.Int32(mChainMainRows[chain_num_seqs]) // h_o
            s = cutlass.Int32(0)
            while s < n_slots:
                idx = s * row_step + col_off
                if cutlass.const_expr(mPartA is not None):
                    acc_a = acc_a + mPartA[idx]
                if cutlass.const_expr(mPartDt is not None):
                    acc_dt = acc_dt + mPartDt[idx]
                s = s + cutlass.Int32(1)
        elif cutlass.const_expr(mode == MODE_UNCUT_RAGGED):
            ragged_on = cutlass.Int32(mRaggedEnable[0]) != cutlass.Int32(0)
            n_slots = (cutlass.Int32(mRaggedMainRows[ragged_num_seqs]) // h_o) if ragged_on else n_base_slots
            s = cutlass.Int32(0)
            while s < n_slots:
                idx = s * row_step + col_off
                if cutlass.const_expr(mPartA is not None):
                    acc_a = acc_a + mPartA[idx]
                if cutlass.const_expr(mPartDt is not None):
                    acc_dt = acc_dt + mPartDt[idx]
                s = s + cutlass.Int32(1)
        elif cutlass.const_expr(mode == MODE_UNCUT_TAIL):
            tail_on = cutlass.Int32(mTailEnable[0]) != cutlass.Int32(0)
            if tail_on:
                p_end = (tail_batch_base + cutlass.Int32(1)) if h < tail_first_head_lo else tail_batch_base
                s = cutlass.Int32(0)
                while s < p_end:
                    idx = s * row_step + col_off
                    if cutlass.const_expr(mPartA is not None):
                        acc_a = acc_a + mPartA[idx]
                    if cutlass.const_expr(mPartDt is not None):
                        acc_dt = acc_dt + mPartDt[idx]
                    s = s + cutlass.Int32(1)
                t_start = (cutlass.Int32(mChainMainRows[1]) // h_o) if h < tail_first_head_lo else cutlass.Int32(0)
                t_end = cutlass.Int32(mChainMainRows[chain_num_seqs]) // h_o
                p = t_start
                while p < t_end:
                    idx = (n_base_slots + p) * row_step + col_off
                    if cutlass.const_expr(mPartA is not None):
                        acc_a = acc_a + mPartA[idx]
                    if cutlass.const_expr(mPartDt is not None):
                        acc_dt = acc_dt + mPartDt[idx]
                    p = p + cutlass.Int32(1)
            else:
                s = cutlass.Int32(0)
                while s < n_base_slots:
                    idx = s * row_step + col_off
                    if cutlass.const_expr(mPartA is not None):
                        acc_a = acc_a + mPartA[idx]
                    if cutlass.const_expr(mPartDt is not None):
                        acc_dt = acc_dt + mPartDt[idx]
                    s = s + cutlass.Int32(1)
        else:
            # MODE_UNCUT_TAIL_RAGGED
            ragged_on = cutlass.Int32(mRaggedEnable[0]) != cutlass.Int32(0)
            if ragged_on:
                n_slots = cutlass.Int32(mRaggedMainRows[ragged_num_seqs]) // h_o
                s = cutlass.Int32(0)
                while s < n_slots:
                    idx = s * row_step + col_off
                    if cutlass.const_expr(mPartA is not None):
                        acc_a = acc_a + mPartA[idx]
                    if cutlass.const_expr(mPartDt is not None):
                        acc_dt = acc_dt + mPartDt[idx]
                    s = s + cutlass.Int32(1)
            else:
                tail_on = cutlass.Int32(mTailEnable[0]) != cutlass.Int32(0)
                if tail_on:
                    p_end = (tail_batch_base + cutlass.Int32(1)) if h < tail_first_head_lo else tail_batch_base
                    s = cutlass.Int32(0)
                    while s < p_end:
                        idx = s * row_step + col_off
                        if cutlass.const_expr(mPartA is not None):
                            acc_a = acc_a + mPartA[idx]
                        if cutlass.const_expr(mPartDt is not None):
                            acc_dt = acc_dt + mPartDt[idx]
                        s = s + cutlass.Int32(1)
                    t_start = (cutlass.Int32(mChainMainRows[1]) // h_o) if h < tail_first_head_lo else cutlass.Int32(0)
                    t_end = cutlass.Int32(mChainMainRows[chain_num_seqs]) // h_o
                    p = t_start
                    while p < t_end:
                        idx = (n_base_slots + p) * row_step + col_off
                        if cutlass.const_expr(mPartA is not None):
                            acc_a = acc_a + mPartA[idx]
                        if cutlass.const_expr(mPartDt is not None):
                            acc_dt = acc_dt + mPartDt[idx]
                        p = p + cutlass.Int32(1)
                else:
                    s = cutlass.Int32(0)
                    while s < n_base_slots:
                        idx = s * row_step + col_off
                        if cutlass.const_expr(mPartA is not None):
                            acc_a = acc_a + mPartA[idx]
                        if cutlass.const_expr(mPartDt is not None):
                            acc_dt = acc_dt + mPartDt[idx]
                        s = s + cutlass.Int32(1)

    if cutlass.const_expr(mDDt is not None):
        if d < cutlass.Int32(d_k):
            mDDt[h, d] = acc_dt.to(mDDt.element_type)
    if cutlass.const_expr(mDA is not None):
        sWa = cutlass.Array(cutlass.Float32, n_warps, space=cutlass.AddressSpace.smem, alignment=16)
        va = lane_group_sum(acc_a, 32)
        if lane_idx == 0:
            sWa[warp_id] = va
        nvvm.barrier_cta_sync()
        if d == 0:
            col = sWa[0]
            for w in cutlass.range_constexpr(1, n_warps):
                col = col + sWa[w]
            mDA[h] = col.to(mDA.element_type)


fused_channel_gate_bwd_sum.set_name_prefix("cudnn", remove_cutlass_symbol=False)


@cute.jit
def fused_channel_gate_bwd_sum_launch(
    d_k: cutlass.Constexpr[int],
    mode: cutlass.Constexpr[int],
    part_a: cute.Tensor | None,
    part_dt: cute.Tensor | None,
    d_a_log: cute.Tensor | None,
    d_dt_bias: cute.Tensor | None,
    h_o: cutlass.Int32,
    n_base_slots: cutlass.Int32,
    chain_main_rows: cute.Tensor | None,
    chain_num_seqs: cutlass.Int32,
    tail_enable: cute.Tensor | None,
    tail_batch_base: cutlass.Int32,
    tail_first_head_lo: cutlass.Int32,
    ragged_enable: cute.Tensor | None,
    ragged_main_rows: cute.Tensor | None,
    ragged_num_seqs: cutlass.Int32,
    stream: cuda.CUstream,
):
    if cutlass.const_expr(d_a_log is not None or d_dt_bias is not None):
        fused_channel_gate_bwd_sum(
            d_k,
            mode,
            part_a,
            part_dt,
            d_a_log,
            d_dt_bias,
            h_o,
            n_base_slots,
            chain_main_rows,
            chain_num_seqs,
            tail_enable,
            tail_batch_base,
            tail_first_head_lo,
            ragged_enable,
            ragged_main_rows,
            ragged_num_seqs,
        ).launch(grid=(h_o, 1, 1), block=(((d_k + 31) // 32) * 32, 1, 1), stream=stream, use_pdl=USE_PDL)
