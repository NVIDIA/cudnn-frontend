# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT

"""sm100 general block-scale GEMM kernel: scales of any dtype and block shape, persistent + CLC scheduler.

The block-scaled MMA kinds read 1x16 / 1x32 swizzled scale factors only. This template instead issues the
plain ``tcgen05.mma`` on the raw operands into a PARTIAL TMEM accumulator, one promotion window at a time
(the K extent over which every scale is constant). Promotion warps then read that partial back and fold
``partial * scale_a[m // block_m, k // block_k] * scale_b[k // block_k, n // block_n]`` into the tile's running
sum, which reaches the MAIN TMEM accumulator that the epilogue drains. Loading A/B, the tile scheduler and the
epilogue are the ones of sm100_block_scale_matmul.py.

The promotion warps come in ``num_promo_groups`` warpgroups. A thread owns one TMEM lane, as an epilogue
thread does, and its group's share of the accumulator columns, so a window costs each warp only that share of
the TMEM reads and of the arithmetic: the promotion of a window has to finish within the MMA of the next one.

Where the running sum lives (``promo_in_registers``):

* in the promotion threads' registers when a thread's share fits (one fp32 per column): a window then costs one
  ``tcgen05.ld`` of the partial and packed FMAs, and the sum is stored to the main accumulator once, after the
  tile's last window;
* in the main accumulator itself otherwise: every window reads the partial and the main back and stores their
  scaled sum.

An accumulator of which two fill TMEM (256 columns) keeps no main stage when its sum fits in registers
(``acc_in_partial``): two partial buffers alternate between the windows across tiles, and the promotion warps store
a tile's sum into the buffer of its last window, where the epilogue drains it while the MMA runs the next tile's
first window into the other buffer. The MMA waits for that drain before the next tile's second window."""

from __future__ import annotations

from functools import lru_cache
from typing import Callable

import cutlass.experimental.primitives as nvvm
from cudnn.gemm.frost.tile_helpers import (
    cluster_split_k_reduce,
    epi_subtile_spans as _epi_subtile_spans,
    l2_swizzle_tile as _l2_swizzle_tile,
    tcgen05_alloc as _tcgen05_alloc,
    tcgen05_dealloc as _tcgen05_dealloc,
    tcgen05_mma as _tcgen05_mma,
)
import cutlass.experimental.cuda.tensor_map as _tma
import cutlass._mlir_helpers.vector as _cvec
import cutlass
from cudnn.frost.compiled_cache import compile_cached as _compile_cached
import cutlass.cute as cute
from cutlass.cute.runtime import make_fake_compact_tensor
from cutlass.cute.runtime import make_fake_stream
from cuda.bindings import driver as _cuda
from cudnn.frost.pdl import graph_pdl_default
from cutlass.cute.arch import clc as cute_clc

# @@INJECT_TILE_CONSTANTS@@

if any(_d <= 0 or (_d & (_d - 1)) != 0 for _d in cluster_shape_mnk[:2]):
    raise NotImplementedError(f"{__name__}: cluster M/N dimensions must be powers of two")
if fallback_cluster_shape_mnk is not None and any(_d <= 0 or (_d & (_d - 1)) != 0 for _d in fallback_cluster_shape_mnk[:2]):
    raise NotImplementedError(f"{__name__}: fallback cluster M/N dimensions must be powers of two")

_preferred_cluster_m_shift = cluster_shape_mnk[0].bit_length() - 1
_preferred_cluster_n_shift = cluster_shape_mnk[1].bit_length() - 1
_fallback_cluster_m_shift = _preferred_cluster_m_shift if fallback_cluster_shape_mnk is None else fallback_cluster_shape_mnk[0].bit_length() - 1
_fallback_cluster_n_shift = _preferred_cluster_n_shift if fallback_cluster_shape_mnk is None else fallback_cluster_shape_mnk[1].bit_length() - 1
_CTA_GROUP = nvvm.CTAGroup.CTA_2 if cta_group == 2 else nvvm.CTAGroup.CTA_1
_cta_group_shift = cta_group.bit_length() - 1

if use_acc_overlap and any(_w != epi_n for _, _w in _epi_subtile_spans(epi_cols_per_mma_m, epi_n)):
    raise NotImplementedError(f"{__name__}: acc overlap reverses subtiles by index, which needs a uniform drain width")


# fma.rn.f32x2 (sm_100+): two FMAs per instruction. Older DSL wheels lack the wrapper; the promotion then
# multiplies and adds element by element.
_fma_f32x2 = getattr(nvvm, "fma_packed_f32x2", None)


def _promo_fma_pair(scale0, scale1, part0, part1, sum0, sum1):
    """``(scale0 * part0 + sum0, scale1 * part1 + sum1)`` for two neighbouring columns of one lane."""
    if cutlass.const_expr(_fma_f32x2 is not None):
        return _fma_f32x2((scale0, scale1), (part0, part1), (sum0, sum1), rnd=nvvm.FPRoundingMode.RN)
    return scale0 * part0 + sum0, scale1 * part1 + sum1


# A promotion window spans _promo_window_k K elements, and a scale K block _sf*_block_windows windows (promotion_k is
# the gcd of the scale K blocks).
_promo_window_k = insts_per_window * mma_inst_k_elems
_sfa_block_windows = sfa_block_k // _promo_window_k if sfa_present else 1
_sfb_block_windows = sfb_block_k // _promo_window_k if sfb_present else 1


def _sfa_line(ptr, stride_m, stride_l, l_idx, row, m):
    """Where A's scales of ``row`` start (its first K block). A row past the extent addresses the last row block, so
    the loads need no bounds branch; the promotion discards what was read for such a row."""
    return ptr + (cutlass.min(cutlass.Int64(row), m - 1) // sfa_block_m) * stride_m + l_idx * stride_l


def _sfb_line(ptr, stride_n, stride_l, l_idx, col, n):
    """Where B's scales of ``col`` start, bounded like :func:`_sfa_line`."""
    return ptr + (cutlass.min(cutlass.Int64(col), n - 1) // sfb_block_n) * stride_n + l_idx * stride_l


def _load_sf(line, stride_k, window, block_windows, last_block):
    """The raw scale of promotion window ``window`` (K index ``window * _promo_window_k``) on a scale line of
    :func:`_sfa_line` / :func:`_sfb_line`: K block ``window // block_windows``, or the last block, ``last_block``, for
    a window past K, whose value the promotion discards. For the K >= 1 of every launch that is K block
    ``min(window * _promo_window_k, k - 1) // block_k``, computed in Int32. Neither ``window`` nor ``last_block`` (clamped
    at 0) is negative, so the block widens unsigned."""
    blk = window
    if cutlass.const_expr(block_windows > 1):
        blk = window // block_windows
    return (line + cutlass.Uint64(cutlass.min(blk, last_block)) * stride_k).load()


# Scheduler ring depth.
CLC_SCHED_STAGES = 1

# Programmatic Dependent Launch (PDL, sm_90+).
USE_PDL = graph_pdl_default()

# Double-buffer for the TMA-store epilogue path
EPI_SMEM_STAGES = 2

# Named barrier id for the 4-warp epilogue handoff around the TMA store.
EPI_SYNC_BAR_ID = 1

# Named barrier id for the TMEM-alloc handoff
TMEM_ALLOC_BARRIER_ID = 2


@cute.jit
def _auto_swizzle_w(m, n, k, nt_n):
    """N-super-block width for the tile rasterization, resolved per launch."""
    if cutlass.const_expr(tile_swizzle_n > 0):
        return tile_swizzle_n
    budget = cutlass.Int64(swizzle_l2_budget_bytes)
    row_bytes = (cutlass.Int64(ab_max_data_bits) * k) // 8
    cap = cutlass.max(budget // (row_bytes * cgrp_tile_mnk[1]), cutlass.Int64(1))
    w = cutlass.min(cutlass.Int64(nt_n), cap)
    if cutlass.min(m, n) * row_bytes <= budget and m <= n:
        w = cutlass.Int64(1)
    return cutlass.Int32(w)


def _a_collector_op(g):
    # g is one of the mma_num_gemms GEMMs the MMA issues per K step. num_gemms counts the GEMMs the epilogue drains
    # together: the same number, except for a general block-scale gated pair (two passes of one GEMM each).
    if cutlass.const_expr(mma_num_gemms == 1 or num_a_operands != 1 or mma_size_m != 1):
        return None
    if cutlass.const_expr(g == 0):
        return nvvm.Tcgen05MMACollectorOp.FILL
    if cutlass.const_expr(g == mma_num_gemms - 1):
        return nvvm.Tcgen05MMACollectorOp.LASTUSE
    return nvvm.Tcgen05MMACollectorOp.USE


def _b_collector_op(mi):
    if cutlass.const_expr(not b_collector_ok or mma_size_m == 1):
        return None
    if cutlass.const_expr(mi == 0):
        return nvvm.Tcgen05MMACollectorOp.FILL
    if cutlass.const_expr(mi == mma_size_m - 1):
        return nvvm.Tcgen05MMACollectorOp.LASTUSE
    return nvvm.Tcgen05MMACollectorOp.USE


# @@SPLITK_ONLY:BEGIN@@
from cudnn.gemm.frost.kernel_templates.split_k_reduction_epilogue_fusion import (
    SPLITK_REDUCE_THREADS,
    SPLITK_REDUCE_TILE_M,
    _splitk_reduce_kernel,
    splitk_reduce_tile_n,
)


@cute.jit
def _splitk_epilogue(vec_f32, row, col_j, tile_l, M, N, vsize, taps, strides, aux):
    """Apply the split-K reducer epilogue."""
    # @@INJECT_SPLITK_EPILOGUE_BINDINGS@@
    # @@INJECT_REDUCE_AUX_VIEWS@@

    # @@INJECT_REDUCE_EPILOGUE@@


# @@SPLITK_ONLY:END@@


@cute.kernel
def _kernel(
    m: cutlass.Int64,
    n: cutlass.Int64,
    k: cutlass.Int64,
    swizzle_w: cutlass.Int32,
    # @@INJECT_KERNEL_AB_DESC_PARAMS@@
    # @@INJECT_KERNEL_TAP_PARAMS@@
    # @@INJECT_KERNEL_REDUCTION_STRIDE_PARAMS@@
    # @@INJECT_KERNEL_AUX_PARAMS@@
    # @@TMA_STORE_ONLY:BEGIN@@
    # @@INJECT_KERNEL_TMA_C_PARAMS@@
    # @@TMA_STORE_ONLY:END@@
    # @@SPLITK_ONLY:BEGIN@@
    mSplitK_partials: cute.Tensor,
    # @@SPLITK_ONLY:END@@
) -> None:
    # @@INJECT_AB_DESC_LISTS@@
    # @@TMA_STORE_ONLY:BEGIN@@
    # @@INJECT_TMA_C_LISTS@@
    # @@TMA_STORE_ONLY:END@@

    mma_warp_id = 4
    tma_warp_id = 5
    scheduler_warp_id = 6
    unused_warp_id = 7
    num_epilogue_warps = 4
    # Warps 8.. promote the partial accumulators: warp_idx % 4 selects a warp's TMEM lane quarter, its warpgroup
    # the share of the accumulator columns.
    promo_warp_id_start = 8
    num_promo_warps = 4 * num_promo_groups
    # The control warpgroup's share of the register pool (compiler._GENERAL_BS_DENSE_CTL_REGS).
    prod_reg_count = ctl_reg_count

    warp_idx = cute.arch.warp_idx()
    warp_idx = cute.arch.make_warp_uniform(warp_idx)
    elect_one = nvvm.elect_sync()

    tidx = cute.arch.thread_idx()[0]
    bidx = cute.arch.block_idx()[0]
    bidy = cute.arch.block_idx()[1]
    bidz = cute.arch.block_idx()[2]
    gridx = cute.arch.grid_dim()[0]
    gridy = cute.arch.grid_dim()[1]

    a_mcast_pattern = mixed_a_pattern_pref
    if cutlass.const_expr(cta_group == 2):
        b_mcast_pattern = mixed_b_pattern_pref
    if cutlass.const_expr(fallback_cluster_shape_mnk is None):
        cluster_m = cluster_shape_mnk[0]
        cluster_n = cluster_shape_mnk[1]

    else:
        cdim_x, cdim_y, _cdim_z = cute.arch.block_in_cluster_dim()
        cluster_m = cdim_x
        cluster_n = cdim_y

        a_mcast_pattern = cutlass.Int32(mixed_a_pattern_pref)
        if cutlass.const_expr(cta_group == 2):
            b_mcast_pattern = cutlass.Int32(mixed_b_pattern_pref)
        if (cdim_x != cluster_shape_mnk[0]) | (cdim_y != cluster_shape_mnk[1]):

            a_mcast_pattern = cutlass.Int32(mixed_a_pattern_fb)
            if cutlass.const_expr(cta_group == 2):
                b_mcast_pattern = cutlass.Int32(mixed_b_pattern_fb)
    cluster_size = cluster_m * cluster_n * cluster_shape_mnk[2]

    cta_rank_in_cluster = cute.arch.block_idx_in_cluster()
    m_rank = cta_rank_in_cluster & (cluster_shape_mnk[0] - 1)
    n_rank = (cta_rank_in_cluster >> _preferred_cluster_m_shift) & (cluster_shape_mnk[1] - 1)
    if cutlass.const_expr(fallback_cluster_shape_mnk is not None):
        if (cluster_m != cluster_shape_mnk[0]) | (cluster_n != cluster_shape_mnk[1]):
            m_rank = cta_rank_in_cluster & (fallback_cluster_shape_mnk[0] - 1)
            n_rank = cta_rank_in_cluster >> _fallback_cluster_m_shift

    k_rank = cutlass.Int32(0)
    k_root_rank = cta_rank_in_cluster
    if cutlass.const_expr(cluster_k_reduce):
        plane_ctas = cluster_shape_mnk[0] * cluster_shape_mnk[1]
        k_rank = cta_rank_in_cluster // plane_ctas
        k_root_rank = cta_rank_in_cluster % plane_ctas

    if cutlass.const_expr(cta_group == 2):
        pair_member = m_rank % cta_group
        pair_m_idx = m_rank // cta_group
        is_pair_leader = pair_member == 0
        pair_leader_rank = pair_m_idx * cta_group + n_rank * cluster_m + k_rank * (cluster_shape_mnk[0] * cluster_shape_mnk[1])
    else:
        pair_member = 0
        pair_m_idx = m_rank
        is_pair_leader = True
        pair_leader_rank = cta_rank_in_cluster

    is_cluster_leader_cta = cta_rank_in_cluster == 0

    if warp_idx == mma_warp_id:
        for _i in cutlass.range_constexpr(num_a_operands):
            nvvm.prefetch_tensormap(tma_a_descs[_i].get_ptr())
        for _j in cutlass.range_constexpr(num_b_operands):
            nvvm.prefetch_tensormap(tma_b_descs[_j].get_ptr())

        # @@TMA_STORE_ONLY:BEGIN@@
        for _ci in cutlass.range_constexpr(n_tma_outputs):
            nvvm.prefetch_tensormap(tma_c_descs[_ci].get_ptr())
        # @@TMA_STORE_ONLY:END@@

    init_raw_m = bidx >> _preferred_cluster_m_shift
    init_raw_n = bidy >> _preferred_cluster_n_shift
    init_nt_m = gridx >> _preferred_cluster_m_shift
    init_nt_n = gridy >> _preferred_cluster_n_shift
    if cutlass.const_expr(fallback_cluster_shape_mnk is not None):
        if (cluster_m != cluster_shape_mnk[0]) | (cluster_n != cluster_shape_mnk[1]):
            init_raw_m = bidx >> _fallback_cluster_m_shift
            init_raw_n = bidy >> _fallback_cluster_n_shift
            init_nt_m = gridx >> _fallback_cluster_m_shift
            init_nt_n = gridy >> _fallback_cluster_n_shift
    init_tile_m, init_tile_n = _l2_swizzle_tile(
        init_raw_m,
        init_raw_n,
        init_nt_m,
        init_nt_n,
        swizzle_w,
        identity=tile_swizzle_n == 1,
    )
    init_tile_l = bidz

    if cutlass.const_expr(cta_group == 1):
        a_pattern = a_mcast_pattern
        if cutlass.const_expr(fallback_cluster_shape_mnk is None):
            b_pattern = (1 << cluster_m) - 1
        else:
            b_pattern = (cutlass.Int32(1) << cluster_m) - 1

        if cutlass.const_expr(multicast_a):
            tma_mcast_mask_a = cutlass.Int16(a_pattern) << m_rank
        else:
            tma_mcast_mask_a = cutlass.Int16(1) << cta_rank_in_cluster
        if cutlass.const_expr(multicast_b):
            tma_mcast_mask_b = cutlass.Int16(b_pattern) << (n_rank * cluster_m)
        else:
            tma_mcast_mask_b = cutlass.Int16(1) << cta_rank_in_cluster

        a_part_arrive = cutlass.Int16(a_pattern) << m_rank
        b_part_arrive = cutlass.Int16(b_pattern) << (n_rank * cluster_m)
        if cutlass.const_expr(ab_empty_full_mask):
            ab_empty_arrive_mask = cutlass.Int16((1 << (cluster_m * cluster_n)) - 1)
        else:
            ab_empty_arrive_mask = a_part_arrive | b_part_arrive
    else:
        if cutlass.const_expr(multicast_a):
            tma_mcast_mask_a = cutlass.Int16(a_mcast_pattern << m_rank)
        else:
            tma_mcast_mask_a = cutlass.Int16(1 << cta_rank_in_cluster)
        if cutlass.const_expr(multicast_b):
            tma_mcast_mask_b = cutlass.Int16((b_mcast_pattern << pair_member) << (n_rank * cluster_m))
        else:
            tma_mcast_mask_b = cutlass.Int16(1 << cta_rank_in_cluster)

    if cutlass.const_expr(cluster_k_reduce):
        k_plane_shift = k_rank * (cluster_shape_mnk[0] * cluster_shape_mnk[1])
        if cutlass.const_expr(multicast_a):
            tma_mcast_mask_a = tma_mcast_mask_a << k_plane_shift
        if cutlass.const_expr(multicast_b):
            tma_mcast_mask_b = tma_mcast_mask_b << k_plane_shift

    _smem_sys_reserved = cutlass.Array(cutlass.Int8, 1024, space=cutlass.AddressSpace.smem, alignment=1)

    ab_full_mbar_ptr = cutlass.Array(cutlass.Int64, ab_stages, space=cutlass.AddressSpace.smem)
    ab_empty_mbar_ptr = cutlass.Array(cutlass.Int64, ab_stages, space=cutlass.AddressSpace.smem)
    acc_empty_mbar_ptr = cutlass.Array(cutlass.Int64, acc_stages, space=cutlass.AddressSpace.smem)
    acc_full_mbar_ptr = cutlass.Array(cutlass.Int64, acc_stages, space=cutlass.AddressSpace.smem)
    partial_full_mbar_ptr = cutlass.Array(cutlass.Int64, partial_stages, space=cutlass.AddressSpace.smem)
    partial_empty_mbar_ptr = cutlass.Array(cutlass.Int64, partial_stages, space=cutlass.AddressSpace.smem)
    tmem_dealloc_mbar_ptr = cutlass.Array(cutlass.Int64, 1, space=cutlass.AddressSpace.smem)
    tmem_ptr_i32 = cutlass.Array(cutlass.Int32, 1, space=cutlass.AddressSpace.smem)

    _clc_response_raw = cutlass.Array(cutlass.Int128, CLC_SCHED_STAGES, space=cutlass.AddressSpace.smem, alignment=16)
    clc_response_ptr_base = cute.make_ptr(
        cutlass.Int128,
        _clc_response_raw.data_ptr(),
        mem_space=cute.AddressSpace.smem,
    )
    clc_full_mbar_ptr = cutlass.Array(cutlass.Int64, CLC_SCHED_STAGES, space=cutlass.AddressSpace.smem, alignment=8)
    clc_empty_mbar_ptr = cutlass.Array(cutlass.Int64, CLC_SCHED_STAGES, space=cutlass.AddressSpace.smem, alignment=8)
    clc_full_mbar_cute_base = cute.make_ptr(
        cutlass.Int64,
        clc_full_mbar_ptr.data_ptr(),
        mem_space=cute.AddressSpace.smem,
    )

    sA_elems = sA_packed_elems
    sB_elems = sB_packed_elems
    smem_a_list = [
        cutlass.Array(
            a_smem_dtype,
            sA_elems * ab_stages,
            space=cutlass.AddressSpace.smem,
            alignment=1024,
        )
        for _ in range(num_a_operands)
    ]
    smem_b_list = [
        cutlass.Array(
            b_smem_dtype,
            sB_elems * ab_stages,
            space=cutlass.AddressSpace.smem,
            alignment=1024,
        )
        for _ in range(num_b_rings)
    ]

    # @@TMA_STORE_ONLY:BEGIN@@
    epi_subtile_elems = epi_stage_rows * epi_row_elems * epi_slot_widen
    smem_d_ptr = cutlass.Array(
        epi_store_dtype,
        epi_subtile_elems * EPI_SMEM_STAGES,
        space=cutlass.AddressSpace.smem,
        alignment=1024,
    )
    # @@TMA_STORE_ONLY:END@@

    if cutlass.const_expr(cluster_k_reduce):
        cluster_mailbox = cutlass.Array(cutlass.Float32, split_k_slices * cluster_reduce_elems, space=cutlass.AddressSpace.smem, alignment=16)
        cluster_ready_mbar_ptr = cutlass.Array(cutlass.Int64, 1, space=cutlass.AddressSpace.smem)
        cluster_free_mbar_ptr = cutlass.Array(cutlass.Int64, 1, space=cutlass.AddressSpace.smem)

    if cutlass.const_expr(cta_group == 2):
        acc_empty_count = num_epilogue_warps * 2
    if cutlass.const_expr(ab_empty_full_mask):
        if cutlass.const_expr(cta_group == 1):
            ab_empty_count = cluster_m * cluster_n
        else:
            ab_empty_count = (cluster_m * cluster_n) // cta_group
    else:
        if cutlass.const_expr(cta_group == 1):
            ab_empty_count = cluster_m + cluster_n - 1
        else:
            ab_empty_count = (cluster_m // cta_group) + cluster_n - 1
    num_consumer_warps_per_cta = 7 + num_promo_warps
    clc_empty_count = num_consumer_warps_per_cta * cluster_size
    if warp_idx == 0:
        if cutlass.const_expr(cluster_k_reduce):
            if elect_one:
                nvvm.mbarrier_init(cluster_ready_mbar_ptr, split_k_slices - 1)
                nvvm.mbarrier_init(cluster_free_mbar_ptr, 1)
        if cutlass.const_expr(cta_group == 2):
            if cutlass.const_expr(use_acc_overlap):
                if elect_one:
                    nvvm.mbarrier_init(tmem_dealloc_mbar_ptr, num_epilogue_warps)
            else:
                if elect_one:
                    nvvm.mbarrier_init(tmem_dealloc_mbar_ptr, 32)
        else:
            for i in range(ab_stages):
                if elect_one:
                    nvvm.mbarrier_init(ab_full_mbar_ptr.subview(i), 1)
                if elect_one:
                    nvvm.mbarrier_init(ab_empty_mbar_ptr.subview(i), ab_empty_count)
            for i in range(acc_stages):
                if elect_one:
                    nvvm.mbarrier_init(acc_full_mbar_ptr.subview(i), num_promo_warps)
                if elect_one:
                    nvvm.mbarrier_init(acc_empty_mbar_ptr.subview(i), num_epilogue_warps)
            if cutlass.const_expr(use_acc_overlap):
                if elect_one:
                    nvvm.mbarrier_init(tmem_dealloc_mbar_ptr, num_epilogue_warps)
        if cutlass.const_expr(cta_group == 2):
            for i in range(ab_stages):
                if elect_one:
                    nvvm.mbarrier_init(ab_full_mbar_ptr.subview(i), 1)
                if elect_one:
                    nvvm.mbarrier_init(ab_empty_mbar_ptr.subview(i), ab_empty_count)
            for i in range(acc_stages):
                if elect_one:
                    nvvm.mbarrier_init(acc_full_mbar_ptr.subview(i), num_promo_warps)
                if elect_one:
                    nvvm.mbarrier_init(acc_empty_mbar_ptr.subview(i), acc_empty_count)
        for i in range(partial_stages):
            if elect_one:
                nvvm.mbarrier_init(partial_full_mbar_ptr.subview(i), 1)
            if elect_one:
                nvvm.mbarrier_init(partial_empty_mbar_ptr.subview(i), num_promo_warps * cta_group)
        for i in range(CLC_SCHED_STAGES):
            if elect_one:
                nvvm.mbarrier_init(clc_full_mbar_ptr.subview(i), 1)
            if elect_one:
                nvvm.mbarrier_init(clc_empty_mbar_ptr.subview(i), clc_empty_count)
    nvvm.fence_mbarrier_init()
    if cutlass.const_expr(cta_group == 1):
        if cutlass.const_expr(cluster_shape_mnk[0] * cluster_shape_mnk[1] * cluster_shape_mnk[2] > 1):
            nvvm.barrier_cluster_arrive_relaxed()
            nvvm.barrier_cluster_wait()
        else:
            nvvm.barrier_cta_sync(0)
    else:
        nvvm.barrier_cluster_arrive_relaxed()

    sA_bytes = sA_elems * (a_smem_dtype.width // 8)
    sB_bytes = sB_elems * (b_smem_dtype.width // 8)
    if cutlass.const_expr(cta_group == 1):
        ab_only_copy_bytes = num_a_operands * sA_tma_bytes + num_b_rings * sB_tma_bytes
    else:
        ab_only_copy_bytes = (num_a_operands * sA_tma_bytes + num_b_rings * sB_tma_bytes) * 2

    if cutlass.const_expr(cta_group == 2):
        logical_cta_tile_m = cgrp_tile_mnk[0] // cluster_shape_mnk[0]
        logical_cta_tile_n = cgrp_tile_mnk[1] // cluster_shape_mnk[1]
        pair_n_size = logical_cta_tile_n
    epi_rows_per_mma_m = cta_tile_mnk[0] // mma_size_m
    tmem_alloc_bar_count = (num_epilogue_warps + num_promo_warps + 1) * 32
    if cutlass.const_expr(cta_group == 2):

        nvvm.barrier_cluster_wait()
        nvvm.barrier_cta_sync(0)

    # @@INJECT_TAP_PTRS@@
    # @@SPLITK_ONLY:BEGIN@@
    gSplitK_partials_ptr = mSplitK_partials.iterator.raw_ptr()
    # @@SPLITK_ONLY:END@@

    vsize = epi_chunk_elems

    M = m
    N = n
    num_k_tiles = cute.ceil_div(k, cta_tile_mnk[2])
    if cutlass.const_expr(cta_group == 1):
        cgrp_tile_m_cur = cta_tile_mnk[0] * cluster_m
        cgrp_tile_n_cur = cta_tile_mnk[1] * cluster_n
    else:
        cgrp_tile_m_cur = logical_cta_tile_m * cluster_m
        cgrp_tile_n_cur = logical_cta_tile_n * cluster_n

    # setmaxnreg is a warpgroup instruction: every warp of a warpgroup executes the same one (PTX ISA, setmaxnreg).
    # The control warpgroup (warps 4..7: MMA, TMA, scheduler, unused) lowers its count here, before its warps branch
    # to their roles.
    if warp_idx >= 4 and warp_idx < 8:
        nvvm.setmaxregister(prod_reg_count, nvvm.SetMaxRegisterAction.DECREASE)

    if warp_idx == scheduler_warp_id:
        # Like every role, the scheduler waits for its programmatic predecessor before its first cluster-launch-control
        # query.
        if cutlass.const_expr(USE_PDL):
            nvvm.griddepcontrol("wait")
        sched_iter = cutlass.Int32(0)
        clc_empty_phase = cutlass.Int32(1)
        clc_full_phase = cutlass.Int32(0)
        is_valid_sched = cutlass.Int32(1)
        while is_valid_sched != 0:
            stage = sched_iter % CLC_SCHED_STAGES
            if stage == 0 and sched_iter != 0:
                clc_empty_phase = clc_empty_phase ^ 1
                clc_full_phase = clc_full_phase ^ 1

            if is_cluster_leader_cta:
                while not nvvm.mbarrier_try_wait_parity(clc_empty_mbar_ptr.subview(stage), clc_empty_phase, time_limit=10_000_000):
                    pass

            if elect_one:
                nvvm.mbarrier_arrive_expect_tx(clc_full_mbar_ptr.subview(stage), 16)

            if is_cluster_leader_cta:
                if elect_one:
                    cute_clc.issue_clc_query(
                        clc_full_mbar_cute_base + stage,
                        clc_response_ptr_base + stage,
                        multicast=True,
                    )

            while not nvvm.mbarrier_try_wait_parity(clc_full_mbar_ptr.subview(stage), clc_full_phase, time_limit=10_000_000):
                pass

            _m_idx, _n_idx, _l_idx, vld = cute_clc.clc_response(clc_response_ptr_base + stage)
            cute.arch.fence_proxy("async.shared", space="cta")
            is_valid_sched = vld

            nvvm.bar_warp_sync(0xFFFFFFFF)
            if elect_one:
                empty_remote = nvvm.mapa(clc_empty_mbar_ptr.subview(stage), 0)
                nvvm.mbarrier_arrive(empty_remote, scope=nvvm.MemScope.CLUSTER, relaxed=True)

            sched_iter += 1

        if cutlass.const_expr(cluster_shape_mnk[0] * cluster_shape_mnk[1] * cluster_shape_mnk[2] > 1):
            if is_cluster_leader_cta:
                for _ in range(CLC_SCHED_STAGES):
                    stage = sched_iter % CLC_SCHED_STAGES
                    if stage == 0 and sched_iter != 0:
                        clc_empty_phase = clc_empty_phase ^ 1
                    while not nvvm.mbarrier_try_wait_parity(
                        clc_empty_mbar_ptr.subview(stage),
                        clc_empty_phase,
                        time_limit=10_000_000,
                    ):
                        pass
                    sched_iter += 1

    if warp_idx == tma_warp_id:
        if cutlass.const_expr(USE_PDL):
            nvvm.griddepcontrol("wait")
        ab_empty_phase_bit = cutlass.Int32(1)
        ab_iter = cutlass.Int32(0)
        tile_m = init_tile_m
        tile_n = init_tile_n
        tile_l = init_tile_l
        tile_iter = cutlass.Int32(0)
        # CLC fetches so far, and the pass of the tile in hand (glu_pair runs every tile twice).
        clc_iter = cutlass.Int32(0)
        glu_pass = cutlass.Int32(0)
        is_valid = cutlass.Int32(1)
        clc_full_phase_tma = cutlass.Int32(0)
        while is_valid != 0:
            coord_m_per_cta = tile_m * cgrp_tile_m_cur + m_rank * cta_tile_mnk[0]
            if cutlass.const_expr(cta_group == 1):
                coord_n_per_cta = tile_n * cgrp_tile_n_cur + n_rank * cta_tile_mnk[1]
            else:
                coord_n_per_cta = tile_n * cgrp_tile_n_cur + n_rank * logical_cta_tile_n + pair_member * cta_tile_mnk[1]
            # Split-K: grid z carries batch*S
            if cutlass.const_expr(split_k_slices > 1):
                batch_tile_l = tile_l // split_k_slices
                if cutlass.const_expr(cluster_k_reduce):
                    split_idx = cutlass.Int64(k_rank)
                else:
                    split_idx = cutlass.Int64(tile_l % split_k_slices)
                k_tiles_per_split = num_k_tiles // split_k_slices
                k_tiles_remainder = num_k_tiles % split_k_slices
                k_begin = split_idx * k_tiles_per_split + cutlass.min(split_idx, k_tiles_remainder)
                k_end = (split_idx + 1) * k_tiles_per_split + cutlass.min(split_idx + 1, k_tiles_remainder)
            else:
                batch_tile_l = tile_l
                k_begin = cutlass.Int64(0)
                k_end = num_k_tiles
            if cutlass.const_expr(matmul_a_batch == 1):
                tile_l_a = cutlass.Int32(0)
            else:
                tile_l_a = batch_tile_l
            if cutlass.const_expr(matmul_b_batch == 1):
                tile_l_b = cutlass.Int32(0)
            else:
                tile_l_b = batch_tile_l

            for k_tile_idx in range(k_begin, k_end):
                stage = ab_iter % ab_stages
                if stage == 0 and ab_iter != 0:
                    ab_empty_phase_bit = ab_empty_phase_bit ^ 1

                while not nvvm.mbarrier_try_wait_parity(ab_empty_mbar_ptr.subview(stage), ab_empty_phase_bit, time_limit=10_000_000):
                    pass

                coord_k = k_tile_idx * cta_tile_mnk[2]
                if cutlass.const_expr(cta_group == 1):
                    if elect_one:
                        nvvm.mbarrier_arrive_expect_tx(ab_full_mbar_ptr.subview(stage), ab_only_copy_bytes)
                else:
                    if is_pair_leader:
                        if elect_one:
                            nvvm.mbarrier_arrive_expect_tx(ab_full_mbar_ptr.subview(stage), ab_only_copy_bytes)

                for _ai in cutlass.range_constexpr(num_a_operands):
                    sA_stage = smem_a_list[_ai].subview(sA_elems * stage)
                    tma_a_desc = tma_a_descs[_ai]
                    if cutlass.const_expr(a_mcast_slices > 1):
                        _a_rows = cta_tile_mnk[0] // a_mcast_slices
                        if cutlass.const_expr(fallback_cluster_shape_mnk is None):
                            for _am in cutlass.range_constexpr(cta_tile_mnk[0] // a_mcast_slices // a_tma_box_m):
                                if elect_one:
                                    nvvm.cp_async_bulk_tensor_shared_cluster_global(
                                        sA_stage.subview(n_rank * _a_rows * a_packed_per_row + _am * a_tma_box_m * a_packed_per_row),
                                        tma_a_desc.get_ptr(),
                                        (coord_k, coord_m_per_cta + n_rank * _a_rows + _am * a_tma_box_m, tile_l_a),
                                        ab_full_mbar_ptr.subview(stage),
                                        [],
                                        multicast_mask=tma_mcast_mask_a,
                                        group=_CTA_GROUP,
                                    )
                        else:
                            _a_per_cta = a_mcast_slices >> _preferred_cluster_n_shift
                            if (cluster_m != cluster_shape_mnk[0]) | (cluster_n != cluster_shape_mnk[1]):
                                _a_per_cta = a_mcast_slices >> _fallback_cluster_n_shift
                            for _asl in cutlass.range(_a_per_cta):
                                _a_idx = n_rank * _a_per_cta + _asl
                                for _am in cutlass.range_constexpr(cta_tile_mnk[0] // a_mcast_slices // a_tma_box_m):
                                    if elect_one:
                                        nvvm.cp_async_bulk_tensor_shared_cluster_global(
                                            sA_stage.subview(_a_idx * _a_rows * a_packed_per_row + _am * a_tma_box_m * a_packed_per_row),
                                            tma_a_desc.get_ptr(),
                                            (coord_k, coord_m_per_cta + _a_idx * _a_rows + _am * a_tma_box_m, tile_l_a),
                                            ab_full_mbar_ptr.subview(stage),
                                            [],
                                            multicast_mask=tma_mcast_mask_a,
                                            group=_CTA_GROUP,
                                        )
                    elif cutlass.const_expr(multicast_a):
                        if n_rank == 0:
                            if cutlass.const_expr(a_is_m_major):
                                for m_group in cutlass.range_constexpr(cta_tile_mnk[0] // a_tma_group_elems):
                                    if elect_one:
                                        nvvm.cp_async_bulk_tensor_shared_cluster_global(
                                            sA_stage.subview(m_group * a_tma_group_elems * cta_tile_mnk[2]),
                                            tma_a_desc.get_ptr(),
                                            (
                                                coord_m_per_cta + m_group * a_tma_group_elems,
                                                coord_k,
                                                tile_l_a,
                                            ),
                                            ab_full_mbar_ptr.subview(stage),
                                            [],
                                            multicast_mask=tma_mcast_mask_a,
                                            group=_CTA_GROUP,
                                        )
                            else:
                                for _am in cutlass.range_constexpr(cta_tile_mnk[0] // a_mcast_slices // a_tma_box_m):
                                    if elect_one:
                                        nvvm.cp_async_bulk_tensor_shared_cluster_global(
                                            sA_stage.subview(_am * a_tma_box_m * a_packed_per_row),
                                            tma_a_desc.get_ptr(),
                                            (coord_k, coord_m_per_cta + _am * a_tma_box_m, tile_l_a),
                                            ab_full_mbar_ptr.subview(stage),
                                            [],
                                            multicast_mask=tma_mcast_mask_a,
                                            group=_CTA_GROUP,
                                        )
                    else:
                        if cutlass.const_expr(a_is_m_major):
                            for m_group in cutlass.range_constexpr(cta_tile_mnk[0] // a_tma_group_elems):
                                if elect_one:
                                    nvvm.cp_async_bulk_tensor_shared_cluster_global(
                                        sA_stage.subview(m_group * a_tma_group_elems * cta_tile_mnk[2]),
                                        tma_a_desc.get_ptr(),
                                        (
                                            coord_m_per_cta + m_group * a_tma_group_elems,
                                            coord_k,
                                            tile_l_a,
                                        ),
                                        ab_full_mbar_ptr.subview(stage),
                                        [],
                                        multicast_mask=tma_mcast_mask_a,
                                        group=_CTA_GROUP,
                                    )
                        else:
                            for _am in cutlass.range_constexpr(cta_tile_mnk[0] // a_mcast_slices // a_tma_box_m):
                                if elect_one:
                                    nvvm.cp_async_bulk_tensor_shared_cluster_global(
                                        sA_stage.subview(_am * a_tma_box_m * a_packed_per_row),
                                        tma_a_desc.get_ptr(),
                                        (coord_k, coord_m_per_cta + _am * a_tma_box_m, tile_l_a),
                                        ab_full_mbar_ptr.subview(stage),
                                        [],
                                        multicast_mask=tma_mcast_mask_a,
                                        group=_CTA_GROUP,
                                    )
                for _bj in cutlass.range_constexpr(num_b_operands):
                    # glu_pair: one ring, which this pass fills from the weight of its GEMM (the second GEMM first).
                    b_elect = elect_one
                    if cutlass.const_expr(glu_pair):
                        b_elect = elect_one & (glu_pass == glu_passes - 1 - _bj)
                    sB_stage = smem_b_list[_bj % num_b_rings].subview(sB_elems * stage)
                    tma_b_desc = tma_b_descs[_bj]
                    if cutlass.const_expr(b_mcast_slices > 1):
                        _b_rows = cta_tile_mnk[1] // b_mcast_slices
                        if cutlass.const_expr(fallback_cluster_shape_mnk is None):
                            if b_elect:
                                nvvm.cp_async_bulk_tensor_shared_cluster_global(
                                    sB_stage.subview(pair_m_idx * _b_rows * b_packed_per_row),
                                    tma_b_desc.get_ptr(),
                                    (coord_k, coord_n_per_cta + pair_m_idx * _b_rows, tile_l_b),
                                    ab_full_mbar_ptr.subview(stage),
                                    [],
                                    multicast_mask=tma_mcast_mask_b,
                                    group=_CTA_GROUP,
                                )
                        else:
                            _b_per_cta = b_mcast_slices >> (_preferred_cluster_m_shift - _cta_group_shift)
                            if (cluster_m != cluster_shape_mnk[0]) | (cluster_n != cluster_shape_mnk[1]):
                                _b_per_cta = b_mcast_slices >> (_fallback_cluster_m_shift - _cta_group_shift)
                            for _bsl in cutlass.range(_b_per_cta):
                                _b_idx = pair_m_idx * _b_per_cta + _bsl
                                if b_elect:
                                    nvvm.cp_async_bulk_tensor_shared_cluster_global(
                                        sB_stage.subview(_b_idx * _b_rows * b_packed_per_row),
                                        tma_b_desc.get_ptr(),
                                        (coord_k, coord_n_per_cta + _b_idx * _b_rows, tile_l_b),
                                        ab_full_mbar_ptr.subview(stage),
                                        [],
                                        multicast_mask=tma_mcast_mask_b,
                                        group=_CTA_GROUP,
                                    )
                    elif cutlass.const_expr(multicast_b):
                        if pair_m_idx == 0:
                            if cutlass.const_expr(b_is_n_major):
                                for n_group in cutlass.range_constexpr(cta_tile_mnk[1] // b_tma_group_elems):
                                    if b_elect:
                                        nvvm.cp_async_bulk_tensor_shared_cluster_global(
                                            sB_stage.subview(n_group * b_tma_group_elems * cta_tile_mnk[2]),
                                            tma_b_desc.get_ptr(),
                                            (
                                                coord_n_per_cta + n_group * b_tma_group_elems,
                                                coord_k,
                                                tile_l_b,
                                            ),
                                            ab_full_mbar_ptr.subview(stage),
                                            [],
                                            multicast_mask=tma_mcast_mask_b,
                                            group=_CTA_GROUP,
                                        )
                            else:
                                if b_elect:
                                    nvvm.cp_async_bulk_tensor_shared_cluster_global(
                                        sB_stage,
                                        tma_b_desc.get_ptr(),
                                        (coord_k, coord_n_per_cta, tile_l_b),
                                        ab_full_mbar_ptr.subview(stage),
                                        [],
                                        multicast_mask=tma_mcast_mask_b,
                                        group=_CTA_GROUP,
                                    )
                    else:
                        if cutlass.const_expr(b_is_n_major):
                            for n_group in cutlass.range_constexpr(cta_tile_mnk[1] // b_tma_group_elems):
                                if b_elect:
                                    nvvm.cp_async_bulk_tensor_shared_cluster_global(
                                        sB_stage.subview(n_group * b_tma_group_elems * cta_tile_mnk[2]),
                                        tma_b_desc.get_ptr(),
                                        (
                                            coord_n_per_cta + n_group * b_tma_group_elems,
                                            coord_k,
                                            tile_l_b,
                                        ),
                                        ab_full_mbar_ptr.subview(stage),
                                        [],
                                        multicast_mask=tma_mcast_mask_b,
                                        group=_CTA_GROUP,
                                    )
                        else:
                            if b_elect:
                                nvvm.cp_async_bulk_tensor_shared_cluster_global(
                                    sB_stage,
                                    tma_b_desc.get_ptr(),
                                    (coord_k, coord_n_per_cta, tile_l_b),
                                    ab_full_mbar_ptr.subview(stage),
                                    [],
                                    multicast_mask=tma_mcast_mask_b,
                                    group=_CTA_GROUP,
                                )
                ab_iter += 1

            # glu_pair: a tile runs twice, once per paired GEMM, before the warp fetches the next one.
            glu_fetch = True
            if cutlass.const_expr(glu_pair):
                glu_pass = glu_pass ^ 1
                glu_fetch = glu_pass == 0
            if glu_fetch:
                consumer_stage = clc_iter % CLC_SCHED_STAGES
                if consumer_stage == 0 and clc_iter != 0:
                    clc_full_phase_tma = clc_full_phase_tma ^ 1
                while not nvvm.mbarrier_try_wait_parity(
                    clc_full_mbar_ptr.subview(consumer_stage),
                    clc_full_phase_tma,
                    time_limit=10_000_000,
                ):
                    pass
                m_idx, n_idx, l_idx, vld = cute_clc.clc_response(clc_response_ptr_base + consumer_stage)
                cute.arch.fence_proxy("async.shared", space="cta")
                is_valid = vld
                tma_raw_m = m_idx >> _preferred_cluster_m_shift
                tma_raw_n = n_idx >> _preferred_cluster_n_shift
                tma_nt_m = gridx >> _preferred_cluster_m_shift
                tma_nt_n = gridy >> _preferred_cluster_n_shift
                if cutlass.const_expr(fallback_cluster_shape_mnk is not None):
                    if (cluster_m != cluster_shape_mnk[0]) | (cluster_n != cluster_shape_mnk[1]):
                        tma_raw_m = m_idx >> _fallback_cluster_m_shift
                        tma_raw_n = n_idx >> _fallback_cluster_n_shift
                        tma_nt_m = gridx >> _fallback_cluster_m_shift
                        tma_nt_n = gridy >> _fallback_cluster_n_shift
                tile_m, tile_n = _l2_swizzle_tile(
                    tma_raw_m,
                    tma_raw_n,
                    tma_nt_m,
                    tma_nt_n,
                    swizzle_w,
                    identity=tile_swizzle_n == 1,
                )
                tile_l = l_idx
                nvvm.bar_warp_sync(0xFFFFFFFF)
                if elect_one:
                    empty_remote = nvvm.mapa(clc_empty_mbar_ptr.subview(consumer_stage), 0)
                    nvvm.mbarrier_arrive(empty_remote, scope=nvvm.MemScope.CLUSTER, relaxed=True)
                clc_iter += 1
            tile_iter += 1

        tail_stage = ab_iter % ab_stages
        tail_phase = ab_empty_phase_bit
        if tail_stage == 0 and ab_iter != 0:
            tail_phase = tail_phase ^ 1
        if cutlass.const_expr(cluster_shape_mnk[0] * cluster_shape_mnk[1] * cluster_shape_mnk[2] > 1):
            for _ in range(ab_stages):
                while not nvvm.mbarrier_try_wait_parity(ab_empty_mbar_ptr.subview(tail_stage), tail_phase, time_limit=10_000_000):
                    pass
                tail_stage = tail_stage + 1
                if tail_stage == ab_stages:
                    tail_stage = cutlass.Int32(0)
                    tail_phase = tail_phase ^ 1

    if cutlass.const_expr(cta_group == 2):
        pair_mask = cutlass.Int16(3) << pair_leader_rank
        a_arrive_pattern = a_mcast_pattern
        if cutlass.const_expr(fallback_cluster_shape_mnk is None):
            b_arrive_pattern = (1 << cluster_m) - 1
        else:
            b_arrive_pattern = (cutlass.Int32(1) << cluster_m) - 1
        a_part = a_arrive_pattern << m_rank
        a_part = a_part | (a_part << 1)
        b_part = b_arrive_pattern << (n_rank * cluster_m)
        if cutlass.const_expr(ab_empty_full_mask):
            ab_empty_arrive_mask = cutlass.Int16((1 << (cluster_m * cluster_n)) - 1)
        else:
            ab_empty_arrive_mask = cutlass.Int16(a_part | b_part)
    if cutlass.const_expr(cta_group == 2):
        acc_full_mcast = pair_mask
    else:
        acc_full_mcast = None
    if warp_idx == mma_warp_id:
        _tcgen05_alloc(
            tmem_ptr_i32,
            cutlass.Int32(num_tmem_alloc_cols),
            is_exclusive=tmem_alloc_exclusive,
            group=_CTA_GROUP,
        )
        nvvm.bar_warp_sync(0xFFFFFFFF)
        nvvm.barrier_cta_arrive(barrier_id=TMEM_ALLOC_BARRIER_ID, thread_count=tmem_alloc_bar_count)
        tmem_raw_addr = tmem_ptr_i32.load()
        base_col_id_root = tmem_raw_addr & 0xFFFF
        base_row_id = tmem_raw_addr >> 16
        if cutlass.const_expr(cta_group == 2):
            peer_cta_rank = cta_rank_in_cluster ^ 1
        if is_pair_leader:
            ab_full_phase_bit = cutlass.Int32(0)
            ab_iter = cutlass.Int32(0)
            acc_empty_phase_bit = cutlass.Int32(1)
            tile_iter = cutlass.Int32(0)
            # CLC fetches so far, and the pass of the tile in hand (glu_pair runs every tile twice).
            clc_iter = cutlass.Int32(0)
            glu_pass = cutlass.Int32(0)
            is_valid = cutlass.Int32(1)
            clc_full_phase_mma = cutlass.Int32(0)
            acc_stage = cutlass.Int32(0)
            if cutlass.const_expr(split_k_slices > 1):
                tile_l = bidz

            idesc = cutlass.experimental.primitives.Tcgen05InstrDesc.build(
                a_dtype=mma_a_dtype,
                b_dtype=mma_b_dtype,
                c_dtype=mma_acc_dtype,
                n_dim=mma_n_dim,
                m_dim=mma_m_dim,
                a_major=mma_a_major,
                b_major=mma_b_major,
            )
            desc_a_roots = [
                cutlass.experimental.primitives.Tcgen05SmemDesc.build(
                    start_address=smem_a_list[i],
                    leading_byte_offset=a_smem_desc_leading_byte_offset,
                    stride_byte_offset=a_smem_desc_stride_byte_offset,
                    layout=a_smem_swizzle,
                )
                for i in range(num_a_operands)
            ]
            desc_b_roots = [
                cutlass.experimental.primitives.Tcgen05SmemDesc.build(
                    start_address=smem_b_list[j],
                    leading_byte_offset=b_smem_desc_leading_byte_offset,
                    stride_byte_offset=b_smem_desc_stride_byte_offset,
                    layout=b_smem_swizzle,
                )
                for j in range(num_b_rings)
            ]
            partial_iter = cutlass.Int32(0)
            partial_slot = cutlass.Int32(0)
            partial_empty_phase_bit = cutlass.Int32(1)
            while is_valid != 0:
                acc_stage = tile_iter % acc_stages
                if acc_stage == 0 and tile_iter != 0:
                    acc_empty_phase_bit = acc_empty_phase_bit ^ 1

                if cutlass.const_expr(not acc_in_partial):
                    # The promotion warps write the main accumulator of this stage only after the tile's
                    # first window commits, so waiting here orders those writes after the epilogue's drain.
                    while not nvvm.mbarrier_try_wait_parity(
                        acc_empty_mbar_ptr.subview(acc_stage),
                        acc_empty_phase_bit,
                        time_limit=10_000_000,
                    ):
                        pass

                if cutlass.const_expr(split_k_slices > 1):
                    if cutlass.const_expr(cluster_k_reduce):
                        split_idx = cutlass.Int64(k_rank)
                    else:
                        split_idx = cutlass.Int64(tile_l % split_k_slices)
                    k_tiles_per_split = num_k_tiles // split_k_slices
                    k_tiles_remainder = num_k_tiles % split_k_slices
                    k_begin = split_idx * k_tiles_per_split + cutlass.min(split_idx, k_tiles_remainder)
                    k_end = (split_idx + 1) * k_tiles_per_split + cutlass.min(split_idx + 1, k_tiles_remainder)
                else:
                    k_begin = cutlass.Int64(0)
                    k_end = num_k_tiles
                first_inst = k_begin * num_k_insts
                last_inst = k_end * num_k_insts - 1
                scale_d = cutlass.Boolean(False)
                if cutlass.const_expr(acc_in_partial):
                    # The window that waits for the epilogue: the tile's second one, or its first when it is the only one.
                    acc_wait_inst = first_inst + insts_per_window
                    if last_inst < acc_wait_inst:
                        acc_wait_inst = first_inst
                for k_tile_idx in range(k_begin, k_end):
                    stage = ab_iter % ab_stages
                    if stage == 0 and ab_iter != 0:
                        ab_full_phase_bit = ab_full_phase_bit ^ 1

                    desc_a_bases = [desc_a_roots[i].advance_start_address(sA_bytes * stage) for i in range(num_a_operands)]
                    desc_b_bases = [desc_b_roots[j].advance_start_address(sB_bytes * stage) for j in range(num_b_rings)]

                    while not nvvm.mbarrier_try_wait_parity(
                        ab_full_mbar_ptr.subview(stage),
                        ab_full_phase_bit,
                        time_limit=10_000_000,
                    ):
                        pass

                    for mma_k in cutlass.range_constexpr(num_k_insts):
                        inst = k_tile_idx * num_k_insts + mma_k
                        # A window opens at each multiple of insts_per_window and at the first instruction of
                        # this tile's K range; it reuses the next partial buffer once the promotion warps free it.
                        if (inst % insts_per_window == 0) | (inst == first_inst):
                            partial_slot = partial_iter % partial_stages
                            if partial_slot == 0 and partial_iter != 0:
                                partial_empty_phase_bit = partial_empty_phase_bit ^ 1
                            while not nvvm.mbarrier_try_wait_parity(
                                partial_empty_mbar_ptr.subview(partial_slot),
                                partial_empty_phase_bit,
                                time_limit=10_000_000,
                            ):
                                pass
                            if cutlass.const_expr(acc_in_partial):
                                # The previous tile's sum waits for the epilogue in the buffer of that tile's last window.
                                # This tile's first window takes the other buffer (the ring alternates across tiles) and
                                # its second one refills it: wait for the drain before that window, or before the first
                                # when the tile has one. The promotion warps store this tile's sum after its last window,
                                # so the epilogue has taken the previous tile's acc_full phase by then.
                                if inst == acc_wait_inst:
                                    while not nvvm.mbarrier_try_wait_parity(
                                        acc_empty_mbar_ptr.subview(acc_stage),
                                        acc_empty_phase_bit,
                                        time_limit=10_000_000,
                                    ):
                                        pass
                            nvvm.tcgen05_fence(nvvm.Tcgen05Fence.AFTER_THREAD_SYNC)
                            scale_d = cutlass.Boolean(False)
                        partial_col = base_col_id_root + partial_col_base + partial_slot * acc_region_cols
                        desc_a_k = desc_a_bases[gemm_a_idx[0]].advance_start_address(a_smem_k_step_bytes * mma_k)
                        desc_b = desc_b_bases[gemm_b_idx[0]].advance_start_address(b_smem_k_step_bytes * mma_k)
                        for mma_m in cutlass.range_constexpr(mma_size_m):
                            desc_a = desc_a_k.advance_start_address(a_smem_m_step_bytes * mma_m)
                            if elect_one:
                                _tcgen05_mma(
                                    mma_kind,
                                    _CTA_GROUP,
                                    nvvm.make_tmem_ptr((base_row_id << 16) | (partial_col + mma_m * epi_cols_per_mma_m), mma_acc_dtype),
                                    desc_a,
                                    desc_b,
                                    idesc,
                                    scale_d,
                                    collector_op=_a_collector_op(0),
                                    b_collector_op=_b_collector_op(mma_m),
                                )
                        scale_d = cutlass.Boolean(True)
                        # The window closes before the next one opens or at the last instruction of the K range.
                        if ((inst + 1) % insts_per_window == 0) | (inst == last_inst):
                            if elect_one:
                                nvvm.tcgen05_commit(
                                    partial_full_mbar_ptr.subview(partial_slot),
                                    multicast_mask=acc_full_mcast,
                                    group=_CTA_GROUP,
                                )
                            partial_iter += 1

                    if elect_one:
                        nvvm.tcgen05_commit(
                            ab_empty_mbar_ptr.subview(stage),
                            multicast_mask=ab_empty_arrive_mask << (k_rank * (cluster_shape_mnk[0] * cluster_shape_mnk[1])),
                            group=_CTA_GROUP,
                        )
                    ab_iter += 1

                if cutlass.const_expr(acc_in_partial):
                    # A tile without a window (K = 0) still waits for the previous tile's drain, as every tile does once.
                    if last_inst < first_inst:
                        while not nvvm.mbarrier_try_wait_parity(
                            acc_empty_mbar_ptr.subview(acc_stage),
                            acc_empty_phase_bit,
                            time_limit=10_000_000,
                        ):
                            pass

                # glu_pair: a tile runs twice, once per paired GEMM, before the warp fetches the next one.
                glu_fetch = True
                if cutlass.const_expr(glu_pair):
                    glu_pass = glu_pass ^ 1
                    glu_fetch = glu_pass == 0
                if glu_fetch:
                    consumer_stage = clc_iter % CLC_SCHED_STAGES
                    if consumer_stage == 0 and clc_iter != 0:
                        clc_full_phase_mma = clc_full_phase_mma ^ 1
                    while not nvvm.mbarrier_try_wait_parity(
                        clc_full_mbar_ptr.subview(consumer_stage),
                        clc_full_phase_mma,
                        time_limit=10_000_000,
                    ):
                        pass
                    m_idx, n_idx, l_idx, vld = cute_clc.clc_response(clc_response_ptr_base + consumer_stage)
                    cute.arch.fence_proxy("async.shared", space="cta")
                    is_valid = vld
                    if cutlass.const_expr(split_k_slices > 1):
                        tile_l = l_idx
                    nvvm.bar_warp_sync(0xFFFFFFFF)
                    if elect_one:
                        empty_remote = nvvm.mapa(clc_empty_mbar_ptr.subview(consumer_stage), 0)
                        nvvm.mbarrier_arrive(empty_remote, scope=nvvm.MemScope.CLUSTER, relaxed=True)
                    clc_iter += 1
                tile_iter += 1

            # Dense only: an early-launched reducer would pile its many small CTAs
            # onto the few idle SMs, so split-K leaves the trigger to grid exit.
            # Measured on this template at M = 1..64: a split-K trigger here ran up to 17.7% slower (1.0% faster at best).
            if cutlass.const_expr(USE_PDL and split_k_slices == 1):
                nvvm.griddepcontrol("launch_dependents")

            tail_stage = acc_stage
            tail_phase = acc_empty_phase_bit
            for _ in range(acc_stages):
                tail_stage = tail_stage + 1
                if tail_stage == acc_stages:
                    tail_stage = cutlass.Int32(0)
                    tail_phase = tail_phase ^ 1
                while not nvvm.mbarrier_try_wait_parity(
                    acc_empty_mbar_ptr.subview(tail_stage),
                    tail_phase,
                    time_limit=10_000_000,
                ):
                    pass
            nvvm.tcgen05_relinquish_alloc_permit(group=_CTA_GROUP)
            if cutlass.const_expr(cta_group == 2):
                peer_mbar = nvvm.mapa(tmem_dealloc_mbar_ptr, peer_cta_rank)
                while not nvvm.mbarrier_try_wait_parity(tmem_dealloc_mbar_ptr, 0, time_limit=10_000_000):
                    pass
                if cutlass.const_expr(not use_acc_overlap):
                    nvvm.mbarrier_arrive(peer_mbar, scope=nvvm.MemScope.CLUSTER, relaxed=True)
            else:
                if cutlass.const_expr(use_acc_overlap):
                    while not nvvm.mbarrier_try_wait_parity(tmem_dealloc_mbar_ptr, 0, time_limit=10_000_000):
                        pass
                nvvm.bar_warp_sync(0xFFFFFFFF)
            alloc_ptr = cutlass.inttoptr(tmem_raw_addr, 6, cutlass.Int32)
            _tcgen05_dealloc(
                alloc_ptr,
                cutlass.Int32(num_tmem_alloc_cols),
                is_exclusive=tmem_alloc_exclusive,
                group=_CTA_GROUP,
            )
        else:
            if cutlass.const_expr(cta_group == 2):
                tile_iter = cutlass.Int32(0)
                is_valid = cutlass.Int32(1)
                clc_full_phase_mma = cutlass.Int32(0)
                while is_valid != 0:
                    consumer_stage = tile_iter % CLC_SCHED_STAGES
                    if consumer_stage == 0 and tile_iter != 0:
                        clc_full_phase_mma = clc_full_phase_mma ^ 1
                    while not nvvm.mbarrier_try_wait_parity(
                        clc_full_mbar_ptr.subview(consumer_stage),
                        clc_full_phase_mma,
                        time_limit=10_000_000,
                    ):
                        pass
                    _m_idx, _n_idx, _l_idx, vld = cute_clc.clc_response(clc_response_ptr_base + consumer_stage)
                    cute.arch.fence_proxy("async.shared", space="cta")
                    is_valid = vld
                    nvvm.bar_warp_sync(0xFFFFFFFF)
                    if elect_one:
                        empty_remote = nvvm.mapa(clc_empty_mbar_ptr.subview(consumer_stage), 0)
                        nvvm.mbarrier_arrive(empty_remote, scope=nvvm.MemScope.CLUSTER, relaxed=True)
                    tile_iter += 1
                # Dense only, same reason as above.
                if cutlass.const_expr(USE_PDL and split_k_slices == 1):
                    nvvm.griddepcontrol("launch_dependents")
                nvvm.tcgen05_relinquish_alloc_permit(group=_CTA_GROUP)
                peer_mbar = nvvm.mapa(tmem_dealloc_mbar_ptr, peer_cta_rank)
                if cutlass.const_expr(not use_acc_overlap):
                    nvvm.mbarrier_arrive(peer_mbar, scope=nvvm.MemScope.CLUSTER, relaxed=True)
                while not nvvm.mbarrier_try_wait_parity(tmem_dealloc_mbar_ptr, 0, time_limit=10_000_000):
                    pass
                alloc_ptr = cutlass.inttoptr(tmem_raw_addr, 6, cutlass.Int32)
                _tcgen05_dealloc(
                    alloc_ptr,
                    cutlass.Int32(num_tmem_alloc_cols),
                    is_exclusive=tmem_alloc_exclusive,
                    group=_CTA_GROUP,
                )

    if warp_idx < num_epilogue_warps:
        # Above the entry count (65536 registers over the CTA's threads) the epilogue raises itself; under acc_in_partial it
        # lowers itself, to leave the promotion warps their running sums.
        if cutlass.const_expr(epi_reg_count < 65536 // threads_per_cta):
            nvvm.setmaxregister(epi_reg_count, nvvm.SetMaxRegisterAction.DECREASE)
        else:
            nvvm.setmaxregister(epi_reg_count, nvvm.SetMaxRegisterAction.INCREASE)
        nvvm.barrier_cta_sync(barrier_id=TMEM_ALLOC_BARRIER_ID, thread_count=tmem_alloc_bar_count)
        tmem_raw_addr = tmem_ptr_i32.load()
        base_col_id_root = tmem_raw_addr & 0xFFFF
        base_row_id = tmem_raw_addr >> 16
        if cutlass.const_expr(acc_in_partial):
            # The partial ring's first column, the windows of every tile (no split K) and the windows so far, modulo the
            # ring: a tile's sum lies in the buffer of its last window (see the drain below).
            tmem_col_root = base_col_id_root
            tile_windows = cutlass.Int32((num_k_tiles * num_k_insts + insts_per_window - 1) // insts_per_window)
            epi_windows = cutlass.Int32(0)

        if cutlass.const_expr(USE_PDL):
            nvvm.griddepcontrol("wait")

        tile_iter = cutlass.Int32(0)
        # CLC fetches so far, and the pass of the tile in hand (glu_pair runs every tile twice).
        clc_iter = cutlass.Int32(0)
        glu_pass = cutlass.Int32(0)
        acc_full_phase_bit = cutlass.Int32(0)
        tile_m = init_tile_m
        tile_n = init_tile_n
        tile_l = init_tile_l // cluster_shape_mnk[2]
        is_valid = cutlass.Int32(1)
        clc_full_phase_epi = cutlass.Int32(0)

        write_epilogue = True
        if cutlass.const_expr(cluster_k_reduce):
            write_epilogue = k_rank == 0
            cluster_reduce_iter = cutlass.Int32(0)

        # @@EPILOGUE_SETUP:BEGIN@@
        row_id_with_warp_offset = base_row_id + warp_idx * 32

        epi_spans = _epi_subtile_spans(epi_cols_per_mma_m, epi_n)
        subtile_cnt = len(epi_spans)
        shape = nvvm.Tcgen05LdStShape.SHAPE_32X32B
        lane = tidx % 32
        # @@EPILOGUE_SETUP:END@@

        # @@TMA_STORE_ONLY:BEGIN@@
        epi_stage_idx = cutlass.Int32(EPI_SMEM_STAGES - 1)
        # @@TMA_STORE_ONLY:END@@

        while is_valid != 0:
            coord_m_tile = tile_m * cgrp_tile_m_cur + m_rank * cta_tile_mnk[0]
            epi_drain = True
            if cutlass.const_expr(glu_pair):
                # The tile's first pass (the second paired GEMM) stays in its accumulator stage until the second pass
                # fills the next one: nothing to drain yet.
                epi_drain = glu_pass != 0
                if glu_pass == 0:
                    if (tile_iter % acc_stages == 0) & (tile_iter != 0):
                        acc_full_phase_bit = acc_full_phase_bit ^ 1
                    # Its acc_full phase still completes: wait on it, so that no phase of the barrier goes unobserved
                    # (compute-sanitizer synccheck reports that as a missing wait). The second pass's stage completes
                    # after it, so the drain starts no later.
                    while not nvvm.mbarrier_try_wait_parity(acc_full_mbar_ptr.subview(tile_iter % acc_stages), acc_full_phase_bit, time_limit=10_000_000):
                        pass
            if cutlass.const_expr(acc_in_partial):
                # The promotion warps stored this tile's sum into the partial buffer of its last window: the drain below
                # reads its one stage from base_col_id_root on.
                base_col_id_root = tmem_col_root + ((epi_windows + tile_windows + partial_stages - 1) % partial_stages) * acc_region_cols
                epi_windows = (epi_windows + tile_windows) % partial_stages
            if epi_drain:
                # @@WIDE_QUANT_ONLY:BEGIN@@
                # A quantize block as wide as the tile (wide_quant) cannot be scaled as its values leave the accumulator: the block's
                # maximum comes first. Two sweeps of the tile take the place of the shared drain below: the first evaluates the
                # epilogue values, takes the maxima and writes the values back over the (first) accumulator; the second quantizes
                # them by their block's scale and stores them. The stage is released after the second sweep's loads, and a gated
                # pair's other stage (the tile's first pass), which only the first sweep reads, after the first sweep's stores.
                coord_n_c = tile_n * cgrp_tile_n_cur + n_rank * (cta_tile_mnk[1] * cta_group)
                acc_stage = tile_iter % acc_stages
                if acc_stage == 0 and tile_iter != 0:
                    acc_full_phase_bit = acc_full_phase_bit ^ 1
                while not nvvm.mbarrier_try_wait_parity(acc_full_mbar_ptr.subview(acc_stage), acc_full_phase_bit, time_limit=10_000_000):
                    pass
                wq_base_col = base_col_id_root + acc_stage * acc_region_cols
                tmem_col_addr_gemms = [(row_id_with_warp_offset << 16) | (wq_base_col + g * acc_gemm_stride) for g in range(num_gemms)]
                row = coord_m_tile + tidx
                row_active = True
                # A block along the columns is one thread's: its running maximum.
                wq_amax = cutlass.Float32(0.0)
                # ... and a block across the lanes takes this drain's buffer of column maxima.
                wq_buf = ((tile_iter // glu_passes) % 2) * (num_epilogue_warps * epi_cols_per_mma_m)
                for subtile_idx in cutlass.range_constexpr(subtile_cnt):
                    subtile_col_offset, subtile_w = epi_spans[subtile_idx]
                    c_rmem_vecs = []
                    for g in cutlass.range_constexpr(num_gemms):
                        _cv = nvvm.tcgen05_ld(shape, cutlass.inttoptr(tmem_col_addr_gemms[g] + subtile_col_offset, 6, mma_c_dtype), num=subtile_w)
                        c_rmem_vecs.append(_cv)
                    c_rmem_vec = c_rmem_vecs[0]
                    col = coord_n_c + subtile_col_offset
                    for j in cutlass.range_constexpr(subtile_w // vsize):
                        col_j = col + j * vsize
                        wq_col = subtile_col_offset + j * vsize
                        vec_f32 = c_rmem_vec[j * vsize : (j + 1) * vsize]

                        # @@INJECT_STG_VEC_BINDINGS@@

                        # @@INJECT_WQ_VALUES@@
                        nvvm.tcgen05_st(shape, cutlass.inttoptr(tmem_col_addr_gemms[0] + wq_col, 6, cutlass.Float32), wq_src)
                nvvm.tcgen05_wait(kind=nvvm.Tcgen05Wait.STORE)
                if cutlass.const_expr(glu_pair):
                    # The tile's first pass (the second paired GEMM, one stage back) has been read for the last time, and every
                    # value loaded from it reached a store above, finished now (python/cudnn/AGENTS.md Rule 11, tensor memory):
                    # its stage goes back to the MMA warp, so that the next tile's first pass runs under the second sweep.
                    nvvm.tcgen05_wait(kind=nvvm.Tcgen05Wait.LOAD)
                    nvvm.tcgen05_fence(nvvm.Tcgen05Fence.BEFORE_THREAD_SYNC)
                    if elect_one:
                        nvvm.mbarrier_arrive(acc_empty_mbar_ptr.subview(acc_stage - 1))
                if cutlass.const_expr(wide_quant_lanes):
                    # A block across the lanes: every epilogue warp's column maxima are in wq_colmax before any warp reads them.
                    nvvm.barrier_cta_sync(barrier_id=EPI_SYNC_BAR_ID, thread_count=num_epilogue_warps * 32)

                # @@INJECT_WQ_SCALE@@
                for subtile_idx in cutlass.range_constexpr(subtile_cnt):
                    subtile_col_offset, subtile_w = epi_spans[subtile_idx]
                    wq_vals = nvvm.tcgen05_ld(shape, cutlass.inttoptr(tmem_col_addr_gemms[0] + subtile_col_offset, 6, cutlass.Float32), num=subtile_w)
                    if cutlass.const_expr(subtile_idx == subtile_cnt - 1):
                        nvvm.tcgen05_wait(kind=nvvm.Tcgen05Wait.LOAD)
                        nvvm.tcgen05_fence(nvvm.Tcgen05Fence.BEFORE_THREAD_SYNC)
                        if elect_one:
                            nvvm.mbarrier_arrive(acc_empty_mbar_ptr.subview(acc_stage))
                    col = coord_n_c + subtile_col_offset
                    for j in cutlass.range_constexpr(subtile_w // vsize):
                        col_j = col + j * vsize
                        wq_col = subtile_col_offset + j * vsize
                        wq_val = wq_vals[j * vsize : (j + 1) * vsize]

                        # @@INJECT_WQ_STORE@@
                # @@WIDE_QUANT_ONLY:END@@
                # @@SHARED_DRAIN_ONLY:BEGIN@@
                # @@EPILOGUE_DRAIN:BEGIN@@
                coord_n_c = tile_n * cgrp_tile_n_cur + n_rank * (cta_tile_mnk[1] * cta_group)

                acc_stage = tile_iter % acc_stages
                if acc_stage == 0 and tile_iter != 0:
                    acc_full_phase_bit = acc_full_phase_bit ^ 1

                while not nvvm.mbarrier_try_wait_parity(acc_full_mbar_ptr.subview(acc_stage), acc_full_phase_bit, time_limit=10_000_000):
                    pass

                if cutlass.const_expr(use_acc_overlap):
                    acc_buf_parity = tile_iter % 2
                    acc_base_col = base_col_id_root + acc_buf_parity * acc_stage_stride
                else:
                    acc_buf_parity = cutlass.Int32(0)
                    acc_base_col = base_col_id_root + acc_stage * acc_region_cols

                for mi in cutlass.range_constexpr(mma_size_m):
                    if cutlass.const_expr(use_acc_overlap and mma_size_m > 1):
                        _mi = mi + (1 - acc_buf_parity) * (mma_size_m - 1 - 2 * mi)
                    else:
                        _mi = mi
                    coord_m = coord_m_tile + _mi * epi_rows_per_mma_m
                    mi_col_base = acc_base_col + _mi * epi_cols_per_mma_m
                    tmem_col_addr_gemms = [(row_id_with_warp_offset << 16) | (mi_col_base + g * acc_gemm_stride) for g in range(num_gemms)]

                    row = coord_m + tidx
                    row_active = True

                    # @@INJECT_AUX_VIEWS@@

                    for subtile_idx in cutlass.range_constexpr(subtile_cnt):
                        if cutlass.const_expr(use_acc_overlap):
                            _sub = subtile_idx + (1 - acc_buf_parity) * (subtile_cnt - 1 - 2 * subtile_idx)
                            subtile_col_offset = _sub * epi_n
                            subtile_w = epi_n
                        else:
                            subtile_col_offset, subtile_w = epi_spans[subtile_idx]
                        c_rmem_vecs = []
                        for g in cutlass.range_constexpr(num_gemms):
                            subtile_tmem_addr = tmem_col_addr_gemms[g] + subtile_col_offset
                            tmem = cutlass.inttoptr(subtile_tmem_addr, 6, mma_c_dtype)
                            _cv = nvvm.tcgen05_ld(shape, tmem, num=subtile_w)
                            c_rmem_vecs.append(_cv)
                        c_rmem_vec = c_rmem_vecs[0]

                        if cutlass.const_expr(cluster_k_reduce):
                            nvvm.tcgen05_wait(kind=nvvm.Tcgen05Wait.LOAD)
                            c_rmem_vec = cluster_split_k_reduce(
                                c_rmem_vec,
                                cluster_mailbox,
                                cluster_ready_mbar_ptr,
                                cluster_free_mbar_ptr,
                                cluster_reduce_iter,
                                k_rank,
                                k_root_rank,
                                cluster_shape_mnk[0] * cluster_shape_mnk[1],
                                split_k_slices,
                                num_epilogue_warps * 32,
                            )
                            cluster_reduce_iter += 1

                        if cutlass.const_expr(not use_acc_overlap):
                            if cutlass.const_expr(mi == mma_size_m - 1 and subtile_idx == subtile_cnt - 1):
                                nvvm.tcgen05_wait(kind=nvvm.Tcgen05Wait.LOAD)
                                nvvm.tcgen05_fence(nvvm.Tcgen05Fence.BEFORE_THREAD_SYNC)
                                if elect_one:
                                    if cutlass.const_expr(cta_group == 2):
                                        nvvm.mbarrier_arrive(
                                            nvvm.mapa(acc_empty_mbar_ptr.subview(acc_stage), pair_leader_rank),
                                            scope=nvvm.MemScope.CLUSTER,
                                            relaxed=True,
                                        )
                                    else:
                                        nvvm.mbarrier_arrive(acc_empty_mbar_ptr.subview(acc_stage))

                        if use_acc_overlap and mi * subtile_cnt + subtile_idx == acc_overlap_subtiles - 1:
                            nvvm.tcgen05_wait(kind=nvvm.Tcgen05Wait.LOAD)
                            nvvm.tcgen05_fence(nvvm.Tcgen05Fence.BEFORE_THREAD_SYNC)
                            if elect_one:
                                if cutlass.const_expr(cta_group == 2):
                                    nvvm.mbarrier_arrive(
                                        nvvm.mapa(acc_empty_mbar_ptr.subview(acc_stage), pair_leader_rank),
                                        scope=nvvm.MemScope.CLUSTER,
                                        relaxed=True,
                                    )
                                else:
                                    nvvm.mbarrier_arrive(acc_empty_mbar_ptr.subview(acc_stage))

                        col = coord_n_c + subtile_col_offset

                        # @@TMA_STORE_ONLY:BEGIN@@
                        if write_epilogue:
                            vec_f32 = c_rmem_vec
                            col_j = col

                            # @@INJECT_EPILOGUE@@

                            # @@INJECT_TMA_STORE_SEQUENCE@@
                        # @@TMA_STORE_ONLY:END@@

                        # @@STG_ONLY:BEGIN@@
                        if write_epilogue and row_active and row < M:
                            for j in cutlass.range_constexpr(subtile_w // vsize):
                                col_j = col + j * vsize
                                if col_j + vsize <= N:
                                    vec_f32 = c_rmem_vec[j * vsize : (j + 1) * vsize]

                                    # @@INJECT_STG_VEC_BINDINGS@@

                                    # @@INJECT_EPILOGUE@@
                        # @@STG_ONLY:END@@

                # @@EPILOGUE_DRAIN:END@@
                # @@SHARED_DRAIN_ONLY:END@@
                if cutlass.const_expr(glu_pair and not wide_quant):
                    # The second paired GEMM's stage (the tile's first pass), loaded together with the first's above.
                    if elect_one:
                        nvvm.mbarrier_arrive(acc_empty_mbar_ptr.subview(acc_stage - 1))
            # glu_pair: a tile runs twice, once per paired GEMM, before the warp fetches the next one.
            glu_fetch = True
            if cutlass.const_expr(glu_pair):
                glu_pass = glu_pass ^ 1
                glu_fetch = glu_pass == 0
            if glu_fetch:
                consumer_stage = clc_iter % CLC_SCHED_STAGES
                if consumer_stage == 0 and clc_iter != 0:
                    clc_full_phase_epi = clc_full_phase_epi ^ 1
                while not nvvm.mbarrier_try_wait_parity(
                    clc_full_mbar_ptr.subview(consumer_stage),
                    clc_full_phase_epi,
                    time_limit=10_000_000,
                ):
                    pass
                m_idx, n_idx, l_idx, vld = cute_clc.clc_response(clc_response_ptr_base + consumer_stage)
                cute.arch.fence_proxy("async.shared", space="cta")
                is_valid = vld
                epi_raw_m = m_idx >> _preferred_cluster_m_shift
                epi_raw_n = n_idx >> _preferred_cluster_n_shift
                epi_nt_m = gridx >> _preferred_cluster_m_shift
                epi_nt_n = gridy >> _preferred_cluster_n_shift
                if cutlass.const_expr(fallback_cluster_shape_mnk is not None):
                    if (cluster_m != cluster_shape_mnk[0]) | (cluster_n != cluster_shape_mnk[1]):
                        epi_raw_m = m_idx >> _fallback_cluster_m_shift
                        epi_raw_n = n_idx >> _fallback_cluster_n_shift
                        epi_nt_m = gridx >> _fallback_cluster_m_shift
                        epi_nt_n = gridy >> _fallback_cluster_n_shift
                tile_m, tile_n = _l2_swizzle_tile(
                    epi_raw_m,
                    epi_raw_n,
                    epi_nt_m,
                    epi_nt_n,
                    swizzle_w,
                    identity=tile_swizzle_n == 1,
                )
                tile_l = l_idx // cluster_shape_mnk[2]
                nvvm.bar_warp_sync(0xFFFFFFFF)
                if elect_one:
                    empty_remote = nvvm.mapa(clc_empty_mbar_ptr.subview(consumer_stage), 0)
                    nvvm.mbarrier_arrive(empty_remote, scope=nvvm.MemScope.CLUSTER, relaxed=True)
                clc_iter += 1

            tile_iter += 1

        if cutlass.const_expr(use_acc_overlap):
            nvvm.tcgen05_wait(kind=nvvm.Tcgen05Wait.LOAD)
            nvvm.tcgen05_fence(nvvm.Tcgen05Fence.BEFORE_THREAD_SYNC)
            if elect_one:
                nvvm.mbarrier_arrive(tmem_dealloc_mbar_ptr)

        # @@TMA_STORE_ONLY:BEGIN@@
        if warp_idx == 0:
            nvvm.cp_async_bulk_wait_group(0, read=True)
        # @@TMA_STORE_ONLY:END@@

    if warp_idx >= promo_warp_id_start:
        nvvm.setmaxregister(promo_reg_count, nvvm.SetMaxRegisterAction.INCREASE)
        nvvm.barrier_cta_sync(barrier_id=TMEM_ALLOC_BARRIER_ID, thread_count=tmem_alloc_bar_count)
        tmem_raw_addr = tmem_ptr_i32.load()
        base_col_id_root = tmem_raw_addr & 0xFFFF
        base_row_id = tmem_raw_addr >> 16

        if cutlass.const_expr(USE_PDL):
            nvvm.griddepcontrol("wait")

        # This thread's TMEM lane, which is its row inside an MMA row block ...
        promo_lane = (warp_idx % 4) * 32 + tidx % 32
        promo_row = (base_row_id + (warp_idx % 4) * 32) << 16
        promo_shape = nvvm.Tcgen05LdStShape.SHAPE_32X32B
        # ... and its share of an accumulator's columns: promo_mi_count MMA row blocks from promo_mi0 on, and in
        # each of them promo_n_cols tile columns from promo_n0 on.
        promo_col0 = ((warp_idx - promo_warp_id_start) // 4) * promo_cols
        promo_mi0 = promo_col0 // epi_cols_per_mma_m
        promo_n0 = promo_col0 % epi_cols_per_mma_m
        # Kernel-order scale views: A's is (m // block_m, k // block_k, l), B's is (k // block_k, n // block_n, l).
        if cutlass.const_expr(sfa_present):
            sfa_ptr = sfa_tensors[0].iterator
            sfa_stride_m = cutlass.Int64(sfa_tensors[0].stride[0])
            sfa_stride_k = cutlass.Int64(sfa_tensors[0].stride[1])
            sfa_stride_l = cutlass.Int64(sfa_tensors[0].stride[2])
        if cutlass.const_expr(sfb_present):
            sfb_ptr = sfb_tensors[0].iterator
            sfb_stride_k = cutlass.Int64(sfb_tensors[0].stride[0])
            sfb_stride_n = cutlass.Int64(sfb_tensors[0].stride[1])
            sfb_stride_l = cutlass.Int64(sfb_tensors[0].stride[2])
        if cutlass.const_expr(promo_in_registers):
            # The running sum of this thread's share of the tile, one fp32 per accumulator column.
            promo_sum = cutlass.Array(cutlass.Float32, promo_cols, space=cutlass.AddressSpace.rmem)
        # The raw scales of the window after the one being promoted: their global loads are issued a window
        # early, so they are in flight while this window is promoted instead of ahead of the next one's TMEM reads.
        if cutlass.const_expr(sfa_present):
            sfa_next = cutlass.Array(sfa_dtype, promo_mi_count, space=cutlass.AddressSpace.rmem)
        if cutlass.const_expr(sfb_present):
            sfb_next = cutlass.Array(sfb_dtype, sfb_groups, space=cutlass.AddressSpace.rmem)
        # The windows that start inside K (window * _promo_window_k < k; a later one is the zero-filled tail of the last
        # K tile), and the last K block of each scale, which a load for a window past K reads.
        live_windows = cutlass.Int32((k + (_promo_window_k - 1)) // _promo_window_k)
        if cutlass.const_expr(sfa_present):
            sfa_last_block = cutlass.Int32(cutlass.max((k - 1) // sfa_block_k, 0))
        if cutlass.const_expr(sfb_present):
            sfb_last_block = cutlass.Int32(cutlass.max((k - 1) // sfb_block_k, 0))

        tile_m = init_tile_m
        tile_n = init_tile_n
        tile_l = init_tile_l
        tile_iter = cutlass.Int32(0)
        # CLC fetches so far, and the pass of the tile in hand (glu_pair runs every tile twice).
        clc_iter = cutlass.Int32(0)
        glu_pass = cutlass.Int32(0)
        is_valid = cutlass.Int32(1)
        clc_full_phase_promo = cutlass.Int32(0)
        partial_iter = cutlass.Int32(0)
        partial_full_phase_bit = cutlass.Int32(0)
        while is_valid != 0:
            coord_m_tile = tile_m * cgrp_tile_m_cur + m_rank * cta_tile_mnk[0]
            coord_n_c = tile_n * cgrp_tile_n_cur + n_rank * (cta_tile_mnk[1] * cta_group)
            # This tile's batch and K range, exactly as the TMA and MMA warps walk them.
            if cutlass.const_expr(split_k_slices > 1):
                batch_tile_l = tile_l // split_k_slices
                if cutlass.const_expr(cluster_k_reduce):
                    split_idx = cutlass.Int64(k_rank)
                else:
                    split_idx = cutlass.Int64(tile_l % split_k_slices)
                k_tiles_per_split = num_k_tiles // split_k_slices
                k_tiles_remainder = num_k_tiles % split_k_slices
                k_begin = split_idx * k_tiles_per_split + cutlass.min(split_idx, k_tiles_remainder)
                k_end = (split_idx + 1) * k_tiles_per_split + cutlass.min(split_idx + 1, k_tiles_remainder)
            else:
                batch_tile_l = tile_l
                k_begin = cutlass.Int64(0)
                k_end = num_k_tiles
            if cutlass.const_expr(sfa_present):
                if cutlass.const_expr(sfa_batch_broadcast):
                    sfa_l = cutlass.Int64(0)
                else:
                    sfa_l = cutlass.Int64(batch_tile_l)
            if cutlass.const_expr(glu_pair and sfb_present):
                # This pass's GEMM: the first weight's scales or the second's.
                sfb_ptr = sfb_tensors[0].iterator
                sfb_stride_k = cutlass.Int64(sfb_tensors[0].stride[0])
                sfb_stride_n = cutlass.Int64(sfb_tensors[0].stride[1])
                sfb_stride_l = cutlass.Int64(sfb_tensors[0].stride[2])
                if glu_pass == 0:
                    sfb_ptr = sfb_tensors[1].iterator
                    sfb_stride_k = cutlass.Int64(sfb_tensors[1].stride[0])
                    sfb_stride_n = cutlass.Int64(sfb_tensors[1].stride[1])
                    sfb_stride_l = cutlass.Int64(sfb_tensors[1].stride[2])
            if cutlass.const_expr(sfb_present):
                if cutlass.const_expr(sfb_batch_broadcast):
                    sfb_l = cutlass.Int64(0)
                else:
                    sfb_l = cutlass.Int64(batch_tile_l)

            acc_stage = tile_iter % acc_stages
            acc_col = base_col_id_root + acc_stage * acc_region_cols + promo_col0
            first_inst = k_begin * num_k_insts
            # The tile's windows (Int32, as the scale loads index them).
            first_window = cutlass.Int32(first_inst // insts_per_window)
            last_window = cutlass.Int32((k_end * num_k_insts - 1) // insts_per_window)
            if cutlass.const_expr(split_k_slices > 1):
                # A split's first window may start ahead of the split's first K element; it is live when that
                # element is inside K.
                first_live = first_inst * mma_inst_k_elems < k
            if cutlass.const_expr(promo_in_registers):
                for c in cutlass.range_constexpr(promo_cols):
                    promo_sum[c] = cutlass.Float32(0.0)
            # The first window's scales. This thread's tile columns start at a multiple of their count, so each
            # run of sfb_group_cols of them lies in one B scale block. Every scale load addresses a scale line (row
            # or column, computed here once per tile) plus a K block computed from the window index (_load_sf).
            if cutlass.const_expr(sfa_present):
                sfa_lines = []
                for mi in cutlass.range_constexpr(promo_mi_count):
                    row = coord_m_tile + (promo_mi0 + mi) * epi_rows_per_mma_m + promo_lane
                    sfa_lines.append(_sfa_line(sfa_ptr, sfa_stride_m, sfa_stride_l, sfa_l, row, M))
                    sfa_next[mi] = _load_sf(sfa_lines[mi], sfa_stride_k, first_window, _sfa_block_windows, sfa_last_block)
            if cutlass.const_expr(sfb_present):
                sfb_lines = []
                for grp in cutlass.range_constexpr(sfb_groups):
                    col = coord_n_c + promo_n0 + grp * sfb_group_cols
                    sfb_lines.append(_sfb_line(sfb_ptr, sfb_stride_n, sfb_stride_l, sfb_l, col, N))
                    sfb_next[grp] = _load_sf(sfb_lines[grp], sfb_stride_k, first_window, _sfb_block_windows, sfb_last_block)
            for window in range(first_window, last_window + 1):
                partial_slot = partial_iter % partial_stages
                if partial_slot == 0 and partial_iter != 0:
                    partial_full_phase_bit = partial_full_phase_bit ^ 1
                # Every scale is constant over the window, so its first K index addresses them all. A window
                # past K (the zero-filled tail of the last K tile) holds an exact zero partial: scale it by zero
                # instead of by a scale block that does not exist.
                window_live = window < live_windows
                if cutlass.const_expr(split_k_slices > 1):
                    window_live = window_live & ((window != first_window) | first_live)

                # Take this window's scales, loaded during the previous one, and issue the next window's loads.
                row_scales = []
                for mi in cutlass.range_constexpr(promo_mi_count):
                    row_scale = cutlass.Float32(1.0)
                    if cutlass.const_expr(sfa_present):
                        row = coord_m_tile + (promo_mi0 + mi) * epi_rows_per_mma_m + promo_lane
                        raw = sfa_next[mi]
                        sfa_next[mi] = _load_sf(sfa_lines[mi], sfa_stride_k, window + 1, _sfa_block_windows, sfa_last_block)
                        row_scale = cutlass.Float32(0.0)
                        if (row < M) & window_live:
                            row_scale = raw.to(cutlass.Float32)
                    row_scales.append(row_scale)
                col_scales = []
                if cutlass.const_expr(sfb_present):
                    for grp in cutlass.range_constexpr(sfb_groups):
                        col = coord_n_c + promo_n0 + grp * sfb_group_cols
                        raw = sfb_next[grp]
                        sfb_next[grp] = _load_sf(sfb_lines[grp], sfb_stride_k, window + 1, _sfb_block_windows, sfb_last_block)
                        col_scale = cutlass.Float32(0.0)
                        if (col < N) & window_live:
                            col_scale = raw.to(cutlass.Float32)
                        col_scales.append(col_scale)
                # scales[mi][grp]: what this lane's partial of row block mi is multiplied by in column run grp.
                scales = []
                for mi in cutlass.range_constexpr(promo_mi_count):
                    if cutlass.const_expr(sfb_present):
                        scales.append([row_scales[mi] * col_scales[grp] for grp in range(sfb_groups)])
                    else:
                        scales.append([row_scales[mi]])

                while not nvvm.mbarrier_try_wait_parity(
                    partial_full_mbar_ptr.subview(partial_slot),
                    partial_full_phase_bit,
                    time_limit=10_000_000,
                ):
                    pass
                nvvm.tcgen05_fence(nvvm.Tcgen05Fence.AFTER_THREAD_SYNC)

                partial_col = base_col_id_root + partial_col_base + partial_slot * acc_region_cols + promo_col0
                if cutlass.const_expr(promo_in_registers):
                    for mi in cutlass.range_constexpr(promo_mi_count):
                        for ch in cutlass.range_constexpr(promo_chunks):
                            col_off = mi * epi_cols_per_mma_m + ch * promo_chunk_cols
                            sum_off = mi * promo_n_cols + ch * promo_chunk_cols
                            part = nvvm.tcgen05_ld(promo_shape, cutlass.inttoptr(promo_row | (partial_col + col_off), 6, mma_acc_dtype), num=promo_chunk_cols)
                            if cutlass.const_expr(mma_acc_dtype is cutlass.Int32):
                                part = part.to(cutlass.Float32)
                            for e in cutlass.range_constexpr(0, promo_chunk_cols, 2):
                                c = ch * promo_chunk_cols + e
                                sum0, sum1 = _promo_fma_pair(
                                    scales[mi][c // sfb_group_cols],
                                    scales[mi][(c + 1) // sfb_group_cols],
                                    part[e],
                                    part[e + 1],
                                    promo_sum[sum_off + e],
                                    promo_sum[sum_off + e + 1],
                                )
                                promo_sum[sum_off + e] = sum0
                                promo_sum[sum_off + e + 1] = sum1
                else:
                    for mi in cutlass.range_constexpr(promo_mi_count):
                        for ch in cutlass.range_constexpr(promo_chunks):
                            col_off = mi * epi_cols_per_mma_m + ch * promo_chunk_cols
                            part = nvvm.tcgen05_ld(promo_shape, cutlass.inttoptr(promo_row | (partial_col + col_off), 6, mma_acc_dtype), num=promo_chunk_cols)
                            if cutlass.const_expr(mma_acc_dtype is cutlass.Int32):
                                part = part.to(cutlass.Float32)
                            scale_vec = cutlass.Vector.from_elements(
                                tuple(scales[mi][(ch * promo_chunk_cols + c) // sfb_group_cols] for c in range(promo_chunk_cols)), cutlass.Float32
                            )
                            main = nvvm.tcgen05_ld(promo_shape, cutlass.inttoptr(promo_row | (acc_col + col_off), 6, cutlass.Float32), num=promo_chunk_cols)
                            nvvm.tcgen05_wait(kind=nvvm.Tcgen05Wait.LOAD)
                            total = part * scale_vec
                            # The first window overwrites whatever an earlier tile left in this stage.
                            if window != first_window:
                                total = total + main
                            nvvm.tcgen05_st(promo_shape, cutlass.inttoptr(promo_row | (acc_col + col_off), 6, cutlass.Float32), total)

                # Partial reads (and main writes) complete before the MMA may refill the partial buffer.
                if cutlass.const_expr(promo_in_registers):
                    nvvm.tcgen05_wait(kind=nvvm.Tcgen05Wait.LOAD)
                else:
                    nvvm.tcgen05_wait(kind=nvvm.Tcgen05Wait.STORE)
                nvvm.tcgen05_fence(nvvm.Tcgen05Fence.BEFORE_THREAD_SYNC)
                if elect_one:
                    if cutlass.const_expr(cta_group == 2):
                        nvvm.mbarrier_arrive(
                            nvvm.mapa(partial_empty_mbar_ptr.subview(partial_slot), pair_leader_rank),
                            scope=nvvm.MemScope.CLUSTER,
                            relaxed=True,
                        )
                    else:
                        nvvm.mbarrier_arrive(partial_empty_mbar_ptr.subview(partial_slot))
                partial_iter += 1

            if cutlass.const_expr(promo_in_registers):
                # The MMA warp committed this tile's windows only after the epilogue drained the stage's
                # previous tile. An empty K range has no window, hence no such order: it stores nothing.
                if first_window <= last_window:
                    if cutlass.const_expr(acc_in_partial):
                        # No main stage: the sum goes to the partial buffer of the tile's last window, which this thread
                        # has read (the wait above) and the MMA warp refills only once the epilogue has drained it. The
                        # MMA warp waited for the previous tile's drain before this tile's second window, or before its
                        # first when it has one, so this tile's acc_full phase follows that drain.
                        acc_col = base_col_id_root + partial_col_base + ((partial_iter + partial_stages - 1) % partial_stages) * acc_region_cols + promo_col0
                    for mi in cutlass.range_constexpr(promo_mi_count):
                        for ch in cutlass.range_constexpr(promo_chunks):
                            col_off = mi * epi_cols_per_mma_m + ch * promo_chunk_cols
                            sum_off = mi * promo_n_cols + ch * promo_chunk_cols
                            total = cutlass.Vector.from_elements(tuple(promo_sum[sum_off + c] for c in range(promo_chunk_cols)), cutlass.Float32)
                            nvvm.tcgen05_st(promo_shape, cutlass.inttoptr(promo_row | (acc_col + col_off), 6, cutlass.Float32), total)
                    nvvm.tcgen05_wait(kind=nvvm.Tcgen05Wait.STORE)
                    nvvm.tcgen05_fence(nvvm.Tcgen05Fence.BEFORE_THREAD_SYNC)
            # The stores are fenced above: the stage now holds the whole K range of the tile.
            if elect_one:
                nvvm.mbarrier_arrive(acc_full_mbar_ptr.subview(acc_stage))

            # glu_pair: a tile runs twice, once per paired GEMM, before the warp fetches the next one.
            glu_fetch = True
            if cutlass.const_expr(glu_pair):
                glu_pass = glu_pass ^ 1
                glu_fetch = glu_pass == 0
            if glu_fetch:
                consumer_stage = clc_iter % CLC_SCHED_STAGES
                if consumer_stage == 0 and clc_iter != 0:
                    clc_full_phase_promo = clc_full_phase_promo ^ 1
                while not nvvm.mbarrier_try_wait_parity(
                    clc_full_mbar_ptr.subview(consumer_stage),
                    clc_full_phase_promo,
                    time_limit=10_000_000,
                ):
                    pass
                m_idx, n_idx, l_idx, vld = cute_clc.clc_response(clc_response_ptr_base + consumer_stage)
                cute.arch.fence_proxy("async.shared", space="cta")
                is_valid = vld
                promo_raw_m = m_idx >> _preferred_cluster_m_shift
                promo_raw_n = n_idx >> _preferred_cluster_n_shift
                promo_nt_m = gridx >> _preferred_cluster_m_shift
                promo_nt_n = gridy >> _preferred_cluster_n_shift
                if cutlass.const_expr(fallback_cluster_shape_mnk is not None):
                    if (cluster_m != cluster_shape_mnk[0]) | (cluster_n != cluster_shape_mnk[1]):
                        promo_raw_m = m_idx >> _fallback_cluster_m_shift
                        promo_raw_n = n_idx >> _fallback_cluster_n_shift
                        promo_nt_m = gridx >> _fallback_cluster_m_shift
                        promo_nt_n = gridy >> _fallback_cluster_n_shift
                tile_m, tile_n = _l2_swizzle_tile(
                    promo_raw_m,
                    promo_raw_n,
                    promo_nt_m,
                    promo_nt_n,
                    swizzle_w,
                    identity=tile_swizzle_n == 1,
                )
                tile_l = l_idx
                nvvm.bar_warp_sync(0xFFFFFFFF)
                if elect_one:
                    empty_remote = nvvm.mapa(clc_empty_mbar_ptr.subview(consumer_stage), 0)
                    nvvm.mbarrier_arrive(empty_remote, scope=nvvm.MemScope.CLUSTER, relaxed=True)
                clc_iter += 1
            tile_iter += 1

    if cutlass.const_expr(cluster_k_reduce or cta_group == 2):
        # DSMEM slots must outlive every peer's final load and acknowledgement. A pair's follower releases the leader's
        # partial accumulators with relaxed remote arrives that nothing else orders before the leader exits: every
        # thread arrives here (release) after its last remote operation and waits (acquire) for the cluster's others.
        nvvm.barrier_cluster_arrive()
        nvvm.barrier_cluster_wait()


_kernel.set_name_prefix("cudnn")


@cute.jit
def _host(
    problem_size: tuple,
    # @@INJECT_HOST_AB_PARAMS@@
    # @@INJECT_HOST_TAP_PARAMS@@
    # @@INJECT_HOST_AUX_PARAMS@@
    # @@TMA_STORE_ONLY:BEGIN@@
    # @@INJECT_HOST_TMA_C_PARAMS@@
    # @@TMA_STORE_ONLY:END@@
    # @@SPLITK_ONLY:BEGIN@@
    splitk_partials: cute.Tensor,
    # @@SPLITK_ONLY:END@@
    stream: _cuda.CUstream,
) -> None:
    # @@INJECT_HOST_AB_LISTS@@

    m = problem_size[0]
    n = problem_size[1]
    k_sym = problem_size[2]
    batch = problem_size[3]
    a_stride_m = problem_size[4]
    a_stride_k = problem_size[5]
    a_stride_l = problem_size[6]
    b_stride_n = problem_size[7]
    b_stride_k = problem_size[8]
    b_stride_l = problem_size[9]

    # @@INJECT_HOST_REDUCTION_STRIDES@@

    if cutlass.const_expr(matmul_a_batch == 1):
        a_batch = 1
    else:
        a_batch = batch
    if cutlass.const_expr(matmul_b_batch == 1):
        b_batch = 1
    else:
        b_batch = batch

    tma_a_desc_list = []
    for _a_op in _a_operands:
        if cutlass.const_expr(a_is_m_major):
            tma_a_desc_list.append(
                _tma.create_tensor_map_tiled(
                    global_address=_a_op.iterator.toint(),
                    dtype=a_tma_desc_dtype,
                    global_dims=[m, k_sym, a_batch],
                    global_strides=[
                        a_stride_k * a_dtype.width // 128,
                        a_stride_l * a_dtype.width // 128,
                    ],
                    box_dims=[a_tma_group_elems, cta_tile_mnk[2], 1],
                    swizzle=a_tma_swizzle,
                    tma_format=a_tma_format,
                )
            )
        else:
            tma_a_desc_list.append(
                _tma.create_tensor_map_tiled(
                    global_address=_a_op.iterator.toint(),
                    dtype=a_tma_desc_dtype,
                    global_dims=[k_sym, m, a_batch],
                    global_strides=[
                        a_stride_m * a_dtype.width // 128,
                        a_stride_l * a_dtype.width // 128,
                    ],
                    box_dims=[cta_tile_mnk[2], a_tma_box_m, 1],
                    swizzle=a_tma_swizzle,
                    tma_format=a_tma_format,
                )
            )
    tma_b_desc_list = []
    for _b_op in _b_operands:
        if cutlass.const_expr(b_is_n_major):
            tma_b_desc_list.append(
                _tma.create_tensor_map_tiled(
                    global_address=_b_op.iterator.toint(),
                    dtype=b_tma_desc_dtype,
                    global_dims=[n, k_sym, b_batch],
                    global_strides=[
                        b_stride_k * b_dtype.width // 128,
                        b_stride_l * b_dtype.width // 128,
                    ],
                    box_dims=[b_tma_group_elems, cta_tile_mnk[2], 1],
                    swizzle=b_tma_swizzle,
                    tma_format=b_tma_format,
                )
            )
        else:
            tma_b_desc_list.append(
                _tma.create_tensor_map_tiled(
                    global_address=_b_op.iterator.toint(),
                    dtype=b_tma_desc_dtype,
                    global_dims=[k_sym, n, b_batch],
                    global_strides=[
                        b_stride_n * b_dtype.width // 128,
                        b_stride_l * b_dtype.width // 128,
                    ],
                    box_dims=[cta_tile_mnk[2], cta_tile_mnk[1] // b_mcast_slices, 1],
                    swizzle=b_tma_swizzle,
                    tma_format=b_tma_format,
                )
            )
    # @@TMA_STORE_ONLY:BEGIN@@
    # @@INJECT_HOST_TMA_C_LISTS@@
    # @@INJECT_HOST_TMA_C_DESCS@@
    # @@TMA_STORE_ONLY:END@@

    cluster_m = cluster_shape_mnk[0]
    cluster_n = cluster_shape_mnk[1]
    cgrp_tile_m = cgrp_tile_mnk[0]
    cgrp_tile_n = cgrp_tile_mnk[1]
    num_tile_m_host = (m + cgrp_tile_m - 1) // cgrp_tile_m
    num_tile_n_host = (n + cgrp_tile_n - 1) // cgrp_tile_n
    grid_x = num_tile_m_host * cluster_m
    grid_y = num_tile_n_host * cluster_n
    grid_shape = (grid_x, grid_y, batch * split_k_slices)
    # Resolve shape-only rasterization once per launch on the host.
    swizzle_w_host = _auto_swizzle_w(m, n, k_sym, num_tile_n_host)
    launch = _kernel(
        problem_size[0],
        problem_size[1],
        problem_size[2],
        swizzle_w_host,
        # @@INJECT_HOST_KERNEL_DESC_PASS@@
        # @@INJECT_HOST_TAP_PASS@@
        # @@INJECT_HOST_REDUCTION_STRIDE_PASS@@
        # @@INJECT_HOST_AUX_PASS@@
        # @@TMA_STORE_ONLY:BEGIN@@
        # @@INJECT_HOST_TMA_C_PASS@@
        # @@TMA_STORE_ONLY:END@@
        # @@SPLITK_ONLY:BEGIN@@
        splitk_partials,
        # @@SPLITK_ONLY:END@@
    )
    if cutlass.const_expr(fallback_cluster_shape_mnk is None):
        launch.launch(
            grid=grid_shape,
            block=(threads_per_cta, 1, 1),
            cluster=cluster_shape_mnk,
            # One CTA per SM fixes the register count at entry, which is what lets the assembler give the
            # promotion warps the registers they raise themselves to (setmaxnreg) for the running sum.
            min_blocks_per_mp=1,
            use_pdl=USE_PDL,
            stream=stream,
        )
    else:
        launch.launch(
            grid=grid_shape,
            block=(threads_per_cta, 1, 1),
            cluster=cluster_shape_mnk,
            fallback_cluster=fallback_cluster_shape_mnk,
            min_blocks_per_mp=1,
            use_pdl=USE_PDL,
            stream=stream,
        )

    # @@SPLITK_ONLY:BEGIN@@
    _splitk_reduce_kernel(
        m,
        n,
        batch,
        splitk_partials,
        (
            # @@INJECT_HOST_TAP_PASS@@
        ),
        (
            # @@INJECT_HOST_REDUCTION_STRIDE_PASS@@
        ),
        (
            # @@INJECT_HOST_AUX_PASS@@
        ),
        _splitk_epilogue,
        split_k_slices,
        splitk_reduce_elems,
        USE_PDL,
    ).launch(
        grid=(
            (m + SPLITK_REDUCE_TILE_M - 1) // SPLITK_REDUCE_TILE_M,
            (n + splitk_reduce_tile_n(split_k_slices, splitk_reduce_elems) - 1) // splitk_reduce_tile_n(split_k_slices, splitk_reduce_elems),
            batch,
        ),
        block=(SPLITK_REDUCE_THREADS, 1, 1),
        use_pdl=USE_PDL,
        stream=stream,
    )
    # @@SPLITK_ONLY:END@@


@lru_cache(maxsize=None)
def compile() -> Callable:
    out_vec_elems = vec_bytes_epi // (cd_dtype.width // 8)
    a_stride_elems = 128 // a_dtype.width
    b_stride_elems = 128 // b_dtype.width
    sym_m = cute.sym_int64()
    sym_n = cute.sym_int64(divisibility=out_vec_elems)
    sym_k = cute.sym_int64()
    # Packed K extent: same reasoning as sym_k -- no CTA-tile multiple is required.
    sym_akp = cute.sym_int64()
    sym_bkp = cute.sym_int64()
    sym_l = cute.sym_int64()
    if matmul_a_batch == 1:
        sym_a_l = 1
    else:
        sym_a_l = sym_l
    if matmul_b_batch == 1:
        sym_b_l = 1
    else:
        sym_b_l = sym_l

    def _make_fake_a():
        return make_fake_compact_tensor(
            a_fake_dtype,
            (sym_m, sym_akp, sym_a_l),
            stride_order=(0, 1, 2) if a_is_m_major else (1, 0, 2),
            assumed_align=16,
        )

    def _make_fake_b():
        return make_fake_compact_tensor(
            b_fake_dtype,
            (sym_n, sym_bkp, sym_b_l),
            stride_order=(0, 1, 2) if b_is_n_major else (1, 0, 2),
            assumed_align=16,
        )

    def _make_fake_sfa():
        return cute.runtime.make_fake_tensor(
            sfa_dtype,
            (cute.sym_int64(), cute.sym_int64(), cute.sym_int64()),
            stride=(cute.sym_int64(), cute.sym_int64(), cute.sym_int64()),
            assumed_align=sfa_dtype.width // 8,
        )

    def _make_fake_sfb():
        return cute.runtime.make_fake_tensor(
            sfb_dtype,
            (cute.sym_int64(), cute.sym_int64(), cute.sym_int64()),
            stride=(cute.sym_int64(), cute.sym_int64(), cute.sym_int64()),
            assumed_align=sfb_dtype.width // 8,
        )

    # @@TMA_STORE_ONLY:BEGIN@@
    def _make_fake_c(_dt, _div, _mm):
        return make_fake_compact_tensor(
            _dt,
            (sym_m, sym_n // _div, sym_l),
            stride_order=(0, 1, 2) if _mm else (1, 0, 2),
            assumed_align=16,
        )

    # @@INJECT_COMPILE_TMA_C_FAKES@@
    # @@TMA_STORE_ONLY:END@@

    # @@INJECT_COMPILE_AB_FAKES@@

    # The operand's unit stride (m/n when MN-major, k when K-major) never reaches TMA, so it carries no 16B contract.
    sym_a_stride_m = cute.sym_int64() if a_is_m_major else cute.sym_int64(divisibility=a_stride_elems)
    sym_a_stride_k = cute.sym_int64(divisibility=a_stride_elems) if a_is_m_major else cute.sym_int64()
    sym_a_stride_l = cute.sym_int64(divisibility=a_stride_elems)
    sym_b_stride_n = cute.sym_int64() if b_is_n_major else cute.sym_int64(divisibility=b_stride_elems)
    sym_b_stride_k = cute.sym_int64(divisibility=b_stride_elems) if b_is_n_major else cute.sym_int64()
    sym_b_stride_l = cute.sym_int64(divisibility=b_stride_elems)

    # @@INJECT_COMPILE_REDUCTION_STRIDE_DECLS@@

    # @@INJECT_COMPILE_TAP_FAKES@@

    problem_size = (
        sym_m,
        sym_n,
        sym_k,
        sym_l,
        sym_a_stride_m,
        sym_a_stride_k,
        sym_a_stride_l,
        sym_b_stride_n,
        sym_b_stride_k,
        sym_b_stride_l,
        # @@INJECT_COMPILE_REDUCTION_STRIDE_SYMBOLS@@
    )

    # @@INJECT_COMPILE_AUX_FAKES@@
    # @@SPLITK_ONLY:BEGIN@@
    sym_partials_elems = cute.sym_int64()
    fake_splitk_partials = cute.runtime.make_fake_tensor(cutlass.Float32, (sym_partials_elems,), stride=(1,), assumed_align=16)
    # @@SPLITK_ONLY:END@@

    _fake_stream = make_fake_stream(use_tvm_ffi_env_stream=False)
    return _compile_cached(
        _host,
        problem_size,
        # @@INJECT_COMPILE_AB_PASS@@
        # @@INJECT_COMPILE_TAP_PASS@@
        # @@INJECT_COMPILE_AUX_PASS@@
        # @@TMA_STORE_ONLY:BEGIN@@
        # @@INJECT_COMPILE_TMA_C_PASS@@
        # @@TMA_STORE_ONLY:END@@
        # @@SPLITK_ONLY:BEGIN@@
        fake_splitk_partials,
        # @@SPLITK_ONLY:END@@
        stream=_fake_stream,
        options=frost_compile_options,
        # persistent object across processes (cudnn.frost.compiled_cache); the digest of THIS source is the key
        cache_key=globals().get("FROST_SOURCE_DIGEST"),
        symbol="frost_gemm",
    )
