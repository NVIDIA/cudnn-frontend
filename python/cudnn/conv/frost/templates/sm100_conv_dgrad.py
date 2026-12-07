# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shape-generic unit-stride dgrad: output (N*D*H*W, C), reduction T*R*S*K.

    dX[n, c, d, h, w] = sum over (k, t, r, s) of
        dY[n, k,
           d + padding[0] - t*dilation[0],
           h + padding[1] - r*dilation[1],
           w + padding[2] - s*dilation[2]] * W[k, c, t, r, s]

The filter is indexed in reversed spatial order t_tilde = T - 1 - t,
r_tilde = R - 1 - r, s_tilde = S - 1 - s in [0, T) x [0, R) x [0, S).

Warp roles (block = 6 warps, 192 threads):

    warps 0-3   epilogue: TMEM -> registers -> SMEM -> 2D TMA store of dX
    warp 4      MMA: issues the tcgen05.mma chain and both accumulator commits
    warp 5      producer: TMA loads of the dY (im2col) and W (tiled) TMA boxes
"""

from dataclasses import replace
from functools import lru_cache
from typing import Any, Callable, Type

from cuda.bindings import driver as cuda_driver
import cutlass
from cutlass import Numeric, utils
from cutlass._mlir.dialects import llvm
import cutlass.cute as cute
from cutlass.cute.runtime import make_fake_compact_tensor, make_fake_stream
from cutlass.experimental import primitives as prims
import cutlass.experimental.cuda as cuda
from cudnn._cutlass_compat import setmaxregister_decrease, setmaxregister_increase
from cudnn._cutlass_helpers import static_persistent_tile_scheduler as scheduler

from cudnn.frost.device import build_target, device_context, shared_memory_per_block_optin
from cudnn.frost.tile_dsl.consume import consume_then_arrive, consume_then_arrive_on_peer, release_zero
from ..tile_config import ConvTileConfig
from .epilogue import get_backward_epilogue_op, get_epilogue_op
from .sm100_common import (
    OperandLayout,
    _BITS_PER_BYTE,
    _EpiDatapath,
    _MAX_AB_STAGES,
    _MMA_INST_K_BYTES,
    _NUM_C_STAGES,
    _SMEM_ALIGNMENT,
    _c_smem_swizzle,
    _mma_kind_for_dtype,
    _select_ab_stages,
    _select_epi_datapath,
    _to_tensor_map_swizzle,
)

DEFAULT_CONFIG = ConvTileConfig(128, 128, 128, 1)

# Hardware, layout, and swizzle constants
_SMEM_DESC_UNIT_BYTES = 16
_TENSOR_ALIGN_BYTES = 16
_TENSOR_ALIGN_BITS = _TENSOR_ALIGN_BYTES * _BITS_PER_BYTE
_TMEM_COLS = 512

# Pipeline stage counts, warp roles, and synchronization constants
_NUM_ACC_STAGES = 2
_WARP_SIZE = 32
_ALLOCATOR_WARP_ID = 0
_NUM_EPI_WARPS = 4
_MMA_WARP_ID = 4
_TMA_WARP_ID = 5
_NUM_WARPS = 6
_EPI_THREADS = _NUM_EPI_WARPS * _WARP_SIZE
_TMEM_ALLOC_SYNC_THREADS = (_NUM_EPI_WARPS + 1) * _WARP_SIZE
_TMEM_ALLOC_BAR_ID = 1
_EPI_SYNC_BAR_ID = 2
_MBAR_WAIT_TIMEOUT = 10_000_000
_NON_EPI_REG_COUNT = 64
_EPI_REG_COUNT = 232

# Epilogue staging constants
_STMATRIX_ROW_LANES = 16
_STMATRIX_CHANNEL_HALVES = 2
_STMATRIX_WORDS = 4
_STMATRIX_ALIGN_BYTES = 32
_SWIZZLE_32B_MASK = 128
_SWIZZLE_32B_SHIFT = 3
_LDTM_CONTIGUOUS_CHANNELS = 32
_STORE_SWIZZLED_ALIGN_BYTES = 64
_WIDE_SUBTILE_N = 64


def _select_dgrad_epi_datapath(config: ConvTileConfig, output_dtype: Type[Numeric]) -> _EpiDatapath:
    epi_datapath = _select_epi_datapath(config.cta_tile_m, config.use_2cta_instrs, output_dtype)
    if epi_datapath.store_kind == "swizzled" and output_dtype.width <= 16 and config.cta_tile_n % (epi_datapath.warp_n_count * _WIDE_SUBTILE_N) == 0:
        return replace(epi_datapath, subtile_n=_WIDE_SUBTILE_N, ldtm_repx=_WIDE_SUBTILE_N)
    return epi_datapath


def check_config(config: ConvTileConfig, output_dtype: Type[Numeric]) -> None:
    """The K-major A swizzle is 64B or 128B, and TMEM bands must hold full output subtiles."""
    if config.cta_tile_k_bytes not in (64, 128):
        raise ValueError("frost_conv_dgrad requires 64- or 128-byte reduction stages")
    epi_datapath = _select_dgrad_epi_datapath(config, output_dtype)
    n_band_width = epi_datapath.warp_n_count * epi_datapath.subtile_n
    if config.cta_tile_n % n_band_width:
        raise ValueError(f"frost_conv_dgrad: TILE_N must be divisible by {n_band_width} for this epilogue datapath")


@cute.kernel
def _kernel(
    tile_sched_params: scheduler.PersistentTileSchedulerParams,
    reduction_tiles: cutlass.Int32,
    k_tiles: cutlass.Int32,
    dhw_divisors: tuple[cute.FastDivmodDivisorV2, cute.FastDivmodDivisorV2, cute.FastDivmodDivisorV2],
    trs: tuple[cutlass.Int32, cutlass.Int32, cutlass.Int32],
    dy_map: cutlass.GridConstant[cuda.TensorMap],
    w_map: cutlass.GridConstant[cuda.TensorMap],
    dx_map: cutlass.GridConstant[cuda.TensorMap],
    release_arg: cutlass.Int32,
    config: cutlass.Constexpr[ConvTileConfig],
    ab_dtype: cutlass.Constexpr[Type[Numeric]],
    c_dtype: cutlass.Constexpr[Type[Numeric]],
    b_layout: cutlass.Constexpr[OperandLayout],
    epi_datapath: cutlass.Constexpr[_EpiDatapath],
    epilogue_op: cutlass.Constexpr[Callable[..., Any]],
    ab_stages: cutlass.Constexpr[int],
    padding: tuple[cutlass.Int32, cutlass.Int32, cutlass.Int32],
    dilation: tuple[cutlass.Int32, cutlass.Int32, cutlass.Int32],
    aux_flat: cute.Tensor | None = None,
    aux_dtype: cutlass.Constexpr[Type[Numeric] | None] = None,
) -> None:
    warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
    thread_idx, _, _ = cute.arch.thread_idx()
    # Release-zero argument for the TMEM slot release in the epilogue (Rule 11).
    # The host always passes the literal 0 and this kernel never tests it: its
    # single use is inside consume_then_arrive*, where it masks a fold of every
    # register the warp loaded from the accumulator.
    release_zero_mask = release_zero(release_arg)

    # ---- Cluster shape -----------------------------------------------------
    cta_group = prims.CTAGroup.CTA_2 if cutlass.const_expr(config.use_2cta_instrs) else prims.CTAGroup.CTA_1
    cta_rank_in_group = cute.arch.block_idx()[0] % config.cta_group
    is_leader_cta = cta_rank_in_group == 0
    commit_multicast_mask = 0b11 if cutlass.const_expr(config.use_2cta_instrs) else None

    # ---- Per-tile geometry -------------------------------------------------
    cta_tile_m = config.cta_tile_m
    cta_tile_n = config.cta_tile_n
    k_tile = b_layout.reduction
    a_stage_bytes = cta_tile_m * config.cta_tile_k_bytes
    num_epi_subtiles = cta_tile_n // (epi_datapath.warp_n_count * epi_datapath.subtile_n)
    c_stage_elements = epi_datapath.c_tile_rows * epi_datapath.subtile_n

    # ---- Shared memory inventory (one flat allocation; the launch passes
    # smem_merge_branch_allocs so the warp-role branches share one buffer) ----
    #   tmem_dealloc_mbar[1]  init 32: the peer CTA's warp 0 arrives here with its 32
    #                         lanes, so neither half frees TMEM before the pair ends.
    #   ab_full_mbar[s]       init 1: the producer's arrive_expect_tx for stage s;
    #                         only the MMA leader waits on it.
    #   ab_empty_mbar[s]      init 1: tcgen05.commit once the MMAs that read stage s
    #                         have completed; each CTA's own producer waits on it.
    #   acc_full_mbar[a]      init 1: accumulator slot a holds a complete reduction;
    #                         committed with multicast so both CTAs' epilogues see it.
    #   acc_empty_mbar[a]     init 128*num_epi_subtiles*cta_group: one arrive per epilogue
    #                         lane per fragment, from BOTH CTAs, all on the leader's copy.
    #   tmem_ptr_slot[1]      the Int32 TMEM token written by tcgen05.alloc.
    tmem_dealloc_mbar = cutlass.Array(cutlass.Int64, 1, space=cutlass.AddressSpace.smem)
    ab_full_mbar = cutlass.Array(cutlass.Int64, ab_stages, space=cutlass.AddressSpace.smem)
    ab_empty_mbar = cutlass.Array(cutlass.Int64, ab_stages, space=cutlass.AddressSpace.smem)
    acc_full_mbar = cutlass.Array(cutlass.Int64, _NUM_ACC_STAGES, space=cutlass.AddressSpace.smem)
    acc_empty_mbar = cutlass.Array(cutlass.Int64, _NUM_ACC_STAGES, space=cutlass.AddressSpace.smem)
    tmem_ptr_slot = cutlass.Array(cutlass.Int32, 1, space=cutlass.AddressSpace.smem)
    smem_a = cutlass.Array(cutlass.Int8, ab_stages * a_stage_bytes, space=cutlass.AddressSpace.smem, alignment=_SMEM_ALIGNMENT)
    smem_b = cutlass.Array(cutlass.Int8, ab_stages * b_layout.stage_bytes, space=cutlass.AddressSpace.smem, alignment=_SMEM_ALIGNMENT)
    smem_c = cutlass.Array(c_dtype, _NUM_C_STAGES * c_stage_elements, space=cutlass.AddressSpace.smem, alignment=_SMEM_ALIGNMENT)
    if warp_idx == _ALLOCATOR_WARP_ID:
        if prims.elect_sync():
            prims.mbarrier_init(tmem_dealloc_mbar, _WARP_SIZE)
            for stage_idx in cutlass.range_constexpr(ab_stages):
                prims.mbarrier_init(ab_full_mbar.subview(stage_idx), 1)
                prims.mbarrier_init(ab_empty_mbar.subview(stage_idx), 1)
            for acc_idx in cutlass.range_constexpr(_NUM_ACC_STAGES):
                prims.mbarrier_init(acc_full_mbar.subview(acc_idx), 1)
                prims.mbarrier_init(acc_empty_mbar.subview(acc_idx), _EPI_THREADS * num_epi_subtiles * config.cta_group)
    prims.fence_mbarrier_init()
    prims.barrier_cluster_arrive_relaxed()
    tile_sched = scheduler.StaticPersistentTileScheduler.create(tile_sched_params, cute.arch.block_idx(), cute.arch.grid_dim())
    work_tile = tile_sched.initial_work_tile_info()
    prims.barrier_cluster_wait()

    # ======================== TMA producer warp =============================
    if warp_idx == _TMA_WARP_ID:
        setmaxregister_decrease(_NON_EPI_REG_COUNT)
        ab_stage_idx = 0
        ab_empty_phase = 1
        d_divisor, h_divisor, w_divisor = dhw_divisors
        t_filt, r_filt, s_filt = trs
        while work_tile.is_valid_tile:
            m_tile_idx, c_tile_idx, _ = work_tile.tile_idx
            m_off_cta = m_tile_idx * cta_tile_m
            ndh_idx, w_idx = divmod(m_off_cta, w_divisor)
            nd_idx, h_idx = divmod(ndh_idx, h_divisor)
            n_idx, d_idx = divmod(nd_idx, d_divisor)
            w_anchor = w_idx + padding[2] - (s_filt - 1) * dilation[2]
            h_anchor = h_idx + padding[1] - (r_filt - 1) * dilation[1]
            d_anchor = d_idx + padding[0] - (t_filt - 1) * dilation[0]
            c_base = c_tile_idx * cta_tile_n + cta_rank_in_group * (cta_tile_n // config.cta_group)
            s_tilde = 0
            r_tilde = 0
            t_tilde = 0
            k_chunk_idx = 0
            for _ in cutlass.range(reduction_tiles, unroll=1):
                mbar_full = ab_full_mbar.subview(ab_stage_idx)
                while not prims.mbarrier_try_wait_parity(ab_empty_mbar.subview(ab_stage_idx), ab_empty_phase, time_limit=_MBAR_WAIT_TIMEOUT):
                    pass
                k_off = k_chunk_idx * k_tile
                if prims.elect_sync():
                    if is_leader_cta:
                        prims.mbarrier_arrive_expect_tx(mbar_full, (a_stage_bytes + b_layout.stage_bytes) * config.cta_group)
                    # A (dY): K-major im2col box of cta_tile_m pixels x k_tile channels.
                    prims.cp_async_bulk_tensor_shared_cluster_global(
                        smem_a.subview(ab_stage_idx * a_stage_bytes),
                        dy_map.get_ptr(),
                        (k_off, w_anchor, h_anchor, d_anchor, n_idx),
                        mbar_full,
                        [s_tilde * dilation[2], r_tilde * dilation[1], t_tilde * dilation[0]],
                        mode=prims.TMALoadMode.IM2COL,
                        group=cta_group,
                    )
                    # B (W): MN-major tiled box at reversed filter position (t, r, s) = (T - 1 - t_tilde, ...).
                    for tma_box_idx in cutlass.range_constexpr(b_layout.tma_boxes):
                        prims.cp_async_bulk_tensor_shared_cluster_global(
                            smem_b.subview(ab_stage_idx * b_layout.stage_bytes + tma_box_idx * b_layout.tma_box_size),
                            w_map.get_ptr(),
                            (
                                c_base + tma_box_idx * b_layout.tma_box_channels,
                                s_filt - 1 - s_tilde,
                                r_filt - 1 - r_tilde,
                                t_filt - 1 - t_tilde,
                                k_off,
                            ),
                            mbar_full,
                            [],
                            group=cta_group,
                        )
                ab_stage_idx += 1
                if ab_stage_idx == ab_stages:
                    ab_stage_idx = 0
                    ab_empty_phase ^= 1
                k_chunk_idx += 1
                if k_chunk_idx == k_tiles:
                    k_chunk_idx = 0
                    s_tilde += 1
                    if s_tilde == s_filt:
                        s_tilde = 0
                        r_tilde += 1
                        if r_tilde == r_filt:
                            r_tilde = 0
                            t_tilde += 1
            tile_sched.advance_to_next_work()
            work_tile = tile_sched.get_current_work()

    # =========================== MMA warp ==================================
    elif warp_idx == _MMA_WARP_ID:
        setmaxregister_decrease(_NON_EPI_REG_COUNT)
        prims.barrier_cta_sync(_TMEM_ALLOC_BAR_ID, thread_count=_TMEM_ALLOC_SYNC_THREADS)
        tmem_base_ptr = prims.make_tmem_ptr(tmem_ptr_slot.load(), cutlass.Float32)
        desc_a = prims.Tcgen05SmemDesc.build(
            smem_a,
            leading_byte_offset=_SMEM_DESC_UNIT_BYTES,
            stride_byte_offset=8 * config.cta_tile_k_bytes,
            layout=prims.Tcgen05SmemSwizzle.SWIZZLE_64B if config.cta_tile_k_bytes == 64 else prims.Tcgen05SmemSwizzle.SWIZZLE_128B,
        )
        desc_b = prims.Tcgen05SmemDesc.build(
            smem_b,
            leading_byte_offset=b_layout.tma_box_size,
            stride_byte_offset=b_layout.stride_bytes,
            layout=b_layout.descriptor_layout,
        )
        mma_instr_desc = prims.Tcgen05InstrDesc.build(
            a_dtype=ab_dtype,
            b_dtype=ab_dtype,
            c_dtype=cutlass.Float32,
            a_major=0,  # K-major
            b_major=1,  # MN-major
            m_dim=cta_tile_m * config.cta_group,
            n_dim=cta_tile_n,
        )
        if is_leader_cta:
            ab_stage_idx, ab_full_phase, acc_stage_idx, acc_empty_phase = 0, 0, 0, 1
            while work_tile.is_valid_tile:
                while not prims.mbarrier_try_wait_parity(
                    acc_empty_mbar.subview(acc_stage_idx),
                    acc_empty_phase,
                    time_limit=_MBAR_WAIT_TIMEOUT,
                ):
                    pass
                acc_tmem_ptr = cutlass.Array(
                    tmem_base_ptr.data_ptr() + acc_stage_idx * cta_tile_n,
                    dtype=cutlass.Int32,
                    addrspace=cutlass.AddressSpace.tmem,
                )
                for reduction_step in cutlass.range(reduction_tiles, unroll=1):
                    while not prims.mbarrier_try_wait_parity(ab_full_mbar.subview(ab_stage_idx), ab_full_phase, time_limit=_MBAR_WAIT_TIMEOUT):
                        pass
                    if prims.elect_sync():
                        for mma_k_idx in cutlass.range_constexpr(config.cta_tile_k_bytes // _MMA_INST_K_BYTES):
                            prims.tcgen05_mma(
                                _mma_kind_for_dtype(ab_dtype),
                                cta_group,
                                acc_tmem_ptr,
                                desc_a + ab_stage_idx * (a_stage_bytes // _SMEM_DESC_UNIT_BYTES) + mma_k_idx * (_MMA_INST_K_BYTES // _SMEM_DESC_UNIT_BYTES),
                                desc_b
                                + ab_stage_idx * (b_layout.stage_bytes // _SMEM_DESC_UNIT_BYTES)
                                + mma_k_idx * (b_layout.instruction_bytes // _SMEM_DESC_UNIT_BYTES),
                                mma_instr_desc,
                                (reduction_step > 0) | (mma_k_idx > 0),
                            )
                        prims.tcgen05_commit(ab_empty_mbar.subview(ab_stage_idx), group=cta_group, multicast_mask=commit_multicast_mask)
                    ab_stage_idx += 1
                    if ab_stage_idx == ab_stages:
                        ab_stage_idx = 0
                        ab_full_phase ^= 1
                if prims.elect_sync():
                    prims.tcgen05_commit(
                        acc_full_mbar.subview(acc_stage_idx),
                        group=cta_group,
                        multicast_mask=commit_multicast_mask,
                    )
                acc_stage_idx += 1
                if acc_stage_idx == _NUM_ACC_STAGES:
                    acc_stage_idx = 0
                    acc_empty_phase ^= 1
                tile_sched.advance_to_next_work()
                work_tile = tile_sched.get_current_work()

    # ========================= Epilogue warps ==============================
    elif warp_idx < _NUM_EPI_WARPS:
        setmaxregister_increase(_EPI_REG_COUNT)
        warp_m_idx = warp_idx % epi_datapath.warp_m_count
        warp_n_idx = warp_idx // epi_datapath.warp_m_count
        warp_rows = cta_tile_m // epi_datapath.warp_m_count
        vec_size = _TENSOR_ALIGN_BITS // c_dtype.width
        if cutlass.const_expr(epi_datapath.use_stmatrix or epi_datapath.use_fp8_simt):
            smem_thread_offset = (
                (thread_idx % _STMATRIX_ROW_LANES) * epi_datapath.subtile_n
                + ((thread_idx // _STMATRIX_ROW_LANES) % _STMATRIX_CHANNEL_HALVES) * (epi_datapath.subtile_n // _STMATRIX_CHANNEL_HALVES)
                + (thread_idx // _WARP_SIZE) * _STMATRIX_ROW_LANES * epi_datapath.subtile_n
            )
        if warp_idx == _ALLOCATOR_WARP_ID:
            prims.tcgen05_alloc(tmem_ptr_slot, _TMEM_COLS, group=cta_group)
        prims.barrier_cta_sync(_TMEM_ALLOC_BAR_ID, thread_count=_TMEM_ALLOC_SYNC_THREADS)
        tmem_raw_addr = tmem_ptr_slot.load()
        if cutlass.const_expr(aux_dtype is not None):
            m_total, c_channels = aux_flat.shape
            aux_ptr = aux_flat.iterator.raw_ptr()
        acc_stage_idx, acc_full_phase, c_stage_idx = 0, 0, 0
        while work_tile.is_valid_tile:
            m_tile_idx, c_tile_idx, _ = work_tile.tile_idx
            while not prims.mbarrier_try_wait_parity(
                acc_full_mbar.subview(acc_stage_idx),
                acc_full_phase,
                time_limit=_MBAR_WAIT_TIMEOUT,
            ):
                pass
            for subtile_idx in cutlass.range(num_epi_subtiles, unroll=1):
                subtile_tmem_ptr = prims.make_tmem_ptr_from_warp_row_col(
                    tmem_raw_addr,
                    warp_m_idx,
                    (tmem_raw_addr & 0xFFFF) + acc_stage_idx * cta_tile_n + subtile_idx * epi_datapath.subtile_n,
                    cutlass.Float32,
                )
                acc_regs = prims.tcgen05_ld(
                    epi_datapath.ldtm_shape,
                    subtile_tmem_ptr,
                    num=epi_datapath.ldtm_repx,
                    offset=epi_datapath.ldtm_offset if cutlass.const_expr(epi_datapath.use_fp8_simt) else None,
                )
                # Release the accumulator slot immediately after every register
                # loaded from it has been read (Rule 11), before SMEM staging and
                # TMA stores so the MMA warp can reuse the slot early.
                if cutlass.const_expr(config.use_2cta_instrs):
                    consume_then_arrive_on_peer(acc_empty_mbar.subview(acc_stage_idx), cutlass.Int32(0), acc_regs, release_zero_mask)
                else:
                    consume_then_arrive(acc_empty_mbar.subview(acc_stage_idx), acc_regs, release_zero_mask)
                if cutlass.const_expr(aux_dtype is not None):
                    if cutlass.const_expr(epi_datapath.use_stmatrix):
                        pair_elems = vec_size // _STMATRIX_WORDS
                        half_cols = 4 * pair_elems
                        lane_idx = thread_idx % _WARP_SIZE
                        row0 = m_tile_idx * cta_tile_m + warp_idx * _STMATRIX_ROW_LANES + (lane_idx // 4)
                        col_base = c_tile_idx * cta_tile_n + subtile_idx * epi_datapath.subtile_n + (lane_idx % 4) * pair_elems
                        aux_buf = cutlass.Array(cutlass.Float32, vec_size, alignment=_TENSOR_ALIGN_BYTES)
                        for word_idx in cutlass.range_constexpr(_STMATRIX_WORDS):
                            aux_r = row0 + (word_idx % 2) * 8
                            aux_c0 = col_base + (word_idx // 2) * half_cols
                            for pair_idx in cutlass.range_constexpr(pair_elems):
                                elem_idx = word_idx * pair_elems + pair_idx
                                aux_c = aux_c0 + pair_idx
                                aux_buf[elem_idx] = cutlass.Float32(0.0)
                                if (aux_r < m_total) & (aux_c < c_channels):
                                    aux_buf[elem_idx] = (
                                        (aux_ptr + cutlass.Int64(aux_r) * cutlass.Int64(c_channels) + cutlass.Int64(aux_c)).load().to(cutlass.Float32)
                                    )
                        epi_regs = epilogue_op(acc_regs, aux_buf[0:vec_size])
                    else:
                        epilogue_lane_columns = _LDTM_CONTIGUOUS_CHANNELS if cutlass.const_expr(epi_datapath.use_fp8_simt) else epi_datapath.subtile_n
                        if cutlass.const_expr(epi_datapath.use_fp8_simt):
                            aux_row = m_tile_idx * cta_tile_m + (thread_idx // _WARP_SIZE) * _STMATRIX_ROW_LANES + (thread_idx % _STMATRIX_ROW_LANES)
                            aux_col_base = (
                                c_tile_idx * cta_tile_n
                                + subtile_idx * epi_datapath.subtile_n
                                + ((thread_idx // _STMATRIX_ROW_LANES) % _STMATRIX_CHANNEL_HALVES) * (epi_datapath.subtile_n // _STMATRIX_CHANNEL_HALVES)
                            )
                        else:
                            aux_row = m_tile_idx * cta_tile_m + warp_m_idx * warp_rows + (thread_idx % _WARP_SIZE)
                            aux_col_base = (
                                c_tile_idx * cta_tile_n + warp_n_idx * (cta_tile_n // epi_datapath.warp_n_count) + subtile_idx * epi_datapath.subtile_n
                            )
                        aux_vec_size = _TENSOR_ALIGN_BITS // aux_dtype.width
                        aux_buf = cutlass.Array(cutlass.Float32, epilogue_lane_columns, alignment=_TENSOR_ALIGN_BYTES)
                        zero_chunk = cutlass.full_like(aux_buf[0:aux_vec_size], cutlass.Float32(0.0))
                        for chunk_idx in cutlass.range_constexpr(epilogue_lane_columns // aux_vec_size):
                            chunk_col = aux_col_base + chunk_idx * aux_vec_size
                            aux_buf[chunk_idx * aux_vec_size : aux_vec_size] = zero_chunk
                            if (aux_row < m_total) & (chunk_col < c_channels):
                                aux_buf[chunk_idx * aux_vec_size : aux_vec_size] = (
                                    (aux_ptr + cutlass.Int64(aux_row) * cutlass.Int64(c_channels) + cutlass.Int64(chunk_col))
                                    .load(count=aux_vec_size, alignment=_TENSOR_ALIGN_BYTES)
                                    .to(cutlass.Float32)
                                )
                        epi_regs = epilogue_op(acc_regs, aux_buf[0:epilogue_lane_columns])
                else:
                    epi_regs = epilogue_op(acc_regs)
                prims.cp_async_bulk_wait_group(_NUM_C_STAGES - 1, read=True)
                cute.arch.sync_warp()
                smem_c_stage = smem_c.subview(c_stage_idx * c_stage_elements)
                if cutlass.const_expr(epi_datapath.use_stmatrix):
                    packed = cutlass.Array(c_dtype, vec_size, alignment=_STMATRIX_ALIGN_BYTES)
                    packed[0:vec_size] = epi_regs[0:vec_size].to(c_dtype)
                    addr = cutlass.Int64(llvm.ptrtoint(cutlass.Int64.mlir_type, smem_c_stage.subview(smem_thread_offset).data_ptr()))
                    addr = addr ^ ((addr & cutlass.Int64(_SWIZZLE_32B_MASK)) >> cutlass.Int64(_SWIZZLE_32B_SHIFT))
                    ptr = llvm.inttoptr(llvm.PointerType.get(cutlass.AddressSpace.smem), addr.ir_value())
                    words = cutlass.Array(packed.ir_value(), dtype=cutlass.Int32, shape=(_STMATRIX_WORDS,), addrspace=packed.space)[0:_STMATRIX_WORDS]
                    prims.stmatrix(ptr, [words[0], words[1], words[2], words[3]], prims.MMALayout.ROW, shape="m8n8")
                else:
                    base_offset = smem_thread_offset if cutlass.const_expr(epi_datapath.use_fp8_simt) else thread_idx * epi_datapath.subtile_n
                    epilogue_lane_columns = _LDTM_CONTIGUOUS_CHANNELS if cutlass.const_expr(epi_datapath.use_fp8_simt) else epi_datapath.subtile_n
                    for vec_idx in cutlass.range_constexpr(epilogue_lane_columns // vec_size):
                        smem_c_stage.subview(base_offset + vec_idx * vec_size).data_ptr().store_swizzled(
                            epi_regs[vec_idx * vec_size : vec_idx * vec_size + vec_size].to(c_dtype),
                            alignment=_STORE_SWIZZLED_ALIGN_BYTES,
                            swizzle=_c_smem_swizzle(c_dtype, epi_datapath.subtile_n),
                        )
                cute.arch.sync_warp()
                cute.arch.fence_view_async_shared()
                if prims.elect_sync():
                    prims.cp_async_bulk_tensor_global_shared_cta(
                        dx_map.get_ptr(),
                        smem_c_stage.subview(warp_idx * warp_rows * epi_datapath.subtile_n),
                        (
                            c_tile_idx * cta_tile_n + warp_n_idx * (cta_tile_n // epi_datapath.warp_n_count) + subtile_idx * epi_datapath.subtile_n,
                            m_tile_idx * cta_tile_m + warp_m_idx * warp_rows,
                        ),
                    )
                prims.cp_async_bulk_commit_group()
                c_stage_idx ^= 1
            acc_stage_idx += 1
            if acc_stage_idx == _NUM_ACC_STAGES:
                acc_stage_idx = 0
                acc_full_phase ^= 1
            tile_sched.advance_to_next_work()
            work_tile = tile_sched.get_current_work()
        prims.cp_async_bulk_wait_group(0, read=True)
        prims.barrier_cta_sync(_EPI_SYNC_BAR_ID, thread_count=_EPI_THREADS)
        if warp_idx == _ALLOCATOR_WARP_ID:
            prims.tcgen05_relinquish_alloc_permit(group=cta_group)
            if cutlass.const_expr(config.use_2cta_instrs):
                prims.mbarrier_arrive(prims.mapa(tmem_dealloc_mbar, cta_rank_in_group ^ 1), count=1, scope=prims.MemScope.CLUSTER)
                while not prims.mbarrier_try_wait_parity(tmem_dealloc_mbar, 0, time_limit=_MBAR_WAIT_TIMEOUT):
                    pass
            prims.tcgen05_dealloc(prims.make_tmem_ptr(tmem_raw_addr, cutlass.Float32), _TMEM_COLS, group=cta_group)


_kernel.set_name_prefix("cudnn", remove_cutlass_symbol=True)


class _DgradKernel:
    """Host side: descriptor construction, work-item space and the launch."""

    def __init__(
        self,
        config: ConvTileConfig,
        ab_dtype: Type[Numeric],
        c_dtype: Type[Numeric],
        epilogue: str,
        attrs: tuple[tuple[str, float], ...],
        smem_capacity_bytes: int,
        stages: int | None = None,
        aux_dtype: Type[Numeric] | None = None,
    ) -> None:
        self.config = config
        self.ab_dtype = ab_dtype
        self.c_dtype = c_dtype
        self.aux_dtype = aux_dtype
        self.epilogue = get_backward_epilogue_op(epilogue, attrs) if aux_dtype is not None else get_epilogue_op(epilogue, attrs)
        k_tile = config.cta_tile_k(ab_dtype.width)
        self.a_stage_bytes = config.cta_tile_m * config.cta_tile_k_bytes
        self.b_layout = OperandLayout(
            config.cta_tile_n // config.cta_group,
            k_tile,
            ab_dtype.width,
        )
        self.epi_datapath = _select_dgrad_epi_datapath(config, c_dtype)
        self.ab_stages = _select_ab_stages(
            self.a_stage_bytes,
            self.b_layout,
            self.epi_datapath,
            c_dtype,
            smem_capacity_bytes,
            stages,
            op_name="frost_conv_dgrad",
        )

    @cute.jit
    def __call__(
        self,
        dy: cute.Tensor,
        w: cute.Tensor,
        dx: cute.Tensor,
        max_active_clusters: cutlass.Constexpr[int],
        stream: cuda_driver.CUstream,
        padding: tuple[cutlass.Int32, cutlass.Int32, cutlass.Int32],
        post_padding: tuple[cutlass.Int32, cutlass.Int32, cutlass.Int32],
        stride: tuple[cutlass.Int32, cutlass.Int32, cutlass.Int32],
        dilation: tuple[cutlass.Int32, cutlass.Int32, cutlass.Int32],
        aux: cute.Tensor | None = None,
    ) -> None:
        n, z, p, q, k = dy.shape
        _, t, r, s, c = w.shape
        _, d, h, w_out, _ = dx.shape
        m_total = n * d * h * w_out
        b_layout, config, epi_datapath = self.b_layout, self.config, self.epi_datapath
        k_tile = b_layout.reduction
        k_tiles = cute.ceil_div(k, k_tile)
        # A (dY): 5D im2col tensor map. global_dims/global_strides are innermost
        # dimension first (k, q, p, z, n) and strides are in 16-byte units; the
        # corners bound the reversed-filter window over dY for unit-stride dX.
        dy_map = cuda.create_tensor_map_im2col(
            global_address=dy.iterator.toint(),
            dtype=self.ab_dtype,
            global_dims=(k, q, p, z, n),
            global_strides=tuple(dy.stride[i] * self.ab_dtype.width // _TENSOR_ALIGN_BITS for i in (3, 2, 1, 0)),
            lower_corner=[
                padding[2] - (s - 1) * dilation[2],
                padding[1] - (r - 1) * dilation[1],
                padding[0] - (t - 1) * dilation[0],
            ],
            upper_corner=[
                -post_padding[2],
                -post_padding[1],
                -post_padding[0],
            ],
            channels_per_pixel=k_tile,
            pixels_per_column=config.cta_tile_m,
            traversal_strides=(1, 1, 1, 1, 1),
            swizzle=cuda.TensorMapSwizzle.s64b if config.cta_tile_k_bytes == 64 else cuda.TensorMapSwizzle.s128b,
        )
        # B (W): 5D tiled tensor map on (K, T, R, S, C) with unit T/R/S boxes so
        # partial K and C tiles are hardware-clamped at each filter position.
        w_map = cuda.create_tensor_map_tiled_from_view(
            w,
            box_dims=(k_tile, 1, 1, 1, b_layout.tma_box_channels),
            stride_order=(4, 3, 2, 1, 0),
            swizzle=b_layout.swizzle,
        )
        # C (dX): flatten (N, D, H, W, C) to (M_total, C) for 2D tiled TMA stores.
        dx_flat = cute.make_tensor(dx.iterator, cute.make_layout((m_total, c), stride=(c, 1)))
        dx_map = cuda.create_tensor_map_tiled_from_view(
            dx_flat,
            box_dims=(config.cta_tile_m // epi_datapath.warp_m_count, epi_datapath.subtile_n),
            stride_order=(1, 0),
            swizzle=_to_tensor_map_swizzle(_c_smem_swizzle(self.c_dtype, epi_datapath.subtile_n)),
        )
        aux_flat = None
        if cutlass.const_expr(self.aux_dtype is not None):
            aux_flat = cute.make_tensor(aux.iterator, cute.make_layout((m_total, c), stride=(c, 1)))
        tile_sched_params = scheduler.PersistentTileSchedulerParams(
            (
                cute.ceil_div(m_total, config.cta_tile_m * config.cta_group) * config.cta_group,
                cute.ceil_div(c, config.cta_tile_n),
                1,
            ),
            (config.cta_group, 1, 1),
        )
        grid = scheduler.StaticPersistentTileScheduler.get_grid_shape(tile_sched_params, max_active_clusters)
        _kernel(
            tile_sched_params,
            cutlass.Int32(t * r * s * k_tiles),
            cutlass.Int32(k_tiles),
            tuple(cute.fast_divmod_create_divisor_v2(cutlass.Int32(v)) for v in (d, h, w_out)),
            (cutlass.Int32(t), cutlass.Int32(r), cutlass.Int32(s)),
            dy_map,
            w_map,
            dx_map,
            cutlass.Int32(0),  # release-zero argument
            config,
            self.ab_dtype,
            self.c_dtype,
            b_layout,
            epi_datapath,
            self.epilogue,
            self.ab_stages,
            padding,
            dilation,
            aux_flat,
            self.aux_dtype,
        ).launch(
            grid=grid,
            block=(_NUM_WARPS * _WARP_SIZE, 1, 1),
            cluster=(config.cta_group, 1, 1),
            stream=stream,
            smem_merge_branch_allocs=True,
            min_blocks_per_mp=1,
        )


def compile(
    ab_dtype: Type[Numeric] = cutlass.BFloat16,
    c_dtype: Type[Numeric] = cutlass.BFloat16,
    config: ConvTileConfig = DEFAULT_CONFIG,
    epilogue: str = "identity",
    epilogue_attrs: tuple[tuple[str, float], ...] = (),
    stages: int | None = None,
    *,
    aux_dtype: Type[Numeric] | None = None,
) -> Any:
    check_config(config, c_dtype)
    device, target = build_target()
    smem_capacity_bytes = shared_memory_per_block_optin(device)
    k_tile = config.cta_tile_k(ab_dtype.width)
    a_stage_bytes = config.cta_tile_m * config.cta_tile_k_bytes
    b_layout = OperandLayout(
        config.cta_tile_n // config.cta_group,
        k_tile,
        ab_dtype.width,
    )
    epi_datapath = _select_dgrad_epi_datapath(config, c_dtype)
    ab_stages = _select_ab_stages(a_stage_bytes, b_layout, epi_datapath, c_dtype, smem_capacity_bytes, stages, op_name="frost_conv_dgrad")
    return _compile_cached(device, target, ab_dtype, c_dtype, config, epilogue, epilogue_attrs, smem_capacity_bytes, ab_stages, aux_dtype)


@lru_cache(maxsize=None)
def _compile_cached(
    device: int,
    target: str,
    ab_dtype: Type[Numeric],
    c_dtype: Type[Numeric],
    config: ConvTileConfig,
    epilogue: str,
    epilogue_attrs: tuple[tuple[str, float], ...],
    smem_capacity_bytes: int,
    ab_stages: int = _MAX_AB_STAGES,
    aux_dtype: Type[Numeric] | None = None,
) -> Any:
    # Shapes and geometry never enter the artifact identity.
    # Every extent below is symbolic, so one artifact serves any conv of this
    # dtype/tile/epilogue and the runtime geometry arrives as kernel arguments.
    # Only the divisibility the engine guarantees is baked in.
    with device_context(device):
        n = cute.sym_int()
        c_div = max(_TENSOR_ALIGN_BITS // ab_dtype.width, _TENSOR_ALIGN_BITS // c_dtype.width)
        if aux_dtype is not None:
            c_div = max(c_div, _TENSOR_ALIGN_BITS // aux_dtype.width)
        c = cute.sym_int(divisibility=c_div)
        k = cute.sym_int(divisibility=_TENSOR_ALIGN_BITS // ab_dtype.width)
        shapes = [
            (n, cute.sym_int(), cute.sym_int(), cute.sym_int(), k),  # dy
            (k, cute.sym_int(), cute.sym_int(), cute.sym_int(), c),  # w
            (n, cute.sym_int(), cute.sym_int(), cute.sym_int(), c),  # dx
        ]
        args = [
            make_fake_compact_tensor(dtype, shape, stride_order=(4, 3, 2, 1, 0), assumed_align=_TENSOR_ALIGN_BYTES)
            for dtype, shape in zip((ab_dtype, ab_dtype, c_dtype), shapes)
        ]
        neutral_coord = (cutlass.Int32(1),) * 3
        geometry = [neutral_coord, neutral_coord, neutral_coord, neutral_coord]
        extra_args = (
            (make_fake_compact_tensor(aux_dtype, shapes[2], stride_order=(4, 3, 2, 1, 0), assumed_align=_TENSOR_ALIGN_BYTES),) if aux_dtype is not None else ()
        )
        return cute.compile(
            _DgradKernel(config, ab_dtype, c_dtype, epilogue, epilogue_attrs, smem_capacity_bytes, ab_stages, aux_dtype),
            *args,
            utils.HardwareInfo().get_max_active_clusters(config.cta_group),
            make_fake_stream(),
            *geometry,
            *extra_args,
            options=f"--enable-tvm-ffi --gpu-arch {target}",
        )
