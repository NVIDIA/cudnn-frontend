# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Separate-kernel split-K shape-generic wgrad: output (K,C), reduction L=N*Z*P*Q.

    dW[k, c, t, r, s] = sum over (n, z, p, q) of
        dY[n, k, z, p, q] * X[n, c,
                              z*stride[0] - padding[0] + t*dilation[0],
                              p*stride[1] - padding[1] + r*dilation[1],
                              q*stride[2] - padding[2] + s*dilation[2]]

When the output-pixel reduction L = N*Z*P*Q is large (either exceeding the
single-chain numerical bound or under-occupying the GPU on small K*C*T*R*S
filter grids), this template splits the ``reduction_tiles = ceil_div(L,
a_layout.reduction)`` reduction stages across ``split_k_slices`` slices in a
two-kernel pipeline launched on the same stream:

1. ``_kernel`` (persistent tcgen05 implicit-GEMM mainloop):
   Work items are ``(k_tile_idx, c_tile_idx, split_idx * (T*R*S) + filter_idx)``
   dealt by the static persistent scheduler. Slice ``split_idx`` reduces stages
   ``[reduction_begin, reduction_end)`` using balanced quotient/remainder
   partitioning, so every slice receives ``floor(reduction_tiles /
   split_k_slices)`` or ``ceil(reduction_tiles / split_k_slices)`` whole stages.
   The epilogue warps drain the FP32 TMEM accumulator without applying the graph
   epilogue and TMA-store the raw FP32 partial into caller-owned workspace
   ``partials`` of 4D shape ``(split_k_slices, K, T*R*S, C)``. Keeping ``K`` and
   ``C`` as distinct TMA dimensions ensures hardware out-of-bounds clipping on
   partial channel tiles never bleeds across neighbouring ``split_idx`` or
   ``filter_idx`` planes.

2. ``_splitk_reduce_kernel`` (shared with ``frost_gemm``):
   Views ``partials`` as ``(batch=1, split_k_slices, M=K*T*R*S, N=C)`` and
   ``dW`` (physical ``(K, T, R, S, C)``) as ``(M=K*T*R*S, N=C)``, so every
   ``(row, col)`` pair addresses the exact same linear offset ``row * C + col``
   in each split plane and in ``dW``. Each output element is accumulated across
   ``split_idx = 0 .. split_k_slices - 1`` in a fixed order without atomics
   (preserving bitwise replay), transformed once by ``epilogue_op`` in FP32,
   cast to ``c_dtype``, and stored as a 4-element vector.

 Warp roles in ``_kernel`` (block = 6 warps, 192 threads):

    warps 0-3   epilogue: TMEM -> registers -> SMEM -> TMA store of FP32 partials
    warp 4      MMA: issues the slice's tcgen05.mma chain and accumulator commits
    warp 5      producer: TMA loads of the slice's dY and X TMA boxes (im2col for X)
"""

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
from cudnn._cutlass_helpers import static_persistent_tile_scheduler as scheduler
from cudnn.frost.device import build_target, device_context, shared_memory_per_block_optin
from cudnn.frost.tile_dsl.consume import consume_then_arrive, consume_then_arrive_on_peer, release_zero
from cudnn.gemm.frost.kernel_templates.split_k_reduction_epilogue_fusion import (
    SPLITK_REDUCE_THREADS,
    SPLITK_REDUCE_TILE_M,
    _splitk_reduce_kernel,
    splitk_reduce_tile_n,
)

from ..tile_config import ConvTileConfig
from .epilogue import get_epilogue_op
from .sm100_common import (
    DEFAULT_CONFIG,
    MNMajorOperandLayout,
    _ALLOCATOR_WARP_ID,
    _BITS_PER_BYTE,
    _EPI_REG_COUNT,
    _EPI_SYNC_BAR_ID,
    _EPI_THREADS,
    _EpiDatapath,
    _MAX_AB_STAGES,
    _MAX_SWIZZLE_BYTES,
    _MBAR_WAIT_TIMEOUT,
    _MMA_INST_K_BYTES,
    _MMA_WARP_ID,
    _NON_EPI_REG_COUNT,
    _NUM_ACC_STAGES,
    _NUM_C_STAGES,
    _NUM_EPI_WARPS,
    _NUM_WARPS,
    _SMEM_ALIGNMENT,
    _SMEM_DESC_UNIT_BYTES,
    _STMATRIX_ALIGN_BYTES,
    _STMATRIX_CHANNEL_HALVES,
    _STMATRIX_ROW_LANES,
    _STMATRIX_WORDS,
    _STORE_SWIZZLED_ALIGN_BYTES,
    _SWIZZLE_32B_MASK,
    _SWIZZLE_32B_SHIFT,
    _TENSOR_ALIGN_BITS,
    _TENSOR_ALIGN_BYTES,
    _TMEM_ALLOC_BAR_ID,
    _TMEM_ALLOC_SYNC_THREADS,
    _TMEM_COLS,
    _TMA_WARP_ID,
    _WARP_SIZE,
    _c_smem_swizzle,
    _mma_kind_for_dtype,
    _select_ab_stages,
    _select_wide_epi_datapath as _select_wgrad_epi_datapath,
    _to_tensor_map_swizzle,
)
from .sm100_conv_wgrad import check_config
from cudnn.frost.pdl import graph_pdl_default

# The engine enforces 16-byte channel alignment on X and dW, so C is always a
# multiple of 128 // c_dtype.width >= 4 elements; 4 FP32 elements (16 B)
# therefore divide C for every supported output dtype without a tail branch.
_SPLITK_REDUCE_ELEMS = 4


@lru_cache(maxsize=None)
def _make_splitk_epilogue(epilogue_op: Callable[[Any], Any], c_dtype: Type[Numeric]):
    """Build the @cute.jit epilogue callback consumed by ``_splitk_reduce_kernel``.

    ``_splitk_reduce_kernel`` hands ``vec_f32`` to its epilogue callback as a
    ``cutlass.Vector`` of ``vsize`` FP32 values once all ``split_k_slices``
    partials have been summed. Rewrapping the underlying MLIR vector as a
    ``cute.TensorSSA`` lets the shared convolution epilogue callables in
    ``epilogue.py`` run unchanged before the final cast to ``c_dtype``.
    """
    align = _SPLITK_REDUCE_ELEMS * (c_dtype.width // _BITS_PER_BYTE)

    @cute.jit
    def _splitk_epilogue(vec_f32, row, col, batch_idx, M, N, vsize, taps, strides, aux):
        dw = taps[0]
        ssa = cute.TensorSSA(vec_f32.ir_value(), (vsize,), cutlass.Float32)
        out = epilogue_op(ssa).to(c_dtype)
        # row and N are Int64 inside _splitk_reduce_kernel, so row * N + col
        # stays wide even when K * T * R * S * C exceeds Int32.
        (dw.iterator.raw_ptr() + row * N + col).store(
            cutlass.Vector(out.ir_value(), dtype=c_dtype),
            alignment=align,
        )

    return _splitk_epilogue


@cute.kernel
def _kernel(
    tile_sched_params: scheduler.PersistentTileSchedulerParams,
    reduction_tiles: cutlass.Int32,
    zpq_divisors: tuple[cute.FastDivmodDivisorV2, cute.FastDivmodDivisorV2, cute.FastDivmodDivisorV2],
    trs_divisor: cute.FastDivmodDivisorV2,
    rs_divisors: tuple[cute.FastDivmodDivisorV2, cute.FastDivmodDivisorV2],
    dy_map: cutlass.GridConstant[cuda.TensorMap],
    x_map: cutlass.GridConstant[cuda.TensorMap],
    partials_map: cutlass.GridConstant[cuda.TensorMap],
    release_arg: cutlass.Int32,
    config: cutlass.Constexpr[ConvTileConfig],
    ab_dtype: cutlass.Constexpr[Type[Numeric]],
    a_layout: cutlass.Constexpr[MNMajorOperandLayout],
    b_layout: cutlass.Constexpr[MNMajorOperandLayout],
    epi_datapath: cutlass.Constexpr[_EpiDatapath],
    ab_stages: cutlass.Constexpr[int],
    split_k_slices: cutlass.Constexpr[int],
    padding: tuple[cutlass.Int32, cutlass.Int32, cutlass.Int32],
    stride: tuple[cutlass.Int32, cutlass.Int32, cutlass.Int32],
    dilation: tuple[cutlass.Int32, cutlass.Int32, cutlass.Int32],
) -> None:
    # Uniform warp id: the role dispatch below branches on a value that is the
    # same for every lane of the warp, so each warp runs exactly one role.
    warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
    thread_idx, _, _ = cute.arch.thread_idx()
    # Release-zero argument for the TMEM slot release in the epilogue (Rule 11).
    # The host always passes the literal 0 and this kernel never tests it: its
    # single use is inside consume_then_arrive*, where it masks a fold of every
    # register the warp loaded from the accumulator.
    release_zero_mask = release_zero(release_arg)

    # ---- Cluster shape -----------------------------------------------------
    # The launch is one cluster per tile, shaped (cta_group, 1, 1): a 2-CTA
    # tcgen05 group with its leader at even rank. Only the leader issues the MMA
    # chain; both ranks load their own TMA boxes and both drain their own
    # accumulator half.
    cta_group = prims.CTAGroup.CTA_2 if cutlass.const_expr(config.use_2cta_instrs) else prims.CTAGroup.CTA_1
    cta_rank_in_group = cute.arch.block_idx()[0] % config.cta_group
    is_leader_cta = cta_rank_in_group == 0
    commit_multicast_mask = 0b11 if cutlass.const_expr(config.use_2cta_instrs) else None  # commit arrives on both CTAs of the group

    # ---- Per-tile geometry -------------------------------------------------
    cta_tile_m = config.cta_tile_m  # K-out channel rows of one MMA tile
    cta_tile_n = config.cta_tile_n  # C-in channel columns of one MMA tile
    reduction_per_stage = a_layout.reduction  # reduction pixels per stage
    num_epi_subtiles = cta_tile_n // (epi_datapath.warp_n_count * epi_datapath.subtile_n)  # N subtiles one epilogue warp drains per accumulator
    c_stage_elements = epi_datapath.c_tile_rows * epi_datapath.subtile_n  # FP32 elements in one staging fragment

    # ---- Shared memory inventory (one flat allocation; the launch passes
    # smem_merge_branch_allocs so the warp-role branches share one buffer) ----
    #   tmem_dealloc_mbar[1]  init 32: the peer CTA's warp 0 arrives here with its 32
    #                         lanes, so neither half frees TMEM before the pair ends.
    #   ab_full_mbar[s]       init 1: the producer's arrive_expect_tx for stage s;
    #                         only the MMA leader waits on it.
    #   ab_empty_mbar[s]      init 1: tcgen05.commit once the MMAs that read stage s
    #                         have completed; each CTA's own producer waits on it.
    #   acc_full_mbar[a]      init 1: accumulator slot a holds a complete slice
    #                         reduction; committed with multicast so both CTAs'
    #                         epilogues see it.
    #   acc_empty_mbar[a]     init 128*num_epi_subtiles*cta_group: one arrive per epilogue
    #                         lane per fragment, from BOTH CTAs, all on the leader's copy.
    #   tmem_ptr_slot[1]      the Int32 TMEM token written by tcgen05.alloc.
    tmem_dealloc_mbar = cutlass.Array(cutlass.Int64, 1, space=cutlass.AddressSpace.smem)
    ab_full_mbar = cutlass.Array(cutlass.Int64, ab_stages, space=cutlass.AddressSpace.smem)
    ab_empty_mbar = cutlass.Array(cutlass.Int64, ab_stages, space=cutlass.AddressSpace.smem)
    acc_full_mbar = cutlass.Array(cutlass.Int64, _NUM_ACC_STAGES, space=cutlass.AddressSpace.smem)
    acc_empty_mbar = cutlass.Array(cutlass.Int64, _NUM_ACC_STAGES, space=cutlass.AddressSpace.smem)
    tmem_ptr_slot = cutlass.Array(cutlass.Int32, 1, space=cutlass.AddressSpace.smem)
    # Operand rings: ab_stages stages each, 1024-byte aligned so every TMA-box row
    # starts on a swizzle boundary.
    smem_a = cutlass.Array(cutlass.Int8, ab_stages * a_layout.stage_bytes, space=cutlass.AddressSpace.smem, alignment=_SMEM_ALIGNMENT)
    smem_b = cutlass.Array(cutlass.Int8, ab_stages * b_layout.stage_bytes, space=cutlass.AddressSpace.smem, alignment=_SMEM_ALIGNMENT)
    # Epilogue staging: always Float32 for split-K partials, two fragments
    # alternating so a bulk store can read one while the next is written.
    smem_c = cutlass.Array(cutlass.Float32, _NUM_C_STAGES * c_stage_elements, space=cutlass.AddressSpace.smem, alignment=_SMEM_ALIGNMENT)
    if warp_idx == _ALLOCATOR_WARP_ID:
        if prims.elect_sync():
            # mbarrier_init is elect-safe: one lane per CTA initializes.
            prims.mbarrier_init(tmem_dealloc_mbar, _WARP_SIZE)
            for stage_idx in cutlass.range_constexpr(ab_stages):
                prims.mbarrier_init(ab_full_mbar.subview(stage_idx), 1)
                prims.mbarrier_init(ab_empty_mbar.subview(stage_idx), 1)
            for acc_idx in cutlass.range_constexpr(_NUM_ACC_STAGES):
                prims.mbarrier_init(acc_full_mbar.subview(acc_idx), 1)
                # Counted for the whole CTA group: the peer's epilogue credits
                # the leader's barrier through mapa(.., 0) below.
                prims.mbarrier_init(acc_empty_mbar.subview(acc_idx), _EPI_THREADS * num_epi_subtiles * config.cta_group)
    # Barrier init is only CTA-visible until the pair rendezvous, and the first
    # TMA completion / tcgen05 commit can cross to the peer immediately.
    prims.fence_mbarrier_init()
    prims.barrier_cluster_arrive_relaxed()
    # Static persistent schedule: work item = (k tile, c tile, split_idx * T*R*S + filter_idx).
    tile_sched = scheduler.StaticPersistentTileScheduler.create(tile_sched_params, cute.arch.block_idx(), cute.arch.grid_dim())
    work_tile = tile_sched.initial_work_tile_info()
    prims.barrier_cluster_wait()

    # ======================== TMA producer warp =============================
    if warp_idx == _TMA_WARP_ID:
        cute.arch.setmaxregister_decrease(_NON_EPI_REG_COUNT)
        prims.griddepcontrol("wait")
        ab_stage_idx = 0  # index into the operand ring
        ab_empty_phase = 1  # parity of the empty-barrier phase being awaited; flips when the ring wraps
        z_divisor, p_divisor, q_divisor = zpq_divisors
        r_divisor, s_divisor = rs_divisors
        # Hoist quotient/remainder of reduction_tiles over the compile-time
        # split_k_slices; the per-work-item slice bounds then need no division.
        tiles_per_split = reduction_tiles // split_k_slices
        tiles_rem = reduction_tiles % split_k_slices
        while work_tile.is_valid_tile:
            # Decompose work_idx into (split_idx, filter_idx) and filter_idx
            # into (t, r, s).
            k_tile_idx, c_tile_idx, work_idx = work_tile.tile_idx
            split_idx, filter_idx = divmod(work_idx, trs_divisor)
            tr_idx, s_idx = divmod(filter_idx, s_divisor)
            t_idx, r_idx = divmod(tr_idx, r_divisor)
            reduction_begin = split_idx * tiles_per_split + cutlass.min(split_idx, tiles_rem)
            reduction_end = (split_idx + 1) * tiles_per_split + cutlass.min(split_idx + 1, tiles_rem)
            for reduction_step in cutlass.range(reduction_begin, reduction_end, unroll=1):
                mbar_full = ab_full_mbar.subview(ab_stage_idx)
                # Producer acquire: wait until the MMA released this stage.
                while not prims.mbarrier_try_wait_parity(ab_empty_mbar.subview(ab_stage_idx), ab_empty_phase, time_limit=_MBAR_WAIT_TIMEOUT):
                    pass
                # First reduction pixel of this stage, decomposed (n, z, p, q)
                # with q fastest -- the same order the A descriptor flattens.
                pixel_idx = reduction_step * reduction_per_stage
                nzp_idx, q_idx = divmod(pixel_idx, q_divisor)
                nz_idx, p_idx = divmod(nzp_idx, p_divisor)
                n_idx, z_idx = divmod(nz_idx, z_divisor)
                if prims.elect_sync():
                    # The group leader counts the transaction bytes of BOTH CTAs:
                    # with group="cta_2" the peer's complete_tx is routed back to
                    # the group leader's mbar (bit-24 collapse).
                    if is_leader_cta:
                        prims.mbarrier_arrive_expect_tx(mbar_full, (a_layout.stage_bytes + b_layout.stage_bytes) * config.cta_group)
                    # A (dY): one copy per swizzle TMA box, box = (reduction
                    # pixels, tma_box_channels channels) at (k row, pixel).
                    for tma_box_idx in cutlass.range_constexpr(a_layout.tma_boxes):
                        prims.cp_async_bulk_tensor_shared_cluster_global(
                            smem_a.subview(ab_stage_idx * a_layout.stage_bytes + tma_box_idx * a_layout.tma_box_size),
                            dy_map.get_ptr(),
                            (k_tile_idx * cta_tile_m + tma_box_idx * a_layout.tma_box_channels, pixel_idx),
                            mbar_full,
                            [],
                            group=cta_group,
                        )
                    # B (X): im2col box = (tma_box_channels channels, reduction
                    # pixels), with per-column filter offset (s, r, t) * dilation.
                    for tma_box_idx in cutlass.range_constexpr(b_layout.tma_boxes):
                        prims.cp_async_bulk_tensor_shared_cluster_global(
                            smem_b.subview(ab_stage_idx * b_layout.stage_bytes + tma_box_idx * b_layout.tma_box_size),
                            x_map.get_ptr(),
                            (
                                c_tile_idx * cta_tile_n + cta_rank_in_group * (cta_tile_n // config.cta_group) + tma_box_idx * b_layout.tma_box_channels,
                                q_idx * stride[2] - padding[2],
                                p_idx * stride[1] - padding[1],
                                z_idx * stride[0] - padding[0],
                                n_idx,
                            ),
                            mbar_full,
                            [s_idx * dilation[2], r_idx * dilation[1], t_idx * dilation[0]],
                            mode=prims.TMALoadMode.IM2COL,
                            group=cta_group,
                        )
                ab_stage_idx += 1
                if ab_stage_idx == ab_stages:
                    ab_stage_idx = 0
                    ab_empty_phase ^= 1
            tile_sched.advance_to_next_work()
            work_tile = tile_sched.get_current_work()
        # The group leader's MMA warp multicasts every stage release into both
        # CTAs, so stay resident until each stage's final release has landed.
        if cutlass.const_expr(config.use_2cta_instrs):
            for _ in cutlass.range_constexpr(ab_stages):
                while not prims.mbarrier_try_wait_parity(ab_empty_mbar.subview(ab_stage_idx), ab_empty_phase, time_limit=_MBAR_WAIT_TIMEOUT):
                    pass
                ab_stage_idx += 1
                if ab_stage_idx == ab_stages:
                    ab_stage_idx = 0
                    ab_empty_phase ^= 1

    # =========================== MMA warp ==================================
    elif warp_idx == _MMA_WARP_ID:
        cute.arch.setmaxregister_decrease(_NON_EPI_REG_COUNT)
        # Waits for the TMEM token the allocator warp (epilogue warp 0) publishes.
        # Named barrier 1 is a 5-warp subset barrier (warps 0-4), never an
        # all-CTA one, so it uses the non-aligned form.
        prims.barrier_cta_sync(_TMEM_ALLOC_BAR_ID, thread_count=_TMEM_ALLOC_SYNC_THREADS)
        tmem_base_ptr = prims.make_tmem_ptr(tmem_ptr_slot.load(), cutlass.Float32)
        # SMEM descriptors of the operand rings. leading_byte_offset is one TMA box;
        # stride_byte_offset is the MN atom stride.
        desc_a = prims.Tcgen05SmemDesc.build(
            smem_a,
            leading_byte_offset=a_layout.tma_box_size,
            stride_byte_offset=a_layout.stride_bytes,
            layout=a_layout.descriptor_layout,
        )
        desc_b = prims.Tcgen05SmemDesc.build(
            smem_b,
            leading_byte_offset=b_layout.tma_box_size,
            stride_byte_offset=b_layout.stride_bytes,
            layout=b_layout.descriptor_layout,
        )
        # a_major/b_major = 1: both operands are MN-major (channels contiguous).
        mma_instr_desc = prims.Tcgen05InstrDesc.build(
            a_dtype=ab_dtype,
            b_dtype=ab_dtype,
            c_dtype=cutlass.Float32,
            a_major=1,
            b_major=1,
            m_dim=cta_tile_m * config.cta_group,
            n_dim=cta_tile_n,
        )
        if is_leader_cta:
            ab_stage_idx, ab_full_phase, acc_stage_idx, acc_empty_phase = 0, 0, 0, 1
            tiles_per_split = reduction_tiles // split_k_slices
            tiles_rem = reduction_tiles % split_k_slices
            while work_tile.is_valid_tile:
                split_idx, _ = divmod(work_tile.tile_idx[2], trs_divisor)
                reduction_begin = split_idx * tiles_per_split + cutlass.min(split_idx, tiles_rem)
                reduction_end = (split_idx + 1) * tiles_per_split + cutlass.min(split_idx + 1, tiles_rem)
                # Acquire an accumulator slot; the initial phase makes the first
                # wait pass without blocking.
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
                for reduction_step in cutlass.range(reduction_begin, reduction_end, unroll=1):
                    while not prims.mbarrier_try_wait_parity(ab_full_mbar.subview(ab_stage_idx), ab_full_phase, time_limit=_MBAR_WAIT_TIMEOUT):
                        pass
                    if prims.elect_sync():
                        for mma_k_idx in cutlass.range_constexpr(config.cta_tile_k_bytes // _MMA_INST_K_BYTES):
                            prims.tcgen05_mma(
                                _mma_kind_for_dtype(ab_dtype),
                                cta_group,
                                acc_tmem_ptr,
                                desc_a
                                + ab_stage_idx * (a_layout.stage_bytes // _SMEM_DESC_UNIT_BYTES)
                                + mma_k_idx * (a_layout.instruction_bytes // _SMEM_DESC_UNIT_BYTES),
                                desc_b
                                + ab_stage_idx * (b_layout.stage_bytes // _SMEM_DESC_UNIT_BYTES)
                                + mma_k_idx * (b_layout.instruction_bytes // _SMEM_DESC_UNIT_BYTES),
                                mma_instr_desc,
                                # enable_input_d: initialize the accumulator on the
                                # very first MMA issue of this slice (reduction_step
                                # == reduction_begin and mma_k_idx == 0) and
                                # accumulate all remaining issues in the slice.
                                (reduction_step > reduction_begin) | (mma_k_idx > 0),
                            )
                        # Release the stage once the tracked MMAs have completed.
                        prims.tcgen05_commit(ab_empty_mbar.subview(ab_stage_idx), group=cta_group, multicast_mask=commit_multicast_mask)
                    ab_stage_idx += 1
                    if ab_stage_idx == ab_stages:
                        ab_stage_idx = 0
                        ab_full_phase ^= 1
                if prims.elect_sync():
                    # This slice's reduction is complete: hand the slot to both
                    # CTAs' epilogues.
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
        cute.arch.setmaxregister_increase(_EPI_REG_COUNT)
        # This warp's position in the (M sub-band, N band) grid. Each warp owns
        # a disjoint warp_rows x subtile_n slice of smem_c and issues its own
        # TMA store into partials_map, so no intra-loop CTA barrier is needed.
        warp_m_idx = warp_idx % epi_datapath.warp_m_count
        warp_n_idx = warp_idx // epi_datapath.warp_m_count
        warp_rows = cta_tile_m // epi_datapath.warp_m_count
        vec_size = _TENSOR_ALIGN_BITS // cutlass.Float32.width  # 4 FP32 elements (16 B) per lane step
        if cutlass.const_expr(epi_datapath.use_stmatrix):
            # 16-row fragment datapath (M==64, 1cta): thread (warp w, low lane
            # L = thread_idx % 16, half H = (thread_idx // 16) % 2) owns staging
            # row (w * 16 + L) at channel half H.
            smem_thread_offset = (
                (thread_idx % _STMATRIX_ROW_LANES) * epi_datapath.subtile_n
                + ((thread_idx // _STMATRIX_ROW_LANES) % _STMATRIX_CHANNEL_HALVES) * (epi_datapath.subtile_n // _STMATRIX_CHANNEL_HALVES)
                + (thread_idx // _WARP_SIZE) * _STMATRIX_ROW_LANES * epi_datapath.subtile_n
            )
        if warp_idx == _ALLOCATOR_WARP_ID:
            # tcgen05_alloc is warp-collective and not elect-safe: it must stay
            # outside elect_sync and outside any rank-divergent branch.
            prims.tcgen05_alloc(tmem_ptr_slot, _TMEM_COLS, group=cta_group)
        prims.barrier_cta_sync(_TMEM_ALLOC_BAR_ID, thread_count=_TMEM_ALLOC_SYNC_THREADS)
        tmem_raw_addr = tmem_ptr_slot.load()
        prims.griddepcontrol("wait")
        acc_stage_idx, acc_full_phase, c_stage_idx = 0, 0, 0
        while work_tile.is_valid_tile:
            # Decompose work_idx into (split_idx, filter_idx). The 4D partials
            # TMA map takes (c_col, filter_idx, k_row, split_idx) directly, so
            # the epilogue warps do not need to split filter_idx into (t, r, s).
            k_tile_idx, c_tile_idx, work_idx = work_tile.tile_idx
            split_idx, filter_idx = divmod(work_idx, trs_divisor)
            # Wait for the MMA's accumulator commit for this slot.
            while not prims.mbarrier_try_wait_parity(
                acc_full_mbar.subview(acc_stage_idx),
                acc_full_phase,
                time_limit=_MBAR_WAIT_TIMEOUT,
            ):
                pass
            # Drain the accumulator one N subtile at a time in raw FP32; the
            # unary epilogue and output-dtype cast run in _splitk_reduce_kernel
            # after all slices have been summed.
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
                    offset=None,
                )
                # Release the accumulator slot immediately after every register
                # loaded from it has been read (Rule 11), before SMEM staging
                # and TMA stores so the MMA warp can reuse the slot early.
                if cutlass.const_expr(config.use_2cta_instrs):
                    consume_then_arrive_on_peer(acc_empty_mbar.subview(acc_stage_idx), cutlass.Int32(0), acc_regs, release_zero_mask)
                else:
                    consume_then_arrive(acc_empty_mbar.subview(acc_stage_idx), acc_regs, release_zero_mask)
                # Ensure this warp's previous bulk read from this staging slot
                # has completed before any lane of the warp overwrites it.
                prims.cp_async_bulk_wait_group(_NUM_C_STAGES - 1, read=True)
                cute.arch.sync_warp()
                smem_c_stage = smem_c.subview(c_stage_idx * c_stage_elements)
                if cutlass.const_expr(epi_datapath.use_stmatrix):
                    # 16x128b LDTM delivers two interleaved rows per thread,
                    # matching stmatrix's 8x8 fragment layout (4 i32 = 16 B per
                    # thread). Permute the SW32 destination address (bit 4 ^= bit 7).
                    packed = cutlass.Array(cutlass.Float32, vec_size, alignment=_STMATRIX_ALIGN_BYTES)
                    packed[0:vec_size] = acc_regs[0:vec_size]
                    addr = cutlass.Int64(llvm.ptrtoint(cutlass.Int64.mlir_type, smem_c_stage.subview(smem_thread_offset).data_ptr()))
                    addr = addr ^ ((addr & cutlass.Int64(_SWIZZLE_32B_MASK)) >> cutlass.Int64(_SWIZZLE_32B_SHIFT))
                    ptr = llvm.inttoptr(llvm.PointerType.get(cutlass.AddressSpace.smem), addr.ir_value())
                    words = cutlass.Array(packed.ir_value(), dtype=cutlass.Int32, shape=(_STMATRIX_WORDS,), addrspace=packed.space)[0:_STMATRIX_WORDS]
                    prims.stmatrix(ptr, [words[0], words[1], words[2], words[3]], prims.MMALayout.ROW, shape="m8n8")
                else:
                    # 32x32b: thread thread_idx holds subtile_n contiguous FP32
                    # channels of one staging row. Write in 128-bit swizzled
                    # chunks matching partials_map's swizzle.
                    base_offset = thread_idx * epi_datapath.subtile_n
                    for vec_idx in cutlass.range_constexpr(epi_datapath.subtile_n // vec_size):
                        smem_c_stage.subview(base_offset + vec_idx * vec_size).data_ptr().store_swizzled(
                            acc_regs[vec_idx * vec_size : vec_idx * vec_size + vec_size],
                            alignment=_STORE_SWIZZLED_ALIGN_BYTES,
                            swizzle=_c_smem_swizzle(cutlass.Float32, epi_datapath.subtile_n),
                        )
                # Make this warp's generic-proxy stores visible to its async proxy (TMA).
                cute.arch.sync_warp()
                cute.arch.fence_view_async_shared()
                if prims.elect_sync():
                    prims.cp_async_bulk_tensor_global_shared_cta(
                        partials_map.get_ptr(),
                        smem_c_stage.subview(warp_idx * warp_rows * epi_datapath.subtile_n),
                        (
                            c_tile_idx * cta_tile_n + warp_n_idx * (cta_tile_n // epi_datapath.warp_n_count) + subtile_idx * epi_datapath.subtile_n,
                            filter_idx,
                            k_tile_idx * cta_tile_m + warp_m_idx * warp_rows,
                            split_idx,
                        ),
                    )
                prims.cp_async_bulk_commit_group()
                c_stage_idx ^= 1  # swap staging fragments for the next subtile
            acc_stage_idx += 1
            if acc_stage_idx == _NUM_ACC_STAGES:
                acc_stage_idx = 0
                acc_full_phase ^= 1
            tile_sched.advance_to_next_work()
            work_tile = tile_sched.get_current_work()
        # Drain the last bulk read before this CTA's SMEM is released.
        prims.cp_async_bulk_wait_group(0, read=True)
        prims.barrier_cta_sync(_EPI_SYNC_BAR_ID, thread_count=_EPI_THREADS)
        if warp_idx == _ALLOCATOR_WARP_ID:
            prims.tcgen05_relinquish_alloc_permit(group=cta_group)
            if cutlass.const_expr(config.use_2cta_instrs):
                # Pair-collective TMEM dealloc: each CTA arrives on its peer's
                # barrier and waits for its own before freeing TMEM.
                prims.mbarrier_arrive(prims.mapa(tmem_dealloc_mbar, cta_rank_in_group ^ 1), count=1, scope=prims.MemScope.CLUSTER)
                while not prims.mbarrier_try_wait_parity(tmem_dealloc_mbar, 0, time_limit=_MBAR_WAIT_TIMEOUT):
                    pass
            prims.tcgen05_dealloc(prims.make_tmem_ptr(tmem_raw_addr, cutlass.Float32), _TMEM_COLS, group=cta_group)


_kernel.set_name_prefix("cudnn")


class _SplitKWgradKernel:
    """Host side: descriptor construction, work-item space, and the two-kernel launch."""

    def __init__(
        self,
        config: ConvTileConfig,
        ab_dtype: Type[Numeric],
        c_dtype: Type[Numeric],
        epilogue: str,
        attrs: tuple[tuple[str, float], ...],
        smem_capacity_bytes: int,
        stages: int | None = None,
        split_k_slices: int = 2,
    ) -> None:
        if type(split_k_slices) is not int or split_k_slices < 2:
            raise ValueError(f"frost_conv_wgrad: split_k_slices must be an int >= 2, got {split_k_slices}")
        self.config = config
        self.ab_dtype = ab_dtype
        self.c_dtype = c_dtype
        self.split_k_slices = split_k_slices
        self.epilogue = _make_splitk_epilogue(get_epilogue_op(epilogue, attrs), c_dtype)
        reduction_per_stage = config.cta_tile_k(ab_dtype.width)  # reduction pixels per stage
        # A (dY) tiles the K-out channels; B (X) tiles the C-in channels, split
        # over the CTA group.
        self.a_layout = MNMajorOperandLayout(config.cta_tile_m, reduction_per_stage, ab_dtype.width)
        self.b_layout = MNMajorOperandLayout(
            config.cta_tile_n // config.cta_group,
            reduction_per_stage,
            ab_dtype.width,
            minimum_tma_box_bytes=_MAX_SWIZZLE_BYTES,
        )
        # Kernel 1 always stages and TMA-stores FP32 partials; Kernel 2 applies
        # the unary epilogue and converts to c_dtype.
        self.epi_datapath = _select_wgrad_epi_datapath(config, cutlass.Float32)
        self.ab_stages = _select_ab_stages(
            self.a_layout,
            self.b_layout,
            self.epi_datapath,
            cutlass.Float32,
            smem_capacity_bytes,
            stages,
        )

    @cute.jit
    def __call__(
        self,
        x: cute.Tensor,
        dy: cute.Tensor,
        dw: cute.Tensor,
        partials: cute.Tensor,
        max_active_clusters: cutlass.Constexpr[int],
        stream: cuda_driver.CUstream,
        padding: tuple[cutlass.Int32, cutlass.Int32, cutlass.Int32],
        post_padding: tuple[cutlass.Int32, cutlass.Int32, cutlass.Int32],
        stride: tuple[cutlass.Int32, cutlass.Int32, cutlass.Int32],
        dilation: tuple[cutlass.Int32, cutlass.Int32, cutlass.Int32],
    ) -> None:
        n, z, p, q, k = dy.shape
        _, t, r, s, c = dw.shape
        trs = t * r * s
        reduction_length = n * z * p * q  # reduction extent L
        a_layout, b_layout, config, epi_datapath = self.a_layout, self.b_layout, self.config, self.epi_datapath
        # A: flatten the output-pixel axes into one row-major axis of L rows of K
        # channels, so the tiled TMA box and the reduction loop share one index.
        dy_flat = cute.make_tensor(dy.iterator, cute.make_layout((reduction_length, k), stride=(k, 1)))
        dy_map = cuda.create_tensor_map_tiled_from_view(
            dy_flat,
            box_dims=(a_layout.reduction, a_layout.tma_box_channels),
            stride_order=(1, 0),
            swizzle=a_layout.swizzle,
        )
        # B: native im2col tensor map over padded X.
        x_map = cuda.create_tensor_map_im2col(
            global_address=x.iterator.toint(),
            dtype=self.ab_dtype,
            global_dims=(x.shape[4], x.shape[3], x.shape[2], x.shape[1], x.shape[0]),
            global_strides=tuple(x.stride[i] * self.ab_dtype.width // _TENSOR_ALIGN_BITS for i in (3, 2, 1, 0)),
            lower_corner=[-padding[2], -padding[1], -padding[0]],
            upper_corner=[
                post_padding[2] - (s - 1) * dilation[2],
                post_padding[1] - (r - 1) * dilation[1],
                post_padding[0] - (t - 1) * dilation[0],
            ],
            channels_per_pixel=b_layout.tma_box_channels,
            pixels_per_column=b_layout.reduction,
            traversal_strides=(1, stride[2], stride[1], stride[0], 1),
            swizzle=b_layout.swizzle,
        )
        # Partials: 4D (split_k_slices, K, T*R*S, C) FP32 workspace view.
        # One TMA store box per epilogue warp is (1, cta_tile_m // warp_m_count,
        # 1, subtile_n), clipping K and C independently for every split slice.
        partials_map = cuda.create_tensor_map_tiled_from_view(
            partials,
            box_dims=(1, config.cta_tile_m // epi_datapath.warp_m_count, 1, epi_datapath.subtile_n),
            stride_order=(3, 2, 1, 0),
            swizzle=_to_tensor_map_swizzle(_c_smem_swizzle(cutlass.Float32, epi_datapath.subtile_n)),
        )
        # Work item space: (k bands, c tiles, split_k_slices * filter positions).
        tile_sched_params = scheduler.PersistentTileSchedulerParams(
            (
                cute.ceil_div(k, config.cta_tile_m * config.cta_group) * config.cta_group,
                cute.ceil_div(c, config.cta_tile_n),
                self.split_k_slices * trs,
            ),
            (config.cta_group, 1, 1),
        )
        grid = scheduler.StaticPersistentTileScheduler.get_grid_shape(tile_sched_params, max_active_clusters)
        _kernel(
            tile_sched_params,
            cutlass.Int32(cute.ceil_div(reduction_length, a_layout.reduction)),
            tuple(cute.fast_divmod_create_divisor_v2(cutlass.Int32(v)) for v in (z, p, q)),
            cute.fast_divmod_create_divisor_v2(cutlass.Int32(trs)),
            tuple(cute.fast_divmod_create_divisor_v2(cutlass.Int32(v)) for v in (r, s)),
            dy_map,
            x_map,
            partials_map,
            cutlass.Int32(0),  # release-zero argument
            config,
            self.ab_dtype,
            a_layout,
            b_layout,
            epi_datapath,
            self.ab_stages,
            self.split_k_slices,
            padding,
            stride,
            dilation,
        ).launch(
            grid=grid,
            block=(_NUM_WARPS * _WARP_SIZE, 1, 1),
            cluster=(config.cta_group, 1, 1),
            use_pdl=graph_pdl_default(),
            stream=stream,
            smem_merge_branch_allocs=True,
            min_blocks_per_mp=1,
        )
        # Kernel 2: fold the split_k_slices FP32 partials over M = K*T*R*S and
        # N = C (batch = 1), apply the fused unary epilogue, cast to c_dtype,
        # and write dW. Putting K*T*R*S on grid.x keeps the row grid under
        # CUDA's 2^31 - 1 limit while grid.z stays 1.
        reduce_m = cutlass.Int64(k) * cutlass.Int64(trs)
        reduce_n = cutlass.Int64(c)
        reduce_tile_n = splitk_reduce_tile_n(self.split_k_slices, _SPLITK_REDUCE_ELEMS)
        _splitk_reduce_kernel(
            reduce_m,
            reduce_n,
            cutlass.Int64(1),
            partials,
            (dw,),
            (),
            (),
            self.epilogue,
            self.split_k_slices,
            _SPLITK_REDUCE_ELEMS,
            True,
        ).launch(
            grid=(
                (reduce_m + SPLITK_REDUCE_TILE_M - 1) // SPLITK_REDUCE_TILE_M,
                (reduce_n + reduce_tile_n - 1) // reduce_tile_n,
                1,
            ),
            block=(SPLITK_REDUCE_THREADS, 1, 1),
            use_pdl=graph_pdl_default(),
            stream=stream,
        )


def compile(
    ab_dtype: Type[Numeric] = cutlass.BFloat16,
    c_dtype: Type[Numeric] = cutlass.BFloat16,
    config: ConvTileConfig = DEFAULT_CONFIG,
    epilogue: str = "identity",
    epilogue_attrs: tuple[tuple[str, float], ...] = (),
    stages: int | None = None,
    split_k_slices: int = 2,
) -> Any:
    """Compile and cache the two-kernel split-K wgrad artifact for the active device."""
    if type(split_k_slices) is not int or split_k_slices < 2:
        raise ValueError(f"frost_conv_wgrad: split_k_slices must be an int >= 2, got {split_k_slices}")
    check_config(config, c_dtype)
    device, target = build_target()
    smem_capacity_bytes = shared_memory_per_block_optin(device)
    reduction_per_stage = config.cta_tile_k(ab_dtype.width)
    a_layout = MNMajorOperandLayout(config.cta_tile_m, reduction_per_stage, ab_dtype.width)
    b_layout = MNMajorOperandLayout(
        config.cta_tile_n // config.cta_group,
        reduction_per_stage,
        ab_dtype.width,
        minimum_tma_box_bytes=_MAX_SWIZZLE_BYTES,
    )
    epi_datapath = _select_wgrad_epi_datapath(config, cutlass.Float32)
    ab_stages = _select_ab_stages(a_layout, b_layout, epi_datapath, cutlass.Float32, smem_capacity_bytes, stages)
    return _compile_cached(device, target, ab_dtype, c_dtype, config, epilogue, epilogue_attrs, smem_capacity_bytes, ab_stages, split_k_slices)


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
    split_k_slices: int = 2,
) -> Any:
    # Spatial/channel extents and convolution geometry stay symbolic so one
    # compiled artifact per (dtype, tile, epilogue, stages, split_k_slices)
    # serves any 3D convolution shape.
    with device_context(device):
        n = cute.sym_int()
        c = cute.sym_int(divisibility=max(_TENSOR_ALIGN_BITS // ab_dtype.width, _TENSOR_ALIGN_BITS // c_dtype.width))
        k = cute.sym_int(divisibility=_TENSOR_ALIGN_BITS // ab_dtype.width)
        shapes = [
            (n, cute.sym_int(), cute.sym_int(), cute.sym_int(), c),  # x
            (n, cute.sym_int(), cute.sym_int(), cute.sym_int(), k),  # dy
            (k, cute.sym_int(), cute.sym_int(), cute.sym_int(), c),  # dw
            (split_k_slices, k, cute.sym_int(), c),  # partials
        ]
        args = [
            make_fake_compact_tensor(dtype, shape, stride_order=tuple(range(len(shape) - 1, -1, -1)), assumed_align=_TENSOR_ALIGN_BYTES)
            for dtype, shape in zip((ab_dtype, ab_dtype, c_dtype, cutlass.Float32), shapes)
        ]
        # Neutral padding / post-padding / stride / dilation for the trace.
        neutral_coord = (cutlass.Int32(1),) * 3
        geometry = [neutral_coord, neutral_coord, neutral_coord, neutral_coord]
        return cute.compile(
            _SplitKWgradKernel(config, ab_dtype, c_dtype, epilogue, epilogue_attrs, smem_capacity_bytes, ab_stages, split_k_slices),
            *args,
            utils.HardwareInfo().get_max_active_clusters(config.cta_group),  # persistent grid bound
            make_fake_stream(),
            *geometry,
            options=f"--enable-tvm-ffi --gpu-arch {target}",
        )
