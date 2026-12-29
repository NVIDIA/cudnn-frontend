# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Dynamic-geometry implicit-GEMM fprop convolution kernel for Blackwell B200.
#
# Maps a 3D convolution onto an implicit GEMM: M_gemm = N*Z*P*Q, N_gemm = K,
# K_gemm = T*R*S*C. Warp-specialized with explicit roles (1 TMA producer warp,
# 1 MMA consumer warp, 4 epilogue warps, plus an optional epilogue C-source
# TMA load warp when runtime beta is compiled in), mbarrier-based
# producer/consumer synchronization, and a tcgen05.mma + tcgen05.commit
# handshake for the TMEM accumulator.
#
# The producer uses C -> S -> R -> T for all shapes solely to avoid a separate
# traversal ordering branch for C=96, K=96. No speedup is observed over
# S -> R -> T -> C for large inputs.

#
# Data movement:
#   - A (activations) is loaded via im2col TMA:
#     prims.cp_async_bulk_tensor_shared_cluster_global with TMALoadMode.IM2COL,
#     a 5D coord list (c, w, h, d, n), and an im2col-offset list (s, r, t).
#     The host builds the descriptor with cuda.create_tensor_map_im2col_from_view.
#   - B (filter) is loaded via a tiled TMA descriptor
#     (cuda.create_tensor_map_tiled_from_view).
#   - C (output) is stored via im2col TMA store:
#     prims.cp_async_bulk_tensor_global_shared_cta with TMAStoreMode.IM2COL and
#     a 5D coord list (k_off, q, p, z, n). The store op has no im2col-offset
#     operand; output spatial offsets live in the descriptor's zero corners.
#
# The cluster shape is static; tiles are assigned by a persistent scheduler.

from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Callable, Literal, Optional, Tuple, Type

from cuda.bindings import driver as cuda_driver
import cutlass
from cutlass.experimental import primitives as prims
from cutlass import Numeric, testing
import cutlass.experimental.cuda as cuda
import cutlass.cute as cute
import cutlass.utils as utils
from cutlass.cute.runtime import make_fake_compact_tensor, make_fake_stream

from cudnn.frost.device import build_target, device_context
from cudnn.frost.tile_dsl.consume import consume_then_arrive, consume_then_arrive_on_peer, release_zero

from .epilogue import _full_like, get_unary_epilogue_op
from .sm100_common import _select_epi_datapath, _c_smem_swizzle, _to_tensor_map_swizzle, _mma_kind_for_dtype
from ..tile_config import ConvTileConfig, _get_config

__all__ = ["compile"]


@cute.kernel
def _scan_padded_filter_planes(weight: cute.Tensor, flags: cute.Tensor):
    """Record 0*NaN/Inf contributions from the two fully padded C96 planes."""
    lane, _, _ = cute.arch.thread_idx()
    channel, _, _ = cute.arch.block_idx()
    flat = cute.make_tensor(weight.iterator, cute.make_layout(96 * 3 * 3 * 3 * 96))
    nonfinite = cutlass.Boolean(False)
    for chunk in cutlass.range(54, unroll=1):
        value = flat[channel * 2592 + chunk * 32 + lane].to(cutlass.Float32)
        nonfinite = nonfinite | (value != value) | (value == cutlass.Float32(float("inf"))) | (value == cutlass.Float32(float("-inf")))
    nonfinite = cute.arch.vote_any_sync(nonfinite)
    if lane == 0:
        flags[channel] = cutlass.Int32(nonfinite)


_scan_padded_filter_planes.set_name_prefix("cudnn")


@cute.kernel
def _kernel(
    # Persistent tile scheduler parameters
    tile_sched_params: utils.PersistentTileSchedulerParams,
    # Constexpr knobs
    mma_tiler: cutlass.Constexpr[Tuple[int, int, int]],
    mma_inst_shape_mnk: cutlass.Constexpr[Tuple[int, int, int]],
    # Channel/filter tile count for the temporal planes handled by the MMA loop.
    k_tile_cnt: cutlass.Int32,
    channel_tiles: cutlass.Int32,
    m_tiles_per_work: cutlass.Constexpr[int],
    first_filter_t: cutlass.Constexpr[int],
    num_ab_stage: cutlass.Constexpr[int],
    num_acc_stage: cutlass.Constexpr[int],
    num_c_stage: cutlass.Constexpr[int],
    num_input_c_stage: cutlass.Constexpr[int],
    use_2cta_instrs: cutlass.Constexpr[bool],
    ab_dtype: cutlass.Constexpr[Type[Numeric]],
    c_dtype: cutlass.Constexpr[Type[Numeric]],
    acc_dtype: cutlass.Constexpr[Type[Numeric]],
    # Conv geometry consumed by the im2col TMA producer / epilogue:
    # zpq_divisors = output spatial dims (Z, P, Q) used to decompose linear M -> (n,z,p,q), converted to FDDs on the host.
    # rs = filter spatial dims (R, S) used to decompose K-tile index
    # lower_pad_dhw / stride_dhw / dilation_dhw = standard conv params
    lower_pad_dhw: Tuple[cutlass.Int32, cutlass.Int32, cutlass.Int32],
    stride_dhw: Tuple[cutlass.Int32, cutlass.Int32, cutlass.Int32],
    dilation_dhw: Tuple[cutlass.Int32, cutlass.Int32, cutlass.Int32],
    zpq_divisors: Tuple[cute.FastDivmodDivisorV2, cute.FastDivmodDivisorV2, cute.FastDivmodDivisorV2],
    rs: Tuple[cutlass.Int32, cutlass.Int32],
    # Host-built TMA descriptors, consumed by the device-side
    # prims.cp_async_bulk_tensor_* / prims.prefetch_tensormap calls.
    tma_a_desc: cutlass.GridConstant[cuda.TensorMap],
    tma_b_desc: cutlass.GridConstant[cuda.TensorMap],
    tma_c_desc: cutlass.GridConstant[cuda.TensorMap],
    tma_c_src_desc: Optional[cutlass.GridConstant[cuda.TensorMap]],
    epilogue_op: cutlass.Constexpr[Callable[[Any], Any]],
    padded_plane_flags: Optional[cute.Tensor],
    release_arg: cutlass.Int32,
    # Optional FP32 scale on the accumulator (cuDNN's alpha); None compiles no scaling.
    alpha: Optional[cutlass.Float32],
    # Optional FP32 scale on the source tensor added before the activation
    # (cuDNN's beta); None compiles no source load/blend and omits warp 6.
    # Runtime beta == 0 skips loading and blending the source.
    beta: Optional[cutlass.Float32],
) -> None:
    """Implicit-GEMM fprop kernel: TMA load + tcgen05 MMA + TMA store."""

    # Rule 11 release-zero: host passes literal 0; single use is inside
    # consume_then_arrive* to prove TMEM registers are read before acc_empty arrive.
    release_zero_mask = release_zero(release_arg)

    # Warp / thread / cluster identity
    warp_idx = cute.arch.warp_idx()
    warp_idx = cute.arch.make_warp_uniform(warp_idx)
    tidx, _, _ = cute.arch.thread_idx()
    cta_rank_in_cluster = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
    is_elected = prims.elect_sync()

    flag_word0 = None
    flag_word1 = None
    flag_word2 = None
    if cutlass.const_expr(first_filter_t == 2):
        # Cache all 96 exception bits once per warp, before the persistent loop.
        flag_word0 = cute.arch.vote_ballot_sync(padded_plane_flags[tidx % 32] != 0)
        flag_word1 = cute.arch.vote_ballot_sync(padded_plane_flags[tidx % 32 + 32] != 0)
        flag_word2 = cute.arch.vote_ballot_sync(padded_plane_flags[tidx % 32 + 64] != 0)

    # CTA-group geometry, threaded through every tcgen05 call site below.
    # _atom_thr = MMA-atom CTA count (2 for the 2-CTA tcgen05 group, else 1).
    # Cluster ranks are M-fast (grid.x = cluster_m), so a 2-CTA group G spans
    # ranks {2G, 2G+1} with its leader at the even rank 2G. _cta_group is the
    # matching nvvm enum.
    _atom_thr = 2 if cutlass.const_expr(use_2cta_instrs) else 1
    _cta_group = prims.CTAGroup.CTA_2 if cutlass.const_expr(use_2cta_instrs) else prims.CTAGroup.CTA_1
    if cutlass.const_expr(use_2cta_instrs):
        # 2-CTA group leader = even cluster rank (covers multi-group clusters,
        # e.g. cluster_m > 2, where group 1's leader sits at rank 2).
        is_leader_cta = (cta_rank_in_cluster % _atom_thr) == 0
        # tcgen05_commit multicast mask: 3 << rank covers the issuing group's
        # own pair {2G, 2G+1}. Only the leader (even rank) issues the commit,
        # so this is the multi-group-safe form (hard-coded 3 would deadlock
        # groups G>0). See prims.tcgen05_commit docstring.
        _commit_mask = cutlass.Int32(3) << cta_rank_in_cluster
    else:
        # 1-CTA path: every CTA owns its own accumulator => its own leader.
        # constexpr True so the leader-gated scf.if branches elide entirely.
        is_leader_cta = True
        # None selects the CTA_1 no-multicast commit path (arrive on own mbar).
        _commit_mask = None

    # Warp role assignment: epilogue 0-3, MMA 4, TMA producer 5,
    # optional epilogue C-load 6 (launched only when beta is compiled in).
    epilogue_warp_ids = (0, 1, 2, 3)
    mma_warp_id = 4
    tma_warp_id = 5
    epi_load_warp_id = 6

    # beta == 0 must not read the source: cuDNN allows it to hold anything.
    use_beta = beta is not None
    c_src_active = False
    if cutlass.const_expr(use_beta):
        c_src_active = beta != cutlass.Float32(0.0)

    # Prefetch the TMA descriptors; the descriptor cache is shared across the
    # cluster. The epilogue C-source descriptor is prefetched only when beta != 0.
    if warp_idx == mma_warp_id:
        prims.prefetch_tensormap(tma_a_desc.get_ptr())
        prims.prefetch_tensormap(tma_b_desc.get_ptr())
        prims.prefetch_tensormap(tma_c_desc.get_ptr())
    if cutlass.const_expr(use_beta):
        if warp_idx == epi_load_warp_id:
            if c_src_active:
                prims.prefetch_tensormap(tma_c_src_desc.get_ptr())

    # ===== Shared memory: data tiles + mbarriers + cluster init =====
    #
    # Every SMEM object is a flat cutlass.Array(space=smem), laid out in
    # declaration order. Swizzle is expressed by the descriptors
    # (cuda.TensorMapSwizzle.* on the host, Tcgen05SmemDesc layout on device),
    # not by the SMEM tensor type.
    #
    # Layout: mbarriers first (Int64 each):
    #   - ab_full / ab_empty (one per AB pipeline stage)
    #   - acc_full / acc_empty (one per accumulator stage)
    #   - c_in_full / c_in_empty (one per epilogue input-C stage, when beta is used)
    #   - tmem_dealloc_mbar (single, for the tcgen05 dealloc handshake)
    # then the TMEM holding slot (Int32, where tcgen05_alloc writes the TMEM
    # ptr), then the A/B/C/C_in data tiles as Int8/c_dtype arrays sized
    # num_bytes * num_stage. cutlass.Array offsets an element/byte view with
    # ``.subview(n)`` and hands out a raw Pointer with ``.data_ptr(n)`` (the
    # latter is masked for bit-24 CTA_2 routing).
    #
    # Rule 11 release ordering for sC_in (refilled by async-proxy TMA loads):
    # every epilogue warp blends sC_in into t2r_rmem, stores the blended result
    # to sC (store_swizzled), issues fence.proxy.async.shared::cta, and
    # synchronizes at epilog_sync_bar_id before warp 0's elected lane arrives on
    # c_in_empty_mbar_ptr.
    ab_full_mbar_ptr = cutlass.Array(cutlass.Int64, num_ab_stage, space=cutlass.AddressSpace.smem)
    ab_empty_mbar_ptr = cutlass.Array(cutlass.Int64, num_ab_stage, space=cutlass.AddressSpace.smem)
    acc_full_mbar_ptr = cutlass.Array(cutlass.Int64, num_acc_stage, space=cutlass.AddressSpace.smem)
    acc_empty_mbar_ptr = cutlass.Array(cutlass.Int64, num_acc_stage, space=cutlass.AddressSpace.smem)
    c_in_full_mbar_ptr = None
    c_in_empty_mbar_ptr = None
    if cutlass.const_expr(num_input_c_stage > 0):
        c_in_full_mbar_ptr = cutlass.Array(cutlass.Int64, num_input_c_stage, space=cutlass.AddressSpace.smem)
        c_in_empty_mbar_ptr = cutlass.Array(cutlass.Int64, num_input_c_stage, space=cutlass.AddressSpace.smem)
    tmem_dealloc_mbar_ptr = cutlass.Array(cutlass.Int64, 1, space=cutlass.AddressSpace.smem)
    tmem_ptr_i32 = cutlass.Array(cutlass.Int32, 1, space=cutlass.AddressSpace.smem)

    # Per-CTA per-stage SMEM byte sizes (integer; same formulas as the host
    # _setup_attributes, which must agree byte-for-byte).
    _m_per_cta = mma_tiler[0] // _atom_thr
    _n_per_cta = mma_tiler[1] // _atom_thr
    _k_tile = cute.size(mma_tiler, mode=[2])
    _a_stage_bytes = _m_per_cta * _k_tile * (ab_dtype.width // 8) * m_tiles_per_work
    _b_stage_bytes = _n_per_cta * _k_tile * (ab_dtype.width // 8)
    # Epilogue C tile sizing (must match the device epilogue store path + the
    # host C descriptor). The datapath descriptor is the single source of truth
    # for subtile_n / c_tile_rows (see _select_epi_datapath); deriving the SMEM
    # byte size here from the same descriptor keeps this site, the device
    # epilogue, and the host C descriptor byte-for-byte consistent.
    _epi = _select_epi_datapath(_m_per_cta, use_2cta_instrs, num_epi_warps=len(epilogue_warp_ids))
    _epi_subtile_n = _epi.subtile_n
    _c_tile_rows = _epi.c_tile_rows
    _c_stage_bytes = _c_tile_rows * _epi_subtile_n * (c_dtype.width // 8)

    # A/B/C data tiles as flat Int8 byte arrays (1024B aligned).
    sA = cutlass.Array(
        cutlass.Int8,
        _a_stage_bytes * num_ab_stage,
        space=cutlass.AddressSpace.smem,
        alignment=1024,
    )
    sB = cutlass.Array(
        cutlass.Int8,
        _b_stage_bytes * num_ab_stage,
        space=cutlass.AddressSpace.smem,
        alignment=1024,
    )
    # Epilogue C SMEM (only when TMA store is used; num_c_stage stages).
    sC = None
    if cutlass.const_expr(num_c_stage > 0):
        sC = cutlass.Array(
            c_dtype,
            (_c_stage_bytes // (c_dtype.width // 8)) * num_c_stage,
            space=cutlass.AddressSpace.smem,
            alignment=1024,
        )
    # Epilogue source-C SMEM (filled by epi_load_warp via TMA when beta != 0).
    sC_in = None
    if cutlass.const_expr(num_input_c_stage > 0):
        sC_in = cutlass.Array(
            c_dtype,
            (_c_stage_bytes // (c_dtype.width // 8)) * num_input_c_stage,
            space=cutlass.AddressSpace.smem,
            alignment=1024,
        )

    # mbarrier_init: one warp / one lane initializes every barrier.
    # arrive_count for acc_empty: every epilogue lane arrives once per subtile
    # via consume_then_arrive*.
    _subtile_cnt = (mma_tiler[1] // _epi.warp_n_count) // _epi.subtile_n
    num_acc_empty_arrives = len(epilogue_warp_ids) * cute.arch.WARP_SIZE * _subtile_cnt * _atom_thr
    if warp_idx == 0:
        if is_elected:
            prims.mbarrier_init(tmem_dealloc_mbar_ptr, cute.arch.WARP_SIZE)
            for i in cutlass.range_constexpr(num_acc_stage):
                prims.mbarrier_init(acc_empty_mbar_ptr.subview(i), num_acc_empty_arrives)
                prims.mbarrier_init(acc_full_mbar_ptr.subview(i), 1)
            for i in cutlass.range_constexpr(num_ab_stage):
                prims.mbarrier_init(ab_full_mbar_ptr.subview(i), 1)
                prims.mbarrier_init(ab_empty_mbar_ptr.subview(i), 1)
            if cutlass.const_expr(num_input_c_stage > 0):
                for i in cutlass.range_constexpr(num_input_c_stage):
                    prims.mbarrier_init(c_in_full_mbar_ptr.subview(i), 1)
                    prims.mbarrier_init(c_in_empty_mbar_ptr.subview(i), 1)

    # Cluster sync sandwich: fence_mbarrier_init publishes the mbarrier_init
    # writes to the cluster; barrier_cluster_arrive_relaxed signals this CTA is
    # done initializing; barrier_cluster_wait (later, after tile geometry is
    # set up) blocks until every CTA in the cluster arrives.
    prims.fence_mbarrier_init()
    prims.barrier_cluster_arrive_relaxed()

    # Initial pipeline phase bits — parity flips on stage wrap-around.
    ab_empty_phase_bit = 1
    ab_full_phase_bit = 0
    acc_empty_phase_bit = 1
    acc_full_phase_bit = 0
    c_in_empty_phase_bit = 1
    c_in_full_phase_bit = 0

    # Pre-build the tcgen05 instruction descriptor (constexpr) so MMA / epilogue
    # warps can reference it without recomputing. mma_inst_shape_mnk encodes the
    # per-instruction (M, N, K) shape, e.g. (256, 32, 16) for FP16/2cta.
    idesc = prims.Tcgen05InstrDesc.build(
        a_dtype=ab_dtype,
        b_dtype=ab_dtype,
        c_dtype=acc_dtype,
        m_dim=mma_inst_shape_mnk[0],
        n_dim=mma_inst_shape_mnk[1],
    )
    # MMA kind is fixed by the operand dtype (constexpr) and shared by every
    # tcgen05.mma issued in the K-loop below.
    mma_kind = _mma_kind_for_dtype(ab_dtype)

    # Persistent tile scheduler.
    tile_sched = utils.StaticPersistentTileScheduler.create(tile_sched_params, cute.arch.block_idx(), cute.arch.grid_dim())
    work_tile = tile_sched.initial_work_tile_info()

    # tcgen05 TMEM allocation knob (always 512 cols on Blackwell).
    num_tmem_cols = 512

    # Cluster wait — gates SMEM/mbarrier visibility before any warp loads/stores.
    prims.barrier_cluster_wait()

    # ===== Tile geometry (visible to all warps) =====
    #
    # The A/B loads and the C store are raw prims.cp_async_bulk_tensor_* calls
    # that take a descriptor pointer plus hand-computed coords; the epilogue
    # computes its im2col store coords (k_off, q, p, z, n) by hand. The MMA is
    # driven by prims.Tcgen05SmemDesc (A/B) + prims.make_tmem_ptr (acc). So no
    # partition tensors or MMA fragment objects are materialized here — only the
    # per-CTA tile scalars below.

    # Per-CTA tile sizes (used by raw TMA producer + tcgen05 desc strides).
    mma_tiler_per_cta_m = mma_tiler[0] // (2 if use_2cta_instrs else 1)
    n_per_cta = mma_tiler[1] // (2 if use_2cta_instrs else 1)
    k_tile_size = cute.size(mma_tiler, mode=[2])

    # Each AB stage holds one B tile and m_tiles_per_work A tiles.
    # Bytes-per-K-tile expectation. For the 2-CTA cluster the leader writes
    # expect_tx for both CTAs' loads (the peer slot is reached via the
    # mbarrier bit-24 clear inside the wrapper).
    a_bytes_per_stage = mma_tiler_per_cta_m * k_tile_size * (ab_dtype.width // 8) * m_tiles_per_work
    b_bytes_per_stage = n_per_cta * k_tile_size * (ab_dtype.width // 8)
    num_tma_copy_bytes = a_bytes_per_stage + b_bytes_per_stage
    if cutlass.const_expr(use_2cta_instrs):
        num_tma_copy_bytes = num_tma_copy_bytes * 2

    # ===== TMA producer warp =====
    # Per-CTA unicast (no multicast_mask) prims.cp_async_bulk_tensor loads.
    # Im2col coords are decomposed from the linear M index:
    # m_off_cta -> (n, z, p, q); spatial anchors are then q*str_w-pad_w (etc).
    # Filter and channel coordinates use loop-carried additions and resets,
    # advancing channels innermost (C -> S -> R -> T).
    if warp_idx == tma_warp_id:
        ab_stage_idx = 0
        z_divisor, p_divisor, q_divisor = zpq_divisors
        r_filt, s_filt = rs
        pad_d, pad_h, pad_w = lower_pad_dhw
        str_d, str_h, str_w = stride_dhw
        dil_d, dil_h, dil_w = dilation_dhw
        while work_tile.is_valid_tile:
            cur_tile_coord = work_tile.tile_idx
            mma_tile_coord_mnl = (
                cur_tile_coord[0] // (2 if use_2cta_instrs else 1),
                cur_tile_coord[1],
                cur_tile_coord[2],
            )
            # M index for this CTA's portion of the M-tile.
            m_off_cta = (
                mma_tile_coord_mnl[0] * mma_tiler[0] * m_tiles_per_work + (cta_rank_in_cluster % _atom_thr if use_2cta_instrs else 0) * mma_tiler_per_cta_m
            )
            n_anchors = cutlass.Array(cutlass.Int32, m_tiles_per_work)
            w_anchors = cutlass.Array(cutlass.Int32, m_tiles_per_work)
            h_anchors = cutlass.Array(cutlass.Int32, m_tiles_per_work)
            d_anchors = cutlass.Array(cutlass.Int32, m_tiles_per_work)
            for output_tile in cutlass.range_constexpr(m_tiles_per_work):
                m_offset = m_off_cta + output_tile * mma_tiler[0]
                div, q_idx = divmod(m_offset, q_divisor)
                div, p_idx = divmod(div, p_divisor)
                n_idx, z_idx = divmod(div, z_divisor)
                n_anchors[output_tile] = n_idx
                w_anchors[output_tile] = q_idx * str_w - pad_w
                h_anchors[output_tile] = p_idx * str_h - pad_h
                d_anchors[output_tile] = z_idx * str_d - pad_d
            # B side: per-CTA N offset (KTRSC tiled descriptor consumes this).
            n_off_cta = mma_tile_coord_mnl[1] * mma_tiler[1] + (cta_rank_in_cluster % _atom_thr if use_2cta_instrs else 0) * n_per_cta

            # Reset the filter/channel coordinates for each output tile.
            # Carry arithmetic below avoids division in the reduction loop.
            s_idx = 0
            r_idx = 0
            t_idx = first_filter_t
            c_chunk_idx = 0
            # Initial C96/K96 frames benefit from issuing their three channel
            # loads together.
            producer_unroll = 3 if first_filter_t == 2 else 1
            for k in cutlass.range(0, k_tile_cnt, 1, unroll=producer_unroll):
                mbar_full = ab_full_mbar_ptr.subview(ab_stage_idx)
                mbar_empty = ab_empty_mbar_ptr.subview(ab_stage_idx)

                # Producer acquire: wait until consumer (MMA) released this stage.
                # try_wait_parity issues a single non-blocking attempt that may
                # hardware-suspend up to time_limit then return False; a blocking
                # wait must retry in a loop.
                while not prims.mbarrier_try_wait_parity(mbar_empty, ab_empty_phase_bit, time_limit=10000000):
                    pass

                # Filter/C offsets from the carried colex coord (no division).
                c_off = c_chunk_idx * k_tile_size
                # Im2col offsets fold dilation in.
                s_off = s_idx * dil_w
                r_off = r_idx * dil_h
                t_off = t_idx * dil_d

                # Per-stage SMEM slices as cutlass.Array byte offsets: sA/sB are
                # flat Int8 arrays, stage stride = bytes-per-stage.
                sA_stage = sA.subview(ab_stage_idx * a_bytes_per_stage)
                sB_stage = sB.subview(ab_stage_idx * b_bytes_per_stage)

                if is_elected:
                    # Group leader sets the byte expectation. In 2cta the
                    # per-group leader (even rank) counts both pair members'
                    # loads (num_tma_copy_bytes doubled, bit-24 routing folds
                    # the peer's complete_tx onto the leader mbar). In 1cta
                    # is_leader_cta is constexpr-True, so every CTA counts its
                    # own (undoubled) bytes on its own mbar.
                    if is_leader_cta:
                        prims.mbarrier_arrive_expect_tx(mbar_full, num_tma_copy_bytes)
                    # Per-CTA unicast load; _cta_group selects the 1-/2-CTA
                    # tcgen05 group (identical coords/box on both paths).
                    for output_tile in cutlass.range_constexpr(m_tiles_per_work):
                        prims.cp_async_bulk_tensor_shared_cluster_global(
                            sA_stage.subview(output_tile * (a_bytes_per_stage // m_tiles_per_work)),
                            tma_a_desc.get_ptr(),
                            (c_off, w_anchors[output_tile], h_anchors[output_tile], d_anchors[output_tile], n_anchors[output_tile]),
                            mbar_full,
                            [s_off, r_off, t_off],
                            mode=prims.TMALoadMode.IM2COL,
                            group=_cta_group,
                        )
                    prims.cp_async_bulk_tensor_shared_cluster_global(
                        sB_stage,
                        tma_b_desc.get_ptr(),
                        (c_off, s_idx, r_idx, t_idx, n_off_cta),
                        mbar_full,
                        [],
                        group=_cta_group,
                    )

                ab_stage_idx += 1
                if ab_stage_idx == num_ab_stage:
                    ab_stage_idx = 0
                    ab_empty_phase_bit = ab_empty_phase_bit ^ 1

                # Advance channels first (C -> S -> R -> T).
                c_chunk_idx += 1
                if c_chunk_idx == channel_tiles:
                    c_chunk_idx = 0
                    s_idx += 1
                    if s_idx == s_filt:
                        s_idx = 0
                        r_idx += 1
                        if r_idx == r_filt:
                            r_idx = 0
                            t_idx += 1

            # Advance to next persistent work-tile (static schedule).
            tile_sched.advance_to_next_work()
            work_tile = tile_sched.get_current_work()
        # The group leader's MMA warp multicasts every stage release into both
        # CTAs, so stay resident until each stage's final release has landed.
        if cutlass.const_expr(use_2cta_instrs):
            for _ in cutlass.range_constexpr(num_ab_stage):
                while not prims.mbarrier_try_wait_parity(ab_empty_mbar_ptr.subview(ab_stage_idx), ab_empty_phase_bit, time_limit=10000000):
                    pass
                ab_stage_idx += 1
                if ab_stage_idx == num_ab_stage:
                    ab_stage_idx = 0
                    ab_empty_phase_bit = ab_empty_phase_bit ^ 1

    # ---- MMA consumer warp ----
    elif warp_idx == mma_warp_id:
        # MMA + 4 epilogue warps participate in this barrier so the MMA warp
        # can pick up the tmem_ptr written by the allocator (epilogue warp 0).
        # Non-aligned subset barrier — only 5 warps × 32 threads = 160 lanes.
        tmem_bar_id = 1
        tmem_bar_threads = 32 * (1 + len(epilogue_warp_ids))
        prims.barrier_cta_sync(tmem_bar_id, thread_count=tmem_bar_threads)
        tmem_ptr = prims.make_tmem_ptr(tmem_ptr_i32.load(), acc_dtype)

        # AB / acc pipeline consumer state — tracks the current MMA stage.
        ab_stage_idx = 0
        acc_stage_idx = 0

        # tcgen05 SMEM descriptors for stage 0. tcgen05_mma encodes SMEM
        # addresses in 16-byte units, so per-stage / per-K-block increments
        # are bytes >> 4. K-major stride spans eight rows: 512 bytes with
        # 64B swizzle (layout=4), or 1024 bytes with 128B swizzle (layout=2).
        # These must match the host-side A/B tensor-map swizzles.
        desc_a_base = prims.Tcgen05SmemDesc.build(
            sA,
            leading_byte_offset=16,
            stride_byte_offset=8 * k_tile_size * (ab_dtype.width // 8),
            layout=4 if k_tile_size * (ab_dtype.width // 8) == 64 else 2,
        )
        desc_b_base = prims.Tcgen05SmemDesc.build(
            sB,
            leading_byte_offset=16,
            stride_byte_offset=8 * k_tile_size * (ab_dtype.width // 8),
            layout=4 if k_tile_size * (ab_dtype.width // 8) == 64 else 2,
        )

        # Per-stage descriptor delta (one full AB stage in SMEM, in 16B units).
        # a_bytes_per_stage / b_bytes_per_stage are already per-stage values,
        # so no division by num_ab_stage here.
        sA_increment_per_stage = a_bytes_per_stage >> 4
        sB_increment_per_stage = b_bytes_per_stage >> 4

        desc_a_cur = desc_a_base
        desc_b_cur = desc_b_base

        # Per-K-block descriptor delta inside one AB stage.
        inc_bytes_per_iter = mma_inst_shape_mnk[2] * ab_dtype.width // 8
        increment = inc_bytes_per_iter >> 4
        # Conv K-dim is structured (C,S,R,T); flatten via cute.size before //.
        num_k_blocks = cute.size(mma_tiler, mode=[2]) // mma_inst_shape_mnk[2]

        # Persistent loop: outer = work tiles (acc stages); inner = K-tiles.
        while work_tile.is_valid_tile:
            current_acc_stage = acc_stage_idx
            current_empty_phase_bit = acc_empty_phase_bit

            acc_stage_idx += m_tiles_per_work
            if acc_stage_idx == num_acc_stage:
                acc_stage_idx = 0
                acc_empty_phase_bit = acc_empty_phase_bit ^ 1

            if is_leader_cta:
                # Wait until the previous result has been consumed (epilogue
                # released this acc stage). No elect_sync — every thread is fine.
                # try_wait_parity is one non-blocking attempt; loop until it
                # reports the phase advanced.
                for output_tile in cutlass.range_constexpr(m_tiles_per_work):
                    while not prims.mbarrier_try_wait_parity(
                        acc_empty_mbar_ptr.subview(current_acc_stage + output_tile),
                        current_empty_phase_bit,
                        time_limit=10000000,
                    ):
                        pass
                prims.tcgen05_fence(prims.Tcgen05Fence.AFTER_THREAD_SYNC)

                # Per-stage TMEM pointer. A TMEM Pointer holds a packed i32
                # address token (col in bits [0:16), row in [16:32)); adding an
                # int advances the raw column id directly, with no element/byte
                # scaling. Each acc stage owns a full mma_tiler[1]-wide column
                # band, so the per-stage stride is exactly mma_tiler[1] columns.
                tmem_ptr_for_mma = tmem_ptr.data_ptr() + current_acc_stage * mma_tiler[1]

                # scale_d=False (overwrite) only on the very first MMA of this
                # C-tile's K-loop; True (accumulate) for every subsequent MMA.
                # We use a runtime expression on (k_idx, kb_idx) instead of a
                # mutable Python local — the local would freeze at trace time
                # and re-trigger overwrite on every dynamic outer iteration of
                # the partially-unrolled K-tile loop.
                for k_idx in cutlass.range(0, k_tile_cnt, 1, unroll=1):
                    ab_full_mbar_ptr_stage = ab_full_mbar_ptr.subview(ab_stage_idx)
                    ab_empty_mbar_ptr_stage = ab_empty_mbar_ptr.subview(ab_stage_idx)

                    # Wait for producer (TMA warp) to fill this AB stage.
                    # try_wait_parity is one non-blocking attempt; loop until the
                    # producer's arrive advances the phase.
                    while not prims.mbarrier_try_wait_parity(ab_full_mbar_ptr_stage, ab_full_phase_bit, time_limit=10000000):
                        pass

                    if is_elected:
                        for output_tile in cutlass.range_constexpr(m_tiles_per_work):
                            tmem_ptr_output = cutlass.Array(tmem_ptr_for_mma + output_tile * mma_tiler[1], dtype=cutlass.Int32, addrspace=6)
                            # Reuse B across the independent output accumulators.
                            # Each output visits K blocks in the original order.
                            desc_a_cur_ = desc_a_cur + output_tile * ((a_bytes_per_stage // m_tiles_per_work) >> 4)
                            desc_b_cur_ = desc_b_cur
                            for kb_idx in cutlass.range_constexpr(num_k_blocks):
                                scale_d_now = (k_idx > 0) | (kb_idx > 0)
                                prims.tcgen05_mma(
                                    mma_kind,
                                    _cta_group,
                                    tmem_ptr_output,
                                    desc_a_cur_,
                                    desc_b_cur_,
                                    idesc,
                                    scale_d_now,
                                )
                                desc_a_cur_ = desc_a_cur_ + increment
                                desc_b_cur_ = desc_b_cur_ + increment
                        # Release this AB stage to the TMA producer. In 2cta
                        # _commit_mask = 3 << rank broadcasts to the issuing
                        # group's pair; in 1cta it is None (arrive on own mbar).
                        prims.tcgen05_commit(
                            ab_empty_mbar_ptr_stage,
                            multicast_mask=_commit_mask,
                            group=_cta_group,
                        )

                    # Advance AB stage state.
                    ab_stage_idx += 1
                    desc_a_cur = desc_a_cur + sA_increment_per_stage
                    desc_b_cur = desc_b_cur + sB_increment_per_stage
                    if ab_stage_idx == num_ab_stage:
                        ab_stage_idx = 0
                        desc_a_cur = desc_a_base
                        desc_b_cur = desc_b_base
                        ab_full_phase_bit = ab_full_phase_bit ^ 1

                if is_elected:
                    # K-tile loop done — signal accumulator full to epilogue
                    # warps (both CTAs of the group in 2cta; own CTA in 1cta).
                    for output_tile in cutlass.range_constexpr(m_tiles_per_work):
                        prims.tcgen05_commit(
                            acc_full_mbar_ptr.subview(current_acc_stage + output_tile),
                            multicast_mask=_commit_mask,
                            group=_cta_group,
                        )

            tile_sched.advance_to_next_work()
            work_tile = tile_sched.get_current_work()

        # Producer tail: drain the remaining acc stages before exit so the
        # kernel doesn't race against epilogue warps still signalling
        # acc_empty after the MMA warp has died.
        tail_stage = acc_stage_idx
        tail_phase = acc_empty_phase_bit
        if is_leader_cta:
            for _ in cutlass.range_constexpr(num_acc_stage - 1):
                tail_stage = tail_stage + 1
                if tail_stage == num_acc_stage:
                    tail_stage = 0
                    tail_phase = tail_phase ^ 1
            if is_elected:
                while not prims.mbarrier_try_wait_parity(
                    acc_empty_mbar_ptr.subview(tail_stage),
                    tail_phase,
                    time_limit=10000000,
                ):
                    pass

    # ---- Epilogue warps (0-3) ----
    elif warp_idx < mma_warp_id:
        # Per-CTA M tile size — 2cta cluster halves mma_tiler[0] across the pair.
        mma_tiler_per_cta_m = mma_tiler[0] // 2 if cutlass.const_expr(use_2cta_instrs) else mma_tiler[0]
        # Epilogue datapath descriptor — resolved once by _select_epi_datapath
        # (called in the prologue, reused here). It owns every cfgA / cfgB /
        # cfgC decision: LDTM shape/repx/offset, N-subtile width, and the
        # (warp_m, warp_n) split. Reusing the prologue descriptor is what keeps
        # this site, the SMEM sizing, and the host C descriptor in lockstep.
        use_half_row_split = _epi.use_half_row_split
        warp_m_count = _epi.warp_m_count
        warp_n_count = _epi.warp_n_count
        # This warp's position in the (warp_m, warp_n) grid.
        warp_m_idx = warp_idx % warp_m_count
        warp_n_idx = warp_idx // warp_m_count
        # TMEM->RMEM (LDTM) shape + SMEM N-subtile width + column half-split
        # offset (set for 16x32bx2 cfgB, None for 32x32b).
        t2r_inst_shape = _epi.ldtm_shape
        t2r_inst_repx = _epi.ldtm_repx
        t2r_ld_offset = _epi.ldtm_offset
        subtile_n = _epi.subtile_n
        # N-subtiles per warp = warp's N-band width (full N / warp_n) / subtile_n.
        subtile_cnt = (mma_tiler[1] // warp_n_count) // subtile_n

        # Sync ids — tmem_bar_id=1 already used by the MMA consumer warp.
        # epilog_sync_bar_id=2 is a separate named barrier across the 4 epi warps.
        threads_in_epilogue = 32 * len(epilogue_warp_ids)
        epilog_sync_bar_id = 2
        allocator_warp_id = epilogue_warp_ids[0]
        tmem_bar_id = 1
        tmem_bar_threads = 32 * (1 + len(epilogue_warp_ids))

        # Thread->SMEM placement (hoisted, CTA-invariant):
        #   - cfgB (16x32bx2): thread (warp w, lane_lo L=tidx%16, half H=(tidx//16)%2)
        #     owns SMEM M-row (w*16+L) at channel half H (offset H*t2r_ld_offset).
        #   - cfgA/cfgC (32x32b): thread tidx owns contiguous SMEM row tidx.
        if cutlass.const_expr(use_half_row_split):
            t_div_16 = tidx // 16
            t_mod_16 = tidx % 16
            smem_thread_offset = t_mod_16 * subtile_n + (t_div_16 % 2) * t2r_ld_offset + (t_div_16 // 2) * 16 * subtile_n
        else:
            smem_thread_offset = tidx * subtile_n

        # C-side im2col store coords are computed by hand. The im2col STORE op
        # has no im2col-offset operand (unlike the A LOAD), and the C descriptor
        # uses zero corners, so output spatial coords are bare pixels (no pad
        # subtraction, no stride multiply). Decompose the linear per-CTA M index
        # into (n, z, p, q) per work-tile in the loop.
        z_divisor, p_divisor, q_divisor = zpq_divisors

        # Allocator warp (epi 0) reserves 512 TMEM cols and stashes the pointer
        # in tmem_holding_buf. Every CTA allocates from its own 512-col bank;
        # _cta_group arranges peer-side state for the 2-CTA group (no-op for
        # CTA_1). This op is warp-collective (NOT elect-safe) and must stay
        # outside any rank-divergent branch, so it is unconditional here.
        if warp_idx == allocator_warp_id:
            prims.tcgen05_alloc(tmem_ptr_i32, num_tmem_cols, group=_cta_group)

        # 5-warp barrier: the MMA consumer warp also waits on this id, so it
        # picks up the same tmem_ptr right after the allocator publishes it.
        prims.barrier_cta_sync(tmem_bar_id, thread_count=tmem_bar_threads)

        tmem_ptr = prims.make_tmem_ptr(tmem_ptr_i32.load(), acc_dtype)
        tmem_raw_addr = tmem_ptr_i32.load()

        # Persistent loop: outer over work-tiles (one per acc stage), inner over
        # epilogue subtiles within each tile.
        acc_stage_idx = 0
        epi_stage_idx = 0
        c_in_stage_idx = 0
        while work_tile.is_valid_tile:
            for output_tile in cutlass.range_constexpr(m_tiles_per_work):
                current_acc_stage = acc_stage_idx
                acc_full_mbar_ptr_stage = acc_full_mbar_ptr.subview(current_acc_stage)
                acc_empty_mbar_ptr_stage = acc_empty_mbar_ptr.subview(current_acc_stage)
                current_full_phase_bit = acc_full_phase_bit

                acc_stage_idx += 1
                if acc_stage_idx == num_acc_stage:
                    acc_stage_idx = 0
                    acc_full_phase_bit = acc_full_phase_bit ^ 1

                cur_tile_coord = work_tile.tile_idx
                mma_tile_coord_mnl = (
                    cur_tile_coord[0] // (2 if use_2cta_instrs else 1),
                    cur_tile_coord[1],
                    cur_tile_coord[2],
                )

                # Wait for MMA warp to commit acc_full for this stage.
                # try_wait_parity is one non-blocking attempt; loop until the MMA
                # warp's commit advances the phase.
                while not prims.mbarrier_try_wait_parity(acc_full_mbar_ptr_stage, current_full_phase_bit, time_limit=10000000):
                    pass

                # Per-stage TMEM column origin. Lower 16 bits of tmem_raw_addr is
                # the column id; upper 16 bits is the row id (always 0 for warp 0).
                base_col_id = (tmem_raw_addr & 0xFFFF) + (current_acc_stage * mma_tiler[1])

                # Per-tile output (im2col store) spatial coords. The 2CTA cluster
                # splits M (the NZPQ pixel axis) across the pair, so the spatial
                # coords carry cta_rank. The K-out channel axis (GEMM N) is NOT
                # split: each CTA's tcgen05 accumulator holds its own M-row band
                # over the full N columns.
                m_off_cta = (
                    mma_tile_coord_mnl[0] * mma_tiler[0] * m_tiles_per_work + (cta_rank_in_cluster % _atom_thr if use_2cta_instrs else 0) * mma_tiler_per_cta_m
                )
                # Bare output pixels (col-major Q-fastest). No pad/stride: the C
                # descriptor uses zero corners, so output has no halo concept.
                m_off_cta += output_tile * mma_tiler[0]
                div, q_out = divmod(m_off_cta, q_divisor)
                div, p_out = divmod(div, p_divisor)
                n_out, z_out = divmod(div, z_divisor)
                # K-out channel base for this N-tile (no cta_rank, see above).
                k_off_base = mma_tile_coord_mnl[1] * mma_tiler[1]

                # Subtile loop on the N axis.
                for subtile_idx in cutlass.range(subtile_cnt):
                    # Rotate through C SMEM stages so the previous TMA store can
                    # drain in parallel with the next t2r/r2s.
                    epi_stage_idx = (epi_stage_idx + 1) % num_c_stage

                    # TMEM -> RMEM: per-warp LDTM. The column origin advances ONLY by
                    # subtile_n and carries NO warp_n term: tcgen05_ld routes by the
                    # executing warp's sub-partition, so each warp lands on its own
                    # N-band without an explicit column add. An explicit warp_n column
                    # offset would over-shoot into unwritten TMEM (reading back zero).
                    # The global k128..255 offset is applied on the STORE side
                    # (band_smem_base + k_off), not here.
                    if cutlass.const_expr(acc_dtype is cutlass.Float16):
                        # An FP16 accumulator takes one 32-bit TMEM column per element,
                        # in the low half. .pack::16b merges two adjacent columns into
                        # one 32-bit register, so half the repetitions read the same
                        # columns. Keep the loaded words as Int32 across the wait and
                        # Rule 11 release, then bitcast to Float16 and widen to FP32.
                        tmem = prims.make_tmem_ptr_from_warp_row_col(
                            tmem_raw_addr,
                            warp_m_idx,
                            base_col_id + subtile_idx * subtile_n,
                            cutlass.Int32,
                        )
                        t2r_rmem = prims.tcgen05_ld(
                            t2r_inst_shape,
                            tmem,
                            num=t2r_inst_repx // 2,
                            pack=True,
                            offset=t2r_ld_offset,
                        )
                    else:
                        tmem = prims.make_tmem_ptr_from_warp_row_col(
                            tmem_raw_addr,
                            warp_m_idx,
                            base_col_id + subtile_idx * subtile_n,
                            cutlass.Float32,
                        )
                        # offset= is mandatory for 16x32bx2 and None for 32x32b.
                        t2r_rmem = prims.tcgen05_ld(
                            t2r_inst_shape,
                            tmem,
                            num=t2r_inst_repx,
                            offset=t2r_ld_offset,
                        )
                    prims.tcgen05_wait(prims.Tcgen05Wait.LOAD)
                    prims.tcgen05_fence(prims.Tcgen05Fence.BEFORE_THREAD_SYNC)
                    # Release the accumulator slot after TMEM load completion and
                    # register consumption (Rule 11), before SMEM staging and TMA
                    # stores so the MMA warp can reuse the slot early.
                    if cutlass.const_expr(use_2cta_instrs):
                        leader_cta_rank = (cta_rank_in_cluster // _atom_thr) * _atom_thr
                        consume_then_arrive_on_peer(
                            acc_empty_mbar_ptr_stage,
                            leader_cta_rank,
                            t2r_rmem,
                            release_zero_mask,
                        )
                    else:
                        consume_then_arrive(
                            acc_empty_mbar_ptr_stage,
                            t2r_rmem,
                            release_zero_mask,
                        )
                    if cutlass.const_expr(acc_dtype is cutlass.Float16):
                        t2r_rmem = t2r_rmem.bitcast(cutlass.Float16).to(cutlass.Float32)
                    # Apply the user-supplied epilogue_op (constexpr fn) on the FP32
                    # accumulator before casting to the output dtype (defaults to
                    # identity).
                    if cutlass.const_expr(first_filter_t == 2):
                        flag_word = flag_word2
                        if subtile_idx == 0:
                            flag_word = flag_word0
                        elif subtile_idx == 1:
                            flag_word = flag_word1
                        corrected = cutlass.Array(cutlass.Float32, 32)
                        corrected[0:32] = t2r_rmem
                        for element in cutlass.range_constexpr(32):
                            if (flag_word & cutlass.Uint32(1 << element)) != 0:
                                corrected[element] = cutlass.Float32(float("nan"))
                        t2r_rmem = corrected[0:32]
                    # epilogue_op(alpha * acc + beta * source): scaling comes before the activation.
                    if cutlass.const_expr(alpha is not None):
                        t2r_rmem = t2r_rmem * _full_like(t2r_rmem, alpha)
                    if cutlass.const_expr(use_beta and num_input_c_stage > 0):
                        if c_src_active:
                            while not prims.mbarrier_try_wait_parity(
                                c_in_full_mbar_ptr.subview(c_in_stage_idx),
                                c_in_full_phase_bit,
                                time_limit=10000000,
                            ):
                                pass
                            c_in_tile_base = sC_in.subview(c_in_stage_idx * (_c_tile_rows * _epi_subtile_n))
                            c_sw = _c_smem_swizzle(c_dtype, subtile_n)
                            vsize = 128 // c_dtype.width
                            blended = cutlass.Array(cutlass.Float32, t2r_inst_repx)
                            blended[0:t2r_inst_repx] = t2r_rmem
                            for j in cutlass.range_constexpr(t2r_inst_repx // vsize):
                                c_chunk = (
                                    c_in_tile_base.subview(cutlass.Int32(smem_thread_offset + j * vsize))
                                    .data_ptr()
                                    .load_swizzled(
                                        swizzle=c_sw,
                                        alignment=16,
                                        count=vsize,
                                    )
                                )
                                for e in cutlass.range_constexpr(vsize):
                                    blended[j * vsize + e] = blended[j * vsize + e] + beta * c_chunk[e].to(cutlass.Float32)
                            t2r_rmem = blended[0:t2r_inst_repx]
                    t2r_rmem = epilogue_op(t2r_rmem)

                    # RMEM -> SMEM. Every datapath writes its contiguous per-lane
                    # channel vector (t2r_inst_repx elements) with store_swizzled,
                    # using the same swizzle helper as the host C descriptor.
                    smem_tile_base = sC.subview(epi_stage_idx * (_c_tile_rows * _epi_subtile_n))
                    smem_tile_base.subview(cutlass.Int32(smem_thread_offset)).data_ptr().store_swizzled(
                        t2r_rmem.to(c_dtype),
                        alignment=t2r_inst_repx * (c_dtype.width // 8),
                        swizzle=_c_smem_swizzle(c_dtype, subtile_n),
                    )

                    # Make swizzled SMEM stores (and any sC_in loads) visible to
                    # the TMA async proxy before the TMA store and sC_in release.
                    cute.arch.fence_view_async_shared()
                    prims.barrier_cta_sync(epilog_sync_bar_id, thread_count=threads_in_epilogue)

                    # Band-leader warps issue the raw im2col TMA store. Coord order
                    # mirrors the A-load 5D layout (channel_off, spatial..., batch)
                    # = (k_off, q, p, z, n); see cuda.create_tensor_map_im2col_from_view
                    # docstring (stride-1 dim is the channel axis). The store op has
                    # NO im2col-offset operand, so (s,r,t) are NOT passed — output
                    # spatial offsets are baked into the descriptor's zero corners.
                    # k_off advances by subtile_n per N-subtile (matches the C
                    # descriptor's channels_per_pixel=subtile_n box).
                    #
                    # warp_m_idx==0 picks one leader per N-band: cfgA/cfgB (4,1) ->
                    # warp 0 only, stores all mma_tiler_per_cta_m rows; cfgC (2,2) ->
                    # warps 0 and 2, each stores its 64-row band from a per-band SMEM
                    # offset (warp_n_idx*64 rows) to a k_off shifted by the N-band
                    # width (warp_n_idx*128). The (q,p,z,n) pixel coords are shared by
                    # both bands (the (2,2) split is on the K-out channel axis only).
                    if warp_m_idx == 0:
                        k_off = k_off_base + warp_n_idx * (mma_tiler[1] // warp_n_count) + subtile_idx * subtile_n
                        band_smem_base = smem_tile_base.subview(warp_n_idx * mma_tiler_per_cta_m * subtile_n)
                        if is_elected:
                            prims.cp_async_bulk_tensor_global_shared_cta(
                                tma_c_desc.get_ptr(),
                                band_smem_base,
                                (k_off, q_out, p_out, z_out, n_out),
                                mode=prims.TMAStoreMode.IM2COL,
                            )
                            if cutlass.const_expr(use_beta and num_input_c_stage > 0):
                                if c_src_active:
                                    if warp_idx == epilogue_warp_ids[0]:
                                        prims.mbarrier_arrive(c_in_empty_mbar_ptr.subview(c_in_stage_idx))
                        prims.cp_async_bulk_commit_group()
                        # Keep at most num_c_stage-1 inflight so the next iteration
                        # can reuse a drained SMEM stage.
                        prims.cp_async_bulk_wait_group(num_c_stage - 1, read=True)

                    if cutlass.const_expr(use_beta and num_input_c_stage > 0):
                        if c_src_active:
                            c_in_stage_idx += 1
                            if c_in_stage_idx == num_input_c_stage:
                                c_in_stage_idx = 0
                                c_in_full_phase_bit = c_in_full_phase_bit ^ 1

                    prims.barrier_cta_sync(epilog_sync_bar_id, thread_count=threads_in_epilogue)

            tile_sched.advance_to_next_work()
            work_tile = tile_sched.get_current_work()

        # Drain any inflight TMA stores before exiting the kernel.
        if warp_idx == epilogue_warp_ids[0]:
            prims.cp_async_bulk_wait_group(0, read=True)

        # tcgen05 dealloc. In 2cta both CTAs of the group must agree the TMEM
        # is no longer in use, so we route an arrival through mapa to the pair
        # partner's tmem_dealloc_mbar (partner = rank ^ 1, correct within each
        # consecutive {2G, 2G+1} pair) and wait on our own before freeing. In
        # 1cta each CTA owns its TMEM independently, so the handshake is elided
        # and we relinquish + dealloc directly.
        if warp_idx == allocator_warp_id:
            prims.tcgen05_relinquish_alloc_permit(group=_cta_group)

            if cutlass.const_expr(use_2cta_instrs):
                peer_cta_rank = cute.arch.make_warp_uniform(cta_rank_in_cluster ^ 1)
                peer_mbar = prims.mapa(tmem_dealloc_mbar_ptr, peer_cta_rank)
                prims.mbarrier_arrive(
                    peer_mbar,
                    count=1,
                    scope=prims.MemScope.CLUSTER,
                    relaxed=True,
                )

                # Wait until peer also signalled, then physically free the TMEM.
                # try_wait_parity is one non-blocking attempt; loop until the
                # peer's arrive advances the phase.
                while not prims.mbarrier_try_wait_parity(tmem_dealloc_mbar_ptr, 0, time_limit=10000000):
                    pass

            prims.tcgen05_dealloc(tmem_ptr, num_tmem_cols, group=_cta_group)

    # ---- Epilogue C-source TMA load warp (warp 6) ----
    elif warp_idx == epi_load_warp_id:
        if cutlass.const_expr(use_beta and num_input_c_stage > 0):
            if c_src_active:
                c_in_stage_idx = 0
                z_divisor, p_divisor, q_divisor = zpq_divisors
                subtile_n = _epi.subtile_n
                warp_n_count = _epi.warp_n_count
                subtile_cnt = (mma_tiler[1] // warp_n_count) // subtile_n
                while work_tile.is_valid_tile:
                    cur_tile_coord = work_tile.tile_idx
                    mma_tile_coord_mnl = (
                        cur_tile_coord[0] // (2 if use_2cta_instrs else 1),
                        cur_tile_coord[1],
                        cur_tile_coord[2],
                    )
                    m_off_cta_base = (
                        mma_tile_coord_mnl[0] * mma_tiler[0] * m_tiles_per_work
                        + (cta_rank_in_cluster % _atom_thr if use_2cta_instrs else 0) * mma_tiler_per_cta_m
                    )
                    k_off_base = mma_tile_coord_mnl[1] * mma_tiler[1]
                    for output_tile in cutlass.range_constexpr(m_tiles_per_work):
                        m_off_cta = m_off_cta_base + output_tile * mma_tiler[0]
                        div, q_out = divmod(m_off_cta, q_divisor)
                        div, p_out = divmod(div, p_divisor)
                        n_out, z_out = divmod(div, z_divisor)
                        for subtile_idx in cutlass.range(subtile_cnt):
                            mbar_full = c_in_full_mbar_ptr.subview(c_in_stage_idx)
                            mbar_empty = c_in_empty_mbar_ptr.subview(c_in_stage_idx)
                            while not prims.mbarrier_try_wait_parity(mbar_empty, c_in_empty_phase_bit, time_limit=10000000):
                                pass
                            sC_in_stage = sC_in.subview(c_in_stage_idx * (_c_tile_rows * _epi_subtile_n))
                            if is_elected:
                                prims.mbarrier_arrive_expect_tx(mbar_full, _c_stage_bytes)
                                for band_idx in cutlass.range_constexpr(warp_n_count):
                                    k_off = k_off_base + band_idx * (mma_tiler[1] // warp_n_count) + subtile_idx * subtile_n
                                    band_smem_base = sC_in_stage.subview(band_idx * mma_tiler_per_cta_m * subtile_n)
                                    prims.cp_async_bulk_tensor_shared_cta_global(
                                        band_smem_base,
                                        tma_c_src_desc.get_ptr(),
                                        (k_off, q_out, p_out, z_out, n_out),
                                        mbar_full,
                                        [0, 0, 0],
                                        mode=prims.TMALoadMode.IM2COL,
                                    )
                            c_in_stage_idx += 1
                            if c_in_stage_idx == num_input_c_stage:
                                c_in_stage_idx = 0
                                c_in_empty_phase_bit = c_in_empty_phase_bit ^ 1
                    tile_sched.advance_to_next_work()
                    work_tile = tile_sched.get_current_work()


_kernel.set_name_prefix("cudnn")


# ---------------------------------------------------------------------------
# Host wrapper class + compile() / verify()
# ---------------------------------------------------------------------------
#
# FpropKernel holds a ``PersistentConvSetup`` instance that derives the
# integer configuration (input attrs, mma/stage/byte sizes) and then launches
# the device ``kernel``. ``__call__`` materialises the kernel arguments from the
# setup attributes after ``_setup_attributes()``.

# ---------------------------------------------------------------------------
# Setup helpers
# ---------------------------------------------------------------------------


def _check_tensor_alignment(
    c: int,
    k: int,
    ab_dtype: Type[Numeric],
    c_dtype: Type[Numeric],
):
    """Require 16-byte packed channel rows for im2col TMA descriptors.

    C need not fill the mainloop channel tile. At each filter position both TMA
    maps zero-fill the lanes past C, so a partial final tile adds only zero
    products to the reduction.
    """

    def aligned(dtype, elements):
        return elements % (16 * 8 // dtype.width) == 0

    if not aligned(ab_dtype, c) or not aligned(c_dtype, k):
        raise testing.CantImplementError(f"C={c} and K={k} must provide 16-byte channel rows")


def _check_swizzle_size(
    m: int,
    n: int,
    mma_tiler_mn: Tuple[int, int],
    use_2cta_instrs: bool,
    preferred_cluster_shape_mn: Tuple[int, int],
    fallback_cluster_shape_mn: Tuple[int, int],
    swizzle_size: int,
    raster_along: str,
):
    """Check that swizzle_size does not exceed the cluster count in the swizzled dimension.

    :param m: GEMM M dimension (N*Z*P*Q for convolution)
    :param n: GEMM N dimension (K for convolution)
    :param mma_tiler_mn: MMA tiler shape (M, N)
    :param use_2cta_instrs: Whether 2-CTA instructions are used
    :param preferred_cluster_shape_mn: Preferred cluster shape (M, N)
    :param fallback_cluster_shape_mn: Fallback cluster shape (M, N)
    :param swizzle_size: Swizzle size to validate
    :param raster_along: Rasterization order ("m" or "n")
    """
    if swizzle_size <= 1:
        return

    cta_v = 2 if use_2cta_instrs else 1
    cta_tile_m = mma_tiler_mn[0] // cta_v
    cta_tile_n = mma_tiler_mn[1]
    m_tiles = -(-m // cta_tile_m)
    n_tiles = -(-n // cta_tile_n)

    for cs in [preferred_cluster_shape_mn, fallback_cluster_shape_mn]:
        if raster_along == "m":
            nclusters = -(-n_tiles // cs[1])
        else:
            nclusters = -(-m_tiles // cs[0])
        if nclusters < swizzle_size:
            dim_name = "N" if raster_along == "m" else "M"
            raise testing.CantImplementError(
                f"swizzle_size ({swizzle_size}) exceeds the number of "
                f"{dim_name} clusters ({nclusters}) for cluster shape "
                f"{cs}. Use a smaller swizzle_size or increase the "
                f"{dim_name} dimension."
            )


def _compute_zpq(
    dhw: Tuple[int, int, int],
    trs: Tuple[int, int, int],
    stride_dhw: Tuple[int, int, int],
    upper_padding_dhw: Tuple[int, int, int],
    lower_padding_dhw: Tuple[int, int, int],
    dilation_dhw: Tuple[int, int, int],
) -> Tuple[int, int, int]:
    """Compute output spatial dimensions Z, P, and Q with asymmetric padding."""
    D, H, W = dhw
    T, R, S = trs
    Sd, Sh, Sw = stride_dhw
    UpperPadD, UpperPadH, UpperPadW = upper_padding_dhw
    LowerPadD, LowerPadH, LowerPadW = lower_padding_dhw
    DilD, DilH, DilW = dilation_dhw
    Z = ((D + UpperPadD + LowerPadD - DilD * (T - 1) - 1) // Sd) + 1
    P = ((H + UpperPadH + LowerPadH - DilH * (R - 1) - 1) // Sh) + 1
    Q = ((W + UpperPadW + LowerPadW - DilW * (S - 1) - 1) // Sw) + 1
    return Z, P, Q


def _compute_stages(
    a_bytes_per_stage: int,
    b_bytes_per_stage: int,
    c_bytes_per_stage: int,
    smem_capacity: int,
    occupancy: int,
    num_input_c_stage: int = 0,
) -> Tuple[int, int, int, int]:
    """Compute the number of (ACC, A/B, C, input-C) stages from SMEM-capacity heuristics.

    Byte sizes per stage are passed in (computed by the caller as
    ``per_cta_M * k_tile * dtype.width // 8``); the remaining SMEM after the
    mbarrier reserve and the initial output/input C budgets is split into A/B
    stages, then leftover SMEM is folded back into extra output C stages.
    """
    # Default ACC stages
    num_acc_stage = 2

    # Default C stages (conv always uses im2col TMA store)
    num_c_stage = 2

    ab_bytes_per_stage = a_bytes_per_stage + b_bytes_per_stage
    mbar_helpers_bytes = 1024

    c_bytes = c_bytes_per_stage * (num_c_stage + num_input_c_stage)

    # Calculate A/B stages from remaining smem after reserved + initial C bytes.
    num_ab_stage = (smem_capacity // occupancy - (mbar_helpers_bytes + c_bytes)) // ab_bytes_per_stage

    # Refine epilogue stages: add leftover smem to output C.
    num_c_stage += (smem_capacity - occupancy * ab_bytes_per_stage * num_ab_stage - occupancy * (mbar_helpers_bytes + c_bytes)) // (
        occupancy * c_bytes_per_stage
    )
    return num_acc_stage, num_ab_stage, num_c_stage, num_input_c_stage


class _PersistentConvSetup:
    """Host-side config/setup for the implicit-GEMM fprop conv.

    Derives the integer configuration consumed by the device ``kernel``: input
    attributes, mma/tile shapes, SMEM byte sizes, pipeline stage counts, and
    can_implement checks.

    Convolution to GEMM mapping: M=N*Z*P*Q, N=K, K=T*R*S*C.
    A is NDHWC C-major, B is KTRSC C-major, C is NZPQK K-major.

    :note: A and B tensor must be C major; C tensor must be K major.
    :note: A and B tensor must have the same data type.
    :note: Constraints:
        - MMA tiler M must be 64/128 (use_2cta_instrs=False) or 128/256 (use_2cta_instrs=True)
        - MMA tiler N must be 32-256, step 32
        - Cluster shape M must be multiple of 2 if use_2cta_instrs=True
        - Cluster shape M/N must be positive and power of 2, total cluster size <= 16
    """

    def __init__(
        self,
        acc_dtype: Type[Numeric],
        tile_config: ConvTileConfig,
        swizzle_size: int = 1,
        raster_along: Literal["m", "n"] = "m",
    ):
        # --- base PersistentDenseGemmKernel.__init__ (split_k=1, TMA store) ---
        self.acc_dtype: Type[Numeric] = acc_dtype
        self.tile_config = tile_config
        self.use_2cta_instrs = tile_config.use_2cta_instrs
        cluster_shape_mn = tile_config.cluster_shape_mn
        # Base stores cluster_shape_mn = fallback (preferred-cluster wiring).
        self.cluster_shape_mn = cluster_shape_mn
        self.swizzle_size = swizzle_size
        self.raster_along = raster_along
        self.split_k = 1
        # K dimension is deferred in _setup_attributes
        self.mma_tiler_mn = tile_config.mma_tiler_mn
        self.mma_tiler = (*self.mma_tiler_mn, 1)
        self.arch = "sm_100"
        # CTA group (1 or 2) is selected via use_2cta_instrs at the device
        # tcgen05 call sites (prims.CTAGroup.CTA_2).
        self.occupancy = 1
        # Set specialized warp ids
        self.epilogue_warp_id = (0, 1, 2, 3)
        self.mma_warp_id = 4
        self.tma_warp_id = 5
        self.epi_load_warp_id = 6
        self.threads_per_cta = 32 * len(
            (
                self.mma_warp_id,
                self.tma_warp_id,
                *self.epilogue_warp_id,
            )
        )
        # --- preferred-cluster overrides ---
        self.preferred_cluster_shape_mn = cluster_shape_mn
        self.fallback_cluster_shape_mn = cluster_shape_mn

    def check_supported_dtypes(
        self,
        a_dtype: Type[Numeric],
        b_dtype: Type[Numeric],
        c_dtype: Type[Numeric],
    ):
        """Check if the dtypes are valid.

        :raises testing.CantImplementError: If the dtypes are invalid
        """
        # int8/uint8 (and the Int32 accumulator they require) is intentionally
        # unsupported here: the TMA descriptor builder cannot encode an int8
        # instruction descriptor yet, and no primitives GEMM kernel runs int8
        # either. Re-add the int8/uint8 AB types, the Int32 accumulator, and
        # their accumulator/C compatibility entries once the primitives infra
        # and GEMM kernels gain int8 support.
        valid_ab_dtypes = {
            cutlass.Float16,
            cutlass.BFloat16,
            cutlass.Float32,
            cutlass.Float8E4M3FN,
            cutlass.Float8E5M2,
        }
        if a_dtype not in valid_ab_dtypes or b_dtype not in valid_ab_dtypes:
            raise testing.CantImplementError(f"Unsupported AB dtype: {a_dtype} and {b_dtype}")

        if self.acc_dtype not in {cutlass.Float32, cutlass.Float16}:
            raise testing.CantImplementError(f"Unsupported accumulator dtype: {self.acc_dtype}")

        # Define compatibility mapping between accumulator type and AB type
        acc_ab_compatibility = {
            cutlass.Float32: {
                cutlass.Float16,
                cutlass.BFloat16,
                cutlass.Float32,
                cutlass.Float8E4M3FN,
                cutlass.Float8E5M2,
            },  # Float32 accumulator supports floating point AB types only
            cutlass.Float16: {
                cutlass.Float16,
                cutlass.Float8E4M3FN,
                cutlass.Float8E5M2,
            },
        }
        # Check compatibility between accumulator type and AB type
        if a_dtype not in acc_ab_compatibility[self.acc_dtype] or b_dtype not in acc_ab_compatibility[self.acc_dtype]:
            raise testing.CantImplementError(f"Unsupported AB dtype: {a_dtype} and {b_dtype} for accumulator dtype: {self.acc_dtype}")

        # Define compatibility mapping between accumulator type and C type
        acc_c_compatibility = {
            cutlass.Float32: {
                cutlass.Float32,
                cutlass.Float16,
                cutlass.BFloat16,
                cutlass.Float8E4M3FN,
                cutlass.Float8E5M2,
            },
            cutlass.Float16: {
                cutlass.BFloat16,
                cutlass.Float16,
            },
        }
        # Check compatibility between accumulator type and C type
        if c_dtype not in acc_c_compatibility[self.acc_dtype]:
            raise testing.CantImplementError(f"Unsupported C dtype: {c_dtype} for accumulator dtype: {self.acc_dtype}")

    def check_mma_tiler_and_cluster_shape(self):
        """Check if the mma tiler and cluster shape are valid.

        :raises testing.CantImplementError: If the mma tiler and cluster shape are invalid
        """
        # Skip invalid mma tile shape
        if not ((not self.use_2cta_instrs and self.mma_tiler_mn[0] in [64, 128]) or (self.use_2cta_instrs and self.mma_tiler_mn[0] in [128, 256])):
            raise testing.CantImplementError(f"Invalid mma tiler & use_2cta_instrs: {self.mma_tiler_mn}, {self.use_2cta_instrs}")
        if self.mma_tiler_mn[1] not in range(32, 257, 32):
            raise testing.CantImplementError(f"Invalid mma tiler N: {self.mma_tiler_mn[1]}")
        # Epilogue path selection (per-CTA M = mma_tiler M / atom_thr); all
        # three configurations use store_swizzled (see _select_epi_datapath):
        #   cfgA / 1cta-128 (per-CTA M==128): 32x32b LDTM, warp (4,1).
        #   cfgC (per-CTA M==64 AND 2cta):    32x32b LDTM, warp (2,2).
        #   cfgB (per-CTA M==64 AND 1cta):    16x32bx2 LDTM (half-row split), warp (4,1).
        # Skip illegal cluster shape
        if self.cluster_shape_mn[0] % (2 if self.use_2cta_instrs else 1) != 0:
            raise testing.CantImplementError(f"Invalid cluster shape M: {self.cluster_shape_mn[0]}")

        # Skip invalid cluster shape (total cluster including split_k must be <= 16)
        def is_power_of_2(x: int) -> bool:
            return x > 0 and (x & (x - 1)) == 0

        total_cluster_size = self.cluster_shape_mn[0] * self.cluster_shape_mn[1] * self.split_k
        if (
            total_cluster_size > 16
            or self.cluster_shape_mn[0] <= 0
            or self.cluster_shape_mn[1] <= 0
            or not is_power_of_2(self.cluster_shape_mn[0])
            or not is_power_of_2(self.cluster_shape_mn[1])
        ):
            raise testing.CantImplementError(f"Invalid cluster shape: {self.cluster_shape_mn} with split_k={self.split_k}")

    def _check_epilogue_tile(self, c_dtype: Type[Numeric]) -> None:
        """Require every epilogue warp band to contain whole store subtiles."""
        epi = _select_epi_datapath(self.tile_config.cta_tile_m, self.use_2cta_instrs)
        n_per_warp_band = self.tile_config.cta_tile_n // epi.warp_n_count
        if n_per_warp_band < epi.subtile_n or n_per_warp_band % epi.subtile_n:
            raise testing.CantImplementError(
                f"Tile N={self.tile_config.cta_tile_n} does not divide into {epi.warp_n_count} "
                f"epilogue band(s) of {epi.subtile_n}-column subtiles for {c_dtype}"
            )

    def _stage_counts(
        self,
        ab_dtype: Type[Numeric],
        c_dtype: Type[Numeric],
        smem_capacity: int,
        num_input_c_stage: int = 0,
    ) -> Tuple[int, int, int, int]:
        """Derive pipeline stages for this tile and dtype combination."""
        k_tile = self.tile_config.cta_tile_k(ab_dtype.width)
        m_per_cta = self.tile_config.cta_tile_m
        n_per_cta = self.tile_config.cta_tile_n // self.tile_config.cta_group
        epi = _select_epi_datapath(m_per_cta, self.use_2cta_instrs)
        a_bytes_per_stage = m_per_cta * k_tile * (ab_dtype.width // 8)
        b_bytes_per_stage = n_per_cta * k_tile * (ab_dtype.width // 8)
        c_bytes_per_stage = epi.c_tile_rows * epi.subtile_n * (c_dtype.width // 8)
        return _compute_stages(
            a_bytes_per_stage,
            b_bytes_per_stage,
            c_bytes_per_stage,
            smem_capacity,
            self.occupancy,
            num_input_c_stage=num_input_c_stage,
        )

    def can_implement(
        self,
        ncdhw: Tuple[int, int, int, int, int],
        k: int,
        ab_dtype: Type[Numeric],
        c_dtype: Type[Numeric],
        upper_padding_dhw,
        lower_padding_dhw,
        stride_dhw,
        dilation_dhw,
        filter_trs,
        has_beta: bool = False,
    ) -> bool:
        """Determine if the given tensor configuration can be implemented."""
        try:
            self.check_supported_dtypes(ab_dtype, ab_dtype, c_dtype)
            # Validate fallback cluster shape (base stores it as cluster_shape_mn)
            self.check_mma_tiler_and_cluster_shape()
            self._check_epilogue_tile(c_dtype)
            channel_tile = self.tile_config.cta_tile_k(ab_dtype.width)
            _check_tensor_alignment(ncdhw[1], k, ab_dtype, c_dtype, channel_tile)
            _num_acc_stage, num_ab_stage, num_c_stage, _num_input_c_stage = self._stage_counts(
                ab_dtype,
                c_dtype,
                cutlass.memory.get_smem_capacity_in_bytes(),
                num_input_c_stage=2 if has_beta else 0,
            )
            if num_ab_stage < 1 or num_c_stage < 1:
                raise testing.CantImplementError(
                    f"Tile {self.tile_config.name} has no viable shared-memory pipeline " f"(AB stages={num_ab_stage}, C stages={num_c_stage})"
                )
            # Compute implicit GEMM M
            z, p, q = _compute_zpq(
                ncdhw[2:],
                filter_trs,
                stride_dhw,
                upper_padding_dhw,
                lower_padding_dhw,
                dilation_dhw,
            )
            _check_swizzle_size(
                ncdhw[0] * z * p * q,
                k,
                self.mma_tiler_mn,
                self.use_2cta_instrs,
                self.preferred_cluster_shape_mn,
                self.fallback_cluster_shape_mn,
                self.swizzle_size,
                self.raster_along,
            )
        except testing.CantImplementError:
            return False
        return True

    def _setup_conv_input_attrs(self, a, b, c):
        """Validate and set input-dependent attributes.

        Sets a_dtype, b_dtype, c_dtype (layouts are fixed by the conv contract).

        :param a: Input tensor A - (N, D, H, W, C) layout
        :param b: Filter tensor B - (K, T, R, S, C) layout
        :param c: Output tensor C - (N, Z, P, Q, K) layout
        """
        self.a_dtype: Type[Numeric] = a.element_type
        self.b_dtype: Type[Numeric] = b.element_type
        self.c_dtype: Type[Numeric] = c.element_type
        # Only C major accepted
        if cutlass.const_expr(a.leading_dim != 4):
            raise RuntimeError("The layout of a is not supported")
        if cutlass.const_expr(b.leading_dim != 4):
            raise RuntimeError("The layout of b is not supported")
        if cutlass.const_expr(c.leading_dim != 4):
            raise RuntimeError("The layout of c is not supported")
        # A/B are K-major (channel-contiguous), C is K-major (row-major), fixed
        # by the conv layout contract and baked into the TMA descriptors'
        # stride_order.

        # Check if input data types are compatible with MMA instruction
        if cutlass.const_expr(self.a_dtype != self.b_dtype):
            raise TypeError(f"Type must match: {self.a_dtype} != {self.b_dtype}")

    def _setup_attributes(self, num_input_c_stage: int = 0):
        """Set up convolution-input-dependent configuration as plain integers
        (mma shapes, SMEM byte sizes, stage counts, multicast counts). The
        device kernel consumes only these scalars plus the TMA descriptors.
        """
        # Compute mma/cluster/tile shapes.
        # tcgen05 MMA K-instruction = 256 / dtype.width (FP16/BF16->16, FP8->32,
        # TF32->8).
        mma_inst_shape_k = 256 // self.a_dtype.width
        mma_inst_tile_k = self.tile_config.mma_inst_tile_k
        # atom_thr_size = number of CTAs cooperating on one MMA atom along M;
        # 2 for 2-CTA UTCMMA, else 1.
        atom_thr_size = 2 if self.use_2cta_instrs else 1
        self.mma_tiler = (
            self.mma_tiler[0],
            self.mma_tiler[1],
            (mma_inst_shape_k * mma_inst_tile_k,),
        )
        self.cta_tile_shape_mnk = (
            self.mma_tiler[0] // atom_thr_size,
            self.mma_tiler[1],
            self.mma_tiler[2],
        )

        self.smem_capacity = cutlass.memory.get_smem_capacity_in_bytes()

        # Setup A/B/C stage count in shared memory and ACC stage count in tensor memory
        self.num_acc_stage, self.num_ab_stage, self.num_c_stage, self.num_input_c_stage = self._stage_counts(
            self.a_dtype,
            self.c_dtype,
            self.smem_capacity,
            num_input_c_stage=num_input_c_stage,
        )

        # SMEM A/B/C layouts are not materialized on the host: the device
        # kernel allocates flat cutlass.Array byte buffers sized from
        # a/b/c_bytes_per_stage and expresses swizzle via the TMA
        # descriptors + Tcgen05SmemDesc.


class _FpropKernel:
    """Implicit-GEMM fprop convolution kernel (host entry point).

    Delegates configuration to a ``PersistentConvSetup`` instance, then launches
    the device ``kernel`` with a persistent tile scheduler.
    """

    def __init__(
        self,
        acc_dtype: Type[Numeric],
        tile_config: ConvTileConfig,
        swizzle_size: int = 1,
        raster_along: str = "m",
        m_tiles_per_work: int = 1,
    ):
        self._m_tiles_per_work = m_tiles_per_work
        self._setup = _PersistentConvSetup(
            acc_dtype=acc_dtype,
            tile_config=tile_config,
            swizzle_size=swizzle_size,
            raster_along=raster_along,
        )

    def can_implement(self, ncdhw, k, ab_dtype, c_dtype, *geometry) -> bool:
        return self._setup.can_implement(ncdhw, k, ab_dtype, c_dtype, *geometry)

    @cute.jit
    def __call__(
        self,
        a: cute.Tensor,
        b: cute.Tensor,
        c: cute.Tensor,
        max_active_clusters: cutlass.Constexpr[int],
        stream: cuda_driver.CUstream,
        upper_padding_dhw: Tuple[cutlass.Int32, cutlass.Int32, cutlass.Int32],
        lower_padding_dhw: Tuple[cutlass.Int32, cutlass.Int32, cutlass.Int32],
        stride_dhw: Tuple[cutlass.Int32, cutlass.Int32, cutlass.Int32],
        dilation_dhw: Tuple[cutlass.Int32, cutlass.Int32, cutlass.Int32],
        epilogue_op: cutlass.Constexpr[Callable[[Any], Any]] = lambda x: x,
        padded_plane_flags: Optional[cute.Tensor] = None,
        alpha: Optional[cutlass.Float32] = None,
        beta: Optional[cutlass.Float32] = None,
        c_input: Optional[cute.Tensor] = None,
    ) -> None:
        """Materialise kernel arguments from setup attrs and launch the device kernel.

        ``alpha`` is an optional runtime FP32 scale on the accumulator, applied
        before ``epilogue_op``. Leaving it ``None`` compiles the unscaled kernel.

        ``beta`` is an optional runtime FP32 scale on a source tensor added to
        the scaled accumulator before ``epilogue_op``:
        ``c = epilogue_op(alpha * acc + beta * source)``. The source is
        ``c_input`` (same shape, dtype and layout as ``c``) or, when that is
        ``None``, the previous contents of ``c``. Leaving ``beta`` ``None``
        compiles out the epilogue-load warp and source SMEM stages; runtime
        ``beta == 0`` skips reading the source.
        """
        p = self._setup
        # Derive the integer mma/stage/byte config.
        p._setup_conv_input_attrs(a, b, c)
        has_beta = beta is not None
        if cutlass.const_expr(not has_beta and c_input is not None):
            raise ValueError("c_input requires a runtime beta")
        if cutlass.const_expr(has_beta):
            c_src = c if cutlass.const_expr(c_input is None) else c_input
            if cutlass.const_expr(c_src.element_type is not p.c_dtype):
                raise ValueError(f"beta source dtype {c_src.element_type} must match the output dtype {p.c_dtype}")
            if cutlass.const_expr(c_src.leading_dim != 4):
                raise RuntimeError("The layout of c_input is not supported")
        num_input_c_stage = 2 if cutlass.const_expr(has_beta) else 0
        p._setup_attributes(num_input_c_stage=num_input_c_stage)
        # Reuse each B tile across four adjacent output-M tiles. Keep four
        # independent accumulators, so every output retains the original C32
        # reduction order. Five AB stages leave room for all four A tiles.
        # This schedule is qualified for the two-CTA C96/K96 BF16 geometry;
        # single-frame outputs and other geometries retain one tile per work.
        m_tiles_per_work = self._m_tiles_per_work
        num_ab_stage = p.num_ab_stage
        num_acc_stage = p.num_acc_stage
        num_c_stage = p.num_c_stage
        if cutlass.const_expr(m_tiles_per_work == 4):
            num_ab_stage = 5
            num_acc_stage = 4
            if cutlass.const_expr(num_input_c_stage > 0):
                num_c_stage = 2
        threads_per_cta = p.threads_per_cta + (32 if cutlass.const_expr(has_beta) else 0)

        # Host TMA descriptors, built directly from the raw input tensors via
        # cuda.create_tensor_map_*.
        t_filter, r_filter, s_filter = b.shape[1:4]
        upad_d, upad_h, upad_w = upper_padding_dhw
        lpad_d, lpad_h, lpad_w = lower_padding_dhw
        dil_d, dil_h, dil_w = dilation_dhw
        # Per-CTA M tile (use_2cta_instrs splits M between 2 CTAs along cluster_m).
        mma_tiler_per_cta_m = p.mma_tiler[0] // 2 if p.use_2cta_instrs else p.mma_tiler[0]
        # mma_tiler[2] is a sub-tuple (k_tile,) after _setup_attributes.
        k_tile = cute.size(p.mma_tiler, mode=[2])
        # Epilogue subtile width (K-mode of NZPQK), from the shared datapath
        # descriptor. Must match the device epilogue + the C descriptor swizzle
        # below; reading it from _select_epi_datapath (the same source the device
        # epilogue and SMEM sizing use) is what keeps channels_per_pixel and the
        # store_swizzled width in lockstep.
        subtile_n = _select_epi_datapath(mma_tiler_per_cta_m, p.use_2cta_instrs).subtile_n

        # Activation A: NDHWC raw, im2col descriptor.
        # stride_order=(4,3,2,1,0): C innermost, then W, H, D, N outermost.
        # lower/upper_corner are stride-ascending spatial dims (W, H, D).
        # Corner formula: lower = -pad_lower, upper = pad_upper -
        # (filter-1)*dilation. The window extent that the hardware walks per
        # output column is fixed by these corners, so a wrong upper drifts
        # every wrapped row by (filter-1) pixels.
        # The convenience ``*_from_view`` builder currently fixes traversal
        # strides to one. Build the activation descriptor explicitly so the
        # hardware advances adjacent output pixels by the convolution stride.
        # TMA orders the compact NDHWC view as C, W, H, D, N and takes global
        # strides in 16-byte units.
        tma_a_desc = cuda.create_tensor_map_im2col(
            global_address=a.iterator.toint(),
            dtype=p.a_dtype,
            global_dims=(a.shape[4], a.shape[3], a.shape[2], a.shape[1], a.shape[0]),
            global_strides=tuple(a.stride[i] * p.a_dtype.width // 128 for i in (3, 2, 1, 0)),
            lower_corner=[-lpad_w, -lpad_h, -lpad_d],
            upper_corner=[
                upad_w - (s_filter - 1) * dil_w,
                upad_h - (r_filter - 1) * dil_h,
                upad_d - (t_filter - 1) * dil_d,
            ],
            channels_per_pixel=k_tile,
            pixels_per_column=mma_tiler_per_cta_m,
            traversal_strides=(1, stride_dhw[2], stride_dhw[1], stride_dhw[0], 1),
            swizzle=cuda.TensorMapSwizzle.s64b if p.tile_config.cta_tile_k_bytes == 64 else cuda.TensorMapSwizzle.s128b,
        )

        # Filter B: KTRSC raw, tiled descriptor.
        # box_dims is in tensor mode order (K, T, R, S, C). The GEMM-K tile
        # stays inside one filter position, so (T,R,S) box dims are 1; lanes
        # past C, including all of a partial final tile's tail, read as zero.
        n_per_cta = p.mma_tiler[1] // 2 if p.use_2cta_instrs else p.mma_tiler[1]
        tma_b_desc = cuda.create_tensor_map_tiled_from_view(
            b,
            box_dims=(n_per_cta, 1, 1, 1, k_tile),
            stride_order=(4, 3, 2, 1, 0),
            swizzle=cuda.TensorMapSwizzle.s64b if p.tile_config.cta_tile_k_bytes == 64 else cuda.TensorMapSwizzle.s128b,
        )

        # Output C: NZPQK raw, im2col store descriptor with zero corners.
        # channels_per_pixel = subtile_n K-cols stored per TMA call. The swizzle
        # must match the per-CTA-M epilogue SMEM layout: it is derived from the
        # row byte width (subtile_n * c_dtype.width), which is why both subtile_n
        # and the swizzle come from the same source (_select_epi_datapath +
        # _c_smem_swizzle). Mismatch here vs the device store silently reads
        # transposed data, so both sides must derive from the same helper.
        c_swizzle = _to_tensor_map_swizzle(_c_smem_swizzle(p.c_dtype, subtile_n))
        tma_c_desc = cuda.create_tensor_map_im2col_from_view(
            c,
            lower_corner=[0, 0, 0],
            upper_corner=[0, 0, 0],
            channels_per_pixel=subtile_n,
            pixels_per_column=mma_tiler_per_cta_m,
            stride_order=(4, 3, 2, 1, 0),
            swizzle=c_swizzle,
        )
        if cutlass.const_expr(not has_beta):
            tma_c_src_desc = None
        elif cutlass.const_expr(c_input is None):
            tma_c_src_desc = tma_c_desc
        else:
            tma_c_src_desc = cuda.create_tensor_map_im2col_from_view(
                c_input,
                lower_corner=[0, 0, 0],
                upper_corner=[0, 0, 0],
                channels_per_pixel=subtile_n,
                pixels_per_column=mma_tiler_per_cta_m,
                stride_order=(4, 3, 2, 1, 0),
                swizzle=c_swizzle,
            )

        # Persistent tile scheduler params — integer tile counts. Implicit-GEMM
        # mapping: M = N*Z*P*Q (rows of C), N(gemm) = K (channels of C).
        # c.shape = (N, Z, P, Q, K). cta tile = cta_tile_shape_mnk[:2].
        m_total = c.shape[0] * c.shape[1] * c.shape[2] * c.shape[3]
        n_total = c.shape[4]
        cta_m = p.cta_tile_shape_mnk[0]
        cta_n = p.cta_tile_shape_mnk[1]
        m_tile_count = (m_total + cta_m - 1) // cta_m
        if cutlass.const_expr(m_tiles_per_work > 1):
            # A work item is one two-CTA group covering four M tiles. Round
            # the tail to a complete group; TMA zero-fills/drops OOB lanes.
            rows_per_work = cta_m * 2 * m_tiles_per_work
            m_tile_count = ((m_total + rows_per_work - 1) // rows_per_work) * 2
        num_ctas_mnl = (
            m_tile_count,
            (n_total + cta_n - 1) // cta_n,
            1,
        )
        cluster_shape_mnl = (*p.preferred_cluster_shape_mn, 1)
        tile_sched_params = utils.PersistentTileSchedulerParams(num_ctas_mnl, cluster_shape_mnl)
        grid = utils.StaticPersistentTileScheduler.get_grid_shape(tile_sched_params, max_active_clusters)

        # mma_inst_shape_mnk — per-MMA atomic instruction shape, used by the
        # kernel for the SMEM-desc K-block stride. tcgen05 atomic shape is
        # (mma_tiler_M, mma_tiler_N, K_inst); K_inst = 256 // dtype.width
        # (FP16/BF16->16, FP8->32, TF32->8).
        mma_inst_shape_mnk = (
            p.mma_tiler[0],
            p.mma_tiler[1],
            256 // p.a_dtype.width,
        )

        # The producer visits each selected filter/channel-tile combination.
        # Round C before multiplying by TRS: a partial channel tile is padded
        # independently at every filter position by TMA's out-of-bounds fill.
        mma_tiler_k = cute.size(p.mma_tiler, mode=[2])
        channel_tiles = (a.shape[4] + mma_tiler_k - 1) // mma_tiler_k
        # The scan evaluates the nonfinite effect of every skipped zero product.
        # It runs on every execute, including changed-weight graph replays.
        first_filter_t = 2 if cutlass.const_expr(padded_plane_flags is not None) else 0
        k_tile_cnt = (t_filter - first_filter_t) * r_filter * s_filter * channel_tiles

        # Output spatial dims for the im2col producer/epilogue coord decode.
        # c.shape = (N, Z, P, Q, K); filter_trs / padding / stride / dilation
        # come from runtime arguments and tensor metadata.
        zpq_divisors = tuple(cute.fast_divmod_create_divisor_v2(x) for x in (c.shape[1:4]))

        # Launch the kernel (argument order matches the device kernel
        # signature).
        if cutlass.const_expr(padded_plane_flags is not None):
            _scan_padded_filter_planes(b, padded_plane_flags).launch(grid=(96, 1, 1), block=(32, 1, 1), stream=stream)
        _kernel(
            tile_sched_params,
            p.mma_tiler,
            mma_inst_shape_mnk,
            k_tile_cnt,
            channel_tiles,
            m_tiles_per_work,
            first_filter_t,
            num_ab_stage,
            num_acc_stage,
            num_c_stage,
            num_input_c_stage,
            p.use_2cta_instrs,
            p.a_dtype,
            p.c_dtype,
            p.acc_dtype,
            lower_padding_dhw,
            stride_dhw,
            dilation_dhw,
            zpq_divisors,
            (r_filter, s_filter),
            tma_a_desc,
            tma_b_desc,
            tma_c_desc,
            tma_c_src_desc,
            epilogue_op,
            padded_plane_flags,
            cutlass.Int32(0),
            alpha,
            beta,
        ).launch(
            grid=grid,
            block=[threads_per_cta, 1, 1],
            cluster=(*p.preferred_cluster_shape_mn, 1),
            stream=stream,
            smem_merge_branch_allocs=True,
        )
        return


# ---------------------------------------------------------------------------
# Compile factory — required by the kernel_lint / test_kernel_compiles contract.
# ---------------------------------------------------------------------------

# Default config.
_DEFAULT_NCDHW: Tuple[int, int, int, int, int] = (1, 64, 6, 10, 10)
_DEFAULT_KTRS: Tuple[int, int, int, int] = (256, 3, 3, 3)
_DEFAULT_UPPER_PAD: Tuple[int, int, int] = (0, 0, 0)
_DEFAULT_LOWER_PAD: Tuple[int, int, int] = (0, 0, 0)
_DEFAULT_STRIDE: Tuple[int, int, int] = (1, 1, 1)
_DEFAULT_DILATION: Tuple[int, int, int] = (1, 1, 1)
_DEFAULT_DTYPE: Type[Numeric] = cutlass.BFloat16


def _dense_config_violation(tile_config: ConvTileConfig, channel_bytes: int, *, allow_c96: bool = False) -> str | None:
    """Return why a tile cannot implement dense convolution, if anything."""
    if tile_config.cta_tile_k_bytes != 128 and not (allow_c96 and tile_config.cta_tile_k_bytes == 64):
        return f"CTA K must be 128 bytes, got {tile_config.cta_tile_k_bytes}"
    if channel_bytes <= 0:
        return f"channel_bytes must be positive, got {channel_bytes}"
    # A partial final channel tile is legal; can_implement checks 16-byte rows.
    if tile_config.cta_tile_m == 64 and tile_config.cta_group == 2 and tile_config.cta_tile_n % 64:
        return f"M=64 2-CTA requires CTA N divisible by 64, got {tile_config.cta_tile_n}"
    return None


def _is_dense_selection_candidate(tile_config: ConvTileConfig, implicit_m: int, output_n: int, channel_bytes: int, *, allow_c96: bool = False) -> bool:
    """Apply dense compatibility plus the automatic-selection axes."""
    # C96 uses an exact K96/K192 output tile to avoid unused MMA columns.
    n_choices = (output_n,) if allow_c96 else ((128, 256) if output_n >= 512 else (32, 64, 128, 256))
    return (
        _dense_config_violation(tile_config, channel_bytes, allow_c96=allow_c96) is None
        and tile_config.cta_tile_k_bytes == (64 if allow_c96 and output_n == 96 else 128)
        and tile_config.cta_tile_m == 128
        and tile_config.cta_group == (2 if implicit_m > 128 else 1)
        and tile_config.cta_tile_n in n_choices
    )


@dataclass(frozen=True)
class _PaddedFrameConv:
    """Scan and convolution artifact; all mutable flags belong to the caller."""

    launch: object
    workspace_bytes: int = 96 * 4

    def __call__(self, image, weight, output, stream, upper_padding_dhw, lower_padding_dhw, stride_dhw, dilation_dhw, flags):
        self.launch(image, weight, output, stream, upper_padding_dhw, lower_padding_dhw, stride_dhw, dilation_dhw, flags)


def compile(
    ncdhw: Tuple[int, int, int, int, int] = _DEFAULT_NCDHW,
    ktrs: Tuple[int, int, int, int] = _DEFAULT_KTRS,
    upper_padding_dhw: Tuple[int, int, int] = _DEFAULT_UPPER_PAD,
    lower_padding_dhw: Tuple[int, int, int] = _DEFAULT_LOWER_PAD,
    stride_dhw: Tuple[int, int, int] = _DEFAULT_STRIDE,
    dilation_dhw: Tuple[int, int, int] = _DEFAULT_DILATION,
    epilogue: str = "identity",
    epilogue_attrs: tuple[tuple[str, float], ...] = (),
    ab_dtype: Type[Numeric] = _DEFAULT_DTYPE,
    c_dtype: Type[Numeric] = _DEFAULT_DTYPE,
    tile_config: ConvTileConfig | None = None,
):  # noqa: A001
    """Select a tile and compile a convolution artifact with runtime geometry.

    Shapes, padding, stride, and dilation select the tile but do not specialize
    the artifact. Dtypes, epilogue, resolved tile, build device, and GPU target
    define the compile-cache key. C96 additionally specializes its channel sizes,
    grouped-output schedule, and padded-plane scan. Graph geometry is validated
    by the engine.
    """
    N, C, D, H, W = ncdhw
    K, T, R, S = ktrs
    Z, P, Q = _compute_zpq((D, H, W), (T, R, S), stride_dhw, upper_padding_dhw, lower_padding_dhw, dilation_dhw)
    implicit_m = N * Z * P * Q
    implicit_k = T * R * S * C
    channel_bytes = C * ab_dtype.width // 8
    allow_c96 = ab_dtype is cutlass.BFloat16 and c_dtype is cutlass.BFloat16 and C == 96 and K in (96, 192)
    if tile_config is None:
        tile_config = _get_config(
            implicit_m,
            K,
            implicit_k,
            predicate=lambda config: _is_dense_selection_candidate(config, implicit_m, K, channel_bytes, allow_c96=allow_c96),
        )
    else:
        violation = _dense_config_violation(tile_config, channel_bytes, allow_c96=allow_c96)
        if violation is not None:
            raise ValueError(f"dense convolution config {tile_config.name} is incompatible: {violation}")

    fprop_op = _FpropKernel(cutlass.Float32, tile_config)
    if not fprop_op.can_implement(ncdhw, K, ab_dtype, c_dtype, upper_padding_dhw, lower_padding_dhw, stride_dhw, dilation_dhw, ktrs[1:]):
        raise testing.CantImplementError(
            f"Config {tile_config.name} not implementable: ncdhw={ncdhw}, ktrs={ktrs}, upper_padding_dhw={upper_padding_dhw}, "
            f"lower_padding_dhw={lower_padding_dhw}, stride_dhw={stride_dhw}, dilation_dhw={dilation_dhw}"
        )
    use_padded_plane_scan = (
        allow_c96
        and K == 96
        and D == Z == 1
        and (T, R, S) == (3, 3, 3)
        and lower_padding_dhw == (2, 1, 1)
        and upper_padding_dhw == (0, 1, 1)
        and stride_dhw == dilation_dhw == (1, 1, 1)
        and epilogue == "identity"
        and tile_config.cta_tile_m == 128
        and tile_config.cta_tile_n == 96
    )
    m_tiles_per_work = 1
    if (
        allow_c96
        and K == 96
        and Z > 1
        and tile_config.cta_tile_m == 128
        and tile_config.cta_tile_n == 96
        and tile_config.cta_tile_k_bytes == 64
        and tile_config.cta_group == 2
        and tile_config.cluster_shape_mn == (2, 1)
    ):
        m_tiles_per_work = 4
    device, gpu_arch = build_target()
    return _compile_cached(
        epilogue,
        epilogue_attrs,
        ab_dtype,
        c_dtype,
        tile_config,
        device=device,
        gpu_arch=gpu_arch,
        c96_output_channels=K if allow_c96 else 0,
        m_tiles_per_work=m_tiles_per_work,
        use_padded_plane_scan=use_padded_plane_scan,
    )


@lru_cache(maxsize=None)
def _compile_cached(
    epilogue: str,
    epilogue_attrs: tuple[tuple[str, float], ...],
    ab_dtype: Type[Numeric],
    c_dtype: Type[Numeric],
    tile_config: ConvTileConfig,
    *,
    device: int,
    gpu_arch: str,
    c96_output_channels: int = 0,
    m_tiles_per_work: int = 1,
    use_padded_plane_scan: bool = False,
):
    """Reuse runtime geometry within each device, target, and C96 schedule variant."""
    with device_context(device):
        epilogue_op = get_unary_epilogue_op(epilogue, epilogue_attrs)
        fprop_op = _FpropKernel(
            cutlass.Float32,
            tile_config,
            m_tiles_per_work=m_tiles_per_work,
        )
        cluster_size = tile_config.cluster_shape_mn[0] * tile_config.cluster_shape_mn[1]
        fake_N = cute.sym_int()
        # C need not fill the mainloop channel tile (TMA zero-fills a partial
        # final tile), so promise only the 16-byte TMA row, matching fake_K.
        # Spatial axes stay dynamic.
        fake_C = 96 if c96_output_channels else cute.sym_int(divisibility=128 // ab_dtype.width)
        fake_K = c96_output_channels or cute.sym_int(divisibility=128 // c_dtype.width)
        fake_ndhwc = (fake_N, cute.sym_int(), cute.sym_int(), cute.sym_int(), fake_C)
        fake_ktrsc = (fake_K, cute.sym_int(), cute.sym_int(), cute.sym_int(), fake_C)
        fake_nzpqk = (fake_N, cute.sym_int(), cute.sym_int(), cute.sym_int(), fake_K)

        fake_a = make_fake_compact_tensor(ab_dtype, fake_ndhwc, stride_order=(4, 3, 2, 1, 0), assumed_align=16)
        fake_b = make_fake_compact_tensor(ab_dtype, fake_ktrsc, stride_order=(4, 3, 2, 1, 0), assumed_align=16)
        fake_c = make_fake_compact_tensor(c_dtype, fake_nzpqk, stride_order=(4, 3, 2, 1, 0), assumed_align=16)
        runtime_tuple = (cutlass.Int32(0),) * 3

        max_active_clusters = utils.HardwareInfo().get_max_active_clusters(cluster_size)
        if use_padded_plane_scan:
            flags = make_fake_compact_tensor(cutlass.Int32, (96,), assumed_align=16)
            return _PaddedFrameConv(
                cute.compile(
                    fprop_op,
                    fake_a,
                    fake_b,
                    fake_c,
                    max_active_clusters,
                    make_fake_stream(),
                    runtime_tuple,
                    runtime_tuple,
                    runtime_tuple,
                    runtime_tuple,
                    epilogue_op,
                    flags,
                    options=f"--enable-tvm-ffi --gpu-arch {gpu_arch}",
                )
            )
        return cute.compile(
            fprop_op,
            fake_a,
            fake_b,
            fake_c,
            max_active_clusters,
            make_fake_stream(),
            runtime_tuple,
            runtime_tuple,
            runtime_tuple,
            runtime_tuple,
            epilogue_op,
            options=f"--enable-tvm-ffi --gpu-arch {gpu_arch}",
        )
