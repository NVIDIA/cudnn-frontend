# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
MoE Block-Scaled Grouped GEMM Backward Kernel with DSRELU Support.

Supports:
    - Static / Dynamic persistent tile scheduling (MoEPersistentTileScheduler)
    - Dense (contiguous 3-D B) / Discrete (per-expert pointer array B) weight layout
    - FP8/FP4 output quantization with row/column scale factors (SFD)
    - Optional routing-probability (prob) fusion
    - DSRELU backward epilogue: dA = acc·relu(C)·2·prob; dprob = Σ_n(relu(C)²·acc);
      optionally soft-clamped, see ``tanh_clamp_scale``
    - NONE epilogue for testing (identity, no SReLU gate)
    - Optional fused colwise RHT + NVFP4 quantization of the recomputed activation (``generate_rht_col``)

EpilogueType.NONE:
    out[m,n] = alpha · (SFA·A ★ SFB·B)[m,n] · prob[m]

EpilogueType.DSRELU (backward through scaled srelu), unclamped (``tanh_clamp_scale=None``):
    out[m,n] = alpha · acc[m,n] · relu(C[m,n]) · 2 · prob[m]
    dprob[m] += Σ_n( relu(C[m,n])² · alpha · acc[m,n] )

EpilogueType.DSRELU, soft-clamped (``tanh_clamp_scale=s``): let t = tanh(relu(C)/s), c = s·t
(the unclamped equations above are the s -> infinity limit):
    out[m,n] = alpha · acc[m,n] · c[m,n] · 2 · (1 - t[m,n]²) · prob[m]
    dprob[m] += Σ_n( c[m,n]² · alpha · acc[m,n] )

C is the forward SReLU input, and alpha · acc is the upstream gradient
from the following GEMM.
"""

from enum import Enum
from typing import Type, Tuple, Union, Optional

import cuda.bindings.driver as cuda

import cutlass
import cutlass.cute as cute
from cudnn._cutlass_helpers.warp_reduce import warp_amax_with_nan
from cudnn._cutlass_compat import LayoutEnum, SmemAllocator, TmemAllocator, get_smem_capacity_in_bytes
from cutlass.cute.nvgpu import cpasync, tcgen05
from cutlass.cute.nvgpu import OperandMajorMode
import cutlass.utils as utils
import cutlass.pipeline as pipeline
import cutlass.utils.blackwell_helpers as sm100_utils
import cutlass.utils.blockscaled_layout as blockscaled_utils
from cutlass._mlir.dialects import llvm, nvvm
from cutlass.cutlass_dsl import dsl_user_op
from cutlass.cute.typing import Float32, Int32, AddressSpace


def atomic_add_bf16x2(ptr, val_fp32_lo, val_fp32_hi, *, loc=None, ip=None):
    """Packed BF16x2 atomic reduction to global memory (same impl as dglu_dbias ref)."""
    lo_ir = val_fp32_lo.ir_value(loc=loc, ip=ip)
    hi_ir = val_fp32_hi.ir_value(loc=loc, ip=ip)
    llvm.inline_asm(
        None,
        [ptr, hi_ir, lo_ir],
        "{ .reg .b32 packed; cvt.rn.bf16x2.f32 packed, $1, $2; red.global.add.noftz.bf16x2 [$0], packed; }",
        "l,f,f",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
    )


from ..moe_persistent_scheduler import (
    MoEPersistentTileScheduler,
    MoESchedulerParams,
    MoEWorkTileInfo,
)
from ..moe_utils import (
    compute_expert_token_range,
    MoEWeightMode,
    TensormapWorkspace,
    store_tma_desc,
)
from ..moe_sched_extension import (
    DiscreteWeightScaledGemmSchedExtension,
    ContiguousAndConsistentGroupedGemmSchedExtension,
)
from ..glu_hadamard_quant.rht_utils import (
    HADAMARD_SIZE,
    hadamard_rmem_colwise_fwht_amax,
    hadamard_rmem_colwise_fwht_quant,
    load_colwise_pairs_bf16,
)
from ..moe_kernel_helpers import (
    fmax,
    tanh_clamp_unit,
    atomic_add_float32,
    atomic_max_float32,
    compute_stages,
    compute_grid,
    can_implement,
    amax_reduction_per_thread,
    epilog_gmem_copy_and_partition,
    get_dtype_rcp_limits,
    quant_sfd_row as _quant_sfd_row,
    quant_sfd_col as _quant_sfd_col,
)


@dsl_user_op
def _partial_cta_sync(barrier, *, loc=None, ip=None):
    """Synchronize the participating warps of a named barrier without an aligned-CTA promise
    (the RHT warps and the act warps reach the same barrier from different code paths)."""
    nvvm.barrier_cta_sync(
        Int32(barrier.barrier_id).ir_value(loc=loc, ip=ip),
        thread_count=Int32(barrier.num_threads).ir_value(loc=loc, ip=ip),
        aligned=False,
        loc=loc,
        ip=ip,
    )


class EpilogueType(Enum):
    NONE = 0
    DSRELU = 1


class BlockScaledMoEGroupedGemmQuantBwdKernel:
    """Block-scaled grouped GEMM backward kernel with MoE tile scheduling and DSRELU.

    Computes the backward pass through the SReLU epilogue:
        out[m,n] = alpha * acc[m,n] * relu(C[m,n]) * 2 * prob[m]   (DSRELU, tanh_clamp_scale=None)
        dprob[m] += sum_n( relu(C[m,n])^2 * alpha * acc[m,n] )      (DSRELU, tanh_clamp_scale=None)
    or, with tanh_clamp_scale=s set (t = tanh(relu(C)/s), c = s*t):
        out[m,n] = alpha * acc[m,n] * c[m,n] * 2 * (1 - t[m,n]^2) * prob[m]
        dprob[m] += sum_n( c[m,n]^2 * alpha * acc[m,n] )
    or identity (NONE epilogue):
        out[m,n] = alpha * acc[m,n] * prob[m]

    Supports both dense and discrete weight layouts, static and dynamic
    scheduling, and quantized output with row/column scale factors.

    :param sf_vec_size: Scale-factor vector size (16 or 32).
    :param acc_dtype: Accumulator data type (Float32).
    :param use_2cta_instrs: Use 2-CTA MMA instructions.
    :param mma_tiler_mn: MMA tile shape (M, N).
    :param cluster_shape_mn: Cluster shape (M, N).
    :param vectorized_f32: Use packed FP32 arithmetic.
    :param generate_sfd: Generate output scale factors.
    :param discrete_col_sfd: Use discrete column SFD layout.
    :param expert_cnt: Number of experts.
    :param weight_mode: ``MoEWeightMode.DENSE`` or ``MoEWeightMode.DISCRETE``.
    :param use_dynamic_sched: Enable dynamic tile scheduling.
    :param epilogue_type: Epilogue type (``EpilogueType.NONE`` or ``EpilogueType.DSRELU``).
    :param tanh_clamp_scale: Optional soft-clamp scale ``s``; must match the forward kernel
        that produced the saved ``C`` -- a mismatch silently produces wrong gradients (and a
        wrong regenerated fc2 input when ``generate_d_srelu`` is set). Trace-time constant;
        ``None`` (default) is bit-identical to the unclamped path.
    :param use_dsrelu_reuse: Reuse relu(C)^2 (or, when clamped, c^2) between d_srelu and dprob.
    :param deterministic: Compute ``dprob`` run-to-run bit-exactly. ``dprob`` must then carry
        one slot per N-tile so that each ``(token, tile_n)`` pair has a single writer, and the
        caller reduces over that dimension afterwards. Rationale and cost:
        docs/operations/gemm_fusions/grouped_gemm_dsrelu.md#deterministic-dprob.
    :param generate_rht_col: Fuse the colwise 16-token RHT + NVFP4 quantization of the recomputed activation (the FC2 wgrad
        operand) into the epilogue. Adds four warps (8-11, 384 threads in all) that read the BF16 activation tile the act warps
        stage in ``sD_srelu`` and write the flat per-expert FP4 data and swizzled E4M3 scales directly; they also issue the dH1
        TMA stores so the act warps never wait on them. The BF16 activation is not written. Needs ``generate_d_srelu``,
        ``mma_tiler_mn == (256, 256)``, BF16 ``d``, no ``generate_sfd`` / ``generate_dbias``.
    :param generate_rht_amax: With ``generate_rht_col``, four more warps (12-15, 512 threads) compute the exact per-expert
        post-RHT amax of the dgrad output ``d`` (the global scale of its own wgrad quantization).
    :param rht_sign_mask: 16-bit random sign mask of every RHT this kernel computes (the activation quantization and the
        ``d`` amax): bit ``i`` negates token ``i`` of each 16-token block before the Hadamard transform, the convention of
        ``rht_sign_mask`` in the GLU-Hadamard kernels and of TE's ``NVFP4Quantizer``. It must be the mask the wgrad's other
        operand was transformed with, or the wgrad is silently wrong. ``0`` (default) is the plain Hadamard transform.
    """

    FIX_PAD_SIZE = 256

    @staticmethod
    def can_implement(
        ab_dtype: Type[cutlass.Numeric],
        sf_dtype: Type[cutlass.Numeric],
        sf_vec_size: int,
        acc_dtype: Type[cutlass.Numeric],
        d_dtype: Type[cutlass.Numeric],
        use_2cta_instrs: bool,
        mma_tiler_mn: Tuple[int, int],
        cluster_shape_mn: Tuple[int, int],
        m: int,
        n: int,
        k: int,
        l: int,
        a_major: str,
        b_major: str,
        cd_major: str,
        m_aligned: int,
    ) -> bool:
        return can_implement(
            ab_dtype,
            sf_dtype,
            sf_vec_size,
            acc_dtype,
            d_dtype,
            use_2cta_instrs,
            mma_tiler_mn,
            cluster_shape_mn,
            m,
            n,
            k,
            l,
            a_major,
            b_major,
            cd_major,
            m_aligned,
            fix_pad_size=BlockScaledMoEGroupedGemmQuantBwdKernel.FIX_PAD_SIZE,
        )

    def __init__(
        self,
        sf_vec_size: int,
        acc_dtype: Type[cutlass.Numeric],
        use_2cta_instrs: bool,
        mma_tiler_mn: Tuple[int, int],
        cluster_shape_mn: Tuple[int, int],
        vectorized_f32: bool,
        generate_sfd: bool,
        discrete_col_sfd: bool,
        expert_cnt: int,
        weight_mode: MoEWeightMode = MoEWeightMode.DENSE,
        use_dynamic_sched: bool = False,
        epilogue_type: int = EpilogueType.NONE.value,
        generate_dbias: bool = False,
        generate_d_srelu: bool = False,
        use_dsrelu_reuse: bool = False,
        deterministic: bool = False,
        tanh_clamp_scale: Optional[float] = None,
        generate_rht_col: bool = False,
        generate_rht_amax: bool = False,
        rht_sign_mask: int = 0,
    ):
        mma_tile_m = mma_tiler_mn[0]
        if self.FIX_PAD_SIZE % mma_tile_m != 0:
            raise ValueError(
                f"FIX_PAD_SIZE ({self.FIX_PAD_SIZE}) must be divisible by " f"mma_tiler_mn[0] ({mma_tile_m}). " f"Supported mma_tiler_mn[0] values: 128, 256."
            )
        if expert_cnt > 1024:
            raise ValueError("Expert count > 1024 is not supported.")
        if not isinstance(weight_mode, MoEWeightMode):
            raise TypeError(f"weight_mode must be a MoEWeightMode, got {type(weight_mode)}")

        self.sf_vec_size = sf_vec_size
        self.expert_cnt = expert_cnt
        self.acc_dtype: Type[cutlass.Numeric] = acc_dtype
        self.use_2cta_instrs = use_2cta_instrs
        self.cluster_shape_mn = cluster_shape_mn
        self.mma_tiler = (*mma_tiler_mn, 1)

        self.cta_group = tcgen05.CtaGroup.TWO if use_2cta_instrs else tcgen05.CtaGroup.ONE

        self.occupancy = 1
        self.epilog_warp_id = (0, 1, 2, 3)
        self.mma_warp_id = 4
        self.tma_warp_id = 5
        self.epilog_load_tma_id = 6  # new warp: TMA-loads C subtiles into sC
        self.sched_warp_id = 7  # shifted from 6 in forward kernel
        # Fused colwise RHT + NVFP4 quantization of the recomputed activation (FC2 wgrad operand): four more
        # epilogue warps, modeled on glu_hadamard_quant's RHT-store warps. They read the BF16 activation subtile
        # the act warps stage in sD_srelu and write the flat per-expert FP4 data / swizzled scale buffers directly.
        self.generate_rht_col = generate_rht_col
        self.rht_warp_id = (8, 9, 10, 11) if generate_rht_col else ()
        # The exact post-RHT amax of the dgrad output is a second 16-token transform per subtile: four more warps own it so
        # it never lengthens the quantization warps' critical path.
        self.generate_rht_amax = generate_rht_amax
        self.amax_warp_id = (12, 13, 14, 15) if (generate_rht_col and generate_rht_amax) else ()
        if generate_rht_amax and not generate_rht_col:
            raise ValueError("generate_rht_amax requires generate_rht_col")
        if not isinstance(rht_sign_mask, int) or isinstance(rht_sign_mask, bool) or not 0 <= rht_sign_mask <= 0xFFFF:
            raise ValueError(f"rht_sign_mask must be a 16-bit integer, got {rht_sign_mask!r}")
        if rht_sign_mask and not generate_rht_col:
            raise ValueError("rht_sign_mask requires generate_rht_col")
        self.rht_sign_mask = rht_sign_mask
        if generate_rht_col:
            if tuple(mma_tiler_mn) != (256, 256):
                raise ValueError(f"generate_rht_col requires mma_tiler_mn == (256, 256), got {tuple(mma_tiler_mn)}")
            if not generate_d_srelu:
                raise ValueError("generate_rht_col needs the recomputed activation: pass generate_d_srelu=True")
            if generate_sfd or generate_dbias or discrete_col_sfd:
                raise ValueError("generate_rht_col is not combinable with MXFP8 d quantization or dbias")
        self.threads_per_warp = 32
        all_warps = [
            *self.epilog_warp_id,
            self.mma_warp_id,
            self.tma_warp_id,
            self.epilog_load_tma_id,
            self.sched_warp_id,
            *self.rht_warp_id,
            *self.amax_warp_id,
        ]
        warps_wo_sched = [
            *self.epilog_warp_id,
            self.mma_warp_id,
            self.tma_warp_id,
            self.epilog_load_tma_id,
            *self.rht_warp_id,
            *self.amax_warp_id,
        ]
        self.threads_per_cta = self.threads_per_warp * len(all_warps)
        self.threads_wo_sched = self.threads_per_warp * len(warps_wo_sched)

        self.cta_sync_barrier = pipeline.NamedBarrier(
            barrier_id=1,
            num_threads=self.threads_per_cta,
        )
        self.epilog_sync_barrier = pipeline.NamedBarrier(
            barrier_id=2,
            num_threads=32 * len(self.epilog_warp_id),
        )
        self.tmem_alloc_barrier = pipeline.NamedBarrier(
            barrier_id=3,
            num_threads=32 * len((self.mma_warp_id, *self.epilog_warp_id)),
        )
        self.sched_sync_barrier = pipeline.NamedBarrier(
            barrier_id=4,
            num_threads=self.threads_per_warp,
        )
        # Act <-> RHT / amax warps (only reached when generate_rht_col): the RHT and amax warps arrive once they have loaded a
        # subtile out of sD_srelu / sD; the act warps wait for the arrivals of the previous subtile before they write the
        # buffer of the next one (the hand-off protocol is described in front of the RHT warps' code).
        self.epilog_lockstep_barrier = pipeline.NamedBarrier(
            barrier_id=5,
            num_threads=32 * (len(self.epilog_warp_id) + len(self.rht_warp_id) + len(self.amax_warp_id)),
        )
        self.rht_group_barrier = pipeline.NamedBarrier(
            barrier_id=6,
            num_threads=32 * max(len(self.rht_warp_id), 1),
        )
        self.num_smem_capacity = get_smem_capacity_in_bytes("sm_100")
        SM100_TMEM_CAPACITY_COLUMNS = 512
        self.num_tmem_alloc_cols = SM100_TMEM_CAPACITY_COLUMNS

        self.vectorized_f32 = vectorized_f32
        self.generate_sfd = generate_sfd
        self.discrete_col_sfd = discrete_col_sfd
        self.generate_dbias = generate_dbias
        self.generate_d_srelu = generate_d_srelu
        self.use_dsrelu_reuse = use_dsrelu_reuse
        self.deterministic = deterministic
        self.dbias_cross_warp_reduce = generate_dbias

        self.weight_mode = weight_mode
        self.use_dynamic_sched = use_dynamic_sched

        self.epilogue_use_functor = False
        self.epilogue_type = epilogue_type
        # Trace-time constant; must match the forward kernel's scale (see class docstring)
        # and key the compile cache (see dsrelu/api.py).
        self.tanh_clamp_scale = float(tanh_clamp_scale) if tanh_clamp_scale is not None else None

        self.num_epilog_warps = len(self.epilog_warp_id)

    # ------------------------------------------------------------------
    # _setup_attributes
    # ------------------------------------------------------------------

    def _setup_attributes(self):
        """Configure MMA / tile / stage / SMEM layouts from GEMM inputs."""

        self.mma_inst_shape_mn = (self.mma_tiler[0], self.mma_tiler[1])
        self.mma_inst_shape_mn_sfb = (
            self.mma_inst_shape_mn[0] // (2 if self.use_2cta_instrs else 1),
            cute.round_up(self.mma_inst_shape_mn[1], 128),
        )

        tiled_mma = sm100_utils.make_blockscaled_trivial_tiled_mma(
            self.a_dtype,
            self.a_dtype,
            self.a_major_mode,
            self.b_major_mode,
            self.sf_dtype,
            self.sf_vec_size,
            self.cta_group,
            self.mma_inst_shape_mn,
        )
        tiled_mma_sfb = sm100_utils.make_blockscaled_trivial_tiled_mma(
            self.a_dtype,
            self.a_dtype,
            self.a_major_mode,
            self.b_major_mode,
            self.sf_dtype,
            self.sf_vec_size,
            cute.nvgpu.tcgen05.CtaGroup.ONE,
            self.mma_inst_shape_mn_sfb,
        )

        mma_inst_shape_k = cute.size(tiled_mma.shape_mnk, mode=[2])
        mma_inst_tile_k = 4
        self.mma_tiler = (
            self.mma_tiler[0],
            self.mma_tiler[1],
            mma_inst_shape_k * mma_inst_tile_k,
        )
        self.mma_tiler_sfb = (
            self.mma_inst_shape_mn_sfb[0],
            self.mma_inst_shape_mn_sfb[1],
            mma_inst_shape_k * mma_inst_tile_k,
        )

        self.cta_tile_shape_mnk = (
            self.mma_tiler[0] // cute.size(tiled_mma.thr_id.shape),
            self.mma_tiler[1],
            self.mma_tiler[2],
        )
        self.cta_tile_shape_mnk_sfb = (
            self.mma_tiler_sfb[0] // cute.size(tiled_mma.thr_id.shape),
            self.mma_tiler_sfb[1],
            self.mma_tiler_sfb[2],
        )

        self.mma_tiler_d = (
            self.mma_inst_shape_mn[0],
            self.mma_inst_shape_mn[1],
            mma_inst_shape_k * mma_inst_tile_k,
        )
        self.cta_tile_shape_mnk_d = (
            self.mma_tiler_d[0] // cute.size(tiled_mma.thr_id.shape),
            self.mma_tiler_d[1],
            self.mma_tiler_d[2],
        )

        self.cluster_layout_vmnk = cute.tiled_divide(
            cute.make_layout((*self.cluster_shape_mn, 1)),
            (tiled_mma.thr_id.shape,),
        )
        self.cluster_layout_sfb_vmnk = cute.tiled_divide(
            cute.make_layout((*self.cluster_shape_mn, 1)),
            (tiled_mma_sfb.thr_id.shape,),
        )

        self.num_mcast_ctas_a = cute.size(self.cluster_layout_vmnk.shape[2])
        self.num_mcast_ctas_b = cute.size(self.cluster_layout_vmnk.shape[1])
        self.is_a_mcast = self.num_mcast_ctas_a > 1
        self.is_b_mcast = self.num_mcast_ctas_b > 1

        self.epi_tile = (128, 32)

        (
            self.num_acc_stage,
            self.num_ab_stage,
            self.num_c_stage,
            self.num_d_stage,
            self.num_tile_stage,
        ) = self._compute_stages(
            tiled_mma,
            self.mma_tiler,
            self.a_dtype,
            self.b_dtype,
            self.epi_tile,
            self.c_dtype,
            self.c_layout,
            self.d_dtype,
            self.d_layout,
            self.sf_dtype,
            self.sf_vec_size,
            self.num_smem_capacity,
            self.occupancy,
            self.generate_sfd,
            self.generate_dbias,
            self.generate_d_srelu,
            self.generate_rht_col,
        )
        # One pingpong slot per epilogue subtile of a tile.
        self.num_pingpong_stage = self.cta_tile_shape_mnk[1] // cute.size(self.epi_tile[1])

        self.a_smem_layout_staged = sm100_utils.make_smem_layout_a(
            tiled_mma,
            self.mma_tiler,
            self.a_dtype,
            self.num_ab_stage,
        )
        self.b_smem_layout_staged = sm100_utils.make_smem_layout_b(
            tiled_mma,
            self.mma_tiler,
            self.b_dtype,
            self.num_ab_stage,
        )
        self.sfa_smem_layout_staged = blockscaled_utils.make_smem_layout_sfa(
            tiled_mma,
            self.mma_tiler,
            self.sf_vec_size,
            self.num_ab_stage,
        )
        self.sfb_smem_layout_staged = blockscaled_utils.make_smem_layout_sfb(
            tiled_mma,
            self.mma_tiler,
            self.sf_vec_size,
            self.num_ab_stage,
        )
        self.c_smem_layout_staged = sm100_utils.make_smem_layout_epi(
            self.c_dtype,
            self.c_layout,
            self.epi_tile,
            self.num_c_stage,
        )
        self.d_smem_layout_staged = sm100_utils.make_smem_layout_epi(
            self.d_dtype,
            self.d_layout,
            self.epi_tile,
            self.num_d_stage,
        )

        self.overlapping_accum = self.num_acc_stage == 1 and self.mma_tiler[1] == 256
        # Level 1 of the deterministic dprob fix. overlapping_accum is what reverses the
        # subtile loop, so it is the only case where a running sum sees a varying order.
        self.dprob_slot_parking = self.deterministic and self.overlapping_accum
        self.epilogue_prefetch_more = False
        self.use_fp8_ptx_cvt = True

        sf_atom_mn = 32
        self.num_sfa_tmem_cols = (self.cta_tile_shape_mnk[0] // sf_atom_mn) * mma_inst_tile_k
        self.num_sfb_tmem_cols = (self.cta_tile_shape_mnk_sfb[1] // sf_atom_mn) * mma_inst_tile_k
        self.num_sf_tmem_cols = self.num_sfa_tmem_cols + self.num_sfb_tmem_cols
        self.num_accumulator_tmem_cols = (
            self.cta_tile_shape_mnk[1] * self.num_acc_stage if not self.overlapping_accum else self.cta_tile_shape_mnk[1] * 2 - self.num_sf_tmem_cols
        )

        self.epi_tile_n_required = cute.size(self.epi_tile[1])
        self.iter_acc_early_release_in_epilogue = (self.num_sf_tmem_cols + self.epi_tile_n_required - 1) // self.epi_tile_n_required - 1

    # ------------------------------------------------------------------
    # _compute_stages
    # ------------------------------------------------------------------

    @staticmethod
    def _compute_stages(
        tiled_mma,
        mma_tiler_mnk,
        a_dtype,
        b_dtype,
        epi_tile,
        c_dtype,
        c_layout,
        d_dtype,
        d_layout,
        sf_dtype,
        sf_vec_size,
        num_smem_capacity,
        occupancy,
        generate_sfd,
        generate_dbias=False,
        generate_d_srelu=False,
        generate_rht_col=False,
    ):
        num_acc_stage = 1 if mma_tiler_mnk[1] == 256 else 2
        # Always 2 c stages for c_pipeline double-buffering
        num_c_stage = 2
        num_d_stage = 2 if (generate_sfd or generate_rht_col) else 1
        num_tile_stage = 2

        a_smem_layout_stage_one = sm100_utils.make_smem_layout_a(tiled_mma, mma_tiler_mnk, a_dtype, 1)
        b_smem_layout_staged_one = sm100_utils.make_smem_layout_b(tiled_mma, mma_tiler_mnk, b_dtype, 1)
        sfa_smem_layout_staged_one = blockscaled_utils.make_smem_layout_sfa(tiled_mma, mma_tiler_mnk, sf_vec_size, 1)
        sfb_smem_layout_staged_one = blockscaled_utils.make_smem_layout_sfb(tiled_mma, mma_tiler_mnk, sf_vec_size, 1)
        c_smem_layout_staged_one = sm100_utils.make_smem_layout_epi(c_dtype, c_layout, epi_tile, 1)
        d_smem_layout_staged_one = sm100_utils.make_smem_layout_epi(d_dtype, d_layout, epi_tile, 1)

        ab_bytes_per_stage = (
            cute.size_in_bytes(a_dtype, a_smem_layout_stage_one)
            + cute.size_in_bytes(b_dtype, b_smem_layout_staged_one)
            + cute.size_in_bytes(sf_dtype, sfa_smem_layout_staged_one)
            + cute.size_in_bytes(sf_dtype, sfb_smem_layout_staged_one)
        )
        mbar_helpers_bytes = 1024
        sinfo_bytes = 4 * 4 * num_tile_stage
        c_bytes_per_stage = cute.size_in_bytes(c_dtype, c_smem_layout_staged_one)
        c_bytes = c_bytes_per_stage * num_c_stage
        d_bytes_per_stage = cute.size_in_bytes(d_dtype, d_smem_layout_staged_one)
        d_buffer_count = 2 if generate_sfd else 1
        if generate_d_srelu:
            d_buffer_count += 1
        d_bytes = d_bytes_per_stage * num_d_stage * d_buffer_count
        amax_bytes = 4 * cute.size_in_bytes(cutlass.Float32, cute.make_layout((1,))) if d_dtype == cutlass.BFloat16 else 0
        # dBias SMEM transpose buffer: 128 M rows × epi_tile_n N cols × FP32
        # (same formula as SharedStorage.sDbias field). Must be subtracted from
        # the AB-stage budget or num_ab_stage gets over-allocated and the module
        # fails to serialize.
        dbias_bytes = 128 * cute.size(epi_tile[1]) * 4 if generate_dbias else 0

        epi_bytes = c_bytes + d_bytes + amax_bytes + dbias_bytes
        num_ab_stage = (num_smem_capacity // occupancy - (mbar_helpers_bytes + epi_bytes + sinfo_bytes)) // ab_bytes_per_stage

        return num_acc_stage, num_ab_stage, num_c_stage, num_d_stage, num_tile_stage

    # ------------------------------------------------------------------
    # Workspace helpers
    # ------------------------------------------------------------------

    def get_desc_workspace_bytes(self) -> int:
        if self.weight_mode == MoEWeightMode.DISCRETE:
            from ..moe_utils import DiscreteWeightTensormapConstructor

            return DiscreteWeightTensormapConstructor.get_workspace_size(self.expert_cnt)
        return 0

    def get_workspace_bytes(self) -> int:
        desc_workspace_bytes = self.get_desc_workspace_bytes()
        dynamic_sched_bytes = 4 if self.use_dynamic_sched else 0
        return desc_workspace_bytes + dynamic_sched_bytes

    @cute.jit
    def _get_sched_counter_ptr(self, workspace_ptr):
        counter_addr = workspace_ptr.toint() + self.get_desc_workspace_bytes()
        return cute.make_ptr(
            cutlass.Int32,
            counter_addr,
            AddressSpace.gmem,
            assumed_align=4,
        )

    # ------------------------------------------------------------------
    # helper_kernel: pre-main-kernel initialization
    # ------------------------------------------------------------------

    @cute.kernel
    def helper_kernel(
        self,
        ptrs_b: cute.Pointer,
        ptrs_sfb: cute.Pointer,
        n: Int32,
        k: Int32,
        b_stride_size: cutlass.Int64,
        b_major_mode: cutlass.Constexpr,
        workspace_ptr,
        tiled_mma_arg: cute.TiledMma,
        tiled_mma_sfb_arg: cute.TiledMma,
        b_smem_layout_arg,
        sfb_smem_layout_arg,
        cluster_layout_vmnk_shape_arg: cutlass.Constexpr,
        cluster_layout_sfb_vmnk_shape_arg: cutlass.Constexpr,
    ):
        """Pre-main-kernel initialization (discrete TMA desc + dynamic sched counter)."""
        expert_idx = cute.arch.block_idx()[0]

        if cutlass.const_expr(self.weight_mode == MoEWeightMode.DISCRETE):
            b_tma_op_arg = sm100_utils.cluster_shape_to_tma_atom_B(self.cluster_shape_mn, tiled_mma_arg.thr_id)
            sfb_tma_op_arg = sm100_utils.cluster_shape_to_tma_atom_SFB(self.cluster_shape_mn, tiled_mma_arg.thr_id)

            b_ptr_tensor = cute.make_tensor(
                cute.make_ptr(cutlass.Int64, ptrs_b.toint(), AddressSpace.gmem, assumed_align=8), cute.make_layout((self.expert_cnt,))
            )
            sfb_ptr_tensor = cute.make_tensor(
                cute.make_ptr(cutlass.Int64, ptrs_sfb.toint(), AddressSpace.gmem, assumed_align=8), cute.make_layout((self.expert_cnt,))
            )

            c1 = cutlass.Int32(1)
            c0 = cutlass.Int64(0)
            c1_64 = 1
            if cutlass.const_expr(b_major_mode == OperandMajorMode.K):
                stride_n = b_stride_size
                stride_k = c1_64
            else:
                stride_n = c1_64
                stride_k = b_stride_size

            b_ptr_val = b_ptr_tensor[expert_idx]
            b_ptr = cute.make_ptr(self.b_dtype, b_ptr_val, AddressSpace.gmem)
            b_tensor_i = cute.make_tensor(
                b_ptr,
                cute.make_layout((n, k, c1), stride=(stride_n, stride_k, c0)),
            )
            tma_atom_b, _ = cute.nvgpu.make_tiled_tma_atom_B(
                b_tma_op_arg,
                b_tensor_i,
                b_smem_layout_arg,
                self.mma_tiler,
                tiled_mma_arg,
                cluster_layout_vmnk_shape_arg,
            )
            workspace = TensormapWorkspace(workspace_ptr, ["b", "sfb"])
            store_tma_desc(tma_atom_b, workspace.get_ptr("b", expert_idx))

            sfb_ptr_val = sfb_ptr_tensor[expert_idx]
            sfb_ptr = cute.make_ptr(self.sf_dtype, sfb_ptr_val, AddressSpace.gmem)
            sfb_layout = blockscaled_utils.tile_atom_to_shape_SF((n, k, c1), self.sf_vec_size)
            sfb_tensor_i = cute.make_tensor(sfb_ptr, sfb_layout)
            tma_atom_sfb, _ = cute.nvgpu.make_tiled_tma_atom_B(
                sfb_tma_op_arg,
                sfb_tensor_i,
                sfb_smem_layout_arg,
                self.mma_tiler_sfb,
                tiled_mma_sfb_arg,
                cluster_layout_sfb_vmnk_shape_arg,
                internal_type=cutlass.Uint64,
            )
            store_tma_desc(tma_atom_sfb, workspace.get_ptr("sfb", expert_idx))

        if cutlass.const_expr(self.use_dynamic_sched):
            if expert_idx == cutlass.Int32(0):
                sched_counter = cute.make_tensor(
                    self._get_sched_counter_ptr(workspace_ptr),
                    cute.make_layout(1),
                )
                sched_counter[0] = cutlass.Int32(0)

    helper_kernel.set_name_prefix("cudnn")

    # ------------------------------------------------------------------
    # __call__
    # ------------------------------------------------------------------

    @cute.jit
    def __call__(
        self,
        a: cute.Tensor,
        b,  # Dense: cute.Tensor (N,K,L) | Discrete: cute.Pointer to int64[]
        sfb,  # Dense: cute.Tensor         | Discrete: cute.Pointer to int64[]
        n: Int32,  # Ignored for dense mode
        k: Int32,  # Ignored for dense mode
        b_stride_size: cutlass.Int64,  # Ignored for dense mode
        b_major_mode: cutlass.Constexpr,  # Ignored for dense mode
        workspace_ptr,
        c: cute.Tensor,  # INPUT: upstream gradient (forward output), shape (M,N,L)
        d: cute.Tensor,  # OUTPUT: dA gradient
        d_col: Optional[cute.Tensor],
        sfa: cute.Tensor,
        sfd_row_tensor: Optional[cute.Tensor],
        sfd_col_tensor: Optional[cute.Tensor],
        amax_tensor: Optional[cute.Tensor],
        norm_const_tensor: Optional[cute.Tensor],
        padded_offsets: cute.Tensor,
        alpha: cute.Tensor,
        prob: cute.Tensor,
        dprob: Optional[cute.Tensor],  # OUTPUT: dL/d(prob), shape (M,1,1) -- (M,grid_n,1) if deterministic, Float32
        dbias_tensor: Optional[cute.Tensor],  # OUTPUT: dL/d(bias), shape (L,N), BF16 (accumulated via atomic)
        d_srelu: Optional[cute.Tensor],  # OUTPUT: recomputed SReLU activation, shape (M,N,1)
        sfd_col_d_srelu_tensor: Optional[cute.Tensor],  # OUTPUT: column SF for d_srelu when FP8-quantized
        max_active_clusters: cutlass.Constexpr,
        stream: cuda.CUstream,
        rht_col_tensor: Optional[cute.Tensor] = None,  # OUTPUT: flat per-expert NVFP4 colwise-RHT(d_srelu), (M*N,)
        sfrht_col_tensor: Optional[cute.Tensor] = None,  # OUTPUT: flat per-expert swizzled E4M3 block scales, (M*N/16,)
        rht_norm_const_tensor: Optional[cute.Tensor] = None,  # INPUT: f32 global encode scale 2688/post-RHT-amax per expert, (L,)
        rht_amax_tensor: Optional[cute.Tensor] = None,  # OUTPUT: (L, 1) f32 per-expert post-RHT amax of the dgrad output d
    ):
        """Execute the backward GEMM.

        Dense mode: ``b`` and ``sfb`` are 3-D cute.Tensor (N, K, L).
        Discrete mode: ``b`` and ``sfb`` are cute.Pointer to device int64[]
        arrays of per-expert base addresses.

        ``c`` is the upstream gradient tensor (same shape as forward output D),
        loaded G2S by the specialized epilog_load_tma warp and consumed by epilog warps.

        ``dprob`` (optional) receives per-token routing probability gradients,
        accumulated via atomic FP32 add.
        """
        self.a_dtype: Type[cutlass.Numeric] = a.element_type
        self.b_dtype: Type[cutlass.Numeric] = a.element_type
        self.c_dtype: Type[cutlass.Numeric] = c.element_type
        self.d_dtype: Type[cutlass.Numeric] = d.element_type
        self.sf_dtype: Type[cutlass.Numeric] = sfa.element_type
        self.a_major_mode = LayoutEnum.from_tensor(a).mma_major_mode()
        self.c_layout = LayoutEnum.from_tensor(c)
        self.d_layout = LayoutEnum.from_tensor(d)

        if cutlass.const_expr(self.weight_mode == MoEWeightMode.DENSE):
            self.b_major_mode = LayoutEnum.from_tensor(b).mma_major_mode()
        else:
            self.b_major_mode = b_major_mode

        if cutlass.const_expr(self.a_dtype != self.b_dtype):
            raise TypeError(f"A/B dtype must match: {self.a_dtype} != {self.b_dtype}")

        self._setup_attributes()

        # ---- SFA layout ----
        sfa_layout = blockscaled_utils.tile_atom_to_shape_SF(a.shape, self.sf_vec_size)
        sfa = cute.make_tensor(sfa.iterator, sfa_layout)

        # ---- B / SFB setup (mode-dependent) ----
        b_from_call_arg = b
        sfb_from_call_arg = sfb
        if cutlass.const_expr(self.weight_mode == MoEWeightMode.DENSE):
            sfb_layout = blockscaled_utils.tile_atom_to_shape_SF(b.shape, self.sf_vec_size)
            sfb = cute.make_tensor(sfb.iterator, sfb_layout)
        else:
            c1 = cutlass.Int32(1)
            c0 = cutlass.Int64(0)
            c1_64 = 1
            if cutlass.const_expr(b_major_mode == OperandMajorMode.K):
                b_template_stride = (b_stride_size, c1_64, c0)
            else:
                b_template_stride = (c1_64, b_stride_size, c0)
            b_template_layout = cute.make_layout((n, k, c1), stride=b_template_stride)
            b_ptr_typed = cute.make_ptr(self.b_dtype, b.toint(), AddressSpace.gmem, assumed_align=16)
            b = cute.make_tensor(b_ptr_typed, b_template_layout)

            sfb_ptr_typed = cute.make_ptr(self.sf_dtype, sfb.toint(), AddressSpace.gmem, assumed_align=16)
            sfb_layout = blockscaled_utils.tile_atom_to_shape_SF((n, k, c1), self.sf_vec_size)
            sfb = cute.make_tensor(sfb_ptr_typed, sfb_layout)

        # ---- SFD setup ----
        self.generate_sfd = sfd_row_tensor is not None and norm_const_tensor is not None
        if cutlass.const_expr(self.generate_sfd == False):
            self.discrete_col_sfd = False
        if cutlass.const_expr(self.generate_sfd):
            sfd_row_layout = blockscaled_utils.tile_atom_to_shape_SF(d.shape, self.sf_vec_size)
            sfd_row_tensor = cute.make_tensor(sfd_row_tensor.iterator, sfd_row_layout)
            sfd_col_layout = cute.tile_to_shape(
                blockscaled_utils.BlockScaledBasicChunk(self.sf_vec_size, OperandMajorMode.MN).layout,
                d.shape,
                (1, 2, 3),
            )
            if cutlass.const_expr(self.discrete_col_sfd):
                sfd_col_layout = sfd_row_layout
            sfd_col_tensor = cute.make_tensor(sfd_col_tensor.iterator, sfd_col_layout)
            if cutlass.const_expr(self.generate_d_srelu and sfd_col_d_srelu_tensor is not None):
                sfd_col_d_srelu_tensor = cute.make_tensor(sfd_col_d_srelu_tensor.iterator, sfd_col_layout)

        # gmem store of the recomputed activation (it may also only be staged to smem for the RHT warps)
        self.store_d_srelu = d_srelu is not None
        if cutlass.const_expr(self.generate_rht_col and self.store_d_srelu):
            raise ValueError("generate_rht_col replaces the BF16 activation store: pass d_srelu=None")
        if cutlass.const_expr(self.generate_rht_col):
            if cutlass.const_expr(rht_col_tensor is None or sfrht_col_tensor is None or rht_norm_const_tensor is None):
                raise ValueError("generate_rht_col needs rht_col_tensor, sfrht_col_tensor and rht_norm_const_tensor")
            if cutlass.const_expr(rht_col_tensor.element_type != cutlass.Float4E2M1FN):
                raise ValueError("rht_col_tensor must be Float4E2M1FN")
            if cutlass.const_expr(sfrht_col_tensor.element_type != cutlass.Float8E4M3FN):
                raise ValueError("sfrht_col_tensor must be Float8E4M3FN")
        elif cutlass.const_expr(rht_col_tensor is not None or sfrht_col_tensor is not None or rht_norm_const_tensor is not None):
            raise ValueError("rht_col_tensor / sfrht_col_tensor / rht_norm_const_tensor require generate_rht_col")
        if cutlass.const_expr((rht_amax_tensor is not None) != self.generate_rht_amax):
            raise ValueError("rht_amax_tensor must be passed exactly when the kernel was built with generate_rht_amax")

        self.generate_amax = amax_tensor is not None
        # self.generate_dbias was set in __init__ (needed at _compute_stages time);
        # assert consistency with the dbias_tensor passed here.
        assert self.generate_dbias == (dbias_tensor is not None), "dbias_tensor presence must match generate_dbias set at construction"

        # ---- TMA atoms ----
        tiled_mma = sm100_utils.make_blockscaled_trivial_tiled_mma(
            self.a_dtype,
            self.a_dtype,
            self.a_major_mode,
            self.b_major_mode,
            self.sf_dtype,
            self.sf_vec_size,
            self.cta_group,
            self.mma_inst_shape_mn,
        )
        tiled_mma_sfb = sm100_utils.make_blockscaled_trivial_tiled_mma(
            self.a_dtype,
            self.a_dtype,
            self.a_major_mode,
            self.b_major_mode,
            self.sf_dtype,
            self.sf_vec_size,
            cute.nvgpu.tcgen05.CtaGroup.ONE,
            self.mma_inst_shape_mn_sfb,
        )
        atom_thr_size = cute.size(tiled_mma.thr_id.shape)

        a_op = sm100_utils.cluster_shape_to_tma_atom_A(self.cluster_shape_mn, tiled_mma.thr_id)
        a_smem_layout = cute.slice_(self.a_smem_layout_staged, (None, None, None, 0))
        tma_atom_a, tma_tensor_a = cute.nvgpu.make_tiled_tma_atom_A(
            a_op,
            a,
            a_smem_layout,
            self.mma_tiler,
            tiled_mma,
            self.cluster_layout_vmnk.shape,
        )

        b_op = sm100_utils.cluster_shape_to_tma_atom_B(self.cluster_shape_mn, tiled_mma.thr_id)
        b_smem_layout = cute.slice_(self.b_smem_layout_staged, (None, None, None, 0))
        tma_atom_b, tma_tensor_b = cute.nvgpu.make_tiled_tma_atom_B(
            b_op,
            b,
            b_smem_layout,
            self.mma_tiler,
            tiled_mma,
            self.cluster_layout_vmnk.shape,
        )

        sfa_op = sm100_utils.cluster_shape_to_tma_atom_A(self.cluster_shape_mn, tiled_mma.thr_id)
        sfa_smem_layout = cute.slice_(self.sfa_smem_layout_staged, (None, None, None, 0))
        tma_atom_sfa, tma_tensor_sfa = cute.nvgpu.make_tiled_tma_atom_A(
            sfa_op,
            sfa,
            sfa_smem_layout,
            self.mma_tiler,
            tiled_mma,
            self.cluster_layout_vmnk.shape,
            internal_type=cutlass.Int16,
        )

        sfb_op = sm100_utils.cluster_shape_to_tma_atom_SFB(self.cluster_shape_mn, tiled_mma.thr_id)
        sfb_smem_layout = cute.slice_(self.sfb_smem_layout_staged, (None, None, None, 0))
        tma_atom_sfb, tma_tensor_sfb = cute.nvgpu.make_tiled_tma_atom_B(
            sfb_op,
            sfb,
            sfb_smem_layout,
            self.mma_tiler_sfb,
            tiled_mma_sfb,
            self.cluster_layout_sfb_vmnk.shape,
            internal_type=cutlass.Uint64,
        )

        if cutlass.const_expr(self.cta_tile_shape_mnk[1] == 192):
            x = tma_tensor_sfb.stride[0][1]
            y = cute.ceil_div(tma_tensor_sfb.shape[0][1], 4)
            new_shape = (
                (tma_tensor_sfb.shape[0][0], ((2, 2), y)),
                tma_tensor_sfb.shape[1],
                tma_tensor_sfb.shape[2],
            )
            x_times_3 = 3 * x
            new_stride = (
                (tma_tensor_sfb.stride[0][0], ((x, x), x_times_3)),
                tma_tensor_sfb.stride[1],
                tma_tensor_sfb.stride[2],
            )
            tma_tensor_sfb_new_layout = cute.make_layout(new_shape, stride=new_stride)
            tma_tensor_sfb = cute.make_tensor(tma_tensor_sfb.iterator, tma_tensor_sfb_new_layout)

        a_copy_size = cute.size_in_bytes(self.a_dtype, a_smem_layout)
        b_copy_size = cute.size_in_bytes(self.b_dtype, b_smem_layout)
        sfa_copy_size = cute.size_in_bytes(self.sf_dtype, sfa_smem_layout)
        sfb_copy_size = cute.size_in_bytes(self.sf_dtype, sfb_smem_layout)
        self.num_tma_load_bytes = (a_copy_size + b_copy_size + sfa_copy_size + sfb_copy_size) * atom_thr_size

        # C is an INPUT (upstream gradient): use G2S TMA atom
        c_smem_layout = cute.slice_(self.c_smem_layout_staged, (None, None, 0))
        self.tma_c_load_bytes = cute.size_in_bytes(self.c_dtype, c_smem_layout)
        tma_atom_c, tma_tensor_c = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(),
            c,
            c_smem_layout,
            self.epi_tile,
        )

        # D is the output (dA gradient): S2G TMA atom
        d_smem_layout = cute.slice_(self.d_smem_layout_staged, (None, None, 0))
        tma_atom_d, tma_tensor_d = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileS2GOp(),
            d,
            d_smem_layout,
            self.epi_tile,
        )
        tma_atom_d_col, tma_tensor_d_col = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileS2GOp(),
            d_col,
            d_smem_layout,
            self.epi_tile,
        )
        tma_atom_d_srelu = None
        tma_tensor_d_srelu = None
        if cutlass.const_expr(self.store_d_srelu):
            tma_atom_d_srelu, tma_tensor_d_srelu = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileS2GOp(),
                d_srelu,
                d_smem_layout,
                self.epi_tile,
            )

        # ---- Helper kernel ----
        _need_helper = cutlass.const_expr(self.weight_mode == MoEWeightMode.DISCRETE or self.use_dynamic_sched)
        if cutlass.const_expr(_need_helper):
            _helper_grid_x = self.expert_cnt if cutlass.const_expr(self.weight_mode == MoEWeightMode.DISCRETE) else 1
            _helper_args = (
                b_from_call_arg if cutlass.const_expr(self.weight_mode == MoEWeightMode.DISCRETE) else cute.make_ptr(cutlass.Int64, 0, AddressSpace.gmem),
                sfb_from_call_arg if cutlass.const_expr(self.weight_mode == MoEWeightMode.DISCRETE) else cute.make_ptr(cutlass.Int64, 0, AddressSpace.gmem),
                n if cutlass.const_expr(self.weight_mode == MoEWeightMode.DISCRETE) else cutlass.Int32(0),
                k if cutlass.const_expr(self.weight_mode == MoEWeightMode.DISCRETE) else cutlass.Int32(0),
                b_stride_size if cutlass.const_expr(self.weight_mode == MoEWeightMode.DISCRETE) else cutlass.Int64(0),
                b_major_mode if cutlass.const_expr(self.weight_mode == MoEWeightMode.DISCRETE) else self.b_major_mode,
                workspace_ptr,
                tiled_mma,
                tiled_mma_sfb,
                b_smem_layout,
                sfb_smem_layout,
                self.cluster_layout_vmnk.shape,
                self.cluster_layout_sfb_vmnk.shape,
            )
            self.helper_kernel(*_helper_args).launch(
                grid=(_helper_grid_x, 1, 1),
                block=(1, 1, 1),
                stream=stream,
                min_blocks_per_mp=1,
            )

        # ---- Grid computation via MoE scheduler ----
        if cutlass.const_expr(self.weight_mode == MoEWeightMode.DENSE):
            b_n, b_k, b_l = cute.shape(b)
            sched_expert_shape = (self.expert_cnt, b_n, b_k)
        else:
            sched_expert_shape = (self.expert_cnt, n, k)

        sched_params = MoESchedulerParams(
            scenario="2Dx3D",
            expert_shape=sched_expert_shape,
            cta_tile_shape_mnk=self.cta_tile_shape_mnk,
            cluster_shape_mn=self.cluster_shape_mn,
            use_dynamic_sched=self.use_dynamic_sched,
        )
        self.sched_params, grid = compute_grid(sched_params, max_active_clusters, self.use_2cta_instrs)

        self.buffer_align_bytes = 1024

        # ---- Shared storage ----
        sD_col_size = cute.cosize(self.d_smem_layout_staged.outer) if self.generate_sfd else 0
        sD_srelu_size = cute.cosize(self.d_smem_layout_staged.outer) if self.generate_d_srelu else 0
        SchedulerStorage = MoEPersistentTileScheduler.make_storage_struct(self.num_tile_stage, self.use_dynamic_sched)

        @cute.struct
        class SharedStorage:
            ab_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_ab_stage * 2]
            acc_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_acc_stage * 2]
            c_full_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_c_stage * 2]
            if cutlass.const_expr(self.generate_rht_col):
                pingpong_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_pingpong_stage * 2]
            scheduler: SchedulerStorage
            tmem_dealloc_mbar_ptr: cutlass.Int64
            tmem_holding_buf: cutlass.Int32
            # sC: staging buffer for loading C (upstream gradient) from global memory
            sC: cute.struct.Align[
                cute.struct.MemRange[self.c_dtype, cute.cosize(self.c_smem_layout_staged.outer)],
                self.buffer_align_bytes,
            ]
            sD: cute.struct.Align[
                cute.struct.MemRange[self.d_dtype, cute.cosize(self.d_smem_layout_staged.outer)],
                self.buffer_align_bytes,
            ]
            sD_col: cute.struct.Align[
                cute.struct.MemRange[self.d_dtype, sD_col_size],
                self.buffer_align_bytes,
            ]
            sD_srelu: cute.struct.Align[
                cute.struct.MemRange[self.d_dtype, sD_srelu_size],
                self.buffer_align_bytes,
            ]
            sA: cute.struct.Align[
                cute.struct.MemRange[self.a_dtype, cute.cosize(self.a_smem_layout_staged.outer)],
                self.buffer_align_bytes,
            ]
            sB: cute.struct.Align[
                cute.struct.MemRange[self.b_dtype, cute.cosize(self.b_smem_layout_staged.outer)],
                self.buffer_align_bytes,
            ]
            sSFA: cute.struct.Align[
                cute.struct.MemRange[self.sf_dtype, cute.cosize(self.sfa_smem_layout_staged)],
                self.buffer_align_bytes,
            ]
            sSFB: cute.struct.Align[
                cute.struct.MemRange[self.sf_dtype, cute.cosize(self.sfb_smem_layout_staged)],
                self.buffer_align_bytes,
            ]
            sAmax: cute.struct.Align[
                cute.struct.MemRange[cutlass.Float32, self.num_epilog_warps],
                4,
            ]
            # dBias SMEM transpose buffer: 128 × epi_tile_n FP32 (single-vec dA, vs
            # reference's 128 × epi_tile_n × 2 that held both d1+d2 for DGLU).
            sDbias: cute.struct.Align[
                cute.struct.MemRange[
                    cutlass.Float32,
                    128 * self.epi_tile[1] if self.generate_dbias else 1,
                ],
                128 if self.generate_dbias else 4,
            ]

        self.shared_storage = SharedStorage

        # ---- Launch ----
        self.kernel(
            tiled_mma,
            tiled_mma_sfb,
            tma_atom_a,
            tma_tensor_a,
            tma_atom_b,
            tma_tensor_b,
            tma_atom_sfa,
            tma_tensor_sfa,
            tma_atom_sfb,
            tma_tensor_sfb,
            tma_atom_c,
            tma_tensor_c,
            tma_atom_d,
            tma_tensor_d,
            tma_atom_d_col,
            tma_tensor_d_col,
            tma_atom_d_srelu,
            tma_tensor_d_srelu,
            sfd_row_tensor,
            sfd_col_tensor,
            sfd_col_d_srelu_tensor,
            norm_const_tensor,
            amax_tensor,
            padded_offsets,
            alpha,
            prob,
            dprob,
            dbias_tensor,
            workspace_ptr,
            self.cluster_layout_vmnk,
            self.cluster_layout_sfb_vmnk,
            self.a_smem_layout_staged,
            self.b_smem_layout_staged,
            self.sfa_smem_layout_staged,
            self.sfb_smem_layout_staged,
            self.c_smem_layout_staged,
            self.d_smem_layout_staged,
            self.epi_tile,
            self.sched_params,
            rht_col_tensor,
            sfrht_col_tensor,
            rht_norm_const_tensor,
            rht_amax_tensor,
        ).launch(
            grid=grid,
            block=[self.threads_per_cta, 1, 1],
            cluster=(*self.cluster_shape_mn, 1),
            max_number_threads=[self.threads_per_cta, 1, 1],
            smem=self.shared_storage.size_in_bytes(),
            stream=stream,
            min_blocks_per_mp=1,
        )
        return

    # ------------------------------------------------------------------
    # Helper methods
    # ------------------------------------------------------------------

    def mainloop_s2t_copy_and_partition(self, sSF, tSF):
        tCsSF_compact = cute.filter_zeros(sSF)
        tCtSF_compact = cute.filter_zeros(tSF)
        copy_atom_s2t = cute.make_copy_atom(tcgen05.Cp4x32x128bOp(self.cta_group), self.sf_dtype)
        tiled_copy_s2t = tcgen05.make_s2t_copy(copy_atom_s2t, tCtSF_compact)
        thr_copy_s2t = tiled_copy_s2t.get_slice(0)
        tCsSF_compact_s2t_ = thr_copy_s2t.partition_S(tCsSF_compact)
        tCsSF_compact_s2t = tcgen05.get_s2t_smem_desc_tensor(tiled_copy_s2t, tCsSF_compact_s2t_)
        tCtSF_compact_s2t = thr_copy_s2t.partition_D(tCtSF_compact)
        return tiled_copy_s2t, tCsSF_compact_s2t, tCtSF_compact_s2t

    @cute.jit
    def amax_reduction_per_warp_and_cta(self, amax_fp32, warp_idx, amax_smem, amax_gmem):
        warp_amax = warp_amax_with_nan(amax_fp32)
        if cute.arch.lane_idx() == 0:
            amax_smem[warp_idx] = cutlass.Float32(warp_amax)
        self.epilog_sync_barrier.arrive_and_wait()
        if warp_idx == self.epilog_warp_id[0] and cute.arch.lane_idx() == 0:
            block_amax = cutlass.Float32(0.0)
            for i in cutlass.range(self.num_epilog_warps):
                warp_amax_val = amax_smem[i]
                block_amax = cute.arch.fmax(block_amax, warp_amax_val)
            _ = atomic_max_float32(ptr=amax_gmem, value=block_amax)

    @cute.jit
    def dbias_reduction(
        self,
        dA_vec,
        warp_idx,
        sDbias,
        dbias_gmem_2d,
        n_base,
        dbias_n_total,
        dbias_row_idx,
    ) -> None:
        """Sum dA across M within this subtile and atomic-add to dbias[dbias_row_idx, n].

        ``dbias_row_idx`` is the expert normally, or -- under ``deterministic`` -- this CTA's
        absolute M-block, which gives every ``(M-block, n)`` pair a single writer so the caller
        can reduce per expert in a fixed order afterwards. Only the row differs: the slots stay
        bf16, so both modes issue the same packed store. Determinism comes from the single writer
        and the fixed-order reduction, not from a wider accumulator.

        Adapted from moe_blockscaled_grouped_gemm_dglu_dbias.py's dbias_reduction,
        which handled two interleaved vectors (d1, d2). Here we have a single
        vector dA, so 16 lanes handle the 32 N columns (2 cols each via bf16x2).
        Lanes 16-31 remain idle in the atomic phase but still contribute to the
        SMEM write below.

        SMEM layout: sDbias[n, lane_idx, warp_local] with shape (epi_n, 32, num_warps),
        holding fp32 values. Each thread writes its dA_vec (epi_n values) at its
        (lane, warp) slot — M is spread across (lane_idx × num_warps).
        """
        epi_n = self.epi_tile[1]
        lane_idx = cute.arch.lane_idx()
        warp_local = warp_idx - self.epilog_warp_id[0]

        for n in cutlass.range(epi_n, unroll_full=True):
            sDbias[(n, lane_idx, warp_local)] = dA_vec[n]

        self.epilog_sync_barrier.arrive_and_wait()

        # 16 active lanes, each handles 2 consecutive N columns (col_a, col_b)
        # → 16 lanes × 2 cols = 32 cols = epi_n.
        col_a = 2 * lane_idx if lane_idx < 16 else 0
        col_b = col_a + 1

        copy_128bit_atom = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), cutlass.Float32, num_bits_per_copy=128)
        # Each warp owns a contiguous slice of sDbias of size epi_n * 32
        warp_base_ptr = sDbias.iterator + warp_local * epi_n * 32
        swizzle_a = ((col_a >> 1) & 0x7) << 2
        swizzle_b = ((col_b >> 1) & 0x7) << 2

        sum_a = cutlass.Float32(0.0)
        sum_b = cutlass.Float32(0.0)
        rDst_a = cute.make_rmem_tensor(cute.make_layout((4,)), cutlass.Float32)
        rDst_b = cute.make_rmem_tensor(cute.make_layout((4,)), cutlass.Float32)
        # 8 groups × 4 M = 32 M rows per warp
        for g in cutlass.range(8, unroll_full=True):
            m_base = g * 4
            sw_offset_a = col_a * 32 + (m_base ^ swizzle_a)
            sSrc_a = cute.make_tensor(warp_base_ptr + sw_offset_a, cute.make_layout((4,)))
            cute.copy_atom_call(copy_128bit_atom, sSrc_a, rDst_a)

            sw_offset_b = col_b * 32 + (m_base ^ swizzle_b)
            sSrc_b = cute.make_tensor(warp_base_ptr + sw_offset_b, cute.make_layout((4,)))
            cute.copy_atom_call(copy_128bit_atom, sSrc_b, rDst_b)

            for i in cutlass.range(4, unroll_full=True):
                sum_a = sum_a + rDst_a[i]
                sum_b = sum_b + rDst_b[i]

        n_offset = n_base + 2 * lane_idx  # lanes 0..15 cover N offsets 0,2,...,30

        if cutlass.const_expr(self.dbias_cross_warp_reduce):
            # Cross-warp reduction: each warp writes its partial (sum_a, sum_b) to
            # a per-warp slot in SMEM, then warp 0 sums across all warps.
            reduce_base = sDbias.iterator
            copy_64bit_atom = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), cutlass.Float32, num_bits_per_copy=64)

            self.epilog_sync_barrier.arrive_and_wait()
            if lane_idx < 16:
                rSrc_partial = cute.make_rmem_tensor(cute.make_layout((2,)), cutlass.Float32)
                rSrc_partial[0] = sum_a
                rSrc_partial[1] = sum_b
                sDst_partial = cute.make_tensor(reduce_base + warp_local * 32 + lane_idx * 2, cute.make_layout((2,)))
                cute.copy_atom_call(copy_64bit_atom, rSrc_partial, sDst_partial)
            self.epilog_sync_barrier.arrive_and_wait()

            if warp_idx == self.epilog_warp_id[0] and lane_idx < 16:
                cta_sum_a = cutlass.Float32(0.0)
                cta_sum_b = cutlass.Float32(0.0)
                rDst_w = cute.make_rmem_tensor(cute.make_layout((2,)), cutlass.Float32)
                for w in cutlass.range(self.num_epilog_warps):
                    sSrc_w = cute.make_tensor(reduce_base + w * 32 + lane_idx * 2, cute.make_layout((2,)))
                    cute.copy_atom_call(copy_64bit_atom, sSrc_w, rDst_w)
                    cta_sum_a = cta_sum_a + rDst_w[0]
                    cta_sum_b = cta_sum_b + rDst_w[1]
                if n_offset < dbias_n_total:
                    atomic_add_bf16x2(dbias_gmem_2d[(dbias_row_idx, n_offset, None)].iterator.llvm_ptr, cta_sum_a, cta_sum_b)
        else:
            if lane_idx < 16 and n_offset < dbias_n_total:
                atomic_add_bf16x2(dbias_gmem_2d[(dbias_row_idx, n_offset, None)].iterator.llvm_ptr, sum_a, sum_b)

    @cute.jit
    def quant_sfd_row(self, tile_idx, tiled_copy_r2s, src, pvscale, norm_const, rcp_limit, tRSrD):
        _quant_sfd_row(
            tile_idx,
            tiled_copy_r2s,
            src,
            pvscale,
            norm_const,
            rcp_limit,
            tRSrD,
            self.sf_vec_size,
            self.vectorized_f32,
            self.sf_dtype,
            self.d_dtype,
            self.use_fp8_ptx_cvt,
        )

    @cute.jit
    def quant_sfd_col(self, tile_idx, tiled_copy_r2s, src, pvscale, norm_const, rcp_limit, tRSrD):
        _quant_sfd_col(
            tile_idx,
            tiled_copy_r2s,
            src,
            pvscale,
            norm_const,
            rcp_limit,
            tRSrD,
            self.sf_vec_size,
            self.sf_dtype,
            self.d_dtype,
            self.use_fp8_ptx_cvt,
        )

    @cute.jit
    def compute_srelu(self, tRelu, mProb):
        tComputeSrelu = cute.make_rmem_tensor(tRelu.shape, self.acc_dtype)
        if cutlass.const_expr(self.vectorized_f32):
            for i in cutlass.range_constexpr(0, cute.size(tComputeSrelu), 2):
                tComputeSrelu[i], tComputeSrelu[i + 1] = cute.arch.mul_packed_f32x2(
                    (tRelu[i], tRelu[i + 1]),
                    (tRelu[i], tRelu[i + 1]),
                    rnd="rn",
                    ftz=False,
                )
                tComputeSrelu[i], tComputeSrelu[i + 1] = cute.arch.mul_packed_f32x2(
                    (tComputeSrelu[i], tComputeSrelu[i + 1]),
                    (cutlass.Float32(mProb), cutlass.Float32(mProb)),
                    rnd="rn",
                    ftz=False,
                )
        else:
            for i in cutlass.range_constexpr(cute.size(tComputeSrelu)):
                tComputeSrelu[i] = tRelu[i] * tRelu[i] * cutlass.Float32(mProb)
        return tComputeSrelu

    @cute.jit
    def compute_relu2(self, tTR_rAcc, tRelu):
        tRelu2 = cute.make_rmem_tensor(tRelu.shape, self.acc_dtype)
        if cutlass.const_expr(self.vectorized_f32):
            for i in cutlass.range_constexpr(0, cute.size(tTR_rAcc), 2):
                tRelu2[i], tRelu2[i + 1] = cute.arch.mul_packed_f32x2(
                    (tRelu[i], tRelu[i + 1]),
                    (tRelu[i], tRelu[i + 1]),
                    rnd="rn",
                    ftz=False,
                )
        else:
            for i in cutlass.range_constexpr(cute.size(tTR_rAcc)):
                tRelu2[i] = tRelu[i] * tRelu[i]
        return tRelu2

    @cute.jit
    def compute_dprob_from_relu2(self, tTR_rAcc, acc_vec, tRelu2):
        dprob_val = cutlass.Float32(0.0)
        if cutlass.const_expr(self.vectorized_f32):
            for i in cutlass.range_constexpr(0, cute.size(tTR_rAcc), 2):
                dprob_lo, dprob_hi = cute.arch.mul_packed_f32x2(
                    (tRelu2[i], tRelu2[i + 1]),
                    (acc_vec[i], acc_vec[i + 1]),
                    rnd="rn",
                    ftz=False,
                )
                dprob_val += dprob_lo + dprob_hi
        else:
            for i in cutlass.range_constexpr(cute.size(tTR_rAcc)):
                dprob_val += tRelu2[i] * acc_vec[i]
        return dprob_val

    @cute.jit
    def scale_srelu_from_relu2(self, tTR_rAcc, tRelu2, mProb):
        if cutlass.const_expr(self.vectorized_f32):
            for i in cutlass.range_constexpr(0, cute.size(tTR_rAcc), 2):
                tRelu2[i], tRelu2[i + 1] = cute.arch.mul_packed_f32x2(
                    (tRelu2[i], tRelu2[i + 1]),
                    (cutlass.Float32(mProb), cutlass.Float32(mProb)),
                    rnd="rn",
                    ftz=False,
                )
        else:
            for i in cutlass.range_constexpr(cute.size(tTR_rAcc)):
                tRelu2[i] = tRelu2[i] * cutlass.Float32(mProb)
        return tRelu2

    @cute.jit
    def tile_info_to_mn_idx(self, tile_info: cute.Tensor):
        m_idx = tile_info[1] * cute.size(self.cta_tile_shape_mnk[0])
        n_idx = tile_info[2] * cute.size(self.cta_tile_shape_mnk[1])
        return m_idx, n_idx

    @cute.jit
    def create_and_partition_new_SFDCol(self, tile_info, mSFDCol_mnl, padded_offsets):
        m_idx, n_idx = self.tile_info_to_mn_idx(tile_info)
        expert_idx = tile_info[0]
        cumsum_tokens, tokens_this_group = compute_expert_token_range(padded_offsets, expert_idx)
        n_total = cute.size(mSFDCol_mnl.shape[1])

        sf_tile_idx_begin = cumsum_tokens // cute.size(mSFDCol_mnl.shape[0][0])
        mSFDCol_mnl_new_ptr = mSFDCol_mnl[(None, sf_tile_idx_begin), None, 0].iterator

        sfd_col_quant_layout = cute.tile_to_shape(
            blockscaled_utils.BlockScaledBasicChunk(self.sf_vec_size, OperandMajorMode.MN).layout,
            (tokens_this_group, n_total, mSFDCol_mnl.shape[2]),
            (1, 2, 3),
        )
        regPerSubtile = 4
        sfd_tile = (cute.make_layout(128), cute.make_layout(32 * regPerSubtile))
        mSFDCol_mnl_new = cute.make_tensor(mSFDCol_mnl_new_ptr, sfd_col_quant_layout)
        gSFDCol_mnl_new = cute.local_tile(mSFDCol_mnl_new, sfd_tile, (None, None, None))

        thr_layout = cute.make_ordered_layout((4, 32), order=(1, 0))
        val_layout = cute.make_ordered_layout((1,), order=(0,))
        copy_atom_sfd_col_quant = cute.make_copy_atom(
            cute.nvgpu.CopyUniversalOp(),
            gSFDCol_mnl_new.element_type,
            num_bits_per_copy=8,
        )
        tiled_copy_sfd_col_quant = cute.make_tiled_copy_tv(
            copy_atom_sfd_col_quant,
            thr_layout,
            val_layout,
        )
        tidx = cute.arch.thread_idx()[0]
        thr_copy_sfd_col_quant = tiled_copy_sfd_col_quant.get_slice(tidx)
        tCgSFDCol_mnl = thr_copy_sfd_col_quant.partition_D(cute.filter_zeros(gSFDCol_mnl_new))
        tCgSFDCol_mnl = cute.filter_zeros(tCgSFDCol_mnl)
        return tCgSFDCol_mnl

    def epilog_tmem_copy_and_partition(self, tidx, tAcc, gD_mnl, epi_tile, use_2cta_instrs):
        copy_atom_t2r = sm100_utils.get_tmem_load_op(
            self.cta_tile_shape_mnk,
            self.d_layout,
            self.d_dtype,
            self.acc_dtype,
            epi_tile,
            use_2cta_instrs,
        )
        tAcc_epi = cute.flat_divide(tAcc[((None, None), 0, 0, None)], epi_tile)
        tiled_copy_t2r = tcgen05.make_tmem_copy(copy_atom_t2r, tAcc_epi[(None, None, 0, 0, 0)])
        thr_copy_t2r = tiled_copy_t2r.get_slice(tidx)
        tTR_tAcc = thr_copy_t2r.partition_S(tAcc_epi)
        gD_mnl_epi = cute.flat_divide(gD_mnl[((None, None), 0, 0, None, None, None)], epi_tile)
        tTR_gC = thr_copy_t2r.partition_D(gD_mnl_epi)
        tTR_rAcc = cute.make_rmem_tensor(tTR_gC[(None, None, None, 0, 0, 0, 0, 0)].shape, self.acc_dtype)
        return tiled_copy_t2r, tTR_tAcc, tTR_rAcc

    def epilog_smem_copy_and_partition_load(self, tiled_copy_t2r, tTR_rC, tidx, sC):
        """Partition sC (smem) for S2R copy — used by epilog warps consuming the c_pipeline."""
        copy_atom_s2r = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), self.c_dtype)
        tiled_copy_s2r = cute.make_tiled_copy_D(copy_atom_s2r, tiled_copy_t2r)
        thr_copy_s2r = tiled_copy_s2r.get_slice(tidx)
        tRS_sC = thr_copy_s2r.partition_D(sC)
        tRS_rC = tiled_copy_s2r.retile(tTR_rC)
        return tiled_copy_s2r, tRS_rC, tRS_sC

    def epilog_smem_copy_and_partition(self, tiled_copy_t2r, tTR_rD, tidx, sD):
        copy_atom_r2s = sm100_utils.get_smem_store_op(self.d_layout, self.d_dtype, self.acc_dtype, tiled_copy_t2r)
        tiled_copy_r2s = cute.make_tiled_copy_D(copy_atom_r2s, tiled_copy_t2r)
        thr_copy_r2s = tiled_copy_r2s.get_slice(tidx)
        tRS_sD = thr_copy_r2s.partition_D(sD)
        tRS_rD = tiled_copy_r2s.retile(tTR_rD)
        return tiled_copy_r2s, tRS_rD, tRS_sD

    # ------------------------------------------------------------------
    # GPU device kernel
    # ------------------------------------------------------------------

    @cute.kernel
    def kernel(
        self,
        tiled_mma: cute.TiledMma,
        tiled_mma_sfb: cute.TiledMma,
        tma_atom_a: cute.CopyAtom,
        mA_mkl: cute.Tensor,
        tma_atom_b: cute.CopyAtom,
        mB_nkl: cute.Tensor,
        tma_atom_sfa: cute.CopyAtom,
        mSFA_mkl: cute.Tensor,
        tma_atom_sfb: cute.CopyAtom,
        mSFB_nkl: cute.Tensor,
        tma_atom_c: cute.CopyAtom,  # G2S atom for loading upstream gradient C
        mC_mnl: cute.Tensor,  # upstream gradient tensor (input)
        tma_atom_d: cute.CopyAtom,
        mD_mnl: cute.Tensor,  # dA output tensor
        tma_atom_d_col: cute.CopyAtom,
        mD_col_mnl: cute.Tensor,
        tma_atom_d_srelu: Optional[cute.CopyAtom],
        mD_srelu_mnl: Optional[cute.Tensor],
        mSFDRow_mnl: Optional[cute.Tensor],
        mSFDCol_mnl: Optional[cute.Tensor],
        mSFDCol_d_srelu_mnl: Optional[cute.Tensor],
        norm_const_tensor: Optional[cute.Tensor],
        mAmax_tensor: Optional[cute.Tensor],
        padded_offsets: cute.Tensor,
        alpha: cute.Tensor,
        prob: cute.Tensor,
        dprob: Optional[cute.Tensor],  # dL/d(prob) output, shape (M,1,1) -- (M,grid_n,1) if deterministic, Float32
        mDbias_tensor: Optional[cute.Tensor],  # dL/d(bias) output, shape (L,N), BF16
        workspace_ptr,
        cluster_layout_vmnk: cute.Layout,
        cluster_layout_sfb_vmnk: cute.Layout,
        a_smem_layout_staged: cute.ComposedLayout,
        b_smem_layout_staged: cute.ComposedLayout,
        sfa_smem_layout_staged: cute.Layout,
        sfb_smem_layout_staged: cute.Layout,
        c_smem_layout_staged: Union[cute.Layout, cute.ComposedLayout, None],
        d_smem_layout_staged: Union[cute.Layout, cute.ComposedLayout, None],
        epi_tile: cute.Tile,
        sched_params: MoESchedulerParams,
        mRht_col: Optional[cute.Tensor] = None,
        mSfRht_col: Optional[cute.Tensor] = None,
        rht_norm_const_tensor: Optional[cute.Tensor] = None,
        mAmaxRht: Optional[cute.Tensor] = None,
    ):
        """GPU device kernel for persistent MoE grouped GEMM backward with DSRELU."""
        warp_idx = cute.arch.warp_idx()
        warp_idx = cute.arch.make_warp_uniform(warp_idx)
        lane_idx = cute.arch.lane_idx()

        if warp_idx == self.tma_warp_id:
            cpasync.prefetch_descriptor(tma_atom_a)
            cpasync.prefetch_descriptor(tma_atom_sfa)
            if cutlass.const_expr(self.weight_mode == MoEWeightMode.DENSE):
                cpasync.prefetch_descriptor(tma_atom_b)
                cpasync.prefetch_descriptor(tma_atom_sfb)
            cpasync.prefetch_descriptor(tma_atom_d)
            if cutlass.const_expr(self.generate_sfd):
                cpasync.prefetch_descriptor(tma_atom_d_col)
            if cutlass.const_expr(self.store_d_srelu):
                cpasync.prefetch_descriptor(tma_atom_d_srelu)

        if warp_idx == self.epilog_load_tma_id:
            if cutlass.const_expr(self.epilogue_type == EpilogueType.DSRELU.value):
                cpasync.prefetch_descriptor(tma_atom_c)

        use_2cta_instrs = cute.size(tiled_mma.thr_id.shape) == 2
        total_token = cutlass.Int32(padded_offsets[self.expert_cnt - 1])

        bidx, bidy, bidz = cute.arch.block_idx()
        mma_tile_coord_v = bidx % cute.size(tiled_mma.thr_id.shape)
        is_leader_cta = mma_tile_coord_v == 0
        cta_rank_in_cluster = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
        block_in_cluster_coord_vmnk = cluster_layout_vmnk.get_flat_coord(cta_rank_in_cluster)
        block_in_cluster_coord_sfb_vmnk = cluster_layout_sfb_vmnk.get_flat_coord(cta_rank_in_cluster)
        tidx, _, _ = cute.arch.thread_idx()

        smem = SmemAllocator()
        storage = smem.allocate(self.shared_storage)
        sched_storage = storage.scheduler

        ab_pipeline_producer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread)
        num_tma_producer = self.num_mcast_ctas_a + self.num_mcast_ctas_b - 1
        ab_pipeline_consumer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread, num_tma_producer)
        ab_pipeline = pipeline.PipelineTmaUmma.create(
            barrier_storage=storage.ab_mbar_ptr.data_ptr(),
            num_stages=self.num_ab_stage,
            producer_group=ab_pipeline_producer_group,
            consumer_group=ab_pipeline_consumer_group,
            tx_count=self.num_tma_load_bytes,
            cta_layout_vmnk=cluster_layout_vmnk,
        )

        acc_pipeline_producer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread)
        num_acc_consumer_threads = len(self.epilog_warp_id) * (2 if use_2cta_instrs else 1)
        acc_pipeline_consumer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread, num_acc_consumer_threads)
        acc_pipeline = pipeline.PipelineUmmaAsync.create(
            barrier_storage=storage.acc_mbar_ptr.data_ptr(),
            num_stages=self.num_acc_stage,
            producer_group=acc_pipeline_producer_group,
            consumer_group=acc_pipeline_consumer_group,
            cta_layout_vmnk=cluster_layout_vmnk,
        )

        # C pipeline: epilog_load_tma warp produces, epilog warps consume
        c_producer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread)
        c_consumer_group = pipeline.CooperativeGroup(
            pipeline.Agent.Thread,
            len(self.epilog_warp_id),
        )
        c_pipeline = pipeline.PipelineTmaAsync.create(
            barrier_storage=storage.c_full_mbar_ptr.data_ptr(),
            num_stages=self.num_c_stage,
            producer_group=c_producer_group,
            consumer_group=c_consumer_group,
            tx_count=self.tma_c_load_bytes,
        )

        if cutlass.const_expr(self.generate_rht_col):
            # act warps (producers) -> RHT warps (consumers): "the BF16 activation subtile is in sD_srelu"
            pingpong_producer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread, len(self.epilog_warp_id) * self.threads_per_warp)
            pingpong_consumer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread, (len(self.rht_warp_id) + len(self.amax_warp_id)) * self.threads_per_warp)
            pingpong_pipeline = pipeline.PipelineAsync.create(
                barrier_storage=storage.pingpong_mbar_ptr.data_ptr(),
                num_stages=self.num_pingpong_stage,
                producer_group=pingpong_producer_group,
                consumer_group=pingpong_consumer_group,
            )

        tile_info_pipeline_producer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread, self.threads_per_warp * 1)
        tile_info_pipeline_consumer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread, self.threads_wo_sched)
        tile_info_pipeline = pipeline.PipelineAsync.create(
            barrier_storage=sched_storage.tile_info_mbar.data_ptr(),
            num_stages=self.num_tile_stage,
            producer_group=tile_info_pipeline_producer_group,
            consumer_group=tile_info_pipeline_consumer_group,
        )

        scheduler = MoEPersistentTileScheduler.create(
            sched_params,
            padded_offsets,
            cute.arch.block_idx(),
            cute.arch.grid_dim(),
            counter_ptr=self._get_sched_counter_ptr(workspace_ptr),
            sched_storage=sched_storage,
        )
        scheduler.internal_init()

        tmem = TmemAllocator(
            storage.tmem_holding_buf.ptr,
            barrier_for_retrieve=self.tmem_alloc_barrier,
            allocator_warp_id=self.epilog_warp_id[0],
            is_two_cta=use_2cta_instrs,
            two_cta_tmem_dealloc_mbar_ptr=storage.tmem_dealloc_mbar_ptr.ptr,
        )

        if cute.size(self.cluster_shape_mn) > 1:
            cute.arch.cluster_arrive_relaxed()

        sC = storage.sC.get_tensor(c_smem_layout_staged.outer, swizzle=c_smem_layout_staged.inner)
        sD = storage.sD.get_tensor(d_smem_layout_staged.outer, swizzle=d_smem_layout_staged.inner)
        sD_col = sD
        if cutlass.const_expr(self.generate_sfd):
            sD_col = storage.sD_col.get_tensor(d_smem_layout_staged.outer, swizzle=d_smem_layout_staged.inner)
        sD_srelu = sD
        if cutlass.const_expr(self.generate_d_srelu):
            sD_srelu = storage.sD_srelu.get_tensor(d_smem_layout_staged.outer, swizzle=d_smem_layout_staged.inner)
        sA = storage.sA.get_tensor(a_smem_layout_staged.outer, swizzle=a_smem_layout_staged.inner)
        sB = storage.sB.get_tensor(b_smem_layout_staged.outer, swizzle=b_smem_layout_staged.inner)
        sSFA = storage.sSFA.get_tensor(sfa_smem_layout_staged)
        sSFB = storage.sSFB.get_tensor(sfb_smem_layout_staged)
        amax_layout = cute.make_layout((self.num_epilog_warps,))
        sAmax = storage.sAmax.get_tensor(amax_layout)
        sDbias = None
        if cutlass.const_expr(self.generate_dbias):
            sDbias = storage.sDbias.get_tensor(
                cute.make_layout(
                    (self.epi_tile[1], 32, self.num_epilog_warps),
                    stride=(32, 1, self.epi_tile[1] * 32),
                )
            )
        info_layout = cute.make_layout((4, self.num_tile_stage), stride=(1, 4))
        sInfo = sched_storage.sInfo.get_tensor(info_layout)

        a_full_mcast_mask = None
        b_full_mcast_mask = None
        sfa_full_mcast_mask = None
        sfb_full_mcast_mask = None
        if cutlass.const_expr(self.is_a_mcast or self.is_b_mcast or use_2cta_instrs):
            a_full_mcast_mask = cpasync.create_tma_multicast_mask(cluster_layout_vmnk, block_in_cluster_coord_vmnk, mcast_mode=2)
            b_full_mcast_mask = cpasync.create_tma_multicast_mask(cluster_layout_vmnk, block_in_cluster_coord_vmnk, mcast_mode=1)
            sfa_full_mcast_mask = cpasync.create_tma_multicast_mask(cluster_layout_vmnk, block_in_cluster_coord_vmnk, mcast_mode=2)
            sfb_full_mcast_mask = cpasync.create_tma_multicast_mask(cluster_layout_sfb_vmnk, block_in_cluster_coord_sfb_vmnk, mcast_mode=1)

        thr_mma_common = tiled_mma.get_slice(0)
        tCsA_common = thr_mma_common.partition_A(sA)
        tCsB_common = thr_mma_common.partition_B(sB)
        tCsA_common = cute.filter_zeros(tCsA_common)
        tCsB_common = cute.filter_zeros(tCsB_common)

        tCrA = tiled_mma.make_fragment_A(sA)
        tCrB = tiled_mma.make_fragment_B(sB)

        acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
        if cutlass.const_expr(self.overlapping_accum):
            num_acc_stage_overlapped = 2
            tCtAcc_fake = tiled_mma.make_fragment_C(cute.append(acc_shape, num_acc_stage_overlapped))
            tCtAcc_fake = cute.make_tensor(
                tCtAcc_fake.iterator,
                cute.make_layout(
                    tCtAcc_fake.shape,
                    stride=(
                        tCtAcc_fake.stride[0],
                        tCtAcc_fake.stride[1],
                        tCtAcc_fake.stride[2],
                        (256 - self.num_sf_tmem_cols) * tCtAcc_fake.stride[0][1],
                    ),
                ),
            )
        else:
            tCtAcc_fake = tiled_mma.make_fragment_C(cute.append(acc_shape, self.num_acc_stage))

        if cute.size(self.cluster_shape_mn) > 1:
            cute.arch.cluster_wait()
        else:
            self.cta_sync_barrier.arrive_and_wait()

        if total_token <= 0:
            cute.arch.nvvm.exit()

        # ==============================================================
        # Scheduler warp (MoE Persistent Tile Scheduler)
        # ==============================================================
        if warp_idx == self.sched_warp_id:
            work_tile_info = scheduler.initial_work_tile_info()
            tile_info_producer_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.num_tile_stage)
            while work_tile_info.is_valid_tile:
                tile_info_pipeline.producer_acquire(tile_info_producer_state)
                with cute.arch.elect_one():
                    sInfo[(0, tile_info_producer_state.index)] = work_tile_info.expert_idx
                    sInfo[(1, tile_info_producer_state.index)] = work_tile_info.tile_m_idx
                    sInfo[(2, tile_info_producer_state.index)] = work_tile_info.tile_n_idx
                    sInfo[(3, tile_info_producer_state.index)] = work_tile_info.k_tile_cnt
                cute.arch.fence_proxy("async.shared", space="cta")
                self.sched_sync_barrier.arrive_and_wait()
                tile_info_pipeline.producer_commit(tile_info_producer_state)
                tile_info_producer_state.advance()
                work_tile_info = scheduler.advance_to_next_work()

            tile_info_pipeline.producer_acquire(tile_info_producer_state)
            with cute.arch.elect_one():
                sInfo[(0, tile_info_producer_state.index)] = cutlass.Int32(-1)
                sInfo[(1, tile_info_producer_state.index)] = cutlass.Int32(0)
                sInfo[(2, tile_info_producer_state.index)] = cutlass.Int32(0)
                sInfo[(3, tile_info_producer_state.index)] = cutlass.Int32(0)
            cute.arch.fence_proxy("async.shared", space="cta")
            self.sched_sync_barrier.arrive_and_wait()
            tile_info_pipeline.producer_commit(tile_info_producer_state)
            tile_info_producer_state.advance()
            tile_info_pipeline.producer_tail(tile_info_producer_state)

        # ==============================================================
        # DMA / TMA load warp (A, B, SFA, SFB)
        # ==============================================================
        if warp_idx == self.tma_warp_id:
            ext = self._make_extension(workspace_ptr)
            ab_producer_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.num_ab_stage)
            tile_info_consumer_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.num_tile_stage)

            tile_info = cute.make_rmem_tensor((4,), cutlass.Int32)
            tile_info_pipeline.consumer_wait(tile_info_consumer_state)
            for idx in cutlass.range(4, unroll_full=True):
                tile_info[idx] = sInfo[(idx, tile_info_consumer_state.index)]
            is_valid_tile = tile_info[0] >= cutlass.Int32(0)
            cute.arch.fence_proxy("async.shared", space="cta")
            tile_info_pipeline.consumer_release(tile_info_consumer_state)
            tile_info_consumer_state.advance()

            while is_valid_tile:
                work_tile_info = MoEWorkTileInfo(
                    expert_idx=tile_info[0],
                    tile_m_idx=tile_info[1],
                    tile_n_idx=tile_info[2],
                    k_tile_cnt=tile_info[3],
                )
                k_tile_cnt = work_tile_info.k_tile_cnt
                ext.update_expert_info(padded_offsets, work_tile_info.expert_idx)

                real_a, _ = ext.get_gmem_tensor("a", mA_mkl, padded_offsets, work_tile_info)
                real_b, desc_ptr_b = ext.get_gmem_tensor("b", mB_nkl, padded_offsets, work_tile_info)
                real_sfa, _ = ext.get_gmem_tensor("sfa", mSFA_mkl, padded_offsets, work_tile_info)
                real_sfb, desc_ptr_sfb = ext.get_gmem_tensor("sfb", mSFB_nkl, padded_offsets, work_tile_info)

                gA_mkl = cute.local_tile(real_a, cute.slice_(self.mma_tiler, (None, 0, None)), (None, None, None))
                gB_nkl = cute.local_tile(real_b, cute.slice_(self.mma_tiler, (0, None, None)), (None, None, None))
                gSFA_mkl = cute.local_tile(real_sfa, cute.slice_(self.mma_tiler, (None, 0, None)), (None, None, None))
                gSFB_nkl = cute.local_tile(real_sfb, cute.slice_(self.mma_tiler_sfb, (0, None, None)), (None, None, None))

                thr_mma_dma = tiled_mma.get_slice(mma_tile_coord_v)
                thr_mma_sfb_dma = tiled_mma_sfb.get_slice(mma_tile_coord_v)
                tCgA = thr_mma_dma.partition_A(gA_mkl)
                tCgB = thr_mma_dma.partition_B(gB_nkl)
                tCgSFA = thr_mma_dma.partition_A(gSFA_mkl)
                tCgSFB = thr_mma_sfb_dma.partition_B(gSFB_nkl)

                a_cta_layout = cute.make_layout(cute.slice_(cluster_layout_vmnk, (0, 0, None, 0)).shape)
                tAsA, tAgA = cpasync.tma_partition(
                    tma_atom_a,
                    block_in_cluster_coord_vmnk[2],
                    a_cta_layout,
                    cute.group_modes(sA, 0, 3),
                    cute.group_modes(tCgA, 0, 3),
                )
                b_cta_layout = cute.make_layout(cute.slice_(cluster_layout_vmnk, (0, None, 0, 0)).shape)
                tBsB, tBgB = cpasync.tma_partition(
                    tma_atom_b,
                    block_in_cluster_coord_vmnk[1],
                    b_cta_layout,
                    cute.group_modes(sB, 0, 3),
                    cute.group_modes(tCgB, 0, 3),
                )
                sfa_cta_layout = a_cta_layout
                tAsSFA, tAgSFA = cpasync.tma_partition(
                    tma_atom_sfa,
                    block_in_cluster_coord_vmnk[2],
                    sfa_cta_layout,
                    cute.group_modes(sSFA, 0, 3),
                    cute.group_modes(tCgSFA, 0, 3),
                )
                tAsSFA = cute.filter_zeros(tAsSFA)
                tAgSFA = cute.filter_zeros(tAgSFA)
                sfb_cta_layout = cute.make_layout(cute.slice_(cluster_layout_sfb_vmnk, (0, None, 0, 0)).shape)
                tBsSFB, tBgSFB = cpasync.tma_partition(
                    tma_atom_sfb,
                    block_in_cluster_coord_sfb_vmnk[1],
                    sfb_cta_layout,
                    cute.group_modes(sSFB, 0, 3),
                    cute.group_modes(tCgSFB, 0, 3),
                )
                tBsSFB = cute.filter_zeros(tBsSFB)
                tBgSFB = cute.filter_zeros(tBgSFB)

                mma_tile_coord_m = work_tile_info.tile_m_idx // cute.size(tiled_mma.thr_id.shape)
                mma_tile_coord_n = work_tile_info.tile_n_idx
                tAgA_slice = tAgA[(None, mma_tile_coord_m, None, 0)]
                tBgB_slice = tBgB[(None, mma_tile_coord_n, None, 0)]
                tAgSFA_slice = tAgSFA[(None, mma_tile_coord_m, None, 0)]
                slice_n = mma_tile_coord_n
                if cutlass.const_expr(self.cta_tile_shape_mnk[1] == 64):
                    slice_n = mma_tile_coord_n // 2
                tBgSFB_slice = tBgSFB[(None, slice_n, None, 0)]

                ab_producer_state.reset_count()
                peek_ab_empty_status = cutlass.Boolean(1)
                if ab_producer_state.count < k_tile_cnt:
                    peek_ab_empty_status = ab_pipeline.producer_try_acquire(ab_producer_state)

                for k_tile in cutlass.range(0, k_tile_cnt, 1, unroll=1):
                    tAgA_k = tAgA_slice[(None, ab_producer_state.count)]
                    tBgB_k = tBgB_slice[(None, ab_producer_state.count)]
                    tAgSFA_k = tAgSFA_slice[(None, ab_producer_state.count)]
                    tBgSFB_k = tBgSFB_slice[(None, ab_producer_state.count)]
                    tAsA_pipe = tAsA[(None, ab_producer_state.index)]
                    tBsB_pipe = tBsB[(None, ab_producer_state.index)]
                    tAsSFA_pipe = tAsSFA[(None, ab_producer_state.index)]
                    tBsSFB_pipe = tBsSFB[(None, ab_producer_state.index)]

                    tma_bar = ab_pipeline.producer_get_barrier(ab_producer_state)
                    ab_pipeline.producer_acquire(ab_producer_state, peek_ab_empty_status)

                    cute.copy(tma_atom_a, tAgA_k, tAsA_pipe, tma_bar_ptr=tma_bar, mcast_mask=a_full_mcast_mask)
                    cute.copy(tma_atom_b, tBgB_k, tBsB_pipe, tma_bar_ptr=tma_bar, mcast_mask=b_full_mcast_mask, tma_desc_ptr=desc_ptr_b)
                    cute.copy(tma_atom_sfa, tAgSFA_k, tAsSFA_pipe, tma_bar_ptr=tma_bar, mcast_mask=sfa_full_mcast_mask)
                    cute.copy(tma_atom_sfb, tBgSFB_k, tBsSFB_pipe, tma_bar_ptr=tma_bar, mcast_mask=sfb_full_mcast_mask, tma_desc_ptr=desc_ptr_sfb)

                    ab_producer_state.advance()
                    peek_ab_empty_status = cutlass.Boolean(1)
                    if ab_producer_state.count < k_tile_cnt:
                        peek_ab_empty_status = ab_pipeline.producer_try_acquire(ab_producer_state)

                tile_info_pipeline.consumer_wait(tile_info_consumer_state)
                for idx in cutlass.range(4, unroll_full=True):
                    tile_info[idx] = sInfo[(idx, tile_info_consumer_state.index)]
                is_valid_tile = tile_info[0] >= cutlass.Int32(0)
                cute.arch.fence_proxy("async.shared", space="cta")
                tile_info_pipeline.consumer_release(tile_info_consumer_state)
                tile_info_consumer_state.advance()
            ab_pipeline.producer_tail(ab_producer_state)

        # ==============================================================
        # MMA warp
        # ==============================================================
        if warp_idx == self.mma_warp_id:
            tmem.wait_for_alloc()
            acc_tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
            tCtAcc_base = cute.make_tensor(acc_tmem_ptr, tCtAcc_fake.layout)

            sfa_tmem_ptr = cute.recast_ptr(
                acc_tmem_ptr + self.num_accumulator_tmem_cols,
                dtype=self.sf_dtype,
            )
            tCtSFA_layout = blockscaled_utils.make_tmem_layout_sfa(
                tiled_mma,
                self.mma_tiler,
                self.sf_vec_size,
                cute.slice_(sfa_smem_layout_staged, (None, None, None, 0)),
            )
            tCtSFA = cute.make_tensor(sfa_tmem_ptr, tCtSFA_layout)

            sfb_tmem_ptr = cute.recast_ptr(
                acc_tmem_ptr + self.num_accumulator_tmem_cols + self.num_sfa_tmem_cols,
                dtype=self.sf_dtype,
            )
            tCtSFB_layout = blockscaled_utils.make_tmem_layout_sfb(
                tiled_mma,
                self.mma_tiler,
                self.sf_vec_size,
                cute.slice_(sfb_smem_layout_staged, (None, None, None, 0)),
            )
            tCtSFB = cute.make_tensor(sfb_tmem_ptr, tCtSFB_layout)

            (
                tiled_copy_s2t_sfa,
                tCsSFA_compact_s2t,
                tCtSFA_compact_s2t,
            ) = self.mainloop_s2t_copy_and_partition(sSFA, tCtSFA)
            (
                tiled_copy_s2t_sfb,
                tCsSFB_compact_s2t,
                tCtSFB_compact_s2t,
            ) = self.mainloop_s2t_copy_and_partition(sSFB, tCtSFB)

            ab_consumer_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.num_ab_stage)
            acd_producer_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.num_acc_stage)

            tile_info_consumer_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.num_tile_stage)
            tile_info = cute.make_rmem_tensor((4,), cutlass.Int32)
            tile_info_pipeline.consumer_wait(tile_info_consumer_state)
            for idx in cutlass.range(4, unroll_full=True):
                tile_info[idx] = sInfo[(idx, tile_info_consumer_state.index)]
            is_valid_tile = tile_info[0] >= cutlass.Int32(0)
            cute.arch.fence_proxy("async.shared", space="cta")
            tile_info_pipeline.consumer_release(tile_info_consumer_state)
            tile_info_consumer_state.advance()

            while is_valid_tile:
                k_tile_cnt = tile_info[3]

                ab_consumer_state.reset_count()
                peek_ab_full_status = cutlass.Boolean(1)
                if ab_consumer_state.count < k_tile_cnt and is_leader_cta:
                    peek_ab_full_status = ab_pipeline.consumer_try_wait(ab_consumer_state)

                acd_producer_state.reset_count()
                peek_acc_empty_status = cutlass.Boolean(1)
                if ab_consumer_state.count < k_tile_cnt and is_leader_cta:
                    peek_acc_empty_status = acc_pipeline.producer_try_acquire(acd_producer_state)

                mma_tile_coord_mnl = (
                    tile_info[1] // cute.size(tiled_mma.thr_id.shape),
                    tile_info[2],
                    tile_info[0],
                )

                if cutlass.const_expr(self.overlapping_accum):
                    acc_stage_index = acd_producer_state.phase ^ 1
                else:
                    acc_stage_index = acd_producer_state.index

                tCtAcc = tCtAcc_base[(None, None, None, acc_stage_index)]

                tCtSFB_mma = tCtSFB
                if cutlass.const_expr(self.cta_tile_shape_mnk[1] == 192):
                    offset = cutlass.Int32(2) if mma_tile_coord_mnl[1] % 2 == 1 else cutlass.Int32(0)
                    shifted_ptr = cute.recast_ptr(
                        acc_tmem_ptr + self.num_accumulator_tmem_cols + self.num_sfa_tmem_cols + offset,
                        dtype=self.sf_dtype,
                    )
                    tCtSFB_mma = cute.make_tensor(shifted_ptr, tCtSFB_layout)
                elif cutlass.const_expr(self.cta_tile_shape_mnk[1] == 64):
                    offset = cutlass.Int32((mma_tile_coord_mnl[1] % 2) * 2)
                    shifted_ptr = cute.recast_ptr(
                        acc_tmem_ptr + self.num_accumulator_tmem_cols + self.num_sfa_tmem_cols + offset,
                        dtype=self.sf_dtype,
                    )
                    tCtSFB_mma = cute.make_tensor(shifted_ptr, tCtSFB_layout)

                if is_leader_cta:
                    acc_pipeline.producer_acquire(acd_producer_state, peek_acc_empty_status)

                tiled_mma.set(tcgen05.Field.ACCUMULATE, False)

                for k_tile in cutlass.range(0, k_tile_cnt, 1, unroll=1):
                    if is_leader_cta:
                        ab_pipeline.consumer_wait(ab_consumer_state, peek_ab_full_status)

                        s2t_stage_coord = (None, None, None, None, ab_consumer_state.index)
                        cute.copy(tiled_copy_s2t_sfa, tCsSFA_compact_s2t[s2t_stage_coord], tCtSFA_compact_s2t)
                        cute.copy(tiled_copy_s2t_sfb, tCsSFB_compact_s2t[s2t_stage_coord], tCtSFB_compact_s2t)

                        num_kblocks = cute.size(tCrA, mode=[2])
                        ab_consumer_state_next = ab_consumer_state.clone()
                        ab_consumer_state_next.advance()
                        if ab_consumer_state_next.count < k_tile_cnt:
                            peek_ab_full_status = ab_pipeline.consumer_try_wait(ab_consumer_state_next)

                        for kblock_idx in cutlass.range(num_kblocks, unroll_full=True):
                            kblock_coord = (None, None, kblock_idx, ab_consumer_state.index)
                            sf_kblock_coord = (None, None, kblock_idx)
                            tiled_mma.set(tcgen05.Field.SFA, tCtSFA[sf_kblock_coord].iterator)
                            tiled_mma.set(tcgen05.Field.SFB, tCtSFB_mma[sf_kblock_coord].iterator)
                            cute.gemm(tiled_mma, tCtAcc, tCrA[kblock_coord], tCrB[kblock_coord], tCtAcc)
                            tiled_mma.set(tcgen05.Field.ACCUMULATE, True)

                        ab_pipeline.consumer_release(ab_consumer_state)
                        ab_consumer_state = ab_consumer_state_next

                if is_leader_cta:
                    acc_pipeline.producer_commit(acd_producer_state)

                acd_producer_state.advance()
                if acd_producer_state.count < k_tile_cnt:
                    if is_leader_cta:
                        peek_acc_empty_status = acc_pipeline.producer_try_acquire(acd_producer_state)

                tile_info_pipeline.consumer_wait(tile_info_consumer_state)
                for idx in cutlass.range(4, unroll_full=True):
                    tile_info[idx] = sInfo[(idx, tile_info_consumer_state.index)]
                is_valid_tile = tile_info[0] >= cutlass.Int32(0)
                cute.arch.fence_proxy("async.shared", space="cta")
                tile_info_pipeline.consumer_release(tile_info_consumer_state)
                tile_info_consumer_state.advance()

            acc_pipeline.producer_tail(acd_producer_state)

        # ==============================================================
        # Epilog load TMA warp: streams upstream gradient C into sC
        # Must always consume from tile_info_pipeline (it is part of the
        # 224-thread consumer group), but only loads C when DSRELU.
        # ==============================================================
        if warp_idx == self.epilog_load_tma_id:
            tile_info_consumer_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.num_tile_stage)

            if cutlass.const_expr(self.epilogue_type == EpilogueType.DSRELU.value):
                c_ext = self._make_extension(workspace_ptr)
                c_pipeline_producer_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.num_c_stage)
                # Toggled per-tile to mirror the epilog consumer's
                # reverse_subtile = (acc_consumer_state.phase == 0). Starts True so
                # tile 0 (consumer phase=0) gets C in reverse order.
                c_is_reverse = cutlass.Boolean(True)

            tile_info = cute.make_rmem_tensor((4,), cutlass.Int32)
            tile_info_pipeline.consumer_wait(tile_info_consumer_state)
            for idx in cutlass.range(4, unroll_full=True):
                tile_info[idx] = sInfo[(idx, tile_info_consumer_state.index)]
            is_valid_tile = tile_info[0] >= cutlass.Int32(0)
            cute.arch.fence_proxy("async.shared", space="cta")
            tile_info_pipeline.consumer_release(tile_info_consumer_state)
            tile_info_consumer_state.advance()

            while is_valid_tile:
                if cutlass.const_expr(self.epilogue_type == EpilogueType.DSRELU.value):
                    c_work_tile_info = MoEWorkTileInfo(
                        expert_idx=tile_info[0],
                        tile_m_idx=tile_info[1],
                        tile_n_idx=tile_info[2],
                        k_tile_cnt=tile_info[3],
                    )
                    c_ext.update_expert_info(padded_offsets, c_work_tile_info.expert_idx)

                    real_c, _ = c_ext.get_gmem_tensor("c", mC_mnl, padded_offsets, c_work_tile_info)

                    thr_mma_c = tiled_mma.get_slice(mma_tile_coord_v)
                    gC_mnl_loop = cute.local_tile(real_c, cute.slice_(self.mma_tiler, (None, None, 0)), (None, None, None))
                    tCgC_loop = thr_mma_c.partition_C(gC_mnl_loop)

                    _, bGS_sC, bGS_gC_partitioned = epilog_gmem_copy_and_partition(
                        tidx,
                        tma_atom_c,
                        tCgC_loop,
                        epi_tile,
                        sC,
                    )

                    epi_mma_tile_coord = (
                        c_work_tile_info.tile_m_idx // cute.size(tiled_mma.thr_id.shape),
                        c_work_tile_info.tile_n_idx,
                        0,
                    )
                    bGS_gC = bGS_gC_partitioned[(None, None, None, *epi_mma_tile_coord)]
                    bGS_gC = cute.group_modes(bGS_gC, 1, cute.rank(bGS_gC))
                    subtile_cnt = cute.size(bGS_gC.shape, mode=[1])

                    # Toggle per tile to mirror consumer's phase-based reverse_subtile.
                    c_reverse_this_tile = cutlass.Boolean(False)
                    if cutlass.const_expr(self.overlapping_accum):
                        c_reverse_this_tile = c_is_reverse
                        c_is_reverse = not c_is_reverse
                    for subtile_idx in cutlass.range(subtile_cnt, unroll=1):
                        real_c_subtile_idx = subtile_idx
                        if cutlass.const_expr(self.overlapping_accum):
                            if c_reverse_this_tile:
                                real_c_subtile_idx = self.cta_tile_shape_mnk[1] // self.epi_tile_n_required - 1 - subtile_idx
                        c_pipeline.producer_acquire(c_pipeline_producer_state)
                        cute.copy(
                            tma_atom_c,
                            bGS_gC[(None, real_c_subtile_idx)],
                            bGS_sC[(None, c_pipeline_producer_state.index)],
                            tma_bar_ptr=c_pipeline.producer_get_barrier(c_pipeline_producer_state),
                        )
                        c_pipeline_producer_state.advance()

                tile_info_pipeline.consumer_wait(tile_info_consumer_state)
                for idx in cutlass.range(4, unroll_full=True):
                    tile_info[idx] = sInfo[(idx, tile_info_consumer_state.index)]
                is_valid_tile = tile_info[0] >= cutlass.Int32(0)
                cute.arch.fence_proxy("async.shared", space="cta")
                tile_info_pipeline.consumer_release(tile_info_consumer_state)
                tile_info_consumer_state.advance()

            if cutlass.const_expr(self.epilogue_type == EpilogueType.DSRELU.value):
                c_pipeline.producer_tail(c_pipeline_producer_state)

        # ==============================================================
        # Epilogue warps: compute dA (and dprob for DSRELU)
        # ==============================================================
        if warp_idx < self.mma_warp_id:
            tmem.allocate(self.num_tmem_alloc_cols)
            tmem.wait_for_alloc()
            tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
            tCtAcc_base = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)

            epi_tidx = tidx
            thr_mma_epi = tiled_mma.get_slice(mma_tile_coord_v)

            gD_mnl_shape = cute.local_tile(mD_mnl, cute.slice_(self.mma_tiler_d, (None, None, 0)), (None, None, None))
            tCgD_shape = thr_mma_epi.partition_C(gD_mnl_shape)

            tiled_copy_t2r, tTR_tAcc_base, tTR_rAcc = self.epilog_tmem_copy_and_partition(
                epi_tidx,
                tCtAcc_base,
                tCgD_shape,
                epi_tile,
                use_2cta_instrs,
            )

            # Register buffer for reading C from sC (c_pipeline consumer)
            tTR_rC = cute.make_rmem_tensor(tTR_rAcc.shape, self.c_dtype)
            tiled_copy_s2r, tRS_rC, tRS_sC = self.epilog_smem_copy_and_partition_load(
                tiled_copy_t2r,
                tTR_rC,
                epi_tidx,
                sC,
            )

            tTR_rD = cute.make_rmem_tensor(tTR_rAcc.shape, self.d_dtype)
            tiled_copy_r2s, tRS_rD, tRS_sD = self.epilog_smem_copy_and_partition(
                tiled_copy_t2r,
                tTR_rD,
                epi_tidx,
                sD,
            )
            if cutlass.const_expr(self.generate_d_srelu):
                tTR_rD_srelu = cute.make_rmem_tensor(tTR_rAcc.shape, self.d_dtype)
                tiled_copy_r2s, tRS_rD_srelu, tRS_sD_srelu = self.epilog_smem_copy_and_partition(
                    tiled_copy_t2r,
                    tTR_rD_srelu,
                    epi_tidx,
                    sD_srelu,
                )

            if cutlass.const_expr(self.generate_sfd):
                tTR_rD_col = cute.make_rmem_tensor(tTR_rAcc.shape, self.d_dtype)
                tiled_copy_r2s, tRS_rD_col, tRS_sD_col = self.epilog_smem_copy_and_partition(
                    tiled_copy_t2r,
                    tTR_rD_col,
                    epi_tidx,
                    sD_col,
                )
                norm_const = norm_const_tensor[0]
                regPerSubtile = 4
                sfd_row_tile = (cute.make_layout(128), cute.make_layout(32 * regPerSubtile))
                gSFDRow_mnl = cute.local_tile(mSFDRow_mnl, sfd_row_tile, (None, None, None))
                thr_copy_t2r_local = tiled_copy_t2r.get_slice(tidx)
                tCgSFDRow_mnl = thr_copy_t2r_local.partition_D(gSFDRow_mnl)
                tCgSFDRow_mnl = cute.filter_zeros(tCgSFDRow_mnl)
                tCrSFDRow = cute.make_rmem_tensor(tCgSFDRow_mnl[(None, None, None, 0, 0, 0)].layout, self.sf_dtype)
                tCrSFDRow_pvscale = cute.make_rmem_tensor_like(tCrSFDRow, cutlass.Float32)
                d_rcp_limits = get_dtype_rcp_limits(self.d_dtype)

                sfd_col_tile = sfd_row_tile
                gSFDCol_mnl = cute.local_tile(mSFDCol_mnl, sfd_col_tile, (None, None, None))
                thr_layout = cute.make_ordered_layout((4, 32), order=(1, 0))
                val_layout = cute.make_ordered_layout((1,), order=(0,))
                copy_atom_sfd_col = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), gSFDCol_mnl.element_type, num_bits_per_copy=8)
                tiled_copy_sfd_col = cute.make_tiled_copy_tv(copy_atom_sfd_col, thr_layout, val_layout)
                thr_copy_sfd_col = tiled_copy_sfd_col.get_slice(tidx)
                tCgSFDCol_mnl = thr_copy_sfd_col.partition_D(cute.filter_zeros(gSFDCol_mnl))
                tCgSFDCol_mnl = cute.filter_zeros(tCgSFDCol_mnl)
                tCrSFDCol = cute.make_rmem_tensor(tCgSFDRow_mnl[(None, None, None, 0, 0, 0)].shape, self.sf_dtype)
                tCrSFDCol_pvscale = cute.make_rmem_tensor_like(tCrSFDRow, cutlass.Float32)
                if cutlass.const_expr(self.generate_d_srelu):
                    gSFDCol_d_srelu_mnl = cute.local_tile(mSFDCol_d_srelu_mnl, sfd_col_tile, (None, None, None))
                    tCgSFDCol_d_srelu_mnl = thr_copy_sfd_col.partition_D(cute.filter_zeros(gSFDCol_d_srelu_mnl))
                    tCgSFDCol_d_srelu_mnl = cute.filter_zeros(tCgSFDCol_d_srelu_mnl)
                    tCrSFDCol_d_srelu = cute.make_rmem_tensor(tCgSFDRow_mnl[(None, None, None, 0, 0, 0)].shape, self.sf_dtype)
                    tCrSFDCol_d_srelu_pvscale = cute.make_rmem_tensor_like(tCrSFDRow, cutlass.Float32)

            epi_ext = self._make_extension(workspace_ptr)

            acc_consumer_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.num_acc_stage)
            if cutlass.const_expr(self.generate_rht_col):
                pingpong_act_producer_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.num_pingpong_stage)
            c_pipeline_consumer_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.num_c_stage)
            d_producer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread, 32 * len(self.epilog_warp_id))
            d_pipeline = pipeline.PipelineTmaStore.create(num_stages=self.num_d_stage, producer_group=d_producer_group)

            tile_info_consumer_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.num_tile_stage)
            tile_info = cute.make_rmem_tensor((4,), cutlass.Int32)
            tile_info_pipeline.consumer_wait(tile_info_consumer_state)
            for idx in cutlass.range(4, unroll_full=True):
                tile_info[idx] = sInfo[(idx, tile_info_consumer_state.index)]
            is_valid_tile = tile_info[0] >= cutlass.Int32(0)
            cute.arch.fence_proxy("async.shared", space="cta")
            tile_info_pipeline.consumer_release(tile_info_consumer_state)
            tile_info_consumer_state.advance()

            num_prev_subtiles = cutlass.Int32(0)
            while is_valid_tile:
                epi_work_tile_info = MoEWorkTileInfo(
                    expert_idx=tile_info[0],
                    tile_m_idx=tile_info[1],
                    tile_n_idx=tile_info[2],
                    k_tile_cnt=tile_info[3],
                )
                expert_idx = epi_work_tile_info.expert_idx
                epi_ext.update_expert_info(padded_offsets, expert_idx)

                alpha_val = alpha[expert_idx]

                real_d, _ = epi_ext.get_gmem_tensor("d", mD_mnl, padded_offsets, epi_work_tile_info)

                thr_mma_epi_loop = tiled_mma.get_slice(mma_tile_coord_v)

                gD_mnl_loop = cute.local_tile(real_d, cute.slice_(self.mma_tiler_d, (None, None, 0)), (None, None, None))
                tCgD_loop = thr_mma_epi_loop.partition_C(gD_mnl_loop)
                _, bSG_sD, bSG_gD_partitioned = epilog_gmem_copy_and_partition(
                    epi_tidx,
                    tma_atom_d,
                    tCgD_loop,
                    epi_tile,
                    sD,
                )

                real_d_col = real_d
                if cutlass.const_expr(self.generate_sfd):
                    real_d_col, _ = epi_ext.get_gmem_tensor("d_col", mD_col_mnl, padded_offsets, epi_work_tile_info)

                gD_col_mnl_loop = gD_mnl_loop
                tCgD_col_loop = tCgD_loop
                if cutlass.const_expr(self.generate_sfd):
                    gD_col_mnl_loop = cute.local_tile(real_d_col, cute.slice_(self.mma_tiler_d, (None, None, 0)), (None, None, None))
                    tCgD_col_loop = thr_mma_epi_loop.partition_C(gD_col_mnl_loop)
                _, bSG_sD_col, bSG_gD_col_partitioned = epilog_gmem_copy_and_partition(
                    epi_tidx,
                    tma_atom_d_col,
                    tCgD_col_loop,
                    epi_tile,
                    sD_col,
                )
                if cutlass.const_expr(self.store_d_srelu):
                    real_d_srelu, _ = epi_ext.get_gmem_tensor("d_srelu", mD_srelu_mnl, padded_offsets, epi_work_tile_info)
                    gD_srelu_mnl_loop = cute.local_tile(real_d_srelu, cute.slice_(self.mma_tiler_d, (None, None, 0)), (None, None, None))
                    tCgD_srelu_loop = thr_mma_epi_loop.partition_C(gD_srelu_mnl_loop)
                    _, bSG_sD_srelu, bSG_gD_srelu_partitioned = epilog_gmem_copy_and_partition(
                        epi_tidx,
                        tma_atom_d_srelu,
                        tCgD_srelu_loop,
                        epi_tile,
                        sD_srelu,
                    )

                epi_mma_tile_coord = (
                    epi_work_tile_info.tile_m_idx // cute.size(tiled_mma.thr_id.shape),
                    epi_work_tile_info.tile_n_idx,
                    0,
                )
                bSG_gD = bSG_gD_partitioned[(None, None, None, *epi_mma_tile_coord)]
                bSG_gD_col = bSG_gD_col_partitioned[(None, None, None, *epi_mma_tile_coord)]
                bSG_gD = cute.group_modes(bSG_gD, 1, cute.rank(bSG_gD))
                bSG_gD_col = cute.group_modes(bSG_gD_col, 1, cute.rank(bSG_gD_col))
                if cutlass.const_expr(self.store_d_srelu):
                    bSG_gD_srelu = bSG_gD_srelu_partitioned[(None, None, None, *epi_mma_tile_coord)]
                    bSG_gD_srelu = cute.group_modes(bSG_gD_srelu, 1, cute.rank(bSG_gD_srelu))

                if cutlass.const_expr(self.generate_sfd):
                    tCgSFDRow_mn = tCgSFDRow_mnl[(None, None, None, None, None, 0)]
                    tCgSFDCol_mnl_new = tCgSFDCol_mnl
                    if cutlass.const_expr(self.discrete_col_sfd):
                        tCgSFDCol_mnl_new = self.create_and_partition_new_SFDCol(tile_info, mSFDCol_mnl, padded_offsets)
                    tCgSFDCol_mn = tCgSFDCol_mnl_new[(None, None, None, None, None, 0)]
                    if cutlass.const_expr(self.generate_d_srelu):
                        tCgSFDCol_d_srelu_mnl_new = tCgSFDCol_d_srelu_mnl
                        if cutlass.const_expr(self.discrete_col_sfd):
                            tCgSFDCol_d_srelu_mnl_new = self.create_and_partition_new_SFDCol(tile_info, mSFDCol_d_srelu_mnl, padded_offsets)
                        tCgSFDCol_d_srelu_mn = tCgSFDCol_d_srelu_mnl_new[(None, None, None, None, None, 0)]

                if cutlass.const_expr(self.generate_amax):
                    thread_tile_amax = cutlass.Float32(0.0)

                mPosition = epi_work_tile_info.tile_m_idx * self.cta_tile_shape_mnk[0] + tidx
                real_prob, _ = epi_ext.get_gmem_tensor("prob", prob, padded_offsets, epi_work_tile_info)
                mProb = real_prob[mPosition, 0, 0]

                if cutlass.const_expr(self.epilogue_type == EpilogueType.DSRELU.value and self.tanh_clamp_scale is not None):
                    # Soft-clamp constants, once per tile. The clamped epilogue below is written in
                    # t = tanh(relu(C)/s) alone, so s enters the per-element math only through these:
                    #   d_srelu = t^2 * s^2 * w         = t^2 * clamp_k_srelu
                    #   dprob  += t^2 * s^2 * g         = (t^2 g) * clamp_s2
                    #   dgrad   = g * (t - t^3) * (2sw) = g * (t - t^3) * clamp_k_dgrad
                    # clamp_k_srelu must be the same expression as prob_scale in the forward kernel
                    # (regen must reproduce the forward bit for bit when C is stored in fp32).
                    clamp_s_rcp = cutlass.Float32(1.0 / self.tanh_clamp_scale)
                    clamp_s2 = cutlass.Float32(self.tanh_clamp_scale * self.tanh_clamp_scale)
                    clamp_k_srelu = cutlass.Float32(mProb) * clamp_s2
                    clamp_k_dgrad = cutlass.Float32(mProb) * cutlass.Float32(2.0 * self.tanh_clamp_scale)

                # Accumulator for dprob: summed over N subtiles, written once per tile
                dProbVal = cutlass.Float32(0.0)

                if cutlass.const_expr(self.overlapping_accum):
                    acc_stage_index = acc_consumer_state.phase
                    reverse_subtile = cutlass.Boolean(True) if acc_stage_index == 0 else cutlass.Boolean(False)
                else:
                    acc_stage_index = acc_consumer_state.index

                tTR_tAcc = tTR_tAcc_base[(None, None, None, None, None, acc_stage_index)]
                tTR_tAcc = cute.group_modes(tTR_tAcc, 3, cute.rank(tTR_tAcc))

                acc_pipeline.consumer_wait(acc_consumer_state)

                subtile_cnt = cute.size(tTR_tAcc.shape, mode=[3])

                # Deterministic dprob, level 1: park each subtile's partial in its own slot and
                # sum canonically after the loop, instead of a running sum over a traversal
                # order that flips with the pipeline phase.
                #
                # Only needed when overlapping_accum is on, because that is the only thing that
                # reverses the loop; otherwise real_subtile_idx == subtile_idx and the running
                # sum already runs 0..subtile_cnt-1. Skipping the array there keeps the
                # dynamically-indexed local-memory allocation out of those configurations.
                if cutlass.const_expr(self.dprob_slot_parking and dprob is not None):
                    dProbParts = cute.make_rmem_tensor(cute.make_layout((subtile_cnt,)), cutlass.Float32)
                    for part_idx in cutlass.range_constexpr(subtile_cnt):
                        dProbParts[part_idx] = cutlass.Float32(0.0)

                for subtile_idx in cutlass.range(0, subtile_cnt, 1, unroll=1):
                    real_subtile_idx = subtile_idx
                    if cutlass.const_expr(self.overlapping_accum):
                        if reverse_subtile:
                            real_subtile_idx = self.cta_tile_shape_mnk[1] // self.epi_tile_n_required - 1 - subtile_idx

                    tTR_tAcc_mn = tTR_tAcc[(None, None, None, real_subtile_idx)]
                    cute.copy(tiled_copy_t2r, tTR_tAcc_mn, tTR_rAcc)

                    if cutlass.const_expr(self.overlapping_accum):
                        if subtile_idx == self.iter_acc_early_release_in_epilogue:
                            cute.arch.fence_view_async_tmem_load()
                            with cute.arch.elect_one():
                                acc_pipeline.consumer_release(acc_consumer_state)
                            acc_consumer_state.advance()

                    # Apply alpha scaling
                    if cutlass.const_expr(self.vectorized_f32):
                        for i in cutlass.range_constexpr(0, cute.size(tTR_rAcc), 2):
                            tTR_rAcc[i], tTR_rAcc[i + 1] = cute.arch.mul_packed_f32x2(
                                (tTR_rAcc[i], tTR_rAcc[i + 1]),
                                (cutlass.Float32(alpha_val), cutlass.Float32(alpha_val)),
                                rnd="rn",
                                ftz=False,
                            )
                    else:
                        for i in cutlass.range_constexpr(cute.size(tTR_rAcc)):
                            tTR_rAcc[i] = tTR_rAcc[i] * cutlass.Float32(alpha_val)

                    acc_vec = tTR_rAcc.load()

                    # Consume one C subtile from c_pipeline
                    if cutlass.const_expr(self.epilogue_type == EpilogueType.DSRELU.value):
                        c_pipeline.consumer_wait(c_pipeline_consumer_state)
                        cute.copy(
                            tiled_copy_s2r,
                            tRS_sC[(None, None, None, c_pipeline_consumer_state.index)],
                            tRS_rC,
                        )
                        cute.arch.fence_proxy("async.shared", space="cta")
                        c_pipeline.consumer_release(c_pipeline_consumer_state)
                        c_pipeline_consumer_state.advance()
                        c_vec = tiled_copy_s2r.retile(tRS_rC)

                    tCompute = cute.make_rmem_tensor(acc_vec.shape, self.acc_dtype)

                    if cutlass.const_expr(self.epilogue_type == EpilogueType.DSRELU.value):
                        # DSRELU backward for scaled SReLU:
                        #   dC = upstream_grad * relu(C) * 2 * prob
                        #   dprob = sum(relu(C)^2 * upstream_grad)
                        # Here acc_vec is the upstream gradient from the following GEMM,
                        # and c_vec is the saved forward SReLU input.
                        c_forward = c_vec.load()
                        if cutlass.const_expr(self.tanh_clamp_scale is not None):
                            # t = tanh(relu(C)/s)
                            # d_srelu = t^2 * s^2 * w         = t^2 * clamp_k_srelu
                            # dprob  += t^2 * s^2 * g         = (t^2 g) * clamp_s2
                            # dgrad   = g * (t - t^3) * (2sw) = g * (t - t^3) * clamp_k_dgrad
                            # relu and the t <= 1 cap are one saturating multiply inside
                            # tanh_clamp_unit (see moe_kernel_helpers)
                            tCompute.store(c_forward)
                            if cutlass.const_expr(self.generate_d_srelu):
                                tComputeSrelu = cute.make_rmem_tensor(acc_vec.shape, self.acc_dtype)
                            if cutlass.const_expr(dprob is not None):
                                dprob_acc = cutlass.Float32(0.0)
                            if cutlass.const_expr(self.vectorized_f32):
                                for i in cutlass.range_constexpr(0, cute.size(tTR_rAcc), 2):
                                    u0, u1 = cute.arch.mul_packed_f32x2(
                                        (tCompute[i], tCompute[i + 1]),
                                        (clamp_s_rcp, clamp_s_rcp),
                                        rnd="rn",
                                        ftz=False,
                                    )
                                    t0 = tanh_clamp_unit(u0)
                                    t1 = tanh_clamp_unit(u1)
                                    t2_0, t2_1 = cute.arch.mul_packed_f32x2(
                                        (t0, t1),
                                        (t0, t1),
                                        rnd="rn",
                                        ftz=False,
                                    )
                                    if cutlass.const_expr(dprob is not None):
                                        p0, p1 = cute.arch.mul_packed_f32x2(
                                            (t2_0, t2_1),
                                            (acc_vec[i], acc_vec[i + 1]),
                                            rnd="rn",
                                            ftz=False,
                                        )
                                        dprob_acc += p0 + p1
                                    if cutlass.const_expr(self.generate_d_srelu):
                                        tComputeSrelu[i], tComputeSrelu[i + 1] = cute.arch.mul_packed_f32x2(
                                            (t2_0, t2_1),
                                            (clamp_k_srelu, clamp_k_srelu),
                                            rnd="rn",
                                            ftz=False,
                                        )
                                    v0, v1 = cute.arch.fma_packed_f32x2(
                                        (-t2_0, -t2_1),
                                        (t0, t1),
                                        (t0, t1),
                                        rnd="rn",
                                        ftz=False,
                                    )
                                    gk0, gk1 = cute.arch.mul_packed_f32x2(
                                        (acc_vec[i], acc_vec[i + 1]),
                                        (clamp_k_dgrad, clamp_k_dgrad),
                                        rnd="rn",
                                        ftz=False,
                                    )
                                    tCompute[i], tCompute[i + 1] = cute.arch.mul_packed_f32x2(
                                        (gk0, gk1),
                                        (v0, v1),
                                        rnd="rn",
                                        ftz=False,
                                    )
                            else:
                                for i in cutlass.range_constexpr(cute.size(tTR_rAcc)):
                                    t = tanh_clamp_unit(tCompute[i] * clamp_s_rcp)
                                    t2 = t * t
                                    if cutlass.const_expr(dprob is not None):
                                        dprob_acc += t2 * acc_vec[i]
                                    if cutlass.const_expr(self.generate_d_srelu):
                                        tComputeSrelu[i] = t2 * clamp_k_srelu
                                    tCompute[i] = acc_vec[i] * clamp_k_dgrad * (t - t2 * t)
                            if cutlass.const_expr(dprob is not None):
                                dprob_partial = dprob_acc * clamp_s2
                        else:
                            c_relu = cute.where(c_forward > 0, c_forward, cute.full_like(c_forward, 0))
                            tRelu = cute.make_rmem_tensor(acc_vec.shape, self.acc_dtype)
                            tRelu.store(c_relu)

                            if cutlass.const_expr(self.use_dsrelu_reuse):
                                tRelu2 = self.compute_relu2(tTR_rAcc, tRelu)
                                if cutlass.const_expr(dprob is not None):
                                    dprob_partial = self.compute_dprob_from_relu2(
                                        tTR_rAcc,
                                        acc_vec,
                                        tRelu2,
                                    )
                                if cutlass.const_expr(self.generate_d_srelu):
                                    tComputeSrelu = self.scale_srelu_from_relu2(
                                        tTR_rAcc,
                                        tRelu2,
                                        mProb,
                                    )
                            else:
                                if cutlass.const_expr(self.generate_d_srelu):
                                    tComputeSrelu = self.compute_srelu(tRelu, mProb)
                            probx2 = 2 * mProb
                            if cutlass.const_expr(self.vectorized_f32):
                                for i in cutlass.range_constexpr(0, cute.size(tTR_rAcc), 2):
                                    tCompute[i], tCompute[i + 1] = cute.arch.mul_packed_f32x2(
                                        (tRelu[i], tRelu[i + 1]),
                                        (acc_vec[i], acc_vec[i + 1]),
                                        rnd="rn",
                                        ftz=False,
                                    )
                                    tCompute[i], tCompute[i + 1] = cute.arch.mul_packed_f32x2(
                                        (tCompute[i], tCompute[i + 1]),
                                        (cutlass.Float32(probx2), cutlass.Float32(probx2)),
                                        rnd="rn",
                                        ftz=False,
                                    )
                            else:
                                for i in cutlass.range_constexpr(cute.size(tTR_rAcc)):
                                    tCompute[i] = tRelu[i] * acc_vec[i] * cutlass.Float32(probx2)

                            # Accumulate dprob: dprob[m] += sum_n(relu(C)^2 * upstream_grad)
                            if cutlass.const_expr(dprob is not None and not self.use_dsrelu_reuse):
                                tDprob = cute.make_rmem_tensor(acc_vec.shape, self.acc_dtype)
                                if cutlass.const_expr(self.vectorized_f32):
                                    for i in cutlass.range_constexpr(0, cute.size(tTR_rAcc), 2):
                                        tDprob[i], tDprob[i + 1] = cute.arch.mul_packed_f32x2(
                                            (tRelu[i], tRelu[i + 1]),
                                            (tRelu[i], tRelu[i + 1]),
                                            rnd="rn",
                                            ftz=False,
                                        )
                                        tDprob[i], tDprob[i + 1] = cute.arch.mul_packed_f32x2(
                                            (tDprob[i], tDprob[i + 1]),
                                            (acc_vec[i], acc_vec[i + 1]),
                                            rnd="rn",
                                            ftz=False,
                                        )
                                else:
                                    for i in cutlass.range_constexpr(cute.size(tTR_rAcc)):
                                        tDprob[i] = tRelu[i] * tRelu[i] * acc_vec[i]
                                dprob_partial = tDprob.load().reduce(cute.ReductionOp.ADD, cutlass.Float32(0.0), 0)

                        # Single home for both producers above -- their guards are mutually
                        # exclusive on use_dsrelu_reuse, so exactly one has run.
                        if cutlass.const_expr(dprob is not None):
                            if cutlass.const_expr(self.dprob_slot_parking):
                                dProbParts[real_subtile_idx] = dprob_partial
                            else:
                                dProbVal = dProbVal + dprob_partial
                    else:
                        # NONE epilogue: dA = acc * prob (identity, no SReLU gate)
                        if cutlass.const_expr(self.vectorized_f32):
                            for i in cutlass.range_constexpr(0, cute.size(tTR_rAcc), 2):
                                tCompute[i], tCompute[i + 1] = cute.arch.mul_packed_f32x2(
                                    (acc_vec[i], acc_vec[i + 1]),
                                    (mProb, mProb),
                                    rnd="rn",
                                    ftz=False,
                                )
                        else:
                            for i in cutlass.range_constexpr(cute.size(tTR_rAcc)):
                                tCompute[i] = acc_vec[i] * mProb

                    # This tile's row in any M-block-indexed output. token_offset is the expert's
                    # start and a multiple of cta_tile_m, so the division is exact.
                    global_m_block = epi_work_tile_info.tile_m_idx + epi_ext.token_offset // self.cta_tile_shape_mnk[0]

                    # dbias reduction: sum dA across M for each N, atomic-add to dbias[row, n]
                    if cutlass.const_expr(self.generate_dbias):
                        dA_vec = tCompute.load()
                        n_base = epi_work_tile_info.tile_n_idx * self.mma_tiler[1] + real_subtile_idx * self.epi_tile[1]
                        dbias_n_total = cute.size(mDbias_tensor, mode=[1])
                        # Deterministic dbias is keyed by the absolute M-block instead of the
                        # expert, so each (M-block, n) has one writer.
                        dbias_row_idx = expert_idx
                        if cutlass.const_expr(self.deterministic):
                            dbias_row_idx = global_m_block
                        self.dbias_reduction(
                            dA_vec,
                            warp_idx,
                            sDbias,
                            mDbias_tensor,
                            n_base,
                            dbias_n_total,
                            dbias_row_idx,
                        )

                    if cutlass.const_expr(self.generate_amax):
                        thread_tile_amax = amax_reduction_per_thread(tCompute, thread_tile_amax)

                    if cutlass.const_expr(self.generate_sfd):
                        tCompute_col = cute.make_rmem_tensor(tCompute.layout, tCompute.element_type)
                        tCompute_col.store(tCompute.load())
                        self.quant_sfd_row(
                            real_subtile_idx % 4,
                            tiled_copy_r2s,
                            tCompute,
                            tCrSFDRow_pvscale,
                            norm_const,
                            d_rcp_limits,
                            tRS_rD,
                        )
                        self.quant_sfd_col(
                            real_subtile_idx % 4,
                            tiled_copy_r2s,
                            tCompute_col,
                            tCrSFDCol_pvscale,
                            norm_const,
                            d_rcp_limits,
                            tRS_rD_col,
                        )
                        if cutlass.const_expr(self.generate_d_srelu):
                            self.quant_sfd_col(
                                real_subtile_idx % 4,
                                tiled_copy_r2s,
                                tComputeSrelu,
                                tCrSFDCol_d_srelu_pvscale,
                                norm_const,
                                d_rcp_limits,
                                tRS_rD_srelu,
                            )
                        if cutlass.const_expr(self.mma_tiler[1] == 256):
                            sfd_n = epi_work_tile_info.tile_n_idx * 2 + (real_subtile_idx >> 2)
                        else:
                            sfd_n = epi_work_tile_info.tile_n_idx
                        sfd_row_idx_mn = (global_m_block, sfd_n)
                        sfd_col_idx_mn = sfd_row_idx_mn
                        if cutlass.const_expr(self.discrete_col_sfd):
                            sfd_col_idx_mn = (
                                epi_work_tile_info.tile_m_idx,
                                sfd_n,
                            )
                        tCgSFDRow = tCgSFDRow_mn[(None, None, None, *sfd_row_idx_mn)]
                        tCgSFDCol = tCgSFDCol_mn[(None, None, None, *sfd_col_idx_mn)]
                        if cutlass.const_expr(self.generate_d_srelu):
                            tCgSFDCol_d_srelu = tCgSFDCol_d_srelu_mn[(None, None, None, *sfd_col_idx_mn)]
                        if subtile_idx == 3 or subtile_idx == 7:
                            if sfd_row_idx_mn[1] * 32 * regPerSubtile < cute.size(cute.shape(mSFDRow_mnl.layout, mode=[1])):
                                tCrSFDRow.store(tCrSFDRow_pvscale.load().to(self.sf_dtype))
                                cute.autovec_copy(tCrSFDRow, tCgSFDRow)
                            if sfd_col_idx_mn[1] * 32 * regPerSubtile < cute.size(cute.shape(mSFDCol_mnl.layout, mode=[1])):
                                tCrSFDCol.store(tCrSFDCol_pvscale.load().to(self.sf_dtype))
                                cute.autovec_copy(tCrSFDCol, tCgSFDCol)
                            if cutlass.const_expr(self.generate_d_srelu):
                                if sfd_col_idx_mn[1] * 32 * regPerSubtile < cute.size(cute.shape(mSFDCol_d_srelu_mnl.layout, mode=[1])):
                                    tCrSFDCol_d_srelu.store(tCrSFDCol_d_srelu_pvscale.load().to(self.sf_dtype))
                                    cute.autovec_copy(tCrSFDCol_d_srelu, tCgSFDCol_d_srelu)
                    else:
                        acc_vec = tiled_copy_r2s.retile(tCompute).load()
                        tRS_rD.store(acc_vec.to(self.d_dtype))
                        if cutlass.const_expr(self.generate_d_srelu):
                            srelu_vec = tiled_copy_r2s.retile(tComputeSrelu).load()
                            tRS_rD_srelu.store(srelu_vec.to(self.d_dtype))

                    if cutlass.const_expr(self.generate_rht_col):
                        if num_prev_subtiles > 0:
                            # the RHT warps have loaded the previous subtile out of sD/sD_srelu
                            _partial_cta_sync(self.epilog_lockstep_barrier)
                    d_buffer = num_prev_subtiles % self.num_d_stage
                    num_prev_subtiles = num_prev_subtiles + 1
                    cute.copy(tiled_copy_r2s, tRS_rD, tRS_sD[(None, None, None, d_buffer)])
                    if cutlass.const_expr(self.generate_sfd):
                        cute.copy(tiled_copy_r2s, tRS_rD_col, tRS_sD_col[(None, None, None, d_buffer)])
                    if cutlass.const_expr(self.generate_d_srelu):
                        cute.copy(tiled_copy_r2s, tRS_rD_srelu, tRS_sD_srelu[(None, None, None, d_buffer)])
                    cute.arch.fence_proxy("async.shared", space="cta")
                    if cutlass.const_expr(not self.generate_rht_col):
                        # With RHT warps they own the dH1 TMA store: the act warps never wait on it.
                        self.epilog_sync_barrier.arrive_and_wait()
                        if warp_idx == self.epilog_warp_id[0]:
                            cute.copy(tma_atom_d, bSG_sD[(None, d_buffer)], bSG_gD[(None, real_subtile_idx)])
                            if cutlass.const_expr(self.generate_sfd):
                                cute.copy(tma_atom_d_col, bSG_sD_col[(None, d_buffer)], bSG_gD_col[(None, real_subtile_idx)])
                            if cutlass.const_expr(self.store_d_srelu):
                                cute.copy(tma_atom_d_srelu, bSG_sD_srelu[(None, d_buffer)], bSG_gD_srelu[(None, real_subtile_idx)])
                            d_pipeline.producer_commit()
                            d_pipeline.producer_acquire()
                        self.epilog_sync_barrier.arrive_and_wait()

                    if cutlass.const_expr(self.generate_rht_col):
                        # sD_srelu[d_buffer] holds this subtile's BF16 activation: signal the RHT warps. They arrive on the
                        # lockstep barrier once it is in their registers; the wait for that sits in front of the NEXT subtile's
                        # smem write (below), so it overlaps this subtile's math instead of idling the act warps.
                        pingpong_pipeline.producer_acquire(pingpong_act_producer_state)
                        pingpong_pipeline.producer_commit(pingpong_act_producer_state)
                        pingpong_act_producer_state.advance()

                if cutlass.const_expr(not self.overlapping_accum):
                    with cute.arch.elect_one():
                        acc_pipeline.consumer_release(acc_consumer_state)
                    acc_consumer_state.advance()

                # Write accumulated dprob gradient atomically
                if cutlass.const_expr(self.epilogue_type == EpilogueType.DSRELU.value):
                    if cutlass.const_expr(dprob is not None):
                        real_dprob, _ = epi_ext.get_gmem_tensor("dprob", dprob, padded_offsets, epi_work_tile_info)
                        if cutlass.const_expr(self.dprob_slot_parking):
                            # Canonical fixed-order sum over the per-subtile slots.
                            dProbVal = cutlass.Float32(0.0)
                            for part_idx in cutlass.range_constexpr(subtile_cnt):
                                dProbVal = dProbVal + dProbParts[part_idx]
                        if cutlass.const_expr(self.deterministic):
                            # Level 2: this tile owns the (token, tile_n) slot outright -- one CTA
                            # per (tile_m, tile_n), one thread per token within it -- so no other
                            # N-tile's partial lands here. The add is therefore uncontended; the
                            # atomic is redundant but kept so both modes share one store path.
                            dprob_slot = real_dprob[(mPosition, epi_work_tile_info.tile_n_idx, None)]
                        else:
                            dprob_slot = real_dprob[(mPosition, None, None)]
                        _ = atomic_add_float32(
                            ptr=dprob_slot.iterator.llvm_ptr,
                            value=dProbVal,
                        )

                tile_info_pipeline.consumer_wait(tile_info_consumer_state)
                for idx in cutlass.range(4, unroll_full=True):
                    tile_info[idx] = sInfo[(idx, tile_info_consumer_state.index)]
                is_valid_tile = tile_info[0] >= cutlass.Int32(0)
                cute.arch.fence_proxy("async.shared", space="cta")
                tile_info_pipeline.consumer_release(tile_info_consumer_state)
                tile_info_consumer_state.advance()

                if cutlass.const_expr(self.generate_amax):
                    gAmax = mAmax_tensor[(expert_idx, None)].iterator.llvm_ptr
                    self.amax_reduction_per_warp_and_cta(thread_tile_amax, warp_idx, sAmax, gAmax)

            if cutlass.const_expr(self.generate_rht_col):
                if num_prev_subtiles > 0:
                    _partial_cta_sync(self.epilog_lockstep_barrier)  # the RHT warps' arrival for the last subtile
            tmem.relinquish_alloc_permit()
            self.epilog_sync_barrier.arrive_and_wait()
            tmem.free(tmem_ptr)
            d_pipeline.producer_tail()
            if cutlass.const_expr(self.generate_rht_col):
                pingpong_pipeline.producer_tail(pingpong_act_producer_state)

        # ==============================================================
        # RHT warps: colwise 16-token RHT + NVFP4 quantization of the recomputed activation
        # ==============================================================
        # Hand-off of the two subtile buffers (num_d_stage = 2; subtile j lives in buffer j % 2) between the act warps and the RHT / amax warps:
        #   act warps   math of subtile j; epilog_lockstep_barrier sync (j > 0); STS into buffer j % 2; fence.proxy.async; pingpong commit.
        #   RHT / amax  pingpong wait; LDS out of buffer j % 2 (the RHT warps then issue the dH1 TMA store of sD and wait until the store of
        #               subtile j - 1 has read its buffer); epilog_lockstep_barrier arrive; use the registers; pingpong release.
        # The sync of subtile j completes with the arrivals of subtile j - 1 and frees buffer j % 2 = (j - 2) % 2: loaded and used one iteration
        # earlier, and read by the TMA store of j - 2 (the RHT warps arrive behind that wait). An arrive never frees the buffer its own loads came
        # from (the next one does), so it may be issued while those loads are in flight. The pingpong release only bounds how far the act warps run
        # ahead (num_pingpong_stage subtiles): they write a buffer before they acquire its pingpong slot, so it frees no shared memory.
        # Keep it so: everything a thread loads from a buffer must be used inside the iteration that loaded it (no loaded register live across
        # the loop back-edge). The compiler schedules that, so re-check the disassembly of these loops after touching them (Rule 11).
        if cutlass.const_expr(self.generate_rht_col):
            if warp_idx >= self.rht_warp_id[0] and warp_idx <= self.rht_warp_id[-1] and total_token > 0:
                epi_tidx = tidx % 128
                pingpong_rht_consumer_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.num_pingpong_stage)
                rht_ext = self._make_extension(workspace_ptr)
                # The RHT warps issue the dH1 TMA stores from sD (the act warps only stage it).
                rht_d_producer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread, self.threads_per_warp * len(self.rht_warp_id))
                rht_d_pipeline = pipeline.PipelineTmaStore.create(num_stages=self.num_d_stage, producer_group=rht_d_producer_group)

                tile_info = cute.make_rmem_tensor((4,), cutlass.Int32)
                tile_info_consumer_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.num_tile_stage)
                tile_info_pipeline.consumer_wait(tile_info_consumer_state)
                for idx in cutlass.range(4, unroll_full=True):
                    tile_info[idx] = sInfo[(idx, tile_info_consumer_state.index)]
                is_valid_tile = tile_info[0] >= cutlass.Int32(0)
                cute.arch.fence_proxy("async.shared", space="cta")
                tile_info_pipeline.consumer_release(tile_info_consumer_state)
                tile_info_consumer_state.advance()

                num_prev_d_subtiles = cutlass.Int32(0)
                # Mirror the act warps' per-tile subtile-column reversal (overlapping_accum phase): their first tile
                # runs with acc phase 0 => reversed, then it toggles every tile.
                rht_reverse = cutlass.Boolean(True)
                while is_valid_tile:
                    rht_work_tile_info = MoEWorkTileInfo(
                        expert_idx=tile_info[0],
                        tile_m_idx=tile_info[1],
                        tile_n_idx=tile_info[2],
                        k_tile_cnt=tile_info[3],
                    )
                    rht_tile_n_idx = rht_work_tile_info.tile_n_idx
                    rht_ext.update_expert_info(padded_offsets, rht_work_tile_info.expert_idx)
                    rht_norm_const = rht_norm_const_tensor[rht_work_tile_info.expert_idx]
                    # Expert token offset / count (256-aligned, so the divisions by 16 below are exact)
                    rht_t_off, rht_t_cnt = compute_expert_token_range(padded_offsets, rht_work_tile_info.expert_idx)
                    # global token row of this thread within the expert, then its 16-token block index
                    rht_sf_row = rht_work_tile_info.tile_m_idx * self.cta_tile_shape_mnk[0] + epi_tidx

                    # per-expert dH1 gmem tensor and its TMA partition (mirrors the act warps' D setup)
                    thr_mma_rht_loop = tiled_mma.get_slice(mma_tile_coord_v)
                    real_d_rht, _ = rht_ext.get_gmem_tensor("d", mD_mnl, padded_offsets, rht_work_tile_info)
                    gD_rht_loop = cute.local_tile(real_d_rht, cute.slice_(self.mma_tiler_d, (None, None, 0)), (None, None, None))
                    tCgD_rht_loop = thr_mma_rht_loop.partition_C(gD_rht_loop)
                    _, bSG_sD_rht, bSG_gD_rht_partitioned = epilog_gmem_copy_and_partition(epi_tidx, tma_atom_d, tCgD_rht_loop, epi_tile, sD)
                    rht_mma_tile_coord = (
                        rht_work_tile_info.tile_m_idx // cute.size(tiled_mma.thr_id.shape),
                        rht_work_tile_info.tile_n_idx,
                        0,
                    )
                    bSG_gD_rht = bSG_gD_rht_partitioned[(None, None, None, *rht_mma_tile_coord)]
                    bSG_gD_rht = cute.group_modes(bSG_gD_rht, 1, cute.rank(bSG_gD_rht))

                    subtile_cnt_rht = self.cta_tile_shape_mnk[1] // cute.size(self.epi_tile[1])
                    for subtile_idx in cutlass.range(0, subtile_cnt_rht, 1, unroll=1):
                        pingpong_pipeline.consumer_wait(pingpong_rht_consumer_state)
                        d_buffer = num_prev_d_subtiles % self.num_d_stage
                        real_subtile_idx = subtile_idx
                        if rht_reverse:
                            real_subtile_idx = subtile_cnt_rht - 1 - subtile_idx
                        # Read sD_srelu into registers, then let the act warps overwrite it.
                        rht_ld = load_colwise_pairs_bf16(sD_srelu, d_buffer, epi_tidx)
                        # dH1 TMA store. The acquire leaves at most num_d_stage-1 stores in flight, i.e. waits for the one
                        # that read the stage the act warps write next; every RHT thread waits for that (group barrier)
                        # before the lockstep arrival tells them the stage is free.
                        if warp_idx == self.rht_warp_id[0]:
                            cute.copy(tma_atom_d, bSG_sD_rht[(None, d_buffer)], bSG_gD_rht[(None, real_subtile_idx)])
                            rht_d_pipeline.producer_commit()
                            rht_d_pipeline.producer_acquire()
                        _partial_cta_sync(self.rht_group_barrier)
                        self.epilog_lockstep_barrier.arrive_unaligned()
                        hadamard_rmem_colwise_fwht_quant(
                            rht_ld,
                            d_buffer,
                            epi_tidx,
                            rht_norm_const,
                            None,
                            None,
                            real_subtile_idx * 2 * HADAMARD_SIZE,
                            cutlass.Float8E4M3FN,
                            gRht=mRht_col,
                            seg16=(mD_mnl.shape[1] // HADAMARD_SIZE) * rht_t_off,
                            pitch16=rht_t_cnt // HADAMARD_SIZE,
                            feat0=rht_tile_n_idx * self.cta_tile_shape_mnk_d[1],
                            tok16=(rht_sf_row - epi_tidx) // HADAMARD_SIZE,
                            gSf=mSfRht_col,
                            sign_mask=self.rht_sign_mask,
                        )
                        pingpong_pipeline.consumer_release(pingpong_rht_consumer_state)
                        pingpong_rht_consumer_state.advance()
                        num_prev_d_subtiles = num_prev_d_subtiles + 1

                    rht_reverse = not rht_reverse

                    tile_info_pipeline.consumer_wait(tile_info_consumer_state)
                    for idx in cutlass.range(4, unroll_full=True):
                        tile_info[idx] = sInfo[(idx, tile_info_consumer_state.index)]
                    is_valid_tile = tile_info[0] >= cutlass.Int32(0)
                    cute.arch.fence_proxy("async.shared", space="cta")
                    tile_info_pipeline.consumer_release(tile_info_consumer_state)
                    tile_info_consumer_state.advance()

                rht_d_pipeline.producer_tail()

        # ==============================================================
        # Amax warps: exact post-RHT amax of the dgrad output d (dH1), per expert
        # ==============================================================
        if cutlass.const_expr(self.generate_rht_amax):
            if warp_idx >= self.amax_warp_id[0] and warp_idx <= self.amax_warp_id[-1] and total_token > 0:
                epi_tidx = tidx % 128
                pingpong_amax_consumer_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.num_pingpong_stage)

                tile_info = cute.make_rmem_tensor((4,), cutlass.Int32)
                tile_info_consumer_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.num_tile_stage)
                tile_info_pipeline.consumer_wait(tile_info_consumer_state)
                for idx in cutlass.range(4, unroll_full=True):
                    tile_info[idx] = sInfo[(idx, tile_info_consumer_state.index)]
                is_valid_tile = tile_info[0] >= cutlass.Int32(0)
                cute.arch.fence_proxy("async.shared", space="cta")
                tile_info_pipeline.consumer_release(tile_info_consumer_state)
                tile_info_consumer_state.advance()

                num_prev_amax_subtiles = cutlass.Int32(0)
                while is_valid_tile:
                    amax_expert_idx = tile_info[0]
                    amax_thread = cutlass.Float32(0.0)
                    for subtile_idx in cutlass.range(0, self.cta_tile_shape_mnk[1] // cute.size(self.epi_tile[1]), 1, unroll=1):
                        pingpong_pipeline.consumer_wait(pingpong_amax_consumer_state)
                        d_buffer = num_prev_amax_subtiles % self.num_d_stage
                        # the dgrad output tile (dH1) the act warps staged: its post-RHT amax is the global scale of dH1's own
                        # wgrad quantization. Subtile order does not matter for a max.
                        dh1_ld = load_colwise_pairs_bf16(sD, d_buffer, epi_tidx)
                        self.epilog_lockstep_barrier.arrive_unaligned()
                        amax_thread = fmax(amax_thread, hadamard_rmem_colwise_fwht_amax(dh1_ld, self.rht_sign_mask))
                        pingpong_pipeline.consumer_release(pingpong_amax_consumer_state)
                        pingpong_amax_consumer_state.advance()
                        num_prev_amax_subtiles = num_prev_amax_subtiles + 1

                    # one atomic per warp and tile: the per-expert amax only grows, so order does not matter
                    amax_warp = warp_amax_with_nan(amax_thread)
                    if lane_idx == 0:
                        _ = atomic_max_float32(ptr=mAmaxRht[(amax_expert_idx, None)].iterator.llvm_ptr, value=amax_warp)

                    tile_info_pipeline.consumer_wait(tile_info_consumer_state)
                    for idx in cutlass.range(4, unroll_full=True):
                        tile_info[idx] = sInfo[(idx, tile_info_consumer_state.index)]
                    is_valid_tile = tile_info[0] >= cutlass.Int32(0)
                    cute.arch.fence_proxy("async.shared", space="cta")
                    tile_info_pipeline.consumer_release(tile_info_consumer_state)
                    tile_info_consumer_state.advance()

    kernel.set_name_prefix("cudnn")

    # ------------------------------------------------------------------
    # Internal: create extension based on weight_mode
    # ------------------------------------------------------------------

    @cute.jit
    def _make_extension(self, workspace_ptr):
        if cutlass.const_expr(self.weight_mode == MoEWeightMode.DISCRETE):
            desc_workspace = TensormapWorkspace(workspace_ptr, ["b", "sfb"])
            return DiscreteWeightScaledGemmSchedExtension(
                tensormap_ctor=desc_workspace,
                sf_vec_size=self.sf_vec_size,
            )
        else:
            return ContiguousAndConsistentGroupedGemmSchedExtension(
                sf_vec_size=self.sf_vec_size,
            )
