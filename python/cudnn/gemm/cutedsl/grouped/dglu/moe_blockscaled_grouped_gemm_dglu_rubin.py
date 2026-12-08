# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""
MoE Block-Scaled Grouped GEMM Kernel with dGLU (dSwiGLU/dGeGLU) Backward Fusion.

Supports:
    - Static / Dynamic persistent tile scheduling (MoEPersistentTileScheduler)
    - Dense (contiguous 3-D B) / Discrete (per-expert pointer array B) weight layout
    - FP8/FP4 output quantization with row/column scale factors (SFD)
    - AMAX reduction for FP8 calibration
    - dGLU backward activation fusion (dSwiGLU / dGeGLU)

This module contains only the kernel class.
MoE scheduler components live in moe_persistent_scheduler.py / moe_sched_extension.py / moe_utils.py.
"""

from typing import Literal, Type, Tuple, Union, Optional
from functools import partial

import cuda.bindings.driver as cuda

import cutlass
import cutlass.cute as cute
from cudnn._cutlass_helpers.warp_reduce import warp_amax_with_nan
from cudnn._cutlass_compat import LayoutEnum, SmemAllocator, TmemAllocator, get_smem_capacity_in_bytes, OperandMajorMode
from cudnn.frost.tile_dsl.barrier import named_barrier_sync_unaligned
from cutlass.cute.nvgpu import cpasync, tcgen05
from cutlass.cute.nvgpu.tcgen05 import CollectorOp
from cutlass.cutlass_dsl import T
import cutlass.utils as utils
import cutlass.pipeline as pipeline
import cutlass.utils.blackwell_helpers as sm100_utils
import cutlass.utils.rubin_helpers as sm107_utils
import cutlass.utils.blockscaled_layout as blockscaled_utils
from cutlass.utils.gemm.sm100 import transform_partitioned_tensor_layout

from cutlass.cute.typing import Float32, Int32, AddressSpace
from cutlass._mlir import ir
from cutlass._mlir.dialects import math, llvm
from cutlass._mlir.dialects import vector, arith

from ..canonical import kernel_facing_b, kernel_facing_mx, kernel_facing_prob
from ..glu_layout import interleaved_glu_view, validate_glu_layout
from ..moe_persistent_scheduler import (
    MoEPersistentTileScheduler,
    MoESchedulerParams,
    MoEWorkTileInfo,
)
from ..moe_utils import (
    MoEWeightMode,
    TensormapWorkspace,
    store_tma_desc,
)
from ..moe_sched_extension import (
    DiscreteWeightScaledGemmSchedExtension,
    ContiguousAndConsistentGroupedGemmSchedExtension,
)
from ..moe_kernel_helpers import (
    fmin,
    fmax,
    fmin_bf16x2,
    fmax_bf16x2,
    atomic_max_float32,
    atomic_add_float32,
    sigmoid_f32,
    get_dtype_rcp_limits,
    get_amax_smem_size,
    can_implement,
    is_valid_dtypes_and_scale_factor_vec_size,
    is_valid_layouts,
    is_valid_mma_tiler_and_cluster_shape,
    is_valid_tensor_alignment,
    compute_grid,
)
from ..moe_streaming_input_block_tile_scheduler import MoEInputBlockSignalSchedulerParams, StreamingInputSignalMixin
from ..compact_sfa_sf_warp import CompactSfaTmem128Mixin, check_compact_sfa_options
from cudnn.frost.tile_dsl.consume import release_zero


def atomic_add_bf16x2(ptr, val_fp32_lo, val_fp32_hi, *, loc=None, ip=None):
    """Packed BF16x2 atomic reduction to global memory."""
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


class BlockScaledMoEGroupedGemmDgluKernel(StreamingInputSignalMixin, CompactSfaTmem128Mixin):
    """Block-scaled grouped GEMM kernel with MoE tile scheduling and dGLU backward fusion.

    Supports both dense and discrete weight layouts, static and dynamic
    scheduling, and quantized output with row/column scale factors.

    This version uses a fixed padding size (FIX_PAD_SIZE=256) that is decoupled from the kernel's tile size,
    allowing users to pad their tensors without knowing the specific kernel implementation details.

    :param sf_vec_size: Scalefactor vector size.
    :type sf_vec_size: int
    :param mma_tiler_mn: Shape of the Matrix Multiply-Accumulate (MMA) tile (M,N)
    :type mma_tiler_mn: Tuple[int, int]
    :param cluster_shape_mn: Cluster dimensions (M,N) for parallel processing
    :type cluster_shape_mn: Tuple[int, int]

    :note: In current version, A and B tensor must have the same data type
        - i.e., Float8E4M3FN for A and Float8E5M2 for B is not supported

    :note: Supported combinations of A/B data types, SF data typs and SF vector size:
        - MXF8: A/B: Float8E5M2/Float8E4M3FN + SF: Float8E8M0FNU + sf_vec_size: 32
        - MXF4: A/B: Float4E2M1FN + SF: Float8E8M0FNU + sf_vec_size: 32
        - NVF4: A/B: Float4E2M1FN + SF: Float8E8M0FNU/Float8E4M3FN/FloatNV8E5M3FNU + sf_vec_size: 16

    :note: FloatNV8E5M3FNU scale factors are Rubin-only and reachable solely through
        the FP4xFP4 atom (SM107MmaMXF4NVF4Op); the FP8 atom accepts Float8E8M0FNU only.
        torch has no e5m3 dtype, so the frontend passes such scale factors as
        torch.float8_e4m3fn storage and overrides the CuTe element type at compile
        time -- see ``sf_fp8_dtype_override`` in ``_blockscaled_api.py``.
        ``can_implement`` below does not model this: it reports E5M3 as unsupported
        because its shared validator is arch-agnostic and other callers are SM100,
        where E5M3 scales really are invalid. The block-scaled API validates the
        combination itself and never calls ``can_implement``.

    :note: Supported accumulator data types:
        - Float32

    :note: Supported D data types:
        - BFloat16
        - Float8E4M3FN/Float8E5M2

    :note: Constraints:
        - MMA tiler M must be 128 or 256 (use_2cta_instrs)
        - MMA tiler N must be 64/128/192/256
        - Cluster shape M must be multiple of 2 if Mma tiler M is 256
        - Cluster shape M/N must be positive and power of 2, total cluster size <= 16
        - Also, Cluster shape M/N must be <= 4 for scale factor multicasts due to limited size of scale factors
        - FIX_PAD_SIZE (256) must be divisible by mma_tiler_mn[0]
        - m_aligned parameter in create_mask() MUST equal FIX_PAD_SIZE (256)
        - Each padded_offsets[i] will be a multiple of FIX_PAD_SIZE (guaranteed by m_aligned == FIX_PAD_SIZE)

    :note: New Interface (padded_offsets):
        Instead of tile_idx_to_expert_idx, num_non_exiting_tiles, and m_split_cumsum, users now provide:
        - padded_offsets: shape (expert_cnt,), where padded_offsets[i] is the end position
          of expert[i] in the padded A tensor.
        - Expert i processes A[padded_offsets[i-1]:padded_offsets[i], :] (with padded_offsets[-1]=0)

    :param streaming_signal_capacity, use_pdl, launch_pdl_dependents_at_entry: a streaming input producer of A (the
        dispatched output gradient) and its scales; see docs/operations/moe/streaming_signal_contract.md (section 4a).
    :param compact_sfa_sf_warp: ``sfa`` is compact E8M0 rows ``[M, K / 32]`` (as a backward dispatch delivers dY's
        scales), not SF atoms; the same option as the SM100 kernels'.  On SM107 the TMA warp loads the rows and the MMA
        reads them in the 128-lane SFA TMEM layout, as in the Rubin GLU kernel (``CompactSfaTmem128Mixin``), on a
        128-deep K tile.  MXFP8 only; requires cluster (2, 1) with the 2-CTA MMA, no B-reuse and ``K % 512 == 0``.
    :param deterministic: Write ``dprob`` into one slot per N-tile, ``(valid_m, n_slots, 1)``, for
        the caller to reduce in a fixed order; see docs/operations/gemm_fusions/grouped_gemm_dglu.md.
    """

    # Fixed pad size for user-side padding (decoupled from kernel tile size)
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
        act_func: str,
    ) -> bool:
        FPS = BlockScaledMoEGroupedGemmDgluKernel.FIX_PAD_SIZE
        # B-reuse case: 2CTA + mma_tiler_mn[0] = 512 (two 256-M instructions per tile)
        if use_2cta_instrs and mma_tiler_mn[0] == 512:
            if not is_valid_dtypes_and_scale_factor_vec_size(ab_dtype, sf_dtype, sf_vec_size, acc_dtype, d_dtype):
                return False
            if not is_valid_layouts(ab_dtype, d_dtype, a_major, b_major, cd_major):
                return False
            if not is_valid_tensor_alignment(m, n, k, l, ab_dtype, d_dtype, a_major, b_major, cd_major):
                return False
            # Tile N must be 192 or 256
            if mma_tiler_mn[1] not in {192, 256}:
                return False
            # Culster M must be a multiple of 2. For cluster M=1, we don't have test it yet.
            if cluster_shape_mn[0] % 2 != 0:
                return False
            if m_aligned % mma_tiler_mn[0] != 0:
                return False
            if m % mma_tiler_mn[0] != 0:
                return False
            if act_func not in ["dswiglu", "dgeglu"]:
                return False
            return True
        # Allow N=192 in addition to the shared helper's N=256-only constraint.
        if mma_tiler_mn[1] == 192:
            if m_aligned != FPS:
                return False
            if ab_dtype.width == 8:
                return False
            if not is_valid_dtypes_and_scale_factor_vec_size(ab_dtype, sf_dtype, sf_vec_size, acc_dtype, d_dtype):
                return False
            if not is_valid_layouts(ab_dtype, d_dtype, a_major, b_major, cd_major):
                return False
            if not is_valid_tensor_alignment(m, n, k, l, ab_dtype, d_dtype, a_major, b_major, cd_major):
                return False
            if not (a_major == "k" and b_major == "k"):
                return False
            if n % 64 != 0 or m % 256 != 0:
                return False
            if not (use_2cta_instrs and mma_tiler_mn[0] == 256):
                return False
            if cluster_shape_mn[0] % 2 != 0:
                return False
            return True
        result = True
        if m_aligned != FPS:
            result = False
        if not is_valid_dtypes_and_scale_factor_vec_size(ab_dtype, sf_dtype, sf_vec_size, acc_dtype, d_dtype):
            result = False
        if not is_valid_layouts(ab_dtype, d_dtype, a_major, b_major, cd_major):
            result = False
        if not is_valid_mma_tiler_and_cluster_shape(use_2cta_instrs, mma_tiler_mn, cluster_shape_mn, m_aligned, FPS):
            result = False
        if not is_valid_tensor_alignment(m, n, k, l, ab_dtype, d_dtype, a_major, b_major, cd_major):
            result = False
        if not (a_major == "k"):
            result = False
        if act_func not in ["dswiglu", "dgeglu"]:
            result = False
        return result

    def __init__(
        self,
        sf_vec_size: int,
        acc_dtype: Type[cutlass.Numeric],
        use_2cta_instrs: bool,
        mma_tiler_mn: Tuple[int, int],
        cluster_shape_mn: Tuple[int, int],
        vectorized_f32: bool,
        discrete_col_sfd: bool,
        expert_cnt: int,
        weight_mode: MoEWeightMode = MoEWeightMode.DISCRETE,
        use_dynamic_sched: bool = False,
        act_func: str = "dswiglu",
        sf_fp8_dtype_override: Optional[Literal["e5m3"]] = None,
        use_single_group_runtime_offsets: bool = False,
        streaming_signal_capacity: Optional[int] = None,
        use_pdl: bool = False,
        launch_pdl_dependents_at_entry: bool = False,
        compact_sfa_sf_warp: bool = False,
        deterministic: bool = False,
        glu_layout: str = "interleaved_32",
    ):
        """Initializes the configuration for a Blackwell blockscaled grouped GEMM dGLU kernel.

        This configuration includes several key aspects:

        1.  MMA Instruction Settings (tcgen05):
            - acc_dtype: Data types for MMA accumulator.
            - mma_tiler_mn: The (M, N) shape of the MMA instruction tiler.
            - use_2cta_instrs: Boolean indicating if the tcgen05 MMA variant
              with cta_group=2 should be used.

        2.  Cluster Shape:
            - cluster_shape_mn: The (ClusterM, ClusterN) shape of the CTA cluster.

        3.  Expert Count:
            - expert_cnt: Number of experts for MoE grouped GEMM.

        4.  MoE Tile Scheduling:
            - Uses MoEPersistentTileScheduler for tile iteration across experts
            - Expert lookup is handled by the scheduler (cached O(1) fast path)

        :param acc_dtype: Data type of the accumulator.
        :type acc_dtype: type[cutlass.Numeric]
        :param mma_tiler_mn: Tuple (M, N) shape of the MMA instruction.
        :type mma_tiler_mn: Tuple[int, int]
        :param use_2cta_instrs: Boolean, True to use cta_group=2 MMA variant.
        :type use_2cta_instrs: bool
        :param cluster_shape_mn: Tuple (ClusterM, ClusterN) shape of the cluster.
        :type cluster_shape_mn: Tuple[int, int]
        :param expert_cnt: Number of experts (compile-time constant).
        :type expert_cnt: int
        :param sf_fp8_dtype_override: Reinterpret the FP8-format block scale factors
            as E5M3 instead of the E4M3 implied by their storage dtype. ``None``
            (default) leaves the format inferred, as every caller did before this
            knob existed. ``"e5m3"`` requires Rubin and the NVFP4 recipe, and the
            scale tensors are still supplied as ``torch.float8_e4m3fn`` because
            torch has no e5m3 dtype -- only the CuTe element type is overridden.
        :type sf_fp8_dtype_override: Optional[Literal["e5m3"]]

        :raises ValueError: If FIX_PAD_SIZE is not divisible by mma_tiler_mn[0].
        """
        # Hardware MMA instruction M: 2CTA → 256, 1CTA → 128
        mma_inst_m = 256 if use_2cta_instrs else 128
        enable_breuse = mma_tiler_mn[0] // mma_inst_m == 2
        if enable_breuse:
            if mma_tiler_mn[0] % self.FIX_PAD_SIZE != 0:
                raise ValueError(
                    f"mma_tiler_mn[0] ({mma_tiler_mn[0]}) must be a multiple of "
                    f"FIX_PAD_SIZE ({self.FIX_PAD_SIZE}) for breuse. "
                    f"Also ensure callers use m_aligned=mma_tiler_mn[0] (={mma_tiler_mn[0]})."
                )
        else:
            cta_tile_m = mma_tiler_mn[0] // (2 if use_2cta_instrs else 1)
            if self.FIX_PAD_SIZE % cta_tile_m != 0:
                raise ValueError(
                    f"FIX_PAD_SIZE ({self.FIX_PAD_SIZE}) must be divisible by "
                    f"cta_tile_m ({cta_tile_m}). "
                    f"Supported mma_tiler_mn[0] values: 128, 256, 512."
                )
        if expert_cnt > 1024:
            raise ValueError("Expert count > 1024 is not supported.")
        if use_single_group_runtime_offsets and expert_cnt != 1:
            raise ValueError("use_single_group_runtime_offsets requires exactly one expert")
        if not isinstance(weight_mode, MoEWeightMode):
            raise TypeError(f"weight_mode must be a MoEWeightMode, got {type(weight_mode)}")
        self.init_streaming_input_signal(
            streaming_signal_capacity,
            use_dynamic_sched=use_dynamic_sched,
            use_2cta_instrs=use_2cta_instrs,
            cluster_shape_mn=cluster_shape_mn,
            unmet_requirement=(
                None
                if weight_mode == MoEWeightMode.DENSE and not use_single_group_runtime_offsets and not enable_breuse
                else "dense weights, padded_offsets in global memory and no B-reuse"
            ),
            use_pdl=use_pdl,
            launch_pdl_dependents_at_entry=launch_pdl_dependents_at_entry,
            launches_helper=weight_mode == MoEWeightMode.DISCRETE or (use_dynamic_sched and streaming_signal_capacity is None),
        )
        check_compact_sfa_options(compact_sfa_sf_warp, sf_vec_size, use_2cta_instrs, cluster_shape_mn)
        if compact_sfa_sf_warp and enable_breuse:
            raise ValueError("compact_sfa_sf_warp requires no B-reuse (mma_tiler_mn[0] == 256)")
        self.compact_sfa_sf_warp = compact_sfa_sf_warp

        self.glu_layout = validate_glu_layout(glu_layout)
        if self.glu_layout == "gate_then_up" and (mma_tiler_mn[1] != 256 or enable_breuse):
            raise ValueError("Rubin gate_then_up requires tile N=256 and no B-reuse")
        self.sf_vec_size = sf_vec_size
        self.sf_dtype_override: Optional[Type[cutlass.Numeric]] = cutlass.FloatNV8E5M3FNU if sf_fp8_dtype_override == "e5m3" else None
        self.expert_cnt = expert_cnt
        self.use_single_group_runtime_offsets = use_single_group_runtime_offsets
        self.deterministic = deterministic
        self.acc_dtype: Type[cutlass.Numeric] = acc_dtype
        self.use_2cta_instrs = use_2cta_instrs
        self.cluster_shape_mn = cluster_shape_mn
        # K dimension is deferred in _setup_attributes
        self.mma_tiler = (*mma_tiler_mn, 1)
        # B-reuse: enabled when the mma_tiler M is 2× the hardware instruction M
        self.enable_breuse = enable_breuse

        self.cta_group = tcgen05.CtaGroup.TWO if use_2cta_instrs else tcgen05.CtaGroup.ONE

        self.occupancy = 1
        self.epilog_warp_id = (0, 1, 2, 3)
        self.mma_warp_id = 4
        self.tma_warp_id = 5
        self.epilog_load_tma_id = 6
        self.sched_warp_id = 7
        self.threads_per_warp = 32
        self.threads_per_cta = self.threads_per_warp * len(
            (
                *self.epilog_warp_id,
                self.mma_warp_id,
                self.tma_warp_id,
                self.epilog_load_tma_id,
                self.sched_warp_id,
            )
        )
        self.threads_wo_sched = self.threads_per_warp * len(
            (
                *self.epilog_warp_id,
                self.mma_warp_id,
                self.tma_warp_id,
                self.epilog_load_tma_id,
            )
        )

        # Set barrier for cta sync, epilogue sync and tmem ptr sync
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
        self.num_smem_capacity = get_smem_capacity_in_bytes("sm_107")
        self.num_tmem_alloc_cols = cute.arch.get_max_tmem_alloc_cols("sm_107")

        self.vectorized_f32 = vectorized_f32
        self.use_dynamic_sched = use_dynamic_sched

        # Amax reduction configuration
        self.num_epilog_warps = len(self.epilog_warp_id)

        self.discrete_col_sfd = discrete_col_sfd
        self.weight_mode = weight_mode

        self.act_func = act_func

    def _get_mma_permutation_mnk(self, mma_inst_shape_mnk):
        """Return MMA permutation for the Bkeep-Breuse pattern (2CTA only).
        Only active when enable_breuse=True to avoid breaking the TMA atom
        setup for the non-breuse 2CTA case.
        """
        if cutlass.const_expr(self.use_2cta_instrs and self.enable_breuse):
            m_layout = cute.make_layout(
                shape=(mma_inst_shape_mnk[0] // 2, 2, 2),
                stride=(1, mma_inst_shape_mnk[0], mma_inst_shape_mnk[0] // 2),
            )
            return (m_layout, mma_inst_shape_mnk[1], mma_inst_shape_mnk[2])
        return (1, 1, 1)

    def _setup_attributes(self):
        """Set up configurations that are dependent on GEMM inputs

        This method configures various attributes based on the input tensor properties
        (data types, leading dimensions) and kernel settings:
        - Configuring tiled MMA
        - Computing MMA/cluster/tile shapes
        - Computing cluster layout
        - Computing multicast CTAs for A/B
        - Computing epilogue subtile
        - Setting up A/B/D stage counts in shared memory
        - Computing A/B/D shared memory layout
        - Computing tensor memory allocation columns
        """

        # Hardware MMA instruction M: 2CTA → 256, 1CTA → 128
        mma_inst_m = 256 if self.use_2cta_instrs else 128
        self.mma_inst_shape_mn = (mma_inst_m, self.mma_tiler[1])
        # (CTA_Tile_Shape_M, Round_Up(MMA_Tile_Shape_N, 128), MMA_Inst_Shape_K)
        self.mma_inst_shape_mn_sfb = (
            self.mma_inst_shape_mn[0] // (2 if self.use_2cta_instrs else 1),
            cute.round_up(self.mma_inst_shape_mn[1], 128),
        )

        # K dim of the MMA instruction shape on Rubin sm107:
        #  - SM107MmaMXF4NVF4Op (FP4 x FP4) requires K=128
        #  - SM107BlockScaledMmaMXF8F6F4Op (FP8 or mixed) requires K=64
        mma_inst_k = 128 if (self.a_dtype.width == 4 and self.b_dtype.width == 4) else 64
        mma_inst_shape_mnk = (*self.mma_inst_shape_mn, mma_inst_k)
        mma_inst_shape_mnk_sfb = (*self.mma_inst_shape_mn_sfb, mma_inst_k)

        atom_layout_mnk = (1, 1, 1)
        permutation_mnk = self._get_mma_permutation_mnk(mma_inst_shape_mnk)

        # Configure tiled mma (Rubin sm107)
        tiled_mma = sm107_utils.make_blockscaled_trivial_tiled_mma(
            self.a_dtype,
            self.b_dtype,
            self.a_major_mode,
            self.b_major_mode,
            self.sf_dtype,
            self.sf_vec_size,
            self.cta_group,
            mma_inst_shape_mnk,
            a_collector_op=CollectorOp.DISCARD,
            b_collector_op=CollectorOp.DISCARD,
            atom_layout_mnk=atom_layout_mnk,
            permutation_mnk=permutation_mnk,
        )

        tiled_mma_sfb = sm107_utils.make_blockscaled_trivial_tiled_mma(
            self.a_dtype,
            self.b_dtype,
            self.a_major_mode,
            self.b_major_mode,
            self.sf_dtype,
            self.sf_vec_size,
            cute.nvgpu.tcgen05.CtaGroup.ONE,
            mma_inst_shape_mnk_sfb,
        )

        # Compute mma/cluster/tile shapes
        mma_inst_shape_k = cute.size(tiled_mma.shape_mnk, mode=[2])
        # compact_sfa_sf_warp: MXFP8 also on a 128-deep K tile, 4 scale bytes per row (the box sizes).
        mma_inst_tile_k = 2 if (self.a_dtype.width == 4 and self.sf_vec_size == 16) or (self.compact_sfa_sf_warp and self.a_dtype.width == 8) else 4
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
            self.mma_tiler[0],
            self.mma_inst_shape_mn[1],
            mma_inst_shape_k * mma_inst_tile_k,
        )
        self.cta_tile_shape_mnk_d = (
            self.mma_tiler_d[0] // cute.size(tiled_mma.thr_id.shape),
            self.mma_tiler_d[1],
            self.mma_tiler_d[2],
        )
        # Compute cluster layout
        self.cluster_layout_vmnk = cute.tiled_divide(
            cute.make_layout((*self.cluster_shape_mn, 1)),
            (tiled_mma.thr_id.shape,),
        )

        self.cluster_layout_sfb_vmnk = cute.tiled_divide(
            cute.make_layout((*self.cluster_shape_mn, 1)),
            (tiled_mma_sfb.thr_id.shape,),
        )

        # Compute number of multicast CTAs for A/B
        self.num_mcast_ctas_a = cute.size(self.cluster_layout_vmnk.shape[2])
        self.num_mcast_ctas_b = cute.size(self.cluster_layout_vmnk.shape[1])
        self.is_a_mcast = self.num_mcast_ctas_a > 1
        self.is_b_mcast = self.num_mcast_ctas_b > 1

        # Set epilogue subtile
        self.epi_tile = (128, 32)
        self.epi_tile_cnt = (
            self.cta_tile_shape_mnk_d[0] // self.epi_tile[0],
            self.cta_tile_shape_mnk_d[1] // self.epi_tile[1],
        )

        # enable direct store D. Currently, it is disabled, could be enabled in the future.
        self.store_d_directly = False

        # Setup A/B/D/Scale stage count in shared memory and ACC stage count in tensor memory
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
            self.store_d_directly,
            self.generate_dbias,
            self.enable_breuse,
            # The h output's column scale scratch: 64 FP32 per epilogue warp.
            4 * 64 * self.num_epilog_warps if self.generate_h else 0,
        )
        self.compact_sfa_setup_stages()

        # Compute A/B/D/Scale shared memory layout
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

        if cutlass.const_expr(not self.store_d_directly):
            self.d_smem_layout_staged = sm100_utils.make_smem_layout_epi(
                self.d_dtype,
                self.d_layout,
                self.epi_tile,
                self.num_d_stage,
            )
        else:
            self.d_smem_layout_staged = sm100_utils.make_smem_layout_epi(
                self.d_dtype,
                self.d_layout,
                self.epi_tile,
                1,
            )

        # For breuse+N=192 or N=256, override num_acc_stage=1
        if self.enable_breuse and self.mma_tiler[1] in {192, 256}:
            self.num_acc_stage = 1

        # Overlap and double buffer accumulator when num_acc_stage == 1. (Reserved for N=192 / NVFP4)
        self.overlapping_accum = self.num_acc_stage == 1 and self.mma_tiler[1] == 256 and not self.enable_breuse
        # overlapping_accum reverses the subtile loop on alternate tiles, so only then does a
        # running dprob sum see a varying order.
        self.dprob_slot_parking = self.deterministic and self.overlapping_accum

        # Use ptx fp8 fp32 convert
        self.use_fp8_ptx_cvt = True

        # Compute number of TMEM columns for SFA/SFB/Accumulator.
        sf_atom_mn = 32
        sf_pack_factor = 32 // self.sf_vec_size
        self.num_sfa_tmem_cols = (self.cta_tile_shape_mnk[0] // sf_atom_mn) * mma_inst_tile_k * sf_pack_factor
        self.num_sfb_tmem_cols = (self.cta_tile_shape_mnk_sfb[1] // sf_atom_mn) * mma_inst_tile_k * sf_pack_factor
        self.num_sf_tmem_cols = self.num_sfa_tmem_cols + self.num_sfb_tmem_cols
        if self.enable_breuse:
            self.num_accumulator_tmem_cols = self.cta_tile_shape_mnk[1] * self.num_acc_stage * 2
        elif self.overlapping_accum:
            self.num_accumulator_tmem_cols = self.cta_tile_shape_mnk[1] * 2 - self.num_sf_tmem_cols
        else:
            self.num_accumulator_tmem_cols = self.cta_tile_shape_mnk[1] * self.num_acc_stage
        if self.cta_tile_shape_mnk[1] == 192 and not self.enable_breuse:
            self.num_accumulator_tmem_cols = self.num_tmem_alloc_cols - self.num_sf_tmem_cols
            self.num_accumulator_tmem_stride = self.num_accumulator_tmem_cols - 192
        else:
            self.num_accumulator_tmem_stride = self.num_accumulator_tmem_cols

        self.epi_tile_n_required = cute.size(self.epi_tile[1])
        # Only when overlapping_accum is enabled, we need to release accumulator buffer early in epilogue
        self.iter_acc_early_release_in_epilogue = (self.num_sf_tmem_cols + self.epi_tile_n_required - 1) // self.epi_tile_n_required - 1

    def get_desc_workspace_bytes(self) -> int:
        """Return descriptor workspace size in bytes."""
        if self.weight_mode == MoEWeightMode.DISCRETE:
            from ..moe_utils import DiscreteWeightTensormapConstructor

            return DiscreteWeightTensormapConstructor.get_workspace_size(self.expert_cnt)
        return 0

    def get_workspace_bytes(self) -> int:
        """Return descriptor workspace plus optional dynamic scheduler state."""
        desc_workspace_bytes = self.get_desc_workspace_bytes()
        dynamic_sched_bytes = 4 if self.use_dynamic_sched else 0
        return desc_workspace_bytes + dynamic_sched_bytes + self.streaming_input_workspace_bytes()

    @cute.jit
    def _get_sched_counter_ptr(self, workspace_ptr):
        counter_addr = workspace_ptr.toint() + self.get_desc_workspace_bytes()
        return cute.make_ptr(
            cutlass.Int32,
            counter_addr,
            AddressSpace.gmem,
            assumed_align=4,
        )

    @cute.kernel
    def helper_kernel(
        self,
        ptrs_b: cute.Pointer,  # Device pointer to int64[expert_cnt] array of B addresses
        ptrs_sfb: cute.Pointer,  # Device pointer to int64[expert_cnt] array of SFB addresses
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
        """Pre-main-kernel initialization.

        Launched with grid=(expert_cnt, 1, 1) for discrete mode, or
        grid=(1, 1, 1) for dense+dynamic mode.

        Discrete weight: each block builds B/SFB TMA descriptors for one expert.
        Dynamic sched: block 0 resets the atomic tile counter to 0.
        """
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
                cute.make_layout((n, k, cutlass.Int32(1)), stride=(stride_n, stride_k, c0)),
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
            sfb_layout = blockscaled_utils.tile_atom_to_shape_SF((n, k, cutlass.Int32(1)), self.sf_vec_size)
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

        # The signal scheduler's counter is reset by the caller together with signal[].
        if cutlass.const_expr(self.use_dynamic_sched and not self.use_streaming_signal_sched):
            if expert_idx == cutlass.Int32(0):
                sched_counter = cute.make_tensor(
                    self._get_sched_counter_ptr(workspace_ptr),
                    cute.make_layout(1),
                )
                sched_counter[0] = cutlass.Int32(0)

    helper_kernel.set_name_prefix("cudnn", remove_cutlass_symbol=True)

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
        workspace_ptr,  # Descriptor workspace, plus dynamic scheduler counter when enabled
        c: cute.Tensor,
        d: cute.Tensor,
        d_col: Optional[cute.Tensor],
        sfa: cute.Tensor,
        sfd_row_tensor: Optional[cute.Tensor],
        sfd_col_tensor: Optional[cute.Tensor],
        amax_tensor: Optional[cute.Tensor],
        norm_const_tensor: Optional[cute.Tensor],
        padded_offsets: cute.Tensor,
        alpha: cute.Tensor,
        beta: cute.Tensor,
        prob: cute.Tensor,
        dprob: cute.Tensor,
        linear_offset: Float32,
        dbias_tensor: Optional[cute.Tensor],
        max_active_clusters: cutlass.Constexpr,
        stream: cuda.CUstream,
        epilogue_op: cutlass.Constexpr = lambda x: x,
        geglu_alpha: cutlass.Constexpr = 1.702,
        glu_clamp_max: cutlass.Constexpr = 7.0,
        glu_clamp_min: cutlass.Constexpr = -7.0,
        h_tensor: Optional[cute.Tensor] = None,
        sfh_col_tensor: Optional[cute.Tensor] = None,
    ):
        """Execute the GEMM.

        Dense mode: ``b`` and ``sfb`` are 3-D cute.Tensor (N, K, L).
        Discrete mode: ``b`` and ``sfb`` are cute.Pointer to device int64[]
        arrays of per-expert base addresses; ``n``, ``k``, ``b_stride_size``,
        ``b_major_mode`` describe the uniform per-expert layout.

        For ``act_func == "dgeglu"``, the activation alpha and clamp bounds
        specialize the derivative of the forward activation:

            gate_clamped = min(gate, glu_clamp_max)
            up_clamped = clamp(up, min=glu_clamp_min, max=glu_clamp_max)
            out = gate_clamped * sigmoid(geglu_alpha * gate_clamped)
                  * (up_clamped + linear_offset)

        Clamp derivative masks use the original C values and retain gradients
        at the bounds. The optional probability gradient differentiates the
        routing multiplier, so it is not multiplied by that probability.

        ``d_col`` and ``sfd_col_tensor`` None with an FP8 D: the column-quantized
        D and its scales are not written; the other outputs are unchanged. Giving
        only one of them raises ValueError.

        ``h_tensor`` and ``sfh_col_tensor`` (dswiglu with FP8 dH, both or neither): the epilogue also writes the
        forward activation it recomputes, h = prob * silu(beta * gate) * (beta * up), column-quantized for the FC2
        weight gradient: ``h_tensor`` row-major codes [rows, N] in D's FP8 dtype, each 32-row block of a column scaled
        by one E8M0 scale; ``sfh_col_tensor`` the scales, per expert (rows s .. s + n, n a multiple of 128) in the
        block-scaled MMA scale-factor layout of an N x n operand with K = rows: byte N * s / 32 + (c // 128) * 4 * n +
        (r // 128) * 512 + (c % 32) * 16 + ((c // 32) % 4) * 4 + (r // 32) % 4 for column c and expert-local row r.
        dH and the other outputs are unchanged. Not available with B reuse (``mma_tiler_mn[0]`` twice the MMA
        instruction M).
        """
        a = kernel_facing_mx(a)
        c = kernel_facing_mx(c)
        d = kernel_facing_mx(d)
        d_col = kernel_facing_mx(d_col)
        prob = kernel_facing_prob(prob)
        dprob = kernel_facing_prob(dprob)
        if cutlass.const_expr(self.weight_mode == MoEWeightMode.DENSE):
            b = kernel_facing_b(b, b_major_mode == OperandMajorMode.MN)
        # Setup static attributes before smem/grid/tma computation
        self.a_dtype: Type[cutlass.Numeric] = a.element_type
        self.b_dtype: Type[cutlass.Numeric] = a.element_type  # B must match A dtype
        self.c_dtype: Type[cutlass.Numeric] = c.element_type
        self.d_dtype: Type[cutlass.Numeric] = d.element_type
        # Scale factors may arrive under a stand-in element type: FloatNV8E5M3FNU has
        # no torch dtype and TVM-FFI cannot marshal it, so e5m3 scales are passed as
        # Float8E4M3FN storage of the same width and reinterpreted here. This must
        # happen before _setup_attributes(), which picks the MMA atom off sf_dtype.
        if cutlass.const_expr(self.sf_dtype_override is not None):
            self.sf_dtype: Type[cutlass.Numeric] = self.sf_dtype_override
        else:
            self.sf_dtype: Type[cutlass.Numeric] = sfa.element_type
        self.a_major_mode = LayoutEnum.from_tensor(a).mma_major_mode()

        if cutlass.const_expr(self.weight_mode == MoEWeightMode.DENSE):
            self.b_major_mode = LayoutEnum.from_tensor(b).mma_major_mode()
        else:
            self.b_major_mode = b_major_mode
        self.c_layout = LayoutEnum.from_tensor(c)
        self.d_layout = LayoutEnum.from_tensor(d)

        # dBias configuration
        self.generate_dbias = dbias_tensor is not None
        self.dbias_cross_warp_reduce = self.generate_dbias  # always cross-warp reduce
        self.has_prob = prob is not None
        self.generate_dprob = dprob is not None
        self.generate_h = h_tensor is not None
        h_tensor = kernel_facing_mx(h_tensor)

        # Check if input data types are compatible with MMA instruction
        if cutlass.const_expr(self.a_dtype != self.b_dtype):
            raise TypeError(f"Type must match: {self.a_dtype} != {self.b_dtype}")

        # Setup attributes that dependent on gemm inputs
        self._setup_attributes()
        self.check_compact_sfa_tensors(a)

        # ---- B / SFB setup (mode-dependent) ----
        b_from_call_arg = b
        sfb_from_call_arg = sfb
        if cutlass.const_expr(self.weight_mode == MoEWeightMode.DENSE):
            sfb_layout = blockscaled_utils.tile_atom_to_shape_SF(b.shape, self.sf_vec_size)
            sfb = cute.make_tensor(sfb.iterator, sfb_layout)
        else:
            c0 = cutlass.Int64(0)
            c1_64 = 1
            if cutlass.const_expr(b_major_mode == OperandMajorMode.K):
                b_template_stride = (b_stride_size, c1_64, c0)
            else:
                b_template_stride = (c1_64, b_stride_size, c0)
            b_template_layout = cute.make_layout((n, k, cutlass.Int32(1)), stride=b_template_stride)
            b_ptr_typed = cute.make_ptr(self.b_dtype, b.toint(), AddressSpace.gmem, assumed_align=16)
            b = cute.make_tensor(b_ptr_typed, b_template_layout)

            sfb_ptr_typed = cute.make_ptr(self.sf_dtype, sfb.toint(), AddressSpace.gmem, assumed_align=16)
            sfb_layout = blockscaled_utils.tile_atom_to_shape_SF((n, k, cutlass.Int32(1)), self.sf_vec_size)
            sfb = cute.make_tensor(sfb_ptr_typed, sfb_layout)

        # Setup sfa tensor by filling A tensor to scale factor atom layout
        # ((Atom_M, Rest_M),(Atom_K, Rest_K),RestL)
        if cutlass.const_expr(not self.compact_sfa_sf_warp):
            sfa_layout = blockscaled_utils.tile_atom_to_shape_SF(a.shape, self.sf_vec_size)
            sfa = cute.make_tensor(sfa.iterator, sfa_layout)

        # Compute grid size
        m, n_d, l = cute.shape(d)

        # Setup sfd tensor by filling D tensor to scale factor atom layout
        self.generate_sfd = (
            self.a_dtype in (cutlass.Float8E5M2, cutlass.Float8E4M3FN)
            and self.sf_dtype == cutlass.Float8E8M0FNU
            and self.d_dtype in (cutlass.Float8E5M2, cutlass.Float8E4M3FN)
        )
        # The column-quantized D and its SFD are written when sfd_col_tensor is given.
        self.generate_sfd_col = self.generate_sfd and sfd_col_tensor is not None
        if cutlass.const_expr(self.generate_sfd and (d_col is None) != (sfd_col_tensor is None)):
            raise ValueError("d_col and sfd_col_tensor: give both or neither")
        if cutlass.const_expr(self.generate_h):
            if cutlass.const_expr(sfh_col_tensor is None):
                raise ValueError("h_tensor needs sfh_col_tensor, its column scales")
            if cutlass.const_expr(self.act_func != "dswiglu" or not self.generate_sfd or h_tensor.element_type != self.d_dtype):
                raise ValueError("h: dswiglu with an MXFP8 dH (FP8 D with E8M0 scales), h in D's dtype")
            if cutlass.const_expr(self.enable_breuse):
                raise ValueError("h: not with B reuse (mma_tiler_mn[0] twice the MMA instruction M)")
        # Set per trace, so discrete_col_sfd keeps its constructor value across compiles.
        self.use_discrete_col_sfd = self.generate_sfd_col and self.discrete_col_sfd
        if cutlass.const_expr(self.generate_sfd):
            output_sfd_shape = (m, n_d, l)
            sfd_layout = blockscaled_utils.tile_atom_to_shape_SF(output_sfd_shape, self.sf_vec_size)
            sfd_row_tensor = cute.make_tensor(sfd_row_tensor.iterator, sfd_layout)
        if cutlass.const_expr(self.generate_sfd_col):
            sfd_col_quant_layout = cute.tile_to_shape(
                blockscaled_utils.BlockScaledBasicChunk(self.sf_vec_size, OperandMajorMode.MN).layout,
                output_sfd_shape,
                (1, 2, 3),
            )
            if cutlass.const_expr(self.use_discrete_col_sfd):
                sfd_col_quant_layout = sfd_layout
            sfd_col_tensor = cute.make_tensor(sfd_col_tensor.iterator, sfd_col_quant_layout)

        self.generate_amax = amax_tensor is not None

        # K dim of the MMA instruction shape on Rubin sm107:
        #  - SM107MmaMXF4NVF4Op (FP4 x FP4) requires K=128
        #  - SM107BlockScaledMmaMXF8F6F4Op (FP8 or mixed) requires K=64
        mma_inst_k = 128 if (self.a_dtype.width == 4 and self.b_dtype.width == 4) else 64
        mma_inst_shape_mnk = (*self.mma_inst_shape_mn, mma_inst_k)
        mma_inst_shape_mnk_sfb = (*self.mma_inst_shape_mn_sfb, mma_inst_k)

        atom_layout_mnk = (1, 1, 1)
        permutation_mnk = self._get_mma_permutation_mnk(mma_inst_shape_mnk)

        tiled_mma = sm107_utils.make_blockscaled_trivial_tiled_mma(
            self.a_dtype,
            self.b_dtype,
            self.a_major_mode,
            self.b_major_mode,
            self.sf_dtype,
            self.sf_vec_size,
            self.cta_group,
            mma_inst_shape_mnk,
            a_collector_op=CollectorOp.DISCARD,
            b_collector_op=CollectorOp.DISCARD,
            atom_layout_mnk=atom_layout_mnk,
            permutation_mnk=permutation_mnk,
        )

        tiled_mma_sfb = sm107_utils.make_blockscaled_trivial_tiled_mma(
            self.a_dtype,
            self.b_dtype,
            self.a_major_mode,
            self.b_major_mode,
            self.sf_dtype,
            self.sf_vec_size,
            cute.nvgpu.tcgen05.CtaGroup.ONE,
            mma_inst_shape_mnk_sfb,
        )

        tiled_mma_bkeep = None
        tiled_mma_breuse = None
        if cutlass.const_expr(self.enable_breuse):
            tiled_mma_bkeep = sm107_utils.make_blockscaled_trivial_tiled_mma(
                self.a_dtype,
                self.b_dtype,
                self.a_major_mode,
                self.b_major_mode,
                self.sf_dtype,
                self.sf_vec_size,
                self.cta_group,
                mma_inst_shape_mnk,
                a_collector_op=CollectorOp.DISCARD,
                b_collector_op=CollectorOp.FILL,
                atom_layout_mnk=atom_layout_mnk,
                permutation_mnk=permutation_mnk,
            )
            tiled_mma_bkeep.set(tcgen05.Field.NEGATE_A, False)
            tiled_mma_bkeep.set(tcgen05.Field.NEGATE_B, False)
            tiled_mma_breuse = sm107_utils.make_blockscaled_trivial_tiled_mma(
                self.a_dtype,
                self.b_dtype,
                self.a_major_mode,
                self.b_major_mode,
                self.sf_dtype,
                self.sf_vec_size,
                self.cta_group,
                mma_inst_shape_mnk,
                a_collector_op=CollectorOp.DISCARD,
                b_collector_op=CollectorOp.LASTUSE,
                atom_layout_mnk=atom_layout_mnk,
                permutation_mnk=permutation_mnk,
            )
            tiled_mma_breuse.set(tcgen05.Field.NEGATE_A, False)
            tiled_mma_breuse.set(tcgen05.Field.NEGATE_B, False)

        atom_thr_size = cute.size(tiled_mma.thr_id.shape)

        # Setup TMA load for A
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

        # Setup TMA load for B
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

        # Setup TMA load for SFA
        sfa_op = sm100_utils.cluster_shape_to_tma_atom_A(self.cluster_shape_mn, tiled_mma.thr_id)
        sfa_smem_layout = cute.slice_(self.sfa_smem_layout_staged, (None, None, None, 0))
        if cutlass.const_expr(self.compact_sfa_sf_warp):
            # The compact rows, one 128-row box per load by each CTA (CompactSfaTmem128Mixin).
            tma_atom_sfa, tma_tensor_sfa = self.make_compact_sfa_tma(a, sfa)
        else:
            tma_atom_sfa, tma_tensor_sfa = cute.nvgpu.make_tiled_tma_atom_A(
                sfa_op,
                sfa,
                sfa_smem_layout,
                self.mma_tiler,
                tiled_mma,
                self.cluster_layout_vmnk.shape,
                internal_type=cutlass.Uint16,
            )

        # Setup TMA load for SFB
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

        # N=192: do NOT reshape tma_tensor_sfb here; reshape real_sfb in mainloop.

        a_copy_size = cute.size_in_bytes(self.a_dtype, a_smem_layout)
        b_copy_size = cute.size_in_bytes(self.b_dtype, b_smem_layout)
        # compact_sfa_sf_warp: the boxes land on their own barriers, handed to the full barrier by an arrive.
        sfa_copy_size = 0 if cutlass.const_expr(self.compact_sfa_sf_warp) else cute.size_in_bytes(self.sf_dtype, sfa_smem_layout)
        sfb_copy_size = cute.size_in_bytes(self.sf_dtype, sfb_smem_layout)
        self.num_tma_load_bytes = (a_copy_size + b_copy_size + sfa_copy_size + sfb_copy_size) * atom_thr_size

        # Map saved pre-activations and gradients, not the FC2 GEMM weight.
        if cutlass.const_expr(self.glu_layout == "gate_then_up"):
            c = interleaved_glu_view(c, axis=1)
            d = interleaved_glu_view(d, axis=1)
            if cutlass.const_expr(d_col is not None):
                d_col = interleaved_glu_view(d_col, axis=1)

        # Setup TMA store for C
        c_smem_layout = cute.slice_(self.c_smem_layout_staged, (None, None, 0))
        self.tma_c_load_bytes = cute.size_in_bytes(self.c_dtype, c_smem_layout)
        tma_atom_c, tma_tensor_c = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(),
            c,
            c_smem_layout,
            self.epi_tile,
        )

        # Setup TMA store for D
        tma_atom_d = None
        tma_tensor_d = None
        if cutlass.const_expr(not self.store_d_directly):
            d_smem_layout = cute.slice_(self.d_smem_layout_staged, (None, None, 0))
            tma_atom_d, tma_tensor_d = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileS2GOp(),
                d,
                d_smem_layout,
                self.epi_tile,
            )
        else:
            tma_tensor_d = d

        tma_atom_d_col = None
        tma_tensor_d_col = None
        if cutlass.const_expr(self.generate_sfd_col):
            tma_atom_d_col, tma_tensor_d_col = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileS2GOp(),
                d_col,
                d_smem_layout,
                self.epi_tile,
            )

        n_half = n_d // 2
        sched_params = self.make_streaming_input_sched_params(
            (self.expert_cnt, n_half, cute.size(a.shape, mode=[1])), self.cta_tile_shape_mnk_d, self.cluster_shape_mn, self.use_dynamic_sched
        )
        if cutlass.const_expr(self.use_streaming_signal_sched):
            sched_params, grid = compute_grid(sched_params, max_active_clusters, self.use_2cta_instrs)
        else:
            grid = MoESchedulerParams.get_grid_shape(sched_params, max_active_clusters)

        self.buffer_align_bytes = 1024

        # Define shared storage for kernel
        # sD_col is only needed when generating SFD; use size 0 to avoid wasting smem
        sD_col_size = 0 if not self.generate_sfd else cute.cosize(self.d_smem_layout_staged.outer)
        # sD is not needed when storing D directly (and not generating SFD)
        sD_size = 0 if (not self.generate_sfd and self.store_d_directly) else cute.cosize(self.d_smem_layout_staged.outer)
        SchedulerStorage = MoEPersistentTileScheduler.make_storage_struct(self.num_tile_stage, self.use_dynamic_sched)

        @cute.struct
        class SharedStorage:
            ab_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_ab_stage * 2]
            if cutlass.const_expr(self.compact_sfa_sf_warp):
                # The compact SFA boxes' barriers, one per stage (the TMA warp's alone)
                sfa_rows_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_ab_stage]
            acc_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_acc_stage * 2]
            scheduler: SchedulerStorage
            c_full_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_c_stage]
            c_empty_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_c_stage]
            tmem_dealloc_mbar_ptr: cutlass.Int64
            tmem_holding_buf: cutlass.Int32
            # (EPI_TILE_M, EPI_TILE_N, STAGE)
            sC: cute.struct.Align[
                cute.struct.MemRange[
                    self.c_dtype,
                    cute.cosize(self.c_smem_layout_staged.outer),
                ],
                self.buffer_align_bytes,
            ]
            sD: cute.struct.Align[
                cute.struct.MemRange[self.d_dtype, sD_size],
                self.buffer_align_bytes,
            ]
            sD_col: cute.struct.Align[
                cute.struct.MemRange[self.d_dtype, sD_col_size],
                self.buffer_align_bytes,
            ]
            # (MMA, MMA_M, MMA_K, STAGE)
            sA: cute.struct.Align[
                cute.struct.MemRange[self.a_dtype, cute.cosize(self.a_smem_layout_staged.outer)],
                self.buffer_align_bytes,
            ]
            # (MMA, MMA_N, MMA_K, STAGE)
            sB: cute.struct.Align[
                cute.struct.MemRange[self.b_dtype, cute.cosize(self.b_smem_layout_staged.outer)],
                self.buffer_align_bytes,
            ]
            # (granularity_m, repeat_m), (granularity_k, repeat_k), num_scale_stage)
            sSFA: cute.struct.Align[
                cute.struct.MemRange[self.sf_dtype, cute.cosize(self.sfa_smem_layout_staged)],
                self.buffer_align_bytes,
            ]
            # (granularity_n, repeat_n), (granularity_k, repeat_k), num_scale_stage)
            sSFB: cute.struct.Align[
                cute.struct.MemRange[self.sf_dtype, cute.cosize(self.sfb_smem_layout_staged)],
                self.buffer_align_bytes,
            ]
            # Amax reduction shared memory (one FP32 per epilogue warp)
            sAmax: cute.struct.Align[
                cute.struct.MemRange[cutlass.Float32, self.num_epilog_warps],
                4,
            ]
            if cutlass.const_expr(self.generate_dbias):
                # dBias SMEM transpose buffer: (128, epi_tile_n*2) col-major FP32
                sDbias: cute.struct.Align[
                    cute.struct.MemRange[
                        cutlass.Float32,
                        128 * self.epi_tile[1] * 2 if self.generate_dbias else 1,
                    ],
                    128 if self.generate_dbias else 4,
                ]
            if cutlass.const_expr(self.generate_h):
                # The h output's column scales: per epilogue warp, 32 column maxima then 32 column scales
                sColScratch: cute.struct.Align[
                    cute.struct.MemRange[cutlass.Float32, 64 * self.num_epilog_warps],
                    16,
                ]

        self.shared_storage = SharedStorage

        # Initialize per-expert B/SFB TMA descriptors in workspace
        b_smem_layout = cute.slice_(self.b_smem_layout_staged, (None, None, None, 0))
        sfb_smem_layout = cute.slice_(self.sfb_smem_layout_staged, (None, None, None, 0))
        _need_helper = cutlass.const_expr(self.weight_mode == MoEWeightMode.DISCRETE or (self.use_dynamic_sched and not self.use_streaming_signal_sched))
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

        # Launch the main kernel
        self.kernel(
            tiled_mma,
            tiled_mma_bkeep,
            tiled_mma_breuse,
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
            sfd_row_tensor,
            sfd_col_tensor,
            norm_const_tensor,
            amax_tensor,
            padded_offsets,
            alpha,
            beta,
            prob,
            dprob,
            linear_offset,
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
            sched_params,
            epilogue_op,
            geglu_alpha,
            glu_clamp_max,
            glu_clamp_min,
            Int32(0) if self.use_streaming_signal_sched else None,
            h_tensor,
            sfh_col_tensor,
        ).launch(
            grid=grid,
            block=[self.threads_per_cta, 1, 1],
            cluster=(*self.cluster_shape_mn, 1),
            max_number_threads=[self.threads_per_cta, 1, 1],
            smem=self.shared_storage.size_in_bytes(),
            stream=stream,
            min_blocks_per_mp=1,
            use_pdl=self.use_pdl,
        )
        return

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

    def mainloop_s2t_copy_and_partition(
        self,
        sSF: cute.Tensor,
        tSF: cute.Tensor,
    ) -> Tuple[cute.TiledCopy, cute.Tensor, cute.Tensor]:
        """
        Make tiledCopy for smem to tmem load for scale factor tensor, then use it to partition smem memory (source) and tensor memory (destination).

        :param sSF: The scale factor tensor in smem
        :type sSF: cute.Tensor
        :param tSF: The scale factor tensor in tmem
        :type tSF: cute.Tensor

        :return: A tuple containing (tiled_copy_s2t, tCsSF_compact_s2t, tCtSF_compact_s2t) where:
            - tiled_copy_s2t: The tiled copy operation for smem to tmem load for scale factor tensor(s2t)
            - tCsSF_compact_s2t: The partitioned scale factor tensor in smem
            - tSF_compact_s2t: The partitioned scale factor tensor in tmem
        :rtype: Tuple[cute.TiledCopy, cute.Tensor, cute.Tensor]
        """
        # (MMA, MMA_MN, MMA_K, STAGE)
        tCsSF_compact = cute.filter_zeros(sSF)
        # (MMA, MMA_MN, MMA_K)
        tCtSF_compact = cute.filter_zeros(tSF)

        # Make S2T CopyAtom and tiledCopy
        copy_atom_s2t = cute.make_copy_atom(
            tcgen05.Cp4x32x128bOp(self.cta_group),
            self.sf_dtype,
        )
        tiled_copy_s2t = tcgen05.make_s2t_copy(copy_atom_s2t, tCtSF_compact)
        thr_copy_s2t = tiled_copy_s2t.get_slice(0)

        def _append_mn_broadcast_mode(smem_layout: cute.Layout):
            mn_dim = cute.get(smem_layout, mode=[0, 0])
            mn_dim = cute.append(mn_dim, cute.make_layout((4), stride=(0)))
            layout = cute.append(cute.group_modes(mn_dim, 0), cute.get(smem_layout, mode=[0, 1]))
            layout = cute.append(cute.group_modes(layout, 0), cute.get(smem_layout, mode=[1]))
            layout = cute.append(layout, cute.get(smem_layout, mode=[2]))
            layout = cute.append(layout, cute.get(smem_layout, mode=[3]))
            return layout

        tCsSF_compact_bcast = cute.make_tensor(tCsSF_compact.iterator, _append_mn_broadcast_mode(tCsSF_compact.layout))

        # ((ATOM_V, REST_V), Rest_Tiler, MMA_MN, MMA_K, STAGE)
        tCsSF_compact_s2t_ = thr_copy_s2t.partition_S(tCsSF_compact_bcast)
        # ((ATOM_V, REST_V), Rest_Tiler, MMA_MN, MMA_K, STAGE)
        tCsSF_compact_s2t = tcgen05.get_s2t_smem_desc_tensor(tiled_copy_s2t, tCsSF_compact_s2t_)
        # ((ATOM_V, REST_V), Rest_Tiler, MMA_MN, MMA_K)
        tCtSF_compact_s2t = thr_copy_s2t.partition_D(tCtSF_compact)

        return tiled_copy_s2t, tCsSF_compact_s2t, tCtSF_compact_s2t

    @cute.jit
    def amax_reduction_per_thread(self, vec_fp32, amax_fp32) -> None:
        vec_fp32_ssa = vec_fp32
        abs_acc_values_ir = cutlass._mlir.dialects.math.absf(vec_fp32_ssa.ir_value())
        abs_acc_values = type(vec_fp32_ssa)(abs_acc_values_ir, vec_fp32_ssa.shape, vec_fp32_ssa.dtype)
        subtile_amax = abs_acc_values.reduce(cute.ReductionOp.MAX, cutlass.Float32(0.0), 0)
        return cute.arch.fmax(amax_fp32, subtile_amax)

    @cute.jit
    def amax_reduction_per_warp_and_cta(self, amax_fp32, warp_idx, amax_smem, amax_gmem) -> None:
        # Warp-level reduction using wrapper function
        warp_amax = warp_amax_with_nan(amax_fp32)
        # Each epilogue warp's lane 0 writes warp amax to shared memory
        lane_idx = cute.arch.thread_idx()[0] % 32
        if lane_idx == 0:
            amax_smem[warp_idx] = cutlass.Float32(warp_amax)

        # Ensure all epilogue warps complete their writes before block reduction
        named_barrier_sync_unaligned(self.epilog_sync_barrier.barrier_id, self.epilog_sync_barrier.num_threads)

        # Block-level reduction: only first epilogue warp's lane 0 handles this
        if warp_idx == self.epilog_warp_id[0] and lane_idx == 0:
            block_amax = cutlass.Float32(0.0)
            for i in cutlass.range(self.num_epilog_warps):
                warp_amax_val = amax_smem[i]
                block_amax = cute.arch.fmax(block_amax, warp_amax_val)

            # Global atomic max (accumulates across all tiles for final tensor amax)
            _ = atomic_max_float32(ptr=amax_gmem, value=block_amax)

        # Ensure all epilogue warps complete their writes before global reduction
        named_barrier_sync_unaligned(self.epilog_sync_barrier.barrier_id, self.epilog_sync_barrier.num_threads)

    @cute.jit
    def cvt_f32x4_to_f8x4_pack_i32(self, fp32x4, fp8_type, loc=None, ip=None):
        fp32x4 = fp32x4.load()
        src_vec4 = fp32x4.ir_value(loc=loc, ip=ip) if hasattr(fp32x4, "ir_value") else fp32x4

        src0 = Float32(vector.extract(src_vec4, [], [0])).ir_value(loc=loc, ip=ip)
        src1 = Float32(vector.extract(src_vec4, [], [1])).ir_value(loc=loc, ip=ip)
        src2 = Float32(vector.extract(src_vec4, [], [2])).ir_value(loc=loc, ip=ip)
        src3 = Float32(vector.extract(src_vec4, [], [3])).ir_value(loc=loc, ip=ip)

        cvt_instruction = ""
        if cutlass.const_expr(fp8_type == cutlass.Float8E8M0FNU):
            cvt_instruction = "cvt.rp.satfinite.ue8m0x2.f32"
        elif cutlass.const_expr(fp8_type == cutlass.Float8E4M3FN):
            cvt_instruction = "cvt.rn.satfinite.e4m3x2.f32"
        else:
            with cute.arch.elect_one():
                cute.printf("error: unsupported fp8 element type")
            return

        asm_tmpl = (
            "{\n"
            "  .reg .b16 lo;\n"
            "  .reg .b16 hi;\n"
            f"  {cvt_instruction} lo, $2, $1;\n"
            f"  {cvt_instruction} hi, $4, $3;\n"
            "  mov.b32 $0, {lo, hi};\n"
            "}"
        )
        packed_i32 = llvm.inline_asm(
            T.i32(),
            [src0, src1, src2, src3],
            asm_tmpl,
            "=r,f,f,f,f",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
        )

        return packed_i32

    @cute.jit
    def cvt_f32x4_to_f8x4(self, fp32x4, fp8x4, loc=None, ip=None):
        packed_i32 = self.cvt_f32x4_to_f8x4_pack_i32(fp32x4, fp8x4.element_type)
        fp8x4_i32 = cute.recast_tensor(fp8x4, cutlass.Int32)
        fp8x4_i32[0] = cutlass.Int32(packed_i32)
        return

    @cute.jit
    def cvt_f32_to_f8_to_f32(self, fp32x1, fp8_type, loc=None, ip=None):
        src_fp32 = Float32(fp32x1).ir_value(loc=loc, ip=ip)

        cvt_instruction_downcast = ""
        cvt_instruction_upcast = ""
        if cutlass.const_expr(fp8_type == cutlass.Float8E8M0FNU):
            cvt_instruction_downcast = "cvt.rp.satfinite.ue8m0x2.f32"
            cvt_instruction_upcast = "cvt.rn.bf16x2.ue8m0x2"
        elif cutlass.const_expr(fp8_type == cutlass.Float8E4M3FN):
            cvt_instruction_downcast = "cvt.rn.satfinite.e4m3x2.f32"
            cvt_instruction_upcast = "cvt.rn.bf16x2.e4m3x2"
        else:
            with cute.arch.elect_one():
                cute.printf("error: unsupported fp8 element type")
            return

        asm_tmpl = "{\n" "  .reg .b16 bf_lo;\n" f"  {cvt_instruction_downcast} bf_lo, 0f00000000, $1;\n" f"  {cvt_instruction_upcast}  $0, bf_lo;\n" "}"
        packed_i32 = llvm.inline_asm(
            T.i32(),
            [src_fp32],
            asm_tmpl,
            "=r,f",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
        )

        vec_bf16_ty = ir.Type.parse("vector<2xbf16>")
        bf2_lo = llvm.bitcast(vec_bf16_ty, packed_i32, loc=loc, ip=ip)
        h0 = vector.extract(bf2_lo, [], [0], loc=loc, ip=ip)
        dst_f32 = arith.extf(Float32.mlir_type, h0, loc=loc, ip=ip)

        return dst_f32

    @cute.jit
    def quant_sfd_row(
        self,
        tile_idx,
        tiled_copy_r2s,
        src,
        pvscale,
        norm_const,
        rcp_limit,
        tRSrD,
    ) -> None:
        # Get absolute max across a vector and Compute SFD
        tCompute = cute.make_rmem_tensor(src.shape, self.acc_dtype)
        tCompute.store(src)
        tTR_rAcc_frg = cute.logical_divide(tCompute, cute.make_layout(self.sf_vec_size))
        acc_frg = tTR_rAcc_frg.load()
        abs_acc_frg_ir = cutlass._mlir.dialects.math.absf(acc_frg.ir_value())
        abs_acc_frg = type(acc_frg)(abs_acc_frg_ir, acc_frg.shape, acc_frg.dtype)

        avg_fp32 = (
            abs_acc_frg[None, 0].reduce(
                cute.ReductionOp.MAX,
                cutlass.Float32(0.0),
                0,  # Use 0.0 as init for abs values
            )
            * rcp_limit
            * norm_const
        )
        #
        # Manually store pvscale to avoid spilling
        #
        if tile_idx == 0:
            pvscale[None, None, 0][0] = avg_fp32
        elif tile_idx == 1:
            pvscale[None, None, 1][0] = avg_fp32
        elif tile_idx == 2:
            pvscale[None, None, 2][0] = avg_fp32
        elif tile_idx == 3:
            pvscale[None, None, 3][0] = avg_fp32

        #
        # Compute quantized output values and convert to D type
        #
        qpvscale_up = self.cvt_f32_to_f8_to_f32(avg_fp32, self.sf_dtype)

        fp32_max = cutlass.Float32(3.40282346638528859812e38)
        acc_scale = norm_const * cute.arch.rcp_approx(qpvscale_up)
        acc_scale = fmin(acc_scale, fp32_max, nan=True)
        vec = tTR_rAcc_frg[None, 0]
        if cutlass.const_expr(self.vectorized_f32):
            for ei in cutlass.range_constexpr(0, self.sf_vec_size, 2):
                (
                    vec[ei],
                    vec[ei + 1],
                ) = cute.arch.mul_packed_f32x2(
                    (vec[ei], vec[ei + 1]),
                    (acc_scale, acc_scale),
                    rnd="rn",
                    ftz=False,
                )
        else:
            for ei in cutlass.range_constexpr(self.sf_vec_size):
                vec[ei] = vec[ei] * acc_scale

        acc_vec = tiled_copy_r2s.retile(tCompute).load()
        if cutlass.const_expr(not self.use_fp8_ptx_cvt):
            tRSrD.store(acc_vec.to(self.d_dtype))
        else:
            tRSrD_i32 = cute.recast_tensor(tRSrD, cutlass.Int32)
            for ei in cutlass.range_constexpr(0, self.sf_vec_size, 4):
                fp32x4 = cute.make_rmem_tensor(4, cutlass.Float32)
                fp32x4[0] = acc_vec[ei + 0]
                fp32x4[1] = acc_vec[ei + 1]
                fp32x4[2] = acc_vec[ei + 2]
                fp32x4[3] = acc_vec[ei + 3]
                fp8x4_i32 = self.cvt_f32x4_to_f8x4_pack_i32(fp32x4, self.d_dtype)
                tRSrD_i32[ei // 4] = cutlass.Int32(fp8x4_i32)

    @cute.jit
    def quant_sfd_col(
        self,
        tile_idx,
        tiled_copy_r2s,
        src,
        pvscale,
        norm_const,
        rcp_limit,
        tRSrD,
        scratch=None,
    ):
        # Get absolute max across a vector and Compute SFD
        tCompute = cute.make_rmem_tensor(src.shape, self.acc_dtype)
        tCompute.store(src)
        tTR_rAcc_frg = cute.logical_divide(tCompute, cute.make_layout(self.sf_vec_size))
        acc_frg = tTR_rAcc_frg.load()
        abs_acc_frg_ir = cutlass._mlir.dialects.math.absf(acc_frg.ir_value())
        acc_frg = type(acc_frg)(abs_acc_frg_ir, acc_frg.shape, acc_frg.dtype)

        tmp_fp32 = cutlass.Float32(0.0)
        fp32_max = cutlass.Float32(3.40282346638528859812e38)
        tidx, _, _ = cute.arch.thread_idx()

        if cutlass.const_expr(scratch is not None):
            # With a warp's 64-float smem scratch (the h output): one warp redux per column (NaN-propagating max), then
            # lane l computes only column l's scale (rn products, E8M0 round trip, rcp, fmin) and shares it through the
            # scratch.  Without it, every lane computes every column's scale.
            lane = cute.arch.lane_idx()
            col_max = cute.make_rmem_tensor(cute.make_layout(self.sf_vec_size), cutlass.Float32)
            for vi in cutlass.range_constexpr(self.sf_vec_size):
                col_max[vi] = cutlass.Float32(warp_amax_with_nan(acc_frg[vi, 0]))
            scratch_max = cute.make_tensor(scratch.iterator, cute.make_layout(self.sf_vec_size))
            scratch_scale = cute.make_tensor(scratch.iterator + self.sf_vec_size, cute.make_layout(self.sf_vec_size))
            cute.arch.sync_warp()
            cute.autovec_copy(col_max, scratch_max)
            cute.arch.sync_warp()
            scale = rcp_limit * norm_const
            max_value, _ = cute.arch.mul_packed_f32x2((scratch_max[lane], scratch_max[lane]), (scale, scale), rnd="rn", ftz=False)
            pvscale[None, None, tile_idx][0] = max_value
            max_value_rcp = cute.arch.rcp_approx(self.cvt_f32_to_f8_to_f32(max_value, self.sf_dtype))
            max_value_rcp = fmin(max_value_rcp, fp32_max, nan=True)
            acc_scale_col, _ = cute.arch.mul_packed_f32x2((norm_const, norm_const), (max_value_rcp, max_value_rcp), rnd="rn", ftz=False)
            scratch_scale[lane] = acc_scale_col
            cute.arch.sync_warp()
            col_scale = cute.make_rmem_tensor(cute.make_layout(self.sf_vec_size), cutlass.Float32)
            cute.autovec_copy(scratch_scale, col_scale)
            for vi in cutlass.range_constexpr(0, self.sf_vec_size, 2):
                tTR_rAcc_frg[vi], tTR_rAcc_frg[vi + 1] = cute.arch.mul_packed_f32x2(
                    (tTR_rAcc_frg[vi], tTR_rAcc_frg[vi + 1]), (col_scale[vi], col_scale[vi + 1]), rnd="rn", ftz=False
                )
        else:
            for vi in cutlass.range_constexpr(0, acc_frg.shape[0], 4):
                max_value0 = cutlass.Float32(warp_amax_with_nan(acc_frg[vi, 0]))
                max_value1 = cutlass.Float32(warp_amax_with_nan(acc_frg[vi + 1, 0]))
                max_value2 = cutlass.Float32(warp_amax_with_nan(acc_frg[vi + 2, 0]))
                max_value3 = cutlass.Float32(warp_amax_with_nan(acc_frg[vi + 3, 0]))

                scale = rcp_limit * norm_const
                max_value0, max_value1 = cute.arch.mul_packed_f32x2(
                    (max_value0, max_value1),
                    (scale, scale),
                    rnd="rn",
                    ftz=False,
                )
                max_value2, max_value3 = cute.arch.mul_packed_f32x2(
                    (max_value2, max_value3),
                    (scale, scale),
                    rnd="rn",
                    ftz=False,
                )

                if tidx % 32 == vi:
                    tmp_fp32 = max_value0
                if tidx % 32 == vi + 1:
                    tmp_fp32 = max_value1
                if tidx % 32 == vi + 2:
                    tmp_fp32 = max_value2
                if tidx % 32 == vi + 3:
                    tmp_fp32 = max_value3

                max_value_tensor = cute.make_rmem_tensor(4, cutlass.Float32)
                max_value_tensor[0] = max_value0
                max_value_tensor[1] = max_value1
                max_value_tensor[2] = max_value2
                max_value_tensor[3] = max_value3

                if cutlass.const_expr(not self.use_fp8_ptx_cvt):
                    max_value_vec_f8 = max_value_tensor.load().to(self.sf_dtype)
                else:
                    max_value_vec_f8 = cute.make_rmem_tensor(4, self.sf_dtype)
                    self.cvt_f32x4_to_f8x4(max_value_tensor, max_value_vec_f8)
                    max_value_vec_f8 = max_value_vec_f8.load()
                max_value_vec_f32_chunked = max_value_vec_f8.to(cutlass.Float32)
                max_value0 = max_value_vec_f32_chunked[0]
                max_value1 = max_value_vec_f32_chunked[1]
                max_value2 = max_value_vec_f32_chunked[2]
                max_value3 = max_value_vec_f32_chunked[3]

                max_value_rcp0 = cute.arch.rcp_approx(max_value0)
                max_value_rcp1 = cute.arch.rcp_approx(max_value1)
                max_value_rcp2 = cute.arch.rcp_approx(max_value2)
                max_value_rcp3 = cute.arch.rcp_approx(max_value3)

                max_value_rcp0 = fmin(max_value_rcp0, fp32_max, nan=True)
                max_value_rcp1 = fmin(max_value_rcp1, fp32_max, nan=True)
                max_value_rcp2 = fmin(max_value_rcp2, fp32_max, nan=True)
                max_value_rcp3 = fmin(max_value_rcp3, fp32_max, nan=True)

                acc_scale_col0, acc_scale_col1 = cute.arch.mul_packed_f32x2(
                    (norm_const, norm_const),
                    (max_value_rcp0, max_value_rcp1),
                    rnd="rn",
                    ftz=False,
                )
                acc_scale_col2, acc_scale_col3 = cute.arch.mul_packed_f32x2(
                    (norm_const, norm_const),
                    (max_value_rcp2, max_value_rcp3),
                    rnd="rn",
                    ftz=False,
                )

                tTR_rAcc_frg[vi], tTR_rAcc_frg[vi + 1] = cute.arch.mul_packed_f32x2(
                    (tTR_rAcc_frg[vi], tTR_rAcc_frg[vi + 1]),
                    (acc_scale_col0, acc_scale_col1),
                    rnd="rn",
                    ftz=False,
                )
                tTR_rAcc_frg[vi + 2], tTR_rAcc_frg[vi + 3] = cute.arch.mul_packed_f32x2(
                    (tTR_rAcc_frg[vi + 2], tTR_rAcc_frg[vi + 3]),
                    (acc_scale_col2, acc_scale_col3),
                    rnd="rn",
                    ftz=False,
                )

                pvscale[None, None, tile_idx][0] = tmp_fp32

        acc_vec = tiled_copy_r2s.retile(tCompute).load()
        if cutlass.const_expr(not self.use_fp8_ptx_cvt):
            tRSrD.store(acc_vec.to(self.d_dtype))
        else:
            tRSrD_i32 = cute.recast_tensor(tRSrD, cutlass.Int32)
            for ei in cutlass.range_constexpr(0, self.sf_vec_size, 4):
                fp32x4 = cute.make_rmem_tensor(4, cutlass.Float32)
                fp32x4[0] = acc_vec[ei + 0]
                fp32x4[1] = acc_vec[ei + 1]
                fp32x4[2] = acc_vec[ei + 2]
                fp32x4[3] = acc_vec[ei + 3]
                fp8x4_i32 = self.cvt_f32x4_to_f8x4_pack_i32(fp32x4, self.d_dtype)
                tRSrD_i32[ei // 4] = cutlass.Int32(fp8x4_i32)

    @cute.jit
    def stg_256(self, ptr, vec8_f32, *, loc=None, ip=None):
        """
        Store 8xf32 (256b) to global memory with L1::no_allocate.
        ptr: pointer (byte addressable)
        vec8_f32: vector<8xf32> to store
        """
        dst = ptr.ir_value(loc=loc, ip=ip) if hasattr(ptr, "ir_value") else ptr
        src = vec8_f32.ir_value(loc=loc, ip=ip) if hasattr(vec8_f32, "ir_value") else vec8_f32
        dummy = llvm.inline_asm(
            T.i32(),
            [
                dst,
                vector.extract(src, [], [0], loc=loc, ip=ip),
                vector.extract(src, [], [1], loc=loc, ip=ip),
                vector.extract(src, [], [2], loc=loc, ip=ip),
                vector.extract(src, [], [3], loc=loc, ip=ip),
                vector.extract(src, [], [4], loc=loc, ip=ip),
                vector.extract(src, [], [5], loc=loc, ip=ip),
                vector.extract(src, [], [6], loc=loc, ip=ip),
                vector.extract(src, [], [7], loc=loc, ip=ip),
            ],
            "st.global.L1::no_allocate.v8.f32 [$1], {$2, $3, $4, $5, $6, $7, $8, $9}; mov.u32 $0, 0;",
            "=r,l,f,f,f,f,f,f,f,f",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )

    @cute.jit
    def store_global_memory_256b(self, dst: cute.Tensor, src: cute.Tensor):
        vec_shape = cute.make_layout(8)
        dst_f32 = cute.flatten(cute.recast_tensor(dst, cutlass.Float32))
        src_f32 = cute.flatten(cute.recast_tensor(src, cutlass.Float32))
        dst_vf32x8 = cute.logical_divide(dst_f32, vec_shape)
        src_vf32x8 = cute.logical_divide(src_f32, vec_shape)
        for ei in cutlass.range_constexpr(dst_vf32x8.shape[1]):
            self.stg_256(dst_vf32x8[None, ei].iterator.llvm_ptr, src_vf32x8[None, ei].load())

    @cute.jit
    def store_h_subtile(self, mH_mnl, mSFHCol, tRS_rH, pvscale, epi_ext, mPosition, tidx, warp_idx, work_tile_info, subtile_idx):
        """One 128 x 32 h subtile: each thread's row as one 32-byte store of its codes, each lane its column's E8M0
        scale (``pvscale`` slot 0, from quant_sfd_col) at the scale-factor byte given in ``__call__``."""
        n_h = cute.size(mH_mnl, mode=[1])
        column0 = work_tile_info.tile_n_idx * self.cta_tile_shape_mnk[1] + subtile_idx * self.epi_tile[1]
        if column0 < n_h:
            row = cutlass.Int64(epi_ext.token_offset + mPosition)
            code_addr = mH_mnl.iterator.toint() + row * cutlass.Int64(n_h) + cutlass.Int64(column0)
            code_dst = cute.make_tensor(cute.make_ptr(cutlass.Int32, code_addr, AddressSpace.gmem, assumed_align=32), cute.make_layout(8))
            self.store_global_memory_256b(code_dst, cute.recast_tensor(tRS_rH, cutlass.Int32))
            scale_f32 = cute.make_rmem_tensor(4, cutlass.Float32)
            scale_f32[0] = pvscale[None, None, 0][0]
            for i in cutlass.range_constexpr(1, 4):
                scale_f32[i] = cutlass.Float32(0.0)
            scale_e8m0 = cute.make_rmem_tensor(4, self.sf_dtype)
            self.cvt_f32x4_to_f8x4(scale_f32, scale_e8m0)
            column = column0 + cute.arch.lane_idx()
            local_row0 = mPosition - tidx
            block = warp_idx % self.num_epilog_warps
            scale_addr = (
                mSFHCol.iterator.toint()
                + cutlass.Int64(epi_ext.token_offset) * cutlass.Int64(n_h // 32)
                + cutlass.Int64(column // 128) * cutlass.Int64(4 * epi_ext.tokens_i)
                + cutlass.Int64((local_row0 // 128) * 512 + (column % 32) * 16 + ((column // 32) % 4) * 4 + block)
            )
            scale_dst = cute.make_tensor(cute.make_ptr(cutlass.Uint8, scale_addr, AddressSpace.gmem, assumed_align=1), cute.make_layout(1))
            scale_dst[0] = cute.recast_tensor(scale_e8m0, cutlass.Uint8)[0]

    @cute.jit
    def create_and_partition_new_SFDCol(
        self,
        mSFDCol_gemm_domain: cute.Tensor,
    ):
        """Partition SFD Col tensor that is already in per-expert GEMM domain.

        Reinterprets the tensor with BlockScaledBasicChunk layout, then
        does local_tile + partition for epilogue store.
        """
        current_m = cute.size(mSFDCol_gemm_domain, mode=[0])
        current_n = cute.size(mSFDCol_gemm_domain, mode=[1])

        sfd_col_quant_layout = cute.tile_to_shape(
            blockscaled_utils.BlockScaledBasicChunk(self.sf_vec_size, OperandMajorMode.MN).layout,
            (current_m, current_n, mSFDCol_gemm_domain.shape[2]),
            (1, 2, 3),
        )
        regPerSubtile = 4
        sfd_tile = (
            cute.make_layout(128),
            cute.make_layout(32 * regPerSubtile),
        )
        mSFDCol_reinterp = cute.make_tensor(mSFDCol_gemm_domain.iterator, sfd_col_quant_layout)
        gSFDCol_new = cute.local_tile(mSFDCol_reinterp, sfd_tile, (None, None, None))

        thr_layout = cute.make_ordered_layout((4, 32), order=(1, 0))
        val_layout = cute.make_ordered_layout((1,), order=(0,))
        copy_atom_sfd_col_quant = cute.make_copy_atom(
            cute.nvgpu.CopyUniversalOp(),
            gSFDCol_new.element_type,
            num_bits_per_copy=8,
        )
        tiled_copy_sfd_col_quant = cute.make_tiled_copy_tv(copy_atom_sfd_col_quant, thr_layout, val_layout)
        tidx = cute.arch.thread_idx()[0]
        thr_copy_sfd_col_quant = tiled_copy_sfd_col_quant.get_slice(tidx)
        tCgSFDCol_mnl = thr_copy_sfd_col_quant.partition_D(cute.filter_zeros(gSFDCol_new))
        tCgSFDCol_mnl = cute.filter_zeros(tCgSFDCol_mnl)
        return tCgSFDCol_mnl

    @cute.jit
    def canonical_glu_column(self, column, two_n):
        """Map an internal interleave32 column to its persistent gate/up half."""
        return (column // 64) * 32 + column % 32 + ((column // 32) % 2) * (two_n // 2)

    @cute.jit
    def dbias_reduction(
        self,
        d1_vec,
        d2_vec,
        warp_idx,
        sDbias,
        dbias_gmem_2d,
        expert_idx,
        n_base_d1,
        n_base_d2,
        dbias_n_total,
    ) -> None:
        """Merged dy1+dy2 dbias reduction via SMEM transpose."""
        epi_n = self.epi_tile[1]
        lane_idx = cute.arch.lane_idx()
        warp_local = warp_idx - self.epilog_warp_id[0]

        for n in cutlass.range(epi_n, unroll_full=True):
            sDbias[(n, lane_idx, warp_local)] = d1_vec[n]
            sDbias[(epi_n + n, lane_idx, warp_local)] = d2_vec[n]

        named_barrier_sync_unaligned(self.epilog_sync_barrier.barrier_id, self.epilog_sync_barrier.num_threads)

        col_a = 2 * lane_idx if lane_idx < 16 else epi_n + 2 * (lane_idx - 16)
        col_b = col_a + 1

        copy_128bit_atom = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), cutlass.Float32, num_bits_per_copy=128)
        warp_base_ptr = sDbias.iterator + warp_local * epi_n * 2 * 32
        swizzle_a = ((col_a >> 1) & 0x7) << 2
        swizzle_b = ((col_b >> 1) & 0x7) << 2

        sum_a = cutlass.Float32(0.0)
        sum_b = cutlass.Float32(0.0)
        rDst_a = cute.make_rmem_tensor(cute.make_layout((4,)), cutlass.Float32)
        rDst_b = cute.make_rmem_tensor(cute.make_layout((4,)), cutlass.Float32)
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

        n_offset = (n_base_d1 + 2 * lane_idx) if lane_idx < 16 else (n_base_d2 + 2 * (lane_idx - 16))
        if cutlass.const_expr(self.glu_layout == "gate_then_up"):
            n_offset = self.canonical_glu_column(n_offset, dbias_n_total)

        if cutlass.const_expr(self.dbias_cross_warp_reduce):
            reduce_base = sDbias.iterator
            copy_64bit_atom = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), cutlass.Float32, num_bits_per_copy=64)

            named_barrier_sync_unaligned(self.epilog_sync_barrier.barrier_id, self.epilog_sync_barrier.num_threads)
            rSrc_partial = cute.make_rmem_tensor(cute.make_layout((2,)), cutlass.Float32)
            rSrc_partial[0] = sum_a
            rSrc_partial[1] = sum_b
            sDst_partial = cute.make_tensor(reduce_base + warp_local * 64 + lane_idx * 2, cute.make_layout((2,)))
            cute.copy_atom_call(copy_64bit_atom, rSrc_partial, sDst_partial)
            named_barrier_sync_unaligned(self.epilog_sync_barrier.barrier_id, self.epilog_sync_barrier.num_threads)

            if warp_idx == self.epilog_warp_id[0]:
                cta_sum_a = cutlass.Float32(0.0)
                cta_sum_b = cutlass.Float32(0.0)
                rDst_w = cute.make_rmem_tensor(cute.make_layout((2,)), cutlass.Float32)
                for w in cutlass.range(self.num_epilog_warps):
                    sSrc_w = cute.make_tensor(reduce_base + w * 64 + lane_idx * 2, cute.make_layout((2,)))
                    cute.copy_atom_call(copy_64bit_atom, sSrc_w, rDst_w)
                    cta_sum_a = cta_sum_a + rDst_w[0]
                    cta_sum_b = cta_sum_b + rDst_w[1]
                if n_offset < dbias_n_total:
                    gmem_ptr = dbias_gmem_2d[(expert_idx, n_offset, None)].iterator.llvm_ptr
                    atomic_add_bf16x2(gmem_ptr, cta_sum_a, cta_sum_b)
        else:
            if n_offset < dbias_n_total:
                gmem_ptr = dbias_gmem_2d[(expert_idx, n_offset, None)].iterator.llvm_ptr
                atomic_add_bf16x2(gmem_ptr, sum_a, sum_b)

    @cute.jit
    def dswiglu(
        self,
        acc_vec: cute.Tensor,
        ab1_vec_load: cute.Tensor,
        ab2_vec_load: cute.Tensor,
        mProb: cute.Tensor,
        beta_val: Float32,
        square_alpha: Float32,
        dprob_swiglu: Optional[cute.Tensor] = None,
    ):
        """(d1, d2, dprob, h): h = prob * swish(beta * gate) * (beta * up) with ``generate_h``, else None."""
        LOG2_E = cutlass.Float32(1.4426950408889634)
        h_vec = None
        if cutlass.const_expr(self.vectorized_f32):
            d1_vec = cute.make_rmem_tensor(acc_vec.shape, cutlass.Float32)
            d2_vec = cute.make_rmem_tensor(acc_vec.shape, cutlass.Float32)
            if cutlass.const_expr(self.generate_h):
                h_vec = cute.make_rmem_tensor(acc_vec.shape, cutlass.Float32)
            for i in cutlass.range(0, cute.size(acc_vec), 2, unroll_full=True):
                # Apply scaling factors for FP8
                (
                    acc_vec[i + 0],
                    acc_vec[i + 1],
                ) = cute.arch.mul_packed_f32x2(
                    (acc_vec[i + 0], acc_vec[i + 1]),
                    (square_alpha, square_alpha),
                    rnd="rn",
                    ftz=False,
                )
                ab1_vec_acc_type = cute.arch.mul_packed_f32x2(
                    (
                        ab1_vec_load[i + 0].to(self.acc_dtype),
                        ab1_vec_load[i + 1].to(self.acc_dtype),
                    ),
                    (beta_val, beta_val),
                    rnd="rn",
                    ftz=False,
                )
                ab2_vec_acc_type = cute.arch.mul_packed_f32x2(
                    (
                        ab2_vec_load[i + 0].to(self.acc_dtype),
                        ab2_vec_load[i + 1].to(self.acc_dtype),
                    ),
                    (beta_val, beta_val),
                    rnd="rn",
                    ftz=False,
                )
                sig_rcp_0, sig_rcp_1 = cute.arch.mul_packed_f32x2(
                    (ab1_vec_acc_type),
                    (-LOG2_E, -LOG2_E),
                    rnd="rn",
                    ftz=False,
                )
                sig_rcp_0, sig_rcp_1 = cute.arch.add_packed_f32x2(
                    (
                        cute.math.exp2(sig_rcp_0, fastmath=True),
                        cute.math.exp2(sig_rcp_1, fastmath=True),
                    ),
                    (1.0, 1.0),
                    rnd="rn",
                    ftz=False,
                )
                sig = (
                    cute.arch.rcp_approx(sig_rcp_0),
                    cute.arch.rcp_approx(sig_rcp_1),
                )
                swish = cute.arch.mul_packed_f32x2(
                    ab1_vec_acc_type,
                    sig,
                    rnd="rn",
                    ftz=False,
                )
                # calculate dprob
                if cutlass.const_expr(self.generate_dprob):
                    (
                        dprob_swiglu[i + 0],
                        dprob_swiglu[i + 1],
                    ) = cute.arch.mul_packed_f32x2(
                        (ab2_vec_acc_type[0], ab2_vec_acc_type[1]),
                        swish,
                    )
                    (
                        dprob_swiglu[i + 0],
                        dprob_swiglu[i + 1],
                    ) = cute.arch.mul_packed_f32x2(
                        (dprob_swiglu[i + 0], dprob_swiglu[i + 1]),
                        (acc_vec[i + 0], acc_vec[i + 1]),
                    )
                # h = prob * swish * (beta * up), the forward's FC2 input
                if cutlass.const_expr(self.generate_h):
                    h_vec[i + 0], h_vec[i + 1] = cute.arch.mul_packed_f32x2((ab2_vec_acc_type[0], ab2_vec_acc_type[1]), swish, rnd="rn", ftz=False)
                    if cutlass.const_expr(self.has_prob):
                        h_vec[i + 0], h_vec[i + 1] = cute.arch.mul_packed_f32x2((h_vec[i + 0], h_vec[i + 1]), (mProb, mProb), rnd="rn", ftz=False)
                # calculate dswiglu
                acc_vec_prob = (acc_vec[i + 0], acc_vec[i + 1])
                if cutlass.const_expr(self.has_prob):
                    acc_vec_prob = cute.arch.mul_packed_f32x2(
                        acc_vec_prob,
                        (mProb, mProb),
                    )
                # calculate d2_vec
                (
                    d2_vec[i + 0],
                    d2_vec[i + 1],
                ) = cute.arch.mul_packed_f32x2(
                    (acc_vec_prob[0], acc_vec_prob[1]),
                    swish,
                    rnd="rn",
                    ftz=False,
                )
                # calculate d1_vec
                (
                    d1_vec[i + 0],
                    d1_vec[i + 1],
                ) = cute.arch.mul_packed_f32x2(
                    (acc_vec_prob[0], acc_vec_prob[1]),
                    (ab2_vec_acc_type[0], ab2_vec_acc_type[1]),
                    rnd="rn",
                    ftz=False,
                )
                (
                    d1_vec[i + 0],
                    d1_vec[i + 1],
                ) = cute.arch.mul_packed_f32x2(
                    (d1_vec[i + 0], d1_vec[i + 1]),
                    sig,
                    rnd="rn",
                    ftz=False,
                )
                one_minus_sig = cute.arch.add_packed_f32x2(
                    (1.0, 1.0),
                    (-sig[0], -sig[1]),
                    rnd="rn",
                    ftz=False,
                )
                dsig = cute.arch.mul_packed_f32x2(
                    ab1_vec_acc_type,
                    one_minus_sig,
                    rnd="rn",
                    ftz=False,
                )
                dsig_add_1 = cute.arch.add_packed_f32x2(
                    (dsig[0], dsig[1]),
                    (1.0, 1.0),
                    rnd="rn",
                    ftz=False,
                )
                (
                    d1_vec[i + 0],
                    d1_vec[i + 1],
                ) = cute.arch.mul_packed_f32x2(
                    (d1_vec[i + 0], d1_vec[i + 1]),
                    dsig_add_1,
                    rnd="rn",
                    ftz=False,
                )
            d1_vec = d1_vec.load()
            d2_vec = d2_vec.load()
            if cutlass.const_expr(self.generate_dprob):
                dprob_swiglu = dprob_swiglu.load()
            if cutlass.const_expr(self.generate_h):
                h_vec = h_vec.load()
            return d1_vec, d2_vec, dprob_swiglu, h_vec
        else:
            acc_vec = acc_vec.load()
            ab1_vec_load = ab1_vec_load.load()
            ab2_vec_load = ab2_vec_load.load()

            acc_vec = acc_vec * square_alpha  # apply scale for A*B
            ab1_vec_load = ab1_vec_load * beta_val  # apply scale for C
            ab2_vec_load = ab2_vec_load * beta_val  # apply scale for C

            sig_rcp = (1 + cute.math.exp(-1 * ab1_vec_load, True)).to(self.acc_dtype)
            res = cute.make_rmem_tensor(sig_rcp.shape, cutlass.Float32)
            res.store(sig_rcp)
            # let every res[?] be cute.arch.rcp_approx(res[?])
            [res.__setitem__(i, cute.arch.rcp_approx(res[i])) for i in range(cute.size(res.shape))]
            sig = res.load()
            swish = ab1_vec_load * sig

            # calculate dprob
            if cutlass.const_expr(self.generate_dprob):
                dprob_swiglu = ab2_vec_load * swish
                dprob_swiglu = acc_vec * dprob_swiglu

            # h = prob * swish * (beta * up), the forward's FC2 input
            if cutlass.const_expr(self.generate_h):
                h_vec = ab2_vec_load * swish
                if cutlass.const_expr(self.has_prob):
                    h_vec = h_vec * mProb

            # calculate dswiglu
            acc_vec_prob = acc_vec
            if cutlass.const_expr(self.has_prob):
                acc_vec_prob = acc_vec * mProb
            d1_vec = acc_vec_prob * ab2_vec_load * sig * (1 + ab1_vec_load * (1 - sig))
            d2_vec = acc_vec_prob * swish
            return d1_vec, d2_vec, dprob_swiglu, h_vec

    @cute.jit
    def dgeglu(
        self,
        acc_vec: cute.Tensor,
        x1_vec_load: cute.Tensor,
        x2_vec_load: cute.Tensor,
        mProb: cute.Tensor,
        square_alpha: Float32,
        linear_offset: Float32,
        alpha: Float32 = cutlass.Float32(1.702),
        glu_clamp_max: Float32 = cutlass.Float32(7.0),
        glu_clamp_min: Float32 = cutlass.Float32(-7.0),
        dprob_swiglu: Optional[cute.Tensor] = None,
    ):
        LOG2_E = cutlass.Float32(1.4426950408889634)
        x_dtype = x1_vec_load.element_type
        # Clamp limits as the input dtype for the bf16x2 fast path; the same
        # values (cast to f32) drive the gradient mask further down.
        geglu_max_value = x_dtype(glu_clamp_max)
        geglu_min_value = x_dtype(glu_clamp_min)
        geglu_max_value_f32 = cutlass.Float32(glu_clamp_max)
        geglu_min_value_f32 = cutlass.Float32(glu_clamp_min)
        zero_x_dtype = x_dtype(0.0)
        fmul2 = partial(cute.arch.mul_packed_f32x2, rnd="rn", ftz=False)
        fadd2 = partial(cute.arch.add_packed_f32x2, rnd="rn", ftz=False)
        scale_alpha = (alpha, alpha)
        ones2 = (1.0, 1.0)
        mprob2 = (mProb, mProb)
        linear_offset2 = (linear_offset, linear_offset)

        if cutlass.const_expr(self.vectorized_f32):
            dx1_vec = cute.make_rmem_tensor(acc_vec.shape, cutlass.Float32)
            dx2_vec = cute.make_rmem_tensor(acc_vec.shape, cutlass.Float32)
            for i in cutlass.range(0, cute.size(acc_vec), 2, unroll_full=True):
                acc = (acc_vec[i], acc_vec[i + 1])
                acc = fmul2(acc, (square_alpha, square_alpha))
                x1_0 = x1_vec_load[i]
                x1_1 = x1_vec_load[i + 1]
                x2_0 = x2_vec_load[i]
                x2_1 = x2_vec_load[i + 1]

                y1_0 = 0.0
                y1_1 = 0.0
                y2_0 = 0.0
                y2_1 = 0.0
                if cutlass.const_expr(x_dtype == cutlass.BFloat16):
                    y1_0, y1_1 = fmin_bf16x2(x1_0, x1_1, geglu_max_value, geglu_max_value)
                    y2_0, y2_1 = fmax_bf16x2(x2_0, x2_1, geglu_min_value, geglu_min_value)
                    y2_0, y2_1 = fmin_bf16x2(y2_0, y2_1, geglu_max_value, geglu_max_value)
                    y1_0 = Float32(y1_0)
                    y1_1 = Float32(y1_1)
                    y2_0 = Float32(y2_0)
                    y2_1 = Float32(y2_1)
                else:
                    y1_0 = fmin(x1_0, geglu_max_value)
                    y1_1 = fmin(x1_1, geglu_max_value)
                    y2_0 = fmin(x2_0, geglu_max_value)
                    y2_1 = fmin(x2_1, geglu_max_value)
                    y2_0 = fmax(y2_0, geglu_min_value)
                    y2_1 = fmax(y2_1, geglu_min_value)
                    y1_0 = Float32(y1_0)
                    y1_1 = Float32(y1_1)
                    y2_0 = Float32(y2_0)
                    y2_1 = Float32(y2_1)

                y1 = (y1_0, y1_1)
                y2 = (y2_0, y2_1)

                # y1 = alpha * x1
                y1_scaled = fmul2(y1, scale_alpha)

                sigmoid_out_0 = sigmoid_f32(y1_scaled[0], fastmath=True)
                sigmoid_out_1 = sigmoid_f32(y1_scaled[1], fastmath=True)

                # g * sigmoid_out
                acc_mul_sigmoid_out = fmul2(acc, (sigmoid_out_0, sigmoid_out_1))
                acc_mul_sigmoid_prob = acc_mul_sigmoid_out
                if cutlass.const_expr(self.has_prob):
                    acc_mul_sigmoid_prob = fmul2(acc_mul_sigmoid_out, mprob2)

                # y1 = 1 + alpha * y1 * (1 - sigmoid_out)
                one_minus_sigmoid_0, one_minus_sigmoid_1 = fadd2(ones2, (-sigmoid_out_0, -sigmoid_out_1))
                y1_scaled = fadd2(
                    fmul2(y1_scaled, (one_minus_sigmoid_0, one_minus_sigmoid_1)),
                    ones2,
                )

                # y2 + linear_offset
                y2_with_linear_offset_0, y2_with_linear_offset_1 = fadd2(y2, linear_offset2)

                # dy1 = g * sigmoid_out * (y2 + linear_offset)
                dy1_pre_0, dy1_pre_1 = fmul2(
                    (y2_with_linear_offset_0, y2_with_linear_offset_1),
                    acc_mul_sigmoid_out,
                )
                # dy1 = g * sigmoid_out * (y2 + linear_offset) * (1 + alpha * y1 * (1 - sigmoid_out)) * mProb
                dy1_0, dy1_1 = fmul2((dy1_pre_0, dy1_pre_1), y1_scaled)
                if cutlass.const_expr(self.has_prob):
                    dy1_0, dy1_1 = fmul2((dy1_0, dy1_1), mprob2)

                x1_filter_0 = cutlass.Float32(1.0) if x1_0 <= geglu_max_value else cutlass.Float32(0.0)
                x1_filter_1 = cutlass.Float32(1.0) if x1_1 <= geglu_max_value else cutlass.Float32(0.0)

                dx1_vec[i], dx1_vec[i + 1] = fmul2((dy1_0, dy1_1), (cutlass.Float32(x1_filter_0), cutlass.Float32(x1_filter_1)))

                # dy2 = g * y1 * sigmoid_out * mProb
                dy2_0, dy2_1 = fmul2(y1, acc_mul_sigmoid_prob)
                x2_filter_0 = cutlass.Float32(1.0) if (x2_0 >= geglu_min_value and x2_0 <= geglu_max_value) else cutlass.Float32(0.0)
                x2_filter_1 = cutlass.Float32(1.0) if (x2_1 >= geglu_min_value and x2_1 <= geglu_max_value) else cutlass.Float32(0.0)
                dx2_vec[i], dx2_vec[i + 1] = fmul2((dy2_0, dy2_1), (cutlass.Float32(x2_filter_0), cutlass.Float32(x2_filter_1)))

                if cutlass.const_expr(self.generate_dprob):
                    prob_grad, prob_grad_1 = fmul2(
                        (dy1_pre_0, dy1_pre_1),
                        y1,
                    )
                    dprob_swiglu[i] = prob_grad
                    dprob_swiglu[i + 1] = prob_grad_1
            dx1_vec = dx1_vec.load()
            dx2_vec = dx2_vec.load()
            if cutlass.const_expr(self.generate_dprob):
                dprob_swiglu = dprob_swiglu.load()
            return dx1_vec, dx2_vec, dprob_swiglu
        else:
            element_count = cute.size(x1_vec_load)
            acc_vec = acc_vec.load()
            x1_vec_load = x1_vec_load.load().to(cutlass.Float32)
            x2_vec_load = x2_vec_load.load().to(cutlass.Float32)
            dx1_vec = cute.make_rmem_tensor(acc_vec.shape, cutlass.Float32)
            dx2_vec = cute.make_rmem_tensor(acc_vec.shape, cutlass.Float32)

            # y1 = clamp(x1, max=glu_clamp_max); y2 = clamp(x2, min=glu_clamp_min, max=glu_clamp_max)
            for i in cutlass.range_constexpr(element_count):
                fc2_dgrad = acc_vec[i] * square_alpha
                g = fc2_dgrad
                if cutlass.const_expr(self.has_prob):
                    g = fc2_dgrad * mProb
                y1 = min(x1_vec_load[i], geglu_max_value_f32)
                y2 = min(x2_vec_load[i], geglu_max_value_f32)
                y2 = max(y2, geglu_min_value_f32)

                sigmoid_out = sigmoid_f32(y1 * alpha, fastmath=True)

                dy1 = g * sigmoid_out * (1 + alpha * y1 * (1 - sigmoid_out)) * (y2 + linear_offset)
                dy2 = g * y1 * sigmoid_out

                x1_filter = 1.0 if x1_vec_load[i] <= geglu_max_value_f32 else 0.0
                x2_filter = 1.0 if (x2_vec_load[i] >= geglu_min_value_f32 and x2_vec_load[i] <= geglu_max_value_f32) else 0.0

                dx1_vec[i] = x1_filter * dy1
                dx2_vec[i] = x2_filter * dy2

                if cutlass.const_expr(self.generate_dprob):
                    prob_grad = y1 * sigmoid_out * (y2 + linear_offset) * fc2_dgrad
                    dprob_swiglu[i] = prob_grad

            if cutlass.const_expr(self.generate_dprob):
                dprob_swiglu = dprob_swiglu.load()
            return dx1_vec.load(), dx2_vec.load(), dprob_swiglu

    # GPU device kernel
    @cute.kernel
    def kernel(
        self,
        tiled_mma: cute.TiledMma,
        tiled_mma_bkeep: Optional[cute.TiledMma],
        tiled_mma_breuse: Optional[cute.TiledMma],
        tiled_mma_sfb: cute.TiledMma,
        tma_atom_a: cute.CopyAtom,
        mA_mkl: cute.Tensor,
        tma_atom_b: cute.CopyAtom,
        mB_nkl: cute.Tensor,
        tma_atom_sfa: cute.CopyAtom,
        mSFA_mkl: cute.Tensor,
        tma_atom_sfb: cute.CopyAtom,
        mSFB_nkl: cute.Tensor,
        tma_atom_c: cute.CopyAtom,
        mC_mnl: cute.Tensor,
        tma_atom_d: cute.CopyAtom,
        mD_mnl: cute.Tensor,
        tma_atom_d_col: Optional[cute.CopyAtom],
        mD_col_mnl: Optional[cute.Tensor],
        mSFDRow_mnl: Optional[cute.Tensor],
        mSFDCol_mnl: Optional[cute.Tensor],
        norm_const_tensor: Optional[cute.Tensor],
        mAmax_tensor: Optional[cute.Tensor],
        padded_offsets: cute.Tensor,
        alpha: cute.Tensor,
        beta: cute.Tensor,
        prob: cute.Tensor,
        dprob: cute.Tensor,
        linear_offset: Float32,
        mDbias_tensor: Optional[cute.Tensor],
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
        sched_params: Union[MoESchedulerParams, MoEInputBlockSignalSchedulerParams],
        epilogue_op: cutlass.Constexpr,
        geglu_alpha: cutlass.Constexpr = 1.702,
        glu_clamp_max: cutlass.Constexpr = 7.0,
        glu_clamp_min: cutlass.Constexpr = -7.0,
        release_zero_arg: Optional[Int32] = None,
        mH_mnl: Optional[cute.Tensor] = None,
        mSFHCol: Optional[cute.Tensor] = None,
    ):
        """
        GPU device kernel performing the Persistent batched GEMM computation.

        ``release_zero_arg``: with the signal scheduler, the release-zero (consume-then-arrive slot release): the host passes
        the literal 0 and its only use is ``release_zero()``; None otherwise.
        ``mH_mnl`` / ``mSFHCol``: the activation h and its column scales (see ``__call__``), or None.
        """
        tidx, _, _ = cute.arch.thread_idx()
        warp_idx = tidx // 32
        warp_idx = cute.arch.make_warp_uniform(warp_idx)
        self.streaming_input_entry()

        if cutlass.const_expr(self.use_single_group_runtime_offsets):
            runtime_padded_offsets = cute.make_rmem_tensor((1,), cutlass.Int32)
            runtime_padded_offsets[0] = cutlass.Int32(cute.size(mA_mkl.shape[0]))
            padded_offsets = runtime_padded_offsets
        total_tokens = cutlass.Int32(padded_offsets[self.expert_cnt - 1])

        #
        # Prefetch tma desc
        #
        if warp_idx == self.tma_warp_id:
            cpasync.prefetch_descriptor(tma_atom_a)
            cpasync.prefetch_descriptor(tma_atom_sfa)
            if cutlass.const_expr(self.weight_mode == MoEWeightMode.DENSE):
                cpasync.prefetch_descriptor(tma_atom_b)
                cpasync.prefetch_descriptor(tma_atom_sfb)
            cpasync.prefetch_descriptor(tma_atom_c)
            if cutlass.const_expr(not self.store_d_directly):
                cpasync.prefetch_descriptor(tma_atom_d)
            if cutlass.const_expr(self.generate_sfd_col):
                cpasync.prefetch_descriptor(tma_atom_d_col)

        use_2cta_instrs = cute.size(tiled_mma.thr_id.shape) == 2

        #
        # Setup cta/thread coordinates
        #
        bidx, bidy, bidz = cute.arch.block_idx()
        mma_tile_coord_v = bidx % cute.size(tiled_mma.thr_id.shape)
        is_leader_cta = mma_tile_coord_v == 0
        cta_rank_in_cluster = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
        block_in_cluster_coord_vmnk = cluster_layout_vmnk.get_flat_coord(cta_rank_in_cluster)

        block_in_cluster_coord_sfb_vmnk = cluster_layout_sfb_vmnk.get_flat_coord(cta_rank_in_cluster)

        smem = SmemAllocator()
        storage = smem.allocate(self.shared_storage)
        sched_storage = storage.scheduler

        # Initialize mainloop ab_pipeline (barrier) and states
        # compact_sfa_sf_warp: each CTA's TMA warp also arrives once per stage on the leader's full barrier (its box).
        ab_pipeline_producer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread, 1 + (2 if self.compact_sfa_sf_warp else 0))
        num_tma_producer = self.num_mcast_ctas_a + self.num_mcast_ctas_b - 1
        ab_pipeline_consumer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread, num_tma_producer)
        ab_pipeline = pipeline.PipelineTmaUmma.create(
            barrier_storage=storage.ab_mbar_ptr.data_ptr(),
            num_stages=self.num_ab_stage,
            producer_group=ab_pipeline_producer_group,
            consumer_group=ab_pipeline_consumer_group,
            tx_count=self.num_tma_load_bytes,
            cta_layout_vmnk=cluster_layout_vmnk,
            defer_sync=True,
        )

        # Initialize acc_pipeline (barrier) and states
        acc_pipeline_producer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread)
        num_acc_consumer_threads = len(self.epilog_warp_id) * (2 if use_2cta_instrs else 1)
        acc_pipeline_consumer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread, num_acc_consumer_threads)
        acc_pipeline = pipeline.PipelineUmmaAsync.create(
            barrier_storage=storage.acc_mbar_ptr.data_ptr(),
            num_stages=self.num_acc_stage,
            producer_group=acc_pipeline_producer_group,
            consumer_group=acc_pipeline_consumer_group,
            cta_layout_vmnk=cluster_layout_vmnk,
            defer_sync=True,
        )

        # Load C pipeline
        # Threads/warps participating in tma store pipeline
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
            defer_sync=True,
        )

        # Initialize tile info pipeline (barrier) and states
        tile_info_pipeline_producer_group = pipeline.CooperativeGroup(
            pipeline.Agent.Thread,
            self.threads_per_warp * 1,
        )
        tile_info_pipeline_consumer_group = pipeline.CooperativeGroup(
            pipeline.Agent.Thread,
            self.threads_wo_sched,
        )
        tile_info_pipeline = pipeline.PipelineAsync.create(
            barrier_storage=sched_storage.tile_info_mbar.data_ptr(),
            num_stages=self.num_tile_stage,
            producer_group=tile_info_pipeline_producer_group,
            consumer_group=tile_info_pipeline_consumer_group,
        )

        zero = release_zero(release_zero_arg) if cutlass.const_expr(release_zero_arg is not None) else None
        scheduler = self.create_streaming_input_scheduler(sched_params, padded_offsets, self._get_sched_counter_ptr(workspace_ptr), sched_storage, zero)
        scheduler.internal_init()

        # dBias SMEM setup
        if cutlass.const_expr(self.generate_dbias):
            sDbias = storage.sDbias.get_tensor(
                cute.make_layout(
                    (self.epi_tile[1] * 2, 32, len(self.epilog_warp_id)),
                    stride=(32, 1, self.epi_tile[1] * 2 * 32),
                )
            )

        # Tensor memory dealloc barrier init
        tmem = TmemAllocator(
            storage.tmem_holding_buf.ptr,
            barrier_for_retrieve=self.tmem_alloc_barrier,
            allocator_warp_id=self.epilog_warp_id[0],
            is_two_cta=use_2cta_instrs,
            two_cta_tmem_dealloc_mbar_ptr=storage.tmem_dealloc_mbar_ptr.ptr,
            arch="sm_107",
        )

        # Cluster arrive after barrier init
        if cute.size(self.cluster_shape_mn) > 1:
            cute.arch.cluster_arrive_relaxed()

        #
        # Setup smem tensor A/B/D/Scale
        #
        # (EPI_TILE_M, EPI_TILE_N, STAGE)
        sC = storage.sC.get_tensor(c_smem_layout_staged.outer, swizzle=c_smem_layout_staged.inner)
        sD = None
        if cutlass.const_expr(not self.store_d_directly):
            sD = storage.sD.get_tensor(d_smem_layout_staged.outer, swizzle=d_smem_layout_staged.inner)
        sD_col = None
        if cutlass.const_expr(self.generate_sfd):
            sD_col = storage.sD_col.get_tensor(d_smem_layout_staged.outer, swizzle=d_smem_layout_staged.inner)
        # (MMA, MMA_M, MMA_K, STAGE)
        sA = storage.sA.get_tensor(a_smem_layout_staged.outer, swizzle=a_smem_layout_staged.inner)
        # (MMA, MMA_N, MMA_K, STAGE)
        sB = storage.sB.get_tensor(b_smem_layout_staged.outer, swizzle=b_smem_layout_staged.inner)
        # (granularity_m, repeat_m), (granularity_k, repeat_k), num_scale_stage)
        sSFA = storage.sSFA.get_tensor(sfa_smem_layout_staged)
        # (granularity_n, repeat_n), (granularity_k, repeat_k), num_scale_stage)
        sSFB = storage.sSFB.get_tensor(sfb_smem_layout_staged)
        # Shared memory for amax reduction (one FP32 per epilogue warp)
        amax_layout = cute.make_layout((self.num_epilog_warps,))
        sAmax = storage.sAmax.get_tensor(amax_layout)
        # (expert_idx, tile_m_idx, tile_n_idx, k_tile_cnt)
        info_layout = cute.make_layout((4, self.num_tile_stage), stride=(1, 4))
        sInfo = sched_storage.sInfo.get_tensor(info_layout)

        #
        # Compute multicast mask for A/B buffer full
        #
        a_full_mcast_mask = None
        b_full_mcast_mask = None
        sfa_full_mcast_mask = None
        sfb_full_mcast_mask = None
        if cutlass.const_expr(self.is_a_mcast or self.is_b_mcast or use_2cta_instrs):
            a_full_mcast_mask = cpasync.create_tma_multicast_mask(cluster_layout_vmnk, block_in_cluster_coord_vmnk, mcast_mode=2)
            b_full_mcast_mask = cpasync.create_tma_multicast_mask(cluster_layout_vmnk, block_in_cluster_coord_vmnk, mcast_mode=1)
            sfa_full_mcast_mask = cpasync.create_tma_multicast_mask(cluster_layout_vmnk, block_in_cluster_coord_vmnk, mcast_mode=2)
            sfb_full_mcast_mask = cpasync.create_tma_multicast_mask(cluster_layout_sfb_vmnk, block_in_cluster_coord_sfb_vmnk, mcast_mode=1)

        #
        # Partition shared/tensor memory tensor for TiledMMA_A/B/D
        #
        # (MMA, MMA_M, MMA_K, STAGE)
        tCrA = tiled_mma.make_fragment_A(sA)
        # (MMA, MMA_N, MMA_K, STAGE)
        tCrB = tiled_mma.make_fragment_B(sB)
        # (MMA, MMA_M, MMA_N)
        acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
        # (MMA, MMA_M, MMA_N, STAGE)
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
        elif cutlass.const_expr(self.cta_tile_shape_mnk[1] == 192):
            tCtAcc_fake = tiled_mma.make_fragment_C(cute.append(acc_shape, self.num_acc_stage))
            tCtAcc_fake = cute.make_tensor(
                tCtAcc_fake.iterator,
                cute.make_layout(
                    tCtAcc_fake.shape,
                    stride=(
                        tCtAcc_fake.stride[0],
                        tCtAcc_fake.stride[1],
                        tCtAcc_fake.stride[2],
                        self.num_accumulator_tmem_stride,
                    ),
                ),
            )
        else:
            tCtAcc_fake = tiled_mma.make_fragment_C(cute.append(acc_shape, self.num_acc_stage))

        #
        # Cluster wait before tensor memory alloc
        #
        if cute.size(self.cluster_shape_mn) > 1:
            cute.arch.cluster_wait()
        else:
            self.cta_sync_barrier.arrive_and_wait()

        if total_tokens <= 0:
            cute.arch.nvvm.exit()
        k_tile_cnt = cute.ceil_div(cute.size(mB_nkl, mode=[1]), self.mma_tiler[2])

        #
        # Specialized Schedule warp (MoE Persistent Tile Scheduler)
        #
        if warp_idx == self.sched_warp_id:
            work_tile_info = scheduler.initial_work_tile_info()

            tile_info_producer_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.num_tile_stage)

            while work_tile_info.is_valid_tile:
                # sInfo format: (expert_idx, tile_m_idx, tile_n_idx, k_tile_cnt)
                tile_info_pipeline.producer_acquire(tile_info_producer_state)
                with cute.arch.elect_one():
                    sInfo[(0, tile_info_producer_state.index)] = work_tile_info.expert_idx
                    sInfo[(1, tile_info_producer_state.index)] = work_tile_info.tile_m_idx
                    sInfo[(2, tile_info_producer_state.index)] = work_tile_info.tile_n_idx
                    sInfo[(3, tile_info_producer_state.index)] = work_tile_info.k_tile_cnt
                cute.arch.fence_proxy("async.shared", space="cta")

                named_barrier_sync_unaligned(self.sched_sync_barrier.barrier_id, self.sched_sync_barrier.num_threads)
                tile_info_pipeline.producer_commit(tile_info_producer_state)
                tile_info_producer_state.advance()

                work_tile_info = scheduler.advance_to_next_work()

            # Send invalid tile signal: expert_idx = -1
            tile_info_pipeline.producer_acquire(tile_info_producer_state)
            with cute.arch.elect_one():
                sInfo[(0, tile_info_producer_state.index)] = cutlass.Int32(-1)
                sInfo[(1, tile_info_producer_state.index)] = cutlass.Int32(0)
                sInfo[(2, tile_info_producer_state.index)] = cutlass.Int32(0)
                sInfo[(3, tile_info_producer_state.index)] = cutlass.Int32(0)
            cute.arch.fence_proxy("async.shared", space="cta")
            named_barrier_sync_unaligned(self.sched_sync_barrier.barrier_id, self.sched_sync_barrier.num_threads)
            tile_info_pipeline.producer_commit(tile_info_producer_state)
            tile_info_producer_state.advance()
            tile_info_pipeline.producer_tail(tile_info_producer_state)

        #
        # Specialized TMA load warp
        #
        if warp_idx == self.tma_warp_id:
            ext = self._make_extension(workspace_ptr)

            ab_producer_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.num_ab_stage)
            if cutlass.const_expr(self.compact_sfa_sf_warp):
                sfa_rows_bar = storage.sfa_rows_mbar_ptr.data_ptr()
                tRsSFA, tRgSFA = self.compact_sfa_tma_init(sfa_rows_bar, tma_atom_sfa, mSFA_mkl, sSFA)
                # K tiles whose compact SFA box is loaded / handed to the MMA, over this warp's tiles
                sfa_rows_issued = cutlass.Int32(0)
                sfa_rows_done = cutlass.Int32(0)

            tile_info_consumer_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.num_tile_stage)

            # Get the first tile info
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
                # assert(k_tile_cnt == work_tile_info.k_tile_cnt)
                ext.update_expert_info(padded_offsets, work_tile_info.expert_idx)

                # Get per-expert real tensors + TMA desc ptrs via extension
                real_a, _ = ext.get_gmem_tensor("a", mA_mkl, padded_offsets, work_tile_info)
                real_b, desc_ptr_b = ext.get_gmem_tensor("b", mB_nkl, padded_offsets, work_tile_info)
                # compact_sfa_sf_warp: mSFA_mkl is the compact rows' TMA tensor, partitioned by compact_sfa_tma_init.
                real_sfa = real_a
                if cutlass.const_expr(not self.compact_sfa_sf_warp):
                    real_sfa, _ = ext.get_gmem_tensor("sfa", mSFA_mkl, padded_offsets, work_tile_info)
                real_sfb, desc_ptr_sfb = ext.get_gmem_tensor("sfb", mSFB_nkl, padded_offsets, work_tile_info)

                if cutlass.const_expr(self.cta_tile_shape_mnk[1] == 192):
                    x = real_sfb.stride[0][1]
                    y = cute.ceil_div(real_sfb.shape[0][1], 4)
                    new_shape = (
                        (real_sfb.shape[0][0], ((2, 2), y)),
                        real_sfb.shape[1],
                        real_sfb.shape[2],
                    )
                    x_times_3 = 3 * x
                    new_stride = (
                        (real_sfb.stride[0][0], ((x, x), x_times_3)),
                        real_sfb.stride[1],
                        real_sfb.stride[2],
                    )
                    real_sfb = cute.make_tensor(
                        real_sfb.iterator,
                        cute.make_layout(new_shape, stride=new_stride),
                    )

                # local_tile on per-expert tensors
                gA_mkl = cute.local_tile(real_a, cute.slice_(self.mma_tiler, (None, 0, None)), (None, None, None))
                gB_nkl = cute.local_tile(real_b, cute.slice_(self.mma_tiler, (0, None, None)), (None, None, None))
                gSFA_mkl = cute.local_tile(real_sfa, cute.slice_(self.mma_tiler, (None, 0, None)), (None, None, None))
                gSFB_nkl = cute.local_tile(real_sfb, cute.slice_(self.mma_tiler_sfb, (0, None, None)), (None, None, None))

                # MMA partition
                thr_mma = tiled_mma.get_slice(mma_tile_coord_v)
                thr_mma_sfb = tiled_mma_sfb.get_slice(mma_tile_coord_v)
                tCgA = thr_mma.partition_A(gA_mkl)
                tCgB = thr_mma.partition_B(gB_nkl)
                tCgSFA = thr_mma.partition_A(gSFA_mkl)
                tCgSFB = thr_mma_sfb.partition_B(gSFB_nkl)

                # TMA partition A
                a_cta_layout = cute.make_layout(cute.slice_(cluster_layout_vmnk, (0, 0, None, 0)).shape)
                tAsA, tAgA = cpasync.tma_partition(
                    tma_atom_a,
                    block_in_cluster_coord_vmnk[2],
                    a_cta_layout,
                    cute.group_modes(sA, 0, 3),
                    cute.group_modes(tCgA, 0, 3),
                )
                # TMA partition B
                b_cta_layout = cute.make_layout(cute.slice_(cluster_layout_vmnk, (0, None, 0, 0)).shape)
                tBsB, tBgB = cpasync.tma_partition(
                    tma_atom_b,
                    block_in_cluster_coord_vmnk[1],
                    b_cta_layout,
                    cute.group_modes(sB, 0, 3),
                    cute.group_modes(tCgB, 0, 3),
                )
                # TMA partition SFA
                sfa_cta_layout = a_cta_layout
                tAsSFA, tAgSFA = tAsA, tAgA
                if cutlass.const_expr(not self.compact_sfa_sf_warp):
                    tAsSFA, tAgSFA = cpasync.tma_partition(
                        tma_atom_sfa,
                        block_in_cluster_coord_vmnk[2],
                        sfa_cta_layout,
                        cute.group_modes(sSFA, 0, 3),
                        cute.group_modes(tCgSFA, 0, 3),
                    )
                    tAsSFA = cute.filter_zeros(tAsSFA)
                    tAgSFA = cute.filter_zeros(tAgSFA)
                # TMA partition SFB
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

                # Slice to per mma tile index (L=0 since domain already offset'd)
                mma_tile_coord_m = work_tile_info.tile_m_idx // cute.size(tiled_mma.thr_id.shape)
                mma_tile_coord_n = work_tile_info.tile_n_idx
                tAgA_slice = tAgA[(None, mma_tile_coord_m, None, 0)]
                tBgB_slice = tBgB[(None, mma_tile_coord_n, None, 0)]
                tAgSFA_slice = tAgSFA[(None, mma_tile_coord_m, None, 0)]
                slice_n = mma_tile_coord_n
                if cutlass.const_expr(self.cta_tile_shape_mnk[1] == 64):
                    slice_n = mma_tile_coord_n // 2
                tBgSFB_slice = tBgSFB[(None, slice_n, None, 0)]

                # The producer wrote A and SFA through the generic proxy: order both before this tile's TMA loads.
                self.streaming_input_tile_fence()
                if cutlass.const_expr(self.compact_sfa_sf_warp):
                    # This CTA tile's 128 rows (token_offset is a multiple of the 256-row expert alignment)
                    sfa_rows_tile = ext.token_offset // self.cta_tile_shape_mnk[0] + work_tile_info.tile_m_idx

                # Peek (try_wait) AB buffer empty
                peek_ab_empty_status = cutlass.Boolean(1)
                if k_tile_cnt > 0:
                    peek_ab_empty_status = ab_pipeline.producer_try_acquire(ab_producer_state)

                #
                # Tma load loop
                #
                for k_tile in cutlass.range(0, k_tile_cnt, 1, unroll=1):
                    tAgA_k = tAgA_slice[(None, k_tile)]
                    tBgB_k = tBgB_slice[(None, k_tile)]
                    tAgSFA_k = tAgSFA_slice[(None, k_tile)]
                    tBgSFB_k = tBgSFB_slice[(None, k_tile)]
                    tAsA_pipe = tAsA[(None, ab_producer_state.index)]
                    tBsB_pipe = tBsB[(None, ab_producer_state.index)]
                    tAsSFA_pipe = tAsSFA[(None, ab_producer_state.index)]
                    tBsSFB_pipe = tBsSFB[(None, ab_producer_state.index)]

                    tma_bar = ab_pipeline.producer_get_barrier(ab_producer_state)

                    # Conditionally wait for AB buffer empty
                    ab_pipeline.producer_acquire(ab_producer_state, peek_ab_empty_status)
                    ab_producer_state_next = ab_producer_state.clone()
                    ab_producer_state_next.advance()
                    if k_tile < k_tile_cnt - 1:
                        peek_ab_empty_status = ab_pipeline.producer_try_acquire(ab_producer_state_next)

                    # TMA load A (contiguous, global desc)
                    cute.copy(
                        tma_atom_a,
                        tAgA_k,
                        tAsA_pipe,
                        tma_bar_ptr=tma_bar,
                        mcast_mask=a_full_mcast_mask,
                    )
                    # TMA load B (discrete, per-expert desc from workspace)
                    cute.copy(
                        tma_atom_b,
                        tBgB_k,
                        tBsB_pipe,
                        tma_bar_ptr=tma_bar,
                        mcast_mask=b_full_mcast_mask,
                        tma_desc_ptr=desc_ptr_b,
                    )
                    # TMA load SFA (contiguous, global desc)
                    if cutlass.const_expr(not self.compact_sfa_sf_warp):
                        cute.copy(
                            tma_atom_sfa,
                            tAgSFA_k,
                            tAsSFA_pipe,
                            tma_bar_ptr=tma_bar,
                            mcast_mask=sfa_full_mcast_mask,
                        )
                    # TMA load SFB (discrete, per-expert desc from workspace)
                    cute.copy(
                        tma_atom_sfb,
                        tBgSFB_k,
                        tBsSFB_pipe,
                        tma_bar_ptr=tma_bar,
                        mcast_mask=sfb_full_mcast_mask,
                        tma_desc_ptr=desc_ptr_sfb,
                    )
                    if cutlass.const_expr(self.compact_sfa_sf_warp):
                        sfa_rows_issued, sfa_rows_done = self.compact_sfa_tma_issue(
                            tma_atom_sfa,
                            tRsSFA,
                            tRgSFA,
                            sfa_rows_tile,
                            ab_pipeline,
                            sfa_rows_bar,
                            ab_producer_state.index,
                            k_tile,
                            sfa_rows_issued,
                            sfa_rows_done,
                            cta_rank_in_cluster - mma_tile_coord_v,
                        )

                    # Peek (try_wait) AB buffer empty for next k_tile
                    ab_producer_state = ab_producer_state_next

                #
                # Advance to next tile
                #
                tile_info_pipeline.consumer_wait(tile_info_consumer_state)
                for idx in cutlass.range(4, unroll_full=True):
                    tile_info[idx] = sInfo[(idx, tile_info_consumer_state.index)]
                is_valid_tile = tile_info[0] >= cutlass.Int32(0)
                cute.arch.fence_proxy("async.shared", space="cta")
                tile_info_pipeline.consumer_release(tile_info_consumer_state)
                tile_info_consumer_state.advance()
            if cutlass.const_expr(self.compact_sfa_sf_warp):
                self.compact_sfa_tma_drain(ab_pipeline, sfa_rows_bar, sfa_rows_issued, sfa_rows_done, cta_rank_in_cluster - mma_tile_coord_v)
            #
            # Wait A/B buffer empty
            #
            ab_pipeline.producer_tail(ab_producer_state)

        #
        # Specialized MMA warp
        #
        if warp_idx == self.mma_warp_id:
            #
            # Bar sync for retrieve tensor memory ptr from shared mem
            #
            named_barrier_sync_unaligned(self.tmem_alloc_barrier.barrier_id, self.tmem_alloc_barrier.num_threads)

            #
            # Retrieving tensor memory ptr and make accumulator tensor
            #
            acc_tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
            # (MMA, MMA_M, MMA_N, STAGE)
            tCtAcc_base = cute.make_tensor(acc_tmem_ptr, tCtAcc_fake.layout)

            # Make SFA tmem tensor
            sfa_tmem_ptr = cute.recast_ptr(
                acc_tmem_ptr + self.num_accumulator_tmem_cols,
                dtype=self.sf_dtype,
            )
            # (MMA, MMA_M, MMA_K)
            tCtSFA_layout = blockscaled_utils.make_tmem_layout_sfa(
                tiled_mma,
                self.mma_tiler,
                self.sf_vec_size,
                cute.slice_(sfa_smem_layout_staged, (None, None, None, 0)),
            )
            tCtSFA = cute.make_tensor(sfa_tmem_ptr, tCtSFA_layout)

            # Make SFB tmem tensor
            sfb_tmem_ptr = cute.recast_ptr(
                acc_tmem_ptr + self.num_accumulator_tmem_cols + self.num_sfa_tmem_cols,
                dtype=self.sf_dtype,
            )
            # (MMA, MMA_N, MMA_K)
            tCtSFB_layout = blockscaled_utils.make_tmem_layout_sfb(
                tiled_mma,
                self.mma_tiler,
                self.sf_vec_size,
                cute.slice_(sfb_smem_layout_staged, (None, None, None, 0)),
            )
            tCtSFB = cute.make_tensor(sfb_tmem_ptr, tCtSFB_layout)

            # Partition for S2T copy of SFA/SFB
            #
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
            if cutlass.const_expr(self.compact_sfa_sf_warp):
                # The compact rows' images into the 128-lane SFA layout (CompactSfaTmem128Mixin)
                sfa_tmem_cols = acc_tmem_ptr + self.num_accumulator_tmem_cols
                tiled_copy_s2t_sfa, tCsSFA_compact_s2t, tCtSFA_slots = self.compact_sfa_s2t(sSFA, sfa_tmem_cols)

            ab_consumer_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.num_ab_stage)
            acc_producer_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.num_acc_stage)

            tile_info_consumer_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.num_tile_stage)

            # Get the first tile info (sInfo format: expert_idx, tile_m_idx, tile_n_idx, k_tile_cnt)
            tile_info = cute.make_rmem_tensor((4,), cutlass.Int32)
            tile_info_pipeline.consumer_wait(tile_info_consumer_state)
            for idx in cutlass.range(4, unroll_full=True):
                tile_info[idx] = sInfo[(idx, tile_info_consumer_state.index)]
            is_valid_tile = tile_info[0] >= cutlass.Int32(0)
            cute.arch.fence_proxy("async.shared", space="cta")
            tile_info_pipeline.consumer_release(tile_info_consumer_state)
            tile_info_consumer_state.advance()

            while is_valid_tile:
                # Peek (try_wait) AB buffer full for k_tile = 0
                peek_ab_full_status = cutlass.Boolean(1)
                if k_tile_cnt > 0 and is_leader_cta:
                    peek_ab_full_status = ab_pipeline.consumer_try_wait(ab_consumer_state)

                # sInfo: (expert_idx, tile_m_idx, tile_n_idx, k_tile_cnt)
                mma_tile_coord_mnl = (
                    tile_info[1] // cute.size(tiled_mma.thr_id.shape),
                    tile_info[2],
                    cutlass.Int32(0),
                )

                # Get accumulator stage index
                if cutlass.const_expr(self.overlapping_accum):
                    acc_stage_index = acc_producer_state.phase ^ 1
                else:
                    acc_stage_index = acc_producer_state.index

                tCtAcc = tCtAcc_base[(None, None, None, acc_stage_index)]
                tCtSFB_mma = tCtSFB
                if cutlass.const_expr(self.cta_tile_shape_mnk[1] == 192):
                    # If an ODD tile, shift the TMEM start address for cta_tile_shape_n=192 case by two words
                    offset = cutlass.Int32(2) if mma_tile_coord_mnl[1] % 2 == 1 else cutlass.Int32(0)
                    shifted_ptr = cute.recast_ptr(
                        acc_tmem_ptr + self.num_accumulator_tmem_cols + self.num_sfa_tmem_cols + offset,
                        dtype=self.sf_dtype,
                    )
                    tCtSFB_mma = cute.make_tensor(shifted_ptr, tCtSFB_layout)
                elif cutlass.const_expr(self.cta_tile_shape_mnk[1] == 64):
                    # Move in increments of 64 columns of SFB
                    offset = cutlass.Int32((mma_tile_coord_mnl[1] % 2) * 2)
                    shifted_ptr = cute.recast_ptr(
                        acc_tmem_ptr + self.num_accumulator_tmem_cols + self.num_sfa_tmem_cols + offset,
                        dtype=self.sf_dtype,
                    )
                    tCtSFB_mma = cute.make_tensor(shifted_ptr, tCtSFB_layout)
                #
                # Wait for accumulator buffer empty
                #
                if is_leader_cta:
                    acc_pipeline.producer_acquire(acc_producer_state)
                    if cutlass.const_expr(self.enable_breuse and cute.size(tCtAcc.layout, mode=[1]) == 2 and cute.size(tCtAcc.layout, mode=[2]) == 1):
                        tCtAcc_bkeep = tCtAcc[(None, 0, 0)]
                        tCtAcc_breuse = tCtAcc[(None, 1, 0)]
                        tiled_mma_bkeep.set(tcgen05.Field.ACCUMULATE, False)
                        tiled_mma_breuse.set(tcgen05.Field.ACCUMULATE, False)
                    else:
                        tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                    for k_tile in cutlass.range(0, k_tile_cnt, 1, unroll=1):
                        # Conditionally wait for AB buffer full
                        ab_pipeline.consumer_wait(ab_consumer_state, peek_ab_full_status)
                        ab_consumer_state_next = ab_consumer_state.clone()
                        ab_consumer_state_next.advance()
                        if k_tile < k_tile_cnt - 1:
                            peek_ab_full_status = ab_pipeline.consumer_try_wait(ab_consumer_state_next)

                        #  Copy SFA/SFB from smem to tmem
                        s2t_stage_coord = (
                            None,
                            None,
                            None,
                            None,
                            ab_consumer_state.index,
                        )
                        if cutlass.const_expr(not self.compact_sfa_sf_warp):
                            tCsSFA_compact_s2t_staged = tCsSFA_compact_s2t[s2t_stage_coord]
                        tCsSFB_compact_s2t_staged = tCsSFB_compact_s2t[s2t_stage_coord]
                        if cutlass.const_expr(self.compact_sfa_sf_warp):
                            self.compact_sfa_acquire(ab_pipeline, ab_consumer_state)
                            tCtSFA_k = self.compact_sfa_copy(
                                tiled_copy_s2t_sfa,
                                tCsSFA_compact_s2t,
                                tCtSFA_slots,
                                sfa_tmem_cols,
                                ab_consumer_state.index,
                                k_tile,
                                cute.size(tCrA, mode=[2]),
                            )
                        else:
                            cute.copy(
                                tiled_copy_s2t_sfa,
                                tCsSFA_compact_s2t_staged,
                                tCtSFA_compact_s2t,
                            )
                        cute.copy(
                            tiled_copy_s2t_sfb,
                            tCsSFB_compact_s2t_staged,
                            tCtSFB_compact_s2t,
                        )

                        # tCtAcc += tCrA * tCrSFA * tCrB * tCrSFB
                        num_kblocks = cute.size(tCrA, mode=[2])

                        for kblock_idx in cutlass.range(num_kblocks, unroll_full=True):
                            # Set SFA/SFB tensor to tiled_mma
                            sf_kblock_coord = (None, None, kblock_idx)

                            if cutlass.const_expr(self.enable_breuse and cute.size(tCtAcc.layout, mode=[1]) == 2 and cute.size(tCtAcc.layout, mode=[2]) == 1):
                                a_kblk_crd_keep = (None, 0, kblock_idx, ab_consumer_state.index)
                                a_kblk_crd_reuse = (None, 1, kblock_idx, ab_consumer_state.index)
                                b_kblk_crd = (None, 0, kblock_idx, ab_consumer_state.index)
                                sfa_kblk_crd_keep = (None, 0, kblock_idx)
                                sfa_kblk_crd_reuse = (None, 1, kblock_idx)
                                sfb_kblk_crd = (None, 0, kblock_idx)
                                # Bkeep: accumulate A_upper × B
                                tiled_mma_bkeep.set(tcgen05.Field.ACCUMULATE, k_tile != 0 or kblock_idx != 0)
                                cute.gemm(
                                    tiled_mma_bkeep,
                                    tCtAcc_bkeep,
                                    [tCrA[a_kblk_crd_keep], tCtSFA[sfa_kblk_crd_keep]],
                                    [tCrB[b_kblk_crd], tCtSFB_mma[sfb_kblk_crd]],
                                    tCtAcc_bkeep,
                                )
                                # Breuse: accumulate A_lower × B (reuses B)
                                tiled_mma_breuse.set(tcgen05.Field.ACCUMULATE, k_tile != 0 or kblock_idx != 0)
                                cute.gemm(
                                    tiled_mma_breuse,
                                    tCtAcc_breuse,
                                    [tCrA[a_kblk_crd_reuse], tCtSFA[sfa_kblk_crd_reuse]],
                                    [tCrB[b_kblk_crd], tCtSFB_mma[sfb_kblk_crd]],
                                    tCtAcc_breuse,
                                )
                            elif cutlass.const_expr(self.compact_sfa_sf_warp):
                                self.compact_sfa_mma(
                                    tCtAcc[(None, 0, 0)],
                                    tCrA[(None, 0, kblock_idx, ab_consumer_state.index)],
                                    tCrB[(None, 0, kblock_idx, ab_consumer_state.index)],
                                    tCtSFA_k[(None, kblock_idx)],
                                    tCtSFB_mma[(None, 0, kblock_idx)],
                                    k_tile != 0 or kblock_idx != 0,
                                )
                            else:
                                kblock_coord = (
                                    None,
                                    None,
                                    kblock_idx,
                                    ab_consumer_state.index,
                                )
                                tiled_mma.set(
                                    tcgen05.Field.SFA,
                                    tCtSFA[sf_kblock_coord].iterator,
                                )
                                tiled_mma.set(
                                    tcgen05.Field.SFB,
                                    tCtSFB_mma[sf_kblock_coord].iterator,
                                )

                                cute.gemm(
                                    tiled_mma,
                                    tCtAcc,
                                    tCrA[kblock_coord],
                                    tCrB[kblock_coord],
                                    tCtAcc,
                                )
                                # Enable accumulate on tCtAcc after first kblock
                                tiled_mma.set(tcgen05.Field.ACCUMULATE, True)

                        # Async arrive AB buffer empty
                        ab_pipeline.consumer_release(ab_consumer_state)
                        ab_consumer_state = ab_consumer_state_next
                    acc_pipeline.producer_commit(acc_producer_state)

                # Peek (try_wait) Acc buffer empty for k_tile = k_tile + 1
                acc_producer_state.advance()

                #
                # Advance to next tile
                #
                tile_info_pipeline.consumer_wait(tile_info_consumer_state)
                for idx in cutlass.range(4, unroll_full=True):
                    tile_info[idx] = sInfo[(idx, tile_info_consumer_state.index)]
                is_valid_tile = tile_info[0] >= cutlass.Int32(0)
                cute.arch.fence_proxy("async.shared", space="cta")
                tile_info_pipeline.consumer_release(tile_info_consumer_state)
                tile_info_consumer_state.advance()
            #
            # Wait for accumulator buffer empty
            #
            acc_pipeline.producer_tail(acc_producer_state)

        #
        # Specialized epilogue warps
        #
        if warp_idx < self.mma_warp_id:
            #
            # Alloc tensor memory buffer
            #
            tmem.allocate(self.num_tmem_alloc_cols)

            #
            # Bar sync for retrieve tensor memory ptr from shared memory
            #
            named_barrier_sync_unaligned(self.tmem_alloc_barrier.barrier_id, self.tmem_alloc_barrier.num_threads)

            #
            # Retrieving tensor memory ptr and make accumulator tensor
            #
            tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
            # (MMA, MMA_M, MMA_N, STAGE)
            tCtAcc_base = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)

            #
            # Partition for epilogue (SMEM/TMEM/register - invariant across experts)
            #
            epi_tidx = tidx

            # Shape-only partition on global tensor (invariant setup for t2r copy atom)
            thr_mma_epi = tiled_mma.get_slice(mma_tile_coord_v)
            gD_mnl_shape = cute.local_tile(mD_mnl, cute.slice_(self.mma_tiler_d, (None, None, 0)), (None, None, None))
            tCgD_shape = thr_mma_epi.partition_C(gD_mnl_shape)

            if cutlass.const_expr(self.enable_breuse):
                # Merge bkeep/breuse M-split (mode1=2) into the M dimension for epilogue
                tCtAcc_epi_input = transform_partitioned_tensor_layout(tCtAcc_base)
                tCgD_epi_input = transform_partitioned_tensor_layout(tCgD_shape)
            else:
                tCtAcc_epi_input = tCtAcc_base
                tCgD_epi_input = tCgD_shape

            (
                tiled_copy_t2r,
                tTR_tAcc_base,
                tTR_rAcc,
            ) = self.epilog_tmem_copy_and_partition(epi_tidx, tCtAcc_epi_input, tCgD_epi_input, epi_tile, use_2cta_instrs)

            tTR_rC1 = cute.make_rmem_tensor(tTR_rAcc.shape, self.c_dtype)
            tTR_rC2 = cute.make_rmem_tensor(tTR_rAcc.shape, self.c_dtype)
            tiled_copy_s2r, tRS_rC1, tRS_rC2, tRS_sC = self.epilog_smem_copy_and_partition_load(tiled_copy_t2r, tTR_rC1, tTR_rC2, epi_tidx, sC)

            tTR_rD1 = cute.make_rmem_tensor(tTR_rAcc.shape, self.d_dtype)
            tTR_rD2 = cute.make_rmem_tensor(tTR_rAcc.shape, self.d_dtype)
            tiled_copy_r2s, tRS_rD1, tRS_rD2, tRS_sD = self.epilog_smem_copy_and_partition_store(tiled_copy_t2r, tTR_rD1, tTR_rD2, epi_tidx, sD)
            if cutlass.const_expr(self.generate_sfd):
                tTR_rD1_col = cute.make_rmem_tensor(tTR_rAcc.shape, self.d_dtype)
                tTR_rD2_col = cute.make_rmem_tensor(tTR_rAcc.shape, self.d_dtype)
                (
                    tiled_copy_r2s,
                    tRS_rD1_col,
                    tRS_rD2_col,
                    tRS_sD_col,
                ) = self.epilog_smem_copy_and_partition_store(tiled_copy_t2r, tTR_rD1_col, tTR_rD2_col, epi_tidx, sD_col)
                if cutlass.const_expr(self.generate_h):
                    tRS_rH = cute.make_rmem_tensor_like(tRS_rD1_col)

                norm_const = cutlass.Float32(norm_const_tensor[0])
                d_rcp_limits = get_dtype_rcp_limits(self.d_dtype)
                if cutlass.const_expr(self.generate_h):
                    sColScratch = storage.sColScratch.get_tensor(cute.make_layout((64, self.num_epilog_warps), stride=(1, 64)))
                    column_scratch = sColScratch[(None, warp_idx % self.num_epilog_warps)]

            # Extension for per-expert domain conversion in epilogue
            epi_ext = self._make_extension(workspace_ptr)

            acc_consumer_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.num_acc_stage)

            # Load C pipeline
            c_pipeline_consumer_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.num_c_stage)

            # Threads/warps participating in tma store pipeline
            d_producer_group = pipeline.CooperativeGroup(
                pipeline.Agent.Thread,
                32 * len(self.epilog_warp_id),
            )
            d_pipeline = None
            if cutlass.const_expr(not self.store_d_directly):
                num_d_stages = self.num_d_stage // 2
                d_pipeline = pipeline.PipelineTmaStore.create(
                    num_stages=num_d_stages,
                    producer_group=d_producer_group,
                )

            tile_info_consumer_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.num_tile_stage)

            # Get the first tile info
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
                # sInfo: (expert_idx, tile_m_idx, tile_n_idx, k_tile_cnt)
                epi_work_tile_info = MoEWorkTileInfo(
                    expert_idx=tile_info[0],
                    tile_m_idx=tile_info[1],
                    tile_n_idx=tile_info[2],
                    k_tile_cnt=tile_info[3],
                )
                expert_idx = epi_work_tile_info.expert_idx
                # N is doubled for dGLU dual output
                mma_tile_coord_mnl = (
                    epi_work_tile_info.tile_m_idx // cute.size(tiled_mma.thr_id.shape),
                    epi_work_tile_info.tile_n_idx * 2,
                    cutlass.Int32(0),
                )

                #
                # Get alpha/beta for current expert
                #
                alpha_val = alpha[expert_idx]
                beta_val = beta[expert_idx]
                epi_ext.update_expert_info(padded_offsets, expert_idx)

                #
                # Per-expert gmem tensor setup via extension
                #
                real_d, _ = epi_ext.get_gmem_tensor("d", mD_mnl, padded_offsets, epi_work_tile_info)
                gD_mnl_loop = cute.local_tile(real_d, cute.slice_(self.mma_tiler_d, (None, None, 0)), (None, None, None))
                thr_mma_epi = tiled_mma.get_slice(mma_tile_coord_v)
                tCgD_loop = thr_mma_epi.partition_C(gD_mnl_loop)

                if cutlass.const_expr(not self.store_d_directly):
                    if cutlass.const_expr(self.enable_breuse):
                        tCgD_loop_epi = transform_partitioned_tensor_layout(tCgD_loop)
                        gD_epi_tr = cute.flat_divide(tCgD_loop_epi, epi_tile)
                        sD_for_tma = cute.group_modes(sD, 0, 2)
                        gD_for_tma_tr = cute.group_modes(gD_epi_tr, 0, 2)
                        bSG_sD, bSG_gD_partitioned = cpasync.tma_partition(
                            tma_atom_d,
                            0,
                            cute.make_layout(1),
                            sD_for_tma,
                            gD_for_tma_tr,
                        )
                    else:
                        bSG_sD, bSG_gD_partitioned = self.epilog_gmem_copy_and_partition(epi_tidx, tma_atom_d, tCgD_loop, epi_tile, sD)
                    bSG_gD = bSG_gD_partitioned[(None, None, None, mma_tile_coord_mnl[0], mma_tile_coord_mnl[1], 0)]
                    bSG_gD = cute.group_modes(bSG_gD, 1, cute.rank(bSG_gD))

                if cutlass.const_expr(self.generate_sfd_col):
                    real_d_col, _ = epi_ext.get_gmem_tensor("d_col", mD_col_mnl, padded_offsets, epi_work_tile_info)
                    gD_col_mnl_loop = cute.local_tile(real_d_col, cute.slice_(self.mma_tiler_d, (None, None, 0)), (None, None, None))
                    tCgD_col_loop = thr_mma_epi.partition_C(gD_col_mnl_loop)
                    if cutlass.const_expr(self.enable_breuse):
                        tCgD_col_loop_epi = transform_partitioned_tensor_layout(tCgD_col_loop)
                        gD_col_epi_tr = cute.flat_divide(tCgD_col_loop_epi, epi_tile)
                        sD_col_for_tma = cute.group_modes(sD_col, 0, 2)
                        gD_col_for_tma_tr = cute.group_modes(gD_col_epi_tr, 0, 2)
                        bSG_sD_col, bSG_gD_col_partitioned = cpasync.tma_partition(
                            tma_atom_d_col,
                            0,
                            cute.make_layout(1),
                            sD_col_for_tma,
                            gD_col_for_tma_tr,
                        )
                    else:
                        bSG_sD_col, bSG_gD_col_partitioned = self.epilog_gmem_copy_and_partition(epi_tidx, tma_atom_d_col, tCgD_col_loop, epi_tile, sD_col)
                    bSG_gD_col = bSG_gD_col_partitioned[(None, None, None, mma_tile_coord_mnl[0], mma_tile_coord_mnl[1], 0)]
                    bSG_gD_col = cute.group_modes(bSG_gD_col, 1, cute.rank(bSG_gD_col))

                # Get accumulator stage index
                if cutlass.const_expr(self.overlapping_accum):
                    acc_stage_index = acc_consumer_state.phase
                    reverse_subtile = cutlass.Boolean(True) if acc_stage_index == 0 else cutlass.Boolean(False)
                else:
                    acc_stage_index = acc_consumer_state.index

                # Set tensor memory buffer for current tile
                # (T2R, T2R_M, T2R_N, EPI_M, EPI_M)
                tTR_tAcc = tTR_tAcc_base[(None, None, None, None, None, acc_stage_index)]

                if cutlass.const_expr(self.generate_sfd):
                    regPerSubtile = 4
                    sfd_row_tile = (
                        cute.make_layout(128),
                        cute.make_layout(32 * regPerSubtile),
                    )
                    # SFD Row: tile_atom_to_shape_SF layout, same path as SFA
                    real_sfd_row, _ = epi_ext.get_gmem_tensor("sfd", mSFDRow_mnl, padded_offsets, epi_work_tile_info)
                    gSFDRow_mnl = cute.local_tile(real_sfd_row, sfd_row_tile, (None, None, None))
                    # AST has trouble tracking the constexpr values to loop args.
                    tiled_copy_t2r_local, _, _ = self.epilog_tmem_copy_and_partition(epi_tidx, tCtAcc_epi_input, tCgD_epi_input, epi_tile, use_2cta_instrs)
                    thr_copy_t2r_local = tiled_copy_t2r_local.get_slice(tidx)
                    tCgSFDRow_mnl = thr_copy_t2r_local.partition_D(gSFDRow_mnl)
                    tCgSFDRow_mnl = cute.filter_zeros(tCgSFDRow_mnl)
                    tCrSFDRow = cute.make_rmem_tensor(tCgSFDRow_mnl[(None, None, None, 0, 0, 0)].layout, self.sf_dtype)
                    tCrSFDRow_pvscale = cute.make_rmem_tensor_like(tCrSFDRow, cutlass.Float32)
                    tCgSFDRow_mn = tCgSFDRow_mnl[(None, None, None, None, None, 0)]
                    if cutlass.const_expr(self.generate_h):
                        tCrSFHCol_pvscale = cute.make_rmem_tensor_like(tCrSFDRow_pvscale.layout, cutlass.Float32)

                    if cutlass.const_expr(self.generate_sfd_col):
                        # SFD Col: layout depends on discrete_col_sfd
                        if cutlass.const_expr(self.use_discrete_col_sfd):
                            # discrete_col_sfd uses tile_atom_to_shape_SF layout
                            real_sfd_col, _ = epi_ext.get_gmem_tensor("sfd", mSFDCol_mnl, padded_offsets, epi_work_tile_info)
                        else:
                            # non-discrete uses BlockScaledBasicChunk layout
                            real_sfd_col, _ = epi_ext.get_gmem_tensor("sfd_col", mSFDCol_mnl, padded_offsets, epi_work_tile_info)
                        gSFDCol_mnl = cute.local_tile(real_sfd_col, sfd_row_tile, (None, None, None))
                        thr_layout = cute.make_ordered_layout((4, 32), order=(1, 0))
                        val_layout = cute.make_ordered_layout((1,), order=(0,))
                        copy_atom_sfd_col_quant = cute.make_copy_atom(
                            cute.nvgpu.CopyUniversalOp(),
                            gSFDCol_mnl.element_type,
                            num_bits_per_copy=8,
                        )
                        tiled_copy_sfd_col_quant = cute.make_tiled_copy_tv(copy_atom_sfd_col_quant, thr_layout, val_layout)
                        thr_copy_sfd_col_quant = tiled_copy_sfd_col_quant.get_slice(tidx)
                        tCgSFDCol_mnl = thr_copy_sfd_col_quant.partition_D(cute.filter_zeros(gSFDCol_mnl))
                        tCgSFDCol_mnl = cute.filter_zeros(tCgSFDCol_mnl)
                        if cutlass.const_expr(self.use_discrete_col_sfd):
                            tCgSFDCol_mnl = self.create_and_partition_new_SFDCol(real_sfd_col)
                        tCrSFDCol = cute.make_rmem_tensor(tCrSFDRow.layout, tCrSFDRow.element_type)
                        tCrSFDCol_pvscale = cute.make_rmem_tensor_like(tCrSFDRow_pvscale.layout, cutlass.Float32)
                        tCgSFDCol_mn = tCgSFDCol_mnl[(None, None, None, None, None, 0)]
                        if cutlass.const_expr(self.glu_layout == "gate_then_up" and self.use_discrete_col_sfd):
                            # Discrete column scales use expert-local M atom capacity.
                            # The extension provides the plane pointer; quantization
                            # indexes the transposed scale atom layout within it.
                            canonical_sfd_col_layout = cute.tile_to_shape(
                                blockscaled_utils.BlockScaledBasicChunk(self.sf_vec_size, OperandMajorMode.MN).layout,
                                (cute.size(real_sfd_col, mode=[0]), cute.size(real_sfd_col, mode=[1]), real_sfd_col.shape[2]),
                                (1, 2, 3),
                            )
                            real_sfd_col = cute.make_tensor(real_sfd_col.iterator, canonical_sfd_col_layout)

                if cutlass.const_expr(self.generate_amax):
                    thread_tile_amax = cutlass.Float32(0.0)

                #
                # Get PROB (per-expert local M position)
                #
                mPosition = (
                    (epi_work_tile_info.tile_m_idx // cute.size(tiled_mma.thr_id.shape)) * self.mma_tiler[0]
                    + mma_tile_coord_v * (self.mma_tiler[0] // cute.size(tiled_mma.thr_id.shape))
                    + tidx
                )
                mProb = cutlass.Float32(1.0)
                mProb_bk = cutlass.Float32(1.0)
                mProb_br = cutlass.Float32(1.0)
                if cutlass.const_expr(self.has_prob):
                    real_prob, _ = epi_ext.get_gmem_tensor("prob", prob, padded_offsets, epi_work_tile_info)
                    mProb = real_prob[mPosition, 0, 0]
                if cutlass.const_expr(self.enable_breuse):
                    # Two M halves: bkeep (rows 0..cta_m/2-1) and breuse (rows cta_m/2..cta_m-1)
                    mPosition_bk = mPosition
                    mPosition_br = mPosition + (self.cta_tile_shape_mnk[0] // 2)
                    if cutlass.const_expr(self.has_prob):
                        mProb_bk = real_prob[mPosition_bk, 0, 0]
                        mProb_br = real_prob[mPosition_br, 0, 0]
                    mProb = mProb_bk
                if cutlass.const_expr(self.generate_dprob):
                    dProbVal = cutlass.Float32(0.0)
                    if cutlass.const_expr(self.enable_breuse):
                        dProbVal_bk = cutlass.Float32(0.0)
                        dProbVal_br = cutlass.Float32(0.0)

                #
                # Wait for accumulator buffer full
                #
                acc_pipeline.consumer_wait(acc_consumer_state)
                tTR_tAcc = cute.group_modes(tTR_tAcc, 3, cute.rank(tTR_tAcc))

                # Initialize thread-local amax accumulator for this tile
                if cutlass.const_expr(self.generate_amax):
                    thread_tile_amax_1 = cutlass.Float32(0.0)
                    thread_tile_amax_2 = cutlass.Float32(0.0)

                #
                # Store accumulator to global memory in subtiles
                #
                copy_atom_t2r = sm100_utils.get_tmem_load_op(
                    self.cta_tile_shape_mnk,
                    self.d_layout,
                    self.d_dtype,
                    self.acc_dtype,
                    epi_tile,
                    use_2cta_instrs,
                )
                subtile_cnt = cute.size(tTR_tAcc.shape, mode=[3])
                # Deterministic dprob: park each subtile's partial in its own slot and sum in
                # canonical order after the loop (see dprob_slot_parking).
                if cutlass.const_expr(self.dprob_slot_parking and self.generate_dprob):
                    dProbParts = cute.make_rmem_tensor(cute.make_layout((subtile_cnt,)), cutlass.Float32)
                    for part_idx in cutlass.range_constexpr(subtile_cnt):
                        dProbParts[part_idx] = cutlass.Float32(0.0)
                for subtile_idx in cutlass.range(0, subtile_cnt, 1, unroll=1):
                    real_subtile_idx = subtile_idx
                    if cutlass.const_expr(self.overlapping_accum):
                        if reverse_subtile:
                            real_subtile_idx = self.cta_tile_shape_mnk[1] // self.epi_tile_n_required - 1 - subtile_idx

                    tTR_tAcc_mn = tTR_tAcc[(None, None, None, real_subtile_idx)]
                    cute.copy(copy_atom_t2r, tTR_tAcc_mn, tTR_rAcc)

                    # Update mProb based on which M half this subtile belongs to.
                    if cutlass.const_expr(self.enable_breuse):
                        if real_subtile_idx % 2 == 0:
                            mProb = mProb_bk
                        else:
                            mProb = mProb_br

                    #
                    # Async arrive accumulator buffer empty ealier when overlapping_accum is enabled
                    #
                    if cutlass.const_expr(self.overlapping_accum):
                        bReleaseAcc = subtile_idx == (self.iter_acc_early_release_in_epilogue)
                        if bReleaseAcc:
                            # Fence for TMEM load
                            cute.arch.fence_view_async_tmem_load()
                            with cute.arch.elect_one():
                                acc_pipeline.consumer_release(acc_consumer_state)
                            acc_consumer_state.advance()

                    # Wait for C1/C2 load to complete
                    c_pipeline.consumer_wait(c_pipeline_consumer_state)
                    cute.copy(
                        tiled_copy_s2r,
                        tRS_sC[(None, None, None, c_pipeline_consumer_state.index)],
                        tRS_rC1,
                    )
                    cute.arch.fence_proxy("async.shared", space="cta")
                    c_pipeline.consumer_release(c_pipeline_consumer_state)
                    c_pipeline_consumer_state.advance()
                    c_pipeline.consumer_wait(c_pipeline_consumer_state)
                    cute.copy(
                        tiled_copy_s2r,
                        tRS_sC[(None, None, None, c_pipeline_consumer_state.index)],
                        tRS_rC2,
                    )
                    cute.arch.fence_proxy("async.shared", space="cta")
                    c_pipeline.consumer_release(c_pipeline_consumer_state)
                    c_pipeline_consumer_state.advance()

                    acc_vec = tiled_copy_r2s.retile(tTR_rAcc)
                    ab1_vec_load = tiled_copy_r2s.retile(tRS_rC1)
                    ab2_vec_load = tiled_copy_r2s.retile(tRS_rC2)
                    if cutlass.const_expr(self.generate_dprob):
                        dprob_swiglu = cute.make_rmem_tensor(acc_vec.shape, cutlass.Float32)
                    else:
                        dprob_swiglu = None

                    #
                    # Apply alpha, act, and prob
                    #
                    square_alpha = alpha_val * alpha_val
                    if cutlass.const_expr(self.act_func == "dswiglu"):
                        d1_vec, d2_vec, dprob_swiglu, h_vec = self.dswiglu(acc_vec, ab1_vec_load, ab2_vec_load, mProb, beta_val, square_alpha, dprob_swiglu)
                        if cutlass.const_expr(self.generate_h):
                            # h's column scales (one per lane's column), its codes, then both stores.
                            self.quant_sfd_col(0, tiled_copy_r2s, h_vec, tCrSFHCol_pvscale, norm_const, d_rcp_limits, tRS_rH, column_scratch)
                            self.store_h_subtile(
                                mH_mnl, mSFHCol, tRS_rH, tCrSFHCol_pvscale, epi_ext, mPosition, tidx, warp_idx, epi_work_tile_info, real_subtile_idx
                            )
                    elif cutlass.const_expr(self.act_func == "dgeglu"):
                        d1_vec, d2_vec, dprob_swiglu = self.dgeglu(
                            acc_vec,
                            ab1_vec_load,
                            ab2_vec_load,
                            mProb,
                            square_alpha,
                            linear_offset,
                            cutlass.Float32(geglu_alpha),
                            cutlass.Float32(glu_clamp_max),
                            cutlass.Float32(glu_clamp_min),
                            dprob_swiglu,
                        )

                    if cutlass.const_expr(self.generate_dprob):
                        # dprob sum reduction
                        if cutlass.const_expr(self.vectorized_f32):
                            dprob_pair_0 = cutlass.Float32(0.0)
                            dprob_pair_1 = cutlass.Float32(0.0)
                            for j in cutlass.range(0, cute.size(dprob_swiglu.shape), 2, unroll_full=True):
                                (
                                    dprob_pair_0,
                                    dprob_pair_1,
                                ) = cute.arch.add_packed_f32x2(
                                    (dprob_pair_0, dprob_pair_1),
                                    (dprob_swiglu[j], dprob_swiglu[j + 1]),
                                    rnd="rn",
                                    ftz=False,
                                )
                            subtile_dprob = dprob_pair_0 + dprob_pair_1
                        else:
                            subtile_dprob = dprob_swiglu.reduce(
                                cute.ReductionOp.ADD,
                                cutlass.Float32(0.0),
                                0,
                            )
                        if cutlass.const_expr(self.enable_breuse):
                            # Accumulate bk/br separately based on even/odd subtile
                            if real_subtile_idx % 2 == 0:
                                dProbVal_bk += subtile_dprob
                            else:
                                dProbVal_br += subtile_dprob
                        elif cutlass.const_expr(self.dprob_slot_parking):
                            dProbParts[real_subtile_idx] = subtile_dprob
                        else:
                            dProbVal += subtile_dprob

                    #
                    # Generate dBias
                    #
                    if cutlass.const_expr(self.generate_dbias):
                        n_base_d1 = epi_work_tile_info.tile_n_idx * (self.mma_tiler[1] * 2) + (2 * real_subtile_idx + 0) * self.epi_tile[1]
                        n_base_d2 = epi_work_tile_info.tile_n_idx * (self.mma_tiler[1] * 2) + (2 * real_subtile_idx + 1) * self.epi_tile[1]
                        dbias_n_total = cute.size(mDbias_tensor, mode=[1])
                        self.dbias_reduction(
                            d1_vec,
                            d2_vec,
                            warp_idx,
                            sDbias,
                            mDbias_tensor,
                            expert_idx,
                            n_base_d1,
                            n_base_d2,
                            dbias_n_total,
                        )

                    #
                    # Generate amax
                    #
                    if cutlass.const_expr(self.generate_amax):
                        thread_tile_amax_1 = self.amax_reduction_per_thread(d1_vec, thread_tile_amax_1)
                        thread_tile_amax_2 = self.amax_reduction_per_thread(d2_vec, thread_tile_amax_2)

                    #
                    # Generate SFD
                    #
                    if cutlass.const_expr(self.generate_sfd):
                        #
                        # Generate row major SFD
                        #
                        self.quant_sfd_row(
                            (real_subtile_idx * 2 + 0) % 4,
                            tiled_copy_r2s,
                            d1_vec,
                            tCrSFDRow_pvscale,
                            norm_const,
                            d_rcp_limits,
                            tRS_rD1,
                        )
                        if cutlass.const_expr(self.generate_sfd_col):
                            self.quant_sfd_col(
                                (real_subtile_idx * 2 + 0) % 4,
                                tiled_copy_r2s,
                                d1_vec,
                                tCrSFDCol_pvscale,
                                norm_const,
                                d_rcp_limits,
                                tRS_rD1_col,
                            )
                        self.quant_sfd_row(
                            (real_subtile_idx * 2 + 1) % 4,
                            tiled_copy_r2s,
                            d2_vec,
                            tCrSFDRow_pvscale,
                            norm_const,
                            d_rcp_limits,
                            tRS_rD2,
                        )
                        if cutlass.const_expr(self.generate_sfd_col):
                            self.quant_sfd_col(
                                (real_subtile_idx * 2 + 1) % 4,
                                tiled_copy_r2s,
                                d2_vec,
                                tCrSFDCol_pvscale,
                                norm_const,
                                d_rcp_limits,
                                tRS_rD2_col,
                            )

                        if subtile_idx % 2 == 1:
                            local_m_tile = epi_work_tile_info.tile_m_idx
                            local_n_tile = epi_work_tile_info.tile_n_idx
                            sfd_row_idx_mn = (
                                local_m_tile * self.epi_tile_cnt[0] + 0,
                                local_n_tile * self.epi_tile_cnt[1] // 2 + (real_subtile_idx // 2),
                            )
                            sfd_col_idx_mn = sfd_row_idx_mn
                            if cutlass.const_expr(self.use_discrete_col_sfd):
                                sfd_col_idx_mn = (
                                    local_m_tile * self.epi_tile_cnt[0] + 0,
                                    local_n_tile * self.epi_tile_cnt[1] // 2 + (real_subtile_idx // 2),
                                )

                            tCgSFDRow = tCgSFDRow_mn[
                                (
                                    None,
                                    None,
                                    None,
                                    *sfd_row_idx_mn,
                                )
                            ]
                            if cutlass.const_expr(self.generate_sfd_col):
                                tCgSFDCol = tCgSFDCol_mn[
                                    (
                                        None,
                                        None,
                                        None,
                                        *sfd_col_idx_mn,
                                    )
                                ]
                            if cutlass.const_expr(not self.use_fp8_ptx_cvt):
                                tCrSFDRow.store(tCrSFDRow_pvscale.load().to(self.sf_dtype))
                                if cutlass.const_expr(self.generate_sfd_col):
                                    tCrSFDCol.store(tCrSFDCol_pvscale.load().to(self.sf_dtype))
                            else:
                                self.cvt_f32x4_to_f8x4(tCrSFDRow_pvscale, tCrSFDRow)
                                if cutlass.const_expr(self.generate_sfd_col):
                                    self.cvt_f32x4_to_f8x4(tCrSFDCol_pvscale, tCrSFDCol)
                            if cutlass.const_expr(self.glu_layout == "gate_then_up"):
                                # Each thread owns one row scale and one column
                                # scale per 32-column branch tile. Scatter only
                                # these scale bytes to canonical atoms; payloads
                                # use TMA above. No global scale repack is needed.
                                two_n = cute.size(mSFDRow_mnl, mode=[1])
                                for scale_slot in cutlass.range_constexpr(4):
                                    paired_n = sfd_row_idx_mn[1] * 128 + scale_slot * 32
                                    canonical_n = self.canonical_glu_column(paired_n, two_n)
                                    if paired_n < two_n:
                                        real_sfd_row[(mPosition, canonical_n, 0)] = tCrSFDRow[scale_slot]
                                        if cutlass.const_expr(self.generate_sfd_col):
                                            real_sfd_col[(mPosition - tidx % 32, canonical_n + tidx % 32, 0)] = tCrSFDCol[scale_slot]
                            else:
                                if sfd_row_idx_mn[1] * 32 * regPerSubtile < cute.size(cute.shape(mSFDRow_mnl.layout, mode=[1])):
                                    cute.autovec_copy(tCrSFDRow, tCgSFDRow)
                                if cutlass.const_expr(self.generate_sfd_col):
                                    if sfd_col_idx_mn[1] * 32 * regPerSubtile < cute.size(cute.shape(mSFDCol_mnl.layout, mode=[1])):
                                        cute.autovec_copy(tCrSFDCol, tCgSFDCol)
                    else:
                        #
                        # Convert to D type
                        #
                        tRS_rD1.store(d1_vec.to(self.d_dtype))
                        tRS_rD2.store(d2_vec.to(self.d_dtype))

                    #
                    # Store D
                    #
                    if cutlass.const_expr(self.store_d_directly):
                        named_barrier_sync_unaligned(self.epilog_sync_barrier.barrier_id, self.epilog_sync_barrier.num_threads)
                        d_idx_mn = (mma_tile_coord_mnl[0], mma_tile_coord_mnl[1])
                        d_epilogue_subtile = (
                            cute.make_layout(128),
                            cute.make_layout(self.mma_tiler[1] * 2),
                        )
                        gD_sub_loop = cute.local_tile(real_d, d_epilogue_subtile, (None, None, None))
                        tCgD_mnl_loop = thr_copy_t2r.partition_D(gD_sub_loop)
                        tCgD_mnl_loop = cute.filter_zeros(tCgD_mnl_loop)
                        tCgD1 = tCgD_mnl_loop[
                            (
                                None,
                                0,  # T2R_M
                                2 * real_subtile_idx + 0,  # T2R_N
                                *d_idx_mn,  # RestM/N
                                0,  # RestL
                            )
                        ]
                        tCgD2 = tCgD_mnl_loop[
                            (
                                None,
                                0,  # T2R_M
                                2 * real_subtile_idx + 1,  # T2R_N
                                *d_idx_mn,  # RestM/N
                                0,  # RestL
                            )
                        ]
                        self.store_global_memory_256b(tCgD1, tRS_rD1)
                        self.store_global_memory_256b(tCgD2, tRS_rD2)
                    else:
                        if warp_idx == self.epilog_warp_id[0]:
                            d_pipeline.producer_acquire()
                        named_barrier_sync_unaligned(self.epilog_sync_barrier.barrier_id, self.epilog_sync_barrier.num_threads)
                        d1_buffer = num_prev_subtiles % self.num_d_stage
                        num_prev_subtiles = num_prev_subtiles + 1
                        cute.copy(
                            tiled_copy_r2s,
                            tRS_rD1,
                            tRS_sD[(None, None, None, d1_buffer)],
                        )
                        if cutlass.const_expr(self.generate_sfd_col):
                            cute.copy(
                                tiled_copy_r2s,
                                tRS_rD1_col,
                                tRS_sD_col[(None, None, None, d1_buffer)],
                            )
                        d2_buffer = num_prev_subtiles % self.num_d_stage
                        num_prev_subtiles = num_prev_subtiles + 1
                        cute.copy(
                            tiled_copy_r2s,
                            tRS_rD2,
                            tRS_sD[(None, None, None, d2_buffer)],
                        )
                        if cutlass.const_expr(self.generate_sfd_col):
                            cute.copy(
                                tiled_copy_r2s,
                                tRS_rD2_col,
                                tRS_sD_col[(None, None, None, d2_buffer)],
                            )
                        # Fence and barrier to make sure shared memory store is visible to TMA store
                        cute.arch.fence_proxy("async.shared", space="cta")
                        named_barrier_sync_unaligned(self.epilog_sync_barrier.barrier_id, self.epilog_sync_barrier.num_threads)
                        #
                        # TMA store D to global memory
                        #
                        if warp_idx == self.epilog_warp_id[0]:
                            cute.copy(
                                tma_atom_d,
                                bSG_sD[(None, d1_buffer)],
                                bSG_gD[(None, 2 * real_subtile_idx + 0)],
                            )
                            cute.copy(
                                tma_atom_d,
                                bSG_sD[(None, d2_buffer)],
                                bSG_gD[(None, 2 * real_subtile_idx + 1)],
                            )
                            if cutlass.const_expr(self.generate_sfd_col):
                                cute.copy(
                                    tma_atom_d_col,
                                    bSG_sD_col[(None, d1_buffer)],
                                    bSG_gD_col[(None, 2 * real_subtile_idx + 0)],
                                )
                                cute.copy(
                                    tma_atom_d_col,
                                    bSG_sD_col[(None, d2_buffer)],
                                    bSG_gD_col[(None, 2 * real_subtile_idx + 1)],
                                )
                            # Fence and barrier to make sure shared memory store is visible to TMA store
                            d_pipeline.producer_commit()
                    named_barrier_sync_unaligned(self.epilog_sync_barrier.barrier_id, self.epilog_sync_barrier.num_threads)

                #
                # Async arrive accumulator buffer empty
                #
                if cutlass.const_expr(not self.overlapping_accum):
                    with cute.arch.elect_one():
                        acc_pipeline.consumer_release(acc_consumer_state)
                    acc_consumer_state.advance()

                #
                # Advance to next tile
                #
                tile_info_pipeline.consumer_wait(tile_info_consumer_state)
                for idx in cutlass.range(4, unroll_full=True):
                    tile_info[idx] = sInfo[(idx, tile_info_consumer_state.index)]
                is_valid_tile = tile_info[0] >= cutlass.Int32(0)
                cute.arch.fence_proxy("async.shared", space="cta")
                tile_info_pipeline.consumer_release(tile_info_consumer_state)
                tile_info_consumer_state.advance()

                # Perform amax reduction after all subtiles are processed
                if cutlass.const_expr(self.generate_amax):
                    gAmax1 = mAmax_tensor[(expert_idx, 0, None)].iterator.llvm_ptr
                    gAmax2 = mAmax_tensor[(expert_idx, 1, None)].iterator.llvm_ptr
                    self.amax_reduction_per_warp_and_cta(
                        thread_tile_amax_1,
                        warp_idx,
                        sAmax,
                        gAmax1,
                    )
                    self.amax_reduction_per_warp_and_cta(
                        thread_tile_amax_2,
                        warp_idx,
                        sAmax,
                        gAmax2,
                    )

                if cutlass.const_expr(self.generate_dprob):
                    real_dprob, _ = epi_ext.get_gmem_tensor("dprob", dprob, padded_offsets, epi_work_tile_info)
                    if cutlass.const_expr(self.dprob_slot_parking):
                        dProbVal = cutlass.Float32(0.0)
                        for part_idx in cutlass.range_constexpr(subtile_cnt):
                            dProbVal = dProbVal + dProbParts[part_idx]
                    if cutlass.const_expr(self.deterministic):
                        # One writer per (token, tile_n) slot; the atomic is uncontended, kept for one store path.
                        dprob_slot_n = epi_work_tile_info.tile_n_idx
                    else:
                        dprob_slot_n = None
                    if cutlass.const_expr(self.enable_breuse):
                        _ = atomic_add_float32(
                            ptr=real_dprob[(mPosition_bk, dprob_slot_n, None)].iterator.llvm_ptr,
                            value=dProbVal_bk,
                        )
                        _ = atomic_add_float32(
                            ptr=real_dprob[(mPosition_br, dprob_slot_n, None)].iterator.llvm_ptr,
                            value=dProbVal_br,
                        )
                    else:
                        _ = atomic_add_float32(
                            ptr=real_dprob[(mPosition, dprob_slot_n, None)].iterator.llvm_ptr,
                            value=dProbVal,
                        )

            #
            # Dealloc the tensor memory buffer
            #
            tmem.relinquish_alloc_permit()
            named_barrier_sync_unaligned(self.epilog_sync_barrier.barrier_id, self.epilog_sync_barrier.num_threads)
            tmem.free(tmem_ptr)
            #
            # Wait for D store complete
            #
            if cutlass.const_expr(not self.store_d_directly):
                d_pipeline.producer_tail()
        #
        # Specialized epilog load warp (loads C from GMEM to SMEM via TMA)
        #
        if warp_idx == self.epilog_load_tma_id:
            c_load_ext = self._make_extension(workspace_ptr)

            tile_info_consumer_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.num_tile_stage)
            tile_info = cute.make_rmem_tensor((4,), cutlass.Int32)
            tile_info_pipeline.consumer_wait(tile_info_consumer_state)
            for idx in cutlass.range(4, unroll_full=True):
                tile_info[idx] = sInfo[(idx, tile_info_consumer_state.index)]
            is_valid_tile = tile_info[0] >= cutlass.Int32(0)
            cute.arch.fence_proxy("async.shared", space="cta")
            tile_info_pipeline.consumer_release(tile_info_consumer_state)
            tile_info_consumer_state.advance()

            c_pipeline_producer_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.num_c_stage)
            is_reverse = True
            while is_valid_tile:
                if cutlass.const_expr(self.overlapping_accum):
                    reverse_subtile = is_reverse
                    is_reverse = not is_reverse

                c_work_tile_info = MoEWorkTileInfo(
                    expert_idx=tile_info[0],
                    tile_m_idx=tile_info[1],
                    tile_n_idx=tile_info[2],
                    k_tile_cnt=tile_info[3],
                )
                mma_tile_coord_mnl = (
                    c_work_tile_info.tile_m_idx // cute.size(tiled_mma.thr_id.shape),
                    c_work_tile_info.tile_n_idx * 2,
                    cutlass.Int32(0),
                )

                # Per-expert C tensor via extension
                real_c, _ = c_load_ext.get_gmem_tensor("c", mC_mnl, padded_offsets, c_work_tile_info)
                gC_mnl_loop = cute.local_tile(real_c, cute.slice_(self.mma_tiler, (None, None, 0)), (None, None, None))
                thr_mma_c_load = tiled_mma.get_slice(mma_tile_coord_v)
                tCgC_loop = thr_mma_c_load.partition_C(gC_mnl_loop)

                # Build bGS_gC for bkeep half (mode1=0, same as non-breuse)
                bGS_sC, bGS_gC_partitioned_bk = self.epilog_gmem_copy_and_partition(tidx, tma_atom_c, tCgC_loop, epi_tile, sC)
                bGS_gC_bk = bGS_gC_partitioned_bk[(None, None, None, mma_tile_coord_mnl[0], mma_tile_coord_mnl[1], 0)]
                bGS_gC_bk = cute.group_modes(bGS_gC_bk, 1, cute.rank(bGS_gC_bk))
                bGS_gC_br = bGS_gC_bk  # default; overridden for breuse
                if cutlass.const_expr(self.enable_breuse):
                    # Breuse half: select mode1=1 from tCgC_loop, build separate partition
                    gC_br_half = tCgC_loop[((None, None), 1, 0, None, None, None)]
                    gC_br_epi = cute.flat_divide(gC_br_half, epi_tile)
                    sC_for_tma = cute.group_modes(sC, 0, 2)
                    bGS_sC_br, bGS_gC_partitioned_br = cpasync.tma_partition(
                        tma_atom_c,
                        0,
                        cute.make_layout(1),
                        sC_for_tma,
                        cute.group_modes(gC_br_epi, 0, 2),
                    )
                    bGS_gC_br = bGS_gC_partitioned_br[(None, None, None, mma_tile_coord_mnl[0], mma_tile_coord_mnl[1], 0)]
                    bGS_gC_br = cute.group_modes(bGS_gC_br, 1, cute.rank(bGS_gC_br))
                    # Default for JIT scoping
                    bGS_gC = bGS_gC_bk
                else:
                    bGS_gC = bGS_gC_bk
                subtile_cnt = cute.size(bGS_gC_bk.shape, mode=[1])
                # For breuse: produce C pipeline entries in INTERLEAVED order matching
                # the transform-based main epilogue (M0,N0),(M1,N0),(M0,N1),(M1,N1),...
                # Non-breuse: standard loop.
                for subtile_idx in cutlass.range(subtile_cnt, unroll=1):
                    real_subtile_idx = subtile_idx
                    if cutlass.const_expr(self.overlapping_accum):
                        if reverse_subtile:
                            real_subtile_idx = subtile_cnt - 1 - subtile_idx

                    # For each N-subtile, load C1+C2 for bkeep M group (same as non-breuse)
                    c_pipeline.producer_acquire(c_pipeline_producer_state)
                    cute.copy(
                        tma_atom_c,
                        bGS_gC_bk[(None, 2 * real_subtile_idx + 0)],
                        bGS_sC[(None, c_pipeline_producer_state.index)],
                        tma_bar_ptr=c_pipeline.producer_get_barrier(c_pipeline_producer_state),
                    )
                    c_pipeline_producer_state.advance()
                    c_pipeline.producer_acquire(c_pipeline_producer_state)
                    cute.copy(
                        tma_atom_c,
                        bGS_gC_bk[(None, 2 * real_subtile_idx + 1)],
                        bGS_sC[(None, c_pipeline_producer_state.index)],
                        tma_bar_ptr=c_pipeline.producer_get_barrier(c_pipeline_producer_state),
                    )
                    c_pipeline_producer_state.advance()

                    # For breuse: immediately follow with C1+C2 for breuse M group
                    # (interleaved: bk,N0 → br,N0 → bk,N1 → br,N1 → ...)
                    if cutlass.const_expr(self.enable_breuse):
                        c_pipeline.producer_acquire(c_pipeline_producer_state)
                        cute.copy(
                            tma_atom_c,
                            bGS_gC_br[(None, 2 * real_subtile_idx + 0)],
                            bGS_sC[(None, c_pipeline_producer_state.index)],
                            tma_bar_ptr=c_pipeline.producer_get_barrier(c_pipeline_producer_state),
                        )
                        c_pipeline_producer_state.advance()
                        c_pipeline.producer_acquire(c_pipeline_producer_state)
                        cute.copy(
                            tma_atom_c,
                            bGS_gC_br[(None, 2 * real_subtile_idx + 1)],
                            bGS_sC[(None, c_pipeline_producer_state.index)],
                            tma_bar_ptr=c_pipeline.producer_get_barrier(c_pipeline_producer_state),
                        )
                        c_pipeline_producer_state.advance()

                #
                # Advance to next tile
                #
                tile_info_pipeline.consumer_wait(tile_info_consumer_state)
                for idx in cutlass.range(4, unroll_full=True):
                    tile_info[idx] = sInfo[(idx, tile_info_consumer_state.index)]
                is_valid_tile = tile_info[0] >= cutlass.Int32(0)
                cute.arch.fence_proxy("async.shared", space="cta")
                tile_info_pipeline.consumer_release(tile_info_consumer_state)
                tile_info_consumer_state.advance()

            #
            # Wait C buffer tail complete
            #
            c_pipeline.producer_tail(c_pipeline_producer_state)

        self.streaming_input_exit(scheduler)

    kernel.set_name_prefix("cudnn", remove_cutlass_symbol=True)

    def epilog_tmem_copy_and_partition(
        self,
        tidx: cutlass.Int32,
        tAcc: cute.Tensor,
        gD_mnl: cute.Tensor,
        epi_tile: cute.Tile,
        use_2cta_instrs: Union[cutlass.Boolean, bool],
    ) -> Tuple[cute.TiledCopy, cute.Tensor, cute.Tensor]:
        """
        Make tiledCopy for tensor memory load, then use it to partition tensor memory (source)
        and derive register array shape from the TMEM partition (no gmem dependency).

        For breuse: tAcc and gD_mnl have been through transform_partitioned_tensor_layout
        so the M-split (mode1=2) is already merged into the M dimension.
        For non-breuse: tAcc has shape (MMA, 1, 1, STAGE); strip with [0,0] internally.

        :param tidx: The thread index in epilogue warp groups
        :type tidx: cutlass.Int32
        :param tAcc: The accumulator tensor to be copied and partitioned
        :type tAcc: cute.Tensor
        :param gD_mnl: The global D tensor (shape-only, for copy atom setup)
        :type gD_mnl: cute.Tensor
        :param epi_tile: The epilogue tiler
        :type epi_tile: cute.Tile
        :param use_2cta_instrs: Whether use_2cta_instrs is enabled
        :type use_2cta_instrs: bool

        :return: A tuple containing (tiled_copy_t2r, tTR_tAcc, tTR_rAcc) where:
            - tiled_copy_t2r: The tiled copy operation for tmem to register copy(t2r)
            - tTR_tAcc: The partitioned accumulator tensor in TMEM
            - tTR_rAcc: The register tensor for accumulator (shape derived from TMEM partition)
        :rtype: Tuple[cute.TiledCopy, cute.Tensor, cute.Tensor]
        """
        copy_atom_t2r = sm100_utils.get_tmem_load_op(
            self.cta_tile_shape_mnk,
            self.d_layout,
            self.d_dtype,
            self.acc_dtype,
            epi_tile,
            use_2cta_instrs,
        )

        if cutlass.const_expr(self.enable_breuse):
            # After transform_partitioned_tensor_layout, tAcc has merged M-split;
            # gD_mnl is also already transformed — divide directly.
            tAcc_epi = cute.flat_divide(tAcc, epi_tile)
            gD_mnl_epi = cute.flat_divide(gD_mnl, epi_tile)
        else:
            # (EPI_TILE_M, EPI_TILE_N, EPI_M, EPI_N, STAGE)
            tAcc_epi = cute.flat_divide(
                tAcc[((None, None), 0, 0, None)],
                epi_tile,
            )
            gD_mnl_epi = cute.flat_divide(
                gD_mnl[((None, None), 0, 0, None, None, None)],
                epi_tile,
            )
        # (EPI_TILE_M, EPI_TILE_N)
        tiled_copy_t2r = tcgen05.make_tmem_copy(copy_atom_t2r, tAcc_epi[(None, None, 0, 0, 0)])

        thr_copy_t2r = tiled_copy_t2r.get_slice(tidx)
        # (T2R, T2R_M, T2R_N, EPI_M, EPI_N, STAGE)
        tTR_tAcc = thr_copy_t2r.partition_S(tAcc_epi)
        tTR_gD = thr_copy_t2r.partition_D(gD_mnl_epi)

        # Derive register shape from gmem D partition
        tTR_rAcc = cute.make_rmem_tensor(tTR_gD[(None, None, None, 0, 0, 0, 0, 0)].shape, self.acc_dtype)
        return tiled_copy_t2r, tTR_tAcc, tTR_rAcc

    def epilog_smem_copy_and_partition_load(
        self,
        tiled_copy_t2r: cute.TiledCopy,
        tTR_rC: cute.Tensor,
        tTR_rC1: cute.Tensor,
        tidx: cutlass.Int32,
        sC: cute.Tensor,
    ) -> Tuple[cute.TiledCopy, cute.Tensor, cute.Tensor]:
        """
        Make tiledCopy for shared memory load, then use it to partition register array (destination) and shared memory (source).

        :param tiled_copy_t2r: The tiled copy operation for tmem to register copy(t2r)
        :type tiled_copy_t2r: cute.TiledCopy
        :param tTR_rC: The partitioned accumulator tensor
        :type tTR_rC: cute.Tensor
        :param tidx: The thread index in epilogue warp groups
        :type tidx: cutlass.Int32
        :param sC: The shared memory tensor to be copied and partitioned
        :type sC: cute.Tensor

        :return: A tuple containing (tiled_copy_s2r, tSR_rC, tSR_sC) where:
            - tiled_copy_s2r: The tiled copy operation for smem to register copy(s2r)
            - tSR_rC: The partitioned tensor C (register destination)
            - tSR_sC: The partitioned tensor C (smem source)
        :rtype: Tuple[cute.TiledCopy, cute.Tensor, cute.Tensor]
        """
        copy_atom_s2r = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), self.c_dtype)
        tiled_copy_s2r = cute.make_tiled_copy_D(copy_atom_s2r, tiled_copy_t2r)
        # (S2R, S2R_M, S2R_N, PIPE_C)
        thr_copy_s2r = tiled_copy_s2r.get_slice(tidx)
        tSR_sC = thr_copy_s2r.partition_D(sC)
        # (S2R, S2R_M, S2R_N)
        tSR_rC = tiled_copy_s2r.retile(tTR_rC)
        tSR_rC1 = tiled_copy_s2r.retile(tTR_rC1)
        return tiled_copy_s2r, tSR_rC, tSR_rC1, tSR_sC

    def epilog_smem_copy_and_partition_store(
        self,
        tiled_copy_t2r: cute.TiledCopy,
        tTR_rD1: cute.Tensor,
        tTR_rD2: cute.Tensor,
        tidx: cutlass.Int32,
        sD: cute.Tensor,
    ) -> Tuple[cute.TiledCopy, cute.Tensor, cute.Tensor]:
        """
        Make tiledCopy for shared memory store, then use it to partition register array (source) and shared memory (destination).

        :param tiled_copy_t2r: The tiled copy operation for tmem to register copy(t2r)
        :type tiled_copy_t2r: cute.TiledCopy
        :param tTR_rD1: The partitioned accumulator tensor
        :type tTR_rD1: cute.Tensor
        :param tTR_rD2: The partitioned accumulator tensor
        :type tTR_rD2: cute.Tensor
        :param tidx: The thread index in epilogue warp groups
        :type tidx: cutlass.Int32
        :param sD: The shared memory tensor to be copied and partitioned
        :type sD: cute.Tensor

        :return: A tuple containing (tiled_copy_r2s, tRS_rD, tRS_sD) where:
            - tiled_copy_r2s: The tiled copy operation for register to smem copy(r2s)
            - tRS_rD: The partitioned tensor D (register source)
            - tRS_sD: The partitioned tensor D (smem destination)
        :rtype: Tuple[cute.TiledCopy, cute.Tensor, cute.Tensor]
        """
        copy_atom_r2s = sm100_utils.get_smem_store_op(self.d_layout, self.d_dtype, self.acc_dtype, tiled_copy_t2r)
        tiled_copy_r2s = cute.make_tiled_copy_D(copy_atom_r2s, tiled_copy_t2r)
        # (R2S, R2S_M, R2S_N, PIPE_D)
        thr_copy_r2s = tiled_copy_r2s.get_slice(tidx)
        tRS_sD = None
        if cutlass.const_expr(sD is not None):
            tRS_sD = thr_copy_r2s.partition_D(sD)
        # (R2S, R2S_M, R2S_N)
        tRS_rD1 = tiled_copy_r2s.retile(tTR_rD1)
        tRS_rD2 = tiled_copy_r2s.retile(tTR_rD2)
        return tiled_copy_r2s, tRS_rD1, tRS_rD2, tRS_sD

    def epilog_gmem_copy_and_partition(
        self,
        tidx: cutlass.Int32,
        atom: Union[cute.CopyAtom, cute.TiledCopy],
        gD_mnl: cute.Tensor,
        epi_tile: cute.Tile,
        sD: cute.Tensor,
    ) -> Tuple[cute.CopyAtom, cute.Tensor, cute.Tensor]:
        """Make tiledCopy for global memory store, then use it to:
        - partition register array (source) and global memory (destination) for none TMA store version;
        - partition shared memory (source) and global memory (destination) for TMA store version.

        :param tidx: The thread index in epilogue warp groups
        :type tidx: cutlass.Int32
        :param atom: The copy_atom_c to be used for TMA store version, or tiled_copy_t2r for none TMA store version
        :type atom: cute.CopyAtom or cute.TiledCopy
        :param gD_mnl: The global tensor D
        :type gD_mnl: cute.Tensor
        :param epi_tile: The epilogue tiler
        :type epi_tile: cute.Tile
        :param sD: The shared memory tensor to be copied and partitioned
        :type sD: cute.Tensor

        :return: A tuple containing :
            - For TMA store: (tma_atom_d, bSG_sD, bSG_gD) where:
                - tma_atom_d: The TMA copy atom
                - bSG_sD: The partitioned shared memory tensor D
                - bSG_gD: The partitioned global tensor D
        :rtype: Tuple[cute.CopyAtom, cute.Tensor, cute.Tensor]
        """
        # (EPI_TILE_M, EPI_TILE_N, EPI_M, EPI_N, loopM, loopN, loopL)
        gD_epi = cute.flat_divide(gD_mnl[((None, None), 0, 0, None, None, None)], epi_tile)
        tma_atom_d = atom
        sD_for_tma_partition = cute.group_modes(sD, 0, 2)
        gD_for_tma_partition = cute.group_modes(gD_epi, 0, 2)
        # ((ATOM_V, REST_V), EPI_M, EPI_N)
        # ((ATOM_V, REST_V), EPI_M, EPI_N, loopM, loopN, loopL)
        bSG_sD, bSG_gD = cpasync.tma_partition(
            tma_atom_d,
            0,
            cute.make_layout(1),
            sD_for_tma_partition,
            gD_for_tma_partition,
        )
        return bSG_sD, bSG_gD

    @staticmethod
    def _compute_stages(
        tiled_mma: cute.TiledMma,
        mma_tiler_mnk: Tuple[int, int, int],
        a_dtype: Type[cutlass.Numeric],
        b_dtype: Type[cutlass.Numeric],
        epi_tile: cute.Tile,
        c_dtype: Type[cutlass.Numeric],
        c_layout: LayoutEnum,
        d_dtype: Type[cutlass.Numeric],
        d_layout: LayoutEnum,
        sf_dtype: Type[cutlass.Numeric],
        sf_vec_size: int,
        num_smem_capacity: int,
        occupancy: int,
        store_d_directly: bool,
        generate_dbias: bool = False,
        enable_breuse: bool = False,
        epi_scratch_bytes: int = 0,
    ) -> Tuple[int, int, int]:
        """Computes the number of stages for A/B/D operands based on heuristics.

        :param tiled_mma: The tiled MMA object defining the core computation.
        :type tiled_mma: cute.TiledMma
        :param mma_tiler_mnk: The shape (M, N, K) of the MMA tiler.
        :type mma_tiler_mnk: tuple[int, int, int]
        :param a_dtype: Data type of operand A.
        :type a_dtype: type[cutlass.Numeric]
        :param b_dtype: Data type of operand B.
        :type b_dtype: type[cutlass.Numeric]
        :param epi_tile: The epilogue tile shape.
        :type epi_tile: cute.Tile
        :param c_dtype: Data type of operand C (output).
        :type c_dtype: type[cutlass.Numeric]
        :param d_layout: Layout of operand D.
        :type d_layout: LayoutEnum
        :param sf_dtype: Data type of scale factor.
        :type sf_dtype: type[cutlass.Numeric]
        :param sf_vec_size: Vector size of scale factor.
        :type sf_vec_size: int
        :param num_smem_capacity: Total available shared memory capacity in bytes.
        :type num_smem_capacity: int
        :param occupancy: Target number of CTAs per SM (occupancy).
        :type occupancy: int

        :return: A tuple containing the computed number of stages for:
                 (ACC stages, A/B operand stages, D stages)
        :rtype: tuple[int, int, int]
        """
        # Default ACC stages
        num_acc_stage = 1 if (mma_tiler_mnk[1] == 256 or (enable_breuse and mma_tiler_mnk[1] == 192)) else 2

        # Default C/D stages
        # 4 C stages for FP4 too: the epilogue stores overlap the next subtile instead of waiting for a free stage
        num_c_stage = 4
        num_d_stage = 2 if a_dtype.width == 8 else (0 if store_d_directly else 2)

        # Default Tile info stages
        num_tile_stage = 2

        # Calculate smem layout and size for one stage of A, B, and D
        a_smem_layout_stage_one = sm100_utils.make_smem_layout_a(
            tiled_mma,
            mma_tiler_mnk,
            a_dtype,
            1,  # a tmp 1 stage is provided
        )
        b_smem_layout_staged_one = sm100_utils.make_smem_layout_b(
            tiled_mma,
            mma_tiler_mnk,
            b_dtype,
            1,  # a tmp 1 stage is provided
        )

        sfa_smem_layout_staged_one = blockscaled_utils.make_smem_layout_sfa(
            tiled_mma,
            mma_tiler_mnk,
            sf_vec_size,
            1,  # a tmp 1 stage is provided
        )

        sfb_smem_layout_staged_one = blockscaled_utils.make_smem_layout_sfb(
            tiled_mma,
            mma_tiler_mnk,
            sf_vec_size,
            1,  # a tmp 1 stage is provided
        )

        c_smem_layout_staged_one = sm100_utils.make_smem_layout_epi(
            c_dtype,
            c_layout,
            epi_tile,
            1,
        )

        d_smem_layout_staged_one = sm100_utils.make_smem_layout_epi(
            d_dtype,
            d_layout,
            epi_tile,
            1,
        )

        a_bytes_per_stage = cute.size_in_bytes(a_dtype, a_smem_layout_stage_one)
        b_bytes_per_stage = cute.size_in_bytes(b_dtype, b_smem_layout_staged_one)
        sfa_bytes_per_stage = cute.size_in_bytes(sf_dtype, sfa_smem_layout_staged_one)
        sfb_bytes_per_stage = cute.size_in_bytes(sf_dtype, sfb_smem_layout_staged_one)
        ab_bytes_per_stage = a_bytes_per_stage + b_bytes_per_stage + sfa_bytes_per_stage + sfb_bytes_per_stage
        # Mbar bytes
        mbar_helpers_bytes = 1024
        # Sinfo bytes
        sinfo_bytes = 4 * 4 * num_tile_stage
        # C/D bytes
        c_bytes_per_stage = cute.size_in_bytes(c_dtype, c_smem_layout_staged_one)
        c_bytes = c_bytes_per_stage * num_c_stage
        d_bytes_per_stage = cute.size_in_bytes(d_dtype, d_smem_layout_staged_one)
        d_bytes = d_bytes_per_stage * num_d_stage
        if d_dtype == cutlass.Float8E5M2 or d_dtype == cutlass.Float8E4M3FN:
            d_bytes = d_bytes * 2
        # AMAX bytes
        amax_bytes = get_amax_smem_size() if d_dtype == cutlass.BFloat16 else 0
        # dBias transpose buffer: (128, 64) column-major FP32 = 32 KB
        dbias_bytes = 128 * 64 * cute.size_in_bytes(cutlass.Float32, cute.make_layout((1,))) if generate_dbias else 0
        # Epilogue bytes
        epi_bytes = c_bytes + d_bytes + amax_bytes + dbias_bytes + epi_scratch_bytes

        # Calculate A/B stages:
        # Start with total smem per CTA (capacity / occupancy)
        # Subtract reserved bytes and initial D stages bytes
        # Divide remaining by bytes needed per A/B stage
        num_ab_stage = (num_smem_capacity // occupancy - (mbar_helpers_bytes + epi_bytes + sinfo_bytes)) // ab_bytes_per_stage

        # The byte-sum model above ignores the 1024-B alignment padding of the
        # SharedStorage buffers, so a tight config can produce a struct that
        # exceeds the sm_107 SMEM cap and CUDA rejects the launch
        # (CUDA_LAUNCH_INVALID_CONFIG). Mirror the struct layout exactly and shed
        # A/B stages until it genuinely fits.
        buffer_align_bytes = 1024

        def round_align(nbytes):
            return (nbytes + buffer_align_bytes - 1) // buffer_align_bytes * buffer_align_bytes

        d_is_quantized = d_dtype == cutlass.Float8E5M2 or d_dtype == cutlass.Float8E4M3FN

        def shared_storage_bytes(n_ab):
            # Exact size of the SharedStorage struct in __call__ for these stage
            # counts: mbars/scheduler head padded to the first 1024-B-aligned
            # buffer, one aligned extent per MemRange, and the sAmax + 128-B-aligned
            # sDbias tail plus the trailing padding that rounds the struct itself
            # up to 1024 B.
            total = mbar_helpers_bytes
            total += round_align(c_bytes_per_stage * num_c_stage)
            total += round_align(d_bytes_per_stage * num_d_stage) * (2 if d_is_quantized else 1)  # sD (+ sD_col)
            total += round_align(a_bytes_per_stage * n_ab)
            total += round_align(b_bytes_per_stage * n_ab)
            total += round_align(sfa_bytes_per_stage * n_ab)
            total += round_align(sfb_bytes_per_stage * n_ab)
            total += round_align(dbias_bytes + epi_scratch_bytes + 128)  # sAmax + sDbias + sColScratch, alignment + trailing padding
            return total

        while num_ab_stage > 1 and shared_storage_bytes(num_ab_stage) > num_smem_capacity // occupancy:
            num_ab_stage -= 1

        return num_acc_stage, num_ab_stage, num_c_stage, num_d_stage, num_tile_stage
