# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""
Unified API for Grouped GEMM dGLU Backward Kernel (SM100+)

This module provides a single API class that supports both contiguous (dense)
and discrete weight modes for block-scaled grouped GEMM with dGLU activation
gradient (dSwiGLU / dGeGLU / dSiTU-GLU) in MoE (Mixture of Experts) workloads.

Dense mode
    All expert weights are packed contiguously in a 3-D tensor (N, K, L).
    Callers supply ``sample_b`` and ``sample_sfb``.

Discrete mode
    Each expert has its own memory allocation.  Callers supply
    ``num_experts``, ``b_shape``, ``b_dtype``, and per-expert pointer arrays
    at execution time.
"""

from __future__ import annotations

from .moe_blockscaled_grouped_gemm_dglu_dbias import BlockScaledMoEGroupedGemmDgluDbiasKernel
from ..moe_utils import MoEWeightMode
from ..glu_layout import GLU_LAYOUTS, validate_glu_layout
from ..backend_utils import (
    kernel_stream,
    on_operand_device,
    operand_device_index,
    operand_device_scope,
    reject_rubin_streaming_options,
    rubin_single_group_offsets_kwarg,
    streaming_kernel_options,
    streaming_needs_static_shapes,
    validate_workspace_aliases,
)
from ..moe_kernel_helpers import check_streaming_signal_capacity, check_streaming_signal_workspace, streaming_signal_workspace_offsets
from ..canonical import (
    b_nkl,
    canonical_b_fake,
    canonical_mx_fake,
    canonical_prob_fake,
    check_sf_shape,
    is_flat_sf,
    layout_desc,
    make_flat_sf_fake,
    normalize_b,
    normalize_mx,
    normalize_prob,
)
from cuda.bindings import driver as cuda
import math
import os
from typing import Literal, Tuple, Optional

import cutlass
import cutlass.cute as cute
from cutlass.cute.nvgpu import OperandMajorMode
from cutlass.cute.runtime import make_fake_stream

from cudnn.datatypes import _convert_to_cutlass_data_type
from cudnn.cpp_launcher import launch
from cudnn._torch_stream import as_torch_stream
from cudnn.api_base import APIBase, ceil_div, is_power_of_2
from cudnn.frost.workspace import Workspace, align_up


def _get_rubin_kernel():
    from .moe_blockscaled_grouped_gemm_dglu_rubin import (
        BlockScaledMoEGroupedGemmDgluKernel as RubinBlockScaledMoEGroupedGemmDgluKernel,
    )

    return RubinBlockScaledMoEGroupedGemmDgluKernel


class GroupedGemmDgluBlockScaledAPI(APIBase):
    """Unified API for grouped GEMM dGLU backward operation on SM100+ GPUs.

    This kernel performs block-scaled grouped GEMM with dGLU activation
    gradient (dSwiGLU or dGeGLU), designed for MoE workloads.  It supports
    both dense (contiguous) and discrete (per-expert pointer) weight layouts
    through the ``BlockScaledMoEGroupedGemmDgluDbiasKernel``.

    Weight mode is auto-detected from the constructor arguments:

    - **Dense**: provide ``sample_b`` and ``sample_sfb``.
    - **Discrete**: provide ``num_experts``, ``b_shape``, and ``b_dtype``.

    Example::

        # Dense mode
        api = GroupedGemmDgluSm100(
            sample_a=a, sample_c=c,
            sample_d_row=d_row, sample_d_col=d_col,
            sample_sfa=sfa, sample_padded_offsets=offsets,
            sample_alpha=alpha, sample_beta=beta,
            sample_prob=prob, sample_dprob=dprob,
            sample_b=b, sample_sfb=sfb,
        )

        # Discrete mode
        api = GroupedGemmDgluSm100(
            sample_a=a, sample_c=c,
            sample_d_row=d_row, sample_d_col=d_col,
            sample_sfa=sfa, sample_padded_offsets=offsets,
            sample_alpha=alpha, sample_beta=beta,
            sample_prob=prob, sample_dprob=dprob,
            num_experts=8, b_shape=(n, k), b_dtype=torch.uint8,
        )

        api.check_support()
        api.compile()
        api.execute(...)
    """

    #: Bytes of the caller's streaming signal workspace with ``streaming_signal_capacity``; None without it (also for
    #: instances that skip ``__init__``).
    streaming_workspace_bytes: Optional[int] = None
    #: The declared ``streaming_signal_capacity`` (None without it, also for instances that skip ``__init__``).
    streaming_signal_capacity: Optional[int] = None

    supports_glu_layouts = GLU_LAYOUTS
    # The optional h output's descriptors (set by __init__ when requested).
    h_desc = None
    sfh_col_desc = None

    def __init__(
        self,
        sample_a: torch.Tensor,
        sample_c: torch.Tensor,
        sample_d_row: torch.Tensor,
        sample_d_col: Optional[torch.Tensor],
        sample_sfa: torch.Tensor,
        sample_padded_offsets: torch.Tensor,
        sample_alpha: torch.Tensor,
        sample_beta: torch.Tensor,
        sample_prob: Optional[torch.Tensor],
        sample_dprob: Optional[torch.Tensor],
        # Dense mode (contiguous) -- provide these. sample_dbias is optional:
        sample_b: Optional[torch.Tensor] = None,
        sample_sfb: Optional[torch.Tensor] = None,
        sample_dbias: Optional[torch.Tensor] = None,
        # Discrete mode -- provide these instead:
        num_experts: Optional[int] = None,
        b_shape: Optional[Tuple[int, ...]] = None,
        b_dtype: Optional[torch.dtype] = None,
        # Optional quantization output arguments
        sample_sfd_row: Optional[torch.Tensor] = None,
        sample_sfd_col: Optional[torch.Tensor] = None,
        sample_amax: Optional[torch.Tensor] = None,
        sample_norm_const: Optional[torch.Tensor] = None,
        # Configuration
        acc_dtype: Optional[torch.dtype] = None,
        mma_tiler_mn: Tuple[int, int] = (256, 256),
        cluster_shape_mn: Optional[Tuple[int, int]] = None,
        sf_vec_size: int = 16,
        sf_fp8_dtype_override: Optional[Literal["e5m3"]] = None,
        vector_f32: bool = False,
        m_aligned: int = 256,
        discrete_col_sfd: bool = False,
        act_func: str = "dswiglu",
        b_major: str = "k",
        epilogue_op: Optional[str] = None,
        use_dynamic_sched: bool = False,
        use_single_group_runtime_offsets: bool = False,
        linear_offset: Optional[float] = None,
        geglu_alpha: float = 1.702,
        glu_clamp_max: float = 7.0,
        glu_clamp_min: float = -7.0,
        situ_beta1: float = 4.0,
        situ_beta2: float = 25.0,
        _deterministic: bool = False,
        glu_layout: str = "interleaved_32",
        sample_h: Optional[torch.Tensor] = None,
        sample_sfh_col: Optional[torch.Tensor] = None,
        streaming_signal_capacity: Optional[int] = None,
        use_pdl: bool = False,
        launch_pdl_dependents_at_entry: bool = False,
        compact_sfa_sf_warp: bool = False,
        producer_is_pdl_primary: bool = False,
    ):
        """Initialize the GroupedGemmDgluSm100 API.

        ``streaming_signal_capacity``, ``use_pdl``, ``launch_pdl_dependents_at_entry``, ``compact_sfa_sf_warp`` and ``producer_is_pdl_primary`` are the
        streaming input options of the SM100 kernel and its SM107 (Rubin) twin (dense weights, ``use_dynamic_sched``;
        compact SFA rows: MXFP8); see docs/operations/moe/streaming_signal_contract.md (sections 4a and 4c). With
        ``streaming_signal_capacity`` the ``execute`` workspace is the caller's signal workspace, which the caller resets
        before every call.

        :param sample_a: Sample A tensor (valid_m, k, 1)
        :param sample_c: Sample C tensor -- forward activations (valid_m, n, 1)
        :param sample_d_row: Sample D row output tensor (valid_m, n*2, 1)
        :param sample_d_col: Sample D col output tensor (valid_m, n*2, 1); None with ``sample_sfd_col`` None (MXFP8 D) skips D col and SFD col
        :param sample_sfa: Sample scale factor A tensor
        :param sample_padded_offsets: End offset for each expert after padding
        :param sample_alpha: Per-group alpha scaling factors
        :param sample_beta: Per-group beta scaling factors
        :param sample_prob: Per-row probability tensor (valid_m, 1, 1)
        :param sample_dprob: Gradient of probability tensor (valid_m, 1, 1), must be zero-initialized
        :param sample_b: (Dense) Sample B tensor (n, k, l)
        :param sample_sfb: (Dense) Sample scale factor B tensor
        :param sample_dbias: Optional dbias output tensor (expert_cnt, 2*n, 1)
        :param num_experts: (Discrete) Number of experts
        :param b_shape: (Discrete) Shape of a single expert B tensor, e.g. (n, k)
        :param b_dtype: (Discrete) Data type of B tensors
        :param sample_sfd_row: Optional row scale factor for D
        :param sample_sfd_col: Optional column scale factor for D
        :param sample_amax: Optional amax tensor for quantization, shape (expert_cnt, 2, 1)
        :param sample_norm_const: Optional normalization constant
        :param acc_dtype: Accumulator data type
        :param mma_tiler_mn: MMA tiler shape (M, N)
        :param cluster_shape_mn: Cluster shape (M, N)
        :param sf_vec_size: Scale factor vector size
        :param sf_fp8_dtype_override: Reinterpret the FP8-format block scale factors
            as E5M3 instead of the E4M3 implied by their storage dtype. ``None``
            (default) leaves the format inferred, as every caller did before this
            knob existed. ``"e5m3"`` requires Rubin and the NVFP4 recipe, and the
            scale tensors are still supplied as ``torch.float8_e4m3fn`` because
            torch has no e5m3 dtype -- only the CuTe element type is overridden.
        :param vector_f32: Use vectorized f32 operations for dSwiGLU and dGeGLU.
            K3-default dSiTU-GLU (``situ_beta1=4.0``) always uses its packed
            FP32x2 specialization; non-default dSiTU-GLU uses scalar FP32.
        :param m_aligned: Alignment for group M dimension
        :param discrete_col_sfd: Generate discrete col-major scale factor tensor
        :param act_func: Activation function, one of "dswiglu", "dgeglu", or "dsituglu"
        :param b_major: Major dimension for B tensor, one of "k" or "n"
        :param epilogue_op: Optional epilogue operation. Valid: None, "none", "identity", "relu", "srelu"
        :param use_dynamic_sched: Enable dynamic tile scheduling for load balancing
        :param linear_offset: Compile-time linear offset for dGeGLU. When None,
            defaults to 1.0 for dGeGLU and 0.0 for dSwiGLU.
            Ignored when ``act_func == "dswiglu"``.
        :param geglu_alpha: Compile-time dGeGLU GeGLU alpha. Ignored when
            ``act_func == "dswiglu"``.
        :param glu_clamp_max: Compile-time dGeGLU upper clamp. Ignored when
            ``act_func == "dswiglu"``.
        :param glu_clamp_min: Compile-time dGeGLU lower clamp. Ignored when
            ``act_func == "dswiglu"``.
        :param situ_beta1: Compile-time gate tanh scale for dSiTU-GLU.
        :param situ_beta2: Compile-time up-branch tanh scale for dSiTU-GLU.
        :param glu_layout: Branch order for C, D and dbias. ``gate_then_up``
            keeps gate/up halves contiguous, including both output scale directions.
        :param sample_h: Optional h output (valid_m, n, 1) in D's FP8 dtype: the forward activation
            weighted by prob if supplied, column-quantized for the FC2 weight gradient.
            Requires FP8 D with E8M0 scales on SM100/103, or dswiglu on SM107. Give both or neither.
        :param sample_sfh_col: Column scales of h, 1-D E8M0 (valid_m * n / 32,): one scale per 32-row block
            of a column, per expert in the MMA scale-factor layout of an n x rows operand
        """
        from cudnn.tensor_adapter import detect_framework

        if sample_a is not None and detect_framework(sample_a) != "torch":
            raise ValueError(
                "GroupedGemmDgluBlockScaledAPI supports torch tensors only: the block-scaled "
                "scale-factor tensors use an MMA-interleaved layout that is not expressible as JAX arrays"
            )
        import torch

        if acc_dtype is None:
            acc_dtype = torch.float32
        # The architecture (Rubin twin or SM100 kernel) and every later device read follow sample_a's GPU.
        self._device_index = operand_device_index(sample_a)
        with operand_device_scope(self._device_index):
            super().__init__()

        self._warn_experimental_api()
        self._logger.debug("Entering __init__")

        # ---- Weight mode auto-detection ----
        if sample_b is not None and num_experts is None:
            self.weight_mode = MoEWeightMode.DENSE
            if sample_sfb is None:
                raise ValueError("sample_sfb is required when sample_b is provided (dense mode)")
        elif num_experts is not None and sample_b is None:
            self.weight_mode = MoEWeightMode.DISCRETE
            if b_shape is None or b_dtype is None:
                raise ValueError("b_shape and b_dtype are required in discrete mode")
        else:
            raise ValueError("Provide either (sample_b, sample_sfb) for dense mode " "or (num_experts, b_shape, b_dtype) for discrete mode, but not both.")

        # ---- Common tensor descriptors ----
        self.canonical_a, sample_a = normalize_mx(sample_a)
        self.canonical_c, sample_c = normalize_mx(sample_c)
        self.canonical_d_row, sample_d_row = normalize_mx(sample_d_row)
        self.canonical_d_col, sample_d_col = normalize_mx(sample_d_col)
        self.canonical_h, sample_h = normalize_mx(sample_h)
        self.canonical_prob, sample_prob = normalize_prob(sample_prob)
        self.canonical_dprob, sample_dprob = normalize_prob(sample_dprob)
        self.canonical_b, sample_b = normalize_b(sample_b, n_major=b_major == "n")
        self.canonical_b_n_major = self.canonical_b and b_major == "n"
        self.sfa_is_flat = is_flat_sf(sample_sfa)
        self.sfb_is_flat = is_flat_sf(sample_sfb)
        self.sfd_row_is_flat = is_flat_sf(sample_sfd_row)
        self.sfd_col_is_flat = is_flat_sf(sample_sfd_col)

        def operand_desc(tensor, name, canonical):
            return layout_desc(self, tensor, name) if canonical else self._make_tensor_desc(tensor, name=name)

        self.a_desc = operand_desc(sample_a, "sample_a", self.canonical_a)
        self.c_desc = operand_desc(sample_c, "sample_c", self.canonical_c)
        self.d_row_desc = operand_desc(sample_d_row, "sample_d_row", self.canonical_d_row)
        self.d_col_desc = operand_desc(sample_d_col, "sample_d_col", self.canonical_d_col)
        self.h_desc = operand_desc(sample_h, "sample_h", self.canonical_h)
        self.sfh_col_desc = self._make_tensor_desc(sample_sfh_col, name="sample_sfh_col")
        self.sfa_desc = self._make_tensor_desc(sample_sfa, name="sample_sfa")
        self.padded_offsets_desc = self._make_tensor_desc(sample_padded_offsets, name="sample_padded_offsets")
        self.alpha_desc = self._make_tensor_desc(sample_alpha, name="sample_alpha")
        self.beta_desc = self._make_tensor_desc(sample_beta, name="sample_beta")
        self.prob_desc = operand_desc(sample_prob, "sample_prob", self.canonical_prob)
        self.dprob_desc = operand_desc(sample_dprob, "sample_dprob", self.canonical_dprob)
        self.dbias_desc = self._make_tensor_desc(sample_dbias, name="sample_dbias")

        self.sfd_row_desc = self._make_tensor_desc(sample_sfd_row, name="sample_sfd_row")
        self.sfd_col_desc = self._make_tensor_desc(sample_sfd_col, name="sample_sfd_col")
        self.amax_desc = self._make_tensor_desc(sample_amax, name="sample_amax")
        self.norm_const_desc = self._unpad_tensor_to_ndim(
            self._make_tensor_desc(sample_norm_const, name="sample_norm_const"),
            1,
            "norm_const",
        )

        # ---- Mode-specific state ----
        if self.weight_mode == MoEWeightMode.DENSE:
            self.b_desc = operand_desc(sample_b, "sample_b", self.canonical_b)
            self.sfb_desc = self._make_tensor_desc(sample_sfb, name="sample_sfb")
            self.expert_cnt = self.padded_offsets_desc.shape[0]
        else:
            self._value_error_if(num_experts == 0, "num_experts must be > 0")
            self.expert_cnt = num_experts
            self.b_shape = b_shape
            self.b_dtype = b_dtype
            self.b_major = b_major
            self._value_error_if(
                self.padded_offsets_desc.shape[0] != self.expert_cnt,
                f"padded_offsets length ({self.padded_offsets_desc.shape[0]}) " f"must equal num_experts ({self.expert_cnt})",
            )

        # ---- Configuration ----
        self.glu_layout = validate_glu_layout(glu_layout)
        self.acc_dtype = acc_dtype
        self.mma_tiler_mn = mma_tiler_mn
        self.use_2cta_instrs = mma_tiler_mn[0] == 256
        if cluster_shape_mn is None:
            self.cluster_shape_mn = (2, 1) if self.use_2cta_instrs else (1, 1)
        else:
            self.cluster_shape_mn = cluster_shape_mn
        self.sf_vec_size = sf_vec_size
        self.sf_fp8_dtype_override = sf_fp8_dtype_override
        self.vector_f32 = vector_f32
        self.m_aligned = m_aligned
        self.discrete_col_sfd = discrete_col_sfd
        self.act_func = act_func
        if self.weight_mode == MoEWeightMode.DENSE:
            self.b_major = b_major  # stored for both modes

        # Epilogue operation
        if epilogue_op in [None, "none", "identity"]:
            self.epilogue_op = lambda x: x
        elif epilogue_op == "relu":
            self.epilogue_op = lambda x: cute.where(x > 0, x, cute.full_like(x, 0))
        elif epilogue_op == "srelu":
            self.epilogue_op = lambda x: cute.where(x > 0, x, cute.full_like(x, 0)) ** 2
        else:
            raise ValueError(f"Invalid epilogue operation: {epilogue_op}. " f"Valid values: None, 'none', 'identity', 'relu', 'srelu'")

        self.use_dynamic_sched = use_dynamic_sched
        self._value_error_if(
            use_single_group_runtime_offsets and self.expert_cnt != 1,
            "use_single_group_runtime_offsets requires exactly one expert",
        )
        self.use_single_group_runtime_offsets = use_single_group_runtime_offsets
        if linear_offset is None:
            self.linear_offset = 1.0 if self.act_func == "dgeglu" else 0.0
        else:
            self.linear_offset = float(linear_offset)
        self.geglu_alpha = geglu_alpha
        self.glu_clamp_max = glu_clamp_max
        self.glu_clamp_min = glu_clamp_min
        self.situ_beta1 = float(situ_beta1)
        self.situ_beta2 = float(situ_beta2)
        # Internal (set by grouped_gemm_dglu_wrapper_sm100): dprob is one slot per N-tile,
        # (valid_m, n_slots, 1), which the wrapper reduces in a fixed order.
        self._deterministic = _deterministic
        if self.act_func == "dsituglu":
            self._value_error_if(
                not math.isfinite(self.situ_beta1) or self.situ_beta1 <= 0.0,
                f"situ_beta1 must be finite and positive, got {self.situ_beta1}",
            )
            self._value_error_if(
                not math.isfinite(self.situ_beta2) or self.situ_beta2 <= 0.0,
                f"situ_beta2 must be finite and positive, got {self.situ_beta2}",
            )

        self._interpret_uint8_as_fp4x2 = True
        self._has_dbias = self.dbias_desc is not None
        self._kernel = _get_rubin_kernel() if self._is_rubin_kernel else BlockScaledMoEGroupedGemmDgluDbiasKernel
        self.streaming_options = streaming_kernel_options(
            streaming_signal_capacity=streaming_signal_capacity,
            use_pdl=use_pdl,
            launch_pdl_dependents_at_entry=launch_pdl_dependents_at_entry,
            compact_sfa_sf_warp=compact_sfa_sf_warp,
            producer_is_pdl_primary=producer_is_pdl_primary,
        )
        if self._is_rubin_kernel:
            reject_rubin_streaming_options(self.streaming_options, "dglu")
        self.streaming_workspace_bytes = (
            None
            if streaming_signal_capacity is None
            else streaming_signal_workspace_offsets(streaming_signal_capacity=streaming_signal_capacity, num_experts=self.expert_cnt)["total_bytes"]
        )
        check_streaming_signal_capacity(streaming_signal_capacity, sample_a)
        self.streaming_signal_capacity = streaming_signal_capacity

        self.num_cluster_overlap_margin = int(os.getenv("CUDNNFE_CLUSTER_OVERLAP_MARGIN", "0"))
        self._logger.debug(f"setting num_cluster_overlap_margin: {self.num_cluster_overlap_margin}")

        self._kernel_obj = None

        self._logger.debug("__init__ completed")

    def _kernel_instance(self):
        if self._kernel_obj is None:
            self._kernel_obj = self._kernel(
                sf_vec_size=self.sf_vec_size,
                acc_dtype=_convert_to_cutlass_data_type(self.acc_dtype),
                use_2cta_instrs=self.use_2cta_instrs,
                mma_tiler_mn=self.mma_tiler_mn,
                cluster_shape_mn=self.cluster_shape_mn,
                vectorized_f32=self.vector_f32,
                discrete_col_sfd=self.discrete_col_sfd,
                expert_cnt=self.expert_cnt,
                weight_mode=self.weight_mode,
                act_func=self.act_func,
                use_dynamic_sched=self.use_dynamic_sched,
                glu_layout=self.glu_layout,
                **({"situ_beta1": self.situ_beta1} if not self._is_rubin_kernel else {}),
                **({"deterministic": True} if self._deterministic else {}),
                **self.streaming_options,
                **rubin_single_group_offsets_kwarg(self._is_rubin_kernel, self.use_single_group_runtime_offsets),
                # Only the Rubin kernel accepts sf_fp8_dtype_override, and check_support
                # rejects "e5m3" unless _is_rubin_kernel -- the same flag that selected
                # self._kernel. The kernel maps the string to FloatNV8E5M3FNU itself, so
                # that internal-only type is never named outside the Rubin module.
                **({"sf_fp8_dtype_override": self.sf_fp8_dtype_override} if self.sf_fp8_dtype_override == "e5m3" else {}),
            )
        return self._kernel_obj

    @on_operand_device
    def scratch_workspace_bytes(self) -> int:
        """Caller-provided scratch (TMA descriptor slots + scheduler counter) ``execute()`` carves (recipe R2)."""
        self._ensure_support_checked()
        if not hasattr(self, "_scratch_nbytes"):
            # With streaming_signal_capacity the workspace is the caller's signal workspace, exactly the kernel's bytes.
            self._scratch_nbytes = (
                self.streaming_workspace_bytes
                if self.streaming_workspace_bytes is not None
                else max(align_up(self._kernel_instance().get_workspace_bytes(), 128), 128)
            )
        return self._scratch_nbytes

    @staticmethod
    def _fake_workspace_ptr():
        # Compile-time placeholder: type and alignment only; execute() passes the caller's address.
        return cute.runtime.make_ptr(cutlass.Uint8, 128, cute.AddressSpace.gmem, assumed_align=128)

    @staticmethod
    def _fake_pointer_table():
        return cute.runtime.make_ptr(cutlass.Int64, 16, cute.AddressSpace.gmem, assumed_align=8)

    @staticmethod
    def _record_pointer_stream(pointers: torch.Tensor, current_stream: cuda.CUstream) -> None:
        import torch

        launch_stream = as_torch_stream(int(current_stream), pointers.device)
        pointers.record_stream(launch_stream)

    def _h_fakes(self, valid_m, dynamic_n=False) -> dict:
        """Compile kwargs for the optional h output: none without ``sample_h``."""
        if self.h_desc is None:
            return {}
        h_fake = self._make_fake_cute_compact_tensor(
            dtype=self.h_desc.dtype,
            shape=(valid_m, *self.h_desc.shape[1:]),
            stride_order=self.h_desc.stride_order,
            dynamic_mode=self.h_desc.stride_order[0] if dynamic_n else None,
        )
        return dict(h_tensor=canonical_mx_fake(h_fake, self.canonical_h), sfh_col_tensor=make_flat_sf_fake(self, self.sfh_col_desc))

    def _check_h_buffers(self, a_tensor, c_tensor, h_tensor, sfh_col_tensor) -> None:
        """Check the h outputs of one execute against its rows and N.

        The kernel writes h and SFH_col at dense offsets from their base pointers (the compiled scale
        argument carries no usable shape or stride), so a short or strided buffer would be written out of
        bounds or at the wrong positions. Same contract as check_support, on the current dimensions.
        """
        rows, n = a_tensor.shape[0], c_tensor.shape[1] // 2
        h_shape = (rows, n) if self.canonical_h else (rows, n, 1)
        self._value_error_if(tuple(h_tensor.shape) != h_shape, f"h_tensor must have shape {h_shape}, got {tuple(h_tensor.shape)}")
        self._value_error_if(not h_tensor.is_contiguous(), f"h_tensor must be dense and n-major, got stride {tuple(h_tensor.stride())}")
        self._value_error_if(h_tensor.dtype != self.h_desc.dtype, f"h_tensor must have dtype {self.h_desc.dtype}, got {h_tensor.dtype}")
        # The kernel writes h with 32-byte vector stores.
        self._value_error_if(h_tensor.data_ptr() % 32 != 0, "h_tensor must have a 32-byte aligned data pointer")
        sfh_shape = (rows * n // 32,)
        self._value_error_if(tuple(sfh_col_tensor.shape) != sfh_shape, f"sfh_col_tensor must have shape {sfh_shape}, got {tuple(sfh_col_tensor.shape)}")
        self._value_error_if(not sfh_col_tensor.is_contiguous(), f"sfh_col_tensor must be contiguous, got stride {tuple(sfh_col_tensor.stride())}")
        self._value_error_if(
            sfh_col_tensor.dtype != self.sfh_col_desc.dtype,
            f"sfh_col_tensor must have dtype {self.sfh_col_desc.dtype}, got {sfh_col_tensor.dtype}",
        )
        for name, tensor in (("h_tensor", h_tensor), ("sfh_col_tensor", sfh_col_tensor)):
            self._value_error_if(tensor.device != a_tensor.device, f"{name} must be on {a_tensor.device}, got {tensor.device}")

    # --------------------------------------------------------------------- #
    #  check_support
    # --------------------------------------------------------------------- #

    @on_operand_device
    def check_support(self) -> bool:
        """Check if the kernel configuration is supported.

        :return: True if supported, raises exception otherwise
        """
        import torch

        self._logger.debug("Entering check_support")

        # ---- SFD group validation ----
        # Without sample_d_col the column pair (D_col, SFD_col) is left out of the group.
        self._value_error_if(self.d_col_desc is None and self.sfd_col_desc is not None, "sample_d_col and sample_sfd_col: give both or neither")
        sfd_group = [self.sfd_row_desc, self.norm_const_desc] + ([self.sfd_col_desc] if self.d_col_desc is not None else [])
        all_none = all(x is None for x in sfd_group)
        all_provided = all(x is not None for x in sfd_group)
        self._value_error_if(
            not (all_none or all_provided),
            "sfd_row_desc, sfd_col_desc, and norm_const_desc must be all None or all not None",
        )
        self._user_requested_sfd = all_provided

        # ---- Shapes and strides ----
        self._logger.debug("Checking tensor shapes and strides")
        tensor_m, k, _one = self._tensor_shape(self.a_desc, name="sample_a")

        if self.weight_mode == MoEWeightMode.DENSE:
            n, _, l = self._tensor_shape(self.b_desc, name="sample_b")
        else:
            # Discrete: extract n, k from b_shape
            if len(self.b_shape) == 2:
                n, b_k = self.b_shape
            else:
                n, b_k, _ = self.b_shape
            self._value_error_if(b_k != k, f"B K dimension ({b_k}) must match A K dimension ({k})")
            l = self.expert_cnt  # for shape checks that use l

        n_out = 2 * n
        if self.glu_layout == "gate_then_up":
            if self._is_rubin_kernel and self.act_func != "dswiglu":
                raise NotImplementedError("Rubin gate_then_up dGLU currently supports dswiglu only")
            if self._is_rubin_kernel and (self.mma_tiler_mn[1] != 256 or self.mma_tiler_mn[0] == 512):
                raise NotImplementedError("Rubin gate_then_up dGLU requires tile N=256 without M512 B-reuse")
            canonical_mxfp8 = self.a_desc.dtype == torch.float8_e4m3fn and self.sf_vec_size == 32 and self.sfa_desc.dtype == torch.float8_e8m0fnu
            canonical_nvfp4 = (
                self.a_desc.dtype in (torch.float4_e2m1fn_x2, torch.uint8) and self.sf_vec_size == 16 and self.sfa_desc.dtype == torch.float8_e4m3fn
            )
            if not (canonical_mxfp8 or canonical_nvfp4):
                raise NotImplementedError("gate_then_up dGLU requires E4M3/E8M0 MXFP8 or E2M1/E4M3 NVFP4")
            expected_d_dtype = torch.float8_e4m3fn if canonical_mxfp8 else torch.bfloat16
            if self.c_desc.dtype != torch.bfloat16 or self.d_row_desc.dtype != expected_d_dtype:
                raise NotImplementedError("gate_then_up dGLU requires BF16 C, E4M3 D for MXFP8, and BF16 D for NVFP4")
            self._value_error_if(n % 128 != 0, f"gate_then_up dGLU requires each gate/up branch N to be divisible by 128, got N={n}")

        self._value_error_if(
            n % 32 != 0,
            f"N must be divisible by 32 for dGLU (32-column input/gate interleaving), got N={n}",
        )

        self._check_tensor_shape(self.a_desc, (tensor_m, k, 1), "A")
        if self.weight_mode == MoEWeightMode.DENSE:
            self._check_tensor_shape(self.b_desc, (n, k, l), "B")
        self._check_tensor_shape(self.c_desc, (tensor_m, n_out, 1), "C")
        self._check_tensor_shape(self.d_row_desc, (tensor_m, n_out, 1), "D_row")
        self._check_tensor_shape(self.d_col_desc, (tensor_m, n_out, 1), "D_col")

        rest_k = ceil_div(ceil_div(k, self.sf_vec_size), 4)
        check_sf_shape(self, self.sfa_desc, self.sfa_is_flat, (32, 4, ceil_div(tensor_m, 128), 4, rest_k, 1), "SFA")
        if self.weight_mode == MoEWeightMode.DENSE:
            check_sf_shape(self, self.sfb_desc, self.sfb_is_flat, (32, 4, ceil_div(n, 128), 4, rest_k, l), "SFB")

        # SFD uses n_out dimension since D has n_out columns
        rest_n_out = ceil_div(ceil_div(n_out, self.sf_vec_size), 4)
        check_sf_shape(
            self,
            self.sfd_row_desc,
            self.sfd_row_is_flat,
            (32, 4, ceil_div(tensor_m, 128), 4, rest_n_out, 1),
            "SFD_row",
        )
        rest_m = ceil_div(ceil_div(tensor_m, self.sf_vec_size), 4)
        check_sf_shape(self, self.sfd_col_desc, self.sfd_col_is_flat, (32, 4, ceil_div(n_out, 128), 4, rest_m, 1), "SFD_col")

        self._check_tensor_shape(self.alpha_desc, (self.expert_cnt,), "alpha")
        self._check_tensor_shape(self.beta_desc, (self.expert_cnt,), "beta")
        self._check_tensor_shape(self.prob_desc, (tensor_m, 1, 1), "prob")
        dprob_slots = 1
        if self._deterministic:
            from ..dsrelu.api import _dprob_n_slots  # #521's slot count; same scheduler

            dprob_slots = _dprob_n_slots(n, self.mma_tiler_mn, self.cluster_shape_mn, True)
        self._check_tensor_shape(self.dprob_desc, (tensor_m, dprob_slots, 1), "dprob")
        for desc, canonical, name in ((self.prob_desc, self.canonical_prob, "prob"), (self.dprob_desc, self.canonical_dprob, "dprob")):
            if canonical:
                self._check_tensor_stride(desc, stride=[(1, tensor_m, tensor_m)], extra_error_msg=f"{name} must be contiguous")
        self._check_tensor_shape(self.dbias_desc, (self.expert_cnt, n_out, 1), "dbias")
        self._check_tensor_shape(self.amax_desc, (self.expert_cnt, 2, 1), "amax")
        self._check_tensor_shape(self.norm_const_desc, (1,), "norm_const")
        self._check_tensor_shape(self.padded_offsets_desc, (self.expert_cnt,), "padded_offsets")

        # Strides
        _ = self._check_tensor_stride(
            self.a_desc,
            stride=[(k, 1, tensor_m * k)],
            extra_error_msg="A must have k-major layout",
        )
        if self.weight_mode == MoEWeightMode.DENSE:
            if self._is_fp8(self.a_desc):
                _ = self._check_tensor_stride(
                    self.b_desc,
                    stride=[(k, 1, n * k), (1, n, n * k)],
                    extra_error_msg="For fp8 ab_dtype, B must have k- or n-major layout",
                )
            else:
                _ = self._check_tensor_stride(
                    self.b_desc,
                    stride=[(k, 1, n * k)],
                    extra_error_msg="For fp4 ab_dtype, B must have k-major layout",
                )
        _ = self._check_tensor_stride(
            self.c_desc,
            stride=[(n_out, 1, tensor_m * n_out)],
            extra_error_msg="C must have n-major layout",
        )
        _ = self._check_tensor_stride(
            self.d_row_desc,
            stride=[(n_out, 1, tensor_m * n_out)],
            extra_error_msg="D_row must have n-major layout",
        )
        _ = self._check_tensor_stride(
            self.d_col_desc,
            stride=[(n_out, 1, tensor_m * n_out)],
            extra_error_msg="D_col must have n-major layout",
        )

        # ---- Data types ----
        self._logger.debug("Checking data types")
        self.ab_dtype = self._check_dtype(
            self.a_desc,
            dtype=[
                torch.float4_e2m1fn_x2,
                torch.uint8,
                torch.float8_e5m2,
                torch.float8_e4m3fn,
            ],
            name="A/B",
        )
        if self.weight_mode == MoEWeightMode.DENSE:
            self._check_dtype(
                self.b_desc,
                dtype=self.ab_dtype,
                name="B",
                extra_error_msg="B must have the same dtype as A",
            )
        else:
            self._value_error_if(
                self.b_dtype != self.ab_dtype,
                f"b_dtype ({self.b_dtype}) must match A dtype ({self.ab_dtype})",
            )

        self.sf_dtype = self._check_dtype(
            self.sfa_desc,
            dtype=[torch.float8_e8m0fnu, torch.float8_e4m3fn],
            name="SFA/SFB/SFD",
        )
        if self.weight_mode == MoEWeightMode.DENSE:
            self._check_dtype(
                self.sfb_desc,
                dtype=self.sf_dtype,
                name="SFB",
                extra_error_msg="SFB must have the same dtype as SFA",
            )
        self._check_dtype(
            self.sfd_row_desc,
            dtype=self.sf_dtype,
            name="SFD_row",
            extra_error_msg="SFD_row must have the same dtype as SFA",
        )
        self._check_dtype(
            self.sfd_col_desc,
            dtype=self.sf_dtype,
            name="SFD_col",
            extra_error_msg="SFD_col must have the same dtype as SFA",
        )

        self._value_error_if(
            self.sf_vec_size not in [16, 32],
            f"sf_vec_size must be 16 or 32, got {self.sf_vec_size}",
        )
        self._value_error_if(
            self.sf_dtype in [torch.float8_e4m3fn] and self.sf_vec_size == 32,
            f"sf_dtype {self.sf_dtype} and sf_vec_size {self.sf_vec_size} combination is not supported",
        )
        self._value_error_if(
            self._is_fp8(self.ab_dtype) and self.sf_vec_size == 16,
            f"ab_dtype {self.ab_dtype} and sf_vec_size {self.sf_vec_size} combination is not supported",
        )

        # torch has no e5m3 dtype and TVM-FFI cannot marshal FloatNV8E5M3FNU, so e5m3
        # scale factors arrive as e4m3 storage of the same width and the Rubin kernel
        # reinterprets them. That reinterpretation is the only real override; every
        # other format the kernel reads straight off sfa.element_type.

        # e5m3 is the only override currently supported
        self._value_error_if(
            self.sf_fp8_dtype_override not in (None, "e5m3"),
            f"sf_fp8_dtype_override must be None or 'e5m3', got {self.sf_fp8_dtype_override!r}",
        )
        if self.sf_fp8_dtype_override == "e5m3":
            # Only allow e5m3 to pretend to be e4m3fn
            self._value_error_if(
                self.sf_dtype != torch.float8_e4m3fn,
                f"sf_fp8_dtype_override='e5m3' requires the NVFP4 recipe -- FP4 A/B with "
                f"torch.float8_e4m3fn scale factors at sf_vec_size 16 -- but got "
                f"ab_dtype={self.ab_dtype}, sf_dtype={self.sf_dtype}, sf_vec_size={self.sf_vec_size}",
            )
            # Only allow e5m3 for rubin kernels
            self._value_error_if(
                not self._is_rubin_kernel,
                f"sf_fp8_dtype_override='e5m3' requires Rubin (SM107), got device type {self._device_type!r}",
            )

        self._check_dtype(
            self.acc_dtype,
            dtype=torch.float32,
            name="Accumulator",
            extra_error_msg="Accumulator must be float32",
        )
        self._check_dtype(
            self.prob_desc,
            dtype=torch.float32,
            name="Prob",
            extra_error_msg="Prob must be float32",
        )
        self._check_dtype(
            self.dprob_desc,
            dtype=torch.float32,
            name="Dprob",
            extra_error_msg="Dprob must be float32",
        )
        self._check_dtype(
            self.dbias_desc,
            dtype=torch.bfloat16,
            name="Dbias",
            extra_error_msg="dbias must be bfloat16",
        )
        self.c_dtype = self._check_dtype(
            self.c_desc,
            dtype=[torch.float32, torch.float16, torch.bfloat16, torch.float8_e4m3fn, torch.float8_e5m2],
            name="C",
        )
        if self._is_fp8(self.c_dtype) and self.vector_f32:
            raise ValueError("Invalid configuration: fp8 c_dtype and vector_f32 is not supported. " "Please use vector_f32=False or c_dtype=bfloat16 instead")

        if self._is_fp4x2(self.ab_dtype):
            self.d_dtype = self._check_dtype(
                self.d_row_desc,
                dtype=[torch.float16, torch.bfloat16, torch.float32],
                name="D_row",
                extra_error_msg="D_row must be fp16, bf16, or float32 when ab_dtype is fp4",
            )
        elif self._is_fp8(self.ab_dtype):
            self.d_dtype = self._check_dtype(
                self.d_row_desc,
                dtype=[
                    torch.float8_e4m3fn,
                    torch.float8_e5m2,
                ],
                name="D_row",
                extra_error_msg="D_row must be fp8 dtype when ab_dtype is fp8",
            )
        else:
            raise NotImplementedError(f"Invalid ab_dtype: {self.ab_dtype}, expected fp4 or fp8")
        self._check_dtype(
            self.d_col_desc,
            dtype=self.d_dtype,
            name="D_col",
            extra_error_msg="D_col must have the same dtype as D_row",
        )

        # ---- SFD generation logic ----
        kernel_generate_sfd = self._is_fp8(self.ab_dtype) and self.sf_dtype == torch.float8_e8m0fnu and self._is_fp8(self.d_dtype)
        self._value_error_if(
            kernel_generate_sfd and not self._user_requested_sfd,
            "sfd_row, sfd_col, and norm_const are required for FP8 input/FP8 output with sf_dtype=torch.float8_e8m0fnu",
        )
        if not kernel_generate_sfd and self._user_requested_sfd:
            self._logger.warning(
                "sfd_row/sfd_col/norm_const were provided, but this configuration does not generate SFD outputs; " "the tensors will be ignored by the kernel",
            )
        self.generate_sfd = kernel_generate_sfd
        self._value_error_if(
            self.d_col_desc is None and not self.generate_sfd,
            "sample_d_col may be None only with an MXFP8 D (FP8 A/B and D with E8M0 scales)",
        )
        if self.discrete_col_sfd and not self.generate_sfd:
            self._logger.warning("discrete_col_sfd is True but generate_sfd is False, discrete_col_sfd will be ignored")
            self.discrete_col_sfd = False

        # ---- Optional h output ----
        if self.h_desc is not None or self.sfh_col_desc is not None:
            self._value_error_if(self.h_desc is None or self.sfh_col_desc is None, "sample_h and sample_sfh_col must be given together")
            self._value_error_if(self._is_rubin_kernel and self.act_func != "dswiglu", "SM107 sample_h requires dswiglu")
            self._value_error_if(not self.generate_sfd, "sample_h requires an MXFP8 D (FP8 D with E8M0 scales)")
            self._value_error_if(n % 128 != 0, f"sample_h requires N divisible by 128, got N={n}")
            self._check_tensor_shape(self.h_desc, (tensor_m, n, 1), "h")
            self._check_tensor_stride(self.h_desc, stride=[(n, 1, tensor_m * n)], extra_error_msg="h must have n-major layout")
            self._check_dtype(self.h_desc, dtype=self.d_dtype, name="h", extra_error_msg="h must have the same dtype as D_row")
            self._check_tensor_shape(self.sfh_col_desc, (tensor_m * n // 32,), "SFH_col")
            self._check_tensor_stride(self.sfh_col_desc, stride=[(1,)], extra_error_msg="SFH_col must be contiguous")
            self._check_dtype(self.sfh_col_desc, dtype=torch.float8_e8m0fnu, name="SFH_col")

        # ---- Activation function validation ----
        self._value_error_if(
            self.act_func not in ["dswiglu", "dgeglu", "dsituglu"],
            f"act_func must be 'dswiglu', 'dgeglu', or 'dsituglu', got {self.act_func}",
        )
        self._not_implemented_error_if(
            self._is_rubin_kernel and self.act_func == "dsituglu",
            "Rubin grouped GEMM dGLU does not support dsituglu",
        )

        # ---- Discrete-mode-specific validation ----
        if self.weight_mode == MoEWeightMode.DISCRETE:
            self._value_error_if(
                self.b_major not in ["k", "n"],
                f"b_major must be 'k' or 'n', got {self.b_major}",
            )
            self._value_error_if(
                self._is_fp4x2(self.ab_dtype) and self.b_major != "k",
                "b_major must be 'k' when ab_dtype is fp4",
            )

        # ---- MMA tile / cluster shape ----
        self._logger.debug("Checking MMA tile shape and cluster shape")
        self._value_error_if(
            not self.use_2cta_instrs and self.mma_tiler_mn[0] != 128,
            f"MMA tiler M must be 128 when use_2cta_instrs=False, got {self.mma_tiler_mn[0]}",
        )
        self._value_error_if(
            self.use_2cta_instrs and self.mma_tiler_mn[0] != 256,
            f"MMA tiler M must be 256 when use_2cta_instrs=True, got {self.mma_tiler_mn[0]}",
        )
        self._value_error_if(
            self.mma_tiler_mn[1] != 256,
            f"MMA tiler N must be 256, got {self.mma_tiler_mn[1]}",
        )
        self._value_error_if(
            self.cluster_shape_mn[0] % (2 if self.use_2cta_instrs else 1) != 0,
            f"cluster_shape_mn[0] must be divisible by 2 when use_2cta_instrs=True, got {self.cluster_shape_mn[0]}",
        )
        self._value_error_if(
            not (
                self.cluster_shape_mn[0] * self.cluster_shape_mn[1] <= 16
                and self.cluster_shape_mn[0] > 0
                and self.cluster_shape_mn[1] > 0
                and self.cluster_shape_mn[0] <= 4
                and self.cluster_shape_mn[1] <= 4
                and is_power_of_2(self.cluster_shape_mn[0])
                and is_power_of_2(self.cluster_shape_mn[1])
            ),
            f"Invalid cluster shape: expected values to be powers of 2 and product <= 16, got {self.cluster_shape_mn}",
        )
        cluster_tiler_m = (self.cluster_shape_mn[0] // (2 if self.use_2cta_instrs else 1)) * self.mma_tiler_mn[0]
        self._value_error_if(
            cluster_tiler_m not in [128, 256],
            f"Invalid cluster tiler shape: expected cluster_tiler_m in {{128, 256}}, got {cluster_tiler_m}",
        )
        self._value_error_if(
            self.m_aligned % self.mma_tiler_mn[0] != 0,
            f"m_aligned must be divisible by mma_tiler_mn[0], got {self.m_aligned} % {self.mma_tiler_mn[0]} != 0",
        )
        self._value_error_if(
            self.m_aligned != self._kernel.FIX_PAD_SIZE,
            f"m_aligned must be {self._kernel.FIX_PAD_SIZE} (FIX_PAD_SIZE), got {self.m_aligned}",
        )

        # ---- Tensor alignment ----
        self._logger.debug("Checking tensor alignment")

        def check_contiguous_16B_alignment(dtype, stride_order, tensor_shape):
            is_mode0_major = stride_order == (0, 1, 2)
            major_mode_idx = 0 if is_mode0_major else 1
            num_major_elements = tensor_shape[major_mode_idx]
            num_contiguous_elements = 16 * 8 // (_convert_to_cutlass_data_type(dtype, interpret_uint8_as_fp4x2=self._interpret_uint8_as_fp4x2).width)
            return num_major_elements % num_contiguous_elements == 0

        if self.weight_mode == MoEWeightMode.DENSE:
            b_stride_order_for_check = self.b_desc.stride_order
            b_shape_for_check = (n, k, l)
        else:
            b_stride_order_for_check = (0, 1, 2) if self.b_major == "n" else (1, 0, 2)
            b_shape_for_check = (n, k, 1)

        self._value_error_if(
            not (
                check_contiguous_16B_alignment(self.ab_dtype, self.a_desc.stride_order, (tensor_m, k, l))
                and check_contiguous_16B_alignment(self.ab_dtype, b_stride_order_for_check, b_shape_for_check)
                and check_contiguous_16B_alignment(self.d_dtype, self.d_row_desc.stride_order, (tensor_m, n_out, 1))
            ),
            "Invalid tensor alignment: tensors must be 16B aligned",
        )

        # ---- Expert count limit ----
        self._value_error_if(
            self.expert_cnt > 1024,
            f"expert_cnt must be <= 1024, got {self.expert_cnt}",
        )

        # ---- Disabled configurations ----
        self._not_implemented_error_if(
            self._deterministic and self.dbias_desc is not None,
            "deterministic dprob is implemented only without dbias",
        )
        self._not_implemented_error_if(
            self.dbias_desc is None and self._is_fp4x2(self.ab_dtype) and self.sf_vec_size == 16 and self.d_dtype == torch.float32,
            "Invalid configuration: fp4 ab_dtype, sf_vec_size 16, d_dtype float32 is not supported. " "Please use sf_vec_size 32 or d_dtype bf16 instead",
        )

        # ---- SM100+ check ----
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available")
        device = torch.cuda.current_device()
        from cudnn.tensor_adapter import has_tcgen05

        major, minor = torch.cuda.get_device_capability(device)
        compute_capability = major * 10 + minor
        if self.glu_layout == "gate_then_up" and (major, minor) not in ((10, 0), (10, 3), (10, 7)):
            raise NotImplementedError(f"gate_then_up dGLU is implemented only for SM100/103/107, found SM{compute_capability}")
        if not has_tcgen05(major):
            raise RuntimeError(
                f"GroupedGemmDglu requires SM100+ compute capability with tcgen05 (not cc 12.x), " f"but found SM{compute_capability} on device {device}"
            )

        self._is_supported = True
        self._logger.debug("check_support completed successfully")
        return True

    # --------------------------------------------------------------------- #
    #  compile
    # --------------------------------------------------------------------- #

    @on_operand_device
    def compile(self) -> None:
        """Compile the kernel."""
        self._logger.debug("Entering compile")
        self._ensure_support_checked()
        if self._compiled_kernel is not None:
            self._logger.debug("Kernel already compiled; skipping recompilation")
            return
        if self.a_desc.shape[0] == 0:
            self._logger.debug("sample valid_m is zero, skipping kernel compilation")
            return

        gemm_dglu = self._kernel_instance()

        hardware_info = cutlass.utils.HardwareInfo()
        max_active_clusters = hardware_info.get_max_active_clusters(self.cluster_shape_mn[0] * self.cluster_shape_mn[1])
        max_active_clusters -= self.num_cluster_overlap_margin
        self._value_error_if(
            max_active_clusters <= 0,
            "max_active_clusters must be > 0 after applying overlap margin; reduce CUDNNFE_CLUSTER_OVERLAP_MARGIN",
        )
        fake_stream = make_fake_stream(use_tvm_ffi_env_stream=False)

        if self.weight_mode == MoEWeightMode.DENSE:
            self._compile_dense(gemm_dglu, max_active_clusters, fake_stream)
        else:
            self._compile_discrete(gemm_dglu, max_active_clusters, fake_stream)

        self._logger.debug("Kernel compiled successfully")

    # -- Dense compile path ------------------------------------------------- #

    def _compile_dense(self, gemm_dglu, max_active_clusters, fake_stream) -> None:
        """Compile for dense (contiguous) weight mode."""
        # The streaming options check N or K at build time (signal capacity, compact SFA rows).
        use_full_dynamic = os.environ.get("CUDNN_FE_GROUPED_GEMM_DYNAMIC_MNKL", "1") != "0" and not streaming_needs_static_shapes(self.streaming_options)

        fake_workspace_ptr = self._fake_workspace_ptr()

        if not use_full_dynamic:
            valid_m = cute.sym_int(divisibility=256)

            a_cute_fake = self._make_fake_cute_compact_tensor(
                dtype=self.a_desc.dtype,
                shape=(valid_m, *self.a_desc.shape[1:]),
                stride_order=self.a_desc.stride_order,
            )
            b_cute_fake = self._make_fake_cute_tensor_from_desc(self.b_desc, assumed_align=16)
            c_cute_fake = self._make_fake_cute_compact_tensor(
                dtype=self.c_desc.dtype,
                shape=(valid_m, *self.c_desc.shape[1:]),
                stride_order=self.c_desc.stride_order,
            )
            d_row_cute_fake = self._make_fake_cute_compact_tensor(
                dtype=self.d_row_desc.dtype,
                shape=(valid_m, *self.d_row_desc.shape[1:]),
                stride_order=self.d_row_desc.stride_order,
            )
            d_col_cute_fake = (
                self._make_fake_cute_compact_tensor(
                    dtype=self.d_col_desc.dtype,
                    shape=(valid_m, *self.d_col_desc.shape[1:]),
                    stride_order=self.d_col_desc.stride_order,
                )
                if self.d_col_desc is not None
                else None
            )

            tensor_m_128 = cute.sym_int()
            stride_tensor_m_128 = cute.sym_int(divisibility=32 * 4 * 4)
            if self.sfa_is_flat:
                sfa_cute_fake = make_flat_sf_fake(self, self.sfa_desc)
            else:
                sfa_cute_fake = self._make_fake_cute_tensor(
                    dtype=self.sfa_desc.dtype,
                    shape=(32, 4, tensor_m_128, 4, self.sfa_desc.shape[4], 1),
                    stride=(16, 4, self.sfa_desc.stride[2], 1, 512, stride_tensor_m_128),
                )

            if self.sfb_is_flat:
                sfb_cute_fake = make_flat_sf_fake(self, self.sfb_desc)
            else:
                sfb_cute_fake = self._make_fake_cute_tensor_from_desc(self.sfb_desc, assumed_align=16)

            beta_cute_fake = self._make_fake_cute_tensor_from_desc(self.beta_desc, assumed_align=16)
            prob_cute_fake = None
            if self.prob_desc is not None:
                prob_cute_fake = self._make_fake_cute_compact_tensor(
                    dtype=self.prob_desc.dtype,
                    shape=(valid_m, 1, 1),
                    stride_order=self.prob_desc.stride_order,
                )
            dprob_cute_fake = None
            if self.dprob_desc is not None:
                dprob_cute_fake = self._make_fake_cute_compact_tensor(
                    dtype=self.dprob_desc.dtype,
                    shape=(valid_m, *self.dprob_desc.shape[1:]),
                    stride_order=self.dprob_desc.stride_order,
                )

            sfd_row_fake = None
            sfd_col_fake = None
            if self.sfd_row_desc is not None:
                stride_sfd_m = cute.sym_int(divisibility=32 * 4 * 4)
                if self.sfd_row_is_flat:
                    sfd_row_fake = make_flat_sf_fake(self, self.sfd_row_desc)
                else:
                    sfd_row_fake = self._make_fake_cute_tensor(
                        dtype=self.sfd_row_desc.dtype,
                        shape=(32, 4, tensor_m_128, 4, self.sfd_row_desc.shape[4], 1),
                        stride=(16, 4, self.sfd_row_desc.stride[2], 1, 512, stride_sfd_m),
                    )
            if self.sfd_col_desc is not None:
                rest_m = cute.sym_int(divisibility=1)
                stride_sfd_n = cute.sym_int(divisibility=32 * 4 * 4)
                stride_rest_m = cute.sym_int(divisibility=32 * 4 * 4)
                if self.sfd_col_is_flat:
                    sfd_col_fake = make_flat_sf_fake(self, self.sfd_col_desc)
                else:
                    sfd_col_fake = self._make_fake_cute_tensor(
                        dtype=self.sfd_col_desc.dtype,
                        shape=(32, 4, self.sfd_col_desc.shape[2], 4, rest_m, 1),
                        stride=(16, 4, stride_rest_m, 1, 512, stride_sfd_n),
                    )
        else:
            valid_m = cute.sym_int(divisibility=256)
            n_sym = cute.sym_int(divisibility=128) if self.glu_layout == "gate_then_up" else cute.sym_int()
            n_out_sym = cute.sym_int(divisibility=256) if self.glu_layout == "gate_then_up" else cute.sym_int()
            k_sym = cute.sym_int()
            l_sym = cute.sym_int()

            a_cute_fake = self._make_fake_cute_compact_tensor(
                dtype=self.a_desc.dtype,
                shape=(valid_m, k_sym, 1),
                stride_order=self.a_desc.stride_order,
                dynamic_mode=self.a_desc.stride_order[0],
                divisibility=32 if self._is_fp4x2(self.ab_dtype) else 16,
            )
            b_cute_fake = self._make_fake_cute_compact_tensor(
                dtype=self.b_desc.dtype,
                shape=(n_sym, k_sym, l_sym),
                stride_order=self.b_desc.stride_order,
                dynamic_mode=self.b_desc.stride_order[0],
                divisibility=32 if self._is_fp4x2(self.ab_dtype) else 16,
            )

            c_cute_fake = self._make_fake_cute_compact_tensor(
                dtype=self.c_desc.dtype,
                shape=(valid_m, n_out_sym, 1),
                stride_order=self.c_desc.stride_order,
                dynamic_mode=self.c_desc.stride_order[0],
                divisibility=8 if self._is_f16(self.c_desc.dtype) else 16,
            )

            d_row_cute_fake = self._make_fake_cute_compact_tensor(
                dtype=self.d_row_desc.dtype,
                shape=(valid_m, n_out_sym, 1),
                stride_order=self.d_row_desc.stride_order,
                dynamic_mode=self.d_row_desc.stride_order[0],
                divisibility=8 if self._is_f16(self.d_row_desc.dtype) else 16,
            )

            d_col_cute_fake = (
                self._make_fake_cute_compact_tensor(
                    dtype=self.d_col_desc.dtype,
                    shape=(valid_m, n_out_sym, 1),
                    stride_order=self.d_col_desc.stride_order,
                    dynamic_mode=self.d_col_desc.stride_order[0],
                    divisibility=8 if self._is_f16(self.d_col_desc.dtype) else 16,
                )
                if self.d_col_desc is not None
                else None
            )

            tensor_m_128 = cute.sym_int()
            rest_k = cute.sym_int()
            stride_rest_k = cute.sym_int(divisibility=32 * 4 * 4)
            stride_tensor_m_128 = cute.sym_int(divisibility=32 * 4 * 4)
            if self.sfa_is_flat:
                sfa_cute_fake = make_flat_sf_fake(self, self.sfa_desc)
            else:
                sfa_shape = list(self.sfa_desc.shape)
                sfa_shape[2] = tensor_m_128
                sfa_shape[4] = rest_k
                sfa_stride = list(self.sfa_desc.stride)
                sfa_stride[2] = stride_rest_k
                sfa_stride[5] = stride_tensor_m_128
                sfa_cute_fake = self._make_fake_cute_tensor(
                    dtype=self.sfa_desc.dtype,
                    shape=tuple(sfa_shape),
                    stride=tuple(sfa_stride),
                )

            tensor_n_128 = cute.sym_int()
            stride_sfb_rest_k = cute.sym_int(divisibility=32 * 4 * 4)
            stride_sfb_tensor_n_128 = cute.sym_int(divisibility=32 * 4 * 4)
            if self.sfb_is_flat:
                sfb_cute_fake = make_flat_sf_fake(self, self.sfb_desc)
            else:
                sfb_cute_fake = self._make_fake_cute_tensor(
                    dtype=self.sfb_desc.dtype,
                    shape=(32, 4, tensor_n_128, 4, rest_k, l_sym),
                    stride=(16, 4, stride_sfb_tensor_n_128, 1, 512, stride_sfb_rest_k),
                )

            beta_cute_fake = self._make_fake_cute_tensor_from_desc(self.beta_desc, assumed_align=16)
            prob_cute_fake = None
            if self.prob_desc is not None:
                prob_cute_fake = self._make_fake_cute_tensor(
                    dtype=self.prob_desc.dtype,
                    shape=(valid_m, *self.prob_desc.shape[1:]),
                    stride=self.prob_desc.stride,
                )
            dprob_cute_fake = None
            if self.dprob_desc is not None:
                dprob_cute_fake = self._make_fake_cute_tensor(
                    dtype=self.dprob_desc.dtype,
                    shape=(valid_m, *self.dprob_desc.shape[1:]),
                    stride=self.dprob_desc.stride,
                )

            sfd_row_fake = None
            sfd_col_fake = None
            if self.sfd_row_desc is not None:
                rest_n_out = cute.sym_int()
                stride_sfd_rest_n_out = cute.sym_int(divisibility=32 * 4 * 4)
                stride_sfd_rest_tensor_m_128 = cute.sym_int(divisibility=32 * 4 * 4)
                if self.sfd_row_is_flat:
                    sfd_row_fake = make_flat_sf_fake(self, self.sfd_row_desc)
                else:
                    sfd_row_fake = self._make_fake_cute_tensor(
                        dtype=self.sfd_row_desc.dtype,
                        shape=(32, 4, tensor_m_128, 4, rest_n_out, 1),
                        stride=(16, 4, stride_sfd_rest_n_out, 1, 512, stride_sfd_rest_tensor_m_128),
                    )
            if self.sfd_col_desc is not None:
                tensor_n_out_128 = cute.sym_int()
                rest_m_dyn = cute.sym_int()
                stride_sfd_rest_m = cute.sym_int(divisibility=32 * 4 * 4)
                stride_sfd_n_out = cute.sym_int(divisibility=32 * 4 * 4)
                if self.sfd_col_is_flat:
                    sfd_col_fake = make_flat_sf_fake(self, self.sfd_col_desc)
                else:
                    sfd_col_fake = self._make_fake_cute_tensor(
                        dtype=self.sfd_col_desc.dtype,
                        shape=(32, 4, tensor_n_out_128, 4, rest_m_dyn, 1),
                        stride=(16, 4, stride_sfd_rest_m, 1, 512, stride_sfd_n_out),
                    )

        # Compile with keyword args (dense mode uses the unified __call__ positional order).
        dbias_fake = self._make_fake_cute_tensor_from_desc(self.dbias_desc, assumed_align=16)

        compile_kwargs = dict(
            a=canonical_mx_fake(a_cute_fake, self.canonical_a),
            b=canonical_b_fake(b_cute_fake, self.canonical_b, self.canonical_b_n_major),
            sfb=sfb_cute_fake,
            n=cutlass.Int32(0),
            k=cutlass.Int32(0),
            b_stride_size=cutlass.Int64(0),
            b_major_mode=OperandMajorMode.MN if self.canonical_b_n_major else OperandMajorMode.K,
            workspace_ptr=fake_workspace_ptr,
            c=canonical_mx_fake(c_cute_fake, self.canonical_c),
            d=canonical_mx_fake(d_row_cute_fake, self.canonical_d_row),
            d_col=canonical_mx_fake(d_col_cute_fake, self.canonical_d_col),
            sfa=sfa_cute_fake,
            sfd_row_tensor=sfd_row_fake,
            sfd_col_tensor=sfd_col_fake,
            amax_tensor=self._make_fake_cute_tensor_from_desc(self.amax_desc, assumed_align=16),
            norm_const_tensor=self._make_fake_cute_tensor_from_desc(self.norm_const_desc, assumed_align=16),
            padded_offsets=self._make_fake_cute_tensor_from_desc(self.padded_offsets_desc, assumed_align=16),
            alpha=self._make_fake_cute_tensor_from_desc(self.alpha_desc, assumed_align=16),
            beta=beta_cute_fake,
            prob=canonical_prob_fake(prob_cute_fake, self.canonical_prob),
            dprob=canonical_prob_fake(dprob_cute_fake, self.canonical_dprob),
            dbias_tensor=dbias_fake,
            max_active_clusters=max_active_clusters,
            stream=fake_stream,
            epilogue_op=self.epilogue_op,
            linear_offset=cutlass.Float32(self.linear_offset) if self._is_rubin_kernel else self.linear_offset,
            geglu_alpha=self.geglu_alpha,
            glu_clamp_max=self.glu_clamp_max,
            glu_clamp_min=self.glu_clamp_min,
            options="--enable-tvm-ffi",
        )
        if not self._is_rubin_kernel:
            compile_kwargs.update(
                {
                    "situ_beta1": self.situ_beta1,
                    "situ_beta2": self.situ_beta2,
                }
            )
        compile_kwargs.update(self._h_fakes(valid_m, dynamic_n=use_full_dynamic))
        _compiled_kernel = cute.compile(gemm_dglu, **compile_kwargs)

        def tensor_api(
            a_tensor: torch.Tensor,
            b_tensor: torch.Tensor,
            c_tensor: torch.Tensor,
            d_row_tensor: torch.Tensor,
            d_col_tensor: Optional[torch.Tensor],
            sfa_tensor: torch.Tensor,
            sfb_tensor: torch.Tensor,
            sfd_row_tensor: Optional[torch.Tensor],
            sfd_col_tensor: Optional[torch.Tensor],
            amax_tensor: Optional[torch.Tensor],
            norm_const_tensor: Optional[torch.Tensor],
            padded_offsets: torch.Tensor,
            alpha_tensor: torch.Tensor,
            beta_tensor: torch.Tensor,
            prob_tensor: Optional[torch.Tensor],
            dprob_tensor: Optional[torch.Tensor],
            dbias_tensor: Optional[torch.Tensor],
            workspace_ptr: int,
            stream: cuda.CUstream,
            h_tensor: Optional[torch.Tensor] = None,
            sfh_col_tensor: Optional[torch.Tensor] = None,
        ) -> None:
            norm_const_tensor = self._unpad_tensor_to_ndim(norm_const_tensor, 1, "norm_const")
            kernel_args = (
                a_tensor,
                b_tensor,
                sfb_tensor,
                cutlass.Int32(0),
                cutlass.Int32(0),
                cutlass.Int64(0),
                workspace_ptr,
                c_tensor,
                d_row_tensor,
                d_col_tensor,
                sfa_tensor,
                sfd_row_tensor,
                sfd_col_tensor,
                amax_tensor,
                norm_const_tensor,
                padded_offsets,
                alpha_tensor,
                beta_tensor,
                prob_tensor,
                dprob_tensor,
            )
            if self._is_rubin_kernel:
                launch(
                    _compiled_kernel,
                    *kernel_args,
                    cutlass.Float32(self.linear_offset),
                    dbias_tensor,
                    kernel_stream(stream),
                    *(() if h_tensor is None else (h_tensor, sfh_col_tensor)),
                )
            else:
                launch(_compiled_kernel, *kernel_args, dbias_tensor, kernel_stream(stream), *(() if h_tensor is None else (h_tensor, sfh_col_tensor)))

        self._compiled_kernel = tensor_api

    # -- Discrete compile path ---------------------------------------------- #

    def _compile_discrete(self, gemm_dglu, max_active_clusters, fake_stream) -> None:
        """Compile for discrete (per-expert pointer) weight mode."""
        if len(self.b_shape) == 2:
            n, k = self.b_shape
        else:
            n, k, _ = self.b_shape

        b_major_mode = OperandMajorMode.K if self.b_major == "k" else OperandMajorMode.MN
        if self.b_major == "k":
            b_stride_size = k
        else:
            b_stride_size = n

        ab_cutlass_dtype = _convert_to_cutlass_data_type(self.a_desc.dtype, interpret_uint8_as_fp4x2=self._interpret_uint8_as_fp4x2)
        align = 32 if ab_cutlass_dtype.width == 4 else 16

        valid_m = cute.sym_int(divisibility=256)
        a_tensor = self._make_fake_cute_tensor(
            dtype=self.a_desc.dtype,
            shape=(valid_m, *self.a_desc.shape[1:]),
            stride=(self.a_desc.stride[0], *self.a_desc.stride[1:]),
            assumed_align=align,
        )
        c_tensor = self._make_fake_cute_tensor(
            dtype=self.c_desc.dtype,
            shape=(valid_m, *self.c_desc.shape[1:]),
            stride=(self.c_desc.stride[0], *self.c_desc.stride[1:]),
        )
        d_row_tensor = self._make_fake_cute_compact_tensor(
            dtype=self.d_row_desc.dtype,
            shape=(valid_m, *self.d_row_desc.shape[1:]),
            stride_order=self.d_row_desc.stride_order,
        )
        d_col_tensor = (
            self._make_fake_cute_compact_tensor(
                dtype=self.d_col_desc.dtype,
                shape=(valid_m, *self.d_col_desc.shape[1:]),
                stride_order=self.d_col_desc.stride_order,
            )
            if self.d_col_desc is not None
            else None
        )

        tensor_m_128 = cute.sym_int()
        stride_tensor_m_128 = cute.sym_int(divisibility=32 * 4 * 4)
        if self.sfa_is_flat:
            sfa_tensor = make_flat_sf_fake(self, self.sfa_desc)
        else:
            sfa_shape = list(self.sfa_desc.shape)
            sfa_shape[2] = tensor_m_128
            sfa_stride = list(self.sfa_desc.stride)
            sfa_stride[5] = stride_tensor_m_128
            sfa_tensor = self._make_fake_cute_tensor(
                dtype=self.sfa_desc.dtype,
                shape=tuple(sfa_shape),
                stride=tuple(sfa_stride),
                assumed_align=16,
            )
        sfd_row_tensor = None
        if self.sfd_row_desc is not None:
            stride_sfd_m = cute.sym_int(divisibility=32 * 4 * 4)
            if self.sfd_row_is_flat:
                sfd_row_tensor = make_flat_sf_fake(self, self.sfd_row_desc)
            else:
                sfd_row_tensor = self._make_fake_cute_tensor(
                    dtype=self.sfd_row_desc.dtype,
                    shape=(32, 4, tensor_m_128, 4, self.sfd_row_desc.shape[4], 1),
                    stride=(16, 4, self.sfd_row_desc.stride[2], 1, 512, stride_sfd_m),
                    assumed_align=16,
                )
        sfd_col_tensor = None
        if self.sfd_col_desc is not None:
            rest_m = cute.sym_int(divisibility=1)
            stride_sfd_n = cute.sym_int(divisibility=32 * 4 * 4)
            stride_rest_m = cute.sym_int(divisibility=32 * 4 * 4)
            if self.sfd_col_is_flat:
                sfd_col_tensor = make_flat_sf_fake(self, self.sfd_col_desc)
            else:
                sfd_col_tensor = self._make_fake_cute_tensor(
                    dtype=self.sfd_col_desc.dtype,
                    shape=(32, 4, self.sfd_col_desc.shape[2], 4, rest_m, 1),
                    stride=(16, 4, stride_rest_m, 1, 512, stride_sfd_n),
                    assumed_align=16,
                )
        amax_tensor = self._make_fake_cute_tensor_from_desc(self.amax_desc, assumed_align=16)
        norm_const_tensor_cute = self._make_fake_cute_tensor_from_desc(self.norm_const_desc, assumed_align=16)
        padded_offsets_tensor = self._make_fake_cute_tensor_from_desc(self.padded_offsets_desc, assumed_align=16)
        alpha_tensor = self._make_fake_cute_tensor_from_desc(self.alpha_desc, assumed_align=16)
        beta_tensor = self._make_fake_cute_tensor_from_desc(self.beta_desc, assumed_align=16)
        prob_tensor = None
        if self.prob_desc is not None:
            prob_tensor = self._make_fake_cute_tensor(
                dtype=self.prob_desc.dtype,
                shape=(valid_m, *self.prob_desc.shape[1:]),
                stride=self.prob_desc.stride,
                assumed_align=16,
            )
        dprob_tensor = None
        if self.dprob_desc is not None:
            dprob_tensor = self._make_fake_cute_tensor(
                dtype=self.dprob_desc.dtype,
                shape=(valid_m, *self.dprob_desc.shape[1:]),
                stride=self.dprob_desc.stride,
                assumed_align=16,
            )
        dbias_tensor = self._make_fake_cute_tensor_from_desc(self.dbias_desc, assumed_align=16)

        b_ptrs_cute = self._fake_pointer_table()
        sfb_ptrs_cute = self._fake_pointer_table()
        workspace_ptr_cute = self._fake_workspace_ptr()

        self._logger.debug("Compiling discrete grouped GEMM dGLU kernel")
        compile_kwargs = dict(
            a=canonical_mx_fake(a_tensor, self.canonical_a),
            b=b_ptrs_cute,
            sfb=sfb_ptrs_cute,
            n=cutlass.Int32(n),
            k=cutlass.Int32(k),
            b_stride_size=cutlass.Int64(b_stride_size),
            b_major_mode=b_major_mode,
            workspace_ptr=workspace_ptr_cute,
            c=canonical_mx_fake(c_tensor, self.canonical_c),
            d=canonical_mx_fake(d_row_tensor, self.canonical_d_row),
            d_col=canonical_mx_fake(d_col_tensor, self.canonical_d_col),
            sfa=sfa_tensor,
            sfd_row_tensor=sfd_row_tensor,
            sfd_col_tensor=sfd_col_tensor,
            amax_tensor=amax_tensor,
            norm_const_tensor=norm_const_tensor_cute,
            padded_offsets=padded_offsets_tensor,
            alpha=alpha_tensor,
            beta=beta_tensor,
            prob=canonical_prob_fake(prob_tensor, self.canonical_prob),
            dprob=canonical_prob_fake(dprob_tensor, self.canonical_dprob),
            dbias_tensor=dbias_tensor,
            max_active_clusters=max_active_clusters,
            stream=fake_stream,
            epilogue_op=self.epilogue_op,
            linear_offset=cutlass.Float32(self.linear_offset) if self._is_rubin_kernel else self.linear_offset,
            geglu_alpha=self.geglu_alpha,
            glu_clamp_max=self.glu_clamp_max,
            glu_clamp_min=self.glu_clamp_min,
            options="--enable-tvm-ffi",
        )
        if not self._is_rubin_kernel:
            compile_kwargs.update(
                {
                    "situ_beta1": self.situ_beta1,
                    "situ_beta2": self.situ_beta2,
                }
            )
        compile_kwargs.update(self._h_fakes(valid_m))
        _compiled_kernel = cute.compile(gemm_dglu, **compile_kwargs)

        self._n = n
        self._k = k
        self._b_stride_size = b_stride_size

        # Cache constant values for execute() closure
        cached_n = cutlass.Int32(self._n)
        cached_k = cutlass.Int32(self._k)
        cached_b_stride = cutlass.Int64(self._b_stride_size)

        def tensor_api(
            a_tensor: torch.Tensor,
            b_ptrs_device: torch.Tensor,
            sfb_ptrs_device: torch.Tensor,
            c_tensor: torch.Tensor,
            d_row_tensor: torch.Tensor,
            d_col_tensor: Optional[torch.Tensor],
            sfa_tensor: torch.Tensor,
            sfd_row_tensor: Optional[torch.Tensor],
            sfd_col_tensor: Optional[torch.Tensor],
            amax_tensor: Optional[torch.Tensor],
            norm_const_tensor: Optional[torch.Tensor],
            padded_offsets: torch.Tensor,
            alpha_tensor: torch.Tensor,
            beta_tensor: torch.Tensor,
            prob_tensor: Optional[torch.Tensor],
            dprob_tensor: Optional[torch.Tensor],
            dbias_tensor: Optional[torch.Tensor],
            workspace_ptr: int,
            stream: cuda.CUstream,
            h_tensor: Optional[torch.Tensor] = None,
            sfh_col_tensor: Optional[torch.Tensor] = None,
        ) -> None:
            norm_const_tensor = self._unpad_tensor_to_ndim(norm_const_tensor, 1, "norm_const")
            b_ptrs_addr = int(b_ptrs_device.data_ptr())
            sfb_ptrs_addr = int(sfb_ptrs_device.data_ptr())

            kernel_args = (
                a_tensor,
                b_ptrs_addr,
                sfb_ptrs_addr,
                cached_n,
                cached_k,
                cached_b_stride,
                workspace_ptr,
                c_tensor,
                d_row_tensor,
                d_col_tensor,
                sfa_tensor,
                sfd_row_tensor,
                sfd_col_tensor,
                amax_tensor,
                norm_const_tensor,
                padded_offsets,
                alpha_tensor,
                beta_tensor,
                prob_tensor,
                dprob_tensor,
            )
            if self._is_rubin_kernel:
                launch(
                    _compiled_kernel,
                    *kernel_args,
                    cutlass.Float32(self.linear_offset),
                    dbias_tensor,
                    kernel_stream(stream),
                    *(() if h_tensor is None else (h_tensor, sfh_col_tensor)),
                )
            else:
                launch(_compiled_kernel, *kernel_args, dbias_tensor, kernel_stream(stream), *(() if h_tensor is None else (h_tensor, sfh_col_tensor)))

        self._compiled_kernel = tensor_api

    # --------------------------------------------------------------------- #
    #  execute
    # --------------------------------------------------------------------- #

    @on_operand_device
    def execute(
        self,
        a_tensor: torch.Tensor,
        c_tensor: torch.Tensor,
        d_row_tensor: torch.Tensor,
        d_col_tensor: Optional[torch.Tensor],
        sfa_tensor: torch.Tensor,
        padded_offsets: torch.Tensor,
        alpha_tensor: torch.Tensor,
        beta_tensor: torch.Tensor,
        prob_tensor: Optional[torch.Tensor],
        dprob_tensor: Optional[torch.Tensor],
        # Dense mode:
        b_tensor: Optional[torch.Tensor] = None,
        sfb_tensor: Optional[torch.Tensor] = None,
        dbias_tensor: Optional[torch.Tensor] = None,
        # Discrete mode:
        b_ptrs: Optional[torch.Tensor] = None,
        sfb_ptrs: Optional[torch.Tensor] = None,
        # Optional:
        sfd_row_tensor: Optional[torch.Tensor] = None,
        sfd_col_tensor: Optional[torch.Tensor] = None,
        amax_tensor: Optional[torch.Tensor] = None,
        norm_const_tensor: Optional[torch.Tensor] = None,
        current_stream: Optional[cuda.CUstream] = None,
        *,
        workspace=None,
        h_tensor: Optional[torch.Tensor] = None,
        sfh_col_tensor: Optional[torch.Tensor] = None,
    ) -> None:
        """Execute the compiled kernel.

        For dense mode, supply ``b_tensor`` and ``sfb_tensor``.
        For discrete mode, supply ``b_ptrs`` and ``sfb_ptrs``.

        :param a_tensor: Input A tensor (gradient input)
        :param c_tensor: Forward activations input
        :param d_row_tensor: Output D row tensor
        :param d_col_tensor: Output D column tensor; given exactly when ``sample_d_col`` was
        :param sfa_tensor: Scale factor A
        :param padded_offsets: End offset per expert after padding
        :param alpha_tensor: Per-group alpha scaling factors
        :param beta_tensor: Per-group beta scaling factors
        :param prob_tensor: Per-row probability (from forward)
        :param dprob_tensor: Gradient of probability (output, must be zero-initialized)
        :param b_tensor: (Dense) Input B tensor (weights)
        :param sfb_tensor: (Dense) Scale factor B
        :param dbias_tensor: Optional dbias output tensor.
        :param b_ptrs: (Discrete) 1-D int64 device tensor of per-expert B data pointers
        :param sfb_ptrs: (Discrete) 1-D int64 device tensor of per-expert SFB data pointers
        :param sfd_row_tensor: Optional row scale factor D
        :param sfd_col_tensor: Optional column scale factor D
        :param amax_tensor: Optional amax tensor
        :param norm_const_tensor: Optional normalization constant
        :param current_stream: CUDA stream
        :param workspace: Device buffer of at least ``scratch_workspace_bytes()`` bytes,
            128-byte aligned, that the launch carves (recipe R2). Required.
        :param h_tensor: h output, 32-byte aligned; given exactly when ``sample_h`` was
        :param sfh_col_tensor: Column scales of h; given exactly when ``sample_sfh_col`` was
        """
        self._logger.debug("Entering execute")
        # A cached plan may be executed with a larger A than its sample: check the capacity against this call's rows.
        check_streaming_signal_capacity(self.streaming_signal_capacity, a_tensor)
        if (h_tensor is None) != (self.h_desc is None) or (sfh_col_tensor is None) != (self.sfh_col_desc is None):
            raise ValueError("h_tensor / sfh_col_tensor presence must match sample_h / sample_sfh_col at construction")
        if (d_col_tensor is None) != (self.d_col_desc is None):
            raise ValueError("d_col_tensor presence must match sample_d_col at construction")
        if h_tensor is not None or self.glu_layout == "gate_then_up":
            if self.weight_mode == MoEWeightMode.DISCRETE:
                n_weight = self.b_shape[0]
            else:
                if b_tensor is None:
                    raise ValueError("b_tensor is required for dense weights")
                n_weight = b_nkl(b_tensor, self.b_major)[0]
            # Dynamic plans can change N. The h column scales use complete 128-column groups in both layouts.
            if n_weight % 128 or c_tensor.shape[1] % 256:
                feature = "h" if h_tensor is not None else "gate_then_up dGLU"
                raise ValueError(f"{feature} requires each gate/up half to be divisible by 128; padding is not implicit")
            if h_tensor is not None:
                if c_tensor.shape[1] != 2 * n_weight:
                    raise ValueError(f"h requires C width to be twice the weight N, got {c_tensor.shape[1]} and N={n_weight}")
                self._check_h_buffers(a_tensor, c_tensor, h_tensor, sfh_col_tensor)
        current_stream = self._get_default_stream(current_stream)

        if a_tensor.shape[0] == 0:
            self._logger.debug("execute: valid_m is zero, skipping kernel execution")
            return
        self._runtime_error_if(
            self._compiled_kernel is None,
            "Kernel not compiled; call compile() first",
        )

        self._logger.debug("Executing grouped GEMM dGLU kernel")
        if self._has_dbias:
            self._value_error_if(
                dbias_tensor is None,
                "dbias_tensor is required when GroupedGemmDgluSm100 is configured with sample_dbias",
            )
        if self.streaming_workspace_bytes is not None:
            check_streaming_signal_workspace(workspace, self.streaming_workspace_bytes, a_tensor, "streaming_signal_capacity")
        nbytes = self.scratch_workspace_bytes()
        ws_view = Workspace(workspace, nbytes, type(self).__name__, device=self.a_desc.device.index).take(nbytes, "uint8")
        validate_workspace_aliases(
            ws_view.data_ptr(),
            nbytes,
            a_tensor=a_tensor,
            c_tensor=c_tensor,
            d_row_tensor=d_row_tensor,
            d_col_tensor=d_col_tensor,
            sfa_tensor=sfa_tensor,
            padded_offsets=padded_offsets,
            alpha_tensor=alpha_tensor,
            beta_tensor=beta_tensor,
            prob_tensor=prob_tensor,
            dprob_tensor=dprob_tensor,
            b_tensor=b_tensor,
            sfb_tensor=sfb_tensor,
            b_ptrs=b_ptrs,
            sfb_ptrs=sfb_ptrs,
            dbias_tensor=dbias_tensor,
            sfd_row_tensor=sfd_row_tensor,
            sfd_col_tensor=sfd_col_tensor,
            amax_tensor=amax_tensor,
            norm_const_tensor=norm_const_tensor,
            h_tensor=h_tensor,
            sfh_col_tensor=sfh_col_tensor,
        )

        if self.weight_mode == MoEWeightMode.DENSE:
            self._compiled_kernel(
                a_tensor=a_tensor,
                b_tensor=b_tensor,
                c_tensor=c_tensor,
                d_row_tensor=d_row_tensor,
                d_col_tensor=d_col_tensor,
                sfa_tensor=sfa_tensor,
                sfb_tensor=sfb_tensor,
                sfd_row_tensor=sfd_row_tensor,
                sfd_col_tensor=sfd_col_tensor,
                amax_tensor=amax_tensor,
                norm_const_tensor=norm_const_tensor,
                padded_offsets=padded_offsets,
                alpha_tensor=alpha_tensor,
                beta_tensor=beta_tensor,
                prob_tensor=prob_tensor,
                dprob_tensor=dprob_tensor,
                dbias_tensor=dbias_tensor,
                workspace_ptr=ws_view.data_ptr(),
                stream=current_stream,
                h_tensor=h_tensor,
                sfh_col_tensor=sfh_col_tensor,
            )
        else:
            self._record_pointer_stream(b_ptrs, current_stream)
            self._record_pointer_stream(sfb_ptrs, current_stream)
            self._compiled_kernel(
                a_tensor=a_tensor,
                b_ptrs_device=b_ptrs,
                sfb_ptrs_device=sfb_ptrs,
                c_tensor=c_tensor,
                d_row_tensor=d_row_tensor,
                d_col_tensor=d_col_tensor,
                sfa_tensor=sfa_tensor,
                sfd_row_tensor=sfd_row_tensor,
                sfd_col_tensor=sfd_col_tensor,
                amax_tensor=amax_tensor,
                norm_const_tensor=norm_const_tensor,
                padded_offsets=padded_offsets,
                alpha_tensor=alpha_tensor,
                beta_tensor=beta_tensor,
                prob_tensor=prob_tensor,
                dprob_tensor=dprob_tensor,
                dbias_tensor=dbias_tensor,
                workspace_ptr=ws_view.data_ptr(),
                stream=current_stream,
                h_tensor=h_tensor,
                sfh_col_tensor=sfh_col_tensor,
            )

        self._logger.debug("Execute completed")


__all__ = ["GroupedGemmDgluBlockScaledAPI"]
