# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""
Unified API for Grouped GEMM GLU Forward Kernel (SM100+)

This module provides a single API class that supports both contiguous (dense)
and discrete weight modes for block-scaled grouped GEMM with GLU activation
(SwiGLU / GeGLU) in MoE (Mixture of Experts) workloads.

Dense mode
    All expert weights are packed contiguously in a 3-D tensor (N, K, L).
    Callers supply ``sample_b`` and ``sample_sfb``.

Discrete mode
    Each expert has its own memory allocation.  Callers supply
    ``num_experts``, ``b_shape``, ``b_dtype``, and per-expert pointer arrays
    at execution time.
"""

from __future__ import annotations


from ..glu_layout import validate_glu_layout
from .moe_blockscaled_grouped_gemm_glu_bias import BlockScaledMoEGroupedGemmGluBiasKernel
from ..backend_utils import kernel_stream, on_operand_device, operand_device_index, operand_device_scope, rubin_single_group_offsets_kwarg
from ..canonical import (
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
from ..moe_utils import MoEWeightMode
from ..moe_kernel_helpers import check_streaming_signal_capacity, check_streaming_signal_workspace, streaming_signal_workspace_offsets
from ..backend_utils import reject_rubin_streaming_options, streaming_kernel_options, streaming_needs_static_shapes
from ..scheduler_counter import validate_scheduler_counter
from cuda.bindings import driver as cuda
import math
import os
from typing import Literal, Tuple, Optional

import cutlass
import cutlass.cute as cute
from cutlass.cute.nvgpu import OperandMajorMode
from cutlass.cute.runtime import from_dlpack, make_fake_stream

from cudnn.datatypes import _convert_to_cutlass_data_type
from cudnn.cpp_launcher import launch, scratch
from cudnn.api_base import APIBase, ceil_div, is_power_of_2


def _get_rubin_kernel():
    from .moe_blockscaled_grouped_gemm_glu_rubin import (
        BlockScaledMoEGroupedGemmGluKernel as RubinBlockScaledMoEGroupedGemmGluKernel,
    )

    return RubinBlockScaledMoEGroupedGemmGluKernel


_GEGGLU_ALPHA_DEFAULT = 1.702
_GLU_CLAMP_MAX_DEFAULT = 7.0
_GLU_CLAMP_MIN_DEFAULT = -7.0


class GroupedGemmGluBlockScaledAPI(APIBase):
    """Unified API for grouped GEMM GLU forward operation on SM100+ GPUs.

    This kernel performs block-scaled grouped GEMM with GLU activation
    (SwiGLU or GeGLU), designed for MoE workloads.  It supports both dense
    (contiguous) and discrete (per-expert pointer) weight layouts through
    the ``BlockScaledMoEGroupedGemmGluBiasKernel``.

    Weight mode is auto-detected from the constructor arguments:

    - **Dense**: provide ``sample_b`` and ``sample_sfb``.
    - **Discrete**: provide ``num_experts``, ``b_shape``, and ``b_dtype``.

    Example::

        # Dense mode
        api = GroupedGemmGluSm100(
            sample_a=a, sample_b=b, sample_c=c, sample_d=d,
            sample_sfa=sfa, sample_sfb=sfb,
            sample_padded_offsets=offsets, sample_alpha=alpha,
            sample_d_col=d_col,
        )

        # Discrete mode
        api = GroupedGemmGluSm100(
            sample_a=a, num_experts=8, b_shape=(n, k), b_dtype=torch.uint8,
            sample_c=c, sample_d=d, sample_sfa=sfa,
            sample_padded_offsets=offsets, sample_alpha=alpha,
            sample_d_col=d_col,
        )

        api.check_support()
        api.compile()
        api.execute(...)
    """

    def __init__(
        self,
        sample_a: torch.Tensor,
        sample_c: Optional[torch.Tensor],
        sample_d: torch.Tensor,
        sample_sfa: torch.Tensor,
        sample_padded_offsets: torch.Tensor,
        sample_alpha: torch.Tensor,
        sample_d_col: torch.Tensor,
        # Dense mode (contiguous) -- provide these. sample_bias is optional:
        sample_b: Optional[torch.Tensor] = None,
        sample_sfb: Optional[torch.Tensor] = None,
        sample_bias: Optional[torch.Tensor] = None,
        # Discrete mode -- provide these instead:
        num_experts: Optional[int] = None,
        b_shape: Optional[Tuple[int, ...]] = None,
        b_dtype: Optional[torch.dtype] = None,
        # Optional quantization output arguments
        sample_sfd_row: Optional[torch.Tensor] = None,
        sample_sfd_col: Optional[torch.Tensor] = None,
        sample_amax: Optional[torch.Tensor] = None,
        sample_norm_const: Optional[torch.Tensor] = None,
        sample_prob: Optional[torch.Tensor] = None,
        # Configuration
        acc_dtype: Optional[torch.dtype] = None,
        mma_tiler_mn: Tuple[int, int] = (256, 256),
        cluster_shape_mn: Optional[Tuple[int, int]] = None,
        sf_vec_size: int = 16,
        sf_fp8_dtype_override: Optional[Literal["e5m3"]] = None,
        vector_f32: bool = True,
        m_aligned: int = 256,
        discrete_col_sfd: bool = False,
        act_func: str = "swiglu",
        situ_beta1: float = 4.0,
        b_major: str = "k",
        use_dynamic_sched: bool = False,
        use_single_group_runtime_offsets: bool = False,
        *,
        sample_scheduler_counter: Optional[torch.Tensor] = None,
        glu_layout: str = "interleaved_32",
        streaming_signal_capacity: Optional[int] = None,
        device_layout: bool = False,
        use_pdl: bool = False,
        launch_pdl_dependents_at_entry: bool = False,
        compact_sfa_sf_warp: bool = False,
        producer_is_pdl_primary: bool = False,
    ):
        """Initialize the GroupedGemmGluSm100 API.

        :param sample_a: Sample A tensor (valid_m, k, 1)
        :param sample_c: Sample C tensor for intermediate storage; None (SM100/103) skips the C output (no C store,
            no C shared memory stages)
        :param sample_d: Sample D output tensor (valid_m, n/2, 1) after GLU
        :param sample_sfa: Sample scale factor A tensor
        :param sample_padded_offsets: End offset for each expert after padding
        :param sample_alpha: Per-group alpha scaling factors
        :param sample_d_col: Column-quantized D tensor
        :param sample_b: (Dense) Sample B tensor (n, k, l)
        :param sample_sfb: (Dense) Sample scale factor B tensor
        :param sample_bias: Optional bias tensor with shape (n, l) or (n, expert_cnt), stride (1, n).
            Dense mode supports fp16/bfloat16/float32 bias; discrete mode supports fp16/bfloat16 bias.
        :param num_experts: (Discrete) Number of experts
        :param b_shape: (Discrete) Shape of a single expert B tensor, e.g. (n, k)
        :param b_dtype: (Discrete) Data type of B tensors
        :param sample_sfd_row: Optional row scale factor for D
        :param sample_sfd_col: Optional column scale factor for D
        :param sample_amax: Optional amax tensor for quantization
        :param sample_norm_const: Optional normalization constant
        :param sample_prob: Optional probability tensor for gating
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
        :param vector_f32: Use packed f32x2 operations in the epilogue (default True)
        :param m_aligned: Alignment for group M dimension
        :param discrete_col_sfd: Generate discrete col-major scale factor tensor
        :param act_func: Activation function, one of "swiglu", "geglu", or "situglu"
        :param situ_beta1: Compile-time gate tanh scale for SiTU-GLU. The default
            ``4.0`` enables an exact sigmoid-reuse specialization.
        :param b_major: Major dimension for B tensor, one of "k" or "n"
        :param use_dynamic_sched: Enable dynamic tile scheduling for load balancing
        :param streaming_signal_capacity, device_layout, use_pdl, launch_pdl_dependents_at_entry, compact_sfa_sf_warp, producer_is_pdl_primary:
            the streaming input options of the SM100 kernel and its SM107 (Rubin) twin (dense weights,
            ``use_dynamic_sched``; compact SFA rows: MXFP8, and on SM107 also NVFP4); see
            docs/operations/moe/streaming_signal_contract.md (sections 4a and 4c). With ``streaming_signal_capacity``
            ``execute`` takes the caller-owned ``streaming_signal_workspace``.
        """
        from cudnn.tensor_adapter import detect_framework

        if sample_a is not None and detect_framework(sample_a) != "torch":
            raise ValueError(
                "GroupedGemmGluBlockScaledAPI supports torch tensors only: the block-scaled "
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

        self.canonical_a, sample_a = normalize_mx(sample_a)
        self.canonical_b, sample_b = normalize_b(sample_b)
        self.canonical_c, sample_c = normalize_mx(sample_c)
        self.canonical_d, sample_d = normalize_mx(sample_d)
        self.canonical_d_col, sample_d_col = normalize_mx(sample_d_col)
        self.canonical_prob, sample_prob = normalize_prob(sample_prob)
        self.sfa_is_flat = is_flat_sf(sample_sfa)
        self.sfb_is_flat = is_flat_sf(sample_sfb)
        self.sfd_row_is_flat = is_flat_sf(sample_sfd_row)
        self.sfd_col_is_flat = is_flat_sf(sample_sfd_col)

        # ---- Common tensor descriptors ----
        self.a_desc = layout_desc(self, sample_a, "sample_a")
        self.c_desc = layout_desc(self, sample_c, "sample_c")
        self.d_desc = layout_desc(self, sample_d, "sample_d")
        self.sfa_desc = self._make_tensor_desc(sample_sfa, name="sample_sfa")
        self.padded_offsets_desc = self._make_tensor_desc(sample_padded_offsets, name="sample_padded_offsets")
        self.alpha_desc = self._make_tensor_desc(sample_alpha, name="sample_alpha")

        self.d_col_desc = layout_desc(self, sample_d_col, "sample_d_col")
        self.bias_desc = self._make_tensor_desc(sample_bias, name="sample_bias")
        self.sfd_row_desc = self._make_tensor_desc(sample_sfd_row, name="sample_sfd_row")
        self.sfd_col_desc = self._make_tensor_desc(sample_sfd_col, name="sample_sfd_col")
        self.amax_desc = self._make_tensor_desc(sample_amax, name="sample_amax")
        self.norm_const_desc = self._unpad_tensor_to_ndim(
            self._make_tensor_desc(sample_norm_const, name="sample_norm_const"),
            1,
            "norm_const",
        )
        self.prob_desc = layout_desc(self, sample_prob, "sample_prob")

        # ---- Mode-specific state ----
        if self.weight_mode == MoEWeightMode.DENSE:
            self.b_desc = layout_desc(self, sample_b, "sample_b")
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
        self.situ_beta1 = float(situ_beta1)
        if self.act_func == "situglu":
            self._value_error_if(
                not math.isfinite(self.situ_beta1) or self.situ_beta1 <= 0.0,
                f"situ_beta1 must be finite and positive, got {self.situ_beta1}",
            )
        if self.weight_mode == MoEWeightMode.DENSE:
            self.b_major = b_major  # stored for both modes

        self.use_dynamic_sched = use_dynamic_sched
        self._value_error_if(
            use_single_group_runtime_offsets and self.expert_cnt != 1,
            "use_single_group_runtime_offsets requires exactly one expert",
        )
        self.use_single_group_runtime_offsets = use_single_group_runtime_offsets

        self._interpret_uint8_as_fp4x2 = True
        self._has_bias = self.bias_desc is not None
        self._kernel = _get_rubin_kernel() if self._is_rubin_kernel else BlockScaledMoEGroupedGemmGluBiasKernel
        self.streaming_options = streaming_kernel_options(
            streaming_signal_capacity=streaming_signal_capacity,
            device_layout=device_layout,
            use_pdl=use_pdl,
            launch_pdl_dependents_at_entry=launch_pdl_dependents_at_entry,
            compact_sfa_sf_warp=compact_sfa_sf_warp,
            producer_is_pdl_primary=producer_is_pdl_primary,
        )
        if self._is_rubin_kernel:
            reject_rubin_streaming_options(self.streaming_options, "glu")
        self.streaming_workspace_bytes = (
            None
            if streaming_signal_capacity is None
            else streaming_signal_workspace_offsets(streaming_signal_capacity=streaming_signal_capacity, num_experts=self.expert_cnt)["total_bytes"]
        )
        check_streaming_signal_capacity(streaming_signal_capacity, sample_a)
        self.streaming_signal_capacity = streaming_signal_capacity

        self.num_cluster_overlap_margin = int(os.getenv("CUDNNFE_CLUSTER_OVERLAP_MARGIN", "0"))
        self._logger.debug(f"setting num_cluster_overlap_margin: {self.num_cluster_overlap_margin}")

        validate_scheduler_counter(sample_scheduler_counter, sample_a, sample_b is not None and use_dynamic_sched)
        self.scheduler_counter_desc = layout_desc(self, sample_scheduler_counter, "scheduler_counter")
        self._workspace = None

        self._logger.debug("__init__ completed")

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
        all_none = all(x is None for x in [self.sfd_row_desc, self.sfd_col_desc, self.norm_const_desc])
        all_provided = all(x is not None for x in [self.sfd_row_desc, self.sfd_col_desc, self.norm_const_desc])
        self._value_error_if(
            not (all_none or all_provided),
            "sfd_row_desc, sfd_col_desc, and norm_const_desc must be all None or all not None",
        )
        self.generate_sfd = all_provided
        if self.discrete_col_sfd and not self.generate_sfd:
            self._logger.warning("discrete_col_sfd is True but generate_sfd is False, discrete_col_sfd will be ignored")
            self.discrete_col_sfd = False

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

        _, n_2, _one = self._tensor_shape(self.d_desc, name="sample_d")

        self._value_error_if(
            n % 64 != 0,
            f"N must be divisible by 64 for GLU (two consecutive 32-column blocks), got N={n}",
        )

        self._check_tensor_shape(self.a_desc, (tensor_m, k, 1), "A")
        if self.weight_mode == MoEWeightMode.DENSE:
            self._check_tensor_shape(self.b_desc, (n, k, l), "B")
        self._check_tensor_shape(self.c_desc, (tensor_m, n, 1), "C")
        self._check_tensor_shape(self.d_desc, (tensor_m, n // 2, 1), "D")
        self._check_tensor_shape(self.d_col_desc, (tensor_m, n // 2, 1), "D_col")
        self._check_tensor_shape(self.bias_desc, (n, l), "bias")

        rest_k = ceil_div(ceil_div(k, self.sf_vec_size), 4)
        check_sf_shape(self, self.sfa_desc, self.sfa_is_flat, (32, 4, ceil_div(tensor_m, 128), 4, rest_k, 1), "SFA")
        if self.weight_mode == MoEWeightMode.DENSE:
            check_sf_shape(self, self.sfb_desc, self.sfb_is_flat, (32, 4, ceil_div(n, 128), 4, rest_k, l), "SFB")

        rest_n2 = ceil_div(ceil_div(n // 2, self.sf_vec_size), 4)
        check_sf_shape(
            self,
            self.sfd_row_desc,
            self.sfd_row_is_flat,
            (32, 4, ceil_div(tensor_m, 128), 4, rest_n2, 1),
            "SFD_row",
        )
        rest_m = ceil_div(ceil_div(tensor_m, self.sf_vec_size), 4)
        check_sf_shape(self, self.sfd_col_desc, self.sfd_col_is_flat, (32, 4, ceil_div(n // 2, 128), 4, rest_m, 1), "SFD_col")

        self._check_tensor_shape(self.alpha_desc, (self.expert_cnt,), "alpha")
        self._check_tensor_shape(self.prob_desc, (tensor_m, 1, 1), "prob")
        if self.canonical_prob:
            self._check_tensor_stride(self.prob_desc, stride=[(1, tensor_m, tensor_m)], extra_error_msg="prob must be contiguous")
        self._check_tensor_shape(self.amax_desc, (self.expert_cnt, 1), "amax")
        self._check_tensor_shape(self.norm_const_desc, (1,), "norm_const")
        self._check_tensor_shape(self.padded_offsets_desc, (self.expert_cnt,), "padded_offsets")

        # Strides
        _ = self._check_tensor_stride(
            self.a_desc,
            stride=[(k, 1, tensor_m * k)],
            extra_error_msg="A must have k-major layout",
        )
        if self.weight_mode == MoEWeightMode.DENSE:
            _ = self._check_tensor_stride(
                self.b_desc,
                stride=[(k, 1, n * k)],
                extra_error_msg="B must have k-major layout",
            )
        _ = self._check_tensor_stride(
            self.c_desc,
            stride=[(n, 1, tensor_m * n)],
            extra_error_msg="C must have n-major layout",
        )
        _ = self._check_tensor_stride(
            self.d_desc,
            stride=[(n_2, 1, tensor_m * n_2)],
            extra_error_msg="D must have n-major layout",
        )
        _ = self._check_tensor_stride(
            self.d_col_desc,
            stride=[(n_2, 1, tensor_m * n_2)],
            extra_error_msg="D_col must have n-major layout",
        )
        _ = self._check_tensor_stride(
            self.bias_desc,
            stride=[(1, n)],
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
            self._check_dtype(
                self.bias_desc,
                dtype=[torch.bfloat16, torch.float16, torch.float32],
                name="bias",
                extra_error_msg="bias must be fp16, bfloat16, or float32",
            )
        else:
            self._value_error_if(
                self.b_dtype != self.ab_dtype,
                f"b_dtype ({self.b_dtype}) must match A dtype ({self.ab_dtype})",
            )
            self._check_dtype(
                self.bias_desc,
                dtype=[torch.bfloat16, torch.float16],
                name="bias",
                extra_error_msg="bias must be fp16 or bfloat16 in discrete mode",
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
        self.c_dtype = self._check_dtype(
            self.c_desc,
            dtype=[
                torch.float32,
                torch.float16,
                torch.bfloat16,
                torch.float8_e4m3fn,
                torch.float8_e5m2,
                torch.float4_e2m1fn_x2,
            ],
            name="C",
        )

        if self._is_fp4x2(self.ab_dtype):
            self.d_dtype = self._check_dtype(
                self.d_desc,
                dtype=[torch.float16, torch.bfloat16, torch.float32],
                name="D",
                extra_error_msg="D must be fp16, bf16, or float32 when ab_dtype is fp4",
            )
        else:
            self.d_dtype = self._check_dtype(
                self.d_desc,
                dtype=[
                    torch.float16,
                    torch.bfloat16,
                    torch.float8_e4m3fn,
                    torch.float8_e5m2,
                    torch.float4_e2m1fn_x2,
                ],
                name="D",
            )
        self._check_dtype(
            self.d_col_desc,
            dtype=self.d_dtype,
            name="D_col",
            extra_error_msg="D_col must have the same dtype as D",
        )

        self._not_implemented_error_if(
            self.bias_desc is None and self._is_fp4x2(self.ab_dtype) and self.sf_vec_size == 16 and self.d_dtype == torch.float32,
            "Invalid configuration: fp4 ab_dtype, sf_vec_size 16, d_dtype float32 is not supported. " "Please use sf_vec_size 32 or d_dtype bf16 instead",
        )

        # ---- Activation function validation (both modes) ----
        self._value_error_if(
            self.act_func not in ["swiglu", "geglu", "situglu"],
            f"act_func must be 'swiglu', 'geglu', or 'situglu', got {self.act_func}",
        )
        self._not_implemented_error_if(
            self._is_rubin_kernel and self.act_func == "situglu",
            "Rubin grouped GEMM GLU does not support situglu",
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
        supported_tile_n = (128, 256) if self.weight_mode == MoEWeightMode.DENSE and not self._is_rubin_kernel else (256,)
        self._value_error_if(
            self.mma_tiler_mn[1] not in supported_tile_n,
            f"MMA tiler N must be in {supported_tile_n}, got {self.mma_tiler_mn[1]}",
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
                and check_contiguous_16B_alignment(self.d_dtype, self.d_desc.stride_order, (tensor_m, n_2, 1))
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
            (self._is_fp8(self.ab_dtype)) and (self.mma_tiler_mn[1] == 128) and (self._is_fp8(self.d_dtype)),
            "Invalid configuration: fp8 ab_dtype with mma_tiler_mn[1] == 128 and fp8 d_dtype is not supported. " "Please use mma_tiler_mn[1] == 256 instead",
        )
        self._not_implemented_error_if(
            self._is_fp4x2(self.ab_dtype) and (self.c_dtype not in [None, torch.float16, torch.bfloat16]),
            f"Invalid configuration: for fp4 ab_dtype, c_dtype must be float16 or bfloat16, got {self.c_dtype}",
        )
        self._not_implemented_error_if(self._has_bias and self.mma_tiler_mn[1] != 256, "Bias fusion currently requires mma_tiler_mn[1] == 256")
        self._not_implemented_error_if(self.c_desc is None and self._is_rubin_kernel, "sample_c=None (no C output) requires SM100/103")
        # The Rubin GLU's compact MXFP8 SFA runs a 128-deep K tile in boxes of 4 K tiles and needs 6 A/B stages; with the
        # SFD outputs the MXFP8 recipe writes, a 16-bit D's epilogue stages leave fewer (an FP8 D leaves enough).
        self._value_error_if(
            self._is_rubin_kernel
            and self.streaming_options.get("compact_sfa_sf_warp")
            and self.generate_sfd
            and self.sf_vec_size == 32
            and self.d_dtype in (torch.bfloat16, torch.float16),
            "compact_sfa_sf_warp: on SM107 the MXFP8 GLU takes compact SFA rows only with an FP8 D (E4M3 or E5M2); " f"got {self.d_dtype}",
        )

        # ---- SM100+ check ----
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available")
        device = torch.cuda.current_device()
        from cudnn.tensor_adapter import has_tcgen05

        major, minor = torch.cuda.get_device_capability(device)
        compute_capability = major * 10 + minor
        if not has_tcgen05(major):
            raise RuntimeError(
                f"GroupedGemmGlu requires SM100+ compute capability with tcgen05 (not cc 12.x), " f"but found SM{compute_capability} on device {device}"
            )

        if self.glu_layout == "gate_then_up":
            is_mxfp8 = self.ab_dtype == torch.float8_e4m3fn and self.sfa_desc.dtype == torch.float8_e8m0fnu and self.sf_vec_size == 32
            is_nvfp4 = self._is_fp4x2(self.ab_dtype) and self.sfa_desc.dtype == torch.float8_e4m3fn and self.sf_vec_size == 16
            self._not_implemented_error_if(
                compute_capability not in (100, 103, 107) or not (is_mxfp8 or is_nvfp4),
                "gate_then_up GLU requires MXFP8 E4M3/E8M0 or NVFP4 E2M1/E4M3 on SM100/103/107",
            )
            self._not_implemented_error_if(
                compute_capability == 107 and self.act_func != "swiglu",
                "gate_then_up GLU on SM107 currently supports swiglu only",
            )
            self._not_implemented_error_if(n % 256 != 0 or self.mma_tiler_mn[1] != 256, "gate_then_up GLU requires N divisible by 256 and tile_N=256")
            self._not_implemented_error_if(self.b_major != "k", "gate_then_up GLU requires K-major weights")
            self._not_implemented_error_if(
                self.c_dtype not in (None, torch.bfloat16) or self.d_dtype != (torch.float8_e4m3fn if is_mxfp8 else torch.bfloat16),
                "gate_then_up GLU requires BF16 saved C, E4M3 D for MXFP8, and BF16 D for NVFP4",
            )
        self._is_supported = True
        self._logger.debug("check_support completed successfully")
        return True

    def _kernel_instance(self):
        """The unified kernel for this configuration; its constructor checks the kernel options."""
        return self._kernel(
            sf_vec_size=self.sf_vec_size,
            acc_dtype=_convert_to_cutlass_data_type(self.acc_dtype),
            use_2cta_instrs=self.use_2cta_instrs,
            mma_tiler_mn=self.mma_tiler_mn,
            cluster_shape_mn=self.cluster_shape_mn,
            vectorized_f32=self.vector_f32,
            generate_sfd=self.generate_sfd,
            discrete_col_sfd=self.discrete_col_sfd,
            expert_cnt=self.expert_cnt,
            weight_mode=self.weight_mode,
            act_func=self.act_func,
            enable_bias=self._has_bias,
            use_dynamic_sched=self.use_dynamic_sched,
            glu_layout=self.glu_layout,
            **({"situ_beta1": self.situ_beta1} if not self._is_rubin_kernel else {}),
            **self.streaming_options,
            **rubin_single_group_offsets_kwarg(self._is_rubin_kernel, self.use_single_group_runtime_offsets),
            # Only the Rubin kernel accepts sf_fp8_dtype_override, and check_support
            # rejects "e5m3" unless _is_rubin_kernel -- the same flag that selected
            # self._kernel. The kernel maps the string to FloatNV8E5M3FNU itself, so
            # that internal-only type is never named outside the Rubin module.
            **({"sf_fp8_dtype_override": self.sf_fp8_dtype_override} if self.sf_fp8_dtype_override == "e5m3" else {}),
        )

    # --------------------------------------------------------------------- #
    #  compile
    # --------------------------------------------------------------------- #

    @on_operand_device
    def compile(self) -> None:
        """Compile the kernel."""
        import torch

        self._logger.debug("Entering compile")
        self._ensure_support_checked()
        if self._compiled_kernel is not None:
            self._logger.debug("Kernel already compiled; skipping recompilation")
            return
        if self.a_desc.shape[0] == 0:
            self._logger.debug("sample valid_m is zero, skipping kernel compilation")
            return

        gemm_glu = self._kernel_instance()

        hardware_info = cutlass.utils.HardwareInfo()
        max_active_clusters = hardware_info.get_max_active_clusters(self.cluster_shape_mn[0] * self.cluster_shape_mn[1])
        max_active_clusters -= self.num_cluster_overlap_margin
        self._value_error_if(
            max_active_clusters <= 0,
            "max_active_clusters must be > 0 after applying overlap margin; reduce CUDNNFE_CLUSTER_OVERLAP_MARGIN",
        )
        fake_stream = make_fake_stream(use_tvm_ffi_env_stream=False)

        # ---- Allocate workspace ----
        workspace_bytes = gemm_glu.get_workspace_bytes()
        self._workspace = torch.empty(max(workspace_bytes, 1), dtype=torch.uint8, device="cuda")

        if self.weight_mode == MoEWeightMode.DENSE:
            self._compile_dense(gemm_glu, max_active_clusters, fake_stream)
        else:
            self._compile_discrete(gemm_glu, max_active_clusters, fake_stream)

        self._logger.debug("Kernel compiled successfully")

    # -- Dense compile path ------------------------------------------------- #

    def _compile_dense(self, gemm_glu, max_active_clusters, fake_stream) -> None:
        """Compile for dense (contiguous) weight mode."""
        # The streaming options check N or K at build time (signal capacity, compact SFA rows).
        use_full_dynamic = os.environ.get("CUDNN_FE_GROUPED_GEMM_DYNAMIC_MNKL", "1") != "0" and not streaming_needs_static_shapes(self.streaming_options)

        fake_workspace_ptr = cute.runtime.nullptr(
            dtype=cutlass.Uint8,
            assumed_align=128,
        )

        if not use_full_dynamic:
            valid_m = cute.sym_int(divisibility=256)

            a_cute_fake = self._make_fake_cute_compact_tensor(
                dtype=self.a_desc.dtype,
                shape=(valid_m, *self.a_desc.shape[1:]),
                stride_order=self.a_desc.stride_order,
            )
            b_cute_fake = self._make_fake_cute_tensor_from_desc(self.b_desc, assumed_align=16)
            c_cute_fake = None
            if self.c_desc is not None:
                c_cute_fake = self._make_fake_cute_compact_tensor(
                    dtype=self.c_desc.dtype,
                    shape=(valid_m, *self.c_desc.shape[1:]),
                    stride_order=self.c_desc.stride_order,
                )
            d_cute_fake = self._make_fake_cute_compact_tensor(
                dtype=self.d_desc.dtype,
                shape=(valid_m, *self.d_desc.shape[1:]),
                stride_order=self.d_desc.stride_order,
            )
            d_col_cute_fake = self._make_fake_cute_compact_tensor(
                dtype=self.d_col_desc.dtype,
                shape=(valid_m, *self.d_col_desc.shape[1:]),
                stride_order=self.d_col_desc.stride_order,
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

            prob_cute_fake = None
            if self.prob_desc is not None:
                prob_cute_fake = self._make_fake_cute_compact_tensor(
                    dtype=self.prob_desc.dtype,
                    shape=(valid_m, 1, 1),
                    stride_order=self.prob_desc.stride_order,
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
            bias_cute_fake = self._make_fake_cute_tensor_from_desc(self.bias_desc, assumed_align=16)
        else:
            valid_m = cute.sym_int(divisibility=256)
            n_sym = cute.sym_int(divisibility=256 if self.glu_layout == "gate_then_up" else 1)
            n_2_sym = cute.sym_int(divisibility=128 if self.glu_layout == "gate_then_up" else 1)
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
            c_cute_fake = None
            if self.c_desc is not None:
                c_cute_fake = self._make_fake_cute_compact_tensor(
                    dtype=self.c_desc.dtype,
                    shape=(valid_m, n_sym if self.glu_layout == "gate_then_up" else n_2_sym, 1),
                    stride_order=self.c_desc.stride_order,
                    dynamic_mode=self.c_desc.stride_order[0],
                    divisibility=8 if self._is_f16(self.c_desc.dtype) else 16,
                )
            d_cute_fake = self._make_fake_cute_compact_tensor(
                dtype=self.d_desc.dtype,
                shape=(valid_m, n_2_sym, 1),
                stride_order=self.d_desc.stride_order,
                dynamic_mode=self.d_desc.stride_order[0],
                divisibility=8 if self._is_f16(self.d_desc.dtype) else 16,
            )
            d_col_cute_fake = self._make_fake_cute_compact_tensor(
                dtype=self.d_col_desc.dtype,
                shape=(valid_m, n_2_sym, 1),
                stride_order=self.d_col_desc.stride_order,
                dynamic_mode=self.d_col_desc.stride_order[0],
                divisibility=8 if self._is_f16(self.d_col_desc.dtype) else 16,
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

            prob_cute_fake = None
            if self.prob_desc is not None:
                prob_cute_fake = self._make_fake_cute_tensor(
                    dtype=self.prob_desc.dtype,
                    shape=(valid_m, *self.prob_desc.shape[1:]),
                    stride=self.prob_desc.stride,
                )

            sfd_row_fake = None
            sfd_col_fake = None
            if self.sfd_row_desc is not None:
                rest_n2 = cute.sym_int()
                stride_sfd_rest_n2 = cute.sym_int(divisibility=32 * 4 * 4)
                stride_sfd_rest_tensor_m_128 = cute.sym_int(divisibility=32 * 4 * 4)
                if self.sfd_row_is_flat:
                    sfd_row_fake = make_flat_sf_fake(self, self.sfd_row_desc)
                else:
                    sfd_row_fake = self._make_fake_cute_tensor(
                        dtype=self.sfd_row_desc.dtype,
                        shape=(32, 4, tensor_m_128, 4, rest_n2, 1),
                        stride=(16, 4, stride_sfd_rest_n2, 1, 512, stride_sfd_rest_tensor_m_128),
                    )
            if self.sfd_col_desc is not None:
                tensor_n2_128 = cute.sym_int()
                rest_m_dyn = cute.sym_int()
                stride_sfd_rest_m = cute.sym_int(divisibility=32 * 4 * 4)
                stride_sfd_n2 = cute.sym_int(divisibility=32 * 4 * 4)
                if self.sfd_col_is_flat:
                    sfd_col_fake = make_flat_sf_fake(self, self.sfd_col_desc)
                else:
                    sfd_col_fake = self._make_fake_cute_tensor(
                        dtype=self.sfd_col_desc.dtype,
                        shape=(32, 4, tensor_n2_128, 4, rest_m_dyn, 1),
                        stride=(16, 4, stride_sfd_rest_m, 1, 512, stride_sfd_n2),
                    )
            bias_cute_fake = None
            if self.bias_desc is not None:
                bias_cute_fake = self._make_fake_cute_tensor(
                    dtype=self.bias_desc.dtype,
                    shape=(n_sym, l_sym),
                    stride=(1, n_sym),
                )

        # Compile with keyword args (dense mode uses the unified __call__ positional order).
        # Activation offset, alpha, and clamp bounds are runtime scalars on both architectures.
        compile_kwargs = dict(
            a=canonical_mx_fake(a_cute_fake, self.canonical_a),
            b=canonical_b_fake(b_cute_fake, self.canonical_b),
            sfb=sfb_cute_fake,
            n=cutlass.Int32(0),
            k=cutlass.Int32(0),
            b_stride_size=cutlass.Int64(0),
            b_major_mode=OperandMajorMode.K,
            workspace_ptr=fake_workspace_ptr,
            c=canonical_mx_fake(c_cute_fake, self.canonical_c),
            d=canonical_mx_fake(d_cute_fake, self.canonical_d),
            d_col=canonical_mx_fake(d_col_cute_fake, self.canonical_d_col),
            sfa=sfa_cute_fake,
            sfd_row_tensor=sfd_row_fake,
            sfd_col_tensor=sfd_col_fake,
            amax_tensor=self._make_fake_cute_tensor_from_desc(self.amax_desc, assumed_align=16),
            norm_const_tensor=self._make_fake_cute_tensor_from_desc(self.norm_const_desc, assumed_align=16),
            # device_layout: padded_offsets is the view layout[1:], 4-byte aligned.
            padded_offsets=self._make_fake_cute_tensor_from_desc(
                self.padded_offsets_desc, assumed_align=4 if self.streaming_options.get("device_layout") else 16
            ),
            alpha=self._make_fake_cute_tensor_from_desc(self.alpha_desc, assumed_align=16),
            prob=canonical_prob_fake(prob_cute_fake, self.canonical_prob),
            bias=bias_cute_fake,
            max_active_clusters=max_active_clusters,
            stream=fake_stream,
            epilogue_op=lambda x: x,
            linear_offset=cutlass.Float32(0.0),
            geglu_alpha=cutlass.Float32(_GEGGLU_ALPHA_DEFAULT),
            glu_clamp_max=cutlass.Float32(_GLU_CLAMP_MAX_DEFAULT),
            glu_clamp_min=cutlass.Float32(_GLU_CLAMP_MIN_DEFAULT),
            scheduler_counter=self._make_fake_cute_tensor_from_desc(self.scheduler_counter_desc, assumed_align=4),
            options="--enable-tvm-ffi",
        )
        if not self._is_rubin_kernel:
            compile_kwargs.update(
                {
                    "situ_beta1": cutlass.Float32(4.0),
                    "situ_beta2": cutlass.Float32(25.0),
                }
            )
        _compiled_kernel = cute.compile(gemm_glu, **compile_kwargs)

        # Cache workspace pointer for the tensor_api closure
        cached_workspace_ptr = from_dlpack(self._workspace, assumed_align=128).iterator

        def tensor_api(
            a_tensor: torch.Tensor,
            b_tensor: torch.Tensor,
            c_tensor: Optional[torch.Tensor],
            d_tensor: torch.Tensor,
            d_col_tensor: Optional[torch.Tensor],
            sfa_tensor: torch.Tensor,
            sfb_tensor: torch.Tensor,
            sfd_row_tensor: Optional[torch.Tensor],
            sfd_col_tensor: Optional[torch.Tensor],
            amax_tensor: Optional[torch.Tensor],
            norm_const_tensor: Optional[torch.Tensor],
            padded_offsets: torch.Tensor,
            alpha_tensor: torch.Tensor,
            prob_tensor: Optional[torch.Tensor],
            bias_tensor: Optional[torch.Tensor],
            stream: cuda.CUstream,
            linear_offset: float = 0.0,
            geglu_alpha: float = 1.702,
            glu_clamp_max: float = 7.0,
            glu_clamp_min: float = -7.0,
            situ_beta1: float = 4.0,
            situ_beta2: float = 25.0,
            scheduler_counter_tensor: Optional[torch.Tensor] = None,
            streaming_signal_workspace: Optional[torch.Tensor] = None,
        ) -> None:
            if streaming_signal_workspace is None:
                scratch(self._workspace)
                workspace_ptr = cached_workspace_ptr
            else:
                workspace_ptr = from_dlpack(streaming_signal_workspace, assumed_align=128).iterator
            norm_const_tensor = self._unpad_tensor_to_ndim(norm_const_tensor, 1, "norm_const")
            kernel_args = (
                a_tensor,
                b_tensor,
                sfb_tensor,
                0,
                0,
                0,
                workspace_ptr,
                c_tensor,
                d_tensor,
                d_col_tensor,
                sfa_tensor,
                sfd_row_tensor,
                sfd_col_tensor,
                amax_tensor,
                norm_const_tensor,
                padded_offsets,
                alpha_tensor,
                prob_tensor,
                bias_tensor,
                kernel_stream(stream),
                linear_offset,
                geglu_alpha,
                glu_clamp_max,
                glu_clamp_min,
            )
            if self._is_rubin_kernel:
                launch(_compiled_kernel, *kernel_args, scheduler_counter_tensor)
            else:
                launch(
                    _compiled_kernel,
                    *kernel_args,
                    situ_beta1,
                    situ_beta2,
                    scheduler_counter_tensor,
                )

        self._compiled_kernel = tensor_api

    # -- Discrete compile path ---------------------------------------------- #

    def _compile_discrete(self, gemm_glu, max_active_clusters, fake_stream) -> None:
        """Compile for discrete (per-expert pointer) weight mode."""
        import torch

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
        a_tensor = self._make_fake_cute_compact_tensor(
            dtype=self.a_desc.dtype,
            shape=(valid_m, *self.a_desc.shape[1:]),
            stride_order=self.a_desc.stride_order,
            assumed_align=align,
        )
        c_tensor = None
        if self.c_desc is not None:
            c_tensor = self._make_fake_cute_compact_tensor(
                dtype=self.c_desc.dtype,
                shape=(valid_m, *self.c_desc.shape[1:]),
                stride_order=self.c_desc.stride_order,
            )
        d_tensor = self._make_fake_cute_compact_tensor(
            dtype=self.d_desc.dtype,
            shape=(valid_m, *self.d_desc.shape[1:]),
            stride_order=self.d_desc.stride_order,
        )
        d_col_tensor = self._make_fake_cute_compact_tensor(
            dtype=self.d_col_desc.dtype,
            shape=(valid_m, *self.d_col_desc.shape[1:]),
            stride_order=self.d_col_desc.stride_order,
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
        prob_tensor = None
        if self.prob_desc is not None:
            prob_tensor = self._make_fake_cute_tensor(
                dtype=self.prob_desc.dtype,
                shape=(valid_m, *self.prob_desc.shape[1:]),
                stride=self.prob_desc.stride,
                assumed_align=16,
            )
        bias_tensor = self._make_fake_cute_tensor_from_desc(self.bias_desc, assumed_align=16)

        # Compile-time pointer placeholders
        b_ptrs_placeholder = torch.empty((self.expert_cnt,), dtype=torch.int64, device="cuda")
        sfb_ptrs_placeholder = torch.empty((self.expert_cnt,), dtype=torch.int64, device="cuda")
        b_ptrs_cute = from_dlpack(b_ptrs_placeholder, assumed_align=8).iterator
        sfb_ptrs_cute = from_dlpack(sfb_ptrs_placeholder, assumed_align=8).iterator

        workspace_ptr_cute = from_dlpack(self._workspace, assumed_align=128).iterator

        # Activation offset, alpha, and clamp bounds are runtime scalars on both architectures.
        self._logger.debug("Compiling discrete grouped GEMM GLU kernel")
        discrete_compile_args = (
            gemm_glu,
            canonical_mx_fake(a_tensor, self.canonical_a),
            b_ptrs_cute,
            sfb_ptrs_cute,
            cutlass.Int32(n),
            cutlass.Int32(k),
            cutlass.Int64(b_stride_size),
            b_major_mode,
            workspace_ptr_cute,
            canonical_mx_fake(c_tensor, self.canonical_c),
            canonical_mx_fake(d_tensor, self.canonical_d),
            canonical_mx_fake(d_col_tensor, self.canonical_d_col),
            sfa_tensor,
            sfd_row_tensor,
            sfd_col_tensor,
            amax_tensor,
            norm_const_tensor_cute,
            padded_offsets_tensor,
            alpha_tensor,
            canonical_prob_fake(prob_tensor, self.canonical_prob),
            bias_tensor,
            max_active_clusters,
            fake_stream,
            lambda x: x,  # epilogue_op (Constexpr, baked in)
            cutlass.Float32(0.0),
            cutlass.Float32(_GEGGLU_ALPHA_DEFAULT),
            cutlass.Float32(_GLU_CLAMP_MAX_DEFAULT),
            cutlass.Float32(_GLU_CLAMP_MIN_DEFAULT),
        )
        if self._is_rubin_kernel:
            _compiled_kernel = cute.compile(*discrete_compile_args, options="--enable-tvm-ffi")
        else:
            _compiled_kernel = cute.compile(
                *discrete_compile_args,
                cutlass.Float32(4.0),
                cutlass.Float32(25.0),
                options="--enable-tvm-ffi",
            )

        self._n = n
        self._k = k
        self._b_stride_size = b_stride_size

        # Cache constant values for execute() closure
        cached_workspace_ptr = from_dlpack(self._workspace, assumed_align=128).iterator
        cached_n = cutlass.Int32(self._n)
        cached_k = cutlass.Int32(self._k)
        cached_b_stride = cutlass.Int64(self._b_stride_size)

        def tensor_api(
            a_tensor: torch.Tensor,
            b_ptrs_device: torch.Tensor,
            sfb_ptrs_device: torch.Tensor,
            c_tensor: Optional[torch.Tensor],
            d_tensor: torch.Tensor,
            d_col_tensor: Optional[torch.Tensor],
            sfa_tensor: torch.Tensor,
            sfd_row_tensor: Optional[torch.Tensor],
            sfd_col_tensor: Optional[torch.Tensor],
            amax_tensor: Optional[torch.Tensor],
            norm_const_tensor: Optional[torch.Tensor],
            padded_offsets: torch.Tensor,
            alpha_tensor: torch.Tensor,
            prob_tensor: Optional[torch.Tensor],
            bias_tensor: Optional[torch.Tensor],
            stream: cuda.CUstream,
            linear_offset: float = 0.0,
            geglu_alpha: float = 1.702,
            glu_clamp_max: float = 7.0,
            glu_clamp_min: float = -7.0,
            situ_beta1: float = 4.0,
            situ_beta2: float = 25.0,
        ) -> None:
            scratch(self._workspace)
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
                cached_workspace_ptr,
                c_tensor,
                d_tensor,
                d_col_tensor,
                sfa_tensor,
                sfd_row_tensor,
                sfd_col_tensor,
                amax_tensor,
                norm_const_tensor,
                padded_offsets,
                alpha_tensor,
                prob_tensor,
                bias_tensor,
                kernel_stream(stream),
                linear_offset,
                geglu_alpha,
                glu_clamp_max,
                glu_clamp_min,
            )
            if self._is_rubin_kernel:
                launch(_compiled_kernel, *kernel_args)
            else:
                launch(
                    _compiled_kernel,
                    *kernel_args,
                    situ_beta1,
                    situ_beta2,
                )

        self._compiled_kernel = tensor_api

    # --------------------------------------------------------------------- #
    #  execute
    # --------------------------------------------------------------------- #

    @on_operand_device
    def execute(
        self,
        a_tensor: torch.Tensor,
        c_tensor: Optional[torch.Tensor],
        d_tensor: torch.Tensor,
        sfa_tensor: torch.Tensor,
        padded_offsets: torch.Tensor,
        alpha_tensor: torch.Tensor,
        # Dense mode:
        b_tensor: Optional[torch.Tensor] = None,
        sfb_tensor: Optional[torch.Tensor] = None,
        bias_tensor: Optional[torch.Tensor] = None,
        # Discrete mode:
        b_ptrs: Optional[torch.Tensor] = None,
        sfb_ptrs: Optional[torch.Tensor] = None,
        # Optional:
        d_col_tensor: Optional[torch.Tensor] = None,
        sfd_row_tensor: Optional[torch.Tensor] = None,
        sfd_col_tensor: Optional[torch.Tensor] = None,
        amax_tensor: Optional[torch.Tensor] = None,
        norm_const_tensor: Optional[torch.Tensor] = None,
        prob_tensor: Optional[torch.Tensor] = None,
        linear_offset: Optional[float] = None,
        geglu_alpha: float = 1.702,
        glu_clamp_max: float = 7.0,
        glu_clamp_min: float = -7.0,
        situ_beta1: Optional[float] = None,
        situ_beta2: float = 25.0,
        current_stream: Optional[cuda.CUstream] = None,
        *,
        scheduler_counter_tensor: Optional[torch.Tensor] = None,
        streaming_signal_workspace: Optional[torch.Tensor] = None,
    ) -> None:
        """Execute the compiled kernel.

        For dense mode, supply ``b_tensor`` and ``sfb_tensor``.
        For discrete mode, supply ``b_ptrs`` and ``sfb_ptrs``.

        :param a_tensor: Input A tensor
        :param c_tensor: Intermediate C tensor; None exactly when ``sample_c`` was None
        :param d_tensor: Output D tensor
        :param sfa_tensor: Scale factor A
        :param padded_offsets: End offset per expert after padding
        :param alpha_tensor: Per-group scaling factors
        :param b_tensor: (Dense) Input B tensor (weights)
        :param sfb_tensor: (Dense) Scale factor B
        :param bias_tensor: Optional bias tensor with shape (n, l) and stride (1, n).
            Bias fusion is specialized at compile time: if ``sample_bias`` was omitted
            at construction, ``bias_tensor`` must also be omitted at execute time.
        :param b_ptrs: (Discrete) 1-D int64 device tensor of per-expert B data pointers
        :param sfb_ptrs: (Discrete) 1-D int64 device tensor of per-expert SFB data pointers
        :param d_col_tensor: Optional column-quantized output
        :param sfd_row_tensor: Optional row scale factor D
        :param sfd_col_tensor: Optional column scale factor D
        :param amax_tensor: Optional amax tensor
        :param norm_const_tensor: Optional normalization constant
        :param prob_tensor: Optional probability tensor
        :param linear_offset: Linear offset applied to the up branch in the
            ``act_func == "geglu"`` activation. Ignored when
            ``act_func == "swiglu"``. When ``None`` (default), the offset is
            chosen based on ``act_func`` for backwards compatibility:
            ``1.0`` for ``"geglu"`` and ``0.0`` for ``"swiglu"``.
        :param geglu_alpha: Pre-sigmoid scaling factor for the GeGLU activation.
            The fused activation is
            ``out = (clamp(up, glu_clamp_min, glu_clamp_max) + linear_offset)
                    * gate_clamped * sigmoid(geglu_alpha * gate_clamped)``,
            where ``gate_clamped = min(gate, glu_clamp_max)``.
            Defaults to ``1.702`` (GPT-OSS / scaled-GeGLU). Ignored when
            ``act_func == "swiglu"``.
        :param glu_clamp_max: Upper clamp limit applied to both ``gate`` and
            ``up`` before the activation. Default ``7.0``. Ignored when
            ``act_func == "swiglu"``.
        :param glu_clamp_min: Lower clamp limit applied only to ``up`` (the
            kernel never lower-clamps ``gate``). Default ``-7.0``. Ignored
            when ``act_func == "swiglu"``.
        :param situ_beta1: Gate tanh scale for SiTU-GLU. Defaults to the
            compile-time ``self.situ_beta1`` when ``None``.
        :param situ_beta2: Up-branch tanh scale for SiTU-GLU. Default ``25.0``.
        :param current_stream: CUDA stream
        :param scheduler_counter_tensor: Caller-owned contiguous CUDA int32 counter,
            initialized to zero on the execution stream before each invocation.
            Dense dynamic scheduling only; presence must match construction.
            Overlapping invocations require distinct counters.
        :param streaming_signal_workspace: With ``streaming_signal_capacity``, the caller-owned uint8 workspace that
            holds the claim counter, ``signal[]`` and the scheduler state (``streaming_signal_workspace_offsets``); the
            caller resets it before every call (``reset_streaming_signal_workspace``). Never allocated or reset here.
        """
        check_streaming_signal_workspace(streaming_signal_workspace, self.streaming_workspace_bytes, a_tensor, "streaming_signal_capacity")
        # A cached plan may be executed with a larger A than its sample: check the capacity against this call's rows.
        check_streaming_signal_capacity(self.streaming_signal_capacity, a_tensor)
        if (scheduler_counter_tensor is None) != (self.scheduler_counter_desc is None):
            raise ValueError("scheduler_counter_tensor presence must match sample_scheduler_counter at compilation")
        validate_scheduler_counter(scheduler_counter_tensor, a_tensor)
        if (c_tensor is None) != (self.c_desc is None):
            raise ValueError("c_tensor presence must match sample_c at construction")
        if self.glu_layout == "gate_then_up" and d_tensor.shape[1] % 128:
            raise NotImplementedError("gate_then_up GLU requires each gate/up branch N divisible by 128; padding is not implicit")
        self._logger.debug("Entering execute")
        current_stream = self._get_default_stream(current_stream)

        if a_tensor.shape[0] == 0:
            self._logger.debug("execute: valid_m is zero, skipping kernel execution")
            return
        self._runtime_error_if(
            self._compiled_kernel is None,
            "Kernel not compiled; call compile() first",
        )

        # Resolve linear_offset default: None -> activation-derived legacy value
        # (1.0 for geglu, 0.0 for swiglu) for backwards compatibility with callers
        # that pre-date the explicit linear_offset kwarg.
        if linear_offset is None:
            linear_offset = 1.0 if self.act_func == "geglu" else 0.0
        if situ_beta1 is None:
            situ_beta1 = self.situ_beta1
        if self.act_func == "situglu":
            self._value_error_if(
                not math.isfinite(situ_beta1) or situ_beta1 <= 0.0,
                f"situ_beta1 must be finite and positive, got {situ_beta1}",
            )
            self._value_error_if(
                not math.isfinite(situ_beta2) or situ_beta2 <= 0.0,
                f"situ_beta2 must be finite and positive, got {situ_beta2}",
            )
            self._value_error_if(
                float(situ_beta1) != self.situ_beta1,
                "situ_beta1 is specialized at compile time; construct and compile " f"the API with situ_beta1={situ_beta1}",
            )

        self._logger.debug("Executing grouped GEMM GLU kernel")
        if self._has_bias:
            self._value_error_if(
                bias_tensor is None,
                "bias_tensor must be provided at execute() when the API was compiled with sample_bias",
            )

        if self.weight_mode == MoEWeightMode.DENSE:
            self._compiled_kernel(
                a_tensor=a_tensor,
                b_tensor=b_tensor,
                c_tensor=c_tensor,
                d_tensor=d_tensor,
                d_col_tensor=d_col_tensor,
                sfa_tensor=sfa_tensor,
                sfb_tensor=sfb_tensor,
                sfd_row_tensor=sfd_row_tensor,
                sfd_col_tensor=sfd_col_tensor,
                amax_tensor=amax_tensor,
                norm_const_tensor=norm_const_tensor,
                padded_offsets=padded_offsets,
                alpha_tensor=alpha_tensor,
                bias_tensor=bias_tensor,
                prob_tensor=prob_tensor,
                stream=current_stream,
                scheduler_counter_tensor=scheduler_counter_tensor,
                streaming_signal_workspace=streaming_signal_workspace,
                linear_offset=linear_offset,
                geglu_alpha=geglu_alpha,
                glu_clamp_max=glu_clamp_max,
                glu_clamp_min=glu_clamp_min,
                situ_beta1=situ_beta1,
                situ_beta2=situ_beta2,
            )
        else:
            self._compiled_kernel(
                a_tensor=a_tensor,
                b_ptrs_device=b_ptrs,
                sfb_ptrs_device=sfb_ptrs,
                c_tensor=c_tensor,
                d_tensor=d_tensor,
                d_col_tensor=d_col_tensor,
                sfa_tensor=sfa_tensor,
                sfd_row_tensor=sfd_row_tensor,
                sfd_col_tensor=sfd_col_tensor,
                amax_tensor=amax_tensor,
                norm_const_tensor=norm_const_tensor,
                padded_offsets=padded_offsets,
                alpha_tensor=alpha_tensor,
                prob_tensor=prob_tensor,
                bias_tensor=bias_tensor,
                stream=current_stream,
                linear_offset=linear_offset,
                geglu_alpha=geglu_alpha,
                glu_clamp_max=glu_clamp_max,
                glu_clamp_min=glu_clamp_min,
                situ_beta1=situ_beta1,
                situ_beta2=situ_beta2,
            )

        self._logger.debug("Execute completed")


__all__ = ["GroupedGemmGluBlockScaledAPI"]
