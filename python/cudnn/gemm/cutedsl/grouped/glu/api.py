# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""
Unified API for Grouped GEMM GLU Forward Kernel (SM100+)

This module provides a single API class that supports both contiguous (dense)
and discrete weight modes for block-scaled grouped GEMM with GLU activation
(SwiGLU / GeGLU / SiTU-GLU) in MoE (Mixture of Experts) workloads.

Dense mode
    All expert weights are packed contiguously in a 3-D tensor (N, K, L).
    Callers supply ``sample_b`` and ``sample_sfb``.

Discrete mode
    Each expert has its own memory allocation.  Callers supply
    ``num_experts``, ``b_shape``, ``b_dtype``, and per-expert pointer arrays
    at execution time.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import math

from ..backend_utils import (
    LAUNCHER_ENV,
    _torch_stream_context,
    GroupedGemmBackend,
    backend_cache_key,
    block_scaled_sfd_tensors,
    row_major_layout,
    select_grouped_gemm_backend,
    wrapper_operand_meta,
    execute_with_wrapper_workspace,
    on_operand_device,
    operand_device_index,
    reject_streaming_options,
    streaming_kernel_options,
    streaming_needs_static_shapes,
    wrapper_on_operand_device,
)
from ..canonical import b_nkl, check_canonical_contiguous, check_packed_sf, is_canonical_b, is_flat_sf
from ..moe_utils import MoEWeightMode
from ..scheduler_counter import validate_scheduler_counter
from ..moe_kernel_helpers import check_streaming_signal_capacity, check_streaming_signal_workspace
from ..glu_layout import GLU_LAYOUTS, validate_glu_layout
from cuda.bindings import driver as cuda
import logging
import os
from typing import Any, Literal, Tuple, Optional, overload

import cutlass

from cudnn._api import cudnn_api, kernel_range
from cudnn._torch_stream import device_context
from cudnn.api_base import APIBase, TupleDict, ceil_div, get_device_type
from cudnn.datatypes import _convert_to_cutlass_data_type
from cudnn.cpp_launcher import cpp_launched
from cudnn.tensor_adapter import (
    cuda_is_available,
    detect_framework,
    framework_dtype,
    get_compute_capability,
    has_tcgen05,
    has_wgmma,
    get_device,
    get_shape,
    get_strides,
)

_JAX_DENSE_B_ERROR = (
    "Dense weight mode (b_tensor) is not expressible as JAX arrays "
    "(the expert-outermost strided B layout has no row-major equivalent); "
    "use discrete mode (b_ptrs) with per-expert weight pointers, or canonical MXFP8 b_tensor with sfa_tensor/sfb_tensor"
)
_JAX_BIAS_ERROR = (
    "bias_tensor is not expressible as a JAX array (its (n, experts) column-major layout has no row-major equivalent); " "omit bias for JAX inputs"
)
_JAX_BLOCK_SCALED_ERROR = (
    "The block-scaled grouped GEMM GLU backend is not expressible as JAX arrays "
    "(its scale-factor tensors use an MMA-interleaved layout with no row-major equivalent); "
    "use canonical MXFP8 b_tensor with sfa_tensor/sfb_tensor, or the BF16 backend"
)


def _block_scaled_dtype_pairs():
    # Canonical (cutlass) dtype vocabulary; select_grouped_gemm_backend canonicalizes
    # the caller's dtypes so torch/jax/numpy/str dtypes all compare against these.
    return {
        (dtype, dtype)
        for dtype in (
            cutlass.Float4E2M1FN,
            cutlass.Uint8,
            cutlass.Float8E5M2,
            cutlass.Float8E4M3FN,
        )
    }


from ._bf16_api import GroupedGemmGluBf16API
from ..unfused.moe_grouped_gemm_sm90 import schedule_override

_GLU_STREAMING_OPTION_NAMES = (
    "streaming_signal_capacity",
    "device_layout",
    "use_pdl",
    "launch_pdl_dependents_at_entry",
    "compact_sfa_sf_warp",
    "producer_is_pdl_primary",
)


def _glu_streaming_options(values) -> dict:
    """The GLU streaming options set in ``values`` (a mapping, or a GluCall), as kernel keyword arguments."""
    get = values.get if isinstance(values, dict) else lambda name: getattr(values, name)
    return streaming_kernel_options(**{name: get(name) for name in _GLU_STREAMING_OPTION_NAMES})


from ._blockscaled_api import GroupedGemmGluBlockScaledAPI


def _default_mma_tiler(mma_tiler_mn: Optional[Tuple[int, int]], arch: str) -> Optional[Tuple[int, int]]:
    """The CTA tile when the caller gives none: (256, 256), or None for SM90, whose BF16 API picks it with the schedule."""
    if mma_tiler_mn is not None:
        return tuple(mma_tiler_mn)
    return None if arch == "sm90" else (256, 256)


@dataclass(frozen=True)
class GluCall:
    """Immutable normalized input for GLU dispatch, allocation, and caching."""

    a_tensor: torch.Tensor
    sfa_tensor: Optional[torch.Tensor]
    padded_offsets: torch.Tensor
    alpha_tensor: torch.Tensor
    b_tensor: Optional[torch.Tensor] = None
    sfb_tensor: Optional[torch.Tensor] = None
    bias_tensor: Optional[torch.Tensor] = None
    b_ptrs: Optional[torch.Tensor] = None
    sfb_ptrs: Optional[torch.Tensor] = None
    n: Optional[int] = None
    b_dtype: Optional[torch.dtype] = None
    b_major: str = "k"
    norm_const_tensor: Optional[torch.Tensor] = None
    prob_tensor: Optional[torch.Tensor] = None
    acc_dtype: Optional[torch.dtype] = None
    c_dtype: Optional[torch.dtype] = None
    d_dtype: Optional[torch.dtype] = None
    cd_major: str = "n"
    mma_tiler_mn: Optional[Tuple[int, int]] = (256, 256)
    cluster_shape_mn: Optional[Tuple[int, int]] = None
    sf_vec_size: int = 16
    sf_fp8_dtype_override: Optional[Literal["e5m3"]] = None
    vector_f32: Optional[bool] = None
    m_aligned: int = 256
    discrete_col_sfd: bool = False
    act_func: str = "swiglu"
    linear_offset: Optional[float] = None
    geglu_alpha: float = 1.702
    glu_clamp_max: float = 7.0
    glu_clamp_min: float = -7.0
    situ_beta1: float = 4.0
    situ_beta2: float = 25.0
    use_dynamic_sched: bool = False
    use_single_group_runtime_offsets: bool = False
    current_stream: Optional[cuda.CUstream] = None
    generate_c: bool = False
    weight_mode: Optional[MoEWeightMode] = None
    b_shape: Optional[Tuple[int, ...]] = None
    num_experts: Optional[int] = None
    scheduler_counter_tensor: Optional[torch.Tensor] = None
    glu_layout: str = "interleaved_32"
    arch: str = "sm100"
    streaming_signal_capacity: Optional[int] = None
    streaming_signal_workspace: Optional[torch.Tensor] = None
    device_layout: bool = False
    use_pdl: bool = False
    launch_pdl_dependents_at_entry: bool = False
    compact_sfa_sf_warp: bool = False
    producer_is_pdl_primary: bool = False


class GroupedGemmGluSm100(APIBase):
    """Stable public facade that selects the GLU backend during support checking."""

    _ARCH = "sm100"

    supports_glu_layouts = GLU_LAYOUTS
    supports_gate_then_up_precisions = ("bf16", "nvfp4", "mxfp8")
    supports_gate_then_up_archs = ((10, 0), (10, 3), (10, 7))
    supports_gate_then_up_sf_fp8_dtype_overrides = ("e5m3",)
    preferred_gate_then_up_mma_tiler = (256, 256)

    # BF16 implementation
    @overload
    def __init__(
        self,
        sample_a: torch.Tensor,
        sample_c: torch.Tensor,
        sample_d: torch.Tensor,
        sample_sfa: None,
        sample_padded_offsets: torch.Tensor,
        sample_alpha: torch.Tensor,
        sample_d_col: None,
        *args: Any,
        **kwargs: Any,
    ) -> None: ...

    # Block-scaled implementation
    @overload
    def __init__(
        self,
        sample_a: torch.Tensor,
        sample_c: torch.Tensor,
        sample_d: torch.Tensor,
        sample_sfa: torch.Tensor,
        sample_padded_offsets: torch.Tensor,
        sample_alpha: torch.Tensor,
        sample_d_col: Optional[torch.Tensor],
        *args: Any,
        **kwargs: Any,
    ) -> None: ...

    def __init__(
        self,
        sample_a: torch.Tensor,
        sample_c: torch.Tensor,
        sample_d: torch.Tensor,
        sample_sfa: Optional[torch.Tensor],
        sample_padded_offsets: torch.Tensor,
        sample_alpha: torch.Tensor,
        sample_d_col: Optional[torch.Tensor],
        sample_b: Optional[torch.Tensor] = None,
        sample_sfb: Optional[torch.Tensor] = None,
        sample_bias: Optional[torch.Tensor] = None,
        num_experts: Optional[int] = None,
        b_shape: Optional[Tuple[int, ...]] = None,
        b_dtype: Optional[torch.dtype] = None,
        sample_sfd_row: Optional[torch.Tensor] = None,
        sample_sfd_col: Optional[torch.Tensor] = None,
        sample_amax: Optional[torch.Tensor] = None,
        sample_norm_const: Optional[torch.Tensor] = None,
        sample_prob: Optional[torch.Tensor] = None,
        acc_dtype: Optional[torch.dtype] = None,
        mma_tiler_mn: Tuple[int, int] = (256, 256),
        cluster_shape_mn: Optional[Tuple[int, int]] = None,
        sf_vec_size: int = 16,
        sf_fp8_dtype_override: Optional[Literal["e5m3"]] = None,
        vector_f32: Optional[bool] = None,
        m_aligned: int = 256,
        discrete_col_sfd: bool = False,
        act_func: str = "swiglu",
        situ_beta1: float = 4.0,
        b_major: str = "k",
        use_dynamic_sched: bool = False,
        use_single_group_runtime_offsets: bool = False,
        generate_c: bool = False,
        *,
        sample_scheduler_counter: Optional[torch.Tensor] = None,
        glu_layout: str = "interleaved_32",
        streaming_signal_capacity: Optional[int] = None,
        device_layout: bool = False,
        use_pdl: bool = False,
        launch_pdl_dependents_at_entry: bool = False,
        compact_sfa_sf_warp: bool = False,
        producer_is_pdl_primary: bool = False,
    ) -> None:
        super().__init__()
        validate_glu_layout(glu_layout)
        self._pending_init_kwargs = dict(locals())
        self._pending_init_kwargs.pop("self")
        self._pending_init_kwargs.pop("__class__", None)
        framework = detect_framework(sample_a)
        if glu_layout == "gate_then_up" and framework != "torch":
            raise NotImplementedError("gate_then_up GLU currently supports torch inputs only")
        if sample_a is not None and framework not in ("torch", "jax"):
            raise ValueError(f"Unsupported tensor framework '{framework}' for GroupedGemmGluSm100; pass torch tensors or JAX arrays")
        if framework == "jax":
            reject_streaming_options(_glu_streaming_options(self._pending_init_kwargs), "with JAX arrays")
        if acc_dtype is None:
            self._pending_init_kwargs["acc_dtype"] = cutlass.Float32
        self._pending_init_kwargs["mma_tiler_mn"] = _default_mma_tiler(mma_tiler_mn, self._ARCH)
        self._implementation = None
        self._device_index = operand_device_index(sample_a)

    @on_operand_device
    def check_support(self) -> bool:
        if self._implementation is None:
            kwargs = self._pending_init_kwargs
            defining_b_dtype = kwargs["sample_b"].dtype if kwargs["sample_b"] is not None else kwargs["b_dtype"]
            backend = select_grouped_gemm_backend(
                operation="grouped_gemm_glu_sm100",
                a_dtype=kwargs["sample_a"].dtype,
                b_dtype=defining_b_dtype,
                scale_controls=(
                    ("sample_sfa", kwargs["sample_sfa"]),
                    ("sample_sfb", kwargs["sample_sfb"]),
                    ("sample_d_col", kwargs["sample_d_col"]),
                    ("sample_sfd_row", kwargs["sample_sfd_row"]),
                    ("sample_sfd_col", kwargs["sample_sfd_col"]),
                    ("sample_amax", kwargs["sample_amax"]),
                    ("sample_norm_const", kwargs["sample_norm_const"]),
                    ("sf_vec_size", kwargs["sf_vec_size"] if kwargs["sf_vec_size"] != 16 else None),
                    ("sf_fp8_dtype_override", kwargs["sf_fp8_dtype_override"]),
                    ("discrete_col_sfd", kwargs["discrete_col_sfd"] if kwargs["discrete_col_sfd"] else None),
                ),
                block_scaled_dtype_pairs=_block_scaled_dtype_pairs(),
            )
            self.backend = backend
            if backend is GroupedGemmBackend.BF16:
                streaming_options = _glu_streaming_options(kwargs)
                if self._ARCH == "sm90":
                    # The SM90 kernel takes the input signal; compact SFA rows are block-scaled only.
                    reject_streaming_options({"compact_sfa_sf_warp": True} if "compact_sfa_sf_warp" in streaming_options else {}, "on SM90")
                else:
                    reject_streaming_options(streaming_options, "by the BF16 GLU backend")
                if kwargs["sample_scheduler_counter"] is not None:
                    raise ValueError("scheduler_counter_tensor requires the block-scaled backend")
                self._value_error_if(
                    kwargs["use_single_group_runtime_offsets"],
                    "use_single_group_runtime_offsets is supported only by the block-scaled kernel",
                )
                self._implementation = GroupedGemmGluBf16API(
                    sample_a=kwargs["sample_a"],
                    glu_layout=kwargs["glu_layout"],
                    sample_c=kwargs["sample_c"],
                    sample_d=kwargs["sample_d"],
                    sample_padded_offsets=kwargs["sample_padded_offsets"],
                    sample_alpha=kwargs["sample_alpha"],
                    sample_b=kwargs["sample_b"],
                    sample_bias=kwargs["sample_bias"],
                    sample_prob=kwargs["sample_prob"],
                    num_experts=kwargs["num_experts"],
                    b_shape=kwargs["b_shape"],
                    b_dtype=kwargs["b_dtype"],
                    acc_dtype=kwargs["acc_dtype"],
                    mma_tiler_mn=kwargs["mma_tiler_mn"],
                    cluster_shape_mn=kwargs["cluster_shape_mn"],
                    vector_f32=bool(kwargs["vector_f32"]),
                    m_aligned=kwargs["m_aligned"],
                    generate_c=kwargs["generate_c"],
                    act_func=kwargs["act_func"],
                    b_major=kwargs["b_major"],
                    use_dynamic_sched=kwargs["use_dynamic_sched"],
                    arch=self._ARCH,
                    **streaming_options,
                    situ_beta1=kwargs["situ_beta1"],
                )
            elif self._ARCH == "sm90":
                raise NotImplementedError("The SM90 grouped GEMM GLU supports BF16 operands only (no scale factors)")
            else:
                if detect_framework(kwargs["sample_a"]) == "jax":
                    raise ValueError(_JAX_BLOCK_SCALED_ERROR)
                block_kwargs = dict(kwargs)
                block_kwargs.pop("generate_c", None)
                block_kwargs["mma_tiler_mn"] = block_kwargs["mma_tiler_mn"] or (256, 256)
                if block_kwargs["vector_f32"] is None:
                    block_kwargs["vector_f32"] = True
                # The block-scaled implementation is torch-native: hand it torch dtypes.
                block_kwargs["acc_dtype"] = framework_dtype(block_kwargs["acc_dtype"], "torch")
                if block_kwargs.get("b_dtype") is not None:
                    block_kwargs["b_dtype"] = framework_dtype(block_kwargs["b_dtype"], "torch")
                self._implementation = GroupedGemmGluBlockScaledAPI(**block_kwargs)
            self._kernel = self._implementation._kernel
            self.weight_mode = self._implementation.weight_mode
        supported = self._implementation.check_support()
        self._is_supported = self._implementation._is_supported
        if supported:
            self._pending_init_kwargs = None
        return supported

    @on_operand_device
    def compile(self) -> None:
        if self._implementation is None:
            self.check_support()
        if self._is_supported:
            self._implementation._is_supported = True
        self._implementation.compile()
        self._is_supported = self._implementation._is_supported
        self._compiled_kernel = self._implementation._compiled_kernel

    # BF16 implementation
    @overload
    def execute(
        self,
        a_tensor: torch.Tensor,
        c_tensor: torch.Tensor,
        d_tensor: torch.Tensor,
        sfa_tensor: None,
        padded_offsets: torch.Tensor,
        alpha_tensor: torch.Tensor,
        b_tensor: Optional[torch.Tensor] = None,
        *,
        sfb_tensor: None = None,
        sfb_ptrs: None = None,
        d_col_tensor: None = None,
        sfd_row_tensor: None = None,
        sfd_col_tensor: None = None,
        amax_tensor: None = None,
        norm_const_tensor: None = None,
    ) -> None: ...

    # Block-scaled implementation
    @overload
    def execute(
        self,
        a_tensor: torch.Tensor,
        c_tensor: torch.Tensor,
        d_tensor: torch.Tensor,
        sfa_tensor: torch.Tensor,
        padded_offsets: torch.Tensor,
        alpha_tensor: torch.Tensor,
        b_tensor: Optional[torch.Tensor] = None,
        *,
        sfb_tensor: Optional[torch.Tensor] = None,
        sfb_ptrs: Optional[torch.Tensor] = None,
        d_col_tensor: Optional[torch.Tensor] = None,
        sfd_row_tensor: Optional[torch.Tensor] = None,
        sfd_col_tensor: Optional[torch.Tensor] = None,
        amax_tensor: Optional[torch.Tensor] = None,
        norm_const_tensor: Optional[torch.Tensor] = None,
    ) -> None: ...

    @on_operand_device
    def execute(
        self,
        a_tensor: torch.Tensor,
        c_tensor: torch.Tensor,
        d_tensor: torch.Tensor,
        sfa_tensor: Optional[torch.Tensor],
        padded_offsets: torch.Tensor,
        alpha_tensor: torch.Tensor,
        b_tensor: Optional[torch.Tensor] = None,
        sfb_tensor: Optional[torch.Tensor] = None,
        bias_tensor: Optional[torch.Tensor] = None,
        b_ptrs: Optional[torch.Tensor] = None,
        sfb_ptrs: Optional[torch.Tensor] = None,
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
        _workspace=None,
        streaming_signal_workspace: Optional[torch.Tensor] = None,
    ) -> None:
        if self._implementation is None:
            raise RuntimeError("Kernel not compiled; call compile() first")
        if self.backend is GroupedGemmBackend.BF16:
            scale_controls = (
                ("scheduler_counter_tensor", scheduler_counter_tensor),
                ("streaming_signal_workspace", streaming_signal_workspace),
                ("sfa_tensor", sfa_tensor),
                ("sfb_tensor", sfb_tensor),
                ("sfb_ptrs", sfb_ptrs),
                ("d_col_tensor", d_col_tensor),
                ("sfd_row_tensor", sfd_row_tensor),
                ("sfd_col_tensor", sfd_col_tensor),
                ("amax_tensor", amax_tensor),
                ("norm_const_tensor", norm_const_tensor),
            )
            forbidden = [name for name, value in scale_controls if value is not None]
            if forbidden:
                raise ValueError(f"grouped_gemm_glu_sm100: BF16 forbids scale control " f"{forbidden[0]}")
            self._implementation.execute(
                a_tensor=a_tensor,
                c_tensor=c_tensor,
                d_tensor=d_tensor,
                padded_offsets=padded_offsets,
                alpha_tensor=alpha_tensor,
                b_tensor=b_tensor,
                b_ptrs=b_ptrs,
                bias_tensor=bias_tensor,
                prob_tensor=prob_tensor,
                linear_offset=linear_offset,
                geglu_alpha=geglu_alpha,
                glu_clamp_max=glu_clamp_max,
                glu_clamp_min=glu_clamp_min,
                situ_beta1=situ_beta1,
                situ_beta2=situ_beta2,
                current_stream=current_stream,
                _workspace=_workspace,
            )
        else:
            self._implementation.execute(
                a_tensor=a_tensor,
                c_tensor=c_tensor,
                d_tensor=d_tensor,
                sfa_tensor=sfa_tensor,
                padded_offsets=padded_offsets,
                alpha_tensor=alpha_tensor,
                b_tensor=b_tensor,
                sfb_tensor=sfb_tensor,
                bias_tensor=bias_tensor,
                b_ptrs=b_ptrs,
                sfb_ptrs=sfb_ptrs,
                d_col_tensor=d_col_tensor,
                sfd_row_tensor=sfd_row_tensor,
                sfd_col_tensor=sfd_col_tensor,
                amax_tensor=amax_tensor,
                norm_const_tensor=norm_const_tensor,
                prob_tensor=prob_tensor,
                linear_offset=linear_offset,
                geglu_alpha=geglu_alpha,
                glu_clamp_max=glu_clamp_max,
                glu_clamp_min=glu_clamp_min,
                situ_beta1=situ_beta1,
                situ_beta2=situ_beta2,
                current_stream=current_stream,
                scheduler_counter_tensor=scheduler_counter_tensor,
                streaming_signal_workspace=streaming_signal_workspace,
            )
        self._is_supported = self._implementation._is_supported
        self._compiled_kernel = self._implementation._compiled_kernel


# --------------------------------------------------------------------------- #
#  Convenience wrapper with caching
# --------------------------------------------------------------------------- #

_logger = logging.getLogger(__name__)
_cache_of_GroupedGemmGluSm100Objects = {}


def _grouped_gemm_glu_block_scaled_call(call: GluCall, memo_key: Optional[tuple] = None) -> TupleDict:
    """Convenience wrapper for grouped GEMM GLU forward operation.

    Auto-detects dense vs. discrete mode based on which weight arguments
    are provided.

    Dense mode: provide ``b_tensor`` and ``sfb_tensor``.
    Discrete mode: provide ``b_ptrs``, ``sfb_ptrs``, ``n``, and ``b_dtype``.

    Compiled kernels are cached for reuse when called with the same configuration.

    Args:
        a_tensor: Input A tensor (valid_m, k, 1)
        sfa_tensor: Scale factor A
        padded_offsets: End offset per expert after padding
        alpha_tensor: Per-group scaling
        b_tensor: (Dense) Weight B tensor (n, k, l)
        sfb_tensor: (Dense) Scale factor B
        bias_tensor: Optional bias tensor with shape (n, l) and stride (1, n)
        b_ptrs: (Discrete) 1-D int64 device tensor of per-expert B data pointers
        sfb_ptrs: (Discrete) 1-D int64 device tensor of per-expert SFB data pointers
        n: (Discrete) B weight N dimension (full N before GLU split)
        b_dtype: (Discrete) B weight data type
        b_major: (Discrete) B tensor major dimension ("k" or "n")
        norm_const_tensor: Optional normalization constant
        prob_tensor: Optional probability tensor for gating
        acc_dtype: Accumulator data type
        c_dtype: Intermediate C tensor data type
        d_dtype: Output D tensor data type
        cd_major: CD major dimension (only "n" supported)
        mma_tiler_mn: MMA tiler shape
        cluster_shape_mn: Cluster shape
        sf_vec_size: Scale factor vector size
        sf_fp8_dtype_override: Reinterpret the FP8-format block scale factors as
            E5M3 instead of the encoding implied by ``sfa_tensor.dtype``. ``None``
            (default) infers as usual -- E4M3 for NVFP4, E8M0 for MXFP4/MXFP8 --
            and is the only accepted value on the BF16 backend, which has no
            scale factors. ``"e5m3"`` selects an unsigned 5-exponent-bit,
            3-mantissa-bit format that trades two mantissa bits for one exponent
            bit to widen the scale range; it is Rubin-only, requires the NVFP4
            recipe, and the scale tensors are still passed as
            ``torch.float8_e4m3fn`` because torch has no e5m3 dtype.
        vector_f32: Use packed f32x2 math in the epilogue. ``None`` (default)
            selects ``True`` on the block-scaled backend and ``False`` on BF16.
        m_aligned: M alignment (must be 256)
        discrete_col_sfd: Generate discrete col-major scale factor tensor
        act_func: Activation function ("swiglu", "geglu", or "situglu")
        linear_offset: Linear offset applied to the up branch in the
            ``act_func == "geglu"`` activation, i.e.
            ``out = (up + linear_offset) * gate * sigmoid(geglu_alpha * gate)``
            after clamping the gate and up branches. Ignored
            when ``act_func == "swiglu"``. When ``None`` (default), the offset
            is chosen based on ``act_func`` for backwards compatibility:
            ``1.0`` for ``"geglu"`` and ``0.0`` for ``"swiglu"``. Runtime
            parameter -- a single compiled kernel serves any value, and
            ``linear_offset`` is intentionally not part of the cache key.
        geglu_alpha: Pre-sigmoid scaling factor for the GeGLU activation.
            The fused activation is
            ``out = (clamp(up, glu_clamp_min, glu_clamp_max) + linear_offset)
                    * gate_clamped * sigmoid(geglu_alpha * gate_clamped)``,
            where ``gate_clamped = min(gate, glu_clamp_max)``.
            Defaults to ``1.702`` (GPT-OSS / scaled-GeGLU). Runtime parameter,
            intentionally not part of the cache key. Ignored when
            ``act_func == "swiglu"``.
        glu_clamp_max: Upper clamp limit applied to both the ``gate`` and
            ``up`` halves of the GeGLU pre-activation. Default ``7.0``. Runtime
            parameter, intentionally not part of the cache key. Ignored when
            ``act_func == "swiglu"``.
        glu_clamp_min: Lower clamp limit applied only to the ``up`` half (the
            kernel never lower-clamps the gate). Default ``-7.0``. Runtime
            parameter, intentionally not part of the cache key. Ignored when
            ``act_func == "swiglu"``.
        situ_beta1: Positive finite gate tanh scale for SiTU-GLU. Default
            ``4.0``. This value specializes the compiled kernel and is part of
            the cache key.
        situ_beta2: Positive finite up-branch tanh scale for SiTU-GLU. Default
            ``25.0``. Runtime parameter, intentionally not part of the cache key.
        use_dynamic_sched: Enable dynamic tile scheduling for load balancing
        current_stream: CUDA stream

    Returns:
        TupleDict with keys: c_tensor, d_tensor, d_col_tensor, amax_tensor,
            sfd_row_tensor, sfd_col_tensor
    """
    import torch

    from cudnn.gemm.cutedsl.discrete_grouped.discrete_kernel_utils import _require_pointer_tensor

    a_tensor = call.a_tensor
    sfa_tensor = call.sfa_tensor
    padded_offsets = call.padded_offsets
    alpha_tensor = call.alpha_tensor
    b_tensor = call.b_tensor
    sfb_tensor = call.sfb_tensor
    bias_tensor = call.bias_tensor
    b_ptrs = call.b_ptrs
    sfb_ptrs = call.sfb_ptrs
    n = call.n
    b_major = call.b_major
    norm_const_tensor = call.norm_const_tensor
    prob_tensor = call.prob_tensor
    cd_major = call.cd_major
    # The block-scaled path is torch-native (torch-only allocations and kernels);
    # the normalized call carries canonical (cutlass) dtypes, so map them back.
    acc_dtype = framework_dtype(call.acc_dtype, "torch")
    c_dtype = framework_dtype(call.c_dtype, "torch")
    d_dtype = framework_dtype(call.d_dtype, "torch")
    b_dtype = framework_dtype(call.b_dtype, "torch") if call.b_dtype is not None else None
    mma_tiler_mn = call.mma_tiler_mn or (256, 256)
    cluster_shape_mn = call.cluster_shape_mn
    sf_vec_size = call.sf_vec_size
    sf_fp8_dtype_override = call.sf_fp8_dtype_override
    vector_f32 = call.vector_f32
    m_aligned = call.m_aligned
    discrete_col_sfd = call.discrete_col_sfd
    act_func = call.act_func
    situ_beta1 = call.situ_beta1
    use_dynamic_sched = call.use_dynamic_sched
    use_single_group_runtime_offsets = call.use_single_group_runtime_offsets

    # ---- Auto-detect weight mode ----
    is_dense = b_tensor is not None
    is_discrete = b_ptrs is not None

    if is_dense and is_discrete:
        raise ValueError("Provide either (b_tensor, sfb_tensor) or (b_ptrs, sfb_ptrs), not both")
    if not is_dense and not is_discrete:
        raise ValueError("Must provide either (b_tensor, sfb_tensor) or (b_ptrs, sfb_ptrs)")

    check_canonical_contiguous(a_tensor, b_tensor, prob_tensor)

    valid_m, k_physical = a_tensor.shape[:2]

    if is_dense:
        weight_mode = MoEWeightMode.DENSE
        l = call.num_experts
        n_full = b_tensor.shape[1] if is_canonical_b(b_tensor) else b_tensor.shape[0]
        if bias_tensor is not None and tuple(bias_tensor.shape) != (n_full, l):
            raise ValueError(f"bias_tensor must have shape {(n_full, l)}, got {tuple(bias_tensor.shape)}")
    else:
        weight_mode = MoEWeightMode.DISCRETE
        _require_pointer_tensor(b_ptrs, "b_ptrs")
        num_experts = b_ptrs.shape[0]
        _require_pointer_tensor(sfb_ptrs, "sfb_ptrs", num_experts)
        if n is None or b_dtype is None:
            raise ValueError("n and b_dtype are required for discrete mode")
        n_full = n
        k_logical = k_physical * 2 if b_dtype in (torch.float4_e2m1fn_x2, torch.uint8) else k_physical
        b_shape = (n_full, k_logical)
        l = num_experts
        if bias_tensor is not None and tuple(bias_tensor.shape) != (n_full, num_experts):
            raise ValueError(f"bias_tensor must have shape {(n_full, num_experts)}, got {tuple(bias_tensor.shape)}")

    n_out = n_full // 2
    logical_k = k_physical * 2 if a_tensor.dtype in (torch.float4_e2m1fn_x2, torch.uint8) else k_physical
    check_packed_sf(sfa_tensor, sfb_tensor, valid_m, n_full, l, ceil_div(ceil_div(logical_k, sf_vec_size), 4))

    _logger.debug("grouped_gemm_glu_wrapper_sm100: Creating output tensors")

    if cd_major != "n":
        raise ValueError(f"cd_major must be 'n', got {cd_major}")
    is_fp8_config = a_tensor.dtype in (torch.float8_e4m3fn, torch.float8_e5m2) and sfa_tensor.dtype in (torch.float8_e8m0fnu, torch.float8_e4m3fn)
    sf_dtype = sfa_tensor.dtype if is_fp8_config else None
    # use_pdl: nothing may run between the GEMM's primary and the GEMM, so no amax initialization.
    outputs = glu_block_scaled_outputs(
        valid_m, n_full, n_out, l, c_dtype, d_dtype, sf_dtype, sf_vec_size, a_tensor.device, a_tensor.ndim == 2, generate_amax=not call.use_pdl
    )
    c_tensor_out, d_tensor, d_col_tensor, amax_tensor, sfd_row_tensor, sfd_col_tensor = outputs

    if valid_m == 0:
        _logger.debug("grouped_gemm_glu_wrapper_sm100: valid_m is zero, skipping kernel execution")
        return outputs

    # ---- Build cache key ----
    def stride_order(tensor: torch.Tensor) -> Tuple[int, ...]:
        return tuple(i for i, s in sorted(enumerate(tensor.stride()), key=lambda x: x[1]))

    def tensor_signature(tensor: Optional[torch.Tensor]) -> Tuple[Optional[Tuple[int, ...]], Optional[Tuple[int, ...]], Optional[torch.dtype]]:
        if tensor is None:
            return None, None, None
        return tuple(tensor.shape), tuple(tensor.stride()), tensor.dtype

    def dynamic_tensor_signature(tensor: Optional[torch.Tensor]) -> Tuple[Optional[Tuple[int, ...]], Optional[Tuple[int, ...]], Optional[torch.dtype]]:
        if tensor is None:
            return None, None, None
        return None, stride_order(tensor), tensor.dtype

    def dynamic_m_tensor_signature(
        tensor: Optional[torch.Tensor], static_shape_suffix: Optional[Tuple[int, ...]], dynamic_stride_dims: Tuple[int, ...] = ()
    ) -> Tuple[Optional[Tuple[int, ...]], Optional[Tuple[int, ...]], Optional[torch.dtype]]:
        if tensor is None:
            return None, None, None
        stride_signature = tuple(None if i in dynamic_stride_dims else s for i, s in enumerate(tensor.stride()))
        return static_shape_suffix, stride_signature, tensor.dtype

    streaming_options = _glu_streaming_options(call)
    use_full_dynamic = is_dense and os.environ.get("CUDNN_FE_GROUPED_GEMM_DYNAMIC_MNKL", "1") != "0" and not streaming_needs_static_shapes(streaming_options)
    situ_beta1_cache_signature = float(situ_beta1) if act_func == "situglu" else None

    device_type = get_device_type()

    if is_dense:
        cache_key = (
            device_type,
            weight_mode,
            act_func,
            situ_beta1_cache_signature,
            call.glu_layout,
            use_full_dynamic,
            a_tensor.shape[1:] if not use_full_dynamic else None,
            l if use_full_dynamic else tuple(b_tensor.shape),
            c_tensor_out.shape[1:] if not use_full_dynamic else None,
            a_tensor.dtype,
            b_tensor.dtype,
            c_tensor_out.dtype,
            stride_order(a_tensor),
            stride_order(b_tensor),
            stride_order(c_tensor_out),
            *(
                dynamic_tensor_signature(sfa_tensor)
                if use_full_dynamic or is_flat_sf(sfa_tensor)
                else dynamic_m_tensor_signature(sfa_tensor, (sfa_tensor.shape[4], 1) if sfa_tensor is not None else None, dynamic_stride_dims=(5,))
            ),
            *tensor_signature(alpha_tensor),
            *(dynamic_tensor_signature(sfb_tensor) if use_full_dynamic else tensor_signature(sfb_tensor)),
            *(dynamic_tensor_signature(bias_tensor) if use_full_dynamic else tensor_signature(bias_tensor)),
            norm_const_tensor.shape if norm_const_tensor is not None else None,
            norm_const_tensor.stride() if norm_const_tensor is not None else None,
            norm_const_tensor.dtype if norm_const_tensor is not None else None,
            tuple(padded_offsets.shape),
            tuple(padded_offsets.stride()),
            padded_offsets.dtype,
            acc_dtype,
            c_dtype,
            d_dtype,
            cd_major,
            mma_tiler_mn,
            cluster_shape_mn,
            sf_vec_size,
            sf_fp8_dtype_override,
            vector_f32,
            m_aligned,
            discrete_col_sfd,
            use_dynamic_sched,
            use_single_group_runtime_offsets,
            *(dynamic_m_tensor_signature(prob_tensor, (1, 1)) if not use_full_dynamic else dynamic_tensor_signature(prob_tensor)),
        )
    else:
        cache_key = (
            device_type,
            weight_mode,
            act_func,
            situ_beta1_cache_signature,
            call.glu_layout,
            a_tensor.shape[1:],
            stride_order(a_tensor),
            a_tensor.dtype,
            b_shape,
            b_dtype,
            c_tensor_out.shape[1:],
            stride_order(c_tensor_out),
            c_tensor_out.dtype,
            *(
                dynamic_tensor_signature(sfa_tensor)
                if is_flat_sf(sfa_tensor)
                else dynamic_m_tensor_signature(sfa_tensor, (sfa_tensor.shape[4], 1) if sfa_tensor is not None else None, dynamic_stride_dims=(5,))
            ),
            *tensor_signature(alpha_tensor),
            *tensor_signature(bias_tensor),
            *tensor_signature(norm_const_tensor),
            *dynamic_m_tensor_signature(prob_tensor, (1, 1)),
            tuple(b_ptrs.shape),
            tuple(b_ptrs.stride()),
            b_ptrs.dtype,
            tuple(sfb_ptrs.shape),
            tuple(sfb_ptrs.stride()),
            sfb_ptrs.dtype,
            tuple(padded_offsets.shape),
            tuple(padded_offsets.stride()),
            padded_offsets.dtype,
            acc_dtype,
            c_dtype,
            d_dtype,
            cd_major,
            mma_tiler_mn,
            cluster_shape_mn,
            sf_vec_size,
            sf_fp8_dtype_override,
            vector_f32,
            m_aligned,
            discrete_col_sfd,
            use_dynamic_sched,
            use_single_group_runtime_offsets,
            b_major,
            num_experts,
        )

    cache_key = backend_cache_key(
        GroupedGemmBackend.BLOCK_SCALED,
        a_tensor.device,
        *cache_key,
        wrapper_operand_meta(call.scheduler_counter_tensor),
        tuple(sorted(streaming_options.items())),
        is_flat_sf(sfa_tensor),
        is_flat_sf(sfb_tensor),
        int(os.getenv("CUDNNFE_CLUSTER_OVERLAP_MARGIN", "0")),
    )

    # ---- Cache lookup or create + compile ----
    if cache_key in _cache_of_GroupedGemmGluSm100Objects:
        _logger.debug("grouped_gemm_glu_wrapper_sm100: Using cached object")
        api = _cache_of_GroupedGemmGluSm100Objects[cache_key]
    else:
        _logger.debug("grouped_gemm_glu_wrapper_sm100: Creating new object")
        if is_dense:
            api = GroupedGemmGluSm100(
                sample_a=a_tensor,
                sample_scheduler_counter=call.scheduler_counter_tensor,
                glu_layout=call.glu_layout,
                sample_c=c_tensor_out,
                sample_d=d_tensor,
                sample_sfa=sfa_tensor,
                sample_padded_offsets=padded_offsets,
                sample_alpha=alpha_tensor,
                sample_d_col=d_col_tensor,
                sample_bias=bias_tensor,
                sample_b=b_tensor,
                sample_sfb=sfb_tensor,
                sample_sfd_row=sfd_row_tensor,
                sample_sfd_col=sfd_col_tensor,
                sample_amax=amax_tensor,
                sample_norm_const=norm_const_tensor,
                sample_prob=prob_tensor,
                acc_dtype=acc_dtype,
                mma_tiler_mn=mma_tiler_mn,
                cluster_shape_mn=cluster_shape_mn,
                sf_vec_size=sf_vec_size,
                sf_fp8_dtype_override=sf_fp8_dtype_override,
                vector_f32=vector_f32,
                m_aligned=m_aligned,
                discrete_col_sfd=discrete_col_sfd,
                act_func=act_func,
                situ_beta1=situ_beta1,
                use_dynamic_sched=use_dynamic_sched,
                use_single_group_runtime_offsets=use_single_group_runtime_offsets,
                **streaming_options,
            )
        else:
            api = GroupedGemmGluSm100(
                sample_a=a_tensor,
                sample_scheduler_counter=call.scheduler_counter_tensor,
                glu_layout=call.glu_layout,
                sample_c=c_tensor_out,
                sample_d=d_tensor,
                sample_sfa=sfa_tensor,
                sample_padded_offsets=padded_offsets,
                sample_alpha=alpha_tensor,
                sample_d_col=d_col_tensor,
                sample_bias=bias_tensor,
                num_experts=num_experts,
                b_shape=b_shape,
                b_dtype=b_dtype,
                sample_sfd_row=sfd_row_tensor,
                sample_sfd_col=sfd_col_tensor,
                sample_amax=amax_tensor,
                sample_norm_const=norm_const_tensor,
                sample_prob=prob_tensor,
                acc_dtype=acc_dtype,
                mma_tiler_mn=mma_tiler_mn,
                cluster_shape_mn=cluster_shape_mn,
                sf_vec_size=sf_vec_size,
                sf_fp8_dtype_override=sf_fp8_dtype_override,
                vector_f32=vector_f32,
                m_aligned=m_aligned,
                discrete_col_sfd=discrete_col_sfd,
                act_func=act_func,
                situ_beta1=situ_beta1,
                b_major=b_major,
                use_dynamic_sched=use_dynamic_sched,
                use_single_group_runtime_offsets=use_single_group_runtime_offsets,
                **streaming_options,
            )

        if not api.check_support():
            raise RuntimeError("Unsupported configuration")
        api.compile()
        _cache_of_GroupedGemmGluSm100Objects[cache_key] = api

    memo = (api, valid_m, n_full, n_out, l, c_dtype, d_dtype, sf_dtype, sf_vec_size, not call.use_pdl)
    if memo_key is not None:
        _glu_wrapper_memo[memo_key] = memo
    return glu_block_scaled_run(
        *memo,
        outputs,
        a_tensor=call.a_tensor,
        sfa_tensor=call.sfa_tensor,
        padded_offsets=call.padded_offsets,
        alpha_tensor=call.alpha_tensor,
        b_tensor=call.b_tensor,
        sfb_tensor=call.sfb_tensor,
        bias_tensor=call.bias_tensor,
        b_ptrs=call.b_ptrs,
        sfb_ptrs=call.sfb_ptrs,
        norm_const_tensor=call.norm_const_tensor,
        prob_tensor=call.prob_tensor,
        linear_offset=call.linear_offset,
        geglu_alpha=call.geglu_alpha,
        glu_clamp_max=call.glu_clamp_max,
        glu_clamp_min=call.glu_clamp_min,
        situ_beta1=call.situ_beta1,
        situ_beta2=call.situ_beta2,
        current_stream=call.current_stream,
        scheduler_counter_tensor=call.scheduler_counter_tensor,
        streaming_signal_workspace=call.streaming_signal_workspace,
    )


def glu_block_scaled_outputs(valid_m, n_full, n_out, l, c_dtype, d_dtype, sf_dtype, sf_vec_size, device, canonical=False, generate_amax=True) -> TupleDict:
    import torch

    sfd_row_tensor = sfd_col_tensor = amax_tensor = None
    if sf_dtype is not None:
        sfd_row_tensor, sfd_col_tensor = block_scaled_sfd_tensors(valid_m, n_out, sf_dtype, sf_vec_size, device, canonical)
    if generate_amax and d_dtype in (torch.bfloat16, torch.float16):
        amax_tensor = torch.full((l, 1), float("-inf"), dtype=torch.float32, device=device)
    c_layout = row_major_layout(valid_m, n_full, canonical)
    d_layout = row_major_layout(valid_m, n_out, canonical)
    return TupleDict(
        c_tensor=torch.empty_strided(*c_layout, dtype=c_dtype, device=device),
        d_tensor=torch.empty_strided(*d_layout, dtype=d_dtype, device=device),
        d_col_tensor=torch.empty_strided(*d_layout, dtype=d_dtype, device=device),
        amax_tensor=amax_tensor,
        sfd_row_tensor=sfd_row_tensor,
        sfd_col_tensor=sfd_col_tensor,
    )


def glu_block_scaled_run(
    api,
    valid_m,
    n_full,
    n_out,
    l,
    c_dtype,
    d_dtype,
    sf_dtype,
    sf_vec_size,
    generate_amax=True,
    outputs: Optional[TupleDict] = None,
    *,
    a_tensor,
    sfa_tensor,
    padded_offsets,
    alpha_tensor,
    b_tensor,
    sfb_tensor,
    bias_tensor,
    b_ptrs,
    sfb_ptrs,
    norm_const_tensor,
    prob_tensor,
    linear_offset,
    geglu_alpha,
    glu_clamp_max,
    glu_clamp_min,
    situ_beta1,
    situ_beta2,
    current_stream,
    scheduler_counter_tensor,
    streaming_signal_workspace=None,
) -> TupleDict:
    """Allocate fresh outputs and execute with the current call operands."""
    if outputs is None:
        outputs = glu_block_scaled_outputs(
            valid_m, n_full, n_out, l, c_dtype, d_dtype, sf_dtype, sf_vec_size, a_tensor.device, a_tensor.ndim == 2, generate_amax=generate_amax
        )
    with kernel_range(f"grouped_gemm_glu_{api._ARCH}"):
        api.execute(
            a_tensor=a_tensor,
            c_tensor=outputs["c_tensor"],
            d_tensor=outputs["d_tensor"],
            sfa_tensor=sfa_tensor,
            padded_offsets=padded_offsets,
            alpha_tensor=alpha_tensor,
            b_tensor=b_tensor,
            sfb_tensor=sfb_tensor,
            bias_tensor=bias_tensor,
            b_ptrs=b_ptrs,
            sfb_ptrs=sfb_ptrs,
            d_col_tensor=outputs["d_col_tensor"],
            sfd_row_tensor=outputs["sfd_row_tensor"],
            sfd_col_tensor=outputs["sfd_col_tensor"],
            amax_tensor=outputs["amax_tensor"],
            norm_const_tensor=norm_const_tensor,
            prob_tensor=prob_tensor,
            linear_offset=linear_offset,
            geglu_alpha=geglu_alpha,
            glu_clamp_max=glu_clamp_max,
            glu_clamp_min=glu_clamp_min,
            situ_beta1=situ_beta1,
            situ_beta2=situ_beta2,
            current_stream=current_stream,
            scheduler_counter_tensor=scheduler_counter_tensor,
            streaming_signal_workspace=streaming_signal_workspace,
        )
    return outputs


def _normalize_glu_call(call: GluCall) -> tuple[GluCall, GroupedGemmBackend]:
    from cudnn.gemm.cutedsl.grouped.unfused._bf16_api import _validate_pointer_tensor

    call = replace(
        call,
        acc_dtype=_convert_to_cutlass_data_type(call.acc_dtype) if call.acc_dtype is not None else cutlass.Float32,
        c_dtype=_convert_to_cutlass_data_type(call.c_dtype) if call.c_dtype is not None else cutlass.BFloat16,
        d_dtype=_convert_to_cutlass_data_type(call.d_dtype) if call.d_dtype is not None else cutlass.BFloat16,
        b_dtype=_convert_to_cutlass_data_type(call.b_dtype) if call.b_dtype is not None else None,
    )

    validate_glu_layout(call.glu_layout)
    if call.act_func not in ("swiglu", "geglu", "situglu"):
        raise ValueError(f"act_func must be 'swiglu', 'geglu', or 'situglu', got {call.act_func}")
    if call.act_func == "situglu":
        if not math.isfinite(call.situ_beta1) or call.situ_beta1 <= 0.0:
            raise ValueError(f"situ_beta1 must be finite and positive, got {call.situ_beta1}")
        if not math.isfinite(call.situ_beta2) or call.situ_beta2 <= 0.0:
            raise ValueError(f"situ_beta2 must be finite and positive, got {call.situ_beta2}")
        if get_device_type() == "rubin":
            raise NotImplementedError("Rubin grouped GEMM GLU does not support situglu")

    is_dense = call.b_tensor is not None
    is_discrete = call.b_ptrs is not None
    if is_dense and is_discrete:
        raise ValueError("Provide either (b_tensor, sfb_tensor) or (b_ptrs, sfb_ptrs), not both")
    if not is_dense and not is_discrete:
        raise ValueError("Must provide either (b_tensor, sfb_tensor) or (b_ptrs, sfb_ptrs)")
    a_shape = get_shape(call.a_tensor)
    if len(a_shape) not in (2, 3) or (len(a_shape) == 3 and a_shape[2] != 1):
        raise ValueError(f"a_tensor must have shape (m, k) or (m, k, 1), got {a_shape}")

    valid_m, k = a_shape[:2]
    if is_dense:
        b_full_shape = get_shape(call.b_tensor)
        if len(b_full_shape) != 3:
            raise ValueError(f"b_tensor must have shape (n, k, experts), got " f"{b_full_shape}")
        if is_canonical_b(call.b_tensor):
            num_experts, n_full, b_k = b_full_shape
        else:
            n_full, b_k, num_experts = b_full_shape
        if b_k != k:
            raise ValueError(f"b_tensor K dimension ({b_k}) must match a_tensor ({k})")
        defining_b_dtype = call.b_tensor.dtype
        b_shape = None
        weight_mode = MoEWeightMode.DENSE
        if call.n is not None or call.b_dtype is not None:
            raise ValueError("Dense mode forbids n and b_dtype")
    else:
        num_experts = _validate_pointer_tensor(call.b_ptrs, "b_ptrs")
        if call.n is None or call.b_dtype is None:
            raise ValueError("n and b_dtype are required for discrete mode")
        n_full = call.n
        defining_b_dtype = call.b_dtype
        b_shape = (n_full, k)
        weight_mode = MoEWeightMode.DISCRETE

    backend = select_grouped_gemm_backend(
        operation="grouped_gemm_glu_sm100",
        a_dtype=call.a_tensor.dtype,
        b_dtype=defining_b_dtype,
        scale_controls=(
            ("sfa_tensor", call.sfa_tensor),
            ("sfb_tensor", call.sfb_tensor),
            ("sfb_ptrs", call.sfb_ptrs),
            ("norm_const_tensor", call.norm_const_tensor),
            ("sf_vec_size", call.sf_vec_size if call.sf_vec_size != 16 else None),
            ("sf_fp8_dtype_override", call.sf_fp8_dtype_override),
            (
                "discrete_col_sfd",
                call.discrete_col_sfd if call.discrete_col_sfd else None,
            ),
        ),
        block_scaled_dtype_pairs=_block_scaled_dtype_pairs(),
    )

    linear_offset = call.linear_offset
    if linear_offset is None:
        linear_offset = 1.0 if call.act_func == "geglu" else 0.0

    normalized = replace(
        call,
        vector_f32=(backend is GroupedGemmBackend.BLOCK_SCALED) if call.vector_f32 is None else call.vector_f32,
        linear_offset=linear_offset,
        weight_mode=weight_mode,
        b_shape=b_shape,
        num_experts=num_experts,
    )
    if backend is GroupedGemmBackend.BLOCK_SCALED:
        return normalized, backend

    if detect_framework(call.a_tensor) == "torch":
        check_canonical_contiguous(call.a_tensor, call.b_tensor, call.prob_tensor)
    elif len(a_shape) == 2:
        raise ValueError("Canonical BF16 layouts require torch tensors")
    if call.use_single_group_runtime_offsets:
        raise ValueError("use_single_group_runtime_offsets is supported only by the block-scaled kernel")
    if call.prob_tensor is None:
        raise ValueError("prob_tensor is required for BF16")
    if call.cd_major != "n":
        raise ValueError(f"cd_major must be 'n', got {call.cd_major}")
    if normalized.c_dtype not in (cutlass.BFloat16, cutlass.Float16, cutlass.Float32):
        raise ValueError(f"c_dtype must be BF16, FP16, or FP32, got {normalized.c_dtype}")
    if normalized.d_dtype not in (cutlass.BFloat16, cutlass.Float16, cutlass.Float32):
        raise ValueError(f"d_dtype must be BF16, FP16, or FP32, got {normalized.d_dtype}")
    if call.m_aligned != 256:
        raise ValueError(f"m_aligned must be 256, got {call.m_aligned}")
    if valid_m % 256 != 0:
        raise ValueError(f"a_tensor M dimension must be 256-aligned, got {valid_m}")
    if n_full <= 0 or n_full % 64 != 0:
        raise ValueError(f"N must be positive and divisible by 64, got {n_full}")
    if get_shape(call.prob_tensor) not in ((valid_m,), (valid_m, 1, 1)):
        raise ValueError(f"prob_tensor must have shape {(valid_m,)} or {(valid_m, 1, 1)}, got " f"{get_shape(call.prob_tensor)}")
    if call.bias_tensor is not None and get_shape(call.bias_tensor) != (
        n_full,
        num_experts,
    ):
        raise ValueError(f"bias_tensor must have shape {(n_full, num_experts)}, got " f"{get_shape(call.bias_tensor)}")
    if is_discrete:
        if get_device(call.b_ptrs) != get_device(call.a_tensor):
            raise ValueError(f"b_ptrs must be on the same device as a_tensor " f"({get_device(call.a_tensor)}), got {get_device(call.b_ptrs)}")
        offsets_shape = get_shape(call.padded_offsets)
        if len(offsets_shape) == 1 and num_experts != offsets_shape[0]:
            raise ValueError(f"b_ptrs length mismatch: expected {offsets_shape[0]}, " f"got {num_experts}")
    if not cuda_is_available():
        raise RuntimeError("CUDA is not available")
    major, minor = get_compute_capability()
    compute_capability = major * 10 + minor
    if call.arch == "sm90":
        if backend is not GroupedGemmBackend.BF16:
            raise NotImplementedError("The SM90 grouped GEMM GLU supports BF16 operands only (no scale factors)")
        if not has_wgmma(major):
            raise RuntimeError(f"The SM90 grouped GEMM GLU requires SM90 (WGMMA), found SM{compute_capability}")
    elif not has_tcgen05(major):
        raise RuntimeError(f"GroupedGemmGluSm100 requires SM100+ with tcgen05 (not cc 12.x), found SM{compute_capability}")
    if call.act_func == "situglu" and compute_capability not in (100, 103):
        raise NotImplementedError(f"Grouped GEMM GLU does not support situglu on SM{compute_capability} (requires SM100/SM103)")
    return normalized, backend


def _glu_stride_order(tensor: torch.Tensor) -> Tuple[int, ...]:
    strides = get_strides(tensor)
    shape = get_shape(tensor)
    return tuple(
        index
        for index, _ in sorted(
            enumerate(strides),
            key=lambda item: (item[1], shape[item[0]]),
        )
    )


def _glu_allocate_output(framework: str, shape: tuple, stride: tuple, dtype, device, current_stream: Optional[cuda.CUstream]):
    if framework == "torch":
        import torch

        # On the launch stream: a block freed with work pending on another stream must not back an output that the
        # kernel writes on current_stream.
        with _torch_stream_context(current_stream, device):
            return torch.empty_strided(shape, stride, dtype=framework_dtype(dtype, "torch"), device=device)
    import jax
    import jax.numpy as jnp

    # n-major C-contiguous; the extent-1 batch dim's stride is unobservable.
    # The kernel writes into this buffer on the launch stream; materialize it first.
    return jax.block_until_ready(jnp.empty(shape, dtype=framework_dtype(dtype, "jax"), device=device))


# Operand-metadata key -> compiled API and output allocation parameters. One entry per
# distinct (operand metadata, config).
_glu_wrapper_memo: dict = {}


def _glu_tensor_signature(tensor: Optional[torch.Tensor], *, dynamic_m: bool = False) -> tuple:
    if tensor is None:
        return (None, None, None, None)
    device = get_device(tensor)
    shape = (None, *get_shape(tensor)[1:]) if dynamic_m else get_shape(tensor)
    return (
        shape,
        _glu_stride_order(tensor),
        _convert_to_cutlass_data_type(tensor.dtype),
        (device.type, device.index),
    )


def _glu_bf16_execute(api, framework: str, streaming_signal_workspace, **kwargs) -> None:
    """The BF16 launch: on the caller's signal workspace with streaming_signal_capacity (SM90), else on per-call scratch."""
    with kernel_range(f"grouped_gemm_glu_{api._ARCH}"):
        if streaming_signal_workspace is not None:
            api.execute(_workspace=streaming_signal_workspace, **kwargs)
        else:
            execute_with_wrapper_workspace(api, framework, **kwargs)


def _grouped_gemm_glu_bf16_call(call: GluCall, memo_key: Optional[tuple] = None) -> TupleDict:
    framework = detect_framework(call.a_tensor)
    a_shape = get_shape(call.a_tensor)
    valid_m = a_shape[0]
    if call.weight_mode == MoEWeightMode.DENSE:
        n_full = b_nkl(call.b_tensor)[0]
    else:
        n_full = call.n
    n_out = n_full // 2
    canonical = len(a_shape) == 2

    def _allocate_output(cols, dtype):
        return _glu_allocate_output(framework, *row_major_layout(valid_m, cols, canonical), dtype, call.a_tensor.device, call.current_stream)

    c_tensor = _allocate_output(n_full, call.c_dtype)
    d_tensor = _allocate_output(n_out, call.d_dtype)

    overlap_margin = int(os.getenv("CUDNNFE_CLUSTER_OVERLAP_MARGIN", "0"))
    workspace_bytes = (128 * call.num_experts if call.weight_mode == MoEWeightMode.DISCRETE else 0) + (4 if call.use_dynamic_sched else 0)
    situ_beta1_cache_signature = float(call.situ_beta1) if call.act_func == "situglu" else None
    cache_key = backend_cache_key(
        GroupedGemmBackend.BF16,
        call.arch,
        call.glu_layout,
        call.weight_mode,
        call.act_func,
        situ_beta1_cache_signature,
        _glu_tensor_signature(call.a_tensor, dynamic_m=True),
        _glu_tensor_signature(call.b_tensor),
        call.b_shape,
        call.b_dtype,
        _glu_tensor_signature(c_tensor, dynamic_m=True),
        _glu_tensor_signature(d_tensor, dynamic_m=True),
        _glu_tensor_signature(call.alpha_tensor),
        _glu_tensor_signature(call.bias_tensor),
        _glu_tensor_signature(call.padded_offsets),
        _glu_tensor_signature(call.prob_tensor, dynamic_m=True),
        (_glu_tensor_signature(call.b_ptrs) if call.b_ptrs is not None else None),
        call.acc_dtype,
        call.c_dtype,
        call.d_dtype,
        call.mma_tiler_mn,
        call.cluster_shape_mn,
        call.vector_f32,
        call.m_aligned,
        call.generate_c,
        call.b_major,
        call.use_dynamic_sched,
        # The SM90 schedule is a function of the shapes and tile in this key plus the forced one.
        schedule_override(),
        tuple(sorted(_glu_streaming_options(call).items())),
        workspace_bytes,
        ((get_device(call.a_tensor).type, get_device(call.a_tensor).index)),
        overlap_margin,
    )

    if cache_key in _cache_of_GroupedGemmGluSm100Objects:
        api = _cache_of_GroupedGemmGluSm100Objects[cache_key]
    else:
        api = (_GroupedGemmGluSm90 if call.arch == "sm90" else GroupedGemmGluSm100)(
            sample_a=call.a_tensor,
            glu_layout=call.glu_layout,
            sample_c=c_tensor,
            sample_d=d_tensor,
            sample_sfa=None,
            sample_padded_offsets=call.padded_offsets,
            sample_alpha=call.alpha_tensor,
            sample_d_col=None,
            sample_b=call.b_tensor,
            sample_sfb=None,
            sample_bias=call.bias_tensor,
            num_experts=(call.num_experts if call.weight_mode == MoEWeightMode.DISCRETE else None),
            b_shape=call.b_shape,
            b_dtype=call.b_dtype,
            sample_sfd_row=None,
            sample_sfd_col=None,
            sample_amax=None,
            sample_norm_const=None,
            sample_prob=call.prob_tensor,
            acc_dtype=call.acc_dtype,
            mma_tiler_mn=call.mma_tiler_mn,
            cluster_shape_mn=call.cluster_shape_mn,
            sf_vec_size=16,
            vector_f32=call.vector_f32,
            m_aligned=call.m_aligned,
            discrete_col_sfd=False,
            act_func=call.act_func,
            situ_beta1=call.situ_beta1,
            b_major=call.b_major,
            use_dynamic_sched=call.use_dynamic_sched,
            generate_c=call.generate_c,
            **_glu_streaming_options(call),
        )
        if not api.check_support():
            raise RuntimeError("Unsupported BF16 configuration")
        api.compile()
        _cache_of_GroupedGemmGluSm100Objects[cache_key] = api

    if memo_key is not None:
        _glu_wrapper_memo[memo_key] = (api, framework, valid_m, n_full, n_out, call.c_dtype, call.d_dtype)

    _glu_bf16_execute(
        api,
        framework,
        call.streaming_signal_workspace,
        a_tensor=call.a_tensor,
        c_tensor=c_tensor,
        d_tensor=d_tensor,
        sfa_tensor=None,
        padded_offsets=call.padded_offsets,
        alpha_tensor=call.alpha_tensor,
        b_tensor=call.b_tensor,
        sfb_tensor=None,
        bias_tensor=call.bias_tensor,
        b_ptrs=call.b_ptrs,
        sfb_ptrs=None,
        d_col_tensor=None,
        sfd_row_tensor=None,
        sfd_col_tensor=None,
        amax_tensor=None,
        norm_const_tensor=None,
        prob_tensor=call.prob_tensor,
        linear_offset=call.linear_offset,
        geglu_alpha=call.geglu_alpha,
        glu_clamp_max=call.glu_clamp_max,
        glu_clamp_min=call.glu_clamp_min,
        situ_beta1=call.situ_beta1,
        situ_beta2=call.situ_beta2,
        current_stream=call.current_stream,
    )
    return TupleDict(
        c_tensor=c_tensor if call.generate_c else None,
        d_tensor=d_tensor,
        d_col_tensor=None,
        amax_tensor=None,
        sfd_row_tensor=None,
        sfd_col_tensor=None,
    )


def _grouped_gemm_glu_wrapper(
    op_class: type,
    a_tensor: torch.Tensor,
    sfa_tensor: Optional[torch.Tensor],
    padded_offsets: torch.Tensor,
    alpha_tensor: torch.Tensor,
    b_tensor: Optional[torch.Tensor] = None,
    sfb_tensor: Optional[torch.Tensor] = None,
    bias_tensor: Optional[torch.Tensor] = None,
    b_ptrs: Optional[torch.Tensor] = None,
    sfb_ptrs: Optional[torch.Tensor] = None,
    n: Optional[int] = None,
    b_dtype: Optional[torch.dtype] = None,
    b_major: str = "k",
    norm_const_tensor: Optional[torch.Tensor] = None,
    prob_tensor: Optional[torch.Tensor] = None,
    acc_dtype: Optional[torch.dtype] = None,
    c_dtype: Optional[torch.dtype] = None,
    d_dtype: Optional[torch.dtype] = None,
    cd_major: str = "n",
    mma_tiler_mn: Optional[Tuple[int, int]] = None,
    cluster_shape_mn: Optional[Tuple[int, int]] = None,
    sf_vec_size: int = 16,
    vector_f32: Optional[bool] = None,
    m_aligned: int = 256,
    discrete_col_sfd: bool = False,
    act_func: str = "swiglu",
    linear_offset: Optional[float] = None,
    geglu_alpha: float = 1.702,
    glu_clamp_max: float = 7.0,
    glu_clamp_min: float = -7.0,
    situ_beta1: float = 4.0,
    situ_beta2: float = 25.0,
    use_dynamic_sched: bool = False,
    use_single_group_runtime_offsets: bool = False,
    current_stream: Optional[cuda.CUstream] = None,
    generate_c: bool = False,
    sf_fp8_dtype_override: Optional[Literal["e5m3"]] = None,
    *,
    scheduler_counter_tensor: Optional[torch.Tensor] = None,
    glu_layout: str = "interleaved_32",
    streaming_signal_capacity: Optional[int] = None,
    streaming_signal_workspace: Optional[torch.Tensor] = None,
    device_layout: bool = False,
    use_pdl: bool = False,
    launch_pdl_dependents_at_entry: bool = False,
    compact_sfa_sf_warp: bool = False,
    producer_is_pdl_primary: bool = False,
) -> TupleDict:
    """Dispatch grouped GEMM GLU with metadata caching.

    Block-scaled inputs also accept row-major A (m, k), B (experts, n, k),
    prob (m,), and contiguous SFA/SFB buffers containing already MMA-packed bytes.
    A 2-D A selects 2-D C/D/D_col and physical contiguous 6-D SFD outputs.
    BF16 torch inputs accept the same A, B, and prob layouts.
    Canonical MXFP8 JAX arrays and tracers (dense b_tensor with sfa_tensor)
    dispatch to grouped_gemm_glu_jax_sm100, including under jax.jit. Set
    sf_vec_size=32 and an explicit FP8 d_dtype; unsupported options raise.
    glu_layout selects persistent branch order for B, bias, SFB, and saved C.
    The default interleaved_32 preserves the existing layout. With Torch tensors,
    gate_then_up accepts contiguous gate and up halves on SM100/103 for swiglu,
    geglu, and situglu, and on SM107 for swiglu.
    scheduler_counter_tensor optionally supplies a caller-owned CUDA int32 counter
    for dense dynamic scheduling. Initialize it to zero on the execution stream
    before each call; use distinct counters for overlapping invocations and GEMMs.

    Streaming input (block-scaled on SM100 and SM107, dense weights, use_dynamic_sched=True; see
    docs/operations/moe/streaming_signal_contract.md, section 4c):
    streaming_signal_capacity lets a concurrent producer release A and SFA one 256-row
    M tile at a time through signal[] in streaming_signal_workspace, a caller-owned
    CUDA uint8 buffer of streaming_signal_workspace_offsets(streaming_signal_capacity=,
    num_experts=)["total_bytes"] bytes that the caller resets before every call
    (reset_streaming_signal_workspace); the wrapper never allocates or resets it.
    device_layout lets the producer also write padded_offsets (the view layout[1:]).
    use_pdl launches the GEMM as the programmatic dependent of the kernel before it
    (no amax is allocated, so nothing is enqueued ahead of the GEMM);
    launch_pdl_dependents_at_entry lets the GEMM's own dependent launch at entry;
    producer_is_pdl_primary (with streaming_signal_capacity and launch_pdl_dependents_at_entry) keeps that release at
    entry. Without it the signal GEMM releases after each CTA's last claim: a kernel that lets its dependents launch must
    not then wait on a grid that may still need SMs. Set it only when the producer is this GEMM's programmatic primary
    on the same stream (every producer CTA is resident or done before the GEMM launches).
    compact_sfa_sf_warp takes sfa_tensor as compact E8M0 rows [M, K / 32] (MXFP8,
    K % 512 == 0; on SM107 also NVFP4 E4M3 rows [M, K / 16]). The defaults leave the
    call and its compiled kernel unchanged.
    """
    check_streaming_signal_workspace(streaming_signal_workspace, None if streaming_signal_capacity is None else 0, a_tensor, "streaming_signal_capacity")
    check_streaming_signal_capacity(streaming_signal_capacity, a_tensor)
    validate_glu_layout(glu_layout)
    mma_tiler_mn = _default_mma_tiler(mma_tiler_mn, op_class._ARCH)
    if glu_layout != "interleaved_32" and detect_framework(a_tensor) != "torch":
        raise NotImplementedError("gate_then_up GLU currently supports torch inputs only")
    if glu_layout == "gate_then_up":
        n_full = b_nkl(b_tensor)[0] if b_tensor is not None else n
        if n_full is not None and n_full % 256:
            raise NotImplementedError("gate_then_up GLU requires each gate/up branch N divisible by 128; padding is not implicit")
    streaming_options = streaming_kernel_options(
        streaming_signal_capacity=streaming_signal_capacity,
        device_layout=device_layout,
        use_pdl=use_pdl,
        launch_pdl_dependents_at_entry=launch_pdl_dependents_at_entry,
        compact_sfa_sf_warp=compact_sfa_sf_warp,
        producer_is_pdl_primary=producer_is_pdl_primary,
    )
    if detect_framework(a_tensor) == "jax":
        reject_streaming_options(streaming_options, "with JAX arrays")
    if b_tensor is not None and detect_framework(a_tensor) == "jax":
        from ..canonical_jax import check_jax_wrapper_options
        from .jax_api import grouped_gemm_glu_jax_sm100

        if op_class._ARCH == "sm90":
            raise NotImplementedError("The SM90 grouped GEMM GLU supports torch tensors only")
        check_jax_wrapper_options(
            acc_dtype=acc_dtype,
            cd_major=cd_major,
            sf_vec_size=sf_vec_size,
            vector_f32=vector_f32,
            m_aligned=m_aligned,
            current_stream=current_stream,
            bias_tensor=bias_tensor,
            b_ptrs=b_ptrs,
            sfb_ptrs=sfb_ptrs,
            b_major=b_major,
            use_dynamic_sched=use_dynamic_sched,
            use_single_group_runtime_offsets=use_single_group_runtime_offsets,
            sf_fp8_dtype_override=sf_fp8_dtype_override,
            scheduler_counter_tensor=scheduler_counter_tensor,
            sf_vec_sizes=(16, 32),
        )
        return grouped_gemm_glu_jax_sm100(
            a_tensor=a_tensor,
            b_tensor=b_tensor,
            sfa_tensor=sfa_tensor,
            sfb_tensor=sfb_tensor,
            padded_offsets=padded_offsets,
            alpha_tensor=alpha_tensor,
            prob_tensor=prob_tensor,
            norm_const_tensor=norm_const_tensor,
            c_dtype=c_dtype if c_dtype is not None else cutlass.BFloat16,
            d_dtype=d_dtype if d_dtype is not None else cutlass.BFloat16,
            mma_tiler_mn=mma_tiler_mn,
            cluster_shape_mn=cluster_shape_mn,
            discrete_col_sfd=discrete_col_sfd,
            act_func=act_func,
            linear_offset=linear_offset,
            geglu_alpha=geglu_alpha,
            glu_clamp_max=glu_clamp_max,
            glu_clamp_min=glu_clamp_min,
            generate_c=generate_c,
            sf_vec_size=sf_vec_size,
            situ_beta1=situ_beta1,
            situ_beta2=situ_beta2,
        )
    # Hot-loop memo; see wrapper_operand_meta for the rationale. Everything
    # from here to api.execute() is derivation -- dtype resolution, GluCall construction,
    # normalization, and the op cache-key rebuild -- and is a pure function of the
    # operands' metadata plus the scalar config, both of which are in the key below.
    # A hit skips the derivation, never a check: api.execute() still validates every
    # operand, including the data pointers the key deliberately omits. linear_offset is
    # excluded on purpose (it is not part of the op cache key either) and passed through.
    memo_key = (
        op_class,
        type(a_tensor),
        wrapper_operand_meta(a_tensor),
        wrapper_operand_meta(scheduler_counter_tensor),
        wrapper_operand_meta(sfa_tensor),
        wrapper_operand_meta(padded_offsets),
        wrapper_operand_meta(alpha_tensor),
        wrapper_operand_meta(b_tensor),
        wrapper_operand_meta(sfb_tensor),
        wrapper_operand_meta(bias_tensor),
        wrapper_operand_meta(b_ptrs),
        wrapper_operand_meta(sfb_ptrs),
        wrapper_operand_meta(norm_const_tensor),
        wrapper_operand_meta(prob_tensor),
        n,
        b_dtype,
        b_major,
        acc_dtype,
        c_dtype,
        d_dtype,
        cd_major,
        None if mma_tiler_mn is None else tuple(mma_tiler_mn),
        None if cluster_shape_mn is None else tuple(cluster_shape_mn),
        sf_vec_size,
        sf_fp8_dtype_override,
        vector_f32,
        m_aligned,
        discrete_col_sfd,
        act_func,
        geglu_alpha,
        glu_clamp_max,
        glu_clamp_min,
        situ_beta1,
        situ_beta2,
        use_dynamic_sched,
        use_single_group_runtime_offsets,
        generate_c,
        glu_layout,
        schedule_override(),
        streaming_signal_capacity,
        bool(device_layout),
        bool(use_pdl),
        bool(launch_pdl_dependents_at_entry),
        bool(compact_sfa_sf_warp),
        streaming_signal_workspace is not None,
        bool(producer_is_pdl_primary),
        os.getenv("CUDNNFE_CLUSTER_OVERLAP_MARGIN", "0"),
        os.getenv("CUDNN_FE_GROUPED_GEMM_DYNAMIC_MNKL", "1") != "0",
    )
    memo = _glu_wrapper_memo.get(memo_key)
    if memo is not None and memo[0].backend is GroupedGemmBackend.BF16:
        api, framework, valid_m, n_full, n_out, memo_c_dtype, memo_d_dtype = memo
        canonical = len(get_shape(a_tensor)) == 2
        c_out = _glu_allocate_output(framework, *row_major_layout(valid_m, n_full, canonical), memo_c_dtype, a_tensor.device, current_stream)
        d_out = _glu_allocate_output(framework, *row_major_layout(valid_m, n_out, canonical), memo_d_dtype, a_tensor.device, current_stream)
        _glu_bf16_execute(
            api,
            framework,
            streaming_signal_workspace,
            a_tensor=a_tensor,
            c_tensor=c_out,
            d_tensor=d_out,
            sfa_tensor=None,
            padded_offsets=padded_offsets,
            alpha_tensor=alpha_tensor,
            b_tensor=b_tensor,
            sfb_tensor=None,
            bias_tensor=bias_tensor,
            b_ptrs=b_ptrs,
            sfb_ptrs=None,
            d_col_tensor=None,
            sfd_row_tensor=None,
            sfd_col_tensor=None,
            amax_tensor=None,
            norm_const_tensor=None,
            prob_tensor=prob_tensor,
            linear_offset=linear_offset,
            geglu_alpha=geglu_alpha,
            glu_clamp_max=glu_clamp_max,
            glu_clamp_min=glu_clamp_min,
            situ_beta1=situ_beta1,
            situ_beta2=situ_beta2,
            current_stream=current_stream,
        )
        return TupleDict(
            c_tensor=c_out if generate_c else None,
            d_tensor=d_out,
            d_col_tensor=None,
            amax_tensor=None,
            sfd_row_tensor=None,
            sfd_col_tensor=None,
        )

    if memo is not None:
        return glu_block_scaled_run(
            *memo,
            a_tensor=a_tensor,
            sfa_tensor=sfa_tensor,
            padded_offsets=padded_offsets,
            alpha_tensor=alpha_tensor,
            b_tensor=b_tensor,
            sfb_tensor=sfb_tensor,
            bias_tensor=bias_tensor,
            b_ptrs=b_ptrs,
            sfb_ptrs=sfb_ptrs,
            norm_const_tensor=norm_const_tensor,
            prob_tensor=prob_tensor,
            linear_offset=linear_offset,
            geglu_alpha=geglu_alpha,
            glu_clamp_max=glu_clamp_max,
            glu_clamp_min=glu_clamp_min,
            situ_beta1=situ_beta1,
            situ_beta2=situ_beta2,
            current_stream=current_stream,
            scheduler_counter_tensor=scheduler_counter_tensor,
            streaming_signal_workspace=streaming_signal_workspace,
        )

    call = GluCall(
        glu_layout=glu_layout,
        a_tensor=a_tensor,
        scheduler_counter_tensor=scheduler_counter_tensor,
        sfa_tensor=sfa_tensor,
        padded_offsets=padded_offsets,
        alpha_tensor=alpha_tensor,
        b_tensor=b_tensor,
        sfb_tensor=sfb_tensor,
        bias_tensor=bias_tensor,
        b_ptrs=b_ptrs,
        sfb_ptrs=sfb_ptrs,
        n=n,
        b_dtype=b_dtype,
        b_major=b_major,
        norm_const_tensor=norm_const_tensor,
        prob_tensor=prob_tensor,
        acc_dtype=acc_dtype,
        c_dtype=c_dtype,
        d_dtype=d_dtype,
        cd_major=cd_major,
        mma_tiler_mn=mma_tiler_mn,
        cluster_shape_mn=cluster_shape_mn,
        sf_vec_size=sf_vec_size,
        sf_fp8_dtype_override=sf_fp8_dtype_override,
        vector_f32=vector_f32,
        m_aligned=m_aligned,
        discrete_col_sfd=discrete_col_sfd,
        act_func=act_func,
        linear_offset=linear_offset,
        geglu_alpha=geglu_alpha,
        glu_clamp_max=glu_clamp_max,
        glu_clamp_min=glu_clamp_min,
        situ_beta1=situ_beta1,
        situ_beta2=situ_beta2,
        use_dynamic_sched=use_dynamic_sched,
        use_single_group_runtime_offsets=use_single_group_runtime_offsets,
        current_stream=current_stream,
        generate_c=generate_c,
        arch=op_class._ARCH,
        streaming_signal_capacity=streaming_signal_capacity,
        streaming_signal_workspace=streaming_signal_workspace,
        device_layout=device_layout,
        use_pdl=use_pdl,
        launch_pdl_dependents_at_entry=launch_pdl_dependents_at_entry,
        compact_sfa_sf_warp=compact_sfa_sf_warp,
        producer_is_pdl_primary=producer_is_pdl_primary,
    )
    framework = detect_framework(a_tensor)
    if framework not in ("torch", "jax"):
        raise ValueError(f"Unsupported tensor framework '{framework}' for grouped_gemm_glu_wrapper_sm100; pass torch tensors or JAX arrays")
    if framework == "jax":
        if b_tensor is not None:
            raise ValueError(_JAX_DENSE_B_ERROR)
        if bias_tensor is not None:
            raise ValueError(_JAX_BIAS_ERROR)
    call, backend = _normalize_glu_call(call)
    validate_scheduler_counter(
        scheduler_counter_tensor,
        a_tensor,
        backend is GroupedGemmBackend.BLOCK_SCALED and b_tensor is not None and use_dynamic_sched,
    )
    if backend is GroupedGemmBackend.BF16:
        if op_class._ARCH != "sm90":  # the SM90 BF16 kernel takes the input signal (section 4d of the contract)
            reject_streaming_options(streaming_options, "by the BF16 GLU backend")
        return _grouped_gemm_glu_bf16_call(call, memo_key)
    if framework == "jax":
        raise ValueError(_JAX_BLOCK_SCALED_ERROR)
    return _grouped_gemm_glu_block_scaled_call(call, memo_key)


@cpp_launched(env=LAUNCHER_ENV, stream="current_stream")
@wrapper_on_operand_device
def grouped_gemm_glu_wrapper_sm100(
    a_tensor: torch.Tensor,
    sfa_tensor: Optional[torch.Tensor],
    padded_offsets: torch.Tensor,
    alpha_tensor: torch.Tensor,
    b_tensor: Optional[torch.Tensor] = None,
    sfb_tensor: Optional[torch.Tensor] = None,
    bias_tensor: Optional[torch.Tensor] = None,
    b_ptrs: Optional[torch.Tensor] = None,
    sfb_ptrs: Optional[torch.Tensor] = None,
    n: Optional[int] = None,
    b_dtype: Optional[torch.dtype] = None,
    b_major: str = "k",
    norm_const_tensor: Optional[torch.Tensor] = None,
    prob_tensor: Optional[torch.Tensor] = None,
    acc_dtype: Optional[torch.dtype] = None,
    c_dtype: Optional[torch.dtype] = None,
    d_dtype: Optional[torch.dtype] = None,
    cd_major: str = "n",
    mma_tiler_mn: Tuple[int, int] = (256, 256),
    cluster_shape_mn: Optional[Tuple[int, int]] = None,
    sf_vec_size: int = 16,
    vector_f32: Optional[bool] = None,
    m_aligned: int = 256,
    discrete_col_sfd: bool = False,
    act_func: str = "swiglu",
    linear_offset: Optional[float] = None,
    geglu_alpha: float = 1.702,
    glu_clamp_max: float = 7.0,
    glu_clamp_min: float = -7.0,
    situ_beta1: float = 4.0,
    situ_beta2: float = 25.0,
    use_dynamic_sched: bool = False,
    use_single_group_runtime_offsets: bool = False,
    current_stream: Optional[cuda.CUstream] = None,
    generate_c: bool = False,
    sf_fp8_dtype_override: Optional[Literal["e5m3"]] = None,
    *,
    scheduler_counter_tensor: Optional[torch.Tensor] = None,
    glu_layout: str = "interleaved_32",
    streaming_signal_capacity: Optional[int] = None,
    streaming_signal_workspace: Optional[torch.Tensor] = None,
    device_layout: bool = False,
    use_pdl: bool = False,
    launch_pdl_dependents_at_entry: bool = False,
    compact_sfa_sf_warp: bool = False,
    producer_is_pdl_primary: bool = False,
) -> TupleDict:
    """Dispatch grouped GEMM GLU with metadata caching.

    Block-scaled inputs also accept row-major A (m, k), B (experts, n, k),
    prob (m,), and contiguous SFA/SFB buffers containing already MMA-packed bytes.
    A 2-D A selects 2-D C/D/D_col and physical contiguous 6-D SFD outputs.
    BF16 torch inputs accept the same A, B, and prob layouts.
    Canonical MXFP8 JAX arrays and tracers (dense b_tensor with sfa_tensor)
    dispatch to grouped_gemm_glu_jax_sm100, including under jax.jit. Set
    sf_vec_size=32 and an explicit FP8 d_dtype; unsupported options raise.
    glu_layout selects persistent branch order for B, bias, SFB, and saved C.
    The default interleaved_32 preserves the existing layout. gate_then_up accepts
    contiguous gate and up halves and remaps them inside the SM100/103 kernel.
    scheduler_counter_tensor optionally supplies a caller-owned CUDA int32 counter
    for dense dynamic scheduling. Initialize it to zero on the execution stream
    before each call; use distinct counters for overlapping invocations and GEMMs.

    Streaming input (block-scaled on SM100 and SM107, dense weights, use_dynamic_sched=True; see
    docs/operations/moe/streaming_signal_contract.md, section 4c):
    streaming_signal_capacity lets a concurrent producer release A and SFA one 256-row
    M tile at a time through signal[] in streaming_signal_workspace, a caller-owned
    CUDA uint8 buffer of streaming_signal_workspace_offsets(streaming_signal_capacity=,
    num_experts=)["total_bytes"] bytes that the caller resets before every call
    (reset_streaming_signal_workspace); the wrapper never allocates or resets it.
    device_layout lets the producer also write padded_offsets (the view layout[1:]).
    use_pdl launches the GEMM as the programmatic dependent of the kernel before it
    (no amax is allocated, so nothing is enqueued ahead of the GEMM);
    launch_pdl_dependents_at_entry lets the GEMM's own dependent launch at entry.
    compact_sfa_sf_warp takes sfa_tensor as compact E8M0 rows [M, K / 32] (MXFP8,
    K % 512 == 0; on SM107 also NVFP4 E4M3 rows [M, K / 16]). The defaults leave the
    call and its compiled kernel unchanged.
    """
    return _grouped_gemm_glu_wrapper(GroupedGemmGluSm100, **locals())


class _GroupedGemmGluSm90(GroupedGemmGluSm100):
    """:class:`GroupedGemmGluSm100` on SM90 (Hopper): the same arguments and lifecycle, running the SM90 BF16 GLU kernel
    (``glu_layout`` "interleaved_32" or "gate_then_up").

    Private: ``cudnn.ops.grouped_gemm_glu_forward`` is the public entry point on SM90.
    """

    _ARCH = "sm90"
    supports_glu_layouts = GLU_LAYOUTS
    supports_gate_then_up_precisions = ("bf16",)
    # gate_then_up runs every SM90 tile and schedule: no preferred tile (SM100's (256, 256) is not an SM90 tile).
    preferred_gate_then_up_mma_tiler = None


@cudnn_api(stability="experimental")
def grouped_gemm_glu_forward(
    a_tensor: torch.Tensor,
    sfa_tensor: Optional[torch.Tensor],
    padded_offsets: torch.Tensor,
    alpha_tensor: torch.Tensor,
    b_tensor: Optional[torch.Tensor] = None,
    sfb_tensor: Optional[torch.Tensor] = None,
    bias_tensor: Optional[torch.Tensor] = None,
    b_ptrs: Optional[torch.Tensor] = None,
    sfb_ptrs: Optional[torch.Tensor] = None,
    n: Optional[int] = None,
    b_dtype: Optional[torch.dtype] = None,
    b_major: str = "k",
    norm_const_tensor: Optional[torch.Tensor] = None,
    prob_tensor: Optional[torch.Tensor] = None,
    acc_dtype: Optional[torch.dtype] = None,
    c_dtype: Optional[torch.dtype] = None,
    d_dtype: Optional[torch.dtype] = None,
    cd_major: str = "n",
    mma_tiler_mn: Optional[Tuple[int, int]] = None,
    cluster_shape_mn: Optional[Tuple[int, int]] = None,
    sf_vec_size: int = 16,
    vector_f32: Optional[bool] = None,
    m_aligned: int = 256,
    discrete_col_sfd: bool = False,
    act_func: str = "swiglu",
    linear_offset: Optional[float] = None,
    geglu_alpha: float = 1.702,
    glu_clamp_max: float = 7.0,
    glu_clamp_min: float = -7.0,
    situ_beta1: float = 4.0,
    situ_beta2: float = 25.0,
    use_dynamic_sched: Optional[bool] = None,
    use_single_group_runtime_offsets: bool = False,
    current_stream: Optional[cuda.CUstream] = None,
    generate_c: bool = False,
    sf_fp8_dtype_override: Optional[Literal["e5m3"]] = None,
    *,
    scheduler_counter_tensor: Optional[torch.Tensor] = None,
    glu_layout: str = "interleaved_32",
    streaming_signal_capacity: Optional[int] = None,
    streaming_signal_workspace: Optional[torch.Tensor] = None,
    device_layout: bool = False,
    use_pdl: bool = False,
    launch_pdl_dependents_at_entry: bool = False,
    compact_sfa_sf_warp: bool = False,
    producer_is_pdl_primary: bool = False,
) -> TupleDict:
    """MoE grouped GEMM fused with a GLU (SwiGLU / GeGLU) epilogue, on SM90 or SM100-class (tcgen05) GPUs.

    The arguments and outputs are those of ``grouped_gemm_glu_wrapper_sm100`` (see
    docs/operations/gemm_fusions/grouped_gemm_glu.md), and the call runs on the GPU that holds ``a_tensor``:

    - SM100-class GPUs (tcgen05) run ``grouped_gemm_glu_wrapper_sm100``, BF16 or block-scaled; ``mma_tiler_mn=None``
      selects (256, 256) and ``use_dynamic_sched=None`` the static scheduler.
    - SM90 GPUs run the Hopper (WGMMA) BF16 kernel with the dynamic scheduler; ``mma_tiler_mn=None`` lets it pick the
      tile with its warp-group schedule. Arguments it does not implement raise ``ValueError`` naming the parameter.

    The streaming input keywords are those of ``grouped_gemm_glu_wrapper_sm100`` (docs/operations/moe/
    streaming_signal_contract.md, sections 4c and 4d), with the same caller-owned ``streaming_signal_workspace``. On SM90
    the BF16 kernel takes ``streaming_signal_capacity``, ``device_layout``, ``use_pdl`` and
    ``launch_pdl_dependents_at_entry`` (CTA tile M 128, cluster (2, 1)); with ``streaming_signal_capacity`` the dependent
    is released once each CTA's claims have ended, not at entry. ``compact_sfa_sf_warp`` and ``producer_is_pdl_primary``
    raise ``ValueError``.

    Args:
        a_tensor: CUDA torch tensor, ``(M, K)`` activations with 256-row padded expert segments.
        padded_offsets: int32 or int64 ``(experts,)`` cumulative padded row ends.
        mma_tiler_mn: The CTA tile, or ``None`` for the architecture's default.
        use_dynamic_sched: ``True`` for the dynamic (atomic-counter) scheduler, ``False`` for the static one, ``None``
            for the architecture's default (static on SM100-class GPUs, dynamic on SM90).

    Returns:
        TupleDict with ``c_tensor`` (``None`` unless ``generate_c``), ``d_tensor``, ``d_col_tensor``, ``amax_tensor``,
        ``sfd_row_tensor`` and ``sfd_col_tensor``.

    Raises:
        ValueError: ``a_tensor`` is not a CUDA torch tensor, or an argument the GPU's kernel does not support.
        RuntimeError: the GPU is neither SM90 nor SM100-class.
    """
    args = dict(locals())
    major, minor = _operand_capability(a_tensor, "grouped_gemm_glu_forward")
    # Support checks, compile, the default stream and the launch follow the operand's GPU; the caller's device is restored.
    with device_context(a_tensor.device.index):
        if has_tcgen05(major):
            args["mma_tiler_mn"] = (256, 256) if mma_tiler_mn is None else mma_tiler_mn
            args["use_dynamic_sched"] = bool(use_dynamic_sched)
            return grouped_gemm_glu_wrapper_sm100(**args)
        if has_wgmma(major):
            _check_sm90_glu_arguments(args)
            args["use_dynamic_sched"] = True
            return _grouped_gemm_glu_wrapper(_GroupedGemmGluSm90, **args)
    raise RuntimeError(f"grouped_gemm_glu_forward requires an SM90 or SM100-class GPU; {a_tensor.device} is SM{major}{minor}")


def _operand_capability(a_tensor, name: str) -> Tuple[int, int]:
    """(major, minor) of the GPU holding ``a_tensor``; ValueError unless it is a CUDA torch tensor."""
    if detect_framework(a_tensor) != "torch" or not a_tensor.is_cuda:
        device = getattr(a_tensor, "device", None)
        raise ValueError(f"{name} takes CUDA torch tensors; got a_tensor of type {type(a_tensor).__name__} on {device}")
    if not cuda_is_available():
        raise RuntimeError("CUDA is not available")
    return get_compute_capability(a_tensor.device.index)


def _check_sm90_glu_arguments(args: dict) -> None:
    """Reject, by parameter name, what the SM90 BF16 GLU kernel does not implement."""
    for name in ("sfa_tensor", "sfb_tensor", "sfb_ptrs", "norm_const_tensor", "sf_fp8_dtype_override"):
        if args[name] is not None:
            raise ValueError(f"{name} (block-scaled inputs) is not supported on SM90, which runs BF16 operands only")
    for name in ("a_tensor", "b_tensor"):
        if args[name] is not None and _convert_to_cutlass_data_type(args[name].dtype) is not cutlass.BFloat16:
            raise ValueError(f"{name} dtype {args[name].dtype} is not supported on SM90, which runs BF16 operands only")
    if args["sf_vec_size"] != 16 or args["discrete_col_sfd"]:
        name = "sf_vec_size" if args["sf_vec_size"] != 16 else "discrete_col_sfd"
        raise ValueError(f"{name} (block-scaled inputs) is not supported on SM90, which runs BF16 operands only")
    if args["b_ptrs"] is not None:
        raise ValueError("b_ptrs (discrete weights) is not supported on SM90; pass dense b_tensor")
    if args["bias_tensor"] is not None:
        raise ValueError("bias_tensor is not supported on SM90")
    if args["b_major"] != "k":
        raise ValueError(f"b_major={args['b_major']!r} is not supported on SM90, which takes K-major B (b_major='k')")
    if args["act_func"] not in ("swiglu", "geglu"):
        raise ValueError(f"act_func={args['act_func']!r} is not supported on SM90; use 'swiglu' or 'geglu'")
    for name in ("c_dtype", "d_dtype"):
        if args[name] is not None and _convert_to_cutlass_data_type(args[name]) is cutlass.Float32:
            raise ValueError(f"{name}=float32 is not supported on SM90; use bfloat16 or float16")
    if args["vector_f32"]:
        raise ValueError("vector_f32=True is not supported on SM90")
    if args["use_dynamic_sched"] is False:
        raise ValueError("use_dynamic_sched=False is not supported on SM90, which runs the dynamic scheduler only")
    if args["use_single_group_runtime_offsets"]:
        raise ValueError("use_single_group_runtime_offsets=True is not supported on SM90")
    if args["scheduler_counter_tensor"] is not None:
        raise ValueError("scheduler_counter_tensor is not supported on SM90, whose kernel keeps its own tile counter")
    if args["compact_sfa_sf_warp"]:
        raise ValueError("compact_sfa_sf_warp (compact block-scaled SFA rows) is not supported on SM90, which runs BF16 operands only")
    if args["producer_is_pdl_primary"]:
        raise ValueError("producer_is_pdl_primary is not supported on SM90")


grouped_gemm_glu_wrapper_sm100.supports_glu_layouts = GLU_LAYOUTS
grouped_gemm_glu_wrapper_sm100.supports_gate_then_up_archs = GroupedGemmGluSm100.supports_gate_then_up_archs
grouped_gemm_glu_wrapper_sm100.supports_gate_then_up_sf_fp8_dtype_overrides = GroupedGemmGluSm100.supports_gate_then_up_sf_fp8_dtype_overrides
grouped_gemm_glu_wrapper_sm100.supports_gate_then_up_precisions = GroupedGemmGluSm100.supports_gate_then_up_precisions
grouped_gemm_glu_wrapper_sm100.supports_canonical_layouts = True
grouped_gemm_glu_wrapper_sm100.supports_bf16_canonical_layouts = True
grouped_gemm_glu_forward.supports_glu_layouts = GLU_LAYOUTS
grouped_gemm_glu_forward.supports_gate_then_up_precisions = GroupedGemmGluSm100.supports_gate_then_up_precisions
grouped_gemm_glu_forward.supports_canonical_layouts = True
grouped_gemm_glu_forward.supports_bf16_canonical_layouts = True


__all__ = ["GluCall", "GroupedGemmGluSm100", "grouped_gemm_glu_forward", "grouped_gemm_glu_wrapper_sm100"]

grouped_gemm_glu_wrapper_sm100.supports_external_scheduler_counter = True

grouped_gemm_glu_wrapper_sm100.preferred_gate_then_up_mma_tiler = GroupedGemmGluSm100.preferred_gate_then_up_mma_tiler
