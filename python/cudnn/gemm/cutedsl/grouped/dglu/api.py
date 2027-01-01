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

from dataclasses import dataclass, replace
import math

from ..backend_utils import (
    LAUNCHER_ENV,
    GroupedGemmBackend,
    _torch_stream_context,
    allocate_wrapper_workspace,
    backend_cache_key,
    block_scaled_sfd_tensors,
    on_operand_device,
    operand_device_index,
    row_major_layout,
    select_grouped_gemm_backend,
    wrapper_operand_meta,
    wrapper_workspace,
    reject_streaming_options,
    streaming_kernel_options,
    streaming_needs_static_shapes,
    wrapper_on_operand_device,
)
from ..moe_kernel_helpers import check_streaming_signal_capacity, check_streaming_signal_workspace
from contextlib import nullcontext
from ..canonical import b_nkl, check_canonical_contiguous, check_packed_sf, is_canonical_b, is_flat_sf, normalize_prob
from ..moe_utils import MoEWeightMode
from ..glu_layout import GLU_LAYOUTS, validate_glu_layout
from cuda.bindings import driver as cuda
import logging
import os
from typing import TYPE_CHECKING, Any, Literal, Tuple, Optional, overload

if TYPE_CHECKING:
    import torch

import cutlass

from cudnn._torch_stream import device_context
from cudnn.api_base import APIBase, TupleDict, ceil_div, get_device_type
from cudnn.datatypes import _convert_to_cutlass_data_type
from cudnn.cpp_launcher import cpp_launched
from cudnn.tensor_adapter import (
    cuda_is_available,
    detect_framework,
    default_stream,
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
    "use discrete mode (b_ptrs) with per-expert weight pointers"
)
_JAX_BLOCK_SCALED_ERROR = (
    "The block-scaled grouped GEMM dGLU backend is not expressible as JAX arrays "
    "(its scale-factor tensors use an MMA-interleaved layout with no row-major equivalent); "
    "only the BF16 backend supports JAX inputs"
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


from ._bf16_api import GroupedGemmDgluBf16API
from ._blockscaled_api import GroupedGemmDgluBlockScaledAPI


def _default_mma_tiler(mma_tiler_mn: Optional[Tuple[int, int]], arch: str) -> Tuple[int, int]:
    """The CTA tile when the caller gives none: (128, 256) for SM90 (Hopper kernel), else (256, 256)."""
    if mma_tiler_mn is not None:
        return tuple(mma_tiler_mn)
    return (128, 256) if arch == "sm90" else (256, 256)


@dataclass(frozen=True)
class DgluCall:
    """Immutable normalized input for dGLU dispatch, allocation, and caching."""

    a_tensor: torch.Tensor
    c_tensor: torch.Tensor
    sfa_tensor: Optional[torch.Tensor]
    padded_offsets: torch.Tensor
    alpha_tensor: torch.Tensor
    beta_tensor: torch.Tensor
    prob_tensor: Optional[torch.Tensor]
    dprob_tensor: Optional[torch.Tensor]
    b_tensor: Optional[torch.Tensor] = None
    sfb_tensor: Optional[torch.Tensor] = None
    generate_dbias: bool = False
    b_ptrs: Optional[torch.Tensor] = None
    sfb_ptrs: Optional[torch.Tensor] = None
    n: Optional[int] = None
    b_dtype: Optional[torch.dtype] = None
    b_major: str = "k"
    norm_const_tensor: Optional[torch.Tensor] = None
    acc_dtype: Optional[torch.dtype] = None
    d_dtype: Optional[torch.dtype] = None
    cd_major: str = "n"
    mma_tiler_mn: Tuple[int, int] = (256, 256)
    cluster_shape_mn: Optional[Tuple[int, int]] = None
    sf_vec_size: int = 16
    sf_fp8_dtype_override: Optional[Literal["e5m3"]] = None
    vector_f32: bool = False
    m_aligned: int = 256
    discrete_col_sfd: bool = False
    act_func: str = "dswiglu"
    linear_offset: Optional[float] = None
    geglu_alpha: float = 1.702
    glu_clamp_max: float = 7.0
    glu_clamp_min: float = -7.0
    situ_beta1: float = 4.0
    situ_beta2: float = 25.0
    epilogue_op: Optional[str] = None
    use_dynamic_sched: bool = False
    use_single_group_runtime_offsets: bool = False
    current_stream: Optional[cuda.CUstream] = None
    weight_mode: Optional[MoEWeightMode] = None
    b_shape: Optional[Tuple[int, ...]] = None
    num_experts: Optional[int] = None
    round_dgrad_to_input_dtype: bool = False
    activation_tensor: Optional[torch.Tensor] = None
    deterministic: bool = False
    glu_layout: str = "interleaved_32"
    generate_h: bool = False
    generate_d_col: bool = True
    arch: str = "sm100"
    streaming_signal_capacity: Optional[int] = None
    streaming_signal_workspace: Optional[torch.Tensor] = None
    use_pdl: bool = False
    launch_pdl_dependents_at_entry: bool = False
    compact_sfa_sf_warp: bool = False
    producer_is_pdl_primary: bool = False


_DGLU_STREAMING_OPTION_NAMES = ("streaming_signal_capacity", "use_pdl", "launch_pdl_dependents_at_entry", "compact_sfa_sf_warp", "producer_is_pdl_primary")


def _dglu_streaming_options(values) -> dict:
    """The dGLU streaming options set in ``values`` (a mapping, or a DgluCall), as kernel keyword arguments."""
    get = values.get if isinstance(values, dict) else lambda name: getattr(values, name)
    return streaming_kernel_options(**{name: get(name) for name in _DGLU_STREAMING_OPTION_NAMES})


class GroupedGemmDgluSm100(APIBase):
    """Stable public facade that selects the dGLU backend during support checking."""

    _ARCH = "sm100"

    supports_glu_layouts = GLU_LAYOUTS
    supports_gate_then_up_precisions = ("bf16", "nvfp4", "mxfp8")
    supports_gate_then_up_archs = ((10, 0), (10, 3), (10, 7))
    supports_gate_then_up_sf_fp8_dtype_overrides = ("e5m3",)

    # BF16 implementation
    @overload
    def __init__(
        self,
        sample_a: torch.Tensor,
        sample_c: torch.Tensor,
        sample_d_row: torch.Tensor,
        sample_d_col: None,
        sample_sfa: None,
        sample_padded_offsets: torch.Tensor,
        sample_alpha: torch.Tensor,
        sample_beta: torch.Tensor,
        sample_prob: torch.Tensor,
        sample_dprob: torch.Tensor,
        *args: Any,
        **kwargs: Any,
    ) -> None: ...

    # Block-scaled implementation
    @overload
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
        *args: Any,
        **kwargs: Any,
    ) -> None: ...

    def __init__(
        self,
        sample_a: torch.Tensor,
        sample_c: torch.Tensor,
        sample_d_row: torch.Tensor,
        sample_d_col: Optional[torch.Tensor],
        sample_sfa: Optional[torch.Tensor],
        sample_padded_offsets: torch.Tensor,
        sample_alpha: torch.Tensor,
        sample_beta: torch.Tensor,
        sample_prob: Optional[torch.Tensor],
        sample_dprob: Optional[torch.Tensor],
        sample_b: Optional[torch.Tensor] = None,
        sample_sfb: Optional[torch.Tensor] = None,
        sample_dbias: Optional[torch.Tensor] = None,
        num_experts: Optional[int] = None,
        b_shape: Optional[Tuple[int, ...]] = None,
        b_dtype: Optional[torch.dtype] = None,
        sample_sfd_row: Optional[torch.Tensor] = None,
        sample_sfd_col: Optional[torch.Tensor] = None,
        sample_amax: Optional[torch.Tensor] = None,
        sample_norm_const: Optional[torch.Tensor] = None,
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
        round_dgrad_to_input_dtype: bool = False,
        sample_activation: Optional[torch.Tensor] = None,
        _deterministic: bool = False,
        glu_layout: str = "interleaved_32",
        sample_h: Optional[torch.Tensor] = None,
        sample_sfh_col: Optional[torch.Tensor] = None,
        streaming_signal_capacity: Optional[int] = None,
        use_pdl: bool = False,
        launch_pdl_dependents_at_entry: bool = False,
        compact_sfa_sf_warp: bool = False,
        producer_is_pdl_primary: bool = False,
    ) -> None:
        super().__init__()
        validate_glu_layout(glu_layout)
        self.glu_layout = glu_layout
        self._pending_init_kwargs = dict(locals())
        self._pending_init_kwargs.pop("self")
        self._pending_init_kwargs.pop("__class__", None)
        framework = detect_framework(sample_a)
        if sample_a is not None and framework not in ("torch", "jax"):
            raise ValueError(f"Unsupported tensor framework '{framework}' for GroupedGemmDgluSm100; pass torch tensors or JAX arrays")
        if framework == "jax":
            reject_streaming_options(_dglu_streaming_options(self._pending_init_kwargs), "with JAX arrays")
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
                operation="grouped_gemm_dglu_sm100",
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
                    ("epilogue_op", kwargs["epilogue_op"] if kwargs["epilogue_op"] not in (None, "none", "identity") else None),
                    ("sample_h", kwargs["sample_h"]),
                    ("sample_sfh_col", kwargs["sample_sfh_col"]),
                ),
                block_scaled_dtype_pairs=_block_scaled_dtype_pairs(),
            )
            self.backend = backend
            self.linear_offset = kwargs["linear_offset"]
            if self.linear_offset is None:
                self.linear_offset = 1.0 if kwargs["act_func"] == "dgeglu" else 0.0
            if backend is GroupedGemmBackend.BF16:
                reject_streaming_options(streaming_kernel_options(compact_sfa_sf_warp=kwargs["compact_sfa_sf_warp"]), "by the BF16 dGLU backend")
                self._value_error_if(
                    kwargs["use_single_group_runtime_offsets"],
                    "use_single_group_runtime_offsets is supported only by the block-scaled kernel",
                )
                self._implementation = GroupedGemmDgluBf16API(
                    sample_a=kwargs["sample_a"],
                    sample_c=kwargs["sample_c"],
                    sample_d_row=kwargs["sample_d_row"],
                    sample_padded_offsets=kwargs["sample_padded_offsets"],
                    sample_alpha=kwargs["sample_alpha"],
                    sample_beta=kwargs["sample_beta"],
                    sample_prob=kwargs["sample_prob"],
                    sample_dprob=kwargs["sample_dprob"],
                    sample_b=kwargs["sample_b"],
                    sample_dbias=kwargs["sample_dbias"],
                    num_experts=kwargs["num_experts"],
                    b_shape=kwargs["b_shape"],
                    b_dtype=kwargs["b_dtype"],
                    acc_dtype=kwargs["acc_dtype"],
                    mma_tiler_mn=kwargs["mma_tiler_mn"],
                    cluster_shape_mn=kwargs["cluster_shape_mn"],
                    vector_f32=kwargs["vector_f32"],
                    m_aligned=kwargs["m_aligned"],
                    act_func=kwargs["act_func"],
                    b_major=kwargs["b_major"],
                    use_dynamic_sched=kwargs["use_dynamic_sched"],
                    geglu_alpha=kwargs["geglu_alpha"],
                    glu_clamp_max=kwargs["glu_clamp_max"],
                    glu_clamp_min=kwargs["glu_clamp_min"],
                    situ_beta1=kwargs["situ_beta1"],
                    situ_beta2=kwargs["situ_beta2"],
                    round_dgrad_to_input_dtype=kwargs["round_dgrad_to_input_dtype"],
                    sample_activation=kwargs["sample_activation"],
                    glu_layout=kwargs["glu_layout"],
                    _deterministic=kwargs["_deterministic"],
                    streaming_signal_capacity=kwargs["streaming_signal_capacity"],
                    use_pdl=kwargs["use_pdl"],
                    launch_pdl_dependents_at_entry=kwargs["launch_pdl_dependents_at_entry"],
                    arch=self._ARCH,
                    producer_is_pdl_primary=kwargs["producer_is_pdl_primary"],
                )
            elif self._ARCH == "sm90":
                raise NotImplementedError("The SM90 grouped GEMM dGLU supports BF16 operands only (no scale factors)")
            else:
                if detect_framework(kwargs["sample_a"]) == "jax":
                    raise ValueError(_JAX_BLOCK_SCALED_ERROR)
                block_kwargs = dict(kwargs)
                self._value_error_if(
                    block_kwargs.pop("sample_activation") is not None,
                    "activation output is supported only by the BF16 kernel",
                )
                self._value_error_if(
                    block_kwargs.pop("round_dgrad_to_input_dtype"),
                    "round_dgrad_to_input_dtype is supported only by the BF16 kernel",
                )
                # The block-scaled implementation is torch-native: hand it torch dtypes.
                block_kwargs["acc_dtype"] = framework_dtype(block_kwargs["acc_dtype"], "torch")
                if block_kwargs.get("b_dtype") is not None:
                    block_kwargs["b_dtype"] = framework_dtype(block_kwargs["b_dtype"], "torch")
                self._implementation = GroupedGemmDgluBlockScaledAPI(**block_kwargs)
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

    @on_operand_device
    def scratch_workspace_bytes(self) -> int:
        """Bytes of caller-owned, 128-byte-aligned scratch ``execute(workspace=)`` requires."""
        if self._implementation is None:
            self.check_support()
        return self._implementation.scratch_workspace_bytes()

    # BF16 implementation
    @overload
    def execute(
        self,
        a_tensor: torch.Tensor,
        c_tensor: torch.Tensor,
        d_row_tensor: torch.Tensor,
        d_col_tensor: None,
        sfa_tensor: None,
        padded_offsets: torch.Tensor,
        alpha_tensor: torch.Tensor,
        beta_tensor: torch.Tensor,
        prob_tensor: torch.Tensor,
        dprob_tensor: torch.Tensor,
        b_tensor: Optional[torch.Tensor] = None,
        *,
        sfb_tensor: None = None,
        sfb_ptrs: None = None,
        sfd_row_tensor: None = None,
        sfd_col_tensor: None = None,
        amax_tensor: None = None,
        norm_const_tensor: None = None,
        workspace: Any = None,
        activation_tensor: Optional[torch.Tensor] = None,
    ) -> None: ...

    # Block-scaled implementation
    @overload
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
        b_tensor: Optional[torch.Tensor] = None,
        *,
        sfb_tensor: Optional[torch.Tensor] = None,
        sfb_ptrs: Optional[torch.Tensor] = None,
        sfd_row_tensor: Optional[torch.Tensor] = None,
        sfd_col_tensor: Optional[torch.Tensor] = None,
        amax_tensor: Optional[torch.Tensor] = None,
        norm_const_tensor: Optional[torch.Tensor] = None,
        workspace: Any = None,
        h_tensor: Optional[torch.Tensor] = None,
        sfh_col_tensor: Optional[torch.Tensor] = None,
    ) -> None: ...

    @on_operand_device
    def execute(
        self,
        a_tensor: torch.Tensor,
        c_tensor: torch.Tensor,
        d_row_tensor: torch.Tensor,
        d_col_tensor: Optional[torch.Tensor],
        sfa_tensor: Optional[torch.Tensor],
        padded_offsets: torch.Tensor,
        alpha_tensor: torch.Tensor,
        beta_tensor: torch.Tensor,
        prob_tensor: Optional[torch.Tensor],
        dprob_tensor: Optional[torch.Tensor],
        b_tensor: Optional[torch.Tensor] = None,
        sfb_tensor: Optional[torch.Tensor] = None,
        dbias_tensor: Optional[torch.Tensor] = None,
        b_ptrs: Optional[torch.Tensor] = None,
        sfb_ptrs: Optional[torch.Tensor] = None,
        sfd_row_tensor: Optional[torch.Tensor] = None,
        sfd_col_tensor: Optional[torch.Tensor] = None,
        amax_tensor: Optional[torch.Tensor] = None,
        norm_const_tensor: Optional[torch.Tensor] = None,
        current_stream: Optional[cuda.CUstream] = None,
        activation_tensor: Optional[torch.Tensor] = None,
        *,
        workspace: Any = None,
        h_tensor: Optional[torch.Tensor] = None,
        sfh_col_tensor: Optional[torch.Tensor] = None,
    ) -> None:
        if self._implementation is None:
            raise RuntimeError("Kernel not compiled; call compile() first")
        if self.backend is GroupedGemmBackend.BF16:
            controls = (
                ("sfa_tensor", sfa_tensor),
                ("sfb_tensor", sfb_tensor),
                ("sfb_ptrs", sfb_ptrs),
                ("d_col_tensor", d_col_tensor),
                ("sfd_row_tensor", sfd_row_tensor),
                ("sfd_col_tensor", sfd_col_tensor),
                ("amax_tensor", amax_tensor),
                ("norm_const_tensor", norm_const_tensor),
                ("h_tensor", h_tensor),
                ("sfh_col_tensor", sfh_col_tensor),
            )
            forbidden = [name for name, value in controls if value is not None]
            if forbidden:
                raise ValueError(f"grouped_gemm_dglu_sm100: BF16 forbids scale control {forbidden[0]}")
            self._implementation.execute(
                a_tensor=a_tensor,
                c_tensor=c_tensor,
                d_row_tensor=d_row_tensor,
                padded_offsets=padded_offsets,
                alpha_tensor=alpha_tensor,
                beta_tensor=beta_tensor,
                prob_tensor=prob_tensor,
                dprob_tensor=dprob_tensor,
                b_tensor=b_tensor,
                b_ptrs=b_ptrs,
                dbias_tensor=dbias_tensor,
                linear_offset=self.linear_offset,
                current_stream=current_stream,
                workspace=workspace,
                activation_tensor=activation_tensor,
            )
        else:
            if activation_tensor is not None:
                raise ValueError("activation output is supported only by the BF16 kernel")
            self._implementation.execute(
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
                dbias_tensor=dbias_tensor,
                b_ptrs=b_ptrs,
                sfb_ptrs=sfb_ptrs,
                sfd_row_tensor=sfd_row_tensor,
                sfd_col_tensor=sfd_col_tensor,
                amax_tensor=amax_tensor,
                norm_const_tensor=norm_const_tensor,
                current_stream=current_stream,
                workspace=workspace,
                h_tensor=h_tensor,
                sfh_col_tensor=sfh_col_tensor,
            )
        self._is_supported = self._implementation._is_supported
        self._compiled_kernel = self._implementation._compiled_kernel


# --------------------------------------------------------------------------- #
#  Convenience wrapper with caching
# --------------------------------------------------------------------------- #

_logger = logging.getLogger(__name__)
_cache_of_GroupedGemmDgluSm100Objects = {}


def _grouped_gemm_dglu_block_scaled_call(call: DgluCall, memo_key: Optional[tuple] = None) -> TupleDict:
    """Convenience wrapper for grouped GEMM dGLU backward operation.

    Auto-detects dense vs. discrete mode based on which weight arguments
    are provided.

    Dense mode: provide ``b_tensor`` and ``sfb_tensor``.
    Discrete mode: provide ``b_ptrs``, ``sfb_ptrs``, ``n``, and ``b_dtype``.

    Compiled kernels are cached for reuse when called with the same configuration.

    Args:
        a_tensor: Input A tensor (valid_m, k, 1) -- gradient input
        c_tensor: Forward activations input (valid_m, n_out, 1)
        sfa_tensor: Scale factor A
        padded_offsets: End offset per expert after padding
        alpha_tensor: Per-group alpha scaling
        beta_tensor: Per-group beta scaling
        prob_tensor: Per-row probability (from forward)
        dprob_tensor: Gradient of probability (output, must be zero-initialized)
        b_tensor: (Dense) Weight B tensor (n, k, l)
        sfb_tensor: (Dense) Scale factor B
        generate_dbias: Optional flag to allocate and return dbias output
        b_ptrs: (Discrete) 1-D int64 device tensor of per-expert B data pointers
        sfb_ptrs: (Discrete) 1-D int64 device tensor of per-expert SFB data pointers
        n: (Discrete) B weight N dimension
        b_dtype: (Discrete) B weight data type
        b_major: (Discrete) B tensor major dimension ("k" or "n")
        norm_const_tensor: Optional normalization constant
        acc_dtype: Accumulator data type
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
        vector_f32: Use vectorized f32 for dSwiGLU and dGeGLU. K3-default
            dSiTU-GLU (``situ_beta1=4.0``) always uses its packed FP32x2
            specialization; non-default dSiTU-GLU uses scalar FP32.
        m_aligned: M alignment (must be 256)
        discrete_col_sfd: Generate discrete col-major scale factor tensor
        act_func: Activation function ("dswiglu", "dgeglu", or "dsituglu"; dSiTU-GLU requires SM100/SM103)
        linear_offset: Linear offset matching the forward GeGLU activation, i.e.
            the same value used by ``grouped_gemm_glu_wrapper_sm100`` so the
            backward gradients are mathematically consistent. Affects
            ``act_func == "dgeglu"``; ignored when ``act_func == "dswiglu"``.
            When ``None`` (default), the offset is chosen based on ``act_func``
            for backwards compatibility: ``1.0`` for ``"dgeglu"`` and ``0.0``
            for ``"dswiglu"``.
        geglu_alpha: Pre-sigmoid scaling factor for the GeGLU activation being
            differentiated. Must match the value used in the forward.
            Default ``1.702``. Ignored when ``act_func == "dswiglu"``.
        glu_clamp_max: Upper clamp limit applied to ``up`` and ``gate`` in the
            forward GeGLU; the same limit drives the gradient mask here.
            Default ``7.0``. Ignored when ``act_func == "dswiglu"``.
        glu_clamp_min: Lower clamp limit applied to ``up`` only in the forward
            GeGLU; the same limit drives the gradient mask here.
            Default ``-7.0``. Ignored when ``act_func == "dswiglu"``.
        situ_beta1: Positive finite gate tanh scale for dSiTU-GLU. Default
            ``4.0``. Compile-time specialization and part of the cache key.
        situ_beta2: Positive finite up-branch tanh scale for dSiTU-GLU. Default
            ``25.0``. Compile-time specialization and part of the cache key.
        epilogue_op: Optional epilogue operation. Valid: None, "none", "identity", "relu", "srelu"
        use_dynamic_sched: Enable dynamic tile scheduling for load balancing
        current_stream: CUDA stream

    Returns:
        TupleDict with keys: d_row_tensor, d_col_tensor, dprob_tensor,
            dbias_tensor, amax_tensor, sfd_row_tensor, sfd_col_tensor,
            and h_tensor, sfh_col_tensor with ``generate_h``
    """
    import torch

    from cudnn.gemm.cutedsl.discrete_grouped.discrete_kernel_utils import _require_pointer_tensor

    a_tensor = call.a_tensor
    c_tensor = call.c_tensor
    sfa_tensor = call.sfa_tensor
    padded_offsets = call.padded_offsets
    alpha_tensor = call.alpha_tensor
    beta_tensor = call.beta_tensor
    prob_tensor = call.prob_tensor
    dprob_tensor = call.dprob_tensor
    b_tensor = call.b_tensor
    sfb_tensor = call.sfb_tensor
    generate_dbias = call.generate_dbias
    b_ptrs = call.b_ptrs
    sfb_ptrs = call.sfb_ptrs
    n = call.n
    b_major = call.b_major
    norm_const_tensor = call.norm_const_tensor
    cd_major = call.cd_major
    # The block-scaled path is torch-native (torch-only allocations and kernels);
    # the normalized call carries canonical (cutlass) dtypes, so map them back.
    acc_dtype = framework_dtype(call.acc_dtype, "torch")
    d_dtype = framework_dtype(call.d_dtype, "torch")
    b_dtype = framework_dtype(call.b_dtype, "torch") if call.b_dtype is not None else None
    mma_tiler_mn = call.mma_tiler_mn
    cluster_shape_mn = call.cluster_shape_mn
    sf_vec_size = call.sf_vec_size
    sf_fp8_dtype_override = call.sf_fp8_dtype_override
    vector_f32 = call.vector_f32
    m_aligned = call.m_aligned
    discrete_col_sfd = call.discrete_col_sfd
    act_func = call.act_func
    linear_offset = call.linear_offset
    geglu_alpha = call.geglu_alpha
    glu_clamp_max = call.glu_clamp_max
    glu_clamp_min = call.glu_clamp_min
    situ_beta1 = call.situ_beta1
    situ_beta2 = call.situ_beta2
    epilogue_op = call.epilogue_op
    use_dynamic_sched = call.use_dynamic_sched
    use_single_group_runtime_offsets = call.use_single_group_runtime_offsets

    # Resolve linear_offset default: None means "use the activation-derived
    # default" (1.0 for dgeglu, 0.0 for dswiglu).
    if linear_offset is None:
        linear_offset = 1.0 if act_func == "dgeglu" else 0.0
    device_type = get_device_type()
    activation_cache_signature = None
    if act_func == "dgeglu":
        activation_cache_signature = (
            float(linear_offset),
            float(geglu_alpha),
            float(glu_clamp_max),
            float(glu_clamp_min),
        )
    elif act_func == "dsituglu":
        activation_cache_signature = (float(situ_beta1), float(situ_beta2))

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
        n_weight, _, l = b_nkl(b_tensor, b_major)
    else:
        weight_mode = MoEWeightMode.DISCRETE
        _require_pointer_tensor(b_ptrs, "b_ptrs")
        num_experts = b_ptrs.shape[0]
        _require_pointer_tensor(sfb_ptrs, "sfb_ptrs", num_experts)
        if n is None or b_dtype is None:
            raise ValueError("n and b_dtype are required for discrete mode")
        n_weight = n
        k_logical = k_physical * 2 if b_dtype in (torch.float4_e2m1fn_x2, torch.uint8) else k_physical
        b_shape = (n_weight, k_logical)
        l = num_experts

    if call.glu_layout == "gate_then_up" and n_weight % 128:
        raise ValueError("gate_then_up dGLU requires each gate/up half to be divisible by 128; padding is not implicit")
    n_out = 2 * n_weight
    logical_k = k_physical * 2 if a_tensor.dtype in (torch.float4_e2m1fn_x2, torch.uint8) else k_physical
    check_packed_sf(sfa_tensor, sfb_tensor, valid_m, n_weight, l, ceil_div(ceil_div(logical_k, sf_vec_size), 4))

    _logger.debug("grouped_gemm_dglu_wrapper_sm100: Creating output tensors")

    if cd_major != "n":
        raise ValueError(f"cd_major must be 'n', got {cd_major}")
    is_fp8_config = a_tensor.dtype in (torch.float8_e4m3fn, torch.float8_e5m2) and sfa_tensor.dtype in (torch.float8_e8m0fnu, torch.float8_e4m3fn)
    sf_dtype = sfa_tensor.dtype if is_fp8_config else None
    outputs = dglu_block_scaled_outputs(
        valid_m,
        n_out,
        l,
        d_dtype,
        sf_dtype,
        sf_vec_size,
        generate_dbias,
        dprob_tensor,
        a_tensor.device,
        call.current_stream,
        a_tensor.ndim == 2,
        call.generate_h,
        call.generate_d_col,
        generate_amax=not call.use_pdl,
    )
    d_row_tensor, d_col_tensor, _, dbias_tensor, amax_tensor, sfd_row_tensor, sfd_col_tensor, *_ = outputs
    deterministic = call.deterministic

    if valid_m == 0:
        _logger.debug("grouped_gemm_dglu_wrapper_sm100: valid_m is zero, skipping kernel execution")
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

    streaming_options = _dglu_streaming_options(call)
    use_full_dynamic = is_dense and os.environ.get("CUDNN_FE_GROUPED_GEMM_DYNAMIC_MNKL", "1") != "0" and not streaming_needs_static_shapes(streaming_options)
    sfa_signature = (
        dynamic_tensor_signature(sfa_tensor)
        if use_full_dynamic or is_flat_sf(sfa_tensor)
        else dynamic_m_tensor_signature(sfa_tensor, (sfa_tensor.shape[4], 1) if sfa_tensor is not None else None, dynamic_stride_dims=(5,))
    )

    if is_dense:
        cache_key = (
            device_type,
            weight_mode,
            act_func,
            activation_cache_signature,
            epilogue_op,
            use_full_dynamic,
            a_tensor.shape[1:] if not use_full_dynamic else None,
            l if use_full_dynamic else tuple(b_tensor.shape),
            c_tensor.shape[1:] if not use_full_dynamic else None,
            a_tensor.dtype,
            b_tensor.dtype,
            c_tensor.dtype,
            stride_order(a_tensor),
            stride_order(b_tensor),
            stride_order(c_tensor),
            *sfa_signature,
            *tensor_signature(alpha_tensor),
            *tensor_signature(beta_tensor),
            *(dynamic_m_tensor_signature(prob_tensor, (1, 1)) if not use_full_dynamic else dynamic_tensor_signature(prob_tensor)),
            *(dynamic_m_tensor_signature(dprob_tensor, (1, 1)) if not use_full_dynamic else dynamic_tensor_signature(dprob_tensor)),
            # dbias keeps its full shape even under full dynamic: its compiled descriptor bakes n, and
            # nothing else in this key carries n (the B entry is l).
            *tensor_signature(dbias_tensor),
            *(dynamic_tensor_signature(sfb_tensor) if use_full_dynamic else tensor_signature(sfb_tensor)),
            norm_const_tensor.shape if norm_const_tensor is not None else None,
            norm_const_tensor.stride() if norm_const_tensor is not None else None,
            norm_const_tensor.dtype if norm_const_tensor is not None else None,
            tuple(padded_offsets.shape),
            tuple(padded_offsets.stride()),
            padded_offsets.dtype,
            acc_dtype,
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
        )
    else:
        cache_key = (
            device_type,
            weight_mode,
            act_func,
            activation_cache_signature,
            epilogue_op,
            *dynamic_m_tensor_signature(a_tensor, tuple(a_tensor.shape[1:]), dynamic_stride_dims=(2,)),
            b_shape,
            b_dtype,
            *dynamic_m_tensor_signature(c_tensor, tuple(c_tensor.shape[1:]), dynamic_stride_dims=(2,)),
            *sfa_signature,
            *tensor_signature(alpha_tensor),
            *tensor_signature(beta_tensor),
            *dynamic_m_tensor_signature(prob_tensor, (1, 1)),
            *dynamic_m_tensor_signature(dprob_tensor, (1, 1)),
            *tensor_signature(dbias_tensor),
            *tensor_signature(norm_const_tensor),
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

    cache_key = (
        *cache_key,
        call.glu_layout,
        is_flat_sf(sfa_tensor),
        is_flat_sf(sfb_tensor),
        b_major if is_canonical_b(b_tensor) else None,
        tuple(sorted(streaming_options.items())),
        int(os.getenv("CUDNNFE_CLUSTER_OVERLAP_MARGIN", "0")),
    )
    if deterministic:  # the kernel writes per-N-tile slots instead of dprob; key on their count
        from ..dsrelu.api import _dprob_n_slots

        cache_key = (*cache_key, "deterministic", _dprob_n_slots(n_weight, mma_tiler_mn, cluster_shape_mn, True))
    if call.generate_h:
        cache_key = (*cache_key, "h")
    if not call.generate_d_col:
        cache_key = (*cache_key, "no_d_col")

    # ---- Cache lookup or create + compile ----
    if cache_key in _cache_of_GroupedGemmDgluSm100Objects:
        _logger.debug("grouped_gemm_dglu_wrapper_sm100: Using cached object")
        api = _cache_of_GroupedGemmDgluSm100Objects[cache_key]
    else:
        _logger.debug("grouped_gemm_dglu_wrapper_sm100: Creating new object")
        dprob_kernel_tensor = _dglu_dprob_slots(call, n_weight, valid_m) if deterministic else dprob_tensor
        if is_dense:
            api = GroupedGemmDgluSm100(
                sample_a=a_tensor,
                sample_c=c_tensor,
                sample_d_row=d_row_tensor,
                sample_d_col=d_col_tensor,
                sample_sfa=sfa_tensor,
                sample_padded_offsets=padded_offsets,
                sample_alpha=alpha_tensor,
                sample_beta=beta_tensor,
                sample_prob=prob_tensor,
                sample_dprob=dprob_kernel_tensor,
                sample_dbias=dbias_tensor,
                sample_b=b_tensor,
                sample_sfb=sfb_tensor,
                sample_sfd_row=sfd_row_tensor,
                sample_sfd_col=sfd_col_tensor,
                sample_amax=amax_tensor,
                sample_norm_const=norm_const_tensor,
                acc_dtype=acc_dtype,
                mma_tiler_mn=mma_tiler_mn,
                cluster_shape_mn=cluster_shape_mn,
                sf_vec_size=sf_vec_size,
                sf_fp8_dtype_override=sf_fp8_dtype_override,
                vector_f32=vector_f32,
                m_aligned=m_aligned,
                discrete_col_sfd=discrete_col_sfd,
                act_func=act_func,
                b_major=b_major,
                epilogue_op=epilogue_op,
                use_dynamic_sched=use_dynamic_sched,
                use_single_group_runtime_offsets=use_single_group_runtime_offsets,
                linear_offset=linear_offset,
                geglu_alpha=geglu_alpha,
                glu_clamp_max=glu_clamp_max,
                glu_clamp_min=glu_clamp_min,
                situ_beta1=situ_beta1,
                situ_beta2=situ_beta2,
                _deterministic=deterministic,
                glu_layout=call.glu_layout,
                sample_h=outputs.get("h_tensor"),
                sample_sfh_col=outputs.get("sfh_col_tensor"),
                **streaming_options,
            )
        else:
            api = GroupedGemmDgluSm100(
                sample_a=a_tensor,
                sample_c=c_tensor,
                sample_d_row=d_row_tensor,
                sample_d_col=d_col_tensor,
                sample_sfa=sfa_tensor,
                sample_padded_offsets=padded_offsets,
                sample_alpha=alpha_tensor,
                sample_beta=beta_tensor,
                sample_prob=prob_tensor,
                sample_dprob=dprob_kernel_tensor,
                sample_dbias=dbias_tensor,
                num_experts=num_experts,
                b_shape=b_shape,
                b_dtype=b_dtype,
                sample_sfd_row=sfd_row_tensor,
                sample_sfd_col=sfd_col_tensor,
                sample_amax=amax_tensor,
                sample_norm_const=norm_const_tensor,
                acc_dtype=acc_dtype,
                mma_tiler_mn=mma_tiler_mn,
                cluster_shape_mn=cluster_shape_mn,
                sf_vec_size=sf_vec_size,
                sf_fp8_dtype_override=sf_fp8_dtype_override,
                vector_f32=vector_f32,
                m_aligned=m_aligned,
                discrete_col_sfd=discrete_col_sfd,
                act_func=act_func,
                b_major=b_major,
                epilogue_op=epilogue_op,
                use_dynamic_sched=use_dynamic_sched,
                use_single_group_runtime_offsets=use_single_group_runtime_offsets,
                linear_offset=linear_offset,
                geglu_alpha=geglu_alpha,
                glu_clamp_max=glu_clamp_max,
                glu_clamp_min=glu_clamp_min,
                situ_beta1=situ_beta1,
                situ_beta2=situ_beta2,
                _deterministic=deterministic,
                glu_layout=call.glu_layout,
                sample_h=outputs.get("h_tensor"),
                sample_sfh_col=outputs.get("sfh_col_tensor"),
                **streaming_options,
            )

        if not api.check_support():
            raise RuntimeError("Unsupported configuration")
        api.compile()
        _cache_of_GroupedGemmDgluSm100Objects[cache_key] = api

    memo = (api, valid_m, n_out, l, d_dtype, sf_dtype, generate_dbias)
    if memo_key is not None:
        _dglu_wrapper_memo[memo_key] = memo
    return dglu_block_scaled_run(*memo, call, outputs)


def dglu_block_scaled_outputs(
    valid_m,
    n_out,
    l,
    d_dtype,
    sf_dtype,
    sf_vec_size,
    generate_dbias,
    dprob_tensor,
    device,
    current_stream,
    canonical=False,
    generate_h=False,
    generate_d_col=True,
    generate_amax=True,
) -> TupleDict:
    import torch

    # Allocate on the launch stream, like the BF16 path: amax and dbias are accumulated into, so
    # their initialization must be ordered before the kernel, and the caching allocator must see
    # every output as used on the stream the kernel writes it on.
    with _torch_stream_context(current_stream, device):
        sfd_row_tensor = sfd_col_tensor = amax_tensor = dbias_tensor = None
        if sf_dtype is not None:
            sfd_row_tensor, sfd_col_tensor = block_scaled_sfd_tensors(valid_m, n_out, sf_dtype, sf_vec_size, device, canonical)
            if not generate_d_col:
                sfd_col_tensor = None
        if generate_amax and d_dtype in (torch.bfloat16, torch.float16):
            amax_tensor = torch.full((l, 2, 1), float("-inf"), dtype=torch.float32, device=device)
        if generate_dbias:
            dbias_tensor = torch.zeros((l, n_out, 1), dtype=torch.bfloat16, device=device)
        d_layout = row_major_layout(valid_m, n_out, canonical)
        h_outputs = {}
        if generate_h:
            h_outputs = dict(
                h_tensor=torch.empty_strided(*row_major_layout(valid_m, n_out // 2, canonical), dtype=d_dtype, device=device),
                sfh_col_tensor=torch.empty((valid_m * (n_out // 2) // 32,), dtype=torch.float8_e8m0fnu, device=device),
            )
        return TupleDict(
            d_row_tensor=torch.empty_strided(*d_layout, dtype=d_dtype, device=device),
            d_col_tensor=torch.empty_strided(*d_layout, dtype=d_dtype, device=device) if generate_d_col else None,
            dprob_tensor=dprob_tensor,
            dbias_tensor=dbias_tensor,
            amax_tensor=amax_tensor,
            sfd_row_tensor=sfd_row_tensor,
            sfd_col_tensor=sfd_col_tensor,
            **h_outputs,
        )


def dglu_block_scaled_run(api, valid_m, n_out, l, d_dtype, sf_dtype, generate_dbias, call: DgluCall, outputs: Optional[TupleDict] = None) -> TupleDict:
    """Allocate fresh outputs and execute with the current call operands."""
    if outputs is None:
        outputs = dglu_block_scaled_outputs(
            valid_m,
            n_out,
            l,
            d_dtype,
            sf_dtype,
            call.sf_vec_size,
            generate_dbias,
            call.dprob_tensor,
            call.a_tensor.device,
            call.current_stream,
            call.a_tensor.ndim == 2,
            call.generate_h,
            call.generate_d_col,
            generate_amax=not call.use_pdl,
        )
    dprob_slots = _dglu_dprob_slots(call, n_out // 2, valid_m) if call.deterministic else None
    api.execute(
        a_tensor=call.a_tensor,
        c_tensor=call.c_tensor,
        d_row_tensor=outputs["d_row_tensor"],
        d_col_tensor=outputs["d_col_tensor"],
        sfa_tensor=call.sfa_tensor,
        padded_offsets=call.padded_offsets,
        alpha_tensor=call.alpha_tensor,
        beta_tensor=call.beta_tensor,
        prob_tensor=call.prob_tensor,
        dprob_tensor=call.dprob_tensor if dprob_slots is None else dprob_slots,
        dbias_tensor=outputs["dbias_tensor"],
        b_tensor=call.b_tensor,
        sfb_tensor=call.sfb_tensor,
        b_ptrs=call.b_ptrs,
        sfb_ptrs=call.sfb_ptrs,
        sfd_row_tensor=outputs["sfd_row_tensor"],
        sfd_col_tensor=outputs["sfd_col_tensor"],
        amax_tensor=outputs["amax_tensor"],
        norm_const_tensor=call.norm_const_tensor,
        current_stream=call.current_stream,
        workspace=(
            call.streaming_signal_workspace
            if call.streaming_signal_capacity is not None
            else allocate_wrapper_workspace("torch", api.scratch_workspace_bytes(), call.a_tensor.device, call.current_stream)
        ),
        h_tensor=outputs.get("h_tensor"),
        sfh_col_tensor=outputs.get("sfh_col_tensor"),
    )
    if dprob_slots is not None:
        from ..dsrelu.api import _reduce_dprob_slots

        _reduce_dprob_slots(dprob_slots, normalize_prob(call.dprob_tensor)[1], call.current_stream)
    return outputs


def _dglu_dprob_slots(call: DgluCall, n_weight: int, valid_m: int):
    """Deterministic dprob scratch: one zeroed fp32 slot per (token, N-tile), zeroed on the launch stream."""
    import torch

    from ..backend_utils import _torch_stream_context
    from ..dsrelu.api import _dprob_n_slots

    n_slots = _dprob_n_slots(n_weight, call.mma_tiler_mn, call.cluster_shape_mn, True)
    with _torch_stream_context(call.current_stream, call.a_tensor.device):
        return torch.zeros((valid_m, n_slots, 1), dtype=torch.float32, device=call.a_tensor.device)


def _normalize_dglu_call(
    call: DgluCall,
) -> tuple[DgluCall, GroupedGemmBackend]:
    from cudnn.gemm.cutedsl.grouped.unfused._bf16_api import _validate_pointer_tensor

    call = replace(
        call,
        acc_dtype=_convert_to_cutlass_data_type(call.acc_dtype) if call.acc_dtype is not None else cutlass.Float32,
        d_dtype=_convert_to_cutlass_data_type(call.d_dtype) if call.d_dtype is not None else cutlass.BFloat16,
        b_dtype=_convert_to_cutlass_data_type(call.b_dtype) if call.b_dtype is not None else None,
    )

    validate_glu_layout(call.glu_layout)
    if call.act_func not in ("dswiglu", "dgeglu", "dsituglu"):
        raise ValueError(f"act_func must be 'dswiglu', 'dgeglu', or 'dsituglu', got {call.act_func}")
    if call.act_func == "dsituglu":
        if not math.isfinite(call.situ_beta1) or call.situ_beta1 <= 0.0:
            raise ValueError(f"situ_beta1 must be finite and positive, got {call.situ_beta1}")
        if not math.isfinite(call.situ_beta2) or call.situ_beta2 <= 0.0:
            raise ValueError(f"situ_beta2 must be finite and positive, got {call.situ_beta2}")
        if get_device_type() == "rubin":
            raise NotImplementedError("Rubin grouped GEMM dGLU does not support dsituglu")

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
            raise ValueError(f"b_tensor must have shape (n, k, experts), got {b_full_shape}")
        n_weight, b_k, num_experts = b_nkl(call.b_tensor, call.b_major)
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
        n_weight = call.n
        defining_b_dtype = call.b_dtype
        b_shape = (n_weight, k)
        weight_mode = MoEWeightMode.DISCRETE

    backend = select_grouped_gemm_backend(
        operation="grouped_gemm_dglu_sm100",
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
            (
                "epilogue_op",
                call.epilogue_op if call.epilogue_op not in (None, "none", "identity") else None,
            ),
            ("generate_h", call.generate_h or None),
            ("generate_d_col", None if call.generate_d_col else False),
        ),
        block_scaled_dtype_pairs=_block_scaled_dtype_pairs(),
    )
    linear_offset = call.linear_offset
    if linear_offset is None:
        linear_offset = 1.0 if call.act_func == "dgeglu" else 0.0
    normalized = replace(
        call,
        linear_offset=linear_offset,
        weight_mode=weight_mode,
        b_shape=b_shape,
        num_experts=num_experts,
    )
    if backend is GroupedGemmBackend.BLOCK_SCALED:
        if call.activation_tensor is not None:
            raise ValueError("activation output is supported only by the BF16 kernel")
        if call.round_dgrad_to_input_dtype:
            raise ValueError("round_dgrad_to_input_dtype is supported only by the BF16 kernel")
        return normalized, backend

    if detect_framework(call.a_tensor) == "torch":
        check_canonical_contiguous(call.a_tensor, call.b_tensor, call.prob_tensor)
    elif len(a_shape) == 2:
        raise ValueError("Canonical BF16 layouts require torch tensors")
    if call.activation_tensor is not None:
        if detect_framework(call.a_tensor) != "torch":
            raise ValueError("activation output currently requires torch tensors")
        if _convert_to_cutlass_data_type(call.c_tensor.dtype) != cutlass.BFloat16 or call.d_dtype != cutlass.BFloat16:
            raise ValueError("activation output requires BF16 C/D")

    if call.use_single_group_runtime_offsets:
        raise ValueError("use_single_group_runtime_offsets is supported only by the block-scaled kernel")
    if call.prob_tensor is None or call.dprob_tensor is None:
        raise ValueError("BF16 grouped GEMM dGLU requires prob_tensor and dprob_tensor")

    if call.cd_major != "n":
        raise ValueError(f"cd_major must be 'n', got {call.cd_major}")
    if call.d_dtype not in (cutlass.BFloat16, cutlass.Float16, cutlass.Float32):
        raise ValueError(f"d_dtype must be BF16, FP16, or FP32, got {call.d_dtype}")
    if call.m_aligned != 256:
        raise ValueError(f"m_aligned must be 256, got {call.m_aligned}")
    if valid_m % 256 != 0:
        raise ValueError(f"a_tensor M dimension must be 256-aligned, got {valid_m}")
    if n_weight <= 0 or n_weight % 32 != 0:
        raise ValueError(f"N must be positive and divisible by 32, got {n_weight}")
    two_n = 2 * n_weight
    if get_shape(call.c_tensor) not in ((valid_m, two_n), (valid_m, two_n, 1)):
        raise ValueError(f"c_tensor must have shape {(valid_m, two_n)} or {(valid_m, two_n, 1)}, got {get_shape(call.c_tensor)}")
    for name, tensor in (("prob_tensor", call.prob_tensor), ("dprob_tensor", call.dprob_tensor)):
        if get_shape(tensor) not in ((valid_m,), (valid_m, 1, 1)):
            raise ValueError(f"{name} must have shape {(valid_m,)} or {(valid_m, 1, 1)}, got {get_shape(tensor)}")
    if _convert_to_cutlass_data_type(call.dprob_tensor.dtype) is not cutlass.Float32:
        raise ValueError(f"dprob_tensor must have dtype torch.float32, got {call.dprob_tensor.dtype}")
    offsets_shape = get_shape(call.padded_offsets)
    if is_discrete and len(offsets_shape) == 1 and num_experts != offsets_shape[0]:
        raise ValueError(f"b_ptrs length mismatch: expected {offsets_shape[0]}, " f"got {num_experts}")
    if offsets_shape != (num_experts,):
        raise ValueError(f"padded_offsets length mismatch: expected {num_experts}, got {offsets_shape}")
    if get_shape(call.alpha_tensor) != (num_experts,):
        raise ValueError(f"alpha_tensor must have shape {(num_experts,)}, got {get_shape(call.alpha_tensor)}")
    if get_shape(call.beta_tensor) != (num_experts,):
        raise ValueError(f"beta_tensor must have shape {(num_experts,)}, got {get_shape(call.beta_tensor)}")
    if is_discrete:
        if get_device(call.b_ptrs) != get_device(call.a_tensor):
            raise ValueError(f"b_ptrs must be on the same device as a_tensor ({get_device(call.a_tensor)}), " f"got {get_device(call.b_ptrs)}")
    if not cuda_is_available():
        raise RuntimeError("CUDA is not available")
    major, minor = get_compute_capability()
    capability = major * 10 + minor
    if call.act_func == "dsituglu":
        if detect_framework(call.a_tensor) != "torch":
            raise NotImplementedError("BF16 dsituglu requires torch tensors")
        if (major, minor) not in ((10, 0), (10, 3)):
            raise NotImplementedError(f"BF16 dsituglu requires SM100/SM103, found SM{capability}")
    if call.arch == "sm90":
        if backend is not GroupedGemmBackend.BF16:
            raise NotImplementedError("The SM90 grouped GEMM dGLU supports BF16 operands only (no scale factors)")
        if not has_wgmma(major):
            raise RuntimeError(f"The SM90 grouped GEMM dGLU requires SM90 (WGMMA), found SM{capability}")
    elif not has_tcgen05(major):
        raise RuntimeError(f"GroupedGemmDgluSm100 requires SM100+ with tcgen05 (not cc 12.x), found SM{capability}")
    return normalized, backend


def _dglu_stride_order(tensor: torch.Tensor) -> Tuple[int, ...]:
    strides = get_strides(tensor)
    shape = get_shape(tensor)
    return tuple(
        index
        for index, _ in sorted(
            enumerate(strides),
            key=lambda item: (item[1], shape[item[0]]),
        )
    )


def _dglu_tensor_signature(tensor: Optional[torch.Tensor], *, dynamic_m: bool = False) -> tuple:
    if tensor is None:
        return (None, None, None, None)
    device = get_device(tensor)
    shape = (None, *get_shape(tensor)[1:]) if dynamic_m else get_shape(tensor)
    return (
        shape,
        _dglu_stride_order(tensor),
        _convert_to_cutlass_data_type(tensor.dtype),
        (device.type, device.index),
    )


def _dglu_allocate_outputs(framework, valid_m, two_n, d_dtype, generate_dbias, num_experts, a_tensor, current_stream):
    """Outputs for the BF16 dGLU path. dbias is zeroed because the kernel accumulates
    into it with atomic adds; d_row is written in full and only needs allocating."""
    if framework == "torch":
        import torch

        # _torch_stream_context is torch-only; other frameworks never enter it.
        with _torch_stream_context(current_stream, a_tensor.device):
            d_row_tensor = torch.empty_strided(
                *row_major_layout(valid_m, two_n, a_tensor.ndim == 2),
                dtype=framework_dtype(d_dtype, "torch"),
                device=a_tensor.device,
            )
            dbias_tensor = torch.zeros((num_experts, two_n, 1), dtype=torch.bfloat16, device=a_tensor.device) if generate_dbias else None
        return d_row_tensor, dbias_tensor

    import jax
    import jax.numpy as jnp

    # n-major C-contiguous outputs; the extent-1 batch dim's stride is unobservable.
    # The kernel writes into these buffers on the launch stream; materialize them first.
    d_row_tensor = jax.block_until_ready(jnp.empty((valid_m, two_n, 1), dtype=framework_dtype(d_dtype, "jax"), device=a_tensor.device))
    dbias_tensor = (
        jax.block_until_ready(jnp.zeros((num_experts, two_n, 1), dtype=framework_dtype(cutlass.BFloat16, "jax"), device=a_tensor.device))
        if generate_dbias
        else None
    )
    return d_row_tensor, dbias_tensor


# Operand-metadata key -> compiled API and output allocation parameters. One entry per
# distinct (operand metadata, config).
_dglu_wrapper_memo: dict = {}


def _dglu_bf16_workspace(api, framework, streaming_signal_workspace, device, launch_stream):
    """The BF16 launch's workspace: the caller's signal workspace with streaming_signal_capacity, else wrapper scratch."""
    if streaming_signal_workspace is not None:
        return nullcontext(streaming_signal_workspace)
    return wrapper_workspace(framework, api.scratch_workspace_bytes(), device, launch_stream)


def _grouped_gemm_dglu_bf16_call(call: DgluCall, memo_key: Optional[tuple] = None) -> TupleDict:
    if call.deterministic and call.activation_tensor is not None:
        # execute() sees the scratch slots, but the reduction writes the caller's dprob.
        GroupedGemmDgluBf16API._validate_activation_aliases(call.activation_tensor, {"dprob_tensor": call.dprob_tensor})

    framework = detect_framework(call.a_tensor)
    valid_m = get_shape(call.a_tensor)[0]
    n_weight = b_nkl(call.b_tensor, call.b_major)[0] if call.b_tensor is not None else call.n
    two_n = 2 * n_weight
    d_row_tensor, dbias_tensor = _dglu_allocate_outputs(
        framework, valid_m, two_n, call.d_dtype, call.generate_dbias, call.num_experts, call.a_tensor, call.current_stream
    )
    dprob_slots = _dglu_dprob_slots(call, n_weight, valid_m) if call.deterministic else None
    dprob_kernel_tensor = call.dprob_tensor if dprob_slots is None else dprob_slots

    overlap_margin = int(os.getenv("CUDNNFE_CLUSTER_OVERLAP_MARGIN", "0"))
    workspace_bytes = (128 * call.num_experts if call.weight_mode == MoEWeightMode.DISCRETE else 0) + (4 if call.use_dynamic_sched else 0)
    cache_key = backend_cache_key(
        GroupedGemmBackend.BF16,
        call.arch,
        call.glu_layout,
        call.weight_mode,
        call.act_func,
        call.geglu_alpha,
        call.glu_clamp_max,
        call.glu_clamp_min,
        (float(call.situ_beta1), float(call.situ_beta2)) if call.act_func == "dsituglu" else None,
        call.round_dgrad_to_input_dtype,
        _dglu_tensor_signature(call.activation_tensor, dynamic_m=True),
        _dglu_tensor_signature(call.a_tensor, dynamic_m=True),
        _dglu_tensor_signature(call.b_tensor),
        call.b_shape,
        call.b_dtype,
        _dglu_tensor_signature(call.c_tensor, dynamic_m=True),
        _dglu_tensor_signature(d_row_tensor, dynamic_m=True),
        _dglu_tensor_signature(call.padded_offsets),
        _dglu_tensor_signature(call.alpha_tensor),
        _dglu_tensor_signature(call.beta_tensor),
        _dglu_tensor_signature(call.prob_tensor, dynamic_m=True),
        _dglu_tensor_signature(dprob_kernel_tensor, dynamic_m=True),
        _dglu_tensor_signature(dbias_tensor),
        (_dglu_tensor_signature(call.b_ptrs) if call.b_ptrs is not None else None),
        call.acc_dtype,
        call.d_dtype,
        call.mma_tiler_mn,
        call.cluster_shape_mn,
        call.vector_f32,
        call.m_aligned,
        call.b_major,
        call.use_dynamic_sched,
        workspace_bytes,
        tuple(sorted(_dglu_streaming_options(call).items())),
        ((get_device(call.a_tensor).type, get_device(call.a_tensor).index)),
        overlap_margin,
    )
    if dprob_slots is not None:  # one slot has the same signature as dprob itself
        cache_key = (*cache_key, "deterministic")

    if cache_key in _cache_of_GroupedGemmDgluSm100Objects:
        api = _cache_of_GroupedGemmDgluSm100Objects[cache_key]
    else:
        api = (_GroupedGemmDgluSm90 if call.arch == "sm90" else GroupedGemmDgluSm100)(
            sample_a=call.a_tensor,
            sample_c=call.c_tensor,
            sample_d_row=d_row_tensor,
            sample_d_col=None,
            sample_sfa=None,
            sample_padded_offsets=call.padded_offsets,
            sample_alpha=call.alpha_tensor,
            sample_beta=call.beta_tensor,
            sample_prob=call.prob_tensor,
            sample_dprob=dprob_kernel_tensor,
            sample_b=call.b_tensor,
            sample_sfb=None,
            sample_dbias=dbias_tensor,
            num_experts=(call.num_experts if call.weight_mode == MoEWeightMode.DISCRETE else None),
            b_shape=call.b_shape,
            b_dtype=call.b_dtype,
            sample_sfd_row=None,
            sample_sfd_col=None,
            sample_amax=None,
            sample_norm_const=None,
            acc_dtype=call.acc_dtype,
            mma_tiler_mn=call.mma_tiler_mn,
            cluster_shape_mn=call.cluster_shape_mn,
            sf_vec_size=16,
            vector_f32=call.vector_f32,
            m_aligned=call.m_aligned,
            discrete_col_sfd=False,
            act_func=call.act_func,
            b_major=call.b_major,
            epilogue_op=None,
            use_dynamic_sched=call.use_dynamic_sched,
            linear_offset=call.linear_offset,
            geglu_alpha=call.geglu_alpha,
            glu_clamp_max=call.glu_clamp_max,
            glu_clamp_min=call.glu_clamp_min,
            situ_beta1=call.situ_beta1,
            situ_beta2=call.situ_beta2,
            round_dgrad_to_input_dtype=call.round_dgrad_to_input_dtype,
            sample_activation=call.activation_tensor,
            glu_layout=call.glu_layout,
            _deterministic=call.deterministic,
            **_dglu_streaming_options(call),
        )
        if not api.check_support():
            raise RuntimeError("Unsupported BF16 configuration")
        api.compile()
        _cache_of_GroupedGemmDgluSm100Objects[cache_key] = api

    if memo_key is not None and dprob_slots is None:  # the memo fast path below has no slot reduction
        _dglu_wrapper_memo[memo_key] = (api, framework, valid_m, two_n, call.d_dtype, call.generate_dbias, call.num_experts)

    launch_stream = call.current_stream if call.current_stream is not None or framework == "torch" else default_stream(framework)
    with _dglu_bf16_workspace(api, framework, call.streaming_signal_workspace, call.a_tensor.device, launch_stream) as workspace:
        api._implementation.execute(
            a_tensor=call.a_tensor,
            c_tensor=call.c_tensor,
            d_row_tensor=d_row_tensor,
            padded_offsets=call.padded_offsets,
            alpha_tensor=call.alpha_tensor,
            beta_tensor=call.beta_tensor,
            prob_tensor=call.prob_tensor,
            dprob_tensor=dprob_kernel_tensor,
            b_tensor=call.b_tensor,
            b_ptrs=call.b_ptrs,
            dbias_tensor=dbias_tensor,
            linear_offset=call.linear_offset,
            current_stream=launch_stream,
            workspace=workspace,
            activation_tensor=call.activation_tensor,
        )
    if dprob_slots is not None:
        from ..dsrelu.api import _reduce_dprob_slots

        _reduce_dprob_slots(dprob_slots, normalize_prob(call.dprob_tensor)[1], launch_stream)
    return TupleDict(
        d_row_tensor=d_row_tensor,
        d_col_tensor=None,
        dprob_tensor=call.dprob_tensor,
        dbias_tensor=dbias_tensor,
        amax_tensor=None,
        sfd_row_tensor=None,
        sfd_col_tensor=None,
        **({"activation_tensor": call.activation_tensor} if call.activation_tensor is not None else {}),
    )


def _grouped_gemm_dglu_wrapper(
    op_class: type,
    a_tensor: torch.Tensor,
    c_tensor: torch.Tensor,
    sfa_tensor: Optional[torch.Tensor],
    padded_offsets: torch.Tensor,
    alpha_tensor: torch.Tensor,
    beta_tensor: torch.Tensor,
    prob_tensor: Optional[torch.Tensor],
    dprob_tensor: Optional[torch.Tensor],
    b_tensor: Optional[torch.Tensor] = None,
    sfb_tensor: Optional[torch.Tensor] = None,
    generate_dbias: bool = False,
    b_ptrs: Optional[torch.Tensor] = None,
    sfb_ptrs: Optional[torch.Tensor] = None,
    n: Optional[int] = None,
    b_dtype: Optional[torch.dtype] = None,
    b_major: str = "k",
    norm_const_tensor: Optional[torch.Tensor] = None,
    acc_dtype: Optional[torch.dtype] = None,
    d_dtype: Optional[torch.dtype] = None,
    cd_major: str = "n",
    mma_tiler_mn: Optional[Tuple[int, int]] = None,
    cluster_shape_mn: Optional[Tuple[int, int]] = None,
    sf_vec_size: int = 16,
    sf_fp8_dtype_override: Optional[Literal["e5m3"]] = None,
    vector_f32: bool = False,
    m_aligned: int = 256,
    discrete_col_sfd: bool = False,
    act_func: str = "dswiglu",
    linear_offset: Optional[float] = None,
    geglu_alpha: float = 1.702,
    glu_clamp_max: float = 7.0,
    glu_clamp_min: float = -7.0,
    situ_beta1: float = 4.0,
    situ_beta2: float = 25.0,
    epilogue_op: Optional[str] = None,
    use_dynamic_sched: bool = False,
    use_single_group_runtime_offsets: bool = False,
    current_stream: Optional[cuda.CUstream] = None,
    round_dgrad_to_input_dtype: bool = False,
    activation_tensor: Optional[torch.Tensor] = None,
    deterministic: bool = False,
    glu_layout: str = "interleaved_32",
    generate_h: bool = False,
    generate_d_col: bool = True,
    streaming_signal_capacity: Optional[int] = None,
    streaming_signal_workspace: Optional[torch.Tensor] = None,
    use_pdl: bool = False,
    launch_pdl_dependents_at_entry: bool = False,
    compact_sfa_sf_warp: bool = False,
    producer_is_pdl_primary: bool = False,
) -> TupleDict:
    """Dispatch grouped GEMM dGLU once from an immutable normalized call.

    ``deterministic=True`` makes ``dprob`` bit-identical run to run (SM100 or SM107 block-scaled, or BF16
    kernel, torch, no dbias). See docs/operations/gemm_fusions/grouped_gemm_dglu.md.
    ``glu_layout="gate_then_up"`` consumes canonical C and returns canonical
    gate/up halves in D, dbias and both D scale buffers. It is independent of
    the natural-rank tensor convention advertised by ``supports_canonical_layouts``.
    On SM100/SM103, both branch orders support ``dswiglu``, ``dgeglu`` (including
    clamped SwiGLU), and Torch ``dsituglu`` (with compile-time ``situ_beta1``
    and ``situ_beta2``); on SM107, ``gate_then_up`` currently supports ``dswiglu`` only.
    ``generate_h=True`` (MXFP8 dGLU on SM100/103, dSwiGLU on SM107) also returns ``h_tensor`` and
    ``sfh_col_tensor``, the forward activation h column-quantized for the FC2 weight gradient.
    ``generate_d_col=False`` (block-scaled MXFP8 D) skips the column-quantized D: ``d_col_tensor`` and
    ``sfd_col_tensor`` are None and the other outputs are unchanged.

    Streaming input (SM100 BF16 or block-scaled, SM107 block-scaled; dense weights, use_dynamic_sched=True; see
    docs/operations/moe/streaming_signal_contract.md, section 4c): ``streaming_signal_capacity``
    lets a concurrent backward dispatch release dY (``a_tensor``) and its scales one 256-row M
    tile at a time through ``signal[]`` in ``streaming_signal_workspace``, a caller-owned CUDA
    uint8 buffer of ``streaming_signal_workspace_offsets(streaming_signal_capacity=,
    num_experts=)["total_bytes"]`` bytes that the caller resets before every call
    (``reset_streaming_signal_workspace``); the wrapper never allocates or resets it.
    ``use_pdl`` launches the GEMM as the programmatic dependent of the kernel before it: the
    wrapper then enqueues nothing ahead of it (no amax), so it rejects ``generate_dbias`` and
    ``deterministic=True`` with a ``dprob_tensor`` (dprob is accumulated atomically into the
    caller's zeroed buffer). ``launch_pdl_dependents_at_entry`` lets the GEMM's own dependent
    launch at entry; ``producer_is_pdl_primary`` (with ``streaming_signal_capacity`` and ``launch_pdl_dependents_at_entry``) keeps that release at
    entry. Without it the signal GEMM releases after each CTA's last claim: a kernel that lets its dependents launch must
    not then wait on a grid that may still need SMs. Set it only when the producer is this GEMM's programmatic primary
    on the same stream (every producer CTA is resident or done before the GEMM launches). ``compact_sfa_sf_warp`` (MXFP8) takes ``sfa_tensor`` as compact E8M0
    rows [M, K / 32]. The defaults leave the call and its compiled kernel unchanged.
    """
    check_streaming_signal_workspace(streaming_signal_workspace, None if streaming_signal_capacity is None else 0, a_tensor, "streaming_signal_capacity")
    check_streaming_signal_capacity(streaming_signal_capacity, a_tensor)
    streaming_options = streaming_kernel_options(
        streaming_signal_capacity=streaming_signal_capacity,
        use_pdl=use_pdl,
        launch_pdl_dependents_at_entry=launch_pdl_dependents_at_entry,
        compact_sfa_sf_warp=compact_sfa_sf_warp,
        producer_is_pdl_primary=producer_is_pdl_primary,
    )
    if detect_framework(a_tensor) == "jax":
        reject_streaming_options(streaming_options, "with JAX arrays")
    if use_pdl and (generate_dbias or (deterministic and dprob_tensor is not None)):
        # Both enqueue a zero fill right before the GEMM, the launch a use_pdl GEMM overlaps.
        raise ValueError("use_pdl: the wrapper enqueues nothing ahead of the GEMM, so generate_dbias and deterministic dprob are rejected")
    validate_glu_layout(glu_layout)
    mma_tiler_mn = _default_mma_tiler(mma_tiler_mn, op_class._ARCH)
    if glu_layout == "gate_then_up":
        # Validate before both wrapper memo and dynamic-plan cache hits.
        n_weight = b_nkl(b_tensor, b_major)[0] if b_tensor is not None else n
        if (n_weight is not None and n_weight % 128) or c_tensor.shape[1] % 256:
            raise ValueError("gate_then_up dGLU requires each gate/up half to be divisible by 128; padding is not implicit")
    if glu_layout != "interleaved_32" and detect_framework(a_tensor) == "jax":
        raise NotImplementedError("gate_then_up dGLU currently requires torch tensors")
    if b_tensor is not None and detect_framework(a_tensor) == "jax":
        from ..canonical_jax import check_jax_wrapper_options
        from .jax_api import grouped_gemm_dglu_jax_sm100

        if op_class._ARCH == "sm90":
            raise NotImplementedError("The SM90 grouped GEMM dGLU supports torch tensors only")
        check_jax_wrapper_options(
            acc_dtype=acc_dtype,
            cd_major=cd_major,
            sf_vec_size=sf_vec_size,
            vector_f32=vector_f32,
            m_aligned=m_aligned,
            current_stream=current_stream,
            epilogue_op=epilogue_op,
            dprob_tensor_buf=dprob_tensor,
            b_ptrs=b_ptrs,
            sfb_ptrs=sfb_ptrs,
            b_major=b_major,
            use_dynamic_sched=use_dynamic_sched,
            allow_dynamic_sched=True,
            use_single_group_runtime_offsets=use_single_group_runtime_offsets,
            sf_fp8_dtype_override=sf_fp8_dtype_override,
            sf_vec_sizes=(16, 32),
        )
        for name, rejected in (
            ("round_dgrad_to_input_dtype", round_dgrad_to_input_dtype),
            ("activation_tensor", activation_tensor is not None),
            ("deterministic", deterministic),
            ("b_dtype", b_dtype is not None),
            ("generate_h", generate_h),
            ("generate_d_col", not generate_d_col),
        ):
            if rejected:
                raise ValueError(f"{name} is unsupported for the JAX MXFP8 path")
        return grouped_gemm_dglu_jax_sm100(
            a_tensor=a_tensor,
            b_tensor=b_tensor,
            c_tensor=c_tensor,
            sfa_tensor=sfa_tensor,
            sfb_tensor=sfb_tensor,
            padded_offsets=padded_offsets,
            alpha_tensor=alpha_tensor,
            beta_tensor=beta_tensor,
            prob_tensor=prob_tensor,
            norm_const_tensor=norm_const_tensor,
            n=n,
            acc_dtype=acc_dtype if acc_dtype is not None else cutlass.Float32,
            d_dtype=d_dtype if d_dtype is not None else cutlass.BFloat16,
            mma_tiler_mn=mma_tiler_mn,
            cluster_shape_mn=cluster_shape_mn,
            discrete_col_sfd=discrete_col_sfd,
            act_func=act_func,
            linear_offset=linear_offset,
            geglu_alpha=geglu_alpha,
            glu_clamp_max=glu_clamp_max,
            glu_clamp_min=glu_clamp_min,
            generate_dbias=generate_dbias,
            sf_vec_size=sf_vec_size,
            situ_beta1=situ_beta1,
            situ_beta2=situ_beta2,
            use_dynamic_sched=use_dynamic_sched,
        )
    # Hot-loop memo; same shape as the unfused and GLU wrappers. Everything from here to
    # execute() is derivation -- dtype resolution, DgluCall construction, normalization and
    # the op cache-key rebuild -- and a pure function of the operands' metadata plus the
    # scalar config, both of which are in the key. A hit skips the derivation, never a
    # check: execute() still validates every operand, including the data pointers the key
    # omits. linear_offset is in the key because the block-scaled kernel specializes on it.
    memo_key = (
        op_class,
        glu_layout,
        type(a_tensor),
        linear_offset,
        wrapper_operand_meta(a_tensor),
        wrapper_operand_meta(c_tensor),
        wrapper_operand_meta(sfa_tensor),
        wrapper_operand_meta(padded_offsets),
        wrapper_operand_meta(alpha_tensor),
        wrapper_operand_meta(beta_tensor),
        wrapper_operand_meta(prob_tensor),
        wrapper_operand_meta(dprob_tensor),
        wrapper_operand_meta(b_tensor),
        wrapper_operand_meta(sfb_tensor),
        wrapper_operand_meta(b_ptrs),
        wrapper_operand_meta(sfb_ptrs),
        wrapper_operand_meta(norm_const_tensor),
        wrapper_operand_meta(activation_tensor),
        use_single_group_runtime_offsets,
        generate_dbias,
        n,
        b_dtype,
        b_major,
        acc_dtype,
        d_dtype,
        cd_major,
        tuple(mma_tiler_mn),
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
        round_dgrad_to_input_dtype,
        situ_beta1,
        situ_beta2,
        epilogue_op,
        use_dynamic_sched,
        streaming_signal_capacity,
        bool(use_pdl),
        bool(launch_pdl_dependents_at_entry),
        bool(compact_sfa_sf_warp),
        streaming_signal_workspace is not None,
        bool(producer_is_pdl_primary),
        os.getenv("CUDNNFE_CLUSTER_OVERLAP_MARGIN", "0"),
        os.getenv("CUDNN_FE_GROUPED_GEMM_DYNAMIC_MNKL", "1") != "0",
        deterministic,
        *(("h",) if generate_h else ()),
        *(("no_d_col",) if not generate_d_col else ()),
    )
    memo = _dglu_wrapper_memo.get(memo_key)
    if memo is not None and memo[0].backend is GroupedGemmBackend.BF16:
        api, memo_framework, valid_m, two_n, memo_d_dtype, memo_generate_dbias, memo_experts = memo
        # The full path resolves this during normalization; the memo bypasses that, so
        # apply the same default here rather than handing None to the kernel.
        resolved_linear_offset = linear_offset if linear_offset is not None else (1.0 if act_func == "dgeglu" else 0.0)
        d_row_tensor, dbias_tensor = _dglu_allocate_outputs(
            memo_framework, valid_m, two_n, memo_d_dtype, memo_generate_dbias, memo_experts, a_tensor, current_stream
        )
        launch_stream = current_stream if current_stream is not None or memo_framework == "torch" else default_stream(memo_framework)
        with _dglu_bf16_workspace(api, memo_framework, streaming_signal_workspace, a_tensor.device, launch_stream) as workspace:
            api._implementation.execute(
                a_tensor=a_tensor,
                c_tensor=c_tensor,
                d_row_tensor=d_row_tensor,
                padded_offsets=padded_offsets,
                alpha_tensor=alpha_tensor,
                beta_tensor=beta_tensor,
                prob_tensor=prob_tensor,
                dprob_tensor=dprob_tensor,
                b_tensor=b_tensor,
                b_ptrs=b_ptrs,
                dbias_tensor=dbias_tensor,
                linear_offset=resolved_linear_offset,
                current_stream=launch_stream,
                workspace=workspace,
                activation_tensor=activation_tensor,
            )
        return TupleDict(
            d_row_tensor=d_row_tensor,
            d_col_tensor=None,
            dprob_tensor=dprob_tensor,
            dbias_tensor=dbias_tensor,
            amax_tensor=None,
            sfd_row_tensor=None,
            sfd_col_tensor=None,
            **({"activation_tensor": activation_tensor} if activation_tensor is not None else {}),
        )

    call = DgluCall(
        a_tensor=a_tensor,
        c_tensor=c_tensor,
        sfa_tensor=sfa_tensor,
        padded_offsets=padded_offsets,
        alpha_tensor=alpha_tensor,
        beta_tensor=beta_tensor,
        prob_tensor=prob_tensor,
        dprob_tensor=dprob_tensor,
        b_tensor=b_tensor,
        sfb_tensor=sfb_tensor,
        generate_dbias=generate_dbias,
        b_ptrs=b_ptrs,
        sfb_ptrs=sfb_ptrs,
        n=n,
        b_dtype=b_dtype,
        b_major=b_major,
        norm_const_tensor=norm_const_tensor,
        acc_dtype=acc_dtype,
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
        round_dgrad_to_input_dtype=round_dgrad_to_input_dtype,
        activation_tensor=activation_tensor,
        situ_beta1=situ_beta1,
        situ_beta2=situ_beta2,
        epilogue_op=epilogue_op,
        use_dynamic_sched=use_dynamic_sched,
        use_single_group_runtime_offsets=use_single_group_runtime_offsets,
        current_stream=current_stream,
        glu_layout=glu_layout,
        deterministic=deterministic and dprob_tensor is not None,  # without dprob there is nothing to make deterministic
        generate_h=generate_h,
        generate_d_col=generate_d_col,
        arch=op_class._ARCH,
        streaming_signal_capacity=streaming_signal_capacity,
        streaming_signal_workspace=streaming_signal_workspace,
        use_pdl=use_pdl,
        launch_pdl_dependents_at_entry=launch_pdl_dependents_at_entry,
        compact_sfa_sf_warp=compact_sfa_sf_warp,
        producer_is_pdl_primary=producer_is_pdl_primary,
    )
    if memo is not None:
        return dglu_block_scaled_run(*memo, call)

    framework = detect_framework(a_tensor)
    if framework not in ("torch", "jax"):
        raise ValueError(f"Unsupported tensor framework '{framework}' for grouped_gemm_dglu_wrapper_sm100; pass torch tensors or JAX arrays")
    if framework == "jax" and b_tensor is not None:
        raise ValueError(_JAX_DENSE_B_ERROR)
    normalized, backend = _normalize_dglu_call(call)
    if deterministic and framework != "torch":
        raise NotImplementedError("deterministic=True is implemented only with torch tensors")
    if backend is GroupedGemmBackend.BF16:
        return _grouped_gemm_dglu_bf16_call(normalized, memo_key)
    if framework == "jax":
        raise ValueError(_JAX_BLOCK_SCALED_ERROR)
    return _grouped_gemm_dglu_block_scaled_call(normalized, memo_key)


@cpp_launched(env=LAUNCHER_ENV, stream="current_stream")
@wrapper_on_operand_device
def grouped_gemm_dglu_wrapper_sm100(
    a_tensor: torch.Tensor,
    c_tensor: torch.Tensor,
    sfa_tensor: Optional[torch.Tensor],
    padded_offsets: torch.Tensor,
    alpha_tensor: torch.Tensor,
    beta_tensor: torch.Tensor,
    prob_tensor: Optional[torch.Tensor],
    dprob_tensor: Optional[torch.Tensor],
    b_tensor: Optional[torch.Tensor] = None,
    sfb_tensor: Optional[torch.Tensor] = None,
    generate_dbias: bool = False,
    b_ptrs: Optional[torch.Tensor] = None,
    sfb_ptrs: Optional[torch.Tensor] = None,
    n: Optional[int] = None,
    b_dtype: Optional[torch.dtype] = None,
    b_major: str = "k",
    norm_const_tensor: Optional[torch.Tensor] = None,
    acc_dtype: Optional[torch.dtype] = None,
    d_dtype: Optional[torch.dtype] = None,
    cd_major: str = "n",
    mma_tiler_mn: Tuple[int, int] = (256, 256),
    cluster_shape_mn: Optional[Tuple[int, int]] = None,
    sf_vec_size: int = 16,
    sf_fp8_dtype_override: Optional[Literal["e5m3"]] = None,
    vector_f32: bool = False,
    m_aligned: int = 256,
    discrete_col_sfd: bool = False,
    act_func: str = "dswiglu",
    linear_offset: Optional[float] = None,
    geglu_alpha: float = 1.702,
    glu_clamp_max: float = 7.0,
    glu_clamp_min: float = -7.0,
    situ_beta1: float = 4.0,
    situ_beta2: float = 25.0,
    epilogue_op: Optional[str] = None,
    use_dynamic_sched: bool = False,
    use_single_group_runtime_offsets: bool = False,
    current_stream: Optional[cuda.CUstream] = None,
    round_dgrad_to_input_dtype: bool = False,
    activation_tensor: Optional[torch.Tensor] = None,
    deterministic: bool = False,
    glu_layout: str = "interleaved_32",
    generate_h: bool = False,
    generate_d_col: bool = True,
    streaming_signal_capacity: Optional[int] = None,
    streaming_signal_workspace: Optional[torch.Tensor] = None,
    use_pdl: bool = False,
    launch_pdl_dependents_at_entry: bool = False,
    compact_sfa_sf_warp: bool = False,
    producer_is_pdl_primary: bool = False,
) -> TupleDict:
    """Dispatch grouped GEMM dGLU once from an immutable normalized call.

    ``deterministic=True`` makes ``dprob`` bit-identical run to run (SM100 or SM107 block-scaled, or BF16
    kernel, torch, no dbias). See docs/operations/gemm_fusions/grouped_gemm_dglu.md.
    ``glu_layout="gate_then_up"`` consumes canonical C and returns canonical
    gate/up halves in D, dbias and both D scale buffers. It is independent of
    the natural-rank tensor convention advertised by ``supports_canonical_layouts``.
    ``generate_h=True`` (block-scaled MXFP8 dSwiGLU, SM100/103/107) also returns ``h_tensor`` and
    ``sfh_col_tensor``, the forward activation h column-quantized for the FC2 weight gradient.
    ``generate_d_col=False`` (block-scaled MXFP8 D) skips the column-quantized D: ``d_col_tensor`` and
    ``sfd_col_tensor`` are None and the other outputs are unchanged.

    Streaming input (SM100 BF16 or block-scaled, SM107 block-scaled; dense weights, use_dynamic_sched=True; see
    docs/operations/moe/streaming_signal_contract.md, section 4c): ``streaming_signal_capacity``
    lets a concurrent backward dispatch release dY (``a_tensor``) and its scales one 256-row M
    tile at a time through ``signal[]`` in ``streaming_signal_workspace``, a caller-owned CUDA
    uint8 buffer of ``streaming_signal_workspace_offsets(streaming_signal_capacity=,
    num_experts=)["total_bytes"]`` bytes that the caller resets before every call
    (``reset_streaming_signal_workspace``); the wrapper never allocates or resets it.
    ``use_pdl`` launches the GEMM as the programmatic dependent of the kernel before it: the
    wrapper then enqueues nothing ahead of it (no amax), so it rejects ``generate_dbias`` and
    ``deterministic=True`` with a ``dprob_tensor`` (dprob is accumulated atomically into the
    caller's zeroed buffer). ``launch_pdl_dependents_at_entry`` lets the GEMM's own dependent
    launch at entry. ``compact_sfa_sf_warp`` (MXFP8) takes ``sfa_tensor`` as compact E8M0
    rows [M, K / 32]. The defaults leave the call and its compiled kernel unchanged.
    """
    return _grouped_gemm_dglu_wrapper(GroupedGemmDgluSm100, **locals())


class _GroupedGemmDgluSm90(GroupedGemmDgluSm100):
    """:class:`GroupedGemmDgluSm100` on SM90 (Hopper): the same arguments and lifecycle, running the SM90 BF16 dGLU kernel
    (``glu_layout`` "interleaved_32" or "gate_then_up").

    Private: ``cudnn.ops.grouped_gemm_dglu_backward`` is the public entry point on SM90.
    """

    _ARCH = "sm90"
    supports_glu_layouts = GLU_LAYOUTS
    supports_gate_then_up_precisions = ("bf16",)


grouped_gemm_dglu_wrapper_sm100.supports_canonical_layouts = True
grouped_gemm_dglu_wrapper_sm100.supports_bf16_canonical_layouts = True
grouped_gemm_dglu_wrapper_sm100.supports_glu_layouts = GLU_LAYOUTS
grouped_gemm_dglu_wrapper_sm100.supports_gate_then_up_archs = GroupedGemmDgluSm100.supports_gate_then_up_archs
grouped_gemm_dglu_wrapper_sm100.supports_gate_then_up_sf_fp8_dtype_overrides = GroupedGemmDgluSm100.supports_gate_then_up_sf_fp8_dtype_overrides

grouped_gemm_dglu_wrapper_sm100.supports_gate_then_up_precisions = ("bf16", "nvfp4", "mxfp8")


def _backward_capability(a_tensor) -> Tuple[int, int]:
    """(major, minor) of the operands' GPU (the current GPU for JAX arrays); ValueError for a CPU torch tensor or a
    framework other than torch and JAX."""
    framework = detect_framework(a_tensor)
    if framework not in ("torch", "jax"):
        raise ValueError(f"grouped_gemm_dglu_backward takes CUDA torch tensors or JAX arrays; got a_tensor of type {type(a_tensor).__name__}")
    device = get_device(a_tensor) if framework == "torch" else None
    if device is not None and device.type != "cuda":
        raise ValueError(f"grouped_gemm_dglu_backward takes CUDA tensors; a_tensor is on {device}")
    if not cuda_is_available():
        raise RuntimeError("CUDA is not available")
    return get_compute_capability(device.index if device is not None else None)


def grouped_gemm_dglu_backward(
    a_tensor: torch.Tensor,
    c_tensor: torch.Tensor,
    sfa_tensor: Optional[torch.Tensor],
    padded_offsets: torch.Tensor,
    alpha_tensor: torch.Tensor,
    beta_tensor: torch.Tensor,
    prob_tensor: Optional[torch.Tensor],
    dprob_tensor: Optional[torch.Tensor],
    b_tensor: Optional[torch.Tensor] = None,
    sfb_tensor: Optional[torch.Tensor] = None,
    generate_dbias: bool = False,
    b_ptrs: Optional[torch.Tensor] = None,
    sfb_ptrs: Optional[torch.Tensor] = None,
    n: Optional[int] = None,
    b_dtype: Optional[torch.dtype] = None,
    b_major: str = "k",
    norm_const_tensor: Optional[torch.Tensor] = None,
    acc_dtype: Optional[torch.dtype] = None,
    d_dtype: Optional[torch.dtype] = None,
    cd_major: str = "n",
    mma_tiler_mn: Tuple[int, int] = (256, 256),
    cluster_shape_mn: Optional[Tuple[int, int]] = None,
    sf_vec_size: int = 16,
    sf_fp8_dtype_override: Optional[Literal["e5m3"]] = None,
    vector_f32: bool = False,
    m_aligned: int = 256,
    discrete_col_sfd: bool = False,
    act_func: str = "dswiglu",
    linear_offset: Optional[float] = None,
    geglu_alpha: float = 1.702,
    glu_clamp_max: float = 7.0,
    glu_clamp_min: float = -7.0,
    situ_beta1: float = 4.0,
    situ_beta2: float = 25.0,
    epilogue_op: Optional[str] = None,
    use_dynamic_sched: bool = False,
    use_single_group_runtime_offsets: bool = False,
    current_stream: Optional[cuda.CUstream] = None,
    round_dgrad_to_input_dtype: bool = False,
    activation_tensor: Optional[torch.Tensor] = None,
    deterministic: bool = False,
    glu_layout: str = "interleaved_32",
    generate_h: bool = False,
    generate_d_col: bool = True,
    streaming_signal_capacity: Optional[int] = None,
    streaming_signal_workspace: Optional[torch.Tensor] = None,
    use_pdl: bool = False,
    launch_pdl_dependents_at_entry: bool = False,
    compact_sfa_sf_warp: bool = False,
    producer_is_pdl_primary: bool = False,
) -> TupleDict:
    """Grouped GEMM dGLU backward: the public entry, selected by the operands' GPU.

    Takes the arguments of :func:`grouped_gemm_dglu_wrapper_sm100` and returns the same ``TupleDict``. SM100-family
    GPUs with tcgen05 run :func:`grouped_gemm_dglu_wrapper_sm100`. SM90 GPUs run the Hopper (WGMMA) BF16 dGLU kernel on
    CUDA torch tensors with the dynamic scheduler (``use_dynamic_sched`` is not read there); ``mma_tiler_mn=(256, 256)``,
    the default and an SM100 tile, selects the SM90 default tile (128, 256), and arguments the SM90 kernel does not
    implement raise ``ValueError`` naming the parameter. Other GPUs raise ``RuntimeError``; a CPU tensor raises
    ``ValueError``. See docs/operations/gemm_fusions/grouped_gemm_dglu.md.

    The streaming input keywords are those of :func:`grouped_gemm_dglu_wrapper_sm100`
    (docs/operations/moe/streaming_signal_contract.md, sections 4c and 4d), with the same caller-owned
    ``streaming_signal_workspace``. On SM90 the BF16 kernel takes ``streaming_signal_capacity``, ``use_pdl`` and
    ``launch_pdl_dependents_at_entry`` (CTA tile M 128, cluster (2, 1)); with ``streaming_signal_capacity`` the dependent
    is released once each CTA's claims have ended, not at entry. ``compact_sfa_sf_warp`` and ``producer_is_pdl_primary``
    raise ``ValueError``.
    """
    args = dict(locals())
    major, minor = _backward_capability(a_tensor)
    # Support checks, compile, the default stream and the launch follow a torch operand's GPU; the caller's device is
    # restored. JAX arrays keep the current device.
    with device_context(a_tensor.device.index) if detect_framework(a_tensor) == "torch" else nullcontext():
        if has_tcgen05(major):
            return grouped_gemm_dglu_wrapper_sm100(**args)
        if has_wgmma(major):
            _check_sm90_dglu_arguments(args)
            if args["mma_tiler_mn"] is not None and tuple(args["mma_tiler_mn"]) == (256, 256):
                args["mma_tiler_mn"] = None
            args["use_dynamic_sched"] = True
            return _grouped_gemm_dglu_wrapper(_GroupedGemmDgluSm90, **args)
    raise RuntimeError(f"grouped_gemm_dglu_backward requires an SM90 or SM100-class GPU (tcgen05, not cc 12.x), found SM{major * 10 + minor}")


def _check_sm90_dglu_arguments(args: dict) -> None:
    """Reject, by parameter name, what the SM90 BF16 dGLU kernel does not implement."""
    if detect_framework(args["a_tensor"]) != "torch":
        raise ValueError("grouped_gemm_dglu_backward takes CUDA torch tensors on SM90; got a_tensor of type " f"{type(args['a_tensor']).__name__}")
    for name in ("sfa_tensor", "sfb_tensor", "sfb_ptrs", "norm_const_tensor", "sf_fp8_dtype_override"):
        if args[name] is not None:
            raise ValueError(f"{name} (block-scaled inputs) is not supported on SM90, which runs BF16 operands only")
    for name in ("a_tensor", "b_tensor"):
        if args[name] is not None and _convert_to_cutlass_data_type(args[name].dtype) is not cutlass.BFloat16:
            raise ValueError(f"{name} dtype {args[name].dtype} is not supported on SM90, which runs BF16 operands only")
    block_scaled_options = (
        ("sf_vec_size", args["sf_vec_size"] != 16),
        ("discrete_col_sfd", args["discrete_col_sfd"]),
        ("epilogue_op", args["epilogue_op"] not in (None, "none", "identity")),
        ("generate_h", args["generate_h"]),
        ("generate_d_col", not args["generate_d_col"]),
    )
    for name, given in block_scaled_options:
        if given:
            raise ValueError(f"{name}={args[name]!r} (block-scaled outputs) is not supported on SM90, which runs BF16 operands only")
    if args["b_ptrs"] is not None:
        raise ValueError("b_ptrs (discrete weights) is not supported on SM90; pass dense b_tensor")
    if args["generate_dbias"]:
        raise ValueError("generate_dbias=True is not supported on SM90")
    if args["activation_tensor"] is not None:
        raise ValueError("activation_tensor is not supported on SM90")
    if args["act_func"] not in ("dswiglu", "dgeglu"):
        raise ValueError(f"act_func={args['act_func']!r} is not supported on SM90; use 'dswiglu' or 'dgeglu'")
    if args["d_dtype"] is not None and _convert_to_cutlass_data_type(args["d_dtype"]) is cutlass.Float32:
        raise ValueError("d_dtype=float32 is not supported on SM90; use bfloat16 or float16")
    if _convert_to_cutlass_data_type(args["c_tensor"].dtype) is cutlass.Float32:
        raise ValueError("c_tensor dtype float32 is not supported on SM90; use bfloat16 or float16")
    if args["vector_f32"]:
        raise ValueError("vector_f32=True is not supported on SM90")
    if args["use_single_group_runtime_offsets"]:
        raise ValueError("use_single_group_runtime_offsets=True is not supported on SM90")
    if args["compact_sfa_sf_warp"]:
        raise ValueError("compact_sfa_sf_warp (compact block-scaled SFA rows) is not supported on SM90, which runs BF16 operands only")
    if args["producer_is_pdl_primary"]:
        raise ValueError("producer_is_pdl_primary is not supported on SM90")


grouped_gemm_dglu_backward.supports_canonical_layouts = True
grouped_gemm_dglu_backward.supports_bf16_canonical_layouts = True
grouped_gemm_dglu_backward.supports_glu_layouts = GLU_LAYOUTS
grouped_gemm_dglu_backward.supports_gate_then_up_precisions = grouped_gemm_dglu_wrapper_sm100.supports_gate_then_up_precisions
