# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Public API for the unfused BF16 grouped GEMM: ``cudnn.ops.grouped_gemm_forward`` (SM90 and SM100-class), and the
per-architecture classes / wrappers ``GroupedGemmSm100`` / ``grouped_gemm_wrapper_sm100`` (SM100-class, tcgen05) and
``GroupedGemmSm90`` / ``grouped_gemm_wrapper_sm90`` (SM90, kept for existing callers)."""

from __future__ import annotations

import inspect
import os
from contextlib import nullcontext
from typing import Any, Optional, Tuple

from cuda.bindings import driver as cuda

import cutlass

from cudnn._api import cudnn_api, kernel_range
from cudnn._torch_stream import device_context
from cudnn.api_base import APIBase, TupleDict
from cudnn.datatypes import _convert_to_cutlass_data_type
from cudnn.cpp_launcher import cpp_launched
from cudnn.tensor_adapter import (
    canonicalize_unit_dim_strides,
    cuda_is_available,
    detect_framework,
    get_compute_capability,
    has_tcgen05,
    has_wgmma,
    get_data_ptr,
    get_device,
    get_shape,
    get_strides,
    is_torch_tensor,
)

from ._bf16_api import GroupedGemmBf16API, _validate_pointer_tensor
from .moe_grouped_gemm_sm90 import schedule_override
from ..backend_utils import (
    LAUNCHER_ENV,
    _torch_stream_context,
    execute_with_wrapper_workspace,
    reject_streaming_options,
    row_major_layout,
    streaming_kernel_options,
)
from ..canonical import b_nkl, check_canonical_contiguous
from ..moe_kernel_helpers import check_streaming_signal_capacity, check_streaming_signal_workspace
from ..moe_utils import MoEWeightMode

__all__ = ["GroupedGemmBf16API"]


def _torch_device_index(tensor) -> Optional[int]:
    """CUDA ordinal of a torch operand; None for other frameworks, which keep the current device."""
    if is_torch_tensor(tensor) and tensor.is_cuda:
        return tensor.device.index
    return None


def _device_scope(index: Optional[int]):
    """Make GPU ``index`` current for the block and restore the caller's device after; no-op for None."""
    return nullcontext() if index is None else device_context(index)


class GroupedGemmSm100(APIBase):
    """Public lifecycle facade with deferred BF16 descriptor initialization."""

    _ARCH = "sm100"

    def __init__(
        self,
        sample_a: torch.Tensor,
        sample_c: torch.Tensor,
        sample_d: torch.Tensor,
        sample_padded_offsets: torch.Tensor,
        sample_alpha: torch.Tensor,
        sample_b: Optional[torch.Tensor] = None,
        sample_bias: Optional[torch.Tensor] = None,
        sample_prob: Optional[torch.Tensor] = None,
        num_experts: Optional[int] = None,
        b_shape: Optional[Tuple[int, ...]] = None,
        b_dtype: Optional[torch.dtype] = None,
        acc_dtype: Optional[torch.dtype] = None,
        mma_tiler_mn: Optional[Tuple[int, int]] = None,
        cluster_shape_mn: Optional[Tuple[int, int]] = None,
        vector_f32: bool = False,
        m_aligned: int = 256,
        generate_c: bool = False,
        b_major: str = "k",
        use_dynamic_sched: bool = False,
    ) -> None:
        super().__init__()
        self._pending_init_kwargs = dict(locals())
        self._pending_init_kwargs.pop("self")
        self._pending_init_kwargs.pop("__class__", None)
        if acc_dtype is None:
            self._pending_init_kwargs["acc_dtype"] = cutlass.Float32
        self._implementation = None
        # The capability check, compile and launch run on the operands' GPU, not the caller's current one.
        self._device_index = _torch_device_index(sample_a)

    def check_support(self) -> bool:
        with _device_scope(self._device_index):
            return self._check_support()

    def _check_support(self) -> bool:
        if self._implementation is None:
            self._implementation = GroupedGemmBf16API(arch=self._ARCH, **self._pending_init_kwargs)
            self._kernel = self._implementation._kernel
        supported = self._implementation.check_support()
        self._is_supported = self._implementation._is_supported
        if supported:
            self._pending_init_kwargs = None
        return supported

    def compile(self) -> None:
        with _device_scope(self._device_index):
            self._compile()

    def _compile(self) -> None:
        if self._implementation is None:
            self._check_support()
        if self._is_supported:
            self._implementation._is_supported = True
        self._implementation.compile()
        self._is_supported = self._implementation._is_supported
        self._compiled_kernel = self._implementation._compiled_kernel

    def execute(
        self,
        a_tensor: torch.Tensor,
        c_tensor: torch.Tensor,
        d_tensor: torch.Tensor,
        padded_offsets: torch.Tensor,
        alpha_tensor: torch.Tensor,
        b_tensor: Optional[torch.Tensor] = None,
        b_ptrs: Optional[torch.Tensor] = None,
        bias_tensor: Optional[torch.Tensor] = None,
        prob_tensor: Optional[torch.Tensor] = None,
        current_stream: Optional[cuda.CUstream] = None,
        _workspace=None,
    ) -> None:
        if self._implementation is None:
            raise RuntimeError("Kernel not compiled; call compile() first")
        # Also makes the default stream (current_stream=None) the operands' GPU's current stream.
        with _device_scope(self._device_index):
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
                current_stream=current_stream,
                _workspace=_workspace,
            )
        self._is_supported = self._implementation._is_supported
        self._compiled_kernel = self._implementation._compiled_kernel


class GroupedGemmSm90(GroupedGemmSm100):
    """:class:`GroupedGemmSm100` on SM90 (Hopper): the same arguments and lifecycle, running the SM90 kernel.

    ``cudnn.ops.grouped_gemm_forward`` is the function entry point; this class keeps the compile-once lifecycle. Also
    takes the SM90 kernel's streaming input options (docs/operations/moe/streaming_signal_contract.md, section 4d).
    """

    _ARCH = "sm90"

    def __init__(
        self,
        sample_a: torch.Tensor,
        sample_c: torch.Tensor,
        sample_d: torch.Tensor,
        sample_padded_offsets: torch.Tensor,
        sample_alpha: torch.Tensor,
        sample_b: Optional[torch.Tensor] = None,
        sample_bias: Optional[torch.Tensor] = None,
        sample_prob: Optional[torch.Tensor] = None,
        num_experts: Optional[int] = None,
        b_shape: Optional[Tuple[int, ...]] = None,
        b_dtype: Optional[torch.dtype] = None,
        acc_dtype: Optional[torch.dtype] = None,
        mma_tiler_mn: Optional[Tuple[int, int]] = None,
        cluster_shape_mn: Optional[Tuple[int, int]] = None,
        vector_f32: bool = False,
        m_aligned: int = 256,
        generate_c: bool = False,
        b_major: str = "k",
        use_dynamic_sched: bool = False,
        *,
        streaming_signal_capacity: Optional[int] = None,
        device_layout: bool = False,
        use_pdl: bool = False,
        launch_pdl_dependents_at_entry: bool = False,
    ) -> None:
        # An explicit signature (the base's, then the streaming keywords): callers inspect it to build their arguments.
        super().__init__(
            sample_a,
            sample_c,
            sample_d,
            sample_padded_offsets,
            sample_alpha,
            sample_b=sample_b,
            sample_bias=sample_bias,
            sample_prob=sample_prob,
            num_experts=num_experts,
            b_shape=b_shape,
            b_dtype=b_dtype,
            acc_dtype=acc_dtype,
            mma_tiler_mn=mma_tiler_mn,
            cluster_shape_mn=cluster_shape_mn,
            vector_f32=vector_f32,
            m_aligned=m_aligned,
            generate_c=generate_c,
            b_major=b_major,
            use_dynamic_sched=use_dynamic_sched,
        )
        self._pending_init_kwargs.update(
            streaming_signal_capacity=streaming_signal_capacity,
            device_layout=device_layout,
            use_pdl=use_pdl,
            launch_pdl_dependents_at_entry=launch_pdl_dependents_at_entry,
        )


_cache_of_GroupedGemmSm100Objects: dict[tuple, GroupedGemmSm100] = {}

# Operand-metadata key -> the wrapper's derived result. Holds one entry per distinct
# (operand metadata, config) the process sees, the same growth as the op cache above.
_wrapper_memo: dict = {}


def _stride_order(tensor: torch.Tensor) -> Tuple[int, ...]:
    strides = get_strides(tensor)
    shape = get_shape(tensor)
    return tuple(
        index
        for index, _ in sorted(
            enumerate(strides),
            key=lambda item: (item[1], shape[item[0]]),
        )
    )


def _operand_meta(tensor: Optional[torch.Tensor]) -> Optional[tuple]:
    """Everything the wrapper's derivation reads off an operand, and nothing else.

    Deliberately not the object's identity: a tensor's address is recycled by CPython
    as soon as it is freed, so an id-keyed memo answers for tensors it never saw.
    Reading these five values costs ~0.3 us and cannot alias a differently-shaped
    operand. Data pointers are excluded because they vary per call and nothing derived
    here depends on them -- their alignment is re-checked inside execute().
    """
    if tensor is None:
        return None
    device = get_device(tensor)
    return (get_shape(tensor), get_strides(tensor), tensor.dtype, device.type, device.index)


def _allocate_output(framework: str, shape: tuple, stride: tuple, dtype, device, current_stream: Optional[cuda.CUstream]) -> Any:
    from cudnn.tensor_adapter import framework_dtype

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


def _tensor_signature(tensor: Optional[torch.Tensor], *, dynamic_m: bool = False) -> tuple:
    if tensor is None:
        return (None, None, None, None)
    device = get_device(tensor)
    shape = (None, *get_shape(tensor)[1:]) if dynamic_m else get_shape(tensor)
    return (
        shape,
        _stride_order(tensor),
        _convert_to_cutlass_data_type(tensor.dtype),
        (device.type, device.index),
    )


def _validate_output(
    tensor: torch.Tensor,
    *,
    name: str,
    shape: Tuple[int, ...],
    stride: Tuple[int, ...],
    dtype: torch.dtype,
    device: torch.device,
) -> None:
    tensor_shape = get_shape(tensor)
    tensor_stride = canonicalize_unit_dim_strides(tensor_shape, get_strides(tensor))
    expected_stride = canonicalize_unit_dim_strides(shape, stride)
    if tensor_shape != shape or tensor_stride != expected_stride or _convert_to_cutlass_data_type(tensor.dtype) != dtype or get_device(tensor) != device:
        raise ValueError(
            f"{name} must have shape {shape}, stride {stride}, dtype {dtype}, "
            f"device {device}; got shape {tensor_shape}, stride "
            f"{tensor_stride}, dtype {tensor.dtype}, device {get_device(tensor)}"
        )


def _normalize_call(
    a_tensor: torch.Tensor,
    padded_offsets: torch.Tensor,
    b_tensor: Optional[torch.Tensor],
    b_ptrs: Optional[torch.Tensor],
    n: Optional[int],
    b_dtype: Optional[torch.dtype],
    prob_tensor: Optional[torch.Tensor],
    c_dtype: torch.dtype,
    d_dtype: torch.dtype,
    cd_major: str,
    m_aligned: int,
    framework: str,
    b_major: str = "k",
    arch: str = "sm100",
) -> tuple[bool, int, int, int]:
    is_dense = b_tensor is not None
    is_discrete = b_ptrs is not None
    if is_dense and is_discrete:
        raise ValueError("Provide either b_tensor or b_ptrs, not both")
    if not is_dense and not is_discrete:
        raise ValueError("Must provide either b_tensor or b_ptrs")
    if framework == "jax" and is_dense:
        raise ValueError(
            "Dense weight mode (b_tensor) is not expressible as JAX arrays "
            "(the expert-outermost strided B layout has no row-major equivalent); "
            "use discrete mode (b_ptrs) with per-expert weight pointers"
        )

    if _convert_to_cutlass_data_type(a_tensor.dtype) is not cutlass.BFloat16:
        raise ValueError(f"a_tensor must have dtype torch.bfloat16, got {a_tensor.dtype}")
    a_shape = get_shape(a_tensor)
    if len(a_shape) not in (2, 3) or (len(a_shape) == 3 and a_shape[2] != 1):
        raise ValueError(f"a_tensor must have shape (m, k) or (m, k, 1), got {a_shape}")
    if prob_tensor is None:
        raise ValueError("prob_tensor is required")
    if cd_major != "n":
        raise ValueError(f"cd_major must be 'n', got {cd_major}")
    if c_dtype not in (cutlass.BFloat16, cutlass.Float16, cutlass.Float32):
        raise ValueError(f"c_dtype must be BF16, FP16, or FP32, got {c_dtype}")
    if d_dtype not in (cutlass.BFloat16, cutlass.Float16, cutlass.Float32):
        raise ValueError(f"d_dtype must be BF16, FP16, or FP32, got {d_dtype}")
    if m_aligned != 256:
        raise ValueError(f"m_aligned must be 256, got {m_aligned}")
    if not cuda_is_available():
        raise RuntimeError("CUDA is not available")
    major, minor = get_compute_capability(_torch_device_index(a_tensor))
    compute_capability = major * 10 + minor
    if arch == "sm90":
        if not has_wgmma(major):
            raise RuntimeError(f"The SM90 grouped GEMM requires SM90 (WGMMA), found SM{compute_capability}")
    elif not has_tcgen05(major):
        raise RuntimeError(f"GroupedGemmSm100 requires SM100+ with tcgen05 (not cc 12.x), found SM{compute_capability}")

    tensor_m, k = a_shape[:2]
    if tensor_m % 256 != 0:
        raise ValueError(f"a_tensor M dimension must be 256-aligned, got {tensor_m}")
    if get_shape(prob_tensor) not in ((tensor_m,), (tensor_m, 1, 1)):
        raise ValueError(f"prob_tensor must have shape {(tensor_m,)} or {(tensor_m, 1, 1)}, got " f"{get_shape(prob_tensor)}")
    if framework == "torch":
        check_canonical_contiguous(a_tensor, b_tensor, prob_tensor)
    elif len(a_shape) == 2:
        raise ValueError("Canonical BF16 layouts require torch tensors")
    if _convert_to_cutlass_data_type(prob_tensor.dtype) is not cutlass.Float32:
        raise ValueError(f"prob_tensor must have dtype torch.float32, got {prob_tensor.dtype}")
    if is_dense:
        if n is not None:
            raise ValueError("Dense mode forbids n")
        if b_dtype is not None:
            raise ValueError("Dense mode forbids b_dtype")
        if _convert_to_cutlass_data_type(b_tensor.dtype) is not cutlass.BFloat16:
            raise ValueError(f"b_tensor must have dtype torch.bfloat16, got {b_tensor.dtype}")
        if len(get_shape(b_tensor)) != 3:
            raise ValueError(f"b_tensor must have shape (n, k, experts), got {get_shape(b_tensor)}")
        n, b_k, experts = b_nkl(b_tensor, b_major)
        if b_k != k:
            raise ValueError(f"b_tensor K dimension ({b_k}) must match a_tensor ({k})")
    else:
        experts = _validate_pointer_tensor(b_ptrs, "b_ptrs")
        if get_device(b_ptrs) != get_device(a_tensor):
            raise ValueError(f"b_ptrs must be on the same device as a_tensor " f"({get_device(a_tensor)}), got {get_device(b_ptrs)}")
        if get_data_ptr(b_ptrs) % 8 != 0:
            raise ValueError("b_ptrs data pointer must be 8-byte aligned")
        offsets_shape = get_shape(padded_offsets)
        if len(offsets_shape) == 1 and experts != offsets_shape[0]:
            raise ValueError(f"b_ptrs length mismatch: expected {offsets_shape[0]}, " f"got {experts}")
        if n is None or b_dtype is None:
            raise ValueError("Discrete mode requires n and b_dtype")
        if b_dtype is not cutlass.BFloat16:
            raise ValueError(f"b_dtype must be torch.bfloat16 for the BF16 backend, got {b_dtype}")
        if n <= 0:
            raise ValueError(f"n must be > 0, got {n}")

    return is_dense, tensor_m, n, experts


def _execute(op, framework: str, streaming_signal_workspace, **kwargs) -> None:
    """``op.execute(**kwargs)`` on the caller's streaming signal workspace, or on per-call wrapper scratch without one."""
    if streaming_signal_workspace is not None:
        op.execute(_workspace=streaming_signal_workspace, **kwargs)
    else:
        execute_with_wrapper_workspace(op, framework, **kwargs)


def _grouped_gemm_wrapper(
    op_class: type,
    a_tensor: torch.Tensor,
    padded_offsets: torch.Tensor,
    alpha_tensor: torch.Tensor,
    b_tensor: Optional[torch.Tensor] = None,
    bias_tensor: Optional[torch.Tensor] = None,
    b_ptrs: Optional[torch.Tensor] = None,
    n: Optional[int] = None,
    b_dtype: Optional[torch.dtype] = None,
    b_major: str = "k",
    prob_tensor: Optional[torch.Tensor] = None,
    acc_dtype: Optional[torch.dtype] = None,
    c_dtype: Optional[torch.dtype] = None,
    d_dtype: Optional[torch.dtype] = None,
    c_tensor: Optional[torch.Tensor] = None,
    d_tensor: Optional[torch.Tensor] = None,
    cd_major: str = "n",
    mma_tiler_mn: Optional[Tuple[int, int]] = None,
    cluster_shape_mn: Optional[Tuple[int, int]] = None,
    vector_f32: bool = False,
    m_aligned: int = 256,
    generate_c: bool = False,
    use_dynamic_sched: bool = False,
    current_stream: Optional[cuda.CUstream] = None,
    streaming_signal_capacity: Optional[int] = None,
    streaming_signal_workspace: Optional[torch.Tensor] = None,
    device_layout: bool = False,
    use_pdl: bool = False,
    launch_pdl_dependents_at_entry: bool = False,
) -> TupleDict:
    check_streaming_signal_workspace(streaming_signal_workspace, None if streaming_signal_capacity is None else 0, a_tensor, "streaming_signal_capacity")
    check_streaming_signal_capacity(streaming_signal_capacity, a_tensor)
    streaming_options = streaming_kernel_options(
        streaming_signal_capacity=streaming_signal_capacity,
        device_layout=device_layout,
        use_pdl=use_pdl,
        launch_pdl_dependents_at_entry=launch_pdl_dependents_at_entry,
    )
    if op_class._ARCH != "sm90":
        reject_streaming_options(streaming_options, "by grouped_gemm_wrapper_sm100")
    # Hot-loop memo. Everything between here and op.execute() is derivation -- resolving
    # dtypes, deriving (m, n, experts), and rebuilding the op cache key -- and it is a
    # pure function of the operands' metadata plus the scalar config, both of which are
    # in the key below. So a hit skips the derivation and reuses its result. It does not
    # skip any check: op.execute() still validates every operand, including the data
    # pointers the key deliberately omits. Caller-supplied c/d are part of the key, so a hit
    # reuses the _validate_output outcome for the same metadata.
    _memo_key = (
        op_class,
        type(a_tensor),
        _operand_meta(a_tensor),
        _operand_meta(c_tensor),
        _operand_meta(d_tensor),
        _operand_meta(padded_offsets),
        _operand_meta(alpha_tensor),
        _operand_meta(prob_tensor),
        _operand_meta(b_tensor),
        _operand_meta(b_ptrs),
        _operand_meta(bias_tensor),
        n,
        b_dtype,
        b_major,
        acc_dtype,
        c_dtype,
        d_dtype,
        cd_major,
        None if mma_tiler_mn is None else tuple(mma_tiler_mn),
        None if cluster_shape_mn is None else tuple(cluster_shape_mn),
        vector_f32,
        m_aligned,
        generate_c,
        use_dynamic_sched,
        os.getenv("CUDNNFE_CLUSTER_OVERLAP_MARGIN", "0"),
        schedule_override(),
        tuple(sorted(streaming_options.items())),
        streaming_signal_workspace is not None,
    )
    memo = _wrapper_memo.get(_memo_key)
    if memo is not None:
        op, framework, expected_shape, expected_stride, memo_c_dtype, memo_d_dtype, is_dense = memo
        internal_c = (
            c_tensor if c_tensor is not None else _allocate_output(framework, expected_shape, expected_stride, memo_c_dtype, a_tensor.device, current_stream)
        )
        d_out = (
            d_tensor if d_tensor is not None else _allocate_output(framework, expected_shape, expected_stride, memo_d_dtype, a_tensor.device, current_stream)
        )
        with kernel_range(f"grouped_gemm_{op_class._ARCH}"):
            _execute(
                op,
                framework,
                streaming_signal_workspace,
                a_tensor=a_tensor,
                c_tensor=internal_c,
                d_tensor=d_out,
                padded_offsets=padded_offsets,
                alpha_tensor=alpha_tensor,
                b_tensor=b_tensor if is_dense else None,
                b_ptrs=None if is_dense else b_ptrs,
                bias_tensor=bias_tensor,
                prob_tensor=prob_tensor,
                current_stream=current_stream,
            )
        return TupleDict(d_tensor=d_out, c_tensor=internal_c if generate_c else None)

    framework = detect_framework(a_tensor)
    if framework not in ("torch", "jax"):
        raise ValueError(f"Unsupported tensor framework '{framework}' for grouped_gemm_wrapper_{op_class._ARCH}; pass torch tensors or JAX arrays")
    acc_dtype = _convert_to_cutlass_data_type(acc_dtype) if acc_dtype is not None else cutlass.Float32
    c_dtype = _convert_to_cutlass_data_type(c_dtype) if c_dtype is not None else cutlass.BFloat16
    d_dtype = _convert_to_cutlass_data_type(d_dtype) if d_dtype is not None else cutlass.BFloat16
    b_dtype = _convert_to_cutlass_data_type(b_dtype) if b_dtype is not None else None
    if framework == "jax" and bias_tensor is not None:
        raise ValueError(
            "bias_tensor is not expressible as a JAX array (its (n, experts) column-major layout has no row-major equivalent); " "omit bias for JAX inputs"
        )
    is_dense, tensor_m, n_out, expert_cnt = _normalize_call(
        a_tensor,
        padded_offsets,
        b_tensor,
        b_ptrs,
        n,
        b_dtype,
        prob_tensor,
        c_dtype,
        d_dtype,
        cd_major,
        m_aligned,
        framework,
        b_major,
        op_class._ARCH,
    )
    expected_shape, expected_stride = row_major_layout(tensor_m, n_out, len(get_shape(a_tensor)) == 2)

    def _allocate(dtype):
        return _allocate_output(framework, expected_shape, expected_stride, dtype, a_tensor.device, current_stream)

    if c_tensor is None:
        internal_c = _allocate(c_dtype)
    else:
        _validate_output(
            c_tensor,
            name="c_tensor",
            shape=expected_shape,
            stride=expected_stride,
            dtype=c_dtype,
            device=get_device(a_tensor),
        )
        internal_c = c_tensor
    if d_tensor is None:
        d_tensor = _allocate(d_dtype)
    else:
        _validate_output(
            d_tensor,
            name="d_tensor",
            shape=expected_shape,
            stride=expected_stride,
            dtype=d_dtype,
            device=get_device(a_tensor),
        )

    overlap_margin = int(os.getenv("CUDNNFE_CLUSTER_OVERLAP_MARGIN", "0"))
    workspace_bytes = (128 * expert_cnt if not is_dense else 0) + (4 if use_dynamic_sched else 0)
    a_device = get_device(a_tensor)
    workspace_signature = (
        (max(workspace_bytes, 1),),
        (a_device.type, a_device.index),
    )
    cache_key = (
        op_class._ARCH,
        "bf16",
        "dense" if is_dense else "discrete",
        *_tensor_signature(a_tensor, dynamic_m=True),
        *_tensor_signature(b_tensor),
        *_tensor_signature(b_ptrs),
        *_tensor_signature(internal_c, dynamic_m=True),
        *_tensor_signature(d_tensor, dynamic_m=True),
        *_tensor_signature(padded_offsets),
        *_tensor_signature(alpha_tensor),
        *_tensor_signature(bias_tensor),
        *_tensor_signature(prob_tensor, dynamic_m=True),
        n_out,
        expert_cnt,
        b_dtype,
        b_major,
        acc_dtype,
        c_dtype,
        d_dtype,
        cd_major,
        tuple(mma_tiler_mn) if mma_tiler_mn is not None else None,
        tuple(cluster_shape_mn) if cluster_shape_mn is not None else None,
        vector_f32,
        m_aligned,
        generate_c,
        use_dynamic_sched,
        overlap_margin,
        workspace_signature,
        # The SM90 schedule is a function of the shapes and tile above plus the forced one.
        schedule_override(),
        tuple(sorted(streaming_options.items())),
    )

    op = _cache_of_GroupedGemmSm100Objects.get(cache_key)
    if op is None:
        op = op_class(
            sample_a=a_tensor,
            sample_c=internal_c,
            sample_d=d_tensor,
            sample_padded_offsets=padded_offsets,
            sample_alpha=alpha_tensor,
            sample_b=b_tensor if is_dense else None,
            sample_bias=bias_tensor,
            sample_prob=prob_tensor,
            num_experts=None if is_dense else expert_cnt,
            b_shape=None if is_dense else (n_out, a_tensor.shape[1]),
            b_dtype=None if is_dense else b_dtype,
            acc_dtype=acc_dtype,
            mma_tiler_mn=mma_tiler_mn,
            cluster_shape_mn=cluster_shape_mn,
            vector_f32=vector_f32,
            m_aligned=m_aligned,
            generate_c=generate_c,
            b_major=b_major,
            use_dynamic_sched=use_dynamic_sched,
            **streaming_options,
        )
        assert op.check_support(), "Unsupported configuration"
        op.compile()
        _cache_of_GroupedGemmSm100Objects[cache_key] = op

    _wrapper_memo[_memo_key] = (op, framework, expected_shape, expected_stride, c_dtype, d_dtype, is_dense)

    with kernel_range(f"grouped_gemm_{op_class._ARCH}"):
        _execute(
            op,
            framework,
            streaming_signal_workspace,
            a_tensor=a_tensor,
            c_tensor=internal_c,
            d_tensor=d_tensor,
            padded_offsets=padded_offsets,
            alpha_tensor=alpha_tensor,
            b_tensor=b_tensor if is_dense else None,
            b_ptrs=None if is_dense else b_ptrs,
            bias_tensor=bias_tensor,
            prob_tensor=prob_tensor,
            current_stream=current_stream,
        )
    return TupleDict(
        d_tensor=d_tensor,
        c_tensor=internal_c if generate_c else None,
    )


@cpp_launched(env=LAUNCHER_ENV, stream="current_stream")
def grouped_gemm_wrapper_sm100(
    a_tensor: torch.Tensor,
    padded_offsets: torch.Tensor,
    alpha_tensor: torch.Tensor,
    b_tensor: Optional[torch.Tensor] = None,
    bias_tensor: Optional[torch.Tensor] = None,
    b_ptrs: Optional[torch.Tensor] = None,
    n: Optional[int] = None,
    b_dtype: Optional[torch.dtype] = None,
    b_major: str = "k",
    prob_tensor: Optional[torch.Tensor] = None,
    acc_dtype: Optional[torch.dtype] = None,
    c_dtype: Optional[torch.dtype] = None,
    d_dtype: Optional[torch.dtype] = None,
    c_tensor: Optional[torch.Tensor] = None,
    d_tensor: Optional[torch.Tensor] = None,
    cd_major: str = "n",
    mma_tiler_mn: Optional[Tuple[int, int]] = None,
    cluster_shape_mn: Optional[Tuple[int, int]] = None,
    vector_f32: bool = False,
    m_aligned: int = 256,
    generate_c: bool = False,
    use_dynamic_sched: bool = False,
    current_stream: Optional[cuda.CUstream] = None,
) -> TupleDict:
    """BF16 grouped GEMM on SM100-class GPUs (tcgen05); see docs/operations/gemm_fusions/grouped_gemm.md."""
    return _grouped_gemm_wrapper(GroupedGemmSm100, **locals())


def grouped_gemm_wrapper_sm90(*args, **kwargs) -> TupleDict:
    """:func:`grouped_gemm_wrapper_sm100` on SM90 (Hopper): the same arguments and outputs, running the SM90 kernel.

    ``cudnn.ops.grouped_gemm_forward`` dispatches here on SM90 GPUs, after rejecting by name what the SM90 kernel lacks."""
    return _grouped_gemm_wrapper(GroupedGemmSm90, *args, **kwargs)


grouped_gemm_wrapper_sm90.__signature__ = inspect.signature(grouped_gemm_wrapper_sm100)


@cudnn_api(stability="experimental")
def grouped_gemm_forward(
    a_tensor: torch.Tensor,
    padded_offsets: torch.Tensor,
    alpha_tensor: torch.Tensor,
    b_tensor: Optional[torch.Tensor] = None,
    bias_tensor: Optional[torch.Tensor] = None,
    b_ptrs: Optional[torch.Tensor] = None,
    n: Optional[int] = None,
    b_dtype: Optional[torch.dtype] = None,
    b_major: str = "k",
    prob_tensor: Optional[torch.Tensor] = None,
    acc_dtype: Optional[torch.dtype] = None,
    c_dtype: Optional[torch.dtype] = None,
    d_dtype: Optional[torch.dtype] = None,
    c_tensor: Optional[torch.Tensor] = None,
    d_tensor: Optional[torch.Tensor] = None,
    cd_major: str = "n",
    mma_tiler_mn: Optional[Tuple[int, int]] = None,
    cluster_shape_mn: Optional[Tuple[int, int]] = None,
    vector_f32: bool = False,
    m_aligned: int = 256,
    generate_c: bool = False,
    use_dynamic_sched: Optional[bool] = None,
    current_stream: Optional[cuda.CUstream] = None,
    streaming_signal_capacity: Optional[int] = None,
    streaming_signal_workspace: Optional[torch.Tensor] = None,
    device_layout: bool = False,
    use_pdl: bool = False,
    launch_pdl_dependents_at_entry: bool = False,
) -> TupleDict:
    """BF16 MoE grouped GEMM on SM90 or SM100-class (tcgen05) GPUs.

    For expert ``g``, with ``A_g`` its rows of ``a_tensor``, ``B_g`` its ``(N, K)`` weight, ``prob`` the per-row
    ``prob_tensor`` and ``G = alpha[g] * A_g @ B_g.T``, the epilogue computes in FP32 and rounds each output once:

    - without ``bias_tensor``: ``C = G`` and ``D = prob * G``;
    - with ``bias_tensor`` (SM100-class only): ``C = G + prob * bias[:, g]`` and ``D = C``. ``prob`` scales only the
      bias term, and ``D`` is not multiplied by ``prob`` again.

    The arguments and outputs are those of ``grouped_gemm_wrapper_sm100`` (see
    docs/operations/gemm_fusions/grouped_gemm.md), and the call runs on the GPU that holds ``a_tensor``:

    - SM100-class GPUs (tcgen05) run ``grouped_gemm_wrapper_sm100``; ``use_dynamic_sched=None`` selects the static
      scheduler.
    - SM90 GPUs run the Hopper (WGMMA) kernel with the dynamic scheduler. It takes dense ``b_tensor`` (``b_major``
      ``"k"`` for the forward GEMM, ``"n"`` for the input gradient), BF16 or FP16 C/D, tiles with M in ``{64, 128}``,
      and no ``b_ptrs``, ``bias_tensor``, ``vector_f32=True`` or ``use_dynamic_sched=False``; those raise ``ValueError``.

    Streaming input (SM90 only; see docs/operations/moe/streaming_signal_contract.md, sections 4c and 4d): with
    ``streaming_signal_capacity`` a concurrent producer releases A one 256-row M tile at a time through ``signal[]`` in
    ``streaming_signal_workspace``, a caller-owned CUDA uint8 buffer of
    ``streaming_signal_workspace_offsets(streaming_signal_capacity=, num_experts=)["total_bytes"]`` bytes that the
    caller resets before every call (``reset_streaming_signal_workspace``); the call never allocates or resets it. It
    needs a CTA tile M of 128 and cluster (2, 1). ``device_layout`` lets the producer also write ``padded_offsets`` (the
    view ``layout[1:]``). ``use_pdl`` launches the GEMM as the programmatic dependent of the kernel before it (only with
    ``streaming_signal_capacity``: otherwise the claim counter reset is that kernel); ``launch_pdl_dependents_at_entry``
    lets the GEMM's own dependent launch: with ``streaming_signal_capacity`` once each CTA's claims have ended, not at
    entry, since until its last claim the GEMM waits on the producer (section 5). The defaults leave the call and its compiled kernel unchanged. On
    SM100-class GPUs, where ``grouped_gemm_wrapper_sm100`` runs, these options raise ``ValueError``.

    Args:
        a_tensor: CUDA torch tensor, ``(M, K)`` BF16 activations with 256-row padded expert segments.
        padded_offsets: int32 or int64 ``(experts,)`` cumulative padded row ends.
        use_dynamic_sched: ``True`` for the dynamic (atomic-counter) scheduler, ``False`` for the static one, ``None``
            for the architecture's default (static on SM100-class GPUs, dynamic on SM90).
        streaming_signal_capacity: ``signal[]`` entries (one per 256-row M tile of A), or ``None`` for no producer.
        streaming_signal_workspace: The caller-owned signal workspace; required exactly with ``streaming_signal_capacity``.

    Returns:
        TupleDict with ``d_tensor`` and ``c_tensor`` (``None`` unless ``generate_c``).

    Raises:
        ValueError: ``a_tensor`` is not a CUDA torch tensor, or an argument the GPU's kernel does not support.
        RuntimeError: the GPU is neither SM90 nor SM100-class.
    """
    args = dict(locals())
    if not is_torch_tensor(a_tensor) or not a_tensor.is_cuda:
        raise ValueError(f"grouped_gemm_forward takes CUDA torch tensors; got a_tensor of type {type(a_tensor).__name__}")
    from cudnn._device import device_info

    ordinal = a_tensor.device.index
    major, minor = device_info(ordinal).compute_capability
    # Support checks, compile, the default stream and the launch follow the operand's GPU; the caller's device is restored.
    with device_context(ordinal):
        if has_tcgen05(major):
            for name in _STREAMING_ARGUMENTS:
                value = args.pop(name)
                if value is not None and value is not False:
                    raise ValueError(f"{name} is not supported by grouped_gemm_forward on SM100-class GPUs; it is an SM90 option")
            args["use_dynamic_sched"] = bool(use_dynamic_sched)
            return grouped_gemm_wrapper_sm100(**args)
        if has_wgmma(major):
            _check_sm90_arguments(b_ptrs, bias_tensor, c_dtype, d_dtype, vector_f32, use_dynamic_sched)
            args["use_dynamic_sched"] = True
            return _grouped_gemm_wrapper(GroupedGemmSm90, **args)
    raise RuntimeError(f"grouped_gemm_forward requires an SM90 or SM100-class GPU; cuda:{ordinal} is SM{major}{minor}")


#: The streaming input options ``grouped_gemm_forward`` passes to the SM90 kernel (appended to its signature).
_STREAMING_ARGUMENTS = ("streaming_signal_capacity", "streaming_signal_workspace", "device_layout", "use_pdl", "launch_pdl_dependents_at_entry")


def _check_sm90_arguments(b_ptrs, bias_tensor, c_dtype, d_dtype, vector_f32, use_dynamic_sched) -> None:
    """Reject, by parameter name, what the SM90 kernel does not implement."""
    if b_ptrs is not None:
        raise ValueError("b_ptrs (discrete weights) is not supported on SM90; pass dense b_tensor")
    if bias_tensor is not None:
        raise ValueError("bias_tensor is not supported on SM90")
    for name, dtype in (("c_dtype", c_dtype), ("d_dtype", d_dtype)):
        if dtype is not None and _convert_to_cutlass_data_type(dtype) is cutlass.Float32:
            raise ValueError(f"{name}=float32 is not supported on SM90; use bfloat16 or float16")
    if vector_f32:
        raise ValueError("vector_f32=True is not supported on SM90")
    if use_dynamic_sched is False:
        raise ValueError("use_dynamic_sched=False is not supported on SM90, which runs the dynamic scheduler only")


grouped_gemm_wrapper_sm100.supports_bf16_canonical_layouts = True
grouped_gemm_wrapper_sm90.supports_bf16_canonical_layouts = True
grouped_gemm_forward.supports_bf16_canonical_layouts = True

__all__ = [
    "GroupedGemmSm100",
    "GroupedGemmSm90",
    "grouped_gemm_forward",
    "grouped_gemm_wrapper_sm100",
    "grouped_gemm_wrapper_sm90",
]
