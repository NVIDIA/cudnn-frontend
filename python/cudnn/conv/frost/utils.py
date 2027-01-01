# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared convolution geometry, layout, and storage helpers."""

import ctypes
from dataclasses import dataclass
from typing import Any, Optional, Sequence

from cuda.bindings import driver as cuda
import cudnn
import cutlass
from cudnn._device import pointer_device
from cudnn.datatypes import _cudnn_to_frost_dtype_name, _dlpack_code_bits
from cudnn.engines.base import BaseEngine, CompiledPlan, require_stream
from cudnn.frost import buffers

__all__ = [
    "_BLOCK_SCALE_OUTPUT_SPECS",
    "_CUTLASS_STORAGE_DTYPES",
    "_DenseConvPlan",
    "_HostScalarDescriptor",
    "_ONE",
    "_ZERO",
    "_channels_last_3d_stride",
    "_cutlass_block_scale_output_dtype",
    "_expected_output_shape",
    "_host_scalar_descriptor",
    "_physical_channel_shape",
    "_read_host_fp32_scalar",
    "_register_engines",
    "_storage_dtype_name",
    "_tuple_param",
    "_validate_knobs",
]

_ZERO = (0, 0, 0)
_ONE = (1, 1, 1)
_CUTLASS_STORAGE_DTYPES = {
    "float16": cutlass.Float16,
    "bfloat16": cutlass.BFloat16,
    "float32": cutlass.Float32,
    "float8_e4m3fn": cutlass.Float8E4M3FN,
    "float8_e5m2": cutlass.Float8E5M2,
}
_BLOCK_SCALE_OUTPUT_SPECS = {
    cudnn.data_type.FLOAT: ("float32", 32),
    cudnn.data_type.HALF: ("float16", 16),
    cudnn.data_type.BFLOAT16: ("bfloat16", 16),
    cudnn.data_type.FP8_E4M3: ("float8_e4m3fn", 8),
    cudnn.data_type.FP8_E5M2: ("float8_e5m2", 8),
    cudnn.data_type.FP4_E2M1: ("float4_e2m1fn_x2", 4),
}


def _storage_dtype_name(data_type) -> Optional[str]:
    name = _cudnn_to_frost_dtype_name(data_type)
    return name if name in _CUTLASS_STORAGE_DTYPES else None


def _tuple_param(node, name: str, default: Sequence[int]) -> tuple[int, ...]:
    value = node.params.get(name)
    if value is None and name in ("pre_padding", "post_padding"):
        value = node.params.get("padding")
    return tuple(default if value is None else value)


def _channels_last_3d_stride(dim: Sequence[int]) -> tuple[int, ...]:
    """Compact NCDHW/KCTRS stride with channel (axis 1) contiguous."""
    _n, c, d, h, w = (int(x) for x in dim)
    return (c * d * h * w, 1, h * w * c, w * c, c)


def _expected_output_shape(image, weight, pre_padding, post_padding, stride, dilation) -> tuple[int, ...]:
    spatial = tuple((image[i] + pre_padding[i - 2] + post_padding[i - 2] - dilation[i - 2] * (weight[i] - 1) - 1) // stride[i - 2] + 1 for i in range(2, 5))
    return (image[0], weight[0], *spatial)


def _physical_channel_shape(shape: Sequence[int], bits: int) -> tuple[int, ...]:
    """Translate a logical channels-first graph shape to its runtime carrier."""
    shape = tuple(int(extent) for extent in shape)
    if bits != 4:
        return shape
    if shape[1] % 2:
        raise ValueError(f"frost_conv: packed FP4 channel extent must be even; got {shape[1]}")
    return (shape[0], shape[1] // 2, *shape[2:])


def _cutlass_block_scale_output_dtype(data_type):
    if data_type == cudnn.data_type.FP4_E2M1:
        return cutlass.Float4E2M1FN

    dtype_name = _storage_dtype_name(data_type)
    if dtype_name is None:
        raise NotImplementedError(f"frost_conv: unsupported block-scaled convolution output dtype {data_type}")
    return _CUTLASS_STORAGE_DTYPES[dtype_name]


class _DenseConvPlan(CompiledPlan):
    """Shared compiled plan for dense 5D channels-last FROST convolution engines."""

    takes_variant_pack = True

    def __init__(self, owner: str, artifact, conv_node, roles: tuple[str, ...], tensors: tuple, device: int):
        self._owner = owner
        self._compiled = artifact
        self._roles = roles
        self._tensors = tensors
        self._shapes = tuple(tuple(t.dim) for t in tensors)
        self._device = device
        self._indices = None
        self._dtypes = tuple(_storage_dtype_name(t.data_type) for t in tensors)
        self._geometry = tuple(
            tuple(cutlass.Int32(v) for v in _tuple_param(conv_node, name, default))
            for name, default in (("pre_padding", _ZERO), ("post_padding", _ZERO), ("stride", _ONE), ("dilation", _ONE))
        )

    def _validate_operands(self, pack, *, launch_device: int):
        if launch_device != self._device:
            raise ValueError(f"{self._owner}: execution device differs from plan device")
        if self._indices is None:
            self._indices = [pack.index_of(t.uid) for t in self._tensors]
        operands = pack.operands(self._indices)
        for role, operand, shape, dtype in zip(self._roles, operands, self._shapes, self._dtypes):
            if tuple(operand.shape) != shape or tuple(operand.stride()) != _channels_last_3d_stride(shape):
                raise ValueError(f"{self._owner}: {role} must match the declared compact channels-last shape and stride")
            if operand.dtype != dtype or operand.data_ptr() % 16:
                raise ValueError(f"{self._owner}: {role} requires {dtype} storage and 16-byte alignment")
        return operands

    def _launch_stream(self, ctx) -> cuda.CUstream:
        return cuda.CUstream(require_stream(ctx.stream, self._owner))


_FP32_DLPACK_DTYPE = _dlpack_code_bits(cudnn.data_type.FLOAT)
_HOST_DLPACK_DEVICES = (1, 3)  # kDLCPU, kDLCUDAHost
_UNSET = object()


@dataclass(frozen=True)
class _HostScalarDescriptor:
    """Immutable graph-time declaration of an optional FP32 host scalar."""

    role: str
    uid: int | None
    scalar_type: Any
    default_value: float | None


def _host_scalar_descriptor(role: str, tensor) -> _HostScalarDescriptor:
    scalar_kind = getattr(tensor, "scalar_type", None)
    embedded = getattr(tensor, "pass_by_value", None)
    default_value = float(embedded) if embedded is not None else None
    return _HostScalarDescriptor(
        role=role,
        uid=int(tensor.uid),
        scalar_type=scalar_kind,
        default_value=default_value,
    )


def _read_host_fp32_scalar(
    variant_pack,
    spec: _HostScalarDescriptor,
    owner: str = "frost_conv",
    *,
    index: Any = _UNSET,
) -> cutlass.Float32:
    """Resolve and read an FP32 host scalar from a normalized VariantPack without copies or device sync."""
    if spec.uid is None or spec.scalar_type == cudnn.scalar_type.COMPILE_TIME_CONST:
        return cutlass.Float32(spec.default_value)

    if index is _UNSET:
        index = variant_pack.index_of_uid.get(spec.uid)
    filled = index is not None and variant_pack.native.is_filled(index)
    if not filled:
        if spec.scalar_type == cudnn.scalar_type.RUNTIME_PARAM:
            return cutlass.Float32(spec.default_value)
        raise ValueError(f"{owner}: missing host FP32 scalar binding for {spec.role} (uid {spec.uid})")

    ptr = int(variant_pack.native.pointer(index))
    if not ptr:
        raise ValueError(f"{owner}: {spec.role} must have a non-null host pointer")

    kind, _ = variant_pack.observed_device(index)
    if kind == -1:
        try:
            device = pointer_device(ptr)
        except RuntimeError as exc:
            raise ValueError(f"{owner}: {spec.role} host pointer could not be verified as host memory") from exc
        if device >= 0:
            raise ValueError(f"{owner}: {spec.role} must reside in host memory, not CUDA device {device}")
    elif kind not in _HOST_DLPACK_DEVICES:
        raise ValueError(f"{owner}: {spec.role} must reside in host memory")

    observed = variant_pack.observed_bytes(index)
    if 0 <= observed < 4:
        raise ValueError(f"{owner}: {spec.role} requires at least 4 bytes of host storage; got {observed}")

    dtype = variant_pack.native.dtype(index)
    if dtype != (0, 0) and dtype != _FP32_DLPACK_DTYPE:
        raise ValueError(f"{owner}: {spec.role} must have FP32 dtype; got DLPack dtype {dtype}")

    return cutlass.Float32(ctypes.c_float.from_address(ptr).value)


def _validate_knobs(owner: str, public: dict, defaults: dict, domains: dict) -> dict:
    """Validate public knob assignments against integer domain bounds and merge with defaults."""
    if any(key not in domains or type(value) is not int or value not in domains[key] for key, value in public.items()):
        raise ValueError(f"{owner}: unsupported configuration or knob")
    return defaults | public


def _register_engines(engine_classes: Sequence[type[BaseEngine]], ids: dict[str, int]) -> list[BaseEngine]:
    """Instantiate the requested engine classes with their manifest-assigned ids."""
    out = []
    for cls in engine_classes:
        if cls.name in ids:
            engine = cls()
            engine.engine_id = ids[cls.name]
            out.append(engine)
    return out
