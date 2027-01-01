# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Lightweight public tensor and format types for :mod:`cudnn.moe_ep`."""

from __future__ import annotations

import logging
import operator
from dataclasses import dataclass, fields, replace
from enum import Enum
from typing import Sequence, Tuple, Union

import torch

from cudnn._api import cudnn_api
from cudnn._experimental_warnings import warn_experimental_api_once
from ._math import ceil_div, positive_fp32

_logger = logging.getLogger(__name__)


class MoeFormat(str, Enum):
    """Data formats supported by the MoE+EP interface."""

    BF16 = "bf16"
    MXFP8 = "mxfp8"
    MXFP8_E5M2 = "mxfp8_e5m2"
    NVFP4 = "nvfp4"
    MXFP4 = "mxfp4"

    @property
    def _is_mxfp8(self) -> bool:
        return self in (MoeFormat.MXFP8, MoeFormat.MXFP8_E5M2)

    @property
    def _mxfp8_dtype(self) -> torch.dtype:
        if self is MoeFormat.MXFP8:
            return torch.float8_e4m3fn
        if self is MoeFormat.MXFP8_E5M2:
            return torch.float8_e5m2
        raise ValueError(f"{self.value} is not an MXFP8 operand format")


def parse_format(value: Union[MoeFormat, str]) -> MoeFormat:
    """Normalize a public format value."""

    if isinstance(value, MoeFormat):
        return value
    try:
        return MoeFormat(value.lower())
    except (AttributeError, ValueError) as exc:
        choices = ", ".join(item.value for item in MoeFormat)
        raise ValueError(f"unsupported format {value!r}; expected one of: {choices}") from exc


def _normalize_axis(axis: int, ndim: int) -> int:
    if isinstance(axis, bool):
        raise ValueError(f"axis must be an integer, got {axis!r}")
    try:
        axis = operator.index(axis)
    except TypeError as exc:
        raise ValueError(f"axis must be an integer, got {axis!r}") from exc
    normalized = axis + ndim if axis < 0 else axis
    if normalized < 0 or normalized >= ndim:
        raise ValueError(f"axis {axis} is out of range for a {ndim}-D tensor")
    return normalized


def _block_scaled_representation(
    fmt: MoeFormat,
    logical_shape: Tuple[int, ...],
    axis: int,
) -> tuple[Tuple[int, ...], Tuple[int, ...], torch.dtype, torch.dtype]:
    if fmt is MoeFormat.BF16:
        raise ValueError("BlockScaledTensor only represents mxfp8, nvfp4 or mxfp4")
    logical_extent = logical_shape[axis]
    block_size = 16 if fmt is MoeFormat.NVFP4 else 32
    payload_extent = logical_extent if fmt._is_mxfp8 else ceil_div(logical_extent, 2)
    data_shape = list(logical_shape)
    data_shape[axis] = payload_extent
    scale_shape = list(logical_shape)
    scale_shape[axis] = ceil_div(logical_extent, block_size)

    e4m3_dtype = getattr(torch, "float8_e4m3fn", None)
    if e4m3_dtype is None:
        raise RuntimeError("this PyTorch build does not provide torch.float8_e4m3fn")
    if fmt is not MoeFormat.NVFP4:
        scale_dtype = getattr(torch, "float8_e8m0fnu", None)
        if scale_dtype is None:
            raise RuntimeError("this PyTorch build does not provide torch.float8_e8m0fnu")
        data_dtype = fmt._mxfp8_dtype if fmt._is_mxfp8 else torch.uint8
    else:
        data_dtype = torch.uint8
        scale_dtype = e4m3_dtype
    return tuple(data_shape), tuple(scale_shape), data_dtype, scale_dtype


def _logical_f8_scales(raw, rows, cols):
    """Decode one F8_128x4 scale plane per expert, trimming padding."""
    experts = raw.shape[0]
    row_tiles, col_tiles = ceil_div(rows, 128), ceil_div(cols, 4)
    logical = raw.reshape(experts, row_tiles, col_tiles, 32, 4, 4).permute(0, 1, 4, 3, 2, 5)
    return logical.reshape(experts, row_tiles * 128, col_tiles * 4)[:, :rows, :cols]


_MASTER_WEIGHT_DTYPES = (torch.bfloat16, torch.float16, torch.float32)


def _inspect_master_weights(
    weights: torch.Tensor | Sequence[torch.Tensor] | torch.nn.ParameterList,
) -> tuple[tuple[int, ...], torch.device, torch.Tensor | list[torch.Tensor]]:
    """Host-only metadata check for 3D master weights or per-expert 2D sequences.

    Performs zero GPU allocations or kernel launches so geometry, norm, and
    capability gates can reject invalid calls before any stacking copy runs.
    """
    if isinstance(weights, torch.Tensor):
        return tuple(weights.shape), weights.device, weights
    if not isinstance(weights, (Sequence, torch.nn.ParameterList)) or isinstance(weights, (str, bytes, bytearray)):
        raise ValueError("expected master weights [E,2I,H] and [E,H,I] (or sequences of E 2D CUDA tensors) on one CUDA device")
    items = list(weights)
    if not items:
        raise ValueError("expected non-empty sequence of 2D CUDA master weight tensors")
    first = items[0]
    if not isinstance(first, torch.Tensor) or first.ndim != 2 or first.device.type != "cuda" or first.layout is not torch.strided:
        raise ValueError("expected sequence of strided 2D CUDA master weight tensors")
    if first.dtype not in _MASTER_WEIGHT_DTYPES:
        raise ValueError(f"expected BF16, FP16, or FP32 master weight tensors, got {first.dtype}")
    ref_shape = first.shape
    ref_dtype = first.dtype
    ref_device = first.device
    for t in items[1:]:
        if (
            not isinstance(t, torch.Tensor)
            or t.ndim != 2
            or t.layout is not torch.strided
            or t.shape != ref_shape
            or t.dtype != ref_dtype
            or t.device != ref_device
        ):
            raise ValueError("all per-expert master weight tensors must be strided 2D CUDA tensors with identical shape, dtype, and device")
    return (len(items), ref_shape[0], ref_shape[1]), ref_device, items


def _materialize_master_weights(spec: torch.Tensor | list[torch.Tensor]) -> torch.Tensor:
    """View a validated contiguous slab zero-copy, or stack separate 2D expert tensors."""
    if isinstance(spec, torch.Tensor):
        return spec
    items = spec
    first = items[0]
    e = len(items)
    rows, cols = first.shape
    if first.numel() > 0:
        elem_bytes = first.element_size()
        stride_elems = rows * cols
        stride_bytes = stride_elems * elem_bytes
        base_storage = first.untyped_storage()
        base_storage_ptr = base_storage.data_ptr()
        base_data_ptr = first.data_ptr()
        offset_bytes = first.storage_offset() * elem_bytes
        if (
            base_data_ptr == base_storage_ptr + offset_bytes
            and base_data_ptr % 16 == 0
            and offset_bytes + e * stride_bytes <= base_storage.nbytes()
            and all(
                t.is_contiguous()
                and not t.is_neg()
                and t.untyped_storage().data_ptr() == base_storage_ptr
                and t.data_ptr() == base_data_ptr + idx * stride_bytes
                for idx, t in enumerate(items)
            )
        ):
            return first.detach().as_strided((e, rows, cols), (stride_elems, cols, 1), storage_offset=first.storage_offset())
    return torch.stack([t.detach().resolve_neg() for t in items], dim=0)


def _quantize_master_pair(w1, w2, input_norm, fc1_norm_const, w1_norm, w2_norm, *, fused_forward, return_transpose):
    """Validate both master weights, then pack one projection at a time."""
    w1_shape, w1_dev, w1_spec = _inspect_master_weights(w1)
    w2_shape, w2_dev, w2_spec = _inspect_master_weights(w2)
    if (
        len(w1_shape) != 3
        or len(w2_shape) != 3
        or w1_dev.type != "cuda"
        or w2_dev != w1_dev
        or w1_shape[1] % 2 != 0
        or w2_shape != (w1_shape[0], w1_shape[2], w1_shape[1] // 2)
    ):
        raise ValueError("expected master weights [E,2I,H] and [E,H,I] on one CUDA device")
    e, two_i, h = w1_shape
    i = two_i // 2
    if min(e, i, h) < 1 or (fused_forward and (h % 128 or i % 128)) or (not fused_forward and (h % 16 or i % 16)):
        raise ValueError("invalid TRT-native NVFP4 matrix or scale geometry" if fused_forward else "invalid NVFP4 master weight dimensions")
    if input_norm is not None:
        if not isinstance(input_norm, torch.Tensor) or input_norm.numel() != 1:
            raise ValueError("input_norm must be a 1-element torch.Tensor")
        if input_norm.is_neg():
            raise ValueError("input_norm must not be a lazy-negative view")
    if fc1_norm_const is not None:
        if not isinstance(fc1_norm_const, torch.Tensor) or fc1_norm_const.numel() != e:
            raise ValueError(f"fc1_norm_const must be a torch.Tensor with {e} elements")
        if fc1_norm_const.is_neg():
            raise ValueError("fc1_norm_const must not be a lazy-negative view")
    w1_n_arg = None if w1_norm is None else positive_fp32(w1_norm, "w1_norm")
    w2_n_arg = None if w2_norm is None else positive_fp32(w2_norm, "w2_norm")
    dev = w1_dev
    from ._nvfp4_compat import require_nvfp4_cutedsl

    require_nvfp4_cutedsl("NVFP4 master weight quantization", dev)
    from cudnn.ops import nvfp4_weight_2d_quantize_forward

    from cudnn.quantize.nvfp4_training.api import _CUDA_GRID_YZ_MAX

    # The quantizer launches one grid.y block per 128 columns and one
    # grid.z block per expert. Expanded views can be huge even with tiny storage.
    for shape in (w1_shape, w2_shape):
        if e > _CUDA_GRID_YZ_MAX or ceil_div(shape[2], 128) > _CUDA_GRID_YZ_MAX:
            raise ValueError(f"weight shape {shape} exceeds CUDA grid y/z limits ({_CUDA_GRID_YZ_MAX})")

    def validate_tensor(spec):
        if not isinstance(spec, torch.Tensor):
            return
        if spec.dtype not in _MASTER_WEIGHT_DTYPES:
            raise ValueError(f"nvfp4_weight_2d_quantize_forward supports bf16/fp16/fp32; got {spec.dtype}")
        if spec.layout is not torch.strided or not spec.is_contiguous():
            raise ValueError("weight must be C-contiguous")
        if spec.data_ptr() % 16:
            raise ValueError(f"weight pointer must be 16-byte aligned; got 0x{spec.data_ptr():x}")

    validate_tensor(w1_spec)
    validate_tensor(w2_spec)
    in_norm = _master_norm(input_norm, 1, dev, fresh=True)
    a1_norm = _master_norm(fc1_norm_const, e, dev, fresh=True)
    enc1 = None if w1_n_arg is None else torch.tensor([w1_n_arg], dtype=torch.float32, device=dev)
    enc2 = None if w2_n_arg is None else torch.tensor([w2_n_arg], dtype=torch.float32, device=dev)

    # Release a stacked W1 before materializing W2. Graph capture reuses the
    # same addresses, and eager calls need only one stack at a time.
    def quantize(spec, scale, *, interleave):
        return nvfp4_weight_2d_quantize_forward(
            _materialize_master_weights(spec),
            scale,
            return_transpose=return_transpose,
            swizzle_scales=fused_forward,
            gate_up_interleave=interleave,
        )

    q1 = quantize(w1_spec, enc1, interleave=fused_forward)
    q2 = quantize(w2_spec, enc2, interleave=False)
    fc31_alpha = (q1["decode_scale"] / in_norm).expand(e).contiguous().to(torch.float32)
    fc2_alpha = (q2["decode_scale"] / a1_norm).to(torch.float32)
    scales = (in_norm, a1_norm, fc31_alpha, fc2_alpha)
    bw = None
    if return_transpose:
        w1_n = w1_n_arg if w1_n_arg is not None else q1["encode_scale"]
        w2_n = w2_n_arg if w2_n_arg is not None else q2["encode_scale"]
        w1t_t = BlockScaledTensor(q1["transposed_packed_tensor"].view(torch.uint8), q1["transposed_scale_tensor"], MoeFormat.NVFP4, (e, h, 2 * i))
        w2t_t = BlockScaledTensor(q2["transposed_packed_tensor"].view(torch.uint8), q2["transposed_scale_tensor"], MoeFormat.NVFP4, (e, i, h))
        bw = MoeEpNvfp4BackwardWeights(w1t_t, w2t_t, w1_n, w2_n, scales_swizzled=fused_forward)
    return w2_shape, q1, q2, scales, bw


def _fused_master_pack(cls, e, q1, q2, scales):
    return cls(
        q1["packed_tensor"].view(torch.uint8),
        q1["scale_tensor"].view(e, -1),
        q2["packed_tensor"].view(torch.uint8),
        q2["scale_tensor"].view(e, -1),
        *scales,
    )


@dataclass(frozen=True)
class BlockScaledTensor:
    """Logical MXFP8, MXFP4 or NVFP4 tensor with per-block scales.

    Scales use logical order by default. For unpadded NVFP4 backward weights
    with shape [E, N, K], ``scales_swizzled=True`` identifies F8_128x4 storage.
    """

    data: torch.Tensor
    scale: torch.Tensor
    format: Union[MoeFormat, str]
    logical_shape: Tuple[int, ...]
    axis: int = -1
    scales_swizzled: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.scales_swizzled, bool):
            raise TypeError("scales_swizzled must be a bool")
        if not isinstance(self.data, torch.Tensor):
            raise ValueError(f"data must be a torch.Tensor, got {type(self.data).__name__}")
        if not isinstance(self.scale, torch.Tensor):
            raise ValueError(f"scale must be a torch.Tensor, got {type(self.scale).__name__}")
        fmt = parse_format(self.format)
        if fmt is MoeFormat.BF16:
            raise ValueError("BlockScaledTensor only represents mxfp8, nvfp4 or mxfp4")
        if self.data.device != self.scale.device:
            raise ValueError(f"data device {self.data.device} does not match " f"scale device {self.scale.device}")
        try:
            raw_logical_shape = tuple(self.logical_shape)
        except TypeError as exc:
            raise ValueError("logical_shape must be an iterable of integers") from exc
        logical_shape = []
        for dim in raw_logical_shape:
            if isinstance(dim, bool):
                raise ValueError(f"logical_shape dimensions must be integers, got {dim!r}")
            try:
                dim = operator.index(dim)
            except TypeError as exc:
                raise ValueError(f"logical_shape dimensions must be integers, got {dim!r}") from exc
            if dim < 0:
                raise ValueError(f"logical_shape dimensions must be non-negative, got {dim}")
            logical_shape.append(dim)
        normalized_shape = tuple(logical_shape)
        axis = _normalize_axis(self.axis, len(normalized_shape))
        if self.scales_swizzled and (
            fmt is not MoeFormat.NVFP4 or len(normalized_shape) != 3 or axis != 2 or normalized_shape[1] % 128 or normalized_shape[2] % 64
        ):
            raise ValueError("scales_swizzled=True requires unpadded NVFP4 [E, N, K] weights with N % 128 == K % 64 == 0")
        (
            expected_data_shape,
            expected_scale_shape,
            expected_data_dtype,
            expected_scale_dtype,
        ) = _block_scaled_representation(fmt, normalized_shape, axis)
        if tuple(self.data.shape) != expected_data_shape:
            raise ValueError(f"{fmt.value} data shape must be {expected_data_shape}, " f"got {tuple(self.data.shape)}")
        if tuple(self.scale.shape) != expected_scale_shape:
            raise ValueError(f"{fmt.value} scale shape must be {expected_scale_shape}, " f"got {tuple(self.scale.shape)}")
        if self.data.dtype is not expected_data_dtype:
            raise ValueError(f"{fmt.value} data must have dtype {expected_data_dtype}, " f"got {self.data.dtype}")
        if self.scale.dtype is not expected_scale_dtype:
            raise ValueError(f"{fmt.value} scale must have dtype {expected_scale_dtype}, " f"got {self.scale.dtype}")
        object.__setattr__(self, "format", fmt)
        object.__setattr__(self, "logical_shape", normalized_shape)
        object.__setattr__(self, "axis", axis)

    @property
    def shape(self) -> Tuple[int, ...]:
        return self.logical_shape

    @property
    def device(self) -> torch.device:
        return self.data.device

    @property
    def block_size(self) -> int:
        return 16 if self.format is MoeFormat.NVFP4 else 32

    def dequantize(self, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        """Decode the logical values, restoring F8_128x4 scales to row order when needed."""

        logical_extent = self.logical_shape[self.axis]
        scale = self.scale.movedim(self.axis, -1)
        if self.scales_swizzled:
            scale = _logical_f8_scales(scale, scale.shape[1], scale.shape[2])
        scale = scale.float()
        expanded_scale = scale.repeat_interleave(
            self.block_size,
            dim=-1,
        )[..., :logical_extent]

        if self.format._is_mxfp8:
            values = self.data.movedim(self.axis, -1).float()
        else:
            packed = self.data.movedim(self.axis, -1)
            low = packed & 0x0F
            high = packed >> 4
            codes = torch.stack((low, high), dim=-1).flatten(-2)[..., :logical_extent]
            table = torch.tensor(
                [
                    0.0,
                    0.5,
                    1.0,
                    1.5,
                    2.0,
                    3.0,
                    4.0,
                    6.0,
                    -0.0,
                    -0.5,
                    -1.0,
                    -1.5,
                    -2.0,
                    -3.0,
                    -4.0,
                    -6.0,
                ],
                dtype=torch.float32,
                device=packed.device,
            )
            values = table[codes.long()]

        return (values * expanded_scale).movedim(-1, self.axis).to(dtype)


class MoeEpNativeWeightLayout(str, Enum):
    """Versioned kernel-native MXFP8 weight layouts."""

    FORWARD_FC1_GATE_UP_INTERLEAVED_32_V1 = "mxfp8.forward_fc1.gate_up_interleaved_32.blocked_sf.v1"
    FORWARD_FC2_K_MAJOR_V1 = "mxfp8.forward_fc2.k_major.blocked_sf.v1"
    BACKWARD_W2_TRANSPOSE_V1 = "mxfp8.backward_w2_transpose.contiguous.blocked_sf.v1"
    BACKWARD_W1_TRANSPOSE_GATE_UP_INTERLEAVED_32_V1 = "mxfp8.backward_w1_transpose.gate_up_interleaved_32.blocked_sf.v1"
    BACKWARD_W2_DGRAD_NK_ROW_MAJOR_V1 = "mxfp8.backward_w2_dgrad.nk_row_major.blocked_sf.v1"
    BACKWARD_W1_DGRAD_GATE_UP_INTERLEAVED_32_NK_ROW_MAJOR_V1 = "mxfp8.backward_w1_dgrad.gate_up_interleaved_32.nk_row_major.blocked_sf.v1"


class MoeEpNativeWeightStorageMode(str, Enum):
    """Addressing mode used by kernel-native training weights."""

    CONTIGUOUS = "contiguous"
    DISCRETE = "discrete"


def parse_native_weight_storage_mode(
    value: Union[MoeEpNativeWeightStorageMode, str],
) -> MoeEpNativeWeightStorageMode:
    """Normalize a native training-weight storage mode."""

    if isinstance(value, MoeEpNativeWeightStorageMode):
        return value
    try:
        return MoeEpNativeWeightStorageMode(value.lower())
    except (AttributeError, ValueError) as exc:
        choices = ", ".join(mode.value for mode in MoeEpNativeWeightStorageMode)
        raise ValueError(f"unsupported native weight storage mode {value!r}; " f"expected one of: {choices}") from exc


@dataclass(frozen=True)
class MoeEpForwardWeights:
    """Logical gate-then-up weights for MXFP8 packing or direct BF16 forward."""

    fc1: MoeTensor
    fc2: MoeTensor


@dataclass(frozen=True)
class MoeEpBackwardWeights:
    """Logical gate-then-up MXFP8 transpose sources for the fallback packer."""

    w2_transpose: BlockScaledTensor
    w1_transpose: BlockScaledTensor


@dataclass(frozen=True)
class MoeEpNativeWeight:
    """One kernel-executable payload plus Rubin blocked/interleaved scales."""

    payload: torch.Tensor
    scale: torch.Tensor
    layout_id: Union[MoeEpNativeWeightLayout, str]

    def __post_init__(self) -> None:
        if not isinstance(self.payload, torch.Tensor):
            raise TypeError("payload must be a torch.Tensor, " f"got {type(self.payload).__name__}")
        if not isinstance(self.scale, torch.Tensor):
            raise TypeError("scale must be a torch.Tensor, " f"got {type(self.scale).__name__}")
        if self.payload.device != self.scale.device:
            raise ValueError(f"payload device {self.payload.device} does not match " f"scale device {self.scale.device}")
        try:
            layout_id = MoeEpNativeWeightLayout(self.layout_id)
        except (TypeError, ValueError) as exc:
            choices = ", ".join(layout.value for layout in MoeEpNativeWeightLayout)
            raise ValueError(f"unsupported native weight layout_id {self.layout_id!r}; " f"expected one of: {choices}") from exc
        object.__setattr__(self, "layout_id", layout_id)

    @property
    def device(self) -> torch.device:
        return self.payload.device


@dataclass(frozen=True)
class MoeEpNativeForwardWeights:
    """Independent kernel-native weights consumed by one forward call."""

    fc1: MoeEpNativeWeight
    fc2: MoeEpNativeWeight


@dataclass(frozen=True)
class MoeEpNativeBackwardWeights:
    """Independent kernel-native transpose weights consumed by one backward."""

    w2_transpose: MoeEpNativeWeight
    w1_transpose: MoeEpNativeWeight


@dataclass(frozen=True)
class MoeEpNativeDiscreteWeight:
    """Device pointer arrays for one independently allocated expert weight."""

    payload_ptrs: torch.Tensor
    scale_ptrs: torch.Tensor
    layout_id: Union[MoeEpNativeWeightLayout, str]
    operand_format: MoeFormat = MoeFormat.MXFP8

    def __post_init__(self) -> None:
        if not isinstance(self.operand_format, MoeFormat) or not self.operand_format._is_mxfp8:
            raise ValueError("operand_format must be MXFP8 or MXFP8_E5M2")
        if not isinstance(self.payload_ptrs, torch.Tensor):
            raise TypeError("payload_ptrs must be a torch.Tensor, " f"got {type(self.payload_ptrs).__name__}")
        if not isinstance(self.scale_ptrs, torch.Tensor):
            raise TypeError("scale_ptrs must be a torch.Tensor, " f"got {type(self.scale_ptrs).__name__}")
        if self.payload_ptrs.device != self.scale_ptrs.device:
            raise ValueError(f"payload_ptrs device {self.payload_ptrs.device} does not match " f"scale_ptrs device {self.scale_ptrs.device}")
        try:
            layout_id = MoeEpNativeWeightLayout(self.layout_id)
        except (TypeError, ValueError) as exc:
            choices = ", ".join(layout.value for layout in MoeEpNativeWeightLayout)
            raise ValueError(f"unsupported native weight layout_id {self.layout_id!r}; " f"expected one of: {choices}") from exc
        object.__setattr__(self, "layout_id", layout_id)

    @property
    def device(self) -> torch.device:
        return self.payload_ptrs.device


@dataclass(frozen=True)
class MoeEpNativeDiscreteForwardWeights:
    """Discrete kernel-native weights consumed by one training forward."""

    fc1: MoeEpNativeDiscreteWeight
    fc2: MoeEpNativeDiscreteWeight


@dataclass(frozen=True)
class MoeEpNativeDiscreteBackwardWeights:
    """Discrete kernel-native dgrad weights in upstream row-major GEMM layout."""

    w2_transpose: MoeEpNativeDiscreteWeight
    w1_transpose: MoeEpNativeDiscreteWeight


@dataclass(frozen=True)
class MoeEpForwardWeightStaging:
    """Caller-owned destinations used by forward weight materialization."""

    fc1_payload: torch.Tensor
    fc1_scale: torch.Tensor
    fc2_payload: torch.Tensor
    fc2_scale: torch.Tensor


@dataclass(frozen=True)
class MoeEpBackwardWeightStaging:
    """Caller-owned destinations used by backward weight materialization."""

    w2_transpose_payload: torch.Tensor
    w2_transpose_scale: torch.Tensor
    w1_transpose_payload: torch.Tensor
    w1_transpose_scale: torch.Tensor


def _master_norm(value: torch.Tensor | None, count: int, device: torch.device, *, fresh: bool) -> torch.Tensor:
    """Fresh packs own writable norms. Repacking can read the destination slot directly."""
    if value is None:
        return torch.ones(count, dtype=torch.float32, device=device)
    return value.to(device=device, dtype=torch.float32, copy=fresh, memory_format=torch.contiguous_format).reshape(count)


def _check_out_tensor(
    t: torch.Tensor,
    *,
    name: str,
    shape: tuple[int, ...],
    dtypes: tuple[torch.dtype, ...],
    device: torch.device,
    align: int = 0,
) -> None:
    if not isinstance(t, torch.Tensor):
        raise TypeError(f"out.{name} must be a torch.Tensor")
    if t.shape != shape or t.dtype not in dtypes or t.device != device or not t.is_contiguous():
        raise ValueError(f"out.{name} must be contiguous with shape {shape}, dtype in {dtypes}, on {device}")
    if t.is_neg():
        raise ValueError(f"out.{name} must not be a lazy-negative view")
    if align and t.data_ptr() % align != 0:
        raise ValueError(f"out.{name} must be {align}-byte aligned")


def _collect_fw_out_tensors(
    out_fw,
    *,
    e: int,
    h: int,
    i: int,
    device: torch.device,
    fused_forward: bool,
) -> dict[str, torch.Tensor]:
    expected_cls = MoeEpNvfp4FusedForwardWeights if fused_forward else MoeEpNvfp4ForwardWeights
    if not isinstance(out_fw, expected_cls):
        raise TypeError(f"out forward weights must be {expected_cls.__name__}, got {type(out_fw).__name__}")
    fp4_dtype = getattr(torch, "float4_e2m1fn_x2", None)
    valid_payload = (torch.uint8, fp4_dtype) if fp4_dtype is not None else (torch.uint8,)
    writable: dict[str, torch.Tensor] = {}
    if fused_forward:
        _check_out_tensor(out_fw.fc1_weight, name="fw.fc1_weight", shape=(e, 2 * i, h // 2), dtypes=valid_payload, device=device, align=16)
        _check_out_tensor(
            out_fw.fc1_weight_sf,
            name="fw.fc1_weight_sf",
            shape=(e, 2 * i * h // 16),
            dtypes=(torch.uint8, torch.float8_e4m3fn),
            device=device,
            align=16,
        )
        _check_out_tensor(out_fw.fc2_weight, name="fw.fc2_weight", shape=(e, h, i // 2), dtypes=valid_payload, device=device, align=16)
        _check_out_tensor(
            out_fw.fc2_weight_sf,
            name="fw.fc2_weight_sf",
            shape=(e, h * i // 16),
            dtypes=(torch.uint8, torch.float8_e4m3fn),
            device=device,
            align=16,
        )
        writable["fw.fc1_weight"] = out_fw.fc1_weight
        writable["fw.fc1_weight_sf"] = out_fw.fc1_weight_sf
        writable["fw.fc2_weight"] = out_fw.fc2_weight
        writable["fw.fc2_weight_sf"] = out_fw.fc2_weight_sf
    else:
        if out_fw.fc1.scales_swizzled or out_fw.fc2.scales_swizzled:
            raise ValueError("out logical forward weights must have logical (unswizzled) scales")
        if out_fw.fc1.logical_shape != (e, 2 * i, h) or out_fw.fc2.logical_shape != (e, h, i):
            raise ValueError("out forward weight logical shapes do not match master weights")
        _check_out_tensor(out_fw.fc1.data, name="fw.fc1.data", shape=(e, 2 * i, h // 2), dtypes=valid_payload, device=device)
        _check_out_tensor(out_fw.fc1.scale, name="fw.fc1.scale", shape=(e, 2 * i, h // 16), dtypes=(torch.float8_e4m3fn,), device=device)
        _check_out_tensor(out_fw.fc2.data, name="fw.fc2.data", shape=(e, h, i // 2), dtypes=valid_payload, device=device)
        _check_out_tensor(out_fw.fc2.scale, name="fw.fc2.scale", shape=(e, h, i // 16), dtypes=(torch.float8_e4m3fn,), device=device)
        writable["fw.fc1.data"] = out_fw.fc1.data
        writable["fw.fc1.scale"] = out_fw.fc1.scale
        writable["fw.fc2.data"] = out_fw.fc2.data
        writable["fw.fc2.scale"] = out_fw.fc2.scale
    for name, expected_numel in (("input_norm", 1), ("fc1_norm_const", e), ("fc31_alpha", e), ("fc2_alpha", e)):
        t = getattr(out_fw, name)
        if not isinstance(t, torch.Tensor) or t.dtype != torch.float32 or t.device != device or not t.is_contiguous():
            raise ValueError(f"out.fw.{name} must be a contiguous float32 tensor on {device}")
        if (t.numel() != 1) if name == "input_norm" else (t.shape != (expected_numel,)):
            raise ValueError(f"out.fw.{name} shape does not match master weights")
        if t.is_neg():
            raise ValueError(f"out.fw.{name} must not be a lazy-negative view")
        writable[f"fw.{name}"] = t
    return writable


def _validate_out_aliasing(
    writable: dict[str, torch.Tensor],
    *,
    w1: torch.Tensor,
    w2: torch.Tensor,
    input_norm: torch.Tensor | None,
    fc1_norm_const: torch.Tensor | None,
    out_fw,
) -> None:
    from ._validation import validate_readonly_against_outputs, validate_training_non_aliasing

    if not torch.is_inference_mode_enabled():
        for name, tensor in writable.items():
            if tensor.is_inference():
                raise RuntimeError(f"out.{name} is an inference tensor and can only be updated in inference mode")
    validate_training_non_aliasing(writable)
    validate_readonly_against_outputs({"w1": w1, "w2": w2}, writable)
    if input_norm is not None:
        same_slot = (
            input_norm.device == out_fw.input_norm.device
            and input_norm.dtype == torch.float32
            and input_norm.is_contiguous()
            and input_norm.numel() == out_fw.input_norm.numel()
            and input_norm.data_ptr() == out_fw.input_norm.data_ptr()
        )
        targets = {k: v for k, v in writable.items() if not (same_slot and k == "fw.input_norm")}
        validate_readonly_against_outputs({"input_norm": input_norm}, targets)
    if fc1_norm_const is not None:
        same_slot = (
            fc1_norm_const.device == out_fw.fc1_norm_const.device
            and fc1_norm_const.dtype == torch.float32
            and fc1_norm_const.is_contiguous()
            and fc1_norm_const.shape == out_fw.fc1_norm_const.shape
            and fc1_norm_const.data_ptr() == out_fw.fc1_norm_const.data_ptr()
        )
        targets = {k: v for k, v in writable.items() if not (same_slot and k == "fw.fc1_norm_const")}
        validate_readonly_against_outputs({"fc1_norm_const": fc1_norm_const}, targets)


def _validate_fused_forward_out(
    out_fw,
    *,
    e: int,
    h: int,
    i: int,
    device: torch.device,
    w1: torch.Tensor,
    w2: torch.Tensor,
    input_norm: torch.Tensor | None,
    fc1_norm_const: torch.Tensor | None,
) -> None:
    writable = _collect_fw_out_tensors(out_fw, e=e, h=h, i=i, device=device, fused_forward=True)
    _validate_out_aliasing(writable, w1=w1, w2=w2, input_norm=input_norm, fc1_norm_const=fc1_norm_const, out_fw=out_fw)


def _validate_master_2d_out_pair(
    out,
    *,
    e: int,
    h: int,
    i: int,
    device: torch.device,
    fused_forward: bool,
    swz_t: bool,
    w1: torch.Tensor,
    w2: torch.Tensor,
    input_norm: torch.Tensor | None,
    fc1_norm_const: torch.Tensor | None,
    w1_n_arg: float | None,
    w2_n_arg: float | None,
) -> None:
    if not isinstance(out, tuple) or len(out) != 2:
        raise TypeError("out must be a (forward_weights, backward_weights) 2-tuple")
    out_fw, out_bw = out
    writable = _collect_fw_out_tensors(out_fw, e=e, h=h, i=i, device=device, fused_forward=fused_forward)
    if not isinstance(out_bw, MoeEpNvfp4BackwardWeights):
        raise TypeError(f"out[1] must be MoeEpNvfp4BackwardWeights, got {type(out_bw).__name__}")
    if out_bw.scales_swizzled != swz_t:
        raise ValueError(f"out[1].scales_swizzled ({out_bw.scales_swizzled}) must match fused_forward layout ({swz_t})")
    if out_bw.w1_transpose.logical_shape != (e, h, 2 * i) or out_bw.w2_transpose.logical_shape != (e, i, h):
        raise ValueError("out[1] backward weight logical shapes do not match master weights")
    fp4_dtype = getattr(torch, "float4_e2m1fn_x2", None)
    valid_payload = (torch.uint8, fp4_dtype) if fp4_dtype is not None else (torch.uint8,)
    align = 16 if swz_t else 0
    _check_out_tensor(out_bw.w1_transpose.data, name="bw.w1_transpose.data", shape=(e, h, i), dtypes=valid_payload, device=device, align=align)
    _check_out_tensor(
        out_bw.w1_transpose.scale, name="bw.w1_transpose.scale", shape=(e, h, 2 * i // 16), dtypes=(torch.float8_e4m3fn,), device=device, align=align
    )
    _check_out_tensor(out_bw.w2_transpose.data, name="bw.w2_transpose.data", shape=(e, i, h // 2), dtypes=valid_payload, device=device, align=align)
    _check_out_tensor(out_bw.w2_transpose.scale, name="bw.w2_transpose.scale", shape=(e, i, h // 16), dtypes=(torch.float8_e4m3fn,), device=device, align=align)
    writable["bw.w1_transpose.data"] = out_bw.w1_transpose.data
    writable["bw.w1_transpose.scale"] = out_bw.w1_transpose.scale
    writable["bw.w2_transpose.data"] = out_bw.w2_transpose.data
    writable["bw.w2_transpose.scale"] = out_bw.w2_transpose.scale
    for name, arg in (("w1_norm", w1_n_arg), ("w2_norm", w2_n_arg)):
        val = getattr(out_bw, name)
        if isinstance(val, torch.Tensor):
            if val.dtype != torch.float32 or val.device != device or val.numel() != 1 or not val.is_contiguous() or val.is_neg():
                raise ValueError(f"out[1].{name} must be a contiguous 1-element float32 tensor on {device}")
            writable[f"bw.{name}"] = val
        else:
            if arg is None:
                raise ValueError(f"in-place auto-amax from_master_2d requires a Tensor out[1].{name}")
            if float(val) != float(arg):
                raise ValueError(f"out[1].{name} ({val}) is a frozen float and must match explicit {name} ({arg})")
    _validate_out_aliasing(writable, w1=w1, w2=w2, input_norm=input_norm, fc1_norm_const=fc1_norm_const, out_fw=out_fw)


@dataclass(frozen=True)
class MoeEpNvfp4ForwardWeights:
    """Logical NVFP4 forward weights ``[E, 2I, H]`` and ``[E, H, I]`` with per-expert scales."""

    fc1: BlockScaledTensor
    fc2: BlockScaledTensor
    input_norm: torch.Tensor
    fc1_norm_const: torch.Tensor
    fc31_alpha: torch.Tensor
    fc2_alpha: torch.Tensor

    def __post_init__(self):
        if not isinstance(self.fc1, BlockScaledTensor) or not isinstance(self.fc2, BlockScaledTensor):
            raise TypeError("fc1 and fc2 must be BlockScaledTensor instances")
        if self.fc1.scales_swizzled or self.fc2.scales_swizzled:
            raise ValueError("MoeEpNvfp4ForwardWeights requires logical scales")
        if self.fc1.format is not MoeFormat.NVFP4 or self.fc2.format is not MoeFormat.NVFP4:
            raise ValueError("MoeEpNvfp4ForwardWeights requires MoeFormat.NVFP4 matrices")
        if len(self.fc1.shape) != 3 or len(self.fc2.shape) != 3 or self.fc1.axis != 2 or self.fc2.axis != 2:
            raise ValueError("MoeEpNvfp4ForwardWeights requires 3D K-packed (axis=2) NVFP4 matrices")
        if self.fc2.device != self.fc1.device:
            raise ValueError(f"FC1 ({self.fc1.device}) and FC2 ({self.fc2.device}) NVFP4 weights must reside on one device")
        experts, gateup, hidden = self.fc1.shape
        if gateup % 2 or self.fc2.shape != (experts, hidden, gateup // 2):
            raise ValueError("inconsistent FC1 and FC2 NVFP4 weight geometry")
        if self.fc1.scale.is_neg() or self.fc2.scale.is_neg():
            raise ValueError("NVFP4 weight scale tensors must not be lazy-negative views")
        for name in ("input_norm", "fc1_norm_const", "fc31_alpha", "fc2_alpha"):
            value = getattr(self, name)
            if value.dtype != torch.float32 or value.device != self.fc1.device or (value.numel() != 1 if name == "input_norm" else value.shape != (experts,)):
                raise ValueError(f"invalid checkpoint scale {name}")
            if self.fc1.device.type != "cuda" and not bool((torch.isfinite(value) & (value > 0)).all()):
                raise ValueError(f"{name} must contain finite positive checkpoint scales")
        if self.fc1.device.type == "cuda":
            combined = torch.cat((self.input_norm.reshape(1), self.fc1_norm_const, self.fc31_alpha, self.fc2_alpha))
            torch._assert_async((torch.isfinite(combined) & (combined > 0)).all(), "NVFP4 checkpoint scales must contain finite positive values")

    @classmethod
    def from_trtllm(cls, view, input_norm, *, input_channel_scale):
        """Import a checkpoint view and the owning module's optional fc31_act_scale."""
        if input_channel_scale is not None or getattr(view, "fc31_act_scale", None) is not None:
            raise ValueError("NVFP4 training does not implement the input channel scale gradient")

        def decode(data, sf, gate_up):
            if data.ndim != 3 or data.dtype not in (torch.uint8, getattr(torch, "float4_e2m1fn_x2", None)):
                raise ValueError("expected a rank-3 packed NVFP4 weight payload")
            experts, rows, k_bytes = data.shape
            cols = k_bytes // 8
            row_tiles, col_tiles = ceil_div(rows, 128), ceil_div(cols, 4)
            sf_bytes = row_tiles * col_tiles * 512
            if sf.dtype not in (torch.uint8, torch.float8_e4m3fn) or sf.ndim != 2 or sf.shape[0] != experts or sf.shape[1] < sf_bytes:
                raise ValueError(f"expected a flat E4M3 scale carrier per expert with at least {sf_bytes} bytes")
            if sf.is_neg():
                raise ValueError("NVFP4 weight scale tensors must not be lazy-negative views")
            raw = sf.view(torch.uint8)[:, :sf_bytes]
            logical = _logical_f8_scales(raw, rows, cols)
            data = data.view(torch.uint8)
            if gate_up:

                def separate(t):
                    return t.reshape(experts, rows // 32, 2, 16, -1).transpose(1, 2).reshape(experts, rows, -1)

                data, logical = separate(data), separate(logical)
            return BlockScaledTensor(data.contiguous(), logical.contiguous().view(torch.float8_e4m3fn), MoeFormat.NVFP4, (experts, rows, 2 * k_bytes))

        return cls(
            decode(view.fc1_weight, view.fc1_weight_sf, True),
            decode(view.fc2_weight, view.fc2_weight_sf, False),
            input_norm,
            view.fc1_norm_const,
            view.fc31_alpha,
            view.fc2_alpha,
        )

    @classmethod
    @torch.no_grad()
    def from_master_2d(
        cls,
        w1: torch.Tensor | Sequence[torch.Tensor] | torch.nn.ParameterList,
        w2: torch.Tensor | Sequence[torch.Tensor] | torch.nn.ParameterList,
        *,
        input_norm: torch.Tensor | None = None,
        fc1_norm_const: torch.Tensor | None = None,
        w1_norm: float | None = None,
        w2_norm: float | None = None,
        fused_forward: bool = False,
        out: tuple["MoeEpNvfp4ForwardWeights | MoeEpNvfp4FusedForwardWeights", "MoeEpNvfp4BackwardWeights"] | None = None,
    ):
        """Quantize BF16/FP16/FP32 CUDA master weights ``[E, 2I, H]`` and ``[E, H, I]`` with 2D 16x16 block scaling.

        Each of ``w1`` and ``w2`` may be either a C-contiguous, 16-byte-aligned 3D CUDA
        tensor or a non-empty sequence (including ``torch.nn.ParameterList``) of ``E`` 2D
        CUDA expert tensors ``(2I, H)`` / ``(H, I)`` of the same dtype within each sequence.
        Adjacent contiguous slices in expert order with a 16-byte-aligned base share
        storage unless a slice is lazy-negative. Other sequences are stacked into a
        contiguous 3D tensor one projection at a time. Requires one
        SM100-family GPU with ``E > 0`` and ``H, I > 0`` divisible by 16 (or divisible
        by 128 when ``fused_forward=True``). Returns ``(MoeEpNvfp4FusedForwardWeights,
        MoeEpNvfp4BackwardWeights)`` when ``fused_forward=True``, or
        ``(MoeEpNvfp4ForwardWeights, MoeEpNvfp4BackwardWeights)`` when
        ``fused_forward=False``, whose ``W`` and ``W^T`` packs are bitwise
        transpose-consistent. When ``fused_forward=True``, ``bw.scales_swizzled`` is
        ``True`` and ``bw.w1_transpose.scale`` / ``bw.w2_transpose.scale`` are stored
        directly in Blackwell F8_128x4 layout. Each transpose records the layout
        so its ``dequantize()`` can restore logical scale order.

        Fresh packs own contiguous FP32 copies of ``input_norm`` (one element) and
        ``fc1_norm_const`` (E elements) on the weights' device. Both default to ones
        on every call and must be finite and positive (checked asynchronously).
        Pass the corresponding output fields to reuse their values when repacking.

        When ``out=(fw, bw)`` is supplied, validates that ``fw`` and ``bw`` match the
        requested geometry, device, layout, contiguity, alignment, and non-aliasing
        contracts, updates their tensors in place (preserving device addresses so
        direct-weight CUDA graphs stay cached across optimizer steps), and returns
        ``out``. Auto-amax quantization (``w1_norm=None`` / ``w2_norm=None``) requires
        tensor ``bw.w1_norm`` / ``bw.w2_norm`` fields; explicit float norms must match
        any frozen float norm fields on ``bw``. Finish using the old weights before
        repacking. Writes run on the current stream and affect all views of ``out``.
        Outputs containing inference tensors require ``torch.inference_mode()``.
        """
        w1_shape, w1_dev, w1_spec = _inspect_master_weights(w1)
        w2_shape, w2_dev, w2_spec = _inspect_master_weights(w2)
        if (
            len(w1_shape) != 3
            or len(w2_shape) != 3
            or w1_dev.type != "cuda"
            or w2_dev != w1_dev
            or w1_shape[1] % 2 != 0
            or w2_shape != (w1_shape[0], w1_shape[2], w1_shape[1] // 2)
        ):
            raise ValueError("expected master weights [E,2I,H] and [E,H,I] on one CUDA device")
        e, two_i, h = w1_shape
        i = two_i // 2
        if min(e, i, h) < 1 or (fused_forward and (h % 128 or i % 128)) or (not fused_forward and (h % 16 or i % 16)):
            raise ValueError("invalid TRT-native NVFP4 matrix or scale geometry" if fused_forward else "invalid NVFP4 master weight dimensions")
        if input_norm is not None:
            if not isinstance(input_norm, torch.Tensor) or input_norm.numel() != 1:
                raise ValueError("input_norm must be a 1-element torch.Tensor")
            if input_norm.is_neg():
                raise ValueError("input_norm must not be a lazy-negative view")
        if fc1_norm_const is not None:
            if not isinstance(fc1_norm_const, torch.Tensor) or fc1_norm_const.numel() != e:
                raise ValueError(f"fc1_norm_const must be a torch.Tensor with {e} elements")
            if fc1_norm_const.is_neg():
                raise ValueError("fc1_norm_const must not be a lazy-negative view")
        w1_n_arg = None if w1_norm is None else positive_fp32(w1_norm, "w1_norm")
        w2_n_arg = None if w2_norm is None else positive_fp32(w2_norm, "w2_norm")
        dev = w1_dev
        swz_t = bool(fused_forward and h % 128 == 0 and i % 128 == 0)
        if out is not None:
            w1_t = _materialize_master_weights(w1_spec)
            w2_t = _materialize_master_weights(w2_spec)
            _validate_master_2d_out_pair(
                out,
                e=e,
                h=h,
                i=i,
                device=dev,
                fused_forward=fused_forward,
                swz_t=swz_t,
                w1=w1_t,
                w2=w2_t,
                input_norm=input_norm,
                fc1_norm_const=fc1_norm_const,
                w1_n_arg=w1_n_arg,
                w2_n_arg=w2_n_arg,
            )
            from ._nvfp4_compat import require_nvfp4_cutedsl

            require_nvfp4_cutedsl("NVFP4 master weight quantization", dev)
            from cudnn.ops import nvfp4_weight_2d_quantize_forward

            in_norm = _master_norm(input_norm, 1, dev, fresh=False)
            a1_norm = _master_norm(fc1_norm_const, e, dev, fresh=False)
            enc1 = None if w1_n_arg is None else torch.tensor([w1_n_arg], dtype=torch.float32, device=dev)
            enc2 = None if w2_n_arg is None else torch.tensor([w2_n_arg], dtype=torch.float32, device=dev)
            w1_t = w1_t.resolve_neg()
            w2_t = w2_t.resolve_neg()
            if fused_forward:
                q1 = nvfp4_weight_2d_quantize_forward(
                    w1_t, enc1, return_transpose=True, swizzle_scales=True, swizzle_transpose_scales=swz_t, gate_up_interleave=True
                )
                q2 = nvfp4_weight_2d_quantize_forward(
                    w2_t, enc2, return_transpose=True, swizzle_scales=True, swizzle_transpose_scales=swz_t, gate_up_interleave=False
                )
            else:
                q1 = nvfp4_weight_2d_quantize_forward(w1_t, enc1, return_transpose=True, swizzle_scales=False)
                q2 = nvfp4_weight_2d_quantize_forward(w2_t, enc2, return_transpose=True, swizzle_scales=False)
            w1_n = w1_n_arg if w1_n_arg is not None else q1["encode_scale"]
            w2_n = w2_n_arg if w2_n_arg is not None else q2["encode_scale"]
            fc31_alpha = (q1["decode_scale"] / in_norm).expand(e).contiguous().to(torch.float32)
            fc2_alpha = (q2["decode_scale"] / a1_norm).to(torch.float32)
            out_fw, out_bw = out
            combined = torch.cat((in_norm.reshape(1), a1_norm, fc31_alpha, fc2_alpha))
            torch._assert_async((torch.isfinite(combined) & (combined > 0)).all(), "NVFP4 checkpoint scales must contain finite positive values")
            if isinstance(w1_n, torch.Tensor):
                torch._assert_async((torch.isfinite(w1_n) & (w1_n > 0)).all(), "w1_norm must contain a finite positive FP32 scale")
            if isinstance(w2_n, torch.Tensor):
                torch._assert_async((torch.isfinite(w2_n) & (w2_n > 0)).all(), "w2_norm must contain a finite positive FP32 scale")
            if fused_forward:
                out_fw.fc1_weight.view(torch.uint8).copy_(q1["packed_tensor"].view(torch.uint8))
                out_fw.fc1_weight_sf.view(torch.uint8).copy_(q1["scale_tensor"].view(torch.uint8).reshape(out_fw.fc1_weight_sf.shape))
                out_fw.fc2_weight.view(torch.uint8).copy_(q2["packed_tensor"].view(torch.uint8))
                out_fw.fc2_weight_sf.view(torch.uint8).copy_(q2["scale_tensor"].view(torch.uint8).reshape(out_fw.fc2_weight_sf.shape))
            else:
                out_fw.fc1.data.view(torch.uint8).copy_(q1["packed_tensor"].view(torch.uint8))
                out_fw.fc1.scale.view(torch.uint8).copy_(q1["scale_tensor"].view(torch.uint8))
                out_fw.fc2.data.view(torch.uint8).copy_(q2["packed_tensor"].view(torch.uint8))
                out_fw.fc2.scale.view(torch.uint8).copy_(q2["scale_tensor"].view(torch.uint8))
            if not (out_fw.input_norm.data_ptr() == in_norm.data_ptr() and in_norm.is_contiguous()):
                out_fw.input_norm.reshape(1).copy_(in_norm)
            if not (out_fw.fc1_norm_const.data_ptr() == a1_norm.data_ptr() and a1_norm.is_contiguous()):
                out_fw.fc1_norm_const.copy_(a1_norm)
            out_fw.fc31_alpha.copy_(fc31_alpha)
            out_fw.fc2_alpha.copy_(fc2_alpha)
            out_bw.w1_transpose.data.view(torch.uint8).copy_(q1["transposed_packed_tensor"].view(torch.uint8))
            out_bw.w1_transpose.scale.view(torch.uint8).copy_(q1["transposed_scale_tensor"].view(torch.uint8))
            out_bw.w2_transpose.data.view(torch.uint8).copy_(q2["transposed_packed_tensor"].view(torch.uint8))
            out_bw.w2_transpose.scale.view(torch.uint8).copy_(q2["transposed_scale_tensor"].view(torch.uint8))
            if isinstance(out_bw.w1_norm, torch.Tensor):
                if isinstance(w1_n, torch.Tensor):
                    out_bw.w1_norm.reshape(1).copy_(w1_n.reshape(1))
                else:
                    out_bw.w1_norm.fill_(w1_n)
            if isinstance(out_bw.w2_norm, torch.Tensor):
                if isinstance(w2_n, torch.Tensor):
                    out_bw.w2_norm.reshape(1).copy_(w2_n.reshape(1))
                else:
                    out_bw.w2_norm.fill_(w2_n)
            return out_fw, out_bw

        (e, h, i), q1, q2, scales, bw = _quantize_master_pair(
            w1, w2, input_norm, fc1_norm_const, w1_norm, w2_norm, fused_forward=fused_forward, return_transpose=True
        )
        if fused_forward:
            return _fused_master_pack(MoeEpNvfp4FusedForwardWeights, e, q1, q2, scales), bw

        fc1_t = BlockScaledTensor(q1["packed_tensor"].view(torch.uint8), q1["scale_tensor"], MoeFormat.NVFP4, (e, 2 * i, h))
        fc2_t = BlockScaledTensor(q2["packed_tensor"].view(torch.uint8), q2["scale_tensor"], MoeFormat.NVFP4, (e, h, i))
        return cls(fc1_t, fc2_t, *scales), bw


@dataclass(frozen=True)
class MoeEpNvfp4FusedForwardWeights:
    """Experimental TRT-native 16-row interleaved gate/up and SM100 F8_128x4 scale atoms, ready for TMA."""

    fc1_weight: torch.Tensor
    fc1_weight_sf: torch.Tensor
    fc2_weight: torch.Tensor
    fc2_weight_sf: torch.Tensor
    input_norm: torch.Tensor
    fc1_norm_const: torch.Tensor
    fc31_alpha: torch.Tensor
    fc2_alpha: torch.Tensor

    def __post_init__(self):
        e, n, b = self.fc1_weight.shape
        h, i = 2 * b, n // 2
        if min(e, h, i) < 1 or n != 2 * i:
            raise ValueError("expected nonempty native FC1 weights with 2I rows")
        fp4_dtype = getattr(torch, "float4_e2m1fn_x2", None)
        valid_payload = (torch.uint8, fp4_dtype) if fp4_dtype is not None else (torch.uint8,)
        for payload, sf, rows, width in ((self.fc1_weight, self.fc1_weight_sf, 2 * i, h), (self.fc2_weight, self.fc2_weight_sf, h, i)):
            if (
                h % 128
                or i % 128
                or payload.shape != (e, rows, width // 2)
                or sf.shape != (e, rows * width // 16)
                or payload.dtype not in valid_payload
                or sf.dtype not in (torch.uint8, torch.float8_e4m3fn)
            ):
                raise ValueError("invalid TRT-native NVFP4 matrix or scale geometry")
            for t in (payload, sf):
                if t.is_neg():
                    raise ValueError("TRT-native weight and scale banks must not be lazy-negative views")
                if not t.is_contiguous() or t.device != self.fc1_weight.device or t.data_ptr() % 16:
                    raise ValueError("TRT-native weight and scale banks must be contiguous, colocated and 16-byte aligned")
        for name in ("input_norm", "fc1_norm_const", "fc31_alpha", "fc2_alpha"):
            v = getattr(self, name)
            if v.device != self.fc1_weight.device or v.dtype != torch.float32 or (v.numel() != 1 if name == "input_norm" else v.shape != (e,)):
                raise ValueError(f"invalid checkpoint scale {name}")
            if self.fc1_weight.device.type != "cuda" and not bool((torch.isfinite(v) & (v > 0)).all()):
                raise ValueError(f"{name} must contain finite positive checkpoint scales")
        if self.fc1_weight.device.type == "cuda":
            combined = torch.cat((self.input_norm.reshape(1), self.fc1_norm_const, self.fc31_alpha, self.fc2_alpha))
            torch._assert_async((torch.isfinite(combined) & (combined > 0)).all(), "NVFP4 checkpoint scales must contain finite positive values")
        warn_experimental_api_once(_logger, "MoeEpNvfp4FusedForwardWeights")

    @classmethod
    @cudnn_api(stability="experimental", name="cudnn.moe_ep.MoeEpNvfp4FusedForwardWeights.from_trtllm")
    def from_trtllm(cls, view, input_norm, *, input_channel_scale):
        """Wrap an existing TRT-LLM Blackwell MoE weight view with an input global scale.

        Rejects ``input_channel_scale`` / ``view.fc31_act_scale`` because NVFP4 training
        does not implement an input-channel scale gradient.
        """
        if input_channel_scale is not None or getattr(view, "fc31_act_scale", None) is not None:
            raise ValueError("NVFP4 training does not implement the input channel scale gradient")
        return cls(view.fc1_weight, view.fc1_weight_sf, view.fc2_weight, view.fc2_weight_sf, input_norm, view.fc1_norm_const, view.fc31_alpha, view.fc2_alpha)

    @classmethod
    @cudnn_api(stability="experimental", name="cudnn.moe_ep.MoeEpNvfp4FusedForwardWeights.from_logical")
    def from_logical(cls, weights: MoeEpNvfp4ForwardWeights):
        """Pack logical K-axis ``MoeEpNvfp4ForwardWeights`` into TRT-native fused layout.

        Requires ``H`` and ``I`` divisible by 128 on an SM100-family GPU with CuTeDSL
        support. The fused pack owns its norm and alpha buffers so either pack can
        be refreshed independently. Materialize once per weight version before CUDA Graph capture.
        """
        if not isinstance(weights, MoeEpNvfp4ForwardWeights):
            raise TypeError(f"expected MoeEpNvfp4ForwardWeights, got {type(weights).__name__}")
        from ._nvfp4_compat import require_nvfp4_cutedsl

        require_nvfp4_cutedsl("NVFP4 MegaMoE weight packing", weights.fc1.device if weights.fc1.device.type == "cuda" else None)
        from ._nvfp4_fused import make_native_banks, pack_weights

        e, n, b = weights.fc1.data.shape
        banks = make_native_banks(e, 2 * b, n // 2, weights.fc1.device)
        pack_weights(weights, banks)
        (w1, s1), (w2, s2) = banks
        return cls(
            w1,
            s1.view(e, -1),
            w2,
            s2.view(e, -1),
            weights.input_norm.clone(),
            weights.fc1_norm_const.clone(memory_format=torch.contiguous_format),
            weights.fc31_alpha.clone(memory_format=torch.contiguous_format),
            weights.fc2_alpha.clone(memory_format=torch.contiguous_format),
        )

    @classmethod
    @cudnn_api(stability="experimental", name="cudnn.moe_ep.MoeEpNvfp4FusedForwardWeights.from_master_2d")
    @torch.no_grad()
    def from_master_2d(
        cls,
        w1: torch.Tensor | Sequence[torch.Tensor] | torch.nn.ParameterList,
        w2: torch.Tensor | Sequence[torch.Tensor] | torch.nn.ParameterList,
        *,
        input_norm: torch.Tensor | None = None,
        fc1_norm_const: torch.Tensor | None = None,
        w1_norm: float | None = None,
        w2_norm: float | None = None,
        out: "MoeEpNvfp4FusedForwardWeights | None" = None,
    ):
        """Quantize BF16/FP16/FP32 CUDA master weights ``[E, 2I, H]`` and ``[E, H, I]`` into native fused layout.

        Each of ``w1`` and ``w2`` may be either a C-contiguous, 16-byte-aligned 3D CUDA
        tensor or a non-empty sequence (including ``torch.nn.ParameterList``) of ``E`` 2D
        CUDA expert tensors ``(2I, H)`` / ``(H, I)`` of the same dtype within each sequence.
        Adjacent contiguous slices in expert order with a 16-byte-aligned base share
        storage unless a slice is lazy-negative. Other sequences are stacked into a
        contiguous 3D tensor one projection at a time. Requires one SM100-family GPU with
        ``E > 0`` and ``H, I > 0`` divisible by 128. Optional ``input_norm`` (1-element) and
        ``fc1_norm_const`` (``E``-element) tensors are converted to ``float32`` on ``w1``'s device
        and must contain finite positive values (validated asynchronously on CUDA). Optional
        ``w1_norm`` / ``w2_norm`` supply explicit positive FP32 global scales; when omitted,
        auto-amax 2D block scaling is computed on device. When ``out`` is supplied, validates
        its geometry, device, contiguity, alignment, and non-aliasing contracts, updates its
        tensors in place while preserving device addresses, and returns ``out``.
        """
        if out is not None:
            w1_shape, w1_dev, w1_spec = _inspect_master_weights(w1)
            w2_shape, w2_dev, w2_spec = _inspect_master_weights(w2)
            if (
                len(w1_shape) != 3
                or len(w2_shape) != 3
                or w1_dev.type != "cuda"
                or w2_dev != w1_dev
                or w1_shape[1] % 2 != 0
                or w2_shape != (w1_shape[0], w1_shape[2], w1_shape[1] // 2)
            ):
                raise ValueError("expected master weights [E,2I,H] and [E,H,I] on one CUDA device")
            e, two_i, h = w1_shape
            i = two_i // 2
            if min(e, i, h) < 1 or h % 128 or i % 128:
                raise ValueError("invalid TRT-native NVFP4 matrix or scale geometry")
            if input_norm is not None:
                if not isinstance(input_norm, torch.Tensor) or input_norm.numel() != 1:
                    raise ValueError("input_norm must be a 1-element torch.Tensor")
                if input_norm.is_neg():
                    raise ValueError("input_norm must not be a lazy-negative view")
            if fc1_norm_const is not None:
                if not isinstance(fc1_norm_const, torch.Tensor) or fc1_norm_const.numel() != e:
                    raise ValueError(f"fc1_norm_const must be a torch.Tensor with {e} elements")
                if fc1_norm_const.is_neg():
                    raise ValueError("fc1_norm_const must not be a lazy-negative view")
            w1_norm_f = None if w1_norm is None else positive_fp32(w1_norm, "w1_norm")
            w2_norm_f = None if w2_norm is None else positive_fp32(w2_norm, "w2_norm")
            dev = w1_dev
            w1_t = _materialize_master_weights(w1_spec)
            w2_t = _materialize_master_weights(w2_spec)
            _validate_fused_forward_out(
                out,
                e=e,
                h=h,
                i=i,
                device=dev,
                w1=w1_t,
                w2=w2_t,
                input_norm=input_norm,
                fc1_norm_const=fc1_norm_const,
            )
            from ._nvfp4_compat import require_nvfp4_cutedsl

            require_nvfp4_cutedsl("NVFP4 master weight quantization", dev)
            from cudnn.ops import nvfp4_weight_2d_quantize_forward

            in_norm = _master_norm(input_norm, 1, dev, fresh=False)
            a1_norm = _master_norm(fc1_norm_const, e, dev, fresh=False)
            enc1 = None if w1_norm_f is None else torch.tensor([w1_norm_f], dtype=torch.float32, device=dev)
            enc2 = None if w2_norm_f is None else torch.tensor([w2_norm_f], dtype=torch.float32, device=dev)
            q1 = nvfp4_weight_2d_quantize_forward(w1_t.resolve_neg(), enc1, return_transpose=False, swizzle_scales=True, gate_up_interleave=True)
            q2 = nvfp4_weight_2d_quantize_forward(w2_t.resolve_neg(), enc2, return_transpose=False, swizzle_scales=True, gate_up_interleave=False)
            fc31_alpha = (q1["decode_scale"] / in_norm).expand(e).contiguous().to(torch.float32)
            fc2_alpha = (q2["decode_scale"] / a1_norm).to(torch.float32)
            combined = torch.cat((in_norm.reshape(1), a1_norm, fc31_alpha, fc2_alpha))
            torch._assert_async((torch.isfinite(combined) & (combined > 0)).all(), "NVFP4 checkpoint scales must contain finite positive values")
            out.fc1_weight.view(torch.uint8).copy_(q1["packed_tensor"].view(torch.uint8))
            out.fc1_weight_sf.view(torch.uint8).copy_(q1["scale_tensor"].view(torch.uint8).reshape(out.fc1_weight_sf.shape))
            out.fc2_weight.view(torch.uint8).copy_(q2["packed_tensor"].view(torch.uint8))
            out.fc2_weight_sf.view(torch.uint8).copy_(q2["scale_tensor"].view(torch.uint8).reshape(out.fc2_weight_sf.shape))
            if not (out.input_norm.data_ptr() == in_norm.data_ptr() and in_norm.is_contiguous()):
                out.input_norm.reshape(1).copy_(in_norm)
            if not (out.fc1_norm_const.data_ptr() == a1_norm.data_ptr() and a1_norm.is_contiguous()):
                out.fc1_norm_const.copy_(a1_norm)
            out.fc31_alpha.copy_(fc31_alpha)
            out.fc2_alpha.copy_(fc2_alpha)
            return out
        (e, _, _), q1, q2, scales, _ = _quantize_master_pair(w1, w2, input_norm, fc1_norm_const, w1_norm, w2_norm, fused_forward=True, return_transpose=False)
        return _fused_master_pack(cls, e, q1, q2, scales)


@dataclass(frozen=True)
class MoeEpNvfp4BackwardWeights:
    """Independent reduction-axis packs made from one version of the logical master weights.

    When ``scales_swizzled=True`` (produced by ``from_master_2d(..., fused_forward=True)``
    for 128-aligned ``H`` and ``I``), ``w1_transpose.scale`` and ``w2_transpose.scale``
    hold Blackwell F8_128x4 bytes for zero-copy dgrad binding. The layout travels
    with each transpose, including through autograd and standalone dequantization.
    """

    w1_transpose: BlockScaledTensor
    w2_transpose: BlockScaledTensor
    w1_norm: float | torch.Tensor
    w2_norm: float | torch.Tensor
    scales_swizzled: bool = False

    def __post_init__(self):
        if not isinstance(self.scales_swizzled, bool):
            raise TypeError("scales_swizzled must be a bool")
        if not isinstance(self.w1_transpose, BlockScaledTensor) or not isinstance(self.w2_transpose, BlockScaledTensor):
            raise TypeError("w1_transpose and w2_transpose must be BlockScaledTensor instances")
        if (
            self.w1_transpose.format is not MoeFormat.NVFP4
            or self.w2_transpose.format is not MoeFormat.NVFP4
            or self.w1_transpose.axis != 2
            or self.w2_transpose.axis != 2
        ):
            raise ValueError("NVFP4 backward weights must use MoeFormat.NVFP4 with K-axis (axis=2) packing")
        dev = self.w1_transpose.device
        if self.w2_transpose.device != dev:
            raise ValueError("w1_transpose and w2_transpose must reside on the same device")
        s1, s2 = self.w1_transpose.logical_shape, self.w2_transpose.logical_shape
        if len(s1) != 3 or len(s2) != 3 or s1[2] % 2 != 0 or s2 != (s1[0], s1[2] // 2, s1[1]):
            raise ValueError(f"expected transposed backward shapes [E,H,2I] and [E,I,H], got {s1} and {s2}")
        if self.w1_transpose.scales_swizzled != self.w2_transpose.scales_swizzled or (self.w1_transpose.scales_swizzled and not self.scales_swizzled):
            raise ValueError("scales_swizzled must agree across the backward weight pack")
        if self.scales_swizzled and not self.w1_transpose.scales_swizzled:
            # Existing callers specify layout on the pack. Tag both leaves without mutating the caller's objects.
            object.__setattr__(self, "w1_transpose", replace(self.w1_transpose, scales_swizzled=True))
            object.__setattr__(self, "w2_transpose", replace(self.w2_transpose, scales_swizzled=True))
        if self.w1_transpose.scale.is_neg() or self.w2_transpose.scale.is_neg():
            raise ValueError("NVFP4 backward weight scale tensors must not be lazy-negative views")
        for name in ("w1_norm", "w2_norm"):
            val = getattr(self, name)
            if isinstance(val, torch.Tensor):
                if val.dtype != torch.float32 or val.device != dev or val.numel() != 1:
                    raise ValueError(f"{name} tensor must be a 1-element float32 tensor on {dev}")
                if dev.type == "cuda":
                    torch._assert_async((torch.isfinite(val) & (val > 0)).all(), f"{name} must contain a finite positive FP32 scale")
                elif not bool((torch.isfinite(val) & (val > 0)).all()):
                    raise ValueError(f"{name} must contain a finite positive FP32 scale")
            else:
                object.__setattr__(self, name, positive_fp32(val, name))

    @classmethod
    @torch.no_grad()
    def from_master(cls, w1, w2, *, w1_norm=1.0, w2_norm=1.0):
        """Pack floating CUDA master weights ``[E, 2I, H]`` and ``[E, H, I]`` into transposed NVFP4 backward weights.

        Requires ``E > 0`` and ``H, I > 0`` divisible by 16 on one CUDA device, plus finite
        positive FP32 ``w1_norm`` and ``w2_norm``.
        """
        from ._nvfp4 import MasterWeightPacker

        if (
            not isinstance(w1, torch.Tensor)
            or not isinstance(w2, torch.Tensor)
            or w1.ndim != 3
            or w2.ndim != 3
            or w1.device.type != "cuda"
            or w2.device != w1.device
            or w1.shape[1] % 2 != 0
            or w2.shape != (w1.shape[0], w1.shape[2], w1.shape[1] // 2)
        ):
            raise ValueError("expected master weights [E,2I,H] and [E,H,I] on one CUDA device")
        e, two_i, h = w1.shape
        i = two_i // 2
        if min(e, i, h) < 1 or not w1.is_floating_point() or not w2.is_floating_point() or two_i % 16 or h % 16:
            raise ValueError("expected floating master weights with positive dimensions and reduction dims divisible by 16")

        w1_norm, w2_norm = positive_fp32(w1_norm, "w1_norm"), positive_fp32(w2_norm, "w2_norm")

        def transpose(weight, norm):
            pack_tile = MasterWeightPacker(norm, weight.device)
            values = weight.transpose(-1, -2)
            experts, rows, k = values.shape
            data = torch.empty((experts, rows, k // 2), dtype=torch.uint8, device=weight.device)
            sf = torch.empty((experts, rows, k // 16), dtype=torch.float8_e4m3fn, device=weight.device)
            for e_idx in range(experts):
                for start in range(0, rows, 256):
                    tile = slice(start, start + 256)
                    payload, scale = pack_tile(values[e_idx, tile])
                    data[e_idx, tile].copy_(payload)
                    sf[e_idx, tile].copy_(scale)
            return BlockScaledTensor(data, sf, MoeFormat.NVFP4, tuple(values.shape))

        return cls(transpose(w1, w1_norm), transpose(w2, w2_norm), w1_norm, w2_norm)


def _alloc_training_tensor(
    name: str,
    spec: tuple[tuple[int, ...], tuple[int, ...], torch.dtype, int],
    device: torch.device,
) -> torch.Tensor:
    shape, stride, dtype, alignment = spec
    tensor = torch.empty_strided(shape, stride, dtype=dtype, device=device)
    if alignment > 1 and tensor.data_ptr() % alignment:
        raise RuntimeError(f"training output {name} is not {alignment}-byte aligned")
    return tensor


def _alloc_training_bundle(cls, requirements, device, *, symmetric=None):
    """Allocate only the requested fields, preserving required symmetric bindings."""
    tensors = {}
    for field in fields(cls):
        name = field.name
        if name not in requirements:
            continue
        if symmetric is not None and name in ("output", "grad_activation", "dprob"):
            tensors[name] = symmetric[name]
        else:
            tensors[name] = _alloc_training_tensor(name, requirements[name], device)
    return cls(**tensors)


@dataclass(frozen=True)
class MoeEpTrainingForwardOutputs:
    """Forward destinations returned by ``MoeEp.alloc_training_forward_outputs()``.

    BF16 and MXFP8 reuse the instance's symmetric output. NVFP4 allocates
    caller-owned storage for every field in the prepared forward contract.

    MXFP8 training populates ``fc1_preact``, ``output``, ``fc1_a``, ``fc1_sfa``,
    ``valid_route_counts``, and ``expert_offsets``. NVFP4 MegaMoE training also populates
    ``saved_a``, ``saved_sfa``, ``route_slots``, and ``activation_norms`` (and omits
    ``fc1_preact``, ``saved_a``, and ``saved_sfa`` when ``recompute_fc1=True``).
    """

    fc1_preact: torch.Tensor | None = None
    output: torch.Tensor | None = None
    fc1_a: torch.Tensor | None = None
    fc1_sfa: torch.Tensor | None = None
    valid_route_counts: torch.Tensor | None = None
    expert_offsets: torch.Tensor | None = None
    saved_a: torch.Tensor | None = None
    saved_sfa: torch.Tensor | None = None
    route_slots: torch.Tensor | None = None
    activation_norms: torch.Tensor | None = None


@dataclass(frozen=True)
class MoeEpTrainingBackwardOutputs:
    """Backward destinations returned by ``MoeEp.alloc_training_backward_outputs()``.

    MXFP8 reuses the instance's symmetric input and routing gradients.
    NVFP4 allocates fresh destinations, including when ``out=None``.

    For ``MoeFormat.NVFP4``, full deferred-WGrad execution supplies all fields (including
    ``fc1_wgrad_a``, ``fc1_wgrad_sfa``, and optional ``wgrad_expert_offsets`` /
    ``wgrad_valid_route_counts``). For inline WGrad (``training_backward(..., dw1=..., dw2=...)``),
    callers may pass a minimal bundle supplying only ``grad_activation`` and ``dprob``
    (leaving all WGrad operand fields ``None``) so inline WGrad writes directly into internal
    grouped operands without allocating duplicate public WGrad buffers.
    """

    grad_activation: torch.Tensor | None = None
    dprob: torch.Tensor | None = None
    fc1_b: torch.Tensor | None = None
    fc1_sfb: torch.Tensor | None = None
    fc2_a: torch.Tensor | None = None
    fc2_sfa: torch.Tensor | None = None
    fc2_b: torch.Tensor | None = None
    fc2_sfb: torch.Tensor | None = None
    fc1_wgrad_a: torch.Tensor | None = None
    fc1_wgrad_sfa: torch.Tensor | None = None
    wgrad_expert_offsets: torch.Tensor | None = None
    wgrad_valid_route_counts: torch.Tensor | None = None


@dataclass(frozen=True)
class MoeEpTrainingWgradOperands:
    """Non-owning views over caller-owned fixed-capacity WGrad operands.

    For MXFP8 training, ``fc1_a`` and ``fc2_a`` are contiguous token-major
    activations with shapes ``(T, H)`` and ``(T, I)``, and ``fc1_b=(T, 2I)``
    and ``fc2_b=(T, H)`` are the matching token-major gradients.

    For NVFP4 training, each operand is stored as 256-route token-axis packed
    tiles: ``fc1_a`` ``(tiles, H, 128)`` / ``fc1_sfa`` ``(tiles, H, 16)``,
    ``fc1_b`` ``(tiles, 2I, 128)`` / ``fc1_sfb`` ``(tiles, 2I, 16)``,
    ``fc2_a`` ``(tiles, I, 128)`` / ``fc2_sfa`` ``(tiles, I, 16)``, and
    ``fc2_b`` ``(tiles, H, 128)`` / ``fc2_sfb`` ``(tiles, H, 16)``, together
    with ``encoding_norms`` in the order ``(x_wgrad_norm, dgu_norm, a_wgrad_norm,
    dy_norm)``. Fixed scales are floats. Automatic scales are 1-element FP32
    CUDA tensors saved by backward. Keep them unchanged with the packed
    operands until deferred WGrad completes.

    For expert ``e``, the physical segment starts at zero or
    ``expert_offsets[e - 1]`` and ends at ``expert_offsets[e]``.  The first
    ``valid_route_counts[e]`` rows carry routed data.  The remaining padding
    rows of the segment are zero-contribution rows: zero payload with finite
    scales, so a consumer may reduce over the whole padded segment.  The
    capacity tail after ``expert_offsets[-1]`` is unspecified.
    """

    fc1_a: torch.Tensor
    fc1_sfa: torch.Tensor
    fc1_b: torch.Tensor
    fc1_sfb: torch.Tensor
    fc2_a: torch.Tensor
    fc2_sfa: torch.Tensor
    fc2_b: torch.Tensor
    fc2_sfb: torch.Tensor
    expert_offsets: torch.Tensor
    valid_route_counts: torch.Tensor
    encoding_norms: tuple[float | torch.Tensor, float | torch.Tensor, float | torch.Tensor, float | torch.Tensor] | None = None


class MoeEpWgradLayout(str, Enum):
    """Storage order of one expert's weight gradient.

    ``GEMM_ROW_MAJOR`` stores dW1 as ``(H, 2I)`` and dW2 as ``(I, H)``, last
    dimension contiguous. ``WEIGHT_ROW_MAJOR`` stores the transposes, dW1 as
    ``(2I, H)`` and dW2 as ``(H, I)``: the orientation of the source weights.
    """

    GEMM_ROW_MAJOR = "gemm_row_major"
    WEIGHT_ROW_MAJOR = "weight_row_major"


@dataclass(frozen=True)
class MoeEpTrainingWgradOutputs:
    """Contiguous-expert weight-gradient destinations in GEMM orientation.

    ``fc1`` has logical shape ``(E_local, H, 2I)`` and ``fc2`` has
    ``(E_local, I, H)``. Each is either row-major in that shape
    (``MoeEpWgradLayout.GEMM_ROW_MAJOR``) or the transpose of a contiguous
    weight-oriented buffer, e.g. ``grad_w1.transpose(1, 2)`` for a contiguous
    ``(E_local, 2I, H)`` gradient (``WEIGHT_ROW_MAJOR``). For MXFP8, the dW1
    columns follow ``fc1_b`` with gate and up interleaved in 32-column strips;
    for NVFP4, dW1 uses contiguous gate-then-up order (``[gate, up]`` along ``2I``).
    """

    fc1: torch.Tensor
    fc2: torch.Tensor


@dataclass(frozen=True)
class MoeEpTrainingDiscreteWgradOutputs:
    """Per-expert weight-gradient destinations addressed through pointer tables.

    ``fc1_ptrs`` and ``fc2_ptrs`` are CUDA ``int64[E_local]`` tables. Each
    entry addresses one expert's dense dW1 or dW2 buffer of ``dtype`` stored
    in ``layout``. MoeEp owns neither the tables nor the buffers.
    """

    fc1_ptrs: torch.Tensor
    fc2_ptrs: torch.Tensor
    dtype: torch.dtype
    layout: Union[MoeEpWgradLayout, str] = MoeEpWgradLayout.WEIGHT_ROW_MAJOR

    def __post_init__(self) -> None:
        try:
            layout = MoeEpWgradLayout(self.layout)
        except (TypeError, ValueError) as exc:
            choices = ", ".join(value.value for value in MoeEpWgradLayout)
            raise ValueError(f"unsupported WGrad layout {self.layout!r}; expected one of: {choices}") from exc
        object.__setattr__(self, "layout", layout)


@dataclass(frozen=True)
class MoeEpNvfp4ScaleState:
    """Experimental per-layer GPU-resident delayed-scaling state for fused NVFP4 auto scaling.

    Tracks per-expert delayed amax history for experimental fused forward FC1
    activations (``nvfp4_fused_forward=True, fc1_norm=None``) and optional
    layer-wide delayed amax history for backward SwiGLU gradients (``dgu_norm=None``).
    Each history stores the last ``history_len`` positive finite observations,
    oldest first. Zero or invalid observations preserve that column and norm.
    The cursors count calls to each update, including skipped observations.
    Unfused NVFP4 training (``nvfp4_fused_forward=False``) uses stateless exact
    current scaling and does not accept ``scale_state``. Multiple transformer layers
    may share one :class:`MoeEp` instance; pass one ``MoeEpNvfp4ScaleState`` per
    layer to :meth:`MoeEp.training_forward`, :meth:`MoeEp.training_backward`, or
    :func:`nvfp4_moe_ep_apply`. All updates execute asynchronously on GPU at fixed
    buffer addresses with zero host synchronization and are safe for CUDA Graph
    capture and replay.
    """

    amax_history: torch.Tensor
    fc1_norm_const: torch.Tensor
    cursor: torch.Tensor
    headroom: float = 2.0
    dgu_amax_history: torch.Tensor | None = None
    dgu_norm_const: torch.Tensor | None = None
    dgu_cursor: torch.Tensor | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.amax_history, torch.Tensor) or self.amax_history.ndim != 2:
            raise ValueError("amax_history must be a 2D float32 CUDA tensor of shape (history_len, experts_per_rank)")
        if self.amax_history.dtype != torch.float32 or self.amax_history.device.type != "cuda" or not self.amax_history.is_contiguous():
            raise ValueError("amax_history must be a contiguous float32 CUDA tensor")
        if self.amax_history.is_neg() or self.amax_history.shape[0] < 1 or self.amax_history.shape[1] < 1:
            raise ValueError("amax_history must have positive (history_len, experts_per_rank) and must not be a negative view")
        dev = self.amax_history.device
        history_len, experts = self.amax_history.shape
        if (
            not isinstance(self.fc1_norm_const, torch.Tensor)
            or self.fc1_norm_const.shape != (experts,)
            or self.fc1_norm_const.dtype != torch.float32
            or self.fc1_norm_const.device != dev
            or not self.fc1_norm_const.is_contiguous()
            or self.fc1_norm_const.is_neg()
        ):
            raise ValueError(f"fc1_norm_const must be a contiguous float32 tensor of shape ({experts},) on {dev}")
        if (
            not isinstance(self.cursor, torch.Tensor)
            or self.cursor.numel() != 1
            or self.cursor.dtype != torch.int64
            or self.cursor.device != dev
            or not self.cursor.is_contiguous()
            or self.cursor.is_neg()
        ):
            raise ValueError(f"cursor must be a contiguous 1-element int64 tensor on {dev}")
        dgu_fields = (self.dgu_amax_history, self.dgu_norm_const, self.dgu_cursor)
        if any(v is not None for v in dgu_fields):
            if any(v is None for v in dgu_fields):
                raise ValueError("dgu_amax_history, dgu_norm_const, and dgu_cursor must all be supplied or all be None")
            if (
                not isinstance(self.dgu_amax_history, torch.Tensor)
                or self.dgu_amax_history.shape != (history_len,)
                or self.dgu_amax_history.dtype != torch.float32
                or self.dgu_amax_history.device != dev
                or not self.dgu_amax_history.is_contiguous()
                or self.dgu_amax_history.is_neg()
            ):
                raise ValueError(f"dgu_amax_history must be a contiguous float32 tensor of shape ({history_len},) on {dev}")
            if (
                not isinstance(self.dgu_norm_const, torch.Tensor)
                or self.dgu_norm_const.shape != (1,)
                or self.dgu_norm_const.dtype != torch.float32
                or self.dgu_norm_const.device != dev
                or not self.dgu_norm_const.is_contiguous()
                or self.dgu_norm_const.is_neg()
            ):
                raise ValueError(f"dgu_norm_const must be a contiguous float32 tensor of shape (1,) on {dev}")
            if (
                not isinstance(self.dgu_cursor, torch.Tensor)
                or self.dgu_cursor.numel() != 1
                or self.dgu_cursor.dtype != torch.int64
                or self.dgu_cursor.device != dev
                or not self.dgu_cursor.is_contiguous()
                or self.dgu_cursor.is_neg()
            ):
                raise ValueError(f"dgu_cursor must be a contiguous 1-element int64 tensor on {dev}")
        object.__setattr__(self, "headroom", positive_fp32(self.headroom, "headroom"))
        warn_experimental_api_once(_logger, "MoeEpNvfp4ScaleState")

    @property
    def history_len(self) -> int:
        return int(self.amax_history.shape[0])

    @property
    def experts_per_rank(self) -> int:
        return int(self.amax_history.shape[1])

    @property
    def device(self) -> torch.device:
        return self.amax_history.device

    @classmethod
    @cudnn_api(stability="experimental", name="cudnn.moe_ep.MoeEpNvfp4ScaleState.create")
    def create(
        cls,
        experts_per_rank: int,
        device: torch.device | str,
        *,
        history_len: int = 16,
        headroom: float = 2.0,
    ) -> MoeEpNvfp4ScaleState:
        """Allocate zero-initialized GPU state for one MoE layer."""
        if isinstance(experts_per_rank, bool) or not isinstance(experts_per_rank, int) or experts_per_rank < 1:
            raise ValueError(f"experts_per_rank must be a positive integer, got {experts_per_rank!r}")
        if isinstance(history_len, bool) or not isinstance(history_len, int) or history_len < 1:
            raise ValueError(f"history_len must be a positive integer, got {history_len!r}")
        dev = torch.device(device)
        if dev.type != "cuda":
            raise ValueError(f"MoeEpNvfp4ScaleState requires a CUDA device, got {dev}")
        return cls(
            amax_history=torch.zeros((history_len, experts_per_rank), dtype=torch.float32, device=dev),
            fc1_norm_const=torch.zeros((experts_per_rank,), dtype=torch.float32, device=dev),
            cursor=torch.zeros((1,), dtype=torch.int64, device=dev),
            headroom=headroom,
            dgu_amax_history=torch.zeros((history_len,), dtype=torch.float32, device=dev),
            dgu_norm_const=torch.zeros((1,), dtype=torch.float32, device=dev),
            dgu_cursor=torch.zeros((1,), dtype=torch.int64, device=dev),
        )

    def reset(self) -> None:
        """Clear history and norm state in place on device without reallocating."""
        self.amax_history.zero_()
        self.fc1_norm_const.zero_()
        self.cursor.zero_()
        if self.dgu_amax_history is not None:
            self.dgu_amax_history.zero_()
            self.dgu_norm_const.zero_()
            self.dgu_cursor.zero_()


MoeTensor = Union[torch.Tensor, BlockScaledTensor]


__all__ = [
    "BlockScaledTensor",
    "MoeEpBackwardWeightStaging",
    "MoeEpBackwardWeights",
    "MoeEpForwardWeightStaging",
    "MoeEpForwardWeights",
    "MoeEpNativeBackwardWeights",
    "MoeEpNativeDiscreteBackwardWeights",
    "MoeEpNativeDiscreteForwardWeights",
    "MoeEpNativeDiscreteWeight",
    "MoeEpNativeForwardWeights",
    "MoeEpNativeWeight",
    "MoeEpNativeWeightLayout",
    "MoeEpNativeWeightStorageMode",
    "MoeEpNvfp4BackwardWeights",
    "MoeEpNvfp4ForwardWeights",
    "MoeEpNvfp4FusedForwardWeights",
    "MoeEpNvfp4ScaleState",
    "MoeEpTrainingBackwardOutputs",
    "MoeEpTrainingDiscreteWgradOutputs",
    "MoeEpTrainingForwardOutputs",
    "MoeEpTrainingWgradOperands",
    "MoeEpTrainingWgradOutputs",
    "MoeEpWgradLayout",
    "MoeFormat",
    "MoeTensor",
    "parse_native_weight_storage_mode",
    "parse_format",
]
