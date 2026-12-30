# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pack logical MegaMoE weights, interleaving gate and up only for a gated FC1."""

from __future__ import annotations

import torch

from .._contracts import _ForwardCall
from .._types import BlockScaledTensor
from .mxfp8._adapter import _stack_blocked_scales, _tensor_fingerprint, _to_blocked_bytes


def _kernel_rows(tensor: torch.Tensor, interleave: bool) -> torch.Tensor:
    """Make contiguous [E, N, K] rows, applying the same FC1 permutation to payload and scales."""
    if interleave:
        experts, reduction, columns = tensor.shape
        # Split gate and up before grouping their output channels into pairs of 16.
        paired = tensor.unflatten(2, (2, -1, 16)).permute(0, 3, 2, 4, 1)
        rows = paired.contiguous().view(experts, columns, reduction)
    else:
        rows = tensor.transpose(1, 2).contiguous()
    # A contiguous slice can still violate the AOT operand alignment.
    return rows if rows.data_ptr() % 16 == 0 else rows.clone()


def _packed_scales(scale: torch.Tensor, interleave: bool) -> torch.Tensor:
    rows = _kernel_rows(scale.view(torch.uint8), interleave)
    experts, columns, _ = rows.shape
    # Each expert starts a new 128-row atom. Aligned experts can be swizzled in one pass.
    if columns % 128 == 0:
        return _to_blocked_bytes(rows.flatten(0, 1)).view(experts, -1)
    return _stack_blocked_scales(rows)


def _pack(kind: str, request: _ForwardCall, fc1_projections: int) -> dict[str, torch.Tensor]:
    result = {}
    for name, weight in (("fc1", request.fc1_weight), ("fc2", request.fc2_weight)):
        interleave = name == "fc1" and fc1_projections == 2
        if kind == "bf16":
            result[name + "_weight"] = _kernel_rows(weight.detach().resolve_neg(), interleave).transpose(1, 2)
            continue
        payload = _kernel_rows(weight.data.view(torch.uint8), interleave)
        scales = _packed_scales(weight.scale, interleave)
        # W4A16 consumes raw bytes for both tensors. The block-scaled MMA kernels
        # accept the same packed FP4 pairs with their native torch dtype.
        dtype = torch.float4_e2m1fn_x2 if kind in ("nvfp4", "mxfp4", "mxfp4_mxfp8") else weight.data.dtype
        result[name + "_weight"] = payload.view(dtype).transpose(1, 2)
        result[name + "_weight_sf"] = scales if kind == "bf16_nvfp4" else scales.view(weight.scale.dtype)

    if kind in ("nvfp4", "bf16_nvfp4"):
        # BlockScaledTensor stores the full dequantization scale for each block.
        unit = torch.ones(request.fc1_weight.shape[0], device=request.device, dtype=torch.float32)
        result.update(fc1_alpha=unit, fc2_alpha=unit)
        if kind == "nvfp4":
            result["fc1_norm_const"] = unit
    return result


class BiWeights:
    """Cache a single validated weight pair. The backend orders calls across streams."""

    def __init__(self, kind: str, *, fc1_projections: int = 2) -> None:
        self._kind = kind
        self._fc1_projections = fc1_projections
        self.clear()

    def clear(self) -> None:
        self._sources: tuple[torch.Tensor, ...] = ()
        self._key: tuple | None = None
        self._packed: dict[str, torch.Tensor] = {}

    def prepare(self, request: _ForwardCall) -> dict[str, torch.Tensor]:
        sources = tuple(
            tensor
            for weight in (request.fc1_weight, request.fc2_weight)
            for tensor in ((weight.data, weight.scale) if isinstance(weight, BlockScaledTensor) else (weight,))
        )
        fingerprints = tuple(_tensor_fingerprint(tensor) for tensor in sources)
        key = fingerprints, tuple(tensor.is_neg() for tensor in sources)
        stream = torch.cuda.current_stream(request.device) if request.device.type == "cuda" else None
        # Keep the source objects alive so reuse of an address or an object ID
        # cannot make a replacement tensor look like the previous cache entry.
        if key == self._key and all(old is new for old, new in zip(self._sources, sources)):
            if stream is not None:
                for tensor in self._packed.values():
                    tensor.record_stream(stream)
            return self._packed

        versioned = None not in fingerprints
        if stream is not None:
            if torch.cuda.is_current_stream_capturing():
                if not versioned:
                    raise NotImplementedError("CUDA graph capture does not support weights without version counters")
                raise RuntimeError("MoeEp weights must be warmed up before CUDA graph capture")
            for tensor in sources:
                tensor.record_stream(stream)

        self.clear()
        packed = _pack(self._kind, request, self._fc1_projections)
        if versioned:
            self._sources, self._key, self._packed = sources, key, packed
        return packed
