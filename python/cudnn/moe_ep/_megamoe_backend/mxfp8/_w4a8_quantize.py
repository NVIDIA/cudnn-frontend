# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Host binding for the paired master-to-native W4A8 conversion."""

from __future__ import annotations

import os
import threading

import torch

from ..._config import MoeEpFc1WeightLayout, ResolvedMoeEpConfig
from ..._types import (
    MoeEpNativeBackwardWeights,
    MoeEpNativeForwardWeights,
    MoeEpNativeWeight,
    MoeEpNativeWeightLayout,
    MoeEpW4A8Weights,
    MoeFormat,
)
from ..._validation import validate_native_backward_weights, validate_native_forward_weights, validate_training_non_aliasing
from ._arch import architecture_for
from ._cutedsl import require_megamoe_cutedsl

_KERNELS = {}
_LOCK = threading.Lock()


def _allocate(e, h, i, device):
    def matrix(n, k, layout):
        return MoeEpNativeWeight(
            torch.empty((e, n, k // 2), device=device, dtype=torch.uint8),
            torch.empty((e, n * k // 32), device=device, dtype=torch.float8_e8m0fnu),
            layout,
        )

    layout = MoeEpNativeWeightLayout
    return MoeEpW4A8Weights(
        MoeEpNativeForwardWeights(
            matrix(2 * i, h, layout.FORWARD_FC1_W4A8_GATE_UP_INTERLEAVED_32_V1),
            matrix(h, i, layout.FORWARD_FC2_W4A8_K_MAJOR_V1),
        ),
        MoeEpNativeBackwardWeights(
            matrix(i, h, layout.BACKWARD_W2_W4A8_DGRAD_NK_ROW_MAJOR_V1),
            matrix(h, 2 * i, layout.BACKWARD_W1_W4A8_DGRAD_GATE_UP_INTERLEAVED_32_NK_ROW_MAJOR_V1),
        ),
    )


def _bind(x, forward, backward, interleave):
    device = x.device
    dev_idx = torch.cuda.current_device() if device.index is None else int(device.index)
    key = dev_idx, x.dtype, interleave
    with _LOCK:
        kernel = _KERNELS.get(key)
        if kernel is None:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("warm up quantize_weights with the same dtype and layout before capture")
            require_megamoe_cutedsl()
            capability = torch.cuda.get_device_capability(device)
            architecture = architecture_for(capability)
            if not architecture.supports_w4a8:
                raise NotImplementedError(f"quantize_weights requires Blackwell SM100/SM103, got {architecture.name}")
            configured = os.environ.get("CUTE_DSL_ARCH")
            if configured is None:
                os.environ["CUTE_DSL_ARCH"] = architecture.cute_dsl_arch
            elif configured not in architecture.cute_dsl_arch_spellings:
                raise RuntimeError(f"CUTE_DSL_ARCH must target {architecture.cute_dsl_arch} for {architecture.name} W4A8 quantize, got {configured!r}")

        import cuda.bindings.driver as cuda
        import cutlass
        import cutlass.cute as cute
        from cutlass.cute.runtime import make_ptr

        from ...._cutlass_compat import AddressSpace

        def ptr(dtype, tensor):
            return make_ptr(dtype, tensor.data_ptr(), AddressSpace.gmem, assumed_align=16)

        args = (
            ptr(cutlass.BFloat16 if x.dtype == torch.bfloat16 else cutlass.Float32, x),
            ptr(cutlass.Uint32, forward.payload),
            ptr(cutlass.Uint32, forward.scale),
            ptr(cutlass.Uint32, backward.payload),
            ptr(cutlass.Uint32, backward.scale),
            *(cutlass.Int32(n) for n in x.shape),
            cuda.CUstream(torch.cuda.current_stream(device).cuda_stream),
        )
        if kernel is None:
            from ._w4a8_quantize_kernel import W4A8QuantizeKernel

            kernel = cute.compile(W4A8QuantizeKernel(interleave, is_bf16=(x.dtype == torch.bfloat16)), *args)
            _KERNELS[key] = kernel
    return kernel, args


def quantize_weights(
    config: ResolvedMoeEpConfig, fc1: torch.Tensor, fc2: torch.Tensor, *, fc1_layout: MoeEpFc1WeightLayout, out: MoeEpW4A8Weights | None
) -> MoeEpW4A8Weights:
    cfg = config.public_config
    if cfg.data_path.operand_format is not MoeFormat.MXFP4_MXFP8 or cfg.data_path.fc1_weight_layout is not MoeEpFc1WeightLayout.GATE_UP_INTERLEAVED_32:
        raise ValueError("quantize_weights requires MXFP4_MXFP8 and native GATE_UP_INTERLEAVED_32 training layout")
    if not isinstance(fc1_layout, MoeEpFc1WeightLayout):
        raise TypeError("fc1_layout must be a MoeEpFc1WeightLayout")
    e, h, i = config.topology.experts_per_rank, cfg.model.hidden_size, cfg.model.intermediate_size
    if h % 128 or i % 128 or e > 65535 or max(2 * i, h) // 32 > 65535:
        raise ValueError("W4A8 requires H and I divisible by 128 and expert and tile counts within CUDA grid limits")
    for name, x, shape in (("fc1", fc1, (e, 2 * i, h)), ("fc2", fc2, (e, h, i))):
        if not isinstance(x, torch.Tensor) or x.dtype not in (torch.bfloat16, torch.float32):
            raise TypeError(f"{name} must be BF16 or FP32")
        if x.shape != shape or not x.is_cuda or not x.is_contiguous() or x.is_neg() or x.data_ptr() % 16:
            raise ValueError(f"{name} must be a contiguous, non-negated, 16-byte aligned CUDA tensor with shape {shape}")
    if fc1.device != fc2.device or fc1.dtype != fc2.dtype:
        raise ValueError("fc1 and fc2 must have the same device and dtype")
    with torch.cuda.device(fc1.device):
        if out is None:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("quantize_weights requires preallocated out during capture")
            out = _allocate(e, h, i, fc1.device)
        if not isinstance(out, MoeEpW4A8Weights):
            raise TypeError("out must be a MoeEpW4A8Weights")
        fw, bw = out.forward, out.backward
        validate_native_forward_weights(config, fw, device=fc1.device)
        validate_native_backward_weights(config, bw, device=fc1.device)
        tensors = {"fc1": fc1, "fc2": fc2}
        for name, weight in (("w1", fw.fc1), ("w2", fw.fc2), ("w1t", bw.w1_transpose), ("w2t", bw.w2_transpose)):
            for field in ("payload", "scale"):
                value = getattr(weight, field)
                if value.is_neg() or value.device != fc1.device:
                    raise ValueError(f"invalid {name}.{field} destination")
                tensors[f"{name}.{field}"] = value
        validate_training_non_aliasing(tensors)
        # Finish validation and compilation for both before writing either.
        k1, a1 = _bind(fc1, fw.fc1, bw.w1_transpose, fc1_layout is MoeEpFc1WeightLayout.GATE_THEN_UP)
        k2, a2 = _bind(fc2, fw.fc2, bw.w2_transpose, False)
        k1(*a1)
        k2(*a2)
        return out
