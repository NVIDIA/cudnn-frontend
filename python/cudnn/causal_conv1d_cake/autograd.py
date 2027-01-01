# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Autograd boundary for the optional Cake causal-convolution backend."""

from collections import OrderedDict
import threading

import torch

from .api import CausalConv1dPlan

_PLAN_CACHE_CAPACITY = 128
_PLAN_CACHE: OrderedDict = OrderedDict()
_DENSE_CU_SEQLENS_CACHE_CAPACITY = 128
_DENSE_CU_SEQLENS_CACHE: OrderedDict = OrderedDict()
_CACHE_LOCK = threading.Lock()


def _device_key(device: torch.device) -> int:
    return device.index if device.index is not None else torch.cuda.current_device()


def _get_cached_plan(total_tokens: int, channels: int, sequences: int, device: torch.device, weight_dtype, bias_dtype) -> CausalConv1dPlan:
    key = (total_tokens, channels, sequences, _device_key(device), weight_dtype, bias_dtype)
    with _CACHE_LOCK:
        plan = _PLAN_CACHE.get(key)
        if plan is not None:
            _PLAN_CACHE.move_to_end(key)
            return plan
    plan = CausalConv1dPlan(
        total_tokens,
        channels,
        sequences,
        device=device,
        weight_dtype=weight_dtype,
        bias_dtype=bias_dtype,
    )
    with _CACHE_LOCK:
        cached = _PLAN_CACHE.get(key)
        if cached is not None:
            _PLAN_CACHE.move_to_end(key)
            return cached
        _PLAN_CACHE[key] = plan
        if len(_PLAN_CACHE) > _PLAN_CACHE_CAPACITY:
            _PLAN_CACHE.popitem(last=False)
        return plan


def _get_dense_cu_seqlens(batch: int, tokens: int, device: torch.device) -> torch.Tensor:
    device_idx = _device_key(device)
    with torch.cuda.device(device_idx):
        if torch.cuda.is_current_stream_capturing():
            return torch.arange(0, (batch + 1) * tokens, tokens, dtype=torch.int32, device=device)
        stream_ptr = torch.cuda.current_stream().cuda_stream
    key = (batch, tokens, device_idx, stream_ptr)
    with _CACHE_LOCK:
        cached = _DENSE_CU_SEQLENS_CACHE.get(key)
        if cached is not None:
            _DENSE_CU_SEQLENS_CACHE.move_to_end(key)
            return cached
    with torch.inference_mode(False):
        cu_seqlens = torch.arange(0, (batch + 1) * tokens, tokens, dtype=torch.int32, device=device)
    with _CACHE_LOCK:
        cached = _DENSE_CU_SEQLENS_CACHE.get(key)
        if cached is not None:
            _DENSE_CU_SEQLENS_CACHE.move_to_end(key)
            return cached
        _DENSE_CU_SEQLENS_CACHE[key] = cu_seqlens
        if len(_DENSE_CU_SEQLENS_CACHE) > _DENSE_CU_SEQLENS_CACHE_CAPACITY:
            _DENSE_CU_SEQLENS_CACHE.popitem(last=False)
        return cu_seqlens


class _CausalConv1d(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias, cu_seqlens):
        batch, tokens, channels = x.shape
        if cu_seqlens is None:
            cu_seqlens = _get_dense_cu_seqlens(batch, tokens, x.device)
        plan = _get_cached_plan(
            batch * tokens,
            channels,
            cu_seqlens.numel() - 1,
            x.device,
            weight.dtype,
            None if bias is None else bias.dtype,
        )
        out = torch.empty_like(x)
        scratch = torch.empty(plan.get_workspace_size(), dtype=torch.uint8, device=x.device)
        plan.forward(x.view(plan.shape), weight, cu_seqlens, out.view(plan.shape), scratch, bias=bias)
        ctx.plan, ctx.has_bias = plan, bias is not None
        ctx.save_for_backward(x, weight, cu_seqlens, *(() if bias is None else (bias,)))
        return out

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_out):
        x, weight, cu_seqlens, *saved_bias = ctx.saved_tensors
        if not grad_out.is_contiguous():
            raise ValueError("Cake causal_conv1d backward needs a native contiguous [B, T, D] gradient; no layout copy is performed")
        bias = saved_bias[0] if ctx.has_bias else None
        plan = ctx.plan
        grad_x, grad_weight = torch.empty_like(x), torch.empty_like(weight)
        grad_bias = None if bias is None else torch.empty_like(bias)
        scratch = torch.empty(plan.get_workspace_size(), dtype=torch.uint8, device=x.device)
        plan.backward(
            grad_out.view(plan.shape), x.view(plan.shape), weight, cu_seqlens, grad_x.view(plan.shape), grad_weight, scratch, bias=bias, grad_bias=grad_bias
        )
        return grad_x, grad_weight, grad_bias, None


def causal_conv1d(x, weight, bias=None, cu_seqlens=None):
    """Run native BTD storage through the existing BDT semantic API."""
    if x.ndim != 3 or x.dtype != torch.bfloat16 or x.device.type != "cuda":
        raise ValueError("Cake causal_conv1d needs BF16 CUDA x[B, D, T]")
    x_btd = x.transpose(1, 2)
    if not x_btd.is_contiguous():
        raise ValueError("Cake causal_conv1d needs channel-last physical storage; no layout copy is performed")
    if x_btd.shape[0] <= 0 or x_btd.shape[1] <= 0:
        raise ValueError("Cake causal_conv1d requires positive batch and token counts")
    return _CausalConv1d.apply(x_btd, weight, bias, cu_seqlens).transpose(1, 2)
