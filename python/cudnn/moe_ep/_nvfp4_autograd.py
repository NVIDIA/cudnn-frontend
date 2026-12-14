# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""PyTorch autograd.Function drop-in wrapper for Blackwell NVFP4 MoE-EP training."""

from __future__ import annotations

from dataclasses import fields
import torch

from ._types import (
    MoeEpNvfp4BackwardWeights,
    MoeEpNvfp4ForwardWeights,
    MoeEpNvfp4FusedForwardWeights,
    MoeEpTrainingBackwardOutputs,
    MoeEpTrainingForwardOutputs,
)


def _alloc_bundle(reqs, cls, device):
    return cls(**{f.name: torch.empty(reqs[f.name][0], dtype=reqs[f.name][2], device=device) for f in fields(cls) if f.name in reqs})


class MoeEpNvfp4Function(torch.autograd.Function):
    """Autograd bridge over a prepared ``MoeEp`` NVFP4 training instance.

    Supports both pre-quantized NVFP4 weight packs and master BF16/FP32 weights
    (auto-quantized via 2D 16x16 block scaling), optional in-place FP32
    ``main_grad`` accumulation, ``recompute_fc1``, ``stochastic_rounding``, and
    ``rht_wgrad``.
    """

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        w1_master: torch.Tensor,
        w2_master: torch.Tensor,
        topk_idx: torch.Tensor,
        op,
        forward_weights: MoeEpNvfp4ForwardWeights | MoeEpNvfp4FusedForwardWeights | None = None,
        backward_weights: MoeEpNvfp4BackwardWeights | None = None,
        forward_record: MoeEpTrainingForwardOutputs | None = None,
        backward_out: MoeEpTrainingBackwardOutputs | None = None,
        overlap: bool = True,
        accumulate_wgrad: bool = False,
        rng_seed: int = 0,
        rng_offset: int = 0,
        w1_main_grad: torch.Tensor | None = None,
        w2_main_grad: torch.Tensor | None = None,
    ):
        device = x.device
        reqs = op._training_requirements
        if reqs is None:
            raise RuntimeError("call op.prepare_training(device=...) before nvfp4_moe_ep_apply")

        if (w1_main_grad is None) != (w2_main_grad is None):
            raise ValueError("supply both w1_main_grad and w2_main_grad")
        if accumulate_wgrad and w1_main_grad is None:
            raise ValueError("accumulate_wgrad=True requires w1_main_grad and w2_main_grad")
        if forward_weights is None or backward_weights is None:
            fused = bool(op.config.data_path.nvfp4_fused_forward)
            forward_weights, backward_weights = MoeEpNvfp4ForwardWeights.from_master_2d(
                w1_master.detach(),
                w2_master.detach(),
                fused_forward=fused,
            )

        rec = _alloc_bundle(reqs, MoeEpTrainingForwardOutputs, device) if forward_record is None else forward_record
        y = op.training_forward(x.detach(), topk_idx, topk_weights.detach(), weights=forward_weights, out=rec)

        ctx.op = op
        ctx.forward_weights = forward_weights
        ctx.backward_weights = backward_weights
        ctx.rec = rec
        ctx.backward_out = backward_out
        ctx.reuse_backward_out = backward_out is not None
        ctx.overlap = overlap
        ctx.accumulate_wgrad = accumulate_wgrad
        ctx.rng_seed = rng_seed
        ctx.rng_offset = rng_offset
        ctx.w1_main_grad = w1_main_grad
        ctx.w2_main_grad = w2_main_grad
        ctx.x_dtype = x.dtype
        ctx.prob_dtype = topk_weights.dtype
        ctx.w1_dtype = w1_master.dtype
        ctx.w2_dtype = w2_master.dtype
        ctx.w1_shape = tuple(w1_master.shape)
        ctx.w2_shape = tuple(w2_master.shape)
        ctx.save_for_backward(topk_idx, topk_weights)
        return y.clone() if forward_record is not None else y

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        topk_idx, topk_weights = ctx.saved_tensors
        op = ctx.op
        device = grad_output.device
        reqs = op._training_requirements
        out = _alloc_bundle(reqs, MoeEpTrainingBackwardOutputs, device) if ctx.backward_out is None else ctx.backward_out

        dy = grad_output.to(dtype=torch.bfloat16).contiguous()
        use_main_grad = ctx.w1_main_grad is not None and ctx.w2_main_grad is not None
        if use_main_grad:
            dw1, dw2 = ctx.w1_main_grad, ctx.w2_main_grad
        else:
            dw1 = torch.empty(ctx.w1_shape, dtype=torch.float32, device=device)
            dw2 = torch.empty(ctx.w2_shape, dtype=torch.float32, device=device)

        dx, dp, _ = op.training_backward(
            dy,
            topk_idx,
            topk_weights.detach(),
            weights=ctx.backward_weights,
            forward_record=ctx.rec,
            out=out,
            overlap=ctx.overlap,
            dw1=dw1,
            dw2=dw2,
            accumulate_wgrad=ctx.accumulate_wgrad if use_main_grad else False,
            rng_seed=ctx.rng_seed,
            rng_offset=ctx.rng_offset,
            forward_weights=ctx.forward_weights if op.config.data_path.recompute_fc1 else None,
        )

        grad_w1 = None if use_main_grad else dw1.to(dtype=ctx.w1_dtype)
        grad_w2 = None if use_main_grad else dw2.to(dtype=ctx.w2_dtype)
        dx_ret = (dx.clone() if ctx.reuse_backward_out else dx).to(dtype=ctx.x_dtype)
        dp_ret = (dp.clone() if ctx.reuse_backward_out else dp).to(dtype=ctx.prob_dtype)
        ctx.rec = ctx.forward_weights = ctx.backward_weights = ctx.w1_main_grad = ctx.w2_main_grad = None
        return (
            dx_ret,
            dp_ret,
            grad_w1,
            grad_w2,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


def nvfp4_moe_ep_apply(
    x: torch.Tensor,
    topk_weights: torch.Tensor,
    w1_master: torch.Tensor,
    w2_master: torch.Tensor,
    topk_idx: torch.Tensor,
    op,
    *,
    forward_weights: MoeEpNvfp4ForwardWeights | MoeEpNvfp4FusedForwardWeights | None = None,
    backward_weights: MoeEpNvfp4BackwardWeights | None = None,
    forward_record: MoeEpTrainingForwardOutputs | None = None,
    backward_out: MoeEpTrainingBackwardOutputs | None = None,
    overlap: bool = True,
    accumulate_wgrad: bool = False,
    rng_seed: int = 0,
    rng_offset: int = 0,
    w1_main_grad: torch.Tensor | None = None,
    w2_main_grad: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply a prepared NVFP4 ``MoeEp`` layer with full PyTorch autograd support."""
    return MoeEpNvfp4Function.apply(
        x,
        topk_weights,
        w1_master,
        w2_master,
        topk_idx,
        op,
        forward_weights,
        backward_weights,
        forward_record,
        backward_out,
        overlap,
        accumulate_wgrad,
        rng_seed,
        rng_offset,
        w1_main_grad,
        w2_main_grad,
    )
