# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Explicit distributed PyTorch operations for packed Kimi Delta Attention."""

from cudnn._api import cudnn_api
from cudnn._torch_stream import device_context
from cudnn._tupledict import TupleDict

from . import kimi_cp
from .kimi_cp import prepare_kda_cp

__all__ = ["prepare_kda_cp", "kda_cp_forward", "kda_cp_backward"]


@cudnn_api(stability="experimental")
def kda_cp_forward(
    q, k, v, g, beta, *, plan, scale=None, checkpoint_every_n_tokens=None, safe_gate=True, gate_lower_bound=None, a_log=None, dt_bias=None, use_qk_l2norm=False
):
    """Return a TupleDict with output and saved, in that order.

    Each rank supplies local Q/K/V as [T, H, 128] in the same FP16 or BF16
    dtype. Hout is max(Hq, Hv), the smaller count must divide the larger and
    Hk must equal Hq or Hv. Hout must match across CP ranks.
    SM90 requires BF16 Q/K/V with equal head counts up to 65535. Pass use_qk_l2norm=True
    for raw Q/K. This applies x / sqrt(sum(x**2) + 1e-6) per token and head in
    FP32, then casts back to the input dtype. Backward includes its derivative.
    Otherwise the caller supplies normalized Q/K.
    Gates [T, Hout, 128] accept FP16, BF16 or FP32.
    By default g holds raw logits. The operation computes log decay as
    gate_lower_bound * sigmoid(exp(a_log) * (g + dt_bias)), with defaults
    -5.0, zero and zero respectively. Optional contiguous FP32 parameters
    have shapes [Hout] and [Hout,128]. Pass safe_gate=False for activated log gates.
    Activated beta [T, Hout] accepts the Q dtype or FP32. On SM90 the
    wrapper packs Q/K/V and prepares FP32 log gates and beta. On SM100,
    half-precision beta with odd Hout also uses FP32 storage for aligned
    token cuts. The wrapper materializes incompatible input views.
    The output is newly allocated with shape [T, Hout, 128] and the Q
    dtype. Scale defaults to 1/sqrt(128).
    SM90 accepts None or zero for checkpoint_every_n_tokens and stores no periodic checkpoints.
    On SM100, checkpoint intervals are multiples of 16 tokens, defaulting to 16. Zero
    disables periodic checkpoints. All ranks call on their current CUDA streams
    in matching order. Keep inputs unmodified until this forward's explicit
    backward finishes. Each call owns its saved state.
    """
    from .ops.kda import _use_cp_graphs

    with device_context(plan.cu.device), _use_cp_graphs(plan.graphs):
        output, saved = kimi_cp.kda_cp_forward(
            q,
            k,
            v,
            g,
            beta,
            plan=plan,
            scale=scale,
            checkpoint_every_n_tokens=checkpoint_every_n_tokens,
            safe_gate=safe_gate,
            gate_lower_bound=gate_lower_bound,
            a_log=a_log,
            dt_bias=dt_bias,
            use_qk_l2norm=use_qk_l2norm,
        )
        saved.beta_dtype = beta.dtype
    return TupleDict(output=output, saved=saved)


@cudnn_api(stability="experimental")
def kda_cp_backward(dO, saved):
    """Return a TupleDict with dq, dk, dv, dg and dbeta, in input order.

    dg differentiates the supplied gate logits or log gates. When gate parameters
    were supplied, their rank-local FP32 gradients follow under d_a_log and/or
    d_dt_bias. Sum replicated parameter gradients across CP ranks in training.
    dO has the local output's shape, device and dtype. Pass the saved state
    returned by the corresponding forward. Broadcast, non-unit inner strides and TMA-incompatible
    alignments on dO are materialized. SM90 also packs padded dO views.
    Each newly allocated gradient matches its input's
    shape, device and dtype. Group members call in matching order. A different
    CUDA stream may consume the saved state while the plan remains open.
    """
    from .ops.kda import _use_cp_graphs

    with device_context(saved.plan.cu.device), _use_cp_graphs(saved.plan.graphs):
        dq, dk, dv, dg, dbeta, *parameters = kimi_cp.kda_cp_backward(dO, saved)
        if dbeta.dtype != saved.beta_dtype:
            dbeta = dbeta.to(saved.beta_dtype)
    extra = {name: grad for name, grad in zip(("d_a_log", "d_dt_bias"), parameters) if grad is not None}
    return TupleDict(dq=dq, dk=dk, dv=dv, dg=dg, dbeta=dbeta, **extra)
