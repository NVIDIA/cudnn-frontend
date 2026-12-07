# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Explicit distributed PyTorch operations for packed Kimi Delta Attention."""

from cudnn._torch_stream import device_context
from cudnn._tupledict import TupleDict

from . import kimi_cp
from .kimi_cp import prepare_kda_cp

__all__ = ["prepare_kda_cp", "kda_cp_forward", "kda_cp_backward"]


def kda_cp_forward(q, k, v, g, beta, *, plan, scale=None, checkpoint_every_n_tokens=None):
    """Return a TupleDict with output and saved, in that order.

    Each rank supplies local Q/K/V as [T, H, 128] in the same FP16 or BF16
    dtype. Hout is max(Hq, Hv), the smaller count must divide the larger and
    Hk must equal Hq or Hv. Hout must match across CP ranks.
    Log gates [T, Hout, 128] accept FP16, BF16 or FP32.
    Activated beta [T, Hout] accepts the Q dtype or FP32. Half-precision
    beta with odd Hout uses FP32 storage for four-byte-aligned token cuts.
    Aligned THD views are retained. Incompatible views are packed before communication. The newly allocated
    output has shape [T, Hout, 128] and the Q dtype. Scale defaults to 1/sqrt(128).
    Checkpoint intervals are multiples of 16 tokens, defaulting to 16. Zero
    disables periodic checkpoints. All ranks call on their current CUDA streams
    in matching order. Keep inputs unmodified until this forward's explicit
    backward finishes. Each call owns its saved state.
    """
    from .ops.kda import _use_cp_graphs

    with device_context(plan.cu.device), _use_cp_graphs(plan.graphs):
        output, saved = kimi_cp.kda_cp_forward(q, k, v, g, beta, plan=plan, scale=scale, checkpoint_every_n_tokens=checkpoint_every_n_tokens)
        saved.beta_dtype = beta.dtype
    return TupleDict(output=output, saved=saved)


def kda_cp_backward(dO, saved):
    """Return a TupleDict with dq, dk, dv, dg and dbeta, in input order.

    dO has the local output's shape, device and dtype. Pass the saved state
    returned by the corresponding forward. Broadcast, non-unit inner strides and TMA-incompatible
    alignments on dO are materialized. Each newly allocated gradient matches its input's
    shape, device and dtype. Group members call in matching order. A different
    CUDA stream may consume the saved state while the plan remains open.
    """
    from .ops.kda import _use_cp_graphs

    with device_context(saved.plan.cu.device), _use_cp_graphs(saved.plan.graphs):
        dq, dk, dv, dg, dbeta = kimi_cp.kda_cp_backward(dO, saved)
        if dbeta.dtype != saved.beta_dtype:
            dbeta = dbeta.to(saved.beta_dtype)
    return TupleDict(dq=dq, dk=dk, dv=dv, dg=dg, dbeta=dbeta)
