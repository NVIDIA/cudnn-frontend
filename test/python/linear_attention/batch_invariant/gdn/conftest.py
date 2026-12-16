# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared test fixtures and FP64 recurrence oracle for batch-invariant GDN (``gdn.bf16.c64``)."""

from __future__ import annotations

import pytest
import torch

from cudnn.linear_attention.batch_invariant.gdn import spec
from init_order_schedules import settled_records  # noqa: F401  (pytest fixture)

__all__ = ["fp64_gdn_reference", "gdn_device", "make_gdn_inputs", "settled_records"]


@pytest.fixture
def gdn_device():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() not in spec.GDN_ARCHS:
        pytest.skip("batch-invariant GDN requires SM100, SM103 or SM107")
    from cudnn.quantize.batch_invariant.api import _require_cutedsl

    dev = torch.device("cuda", torch.cuda.current_device())
    try:
        _require_cutedsl("batch-invariant GDN", dev)
    except ImportError as exc:
        msg = str(exc)
        if "CuTe DSL" in msg or "nvidia-cutlass-dsl" in msg or "sm_10" in msg:
            pytest.skip(msg)
        raise
    return dev


def make_gdn_inputs(L: int, HQ: int, HV: int, seed: int, device, *, steep: bool = False):
    """Build CPU-seeded inputs so draws are identical across GPU SM counts."""
    gen = torch.Generator().manual_seed(seed)

    def randn(*shape):
        return torch.randn(*shape, generator=gen)

    q = randn(L, HQ, spec.HEAD_DIM).to(torch.bfloat16).to(device)
    k = randn(L, HQ, spec.HEAD_DIM).to(torch.bfloat16).to(device)
    v = randn(L, HV, spec.HEAD_DIM).to(torch.bfloat16).to(device)
    g = (-torch.nn.functional.softplus(randn(L, HV) - (0.0 if steep else 6.0))).to(device)
    beta = torch.sigmoid(randn(L, HV)).to(device)
    s0 = (randn(HV, spec.HEAD_DIM, spec.HEAD_DIM) * 0.1).to(device)
    return (q, k, v, g, beta), s0


def fp64_gdn_reference(x, seq_lens, s0=None, *, scale: float | None = None):
    """Independent token-by-token FP64 reference of GDN with in-kernel Q/K L2-norm (eps=1e-6) and log-domain gates."""
    q, k, v, g, beta = (t.double() for t in x)
    HV = v.shape[1]
    rep = HV // q.shape[1]
    scale_f = float(spec.HEAD_DIM**-0.5 if scale is None else scale)

    def normalize(t):
        return t * torch.rsqrt((t * t).sum(-1, keepdim=True) + 1e-6)

    qn = normalize(q).repeat_interleave(rep, 1)
    kn = normalize(k).repeat_interleave(rep, 1)

    offs = [0]
    for n in seq_lens:
        offs.append(offs[-1] + int(n))

    rows = []
    boundary_states = []
    for seq_idx, (a, b) in enumerate(zip(offs, offs[1:], strict=False)):
        if s0 is None:
            S = torch.zeros(HV, spec.HEAD_DIM, spec.HEAD_DIM, dtype=torch.float64, device=q.device)
        else:
            S = s0[seq_idx].double().clone()
        last_boundary = S.clone()
        for t in range(a, b):
            S = g[t].exp()[:, None, None] * S
            err = v[t] - (S @ kn[t][:, :, None])[..., 0]
            S = S + (beta[t][:, None] * err)[:, :, None] * kn[t][:, None, :]
            rows.append(scale_f * (S @ qn[t][:, :, None])[..., 0])
            if (t - a + 1) % spec.CHUNK == 0:
                last_boundary = S.clone()
        boundary_states.append(last_boundary)
    return torch.stack(rows), torch.stack(boundary_states)
