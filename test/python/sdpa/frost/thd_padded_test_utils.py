# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Padded THD layouts for the backward suites: the same sequences with filler rows between them."""

import torch


def padded(case, gaps, fill):
    """The same sequences laid out with ``gaps[i]`` filler rows after sequence i; offsets are the padded prefix sums."""
    b = case.b

    def lay(lens, cu_live, gaps_):
        starts = [0]
        for n, g in zip(lens, gaps_):
            starts.append(starts[-1] + n + g)
        return starts, [(cu_live[i], starts[i], lens[i]) for i in range(b)]

    cu_q, moves_q = lay(case.lens_q, case.cu_q, gaps)
    cu_k, moves_k = lay(case.lens_kv, case.cu_k, gaps)

    def scatter(x, total, moves, dim=1):
        shape = list(x.shape)
        shape[dim] = total
        out = torch.full(shape, fill, dtype=x.dtype, device=x.device) if fill != "rand" else torch.randn(shape, dtype=x.dtype, device=x.device) * 4
        for src, dst, n in moves:
            out.narrow(dim, dst, n).copy_(x.narrow(dim, src, n))
        return out

    padded = {name: scatter(getattr(case, name), cu_q[-1], moves_q) for name in ("q", "do", "o")}
    padded.update({name: scatter(getattr(case, name), cu_k[-1], moves_k) for name in ("k", "v")})
    padded["lse"] = scatter(case.lse, cu_q[-1], moves_q, dim=2)
    out = type(case)(**{**vars(case), **padded})
    out.cu_q, out.cu_k, out.t_q, out.t_kv, out.cap_q, out.cap_kv = cu_q, cu_k, cu_q[-1], cu_k[-1], cu_q[-1], cu_k[-1]
    return out
