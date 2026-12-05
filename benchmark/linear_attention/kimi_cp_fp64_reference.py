# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Distributed FP64 oracles for the packed KDA benchmark."""

import math
import torch
import torch.distributed as dist


# FP64 affine triple for a run of aligned chunks. M and H are in row-state layout.
# G is the additive input-state adjoint due to outputs within the run.
def triple(xs, dy):
    def padded(x):
        if len(x) % 16:
            x = torch.cat((x, x.new_zeros((16 - len(x) % 16, *x.shape[1:]))))
        return x.double()

    q, k, v, g, b = (padded(x) for x in xs)
    q, k, v, g = (x.reshape(-1, 16, 128) for x in (q, k, v, g))
    dy = padded(dy).reshape_as(v)
    b = b.reshape(-1, 16, 1)
    d = g.cumsum(1).exp()
    kd, ki, kr = k * d, k / d, k * (d[:, -1:] / d)
    qd = q * d
    L = torch.tril(kd @ ki.mT, -1) * b
    W = torch.linalg.solve_triangular(L, torch.diag_embed(b.squeeze(-1)), upper=False, unitriangular=True)
    A = torch.tril(qd @ ki.mT)
    M = torch.diag_embed(d[:, -1]) - kd.mT @ (W.mT @ kr)
    H = v.mT @ (W.mT @ kr)
    G = dy.mT @ (qd - A @ (W @ kd)) / math.sqrt(128)
    while len(M) > 1:
        p = len(M) // 2
        a, b = M[: 2 * p : 2], M[1 : 2 * p : 2]
        h = H[: 2 * p : 2] @ b + H[1 : 2 * p : 2]
        g = G[1 : 2 * p : 2] @ a.mT + G[: 2 * p : 2]
        M, H, G = (torch.cat((tmp, x[2 * p :])) for tmp, x in ((a @ b, M), (h, H), (g, G)))
    return torch.stack((M[0], H[0], G[0]))


def sampled_oracle(xs, dy, outputs, head, windows, doc_bounds=None):
    n = len(dy)
    rank = dist.get_rank()
    size = dist.get_world_size()
    docs = [0, size * n] if doc_bounds is None else doc_bounds
    inner = [t - rank * n for t in docs if rank * n < t < (rank + 1) * n]
    inspected = sorted(set(inner[0:1] + inner[len(inner) // 2 : len(inner) // 2 + 1] + inner[-1:]))
    windows = sorted({i for i in list(windows) + [u + d for u in inspected for d in (-16, 0)] if 0 <= i <= n - 16 and not any(i < t < i + 16 for t in inner)})
    width = 16
    if not windows:
        # A user-supplied layout can have only short fragments on this rank.
        local = [0, *inner, n]
        lo, hi = max(zip(local, local[1:]), key=lambda span: span[1] - span[0])
        windows, width = [lo], min(width, hi - lo)
    bounds = set(range(0, n, 4096)) | {n, *inner}
    for i in windows:
        bounds.update([i, i + width])
    bounds = sorted(bounds)
    packed = torch.stack([triple([x[i:j, head] for x in xs], dy[i:j, head]) for i, j in zip(bounds, bounds[1:])])
    starts = [None] * size
    dist.all_gather_object(starts, [rank * n + i for i in bounds[:-1]])
    count = max(map(len, starts))
    if len(packed) < count:
        packed = torch.cat([packed, packed.new_zeros((count - len(packed), *packed.shape[1:]))])
    wire = torch.empty((size * count, *packed.shape[1:]), device="cuda", dtype=torch.float64)
    dist.all_gather_into_tensor(wire, packed)
    M, H, G = torch.cat([x[: len(indices)] for x, indices in zip(wire.split(count), starts)]).unbind(1)
    flat = [t for row in starts for t in row]
    resets = {flat.index(t) for t in docs[:-1]}
    ends = {flat.index(t) - 1 for t in docs[1:-1]} | {len(flat) - 1}
    pos = {flat.index(rank * n + i): i for i in windows}
    endpos = {flat.index(rank * n + i + width) - 1 if rank * n + i + width in flat else len(flat) - 1: i for i in windows}
    state = torch.zeros_like(H[0])
    seeds = {}
    for i in range(len(H)):
        if i in resets:
            state = torch.zeros_like(state)
        if i in pos:
            seeds[pos[i]] = state
        state = state @ M[i] + H[i]
    grad = torch.zeros_like(G[0])
    term = {}
    for i in range(len(G) - 1, -1, -1):
        if i in ends:
            grad = torch.zeros_like(grad)
        if i in endpos:
            term[endpos[i]] = grad
        grad = grad @ M[i].T + G[i]
    errs = torch.zeros(2, 6, 2, dtype=torch.float64, device="cuda")
    for t in windows:
        with torch.enable_grad():
            q, k, v, g, b = [x[t : t + width, head].double().detach().requires_grad_() for x in xs]
            s = seeds[t]
            o = []
            for i in range(width):
                sd = s * g[i].exp()
                s = sd + b[i] * (v[i] - sd @ k[i])[:, None] * k[i][None, :]
                o.append(s @ q[i] / math.sqrt(128))
            o = torch.stack(o)
            L = (o * dy[t : t + width, head].double()).sum() + (s * term[t]).sum()
            refs = [o.detach(), *torch.autograd.grad(L, (q, k, v, g, b))]
        for mode, out in enumerate(outputs):
            for j, (raw, ref) in enumerate(zip(out, refs)):
                value = raw[t : t + width, head].to(device="cuda", dtype=torch.float64)
                errs[mode, j, 0] += (value - ref).square().sum()
                errs[mode, j, 1] += ref.square().sum()
    dist.all_reduce(errs)
    return (errs[:, :, 0] / errs[:, :, 1].clamp_min(1e-100)).sqrt().tolist()


def packed_oracle(xs, dy, outputs, head, bounds):
    def collect(x):
        x = x[:, head].contiguous()
        parts = [torch.empty_like(x) for _ in range(dist.get_world_size())]
        dist.all_gather(parts, x)
        return torch.cat(parts).double()

    full = [collect(x) for x in xs]
    dout = collect(dy)
    n = len(dy)
    rank = dist.get_rank()
    with torch.enable_grad():
        q, k, v, g, b = [x.detach().requires_grad_() for x in full]
        ys = []
        for lo, hi in zip(bounds, bounds[1:]):
            s = torch.zeros((128, 128), device="cuda", dtype=torch.float64)
            for i in range(lo, hi):
                sd = s * g[i].exp()
                s = sd + b[i] * (v[i] - sd @ k[i])[:, None] * k[i][None, :]
                ys.append(s @ q[i] / math.sqrt(128))
        out = torch.stack(ys)
        ref = [out.detach(), *torch.autograd.grad((out * dout).sum(), (q, k, v, g, b))]
    result = torch.zeros((2, 6, 2), device="cuda", dtype=torch.float64)
    for mode, arr in enumerate(outputs):
        for j, (val, r) in enumerate(zip(arr, ref)):
            target = r[rank * n : (rank + 1) * n]
            result[mode, j, 0] = (val[:, head].double() - target).square().sum()
            result[mode, j, 1] = target.square().sum()
    dist.all_reduce(result)
    return (result[:, :, 0] / result[:, :, 1].clamp_min(1e-100)).sqrt().tolist()
