# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Independent torch implementations of the block-scale quantization recipes, and shared test inputs."""

import torch

E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
F32_MAX = torch.finfo(torch.float32).max


def make_input(device, dtype, m, k, seed):
    g = torch.Generator(device=device).manual_seed(seed)
    scale = torch.exp2(torch.randint(-6, 7, (m, k // 16, 1), device=device, generator=g).float())
    x = (torch.randn(m, k // 16, 16, device=device, generator=g) * scale).reshape(m, k)
    return x.to(dtype)


def _block_pattern(kind, dtype, g, n=32):
    """One ``n``-element block of a boundary-value family, in float32 (the caller converts to ``dtype``)."""
    sign = torch.where(torch.rand(n, generator=g) < 0.5, -1.0, 1.0)
    info = torch.finfo(dtype)
    if kind == "zeros":
        return torch.zeros(n)
    if kind == "signed_zeros":
        return torch.where(torch.arange(n) % 2 == 0, 0.0, -0.0)
    if kind == "subnormal":  # every element below the smallest normal number of the input dtype
        return sign * info.smallest_normal * torch.exp2(-torch.randint(1, 4, (n,), generator=g).float())
    if kind == "huge":
        return sign * info.max * torch.exp2(-torch.randint(0, 3, (n,), generator=g).float())
    if kind == "fp4_midpoints":  # amax 6 fixes a unit scale; the rest sit exactly between two E2M1 codes
        mids = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0])
        v = torch.cat([torch.tensor([6.0]), mids, -mids]).repeat(3)[:n]
        return v
    if kind == "fp8_midpoints":  # amax 448 fixes a unit scale; the rest sit between two E4M3 codes
        mids = torch.tensor([1.0625, 1.1875, 2.125, 17.0, 0.0029296875, 0.001953125 + 0.0009765625 / 2, 240.0])
        return torch.cat([torch.tensor([448.0]), mids, -mids]).repeat(3)[:n]
    if kind == "wide_range":
        return sign * torch.exp2(torch.linspace(-20, 20, n))
    if kind == "outlier":
        v = torch.randn(n, generator=g)
        v[int(torch.randint(0, n, (1,), generator=g))] *= 4096.0
        return v
    raise ValueError(kind)


FINITE_KINDS = ("zeros", "signed_zeros", "subnormal", "huge", "fp4_midpoints", "fp8_midpoints", "wide_range", "outlier")


def adversarial_input(device, dtype, m, k, seed, nonfinite=False, block=32):
    """Boundary values per ``block``-element block, cycling through the families row by row and block by block.

    With ``nonfinite`` the families also include blocks holding +-inf and NaN, which have no independent reference."""
    kinds = FINITE_KINDS + (("inf", "nan", "mixed_nonfinite") if nonfinite else ())
    g = torch.Generator().manual_seed(seed)
    out = torch.empty(m, k // block, block)
    for r in range(m):
        for b in range(k // block):
            kind = kinds[(r + 3 * b) % len(kinds)]
            if kind == "inf":
                blk = torch.randn(block, generator=g)
                blk[::7] = float("inf")
                blk[3::11] = float("-inf")
            elif kind == "nan":
                blk = torch.randn(block, generator=g)
                blk[int(torch.randint(0, block, (1,), generator=g))] = float("nan")
            elif kind == "mixed_nonfinite":
                blk = torch.randn(block, generator=g)
                blk[0], blk[1], blk[2] = float("nan"), float("inf"), float("-inf")
            else:
                blk = _block_pattern(kind, dtype, g, block)
            out[r, b] = blk
    return out.reshape(m, k).to(device=device, dtype=dtype)


def e2m1_pack(scaled):
    """Round-to-nearest-even onto the E2M1 grid (saturating at +-6, sign kept), two codes per byte, even element low."""
    m = scaled.shape[0]
    scaled = scaled.reshape(m, -1).clamp(-6.0, 6.0)
    grid = torch.tensor(E2M1, device=scaled.device)
    dist = (scaled.abs().unsqueeze(-1) - grid).abs()
    cand = dist == dist.min(-1, keepdim=True).values
    # A tie between two codes goes to the even code.
    idx = torch.arange(8, device=scaled.device)
    low = torch.where(cand, idx, torch.full_like(idx, 99)).amin(-1)
    high = torch.where(cand, idx, torch.full_like(idx, -1)).amax(-1)
    code = torch.where(low % 2 == 0, low, high)
    sign = ((scaled < 0) | ((scaled == 0) & torch.signbit(scaled))).to(torch.int64) * 8
    code = (code | sign).to(torch.uint8)
    return (code[:, 0::2] | (code[:, 1::2] << 4)).contiguous()


def _amax_ignoring_nan(v):
    """Canonical ``max.f32`` tree over the last dimension: a NaN operand is ignored, NaN only when every operand is NaN."""
    nan = torch.isnan(v)
    m = torch.where(nan, torch.full_like(v, float("-inf")), v).amax(dim=-1)
    return torch.where(nan.all(dim=-1), torch.full_like(m, float("nan")), m)


def _e2m1_values(scaled):
    """Vectorised ``cvt.rn.satfinite.e2m1x2.f32`` as float32 values (ties to even code, NaN -> +6.0 as the device does)."""
    scaled = scaled.to(torch.float32)
    m = scaled.abs()
    mids = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], dtype=torch.float32, device=scaled.device)
    mags = torch.tensor(E2M1, dtype=torch.float32, device=scaled.device)
    gt = (m.unsqueeze(-1) > mids).sum(-1)
    eq = m.unsqueeze(-1) == mids
    even_up = torch.tensor([(k + 1) % 2 == 0 for k in range(7)], device=scaled.device)
    code = gt + (eq & even_up).sum(-1)
    code = torch.where(m >= 6.0, torch.full_like(code, 7), code)
    v = mags[code.clamp(0, 7)]
    v = torch.where(torch.signbit(scaled), -v, v)
    return torch.where(torch.isnan(scaled), torch.full_like(v, 6.0), v)


def _e4m3_round(a):
    """Vectorised ``cvt.rn.satfinite.e4m3x2.f32`` as float8_e4m3fn (saturating finite, NaN stays NaN)."""
    a = a.to(torch.float32)
    clamped = torch.where(torch.isnan(a), a, a.clamp(-448.0, 448.0))
    return clamped.to(torch.float8_e4m3fn)


def _fmin_nonnan(a, b):
    """PTX ``min.f32`` (IEEE minimumNumber): returns the non-NaN operand when one is NaN."""
    bt = torch.as_tensor(b, dtype=torch.float32, device=a.device)
    return torch.where(a <= bt, a, bt)


def nvfp4_reference(x, global_scale, per_token=False, recipe=None):
    """TE's NVFP4 recipe (or the NVFP4 4over6 recipe when ``recipe`` is given) with every fp32 operation correctly rounded.

    Returns the packed codes, the logical e4m3 scale bytes ``[M, K / 16]`` and the fp32 per-row scale (``None`` per tensor)."""
    m, k = x.shape
    f = lambda v: torch.as_tensor(v, dtype=torch.float32, device=x.device).reshape(())
    one, sixth = f(1.0), f(1.0 / 6.0)
    blocks = x.float().reshape(m, k // 16, 16)
    amax = _amax_ignoring_nan(blocks.abs())
    gs = f(global_scale)
    pts = None
    ramax = None
    if per_token:
        ramax = _amax_ignoring_nan(amax)
        gs0 = one / gs  # the argument is the inverse base scale
        res = _fmin_nonnan(gs0 / ramax, F32_MAX)
        ges = torch.where(res != 0, res, one)
        pts = one / ges
        if recipe is not None:
            ges = torch.where(ramax == 0, torch.zeros_like(ges), ges)
            pts = torch.where(ramax == 0, torch.zeros_like(pts), pts)
        gs = ges.unsqueeze(-1)
    if recipe is None:
        sf_f = amax * (gs * sixth)
        sf = _e4m3_round(sf_f)
        sf_d = sf.float()
        inv = _fmin_nonnan(one / (sf_d * (one / gs)), F32_MAX)
        codes = e2m1_pack(_e2m1_values(blocks * inv.unsqueeze(-1)))
        scales = sf.view(torch.uint8)
        return codes, scales, pts
    sf6_f = (amax / f(6.0)) * gs
    sf4_f = sf6_f * f(1.5)
    sf4, sf6 = _e4m3_round(sf4_f), _e4m3_round(sf6_f)
    sfd4, sfd6 = sf4.float(), sf6.float()
    gs_inv = one / gs
    inv4 = _fmin_nonnan(one / (sfd4 * gs_inv), F32_MAX)
    inv6 = _fmin_nonnan(one / (sfd6 * gs_inv), F32_MAX)
    q4 = _e2m1_values(blocks * inv4.unsqueeze(-1))
    q6 = _e2m1_values(blocks * inv6.unsqueeze(-1))
    denom = f(6.0 * recipe.e4m3_max)
    e4 = torch.zeros_like(amax)
    e6 = torch.zeros_like(amax)
    for e in range(16):
        if ramax is None:
            d4 = (q4[..., e] * sfd4) * gs_inv
            d6 = (q6[..., e] * sfd6) * gs_inv
        else:
            d4 = ((q4[..., e] * sfd4) * ramax.unsqueeze(-1)) / denom
            d6 = ((q6[..., e] * sfd6) * ramax.unsqueeze(-1)) / denom
        diff4 = d4 - blocks[..., e]
        diff6 = d6 - blocks[..., e]
        t4 = diff4.abs() if recipe.err_mode == "mae" else diff4 * diff4
        t6 = diff6.abs() if recipe.err_mode == "mae" else diff6 * diff6
        e4 = e4 + t4
        e6 = e6 + t6
    pick4 = e4 < e6
    zero = amax == 0
    q = torch.where(zero.unsqueeze(-1), torch.zeros_like(q6), torch.where(pick4.unsqueeze(-1), q4, q6))
    sf_bytes = torch.where(zero, torch.zeros_like(sf6.view(torch.uint8)), torch.where(pick4, sf4.view(torch.uint8), sf6.view(torch.uint8)))
    return e2m1_pack(q), sf_bytes, pts


def nvfp4_exact_rows(x, global_scale, rows, per_token=False, recipe=None):
    """Evaluate the symbolic :class:`nvfp4_spec.QuantSpec` with the exact Fraction backend on ``rows`` of ``x``.

    Returns ``(packed [n, K / 2], logical_scales [n, K / 16], pts [n] | None)`` on ``x.device``."""
    from cudnn.quantize.batch_invariant import nvfp4_spec as S
    from cudnn.quantize.batch_invariant import qterm as term
    from cudnn.quantize.batch_invariant.fp_interface import exact as fp32

    x_cpu = x.detach().cpu()
    _, k = x_cpu.shape
    nb = k // 16
    spec = S.QuantSpec(k, S.Variant(per_token, recipe))
    xf = x_cpu.to(torch.float32).double()
    g = float(global_scale.detach().cpu().float().reshape(-1)[0]) if isinstance(global_scale, torch.Tensor) else float(global_scale)
    syms = {"gs_inv" if per_token else "gs": fp32.to_f32(g), "op:zsel": lambda e, p: 0.0 if e == 0 else p}
    rows = list(rows)
    codes = torch.empty(len(rows), k, dtype=torch.uint8)
    sfs = torch.empty(len(rows), nb, dtype=torch.uint8)
    pts = torch.empty(len(rows), dtype=torch.float32) if per_token else None
    for n, r in enumerate(rows):
        memo = {}
        outs = spec.outputs(r)
        xr = xf[r].tolist()
        ev = lambda t: term.evaluate(t, lambda _rr, ii: xr[ii], memo, syms)
        if recipe is None:
            for i, t in enumerate(outs["codes"]):
                codes[n, i] = fp32.e2m1_code(ev(t))
            for b, t in enumerate(outs["sf"]):
                sfs[n, b] = fp32.e4m3_bits(ev(t))
        else:
            for b, blk in enumerate(outs["blocks"]):
                evaluated = {
                    "sf4": ev(blk["sf4"]),
                    "sf6": ev(blk["sf6"]),
                    "codes4": [ev(t) for t in blk["codes4"]],
                    "codes6": [ev(t) for t in blk["codes6"]],
                }
                sf_v, code_vs = S.select_block(ev(blk["e4"]) < ev(blk["e6"]), ev(blk["amax"]) == 0, evaluated)
                sfs[n, b] = fp32.e4m3_bits(sf_v)
                for e, v in enumerate(code_vs):
                    codes[n, 16 * b + e] = fp32.e2m1_code(v)
        if pts is not None:
            pts[n] = ev(outs["pts"])
    packed = (codes[:, 0::2] | (codes[:, 1::2] << 4)).to(x.device)
    return packed, sfs.to(x.device), (pts.to(x.device) if pts is not None else None)
