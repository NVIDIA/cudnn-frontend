# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Graphs, inputs and the exact CPU model for the batch-invariant RMSNorm and add + RMSNorm tests."""

import numpy as np
import pytest
import torch

import cudnn
from cudnn.norm.batch_invariant import RmsNormClass, class_for
from cudnn.norm.batch_invariant._spec import GROUPS_PER_BLOCK

TAGS = {torch.bfloat16: "bf16", torch.float16: "fp16", torch.float32: "fp32"}
EPS = 1e-6


def adversarial(rows, hidden, dtype, seed, device):
    """Values over a wide exponent range with cancellation-free squares, outliers, signed zeros and subnormals."""
    g = torch.Generator().manual_seed(seed)
    half = dtype == torch.float16  # keep values and their squares' scale inside the FP16 range
    e = (torch.rand(rows, hidden, generator=g) * 2 - 1) * (6 if half else 12)
    x = (torch.rand(rows, hidden, generator=g) * 2 - 1) * torch.exp2(e)
    x[torch.randint(0, 97, (rows, hidden), generator=g) == 0] *= 2.0 ** (4 if half else 10)
    z = torch.randint(0, 211, (rows, hidden), generator=g)
    x[z == 0] = 0.0
    x[z == 1] = -0.0
    x[z == 2] = 2.0**-20 if half else 2.0**-130
    return x.to(dtype).to(device)


def weight(hidden, dtype, seed, device):
    g = torch.Generator().manual_seed(seed)
    return (torch.rand(hidden, generator=g) * 1.5 + 0.25).to(dtype).to(device)


# Classes a single CTA cannot hold, or a cluster may hold: blocks of the two-level fold, ragged and narrow granules, FP32.
CLUSTER_CLASSES = [
    pytest.param(65536, torch.bfloat16, id="bf16-h65536"),
    pytest.param(65544, torch.bfloat16, id="bf16-h65544-ragged"),
    pytest.param(65537, torch.bfloat16, id="bf16-h65537-2byte-granules"),
    pytest.param(131072, torch.bfloat16, id="bf16-h131072-two-blocks"),
    pytest.param(131072, torch.float32, id="fp32-h131072"),
]


def qk_view(fused, first_head, heads, head_dim):
    """Heads ``first_head ... first_head + heads - 1`` of every token of a fused projection ``[tokens, width]``, as the
    ``[tokens, heads, head_dim]`` view a QK-norm reads: token stride ``width``, head stride ``head_dim``."""
    return fused[:, first_head * head_dim : (first_head + heads) * head_dim].view(fused.shape[0], heads, head_dim)


def assert_placements(device, rows, hidden, dtype, choose_placements, heads=1, residual=False):
    """Each placement ``choose_placements(class)`` returns, among those the device launches, computes the class: at its
    scheduled grid, and at grids of 1 and 7 CTAs (or clusters) that make each walk many row groups.

    With ``heads`` above 1 the rows are ``heads`` per token of a fused projection, read and written through a token
    stride and a head stride; the rest of the output projection must stay untouched. With ``residual`` each row is the
    sum of a row of X and a row of a residual, which the kernel writes out too; with heads, the residual and the sum
    are heads of projections of their own."""
    from determinism_utils import assert_bitwise

    from cudnn.norm.batch_invariant._schedule import part_for
    from cudnn.norm.batch_invariant.kernel import build as build_kernel

    tag = TAGS[dtype]
    tokens = rows // heads

    def rows_of(seed):
        """Rows of the problem: ``heads`` heads per token of a wider projection, or packed."""
        return (
            qk_view(adversarial(tokens, (heads + 3) * hidden, dtype, seed, device), 1, heads, hidden)
            if heads > 1
            else adversarial(rows, hidden, dtype, seed, device)
        )

    def strides_of(t):
        return (t.stride(0), t.stride(1)) if heads > 1 else (hidden, 0)

    x = rows_of(41)
    w = weight(hidden, dtype, 42, device)
    r = rows_of(43) if residual else None
    h_ref = add_rounded(x, r).reshape(rows, hidden) if residual else None
    y_ref, rstd_ref = exact(h_ref if residual else x.reshape(rows, hidden), w)
    schedule, _ = build_kernel(rows, hidden, tag, tag, tag, True, device.index, residual=residual)
    part, _ = part_for(device.index, schedule.cls)
    placements = [k for k in choose_placements(schedule.cls) if k.cluster <= part.max_cluster]
    assert len(placements) > 1
    stream = torch.cuda.current_stream()
    for knobs in placements:
        sched, compiled = build_kernel(rows, hidden, tag, tag, tag, True, device.index, knobs, heads, residual)
        for grid in (sched.grid, 1, 7):
            # Y fills the last ``heads`` heads of a wider output projection; its first two heads must stay untouched.
            out = torch.full((tokens, (heads + 2) * hidden) if heads > 1 else (rows, hidden), float("nan"), dtype=dtype, device=device)
            y = qk_view(out, 2, heads, hidden) if heads > 1 else out
            rstd = torch.full((rows, 1), float("nan"), dtype=torch.float32, device=device)
            strides = (x.stride(0), y.stride(0), x.stride(1), y.stride(1)) if heads > 1 else (hidden, hidden, 0, 0)
            added = {}
            if residual:
                # The sum fills heads 1 ... heads of its own projection; its head 0 must stay untouched.
                h_out = torch.full((tokens, (heads + 1) * hidden) if heads > 1 else (rows, hidden), float("nan"), dtype=dtype, device=device)
                h = qk_view(h_out, 1, heads, hidden) if heads > 1 else h_out
                (r_ld, r_hs), (h_ld, h_hs) = strides_of(r), strides_of(h)
                added = dict(residual=r.data_ptr(), h=h.data_ptr(), r_ld=r_ld, h_ld=h_ld, r_hs=r_hs, h_hs=h_hs)
            compiled.execute(
                x.data_ptr(),
                w.data_ptr(),
                y.data_ptr(),
                rstd.data_ptr(),
                rows,
                strides[0],
                strides[1],
                EPS,
                grid,
                stream.cuda_stream,
                strides[2],
                strides[3],
                **added,
            )
            got, expected = {"y": y.reshape(rows, hidden), "rstd": rstd}, {"y": y_ref, "rstd": rstd_ref}
            if residual:
                got["sum"], expected["sum"] = h.reshape(rows, hidden), h_ref
            assert_bitwise(got, expected, f"placement {knobs}, grid {grid}")
            if heads > 1:
                assert torch.isnan(out[:, : 2 * hidden].float()).all(), f"placement {knobs} wrote outside the rows of Y"
                if residual:
                    assert torch.isnan(h_out[:, :hidden].float()).all(), f"placement {knobs} wrote outside the rows of the sum"


def cluster_placements(cls):
    """The first and last placement of each cluster size: different thread counts, staging and grids."""
    from cudnn.norm.batch_invariant._knobs import knob_space

    by_cluster = {}
    for knobs in knob_space(cls):
        by_cluster.setdefault(knobs.cluster, []).append(knobs)
    return [k for ks in by_cluster.values() for k in dict.fromkeys((ks[0], ks[-1]))]


def staging_placements(cls):
    """The first placement of each cluster size, staging depth, register choice and rows-per-CTA count: direct and
    staged loads, rows held in registers or read back from shared memory, CTAs of several rows, and clusters."""
    from cudnn.norm.batch_invariant._knobs import knob_space

    picked = {}
    for knobs in knob_space(cls):
        picked.setdefault(("staging", knobs.cluster, knobs.stages, knobs.x_regs), knobs)
        picked.setdefault(("rows", knobs.rows_per_cta), knobs)
    return list(dict.fromkeys(picked.values()))


def row_group_placements(cls):
    """The first placement of each rows-per-CTA count and of each staging depth: CTAs that hold rows of several tokens
    and heads, staged and direct loads."""
    from cudnn.norm.batch_invariant._knobs import knob_space

    picked = {}
    for knobs in knob_space(cls):
        picked.setdefault(("rows", knobs.rows_per_cta), knobs)
        picked.setdefault(("stages", knobs.stages), knobs)
    return list(dict.fromkeys(picked.values()))


def _packed(shape):
    strides, step = [], 1
    for size in reversed(shape):
        strides.insert(0, step)
        step *= size
    return strides


def build(x, w, *, training=False, out_dtype=None, note=True, eps=EPS, override=False, y_strides=None):
    """A built graph and ``run(rows=None) -> {"y", ["rstd"]}`` over freshly allocated outputs: Y packed, or at
    ``y_strides`` (any rank) when given, and a packed inverse RMS.

    With ``override`` the graph is built for ``x`` and ``run(rows)`` normalizes the leading ``rows`` entries of the
    first axis of ``x`` (rows of a 2-D ``x``, tokens of a ``[tokens, heads, hidden]`` view) through execute-time shape
    overrides of X, Y and the inverse RMS.
    """
    graph = cudnn.pygraph(
        intermediate_data_type=cudnn.data_type.FLOAT,
        compute_data_type=cudnn.data_type.FLOAT,
        is_override_shape_enabled=override,
    )
    xt = graph.tensor(name="X", dim=x.size(), stride=x.stride(), data_type=x.dtype)
    scale = w.view(*([1] * (x.dim() - 1)), -1)
    wt = graph.tensor(name="scale", dim=scale.size(), stride=scale.stride(), data_type=w.dtype)
    eps_cpu = torch.full((1,) * x.dim(), eps, dtype=torch.float32)
    et = graph.tensor_like(eps_cpu, name="epsilon")
    phase = cudnn.norm_forward_phase.TRAINING if training else cudnn.norm_forward_phase.INFERENCE
    y, inv = graph.rmsnorm(name="rmsnorm", norm_forward_phase=phase, input=xt, scale=wt, bias=None, epsilon=et)
    out_dtype = out_dtype or x.dtype
    y_strides = list(y_strides) if y_strides is not None else None
    y.set_output(True).set_data_type(out_dtype).set_dim(list(x.shape)).set_stride(y_strides or _packed(x.shape))
    stats_shape = (*x.shape[:-1], 1)
    if inv is not None:
        inv.set_output(True).set_data_type(torch.float32).set_dim(list(stats_shape)).set_stride(_packed(stats_shape))
    if note:
        graph.select_numeric_notes([cudnn.numerical_note.BATCH_INVARIANT])
    graph.build([cudnn.heur_mode.A])

    def run(rows=None):
        shape, stats = tuple(x.shape), stats_shape
        overrides = {}
        if rows is not None:
            shape, stats = (rows, *x.shape[1:]), (rows, *stats_shape[1:])
            ports = [xt, y] + ([inv] if inv is not None else [])
            overrides = dict(
                override_uids=[t.get_uid() for t in ports],
                override_shapes=[list(shape), list(shape)] + ([list(stats)] if inv is not None else []),
                override_strides=[list(x.stride()), y_strides or _packed(shape)] + ([_packed(stats)] if inv is not None else []),
            )
        out = {"y": torch.empty_strided(shape, y_strides or _packed(shape), dtype=out_dtype, device=x.device).fill_(float("nan"))}
        pack = {xt: x if rows is None else x[:rows], wt: scale, et: eps_cpu, y: out["y"]}
        if inv is not None:
            out["rstd"] = torch.full(stats, float("nan"), dtype=torch.float32, device=x.device)
            pack[inv] = out["rstd"]
        graph.execute(pack, torch.empty(graph.get_workspace_size(), dtype=torch.uint8, device=x.device), **overrides)
        return out

    return graph, run


def add_rounded(x, residual):
    """The class's sum of two rows: ``add.rn`` in FP32, rounded to the input dtype."""
    total = add_rn(x.float().cpu().numpy(), residual.float().cpu().numpy())
    return torch.from_numpy(total).to(x.dtype).reshape(x.shape).to(x.device)


def build_add(x, residual, w, *, training=False, out_dtype=None, note=True, eps=EPS, override=False, y_strides=None):
    """A built residual-add graph, ``h = x + residual`` then ``rmsnorm(h)``, and ``run(rows=None, in_place=False) ->
    {"sum", "y", ["rstd"]}`` over freshly allocated outputs: the sum packed, Y packed or at ``y_strides``.

    ``in_place`` binds the sum to a copy of the residual and Y to a copy of X, so that each overwrites an input. With ``override`` the graph is built for ``x`` and ``run(rows)`` takes the leading ``rows`` rows through
    execute-time shape overrides of every row operand and the inverse RMS.
    """
    graph = cudnn.pygraph(
        intermediate_data_type=cudnn.data_type.FLOAT,
        compute_data_type=cudnn.data_type.FLOAT,
        is_override_shape_enabled=override,
    )
    xt = graph.tensor(name="X", dim=x.size(), stride=x.stride(), data_type=x.dtype)
    rt = graph.tensor(name="residual", dim=residual.size(), stride=residual.stride(), data_type=residual.dtype)
    ht = graph.add(a=xt, b=rt, name="residual_add")
    ht.set_output(True).set_data_type(x.dtype)
    scale = w.view(*([1] * (x.dim() - 1)), -1)
    wt = graph.tensor(name="scale", dim=scale.size(), stride=scale.stride(), data_type=w.dtype)
    eps_cpu = torch.full((1,) * x.dim(), eps, dtype=torch.float32)
    et = graph.tensor_like(eps_cpu, name="epsilon")
    phase = cudnn.norm_forward_phase.TRAINING if training else cudnn.norm_forward_phase.INFERENCE
    y, inv = graph.rmsnorm(name="rmsnorm", norm_forward_phase=phase, input=ht, scale=wt, bias=None, epsilon=et)
    out_dtype = out_dtype or x.dtype
    y.set_output(True).set_data_type(out_dtype)
    if y_strides is not None:
        y.set_dim(list(x.shape)).set_stride(list(y_strides))
    if inv is not None:
        inv.set_output(True).set_data_type(torch.float32)
    if note:
        graph.select_numeric_notes([cudnn.numerical_note.BATCH_INVARIANT])
    graph.build([cudnn.heur_mode.A])

    def run(rows=None, in_place=False):
        n = x.shape[0] if rows is None else rows
        shape, stats = (n, *x.shape[1:]), (n, *x.shape[1:-1], 1)
        xs, rs = x[:n], residual[:n]
        overrides = {}
        if rows is not None:
            ports = [xt, rt, ht, y] + ([inv] if inv is not None else [])
            overrides = dict(
                override_uids=[t.get_uid() for t in ports],
                override_shapes=[list(shape)] * 4 + ([list(stats)] if inv is not None else []),
                override_strides=[list(xs.stride()), list(rs.stride()), _packed(shape), list(y_strides or _packed(shape))]
                + ([_packed(stats)] if inv is not None else []),
            )
        if in_place:
            # Copies at the declared strides: the sum over the residual and Y over X are then the same rows.
            xs, rs = (torch.empty_strided(t.size(), t.stride(), dtype=t.dtype, device=t.device).copy_(t) for t in (xs, rs))
            out = {"sum": rs, "y": xs}
        else:
            total = torch.full(shape, float("nan"), dtype=x.dtype, device=x.device)
            out = {"sum": total, "y": torch.empty_strided(shape, y_strides or _packed(shape), dtype=out_dtype, device=x.device).fill_(float("nan"))}
        pack = {xt: xs, rt: rs, ht: out["sum"], wt: scale, et: eps_cpu, y: out["y"]}
        if inv is not None:
            out["rstd"] = torch.full(stats, float("nan"), dtype=torch.float32, device=x.device)
            pack[inv] = out["rstd"]
        graph.execute(pack, torch.empty(graph.get_workspace_size(), dtype=torch.uint8, device=x.device), **overrides)
        return out

    return graph, run


def exact(x, w, out_dtype=None, eps=EPS):
    """The class's exact result: ``y`` rounded to the output dtype and fp32 ``rstd``, both on the input's device."""
    hidden = x.shape[-1]
    cls = class_for(hidden, TAGS[x.dtype])
    y, rstd = reference(cls, x.reshape(-1, hidden).float().cpu().numpy(), w.float().cpu().numpy(), eps)
    out_dtype = out_dtype or x.dtype
    y = torch.from_numpy(y).to(out_dtype).reshape(x.shape).to(x.device)
    return y, torch.from_numpy(rstd).reshape(*x.shape[:-1], 1).to(x.device)


# The exact CPU model of the class (the arithmetic defined in ``cudnn.norm.batch_invariant._spec``).
#
# fp32 add, mul, div and sqrt are computed in fp64 and rounded once to fp32.
# fp64 has more than 2 * 24 + 2 significand bits, so the double rounding is
# innocuous and each result is the correctly rounded fp32 operation. fma is
# computed with an exact fp64 product and a TwoSum, and corrected where the
# fp64 sum lands exactly on an fp32 midpoint.


def _f32(a) -> np.ndarray:
    return np.asarray(a, dtype=np.float64).astype(np.float32)


def add_rn(a, b) -> np.ndarray:
    return _f32(np.asarray(a, np.float64) + np.asarray(b, np.float64))


def mul_rn(a, b) -> np.ndarray:
    return _f32(np.asarray(a, np.float64) * np.asarray(b, np.float64))


def div_rn(a, b) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        return _f32(np.asarray(a, np.float64) / np.asarray(b, np.float64))


def sqrt_rn(a) -> np.ndarray:
    with np.errstate(invalid="ignore"):
        return _f32(np.sqrt(np.asarray(a, np.float64)))


def fma_rn(a, b, c) -> np.ndarray:
    """Correctly rounded fp32 ``a * b + c``."""
    a64, b64, c64 = (np.asarray(v, np.float32).astype(np.float64) for v in (a, b, c))
    with np.errstate(over="ignore", invalid="ignore"):
        p = a64 * b64  # exact: two 24-bit significands
        s = p + c64
        bb = s - p
        err = (p - (s - bb)) + (c64 - bb)  # s + err == p + c exactly
        r = s.astype(np.float32)
        r64 = r.astype(np.float64)
        toward = np.nextafter(r, np.where(s > r64, np.float32(np.inf), np.float32(-np.inf)).astype(np.float32))
        mid = (r64 + toward.astype(np.float64)) * 0.5
        on_mid = np.isfinite(s) & (r64 != s) & (s == mid) & (err != 0)
        # At an exact fp32 midpoint the sign of the TwoSum error decides the rounding.
        up = toward > r
        pick_toward = on_mid & (((err > 0) & up) | ((err < 0) & ~up))
        r = np.where(pick_toward, toward, r)
        # s exactly representable as fp32 but err nonzero: the true value lies off the grid point by less than half an fp32 ulp.
    return r.astype(np.float32)


def sum_of_squares(cls: RmsNormClass, x: np.ndarray) -> np.ndarray:
    """``ssq`` of every row of ``x`` (fp32 values, shape ``[rows, H]``) in the class order."""
    rows = x.shape[0]
    xg = np.asarray(x, dtype=np.float32).reshape(rows, cls.granules, cls.vector)
    acc = np.zeros((rows, cls.lanes), dtype=np.float32)
    for j in range(cls.granules_per_lane):
        g = np.arange(cls.lanes) + j * cls.lanes
        valid = g < cls.granules
        gi = np.where(valid, g, 0)
        for e in range(cls.vector):
            v = xg[:, gi, e]
            acc = np.where(valid[None, :], fma_rn(v, v, acc), acc)
    lane = np.arange(cls.lanes)
    offset = 1
    while offset < cls.group:
        acc = add_rn(acc, acc[:, lane ^ offset])
        offset *= 2
    sums = acc[:, :: cls.group]
    total = None
    for b in range(cls.blocks):
        first = b * GROUPS_PER_BLOCK
        block = sums[:, first]
        for k in range(first + 1, min(first + GROUPS_PER_BLOCK, cls.groups)):
            block = add_rn(block, sums[:, k])
        total = block if total is None else add_rn(total, block)
    return total


def reference(cls: RmsNormClass, x: np.ndarray, w: np.ndarray, eps: float) -> tuple[np.ndarray, np.ndarray]:
    """fp32 output before the final rounding, and ``rstd``, for rows ``x`` ``[rows, H]`` and weight ``w`` ``[H]``.

    ``x`` and ``w`` hold the fp32 widenings of the operands; round the first
    result to the output dtype with round-to-nearest-even.
    """
    ssq = sum_of_squares(cls, x)
    mean = div_rn(ssq, np.float32(cls.hidden))
    rstd = div_rn(np.float32(1), sqrt_rn(add_rn(mean, np.float32(eps))))
    y = mul_rn(mul_rn(x, rstd[:, None]), np.asarray(w, np.float32)[None, :])
    return y, rstd
