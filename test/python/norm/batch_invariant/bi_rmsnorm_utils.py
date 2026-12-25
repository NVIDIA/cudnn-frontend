# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Graphs, inputs and the exact CPU model for the batch-invariant RMSNorm and add + RMSNorm tests."""

from dataclasses import replace

import numpy as np
import pytest
import torch

import cudnn
from cudnn.norm.batch_invariant import RmsNormClass, class_for
from cudnn.norm.batch_invariant._knobs import ROWS_PER_CTA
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


def centered_weight(hidden, dtype, seed, device):
    """A weight ``w`` of a zero-centered scale ``1 + w``: both signs over exponents from -30 to 0 and a few exact 0 and
    -1, so that ``add.rn(w, 1)`` rounds in FP32 for the smallest values and its rounding to 16 bits drops bits."""
    g = torch.Generator().manual_seed(seed)
    w = (torch.rand(hidden, generator=g) * 2 - 1) * torch.exp2(-30 * torch.rand(hidden, generator=g))
    special = torch.randint(0, 61, (hidden,), generator=g)
    w[special == 0] = 0.0
    w[special == 1] = -1.0
    return w.to(dtype).to(device)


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


#: Rows past the end of a launch that :func:`assert_placements` gives every packed output, which must stay untouched: as
#: many as a CTA of the most rows holds past the last row.
GUARD_ROWS = ROWS_PER_CTA[-1]


def _launches(cls, rows, part, sm_count, placements):
    """Each placement with the grids :func:`assert_placements` launches it at besides its scheduled one: 1 and 7 CTAs (or
    clusters), and the placement marked ``one_wave`` where the launch holds every row group, at its scheduled grid only
    (a kernel that takes one row group per CTA serves no other)."""
    from cudnn.norm.batch_invariant._heuristic import mark_one_wave

    for knobs in placements:
        yield knobs, (1, 7)
        if mark_one_wave(cls, rows, part, sm_count, knobs).one_wave:
            yield replace(knobs, one_wave=True), ()


def assert_placements(device, rows, hidden, dtype, choose_placements, heads=1, residual=False, quant=None, copy=None, both_layouts=False, zero_centered=""):
    """Each placement ``choose_placements(class)`` returns, among those the device launches, computes the class: at its
    scheduled grid, and at grids of 1 and 7 CTAs (or clusters) that make each walk many row groups; and marked
    ``one_wave`` where the launch holds every row group (see :func:`_launches`). Packed outputs extend ``GUARD_ROWS``
    rows past the launch's, which no store may reach.

    With ``heads`` above 1 the rows are ``heads`` per token of a fused projection, read and written through a token
    stride and a head stride; the rest of the output projection must stay untouched. With ``residual`` each row is the
    sum of a row of X and a row of a residual, which the kernel writes out too; with heads, the residual and the sum
    are heads of projections of their own; ``residual="fp32"`` normalizes their FP32 sum. With ``quant``, a key of
    ``BLOCK_RECIPES``, the kernel writes the FP32 Y block-scale quantized (with the NVFP4 global scale 0.75) instead of
    Y, its scales in the recipe's first layout of ``SCALE_LAYOUTS`` (the 128x4 layout of scale bytes, the column layout
    of FP32 scales), and with ``both_layouts`` the scale bytes also linear; with ``copy`` (a dtype) it also stores Y
    converted to that dtype. With ``zero_centered`` (a dtype tag) the scale is ``1 + w`` rounded to it, over a weight
    near zero (:func:`centered_weight`)."""
    if quant is not None:
        if heads > 1:
            raise ValueError("assert_placements checks a block-scaled quantization over packed rows only")
        _assert_block_placements(device, rows, hidden, dtype, choose_placements, quant, residual, copy, both_layouts, zero_centered)
        return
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

    fp32_sum = residual == "fp32"
    x = rows_of(41)
    w = (centered_weight if zero_centered else weight)(hidden, dtype, 42, device)
    r = rows_of(43) if residual else None
    h_ref = add_rounded(x, r).reshape(rows, hidden) if residual else None
    y_ref, rstd_ref = exact(norm_input(x, r, fp32_sum).reshape(rows, hidden), zero_centered_weight(w, zero_centered), in_dtype=dtype)
    kw = dict(residual=bool(residual), fp32_sum=fp32_sum, zero_centered=zero_centered)
    schedule, _ = build_kernel(rows, hidden, tag, tag, tag, True, device.index, **kw)
    part, sm_count = part_for(device.index, schedule.cls)
    placements = [k for k in choose_placements(schedule.cls) if k.cluster <= part.max_cluster]
    assert len(placements) > 1
    stream = torch.cuda.current_stream()
    for knobs, grids in _launches(schedule.cls, rows, part, sm_count, placements):
        sched, compiled = build_kernel(rows, hidden, tag, tag, tag, True, device.index, knobs, heads, **kw)
        for grid in (sched.grid, *grids):
            # Y fills the last ``heads`` heads of a wider output projection; its first two heads must stay untouched.
            out = torch.full((tokens, (heads + 2) * hidden) if heads > 1 else (rows + GUARD_ROWS, hidden), float("nan"), dtype=dtype, device=device)
            y = qk_view(out, 2, heads, hidden) if heads > 1 else out[:rows]
            rstd = torch.full((rows, 1), float("nan"), dtype=torch.float32, device=device)
            strides = (x.stride(0), y.stride(0), x.stride(1), y.stride(1)) if heads > 1 else (hidden, hidden, 0, 0)
            added = {}
            if residual:
                # The sum fills heads 1 ... heads of its own projection; its head 0 must stay untouched.
                h_out = torch.full((tokens, (heads + 1) * hidden) if heads > 1 else (rows + GUARD_ROWS, hidden), float("nan"), dtype=dtype, device=device)
                h = qk_view(h_out, 1, heads, hidden) if heads > 1 else h_out[:rows]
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
            else:
                assert torch.isnan(out[rows:].float()).all(), f"placement {knobs}, grid {grid} wrote Y past the last row"
                if residual:
                    assert torch.isnan(h_out[rows:].float()).all(), f"placement {knobs}, grid {grid} wrote the sum past the last row"


def _assert_block_placements(device, rows, hidden, dtype, choose_placements, recipe, residual=False, copy=None, both_layouts=False, zero_centered=""):
    """:func:`assert_placements` of a block-scaled Q, against the quantizer model of the exact FP32 Y (``quantize_blocks``);
    with ``residual`` of the sum of X and a residual, which the kernel also writes out (``"fp32"`` normalizes the FP32
    sum); with ``copy`` the exact Y in that dtype, which the kernel also stores, and with ``both_layouts`` the linear
    scale bytes as well; ``zero_centered`` as in :func:`assert_placements`."""
    from determinism_utils import assert_bitwise

    from cudnn.norm.batch_invariant._schedule import part_for
    from cudnn.norm.batch_invariant.kernel import build as build_kernel
    from cudnn.quantize.batch_invariant.layout import sf_numel

    block = BLOCK_RECIPES[recipe][0]
    quant = block_epilogue(recipe)
    layout = SCALE_LAYOUTS[recipe][0]
    tag = TAGS[dtype]
    x = adversarial(rows, hidden, dtype, 41, device)
    w = (centered_weight if zero_centered else weight)(hidden, dtype, 42, device)
    w_scale = zero_centered_weight(w, zero_centered)
    r = adversarial(rows, hidden, dtype, 43, device) if residual else None
    h_ref = add_rounded(x, r) if residual else None
    y32, rstd_ref = exact(norm_input(x, r, residual == "fp32"), w_scale, out_dtype=torch.float32, in_dtype=dtype)
    expected = {**quantize_blocks(y32, recipe, layout), "rstd": rstd_ref}
    if residual:
        expected["sum"] = h_ref
    if copy is not None:
        expected["y"] = exact(norm_input(x, r, residual == "fp32"), w_scale, out_dtype=copy, in_dtype=dtype)[0]
    if both_layouts:
        expected["sf_linear"] = quantize_blocks(y32, recipe, "linear")["sf"]
    gs = torch.full((1,), 0.75, dtype=torch.float32, device=device)
    copy_dtype = TAGS[copy] if copy is not None else ""
    kw = dict(residual=bool(residual), quant=quant, store_y=copy is not None, sf_layout=layout, fp32_sum=residual == "fp32")
    kw.update(copy_dtype=copy_dtype, sf_linear=both_layouts, zero_centered=zero_centered)
    schedule, _ = build_kernel(rows, hidden, tag, tag, "fp32", True, device.index, **kw)
    part, sm_count = part_for(device.index, schedule.cls)
    placements = [k for k in choose_placements(schedule.cls) if k.cluster <= part.max_cluster]
    assert len(placements) > 1
    stream = torch.cuda.current_stream()
    # Scales of the rows past the end: as many entries as GUARD_ROWS rows take, past those of the launch's rows.
    guard = GUARD_ROWS * (hidden // block)
    for knobs, grids in _launches(schedule.cls, rows, part, sm_count, placements):
        sched, compiled = build_kernel(rows, hidden, tag, tag, "fp32", True, device.index, knobs, **kw)
        for grid in (sched.grid, *grids):
            q_out = torch.full((rows + GUARD_ROWS, hidden * quant.element_bits // 8), 0x5A, dtype=torch.uint8, device=device)
            q = q_out[:rows]
            sf_out = scale_buffer(rows, hidden, recipe, layout, device, guard)
            sf = sf_out[:-guard]
            rstd = torch.full((rows, 1), float("nan"), dtype=torch.float32, device=device)
            scale = gs.data_ptr() if quant.factor_op else 0
            added, got = {}, {}
            guarded = {"Q": (q_out[rows:], 0x5A), "the scales": (sf_out[-guard:].view(torch.uint8), 0x5A)}
            if residual:
                h_out = torch.full((rows + GUARD_ROWS, hidden), float("nan"), dtype=dtype, device=device)
                h = h_out[:rows]
                added, got = dict(residual=r.data_ptr(), h=h.data_ptr(), r_ld=hidden, h_ld=hidden), {"sum": h}
                guarded["the sum"] = (h_out[rows:], None)
            y = 0
            if copy is not None:
                y_out = torch.full((rows + GUARD_ROWS, hidden), float("nan"), dtype=copy, device=device)
                got["y"] = y_out[:rows]
                y = got["y"].data_ptr()
                guarded["Y"] = (y_out[rows:], None)
            if both_layouts:
                linear_out = torch.full((sf_numel(rows, hidden, block, "linear") + guard,), 0x5A, dtype=torch.uint8, device=device)
                got["sf_linear"] = linear_out[:-guard]
                added["sf_linear"] = got["sf_linear"].data_ptr()
                guarded["the linear scales"] = (linear_out[-guard:], 0x5A)
            compiled.execute(
                x.data_ptr(), w.data_ptr(), y, rstd.data_ptr(), rows, hidden, hidden, EPS, grid, stream.cuda_stream,
                q=q.data_ptr(), q_ld=hidden, scale=scale, sf=sf.data_ptr(), **added,
            )  # fmt: skip
            assert_bitwise({"q": q, "sf": sf, "rstd": rstd, **got}, expected, f"{recipe} placement {knobs}, grid {grid}")
            for name, (past, fill) in guarded.items():
                untouched = (past == fill).all() if fill is not None else torch.isnan(past.float()).all()
                assert untouched, f"{recipe} placement {knobs}, grid {grid} wrote {name} past the last row"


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


#: The dtypes a zero-centered scale ``1 + w`` may be rounded to, by the class's dtype tag.
ZERO_CENTERED = {tag: dtype for dtype, tag in TAGS.items()}


def scale_operand(graph, x, w, zero_centered="", host_one=False, swap=False):
    """The rmsnorm scale of a test graph over X ``x`` and weight ``w``, and the bindings it takes: ``(scale, pack)``.

    The scale is the weight, or with ``zero_centered`` (a dtype tag) the virtual sum of the weight and a scalar 1 in
    that dtype, the 1 (named ``one``) a ``RUNTIME_PARAM`` scalar or, with ``host_one``, a host FP32 tensor bound at
    execute; ``swap`` adds them in the order ``1 + w``."""
    view = w.view(*([1] * (x.dim() - 1)), -1)
    wt = graph.tensor(name="scale", dim=view.size(), stride=view.stride(), data_type=w.dtype)
    pack = {wt: view}
    if not zero_centered:
        return wt, pack
    ones = [1] * x.dim()
    if host_one:
        one_cpu = torch.ones(ones, dtype=torch.float32)
        one = graph.tensor_like(one_cpu, name="one")
        pack[one] = one_cpu
    else:
        one = graph.tensor_scalar(1.0, cudnn.scalar_type.RUNTIME_PARAM, name="one").set_dim(ones).set_stride(ones).set_data_type(cudnn.data_type.FLOAT)
    gamma = graph.add(a=one, b=wt, name="zero_centered") if swap else graph.add(a=wt, b=one, name="zero_centered")
    gamma.set_data_type(ZERO_CENTERED[zero_centered]).set_dim(list(view.size())).set_stride(list(view.stride()))
    return gamma, pack


def zero_centered_weight(w, zero_centered):
    """The FP32 weight of the class without a zero-centered scale whose bits a class with one computes: ``w`` widened,
    or ``rd(add.rn(w, 1))`` with ``rd`` the rounding to ``zero_centered`` widened back (``_spec``)."""
    if not zero_centered:
        return w.float()
    return (w.float() + 1.0).to(ZERO_CENTERED[zero_centered]).float()


def build(x, w, *, training=False, out_dtype=None, note=True, eps=EPS, override=False, y_strides=None, pdl=False, zero_centered="", host_one=False):
    """A built graph and ``run(rows=None) -> {"y", ["rstd"]}`` over freshly allocated outputs: Y packed, or at
    ``y_strides`` (any rank) when given, and a packed inverse RMS.

    With ``override`` the graph is built for ``x`` and ``run(rows)`` normalizes the leading ``rows`` entries of the
    first axis of ``x`` (rows of a 2-D ``x``, tokens of a ``[tokens, heads, hidden]`` view) through execute-time shape
    overrides of X, Y and the inverse RMS. ``pdl`` sets the rmsnorm node's ``enable_pdl``. ``zero_centered`` and
    ``host_one`` make the scale ``1 + w`` (:func:`scale_operand`).
    """
    graph = cudnn.pygraph(
        intermediate_data_type=cudnn.data_type.FLOAT,
        compute_data_type=cudnn.data_type.FLOAT,
        is_override_shape_enabled=override,
    )
    xt = graph.tensor(name="X", dim=x.size(), stride=x.stride(), data_type=x.dtype)
    wt, w_pack = scale_operand(graph, x, w, zero_centered, host_one)
    eps_cpu = torch.full((1,) * x.dim(), eps, dtype=torch.float32)
    et = graph.tensor_like(eps_cpu, name="epsilon")
    phase = cudnn.norm_forward_phase.TRAINING if training else cudnn.norm_forward_phase.INFERENCE
    y, inv = graph.rmsnorm(name="rmsnorm", norm_forward_phase=phase, input=xt, scale=wt, bias=None, epsilon=et, enable_pdl=pdl)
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
        pack = {xt: x if rows is None else x[:rows], **w_pack, et: eps_cpu, y: out["y"]}
        if inv is not None:
            out["rstd"] = torch.full(stats, float("nan"), dtype=torch.float32, device=x.device)
            pack[inv] = out["rstd"]
        graph.execute(pack, torch.empty(graph.get_workspace_size(), dtype=torch.uint8, device=x.device), **overrides)
        return out

    return graph, run


def add_rounded(x, residual):
    """The class's sum of two rows: ``add.rn`` in FP32, rounded to the input dtype."""
    return add_fp32(x, residual).to(x.dtype)


def add_fp32(x, residual):
    """The FP32 sum of two rows, ``add.rn``: what a class with an FP32 sum normalizes."""
    total = add_rn(x.float().cpu().numpy(), residual.float().cpu().numpy())
    return torch.from_numpy(total).reshape(x.shape).to(x.device)


def norm_input(x, residual, fp32_sum=False):
    """The rows a class normalizes: ``x``, the sum with ``residual`` rounded to its dtype, or with ``fp32_sum`` the FP32
    sum."""
    if residual is None:
        return x
    return add_fp32(x, residual) if fp32_sum else add_rounded(x, residual)


def residual_sum(graph, xt, x, residual, fp32_sum=False):
    """The residual add of a test graph over X ``xt``: ``(residual tensor, the norm's input, the stored sum)``. The sum
    is a graph output of X's dtype, or with ``fp32_sum`` virtual (FP32) and stored by an identity of it."""
    rt = graph.tensor(name="residual", dim=residual.size(), stride=residual.stride(), data_type=residual.dtype)
    ht = graph.add(a=xt, b=rt, name="residual_add")
    if not fp32_sum:
        ht.set_output(True).set_data_type(x.dtype)
        return rt, ht, ht
    st = graph.identity(input=ht, name="residual_store")
    st.set_output(True).set_data_type(x.dtype)
    return rt, ht, st


def build_add(
    x,
    residual,
    w,
    *,
    training=False,
    out_dtype=None,
    note=True,
    eps=EPS,
    override=False,
    y_strides=None,
    pdl=False,
    fp32_sum=False,
    zero_centered="",
    host_one=False,
):
    """A built residual-add graph, ``h = x + residual`` then ``rmsnorm(h)``, and ``run(rows=None, in_place=False) ->
    {"sum", "y", ["rstd"]}`` over freshly allocated outputs: the sum packed, Y packed or at ``y_strides``.

    ``in_place`` binds the sum to a copy of the residual and Y to a copy of X, so that each overwrites an input. With ``override`` the graph is built for ``x`` and ``run(rows)`` takes the leading ``rows`` rows through
    execute-time shape overrides of every row operand and the inverse RMS. ``pdl``, ``zero_centered`` and ``host_one`` as
    in :func:`build`. With ``fp32_sum`` the norm reads the FP32 sum, which an identity stores (see :func:`residual_sum`).
    """
    graph = cudnn.pygraph(
        intermediate_data_type=cudnn.data_type.FLOAT,
        compute_data_type=cudnn.data_type.FLOAT,
        is_override_shape_enabled=override,
    )
    xt = graph.tensor(name="X", dim=x.size(), stride=x.stride(), data_type=x.dtype)
    rt, ht, st = residual_sum(graph, xt, x, residual, fp32_sum)
    wt, w_pack = scale_operand(graph, x, w, zero_centered, host_one)
    eps_cpu = torch.full((1,) * x.dim(), eps, dtype=torch.float32)
    et = graph.tensor_like(eps_cpu, name="epsilon")
    phase = cudnn.norm_forward_phase.TRAINING if training else cudnn.norm_forward_phase.INFERENCE
    y, inv = graph.rmsnorm(name="rmsnorm", norm_forward_phase=phase, input=ht, scale=wt, bias=None, epsilon=et, enable_pdl=pdl)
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
            ports = [xt, rt, st, y] + ([inv] if inv is not None else [])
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
        pack = {xt: xs, rt: rs, st: out["sum"], **w_pack, et: eps_cpu, y: out["y"]}
        if inv is not None:
            out["rstd"] = torch.full(stats, float("nan"), dtype=torch.float32, device=x.device)
            pack[inv] = out["rstd"]
        graph.execute(pack, torch.empty(graph.get_workspace_size(), dtype=torch.uint8, device=x.device), **overrides)
        return out

    return graph, run


FP8 = {"e4m3": torch.float8_e4m3fn, "e5m2": torch.float8_e5m2}


def fp8_buffer(shape, fmt, device, strides=None):
    """An FP8 buffer of ``shape`` (at ``strides``) filled with NaN codes, so that bytes the kernel skips stand out."""
    strides = list(strides) if strides is not None else _packed(shape)
    raw = torch.empty_strided(tuple(shape), strides, dtype=torch.uint8, device=device)
    return raw.fill_(0x7F).view(FP8[fmt])


def build_quant(
    x,
    w,
    *,
    fmt="e4m3",
    op="mul",
    leaf=torch.float32,
    y_output=False,
    residual=None,
    training=False,
    note=True,
    eps=EPS,
    override=False,
    q_strides=None,
    pdl=False,
    fp32_sum=False,
    y_copy=None,
    zero_centered="",
    host_one=False,
):
    """A built graph that quantizes Y per tensor to FP8, and ``run(rows=None, scale_value=0.37) -> {"q", ["y"], ["sum"],
    ["rstd"]}`` over freshly allocated outputs, with the scale bound to a one-element tensor of ``scale_value``.

    ``op`` (``"mul"``, ``"div"``, or ``"mul_rcp"``: a mul by the ``reciprocal`` of the scale) applies a one-element FP32
    scale to Y, declared in ``leaf`` (virtual, or also an output with ``y_output``; with ``y_copy``, a dtype, stored as
    the output ``"y"`` of a pointwise identity of the virtual Y), and the op's output Q is FP8 ``fmt``; with ``op=None``
    Y itself is declared FP8. With ``residual`` the norm reads ``x + residual``, written out as the sum (``fp32_sum`` as
    in :func:`build_add`). Q is packed or at ``q_strides``. With ``override`` the graph is built for ``x`` and
    ``run(rows)`` takes the leading ``rows`` entries of its first axis through execute-time shape overrides of every row
    operand and the inverse RMS. ``pdl``, ``zero_centered`` and ``host_one`` as in :func:`build`.
    """
    graph = cudnn.pygraph(
        intermediate_data_type=cudnn.data_type.FLOAT,
        compute_data_type=cudnn.data_type.FLOAT,
        is_override_shape_enabled=override,
    )
    xt = graph.tensor(name="X", dim=x.size(), stride=x.stride(), data_type=x.dtype)
    rt = st_sum = None
    norm_in = xt
    if residual is not None:
        rt, norm_in, st_sum = residual_sum(graph, xt, x, residual, fp32_sum)
    wt, w_pack = scale_operand(graph, x, w, zero_centered, host_one)
    eps_cpu = torch.full((1,) * x.dim(), eps, dtype=torch.float32)
    et = graph.tensor_like(eps_cpu, name="epsilon")
    phase = cudnn.norm_forward_phase.TRAINING if training else cudnn.norm_forward_phase.INFERENCE
    y, inv = graph.rmsnorm(name="rmsnorm", norm_forward_phase=phase, input=norm_in, scale=wt, bias=None, epsilon=et, enable_pdl=pdl)
    st = stored = None
    if op is None:
        q = y
    else:
        y.set_data_type(leaf)
        if y_output:
            y.set_output(True).set_dim(list(x.shape)).set_stride(_packed(x.shape))
            stored = y
        if y_copy is not None:
            stored = graph.identity(input=y, name="y_copy")
            stored.set_output(True).set_data_type(y_copy).set_dim(list(x.shape)).set_stride(_packed(x.shape))
        st = graph.tensor(name="qscale", dim=[1] * x.dim(), stride=[1] * x.dim(), data_type=torch.float32)
        if op == "mul_rcp":
            q = graph.mul(a=y, b=graph.reciprocal(input=st, name="qscale_rcp"), name="quantize")
        else:
            q = getattr(graph, op)(a=y, b=st, name="quantize")
    q_strides = list(q_strides) if q_strides is not None else None
    q.set_output(True).set_data_type(FP8[fmt]).set_dim(list(x.shape)).set_stride(q_strides or _packed(x.shape))
    stats_shape = (*x.shape[:-1], 1)
    if inv is not None:
        inv.set_output(True).set_data_type(torch.float32).set_dim(list(stats_shape)).set_stride(_packed(stats_shape))
    if note:
        graph.select_numeric_notes([cudnn.numerical_note.BATCH_INVARIANT])
    graph.build([cudnn.heur_mode.A])

    def run(rows=None, scale_value=0.37):
        n = x.shape[0] if rows is None else rows
        shape, stats = (n, *x.shape[1:]), (n, *stats_shape[1:])
        rows_of = [(xt, x[:n])]
        out = {"q": fp8_buffer(shape, fmt, x.device, q_strides)}
        if residual is not None:
            out["sum"] = torch.full(shape, float("nan"), dtype=x.dtype, device=x.device)
            rows_of += [(rt, residual[:n]), (st_sum, out["sum"])]
        if stored is not None:
            out["y"] = torch.full(shape, float("nan"), dtype=y_copy if y_copy is not None else leaf, device=x.device)
            rows_of.append((stored, out["y"]))
        rows_of.append((q, out["q"]))
        if inv is not None:
            out["rstd"] = torch.full(stats, float("nan"), dtype=torch.float32, device=x.device)
            rows_of.append((inv, out["rstd"]))
        pack = {t: buf for t, buf in rows_of}
        pack.update({**w_pack, et: eps_cpu})
        if st is not None:
            pack[st] = torch.full((1,) * x.dim(), scale_value, dtype=torch.float32, device=x.device)
        overrides = {}
        if rows is not None:
            overrides = dict(
                override_uids=[t.get_uid() for t, _ in rows_of],
                override_shapes=[list(buf.shape) for _, buf in rows_of],
                override_strides=[list(buf.stride()) for _, buf in rows_of],
            )
        graph.execute(pack, torch.empty(graph.get_workspace_size(), dtype=torch.uint8, device=x.device), **overrides)
        return out

    return graph, run


def quantize_tensor(leaves, fmt, op, scale_value):
    """The per-tensor FP8 recipe of the class over ``leaves`` (fp32 values of Y in its declared dtype):
    ``cvt.rn.satfinite(op(leaf, s))``. Saturation is a clamp to the largest finite value before the round-to-nearest-even
    conversion, which agrees with ``satfinite`` on every value but NaN."""
    v = leaves.float().cpu().numpy()
    if op == "mul":
        v = mul_rn(v, np.float32(scale_value))
    elif op == "mul_rcp":
        v = mul_rn(v, div_rn(np.float32(1.0), np.float32(scale_value)))
    elif op == "div":
        v = div_rn(v, np.float32(scale_value))
    top = torch.finfo(FP8[fmt]).max
    return torch.from_numpy(np.asarray(v, np.float32)).clamp(-top, top).to(FP8[fmt]).to(leaves.device)


def exact_quant(x, w, *, fmt="e4m3", op="mul", leaf=torch.float32, y_output=False, residual=None, scale_value=0.37, training=True, fp32_sum=False, y_copy=None):
    """What :func:`build_quant`'s ``run(scale_value=...)`` returns, from the exact model; the inverse RMS with ``training``;
    a copy of Y converted from ``leaf`` to ``y_copy``."""
    total = add_rounded(x, residual) if residual is not None else x
    y, rstd = exact(norm_input(x, residual, fp32_sum), w, out_dtype=torch.float32 if op is None else leaf, in_dtype=x.dtype)
    out = {"q": quantize_tensor(y, fmt, op, scale_value)}
    if training:
        out["rstd"] = rstd
    if residual is not None:
        out["sum"] = total
    if y_output and op is not None:
        out["y"] = y
    if y_copy is not None:
        out["y"] = y.cpu().to(y_copy).to(y.device)
    return out


#: The block-scaled recipes the engine serves: elements per scale, the code dtype and the scale dtype of the graph.
BLOCK_RECIPES = {
    "nvfp4": (16, cudnn.data_type.FP4_E2M1, cudnn.data_type.FP8_E4M3),
    "nvfp4_b32": (32, cudnn.data_type.FP4_E2M1, cudnn.data_type.FP8_E4M3),
    "mxfp4": (32, cudnn.data_type.FP4_E2M1, cudnn.data_type.FP8_E8M0),
    "mxfp8": (32, cudnn.data_type.FP8_E4M3, cudnn.data_type.FP8_E8M0),
    "fp8_1x128": (128, cudnn.data_type.FP8_E4M3, cudnn.data_type.FLOAT),
}
#: The scale layouts of each recipe; a graph takes the first unless told otherwise. ``"column"``: FP32 scales of block
#: ``b`` of row ``r`` at element ``b * round_up(rows, 4) + r`` (:func:`column_pitch`).
SCALE_LAYOUTS = {recipe: ("column", "linear") if sf == cudnn.data_type.FLOAT else ("128x4", "linear") for recipe, (_, _, sf) in BLOCK_RECIPES.items()}


def column_pitch(rows):
    """Elements between the columns of FP32 scales laid out by column."""
    from cudnn.norm.batch_invariant._spec import SCALE_COLUMN_ALIGN

    return -(-rows // SCALE_COLUMN_ALIGN) * SCALE_COLUMN_ALIGN


def nvfp4_chain(recipe):
    """Whether ``recipe`` (a key of ``BLOCK_RECIPES``) takes the NVFP4 chain: E4M3 scales under a global scale."""
    from cudnn.norm.batch_invariant._spec import NVFP4_RECIPES

    return recipe in NVFP4_RECIPES


def block_epilogue(recipe):
    """The class's quantization (``_spec.QuantEpilogue``) of the block-scaled graph of ``recipe``, a key of
    ``BLOCK_RECIPES``, with a virtual FP32 Y (the NVFP4 chain with the quantize's ``global_scale``)."""
    from cudnn.norm.batch_invariant._spec import FP8_1X128, QuantEpilogue

    if recipe == FP8_1X128:
        return QuantEpilogue(FP8_1X128, "e4m3", "", "fp32")
    fmt = "e2m1" if BLOCK_RECIPES[recipe][1] == cudnn.data_type.FP4_E2M1 else "e4m3"
    return QuantEpilogue(recipe if nvfp4_chain(recipe) else "mx", fmt, "gs" if nvfp4_chain(recipe) else "", "fp32")


def scale_buffer(rows, hidden, recipe, layout, device, guard=0):
    """A flat buffer for the scales of ``rows`` rows, and ``guard`` more entries past them, filled with ``0x5A`` bytes, so
    that padding the kernel must zero stands out: scale bytes (``uint8``), or FP32 scales viewed as ``float32``."""
    from cudnn.quantize.batch_invariant.layout import sf_numel

    block, _, sf_dtype = BLOCK_RECIPES[recipe]
    if sf_dtype != cudnn.data_type.FLOAT:
        return torch.full((sf_numel(rows, hidden, block, layout) + guard,), 0x5A, dtype=torch.uint8, device=device)
    count = hidden // block * (column_pitch(rows) if layout == "column" else rows)
    return torch.full((4 * (count + guard),), 0x5A, dtype=torch.uint8, device=device).view(torch.float32)


def scale_strides(lead, blocks, layout):
    """Strides of scales of dims ``[*lead, blocks]`` in ``layout``: packed by row, or by column (the flattened rows at
    unit stride, the blocks at :func:`column_pitch`)."""
    if layout != "column":
        return _packed([*lead, blocks])
    return [*_packed(lead), column_pitch(int(np.prod(lead)))]


def _layouts(layout):
    """The scale layouts of a block-scaled graph, in node order: ``layout``, or the two of a pair of quantizes."""
    return tuple(layout) if isinstance(layout, (tuple, list)) else (layout,)


def build_block_quant(
    x,
    w,
    *,
    recipe="nvfp4",
    global_scale=None,
    layout=None,
    leaf=torch.float32,
    y_output=False,
    residual=None,
    training=False,
    note=True,
    eps=EPS,
    override=False,
    pdl=False,
    fp32_sum=False,
    y_copy=None,
    zero_centered="",
    host_one=False,
):
    """A built graph that quantizes Y by ``block_scale_quantize`` along its last axis, and ``run(rows=None, gs=0.75) ->
    {"q", "sf", ["sf_linear"], ["y"], ["sum"], ["rstd"]}`` over freshly allocated outputs filled with ``0x5A`` (so that
    padding the kernel must zero stands out): Q as its raw bytes (``uint8``, two FP4 codes per byte), the scales flat
    (:func:`scale_buffer`), in ``layout``, a layout of ``SCALE_LAYOUTS[recipe]``, its first by default (``"128x4"`` or
    ``"linear"`` for scale bytes, ``"column"`` or ``"linear"`` for FP32 scales). With a pair of layouts, one ``"128x4"``, the graph quantizes Y
    twice, in that node order, the first quantize writing Q and the second's Q virtual: ``"sf"`` holds the 128x4 bytes
    and ``"sf_linear"`` the linear ones.

    ``recipe`` is a key of ``BLOCK_RECIPES``; with ``global_scale`` (by default, for the NVFP4 chain alone) every quantize
    takes one one-element FP32 ``global_scale`` bound to ``run``'s value. Y is declared ``leaf`` (virtual, or also an
    output with ``y_output``); with ``y_copy`` (a dtype) the virtual Y is also stored, as the output ``"y"`` of a
    pointwise identity in that dtype. ``residual``, ``training``, ``override``, ``pdl``, ``fp32_sum``, ``zero_centered``
    and ``host_one`` are as in :func:`build_quant`. ``run(rows, keep_sf=True)`` overrides every row operand but the scale bytes
    (``keep_sf="linear"``: but the linear ones); ``run(in_place=True)`` binds the sum over a copy of the residual and a
    stored Y of X's dtype over a copy of X, ``run(in_place="sum")`` the sum alone.
    """
    block, code_dtype, sf_dtype = BLOCK_RECIPES[recipe]
    global_scale = nvfp4_chain(recipe) if global_scale is None else global_scale
    layouts = _layouts(layout or SCALE_LAYOUTS[recipe][0])
    graph = cudnn.pygraph(
        intermediate_data_type=cudnn.data_type.FLOAT,
        compute_data_type=cudnn.data_type.FLOAT,
        is_override_shape_enabled=override,
    )
    xt = graph.tensor(name="X", dim=x.size(), stride=x.stride(), data_type=x.dtype)
    rt = st_sum = None
    norm_in = xt
    if residual is not None:
        rt, norm_in, st_sum = residual_sum(graph, xt, x, residual, fp32_sum)
    wt, w_pack = scale_operand(graph, x, w, zero_centered, host_one)
    eps_cpu = torch.full((1,) * x.dim(), eps, dtype=torch.float32)
    et = graph.tensor_like(eps_cpu, name="epsilon")
    phase = cudnn.norm_forward_phase.TRAINING if training else cudnn.norm_forward_phase.INFERENCE
    y, inv = graph.rmsnorm(name="rmsnorm", norm_forward_phase=phase, input=norm_in, scale=wt, bias=None, epsilon=et, enable_pdl=pdl)
    y.set_data_type(leaf)
    if y_output:
        y.set_output(True).set_dim(list(x.shape)).set_stride(_packed(x.shape))
    stored = y if y_output else None
    if y_copy is not None:
        stored = graph.identity(input=y, name="y_copy")
        stored.set_output(True).set_data_type(y_copy).set_dim(list(x.shape)).set_stride(_packed(x.shape))
    gt = None
    if global_scale:
        gt = graph.tensor(name="global_scale", dim=[1] * x.dim(), stride=[1] * x.dim(), data_type=torch.float32)
    q, scales = None, {}
    for i, sf_layout in enumerate(layouts):
        q_i, sf = graph.block_scale_quantize(y, block_size=block, global_scale=gt, name=f"quantize{i}")
        q_i.set_data_type(code_dtype)
        if i == 0:
            q = q_i.set_output(True).set_dim(list(x.shape)).set_stride(_packed(x.shape))
        sf.set_output(True).set_data_type(sf_dtype)
        if sf_layout == "128x4":
            sf.set_reordering_type(cudnn.tensor_reordering.F8_128x4)
        elif sf_layout == "column":
            sf.set_dim([*x.shape[:-1], x.shape[-1] // block]).set_stride(scale_strides(x.shape[:-1], x.shape[-1] // block, sf_layout))
        scales[sf_layout] = sf
    stats_shape = (*x.shape[:-1], 1)
    if inv is not None:
        inv.set_output(True).set_data_type(torch.float32).set_dim(list(stats_shape)).set_stride(_packed(stats_shape))
    if note:
        graph.select_numeric_notes([cudnn.numerical_note.BATCH_INVARIANT])
    graph.build([cudnn.heur_mode.A])
    hidden = x.shape[-1]
    code_bytes = hidden // 2 if code_dtype == cudnn.data_type.FP4_E2M1 else hidden
    #: Output names of the scale bytes of each layout.
    sf_names = {layouts[0]: "sf"} if len(layouts) == 1 else {"128x4": "sf", "linear": "sf_linear"}

    def run(rows=None, gs=0.75, keep_sf=False, in_place=False):
        n = x.shape[0] if rows is None else rows
        shape, stats = (n, *x.shape[1:]), (n, *stats_shape[1:])
        lead = shape[:-1]
        tokens = int(np.prod(lead))
        xs, rs = x[:n], residual[:n] if residual is not None else None
        if in_place:
            # Copies at the declared strides: the sum over the residual and a stored Y over X are then the same rows.
            xs, rs = (None if t is None else torch.empty_strided(t.size(), t.stride(), dtype=t.dtype, device=t.device).copy_(t) for t in (xs, rs))
        out = {"q": torch.full((*lead, code_bytes), 0x5A, dtype=torch.uint8, device=x.device)}
        for sf_layout, name in sf_names.items():
            out[name] = scale_buffer(tokens, hidden, recipe, sf_layout, x.device)
        rows_of = [(xt, xs, shape, _packed(shape))]
        if residual is not None:
            out["sum"] = rs if in_place else torch.full(shape, float("nan"), dtype=x.dtype, device=x.device)
            rows_of += [(rt, rs, shape, _packed(shape)), (st_sum, out["sum"], shape, _packed(shape))]
        if stored is not None:
            y_dtype = y_copy if y_copy is not None else leaf
            out["y"] = xs if in_place is True and y_dtype == x.dtype else torch.full(shape, float("nan"), dtype=y_dtype, device=x.device)
            rows_of.append((stored, out["y"], shape, _packed(shape)))
        rows_of.append((q, out["q"], shape, _packed(shape)))
        sf_dims = (*lead, hidden // block)
        rows_of += [(scales[sf_layout], out[name], sf_dims, scale_strides(lead, hidden // block, sf_layout)) for sf_layout, name in sf_names.items()]
        if inv is not None:
            out["rstd"] = torch.full(stats, float("nan"), dtype=torch.float32, device=x.device)
            rows_of.append((inv, out["rstd"], stats, _packed(stats)))
        pack = {t: buf for t, buf, _, _ in rows_of}
        pack.update({**w_pack, et: eps_cpu})
        if gt is not None:
            pack[gt] = torch.full((1,) * x.dim(), gs, dtype=torch.float32, device=x.device)
        overrides = {}
        if rows is not None:
            # With keep_sf the scales (of that layout) keep their declared rows while the other row operands take ``rows``.
            kept = [sf for sf_layout, sf in scales.items() if keep_sf is True or keep_sf == sf_layout]
            changed = [(t, dims, strides) for t, _, dims, strides in rows_of if not any(t is sf for sf in kept)]
            overrides = dict(
                override_uids=[t.get_uid() for t, _, _ in changed],
                override_shapes=[list(dims) for _, dims, _ in changed],
                override_strides=[list(strides) for _, _, strides in changed],
            )
        graph.execute(pack, torch.empty(graph.get_workspace_size(), dtype=torch.uint8, device=x.device), **overrides)
        return out

    return graph, run


def nvfp4_blocks(leaves, block, gs=1.0):
    """The NVFP4 chain of ``nvfp4_spec`` over blocks of ``block`` elements of ``leaves`` (Y in its declared dtype), with
    every FP32 operation correctly rounded: ``{"q": codes packed two per byte, element 2k low, "sf": linear E4M3 scale
    bytes}``, as raw bytes on the device of ``leaves``.

    ``sf = cvt.rn.satfinite.e4m3(amax * (gs * rn(1/6)))``, ``inv = fmin(1 / (sf * (1 / gs)), FLT_MAX)``,
    ``q = cvt.rn.satfinite.e2m1(leaf * inv)``: the conversion to E2M1 rounds to the nearest code, ties to the even one,
    saturates at 6 and keeps the sign of zero."""
    hidden = leaves.shape[-1]
    v = leaves.float().cpu().numpy().reshape(-1, hidden // block, block)
    one, gs32 = np.float32(1.0), np.float32(gs)
    amax = np.abs(v).max(-1)
    sf = torch.from_numpy(mul_rn(amax, mul_rn(gs32, np.float32(1.0 / 6.0)))).clamp(max=448.0).to(torch.float8_e4m3fn)
    inv = np.minimum(div_rn(one, mul_rn(sf.float().numpy(), div_rn(one, gs32))), np.finfo(np.float32).max)
    scaled = mul_rn(v, inv[..., None]).reshape(v.shape[0], -1)
    a = np.abs(scaled)
    # The E2M1 magnitudes 0, 0.5, 1, 1.5, 2, 3, 4, 6: each midpoint goes to the even code of its two neighbours.
    code = np.select([a <= 0.25, a < 0.75, a <= 1.25, a < 1.75, a <= 2.5, a < 3.5, a <= 5.0], [0, 1, 2, 3, 4, 5, 6], 7).astype(np.uint8)
    code |= np.signbit(scaled).astype(np.uint8) << 3
    q = torch.from_numpy(code[:, 0::2] | (code[:, 1::2] << 4))
    return {"q": q.reshape(*leaves.shape[:-1], -1).to(leaves.device), "sf": sf.view(torch.uint8).reshape(-1).to(leaves.device)}


def quantize_blocks(leaves, recipe, layout, gs=0.75, global_scale=True):
    """The block-scaled recipe of the class over ``leaves`` (Y in its declared dtype): ``{"q", "sf"}`` as raw bytes, by
    the standalone batch-invariant quantizers (``cudnn.ops``), whose classes the fused kernel computes, and for NVFP4
    over blocks of 32, which no standalone quantizer computes, by :func:`nvfp4_blocks`. The 1x128 FP8 recipe has no
    standalone quantizer either; it takes the exact model :func:`quantize_fp8_1x128`.

    The quantizers take rows of at most 128 KiB; a block's bytes depend on its elements alone, so a wider row is
    quantized in column slices of whole blocks, whose linear scale bytes are then laid out in ``layout``."""
    from cudnn.quantize.batch_invariant.layout import swizzle_sf

    if BLOCK_RECIPES[recipe][2] == cudnn.data_type.FLOAT:
        return quantize_fp8_1x128(leaves, layout)

    def quantize(part, part_layout):
        if recipe == "nvfp4":
            q, sf = cudnn.ops.nvfp4_quantize_forward(part, gs if global_scale else 1.0, sf_layout=part_layout)
        elif recipe == "mxfp4":
            q, sf = cudnn.ops.mxfp4_quantize_forward(part, sf_layout=part_layout)
        else:
            q, sf = cudnn.ops.mxfp8_quantize_forward(part, sf_layout=part_layout)
        return q.view(torch.uint8).reshape(part.shape[0], -1), sf.reshape(-1)

    block = BLOCK_RECIPES[recipe][0]
    hidden = leaves.shape[-1]
    rows = leaves.reshape(-1, hidden)
    if recipe == "nvfp4_b32":
        out = nvfp4_blocks(rows, block, gs if global_scale else 1.0)
        sf = out["sf"] if layout == "linear" else swizzle_sf(out["sf"].view(rows.shape[0], -1), rows.shape[0], hidden, block, layout)
        return {"q": out["q"].reshape(*leaves.shape[:-1], -1), "sf": sf}
    width = 131072 // leaves.element_size()
    if hidden <= width:
        q, sf = quantize(rows, layout)
        return {"q": q.reshape(*leaves.shape[:-1], -1), "sf": sf}
    codes, scales = [], []
    for start in range(0, hidden, width):
        q, sf = quantize(rows[:, start : start + width].contiguous(), "linear")
        codes.append(q)
        scales.append(sf.view(rows.shape[0], -1))
    sf_rows = torch.cat(scales, dim=1)
    sf = sf_rows.reshape(-1) if layout == "linear" else swizzle_sf(sf_rows, rows.shape[0], hidden, block, layout)
    return {"q": torch.cat(codes, dim=1).reshape(*leaves.shape[:-1], -1), "sf": sf}


def exact_block_quant(
    x,
    w,
    *,
    recipe="nvfp4",
    global_scale=None,
    layout=None,
    leaf=torch.float32,
    y_output=False,
    residual=None,
    gs=0.75,
    training=True,
    fp32_sum=False,
    y_copy=None,
):
    """What :func:`build_block_quant`'s ``run(gs=...)`` returns: the exact model of the norm, quantized by
    :func:`quantize_blocks` (in each layout of a pair); the inverse RMS with ``training``; a copy of Y converted from
    ``leaf`` to ``y_copy``."""
    global_scale = nvfp4_chain(recipe) if global_scale is None else global_scale
    total = add_rounded(x, residual) if residual is not None else x
    y, rstd = exact(norm_input(x, residual, fp32_sum), w, out_dtype=leaf, in_dtype=x.dtype)
    layouts = _layouts(layout or SCALE_LAYOUTS[recipe][0])
    out = quantize_blocks(y, recipe, layouts[0], gs, global_scale)
    if len(layouts) == 2:
        # The codes of either layout, the scale bytes of each.
        out["sf"] = quantize_blocks(y, recipe, "128x4", gs, global_scale)["sf"]
        out["sf_linear"] = quantize_blocks(y, recipe, "linear", gs, global_scale)["sf"]
    if training:
        out["rstd"] = rstd
    if residual is not None:
        out["sum"] = total
    if y_output:
        out["y"] = y
    if y_copy is not None:
        out["y"] = y.cpu().to(y_copy).to(y.device)
    return out


def exact(x, w, out_dtype=None, eps=EPS, in_dtype=None):
    """The class's exact result: ``y`` rounded to the output dtype and fp32 ``rstd``, both on the input's device. The
    class is that of ``in_dtype`` rows (default ``x``'s dtype), so ``x`` may hold the FP32 sum of rows of that dtype."""
    hidden = x.shape[-1]
    in_dtype = in_dtype or x.dtype
    cls = class_for(hidden, TAGS[in_dtype])
    y, rstd = reference(cls, x.reshape(-1, hidden).float().cpu().numpy(), w.float().cpu().numpy(), eps)
    out_dtype = out_dtype or in_dtype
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
    with np.errstate(over="ignore", invalid="ignore"):  # a product beyond FP32 rounds to infinity, and inf * 0 is NaN, as mul.rn gives
        return _f32(np.asarray(a, np.float64) * np.asarray(b, np.float64))


def div_rn(a, b) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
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


class _ExactF32:
    """The exact CPU backend of the 1x128 recipe's spec functions (``_spec.fp8_1x128_floor`` and the rest), elementwise over
    float32 arrays: the correctly rounded ``div`` and ``mul`` of the model above and ``max.f32``, which returns the other
    operand of a NaN."""

    const = staticmethod(np.float32)
    div = staticmethod(div_rn)
    mul = staticmethod(mul_rn)
    fmaxc = staticmethod(np.fmax)


def e4m3_codes(values):
    """``cvt.rn.satfinite.e4m3`` of float32 ``values`` as code bytes: round to nearest even, saturate beyond 448 (an
    infinity included), and the NaN code 0x7F for a NaN."""
    v = torch.from_numpy(np.asarray(values, np.float32))
    codes = v.clamp(-448.0, 448.0).to(torch.float8_e4m3fn).view(torch.uint8)
    return torch.where(torch.isnan(v), torch.tensor(0x7F, dtype=torch.uint8), codes)


def quantize_fp8_1x128(leaves, layout):
    """The 1x128 FP8 recipe over ``leaves`` (Y in its declared dtype), by the spec's functions on the exact CPU backend:
    ``{"q", "sf"}``, the E4M3 code bytes and the flat FP32 scales in ``layout`` (``"column"``, padding zero, or
    ``"linear"``). A block's maximum skips NaN, as ``max.f32`` does."""
    from cudnn.norm.batch_invariant._spec import fp8_1x128_floor, fp8_1x128_inv, fp8_1x128_quant_pre, fp8_1x128_scale

    hidden = leaves.shape[-1]
    rows = leaves.reshape(-1, hidden).float().cpu().numpy()
    blocks = rows.reshape(rows.shape[0], hidden // 128, 128)
    with np.errstate(invalid="ignore"):
        amax = np.fmax.reduce(np.abs(blocks), axis=-1)  # NaN where every element is NaN
    a = fp8_1x128_floor(_ExactF32, amax)
    scale, inv = fp8_1x128_scale(_ExactF32, a), fp8_1x128_inv(_ExactF32, a)
    codes = e4m3_codes(fp8_1x128_quant_pre(_ExactF32, blocks, inv[..., None]).reshape(rows.shape))
    scale = torch.from_numpy(np.asarray(scale, np.float32))
    if layout == "column":
        pitch = column_pitch(rows.shape[0])
        sf = torch.zeros((hidden // 128, pitch), dtype=torch.float32)
        sf[:, : rows.shape[0]] = scale.t()
    else:
        sf = scale
    return {"q": codes.reshape(*leaves.shape[:-1], hidden).to(leaves.device), "sf": sf.reshape(-1).to(leaves.device)}
