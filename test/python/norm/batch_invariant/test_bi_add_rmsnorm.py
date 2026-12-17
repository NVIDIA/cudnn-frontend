# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Residual add + RMSNorm under the BATCH_INVARIANT note, beyond the shared determinism harness.

The graph is ``h = x + residual`` (written out) then ``rmsnorm(h)``. Its sum is ``add.rn`` rounded to the input dtype,
and its Y and inverse RMS are those of the RMSNorm class over the written sum. With the sum virtual in FP32 and stored by
a pointwise identity, the norm reads the FP32 sum instead (``residual="fp32"`` in the helpers).
``test_bi_rmsnorm_determinism.py`` runs the model, replay, batch-invariance, override and golden checks for every
graph; this file covers what only the add has: equality with the unfused graphs, outputs written in place, the
placements that stage two rows, strided and per-head operands, and the graphs the engine declines.
"""

import pytest
import torch

import cudnn
from bi_rmsnorm_utils import (
    CLUSTER_CLASSES,
    EPS,
    adversarial,
    add_fp32,
    add_rounded,
    assert_placements,
    build,
    build_add,
    cluster_placements,
    exact,
    qk_view,
    row_group_placements,
    staging_placements,
    weight,
)
from determinism_utils import assert_bitwise

pytestmark = pytest.mark.L0

ROWS = 135


def _inputs(rows, hidden, dtype, w_dtype, seed, device):
    return adversarial(rows, hidden, dtype, seed, device), adversarial(rows, hidden, dtype, seed + 1, device), weight(hidden, w_dtype, seed + 2, device)


def _expected(x, r, w):
    total = add_rounded(x, r)
    y, rstd = exact(total, w)
    return {"sum": total, "y": y, "rstd": rstd}


def _no_workspace(device):
    return torch.empty(0, dtype=torch.uint8, device=device)


@pytest.mark.parametrize(
    "in_dtype,w_dtype,hidden",
    [pytest.param(torch.bfloat16, torch.bfloat16, 4096, id="bf16-h4096"), pytest.param(torch.float32, torch.float32, 2049, id="fp32-h2049-4byte-granules")],
)
def test_matches_add_then_rmsnorm(bi_device, in_dtype, w_dtype, hidden):
    """The fused graph computes the bytes of ``torch.add`` followed by the batch-invariant RMSNorm graph over its sum."""
    x, r, w = _inputs(ROWS, hidden, in_dtype, w_dtype, 21, bi_device)
    fused = build_add(x, r, w, training=True)[1]()
    total = x + r
    unfused = build(total, w, training=True)[1]()
    assert_bitwise(fused, {"sum": total, **unfused}, "fused vs add then RMSNorm")


def test_the_two_sums_are_two_classes(bi_device):
    """Over BF16 rows the graph that keeps the sum virtual in FP32 (stored by an identity) normalizes the FP32 sum: its
    Y and inverse RMS are the exact model's over that sum and its stored sum is ``torch.add``'s, while its inverse RMS
    differs from that of the graph whose sum is an output, which normalizes the rounded sum."""
    x, r, w = _inputs(ROWS, 4096, torch.bfloat16, torch.bfloat16, 22, bi_device)
    fp32 = build_add(x, r, w, training=True, fp32_sum=True)[1]()
    y, rstd = exact(add_fp32(x, r), w, in_dtype=x.dtype)
    assert_bitwise(fp32, {"sum": x + r, "y": y, "rstd": rstd}, "FP32 sum vs the exact model")
    rounded = build_add(x, r, w, training=True)[1]()
    assert not torch.equal(fp32["rstd"], rounded["rstd"]), "the FP32 and the rounded sum give one inverse RMS"


@pytest.mark.parametrize(
    "in_dtype,hidden,fp32_sum",
    [
        pytest.param(torch.bfloat16, 4096, False, id="bf16-h4096"),
        pytest.param(torch.float16, 4097, False, id="fp16-h4097-2byte-granules"),
        pytest.param(torch.float32, 2048, False, id="fp32-h2048"),
        pytest.param(torch.bfloat16, 131072, False, id="bf16-h131072-cluster"),
        pytest.param(torch.bfloat16, 4096, True, id="fp32-sum-bf16-h4096"),
        pytest.param(torch.bfloat16, 131072, True, id="fp32-sum-bf16-h131072-cluster"),
    ],
)
def test_in_place(bi_device, in_dtype, hidden, fp32_sum):
    """The sum written over the residual and Y over X give the bytes of fresh outputs."""
    x, r, w = _inputs(ROWS, hidden, in_dtype, in_dtype, 51, bi_device)
    run = build_add(x, r, w, training=True, fp32_sum=fp32_sum)[1]
    assert_bitwise(run(in_place=True), run(), "in place vs out of place")


def test_in_place_swapped(bi_device):
    """The other in-place bindings, the sum over X and Y over the residual, give the bytes of fresh outputs."""
    hidden = 4096
    x, r, w = _inputs(ROWS, hidden, torch.bfloat16, torch.bfloat16, 55, bi_device)
    graph, run = build_add(x, r, w, training=True)
    add, norm = graph.nodes
    inv = next(t for port, t in norm.outputs.items() if port != "Y")
    xs, rs, rstd = x.clone(), r.clone(), torch.full((ROWS, 1), float("nan"), dtype=torch.float32, device=bi_device)
    pack = {add.inputs["IN_0"]: xs, add.inputs["IN_1"]: rs, add.outputs["OUT_0"]: xs, norm.outputs["Y"]: rs, inv: rstd}
    pack.update({norm.inputs["scale"]: w.view(1, -1), norm.inputs["epsilon"]: torch.full((1, 1), EPS)})
    graph.execute(pack, _no_workspace(bi_device))
    assert_bitwise({"sum": xs, "y": rs, "rstd": rstd}, run(), "sum over X and Y over the residual vs out of place")


def test_rmsnorm_in_place(bi_device):
    """Without the add, Y may overwrite X in place."""
    x = adversarial(ROWS, 4096, torch.bfloat16, 61, bi_device)
    w = weight(4096, torch.bfloat16, 62, bi_device)
    graph, run = build(x, w)
    (node,) = graph.nodes
    inout = x.clone()
    pack = {node.inputs["input"]: inout, node.outputs["Y"]: inout, node.inputs["scale"]: w.view(1, -1), node.inputs["epsilon"]: torch.full((1, 1), EPS)}
    graph.execute(pack, _no_workspace(bi_device))
    assert_bitwise({"y": inout}, run(), "in place vs out of place")


@pytest.mark.parametrize(
    "case",
    ["sum-shifted-over-residual", "y-over-x-other-element-size", "y-over-x-other-strides", "sum-over-y", "y-over-scale", "rstd-over-x"],
)
def test_rejected_overlaps(bi_device, case):
    """An output overlaps an input only as the same rows in place, and never another output or the scale."""
    hidden, rows = 1024, 8
    x, r, w = _inputs(rows, hidden, torch.bfloat16, torch.bfloat16, 71, bi_device)
    out_dtype = torch.float32 if case == "y-over-x-other-element-size" else None
    if case == "y-over-x-other-strides":
        # X sliced from wider rows; Y, declared packed, starts at the first byte of X.
        wide = torch.empty(rows, hidden + 512, dtype=x.dtype, device=bi_device)
        x = wide[:, :hidden].copy_(x)
    graph, _ = build_add(x, r, w, training=True, out_dtype=out_dtype, y_strides=(hidden, 1))
    add, norm = graph.nodes
    xt, rt = add.inputs["IN_0"], add.inputs["IN_1"]
    ht, yt = add.outputs["OUT_0"], norm.outputs["Y"]
    it = next(t for port, t in norm.outputs.items() if port != "Y")
    scale, eps = norm.inputs["scale"], norm.inputs["epsilon"]
    total, y = torch.empty_like(x), torch.empty(rows, hidden, dtype=out_dtype or x.dtype, device=bi_device)
    rstd = torch.empty(rows, 1, dtype=torch.float32, device=bi_device)
    w = w.view(1, -1)
    if case == "sum-shifted-over-residual":
        wide = torch.cat([r, r[:1]])
        r, total = wide[:rows], wide[1:]
    elif case == "y-over-x-other-element-size":
        wide = torch.empty(rows, hidden, dtype=torch.float32, device=bi_device)
        x = wide.view(torch.bfloat16)[:, :hidden].copy_(x)
        y = wide
    elif case == "y-over-x-other-strides":
        y = wide.view(-1)[: rows * hidden].view(rows, hidden)
    elif case == "sum-over-y":
        y = total
    elif case == "y-over-scale":
        w = y.view(-1)[:hidden].copy_(w.view(-1)).view(1, -1)
    else:
        rstd = x.view(-1).view(torch.float32)[:rows].view(rows, 1)
    with pytest.raises(ValueError, match="overlap|disjoint"):
        graph.execute({xt: x, rt: r, ht: total, yt: y, it: rstd, scale: w, eps: torch.full((1, 1), EPS)}, _no_workspace(bi_device))


@pytest.mark.parametrize(
    "hidden, dtype, residual",
    [
        pytest.param(4096, torch.bfloat16, True, id="bf16-h4096"),
        pytest.param(128, torch.bfloat16, True, id="bf16-h128-subwarp"),
        pytest.param(100, torch.bfloat16, True, id="bf16-h100-8byte-granules"),
        pytest.param(1002, torch.bfloat16, True, id="bf16-h1002-4byte-granules"),
        pytest.param(4097, torch.bfloat16, True, id="bf16-h4097-2byte-granules"),
        pytest.param(2049, torch.float32, True, id="fp32-h2049"),
        pytest.param(4096, torch.bfloat16, "fp32", id="fp32-sum-bf16-h4096"),
        pytest.param(1002, torch.float16, "fp32", id="fp32-sum-fp16-h1002-4byte-granules"),
        pytest.param(4097, torch.bfloat16, "fp32", id="fp32-sum-bf16-h4097-2byte-granules"),
    ],
)
def test_staging_placements_compute_the_class(bi_device, hidden, dtype, residual):
    """Direct and staged loads of both rows, rows held in registers or read back from shared memory (an FP32 sum added
    again from both staged rows), and CTAs of several rows."""
    assert_placements(bi_device, ROWS, hidden, dtype, staging_placements, residual=residual)


@pytest.mark.parametrize("residual", [True, "fp32"], ids=["rounded-sum", "fp32-sum"])
@pytest.mark.parametrize("hidden, dtype", [p for p in CLUSTER_CLASSES if p.id in ("bf16-h65536", "bf16-h131072-two-blocks")])
def test_cluster_placements_compute_the_class(bi_device, hidden, dtype, residual):
    assert_placements(bi_device, ROWS, hidden, dtype, cluster_placements, residual=residual)


@pytest.mark.parametrize("residual", [True, "fp32"], ids=["rounded-sum", "fp32-sum"])
def test_placements_with_token_and_head_strides(bi_device, residual):
    """X, the residual, the sum and Y as heads of projections of their own, under CTAs that hold rows of several tokens
    and heads, staged and direct loads."""
    heads = 8
    assert_placements(bi_device, 17 * heads, 128, torch.bfloat16, row_group_placements, heads=heads, residual=residual)


def test_strided_rows(bi_device):
    """X sliced from wider rows, the residual packed; in place, the sum over the residual and Y, declared at the strides
    of X, over X."""
    hidden, rows = 4096, ROWS
    wide = adversarial(rows, hidden + 512, torch.bfloat16, 91, bi_device)
    x = wide[:, :hidden]
    r = adversarial(rows, hidden, torch.bfloat16, 92, bi_device)
    w = weight(hidden, torch.bfloat16, 93, bi_device)
    run = build_add(x, r, w, training=True, y_strides=x.stride())[1]
    expected = _expected(x, r, w)
    assert_bitwise(run(), expected, "strided X")
    assert_bitwise(run(in_place=True), expected, "strided X, in place")


def test_head_views(bi_device):
    """A graph over X read as heads of a fused projection, through a token stride and a head stride, and the residual
    packed per head; in place, the sum over the residual and Y, declared at the strides of X, over X."""
    tokens, heads, head_dim = ROWS, 8, 128
    fused = adversarial(tokens, (heads + 2) * head_dim, torch.bfloat16, 131, bi_device)
    x = qk_view(fused, 1, heads, head_dim)
    r = adversarial(tokens * heads, head_dim, torch.bfloat16, 132, bi_device).view(tokens, heads, head_dim)
    w = weight(head_dim, torch.bfloat16, 133, bi_device)
    run = build_add(x, r, w, training=True, y_strides=x.stride())[1]
    expected = _expected(x, r, w)
    assert_bitwise(run(), expected, "head views")
    assert_bitwise(run(in_place=True), expected, "head views, in place")


@pytest.mark.parametrize(
    "case", ["virtual-sum", "broadcast-residual", "fp32-residual", "stored-bf16-sum", "stored-sum-of-another-dtype", "stored-output-sum", "stored-in-half"]
)
def test_unsupported_residual_add_raises(bi_device, case):
    """Declined: a virtual sum nothing stores, a broadcast or FP32 residual of a BF16 X, and a sum an identity stores
    that is not a virtual FP32 sum, that the identity stores in another dtype than X's, or that it computes in FP16."""
    hidden, rows = 1024, 8
    x = adversarial(rows, hidden, torch.bfloat16, 101, bi_device)
    r = (
        weight(hidden, torch.bfloat16, 102, bi_device).view(1, -1)
        if case == "broadcast-residual"
        else adversarial(rows, hidden, torch.bfloat16, 103, bi_device)
    )
    if case == "fp32-residual":
        r = r.float()
    w = weight(hidden, torch.bfloat16, 104, bi_device)
    graph = cudnn.pygraph(intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)
    total = graph.add(a=graph.tensor_like(x), b=graph.tensor_like(r))
    if case == "virtual-sum":
        total.set_data_type(cudnn.data_type.FLOAT)
    elif case in ("stored-bf16-sum", "stored-sum-of-another-dtype", "stored-output-sum", "stored-in-half"):
        if case == "stored-bf16-sum":
            total.set_data_type(x.dtype)
        elif case == "stored-output-sum":
            total.set_output(True).set_data_type(cudnn.data_type.FLOAT)
        compute = cudnn.data_type.HALF if case == "stored-in-half" else cudnn.data_type.FLOAT
        stored = graph.identity(input=total, compute_data_type=compute)
        stored.set_output(True).set_data_type(cudnn.data_type.HALF if case == "stored-sum-of-another-dtype" else x.dtype)
    else:
        total.set_output(True).set_data_type(x.dtype)
    eps = graph.tensor_like(torch.full((1, 1), EPS), name="epsilon")
    y, _ = graph.rmsnorm(norm_forward_phase=cudnn.norm_forward_phase.INFERENCE, input=total, scale=graph.tensor_like(w.view(1, -1)), bias=None, epsilon=eps)
    y.set_output(True).set_data_type(x.dtype)
    graph.select_numeric_notes([cudnn.numerical_note.BATCH_INVARIANT])
    with pytest.raises(cudnn.cudnnGraphNotSupportedError, match="batch_invariant_rmsnorm"):
        graph.build([cudnn.heur_mode.A])


def test_the_stored_sum_as_the_scale_raises(bi_device):
    """The stored sum is an output; bound as the norm's scale too (a one-row sum has the scale's shape) it overlaps the
    scale at every execute, so the graph is declined when it is built."""
    hidden = 1024
    graph = cudnn.pygraph(intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)
    x = graph.tensor(dim=[1, hidden], stride=[hidden, 1], data_type=torch.bfloat16)
    r = graph.tensor(dim=[1, hidden], stride=[hidden, 1], data_type=torch.bfloat16)
    total = graph.add(a=x, b=r)
    stored = graph.identity(input=total)
    stored.set_output(True).set_data_type(torch.bfloat16)
    eps = graph.tensor_like(torch.full((1, 1), EPS), name="epsilon")
    y, _ = graph.rmsnorm(norm_forward_phase=cudnn.norm_forward_phase.INFERENCE, input=total, scale=stored, bias=None, epsilon=eps)
    y.set_output(True).set_data_type(torch.bfloat16)
    graph.select_numeric_notes([cudnn.numerical_note.BATCH_INVARIANT])
    with pytest.raises(cudnn.cudnnGraphNotSupportedError, match="scale"):
        graph.build([cudnn.heur_mode.A])


@pytest.mark.parametrize("fp32_sum", [False, True], ids=["rounded-sum", "fp32-sum"])
def test_without_the_note_no_frontend_engine_serves_the_add(bi_device, fp32_sum):
    """Without the note, no frontend norm engine takes the add + RMSNorm graph as a plain RMSNorm: the backend runs it."""
    x, r, w = _inputs(8, 1024, torch.bfloat16, torch.bfloat16, 111, bi_device)
    try:
        graph, run = build_add(x, r, w, note=False, fp32_sum=fp32_sum)
    except (cudnn.cudnnGraphNotSupportedError, RuntimeError) as exc:
        if isinstance(exc, RuntimeError) and "NOT_SUPPORTED" not in str(exc):
            raise
        pytest.skip(f"the backend does not build the add + RMSNorm graph: {exc}")
        return
    assert graph.selected_engine is None or graph.selected_engine.name not in ("batch_invariant_rmsnorm", "norm_fprop_sm100", "norm_fprop_sm90")
    torch.testing.assert_close(run()["sum"], x + r)
