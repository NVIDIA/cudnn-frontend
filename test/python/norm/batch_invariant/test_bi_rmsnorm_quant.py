# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""RMSNorm with a quantized Y under the BATCH_INVARIANT note, beyond the shared determinism harness.

The graph is ``rmsnorm`` (optionally after a residual add), then a pointwise ``mul`` or ``div`` of Y by a one-element
FP32 scale whose output is FP8, or a Y declared FP8 itself. The codes are ``cvt.rn.satfinite(op(leaf, s))`` of the
leaf, Y rounded to its declared dtype (``cudnn.norm.batch_invariant._spec``). ``test_bi_rmsnorm_determinism.py`` runs the
replay, batch-invariance and override checks; this file covers the exact model across dtypes, formats and ops, equality
with the unquantized graph, the operand layouts and the graphs the engine declines.
"""

import pytest
import torch

import cudnn
from bi_rmsnorm_utils import (
    FP8,
    adversarial,
    build,
    build_quant,
    exact,
    exact_quant,
    fp8_buffer,
    qk_view,
    quantize_tensor,
    weight,
)
from determinism_utils import assert_bitwise

pytestmark = pytest.mark.L0

ROWS = 135


def _inputs(rows, hidden, dtype, seed, device):
    return adversarial(rows, hidden, dtype, seed, device), weight(hidden, dtype, seed + 1, device)


def test_fp8_model_matches_the_exact_conversion():
    """The vectorized oracle of :func:`quantize_tensor` is the exact ``cvt.rn.satfinite`` model on midpoints, the
    saturation boundary, infinities and subnormals of both formats (host only)."""
    from cudnn.quantize.batch_invariant.fp_interface import exact as fp

    for fmt in FP8:
        top = torch.finfo(FP8[fmt]).max
        tiny = torch.finfo(FP8[fmt]).smallest_normal
        codes = torch.arange(256, dtype=torch.uint8).view(FP8[fmt]).float()
        finite = codes[torch.isfinite(codes)].unique()
        # Every code, the midpoints between neighbours, values just off them, and the ranges past the largest code.
        mids = (finite[1:] + finite[:-1]) / 2
        values = torch.cat([finite, mids, mids * (1 + 2**-20), mids * (1 - 2**-20), torch.tensor([top * 1.03, top * 1.07, top * 4, tiny / 7, float("inf")])])
        values = torch.cat([values, -values])
        got = quantize_tensor(values, fmt, None, 1.0).float()
        expected = torch.tensor([fp.to_fp8(float(v), fmt) for v in values.to(torch.float32)])
        assert torch.equal(got, expected), fmt


CASES = [
    pytest.param(4096, torch.bfloat16, id="bf16-h4096"),
    pytest.param(130, torch.float16, id="fp16-h130-4byte-granules"),
    pytest.param(2048, torch.float32, id="fp32-h2048"),
    pytest.param(7, torch.bfloat16, id="bf16-h7-1byte-granules"),
    pytest.param(131072, torch.bfloat16, id="bf16-h131072-cluster"),
]
ENCODINGS = [
    pytest.param("e4m3", "mul", torch.float32, id="e4m3-mul-fp32leaf"),
    pytest.param("e4m3", "div", torch.float32, id="e4m3-div-fp32leaf"),
    pytest.param("e4m3", "mul_rcp", torch.float32, id="e4m3-mul-reciprocal-fp32leaf"),
    pytest.param("e5m2", "mul", torch.bfloat16, id="e5m2-mul-bf16leaf"),
    pytest.param("e4m3", None, torch.float32, id="e4m3-unscaled"),
]


#: Every encoding of the first input case, and every other input case under the first encoding; the L1 sweep
#: (``test_bi_rmsnorm_quant_sweeps.py``) runs every pair.
EXACT_MODEL_CASES = [pytest.param(*CASES[0].values, *e.values, id=f"{CASES[0].id}-{e.id}") for e in ENCODINGS] + [
    pytest.param(*c.values, *ENCODINGS[0].values, id=f"{c.id}-{ENCODINGS[0].id}") for c in CASES[1:]
]


def check_exact_model(device, hidden, dtype, fmt, op, leaf):
    """Q and the inverse RMS of the graph are the exact model's bytes."""
    x, w = _inputs(ROWS, hidden, dtype, 11, device)
    got = build_quant(x, w, fmt=fmt, op=op, leaf=leaf, training=True)[1]()
    assert_bitwise(got, exact_quant(x, w, fmt=fmt, op=op, leaf=leaf), f"{fmt} {op} leaf {leaf}")


@pytest.mark.parametrize("hidden,dtype,fmt,op,leaf", EXACT_MODEL_CASES)
def test_matches_the_exact_model(bi_device, hidden, dtype, fmt, op, leaf):
    """Q and the inverse RMS are the exact model's bytes."""
    check_exact_model(bi_device, hidden, dtype, fmt, op, leaf)


#: Scales bound at execute: one in range and one that saturates most codes (L0), then a power of two and one that
#: flushes codes toward zero (L1, ``test_bi_rmsnorm_quant_sweeps.py``).
SCALE_VALUES = [1.0, 3.0e5, 2.0**-9, 7.0e-3]


@pytest.mark.parametrize("scale_value", SCALE_VALUES[:2])
def test_scale_values(bi_device, scale_value):
    """The scale is read at execute: one plan quantizes with every bound value, including scales that saturate most
    codes and scales that flush them toward zero."""
    check_scale_value(bi_device, scale_value)


def check_scale_value(device, scale_value):
    """The codes of one ``div`` plan, bound to ``scale_value``, against the exact model."""
    x, w = _inputs(ROWS, 1024, torch.bfloat16, 21, device)
    run = build_quant(x, w, op="div")[1]
    assert_bitwise(run(scale_value=scale_value), exact_quant(x, w, op="div", scale_value=scale_value, training=False), f"scale {scale_value}")


#: Scales of the division-code check: in range (the reciprocal's quotient, ``div.rn`` near a code boundary), outside
#: ``[2^-126, 2^126]`` (``div.rn`` throughout) and one whose quotients all lie below the reciprocal path's floor (codes of
#: zero, passed without the test) first (L0), then powers of two, subnormal and other values (L1).
DIVISION_SCALES = [0.37, 2.0**127, 2.0**30 * 1.7, 1.0, 3.0, 2.0**-9, 1.0 / 3.0, 7.5e-3, 6.1e4, 2.0**-30 * 1.3, 2.0**-126, 2.0**126, 2.0**-127 * 1.5]


def check_division_codes(device, fmt, scales=DIVISION_SCALES):
    """Every code of ``div(Y, s)`` is that of ``div.rn`` over millions of adversarial values, under each of ``scales``."""
    rows, hidden = 512, 8192
    x, w = _inputs(rows, hidden, torch.bfloat16, 91, device)
    run = build_quant(x, w, fmt=fmt, op="div")[1]
    y, _ = exact(x, w, out_dtype=torch.float32)
    for s in scales:
        assert_bitwise(run(scale_value=s), {"q": quantize_tensor(y, fmt, "div", s)}, f"{fmt} scale {s}")


def test_division_codes(bi_device):
    """The kernel encodes ``div(Y, s)`` from the reciprocal's quotient and takes ``div.rn`` where the quotient's
    neighbourhood spans two codes, or the scale lies outside [2^-126, 2^126]: every E4M3 code is that of ``div.rn``
    under a scale of each path, a quotient below the floor included (every scale and E5M2 in the L1 sweep)."""
    check_division_codes(bi_device, "e4m3", DIVISION_SCALES[:3])


@pytest.mark.parametrize("leaf", [torch.bfloat16, torch.float32])
def test_matches_rmsnorm_then_quantize(bi_device, leaf):
    """With Y also an output, Y has the bytes of the batch-invariant RMSNorm graph that stores it in the same dtype, and
    Q is that Y quantized."""
    x, w = _inputs(ROWS, 4096, torch.bfloat16, 31, bi_device)
    fused = build_quant(x, w, op="mul", leaf=leaf, y_output=True, training=True)[1]()
    unfused = build(x, w, training=True, out_dtype=leaf)[1]()
    assert_bitwise({"y": fused["y"], "rstd": fused["rstd"]}, unfused, "fused Y vs RMSNorm")
    assert_bitwise({"q": fused["q"]}, {"q": quantize_tensor(unfused["y"], "e4m3", "mul", 0.37)}, "fused Q vs quantized Y")


def test_y_copy(bi_device):
    """A pointwise identity of the virtual FP32 Y stores Y converted to BF16: the bytes of the RMSNorm graph that stores
    a BF16 Y, beside the codes of the FP32 Y."""
    x, w = _inputs(ROWS, 4096, torch.bfloat16, 35, bi_device)
    fused = build_quant(x, w, op="div", y_copy=torch.bfloat16, training=True)[1]()
    assert_bitwise(fused, exact_quant(x, w, op="div", y_copy=torch.bfloat16), "exact model")
    unfused = build(x, w, training=True)[1]()
    assert_bitwise({"y": fused["y"], "rstd": fused["rstd"]}, unfused, "the copy vs the RMSNorm graph that stores Y")


@pytest.mark.parametrize("hidden,dtype", [pytest.param(4096, torch.bfloat16, id="bf16-h4096"), pytest.param(2049, torch.float32, id="fp32-h2049")])
def test_residual_add(bi_device, hidden, dtype):
    """``fused_add_rmsnorm_quant``: the sum is written out and Q quantizes the norm of the sum."""
    x, w = _inputs(ROWS, hidden, dtype, 41, bi_device)
    r = adversarial(ROWS, hidden, dtype, 43, bi_device)
    got = build_quant(x, w, op="div", residual=r, training=True)[1]()
    assert_bitwise(got, exact_quant(x, w, op="div", residual=r), "add + RMSNorm + FP8")


def test_strided_rows_and_head_views(bi_device):
    """X read as heads of a fused projection, through a token stride and a head stride, and Q written into the heads of
    a wider FP8 projection, whose other heads stay untouched."""
    tokens, heads, head_dim = ROWS, 8, 128
    fused = adversarial(tokens, (heads + 2) * head_dim, torch.bfloat16, 51, bi_device)
    x = qk_view(fused, 1, heads, head_dim)
    w = weight(head_dim, torch.bfloat16, 52, bi_device)
    wide = fp8_buffer((tokens, (heads + 3) * head_dim), "e4m3", bi_device)
    q_view = qk_view(wide, 2, heads, head_dim)
    graph, run = build_quant(x, w, op="mul", q_strides=q_view.stride())
    expected = exact_quant(x, w, op="mul")
    assert_bitwise(run(), {"q": expected["q"]}, "head views, packed Q")
    nodes = graph.nodes
    xt, wt, et = nodes[0].inputs["input"], nodes[0].inputs["scale"], nodes[0].inputs["epsilon"]
    st, qt = nodes[1].inputs["IN_1"], nodes[1].outputs["OUT_0"]
    pack = {xt: x, wt: w.view(1, 1, -1), et: torch.full((1, 1, 1), 1e-6), st: torch.full((1, 1, 1), 0.37, device=bi_device), qt: q_view}
    graph.execute(pack, torch.empty(0, dtype=torch.uint8, device=bi_device))
    assert_bitwise({"q": q_view}, {"q": expected["q"]}, "head views, Q as heads of a projection")
    untouched = torch.cat([wide.view(torch.uint8)[:, : 2 * head_dim], wide.view(torch.uint8)[:, (heads + 2) * head_dim :]], dim=1)
    assert (untouched == 0x7F).all(), "Q written outside its heads"


def test_overrides(bi_device):
    """A plan built with shape overrides quantizes any leading row count, Y, the sum and the inverse RMS included."""
    x, w = _inputs(ROWS, 2048, torch.bfloat16, 61, bi_device)
    r = adversarial(ROWS, 2048, torch.bfloat16, 63, bi_device)
    run = build_quant(x, w, op="mul", leaf=torch.bfloat16, y_output=True, residual=r, training=True, override=True)[1]
    expected = exact_quant(x, w, op="mul", leaf=torch.bfloat16, y_output=True, residual=r)
    for rows in (1, 3, 64, ROWS):
        got = run(rows)
        assert_bitwise(got, {k: v[:rows] for k, v in expected.items()}, f"{rows} rows")


def test_scale_overlapping_q_is_rejected(bi_device):
    """Q may not overlap the scale it is computed with."""
    x, w = _inputs(8, 1024, torch.bfloat16, 71, bi_device)
    graph, _ = build_quant(x, w, op="mul")
    norm, quant = graph.nodes
    q = fp8_buffer((8, 1024), "e4m3", bi_device)
    scale = q.view(torch.uint8)[:1, :4].view(torch.float32).view(1, 1)
    pack = {
        norm.inputs["input"]: x,
        norm.inputs["scale"]: w.view(1, -1),
        norm.inputs["epsilon"]: torch.full((1, 1), 1e-6),
        quant.inputs["IN_1"]: scale,
        quant.outputs["OUT_0"]: q,
    }
    with pytest.raises(ValueError, match="disjoint"):
        graph.execute(pack, torch.empty(0, dtype=torch.uint8, device=bi_device))


def _declined_graph(case, device):
    hidden, rows = 256, 8
    graph = cudnn.pygraph(intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)
    xt = graph.tensor(name="X", dim=[rows, hidden], stride=[hidden, 1], data_type=torch.bfloat16)
    wt = graph.tensor(name="W", dim=[1, hidden], stride=[hidden, 1], data_type=torch.bfloat16)
    eps = graph.tensor_like(torch.full((1, 1), 1e-6), name="epsilon")
    y, _ = graph.rmsnorm(norm_forward_phase=cudnn.norm_forward_phase.INFERENCE, input=xt, scale=wt, bias=None, epsilon=eps)
    s_dims = [1, hidden] if case == "per-channel-scale" else [1, 1]
    st = graph.tensor(name="s", dim=s_dims, stride=[s_dims[1], 1], data_type=torch.bfloat16 if case == "bf16-scale" else torch.float32)
    if case == "host-scale":
        st = graph.tensor(name="s", dim=[1, 1], stride=[1, 1], data_type=torch.float32, is_pass_by_value=True)
    if case == "y-divides":
        q = graph.div(a=st, b=y)
    elif case == "bf16-reciprocal":
        q = graph.mul(a=y, b=graph.reciprocal(input=st).set_data_type(cudnn.data_type.BFLOAT16))
    elif case == "reciprocal-output":
        q = graph.mul(a=y, b=graph.reciprocal(input=st).set_output(True).set_data_type(cudnn.data_type.FLOAT))
    else:
        q = graph.mul(a=y, b=st)
    q.set_output(True).set_data_type(torch.bfloat16 if case == "bf16-output" else torch.float8_e4m3fn)
    return graph


@pytest.mark.parametrize("case", ["per-channel-scale", "bf16-scale", "host-scale", "y-divides", "bf16-reciprocal", "reciprocal-output", "bf16-output"])
def test_unsupported_quantization_raises(bi_device, case):
    """Declined with the engine's reason; a reciprocal the graph outputs is declined because the kernel forms it in
    registers and writes no output for it."""
    graph = _declined_graph(case, bi_device)
    graph.select_numeric_notes([cudnn.numerical_note.BATCH_INVARIANT])
    with pytest.raises(cudnn.cudnnGraphNotSupportedError, match="batch_invariant_rmsnorm"):
        graph.build([cudnn.heur_mode.A])


def test_a_scale_the_norm_produces_is_declined(bi_device):
    """A one-row training graph's inverse RMS is a one-element FP32 tensor, but the norm writes it: Y scaled by it is
    not the quantization of an external scale, and no frontend norm engine builds the graph."""
    graph = cudnn.pygraph(intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)
    xt = graph.tensor(name="X", dim=[1, 128], stride=[128, 1], data_type=torch.bfloat16)
    wt = graph.tensor(name="W", dim=[1, 128], stride=[128, 1], data_type=torch.bfloat16)
    eps = graph.tensor_like(torch.full((1, 1), 1e-6), name="epsilon")
    y, inv = graph.rmsnorm(norm_forward_phase=cudnn.norm_forward_phase.TRAINING, input=xt, scale=wt, bias=None, epsilon=eps)
    inv.set_output(True).set_data_type(torch.float32).set_dim([1, 1]).set_stride([1, 1])
    q = graph.mul(a=y, b=inv)
    q.set_output(True).set_data_type(torch.float8_e4m3fn)
    graph.select_numeric_notes([cudnn.numerical_note.BATCH_INVARIANT])
    with pytest.raises(cudnn.cudnnGraphNotSupportedError):
        graph.build([cudnn.heur_mode.A])


def test_an_override_the_plan_cannot_honor_is_rejected(bi_device):
    """A bound virtual Y is not addressed by the plan, which writes only Q: an override of its shape is rejected rather
    than dropped."""
    x, w = _inputs(5, 256, torch.bfloat16, 77, bi_device)
    graph, _ = build_quant(x, w, op="mul", override=True)
    norm, quant = graph.nodes
    y = quant.inputs["IN_0"]
    pack = {
        norm.inputs["input"]: x,
        norm.inputs["scale"]: w.view(1, -1),
        norm.inputs["epsilon"]: torch.full((1, 1), 1e-6),
        quant.inputs["IN_1"]: torch.full((1, 1), 0.37, device=bi_device),
        quant.outputs["OUT_0"]: fp8_buffer((5, 256), "e4m3", bi_device),
        y: torch.empty(5, 256, device=bi_device),
    }
    with pytest.raises(ValueError, match="takes no shape override"):
        graph.execute(
            pack, torch.empty(0, dtype=torch.uint8, device=bi_device), override_uids=[y.get_uid()], override_shapes=[[2, 256]], override_strides=[[256, 1]]
        )


def test_without_the_note_no_frontend_engine_serves_the_quantization(bi_device):
    """Without the note, no frontend norm engine takes the scaled graph as a plain RMSNorm."""
    x, w = _inputs(8, 1024, torch.bfloat16, 81, bi_device)
    try:
        graph, _ = build_quant(x, w, op="mul", note=False)
    except cudnn.cudnnGraphNotSupportedError as exc:
        pytest.skip(f"the backend does not build the RMSNorm + FP8 graph: {exc}")
    assert graph.selected_engine is None or graph.selected_engine.name not in ("batch_invariant_rmsnorm", "norm_fprop_sm100", "norm_fprop_sm90")
