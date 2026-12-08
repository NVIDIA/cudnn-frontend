# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bitwise determinism and batch invariance of the RMSNorm forward under the BATCH_INVARIANT note.

Forward only: the note selects a forward engine, and the backward graph does not take it. Tests parametrized by the
graph also run the residual add + RMSNorm graph, ``h = x + residual`` (an output) then ``rmsnorm(h)``, whose sum is
``add.rn`` rounded to the input dtype and whose Y and inverse RMS are those of the class over the written sum, and both
graphs with a virtual FP32 Y quantized: to FP8 E4M3 as ``div(Y, scale)``, whose codes are
``cvt.rn.satfinite.e4m3(div.rn(y, scale))``, and by ``block_scale_quantize`` to NVFP4 (after the global scale's
``mul``), MXFP4 and MXFP8, whose codes and scale bytes are those of the batch-invariant quantizers applied to Y. The
block-scaled graphs run over ``BLOCK_CASES``, one input per code path of the encode, and are compared as rows: the codes
and the scale bytes of each row (the 128x4 layout's padding is checked in ``test_bi_rmsnorm_block_quant.py``).
"""

from pathlib import Path

import pytest
import torch

import cudnn
from bi_rmsnorm_utils import (
    BLOCK_RECIPES,
    CLUSTER_CLASSES,
    EPS,
    add_rounded,
    adversarial,
    assert_placements,
    block_epilogue,
    build,
    build_add,
    build_block_quant,
    build_quant,
    cluster_placements,
    exact,
    exact_block_quant,
    exact_quant,
    row_group_placements,
    weight,
)
from determinism_utils import assert_bitwise, assert_golden, assert_replays

pytestmark = pytest.mark.L0

CASES = [
    pytest.param(torch.bfloat16, torch.bfloat16, 4096, id="bf16-h4096"),
    pytest.param(torch.bfloat16, torch.bfloat16, 4800, id="bf16-h4800-uneven-lanes"),
    pytest.param(torch.bfloat16, torch.float32, 8192, id="bf16-fp32w-h8192"),
    pytest.param(torch.float16, torch.float16, 5120, id="fp16-h5120"),
    pytest.param(torch.float32, torch.float32, 2048, id="fp32-h2048"),
    pytest.param(torch.bfloat16, torch.bfloat16, 128, id="bf16-h128-subwarp"),
    pytest.param(torch.bfloat16, torch.bfloat16, 100, id="bf16-h100-8byte-granules"),
    pytest.param(torch.bfloat16, torch.bfloat16, 7, id="bf16-h7-2byte-granules"),
    pytest.param(torch.bfloat16, torch.float32, 1002, id="bf16-fp32w-h1002-4byte-granules"),
    pytest.param(torch.float16, torch.float16, 4097, id="fp16-h4097-2byte-granules"),
    pytest.param(torch.float32, torch.float32, 2049, id="fp32-h2049-4byte-granules"),
    pytest.param(torch.bfloat16, torch.bfloat16, 131072, id="bf16-h131072-cluster"),
]
#: Inputs of the block-scaled graphs: 8-element granules, 4-element granules, rows sharing warps, and a cluster row.
BLOCK_CASES = [CASES[0], CASES[4], CASES[5], CASES[-1]]
ROWS = 135
GOLDENS = Path(__file__).with_name("goldens")
#: The quantization the ``"fp8"`` graphs apply: the correctly rounded quotient, whose kernel path also checks each
#: code against its rounding boundaries.
QUANT = dict(fmt="e4m3", op="div", leaf=torch.float32)
#: The scale layout of each block-scaled graph: both layouts are run, each by some recipe.
BLOCK_LAYOUTS = {"nvfp4": "128x4", "mxfp4": "128x4", "mxfp8": "linear"}
#: The graphs: RMSNorm without and with the residual add, storing Y (``quant`` None) or quantizing it.
KINDS = [(residual, quant) for quant in (None, "fp8", *BLOCK_LAYOUTS) for residual in (False, True)]


def _kind_id(residual, quant):
    return ("add-rmsnorm" if residual else "rmsnorm") + (f"-{quant}" if quant else "")


def graphs(names, cases, block_cases):
    """Parametrize ``residual, quant`` over ``KINDS`` and the ``names`` over ``cases`` (``pytest.param`` values): every
    case for a graph storing Y or quantizing it to FP8, ``block_cases`` for a block-scaled graph."""
    params = [
        pytest.param(residual, quant, *case.values, id=f"{_kind_id(residual, quant)}-{case.id}")
        for residual, quant in KINDS
        for case in (block_cases if quant in BLOCK_LAYOUTS else cases)
    ]
    return pytest.mark.parametrize(f"residual,quant,{names}", params)


INPUTS = graphs("in_dtype,w_dtype,hidden", CASES, BLOCK_CASES)
#: Row counts through overrides; a block-scaled graph takes the first, its cluster rows are covered by
#: ``test_bi_rmsnorm_cluster_placements.py``.
OVERRIDE_SHAPES = [pytest.param(4096, 24576, id="h4096"), pytest.param(65536, 2048, id="h65536-clusters")]
KNOWN_HIDDEN = [pytest.param(4096, id="h4096"), pytest.param(131072, id="h131072")]


def _residual(x, seed, residual):
    """With ``residual``, rows of the shape and dtype of ``x`` to add into it; otherwise None."""
    return adversarial(x.shape[0], x.shape[-1], x.dtype, seed, x.device) if residual else None


def _block_rows(out, quant, rows, hidden):
    """A block-scaled graph's outputs with the codes and the scale bytes as rows (unswizzled from the 128x4 layout)."""
    from cudnn.quantize.batch_invariant.layout import unswizzle_sf

    block = BLOCK_RECIPES[quant][0]
    sf = out["sf"]
    sf = unswizzle_sf(sf, rows, hidden, block) if BLOCK_LAYOUTS[quant] == "128x4" else sf.view(rows, hidden // block)
    return {**out, "q": out["q"].reshape(rows, -1), "sf": sf}


def _build(x, r, w, quant=None, **kwargs):
    """The RMSNorm graph of ``x``, or with a residual ``r`` the graph of ``x + r`` then RMSNorm, which outputs the sum;
    with ``quant`` the graph quantizes Y instead of storing it (block-scaled outputs as rows, see :func:`_block_rows`)."""
    if quant == "fp8":
        return build_quant(x, w, residual=r, **QUANT, **kwargs)
    if quant is not None:
        graph, run = build_block_quant(x, w, recipe=quant, layout=BLOCK_LAYOUTS[quant], residual=r, **kwargs)

        def rows_of(rows=None):
            return _block_rows(run(rows), quant, x.shape[0] if rows is None else rows, x.shape[-1])

        return graph, rows_of
    return build(x, w, **kwargs) if r is None else build_add(x, r, w, **kwargs)


def _expected(x, r, w, training, quant=None):
    """The class's exact outputs; with a residual, those over the sum rounded to the input dtype, and the sum; with
    ``quant`` the codes of Y (and its scale bytes) in place of Y."""
    if quant == "fp8":
        return exact_quant(x, w, residual=r, training=training, **QUANT)
    if quant is not None:
        out = exact_block_quant(x, w, recipe=quant, layout=BLOCK_LAYOUTS[quant], residual=r, training=training)
        return _block_rows(out, quant, x.shape[0], x.shape[-1])
    total = x if r is None else add_rounded(x, r)
    y, rstd = exact(total, w)
    out = {"y": y, "rstd": rstd} if training else {"y": y}
    if r is not None:
        out["sum"] = total
    return out


def _rows(t, index):
    return None if t is None else t[index]


def _decoded(out, quant):
    """``(value, scale)`` per element of a block-scaled output in rows: the code's value times its block's scale (for
    NVFP4 divided by the global scale ``run`` binds, 0.75: the codes decode as ``q * sf / gs``), and that scale."""
    block, code_dtype, sf_dtype = BLOCK_RECIPES[quant]
    q, sf = out["q"], out["sf"]
    if code_dtype == cudnn.data_type.FP4_E2M1:
        # Element 2k is the low nibble of byte k; bit 3 of a nibble is the sign.
        nibbles = torch.stack((q & 0xF, q >> 4), dim=-1).reshape(q.shape[0], -1).long()
        magnitude = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], dtype=torch.float64, device=q.device)[nibbles & 7]
        codes = torch.where(nibbles >= 8, -magnitude, magnitude)
    else:
        codes = q.view(torch.float8_e4m3fn).double()
    if sf_dtype == cudnn.data_type.FP8_E4M3:
        scale = sf.view(torch.float8_e4m3fn).double() / 0.75
    else:
        scale = torch.exp2(sf.double() - 127)
    scale = scale.repeat_interleave(block, dim=1)
    return codes * scale, scale


def _reference_close(x, w, out, quant=None):
    """An independent FP64 reference, separate from the byte comparisons; FP8 codes are compared with the reference
    divided by the scale and saturated, within the code spacing of E4M3 (3 significand bits, subnormal step 2^-9), and
    block-scaled outputs decoded (:func:`_decoded`) within the spacing of their codes."""
    xd = x.double()
    ref = xd * torch.rsqrt(xd.pow(2).mean(-1, keepdim=True) + EPS) * w.double()
    if quant in BLOCK_LAYOUTS:
        value, scale = _decoded(out, quant)
        block = BLOCK_RECIPES[quant][0]
        # Half the widest code spacing of the block's scale: 2 for E2M1, 1/8 relative for E4M3 (half the subnormal step
        # 2^-9 at the bottom).
        step = scale if BLOCK_RECIPES[quant][1] == cudnn.data_type.FP4_E2M1 else ref.abs() / 16 + scale * 2**-10
        short = 0.0
        if quant == "nvfp4":
            # The E4M3 scale is within 1/16 of amax * gs / 6, or of 2^-10 in its subnormal range, so the largest code
            # may fall short of the amax by that much; a UE8M0 scale rounds up and leaves no gap.
            amax = ref.abs().reshape(ref.shape[0], -1, block).amax(-1, keepdim=True).expand(-1, -1, block).reshape(ref.shape)
            short = torch.clamp(amax / 16, min=6 * 2**-10 / 0.75)
        assert ((value - ref).abs() <= step + short + 1e-30).all(), f"{quant} codes are far from the FP64 reference"
        return
    out = out["q" if quant else "y"]
    if out.dtype == torch.float8_e4m3fn:
        top = torch.finfo(out.dtype).max
        torch.testing.assert_close(out.double(), (ref / 0.37).clamp(-top, top), atol=2**-9, rtol=2**-4)
        return
    tol = {torch.float32: 2e-6, torch.float16: 2e-3, torch.bfloat16: 1.6e-2}[out.dtype]
    torch.testing.assert_close(out.double(), ref, atol=tol, rtol=tol)


@INPUTS
@pytest.mark.parametrize("training", [False, True], ids=["inference", "training"])
def test_replays_and_exact_model(bi_device, in_dtype, w_dtype, hidden, training, residual, quant):
    x = adversarial(ROWS, hidden, in_dtype, 11, bi_device)
    w = weight(hidden, w_dtype, 12, bi_device)
    r = _residual(x, 13, residual)
    graph, run = _build(x, r, w, quant, training=training)
    assert graph.selected_engine.name == "batch_invariant_rmsnorm"
    got = assert_replays(run)
    assert_bitwise(got, _expected(x, r, w, training, quant), "exact model")
    if r is not None:
        assert torch.equal(got["sum"], x + r), "the sum differs from torch.add"
    _reference_close(x if r is None else got["sum"], w, got, quant)


@INPUTS
def test_rows_are_batch_invariant(bi_device, in_dtype, w_dtype, hidden, residual, quant):
    x = adversarial(ROWS, hidden, in_dtype, 21, bi_device)
    w = weight(hidden, w_dtype, 22, bi_device)
    r = _residual(x, 24, residual)
    full = _build(x, r, w, quant, training=True)[1]()

    def rows_of(index):
        return {name: value[index] for name, value in full.items()}

    def run(index):
        return _build(x[index], _rows(r, index), w, quant, training=True)[1]()

    rows = [129, 0, 129, 134, 17]
    assert_bitwise(run(rows), rows_of(rows), "reordered and duplicated rows")
    assert_bitwise(run(slice(129, 130)), rows_of(slice(129, 130)), "one row")
    assert_bitwise(run(slice(0, 64)), rows_of(slice(0, 64)), "leading rows")
    neighbours = adversarial(ROWS, hidden, in_dtype, 23, bi_device)
    neighbours[129] = x[129]
    r_neighbours = _residual(x, 25, residual)
    if r is not None:
        r_neighbours[129] = r[129]
    changed = _build(neighbours, r_neighbours, w, quant, training=True)[1]()
    assert_bitwise({name: value[129] for name, value in changed.items()}, rows_of(129), "changed neighbours")


@INPUTS
def test_training_matches_inference(bi_device, in_dtype, w_dtype, hidden, residual, quant):
    x = adversarial(ROWS, hidden, in_dtype, 31, bi_device)
    w = weight(hidden, w_dtype, 32, bi_device)
    r = _residual(x, 33, residual)
    inference = _build(x, r, w, quant)[1]()
    training = _build(x, r, w, quant, training=True)[1]()
    assert_bitwise({name: training[name] for name in inference}, inference, "training vs inference")


@pytest.mark.parametrize("hidden", [128, 4096, 4800, 7168, 100, 1002, 4100, 4097])
def test_every_placement_computes_the_class(bi_device, hidden):
    """Every placement, clusters included, at granules of 16, 8, 4 and 2 bytes (H = 4096, 100, 1002 and 4097)."""
    from cudnn.norm.batch_invariant._knobs import knob_space

    assert_placements(bi_device, ROWS, hidden, torch.bfloat16, knob_space)


@pytest.mark.parametrize("hidden, dtype", CLUSTER_CLASSES)
def test_cluster_placements_compute_the_class(bi_device, hidden, dtype):
    """Placements of every cluster size the device launches, for classes beyond one CTA and the widest one-CTA class."""
    assert_placements(bi_device, ROWS, hidden, dtype, cluster_placements)


@pytest.mark.parametrize(
    "hidden, heads, choose_placements",
    [pytest.param(128, 8, row_group_placements, id="bf16-8x128-row-groups"), pytest.param(65536, 2, cluster_placements, id="bf16-2x65536-clusters")],
)
def test_placements_with_token_and_head_strides(bi_device, hidden, heads, choose_placements):
    """Rows ``heads`` per token of a fused projection, addressed through a token stride and a head stride, under CTAs
    that hold rows of several tokens and heads, staged and direct loads, and every cluster size."""
    assert_placements(bi_device, 17 * heads, hidden, torch.bfloat16, choose_placements, heads=heads)


@pytest.mark.gpu_exclusive
@pytest.mark.xdist_group(name="gpu_exclusive")
def test_cluster_group_sum_refill(bi_device):
    """A cluster refills each of its two group-sum buffers every second row group, from its peers' pushes: warm and
    poisoned launches with two CTAs per SM keep the model's bytes."""
    from cudnn._device import device_info
    from cudnn.norm.batch_invariant._knobs import Knobs
    from cudnn.norm.batch_invariant.kernel import build as build_kernel
    from warm_stress import StressCase, assert_warm_stress, stress_validation

    hidden, rows, cluster = 16384, 4096, 4
    knobs = Knobs(128, 1, 0, True, True, cluster)  # 128-thread CTAs, so that several share an SM
    sm_count = device_info(bi_device.index).sm_count
    grid = 2 * sm_count // cluster  # two CTAs per SM, each cluster walking many row groups
    x = adversarial(rows, hidden, torch.bfloat16, 91, bi_device)
    w = weight(hidden, torch.bfloat16, 92, bi_device)
    y_ref, rstd_ref = exact(x, w)
    _, compiled = build_kernel(rows, hidden, "bf16", "bf16", "bf16", True, bi_device.index, knobs)
    y = torch.empty_like(x)
    rstd = torch.empty((rows, 1), dtype=torch.float32, device=bi_device)
    stream = torch.cuda.current_stream()

    def launch():
        compiled.execute(x.data_ptr(), w.data_ptr(), y.data_ptr(), rstd.data_ptr(), rows, hidden, hidden, EPS, grid, stream.cuda_stream)

    assert_warm_stress(
        StressCase(
            "batch_invariant_rmsnorm_cluster_exchange",
            launch,
            {"y": y, "rstd": rstd},
            thread_blocks=grid * cluster,
            refills_per_launch=-(-rows // grid) // 2,
            reference={"y": y_ref, "rstd": rstd_ref},
        ),
        validation=stress_validation(bi_device, cluster=cluster),
    )


def test_rows_across_waves(bi_device):
    """Enough rows for several waves of resident CTAs, compared with small launches of the same rows."""
    from cudnn.norm.batch_invariant._heuristic import resident_ctas
    from cudnn.norm.batch_invariant._schedule import part_for, select_schedule

    hidden, rows = 4096, 24576
    schedule = select_schedule(rows, hidden, "bf16", bi_device.index)
    part, sm_count = part_for(bi_device.index, schedule.cls)
    wave = resident_ctas(schedule.knobs, schedule.cls, part) * sm_count * schedule.knobs.rows_per_cta
    assert wave < rows // 2, "the launch must span several waves"
    x = adversarial(rows, hidden, torch.bfloat16, 51, bi_device)
    w = weight(hidden, torch.bfloat16, 52, bi_device)
    full = assert_replays(build(x, w)[1], repeats=3)
    picks = [0, 1, wave, rows // 2, rows - 1]
    assert_bitwise(build(x[picks], w)[1](), {"y": full["y"][picks]}, "rows of later waves")


@graphs("hidden,most", OVERRIDE_SHAPES, OVERRIDE_SHAPES[:1])
@pytest.mark.parametrize("training", [False, True], ids=["inference", "training"])
def test_row_count_overrides(bi_device, hidden, most, training, residual, quant):
    """One graph runs every row count through shape overrides (of every row operand and the inverse RMS), with the bytes
    of a graph built for that count."""
    from cudnn.norm.batch_invariant._heuristic import reachable
    from cudnn.norm.batch_invariant._schedule import part_for, select_schedule
    from cudnn.norm.batch_invariant._spec import QuantEpilogue

    x = adversarial(most, hidden, torch.bfloat16, 71, bi_device)
    w = weight(hidden, torch.bfloat16, 72, bi_device)
    r = _residual(x, 73, residual)
    graph, run = _build(x, r, w, quant, training=training, override=True)
    # One row count per placement the plan may pick, the smallest that picks it, and the declared count.
    epilogue = None
    if quant == "fp8":
        epilogue = QuantEpilogue("tensor", QUANT["fmt"], QUANT["op"], "fp32")
    elif quant is not None:
        epilogue = block_epilogue(quant)
    first = {}
    for rows in range(1, most + 1):
        first.setdefault(select_schedule(rows, hidden, "bf16", bi_device.index, residual=residual, quant=epilogue).knobs, rows)
    cls = select_schedule(most, hidden, "bf16", bi_device.index, residual=residual, quant=epilogue).cls
    assert set(first) == reachable(cls, *part_for(bi_device.index, cls))
    for rows in sorted({*first.values(), most}):
        expected = _expected(x[:rows], _rows(r, slice(rows)), w, training, quant)
        assert_bitwise(run(rows), expected, f"{rows} rows through overrides")
        built = _build(x[:rows], _rows(r, slice(rows)), w, quant, training=training)[1]()
        assert_bitwise(run(rows), built, f"{rows} rows against a graph built for them")


@pytest.mark.parametrize(
    "case, declared, width, shape, x_strides, y_strides, match",
    [
        ("undeclared overrides", False, 4096, [32, 4096], [4096, 1], [4096, 1], "is_override_shape_enabled"),
        ("normalized axes", True, 2048, [64, 2048], [2048, 1], [2048, 1], "row axes"),
        ("unaligned row stride", True, 4100, [64, 4096], [4100, 1], [4096, 1], "row strides"),
        ("overlapping Y rows", True, 4096, [64, 4096], [4096, 1], [2048, 1], "Y row stride"),
        ("rows beyond 2^28", True, 4096, [2**28, 4096], [4096, 1], [4096, 1], "index range"),
    ],
)
def test_rejected_overrides_raise(bi_device, case, declared, width, shape, x_strides, y_strides, match):
    """Overrides need a graph that declares them, and may change the row count and an aligned row stride only."""
    w = weight(4096, torch.bfloat16, 74, bi_device)
    graph, _ = build(adversarial(64, 4096, torch.bfloat16, 73, bi_device), w, override=declared)
    xt, wt, et, yt = (graph.find_tensor(name) for name in ("X", "scale", "epsilon", "rmsnorm::Y"))
    x = adversarial(64, width, torch.bfloat16, 75, bi_device)
    y = torch.empty(64, 4096, dtype=torch.bfloat16, device=bi_device)
    with pytest.raises(ValueError, match=match):
        graph.execute(
            {xt: x, wt: w.view(1, -1), et: torch.full((1, 1), EPS), yt: y},
            override_uids=[xt.get_uid(), yt.get_uid()],
            override_shapes=[shape, shape],
            override_strides=[x_strides, y_strides],
        )


@pytest.mark.parametrize(
    "case, match",
    [("short inverse RMS", "bytes"), ("X dtype", "declared dtype"), ("FP64 epsilon", "host FP32 scalar")],
)
def test_mismatched_bindings_raise(bi_device, case, match):
    """A bound buffer must hold the bytes this execute addresses, in the declared dtype."""
    hidden = 4096
    x = adversarial(64, hidden, torch.bfloat16, 78, bi_device)
    w = weight(hidden, torch.bfloat16, 79, bi_device)
    graph, _ = build(x, w, training=True)
    xt, wt, et, yt, it = (graph.find_tensor(name) for name in ("X", "scale", "epsilon", "rmsnorm::Y", "rmsnorm::INV_VARIANCE"))
    pack = {xt: x, wt: w.view(1, -1), et: torch.full((1, 1), EPS), yt: torch.empty_like(x), it: torch.empty(64, 1, device=bi_device)}
    if case == "short inverse RMS":
        pack[it] = torch.empty(32, 1, device=bi_device)
    elif case == "X dtype":
        pack[xt] = x.half()
    else:
        pack[et] = torch.full((1, 1), EPS, dtype=torch.float64)
    with pytest.raises(ValueError, match=match):
        graph.execute(pack)


@pytest.mark.parametrize("operand", ["X", "scale", "rmsnorm::Y"])
def test_misaligned_pointers_raise(bi_device, operand):
    """Each operand is read or written one granule at a time, so its pointer must be aligned to that access."""
    hidden = 4096
    x = adversarial(64, hidden, torch.bfloat16, 76, bi_device)
    w = weight(hidden, torch.bfloat16, 77, bi_device)
    graph, _ = build(x, w)
    xt, wt, et, yt = (graph.find_tensor(name) for name in ("X", "scale", "epsilon", "rmsnorm::Y"))
    pack = {xt: x, wt: w.view(1, -1), et: torch.full((1, 1), EPS), yt: torch.empty_like(x)}
    tensor = graph.find_tensor(operand)
    shifted = torch.empty(pack[tensor].numel() + 1, dtype=torch.bfloat16, device=bi_device)[1:].view(pack[tensor].shape)
    shifted.copy_(pack[tensor])
    pack[tensor] = shifted
    with pytest.raises(ValueError, match="aligned"):
        graph.execute(pack)


def test_rank3_input(bi_device):
    hidden = 4096
    x = adversarial(48, hidden, torch.bfloat16, 61, bi_device)
    w = weight(hidden, torch.bfloat16, 62, bi_device)
    expected = build(x, w, training=True)[1]()
    got = build(x.view(4, 12, hidden), w, training=True)[1]()
    assert_bitwise({name: value.reshape(48, -1) for name, value in got.items()}, expected, "rank-3 input")


def test_kernel_row_strides(bi_device):
    """The kernel addresses rows through independent X and Y row strides."""
    from cudnn.norm.batch_invariant.kernel import build as build_kernel

    hidden, rows = 4096, 48
    base = adversarial(2 * rows, 2 * hidden, torch.bfloat16, 63, bi_device)
    x = base[::2, :hidden]  # row stride 4 * hidden elements
    w = weight(hidden, torch.bfloat16, 64, bi_device)
    y_ref, _ = exact(x.contiguous(), w)
    y_store = torch.full((rows, 3 * hidden), float("nan"), dtype=torch.bfloat16, device=bi_device)
    schedule, compiled = build_kernel(rows, hidden, "bf16", "bf16", "bf16", False, bi_device.index)
    compiled.execute(
        x.data_ptr(), w.data_ptr(), y_store.data_ptr(), 0, rows, x.stride(0), y_store.stride(0), EPS, schedule.grid, torch.cuda.current_stream().cuda_stream
    )
    assert_bitwise({"y": y_store[:, :hidden].contiguous()}, {"y": y_ref}, "strided rows")
    assert torch.isnan(y_store[:, hidden:].float()).all(), "the kernel wrote outside its rows"


@graphs("hidden", KNOWN_HIDDEN, KNOWN_HIDDEN[:1])
@pytest.mark.parametrize("training", [False, True], ids=["inference", "training"])
def test_known_bytes(bi_device, hidden, training, residual, quant):
    x = adversarial(37, hidden, torch.bfloat16, 71, bi_device)
    w = weight(hidden, torch.bfloat16, 72, bi_device)
    r = _residual(x, 73, residual)
    if quant in BLOCK_LAYOUTS:
        # The raw buffers, the 128x4 layout's padding included.
        run = build_block_quant(x, w, recipe=quant, residual=r, training=training)[1]
        expected = exact_block_quant(x, w, recipe=quant, residual=r, training=training)
    else:
        run, expected = _build(x, r, w, quant, training=training)[1], _expected(x, r, w, training, quant)
    out = assert_replays(run)
    assert_bitwise(out, expected, "exact model")
    op = ("add_rmsnorm" if residual else "rmsnorm") + (f"_{quant}" if quant else "")
    inputs = {"x": x, "w": w} if r is None else {"x": x, "residual": r, "w": w}
    assert_golden(f"batch_invariant_{op}_bf16_h{hidden}_{'training' if training else 'inference'}", inputs, out, baseline_dir=GOLDENS)
