# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""RMSNorm with Y block-scale quantized (NVFP4, MXFP4, MXFP8) under the BATCH_INVARIANT note.

The graph is ``rmsnorm`` (optionally after a residual add), an optional ``mul`` of Y by the NVFP4 global scale, then
``block_scale_quantize`` along the last axis. The codes and scale bytes are those of the batch-invariant quantizer
classes (``nvfp4.quant``, ``mxfp4.quant``, ``mxfp8.quant``) over Y in its declared dtype, so every check compares the
fused graph byte for byte, padding of the 128x4 scale layout included, with the RMSNorm class's exact Y quantized by
the standalone quantizers of ``cudnn.ops``.
"""

import pytest
import torch

import cudnn
from bi_rmsnorm_utils import (
    adversarial,
    assert_placements,
    build,
    build_block_quant,
    exact_block_quant,
    qk_view,
    quantize_blocks,
    staging_placements,
    weight,
)
from determinism_utils import assert_bitwise, assert_replays

pytestmark = pytest.mark.L0

ROWS = 135  # not a multiple of 128: the 128x4 layout pads the last row tile
RECIPES = [
    pytest.param("nvfp4", True, id="nvfp4-gs"),
    pytest.param("nvfp4", False, id="nvfp4"),
    pytest.param("mxfp4", False, id="mxfp4"),
    pytest.param("mxfp8", False, id="mxfp8"),
]
CASES = [
    pytest.param(4096, torch.bfloat16, id="bf16-h4096"),
    pytest.param(160, torch.float16, id="fp16-h160-padded-scale-columns"),
    pytest.param(2048, torch.float32, id="fp32-h2048-4-element-granules"),
    pytest.param(64, torch.bfloat16, id="bf16-h64-rows-share-warps"),
    pytest.param(65536, torch.bfloat16, id="bf16-h65536-cluster"),
]


def _inputs(rows, hidden, dtype, seed, device):
    return adversarial(rows, hidden, dtype, seed, device), weight(hidden, dtype, seed + 1, device)


LAYOUTS = ["128x4", "linear"]
#: Every recipe in both layouts for the first input case, and every other input case under the first recipe in the
#: 128x4 layout; the L1 sweep (``test_bi_rmsnorm_quant_sweeps.py``) runs every combination.
STANDALONE_CASES = [pytest.param(*CASES[0].values, *r.values, layout, id=f"{CASES[0].id}-{r.id}-{layout}") for r in RECIPES for layout in LAYOUTS] + [
    pytest.param(*c.values, *RECIPES[0].values, LAYOUTS[0], id=f"{c.id}-{RECIPES[0].id}-{LAYOUTS[0]}") for c in CASES[1:]
]


@pytest.mark.parametrize("hidden,dtype,recipe,global_scale,layout", STANDALONE_CASES)
def test_matches_the_standalone_quantizer(bi_device, hidden, dtype, recipe, global_scale, layout):
    """Codes, scale bytes (all of the buffer) and the inverse RMS are those of the exact Y quantized by ``cudnn.ops``;
    replays reproduce them."""
    check_standalone_quantizer(bi_device, hidden, dtype, recipe, global_scale, layout)


def check_standalone_quantizer(device, hidden, dtype, recipe, global_scale, layout):
    """The graph's codes, scale bytes and inverse RMS, over replays, against the exact Y quantized by ``cudnn.ops``."""
    x, w = _inputs(ROWS, hidden, dtype, 11, device)
    graph, run = build_block_quant(x, w, recipe=recipe, global_scale=global_scale, layout=layout, training=True)
    assert graph.selected_engine.name == "batch_invariant_rmsnorm"
    got = assert_replays(run)
    assert_bitwise(got, exact_block_quant(x, w, recipe=recipe, global_scale=global_scale, layout=layout), f"{recipe} {layout}")


@pytest.mark.parametrize("recipe,global_scale", RECIPES)
def test_bf16_leaf_and_y_output(bi_device, recipe, global_scale):
    """With Y declared BF16 and also an output, Y has the bytes of the RMSNorm graph that stores it, and Q quantizes
    that Y."""
    x, w = _inputs(ROWS, 4096, torch.bfloat16, 21, bi_device)
    fused = build_block_quant(x, w, recipe=recipe, global_scale=global_scale, leaf=torch.bfloat16, y_output=True, training=True)[1]()
    unfused = build(x, w, training=True)[1]()
    assert_bitwise({"y": fused["y"], "rstd": fused["rstd"]}, unfused, "fused Y vs RMSNorm")
    assert_bitwise({k: fused[k] for k in ("q", "sf")}, quantize_blocks(unfused["y"], recipe, "128x4", global_scale=global_scale), "fused vs quantized Y")


@pytest.mark.parametrize("gs", [1.0, 2.0**-7, 448.0 * 6 / 3.5, 1e5, 2.0**100, 2.0**110, 2.0**-110])
def test_global_scale_values(bi_device, gs):
    """The NVFP4 global scale is read at execute: one plan quantizes with every bound value, saturating ones included,
    and scales whose reciprocal leaves ``[2^-100, 2^100]``, which the kernel encodes with ``div.rn`` itself."""
    x, w = _inputs(ROWS, 2048, torch.bfloat16, 31, bi_device)
    run = build_block_quant(x, w, recipe="nvfp4")[1]
    assert_bitwise(run(gs=gs), exact_block_quant(x, w, recipe="nvfp4", gs=gs, training=False), f"gs {gs}")


def test_in_range_reciprocal_is_div_rn(bi_device):
    """The kernel's reciprocal of the NVFP4 encode scale has the bits of ``div.rn(1, d)`` for every FP32 ``d`` with
    ``|d|`` in ``[2^-125, 2^125)``, and at ``d = +0`` the value that ``fmin(., FLT_MAX)`` turns into FLT_MAX."""
    import cutlass
    import cutlass.cute as cute
    from cutlass import Float32, Int32, Int64

    from cudnn.norm.batch_invariant.kernel import RN, _reciprocal

    @cute.kernel
    def kernel(first: Int32, sign: Int32, ref_addr: Int64, got_addr: Int64, n: Int32):
        tid, _, _ = cute.arch.thread_idx()
        bid, _, _ = cute.arch.block_idx()
        i = bid * 256 + tid
        if i < n:
            d = cutlass.Vector.from_elements((Int32((first + i) | sign),), Int32).bitcast(Float32)[0]
            ref = cute.make_tensor(cute.make_ptr(Float32, ref_addr, cute.AddressSpace.gmem), cute.make_layout(n))
            got = cute.make_tensor(cute.make_ptr(Float32, got_addr, cute.AddressSpace.gmem), cute.make_layout(n))
            ref[i] = cute.math.div(Float32(1.0), d, rounding=RN)
            got[i] = _reciprocal(d)

    @cute.jit
    def launch(first: Int32, sign: Int32, ref_addr: Int64, got_addr: Int64, n: Int32):
        kernel(first, sign, ref_addr, got_addr, n).launch(grid=[(n + 255) // 256, 1, 1], block=[256, 1, 1])

    chunk = 1 << 26
    ref = torch.empty(chunk, dtype=torch.float32, device=bi_device)
    got = torch.empty(chunk, dtype=torch.float32, device=bi_device)
    run = cute.compile(launch, Int32(0), Int32(0), Int64(ref.data_ptr()), Int64(got.data_ptr()), Int32(chunk))
    begin, end = (127 - 125) << 23, (127 + 125) << 23
    for sign in (0, -(1 << 31)):
        for first in range(begin, end, chunk):
            n = min(chunk, end - first)
            run(Int32(first), Int32(sign), Int64(ref.data_ptr()), Int64(got.data_ptr()), Int32(n))
            mismatched = (ref[:n].view(torch.int32) != got[:n].view(torch.int32)).sum().item()
            assert mismatched == 0, f"{mismatched} reciprocals differ from div.rn from bits {first | (sign & 0xFFFFFFFF):#x}"
    run(Int32(0), Int32(0), Int64(ref.data_ptr()), Int64(got.data_ptr()), Int32(1))
    top = torch.tensor(torch.finfo(torch.float32).max, device=bi_device)
    assert torch.equal(torch.fmin(got[:1], top), torch.fmin(ref[:1], top))


@pytest.mark.parametrize("recipe,global_scale", [pytest.param("nvfp4", True, id="nvfp4-gs"), pytest.param("mxfp8", False, id="mxfp8")])
def test_residual_add(bi_device, recipe, global_scale):
    """``add_rmsnorm_fp4quant``: the sum is written out, and Q quantizes the norm of the sum."""
    x, w = _inputs(ROWS, 4096, torch.bfloat16, 41, bi_device)
    r = adversarial(ROWS, 4096, torch.bfloat16, 43, bi_device)
    got = build_block_quant(x, w, recipe=recipe, global_scale=global_scale, residual=r, training=True)[1]()
    assert_bitwise(got, exact_block_quant(x, w, recipe=recipe, global_scale=global_scale, residual=r), f"add + RMSNorm + {recipe}")


@pytest.mark.parametrize("layout", ["128x4", "linear"])
def test_rows_are_batch_invariant(bi_device, layout):
    """A row's codes and scale bytes do not depend on the rows around it: reordered, duplicated and truncated batches
    and changed neighbours give the row's bytes, in either scale layout."""
    x, w = _inputs(ROWS, 4096, torch.bfloat16, 51, bi_device)
    full = exact_block_quant(x, w, layout="linear", training=False)
    for index in ([129, 0, 129, 134, 17], slice(129, 130), slice(0, 64)):
        rows = x[index]
        got = build_block_quant(rows, w, layout=layout)[1]()
        expected = exact_block_quant(rows, w, layout=layout, training=False)
        assert_bitwise(got, expected, f"rows {index}")
        linear = got if layout == "linear" else build_block_quant(rows, w, layout="linear")[1]()
        assert torch.equal(linear["q"], full["q"][index]) and torch.equal(linear["sf"].view(-1, 256), full["sf"].view(ROWS, 256)[index])


def test_overrides(bi_device):
    """A plan built with shape overrides quantizes any leading row count, padding of the 128x4 scale bytes included."""
    x, w = _inputs(ROWS, 2048, torch.bfloat16, 61, bi_device)
    run = build_block_quant(x, w, recipe="nvfp4", training=True, override=True)[1]
    for rows in (1, 3, 64, 128, 129, ROWS):
        expected = exact_block_quant(x[:rows], w, recipe="nvfp4")
        assert_bitwise(run(rows), expected, f"{rows} rows")
    # The scale bytes must follow X's row count: kept at the declared rows, they no longer describe the rows written.
    with pytest.raises(ValueError, match="row count"):
        run(64, keep_sf=True)


def test_head_views(bi_device):
    """X read as heads of a fused projection (a token stride and a head stride): every head is a row of the quantize."""
    tokens, heads, head_dim = 33, 8, 128
    fused = adversarial(tokens, (heads + 2) * head_dim, torch.bfloat16, 71, bi_device)
    x = qk_view(fused, 1, heads, head_dim)
    w = weight(head_dim, torch.bfloat16, 72, bi_device)
    got = build_block_quant(x, w, recipe="mxfp8")[1]()
    assert_bitwise(got, exact_block_quant(x, w, recipe="mxfp8", training=False), "head views")


@pytest.mark.parametrize("recipe,residual", [("nvfp4", False), ("mxfp4", False), ("nvfp4", True)], ids=["nvfp4", "mxfp4", "nvfp4-add"])
def test_placements_compute_the_class(bi_device, recipe, residual):
    """Placements that stage rows, read them back from shared memory (with the residual add, the sum the fold wrote
    over the staged X), and hold several rows per warp or per CTA give the bytes of the standalone quantizer."""
    assert_placements(bi_device, ROWS, 4096, torch.bfloat16, staging_placements, residual=residual, quant=recipe)


@pytest.mark.parametrize("recipe,global_scale", RECIPES[:1] + RECIPES[2:])
def test_known_bytes(bi_device, recipe, global_scale):
    """The codes and scale bytes of a fixed input match the committed golden of this runtime."""
    from pathlib import Path

    from determinism_utils import assert_golden

    x, w = _inputs(37, 4096, torch.bfloat16, 71, bi_device)
    out = assert_replays(build_block_quant(x, w, recipe=recipe, global_scale=global_scale, training=True)[1])
    assert_bitwise(out, exact_block_quant(x, w, recipe=recipe, global_scale=global_scale), "exact model")
    assert_golden(f"batch_invariant_rmsnorm_{recipe}_bf16_h4096_training", {"x": x, "w": w}, out, baseline_dir=Path(__file__).with_name("goldens"))


def _declined_graph(case):
    hidden, rows = 256, 8
    graph = cudnn.pygraph(intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)
    xt = graph.tensor(name="X", dim=[rows, hidden], stride=[hidden, 1], data_type=torch.bfloat16)
    wt = graph.tensor(name="W", dim=[1, hidden], stride=[hidden, 1], data_type=torch.bfloat16)
    eps = graph.tensor_like(torch.full((1, 1), 1e-6), name="epsilon")
    y, _ = graph.rmsnorm(norm_forward_phase=cudnn.norm_forward_phase.INFERENCE, input=xt, scale=wt, bias=None, epsilon=eps)
    source = y
    if case in ("mx-after-mul", "div-global-scale", "bf16-global-scaled-y"):
        st = graph.tensor(name="gs", dim=[1, 1], stride=[1, 1], data_type=torch.float32)
        source = graph.div(a=y, b=st) if case == "div-global-scale" else graph.mul(a=y, b=st)
        if case == "bf16-global-scaled-y":
            source.set_data_type(cudnn.data_type.BFLOAT16)
    block = 32 if case in ("mx-after-mul", "e5m2-mx") else 16
    kwargs = {"transpose": True, "axis": 0} if case == "column-quantize" else {}
    if case == "bf16-quantize":
        kwargs = {"compute_data_type": cudnn.data_type.BFLOAT16}
    q, sf = graph.block_scale_quantize(source, block_size=block, **kwargs)
    q.set_output(True).set_data_type(cudnn.data_type.FP8_E5M2 if case == "e5m2-mx" else cudnn.data_type.FP4_E2M1)
    sf.set_output(True).set_data_type(cudnn.data_type.FP8_E8M0 if block == 32 or case == "nvfp4-ue8m0" else cudnn.data_type.FP8_E4M3)
    return graph


@pytest.mark.parametrize("case", ["mx-after-mul", "div-global-scale", "bf16-global-scaled-y", "bf16-quantize", "e5m2-mx", "column-quantize", "nvfp4-ue8m0"])
def test_unsupported_block_quantization_raises(bi_device, case):
    graph = _declined_graph(case)
    graph.select_numeric_notes([cudnn.numerical_note.BATCH_INVARIANT])
    with pytest.raises(cudnn.cudnnGraphNotSupportedError, match="batch_invariant_rmsnorm"):
        graph.build([cudnn.heur_mode.A])


def test_head_major_linear_scale_bytes_are_declined(bi_device):
    """Linear scale bytes of QK-norm heads are rows ``token * heads + head`` of ``hidden / block`` bytes, packed; a
    declaration that orders them by head first is declined rather than written in the packed order."""
    tokens, heads, hidden = 4, 2, 256
    nb = hidden // 16
    graph = cudnn.pygraph(intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)
    xt = graph.tensor(name="X", dim=[tokens, heads, hidden], stride=[heads * hidden, hidden, 1], data_type=torch.bfloat16)
    wt = graph.tensor(name="W", dim=[1, 1, hidden], stride=[hidden, hidden, 1], data_type=torch.bfloat16)
    eps = graph.tensor_like(torch.full((1, 1, 1), 1e-6), name="epsilon")
    y, _ = graph.rmsnorm(norm_forward_phase=cudnn.norm_forward_phase.INFERENCE, input=xt, scale=wt, bias=None, epsilon=eps)
    q, sf = graph.block_scale_quantize(y, block_size=16)
    q.set_output(True).set_data_type(cudnn.data_type.FP4_E2M1)
    sf.set_output(True).set_data_type(cudnn.data_type.FP8_E4M3).set_dim([tokens, heads, nb]).set_stride([nb, tokens * nb, 1])
    graph.select_numeric_notes([cudnn.numerical_note.BATCH_INVARIANT])
    with pytest.raises(cudnn.cudnnGraphNotSupportedError, match="packed linear scale bytes"):
        graph.build([cudnn.heur_mode.A])


def test_without_the_note_no_frontend_engine_serves_the_quantize(bi_device):
    """Without the note, no frontend norm engine takes the RMSNorm + block-scale quantize graph: the backend serves it as
    before, or nothing does."""
    x, w = _inputs(128, 1024, torch.bfloat16, 81, bi_device)
    try:
        graph, _ = build_block_quant(x, w, recipe="mxfp8", layout="linear", note=False)
    except (cudnn.cudnnGraphNotSupportedError, RuntimeError) as exc:
        # The backend finalizes the quantize when it builds; a rejection there is its verdict, not a frontend engine's.
        assert "batch_invariant_rmsnorm" not in str(exc)
        pytest.skip(f"the backend does not build the RMSNorm + MXFP8 graph: {exc}")
    assert graph.selected_engine is None or graph.selected_engine.name not in ("batch_invariant_rmsnorm", "norm_fprop_sm100", "norm_fprop_sm90")
