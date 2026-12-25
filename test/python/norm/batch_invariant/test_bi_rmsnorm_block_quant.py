# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""RMSNorm with Y block-scale quantized (NVFP4 over blocks of 16 or 32, MXFP4, MXFP8, 1x128 FP8) under the BATCH_INVARIANT
note.

The graph is ``rmsnorm`` (optionally after a residual add), then ``block_scale_quantize`` of Y along the last axis,
NVFP4 with or without its ``global_scale`` input. The codes and scale bytes are those of the batch-invariant quantizer
classes (``nvfp4.quant``, ``mxfp4.quant``, ``mxfp8.quant``) over Y in its declared dtype, so every check compares the
fused graph byte for byte, padding of the 128x4 scale layout included, with the RMSNorm class's exact Y quantized by
the standalone quantizers of ``cudnn.ops``; NVFP4 over blocks of 32 has no standalone quantizer, and its reference is
the CPU model of the NVFP4 chain (``bi_rmsnorm_utils.nvfp4_blocks``), which has the standalone quantizer's bytes over
blocks of 16. The graph may also store the virtual Y through a pointwise identity, and quantize Y twice, once per scale
layout, writing the codes once. The 1x128 FP8 recipe (FP32 scales, by row or by column) has no standalone quantizer
either: its codes and scales, padding of the column layout included, are compared with the exact model of its spec
functions (``bi_rmsnorm_utils.quantize_fp8_1x128``), and its values with an FP64 evaluation of its formula. Replays,
batch invariance, training against inference, row counts through overrides and the known bytes of the block-scaled
graphs run in the determinism harness (``test_bi_rmsnorm_determinism.py``).
"""

import pytest
import torch

import cudnn
from bi_rmsnorm_utils import (
    BLOCK_RECIPES,
    EPS,
    SCALE_LAYOUTS,
    adversarial,
    assert_placements,
    build,
    build_add,
    build_block_quant,
    column_pitch,
    exact,
    exact_block_quant,
    nvfp4_blocks,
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
    pytest.param("nvfp4_b32", True, id="nvfp4_b32-gs"),
    pytest.param("nvfp4_b32", False, id="nvfp4_b32"),
    pytest.param("mxfp4", False, id="mxfp4"),
    pytest.param("mxfp8", False, id="mxfp8"),
    pytest.param("fp8_1x128", False, id="fp8-1x128"),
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
#: Inputs of the 1x128 FP8 recipe, whose blocks span 16 lanes of 8-element granules or a warp of 4-element ones: one
#: CTA, 4-element granules, two rows per warp, lanes that hold one granule more than others, and a cluster row.
FP8_1X128_CASES = [
    CASES[0],
    CASES[2],
    pytest.param(128, torch.bfloat16, id="bf16-h128-rows-share-warps"),
    pytest.param(384, torch.bfloat16, id="bf16-h384-uneven-lanes"),
    CASES[4],
]


def sweep(cases, recipes, name="{case}-{recipe}-{layout}"):
    """``hidden, dtype, recipe, global_scale, layout`` over every case, recipe and layout of the recipe whose rows are
    whole blocks, with ids ``name``."""
    return [
        pytest.param(*c.values, *r.values, layout, id=name.format(case=c.id, recipe=r.id, layout=layout))
        for c in cases
        for r in recipes
        for layout in SCALE_LAYOUTS[r.values[0]]
        if c.values[0] % BLOCK_RECIPES[r.values[0]][0] == 0
    ]


#: Every recipe in its layouts for the first input case; every other input case under the first recipe in the 128x4
#: layout, and under the 1x128 recipe in the column layout. The L1 sweep (``test_bi_rmsnorm_quant_sweeps.py``) runs
#: every combination.
STANDALONE_CASES = (
    sweep(CASES[:1], RECIPES)
    + [pytest.param(*c.values, *RECIPES[0].values, LAYOUTS[0], id=f"{c.id}-{RECIPES[0].id}-{LAYOUTS[0]}") for c in CASES[1:]]
    + [pytest.param(*c.values, *RECIPES[-1].values, "column", id=f"{c.id}-{RECIPES[-1].id}-column") for c in FP8_1X128_CASES[1:]]
)


@pytest.mark.parametrize("hidden,dtype,recipe,global_scale,layout", STANDALONE_CASES)
def test_matches_the_standalone_quantizer(bi_device, hidden, dtype, recipe, global_scale, layout):
    """Codes, scales (all of the buffer) and the inverse RMS are those of the exact Y quantized by ``cudnn.ops`` (NVFP4
    over blocks of 32: by the model of the NVFP4 chain; 1x128 FP8: by the exact model of its spec); replays reproduce
    them."""
    check_standalone_quantizer(bi_device, hidden, dtype, recipe, global_scale, layout)


def check_standalone_quantizer(device, hidden, dtype, recipe, global_scale, layout):
    """The graph's codes, scales and inverse RMS, over replays, against the exact Y quantized by ``cudnn.ops`` (or the
    model of the NVFP4 chain, or the exact model of the 1x128 FP8 recipe and, within its rounding bounds, an FP64
    evaluation of its formula)."""
    x, w = _inputs(ROWS, hidden, dtype, 11, device)
    graph, run = build_block_quant(x, w, recipe=recipe, global_scale=global_scale, layout=layout, training=True)
    assert graph.selected_engine.name == "batch_invariant_rmsnorm"
    got = assert_replays(run)
    assert_bitwise(got, exact_block_quant(x, w, recipe=recipe, global_scale=global_scale, layout=layout), f"{recipe} {layout}")
    if BLOCK_RECIPES[recipe][2] == cudnn.data_type.FLOAT:
        assert_fp8_1x128_close(exact(x, w, out_dtype=torch.float32)[0], got["q"], got["sf"], layout)


def _scales_by_row(sf, rows, blocks, layout):
    """The ``[rows, blocks]`` FP32 scales of a flat buffer in ``layout``."""
    return sf.view(blocks, -1)[:, :rows].t() if layout == "column" else sf.view(rows, blocks)


def assert_fp8_1x128_close(leaves, q, sf, layout):
    """The 1x128 FP8 codes and scales of finite ``leaves`` (Y in its declared dtype) against the recipe's formula in
    FP64: each scale within half an FP32 ulp of ``max(amax, 1e-4) / 448``, and each decoded code within half the E4M3
    code spacing of the leaf (relative 2^-4, at least half the subnormal step 2^-9 times the scale), saturated at 448
    times the scale."""
    rows, hidden = leaves.reshape(-1, leaves.shape[-1]).shape
    y = leaves.reshape(rows, hidden // 128, 128).double()
    a = y.abs().amax(-1).clamp(min=float(torch.tensor(1e-4, dtype=torch.float32)))
    scale = _scales_by_row(sf, rows, hidden // 128, layout).double()
    ulp = torch.finfo(torch.float32).eps * torch.exp2(torch.floor(torch.log2(a / 448)))
    assert ((scale - a / 448).abs() <= ulp / 2).all(), "1x128 scales are far from max(amax, 1e-4) / 448"
    scaled = (y * 448 / a[..., None]).clamp(-448, 448)
    codes = q.reshape(rows, hidden // 128, 128).view(torch.float8_e4m3fn).double()
    # Half the code spacing, and the two roundings of mul.rn(leaf, div.rn(448, a)) relative to the leaf's scaled value.
    assert ((codes - scaled).abs() <= (scaled.abs() / 16 + 2**-10) * (1 + 2**-18)).all(), "1x128 codes are far from the FP64 formula"
    # The leaf's scaled value is within rounding of the decoded code times the scale, so the block decodes.
    assert ((codes * scale[..., None] - y).abs() <= (y.abs() / 16 + scale[..., None] * 2**-10) * (1 + 1e-5)).all()


@pytest.mark.parametrize("recipe,global_scale", RECIPES)
def test_bf16_leaf_and_y_output(bi_device, recipe, global_scale):
    """With Y declared BF16 and also an output, Y has the bytes of the RMSNorm graph that stores it, and Q quantizes
    that Y."""
    x, w = _inputs(ROWS, 4096, torch.bfloat16, 21, bi_device)
    fused = build_block_quant(x, w, recipe=recipe, global_scale=global_scale, leaf=torch.bfloat16, y_output=True, training=True)[1]()
    unfused = build(x, w, training=True)[1]()
    assert_bitwise({"y": fused["y"], "rstd": fused["rstd"]}, unfused, "fused Y vs RMSNorm")
    layout = SCALE_LAYOUTS[recipe][0]
    assert_bitwise({k: fused[k] for k in ("q", "sf")}, quantize_blocks(unfused["y"], recipe, layout, global_scale=global_scale), "fused vs quantized Y")


#: NVFP4 global scales bound at execute: an ordinary one and one that saturates every scale byte (L0), then scales far
#: from one, including one whose scale bytes all flush to zero (L1, ``test_bi_rmsnorm_quant_sweeps.py``).
GLOBAL_SCALES = [448.0 * 6 / 3.5, 2.0**110, 1.0, 2.0**-7, 1e5, 2.0**100, 2.0**-110]


@pytest.mark.parametrize("gs", GLOBAL_SCALES[:2])
def test_global_scale_values(bi_device, gs):
    """The NVFP4 global scale is read at execute: one plan quantizes with every bound value (the encode-scale table is
    filled from it), saturating ones included."""
    check_global_scale(bi_device, gs)


def check_global_scale(device, gs, recipe="nvfp4"):
    """The codes and scale bytes of one plan of ``recipe`` (an NVFP4 chain), bound to the global scale ``gs``, against
    the exact model."""
    x, w = _inputs(ROWS, 2048, torch.bfloat16, 31, device)
    run = build_block_quant(x, w, recipe=recipe)[1]
    assert_bitwise(run(gs=gs), exact_block_quant(x, w, recipe=recipe, gs=gs, training=False), f"{recipe} gs {gs}")


def test_nvfp4_model_matches_the_standalone_quantizer(bi_device):
    """The CPU model of the NVFP4 chain (``nvfp4_blocks``), the reference of NVFP4 over blocks of 32, which no standalone
    quantizer computes, has at blocks of 16 the bytes of ``nvfp4_quantize_forward``: over the exact Y of adversarial
    rows, under global scales that keep, saturate and flush the scale bytes."""
    x, w = _inputs(ROWS, 4096, torch.bfloat16, 35, bi_device)
    y, _ = exact(x, w, out_dtype=torch.float32)
    for gs in (0.75, GLOBAL_SCALES[1], GLOBAL_SCALES[-1]):
        q, sf = cudnn.ops.nvfp4_quantize_forward(y, gs, sf_layout="linear")
        assert_bitwise(nvfp4_blocks(y, 16, gs), {"q": q.view(torch.uint8).reshape(ROWS, -1), "sf": sf.view(torch.uint8).reshape(-1)}, f"gs {gs}")


#: Stored copies of Y: the dtype Y is declared in (the quantization's leaf) and the dtype of the identity that copies it.
COPIES = [
    pytest.param(torch.float32, torch.bfloat16, id="fp32-leaf-bf16-copy"),
    pytest.param(torch.float32, torch.float16, id="fp32-leaf-fp16-copy"),
    pytest.param(torch.float32, torch.float32, id="fp32-leaf-fp32-copy"),
    pytest.param(torch.bfloat16, torch.float32, id="bf16-leaf-fp32-copy"),
]


@pytest.mark.parametrize(
    "leaf,copy,recipe",
    [pytest.param(*c.values, "nvfp4", id=c.id) for c in COPIES]
    + [pytest.param(torch.float32, torch.bfloat16, "fp8_1x128", id="fp32-leaf-bf16-copy-fp8-1x128")],
)
def test_y_copy(bi_device, leaf, copy, recipe):
    """A pointwise identity of the virtual Y stores Y converted from its declared dtype: from an FP32 Y, the bytes of the
    RMSNorm graph that stores Y in the copy's dtype. The codes and scales still quantize the declared Y, with the bytes
    of the graph without the copy (for the 1x128 FP8 recipe, its FP32 scales by column)."""
    x, w = _inputs(ROWS, 4096, torch.bfloat16, 25, bi_device)
    fused = build_block_quant(x, w, recipe=recipe, leaf=leaf, y_copy=copy, training=True)[1]()
    assert_bitwise(fused, exact_block_quant(x, w, recipe=recipe, leaf=leaf, y_copy=copy), "exact model")
    alone = build_block_quant(x, w, recipe=recipe, leaf=leaf, training=True)[1]()
    assert_bitwise({k: fused[k] for k in alone}, alone, "with and without the copy")
    if leaf == torch.float32:
        unfused = build(x, w, training=True, out_dtype=copy)[1]()
        assert_bitwise({"y": fused["y"], "rstd": fused["rstd"]}, unfused, "the copy vs the RMSNorm graph that stores Y")


#: Two quantizes of Y, one per scale layout, in node order (the first writes the codes): rows of whole column tiles,
#: and rows of 10 and 5 blocks, whose 128x4 bytes take padding columns and whose linear bytes go out one at a time.
BOTH_LAYOUTS = [
    pytest.param(4096, torch.bfloat16, "nvfp4", ("128x4", "linear"), id="bf16-h4096-nvfp4-128x4-first"),
    pytest.param(160, torch.float16, "nvfp4", ("linear", "128x4"), id="fp16-h160-nvfp4-linear-first"),
    pytest.param(160, torch.float16, "mxfp8", ("128x4", "linear"), id="fp16-h160-mxfp8-128x4-first"),
]


@pytest.mark.parametrize("hidden,dtype,recipe,layouts", BOTH_LAYOUTS)
def test_both_scale_layouts(bi_device, hidden, dtype, recipe, layouts):
    """Two quantizes of Y that differ only in their scale layout write the codes once and the scale bytes in both
    layouts: the codes and each layout's whole buffer, padding included, are those of the graph of that layout alone,
    whichever quantize writes the codes."""
    x, w = _inputs(ROWS, hidden, dtype, 27, bi_device)
    fused = build_block_quant(x, w, recipe=recipe, layout=layouts, training=True)[1]()
    tiled, linear = (build_block_quant(x, w, recipe=recipe, layout=layout, training=True)[1]() for layout in ("128x4", "linear"))
    assert_bitwise(fused, {**tiled, "sf_linear": linear["sf"]}, "both layouts vs each alone")
    assert_bitwise({"q": linear["q"]}, {"q": tiled["q"]}, "the codes of either layout")
    assert_bitwise(fused, exact_block_quant(x, w, recipe=recipe, layout=layouts), "exact model")


@pytest.mark.parametrize("fp32_sum", [False, True], ids=["rounded-sum", "fp32-sum"])
def test_residual_add_copy_and_both_layouts_in_place(bi_device, fp32_sum):
    """The residual add with every output of the fused graph: the sum written over the residual and a BF16 copy of Y
    over X in place, the codes and the scale bytes in both layouts; over the FP32 sum too, whose identity is a node
    apart from the identity of Y."""
    x, w = _inputs(ROWS, 4096, torch.bfloat16, 45, bi_device)
    r = adversarial(ROWS, 4096, torch.bfloat16, 47, bi_device)
    kw = dict(recipe="nvfp4", layout=("128x4", "linear"), y_copy=torch.bfloat16, residual=r, fp32_sum=fp32_sum)
    run = build_block_quant(x, w, training=True, **kw)[1]
    expected = exact_block_quant(x, w, **kw)
    assert_bitwise(run(), expected, "separate outputs")
    assert_bitwise(run(in_place=True), expected, "in place")


def test_overrides_with_both_layouts_and_a_copy(bi_device):
    """A plan built with shape overrides writes the copy of Y and both scale layouts for any leading row count; the
    linear scale bytes, like the 128x4 ones, must follow X's row count."""
    x, w = _inputs(ROWS, 2048, torch.bfloat16, 63, bi_device)
    kw = dict(recipe="nvfp4", layout=("128x4", "linear"), y_copy=torch.bfloat16)
    run = build_block_quant(x, w, training=True, override=True, **kw)[1]
    for rows in (1, 129, ROWS):
        assert_bitwise(run(rows), exact_block_quant(x[:rows], w, **kw), f"{rows} rows")
    with pytest.raises(ValueError, match="linear"):
        run(64, keep_sf="linear")


@pytest.mark.parametrize(
    "recipe,global_scale",
    [pytest.param("nvfp4", True, id="nvfp4-gs"), pytest.param("mxfp8", False, id="mxfp8"), pytest.param("fp8_1x128", False, id="fp8-1x128")],
)
def test_residual_add(bi_device, recipe, global_scale):
    """``add_rmsnorm_fp4quant``: the sum is written out, and Q quantizes the norm of the sum."""
    x, w = _inputs(ROWS, 4096, torch.bfloat16, 41, bi_device)
    r = adversarial(ROWS, 4096, torch.bfloat16, 43, bi_device)
    got = build_block_quant(x, w, recipe=recipe, global_scale=global_scale, residual=r, training=True)[1]()
    assert_bitwise(got, exact_block_quant(x, w, recipe=recipe, global_scale=global_scale, residual=r), f"add + RMSNorm + {recipe}")


@pytest.mark.parametrize("recipe", ["nvfp4", "fp8_1x128"])
def test_overrides(bi_device, recipe):
    """A plan built with shape overrides quantizes any leading row count, padding of the 128x4 scale bytes included;
    FP32 scales laid out by column take the column stride of each row count, and their padding rows."""
    x, w = _inputs(ROWS, 2048, torch.bfloat16, 61, bi_device)
    run = build_block_quant(x, w, recipe=recipe, training=True, override=True)[1]
    for rows in (1, 3, 64, 128, 129, ROWS):
        expected = exact_block_quant(x[:rows], w, recipe=recipe)
        assert_bitwise(run(rows), expected, f"{rows} rows")
    # The scale bytes must follow X's row count: kept at the declared rows, they no longer describe the rows written.
    with pytest.raises(ValueError, match="row count"):
        run(64, keep_sf=True)


def test_column_scales_take_the_column_stride_of_their_rows(bi_device):
    """Under an override, FP32 scales laid out by column must step their columns at the overridden row count rounded
    up to 4: a column stride of the declared count, or of the rows unpadded, is rejected before anything is written."""
    x, w = _inputs(64, 1024, torch.bfloat16, 63, bi_device)
    graph, _ = build_block_quant(x, w, recipe="fp8_1x128", override=True)
    xt, q, sf = (graph.find_tensor(name) for name in ("X", "quantize0::Y", "quantize0::scale"))
    wt, et = graph.find_tensor("scale"), graph.find_tensor("epsilon")
    rows = 6
    buf = torch.full((8 * 64,), 0x5A, dtype=torch.uint8, device=bi_device).view(torch.float32)
    pack = {xt: x[:rows], wt: w.view(1, -1), et: torch.full((1, 1), EPS), q: torch.empty(rows, 1024, dtype=torch.uint8, device=bi_device), sf: buf}
    for stride in (column_pitch(64), rows):
        with pytest.raises(ValueError, match="column stride"):
            graph.execute(
                pack,
                torch.empty(0, dtype=torch.uint8, device=bi_device),
                override_uids=[xt.get_uid(), q.get_uid(), sf.get_uid()],
                override_shapes=[[rows, 1024], [rows, 1024], [rows, 8]],
                override_strides=[[1024, 1], [1024, 1], [1, stride]],
            )
    assert (buf.view(torch.uint8) == 0x5A).all(), "a rejected execute wrote scales"


def _batched_quantize(sf_strides, override=False):
    """MXFP8 of a ``[2, 128, 128]`` X, its scale bytes ``[2, 128, 4]`` in the 128x4 layout at ``sf_strides``: the built
    graph and its tensors."""
    graph = cudnn.pygraph(intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT, is_override_shape_enabled=override)
    xt = graph.tensor(name="X", dim=[2, 128, 128], stride=[128 * 128, 128, 1], data_type=torch.bfloat16)
    wt = graph.tensor(name="W", dim=[1, 1, 128], stride=[128, 128, 1], data_type=torch.bfloat16)
    eps = graph.tensor_like(torch.full((1, 1, 1), 1e-6), name="epsilon")
    y, _ = graph.rmsnorm(norm_forward_phase=cudnn.norm_forward_phase.INFERENCE, input=xt, scale=wt, bias=None, epsilon=eps)
    q, sf = graph.block_scale_quantize(y, block_size=32)
    q.set_output(True).set_data_type(cudnn.data_type.FP8_E4M3)
    sf.set_output(True).set_data_type(cudnn.data_type.FP8_E8M0).set_reordering_type(cudnn.tensor_reordering.F8_128x4)
    sf.set_dim([2, 128, 4]).set_stride(sf_strides)
    graph.select_numeric_notes([cudnn.numerical_note.BATCH_INVARIANT])
    graph.build([cudnn.heur_mode.A])
    return graph, (xt, wt, eps, q, sf)


def test_scale_bytes_override_must_stay_packed(bi_device):
    """The kernel lays the 128x4 tiles over the flattened rows, so an override that sets the scale bytes' planes apart
    is rejected rather than written as if packed."""
    graph, (xt, wt, eps, q, sf) = _batched_quantize([512, 4, 1], override=True)
    x, w = _inputs(256, 128, torch.bfloat16, 65, bi_device)
    sf_buf = torch.full((2048,), 0x5A, dtype=torch.uint8, device=bi_device)
    pack = {
        xt: x.view(2, 128, 128),
        wt: w.view(1, 1, 128),
        eps: torch.full((1, 1, 1), 1e-6),
        q: torch.empty(2, 128, 128, dtype=torch.float8_e4m3fn, device=bi_device),
        sf: sf_buf,
    }
    overrides = dict(override_uids=[sf.get_uid()], override_shapes=[[2, 128, 4]], override_strides=[[1024, 4, 1]])
    with pytest.raises(ValueError, match="packed by row"):
        graph.execute(pack, torch.empty(0, dtype=torch.uint8, device=bi_device), **overrides)
    assert (sf_buf == 0x5A).all(), "the rejected execute wrote scale bytes"


#: The probe of :func:`test_scale_padding_index_is_64_bit`: two CTAs of the 128x4 padding pass, launched as the last of
#: a grid of 2^31 threads and more, for 129 rows (one row of real scale bytes in the last tile).
_PADDING_PROBE = """
import sys
import torch
import cutlass, cutlass.cute as cute
from cutlass import Int32, Int64
from cudnn.norm.batch_invariant._spec import QuantEpilogue
from cudnn.norm.batch_invariant.kernel import _zero_sf_padding, build

device = int(sys.argv[1])
torch.cuda.set_device(device)
_, compiled = build(129, 128, "bf16", "bf16", "fp32", False, device, quant=QuantEpilogue("mx", "e4m3", "", "fp32"), store_y=False, sf_layout="128x4")
cfg = compiled.config


@cute.kernel
def kernel(sf_addr: Int64, rows: Int32, first: Int32, ctas: Int32):
    tid, _, _ = cute.arch.thread_idx()
    bid, _, _ = cute.arch.block_idx()
    sf = cute.make_ptr(cutlass.Uint8, sf_addr, cute.AddressSpace.gmem, assumed_align=16)
    _zero_sf_padding(cfg, sf, rows, first + bid, tid, ctas)


@cute.jit
def launch(sf_addr: Int64, rows: Int32, first: Int32, ctas: Int32):
    kernel(sf_addr, rows, first, ctas).launch(grid=[2, 1, 1], block=[cfg.cta_threads, 1, 1])


sf = torch.full((2 * 128 * 4,), 0x5A, dtype=torch.uint8, device=device)
ctas = (1 << 31) // cfg.cta_threads + 2
launch(Int64(sf.data_ptr()), Int32(129), Int32(ctas - 2), Int32(ctas))
torch.cuda.synchronize()
assert (sf == 0x5A).all(), "CTAs past the padding items wrote scale bytes"
"""


#: Global scales of the encode-scale check: ordinary, negative, subnormal, extreme, signed zeros, infinities and NaN, so
#: that ``mul(sf_d, div(1, gs))`` takes every value class the NVFP4 encode scale special-cases.
_ENCODE_GLOBAL_SCALES = [0.75, 1.0, 1 / 3, 6.0, 336.0, -0.75, 2.0**-126, 3.0e-39, 1.0e-30, 1.0e30, 3.4e38, 0.0, -0.0, float("inf"), float("-inf"), float("nan")]


@pytest.mark.parametrize("recipe", ["nvfp4", "mx"])
def test_encode_scales_match_the_spec(bi_device, recipe):
    """The kernel's encode scale of every scale byte, which fills the CTA's table (and for MX also encodes the blocks of a
    launch that does without one), has the bits of the spec's ``inv_scale``: NVFP4 under each of
    ``_ENCODE_GLOBAL_SCALES`` (its terms as the kernel forms them), MX for every UE8M0 byte."""
    import cutlass
    import cutlass.cute as cute
    from cutlass import Float32, Int32, Int64

    from cudnn.norm.batch_invariant import class_for
    from cudnn.norm.batch_invariant._heuristic import base
    from cudnn.norm.batch_invariant._spec import QuantEpilogue
    from cudnn.norm.batch_invariant.kernel import _mx_encode_scale, _nvfp4_table_scale, _quant_terms, make_config
    from cudnn.quantize.batch_invariant import mx_spec, nvfp4_spec
    from cudnn.quantize.batch_invariant.cute_ext import CuteF32
    from cudnn.quantize.batch_invariant.blocks import cvt_f32_to_ue8m0

    quant = QuantEpilogue("nvfp4", "e2m1", "gs", "fp32") if recipe == "nvfp4" else QuantEpilogue("mx", "e4m3", "", "fp32")
    cls = class_for(128, "bf16", False, quant)
    cfg = make_config(cls, base(cls), "bf16", "fp32", False, store_y=False, sf_layout="128x4")
    scales = _ENCODE_GLOBAL_SCALES if recipe == "nvfp4" else [1.0]
    n = len(scales)

    @cute.kernel
    def encode(cfg: cutlass.Constexpr, gs_addr: Int64, out_addr: Int64):
        b, _, _ = cute.arch.thread_idx()
        k, _, _ = cute.arch.block_idx()
        gs = cute.make_tensor(cute.make_ptr(Float32, gs_addr, cute.AddressSpace.gmem, assumed_align=4), cute.make_layout(n))[k]
        out = cute.make_tensor(
            cute.make_ptr(Float32, out_addr, cute.AddressSpace.gmem, assumed_align=4), cute.make_layout((3, n, 256), stride=(n * 256, 256, 1))
        )
        if cutlass.const_expr(cfg.quant.nvfp4_chain):
            sf_d = cutlass.Vector.from_elements((cutlass.Uint8(b),), cutlass.Uint8).bitcast(cutlass.Float8E4M3FN)[0].to(Float32)
            out[0, k, b] = _nvfp4_table_scale(sf_d, _quant_terms(cfg, gs))
            out[1, k, b] = nvfp4_spec.inv_scale(CuteF32, sf_d, gs)
            out[2, k, b] = Float32(b)
        else:
            # The value of byte b, 2^(b - 127): its exponent field for the normal values, the subnormal 2^-127, and NaN.
            bits = Int32(b) << 23
            if b == 0:
                bits = Int32(0x00400000)
            if b == 255:
                bits = Int32(0x7FC00000)
            v = cutlass.Vector.from_elements((bits,), Int32).bitcast(Float32)[0]
            byte, sf_d = cvt_f32_to_ue8m0(v, mx_spec.DEFAULT_RULE.round)
            out[0, k, b] = _mx_encode_scale(byte.to(Int32))
            out[1, k, b] = mx_spec.inv_scale(CuteF32, sf_d)
            out[2, k, b] = byte.to(Float32)

    @cute.jit
    def launch(cfg: cutlass.Constexpr, gs_addr: Int64, out_addr: Int64):
        encode(cfg, gs_addr, out_addr).launch(grid=[n, 1, 1], block=[256, 1, 1])

    gs = torch.tensor(scales, dtype=torch.float32, device=bi_device)
    out = torch.full((3, n, 256), float("nan"), dtype=torch.float32, device=bi_device)
    launch(cfg, Int64(gs.data_ptr()), Int64(out.data_ptr()))
    torch.cuda.synchronize()
    assert torch.equal(out[2], torch.arange(256, dtype=torch.float32, device=bi_device).expand(n, 256)), "a scale byte was not reached"
    got, want = out[0].view(torch.int32), out[1].view(torch.int32)
    bad = (got != want).nonzero()
    assert bad.numel() == 0, f"{recipe}: {len(bad)} encode scales differ from the spec's, first at (global scale, byte) {bad[0].tolist()}"


def test_scale_padding_index_is_64_bit(bi_device, tmp_path):
    """The grid zeroes the 128x4 padding with one item per thread of the whole grid; at 2^31 threads and more the item
    and its stride must not wrap, or the pass writes before the scale bytes. The probe runs in a fresh process, so that
    a stray write cannot fault this one (from a file: the DSL compiles a kernel from its source)."""
    import subprocess
    import sys

    probe = tmp_path / "padding_probe.py"
    probe.write_text(_PADDING_PROBE)
    run = subprocess.run([sys.executable, str(probe), str(bi_device.index)], capture_output=True, text=True)
    assert run.returncode == 0, run.stderr[-2000:]


@pytest.mark.parametrize("recipe", ["mxfp8", "fp8_1x128"])
def test_head_views(bi_device, recipe):
    """X read as heads of a fused projection (a token stride and a head stride): every head is a row of the quantize,
    and of the scale layout (by column, the heads of a token are consecutive rows of each column)."""
    tokens, heads, head_dim = 33, 8, 128
    fused = adversarial(tokens, (heads + 2) * head_dim, torch.bfloat16, 71, bi_device)
    x = qk_view(fused, 1, heads, head_dim)
    w = weight(head_dim, torch.bfloat16, 72, bi_device)
    got = build_block_quant(x, w, recipe=recipe)[1]()
    assert_bitwise(got, exact_block_quant(x, w, recipe=recipe, training=False), "head views")


@pytest.mark.parametrize(
    "recipe,residual,copy",
    [
        ("nvfp4", False, None),
        ("mxfp4", False, None),
        ("nvfp4", True, None),
        ("nvfp4_b32", True, torch.bfloat16),
        ("nvfp4", "fp32", torch.bfloat16),
        ("fp8_1x128", "fp32", None),
    ],
    ids=["nvfp4", "mxfp4", "nvfp4-add", "nvfp4_b32-add-copy-both-layouts", "nvfp4-add-fp32-sum-copy-both-layouts", "fp8-1x128-add-fp32-sum"],
)
def test_placements_compute_the_class(bi_device, recipe, residual, copy):
    """Placements that stage rows, read them back from shared memory (with the residual add, the sum the fold wrote
    over the staged X, or for the FP32 sum the two staged rows added again), and hold several rows per warp or per CTA
    give the bytes of the standalone quantizer (or the model of the NVFP4 chain, or of the 1x128 FP8 recipe), with a copy
    of Y and both scale layouts too."""
    assert_placements(bi_device, ROWS, 4096, torch.bfloat16, staging_placements, residual=residual, quant=recipe, copy=copy, both_layouts=copy is not None)


def _declined_graph(case):
    hidden = {"fp8-block-256": 384, "fp8-1x128-hidden-192": 192}.get(case, 256)
    rows = 6 if case == "fp8-1x128-unpadded-columns" else 8
    fp8_1x128 = "fp8-1x128" in case or case == "fp8-block-256"
    graph = cudnn.pygraph(intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)
    xt = graph.tensor(name="X", dim=[rows, hidden], stride=[hidden, 1], data_type=torch.bfloat16)
    wt = graph.tensor(name="W", dim=[1, hidden], stride=[hidden, 1], data_type=torch.bfloat16)
    eps = graph.tensor_like(torch.full((1, 1), 1e-6), name="epsilon")
    y, _ = graph.rmsnorm(norm_forward_phase=cudnn.norm_forward_phase.INFERENCE, input=xt, scale=wt, bias=None, epsilon=eps)
    source = y
    if case in ("mul-before-nvfp4", "mul-before-mx", "div-before-nvfp4", "mul-before-fp8-1x128"):
        st = graph.tensor(name="s", dim=[1, 1], stride=[1, 1], data_type=torch.float32)
        source = graph.div(a=y, b=st) if case == "div-before-nvfp4" else graph.mul(a=y, b=st)
    if case.startswith("copy-"):
        copy = graph.identity(input=y, name="copy")
        copy.set_output(True).set_data_type(torch.float8_e4m3fn if case == "copy-to-fp8" else torch.bfloat16)
        if case == "copy-of-a-y-output":
            y.set_output(True).set_data_type(torch.float32)
        if case == "copy-alone":
            return graph
    block = 32 if case in ("mul-before-mx", "global-scale-on-mx", "e5m2-mx", "fp8-codes-e4m3-scales") else 16
    if fp8_1x128:
        block = 256 if case == "fp8-block-256" else 128
    kwargs = {"transpose": True, "axis": 0} if case == "column-quantize" else {}
    if case == "bf16-quantize":
        kwargs = {"compute_data_type": cudnn.data_type.BFLOAT16}
    if case in ("global-scale-on-mx", "bf16-global-scale", "pair-other-global-scale", "global-scale-on-fp8-1x128"):
        gs_dtype = torch.bfloat16 if case == "bf16-global-scale" else torch.float32
        kwargs["global_scale"] = graph.tensor(name="gs", dim=[1, 1], stride=[1, 1], data_type=gs_dtype)
    q, sf = graph.block_scale_quantize(source, block_size=block, **kwargs)
    if fp8_1x128:
        q.set_output(True).set_data_type(cudnn.data_type.FP8_E5M2 if case == "fp8-1x128-e5m2" else cudnn.data_type.FP8_E4M3)
        sf.set_output(True).set_data_type(cudnn.data_type.HALF if case == "fp8-1x128-half-scales" else cudnn.data_type.FLOAT)
        if case == "fp8-1x128-in-128x4":
            sf.set_reordering_type(cudnn.tensor_reordering.F8_128x4)
        if case == "fp8-1x128-unpadded-columns":
            # By column at the row count, not rounded up to 4.
            sf.set_dim([rows, hidden // block]).set_stride([1, rows])
        if case == "fp8-1x128-pair":
            # A second quantize of Y, its codes virtual and its scales by row: FLOAT scales take no pair of layouts.
            q2, sf2 = graph.block_scale_quantize(y, block_size=block, name="quantize2")
            q2.set_data_type(cudnn.data_type.FP8_E4M3)
            sf2.set_output(True).set_data_type(cudnn.data_type.FLOAT)
        return graph
    codes = cudnn.data_type.FP8_E5M2 if case == "e5m2-mx" else cudnn.data_type.FP8_E4M3 if case == "fp8-codes-e4m3-scales" else cudnn.data_type.FP4_E2M1
    q.set_output(True).set_data_type(codes)
    e8m0 = (block == 32 and case != "fp8-codes-e4m3-scales") or case == "nvfp4-ue8m0"
    sf.set_output(True).set_data_type(cudnn.data_type.FP8_E8M0 if e8m0 else cudnn.data_type.FP8_E4M3)
    if case.startswith("pair-") or case == "three-quantizes":
        # Further quantizes of Y, linear after the first in 128x4; each pair differs from one the engine serves in one
        # respect.
        sf.set_reordering_type(cudnn.tensor_reordering.F8_128x4)
        for k in range(2 if case == "three-quantizes" else 1):
            other_block = 32 if case == "pair-other-block" else block
            other_kwargs = {} if case == "pair-other-global-scale" else kwargs
            q2, sf2 = graph.block_scale_quantize(y, block_size=other_block, name=f"quantize{k + 2}", **other_kwargs)
            q2.set_data_type(codes)
            if case == "pair-both-write-codes":
                q2.set_output(True)
            sf2.set_output(True).set_data_type(cudnn.data_type.FP8_E4M3)
            if case == "pair-same-layout":
                sf2.set_reordering_type(cudnn.tensor_reordering.F8_128x4)
        if case == "pair-neither-writes-codes":
            q.set_output(False)
    return graph


#: Graphs the engine declines, by the reason it gives.
DECLINED = {
    "mul-before-nvfp4": "pointwise mul",
    "mul-before-mx": "pointwise mul",
    "div-before-nvfp4": "pointwise div",
    "global-scale-on-mx": "global_scale",
    "bf16-global-scale": "FP32",
    "bf16-quantize": "RMSNorm",
    "e5m2-mx": "FP8_E5M2",
    "fp8-codes-e4m3-scales": "FP8_E4M3",
    "column-quantize": "axis",
    "nvfp4-ue8m0": "FP8_E8M0",
    "pair-other-block": "block size",
    "pair-other-global-scale": "global_scale",
    "pair-same-layout": "F8_128x4",
    "pair-both-write-codes": "virtual",
    "pair-neither-writes-codes": "virtual",
    "three-quantizes": "got 3",
    "copy-alone": "identity",
    "copy-of-a-y-output": "identity",
    "copy-to-fp8": "FP16",
    "mul-before-fp8-1x128": "pointwise mul",
    "global-scale-on-fp8-1x128": "global_scale",
    "fp8-1x128-e5m2": "FP8_E5M2",
    "fp8-1x128-half-scales": "HALF",
    "fp8-1x128-in-128x4": "reordering",
    "fp8-1x128-unpadded-columns": "column",
    "fp8-block-256": "256",
    "fp8-1x128-hidden-192": "multiple",
    "fp8-1x128-pair": "FLOAT",
}


@pytest.mark.parametrize("case", DECLINED)
def test_unsupported_block_quantization_raises(bi_device, case):
    """Declined with the engine's reason. A pointwise ``mul`` or ``div`` between Y and the quantize is declined rather
    than read as a global scale: the graph rounds that product, which the NVFP4 recipe does not form; the global scale
    is the quantize's own input. Two quantizes of Y must differ in their scale layout alone and write the codes once; an
    identity of Y stores the virtual Y beside a quantization of it, in FP32, FP16 or BF16. Blocks of 128 take
    FP8_E4M3 codes and one quantize's FLOAT scales, by row or by column at the row count rounded up to 4, and no
    reordering; blocks of 256 of the same dtypes are not a recipe."""
    graph = _declined_graph(case)
    graph.select_numeric_notes([cudnn.numerical_note.BATCH_INVARIANT])
    with pytest.raises(cudnn.cudnnGraphNotSupportedError, match=f"batch_invariant_rmsnorm.*{DECLINED[case]}"):
        graph.build([cudnn.heur_mode.A])


def test_pitched_scale_bytes_are_declined(bi_device):
    """Scale bytes in the 128x4 layout are tiled over the flattened rows; a declaration that sets a batch's planes apart
    is declined rather than written as if packed."""
    with pytest.raises(cudnn.cudnnGraphNotSupportedError, match="packed by row"):
        _batched_quantize([1024, 4, 1])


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
    with pytest.raises(cudnn.cudnnGraphNotSupportedError, match="packed by row"):
        graph.build([cudnn.heur_mode.A])


def test_a_global_scale_the_norm_produces_is_declined(bi_device):
    """A one-row training graph's inverse RMS is a one-element FP32 tensor, but the norm writes it: it is not a global
    scale of the graph, and no frontend norm engine builds the quantize."""
    graph = cudnn.pygraph(intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)
    xt = graph.tensor(name="X", dim=[1, 256], stride=[256, 1], data_type=torch.bfloat16)
    wt = graph.tensor(name="W", dim=[1, 256], stride=[256, 1], data_type=torch.bfloat16)
    eps = graph.tensor_like(torch.full((1, 1), 1e-6), name="epsilon")
    y, inv = graph.rmsnorm(norm_forward_phase=cudnn.norm_forward_phase.TRAINING, input=xt, scale=wt, bias=None, epsilon=eps)
    inv.set_output(True).set_data_type(torch.float32).set_dim([1, 1]).set_stride([1, 1])
    q, sf = graph.block_scale_quantize(y, block_size=16, global_scale=inv)
    q.set_output(True).set_data_type(cudnn.data_type.FP4_E2M1)
    sf.set_output(True).set_data_type(cudnn.data_type.FP8_E4M3)
    graph.select_numeric_notes([cudnn.numerical_note.BATCH_INVARIANT])
    with pytest.raises(cudnn.cudnnGraphNotSupportedError):
        graph.build([cudnn.heur_mode.A])


#: Leaves of the boundary blocks, as multiples of a row's ``x * rstd`` (the weight of a block's elements): zeros of
#: both signs, magnitudes below 1e-4 and FP32 subnormals (both scaled by 1e-4 / 448), magnitudes near the BF16 and FP32
#: maxima, a block whose largest element lies on the 1e-4 floor, then blocks holding an infinity, a NaN, both, NaNs
#: only and an infinity among zeros.
FINITE_BLOCKS = ("zeros", "below-floor", "subnormal", "near-max", "at-floor", "ordinary")
NONFINITE_BLOCKS = ("inf", "nan", "nan-and-inf", "all-nan", "inf-among-zeros")


def _boundary_weight(device, seed):
    """An FP32 weight whose blocks of 128 are the families of ``FINITE_BLOCKS`` then ``NONFINITE_BLOCKS``."""
    g = torch.Generator().manual_seed(seed)
    blocks = []
    for kind in FINITE_BLOCKS + NONFINITE_BLOCKS:
        signs = torch.where(torch.rand(128, generator=g) < 0.5, -1.0, 1.0)
        ordinary = torch.randn(128, generator=g)
        blk = {
            "zeros": torch.where(torch.arange(128) % 2 == 0, 0.0, -0.0),
            "below-floor": signs * torch.rand(128, generator=g) * 9e-5,
            "subnormal": signs * torch.rand(128, generator=g) * 2.0**-130,
            "near-max": signs * torch.rand(128, generator=g).add(1) * 1.6e38,
            "at-floor": signs * torch.rand(128, generator=g) * 1e-4,
            "ordinary": ordinary,
        }.get(kind, ordinary.clone())
        if kind == "at-floor":
            blk[7] = 1e-4
        elif kind == "inf":
            blk[5] = float("inf")
        elif kind == "nan":
            blk[9] = float("nan")
        elif kind == "nan-and-inf":
            blk[0], blk[64] = float("nan"), float("-inf")
        elif kind == "all-nan":
            blk[:] = float("nan")
        elif kind == "inf-among-zeros":
            blk[:] = torch.where(torch.arange(128) % 2 == 0, 0.0, -0.0)
            blk[17] = float("-inf")
        blocks.append(blk)
    return torch.cat(blocks).to(torch.float32).to(device)


@pytest.mark.parametrize("leaf", [torch.float32, torch.bfloat16], ids=["fp32-leaf", "bf16-leaf"])
def test_fp8_1x128_boundary_blocks(bi_device, leaf):
    """Blocks at the recipe's boundaries, each row of X constant so that a leaf is its weight times the row's
    ``x * rstd``: the codes and scales are the exact model's; finite blocks are within the FP64 formula's rounding,
    and the others follow the NaN rule of the recipe: ``max.f32`` skips a NaN, a NaN element encodes as 0x7F, and an
    infinity makes the scale +inf, its block's finite codes zeros of their sign and the infinity NaN."""
    hidden = 128 * len(FINITE_BLOCKS + NONFINITE_BLOCKS)
    w = _boundary_weight(bi_device, 91)
    x = torch.tensor([1.0, -1.0, 3.0, 2.0**-12, -(2.0**20), 0.75], device=bi_device)[:, None].expand(-1, hidden).to(torch.bfloat16).contiguous()
    got = build_block_quant(x, w, recipe="fp8_1x128", leaf=leaf, y_output=True)[1]()
    expected = exact_block_quant(x, w, recipe="fp8_1x128", leaf=leaf, y_output=True, training=False)
    assert_bitwise({k: got[k] for k in ("q", "sf")}, {k: expected[k] for k in ("q", "sf")}, "boundary blocks")
    # The model's NaNs keep their operand's payload where the kernel's are canonical: Y is compared off its NaNs.
    nan = torch.isnan(expected["y"])
    assert torch.equal(torch.isnan(got["y"]), nan)
    assert_bitwise({"y": got["y"][~nan]}, {"y": expected["y"][~nan]}, "boundary blocks")
    rows, finite = x.shape[0], 128 * len(FINITE_BLOCKS)
    y = got["y"].float()
    assert torch.isfinite(y[:, :finite]).all() and not torch.isfinite(y[:, finite:].reshape(rows, -1, 128)).all(-1).any()
    # Finite blocks against the formula in FP64.
    q, scale = got["q"].reshape(rows, -1, 128), _scales_by_row(got["sf"], rows, hidden // 128, "column")
    assert_fp8_1x128_close(
        y[:, :finite], q[:, : len(FINITE_BLOCKS)].reshape(rows, -1), got["sf"].view(hidden // 128, -1)[: len(FINITE_BLOCKS)].reshape(-1), "column"
    )
    # div.rn in FP32: the FP64 quotient of FP32 operands rounds once to the correctly rounded FP32 quotient.
    floor = (torch.tensor(1e-4, dtype=torch.float32, device=bi_device).double() / 448).float()
    zeros, below, sub = (FINITE_BLOCKS.index(k) for k in ("zeros", "below-floor", "subnormal"))
    assert (scale[:, [zeros, below, sub]] == floor).all(), "blocks below 1e-4 take the scale of 1e-4"
    assert torch.equal(q[:, zeros], torch.where(torch.signbit(y[:, :128]), 0x80, 0).to(torch.uint8)), "a zero block encodes the signs of its zeros"
    # The blocks holding infinities or NaNs.
    nonfinite = {kind: len(FINITE_BLOCKS) + i for i, kind in enumerate(NONFINITE_BLOCKS)}
    yb = y.reshape(rows, -1, 128)
    for kind in ("inf", "nan-and-inf", "inf-among-zeros"):
        b = nonfinite[kind]
        assert torch.isinf(scale[:, b]).all() and (scale[:, b] > 0).all(), f"{kind}: an infinity makes the scale +inf"
        finite_codes = torch.where(torch.signbit(yb[:, b]), 0x80, 0).to(torch.uint8)
        assert torch.equal(q[:, b], torch.where(torch.isfinite(yb[:, b]), finite_codes, 0x7F)), f"{kind}: zeros of their sign, NaN for the rest"
    b = nonfinite["nan"]
    others = torch.where(torch.isnan(yb[:, b]), 0.0, yb[:, b]).abs().amax(-1).clamp(min=float(torch.tensor(1e-4, dtype=torch.float32)))
    assert torch.equal(scale[:, b], (others.double() / 448).float()), "nan: a NaN leaves the scale to the others"
    assert (q[:, b][torch.isnan(yb[:, b])] == 0x7F).all()
    b = nonfinite["all-nan"]
    assert (scale[:, b] == floor).all() and (q[:, b] == 0x7F).all(), "all-nan: the scale of 1e-4, NaN codes"


@pytest.mark.parametrize("fp32_sum", [True, False], ids=["fp32-sum", "rounded-sum"])
def test_fp8_1x128_add_with_y_and_sum_in_place(bi_device, fp32_sum):
    """The add + RMSNorm step with the 1x128 FP8 quantization: the sum written over the residual in place (the FP32 sum,
    stored rounded through its identity, or the rounded sum), Y in BF16 a graph output beside the E4M3 codes, and the
    FP32 scales by column. The sum and Y are those of the add + RMSNorm graph that stores Y, Q and its scales quantize
    that Y, and every output is the exact model's."""
    x, w = _inputs(ROWS, 4096, torch.bfloat16, 45, bi_device)
    r = adversarial(ROWS, 4096, torch.bfloat16, 47, bi_device)
    kw = dict(recipe="fp8_1x128", layout="column", residual=r, leaf=torch.bfloat16, y_output=True, fp32_sum=fp32_sum)
    fused = build_block_quant(x, w, training=True, **kw)[1](in_place="sum")
    unfused = build_add(x, r, w, training=True, fp32_sum=fp32_sum)[1]()
    assert_bitwise({k: fused[k] for k in ("sum", "y", "rstd")}, unfused, "fused sum and Y vs add + RMSNorm")
    assert_bitwise({k: fused[k] for k in ("q", "sf")}, quantize_blocks(unfused["y"], "fp8_1x128", "column"), "fused vs quantized Y")
    assert_bitwise(fused, exact_block_quant(x, w, **kw), "exact model")


def test_the_global_scale_needs_the_note(bi_device):
    """The backend's ``block_scale_quantize`` has no global scale, so without the note nothing serves a quantize that
    binds one."""
    x, w = _inputs(128, 1024, torch.bfloat16, 83, bi_device)
    with pytest.raises(cudnn.cudnnGraphNotSupportedError):
        build_block_quant(x, w, recipe="nvfp4", note=False)


def _norm_graph():
    graph = cudnn.pygraph(intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)
    xt = graph.tensor(name="X", dim=[8, 256], stride=[256, 1], data_type=torch.bfloat16)
    wt = graph.tensor(name="W", dim=[1, 256], stride=[256, 1], data_type=torch.bfloat16)
    eps = graph.tensor_like(torch.full((1, 1), 1e-6, dtype=torch.float32), name="epsilon")
    y, _ = graph.rmsnorm(norm_forward_phase=cudnn.norm_forward_phase.INFERENCE, input=xt, scale=wt, bias=None, epsilon=eps)
    return graph, xt, y.set_data_type(torch.bfloat16)


def _quantize(graph, source, fp4, output=True):
    block, codes, scales = (16, cudnn.data_type.FP4_E2M1, cudnn.data_type.FP8_E4M3) if fp4 else (32, cudnn.data_type.FP8_E4M3, cudnn.data_type.FP8_E8M0)
    q, sf = graph.block_scale_quantize(source, block_size=block)
    q.set_output(output).set_data_type(codes).set_dim([8, 256]).set_stride([256, 1])
    sf.set_output(True).set_data_type(scales).set_dim([8, 256 // block]).set_stride([256 // block, 1])


@pytest.mark.cpu_only_test
@pytest.mark.parametrize("form", ["quantize", "copy", "both-layouts", "copy-and-both-layouts", "fp8-and-copy"])
def test_the_frost_norm_engines_decline_the_epilogue(form, monkeypatch):
    """The forward norm analyzer describes a copy of Y and a pair of quantizes in Y's epilogue, and on an SM100 device
    every FROST forward norm engine declines the graph rather than serving the norm alone, while one serves a single
    quantize of Y (host only)."""
    from cudnn.norm import graph_analyzer
    from cudnn.norm.fprop.engines import ENGINE_SPECS, mismatch

    monkeypatch.setattr(graph_analyzer, "_device_cc", lambda: (10, 0))
    graph, _, y = _norm_graph()
    if "copy" in form:
        graph.identity(input=y).set_output(True).set_data_type(torch.bfloat16)
    if form == "fp8-and-copy":
        st = graph.tensor(name="s", dim=[1, 1], stride=[1, 1], data_type=torch.float32)
        graph.mul(a=y, b=st).set_output(True).set_data_type(torch.float8_e4m3fn)
    for k in range(0 if form == "fp8-and-copy" else 2 if "both" in form else 1):
        _quantize(graph, y, fp4=True, output=k == 0)
    facts = graph_analyzer.analyze(graph)
    assert (len(facts.y_epilogue.quantizes), facts.y_epilogue.copy_t is not None) == (
        {"copy": 1, "quantize": 1, "fp8-and-copy": 0}.get(form, 2),
        "copy" in form,
    )
    reasons = {spec.name: mismatch(spec.capabilities, facts) for spec in ENGINE_SPECS}
    if form == "quantize":
        assert None in reasons.values(), reasons
    else:
        assert None not in reasons.values(), reasons


@pytest.mark.parametrize("form", ["y", "x", "y-and-x"])
def test_a_quantize_of_another_tensor_is_declined(bi_device, form):
    """The engine writes the codes and scales of quantizations of Y only. A ``block_scale_quantize`` of X, alone or
    beside one of Y, makes it decline the graph, whose plan would leave those outputs unwritten, and native validation
    does not defer the graph's lowering for the note."""
    from cudnn import _norm_validate
    from cudnn.norm.batch_invariant.engine import BatchInvariantRmsNormEngine

    graph, xt, y = _norm_graph()
    if form == "x":
        y.set_output(True)
    for source in {"y": [y], "x": [xt], "y-and-x": [y, xt]}[form]:
        _quantize(graph, source, fp4=False)
    graph.select_numeric_notes([cudnn.numerical_note.BATCH_INVARIANT])
    if form == "y":
        assert _norm_validate.validate_graph(graph)
        BatchInvariantRmsNormEngine().check_support(graph)
    else:
        assert not _norm_validate.validate_graph(graph)
        with pytest.raises(NotImplementedError, match="block_scale_quantize"):
            BatchInvariantRmsNormEngine().check_support(graph)


#: Graphs without the note, X's shape and the quantization: a quantize, a quantize per scale layout (X of rank 3, which
#: the backend's 128x4 scale layout takes), a quantize beside a copy of Y, blocks of 32 with E4M3 scales, blocks of 128
#: with FLOAT scales by column and by row.
WITHOUT_THE_NOTE = {
    "mxfp8": ((128, 1024), dict(recipe="mxfp8", layout="linear")),
    "nvfp4-both-layouts": ((2, 64, 1024), dict(recipe="nvfp4", global_scale=False, layout=("128x4", "linear"))),
    "nvfp4-copy": ((128, 1024), dict(recipe="nvfp4", global_scale=False, layout="linear", y_copy=torch.bfloat16)),
    "nvfp4_b32": ((128, 1024), dict(recipe="nvfp4_b32", global_scale=False, layout="linear")),
    "fp8_1x128-column": ((128, 1024), dict(recipe="fp8_1x128", layout="column")),
    "fp8_1x128-linear": ((128, 1024), dict(recipe="fp8_1x128", layout="linear")),
}


@pytest.mark.parametrize("form", WITHOUT_THE_NOTE)
def test_without_the_note_no_frontend_engine_serves_the_quantize(bi_device, form):
    """Without the note, no frontend norm engine takes the RMSNorm + block-scale quantize graph, whatever else reads Y:
    the backend serves it as before, or nothing does."""
    shape, quantization = WITHOUT_THE_NOTE[form]
    x, w = _inputs(128, 1024, torch.bfloat16, 81, bi_device)
    try:
        graph, _ = build_block_quant(x.view(shape), w, note=False, **quantization)
    except (cudnn.cudnnGraphNotSupportedError, RuntimeError) as exc:
        # The backend finalizes the quantize when it builds; a rejection there is its verdict, not a frontend engine's.
        assert "batch_invariant_rmsnorm" not in str(exc)
        pytest.skip(f"the backend does not build the RMSNorm + {form} graph: {exc}")
    assert graph.selected_engine is None or graph.selected_engine.name not in ("batch_invariant_rmsnorm", "norm_fprop_sm100", "norm_fprop_sm90")
