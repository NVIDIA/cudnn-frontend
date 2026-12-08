# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""RMSNorm with Y block-scale quantized (NVFP4, MXFP4, MXFP8) under the BATCH_INVARIANT note.

The graph is ``rmsnorm`` (optionally after a residual add), then ``block_scale_quantize`` of Y along the last axis,
NVFP4 with or without its ``global_scale`` input. The codes and scale bytes are those of the batch-invariant quantizer
classes (``nvfp4.quant``, ``mxfp4.quant``, ``mxfp8.quant``) over Y in its declared dtype, so every check compares the
fused graph byte for byte, padding of the 128x4 scale layout included, with the RMSNorm class's exact Y quantized by
the standalone quantizers of ``cudnn.ops``. Replays, batch invariance, training against inference, row counts through
overrides and the known bytes of the block-scaled graphs run in the determinism harness (``test_bi_rmsnorm_determinism.py``).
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


#: NVFP4 global scales bound at execute: an ordinary one and one that saturates every scale byte (L0), then scales far
#: from one, including one whose scale bytes all flush to zero (L1, ``test_bi_rmsnorm_quant_sweeps.py``).
GLOBAL_SCALES = [448.0 * 6 / 3.5, 2.0**110, 1.0, 2.0**-7, 1e5, 2.0**100, 2.0**-110]


@pytest.mark.parametrize("gs", GLOBAL_SCALES[:2])
def test_global_scale_values(bi_device, gs):
    """The NVFP4 global scale is read at execute: one plan quantizes with every bound value (the encode-scale table is
    filled from it), saturating ones included."""
    check_global_scale(bi_device, gs)


def check_global_scale(device, gs):
    """The codes and scale bytes of one plan, bound to the NVFP4 global scale ``gs``, against the exact model."""
    x, w = _inputs(ROWS, 2048, torch.bfloat16, 31, device)
    run = build_block_quant(x, w, recipe="nvfp4")[1]
    assert_bitwise(run(gs=gs), exact_block_quant(x, w, recipe="nvfp4", gs=gs, training=False), f"gs {gs}")


@pytest.mark.parametrize("recipe,global_scale", [pytest.param("nvfp4", True, id="nvfp4-gs"), pytest.param("mxfp8", False, id="mxfp8")])
def test_residual_add(bi_device, recipe, global_scale):
    """``add_rmsnorm_fp4quant``: the sum is written out, and Q quantizes the norm of the sum."""
    x, w = _inputs(ROWS, 4096, torch.bfloat16, 41, bi_device)
    r = adversarial(ROWS, 4096, torch.bfloat16, 43, bi_device)
    got = build_block_quant(x, w, recipe=recipe, global_scale=global_scale, residual=r, training=True)[1]()
    assert_bitwise(got, exact_block_quant(x, w, recipe=recipe, global_scale=global_scale, residual=r), f"add + RMSNorm + {recipe}")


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


def _declined_graph(case):
    hidden, rows = 256, 8
    graph = cudnn.pygraph(intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)
    xt = graph.tensor(name="X", dim=[rows, hidden], stride=[hidden, 1], data_type=torch.bfloat16)
    wt = graph.tensor(name="W", dim=[1, hidden], stride=[hidden, 1], data_type=torch.bfloat16)
    eps = graph.tensor_like(torch.full((1, 1), 1e-6), name="epsilon")
    y, _ = graph.rmsnorm(norm_forward_phase=cudnn.norm_forward_phase.INFERENCE, input=xt, scale=wt, bias=None, epsilon=eps)
    source = y
    if case in ("mul-before-nvfp4", "mul-before-mx", "div-before-nvfp4"):
        st = graph.tensor(name="s", dim=[1, 1], stride=[1, 1], data_type=torch.float32)
        source = graph.div(a=y, b=st) if case == "div-before-nvfp4" else graph.mul(a=y, b=st)
    block = 32 if case in ("mul-before-mx", "global-scale-on-mx", "e5m2-mx") else 16
    kwargs = {"transpose": True, "axis": 0} if case == "column-quantize" else {}
    if case == "bf16-quantize":
        kwargs = {"compute_data_type": cudnn.data_type.BFLOAT16}
    if case in ("global-scale-on-mx", "bf16-global-scale"):
        gs_dtype = torch.bfloat16 if case == "bf16-global-scale" else torch.float32
        kwargs["global_scale"] = graph.tensor(name="gs", dim=[1, 1], stride=[1, 1], data_type=gs_dtype)
    q, sf = graph.block_scale_quantize(source, block_size=block, **kwargs)
    q.set_output(True).set_data_type(cudnn.data_type.FP8_E5M2 if case == "e5m2-mx" else cudnn.data_type.FP4_E2M1)
    sf.set_output(True).set_data_type(cudnn.data_type.FP8_E8M0 if block == 32 or case == "nvfp4-ue8m0" else cudnn.data_type.FP8_E4M3)
    return graph


DECLINED = [
    "mul-before-nvfp4",
    "mul-before-mx",
    "div-before-nvfp4",
    "global-scale-on-mx",
    "bf16-global-scale",
    "bf16-quantize",
    "e5m2-mx",
    "column-quantize",
    "nvfp4-ue8m0",
]


@pytest.mark.parametrize("case", DECLINED)
def test_unsupported_block_quantization_raises(bi_device, case):
    """Declined with the engine's reason. A pointwise ``mul`` or ``div`` between Y and the quantize is declined rather
    than read as a global scale: the graph rounds that product, which the NVFP4 recipe does not form; the global scale
    is the quantize's own input."""
    graph = _declined_graph(case)
    graph.select_numeric_notes([cudnn.numerical_note.BATCH_INVARIANT])
    with pytest.raises(cudnn.cudnnGraphNotSupportedError, match="batch_invariant_rmsnorm"):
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


def test_the_global_scale_needs_the_note(bi_device):
    """The backend's ``block_scale_quantize`` has no global scale, so without the note nothing serves a quantize that
    binds one."""
    x, w = _inputs(128, 1024, torch.bfloat16, 83, bi_device)
    with pytest.raises(cudnn.cudnnGraphNotSupportedError):
        build_block_quant(x, w, recipe="nvfp4", note=False)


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
