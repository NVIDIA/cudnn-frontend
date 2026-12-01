# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Batch-invariant RMSNorm graphs over strided rows: rows sliced from a wider buffer, and the per-head rows of a fused
QKV projection, ``[tokens, heads, head_dim]`` views with a token stride and a head stride (QK-norm)."""

import pytest
import torch

import cudnn
from bi_rmsnorm_utils import EPS, adversarial, build, exact, qk_view, weight
from determinism_utils import assert_bitwise, assert_replays

pytestmark = pytest.mark.L0

TOKENS = 37
#: Query and key heads of the fused projection ``[tokens, (HQ + 2 * HK) * head_dim]`` (queries, keys, values).
HQ, HK = 8, 2

# (dtype, hidden, X, Y): X is "rows" (rows of ``hidden`` sliced from rows of ``hidden + 64``), "q" or "k" (the query or
# key heads of a fused projection); Y is "packed", "strided" (rows of a wider buffer, or heads of another projection) or
# "heads-major" (a ``[heads, tokens, head_dim]`` buffer).
LAYOUTS = [
    pytest.param(torch.bfloat16, 512, "rows", "packed", id="bf16-rows-512-of-576"),
    pytest.param(torch.bfloat16, 512, "rows", "strided", id="bf16-rows-512-of-576-y-of-640"),
    pytest.param(torch.bfloat16, 128, "q", "packed", id="bf16-q-8x128"),
    pytest.param(torch.bfloat16, 128, "k", "strided", id="bf16-k-2x128-y-strided"),
    pytest.param(torch.bfloat16, 128, "q", "heads-major", id="bf16-q-8x128-y-heads-major"),
    pytest.param(torch.float16, 64, "q", "packed", id="fp16-q-8x64"),
    pytest.param(torch.float32, 128, "k", "strided", id="fp32-k-2x128-y-strided"),
]


def _source(kind, dtype, hidden, seed, device, tokens=TOKENS):
    """The buffer X is a view of: wider rows, or a fused projection."""
    width = hidden + 64 if kind == "rows" else (HQ + 2 * HK) * hidden
    return adversarial(tokens, width, dtype, seed, device)


def _view(kind, source, hidden):
    if kind == "rows":
        return source[:, :hidden]
    return qk_view(source, 0, HQ, hidden) if kind == "q" else qk_view(source, HQ, HK, hidden)


def _y_strides(kind, x, y_kind):
    """Declared Y strides: packed, those of the same view into a wider buffer, or heads outermost."""
    if y_kind == "packed":
        return None
    if y_kind == "heads-major":
        return [x.shape[-1], x.shape[0] * x.shape[-1], 1]
    return [x.shape[-1] + 128, 1] if kind == "rows" else list(x.stride())


def _rows(outputs):
    return {name: value.reshape(-1, value.shape[-1]) for name, value in outputs.items()}


@pytest.mark.parametrize("training", [False, True], ids=["inference", "training"])
@pytest.mark.parametrize("dtype, hidden, kind, y_kind", LAYOUTS)
def test_strided_rows_match_the_exact_model_and_packed_rows(bi_device, dtype, hidden, kind, y_kind, training):
    x = _view(kind, _source(kind, dtype, hidden, 11, bi_device), hidden)
    w = weight(hidden, dtype, 12, bi_device)
    graph, run = build(x, w, training=training, y_strides=_y_strides(kind, x, y_kind))
    assert graph.selected_engine.name == "batch_invariant_rmsnorm"
    got = _rows(assert_replays(run))
    y, rstd = exact(x.reshape(-1, hidden), w)
    assert_bitwise(got, {"y": y, "rstd": rstd} if training else {"y": y}, "exact model")
    packed = build(x.reshape(-1, hidden).contiguous(), w, training=training)[1]()
    assert_bitwise(got, packed, "the same rows packed")


@pytest.mark.parametrize("kind, hidden", [("rows", 512), ("q", 128)], ids=["rows-512-of-576", "q-8x128"])
def test_strided_rows_are_batch_invariant(bi_device, kind, hidden):
    """A token's rows keep their bytes when the batch around it changes, including the other heads of its projection."""
    source = _source(kind, torch.bfloat16, hidden, 21, bi_device)
    w = weight(hidden, torch.bfloat16, 22, bi_device)

    def run(src):
        return build(_view(kind, src, hidden), w, training=True)[1]()

    full = run(source)

    def tokens_of(index):
        return {name: value[index] for name, value in full.items()}

    tokens = [29, 0, 29, 36, 17]
    assert_bitwise(run(source[tokens]), tokens_of(tokens), "reordered and duplicated tokens")
    assert_bitwise(run(source[29:30]), tokens_of(slice(29, 30)), "one token")
    assert_bitwise(run(source[:16]), tokens_of(slice(0, 16)), "leading tokens")
    changed = _source(kind, torch.bfloat16, hidden, 23, bi_device)
    if kind == "rows":
        changed[29, :hidden] = source[29, :hidden]
    else:
        changed[29, : HQ * hidden] = source[29, : HQ * hidden]  # the token's keys and values change too
    assert_bitwise({name: value[29] for name, value in run(changed).items()}, tokens_of(29), "changed neighbours")


@pytest.mark.parametrize("training", [False, True], ids=["inference", "training"])
def test_token_count_overrides(bi_device, training):
    """One QK-norm graph runs every token count through shape overrides, with the bytes of a graph built for that count."""
    from cudnn.norm.batch_invariant._schedule import select_schedule

    hidden, most = 128, 4800  # the plan picks three placements between 1 and 4800 tokens of 8 heads
    x = qk_view(_source("q", torch.bfloat16, hidden, 31, bi_device, tokens=most), 0, HQ, hidden)
    w = weight(hidden, torch.bfloat16, 32, bi_device)
    graph, run = build(x, w, training=training, override=True, y_strides=list(x.stride()))
    first = {}
    for tokens in range(1, most + 1):
        first.setdefault(select_schedule(tokens * HQ, hidden, "bf16", bi_device.index).knobs, tokens)
    assert len(first) > 1
    for tokens in sorted({1, 2, 7, *first.values(), most}):
        got = run(tokens)
        y, rstd = exact(x[:tokens].reshape(-1, hidden), w)
        assert_bitwise(_rows(got), {"y": y, "rstd": rstd} if training else {"y": y}, f"{tokens} tokens through overrides")
        assert_bitwise(got, build(x[:tokens], w, training=training, y_strides=list(x.stride()))[1](), f"{tokens} tokens against a graph built for them")


def _strided(shape, strides, dtype, device, seed):
    span = 1 + sum((n - 1) * s for n, s in zip(shape, strides))
    return torch.as_strided(adversarial(1, span, dtype, seed, device).view(-1), shape, strides)


@pytest.mark.parametrize(
    "case, x_shape, x_strides, y_strides, match",
    [
        ("overlapping Y rows", [8, HQ, 128], [2048, 128, 1], [1024, 64, 1], "must not overlap"),
        ("unaligned head stride", [8, HQ, 128], [2048, 132, 1], None, "multiples of"),
        ("three row strides", [8, 2, 4, 128], [2048, 640, 128, 1], None, "token stride and a head stride"),
        ("X and Y split at different axes", [8, 4, 2, 128], [2048, 256, 128, 1], [1536, 384, 128, 1], "same axis"),
    ],
)
def test_rejected_layouts_raise(bi_device, case, x_shape, x_strides, y_strides, match):
    """The engine declines, naming the reason, a layout its kernel cannot address."""
    x = _strided(x_shape, x_strides, torch.bfloat16, bi_device, 41)
    with pytest.raises(cudnn.cudnnGraphNotSupportedError, match=match):
        build(x, weight(128, torch.bfloat16, 42, bi_device), y_strides=y_strides)


@pytest.mark.parametrize(
    "case, shape, x_strides, match",
    [
        ("another head count", [16, 4, 128], [1536, 128, 1], "rows per token"),
        ("unaligned head stride", [16, HQ, 128], [1536, 132, 1], "multiples of"),
    ],
)
def test_rejected_token_overrides_raise(bi_device, case, shape, x_strides, match):
    """Overrides may change the token count and aligned strides only; the plan compiled its head count."""
    hidden = 128
    x = qk_view(_source("q", torch.bfloat16, hidden, 51, bi_device, tokens=16), 0, HQ, hidden)
    w = weight(hidden, torch.bfloat16, 52, bi_device)
    graph, _ = build(x, w, override=True)
    xt, wt, et, yt = (graph.find_tensor(name) for name in ("X", "scale", "epsilon", "rmsnorm::Y"))
    with pytest.raises(ValueError, match=match):
        graph.execute(
            {
                xt: _strided(shape, x_strides, torch.bfloat16, bi_device, 53),
                wt: w.view(1, 1, -1),
                et: torch.full((1, 1, 1), EPS),
                yt: torch.empty(shape, dtype=torch.bfloat16, device=bi_device),
            },
            override_uids=[xt.get_uid(), yt.get_uid()],
            override_shapes=[shape, shape],
            override_strides=[x_strides, [shape[1] * shape[2], shape[2], 1]],
        )


def test_one_token_declaration_keeps_its_heads(bi_device):
    """A QK view declared for one token keeps its token stride, so the plan compiles its heads and overrides run more
    tokens of the fused projection."""
    hidden, most = 128, 16
    x = qk_view(_source("q", torch.bfloat16, hidden, 91, bi_device, tokens=most), 0, HQ, hidden)
    w = weight(hidden, torch.bfloat16, 92, bi_device)
    graph, _ = build(x[:1], w, override=True)
    xt, wt, et, yt = (graph.find_tensor(name) for name in ("X", "scale", "epsilon", "rmsnorm::Y"))
    for tokens in (1, 5, most):
        shape = [tokens, HQ, hidden]
        y = torch.full(shape, float("nan"), dtype=torch.bfloat16, device=bi_device)
        graph.execute(
            {xt: x[:tokens], wt: w.view(1, 1, -1), et: torch.full((1, 1, 1), EPS), yt: y},
            override_uids=[xt.get_uid(), yt.get_uid()],
            override_shapes=[shape, shape],
            override_strides=[list(x.stride()), [HQ * hidden, hidden, 1]],
        )
        assert_bitwise({"y": y.reshape(-1, hidden)}, {"y": exact(x[:tokens].reshape(-1, hidden), w)[0]}, f"{tokens} tokens")


def test_inverse_rms_override_must_be_packed(bi_device):
    """An override of the inverse RMS that is not packed in row order is rejected as such."""
    hidden, tokens = 128, 16
    x = qk_view(_source("q", torch.bfloat16, hidden, 93, bi_device, tokens=tokens), 0, HQ, hidden)
    w = weight(hidden, torch.bfloat16, 94, bi_device)
    graph, _ = build(x, w, training=True, override=True)
    xt, wt, et, yt, it = (graph.find_tensor(name) for name in ("X", "scale", "epsilon", "rmsnorm::Y", "rmsnorm::INV_VARIANCE"))
    shape, stats, heads_major = [tokens, HQ, hidden], [tokens, HQ, 1], [1, tokens, 1]
    with pytest.raises(ValueError, match="packed inverse-RMS"):
        graph.execute(
            {
                xt: x,
                wt: w.view(1, 1, -1),
                et: torch.full((1, 1, 1), EPS),
                yt: torch.empty(shape, dtype=torch.bfloat16, device=bi_device),
                it: torch.empty_strided(stats, heads_major, dtype=torch.float32, device=bi_device),
            },
            override_uids=[xt.get_uid(), yt.get_uid(), it.get_uid()],
            override_shapes=[shape, shape, stats],
            override_strides=[list(x.stride()), [HQ * hidden, hidden, 1], heads_major],
        )


def test_negative_row_strides_are_declined(bi_device):
    """The kernel addresses rows forward from each operand's pointer, so the engine declines a negative row stride."""
    graph = cudnn.pygraph(intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)
    xt = graph.tensor(name="X", dim=[8, HQ, 128], stride=[2048, -128, 1], data_type=cudnn.data_type.BFLOAT16)
    wt = graph.tensor(name="scale", dim=[1, 1, 128], stride=[128, 128, 1], data_type=cudnn.data_type.BFLOAT16)
    et = graph.tensor(name="epsilon", dim=[1, 1, 1], stride=[1, 1, 1], data_type=cudnn.data_type.FLOAT, is_pass_by_value=True)
    y, _ = graph.rmsnorm(norm_forward_phase=cudnn.norm_forward_phase.INFERENCE, input=xt, scale=wt, bias=None, epsilon=et)
    y.set_output(True).set_data_type(cudnn.data_type.BFLOAT16).set_stride([HQ * 128, 128, 1])
    graph.select_numeric_notes([cudnn.numerical_note.BATCH_INVARIANT])
    with pytest.raises(cudnn.cudnnGraphNotSupportedError, match="non-negative"):
        graph.build([cudnn.heur_mode.A])


def test_kernel_of_several_heads_needs_their_strides(bi_device):
    """A kernel compiled for several heads per token refuses a launch without their head strides."""
    from cudnn.norm.batch_invariant.kernel import build as build_kernel

    rows = 16 * HQ
    _, compiled = build_kernel(rows, 128, "bf16", "bf16", "bf16", False, bi_device.index, heads=HQ)
    with pytest.raises(ValueError, match="head strides"):
        compiled.execute(0, 0, 0, 0, rows, (HQ + 2 * HK) * 128, HQ * 128, EPS, 1, torch.cuda.current_stream().cuda_stream)


def _graph(x, w, *, training=False, note=True):
    """An RMSNorm graph over ``x`` that leaves the output strides to inference."""
    graph = cudnn.pygraph(intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)
    xt = graph.tensor(name="X", dim=x.size(), stride=x.stride(), data_type=x.dtype)
    scale = w.view(*([1] * (x.dim() - 1)), -1)
    wt = graph.tensor(name="scale", dim=scale.size(), stride=scale.stride(), data_type=w.dtype)
    et = graph.tensor_like(torch.full((1,) * x.dim(), EPS, dtype=torch.float32), name="epsilon")
    phase = cudnn.norm_forward_phase.TRAINING if training else cudnn.norm_forward_phase.INFERENCE
    y, inv = graph.rmsnorm(name="rmsnorm", norm_forward_phase=phase, input=xt, scale=wt, bias=None, epsilon=et)
    y.set_output(True).set_data_type(x.dtype)
    if inv is not None:
        inv.set_output(True).set_data_type(torch.float32)
    if note:
        graph.select_numeric_notes([cudnn.numerical_note.BATCH_INVARIANT])
    return graph, (xt, wt, et, y, inv), scale


def _execute(graph, ports, scale, x, w):
    """Run ``graph`` with outputs at the strides it declares; return them as rows."""
    xt, wt, et, yt, inv = ports
    y = torch.empty_strided(yt.get_dim(), yt.get_stride(), dtype=x.dtype, device=x.device).fill_(float("nan"))
    pack = {xt: x, wt: scale, et: torch.full((1,) * x.dim(), EPS, dtype=torch.float32), yt: y}
    out = {"y": y}
    if inv is not None:
        out["rstd"] = pack[inv] = torch.empty_strided(inv.get_dim(), inv.get_stride(), dtype=torch.float32, device=x.device).fill_(float("nan"))
    graph.execute(pack, torch.empty(graph.get_workspace_size(), dtype=torch.uint8, device=x.device))
    return _rows(out)


def test_unset_output_strides_follow_x(bi_device):
    """As the C++ node infers them: Y takes the strides of X, and the inverse RMS keeps the stride order of X."""
    hidden = 128
    x = qk_view(_source("q", torch.bfloat16, hidden, 61, bi_device), 0, HQ, hidden)
    w = weight(hidden, torch.bfloat16, 62, bi_device)
    graph, ports, scale = _graph(x, w, training=True)
    graph.build([cudnn.heur_mode.A])
    assert list(ports[3].get_stride()) == list(x.stride())
    assert list(ports[4].get_stride()) == [HQ, 1, 1]
    y, rstd = exact(x.reshape(-1, hidden), w)
    assert_bitwise(_execute(graph, ports, scale, x, w), {"y": y, "rstd": rstd}, "outputs at the inferred strides")


def test_note_selected_after_validate(bi_device):
    """A graph validated before it requests the note still reaches the engine."""
    hidden = 512
    x = _view("rows", _source("rows", torch.bfloat16, hidden, 71, bi_device), hidden)
    w = weight(hidden, torch.bfloat16, 72, bi_device)
    graph, ports, scale = _graph(x, w, note=False)
    graph.validate()
    graph.select_numeric_notes([cudnn.numerical_note.BATCH_INVARIANT])
    graph.build([cudnn.heur_mode.A])
    assert graph.selected_engine.name == "batch_invariant_rmsnorm"
    assert_bitwise(_execute(graph, ports, scale, x, w), {"y": exact(x, w)[0]}, "exact model")


def test_backend_key_of_strided_rows(bi_device):
    """key() is the backend's cache key: a backend that cannot lay out these rows raises its error, and the graph still
    builds and runs."""
    hidden = 512
    x = _view("rows", _source("rows", torch.bfloat16, hidden, 81, bi_device), hidden)
    w = weight(hidden, torch.bfloat16, 82, bi_device)
    graph, ports, scale = _graph(x, w)
    try:
        graph.key()
    except RuntimeError:
        pass  # the backend's rejection; the next call lowers again instead of reusing it
    graph.build([cudnn.heur_mode.A])
    assert_bitwise(_execute(graph, ports, scale, x, w), {"y": exact(x, w)[0]}, "exact model")
