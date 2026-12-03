# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Batch-invariant RMSNorm graphs over strided rows: rows sliced from rows of a wider buffer, read and written through
a row stride."""

import pytest
import torch

import cudnn
from bi_rmsnorm_utils import EPS, adversarial, build, exact, weight
from determinism_utils import assert_bitwise, assert_replays

pytestmark = pytest.mark.L0

ROWS = 37
#: Elements of the source buffer between the end of one row of X and the start of the next.
PAD = 64

# (dtype, hidden, rank, Y): X holds rows of ``hidden`` sliced from rows of ``hidden + PAD``, as a 2-D tensor or a
# ``[4, 9, hidden]`` view; Y is packed, or "strided" (rows of a buffer ``2 * PAD`` elements wider than its rows).
LAYOUTS = [
    pytest.param(torch.bfloat16, 512, 2, "packed", id="bf16-512-of-576"),
    pytest.param(torch.bfloat16, 512, 2, "strided", id="bf16-512-of-576-y-of-640"),
    pytest.param(torch.bfloat16, 512, 3, "strided", id="bf16-rank3-512-of-576-y-of-640"),
    pytest.param(torch.float16, 64, 2, "packed", id="fp16-64-of-128"),
    pytest.param(torch.float32, 128, 2, "strided", id="fp32-128-of-192-y-of-256"),
]


def _x(dtype, hidden, rank, seed, device):
    """Rows of ``hidden`` elements sliced from rows of ``hidden + PAD``: ``[ROWS, hidden]``, or ``[4, 9, hidden]``."""
    rows = ROWS if rank == 2 else 4 * 9
    x = adversarial(rows, hidden + PAD, dtype, seed, device)[:, :hidden]
    return x if rank == 2 else x.unflatten(0, (4, 9))


def _y_strides(x, y_kind):
    """Declared Y strides: packed, or rows of a buffer ``2 * PAD`` elements wider than the rows."""
    if y_kind == "packed":
        return None
    strides, step = [1], x.shape[-1] + 2 * PAD
    for size in reversed(x.shape[:-1]):
        strides.insert(0, step)
        step *= size
    return strides


def _rows(outputs):
    return {name: value.reshape(-1, value.shape[-1]) for name, value in outputs.items()}


@pytest.mark.parametrize("training", [False, True], ids=["inference", "training"])
@pytest.mark.parametrize("dtype, hidden, rank, y_kind", LAYOUTS)
def test_strided_rows_match_the_exact_model_and_packed_rows(bi_device, dtype, hidden, rank, y_kind, training):
    x = _x(dtype, hidden, rank, 11, bi_device)
    w = weight(hidden, dtype, 12, bi_device)
    graph, run = build(x, w, training=training, y_strides=_y_strides(x, y_kind))
    assert graph.selected_engine.name == "batch_invariant_rmsnorm"
    got = _rows(assert_replays(run))
    y, rstd = exact(x.reshape(-1, hidden), w)
    assert_bitwise(got, {"y": y, "rstd": rstd} if training else {"y": y}, "exact model")
    packed = build(x.reshape(-1, hidden).contiguous(), w, training=training)[1]()
    assert_bitwise(got, packed, "the same rows packed")


def test_strided_rows_are_batch_invariant(bi_device):
    """A row keeps its bytes when the rows around it, and the elements between rows, change."""
    hidden = 512
    source = adversarial(ROWS, hidden + PAD, torch.bfloat16, 21, bi_device)
    w = weight(hidden, torch.bfloat16, 22, bi_device)

    def run(src):
        return build(src[:, :hidden], w, training=True)[1]()

    full = run(source)

    def rows_of(index):
        return {name: value[index] for name, value in full.items()}

    rows = [29, 0, 29, 36, 17]
    assert_bitwise(run(source[rows]), rows_of(rows), "reordered and duplicated rows")
    assert_bitwise(run(source[29:30]), rows_of(slice(29, 30)), "one row")
    assert_bitwise(run(source[:16]), rows_of(slice(0, 16)), "leading rows")
    changed = adversarial(ROWS, hidden + PAD, torch.bfloat16, 23, bi_device)
    changed[29, :hidden] = source[29, :hidden]
    assert_bitwise({name: value[29] for name, value in run(changed).items()}, rows_of(29), "changed neighbours")


@pytest.mark.parametrize("training", [False, True], ids=["inference", "training"])
def test_row_count_overrides(bi_device, training):
    """One graph over strided rows runs every row count through shape overrides, with the bytes of a graph built for
    that count."""
    from cudnn.norm.batch_invariant._schedule import select_schedule

    hidden, most = 512, 4800
    x = adversarial(most, hidden + PAD, torch.bfloat16, 31, bi_device)[:, :hidden]
    w = weight(hidden, torch.bfloat16, 32, bi_device)
    y_strides = [hidden + 2 * PAD, 1]
    graph, run = build(x, w, training=training, override=True, y_strides=y_strides)
    first = {}
    for rows in range(1, most + 1):
        first.setdefault(select_schedule(rows, hidden, "bf16", bi_device.index).knobs, rows)
    assert len(first) > 1
    for rows in sorted({1, 2, 7, *first.values(), most}):
        got = run(rows)
        y, rstd = exact(x[:rows], w)
        assert_bitwise(got, {"y": y, "rstd": rstd} if training else {"y": y}, f"{rows} rows through overrides")
        assert_bitwise(got, build(x[:rows], w, training=training, y_strides=y_strides)[1](), f"{rows} rows against a graph built for them")


def _strided(shape, strides, dtype, device, seed):
    span = 1 + sum((n - 1) * s for n, s in zip(shape, strides))
    return torch.as_strided(adversarial(1, span, dtype, seed, device).view(-1), shape, strides)


@pytest.mark.parametrize(
    "case, x_shape, x_strides, y_strides, match",
    [
        ("overlapping Y rows", [8, 512], [576, 1], [256, 1], "must not overlap"),
        ("unaligned row stride", [8, 512], [580, 1], None, "multiples of"),
        ("rows at two strides", [4, 9, 512], [5248, 576, 1], None, "collapse to one stride"),
    ],
)
def test_rejected_layouts_raise(bi_device, case, x_shape, x_strides, y_strides, match):
    """The engine declines, naming the reason, a layout its kernel cannot address."""
    x = _strided(x_shape, x_strides, torch.bfloat16, bi_device, 41)
    with pytest.raises(cudnn.cudnnGraphNotSupportedError, match=match):
        build(x, weight(512, torch.bfloat16, 42, bi_device), y_strides=y_strides)


def test_negative_row_strides_are_declined(bi_device):
    """The kernel addresses rows forward from each operand's pointer, so the engine declines a negative row stride."""
    graph = cudnn.pygraph(intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)
    xt = graph.tensor(name="X", dim=[8, 512], stride=[-576, 1], data_type=cudnn.data_type.BFLOAT16)
    wt = graph.tensor(name="scale", dim=[1, 512], stride=[512, 1], data_type=cudnn.data_type.BFLOAT16)
    et = graph.tensor(name="epsilon", dim=[1, 1], stride=[1, 1], data_type=cudnn.data_type.FLOAT, is_pass_by_value=True)
    y, _ = graph.rmsnorm(norm_forward_phase=cudnn.norm_forward_phase.INFERENCE, input=xt, scale=wt, bias=None, epsilon=et)
    y.set_output(True).set_data_type(cudnn.data_type.BFLOAT16).set_stride([512, 1])
    graph.select_numeric_notes([cudnn.numerical_note.BATCH_INVARIANT])
    with pytest.raises(cudnn.cudnnGraphNotSupportedError, match="non-negative"):
        graph.build([cudnn.heur_mode.A])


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
    hidden = 512
    x = _x(torch.bfloat16, hidden, 3, 61, bi_device)
    w = weight(hidden, torch.bfloat16, 62, bi_device)
    graph, ports, scale = _graph(x, w, training=True)
    graph.build([cudnn.heur_mode.A])
    assert list(ports[3].get_stride()) == list(x.stride())
    assert list(ports[4].get_stride()) == [9, 1, 1]
    y, rstd = exact(x.reshape(-1, hidden), w)
    assert_bitwise(_execute(graph, ports, scale, x, w), {"y": y, "rstd": rstd}, "outputs at the inferred strides")


@pytest.mark.parametrize("training", [False, True], ids=["inference", "training"])
def test_outputs_follow_a_resized_input(bi_device, training):
    """Output dims left unset follow X when X is resized after the RMSNorm node is created, as the C++ node infers
    them."""
    hidden = 512
    x = _x(torch.bfloat16, hidden, 2, 63, bi_device)[:7]
    w = weight(hidden, torch.bfloat16, 64, bi_device)
    graph, ports, scale = _graph(x[:4], w, training=training)
    ports[0].set_dim([7, hidden])
    graph.build([cudnn.heur_mode.A])
    assert list(ports[3].get_dim()) == [7, hidden]
    y, rstd = exact(x, w)
    assert_bitwise(_execute(graph, ports, scale, x, w), {"y": y, "rstd": rstd} if training else {"y": y}, "the resized rows")


def test_validate_after_build_keeps_the_layout(bi_device):
    """Validating a built graph again leaves the dims and strides its plan was built for immutable."""
    hidden = 512
    x = _x(torch.bfloat16, hidden, 2, 65, bi_device)
    w = weight(hidden, torch.bfloat16, 66, bi_device)
    graph, ports, scale = _graph(x, w, training=True)
    graph.build([cudnn.heur_mode.A])
    graph.validate()
    for tensor in ports[3:]:
        with pytest.raises(TypeError):
            tensor.dim[0] = 1
        with pytest.raises(TypeError):
            tensor.stride[0] = 1
    y, rstd = exact(x, w)
    assert_bitwise(_execute(graph, ports, scale, x, w), {"y": y, "rstd": rstd}, "outputs at the built layout")


@pytest.mark.parametrize("case", ["ragged offsets", "reordering", "pass by value"])
def test_inverse_rms_the_kernel_cannot_write_is_declined(bi_device, case):
    """The kernel writes one packed FP32 value per row, so the engine declines an inverse RMS with ragged offsets,
    storage reordering or pass by value."""
    hidden = 512
    x = _x(torch.bfloat16, hidden, 2, 67, bi_device)
    graph, ports, _ = _graph(x, weight(hidden, torch.bfloat16, 68, bi_device), training=True)
    inv = ports[4]
    if case == "ragged offsets":
        inv.set_ragged_offset(graph.tensor(name="offsets", dim=[ROWS + 1, 1], stride=[1, 1], data_type=cudnn.data_type.INT32))
    elif case == "reordering":
        inv.set_reordering_type(cudnn.tensor_reordering.F16x16)
    else:
        inv.set_is_pass_by_value(True)
    with pytest.raises(cudnn.cudnnGraphNotSupportedError, match="inverse RMS"):
        graph.build([cudnn.heur_mode.A])


def test_note_selected_after_validate(bi_device):
    """A graph validated before it requests the note still reaches the engine."""
    hidden = 512
    x = _x(torch.bfloat16, hidden, 2, 71, bi_device)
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
    x = _x(torch.bfloat16, hidden, 2, 81, bi_device)
    w = weight(hidden, torch.bfloat16, 82, bi_device)
    graph, ports, scale = _graph(x, w)
    try:
        graph.key()
    except RuntimeError:
        pass  # the backend's rejection; the next call lowers again instead of reusing it
    graph.build([cudnn.heur_mode.A])
    assert_bitwise(_execute(graph, ports, scale, x, w), {"y": exact(x, w)[0]}, "exact model")
