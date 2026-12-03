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
        ("overlapping Y outer stride", [4, 8, 512], [4096, 512, 1], [2048, 512, 1], "must not overlap"),
        ("0-stride Y broadcast", [4, 8, 512], [0, 512, 1], [0, 512, 1], "must not overlap"),
        ("unaligned row stride", [8, 512], [580, 1], None, "multiples of"),
        ("non-contiguous norm axis", [8, 512], [1024, 2], None, "packed"),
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


def _nd_graph(x, scale, *, training=False, override=False, y_strides=None, rstd_strides=None):
    """Build a batch-invariant RMSNorm graph over arbitrary ND tensors and optional explicit output strides."""
    graph = cudnn.pygraph(
        intermediate_data_type=cudnn.data_type.FLOAT,
        compute_data_type=cudnn.data_type.FLOAT,
        is_override_shape_enabled=override,
    )
    xt = graph.tensor(name="X", dim=x.size(), stride=x.stride(), data_type=x.dtype)
    wt = graph.tensor(name="scale", dim=scale.size(), stride=scale.stride(), data_type=scale.dtype)
    eps_cpu = torch.full((1,) * x.dim(), EPS, dtype=torch.float32)
    et = graph.tensor_like(eps_cpu, name="epsilon")
    phase = cudnn.norm_forward_phase.TRAINING if training else cudnn.norm_forward_phase.INFERENCE
    yt, inv = graph.rmsnorm(name="rmsnorm", norm_forward_phase=phase, input=xt, scale=wt, bias=None, epsilon=et)
    yt.set_output(True).set_data_type(x.dtype)
    if y_strides is not None:
        yt.set_dim(list(x.shape)).set_stride(list(y_strides))
    if inv is not None:
        inv.set_output(True).set_data_type(torch.float32)
        if rstd_strides is not None:
            pad = x.dim() - scale.dim()
            ps = (1,) * pad + tuple(scale.shape)
            rstd_shape = [1 if s != 1 else d for d, s in zip(x.shape, ps)]
            inv.set_dim(rstd_shape).set_stride(list(rstd_strides))
    graph.select_numeric_notes([cudnn.numerical_note.BATCH_INVARIANT])
    graph.build([cudnn.heur_mode.A])
    return graph, (xt, wt, et, yt, inv), eps_cpu


def _run_nd(graph, ports, eps_cpu, x, scale, *, override=None):
    """Execute an ND RMSNorm graph with freshly NaN-filled outputs at the active shapes and strides."""
    xt, wt, et, yt, inv = ports
    if override is not None:
        y_shape, y_stride = override["y_shape"], override["y_stride"]
        r_shape = override.get("r_shape")
        r_stride = override.get("r_stride")
        kwargs = dict(
            override_uids=[t.get_uid() for t in ([xt, yt] + ([inv] if inv is not None else []))],
            override_shapes=[list(x.shape), list(y_shape)] + ([list(r_shape)] if inv is not None else []),
            override_strides=[list(x.stride()), list(y_stride)] + ([list(r_stride)] if inv is not None else []),
        )
    else:
        y_shape, y_stride = list(yt.get_dim()), list(yt.get_stride())
        r_shape = list(inv.get_dim()) if inv is not None else None
        r_stride = list(inv.get_stride()) if inv is not None else None
        kwargs = {}
    y = torch.empty_strided(y_shape, y_stride, dtype=x.dtype, device=x.device).fill_(float("nan"))
    pack = {xt: x, wt: scale, et: eps_cpu, yt: y}
    out = {"y": y}
    if inv is not None:
        rstd = torch.empty_strided(r_shape, r_stride, dtype=torch.float32, device=x.device).fill_(float("nan"))
        pack[inv] = rstd
        out["rstd"] = rstd
    graph.execute(pack, torch.empty(graph.get_workspace_size(), dtype=torch.uint8, device=x.device), **kwargs)
    return out


def _exact_nd(x, scale, norm_axes):
    """Exact reference for arbitrary contiguous normalized axes (``norm_axes`` ordered inner-to-outer)."""
    row_axes = tuple(i for i in range(x.dim()) if i not in norm_axes)
    outer_to_inner_norm = tuple(reversed(norm_axes))
    perm = row_axes + outer_to_inner_norm
    inv_perm = [0] * x.dim()
    for pos, ax in enumerate(perm):
        inv_perm[ax] = pos
    x_flat = x.permute(perm).contiguous().reshape(-1, sum([1]) * (x.numel() // max(1, torch.Size([x.shape[a] for a in row_axes]).numel())))
    pad = x.dim() - scale.dim()
    s_full = scale.reshape((1,) * pad + tuple(scale.shape))
    w_flat = s_full.permute(perm).contiguous().reshape(-1)
    y_flat, rstd_flat = exact(x_flat, w_flat)
    y_perm_shape = tuple(x.shape[a] for a in row_axes) + tuple(x.shape[a] for a in outer_to_inner_norm)
    y = y_flat.reshape(y_perm_shape).permute(inv_perm).contiguous()
    rstd_perm_shape = tuple(x.shape[a] for a in row_axes) + (1,) * len(norm_axes)
    rstd = rstd_flat.reshape(rstd_perm_shape).permute(inv_perm).contiguous()
    return y, rstd


QK_CASES = [
    pytest.param(torch.bfloat16, 128, "packed", id="bf16-d128-packed-y"),
    pytest.param(torch.bfloat16, 128, "qkv", id="bf16-d128-qkv-y"),
    pytest.param(torch.float16, 64, "packed", id="fp16-d64-packed-y"),
    pytest.param(torch.float32, 128, "qkv", id="fp32-d128-qkv-y"),
]


@pytest.mark.parametrize("training", [False, True], ids=["inference", "training"])
@pytest.mark.parametrize("dtype, hidden, y_kind", QK_CASES)
def test_qknorm_3d_strided_matches_exact_and_replays(bi_device, dtype, hidden, y_kind, training):
    """3-D QK-norm ``[T, H_q, D]`` sliced from packed QKV ``[T, H_qkv, D]`` matches the exact model bit-for-bit."""
    tokens, h_q, h_qkv = 37, 8, 12
    qkv = adversarial(tokens * h_qkv, hidden, dtype, 101, bi_device).view(tokens, h_qkv, hidden)
    q = qkv[:, :h_q, :]
    w = weight(hidden, dtype, 102, bi_device)
    y_strides = [h_qkv * hidden, hidden, 1] if y_kind == "qkv" else None
    graph, run = build(q, w, training=training, y_strides=y_strides)
    assert graph.selected_engine.name == "batch_invariant_rmsnorm"
    got = _rows(assert_replays(run))
    y_ref, rstd_ref = exact(q.contiguous().reshape(-1, hidden), w)
    assert_bitwise(got, {"y": y_ref, "rstd": rstd_ref} if training else {"y": y_ref}, "exact model")
    packed = build(q.contiguous(), w, training=training)[1]()
    assert_bitwise(got, _rows(packed), "packed Q rows")


def test_qknorm_3d_is_batch_invariant_and_sync_free(bi_device):
    """QK-norm preserves every token/head output under batch reordering, slicing, K/V mutation, and runs sync-free."""
    tokens, h_q, h_qkv, hidden = 37, 8, 12, 128
    qkv = adversarial(tokens * h_qkv, hidden, torch.bfloat16, 111, bi_device).view(tokens, h_qkv, hidden)
    w = weight(hidden, torch.bfloat16, 112, bi_device)

    def run(src):
        return build(src[:, :h_q, :], w, training=True)[1]()

    full = run(qkv)
    rows = [29, 0, 29, 36, 17]
    assert_bitwise(run(qkv[rows]), {k: v[rows] for k, v in full.items()}, "reordered and duplicated tokens")
    assert_bitwise(run(qkv[29:30]), {k: v[29:30] for k, v in full.items()}, "single token")
    mutated = adversarial(tokens * h_qkv, hidden, torch.bfloat16, 113, bi_device).view(tokens, h_qkv, hidden)
    mutated[29, :h_q, :] = qkv[29, :h_q, :]
    assert_bitwise({k: v[29] for k, v in run(mutated).items()}, {k: v[29] for k, v in full.items()}, "mutated K/V and neighbor tokens")

    # Sync-free check on a steady-state execute (graph already built, buffers preallocated).
    graph, ports, eps_cpu = _nd_graph(qkv[:, :h_q, :], w.view(1, 1, hidden), training=True)
    xt, wt, et, yt, inv = ports
    y = torch.empty_strided(yt.get_dim(), yt.get_stride(), dtype=torch.bfloat16, device=bi_device)
    rstd = torch.empty_strided(inv.get_dim(), inv.get_stride(), dtype=torch.float32, device=bi_device)
    ws = torch.empty(graph.get_workspace_size(), dtype=torch.uint8, device=bi_device)
    pack = {xt: qkv[:, :h_q, :], wt: w.view(1, 1, hidden), et: eps_cpu, yt: y, inv: rstd}
    prev = torch.cuda.get_sync_debug_mode()
    torch.cuda.set_sync_debug_mode("error")
    try:
        graph.execute(pack, ws)
    finally:
        torch.cuda.set_sync_debug_mode(prev)
    assert_bitwise({"y": y, "rstd": rstd}, full, "sync-free execute")


@pytest.mark.parametrize("training", [False, True], ids=["inference", "training"])
@pytest.mark.parametrize(
    "case, x_strides, y_strides, rstd_strides",
    [
        ("packed-outer-inferred", [1920, 640, 320, 1, 64], None, None),
        ("strided-outer", [2560, 832, 384, 1, 64], [2560, 832, 384, 1, 64], None),
    ],
)
def test_5d_non_trailing_contiguous_reduction(bi_device, case, x_strides, y_strides, rstd_strides, training):
    """Arbitrary 5-D layout ``(d1, d2, d3, d4_red, d5)`` with contiguous non-trailing reduction axis ``stride[3] == 1``."""
    shape = (2, 3, 2, 64, 5)
    x = _strided(shape, x_strides, torch.bfloat16, bi_device, 121)
    scale = weight(64, torch.bfloat16, 122, bi_device).view(1, 1, 1, 64, 1)
    graph, ports, eps_cpu = _nd_graph(x, scale, training=training, y_strides=y_strides, rstd_strides=rstd_strides)
    assert graph.selected_engine.name == "batch_invariant_rmsnorm"
    if y_strides is None:
        assert list(ports[3].get_stride()) == list(x_strides)
    got = _run_nd(graph, ports, eps_cpu, x, scale)
    y_ref, rstd_ref = _exact_nd(x, scale, norm_axes=(3,))
    expected = {"y": y_ref, "rstd": rstd_ref} if training else {"y": y_ref}
    assert_bitwise({k: v.contiguous() for k, v in got.items()}, expected, case)


@pytest.mark.parametrize("training", [False, True], ids=["inference", "training"])
def test_permuted_row_strides(bi_device, training):
    """Transposed row axes with differing X/Y stride orders and packed ``rstd`` in X's row order."""
    hidden = 64
    x = _strided((4, 5, hidden), (hidden, 4 * hidden, 1), torch.bfloat16, bi_device, 131)
    scale = weight(hidden, torch.bfloat16, 132, bi_device).view(1, 1, hidden)
    graph, ports, eps_cpu = _nd_graph(x, scale, training=training, y_strides=(5 * hidden, hidden, 1), rstd_strides=None)
    assert graph.selected_engine.name == "batch_invariant_rmsnorm"
    got = _run_nd(graph, ports, eps_cpu, x, scale)
    y_ref, rstd_ref = _exact_nd(x, scale, norm_axes=(2,))
    expected = {"y": y_ref, "rstd": rstd_ref} if training else {"y": y_ref}
    assert_bitwise({k: v.contiguous() for k, v in got.items()}, expected, "permuted row strides")


def test_broadcast_x_and_lower_rank_scale(bi_device):
    """Exercises 0-stride read-only X broadcast and scale with rank < X rank."""
    hidden = 64
    # 0-stride broadcast on X axis 0 with non-overlapping packed Y and rstd.
    x_bcast = _strided((3, 4, hidden), (0, hidden, 1), torch.bfloat16, bi_device, 141)
    w = weight(hidden, torch.bfloat16, 142, bi_device)
    graph, ports, eps_cpu = _nd_graph(x_bcast, w.view(1, 1, hidden), training=True, y_strides=(4 * hidden, hidden, 1), rstd_strides=(4, 1, 1))
    got = _run_nd(graph, ports, eps_cpu, x_bcast, w.view(1, 1, hidden))
    y_ref, rstd_ref = _exact_nd(x_bcast, w.view(1, 1, hidden), norm_axes=(2,))
    assert_bitwise({k: v.contiguous() for k, v in got.items()}, {"y": y_ref, "rstd": rstd_ref}, "0-stride X broadcast")

    # Lower-rank scale (1-D scale on 3-D QK-norm input).
    qkv = adversarial(6 * 10, hidden, torch.bfloat16, 144, bi_device).view(6, 10, hidden)
    q = qkv[:, :6, :]
    graph_lr, ports_lr, eps_lr = _nd_graph(q, w, training=True)
    got_lr = _run_nd(graph_lr, ports_lr, eps_lr, q, w)
    y_lr, r_lr = _exact_nd(q, w, norm_axes=(2,))
    assert_bitwise({k: v.contiguous() for k, v in got_lr.items()}, {"y": y_lr, "rstd": r_lr}, "lower-rank scale")


@pytest.mark.parametrize(
    "case, norm_strides, norm_axes_order",
    [
        ("row-major-norm-axes", (16, 1), (3, 2)),
        ("transposed-norm-axes", (1, 8), (2, 3)),
    ],
)
def test_multi_axis_contiguous_reduction(bi_device, case, norm_strides, norm_axes_order):
    """Multiple normalized axes packing to a contiguous slice work in any shared element order."""
    s2, s3 = norm_strides
    x = _strided((4, 2, 8, 16), (384, 192, s2, s3), torch.bfloat16, bi_device, 151)
    scale = _strided((1, 1, 8, 16), (128, 128, s2, s3), torch.bfloat16, bi_device, 152)
    graph, ports, eps_cpu = _nd_graph(x, scale, training=True, y_strides=(256, 128, s2, s3), rstd_strides=(2, 1, 1, 1))
    assert graph.selected_engine.name == "batch_invariant_rmsnorm"
    got = _run_nd(graph, ports, eps_cpu, x, scale)
    y_ref, rstd_ref = _exact_nd(x, scale, norm_axes=norm_axes_order)
    assert_bitwise({k: v.contiguous() for k, v in got.items()}, {"y": y_ref, "rstd": rstd_ref}, case)


def test_rejected_nd_axis_order_and_rstd_layouts(bi_device):
    """Engine declines mismatched norm axis order and non-packed, misordered, or negative rstd strides."""
    # X norm axes (2, 3) have stride (16, 1) while scale has (1, 8).
    x = _strided((4, 2, 8, 16), (256, 128, 16, 1), torch.bfloat16, bi_device, 161)
    bad_scale = _strided((1, 1, 8, 16), (128, 128, 1, 8), torch.bfloat16, bi_device, 162)
    with pytest.raises(cudnn.cudnnGraphNotSupportedError, match="order"):
        _nd_graph(x, bad_scale, training=False)

    # Overlapping rstd strides.
    x3 = _strided((4, 8, 64), (512, 64, 1), torch.bfloat16, bi_device, 163)
    w = weight(64, torch.bfloat16, 164, bi_device).view(1, 1, 64)
    with pytest.raises(cudnn.cudnnGraphNotSupportedError, match="packed"):
        _nd_graph(x3, w, training=True, rstd_strides=(4, 1, 1))

    # Padded (strided) 3-D and 2-D rstd strides.
    with pytest.raises(cudnn.cudnnGraphNotSupportedError, match="packed"):
        _nd_graph(x3, w, training=True, rstd_strides=(16, 2, 1))
    x2 = adversarial(16, 64, torch.bfloat16, 165, bi_device)
    with pytest.raises(cudnn.cudnnGraphNotSupportedError, match="packed"):
        _nd_graph(x2, w.view(1, 64), training=True, rstd_strides=(2, 1))

    # Packed rstd in the wrong row order relative to transposed X.
    x_trans = _strided((4, 5, 64), (64, 256, 1), torch.bfloat16, bi_device, 166)
    with pytest.raises(cudnn.cudnnGraphNotSupportedError, match="packed"):
        _nd_graph(x_trans, w, training=True, y_strides=(320, 64, 1), rstd_strides=(5, 1, 1))

    # Negative rstd stride.
    graph = cudnn.pygraph(intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)
    xt = graph.tensor(name="X", dim=[4, 8, 64], stride=[512, 64, 1], data_type=cudnn.data_type.BFLOAT16)
    wt = graph.tensor(name="scale", dim=[1, 1, 64], stride=[64, 64, 1], data_type=cudnn.data_type.BFLOAT16)
    et = graph.tensor(name="epsilon", dim=[1, 1, 1], stride=[1, 1, 1], data_type=cudnn.data_type.FLOAT, is_pass_by_value=True)
    yt, inv = graph.rmsnorm(norm_forward_phase=cudnn.norm_forward_phase.TRAINING, input=xt, scale=wt, bias=None, epsilon=et)
    yt.set_output(True).set_data_type(cudnn.data_type.BFLOAT16).set_stride([512, 64, 1])
    inv.set_output(True).set_data_type(cudnn.data_type.FLOAT).set_dim([4, 8, 1]).set_stride([-8, 1, 1])
    graph.select_numeric_notes([cudnn.numerical_note.BATCH_INVARIANT])
    with pytest.raises(cudnn.cudnnGraphNotSupportedError, match="packed"):
        graph.build([cudnn.heur_mode.A])


@pytest.mark.parametrize("training", [False, True], ids=["inference", "training"])
def test_qknorm_3d_overrides_and_rank_padding(bi_device, training):
    """One override-enabled QK-norm graph serves varying (T, H) with packed rstd; a 4-D graph serves padded rank 2."""
    hidden, t_max, h_q, h_qkv = 128, 32, 8, 12
    qkv = adversarial(t_max * h_qkv, hidden, torch.bfloat16, 171, bi_device).view(t_max, h_qkv, hidden)
    scale = weight(hidden, torch.bfloat16, 172, bi_device).view(1, 1, hidden)
    graph, ports, eps_cpu = _nd_graph(qkv[:, :h_q, :], scale, training=training, override=True, y_strides=(h_q * hidden, hidden, 1))
    assert graph.selected_engine.name == "batch_invariant_rmsnorm"

    for t_cur, h_cur, rstd_stride in [
        (1, h_q, (h_q, 1, 1)),
        (13, 1, (1, 1, 1)),
        (13, 4, (4, 1, 1)),
        (t_max, h_q, (h_q, 1, 1)),
    ]:
        q_sub = qkv[:t_cur, :h_cur, :]
        override = dict(y_shape=(t_cur, h_cur, hidden), y_stride=(h_cur * hidden, hidden, 1), r_shape=(t_cur, h_cur, 1), r_stride=rstd_stride)
        got = _run_nd(graph, ports, eps_cpu, q_sub, scale, override=override)
        y_ref, rstd_ref = exact(q_sub.contiguous().reshape(-1, hidden), scale.view(-1))
        expected = (
            {"y": y_ref.reshape(t_cur, h_cur, hidden), "rstd": rstd_ref.reshape(t_cur, h_cur, 1)} if training else {"y": y_ref.reshape(t_cur, h_cur, hidden)}
        )
        assert_bitwise({k: v.contiguous() for k, v in got.items()}, expected, f"T={t_cur}, H={h_cur}, rstd={rstd_stride}")

    # Override rejection: changed norm dim, non-contiguous norm stride, overlapping Y.
    q_bad_dim = adversarial(2 * h_q, hidden // 2, torch.bfloat16, 173, bi_device).view(2, h_q, hidden // 2)
    with pytest.raises(ValueError, match="normalized axes"):
        _run_nd(
            graph,
            ports,
            eps_cpu,
            q_bad_dim,
            scale,
            override=dict(y_shape=q_bad_dim.shape, y_stride=q_bad_dim.stride(), r_shape=(2, h_q, 1), r_stride=(h_q, 1, 1)),
        )
    q_bad_norm = _strided((2, h_q, hidden), (h_q * hidden * 2, hidden * 2, 2), torch.bfloat16, bi_device, 174)
    with pytest.raises(ValueError, match="packed"):
        _run_nd(
            graph,
            ports,
            eps_cpu,
            q_bad_norm,
            scale,
            override=dict(y_shape=(2, h_q, hidden), y_stride=(h_q * hidden, hidden, 1), r_shape=(2, h_q, 1), r_stride=(h_q, 1, 1)),
        )
    with pytest.raises(ValueError, match="must not overlap"):
        _run_nd(
            graph,
            ports,
            eps_cpu,
            qkv[:2, :h_q, :],
            scale,
            override=dict(y_shape=(2, h_q, hidden), y_stride=(hidden, hidden, 1), r_shape=(2, h_q, 1), r_stride=(h_q, 1, 1)),
        )
    if training:
        with pytest.raises(ValueError, match="packed"):
            _run_nd(
                graph,
                ports,
                eps_cpu,
                qkv[:2, :h_q, :],
                scale,
                override=dict(y_shape=(2, h_q, hidden), y_stride=(h_q * hidden, hidden, 1), r_shape=(2, h_q, 1), r_stride=(2 * h_q, 2, 1)),
            )

    # 4-D graph (max_row_rank=3) overridden to coalesced row_rank=2 (exercises rank padding in _make_launch).
    if not training:
        x4 = _strided((2, 3, 4, hidden), (3072, 768, hidden, 1), torch.bfloat16, bi_device, 175)
        scale4 = weight(hidden, torch.bfloat16, 176, bi_device).view(1, 1, 1, hidden)
        g4, p4, eps4 = _nd_graph(x4, scale4, training=False, override=True, y_strides=(12 * hidden, 4 * hidden, hidden, 1))
        x4_r2 = _strided((2, 3, 4, hidden), (3072, 4 * hidden, hidden, 1), torch.bfloat16, bi_device, 177)
        got4 = _run_nd(g4, p4, eps4, x4_r2, scale4, override=dict(y_shape=x4_r2.shape, y_stride=(12 * hidden, 4 * hidden, hidden, 1)))
        y4_ref, _ = _exact_nd(x4_r2, scale4, norm_axes=(3,))
        assert_bitwise({"y": got4["y"].contiguous()}, {"y": y4_ref}, "4-D override padded from rank 2 to 3")


def test_nd_disk_cache_reload(bi_device):
    """Clearing the in-process memo reloads an ND kernel from the persistent disk cache."""
    from cudnn.frost import compiled_cache

    hidden = 64
    x = _strided((4, 5, hidden), (hidden, 4 * hidden, 1), torch.bfloat16, bi_device, 181)
    scale = weight(hidden, torch.bfloat16, 182, bi_device).view(1, 1, hidden)
    g1, p1, eps1 = _nd_graph(x, scale, training=True, y_strides=(5 * hidden, hidden, 1), rstd_strides=None)
    ref = _run_nd(g1, p1, eps1, x, scale)

    compiled_cache.clear_memo()
    before = compiled_cache.stats()
    g2, p2, eps2 = _nd_graph(x, scale, training=True, y_strides=(5 * hidden, hidden, 1), rstd_strides=None)
    after = compiled_cache.stats()
    assert after["hits"] > before["hits"]
    assert after["misses"] == before["misses"]
    got = _run_nd(g2, p2, eps2, x, scale)
    assert_bitwise({k: v.contiguous() for k, v in got.items()}, {k: v.contiguous() for k, v in ref.items()}, "disk cache reload")
