# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The int8 / FP8 forward engines at KERNEL_CFG 26 to 31 need a channels-last image and filter (conv/frost/backend_guard.py)."""

import cudnn
import pytest
from cudnn.conv.frost import backend_guard as guard
from cudnn.engines import manifest
from cudnn.engines.engine_ids import BACKEND_HEURISTIC_ENGINE_ID


@pytest.fixture
def affected_backend(monkeypatch):
    monkeypatch.setattr(guard, "CHANNELS_LAST_ONLY_FIXED_IN", None)


BAD = {cudnn.knob_type.KERNEL_CFG: 26}
INT8, FP8 = cudnn.data_type.INT8, cudnn.data_type.FP8_E4M3
CASES = [(INT8, 71), (FP8, 7)]
# name: image, filter, stride, padding. On cc 8.9 an affected backend lists a wrong plan first for each of them.
SHAPES = {
    "3d": ((2, 32, 5, 16, 16), (32, 32, 3, 3, 3), 1, 1),
    "3d_grouped": ((2, 32, 5, 16, 16), (32, 16, 3, 3, 3), 1, 1),
    "2d_strided": ((1, 32, 48, 48), (64, 32, 7, 7), 2, 3),
    "2d_grouped": ((2, 64, 32, 32), (64, 16, 3, 3), 1, 1),
}


def _strides(dim, layout):
    order = {"last": [0, *range(2, len(dim)), 1], "first": list(range(len(dim))), "permuted": [0, *reversed(range(2, len(dim))), 1]}[layout]
    stride, step = [0] * len(dim), 1
    for axis in reversed(order):
        stride[axis], step = step, step * dim[axis]
    return stride


def _graph(dtype, image="first", weight="last", shape="3d", relu=False, identity=False, handle=None):
    inner = cudnn.data_type.INT32 if dtype == INT8 else cudnn.data_type.FLOAT
    x, w, stride, padding = SHAPES[shape]
    g = cudnn.pygraph(io_data_type=dtype, intermediate_data_type=inner, compute_data_type=inner, **({} if handle is None else {"handle": handle}))
    X = g.tensor(dim=x, stride=_strides(x, image), data_type=dtype)
    W = g.tensor(dim=w, stride=_strides(w, weight), data_type=dtype)
    n = len(x) - 2
    Y = g.conv_fprop(
        image=g.identity(X).set_data_type(dtype) if identity else X,
        weight=W,
        padding=[padding] * n,
        stride=[stride] * n,
        dilation=[1] * n,
        compute_data_type=inner,
    )
    if relu:
        Y.set_data_type(cudnn.data_type.FLOAT)
        Y = g.relu(Y, compute_data_type=cudnn.data_type.FLOAT)
    out = (x[0], w[0], *((i + 2 * padding - k) // stride + 1 for i, k in zip(x[2:], w[2:])))
    Y.set_output(True).set_data_type(cudnn.data_type.FLOAT).set_dim(out).set_stride(_strides(out, "last"))
    return g, X, W, Y


@pytest.mark.L0
@pytest.mark.cpu_only_test
@pytest.mark.parametrize("dtype,engine", CASES)
@pytest.mark.parametrize(
    "image,weight,bad", [("first", "last", True), ("last", "first", True), ("first", "first", True), ("last", "last", False), ("permuted", "last", False)]
)
def test_only_the_channels_last_configuration_is_declined(affected_backend, dtype, engine, image, weight, bad):
    g = _graph(dtype, image, weight)[0]
    decline = g._backend_plan_guard()
    declined = {c for c in range(42) if decline(engine, {cudnn.knob_type.KERNEL_CFG: c}) is not None}
    assert declined == (set(range(26, 32)) if bad else set())
    assert decline(engine, {}) is None
    assert decline(72, BAD) is None
    assert (decline(BACKEND_HEURISTIC_ENGINE_ID, None) is not None) is bad


@pytest.mark.L0
@pytest.mark.cpu_only_test
@pytest.mark.parametrize("enabled", ["0", "1"])
@pytest.mark.parametrize("relu", [False, True])
def test_guard_does_not_depend_on_the_familys_engines_or_facts(affected_backend, monkeypatch, enabled, relu):
    monkeypatch.setenv("CUDNN_FRONTEND_ENABLE_FROST_ENGINES", enabled)
    g = _graph(INT8, relu=relu)[0]
    assert manifest.resolve_backend_plan_guard(manifest.family_for(g)) is guard.backend_plan_guard
    assert "KERNEL_CFG 26 to 31" in g._backend_plan_guard()(71, BAD)


@pytest.mark.L0
@pytest.mark.cpu_only_test
def test_a_pin_waits_for_the_layout_the_backend_infers(affected_backend, monkeypatch):
    """The stride of a virtual image is provisional before lowering, so it must not refuse a pin; the check after lowering does."""
    g = _graph(INT8, "last", identity=True)[0]
    decline = g._backend_plan_guard()
    assert decline(71, BAD) is None
    assert decline(BACKEND_HEURISTIC_ENGINE_ID, None) is not None
    image = next(node for node in g.nodes if node.node_type == cudnn.NodeType.CONV_FPROP).inputs["image"]
    dim = SHAPES["3d"][0]
    monkeypatch.setattr(g, "_cpp_bog_done", True)
    monkeypatch.setattr(image, "dim", dim)
    for layout, bad in (("last", False), ("first", True)):
        monkeypatch.setattr(image, "stride", _strides(dim, layout))
        assert (decline(71, BAD) is not None) is bad


@pytest.mark.L0
@pytest.mark.cpu_only_test
def test_half_precision_is_not_declined(affected_backend):
    decline = _graph(cudnn.data_type.BFLOAT16)[0]._backend_plan_guard()
    assert decline(BACKEND_HEURISTIC_ENGINE_ID, None) is None
    assert decline(7, BAD) is None


@pytest.mark.L0
@pytest.mark.cpu_only_test
@pytest.mark.parametrize("fixed_in,declined", [(None, True), (93100, True), (93000, False)])
def test_guard_ends_at_the_recorded_version(monkeypatch, fixed_in, declined):
    monkeypatch.setattr(cudnn, "backend_version", lambda: 93000)
    monkeypatch.setattr(guard, "CHANNELS_LAST_ONLY_FIXED_IN", fixed_in)
    assert (_graph(INT8)[0]._backend_plan_guard()(71, BAD) is not None) is declined


def _operands(dtype, image, weight, shape):
    import torch

    torch.manual_seed(0)
    x_dim, w_dim, stride, padding = SHAPES[shape]
    last = torch.channels_last_3d if len(x_dim) == 5 else torch.channels_last

    def one(dim, layout):
        values = torch.randint(-127, 128, dim, device="cuda").to(torch.int8) if dtype == INT8 else torch.randn(dim, device="cuda").to(torch.float8_e4m3fn)
        return values.contiguous(memory_format=last if layout == "last" else torch.contiguous_format)

    x, w = one(x_dim, image), one(w_dim, weight)
    conv = torch.nn.functional.conv3d if len(x_dim) == 5 else torch.nn.functional.conv2d
    return x, w, conv(x.double(), w.double(), stride=stride, padding=padding, groups=x_dim[1] // w_dim[1]).contiguous(memory_format=last)


def _relative_error(g, X, W, Y, x, w, ref, index=None):
    """Error of the selected plan, or of the plan at ``index``. The output starts as NaN: an unwritten element fails."""
    import torch

    y = torch.full_like(ref, float("nan"), dtype=torch.float32)
    size = g.get_workspace_size() if index is None else g.get_workspace_size_plan_at_index(index)
    workspace = torch.empty(max(1, size), device="cuda", dtype=torch.uint8)
    pack = {X: x, W: w, Y: y}
    torch.cuda.synchronize()  # the handle's stream does not wait for the fills above
    g.execute(pack, workspace) if index is None else g.execute_plan_at_index(pack, workspace, index)
    torch.cuda.synchronize()
    return ((y.double() - ref).abs().max() / ref.abs().max()).nan_to_num(float("inf")).item()


def _skip_without_fp8(dtype):
    import torch

    if dtype == FP8 and torch.cuda.get_device_capability() < (8, 9):
        pytest.skip("cuDNN has no FP8 convolution before cc 8.9")


def _check_default_plan(handle, dtype, shape, image, weight):
    _skip_without_fp8(dtype)
    x, w, ref = _operands(dtype, image, weight, shape)
    g, X, W, Y = _graph(dtype, image, weight, shape, handle=handle)
    try:
        g.build([cudnn.heur_mode.A, cudnn.heur_mode.FALLBACK])
    except cudnn.cudnnGraphNotSupportedError as exc:
        pytest.skip(f"no plan supports this graph here: {exc}")
    assert _relative_error(g, X, W, Y, x, w, ref) <= (0 if dtype == INT8 else 1e-3)


@pytest.mark.L0
@pytest.mark.parametrize("dtype", [INT8, FP8])
def test_default_plan_is_right_for_a_channels_first_image(cudnn_handle, dtype):
    _check_default_plan(cudnn_handle, dtype, "3d", "first", "last")


@pytest.mark.L1
@pytest.mark.parametrize("dtype", [INT8, FP8])
@pytest.mark.parametrize(
    "shape,image,weight",
    [("2d_strided", "first", "last"), ("3d_grouped", "first", "last"), ("2d_grouped", "last", "first"), ("3d", "last", "first"), ("3d", "last", "last")],
)
def test_default_plan_is_right_for_the_declared_layout(cudnn_handle, dtype, shape, image, weight):
    _check_default_plan(cudnn_handle, dtype, shape, image, weight)


@pytest.mark.L0
@pytest.mark.parametrize("dtype,engine", CASES)
def test_channels_last_guard_is_current(cudnn_handle, monkeypatch, dtype, engine):
    """Measures the withheld configurations themselves. Fails once a backend is right or refuses the layout, and when one is wrong again above the recorded fix."""
    _skip_without_fp8(dtype)
    fixed_in = guard.CHANNELS_LAST_ONLY_FIXED_IN
    monkeypatch.setattr(guard, "CHANNELS_LAST_ONLY_FIXED_IN", 0)
    served, wrong = {"last": 0, "first": 0}, 0
    for image in served:
        x, w, ref = _operands(dtype, image, "last", "3d")
        for config in sorted(guard.CHANNELS_LAST_ONLY_KERNEL_CFGS):
            g, X, W, Y = _graph(dtype, image, handle=cudnn_handle)
            try:
                g.create_execution_plan(engine, {cudnn.knob_type.KERNEL_CFG: config})
                g.build_plan_at_index(0)
            except cudnn.cudnnGraphNotSupportedError:
                continue
            served[image] += 1
            error = _relative_error(g, X, W, Y, x, w, ref, 0)
            wrong += image == "first" and error > 0.01
            assert image == "first" or error <= (0 if dtype == INT8 else 1e-3), f"control: channels-last operands, KERNEL_CFG={config}"
    if not served["last"]:
        pytest.skip("these configurations are not available here")
    if fixed_in is not None and cudnn.backend_version() >= fixed_in:
        assert not wrong, f"cuDNN {cudnn.backend_version()} is wrong on {wrong} configurations: CHANNELS_LAST_ONLY_FIXED_IN={fixed_in} no longer holds"
        return
    assert (
        wrong
    ), f"cuDNN {cudnn.backend_version()} is right on {served['first']} configurations and refuses the others: record it as CHANNELS_LAST_ONLY_FIXED_IN"
