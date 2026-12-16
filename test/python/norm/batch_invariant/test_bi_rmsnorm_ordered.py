# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Ordered execution (``tensor_uids``) of batch-invariant RMSNorm plans.

An ordered execute whose geometry the plan has executed launches from the native binder
(``python/pygraph/norm_bi_binding.cpp``); an execute it cannot finish (a geometry the plan has not seen, a buffer that
fails a check, a producer the native reader does not observe) takes the Python execute. Either way the bytes are those
of the mapping execute, and every check on the buffers runs on every execute.
"""

import contextlib

import pytest
import torch

from bi_rmsnorm_utils import EPS, adversarial, build, build_add, build_block_quant, build_quant, weight
from determinism_utils import assert_bitwise

pytestmark = pytest.mark.L0

ROWS, HIDDEN = 64, 4096


@contextlib.contextmanager
def ordered(graph):
    """``graph`` executing its mapping-form calls in the ordered form (buffers in a sequence, ``tensor_uids``)."""
    mapping = graph.execute

    def execute(pack, workspace=None, **overrides):
        return mapping(list(pack.values()), workspace, tensor_uids=[t.get_uid() for t in pack], **overrides)

    graph.execute = execute
    try:
        yield
    finally:
        del graph.execute


def native_launches(graph) -> int:
    (plan,) = graph._compiled_plans.values()
    return plan._binder.native_launches if plan._binder else 0


#: Graphs of each epilogue, built for ``ROWS`` rows with shape overrides.
CASES = {
    "inference": lambda x, r, w: build(x, w, override=True),
    "training": lambda x, r, w: build(x, w, override=True, training=True),
    "residual": lambda x, r, w: build_add(x, r, w, override=True),
    "residual-fp32-sum": lambda x, r, w: build_add(x, r, w, override=True, fp32_sum=True),
    "fp8-div": lambda x, r, w: build_quant(x, w, op="div", override=True),
    "fp8-residual-copy": lambda x, r, w: build_quant(x, w, residual=r, fp32_sum=True, y_copy=torch.bfloat16, override=True),
    "nvfp4-both-layouts": lambda x, r, w: build_block_quant(x, w, recipe="nvfp4", layout=("128x4", "linear"), override=True),
    "mxfp4-residual": lambda x, r, w: build_block_quant(x, w, recipe="mxfp4", residual=r, fp32_sum=True, override=True),
    "fp8-1x128": lambda x, r, w: build_block_quant(x, w, recipe="fp8_1x128", residual=r, fp32_sum=True, override=True),
    "zero-centered": lambda x, r, w: build(x, w, override=True, zero_centered="fp32"),
    "zero-centered-host-offset": lambda x, r, w: build(x, w, override=True, zero_centered="fp32", host_one=True),
}


def _operands(device):
    x = adversarial(ROWS, HIDDEN, torch.bfloat16, 61, device)
    r = adversarial(ROWS, HIDDEN, torch.bfloat16, 62, device)
    return x, r, weight(HIDDEN, torch.bfloat16, 63, device)


@pytest.mark.parametrize("case", list(CASES))
def test_ordered_executes_give_the_mapping_bytes(bi_device, case):
    """Ordered executes at row counts seen before launch natively and give the bytes the mapping execute gives; a row
    count not seen in the ordered form takes the Python execute once."""
    graph, run = CASES[case](*_operands(bi_device))
    mapping = {rows: run(rows) for rows in (7, 33, ROWS)}
    with ordered(graph):
        for rows in (7, 33, 7, ROWS, 33):
            assert_bitwise(run(rows), mapping[rows], f"{case}: {rows} rows in the ordered form")
    assert native_launches(graph) == 2, case


def _plain(device):
    """A plain override graph and ``execute(x, y, eps, rows=16, form="ordered")``: the ordered or mapping execute of
    ``rows`` rows over caller buffers."""
    x, _, w = _operands(device)
    graph, _ = build(x, w, override=True)
    tensors = [graph.find_tensor(name) for name in ("X", "scale", "epsilon", "rmsnorm::Y")]

    def execute(xs, ys, eps, rows=16, form="ordered", sync=True):
        buffers = [xs, w.view(1, -1), eps, ys]
        overrides = dict(
            override_uids=[tensors[0].get_uid(), tensors[3].get_uid()],
            override_shapes=[[rows, HIDDEN], [rows, HIDDEN]],
            override_strides=[[HIDDEN, 1], [HIDDEN, 1]],
        )
        if form == "ordered":
            graph.execute(buffers, None, tensor_uids=[t.get_uid() for t in tensors], **overrides)
        else:
            graph.execute(dict(zip(tensors, buffers)), None, **overrides)
        if sync:
            torch.cuda.synchronize()

    return graph, execute, x


def _y(device, rows=16, dtype=torch.bfloat16):
    return torch.full((rows, HIDDEN), float("nan"), dtype=dtype, device=device)


@pytest.mark.parametrize(
    "case, match",
    [
        ("unaligned X", "aligned"),
        ("short Y", "bytes"),
        ("FP32 Y", "declared dtype"),
        ("Y over part of X", "overlaps"),
        ("epsilon on the device", "host FP32 scalar"),
    ],
)
def test_a_recorded_geometry_still_checks_its_buffers(bi_device, case, match):
    """After the geometry launches natively, an execute whose buffers break a check raises the Python execute's error,
    and the next valid execute launches natively again."""
    graph, execute, x = _plain(bi_device)
    eps = torch.full((1, 1), EPS)
    want = _y(bi_device)
    execute(x[:16], want, eps)
    execute(x[:16], _y(bi_device), eps)
    assert native_launches(graph) == 1
    flat = torch.empty(16 * HIDDEN + 8, dtype=torch.bfloat16, device=bi_device)
    bad = {
        "unaligned X": lambda: execute(flat[1 : 1 + 16 * HIDDEN].view(16, HIDDEN).copy_(x[:16]), _y(bi_device), eps),
        "short Y": lambda: execute(x[:16], _y(bi_device, rows=8), eps),
        "FP32 Y": lambda: execute(x[:16], _y(bi_device, dtype=torch.float32), eps),
        "Y over part of X": lambda: execute(x[:16], x[8:24], eps),
        "epsilon on the device": lambda: execute(x[:16], _y(bi_device), eps.cuda()),
    }
    with pytest.raises(ValueError, match=match):
        bad[case]()
    got = _y(bi_device)
    execute(x[:16], got, eps)
    assert torch.equal(got.view(torch.int16), want.view(torch.int16))
    assert native_launches(graph) == 2


def test_each_execute_reads_its_epsilon_and_buffers(bi_device):
    """The native launch takes this execute's buffers and epsilon: other rows and another epsilon give the bytes the
    mapping execute gives for them."""
    graph, execute, x = _plain(bi_device)
    for xs, eps in ((x[:16], EPS), (x[16:32], EPS), (x[16:32], 1e-2), (x[32:48], 1e-2)):
        got, want = _y(bi_device), _y(bi_device)
        execute(xs, got, torch.full((1, 1), eps))
        execute(xs, want, torch.full((1, 1), eps), form="mapping")
        assert torch.equal(got.view(torch.int16), want.view(torch.int16)), eps
    assert native_launches(graph) == 3


def test_a_captured_ordered_execute_replays_its_bytes(bi_device):
    """Ordered executes captured into a CUDA graph at a recorded geometry replay the eager bytes."""
    graph, execute, x = _plain(bi_device)
    eps = torch.full((1, 1), EPS)
    eager = _y(bi_device)
    execute(x[:16], eager, eps)
    execute(x[:16], _y(bi_device), eps)
    captured = _y(bi_device)
    cuda_graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(cuda_graph):
        execute(x[:16], captured, eps, sync=False)
    cuda_graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(captured.view(torch.int16), eager.view(torch.int16))
    assert native_launches(graph) == 2


def test_a_recorded_geometry_reads_the_offset_at_every_execute(bi_device):
    """A zero-centered scale's RUNTIME_PARAM offset launches natively unbound and bound to 1; bound to another value the
    execute raises the Python execute's error."""
    x, _, w = _operands(bi_device)
    graph, _ = build(x, w, override=True, zero_centered="fp32")
    tensors = [graph.find_tensor(name) for name in ("X", "scale", "epsilon", "rmsnorm::Y")]
    one = graph.find_tensor("one")
    eps = torch.full((1, 1), EPS)

    def execute(ys, offset=None):
        buffers, uids = [x[:16], w.view(1, -1), eps, ys], [t.get_uid() for t in tensors]
        if offset is not None:
            buffers.append(offset)
            uids.append(one.get_uid())
        rows = dict(override_shapes=[[16, HIDDEN]] * 2, override_strides=[[HIDDEN, 1]] * 2)
        graph.execute(buffers, None, tensor_uids=uids, override_uids=[tensors[0].get_uid(), tensors[3].get_uid()], **rows)
        torch.cuda.synchronize()

    want = _y(bi_device)
    execute(want)
    for offset in (None, torch.ones((1, 1))):
        got = _y(bi_device)
        execute(got, offset)
        assert torch.equal(got.view(torch.int16), want.view(torch.int16)), offset
    assert native_launches(graph) == 2
    with pytest.raises(ValueError, match="offset of 1"):
        execute(_y(bi_device), torch.full((1, 1), 2.0))
    assert native_launches(graph) == 2


def test_a_host_scalar_that_names_no_device_takes_the_python_execute(bi_device):
    """Epsilon bound as a bare address takes the Python execute, which asks the runtime where it lives: a host address
    is read, a device address is rejected without a host read."""
    graph, execute, x = _plain(bi_device)
    eps = torch.full((1, 1), EPS)
    want = _y(bi_device)
    execute(x[:16], want, eps)
    execute(x[:16], _y(bi_device), eps)
    assert native_launches(graph) == 1
    got = _y(bi_device)
    execute(x[:16], got, eps.data_ptr())
    assert torch.equal(got.view(torch.int16), want.view(torch.int16))
    on_device = eps.to(bi_device)
    with pytest.raises(ValueError, match="host FP32 scalar"):
        execute(x[:16], _y(bi_device), on_device.data_ptr())
    assert native_launches(graph) == 1


#: Positions of the output pointers in the kernel's host signature (``kernel.Compiled.execute``): Y, the inverse RMS,
#: the sum, Q, the scale bytes and the linear scale bytes. Every other argument but the stream is an input pointer, a
#: row count, a stride, epsilon or the grid.
OUTPUT_ARGUMENTS = (2, 3, 12, 17, 21, 22)


@pytest.mark.parametrize("case", list(CASES))
def test_the_native_launch_frame_is_the_python_launch_frame(bi_device, case):
    """The binder calls the kernel's positional entry with the frame the Python execute passes it: every argument of
    the host signature, the optional slots included, in the same position. Outputs are fresh buffers per execute, so an
    output argument matches in being set or not; every other argument matches exactly."""
    from cudnn.frost import compiled_cache

    frames = {"python": [], "native": []}

    class Recorder:
        def __init__(self, launch):
            self.launch = launch
            raw = compiled_cache.positional_entry(launch)
            self._compiled_cache_raw = lambda *args: (frames["native"].append(args), raw(*args))[1]

        def __call__(self, *args):
            frames["python"].append(args)
            return self.launch(*args)

    graph, run = CASES[case](*_operands(bi_device))
    (plan,) = graph._compiled_plans.values()
    kernels = list(plan.kernels.values())
    originals = [compiled.launch for compiled in kernels]
    for compiled in kernels:
        object.__setattr__(compiled, "launch", Recorder(compiled.launch))
    try:
        with ordered(graph):
            run(7)
            run(7)
    finally:
        for compiled, launch in zip(kernels, originals):
            object.__setattr__(compiled, "launch", launch)
    assert len(frames["python"]) == 1 and len(frames["native"]) == 1, case
    (python,), (native,) = frames["python"], frames["native"]
    assert len(native) == len(python) == 24, case
    for position, (want, got) in enumerate(zip(python[:-1], native[:-1])):
        if position in OUTPUT_ARGUMENTS:
            assert bool(want) == bool(got), (case, position)
        else:
            assert want == got and type(want) is type(got), (case, position, want, got)
    assert native[-1] is not None, case
