# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Public JAX forward and all five reverse-mode gradients."""

from functools import lru_cache
import pytest
import torch

jax = pytest.importorskip("jax")
import jax.numpy as jnp

from cudnn.ops import simplified_sparse_attention_forward_jax
from ssa_reference import check_reference, pack, sample
from test_simplified_sparse_attention import supported_gpu


@pytest.fixture
def supported_jax_gpu(supported_gpu):
    # The JAX entry points refuse SM107 (jax_api._target).
    if torch.cuda.get_device_capability() not in ((10, 0), (10, 3)):
        pytest.skip("The JAX entry points require SM100 or SM103")


pytestmark = [pytest.mark.L0, pytest.mark.usefixtures("supported_jax_gpu")]


def test_public_jax_export():
    from cudnn.simplified_sparse_attention import simplified_sparse_attention_forward_jax as package_export

    assert package_export is simplified_sparse_attention_forward_jax


def jax_inputs(inputs):
    tensors, metadata, upstream = inputs
    # Initialize XLA before a DLPack export selects its tensor's CUDA device.
    with torch.cuda.device(tensors[0].device):
        jax.local_devices(backend="gpu")

    def convert(t):
        with torch.cuda.device(t.device):
            return jax.dlpack.from_dlpack(t)

    values = tuple(convert(t) for t in tensors)
    bounds = tuple(convert(t) for t in (metadata.key_starts, metadata.key_ends, metadata.query_valid, metadata.loss_denominator))
    return values, bounds, convert(upstream)


def torch_outputs(result, device):
    with torch.cuda.device(device):
        return tuple(torch.from_dlpack(x) for x in result)


@lru_cache(maxsize=None)
def runner(topk=512, coefficient=0.1, triangular=False, backward=True):
    @jax.jit
    def train(*arrays):
        tensors, metadata, upstream = arrays[:5], arrays[5:9], arrays[9]

        def operation(*values):
            return simplified_sparse_attention_forward_jax(*values, *metadata, topk=topk, loss_coeff=coefficient, triangular_scores=triangular)

        if not backward:
            return operation(*tensors)
        (output, loss), pullback = jax.vjp(operation, *tensors)
        gradients = pullback((upstream, jnp.ones_like(loss)))
        return output, loss, *gradients

    return train


def execute(inputs, topk=512, coefficient=0.1, triangular=False, backward=True):
    with torch.cuda.device(inputs[0][0].device):
        tensors, metadata, upstream = jax_inputs(inputs)
        result = jax.block_until_ready(runner(topk, coefficient, triangular, backward)(*tensors, *metadata, upstream))
        return dict(zip(("output", "indexer_loss", "dq", "dk", "dv", "dq_idx", "dk_idx"), torch_outputs(result, inputs[0][0].device)))


@pytest.mark.parametrize("heads", [16, 32, 96], ids=lambda n: f"bf16-h{n}")
@pytest.mark.parametrize("topk", [512, 1024, 2048], ids=lambda n: f"k{n}")
def test_jit_forward_backward(heads, topk):
    inputs = pack([sample(65, heads), sample(17, heads, seed=31)])
    before = [t.clone() for t in (*inputs[0], inputs[2])]
    actual = execute(inputs, topk)
    check_reference(inputs, actual, True, topk)
    for a, b in zip((*inputs[0], inputs[2]), before):
        assert torch.equal(a, b)


def test_selected_support():
    tensors, upstream = sample(1025)
    tensors[0], tensors[3] = tensors[0][:65], tensors[3][:65]
    _, metadata, _ = pack([sample(65)])
    metadata.key_ends.fill_(1025)
    inputs = tensors, metadata, upstream[:65]
    check_reference(inputs, execute(inputs), True)


def test_triangular_and_zero_loss():
    inputs = pack([sample(17)])
    check_reference(inputs, execute(inputs, triangular=True), True)
    zero = execute(inputs, coefficient=0)
    for name in ("indexer_loss", "dq_idx", "dk_idx"):
        assert torch.count_nonzero(zero[name]) == 0


@pytest.mark.parametrize("change", ["dtype", "heads", "topk", "bounds", "denominator", "empty"])
def test_invalid_inputs(change):
    tensors, metadata, _ = jax_inputs(pack([sample(8)]))
    tensors, metadata, topk = list(tensors), list(metadata), 512
    if change == "dtype":
        tensors[0] = tensors[0].astype(jnp.float32)
    elif change == "heads":
        tensors[0] = tensors[0][:, :8]
    elif change == "topk":
        topk = 32
    elif change == "bounds":
        metadata[0] = metadata[0][:-1]
    elif change == "denominator":
        metadata[3] = metadata[3][0]
    else:
        tensors[0] = tensors[0][:0]
    with pytest.raises((ValueError, TypeError)):
        jax.jit(lambda *x: simplified_sparse_attention_forward_jax(*x, *metadata, topk=topk))(*tensors)


@pytest.mark.parametrize("captured", [False, True])
def test_mixed_architecture_rejected_before_launch(monkeypatch, captured):
    from types import SimpleNamespace
    from cudnn.simplified_sparse_attention import jax_api

    tensors, metadata, _ = jax_inputs(pack([sample(8)]))
    monkeypatch.setattr(jax, "local_devices", lambda **kw: [SimpleNamespace(compute_capability=cc) for cc in ("10.0", "10.3")])

    def forbidden(*args, **kwargs):
        raise AssertionError("Invalid placement reached the kernel")

    monkeypatch.setattr(jax_api, "_attention", forbidden)
    with pytest.raises(ValueError, match="only SM100 or only SM103"):
        if captured:
            jax.jit(lambda: simplified_sparse_attention_forward_jax(*tensors, *metadata))()
        else:
            jax.jit(lambda *x: simplified_sparse_attention_forward_jax(*x, *metadata))(*tensors)


def test_captured_jit_uses_native_buffers(monkeypatch):
    inputs = pack([sample(19)])
    tensors, metadata, _ = jax_inputs(inputs)

    def forbidden(*args, **kwargs):
        raise AssertionError("JAX execution allocated through PyTorch")

    with monkeypatch.context() as patch:
        for name in ("empty", "zeros", "empty_like", "zeros_like"):
            patch.setattr(torch, name, forbidden)
        result = jax.block_until_ready(jax.jit(lambda: simplified_sparse_attention_forward_jax(*tensors, *metadata))())
    actual = dict(zip(("output", "indexer_loss"), torch_outputs(result, inputs[0][0].device)))
    check_reference(inputs, actual, False)


def test_dense_workspace_index_limit():
    shapes = ((65536, 16, 256), (65536, 1, 256), (65536, 1, 256), (65536, 128), (65536, 128), (65536,), (65536,), (65536,), (1,))
    dtypes = (jnp.bfloat16,) * 5 + (jnp.int32, jnp.int32, jnp.bool_, jnp.float32)
    inputs = [jax.ShapeDtypeStruct(shape, dtype) for shape, dtype in zip(shapes, dtypes)]
    with pytest.raises(ValueError, match="Dense score workspace exceeds"):
        jax.eval_shape(lambda *x: simplified_sparse_attention_forward_jax(*x, triangular_scores=True), *inputs)


def test_dlpack_device_context(monkeypatch):
    from contextlib import contextmanager

    inputs = pack([sample(3)])
    active = []
    seen = []

    @contextmanager
    def device_guard(device):
        active.append(device)
        try:
            yield
        finally:
            active.pop()

    def convert(t):
        assert active == [t.device], "DLPack conversion lacks its tensor device context"
        seen.append(t)
        return t

    monkeypatch.setattr(torch.cuda, "device", device_guard)
    monkeypatch.setattr(jax.dlpack, "from_dlpack", convert)
    monkeypatch.setattr(torch, "from_dlpack", convert)
    values, bounds, upstream = jax_inputs(inputs)
    assert len(seen) == 10
    assert not active
    torch_outputs((*values, *bounds, upstream), inputs[0][0].device)
    assert len(seen) == 20
    assert not active


@pytest.mark.parametrize("fail", [False, True], ids=["success", "error"])
@pytest.mark.parametrize("entry_point", [jax_inputs, execute], ids=["convert", "execute"])
def test_jax_initialization_restores_caller_device(monkeypatch, fail, entry_point):
    from contextlib import contextmanager

    inputs = pack([sample(3)])
    caller = torch.device("cuda:1")
    current = caller
    initialized = False

    @contextmanager
    def device_guard(device):
        nonlocal current
        previous, current = current, device
        try:
            yield
        finally:
            current = previous

    def initialize(*, backend):
        nonlocal current, initialized
        assert backend == "gpu"
        initialized = True
        current = torch.device("cuda:3")
        if fail and entry_point is jax_inputs:
            raise RuntimeError("JAX initialization failed")
        return ()

    def convert(tensor):
        if not initialized:
            initialize(backend="gpu")
        assert current == tensor.device, "JAX initialization changed the DLPack device"
        return tensor

    def invoke(*arrays):
        nonlocal current
        current = torch.device("cuda:2")
        if fail:
            raise RuntimeError("JAX execution failed")
        return arrays[:2]

    monkeypatch.setattr(torch.cuda, "device", device_guard)
    monkeypatch.setattr(jax, "local_devices", initialize)
    monkeypatch.setattr(jax.dlpack, "from_dlpack", convert)
    monkeypatch.setattr(torch, "from_dlpack", convert)
    monkeypatch.setattr(jax, "block_until_ready", lambda x: x)
    monkeypatch.setitem(execute.__globals__, "runner", lambda *args: invoke)
    if fail:
        with pytest.raises(RuntimeError, match="JAX (?:initialization|execution) failed"):
            entry_point(inputs)
    else:
        actual = entry_point(inputs)
        if entry_point is execute:
            assert actual["output"] is inputs[0][0]
        else:
            assert actual[0][0] is inputs[0][0]
    assert initialized
    assert current == caller


def test_dlpack_with_another_gpu_current():
    if torch.cuda.device_count() < 2:
        pytest.skip("Requires two CUDA devices")
    with torch.cuda.device(0):
        inputs = pack([sample(17)])
    with torch.cuda.device(1):
        actual = execute(inputs)
        assert torch.cuda.current_device() == 1
    with torch.cuda.device(0):
        check_reference(inputs, actual, True)
