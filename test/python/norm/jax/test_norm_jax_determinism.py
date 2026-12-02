# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Raw-byte replay and sample isolation for the new normalization entry points."""

import numpy as np
import pytest
import torch

jax = pytest.importorskip("jax", minversion="0.9.1")
import jax.numpy as jnp

from cudnn import ops
from determinism_utils import assert_bitwise, assert_golden, assert_replays, snapshot
from test_spatial_norm_jax import invoke, reference

pytestmark = [pytest.mark.L0, pytest.mark.gpu_exclusive, pytest.mark.xdist_group(name="gpu_exclusive")]


def byte_snapshot(values):
    for name, value in values.items():
        assert np.isfinite(np.asarray(value, np.float32)).all(), f"non-finite {name}"
    return snapshot({name: torch.from_numpy(np.asarray(value).view(np.uint8).copy()) for name, value in values.items()})


def inputs(kind, dtype):
    rng = np.random.default_rng(61)
    # Adaptive affine has one row per sample here, so each gradient slot has
    # one writer. General shared affine reductions have no replay guarantee.
    shape = (2049, 1, 129) if kind == "adaptive" else (2049, 6, 129)
    parameter = (2049, 129) if kind == "adaptive" else (6,)
    args = tuple(jnp.asarray(rng.normal(size=s), dtype) for s in (shape, parameter, parameter))
    dy = jnp.asarray(rng.normal(size=shape), dtype)
    return args, dy


def runner(kind):
    variant = "layer" if kind == "adaptive" else kind

    @jax.jit
    def run(args, dy):
        y, pullback = jax.vjp(lambda args: invoke(variant, args, adaptive=kind == "adaptive"), args)
        dx, dw, db = pullback(dy)[0]
        return dict(y=y, dx=dx, dw=dw, db=db)

    return run


@pytest.mark.parametrize("kind", ["group", "instance", "adaptive"])
@pytest.mark.parametrize("dtype", [jnp.bfloat16, jnp.float16, jnp.float32])
def test_replay_and_sample_isolation(kind, dtype, cuda_device):
    args, dy = inputs(kind, dtype)
    run = runner(kind)

    def execute(args, dy):
        return byte_snapshot(run(jax.tree.map(lambda a: a.copy(), args), dy.copy()))

    before = byte_snapshot(dict(x=args[0], w=args[1], b=args[2], dy=dy))
    with torch.cuda.device(cuda_device.local_hardware_id):
        assert_replays(lambda: execute(args, dy), repeats=4)
    assert_bitwise(byte_snapshot(dict(x=args[0], w=args[1], b=args[2], dy=dy)), before, "input mutation")
    variant = "layer" if kind == "adaptive" else kind
    expected = reference(variant, *args, adaptive=kind == "adaptive")
    tolerance = 0.04 if dtype == jnp.bfloat16 else 0.005 if dtype == jnp.float16 else 5e-5
    np.testing.assert_allclose(np.asarray(run(args, dy)["y"], np.float32), np.asarray(expected, np.float32), rtol=tolerance, atol=tolerance)

    target = tuple(a[:1] if i == 0 or kind == "adaptive" else a for i, a in enumerate(args))
    isolated = execute(target, dy[:1])
    for order, slot in (([0, 1, 2], 0), ([1, 0, 2], 1), ([2, 1, 0], 2), ([0, 0], 1)):
        packed = tuple(a[jnp.asarray(order)] if i == 0 or kind == "adaptive" else a for i, a in enumerate(args))
        upstream = jnp.zeros_like(dy[jnp.asarray(order)]).at[slot].set(dy[0])
        result = run(packed, upstream)
        selected = {name: a[slot : slot + 1] if name in ("y", "dx") or kind == "adaptive" else a for name, a in result.items()}
        # Shared parameter gradients are whole-batch reductions; sample-local
        # outputs and dX are the batch-invariant contract of spatial norms.
        names = ("y", "dx", "dw", "db") if kind == "adaptive" else ("y", "dx")
        assert_bitwise(byte_snapshot({name: selected[name] for name in names}), {name: isolated[name] for name in names}, "sample isolation")


@pytest.mark.parametrize("training", [True, False])
@pytest.mark.parametrize("dtype", [jnp.bfloat16, jnp.float16, jnp.float32])
def test_batchnorm_replay(training, dtype, cuda_device):
    args, dy = inputs("instance", dtype)
    mean, var = jnp.zeros(6, jnp.float32), jnp.ones(6, jnp.float32)

    @jax.jit
    def run(args, dy, mean, var):
        def forward(args):
            return ops.batch_norm_forward_jax(*args, running_mean=mean, running_var=var, training=training)

        outputs, pullback = jax.vjp(forward, args)
        gradients = pullback((dy, jnp.zeros_like(mean), jnp.zeros_like(var)))[0]
        return dict(zip(("y", "mean", "var", "dx", "dw", "db"), (*outputs, *gradients)))

    def execute():
        return byte_snapshot(run(jax.tree.map(lambda a: a.copy(), args), dy.copy(), mean.copy(), var.copy()))

    with torch.cuda.device(cuda_device.local_hardware_id):
        assert_replays(execute, repeats=4)


@pytest.mark.parametrize("dtype", [jnp.bfloat16, jnp.float16, jnp.float32])
def test_batch_invariant_rmsnorm(dtype, cuda_device):
    if str(cuda_device.compute_capability) == "9.0":
        pytest.skip("the batch-invariant RMSNorm engine requires SM100, SM103 or SM107")
    rng = np.random.default_rng(72)
    x = jnp.asarray(rng.normal(size=(257, 1024)), dtype)
    weight = jnp.asarray(rng.uniform(0.5, 1.5, 1024), dtype)
    run = jax.jit(lambda x: ops.rms_norm_forward_jax(x, weight, batch_invariant=True)[0])
    expected = byte_snapshot(dict(y=run(x[:1])))
    for order, slot in (([0, 1, 2], 0), ([1, 0, 2], 1), ([0, 0], 1), (list(range(257)), 0)):
        actual = run(x[jnp.asarray(order)])[slot : slot + 1]
        assert_bitwise(byte_snapshot(dict(y=actual)), expected, "batch-invariant RMSNorm")


@pytest.mark.parametrize("kind", ["group", "instance", "adaptive"])
def test_golden(kind, cuda_device):
    args, dy = inputs(kind, jnp.bfloat16)
    args = tuple(a[:2] if i == 0 or kind == "adaptive" else a for i, a in enumerate(args))
    dy = dy[:2]
    run = runner(kind)
    outputs = run(args, dy)
    variant = "layer" if kind == "adaptive" else kind
    expected, pullback = jax.vjp(lambda args: reference(variant, *args, adaptive=kind == "adaptive"), args)
    reference_outputs = dict(zip(("y", "dx", "dw", "db"), (expected, *pullback(dy)[0])))
    for name, actual in outputs.items():
        np.testing.assert_allclose(np.asarray(actual, np.float32), np.asarray(reference_outputs[name], np.float32), rtol=0.04, atol=0.04)
    with torch.cuda.device(cuda_device.local_hardware_id):
        replay = assert_replays(lambda: byte_snapshot(run(args, dy)), repeats=4)
        assert_golden(
            f"norm-jax{jax.__version__}-{kind}-bf16-fprop-bprop",
            byte_snapshot(dict(x=args[0], w=args[1], b=args[2], dy=dy)),
            replay,
        )
