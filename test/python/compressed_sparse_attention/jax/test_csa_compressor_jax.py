# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest

from cudnn.frost.buffers import cutedsl_requirement_error

pytest.importorskip("cutlass")
requirement_error = cutedsl_requirement_error("CSA JAX tests")
if requirement_error:
    pytest.skip(requirement_error, allow_module_level=True)

jax = pytest.importorskip("jax")
import jax.numpy as jnp

from cudnn.ops import dsa

pytestmark = pytest.mark.L0


@pytest.fixture(autouse=True)
def require_sm100():
    from cudnn.frost.buffers import cutedsl_arch_requirement_error

    device = jax.local_devices()[0]
    capability = str(getattr(device, "compute_capability", ""))
    if device.platform != "gpu" or not capability.startswith("10."):
        pytest.skip("The JAX compressor requires the first visible GPU to be SM100-family")
    arch_error = cutedsl_arch_requirement_error(tuple(int(x) for x in capability.split(".")))
    if arch_error:
        pytest.skip(arch_error)


def _make_inputs(seed, ratio, blocks, width):
    """Random single-segment pack of ``blocks * ratio`` tokens."""
    key = jax.random.key(seed)
    kv = jax.random.normal(key, (blocks * ratio, width), jnp.bfloat16)
    score = jax.random.normal(jax.random.fold_in(key, 1), kv.shape, jnp.bfloat16)
    ape = jax.random.normal(jax.random.fold_in(key, 2), (ratio, width), jnp.float32)
    cu = jnp.array([0, blocks * ratio], jnp.int32)
    cu_comp = jnp.array([0, blocks], jnp.int32)
    return kv, score, ape, cu, cu_comp


def _check_against_reference(reference, inputs, *, ratio, coff, out_tol, grad_tol, ape_tol):
    """Compare the fused forward/backward with ``reference`` and its autodiff gradients.

    Tolerances are ``(atol, rtol)``; ``grad_tol`` applies to grad_kv and grad_score.
    """
    kv, score, ape, cu, cu_comp = inputs
    got = jax.jit(lambda x, s, a: dsa.compressor_forward_jax(x, s, a, cu, cu_comp, total_comp=kv.shape[0] // ratio, ratio=ratio, coff=coff))(kv, score, ape)
    # Outer JIT exercises initialized-output aliasing across the full backward call.
    grads = jax.jit(lambda x, s, a, dy: dsa.compressor_backward_jax(x, s, a, cu, cu_comp, dy, ratio=ratio, coff=coff))(kv, score, ape, jnp.ones_like(got))
    ref_grads = jax.grad(lambda x, s, a: reference(x, s, a).astype(jnp.float32).sum(), argnums=(0, 1, 2))(kv, score, ape)

    pairs = [(got, reference(kv, score, ape), out_tol)]
    pairs += zip(grads, ref_grads, (grad_tol, grad_tol, ape_tol))
    for actual, expected, (atol, rtol) in pairs:
        np.testing.assert_allclose(np.asarray(actual, np.float32), np.asarray(expected, np.float32), atol=atol, rtol=rtol)


@pytest.mark.parametrize("head_dim", [128, 512])
def test_csa_compressor_jax_matches_overlap_reference(head_dim):
    def reference(x, scores, bias):
        a_kv, b_kv = jnp.split(x.reshape(4, 4, 2 * head_dim), 2, axis=-1)
        a_score, b_score = jnp.split(scores.reshape(4, 4, 2 * head_dim) + bias, 2, axis=-1)
        shifted_kv = jnp.concatenate([jnp.zeros_like(a_kv[:1]), a_kv[:-1]], axis=0)
        shifted_score = jnp.concatenate([jnp.full_like(a_score[:1], -jnp.inf), a_score[:-1]], axis=0)
        values = jnp.concatenate([shifted_kv, b_kv], axis=1)
        logits = jnp.concatenate([shifted_score, b_score], axis=1)
        return jnp.sum(values * jax.nn.softmax(logits.astype(jnp.float32), axis=1).astype(values.dtype), axis=1)

    _check_against_reference(
        reference,
        _make_inputs(head_dim, ratio=4, blocks=4, width=2 * head_dim),
        ratio=4,
        coff=2,
        out_tol=(8e-3, 8e-3),
        # BF16 relative epsilon plus a small absolute floor: XLA's autodiff of the bf16
        # reference may round these gradients differently from one JAX version to the next.
        grad_tol=(1e-7, 2**-7),
        ape_tol=(1e-6, 1e-6),
    )


@pytest.mark.parametrize("coff", [1, 2])
@pytest.mark.parametrize("head_dim", [128, 512])
def test_hca_compressor_jax_matches_reference(head_dim, coff):
    ratio, blocks, width = 128, 4, coff * head_dim

    def reference(x, scores, bias):
        values = x.astype(jnp.float32).reshape(blocks, ratio, width)
        logits = scores.astype(jnp.float32).reshape(blocks, ratio, width) + bias
        if coff == 2:
            a_kv, values = jnp.split(values, 2, axis=-1)
            a_score, logits = jnp.split(logits, 2, axis=-1)
            shifted_kv = jnp.concatenate([jnp.zeros_like(a_kv[:1]), a_kv[:-1]], axis=0)
            shifted_score = jnp.concatenate([jnp.full_like(a_score[:1], -jnp.inf), a_score[:-1]], axis=0)
            values = jnp.concatenate([shifted_kv, values], axis=1)
            logits = jnp.concatenate([shifted_score, logits], axis=1)
        return jnp.sum(values * jax.nn.softmax(logits, axis=1), axis=1).astype(jnp.bfloat16)

    # The ratio-128 kernels reorder reductions and may use a fast exp, so they match the
    # fp32 reference within tolerance rather than bitwise.
    _check_against_reference(
        reference,
        _make_inputs(head_dim + coff, ratio, blocks, width),
        ratio=ratio,
        coff=coff,
        out_tol=(1.6e-2, 0),
        grad_tol=(1.6e-2, 0),
        ape_tol=(1e-3, 0),
    )
