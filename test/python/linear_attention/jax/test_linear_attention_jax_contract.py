# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest

pytest.importorskip("jax", minversion="0.9.1")
pytest.importorskip("cudnn._jax", exc_type=ImportError)
import jax.numpy as jnp

from cudnn import ops
from cudnn.frost import buffers
from cudnn.linear_attention import jax_api

pytestmark = [pytest.mark.L0, pytest.mark.cpu_only_test]


def test_old_cutedsl_rejected_before_build(monkeypatch):
    q = jnp.zeros((1, 1, 64), jnp.bfloat16)
    g = jnp.zeros((1, 1), jnp.float32)
    cu = jnp.arange(2, dtype=jnp.int32)
    monkeypatch.setattr(buffers, "cutedsl_state", lambda: (True, ("nvidia-cutlass-dsl", "4.8.0")))
    monkeypatch.setattr(jax_api, "target_device", lambda *_: (0, "sm_100a"))
    with pytest.raises(ImportError, match=r"requires nvidia-cutlass-dsl >= 4\.8\.1; found 4\.8\.0"):
        ops.gated_delta_net_forward_jax(q, q, q, g, g, cu)


@pytest.mark.parametrize("dtype", [jnp.bfloat16, jnp.float16], ids=["bf16", "fp16"])
def test_summaries_require_float32_boundary_states(dtype):
    q = jnp.zeros((1, 1, 64), jnp.bfloat16)
    g = jnp.zeros((1, 1), jnp.float32)
    cu = jnp.arange(2, dtype=jnp.int32)
    state = jnp.zeros((1, 1, 64, 64), dtype)
    with pytest.raises(ValueError, match="initial_state must have dtype float32"):
        ops.gated_delta_net_summary_forward_jax(q, q, g, g, cu, initial_state=state)
    with pytest.raises(ValueError, match="d_final_state must have dtype float32"):
        ops.gated_delta_net_summary_backward_jax(q, q, g, g, q, cu, d_final_state=state)


@pytest.fixture
def forward_residual(monkeypatch):
    q = jnp.zeros((1, 1, 64), jnp.bfloat16)
    g = jnp.zeros((1, 1), jnp.float32)
    cu = jnp.arange(2, dtype=jnp.int32)
    state = jnp.zeros((1, 1, 64, 64), jnp.float32)

    def execute(family, values, attributes, summary=False):
        assert "dO" not in values, "invalid inputs reached backward execution"
        return {"O": q, "final_state": state}

    monkeypatch.setattr(jax_api, "execute", execute)

    def prepare(name):
        if name == "gated_delta_net_v2":
            args = (q, q, q, jnp.broadcast_to(g[..., None], q.shape), q, q, cu)
        else:
            args = (q, q, q, g, g, cu)
        forward = getattr(ops, name + "_forward_jax")
        return forward(*args, output_final_state=True)

    return prepare


@pytest.mark.parametrize(
    "backward_name,forward_name",
    [
        ("gated_delta_net", "gated_delta_net_v2"),
        ("gated_delta_net_v2", "gated_delta_net"),
        ("gated_delta_product", "gated_delta_net"),
        ("mamba2", "gated_delta_net"),
    ],
)
def test_backward_rejects_another_operations_residual(forward_residual, backward_name, forward_name):
    output, _, residual = forward_residual(forward_name)
    backward = getattr(ops, backward_name + "_backward_jax")
    with pytest.raises(ValueError, match="requires a matching forward residual"):
        backward(residual, output)
