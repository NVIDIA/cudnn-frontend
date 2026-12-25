# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FROST cancellation regressions for BF16 GDN and GDP residuals, forward and backward."""

import pytest
import torch

from cudnn.linear_attention.ops import gated_delta_net, gated_delta_net_summary, gated_delta_product, gated_delta_product_summary

from linear_attention.test_la import frost_la_unavailable

requirement_error = frost_la_unavailable()
if requirement_error:
    pytest.skip(requirement_error, allow_module_level=True)

pytestmark = [pytest.mark.gpu_exclusive, pytest.mark.xdist_group(name="gpu_exclusive")]


def cancellation_inputs(dim_k, dim_v, active, *, tokens=33, num_householder=1, dtype=torch.bfloat16):
    """Exactly representable inputs whose FP32 state projection is a 16-bit midpoint.

    With unit decay, ``P = k @ state = 1 + half_ulp`` (``1/256`` for BF16,
    ``1/2048`` for FP16) rounds to 1 in ``dtype``.  Subtracting that rounded
    projection from ``V = 1`` gives 0; subtracting in FP32 retains
    ``V - P = -half_ulp``.  At ``beta = 1/2`` the FP32-residual state correction
    is ``-half_ulp / 2`` in the first key row and ``-half_ulp**2 / 2`` in the
    second.
    """
    half_ulp = 1 / 256 if dtype == torch.bfloat16 else 1 / 2048
    q = torch.zeros(tokens, 1, dim_k, dtype=dtype, device="cuda")
    q[..., 0] = 1
    updates = tokens * num_householder
    k = torch.zeros(updates, 1, dim_k, dtype=dtype, device="cuda")
    k[active, :, 0], k[active, :, 1] = 1, half_ulp
    v = torch.zeros(updates, 1, dim_v, dtype=dtype, device="cuda")
    v[active] = 1
    gate = torch.zeros(tokens, 1, dtype=torch.float32, device="cuda")
    beta = torch.full((updates, 1), 0.5, dtype=dtype, device="cuda")
    cu = torch.tensor([0, tokens], dtype=torch.int32, device="cuda")
    seed = torch.zeros(1, 1, dim_v, dim_k, device="cuda")
    seed[..., :2] = 1
    expected = seed.double().clone()
    if dtype == torch.bfloat16:
        expected[..., 0] -= half_ulp / 2
        expected[..., 1] -= (half_ulp * half_ulp) / 2
    return (q, k, v, gate, beta, cu), seed, expected


def summary_cancellation_inputs(dim_k, dim_v, active, *, tokens=97, num_householder=1, dtype=torch.bfloat16):
    """Build the midpoint projection in one chunk and consume it in the next."""
    half_ulp = 1 / 256 if dtype == torch.bfloat16 else 1 / 2048
    projected = active + 64
    q = torch.zeros(tokens, 1, dim_k, dtype=dtype, device="cuda")
    updates = tokens * num_householder
    k = torch.zeros(updates, 1, dim_k, dtype=dtype, device="cuda")
    k[active, :, :2] = 1
    k[projected, :, 0], k[projected, :, 1] = 1, half_ulp
    v = torch.zeros(updates, 1, dim_v, dtype=dtype, device="cuda")
    v[active], v[projected] = 1, 1
    gate = torch.zeros(tokens, 1, dtype=torch.float32, device="cuda")
    beta = torch.zeros(updates, 1, dtype=dtype, device="cuda")
    beta[active], beta[projected] = 1, 0.5
    cu = torch.tensor([0, tokens], dtype=torch.int32, device="cuda")
    seed = torch.zeros(1, 1, dim_v, dim_k, device="cuda")
    expected = seed.double().clone()
    expected[..., :2] = 1
    if dtype == torch.bfloat16:
        expected[..., 0] -= half_ulp / 2
        expected[..., 1] -= (half_ulp * half_ulp) / 2
    return (q, k, v, gate, beta, cu), seed, expected


def assert_projection_residual(dims, active, path, beta_dtype):
    """Check the small analytic correction without dilution by unchanged state."""
    inputs = summary_cancellation_inputs if path == "summary" else cancellation_inputs
    args, seed, expected = inputs(*dims, active)
    args = (*args[:4], args[4].to(beta_dtype), args[5])
    if path == "forward":
        _, actual = gated_delta_net(*args, initial_state=seed, output_final_state=True, batch_invariant=True, plan_name="gdn_frost")
    else:
        actual, _ = gated_delta_net_summary(*args[1:], initial_state=seed, batch_invariant=True, plan_name="gdn_summary_frost")
    torch.testing.assert_close(actual.double()[..., :2], expected[..., :2], rtol=0, atol=1e-7)
    assert torch.count_nonzero(actual[..., 2:]) == 0


@pytest.mark.L0
@pytest.mark.parametrize("path", ["forward", "summary"])
def test_projection_residual_cancellation_smoke(path):
    """Keep one small cancellation regression per public forward/summary path."""
    assert_projection_residual((64, 64), 0, path, torch.bfloat16)


@pytest.mark.L1
@pytest.mark.parametrize("dims", [(64, 64), (64, 128), (128, 64), (128, 128)])
@pytest.mark.parametrize("active", [0, 16], ids=["initial", "steady"])
@pytest.mark.parametrize("path", ["forward", "summary"])
@pytest.mark.parametrize("beta_dtype", [torch.bfloat16, torch.float32])
def test_projection_residual_retains_cancellation(dims, active, path, beta_dtype):
    """Cover dimension, initial/steady-state and beta-dtype intersections."""
    assert_projection_residual(dims, active, path, beta_dtype)


@pytest.mark.L0
@pytest.mark.parametrize("checkpoint", [0, 64], ids=["recompute", "saved"])
def test_backward_retains_projection_residual(checkpoint):
    """Both regenerated and saved-checkpoint backward paths use the FP32 residual."""
    active = 16
    args, seed, _ = cancellation_inputs(64, 64, active, tokens=65)
    leaves = [value.detach().clone().requires_grad_() for value in args[:-1]]
    result = gated_delta_net(
        *leaves,
        args[-1],
        initial_state=seed,
        output_final_state=True,
        batch_invariant=True,
        checkpoint_every_n_tokens=checkpoint,
        plan_name="gdn_frost",
    )
    final_state = result[1]
    (d_beta,) = torch.autograd.grad(final_state[0, 0, 0, 0], (leaves[4],))
    torch.testing.assert_close(d_beta[active, 0].float(), torch.tensor(-1 / 256, device="cuda"), rtol=0, atol=0)
    assert torch.count_nonzero(torch.cat((d_beta[:active], d_beta[active + 1 :]))) == 0


@pytest.mark.L0
@pytest.mark.parametrize("transition", [False, True], ids=["state-only", "transition"])
def test_gdp_summary_retains_projection_residual(transition):
    """Check the shared recompute kernel directly as well as the H chain that also produces the transition."""
    args, seed, expected = summary_cancellation_inputs(64, 64, 17, tokens=64, num_householder=2)
    options = dict(num_householder=2, initial_state=seed, batch_invariant=True, plan_name="gdp_summary_frost")
    if transition:
        state, _ = gated_delta_product_summary(*args[1:], **options)
    else:
        state, _, _ = torch.ops.cudnn.gated_delta_product_summary(*args[1:], output_transition=False, **options)
    torch.testing.assert_close(state, expected.float(), rtol=0, atol=0)


@pytest.mark.L0
@pytest.mark.parametrize("checkpoint", [0, 64], ids=["recompute", "saved"])
def test_gdp_v64_backward_retains_projection_residual(checkpoint):
    """The GDP V64 backward must recover the same residual as the shared forward."""
    active = 17
    args, seed, expected = cancellation_inputs(64, 64, active, tokens=32, num_householder=2)
    beta = args[4].requires_grad_()
    result = gated_delta_product(
        *args,
        num_householder=2,
        initial_state=seed,
        output_final_state=True,
        batch_invariant=True,
        checkpoint_every_n_tokens=checkpoint,
        plan_name="gdp_frost",
    )
    final_state = result[1]
    torch.testing.assert_close(final_state, expected.float(), rtol=0, atol=0)
    (d_beta,) = torch.autograd.grad(final_state[0, 0, 0, 0], beta)
    expected_grad = torch.zeros_like(beta)
    expected_grad[active] = -1 / 256
    torch.testing.assert_close(d_beta, expected_grad, rtol=0, atol=0)


@pytest.mark.L0
def test_gdp_call_invariant_seeded_summary_matches_prefix():
    """Call-invariant H summaries must use the same packed BF16 subtraction as prefill across anchored plan forms."""
    short_tokens, long_tokens = 8193, 33000
    heads, updates = 2, 3
    (q, k, v, gate, _, _), seed, _ = cancellation_inputs(128, 64, 17, tokens=long_tokens, num_householder=updates)
    q = q.expand(-1, heads, -1).contiguous()
    k = k.expand(-1, heads, -1).contiguous()
    v = v.expand(-1, heads, -1).contiguous()
    gate = gate.expand(-1, heads).contiguous()
    beta = torch.ones(long_tokens * updates, heads, dtype=torch.bfloat16, device="cuda")
    seed = seed.expand(-1, heads, -1, -1).contiguous()
    opts = dict(
        num_householder=updates,
        scale=1.0,
        initial_state=seed,
        output_final_state=True,
        use_qk_l2norm_in_kernel=False,
        batch_invariant=True,
        use_beta_sigmoid_in_kernel=False,
        call_invariant=True,
        plan_name="gdp_step_frost",
    )
    o_short, _ = gated_delta_product(
        q[:short_tokens],
        k[: short_tokens * updates],
        v[: short_tokens * updates],
        gate[:short_tokens],
        beta[: short_tokens * updates],
        torch.tensor([0, short_tokens], dtype=torch.int32, device="cuda"),
        **opts,
    )
    o_long, _ = gated_delta_product(
        q,
        k,
        v,
        gate,
        beta,
        torch.tensor([0, long_tokens], dtype=torch.int32, device="cuda"),
        **opts,
    )
    assert torch.equal(o_long[:short_tokens].view(torch.uint16), o_short.view(torch.uint16))
    assert torch.all(o_long[8192] == 1.0)


@pytest.mark.L0
@pytest.mark.parametrize("path", ["forward", "summary"])
def test_fp16_midpoint_retains_packed_residual_gdn(path):
    """GDN FP16 forward and summary retain packed subtraction at the 1 + 1/2048 midpoint."""
    inputs = summary_cancellation_inputs if path == "summary" else cancellation_inputs
    args, seed, expected = inputs(64, 64, 0, dtype=torch.float16)
    if path == "forward":
        _, actual = gated_delta_net(*args, initial_state=seed, output_final_state=True, batch_invariant=True, plan_name="gdn_frost")
    else:
        actual, _ = gated_delta_net_summary(*args[1:], initial_state=seed, batch_invariant=True, plan_name="gdn_summary_frost")
    torch.testing.assert_close(actual, expected.float(), rtol=0, atol=0)


@pytest.mark.L0
@pytest.mark.parametrize("checkpoint", [0, 64], ids=["recompute", "saved"])
def test_fp16_midpoint_retains_packed_residual_gdn_backward(checkpoint):
    """GDN FP16 backward retains packed residual regeneration at the 1 + 1/2048 midpoint."""
    args, seed, expected = cancellation_inputs(64, 64, 16, tokens=65, dtype=torch.float16)
    leaves = [value.detach().clone().requires_grad_() for value in args[:-1]]
    result = gated_delta_net(
        *leaves,
        args[-1],
        initial_state=seed,
        output_final_state=True,
        batch_invariant=True,
        checkpoint_every_n_tokens=checkpoint,
        plan_name="gdn_frost",
    )
    final_state = result[1]
    torch.testing.assert_close(final_state, expected.float(), rtol=0, atol=0)
    (d_beta,) = torch.autograd.grad(final_state[0, 0, 0, 0], (leaves[4],))
    assert torch.count_nonzero(d_beta) == 0


@pytest.mark.L0
@pytest.mark.parametrize("transition", [False, True], ids=["state-only", "transition"])
def test_fp16_midpoint_retains_packed_residual_gdp_summary(transition):
    """GDP FP16 summary retains packed subtraction on both state-only and transition paths."""
    args, seed, expected = summary_cancellation_inputs(64, 64, 17, tokens=64, num_householder=2, dtype=torch.float16)
    options = dict(num_householder=2, initial_state=seed, batch_invariant=True, plan_name="gdp_summary_frost")
    if transition:
        state, _ = gated_delta_product_summary(*args[1:], **options)
    else:
        state, _, _ = torch.ops.cudnn.gated_delta_product_summary(*args[1:], output_transition=False, **options)
    torch.testing.assert_close(state, expected.float(), rtol=0, atol=0)


@pytest.mark.L0
@pytest.mark.parametrize("checkpoint", [0, 64], ids=["recompute", "saved"])
def test_fp16_midpoint_retains_packed_residual_gdp_v64_backward(checkpoint):
    """GDP FP16 V64 backward retains packed residual regeneration at the 1 + 1/2048 midpoint."""
    args, seed, expected = cancellation_inputs(64, 64, 17, tokens=32, num_householder=2, dtype=torch.float16)
    beta = args[4].requires_grad_()
    result = gated_delta_product(
        *args[:4],
        beta,
        args[5],
        num_householder=2,
        initial_state=seed,
        output_final_state=True,
        batch_invariant=True,
        checkpoint_every_n_tokens=checkpoint,
        plan_name="gdp_frost",
    )
    final_state = result[1]
    torch.testing.assert_close(final_state, expected.float(), rtol=0, atol=0)
    (d_beta,) = torch.autograd.grad(final_state[0, 0, 0, 0], beta)
    assert torch.count_nonzero(d_beta) == 0
