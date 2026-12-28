# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FROST cancellation regressions for BF16/FP16 KDA residuals, forward and backward."""

import pytest
import torch

from cudnn.linear_attention.ops import kimi_delta_attention, kimi_delta_attention_summary

from linear_attention.test_la import frost_la_unavailable

requirement_error = frost_la_unavailable()
if requirement_error:
    pytest.skip(requirement_error, allow_module_level=True)

pytestmark = [pytest.mark.gpu_exclusive(own_device=True), pytest.mark.xdist_group(name="gpu_exclusive")]


def cancellation_inputs(dim_k, dim_v, active, lead_seqs=0, dtype=torch.bfloat16):
    """Exactly representable inputs whose FP32 projection is an io-dtype midpoint.

    P = 1 + half_ulp rounds to 1 in ``dtype`` (1/256 for BF16, 1/2048 for FP16),
    so the old packed subtraction incorrectly produced zero.
    beta * (V - P) = -half_ulp / 2 is exactly representable in ``dtype``.
    Only one token has a nonzero key, isolating initial/steady-state Y staging
    from inverse approximation and preceding state-rounding errors.  ``lead_seqs``
    zero-key sequences of 128 tokens precede the 129-token active sequence: two of
    them make a three-sequence, 385-token batch of one head.
    """
    half_ulp = 1 / 256 if dtype == torch.bfloat16 else 1 / 2048
    lead = 128 * lead_seqs
    tokens = lead + (129 if lead_seqs else 33)
    q = torch.zeros(tokens, 1, dim_k, dtype=dtype, device="cuda")
    q[..., 0] = 1
    k = torch.zeros_like(q)
    # The midpoint depends on the last column of the separately published right key half.
    k[lead + active, :, 0], k[lead + active, :, -1] = 1, half_ulp
    v = torch.zeros(tokens, 1, dim_v, dtype=dtype, device="cuda")
    v[lead + active] = 1
    gate = torch.zeros(tokens, 1, dim_k, dtype=torch.float32, device="cuda")
    beta = torch.full((tokens, 1), 0.5, dtype=dtype, device="cuda")
    cu = torch.tensor([*range(0, lead + 1, 128), tokens], dtype=torch.int32, device="cuda")
    seed = torch.zeros(lead_seqs + 1, 1, dim_v, dim_k, device="cuda")
    seed[..., 0], seed[..., -1] = 1, 1
    expected = seed.double().clone()
    delta = 0.5 * half_ulp
    expected[-1, ..., 0] -= delta
    expected[-1, ..., -1] -= delta * half_ulp
    return (q, k, v, gate, beta, cu), seed, expected


def assert_projection_residual(dims, active, path, beta_dtype, dtype=torch.bfloat16):
    """Check the small analytic correction without dilution by unchanged state."""
    args, seed, expected = cancellation_inputs(*dims, active, dtype=dtype)
    args = (*args[:4], args[4].to(beta_dtype), args[5])
    if path == "forward":
        _, actual = kimi_delta_attention(*args, initial_state=seed, output_final_state=True, batch_invariant=True, plan_name="kda_frost")
    else:
        # The short direct summary seeds H before the projection. A piece chain applies its seed after the local H/M pass.
        actual, transition = kimi_delta_attention_summary(*args[1:], initial_state=seed, plan_name="kda_summary_frost")
        # Only the active token changes M, by -beta * k k^T from the identity.
        key = args[1][active, 0].double()
        expected_transition = torch.eye(dims[0], dtype=torch.float64, device=key.device) - 0.5 * torch.outer(key, key)
        torch.testing.assert_close(transition[0, 0].double(), expected_transition, rtol=0, atol=0)
    # Assert the correction itself, not a global relative error diluted by the
    # unchanged state rows. This must fail on the old early-cast implementation.
    torch.testing.assert_close(actual.double(), expected, rtol=0, atol=0)


@pytest.mark.L0
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
@pytest.mark.parametrize("path", ["forward", "summary"])
def test_projection_residual_cancellation_smoke(dtype, path):
    """Keep one small cancellation regression per dtype and public forward/summary path."""
    assert_projection_residual((64, 64), 0, path, dtype, dtype=dtype)


@pytest.mark.L0
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
@pytest.mark.parametrize("path", ["forward", "summary"])
def test_fp32_beta_precision_zero_projection(dtype, path):
    """FP32 beta is not rounded early to ``dtype`` before scaling V with zero projection.

    With V = 1.5 and FP32 beta = 0.5 + half_ulp(0.5) (2^-9 for BF16, 2^-12 for FP16),
    early rounding produces 0.5 * 1.5 = 0.75 while the single-cast FP32 product rounds to
    0.75 + ulp(0.5) (0.75390625 for BF16, 0.75048828125 for FP16).
    """
    ulp_half = 2**-8 if dtype == torch.bfloat16 else 2**-11
    tokens, dim_k, dim_v = 33, 64, 64
    q = torch.zeros(tokens, 1, dim_k, dtype=dtype, device="cuda")
    q[..., 0] = 1
    k = torch.zeros_like(q)
    k[0, :, 0] = 1
    v = torch.zeros(tokens, 1, dim_v, dtype=dtype, device="cuda")
    v[0] = 1.5
    gate = torch.zeros(tokens, 1, dim_k, dtype=torch.float32, device="cuda")
    beta = torch.full((tokens, 1), 0.5 + 0.5 * ulp_half, dtype=torch.float32, device="cuda")
    cu = torch.tensor([0, tokens], dtype=torch.int32, device="cuda")
    expected = torch.zeros(1, 1, dim_v, dim_k, dtype=torch.float64, device="cuda")
    expected[..., 0] = 0.75 + ulp_half
    if path == "forward":
        _, actual = kimi_delta_attention(q, k, v, gate, beta, cu, output_final_state=True, batch_invariant=True, plan_name="kda_frost")
    else:
        actual, _ = kimi_delta_attention_summary(k, v, gate, beta, cu, plan_name="kda_summary_frost")
    torch.testing.assert_close(actual.double(), expected, rtol=0, atol=0)


@pytest.mark.L0
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
def test_backward_dbeta_residual_cancellation(dtype):
    """Backward dBeta preserves the FP32 residual V - projection without early 16-bit rounding."""
    half_ulp = 1 / 256 if dtype == torch.bfloat16 else 1 / 2048
    dim_k, dim_v = 64, 64
    (q, k, v, gate, beta, cu), seed, _ = cancellation_inputs(dim_k, dim_v, 0, dtype=dtype)
    beta = beta.detach().clone().requires_grad_()
    out, _ = kimi_delta_attention(q, k, v, gate, beta, cu, scale=1.0, initial_state=seed, batch_invariant=True, plan_name="kda_frost")
    do = torch.zeros_like(out)
    # Token 16 reads the updated state from chunk 0 (q[16, :, 0] = 1, k[16] = 0).
    do[16] = 1
    (dbeta,) = torch.autograd.grad(out, (beta,), do)
    expected = torch.tensor(-dim_v * half_ulp, dtype=torch.float64, device="cuda")
    torch.testing.assert_close(dbeta[0, 0].double(), expected, rtol=0, atol=0)


@pytest.mark.L1
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
@pytest.mark.parametrize("dims", [(64, 64), (64, 128), (128, 64), (128, 128)])
@pytest.mark.parametrize("active", [0, 16], ids=["initial", "steady"])
@pytest.mark.parametrize("path", ["forward", "summary"])
@pytest.mark.parametrize("beta_same", [True, False], ids=["beta_io", "beta_fp32"])
def test_projection_residual_retains_cancellation(dtype, dims, active, path, beta_same):
    """Cover dtype, dimension and initial/steady-state intersections at L1."""
    beta_dtype = dtype if beta_same else torch.float32
    assert_projection_residual(dims, active, path, beta_dtype, dtype=dtype)


@pytest.mark.L1
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
@pytest.mark.parametrize("dim_k", [64, 128])
@pytest.mark.parametrize("active", [0, 16], ids=["initial", "steady"])
def test_three_sequence_projection_residual_retains_cancellation(dtype, dim_k, active):
    """Three one-head sequences of 385 tokens at V = 128."""
    args, seed, expected = cancellation_inputs(dim_k, 128, active, lead_seqs=2, dtype=dtype)
    _, actual = kimi_delta_attention(*args, initial_state=seed, output_final_state=True, plan_name="kda_frost")
    torch.testing.assert_close(actual.double(), expected, rtol=0, atol=0)


@pytest.mark.L1
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("safe_gate", [False, True])
def test_backward_saved_checkpoints_and_recompute_agree(dtype, safe_gate):
    """Both backward entry paths rebuild Y with the forward's precision rule."""
    generator = torch.Generator(device="cpu").manual_seed(1731)
    tokens, heads, dim = 65, 2, 64
    q = torch.randn(tokens, heads, dim, generator=generator)
    k = torch.randn(tokens, heads, dim, generator=generator)
    k = k / k.square().sum(-1, keepdim=True).sqrt()
    v = torch.randn(tokens, heads, dim, generator=generator)
    g = torch.full_like(q, -6.0 if safe_gate else -0.001)
    beta = torch.rand(tokens, heads, generator=generator) * 0.5 + 0.1
    values = [x.to(device="cuda", dtype=torch.float32 if i == 3 else dtype) for i, x in enumerate((q, k, v, g, beta))]
    cu = torch.tensor([0, tokens], dtype=torch.int32, device="cuda")
    do = torch.randn(tokens, heads, dim, generator=generator).to(device="cuda", dtype=dtype)
    results = []
    for checkpoint in (0, 16):
        leaves = [x.detach().clone().requires_grad_() for x in values]
        outputs = kimi_delta_attention(
            *leaves,
            cu,
            batch_invariant=True,
            checkpoint_every_n_tokens=checkpoint,
            safe_gate=safe_gate,
            gate_lower_bound=-5.0 if safe_gate else None,
            plan_name="kda_frost",
        )
        grads = torch.autograd.grad(outputs[0], leaves, do)
        results.append((outputs[0], grads))
    torch.testing.assert_close(results[0][0], results[1][0], rtol=0, atol=0)
    for name, got, expected in zip(("q", "k", "v", "gate", "beta"), results[0][1], results[1][1]):
        relative_l2 = (got.double() - expected.double()).norm() / expected.double().norm().clamp_min(1e-20)
        assert relative_l2 < 0.003, f"{name}: checkpoint / no-checkpoint relative L2 {relative_l2}"
