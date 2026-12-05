# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Linear-attention ops: the summaries for context parallelism (H, M, G), the graph API state nodes and the Mamba-2 summaries."""

from __future__ import annotations

import math

import pytest

torch = pytest.importorskip("torch")
cudnn = pytest.importorskip("cudnn")
la_ops = pytest.importorskip("cudnn.linear_attention.ops")

import torch.nn.functional as F  # noqa: E402
from .la_common import (  # noqa: E402
    ABSENT_ARMS,
    ABSENT_PARAMS,
    CHANNEL_VARIANTS,
    CHUNK,
    CUDNN_DTYPE,
    DTYPE_IDS,
    G_TOL,
    HOUSEHOLDER_VARIANTS,
    H_TOL,
    LEAF_NAMES,
    LONG_FWD_TOL,
    LONG_RAGGED,
    M_TOL,
    NO_BETA_VARIANTS,
    SEED,
    SUMMARY_BWD_OPS,
    SUMMARY_TOL,
    SUMMARY_VARIANTS,
    TWO_TIER_STATE_TOL,
    TWO_TIER_TOL,
    VARIANTS,
    assert_bitwise,
    assert_rms_close,
    assert_state_close,
    build_and_pin,
    clear_caches,
    family_forward_backward,
    gate_mode_case,
    grads_via_port,
    long_case,
    long_grads,
    make_case,
    mamba2_summary,
    mamba2_summary_bwd,
    op_args,
    oracle_m,
    random_state,
    reference,
    run_frost,
    run_fwd,
    run_summary,
    run_summary_bwd,
    set_seed,
    sm_count,
    soften,
    state_pool,
    summary_bwd_inputs,
    to_thd,
    waive_engine_less,
    window,
)
from .reference_gdn import rms_ratio  # noqa: E402

pytestmark = [
    pytest.mark.L0,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA"),
]


# ---------------------------------------------------------------------------
# Summaries for context parallelism (H, M, G)
# ---------------------------------------------------------------------------
# V-major state buffers hold S^T, so X_final = X_init @ M_buf + X_H and X_dh0 = X_dht @ M_buf^T + X_G

GATE_MODES = ("log", "safe", "sigmoid_beta", "sigmoid_beta_fp32", "fp16")
PRODUCERS = ("prefill", "summary")


AFFINE_KAPPA = 3.0
SUPERPOSE_TOL = 4e-2


def m_twin(case):
    """The M producer twin of a case: v = 0 with V == K (square state) and, for gdn2, a unit write gate."""
    v_zero = torch.zeros(case.B, case.T * case.n, case.HV, case.K, device="cuda", dtype=case.v.dtype)
    gates = dict(case.gates)
    if "w" in gates:
        gates["w"] = torch.ones(case.B, case.T, case.HO, case.K, device="cuda", dtype=gates["w"].dtype)
    return case.clone(v=v_zero, V=case.K, gates=gates)


def kernel_m(case, producer="prefill", **kw):
    """M_buf through a producer, either the prefill identity trick or the summary op."""
    if producer == "summary":
        return run_summary(case, **kw)[1]
    return run_frost(
        m_twin(case),
        initial_state=torch.eye(case.K, device="cuda", dtype=torch.float32).expand(case.N, case.HO, case.K, case.K).contiguous(),
        output_final_state=True,
        **kw,
    )[1]


# ---------------------------------------------------------------------------
# Oracle self-check
# ---------------------------------------------------------------------------


@pytest.mark.L0
@pytest.mark.parametrize("variant", SUMMARY_VARIANTS)
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_product_oracle_matches_reference(backend, variant):
    """The chunked product oracle and the sequential fp64 reference agree to
    fp64 precision (two independent constructions of M)."""
    case = make_case(variant, torch.bfloat16, T=257)
    m_prod = oracle_m(case, chunk=64)
    m_ref = reference(m_twin(case), initial_state=torch.eye(case.K, device="cuda", dtype=torch.float32).expand(case.N, case.HO, case.K, case.K).contiguous())[1]
    err = rms_ratio(m_prod, m_ref)
    assert err < 1e-9, f"fp64 oracles disagree: {err:.4g}"


# ---------------------------------------------------------------------------
# Layout pin
# ---------------------------------------------------------------------------


@pytest.mark.L0
@pytest.mark.parametrize("variant", SUMMARY_VARIANTS)
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_layout_pin_one_token(backend, variant):
    """One token, where the buffer holds A^T: it matches the transposed oracle elementwise, and where A is
    asymmetric (a per-channel gate) it does not match A."""
    case = make_case(variant, torch.bfloat16, T=1, H=1, K=64, V=64, seed=SEED + 3)
    m_buf = kernel_m(case)
    m_ref = oracle_m(case)
    err_t = rms_ratio(m_buf[0, 0], m_ref[0, 0])
    assert err_t < 2e-2, f"M buffer does not hold A^T (rel err {err_t:.4g})"
    if variant in CHANNEL_VARIANTS:
        err_plain = rms_ratio(m_buf[0, 0], m_ref[0, 0].t())
        assert err_plain > 5 * err_t, f"layout pin is not discriminating (A err {err_plain:.4g} vs A^T err {err_t:.4g})"


# ---------------------------------------------------------------------------
# M vs the fp64 oracle
# ---------------------------------------------------------------------------


@pytest.mark.L0
@pytest.mark.parametrize("producer", PRODUCERS)
@pytest.mark.parametrize("variant", SUMMARY_VARIANTS)
@pytest.mark.parametrize("length", [1, 63, 64, 65, 257, 2048])
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_m_matches_oracle_lengths(backend, variant, length, producer):
    case = make_case(variant, torch.bfloat16, T=length)
    m_buf = kernel_m(case, producer)
    m_ref = oracle_m(case)
    assert_state_close(f"M[{variant}, T={length}, {producer}]", m_buf, m_ref, M_TOL[torch.bfloat16])


@pytest.mark.L0
@pytest.mark.parametrize("producer", PRODUCERS)
@pytest.mark.parametrize("variant", SUMMARY_VARIANTS)
@pytest.mark.parametrize("gate_mode", GATE_MODES)
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_m_matches_oracle_gate_modes(backend, variant, gate_mode, producer):
    dtype = torch.float16 if gate_mode == "fp16" else torch.bfloat16
    case, op_kw, oracle_kw = gate_mode_case(make_case(variant, dtype, T=256), gate_mode)
    m_buf = kernel_m(case, producer, **op_kw)
    m_ref = oracle_m(case, **oracle_kw)
    assert_state_close(f"M[{variant}, {gate_mode}, {producer}]", m_buf, m_ref, M_TOL[dtype])


@pytest.mark.L0
@pytest.mark.parametrize("producer", PRODUCERS)
@pytest.mark.parametrize("variant", SUMMARY_VARIANTS)
@pytest.mark.parametrize("dim_k", [64, 128])
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_m_matches_oracle_dims(backend, variant, dim_k, producer):
    case = make_case(variant, torch.bfloat16, T=256, K=dim_k, V=dim_k)
    m_buf = kernel_m(case, producer)
    m_ref = oracle_m(case)
    assert_state_close(f"M[{variant}, K={dim_k}, {producer}]", m_buf, m_ref, M_TOL[torch.bfloat16])


@pytest.mark.L0
@pytest.mark.parametrize("variant", SUMMARY_VARIANTS)
@pytest.mark.parametrize("dims", [(64, 128), (128, 64)])
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_m_summary_rectangular_case(backend, variant, dims):
    """The summary op on rectangular (K, V) cases; M is (K, K) while H is (V, K)."""
    dim_k, dim_v = dims
    case = make_case(variant, torch.bfloat16, T=256, K=dim_k, V=dim_v)
    m_buf = kernel_m(case, "summary")
    m_ref = oracle_m(case)
    assert_state_close(f"M[{variant}, {dims}, summary]", m_buf, m_ref, M_TOL[torch.bfloat16])


@pytest.mark.L0
@pytest.mark.parametrize("producer", PRODUCERS)
@pytest.mark.parametrize("variant", SUMMARY_VARIANTS)
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_m_multi_sequence_independent(backend, variant, producer):
    """Each sequence's M is independent; a zero-length sequence yields M = I exactly."""
    seq_lens = [31, 0, 93, 150]
    case = make_case(variant, torch.bfloat16, seq_lens=seq_lens)
    m_buf = kernel_m(case, producer)
    m_ref = oracle_m(case)

    N, HO, K = case.N, case.HO, case.K
    eye = torch.eye(K, device="cuda", dtype=torch.float32)
    for n, s_len in enumerate(seq_lens):
        if s_len == 0:
            torch.testing.assert_close(m_buf[n], eye.expand(HO, K, K), atol=0.0, rtol=0.0)
        else:
            assert_state_close(f"M[{variant}, seq {n}]", m_buf[n : n + 1], m_ref[n : n + 1], M_TOL[torch.bfloat16])


@pytest.mark.L1
@pytest.mark.parametrize("producer", PRODUCERS)
@pytest.mark.parametrize("variant", SUMMARY_VARIANTS)
@pytest.mark.parametrize("length", [8192, 32768])
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_m_matches_oracle_long(backend, variant, length, producer):
    """Long-span M accuracy (fp32 state carry in every producer path)."""
    case = soften(make_case(variant, torch.bfloat16, T=length, H=1, lo=0.9995))
    m_buf = kernel_m(case, producer)
    m_ref = oracle_m(case)
    assert_state_close(f"M[{variant}, T={length}, {producer}]", m_buf, m_ref, M_TOL[torch.bfloat16])


@pytest.mark.L1
@pytest.mark.parametrize("variant", SUMMARY_VARIANTS)
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_forward_affine_contract_long(backend, variant):
    """At long spans the composed final state stays within kappa of the direct
    run's error against the fp64 oracle."""
    case = soften(make_case(variant, torch.bfloat16, T=8192, H=1, lo=0.9995))
    N, HO, K, V = case.N, case.HO, case.K, case.V
    set_seed(SEED + 5)
    s0 = torch.randn(N, HO, V, K, device="cuda", dtype=torch.float32) * 0.05

    direct = run_frost(case, initial_state=s0, output_final_state=True)[1]
    h_buf, m_buf = run_summary(case)
    composed = s0.double() @ m_buf.double() + h_buf.double()

    oracle = reference(case, initial_state=s0)[1]
    err_direct = max(rms_ratio(direct, oracle), 1e-6)
    err_composed = rms_ratio(composed, oracle)
    assert (
        err_composed <= AFFINE_KAPPA * err_direct
    ), f"composed final state {err_composed:.4g} vs direct {err_direct:.4g} exceeds kappa {AFFINE_KAPPA} at T=8192"


# ---------------------------------------------------------------------------
# Summary producer gates
# ---------------------------------------------------------------------------


@pytest.mark.L0
@pytest.mark.parametrize("variant", SUMMARY_VARIANTS)
@pytest.mark.parametrize("dim_k", [64, 128])
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_summary_flags_bitwise_gate(backend, variant, dim_k):
    """The GMEM-identity arm (initial_state = I, v = 0) and the summary op's
    transition output are bitwise equal."""
    case = make_case(variant, torch.bfloat16, T=257, K=dim_k, V=dim_k)
    twin = m_twin(case)
    N, HO, K = case.N, case.HO, case.K
    h_buf, m_buf = run_summary(twin, initial_state=torch.eye(K, device="cuda", dtype=torch.float32).expand(N, HO, K, K).contiguous())
    assert torch.equal(h_buf, m_buf), f"seed_identity/v_is_zero arm diverges from the GMEM-identity arm (max abs diff {(h_buf - m_buf).abs().max().item():.4g})"


@pytest.mark.L0
@pytest.mark.parametrize("variant", SUMMARY_VARIANTS)
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_summary_flags_bitwise_gate_varlen(backend, variant):
    seq_lens = [31, 0, 93, 150]
    case = make_case(variant, torch.bfloat16, seq_lens=seq_lens, K=128, V=128)
    twin = m_twin(case)
    N, HO, K = case.N, case.HO, case.K
    h_buf, m_buf = run_summary(twin, initial_state=torch.eye(K, device="cuda", dtype=torch.float32).expand(N, HO, K, K).contiguous())
    assert torch.equal(h_buf, m_buf)


@pytest.mark.L0
@pytest.mark.parametrize("variant", SUMMARY_VARIANTS)
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_summary_h_parity_vs_prefill(backend, variant):
    """The summary H is bitwise the prefill final_state; one (sequence, head)
    tile per SM runs every sequence whole on both sides."""
    case = make_case(variant, torch.bfloat16, T=257, H=sm_count())
    h_prefill = run_frost(case, output_final_state=True)[1]
    h_summary = run_summary(case)[0]
    assert torch.equal(
        h_summary, h_prefill.float()
    ), f"summary H diverges from prefill final_state (max abs diff {(h_summary - h_prefill.float()).abs().max().item():.4g})"


@pytest.mark.L0
@pytest.mark.parametrize("variant", SUMMARY_VARIANTS)
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_summary_initial_state_parity_vs_prefill(backend, variant):
    case = make_case(variant, torch.bfloat16, T=256, H=sm_count())
    N, HO, K, V = case.N, case.HO, case.K, case.V
    set_seed(SEED + 4)
    s0 = torch.randn(N, HO, V, K, device="cuda", dtype=torch.float32) * 0.05
    final_prefill = run_frost(case, initial_state=s0, output_final_state=True)[1]
    final_summary = run_summary(case, initial_state=s0)[0]
    assert torch.equal(
        final_summary, final_prefill.float()
    ), f"summary final(S0) diverges from prefill (max abs diff {(final_summary - final_prefill.float()).abs().max().item():.4g})"


@pytest.mark.L0
@pytest.mark.parametrize("variant", ("gdn", "gdn2", "gdp"))
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_gate_domain_summary_linear(backend, variant):
    """The summary under gate_domain="linear" fed alpha matches the log
    path fed ln(alpha) in H and M."""
    case = make_case(variant, torch.bfloat16, T=256)
    alpha = case.gates["g"].exp()

    def arm(g):
        return case.clone(gates=dict(case.gates, g=g))

    N, HO, K, V = case.N, case.HO, case.K, case.V
    set_seed(SEED + 4)
    s0 = torch.randn(N, HO, V, K, device="cuda", dtype=torch.float32) * 0.05
    h_log, m_log = run_summary(arm(alpha.log()), initial_state=s0)
    h_lin, m_lin = run_summary(arm(alpha), initial_state=s0, gate_domain="linear")
    assert rms_ratio(h_lin, h_log) < 2e-2, "H"
    assert rms_ratio(m_lin, m_log) < 2e-2, "M"


# ---------------------------------------------------------------------------
# H vs the fp64 oracle
# ---------------------------------------------------------------------------


@pytest.mark.L0
@pytest.mark.parametrize("producer", PRODUCERS)
@pytest.mark.parametrize("variant", SUMMARY_VARIANTS)
@pytest.mark.parametrize("dims", [(64, 64), (64, 128), (128, 64), (128, 128)])
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_h_matches_oracle(backend, variant, dims, producer):
    dim_k, dim_v = dims
    case = make_case(variant, torch.bfloat16, T=256, K=dim_k, V=dim_v)
    if producer == "summary":
        h_buf = run_summary(case)[0]
    else:
        h_buf = run_frost(case, output_final_state=True)[1]
    h_ref = reference(case)[1]
    assert_state_close(f"H[{variant}, {dims}, {producer}]", h_buf, h_ref, H_TOL[torch.bfloat16])


@pytest.mark.L1
@pytest.mark.parametrize("variant", SUMMARY_VARIANTS)
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_h_matches_oracle_long(backend, variant):
    case = soften(make_case(variant, torch.bfloat16, T=8192, H=1, lo=0.9995))
    out = run_frost(case, output_final_state=True)
    h_ref = reference(case)[1]
    assert_state_close(f"H[{variant}, T=8192]", out[1], h_ref, H_TOL[torch.bfloat16])


# ---------------------------------------------------------------------------
# Forward affine contract
# ---------------------------------------------------------------------------


@pytest.mark.L0
@pytest.mark.parametrize("variant", SUMMARY_VARIANTS)
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_forward_affine_contract(backend, variant):
    """final_state(S0) == X0 @ M_buf + H_buf, two-sided against the fp64 oracle."""
    case = make_case(variant, torch.bfloat16, T=256)
    N, HO, K, V = case.N, case.HO, case.K, case.V
    set_seed(SEED + 5)
    s0 = torch.randn(N, HO, V, K, device="cuda", dtype=torch.float32) * 0.05

    direct = run_frost(case, initial_state=s0, output_final_state=True)[1]
    h_buf = run_frost(case, output_final_state=True)[1]
    m_buf = kernel_m(case)
    composed = s0.double() @ m_buf.double() + h_buf.double()

    oracle = reference(case, initial_state=s0)[1]
    err_direct = max(rms_ratio(direct, oracle), 1e-6)
    err_composed = rms_ratio(composed, oracle)
    assert err_composed <= AFFINE_KAPPA * err_direct, f"composed final state {err_composed:.4g} vs direct {err_direct:.4g} exceeds kappa {AFFINE_KAPPA}"
    assert_state_close(f"affine[{variant}]", composed.float(), direct.double(), 2 * H_TOL[torch.bfloat16])


# ---------------------------------------------------------------------------
# Backward affine contract
# ---------------------------------------------------------------------------


@pytest.mark.L0
@pytest.mark.parametrize("variant", SUMMARY_VARIANTS)
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_backward_affine_contract(backend, variant):
    """d_initial_state(dht = D0) == X_dht @ M_buf^T + X_G (transpose flip vs forward)."""
    case = make_case(variant, torch.bfloat16, T=256)
    N, HO, K, V = case.N, case.HO, case.K, case.V
    set_seed(SEED + 6)
    d_o = to_thd(torch.randn(case.B, case.T, HO, V, device="cuda", dtype=torch.float32) * 0.1).to(case.v.dtype)
    d0 = torch.randn(N, HO, V, K, device="cuda", dtype=torch.float32) * 0.1

    _, dh0_full = grads_via_port(case, d_o, d0)
    _, g_buf = grads_via_port(case, d_o, None)
    m_buf = kernel_m(case)

    composed = d0.double() @ m_buf.double().transpose(-1, -2) + g_buf.double()
    assert_state_close(f"bwd affine[{variant}]", dh0_full.double(), composed, G_TOL)


# ---------------------------------------------------------------------------
# VJP superposition
# ---------------------------------------------------------------------------


@pytest.mark.L0
@pytest.mark.parametrize("variant", SUMMARY_VARIANTS)
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_vjp_superposition(backend, variant):
    """grads(dO, dht) == grads(dO, 0) + grads(0, dht) for every input gradient."""
    case = make_case(variant, torch.bfloat16, T=256)
    N, HO, K, V = case.N, case.HO, case.K, case.V
    set_seed(SEED + 8)
    d_o = to_thd(torch.randn(case.B, case.T, HO, V, device="cuda", dtype=torch.float32) * 0.1).to(case.v.dtype)
    d0 = torch.randn(N, HO, V, K, device="cuda", dtype=torch.float32) * 0.1
    zero_o = torch.zeros_like(d_o)

    joint, ds0_joint = grads_via_port(case, d_o, d0)
    o_only, ds0_o = grads_via_port(case, d_o, None)
    dht_only, ds0_dht = grads_via_port(case, zero_o, d0)

    for name in joint:
        want = joint[name].double()
        got = o_only[name].double() + dht_only[name].double()
        denom = want.pow(2).mean().sqrt().clamp_min(1e-8)
        err = ((got - want).pow(2).mean().sqrt() / denom).item()
        assert err < SUPERPOSE_TOL, f"d{name} superposition rel err {err:.4g} >= {SUPERPOSE_TOL}"
    err = rms_ratio(ds0_o.double() + ds0_dht.double(), ds0_joint)
    assert err < SUPERPOSE_TOL, f"d_initial_state superposition rel err {err:.4g}"


# ---------------------------------------------------------------------------
# G vs the fp64 adjoint oracle
# ---------------------------------------------------------------------------


@pytest.mark.L0
@pytest.mark.parametrize("variant", SUMMARY_VARIANTS)
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_g_matches_oracle(backend, variant):
    case = make_case(variant, torch.bfloat16, T=256)
    N, HO, K, V = case.N, case.HO, case.K, case.V
    set_seed(SEED + 9)
    d_o_full = torch.randn(case.B, case.T, HO, V, device="cuda", dtype=torch.float32) * 0.1
    d_o = to_thd(d_o_full).to(case.v.dtype)

    _, g_buf = grads_via_port(case, d_o, None)

    s0_ref = torch.zeros(N, HO, V, K, device="cuda", dtype=torch.float64, requires_grad=True)
    o_ref, _ = reference(case, initial_state=s0_ref)
    (g_ref,) = torch.autograd.grad([o_ref], [s0_ref], [d_o_full.double().reshape(o_ref.shape)])
    assert_state_close(f"G[{variant}]", g_buf.double(), g_ref, G_TOL)


@pytest.mark.L0
@pytest.mark.parametrize("variant", SUMMARY_VARIANTS)
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_g_multi_sequence(backend, variant):
    seq_lens = [31, 93, 150]
    case = make_case(variant, torch.bfloat16, seq_lens=seq_lens)
    N, HO, K, V = case.N, case.HO, case.K, case.V
    set_seed(SEED + 10)
    d_o_full = torch.randn(case.B, case.T, HO, V, device="cuda", dtype=torch.float32) * 0.1
    d_o = to_thd(d_o_full).to(case.v.dtype)

    _, g_buf = grads_via_port(case, d_o, None)

    s0_ref = torch.zeros(N, HO, V, K, device="cuda", dtype=torch.float64, requires_grad=True)
    o_ref, _ = reference(case, initial_state=s0_ref)
    (g_ref,) = torch.autograd.grad([o_ref], [s0_ref], [d_o_full.double().reshape(o_ref.shape)])
    assert_state_close(f"G[{variant}, varlen]", g_buf.double(), g_ref, G_TOL)


# ---------------------------------------------------------------------------
# Summary backward
# ---------------------------------------------------------------------------


# the GDP summary reads compact q / dO (masked tile rows in place of the port's zero-filled expanded rows), so its
# fp32 reductions reassociate against the expanded port: close at bf16-ulp scale, not bitwise
PORT_CLOSE_ONLY = {("gdp", 64), ("gdp", 128)}


@pytest.mark.parametrize("variant", SUMMARY_VARIANTS)
def test_summary_bwd_cadence_off_the_chunk_declines(variant):
    """The summary backward declines a checkpoint_every_n_tokens the backward of the same tokens declines."""
    case = make_case(variant, torch.bfloat16, T=256)
    args = op_args(case)
    tail = args[len(LEAF_NAMES[variant]) :]
    with pytest.raises(cudnn.cudnnGraphNotSupportedError):
        getattr(la_ops, SUMMARY_BWD_OPS[variant])(args[0], args[1], args[3], args[4], summary_bwd_inputs(case)[0], *tail, checkpoint_every_n_tokens=24)


@pytest.mark.L0
@pytest.mark.parametrize("variant", SUMMARY_VARIANTS)
@pytest.mark.parametrize("dim_k", [64, 128])
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_summary_bwd_bitwise_vs_port(backend, variant, dim_k):
    """G from the backward summary equals the full-backward port's
    d_initial_state bitwise; one (sequence, head) tile per SM runs every
    sequence whole on both sides."""
    case = make_case(variant, torch.bfloat16, T=257, K=dim_k, V=dim_k, H=sm_count())
    N, HO, K, V = case.N, case.HO, case.K, case.V
    set_seed(SEED + 12)
    d_o = to_thd(torch.randn(case.B, case.T, HO, V, device="cuda", dtype=torch.float32) * 0.1).to(case.v.dtype)

    g_kernel = run_summary_bwd(case, d_o)
    _, g_port = grads_via_port(case, d_o, None)
    if (variant, dim_k) in PORT_CLOSE_ONLY:
        assert rms_ratio(g_kernel, g_port.double()) < 1e-4
        return
    assert torch.equal(g_kernel, g_port), f"backward summary diverges from the port path (max abs diff {(g_kernel - g_port).abs().max().item():.4g})"


@pytest.mark.L0
@pytest.mark.parametrize("variant", SUMMARY_VARIANTS)
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_summary_bwd_bitwise_vs_port_with_dfs(backend, variant):
    case = make_case(variant, torch.bfloat16, T=257, H=sm_count())
    N, HO, K, V = case.N, case.HO, case.K, case.V
    set_seed(SEED + 14)
    d_o = to_thd(torch.randn(case.B, case.T, HO, V, device="cuda", dtype=torch.float32) * 0.1).to(case.v.dtype)
    d0 = torch.randn(N, HO, V, K, device="cuda", dtype=torch.float32) * 0.1

    g_kernel = run_summary_bwd(case, d_o, d_final_state=d0)
    _, g_port = grads_via_port(case, d_o, d0)
    if (variant, case.K) in PORT_CLOSE_ONLY:
        assert rms_ratio(g_kernel, g_port.double()) < 1e-4
        return
    assert torch.equal(g_kernel, g_port)


@pytest.mark.L0
@pytest.mark.parametrize("variant", SUMMARY_VARIANTS)
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_summary_bwd_varlen_and_zero_length(backend, variant):
    """Per-sequence independence and the zero-length passthrough
    (d_initial_state = d_final_state, or zero without one)."""
    seq_lens = [31, 0, 93, 150]
    case = make_case(variant, torch.bfloat16, seq_lens=seq_lens)
    N, HO, K, V = case.N, case.HO, case.K, case.V
    set_seed(SEED + 15)
    d_o = to_thd(torch.randn(case.B, case.T, HO, V, device="cuda", dtype=torch.float32) * 0.1).to(case.v.dtype)
    d0 = torch.randn(N, HO, V, K, device="cuda", dtype=torch.float32) * 0.1

    g_kernel = run_summary_bwd(case, d_o, d_final_state=d0)
    _, g_port = grads_via_port(case, d_o, d0)
    if (variant, case.K) in PORT_CLOSE_ONLY:
        assert rms_ratio(g_kernel, g_port.double()) < 1e-4
    else:
        assert torch.equal(g_kernel, g_port)
    torch.testing.assert_close(g_kernel[1], d0[1], atol=0.0, rtol=0.0)

    g_no_dfs = run_summary_bwd(case, d_o)
    assert not g_no_dfs[1].any(), "zero-length sequence without d_final_state must give zero d_initial_state"


@pytest.mark.L0
@pytest.mark.parametrize("variant", SUMMARY_VARIANTS)
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_summary_bwd_matches_adjoint_oracle(backend, variant):
    """G through the backward summary against the fp64 adjoint."""
    case = make_case(variant, torch.bfloat16, T=256)
    N, HO, K, V = case.N, case.HO, case.K, case.V
    set_seed(SEED + 9)
    d_o_full = torch.randn(case.B, case.T, HO, V, device="cuda", dtype=torch.float32) * 0.1
    d_o = to_thd(d_o_full).to(case.v.dtype)

    g_kernel = run_summary_bwd(case, d_o)

    s0_ref = torch.zeros(N, HO, V, K, device="cuda", dtype=torch.float64, requires_grad=True)
    o_ref, _ = reference(case, initial_state=s0_ref)
    (g_ref,) = torch.autograd.grad([o_ref], [s0_ref], [d_o_full.double().reshape(o_ref.shape)])
    assert_state_close(f"G[{variant}, gradient op]", g_kernel.double(), g_ref, G_TOL)


@pytest.mark.L0
@pytest.mark.parametrize("variant", SUMMARY_VARIANTS)
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_backward_affine_contract_gradient_op(backend, variant):
    """dh0(dht = D0) == X_dht @ M_buf^T + X_G with both legs from the backward
    summary."""
    case = make_case(variant, torch.bfloat16, T=256)
    N, HO, K, V = case.N, case.HO, case.K, case.V
    set_seed(SEED + 6)
    d_o = to_thd(torch.randn(case.B, case.T, HO, V, device="cuda", dtype=torch.float32) * 0.1).to(case.v.dtype)
    d0 = torch.randn(N, HO, V, K, device="cuda", dtype=torch.float32) * 0.1

    dh0_full = run_summary_bwd(case, d_o, d_final_state=d0)
    g_buf = run_summary_bwd(case, d_o)
    m_buf = kernel_m(case, "summary")

    composed = d0.double() @ m_buf.double().transpose(-1, -2) + g_buf.double()
    assert_state_close(f"bwd affine[{variant}, gradient op]", dh0_full.double(), composed, G_TOL)


# ---------------------------------------------------------------------------
# Optional gate parameters and fp32 beta logits
# ---------------------------------------------------------------------------


@pytest.mark.L0
@pytest.mark.parametrize("arm", ABSENT_ARMS)
@pytest.mark.parametrize("variant", SUMMARY_VARIANTS)
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_summary_absent_params_bitwise(backend, variant, arm):
    """An absent a_log (unit amplitude) / dt_bias (zero bias) is bitwise the
    explicit zero tensor in H, M and G; the explicit arm's G is bitwise the
    full-backward port under the same safe gate, and the fp64 M oracle reads
    an absent parameter the same way."""
    case, kw_ref, _ = gate_mode_case(make_case(variant, torch.bfloat16, T=256, H=sm_count()), "safe", params="random", arm=arm, seed=SEED + 26)
    kw_abs = dict(kw_ref, **{name: None for name in ABSENT_PARAMS[arm]})
    N, HO, K, V = case.N, case.HO, case.K, case.V
    d_o = to_thd(torch.randn(case.B, case.T, HO, V, device="cuda", dtype=torch.float32) * 0.1).to(case.v.dtype)
    d0 = torch.randn(N, HO, V, K, device="cuda", dtype=torch.float32) * 0.1

    def run(kw):
        h_buf, m_buf = run_summary(case, **kw)
        return h_buf, m_buf, run_summary_bwd(case, d_o, d_final_state=d0, **kw)

    ref = run(kw_ref)
    absent = run(kw_abs)
    for name, got, want in zip(("H", "M", "G"), absent, ref):
        assert_bitwise(name, got, want)
    _, g_port = grads_via_port(case, d_o, d0, **kw_ref)
    if (variant, case.K) in PORT_CLOSE_ONLY:
        assert rms_ratio(ref[2], g_port.double()) < 1e-4, "backward summary under the safe gate diverges from the port path"
    else:
        assert torch.equal(ref[2], g_port), "backward summary under the safe gate diverges from the port path"
    m_oracle = oracle_m(case, **kw_abs)
    assert_state_close(f"M[{variant}, {arm}]", absent[1], m_oracle, M_TOL[torch.bfloat16])


@pytest.mark.L0
@pytest.mark.parametrize("beta_dtype", [torch.float32, torch.bfloat16], ids=DTYPE_IDS.get)
@pytest.mark.parametrize("variant", SUMMARY_VARIANTS)
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_summary_bwd_sigmoid_beta_bitwise_vs_port(backend, variant, beta_dtype):
    """Raw beta logits under the in-kernel sigmoid, float32 or the io dtype; the
    backward summary stays bitwise the full-backward port."""
    gate_mode = "sigmoid_beta_fp32" if beta_dtype == torch.float32 else "sigmoid_beta"
    case, op_kw, _ = gate_mode_case(make_case(variant, torch.bfloat16, T=257, H=sm_count()), gate_mode)
    N, HO, K, V = case.N, case.HO, case.K, case.V
    set_seed(SEED + 27)
    d_o = to_thd(torch.randn(case.B, case.T, HO, V, device="cuda", dtype=torch.float32) * 0.1).to(case.v.dtype)
    d0 = torch.randn(N, HO, V, K, device="cuda", dtype=torch.float32) * 0.1
    g_kernel = run_summary_bwd(case, d_o, d_final_state=d0, **op_kw)
    _, g_port = grads_via_port(case, d_o, d0, **op_kw)
    if (variant, case.K) in PORT_CLOSE_ONLY:
        assert rms_ratio(g_kernel, g_port.double()) < 1e-4
        return
    assert torch.equal(g_kernel, g_port)


# ---------------------------------------------------------------------------
# Summaries of long ragged batches
# ---------------------------------------------------------------------------


@pytest.mark.L0
@pytest.mark.parametrize("with_state", [False, True], ids=["zero_seed", "initial_state"])
@pytest.mark.parametrize("seq_lens", [[4096], LONG_RAGGED], ids=["1x4096", "ragged"])
@pytest.mark.parametrize("variant", SUMMARY_VARIANTS)
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_summary_chain_matches_oracle(backend, variant, seq_lens, with_state, summary_caches):
    """H and M of a long batch on few tiles against the fp64 oracles (M through
    the product oracle, H through the sequential reference); an empty sequence
    holds H = seed and M = I."""
    case = soften(make_case(variant, torch.bfloat16, seq_lens=seq_lens, lo=0.99))
    s0 = random_state(case, seed=SEED + 5) if with_state else None
    h_chain, m_chain = run_summary(case, initial_state=s0)
    m_ref = oracle_m(case)
    h_ref = reference(case, initial_state=s0)[1]
    assert_state_close(f"H[{variant}]", h_chain, h_ref, H_TOL[torch.bfloat16])
    eye = torch.eye(case.K, device="cuda", dtype=torch.float32).expand(case.HO, case.K, case.K)
    for n, s_len in enumerate(seq_lens):
        if s_len == 0:
            assert torch.equal(m_chain[n], eye), f"empty sequence {n} must hold M = I"
            want = s0[n] if with_state else torch.zeros_like(h_chain[n])
            assert torch.equal(h_chain[n], want), f"empty sequence {n} must pass its seed through"
        else:
            assert_state_close(f"M[{variant}] seq {n}", m_chain[n : n + 1], m_ref[n : n + 1], M_TOL[torch.bfloat16])


@pytest.mark.L0
@pytest.mark.parametrize("with_state", [False, True], ids=["zero_seed", "initial_state"])
@pytest.mark.parametrize("variant", SUMMARY_VARIANTS)
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_summary_chain_batch_invariant_length_rule_bitwise(backend, variant, with_state, summary_caches):
    """Under batch_invariant a sequence's H and M are bitwise the same alone and in a batch."""
    seq_lens = [20000, 3000]
    case = soften(make_case(variant, torch.bfloat16, seq_lens=seq_lens, H=1, lo=0.99))
    s0 = random_state(case, seed=SEED + 5) if with_state else None
    h, m = run_summary(case, initial_state=s0, batch_invariant=True)
    for n in range(len(seq_lens)):
        alone = window(case, int(case.cu[n]), int(case.cu[n + 1]))
        clear_caches()
        h_alone, m_alone = run_summary(alone, initial_state=s0[n : n + 1].clone() if with_state else None, batch_invariant=True)
        assert torch.equal(h[n], h_alone[0]), f"seq {n} H is not bitwise its own run"
        assert torch.equal(m[n], m_alone[0]), f"seq {n} M is not bitwise its own run"


@pytest.mark.L0
@pytest.mark.parametrize("variant", SUMMARY_VARIANTS)
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_summary_chain_affine_contract(backend, variant, summary_caches):
    """final_state(S0) == X0 @ M_buf + H_buf on a long ragged batch, two-sided against the fp64 oracle."""
    case = soften(make_case(variant, torch.bfloat16, T=2048, lo=0.99))
    s0 = random_state(case, seed=SEED + 5)
    direct = run_summary(case, initial_state=s0)[0]
    h_buf, m_buf = run_summary(case)
    composed = s0.double() @ m_buf.double() + h_buf.double()
    oracle = reference(case, initial_state=s0)[1]
    err_direct = max(rms_ratio(direct, oracle), 1e-6)
    err_composed = rms_ratio(composed, oracle)
    assert err_composed <= AFFINE_KAPPA * err_direct, f"composed final state {err_composed:.4g} vs direct {err_direct:.4g} exceeds kappa {AFFINE_KAPPA}"
    assert_state_close(f"affine[{variant}]", composed.float(), direct.double(), 2 * H_TOL[torch.bfloat16])


@pytest.mark.L0
@pytest.mark.parametrize("variant", SUMMARY_VARIANTS)
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_summary_chain_cuda_graph_replay(backend, variant, summary_caches):
    """The summary of a long ragged batch captured into a CUDA graph replays bitwise the eager run."""
    case = soften(make_case(variant, torch.bfloat16, T=2048, lo=0.99))
    s0 = random_state(case, seed=SEED + 5)

    def launch():
        return run_summary(case, initial_state=s0)

    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        eager = launch()
        for _ in range(2):
            launch()
    torch.cuda.current_stream().wait_stream(side)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=side):
        captured = launch()
    for _ in range(2):
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(captured[0], eager[0]), "replayed H differs from the eager run"
        assert torch.equal(captured[1], eager[1]), "replayed M differs from the eager run"


@pytest.mark.L0
@pytest.mark.parametrize("dims", [(64, 128), (128, 64)], ids=["k64_v128", "k128_v64"])
@pytest.mark.parametrize("variant", SUMMARY_VARIANTS)
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_summary_chain_rectangular(backend, variant, dims, summary_caches):
    """A rectangular state on a long ragged batch; M is (K, K) while H is (V, K), both against the oracles."""
    dim_k, dim_v = dims
    case = soften(make_case(variant, torch.bfloat16, T=2048, K=dim_k, V=dim_v, lo=0.99))
    s0 = random_state(case, seed=SEED + 5)
    h_chain, m_chain = run_summary(case, initial_state=s0)
    assert h_chain.shape[-2:] == (dim_v, dim_k) and m_chain.shape[-2:] == (dim_k, dim_k)
    assert_state_close(f"M[{variant}, {dims}]", m_chain, oracle_m(case), M_TOL[torch.bfloat16])
    assert_state_close(f"H[{variant}, {dims}]", h_chain, reference(case, initial_state=s0)[1], H_TOL[torch.bfloat16])


# ---------------------------------------------------------------------------
# Backward summaries of long ragged batches
# ---------------------------------------------------------------------------


def adjoint_d_initial_state(case, d_o_full, d_final_state=None):
    """fp64 d_initial_state through autograd of the sequential reference, with d_o on the outputs
    and, when given, d_final_state on the final state."""
    N, HO, K, V = case.N, case.HO, case.K, case.V
    s0_ref = torch.zeros(N, HO, V, K, device="cuda", dtype=torch.float64, requires_grad=True)
    o_ref, fs_ref = reference(case, initial_state=s0_ref)
    outputs, cotangents = [o_ref], [d_o_full.double().reshape(o_ref.shape)]
    if d_final_state is not None:
        outputs.append(fs_ref)
        cotangents.append(d_final_state.double())
    (x_ref,) = torch.autograd.grad(outputs, [s0_ref], cotangents)
    return x_ref


@pytest.mark.L0
@pytest.mark.parametrize("with_seed", [False, True], ids=["zero_seed", "d_final_state"])
@pytest.mark.parametrize("seq_lens", [[4096], LONG_RAGGED], ids=["1x4096", "ragged"])
@pytest.mark.parametrize("variant", SUMMARY_VARIANTS)
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_summary_bwd_chain_matches_adjoint(backend, variant, seq_lens, with_seed, summary_caches):
    """d_initial_state of a long batch on few tiles against the fp64 adjoint; an
    empty sequence passes d_final_state through (zero without one)."""
    case = soften(make_case(variant, torch.bfloat16, seq_lens=seq_lens, lo=0.99))
    d_o, d_o_full, d0 = summary_bwd_inputs(case)
    seed = d0 if with_seed else None
    x_op = run_summary_bwd(case, d_o, d_final_state=seed)
    for n, s_len in enumerate(seq_lens):
        if s_len == 0:
            expect = d0[n] if with_seed else torch.zeros_like(x_op[n])
            assert torch.equal(x_op[n], expect), f"empty sequence {n} must pass d_final_state through"
    x_ref = adjoint_d_initial_state(case, d_o_full, seed)
    assert_state_close(f"dh0[{variant}] op vs adjoint", x_op.double(), x_ref, G_TOL)


@pytest.mark.L0
@pytest.mark.parametrize("with_seed", [False, True], ids=["zero_seed", "d_final_state"])
@pytest.mark.parametrize("variant", SUMMARY_VARIANTS)
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_summary_bwd_chain_batch_invariant_length_rule_bitwise(backend, variant, with_seed, summary_caches):
    """Under batch_invariant a sequence's d_initial_state is bitwise the same alone and in a batch."""
    seq_lens = [20000, 3000]
    case = soften(make_case(variant, torch.bfloat16, seq_lens=seq_lens, H=1, lo=0.99))
    d_o, _, d0 = summary_bwd_inputs(case)
    seed = d0 if with_seed else None
    x = run_summary_bwd(case, d_o, d_final_state=seed, batch_invariant=True)
    for n in range(len(seq_lens)):
        s, e = int(case.cu[n]), int(case.cu[n + 1])
        alone = window(case, s, e)
        clear_caches()
        x_alone = run_summary_bwd(alone, d_o[s:e].contiguous(), d_final_state=d0[n : n + 1].clone() if with_seed else None, batch_invariant=True)
        assert torch.equal(x[n], x_alone[0]), f"seq {n} d_initial_state is not bitwise its own run"


@pytest.mark.L0
@pytest.mark.parametrize("variant", SUMMARY_VARIANTS)
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_summary_bwd_chain_affine_contract(backend, variant, summary_caches):
    """dh0(dht = D0) == D0 @ M_buf^T + G_buf with all three legs on a long ragged batch,
    two-sided against the fp64 adjoint."""
    case = soften(make_case(variant, torch.bfloat16, T=2048, lo=0.99))
    d_o, d_o_full, d0 = summary_bwd_inputs(case)
    direct = run_summary_bwd(case, d_o, d_final_state=d0)
    g_buf = run_summary_bwd(case, d_o)
    m_buf = run_summary(case)[1]
    composed = d0.double() @ m_buf.double().transpose(-1, -2) + g_buf.double()
    oracle = adjoint_d_initial_state(case, d_o_full, d0)
    err_direct = max(rms_ratio(direct, oracle), 1e-6)
    err_composed = rms_ratio(composed, oracle)
    assert err_composed <= AFFINE_KAPPA * err_direct, f"composed d_initial_state {err_composed:.4g} vs direct {err_direct:.4g} exceeds kappa {AFFINE_KAPPA}"
    assert_state_close(f"bwd affine[{variant}]", composed.float(), direct.double(), SUMMARY_TOL)


@pytest.mark.L0
@pytest.mark.parametrize("variant", SUMMARY_VARIANTS)
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_summary_bwd_chain_cuda_graph_replay(backend, variant, summary_caches):
    """The backward summary of a long ragged batch captured into a CUDA graph replays bitwise the eager run."""
    case = soften(make_case(variant, torch.bfloat16, T=2048, lo=0.99))
    d_o, _, d0 = summary_bwd_inputs(case)

    def launch():
        return run_summary_bwd(case, d_o, d_final_state=d0)

    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        eager = launch()
        for _ in range(2):
            launch()
    torch.cuda.current_stream().wait_stream(side)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=side):
        captured = launch()
    for _ in range(2):
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(captured, eager), "replayed d_initial_state differs from the eager run"


# ---------------------------------------------------------------------------
# Graph API: state nodes
# ---------------------------------------------------------------------------


@pytest.mark.L0
@pytest.mark.parametrize("with_state", [False, True], ids=["zero_seed", "initial_state"])
@pytest.mark.parametrize("variant", SUMMARY_VARIANTS)
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_graph_api_summary_node_matches_op(backend, variant, with_state, summary_caches):
    """The family's summary node built through cudnn.pygraph returns
    final_state and transition bitwise the summary op's."""
    case = soften(make_case(variant, torch.bfloat16, T=2048, lo=0.99))
    s0 = random_state(case, seed=SEED + 5) if with_state else None
    h_op, m_op = run_summary(case, initial_state=s0)
    args = op_args(case)[1:]
    if variant == "gdn2":
        k, v, g, beta, w, cu = args
        inputs = dict(k=k, v=v, g=g, beta=beta, w=w, cu_seqlens=cu)
    else:
        k, v, g, beta, cu = args[:5]
        inputs = dict(k=k, v=v, g=g, beta=beta, cu_seqlens=cu)
    if with_state:
        inputs["initial_state"] = s0
    graph = cudnn.pygraph()
    ports = {name: graph.tensor(list(tensor.shape), data_type=CUDNN_DTYPE[tensor.dtype], name=name) for name, tensor in inputs.items()}
    attrs = dict(output_transition=True)
    if variant in HOUSEHOLDER_VARIANTS:
        attrs["num_householder"] = case.n
    fs_t, transition_t, *_ = getattr(graph, f"{variant}_summary")(**ports, **attrs, name="summary")
    fs_t.set_output(True).set_data_type(cudnn.data_type.FLOAT)
    transition_t.set_output(True).set_data_type(cudnn.data_type.FLOAT)
    build_and_pin(graph, f"{variant}_summary_frost")
    final_state = torch.empty_like(h_op)
    transition = torch.empty_like(m_op)
    pack = {ports[name]: tensor for name, tensor in inputs.items()}
    pack[fs_t] = final_state
    pack[transition_t] = transition
    graph.execute(pack, torch.empty(max(graph.get_workspace_size(), 1), dtype=torch.uint8, device="cuda"))
    torch.cuda.synchronize()
    assert torch.equal(final_state, h_op), "graph-API final_state differs from the op"
    assert torch.equal(transition, m_op), "graph-API transition differs from the op"


@pytest.mark.L0
@pytest.mark.parametrize("with_seed", [False, True], ids=["zero_seed", "d_final_state"])
@pytest.mark.parametrize("variant", SUMMARY_VARIANTS)
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_graph_api_summary_bwd_node_matches_op(backend, variant, with_seed, summary_caches):
    """The family's summary-bwd node built through cudnn.pygraph returns
    d_initial_state and transition bitwise the summary-bwd op's."""
    case = soften(make_case(variant, torch.bfloat16, T=2048, lo=0.99))
    d_o, _, d0 = summary_bwd_inputs(case)
    seed = d0 if with_seed else None
    x_op, transition_op = run_summary_bwd(case, d_o, d_final_state=seed, output_transition=True)
    args = op_args(case)
    inputs = dict(q=args[0], k=args[1], g=args[3], beta=args[4], cu_seqlens=case.cu, dO=d_o)
    K = case.K
    if with_seed:
        inputs["d_final_state"] = d0
    graph = cudnn.pygraph()
    ports = {name: graph.tensor(list(tensor.shape), data_type=CUDNN_DTYPE[tensor.dtype], name=name) for name, tensor in inputs.items()}
    attrs = dict(scale=1.0 / math.sqrt(K), output_transition=True)
    if variant in HOUSEHOLDER_VARIANTS:
        attrs["num_householder"] = case.n
    x_t, transition_t, *_ = getattr(graph, f"{variant}_summary_bwd")(**ports, **attrs, name="summary_bwd")
    x_t.set_output(True).set_data_type(cudnn.data_type.FLOAT)
    transition_t.set_output(True).set_data_type(cudnn.data_type.FLOAT)
    build_and_pin(graph, f"{variant}_summary_frost")
    d_initial_state = torch.empty_like(x_op)
    transition = torch.empty_like(transition_op)
    pack = {ports[name]: tensor for name, tensor in inputs.items()}
    pack[x_t] = d_initial_state
    pack[transition_t] = transition
    graph.execute(pack, torch.empty(max(graph.get_workspace_size(), 1), dtype=torch.uint8, device="cuda"))
    torch.cuda.synchronize()
    assert torch.equal(d_initial_state, x_op), "graph-API d_initial_state differs from the op"
    assert torch.equal(transition, transition_op), "graph-API transition differs from the op"


# ---------------------------------------------------------------------------
# Mamba-2 summaries (scalar transition: log2 of the span's decay product)
# ---------------------------------------------------------------------------
MAMBA2_SPAN_BOUNDS = [0, 1024, 1536, 2560, 3000]
MAMBA2_LONG_SPAN_BOUNDS = [0, 2048, 3072, 6144, 7000]


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_mamba2_summary_graph_declines_grouped_x_and_fp64_a(backend):
    """A hand-built Mamba-2 summary graph gets the FROST plan with x at every head and ``a`` in fp32, and none with x at
    fewer heads than dt or ``a`` in fp64, as the forward's does (the op rejects both before the graph)."""
    q, k, v, g, cu, A, dt_bias = op_args(make_case("mamba2", torch.bfloat16, T=256, H=2))

    def plans(x_heads, a_dtype):
        inputs = dict(k=k, v=v[:, :x_heads], g=g, a=A, dt_bias=dt_bias, cu_seqlens=cu)
        graph = cudnn.pygraph()
        ports = {name: graph.tensor(list(t.shape), data_type=a_dtype if name == "a" else CUDNN_DTYPE[t.dtype], name=name) for name, t in inputs.items()}
        fs_t, transition_t = graph.mamba2_summary(**ports, output_transition=True, name="summary")
        fs_t.set_output(True).set_data_type(cudnn.data_type.FLOAT)
        transition_t.set_output(True).set_data_type(cudnn.data_type.FLOAT)
        graph.validate()
        graph.build_operation_graph()
        try:
            graph.create_execution_plans([cudnn.heur_mode.A])
        except cudnn.cudnnGraphNotSupportedError:
            return []
        return [graph.get_plan_name_at_index(i) for i in range(len(graph.plans))]

    if "mamba2_summary_frost" not in plans(2, cudnn.data_type.FLOAT):
        pytest.skip("no mamba2_summary_frost plan for this graph")
    assert "mamba2_summary_frost" not in plans(1, cudnn.data_type.FLOAT), "mamba2_summary_frost serves x at fewer heads than dt"
    assert "mamba2_summary_frost" not in plans(2, cudnn.data_type.DOUBLE), "mamba2_summary_frost serves a in fp64"


def mamba2_log2_transition(case):
    """fp64 log2 of every sequence's decay product, ``A sum_t dt_t / ln 2``."""
    dt = F.softplus(to_thd(case.gates["g"]).double() + case.gates["dt_bias"].double())
    bounds = case.cu.tolist()
    return torch.stack([(case.gates["A"].double()[None, :] * dt[bounds[n] : bounds[n + 1]]).sum(0) for n in range(case.N)]) / math.log(2.0)


@pytest.mark.L0
@pytest.mark.parametrize("seq_lens", [[257], [1024, 777, 0, 128]], ids=["one", "ragged"])
@pytest.mark.parametrize("state_dtype", [None, torch.float32], ids=["no_state", "fp32_state"])
@pytest.mark.parametrize("variant", NO_BETA_VARIANTS)
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_mamba2_summary_matches_prefill(backend, variant, state_dtype, seq_lens):
    """The summary's final_state is bitwise the ``batch_invariant`` forward's final state, float32 like the
    sibling summaries' (the op takes an fp32 initial_state; other dtypes bind at the graph level); its transition is the
    fp64 log2 decay product."""
    case = make_case(variant, torch.bfloat16, seq_lens=seq_lens)
    s0 = random_state(case, dtype=state_dtype) if state_dtype is not None else None
    final_summary, transition = mamba2_summary(case, initial_state=s0)
    _, final_prefill = run_fwd(backend, case, initial_state=s0, output_final_state=True, batch_invariant=True)
    assert final_summary.dtype == final_prefill.dtype == (state_dtype or torch.float32)
    assert_bitwise("final_state", final_summary, final_prefill)
    want = mamba2_log2_transition(case)
    assert transition.shape == (case.N, case.HO)
    assert rms_ratio(transition, want) < 1e-5, f"transition rms ratio {rms_ratio(transition, want):.3g}"


@pytest.mark.L0
@pytest.mark.parametrize("seq_lens", [[257], [1024, 777, 0, 128]], ids=["one", "ragged"])
@pytest.mark.parametrize("with_dfs", [False, True], ids=["zero_end", "d_final_state"])
@pytest.mark.parametrize("variant", NO_BETA_VARIANTS)
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_mamba2_summary_bwd_matches_backward(backend, variant, with_dfs, seq_lens):
    """The backward summary's d_initial_state is bitwise the full backward's (the same dS recurrence), under the same
    dO and d_final_state; its transition is the fp64 log2 decay product."""
    case = make_case(variant, torch.bfloat16, seq_lens=seq_lens)
    s0 = random_state(case)
    d_o, _, d_final = summary_bwd_inputs(case)
    d_final = d_final if with_dfs else None
    _, _, grads = family_forward_backward(case, s0, d_o, d_final if with_dfs else torch.zeros_like(s0))
    d_initial, transition = mamba2_summary_bwd(case, d_o, d_final_state=d_final)
    assert_bitwise("d_initial_state", d_initial, grads["initial_state"])
    want = mamba2_log2_transition(case)
    assert rms_ratio(transition, want) < 1e-5, f"transition rms ratio {rms_ratio(transition, want):.3g}"


@pytest.mark.L0
@pytest.mark.parametrize("shape", ["varlen_zero_length", "dense"])
@pytest.mark.parametrize("variant", NO_BETA_VARIANTS)
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_mamba2_summary_graph_mixed_state_dtypes(backend, variant, shape):
    """Like the matrix-transition summaries, a Mamba-2 summary graph may bind ``final_state`` / ``d_initial_state`` and the
    scalar ``transition`` in different dtypes: every store converts the fp32 value to its own output's dtype, so each
    output equals the fp32 op's output rounded to that dtype, bitwise.  Forward and backward summaries, a zero-length
    sequence in the varlen case."""
    if shape == "dense":
        case = make_case(variant, torch.bfloat16, T=2048, lo=0.99)
    else:
        case = make_case(variant, torch.bfloat16, seq_lens=[100, 0, 156], lo=0.99)
    q, k, v, g, cu, A, dt_bias = op_args(case)
    q = (q.float() / math.sqrt(case.K)).to(q.dtype)
    d_o, _, _ = summary_bwd_inputs(case)
    with waive_engine_less("mamba2 frost summary engine"):
        fs_op, transition_op = la_ops.mamba2_summary(v, g, A, k, cu, dt_bias=dt_bias, plan_name="mamba2_summary_frost")
        dstate0_op, transition_bwd_op = la_ops.mamba2_summary_bwd(d_o, g, A, q, cu, dt_bias=dt_bias, output_transition=True, plan_name="mamba2_summary_frost")
    for state_dtype, transition_dtype in ((torch.float32, torch.bfloat16), (torch.bfloat16, torch.float32)):
        inputs = dict(k=k, v=v, g=g, a=A, dt_bias=dt_bias, cu_seqlens=cu)
        graph = cudnn.pygraph()
        ports = {name: graph.tensor(list(t.shape), data_type=CUDNN_DTYPE[t.dtype], name=name) for name, t in inputs.items()}
        fs_t, transition_t = graph.mamba2_summary(**ports, output_transition=True, name="summary")
        fs_t.set_output(True).set_data_type(CUDNN_DTYPE[state_dtype])
        transition_t.set_output(True).set_data_type(CUDNN_DTYPE[transition_dtype])
        build_and_pin(graph, "mamba2_summary_frost")
        final_state = torch.empty(fs_op.shape, dtype=state_dtype, device="cuda")
        transition = torch.empty(transition_op.shape, dtype=transition_dtype, device="cuda")
        pack = {ports[name]: tensor for name, tensor in inputs.items()}
        pack[fs_t] = final_state
        pack[transition_t] = transition
        graph.execute(pack, torch.empty(max(graph.get_workspace_size(), 1), dtype=torch.uint8, device="cuda"))
        torch.cuda.synchronize()
        assert torch.equal(final_state, fs_op.to(state_dtype)), f"final_state in {state_dtype} differs from the fp32 op rounded"
        assert torch.equal(transition, transition_op.to(transition_dtype)), f"transition in {transition_dtype} differs from the fp32 op rounded"

        inputs = dict(q=q, k=k, g=g, a=A, dt_bias=dt_bias, cu_seqlens=cu, dO=d_o)
        graph = cudnn.pygraph()
        ports = {name: graph.tensor(list(t.shape), data_type=CUDNN_DTYPE[t.dtype], name=name) for name, t in inputs.items()}
        dstate0_t, transition_t = graph.mamba2_summary_bwd(**ports, output_transition=True, name="summary_bwd")
        dstate0_t.set_output(True).set_data_type(CUDNN_DTYPE[state_dtype])
        transition_t.set_output(True).set_data_type(CUDNN_DTYPE[transition_dtype])
        build_and_pin(graph, "mamba2_summary_frost")
        d_initial_state = torch.empty(dstate0_op.shape, dtype=state_dtype, device="cuda")
        transition = torch.empty(transition_bwd_op.shape, dtype=transition_dtype, device="cuda")
        pack = {ports[name]: tensor for name, tensor in inputs.items()}
        pack[dstate0_t] = d_initial_state
        pack[transition_t] = transition
        graph.execute(pack, torch.empty(max(graph.get_workspace_size(), 1), dtype=torch.uint8, device="cuda"))
        torch.cuda.synchronize()
        assert torch.equal(d_initial_state, dstate0_op.to(state_dtype)), f"d_initial_state in {state_dtype} differs from the fp32 op rounded"
        assert torch.equal(transition, transition_bwd_op.to(transition_dtype)), f"backward transition in {transition_dtype} differs from the fp32 op rounded"


@pytest.mark.L0
@pytest.mark.parametrize("bounds", [MAMBA2_SPAN_BOUNDS, MAMBA2_LONG_SPAN_BOUNDS], ids=["short", "long"])
@pytest.mark.parametrize("variant", NO_BETA_VARIANTS)
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_mamba2_two_tier_assembles_whole_sequence(backend, variant, bounds):
    """Per-span final states composed through the scalar transitions, X_{j+1} = exp2(tr_j) X_j + H_j, seed each span's
    forward and reproduce the whole-sequence forward; per-span G composed in reverse, dX_j = exp2(tr_{j+1}) dX_{j+1} +
    G_{j+1}, seeds each span's backward and reproduces every gradient of the whole-sequence backward."""
    case = make_case(variant, torch.bfloat16, T=bounds[-1], lo=0.99)
    spans = case.clone(cu=torch.tensor(bounds, dtype=case.cu.dtype, device="cuda"), N=len(bounds) - 1, varlen=True)
    s0 = random_state(case, seed=SEED + 5)
    d_o, _, d_final = summary_bwd_inputs(case)
    o_whole, fs_whole, grads_whole = family_forward_backward(case, s0, d_o, d_final)
    h, tr = mamba2_summary(spans)
    x = [s0[0]]
    for j in range(spans.N):
        x.append(torch.exp2(tr[j])[:, None, None] * x[-1] + h[j])
    o_spans, fs_spans = run_fwd(backend, spans, initial_state=torch.stack(x[:-1]), output_final_state=True)
    assert_rms_close(f"o[{variant}, two-tier]", o_spans, o_whole, LONG_FWD_TOL)
    assert_state_close(f"final_state[{variant}, two-tier]", fs_spans[-1:], fs_whole, H_TOL[torch.bfloat16])
    assert_state_close(f"composed final_state[{variant}, two-tier]", x[-1][None], fs_whole, H_TOL[torch.bfloat16])
    g_spans, t_spans = mamba2_summary_bwd(spans, d_o)
    dx = [d_final[0]]
    for j in reversed(range(spans.N)):
        dx.append(torch.exp2(t_spans[j])[:, None, None] * dx[-1] + g_spans[j])
    dx = dx[::-1]
    _, _, grads_spans = family_forward_backward(spans, torch.stack(x[:-1]), d_o, torch.stack(dx[1:]))
    for name, whole in grads_whole.items():
        if name == "initial_state":
            assert_state_close(f"d_initial_state[{variant}, two-tier]", grads_spans[name][:1], whole, TWO_TIER_STATE_TOL)
        else:
            assert_rms_close(f"d{name}[{variant}, two-tier]", grads_spans[name], whole, TWO_TIER_TOL)
    assert_state_close(f"composed span state gradients[{variant}]", torch.stack(dx[:-1]), grads_spans["initial_state"], SUMMARY_TOL)


@pytest.mark.L0
@pytest.mark.parametrize("with_state", [False, True], ids=["zero_seed", "initial_state"])
@pytest.mark.parametrize("variant", NO_BETA_VARIANTS)
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_mamba2_summary_batch_invariant_bitwise(backend, variant, with_state, summary_caches):
    """Under batch_invariant a sequence's final_state and transition are bitwise the same alone and in a batch."""
    seq_lens = [20000, 3000]
    case = make_case(variant, torch.bfloat16, seq_lens=seq_lens, H=1, lo=0.99)
    s0 = random_state(case, seed=SEED + 5) if with_state else None
    h, tr = mamba2_summary(case, initial_state=s0, batch_invariant=True)
    for n in range(len(seq_lens)):
        alone = window(case, int(case.cu[n]), int(case.cu[n + 1]))
        clear_caches()
        h_alone, tr_alone = mamba2_summary(alone, initial_state=s0[n : n + 1].clone() if with_state else None, batch_invariant=True)
        assert torch.equal(h[n], h_alone[0]), f"seq {n} final_state is not bitwise its own run"
        assert torch.equal(tr[n], tr_alone[0]), f"seq {n} transition is not bitwise its own run"


@pytest.mark.L0
@pytest.mark.parametrize("with_seed", [False, True], ids=["zero_seed", "d_final_state"])
@pytest.mark.parametrize("variant", NO_BETA_VARIANTS)
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_mamba2_summary_bwd_batch_invariant_bitwise(backend, variant, with_seed, summary_caches):
    """Under batch_invariant a sequence's d_initial_state and transition are bitwise the same alone and in a batch."""
    seq_lens = [20000, 3000]
    case = make_case(variant, torch.bfloat16, seq_lens=seq_lens, H=1, lo=0.99)
    d_o, _, d0 = summary_bwd_inputs(case)
    x, tr = mamba2_summary_bwd(case, d_o, d_final_state=d0 if with_seed else None, batch_invariant=True)
    for n in range(len(seq_lens)):
        s, e = int(case.cu[n]), int(case.cu[n + 1])
        alone = window(case, s, e)
        clear_caches()
        x_alone, tr_alone = mamba2_summary_bwd(alone, d_o[s:e].contiguous(), d_final_state=d0[n : n + 1].clone() if with_seed else None, batch_invariant=True)
        assert torch.equal(x[n], x_alone[0]), f"seq {n} d_initial_state is not bitwise its own run"
        assert torch.equal(tr[n], tr_alone[0]), f"seq {n} transition is not bitwise its own run"


@pytest.mark.L0
@pytest.mark.parametrize("shape", ["1x4096_h4", "8x2048_h16_invariant"])
@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_overwrite_initial_state_fwd_bitwise(backend, variant, shape):
    """With ``overwrite_initial_state`` the final state lands in the ``initial_state`` buffer, bitwise the separate-buffer
    run's, on a long single sequence and on a dense batch under ``batch_invariant``."""
    case = long_case(variant, [4096], H=4) if shape == "1x4096_h4" else make_case(variant, torch.bfloat16, B=8, T=2048, H=16, lo=0.99)
    state0 = random_state(case)
    kw = {"batch_invariant": True} if shape == "8x2048_h16_invariant" else {}
    o_ref, fs_ref = run_fwd(backend, case, initial_state=state0.clone(), output_final_state=True, **kw)
    state = state0.clone()
    o, fs = run_fwd(backend, case, initial_state=state, output_final_state=True, overwrite_initial_state=True)
    assert fs is state
    assert_bitwise(f"o[{variant}, {shape}]", o, o_ref)
    assert_bitwise(f"final_state[{variant}, {shape}]", state, fs_ref)
    with pytest.raises(ValueError):
        run_fwd(backend, case, output_final_state=True, overwrite_initial_state=True)


@pytest.mark.L0
@pytest.mark.parametrize("shape", ["1x4096_h4", "8x2048_h16_invariant"])
@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_overwrite_initial_state_bwd_graph_bitwise(backend, variant, shape):
    """The family's bwd node with ``overwrite_initial_state`` writes ``d_initial_state`` into the ``d_final_state`` buffer,
    every gradient bitwise the op's separate-buffer backward, on a long single sequence and on a dense batch under
    ``batch_invariant``."""
    case = long_case(variant, [4096], H=4) if shape == "1x4096_h4" else make_case(variant, torch.bfloat16, B=8, T=2048, H=16, lo=0.99)
    state0, d_final = random_state(case), random_state(case, scale=0.1, seed=SEED + 3)
    kw = {"batch_invariant": True} if shape == "8x2048_h16_invariant" else {}
    scale = 1.0 if variant in NO_BETA_VARIANTS else 1.0 / math.sqrt(case.K)  # the Mamba-2 node has no scale: unscaled q both ways
    _, _, grads, dO, _ = long_grads(backend, case, initial_state=state0, d_final_state=d_final, scale=scale, **kw)
    names = LEAF_NAMES[variant]
    inputs = dict(zip(names, op_args(case)[: len(names)]))
    inputs.update(cu_seqlens=case.cu, dO=dO, initial_state=state0, d_final_state=d_final)
    attrs = dict(overwrite_initial_state=True, **kw)
    out_names = list(names) + ["initial_state"]
    if variant in NO_BETA_VARIANTS:
        inputs.update(a=case.gates["A"], dt_bias=case.gates["dt_bias"])
        out_names = list(names) + ["a", "initial_state", "dt_bias"]
    else:
        attrs["scale"] = scale
    if variant in HOUSEHOLDER_VARIANTS:
        attrs["num_householder"] = case.n
    graph = cudnn.pygraph()
    ports = {name: graph.tensor(list(t.shape), data_type=CUDNN_DTYPE[t.dtype], name=name) for name, t in inputs.items()}
    outs = getattr(graph, f"{variant}_bwd")(**ports, **attrs, name="bwd")
    out_ports = dict(zip(out_names, outs))
    extra = {name: torch.empty_like(inputs[name]) for name in out_names if name not in grads}
    for name, port in out_ports.items():
        port.set_output(True).set_data_type(CUDNN_DTYPE[(grads[name] if name in grads else extra[name]).dtype])
    build_and_pin(graph, f"{variant}_frost")
    d_state = d_final.clone()
    got = {name: torch.empty_like(grads[name]) for name in names}
    got.update(extra)
    pack = {ports[name]: t for name, t in inputs.items()}
    pack[ports["d_final_state"]] = d_state
    pack.update({out_ports[name]: got[name] for name in out_names if name != "initial_state"})
    pack[out_ports["initial_state"]] = d_state
    graph.execute(pack, torch.empty(max(graph.get_workspace_size(), 1), dtype=torch.uint8, device="cuda"))
    torch.cuda.synchronize()
    for name in names:
        assert_bitwise(f"d{name}[{variant}, {shape}]", got[name], grads[name])
    assert_bitwise(f"d_initial_state[{variant}, {shape}]", d_state, grads["initial_state"])


@pytest.mark.L0
@pytest.mark.parametrize("index_dtype", [torch.int32, torch.int64], ids=["int32", "int64"])
@pytest.mark.parametrize("padded,head_padded", [(False, False), (True, False), (True, True)], ids=["dense", "row_pad", "head_v_pad"])
@pytest.mark.parametrize("shape", ["1x4096_h4", "8x2048_h16_invariant"])
@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_state_indices_fwd_bitwise(backend, variant, shape, padded, head_padded, index_dtype):
    """``state_indices`` reads and writes the caller's pool through permuted, sparse rows: output and final states bitwise
    the packed run's (the pool implies ``overwrite_initial_state``; the dense batch runs under ``batch_invariant``), rows
    outside the table untouched, the pool intermediates back as ``final_state``; a padded row stride reads and writes the
    same rows."""
    case = long_case(variant, [4096], H=4) if shape == "1x4096_h4" else make_case(variant, torch.bfloat16, B=8, T=2048, H=16, lo=0.99)
    packed = random_state(case)
    kw = {"batch_invariant": True} if shape == "8x2048_h16_invariant" else {}
    o_ref, fs_ref = run_fwd(backend, case, initial_state=packed.clone(), output_final_state=True, **kw)
    pool, indices, spare = state_pool(case, packed, padded=padded, head_padded=head_padded, index_dtype=index_dtype)
    o, fs = run_fwd(backend, case, initial_state=pool, state_indices=indices, output_final_state=True)
    assert fs is pool
    assert_bitwise(f"o[{variant}, {shape}]", o, o_ref)
    assert_bitwise(f"final_state[{variant}, {shape}]", pool[indices.long()], fs_ref)
    assert (pool[spare] == 3.14159).all()


@pytest.mark.L0
@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_state_indices_dtype_cache_separation(backend, variant):
    """int32 and int64 ``state_indices`` inside one process: each call reads and writes the rows its own table names."""
    case = long_case(variant, [4096], H=4)
    packed = random_state(case)
    o_ref, fs_ref = run_fwd(backend, case, initial_state=packed.clone(), output_final_state=True)
    for index_dtype in (torch.int32, torch.int64):
        pool, indices, _ = state_pool(case, packed, index_dtype=index_dtype)
        o, _ = run_fwd(backend, case, initial_state=pool, state_indices=indices, output_final_state=True)
        assert_bitwise(f"o[{variant}, {index_dtype}]", o, o_ref)
        assert_bitwise(f"final_state[{variant}, {index_dtype}]", pool[indices.long()], fs_ref)


@pytest.mark.L0
@pytest.mark.parametrize("rows", ["io", "fp32"])
@pytest.mark.parametrize("after_block", [False, True], ids=["pre_state", "after_block"])
@pytest.mark.parametrize("shape", ["1x4096_h4", "8x2048_h16_invariant"])
@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_state_indices_with_checkpoints(backend, variant, shape, after_block, rows):
    """A state pool together with checkpoints: the rows follow ``cu_seqlens`` and the pool only the state read and write,
    so output, pool rows and the checkpoint series are bitwise the packed run's, in both conventions and both row dtypes."""
    case = long_case(variant, [4096], H=4) if shape == "1x4096_h4" else make_case(variant, torch.bfloat16, B=8, T=2048, H=16, lo=0.99)
    packed = random_state(case)
    checkpoint = 2 * CHUNK[variant]
    kw = dict(output_final_state=True, checkpoint_every_n_tokens=checkpoint, checkpoint_after_block=after_block)
    if rows == "fp32":
        kw["checkpoint_dtype"] = torch.float32
    if shape == "8x2048_h16_invariant":
        kw["batch_invariant"] = True
    o_ref, fs_ref, series_ref = run_fwd(backend, case, initial_state=packed.clone(), **kw)
    pool, indices, spare = state_pool(case, packed)
    kw.pop("batch_invariant", None)
    o, fs, series = run_fwd(backend, case, initial_state=pool, state_indices=indices, **kw)
    assert fs is pool
    valid = sum(
        (length * case.n) // checkpoint if after_block else ((length * case.n - 1) // checkpoint + 1 if length else 0) for length in case.cu.diff().tolist()
    )
    assert_bitwise("o", o, o_ref)
    assert_bitwise("final_state", pool[indices.long()], fs_ref)
    assert_bitwise("state_checkpoints", series[:valid], series_ref[:valid])
    assert (pool[spare] == 3.14159).all()


@pytest.mark.L0
@pytest.mark.parametrize("padded", [False, True])
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_state_indices_distinct_pool_graph_bitwise(backend, padded):
    """A GDN graph binding ``state_indices`` with a distinct final-state pool: output and final states bitwise the packed
    run, the final states at the table's rows of the output pool, the input pool untouched."""
    case = make_case("gdn", torch.bfloat16, B=8, T=2048, H=16, lo=0.99)
    packed = random_state(case)
    o_ref, fs_ref = run_fwd(backend, case, initial_state=packed.clone(), output_final_state=True)
    pool, indices, spare = state_pool(case, packed, padded=padded)
    pool_before = pool.clone()
    final_pool = torch.full_like(pool, -2.5)
    names = LEAF_NAMES["gdn"]
    inputs = dict(zip(names, op_args(case)[: len(names)]))
    inputs.update(cu_seqlens=case.cu, initial_state=pool, state_indices=indices)
    graph = cudnn.pygraph()
    ports = {name: graph.tensor(list(t.shape), stride=list(t.stride()), data_type=CUDNN_DTYPE[t.dtype], name=name) for name, t in inputs.items()}
    o_port, fs_port, _, _ = graph.gdn(**ports, scale=1.0 / math.sqrt(case.K), output_final_state=True, name="gdn")
    o = torch.empty_like(o_ref)
    o_port.set_output(True).set_data_type(CUDNN_DTYPE[o.dtype])
    fs_port.set_output(True).set_data_type(CUDNN_DTYPE[final_pool.dtype])
    build_and_pin(graph, "gdn_frost")
    pack = {ports[name]: t for name, t in inputs.items()}
    pack[o_port] = o
    pack[fs_port] = final_pool
    graph.execute(pack, torch.empty(max(graph.get_workspace_size(), 1), dtype=torch.uint8, device="cuda"))
    torch.cuda.synchronize()
    assert_bitwise("o[gdn, pool]", o, o_ref)
    assert_bitwise("final_state[gdn, pool]", final_pool[indices.long()], fs_ref)
    assert torch.equal(pool, pool_before)
    assert (final_pool[spare] == -2.5).all()


@pytest.mark.L0
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_state_indices_rejects_unsupported(backend):
    """Every unsupported combination raises instead of handing back a state the caller would misread."""
    case = make_case("gdn", torch.bfloat16, seq_lens=[64, 128])
    indices = torch.tensor([1, 0], device="cuda", dtype=torch.int32)
    pool = torch.zeros(4, case.HO, case.V, case.K, device="cuda", dtype=torch.float32)
    kw = dict(output_final_state=True)
    with pytest.raises(ValueError, match="initial_state is required"):
        run_fwd(backend, case, state_indices=indices, **kw)
    with pytest.raises(TypeError):
        run_fwd(backend, case, initial_state=pool, state_indices=indices.float(), **kw)
    with pytest.raises(ValueError, match="state_indices must be"):
        run_fwd(backend, case, initial_state=pool, state_indices=indices[:1], **kw)
    with pytest.raises(ValueError, match="unit K stride"):
        run_fwd(backend, case, initial_state=pool.transpose(2, 3), state_indices=indices, **kw)


@pytest.mark.L0
@pytest.mark.parametrize("shape", ["varlen_zero_length", "dense_2048"])
@pytest.mark.parametrize("variant", SUMMARY_VARIANTS)
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_summary_graph_mixed_state_dtypes(backend, variant, shape):
    """A summary graph may bind ``final_state`` and ``transition`` in different dtypes: every store converts the fp32 state to
    its own output's dtype, so each output equals the fp32 op's output rounded to that dtype, bitwise.  The varlen case
    carries a zero-length sequence (the identity fill of an empty sequence); the dense case is one 2048-token sequence."""
    if shape == "dense_2048":
        case = soften(make_case(variant, torch.bfloat16, T=2048, lo=0.99))
    else:
        case = make_case(variant, torch.bfloat16, seq_lens=[100, 0, 156], lo=0.99)
    h_op, m_op = run_summary(case)
    args = op_args(case)[1:]
    if variant == "gdn2":
        k, v, g, beta, w, cu = args
        inputs = dict(k=k, v=v, g=g, beta=beta, w=w, cu_seqlens=cu)
    else:
        k, v, g, beta, cu = args[:5]
        inputs = dict(k=k, v=v, g=g, beta=beta, cu_seqlens=cu)
    for fs_dtype, transition_dtype in ((torch.float32, torch.bfloat16), (torch.bfloat16, torch.float32)):
        graph = cudnn.pygraph()
        ports = {name: graph.tensor(list(t.shape), data_type=CUDNN_DTYPE[t.dtype], name=name) for name, t in inputs.items()}
        attrs = dict(output_transition=True)
        if variant in HOUSEHOLDER_VARIANTS:
            attrs["num_householder"] = case.n
        fs_t, transition_t, *_ = getattr(graph, f"{variant}_summary")(**ports, **attrs, name="summary")
        fs_t.set_output(True).set_data_type(CUDNN_DTYPE[fs_dtype])
        transition_t.set_output(True).set_data_type(CUDNN_DTYPE[transition_dtype])
        build_and_pin(graph, f"{variant}_summary_frost")
        final_state = torch.empty(h_op.shape, dtype=fs_dtype, device="cuda")
        transition = torch.empty(m_op.shape, dtype=transition_dtype, device="cuda")
        pack = {ports[name]: tensor for name, tensor in inputs.items()}
        pack[fs_t] = final_state
        pack[transition_t] = transition
        graph.execute(pack, torch.empty(max(graph.get_workspace_size(), 1), dtype=torch.uint8, device="cuda"))
        torch.cuda.synchronize()
        assert torch.equal(final_state, h_op.to(fs_dtype)), f"final_state in {fs_dtype} differs from the fp32 op rounded"
        assert torch.equal(transition, m_op.to(transition_dtype)), f"transition in {transition_dtype} differs from the fp32 op rounded"


@pytest.mark.L0
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_state_indices_graph_declines_wrong_table_shape(backend):
    """A hand-built graph whose ``state_indices`` tensor is not ``[num_seqs]`` is declined before any plan builds: the
    table addresses one pool row per sequence, and the graph path checks the declared shape like the op path does."""
    case = make_case("gdn", torch.bfloat16, seq_lens=[64, 128], lo=0.99)
    pool = random_state(case.clone(N=4), seed=SEED + 3)
    names = LEAF_NAMES["gdn"]
    inputs = dict(zip(names, op_args(case)[: len(names)]))
    inputs.update(cu_seqlens=case.cu, initial_state=pool)
    for bad in (torch.zeros(case.N + 1, dtype=torch.int32, device="cuda"), torch.zeros(case.N, 1, dtype=torch.int32, device="cuda")):
        graph = cudnn.pygraph()
        ports = {name: graph.tensor(list(t.shape), stride=list(t.stride()), data_type=CUDNN_DTYPE[t.dtype], name=name) for name, t in inputs.items()}
        ports["state_indices"] = graph.tensor(list(bad.shape), stride=list(bad.stride()), data_type=CUDNN_DTYPE[bad.dtype], name="state_indices")
        o_port, fs_port, _, _ = graph.gdn(**ports, scale=1.0 / math.sqrt(case.K), output_final_state=True, name="gdn")
        o_port.set_output(True).set_data_type(CUDNN_DTYPE[torch.bfloat16])
        fs_port.set_output(True).set_data_type(CUDNN_DTYPE[torch.float32])
        graph.validate()
        graph.build_operation_graph()
        with pytest.raises(cudnn.cudnnGraphNotSupportedError):
            graph.create_execution_plans([cudnn.heur_mode.A])
            plan_names = [graph.get_plan_name_at_index(i) for i in range(len(graph.plans))]
            if "gdn_frost" in plan_names:
                graph.select_plan(plan_names.index("gdn_frost"))
            graph.check_support()


@pytest.mark.L0
@pytest.mark.parametrize("node", ["bwd", "summary_bwd"])
@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_bwd_graph_declines_do_dtype_other_than_io(backend, variant, node):
    """A hand-built backward or summary-backward graph gets the FROST plan with ``dO`` declared at the io dtype, as the
    ops declare it, and no FROST plan with ``dO`` at the other half dtype."""
    case = make_case(variant, torch.bfloat16, T=256, lo=0.99)
    leaves = dict(zip(LEAF_NAMES[variant], op_args(case)))
    if node == "summary_bwd":
        leaves = {name: leaves[name] for name in ("q", "k", "g", "beta") if name in leaves}
    inputs = dict(leaves, cu_seqlens=case.cu, dO=summary_bwd_inputs(case)[0])
    attrs = {"output_transition": True} if node == "summary_bwd" else {}
    if variant in NO_BETA_VARIANTS:
        inputs.update(a=case.gates["A"], dt_bias=case.gates["dt_bias"])
    else:
        attrs["scale"] = 1.0 / math.sqrt(case.K)
    if variant in HOUSEHOLDER_VARIANTS:
        attrs["num_householder"] = case.n
    out_dtypes = [torch.float32] * 2 if node == "summary_bwd" else [t.dtype for t in leaves.values()]
    plan_name = f"{variant}_summary_frost" if node == "summary_bwd" else f"{variant}_frost"

    def plans(do_dtype):
        graph = cudnn.pygraph()
        ports = {name: graph.tensor(list(t.shape), data_type=CUDNN_DTYPE[do_dtype if name == "dO" else t.dtype], name=name) for name, t in inputs.items()}
        outs = getattr(graph, f"{variant}_{node}")(**ports, **attrs, name=node)
        for port, dtype in zip(outs, out_dtypes):
            port.set_output(True).set_data_type(CUDNN_DTYPE[dtype])
        graph.validate()
        graph.build_operation_graph()
        try:
            graph.create_execution_plans([cudnn.heur_mode.A])
        except cudnn.cudnnGraphNotSupportedError:
            return []
        return [graph.get_plan_name_at_index(i) for i in range(len(graph.plans))]

    if plan_name not in plans(torch.bfloat16):
        pytest.skip(f"no {plan_name} plan for this graph")
    assert plan_name not in plans(torch.float16), f"{plan_name} serves a bf16 graph whose dO is fp16"
