# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Linear-attention ops: gate modes, the gate domain, the beta guard, steep per-channel decay and the fp32 projection residual."""

from __future__ import annotations

import math

import pytest

torch = pytest.importorskip("torch")
cudnn = pytest.importorskip("cudnn")

import torch.nn.functional as F  # noqa: E402
from .la_common import (  # noqa: E402
    ABSENT_ARMS,
    ABSENT_PARAMS,
    BETA_GUARD_VARIANTS,
    BETA_VARIANTS,
    BWD_TOL,
    CHUNK,
    CUDNN_DTYPE,
    DTYPE_IDS,
    FP8_STATE_DTYPES,
    FWD_TOL,
    HEAD_DIMS,
    H_TOL,
    LEAF_NAMES,
    LONG_T,
    M_TOL,
    OP_NAMES,
    SCALAR_BETA_VARIANTS,
    SCALAR_GATE_VARIANTS,
    SEED,
    STATE_DTYPES,
    STATE_TOL,
    STEEP_VARIANTS,
    SUMMARY_OPS,
    VARIANTS,
    assert_bitwise,
    assert_bwd_parity,
    assert_fwd_parity,
    assert_rms_close,
    assert_state_close,
    build_and_pin,
    case_tensors,
    gate_mode_case,
    l2norm_ref,
    long_grads,
    long_reference_grads,
    make_case,
    op_args,
    op_tail,
    oracle_m,
    pinned_op,
    random_state,
    reference,
    run_fwd,
    run_summary,
    run_summary_bwd,
    set_seed,
    state_pool,
    steep_gate,
    thd_tensors,
    to_thd,
    waive_declined,
    waive_engine_less,
    waive_unsupported,
)
from .reference_gdn import rms_ratio  # noqa: E402
from .reference_gdn2 import beta_guard_reference  # noqa: E402

pytestmark = [
    pytest.mark.L0,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA"),
]


# ---------------------------------------------------------------------------
# Raw-logit gate modes (safe gate, in-kernel Beta sigmoid)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("variant", VARIANTS)
def test_safe_gate_forward_parity(backend, variant):
    """Raw logits with a_log = 0 / dt_bias = 0 match the post-activation path
    fed the host-side transform (``lb * sigmoid(g)``, or ``-softplus(g)`` for
    GDN's scalar gate)."""
    lb = -5.0
    raw_case, raw_kw, _ = gate_mode_case(make_case(variant, torch.bfloat16, T=256), "safe")
    graw = raw_case.gates["g"]
    kw = dict(output_final_state=True, use_qk_l2norm_in_kernel=True)
    raw_kw.update(kw)
    if variant in SCALAR_BETA_VARIANTS:
        braw = torch.randn_like(raw_case.gates["beta"].float()).to(raw_case.dtype)
        raw_case = raw_case.clone(gates=dict(raw_case.gates, beta=braw))
        raw_kw["use_beta_sigmoid_in_kernel"] = True
        eff_beta = braw.float().sigmoid()
    else:
        eff_beta = raw_case.gates["beta"]
    g_eff = -F.softplus(graw) if variant in SCALAR_GATE_VARIANTS else lb * torch.sigmoid(graw)
    eff_case = raw_case.clone(gates=dict(raw_case.gates, g=g_eff, beta=eff_beta))
    o_raw, fs_raw = run_fwd(backend, raw_case, **raw_kw)
    o_eff, fs_eff = run_fwd(backend, eff_case, **kw)
    assert_rms_close("o", o_raw, o_eff.double(), 2e-2)
    assert rms_ratio(fs_raw, fs_eff) < 2e-2


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("variant", VARIANTS)
def test_safe_gate_head_switch_same_process(backend, variant):
    """Head counts are runtime values of one compiled host, so the second head configuration of a process reuses the host
    the first one compiled; the per-head safe-gate parameters (a_log, dt_bias) ride along as placeholders of every
    launcher.  Five configurations in one process through 256-token and 4096-token forwards, the standalone summary and the
    backward, with explicit parameters and then with a_log absent, each forward against the fp64 reference."""
    configs = ((2, 2, 2), (4, 1, 1), (3, 3, 3), (1, 2, 2), (2, 2, 4))
    for i, (H, HK, HV) in enumerate(configs):
        for T in ((256, LONG_T) if i < 2 else (256,)):
            case, kw, oracle = gate_mode_case(make_case(variant, torch.bfloat16, T=T, H=H, HK=HK, HV=HV), "safe", params="random", seed=SEED + 31 + i)
            o, fs = run_fwd(backend, case, output_final_state=True, **kw)
            o_ref, fs_ref = reference(case, **oracle)
            assert_rms_close(f"o[{H}/{HK}/{HV}, T={T}]", o, o_ref, FWD_TOL[case.dtype])
            assert_rms_close(f"final_state[{H}/{HK}/{HV}, T={T}]", fs, fs_ref, STATE_TOL[case.dtype])
        h_buf, m_buf = run_summary(case, **kw)
        assert torch.isfinite(h_buf).all() and torch.isfinite(m_buf).all(), f"summary[{H}/{HK}/{HV}]"
        o_abs, _ = run_fwd(backend, case, output_final_state=True, **dict(kw, a_log=None))
        assert torch.isfinite(o_abs).all(), f"absent a_log [{H}/{HK}/{HV}]"
        args = thd_tensors(case)
        for t in args[:3]:
            t.requires_grad_(True)
        with waive_unsupported(backend, variant):
            o, _ = pinned_op(backend, variant)(*args, *op_tail(case), **kw)
            o.sum().backward()
        for name, leaf in zip(("dq", "dk", "dv"), args[:3]):
            assert leaf.grad is not None and bool(torch.isfinite(leaf.grad).all()), f"{name}[{H}/{HK}/{HV}]"


@pytest.mark.parametrize("variant", BETA_VARIANTS)
def test_allow_neg_eigval_parity(backend, variant):
    """The fused ``2 * sigmoid(beta)`` matches the same activation fed
    post-hoc, forward and backward. beta in (0, 2) is the regime where
    ``I - beta k k^T`` can reach negative eigenvalues."""
    case = make_case(variant, torch.bfloat16, T=128)
    logits = torch.randn_like(case.gates["beta"].float())
    activated = 2.0 * logits.to(case.dtype).float().sigmoid()
    eff_beta = activated.to(case.dtype) if variant == "gdn2" else activated
    kw = dict(output_final_state=True, use_qk_l2norm_in_kernel=True)
    raw_case = case.clone(gates=dict(case.gates, beta=logits.to(case.dtype)))
    eff_case = case.clone(gates=dict(case.gates, beta=eff_beta))
    o_raw, fs_raw = run_fwd(backend, raw_case, use_beta_sigmoid_in_kernel=True, allow_neg_eigval=True, **kw)
    o_eff, fs_eff = run_fwd(backend, eff_case, **kw)
    assert_rms_close("o", o_raw, o_eff.double(), 2e-2)
    assert rms_ratio(fs_raw, fs_eff) < 2e-2


@pytest.mark.parametrize("variant", BETA_VARIANTS)
def test_beta_two_parity(backend, variant):
    """Raw beta in (0, 2) without the fused sigmoid, the regime where ``I - beta k k^T`` reaches negative
    eigenvalues; forward and backward against the reference."""
    case = make_case(variant, torch.bfloat16, T=128)
    beta = case.gates["beta"]
    case = case.clone(gates=dict(case.gates, beta=(torch.rand_like(beta.float()) * 1.95).to(beta.dtype)))
    assert_fwd_parity(backend, case)
    assert_bwd_parity(backend, case)


@pytest.mark.parametrize("variant", BETA_VARIANTS)
def test_allow_neg_eigval_requires_beta_sigmoid(backend, variant):
    """The 2x rides on the fused sigmoid; without it the op declines."""
    case = make_case(variant, torch.bfloat16, T=64)
    with pytest.raises(ValueError, match="allow_neg_eigval requires use_beta_sigmoid_in_kernel"):
        run_fwd(backend, case, allow_neg_eigval=True)


@pytest.mark.parametrize(
    "K,gate_dtype",
    [(128, torch.float32), (128, torch.bfloat16), (128, torch.float16), (64, torch.float32)],
    ids=["128-fp32", "128-bf16", "128-fp16", "64-fp32"],
)
@pytest.mark.parametrize("variant", VARIANTS)
def test_safe_gate_backward(backend, variant, K, gate_dtype):
    """dG comes back in raw-logit space and the parameter gradients satisfy
    their identities over dG (d_dt_bias = sum dg_raw; d_a_log = sum dg_raw *
    (g + dt_bias) per channel, or sum dg_raw * softplus(y) / sigmoid(y) for
    GDN's scalar gate)."""
    case, kw, _ = gate_mode_case(make_case(variant, torch.bfloat16, T=128, K=K), "safe", params="random", seed=SEED + 9)
    a_leaf, dt_leaf = kw["a_log"].requires_grad_(True), kw["dt_bias"].requires_grad_(True)
    raw_gates = dict(case.gates, g=case.gates["g"].to(gate_dtype))
    kw["use_qk_l2norm_in_kernel"] = True
    if variant in SCALAR_BETA_VARIANTS:
        raw_gates["beta"] = torch.randn_like(case.gates["beta"].float()).to(case.dtype)
        kw["use_beta_sigmoid_in_kernel"] = True
    raw_case = case.clone(gates=raw_gates)
    g_leaf = to_thd(raw_gates["g"]).detach().clone().requires_grad_(True)
    beta_leaf = to_thd(raw_gates["beta"]).detach().clone().requires_grad_(True)
    args = thd_tensors(raw_case)
    args[0].requires_grad_(True)
    args[3], args[4] = g_leaf, beta_leaf
    with waive_unsupported(backend, variant):
        o, _ = pinned_op(backend, variant)(*args, *op_tail(case), **kw)
        o.sum().backward()
    assert g_leaf.grad.dtype == gate_dtype, f"dG is {g_leaf.grad.dtype}, gate is {gate_dtype}"
    dg_raw = g_leaf.grad.double()
    ddt_id = dg_raw.sum(0)
    if variant in SCALAR_GATE_VARIANTS:
        y = g_leaf.detach().double() + dt_leaf.detach().double()[None]
        da_id = (dg_raw * (F.softplus(y) / torch.sigmoid(y))).sum(0)
    else:
        da_id = (dg_raw * (g_leaf.detach().double() + dt_leaf.detach().double()[None])).sum(dim=(0, 2))
    # the identities are evaluated over the returned dG, so they hold to the gate dtype's precision
    ident_tol = 1e-4 if gate_dtype == torch.float32 else 5e-2
    for name, got, ident in (("d_dt_bias", dt_leaf.grad.double(), ddt_id), ("d_a_log", a_leaf.grad.double(), da_id)):
        scale = max(ident.abs().max().item(), 1e-6)
        assert (got - ident).abs().max().item() / scale < ident_tol, name
    for name, leaf in (("dq", args[0]), ("dbeta", beta_leaf)):
        assert leaf.grad is not None and bool(torch.isfinite(leaf.grad).all()), name


@pytest.mark.parametrize("param_dtype", [torch.bfloat16, torch.float16], ids=DTYPE_IDS.get)
@pytest.mark.parametrize("variant", VARIANTS)
def test_safe_gate_param_16bit(backend, variant, param_dtype):
    """16-bit a_log/dt_bias match their exact fp32 twins bitwise."""
    raw_case, kw, _ = gate_mode_case(make_case(variant, torch.bfloat16, T=256), "safe", params="random", seed=SEED + 12)
    a16, dt16 = kw["a_log"].to(param_dtype), kw["dt_bias"].to(param_dtype)
    o16, fs16 = run_fwd(backend, raw_case, **dict(kw, a_log=a16, dt_bias=dt16, output_final_state=True))
    o32, fs32 = run_fwd(backend, raw_case, **dict(kw, a_log=a16.float(), dt_bias=dt16.float(), output_final_state=True))
    assert_bitwise("o", o16, o32)
    assert_bitwise("final_state", fs16, fs32)


@pytest.mark.parametrize("K,param_dtype", [(128, torch.bfloat16), (128, torch.float16), (64, torch.bfloat16)], ids=["128-bf16", "128-fp16", "64-bf16"])
@pytest.mark.parametrize("variant", VARIANTS)
def test_safe_gate_backward_param_16bit(backend, variant, K, param_dtype):
    """d_a_log/d_dt_bias come back in the parameter dtype and satisfy the dG
    identities to that dtype's precision."""
    case, kw, _ = gate_mode_case(make_case(variant, torch.bfloat16, T=128, K=K), "safe", params="random", seed=SEED + 9)
    a_leaf = kw["a_log"].to(param_dtype).requires_grad_(True)
    dt_leaf = kw["dt_bias"].to(param_dtype).requires_grad_(True)
    kw.update(a_log=a_leaf, dt_bias=dt_leaf, use_qk_l2norm_in_kernel=True)
    g_leaf = to_thd(case.gates["g"]).detach().clone().requires_grad_(True)
    args = thd_tensors(case)
    args[0].requires_grad_(True)
    args[3] = g_leaf
    with waive_unsupported(backend, variant):
        o, _ = pinned_op(backend, variant)(*args, *op_tail(case), **kw)
        o.sum().backward()
    assert a_leaf.grad.dtype == param_dtype, f"d_a_log is {a_leaf.grad.dtype}, a_log is {param_dtype}"
    assert dt_leaf.grad.dtype == param_dtype, f"d_dt_bias is {dt_leaf.grad.dtype}, dt_bias is {param_dtype}"
    dg_raw = g_leaf.grad.double()
    ddt_id = dg_raw.sum(0)
    if variant in SCALAR_GATE_VARIANTS:
        y = g_leaf.detach().double() + dt_leaf.detach().double()[None]
        da_id = (dg_raw * (F.softplus(y) / torch.sigmoid(y))).sum(0)
    else:
        da_id = (dg_raw * (g_leaf.detach().double() + dt_leaf.detach().double()[None])).sum(dim=(0, 2))
    for name, got, ident in (("d_dt_bias", dt_leaf.grad.double(), ddt_id), ("d_a_log", a_leaf.grad.double(), da_id)):
        scale = max(ident.abs().max().item(), 1e-6)
        assert (got - ident).abs().max().item() / scale < 5e-2, name


@pytest.mark.parametrize("arm", ABSENT_ARMS)
@pytest.mark.parametrize("T", [256, LONG_T])
@pytest.mark.parametrize("variant", VARIANTS)
def test_safe_gate_absent_params_fwd_bitwise(backend, variant, T, arm):
    """An absent a_log is unit amplitude and an absent dt_bias is zero bias; o
    and final_state are bitwise the explicit-zero-tensor run (LONG_T also
    drives the long-sequence path, whose plan key carries the params)."""
    raw_case, kw_ref, _ = gate_mode_case(make_case(variant, torch.bfloat16, T=T), "safe", params="random", arm=arm, seed=SEED + 21)
    kw_abs = dict(kw_ref, **{name: None for name in ABSENT_PARAMS[arm]})
    o_ref, fs_ref = run_fwd(backend, raw_case, output_final_state=True, **kw_ref)
    o_abs, fs_abs = run_fwd(backend, raw_case, output_final_state=True, **kw_abs)
    assert_bitwise("o", o_abs, o_ref)
    assert_bitwise("final_state", fs_abs, fs_ref)


@pytest.mark.parametrize("arm", ABSENT_ARMS)
@pytest.mark.parametrize("variant", VARIANTS)
def test_safe_gate_absent_params_checkpoints_bitwise(backend, variant, arm):
    """The per-chunk state_checkpoints series of the absent-parameter run is
    bitwise the explicit-zero-tensor run."""
    ckpt = CHUNK[variant] * 2
    case, kw_ref, _ = gate_mode_case(make_case(variant, torch.bfloat16, T=4 * ckpt), "safe", params="random", arm=arm, seed=SEED + 23)
    kw_abs = dict(kw_ref, **{name: None for name in ABSENT_PARAMS[arm]})
    kw = dict(output_final_state=True, checkpoint_every_n_tokens=ckpt * case.n)
    o_ref, fs_ref, ck_ref = run_fwd(backend, case, **kw, **kw_ref)
    o_abs, fs_abs, ck_abs = run_fwd(backend, case, **kw, **kw_abs)
    valid = case.N * ((case.T - 1) // ckpt + 1)
    assert_bitwise("o", o_abs, o_ref)
    assert_bitwise("final_state", fs_abs, fs_ref)
    assert_bitwise("state_checkpoints", ck_abs[:valid], ck_ref[:valid])


@pytest.mark.parametrize("K,arm", [(128, arm) for arm in ABSENT_ARMS] + [(64, "no_params")])
@pytest.mark.parametrize("variant", VARIANTS)
def test_safe_gate_absent_params_bwd_bitwise(backend, variant, K, arm):
    """Every gradient of the absent-parameter run, the initial-state gradient
    included, is bitwise the explicit-zero-tensor run; the absent parameter has
    no leaf, so autograd has nothing to return for it (its zero twin does get a
    finite grad)."""
    case, kw_ref, _ = gate_mode_case(make_case(variant, torch.bfloat16, T=128, K=K), "safe", params="random", arm=arm, seed=SEED + 22)
    kw_abs = dict(kw_ref, **{name: None for name in ABSENT_PARAMS[arm]})
    dO = torch.randn(case.T, case.HO, case.V, device="cuda", dtype=case.dtype)
    state0 = torch.randn(case.N, case.HO, case.V, case.K, device="cuda")
    d_final = torch.randn_like(state0)

    def run(kw):
        tensors = case_tensors(case)
        leaves = {name: to_thd(t).detach().clone().requires_grad_(True) for name, t in tensors.items()}
        leaves["initial_state"] = state0.detach().clone().requires_grad_(True)
        params = {name: (None if kw[name] is None else kw[name].detach().clone().requires_grad_(True)) for name in ("a_log", "dt_bias")}
        with waive_unsupported(backend, variant):
            o, fs = pinned_op(backend, variant)(
                *[leaves[n] for n in tensors],
                *op_tail(case),
                initial_state=leaves["initial_state"],
                output_final_state=True,
                use_qk_l2norm_in_kernel=True,
                **dict(kw, **params),
            )
            torch.autograd.backward([o, fs], [dO, d_final])
        return o, leaves, params

    o_ref, leaves_ref, params_ref = run(kw_ref)
    o_abs, leaves_abs, params_abs = run(kw_abs)
    assert_bitwise("o", o_abs, o_ref)
    for name in leaves_ref:
        assert_bitwise("d" + name, leaves_abs[name].grad, leaves_ref[name].grad)
    for name in ("a_log", "dt_bias"):
        assert params_ref[name].grad is not None and bool(torch.isfinite(params_ref[name].grad).all()), name
        if params_abs[name] is not None:
            assert_bitwise("d_" + name, params_abs[name].grad, params_ref[name].grad)


@pytest.mark.parametrize("arm", ABSENT_ARMS)
@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_safe_gate_absent_params_bwd_op_outputs(backend, variant, arm):
    """The raw bwd op returns an EMPTY d_a_log / d_dt_bias for an absent
    parameter, and register_fake declares the same shapes and dtypes."""
    from torch._subclasses.fake_tensor import FakeTensorMode

    case, kw, _ = gate_mode_case(make_case(variant, torch.bfloat16, T=128), "safe", params="random", arm=arm, seed=SEED + 24)
    kw.update({name: None for name in ABSENT_PARAMS[arm]})
    dO = torch.randn(case.T, case.HO, case.V, device="cuda", dtype=case.dtype)
    args = [dO, *thd_tensors(case), *op_tail(case), float(case.K**-0.5)]
    bwd = getattr(torch.ops.cudnn, OP_NAMES[variant] + "_bwd")
    with waive_declined(f"{variant} safe_gate {arm}"):
        eager = bwd(*args, **kw)
        with FakeTensorMode(allow_non_fake_inputs=True):
            meta = bwd(*args, **kw)
    d_a_log, d_dt_bias = eager[-2], eager[-1]
    assert (d_a_log.numel() == 0) == (kw["a_log"] is None), "d_a_log must be empty iff a_log is absent"
    assert (d_dt_bias.numel() == 0) == (kw["dt_bias"] is None), "d_dt_bias must be empty iff dt_bias is absent"
    pairs = enumerate(zip(eager, meta))
    got = [(i, e.dtype, tuple(e.shape), m.dtype, tuple(m.shape)) for i, (e, m) in pairs if e.dtype != m.dtype or tuple(e.shape) != tuple(m.shape)]
    assert not got, f"meta/eager mismatch at output indices {got}"


# ---------------------------------------------------------------------------
# Gate domain (alpha in (0, 1] versus ln(alpha))
# ---------------------------------------------------------------------------


def gate_domain_pair(case, gate_dtype):
    """(log arm, linear arm) of a case: alpha = exp(g) rounded to the gate
    dtype for the linear arm, and ln(alpha) at the same dtype for the log
    arm, so both arms see the same rounded alpha."""
    alpha = case.gates["g"].float().exp().to(gate_dtype)
    g_log = alpha.float().log().to(gate_dtype)
    return case.clone(gates=dict(case.gates, g=g_log)), case.clone(gates=dict(case.gates, g=alpha))


@pytest.mark.parametrize(
    "varlen,gate_dtype",
    [(False, torch.float32), (False, torch.bfloat16), (False, torch.float16), (True, torch.float32)],
    ids=["dense-fp32", "dense-bf16", "dense-fp16", "varlen-fp32"],
)
@pytest.mark.parametrize("variant", BETA_VARIANTS)
def test_gate_domain_linear_forward_parity(backend, variant, gate_dtype, varlen):
    """gate_domain="linear" fed alpha matches the log path fed ln(alpha) in o
    and final_state (the two paths round the log2 decay differently)."""
    case = make_case(variant, torch.bfloat16, seq_lens=[96, 32, 127, 1]) if varlen else make_case(variant, torch.bfloat16, T=256)
    log_case, lin_case = gate_domain_pair(case, gate_dtype)
    kw = dict(output_final_state=True, use_qk_l2norm_in_kernel=True)
    o_log, fs_log = run_fwd(backend, log_case, **kw)
    o_lin, fs_lin = run_fwd(backend, lin_case, gate_domain="linear", **kw)
    assert_rms_close("o", o_lin, o_log.double(), 2e-2)
    assert rms_ratio(fs_lin, fs_log) < 2e-2


@pytest.mark.parametrize("K,gate_dtype", [(128, torch.float32), (128, torch.bfloat16), (64, torch.float32)], ids=["128-fp32", "128-bf16", "64-fp32"])
@pytest.mark.parametrize("variant", BETA_VARIANTS)
def test_gate_domain_linear_backward(backend, variant, K, gate_dtype):
    """Under gate_domain="linear" dG is the gradient with respect to alpha,
    dG_log / (alpha + 1e-10), in the gate dtype; the other input gradients
    and d_initial_state match the log arm."""
    case = make_case(variant, torch.bfloat16, T=128, K=K)
    log_case, lin_case = gate_domain_pair(case, gate_dtype)
    set_seed(SEED + 9)
    dO = torch.randn(case.T, case.HO, case.V, device="cuda", dtype=case.dtype)
    state0 = torch.randn(case.N, case.HO, case.V, case.K, device="cuda", dtype=torch.float32) * 0.05
    names = LEAF_NAMES[variant]
    grads = {}
    for arm, arm_case, arm_kw in (("log", log_case, {}), ("linear", lin_case, dict(gate_domain="linear"))):
        leaves = [t.requires_grad_(True) for t in thd_tensors(arm_case)]
        s0 = state0.detach().clone().requires_grad_(True)
        with waive_unsupported(backend, variant):
            o, _ = pinned_op(backend, variant)(*leaves, *op_tail(case), initial_state=s0, output_final_state=True, use_qk_l2norm_in_kernel=True, **arm_kw)
            got = torch.autograd.grad(o, leaves + [s0], dO)
        grads[arm] = dict(zip(names + ("initial_state",), got))
    dg_lin, dg_log = grads["linear"].pop("g"), grads["log"].pop("g")
    assert dg_lin.dtype == gate_dtype, f"dG is {dg_lin.dtype}, gate is {gate_dtype}"
    alpha = to_thd(lin_case.gates["g"]).double()
    assert rms_ratio(dg_lin, dg_log.double() / (alpha + 1e-10)) < (2e-2 if gate_dtype == torch.float32 else 5e-2), "dG"
    for name in grads["log"]:
        assert rms_ratio(grads["linear"][name], grads["log"][name]) < 2e-2, f"d{name}"


@pytest.mark.parametrize("V", [128, 64])
@pytest.mark.parametrize("variant", SCALAR_BETA_VARIANTS)
@pytest.mark.parametrize("beta_dtype", [torch.float32, torch.bfloat16], ids=DTYPE_IDS.get)
def test_beta_sigmoid_in_kernel(backend, variant, beta_dtype, V):
    """float32 or io-dtype beta logits with the in-kernel sigmoid match the
    post-activation fp32 path."""
    case = make_case(variant, torch.bfloat16, T=256, V=V)
    set_seed(SEED + 11)
    braw = torch.randn_like(case.gates["beta"].float()).to(beta_dtype)
    raw_case = case.clone(gates=dict(case.gates, beta=braw))
    eff_case = case.clone(gates=dict(case.gates, beta=braw.float().sigmoid()))
    o_raw, fs_raw = run_fwd(backend, raw_case, output_final_state=True, use_beta_sigmoid_in_kernel=True)
    o_eff, fs_eff = run_fwd(backend, eff_case, output_final_state=True)
    assert_rms_close("o", o_raw, o_eff.double(), 2e-2)
    assert rms_ratio(fs_raw, fs_eff) < 2e-2


@pytest.mark.parametrize("V", [128, 64])
@pytest.mark.parametrize(
    "variant,beta_dtype",
    [(variant, torch.bfloat16) for variant in BETA_VARIANTS] + [(variant, torch.float32) for variant in SCALAR_BETA_VARIANTS],
    ids=[*(f"{variant}-bf16" for variant in BETA_VARIANTS), *(f"{variant}-fp32" for variant in SCALAR_BETA_VARIANTS)],
)
def test_beta_sigmoid_backward(backend, variant, beta_dtype, V):
    """The in-kernel Beta sigmoid returns the gradient wrt the raw logit, so
    dbeta must equal the post-activation path's dbeta times s * (1 - s) at the
    s the forward stores (io-rounded for io-dtype logits, exact for fp32)."""
    if V == 64 and (variant, beta_dtype) != ("gdn", torch.bfloat16):
        pytest.skip("V = 64 runs one representative")
    case = make_case(variant, torch.bfloat16, T=256, V=V)
    set_seed(SEED + 13)
    braw = torch.randn_like(case.gates["beta"].float()).to(beta_dtype)
    s_io = torch.sigmoid(braw.float()).to(case.dtype)

    def dbeta(beta, **kw):
        leaf = to_thd(beta).detach().clone().requires_grad_(True)
        args = thd_tensors(case)
        args[4] = leaf
        with waive_unsupported(backend, variant):
            o, _ = pinned_op(backend, variant)(*args, *op_tail(case), **kw)
            o.sum().backward()
        assert leaf.grad.dtype == beta.dtype
        return leaf.grad.double()

    got = dbeta(braw, use_beta_sigmoid_in_kernel=True)
    s = to_thd(s_io).double()
    ident = dbeta(s_io.to(case.gates["beta"].dtype)) * s * (1 - s)
    scale = ident.abs().max().item()
    assert scale > 1e-3, "dbeta is ~0, the comparison would be vacuous"
    assert (got - ident).abs().max().item() / scale < 2e-2


# ---------------------------------------------------------------------------
# Beta guard (erase-side safeguard)
# ---------------------------------------------------------------------------


def beta_guard_trip_fraction(case):
    """Reference sensor trip/fallback fractions on a case with H == HV == HO
    (no head expansion) and log-space gates (no safe_gate)."""
    kn = l2norm_ref(case.k.float()).double()
    _, unsafe, fallback = beta_guard_reference(kn, case.gates["beta"].double(), case.gates["g"].double().exp(), case.dtype)
    return unsafe.double().mean().item(), fallback.double().mean().item()


@pytest.mark.parametrize("variant", BETA_GUARD_VARIANTS)
def test_beta_guard_fwd(backend, variant):
    """Guard on, parity against the fp64 guarded reference; the sensor must
    fire on this data or the parity is vacuous."""
    case = make_case(variant, torch.bfloat16, T=256)
    trip, _ = beta_guard_trip_fraction(case)
    assert trip > 0.01, f"beta guard sensor never fires on this case (trip={trip:.4f})"
    assert_fwd_parity(backend, case, l2norm=True, beta_guard=True)


@pytest.mark.parametrize("variant", BETA_GUARD_VARIANTS)
def test_beta_guard_fwd_mixed_headroom(backend, variant):
    """Tokens with real decay headroom must pass through untouched next to
    tripping tokens (exercises the safe path and the per-token gate recovery
    at chunk rows 0 and interior rows)."""
    case = make_case(variant, torch.bfloat16, T=256)
    g = case.gates["g"].clone()
    g[:, ::2] += math.log(0.5)
    case = case.clone(gates=dict(case.gates, g=g))
    trip, _ = beta_guard_trip_fraction(case)
    assert 0.01 < trip < 0.99, f"want a mixed safe/unsafe population, got trip={trip:.4f}"
    assert_fwd_parity(backend, case, l2norm=True, beta_guard=True)


@pytest.mark.parametrize("seq_lens", [[64, 192], [31, 63, 93, 123]], ids=["two", "ragged"])
@pytest.mark.parametrize("variant", BETA_GUARD_VARIANTS)
def test_beta_guard_fwd_varlen(backend, variant, seq_lens):
    assert_fwd_parity(backend, make_case(variant, torch.bfloat16, seq_lens=seq_lens), l2norm=True, beta_guard=True)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=DTYPE_IDS.get)
@pytest.mark.parametrize("variant", BETA_GUARD_VARIANTS)
def test_beta_guard_bwd(backend, variant, dtype):
    assert_bwd_parity(backend, make_case(variant, dtype, T=128), l2norm=True, beta_guard=True)


@pytest.mark.parametrize("variant", BETA_GUARD_VARIANTS)
def test_beta_guard_bwd_varlen(backend, variant):
    assert_bwd_parity(backend, make_case(variant, torch.bfloat16, seq_lens=[31, 63, 93, 123]), l2norm=True, beta_guard=True)


@pytest.mark.parametrize("variant", BETA_GUARD_VARIANTS)
def test_beta_guard_bwd_initial_state(backend, variant):
    assert_bwd_parity(backend, make_case(variant, torch.bfloat16, T=128), l2norm=True, beta_guard=True, use_initial_state=True)


@pytest.mark.parametrize("variant", BETA_GUARD_VARIANTS)
def test_beta_guard_no_checkpoints_matches_checkpoints(backend, variant):
    """The forward with checkpoints and the backward without them apply the same guard; the gradient
    gap between the checkpoint and no-checkpoint backwards with the
    guard on stays at the scale of the guard-off gap."""
    case = make_case(variant, torch.bfloat16, T=256)
    tensors = case_tensors(case).values()

    def path_gap(beta_guard):
        grads = {}
        dO = None
        for ckpt in (CHUNK[variant], 0):
            leaves = [to_thd(t).detach().clone().requires_grad_(True) for t in tensors]
            kw = dict(use_qk_l2norm_in_kernel=True, checkpoint_every_n_tokens=ckpt * case.n)
            if beta_guard:
                kw["beta_guard"] = True
            with waive_unsupported(backend, variant):
                out = pinned_op(backend, variant)(*leaves, *op_tail(case), **kw)
            o = out[0]
            if dO is None:
                set_seed(SEED + 23)
                dO = torch.randn_like(o)
            grads[ckpt] = torch.autograd.grad([o], leaves, [dO])
        return max(rms_ratio(a, b.float()) for a, b in zip(grads[16], grads[0]))

    assert path_gap(True) <= max(4.0 * path_gap(False), 1.0e-3)


@pytest.mark.parametrize("variant", BETA_GUARD_VARIANTS)
def test_beta_guard_with_sigmoid_fwd(backend, variant):
    """Guard on top of the in-kernel sigmoid; io-dtype logits match the
    post-activation io beta path."""
    case = make_case(variant, torch.bfloat16, T=256)
    set_seed(SEED + 17)
    braw = torch.randn_like(case.gates["beta"].float()).to(case.dtype)
    raw_case = case.clone(gates=dict(case.gates, beta=braw))
    eff_case = case.clone(gates=dict(case.gates, beta=torch.sigmoid(braw.float()).to(case.dtype)))
    kw = dict(output_final_state=True, use_qk_l2norm_in_kernel=True, beta_guard=True)
    o_raw, fs_raw = run_fwd(backend, raw_case, use_beta_sigmoid_in_kernel=True, **kw)
    o_eff, fs_eff = run_fwd(backend, eff_case, **kw)
    assert_rms_close("o", o_raw, o_eff.double(), 2e-2)
    assert rms_ratio(fs_raw, fs_eff) < 2e-2


@pytest.mark.parametrize("variant", BETA_GUARD_VARIANTS)
def test_beta_guard_with_sigmoid_backward(backend, variant):
    """Under the in-kernel sigmoid, dbeta wrt the logits equals the
    post-activation path's dbeta times s*(1-s) at the io-rounded s."""
    case = make_case(variant, torch.bfloat16, T=256)
    set_seed(SEED + 19)
    braw = torch.randn_like(case.gates["beta"].float()).to(case.dtype)
    s_io = torch.sigmoid(braw.float()).to(case.dtype)

    def dbeta(beta, **kw):
        leaf = to_thd(beta).detach().clone().requires_grad_(True)
        args = thd_tensors(case)
        args[4] = leaf
        with waive_unsupported(backend, variant):
            o, _ = pinned_op(backend, variant)(*args, *op_tail(case), use_qk_l2norm_in_kernel=True, beta_guard=True, **kw)
            o.sum().backward()
        return leaf.grad.double()

    got = dbeta(braw, use_beta_sigmoid_in_kernel=True)
    s = to_thd(s_io).double()
    ident = dbeta(s_io) * s * (1 - s)
    scale = ident.abs().max().item()
    assert scale > 1e-3, "dbeta is ~0, the comparison would be vacuous"
    assert (got - ident).abs().max().item() / scale < 2e-2


@pytest.mark.parametrize("variant", BETA_GUARD_VARIANTS)
def test_beta_guard_multi_tile(backend, variant):
    """B*H well above the SM count with the guard on, several (b, h) tiles per
    CTA."""
    case = make_case(variant, torch.bfloat16, B=8, T=192, H=64)
    assert_fwd_parity(backend, case, l2norm=True, beta_guard=True)


@pytest.mark.parametrize("variant", BETA_GUARD_VARIANTS)
def test_beta_guard_bwd_determinism(backend, variant):
    """Guard-on backward is bitwise repeatable."""
    case = make_case(variant, torch.bfloat16, seq_lens=[96, 32, 160, 1])
    tensors = case_tensors(case).values()
    dO = None
    baseline = None
    for _ in range(4):
        leaves = [to_thd(t).detach().clone().requires_grad_(True) for t in tensors]
        with waive_unsupported(backend, variant):
            o, _ = pinned_op(backend, variant)(*leaves, *op_tail(case), use_qk_l2norm_in_kernel=True, beta_guard=True)
        if dO is None:
            set_seed(SEED + 29)
            dO = torch.randn_like(o)
        grads = torch.autograd.grad([o], leaves, [dO])
        if baseline is None:
            baseline = grads
        else:
            for name, a, b in zip(LEAF_NAMES[variant], baseline, grads):
                assert torch.equal(a, b), f"d{name} not bitwise repeatable under beta_guard"


@pytest.mark.parametrize("variant", BETA_GUARD_VARIANTS)
def test_beta_guard_requires_l2norm(backend, variant):
    """The engine must decline beta_guard without the in-kernel l2 norm (and serve it with the norm)."""
    case = make_case(variant, torch.bfloat16, T=64)
    with waive_unsupported(backend, variant):
        pinned_op(backend, variant)(*op_args(case), beta_guard=True, use_qk_l2norm_in_kernel=True)
    with pytest.raises(cudnn.cudnnGraphNotSupportedError):
        pinned_op(backend, variant)(*op_args(case), beta_guard=True)


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("H", (40, 160))
@pytest.mark.parametrize("variant", SCALAR_GATE_VARIANTS)
def test_scalar_gate_head_tiling(backend, variant, H):
    """The scalar gate-parameter reduction tiles heads; the dA_log / ddt_bias
    identities must hold past one tile and past 128 heads."""
    case, kw, _ = gate_mode_case(make_case(variant, torch.bfloat16, T=128, H=H), "safe", params="random", seed=SEED + 15)
    a_leaf, dt_leaf = kw["a_log"].requires_grad_(True), kw["dt_bias"].requires_grad_(True)
    g_leaf = to_thd(case.gates["g"]).detach().clone().requires_grad_(True)
    args = thd_tensors(case)
    args[3] = g_leaf
    with waive_unsupported(backend, variant):
        o, _ = pinned_op(backend, variant)(*args, *op_tail(case), use_qk_l2norm_in_kernel=True, **kw)
        o.sum().backward()
    dg_raw = g_leaf.grad.double()
    y = g_leaf.detach().double() + dt_leaf.detach().double()[None]
    for name, got, ident in (
        ("d_dt_bias", dt_leaf.grad.double(), dg_raw.sum(0)),
        ("d_a_log", a_leaf.grad.double(), (dg_raw * (F.softplus(y) / torch.sigmoid(y))).sum(0)),
    ):
        scale = max(ident.abs().max().item(), 1e-6)
        assert (got - ident).abs().max().item() / scale < 1e-4, name


# ---------------------------------------------------------------------------
# Steep per-channel decay (GDN-2 and KDA exact intra-tile path)
# ---------------------------------------------------------------------------


STEEP_PATTERNS = ("steady", "spike", "huge_spike", "two_spikes", "offset_window", "extreme", "all_channels", "alternating")
STEEP_SHAPES = {  # token geometry; two heads
    "ragged5": dict(seq_lens=[517, 0, 91, 128, 1], H=2),
    "ragged4": dict(seq_lens=[96, 32, 160, 1], H=2),
    "long": dict(seq_lens=[2048], H=2),
}


@pytest.mark.parametrize("K", [64, 128])
@pytest.mark.parametrize("shape", list(STEEP_SHAPES))
@pytest.mark.parametrize("pattern", STEEP_PATTERNS)
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("variant", STEEP_VARIANTS)
def test_steep_channel_decay_fwd_bwd(backend, pattern, shape, K, variant):
    """Per-channel log-decay far past the 16-token tile's exp2 range: the forward output and every gradient stay
    finite and match the fp64 reference (a tile sum of g below -126 * ln 2 = -87.3 used to return NaN for the
    rest of the sequence)."""
    case = steep_gate(make_case(variant, torch.bfloat16, K=K, **STEEP_SHAPES[shape]), pattern)
    assert_bwd_parity(backend, case, l2norm=True)


@pytest.mark.parametrize("K", [64, 128])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("variant", STEEP_VARIANTS)
def test_steep_channel_decay_initial_state(backend, K, dtype, variant):
    """The steep path with an initial state, a final state and no in-kernel L2 norm."""
    case = steep_gate(make_case(variant, dtype, K=K, seq_lens=[96, 32, 160, 1]), "spike")
    assert_fwd_parity(backend, case, use_initial_state=True)
    assert_bwd_parity(backend, case, use_initial_state=True, use_dfs=True)


@pytest.mark.parametrize("K", [64, 128])
@pytest.mark.parametrize("output_transition", [False, True])
@pytest.mark.parametrize("variant", STEEP_VARIANTS)
def test_steep_summary_matches_reference(summary_caches, K, output_transition, variant):
    """Both summary wrappers retain the seeded state and transition through steep/mild tiles."""
    case = steep_gate(make_case(variant, torch.bfloat16, K=K, seq_lens=[96, 0, 32, 160]), "alternating")
    state = random_state(case)
    _, expected = reference(case, initial_state=state)
    with waive_engine_less(f"{variant} frost summary engine"):
        final_state, transition = getattr(torch.ops.cudnn, SUMMARY_OPS[variant])(
            *op_args(case)[1:],
            initial_state=state,
            output_transition=output_transition,
            batch_invariant=True,
            plan_name=f"{variant}_summary_frost",
        )
    assert_state_close("summary final_state", final_state, expected, H_TOL[case.dtype])
    if output_transition:
        assert_state_close("summary transition", transition, oracle_m(case), M_TOL[case.dtype])


@pytest.mark.parametrize("pattern", ["steady", "huge_spike"])
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_steep_channel_decay_beta_guard(backend, pattern):
    """The steep path under the beta guard, whose decay-headroom sensor reads the per-token decay."""
    case = steep_gate(make_case("gdn2", torch.bfloat16, T=256), pattern)
    assert_fwd_parity(backend, case, l2norm=True, beta_guard=True)
    assert_bwd_parity(backend, case, l2norm=True, beta_guard=True)


@pytest.mark.parametrize("K", [64, 128])
@pytest.mark.parametrize("shape", list(STEEP_SHAPES))
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("variant", STEEP_VARIANTS)
def test_steep_channel_decay_fp16(backend, shape, K, variant):
    """fp16 operands overflow much sooner: K inv = k * 2^-g passes the fp16 maximum once a tile's log-decay sums
    below about -11, which an alpha of 0.3 per token reaches."""
    case = steep_gate(make_case(variant, torch.float16, K=K, lo=0.3, **STEEP_SHAPES[shape]), "steady")
    assert_bwd_parity(backend, case, l2norm=True)


@pytest.mark.parametrize("state_dtype", STATE_DTYPES + FP8_STATE_DTYPES, ids=DTYPE_IDS.get)
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("variant", STEEP_VARIANTS)
def test_steep_channel_decay_overwrite_initial_state(backend, state_dtype, variant):
    """A state snapshot preserves the output and final state when the state buffers alias."""
    case = steep_gate(make_case(variant, torch.bfloat16, B=8, T=512, H=4), "spike")
    state0 = random_state(case, dtype=state_dtype)
    o_ref, fs_ref = run_fwd(backend, case, initial_state=state0.clone(), output_final_state=True, batch_invariant=True)
    state = state0.clone()
    o, _ = run_fwd(backend, case, initial_state=state, output_final_state=True, overwrite_initial_state=True, batch_invariant=True)
    assert torch.isfinite(o).all()
    assert_bitwise("o", o, o_ref)
    assert_bitwise("final_state", state, fs_ref)


@pytest.mark.parametrize("state_dtype", STATE_DTYPES, ids=["fp32", "bf16", "fp16"])
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("variant", STEEP_VARIANTS)
def test_steep_channel_decay_backward_overwrite_initial_state(backend, state_dtype, variant):
    """A gradient snapshot preserves every gradient when the state-gradient buffers alias."""
    case = steep_gate(make_case(variant, torch.bfloat16, B=8, T=512, H=4), "spike")
    state0 = random_state(case, dtype=state_dtype)
    d_final = random_state(case, scale=0.1, seed=SEED + 3, dtype=state_dtype)
    _, _, grads, dO, _ = long_grads(backend, case, initial_state=state0, d_final_state=d_final, batch_invariant=True)
    names = LEAF_NAMES[variant]
    inputs = dict(zip(names, op_args(case)[: len(names)]))
    inputs.update(cu_seqlens=case.cu, dO=dO, initial_state=state0, d_final_state=d_final)
    graph = cudnn.pygraph()
    ports = {name: graph.tensor(list(t.shape), data_type=CUDNN_DTYPE[t.dtype], name=name) for name, t in inputs.items()}
    outs = getattr(graph, f"{variant}_bwd")(**ports, scale=1.0 / math.sqrt(case.K), overwrite_initial_state=True, batch_invariant=True, name="bwd")
    out_ports = dict(zip(list(names) + ["initial_state"], outs))
    for name, port in out_ports.items():
        port.set_output(True).set_data_type(CUDNN_DTYPE[grads[name].dtype])
    build_and_pin(graph, f"{variant}_frost")
    d_state = d_final.clone()
    got = {name: torch.empty_like(grads[name]) for name in names}
    pack = {ports[name]: t for name, t in inputs.items()}
    pack[ports["d_final_state"]] = d_state
    pack.update({out_ports[name]: got[name] for name in names})
    workspace = torch.empty(max(graph.get_workspace_size(), 1), dtype=torch.uint8, device="cuda")
    # Warm the SAME graph with separate state buffers, then bind an alias.
    separate_state = torch.empty_like(d_state)
    pack[out_ports["initial_state"]] = separate_state
    graph.execute(pack, workspace)
    torch.cuda.synchronize()
    assert_bitwise("warmup d_initial_state", separate_state, grads["initial_state"])
    pack[out_ports["initial_state"]] = d_state
    graph.execute(pack, workspace)
    torch.cuda.synchronize()
    for name in names:
        assert torch.isfinite(got[name]).all(), name
        assert_bitwise(f"d{name}", got[name], grads[name])
    assert_bitwise("d_initial_state", d_state, grads["initial_state"])


@pytest.mark.parametrize("K", [64, 128])
@pytest.mark.parametrize("steep", [False, True])
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("variant", STEEP_VARIANTS)
def test_steep_read_only_state_pool(backend, K, steep, variant):
    """An indexed input pool without a final-state output stays unchanged and needs no seed snapshot."""
    case = make_case(variant, torch.bfloat16, B=8, T=64, H=4, K=K)
    if steep:
        case = steep_gate(case, "spike")
    state0 = random_state(case)
    o_ref, _ = run_fwd(backend, case, initial_state=state0, output_final_state=False, batch_invariant=True)
    pool, indices, _ = state_pool(case, state0, padded=True)
    pool_before = pool.clone()
    o, final_state = run_fwd(backend, case, initial_state=pool, state_indices=indices, output_final_state=False, batch_invariant=True)
    assert final_state.numel() == 0
    assert_bitwise("output", o, o_ref)
    assert_bitwise("read-only pool", pool, pool_before)


@pytest.mark.parametrize("K", [64, 128])
@pytest.mark.parametrize("state_dtype", STATE_DTYPES, ids=["fp32", "bf16", "fp16"])
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("variant", STEEP_VARIANTS)
def test_steep_strided_state_overwrite(backend, K, state_dtype, variant):
    """The snapshot follows the state's strides: a padded ``initial_state`` overwritten in place matches the
    separate-buffer run bitwise through a steep relaunch, and its padding is untouched."""
    case = steep_gate(make_case(variant, torch.bfloat16, K=K, seq_lens=[96, 32, 160, 1]), "spike")
    state0 = random_state(case, dtype=state_dtype)
    o_ref, fs_ref = run_fwd(backend, case, initial_state=state0.clone(), output_final_state=True, batch_invariant=True)
    padded = torch.full((case.N, case.HO, case.V, K + 16), 7.0, device="cuda", dtype=state_dtype)
    state = padded[..., :K]
    state.copy_(state0)
    o, _ = run_fwd(backend, case, initial_state=state, output_final_state=True, overwrite_initial_state=True)
    assert_bitwise("o", o, o_ref)
    assert_bitwise("final_state", state, fs_ref)
    assert torch.equal(padded[..., K:], torch.full_like(padded[..., K:], 7.0))


@pytest.mark.parametrize("K", [64, 128])
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("variant", STEEP_VARIANTS)
def test_steep_fp16_inverse_range_without_normalization(backend, K, variant):
    """A moderate prefix can overflow K inv when unnormalized keys exceed one."""
    case = make_case(variant, torch.float16, T=32, K=K, H=2)
    q, k, v = torch.zeros_like(case.q), torch.zeros_like(case.k), torch.ones_like(case.v)
    q[..., 0] = 1.0
    k[..., 0] = 5.0
    gates = {name: value.clone() for name, value in case.gates.items()}
    gates["g"].fill_(-13.75 * math.log(2.0) / 16)
    if variant == "gdn2":
        gates["beta"].zero_()
        gates["w"].fill_(1.0)
    else:
        gates["beta"].fill_(1.0 / 50.0)  # beta |k|^2 = 1/2: at 1, I - beta k k^T projects channel 0 out and its true dg is 0
    case = case.clone(q=q, k=k, v=v, gates=gates)
    assert_fwd_parity(backend, case)
    assert_bwd_parity(backend, case)


@pytest.mark.parametrize("K", [64, 128])
@pytest.mark.parametrize("shape", list(STEEP_SHAPES))
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("variant", STEEP_VARIANTS)
def test_steep_multiple_channels_repeatable(backend, K, shape, variant):
    """The correction reduction has a fixed order in forward and backward."""
    case = steep_gate(make_case(variant, torch.bfloat16, K=K, **STEEP_SHAPES[shape]), "all_channels")
    state0 = random_state(case)
    d_final = random_state(case, seed=SEED + 3)
    o_ref, fs_ref, grads_ref, dO, _ = long_grads(backend, case, initial_state=state0, d_final_state=d_final)
    for _ in range(8):
        o, fs, grads, _, _ = long_grads(backend, case, initial_state=state0, d_final_state=d_final, dO=dO)
        assert_bitwise("output", o, o_ref)
        assert_bitwise("final_state", fs, fs_ref)
        for name in grads_ref:
            assert_bitwise(name, grads[name], grads_ref[name])


@pytest.mark.parametrize("K", [64, 128])
@pytest.mark.parametrize("state_dtype", STATE_DTYPES, ids=["fp32", "bf16", "fp16"])
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.filterwarnings("error:The CUDA Graph is empty")
@pytest.mark.parametrize("variant", STEEP_VARIANTS)
def test_steep_forward_state_alias_after_graph_warmup(backend, cudnn_handle, K, state_dtype, variant):
    """An overwrite-capable graph can bind separate buffers before binding an alias."""
    case = steep_gate(make_case(variant, torch.bfloat16, B=8, T=64, H=4, K=K), "spike")
    state0 = random_state(case, dtype=state_dtype)
    inputs = dict(zip(LEAF_NAMES[variant], op_args(case)))
    inputs.update(cu_seqlens=case.cu, initial_state=state0)
    graph = cudnn.pygraph()
    ports = {name: graph.tensor(list(t.shape), data_type=CUDNN_DTYPE[t.dtype], name=name) for name, t in inputs.items()}
    output, final_state = getattr(graph, variant)(
        **ports,
        scale=1.0 / math.sqrt(K),
        output_final_state=True,
        overwrite_initial_state=True,
        batch_invariant=True,
        name="forward",
    )[:2]
    output.set_output(True).set_data_type(CUDNN_DTYPE[case.dtype])
    final_state.set_output(True).set_data_type(CUDNN_DTYPE[state_dtype])
    build_and_pin(graph, f"{variant}_frost")
    o_ref, fs_ref = run_fwd(backend, case, initial_state=state0, output_final_state=True, batch_invariant=True)
    o = torch.empty_like(o_ref)
    separate_state = torch.empty_like(state0)
    state = state0.clone()
    pack = {ports[name]: t for name, t in inputs.items()}
    pack[ports["initial_state"]] = state
    pack.update({output: o, final_state: separate_state})
    workspace = torch.empty(max(graph.get_workspace_size(), 1), dtype=torch.uint8, device="cuda")
    graph.execute(pack, workspace)
    torch.cuda.synchronize()
    assert_bitwise("warmup output", o, o_ref)
    assert_bitwise("warmup state", separate_state, fs_ref)
    pack[final_state] = state
    graph.execute(pack, workspace)
    torch.cuda.synchronize()
    assert_bitwise("rebound output", o, o_ref)
    assert_bitwise("rebound state", state, fs_ref)

    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    captured = torch.cuda.CUDAGraph()
    original_stream = cudnn.get_stream(cudnn_handle)
    try:
        cudnn.set_stream(cudnn_handle, side.cuda_stream)
        with torch.cuda.graph(captured, stream=side):
            graph.execute(pack, workspace, handle=cudnn_handle)
    finally:
        cudnn.set_stream(cudnn_handle, original_stream)
    for seed in (SEED + 2, SEED + 3):
        fresh = random_state(case, dtype=state_dtype, seed=seed)
        expected_o, expected_state = run_fwd(backend, case, initial_state=fresh, output_final_state=True, batch_invariant=True)
        state.copy_(fresh)
        captured.replay()
        torch.cuda.synchronize()
        assert torch.isfinite(expected_o).all(), "non-finite eager output"
        assert torch.isfinite(expected_state).all(), "non-finite eager state"
        assert torch.isfinite(o).all(), "non-finite replayed output"
        assert torch.isfinite(state).all(), "non-finite replayed state"
        assert_bitwise("replayed output", o, expected_o)
        assert_bitwise("replayed state", state, expected_state)


@pytest.mark.parametrize("K", [64, 128])
@pytest.mark.parametrize("T,key_value", [(16, 0.0), (17, 0.0), (32, 0.0), (16, 1.0e-4), (17, 1.0e-4), (32, 1.0e-3)])
@pytest.mark.parametrize("V", [64, 128])
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("variant", STEEP_VARIANTS)
def test_steep_fp16_large_final_state_gradient(backend, K, T, key_value, V, variant):
    """A finite FP32 seed may exceed FP16 even when every returned gradient fits.

    The old decayed state operand is about 0.96 after a full tile; storing its
    undecayed 70000 seed as FP16 produces inf, including inf * 0 for zero keys.
    Small keys also exercise nonzero state-to-token gradient contractions.
    The larger initial state and 32-token key keep beta gradients above the
    FP16 rounding floor, while the 16-token key exposes premature K narrowing.
    """
    case = make_case(variant, torch.float16, B=1, T=T, H=1, K=K, V=V)
    gates = {name: value.clone() for name, value in case.gates.items()}
    gates["g"].fill_(-0.7)
    if variant == "gdn2":
        gates["beta"].zero_()
        gates["w"].fill_(1.0)
    else:
        gates["beta"].fill_(1.0)
    case = case.clone(q=torch.zeros_like(case.q), k=torch.full_like(case.k, key_value), v=torch.full_like(case.v, 1.0e-4), gates=gates)
    state0 = random_state(case, scale=50.0)
    d_final = torch.full_like(state0, 70000.0)
    d_o = torch.zeros(case.T, case.HO, case.V, device="cuda", dtype=case.dtype)
    _, _, got, _, _ = long_grads(backend, case, initial_state=state0, d_final_state=d_final, dO=d_o, batch_invariant=True)
    expected = long_reference_grads(case, state0, d_o, d_final)
    for name in expected:
        assert_rms_close(f"large final-state seed d{name}", got[name], expected[name], BWD_TOL[case.dtype])
    summary = run_summary_bwd(case, d_o, d_final_state=d_final, batch_invariant=True)
    assert_rms_close("large final-state seed summary", summary, expected["initial_state"], BWD_TOL[case.dtype])


@pytest.mark.parametrize("K", [64, 128])
@pytest.mark.parametrize("V", [64, 128])
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("variant", STEEP_VARIANTS)
def test_steep_fp16_large_state_gradient_carry(backend, K, V, variant):
    """Finite FP16 output gradients can accumulate a carry above FP16's range."""
    case = make_case(variant, torch.float16, B=1, T=32, H=1, K=K, V=V)
    gates = {name: value.clone() for name, value in case.gates.items()}
    gates["g"].zero_()
    gates["g"][:, :16].fill_(-0.7)
    if variant == "gdn2":
        gates["beta"].zero_()
        gates["w"].fill_(1.0)
    else:
        gates["beta"].fill_(1.0)
    q = torch.zeros_like(case.q)
    q[:, 16:, :, 0] = 1.0
    case = case.clone(q=q, k=torch.zeros_like(case.k), v=torch.zeros_like(case.v), gates=gates)
    state0 = torch.zeros_like(random_state(case))
    d_o = torch.zeros(case.T, case.HO, case.V, device="cuda", dtype=case.dtype)
    d_o[16:].fill_(60000.0)
    _, _, got, _, _ = long_grads(backend, case, initial_state=state0, dO=d_o, batch_invariant=True)
    expected = long_reference_grads(case, state0, d_o, torch.zeros_like(state0))
    for name in expected:
        assert_rms_close(f"large inter-tile carry d{name}", got[name], expected[name], BWD_TOL[case.dtype])
    summary = run_summary_bwd(case, d_o, batch_invariant=True)
    assert_rms_close("large inter-tile carry summary", summary, expected["initial_state"], BWD_TOL[case.dtype])


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("K", [64, 128])
@pytest.mark.parametrize("shape", list(STEEP_SHAPES))
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("variant", STEEP_VARIANTS)
def test_steep_cuda_graph_gate_transitions(backend, dtype, K, shape, variant):
    """One captured forward/backward workspace must reset dispatch on every replay."""
    case = make_case(variant, dtype, K=K, **STEEP_SHAPES[shape])
    leaves = [t.requires_grad_(True) for t in thd_tensors(case)]
    gate = leaves[LEAF_NAMES[variant].index("g")]
    patterns = [case, steep_gate(case, "steady"), case, steep_gate(case, "alternating"), steep_gate(case, "huge_spike"), case]
    gate_inputs = [item.gates["g"].reshape_as(gate).clone() for item in patterns]
    state0 = random_state(case).requires_grad_(True)
    d_final = random_state(case, scale=0.1, seed=SEED + 3)
    d_o = torch.randn(case.T, case.HO, case.V, device="cuda", dtype=dtype)

    def launch():
        o, fs = pinned_op(backend, variant)(*leaves, *op_tail(case), initial_state=state0, output_final_state=True)
        return [o, fs, *torch.autograd.grad([o, fs], leaves + [state0], [d_o, d_final])]

    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side), waive_engine_less(f"{variant} frost engine"):
        for _ in range(3):
            launch()
    torch.cuda.current_stream().wait_stream(side)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=side):
        captured = launch()
    for index, values in enumerate(gate_inputs):
        with torch.no_grad():
            gate.copy_(values)
        eager = launch()
        graph.replay()
        torch.cuda.synchronize()
        for output_index, (got, expected) in enumerate(zip(captured, eager)):
            assert torch.isfinite(got).all(), f"gate transition {index}, output {output_index} is nonfinite"
            assert_bitwise(f"gate transition {index}, output {output_index}", got, expected)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("gate_dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("K", [64, 128])
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("variant", STEEP_VARIANTS)
def test_steep_narrow_gate_ragged_tail(backend, dtype, gate_dtype, K, variant):
    """Low-precision gate loads and padded scan rows share the exact-path contract."""
    case = steep_gate(make_case(variant, dtype, K=K, gate_dtype=gate_dtype, seq_lens=[17, 0, 33, 1]), "steady")
    assert_bwd_parity(backend, case, use_initial_state=True, use_dfs=True, l2norm=True)


# ---------------------------------------------------------------------------
# FP32 projection residual (GDN-2: Y = W .* V - K_decay @ S formed in fp32, rounded once)
# ---------------------------------------------------------------------------


def gdn2_residual_cancellation_case(K, V, active):
    """One active token whose fp32 projection ``beta k . S = 0.5 + 1/512`` is a bf16 midpoint: rounding it before the
    subtraction gives ``Y = 1 - 0.5`` and a final state of ``seed + k * 0.5``; the fp32 residual gives
    ``Y = 0.5 - 1/512`` and ``seed + k * (0.5 - 1/512)``, both exactly representable.  Every other token has a zero
    key, so the chunk inverse is the identity and nothing else moves the state."""
    tokens = 33
    q = torch.zeros(tokens, 1, K, dtype=torch.bfloat16, device="cuda")
    q[..., 0] = 1
    k = torch.zeros_like(q)
    k[active, :, 0], k[active, :, 1] = 1, 1 / 256
    v = torch.zeros(tokens, 1, V, dtype=torch.bfloat16, device="cuda")
    v[active] = 1
    w = torch.ones(tokens, 1, V, dtype=torch.bfloat16, device="cuda")
    g = torch.zeros(tokens, 1, K, dtype=torch.float32, device="cuda")
    beta = torch.full((tokens, 1, K), 0.5, dtype=torch.bfloat16, device="cuda")
    cu = torch.tensor([0, tokens], dtype=torch.int32, device="cuda")
    seed = torch.zeros(1, 1, V, K, device="cuda")
    seed[..., :2] = 1
    expected = seed.double().clone()
    expected[..., 0] += 0.5 - 1 / 512
    expected[..., 1] += (0.5 - 1 / 512) / 256
    return (q, k, v, g, beta, w, cu), seed, expected


@pytest.mark.parametrize("active", [0, 16], ids=["initial", "steady"])
@pytest.mark.parametrize("dims", HEAD_DIMS)
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_gdn2_projection_residual_cancellation(backend, dims, active):
    """The Y operand keeps the fp32 projection residual: the final state carries the exact ``-k / 512`` correction
    that the bf16-rounded projection lost (the first chunk with an initial state, and a later chunk).  The summary is not
    a case: its H starts from a zero state and the initial state enters through the transition, so nothing cancels there."""
    args, seed, expected = gdn2_residual_cancellation_case(*dims, active)
    with waive_unsupported(backend, "gdn2"):
        _, actual = pinned_op(backend, "gdn2")(*args, initial_state=seed, output_final_state=True, batch_invariant=True)
    torch.testing.assert_close(actual.double()[..., :2], expected[..., :2], rtol=0, atol=1e-7)
    assert torch.count_nonzero(actual[..., 2:]) == 0


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_gdn2_checkpoint_and_regenerate_backward_agree(backend, dtype):
    """Both backward entry paths (saved checkpoints, Y regeneration) rebuild Y with the forward's precision rule."""
    case = make_case("gdn2", dtype, T=65, H=2, K=64, V=64)
    dO = torch.randn(case.T, case.HO, case.V, dtype=dtype, device="cuda")
    results = []
    for checkpoint in (0, 16):
        leaves = [t.detach().clone().requires_grad_(True) for t in thd_tensors(case)]
        with waive_unsupported(backend, "gdn2"):
            o = pinned_op(backend, "gdn2")(*leaves, *op_tail(case), batch_invariant=True, checkpoint_every_n_tokens=checkpoint)[0]
        results.append((o, torch.autograd.grad(o, leaves, dO)))
    torch.testing.assert_close(results[0][0], results[1][0], rtol=0, atol=0)
    for name, got, want in zip(LEAF_NAMES["gdn2"], results[0][1], results[1][1]):
        relative_l2 = (got.double() - want.double()).norm() / want.double().norm().clamp_min(1e-20)
        assert relative_l2 < 0.003, f"d{name}: checkpoint / regenerate relative L2 {relative_l2}"
