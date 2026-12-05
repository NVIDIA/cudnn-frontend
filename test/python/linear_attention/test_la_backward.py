# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Linear-attention ops: backward parity with fp64 autograd through the references."""

from __future__ import annotations

import math

import pytest

torch = pytest.importorskip("torch")

import torch.utils.checkpoint  # noqa: E402
from .la_common import (  # noqa: E402
    BWD_TOL,
    CHANNEL_VARIANTS,
    CHUNK,
    DTYPE_IDS,
    FWD_TOL,
    GQA_CONFIGS,
    GROUPED_BC_CONFIGS,
    HEAD_CONFIGS_SMALL,
    LONG_T,
    NO_BETA_VARIANTS,
    SEED,
    STATE_TOL,
    VARIANTS,
    assert_bitwise,
    assert_bwd_parity,
    assert_rms_close,
    case_tensors,
    family_params,
    grouped_bc_supported,
    make_case,
    op_tail,
    pinned_op,
    reference_call,
    set_seed,
    thd_tensors,
    to_thd,
    waive_unsupported,
)

pytestmark = [
    pytest.mark.L0,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA"),
]


# ---------------------------------------------------------------------------
# Backward parity (oracle: fp64 autograd through the references)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("H,HV", HEAD_CONFIGS_SMALL + [(16, 64)])
@pytest.mark.parametrize("T", [64, 128, 251])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=DTYPE_IDS.get)
@pytest.mark.parametrize("variant", VARIANTS)
def test_bwd_parity(backend, variant, dtype, T, H, HV):
    if dtype == torch.float16 and (T != 128 or (H, HV) != (1, 1)):
        pytest.skip("fp16 runs one representative backward config")
    if (H, HV) == (16, 64) and T != 128:
        pytest.skip("the large GVA config runs one length")
    if backend.name == "cutile" and T != 128:
        pytest.skip("cuTile autotunes per shape; one length covers it")
    assert_bwd_parity(backend, make_case(variant, dtype, T=T, H=H, HV=HV))


@pytest.mark.parametrize("H,HK,HV", GQA_CONFIGS)
@pytest.mark.parametrize("variant", VARIANTS)
def test_bwd_gqa(backend, variant, H, HK, HV):
    if not grouped_bc_supported(variant, H, HK, HV):
        pytest.skip(f"{variant} groups B and C together and x carries every head")
    assert_bwd_parity(backend, make_case(variant, torch.bfloat16, T=128, H=H, HK=HK, HV=HV))


@pytest.mark.parametrize("H,HK,HV", GROUPED_BC_CONFIGS)
@pytest.mark.parametrize("variant", NO_BETA_VARIANTS)
def test_bwd_gqa_grouped_bc(backend, variant, H, HK, HV):
    """The per-head dB / dC fold to the G groups."""
    assert_bwd_parity(backend, make_case(variant, torch.bfloat16, T=192, H=H, HK=HK, HV=HV))


@pytest.mark.parametrize("variant", NO_BETA_VARIANTS)
def test_bwd_params(backend, variant):
    """The per-head parameter gradients: dA against the fp64 recurrence (one sequence, so the per-head sum does not
    cancel across sequences; these sums are ill-conditioned by nature), d_dt_bias against the identity with the op's own
    per-token dt gradient (d_dt_bias = sum_t dG_t, both from the same kernel values)."""
    case = make_case(variant, torch.bfloat16, B=1, T=512)
    tensors = case_tensors(case)
    op_leaves = {name: to_thd(t).detach().clone().requires_grad_(True) for name, t in tensors.items()}
    params = {name: t.detach().clone().requires_grad_(True) for name, t in family_params(case).items()}
    with waive_unsupported(backend, variant):
        o, _ = pinned_op(backend, variant)(*op_leaves.values(), case.cu, *params.values())
        dO = torch.randn_like(o)
        grads = torch.autograd.grad(o, list(op_leaves.values()) + list(params.values()), dO)
    dg = grads[len(op_leaves) - 1].double()
    dA, d_dt_bias = grads[len(op_leaves) :]
    assert dA.dtype == params["A"].dtype and d_dt_bias.dtype == params["dt_bias"].dtype
    ref_leaves = {name: t.detach().double().requires_grad_(True) for name, t in tensors.items()}
    ref_params = {name: t.detach().double().requires_grad_(True) for name, t in params.items()}
    o_ref, _ = reference_call(variant, ref_leaves, case.n, scale=None, initial_state=None, cu_seqlens=case.cu, **ref_params)
    (dA_ref,) = torch.autograd.grad(o_ref, [ref_params["A"]], dO.double().reshape(o_ref.shape))
    scale = max(dA_ref.abs().max().item(), 1e-6)
    assert (dA.double() - dA_ref).abs().max().item() / scale < 5e-2, "dA"
    ident = dg.sum(0)
    scale = max(ident.abs().max().item(), 1e-6)
    assert (d_dt_bias.double() - ident).abs().max().item() / scale < 1e-3, "d_dt_bias"


@pytest.mark.parametrize("with_z", [False, True], ids=["no_z", "z"])
@pytest.mark.parametrize("per_channel", [False, True], ids=["d_per_head", "d_per_channel"])
@pytest.mark.parametrize("variant", NO_BETA_VARIANTS)
def test_bwd_skip_gate(backend, variant, per_channel, with_z):
    """The D skip (per head or per channel) and the z gate against the fp64 reference: o, the data gradients, dD, dZ."""
    case = make_case(variant, torch.bfloat16, B=2, T=320)
    tensors = case_tensors(case)
    set_seed(SEED + 2)
    D = torch.rand(case.HO, case.V, device="cuda") if per_channel else torch.rand(case.HO, device="cuda")
    z = torch.randn(case.B, case.T, case.HV, case.V, device="cuda").to(case.dtype) if with_z else None
    op_leaves = {name: to_thd(t).detach().clone().requires_grad_(True) for name, t in tensors.items()}
    params = {name: t.detach().clone() for name, t in family_params(case).items()}
    d_op = D.detach().clone().requires_grad_(True)
    z_op = to_thd(z).detach().clone().requires_grad_(True) if with_z else None
    with waive_unsupported(backend, variant):
        o, _ = pinned_op(backend, variant)(*op_leaves.values(), case.cu, *params.values(), D=d_op, z=z_op)
        dO = torch.randn_like(o)
        grads = torch.autograd.grad(o, list(op_leaves.values()) + [d_op] + ([z_op] if with_z else []), dO)
    ref_leaves = {name: t.detach().double().requires_grad_(True) for name, t in tensors.items()}
    ref_params = {name: t.double() for name, t in params.items()}
    d_ref = D.detach().double().requires_grad_(True)
    z_ref = z.detach().double().requires_grad_(True) if with_z else None
    o_ref, _ = reference_call(variant, ref_leaves, case.n, scale=None, initial_state=None, D=d_ref, z=z_ref, **ref_params)
    ref_grads = torch.autograd.grad(o_ref, list(ref_leaves.values()) + [d_ref] + ([z_ref] if with_z else []), dO.double().reshape(o_ref.shape))
    assert_rms_close("o", o, o_ref, FWD_TOL[case.dtype])
    for name, got, want in zip(list(op_leaves) + ["D"] + (["z"] if with_z else []), grads, ref_grads):
        assert_rms_close(f"d{name}", got, want, BWD_TOL[case.dtype])


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("variant", ["mamba2"])
def test_bwd_z_gate_strided_views_bitwise(backend, variant):
    """z and dO intermediates in as head-padded views (stride-1 innermost dim, wider outer strides) give o, dz and the data
    gradients bitwise equal to their dense copies: the z-gate backward reads every tensor through its own strides."""
    case = make_case(variant, torch.bfloat16, B=2, T=320)
    tensors = case_tensors(case)
    set_seed(SEED + 2)
    z_store = torch.randn(case.B * case.T, case.HV + 1, case.V, device="cuda").to(case.dtype)
    do_store = torch.randn(case.B * case.T, case.HO + 1, case.V, device="cuda").to(case.dtype)
    params = {name: t.detach().clone() for name, t in family_params(case).items()}
    results = []
    for dense in (True, False):
        leaves = {name: to_thd(t).detach().clone().requires_grad_(True) for name, t in tensors.items()}
        z = z_store[:, : case.HV].contiguous() if dense else z_store[:, : case.HV]
        dO = do_store[:, : case.HO].contiguous() if dense else do_store[:, : case.HO]
        assert dense or not (z.is_contiguous() or dO.is_contiguous())
        z = z.detach().requires_grad_(True)
        with waive_unsupported(backend, variant):
            o, _ = pinned_op(backend, variant)(*leaves.values(), case.cu, *params.values(), z=z)
            grads = torch.autograd.grad(o, list(leaves.values()) + [z], dO)
        results.append((o, grads))
    assert_bitwise("o", results[1][0], results[0][0])
    for name, got, want in zip(list(leaves) + ["z"], results[1][1], results[0][1]):
        assert_bitwise(f"d{name}", got, want)


@pytest.mark.parametrize("H,HK,HV,V", [(H, HK, HV, 128) for H, HK, HV in GQA_CONFIGS] + [(4, 4, 1, 64), (4, 1, 1, 64), (1, 2, 2, 64)])
@pytest.mark.parametrize("variant", VARIANTS)
def test_bwd_gqa_qk_l2norm(backend, variant, H, HK, HV, V):
    """The fused l2norm backward under GQA head folds; V = 64 at one fold of each kind."""
    if not grouped_bc_supported(variant, H, HK, HV):
        pytest.skip(f"{variant} groups B and C together and x carries every head")
    assert_bwd_parity(backend, make_case(variant, torch.bfloat16, T=192, H=H, HK=HK, HV=HV, V=V), l2norm=True)


@pytest.mark.parametrize("seq_lens", [[64, 192], [31, 63, 93, 123]], ids=["two", "ragged"])
@pytest.mark.parametrize("variant", VARIANTS)
def test_bwd_varlen(backend, variant, seq_lens):
    assert_bwd_parity(backend, make_case(variant, torch.bfloat16, seq_lens=seq_lens))


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("variant", VARIANTS)
def test_bwd_under_nonreentrant_activation_checkpoint(backend, variant):
    """Saved-tensor hooks may be unpacked only once during checkpoint replay."""
    case = make_case(variant, torch.bfloat16, T=128, H=1)
    leaves = [value.detach().clone().requires_grad_(True) for value in thd_tensors(case)]

    def forward(*values):
        output, _ = pinned_op(backend, variant)(*values, *op_tail(case))
        return output

    with waive_unsupported(backend, variant):
        output = torch.utils.checkpoint.checkpoint(
            forward,
            *leaves,
            use_reentrant=False,
        )
        output.float().square().mean().backward()

    assert all(value.grad is not None for value in leaves)


@pytest.mark.parametrize("l2norm", [False, True], ids=["plain", "l2norm"])
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("variant", VARIANTS)
def test_bwd_partial_final_chunk(backend, variant, l2norm):
    """One sequence four tokens past a 64-token chunk boundary."""
    assert_bwd_parity(backend, make_case(variant, torch.bfloat16, seq_lens=[68], H=1), l2norm=l2norm)


@pytest.mark.parametrize("variant", VARIANTS)
def test_bwd_zero_length_sequence(backend, variant):
    assert_bwd_parity(backend, make_case(variant, torch.bfloat16, seq_lens=[64, 0, 128]))


@pytest.mark.parametrize("variant", VARIANTS)
def test_bwd_initial_state(backend, variant):
    assert_bwd_parity(backend, make_case(variant, torch.bfloat16, T=128), use_initial_state=True)


@pytest.mark.parametrize("variant", VARIANTS)
def test_bwd_long_initial_state_matches_invariant(backend, variant):
    """Backward on a long single sequence with an initial state matches the ``batch_invariant`` run."""
    case = make_case(variant, torch.bfloat16, B=1, T=LONG_T)
    set_seed(SEED + 1)
    state0 = torch.randn(case.N, case.HO, case.V, case.K, device="cuda", dtype=torch.float32) * 0.05
    tensors = case_tensors(case)
    dO, grads = None, {}
    for tag, kw in (("default", {}), ("invariant", {"batch_invariant": True})):
        leaves = [to_thd(t).detach().clone().requires_grad_(True) for t in tensors.values()]
        s0 = state0.detach().clone().requires_grad_(True)
        with waive_unsupported(backend, variant):
            o, _ = pinned_op(backend, variant)(*leaves, *op_tail(case), initial_state=s0, output_final_state=True, **kw)
            if dO is None:
                dO = torch.randn_like(o)
            # Inside the waiver, matching test_bwd_long_d_final_state_matches_invariant: a
            # forward-only backend (hopper) serves the forward and declines the
            # backward, which is a waive, not a failure.
            grads[tag] = torch.autograd.grad([o], leaves + [s0], [dO])
    for name, got, want in zip(list(tensors) + ["initial_state"], grads["default"], grads["invariant"]):
        assert_rms_close(f"d{name} default-vs-invariant", got, want.float(), BWD_TOL[torch.bfloat16])


@pytest.mark.parametrize("V", [128, 64])
@pytest.mark.parametrize("variant", VARIANTS)
def test_bwd_long_d_final_state_matches_invariant(backend, variant, V):
    """Backward on a long single sequence with a final-state gradient matches the ``batch_invariant`` run."""
    case = make_case(variant, torch.bfloat16, B=1, T=LONG_T, V=V)
    set_seed(SEED + 1)
    state0 = torch.randn(case.N, case.HO, case.V, case.K, device="cuda", dtype=torch.float32) * 0.05
    tensors = case_tensors(case)
    dO, dFinal, grads = None, None, {}
    for tag, kw in (("default", {}), ("invariant", {"batch_invariant": True})):
        leaves = [to_thd(t).detach().clone().requires_grad_(True) for t in tensors.values()]
        s0 = state0.detach().clone().requires_grad_(True)
        with waive_unsupported(backend, variant):
            o, final_state = pinned_op(backend, variant)(*leaves, *op_tail(case), initial_state=s0, output_final_state=True, **kw)
            if dO is None:
                dO = torch.randn_like(o)
                dFinal = torch.randn_like(final_state) * 0.05
            grads[tag] = torch.autograd.grad([o, final_state], leaves + [s0], [dO, dFinal])
    for name, got, want in zip(list(tensors) + ["initial_state"], grads["default"], grads["invariant"]):
        assert_rms_close(f"d{name} default-vs-invariant", got, want.float(), BWD_TOL[torch.bfloat16])


@pytest.mark.parametrize("variant", VARIANTS)
def test_bwd_d_final_state(backend, variant):
    assert_bwd_parity(backend, make_case(variant, torch.bfloat16, T=128), use_initial_state=True, use_dfs=True)


@pytest.mark.parametrize("variant", VARIANTS)
def test_bwd_d_final_state_partial_chunk(backend, variant):
    assert_bwd_parity(backend, make_case(variant, torch.bfloat16, T=251), use_dfs=True)


@pytest.mark.parametrize("variant", VARIANTS)
def test_bwd_scale(backend, variant):
    """A non-default scale reaches the backward path."""
    assert_bwd_parity(backend, make_case(variant, torch.bfloat16, T=128), scale=1.0)


@pytest.mark.parametrize("variant", VARIANTS)
def test_bwd_qk_l2norm(backend, variant):
    """dQ/dK must include the in-kernel normalization's own backward."""
    assert_bwd_parity(backend, make_case(variant, torch.bfloat16, T=128), l2norm=True)


@pytest.mark.parametrize("variant", VARIANTS)
def test_bwd_qk_l2norm_small_rows(backend, variant):
    """dQ/dK on rows whose squared norm sits near L2_NORM_EPS, where ``y = x * inv`` is not a unit vector."""
    case = make_case(variant, torch.bfloat16, T=128)
    for x in (case.q, case.k):
        x[:, 0::4] *= 1e-4
        x[:, 1::4] *= 1e-5
    assert_bwd_parity(backend, case, l2norm=True)


@pytest.mark.parametrize("variant", VARIANTS)
def test_bwd_no_decay_gate_grad_floor(backend, variant):
    """Alpha off; the gate gradients at half the data budget, the data gradients at full tolerance."""
    assert_bwd_parity(backend, make_case(variant, torch.bfloat16, T=192, alpha=False), gate_grad_tol=2e-2)


MODEL_GATE_LO = math.exp(-5.0)  # alpha at gate_lower_bound = -5, the model gate range


@pytest.mark.parametrize("variant", CHANNEL_VARIANTS)
def test_bwd_model_gate_range_bf16(backend, variant):
    """The per-channel gate with alpha down to exp(-5)."""
    assert_bwd_parity(backend, make_case(variant, torch.bfloat16, T=128, lo=MODEL_GATE_LO))


@pytest.mark.parametrize("variant", VARIANTS)
def test_bwd_with_checkpoints(backend, variant):
    """The checkpoint dump is non-differentiable and must not block backward."""
    ckpt = CHUNK[variant]
    case = make_case(variant, torch.bfloat16, T=4 * ckpt)
    args = thd_tensors(case)
    q_t, g_t = args[0].requires_grad_(True), args[3].requires_grad_(True)
    with waive_unsupported(backend, variant):
        o, fs, state_checkpoints = pinned_op(backend, variant)(*args, *op_tail(case), output_final_state=True, checkpoint_every_n_tokens=ckpt * case.n)
        assert not state_checkpoints.requires_grad
        (o.sum() + fs.sum()).backward()
    for name, t in (("q", q_t), ("g", g_t)):
        assert t.grad is not None and torch.isfinite(t.grad).all(), f"bad grad for {name}"
    # the same run without checkpoints must match
    ref_args = thd_tensors(case)
    q_ref, g_ref = ref_args[0].requires_grad_(True), ref_args[3].requires_grad_(True)
    with waive_unsupported(backend, variant):
        o_ref, fs_ref = pinned_op(backend, variant)(*ref_args, *op_tail(case), output_final_state=True)
        (o_ref.sum() + fs_ref.sum()).backward()
    assert_rms_close("o", o, o_ref, FWD_TOL[case.dtype])
    assert_rms_close("final_state", fs, fs_ref, STATE_TOL[case.dtype])
    for name, t, r in (("q", q_t, q_ref), ("g", g_t, g_ref)):
        assert_rms_close(f"d{name}", t.grad.float(), r.grad.float(), BWD_TOL[case.dtype])
