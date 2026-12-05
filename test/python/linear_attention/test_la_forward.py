# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Linear-attention ops: the backend pin, forward parity with the fp64 references, ``torch.compile`` and argument validation."""

from __future__ import annotations

import math

import pytest

torch = pytest.importorskip("torch")
cudnn = pytest.importorskip("cudnn")

import torch.nn.functional as F  # noqa: E402
from .la_common import (  # noqa: E402
    BETA_VARIANTS,
    Backend,
    CHUNK,
    CUTILE_VARIANTS,
    DTYPE_IDS,
    EDGE_LENS,
    FWD_TOL,
    HEAD_CONFIGS,
    HEAD_CONFIGS_SMALL,
    LONG_T,
    RAGGED_SEQ_LENS,
    SCALAR_GATE_VARIANTS,
    SEED,
    STATE_TOL,
    VARIANTS,
    assert_bitwise,
    assert_bwd_parity,
    assert_fwd_parity,
    assert_rms_close,
    case_tensors,
    clear_caches,
    make_case,
    op,
    op_args,
    op_tail,
    pinned_op,
    reference,
    run_fwd,
    set_seed,
    thd_tensors,
    waive_declined,
    waive_unsupported,
    window,
)

pytestmark = [
    pytest.mark.L0,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA"),
]


# ---------------------------------------------------------------------------
# Backend pin seam
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("variant", VARIANTS)
def test_plan_name_pins_the_backend(backend, variant):
    """The named plan serves the graph (a decline waives); a plan name no plan
    carries raises instead of falling back to default routing."""
    case = make_case(variant, torch.bfloat16, T=4 * CHUNK[variant])
    with waive_unsupported(backend, variant):
        pinned_op(backend, variant)(*op_args(case))
    with pytest.raises(cudnn.cudnnGraphNotSupportedError):
        op(variant)(*op_args(case), plan_name=f"{variant}_{backend.name}_absent")


@pytest.mark.parametrize("variant", CUTILE_VARIANTS)
def test_default_engine_is_frost(variant):
    """Unpinned GDN/KDA graphs run FROST on SM100 / SM103 / SM107, where the cuTile engines also accept them.

    The family factories' candidate order gives this today, and it is measured rather than incidental: reordering
    them, a new engine or a family hook must keep it or bring its own B200 measurement.
    """
    major, minor = torch.cuda.get_device_capability()
    if not (major == 10 and minor in (0, 3, 7)):
        pytest.skip("FROST LA serves SM100 / SM103 / SM107 only")
    clear_caches()
    try:
        case = make_case(variant, torch.bfloat16, T=4 * CHUNK[variant])
        with waive_declined(f"default {variant}"):
            default = op(variant)(*op_args(case))
        pinned = pinned_op(Backend("frost"), variant)(*op_args(case))
        for name, got, want in zip(("o", "final_state"), default, pinned):
            assert_bitwise(f"default engine {name}", got, want)
    finally:
        clear_caches()


# ---------------------------------------------------------------------------
# Forward parity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("H,HV", HEAD_CONFIGS)
@pytest.mark.parametrize("B,T", [(1, 64), (1, 128), (2, 256)])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=DTYPE_IDS.get)
@pytest.mark.parametrize("variant", VARIANTS)
def test_fwd_basic(backend, variant, dtype, B, T, H, HV):
    if dtype == torch.float16 and (H, HV) not in HEAD_CONFIGS_SMALL:
        pytest.skip("fp16 runs the small head matrix")
    if (B, T) != (2, 256) and (H, HV) not in HEAD_CONFIGS_SMALL:
        pytest.skip("the full head matrix runs the two-sequence length")
    if backend.name == "cutile" and (H, HV) not in HEAD_CONFIGS_SMALL:
        pytest.skip("cuTile autotunes per shape; the small head matrix covers it")
    case = make_case(variant, dtype, B=B, T=T, H=H, HV=HV)
    assert_fwd_parity(backend, case)


@pytest.mark.parametrize("alpha,beta,w", [(True, False, True), (False, True, True), (True, True, False)], ids=["no_beta", "no_alpha", "no_w"])
@pytest.mark.parametrize("variant", VARIANTS)
def test_fwd_gate_combinations(backend, variant, alpha, beta, w):
    if variant not in SCALAR_GATE_VARIANTS and not alpha:
        pytest.skip("the delta-rule inverse needs decay")
    if variant != "gdn2" and not w:
        pytest.skip("w is a GDN-2 gate")
    case = make_case(variant, torch.bfloat16, T=192, alpha=alpha, beta=beta, w=w)
    assert_fwd_parity(backend, case)


@pytest.mark.parametrize("scale", [0.5, 1.0, None], ids=["half", "one", "auto"])
@pytest.mark.parametrize("variant", VARIANTS)
def test_fwd_scale(backend, variant, scale):
    case = make_case(variant, torch.bfloat16, T=192)
    assert_fwd_parity(backend, case, scale=scale)


@pytest.mark.parametrize("variant", VARIANTS)
def test_fwd_default_scale_matches_explicit(backend, variant):
    case = make_case(variant, torch.bfloat16, T=128)
    o_default, _ = run_fwd(backend, case)
    o_explicit, _ = run_fwd(backend, case, scale=1.0 / math.sqrt(case.K))
    torch.testing.assert_close(o_default, o_explicit)


@pytest.mark.parametrize("T", EDGE_LENS)
@pytest.mark.parametrize("variant", VARIANTS)
def test_fwd_seqlen_edges(backend, variant, T):
    """Lengths straddling the kernels' chunk boundaries (16 and 64)."""
    case = make_case(variant, torch.bfloat16, T=T)
    assert_fwd_parity(backend, case)


@pytest.mark.parametrize("H,HV", [(1, 1), (2, 4)])
@pytest.mark.parametrize("seq_lens", RAGGED_SEQ_LENS, ids=lambda sl: f"{len(sl)}seqs_{sum(sl)}tok")
@pytest.mark.parametrize("variant", VARIANTS)
def test_fwd_varlen_ragged(backend, variant, seq_lens, H, HV):
    if (H, HV) == (1, 1) and seq_lens not in ([96, 32, 160, 1], [7] * 24 + [1] * 8):
        pytest.skip("the single-head pair runs the two boundary-dense shapes")
    case = make_case(variant, torch.bfloat16, seq_lens=seq_lens, H=H, HV=HV)
    assert_fwd_parity(backend, case)


@pytest.mark.parametrize("variant", VARIANTS)
def test_fwd_many_short_sequences(backend, variant):
    """A 200-sequence packed batch matches the same sequences run one by one."""
    T = 33
    case = make_case(variant, torch.bfloat16, seq_lens=[T] * 200)
    o, fs = run_fwd(backend, case, output_final_state=True)
    for i in (0, 1, 99, 199):
        sl = slice(T * i, T * (i + 1))
        with waive_unsupported(backend, variant):
            o_i, fs_i = pinned_op(backend, variant)(*op_args(case, window=(sl.start, sl.stop)), output_final_state=True)
        assert_rms_close(f"o[seq {i}]", o[sl], o_i.float(), FWD_TOL[torch.bfloat16])
        assert_rms_close(f"final_state[seq {i}]", fs[i], fs_i[0].float(), STATE_TOL[torch.bfloat16])


@pytest.mark.parametrize("variant", VARIANTS)
def test_fwd_zero_length_sequences(backend, variant):
    """Empty sequences must not perturb their neighbors; their state rows stay
    zero (or pass the initial state through when one is given)."""
    case = make_case(variant, torch.bfloat16, seq_lens=[64, 128])
    o_base, fs_base = run_fwd(backend, case, output_final_state=True)
    cu = torch.tensor([0, 64, 64, 192, 192], dtype=torch.int32, device="cuda")
    o, fs = run_fwd(backend, case, cu=cu, output_final_state=True)
    torch.testing.assert_close(o, o_base, atol=1e-3, rtol=1e-3)
    torch.testing.assert_close(fs[0], fs_base[0], atol=1e-3, rtol=1e-3)
    torch.testing.assert_close(fs[2], fs_base[1], atol=1e-3, rtol=1e-3)
    assert (fs[1] == 0).all() and (fs[3] == 0).all(), "zero-length sequence states must stay zero"
    state0 = torch.randn(4, case.HO, case.V, case.K, device="cuda", dtype=torch.float32) * 0.05
    o, fs_state0 = run_fwd(backend, case, cu=cu, initial_state=state0, output_final_state=True)
    torch.testing.assert_close(fs_state0[1], state0[1], atol=0.0, rtol=0.0)
    torch.testing.assert_close(fs_state0[3], state0[3], atol=0.0, rtol=0.0)


@pytest.mark.parametrize("T", [128, 251])
@pytest.mark.parametrize("variant", VARIANTS)
def test_fwd_initial_state(backend, variant, T):
    case = make_case(variant, torch.bfloat16, T=T)
    assert_fwd_parity(backend, case, use_initial_state=True)


@pytest.mark.parametrize("variant", VARIANTS)
def test_fwd_long_initial_state_matches_invariant(backend, variant):
    """With an initial state on a long single sequence, the default call and its ``batch_invariant`` run agree with each
    other and with the reference."""
    case = make_case(variant, torch.bfloat16, B=1, T=LONG_T)
    set_seed(SEED + 1)
    state0 = torch.randn(case.N, case.HO, case.V, case.K, device="cuda", dtype=torch.float32) * 0.05
    o_default, fs_default = run_fwd(backend, case, initial_state=state0, output_final_state=True)
    o_inv, fs_inv = run_fwd(backend, case, initial_state=state0, output_final_state=True, batch_invariant=True)
    assert_rms_close("o default-vs-invariant", o_default, o_inv.float(), FWD_TOL[torch.bfloat16])
    assert_rms_close("final_state default-vs-invariant", fs_default, fs_inv.float(), STATE_TOL[torch.bfloat16])
    o_ref, fs_ref = reference(case, initial_state=state0)
    assert_rms_close("o vs reference", o_default, o_ref, FWD_TOL[torch.bfloat16])
    assert_rms_close("final_state vs reference", fs_default, fs_ref, STATE_TOL[torch.bfloat16])


@pytest.mark.parametrize("T1,T2", [(128, 128), (64, 192), (192, 121)])
@pytest.mark.parametrize("variant", VARIANTS)
def test_fwd_chunked_prefill(backend, variant, T1, T2):
    """Two-phase prefill where phase 1's final state feeds phase 2; the
    concatenated output matches a single-shot reference."""
    case = make_case(variant, torch.bfloat16, B=2, T=T1 + T2)

    def run_phase(t0, t1, state0):
        return run_fwd(backend, window(case, t0, t1), initial_state=state0, output_final_state=True)

    o1, fs1 = run_phase(0, T1, None)
    o2, fs2 = run_phase(T1, T1 + T2, fs1)
    o = torch.cat([o1.reshape(case.B, T1, case.HO, case.V), o2.reshape(case.B, T2, case.HO, case.V)], dim=1)
    o_ref, fs_ref = reference(case)
    assert_rms_close("o", o, o_ref, 1.5 * FWD_TOL[case.dtype])
    assert_rms_close("final_state", fs2, fs_ref, 1.5 * STATE_TOL[case.dtype])


@pytest.mark.parametrize("variant", VARIANTS)
def test_fwd_packed_matches_per_sequence(backend, variant):
    B, T = 3, 128
    case = make_case(variant, torch.bfloat16, B=B, T=T)
    o, fs = run_fwd(backend, case, output_final_state=True)
    cu1 = torch.tensor([0, T], dtype=torch.int32, device="cuda")
    for b in range(B):
        args = [t[b] for t in case_tensors(case).values()]
        with waive_unsupported(backend, variant):
            o_b, fs_b = pinned_op(backend, variant)(*args, *op_tail(case, cu1), output_final_state=True)
        torch.testing.assert_close(o[b * T : (b + 1) * T], o_b)
        torch.testing.assert_close(fs[b], fs_b[0])


def correlated_keys_case(variant, dtype, *, T, H, seed=SEED + 7):
    """Keys of norm 0.9 sharing one direction per head, unit write strength, decay in [0.97, 1)."""
    case = make_case(variant, dtype, T=T, H=H, beta=False, lo=0.97)
    set_seed(seed)
    direction = F.normalize(torch.randn(1, 1, case.H, case.K, device="cuda"), dim=-1)
    k = 0.9 * F.normalize(direction + 0.002 * torch.randn_like(case.k, dtype=torch.float32), dim=-1)
    return case.clone(k=k.to(dtype))


@pytest.mark.parametrize("T", [256, 1024])
@pytest.mark.parametrize("variant", VARIANTS)
def test_fwd_bwd_correlated_keys(backend, variant, T, request):
    """Near-parallel keys with beta 1 condition the chunk factor I + L at its worst; the scalar-gate families hold
    twice the standard budget on this input (the saturated state leaves only small residuals to compare)."""
    if backend.name == "cutile" and variant in ("gdn", "kda"):
        # Kernel defects, not tolerance: the cuTile KDA forward returns 1e27 / NaN and the GDN dg lands at
        # rms 0.085 against the doubled 0.08 budget, on every backend version (9.24 through 9.28).
        request.node.add_marker(
            pytest.mark.xfail(
                strict=torch.cuda.get_device_capability() == (10, 0),
                raises=AssertionError,
                reason="cutile: KDA fwd non-finite O, GDN dg over budget on correlated keys (NVIDIA/cudnn-frontend#1160)",
            )
        )
    leaf_tol = None
    if backend.name == "hopper_cuda" and variant == "gdn":
        # dG on this input is a small difference of two large channel sums, and the sm90 kernels carry their chunk
        # factors and state snapshots in bf16. Measured on H100 against fp64, dG rms on this input is 0.088 (T=256) /
        # 0.108 (T=1024), over the doubled 0.08 budget. On a re-created input of the same construction, side by side:
        # this engine 0.076 / 0.113, cuTile 0.070 / 0.099 and FLA's Triton kernels 0.077 / 0.096, so the engine is the
        # highest of the three at T=1024. Only dG gets the wider bound: o, dq, dk, dv and dbeta stay on the budget
        # every backend holds, so a forward or any other gradient regression on this input still fails.
        leaf_tol = {"g": 0.13}
    case = correlated_keys_case(variant, torch.bfloat16, T=T, H=2)
    tol_scale = 2.0 if variant in SCALAR_GATE_VARIANTS else 1.0
    assert_fwd_parity(backend, case, tol_scale=tol_scale)
    assert_bwd_parity(backend, case, tol_scale=tol_scale, leaf_tol=leaf_tol)


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("variant", VARIANTS)
def test_fwd_multi_tile(backend, variant):
    """B*H well above the SM count, so each CTA walks several (b, h) tiles back
    to back."""
    case = make_case(variant, torch.bfloat16, B=8, T=192, H=64)
    assert_fwd_parity(backend, case)


@pytest.mark.parametrize("variant", VARIANTS)
def test_fwd_qk_l2norm(backend, variant):
    """In-kernel Q/K L2 norm matches the reference on pre-normalized inputs."""
    case = make_case(variant, torch.bfloat16, T=256)
    assert_fwd_parity(backend, case, l2norm=True)


@pytest.mark.parametrize("variant", VARIANTS)
def test_fwd_qk_l2norm_small_rows(backend, variant):
    """Rows whose squared norm sits near L2_NORM_EPS, where the epsilon is not negligible."""
    case = make_case(variant, torch.bfloat16, T=256)
    for x in (case.q, case.k):
        x[:, 0::4] *= 1e-4
        x[:, 1::4] *= 1e-5
    assert_fwd_parity(backend, case, l2norm=True)


@pytest.mark.parametrize("variant", VARIANTS)
def test_fwd_strong_decay_varlen(backend, variant):
    case = make_case(variant, torch.bfloat16, seq_lens=[100, 2048, 0, 517], lo=0.1 if variant in SCALAR_GATE_VARIANTS else 0.3)
    assert_fwd_parity(backend, case)


@pytest.mark.parametrize("variant", VARIANTS)
def test_fwd_output_contract(backend, variant):
    """O is io-dtype at HO heads; final_state is empty unless requested."""
    case = make_case(variant, torch.bfloat16, T=128, H=2, HV=4)
    o, fs = run_fwd(backend, case)
    assert o.shape == (case.T, case.HO, case.V) and o.dtype == case.dtype
    assert fs.numel() == 0
    o, fs = run_fwd(backend, case, output_final_state=True)
    assert fs.shape == (case.N, case.HO, case.V, case.K) and fs.dtype == torch.float32
    o_ref, fs_ref = reference(case)
    assert_rms_close("o", o, o_ref, FWD_TOL[case.dtype])
    assert_rms_close("final_state", fs, fs_ref, STATE_TOL[case.dtype])


# ---------------------------------------------------------------------------
# torch.compile
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("variant", VARIANTS)
def test_torch_compile_forward(backend, variant):
    case = make_case(variant, torch.bfloat16, T=128)
    with waive_unsupported(backend, variant):
        o_eager, _ = pinned_op(backend, variant)(*op_args(case))
        compiled = torch.compile(pinned_op(backend, variant), fullgraph=True)
        o_comp, _ = compiled(*op_args(case))
    torch.testing.assert_close(o_eager, o_comp)


# ---------------------------------------------------------------------------
# Argument validation (op-level contract; raises before engine selection)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_invalid_rank_raises(backend, variant):
    case = make_case(variant, torch.bfloat16, T=64)
    args = op_args(case)
    args[0] = case.q
    with pytest.raises(ValueError, match="THD"):
        op(variant)(*args)


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_invalid_qk_head_mismatch_raises(backend, variant):
    case = make_case(variant, torch.bfloat16, T=64, H=2)
    args = thd_tensors(case)
    args[1] = args[1][:, :1].contiguous()
    with pytest.raises(ValueError, match="head count"):
        op(variant)(*args, *op_tail(case))


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_invalid_gate_dtype_raises(backend, variant):
    """fp64 is rejected everywhere; fp32/bf16/fp16 gates are accepted everywhere."""
    case = make_case(variant, torch.bfloat16, T=64)

    def call(gate_dtype):
        args = thd_tensors(case)
        args[3] = args[3].to(gate_dtype)
        return op(variant)(*args, *op_tail(case))

    with pytest.raises((TypeError, KeyError)):
        call(torch.float64)
    for gate_dtype in (torch.float32, torch.bfloat16, torch.float16):
        with waive_declined(f"{variant} with a {gate_dtype} gate"):
            assert call(gate_dtype)[0].dtype == case.dtype


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_invalid_initial_state_count_raises(backend, variant):
    case = make_case(variant, torch.bfloat16, T=64)
    state0 = torch.zeros(3, case.HO, case.V, case.K, device="cuda", dtype=torch.float32)
    with pytest.raises(ValueError, match="initial"):
        op(variant)(*op_args(case), initial_state=state0)


@pytest.mark.parametrize("variant", BETA_VARIANTS)
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_invalid_safe_gate_args_raise(backend, variant):
    """safe_gate alone is valid (unit amplitude, zero bias); a gate parameter
    without safe_gate is not."""
    case = make_case(variant, torch.bfloat16, T=64)
    dt_shape = (case.HO,) if variant in SCALAR_GATE_VARIANTS else (case.HO, case.K)
    with pytest.raises(ValueError, match="require safe_gate=True"):
        op(variant)(*op_args(case), a_log=torch.zeros(case.HO, device="cuda"))
    with pytest.raises(ValueError, match="require safe_gate=True"):
        op(variant)(*op_args(case), dt_bias=torch.zeros(dt_shape, device="cuda"))


@pytest.mark.parametrize("variant", BETA_VARIANTS)
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_gate_domain_invalid_args_raise(backend, variant):
    """gate_domain is "log" or "linear", and "linear" does not combine with
    safe_gate (the safe-gate transform takes raw logits)."""
    case = make_case(variant, torch.bfloat16, T=64)
    with pytest.raises(ValueError, match="gate_domain"):
        op(variant)(*op_args(case), gate_domain="foo")
    with pytest.raises(ValueError, match="gate_domain"):
        op(variant)(*op_args(case), gate_domain="linear", safe_gate=True)
