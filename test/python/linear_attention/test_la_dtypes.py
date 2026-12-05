# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Linear-attention ops: gate, beta and state dtypes, and input layouts."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
cudnn = pytest.importorskip("cudnn")

from .la_common import (  # noqa: E402
    BWD_TOL,
    CUTILE_VARIANTS,
    DEFAULT_V,
    DTYPE_IDS,
    FP8_MAX,
    FP8_STATE_DTYPES,
    FP8_TOL_SCALE,
    FWD_TOL,
    LEAF_NAMES,
    LONG_T,
    NO_BETA_VARIANTS,
    OP_NAMES,
    SCALAR_BETA_VARIANTS,
    SEED,
    STATE_DTYPES,
    STATE_TOL,
    VARIANTS,
    assert_bitwise,
    assert_bwd_parity,
    assert_fwd_parity,
    assert_rms_close,
    bits,
    case_tensors,
    gate_mode_case,
    make_case,
    op_tail,
    pinned_op,
    random_state,
    raw_bwd_args,
    raw_bwd_d_state,
    reference,
    run_fwd,
    set_seed,
    thd_tensors,
    to_thd,
    waive_declined,
    waive_unsupported,
)

pytestmark = [
    pytest.mark.L0,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA"),
]


# ---------------------------------------------------------------------------
# Dtype surface (gate / beta / state widths, and the caches keyed on them)
# ---------------------------------------------------------------------------


def gate_dtype_pair(variant, gate_dtype, io_dtype=torch.bfloat16, **case_kw):
    """One case with a 16-bit gate and its EXACT fp32 twin (same values, wider
    storage)."""
    case = make_case(variant, io_dtype, **case_kw)
    g16 = case.gates["g"].to(gate_dtype)
    wide = case.clone(gates=dict(case.gates, g=g16.float()))
    narrow = case.clone(gates=dict(case.gates, g=g16))
    return narrow, wide


@pytest.mark.parametrize("gate_dtype", [torch.bfloat16, torch.float16], ids=DTYPE_IDS.get)
@pytest.mark.parametrize("T", [128, LONG_T])
@pytest.mark.parametrize("variant", VARIANTS)
def test_fwd_gate_16bit(backend, variant, T, gate_dtype):
    """LONG_T also drives the 16-bit gate through the long-sequence path."""
    narrow, wide = gate_dtype_pair(variant, gate_dtype, T=T, H=2)
    assert narrow.gates["g"].dtype == gate_dtype
    o16, fs16 = run_fwd(backend, narrow, output_final_state=True)
    o32, fs32 = run_fwd(backend, wide, output_final_state=True)
    assert_bitwise("o", o16, o32)
    assert_bitwise("final_state", fs16, fs32)
    assert_fwd_parity(backend, narrow)


@pytest.mark.parametrize("gate_dtype", [torch.bfloat16, torch.float16], ids=DTYPE_IDS.get)
@pytest.mark.parametrize("V", [128, 64])
@pytest.mark.parametrize("variant", VARIANTS)
def test_fwd_gate_16bit_varlen(backend, variant, gate_dtype, V):
    narrow, wide = gate_dtype_pair(variant, gate_dtype, seq_lens=[96, 32, 160, 1, 511], V=V)
    o16, _ = run_fwd(backend, narrow)
    o32, _ = run_fwd(backend, wide)
    assert_bitwise("o", o16, o32)
    assert_fwd_parity(backend, narrow)


@pytest.mark.parametrize("gate_dtype", [torch.bfloat16, torch.float16], ids=DTYPE_IDS.get)
@pytest.mark.parametrize("variant", VARIANTS)
def test_bwd_gate_16bit(backend, variant, gate_dtype):
    """dG leaves in the gate's own dtype, as the forward takes it."""
    narrow, _ = gate_dtype_pair(variant, gate_dtype, T=256, H=2)
    assert_bwd_parity(backend, narrow, gate_grad_tol=8e-2)


@pytest.mark.parametrize("gate_dtype", [torch.float32, torch.bfloat16, torch.float16], ids=DTYPE_IDS.get)
@pytest.mark.parametrize("variant", VARIANTS)
def test_bwd_gate_grad_dtype(backend, variant, gate_dtype):
    """The gate gradient comes back at the gate's dtype, carrying the same
    values as the exact fp32-gate twin (the gate is widened on load)."""
    case = make_case(variant, torch.bfloat16, T=128, H=2, gate_dtype=gate_dtype)
    set_seed(SEED + 6)
    dO = torch.randn(case.T, case.HO, case.V, device="cuda", dtype=case.dtype)
    grads = {}
    for arm, g in (("narrow", case.gates["g"]), ("wide", case.gates["g"].float())):
        tensors = dict(case_tensors(case), g=g)
        leaves = {name: to_thd(t).detach().clone().requires_grad_(True) for name, t in tensors.items()}
        with waive_unsupported(backend, variant):
            o, _ = pinned_op(backend, variant)(*leaves.values(), *op_tail(case), output_final_state=True)
            (grads[arm],) = torch.autograd.grad(o, [leaves["g"]], dO)
    assert grads["narrow"].dtype == gate_dtype, f"dG is {grads['narrow'].dtype}, gate is {gate_dtype}"
    assert torch.isfinite(grads["narrow"]).all()
    assert_rms_close("dG", grads["narrow"].float(), grads["wide"].float(), BWD_TOL[case.dtype])


@pytest.mark.parametrize("gate_dtype", [torch.bfloat16, torch.float16], ids=DTYPE_IDS.get)
@pytest.mark.parametrize("variant", VARIANTS)
def test_gate_16bit_safe_gate(backend, variant, gate_dtype):
    """Safe-gate takes the gate as raw logits, and its d_a_log / d_dt_bias
    reduction reads the raw gate again in the post-pass."""
    case, kw, _ = gate_mode_case(make_case(variant, torch.bfloat16, T=256), "safe")
    g16 = case.gates["g"].to(gate_dtype)
    o16, fs16 = run_fwd(backend, case.clone(gates=dict(case.gates, g=g16)), output_final_state=True, **kw)
    o32, fs32 = run_fwd(backend, case.clone(gates=dict(case.gates, g=g16.float())), output_final_state=True, **kw)
    assert_bitwise("o", o16, o32)
    assert_bitwise("final_state", fs16, fs32)


@pytest.mark.parametrize("gate_dtype", [torch.float32, torch.bfloat16, torch.float16], ids=DTYPE_IDS.get)
@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_bwd_meta_dtypes_match_eager(backend, variant, gate_dtype):
    """The register_fake kernel must declare the dtypes the op really allocates,
    or AOTAutograd traces the wrong gradient dtype."""
    from torch._subclasses.fake_tensor import FakeTensorMode

    case = make_case(variant, torch.bfloat16, T=128, H=2, gate_dtype=gate_dtype)
    name = OP_NAMES[variant]
    dO = torch.randn(case.T, case.HO, case.V, device="cuda", dtype=case.dtype)
    args, kw = raw_bwd_args(case, dO)
    state0 = (torch.randn(case.N, case.HO, case.V, case.K, device="cuda") * 0.05).to(torch.bfloat16)
    kw.update(initial_state=state0, d_final_state=state0.clone())
    bwd = getattr(torch.ops.cudnn, name + "_bwd")
    with waive_declined(f"{variant} with a bf16 state"):
        eager = bwd(*args, **kw)
        with FakeTensorMode(allow_non_fake_inputs=True):
            meta = bwd(*args, **kw)
    got = [(i, e.dtype, m.dtype) for i, (e, m) in enumerate(zip(eager, meta)) if e.dtype != m.dtype]
    assert not got, f"meta/eager dtype mismatch at output indices {got}"


@pytest.mark.parametrize("io_dtype", [torch.float16], ids=DTYPE_IDS.get)
@pytest.mark.parametrize("gate_dtype", [torch.bfloat16, torch.float16], ids=DTYPE_IDS.get)
@pytest.mark.parametrize("variant", VARIANTS)
def test_fwd_gate_16bit_io_cross(backend, variant, gate_dtype, io_dtype):
    """The gate dtype is independent of the io dtype: both gate dtypes under fp16 io (bf16 io is test_fwd_gate_16bit)."""
    narrow, wide = gate_dtype_pair(variant, gate_dtype, io_dtype=io_dtype, T=256, H=2)
    o16, fs16 = run_fwd(backend, narrow, output_final_state=True)
    o32, fs32 = run_fwd(backend, wide, output_final_state=True)
    assert_bitwise("o", o16, o32)
    assert_bitwise("final_state", fs16, fs32)


@pytest.mark.parametrize("beta_dtype", [torch.float32, torch.bfloat16, torch.float16], ids=DTYPE_IDS.get)
@pytest.mark.parametrize("V", [128, 64])
@pytest.mark.parametrize("variant", SCALAR_BETA_VARIANTS)
def test_fwd_beta_dtype(backend, variant, beta_dtype, V):
    """beta is accepted at fp32 or the io dtype and widened on the scalar load,
    so a 16-bit beta and its exact fp32 twin must agree bit for bit."""
    case = make_case(variant, torch.bfloat16 if beta_dtype == torch.float32 else beta_dtype, T=256, H=2, V=V)
    b16 = case.gates["beta"].to(beta_dtype)
    narrow = case.clone(gates=dict(case.gates, beta=b16))
    wide = case.clone(gates=dict(case.gates, beta=b16.float()))
    o16, fs16 = run_fwd(backend, narrow, output_final_state=True)
    o32, fs32 = run_fwd(backend, wide, output_final_state=True)
    assert_bitwise("o", o16, o32)
    assert_bitwise("final_state", fs16, fs32)
    assert_fwd_parity(backend, narrow)


@pytest.mark.parametrize("beta_dtype", [torch.float32, torch.bfloat16], ids=DTYPE_IDS.get)
@pytest.mark.parametrize("variant", SCALAR_BETA_VARIANTS)
def test_bwd_beta_grad_dtype(backend, variant, beta_dtype):
    """dBeta leaves in beta's own dtype and carries the same values as the
    fp32-beta twin."""
    case = make_case(variant, torch.bfloat16, T=128, H=2, beta_dtype=beta_dtype)
    set_seed(SEED + 5)
    dO = torch.randn(case.T, case.HO, case.V, device="cuda", dtype=case.dtype)
    grads = {}
    for arm, beta in (("narrow", case.gates["beta"]), ("wide", case.gates["beta"].float())):
        leaves = {name: to_thd(t).detach().clone().requires_grad_(True) for name, t in (("q", case.q), ("g", case.gates["g"]), ("beta", beta))}
        args = thd_tensors(case)
        args[0], args[3], args[4] = leaves["q"], leaves["g"], leaves["beta"]
        with waive_unsupported(backend, variant):
            o, _ = pinned_op(backend, variant)(*args, *op_tail(case))
            (grads[arm],) = torch.autograd.grad(o, [leaves["beta"]], dO)
    assert grads["narrow"].dtype == beta_dtype, f"dBeta is {grads['narrow'].dtype}, beta is {beta_dtype}"
    assert torch.isfinite(grads["narrow"]).all()
    assert_rms_close("dBeta", grads["narrow"].float(), grads["wide"].float(), BWD_TOL[case.dtype])


@pytest.mark.parametrize("state_dtype", STATE_DTYPES, ids=DTYPE_IDS.get)
@pytest.mark.parametrize("variant", VARIANTS)
def test_fwd_state_dtype(backend, variant, state_dtype):
    """A bf16 or fp16 initial_state; final_state comes back in initial_state's
    dtype and matches the reference."""
    assert_fwd_parity(backend, make_case(variant, torch.bfloat16, T=256), use_initial_state=True, state_dtype=state_dtype)


@pytest.mark.parametrize("K,V", [(64, 128), (128, 64), (128, 128)])
@pytest.mark.parametrize("state_dtype", FP8_STATE_DTYPES, ids=DTYPE_IDS.get)
@pytest.mark.parametrize("variant", VARIANTS)
def test_fwd_state_dtype_fp8(backend, variant, state_dtype, K, V):
    """An fp8 initial_state (e4m3fn or e5m2): final_state comes back in the same dtype and matches the fp64 reference's final
    state rounded to that format within the fp8 tolerance; o matches at the io tolerance; a backward with an fp8 state is
    declined."""
    case = make_case(variant, torch.bfloat16, T=256, K=K, V=DEFAULT_V.get(variant, V))
    state0 = random_state(case, dtype=state_dtype)
    o, fs = run_fwd(backend, case, initial_state=state0, output_final_state=True)
    o_ref, fs_ref = reference(case, initial_state=state0)
    assert fs.dtype == state_dtype, f"final_state is {fs.dtype}, initial_state is {state_dtype}"
    assert_rms_close("o", o, o_ref, FWD_TOL[case.dtype])
    bound = FP8_MAX[state_dtype]
    assert_rms_close("final_state (both in fp8)", fs.float(), fs_ref.clamp(-bound, bound).to(state_dtype).float(), STATE_TOL[case.dtype] * FP8_TOL_SCALE)
    args = thd_tensors(case)
    leaves = [args[0].requires_grad_(True)]
    with pytest.raises((TypeError, cudnn.cudnnGraphNotSupportedError)):
        out = pinned_op(backend, variant)(*args, *op_tail(case), initial_state=state0, output_final_state=True)
        torch.autograd.grad([out[0]], leaves, [torch.randn_like(out[0])])


@pytest.mark.parametrize("state_dtype", FP8_STATE_DTYPES, ids=DTYPE_IDS.get)
@pytest.mark.parametrize("variant", VARIANTS)
def test_fwd_long_state_dtype_fp8(backend, variant, state_dtype):
    """An fp8 initial_state on a long single sequence: o and final_state match the reference as in the short case."""
    case = make_case(variant, torch.bfloat16, B=1, T=LONG_T)
    state0 = random_state(case, dtype=state_dtype)
    o, fs = run_fwd(backend, case, initial_state=state0, output_final_state=True)
    o_ref, fs_ref = reference(case, initial_state=state0)
    assert fs.dtype == state_dtype, f"final_state is {fs.dtype}, initial_state is {state_dtype}"
    assert_rms_close("o", o, o_ref, FWD_TOL[case.dtype])
    bound = FP8_MAX[state_dtype]
    assert_rms_close("final_state (both in fp8)", fs.float(), fs_ref.clamp(-bound, bound).to(state_dtype).float(), STATE_TOL[case.dtype] * FP8_TOL_SCALE)


@pytest.mark.parametrize(
    "state_dtype,V",
    [(torch.float32, 128), (torch.float32, 64), (torch.bfloat16, 128), (torch.float16, 128)],
    ids=["fp32-128", "fp32-64", "bf16-128", "fp16-128"],
)
@pytest.mark.parametrize("variant", VARIANTS)
def test_bwd_state_dtype(backend, variant, state_dtype, V):
    """A bf16 state pool drives a bf16 d_final_state into the kernel and a bf16
    d_initial_state out of it, with the reverse-scan accumulator still fp32."""
    assert_bwd_parity(backend, make_case(variant, torch.bfloat16, T=128, V=V), use_initial_state=True, state_dtype=state_dtype, use_dfs=True)


@pytest.mark.parametrize("state_dtype", STATE_DTYPES, ids=DTYPE_IDS.get)
@pytest.mark.parametrize("variant", VARIANTS)
def test_bwd_state_grad_dtype(backend, variant, state_dtype):
    """The state gradients ride the state's own dtype end to end, asserted on the
    raw op rather than through autograd."""
    case = make_case(variant, torch.bfloat16, T=128, H=2)
    state0 = (torch.randn(case.N, case.HO, case.V, case.K, device="cuda") * 0.05).to(state_dtype)
    args = thd_tensors(case)
    dO = torch.randn(case.T, case.HO, case.V, device="cuda", dtype=case.dtype)
    dfs = (torch.randn(case.N, case.HO, case.V, case.K, device="cuda") * 0.1).to(state_dtype)
    with waive_unsupported(backend, variant):
        o, fs = pinned_op(backend, variant)(*args, *op_tail(case), initial_state=state0, output_final_state=True)
        assert fs.dtype == state_dtype, f"final_state is {fs.dtype}"
        bwd_args, bwd_kw = raw_bwd_args(case, dO)
        out = getattr(torch.ops.cudnn, OP_NAMES[variant] + "_bwd")(*bwd_args, **bwd_kw, initial_state=state0, d_final_state=dfs)
    ds0 = raw_bwd_d_state(case, out)
    assert ds0.dtype == state_dtype, f"d_initial_state is {ds0.dtype}, initial_state is {state_dtype}"
    assert torch.isfinite(ds0).all()
    with waive_unsupported(backend, variant):
        wide = getattr(torch.ops.cudnn, OP_NAMES[variant] + "_bwd")(*bwd_args, **bwd_kw, initial_state=state0.float(), d_final_state=dfs.float())
    assert_rms_close("d_initial_state", ds0.float(), raw_bwd_d_state(case, wide).float(), BWD_TOL[case.dtype])
    assert_rms_close("dQ", out[0].float(), wide[0].float(), BWD_TOL[case.dtype])


@pytest.mark.parametrize("state_dtype", STATE_DTYPES, ids=DTYPE_IDS.get)
@pytest.mark.parametrize("variant", VARIANTS)
def test_bwd_zero_length_sequence_state_dtype(backend, variant, state_dtype):
    """An empty sequence takes the scalar pass-through branch of the state-gradient
    store."""
    case = make_case(variant, torch.bfloat16, seq_lens=[64, 0, 128])
    assert_bwd_parity(backend, case, use_initial_state=True, state_dtype=state_dtype, use_dfs=True)


@pytest.mark.parametrize("variant", VARIANTS)
def test_bwd_state_grad_dtype_must_match_state(backend, variant):
    """A d_final_state whose dtype disagrees with initial_state is rejected at
    the op."""
    case = make_case(variant, torch.bfloat16, T=128, H=2)
    state0 = (torch.randn(case.N, case.HO, case.V, case.K, device="cuda") * 0.05).to(torch.bfloat16)
    dO = torch.randn(case.T, case.HO, case.V, device="cuda", dtype=case.dtype)
    bwd = getattr(torch.ops.cudnn, OP_NAMES[variant] + "_bwd")
    dfs = torch.randn(case.N, case.HO, case.V, case.K, device="cuda", dtype=torch.float32) * 0.1
    bwd_args, bwd_kw = raw_bwd_args(case, dO)
    with pytest.raises(TypeError, match="one state dtype per kernel"):
        bwd(*bwd_args, **bwd_kw, initial_state=state0, d_final_state=dfs)


@pytest.mark.parametrize("variant", VARIANTS)
def test_bwd_do_dtype_must_match_io(backend, variant):
    """dO is declared at the io dtype on the graph, so a mismatched buffer is
    rejected at the op instead of being reinterpreted."""
    case = make_case(variant, torch.bfloat16, T=128, H=2)
    dO = torch.randn(case.T, case.HO, case.V, device="cuda", dtype=torch.float16)
    bwd = getattr(torch.ops.cudnn, OP_NAMES[variant] + "_bwd")
    bwd_args, bwd_kw = raw_bwd_args(case, dO)
    with pytest.raises(TypeError, match="dO|dy"):
        bwd(*bwd_args, **bwd_kw)


@pytest.mark.parametrize("variant", VARIANTS)
def test_bwd_state_grad_cache_separation(backend, variant):
    """Two state-gradient dtypes for one shape inside one process."""
    case = make_case(variant, torch.bfloat16, T=256, H=2)
    set_seed(SEED + 4)
    state = (torch.randn(case.N, case.HO, case.V, case.K, device="cuda") * 0.05).to(torch.bfloat16)
    dfs = (torch.randn(case.N, case.HO, case.V, case.K, device="cuda") * 0.1).to(torch.bfloat16)
    dO = torch.randn(case.T, case.HO, case.V, device="cuda", dtype=case.dtype)
    arms = []
    for narrow in (True, False):
        state0 = (state if narrow else state.float()).detach().clone().requires_grad_(True)
        leaves = {name: to_thd(t).detach().clone().requires_grad_(True) for name, t in case_tensors(case).items()}
        with waive_unsupported(backend, variant):
            o, fs = pinned_op(backend, variant)(*leaves.values(), *op_tail(case), initial_state=state0, output_final_state=True)
            grads = torch.autograd.grad([o, fs], [leaves["q"], state0], [dO, (dfs if narrow else dfs.float())])
        arms.append((grads[0], grads[1]))
    assert_bitwise("dQ", arms[0][0], arms[1][0])
    assert (arms[0][1].dtype, arms[1][1].dtype) == (torch.bfloat16, torch.float32)
    torch.testing.assert_close(arms[0][1].float(), arms[1][1], rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize("variant", VARIANTS)
def test_cu_seqlens_int64(backend, variant):
    """int64 cu_seqlens is a live cache-key element and produces the identical
    result."""
    narrow = make_case(variant, torch.bfloat16, seq_lens=[96, 32, 160, 1, 511], cu_dtype=torch.int32)
    wide = narrow.clone(cu=narrow.cu.to(torch.int64))
    o32, _ = run_fwd(backend, narrow)
    o64, _ = run_fwd(backend, wide)
    assert_bitwise("o", o64, o32)


@pytest.mark.parametrize("port", ["g", "beta", "initial_state", "cu"])
@pytest.mark.parametrize("variant", VARIANTS)
def test_dtype_cache_separation(backend, variant, port):
    """Two dtypes for the SAME port inside one process, over values that are
    numerically identical in both (narrowed first, then widened back)."""
    if port == "beta" and variant == "gdn2":
        pytest.skip("gdn2 pins beta to the io dtype, so it has no second dtype to collide with")
    if port == "beta" and variant in NO_BETA_VARIANTS:
        pytest.skip(f"{variant} has no beta port")
    case = make_case(variant, torch.bfloat16, T=256, H=2)
    set_seed(SEED + 3)
    state = (torch.randn(case.N, case.HO, case.V, case.K, device="cuda") * 0.05).to(torch.bfloat16)
    arms = []
    for narrow in (True, False):
        gates, state0 = dict(case.gates), state.float()
        if port == "g":
            g16 = case.gates["g"].to(torch.bfloat16)
            gates["g"] = g16 if narrow else g16.float()
        elif port == "beta":
            b16 = case.gates["beta"].to(torch.bfloat16)
            gates["beta"] = b16 if narrow else b16.float()
        elif port == "initial_state":
            state0 = state if narrow else state.float()
        cu = case.cu.to(torch.int64) if (port == "cu" and narrow) else case.cu.to(torch.int32)
        arms.append(run_fwd(backend, case.clone(gates=gates, cu=cu), initial_state=state0, output_final_state=True))
    assert_bitwise("o", arms[0][0], arms[1][0])
    if port == "initial_state":
        assert (arms[0][1].dtype, arms[1][1].dtype) == (torch.bfloat16, torch.float32)
    else:
        assert_bitwise("final_state", arms[0][1], arms[1][1])


# ---------------------------------------------------------------------------
# Layout (innermost-contiguous inputs; outer strides pass straight to the kernels)
# ---------------------------------------------------------------------------


def strided_copy(t):
    """A non-contiguous copy of ``t`` in the leading columns of a buffer with a
    doubled innermost extent; every outer stride changes while stride(-1) stays 1."""
    wide = torch.empty(*t.shape[:-1], 2 * t.shape[-1], device=t.device, dtype=t.dtype)
    view = wide[..., : t.shape[-1]]
    view.copy_(t)
    assert view.stride(-1) == 1 and not view.is_contiguous()
    return view


def fused_qkv_views(case):
    """q/k/v as slices of one fused projection buffer per timeline; innermost-contiguous,
    never whole-tensor contiguous."""
    tensors = {"q": to_thd(case.q), "k": to_thd(case.k), "v": to_thd(case.v)}
    views = {}
    for rows in sorted({t.shape[0] for t in tensors.values()}):
        group = {name: t for name, t in tensors.items() if t.shape[0] == rows}
        widths = [t.shape[1] * t.shape[2] for t in group.values()]
        fused = torch.empty(rows, sum(widths) + (widths[0] if len(group) == 1 else 0), device="cuda", dtype=case.dtype)
        base = 0
        for (name, t), width in zip(group.items(), widths):
            view = fused[:, base : base + width].unflatten(-1, t.shape[1:])
            view.copy_(t)
            assert view.stride(-1) == 1 and not view.is_contiguous()
            views[name] = view
            base += width
    return [views["q"], views["k"], views["v"]]


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("variant", VARIANTS)
def test_fwd_innermost_contiguous_inputs(backend, variant):
    """Fused-projection q/k/v slices, strided gates and a strided initial state
    match the contiguous run bitwise."""
    case = make_case(variant, torch.bfloat16, seq_lens=[192, 251])
    set_seed(SEED + 1)
    state0 = torch.randn(case.N, case.HO, case.V, case.K, device="cuda", dtype=torch.float32) * 0.05
    o_ref, fs_ref = run_fwd(backend, case, initial_state=state0, output_final_state=True)
    args = fused_qkv_views(case) + [strided_copy(to_thd(case.gates[name])) for name in LEAF_NAMES[variant][3:]]
    with waive_unsupported(backend, variant):
        o, fs = pinned_op(backend, variant)(*args, *op_tail(case), initial_state=strided_copy(state0), output_final_state=True)
    assert torch.equal(bits(o), bits(o_ref)), "strided inputs changed o"
    assert torch.equal(bits(fs), bits(fs_ref)), "strided inputs changed final_state"


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("variant", VARIANTS)
def test_bwd_innermost_contiguous_inputs(backend, variant):
    """Backward from strided leaves and a strided incoming dO matches the
    contiguous run bitwise for every gradient."""
    case = make_case(variant, torch.bfloat16, seq_lens=[192, 251])
    gate_names = list(LEAF_NAMES[variant][3:])

    def grads_from(leaves, dO):
        with waive_unsupported(backend, variant):
            o, _ = pinned_op(backend, variant)(*leaves, *op_tail(case))
            return torch.autograd.grad([o], leaves, [dO])

    set_seed(SEED + 3)
    dO = torch.randn(case.T, case.HO, case.V, device="cuda", dtype=case.dtype)
    contiguous = [to_thd(t).detach().clone() for t in (case.q, case.k, case.v)] + [to_thd(case.gates[n]).detach().clone() for n in gate_names]
    strided = fused_qkv_views(case) + [strided_copy(to_thd(case.gates[n])) for n in gate_names]
    grads_c = grads_from([t.requires_grad_(True) for t in contiguous], dO)
    grads_s = grads_from([t.requires_grad_(True) for t in strided], strided_copy(dO))
    for name, gc, gs in zip(["q", "k", "v", *gate_names], grads_c, grads_s):
        assert torch.equal(bits(gc), bits(gs)), f"d{name} differs between contiguous and strided inputs"


@pytest.mark.parametrize("backend", ["cutile"], indirect=True)
@pytest.mark.parametrize("variant", CUTILE_VARIANTS)
def test_cutile_rejects_strided_inputs(backend, variant):
    """The cuTile backend raises its contract error on a strided buffer instead
    of reading the padding or copying."""
    case = make_case(variant, torch.bfloat16, T=64)
    args = thd_tensors(case)
    args[0] = strided_copy(args[0])
    with waive_unsupported(backend, variant):
        with pytest.raises(ValueError, match="must be contiguous"):
            pinned_op(backend, variant)(*args, *op_tail(case))


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("variant", VARIANTS)
def test_frost_rejects_views_off_the_16_byte_pitch(backend, variant):
    """A THD view whose row pitch is not a multiple of 16 bytes is refused (TMA needs aligned outer strides) instead of
    being read at a truncated pitch."""
    case = make_case(variant, torch.bfloat16, T=64)
    args = thd_tensors(case)
    wide = torch.empty(args[2].shape[0], args[2].shape[1] * args[2].shape[2] + 4, device="cuda", dtype=args[2].dtype)
    args[2] = wide[:, :-4].view(args[2].shape).copy_(args[2])
    with waive_unsupported(backend, variant):
        with pytest.raises(ValueError, match="16-byte aligned"):
            pinned_op(backend, variant)(*args, *op_tail(case))
