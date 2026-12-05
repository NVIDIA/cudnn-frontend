# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Linear-attention ops: sub-token expansion (``num_householder``)."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
cudnn = pytest.importorskip("cudnn")
la_ops = pytest.importorskip("cudnn.linear_attention.ops")
graph_analyzer = pytest.importorskip("cudnn.linear_attention.graph_analyzer")

from .la_common import (  # noqa: E402
    BWD_TOL,
    CHUNK,
    DTYPE_IDS,
    FWD_TOL,
    HOUSEHOLDER_VARIANTS,
    L2_NORM_EPS,
    LEAF_NAMES,
    LONG_T,
    NO_BETA_VARIANTS,
    SEED,
    STATE_TOL,
    VARIANTS,
    assert_bitwise,
    assert_bwd_parity,
    assert_fwd_parity,
    assert_long_grads_close,
    assert_rms_close,
    grads_via_port,
    l2norm_ref,
    long_grads,
    make_case,
    op,
    op_args,
    op_tail,
    pinned_op,
    random_state,
    reference,
    run_fwd,
    run_summary,
    run_summary_bwd,
    set_seed,
    thd_tensors,
    to_thd,
    waive_unsupported,
)
from .reference_gdn import rms_ratio  # noqa: E402

pytestmark = [
    pytest.mark.L0,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA"),
]


# ---------------------------------------------------------------------------
# Sub-token expansion (num_householder)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n", (1, 2, 3))
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=DTYPE_IDS.get)
@pytest.mark.parametrize("variant", HOUSEHOLDER_VARIANTS)
def test_fwd_householder_count(backend, variant, dtype, n):
    """Every sub-token count, n = 1 included, matches the reference."""
    assert_fwd_parity(backend, make_case(variant, dtype, T=256, n=n))


@pytest.mark.parametrize("l2norm", [False, True], ids=["plain", "l2norm"])
@pytest.mark.parametrize("n", (2, 3, 4))
@pytest.mark.parametrize("V", [128, 64])
@pytest.mark.parametrize("variant", HOUSEHOLDER_VARIANTS)
def test_bwd_householder_count(backend, variant, V, n, l2norm):
    """n = 4 divides the 64-row chunk, so the final sub-token run lands at a different phase than n = 3."""
    assert_bwd_parity(backend, make_case(variant, torch.bfloat16, T=128, V=V, n=n), l2norm=l2norm)


@pytest.mark.parametrize("n", (2, 3))
@pytest.mark.parametrize("V", [128, 64])
@pytest.mark.parametrize("variant", HOUSEHOLDER_VARIANTS)
def test_fwd_householder_varlen_l2norm_state(backend, variant, V, n):
    """Ragged sequences with the in-kernel l2 norm and an initial state at two sub-token counts."""
    assert_fwd_parity(backend, make_case(variant, torch.bfloat16, seq_lens=[100, 156], V=V, n=n), l2norm=True, use_initial_state=True)


@pytest.mark.parametrize("variant", HOUSEHOLDER_VARIANTS)
def test_bwd_householder_ragged_l2norm(backend, variant):
    """Ragged final chunks on both timelines drive the fused-l2norm inv_q / inv_k tails."""
    assert_bwd_parity(backend, make_case(variant, torch.bfloat16, seq_lens=[68, 100], V=64), l2norm=True)


@pytest.mark.parametrize("l2norm", [False, True], ids=["plain", "l2norm"])
@pytest.mark.parametrize("K", [128, 64])
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_bwd_householder_count_past_smem_limit_declines(backend, K, l2norm):
    """The d_v = 64 backward keeps 2 n gate stages of factor planes in shared memory, so n is bounded (8 at d_k 128, 16 at
    d_k 64).  The forward runs at the first n past the bound; its backward is declined by the engine instead of failing at
    the launch."""
    limit = {128: 8, 64: 16}[K]
    case = make_case("gdp", torch.bfloat16, T=64, K=K, V=64, n=limit + 1)
    kw = dict(use_qk_l2norm_in_kernel=True) if l2norm else {}
    leaves = [t.requires_grad_(True) for t in thd_tensors(case)]
    with waive_unsupported(backend, "gdp"):
        out = pinned_op(backend, "gdp")(*leaves, *op_tail(case), **kw)
    with pytest.raises(cudnn.cudnnGraphNotSupportedError, match="num_householder must be <="):
        torch.autograd.grad(out[0], leaves, torch.randn_like(out[0]))


@pytest.mark.L0
@pytest.mark.parametrize("l2norm", [False, True], ids=["plain", "l2norm"])
@pytest.mark.parametrize("n", (2, 3, 4))
@pytest.mark.parametrize("V", [128, 64])
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_gdp_summary_bwd_compact_qdo_matches_port(backend, V, n, l2norm):
    """The GDP bprop summary reads q and dO on the compact token timeline (one 64-token tile per block of n
    chunks, the tile rows masked to the tokens whose readout sub-token lies in the chunk) and matches the
    expanded-timeline port's d_initial_state at bf16-ulp scale: ragged sequences with partial last blocks, with
    and without a d_final_state seed."""
    case = make_case("gdp", torch.bfloat16, seq_lens=[100, 333, 64], V=V, n=n)
    set_seed(SEED + 16)
    d_o = to_thd(torch.randn(case.B, case.T, case.HO, case.V, device="cuda", dtype=torch.float32) * 0.1).to(case.v.dtype)
    d0 = torch.randn(case.N, case.HO, case.V, case.K, device="cuda", dtype=torch.float32) * 0.1
    kw = dict(use_qk_l2norm_in_kernel=l2norm)
    for d_final in (None, d0):
        g_kernel = run_summary_bwd(case, d_o, d_final_state=d_final, **kw)
        _, g_port = grads_via_port(case, d_o, d_final, **kw)
        seeded = "seeded" if d_final is not None else "unseeded"
        assert rms_ratio(g_kernel, g_port.double()) < 1e-4, f"compact q/dO summary vs the expanded port ({seeded})"


@pytest.mark.L0
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("l2norm", [False, True], ids=["plain", "l2norm"])
@pytest.mark.parametrize("n", (2, 3))
def test_gdp_long_bwd_compact_summary(backend, l2norm, n):
    """The GDP backward at d_v = 128 on a long ragged batch (expanded sub-token rows, compact q / dO, an expanded l2norm q)
    matches the ``batch_invariant`` run."""
    case = make_case("gdp", torch.bfloat16, seq_lens=[3096, 1000], H=2, n=n, lo=0.99)
    state0, d_final = random_state(case), random_state(case, scale=0.1, seed=SEED + 3)
    kw = dict(initial_state=state0, d_final_state=d_final, use_qk_l2norm_in_kernel=l2norm)
    _, _, grads, dO, _ = long_grads(backend, case, **kw)
    _, _, grads_inv, _, _ = long_grads(backend, case, batch_invariant=True, dO=dO, **kw)
    assert_long_grads_close(grads, grads_inv)


QK_L2NORM_EPSILONS = (1e-3, 1e-10)  # GDP's qk_l2norm_eps: one value above the default 1e-6 and one below it


def gdp_small_rows_case(**layout):
    """A GDP case with half of the q / k rows scaled down to squared norms between about 1e-8 and 1e-10, so that the
    normalized rows change with the epsilon."""
    case = make_case("gdp", torch.bfloat16, **layout)
    for x in (case.q, case.k):
        x[:, 0::4] *= 1e-4
        x[:, 1::4] *= 1e-5
    return case


@pytest.mark.parametrize(
    "eps,l2norm,error",
    [
        (None, False, None),
        (1e-6, False, None),
        (1e-10, True, None),
        (1e-10, False, "requires the in-kernel q/k normalization"),
        (0.0, True, "normal float32"),
        (-1e-6, True, "normal float32"),
        (float("nan"), True, "normal float32"),
        (float("inf"), True, "normal float32"),
        (1e-39, True, "normal float32"),
        (True, True, "real number"),
        ("1e-6", True, "real number"),
    ],
)
def test_gdp_qk_l2norm_eps_rule(eps, l2norm, error):
    """``qk_l2norm_eps_error`` is the check the graph analyzer and the GDP ops share: the value must be usable in
    float32, and a custom value needs the in-kernel normalization on."""
    message = graph_analyzer.qk_l2norm_eps_error(eps, l2norm)
    if error is None:
        assert message is None
    else:
        assert error in message


def test_gdp_qk_l2norm_eps_default_matches_kernels():
    """The graph analyzer cannot import the kernels' constant, so it keeps a copy; the two must be equal."""
    pointwise = pytest.importorskip("cudnn.frost.tile_dsl.pointwise")
    assert graph_analyzer.DEFAULT_QK_L2NORM_EPS == pointwise.L2_NORM_EPS == L2_NORM_EPS


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_gdp_qk_l2norm_eps_invalid_raises(backend):
    """The forward and both summaries raise for a ``qk_l2norm_eps`` float32 cannot use, and for a custom one while the
    in-kernel normalization is off."""
    case = make_case("gdp", torch.bfloat16, T=64)
    d_o = to_thd(torch.zeros(case.B, case.T, case.HO, case.V, device="cuda")).to(case.v.dtype)
    calls = {
        "gated_delta_product": lambda **kw: run_fwd(backend, case, **kw),
        "gated_delta_product_summary": lambda **kw: run_summary(case, **kw),
        "gated_delta_product_summary_bwd": lambda **kw: run_summary_bwd(case, d_o, **kw),
    }
    for name, call in calls.items():
        with pytest.raises(ValueError, match=f"{name}: qk_l2norm_eps must be a finite, positive, normal float32"):
            call(use_qk_l2norm_in_kernel=True, qk_l2norm_eps=0.0)
        with pytest.raises(ValueError, match=f"{name}: qk_l2norm_eps=1e-08 requires the in-kernel q/k normalization"):
            call(qk_l2norm_eps=1e-8)


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("eps", QK_L2NORM_EPSILONS)
def test_gdp_qk_l2norm_eps_matches_reference(backend, eps):
    """The forward and every gradient against the fp64 reference on q / k normalized at the same epsilon."""
    assert_fwd_parity(backend, gdp_small_rows_case(T=256), l2norm=True, qk_l2norm_eps=eps)
    assert_bwd_parity(backend, gdp_small_rows_case(T=128), l2norm=True, qk_l2norm_eps=eps)


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("length", [256, LONG_T], ids=["short", "long"])
@pytest.mark.parametrize("eps", QK_L2NORM_EPSILONS)
def test_gdp_qk_l2norm_eps_matches_host_normalization(backend, eps, length):
    """With ``use_qk_l2norm_in_kernel`` and ``qk_l2norm_eps`` the ops give what they give without the in-kernel
    normalization on q / k normalized on the host at the same epsilon: the forward, its gradients back to the raw
    q / k, and both summaries.  The short and the long sequence run different launch hosts."""
    case = gdp_small_rows_case(T=length, V=64, lo=0.99)
    fused = dict(use_qk_l2norm_in_kernel=True, qk_l2norm_eps=eps)

    def host_normalized(x):
        return l2norm_ref(x.float(), eps).to(x.dtype)

    set_seed(SEED + 71)
    d_o = to_thd(torch.randn(case.B, case.T, case.HO, case.V, device="cuda") * 0.1).to(case.v.dtype)
    names = LEAF_NAMES["gdp"]
    results = []
    for on_host in (False, True):
        leaves = dict(zip(names, (t.requires_grad_(True) for t in thd_tensors(case))))
        inputs = dict(leaves, q=host_normalized(leaves["q"]), k=host_normalized(leaves["k"])) if on_host else leaves
        with waive_unsupported(backend, "gdp"):
            o = pinned_op(backend, "gdp")(*inputs.values(), *op_tail(case), **({} if on_host else fused))[0]
        results.append((o, *torch.autograd.grad(o, list(leaves.values()), d_o)))
    for name, got, want in zip(("o", *(f"d{name}" for name in names)), *results):
        assert_rms_close(f"{name}[eps {eps:g}]", got, want.float(), FWD_TOL[case.dtype] if name == "o" else BWD_TOL[case.dtype])

    host_case = case.clone(q=host_normalized(case.q), k=host_normalized(case.k))
    for name, got, want in zip(("h", "m"), run_summary(case, **fused), run_summary(host_case)):
        assert_rms_close(f"{name}[eps {eps:g}]", got, want.float(), FWD_TOL[case.dtype])
    assert_rms_close(f"g[eps {eps:g}]", run_summary_bwd(case, d_o, **fused), run_summary_bwd(host_case, d_o).float(), BWD_TOL[case.dtype])


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_gdp_qk_l2norm_eps_change_compiles_nothing(backend):
    """``qk_l2norm_eps`` is a launch argument and not a compile key: after the forward and the backward ran at one
    epsilon, they run at another on the kernels already compiled, and the result changes."""
    from cudnn.frost import compiled_cache

    case = gdp_small_rows_case(T=256)
    o, _, grads, dO, _ = long_grads(backend, case, use_qk_l2norm_in_kernel=True, qk_l2norm_eps=1e-8)
    with compiled_cache.refuse_compiles():
        o_other, _, grads_other, _, _ = long_grads(backend, case, dO=dO, use_qk_l2norm_in_kernel=True, qk_l2norm_eps=1e-10)
    assert not torch.equal(o_other, o) and not torch.equal(grads_other["q"], grads["q"])


def token_major_views(case, pad=24):
    """The case's expanded k / v / beta as the per-token column slices of a joint projection buffer: ``[T, pad | n*HV*V |
    n*HK*K | H*K | pad]`` viewed ``[T, n, HV, V]`` / ``[T, n, HK, K]`` with the joint token stride, beta from a ``[T, pad |
    n*HO | pad]`` buffer viewed ``[T, n, HO]``.  Same bytes as the expanded leaves, a different row convention.
    Also returns the two joint buffers and the column slices of v, k and beta (to differentiate through the buffers: a
    clone of a strided view is contiguous, so a leaf must be the buffer itself)."""
    tokens, n = case.T * case.B, case.n
    k, v, beta = to_thd(case.k), to_thd(case.v), to_thd(case.gates["beta"])
    widths = (n * case.HV * case.V, n * case.HK * case.K, case.H * case.K)
    joint = torch.randn(tokens, 2 * pad + sum(widths), device="cuda").to(case.dtype)
    v_cols = slice(pad, pad + widths[0])
    k_cols = slice(pad + widths[0], pad + widths[0] + widths[1])
    v_tm = joint[:, v_cols].view(tokens, n, case.HV, case.V)
    k_tm = joint[:, k_cols].view(tokens, n, case.HK, case.K)
    v_tm.copy_(v.view(tokens, n, case.HV, case.V))
    k_tm.copy_(k.view(tokens, n, case.HK, case.K))
    beta_joint = torch.randn(tokens, 2 * pad + n * case.HO, device="cuda", dtype=beta.dtype)
    beta_cols = slice(pad, pad + n * case.HO)
    beta_tm = beta_joint[:, beta_cols].view(tokens, n, case.HO)
    beta_tm.copy_(beta.view(tokens, n, case.HO))
    assert not (k_tm.is_contiguous() or v_tm.is_contiguous() or beta_tm.is_contiguous())
    return k_tm, v_tm, beta_tm, joint, beta_joint, k_cols, v_cols, beta_cols


@pytest.mark.parametrize("l2norm", [False, True], ids=["plain", "l2norm"])
@pytest.mark.parametrize("V", [128, 64])
@pytest.mark.parametrize("n", (1, 2, 3, 4, 5))
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_gdp_token_major_bitwise(backend, n, V, l2norm):
    """Token-major k / v / beta (the column slices of a joint projection buffer, the joint token stride) give o, the final
    state and every gradient bitwise equal to the expanded rows, differentiated through the joint buffers themselves (the
    gradients land in the slices, the padding columns stay zero), ragged batch with a zero-length sequence included.  n = 1
    is the GDN case, a singleton sub-token axis whose own stride is not the token stride.  At n = 3 (Megatron's default) the
    dense token-major views of the expanded rows and the mixed form (strided k / v with the expanded beta) are checked too.
    Every form runs twice; the second call replays the plans the first one built and must reproduce it bitwise."""
    case = make_case("gdp", torch.bfloat16, seq_lens=[100, 333, 0, 64], V=V, n=n)
    state0 = random_state(case)
    tokens = case.T * case.B
    q_e, g_e = to_thd(case.q), to_thd(case.gates["g"])
    k_e, v_e, beta_e = to_thd(case.k), to_thd(case.v), to_thd(case.gates["beta"])
    _, _, _, joint, beta_joint, k_cols, v_cols, beta_cols = token_major_views(case)
    set_seed(SEED + 2)
    dO = torch.randn(case.T, case.HO, case.V, device="cuda").to(case.dtype)
    dFS = torch.randn(case.N, case.HO, case.V, case.K, device="cuda") * 0.1

    def leaf(t):
        return t.detach().clone().requires_grad_(True)

    def run_once(k, v, beta, leaves):
        q, g = leaf(q_e), leaf(g_e)
        with waive_unsupported(backend, "gdp"):
            o, fs = pinned_op(backend, "gdp")(q, k, v, g, beta, case.cu, n, initial_state=state0, output_final_state=True, use_qk_l2norm_in_kernel=l2norm)
            grads = torch.autograd.grad([o, fs], [q, g] + leaves, [dO, dFS])
        return o, fs, grads[0], grads[1], grads[2:]

    def run(k, v, beta, leaves):
        first = run_once(k, v, beta, leaves)
        second = run_once(k, v, beta, leaves)
        for name, want, got in zip(("o", "final_state", "dq", "dg"), first, second):
            assert_bitwise(f"replay {name}", got, want)
        for want, got in zip(first[4], second[4]):
            assert_bitwise("replay leaf grad", got, want)
        return first

    k_l, v_l, beta_l = leaf(k_e), leaf(v_e), leaf(beta_e)
    o_e, fs_e, dq_e, dg_e, (dk_e, dv_e, dbeta_e) = run(k_l, v_l, beta_l, [k_l, v_l, beta_l])

    def check(label, o, fs, dq, dg, dk, dv, dbeta):
        assert_bitwise(f"{label} o", o, o_e)
        assert_bitwise(f"{label} final_state", fs, fs_e)
        assert_bitwise(f"{label} dq", dq, dq_e)
        assert_bitwise(f"{label} dg", dg, dg_e)
        assert_bitwise(f"{label} dk", dk.reshape(dk_e.shape), dk_e)
        assert_bitwise(f"{label} dv", dv.reshape(dv_e.shape), dv_e)
        assert_bitwise(f"{label} dbeta", dbeta.reshape(dbeta_e.shape), dbeta_e)

    def strided_grads(djoint, dbeta_joint):
        dk = djoint[:, k_cols]
        dv = djoint[:, v_cols]
        outside = torch.cat([djoint[:, : v_cols.start], djoint[:, k_cols.stop :]], dim=1)
        assert outside.count_nonzero() == 0, "the strided dk / dv scatter touched columns outside the k / v slices"
        dbeta = dbeta_joint[:, beta_cols] if dbeta_joint is not None else None
        if dbeta_joint is not None:
            outside_beta = torch.cat([dbeta_joint[:, : beta_cols.start], dbeta_joint[:, beta_cols.stop :]], dim=1)
            assert outside_beta.count_nonzero() == 0, "the strided dbeta scatter touched columns outside the beta slice"
        return dk, dv, dbeta

    # token-major, strided: differentiate through the joint buffers
    joint_l, beta_joint_l = leaf(joint), leaf(beta_joint)
    k_t = joint_l[:, k_cols].view(tokens, n, case.HK, case.K)
    v_t = joint_l[:, v_cols].view(tokens, n, case.HV, case.V)
    beta_t = beta_joint_l[:, beta_cols].view(tokens, n, case.HO)
    o_t, fs_t, dq_t, dg_t, (djoint, dbeta_joint) = run(k_t, v_t, beta_t, [joint_l, beta_joint_l])
    dk_t, dv_t, dbeta_t = strided_grads(djoint, dbeta_joint)
    check("token-major", o_t, fs_t, dq_t, dg_t, dk_t, dv_t, dbeta_t)

    if n == 3:
        # dense token-major views of the expanded rows (the uniform load path through a rank-4 input)
        k_l, v_l, beta_l = leaf(k_e), leaf(v_e), leaf(beta_e)
        o_d, fs_d, dq_d, dg_d, (dk_d, dv_d, dbeta_d) = run(
            k_l.view(tokens, n, case.HK, case.K), v_l.view(tokens, n, case.HV, case.V), beta_l.view(tokens, n, case.HO), [k_l, v_l, beta_l]
        )
        check("dense views", o_d, fs_d, dq_d, dg_d, dk_d, dv_d, dbeta_d)
        # mixed: strided k / v with the expanded beta (Megatron keeps beta contiguous)
        joint_l, beta_l = leaf(joint), leaf(beta_e)
        k_t = joint_l[:, k_cols].view(tokens, n, case.HK, case.K)
        v_t = joint_l[:, v_cols].view(tokens, n, case.HV, case.V)
        o_m, fs_m, dq_m, dg_m, (djoint, dbeta_m) = run(k_t, v_t, beta_l, [joint_l, beta_l])
        dk_m, dv_m, _ = strided_grads(djoint, None)
        check("mixed", o_m, fs_m, dq_m, dg_m, dk_m, dv_m, dbeta_m)


@pytest.mark.parametrize("n", (1, 2, 3))
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_gdp_summary_token_major_bitwise(backend, n):
    """The GDP summaries (H, M and the backward G) read token-major k / v / beta bitwise like the expanded rows."""
    case = make_case("gdp", torch.bfloat16, seq_lens=[100, 333, 64], n=n)
    k_tm, v_tm, beta_tm, *_ = token_major_views(case)
    k, v, beta, g, q = to_thd(case.k), to_thd(case.v), to_thd(case.gates["beta"]), to_thd(case.gates["g"]), to_thd(case.q)
    set_seed(SEED + 2)
    dO = torch.randn(case.T, case.HO, case.V, device="cuda").to(case.dtype)
    # Exercise both initial compilation and reuse of the cached summaries.
    for _ in range(2):
        with waive_unsupported(backend, "gdp"):
            h_e, m_e = la_ops.gated_delta_product_summary(k, v, g, beta, case.cu, n, use_qk_l2norm_in_kernel=True, plan_name="gdp_summary_frost")
            h_t, m_t = la_ops.gated_delta_product_summary(k_tm, v_tm, g, beta_tm, case.cu, n, use_qk_l2norm_in_kernel=True, plan_name="gdp_summary_frost")
            g_e = la_ops.gated_delta_product_summary_bwd(q, k, g, beta, dO, case.cu, n, use_qk_l2norm_in_kernel=True, plan_name="gdp_summary_frost")
            g_t = la_ops.gated_delta_product_summary_bwd(q, k_tm, g, beta_tm, dO, case.cu, n, use_qk_l2norm_in_kernel=True, plan_name="gdp_summary_frost")
        assert_bitwise("H", h_t, h_e)
        assert_bitwise("M", m_t, m_e)
        assert_bitwise("G", g_t, g_e)


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_gdp_token_major_rejects_misaligned_and_malformed(backend):
    """A token-major slice whose column offset is not 16-byte aligned is refused (TMA needs aligned outer strides), as is
    a token-major tensor whose sub-token count is not num_householder."""
    case = make_case("gdp", torch.bfloat16, T=128, n=3)
    args = [to_thd(case.q), to_thd(case.k), to_thd(case.v), to_thd(case.gates["g"]), to_thd(case.gates["beta"])]
    k_tm, v_tm, beta_tm, *_ = token_major_views(case, pad=3)
    with pytest.raises(ValueError, match="16-byte aligned"):
        pinned_op(backend, "gdp")(args[0], k_tm, args[2], args[3], args[4], case.cu, 3)
    with pytest.raises(ValueError, match="token-major k must be"):
        pinned_op(backend, "gdp")(args[0], args[1].view(case.T, 3, case.HK, case.K)[:, :2], args[2], args[3], args[4], case.cu, 3)


@pytest.mark.parametrize("variant", HOUSEHOLDER_VARIANTS)
def test_checkpoints_count_expanded_rows(backend, variant):
    """The checkpoint cadence counts expanded rows: the chunk cadence and n times it (every checkpoint on a
    real-token boundary) both size the series."""
    T = 256
    case = make_case(variant, torch.bfloat16, T=T)
    rows = CHUNK[variant]
    out = run_fwd(backend, case, output_final_state=True, checkpoint_every_n_tokens=rows)
    assert out[2].shape[0] == T * case.n // rows + case.N
    out = run_fwd(backend, case, output_final_state=True, checkpoint_every_n_tokens=rows * case.n)
    assert out[2].shape[0] == T // rows + case.N


@pytest.mark.parametrize("variant", HOUSEHOLDER_VARIANTS)
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_invalid_householder_rows_raise(backend, variant):
    """k on the real-token timeline, or a non-positive count, is rejected at the op."""
    case = make_case(variant, torch.bfloat16, T=64)
    args = op_args(case)
    args[1] = args[1][: case.T]
    with pytest.raises(ValueError, match="rows"):
        op(variant)(*args)
    args = op_args(case)
    args[-1] = 0
    with pytest.raises(ValueError, match="positive"):
        op(variant)(*args)


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("variant", [variant for variant in VARIANTS if variant != "gdn"])
def test_fwd_reduces_to_gdn(backend, variant):
    """With its extra freedom switched off every family is GDN: one sub-token (bitwise the gdn op), or
    channel-constant gates with a write gate equal to beta (against the gdn reference)."""
    if variant in NO_BETA_VARIANTS:
        pytest.skip(f"{variant} ties the write strength to the gate; it does not reduce to gdn")
    gdn = make_case("gdn", torch.bfloat16, T=256)
    if variant in HOUSEHOLDER_VARIANTS:
        o, fs = run_fwd(backend, gdn.clone(variant=variant, n=1), output_final_state=True)
        o_gdn, fs_gdn = run_fwd(backend, gdn, output_final_state=True)
        assert_bitwise("o", o, o_gdn)
        assert_bitwise("final_state", fs, fs_gdn)
        return
    gates = dict(gdn.gates, g=gdn.gates["g"][..., None].expand(-1, -1, -1, gdn.K).contiguous())
    if variant == "gdn2":
        beta = gdn.gates["beta"].to(gdn.dtype)
        gates["beta"] = beta[..., None].expand(-1, -1, -1, gdn.K).contiguous()
        gates["w"] = beta[..., None].expand(-1, -1, -1, gdn.V).contiguous()
        gdn = gdn.clone(gates=dict(gdn.gates, beta=beta.float()))
    o, fs = run_fwd(backend, gdn.clone(variant=variant, gates=gates), output_final_state=True)
    o_ref, fs_ref = reference(gdn)
    assert_rms_close("o", o, o_ref, FWD_TOL[gdn.dtype])
    assert_rms_close("final_state", fs, fs_ref, STATE_TOL[gdn.dtype])
