# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Linear-attention ops: context parallelism."""

from __future__ import annotations

import math

import pytest

torch = pytest.importorskip("torch")
cudnn = pytest.importorskip("cudnn")
la_ops = pytest.importorskip("cudnn.linear_attention.ops")

from .la_common import (  # noqa: E402
    CUDNN_DTYPE,
    HEAD_DIMS,
    HOUSEHOLDER_VARIANTS,
    H_TOL,
    LEAF_NAMES,
    LONG_FWD_TOL,
    NO_BETA_VARIANTS,
    PARAM_NAMES,
    SEED,
    SUMMARY_TOL,
    SUMMARY_VARIANTS,
    TWO_TIER_STATE_TOL,
    TWO_TIER_TOL,
    VARIANTS,
    assert_bitwise,
    assert_rms_close,
    assert_state_close,
    build_and_pin,
    family_forward_backward,
    make_case,
    over_sm_shape,
    pinned_op,
    random_state,
    run_frost,
    run_summary,
    run_summary_bwd,
    set_seed,
    soften,
    summary_bwd_inputs,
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
# Two-tier context parallelism
# ---------------------------------------------------------------------------

TRANSITION_FP32_TOL = 1e-4


TWO_TIER_BOUNDS = [0, 1024, 2048, 3072, 4096]


def compose_spans(seed, h, m):
    """Incoming state of every span and the state after the last, ``X_{j+1} = X_j @ M_j + H_j`` in fp32."""
    x = [seed]
    for j in range(h.shape[0]):
        x.append(x[-1] @ m[j] + h[j])
    return x


@pytest.mark.L0
@pytest.mark.parametrize("length", [64, 1024, 4096])
@pytest.mark.parametrize("variant", SUMMARY_VARIANTS)
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_summary_bwd_transition_orientation(backend, variant, length, summary_caches):
    """The gradient op's transition is the forward summary's transition transposed: bitwise at 64 tokens and at 1024 tokens
    under ``batch_invariant``, fp32-close at 4096 tokens (the products associate in opposite order)."""
    case = soften(make_case(variant, torch.bfloat16, T=length, lo=0.99))
    kw = dict(batch_invariant=True) if length == 1024 else {}
    d_o, _, _ = summary_bwd_inputs(case)
    m_fwd = run_summary(case, **kw)[1]
    _, t_bwd = run_summary_bwd(case, d_o, output_transition=True, **kw)
    want = m_fwd.transpose(-1, -2)
    assert t_bwd.shape == want.shape and t_bwd.dtype == torch.float32
    if length == 4096:
        assert_state_close(f"transition[{variant}, {length}]", t_bwd, want, TRANSITION_FP32_TOL)
    else:
        assert torch.equal(t_bwd, want), f"transition[{variant}, {length}] is not bitwise the forward transition transposed"


@pytest.mark.L0
@pytest.mark.parametrize("dims", HEAD_DIMS, ids=lambda d: f"k{d[0]}_v{d[1]}")
@pytest.mark.parametrize("variant", SUMMARY_VARIANTS)
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_summary_bwd_transition_orientation_dims(backend, variant, dims, summary_caches):
    """The transposed-transition identity at every (K, V) on a whole-walked span."""
    dim_k, dim_v = dims
    case = soften(make_case(variant, torch.bfloat16, T=64, K=dim_k, V=dim_v, lo=0.99))
    d_o, _, _ = summary_bwd_inputs(case)
    m_fwd = run_summary(case)[1]
    _, t_bwd = run_summary_bwd(case, d_o, output_transition=True)
    assert t_bwd.shape[-2:] == (dim_k, dim_k)
    assert torch.equal(t_bwd, m_fwd.transpose(-1, -2)), f"transition[{variant}, {dims}] is not bitwise the forward transition transposed"


@pytest.mark.L0
@pytest.mark.parametrize("variant", SUMMARY_VARIANTS)
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_two_tier_forward_assembles_whole_sequence(backend, variant, summary_caches):
    """Per-span H and M composed in fp32 seed each span's forward; o and the last final_state
    reproduce the whole-sequence forward at the family bound."""
    case = soften(make_case(variant, torch.bfloat16, T=TWO_TIER_BOUNDS[-1], lo=0.99))
    spans = case.clone(cu=torch.tensor(TWO_TIER_BOUNDS, dtype=case.cu.dtype, device="cuda"), N=len(TWO_TIER_BOUNDS) - 1, varlen=True)
    s0 = random_state(case, seed=SEED + 5)
    o_whole, fs_whole = run_frost(case, initial_state=s0, output_final_state=True)[:2]
    h, m = run_summary(spans)
    x = compose_spans(s0[0], h, m)
    o_spans, fs_spans = run_frost(spans, initial_state=torch.stack(x[:-1]), output_final_state=True)[:2]
    assert_rms_close(f"o[{variant}, two-tier]", o_spans, o_whole, LONG_FWD_TOL)
    assert_state_close(f"final_state[{variant}, two-tier]", fs_spans[-1:], fs_whole, H_TOL[torch.bfloat16])
    assert_state_close(f"composed final_state[{variant}, two-tier]", x[-1][None], fs_whole, H_TOL[torch.bfloat16])


@pytest.mark.L0
@pytest.mark.parametrize("variant", SUMMARY_VARIANTS)
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_two_tier_backward_assembles_whole_sequence(backend, variant, summary_caches):
    """Per-span G and transition composed in reverse in fp32 give each span its outgoing state
    gradient; the spans' backwards, seeded with their incoming states, reproduce every gradient of
    the whole-sequence backward at the family bound."""
    case = soften(make_case(variant, torch.bfloat16, T=TWO_TIER_BOUNDS[-1], lo=0.99))
    spans = case.clone(cu=torch.tensor(TWO_TIER_BOUNDS, dtype=case.cu.dtype, device="cuda"), N=len(TWO_TIER_BOUNDS) - 1, varlen=True)
    s0 = random_state(case, seed=SEED + 5)
    d_o, _, d_final = summary_bwd_inputs(case)
    _, _, grads_whole = family_forward_backward(case, s0, d_o, d_final)
    h, m = run_summary(spans)
    x = compose_spans(s0[0], h, m)
    g_spans, t_spans = run_summary_bwd(spans, d_o, output_transition=True)
    dx = [d_final[0]]
    for j in reversed(range(len(TWO_TIER_BOUNDS) - 1)):
        dx.append(dx[-1] @ t_spans[j] + g_spans[j])
    dx = dx[::-1]
    _, _, grads_spans = family_forward_backward(spans, torch.stack(x[:-1]), d_o, torch.stack(dx[1:]))
    for name, whole in grads_whole.items():
        if name == "initial_state":
            assert_state_close(f"d_initial_state[{variant}, two-tier]", grads_spans[name][:1], whole, TWO_TIER_STATE_TOL)
        else:
            assert_rms_close(f"d{name}[{variant}, two-tier]", grads_spans[name], whole, TWO_TIER_TOL)
    assert_state_close(f"composed span state gradients[{variant}]", torch.stack(dx[:-1]), grads_spans["initial_state"], SUMMARY_TOL)


# ---------------------------------------------------------------------------
# Context parallelism: prepare on the boundary sequence, gather, apply with the fold
# ---------------------------------------------------------------------------
CP_PREFIX = {"gdn": "gated_delta_net", "kda": "kimi_delta_attention", "gdn2": "gated_delta_net_v2", "gdp": "gated_delta_product", "mamba2": "mamba2"}
CP_CADENCE = {"gdn": 64, "kda": 16, "gdn2": 16, "gdp": 64, "mamba2": 128}
CP_LAYOUTS = {"aligned": ([2048, 6144], 4, 0.9), "ragged": ([1400, 3400, 200, 1000, 2192], 4, 0.9), "short_slabs": ([512, 1536], 4, 0.995)}
CP_TOL = 2e-2
CP_GATE_TOL = 5e-2
CP_FOLD_TOL = 1e-5
CP_CALLER_BWD_TOL = 1e-3  # gradients from a device-folded fp32 row vs the fp64 fold cast to fp32 (test_context_parallel_caller_state)


def cp_rank_bounds(bounds, slab_len, rank):
    """The ``(preceding_rank_start, following_rank_stop)`` of one rank from the global sequence boundaries: the
    rank holding the first token of the first local sequence, and one past the rank holding the last token of the last."""
    start, stop = rank * slab_len, (rank + 1) * slab_len
    first_seq = max(i for i in range(len(bounds) - 1) if bounds[i] <= start)
    last_seq = max(i for i in range(len(bounds) - 1) if bounds[i] < stop)
    return bounds[first_seq] // slab_len, (bounds[last_seq + 1] - 1) // slab_len + 1


def cp_local_cu(bounds, slab_len, rank):
    """The slab's local ``cu_seqlens``: the global boundaries inside it, relative to its start."""
    start, stop = rank * slab_len, (rank + 1) * slab_len
    return torch.tensor([0, *[b - start for b in bounds if start < b < stop], slab_len], dtype=torch.int32, device="cuda")


def cp_main_call(case, leaves, cu):
    """``(args, kwargs)`` of the family's public op on one slab.  Mamba-2 takes the SSD order ``(x, dt, A, B, C)`` from the
    suite's ``q = C, k = B, v = x, g = dt`` leaves and ``A`` / ``dt_bias`` by position and keyword; the sub-token family
    passes ``num_householder``."""
    plan = dict(plan_name=f"{case.variant}_frost")
    if case.variant in NO_BETA_VARIANTS:
        q, k, v, g = leaves
        return (v, g, case.gates["A"], k, q, cu), dict(dt_bias=case.gates["dt_bias"], **plan)
    q, k, v, g, beta, *w = leaves
    n = (case.n,) if case.variant in HOUSEHOLDER_VARIANTS else ()
    return (q, k, v, g, beta, *w, cu, *n), dict(scale=float(case.K**-0.5), **plan)


def cp_forward_prepare(case, leaves, cu):
    """This rank's forward summary from a zero state: the summary op on the two-entry device view of the LAST local
    sequence (the one crossing into the next rank), the sequence axis squeezed; fp32 ``(state_update, transition)``."""
    summary = getattr(la_ops, f"{CP_PREFIX[case.variant]}_summary")
    plan = dict(plan_name=f"{case.variant}_summary_frost")
    if case.variant in NO_BETA_VARIANTS:
        q, k, v, g = leaves
        h, m = summary(v, g, case.gates["A"], k, cu[-2:], dt_bias=case.gates["dt_bias"], **plan)
    else:
        q, k, v, g, beta, *w = leaves
        n = (case.n,) if case.variant in HOUSEHOLDER_VARIANTS else ()
        h, m = summary(k, v, g, beta, *w, cu[-2:], *n, **plan)
    return h[0], m[0]


def cp_forward_apply(case, leaves, cu, h_pre, m_pre, checkpoint_every_n_tokens=0):
    """The local forward with the preceding ranks' summaries (``[P, ...]`` fp32, rank order) folded on the device into the
    one-row composed state the first local sequence starts from: the public op with ``preceding_state_update`` /
    ``preceding_transition``.  Returns ``(o, composed_initial_state, state_checkpoints)``; the backward takes the composed
    state back."""
    args, kw = cp_main_call(case, leaves, cu)
    o, _, checkpoints, composed = getattr(la_ops, CP_PREFIX[case.variant])(
        *args, preceding_state_update=h_pre, preceding_transition=m_pre, checkpoint_every_n_tokens=checkpoint_every_n_tokens, **kw
    )
    return o, composed, checkpoints


def cp_backward_prepare(case, leaves, cu, dO, output_context=False, checkpoint_every_n_tokens=0, **op_kw):
    """This rank's backward summary from a zero outgoing-state gradient: the backward summary op on the view of the FIRST
    local sequence (the one continuing from the previous rank) with ``output_transition``; fp32 ``(local_state_grad,
    transition)``, the transition already the transpose the fold reads, and with ``output_context`` the summary's
    context as a third element (the uint8 buffer the raw backward takes as ``context``), None otherwise."""
    summary_bwd = getattr(la_ops, f"{CP_PREFIX[case.variant]}_summary_bwd")
    plan = dict(plan_name=f"{case.variant}_summary_frost", output_transition=True, **op_kw)
    if output_context:
        plan.update(output_context=True, checkpoint_every_n_tokens=checkpoint_every_n_tokens)
    if case.variant in NO_BETA_VARIANTS:
        q, k, v, g = leaves
        out = summary_bwd(dO, g, case.gates["A"], q, cu[:2], dt_bias=case.gates["dt_bias"], **plan)
    else:
        q, k, v, g, beta, *w = leaves
        n = (case.n,) if case.variant in HOUSEHOLDER_VARIANTS else ()
        out = summary_bwd(q, k, g, beta, dO, cu[:2], *n, scale=float(case.K**-0.5), **plan)
    return out[0][0], out[1][0], out[2] if output_context else None


def cp_backward_apply(case, leaves, cu, dO, composed, g_fol, t_fol, state_checkpoints=None, checkpoint_every_n_tokens=0, context=None, **op_kw):
    """The local backward from the forward's composed state with the following ranks' summaries (``[P, ...]`` fp32, rank
    order) folded on the device into the one-row gradient state the last local sequence starts from: the raw
    ``torch.ops.cudnn.<op>_bwd`` with ``composed_initial_state`` and ``following_state_grad`` / ``following_transition``;
    a zero-size composed state (no preceding rank) is ``None``.  ``context`` is the backward summary's context
    (``output_context``).  Returns the input gradients in the raw op's order with the state gradient dropped."""
    raw = getattr(torch.ops.cudnn, f"{CP_PREFIX[case.variant]}_bwd")
    extra = dict(
        composed_initial_state=composed if composed.numel() else None,
        state_checkpoints=state_checkpoints,
        checkpoint_every_n_tokens=int(checkpoint_every_n_tokens),
        following_state_grad=g_fol,
        following_transition=t_fol,
        plan_name=f"{case.variant}_frost",
        **({"context": context} if context is not None else {}),
        **op_kw,
    )
    if case.variant in NO_BETA_VARIANTS:
        q, k, v, g = leaves
        return raw(dO, v, g, case.gates["A"], k, q, cu, dt_bias=case.gates["dt_bias"], **extra)[:-1]
    q, k, v, g, beta, *w = leaves
    n = (int(case.n),) if case.variant in HOUSEHOLDER_VARIANTS else ()
    out = raw(dO, q, k, v, g, beta, *w, cu, *n, float(case.K**-0.5), **extra)
    return out[:-3] + out[-2:]


def cp_grad_leaves(variant):
    """The suite's leaf name behind each gradient the backward wrapper returns, in its order (``None`` skips an entry)."""
    if variant in NO_BETA_VARIANTS:
        return ["v", "g", "A", "k", "q", None, "dt_bias", None]
    return ["q", "k", "v", "g", "beta", "w"] if variant == "gdn2" else ["q", "k", "v", "g", "beta"]


def cp_forward_whole(case, leaves, **kw):
    """The unsplit forward through the family op, in the protocol's calling convention (Mamba-2's C unscaled)."""
    args, extra = cp_main_call(case, leaves, case.cu)
    return getattr(la_ops, CP_PREFIX[case.variant])(*args, **extra, **kw)[0]


def cp_fold(variant, x, h, m):
    """The host fp64 fold of one rank's summary onto the state ``x``."""
    if variant in NO_BETA_VARIANTS:
        return torch.exp2(m)[:, None, None] * x + h
    return x @ m + h


def cp_state_table(N, case, padded):
    """A caller's fp32 state table ``[N, HO, V, K]``: dense, or a view of a wider buffer with every stride above the
    innermost padded (the engines read the caller's strides; the folds must too)."""
    storage = torch.randn(N, case.HO, case.V + 1, case.K + 4, device="cuda", dtype=torch.float32) * 0.1
    return storage[:, :, : case.V, : case.K] if padded else storage[:, :, : case.V, : case.K].contiguous()


def cp_case(variant, seq_lens, lo, H=2):
    """A packed case whose grouped Mamba-2 heads coincide (B / C at every head) so the slab views stay plain slices."""
    return make_case(variant, torch.bfloat16, seq_lens=seq_lens, H=H, K=128, V=64 if variant == "mamba2" else 128, lo=lo)


@pytest.mark.L0
@pytest.mark.parametrize("checkpoint", [False, True], ids=["no_checkpoints", "checkpoints"])
@pytest.mark.parametrize("layout", [*CP_LAYOUTS, "over_sm"])
@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_context_parallel_protocol(backend, variant, layout, checkpoint):
    """The chunkwise context-parallel protocol on one GPU: the packed stream divided into equal slabs, each slab's boundary
    summaries prepared on the device view of its first / last local sequence, stacked as the gather would, sliced with
    the rank-bound rule, and applied through the fused ops' fold; ``o`` and every gradient reproduce the unsplit stream.
    Sequences crossing one, two and three rank boundaries, boundaries on slab edges, short sequences inside a slab, a
    strong transition product (short slabs, decay near one), slabs above the SM count in (sequence, head) pairs, with and without
    the forward's state checkpoints."""
    if layout == "over_sm":
        heads, local, _, _ = over_sm_shape()
        seq_lens, slabs, lo = [2048] * (local - 1) + [4096] + [2048] * (local - 1), 2, 0.9
    else:
        (seq_lens, slabs, lo), heads = CP_LAYOUTS[layout], 2
    case = cp_case(variant, seq_lens, lo, H=heads)
    bounds = case.cu.tolist()
    slab_len = case.T // slabs
    cadence = CP_CADENCE[variant] if checkpoint else 0
    set_seed(SEED + 41)
    dO = to_thd(torch.randn(case.B, case.T, case.HO, case.V, device="cuda") * 0.1).to(case.v.dtype)

    leaves = [t.requires_grad_(True) for t in thd_tensors(case)]
    params = [case.gates[name].detach().clone().requires_grad_(True) for name in PARAM_NAMES.get(variant, ())]
    with waive_unsupported(backend, variant):
        o_whole = cp_forward_whole(case.clone(gates={**case.gates, **dict(zip(PARAM_NAMES.get(variant, ()), params))}), leaves)
    grads_whole = dict(zip(LEAF_NAMES[variant] + PARAM_NAMES.get(variant, ()), torch.autograd.grad([o_whole], leaves + params, [dO])))

    cus = [cp_local_cu(bounds, slab_len, r) for r in range(slabs)]
    slab_leaves = [thd_tensors(case, window=(r * slab_len, (r + 1) * slab_len)) for r in range(slabs)]
    slab_dO = [dO[r * slab_len : (r + 1) * slab_len] for r in range(slabs)]
    summaries = [cp_forward_prepare(case, slab_leaves[r], cus[r]) for r in range(slabs)]
    h_all = torch.stack([s[0] for s in summaries])
    m_all = torch.stack([s[1] for s in summaries])
    assert h_all.dtype == m_all.dtype == torch.float32 and h_all.shape == (slabs, case.HO, case.V, case.K)
    applied = []
    for r in range(slabs):
        preceding_rank_start, _ = cp_rank_bounds(bounds, slab_len, r)
        applied.append(cp_forward_apply(case, slab_leaves[r], cus[r], h_all[preceding_rank_start:r], m_all[preceding_rank_start:r], cadence))
    assert_rms_close(f"o[{variant}, cp {layout}]", torch.cat([out[0] for out in applied]), o_whole, CP_TOL)

    summaries = [cp_backward_prepare(case, slab_leaves[r], cus[r], slab_dO[r]) for r in range(slabs)]
    g_all = torch.stack([s[0] for s in summaries])
    t_all = torch.stack([s[1] for s in summaries])
    grads = {}
    for r in range(slabs):
        _, following_rank_stop = cp_rank_bounds(bounds, slab_len, r)
        composed, checkpoints = applied[r][1], applied[r][2]
        out = cp_backward_apply(
            case,
            slab_leaves[r],
            cus[r],
            slab_dO[r],
            composed,
            g_all[r + 1 : following_rank_stop],
            t_all[r + 1 : following_rank_stop],
            checkpoints if checkpoints.numel() else None,
            cadence,
        )
        for leaf, grad in zip(cp_grad_leaves(variant), out):
            if leaf is not None:
                grads.setdefault(leaf, []).append(grad)
    for leaf, parts in grads.items():
        got = torch.stack(parts).sum(0) if leaf in PARAM_NAMES.get(variant, ()) else torch.cat(parts)
        tol = CP_TOL if leaf in ("q", "k", "v") else CP_GATE_TOL
        assert_rms_close(f"d{leaf}[{variant}, cp {layout}]", got, grads_whole[leaf].float(), tol)


CP_CONTEXT_VARIANTS = ("gdn", "kda", "gdn2", "gdp")
CP_CONTEXT_FULL = ("gdn", "gdp")


# every variant in three modes, and GDP once more with the q/k l2norm at a ``qk_l2norm_eps`` that changes every row
CP_CONTEXT_CASES = [(variant, mode) for mode in ("no_checkpoints", "checkpoints", "l2norm") for variant in CP_CONTEXT_VARIANTS]
CP_CONTEXT_CASES.append(("gdp", "l2norm_eps"))


@pytest.mark.L0
@pytest.mark.parametrize("variant,mode", CP_CONTEXT_CASES)
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_context_parallel_context(backend, variant, mode):
    """The backward summary's context (``output_context``): one sequence per slab, the summary on the first (only) local
    sequence returns its context beside ``G`` and the transition, and the raw backward given it is BITWISE the raw
    backward without it, without checkpoints, with the forward's checkpoints at the chunk cadence, and with the q/k l2norm
    fused in the kernels (GDP at d_v = 64; the forward summary's context then feeds the forward the same way).  GDP also
    runs with that normalization at a ``qk_l2norm_eps``, given to all four ops."""
    l2norm = mode in ("l2norm", "l2norm_eps")
    full = variant in CP_CONTEXT_FULL
    cadence = CP_CADENCE[variant] if mode == "checkpoints" else 0
    V = 64 if (l2norm and variant == "gdp") else 128
    case = make_case(variant, torch.bfloat16, seq_lens=[8192], H=2, K=128, V=V, lo=0.9)
    slabs = 4
    slab_len = case.T // slabs
    bounds = case.cu.tolist()
    cus = [cp_local_cu(bounds, slab_len, r) for r in range(slabs)]
    slab_leaves = [thd_tensors(case, window=(r * slab_len, (r + 1) * slab_len)) for r in range(slabs)]
    set_seed(SEED + 53)
    dO = to_thd(torch.randn(case.B, case.T, case.HO, case.V, device="cuda") * 0.1).to(case.v.dtype)
    op_kw = dict(use_qk_l2norm_in_kernel=True) if l2norm else {}
    if mode == "l2norm_eps":
        op_kw["qk_l2norm_eps"] = 0.1
    with waive_unsupported(backend, variant):
        summaries = [cp_forward_prepare(case, slab_leaves[r], cus[r]) for r in range(slabs)]
    h_all = torch.stack([s[0] for s in summaries])
    m_all = torch.stack([s[1] for s in summaries])
    applied = []
    for r in range(slabs):
        args, kw = cp_main_call(case, slab_leaves[r], cus[r])
        o, _, checkpoints, composed = getattr(la_ops, CP_PREFIX[variant])(
            *args, preceding_state_update=h_all[:r], preceding_transition=m_all[:r], checkpoint_every_n_tokens=cadence, **kw, **op_kw
        )
        applied.append((composed, checkpoints))
        if l2norm and full:
            q, k, v, g, beta, *w = slab_leaves[r]
            n = (case.n,) if variant in HOUSEHOLDER_VARIANTS else ()
            _, _, fwd_context = getattr(la_ops, f"{CP_PREFIX[variant]}_summary")(
                k, v, g, beta, *w, cus[r][-2:], *n, plan_name=f"{variant}_summary_frost", output_context=True, **op_kw
            )
            assert fwd_context.dtype == torch.uint8 and fwd_context.numel() > 0
            o_handed = getattr(la_ops, CP_PREFIX[variant])(
                *args, preceding_state_update=h_all[:r], preceding_transition=m_all[:r], checkpoint_every_n_tokens=cadence, **kw, **op_kw, context=fwd_context
            )[0]
            assert_bitwise(f"o[{variant}, rank {r} context]", o_handed, o)
    prepared = [cp_backward_prepare(case, slab_leaves[r], cus[r], dO[r * slab_len : (r + 1) * slab_len], True, cadence, **op_kw) for r in range(slabs)]
    g_all = torch.stack([p[0] for p in prepared])
    t_all = torch.stack([p[1] for p in prepared])
    for r in range(slabs):
        context = prepared[r][2]
        assert context.dtype == torch.uint8 and context.numel() > 0
        composed, checkpoints = applied[r]
        common = (case, slab_leaves[r], cus[r], dO[r * slab_len : (r + 1) * slab_len], composed, g_all[r + 1 :], t_all[r + 1 :])
        want = cp_backward_apply(*common, checkpoints if checkpoints.numel() else None, cadence, **op_kw)
        got = cp_backward_apply(*common, checkpoints if checkpoints.numel() else None, cadence, context=context, **op_kw)
        for name, a, b in zip(cp_grad_leaves(variant), got, want):
            if name is not None:
                assert_bitwise(f"d{name}[{variant}, {mode}, rank {r} context]", a, b)


@pytest.mark.L0
@pytest.mark.parametrize("variant", CP_CONTEXT_VARIANTS)
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_context_parallel_context_geometry(backend, variant):
    """A one-sequence summary's context on a backward over two local sequences is bitwise the plain backward, one prepared
    at another checkpoint cadence is refused, and a zero-size context (a sequence below the span floor) feeds the plain backward bitwise."""
    case = make_case(variant, torch.bfloat16, seq_lens=[2048, 2048], H=2, K=128, V=128, lo=0.9)
    leaves = thd_tensors(case)
    set_seed(SEED + 59)
    dO = to_thd(torch.randn(case.B, case.T, case.HO, case.V, device="cuda") * 0.1).to(case.v.dtype)
    with waive_unsupported(backend, variant):
        g_, t_, context = cp_backward_prepare(case, leaves, case.cu, dO, True)
    assert context.dtype == torch.uint8 and context.numel() > 0
    want = cp_backward_apply(case, leaves, case.cu, dO, torch.empty(0, device="cuda"), g_[None][:0], t_[None][:0])
    got = cp_backward_apply(case, leaves, case.cu, dO, torch.empty(0, device="cuda"), g_[None][:0], t_[None][:0], context=context)
    for name, a, b in zip(cp_grad_leaves(variant), got, want):
        if name is not None:
            assert_bitwise(f"d{name}[{variant}, a one-sequence summary's context on a two-sequence slab]", a, b)
    one = thd_tensors(case, window=(0, 2048))
    cu_one = case.cu[:2]
    g_, t_, context = cp_backward_prepare(case, one, cu_one, dO[:2048], True)
    _, composed, checkpoints = cp_forward_apply(case, one, cu_one, g_[None][:0], t_[None][:0], 4 * CP_CADENCE[variant])
    with pytest.raises(ValueError, match="context for these tokens"):
        cp_backward_apply(case, one, cu_one, dO[:2048], composed, g_[None][:0], t_[None][:0], checkpoints, 4 * CP_CADENCE[variant], context=context)
    short = make_case(variant, torch.bfloat16, seq_lens=[64], H=2, K=128, V=128, lo=0.9)
    short_leaves = thd_tensors(short)
    dO_short = to_thd(torch.randn(short.B, short.T, short.HO, short.V, device="cuda") * 0.1).to(short.v.dtype)
    g_, t_, context = cp_backward_prepare(short, short_leaves, short.cu, dO_short, True)
    want = cp_backward_apply(short, short_leaves, short.cu, dO_short, torch.empty(0, device="cuda"), g_[None][:0], t_[None][:0])
    got = cp_backward_apply(short, short_leaves, short.cu, dO_short, torch.empty(0, device="cuda"), g_[None][:0], t_[None][:0], context=context)
    for name, a, b in zip(cp_grad_leaves(variant), got, want):
        if name is not None:
            assert_bitwise(f"d{name}[{variant}, a zero-size context on the plain backward]", a, b)


@pytest.mark.L0
@pytest.mark.parametrize("variant", CP_CONTEXT_VARIANTS)
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_graph_api_context_matches_op(backend, variant):
    """The context through cudnn.pygraph: ``output_context`` writes a context the ``input_context`` node reads back to the
    op's gradients bitwise; a missing or wrong-size buffer is refused."""
    case = make_case(variant, torch.bfloat16, seq_lens=[2048], H=2, K=128, V=128, lo=0.9)
    leaves = thd_tensors(case)
    names = LEAF_NAMES[variant]
    set_seed(SEED + 61)
    dO = to_thd(torch.randn(case.B, case.T, case.HO, case.V, device="cuda") * 0.1).to(case.v.dtype)
    with waive_unsupported(backend, variant):
        g_, t_, context_op = cp_backward_prepare(case, leaves, case.cu, dO, True)
    n = {"num_householder": case.n} if variant in HOUSEHOLDER_VARIANTS else {}
    scale = 1.0 / math.sqrt(case.K)
    inputs = dict(q=leaves[0], k=leaves[1], g=leaves[3], beta=leaves[4], cu_seqlens=case.cu[:2], dO=dO)
    graph = cudnn.pygraph()
    ports = {name: graph.tensor(list(t.shape), data_type=CUDNN_DTYPE[t.dtype], name=name) for name, t in inputs.items()}
    x_t, transition_t = getattr(graph, f"{variant}_summary_bwd")(**ports, **n, scale=scale, output_transition=True, output_context=True, name="summary_bwd")
    x_t.set_output(True).set_data_type(cudnn.data_type.FLOAT)
    transition_t.set_output(True).set_data_type(cudnn.data_type.FLOAT)
    build_and_pin(graph, f"{variant}_summary_frost")
    assert graph.get_context_size() == context_op.numel() > 0
    context = torch.empty(graph.get_context_size(), dtype=torch.uint8, device="cuda")
    d_initial_state = torch.empty(1, *g_.shape, dtype=torch.float32, device="cuda")
    transition = torch.empty(1, *t_.shape, dtype=torch.float32, device="cuda")
    pack = {ports[name]: t for name, t in inputs.items()}
    pack.update({x_t: d_initial_state, transition_t: transition})
    workspace = torch.empty(max(graph.get_workspace_size(), 1), dtype=torch.uint8, device="cuda")
    with pytest.raises(ValueError, match="context"):
        graph.execute(pack, workspace)
    graph.execute(pack, workspace, context=context)
    torch.cuda.synchronize()
    assert_bitwise(f"d_initial_state[{variant}, graph api]", d_initial_state[0], g_)
    assert_bitwise(f"transition[{variant}, graph api]", transition[0], t_)
    want = cp_backward_apply(case, leaves, case.cu, dO, torch.empty(0, device="cuda"), g_[None][:0], t_[None][:0], context=context_op)
    inputs = dict(zip(names, leaves))
    inputs.update(cu_seqlens=case.cu, dO=dO)
    graph = cudnn.pygraph()
    ports = {name: graph.tensor(list(t.shape), data_type=CUDNN_DTYPE[t.dtype], name=name) for name, t in inputs.items()}
    outs = getattr(graph, f"{variant}_bwd")(**ports, **n, scale=scale, input_context=True, name="bwd")
    got = {}
    for name, port, ref in zip(names, outs, want):
        port.set_output(True).set_data_type(CUDNN_DTYPE[ref.dtype])
        got[name] = torch.empty_like(ref)
    build_and_pin(graph, f"{variant}_frost")
    assert graph.get_context_size() == context.numel()
    pack = {ports[name]: t for name, t in inputs.items()}
    pack.update({port: got[name] for name, port in zip(names, outs)})
    workspace = torch.empty(max(graph.get_workspace_size(), 1), dtype=torch.uint8, device="cuda")
    with pytest.raises(ValueError, match="context"):
        graph.execute(pack, workspace, context=context[:-1])
    graph.execute(pack, workspace, context=context)
    torch.cuda.synchronize()
    for name, ref in zip(names, want):
        assert_bitwise(f"d{name}[{variant}, graph api context]", got[name], ref)


FORWARD_CONTEXT_VARIANTS = ("gdn", "gdp", "kda", "gdn2")
FORWARD_CONTEXT_MODES = {"no_checkpoints": (False, False), "checkpoints": (False, True), "l2norm": (True, False), "l2norm_checkpoints": (True, True)}


def forward_context_case(variant, layout):
    """One long sequence, a ragged batch of long sequences, or a batch above the SM count in (sequence, head) pairs with
    grouped q / k heads; GDP at d_v = 64, where the backward normalizes the forward's rows."""
    V = 64 if variant == "gdp" else 128
    if layout == "over_sm":
        heads, B, _, _ = over_sm_shape()
        return make_case(variant, torch.bfloat16, seq_lens=[2048] * B, H=heads // 4, HV=heads, K=128, V=V, lo=0.9)
    seq_lens = [8192] if layout == "one_sequence" else [6144, 8192, 4096]
    return make_case(variant, torch.bfloat16, seq_lens=seq_lens, H=2, K=128, V=V, lo=0.9)


@pytest.mark.L0
@pytest.mark.parametrize("mode", FORWARD_CONTEXT_MODES)
@pytest.mark.parametrize("layout", ["one_sequence", "ragged", "over_sm"])
@pytest.mark.parametrize("variant", FORWARD_CONTEXT_VARIANTS)
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_forward_context(backend, variant, layout, mode):
    """The forward's context (``output_context``): the op returns it as the last value with ``o`` BITWISE the plain
    forward's, and the backward given it, through autograd and through the raw op (``context_from_forward``), is BITWISE
    the backward without it; without checkpoints, with the forward's checkpoints at the chunk cadence, and with the q/k
    l2norm fused in the kernels.  A plan that keeps nothing returns a zero-size context, which feeds the plain backward."""
    l2norm, checkpoint = FORWARD_CONTEXT_MODES[mode]
    cadence = CP_CADENCE[variant] if checkpoint else 0
    case = forward_context_case(variant, layout)
    leaves = [t.requires_grad_(True) for t in thd_tensors(case)]
    set_seed(SEED + 67)
    dO = to_thd(torch.randn(case.B, case.T, case.HO, case.V, device="cuda") * 0.1).to(case.v.dtype)
    op_kw = dict(use_qk_l2norm_in_kernel=True) if l2norm else {}
    args, kw = cp_main_call(case, leaves, case.cu)
    op = getattr(la_ops, CP_PREFIX[variant])
    with waive_unsupported(backend, variant):
        plain = op(*args, checkpoint_every_n_tokens=cadence, **kw, **op_kw)
    want = torch.autograd.grad([plain[0]], leaves, [dO])
    handed = op(*args, checkpoint_every_n_tokens=cadence, output_context=True, **kw, **op_kw)
    context = handed[-1]
    assert len(handed) == len(plain) + 1 and context.dtype == torch.uint8
    assert context.numel() > 0 or not l2norm or variant in ("kda", "gdn2")
    assert_bitwise(f"o[{variant}, {layout}, {mode}, output_context]", handed[0], plain[0])
    got = torch.autograd.grad([handed[0]], leaves, [dO])
    for name, a, b in zip(LEAF_NAMES[variant], got, want):
        assert_bitwise(f"d{name}[{variant}, {layout}, {mode}, autograd with the context]", a, b)
    raw = cp_backward_apply(
        case,
        [t.detach() for t in leaves],
        case.cu,
        dO,
        torch.empty(0, device="cuda"),
        None,
        None,
        plain[2] if cadence else None,
        cadence,
        context=context,
        context_from_forward=True,
        **op_kw,
    )
    for name, a, b in zip(cp_grad_leaves(variant), raw, want):
        assert_bitwise(f"d{name}[{variant}, {layout}, {mode}, raw backward with the context]", a, b)


@pytest.mark.L0
@pytest.mark.parametrize("variant", FORWARD_CONTEXT_VARIANTS)
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_graph_api_forward_context_matches_op(backend, variant):
    """The forward's context through cudnn.pygraph: the forward node with ``output_context`` writes the context the
    backward node with ``input_context`` and ``context_from_forward`` reads back to the op's gradients bitwise; a missing or
    wrong-size buffer is refused."""
    case = forward_context_case(variant, "one_sequence")
    leaves = thd_tensors(case)
    names = LEAF_NAMES[variant]
    set_seed(SEED + 71)
    dO = to_thd(torch.randn(case.B, case.T, case.HO, case.V, device="cuda") * 0.1).to(case.v.dtype)
    args, kw = cp_main_call(case, [t.detach().clone().requires_grad_(True) for t in leaves], case.cu)
    with waive_unsupported(backend, variant):
        o_op, _, context_op = getattr(la_ops, CP_PREFIX[variant])(*args, use_qk_l2norm_in_kernel=True, output_context=True, **kw)
    want = torch.autograd.grad([o_op], args[: len(names)], [dO])
    n = {"num_householder": case.n} if variant in HOUSEHOLDER_VARIANTS else {}
    scale = 1.0 / math.sqrt(case.K)
    inputs = dict(zip(names, leaves))
    inputs.update(cu_seqlens=case.cu)
    graph = cudnn.pygraph()
    ports = {name: graph.tensor(list(t.shape), data_type=CUDNN_DTYPE[t.dtype], name=name) for name, t in inputs.items()}
    o_t = getattr(graph, variant)(**ports, **n, scale=scale, use_qk_l2norm=True, output_context=True, name="fwd")[0]
    o_t.set_output(True).set_data_type(CUDNN_DTYPE[o_op.dtype])
    build_and_pin(graph, f"{variant}_frost")
    assert graph.get_context_size() == context_op.numel() > 0
    context = torch.empty(graph.get_context_size(), dtype=torch.uint8, device="cuda")
    o = torch.empty_like(o_op)
    pack = {ports[name]: t for name, t in inputs.items()}
    pack[o_t] = o
    workspace = torch.empty(max(graph.get_workspace_size(), 1), dtype=torch.uint8, device="cuda")
    with pytest.raises(ValueError, match="context"):
        graph.execute(pack, workspace)
    graph.execute(pack, workspace, context=context)
    torch.cuda.synchronize()
    assert_bitwise(f"o[{variant}, graph api output_context]", o, o_op)
    inputs.update(dO=dO)
    graph = cudnn.pygraph()
    ports = {name: graph.tensor(list(t.shape), data_type=CUDNN_DTYPE[t.dtype], name=name) for name, t in inputs.items()}
    outs = getattr(graph, f"{variant}_bwd")(**ports, **n, scale=scale, use_qk_l2norm=True, input_context=True, context_from_forward=True, name="bwd")
    got = {}
    for name, port, ref in zip(names, outs, want):
        port.set_output(True).set_data_type(CUDNN_DTYPE[ref.dtype])
        got[name] = torch.empty_like(ref)
    build_and_pin(graph, f"{variant}_frost")
    assert graph.get_context_size() == context.numel()
    pack = {ports[name]: t for name, t in inputs.items()}
    pack.update({port: got[name] for name, port in zip(names, outs)})
    workspace = torch.empty(max(graph.get_workspace_size(), 1), dtype=torch.uint8, device="cuda")
    with pytest.raises(ValueError, match="context"):
        graph.execute(pack, workspace, context=context[:-1])
    graph.execute(pack, workspace, context=context)
    torch.cuda.synchronize()
    for name, ref in zip(names, want):
        assert_bitwise(f"d{name}[{variant}, graph api context_from_forward]", got[name], ref)


def test_forward_context_arguments(backend):
    """The forward leaves a context or reads its summary's, never both, and never from the in-place state modes."""
    case = cp_case("gdn", [512, 512], 0.9)
    q, k, v, g, beta = thd_tensors(case)
    with pytest.raises(ValueError, match="one context per call"):
        la_ops.gated_delta_net(
            q, k, v, g, beta, case.cu, use_qk_l2norm_in_kernel=True, context=torch.zeros(8, dtype=torch.uint8, device="cuda"), output_context=True
        )
    with pytest.raises(ValueError, match="output_context cannot combine with overwrite_initial_state"):
        la_ops.gated_delta_net(q, k, v, g, beta, case.cu, initial_state=random_state(case), overwrite_initial_state=True, output_context=True)
    for variant in ("kda", "gdn2"):
        case = cp_case(variant, [512, 512], 0.9)
        with pytest.raises(ValueError, match="output_context cannot combine with overwrite_initial_state"):
            getattr(la_ops, CP_PREFIX[variant])(
                *thd_tensors(case), case.cu, initial_state=random_state(case), overwrite_initial_state=True, output_context=True
            )


@pytest.mark.L0
@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_context_parallel_composed_state(backend, variant):
    """The fused forward's ``composed_initial_state`` is ONE fp32 row, the fp64 fold of the preceding ranks' summaries;
    the forward ran from it (an explicit initial_state table with that row in row 0 and zeros elsewhere reproduces ``o``
    bitwise); an empty slice (``P = 0``) is the plain forward with a zero-size composed state."""
    case = cp_case(variant, [1400, 3400, 200, 1000, 2192], 0.9)
    bounds, slabs = case.cu.tolist(), 4
    slab_len = case.T // slabs
    cus = [cp_local_cu(bounds, slab_len, r) for r in range(slabs)]
    slab_leaves = [thd_tensors(case, window=(r * slab_len, (r + 1) * slab_len)) for r in range(slabs)]
    with waive_unsupported(backend, variant):
        summaries = [cp_forward_prepare(case, slab_leaves[r], cus[r]) for r in range(slabs)]
    h_all = torch.stack([s[0] for s in summaries])
    m_all = torch.stack([s[1] for s in summaries])
    main_op = getattr(la_ops, CP_PREFIX[variant])
    for r in range(slabs):
        preceding_rank_start, _ = cp_rank_bounds(bounds, slab_len, r)
        o, composed, _ = cp_forward_apply(case, slab_leaves[r], cus[r], h_all[preceding_rank_start:r], m_all[preceding_rank_start:r])
        args, kw = cp_main_call(case, slab_leaves[r], cus[r])
        if preceding_rank_start == r:
            assert composed.numel() == 0
            assert_bitwise(f"o[{variant}, rank {r} without preceding ranks]", o, main_op(*args, **kw)[0])
            continue
        x = torch.zeros(case.HO, case.V, case.K, device="cuda", dtype=torch.float64)
        for j in range(preceding_rank_start, r):
            x = cp_fold(variant, x, h_all[j].double(), m_all[j].double())
        assert composed.dtype == torch.float32 and composed.shape == (1, case.HO, case.V, case.K)
        assert rms_ratio(composed[0], x) < CP_FOLD_TOL, f"rank {r}: composed row rms ratio {rms_ratio(composed[0], x):.3e}"
        table = torch.zeros(cus[r].numel() - 1, case.HO, case.V, case.K, device="cuda", dtype=torch.float32)
        table[0] = composed[0]
        assert_bitwise(f"o[{variant}, rank {r} from the composed state]", main_op(*args, initial_state=table, **kw)[0], o)


@pytest.mark.L0
@pytest.mark.parametrize("padded", [False, True], ids=["dense", "padded"])
@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_context_parallel_caller_state(backend, variant, padded):
    """A caller-given state table beside the summaries: forward, the composed row is the fold started from the table's
    row 0 (the state beyond the farthest rank) and the forward equals the plain op on the table with that row swapped
    in, bitwise; backward, a caller ``d_final_state`` beside the following summaries equals the raw backward on the
    table with its last row replaced by the fold started from it, bitwise (every other row is read as given).  The
    table is dense or a padded view; the plain op reads the swapped copy, which is dense either way."""
    case = cp_case(variant, [1400, 3400, 200, 1000, 2192], 0.9)
    bounds, slabs = case.cu.tolist(), 4
    slab_len = case.T // slabs
    cus = [cp_local_cu(bounds, slab_len, r) for r in range(slabs)]
    slab_leaves = [thd_tensors(case, window=(r * slab_len, (r + 1) * slab_len)) for r in range(slabs)]
    set_seed(SEED + 47)
    dO = to_thd(torch.randn(case.B, case.T, case.HO, case.V, device="cuda") * 0.1).to(case.v.dtype)
    with waive_unsupported(backend, variant):
        summaries = [cp_forward_prepare(case, slab_leaves[r], cus[r]) for r in range(slabs)]
    h_all = torch.stack([s[0] for s in summaries])
    m_all = torch.stack([s[1] for s in summaries])
    bwd_summaries = [cp_backward_prepare(case, slab_leaves[r], cus[r], dO[r * slab_len : (r + 1) * slab_len]) for r in range(slabs)]
    g_all = torch.stack([s[0] for s in bwd_summaries])
    t_all = torch.stack([s[1] for s in bwd_summaries])
    main_op = getattr(la_ops, CP_PREFIX[variant])
    raw = getattr(torch.ops.cudnn, f"{CP_PREFIX[variant]}_bwd")
    checked = 0
    for r in range(slabs):
        preceding_rank_start, following_rank_stop = cp_rank_bounds(bounds, slab_len, r)
        N = cus[r].numel() - 1
        args, kw = cp_main_call(case, slab_leaves[r], cus[r])
        if preceding_rank_start < r:
            table = cp_state_table(N, case, padded)
            o, _, _, composed = main_op(
                *args, initial_state=table, preceding_state_update=h_all[preceding_rank_start:r], preceding_transition=m_all[preceding_rank_start:r], **kw
            )
            x = table[0].double()
            for j in range(preceding_rank_start, r):
                x = cp_fold(variant, x, h_all[j].double(), m_all[j].double())
            assert composed.shape == (1, case.HO, case.V, case.K)
            assert rms_ratio(composed[0], x) < CP_FOLD_TOL, f"rank {r}: composed row from the caller's row rms ratio {rms_ratio(composed[0], x):.3e}"
            swapped = table.clone()
            swapped[0] = composed[0]
            assert_bitwise(f"o[{variant}, rank {r} caller table + summaries]", main_op(*args, initial_state=swapped, **kw)[0], o)
            checked += 1
        if r + 1 < following_rank_stop:
            dfs = cp_state_table(N, case, padded)
            do_r = dO[r * slab_len : (r + 1) * slab_len]
            extra = dict(
                d_final_state=dfs,
                following_state_grad=g_all[r + 1 : following_rank_stop],
                following_transition=t_all[r + 1 : following_rank_stop],
                plan_name=f"{variant}_frost",
            )
            dx = dfs[-1].double()  # the reverse composition walks the following ranks from the farthest one down to rank r + 1
            for j in range(following_rank_stop - 1, r, -1):
                dx = cp_fold(variant, dx, g_all[j].double(), t_all[j].double())
            swapped = dfs.clone()
            swapped[-1] = dx.float()
            if variant in NO_BETA_VARIANTS:
                q, k, v, g = slab_leaves[r]
                got = raw(do_r, v, g, case.gates["A"], k, q, cus[r], dt_bias=case.gates["dt_bias"], **extra)
                want = raw(do_r, v, g, case.gates["A"], k, q, cus[r], dt_bias=case.gates["dt_bias"], d_final_state=swapped, plan_name=f"{variant}_frost")
            else:
                q, k, v, g, beta, *w = slab_leaves[r]
                n = (int(case.n),) if variant in HOUSEHOLDER_VARIANTS else ()
                got = raw(do_r, q, k, v, g, beta, *w, cus[r], *n, float(case.K**-0.5), **extra)
                want = raw(do_r, q, k, v, g, beta, *w, cus[r], *n, float(case.K**-0.5), d_final_state=swapped, plan_name=f"{variant}_frost")
            for name, a, b in zip(cp_grad_leaves(variant), got, want):
                if name is not None:
                    assert_rms_close(f"d{name}[{variant}, rank {r} caller d_final_state + following summaries]", a, b, CP_CALLER_BWD_TOL)
            checked += 1
    assert checked >= 2


@pytest.mark.L0
@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_context_parallel_boundary_summaries(backend, variant):
    """The protocol's boundary summaries come from a two-entry device view of ``cu_seqlens`` with no host read: the
    forward summary over ``cu[-2:]`` (an offset first entry) and the backward summary over ``cu[:2]`` (trailing tokens
    ignored) match the full-slab summaries' boundary rows; a lone sequence may be spanned differently, so the state
    rows agree to fp32 composition rounding and the transitions, bounded by the identity, in absolute terms."""
    case = cp_case(variant, [1400, 3400, 200, 1000, 2192], 0.9)
    set_seed(SEED + 43)
    dO = to_thd(torch.randn(case.B, case.T, case.HO, case.V, device="cuda") * 0.1).to(case.v.dtype)
    summary = getattr(la_ops, f"{CP_PREFIX[variant]}_summary")
    summary_bwd = getattr(la_ops, f"{CP_PREFIX[variant]}_summary_bwd")
    plan = dict(plan_name=f"{variant}_summary_frost")
    if variant in NO_BETA_VARIANTS:
        q, k, v, g = thd_tensors(case)
        params = dict(dt_bias=case.gates["dt_bias"], **plan)
        forward = lambda cu: summary(v, g, case.gates["A"], k, cu, **params)
        backward = lambda cu: summary_bwd(dO, g, case.gates["A"], q, cu, output_transition=True, **params)
    else:
        q, k, v, g, beta, *w = thd_tensors(case)
        n = (case.n,) if variant in HOUSEHOLDER_VARIANTS else ()
        forward = lambda cu: summary(k, v, g, beta, *w, cu, *n, **plan)
        backward = lambda cu: summary_bwd(q, k, g, beta, dO, cu, *n, scale=float(case.K**-0.5), output_transition=True, **plan)
    with waive_unsupported(backend, variant):
        h_full, m_full = forward(case.cu)
    h_last, m_last = forward(case.cu[-2:])
    g_full, t_full = backward(case.cu)
    g_first, t_first = backward(case.cu[:2])
    assert_rms_close(f"H[{variant}, boundary view]", h_last, h_full[-1:], 1e-2)
    assert_rms_close(f"G[{variant}, boundary view]", g_first, g_full[:1], 1e-2)
    for name, got, want in (("M", m_last, m_full[-1:]), ("T", t_first, t_full[:1])):
        assert torch.isfinite(got).all()
        assert (got - want).abs().max().item() < 1e-2, f"{name}[{variant}, boundary view] differs from the full-slab row"


@pytest.mark.L0
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_context_parallel_arguments(backend):
    """The composed summaries come as an fp32 pair of matching rank count shaped like the summary ops' outputs, and
    never with the in-place state modes."""
    case = cp_case("gdn", [512, 512], 0.9)
    q, k, v, g, beta = thd_tensors(case)
    h = torch.zeros(2, case.HO, case.V, case.K, device="cuda")
    m = torch.zeros(2, case.HO, case.K, case.K, device="cuda")
    with pytest.raises(ValueError, match="come together"):
        la_ops.gated_delta_net(q, k, v, g, beta, case.cu, preceding_state_update=h)
    with pytest.raises(TypeError, match="float32"):
        la_ops.gated_delta_net(q, k, v, g, beta, case.cu, preceding_state_update=h.bfloat16(), preceding_transition=m)
    with pytest.raises(ValueError, match="same rank count"):
        la_ops.gated_delta_net(q, k, v, g, beta, case.cu, preceding_state_update=h[:1], preceding_transition=m)
    with pytest.raises(ValueError, match="must be \\[P, "):
        la_ops.gated_delta_net(q, k, v, g, beta, case.cu, preceding_state_update=h, preceding_transition=m[:, :, :1])
    with pytest.raises(ValueError, match="overwrite_initial_state"):
        la_ops.gated_delta_net(
            q, k, v, g, beta, case.cu, initial_state=random_state(case), overwrite_initial_state=True, preceding_state_update=h, preceding_transition=m
        )
    with waive_unsupported(backend, "gdn"):
        o, fs, checkpoints, composed = la_ops.gated_delta_net(
            q, k, v, g, beta, case.cu, preceding_state_update=h[:0], preceding_transition=m[:0], plan_name="gdn_frost"
        )
    assert composed.numel() == 0 and checkpoints.numel() == 0 and fs.numel() == 0
    assert_bitwise("o[gdn, empty slice]", o, la_ops.gated_delta_net(q, k, v, g, beta, case.cu, plan_name="gdn_frost")[0])


@pytest.mark.L0
@pytest.mark.parametrize("backend, variant", [("cutile", "gdn"), ("hopper", "kda"), ("hopper_cuda", "kda"), ("hopper_cuda", "gdn")], indirect=["backend"])
def test_context_parallel_declines_non_frost_engines(backend, variant):
    """Only the FROST engines fold composed summaries into the boundary state row and start the backward from the
    forward's composed row; a pinned non-FROST plan that serves the graph without them declines the graph with them
    (the summaries forward, the composed row alone backward: the last rank's call) instead of running it without them."""
    case = cp_case(variant, [512, 512], 0.9)
    q, k, v, g, beta = thd_tensors(case)
    with waive_unsupported(backend, variant):
        pinned_op(backend, variant)(q, k, v, g, beta, case.cu)
    h = torch.zeros(2, case.HO, case.V, case.K, device="cuda")
    m = torch.zeros(2, case.HO, case.K, case.K, device="cuda")
    with pytest.raises(cudnn.cudnnGraphNotSupportedError, match=backend.plan(variant)):
        pinned_op(backend, variant)(q, k, v, g, beta, case.cu, preceding_state_update=h, preceding_transition=m)
    raw = getattr(torch.ops.cudnn, f"{CP_PREFIX[variant]}_bwd")
    dO = torch.randn_like(v)
    try:
        raw(dO, q, k, v, g, beta, case.cu, float(case.K**-0.5), plan_name=backend.plan(variant))
    except cudnn.cudnnGraphNotSupportedError:
        return
    with pytest.raises(cudnn.cudnnGraphNotSupportedError, match=backend.plan(variant)):
        raw(dO, q, k, v, g, beta, case.cu, float(case.K**-0.5), composed_initial_state=h[:1], plan_name=backend.plan(variant))
