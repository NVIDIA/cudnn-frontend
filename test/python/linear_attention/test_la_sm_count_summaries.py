# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Linear-attention ops: the matrix-transition summaries of batches above the SM count."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from .la_common import (  # noqa: E402
    G_TOL,
    INVARIANT_TOL,
    LONG_FWD_TOL,
    M_TOL,
    SEED,
    SUMMARY_VARIANTS,
    assert_bitwise,
    assert_rms_close,
    assert_state_close,
    long_case,
    long_reference_grads,
    oracle_m,
    over_sm_shape,
    random_state,
    reference,
    run_summary,
    run_summary_bwd,
    sequence_window,
    sm_count,
    soften,
    summary_bwd_inputs,
)

pytestmark = [
    pytest.mark.L0,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA"),
]


def assert_summary_over_sm(case, state0):
    """final_state and transition of the summary op: the second call bitwise the first, every sequence within ``INVARIANT_TOL``
    of its own ``batch_invariant`` run (the transition per head), an empty sequence's final_state bitwise its initial state
    (zero without one) and its transition the identity, final_state within the fp64 reference's tolerance and the transition
    within the fp64 product oracle's."""
    h, m = run_summary(case, initial_state=state0)
    h2, m2 = run_summary(case, initial_state=state0)
    assert_bitwise("second call final_state", h2, h)
    assert_bitwise("second call transition", m2, m)
    eye = torch.eye(case.K, device="cuda", dtype=m.dtype).expand(case.HO, case.K, case.K)
    for n in range(case.N):
        if int(case.cu[n + 1]) == int(case.cu[n]):
            assert_bitwise(f"final_state of the empty sequence {n}", h[n], state0[n] if state0 is not None else torch.zeros_like(h[n]))
            assert torch.equal(m[n], eye), f"transition of the empty sequence {n} is not the identity"
            continue
        alone = sequence_window(case, n, n + 1)
        h_alone, m_alone = run_summary(alone, initial_state=state0[n : n + 1].clone() if state0 is not None else None, batch_invariant=True)
        assert_rms_close(f"final_state seq {n} vs its own run", h[n : n + 1], h_alone, INVARIANT_TOL)
        assert_state_close(f"transition seq {n} vs its own run", m[n : n + 1], m_alone, INVARIANT_TOL)
    assert_rms_close("final_state vs fp64", h, reference(case, initial_state=state0)[1], LONG_FWD_TOL)
    assert_state_close("transition vs fp64", m, oracle_m(case), M_TOL[case.dtype])


@pytest.mark.L0
@pytest.mark.parametrize("with_state", [False, True], ids=["zero_seed", "initial_state"])
@pytest.mark.parametrize("variant", SUMMARY_VARIANTS)
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_over_sm_summary_dense(backend, variant, with_state):
    """A dense batch of the SM count plus about a quarter in tiles, 2048 tokens per sequence, the SM-count boundary inside a
    sequence: final_state and transition against every sequence's own ``batch_invariant`` run and the fp64 oracles."""
    heads, B, _, _ = over_sm_shape()
    case = soften(long_case(variant, [2048] * B, H=heads, HK=heads, HV=heads))
    assert_summary_over_sm(case, random_state(case, seed=SEED + 5) if with_state else None)


@pytest.mark.L0
@pytest.mark.parametrize("with_state", [False, True], ids=["zero_seed", "initial_state"])
@pytest.mark.parametrize("variant", SUMMARY_VARIANTS)
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_over_sm_summary_one_sequence(backend, variant, with_state):
    """One sequence of 2048 tokens at heads a quarter above the SM count (the context-parallel protocol summarizes one sequence):
    final_state and transition against its ``batch_invariant`` run and the fp64 oracles."""
    heads = sm_count() + sm_count() // 4
    case = soften(long_case(variant, [2048], H=heads, HK=heads, HV=heads))
    assert_summary_over_sm(case, random_state(case, seed=SEED + 5) if with_state else None)


@pytest.mark.L0
@pytest.mark.parametrize("variant", SUMMARY_VARIANTS)
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_over_sm_summary_ragged(backend, variant):
    """The dense shape with lengths alternating 2048 and 4096 tokens (the longest twice the shortest): final_state and transition
    against every sequence's own ``batch_invariant`` run and the fp64 oracles."""
    heads, B, _, _ = over_sm_shape()
    case = soften(long_case(variant, [4096 if b % 2 else 2048 for b in range(B)], H=heads, HK=heads, HV=heads))
    assert_summary_over_sm(case, random_state(case, seed=SEED + 5))


@pytest.mark.L0
@pytest.mark.parametrize("with_state", [False, True], ids=["zero_seed", "initial_state"])
@pytest.mark.parametrize("variant", SUMMARY_VARIANTS)
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_over_sm_summary_empty_sequence(backend, variant, with_state):
    """The dense shape with the last sequence empty: that sequence's final_state bitwise its initial state (zero without one) and
    its transition the identity, the other sequences against their own ``batch_invariant`` runs and the fp64 oracles."""
    heads, B, _, _ = over_sm_shape()
    case = soften(long_case(variant, [2304] * (B - 1) + [0], H=heads, HK=heads, HV=heads))
    assert_summary_over_sm(case, random_state(case, seed=SEED + 5) if with_state else None)


def assert_summary_bwd_over_sm(case, with_seed, *, head_chunk_size=4):
    """d_initial_state and transition of the backward summary op: the second call bitwise the first, every sequence within
    ``INVARIANT_TOL`` of its own ``batch_invariant`` run (the transition per head), an empty sequence's d_initial_state bitwise
    its d_final_state (zero without one) and its transition the identity, the transition within the fp64 product oracle's
    tolerance and, for the sequence holding the SM-count boundary and the last non-empty one, d_initial_state within the fp64
    adjoint's."""
    d_o, _, d0 = summary_bwd_inputs(case)
    seed = d0 if with_seed else None
    x, t = run_summary_bwd(case, d_o, d_final_state=seed, output_transition=True)
    x2, t2 = run_summary_bwd(case, d_o, d_final_state=seed, output_transition=True)
    assert_bitwise("second call d_initial_state", x2, x)
    assert_bitwise("second call transition", t2, t)
    bounds = case.cu.tolist()
    filled = [n for n in range(case.N) if bounds[n + 1] > bounds[n]]
    eye = torch.eye(case.K, device="cuda", dtype=t.dtype).expand(case.HO, case.K, case.K)
    for n in range(case.N):
        if n not in filled:
            assert_bitwise(f"d_initial_state of the empty sequence {n}", x[n], d0[n] if with_seed else torch.zeros_like(x[n]))
            assert torch.equal(t[n], eye), f"transition of the empty sequence {n} is not the identity"
            continue
        s, e = bounds[n], bounds[n + 1]
        alone = sequence_window(case, n, n + 1)
        d_final = d0[n : n + 1].clone() if with_seed else None
        x_alone, t_alone = run_summary_bwd(alone, d_o[s:e].contiguous(), d_final_state=d_final, output_transition=True, batch_invariant=True)
        assert_rms_close(f"d_initial_state seq {n} vs its own run", x[n : n + 1], x_alone, INVARIANT_TOL)
        assert_state_close(f"transition seq {n} vs its own run", t[n : n + 1], t_alone, INVARIANT_TOL)
        if n in (min(sm_count() // case.HO, filled[-1]), filled[-1]):
            zero = torch.zeros_like(d0[n : n + 1])
            want = long_reference_grads(alone, zero, d_o[s:e], d_final if with_seed else zero, head_chunk_size=head_chunk_size)["initial_state"]
            assert_state_close(f"d_initial_state seq {n} vs fp64", x[n : n + 1].double(), want, G_TOL)
    assert_state_close("transition vs fp64", t, oracle_m(case).transpose(-1, -2), M_TOL[case.dtype])


@pytest.mark.L0
@pytest.mark.parametrize("with_seed", [False, True], ids=["zero_seed", "d_final_state"])
@pytest.mark.parametrize("variant", SUMMARY_VARIANTS)
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_over_sm_summary_bwd_dense(backend, variant, with_seed):
    """A dense batch of the SM count plus about a quarter in tiles, 2048 tokens per sequence, the SM-count boundary inside a
    sequence: d_initial_state and transition against every sequence's own ``batch_invariant`` run and the fp64 oracles."""
    heads, B, _, _ = over_sm_shape()
    case = soften(long_case(variant, [2048] * B, H=heads, HK=heads, HV=heads))
    assert_summary_bwd_over_sm(case, with_seed)


@pytest.mark.L0
@pytest.mark.parametrize("with_seed", [False, True], ids=["zero_seed", "d_final_state"])
@pytest.mark.parametrize("variant", SUMMARY_VARIANTS)
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_over_sm_summary_bwd_one_sequence(backend, variant, with_seed):
    """One sequence of 2048 tokens at heads a quarter above the SM count: d_initial_state and transition against its
    ``batch_invariant`` run and the fp64 oracles (the adjoint 16 heads at a time)."""
    heads = sm_count() + sm_count() // 4
    case = soften(long_case(variant, [2048], H=heads, HK=heads, HV=heads))
    assert_summary_bwd_over_sm(case, with_seed, head_chunk_size=16)


@pytest.mark.L0
@pytest.mark.parametrize("variant", SUMMARY_VARIANTS)
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_over_sm_summary_bwd_ragged(backend, variant):
    """The dense shape with lengths alternating 2048 and 4096 tokens (the longest twice the shortest): d_initial_state and
    transition against every sequence's own ``batch_invariant`` run and the fp64 oracles."""
    heads, B, _, _ = over_sm_shape()
    case = soften(long_case(variant, [4096 if b % 2 else 2048 for b in range(B)], H=heads, HK=heads, HV=heads))
    assert_summary_bwd_over_sm(case, True)


@pytest.mark.L0
@pytest.mark.parametrize("with_seed", [False, True], ids=["zero_seed", "d_final_state"])
@pytest.mark.parametrize("variant", SUMMARY_VARIANTS)
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_over_sm_summary_bwd_empty_sequence(backend, variant, with_seed):
    """The dense shape with the last sequence empty: that sequence's d_initial_state bitwise its d_final_state (zero without one)
    and its transition the identity, the other sequences against their own ``batch_invariant`` runs and the fp64 oracles."""
    heads, B, _, _ = over_sm_shape()
    case = soften(long_case(variant, [2304] * (B - 1) + [0], H=heads, HK=heads, HV=heads))
    assert_summary_bwd_over_sm(case, with_seed)
