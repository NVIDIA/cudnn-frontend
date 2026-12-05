# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Linear-attention ops: batches at and above the SM count, slot capacity, packed ragged batches and the host-side piece rules."""

from __future__ import annotations

import itertools
import math

import pytest

torch = pytest.importorskip("torch")

from .la_common import (  # noqa: E402
    CHANNEL_VARIANTS,
    CHUNK,
    EXPANDED_LEAVES,
    INVARIANT_TOL,
    LONG_FWD_TOL,
    LONG_GATE_GRAD_TOL,
    LONG_STATE_GRAD_TOL,
    M_TOL,
    NO_BETA_VARIANTS,
    SCALAR_GATE_VARIANTS,
    SEED,
    STEEP_VARIANTS,
    SUMMARY_VARIANTS,
    VARIANTS,
    assert_bitwise,
    assert_bwd_parity,
    assert_fwd_parity,
    assert_long_grads_close,
    assert_rms_close,
    assert_state_close,
    bits,
    clear_caches,
    grouped_bc_supported,
    half_sm_case,
    long_case,
    long_grads,
    long_reference_grads,
    make_case,
    mamba2_summary,
    mamba2_summary_bwd,
    near_half_sm_case,
    op_args,
    op_tail,
    oracle_m,
    over_sm_shape,
    pinned_op,
    random_state,
    reference,
    run_fwd,
    run_summary,
    sequence_window,
    set_seed,
    sm_count,
    state_pool,
    steep_gate,
    summary_bwd_inputs,
    thd_tensors,
    waive_unsupported,
    window,
)
from .reference_gdn import rms_ratio  # noqa: E402

pytestmark = [
    pytest.mark.L0,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA"),
]


# ---------------------------------------------------------------------------
# Heads at half the SM count: the default call against its batch_invariant run and the fp64 reference
# ---------------------------------------------------------------------------
NEAR_HALF_SM_VARIANTS = ("kda", "gdn2")


def assert_half_sm_matches_invariant(backend, case, state0):
    """o and final_state bitwise the ``batch_invariant`` run's and, with a state, within the fp64 reference's tolerance."""
    o, fs = run_fwd(backend, case, initial_state=state0, output_final_state=True)
    o_u, fs_u = run_fwd(backend, case, initial_state=state0, output_final_state=True, batch_invariant=True)
    assert_bitwise("o default-vs-invariant", o, o_u)
    assert_bitwise("final_state default-vs-invariant", fs, fs_u)
    if state0 is not None:
        o_ref, fs_ref = reference(case, initial_state=state0)
        assert_rms_close("o vs fp64", o, o_ref, LONG_FWD_TOL)
        assert_rms_close("final_state vs fp64", fs, fs_ref, LONG_FWD_TOL)
    return o, fs


@pytest.mark.L0
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("state_dtype", [None, torch.float32], ids=["no_state", "fp32_state"])
@pytest.mark.parametrize("variant", VARIANTS)
def test_half_sm_fwd_matches_invariant_and_reference(backend, variant, state_dtype):
    """One sequence on half the SMs: o and final_state bitwise the ``batch_invariant`` run's and within the fp64 tolerance."""
    case = half_sm_case(variant)
    assert_half_sm_matches_invariant(backend, case, random_state(case) if state_dtype is not None else None)


@pytest.mark.L0
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("fold", ["v_heads", "q_heads"])
@pytest.mark.parametrize("variant", VARIANTS)
def test_half_sm_head_folds(backend, variant, fold):
    """Head folds at half the SM count: half the v heads (one v head serves two output heads) or half the q heads; o and
    final_state bitwise the ``batch_invariant`` run's and within the fp64 tolerance."""
    heads = sm_count() // 2
    case = half_sm_case(variant, HV=heads // 2) if fold == "v_heads" else half_sm_case(variant, heads=heads // 2, HK=heads, HV=heads)
    if not grouped_bc_supported(variant, case.H, case.HK, case.HV):
        pytest.skip("Mamba-2 groups B and C together and x carries every head")
    assert_half_sm_matches_invariant(backend, case, random_state(case))


@pytest.mark.L0
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("variant", VARIANTS)
def test_half_sm_zero_length_sequence_passes_through(backend, variant):
    """Two sequences, one empty: the empty sequence's initial state passes through bitwise and the other is bitwise the
    ``batch_invariant`` run's."""
    case = half_sm_case(variant, seq_lens=(4096, 0))
    state0 = random_state(case)
    o, fs = assert_half_sm_matches_invariant(backend, case, state0)
    assert_bitwise("empty sequence final_state passthrough", fs[1], state0[1])


@pytest.mark.L0
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("variant", VARIANTS)
def test_half_sm_checkpoint_series_bitwise(backend, variant):
    """The checkpoint series is bitwise the ``batch_invariant`` run's."""
    case = half_sm_case(variant)
    state0 = random_state(case)
    checkpoint = 2 * CHUNK[variant]
    rows = (case.T * case.n - 1) // checkpoint + 1
    o, fs, series = run_fwd(backend, case, initial_state=state0, output_final_state=True, checkpoint_every_n_tokens=checkpoint)
    o_u, fs_u, series_u = run_fwd(backend, case, initial_state=state0, output_final_state=True, checkpoint_every_n_tokens=checkpoint, batch_invariant=True)
    assert_bitwise("o", o, o_u)
    assert_bitwise("final_state", fs, fs_u)
    assert_bitwise("state_checkpoints", series[:rows], series_u[:rows])


@pytest.mark.L0
@pytest.mark.parametrize("padded", [False, True])
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("variant", VARIANTS)
def test_half_sm_state_indices_bitwise(backend, variant, padded):
    """``state_indices`` (the pool implies ``overwrite_initial_state``): output and pool rows bitwise the packed run's, spare
    rows untouched, the pool intermediates back as ``final_state``."""
    case = half_sm_case(variant)
    packed = random_state(case)
    o_ref, fs_ref = run_fwd(backend, case, initial_state=packed.clone(), output_final_state=True)
    pool, indices, spare = state_pool(case, packed, padded=padded)
    o, fs = run_fwd(backend, case, initial_state=pool, state_indices=indices, output_final_state=True)
    assert fs is pool
    assert_bitwise("o", o, o_ref)
    assert_bitwise("final_state", pool[indices.long()], fs_ref)
    assert (pool[spare] == 3.14159).all()


@pytest.mark.L0
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("with_state", [False, True], ids=["zero_seed", "seeded"])
@pytest.mark.parametrize("variant", SUMMARY_VARIANTS)
def test_half_sm_summary_bitwise(backend, variant, with_state):
    """The summary: the transition M is bitwise the ``batch_invariant`` run's; H is bitwise the forward's final state
    (GDN / GDP) or matches the ``batch_invariant`` run's H, bitwise from a zero seed and within tolerance from a seed
    (KDA / GDN-2)."""
    case = half_sm_case(variant)
    state0 = random_state(case) if with_state else None
    h, m = run_summary(case, initial_state=state0)
    h_u, m_u = run_summary(case, initial_state=state0, batch_invariant=True)
    if variant in ("gdn", "gdp"):
        final_state = run_fwd(backend, case, initial_state=state0, output_final_state=True)[1]
        assert_bitwise("H vs prefill final_state", h, final_state.float())
    elif with_state:
        assert_rms_close("H default-vs-invariant", h, h_u, INVARIANT_TOL)
    else:
        assert_bitwise("H default-vs-invariant", h, h_u)
    assert_bitwise("M default-vs-invariant", m, m_u)


@pytest.mark.L0
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("with_state", [False, True], ids=["zero_seed", "seeded"])
@pytest.mark.parametrize("variant", NEAR_HALF_SM_VARIANTS)
def test_near_half_sm_summary_matches_invariant_and_reference(backend, variant, with_state):
    """The summary of one sequence on heads just under half the SM count: H within the long-sequence tolerance of the
    ``batch_invariant`` run's and, from a seed, of the fp64 reference; M within the fp64 product oracle's tolerance on a
    quarter of the length."""
    case = near_half_sm_case(variant)
    state0 = random_state(case) if with_state else None
    h, m = run_summary(case, initial_state=state0)
    h_u, m_u = run_summary(case, initial_state=state0, batch_invariant=True)
    assert_rms_close("H default-vs-invariant", h, h_u, INVARIANT_TOL)
    if with_state:
        assert_rms_close("H vs fp64", h, reference(case, initial_state=state0)[1], LONG_FWD_TOL)
    short = near_half_sm_case(variant, seq_lens=(1024,))
    assert_state_close("M vs fp64", run_summary(short)[1], oracle_m(short), M_TOL[short.dtype])


def assert_near_half_sm_matches_invariant(backend, case, state0):
    """o and final_state within the long-sequence tolerance of the ``batch_invariant`` run's and, with a state, within the
    fp64 reference's tolerance."""
    o, fs = run_fwd(backend, case, initial_state=state0, output_final_state=True)
    o_u, fs_u = run_fwd(backend, case, initial_state=state0, output_final_state=True, batch_invariant=True)
    assert_rms_close("o default-vs-invariant", o, o_u.float(), INVARIANT_TOL)
    assert_rms_close("final_state default-vs-invariant", fs, fs_u.float(), INVARIANT_TOL)
    if state0 is not None:
        o_ref, fs_ref = reference(case, initial_state=state0)
        assert_rms_close("o vs fp64", o, o_ref, LONG_FWD_TOL)
        assert_rms_close("final_state vs fp64", fs, fs_ref, LONG_FWD_TOL)
    return o, fs


@pytest.mark.L0
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("state_dtype", [None, torch.float32], ids=["no_state", "fp32_state"])
@pytest.mark.parametrize("variant", NEAR_HALF_SM_VARIANTS)
def test_near_half_sm_fwd_matches_invariant_and_reference(backend, variant, state_dtype):
    """One sequence on heads just under half the SM count: o and final_state within the long-sequence tolerance of the
    ``batch_invariant`` run's and within the fp64 tolerance."""
    case = near_half_sm_case(variant)
    assert_near_half_sm_matches_invariant(backend, case, random_state(case) if state_dtype is not None else None)


@pytest.mark.L0
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("variant", NEAR_HALF_SM_VARIANTS)
def test_near_half_sm_checkpoint_series(backend, variant):
    """The checkpoint series within the long-sequence tolerance of the ``batch_invariant`` run's."""
    case = near_half_sm_case(variant)
    state0 = random_state(case)
    checkpoint = 2 * CHUNK[variant]
    rows = (case.T * case.n - 1) // checkpoint + 1
    o, fs, series = run_fwd(backend, case, initial_state=state0, output_final_state=True, checkpoint_every_n_tokens=checkpoint)
    o_u, fs_u, series_u = run_fwd(backend, case, initial_state=state0, output_final_state=True, checkpoint_every_n_tokens=checkpoint, batch_invariant=True)
    assert_rms_close("o", o, o_u.float(), INVARIANT_TOL)
    assert_rms_close("final_state", fs, fs_u.float(), INVARIANT_TOL)
    assert_rms_close("state_checkpoints", series[:rows], series_u[:rows].float(), INVARIANT_TOL)


@pytest.mark.L0
@pytest.mark.parametrize("padded", [False, True])
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("variant", NEAR_HALF_SM_VARIANTS)
def test_near_half_sm_state_indices_bitwise(backend, variant, padded):
    """``state_indices`` on heads just under half the SM count: output and pool rows bitwise the packed run's, spare rows
    untouched, the pool intermediates back as ``final_state``."""
    case = near_half_sm_case(variant)
    packed = random_state(case)
    o_ref, fs_ref = run_fwd(backend, case, initial_state=packed.clone(), output_final_state=True)
    pool, indices, spare = state_pool(case, packed, padded=padded)
    o, fs = run_fwd(backend, case, initial_state=pool, state_indices=indices, output_final_state=True)
    assert fs is pool
    assert_bitwise("o", o, o_ref)
    assert_bitwise("final_state", pool[indices.long()], fs_ref)
    assert (pool[spare] == 3.14159).all()


@pytest.mark.L1
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("variant", CHANNEL_VARIANTS)
@pytest.mark.parametrize("batch", [33, 129])
@pytest.mark.parametrize("backward", [False, True], ids=["forward", "backward"])
def test_parallel_descriptor_batches(backend, variant, batch, backward):
    """Batches of 33 and 129 sequences with lengths 0, 1, 15, 17 and 33 tokens, forward and backward."""
    lengths = [[0, 1, 15, 17, 33][i % 5] for i in range(batch)]
    case = make_case(variant, torch.bfloat16, seq_lens=lengths, H=2, K=64, V=64)
    if backward:
        assert_bwd_parity(backend, case)
    else:
        assert_fwd_parity(backend, case)


# ---------------------------------------------------------------------------
# Batches above the SM count in (sequence, head) tiles
# ---------------------------------------------------------------------------


def over_sm_case(variant):
    """``(case, b0, h0)`` of a long dense batch above the SM count: ``over_sm_shape`` at 16384 tokens per sequence."""
    heads, B, b0, h0 = over_sm_shape()
    return long_case(variant, [16384] * B, H=heads, HK=heads, HV=heads), b0, h0


LEADING_BITWISE_ALONE = CHANNEL_VARIANTS  # the leading tiles are bitwise the sequences run alone (``run_fwd_alone``)
LEADING_BITWISE_VARIANTS = ("mamba2",) + LEADING_BITWISE_ALONE  # Mamba-2: bitwise the ``batch_invariant`` run; GDN, GDP: within tolerance


def sm_groups(N, heads):
    """Consecutive sequence groups ``(s0, s1)``, as few as fit the SM count each (tiles in (S / 2, S]), so every group alone is a
    batch of at most the SM count in tiles and more than half of it."""
    S = sm_count()
    g = 1
    while -(-N // g) * heads > S:
        g += 1
    base, extra = divmod(N, g)
    sizes = [base + 1] * extra + [base] * (g - extra)
    if min(sizes) * heads <= S // 2:
        pytest.skip(f"no SM-count grouping of {N} sequences x {heads} heads on {S} SMs")
    bounds = [0]
    for size in sizes:
        bounds.append(bounds[-1] + size)
    return list(zip(bounds[:-1], bounds[1:]))


def run_fwd_alone(backend, case, *, initial_state=None, **kw):
    """The outputs of a case from its sequences run alone: the groups of ``sm_groups`` as separate calls, the outputs (tokens,
    states, checkpoint rows) concatenated in sequence order; a checkpoint series carries only the rows the sequences fill (the
    whole-batch series has its unwritten capacity rows at the end)."""
    checkpoint = int(kw.get("checkpoint_every_n_tokens") or 0)
    outs = []
    for s0, s1 in sm_groups(case.N, case.HO):
        alone = sequence_window(case, s0, s1)
        state = initial_state[s0:s1].contiguous() if initial_state is not None else None
        out = list(run_fwd(backend, alone, initial_state=state, **kw))
        if checkpoint:
            out[2] = out[2][: sum((length * alone.n - 1) // checkpoint + 1 for length in alone.cu.diff().tolist() if length > 0)]
        outs.append(out)
    return tuple(torch.cat([out[i] for out in outs]) for i in range(len(outs[0])))


def run_fwd_whole(backend, case, **kw):
    """The whole-sequence reference of a batch above the SM count: the sequences run alone for ``LEADING_BITWISE_ALONE`` families,
    the ``batch_invariant`` run otherwise."""
    if case.variant in LEADING_BITWISE_ALONE:
        return run_fwd_alone(backend, case, **kw)
    return run_fwd(backend, case, batch_invariant=True, **kw)


def assert_matches_whole(case, b0, h0, got, want, tol, *, name, remainder_bitwise=False):
    """The leading tiles (sequences before ``b0`` and the heads below ``h0`` of ``b0``) bitwise the whole-sequence run for
    ``LEADING_BITWISE_VARIANTS`` and within ``tol`` otherwise; the remainder tiles within ``tol``, or bitwise with
    ``remainder_bitwise``.  ``got`` / ``want`` are ``[T, HO, ...]`` outputs or ``[N, HO, ...]`` states."""
    per_sequence = got.shape[0] == case.N
    bounds = case.cu.tolist()
    leading_bitwise = case.variant in LEADING_BITWISE_VARIANTS

    def check(label, a, b, bitwise):
        if a.numel() == 0:
            return
        if bitwise:
            assert_bitwise(label, a, b)
        else:
            assert_rms_close(label, a, b.float(), tol)

    for b in range(case.N):
        rows = slice(b, b + 1) if per_sequence else slice(bounds[b], bounds[b + 1])
        if not per_sequence and bounds[b + 1] == bounds[b]:
            continue
        if b < b0:
            check(f"{name} seq {b} (leading)", got[rows], want[rows], leading_bitwise)
        elif b == b0:
            check(f"{name} seq {b} heads < {h0} (leading)", got[rows, :h0], want[rows, :h0], leading_bitwise)
            check(f"{name} seq {b} heads >= {h0} (remainder)", got[rows, h0:], want[rows, h0:], remainder_bitwise)
        else:
            check(f"{name} seq {b} (remainder)", got[rows], want[rows], remainder_bitwise)


@pytest.mark.L0
@pytest.mark.parametrize("state_dtype", [None, torch.float32, torch.bfloat16], ids=["no_state", "fp32_state", "bf16_state"])
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("variant", VARIANTS)
def test_over_sm_fwd_matches_whole_and_reference(backend, variant, state_dtype):
    """A dense batch of the SM count plus a quarter in tiles: the leading tiles bitwise the whole-sequence run, the remainder within
    INVARIANT_TOL of it; with an fp32 state, o and final_state within LONG_FWD_TOL of the fp64 reference; a second call bitwise
    the first."""
    case, b0, h0 = over_sm_case(variant)
    state0 = random_state(case, dtype=state_dtype) if state_dtype is not None else None
    o, fs = run_fwd(backend, case, initial_state=state0, output_final_state=True)
    o2, fs2 = run_fwd(backend, case, initial_state=state0, output_final_state=True)
    assert_bitwise("second call o", o2, o)
    assert_bitwise("second call final_state", fs2, fs)
    o_u, fs_u = run_fwd_whole(backend, case, initial_state=state0, output_final_state=True)
    assert fs.dtype == fs_u.dtype == (state_dtype or torch.float32)
    assert_matches_whole(case, b0, h0, o, o_u, INVARIANT_TOL, name="o")
    assert_matches_whole(case, b0, h0, fs, fs_u, INVARIANT_TOL, name="final_state")
    if state_dtype is torch.float32:
        o_ref, fs_ref = reference(case, initial_state=state0)
        assert_rms_close("o vs fp64", o, o_ref, LONG_FWD_TOL)
        assert_rms_close("final_state vs fp64", fs, fs_ref, LONG_FWD_TOL)


@pytest.mark.L0
@pytest.mark.parametrize("padded", [False, True])
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("variant", VARIANTS)
def test_over_sm_state_indices(backend, variant, padded):
    """``state_indices`` on a batch above the SM count: the pool rows of every sequence are written in place (leading rows bitwise
    the packed run's, remainder rows within INVARIANT_TOL), spare rows untouched, the pool handed back as ``final_state``."""
    case, b0, h0 = over_sm_case(variant)
    packed = random_state(case)
    o_ref, fs_ref = run_fwd_whole(backend, case, initial_state=packed.clone(), output_final_state=True)
    pool, indices, spare = state_pool(case, packed, padded=padded)
    o, fs = run_fwd(backend, case, initial_state=pool, state_indices=indices, output_final_state=True)
    assert fs is pool
    assert_matches_whole(case, b0, h0, o, o_ref, INVARIANT_TOL, name="o")
    assert_matches_whole(case, b0, h0, pool[indices.long()], fs_ref, INVARIANT_TOL, name="pool rows")
    assert (pool[spare] == 3.14159).all()


@pytest.mark.L0
@pytest.mark.parametrize("cadence", [1, 2], ids=["chunk", "two_chunks"])
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("variant", VARIANTS)
def test_over_sm_checkpoint_series(backend, variant, cadence):
    """The checkpoint series of a batch above the SM count keeps the packed layout: the rows of the leading sequences bitwise the
    whole-sequence run's, every remainder row at the same token boundary within INVARIANT_TOL, row 0 of every sequence bitwise
    its incoming state."""
    checkpoint = cadence * CHUNK[variant]
    case, b0, h0 = over_sm_case(variant)
    state0 = random_state(case)
    _, _, series = run_fwd(backend, case, initial_state=state0, output_final_state=True, checkpoint_every_n_tokens=checkpoint)
    _, _, series_u = run_fwd_whole(backend, case, initial_state=state0, output_final_state=True, checkpoint_every_n_tokens=checkpoint)
    used = sum((length * case.n - 1) // checkpoint + 1 for length in case.cu.diff().tolist() if length > 0)
    assert series.shape[1:] == series_u.shape[1:] and series.shape[0] >= series_u.shape[0] >= used
    row = 0
    for n, length in enumerate(case.cu.diff().tolist()):
        rows = (length * case.n - 1) // checkpoint + 1 if length > 0 else 0
        if rows:
            assert_bitwise(f"seq {n} row 0", series[row], state0[n].to(series.dtype))
        for r in range(rows):
            if n < b0 and case.variant in LEADING_BITWISE_VARIANTS:
                assert_bitwise(f"seq {n} row {r} (leading)", series[row + r], series_u[row + r])
            elif n == b0 and case.variant in LEADING_BITWISE_VARIANTS:
                assert_bitwise(f"seq {n} row {r} heads < {h0} (leading)", series[row + r, :h0], series_u[row + r, :h0])
                assert_rms_close(f"seq {n} row {r} heads >= {h0} (remainder)", series[row + r, h0:], series_u[row + r, h0:].float(), INVARIANT_TOL)
            else:
                assert_rms_close(f"seq {n} row {r}", series[row + r], series_u[row + r].float(), INVARIANT_TOL)
        row += rows
    assert row <= series.shape[0]


@pytest.mark.L0
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("variant", VARIANTS)
def test_over_sm_ragged_and_empty(backend, variant):
    """Several lengths beyond the SM-count boundary: the sequence it falls in at the full length, then a short one and an empty one
    (and a 6144-token one where a fourth lies beyond it); outputs against the whole-sequence run, the empty sequence's state
    passed through."""
    heads, B, b0, h0 = over_sm_shape()
    if B - b0 < 3:
        pytest.skip("three sequences must lie beyond the SM-count boundary at this SM count")
    seq_lens = [16384] * b0 + [16384, 300, 0, 6144][: B - b0]
    case = long_case(variant, seq_lens, H=heads, HK=heads, HV=heads)
    state0 = random_state(case)
    o, fs = run_fwd(backend, case, initial_state=state0, output_final_state=True)
    o_u, fs_u = run_fwd_whole(backend, case, initial_state=state0, output_final_state=True)
    assert_matches_whole(case, b0, h0, o, o_u, INVARIANT_TOL, name="o")
    assert_matches_whole(case, b0, h0, fs, fs_u, INVARIANT_TOL, name="final_state")
    empty = seq_lens.index(0)
    assert_bitwise("empty sequence final_state passthrough", fs[empty], state0[empty])


@pytest.mark.L0
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("variant", VARIANTS)
def test_over_sm_alternating_lengths(backend, variant):
    """A batch above the SM count with lengths alternating T / 2 and T (no sequence long enough for the length-rule chain to
    cut): o and final_state bitwise the sequences run alone in groups that fit the SM count for ``LEADING_BITWISE_VARIANTS``,
    within INVARIANT_TOL otherwise."""
    heads, B, _, _ = over_sm_shape()
    seq_lens = [8192 if b % 2 else 16384 for b in range(B)]
    case = long_case(variant, seq_lens, H=heads, HK=heads, HV=heads)
    state0 = random_state(case)
    o, fs = run_fwd(backend, case, initial_state=state0, output_final_state=True)
    o_u, fs_u = run_fwd_alone(backend, case, initial_state=state0, output_final_state=True)
    if variant in LEADING_BITWISE_VARIANTS:
        assert_bitwise("o vs alone", o, o_u)
        assert_bitwise("final_state vs alone", fs, fs_u)
    else:
        assert_rms_close("o vs alone", o, o_u.float(), INVARIANT_TOL)
        assert_rms_close("final_state vs alone", fs, fs_u.float(), INVARIANT_TOL)


@pytest.mark.L0
@pytest.mark.parametrize("kind", ["D_head", "D_channel", "z", "dt_limits"])
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("variant", ["mamba2"])
def test_over_sm_mamba2_fusions(backend, variant, kind):
    """The Mamba-2 fusions on a batch above the SM count: the D skip per head and per channel, the z gate, and dt limits; outputs
    against the ``batch_invariant`` run."""
    case, b0, h0 = over_sm_case(variant)
    set_seed(SEED + 9)
    kw = {}
    if kind == "D_head":
        kw["D"] = torch.randn(case.HO, device="cuda")
    elif kind == "D_channel":
        kw["D"] = torch.randn(case.HO, case.V, device="cuda")
    elif kind == "z":
        kw["z"] = torch.randn(case.T * case.B, case.HO, case.V, device="cuda", dtype=case.dtype)
    else:
        kw["dt_min"] = 1e-3
        kw["dt_max"] = 0.9
    o, fs = run_fwd(backend, case, output_final_state=True, **kw)
    o_u, fs_u = run_fwd(backend, case, output_final_state=True, batch_invariant=True, **kw)
    assert_matches_whole(case, b0, h0, o, o_u, INVARIANT_TOL, name="o")
    assert_matches_whole(case, b0, h0, fs, fs_u, INVARIANT_TOL, name="final_state")


@pytest.mark.L0
@pytest.mark.parametrize("shape", ["twice_sm", "large_remainder", "short_sequences"])
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("variant", VARIANTS)
def test_over_sm_controls(backend, variant, shape):
    """Three more shapes above the SM count: exactly twice the SM count in tiles, a remainder above half the SM count, and a quarter
    remainder on sequences of 4096 tokens; outputs bitwise the whole-sequence reference for ``LEADING_BITWISE_VARIANTS`` and
    within INVARIANT_TOL otherwise, the remainder tiles of the 4096-token shape within INVARIANT_TOL."""
    heads, T = 16, 16384
    if shape == "twice_sm":
        heads = 8 if (2 * sm_count()) % 8 == 0 else 1
        B = 2 * sm_count() // heads
    elif shape == "large_remainder":
        B = -(-(sm_count() + 2 * sm_count() // 3) // heads)
    else:
        heads, B, b0, h0 = over_sm_shape()
        T = 4096
    case = long_case(variant, [T] * B, H=heads, HK=heads, HV=heads)
    state0 = random_state(case)
    o, fs = run_fwd(backend, case, initial_state=state0, output_final_state=True)
    o_u, fs_u = run_fwd_whole(backend, case, initial_state=state0, output_final_state=True)
    if shape == "short_sequences":
        assert_matches_whole(case, b0, h0, o, o_u, INVARIANT_TOL, name="o")
        assert_matches_whole(case, b0, h0, fs, fs_u, INVARIANT_TOL, name="final_state")
    elif variant in LEADING_BITWISE_VARIANTS:
        assert_bitwise("o", o, o_u)
        assert_bitwise("final_state", fs, fs_u)
    else:
        assert_rms_close("o", o, o_u.float(), INVARIANT_TOL)
        assert_rms_close("final_state", fs, fs_u.float(), INVARIANT_TOL)


def assert_mamba2_summary_over_sm(case, state0):
    """final_state and transition of the summary op: the second call bitwise the first, every sequence within ``INVARIANT_TOL``
    (its transition within 1e-5) of its own ``batch_invariant`` run, an empty sequence's final_state bitwise its initial state
    (zero without one) and its transition 0, final_state within the fp64 reference's tolerance."""
    h, tr = mamba2_summary(case, initial_state=state0)
    h2, tr2 = mamba2_summary(case, initial_state=state0)
    assert_bitwise("second call final_state", h2, h)
    assert_bitwise("second call transition", tr2, tr)
    assert tr.shape == (case.N, case.HO)
    for n in range(case.N):
        if int(case.cu[n + 1]) == int(case.cu[n]):
            assert_bitwise(f"final_state of the empty sequence {n}", h[n], state0[n] if state0 is not None else torch.zeros_like(h[n]))
            assert (tr[n] == 0).all(), f"transition of the empty sequence {n} is not 0"
            continue
        alone = window(case, int(case.cu[n]), int(case.cu[n + 1]))
        h_alone, tr_alone = mamba2_summary(alone, initial_state=state0[n : n + 1].clone() if state0 is not None else None, batch_invariant=True)
        assert_rms_close(f"final_state seq {n} vs its own run", h[n : n + 1], h_alone, INVARIANT_TOL)
        assert rms_ratio(tr[n : n + 1], tr_alone) < 1e-5, f"seq {n} transition rms ratio {rms_ratio(tr[n : n + 1], tr_alone):.3g} vs its own run"
    _, fs_ref = reference(case, initial_state=state0)
    assert_rms_close("final_state vs fp64", h, fs_ref, LONG_FWD_TOL)


@pytest.mark.L0
@pytest.mark.parametrize("with_state", [False, True], ids=["zero_seed", "initial_state"])
@pytest.mark.parametrize("variant", NO_BETA_VARIANTS)
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_over_sm_mamba2_summary_dense(backend, variant, with_state):
    """A dense batch of the SM count plus about a quarter in tiles, 2048 tokens per sequence, the SM-count boundary inside a
    sequence: final_state and transition against every sequence's own ``batch_invariant`` run and, for final_state, the fp64
    reference."""
    heads, B, _, _ = over_sm_shape()
    case = long_case(variant, [2048] * B, H=heads, HK=heads, HV=heads)
    assert_mamba2_summary_over_sm(case, random_state(case, seed=SEED + 5) if with_state else None)


@pytest.mark.L0
@pytest.mark.parametrize("with_state", [False, True], ids=["zero_seed", "initial_state"])
@pytest.mark.parametrize("variant", NO_BETA_VARIANTS)
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_over_sm_mamba2_summary_one_sequence(backend, variant, with_state):
    """One sequence of 2048 tokens at heads a quarter above the SM count (the context-parallel protocol summarizes one sequence):
    final_state and transition against its ``batch_invariant`` run and, for final_state, the fp64 reference."""
    heads = sm_count() + sm_count() // 4
    case = long_case(variant, [2048], H=heads, HK=heads, HV=heads)
    assert_mamba2_summary_over_sm(case, random_state(case, seed=SEED + 5) if with_state else None)


@pytest.mark.L0
@pytest.mark.parametrize("variant", NO_BETA_VARIANTS)
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_over_sm_mamba2_summary_ragged(backend, variant):
    """The dense shape with lengths alternating 2048 and 4096 tokens (the longest twice the shortest): final_state and transition
    against every sequence's own ``batch_invariant`` run and, for final_state, the fp64 reference."""
    heads, B, _, _ = over_sm_shape()
    case = long_case(variant, [4096 if b % 2 else 2048 for b in range(B)], H=heads, HK=heads, HV=heads)
    assert_mamba2_summary_over_sm(case, random_state(case, seed=SEED + 5))


@pytest.mark.L0
@pytest.mark.parametrize("with_state", [False, True], ids=["zero_seed", "initial_state"])
@pytest.mark.parametrize("variant", NO_BETA_VARIANTS)
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_over_sm_mamba2_summary_empty_sequence(backend, variant, with_state):
    """The dense shape with the last sequence empty: that sequence's final_state bitwise its initial state (zero without one) and
    its transition 0, the other sequences against their own ``batch_invariant`` runs and, for final_state, the fp64 reference."""
    heads, B, _, _ = over_sm_shape()
    case = long_case(variant, [2304] * (B - 1) + [0], H=heads, HK=heads, HV=heads)
    assert_mamba2_summary_over_sm(case, random_state(case, seed=SEED + 5) if with_state else None)


def assert_mamba2_summary_bwd_over_sm(case, d_o, d_final):
    """d_initial_state and transition of the backward summary op: the second call bitwise the first, every sequence within
    ``INVARIANT_TOL`` (its transition within 1e-5) of its own ``batch_invariant`` run and within the fp64 gradient's tolerance,
    an empty sequence's d_initial_state bitwise its d_final_state (zero without one) and its transition 0."""
    x, tr = mamba2_summary_bwd(case, d_o, d_final_state=d_final)
    x2, tr2 = mamba2_summary_bwd(case, d_o, d_final_state=d_final)
    assert_bitwise("second call d_initial_state", x2, x)
    assert_bitwise("second call transition", tr2, tr)
    assert tr.shape == (case.N, case.HO)
    for n in range(case.N):
        s, e = int(case.cu[n]), int(case.cu[n + 1])
        if s == e:
            assert_bitwise(f"d_initial_state of the empty sequence {n}", x[n], d_final[n] if d_final is not None else torch.zeros_like(x[n]))
            assert (tr[n] == 0).all(), f"transition of the empty sequence {n} is not 0"
            continue
        alone = window(case, s, e)
        seed = d_final[n : n + 1].clone() if d_final is not None else None
        x_alone, tr_alone = mamba2_summary_bwd(alone, d_o[s:e].contiguous(), d_final_state=seed, batch_invariant=True)
        assert_rms_close(f"d_initial_state seq {n} vs its own run", x[n : n + 1], x_alone, INVARIANT_TOL)
        assert rms_ratio(tr[n : n + 1], tr_alone) < 1e-5, f"seq {n} transition rms ratio {rms_ratio(tr[n : n + 1], tr_alone):.3g} vs its own run"
        zero = torch.zeros_like(x_alone)
        want = long_reference_grads(alone, zero, d_o[s:e], seed if seed is not None else zero)["initial_state"]
        assert_rms_close(f"d_initial_state seq {n} vs fp64", x[n : n + 1], want, LONG_STATE_GRAD_TOL)


@pytest.mark.L0
@pytest.mark.parametrize("with_seed", [False, True], ids=["zero_seed", "d_final_state"])
@pytest.mark.parametrize("variant", NO_BETA_VARIANTS)
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_over_sm_mamba2_summary_bwd_dense(backend, variant, with_seed):
    """A dense batch of the SM count plus about a quarter in tiles, 2048 tokens per sequence, the SM-count boundary inside a
    sequence: d_initial_state and transition against every sequence's own ``batch_invariant`` run and, for d_initial_state,
    the fp64 gradient."""
    heads, B, _, _ = over_sm_shape()
    case = long_case(variant, [2048] * B, H=heads, HK=heads, HV=heads)
    d_o, _, d0 = summary_bwd_inputs(case)
    assert_mamba2_summary_bwd_over_sm(case, d_o, d0 if with_seed else None)


@pytest.mark.L0
@pytest.mark.parametrize("with_seed", [False, True], ids=["zero_seed", "d_final_state"])
@pytest.mark.parametrize("variant", NO_BETA_VARIANTS)
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_over_sm_mamba2_summary_bwd_one_sequence(backend, variant, with_seed):
    """One sequence of 2048 tokens at heads a quarter above the SM count (the context-parallel protocol summarizes one sequence):
    d_initial_state and transition against its ``batch_invariant`` run and, for d_initial_state, the fp64 gradient."""
    heads = sm_count() + sm_count() // 4
    case = long_case(variant, [2048], H=heads, HK=heads, HV=heads)
    d_o, _, d0 = summary_bwd_inputs(case)
    assert_mamba2_summary_bwd_over_sm(case, d_o, d0 if with_seed else None)


@pytest.mark.L0
@pytest.mark.parametrize("variant", NO_BETA_VARIANTS)
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_over_sm_mamba2_summary_bwd_ragged(backend, variant):
    """The dense shape with lengths alternating 2048 and 4096 tokens (the longest twice the shortest): d_initial_state and
    transition against every sequence's own ``batch_invariant`` run and, for d_initial_state, the fp64 gradient."""
    heads, B, _, _ = over_sm_shape()
    case = long_case(variant, [4096 if b % 2 else 2048 for b in range(B)], H=heads, HK=heads, HV=heads)
    d_o, _, d0 = summary_bwd_inputs(case)
    assert_mamba2_summary_bwd_over_sm(case, d_o, d0)


@pytest.mark.L0
@pytest.mark.parametrize("with_seed", [False, True], ids=["zero_seed", "d_final_state"])
@pytest.mark.parametrize("variant", NO_BETA_VARIANTS)
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
def test_over_sm_mamba2_summary_bwd_empty_sequence(backend, variant, with_seed):
    """The dense shape with the last sequence empty: that sequence's d_initial_state bitwise its d_final_state (zero without one)
    and its transition 0, the other sequences against their own ``batch_invariant`` runs and, for d_initial_state, the fp64
    gradient."""
    heads, B, _, _ = over_sm_shape()
    case = long_case(variant, [2304] * (B - 1) + [0], H=heads, HK=heads, HV=heads)
    d_o, _, d0 = summary_bwd_inputs(case)
    assert_mamba2_summary_bwd_over_sm(case, d_o, d0 if with_seed else None)


# ---------------------------------------------------------------------------
# Batches above the SM count whose remainder is between a third and a half of it (dim_v 128 families)
# ---------------------------------------------------------------------------

HALF_SM_REMAINDER_VARIANTS = ("gdn", "gdp", "kda", "gdn2")


def half_sm_remainder_shape(near=False):
    """``(heads, B, b0, h0)`` of a dense batch above the SM count whose remainder tiles ``R = heads * B - S`` satisfy ``S // R == 2``:
    the largest such ``R`` or, with ``near``, the smallest; heads 16, 12, 8, 6, 4, then the SM-count boundary inside a sequence
    (``0 < h0 < heads``) and the larger head count preferred, a sequence boundary accepted."""
    S = sm_count()
    found = []
    for heads in (16, 12, 8, 6, 4):
        for B in range(S // heads + 1, (2 * S) // heads + 1):
            R = heads * B - S
            if R <= 0 or S // R != 2:
                continue
            b0, h0 = divmod(S, heads)
            found.append((R, 0 < h0 < heads, heads, B, b0, h0))
    if not found:
        pytest.skip(f"no {'near-half' if near else 'half'}-SM remainder shape on {S} SMs")
    found.sort(key=lambda f: (f[0] if near else -f[0], not f[1], -f[2]))
    _, _, heads, B, b0, h0 = found[0]
    return heads, B, b0, h0


def half_sm_remainder_case(variant, *, near=False, seq_lens=None):
    """A long dense batch (or a ragged one over the same sequence count) of ``half_sm_remainder_shape`` at 16384 tokens per
    sequence."""
    heads, B, b0, h0 = half_sm_remainder_shape(near)
    if seq_lens is None:
        seq_lens = [16384] * B
    assert len(seq_lens) == B
    case = long_case(variant, seq_lens, H=heads, HK=heads, HV=heads)
    return case, b0, h0


@pytest.mark.L0
@pytest.mark.parametrize("state_dtype", [None, torch.float32], ids=["no_state", "fp32_state"])
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("variant", HALF_SM_REMAINDER_VARIANTS)
def test_half_sm_remainder_fwd_matches_whole(backend, variant, state_dtype):
    """A batch whose remainder is between a third and a half of the SM count: the leading tiles as in the tests above, the remainder
    bitwise the sequences run alone for KDA / GDN-2 and within INVARIANT_TOL for GDN / GDP."""
    case, b0, h0 = half_sm_remainder_case(variant)
    state0 = random_state(case, dtype=state_dtype) if state_dtype is not None else None
    o, fs = run_fwd(backend, case, initial_state=state0, output_final_state=True)
    o_u, fs_u = run_fwd_whole(backend, case, initial_state=state0, output_final_state=True)
    bitwise = variant in LEADING_BITWISE_ALONE
    assert_matches_whole(case, b0, h0, o, o_u, INVARIANT_TOL, name="o", remainder_bitwise=bitwise)
    assert_matches_whole(case, b0, h0, fs, fs_u, INVARIANT_TOL, name="final_state", remainder_bitwise=bitwise)


@pytest.mark.L0
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("variant", HALF_SM_REMAINDER_VARIANTS)
def test_half_sm_remainder_state_indices(backend, variant):
    """``state_indices`` (a padded pool) on a half-SM-remainder batch: every sequence's pool row written in place, spare rows
    untouched, the pool handed back as ``final_state``."""
    case, b0, h0 = half_sm_remainder_case(variant)
    packed = random_state(case)
    o_ref, fs_ref = run_fwd_whole(backend, case, initial_state=packed.clone(), output_final_state=True)
    pool, indices, spare = state_pool(case, packed, padded=True)
    o, fs = run_fwd(backend, case, initial_state=pool, state_indices=indices, output_final_state=True)
    assert fs is pool
    bitwise = variant in LEADING_BITWISE_ALONE
    assert_matches_whole(case, b0, h0, o, o_ref, INVARIANT_TOL, name="o", remainder_bitwise=bitwise)
    assert_matches_whole(case, b0, h0, pool[indices.long()], fs_ref, INVARIANT_TOL, name="pool rows", remainder_bitwise=bitwise)
    assert (pool[spare] == 3.14159).all()


@pytest.mark.L0
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("variant", STEEP_VARIANTS)
def test_half_sm_remainder_steep_overwrite_initial_state(backend, variant):
    """A half-SM-remainder batch whose last sequence has a steep per-channel decay, with the final state written over
    ``initial_state``: o and the state are bitwise the run with a separate ``final_state``."""
    case, _, _ = half_sm_remainder_case(variant)
    g = case.gates["g"].clone()
    g[:, int(case.cu[-2]) :] = steep_gate(sequence_window(case, case.N - 1, case.N), "spike").gates["g"]
    case = case.clone(gates=dict(case.gates, g=g))
    state0 = random_state(case)
    o_ref, fs_ref = run_fwd(backend, case, initial_state=state0.clone(), output_final_state=True)
    state = state0.clone()
    o, _ = run_fwd(backend, case, initial_state=state, output_final_state=True, overwrite_initial_state=True)
    assert torch.isfinite(o).all()
    assert_bitwise("o", o, o_ref)
    assert_bitwise("final_state", state, fs_ref)


@pytest.mark.L0
@pytest.mark.parametrize("checkpoint", [1024, 4096], ids=["1k", "4k"])
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("variant", HALF_SM_REMAINDER_VARIANTS)
def test_half_sm_remainder_checkpoint_series(backend, variant, checkpoint):
    """The checkpoint series of a half-SM-remainder batch keeps the packed layout: every row at its token boundary, row 0 of every
    sequence bitwise its incoming state, the remainder rows bitwise the sequences run alone for KDA / GDN-2."""
    case, b0, h0 = half_sm_remainder_case(variant)
    state0 = random_state(case)
    _, _, series = run_fwd(backend, case, initial_state=state0, output_final_state=True, checkpoint_every_n_tokens=checkpoint)
    _, _, series_u = run_fwd_whole(backend, case, initial_state=state0, output_final_state=True, checkpoint_every_n_tokens=checkpoint)
    used = sum((length * case.n - 1) // checkpoint + 1 for length in case.cu.diff().tolist() if length > 0)
    assert series.shape[1:] == series_u.shape[1:] and series.shape[0] >= series_u.shape[0] >= used
    bitwise = variant in LEADING_BITWISE_ALONE
    row = 0
    for n, length in enumerate(case.cu.diff().tolist()):
        rows = (length * case.n - 1) // checkpoint + 1 if length > 0 else 0
        if rows:
            assert_bitwise(f"seq {n} row 0", series[row], state0[n].to(series.dtype))
        for r in range(rows):
            got, want = series[row + r], series_u[row + r]
            if n < b0:
                if case.variant in LEADING_BITWISE_VARIANTS:
                    assert_bitwise(f"seq {n} row {r} (leading)", got, want)
                else:
                    assert_rms_close(f"seq {n} row {r} (leading)", got, want.float(), INVARIANT_TOL)
            else:
                lo = h0 if n == b0 else 0
                if lo and case.variant in LEADING_BITWISE_VARIANTS:
                    assert_bitwise(f"seq {n} row {r} heads < {lo} (leading)", got[:lo], want[:lo])
                elif lo:
                    assert_rms_close(f"seq {n} row {r} heads < {lo} (leading)", got[:lo], want[:lo].float(), INVARIANT_TOL)
                if bitwise:
                    assert_bitwise(f"seq {n} row {r} heads >= {lo} (remainder)", got[lo:], want[lo:])
                else:
                    assert_rms_close(f"seq {n} row {r} heads >= {lo} (remainder)", got[lo:], want[lo:].float(), INVARIANT_TOL)
        row += rows
    assert row <= series.shape[0]


@pytest.mark.L0
@pytest.mark.parametrize("shape", ["quarter_remainder", "half_sm_remainder"])
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("variant", VARIANTS)
def test_over_sm_checkpoints_after_block(backend, variant, shape):
    """The after-block series of a batch above the SM count, with a remainder of about a quarter of the SM count and of between a
    third and a half of it: o and final_state within INVARIANT_TOL of the ``batch_invariant`` run's, the row count of that run,
    every row within LONG_FWD_TOL of its row and the aligned end of every sequence bitwise its final state."""
    checkpoint = 1024
    case, _, _ = over_sm_case(variant) if shape == "quarter_remainder" else half_sm_remainder_case(variant)
    state0 = random_state(case)
    kw = dict(initial_state=state0, output_final_state=True, checkpoint_every_n_tokens=checkpoint, checkpoint_after_block=True)
    o, fs, series = run_fwd(backend, case, **kw)
    o_u, fs_u, series_u = run_fwd(backend, case, batch_invariant=True, **kw)
    assert_rms_close("o default-vs-invariant", o, o_u.float(), INVARIANT_TOL)
    assert_rms_close("final_state default-vs-invariant", fs, fs_u.float(), INVARIANT_TOL)
    assert series.shape == series_u.shape
    row = 0
    for n, length in enumerate(case.cu.diff().tolist()):
        rows = length * case.n // checkpoint
        for r in range(rows):
            assert_rms_close(f"seq {n} row {r}", series[row + r], series_u[row + r].float(), LONG_FWD_TOL)
        assert_bitwise(f"seq {n} aligned end", series[row + rows - 1], fs[n].to(series.dtype))
        row += rows
    assert row <= series.shape[0]


@pytest.mark.L0
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("variant", HALF_SM_REMAINDER_VARIANTS)
def test_half_sm_remainder_ragged_and_empty(backend, variant):
    """Several lengths beyond the SM-count boundary of a half-SM-remainder batch: the first at the full length, then a short one, an
    empty one and a long one; outputs against the whole-sequence run, the empty sequence's state passed through."""
    _, B, b0, h0 = half_sm_remainder_shape()
    if B - b0 < 3:
        pytest.skip("three sequences must lie beyond the SM-count boundary at this SM count")
    seq_lens = [16384] * b0 + ([16384, 300, 0, 8192] + [16384] * (B - b0))[: B - b0]
    case, b0, h0 = half_sm_remainder_case(variant, seq_lens=seq_lens)
    state0 = random_state(case)
    o, fs = run_fwd(backend, case, initial_state=state0, output_final_state=True)
    o_u, fs_u = run_fwd_whole(backend, case, initial_state=state0, output_final_state=True)
    bitwise = variant in LEADING_BITWISE_ALONE
    assert_matches_whole(case, b0, h0, o, o_u, INVARIANT_TOL, name="o", remainder_bitwise=bitwise)
    assert_matches_whole(case, b0, h0, fs, fs_u, INVARIANT_TOL, name="final_state", remainder_bitwise=bitwise)
    empty = seq_lens.index(0)
    assert_bitwise("empty sequence final_state passthrough", fs[empty], state0[empty])


@pytest.mark.L0
@pytest.mark.parametrize("checkpoint", [False, True], ids=["no_checkpoints", "checkpoints"])
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("variant", NEAR_HALF_SM_VARIANTS)
def test_near_half_sm_remainder(backend, variant, checkpoint):
    """A remainder just above a third of the SM count: the leading tiles bitwise the sequences run alone, the remainder within
    INVARIANT_TOL, the checkpoint rows of the remainder at their token boundaries."""
    case, b0, h0 = half_sm_remainder_case(variant, near=True)
    state0 = random_state(case)
    kw = dict(checkpoint_every_n_tokens=2048) if checkpoint else {}
    out = run_fwd(backend, case, initial_state=state0, output_final_state=True, **kw)
    out_u = run_fwd_whole(backend, case, initial_state=state0, output_final_state=True, **kw)
    assert_matches_whole(case, b0, h0, out[0], out_u[0], INVARIANT_TOL, name="o")
    assert_matches_whole(case, b0, h0, out[1], out_u[1], INVARIANT_TOL, name="final_state")
    if checkpoint:
        series, series_u = out[2], out_u[2]
        used = sum((length * case.n - 1) // 2048 + 1 for length in case.cu.diff().tolist() if length > 0)
        assert series.shape[0] >= used and series_u.shape[0] >= used
        assert_rms_close("checkpoint rows", series[:used], series_u[:used].float(), INVARIANT_TOL)


@pytest.mark.L0
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("variant", ["mamba2"])
def test_half_sm_remainder_mamba2(backend, variant):
    """Mamba-2 (d_v 64) on a half-SM remainder: outputs bitwise the whole run."""
    S = sm_count()
    heads = 16
    B = next((B for B in range(S // heads + 1, (2 * S) // heads + 1) if heads * B - S > 0 and S // (heads * B - S) == 2), None)
    if B is None:
        pytest.skip(f"no half-SM remainder shape at {heads} heads on {S} SMs")
    case = long_case(variant, [16384] * B, H=heads, HK=heads, HV=heads)
    state0 = random_state(case)
    o, fs = run_fwd(backend, case, initial_state=state0, output_final_state=True)
    o_u, fs_u = run_fwd_whole(backend, case, initial_state=state0, output_final_state=True)
    assert_bitwise("o", o, o_u)
    assert_bitwise("final_state", fs, fs_u)


# ---------------------------------------------------------------------------
# Backward above the SM count, KDA and GDN-2: the leading tiles bitwise the sequences run alone, the remainder within tolerance
# ---------------------------------------------------------------------------

BWD_SERIES = {"no_series": (0, None), "dense_series": (1, None), "fp32_dense_series": (1, torch.float32), "coarse_series": (3, None)}


def grads_alone(backend, case, *, initial_state, d_final_state, dO, **kw):
    """The whole batch's gradients from its sequences run alone: ``sm_groups`` as separate calls, concatenated in sequence order
    (token gradients along the tokens, ``d_initial_state`` along the sequences)."""
    bounds = case.cu.tolist()
    parts = []
    for s0, s1 in sm_groups(case.N, case.HO):
        alone = sequence_window(case, s0, s1)
        tokens = slice(bounds[s0], bounds[s1])
        parts.append(long_grads(backend, alone, initial_state=initial_state[s0:s1], d_final_state=d_final_state[s0:s1], dO=dO[tokens], **kw)[2])
    return {name: torch.cat([part[name] for part in parts]) for name in parts[0]}


def bwd_inputs(case):
    """``(initial_state, d_final_state, dO)`` of a backward case above the SM count."""
    state0, d_final = random_state(case), random_state(case, scale=0.1, seed=SEED + 3)
    set_seed(SEED + 7)
    dO = torch.randn(case.cu[-1].item(), case.HO, case.V, device="cuda", dtype=case.dtype)
    return state0, d_final, dO


def assert_grads_match_alone(case, b0, h0, got, want, *, leading_bitwise=True):
    """Leading tiles bitwise the sequences run alone and remainder tiles within the long tolerances; with ``leading_bitwise`` off
    (fp32 rows or a coarse series) every tile is compared within them."""
    if not leading_bitwise:
        assert_long_grads_close(got, want, "vs alone")
        return
    for name, g in got.items():
        tol = LONG_GATE_GRAD_TOL if name in ("g", "beta", "w") else INVARIANT_TOL
        assert_matches_whole(case, b0, h0, g, want[name], tol, name=f"d{name}")


@pytest.mark.L0
@pytest.mark.parametrize("series", list(BWD_SERIES))
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("variant", CHANNEL_VARIANTS)
def test_over_sm_bwd_matches_alone(backend, variant, series):
    """A batch of the SM count plus a quarter in tiles, backward with an initial state and a final-state gradient: without a forward
    series, with the dense io series, with fp32 rows and with a coarse io series.  Leading tiles bitwise the sequences run alone
    and remainder tiles within the long tolerances; with fp32 rows or a coarse series every tile is within them."""
    cadence, dtype = BWD_SERIES[series]
    case, b0, h0 = over_sm_case(variant)
    state0, d_final, dO = bwd_inputs(case)
    kw = dict(initial_state=state0, d_final_state=d_final, dO=dO, checkpoint=cadence * CHUNK[variant], checkpoint_dtype=dtype)
    got = long_grads(backend, case, **kw)[2]
    want = grads_alone(backend, case, **kw)
    assert_grads_match_alone(case, b0, h0, got, want, leading_bitwise=cadence <= 1 and dtype is None)


@pytest.mark.L0
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("variant", CHANNEL_VARIANTS)
def test_over_sm_bwd_ragged_and_empty_alone(backend, variant):
    """Several lengths beyond the SM-count boundary in the backward: the sequence it falls in at the full length, a short one and
    an empty one (and a 6144-token one where a fourth lies beyond it); the empty sequence passes its final-state gradient through
    to ``d_initial_state``."""
    heads, B, b0, h0 = over_sm_shape()
    if B - b0 < 3:
        pytest.skip("three sequences must lie beyond the SM-count boundary at this SM count")
    seq_lens = [16384] * b0 + [16384, 300, 0, 6144][: B - b0]
    case = long_case(variant, seq_lens, H=heads, HK=heads, HV=heads)
    state0, d_final, dO = bwd_inputs(case)
    kw = dict(initial_state=state0, d_final_state=d_final, dO=dO)
    got = long_grads(backend, case, **kw)[2]
    want = grads_alone(backend, case, **kw)
    assert_grads_match_alone(case, b0, h0, got, want)
    empty = seq_lens.index(0)
    assert_bitwise("empty sequence d_initial_state passthrough", got["initial_state"][empty], d_final[empty])


@pytest.mark.L0
@pytest.mark.parametrize("shape", ["twice_sm", "large_remainder"])
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("variant", CHANNEL_VARIANTS)
def test_over_sm_bwd_controls_alone(backend, variant, shape):
    """Two more shapes above the SM count in the backward: exactly twice the SM count in tiles and a remainder above half the SM
    count; every gradient bitwise the sequences run alone."""
    heads = 16
    if shape == "twice_sm":
        heads = 8 if (2 * sm_count()) % 8 == 0 else 1
        B = 2 * sm_count() // heads
    else:
        B = -(-(sm_count() + 2 * sm_count() // 3) // heads)
    case = long_case(variant, [16384] * B, H=heads, HK=heads, HV=heads)
    state0, d_final, dO = bwd_inputs(case)
    kw = dict(initial_state=state0, d_final_state=d_final, dO=dO)
    got = long_grads(backend, case, **kw)[2]
    want = grads_alone(backend, case, **kw)
    for name, g in got.items():
        assert_bitwise(f"d{name}", g, want[name])


@pytest.mark.L0
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("variant", CHANNEL_VARIANTS)
def test_half_sm_remainder_bwd_matches_alone(backend, variant):
    """A batch whose remainder is between a third and a half of the SM count, backward with an initial state and a final-state
    gradient: leading tiles bitwise the sequences run alone and remainder tiles within the long tolerances."""
    case, b0, h0 = half_sm_remainder_case(variant)
    state0, d_final, dO = bwd_inputs(case)
    kw = dict(initial_state=state0, d_final_state=d_final, dO=dO)
    got = long_grads(backend, case, **kw)[2]
    want = grads_alone(backend, case, **kw)
    assert_grads_match_alone(case, b0, h0, got, want)


# ---------------------------------------------------------------------------
# Backward above the SM count, Mamba-2, GDN and GDP: every gradient against the batch_invariant backward
# ---------------------------------------------------------------------------


@pytest.mark.L0
@pytest.mark.parametrize("cadence", [0, 1, 3], ids=["no_series", "dense_series", "coarse_series"])
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("variant", SCALAR_GATE_VARIANTS)
def test_over_sm_bwd_matches_invariant(backend, variant, cadence):
    """The backward of a batch of the SM count plus a quarter in tiles with a nonzero initial_state and d_final_state, in the three
    checkpoint cases (no series, the dense series, a coarse series): every gradient within the long backward tolerance of the
    ``batch_invariant`` backward."""
    case, _, _ = over_sm_case(variant)
    checkpoint = cadence * CHUNK[variant]
    state0, d_final = random_state(case), random_state(case, scale=0.1, seed=SEED + 3)
    _, _, grads, dO, _ = long_grads(backend, case, checkpoint=checkpoint, initial_state=state0, d_final_state=d_final)
    _, _, grads_inv, _, _ = long_grads(backend, case, batch_invariant=True, checkpoint=checkpoint, initial_state=state0, d_final_state=d_final, dO=dO)
    assert_long_grads_close(grads, grads_inv)


@pytest.mark.L0
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("variant", SCALAR_GATE_VARIANTS)
def test_over_sm_bwd_without_states(backend, variant):
    """The plain training step on a batch above the SM count: no initial_state, no d_final_state, no series."""
    case, _, _ = over_sm_case(variant)
    _, _, grads, dO, _ = long_grads(backend, case)
    _, _, grads_inv, _, _ = long_grads(backend, case, batch_invariant=True, dO=dO)
    assert_long_grads_close(grads, grads_inv)


@pytest.mark.L0
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("variant", SCALAR_GATE_VARIANTS)
def test_over_sm_bwd_ragged_and_empty_invariant(backend, variant):
    """Several lengths beyond the SM-count boundary in the backward: the sequence it falls in at the full length, a short one and
    an empty one (and a 6144-token one where a fourth lies beyond it); every gradient against the ``batch_invariant`` backward,
    the empty sequence's d_initial_state bitwise its d_final_state (the pass-through)."""
    heads, B, b0, h0 = over_sm_shape()
    if B - b0 < 3:
        pytest.skip("three sequences must lie beyond the SM-count boundary at this SM count")
    seq_lens = [16384] * b0 + [16384, 300, 0, 6144][: B - b0]
    case = long_case(variant, seq_lens, H=heads, HK=heads, HV=heads)
    state0, d_final = random_state(case), random_state(case, scale=0.1, seed=SEED + 3)
    _, _, grads, dO, _ = long_grads(backend, case, initial_state=state0, d_final_state=d_final)
    _, _, grads_inv, _, _ = long_grads(backend, case, batch_invariant=True, initial_state=state0, d_final_state=d_final, dO=dO)
    assert_long_grads_close(grads, grads_inv)
    empty = seq_lens.index(0)
    assert_bitwise("empty sequence d_initial_state passthrough", grads["initial_state"][empty], d_final[empty])


@pytest.mark.L0
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("variant", SCALAR_GATE_VARIANTS)
def test_over_sm_bwd_close_lengths_and_empty_invariant(backend, variant):
    """Close lengths beyond the SM-count boundary in the backward: the sequence it falls in at the full length, one a fifth
    shorter and an empty one; every gradient against the ``batch_invariant`` backward, the empty sequence's d_initial_state
    bitwise its d_final_state (the pass-through)."""
    heads, B, b0, h0 = over_sm_shape()
    if B - b0 < 3:
        pytest.skip("three sequences must lie beyond the SM-count boundary at this SM count")
    seq_lens = [16384] * b0 + [16384, 13312, 0, 16384][: B - b0]
    case = long_case(variant, seq_lens, H=heads, HK=heads, HV=heads)
    state0, d_final = random_state(case), random_state(case, scale=0.1, seed=SEED + 3)
    _, _, grads, dO, _ = long_grads(backend, case, initial_state=state0, d_final_state=d_final)
    _, _, grads_inv, _, _ = long_grads(backend, case, batch_invariant=True, initial_state=state0, d_final_state=d_final, dO=dO)
    assert_long_grads_close(grads, grads_inv)
    empty = seq_lens.index(0)
    assert_bitwise("empty sequence d_initial_state passthrough", grads["initial_state"][empty], d_final[empty])


@pytest.mark.L0
@pytest.mark.parametrize("shape", ["twice_sm", "large_remainder", "half_sm_remainder", "short_sequences"])
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("variant", SCALAR_GATE_VARIANTS)
def test_over_sm_bwd_controls_invariant(backend, variant, shape):
    """Four more shapes above the SM count in the backward: exactly twice the SM count in tiles, a remainder above half the SM
    count, a remainder between a third and a half of it, and a quarter remainder on sequences of 4096 tokens; every gradient
    against the ``batch_invariant`` backward."""
    heads, T = 16, 16384
    if shape == "twice_sm":
        heads = 8 if (2 * sm_count()) % 8 == 0 else 1
        B = 2 * sm_count() // heads
    elif shape == "large_remainder":
        B = -(-(sm_count() + 2 * sm_count() // 3) // heads)
    elif shape == "half_sm_remainder":
        B = -(-(sm_count() + 2 * sm_count() // 5) // heads)
        if sm_count() // (B * heads - sm_count()) != 2:
            pytest.skip(f"the remainder of {B} x {heads} tiles does not lie between a third and a half of {sm_count()} SMs")
    else:
        heads, B, _, _ = over_sm_shape()
        T = 4096
    case = long_case(variant, [T] * B, H=heads, HK=heads, HV=heads)
    state0, d_final = random_state(case), random_state(case, scale=0.1, seed=SEED + 3)
    _, _, grads, dO, _ = long_grads(backend, case, initial_state=state0, d_final_state=d_final)
    _, _, grads_inv, _, _ = long_grads(backend, case, batch_invariant=True, initial_state=state0, d_final_state=d_final, dO=dO)
    assert_long_grads_close(grads, grads_inv)


@pytest.mark.L0
@pytest.mark.parametrize("shape", ["remainder", "twice_sm"])
@pytest.mark.parametrize("cadence", [0, 1, 3], ids=["no_series", "dense_series", "coarse_series"])
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("variant", ["mamba2"])
def test_over_sm_bwd_mamba2_leading_bitwise_alone(backend, variant, cadence, shape):
    """Mamba-2 with dt limits (under which the backward is batch-independent) above the SM count: every gradient of the leading
    tiles bitwise the sequences run alone in groups that fit the SM count, the remainder tiles within tolerance; at exactly twice
    the SM count every tile is bitwise.  With a coarse series every tile is compared within tolerance."""
    if shape == "remainder":
        case, b0, h0 = over_sm_case(variant)
    else:
        heads = 8 if (2 * sm_count()) % 8 == 0 else 1
        B = 2 * sm_count() // heads
        case = long_case(variant, [16384] * B, H=heads, HK=heads, HV=heads)
        b0, h0 = case.N, 0
    state0, d_final, dO = bwd_inputs(case)
    kw = dict(initial_state=state0, d_final_state=d_final, dO=dO, checkpoint=cadence * CHUNK[variant], dt_min=1e-3, dt_max=0.9)
    got = long_grads(backend, case, **kw)[2]
    want = grads_alone(backend, case, **kw)
    assert_grads_match_alone(case, b0, h0, got, want, leading_bitwise=cadence <= 1)


# ---------------------------------------------------------------------------
# Length-rule slot capacity and packed ragged batches
# ---------------------------------------------------------------------------

CAPACITY_LENGTHS = [0, 1, 15, 16, 17, 8191, 8192, 8193, 17001] + [33] * 9


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("variant", VARIANTS)
def test_batch_invariance_long_ragged_fwd(backend, variant):
    """Under batch_invariant=True a packed batch of empty, short and long sequences matches each solo B = 1 run bitwise."""
    case = long_case(variant, CAPACITY_LENGTHS)
    o, fs = run_fwd(backend, case, output_final_state=True, batch_invariant=True)
    bounds = case.cu.tolist()
    for n in range(case.N):
        s, e = bounds[n], bounds[n + 1]
        if s == e:
            continue
        with waive_unsupported(backend, variant):
            o_solo, fs_solo = pinned_op(backend, variant)(*op_args(case, window=(s, e)), output_final_state=True, batch_invariant=True)
        assert torch.equal(bits(o[s:e]), bits(o_solo)), f"seq {n}: packed o differs from solo"
        assert torch.equal(bits(fs[n]), bits(fs_solo[0])), f"seq {n}: packed final state differs from solo"


@pytest.mark.parametrize("checkpoints", [False, True], ids=["no_checkpoints", "checkpoints"])
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("variant", VARIANTS)
def test_batch_invariance_long_ragged_bwd(backend, variant, checkpoints):
    """Under batch_invariant=True the grads of the long sequences of such a batch match their solo B = 1 runs bitwise, with
    and without the checkpoint series."""
    case = long_case(variant, CAPACITY_LENGTHS)
    kw = dict(batch_invariant=True, checkpoint_every_n_tokens=CHUNK[variant] if checkpoints else 0)
    args = thd_tensors(case)
    leaves = [args[0].requires_grad_(True), args[1].requires_grad_(True)]
    bounds = case.cu.tolist()
    with waive_unsupported(backend, variant):
        o = pinned_op(backend, variant)(*args, *op_tail(case), **kw)[0]
        dO = torch.randn_like(o)
        grads_packed = torch.autograd.grad([o], leaves, [dO])
        for n in (CAPACITY_LENGTHS.index(8193), CAPACITY_LENGTHS.index(17001)):
            s, e = bounds[n], bounds[n + 1]
            solo_args = op_args(case, window=(s, e))
            solo_leaves = [solo_args[0].requires_grad_(True), solo_args[1].requires_grad_(True)]
            o_solo = pinned_op(backend, variant)(*solo_args, **kw)[0]
            grads_solo = torch.autograd.grad([o_solo], solo_leaves, [dO[s:e].clone()])
            for name, gp, gs in zip(("q", "k"), grads_packed, grads_solo):
                scale = case.n if name in EXPANDED_LEAVES else 1
                assert torch.equal(bits(gp[s * scale : e * scale]), bits(gs)), f"seq {n}: packed d{name} slice differs from solo"


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("variant", VARIANTS)
def test_over_sm_one_long_many_short_matches_invariant(backend, variant):
    """One long sequence packed with short and empty ones beyond the SM count: o, final_state and every gradient against the
    ``batch_invariant`` run."""
    heads, B, _, _ = over_sm_shape()
    case = long_case(variant, [32768] + ([64, 0] * B)[: B - 1], H=heads, HK=heads, HV=heads)
    state0, d_final = random_state(case), random_state(case, scale=0.1, seed=SEED + 3)
    o, fs, grads, dO, _ = long_grads(backend, case, initial_state=state0, d_final_state=d_final)
    o_inv, fs_inv, grads_inv, _, _ = long_grads(backend, case, batch_invariant=True, initial_state=state0, d_final_state=d_final, dO=dO)
    assert_rms_close("o default-vs-invariant", o, o_inv.float(), INVARIANT_TOL)
    assert_rms_close("final_state default-vs-invariant", fs, fs_inv.float(), INVARIANT_TOL)
    assert_long_grads_close(grads, grads_inv)


@pytest.mark.parametrize("checkpoints", [False, True], ids=["no_series", "dense_series"])
@pytest.mark.parametrize("shape", ["leftover_wave", "twice_sm", "below_sm"])
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("variant", VARIANTS)
def test_one_long_cut_on_device(backend, variant, shape, checkpoints):
    """One long sequence among short ones where the plan does not chain by slots: above the SM count with a leftover wave,
    at twice the SM count in tiles, and at three quarters of it: the device takes the length-rule chain, so o, final_state and
    every gradient are bitwise the ``batch_invariant`` run."""
    heads, B, _, _ = over_sm_shape()
    if shape == "twice_sm":
        heads = 8 if (2 * sm_count()) % 8 == 0 else 1
        B = 2 * sm_count() // heads
    elif shape == "below_sm":
        B = (3 * sm_count() // 4) // heads
    case = long_case(variant, [32768] + [64] * (B - 1), H=heads, HK=heads, HV=heads)
    state0, d_final, dO = bwd_inputs(case)
    kw = dict(checkpoint=CHUNK[variant] if checkpoints else 0, initial_state=state0, d_final_state=d_final, dO=dO)
    o, fs, grads, _, _ = long_grads(backend, case, **kw)
    o_inv, fs_inv, grads_inv, _, _ = long_grads(backend, case, batch_invariant=True, **kw)
    assert_bitwise("o", o, o_inv)
    assert_bitwise("final_state", fs, fs_inv)
    for name, g in grads.items():
        assert_bitwise(f"d{name}", g, grads_inv[name])


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("variant", VARIANTS)
def test_one_long_piece_counts_one_after_the_other(backend, variant):
    """Two batches above the SM count, one long sequence among short ones, whose device chains differ in piece count, run one
    after the other: o, final_state and every gradient of each are bitwise its ``batch_invariant`` run."""
    heads, B, _, _ = over_sm_shape()
    for long in (32768, 65536):
        case = long_case(variant, [long] + [64] * (B - 1), H=heads, HK=heads, HV=heads)
        state0, d_final, dO = bwd_inputs(case)
        kw = dict(initial_state=state0, d_final_state=d_final, dO=dO)
        o, fs, grads, _, _ = long_grads(backend, case, **kw)
        o_inv, fs_inv, grads_inv, _, _ = long_grads(backend, case, batch_invariant=True, **kw)
        assert_bitwise("o", o, o_inv)
        assert_bitwise("final_state", fs, fs_inv)
        for name, g in grads.items():
            assert_bitwise(f"d{name}", g, grads_inv[name])


# ---------------------------------------------------------------------------
# Host-side piece rules (no kernel is launched)
# ---------------------------------------------------------------------------


@pytest.mark.L0
def test_ragged_pieces_cap():
    """The slot cap of the device-chosen chain group: one sequence's heads in one wave, 3 to 16 slots, none when the batch's tokens
    or one wave hold fewer than 3 slots of a sequence."""
    from cudnn.linear_attention.frost.common.piece_chain import ragged_pieces

    assert ragged_pieces(heads_out=16, num_sm=152, total_tokens=1 << 20) == 9
    assert ragged_pieces(heads_out=8, num_sm=152, total_tokens=1 << 20) == 16
    assert ragged_pieces(heads_out=32, num_sm=152, total_tokens=1 << 20) == 4
    assert ragged_pieces(heads_out=50, num_sm=152, total_tokens=1 << 20) == 3
    assert ragged_pieces(heads_out=64, num_sm=152, total_tokens=1 << 20) == 0
    assert ragged_pieces(heads_out=16, num_sm=152, total_tokens=3 * 8192) == 9
    assert ragged_pieces(heads_out=16, num_sm=152, total_tokens=2 * 8192) == 0


@pytest.mark.L0
def test_piece_capacity_bounds_empty_and_threshold_lengths():
    """Include empty identity slots and both sides of the 8192-token rule."""
    from cudnn.linear_attention.frost.common.piece_chain import piece_capacity

    lengths = (0, 1, 15, 16, 17, 8191, 8192, 8193, 131072, 131073)
    for batch in itertools.product(lengths, repeat=3):
        total = sum(batch)
        pieces = min(max(1, math.ceil(total / 8192)), 16)
        bound = piece_capacity(num_seqs=len(batch), pieces=pieces, total_tokens=total, batch_invariant=True)
        needed = sum(max(1, min(pieces, math.ceil(length / 8192))) for length in batch)
        assert needed <= bound <= len(batch) * pieces
        assert piece_capacity(num_seqs=len(batch), pieces=pieces, total_tokens=total, batch_invariant=False) == len(batch) * pieces
    assert piece_capacity(num_seqs=432, pieces=16, total_tokens=131072, batch_invariant=True) == 448


@pytest.mark.L0
@pytest.mark.parametrize("states", [False, True], ids=["checkpoint_waves", "state_waves"])
@pytest.mark.parametrize("waves", [2, 4])
@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("variant", CHANNEL_VARIANTS)
def test_head_waves_match_one_wave(monkeypatch, backend, variant, waves, states):
    """A batch-invariant ragged batch in ``waves`` head waves (the forward's state waves; the backward's checkpoint waves alone
    or with its state waves), each plan built and then replayed: o, final_state and every gradient are bitwise the one-wave run."""
    from cudnn.linear_attention.frost import kda_engine

    case = long_case(variant, [0, 17, 8193, 513], H=4, HK=4, HV=4)
    state0, d_final, dO = bwd_inputs(case)
    monkeypatch.setattr(kda_engine, "_KDA_STATE_WAVE_BYTES", 0 if states else 1 << 62)
    results, asked = [], []
    for divisor in (1, waves):
        monkeypatch.setattr(kda_engine, "_forward_head_divisor", lambda *args, d=divisor: asked.append(("fwd", d)) or d)
        monkeypatch.setattr(kda_engine, "_checkpoint_head_divisor", lambda *args, d=divisor: asked.append(("bwd", d)) or d)
        clear_caches()
        for _ in range(2):
            results.append(long_grads(backend, case, batch_invariant=True, initial_state=state0, d_final_state=d_final, dO=dO))
    assert {("fwd", waves), ("bwd", waves)} <= set(asked)
    o, fs, grads, _, _ = results[0]
    for o_run, fs_run, grads_run, _, _ in results[1:]:
        assert_bitwise("o", o_run, o)
        assert_bitwise("final_state", fs_run, fs)
        for name, g in grads.items():
            assert_bitwise(f"d{name}", grads_run[name], g)
