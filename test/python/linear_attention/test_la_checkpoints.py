# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Linear-attention ops: state checkpoints."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from .la_common import (  # noqa: E402
    CHUNK,
    DEFAULT_V,
    DTYPE_IDS,
    FP8_MAX,
    FP8_STATE_DTYPES,
    LONG_FWD_TOL,
    LONG_RAGGED,
    SEED,
    STATE_TOL,
    VARIANTS,
    assert_bitwise,
    assert_rms_close,
    bits,
    half_sm_case,
    long_case,
    make_case,
    near_half_sm_case,
    op_args,
    op_tail,
    pinned_op,
    random_state,
    reference,
    run_fwd,
    set_seed,
    thd_tensors,
    waive_unsupported,
    window,
)

pytestmark = [
    pytest.mark.L0,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA"),
]


# ---------------------------------------------------------------------------
# Checkpoints (per-chunk state series)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("variant", VARIANTS)
def test_checkpoints_match_prefix_final_states(backend, variant):
    """state_checkpoints[j] is the state AT token boundary j*ckpt, so row 0 is the
    state entering the sequence and the end is excluded; rows are a shape-derived
    capacity bound, valid entries pack first."""
    ckpt = CHUNK[variant]
    T = 5 * ckpt
    case = make_case(variant, torch.bfloat16, T=T)
    _, _, state_checkpoints = run_fwd(backend, case, output_final_state=True, checkpoint_every_n_tokens=ckpt * case.n)
    valid = (T - 1) // ckpt + 1
    assert state_checkpoints.shape == (T // ckpt + 1, case.HO, case.V, case.K)
    assert state_checkpoints.dtype == case.dtype
    # row 0 is the incoming state, zero here since no initial_state was passed
    assert not state_checkpoints[0].any(), "row 0 must be the (zero) incoming state"
    for j in sorted({1, valid - 1}):
        n = j * ckpt
        with waive_unsupported(backend, variant):
            _, fs_p = pinned_op(backend, variant)(*op_args(case, window=(0, n)), output_final_state=True)
        assert_rms_close(f"state_checkpoints[{j}]", state_checkpoints[j], fs_p[0], STATE_TOL[case.dtype])


@pytest.mark.parametrize("variant", VARIANTS)
def test_checkpoints_varlen(backend, variant):
    """Entries pack per sequence in order (one per ckpt tokens from the sequence
    start, end excluded); each entry matches its sequence's truncated prefix."""
    ckpt = CHUNK[variant]
    seq_lens = [3 * ckpt + 5, ckpt - 1, 0, 2 * ckpt]
    case = make_case(variant, torch.bfloat16, seq_lens=seq_lens)
    _, _, state_checkpoints = run_fwd(backend, case, output_final_state=True, checkpoint_every_n_tokens=ckpt * case.n)
    counts = [(sl - 1) // ckpt + 1 if sl > 0 else 0 for sl in seq_lens]
    # shape[0] is a capacity bound; sum(counts) valid rows pack first, the tail is uninitialized
    assert state_checkpoints.shape[0] == max(sum(seq_lens) // ckpt + len(seq_lens), 1)
    bounds = case.cu.tolist()
    base = 0
    for n, cnt in enumerate(counts):
        for j in sorted({0, cnt - 1} if cnt else set()):
            if j == 0:
                assert not state_checkpoints[base].any(), f"seq {n} row 0 must be the (zero) incoming state"
                continue
            n0 = bounds[n]
            ntok = j * ckpt
            with waive_unsupported(backend, variant):
                _, fs_p = pinned_op(backend, variant)(*op_args(case, window=(n0, n0 + ntok)), output_final_state=True)
            assert_rms_close(f"state_checkpoints[seq {n}][{j}]", state_checkpoints[base + j], fs_p[0], STATE_TOL[case.dtype])
        base += cnt


TIGHT_VARLEN_RECIPES = {
    "pair+quarter": lambda c: [c + c // 4] * 2,
    "triple+1": lambda c: [c + 1] * 3,
    "single-2c+1": lambda c: [2 * c + 1],
}


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("recipe", sorted(TIGHT_VARLEN_RECIPES))
@pytest.mark.parametrize("variant", VARIANTS)
def test_checkpoints_varlen_tight_capacity(backend, variant, recipe):
    """Varlen lengths whose packed entries fill the capacity bound exactly; every
    entry matches the fp64 recurrence and its sequence's solo prefix run, and
    the chunk-cadence backward reuse matches the no-checkpoint backward bitwise."""
    ckpt = CHUNK[variant]
    seq_lens = TIGHT_VARLEN_RECIPES[recipe](ckpt)
    counts = [(sl - 1) // ckpt + 1 if sl > 0 else 0 for sl in seq_lens]
    assert sum(counts) == max(sum(seq_lens) // ckpt + len(seq_lens), 1), "recipe must fill the capacity bound exactly"
    case = make_case(variant, torch.bfloat16, seq_lens=seq_lens)
    o, fs, state_checkpoints = run_fwd(backend, case, output_final_state=True, checkpoint_every_n_tokens=ckpt * case.n)
    assert state_checkpoints.shape[0] == sum(counts)
    bounds = case.cu.tolist()
    base = 0
    for n, cnt in enumerate(counts):
        for j in range(cnt):
            if j == 0:
                assert not state_checkpoints[base].any(), f"seq {n} row 0 must be the (zero) incoming state"
                continue
            n0 = bounds[n]
            ntok = j * ckpt
            prefix = window(case, n0, n0 + ntok)
            _, fs_ref = reference(prefix)
            assert_rms_close(f"state_checkpoints[seq {n}][{j}] vs fp64 reference", state_checkpoints[base + j], fs_ref[0], STATE_TOL[case.dtype])
            _, fs_p = run_fwd(backend, prefix, output_final_state=True)
            assert_rms_close(f"state_checkpoints[seq {n}][{j}] vs solo prefix", state_checkpoints[base + j], fs_p[0], STATE_TOL[case.dtype])
        base += cnt
    grads_by_mode = []
    for mode_ckpt in (0, ckpt):
        args = thd_tensors(case)
        leaves = [args[0].requires_grad_(True), args[1].requires_grad_(True)]
        with waive_unsupported(backend, variant):
            out = pinned_op(backend, variant)(*args, *op_tail(case), checkpoint_every_n_tokens=mode_ckpt)
            set_seed(SEED + 5)
            dO = torch.randn_like(out[0])
            grads_by_mode.append(torch.autograd.grad([out[0]], leaves, [dO]))
    for gr, gc in zip(grads_by_mode[0], grads_by_mode[1]):
        assert torch.equal(bits(gr), bits(gc)), "checkpoint-reuse grads differ from the no-checkpoint backward"


@pytest.mark.parametrize("rows", ["fp32", "io"])
@pytest.mark.parametrize("ckpt_mult", [2, 3])
@pytest.mark.parametrize("K,V", [(64, 128), (128, 128), (128, 64)])
@pytest.mark.parametrize("variant", VARIANTS)
def test_checkpoints_coarse_cadence(backend, variant, K, V, ckpt_mult, rows):
    """Coarser cadences (multiples of the base chunk) keep the prefix contract in io-dtype rows (the default) and in fp32
    rows (``checkpoint_dtype``), which the io rows round from bitwise; the d_v 64 case covers the paired-element row path."""
    ckpt = CHUNK[variant] * ckpt_mult
    T = 5 * ckpt
    case = make_case(variant, torch.bfloat16, T=T, K=K, V=DEFAULT_V.get(variant, V))
    row_dtype = dict(checkpoint_dtype=torch.float32) if rows == "fp32" else {}
    o, fs, state_checkpoints = run_fwd(backend, case, output_final_state=True, checkpoint_every_n_tokens=ckpt * case.n, **row_dtype)
    valid = (T - 1) // ckpt + 1
    assert state_checkpoints.shape == (T // ckpt + 1, case.HO, case.V, case.K)
    assert state_checkpoints.dtype == (torch.float32 if rows == "fp32" else case.dtype)
    if rows == "fp32":
        _, _, io_rows = run_fwd(backend, case, output_final_state=True, checkpoint_every_n_tokens=ckpt * case.n)
        assert torch.equal(bits(io_rows[:valid]), bits(state_checkpoints[:valid].to(case.dtype))), "io rows do not round from the fp32 rows"
    assert not state_checkpoints[0].any(), "row 0 must be the (zero) incoming state"
    for j in sorted({1, valid - 1}):
        n = j * ckpt
        with waive_unsupported(backend, variant):
            _, fs_p = pinned_op(backend, variant)(*op_args(case, window=(0, n)), output_final_state=True)
        assert_rms_close(f"state_checkpoints[{j}]", state_checkpoints[j], fs_p[0], STATE_TOL[case.dtype])


# ---------------------------------------------------------------------------
# Checkpoints after each block (checkpoint_after_block)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("batch_invariant", [True, False], ids=["invariant", "default"])
@pytest.mark.parametrize("variant", VARIANTS)
def test_checkpoints_after_block_shift(backend, variant, batch_invariant):
    """With ``checkpoint_after_block`` row j is the state after block j: the default series shifted by one row, the
    aligned end included and equal to ``final_state``, floor(L / ckpt) rows, capacity T // ckpt.  With ``batch_invariant`` the shared
    rows are bitwise; the default run is compared within the state tolerance."""
    ckpt = CHUNK[variant]
    T = 5 * ckpt
    case = make_case(variant, torch.bfloat16, T=T)
    kw = dict(output_final_state=True, checkpoint_every_n_tokens=ckpt * case.n, batch_invariant=batch_invariant)
    _, fs, default = run_fwd(backend, case, **kw)
    _, fs_a, after = run_fwd(backend, case, checkpoint_after_block=True, **kw)
    valid = T // ckpt
    assert after.shape == (valid, case.HO, case.V, case.K)
    assert after.dtype == case.dtype
    assert_bitwise("final_state", fs_a, fs)
    for j in range(valid - 1):
        if batch_invariant:
            assert_bitwise(f"after[{j}] vs default[{j + 1}]", after[j], default[j + 1])
        else:
            assert_rms_close(f"after[{j}] vs default[{j + 1}]", after[j], default[j + 1].float(), STATE_TOL[case.dtype])
    assert_bitwise("after[last] vs final_state", after[valid - 1], fs[0].to(after.dtype))


@pytest.mark.parametrize("variant", VARIANTS)
def test_checkpoints_after_block_varlen(backend, variant):
    """Rows pack per sequence in order, floor(L / ckpt) each (none for a sequence shorter than ckpt or empty); each row is its
    sequence's truncated prefix final state and an aligned end is that sequence's final state."""
    ckpt = CHUNK[variant]
    seq_lens = [3 * ckpt + 5, ckpt - 1, 0, 2 * ckpt]
    case = make_case(variant, torch.bfloat16, seq_lens=seq_lens)
    _, fs, after = run_fwd(backend, case, output_final_state=True, checkpoint_every_n_tokens=ckpt * case.n, checkpoint_after_block=True)
    counts = [sl // ckpt for sl in seq_lens]
    assert counts == [3, 0, 0, 2]
    assert after.shape[0] == max(sum(seq_lens) // ckpt, 1)
    bounds = case.cu.tolist()
    base = 0
    for n, count in enumerate(counts):
        for j in range(count):
            n0 = bounds[n]
            with waive_unsupported(backend, variant):
                _, fs_p = pinned_op(backend, variant)(*op_args(case, window=(n0, n0 + (j + 1) * ckpt)), output_final_state=True)
            assert_rms_close(f"after[seq {n}][{j}]", after[base + j], fs_p[0], STATE_TOL[case.dtype])
        if count and seq_lens[n] % ckpt == 0:
            assert_bitwise(f"seq {n} aligned end", after[base + count - 1], fs[n].to(after.dtype))
        base += count


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("variant", VARIANTS)
def test_checkpoints_after_block_tight_capacity(backend, variant):
    """Aligned lengths whose rows fill the T // ckpt capacity exactly, seeded: every row within tolerance of the fp64
    recurrence over its prefix, the last row of every sequence bitwise that sequence's final state."""
    ckpt = CHUNK[variant]
    seq_lens = [2 * ckpt, 3 * ckpt, ckpt]
    case = make_case(variant, torch.bfloat16, seq_lens=seq_lens)
    state0 = random_state(case)
    _, fs, after = run_fwd(backend, case, initial_state=state0, output_final_state=True, checkpoint_every_n_tokens=ckpt * case.n, checkpoint_after_block=True)
    counts = [sl // ckpt for sl in seq_lens]
    assert after.shape[0] == sum(counts) == sum(seq_lens) // ckpt
    bounds = case.cu.tolist()
    base = 0
    for n, count in enumerate(counts):
        for j in range(count):
            prefix = window(case, bounds[n], bounds[n] + (j + 1) * ckpt)
            _, fs_ref = reference(prefix, initial_state=state0[n : n + 1])
            assert_rms_close(f"after[seq {n}][{j}] vs fp64", after[base + j], fs_ref[0], STATE_TOL[case.dtype])
        assert_bitwise(f"seq {n} end", after[base + count - 1], fs[n].to(after.dtype))
        base += count


@pytest.mark.parametrize("variant", VARIANTS)
def test_checkpoints_after_block_requires_cadence(backend, variant):
    """The convention flag without a cadence is a ValueError at the op."""
    case = make_case(variant, torch.bfloat16, T=2 * CHUNK[variant])
    with pytest.raises(ValueError, match="checkpoint_after_block"):
        run_fwd(backend, case, checkpoint_after_block=True)


@pytest.mark.parametrize("variant", VARIANTS)
def test_fp32_checkpoints_after_block(backend, variant):
    """fp32 after-block rows round to the io rows bitwise and the aligned end is the fp32 final state bitwise."""
    ckpt = CHUNK[variant]
    case = make_case(variant, torch.bfloat16, T=4 * ckpt)
    kw = dict(output_final_state=True, checkpoint_every_n_tokens=ckpt * case.n, checkpoint_after_block=True, batch_invariant=True)
    _, fs, rows32 = run_fwd(backend, case, checkpoint_dtype=torch.float32, **kw)
    _, _, rows16 = run_fwd(backend, case, **kw)
    assert rows32.dtype == torch.float32
    assert_bitwise("io rows round from fp32 rows", rows16, rows32.to(case.dtype))
    assert_bitwise("aligned end", rows32[-1], fs[0])


@pytest.mark.parametrize("K,V", [(64, 128), (128, 64), (128, 128)])
@pytest.mark.parametrize("after_block", [False, True], ids=["pre_state", "after_block"])
@pytest.mark.parametrize("row_dtype", FP8_STATE_DTYPES, ids=DTYPE_IDS.get)
@pytest.mark.parametrize("variant", VARIANTS)
def test_fp8_checkpoint_rows(backend, variant, row_dtype, after_block, K, V):
    """fp8 checkpoint rows (e4m3fn, e5m2) in both conventions: every row is the fp32 row rounded to nearest and saturated at
    the format's maximum (the e4m3 pre-state cells seed row 0 past 448); K = 64 covers the 64-byte fp8 row."""
    ckpt = CHUNK[variant]
    case = make_case(variant, torch.bfloat16, T=4 * ckpt, K=K, V=DEFAULT_V.get(variant, V))
    state0 = random_state(case, scale=600.0)
    kw = dict(initial_state=state0, output_final_state=True, checkpoint_every_n_tokens=ckpt * case.n, checkpoint_after_block=after_block, batch_invariant=True)
    _, fs, rows32 = run_fwd(backend, case, checkpoint_dtype=torch.float32, **kw)
    _, fs8, rows8 = run_fwd(backend, case, checkpoint_dtype=row_dtype, **kw)
    assert rows8.dtype == row_dtype and rows8.shape == rows32.shape
    assert_bitwise("final_state", fs8, fs)
    bound = FP8_MAX[row_dtype]
    valid = (case.T // ckpt) if after_block else ((case.T - 1) // ckpt + 1)
    if row_dtype == torch.float8_e4m3fn and not after_block:
        assert (rows32[:valid].abs() > bound).any(), "the seeded state must drive entries past the e4m3 maximum"
    assert_bitwise("fp8 rows", rows8[:valid], rows32[:valid].clamp(-bound, bound).to(row_dtype))


@pytest.mark.parametrize("rows", ["io", "fp32"])
@pytest.mark.parametrize("variant", VARIANTS)
def test_bwd_after_block_matches_no_checkpoint_backward(backend, variant, rows):
    """A forward with after-block rows backpropagates bitwise like the forward without checkpoints: the rows seed nothing."""
    ckpt = CHUNK[variant]
    case = make_case(variant, torch.bfloat16, T=4 * ckpt)
    row_dtype = dict(checkpoint_dtype=torch.float32) if rows == "fp32" else {}
    grads = []
    for kw in ({}, dict(checkpoint_every_n_tokens=ckpt * case.n, checkpoint_after_block=True, **row_dtype)):
        args = thd_tensors(case)
        leaves = [args[0].requires_grad_(True), args[3].requires_grad_(True)]
        with waive_unsupported(backend, variant):
            out = pinned_op(backend, variant)(*args, *op_tail(case), output_final_state=True, **kw)
            set_seed(SEED + 5)
            d_o = torch.randn_like(out[0])
            grads.append(torch.autograd.grad([out[0]], leaves, [d_o]))
    for name, g_ref, g_after in zip(("q", "g"), *grads):
        assert_bitwise(f"d{name}", g_after, g_ref)


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("shape", ["long_ragged", "half_sm", "near_half_sm"])
@pytest.mark.parametrize("variant", VARIANTS)
def test_checkpoints_after_block_shapes(backend, variant, shape):
    """The after-block series on a long ragged batch, at half the SM count and just under it: the row count of the
    ``batch_invariant`` run, the half-SM rows bitwise its rows, the others within LONG_FWD_TOL of them, and the aligned end of
    every sequence bitwise its final state."""
    checkpoint = 2 * CHUNK[variant]
    case = {
        "long_ragged": lambda: long_case(variant, LONG_RAGGED, H=4),
        "half_sm": lambda: half_sm_case(variant),
        "near_half_sm": lambda: near_half_sm_case(variant),
    }[shape]()
    state0 = random_state(case)
    kw = dict(initial_state=state0, output_final_state=True, checkpoint_every_n_tokens=checkpoint, checkpoint_after_block=True)
    _, fs, series = run_fwd(backend, case, **kw)
    _, _, series_u = run_fwd(backend, case, batch_invariant=True, **kw)
    assert series.shape == series_u.shape
    row = 0
    for n, length in enumerate(case.cu.diff().tolist()):
        rows = length * case.n // checkpoint
        for r in range(rows):
            if shape == "half_sm":
                assert_bitwise(f"seq {n} row {r}", series[row + r], series_u[row + r])
            else:
                assert_rms_close(f"seq {n} row {r}", series[row + r], series_u[row + r].float(), LONG_FWD_TOL)
        if rows and (length * case.n) % checkpoint == 0:
            assert_bitwise(f"seq {n} aligned end", series[row + rows - 1], fs[n].to(series.dtype))
        row += rows
    assert row <= series.shape[0]
