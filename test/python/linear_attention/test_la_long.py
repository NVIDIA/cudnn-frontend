# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Linear-attention ops: long sequences on few heads."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from .la_common import (  # noqa: E402
    CHUNK,
    DTYPE_IDS,
    EXPANDED_LEAVES,
    FWD_TOL,
    HOUSEHOLDER,
    HOUSEHOLDER_VARIANTS,
    INVARIANT_TOL,
    LEAF_NAMES,
    LONG_BWD_TOL,
    LONG_FWD_TOL,
    LONG_RAGGED,
    LONG_STATE_GRAD_TOL,
    SEED,
    STATE_DTYPES,
    STATE_TOL,
    SUMMARY_VARIANTS,
    VARIANTS,
    assert_bitwise,
    assert_long_grads_close,
    assert_rms_close,
    clear_caches,
    gate_mode_case,
    grouped_bc_supported,
    long_case,
    long_grads,
    long_reference_grads,
    op_tail,
    pinned_op,
    random_state,
    reference,
    run_fwd,
    thd_tensors,
    waive_unsupported,
    window,
)

pytestmark = [
    pytest.mark.L0,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA"),
]


# ---------------------------------------------------------------------------
# Long sequences on few heads: the default call against its batch_invariant run and the fp64 reference
# ---------------------------------------------------------------------------


LONG_SHAPES = [([4096], 4), ([4096], 37), (LONG_RAGGED, 4), ([32768], 2)]
LONG_SHAPE_IDS = ["1x4096x4", "1x4096x37", "ragged", "1x32768x2"]
LONG_SHORT_LENGTHS = [16256, 128]


INVARIANT_SPAN_TOKENS = 8192
LONG_GATE_MODES = ("l2norm", "safe", "sigmoid_beta", "neg_eigval", "beta_guard")


@pytest.mark.parametrize("variant", SUMMARY_VARIANTS)
@pytest.mark.parametrize("grouped", [False, True], ids=["independent", "grouped"])
def test_long_reference_head_chunks_match_whole(variant, grouped):
    """Preserve every fp64 gradient, including empty sequences and a partial head chunk."""
    n = HOUSEHOLDER if variant in HOUSEHOLDER_VARIANTS else 1
    heads = dict(H=10, HK=2, HV=2) if grouped else dict(H=10 * n)
    case = long_case(variant, [17, 0, 23], K=8, V=16, **heads)
    state0, d_final = random_state(case), random_state(case, scale=0.1, seed=SEED + 3)
    dO = torch.randn(case.B * case.T, case.HO, case.V, device="cuda", dtype=case.dtype)
    whole = long_reference_grads(case, state0, dO, d_final, head_chunk_size=case.HO)
    chunked = long_reference_grads(case, state0, dO, d_final)
    assert chunked.keys() == whole.keys()
    for name in whole:
        torch.testing.assert_close(chunked[name], whole[name], rtol=1e-10, atol=1e-12, msg=lambda msg: f"d{name}: {msg}")


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("state_dtype", [None, torch.float32, torch.bfloat16], ids=["no_state", "fp32_state", "bf16_state"])
@pytest.mark.parametrize("seq_lens,H", LONG_SHAPES, ids=LONG_SHAPE_IDS)
@pytest.mark.parametrize("variant", VARIANTS)
def test_long_fwd_matches_invariant_and_reference(backend, variant, seq_lens, H, state_dtype):
    """o and final_state of a long batch on few tiles against the ``batch_invariant`` run and, with an fp32 state, the fp64
    reference; an empty sequence passes its initial state through bitwise."""
    case = long_case(variant, seq_lens, H=H)
    state0 = random_state(case, dtype=state_dtype) if state_dtype is not None else None
    o, fs = run_fwd(backend, case, initial_state=state0, output_final_state=True)
    o_inv, fs_inv = run_fwd(backend, case, initial_state=state0, output_final_state=True, batch_invariant=True)
    assert fs.dtype == fs_inv.dtype == (state_dtype or torch.float32)
    assert_rms_close("o default-vs-invariant", o, o_inv.float(), INVARIANT_TOL)
    assert_rms_close("final_state default-vs-invariant", fs, fs_inv.float(), INVARIANT_TOL)
    if state_dtype is torch.float32:
        o_ref, fs_ref = reference(case, initial_state=state0)
        assert_rms_close("o vs fp64", o, o_ref, LONG_FWD_TOL)
        assert_rms_close("final_state vs fp64", fs, fs_ref, LONG_FWD_TOL)
    for n, length in enumerate(seq_lens):
        if length == 0:
            want = state0[n] if state0 is not None else torch.zeros_like(fs[n])
            assert_bitwise(f"empty sequence {n} final_state passthrough", fs[n], want)


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("variant", VARIANTS)
def test_long_deterministic(backend, variant):
    """Forward, checkpoint series and every gradient of a long sequence are bitwise repeatable."""
    case = long_case(variant, [4096], H=4)
    state0 = random_state(case)
    checkpoint = CHUNK[variant]
    rows = sum((length * case.n - 1) // checkpoint + 1 for length in case.cu.diff().tolist() if length > 0)
    first = run_fwd(backend, case, initial_state=state0, output_final_state=True, checkpoint_every_n_tokens=checkpoint)
    for _ in range(2):
        again = run_fwd(backend, case, initial_state=state0, output_final_state=True, checkpoint_every_n_tokens=checkpoint)
        assert_bitwise("o run-to-run", again[0], first[0])
        assert_bitwise("final_state run-to-run", again[1], first[1])
        assert_bitwise("state_checkpoints run-to-run", again[2][:rows], first[2][:rows])
    first_grads = long_grads(backend, case, initial_state=state0)
    for _ in range(2):
        again_grads = long_grads(backend, case, initial_state=state0, dO=first_grads[3])
        for name in first_grads[2]:
            assert_bitwise(f"d{name} run-to-run", again_grads[2][name], first_grads[2][name])


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("state_dtype", [None, torch.float32, torch.bfloat16], ids=["no_state", "fp32_state", "bf16_state"])
@pytest.mark.parametrize("variant", VARIANTS)
def test_long_fwd_batch_invariant_bitwise(backend, variant, state_dtype):
    """Under batch_invariant a sequence's o and final_state are bitwise the same alone and inside a long batch; an
    empty sequence passes its initial state through."""
    seq_lens = [20000, 3000, 0, 17000]
    assert max(seq_lens) > 2 * INVARIANT_SPAN_TOKENS and min(length for length in seq_lens if length) < INVARIANT_SPAN_TOKENS
    case = long_case(variant, seq_lens, H=2, K=64, V=64)
    state0 = random_state(case, dtype=state_dtype) if state_dtype is not None else None
    o, fs = run_fwd(backend, case, initial_state=state0, output_final_state=True, batch_invariant=True)
    for n, length in enumerate(seq_lens):
        if length == 0:
            if state0 is not None:
                assert_bitwise(f"empty sequence {n} final_state passthrough", fs[n], state0[n])
            continue
        s, e = int(case.cu[n]), int(case.cu[n + 1])
        alone = window(case, s, e)
        alone_state = state0[n : n + 1].clone() if state0 is not None else None
        clear_caches()
        o_alone, fs_alone = run_fwd(backend, alone, initial_state=alone_state, output_final_state=True, batch_invariant=True)
        assert_bitwise(f"seq {n} o", o[s:e], o_alone)
        assert_bitwise(f"seq {n} final_state", fs[n], fs_alone[0])


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("state_dtype", STATE_DTYPES, ids=DTYPE_IDS.get)
@pytest.mark.parametrize("variant", VARIANTS)
def test_long_bwd_batch_invariant_bitwise(backend, variant, state_dtype):
    """Every gradient of a sequence, d_initial_state included, is bitwise the same alone and inside a long batch."""
    seq_lens = [17000, 3000]
    case = long_case(variant, seq_lens, H=2, K=64, V=64)
    state0, d_final = random_state(case, dtype=state_dtype), random_state(case, scale=0.1, seed=SEED + 3, dtype=state_dtype)
    _, _, grads, dO, _ = long_grads(backend, case, batch_invariant=True, initial_state=state0, d_final_state=d_final)
    for n in range(case.N):
        s, e = int(case.cu[n]), int(case.cu[n + 1])
        alone = window(case, s, e)
        clear_caches()
        _, _, grads_alone, _, _ = long_grads(
            backend,
            alone,
            batch_invariant=True,
            initial_state=state0[n : n + 1].clone(),
            d_final_state=d_final[n : n + 1].clone(),
            dO=dO[s:e].clone(),
        )
        for name in LEAF_NAMES[variant]:
            scale = case.n if name in EXPANDED_LEAVES else 1
            rows = slice(s * scale, e * scale)
            assert_bitwise(f"seq {n} d{name}", grads[name][rows], grads_alone[name])
        assert_bitwise(f"seq {n} d_initial_state", grads["initial_state"][n], grads_alone["initial_state"][0])


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("variant", VARIANTS)
def test_long_odd_chunk_count_batch_invariant_bitwise(backend, variant):
    """Two sequences between one and two batch-invariant spans long with an odd chunk count: o, final_state and every
    gradient are bitwise the same alone and packed (the T=16224 hang)."""
    seq_lens = [16224, 16224] if CHUNK[variant] != 128 else [15968, 15968]  # 127 or 125 chunks: odd either way
    span_chunks = [-(-(-(-length // CHUNK[variant])) // 2) for length in seq_lens]
    assert all(INVARIANT_SPAN_TOKENS < length < 2 * INVARIANT_SPAN_TOKENS for length in seq_lens) and all(chunks % 2 == 1 for chunks in span_chunks)
    case = long_case(variant, seq_lens, H=128)
    if 2 * case.HO <= torch.cuda.get_device_properties(0).multi_processor_count:
        pytest.skip("needs more summary work items than SMs")
    state0, d_final = random_state(case), random_state(case, scale=0.1, seed=SEED + 3)
    o, fs, grads, dO, _ = long_grads(backend, case, batch_invariant=True, initial_state=state0, d_final_state=d_final)
    assert torch.isfinite(o).all() and torch.isfinite(fs).all()
    for n in range(case.N):
        s, e = int(case.cu[n]), int(case.cu[n + 1])
        alone = window(case, s, e)
        clear_caches()
        o_alone, fs_alone, grads_alone, _, _ = long_grads(
            backend,
            alone,
            batch_invariant=True,
            initial_state=state0[n : n + 1].clone(),
            d_final_state=d_final[n : n + 1].clone(),
            dO=dO[s:e].clone(),
        )
        assert_bitwise(f"seq {n} o", o[s:e], o_alone)
        assert_bitwise(f"seq {n} final_state", fs[n], fs_alone[0])
        for name in LEAF_NAMES[variant]:
            scale = case.n if name in EXPANDED_LEAVES else 1
            assert_bitwise(f"seq {n} d{name}", grads[name][s * scale : e * scale], grads_alone[name])
        assert_bitwise(f"seq {n} d_initial_state", grads["initial_state"][n], grads_alone["initial_state"][0])


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("variant", VARIANTS)
def test_long_int64_cu_seqlens(backend, variant):
    """int64 cu_seqlens is bitwise the int32 run: forward, checkpoint series and every gradient."""
    case = long_case(variant, LONG_RAGGED, H=2, K=64, V=64)
    state0 = random_state(case)
    checkpoint = CHUNK[variant]
    wide = case.cu.to(torch.int64)
    o32, fs32, series32 = run_fwd(backend, case, initial_state=state0, output_final_state=True, checkpoint_every_n_tokens=checkpoint)
    o64, fs64, series64 = run_fwd(backend, case, cu=wide, initial_state=state0, output_final_state=True, checkpoint_every_n_tokens=checkpoint)
    rows = sum((length * case.n - 1) // checkpoint + 1 for length in case.cu.diff().tolist() if length > 0)
    assert_bitwise("o", o64, o32)
    assert_bitwise("final_state", fs64, fs32)
    assert_bitwise("state_checkpoints", series64[:rows], series32[:rows])
    _, _, grads32, dO, _ = long_grads(backend, case, initial_state=state0)
    _, _, grads64, _, _ = long_grads(backend, case, cu=wide, initial_state=state0, dO=dO)
    for name in grads32:
        assert_bitwise(f"d{name}", grads64[name], grads32[name])


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("cadence", [1, 2], ids=["chunk", "two_chunks"])
@pytest.mark.parametrize("variant", VARIANTS)
def test_long_checkpoint_series_layout_matches_invariant(backend, variant, cadence):
    """The checkpoint series of a long ragged batch has the ``batch_invariant`` run's layout: same row count, row 0 per sequence bitwise the
    entering state, every row the state at the same token boundary, no rows for an empty sequence."""
    checkpoint = cadence * CHUNK[variant]
    case = long_case(variant, LONG_RAGGED, H=4)
    state0 = random_state(case)
    _, _, series = run_fwd(backend, case, initial_state=state0, output_final_state=True, checkpoint_every_n_tokens=checkpoint)
    _, _, series_inv = run_fwd(backend, case, initial_state=state0, output_final_state=True, batch_invariant=True, checkpoint_every_n_tokens=checkpoint)
    assert series.shape == series_inv.shape
    row = 0
    for n, length in enumerate(case.cu.diff().tolist()):
        rows = (length * case.n - 1) // checkpoint + 1 if length > 0 else 0
        if rows:
            assert_bitwise(f"seq {n} row 0", series[row], state0[n].to(series.dtype))
            for r in range(rows):
                assert_rms_close(f"seq {n} row {r}", series[row + r], series_inv[row + r].float(), LONG_FWD_TOL)
        row += rows
    assert row <= series.shape[0]


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("cadence", [0, 1, 3], ids=["no_series", "dense_series", "coarse_series"])
@pytest.mark.parametrize("seq_lens,H", LONG_SHAPES, ids=LONG_SHAPE_IDS)
@pytest.mark.parametrize("variant", VARIANTS)
def test_long_bwd_matches_invariant_and_reference(backend, variant, seq_lens, H, cadence):
    """The three backward checkpoint cases with a nonzero initial_state and d_final_state; every gradient against
    the ``batch_invariant`` run, and without a series against the fp64 reference (the cadence does not enter the reference)."""
    checkpoint = cadence * CHUNK[variant]
    case = long_case(variant, seq_lens, H=H)
    state0, d_final = random_state(case), random_state(case, scale=0.1, seed=SEED + 3)
    _, _, grads, dO, _ = long_grads(backend, case, checkpoint=checkpoint, initial_state=state0, d_final_state=d_final)
    _, _, grads_inv, _, _ = long_grads(backend, case, batch_invariant=True, checkpoint=checkpoint, initial_state=state0, d_final_state=d_final, dO=dO)
    assert_long_grads_close(grads, grads_inv)
    if cadence == 0:
        for name, want in long_reference_grads(case, state0, dO, d_final).items():
            assert_rms_close(f"d{name} vs fp64", grads[name], want, LONG_STATE_GRAD_TOL if name == "initial_state" else LONG_BWD_TOL)


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("variant", ["mamba2"])
def test_long_short_pair_matches_invariant(backend, variant):
    """An uneven two-sequence batch on one head (16256 and 128 tokens): o, final_state and every gradient against the
    ``batch_invariant`` run."""
    case = long_case(variant, LONG_SHORT_LENGTHS, H=1)
    state0, d_final = random_state(case), random_state(case, scale=0.1, seed=SEED + 3)
    o, fs, grads, dO, _ = long_grads(backend, case, initial_state=state0, d_final_state=d_final)
    o_inv, fs_inv, grads_inv, _, _ = long_grads(backend, case, batch_invariant=True, initial_state=state0, d_final_state=d_final, dO=dO)
    assert_rms_close("o default-vs-invariant", o, o_inv.float(), INVARIANT_TOL)
    assert_rms_close("final_state default-vs-invariant", fs, fs_inv.float(), INVARIANT_TOL)
    assert_long_grads_close(grads, grads_inv)


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("variant", VARIANTS)
def test_long_bwd_without_states(backend, variant):
    """No initial_state, no d_final_state, no series (the plain training step)."""
    case = long_case(variant, LONG_RAGGED, H=4)
    _, _, grads, dO, _ = long_grads(backend, case)
    _, _, grads_inv, _, _ = long_grads(backend, case, batch_invariant=True, dO=dO)
    assert_long_grads_close(grads, grads_inv)


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("variant", VARIANTS)
def test_long_bwd_bf16_state_pair(backend, variant):
    """With a bf16 initial_state / d_final_state, final_state and d_initial_state come back in the state dtype and
    every gradient tracks the ``batch_invariant`` run."""
    case = long_case(variant, [4096], H=4)
    state0, d_final = random_state(case, dtype=torch.bfloat16), random_state(case, scale=0.1, seed=SEED + 3, dtype=torch.bfloat16)
    _, fs, grads, dO, _ = long_grads(backend, case, initial_state=state0, d_final_state=d_final)
    assert fs.dtype == torch.bfloat16 and grads["initial_state"].dtype == torch.bfloat16
    _, _, grads_inv, _, _ = long_grads(backend, case, batch_invariant=True, initial_state=state0, d_final_state=d_final, dO=dO)
    assert_long_grads_close(grads, grads_inv)


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("l2norm", [False, True], ids=["plain", "l2norm"])
@pytest.mark.parametrize("H,HK,HV", [(4, 1, 1), (1, 2, 2), (2, 2, 4)], ids=["fold_dk_dv", "fold_dq", "gva"])
@pytest.mark.parametrize("variant", VARIANTS)
def test_long_head_folds_and_l2norm(backend, variant, H, HK, HV, l2norm):
    """GQA / GVA head folds and the in-kernel qk l2norm on a long sequence."""
    if not grouped_bc_supported(variant, H, HK, HV):
        pytest.skip(f"{variant} groups B and C together and x carries every head")
    case = long_case(variant, [2048], H=H, HK=HK, HV=HV, K=64, V=128)
    o, _, grads, dO, _ = long_grads(backend, case, use_qk_l2norm_in_kernel=l2norm)
    o_u, _, grads_u, _, _ = long_grads(backend, case, batch_invariant=True, dO=dO, use_qk_l2norm_in_kernel=l2norm)
    assert_rms_close("o default-vs-invariant", o, o_u.float(), INVARIANT_TOL)
    assert_long_grads_close(grads, grads_u)


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("variant", VARIANTS)
def test_long_cuda_graph_replay(backend, variant):
    """A long sequence's forward + backward captured into a CUDA graph replays bitwise the eager run."""
    case = long_case(variant, [4096], H=4)
    leaves = [t.requires_grad_(True) for t in thd_tensors(case)]
    state0 = random_state(case).requires_grad_(True)
    d_final = random_state(case, scale=0.1, seed=SEED + 3)
    dO = torch.randn(case.T, case.HO, case.V, device="cuda", dtype=case.dtype)

    def launch():
        with waive_unsupported(backend, variant):
            out = pinned_op(backend, variant)(*leaves, *op_tail(case), initial_state=state0, output_final_state=True)
        o, fs = out[0], out[1]
        return [o, fs, *torch.autograd.grad([o, fs], leaves + [state0], [dO, d_final])]

    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        eager = launch()
        for _ in range(3):
            launch()
    torch.cuda.current_stream().wait_stream(side)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=side):
        captured = launch()
    for _ in range(2):
        graph.replay()
    torch.cuda.synchronize()
    names = ["o", "final_state"] + [f"d{name}" for name in LEAF_NAMES[variant]] + ["d_initial_state"]
    for name, a, b in zip(names, eager, captured):
        assert_bitwise(f"replayed {name}", b, a)


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("dims", [(64, 128), (128, 64)], ids=["k64_v128", "k128_v64"])
@pytest.mark.parametrize("variant", VARIANTS)
def test_long_rectangular(backend, variant, dims):
    """A rectangular state on a long sequence; forward and backward against the ``batch_invariant`` run and the fp64
    reference."""
    K, V = dims
    case = long_case(variant, [2048], H=4, K=K, V=V)
    state0, d_final = random_state(case), random_state(case, scale=0.1, seed=SEED + 3)
    o, fs, grads, dO, _ = long_grads(backend, case, initial_state=state0, d_final_state=d_final)
    o_u, fs_u, grads_u, _, _ = long_grads(backend, case, batch_invariant=True, initial_state=state0, d_final_state=d_final, dO=dO)
    assert_rms_close("o default-vs-invariant", o, o_u.float(), INVARIANT_TOL)
    assert_rms_close("final_state default-vs-invariant", fs, fs_u.float(), INVARIANT_TOL)
    assert_long_grads_close(grads, grads_u)
    o_ref, fs_ref = reference(case, initial_state=state0)
    assert_rms_close("o vs fp64", o, o_ref, FWD_TOL[case.dtype])
    assert_rms_close("final_state vs fp64", fs, fs_ref, STATE_TOL[case.dtype])


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("variant", VARIANTS)
def test_long_zero_length_sequences_pass_through(backend, variant):
    """Empty sequences inside a long batch: final_state = initial_state and d_initial_state = d_final_state bitwise,
    the other outputs track the ``batch_invariant`` run."""
    case = long_case(variant, [0, 4000, 0, 100, 0], H=2, K=64, V=64)
    state0, d_final = random_state(case), random_state(case, scale=0.1, seed=SEED + 3)
    o, fs, grads, dO, _ = long_grads(backend, case, initial_state=state0, d_final_state=d_final)
    for n in (0, 2, 4):
        assert_bitwise(f"empty seq {n} final_state", fs[n], state0[n])
        assert_bitwise(f"empty seq {n} d_initial_state", grads["initial_state"][n], d_final[n])
    _, fs_inv, grads_inv, _, _ = long_grads(backend, case, batch_invariant=True, initial_state=state0, d_final_state=d_final, dO=dO)
    assert_rms_close("final_state default-vs-invariant", fs, fs_inv.float(), INVARIANT_TOL)
    assert_long_grads_close(grads, grads_inv)


@pytest.mark.parametrize("backend", ["frost"], indirect=True)
@pytest.mark.parametrize("mode", LONG_GATE_MODES)
@pytest.mark.parametrize("variant", VARIANTS)
def test_long_gate_modes_match_invariant(backend, variant, mode):
    """The fused l2norm, raw gates through the safe gate with a_log / dt_bias, beta logits through the in-kernel
    sigmoid (with and without allow_neg_eigval) and the beta guard on a long sequence; outputs and every gradient,
    the parameter gradients included, track the ``batch_invariant`` run."""
    case, kw, _ = gate_mode_case(
        long_case(variant, [2048], H=4), "sigmoid_beta" if mode == "neg_eigval" else mode, params="random", gate_lower_bound=-0.02, seed=SEED + 5
    )
    if mode == "neg_eigval":
        kw["allow_neg_eigval"] = True
    params = tuple((name, kw.pop(name)) for name in ("a_log", "dt_bias") if name in kw)
    o, fs, grads, dO, _ = long_grads(backend, case, params=params, **kw)
    o_u, fs_u, grads_u, _, _ = long_grads(backend, case, batch_invariant=True, dO=dO, params=params, **kw)
    assert_rms_close(f"o {mode} default-vs-invariant", o, o_u.float(), INVARIANT_TOL)
    assert_rms_close(f"final_state {mode} default-vs-invariant", fs, fs_u.float(), INVARIANT_TOL)
    assert_long_grads_close(grads, grads_u, label=f"{mode} default-vs-invariant")
