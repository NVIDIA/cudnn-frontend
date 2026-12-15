# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The state hand-over of the chunked GDN prefill kernel keeps the op's bytes when consecutive work items of one thread
block share a state row.

Compute group 1 takes the next work item in front of the current item's final-state store, and the seed copy reads a seed
ahead of the stores of the thread block's last work items; a seed that is one of the rows those stores write must be read
again behind them.  Planned for one thread block, the batch's work items run one behind another, so every sequence is
seeded with the state its predecessor left in the row."""

import sys

import pytest
import torch

from cudnn import cpp_launcher
from cudnn.linear_attention.frost import gdn_engine
from linear_attention.test_la import Backend, assert_bitwise, clear_caches, frost_la_unavailable, make_case, random_state, run_fwd, sequence_window

gdn_prefill_f16 = pytest.importorskip("cudnn.linear_attention.frost.kernel.gdn_prefill_f16")
gdn_warmup_forward_f16 = pytest.importorskip("cudnn.linear_attention.frost.kernel.gdn_warmup_forward_f16")

SPARE_FILL = 3.14159


@pytest.fixture
def frost(monkeypatch):
    """The FROST backend planned for one thread block, so the block runs the batch's work items one behind another.  The
    host cache starts empty and no call is served by a recording of another plan."""
    reason = frost_la_unavailable()
    if reason:
        pytest.skip(reason)
    monkeypatch.setattr(gdn_engine, "multiprocessor_count", lambda device: 1)
    monkeypatch.setattr(gdn_warmup_forward_f16, "warmup_forward_cache", {})
    monkeypatch.setattr(cpp_launcher, "HOT_CALLS", sys.maxsize)
    clear_caches()
    yield Backend("frost")
    clear_caches()


@pytest.mark.L0
@pytest.mark.parametrize("variant", ["gdn", "gdp"])
def test_shared_pool_row_seeds_the_next_sequence(frost, variant):
    """One head and consecutive sequences that name the same pool row: every sequence is seeded with the state its
    predecessor wrote, so the batch is bitwise the one concatenated sequence and the other rows are untouched (GDP: the
    d_v 64 form with 16 live lanes per warp and the padded seed subtile)."""
    num_seqs, tokens = 4, 256
    whole = make_case(variant, torch.bfloat16, seq_lens=[num_seqs * tokens], H=1, lo=0.9)
    batch = whole.clone(cu=torch.arange(0, num_seqs + 1, dtype=torch.int32, device="cuda") * tokens, N=num_seqs)
    seed = random_state(whole)
    o_whole, fs_whole = run_fwd(frost, whole, initial_state=seed.clone(), output_final_state=True, batch_invariant=True)
    torch.cuda.synchronize()
    row = 1
    indices = torch.full((num_seqs,), row, dtype=torch.int32, device="cuda")
    pool = torch.full((3,) + tuple(seed.shape[1:]), SPARE_FILL, device="cuda", dtype=seed.dtype)
    pool[row] = seed[0]
    o, _ = run_fwd(frost, batch, initial_state=pool, state_indices=indices, output_final_state=True, batch_invariant=True)
    torch.cuda.synchronize()
    assert_bitwise("o[shared row]", o, o_whole)
    assert_bitwise("final_state[shared row]", pool[row : row + 1], fs_whole)
    assert (pool[0] == SPARE_FILL).all() and (pool[2] == SPARE_FILL).all()


@pytest.mark.L1
@pytest.mark.parametrize("tokens", [64, 192], ids=["one_chunk", "three_chunks"])
@pytest.mark.parametrize("period", [1, 2, 3, 4, 6])
def test_pool_rows_shared_at_a_distance_keep_the_block_order(frost, period, tokens):
    """One head and twelve sequences whose pool rows repeat every ``period`` sequences: a sequence is seeded with the state
    the sequence ``period`` work items before it wrote.  The seed copy reads a seed ahead of the stores of the block's last
    work items and loads it again when its row is one of theirs; a row written further back is read behind its store.
    Output and pool are bitwise the sequences run one after another, each seeded with its row as it then stands."""
    num_seqs = 12
    case = make_case("gdn", torch.bfloat16, seq_lens=[tokens] * num_seqs, H=1, lo=0.9)
    seed = random_state(case)
    rows = [seed[r : r + 1].clone() for r in range(period)]
    outputs = []
    for s in range(num_seqs):
        o_s, rows[s % period] = run_fwd(frost, sequence_window(case, s, s + 1), initial_state=rows[s % period], output_final_state=True, batch_invariant=True)
        outputs.append(o_s)
    torch.cuda.synchronize()
    indices = torch.arange(num_seqs, dtype=torch.int32, device="cuda") % period + 1
    pool = torch.full((period + 2,) + tuple(seed.shape[1:]), SPARE_FILL, device="cuda", dtype=seed.dtype)
    pool[1 : period + 1] = seed[:period]
    o, _ = run_fwd(frost, case, initial_state=pool, state_indices=indices, output_final_state=True, batch_invariant=True)
    torch.cuda.synchronize()
    assert_bitwise(f"o[period {period}]", o, torch.cat(outputs))
    assert_bitwise(f"pool[period {period}]", pool[1 : period + 1], torch.cat(rows))
    assert (pool[0] == SPARE_FILL).all() and (pool[period + 1] == SPARE_FILL).all()
