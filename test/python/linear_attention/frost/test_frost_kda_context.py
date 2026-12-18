# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU regression tests for FROST KDA context opt-in and shared piece-chain contracts."""

import pytest

from cudnn.linear_attention.frost.common import context as frost_context
from cudnn.linear_attention.frost.common import piece_chain

pytestmark = [pytest.mark.L0, pytest.mark.cpu_only_test]


def _gdn2_context(total, num_seqs, h_o=16, d_k=128, d_v=128, num_sm=148, cadence_tokens=0, save_piece_states=False):
    return frost_context.forward_apply_context(
        "test",
        normalized_rows=False,
        chunk_factors=False,
        total=total,
        num_householder=1,
        num_seqs=num_seqs,
        h_q=h_o,
        h_k=h_o,
        h_o=h_o,
        d_k=d_k,
        d_v=d_v,
        b_t=64,
        io_name="bfloat16",
        num_sm=num_sm,
        cadence_tokens=cadence_tokens,
        batch_invariant=False,
        use_qk_l2norm=True,
        save_piece_states=save_piece_states,
    )


def test_default_context_excludes_opt_in_saved_states():
    """The default save_piece_states=False never allocates the opt-in state_x,
    tail_state_*, or ragged_state_* buffers."""
    # T=131072, B=4, H=16: no primary chain; the default must retain zero context bytes.
    ctx_large = _gdn2_context(total=131072, num_seqs=4, h_o=16)
    assert ctx_large.size == 0
    assert ctx_large.names == []
    assert not ctx_large.has_states
    assert not ctx_large.has_tail_tables
    assert not ctx_large.has_ragged_tables

    # T=8192, B=1, H=16: primary chain retains only state_m (no state_x).
    ctx_chained = _gdn2_context(total=8192, num_seqs=1, h_o=16)
    assert ctx_chained.has_tables
    assert ctx_chained.names == ["state_m"]
    assert not ctx_chained.has_states


def test_kda_gdn2_opt_in_context_retains_piece_and_ragged_states():
    """The engines opt in via save_piece_states=True to retain piece entry
    states alongside transition matrices in recompute mode."""
    ctx_chained = _gdn2_context(total=8192, num_seqs=1, h_o=16, save_piece_states=True)
    assert ctx_chained.has_tables
    assert ctx_chained.has_states
    assert ctx_chained.names == ["state_m", "state_x"]

    ctx_ragged = _gdn2_context(total=131072, num_seqs=8, h_o=16, save_piece_states=True)
    assert ctx_ragged.has_ragged_tables
    assert ctx_ragged.has_ragged_states
    assert "ragged_state_m" in ctx_ragged.names
    assert "ragged_state_x" in ctx_ragged.names

    # T=131072, B=4, H=16: two slots per sequence, where the backward chains and the forward does not.
    # That backward runs no ragged group, so the forward keeps nothing for it.
    ctx_backward_chains = _gdn2_context(total=131072, num_seqs=4, h_o=16, save_piece_states=True)
    assert ctx_backward_chains.size == 0
    assert not ctx_backward_chains.has_ragged_tables

    # A checkpoint cadence keeps the transitions and drops the entry states.
    ctx_checkpoints = _gdn2_context(total=8192, num_seqs=1, h_o=16, cadence_tokens=64, save_piece_states=True)
    assert ctx_checkpoints.has_tables
    assert not ctx_checkpoints.has_states
    assert ctx_checkpoints.names == ["state_m"]


def test_piece_chain_preserves_gdn_helpers_and_uncut_keyword():
    """Shared piece_chain exports consumed by gdn_engine remain available."""
    assert callable(piece_chain.chain_pays)
    assert callable(piece_chain.chain_group_pays)
    assert isinstance(
        piece_chain.is_dv_split(
            num_seqs=1,
            heads_out=16,
            dim_v=128,
            num_sm=148,
            total_tokens=2048,
            b_t=64,
            expand_num=1,
            unit_chunks=2,
            uncut=True,
        ),
        bool,
    )
