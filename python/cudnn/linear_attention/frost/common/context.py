# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The context a FROST LA summary leaves for the apply of the same tokens, or a forward for the backward: one byte buffer
with the workspace's lifecycle, carved by the writer's geometry on both ends."""

from __future__ import annotations

from cudnn.frost.workspace import WorkspaceLayout, carve_plan

from . import piece_chain, tail as tail_mod


class Context:
    """One context's carve, with the writer's cut ``(pieces, unit_chunks)`` and which groups it holds."""

    __slots__ = (
        "size",
        "names",
        "carve",
        "pieces",
        "unit_chunks",
        "has_rows",
        "has_tables",
        "has_states",
        "tail_key",
        "has_tail_tables",
        "has_tail_states",
        "ragged_key",
        "has_ragged_tables",
        "has_ragged_states",
    )

    def __init__(
        self,
        owner,
        layout,
        regions,
        pieces,
        unit_chunks,
        has_rows,
        has_tables,
        has_states=False,
        tail_key=None,
        has_tail_tables=False,
        has_tail_states=False,
        ragged_key=None,
        has_ragged_tables=False,
        has_ragged_states=False,
    ):
        self.size = layout.size
        self.names = [name for name, off, dt, shape in regions]
        self.carve = carve_plan(owner, [(off, dt, shape) for name, off, dt, shape in regions]) if regions else None
        self.pieces = pieces
        self.unit_chunks = unit_chunks
        self.has_rows = has_rows
        self.has_tables = has_tables
        self.has_states = has_states
        self.tail_key = tail_key
        self.has_tail_tables = has_tail_tables
        self.has_tail_states = has_tail_states
        self.ragged_key = ragged_key
        self.has_ragged_tables = has_ragged_tables
        self.has_ragged_states = has_ragged_states

    def regions(self, context):
        """The regions over the caller's ``context`` buffer (a validated Workspace)."""
        return dict(zip(self.names, context.carve(self.carve))) if self.names else {}


def backward_context(
    owner,
    *,
    normalized_rows,
    chunk_factors,
    total,
    num_householder,
    h_q,
    h_k,
    h_o,
    d_k,
    d_v,
    b_t,
    io_name,
    num_sm,
    cadence_tokens,
    batch_invariant,
    use_qk_l2norm,
    tinv_rows=None,
):
    expand_num = max(1, int(num_householder))
    q_rows = int(total) // expand_num
    pieces, unit_chunks = piece_chain.choose_pieces(
        num_seqs=1,
        heads_out=int(h_o),
        num_sm=int(num_sm),
        total_tokens=q_rows,
        b_t=int(b_t),
        cadence_tokens=int(cadence_tokens or 0),
        batch_invariant=bool(batch_invariant),
        compose_tail=True,
        expand_num=expand_num,
        reverse=True,
    )
    has_rows = bool(normalized_rows and use_qk_l2norm and (expand_num == 1 or int(d_v) == 64))
    has_tables = pieces > 0
    layout = WorkspaceLayout()
    regions = []
    if has_rows:
        regions.append(("q_n", layout.add(q_rows * h_q * d_k * 2), io_name, (q_rows, h_q, d_k)))
        regions.append(("k_n", layout.add(total * h_k * d_k * 2), io_name, (total, h_k, d_k)))
        regions.append(("inv_q", layout.add(q_rows * h_q * 4), "float32", (q_rows, h_q)))
        regions.append(("inv_k", layout.add(total * h_k * 4), "float32", (total, h_k)))
    if chunk_factors and has_tables:
        rows = tinv_rows(q_rows, pieces, expand_num, b_t)
        regions.append(("tinv", layout.add(rows * h_o * b_t * b_t * 2), io_name, (rows, h_o, b_t, b_t)))
    if has_tables:
        regions.append(("state_m", layout.add(pieces * h_o * d_k * d_k * 4), "float32", (pieces, h_o, d_k, d_k)))
        regions.append(("state_g", layout.add(pieces * h_o * d_v * d_k * 4), "float32", (pieces, h_o, d_v, d_k)))
    return Context(owner, layout, regions, pieces, unit_chunks, has_rows, has_tables, has_states=False)


def forward_context(owner, *, total, h_k, d_k, io_name, use_qk_l2norm):
    """The forward summary's context over ``total`` k rows: the normalized k rows under ``use_qk_l2norm``."""
    layout = WorkspaceLayout()
    regions = []
    if use_qk_l2norm:
        regions.append(("k_n", layout.add(total * h_k * d_k * 2), io_name, (total, h_k, d_k)))
    return Context(owner, layout, regions, 0, 0, bool(use_qk_l2norm), False)


def forward_apply_context(
    owner,
    *,
    normalized_rows,
    chunk_factors,
    total,
    num_householder,
    num_seqs,
    h_q,
    h_k,
    h_o,
    d_k,
    d_v,
    b_t,
    io_name,
    num_sm,
    cadence_tokens,
    batch_invariant,
    use_qk_l2norm,
    tinv_rows=None,
    has_preceding=False,
    save_piece_states=False,
    scalar_transition=False,
):
    """The forward's context over ``total`` k rows of ``num_seqs`` sequences, for the backward of the same tokens.

    When ``save_piece_states`` is enabled, also retains piece entry
    states ``state_x`` in recompute mode (``cadence_tokens == 0``) and tail /
    ragged transition & entry-state buffers for chained dispatch families.
    A backward that chains where the forward does not (``reverse``) runs
    neither tail nor ragged group, so none of their buffers are kept.
    ``scalar_transition``: a piece's transition is one log2 decay product
    per head, kept only beside the entry states.
    """
    expand_num = max(1, int(num_householder))
    q_rows = int(total) // expand_num
    pieces, unit_chunks = piece_chain.choose_pieces(
        num_seqs=int(num_seqs),
        heads_out=int(h_o),
        num_sm=int(num_sm),
        total_tokens=q_rows,
        b_t=int(b_t),
        cadence_tokens=int(cadence_tokens or 0),
        batch_invariant=bool(batch_invariant),
        expand_num=expand_num,
    )
    has_rows = bool(normalized_rows and use_qk_l2norm and (expand_num == 1 or int(d_v) == 64))
    has_tables = pieces > 0
    has_states = bool(save_piece_states) and has_tables and int(cadence_tokens or 0) == 0

    reverse_pieces, _ = piece_chain.choose_pieces(
        num_seqs=int(num_seqs),
        heads_out=int(h_o),
        num_sm=int(num_sm),
        total_tokens=q_rows,
        b_t=int(b_t),
        cadence_tokens=int(cadence_tokens or 0),
        batch_invariant=bool(batch_invariant),
        expand_num=expand_num,
        reverse=True,
    )
    tail_choice = None
    ragged_p = 0
    if bool(save_piece_states) and not has_tables and not reverse_pieces and not bool(batch_invariant):
        tail_choice = tail_mod.choose_tail(
            num_seqs=int(num_seqs),
            heads_out=int(h_o),
            num_sm=int(num_sm),
            total_tokens=q_rows,
            b_t=int(b_t),
            cadence_tokens=int(cadence_tokens or 0),
            expand_num=expand_num,
            dim_v=None,
        )
        if tail_choice is not None and tail_choice.batch_base == 0 and has_preceding:
            tail_choice = None
        if not has_preceding:
            ragged_p = piece_chain.ragged_pieces(heads_out=int(h_o), num_sm=int(num_sm), total_tokens=q_rows)

    has_tail_tables = bool(save_piece_states) and tail_choice is not None and not tail_choice.dv_split
    has_tail_states = has_tail_tables and int(cadence_tokens or 0) == 0
    tail_key = (
        (tail_choice.num_seqs, tail_choice.pieces, tail_choice.unit_chunks, tail_choice.batch_base, tail_choice.first_head_lo) if has_tail_tables else None
    )
    has_ragged_tables = bool(save_piece_states) and ragged_p > 0
    has_ragged_states = has_ragged_tables and int(cadence_tokens or 0) == 0
    ragged_key = (int(ragged_p), int(unit_chunks)) if has_ragged_tables else None

    layout = WorkspaceLayout()
    regions = []
    if has_rows:
        regions.append(("q_n", layout.add(q_rows * h_q * d_k * 2), io_name, (q_rows, h_q, d_k)))
        regions.append(("k_n", layout.add(total * h_k * d_k * 2), io_name, (total, h_k, d_k)))
        regions.append(("inv_q", layout.add(q_rows * h_q * 4), "float32", (q_rows, h_q)))
        regions.append(("inv_k", layout.add(total * h_k * 4), "float32", (total, h_k)))
    slots = piece_chain.piece_capacity(num_seqs=num_seqs, pieces=pieces, total_tokens=q_rows, batch_invariant=batch_invariant)
    if chunk_factors and has_tables:
        rows = tinv_rows(q_rows, slots, expand_num, b_t)
        regions.append(("tinv", layout.add(rows * h_o * b_t * b_t * 2), io_name, (rows, h_o, b_t, b_t)))
    if has_tables and not scalar_transition:
        regions.append(("state_m", layout.add(slots * h_o * d_k * d_k * 4), "float32", (slots, h_o, d_k, d_k)))
    if has_states and scalar_transition:
        regions.append(("transition", layout.add(slots * h_o * 4), "float32", (slots, h_o)))
    if has_states:
        regions.append(("state_x", layout.add(slots * h_o * d_v * d_k * 4), "float32", (slots, h_o, d_v, d_k)))
    if has_tail_states and scalar_transition:
        tail_slots = tail_choice.num_seqs * tail_choice.pieces
        regions.append(("tail_transition", layout.add(tail_slots * h_o * 4), "float32", (tail_slots, h_o)))
    if has_tail_tables and not scalar_transition:
        tail_slots = tail_choice.num_seqs * tail_choice.pieces
        regions.append(("tail_state_m", layout.add(tail_slots * h_o * d_k * d_k * 4), "float32", (tail_slots, h_o, d_k, d_k)))
    if has_tail_states:
        tail_slots = tail_choice.num_seqs * tail_choice.pieces
        regions.append(("tail_state_x", layout.add(tail_slots * h_o * d_v * d_k * 4), "float32", (tail_slots, h_o, d_v, d_k)))
    if has_ragged_states and scalar_transition:
        r_slots = piece_chain.piece_capacity(num_seqs=num_seqs, pieces=ragged_p, total_tokens=q_rows, batch_invariant=True)
        regions.append(("ragged_transition", layout.add(r_slots * h_o * 4), "float32", (r_slots, h_o)))
    if has_ragged_tables and not scalar_transition:
        r_slots = piece_chain.piece_capacity(num_seqs=num_seqs, pieces=ragged_p, total_tokens=q_rows, batch_invariant=True)
        regions.append(("ragged_state_m", layout.add(r_slots * h_o * d_k * d_k * 4), "float32", (r_slots, h_o, d_k, d_k)))
    if has_ragged_states:
        r_slots = piece_chain.piece_capacity(num_seqs=num_seqs, pieces=ragged_p, total_tokens=q_rows, batch_invariant=True)
        regions.append(("ragged_state_x", layout.add(r_slots * h_o * d_v * d_k * 4), "float32", (r_slots, h_o, d_v, d_k)))
    return Context(
        owner,
        layout,
        regions,
        pieces,
        unit_chunks,
        has_rows,
        has_tables,
        has_states=has_states,
        tail_key=tail_key,
        has_tail_tables=has_tail_tables,
        has_tail_states=has_tail_states,
        ragged_key=ragged_key,
        has_ragged_tables=has_ragged_tables,
        has_ragged_states=has_ragged_states,
    )
