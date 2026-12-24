# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FROST GDP engine: GDP / GDP_BWD nodes on the ``num_householder`` sub-token expansion (gate on sub-token 0, readout on
sub-token ``n - 1``).  ``gdn_engine.py`` builds the plans on the shared GDN kernels, routing the d_v = 64 backward (n > 1) to
the token-domain fork ``kernel/gdp_bprop_v64_f16.py``; the bprop summary reads compact q / dO at every d_v.
``GdpStepFrostEngine`` serves the ``call_invariant`` forward, whose rows do not depend on the call around a token, its
slot form (the ``open_chunk`` and ``positions`` operands) and the stateless form that stores the state each 64-token
block starts from (the ``train_states`` operand)."""

from __future__ import annotations

import cudnn
from cudnn import behavior_note
from cudnn.engines.base import BaseEngine, CompiledPlan

from ..graph_analyzer import analyze
from .engine import FrostLaPlan, frost_la_gate, summary_support_gates
from .gdn_engine import build_gdn, build_gdn_summary, gdn_support_gates
from .kernel.gdp_bprop_v64_config import MAX_EXPAND_NUM

STEP_D_QK, STEP_D_V, STEP_NUM_HOUSEHOLDER = 128, 64, 3


def operand_gate(engine: str, graph, facts) -> None:
    """A forward graph whose declared operands are not one call's is declined (``forward_operand_refusal``)."""
    if facts.is_bwd:
        return
    from .common.gdp_slot import forward_operand_refusal, node_ports

    (node,) = list(graph.nodes)
    refusal = forward_operand_refusal(node_ports(node), facts.num_householder)
    if refusal:
        raise NotImplementedError(f"{engine}: {refusal[1]}")


class GdpFrostEngine(BaseEngine):
    """FROST chunked-kernel backend for single-node GDP graphs (THD layout)."""

    name = "gdp_frost"
    behavior_notes = (behavior_note.RUNTIME_COMPILATION,)

    def check_support(self, graph) -> None:
        facts = graph._facts_for(analyze)
        frost_la_gate("GdpFrostEngine", facts, "GDP")
        if facts.call_invariant:
            raise NotImplementedError("GdpFrostEngine: call_invariant is served by gdp_step_frost, not by this engine")
        if facts.has_open_chunk or facts.has_num_accepted_tokens:
            raise NotImplementedError("GdpFrostEngine: open_chunk is served by gdp_step_frost under call_invariant, not by this engine")
        if facts.has_positions or facts.has_open_piece:
            raise NotImplementedError("GdpFrostEngine: positions and open_piece are served by gdp_step_frost under call_invariant, not by this engine")
        if facts.has_train_states:
            raise NotImplementedError("GdpFrostEngine: train_states is served by gdp_step_frost under call_invariant, not by this engine")
        if facts.d_qk not in (64, 128):
            raise NotImplementedError(f"GdpFrostEngine: q/k head dim must be 64 or 128, got {facts.d_qk}")
        if facts.d_v not in (64, 128):
            raise NotImplementedError(f"GdpFrostEngine: v head dim must be 64 or 128, got {facts.d_v}")
        if facts.is_bwd and facts.d_v == 64 and facts.num_householder > MAX_EXPAND_NUM[facts.d_qk]:
            raise NotImplementedError(
                f"GdpFrostEngine: the d_v = 64 backward keeps 2 * num_householder gate stages in shared memory: num_householder must be "
                f"<= {MAX_EXPAND_NUM[facts.d_qk]} at q/k head dim {facts.d_qk}, got {facts.num_householder}"
            )
        gdn_support_gates("GdpFrostEngine", facts)
        operand_gate("GdpFrostEngine", graph, facts)

    def build_plan(self, graph, plan, ctx=None) -> CompiledPlan:
        return FrostLaPlan(build_gdn(graph))


def step_support_gates(engine: str, facts) -> None:
    """The graphs whose forward has call-invariant rows: everything else is declined by name."""
    if not facts.call_invariant:
        raise NotImplementedError(f"{engine}: serves call_invariant=True only (gdp_frost serves the graph without it)")
    if facts.is_bwd:
        raise NotImplementedError(f"{engine}: forward only; call_invariant has no backward kernel")
    if not facts.batch_invariant:
        raise NotImplementedError(f"{engine}: call_invariant requires batch_invariant=True")
    if facts.d_qk != STEP_D_QK:
        raise NotImplementedError(f"{engine}: call_invariant requires q/k head dim {STEP_D_QK}, got {facts.d_qk}")
    if facts.d_v != STEP_D_V:
        raise NotImplementedError(f"{engine}: call_invariant requires v head dim {STEP_D_V}, got {facts.d_v}")
    if facts.num_householder != STEP_NUM_HOUSEHOLDER:
        raise NotImplementedError(f"{engine}: call_invariant requires num_householder = {STEP_NUM_HOUSEHOLDER}, got {facts.num_householder}")
    if facts.checkpoint_every_n_tokens:
        raise NotImplementedError(f"{engine}: call_invariant cannot combine with checkpoint_every_n_tokens (got {facts.checkpoint_every_n_tokens})")
    if facts.has_composed_summaries or facts.has_composed_state or facts.input_context or facts.output_context:
        raise NotImplementedError(f"{engine}: call_invariant cannot combine with context-parallel summaries or a context")
    if facts.has_open_chunk and not (facts.has_state_indices and facts.state_dtype == cudnn.data_type.FLOAT):
        raise NotImplementedError(f"{engine}: open_chunk requires an fp32 state pool addressed by state_indices, got state dtype {facts.state_dtype}")
    if facts.has_open_chunk and (not facts.has_positions or facts.use_qk_l2norm):
        raise NotImplementedError(f"{engine}: open_chunk requires positions and rows normalized by the caller (use_qk_l2norm off)")
    if facts.has_open_chunk and not facts.overwrite_initial_state:
        raise NotImplementedError(f"{engine}: open_chunk requires overwrite_initial_state: the state pool receives each sequence's state")
    if facts.has_open_piece and (facts.has_open_chunk or facts.has_num_accepted_tokens or not facts.has_positions):
        raise NotImplementedError(
            f"{engine}: open_piece is the carry of a span call: it requires positions and cannot combine with open_chunk or num_accepted_tokens"
        )
    if facts.has_positions and not facts.has_open_chunk:
        if not facts.has_open_piece or facts.has_state_indices or facts.state_dtype != cudnn.data_type.FLOAT:
            raise NotImplementedError(f"{engine}: a span call (positions without open_chunk) requires open_piece and an fp32 initial_state row per sequence")
        if facts.use_qk_l2norm or not facts.overwrite_initial_state:
            raise NotImplementedError(f"{engine}: a span call requires overwrite_initial_state and rows normalized by the caller (use_qk_l2norm off)")
        kind = next((getattr(dtype, "name", None) for port, dtype, _ in facts.slot_ports if port == "positions"), None)
        if kind not in ("INT32", "INT64"):
            raise NotImplementedError(f"{engine}: positions of a span call must be int32 or int64, got {kind}")
    if facts.has_num_accepted_tokens and not (facts.has_open_chunk and facts.num_accepted_tokens_dtype == cudnn.data_type.INT32):
        raise NotImplementedError(f"{engine}: num_accepted_tokens are the int32 counts of a window call on open_chunk slots")
    if facts.has_open_chunk:
        from .common.gdp_slot import slot_operand_refusal

        ports = {port: (getattr(dtype, "name", None), dims) for port, dtype, dims in facts.slot_ports}
        refusal = slot_operand_refusal(ports, facts.n_seq, facts.h_k, facts.h_v, facts.h_o)
        if refusal:
            raise NotImplementedError(f"{engine}: {refusal}")
    if facts.has_train_states and (facts.has_open_chunk or facts.has_state_indices or facts.state_dtype is not None):
        raise NotImplementedError(f"{engine}: train_states is written by a stateless call from the zero state: no initial_state, state pool or open_chunk")
    if facts.has_train_states and facts.train_states_dtype != cudnn.data_type.FLOAT:
        raise NotImplementedError(f"{engine}: train_states must be fp32, got {facts.train_states_dtype}")


class GdpStepFrostEngine(BaseEngine):
    """FROST backend for the single-node GDP forward under ``call_invariant``: three Householder steps at K = 128, V = 64."""

    name = "gdp_step_frost"
    behavior_notes = (behavior_note.RUNTIME_COMPILATION,)

    def check_support(self, graph) -> None:
        facts = graph._facts_for(analyze)
        frost_la_gate("GdpStepFrostEngine", facts, "GDP")
        step_support_gates("GdpStepFrostEngine", facts)
        gdn_support_gates("GdpStepFrostEngine", facts)
        operand_gate("GdpStepFrostEngine", graph, facts)

    def build_plan(self, graph, plan, ctx=None) -> CompiledPlan:
        return FrostLaPlan(build_gdn(graph))


class GdpSummaryFrostEngine(BaseEngine):
    """FROST summary backend for single-node GDP_SUMMARY and
    GDP_SUMMARY_BWD graphs on the ``num_householder``-expanded timeline."""

    name = "gdp_summary_frost"
    behavior_notes = (behavior_note.RUNTIME_COMPILATION,)

    def check_support(self, graph) -> None:
        facts = graph._facts_for(analyze)
        frost_la_gate("GdpSummaryFrostEngine", facts, "GDP_SUMMARY")
        if facts.d_qk not in (64, 128):
            raise NotImplementedError(f"GdpSummaryFrostEngine: k head dim must be 64 or 128, got {facts.d_qk}")
        if facts.d_v not in (64, 128):
            raise NotImplementedError(f"GdpSummaryFrostEngine: v head dim must be 64 or 128, got {facts.d_v}")
        checkpoint = facts.checkpoint_every_n_tokens
        if checkpoint and checkpoint % 64 != 0:
            raise NotImplementedError(f"GdpSummaryFrostEngine: checkpoint_every_n_tokens must be a positive multiple of 64 (got {checkpoint})")
        summary_support_gates("GdpSummaryFrostEngine", facts, graph)

    def build_plan(self, graph, plan, ctx=None) -> CompiledPlan:
        return FrostLaPlan(build_gdn_summary(graph))
