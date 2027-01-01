# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FROST GDN engine: GDN / GDN_BWD nodes on the chunked prefill and backward kernels (SM100 / SM103 / SM107, bf16/fp16); the
backward regenerates the checkpoint series with the recompute kernel when the graph carries none.  Long sequences on few
(sequence, head) tiles run as an exact piece chain (``common/piece_chain.py``) or as the decay-warmup split-K.
GDP/GDP_BWD nodes run on the ``num_householder``-expanded timeline."""

from __future__ import annotations

import math
from operator import itemgetter
import cudnn
from cudnn import cpp_launcher
from cudnn.engines.base import BaseEngine, CompiledPlan, require_stream

from cudnn.frost.buffers import current_sm, data_ptr, dense_span, dtype_name, is_contiguous
from cudnn.frost.device import compute_capability, current_device, multiprocessor_count
from cudnn.frost.workspace import WorkspaceLayout, carve_plan
from ..graph_analyzer import BUFFER_NAME_FROM_CUDNN, analyze, qk_l2norm_eps
from .common.context import backward_context, forward_apply_context, forward_context
from .common.gdp_slot import block_start_rows
from .common.host import family_slots
from .engine import (
    DTYPE_NAMES,
    FrostLaPlan,
    LevelFacts,
    OutputFirstFacts,
    context_gate,
    frost_la_gate,
    level_plan_refusal,
    output_first_refusal,
    summary_support_gates,
)

NO_TYPE = " (the pack reads no element type from its producer)"
TMA_PORTS = frozenset({"q", "k", "v", "O", "dO", "dQ", "dK", "dV", "state_checkpoints", "initial_state", "final_state"})
SM90 = 90  # Hopper: GDN forward runs the sm90 kernel (frost/hopper/gdn_plan.py)


def type_name(code_bits) -> str:
    code, bits = code_bits
    if (code, bits) in DTYPE_NAMES:
        return DTYPE_NAMES[(code, bits)]
    return f"{('int', 'uint')[code]}{bits}" if code in (0, 1) else f"a {bits}-bit type of DLPack code {code}"


def dense_rows(t) -> bool:
    """Whether the rows of a sub-token operand (``[tokens, n, heads, dim]`` or ``[tokens * n, heads, dim]``) lie back to back."""
    strides, expect = tuple(int(stride) for stride in t.stride()), 1
    for extent, stride in zip(reversed(t.shape), reversed(strides)):
        if int(extent) > 1 and stride != expect:
            return False
        expect *= int(extent)
    return True


def check_train_states_binding(plan_name, views, index, shape, others) -> None:
    """Refuse a bound ``train_states`` buffer the state stores cannot take: fp32 of the declared shape, rows back to
    back from a 16-byte aligned address, sharing no byte with another operand of the node (``others``: name, index)."""
    states = views[index]
    low, strides = states.data_ptr(), states.stride()
    if dtype_name(states) != "float32" or list(states.shape) != shape or not is_contiguous(shape, strides) or low % 16:
        raise ValueError(
            f"{plan_name}: train_states must be bound to a contiguous, 16-byte aligned float32 buffer of the declared shape {shape}; got "
            f"{dtype_name(states)} {list(states.shape)}, strides {list(strides)}, address % 16 = {low % 16}"
        )
    high = low + 4 * states.numel()
    for name, slot in others:
        other = views[slot]
        start = other.data_ptr()
        if start < high and low < start + dense_span(other.shape, other.stride()) * other.element_size():
            raise ValueError(f"{plan_name}: train_states must not share bytes with {name}: the forward writes the buffer while it reads or writes {name}")


def build_gdn(graph):
    """Import the kernel module (pulls in the Cutlass primitives) and wrap the
    single node; cute.compile is cached inside the kernel per static config and
    runs on first execute, when the real buffers are known."""
    nodes = list(graph.nodes)
    if len(nodes) != 1 or getattr(nodes[0].node_type, "name", None) not in ("GDN", "GDN_BWD", "GDP", "GDP_BWD"):
        raise ValueError("build_gdn: graph does not contain exactly one GDN/GDN_BWD/GDP/GDP_BWD node")
    node = nodes[0]
    gdp_v64_bwd = node.node_type.name == "GDP_BWD" and int(node.inputs["v"].dim[-1]) == 64 and int(node.params.get("num_householder", 1) or 1) > 1
    if node.node_type.name in ("GDN_BWD", "GDP_BWD"):
        from .kernel import gdn_recompute_f16 as recompute_module

        if gdp_v64_bwd:
            from .kernel import gdp_bprop_v64_f16 as bwd_module
        else:
            from .kernel import gdn_bprop_f16 as bwd_module

        return CompiledGdnBwd(node, bwd_module, recompute_module)
    if node.node_type.name == "GDN" and current_sm() == SM90:
        # Hopper: the sm90 kernel (frost/hopper), the same plan and workspace contract as the Blackwell one
        from .hopper.gdn_plan import build_gdn_sm90

        return build_gdn_sm90(graph)
    from .kernel import gdn_prefill_f16 as kernel_module

    return CompiledGdn(node, kernel_module)


def gdn_support_gates(engine: str, facts) -> None:
    """The GDN kernel family's dtype/attribute gates, shared with the GDP engine."""
    if facts.is_bwd and facts.input_context and not facts.context_from_forward:
        context_gate(engine, facts, b_t=64, expand_num=facts.num_householder)
    checkpoint = facts.checkpoint_every_n_tokens
    checkpoint_dtypes = (cudnn.data_type.FLOAT, facts.io_dtype)
    if not facts.is_bwd:
        checkpoint_dtypes = checkpoint_dtypes + (cudnn.data_type.FP8_E4M3, cudnn.data_type.FP8_E5M2)
    if checkpoint and checkpoint % 64 != 0:
        raise NotImplementedError(f"{engine}: checkpoint_every_n_tokens must be a positive multiple of 64 (got {checkpoint})")
    if not facts.gates_at_ho:
        raise NotImplementedError(f"{engine}: g/beta must carry HO = max(q, v) heads ({facts.h_o})")
    if facts.has_state_indices:
        if facts.state_indices_dtype not in (cudnn.data_type.INT32, cudnn.data_type.INT64):
            raise NotImplementedError(f"{engine}: 'state_indices' must be int32 or int64, got {facts.state_indices_dtype}")
        if facts.is_bwd:
            raise NotImplementedError(f"{engine}: 'state_indices' is a forward-only pool addressing mode")
    state_dtypes = (cudnn.data_type.FLOAT, cudnn.data_type.BFLOAT16, cudnn.data_type.HALF)
    beta_wants = (cudnn.data_type.FLOAT, facts.io_dtype)
    if facts.beta_dtype not in beta_wants + (None,):
        raise NotImplementedError(f"{engine}: 'beta' must be {' or '.join(str(w) for w in beta_wants)}, got {facts.beta_dtype}")
    gate_param_dtypes = (cudnn.data_type.FLOAT, cudnn.data_type.BFLOAT16, cudnn.data_type.HALF)
    for port, got in (("a_log", facts.a_log_dtype), ("dt_bias", facts.dt_bias_dtype)):
        if got not in gate_param_dtypes + (None,):
            raise NotImplementedError(f"{engine}: '{port}' must be fp32/bf16/fp16, got {got}")
    fp8 = (cudnn.data_type.FP8_E4M3, cudnn.data_type.FP8_E5M2)
    forward_state_dtypes = state_dtypes if facts.is_bwd else state_dtypes + fp8
    for port, got in (("initial_state", facts.state_dtype), ("final_state", facts.final_state_dtype)):
        if got not in forward_state_dtypes + (None,):
            raise NotImplementedError(f"{engine}: '{port}' must be fp32/bf16/fp16 (fp8 in a forward graph), got {got}")
    if not facts.state_pair_match:
        raise NotImplementedError(f"{engine}: initial_state and final_state dtypes must match")
    if facts.is_bwd:
        for port, got, want in (("d_a_log", facts.d_a_log_dtype, facts.a_log_dtype), ("d_dt_bias", facts.d_dt_bias_dtype, facts.dt_bias_dtype)):
            if got not in (want, None):
                raise NotImplementedError(f"{engine}: '{port}' must match its parameter dtype ({want}), got {got}")
        state_grad_want = facts.state_dtype if facts.state_dtype is not None else cudnn.data_type.FLOAT
        for port, got in (("d_final_state", facts.d_final_state_dtype), ("d_initial_state", facts.d_initial_state_dtype)):
            if got not in (state_grad_want, None):
                raise NotImplementedError(f"{engine}: '{port}' must match the state dtype ({state_grad_want}), got {got}")
        if facts.wants_d_initial_state and facts.d_initial_state_dtype is None:
            raise NotImplementedError(f"{engine}: 'd_initial_state' must mirror initial_state ({state_grad_want}), got an unset dtype")
        if facts.dg_dtype not in (facts.g_dtype, None):
            raise NotImplementedError(f"{engine}: 'dG' must match 'g' ({facts.g_dtype}), got {facts.dg_dtype}")
        if facts.do_dtype not in (facts.io_dtype, None):
            raise NotImplementedError(f"{engine}: 'dO' must match the io dtype ({facts.io_dtype}), got {facts.do_dtype}")
        if facts.io_dtype is not None and facts.state_checkpoints_dtype not in checkpoint_dtypes + (None,):
            raise NotImplementedError(
                f"{engine}: 'state_checkpoints' must be {' or '.join(str(w) for w in checkpoint_dtypes)}, got {facts.state_checkpoints_dtype}"
            )
        if facts.dbeta_dtype not in (facts.beta_dtype, None):
            raise NotImplementedError(f"{engine}: 'dBeta' must match 'beta' ({facts.beta_dtype}), got {facts.dbeta_dtype}")
    elif facts.io_dtype is not None and facts.state_checkpoints_out_dtype not in checkpoint_dtypes + (None,):
        raise NotImplementedError(
            f"{engine}: 'state_checkpoints' must be {' or '.join(str(w) for w in checkpoint_dtypes)}, got {facts.state_checkpoints_out_dtype}"
        )


class GdnFrostEngine(BaseEngine):
    """FROST chunked-kernel backend for single-node GDN graphs (THD layout); the default GDN engine on SM100 / SM103 / SM107.
    On SM90 it runs the sm90 kernel (``frost/hopper``: forward, bf16, head dim 128) under the same plan; it declines
    elsewhere so ranking falls back to ``GdnCuTileEngine``."""

    name = "gdn_frost"
    behavior_notes = (cudnn.behavior_note.RUNTIME_COMPILATION,)

    def check_support(self, graph) -> None:
        facts = graph._facts_for(analyze)
        if current_sm() == SM90:
            from .hopper.gdn_plan import check_support_sm90

            check_support_sm90("GdnFrostEngine", graph, facts)
            return
        frost_la_gate("GdnFrostEngine", facts, "GDN")
        if facts.d_qk not in (64, 128):
            raise NotImplementedError(f"GdnFrostEngine: q/k head dim must be 64 or 128, got {facts.d_qk}")
        if facts.d_v not in (64, 128):
            raise NotImplementedError(f"GdnFrostEngine: v head dim must be 64 or 128, got {facts.d_v}")
        gdn_support_gates("GdnFrostEngine", facts)

    def build_plan(self, graph, plan, ctx=None) -> CompiledPlan:
        return FrostLaPlan(build_gdn(graph))


class CompiledGdn:
    """Compiled FROST GDN / GDP plan over the resolved node buffers.  ``choose_pieces`` and ``is_dv_split`` fix the scheme at build: ``uncut``
    (one item per sequence and head), ``warmup`` (decay-warmup split-K), ``dv_split`` (two uncut items per sequence and head,
    each owning half of d_v) or ``chain`` (per-piece H and M from the fused summary, an fp32 state chain seeding every piece,
    the prefill over the pieces as independent sequences).  The chunk factor T comes from the T pass in chain
    plans and in ``call_invariant`` plans.  A ``call_invariant`` plan runs uncut items while its call holds at most
    ``ANCHOR_HI`` tokens and otherwise the chain over the anchored piece table (``piece_chain.anchor_slots``: fixed token
    positions of a sequence, so the bytes do not depend on the batch).  With fp32 states that plan is split: a sequence's
    first slot runs as the uncut item, and the chain behind it starts from the state that item stored.  With states of
    another type, and for one sequence past ``ANCHOR_SWITCH`` tokens that does not fill the device, chain H of a
    sequence's first slot continues its initial state.  A ``train_states`` plan stays uncut at any size (its rows are
    placed per sequence), and ``kernel/gdp_train_refuse_f16.py`` refuses a sequence past ``TRAIN_MAX_TOKENS``, where the
    uncut bytes leave the anchored ones.  A ``call_invariant`` GDP node with the
    ``open_chunk`` and ``positions`` operands runs as one such forward (two where the call's k or v rows are spaced apart) between the two kernels of
    ``kernel/gdp_open_chunk_f16.py``, every one placed by a sequence plan those kernels write on the device; over rows
    of the long size the tokens behind the open block run the carried chain instead.  A GDP plan is built only for
    operands declared as one call's (``forward_operand_refusal``); on every ``call_invariant`` plan ``run`` refuses an
    operand of another shape than the plan's (a slot or span call: ``slot_call_refusal``), and ``check_producers``
    an ``O`` the pack reads in another element type than q's, whatever type its port carries, another element type
    of an operand on these plans and on the anchored ones, and shape overrides that change a shape.
    A GDN plan that overwrites its initial state, without a context port and without ``batch_invariant``, carries the
    length-rule chain group only where ``chain_group_pays``, and keeps a chain, whole-batch or tail, only where ``chain_pays``
    against the scheme it would run instead; a whole-batch chain whose scheme below would carry the chain group stays."""

    tma_ports = TMA_PORTS

    def __init__(self, node, kernel_module):
        from .common.piece_chain import (
            ANCHOR_HI,
            ANCHOR_SWITCH,
            DV_SPLIT_TILES,
            TRAIN_MAX_TOKENS,
            anchor_capacity,
            anchor_inner_capacity,
            anchor_slots,
            anchor_summary_capacity,
            chain_group_pays,
            chain_pays,
            chain_rows_per_cta,
            choose_pieces,
            is_dv_split,
            piece_capacity,
            piece_table_layout,
            ragged_pieces,
            split_table_words,
        )
        from cuda.bindings.driver import CUstream

        from .kernel.gdn_chain_forward_f16 import CHAIN_FORWARD_BUFFERS, build_chain_forward, run_chain_forward
        from .kernel.gdn_warmup_forward_f16 import TAIL_BUFFERS, build_warmup_forward, run_warmup_forward
        from .common.split_k import WORK_ITEM_FIELDS, compute_ideal_chunks, level_scheduler_words, max_work_items, split_scratch_rows
        from .common.tail import GATE_WORDS, choose_tail

        self.node = node
        self.chain_rows_per_cta = chain_rows_per_cta
        self.warmup_launch = None
        self.tail_buffer_names = TAIL_BUFFERS
        self.build_warmup_forward = build_warmup_forward
        self.run_warmup_forward = run_warmup_forward
        self.build_chain_forward = build_chain_forward
        self.run_chain_forward = run_chain_forward
        self.chain_launch = None
        self.chain_buffer_names = CHAIN_FORWARD_BUFFERS
        self.stream_type = CUstream
        self.plan_name = "GdpFrostEngine (GDP)" if node.node_type.name == "GDP" else "GdnFrostEngine (GDN)"
        self.call_invariant = bool(node.params.get("call_invariant", False))
        if self.call_invariant:
            self.plan_name = "GdpStepFrostEngine (GDP)"
        if node.node_type.name == "GDP":  # the launches index every operand by q, v and cu_seqlens
            from .common.gdp_slot import node_refusal

            refusal = node_refusal(node)
            if refusal:
                raise ValueError(f"{self.plan_name}: {refusal[1]}")
        self.device = current_device()
        self.num_householder = int(node.params.get("num_householder", 1) or 1)
        self.expand_num = self.num_householder
        self.use_qk_l2norm = bool(node.params.get("use_qk_l2norm", False))
        self.qk_l2norm_eps = qk_l2norm_eps(node.params)
        scale = node.params.get("scale")
        self.scale = float(scale) if scale is not None else 1.0 / math.sqrt(node.inputs["q"].dim[-1])
        self.safe_gate = bool(node.params.get("safe_gate", False))
        self.log_gate = (node.params.get("gate_domain") or "log") == "log"
        self.use_beta_sigmoid = bool(node.params.get("use_beta_sigmoid", False))
        self.allow_neg_eigval = bool(node.params.get("allow_neg_eigval", False))

        q, v, g = node.inputs["q"], node.inputs["v"], node.inputs["g"]
        self.b_t = kernel_module.CFG.B_T
        k_dim = node.inputs["k"].dim
        total = k_dim[0] * k_dim[1] if len(k_dim) == 4 else k_dim[0]
        HK = k_dim[-2]
        HO = g.dim[1]
        HQ = q.dim[1]
        K = q.dim[2]
        V = v.dim[-1]
        self.io_name = "float16" if q.get_data_type().name == "HALF" else "bfloat16"
        self.cu_name = "int32" if node.inputs["cu_seqlens"].get_data_type().name == "INT32" else "int64"
        B = node.inputs["cu_seqlens"].dim[0] - 1
        self.has_final_state = "final_state" in node.outputs
        self.checkpoint = int(node.params.get("checkpoint_every_n_tokens", 0) or 0)
        self.checkpoint_after_block = bool(node.params.get("checkpoint_after_block", False))
        self.has_state_checkpoints = "state_checkpoints" in node.outputs
        self.has_context = bool(node.params.get("input_context", False))
        self.context = (
            forward_context(self.plan_name, total=total, h_k=HK, d_k=K, io_name=self.io_name, use_qk_l2norm=self.use_qk_l2norm) if self.has_context else None
        )
        self.context_size = self.context.size if self.has_context else 0
        self.has_k_normalized = self.has_context
        self.batch_invariant = bool(node.params.get("batch_invariant", False))
        self.overwrite_initial_state = bool(node.params.get("overwrite_initial_state", False))
        self.num_sm = multiprocessor_count(self.device)
        self.n_heads_out = HO
        self.dim_v, self.dim_k = V, K
        self.num_seqs = B
        self.q_rows = total // self.expand_num
        self.pieces, self.unit_chunks = choose_pieces(
            num_seqs=B,
            heads_out=HO,
            num_sm=self.num_sm,
            total_tokens=self.q_rows,
            b_t=self.b_t,
            cadence_tokens=self.checkpoint,
            batch_invariant=self.batch_invariant,
            expand_num=self.expand_num,
        )
        dv_split = not self.batch_invariant and is_dv_split(
            num_seqs=B,
            heads_out=HO,
            dim_v=V,
            num_sm=self.num_sm,
            total_tokens=self.q_rows,
            b_t=self.b_t,
            expand_num=self.expand_num,
            unit_chunks=self.unit_chunks,
            uncut=self.overwrite_initial_state,
        )
        # A context port fixes the pieces by the shared rule (common/context.py) and batch_invariant by the length rule.  A plan
        # that does not overwrite its initial state runs the split-K table below the chain, whose pace follows the gates, and
        # keeps the shared rule too.  Every other GDN forward chains only where the chain beats the plan it would run instead.
        by_shape = self.batch_invariant or self.has_context or node.params.get("output_context", False)
        chain_by_cost = self.expand_num == 1 and self.overwrite_initial_state and not by_shape
        chain_group = 0
        if not self.batch_invariant and "preceding_state_update" not in node.inputs and "composed_initial_state" not in node.inputs:
            chain_group = ragged_pieces(heads_out=HO, num_sm=self.num_sm, total_tokens=self.q_rows)
            group = dict(pieces=chain_group, num_seqs=B, heads_out=HO, num_sm=self.num_sm, total_tokens=self.q_rows)
            if chain_group and chain_by_cost and not chain_group_pays(**group):
                chain_group = 0
        # chain_pays reads the chain against a plan without the chain group, so a chain whose plan below would carry one stays.
        if self.pieces and chain_by_cost and not chain_group and not chain_pays(pieces=self.pieces, num_seqs=B, total_tokens=self.q_rows, split=dv_split):
            self.pieces = 0
        self.open_chunk = "open_chunk" in node.inputs
        # a span call: positions without slots, every sequence a run of tokens from a block boundary (run_span)
        self.span = "positions" in node.inputs and not self.open_chunk
        # call_invariant: uncut while no sequence can pass the anchored schedule's first boundary, and for train_states (rows per sequence)
        self.anchored = self.call_invariant and not self.open_chunk and not self.span and "train_states" not in node.inputs and self.q_rows > ANCHOR_HI
        if self.call_invariant:
            self.pieces = anchor_slots(0, self.q_rows) if self.anchored else 0
        # the split form carries a sequence's state from its first slot to the chain in fp32 (a final state has the seed's type)
        final_type = node.outputs["final_state"].get_data_type() if self.has_final_state else None
        fp32_states = ("initial_state" not in node.inputs or node.inputs["initial_state"].get_data_type().name == "FLOAT") and (
            final_type is None or final_type.name == "FLOAT"
        )
        # a first piece runs apart where the device is full or the pieces behind it are short (the same bytes either way)
        full = self.q_rows * HO >= ANCHOR_HI * self.num_sm
        self.apart_end = (1 << 31) - 1 if full else ANCHOR_SWITCH
        self.split_first = self.anchored and fp32_states and (full or B > 1 or self.q_rows <= ANCHOR_SWITCH)
        self.declared = {}
        self.o_type = self.o_port = (0, 0)  # q's (code, bits), which the kernels write, and what the graph gives O's port
        if self.call_invariant:
            from cudnn.datatypes import _dlpack_code_bits

            for name, tensor in (*node.inputs.items(), *node.outputs.items()):
                shape = tuple(int(d) for d in tensor.dim)
                if shape and all(d >= 0 for d in shape):
                    self.declared[name] = (shape, tuple(_dlpack_code_bits(tensor.get_data_type())))
            self.declared.setdefault("O", ((self.q_rows, HO, V), (0, 0)))
            # O has q's type whatever its port carries; a final state without a type the width of the seed (fp32 without one)
            self.o_port, self.o_type = self.declared["O"][1], tuple(_dlpack_code_bits(q.get_data_type()))
            self.declared["O"] = (self.declared["O"][0], self.o_type)
            seed = node.inputs.get("initial_state")
            if "final_state" in self.declared and self.declared["final_state"][1] == (0, 0):
                kind = seed.get_data_type() if seed is not None else cudnn.data_type.FLOAT
                self.declared["final_state"] = (self.declared["final_state"][0], (-1, _dlpack_code_bits(kind)[1]))
        self.row_families = None
        self.long_slots = False
        self.rest_pieces = 0
        self.chain = self.pieces > 0
        self.dv_split = not self.chain and dv_split
        self.split = not self.chain and not self.dv_split and not self.batch_invariant and not self.overwrite_initial_state
        self.tiles_per_head = DV_SPLIT_TILES if self.dv_split else 1
        self.tail = None
        self.ragged_pieces = 0 if self.chain else chain_group
        if not self.chain and not self.dv_split and not self.batch_invariant:
            self.tail = choose_tail(
                num_seqs=B,
                heads_out=HO,
                num_sm=self.num_sm,
                total_tokens=self.q_rows,
                b_t=self.b_t,
                cadence_tokens=self.checkpoint,
                expand_num=self.expand_num,
                dim_v=V,
            )
            if self.tail is not None and self.tail.batch_base == 0 and ("preceding_state_update" in node.inputs or "composed_initial_state" in node.inputs):
                self.tail = None
            chain_tail = self.tail is not None and not self.tail.dv_split
            if chain_tail and chain_by_cost and not chain_pays(pieces=self.tail.pieces, num_seqs=B, total_tokens=self.q_rows, tail=True):
                self.tail = None
        # The levelled table (level_plan_refusal); everything else keeps the plan above.  Where the levelled table is taken it
        # runs the whole batch: it ranks above the tail, which is dropped there.
        if self.call_invariant and (self.chain != self.anchored or self.dv_split or self.split or self.tail is not None or self.ragged_pieces):
            raise ValueError(f"{self.plan_name}: call_invariant runs uncut items or the anchored chain of pieces (batch_invariant, no other scheme)")
        self.level_group = HO // HK if HK and HO % HK == 0 else 1
        scheme = "chain" if self.chain else "dv_split" if self.dv_split else "warmup" if self.split else "uncut"
        state_in_place = bool(
            self.overwrite_initial_state
            and self.has_final_state
            and "initial_state" in node.inputs
            and node.inputs["initial_state"].get_data_type().name == "FLOAT"
        )
        folded_seed = "preceding_state_update" in node.inputs or "composed_initial_state" in node.inputs
        self.level_refusal = level_plan_refusal(
            kernel_module,
            LevelFacts(
                io_name=self.io_name,
                dim_k=K,
                dim_v=V,
                heads_out=HO,
                heads_key=HK,
                num_seqs=B,
                rows=self.q_rows,
                b_t=self.b_t,
                num_sm=self.num_sm,
                compute_capability=compute_capability(self.device),
                expand_num=self.expand_num,
                scheme=scheme,
                batch_invariant=self.batch_invariant,
                tail_pieces=self.tail.pieces if self.tail is not None and not self.tail.dv_split else 0,
                ragged_pieces=bool(self.ragged_pieces),
                state_in_place=state_in_place,
                folded_seed=folded_seed,
                checkpoints=bool(self.checkpoint or self.has_state_checkpoints),
                context=bool(node.params.get("output_context", False)),
            ),
        )
        self.level_plan = self.level_refusal is None
        if self.level_plan:
            self.tail = None
        # The prefill kernel's output-first order (output_first_refusal): the same bytes, taken where it measured faster.
        self.output_first_refusal = output_first_refusal(
            OutputFirstFacts(
                compute_capability=compute_capability(self.device),
                num_seqs=B,
                rows=self.q_rows,
                scheme=scheme,
                expand_num=self.expand_num,
                state_in_place=state_in_place and not folded_seed,
                checkpoints=bool(self.checkpoint or self.has_state_checkpoints),
                tail=self.tail is not None or bool(self.ragged_pieces),
                context=bool(self.has_context or node.params.get("output_context", False)),
                open_chunk="open_chunk" in node.inputs,
                io_name=self.io_name,
                dim_k=K,
            )
        )
        self.output_first = self.output_first_refusal is None
        self.uncut_launch = None
        self.length_rule = self.chain and self.batch_invariant
        self.num_pieces = piece_capacity(num_seqs=B, pieces=self.pieces, total_tokens=self.q_rows, batch_invariant=self.batch_invariant) if self.chain else B
        if self.anchored:
            self.num_pieces = anchor_capacity(num_seqs=B, total_tokens=self.q_rows)
        self.tinv_pass = self.chain or self.call_invariant
        self.window = "num_accepted_tokens" in node.inputs  # a slot call that may start behind tokens its slots hold
        if self.window and not self.open_chunk:
            raise ValueError(f"{self.plan_name}: num_accepted_tokens are the counts of a window call on open_chunk slots")
        self.train_states = "train_states" in node.inputs
        if self.train_states and not (self.call_invariant and not self.open_chunk and "initial_state" not in node.inputs):
            raise ValueError(f"{self.plan_name}: train_states is written by a call_invariant forward from the zero state, without slots")
        if self.train_states:
            self.train_shape = [int(d) for d in node.inputs["train_states"].dim]
            need = block_start_rows(self.q_rows, B)
            if self.train_shape[1:] != [HO, V, K] or self.train_shape[0] < need:
                raise ValueError(
                    f"{self.plan_name}: train_states must be [rows, {HO}, {V}, {K}] with rows >= {need}, the block starts of "
                    f"{self.q_rows} tokens in {B} sequences; got {self.train_shape}"
                )
        # from the second boundary on the uncut bytes are not the anchored plan's: the device refuses such a sequence
        self.train_refuse = self.train_states and self.q_rows > TRAIN_MAX_TOKENS
        self.refuse_launch = None
        self.heads_k, self.heads_v = HK, int(v.dim[-2])
        # tokens a forward of an open_chunk plan may hold: each sequence's open block and the call's own tokens
        factor_tokens = self.q_rows + 64 * B if self.open_chunk else self.q_rows
        self.output_context = bool(node.params.get("output_context", False))
        has_preceding = "preceding_state_update" in node.inputs or "composed_initial_state" in node.inputs
        if self.output_context:
            from .kernel import gdn_tinv_f16 as tinv_module

            self.context = forward_apply_context(
                self.plan_name,
                normalized_rows=True,
                chunk_factors=True,
                total=total,
                num_householder=self.num_householder,
                num_seqs=B,
                h_q=HQ,
                h_k=HK,
                h_o=HO,
                d_k=K,
                d_v=V,
                b_t=self.b_t,
                io_name=self.io_name,
                num_sm=self.num_sm,
                cadence_tokens=self.checkpoint,
                batch_invariant=self.batch_invariant,
                use_qk_l2norm=self.use_qk_l2norm,
                tinv_rows=tinv_module.tinv_rows,
                has_preceding=has_preceding,
                save_piece_states=True,
            )
            self.context_size = self.context.size
            self.has_context = self.context_size > 0
        self.output_normalized_rows = self.output_context and self.context.has_rows
        self.output_chunk_factors = self.output_context and self.context.has_tables
        self.output_piece_transitions = self.output_context and self.context.has_tables
        self.output_piece_states = self.output_piece_transitions and self.context.has_states
        self.output_tail_transitions = self.output_context and self.tail is not None and not self.tail.dv_split and self.context.has_tail_tables
        self.output_tail_states = self.output_tail_transitions and self.context.has_tail_states
        self.output_ragged_transitions = self.output_context and bool(self.ragged_pieces) and self.context.has_ragged_tables
        self.output_ragged_states = self.output_ragged_transitions and self.context.has_ragged_states

        layout = WorkspaceLayout()
        from .common.host import tensormap_workspace_bytes

        regions = []
        if self.chain:
            self.n_tiles = self.num_pieces * HO
            self.work_item_rows = self.n_tiles
            self.ideal = None
            self.tensormap_words = tensormap_workspace_bytes(kernel_module, self.num_pieces, self.num_householder) // 8
            off_scheduler = layout.add(24)
            regions += [
                ("scheduler_prefill", off_scheduler, "int32", (2,)),
                ("scheduler_h", off_scheduler + 8, "int32", (2,)),
                ("scheduler_m", off_scheduler + 16, "int32", (2,)),
                ("scheduler_all", off_scheduler, "int32", (6,)),
                ("tensormaps", layout.add(self.tensormap_words * 8), "int64", (self.tensormap_words,)),
                ("work_items", layout.add(self.work_item_rows * WORK_ITEM_FIELDS * 4), "int32", (self.work_item_rows, WORK_ITEM_FIELDS)),
            ]
            from .kernel import gdn_summary_f16 as summary_module

            self.fused_tensormap_words = tensormap_workspace_bytes(summary_module, self.num_pieces, self.num_householder) // 8
            regions.append(("fused_tensormaps", layout.add(self.fused_tensormap_words * 8), "int64", (self.fused_tensormap_words,)))
            table = piece_table_layout(B, self.pieces, HO, capacity=self.num_pieces)
            off_piece_table = layout.add(table.nbytes)
            regions += [
                ("main_rows", off_piece_table + table.main_rows, "int32", (B + 1,)),
                ("summary_rows", off_piece_table + table.summary_rows, "int32", (B + 1,)),
                ("cu_pieces", off_piece_table + table.cu_pieces, "int32", (self.num_pieces + 1,)),
                ("main_count", off_piece_table + table.main_count, "int32", (1,)),
                ("summary_count", off_piece_table + table.summary_count, "int32", (1,)),
                ("work_items_summary", layout.add(table.item_rows * WORK_ITEM_FIELDS * 4), "int32", (table.item_rows, WORK_ITEM_FIELDS)),
            ]
            # the anchored table summarizes no sequence's last slot: H and M hold a row per summarized slot
            summaries = anchor_summary_capacity(total_tokens=self.q_rows) if self.anchored else self.num_pieces
            regions.append(("state_h", layout.add(summaries * HO * V * K * 4), "float32", (summaries, HO, V, K)))
            if not self.output_piece_transitions:
                regions.append(("state_m", layout.add(summaries * HO * K * K * 4), "float32", (summaries, HO, K, K)))
            if not self.output_piece_states:
                # the split form: one entry state per slot that is not its sequence's first
                entries = summaries if self.split_first else self.num_pieces
                regions.append(("state_x", layout.add(entries * HO * V * K * 4), "float32", (entries, HO, V, K)))
            if self.split_first:
                words = split_table_words(num_seqs=B, pieces=self.num_pieces, chains=summaries)
                regions += [
                    ("split_tables", layout.add(words * 4, align=16), "int32", (words,)),
                    ("work_items_first", layout.add(B * HO * WORK_ITEM_FIELDS * 4, align=16), "int32", (B * HO, WORK_ITEM_FIELDS)),
                ]
        else:
            # a sequence plan's forward keeps a second set of maps behind the first (the rows behind a sequence's first block)
            self.tensormap_words = (2 if self.open_chunk else 1) * (tensormap_workspace_bytes(kernel_module, B, self.num_householder) // 8)
            regions.append(("tensormaps", layout.add(self.tensormap_words * 8), "int64", (self.tensormap_words,)))
            # the levelled table: a level word per CTA behind the two ticket words
            scheduler_words = level_scheduler_words(self.num_sm) if self.level_plan else 2
            regions.append(("scheduler", layout.add(4 * scheduler_words), "int32", (scheduler_words,)))
            self.n_tiles = B * HO * self.tiles_per_head
            if self.split:
                self.ideal = compute_ideal_chunks(total, HO, self.num_sm, self.b_t)
                self.work_item_rows = max_work_items(total, B, HO, self.ideal, self.b_t, self.num_sm)
            else:
                self.ideal = None
                # the levelled table: one more row per share border that cuts a tile, at most num_sm - 1
                self.work_item_rows = self.n_tiles + (self.num_sm - 1 if self.level_plan else 0)
            regions.append(("work_items", layout.add(self.work_item_rows * WORK_ITEM_FIELDS * 4), "int32", (self.work_item_rows, WORK_ITEM_FIELDS)))
            regions.append(("work_count", layout.add(4), "int32", (1,)))
            if self.level_plan:
                # the levelled table's order entries, one per work-item row
                regions.append(("level_order", layout.add(self.work_item_rows * 4), "int32", (self.work_item_rows,)))
            if self.tail is not None or self.ragged_pieces:
                off_gate = layout.add(4 * GATE_WORDS, align=16)
                regions += [("gate", off_gate, "int32", (GATE_WORDS,)), ("ragged_enable", off_gate + 8, "int32", (1,))]
            if self.split:
                self.chunk_scratch_rows = split_scratch_rows(total, B, HO, self.b_t)
                regions.append(("item_scratch", layout.add(self.work_item_rows * WORK_ITEM_FIELDS * 4), "int32", (self.work_item_rows, WORK_ITEM_FIELDS)))
                regions.append(("chunk_scratch", layout.add(self.chunk_scratch_rows * HO * 4), "float32", (self.chunk_scratch_rows, HO)))
        if self.tail is not None and self.tail.dv_split:
            tail = self.tail
            self.tail_ctas = tail.tiles * DV_SPLIT_TILES
            self.tail_item_base = tail.prefix_tiles * DV_SPLIT_TILES
            tail_words = tensormap_workspace_bytes(kernel_module, B, self.num_householder) // 8
            regions += [
                ("tail_tensormaps", layout.add(tail_words * 8), "int64", (tail_words,)),
                ("tail_scheduler", layout.add(8), "int32", (2,)),
                ("tail_work_items", layout.add(self.tail_ctas * WORK_ITEM_FIELDS * 4), "int32", (self.tail_ctas, WORK_ITEM_FIELDS)),
                ("tail_work_count", layout.add(4), "int32", (1,)),
            ]
        elif self.tail is not None:
            from .kernel import gdn_summary_f16 as tail_summary_module
            from .kernel import gdn_tinv_f16 as tail_tinv_module

            tail = self.tail
            self.tail_pieces_total = tail.num_seqs * tail.pieces
            tail_tiles = self.tail_pieces_total * HO
            tail_words = tensormap_workspace_bytes(kernel_module, self.tail_pieces_total, self.num_householder) // 8
            tail_fused_words = tensormap_workspace_bytes(tail_summary_module, self.tail_pieces_total, self.num_householder) // 8
            off_tail_scheduler = layout.add(24)
            regions += [
                ("tail_scheduler_prefill", off_tail_scheduler, "int32", (2,)),
                ("tail_scheduler_h", off_tail_scheduler + 8, "int32", (2,)),
                ("tail_scheduler_m", off_tail_scheduler + 16, "int32", (2,)),
                ("tail_scheduler_all", off_tail_scheduler, "int32", (6,)),
                ("tail_tensormaps", layout.add(tail_words * 8), "int64", (tail_words,)),
                ("tail_work_items", layout.add(tail_tiles * WORK_ITEM_FIELDS * 4), "int32", (tail_tiles, WORK_ITEM_FIELDS)),
                ("tail_fused_tensormaps", layout.add(tail_fused_words * 8), "int64", (tail_fused_words,)),
            ]
            table = piece_table_layout(tail.num_seqs, tail.pieces, HO)
            off_tail_table = layout.add(table.nbytes)
            regions += [
                ("tail_main_rows", off_tail_table + table.main_rows, "int32", (tail.num_seqs + 1,)),
                ("tail_summary_rows", off_tail_table + table.summary_rows, "int32", (tail.num_seqs + 1,)),
                ("tail_cu_pieces", off_tail_table + table.cu_pieces, "int32", (self.tail_pieces_total + 1,)),
                ("tail_main_count", off_tail_table + table.main_count, "int32", (1,)),
                ("tail_summary_count", off_tail_table + table.summary_count, "int32", (1,)),
                ("tail_work_items_summary", layout.add(table.item_rows * WORK_ITEM_FIELDS * 4), "int32", (table.item_rows, WORK_ITEM_FIELDS)),
                ("tail_state_h", layout.add(self.tail_pieces_total * HO * V * K * 4), "float32", (self.tail_pieces_total, HO, V, K)),
            ]
            if not self.output_tail_transitions:
                regions.append(("tail_state_m", layout.add(self.tail_pieces_total * HO * K * K * 4), "float32", (self.tail_pieces_total, HO, K, K)))
            if not self.output_tail_states:
                regions.append(("tail_state_x", layout.add(self.tail_pieces_total * HO * V * K * 4), "float32", (self.tail_pieces_total, HO, V, K)))
            rows = tail_tinv_module.tinv_rows(self.q_rows, self.tail_pieces_total, self.expand_num, self.b_t)
            regions.append(("tail_tinv", layout.add(rows * HO * self.b_t * self.b_t * 2), self.io_name, (rows, HO, self.b_t, self.b_t)))
            tail_tinv_words = tensormap_workspace_bytes(tail_tinv_module, self.tail_pieces_total, self.num_householder) // 8
            regions.append(("tail_tinv_tensormaps", layout.add(tail_tinv_words * 8, align=128), "int64", (tail_tinv_words,)))
            regions.append(("tail_tinv_rows", layout.add(rows * 16), "int32", (rows, 4)))
            regions.append(("tail_tinv_row_count", layout.add(4), "int32", (1,)))
        if self.ragged_pieces:
            from .kernel import gdn_summary_f16 as ragged_summary_module
            from .kernel import gdn_tinv_f16 as ragged_tinv_module

            slots = piece_capacity(num_seqs=B, pieces=self.ragged_pieces, total_tokens=self.q_rows, batch_invariant=True)
            ragged_tiles = slots * HO
            ragged_words = tensormap_workspace_bytes(kernel_module, slots, self.num_householder) // 8
            ragged_fused_words = tensormap_workspace_bytes(ragged_summary_module, slots, self.num_householder) // 8
            off_ragged_scheduler = layout.add(24)
            regions += [
                ("ragged_scheduler_prefill", off_ragged_scheduler, "int32", (2,)),
                ("ragged_scheduler_h", off_ragged_scheduler + 8, "int32", (2,)),
                ("ragged_scheduler_m", off_ragged_scheduler + 16, "int32", (2,)),
                ("ragged_scheduler_all", off_ragged_scheduler, "int32", (6,)),
                ("ragged_tensormaps", layout.add(ragged_words * 8), "int64", (ragged_words,)),
                ("ragged_work_items", layout.add(ragged_tiles * WORK_ITEM_FIELDS * 4), "int32", (ragged_tiles, WORK_ITEM_FIELDS)),
                ("ragged_fused_tensormaps", layout.add(ragged_fused_words * 8), "int64", (ragged_fused_words,)),
            ]
            table = piece_table_layout(B, self.ragged_pieces, HO, capacity=slots)
            off_ragged_table = layout.add(table.nbytes)
            regions += [
                ("ragged_main_rows", off_ragged_table + table.main_rows, "int32", (B + 1,)),
                ("ragged_summary_rows", off_ragged_table + table.summary_rows, "int32", (B + 1,)),
                ("ragged_cu_pieces", off_ragged_table + table.cu_pieces, "int32", (slots + 1,)),
                ("ragged_main_count", off_ragged_table + table.main_count, "int32", (1,)),
                ("ragged_summary_count", off_ragged_table + table.summary_count, "int32", (1,)),
                ("ragged_work_items_summary", layout.add(table.item_rows * WORK_ITEM_FIELDS * 4), "int32", (table.item_rows, WORK_ITEM_FIELDS)),
                ("ragged_state_h", layout.add(slots * HO * V * K * 4), "float32", (slots, HO, V, K)),
            ]
            if not self.output_ragged_transitions:
                regions.append(("ragged_state_m", layout.add(slots * HO * K * K * 4), "float32", (slots, HO, K, K)))
            if not self.output_ragged_states:
                regions.append(("ragged_state_x", layout.add(slots * HO * V * K * 4), "float32", (slots, HO, V, K)))
            rows = ragged_tinv_module.tinv_rows(self.q_rows, slots, self.expand_num, self.b_t)
            regions.append(("ragged_tinv", layout.add(rows * HO * self.b_t * self.b_t * 2), self.io_name, (rows, HO, self.b_t, self.b_t)))
            ragged_tinv_words = tensormap_workspace_bytes(ragged_tinv_module, slots, self.num_householder) // 8
            regions.append(("ragged_tinv_tensormaps", layout.add(ragged_tinv_words * 8, align=128), "int64", (ragged_tinv_words,)))
            regions.append(("ragged_tinv_rows", layout.add(rows * 16), "int32", (rows, 4)))
            regions.append(("ragged_tinv_row_count", layout.add(4), "int32", (1,)))
        if self.tinv_pass:
            from .kernel import gdn_tinv_f16 as tinv_module

            # rows of the long size: the tokens behind the open block run the carried chain over these tables too
            if self.open_chunk:
                from .common.gdp_slot import WINDOW_STEP_TOKENS as window_step_tokens
                from .common.gdp_slot import slot_tables as long_tables

                self.long_slots = int(node.inputs["open_chunk"].dim[-1]) == long_tables(HK, int(v.dim[-2]), HO, True).size
            step_served = self.io_name == "bfloat16" and not self.safe_gate and not self.use_beta_sigmoid and HK == HO == HQ == int(v.dim[-2])
            # the calls that step their tokens (the one-token step, a short window call) run no chain
            stepped = step_served and (self.q_rows <= window_step_tokens * B if self.window else self.q_rows == B)
            carried = self.span or (self.long_slots and self.q_rows >= 2 and not stepped)
            self.rest_pieces = anchor_capacity(num_seqs=B, total_tokens=self.q_rows, carried=True) if carried else 0
            factor_pieces = max(self.num_pieces, self.rest_pieces)
            rows = tinv_module.tinv_rows(factor_tokens, factor_pieces, self.expand_num, self.b_t)
            if not self.output_chunk_factors:
                regions.append(("tinv", layout.add(rows * HO * self.b_t * self.b_t * 2), self.io_name, (rows, HO, self.b_t, self.b_t)))
            tinv_words = (2 if self.open_chunk else 1) * (tensormap_workspace_bytes(tinv_module, factor_pieces, self.num_householder) // 8)
            regions.append(("tinv_tensormaps", layout.add(tinv_words * 8, align=128), "int64", (tinv_words,)))
            regions.append(("tinv_rows", layout.add(rows * 16), "int32", (rows, 4)))
            regions.append(("tinv_row_count", layout.add(4), "int32", (1,)))

        def rest_regions():
            # the carried chain of pieces over the tokens behind the open block (run_open_chunk) or of a span call (run_span)
            from .kernel import gdn_summary_f16 as rest_summary_module

            rest, inner = self.rest_pieces, anchor_inner_capacity(num_seqs=B, total_tokens=self.q_rows)
            rest_words = tensormap_workspace_bytes(kernel_module, rest, self.num_householder) // 8
            rest_fused_words = tensormap_workspace_bytes(rest_summary_module, rest, self.num_householder) // 8
            off_rest_scheduler = layout.add(32)
            table = piece_table_layout(B, rest, HO, capacity=rest)
            off_rest_table = layout.add(table.nbytes)
            return [
                ("rest_scheduler_prefill", off_rest_scheduler, "int32", (2,)),
                ("rest_scheduler_h", off_rest_scheduler + 8, "int32", (2,)),
                ("rest_scheduler_all", off_rest_scheduler, "int32", (8,)),
                ("rest_tensormaps", layout.add(rest_words * 8), "int64", (rest_words,)),
                ("rest_work_items", layout.add(rest * HO * WORK_ITEM_FIELDS * 4), "int32", (rest * HO, WORK_ITEM_FIELDS)),
                ("rest_fused_tensormaps", layout.add(rest_fused_words * 8), "int64", (rest_fused_words,)),
                ("rest_main_rows", off_rest_table + table.main_rows, "int32", (B + 1,)),
                ("rest_summary_rows", off_rest_table + table.summary_rows, "int32", (B + 1,)),
                ("rest_cu_pieces", off_rest_table + table.cu_pieces, "int32", (rest + 1,)),
                ("rest_main_count", off_rest_table + table.main_count, "int32", (1,)),
                ("rest_summary_count", off_rest_table + table.summary_count, "int32", (1,)),
                ("rest_work_items_summary", layout.add(table.item_rows * WORK_ITEM_FIELDS * 4), "int32", (table.item_rows, WORK_ITEM_FIELDS)),
                ("rest_place", layout.add(rest * 4, align=16), "int32", (rest,)),
                (
                    "rest_split_tables",
                    layout.add(split_table_words(num_seqs=B, pieces=rest, chains=rest) * 4, align=16),
                    "int32",
                    (split_table_words(num_seqs=B, pieces=rest, chains=rest),),
                ),
                ("rest_work_items_first", layout.add(B * HO * WORK_ITEM_FIELDS * 4, align=16), "int32", (B * HO, WORK_ITEM_FIELDS)),
                ("rest_state_h", layout.add(inner * HO * V * K * 4), "float32", (inner, HO, V, K)),
                ("rest_state_m", layout.add(inner * HO * K * K * 4), "float32", (inner, HO, K, K)),
                ("rest_state_x", layout.add(rest * HO * V * K * 4), "float32", (rest, HO, V, K)),
            ]

        def declared_geometry():
            # every operand's declared dims and dtype (O's dims by its tokens where the graph gives none, its type by check_producers)
            dtype_names = {**BUFFER_NAME_FROM_CUDNN, cudnn.data_type.UINT8: "uint8"}
            shapes = {port: shape for port, (shape, _) in self.declared.items()}
            geometry = {
                port: (shapes.get(port) or tuple(int(d) for d in t.dim or ()), None if port == "O" else dtype_names.get(t.get_data_type()))
                for port, t in {**node.inputs, **node.outputs}.items()
                if t is not None
            }
            if "final_state" in geometry and not geometry["final_state"][0]:  # the pool, bound a second time
                geometry["final_state"] = (geometry["initial_state"][0], geometry["final_state"][1])
            return geometry

        if self.open_chunk:
            from .common.gdp_slot import BLOCK_TOKENS, HEADER_BYTES, LONG_BYTES, WINDOW_STEP_TOKENS, slot_tables
            from .common.thd import SEQ_PLAN_FIELDS

            LONG_WORDS = LONG_BYTES // 4
            from .kernel.gdp_open_chunk_f16 import MAX_SEQS, PHASES

            if self.b_t != BLOCK_TOKENS:  # the forward stores a sequence's state at its last block of b_t tokens
                raise ValueError(f"{self.plan_name}: open_chunk blocks are {BLOCK_TOKENS} tokens, the forward's chunks {self.b_t} rows")
            if (self.q_rows + 64 * B) * self.expand_num * HO >= 1 << 31:  # the slot kernels count beta rows, open ones included, in 31 bits
                raise ValueError(f"{self.plan_name}: a call on open_chunk slots holds fewer than 2^31 beta values, got {self.q_rows} tokens at {HO} heads")
            if not self.call_invariant or self.use_qk_l2norm or B > MAX_SEQS or B < 1:
                raise ValueError(
                    f"{self.plan_name}: open_chunk runs call_invariant forwards of 1 to {MAX_SEQS} sequences on rows normalized by the caller, "
                    f"got call_invariant={self.call_invariant}, use_qk_l2norm={self.use_qk_l2norm}, {B} sequences"
                )
            self.slot_geometry = declared_geometry()
            self.gate_name, self.beta_name = ({"FLOAT": "float32", "HALF": "float16"}.get(t.get_data_type().name, "bfloat16") for t in (g, node.inputs["beta"]))
            # the slot forward always runs; a second token can leave tokens behind the open block
            tokens = self.q_rows
            self.phase_tokens = (BLOCK_TOKENS * B, tokens if tokens >= 2 else 0)
            # both phases as one sequence of one forward, where the call's k and v rows lie as the slot's do
            single_tokens = BLOCK_TOKENS * B + tokens
            off_cu = layout.add(PHASES * (B + 1) * 4)
            off_plan = layout.add(PHASES * B * SEQ_PLAN_FIELDS * 8, align=16)
            off_enable = layout.add(PHASES * 16, align=16)
            regions += [
                ("oc_cu", off_cu, "int32", (PHASES, B + 1)),
                ("oc_plan", off_plan, "int64", (PHASES, B, SEQ_PLAN_FIELDS)),
                ("oc_rows", layout.add(B * 4), "int32", (B,)),
                ("oc_good", layout.add(B * 4), "int32", (B,)),
                ("oc_enable", off_enable, "int32", (PHASES, 4)),
            ]
            for phase, (name, held) in enumerate(zip(("slot", "rest"), self.phase_tokens)):
                # each phase's rows of the three tables above, as the forward's own operands
                regions += [
                    (f"oc_cu_{name}", off_cu + phase * (B + 1) * 4, "int32", (B + 1,)),
                    (f"oc_plan_{name}", off_plan + phase * B * SEQ_PLAN_FIELDS * 8, "int64", (B, SEQ_PLAN_FIELDS)),
                    (f"oc_enable_{name}", off_enable + phase * 16, "int32", (1,)),
                ]
                if held:
                    gate_bytes, beta_bytes = (4 if dtype == "float32" else 2 for dtype in (self.gate_name, self.beta_name))
                    regions.append((f"oc_gate_{name}", layout.add(held * HO * gate_bytes), self.gate_name, (held, HO)))
                    regions.append((f"oc_beta_{name}", layout.add(held * self.expand_num * HO * beta_bytes), self.beta_name, (held * self.expand_num, HO)))
            gate_bytes, beta_bytes = (4 if dtype == "float32" else 2 for dtype in (self.gate_name, self.beta_name))
            regions.append(("oc_gate_single", layout.add(single_tokens * HO * gate_bytes), self.gate_name, (single_tokens, HO)))
            regions.append(
                ("oc_beta_single", layout.add(single_tokens * self.expand_num * HO * beta_bytes), self.beta_name, (single_tokens * self.expand_num, HO))
            )
            if self.rest_pieces:
                regions += rest_regions()
            tables = slot_tables(HK, int(v.dim[-2]), HO, self.long_slots)
            block_rows = BLOCK_TOKENS * self.expand_num
            self.slot_bytes = tables.size
            self.slot_names = ("header", "slot_k", "slot_v", "slot_beta", "slot_g", "rows_k", "rows_v", "long")[: 8 if self.long_slots else 7]
            self.slot_carve = carve_plan(
                self.plan_name,
                [
                    (0, "int64", (HEADER_BYTES // 8,)),
                    (tables.k, self.io_name, (BLOCK_TOKENS, self.expand_num, HK, K)),
                    (tables.v, self.io_name, (BLOCK_TOKENS, self.expand_num, int(v.dim[-2]), V)),
                    (tables.beta, self.beta_name, (BLOCK_TOKENS, self.expand_num, HO)),
                    (tables.g, self.gate_name, (BLOCK_TOKENS, HO)),
                    # the k / v tables in the call's own rank, for the forward that reads a slot's rows
                    (tables.k, self.io_name, (BLOCK_TOKENS, self.expand_num, HK, K) if len(k_dim) == 4 else (block_rows, HK, K)),
                    (tables.v, self.io_name, (BLOCK_TOKENS, self.expand_num, int(v.dim[-2]), V) if len(v.dim) == 4 else (block_rows, int(v.dim[-2]), V)),
                    # the heads' long regions (common/gdp_slot.py), fp32
                    (tables.long, "float32", (HO, LONG_WORDS)),
                ][: 8 if self.long_slots else 7],
            )
            self.open_launch = {}
            self.phase_launches = {}
            self.fold_launch = None
            self.rest_launch = None
            # the one-token step and the fill behind a longer call: bf16 rows, plain gates, one head count
            self.step_served = self.io_name == "bfloat16" and not self.safe_gate and not self.use_beta_sigmoid and HK == HO == HQ == int(v.dim[-2])
            self.step_call = self.step_served and tokens == B and not self.window  # a window call has routes of its own
            # a short window call steps its tokens from the position it names; a long one replays the open block
            self.window_step = self.step_served and self.window and tokens <= WINDOW_STEP_TOKENS * B
            self.step_launch = None
            self.fill_launch = None
            self.window_launch = None
        if self.span:
            from .common.gdp_slot import BLOCK_TOKENS, LONG_BYTES
            from .common.thd import SEQ_PLAN_FIELDS
            from .kernel.gdp_span_f16 import MAX_SEQS

            if self.b_t != BLOCK_TOKENS or not self.call_invariant or self.use_qk_l2norm or B > MAX_SEQS or B < 1:
                raise ValueError(
                    f"{self.plan_name}: a span call runs call_invariant chunks of {BLOCK_TOKENS} rows for 1 to {MAX_SEQS} sequences on rows normalized by "
                    f"the caller, got chunks of {self.b_t} rows, call_invariant={self.call_invariant}, use_qk_l2norm={self.use_qk_l2norm}, {B} sequences"
                )
            if "state_indices" in node.inputs:
                raise ValueError(f"{self.plan_name}: a span call takes one initial_state row per sequence, not a pool with state_indices")
            if node.inputs["positions"].get_data_type().name not in ("INT32", "INT64"):
                raise ValueError(f"{self.plan_name}: positions of a span call must be int32 or int64, got {node.inputs['positions'].get_data_type().name}")
            carry_types = [node.inputs[name].get_data_type().name for name in ("initial_state", "open_piece") if name in node.inputs]
            if carry_types != ["FLOAT", "FLOAT"]:
                raise ValueError(f"{self.plan_name}: a span call takes fp32 initial_state and open_piece; got {carry_types}")
            carry_dims = {name: [int(d) for d in node.inputs[name].dim] for name in ("initial_state", "positions", "open_piece") if name in node.inputs}
            if carry_dims != {"initial_state": [B, HO, V, K], "positions": [B], "open_piece": [B, HO, LONG_BYTES // (4 * K), K]}:
                raise ValueError(
                    f"{self.plan_name}: a span call takes initial_state [{B}, {HO}, {V}, {K}], positions [{B}] and open_piece "
                    f"[{B}, {HO}, {LONG_BYTES // (4 * K)}, {K}] (one row per sequence); got {carry_dims}"
                )
            self.slot_geometry = declared_geometry()  # held on every execute, as a slot call's (slot_call_refusal)
            regions += [
                ("oc_cu_rest", layout.add((B + 1) * 4), "int32", (B + 1,)),
                ("oc_plan_rest", layout.add(B * SEQ_PLAN_FIELDS * 8, align=16), "int64", (B, SEQ_PLAN_FIELDS)),
                ("oc_rows", layout.add(B * 4), "int32", (B,)),
                ("oc_good", layout.add(B * 4), "int32", (B,)),
                ("oc_enable_rest", layout.add(16, align=16), "int32", (1,)),
            ]
            regions += rest_regions()
            # a span's open_piece row: the heads' long regions (common/gdp_slot.py), fp32
            self.piece_bytes = HO * LONG_BYTES
            self.piece_carve = carve_plan(self.plan_name, [(0, "float32", (HO, LONG_BYTES // 4))])
            self.span_launch = None
            self.rest_launch = None
            self.step_served = self.io_name == "bfloat16" and not self.safe_gate and not self.use_beta_sigmoid and HK == HO == HQ == int(v.dim[-2])
        if "open_piece" in node.inputs and not self.span:
            raise ValueError(f"{self.plan_name}: open_piece is the carry of a span call: it requires positions and cannot combine with open_chunk")
        if self.train_states:
            regions.append(("train_base", layout.add(B * 4), "int32", (B,)))
        if self.use_qk_l2norm and not self.output_normalized_rows:
            regions.append(("q_n", layout.add(self.q_rows * HQ * K * 2), self.io_name, (self.q_rows, HQ, K)))
            if not self.has_k_normalized:
                regions.append(("k_n", layout.add(total * HK * K * 2), self.io_name, (total, HK, K)))
        self.workspace_size = layout.size
        self.workspace_regions = tuple(regions)
        self.carve_names = [name for name, off, dt, shape in regions]
        self.carve = carve_plan(self.plan_name, [(off, dt, shape) for name, off, dt, shape in regions])

    def workspace_bytes(self) -> int:
        return self.workspace_size

    def bind(self, names) -> None:
        pos = {name: i for i, name in enumerate(names)}
        self.index_q = pos["q"]
        self.index_k = pos["k"]
        self.index_v = pos["v"]
        self.index_g = pos["g"]
        self.index_beta = pos["beta"]
        self.index_cu_seqlens = pos["cu_seqlens"]
        self.index_initial_state = pos.get("initial_state")
        self.index_o = pos["O"]
        self.index_final_state = pos.get("final_state")
        self.index_state_indices = pos.get("state_indices")
        self.index_state_checkpoints = pos.get("state_checkpoints")
        self.index_a_log = pos.get("a_log")
        self.index_dt_bias = pos.get("dt_bias")
        self.index_preceding_state_update = pos.get("preceding_state_update")
        self.index_preceding_transition = pos.get("preceding_transition")
        self.index_composed = pos.get("composed_initial_state")
        self.index_open_chunk = pos.get("open_chunk")
        self.index_positions = pos.get("positions")
        self.index_open_piece = pos.get("open_piece")
        self.index_accepted = pos.get("num_accepted_tokens")
        self.shaped_ports = tuple((name, pos[name], shape, kind) for name, (shape, kind) in self.declared.items() if name in pos)
        self.checks_shapes = self.open_chunk or self.anchored or self.span
        self.holds_shapes = self.call_invariant and not (self.open_chunk or self.span)  # run holds the declared shapes
        self.held_shapes = [list(shape) for _, _, shape, _ in self.shaped_ports]  # an operand's shape is a list
        self.held_views = itemgetter(*(index for _, index, _, _ in self.shaped_ports), self.index_q)  # q again: always a tuple
        # slot_call_refusal holds a slot or span call's declared shapes and types, check_producers O's type
        typed = self.slot_geometry if self.open_chunk or self.span else {}
        self.typed_ports = tuple(port for port in self.shaped_ports if typed.get(port[0], ((), None))[1] is None)
        self.index_train_states = pos.get("train_states")
        self.train_others = [(name, slot) for name, slot in pos.items() if name != "train_states"]
        if self.chain:
            positions = pos | {name: len(names) + i for i, name in enumerate(self.carve_names)}
            if self.has_context:
                positions |= {"context_" + name: len(names) + len(self.carve_names) + i for i, name in enumerate(self.context.names)}
            aliases = {
                "gate": "g",
                "o": "O",
                "seed": "initial_state",
                "composed": "composed_initial_state",
                "seed_indices": "state_indices",
                "final_indices": "state_indices",
                "checkpoints": "state_checkpoints",
                "scheduler_summary": "scheduler_h",
                "tinv_words": "tinv_tensormaps",
                "summary_words": "fused_tensormaps",
                "prefill_words": "tensormaps",
            }
            if self.use_qk_l2norm:
                aliases |= {"q": "q_n", "k": "context_k_n" if self.has_k_normalized else "k_n"}
            if self.output_normalized_rows:
                aliases |= {"q": "context_q_n", "k": "context_k_n"}
            if self.output_chunk_factors:
                aliases |= {"tinv": "context_tinv"}
            if self.output_piece_transitions:
                aliases |= {"state_m": "context_state_m"}
            if self.output_piece_states:
                aliases |= {"state_x": "context_state_x"}
            absent = len(names) + len(self.carve_names) + (len(self.context.names) if self.has_context else 0)
            if not self.safe_gate:
                positions.pop("a_log", None)
                positions.pop("dt_bias", None)
            indices = [positions.get(aliases.get(name, name), absent) for name in self.chain_buffer_names]
            self.chain_buffers = itemgetter(*indices)
            fold = "preceding_state_update" in pos
            lead = ("preceding_state_update", "preceding_transition", "initial_state", "composed_initial_state") if fold else (None,) * 4
            lead += ("q", "k") if self.use_qk_l2norm else (None, None)
            lead += ("context_inv_q", "context_inv_k") if self.output_normalized_rows else (None, None)
            self.chain_lead = itemgetter(*(positions.get(name, absent) for name in lead))
            self.chain_scalars = (int(self.pieces), int(self.n_heads_out), int(self.num_seqs), int(self.checkpoint or 0), float(self.scale), 0, 0)
            self.chain_split = itemgetter(*(positions.get(name, absent) if self.split_first else absent for name in ("split_tables", "work_items_first")))
        if self.tail is not None:
            positions = pos | {name: len(names) + i for i, name in enumerate(self.carve_names)}
            if self.has_context:
                positions |= {"context_" + name: len(names) + len(self.carve_names) + i for i, name in enumerate(self.context.names)}
            aliases = {
                "scheduler_summary": "tail_scheduler_h",
                "tinv_words": "tail_tinv_tensormaps",
                "summary_words": "tail_fused_tensormaps",
                "state_h_summary": "tail_state_h",
                "state_m_summary": "context_tail_state_m" if self.output_tail_transitions else "tail_state_m",
                "state_h_chain": "tail_state_h",
                "state_m_chain": "context_tail_state_m" if self.output_tail_transitions else "tail_state_m",
                "state_x_chain": "context_tail_state_x" if self.output_tail_states else "tail_state_x",
                "state_x_prefill": "context_tail_state_x" if self.output_tail_states else "tail_state_x",
                "seed": "initial_state",
                "work_count": "tail_work_count" if self.tail.dv_split else "tail_main_count",
                "scheduler": "tail_scheduler" if self.tail.dv_split else "tail_scheduler_prefill",
                "workspace": "tail_tensormaps",
            }
            absent = len(names) + len(self.carve_names) + (len(self.context.names) if self.has_context else 0)
            if self.tail.dv_split:
                positions.pop("initial_state", None)
            indices = [positions.get(aliases.get(name, "tail_" + name), absent) for name in self.tail_buffer_names]
            self.tail_buffers = itemgetter(*indices)
            self.tail_scalars = (
                int(self.tail.pieces),
                int(self.tail.num_seqs),
                int(self.tail.batch_base),
                int(self.tail.first_head_lo),
                self.tail_ctas if self.tail.dv_split else 0,
                self.tail_item_base if self.tail.dv_split else 0,
            )
        if self.ragged_pieces:
            positions = pos | {name: len(names) + i for i, name in enumerate(self.carve_names)}
            if self.has_context:
                positions |= {"context_" + name: len(names) + len(self.carve_names) + i for i, name in enumerate(self.context.names)}
            aliases = {
                "scheduler_summary": "ragged_scheduler_h",
                "tinv_words": "ragged_tinv_tensormaps",
                "summary_words": "ragged_fused_tensormaps",
                "state_h_summary": "ragged_state_h",
                "state_m_summary": "context_ragged_state_m" if self.output_ragged_transitions else "ragged_state_m",
                "state_h_chain": "ragged_state_h",
                "state_m_chain": "context_ragged_state_m" if self.output_ragged_transitions else "ragged_state_m",
                "state_x_chain": "context_ragged_state_x" if self.output_ragged_states else "ragged_state_x",
                "state_x_prefill": "context_ragged_state_x" if self.output_ragged_states else "ragged_state_x",
                "seed": "initial_state",
                "work_count": "ragged_main_count",
                "scheduler": "ragged_scheduler_prefill",
                "workspace": "ragged_tensormaps",
            }
            absent = len(names) + len(self.carve_names) + (len(self.context.names) if self.has_context else 0)
            indices = [positions.get(aliases.get(name, "ragged_" + name), absent) for name in self.tail_buffer_names]
            self.ragged_buffers = itemgetter(*indices)
            self.ragged_scalars = (
                int(self.ragged_pieces),
                int(self.num_seqs),
                0,
                0,
                0,
                0,
            )

    def check_producers(self, variant_pack, slots) -> None:
        """Refuse what would make a kernel address bytes an operand does not hold.  On every ``call_invariant`` plan:
        an ``O`` the pack reads in another element type than q's, which the kernels write, whatever type the graph
        gives its port (the launch takes the type of the output bound at its first execute; a bare address states
        none and runs only where the port carries q's type).
        On ``open_chunk`` and span plans and on the anchored ones: an operand of another element type than declared (a
        slot or span call's declared shapes and types are held by ``slot_call_refusal``, and only a ``final_state``
        without a type is read here, by the width of its seed, fp32 without one) and every shape
        override.  On the other ``call_invariant`` plans: a shape override that changes a shape, spaces an operand's
        rows apart, or names more bytes than the operand's producer holds (the regions are sized when the plan is
        built); ``run`` refuses an operand of another shape than declared on all of them.
        A ``train_states`` slot whose producer holds fewer bytes than the declared buffer or sits on another device."""
        if self.train_states:
            slot, need = slots[self.index_train_states], 4 * math.prod(self.train_shape)
            capacity = variant_pack.observed_bytes(slot)
            if 0 <= capacity < need:
                raise ValueError(f"{self.plan_name}: train_states storage holds {capacity} bytes, the declared {self.train_shape} needs {need}")
            if tuple(variant_pack.observed_device(slot)) not in ((-1, -1), (2, self.device)):
                raise ValueError(f"{self.plan_name}: train_states must be on cuda:{self.device}")
        if not self.call_invariant:
            return
        native = variant_pack.native
        bound = tuple(native.dtype(slots[self.index_o]))  # the launch takes the bound type as the output's
        if bound != self.o_type:
            got = f", not {type_name(bound)}" if bound[1] else NO_TYPE
            fix = ""
            if bound[1] and bound == self.o_port:  # a port of q's width takes q's type by declaration, a wider one q's buffer
                cure = f"declare O as {type_name(self.o_type)} on the port" if bound[1] == self.o_type[1] else f"bind a {type_name(self.o_type)} buffer"
                fix = f" (the pack reads it as the type O's port carries: {cure})"
            raise ValueError(f"{self.plan_name}: O must have q's element type, {type_name(self.o_type)}{got}{fix}")
        overridden = variant_pack.overridden
        if not (self.checks_shapes or overridden):
            return
        described = variant_pack.graph_described
        for name, index, _, kind in self.typed_ports:
            slot = slots[index]
            if kind == (0, 0) or name in ("O", "train_states") or slot in described:  # both held above; a described buffer has the declared type
                continue
            bound = tuple(native.dtype(slot))
            if bound[1] != kind[1] or (kind[0] >= 0 and bound != kind):  # width alone where no type is held
                raise ValueError(f"{self.plan_name}: {name} must have its declared element type{'' if bound[1] else NO_TYPE}")
        if not overridden:
            return
        if self.checks_shapes:
            served = "a plan of a slot call, of a span call or of a call past 8192 tokens"
            raise ValueError(f"{self.plan_name}: {served} takes no shape override; it runs the shapes it was built for")
        views = variant_pack.operands(slots)
        for name, index, shape, kind in self.shaped_ports:
            if name == "train_states":  # its own byte count above; a producer without one is taken as given
                continue
            view = views[index]
            dense = tuple(math.prod(shape[axis + 1 :]) for axis in range(len(shape)))
            if tuple(view.shape) != shape or (slots[index] in overridden and tuple(view.stride()) != dense):
                raise ValueError(
                    f"{self.plan_name}: {name} is {list(view.shape)} with strides {list(view.stride())} under a shape override, the plan was "
                    f"built for dense {list(shape)}; a call_invariant plan runs the shapes it was built for"
                )
            if slots[index] in overridden:  # the override replaced the operand's own description: only its byte count is left
                need, holds = math.prod(shape) * kind[1] // 8, variant_pack.observed_bytes(slots[index])
                if kind[1] == 0 or holds < need:
                    raise ValueError(f"{self.plan_name}: {name} holds {holds} bytes under a shape override that names {need} (-1: its producer states none)")

    def run(self, views, workspace, stream, context=None) -> None:
        # an operand smaller than its declaration keeps its own shape (a slot or span call: slot_call_refusal)
        if self.holds_shapes and [view.shape for view in self.held_views(views)[:-1]] != self.held_shapes:
            for name, index, shape, _ in self.shaped_ports:
                if tuple(views[index].shape) != shape:
                    raise ValueError(f"{self.plan_name}: {name} is {list(views[index].shape)}, the plan was built for {list(shape)}")
        # the compiled launches read k and v by family; a slot plan reads beta, and its step call all three, by stride
        if self.checks_shapes and not (self.open_chunk and (self.step_call or self.window_step)):
            ranks = ((self.index_k, 3), (self.index_v, 3), (self.index_beta, 2))[: 2 if self.open_chunk else 3]
            families = tuple(family_slots(views[index], self.expand_num, rank) for index, rank in ranks)
            if self.row_families is None:
                self.row_families = families
            elif families != self.row_families:  # the launches were compiled for the first call's row layout
                raise ValueError(f"{self.plan_name}: the token strides of k, v and beta differ from those of the plan's first call")
        composed = views[self.index_composed] if self.index_composed is not None else None
        q = views[self.index_q]
        if self.train_states:
            check_train_states_binding(self.plan_name, views, self.index_train_states, self.train_shape, self.train_others)
        if self.chain and self.chain_launch is not None:
            carved = workspace.carve(self.carve)
            context_views = context.carve(self.context.carve) if self.has_context else ()
            merged = (*views, *carved, *context_views, None)
            cpp_launcher.launch(
                self.chain_launch,
                *self.chain_scalars,
                *self.chain_buffers(merged),
                self.stream_type(require_stream(stream, type(self).__name__)),
                None,
                *self.chain_lead(merged),
                self.qk_l2norm_eps,
                None,
                None,
                None,
                0,
                *self.chain_split(merged),
            )
            return
        k = views[self.index_k]
        v = views[self.index_v]
        g = views[self.index_g]
        beta = views[self.index_beta]
        cu = views[self.index_cu_seqlens]
        state0 = views[self.index_initial_state] if self.index_initial_state is not None else None
        o = views[self.index_o]
        final_state = views[self.index_final_state] if self.index_final_state is not None else None
        state_indices = views[self.index_state_indices] if self.index_state_indices is not None else None
        state_checkpoints = views[self.index_state_checkpoints] if self.index_state_checkpoints is not None else None
        a_log = views[self.index_a_log] if self.index_a_log is not None else None
        dt_bias = views[self.index_dt_bias] if self.index_dt_bias is not None else None
        stream = require_stream(stream, type(self).__name__)
        region = dict(zip(self.carve_names, workspace.carve(self.carve)))
        context_region = self.context.regions(context) if self.has_context else {}
        fold = self.index_preceding_state_update is not None
        lead_buffers = (
            views[self.index_preceding_state_update] if fold else None,
            views[self.index_preceding_transition] if fold else None,
            state0 if fold else None,
            composed if fold else None,
            q if self.use_qk_l2norm else None,
            k if self.use_qk_l2norm else None,
            context_region["inv_q"] if self.output_normalized_rows else None,
            context_region["inv_k"] if self.output_normalized_rows else None,
        )
        if self.use_qk_l2norm:
            rows = context_region if self.output_normalized_rows else region
            q, k = rows["q_n"], (context_region["k_n"] if self.has_k_normalized else rows["k_n"])
        if self.output_chunk_factors:
            region["tinv"] = context_region["tinv"]
        if self.output_piece_transitions:
            region["state_m"] = context_region["state_m"]
        if self.output_piece_states:
            region["state_x"] = context_region["state_x"]
        if self.chain:
            self.run_chain(
                q, k, v, g, beta, cu, state0, composed, o, final_state, state_checkpoints, a_log, dt_bias, state_indices, region, stream, lead_buffers
            )
            return
        if self.open_chunk:
            slots = views[self.index_open_chunk], views[self.index_positions]
            accepted = views[self.index_accepted] if self.window else None
            self.run_open_chunk(q, k, v, g, beta, cu, state0, o, final_state, a_log, dt_bias, state_indices, *slots, region, stream, accepted)
            return
        if self.span:
            carry = views[self.index_open_piece], views[self.index_positions]
            self.run_span(q, k, v, g, beta, cu, state0, o, final_state, a_log, dt_bias, *carry, region, stream)
            return

        buffers = dict(
            q=q,
            k=k,
            v=v,
            gate=g,
            beta=beta,
            a_log=a_log if self.safe_gate else None,
            dt_bias=dt_bias if self.safe_gate else None,
            o=o,
            cu_seqlens=cu,
            state_in=state0,
            composed=composed,
            state_out=final_state,
            seed_indices=state_indices,
            final_indices=state_indices,
            checkpoints=state_checkpoints,
            work_items=region["work_items"],
            work_count=region["work_count"],
            item_scratch=region.get("item_scratch"),
            chunk_scratch=region.get("chunk_scratch"),
            scheduler=region["scheduler"],
            workspace=region["tensormaps"],
            item_limit_word=region.get("gate"),
            tail_scalars=self.tail_scalars if self.tail is not None else (0,) * 6 if self.ragged_pieces else (),
            tail_buffers=(
                self.tail_buffers((*views, *region.values(), *context_region.values(), None))
                if self.tail is not None
                else (None,) * len(self.tail_buffer_names) if self.ragged_pieces else ()
            ),
            lead_buffers=lead_buffers,
            l2norm_eps=self.qk_l2norm_eps,
            ragged_enable=region.get("ragged_enable") if self.ragged_pieces else None,
            ragged_scalars=self.ragged_scalars if self.ragged_pieces else (),
            ragged_buffers=self.ragged_buffers((*views, *region.values(), *context_region.values(), None)) if self.ragged_pieces else (),
        )
        if self.call_invariant:
            buffers["factor_buffers"] = (region["tinv"], region["tinv_tensormaps"], region["tinv_rows"], region["tinv_row_count"])
        if self.train_states:
            buffers["train_states"] = views[self.index_train_states]
            buffers["train_base"] = region["train_base"]
        # A cut tile's second item starts from the row its first item stored: the plan is levelled only while ONE buffer
        # is bound as the seed and as the final state.  Two buffers run the uncut build over the same regions.
        level_plan = self.level_plan and data_ptr(state0) == data_ptr(final_state)
        buffers["level_order"] = region.get("level_order") if level_plan else None
        launch = self.warmup_launch if level_plan == self.level_plan else self.uncut_launch
        if launch is None:
            tail = self.tail
            launch = self.build_warmup_forward(
                **buffers,
                ragged_pieces=self.ragged_pieces,
                ragged_unit_chunks=self.unit_chunks if self.ragged_pieces else 0,
                ragged_chain_rows=self.chain_rows_per_cta(self.dim_v, self.dim_k, self.num_seqs, self.n_heads_out, self.num_sm) if self.ragged_pieces else 0,
                l2norm_skip_k=self.has_k_normalized,
                tail=tail,
                tail_chain_rows=(
                    self.chain_rows_per_cta(self.dim_v, self.dim_k, tail.num_seqs, self.n_heads_out, self.num_sm)
                    if tail is not None and not tail.dv_split
                    else 0
                ),
                split=self.split,
                tiles_per_head=self.tiles_per_head,
                n_tiles=self.n_tiles,
                ideal_chunks=self.ideal,
                num_sm=self.num_sm,
                b_t=self.b_t,
                log_gate=self.log_gate,
                safe_gate=self.safe_gate,
                use_beta_sigmoid=self.use_beta_sigmoid,
                allow_neg_eigval=self.allow_neg_eigval,
                expand_num=self.expand_num,
                checkpoint_every_n_tokens=self.checkpoint,
                checkpoint_after_block=self.checkpoint_after_block,
                scale=self.scale,
                device=self.device,
                stream=stream,
                level_plan=level_plan,
                level_group=self.level_group,
                call_invariant_rows=self.call_invariant,
                output_first=self.output_first,
            )
            if level_plan == self.level_plan:
                self.warmup_launch = launch
            else:
                self.uncut_launch = launch
        self.run_warmup_forward(*launch, **buffers, checkpoint_every_n_tokens=self.checkpoint, scale=self.scale, stream=stream)
        if self.train_refuse:
            from .common.piece_chain import TRAIN_MAX_TOKENS
            from .kernel import gdp_train_refuse_f16 as refuse_kernels

            refused = dict(cu_seqlens=cu, o=o, final_state=final_state, train_states=buffers["train_states"], train_base=region["train_base"])
            if self.refuse_launch is None:
                self.refuse_launch = refuse_kernels.build_train_refuse(refused, device=self.device, stream=stream)
            refuse_kernels.run_train_refuse(self.refuse_launch, refused, limit=TRAIN_MAX_TOKENS, num_ctas=min(self.num_seqs, self.num_sm), stream=stream)

    def run_open_chunk(
        self, q, k, v, g, beta, cu, pool, o, final_state, a_log, dt_bias, state_indices, open_chunk, positions, region, stream, accepted=None
    ) -> None:
        """The slot form of the ``call_invariant`` forward.  A call of one token per sequence by its shape is the step of
        ``kernel/gdp_step_f16.py``; a window call (``accepted``) of few tokens is that step run over each sequence's window
        (``kernel/gdp_window_step_f16.py``); any other call is ``enter``; the forward of the open block from the slot's rows; the
        fold of that block into the slot's long region where it closed past the first piece; the carried chain of pieces
        (``kernel/gdn_chain_forward_f16.py``) over the tokens behind it, placed by the plan ``enter`` wrote, seeded from
        the pool and the long regions and leaving both at the sequence's last block boundary; ``leave``; and the fill
        that brings the step regions to the new position.  That is the call over rows of the long size.  Rows without
        the long region hold sequences inside the first piece: the tokens behind the open block run as an uncut forward,
        as one forward with the open block where the call's k and v rows lie as the slot's do, and nothing folds.  A
        window call runs on rows of either size: it starts at or behind the slot's last block boundary, where the
        pool row and the long region stand."""
        from .common.gdp_slot import FORMAT_STEP, MAX_TOKENS, format_word
        from .common.piece_chain import ANCHOR_HI
        from .kernel import gdp_open_chunk_f16 as slot_kernels

        if final_state is None or data_ptr(final_state) != data_ptr(pool):
            raise ValueError(f"{self.plan_name}: open_chunk writes each sequence's state to the pool, so final_state must be bound to the initial_state buffer")
        slot = dict(zip(self.slot_names, self.slot_carve.carve(data_ptr(open_chunk), self.slot_bytes, self.device)))
        word = format_word(self.heads_k, self.heads_v, self.n_heads_out, self.io_name, self.gate_name, self.beta_name, self.long_slots)
        # a sequence past the first piece needs the long region, and the fold that only the step's plans have
        max_tokens = MAX_TOKENS if self.long_slots and self.step_served else ANCHOR_HI
        if self.step_served:
            from .kernel import gdp_step_f16 as step_kernels

            word |= FORMAT_STEP
            step = dict(
                positions=positions,
                cu_seqlens=cu,
                state_indices=state_indices,
                header=slot["header"],
                q=q,
                k=k,
                v=v,
                gate=g,
                beta=beta,
                slot_beta=slot["slot_beta"],
                slot_g=slot["slot_g"],
                pool=pool,
                o=o,
            )
            step_launch = dict(
                row_bytes=int(open_chunk.stride()[0]),
                n_pool=int(open_chunk.shape[0]),
                word=word,
                max_tokens=max_tokens,
                scale=self.scale,
                num_ctas=self.num_seqs * self.n_heads_out,
                stream=stream,
            )
            build = dict(log_gate=self.log_gate, heads=self.n_heads_out, device=self.device, stream=stream)
            if self.window_step:
                from .kernel import gdp_window_step_f16 as window_kernels

                loop = dict(step, accepted=accepted, good=region["oc_good"])
                if self.window_launch is None:
                    self.window_launch = window_kernels.build_window_step(loop, long_rows=self.long_slots, **build)
                window_kernels.run_window_step(self.window_launch, loop, **step_launch)
                return
            if self.step_call:
                if self.step_launch is None:
                    self.step_launch = step_kernels.build_step(step, fill=False, long_rows=self.long_slots, **build)
                step_kernels.run_step(self.step_launch, step, fill=False, **step_launch)
                return
        # dense token-major k / v rows run one forward, unless the rest runs the carried chain (rows of the long size)
        single = not self.long_slots and all(dense_rows(rows) for rows in (k, v))
        buffers = dict(
            positions=positions,
            cu_seqlens=cu,
            state_indices=state_indices,
            header=slot["header"],
            k=k,
            v=v,
            gate=g,
            beta=beta,
            slot_k=slot["slot_k"],
            slot_v=slot["slot_v"],
            slot_beta=slot["slot_beta"],
            slot_g=slot["slot_g"],
            cu_out=region["oc_cu"],
            plan=region["oc_plan"],
            rows=region["oc_rows"],
            good=region["oc_good"],
            enable=region["oc_enable"],
            gate_slot=region["oc_gate_single" if single else "oc_gate_slot"],
            beta_slot=region["oc_beta_single" if single else "oc_beta_slot"],
            gate_rest=None if single else region.get("oc_gate_rest"),
            beta_rest=None if single else region.get("oc_beta_rest"),
            accepted=accepted,
            o=o,
        )
        if self.open_launch.get(single) is None:
            self.open_launch[single] = slot_kernels.build_open_chunk(buffers, single=single, device=self.device, stream=stream, carried=self.long_slots)
        enter, leave = self.open_launch[single]
        launch = dict(
            row_bytes=int(open_chunk.stride()[0]),
            n_pool=int(open_chunk.shape[0]),
            word=word,
            max_tokens=max_tokens,
            # every multiprocessor takes a share of a short batch's rows
            num_ctas=self.num_seqs * (self.num_sm // self.num_seqs) if self.num_seqs <= self.num_sm else self.num_sm,
            stream=stream,
        )
        slot_kernels.run_enter(enter, buffers, **launch)
        phases = (("slot", "single", (k, v)),) if single else (("slot", "slot", (slot["rows_k"], slot["rows_v"])), ("rest", "rest", (k, v)))
        for name, gates, rows in phases:
            if (name == "rest" and self.long_slots) or (not single and not self.phase_tokens[("slot", "rest").index(name)]):
                continue
            forward = dict(
                q=q,
                k=rows[0],
                v=rows[1],
                gate=region[f"oc_gate_{gates}"],
                beta=region[f"oc_beta_{gates}"],
                a_log=a_log if self.safe_gate else None,
                dt_bias=dt_bias if self.safe_gate else None,
                o=o,
                cu_seqlens=region[f"oc_cu_{name}"],
                state_in=pool,
                composed=None,
                state_out=pool,
                seed_indices=region["oc_rows"],
                final_indices=region["oc_rows"],
                checkpoints=None,
                work_items=region["work_items"],
                work_count=region["work_count"],
                item_scratch=None,
                chunk_scratch=None,
                scheduler=region["scheduler"],
                workspace=region["tensormaps"],
                tail_enable=region[f"oc_enable_{name}"],
                factor_buffers=(region["tinv"], region["tinv_tensormaps"], region["tinv_rows"], region["tinv_row_count"]),
                seq_plan=region[f"oc_plan_{name}"],
            )
            compiled = self.phase_launches.get(gates)
            if compiled is None:
                compiled = self.phase_launches[gates] = self.build_warmup_forward(
                    **forward,
                    split=False,
                    n_tiles=self.n_tiles,
                    ideal_chunks=self.ideal,
                    num_sm=self.num_sm,
                    b_t=self.b_t,
                    log_gate=self.log_gate,
                    safe_gate=self.safe_gate,
                    use_beta_sigmoid=self.use_beta_sigmoid,
                    allow_neg_eigval=self.allow_neg_eigval,
                    expand_num=self.expand_num,
                    checkpoint_every_n_tokens=0,
                    scale=self.scale,
                    device=self.device,
                    stream=stream,
                    call_invariant_rows=True,
                )
            self.run_warmup_forward(*compiled, **forward, checkpoint_every_n_tokens=0, scale=self.scale, stream=stream)
        if self.step_served and self.long_slots:
            fold = dict(step, good=region["oc_good"])
            if self.fold_launch is None:
                self.fold_launch = step_kernels.build_fold(fold, **build)
            step_kernels.run_fold(
                self.fold_launch, fold, row_bytes=step_launch["row_bytes"], n_pool=step_launch["n_pool"], num_ctas=step_launch["num_ctas"], stream=stream
            )
        if self.rest_pieces:
            rest = dict(
                q=q,
                k=k,
                v=v,
                gate=region["oc_gate_rest"],
                beta=region["oc_beta_rest"],
                a_log=a_log if self.safe_gate else None,
                dt_bias=dt_bias if self.safe_gate else None,
                o=o,
                cu_seqlens=region["oc_cu_rest"],
                cu_pieces=region["rest_cu_pieces"],
                main_rows=region["rest_main_rows"],
                summary_rows=region["rest_summary_rows"],
                main_count=region["rest_main_count"],
                summary_count=region["rest_summary_count"],
                work_items=region["rest_work_items"],
                work_items_summary=region["rest_work_items_summary"],
                scheduler_all=region["rest_scheduler_all"],
                scheduler_summary=region["rest_scheduler_h"],
                scheduler_prefill=region["rest_scheduler_prefill"],
                tinv_words=region["tinv_tensormaps"],
                tinv_rows=region["tinv_rows"],
                tinv_row_count=region["tinv_row_count"],
                summary_words=region["rest_fused_tensormaps"],
                prefill_words=region["rest_tensormaps"],
                tinv=region["tinv"],
                state_h=region["rest_state_h"],
                state_m=region["rest_state_m"],
                state_x=region["rest_state_x"],
                seed=pool,
                composed=None,
                seed_indices=region["oc_rows"],
                final_state=pool,
                final_indices=region["oc_rows"],
                checkpoints=None,
            )
            carried = dict(
                tail_enable=region["oc_enable_rest"],
                seq_plan=region["oc_plan_rest"],
                place=region["rest_place"],
                slot_long=slot["long"],
                split_tables=region["rest_split_tables"],
                work_items_first=region["rest_work_items_first"],
            )
            if self.rest_launch is None:
                self.rest_launch = self.build_chain_forward(
                    **rest,
                    **carried,
                    pieces=self.rest_pieces,
                    heads_out=self.n_heads_out,
                    num_seqs=self.num_seqs,
                    unit_chunks=self.unit_chunks,
                    b_t=self.b_t,
                    expand_num=self.expand_num,
                    length_rule=True,
                    log_gate=self.log_gate,
                    safe_gate=self.safe_gate,
                    use_beta_sigmoid=self.use_beta_sigmoid,
                    allow_neg_eigval=self.allow_neg_eigval,
                    checkpoint_every_n_tokens=0,
                    scale=self.scale,
                    chain_rows=self.chain_rows_per_cta(self.dim_v, self.dim_k, self.num_seqs, self.n_heads_out, self.num_sm),
                    device=self.device,
                    num_sm=self.num_sm,
                    stream=stream,
                    anchored=True,
                    call_invariant_rows=True,
                    apart_end=self.apart_end,
                )
            self.run_chain_forward(
                self.rest_launch,
                **rest,
                **carried,
                pieces=self.rest_pieces,
                heads_out=self.n_heads_out,
                num_seqs=self.num_seqs,
                checkpoint_every_n_tokens=0,
                scale=self.scale,
                stream=stream,
                row_units=int(open_chunk.stride()[0]) // 16,
            )
        slot_kernels.run_leave(leave, buffers, **launch)
        if self.step_served:
            if self.fill_launch is None:
                self.fill_launch = step_kernels.build_step(step, fill=True, **build)
            step_kernels.run_step(self.fill_launch, step, fill=True, **step_launch)

    def run_span(self, q, k, v, g, beta, cu, state, o, final_state, a_log, dt_bias, open_piece, positions, region, stream) -> None:
        """The span form of the ``call_invariant`` forward (``kernel/gdp_span_f16.py``): ``enter`` writes the plan from the
        positions, the carried chain of pieces runs every sequence from its ``state`` row and its ``open_piece`` row and
        leaves both at the sequence's last block boundary, and ``leave`` fills the rows of a refused sequence."""
        from .common.gdp_slot import MAX_TOKENS
        from .common.piece_chain import ANCHOR_HI
        from .kernel import gdp_span_f16 as span_kernels

        if final_state is None or data_ptr(final_state) != data_ptr(state):
            raise ValueError(f"{self.plan_name}: a span call writes each sequence's state in place, so final_state must be bound to the initial_state buffer")
        dense = (self.piece_bytes // 4, self.piece_bytes // (4 * self.n_heads_out), self.dim_k, 1)
        if tuple(open_piece.stride()) != dense or data_ptr(open_piece) % 16:  # the chain addresses its rows as fp32 by these strides
            raise ValueError(f"{self.plan_name}: open_piece must be dense and 16-byte aligned; got strides {list(open_piece.stride())}")
        dense = (self.n_heads_out * self.dim_v * self.dim_k, self.dim_v * self.dim_k, self.dim_k, 1)
        if tuple(state.stride()) != dense or data_ptr(state) % 16:
            raise ValueError(f"{self.plan_name}: initial_state of a span call must be dense and 16-byte aligned; got strides {list(state.stride())}")
        for name, rows in (("g", g), ("beta", beta)):  # the chain's launch takes them at this alignment
            if data_ptr(rows) % 16:
                raise ValueError(f"{self.plan_name}: {name} of a span call must start at a 16-byte aligned address")
        (long_rows,) = self.piece_carve.carve(data_ptr(open_piece), self.piece_bytes, self.device)
        buffers = dict(
            positions=positions,
            cu_seqlens=cu,
            k=k,
            v=v,
            cu_out=region["oc_cu_rest"],
            plan=region["oc_plan_rest"],
            rows=region["oc_rows"],
            good=region["oc_good"],
            enable=region["oc_enable_rest"],
            o=o,
            state=state,
            piece=open_piece,
        )
        if self.span_launch is None:
            self.span_launch = span_kernels.build_span(buffers, steps=self.expand_num, device=self.device, stream=stream)
        enter, leave = self.span_launch
        # a sequence past the first piece runs the plans the one-token step serves, as over slots
        span_kernels.run_enter(enter, buffers, total=self.q_rows, max_tokens=MAX_TOKENS if self.step_served else ANCHOR_HI, stream=stream)
        rest = dict(
            q=q,
            k=k,
            v=v,
            gate=g,
            beta=beta,
            a_log=a_log if self.safe_gate else None,
            dt_bias=dt_bias if self.safe_gate else None,
            o=o,
            cu_seqlens=region["oc_cu_rest"],
            cu_pieces=region["rest_cu_pieces"],
            main_rows=region["rest_main_rows"],
            summary_rows=region["rest_summary_rows"],
            main_count=region["rest_main_count"],
            summary_count=region["rest_summary_count"],
            work_items=region["rest_work_items"],
            work_items_summary=region["rest_work_items_summary"],
            scheduler_all=region["rest_scheduler_all"],
            scheduler_summary=region["rest_scheduler_h"],
            scheduler_prefill=region["rest_scheduler_prefill"],
            tinv_words=region["tinv_tensormaps"],
            tinv_rows=region["tinv_rows"],
            tinv_row_count=region["tinv_row_count"],
            summary_words=region["rest_fused_tensormaps"],
            prefill_words=region["rest_tensormaps"],
            tinv=region["tinv"],
            state_h=region["rest_state_h"],
            state_m=region["rest_state_m"],
            state_x=region["rest_state_x"],
            seed=state,
            composed=None,
            seed_indices=region["oc_rows"],
            final_state=state,
            final_indices=region["oc_rows"],
            checkpoints=None,
            tail_enable=region["oc_enable_rest"],
            seq_plan=region["oc_plan_rest"],
            place=region["rest_place"],
            slot_long=long_rows,
            split_tables=region["rest_split_tables"],
            work_items_first=region["rest_work_items_first"],
        )
        if self.rest_launch is None:
            self.rest_launch = self.build_chain_forward(
                **rest,
                pieces=self.rest_pieces,
                heads_out=self.n_heads_out,
                num_seqs=self.num_seqs,
                unit_chunks=self.unit_chunks,
                b_t=self.b_t,
                expand_num=self.expand_num,
                length_rule=True,
                log_gate=self.log_gate,
                safe_gate=self.safe_gate,
                use_beta_sigmoid=self.use_beta_sigmoid,
                allow_neg_eigval=self.allow_neg_eigval,
                checkpoint_every_n_tokens=0,
                scale=self.scale,
                chain_rows=self.chain_rows_per_cta(self.dim_v, self.dim_k, self.num_seqs, self.n_heads_out, self.num_sm),
                device=self.device,
                num_sm=self.num_sm,
                stream=stream,
                anchored=True,
                call_invariant_rows=True,
                apart_end=self.apart_end,
            )
        self.run_chain_forward(
            self.rest_launch,
            **rest,
            pieces=self.rest_pieces,
            heads_out=self.n_heads_out,
            num_seqs=self.num_seqs,
            checkpoint_every_n_tokens=0,
            scale=self.scale,
            stream=stream,
            row_units=int(open_piece.stride()[0]) * 4 // 16,
        )
        span_kernels.run_leave(leave, buffers, num_ctas=min(self.num_seqs, self.num_sm), stream=stream)

    def run_chain(
        self, q, k, v, g, beta, cu, state0, composed, o, final_state, state_checkpoints, a_log, dt_bias, state_indices, region, stream, lead_buffers
    ) -> None:
        """Chain prologue, T pass, fused H and M summaries, fp32 state chain seeded with initial_state, prefill over the
        pieces seeded with X, all five launched from one compiled host (kernel/gdn_chain_forward_f16.py); the checkpoint
        series keeps its unsplit layout."""
        buffers = dict(
            q=q,
            k=k,
            v=v,
            gate=g,
            beta=beta,
            a_log=a_log if self.safe_gate else None,
            dt_bias=dt_bias if self.safe_gate else None,
            o=o,
            cu_seqlens=cu,
            cu_pieces=region["cu_pieces"],
            main_rows=region["main_rows"],
            summary_rows=region["summary_rows"],
            main_count=region["main_count"],
            summary_count=region["summary_count"],
            work_items=region["work_items"],
            work_items_summary=region["work_items_summary"],
            scheduler_all=region["scheduler_all"],
            scheduler_summary=region["scheduler_h"],
            scheduler_prefill=region["scheduler_prefill"],
            tinv_words=region["tinv_tensormaps"],
            tinv_rows=region["tinv_rows"],
            tinv_row_count=region["tinv_row_count"],
            summary_words=region["fused_tensormaps"],
            prefill_words=region["tensormaps"],
            tinv=region["tinv"],
            state_h=region["state_h"],
            state_m=region["state_m"],
            state_x=region["state_x"],
            seed=state0,
            composed=composed,
            seed_indices=state_indices,
            final_state=final_state,
            final_indices=state_indices,
            checkpoints=state_checkpoints,
            lead_buffers=lead_buffers,
            l2norm_eps=self.qk_l2norm_eps,
            split_tables=region.get("split_tables"),
            work_items_first=region.get("work_items_first"),
        )
        if self.chain_launch is None:
            self.chain_launch = self.build_chain_forward(
                **buffers,
                l2norm_skip_k=self.has_k_normalized,
                pieces=self.pieces,
                heads_out=self.n_heads_out,
                num_seqs=self.num_seqs,
                unit_chunks=self.unit_chunks,
                b_t=self.b_t,
                expand_num=self.expand_num,
                length_rule=self.length_rule,
                log_gate=self.log_gate,
                safe_gate=self.safe_gate,
                use_beta_sigmoid=self.use_beta_sigmoid,
                allow_neg_eigval=self.allow_neg_eigval,
                checkpoint_every_n_tokens=self.checkpoint,
                checkpoint_after_block=self.checkpoint_after_block,
                scale=self.scale,
                chain_rows=self.chain_rows_per_cta(self.dim_v, self.dim_k, self.num_seqs, self.n_heads_out, self.num_sm),
                device=self.device,
                num_sm=self.num_sm,
                stream=stream,
                anchored=self.anchored,
                call_invariant_rows=self.call_invariant,
            )
        self.run_chain_forward(
            self.chain_launch,
            **buffers,
            pieces=self.pieces,
            heads_out=self.n_heads_out,
            num_seqs=self.num_seqs,
            checkpoint_every_n_tokens=self.checkpoint,
            scale=self.scale,
            stream=stream,
        )


class CompiledGdnBwd:
    """Compiled FROST GDN / GDP bprop plan over the resolved node buffers: dQ/dK/dV/dG/dBeta from the forward checkpoint
    series, regenerated by the recompute kernel when the port is absent.  ``chain`` runs the pieces as independent
    sequences: H, M, X from the fused summary and the forward chain (M alone when the series is passed back), G from the
    bprop summary, a reverse fp32 chain seeding every piece's outgoing gradient, the gather returning piece 0's
    d_initial_state.  The GDP bprop summary reads compact q / dO at every d_v; only the d_v = 128 main bprop reads the
    expanded pack."""

    tma_ports = TMA_PORTS

    def __init__(self, node, bwd_module, recompute_module):
        from .common.piece_chain import chain_rows_per_cta, choose_pieces, piece_capacity, piece_table_layout, ragged_pieces
        from .kernel.gdn_chain_backward_f16 import build_chain_backward, run_chain_backward
        from .kernel.gdn_warmup_backward_f16 import TAIL_BUFFERS, build_warmup_backward, run_warmup_backward
        from .common.split_k import WORK_ITEM_FIELDS, compute_ideal_chunks, max_work_items, split_scratch_rows
        from .common.tail import GATE_WORDS, choose_tail

        self.node = node
        self.bwd = bwd_module
        self.chain_rows_per_cta = chain_rows_per_cta
        self.build_chain_backward = build_chain_backward
        self.run_chain_backward = run_chain_backward
        self.build_warmup_backward = build_warmup_backward
        self.run_warmup_backward = run_warmup_backward
        self.chain_launch = None
        self.tail_buffer_names = TAIL_BUFFERS
        self.warmup_launch = None
        self.plan_name = "GdpFrostEngine (GDP_BWD)" if node.node_type.name == "GDP_BWD" else "GdnFrostEngine (GDN_BWD)"
        self.device = current_device()
        from .common.gate_bwd import scalar_gate_blocks
        from .common.host import tensormap_workspace_bytes

        self.num_householder = int(node.params.get("num_householder", 1) or 1)
        self.expand_num = self.num_householder
        self.compact_qdo = self.num_householder > 1 and int(node.inputs["v"].dim[-1]) == 64
        scale = node.params.get("scale")
        self.scale = float(scale) if scale is not None else 1.0 / math.sqrt(node.inputs["q"].dim[-1])
        self.use_qk_l2norm = bool(node.params.get("use_qk_l2norm", False))
        self.qk_l2norm_eps = qk_l2norm_eps(node.params)
        self.safe_gate = bool(node.params.get("safe_gate", False))
        self.log_gate = (node.params.get("gate_domain") or "log") == "log"
        self.wants_d_a_log = "d_a_log" in node.outputs
        self.wants_d_dt_bias = "d_dt_bias" in node.outputs
        self.use_beta_sigmoid = bool(node.params.get("use_beta_sigmoid", False))
        self.allow_neg_eigval = bool(node.params.get("allow_neg_eigval", False))

        q, v, g = node.inputs["q"], node.inputs["v"], node.inputs["g"]
        self.b_t = bwd_module.CFG.B_T
        k_dim = node.inputs["k"].dim
        total = k_dim[0] * k_dim[1] if len(k_dim) == 4 else k_dim[0]
        HK = k_dim[-2]
        self.q_rows = total // self.expand_num
        self.gate_bwd_blocks = scalar_gate_blocks(self.q_rows)
        K, V = q.dim[-1], v.dim[-1]
        HQ, HV = q.dim[1], v.dim[-2]
        HO = g.dim[1]
        B = node.inputs["cu_seqlens"].dim[0] - 1
        after_block = bool(node.params.get("checkpoint_after_block", False))
        self.has_state_checkpoints = "state_checkpoints" in node.inputs and not after_block
        self.checkpoint_cadence = 0 if after_block else int(node.params.get("checkpoint_every_n_tokens", 0) or 0)
        self.coarse_checkpoints = self.has_state_checkpoints and (
            self.checkpoint_cadence > self.b_t or node.inputs["state_checkpoints"].get_data_type().name == "FLOAT"
        )
        self.needs_recompute = not self.has_state_checkpoints or self.coarse_checkpoints
        self.io_name = "float16" if node.inputs["q"].get_data_type().name == "HALF" else "bfloat16"
        self.cu_name = "int32" if node.inputs["cu_seqlens"].get_data_type().name == "INT32" else "int64"

        self.num_sm = multiprocessor_count(self.device)
        self.batch_invariant = bool(node.params.get("batch_invariant", False))
        self.overwrite_initial_state = bool(node.params.get("overwrite_initial_state", False))
        self.num_seqs = B
        self.n_heads_out, self.total = HO, total
        self.dim_v, self.dim_k = V, K
        self.pieces, self.unit_chunks = choose_pieces(
            num_seqs=B,
            heads_out=HO,
            num_sm=self.num_sm,
            total_tokens=self.q_rows,
            b_t=self.b_t,
            cadence_tokens=self.checkpoint_cadence,
            batch_invariant=self.batch_invariant,
            expand_num=self.expand_num,
            reverse=True,
        )
        final_state_grad = "d_final_state" in node.inputs or "following_state_grad" in node.inputs
        self.chain = self.pieces > 0
        self.tail = None
        self.ragged_pieces = 0
        if not self.chain and not self.batch_invariant and "preceding_state_update" not in node.inputs and "composed_initial_state" not in node.inputs:
            self.ragged_pieces = ragged_pieces(heads_out=HO, num_sm=self.num_sm, total_tokens=self.q_rows)
        if not self.chain and not self.batch_invariant:
            self.tail = choose_tail(
                num_seqs=B,
                heads_out=HO,
                num_sm=self.num_sm,
                total_tokens=self.q_rows,
                b_t=self.b_t,
                cadence_tokens=self.checkpoint_cadence,
                expand_num=self.expand_num,
            )
            if self.tail is not None and self.tail.batch_base == 0 and ("preceding_state_update" in node.inputs or "composed_initial_state" in node.inputs):
                self.tail = None
        self.split = not self.chain and not self.batch_invariant and not self.overwrite_initial_state
        self.length_rule = self.chain and self.batch_invariant
        self.num_pieces = piece_capacity(num_seqs=B, pieces=self.pieces, total_tokens=self.q_rows, batch_invariant=self.batch_invariant) if self.chain else B
        self.pack_bwd_needed = self.num_householder > 1 and not self.compact_qdo
        self.summary_q_step = self.num_householder if self.pack_bwd_needed and self.use_qk_l2norm else 1
        self.tinv_pass = self.chain or self.needs_recompute
        self.has_context = bool(node.params.get("input_context", False))
        self.context_from_forward = self.has_context and bool(node.params.get("context_from_forward", False))
        self.context = None
        has_preceding = "preceding_state_update" in node.inputs or "composed_initial_state" in node.inputs
        if self.context_from_forward:
            from .kernel import gdn_tinv_f16 as tinv_module

            self.context = forward_apply_context(
                self.plan_name,
                normalized_rows=True,
                chunk_factors=True,
                total=total,
                num_householder=self.num_householder,
                num_seqs=B,
                h_q=HQ,
                h_k=HK,
                h_o=HO,
                d_k=K,
                d_v=V,
                b_t=self.b_t,
                io_name=self.io_name,
                num_sm=self.num_sm,
                cadence_tokens=int(node.params.get("checkpoint_every_n_tokens", 0) or 0),
                batch_invariant=self.batch_invariant,
                use_qk_l2norm=self.use_qk_l2norm,
                tinv_rows=tinv_module.tinv_rows,
                has_preceding=has_preceding,
                save_piece_states=True,
            )
        elif self.has_context:
            from .kernel import gdn_tinv_f16 as tinv_module

            self.context = backward_context(
                self.plan_name,
                normalized_rows=True,
                chunk_factors=True,
                total=total,
                num_householder=self.num_householder,
                h_q=HQ,
                h_k=HK,
                h_o=HO,
                d_k=K,
                d_v=V,
                b_t=self.b_t,
                io_name=self.io_name,
                num_sm=self.num_sm,
                cadence_tokens=self.checkpoint_cadence,
                batch_invariant=self.batch_invariant,
                use_qk_l2norm=self.use_qk_l2norm,
                tinv_rows=tinv_module.tinv_rows,
            )
        self.context_size = self.context.size if self.has_context else 0
        same_cut = (
            self.has_context
            and self.context.has_tables
            and (B == 1 or self.context_from_forward)
            and (self.pieces, self.unit_chunks) == (self.context.pieces, self.context.unit_chunks)
        )
        self.has_normalized_rows = self.has_context and self.context.has_rows
        self.has_chunk_factors = same_cut and self.chain
        self.has_piece_tables = same_cut and self.chain and not self.context_from_forward
        self.has_piece_states = (
            same_cut and self.chain and not self.has_state_checkpoints and self.context_from_forward and self.context.has_states and not final_state_grad
        )
        self.fused_h_m = self.chain and not self.has_state_checkpoints and not self.has_piece_states
        self.has_piece_transitions = same_cut and self.chain and not self.fused_h_m and not (self.context_from_forward and final_state_grad)
        self.has_m_count = self.chain and not self.fused_h_m and not self.has_piece_transitions and not final_state_grad

        same_tail_cut = (
            self.has_context
            and self.context_from_forward
            and self.tail is not None
            and self.context.has_tail_tables
            and (self.tail.num_seqs, self.tail.pieces, self.tail.unit_chunks, self.tail.batch_base, self.tail.first_head_lo) == self.context.tail_key
            and not final_state_grad
        )
        self.has_tail_states = same_tail_cut and not self.has_state_checkpoints and self.context.has_tail_states
        self.tail_fused_h_m = (self.tail is not None) and not self.has_state_checkpoints and not self.has_tail_states
        self.has_tail_transitions = same_tail_cut and not self.tail_fused_h_m

        same_ragged_cut = (
            self.has_context
            and self.context_from_forward
            and bool(self.ragged_pieces)
            and self.context.has_ragged_tables
            and (self.ragged_pieces, self.unit_chunks) == self.context.ragged_key
            and not final_state_grad
        )
        self.has_ragged_states = same_ragged_cut and not self.has_state_checkpoints and self.context.has_ragged_states
        self.ragged_fused_h_m = bool(self.ragged_pieces) and not self.has_state_checkpoints and not self.has_ragged_states
        self.has_ragged_transitions = same_ragged_cut and not self.ragged_fused_h_m

        layout = WorkspaceLayout()
        regions = []
        off_scheduler = layout.add(40 if self.chain else 16)
        regions += [
            ("scheduler_recompute", off_scheduler, "int32", (2,)),
            ("scheduler_bwd", off_scheduler + 8, "int32", (2,)),
        ]
        if self.chain:
            from .kernel import gdn_bprop_summary_f16 as summary_module

            self.summary_tensormap_words = tensormap_workspace_bytes(summary_module, self.num_pieces, self.num_householder) // 8
            regions += [
                ("scheduler_summary", off_scheduler + 16, "int32", (2,)),
                ("scheduler_m", off_scheduler + 24, "int32", (2,)),
                ("scheduler_series", off_scheduler + 32, "int32", (2,)),
                ("scheduler_all", off_scheduler, "int32", (10,)),
                ("summary_tensormaps", layout.add(self.summary_tensormap_words * 8), "int64", (self.summary_tensormap_words,)),
            ]
        else:
            regions.append(("scheduler_all", off_scheduler, "int32", (4,)))
        self.tensormap_words = tensormap_workspace_bytes(bwd_module, self.num_pieces, self.num_householder) // 8
        regions.append(("tensormaps", layout.add(self.tensormap_words * 8), "int64", (self.tensormap_words,)))
        if "following_state_grad" in node.inputs:
            regions.append(("composed_dstate", layout.add(HO * V * K * 4, align=16), "float32", (1, HO, V, K)))
        if self.needs_recompute:
            self.state_checkpoints_rows = max(total // self.b_t + self.num_pieces, 1)
            regions.append(
                ("state_checkpoints", layout.add(self.state_checkpoints_rows * HO * K * V * 2), self.io_name, (self.state_checkpoints_rows, HO, V, K))
            )
        self.recompute_tensormap_words = tensormap_workspace_bytes(recompute_module, self.num_pieces, self.num_householder) // 8
        if self.needs_recompute and not self.chain:
            regions.append(("recompute_tensormaps", layout.add(self.recompute_tensormap_words * 8), "int64", (self.recompute_tensormap_words,)))
        if self.chain:
            regions.append(("recompute_tensormaps_m", layout.add(self.recompute_tensormap_words * 8), "int64", (self.recompute_tensormap_words,)))
            if self.needs_recompute:
                regions.append(("recompute_tensormaps_series", layout.add(self.recompute_tensormap_words * 8), "int64", (self.recompute_tensormap_words,)))
        if self.fused_h_m:
            from .kernel import gdn_summary_f16 as fused_module

            self.fused_tensormap_words = tensormap_workspace_bytes(fused_module, self.num_pieces, self.num_householder) // 8
            regions.append(("fused_tensormaps", layout.add(self.fused_tensormap_words * 8), "int64", (self.fused_tensormap_words,)))
        if self.coarse_checkpoints:
            interval_chunks = self.checkpoint_cadence // self.b_t
            span_chunks = interval_chunks
            if not self.batch_invariant:
                ideal = compute_ideal_chunks(total, HO, self.num_sm, self.b_t)
                span_chunks = interval_chunks * max(1, ideal // interval_chunks)
            self.recompute_span_tokens = span_chunks * self.b_t
            self.recompute_item_rows = max((total // (self.b_t * span_chunks) + 2 * self.num_pieces) * HO, 1)
            regions.append(
                ("work_items_recompute", layout.add(self.recompute_item_rows * WORK_ITEM_FIELDS * 4), "int32", (self.recompute_item_rows, WORK_ITEM_FIELDS))
            )
            regions.append(("work_count_recompute", layout.add(4), "int32", (1,)))
        self.fold_dq = HQ < HO
        self.fold_dk = HK < HO
        self.fold_dv = HV < HO
        dq_rows = self.q_rows if self.compact_qdo else total
        if self.fold_dq:
            regions.append(("dq_ho", layout.add(dq_rows * HO * K * 2), self.io_name, (dq_rows, HO, K)))
        if self.fold_dk:
            regions.append(("dk_ho", layout.add(total * HO * K * 2), self.io_name, (total, HO, K)))
        if self.fold_dv:
            regions.append(("dv_ho", layout.add(total * HO * V * 2), self.io_name, (total, HO, V)))
        l2norm_rows = self.q_rows if self.compact_qdo else total
        if self.use_qk_l2norm and not self.has_normalized_rows:
            regions.append(("q_n", layout.add(l2norm_rows * HQ * K * 2), self.io_name, (l2norm_rows, HQ, K)))
            regions.append(("k_n", layout.add(total * HK * K * 2), self.io_name, (total, HK, K)))
            regions.append(("inv_q", layout.add(l2norm_rows * HQ * 4), "float32", (l2norm_rows, HQ)))
            regions.append(("inv_k", layout.add(total * HK * 4), "float32", (total, HK)))
        if self.wants_d_a_log:
            regions.append(("gate_part_a", layout.add(self.gate_bwd_blocks * HO * 4), "float32", (self.gate_bwd_blocks * HO,)))
        if self.wants_d_dt_bias:
            regions.append(("gate_part_dt", layout.add(self.gate_bwd_blocks * HO * 4), "float32", (self.gate_bwd_blocks * HO,)))
        self.pack_expands_q = self.pack_bwd_needed and not self.use_qk_l2norm
        if self.pack_bwd_needed:
            if self.pack_expands_q:
                regions.append(("q_x", layout.add(total * HQ * K * 2), self.io_name, (total, HQ, K)))
            regions.append(("do_x", layout.add(total * HO * V * 2), self.io_name, (total, HO, V)))
            regions.append(("dq_x", layout.add(total * HQ * K * 2), self.io_name, (total, HQ, K)))
        self.n_tiles = self.num_pieces * HO
        if self.split:
            self.ideal = compute_ideal_chunks(total, HO, self.num_sm, self.b_t)
            self.work_item_rows = max_work_items(total, B, HO, self.ideal, self.b_t, self.num_sm)
        else:
            self.ideal = None
            self.work_item_rows = self.n_tiles
        regions.append(("work_items", layout.add(self.work_item_rows * WORK_ITEM_FIELDS * 4), "int32", (self.work_item_rows, WORK_ITEM_FIELDS)))
        regions.append(("work_count", layout.add(4), "int32", (1,)))
        if self.tail is not None or self.ragged_pieces:
            off_gate = layout.add(4 * GATE_WORDS, align=16)
            regions += [("gate", off_gate, "int32", (GATE_WORDS,)), ("ragged_enable", off_gate + 8, "int32", (1,))]
        if self.split:
            self.chunk_scratch_rows = split_scratch_rows(total, B, HO, self.b_t)
            regions.append(("item_scratch", layout.add(self.work_item_rows * WORK_ITEM_FIELDS * 4), "int32", (self.work_item_rows, WORK_ITEM_FIELDS)))
            regions.append(("chunk_scratch", layout.add(self.chunk_scratch_rows * HO * 4), "float32", (self.chunk_scratch_rows, HO)))
        if self.chain:
            table = piece_table_layout(B, self.pieces, HO, capacity=self.num_pieces)
            off_piece_table = layout.add(table.nbytes)
            state_shape = (self.num_pieces, HO, V, K)
            regions += [
                ("main_rows", off_piece_table + table.main_rows, "int32", (B + 1,)),
                ("summary_rows", off_piece_table + table.summary_rows, "int32", (B + 1,)),
                ("cu_pieces", off_piece_table + table.cu_pieces, "int32", (self.num_pieces + 1,)),
                ("main_count", off_piece_table + table.main_count, "int32", (1,)),
                ("summary_count", off_piece_table + table.summary_count, "int32", (1,)),
                ("work_items_summary", layout.add(table.item_rows * WORK_ITEM_FIELDS * 4), "int32", (table.item_rows, WORK_ITEM_FIELDS)),
                ("state_dx_end", layout.add(self.num_pieces * HO * V * K * 4), "float32", state_shape),
            ]
            if not self.has_piece_transitions:
                regions.append(("state_m", layout.add(self.num_pieces * HO * K * K * 4), "float32", (self.num_pieces, HO, K, K)))
            if self.has_m_count:
                regions.append(("m_count", layout.add(4), "int32", (1,)))
            if not self.has_piece_tables:
                regions.append(("state_g", layout.add(self.num_pieces * HO * V * K * 4), "float32", state_shape))
            if not self.has_state_checkpoints and not self.has_piece_states:
                regions.append(("state_h", layout.add(self.num_pieces * HO * V * K * 4), "float32", state_shape))
                regions.append(("state_x", layout.add(self.num_pieces * HO * V * K * 4), "float32", state_shape))
        if self.tinv_pass:
            from .kernel import gdn_tinv_f16 as tinv_module

            rows = tinv_module.tinv_rows(self.q_rows, self.num_pieces, self.expand_num, self.b_t)
            if not self.has_chunk_factors:
                regions.append(("tinv", layout.add(rows * HO * self.b_t * self.b_t * 2), self.io_name, (rows, HO, self.b_t, self.b_t)))
            tinv_words = tensormap_workspace_bytes(tinv_module, self.num_pieces, self.num_householder) // 8
            regions.append(("tinv_tensormaps", layout.add(tinv_words * 8, align=128), "int64", (tinv_words,)))
            regions.append(("tinv_rows", layout.add(rows * 16), "int32", (rows, 4)))
            regions.append(("tinv_row_count", layout.add(4), "int32", (1,)))
        if self.tail is not None:
            from .kernel import gdn_bprop_summary_f16 as tail_summary_module
            from .kernel import gdn_tinv_f16 as tail_tinv_module

            tail = self.tail
            self.tail_pieces_total = tail.num_seqs * tail.pieces
            tail_tiles = self.tail_pieces_total * HO
            off_tail_scheduler = layout.add(40)
            regions += [
                ("tail_scheduler_recompute", off_tail_scheduler, "int32", (2,)),
                ("tail_scheduler_bwd", off_tail_scheduler + 8, "int32", (2,)),
                ("tail_scheduler_summary", off_tail_scheduler + 16, "int32", (2,)),
                ("tail_scheduler_m", off_tail_scheduler + 24, "int32", (2,)),
                ("tail_scheduler_series", off_tail_scheduler + 32, "int32", (2,)),
                ("tail_scheduler_all", off_tail_scheduler, "int32", (10,)),
            ]
            words = tensormap_workspace_bytes(tail_summary_module, self.tail_pieces_total, self.num_householder) // 8
            regions.append(("tail_summary_tensormaps", layout.add(words * 8), "int64", (words,)))
            words = tensormap_workspace_bytes(bwd_module, self.tail_pieces_total, self.num_householder) // 8
            regions.append(("tail_tensormaps", layout.add(words * 8), "int64", (words,)))
            words = tensormap_workspace_bytes(recompute_module, self.tail_pieces_total, self.num_householder) // 8
            regions.append(("tail_recompute_tensormaps_m", layout.add(words * 8), "int64", (words,)))
            if self.needs_recompute:
                regions.append(("tail_recompute_tensormaps_series", layout.add(words * 8), "int64", (words,)))
            if self.tail_fused_h_m:
                from .kernel import gdn_summary_f16 as tail_fused_module

                words = tensormap_workspace_bytes(tail_fused_module, self.tail_pieces_total, self.num_householder) // 8
                regions.append(("tail_fused_tensormaps", layout.add(words * 8), "int64", (words,)))
            if self.coarse_checkpoints:
                rows = max((total // self.recompute_span_tokens + 2 * self.tail_pieces_total) * HO, 1)
                regions.append(("tail_work_items_recompute", layout.add(rows * WORK_ITEM_FIELDS * 4), "int32", (rows, WORK_ITEM_FIELDS)))
                regions.append(("tail_work_count_recompute", layout.add(4), "int32", (1,)))
                regions.append(("tail_seed_row_base", layout.add(4), "int32", (1,)))
            regions.append(("tail_work_items", layout.add(tail_tiles * WORK_ITEM_FIELDS * 4), "int32", (tail_tiles, WORK_ITEM_FIELDS)))
            table = piece_table_layout(tail.num_seqs, tail.pieces, HO)
            off_tail_table = layout.add(table.nbytes)
            state_shape = (self.tail_pieces_total, HO, V, K)
            regions += [
                ("tail_main_rows", off_tail_table + table.main_rows, "int32", (tail.num_seqs + 1,)),
                ("tail_summary_rows", off_tail_table + table.summary_rows, "int32", (tail.num_seqs + 1,)),
                ("tail_cu_pieces", off_tail_table + table.cu_pieces, "int32", (self.tail_pieces_total + 1,)),
                ("tail_main_count", off_tail_table + table.main_count, "int32", (1,)),
                ("tail_summary_count", off_tail_table + table.summary_count, "int32", (1,)),
                ("tail_work_items_summary", layout.add(table.item_rows * WORK_ITEM_FIELDS * 4), "int32", (table.item_rows, WORK_ITEM_FIELDS)),
                ("tail_state_g", layout.add(self.tail_pieces_total * HO * V * K * 4), "float32", state_shape),
                ("tail_state_dx_end", layout.add(self.tail_pieces_total * HO * V * K * 4), "float32", state_shape),
            ]
            if not self.has_tail_transitions:
                regions.append(("tail_state_m", layout.add(self.tail_pieces_total * HO * K * K * 4), "float32", (self.tail_pieces_total, HO, K, K)))
            if self.tail_fused_h_m:
                regions.append(("tail_state_h", layout.add(self.tail_pieces_total * HO * V * K * 4), "float32", state_shape))
                regions.append(("tail_state_x", layout.add(self.tail_pieces_total * HO * V * K * 4), "float32", state_shape))
            if not self.tinv_pass:
                rows = tail_tinv_module.tinv_rows(self.q_rows, self.tail_pieces_total, self.expand_num, self.b_t)
                regions.append(("tail_tinv", layout.add(rows * HO * self.b_t * self.b_t * 2), self.io_name, (rows, HO, self.b_t, self.b_t)))
                words = tensormap_workspace_bytes(tail_tinv_module, self.tail_pieces_total, self.num_householder) // 8
                regions.append(("tail_tinv_tensormaps", layout.add(words * 8, align=128), "int64", (words,)))
                regions.append(("tail_tinv_rows", layout.add(rows * 16), "int32", (rows, 4)))
                regions.append(("tail_tinv_row_count", layout.add(4), "int32", (1,)))
        if self.ragged_pieces:
            from .kernel import gdn_bprop_summary_f16 as ragged_summary_module
            from .kernel import gdn_tinv_f16 as ragged_tinv_module

            slots = piece_capacity(num_seqs=B, pieces=self.ragged_pieces, total_tokens=self.q_rows, batch_invariant=True)
            ragged_tiles = slots * HO
            off_ragged_scheduler = layout.add(40)
            regions += [
                ("ragged_scheduler_recompute", off_ragged_scheduler, "int32", (2,)),
                ("ragged_scheduler_bwd", off_ragged_scheduler + 8, "int32", (2,)),
                ("ragged_scheduler_summary", off_ragged_scheduler + 16, "int32", (2,)),
                ("ragged_scheduler_m", off_ragged_scheduler + 24, "int32", (2,)),
                ("ragged_scheduler_series", off_ragged_scheduler + 32, "int32", (2,)),
                ("ragged_scheduler_all", off_ragged_scheduler, "int32", (10,)),
            ]
            words = tensormap_workspace_bytes(ragged_summary_module, slots, self.num_householder) // 8
            regions.append(("ragged_summary_tensormaps", layout.add(words * 8), "int64", (words,)))
            words = tensormap_workspace_bytes(bwd_module, slots, self.num_householder) // 8
            regions.append(("ragged_tensormaps", layout.add(words * 8), "int64", (words,)))
            words = tensormap_workspace_bytes(recompute_module, slots, self.num_householder) // 8
            regions.append(("ragged_recompute_tensormaps_m", layout.add(words * 8), "int64", (words,)))
            if self.needs_recompute:
                regions.append(("ragged_recompute_tensormaps_series", layout.add(words * 8), "int64", (words,)))
            if self.ragged_fused_h_m:
                from .kernel import gdn_summary_f16 as ragged_fused_module

                words = tensormap_workspace_bytes(ragged_fused_module, slots, self.num_householder) // 8
                regions.append(("ragged_fused_tensormaps", layout.add(words * 8), "int64", (words,)))
            if self.coarse_checkpoints:
                rows = max((total // self.recompute_span_tokens + 2 * slots) * HO, 1)
                regions.append(("ragged_work_items_recompute", layout.add(rows * WORK_ITEM_FIELDS * 4), "int32", (rows, WORK_ITEM_FIELDS)))
                regions.append(("ragged_work_count_recompute", layout.add(4), "int32", (1,)))
                regions.append(("ragged_seed_row_base", layout.add(4), "int32", (1,)))
            regions.append(("ragged_work_items", layout.add(ragged_tiles * WORK_ITEM_FIELDS * 4), "int32", (ragged_tiles, WORK_ITEM_FIELDS)))
            table = piece_table_layout(B, self.ragged_pieces, HO, capacity=slots)
            off_ragged_table = layout.add(table.nbytes)
            state_shape = (slots, HO, V, K)
            regions += [
                ("ragged_main_rows", off_ragged_table + table.main_rows, "int32", (B + 1,)),
                ("ragged_summary_rows", off_ragged_table + table.summary_rows, "int32", (B + 1,)),
                ("ragged_cu_pieces", off_ragged_table + table.cu_pieces, "int32", (slots + 1,)),
                ("ragged_main_count", off_ragged_table + table.main_count, "int32", (1,)),
                ("ragged_summary_count", off_ragged_table + table.summary_count, "int32", (1,)),
                ("ragged_work_items_summary", layout.add(table.item_rows * WORK_ITEM_FIELDS * 4), "int32", (table.item_rows, WORK_ITEM_FIELDS)),
                ("ragged_state_g", layout.add(slots * HO * V * K * 4), "float32", state_shape),
                ("ragged_state_dx_end", layout.add(slots * HO * V * K * 4), "float32", state_shape),
            ]
            if not self.has_ragged_transitions:
                regions.append(("ragged_state_m", layout.add(slots * HO * K * K * 4), "float32", (slots, HO, K, K)))
            if self.ragged_fused_h_m:
                regions.append(("ragged_state_h", layout.add(slots * HO * V * K * 4), "float32", state_shape))
                regions.append(("ragged_state_x", layout.add(slots * HO * V * K * 4), "float32", state_shape))
            if not self.tinv_pass:
                rows = ragged_tinv_module.tinv_rows(self.q_rows, slots, self.expand_num, self.b_t)
                regions.append(("ragged_tinv", layout.add(rows * HO * self.b_t * self.b_t * 2), self.io_name, (rows, HO, self.b_t, self.b_t)))
                words = tensormap_workspace_bytes(ragged_tinv_module, slots, self.num_householder) // 8
                regions.append(("ragged_tinv_tensormaps", layout.add(words * 8, align=128), "int64", (words,)))
                regions.append(("ragged_tinv_rows", layout.add(rows * 16), "int32", (rows, 4)))
                regions.append(("ragged_tinv_row_count", layout.add(4), "int32", (1,)))
        self.recompute_orders = self.needs_recompute and not self.coarse_checkpoints
        self.bwd_orders = not self.recompute_orders
        self.workspace_size = layout.size
        self.workspace_regions = tuple(regions)
        self.carve_names = [name for name, off, dt, shape in regions]
        self.carve = carve_plan(self.plan_name, [(off, dt, shape) for name, off, dt, shape in regions])

    def workspace_bytes(self) -> int:
        return self.workspace_size

    def bind(self, names) -> None:
        pos = {name: i for i, name in enumerate(names)}
        self.index_q = pos["q"]
        self.index_k = pos["k"]
        self.index_v = pos["v"]
        self.index_g = pos["g"]
        self.index_beta = pos["beta"]
        self.index_cu_seqlens = pos["cu_seqlens"]
        self.index_do = pos["dO"]
        self.index_state_checkpoints = pos.get("state_checkpoints")
        self.index_initial_state = pos.get("initial_state")
        self.index_d_final_state = pos.get("d_final_state")
        self.index_dq = pos["dQ"]
        self.index_dk = pos["dK"]
        self.index_dv = pos["dV"]
        self.index_dg = pos["dG"]
        self.index_dbeta = pos["dBeta"]
        self.index_d_initial_state = pos.get("d_initial_state")
        self.index_a_log = pos.get("a_log")
        self.index_dt_bias = pos.get("dt_bias")
        self.index_d_a_log = pos.get("d_a_log")
        self.index_d_dt_bias = pos.get("d_dt_bias")
        self.index_following_state_grad = pos.get("following_state_grad")
        self.index_following_transition = pos.get("following_transition")
        self.index_composed = pos.get("composed_initial_state")
        if self.tail is not None:
            positions = pos | {name: len(names) + i for i, name in enumerate(self.carve_names)}
            if self.has_context:
                positions |= {"context_" + name: len(names) + len(self.carve_names) + i for i, name in enumerate(self.context.names)}
            coarse = self.coarse_checkpoints
            rows = "context_" if self.has_normalized_rows else ""
            aliases = {
                "series_items": "tail_work_items_recompute",
                "series_count": "tail_work_count_recompute",
                "recompute_items": ("tail_work_items_recompute" if coarse else "tail_work_items") if self.needs_recompute else None,
                "recompute_count": ("tail_work_count_recompute" if coarse else "tail_main_count") if self.needs_recompute else None,
                "tinv_words": "tail_tinv_tensormaps",
                "summary_words": "tail_fused_tensormaps",
                "recompute_m_words": "tail_recompute_tensormaps_m",
                "series_words": "tail_recompute_tensormaps_series",
                "bprop_summary_words": "tail_summary_tensormaps",
                "bprop_words": "tail_tensormaps",
                "summary_q": "q" if self.pack_expands_q or not self.use_qk_l2norm else rows + "q_n",
                "summary_do": "dO",
                "tinv": "tinv" if self.tinv_pass else "tail_tinv",
                "state_h_summary": "tail_state_h",
                "state_m_main": "context_tail_state_m" if self.has_tail_transitions else "tail_state_m",
                "state_h_chain": "tail_state_h",
                "state_m_chain": "context_tail_state_m" if self.has_tail_transitions else "tail_state_m",
                "state_x_chain": "tail_state_x",
                "seed": "initial_state",
                "state_x_series": "context_tail_state_x" if self.has_tail_states else "tail_state_x",
                "dseed": "d_final_state",
            }
            absent = len(names) + len(self.carve_names) + (len(self.context.names) if self.has_context else 0)
            indices = [positions.get(aliases.get(name, "tail_" + name), absent) for name in self.tail_buffer_names]
            self.tail_buffers = itemgetter(*indices)
            self.tail_scalars = (
                int(self.tail.pieces),
                int(self.tail.num_seqs),
                int(self.recompute_span_tokens if coarse else 0) // self.b_t,
                int(self.tail.batch_base),
                int(self.tail.first_head_lo),
            )
        if self.ragged_pieces:
            positions = pos | {name: len(names) + i for i, name in enumerate(self.carve_names)}
            if self.has_context:
                positions |= {"context_" + name: len(names) + len(self.carve_names) + i for i, name in enumerate(self.context.names)}
            coarse = self.coarse_checkpoints
            rows = "context_" if self.has_normalized_rows else ""
            aliases = {
                "series_items": "ragged_work_items_recompute",
                "series_count": "ragged_work_count_recompute",
                "recompute_items": ("ragged_work_items_recompute" if coarse else "ragged_work_items") if self.needs_recompute else None,
                "recompute_count": ("ragged_work_count_recompute" if coarse else "ragged_main_count") if self.needs_recompute else None,
                "tinv_words": "ragged_tinv_tensormaps",
                "summary_words": "ragged_fused_tensormaps",
                "recompute_m_words": "ragged_recompute_tensormaps_m",
                "series_words": "ragged_recompute_tensormaps_series",
                "bprop_summary_words": "ragged_summary_tensormaps",
                "bprop_words": "ragged_tensormaps",
                "summary_q": "q" if self.pack_expands_q or not self.use_qk_l2norm else rows + "q_n",
                "summary_do": "dO",
                "tinv": "tinv" if self.tinv_pass else "ragged_tinv",
                "state_h_summary": "ragged_state_h",
                "state_m_main": "context_ragged_state_m" if self.has_ragged_transitions else "ragged_state_m",
                "state_h_chain": "ragged_state_h",
                "state_m_chain": "context_ragged_state_m" if self.has_ragged_transitions else "ragged_state_m",
                "state_x_chain": "ragged_state_x",
                "seed": "initial_state",
                "state_x_series": "context_ragged_state_x" if self.has_ragged_states else "ragged_state_x",
                "dseed": "d_final_state",
            }
            absent = len(names) + len(self.carve_names) + (len(self.context.names) if self.has_context else 0)
            indices = [positions.get(aliases.get(name, "ragged_" + name), absent) for name in self.tail_buffer_names]
            self.ragged_buffers = itemgetter(*indices)
            self.ragged_scalars = (
                int(self.ragged_pieces),
                int(self.num_seqs),
                int(self.recompute_span_tokens if coarse else 0) // self.b_t,
                0,
                0,
            )

    def run(self, views, workspace, stream, context=None) -> None:
        q = views[self.index_q]
        k = views[self.index_k]
        v = views[self.index_v]
        g = views[self.index_g]
        beta = views[self.index_beta]
        cu = views[self.index_cu_seqlens]
        do = views[self.index_do]
        state_checkpoints = views[self.index_state_checkpoints] if self.index_state_checkpoints is not None else None
        state0 = views[self.index_initial_state] if self.index_initial_state is not None else None
        dstate_in = views[self.index_d_final_state] if self.index_d_final_state is not None else None
        composed = views[self.index_composed] if self.index_composed is not None else None
        dq = views[self.index_dq]
        dk = views[self.index_dk]
        dv = views[self.index_dv]
        dg = views[self.index_dg]
        dbeta = views[self.index_dbeta]
        dstate0 = views[self.index_d_initial_state] if self.index_d_initial_state is not None else None
        a_log = views[self.index_a_log] if self.index_a_log is not None else None
        dt_bias = views[self.index_dt_bias] if self.index_dt_bias is not None else None
        d_a_log = views[self.index_d_a_log] if self.index_d_a_log is not None else None
        d_dt_bias = views[self.index_d_dt_bias] if self.index_d_dt_bias is not None else None
        stream = require_stream(stream, type(self).__name__)

        region = dict(zip(self.carve_names, workspace.carve(self.carve)))
        context_region = self.context.regions(context) if self.has_context else {}
        q_n = context_region["q_n"] if self.has_normalized_rows else region.get("q_n")
        k_n = context_region["k_n"] if self.has_normalized_rows else region.get("k_n")
        inv_q = context_region["inv_q"] if self.has_normalized_rows else region.get("inv_q")
        inv_k = context_region["inv_k"] if self.has_normalized_rows else region.get("inv_k")
        tinv = context_region["tinv"] if self.has_chunk_factors else region.get("tinv")
        state_m = context_region["state_m"] if self.has_piece_transitions else region.get("state_m")
        state_g = context_region["state_g"] if self.has_piece_tables else region.get("state_g")
        state_x = context_region["state_x"] if self.has_piece_states else region.get("state_x")
        fold = self.index_following_state_grad is not None
        dcomposed = region["composed_dstate"] if fold else None
        scheduler_recompute = region["scheduler_recompute"]
        scheduler_bwd = region["scheduler_bwd"]
        work_items = region["work_items"]
        work_count = region["work_count"]
        dq_node = None
        q_compact, do_compact = q, do
        normalize = self.use_qk_l2norm and not self.has_normalized_rows
        lead_buffers = (
            views[self.index_following_state_grad] if fold else None,
            views[self.index_following_transition] if fold else None,
            dstate_in if fold else None,
            dcomposed,
            q if self.pack_expands_q else None,
            region["q_x"] if self.pack_expands_q else None,
            do if self.pack_bwd_needed else None,
            region["do_x"] if self.pack_bwd_needed else None,
            q if normalize else None,
            k if normalize else None,
            inv_q if normalize else None,
            inv_k if normalize else None,
        )
        if self.pack_bwd_needed:
            do = region["do_x"]
            if self.pack_expands_q:
                q = region["q_x"]
            dq_node = dq
            dq = region["dq_x"]
        if self.use_qk_l2norm:
            q, k = q_n, k_n
        summary_q = q_compact if self.pack_expands_q else q
        summary_do = do_compact
        dq_out = region["dq_ho"] if self.fold_dq else dq
        dk_out = region["dk_ho"] if self.fold_dk else dk
        dv_out = region["dv_ho"] if self.fold_dv else dv
        post_buffers = (
            *((dg, g, a_log, dt_bias, region.get("gate_part_a"), region.get("gate_part_dt"), d_a_log, d_dt_bias) if self.safe_gate else (None,) * 8),
            *((dq_out, dq) if self.fold_dq else (None, None)),
            *((dk_out, dk) if self.fold_dk else (None, None)),
            *((dv_out, dv) if self.fold_dv else (None, None)),
            *((dq, dq_node) if dq_node is not None else (None, None)),
        )

        if self.chain:
            self.run_chain(
                q,
                k,
                v,
                g,
                beta,
                do,
                summary_q,
                summary_do,
                cu,
                state_checkpoints,
                state0,
                dstate_in,
                composed,
                dcomposed,
                dq_out,
                dk_out,
                dv_out,
                dg,
                dbeta,
                dstate0,
                a_log,
                dt_bias,
                region,
                stream,
                tinv,
                state_m,
                state_g,
                state_x,
                inv_q,
                inv_k,
                lead_buffers,
                post_buffers,
            )
        else:
            checkpoint_series = state_checkpoints if (self.has_state_checkpoints and not self.coarse_checkpoints) else region["state_checkpoints"]
            coarse = self.coarse_checkpoints
            buffers = dict(
                q=q,
                k=k,
                v=v,
                do=do,
                dq=dq_out,
                dk=dk_out,
                dv=dv_out,
                gate=g,
                beta=beta,
                a_log=a_log if self.safe_gate else None,
                dt_bias=dt_bias if self.safe_gate else None,
                cu_seqlens=cu,
                tinv=tinv,
                tinv_words=region.get("tinv_tensormaps"),
                tinv_rows=region.get("tinv_rows"),
                tinv_row_count=region.get("tinv_row_count"),
                checkpoints=checkpoint_series,
                seed_checkpoints=state_checkpoints if coarse else None,
                state_in=state0 if self.needs_recompute and not coarse else None,
                composed=composed if self.needs_recompute and not coarse else None,
                work_items=work_items,
                work_count=work_count,
                series_items=(region["work_items_recompute"] if coarse else work_items) if self.needs_recompute else None,
                series_count=(region["work_count_recompute"] if coarse else work_count) if self.needs_recompute else None,
                item_scratch=region.get("item_scratch"),
                chunk_scratch=region.get("chunk_scratch"),
                scheduler_all=region["scheduler_all"],
                scheduler_recompute=scheduler_recompute,
                recompute_words=region.get("recompute_tensormaps"),
                bprop_words=region["tensormaps"],
                dgate=dg,
                dbeta=dbeta,
                dstate0=dstate0,
                dstate_in=dstate_in,
                dcomposed=dcomposed,
                inv_q=inv_q,
                inv_k=inv_k,
                scheduler_bwd=scheduler_bwd,
                item_limit_word=region.get("gate"),
                tail_scalars=self.tail_scalars if self.tail is not None else (0,) * 5 if self.ragged_pieces else (),
                tail_buffers=(
                    self.tail_buffers((*views, *region.values(), *context_region.values(), None))
                    if self.tail is not None
                    else (None,) * len(self.tail_buffer_names) if self.ragged_pieces else ()
                ),
                ragged_enable=region.get("ragged_enable") if self.ragged_pieces else None,
                ragged_scalars=self.ragged_scalars if self.ragged_pieces else (),
                ragged_buffers=self.ragged_buffers((*views, *region.values(), *context_region.values(), None)) if self.ragged_pieces else (),
                lead_buffers=lead_buffers,
                l2norm_eps=self.qk_l2norm_eps,
                gate_blocks=self.gate_bwd_blocks,
                post_buffers=post_buffers,
            )
            seeds = dict(
                seed_span_tokens=self.recompute_span_tokens if coarse else 0,
                seed_every_n_tokens=self.checkpoint_cadence if coarse else 0,
            )
            if self.warmup_launch is None:
                tail = self.tail
                self.warmup_launch = self.build_warmup_backward(
                    bprop_module=self.bwd,
                    **buffers,
                    ragged_pieces=self.ragged_pieces,
                    ragged_unit_chunks=self.unit_chunks if self.ragged_pieces else 0,
                    ragged_chain_rows=(
                        self.chain_rows_per_cta(self.dim_v, self.dim_k, self.num_seqs, self.n_heads_out, self.num_sm) if self.ragged_pieces else 0
                    ),
                    ragged_has_piece_transitions=self.has_ragged_transitions,
                    **seeds,
                    scale=self.scale,
                    use_initial_state=state0 is not None or composed is not None,
                    tail=tail,
                    tail_chain_rows=self.chain_rows_per_cta(self.dim_v, self.dim_k, tail.num_seqs, self.n_heads_out, self.num_sm) if tail is not None else 0,
                    tail_has_piece_transitions=self.has_tail_transitions,
                    tail_summary_q_step=self.summary_q_step,
                    split=self.split,
                    n_tiles=self.n_tiles,
                    ideal_chunks=self.ideal,
                    num_sm=self.num_sm,
                    b_t=self.b_t,
                    expand_num=self.expand_num,
                    tinv_pass=self.tinv_pass,
                    recompute=self.needs_recompute,
                    recompute_orders=self.recompute_orders,
                    coarse=coarse,
                    bwd_orders=self.bwd_orders,
                    compact_qdo=self.compact_qdo,
                    log_gate=self.log_gate,
                    safe_gate=self.safe_gate,
                    use_beta_sigmoid=self.use_beta_sigmoid,
                    allow_neg_eigval=self.allow_neg_eigval,
                    device=self.device,
                    stream=stream,
                )
            self.run_warmup_backward(
                *self.warmup_launch,
                **buffers,
                **seeds,
                scale=self.scale,
                b_t=self.b_t,
                tinv_pass=self.tinv_pass,
                recompute=self.needs_recompute,
                recompute_orders=self.recompute_orders,
                coarse=coarse,
                bwd_orders=self.bwd_orders,
                compact_qdo=self.compact_qdo,
                stream=stream,
            )
        return None

    def run_chain(
        self,
        q,
        k,
        v,
        g,
        beta,
        do,
        summary_q,
        summary_do,
        cu,
        state_checkpoints,
        state0,
        dstate_in,
        composed,
        dcomposed,
        dq_out,
        dk_out,
        dv_out,
        dg,
        dbeta,
        dstate0,
        a_log,
        dt_bias,
        region,
        stream,
        tinv,
        state_m,
        state_g,
        state_x,
        inv_q,
        inv_k,
        lead_buffers,
        post_buffers,
    ) -> None:
        """Chain prologue, T pass, H and M summaries (M alone when the series is passed back), forward chain X, G summary,
        reverse chain seeded with d_final_state, dense series (the forward's or the seeded recompute), bprop over the
        pieces."""
        coarse = self.coarse_checkpoints
        buffers = dict(
            q=q,
            k=k,
            v=v,
            do=do,
            gate=g,
            beta=beta,
            a_log=a_log if self.safe_gate else None,
            dt_bias=dt_bias if self.safe_gate else None,
            cu_seqlens=cu,
            cu_pieces=region["cu_pieces"],
            main_rows=region["main_rows"],
            summary_rows=region["summary_rows"],
            main_count=region["main_count"],
            summary_count=region["summary_count"],
            work_items=region["work_items"],
            work_items_summary=region["work_items_summary"],
            series_items=region.get("work_items_recompute"),
            series_count=region.get("work_count_recompute"),
            scheduler_all=region["scheduler_all"],
            scheduler_recompute=region["scheduler_recompute"],
            scheduler_m=region["scheduler_m"],
            scheduler_series=region["scheduler_series"],
            scheduler_summary=region["scheduler_summary"],
            scheduler_bwd=region["scheduler_bwd"],
            tinv_words=region["tinv_tensormaps"],
            tinv_rows=region["tinv_rows"],
            tinv_row_count=region["tinv_row_count"],
            summary_words=region.get("fused_tensormaps"),
            recompute_m_words=region["recompute_tensormaps_m"],
            series_words=region.get("recompute_tensormaps_series"),
            bprop_summary_words=region["summary_tensormaps"],
            bprop_words=region["tensormaps"],
            checkpoints=state_checkpoints if (self.has_state_checkpoints and not coarse) else region["state_checkpoints"],
            seed_checkpoints=state_checkpoints if coarse else None,
            dq=dq_out,
            dk=dk_out,
            dv=dv_out,
            dgate=dg,
            dbeta=dbeta,
            summary_q=summary_q,
            summary_do=summary_do,
            tinv=tinv,
            state_h=region.get("state_h"),
            state_m=state_m,
            state_x=state_x,
            state_g=state_g,
            state_dx_end=region["state_dx_end"],
            seed=state0,
            dseed=dstate_in,
            composed=composed,
            dcomposed=dcomposed,
            dstate0=dstate0,
            inv_q=inv_q,
            inv_k=inv_k,
            lead_buffers=lead_buffers,
            l2norm_eps=self.qk_l2norm_eps,
            gate_blocks=self.gate_bwd_blocks,
            post_buffers=post_buffers,
            m_count=region.get("m_count"),
        )
        schedule = dict(
            pieces=self.pieces,
            heads_out=self.n_heads_out,
            num_seqs=self.num_seqs,
            b_t=self.b_t,
            compact_qdo=self.compact_qdo,
            fused_h_m=self.fused_h_m,
            series=self.needs_recompute,
            coarse=coarse,
            series_span_tokens=self.recompute_span_tokens if coarse else 0,
            seed_every_n_tokens=self.checkpoint_cadence if coarse else 0,
            scale=self.scale,
            has_chunk_factors=self.has_chunk_factors,
            has_piece_transitions=self.has_piece_transitions,
            has_piece_state_grads=self.has_piece_tables,
        )
        if self.chain_launch is None:
            self.chain_launch = self.build_chain_backward(
                bprop_module=self.bwd,
                **buffers,
                **schedule,
                unit_chunks=self.unit_chunks,
                expand_num=self.expand_num,
                length_rule=self.length_rule,
                summary_q_step=self.summary_q_step,
                log_gate=self.log_gate,
                safe_gate=self.safe_gate,
                use_beta_sigmoid=self.use_beta_sigmoid,
                allow_neg_eigval=self.allow_neg_eigval,
                chain_rows=self.chain_rows_per_cta(self.dim_v, self.dim_k, self.num_seqs, self.n_heads_out, self.num_sm),
                device=self.device,
                num_sm=self.num_sm,
                stream=stream,
            )
        self.run_chain_backward(self.chain_launch, **buffers, **schedule, stream=stream)


def build_gdn_summary(graph):
    """Import the summary kernel module (recompute for the forward summary,
    bprop summary for the gradient pass) and wrap the single node."""
    nodes = list(graph.nodes)
    allowed = ("GDN_SUMMARY", "GDP_SUMMARY", "GDN_SUMMARY_BWD", "GDP_SUMMARY_BWD")
    if len(nodes) != 1 or getattr(nodes[0].node_type, "name", None) not in allowed:
        raise ValueError("build_gdn_summary: graph does not contain exactly one GDN_SUMMARY/GDP_SUMMARY/GDN_SUMMARY_BWD/GDP_SUMMARY_BWD node")
    node = nodes[0]
    if node.node_type.name in ("GDN_SUMMARY_BWD", "GDP_SUMMARY_BWD"):
        from .kernel import gdn_bprop_summary_f16 as summary_module

        return CompiledGdnSummaryBwd(node, summary_module)
    from .kernel import gdn_recompute_f16 as recompute_module

    return CompiledGdnSummary(node, recompute_module)


class GdnSummaryFrostEngine(BaseEngine):
    """FROST summary backend for single-node GDN_SUMMARY (final state and span transition through the recompute kernel)
    and GDN_SUMMARY_BWD (d_initial_state through the bprop summary kernel) graphs."""

    name = "gdn_summary_frost"
    behavior_notes = (cudnn.behavior_note.RUNTIME_COMPILATION,)

    def check_support(self, graph) -> None:
        facts = graph._facts_for(analyze)
        frost_la_gate("GdnSummaryFrostEngine", facts, "GDN_SUMMARY")
        if facts.d_qk not in (64, 128):
            raise NotImplementedError(f"GdnSummaryFrostEngine: k head dim must be 64 or 128, got {facts.d_qk}")
        if facts.d_v not in (64, 128):
            raise NotImplementedError(f"GdnSummaryFrostEngine: v head dim must be 64 or 128, got {facts.d_v}")
        checkpoint = facts.checkpoint_every_n_tokens
        if checkpoint and checkpoint % 64 != 0:
            raise NotImplementedError(f"GdnSummaryFrostEngine: checkpoint_every_n_tokens must be a positive multiple of 64 (got {checkpoint})")
        summary_support_gates("GdnSummaryFrostEngine", facts, graph)

    def build_plan(self, graph, plan, ctx=None) -> CompiledPlan:
        return FrostLaPlan(build_gdn_summary(graph))


class CompiledGdnSummary:
    """Compiled summary plan.  With ``transition`` bound the fused H + M summary kernel writes ``final_state`` (initial_state
    honored) and ``M_buf = M^T`` (``X_final = X_init @ M_buf + X_H``), each in its own dtype, in one pass over K: on the uncut,
    split or ``dv_split`` table (two items per sequence and head, each owning half of d_v of H and, with a square state, half
    of the rows of M; otherwise M is stored once), or in ``chain``
    plans per filled piece, composed by one fp32 state chain whose tail is ``final_state`` and whose running product is
    ``transition``.  Without ``transition`` the state-only recompute kernel writes ``final_state`` alone.  The chunk factor T
    comes from the T pass."""

    tma_ports = TMA_PORTS

    def __init__(self, node, recompute_module):
        from .common.host import tensormap_workspace_bytes
        from .common.piece_chain import DV_SPLIT_TILES, chain_rows_per_cta, choose_pieces, is_dv_split, piece_capacity, piece_table_layout
        from .kernel.gdn_chain_forward_f16 import build_chain_summary, run_chain_summary
        from .kernel.gdn_warmup_forward_f16 import SUMMARY_TAIL_BUFFERS, build_warmup_summary, run_warmup_summary
        from .common.split_k import WORK_ITEM_FIELDS, compute_ideal_chunks, max_work_items, split_scratch_rows
        from .common.tail import GATE_WORDS, choose_tail

        self.node = node
        self.build_chain_summary = build_chain_summary
        self.run_chain_summary = run_chain_summary
        self.build_warmup_summary = build_warmup_summary
        self.run_warmup_summary = run_warmup_summary
        self.chain_rows_per_cta = chain_rows_per_cta
        self.chain_launch = None
        self.warmup_launch = None
        self.tail_buffer_names = SUMMARY_TAIL_BUFFERS
        self.plan_name = "GdpSummaryFrostEngine (GDP_SUMMARY)" if node.node_type.name == "GDP_SUMMARY" else "GdnSummaryFrostEngine (GDN_SUMMARY)"
        self.device = current_device()
        self.num_householder = int(node.params.get("num_householder", 1) or 1)
        self.use_qk_l2norm = bool(node.params.get("use_qk_l2norm", False))
        self.qk_l2norm_eps = qk_l2norm_eps(node.params)
        self.safe_gate = bool(node.params.get("safe_gate", False))
        self.log_gate = (node.params.get("gate_domain") or "log") == "log"
        self.use_beta_sigmoid = bool(node.params.get("use_beta_sigmoid", False))
        self.allow_neg_eigval = bool(node.params.get("allow_neg_eigval", False))
        self.has_transition = "transition" in node.outputs

        k, g = node.inputs["k"], node.inputs["g"]
        self.b_t = recompute_module.CFG.B_T
        total = k.dim[0] * k.dim[1] if len(k.dim) == 4 else k.dim[0]
        HK = k.dim[-2]
        K = k.dim[-1]
        HO = g.dim[1]
        V = node.inputs["v"].dim[-1]
        self.io_name = "float16" if k.get_data_type().name == "HALF" else "bfloat16"
        self.cu_name = "int32" if node.inputs["cu_seqlens"].get_data_type().name == "INT32" else "int64"
        B = node.inputs["cu_seqlens"].dim[0] - 1
        self.batch_invariant = bool(node.params.get("batch_invariant", False))
        self.overwrite_initial_state = bool(node.params.get("overwrite_initial_state", False))
        self.num_sm = multiprocessor_count(self.device)
        self.n_heads_out = HO
        self.num_seqs = B
        self.dim_k, self.dim_v = K, V
        self.pieces, self.unit_chunks = choose_pieces(
            num_seqs=B,
            heads_out=HO,
            num_sm=self.num_sm,
            total_tokens=total // self.num_householder,
            b_t=self.b_t,
            cadence_tokens=0,
            batch_invariant=self.batch_invariant,
            expand_num=self.num_householder,
            compose_tail=True,
        )
        self.chain = self.pieces > 0
        self.dv_split = (
            not self.chain
            and not self.batch_invariant
            and is_dv_split(
                num_seqs=B,
                heads_out=HO,
                dim_v=V,
                num_sm=self.num_sm,
                total_tokens=total // self.num_householder,
                b_t=self.b_t,
                expand_num=self.num_householder,
                unit_chunks=self.unit_chunks,
                uncut=self.overwrite_initial_state,
            )
        )
        self.split = not self.chain and not self.dv_split and not self.batch_invariant and not self.overwrite_initial_state
        self.tiles_per_head = DV_SPLIT_TILES if self.dv_split else 1
        self.n_tiles = B * HO * self.tiles_per_head
        self.tail = None
        if not self.chain and not self.dv_split and not self.batch_invariant and self.has_transition:
            self.tail = choose_tail(
                num_seqs=B,
                heads_out=HO,
                num_sm=self.num_sm,
                total_tokens=total // self.num_householder,
                b_t=self.b_t,
                cadence_tokens=0,
                expand_num=self.num_householder,
            )
        self.length_rule = self.chain and self.batch_invariant
        self.num_pieces = (
            piece_capacity(num_seqs=B, pieces=self.pieces, total_tokens=total // self.num_householder, batch_invariant=self.batch_invariant)
            if self.chain
            else B
        )
        from .kernel import gdn_summary_f16 as summary_module

        layout = WorkspaceLayout()
        regions = []
        if self.chain:
            off_scheduler = layout.add(24)
            regions += [
                ("scheduler_h", off_scheduler, "int32", (2,)),
                ("scheduler_m", off_scheduler + 8, "int32", (2,)),
                ("scheduler_all", off_scheduler, "int32", (6,)),
            ]
            table = piece_table_layout(B, self.pieces, HO, capacity=self.num_pieces)
            off_piece_table = layout.add(table.nbytes, align=256)
            regions += [
                ("main_rows", off_piece_table + table.main_rows, "int32", (B + 1,)),
                ("summary_rows", off_piece_table + table.summary_rows, "int32", (B + 1,)),
                ("cu_pieces", off_piece_table + table.cu_pieces, "int32", (self.num_pieces + 1,)),
                ("main_count", off_piece_table + table.main_count, "int32", (1,)),
                ("summary_count", off_piece_table + table.summary_count, "int32", (1,)),
                ("work_items", layout.add(table.item_rows * WORK_ITEM_FIELDS * 4), "int32", (table.item_rows, WORK_ITEM_FIELDS)),
                ("state_h", layout.add(self.num_pieces * HO * V * K * 4), "float32", (self.num_pieces, HO, V, K)),
                ("state_m", layout.add(self.num_pieces * HO * K * K * 4), "float32", (self.num_pieces, HO, K, K)),
                ("state_x", layout.add(self.num_pieces * HO * V * K * 4), "float32", (self.num_pieces, HO, V, K)),
            ]
            words = tensormap_workspace_bytes(summary_module, self.num_pieces, self.num_householder) // 8
            regions.append(("fused_tensormaps", layout.add(words * 8, align=128), "int64", (words,)))
            from .kernel import gdn_tinv_f16 as tinv_module

            rows = tinv_module.tinv_rows(total // self.num_householder, self.num_pieces, self.num_householder, self.b_t)
            regions.append(("tinv", layout.add(rows * HO * self.b_t * self.b_t * 2), self.io_name, (rows, HO, self.b_t, self.b_t)))
            tinv_words = tensormap_workspace_bytes(tinv_module, self.num_pieces, self.num_householder) // 8
            regions.append(("tinv_tensormaps", layout.add(tinv_words * 8, align=128), "int64", (tinv_words,)))
            regions.append(("tinv_rows", layout.add(rows * 16), "int32", (rows, 4)))
            regions.append(("tinv_row_count", layout.add(4), "int32", (1,)))
        else:
            off_scheduler = layout.add(8)
            tensormap_words = (
                max(tensormap_workspace_bytes(recompute_module, B, self.num_householder), tensormap_workspace_bytes(summary_module, B, self.num_householder))
                // 8
            )
            regions += [
                ("scheduler_final", off_scheduler, "int32", (2,)),
                ("scheduler_all", off_scheduler, "int32", (2,)),
                ("tensormaps", layout.add(tensormap_words * 8), "int64", (tensormap_words,)),
            ]
            from .kernel import gdn_tinv_f16 as tinv_module

            rows = tinv_module.tinv_rows(total // self.num_householder, B, self.num_householder, self.b_t)
            regions.append(("tinv", layout.add(rows * HO * self.b_t * self.b_t * 2), self.io_name, (rows, HO, self.b_t, self.b_t)))
            tinv_words = tensormap_workspace_bytes(tinv_module, B, self.num_householder) // 8
            regions.append(("tinv_tensormaps", layout.add(tinv_words * 8, align=128), "int64", (tinv_words,)))
            regions.append(("tinv_rows", layout.add(rows * 16), "int32", (rows, 4)))
            regions.append(("tinv_row_count", layout.add(4), "int32", (1,)))
            if self.split:
                self.ideal = compute_ideal_chunks(total, HO, self.num_sm, self.b_t)
                self.work_item_rows = max_work_items(total, B, HO, self.ideal, self.b_t, self.num_sm)
            else:
                self.ideal = None
                self.work_item_rows = self.n_tiles
            regions.append(("work_items", layout.add(self.work_item_rows * WORK_ITEM_FIELDS * 4), "int32", (self.work_item_rows, WORK_ITEM_FIELDS)))
            regions.append(("work_count", layout.add(4), "int32", (1,)))
            if self.tail is not None:
                regions.append(("gate", layout.add(4 * GATE_WORDS, align=16), "int32", (GATE_WORDS,)))
            if self.split:
                self.chunk_scratch_rows = split_scratch_rows(total, B, HO, self.b_t)
                regions.append(("item_scratch", layout.add(self.work_item_rows * WORK_ITEM_FIELDS * 4), "int32", (self.work_item_rows, WORK_ITEM_FIELDS)))
                regions.append(("chunk_scratch", layout.add(self.chunk_scratch_rows * HO * 4), "float32", (self.chunk_scratch_rows, HO)))
        if self.tail is not None:
            tail = self.tail
            self.tail_pieces_total = tail.num_seqs * tail.pieces
            off_tail_scheduler = layout.add(24)
            regions += [
                ("tail_scheduler_h", off_tail_scheduler, "int32", (2,)),
                ("tail_scheduler_m", off_tail_scheduler + 8, "int32", (2,)),
                ("tail_scheduler_all", off_tail_scheduler, "int32", (6,)),
            ]
            table = piece_table_layout(tail.num_seqs, tail.pieces, HO)
            off_tail_table = layout.add(table.nbytes, align=256)
            regions += [
                ("tail_main_rows", off_tail_table + table.main_rows, "int32", (tail.num_seqs + 1,)),
                ("tail_summary_rows", off_tail_table + table.summary_rows, "int32", (tail.num_seqs + 1,)),
                ("tail_cu_pieces", off_tail_table + table.cu_pieces, "int32", (self.tail_pieces_total + 1,)),
                ("tail_main_count", off_tail_table + table.main_count, "int32", (1,)),
                ("tail_summary_count", off_tail_table + table.summary_count, "int32", (1,)),
                ("tail_work_items", layout.add(table.item_rows * WORK_ITEM_FIELDS * 4), "int32", (table.item_rows, WORK_ITEM_FIELDS)),
                ("tail_state_h", layout.add(self.tail_pieces_total * HO * V * K * 4), "float32", (self.tail_pieces_total, HO, V, K)),
                ("tail_state_m", layout.add(self.tail_pieces_total * HO * K * K * 4), "float32", (self.tail_pieces_total, HO, K, K)),
                ("tail_state_x", layout.add(self.tail_pieces_total * HO * V * K * 4), "float32", (self.tail_pieces_total, HO, V, K)),
            ]
            words = tensormap_workspace_bytes(summary_module, self.tail_pieces_total, self.num_householder) // 8
            regions.append(("tail_fused_tensormaps", layout.add(words * 8, align=128), "int64", (words,)))
        self.has_context = bool(node.params.get("output_context", False))
        self.context = (
            forward_context(self.plan_name, total=total, h_k=HK, d_k=K, io_name=self.io_name, use_qk_l2norm=self.use_qk_l2norm) if self.has_context else None
        )
        self.context_size = self.context.size if self.has_context else 0
        self.has_k_normalized = self.has_context and self.use_qk_l2norm
        if self.use_qk_l2norm and not self.has_k_normalized:
            regions.append(("k_n", layout.add(total * HK * K * 2), self.io_name, (total, HK, K)))
        self.workspace_size = layout.size
        self.workspace_regions = tuple(regions)
        self.carve_names = [name for name, off, dt, shape in regions]
        self.carve = carve_plan(self.plan_name, [(off, dt, shape) for name, off, dt, shape in regions])

    def workspace_bytes(self) -> int:
        return self.workspace_size

    def bind(self, names) -> None:
        pos = {name: i for i, name in enumerate(names)}
        self.index_k = pos["k"]
        self.index_v = pos["v"]
        self.index_g = pos["g"]
        self.index_beta = pos["beta"]
        self.index_cu_seqlens = pos["cu_seqlens"]
        self.index_initial_state = pos.get("initial_state")
        self.index_a_log = pos.get("a_log")
        self.index_dt_bias = pos.get("dt_bias")
        self.index_final_state = pos["final_state"]
        self.index_transition = pos.get("transition")
        if self.tail is not None:
            positions = pos | {name: len(names) + i for i, name in enumerate(self.carve_names)}
            aliases = {
                "scheduler_summary": "tail_scheduler_h",
                "summary_words": "tail_fused_tensormaps",
                "state_h_summary": "tail_state_h",
                "state_m_summary": "tail_state_m",
                "state_h_chain": "tail_state_h",
                "state_m_chain": "tail_state_m",
                "state_x_chain": "tail_state_x",
                "seed": "initial_state",
                "final_state": "final_state",
                "transition": "transition",
            }
            absent = len(names) + len(self.carve_names)
            indices = [positions.get(aliases.get(name, "tail_" + name), absent) for name in self.tail_buffer_names]
            self.tail_buffers = itemgetter(*indices)
            self.tail_scalars = (int(self.tail.pieces), int(self.tail.num_seqs), int(self.tail.batch_base), int(self.tail.first_head_lo))

    def run(self, views, workspace, stream, context=None) -> None:
        k = views[self.index_k]
        v = views[self.index_v]
        g = views[self.index_g]
        beta = views[self.index_beta]
        cu = views[self.index_cu_seqlens]
        state0 = views[self.index_initial_state] if self.index_initial_state is not None else None
        a_log = views[self.index_a_log] if self.index_a_log is not None else None
        dt_bias = views[self.index_dt_bias] if self.index_dt_bias is not None else None
        final_state = views[self.index_final_state]
        transition = views[self.index_transition] if self.index_transition is not None else None
        stream = require_stream(stream, type(self).__name__)

        region = dict(zip(self.carve_names, workspace.carve(self.carve)))
        context_region = self.context.regions(context) if self.has_k_normalized else {}
        l2norm_k = None
        if self.use_qk_l2norm:
            l2norm_k = k
            k = context_region["k_n"] if self.has_k_normalized else region["k_n"]
        if self.chain:
            self.run_chain(k, v, g, beta, cu, state0, final_state, transition, a_log, dt_bias, region, stream, l2norm_k)
            return
        tail = self.tail
        buffers = dict(
            k=k,
            v=v,
            gate=g,
            beta=beta,
            a_log=a_log if self.safe_gate else None,
            dt_bias=dt_bias if self.safe_gate else None,
            cu_seqlens=cu,
            state_in=state0,
            state_out=final_state,
            transition=transition,
            work_items=region["work_items"],
            work_count=region["work_count"],
            item_scratch=region.get("item_scratch"),
            chunk_scratch=region.get("chunk_scratch"),
            scheduler=region["scheduler_final"],
            scheduler_all=region["scheduler_all"],
            workspace=region["tensormaps"],
            tinv=region["tinv"],
            tinv_words=region["tinv_tensormaps"],
            tinv_rows=region["tinv_rows"],
            tinv_row_count=region["tinv_row_count"],
            item_limit_word=region.get("gate"),
            l2norm_k=l2norm_k,
            l2norm_eps=self.qk_l2norm_eps,
            tail_scalars=self.tail_scalars if tail is not None else (),
            tail_buffers=self.tail_buffers((*views, *region.values(), None)) if tail is not None else (),
        )
        if self.warmup_launch is None:
            self.warmup_launch = self.build_warmup_summary(
                **buffers,
                tail=tail,
                tail_chain_rows=self.chain_rows_per_cta(self.dim_v, self.dim_k, tail.num_seqs, self.n_heads_out, self.num_sm) if tail is not None else 0,
                split=self.split,
                tiles_per_head=self.tiles_per_head,
                n_tiles=self.n_tiles,
                ideal_chunks=self.ideal,
                num_sm=self.num_sm,
                b_t=self.b_t,
                log_gate=self.log_gate,
                safe_gate=self.safe_gate,
                use_beta_sigmoid=self.use_beta_sigmoid,
                allow_neg_eigval=self.allow_neg_eigval,
                expand_num=self.num_householder,
                device=self.device,
                stream=stream,
            )
        self.run_warmup_summary(*self.warmup_launch, **buffers, stream=stream)

    def run_chain(self, k, v, g, beta, cu, state0, final_state, transition, a_log, dt_bias, region, stream, l2norm_k) -> None:
        """Chain prologue, T pass, fused H and M summaries of every filled piece, one fp32 state chain seeded with
        initial_state whose tail is final_state and whose running product is transition."""
        buffers = dict(
            k=k,
            v=v,
            gate=g,
            beta=beta,
            a_log=a_log if self.safe_gate else None,
            dt_bias=dt_bias if self.safe_gate else None,
            cu_seqlens=cu,
            cu_pieces=region["cu_pieces"],
            main_rows=region["main_rows"],
            summary_rows=region["summary_rows"],
            main_count=region["main_count"],
            summary_count=region["summary_count"],
            work_items=region["work_items"],
            scheduler_all=region["scheduler_all"],
            scheduler_summary=region["scheduler_h"],
            tinv_words=region["tinv_tensormaps"],
            tinv_rows=region["tinv_rows"],
            tinv_row_count=region["tinv_row_count"],
            summary_words=region["fused_tensormaps"],
            tinv=region["tinv"],
            state_h=region["state_h"],
            state_m=region["state_m"],
            state_x=region["state_x"],
            seed=state0,
            final_state=final_state,
            transition=transition,
            l2norm_k=l2norm_k,
            l2norm_eps=self.qk_l2norm_eps,
        )
        if self.chain_launch is None:
            self.chain_launch = self.build_chain_summary(
                **buffers,
                pieces=self.pieces,
                heads_out=self.n_heads_out,
                num_seqs=self.num_seqs,
                unit_chunks=self.unit_chunks,
                b_t=self.b_t,
                expand_num=self.num_householder,
                length_rule=self.length_rule,
                log_gate=self.log_gate,
                safe_gate=self.safe_gate,
                use_beta_sigmoid=self.use_beta_sigmoid,
                allow_neg_eigval=self.allow_neg_eigval,
                chain_rows=self.chain_rows_per_cta(self.dim_v, self.dim_k, self.num_seqs, self.n_heads_out, self.num_sm),
                device=self.device,
                num_sm=self.num_sm,
                stream=stream,
            )
        self.run_chain_summary(
            self.chain_launch,
            **buffers,
            pieces=self.pieces,
            heads_out=self.n_heads_out,
            num_seqs=self.num_seqs,
            stream=stream,
        )


class CompiledGdnSummaryBwd:
    """Compiled gradient summary over the bprop summary kernel: the reverse state-gradient recurrence seeded by
    ``d_final_state`` (zero when unbound) writes ``d_initial_state``; a bound ``transition`` receives ``M^T`` from the
    recompute's transition arm.  ``chain`` summarizes every filled piece (G, M) and composes them with one reverse fp32
    state chain whose tail is ``d_initial_state`` and whose running product is ``transition``."""

    tma_ports = TMA_PORTS

    def __init__(self, node, summary_module):
        from .common.host import tensormap_workspace_bytes
        from .common.piece_chain import chain_rows_per_cta, choose_pieces, piece_capacity, piece_table_layout
        from .kernel.gdn_chain_backward_f16 import build_chain_summary_backward, run_chain_summary_backward
        from .kernel.gdn_warmup_backward_f16 import SUMMARY_TAIL_BUFFERS, build_warmup_summary_backward, run_warmup_summary_backward
        from .common.split_k import WORK_ITEM_FIELDS, compute_ideal_chunks, max_work_items, split_scratch_rows
        from .common.tail import GATE_WORDS, choose_tail

        self.node = node
        self.chain_rows_per_cta = chain_rows_per_cta
        self.build_chain_summary_backward = build_chain_summary_backward
        self.run_chain_summary_backward = run_chain_summary_backward
        self.build_warmup_summary_backward = build_warmup_summary_backward
        self.run_warmup_summary_backward = run_warmup_summary_backward
        self.chain_launch = None
        self.warmup_launch = None
        self.tail_buffer_names = SUMMARY_TAIL_BUFFERS
        self.plan_name = "GdpSummaryFrostEngine (GDP_SUMMARY_BWD)" if node.node_type.name == "GDP_SUMMARY_BWD" else "GdnSummaryFrostEngine (GDN_SUMMARY_BWD)"
        self.device = current_device()
        self.num_householder = int(node.params.get("num_householder", 1) or 1)
        self.use_qk_l2norm = bool(node.params.get("use_qk_l2norm", False))
        self.qk_l2norm_eps = qk_l2norm_eps(node.params)
        scale = node.params.get("scale")
        self.scale = float(scale) if scale is not None else 1.0 / math.sqrt(node.inputs["q"].dim[-1])
        self.safe_gate = bool(node.params.get("safe_gate", False))
        self.log_gate = (node.params.get("gate_domain") or "log") == "log"
        self.use_beta_sigmoid = bool(node.params.get("use_beta_sigmoid", False))
        self.allow_neg_eigval = bool(node.params.get("allow_neg_eigval", False))
        self.has_transition = "transition" in node.outputs

        q, do, g = node.inputs["q"], node.inputs["dO"], node.inputs["g"]
        self.b_t = summary_module.CFG.B_T
        k_dim = node.inputs["k"].dim
        total = k_dim[0] * k_dim[1] if len(k_dim) == 4 else k_dim[0]
        HK = k_dim[-2]
        K, V = q.dim[-1], do.dim[-1]
        HQ = q.dim[1]
        HO = g.dim[1]
        B = node.inputs["cu_seqlens"].dim[0] - 1
        self.io_name = "float16" if q.get_data_type().name == "HALF" else "bfloat16"
        self.cu_name = "int32" if node.inputs["cu_seqlens"].get_data_type().name == "INT32" else "int64"

        self.num_sm = multiprocessor_count(self.device)
        self.batch_invariant = bool(node.params.get("batch_invariant", False))
        self.overwrite_initial_state = bool(node.params.get("overwrite_initial_state", False))
        self.n_heads_out, self.total = HO, total
        self.num_seqs = B
        self.dim_k, self.dim_v = K, V
        self.checkpoint_cadence = int(node.params.get("checkpoint_every_n_tokens", 0) or 0)
        self.pieces, self.unit_chunks = choose_pieces(
            num_seqs=B,
            heads_out=HO,
            num_sm=self.num_sm,
            total_tokens=total // self.num_householder,
            b_t=self.b_t,
            cadence_tokens=self.checkpoint_cadence,
            batch_invariant=self.batch_invariant,
            compose_tail=True,
            expand_num=self.num_householder,
            reverse=True,
        )
        self.has_context = bool(node.params.get("output_context", False))
        self.context = None
        if self.has_context:
            from .kernel import gdn_tinv_f16 as tinv_module

            self.context = backward_context(
                self.plan_name,
                normalized_rows=True,
                chunk_factors=True,
                total=total,
                num_householder=self.num_householder,
                h_q=HQ,
                h_k=HK,
                h_o=HO,
                d_k=K,
                d_v=V,
                b_t=self.b_t,
                io_name=self.io_name,
                num_sm=self.num_sm,
                cadence_tokens=self.checkpoint_cadence,
                batch_invariant=self.batch_invariant,
                use_qk_l2norm=self.use_qk_l2norm,
                tinv_rows=tinv_module.tinv_rows,
            )
        self.context_size = self.context.size if self.has_context else 0
        self.chain = self.pieces > 0
        self.tail = None
        if not self.chain and not self.batch_invariant:
            self.tail = choose_tail(
                num_seqs=B,
                heads_out=HO,
                num_sm=self.num_sm,
                total_tokens=total // self.num_householder,
                b_t=self.b_t,
                cadence_tokens=0,
                expand_num=self.num_householder,
            )
        self.split = not self.chain and not self.batch_invariant and not self.overwrite_initial_state
        self.length_rule = self.chain and self.batch_invariant
        self.num_pieces = (
            piece_capacity(num_seqs=B, pieces=self.pieces, total_tokens=total // self.num_householder, batch_invariant=self.batch_invariant)
            if self.chain
            else B
        )
        self.has_normalized_rows = self.has_context and self.context.has_rows
        self.has_chunk_factors = self.has_context and self.context.has_tables
        self.has_piece_tables = self.has_context and self.context.has_tables
        layout = WorkspaceLayout()
        regions = []
        if self.chain:
            from .kernel import gdn_recompute_f16 as recompute_module

            off_scheduler = layout.add(24)
            regions += [
                ("scheduler_g", off_scheduler, "int32", (2,)),
                ("scheduler_m", off_scheduler + 8, "int32", (2,)),
                ("scheduler_all", off_scheduler, "int32", (6,)),
            ]
            table = piece_table_layout(B, self.pieces, HO, capacity=self.num_pieces)
            off_piece_table = layout.add(table.nbytes, align=256)
            regions += [
                ("main_rows", off_piece_table + table.main_rows, "int32", (B + 1,)),
                ("summary_rows", off_piece_table + table.summary_rows, "int32", (B + 1,)),
                ("cu_pieces", off_piece_table + table.cu_pieces, "int32", (self.num_pieces + 1,)),
                ("main_count", off_piece_table + table.main_count, "int32", (1,)),
                ("summary_count", off_piece_table + table.summary_count, "int32", (1,)),
                ("work_items", layout.add(table.item_rows * WORK_ITEM_FIELDS * 4), "int32", (table.item_rows, WORK_ITEM_FIELDS)),
                ("state_x", layout.add(self.num_pieces * HO * V * K * 4), "float32", (self.num_pieces, HO, V, K)),
            ]
            if not self.has_piece_tables:
                regions.append(("state_g", layout.add(self.num_pieces * HO * V * K * 4), "float32", (self.num_pieces, HO, V, K)))
                regions.append(("state_m", layout.add(self.num_pieces * HO * K * K * 4), "float32", (self.num_pieces, HO, K, K)))
            summary_words = tensormap_workspace_bytes(summary_module, self.num_pieces, self.num_householder) // 8
            regions.append(("summary_tensormaps", layout.add(summary_words * 8, align=128), "int64", (summary_words,)))
            recompute_words = tensormap_workspace_bytes(recompute_module, self.num_pieces, self.num_householder) // 8
            regions.append(("recompute_tensormaps_m", layout.add(recompute_words * 8, align=128), "int64", (recompute_words,)))
            from .kernel import gdn_tinv_f16 as tinv_module

            rows = tinv_module.tinv_rows(total // self.num_householder, self.num_pieces, self.num_householder, self.b_t)
            if not self.has_chunk_factors:
                regions.append(("tinv", layout.add(rows * HO * self.b_t * self.b_t * 2), self.io_name, (rows, HO, self.b_t, self.b_t)))
            tinv_words = tensormap_workspace_bytes(tinv_module, self.num_pieces, self.num_householder) // 8
            regions.append(("tinv_tensormaps", layout.add(tinv_words * 8, align=128), "int64", (tinv_words,)))
            regions.append(("tinv_rows", layout.add(rows * 16), "int32", (rows, 4)))
            regions.append(("tinv_row_count", layout.add(4), "int32", (1,)))
        else:
            off_scheduler = layout.add(16)
            tensormap_words = tensormap_workspace_bytes(summary_module, B, self.num_householder) // 8
            regions += [
                ("scheduler_main", off_scheduler, "int32", (2,)),
                ("scheduler_transition", off_scheduler + 8, "int32", (2,)),
                ("scheduler_all", off_scheduler, "int32", (4,)),
                ("tensormaps", layout.add(tensormap_words * 8), "int64", (tensormap_words,)),
            ]
            if self.has_transition:
                from .kernel import gdn_recompute_f16 as recompute_module

                recompute_words = tensormap_workspace_bytes(recompute_module, B, self.num_householder) // 8
                regions.append(("recompute_tensormaps", layout.add(recompute_words * 8, align=128), "int64", (recompute_words,)))
                regions.append(("transition_m", layout.add(B * HO * K * K * 4), "float32", (B, HO, K, K)))
            from .kernel import gdn_tinv_f16 as tinv_module

            rows = tinv_module.tinv_rows(total // self.num_householder, B, self.num_householder, self.b_t)
            regions.append(("tinv", layout.add(rows * HO * self.b_t * self.b_t * 2), self.io_name, (rows, HO, self.b_t, self.b_t)))
            tinv_words = tensormap_workspace_bytes(tinv_module, B, self.num_householder) // 8
            regions.append(("tinv_tensormaps", layout.add(tinv_words * 8, align=128), "int64", (tinv_words,)))
            regions.append(("tinv_rows", layout.add(rows * 16), "int32", (rows, 4)))
            regions.append(("tinv_row_count", layout.add(4), "int32", (1,)))
        if self.use_qk_l2norm and not self.has_normalized_rows:
            q_rows = total // self.num_householder
            regions.append(("q_n", layout.add(q_rows * HQ * K * 2), self.io_name, (q_rows, HQ, K)))
            regions.append(("k_n", layout.add(total * HK * K * 2), self.io_name, (total, HK, K)))
        if not self.chain:
            self.n_tiles = B * HO
            if self.split:
                self.ideal = compute_ideal_chunks(total, HO, self.num_sm, self.b_t)
                self.work_item_rows = max_work_items(total, B, HO, self.ideal, self.b_t, self.num_sm)
            else:
                self.ideal = None
                self.work_item_rows = self.n_tiles
            regions.append(("work_items", layout.add(self.work_item_rows * WORK_ITEM_FIELDS * 4), "int32", (self.work_item_rows, WORK_ITEM_FIELDS)))
            regions.append(("work_count", layout.add(4), "int32", (1,)))
            if self.tail is not None:
                regions.append(("gate", layout.add(4 * GATE_WORDS, align=16), "int32", (GATE_WORDS,)))
            if self.split:
                self.chunk_scratch_rows = split_scratch_rows(total, B, HO, self.b_t)
                regions.append(("item_scratch", layout.add(self.work_item_rows * WORK_ITEM_FIELDS * 4), "int32", (self.work_item_rows, WORK_ITEM_FIELDS)))
                regions.append(("chunk_scratch", layout.add(self.chunk_scratch_rows * HO * 4), "float32", (self.chunk_scratch_rows, HO)))
        if self.tail is not None:
            from .kernel import gdn_recompute_f16 as tail_recompute_module

            tail = self.tail
            self.tail_pieces_total = tail.num_seqs * tail.pieces
            off_tail_scheduler = layout.add(24)
            regions += [
                ("tail_scheduler_g", off_tail_scheduler, "int32", (2,)),
                ("tail_scheduler_m", off_tail_scheduler + 8, "int32", (2,)),
                ("tail_scheduler_all", off_tail_scheduler, "int32", (6,)),
            ]
            table = piece_table_layout(tail.num_seqs, tail.pieces, HO)
            off_tail_table = layout.add(table.nbytes, align=256)
            regions += [
                ("tail_main_rows", off_tail_table + table.main_rows, "int32", (tail.num_seqs + 1,)),
                ("tail_summary_rows", off_tail_table + table.summary_rows, "int32", (tail.num_seqs + 1,)),
                ("tail_cu_pieces", off_tail_table + table.cu_pieces, "int32", (self.tail_pieces_total + 1,)),
                ("tail_main_count", off_tail_table + table.main_count, "int32", (1,)),
                ("tail_summary_count", off_tail_table + table.summary_count, "int32", (1,)),
                ("tail_work_items", layout.add(table.item_rows * WORK_ITEM_FIELDS * 4), "int32", (table.item_rows, WORK_ITEM_FIELDS)),
                ("tail_state_x", layout.add(self.tail_pieces_total * HO * V * K * 4), "float32", (self.tail_pieces_total, HO, V, K)),
                ("tail_state_g", layout.add(self.tail_pieces_total * HO * V * K * 4), "float32", (self.tail_pieces_total, HO, V, K)),
                ("tail_state_m", layout.add(self.tail_pieces_total * HO * K * K * 4), "float32", (self.tail_pieces_total, HO, K, K)),
            ]
            words = tensormap_workspace_bytes(summary_module, self.tail_pieces_total, self.num_householder) // 8
            regions.append(("tail_summary_tensormaps", layout.add(words * 8, align=128), "int64", (words,)))
            words = tensormap_workspace_bytes(tail_recompute_module, self.tail_pieces_total, self.num_householder) // 8
            regions.append(("tail_recompute_tensormaps_m", layout.add(words * 8, align=128), "int64", (words,)))
        self.workspace_size = layout.size
        self.workspace_regions = tuple(regions)
        self.carve_names = [name for name, off, dt, shape in regions]
        self.carve = carve_plan(self.plan_name, [(off, dt, shape) for name, off, dt, shape in regions])

    def workspace_bytes(self) -> int:
        return self.workspace_size

    def bind(self, names) -> None:
        pos = {name: i for i, name in enumerate(names)}
        self.index_q = pos["q"]
        self.index_k = pos["k"]
        self.index_g = pos["g"]
        self.index_beta = pos["beta"]
        self.index_cu_seqlens = pos["cu_seqlens"]
        self.index_do = pos["dO"]
        self.index_d_final_state = pos.get("d_final_state")
        self.index_a_log = pos.get("a_log")
        self.index_dt_bias = pos.get("dt_bias")
        self.index_d_initial_state = pos["d_initial_state"]
        self.index_transition = pos.get("transition")
        if self.tail is not None:
            positions = pos | {name: len(names) + i for i, name in enumerate(self.carve_names)}
            aliases = {
                "scheduler_summary": "tail_scheduler_g",
                "recompute_m_words": "tail_recompute_tensormaps_m",
                "bprop_summary_words": "tail_summary_tensormaps",
                "state_m_main": "tail_state_m",
                "state_m_chain": "tail_state_m",
                "state_g_chain": "tail_state_g",
                "state_x_chain": "tail_state_x",
                "dstate_in": "d_final_state",
                "dstate0": "d_initial_state",
            }
            absent = len(names) + len(self.carve_names)
            indices = [positions.get(aliases.get(name, "tail_" + name), absent) for name in self.tail_buffer_names]
            self.tail_buffers = itemgetter(*indices)
            self.tail_scalars = (int(self.tail.pieces), int(self.tail.num_seqs), int(self.tail.batch_base), int(self.tail.first_head_lo))

    def run(self, views, workspace, stream, context=None) -> None:
        q = views[self.index_q]
        k = views[self.index_k]
        g = views[self.index_g]
        beta = views[self.index_beta]
        cu = views[self.index_cu_seqlens]
        do = views[self.index_do]
        dstate_in = views[self.index_d_final_state] if self.index_d_final_state is not None else None
        a_log = views[self.index_a_log] if self.index_a_log is not None else None
        dt_bias = views[self.index_dt_bias] if self.index_dt_bias is not None else None
        dstate0 = views[self.index_d_initial_state]
        transition = views[self.index_transition] if self.index_transition is not None else None
        stream = require_stream(stream, type(self).__name__)

        region = dict(zip(self.carve_names, workspace.carve(self.carve)))
        context_region = self.context.regions(context) if self.has_context else {}
        q_n = context_region["q_n"] if self.has_normalized_rows else region.get("q_n")
        k_n = context_region["k_n"] if self.has_normalized_rows else region.get("k_n")
        inv_q = context_region["inv_q"] if self.has_normalized_rows else None
        inv_k = context_region["inv_k"] if self.has_normalized_rows else None
        tinv = context_region["tinv"] if self.has_chunk_factors else region.get("tinv")
        state_m = context_region["state_m"] if self.has_piece_tables else region.get("state_m")
        state_g = context_region["state_g"] if self.has_piece_tables else region.get("state_g")
        l2norm_buffers = (q, k, inv_q, inv_k) if self.use_qk_l2norm else (None,) * 4
        if self.use_qk_l2norm:
            q, k = q_n, k_n
        if self.chain:
            self.run_chain(q, k, g, beta, do, cu, dstate_in, dstate0, transition, a_log, dt_bias, region, stream, tinv, state_m, state_g, l2norm_buffers)
            return
        tail = self.tail
        buffers = dict(
            q=q,
            k=k,
            do=do,
            gate=g,
            beta=beta,
            a_log=a_log if self.safe_gate else None,
            dt_bias=dt_bias if self.safe_gate else None,
            cu_seqlens=cu,
            dstate0=dstate0,
            dstate_in=dstate_in,
            work_items=region["work_items"],
            work_count=region["work_count"],
            item_scratch=region.get("item_scratch"),
            chunk_scratch=region.get("chunk_scratch"),
            scheduler=region["scheduler_main"],
            scheduler_all=region["scheduler_all"],
            workspace=region["tensormaps"],
            tinv=tinv,
            tinv_words=region["tinv_tensormaps"],
            tinv_rows=region["tinv_rows"],
            tinv_row_count=region["tinv_row_count"],
            transition_m=region.get("transition_m"),
            transition=transition,
            scheduler_transition=region["scheduler_transition"] if self.has_transition else None,
            transition_words=region.get("recompute_tensormaps"),
            item_limit_word=region.get("gate"),
            l2norm_buffers=l2norm_buffers,
            l2norm_eps=self.qk_l2norm_eps,
            tail_scalars=self.tail_scalars if tail is not None else (),
            tail_buffers=self.tail_buffers((*views, *region.values(), None)) if tail is not None else (),
        )
        if self.warmup_launch is None:
            self.warmup_launch = self.build_warmup_summary_backward(
                **buffers,
                tail=tail,
                tail_chain_rows=self.chain_rows_per_cta(self.dim_v, self.dim_k, tail.num_seqs, self.n_heads_out, self.num_sm) if tail is not None else 0,
                transition_rows=self.chain_rows_per_cta(self.dim_v, self.dim_k, self.num_seqs, self.n_heads_out, self.num_sm),
                split=self.split,
                n_tiles=self.n_tiles,
                ideal_chunks=self.ideal,
                num_sm=self.num_sm,
                b_t=self.b_t,
                log_gate=self.log_gate,
                safe_gate=self.safe_gate,
                use_beta_sigmoid=self.use_beta_sigmoid,
                allow_neg_eigval=self.allow_neg_eigval,
                expand_num=self.num_householder,
                scale=self.scale,
                device=self.device,
                stream=stream,
            )
        self.run_warmup_summary_backward(*self.warmup_launch, **buffers, scale=self.scale, stream=stream)

    def run_chain(self, q, k, g, beta, do, cu, dstate_in, dstate0, transition, a_log, dt_bias, region, stream, tinv, state_m, state_g, l2norm_buffers) -> None:
        """Chain prologue, T pass, M (recompute transition arm) and G (zero-seeded bprop summary) of every filled piece, one
        reverse fp32 state chain seeded with d_final_state whose tail is d_initial_state and whose running product is
        transition."""
        buffers = dict(
            q=q,
            k=k,
            do=do,
            gate=g,
            beta=beta,
            a_log=a_log if self.safe_gate else None,
            dt_bias=dt_bias if self.safe_gate else None,
            cu_seqlens=cu,
            cu_pieces=region["cu_pieces"],
            main_rows=region["main_rows"],
            summary_rows=region["summary_rows"],
            main_count=region["main_count"],
            summary_count=region["summary_count"],
            work_items=region["work_items"],
            scheduler_all=region["scheduler_all"],
            scheduler_m=region["scheduler_m"],
            scheduler_summary=region["scheduler_g"],
            tinv_words=region["tinv_tensormaps"],
            tinv_rows=region["tinv_rows"],
            tinv_row_count=region["tinv_row_count"],
            recompute_m_words=region["recompute_tensormaps_m"],
            bprop_summary_words=region["summary_tensormaps"],
            tinv=tinv,
            state_m=state_m,
            state_g=state_g,
            state_x=region["state_x"],
            dstate_in=dstate_in,
            dstate0=dstate0,
            transition=transition,
            l2norm_buffers=l2norm_buffers,
            l2norm_eps=self.qk_l2norm_eps,
        )
        if self.chain_launch is None:
            self.chain_launch = self.build_chain_summary_backward(
                **buffers,
                pieces=self.pieces,
                heads_out=self.n_heads_out,
                num_seqs=self.num_seqs,
                unit_chunks=self.unit_chunks,
                b_t=self.b_t,
                expand_num=self.num_householder,
                length_rule=self.length_rule,
                log_gate=self.log_gate,
                safe_gate=self.safe_gate,
                use_beta_sigmoid=self.use_beta_sigmoid,
                allow_neg_eigval=self.allow_neg_eigval,
                scale=self.scale,
                chain_rows=self.chain_rows_per_cta(self.dim_v, self.dim_k, self.num_seqs, self.n_heads_out, self.num_sm),
                device=self.device,
                num_sm=self.num_sm,
                stream=stream,
            )
        self.run_chain_summary_backward(
            self.chain_launch,
            **buffers,
            pieces=self.pieces,
            heads_out=self.n_heads_out,
            num_seqs=self.num_seqs,
            scale=self.scale,
            stream=stream,
        )
