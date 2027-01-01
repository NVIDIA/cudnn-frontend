# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Engine layer shared by the FROST linear-attention families: the check_support core of every engine, the summary
engines' dtype gates, and the compiled-plan wrapper their ``build_plan`` returns."""

from __future__ import annotations

from typing import NamedTuple, Tuple

import cudnn
from cudnn.engines.base import CompiledPlan, bind_ports
from cudnn.frost import buffers
from cudnn.frost.workspace import Workspace

from .common.gdp_slot import SLOT_OVERRIDES, SPAN_OVERRIDES, slot_call_refusal, span_checked

DTYPE_NAMES = {code_bits: name for name, code_bits in buffers.DTYPES.items()}


def operand_facts(*fields):
    return fields


def check_frost_la_runtime(engine: str, *, state_chain_only=False) -> int:
    """Check the device and installed CuTeDSL version before planning FROST linear attention."""
    sm = buffers.current_sm()
    # The FP32 piece chain has a scalar FMA path on Hopper. The local FROST engines do not.
    if sm is None or not (100 <= sm <= 103 or sm == 107 or (state_chain_only and sm == 90)):
        targets = "SM90 / SM100 / SM103 / SM107" if state_chain_only else "SM100 / SM103 / SM107"
        raise NotImplementedError(f"{engine} requires {targets} (found {sm})")
    installed, version = buffers.cutedsl_state()
    if not installed:
        raise NotImplementedError(f"{engine} requires the cutedsl extra (nvidia-cutlass-dsl), which is not installed")
    if buffers.cutedsl_too_old(version):
        want = ".".join(str(v) for v in buffers.CUTEDSL_MIN_VERSION)
        raise NotImplementedError(f"{engine} requires nvidia-cutlass-dsl >= {want}; found {version[1]}")
    cc = divmod(sm, 10)
    target_error = buffers.cutedsl_arch_requirement_error(cc) or buffers.cutedsl_compiler_requirement_error(cc)
    if target_error:
        raise NotImplementedError(f"{engine}: {target_error}")
    return sm


def frost_la_gate(engine: str, facts, op: str) -> None:
    """The FROST LA engines' shared check_support core: the analyzer record,
    the device/DSL environment, and the gates common to every family."""
    if facts is None or facts.op != op:
        raise NotImplementedError(f"{engine} supports exactly one {op}/{op}_BWD node")
    if facts.invalid:
        raise NotImplementedError(f"{engine}: {facts.invalid}")
    check_frost_la_runtime(engine)
    if not facts.uniform_io:
        raise NotImplementedError(f"{engine}: q/k/v dtypes must match")
    if facts.io_dtype not in (cudnn.data_type.BFLOAT16, cudnn.data_type.HALF, None):
        raise NotImplementedError(f"{engine}: q/k/v must be fp16/bf16, got {facts.io_dtype}")
    if not facts.thd_layout:
        raise NotImplementedError(f"{engine}: q/k/v must be THD [total_T, heads, dim]")
    if facts.h_k not in (facts.h_q, facts.h_v):
        raise NotImplementedError(f"{engine}: k heads ({facts.h_k}) must match q's ({facts.h_q}) or v's ({facts.h_v})")
    if facts.h_v != facts.h_q and max(facts.h_q, facts.h_v) % min(facts.h_q, facts.h_v) != 0:
        raise NotImplementedError(f"{engine}: q heads ({facts.h_q}) and v heads ({facts.h_v}) must be equal or one a multiple of the other")
    if facts.g_dtype not in (cudnn.data_type.FLOAT, cudnn.data_type.BFLOAT16, cudnn.data_type.HALF, None):
        raise NotImplementedError(f"{engine}: 'g' must be fp32/fp16/bf16, got {facts.g_dtype}")
    if facts.cu_dtype not in (cudnn.data_type.INT32, cudnn.data_type.INT64, None):
        raise NotImplementedError(f"{engine}: 'cu_seqlens' must be int32/int64, got {facts.cu_dtype}")
    if facts.has_composed_state and facts.composed_state_port_dtype not in (None, cudnn.data_type.FLOAT):
        raise NotImplementedError(f"{engine}: composed_initial_state must be fp32 (the fold's one-row result), got {facts.composed_state_port_dtype}")
    if facts.has_composed_summaries:
        for port, got in (("state", facts.composed_state_dtype), ("transition", facts.composed_transition_dtype)):
            if got not in (cudnn.data_type.FLOAT, None):
                raise NotImplementedError(f"{engine}: the composed summaries' {port} must be fp32 (the summary ops' output), got {got}")


def context_gate(engine: str, facts, *, b_t: int, expand_num: int = 1) -> None:
    """Decline a one-sequence backward whose context's per-piece tables were cut by its summary differently from the
    way this backward cuts the same tokens: the summary chains with ``compose_tail``; both cut alike whenever both get
    the same ``checkpoint_every_n_tokens``.  An uncut backward has no leaf pass and ignores the tables, and so does a
    multi-sequence slab."""
    if not facts.is_bwd or facts.op.endswith("_SUMMARY") or not facts.input_context or facts.n_seq != 1:
        return
    from cudnn.frost.device import current_device, multiprocessor_count

    from .common.piece_chain import choose_pieces

    geometry = dict(
        num_seqs=1,
        heads_out=facts.h_o,
        num_sm=multiprocessor_count(current_device()),
        total_tokens=facts.total_t,
        b_t=int(b_t),
        cadence_tokens=facts.checkpoint_every_n_tokens,
        batch_invariant=facts.batch_invariant,
        expand_num=int(expand_num),
        reverse=True,
    )
    backward = choose_pieces(**geometry)
    summary = choose_pieces(**geometry, compose_tail=True)
    if backward[0] and summary != backward:
        raise NotImplementedError(
            f"{engine}: the backward summary cut these tokens into {summary[0]} pieces of {summary[1]} chunk units, this backward cuts them into "
            f"{backward[0]} of {backward[1]}; give the summary the backward's checkpoint_every_n_tokens"
        )


def summary_support_gates(engine: str, facts, graph) -> None:
    """The summary dtype gates shared across the FROST state engines."""
    if not facts.gates_at_ho:
        raise NotImplementedError(f"{engine}: g/beta must carry HO = max(k, v) heads ({facts.h_o})")
    beta_wants = (cudnn.data_type.FLOAT, facts.io_dtype)
    if facts.beta_dtype not in beta_wants + (None,):
        raise NotImplementedError(f"{engine}: 'beta' must be {' or '.join(str(w) for w in beta_wants)}, got {facts.beta_dtype}")
    if facts.do_dtype not in (facts.io_dtype, None):
        raise NotImplementedError(f"{engine}: 'dO' must match the io dtype ({facts.io_dtype}), got {facts.do_dtype}")
    gate_param_dtypes = (cudnn.data_type.FLOAT, cudnn.data_type.BFLOAT16, cudnn.data_type.HALF)
    for port, got in (("a_log", facts.a_log_dtype), ("dt_bias", facts.dt_bias_dtype)):
        if got not in gate_param_dtypes + (None,):
            raise NotImplementedError(f"{engine}: '{port}' must be fp32/bf16/fp16, got {got}")
    (node,) = list(graph.nodes)
    state_dtypes = (cudnn.data_type.FLOAT, cudnn.data_type.BFLOAT16, cudnn.data_type.HALF)
    state_ports = [(name, node.inputs.get(name)) for name in ("initial_state", "d_final_state")]
    state_ports += [(name, node.outputs.get(name)) for name in ("final_state", "transition", "d_initial_state")]
    for port, tensor in state_ports:
        if tensor is not None and tensor.get_data_type() not in state_dtypes:
            raise NotImplementedError(f"{engine}: '{port}' must be fp32/bf16/fp16, got {tensor.get_data_type()}")
    if not facts.state_pair_match:
        raise NotImplementedError(f"{engine}: initial_state and final_state dtypes must match")
    d_final_state = node.inputs.get("d_final_state")
    d_initial_state = node.outputs.get("d_initial_state")
    if d_final_state is not None and d_initial_state is not None and d_final_state.get_data_type() != d_initial_state.get_data_type():
        raise NotImplementedError(f"{engine}: d_final_state and d_initial_state dtypes must match")


class LevelFacts(NamedTuple):
    """What decides whether a forward plan takes the prefill kernel's levelled table (``level_plan_refusal``)."""

    io_name: str
    dim_k: int
    dim_v: int
    heads_out: int
    heads_key: int
    num_seqs: int
    rows: int  # token rows of the batch
    b_t: int
    num_sm: int
    compute_capability: Tuple[int, int]  # of the part the plan is built for
    expand_num: int = 1  # GDP's sub-token expansion: the chunks of a token block, which a border never splits
    scheme: str = "uncut"  # "uncut", or the scheme the plan chose in its place: chain, dv_split, warmup
    batch_invariant: bool = False
    tail_pieces: int = 0  # pieces of the chain tail the plan carries (0: no tail, or a value-width tail)
    ragged_pieces: bool = False
    state_in_place: bool = True  # one fp32 state table is the seed and receives the final state
    folded_seed: bool = False  # preceding summaries or a composed initial state
    checkpoints: bool = False
    context: bool = False  # the forward leaves a context for the backward of the same tokens


def level_plan_refusal(kernel_module, facts: LevelFacts):
    """Why a forward plan keeps the uncut table, or ``None`` where it takes the levelled one.  The levelled table cuts a
    (sequence, head) tile at a share border and runs it as two items that hand the fp32 state over through its stored
    row, so it needs: the kernel's level build at this geometry; a plan that is the uncut one with nothing in front of or
    behind the prefill (no chain group, value-width split, cut table or ragged pieces); a schedule that may depend on the
    batch; one fp32 state table as seed and final state, with no folded seed; no checkpoint (a checkpoint row belongs to
    one item); no context for a backward (its piece and tail tables are those of the plan above); a total that divides
    into sequences of one length (the prologue checks the lengths themselves); value heads
    in whole groups per key head; a shape the table can be laid out for, in the expanded chunks of a sub-token expansion
    (whose token blocks a border never splits); and a cost below the plan the engine would run in its place by the model's margin
    (``common/split_k.py``: ``level_plan_pays``, a CTA's share of the chunks and the table's overhead against the uncut
    table or the chain tail).  Where the levelled table is taken it runs the whole batch: a tail -- the plan's last partial wave as a
    launch of its own -- is dropped there."""
    from .common.host import get_dtype
    from .common.split_k import level_plan_pays, level_plan_shape

    if not kernel_module.level_plan_form(get_dtype(facts.io_name), facts.dim_k, facts.dim_v):
        return "level_plan_form"
    if facts.scheme != "uncut":
        return "scheme"
    if facts.batch_invariant:
        return "batch_invariant"
    if facts.ragged_pieces:
        return "tail"
    if not facts.state_in_place or facts.folded_seed:
        return "state"
    if facts.checkpoints:
        return "checkpoints"
    if facts.context:
        return "context"
    if facts.expand_num < 1:
        return "expand_num"
    if facts.num_seqs < 1 or facts.rows % facts.num_seqs != 0:
        return "lengths"
    if facts.heads_key < 1 or facts.heads_out % facts.heads_key != 0:
        return "heads"
    group = facts.heads_out // facts.heads_key
    n_tiles = facts.num_seqs * facts.heads_out
    chunks = -(-(facts.rows // facts.num_seqs * facts.expand_num) // facts.b_t)
    if not level_plan_shape(n_tiles, chunks, facts.num_sm, facts.heads_out, group, facts.expand_num):
        return "shape"
    if not (kernel_module.LEVEL_TEST and kernel_module.LEVEL_FORCE) and not level_plan_pays(n_tiles, chunks, facts.num_sm, group, facts.b_t, facts.tail_pieces):
        return "cost"
    return None


# Token rows of a one-sequence call that takes the prefill kernel's output-first order (``output_first_refusal``): the
# range in which that order measured faster than the default one.
OUTPUT_FIRST_ROWS = (1024, 12096)


class OutputFirstFacts(NamedTuple):
    """What decides whether a forward plan takes the prefill kernel's output-first order (``output_first_refusal``)."""

    compute_capability: Tuple[int, int]  # of the part the plan is built for
    num_seqs: int
    rows: int  # token rows of the batch
    scheme: str  # the scheme the plan chose: uncut, warmup, dv_split or chain
    expand_num: int = 1
    state_in_place: bool = True  # one fp32 state table is the seed and receives the final state, with no folded seed
    checkpoints: bool = False
    tail: bool = False  # a tail or a chain group runs beside the prefill
    context: bool = False  # the forward reads or leaves a context
    open_chunk: bool = False
    io_name: str = "bfloat16"  # the dtype of q, k, v and the output: float16 or bfloat16
    dim_k: int = 128  # the key width


def output_first_refusal(facts: OutputFirstFacts):
    """Why a forward plan keeps the prefill kernel's default order, or ``None`` where it takes the output-first one
    (``kernel/gdn_prefill_f16.py``: the operands of a chunk's output product first; the same bytes).  The order is a
    choice of speed, made from the call's configuration alone, and it is taken only where it measured faster than the
    default order: on compute capability 10.0, for one bf16 sequence of key width 128 that runs as one launch of the
    value-width split (two tiles of half the value columns per head, on an fp32 state table that is the seed and receives
    the final state), at one step per token, with ``OUTPUT_FIRST_ROWS[0]`` to ``OUTPUT_FIRST_ROWS[1]`` token rows.
    Several sequences measured slower with it, a chain of pieces spends its time in other kernels, and key width 64
    measured little or no gain; a plan with checkpoint rows, a tail, a context or an open chunk, and fp16 operands, are
    not measured.  All of these keep the default order."""
    if tuple(facts.compute_capability) != (10, 0):
        return "capability"
    if facts.num_seqs != 1:
        return "sequences"
    if facts.scheme != "dv_split":
        return "scheme"
    if facts.expand_num != 1:
        return "expand_num"
    if not facts.state_in_place:
        return "state"
    if facts.checkpoints:
        return "checkpoints"
    if facts.tail:
        return "tail"
    if facts.context:
        return "context"
    if facts.open_chunk:
        return "open_chunk"
    if facts.io_name != "bfloat16":
        return "dtype"
    if facts.dim_k != 128:
        return "key_width"
    if not OUTPUT_FIRST_ROWS[0] <= facts.rows <= OUTPUT_FIRST_ROWS[1]:
        return "rows"
    return None


def dense_layout_message(plan_name, ports, offender, rule="must have a stride-1 innermost dim (buffers pass straight to the kernel)") -> str:
    """Name the port behind ``all_dense_layout``'s failing slot. Buffers pass
    straight to the stride-plumbed kernels, so the execute-time rules are a
    stride-1 innermost dim and, for the operands the kernels fetch through TMA (the
    compiled object's ``tma_ports``), 16-byte aligned outer strides and base; this walk only runs on the way to raising."""
    for slots in ports.values():
        for direction in (slots.inputs, slots.outputs):
            for port, slot in direction.items():
                if slot == offender:
                    return f"{plan_name}: buffer for {port!r} {rule}"
    return f"{plan_name}: the buffer at variant-pack slot {offender} {rule}"


class FrostLaPlan(CompiledPlan):
    """A compiled LA executor, driven from the normalized variant pack: the
    port-to-slot join is a property of the graph, so it happens once and is
    kept; between executes only the buffer addresses move."""

    takes_variant_pack = True

    def __init__(self, compiled):
        self.compiled = compiled
        self.ports = None
        self.tma_indices = []
        self.indices = None
        self.context_size = int(getattr(compiled, "context_size", 0))
        self.slot_bindings = None  # (port, declared dims, declared dtype) of a plan on open_chunk slots or of a span plan
        self.check_producers = getattr(compiled, "check_producers", None)

    def get_workspace_size(self) -> int:
        return self.compiled.workspace_bytes()

    def get_context_size(self) -> int:
        return self.context_size

    def execute(self, graph, variant_pack, ctx) -> None:
        launch_device = variant_pack.device
        if launch_device != self.compiled.device:
            raise ValueError(
                f"{self.compiled.plan_name}: plan was built for cuda:{self.compiled.device}, " f"but cuda:{launch_device} is current; build one plan per device"
            )
        ports = self.ports
        if ports is None:
            ports = bind_ports(graph, variant_pack)
            (slots,) = ports.values()
            names = list(slots.inputs) + list(slots.outputs)
            self.indices = list(slots.inputs.values()) + list(slots.outputs.values())
            tma_ports = getattr(self.compiled, "tma_ports", frozenset())
            self.tma_indices = [slot for direction in (slots.inputs, slots.outputs) for port, slot in direction.items() if port in tma_ports]
            self.compiled.bind(names)
            if getattr(self.compiled, "open_chunk", False) or getattr(self.compiled, "span", False):
                self.slot_bindings = [(name, *self.compiled.slot_geometry.get(name, ((), None))) for name in names]
            self.ports = ports  # last: a concurrent execute reads the fields above once this is set
        span = self.slot_bindings is not None and getattr(self.compiled, "span", False)
        if self.slot_bindings is not None and variant_pack.overridden:
            raise ValueError(f"{self.compiled.plan_name}: {SPAN_OVERRIDES if span else SLOT_OVERRIDES}")
        if self.slot_bindings is not None and not (span and span_checked.on):  # the op's span call was held by check_span
            facts = variant_pack.native._facts_as(self.indices, operand_facts, DTYPE_NAMES)  # read every call, nothing kept
            described = variant_pack.graph_described  # empty unless the pack read an operand as its declaration
            if described:
                described = [binding[0] for binding, slot in zip(self.slot_bindings, self.indices) if slot in described]
            size = 0 if span else self.compiled.slot_bytes
            refusal = slot_call_refusal(facts, self.slot_bindings, self.compiled.device, size, described, "span" if span else "slot")
            if refusal:
                raise ValueError(f"{self.compiled.plan_name}: {refusal}")
        ok, offender = variant_pack.all_dense_layout()
        if not ok:
            raise ValueError(dense_layout_message(self.compiled.plan_name, ports, offender))
        ok, offender = variant_pack.all_tma_layout(self.tma_indices)
        if not ok:
            raise ValueError(dense_layout_message(self.compiled.plan_name, ports, offender, "needs 16-byte aligned outer strides and base (TMA)"))
        if self.check_producers is not None:
            self.check_producers(variant_pack, self.indices)
        views = variant_pack.operands(self.indices)
        workspace = Workspace.over(variant_pack, self.compiled.workspace_size, type(self.compiled).__name__)
        if not self.context_size:
            self.compiled.run(views, workspace, ctx.stream)
            return
        if ctx.context is None:
            raise ValueError(
                f"{self.compiled.plan_name} requires a {self.context_size}-byte context but execute() received none; "
                f"allocate graph.get_context_size() bytes and pass the buffer as context= to execute()"
            )
        context = Workspace(ctx.context, 0, type(self.compiled).__name__)
        if context.nbytes != self.context_size:
            raise ValueError(
                f"{self.compiled.plan_name}: the context must be {self.context_size} bytes (the summary's context for these tokens), got {context.nbytes}"
            )
        self.compiled.run(views, workspace, ctx.stream, context)
