# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Engine layer shared by the FROST linear-attention families: the check_support core of every engine, the summary
engines' dtype gates, and the compiled-plan wrapper their ``build_plan`` returns."""

from __future__ import annotations

import cudnn
from cudnn.engines.base import CompiledPlan, bind_ports
from cudnn.frost import buffers
from cudnn.frost.workspace import Workspace


def frost_la_gate(engine: str, facts, op: str) -> None:
    """The FROST LA engines' shared check_support core: the analyzer record,
    the device/DSL environment, and the gates common to every family."""
    if facts is None or facts.op != op:
        raise NotImplementedError(f"{engine} supports exactly one {op}/{op}_BWD node")
    if facts.invalid:
        raise NotImplementedError(f"{engine}: {facts.invalid}")
    sm = buffers.current_sm()
    if sm is None or not (100 <= sm <= 103 or sm == 107):
        raise NotImplementedError(f"{engine} requires SM100 / SM103 / SM107 (found {sm})")
    installed, version = buffers.cutedsl_state()
    if not installed:
        raise NotImplementedError(f"{engine} requires the cutedsl extra (nvidia-cutlass-dsl), which is not installed")
    if buffers.cutedsl_too_old(version):
        want = ".".join(str(v) for v in buffers.CUTEDSL_MIN_VERSION)
        raise NotImplementedError(f"{engine} requires nvidia-cutlass-dsl >= {want}; found {version[1]}")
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

    def __init__(self, compiled, *, scalar_beta=False):
        self.compiled = compiled
        self.scalar_beta = scalar_beta
        self.beta_slot = -1
        self.scalar_beta_slot = -1
        self.ports = None
        self.tma_indices = []
        self.indices = None
        self.context_size = int(getattr(compiled, "context_size", 0))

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
            ports = self.ports = bind_ports(graph, variant_pack)
            (slots,) = ports.values()
            names = list(slots.inputs) + list(slots.outputs)
            self.indices = list(slots.inputs.values()) + list(slots.outputs.values())
            tma_ports = getattr(self.compiled, "tma_ports", frozenset())
            self.tma_indices = [slot for direction in (slots.inputs, slots.outputs) for port, slot in direction.items() if port in tma_ports]
            if self.scalar_beta:
                self.beta_slot = slots.inputs["beta"]
                # A shared slot must also satisfy its other port's dense layout.
                if self.indices.count(self.beta_slot) == 1:
                    self.scalar_beta_slot = self.beta_slot
            self.compiled.bind(names)
        ok, offender = variant_pack.all_dense_layout(self.scalar_beta_slot)
        if not ok:
            raise ValueError(dense_layout_message(self.compiled.plan_name, ports, offender))
        ok, offender = variant_pack.all_tma_layout(self.tma_indices, self.beta_slot)
        if not ok:
            rule = (
                "needs a 16-byte aligned base"
                if offender == self.beta_slot and offender not in self.tma_indices
                else "needs 16-byte aligned outer strides and base (TMA)"
            )
            raise ValueError(dense_layout_message(self.compiled.plan_name, ports, offender, rule))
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
