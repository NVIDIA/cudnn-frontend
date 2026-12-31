# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The sm90 (Hopper) path of FROST's GDN engine (``gdn_frost``), laid out as FROST's (``frost/gdn_engine.py``:
``build_gdn``, ``CompiledGdn``; the GDN gates are FROST's ``gdn_support_gates``).  ``GdnFrostEngine`` switches here on SM90: its ``check_support``
calls :func:`check_support_sm90` and its ``build_gdn`` returns :func:`build_gdn_sm90`'s ``CompiledGdn``, which runs
under FROST's own variant-pack plan (``frost/engine.py``, ``FrostLaPlan``) like the Blackwell one.

The Blackwell GDN kernels are ``tcgen05`` MMA and Tensor Memory, so on sm90 FROST
runs this kernel instead: a single fused CuTe DSL kernel per graph: four
warpgroups per CTA (WG0 the output of chunk c, WG1 the fp32 state chain, WG2 TMA
loads and the gate scan, WG3 A = K K^T -> L and the (I + L) inverse), one 2-CTA
cluster per (head, sequence) item splitting d_v. The launch is always persistent, as
FROST's: min(items, SMs / 2) CTA pairs walk the items longest first. With
``use_qk_l2norm`` FROST's pre-pass (``frost/common/l2norm.py``) first writes
normalized bf16 copies of q / k into the workspace, and the main kernel reads those.
When the launch leaves most SMs idle and the sequences are long, the sequences are cut into
pieces that run in parallel (intra-card context parallelism, FROST's piece chain;
:meth:`CompiledGdn.run_chain`, ``common.piece_chain.choose_pieces``): FROST's piece table built on the
device, one summary launch, FROST's fp32 state chain, then the main pass. Every kernel launches
through TVM-FFI with the token, sequence and slot counts (and a state pool's strides) as
launch values, so it compiles once per head / dtype / mode configuration and a new batch
shape never recompiles (as FROST's kernels).

Varlen THD is native: each cluster reads its sequence's bounds from
``cu_seqlens`` on the device, so any lengths (including zero) are served without
a host sync. Scope is otherwise declined rather than silently mis-served -- see
:func:`gdn_support_gates_sm90`.
"""

import math

import cudnn
from cudnn.engines.base import require_stream
from cudnn.frost import buffers
from cudnn.frost.device import current_device
from cudnn.frost.workspace import WorkspaceLayout, carve_plan

from ...graph_analyzer import analyze
from ...hopper.layout import declared_layout_reason

HOPPER_SM = 90
HEAD_DIM = 128
QKV = ("q", "k", "v")
GB = ("g", "beta")  # read one element at a time through launch-value strides: a padded g / beta is read in place
# Operands the kernels fetch through TMA or 16-byte vectors with their strides as launch values (q / k / v slices, a
# padded state pool) or at a 16-byte aligned base: checked on every execute with the variant pack's TMA rule (16-byte
# aligned base and outer strides), as FROST's engines do (frost/engine.py, FrostLaPlan.execute)
TMA_PORTS = frozenset({"q", "k", "v", "O", "state_checkpoints", "initial_state", "final_state"})


def build_gdn_sm90(
    graph,
    *,
    multiprocessor_count,
    compute_capability,
    level_plan_refusal,
    output_first_refusal,
):
    """Import the kernel module and wrap the single node; cute.compile is cached inside the kernel modules per static
    config and runs on first execute, when the real buffers are known."""
    nodes = list(graph.nodes)
    if len(nodes) != 1 or getattr(nodes[0].node_type, "name", None) != "GDN":
        raise ValueError("build_gdn_sm90: graph does not contain exactly one GDN node")
    from .kernel import gdn_prefill_sm90 as kernel_module

    return CompiledGdn(
        nodes[0],
        kernel_module,
        graph._facts_for(analyze),
        multiprocessor_count=multiprocessor_count,
        compute_capability=compute_capability,
        level_plan_refusal=level_plan_refusal,
        output_first_refusal=output_first_refusal,
    )


def hopper_la_gate(engine: str, facts, op: str) -> None:
    """The Hopper LA engine's check_support core (FROST's ``frost_la_gate``): the analyzer record, the device / DSL
    environment, and the gates on the io tensors."""
    if facts is None or facts.op != op:
        raise NotImplementedError(f"{engine} supports exactly one {op} node")
    if facts.invalid:
        raise NotImplementedError(f"{engine}: {facts.invalid}")
    sm = buffers.current_sm()
    if sm != HOPPER_SM:
        raise NotImplementedError(f"{engine}: the sm90 path requires SM90 (found {sm})")
    try:
        from .kernel import gdn_prefill_sm90  # noqa: F401 -- availability probe
    except ImportError as exc:
        raise NotImplementedError(f"{engine} requires the cutedsl extra: {exc}") from exc
    if facts.is_bwd:
        raise NotImplementedError(f"{engine}: forward only; there is no Hopper GDN backward kernel yet")
    if not facts.uniform_io or facts.io_dtype not in (cudnn.data_type.BFLOAT16, None):
        raise NotImplementedError(f"{engine}: q/k/v/O must be bf16, got {facts.io_dtype}")
    if not facts.thd_layout:
        raise NotImplementedError(f"{engine}: q/k/v must be THD [total_T, heads, dim]")
    if any(h <= 0 or facts.h_o % h for h in (facts.h_q, facts.h_k, facts.h_v)):
        raise NotImplementedError(f"{engine}: q/k/v head counts must each divide HO (got {facts.h_q}/{facts.h_k}/{facts.h_v}, HO={facts.h_o})")
    if facts.g_dtype not in (cudnn.data_type.FLOAT, cudnn.data_type.BFLOAT16, cudnn.data_type.HALF, None):
        raise NotImplementedError(f"{engine}: 'g' must be fp32/fp16/bf16, got {facts.g_dtype}")
    if facts.cu_dtype not in (cudnn.data_type.INT32, None):
        raise NotImplementedError(f"{engine}: 'cu_seqlens' must be int32, got {facts.cu_dtype}")


def gdn_support_gates_sm90(engine: str, facts, *, gdn_support_gates) -> None:
    """FROST's GDN gates (``frost/gdn_engine.py``, ``gdn_support_gates``), then what the sm90 kernel does not serve: the
    context buffer and composed summaries / state, rows after each block, 16-bit / fp8 states or fp8 checkpoints, and
    int64 state_indices."""
    gdn_support_gates(engine, facts)
    if facts.has_composed_summaries or facts.has_composed_state or facts.output_context or facts.input_context:
        raise NotImplementedError(f"{engine}: on SM90, context-parallel summaries, composed state and the context buffer are not served")
    if facts.checkpoint_after_block:
        raise NotImplementedError(f"{engine}: on SM90, checkpoint_after_block rows are not produced (rows hold the state before each block)")
    for port, got in (("initial_state", facts.state_dtype), ("final_state", facts.final_state_dtype)):
        if got not in (cudnn.data_type.FLOAT, None):
            raise NotImplementedError(f"{engine}: on SM90, '{port}' must be fp32, got {got}")
    if facts.checkpoint_every_n_tokens and facts.state_checkpoints_out_dtype in (cudnn.data_type.FP8_E4M3, cudnn.data_type.FP8_E5M2):
        raise NotImplementedError(f"{engine}: on SM90, 'state_checkpoints' must be fp32 or bf16, got {facts.state_checkpoints_out_dtype}")
    if facts.has_state_indices and facts.state_indices_dtype not in (cudnn.data_type.INT32, None):
        raise NotImplementedError(f"{engine}: on SM90, 'state_indices' must be int32, got {facts.state_indices_dtype}")
    # gate and beta preprocessing run in the gate warp: safe_gate (-exp(a_log) softplus(g + dt_bias)), gate_domain
    # "linear" (alpha), use_beta_sigmoid_in_kernel (sigmoid) and allow_neg_eigval (2 sigmoid)
    gate_domain = getattr(facts, "gate_domain", "log")
    if gate_domain not in ("log", "linear"):
        raise NotImplementedError(f"{engine}: gate_domain {gate_domain!r} is unsupported")
    if facts.safe_gate and gate_domain != "log":
        raise NotImplementedError(f"{engine}: safe_gate takes raw logits, not a linear-domain gate")
    if facts.allow_neg_eigval and not facts.use_beta_sigmoid:
        raise NotImplementedError(f"{engine}: allow_neg_eigval requires use_beta_sigmoid_in_kernel")
    # overwrite_initial_state: the op binds final_state to the initial_state buffer. Safe in place: every CTA reads its
    # own (sequence, head, d_v half) state rows before it writes them, and in context parallelism the state chain
    # consumes initial_state before the main pass writes final_state.  batch_invariant: runs uncut (no context
    # parallelism), so every sequence's result is bitwise independent of the batch; the persistent launch and the
    # cluster P split are bitwise neutral.


def check_support_sm90(engine: str, graph, facts, *, gdn_support_gates) -> None:
    """``GdnFrostEngine.check_support`` on SM90: what the sm90 kernel serves (head dim 128, bf16, forward)."""
    hopper_la_gate(engine, facts, "GDN")
    if facts.d_qk != HEAD_DIM:
        raise NotImplementedError(f"{engine}: on SM90, q/k head dim must be {HEAD_DIM}, got {facts.d_qk}")
    if facts.d_v != HEAD_DIM:
        raise NotImplementedError(f"{engine}: on SM90, v head dim must be {HEAD_DIM}, got {facts.d_v}")
    (node,) = graph.nodes
    # q / k / v may be declared strided (fused-projection slices, as FlashInfer passes them); every other port packed
    for label in QKV:
        tensor = node.inputs.get(label)
        dim, stride = list(getattr(tensor, "dim", None) or []), list(getattr(tensor, "stride", None) or [])
        # declared strides: the same TMA rule the execute-time check applies (unit d stride, 16-byte outer strides)
        if dim and stride and not buffers.is_contiguous(dim, stride) and (stride[-1] != 1 or any(x % 8 for x in stride[:-1])):
            raise NotImplementedError(
                f"{engine}: '{label}' needs a unit head-dim stride and 16-byte aligned token / head strides, declared " f"dim={dim} stride={stride}"
            )
    reason = declared_layout_reason(node, engine, skip=QKV)
    if reason is not None:
        raise NotImplementedError(reason)
    gdn_support_gates_sm90(engine, facts, gdn_support_gates=gdn_support_gates)


class CompiledGdn:
    """Compiled sm90 GDN plan over the resolved node buffers, run by FROST's ``FrostLaPlan``.  The shared GDN planner fixes the scheme at build: ``uncut``
    (one item per sequence and head, one persistent launch) or ``chain`` (per-piece H and M from the fused summary, an
    fp32 state chain seeding every piece, the prefill over the pieces as independent sequences; :meth:`run_chain`).

    ``proposed_scheme`` records the shared planner's recommendation, not the SM90 launch contract. Both ``warmup``
    and ``dv_split`` proposals intentionally dispatch as ``uncut``: the fused SM90 kernel owns the state chain and
    its two-CTA value-width partition in one persistent launch. Only a ``chain`` proposal selects :meth:`run_chain`.

    The kernel is destination-passing: ``O`` and ``final_state`` are written in place.  It always reads a seed and
    writes a final state, so a graph without them gets a zero seed and a scratch final state."""

    tma_ports = TMA_PORTS

    def __init__(
        self,
        node,
        kernel_module,
        facts,
        *,
        multiprocessor_count,
        compute_capability,
        level_plan_refusal,
        output_first_refusal,
    ):
        self.kernel_module = kernel_module
        self.plan_name = "GdnFrostEngine (GDN, sm90)"
        self.device = current_device()
        q, k, v, cu = (node.inputs[p] for p in ("q", "k", "v", "cu_seqlens"))
        self.total = int(q.dim[0])
        self.k_dim = int(q.dim[2])
        self.v_dim = int(v.dim[2])
        self.n_seqs = int(cu.dim[0]) - 1
        self.h_o = facts.h_o
        HQ, HK, HV, HO, N, T, K, V = int(q.dim[1]), int(k.dim[1]), int(v.dim[1]), self.h_o, self.n_seqs, self.total, self.k_dim, self.v_dim
        scale = node.params.get("scale")
        self.scale = float(scale) if scale is not None else 1.0 / math.sqrt(self.k_dim)
        # q/k L2 norm: FROST's pre-pass (frost/common/l2norm.py) writes normalized bf16 copies of q / k into the
        # workspace, and the main kernel reads those
        self.use_qk_l2norm = bool(node.params.get("use_qk_l2norm", False))
        # gate / beta preprocessing done by the kernel's gate warp, on FROST's gate flags (GdnPrefillCfg.safe_gate / log_gate)
        self.safe_gate = bool(facts.safe_gate)
        self.log_gate = getattr(facts, "gate_domain", "log") == "log"
        self.beta_mode = (2 if facts.allow_neg_eigval else 1) if facts.use_beta_sigmoid else 0
        self.state_pool = bool(facts.has_state_indices)
        # state checkpoints are written by the uncut kernel's state chain (no context-parallel split)
        self.checkpoint_every = int(facts.checkpoint_every_n_tokens or 0)
        from ..common.piece_chain import DV_SPLIT_TILES, chain_group_pays, chain_pays, choose_pieces, is_dv_split, ragged_pieces
        from ..common.tail import choose_tail

        self.num_sm = multiprocessor_count(self.device)
        self.b_t = kernel_module.BT
        self.batch_invariant = bool(node.params.get("batch_invariant", False))
        self.overwrite_initial_state = bool(node.params.get("overwrite_initial_state", False))
        expand_num = max(1, int(node.params.get("num_householder", 1) or 1))
        self.expand_num = expand_num
        q_rows = T // expand_num
        self.pieces, self.unit_chunks = choose_pieces(
            num_seqs=N,
            heads_out=HO,
            num_sm=self.num_sm,
            total_tokens=q_rows,
            b_t=self.b_t,
            cadence_tokens=self.checkpoint_every,
            batch_invariant=self.batch_invariant,
            expand_num=expand_num,
        )
        if self.checkpoint_every:
            self.pieces = 0
        dv_split = not self.batch_invariant and is_dv_split(
            num_seqs=N,
            heads_out=HO,
            dim_v=V,
            num_sm=self.num_sm,
            total_tokens=q_rows,
            b_t=self.b_t,
            expand_num=expand_num,
            unit_chunks=self.unit_chunks,
            uncut=self.overwrite_initial_state,
        )
        by_shape = self.batch_invariant or bool(node.params.get("input_context", False)) or bool(node.params.get("output_context", False))
        chain_by_cost = expand_num == 1 and self.overwrite_initial_state and not by_shape
        chain_group = 0
        if not self.batch_invariant and "preceding_state_update" not in node.inputs and "composed_initial_state" not in node.inputs:
            chain_group = ragged_pieces(heads_out=HO, num_sm=self.num_sm, total_tokens=q_rows)
            if chain_group and chain_by_cost and not chain_group_pays(pieces=chain_group, num_seqs=N, heads_out=HO, num_sm=self.num_sm, total_tokens=q_rows):
                chain_group = 0
        if self.pieces and chain_by_cost and not chain_group and not chain_pays(pieces=self.pieces, num_seqs=N, total_tokens=q_rows, split=dv_split):
            self.pieces = 0
        self.chain = self.pieces > 0
        self.proposed_dv_split = not self.chain and dv_split
        self.proposed_split = not self.chain and not self.proposed_dv_split and not self.batch_invariant and not self.overwrite_initial_state
        self.proposed_scheme = "chain" if self.chain else "dv_split" if self.proposed_dv_split else "warmup" if self.proposed_split else "uncut"
        self.dispatch_scheme = "chain" if self.chain else "uncut"
        self.tiles_per_head = DV_SPLIT_TILES if self.proposed_dv_split else 1
        self.tail = None
        self.ragged_pieces = 0 if self.chain else chain_group
        if not self.chain and not self.proposed_dv_split and not self.batch_invariant:
            self.tail = choose_tail(
                num_seqs=N,
                heads_out=HO,
                num_sm=self.num_sm,
                total_tokens=q_rows,
                b_t=self.b_t,
                cadence_tokens=self.checkpoint_every,
                expand_num=expand_num,
                dim_v=V,
            )
            if self.tail is not None and self.tail.batch_base == 0 and ("preceding_state_update" in node.inputs or "composed_initial_state" in node.inputs):
                self.tail = None
            if (
                self.tail is not None
                and not self.tail.dv_split
                and chain_by_cost
                and not chain_pays(pieces=self.tail.pieces, num_seqs=N, total_tokens=q_rows, tail=True)
            ):
                self.tail = None
        self.n_tiles = N * HO * self.tiles_per_head
        from ..engine import LevelFacts, OutputFirstFacts
        from ..kernel import gdn_prefill_f16 as planner_kernel

        HK = int(k.dim[1])
        self.io_name = "float16" if q.get_data_type().name == "HALF" else "bfloat16"
        scheme = self.proposed_scheme
        state_in_place = bool(
            self.overwrite_initial_state
            and "final_state" in node.outputs
            and "initial_state" in node.inputs
            and node.inputs["initial_state"].get_data_type().name == "FLOAT"
        )
        folded_seed = "preceding_state_update" in node.inputs or "composed_initial_state" in node.inputs
        device_compute_capability = compute_capability(self.device)
        self.level_refusal = level_plan_refusal(
            planner_kernel,
            LevelFacts(
                io_name=self.io_name,
                dim_k=K,
                dim_v=V,
                heads_out=HO,
                heads_key=HK,
                num_seqs=N,
                rows=q_rows,
                b_t=self.b_t,
                num_sm=self.num_sm,
                compute_capability=device_compute_capability,
                expand_num=expand_num,
                scheme=scheme,
                batch_invariant=self.batch_invariant,
                tail_pieces=self.tail.pieces if self.tail is not None and not self.tail.dv_split else 0,
                ragged_pieces=bool(self.ragged_pieces),
                state_in_place=state_in_place,
                folded_seed=folded_seed,
                checkpoints=bool(self.checkpoint_every or "state_checkpoints" in node.outputs),
                context=bool(node.params.get("output_context", False)),
            ),
        )
        self.level_plan = self.level_refusal is None
        if self.level_plan:
            self.tail = None
        self.output_first_refusal = output_first_refusal(
            OutputFirstFacts(
                compute_capability=device_compute_capability,
                num_seqs=N,
                rows=q_rows,
                scheme=scheme,
                expand_num=expand_num,
                state_in_place=state_in_place and not folded_seed,
                checkpoints=bool(self.checkpoint_every or "state_checkpoints" in node.outputs),
                tail=self.tail is not None or bool(self.ragged_pieces),
                context=bool(node.params.get("input_context", False) or node.params.get("output_context", False)),
                open_chunk="open_chunk" in node.inputs,
                io_name=self.io_name,
                dim_k=K,
            )
        )
        self.output_first = self.output_first_refusal is None
        # always the persistent launch, as FROST: min(items, SMs / 2) CTA pairs walk the (sequence, head) items, longest
        # sequence first (context parallelism: the piece table's slots).  It overlaps each item's start-up with the
        # previous item when there is more than one wave (H100: 16/64 B=2/4/16 8k 1.06-1.09x, MHA 1.06-1.08x); a
        # one-wave launch is one item per pair (same speed); context-parallel launches pay its register split
        # (4/16 4k / 8k 0.92 / 0.90x, 2/8 4k 0.96x) for one launch path
        self.persistent = True
        self.l2norm = None  # L2NormQkRecipe, built on the first execute
        self.state_chain = None  # CompiledStateChain, built on the first chain execute
        # every scratch buffer is a region of the caller's workspace (FROST's CompiledGdn): nothing is allocated at
        # execute, and the kernels take the variant pack's views and these carves as DLPack buffers
        layout = WorkspaceLayout()
        regions = []
        if "final_state" not in node.outputs and not self.state_pool:
            regions.append(("scratch_state", layout.add(N * HO * V * K * 4), "float32", (N, HO, V, K)))  # the kernel always writes a final state
        if self.use_qk_l2norm and T > 0:
            # FROST's normalized copies (its regions q_n / k_n), read by the main kernel in place of q / k
            regions.append(("q_n", layout.add(T * HQ * K * 2), "bfloat16", (T, HQ, K)))
            regions.append(("k_n", layout.add(T * HK * K * 2), "bfloat16", (T, HK, K)))
        if not self.chain:
            regions.append(("order", layout.add(max(N, 1) * 4), "int32", (max(N, 1),)))  # the persistent launch's longest-first order
        if self.chain:
            S = N * self.pieces
            # the summary pass writes H at row slot and M at row S + slot of one buffer; the chain reads the two halves
            off_summ = layout.add(2 * S * HO * V * K * 4)
            regions.append(("summ", off_summ, "float32", (2 * S, HO, V, K)))
            regions.append(("summ_h", off_summ, "float32", (S, HO, V, K)))
            regions.append(("summ_m", off_summ + S * HO * V * K * 4, "float32", (S, HO, K, K)))
            regions.append(("entry", layout.add(S * HO * V * K * 4), "float32", (S, HO, V, K)))  # every slot's entry state
            # FROST's piece table: slot s covers [cu_pieces[s], cu_pieces[s + 1]); main_rows are row bases slot * HO
            # (sequence b owns slots main_rows[b] / HO ..); summary_rows are written by its table, unread here
            regions.append(("cu_pieces", layout.add((S + 1) * 4), "int32", (S + 1,)))
            regions.append(("main_rows", layout.add((N + 1) * 4), "int32", (N + 1,)))
            regions.append(("summary_rows", layout.add((N + 1) * 4), "int32", (N + 1,)))
        if T == 0:
            # no tokens: TMA needs a non-empty box, so the token tensors are stood in for by one-row regions (never read)
            for name, heads, dim in (("q", HQ, K), ("k", HK, K), ("v", HV, V), ("O", HO, V)):
                regions.append(("row_" + name, layout.add(heads * dim * 2), "bfloat16", (1, heads, dim)))
            g_name, beta_name = dtype_name_of(facts.g_dtype, "float32"), dtype_name_of(facts.beta_dtype, "float32")
            regions.append(("row_g", layout.add(HO * buffers.DTYPE_ITEMSIZE[g_name]), g_name, (1, HO)))
            regions.append(("row_beta", layout.add(HO * buffers.DTYPE_ITEMSIZE[beta_name]), beta_name, (1, HO)))
        self.workspace_size = layout.size
        self.carve_names = [name for name, _, _, _ in regions]
        self.carve = carve_plan(self.plan_name, [(off, dt, shape) for _, off, dt, shape in regions]) if regions else None

    def workspace_bytes(self) -> int:
        return self.workspace_size

    def bind(self, names) -> None:
        self.names = list(names)
        # compiled with static packed strides: every operand but q / k / v, g / beta, the initial state (only read) and a
        # state pool, which take theirs at launch (16-byte aligned, the TMA rule FrostLaPlan checks)
        pool = ("final_state",) if self.state_pool else ()
        self.packed_ports = [(name, i) for i, name in enumerate(self.names) if name not in QKV + GB + ("initial_state",) + pool]

    def run(self, views, workspace, stream, context=None) -> None:
        stream = require_stream(stream, type(self).__name__)
        for name, i in self.packed_ports:
            if not buffers.is_contiguous(list(views[i].shape), list(views[i].stride())):
                raise ValueError(
                    f"{self.plan_name}: the sm90 kernel indexes '{name}' as a packed row-major operand, but it was passed with "
                    f"shape={tuple(views[i].shape)} stride={tuple(views[i].stride())}. Pass a contiguous tensor, or select "
                    f"another GDN engine with plan_name."
                )
        t = dict(zip(self.names, views))
        w = dict(zip(self.carve_names, workspace.carve(self.carve))) if self.carve is not None else {}
        if self.total == 0:
            for name in ("q", "k", "v", "O", "g", "beta"):
                t[name] = w["row_" + name]
        initial_state = t.get("initial_state")  # None: the kernels start from zero themselves (no zeros tensor)
        final_state = t.get("final_state")
        if final_state is None and self.state_pool:
            final_state = initial_state  # the pool implies overwrite: final states go back to rows state_indices[n]
        if final_state is None:
            final_state = w["scratch_state"]
        q, k = self.run_l2norm(t["q"], t["k"], w, stream) if self.use_qk_l2norm and self.total > 0 else (t["q"], t["k"])
        if self.chain:
            self.assert_dispatch("chain")
            self.run_chain(t, w, q, k, initial_state, final_state, stream)
            return
        self.assert_dispatch("uncut")
        self.kernel_module.run(
            q, k, t["v"], t["g"], t["beta"], t["cu_seqlens"], initial_state, t["O"], final_state,
            self.scale, stream, persistent=self.persistent, order_buf=w.get("order"),
            **self.gate_kw(t, w),
        )  # fmt: skip

    def assert_dispatch(self, selected_scheme: str) -> None:
        planned_scheme = "chain" if self.chain else "uncut"
        if self.dispatch_scheme != planned_scheme or selected_scheme != self.dispatch_scheme:
            raise AssertionError(f"{self.plan_name}: plan dispatch {self.dispatch_scheme!r} does not match selected call {selected_scheme!r}")

    def run_l2norm(self, q, k, w, stream):
        """FROST's q / k L2-norm pre-pass (frost/common/l2norm.py): normalized bf16 copies into the workspace regions
        q_n / k_n, read through q / k's own strides (a fused qkv slice works as is); returns the copies."""
        from ..common.l2norm import build_l2norm_qk, run_l2norm_qk

        if self.l2norm is None:
            self.l2norm = build_l2norm_qk(q, k, w["q_n"], w["k_n"], None, None, stream=stream)
        else:
            run_l2norm_qk(self.l2norm, q, k, w["q_n"], w["k_n"], None, None, stream)
        return w["q_n"], w["k_n"]

    def run_chain(self, t, w, q, k, initial_state, final_state, stream) -> None:
        """Context parallelism: the batch runs as the filled slots of FROST's piece table, built on the device (at most
        ``N * P`` equal-span slots, a sequence taking slots in proportion to its length, so an uneven batch has the critical
        path of an even one); the kernels read the table as is (``cu_pieces`` / ``main_rows``) and run its
        ``main_rows[N] / HO`` filled slots, so no slot is dead.  The summaries and entry states are slot rows
        ``[slot, head]`` of workspace regions; a sequence's slots are consecutive."""
        from ..common.piece_chain import build_state_chain, run_piece_table, run_state_chain

        P = self.pieces
        gate_kw = self.gate_kw(t, w)
        args = (q, k, t["v"], t["g"], t["beta"], t["cu_seqlens"])
        # the piece table, on the device from cu_seqlens (no host sync)
        run_piece_table(
            t["cu_seqlens"],
            w["cu_pieces"],
            w["main_rows"],
            w["summary_rows"],
            stream,
            heads_out=self.h_o,
            b_t=self.kernel_module.BT,
            unit_chunks=self.unit_chunks,
            expand_num=self.expand_num,
            length_rule=self.batch_invariant,
            device=self.device,
        )
        piece_table = (w["cu_pieces"], w["main_rows"])
        # summaries: every piece's H (from zero, as FROST's) and M, one launch; the summary pass writes no output, so it
        # takes the caller's O as its (unwritten) output operand
        self.kernel_module.run(
            *args, None, t["O"], w["summ"], self.scale, stream, summary=True, pieces=P, piece_table=piece_table, persistent=self.persistent, **gate_kw
        )
        # FROST's fp32 state chain, one launch: per sequence X_0 = S_in (zero without one; with state_indices pool row
        # state_indices[n]), X_j = X_{j-1} @ M_{j-1} + H_{j-1} over its filled slots
        state_indices = gate_kw["state_indices"]
        if self.state_chain is None:
            self.state_chain = build_state_chain(
                heads_out=self.h_o, dim_v=self.v_dim, dim_k=self.k_dim, pieces=P, reverse=False, transpose=False,
                has_seed=initial_state is not None, has_tail=False, emit_summary=False, filled_only=True,
                device=self.device, opt_level=3, has_seed_indices=state_indices is not None,
            )  # fmt: skip
        run_state_chain(
            self.state_chain,
            self.n_seqs,
            w["summ_h"],
            w["summ_m"],
            w["entry"],
            initial_state,
            None,
            None,
            stream,
            main_rows=w["main_rows"],
            seed_indices=state_indices,
        )
        # main pass: every slot from its exact entry state; a sequence's last piece writes final_state
        self.kernel_module.run(
            *args, w["entry"], t["O"], final_state, self.scale, stream, pieces=P, piece_table=piece_table, persistent=self.persistent, **gate_kw
        )

    def gate_kw(self, t, w):
        """The kernel's gate / beta preprocessing arguments (a_log / dt_bias are per-head [HO] when bound)."""
        return dict(
            safe_gate=self.safe_gate,
            log_gate=self.log_gate,
            a_log=t.get("a_log"),
            dt_bias=t.get("dt_bias"),
            beta_mode=self.beta_mode,
            state_indices=t.get("state_indices"),
            state_checkpoints=t.get("state_checkpoints"),
            checkpoint_every=self.checkpoint_every,
        )


def dtype_name_of(data_type, default):
    """A cuDNN data type's buffer dtype name (``frost.buffers``), or ``default`` for an undeclared one."""
    from cudnn.datatypes import _cudnn_to_frost_dtype_name

    return default if data_type is None else _cudnn_to_frost_dtype_name(data_type)
