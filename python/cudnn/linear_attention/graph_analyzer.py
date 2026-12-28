# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Engine-agnostic linear-attention graph analysis from ``graph.nodes`` to :class:`LaGraphFacts`.

One analyzer serves the LA families (gdn / kda / gdn2 / gdp / mamba2, single dedicated
nodes sharing the THD port vocabulary). :func:`analyze` is the callable each
family names in ``engines/manifest.py``; PLANNING runs it once per frozen
graph and attaches the record, so the family's engines read that same record
back instead of each parsing the node.
"""

from __future__ import annotations

import numbers
from dataclasses import dataclass
from typing import Any, Optional

import cudnn

BUFFER_NAME_FROM_CUDNN = {
    cudnn.data_type.HALF: "float16",
    cudnn.data_type.BFLOAT16: "bfloat16",
    cudnn.data_type.FLOAT: "float32",
    cudnn.data_type.INT32: "int32",
    cudnn.data_type.INT64: "int64",
    cudnn.data_type.FP8_E4M3: "float8_e4m3fn",
    cudnn.data_type.FP8_E5M2: "float8_e5m2",
}


def to_buffer_dtype(dt) -> str:
    """cudnn.data_type -> the buffer-level dtype name (``buffers.DTYPES`` vocabulary)."""
    return BUFFER_NAME_FROM_CUDNN[dt]


# Default epsilon of the in-kernel q/k L2 normalization, ``x / sqrt(sum(x * x) + eps)``, used when a graph does not set
# ``qk_l2norm_eps``.  It must equal ``cudnn.frost.tile_dsl.pointwise.L2_NORM_EPS``, which cannot be imported here because
# that module needs the CuTe DSL; ``test_gdp_qk_l2norm_eps_default_matches_kernels`` checks that the two are equal.
DEFAULT_QK_L2NORM_EPS = 1.0e-6
# Smallest positive normal and largest finite float32 values.  The kernel adds the epsilon in float32, where a value
# outside this range becomes zero, a subnormal or infinity.
FP32_MIN_NORMAL = 1.1754943508222875e-38
FP32_MAX = 3.4028234663852886e38


def qk_l2norm_eps(params) -> float:
    """A node's ``qk_l2norm_eps`` attribute, or ``DEFAULT_QK_L2NORM_EPS`` when the graph sets none."""
    eps = params.get("qk_l2norm_eps")
    return DEFAULT_QK_L2NORM_EPS if eps is None else float(eps)


def qk_l2norm_eps_error(eps, use_qk_l2norm) -> Optional[str]:
    """Check a ``qk_l2norm_eps`` value.  Returns the error message, or None when the value is valid.

    ``use_qk_l2norm`` (``use_qk_l2norm_in_kernel`` in the torch ops) turns the in-kernel q/k normalization on;
    ``qk_l2norm_eps`` is the epsilon that normalization adds, and ``None`` means the default.

    The message is returned, not raised, because the graph analyzer reports it in ``LaGraphFacts.invalid``.  The torch
    ops call this same function and raise the message as a ``ValueError``."""
    if eps is None:
        return None
    if isinstance(eps, bool) or not isinstance(eps, numbers.Real):
        return f"qk_l2norm_eps must be a real number, got {type(eps).__name__}"
    eps = float(eps)
    # The value has to be usable in float32.  A NaN fails this comparison too.
    if not FP32_MIN_NORMAL <= eps <= FP32_MAX:
        return f"qk_l2norm_eps must be a finite, positive, normal float32 value, got {eps!r}"
    # With the normalization off the epsilon is never used, so a custom value is an error rather than ignored.  The
    # default value is accepted: it is the same as not setting the epsilon.
    if eps != DEFAULT_QK_L2NORM_EPS and not use_qk_l2norm:
        return f"qk_l2norm_eps={eps!r} requires the in-kernel q/k normalization (use_qk_l2norm, or use_qk_l2norm_in_kernel in the torch ops)"
    return None


# node type -> (op family, is_bwd)
LA_NODE_OPS = {
    cudnn.NodeType.GDN: ("GDN", False),
    cudnn.NodeType.GDN_BWD: ("GDN", True),
    cudnn.NodeType.GDN_SUMMARY: ("GDN_SUMMARY", False),
    cudnn.NodeType.GDN_SUMMARY_BWD: ("GDN_SUMMARY", True),
    cudnn.NodeType.KDA: ("KDA", False),
    cudnn.NodeType.KDA_BWD: ("KDA", True),
    cudnn.NodeType.KDA_SUMMARY: ("KDA_SUMMARY", False),
    cudnn.NodeType.KDA_SUMMARY_BWD: ("KDA_SUMMARY", True),
    cudnn.NodeType.GDN2: ("GDN2", False),
    cudnn.NodeType.GDN2_BWD: ("GDN2", True),
    cudnn.NodeType.GDN2_SUMMARY: ("GDN2_SUMMARY", False),
    cudnn.NodeType.GDN2_SUMMARY_BWD: ("GDN2_SUMMARY", True),
    cudnn.NodeType.GDP: ("GDP", False),
    cudnn.NodeType.GDP_BWD: ("GDP", True),
    cudnn.NodeType.GDP_SUMMARY: ("GDP_SUMMARY", False),
    cudnn.NodeType.GDP_SUMMARY_BWD: ("GDP_SUMMARY", True),
    cudnn.NodeType.MAMBA2: ("MAMBA2", False),
    cudnn.NodeType.MAMBA2_BWD: ("MAMBA2", True),
    cudnn.NodeType.MAMBA2_SUMMARY: ("MAMBA2_SUMMARY", False),
    cudnn.NodeType.MAMBA2_SUMMARY_BWD: ("MAMBA2_SUMMARY", True),
}


@dataclass(frozen=True)
class LaGraphFacts:
    """What a single-LA graph asks for. Pure description with no support
    judgment; head-dim limits, dtype sets, and feature coverage are per-engine
    knowledge, matched in each engine's ``check_support``. ``invalid`` is the
    one exception, a graph-consistency error (malformed regardless of which
    kernel would run, a missing required port, ``d_initial_state`` without
    ``initial_state``, a_log/dt_bias without safe_gate, d_a_log/d_dt_bias
    without their parameter); when set,
    every engine is ineligible."""

    invalid: Optional[str] = None

    op: str = ""  # "GDN" | "KDA" | "GDN2" | "GDP" | "MAMBA2" | the family + "_SUMMARY"
    is_bwd: bool = False

    # geometry (THD; zeros when the port ranks are not declared)
    thd_layout: bool = True
    h_q: int = 0
    h_k: int = 0
    h_v: int = 0
    h_o: int = 0
    d_qk: int = 0
    d_v: int = 0
    total_t: int = 0
    n_seq: int = 0
    state_checkpoint_rows: int = 0  # rows declared on the checkpoint port (0 = absent or undeclared)
    gates_at_ho: bool = True  # Gate/Beta(/W) carry HO = max(h_q, h_v) heads
    gate_channels: int = 0  # g's channel dim (0 = scalar per-head gate or undeclared)

    # dtypes (cudnn.data_type vocabulary; None = unset/inferred)
    io_dtype: Any = None  # Q's dtype
    uniform_io: bool = True
    g_dtype: Any = None
    beta_dtype: Any = None
    w_dtype: Any = None
    cu_dtype: Any = None
    a_log_dtype: Any = None
    a_dtype: Any = None
    dt_bias_dtype: Any = None
    do_dtype: Any = None
    state_checkpoints_dtype: Any = None
    state_checkpoints_out_dtype: Any = None
    d_final_state_dtype: Any = None
    state_dtype: Any = None
    final_state_dtype: Any = None
    state_pair_match: bool = True
    o_dtype: Any = None
    dq_dtype: Any = None
    dk_dtype: Any = None
    dv_dtype: Any = None
    dg_dtype: Any = None
    dbeta_dtype: Any = None
    dw_dtype: Any = None
    d_initial_state_dtype: Any = None
    d_a_log_dtype: Any = None
    da_dtype: Any = None
    d_dt_bias_dtype: Any = None

    # ports present / requested
    has_initial_state: bool = False
    has_state_indices: bool = False
    state_indices_dtype: Any = None
    has_a_log: bool = False
    has_dt_bias: bool = False
    wants_d_initial_state: bool = False
    wants_state_checkpoints: bool = False
    wants_transition: bool = False
    has_composed_summaries: bool = False
    has_composed_state: bool = False
    output_context: bool = False  # a summary leaves its intermediates in the context buffer for the apply of the same tokens, a forward for the backward
    input_context: bool = False  # an apply reads them back from it
    context_from_forward: bool = False  # a backward's context was left by the forward, not by the backward summary
    composed_state_port_dtype: Any = None
    composed_rows: int = 0  # the rank count P' of the bound summaries
    composed_state_dtype: Any = None
    composed_transition_dtype: Any = None

    # attributes
    scale: Optional[float] = None
    use_qk_l2norm: bool = False
    qk_l2norm_eps: float = DEFAULT_QK_L2NORM_EPS  # additive epsilon of the in-kernel q/k normalization (GDP sets it)
    safe_gate: bool = False
    gate_domain: str = "log"
    use_beta_sigmoid: bool = False
    allow_neg_eigval: bool = False
    beta_guard: bool = False
    gate_lower_bound: Optional[float] = None
    checkpoint_every_n_tokens: int = 0
    checkpoint_after_block: bool = False  # rows hold the state after each block (aligned end included) instead of before it
    batch_invariant: bool = False
    call_invariant: bool = False  # a token's bytes do not depend on the call around it (GDP sets it)
    has_open_chunk: bool = False  # the open_chunk operand: the pool rows are slots (GDP)
    has_positions: bool = False  # the positions operand of the slots, or of a span call (GDP)
    has_open_piece: bool = False  # the open_piece operand of a span call (GDP)
    has_num_accepted_tokens: bool = False  # the accepted counts of a window call on the slots (GDP)
    num_accepted_tokens_dtype: Optional[object] = None
    slot_ports: tuple = ()  # (port, dtype, dims) of open_chunk, positions, num_accepted_tokens and the state pool, as declared
    has_train_states: bool = False  # the train_states operand: the block-start state series of a stateless call (GDP)
    train_states_dtype: Optional[object] = None
    overwrite_initial_state: bool = False
    num_householder: int = 1

    # Mamba-2 (the gate is dt; the decay rate ``a`` (A) is a required port; D skip and z gate are optional fusions)
    has_d: bool = False
    d_per_channel: bool = False
    d_dtype: Any = None
    has_z: bool = False
    z_dtype: Any = None
    wants_pre_gate: bool = False
    o_pre_dtype: Any = None
    dd_dtype: Any = None
    dz_dtype: Any = None
    dt_softplus: bool = True
    dt_min: float = 0.0
    dt_max: float = float("inf")


def analyze(graph: "cudnn.pygraph") -> Optional[LaGraphFacts]:
    """Facts for a single-LA graph, or None if the graph is anything else.

    Pure; attaching and caching is the graph's job (create_execution_plans
    -> _attach_facts). This is the callable the LA families name in their
    manifest ``analyzer`` entries."""
    nodes = list(graph.nodes)
    if len(nodes) != 1:
        return None
    node = nodes[0]
    kind = LA_NODE_OPS.get(node.node_type)
    if kind is None:
        return None
    op, is_bwd = kind
    is_summary = op.endswith("_SUMMARY")
    ins, outs, params = node.inputs, node.outputs, node.params

    is_mamba2 = op in ("MAMBA2", "MAMBA2_SUMMARY")
    strength = "a" if is_mamba2 else "beta"
    if is_summary:
        required_in = ["q", "k", "g", strength, "cu_seqlens"] if is_bwd else ["k", "v", "g", strength, "cu_seqlens"]
    else:
        required_in = ["q", "k", "v", "g", strength, "cu_seqlens"]
    if op == "GDN2" or (op == "GDN2_SUMMARY" and not is_bwd):
        required_in.append("w")
    if is_bwd:
        required_in.append("dO")
    if is_summary:
        required_out = ["d_initial_state"] if is_bwd else ["final_state"]
    else:
        bwd_out = ["dQ", "dK", "dV", "dG", "dA"] if is_mamba2 else ["dQ", "dK", "dV", "dG", "dBeta"] + (["dW"] if op == "GDN2" else [])
        required_out = bwd_out if is_bwd else ["O"]

    # Mamba-2's decay is the safe-gate transform on A itself and the write strength is the softplus itself
    safe_gate = True if is_mamba2 else bool(params.get("safe_gate", False))
    parameter_gradients = (("dA", "a"), ("d_dt_bias", "dt_bias")) if is_mamba2 else (("d_a_log", "a_log"), ("d_dt_bias", "dt_bias"))
    gate_domain = params.get("gate_domain") or "log"
    checkpoint = int(params.get("checkpoint_every_n_tokens", 0) or 0)
    checkpoint_after_block = bool(params.get("checkpoint_after_block", False))
    num_householder = params.get("num_householder", 1)
    num_householder = 1 if num_householder is None else int(num_householder)
    batch_invariant = bool(params.get("batch_invariant", False))
    overwrite_initial_state = bool(params.get("overwrite_initial_state", False))
    # The sub-token families (GDP) take k / v / beta either expanded ([T*n, H, D] / [T*n, HO]) or token-major
    # ([T, n, H, D] / [T, n, HO] with any token stride); every other family keeps the rank-3 / rank-2 forms.
    sub_token = op in ("GDP", "GDP_SUMMARY")
    composed_state_port, composed_transition_port = (
        ("following_state_grad", "following_transition") if is_bwd else ("preceding_state_update", "preceding_transition")
    )
    composed_folds_into = "d_final_state" if is_bwd else "initial_state"  # the caller's own table, optional beside the summaries
    composed_state, composed_transition = ins.get(composed_state_port), ins.get(composed_transition_port)
    composed = composed_state is not None or composed_transition is not None
    composed_out = outs.get("composed_initial_state") if not is_bwd else ins.get("composed_initial_state")
    output_context = bool(params.get("output_context", False))
    input_context = bool(params.get("input_context", False))
    context_from_forward = bool(params.get("context_from_forward", False))
    cu_dim = ins["cu_seqlens"].dim if ins.get("cu_seqlens") is not None else None
    eps_error = qk_l2norm_eps_error(params.get("qk_l2norm_eps"), bool(params.get("use_qk_l2norm", False)))

    invalid = None
    missing_in = [p for p in required_in if p not in ins]
    missing_out = [p for p in required_out if p not in outs]
    if missing_in:
        invalid = f"{node.node_type.name} node '{node.name}' is missing input(s) {missing_in}"
    elif missing_out:
        invalid = f"{node.node_type.name} node '{node.name}' is missing output(s) {missing_out}"
    elif composed and (composed_state is None or composed_transition is None):
        invalid = f"{composed_state_port} and {composed_transition_port} are bound together"
    elif composed and not is_bwd and composed_out is None:
        invalid = f"{composed_state_port} needs the one-row composed_initial_state output (the fold's result)"
    elif not composed and not is_bwd and "composed_initial_state" in outs:
        invalid = f"composed_initial_state requires {composed_state_port} and {composed_transition_port}"
    elif not is_bwd and composed and composed_out.dim and composed_state.dim and list(composed_out.dim) != [1] + list(composed_state.dim[1:]):
        invalid = f"composed_initial_state must be one state row [1, ...] shaped like one {composed_state_port} row {list(composed_state.dim[1:])}; got {list(composed_out.dim)}"
    elif is_bwd and composed_out is not None and composed_out.dim and (len(composed_out.dim) != (4 if not is_mamba2 else 4) or int(composed_out.dim[0]) != 1):
        invalid = f"composed_initial_state (the forward's one-row composed state) must be [1, ...]; got {list(composed_out.dim)}"
    elif is_bwd and composed_out is not None and "state_indices" in ins:
        invalid = "composed_initial_state cannot combine with state_indices"
    elif composed and ("state_indices" in ins or overwrite_initial_state):
        invalid = f"{composed_state_port} cannot combine with state_indices or overwrite_initial_state"
    elif composed and composed_state.dim and composed_transition.dim and int(composed_state.dim[0]) != int(composed_transition.dim[0]):
        invalid = f"{composed_state_port} and {composed_transition_port} must carry the same rank count; got {list(composed_state.dim)} and {list(composed_transition.dim)}"
    elif (
        composed
        and composed_folds_into in ins
        and composed_state.dim
        and ins[composed_folds_into].dim
        and list(composed_state.dim[1:]) != list(ins[composed_folds_into].dim[1:])
    ):
        invalid = f"{composed_state_port} rows must be shaped like one {composed_folds_into} row {list(ins[composed_folds_into].dim[1:])}; got {list(composed_state.dim)}"
    elif (
        composed
        and composed_transition.dim
        and composed_state.dim
        and list(composed_transition.dim[1:])
        != ([int(composed_state.dim[1])] if is_mamba2 else [int(composed_state.dim[1]), int(composed_state.dim[3]), int(composed_state.dim[3])])
    ):
        invalid = f"{composed_transition_port} must be [P, H] (Mamba-2) or [P, HO, K, K]; got {list(composed_transition.dim)}"
    elif not is_summary and "d_initial_state" in outs and "initial_state" not in ins:
        invalid = "d_initial_state requires initial_state"
    elif "state_indices" in ins and "initial_state" not in ins:
        invalid = "state_indices selects rows of the initial_state pool, so it requires initial_state"
    elif "state_indices" in ins and is_bwd:
        invalid = "state_indices is a forward-only pool addressing mode"
    elif (
        "state_indices" in ins
        and ins["state_indices"].dim
        and ins["cu_seqlens"].dim
        and (len(ins["state_indices"].dim) != 1 or int(ins["state_indices"].dim[0]) != int(ins["cu_seqlens"].dim[0]) - 1)
    ):
        invalid = f"state_indices must be [num_seqs] = [{int(ins['cu_seqlens'].dim[0]) - 1}], one pool slot per sequence; got {list(ins['state_indices'].dim)}"
    elif not safe_gate and ("a_log" in ins or "dt_bias" in ins):
        invalid = "a_log/dt_bias require safe_gate=True"
    elif gate_domain not in ("log", "linear"):
        invalid = f"gate_domain must be 'log' or 'linear', got {gate_domain!r}"
    elif gate_domain == "linear" and safe_gate:
        invalid = "gate_domain='linear' cannot combine with safe_gate=True (the safe-gate transform takes raw logits)"
    elif any(d in outs for d, _ in parameter_gradients) and not is_bwd:
        invalid = f"{'/'.join(d for d, _ in parameter_gradients)} are outputs of a bwd node"
    elif is_bwd and not is_summary and any((d in outs) != (p in ins) for d, p in parameter_gradients):
        invalid = " and ".join(f"{d} is present iff {p} is" for d, p in parameter_gradients)
    elif is_bwd and any(list(outs[d].dim or []) != list(ins[p].dim or []) for d, p in parameter_gradients if d in outs):
        invalid = "parameter gradient dims must match their parameters: " + ", ".join(f"{d}/{p}" for d, p in parameter_gradients)
    elif params.get("gate_lower_bound") is not None and not safe_gate:
        invalid = "gate_lower_bound requires safe_gate=True"
    elif checkpoint < 0:
        invalid = "checkpoint_every_n_tokens must be non-negative"
    elif checkpoint_after_block and checkpoint == 0:
        invalid = "checkpoint_after_block requires checkpoint_every_n_tokens > 0"
    elif not is_bwd and not is_summary and checkpoint > 0 and "state_checkpoints" not in outs:
        invalid = "checkpoint_every_n_tokens > 0 requires the state_checkpoints output"
    elif not is_bwd and not is_summary and checkpoint == 0 and "state_checkpoints" in outs:
        invalid = "state_checkpoints output requires checkpoint_every_n_tokens > 0"
    elif is_bwd and not is_summary and checkpoint > 0 and "state_checkpoints" not in ins:
        invalid = "checkpoint_every_n_tokens > 0 on a bwd node requires the state_checkpoints input"
    elif output_context and is_bwd and not bool(params.get("output_transition", False)):
        invalid = "output_context requires output_transition"
    elif output_context and is_bwd and cu_dim and int(cu_dim[0]) != 2:
        invalid = "output_context covers one local sequence"
    elif input_context and not is_bwd and not bool(params.get("use_qk_l2norm", False)):
        invalid = "a forward's context holds the normalized k rows, so input_context requires use_qk_l2norm"
    elif eps_error is not None:
        invalid = eps_error
    elif output_context and input_context:
        invalid = "a forward reads its summary's context or leaves one for the backward, not both"
    elif context_from_forward and not input_context:
        invalid = "context_from_forward names the context a backward reads, so it requires input_context"
    elif overwrite_initial_state and not is_bwd and not ("initial_state" in ins and "final_state" in outs):
        invalid = "overwrite_initial_state requires the initial_state input and the final_state output (one buffer may serve both)"
    elif overwrite_initial_state and is_bwd and not ("d_final_state" in ins and "d_initial_state" in outs):
        invalid = "overwrite_initial_state on a bwd node requires the d_final_state input and the d_initial_state output (one buffer may serve both)"
    elif bool(params.get("allow_neg_eigval", False)) and not bool(params.get("use_beta_sigmoid", False)):
        invalid = "allow_neg_eigval requires use_beta_sigmoid=True (the 2x rides on the fused sigmoid)"
    elif num_householder < 1:
        invalid = "num_householder must be a positive integer"
    elif is_mamba2 and "beta" in ins:
        invalid = "MAMBA2 has no beta port (the write strength is dt itself)"
    elif is_mamba2 and ins.get("d") is not None and ins["d"].dim and len(ins["d"].dim) not in (1, 2):
        invalid = "MAMBA2 d must be [HO] (per head) or [HO, V] (per channel)"
    elif is_mamba2 and "O_pre" in (outs if not is_bwd else ins) and "z" not in ins:
        invalid = "the pre-gate output O_pre exists only with the z gate"
    elif is_mamba2 and is_bwd and "z" in ins and "O_pre" not in ins:
        invalid = "the z-gate backward needs the forward's pre-gate output O_pre"
    elif is_mamba2 and not is_bwd and not is_summary and bool(params.get("output_pre_gate", False)) and "O_pre" not in outs:
        invalid = "output_pre_gate requires the O_pre output"
    elif is_mamba2 and float(params.get("dt_min", 0.0) or 0.0) > float(
        params.get("dt_max", float("inf")) if params.get("dt_max") is not None else float("inf")
    ):
        invalid = "dt_min must not exceed dt_max"
    elif (
        op == "GDP"
        and ins["q"].dim
        and not all(
            t is None
            or not t.dim
            or (
                (int(t.dim[0]) == int(ins["q"].dim[0]) and int(t.dim[1]) == num_householder)
                if len(t.dim) == r
                else int(t.dim[0]) == int(ins["q"].dim[0]) * num_householder
            )
            for t, r in ((ins["k"], 4), (ins["v"], 4), (ins["beta"], 3))
        )
    ):
        invalid = "GDP k/v/beta must carry q rows * num_householder expanded rows ([T*n, H, D] / [T*n, HO]) or be token-major ([T, n, H, D] / [T, n, HO])"
    elif op == "GDP" and ins["q"].dim and any(t is not None and t.dim and int(t.dim[0]) != int(ins["q"].dim[0]) for t in (ins["g"], ins.get("dO"))):
        invalid = "GDP g and dO rows must equal q rows (real tokens)"
    elif (
        op == "GDP_SUMMARY"
        and ins["g"].dim
        and not all(
            t is None
            or not t.dim
            or (
                (int(t.dim[0]) == int(ins["g"].dim[0]) and int(t.dim[1]) == num_householder)
                if len(t.dim) == r
                else int(t.dim[0]) == int(ins["g"].dim[0]) * num_householder
            )
            for t, r in ((ins["k"], 4), (ins.get("v"), 4), (ins["beta"], 3))
        )
    ):
        invalid = (
            "GDP_SUMMARY k/v/beta must carry g rows * num_householder expanded rows ([T*n, H, D] / [T*n, HO]) or be token-major ([T, n, H, D] / [T, n, HO])"
        )
    elif op == "GDP_SUMMARY" and is_bwd and ins["g"].dim and any(t.dim and int(t.dim[0]) != int(ins["g"].dim[0]) for t in (ins["q"], ins["dO"])):
        invalid = "GDP_SUMMARY q and dO rows must equal g rows (real tokens)"
    if invalid is not None:
        return LaGraphFacts(invalid=invalid, op=op, is_bwd=is_bwd)

    in_dt = {name: t.get_data_type() for name, t in ins.items()}
    out_dt = {name: t.get_data_type() for name, t in outs.items()}
    q, k, v = ins.get("q"), ins["k"], ins.get("v")

    if is_summary and is_bwd:
        g, do = ins["g"], ins["dO"]
        thd_layout = all(t.dim and len(t.dim) == 3 for t in (q, do)) and bool(k.dim) and (len(k.dim) == 3 or (sub_token and len(k.dim) == 4))
        if thd_layout:
            _, h_q, d_qk = (int(d) for d in q.dim)
            h_k = int(k.dim[-2])
            h_do, d_v = int(do.dim[1]), int(do.dim[2])
            # KDA summaries have no V input. When Hk differs from Hq the contract fixes Hv = Hk.
            # Otherwise Hv = Hout is a compatible representative for the shared head-count checks.
            h_v = h_k if op == "KDA_SUMMARY" and h_k != h_q else h_do
        else:
            h_q = h_k = h_v = d_qk = d_v = 0
        h_o = int(g.dim[1]) if g.dim and len(g.dim) > 1 else max(h_q, h_v)
        if op == "KDA_SUMMARY" and thd_layout:
            if min(h_q, h_k, h_v) <= 0 or h_do != h_o or h_do != max(h_q, h_v):
                return LaGraphFacts(invalid="KDA_SUMMARY_BWD requires dO and gates at Hout = max(Hq, Hv), with Hk equal to Hq or Hv", op=op, is_bwd=True)
        total_t = int(g.dim[0]) if g.dim else 0
    elif is_summary:
        g = ins["g"]
        thd_layout = (
            bool(k.dim) and (len(k.dim) == 3 or (sub_token and len(k.dim) == 4)) and bool(v.dim) and (len(v.dim) == 3 or (sub_token and len(v.dim) == 4))
        )
        if thd_layout:
            h_k, d_qk = int(k.dim[-2]), int(k.dim[-1])
            h_v, d_v = int(v.dim[-2]), int(v.dim[-1])
        else:
            h_k = h_v = d_qk = d_v = 0
        h_q = h_k
        h_o = int(g.dim[1]) if g.dim and len(g.dim) > 1 else max(h_q, h_v)
        total_t = int(g.dim[0]) if g.dim else 0
    else:
        thd_layout = (
            bool(q.dim)
            and len(q.dim) == 3
            and bool(k.dim)
            and (len(k.dim) == 3 or (sub_token and len(k.dim) == 4))
            and bool(v.dim)
            and (len(v.dim) == 3 or (sub_token and len(v.dim) == 4))
        )
        if thd_layout:
            _, h_q, d_qk = (int(d) for d in q.dim)
            h_k, h_v, d_v = int(k.dim[-2]), int(v.dim[-2]), int(v.dim[-1])
        else:
            h_q = h_k = h_v = d_qk = d_v = 0
        h_o = max(h_q, h_v)
        total_t = int(q.dim[0]) if thd_layout else 0
    cu = ins["cu_seqlens"]
    n_seq = int(cu.dim[0]) - 1 if cu.dim else 0
    checkpoint_port = ins.get("state_checkpoints")
    if checkpoint_port is None:
        checkpoint_port = outs.get("state_checkpoints")
    state_checkpoint_rows = int(checkpoint_port.dim[0]) if checkpoint_port is not None and checkpoint_port.dim else 0
    gates_at_ho = all(
        t is None or not t.dim or (len(t.dim) > 1 and int(t.dim[-1] if (name == "beta" and sub_token and len(t.dim) == 3) else t.dim[1]) == h_o)
        for name, t in (("g", ins["g"]), ("beta", ins.get("beta")), ("w", ins.get("w")))
    )
    gate_channels = int(ins["g"].dim[2]) if ins["g"].dim and len(ins["g"].dim) == 3 else 0
    if is_summary:
        io_dtypes = ({in_dt["q"], in_dt["k"]} if is_bwd else {in_dt["k"], in_dt["v"]}) - {None}
    else:
        io_dtypes = {in_dt["q"], in_dt["k"], in_dt["v"]} - {None}
    state_dtypes = {in_dt.get("initial_state"), out_dt.get("final_state")} - {None}
    scale = params.get("scale")

    return LaGraphFacts(
        op=op,
        is_bwd=is_bwd,
        thd_layout=thd_layout,
        h_q=h_q,
        h_k=h_k,
        h_v=h_v,
        h_o=h_o,
        d_qk=d_qk,
        d_v=d_v,
        total_t=total_t,
        n_seq=n_seq,
        state_checkpoint_rows=state_checkpoint_rows,
        gates_at_ho=gates_at_ho,
        gate_channels=gate_channels,
        io_dtype=in_dt["k"] if is_summary else in_dt["q"],
        uniform_io=len(io_dtypes) <= 1,
        g_dtype=in_dt["g"],
        beta_dtype=in_dt.get("beta"),
        w_dtype=in_dt.get("w"),
        cu_dtype=in_dt["cu_seqlens"],
        a_log_dtype=in_dt.get("a_log"),
        a_dtype=in_dt.get("a"),
        dt_bias_dtype=in_dt.get("dt_bias"),
        do_dtype=in_dt.get("dO"),
        state_checkpoints_dtype=in_dt.get("state_checkpoints"),
        state_checkpoints_out_dtype=out_dt.get("state_checkpoints"),
        d_final_state_dtype=in_dt.get("d_final_state"),
        state_dtype=in_dt.get("initial_state"),
        final_state_dtype=out_dt.get("final_state"),
        state_pair_match=len(state_dtypes) <= 1,
        o_dtype=out_dt.get("O"),
        dq_dtype=out_dt.get("dQ"),
        dk_dtype=out_dt.get("dK"),
        dv_dtype=out_dt.get("dV"),
        dg_dtype=out_dt.get("dG"),
        dbeta_dtype=out_dt.get("dBeta"),
        dw_dtype=out_dt.get("dW"),
        d_initial_state_dtype=out_dt.get("d_initial_state"),
        d_a_log_dtype=out_dt.get("d_a_log"),
        da_dtype=out_dt.get("dA"),
        d_dt_bias_dtype=out_dt.get("d_dt_bias"),
        has_initial_state="initial_state" in ins,
        has_state_indices="state_indices" in ins,
        state_indices_dtype=in_dt.get("state_indices"),
        has_a_log="a_log" in ins,
        has_dt_bias="dt_bias" in ins,
        wants_d_initial_state="d_initial_state" in outs,
        wants_state_checkpoints="state_checkpoints" in outs,
        wants_transition="transition" in outs,
        has_composed_summaries=composed,
        has_composed_state=composed_out is not None,
        output_context=output_context,
        input_context=input_context,
        context_from_forward=context_from_forward,
        composed_state_port_dtype=(in_dt if is_bwd else out_dt).get("composed_initial_state"),
        composed_rows=int(composed_state.dim[0]) if composed and composed_state.dim else 0,
        composed_state_dtype=in_dt.get(composed_state_port),
        composed_transition_dtype=in_dt.get(composed_transition_port),
        scale=float(scale) if scale is not None else None,
        use_qk_l2norm=bool(params.get("use_qk_l2norm", False)),
        qk_l2norm_eps=qk_l2norm_eps(params),
        safe_gate=safe_gate,
        gate_domain=gate_domain,
        use_beta_sigmoid=bool(params.get("use_beta_sigmoid", False)),
        allow_neg_eigval=bool(params.get("allow_neg_eigval", False)),
        beta_guard=bool(params.get("beta_guard", False)),
        gate_lower_bound=float(params["gate_lower_bound"]) if params.get("gate_lower_bound") is not None else None,
        checkpoint_every_n_tokens=checkpoint,
        checkpoint_after_block=checkpoint_after_block,
        batch_invariant=batch_invariant,
        call_invariant=bool(params.get("call_invariant", False)),
        has_open_chunk="open_chunk" in ins,
        has_positions="positions" in ins,
        has_open_piece="open_piece" in ins,
        has_num_accepted_tokens="num_accepted_tokens" in ins,
        num_accepted_tokens_dtype=in_dt.get("num_accepted_tokens"),
        slot_ports=tuple(
            (port, in_dt.get(port), tuple(int(d) for d in ins[port].dim or ()))
            for port in ("open_chunk", "positions", "num_accepted_tokens", "initial_state", "state_indices")
            if port in ins
        ),
        has_train_states="train_states" in ins,
        train_states_dtype=in_dt.get("train_states"),
        overwrite_initial_state=overwrite_initial_state,
        num_householder=num_householder,
        has_d="d" in ins,
        d_per_channel=bool(ins["d"].dim and len(ins["d"].dim) == 2) if "d" in ins else False,
        d_dtype=in_dt.get("d"),
        has_z="z" in ins,
        z_dtype=in_dt.get("z"),
        wants_pre_gate="O_pre" in outs,
        o_pre_dtype=out_dt.get("O_pre"),
        dd_dtype=out_dt.get("dD"),
        dz_dtype=out_dt.get("dZ"),
        dt_softplus=bool(params.get("dt_softplus", True) if params.get("dt_softplus") is not None else True),
        dt_min=float(params.get("dt_min", 0.0) or 0.0),
        dt_max=float(params.get("dt_max")) if params.get("dt_max") is not None else float("inf"),
    )
