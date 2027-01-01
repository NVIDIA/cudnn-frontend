# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
PyTorch custom operator for Gated DeltaProduct (GDP) linear attention: ``num_householder`` beta-gated Householder updates
per token with one scalar decay per token, run as the GDN recurrence on an expanded sub-token timeline (gate on sub-token
0, readout on sub-token ``n - 1``).  k/v/beta arrive expanded at ``total_tokens * n`` rows or token-major
(``[total_tokens, n, ...]`` with any token stride, a joint projection's column slices as they are); q/g and O/dQ/dG live at
real tokens.  A thin adapter over cached single-node ``GDP`` / ``GDP_BWD`` pygraphs served by ``GdpFrostEngine``
(``GdpStepFrostEngine`` under ``call_invariant``).
"""

import math
import threading
from typing import Dict, Optional, Tuple

import torch
import cudnn
from cudnn.cpp_launcher import cpp_launched

from ..frost.common.gdp_slot import forward_operand_refusal, span_checked
from ..graph_analyzer import DEFAULT_QK_L2NORM_EPS, qk_l2norm_eps_error
from .common import (
    check_composed_state,
    check_composed_summaries,
    check_context,
    eager_backward,
    eager_dispatch,
    execute_graph,
    make_execution_resources,
    make_summary_cache_key,
    select_plan,
    summary_backward,
    summary_dispatch,
    summary_setup_context,
    torch_dtype_to_cudnn,
)
from .gdp_open_chunk import OPEN_PIECE_ROWS, check_accepted, check_open_chunk, check_span, device_positions, open_chunk_size
from .gdp_open_chunk import span_positions, window_limit
from .gdp_train_states import OPERAND_NAMES, check_train_states, refuse_train_states_flags, train_state_rows, train_state_slots

# ---------------------------------------------------------------------------
# Module-level state
# ---------------------------------------------------------------------------


CHECKPOINT_CHUNK = 64

fprop_cache: Dict[tuple, tuple] = {}
bprop_cache: Dict[tuple, tuple] = {}
summary_cache: Dict[tuple, tuple] = {}


def check_dtype(name, t, want) -> None:
    wants = want if isinstance(want, tuple) else (want,)
    if t.dtype not in wants:
        names = " or ".join(str(w) for w in wants)
        raise TypeError(f"gated_delta_product: {name} must be {names} (kernel-native; callers convert), got {t.dtype}")


def check_qk_l2norm_eps(op_name, qk_l2norm_eps, use_qk_l2norm_in_kernel) -> float:
    """Validate ``qk_l2norm_eps`` for the op ``op_name`` and return the epsilon the kernel will use (the default for
    ``None``).  Raises ``ValueError`` for a value that is not usable in float32, and for a custom value while
    ``use_qk_l2norm_in_kernel`` is off.  The rule itself is the graph analyzer's ``qk_l2norm_eps_error``."""
    error = qk_l2norm_eps_error(qk_l2norm_eps, bool(use_qk_l2norm_in_kernel))
    if error is not None:
        raise ValueError(f"{op_name}: {error}")
    return DEFAULT_QK_L2NORM_EPS if qk_l2norm_eps is None else float(qk_l2norm_eps)


def make_fprop_cache_key(
    total,
    N,
    H,
    HK,
    HV,
    K,
    V,
    num_householder,
    io_dtype,
    g_dtype,
    beta_dtype,
    state_dtype,
    k_shape,
    v_shape,
    cu_dtype,
    scale,
    output_final_state,
    use_qk_l2norm,
    batch_invariant,
    use_beta_sigmoid,
    allow_neg_eigval,
    safe_gate,
    gate_domain,
    a_log_dtype,
    dt_bias_dtype,
    checkpoint,
    checkpoint_dtype,
    device,
    plan_name,
    overwrite_initial_state,
    state_pool_rows=None,
    beta_shape=None,
    composed_rows=None,
    checkpoint_after_block=False,
    state_indices_dtype=None,
    qk_l2norm_eps=DEFAULT_QK_L2NORM_EPS,
    call_invariant=False,
    open_chunk_shape=None,
    positions_dtype=None,
    open_piece=False,
    train_states_rows=None,
    window=False,
):
    return (
        "gdp_fprop",
        total,
        N,
        H,
        HK,
        HV,
        K,
        V,
        num_householder,
        io_dtype,
        g_dtype,
        beta_dtype,
        state_dtype,
        k_shape,
        v_shape,
        cu_dtype,
        float(scale),
        bool(output_final_state),
        bool(use_qk_l2norm),
        bool(batch_invariant),
        bool(use_beta_sigmoid),
        bool(allow_neg_eigval),
        bool(safe_gate),
        str(gate_domain),
        a_log_dtype,
        dt_bias_dtype,
        checkpoint,
        checkpoint_dtype,
        device,
        plan_name,
        bool(overwrite_initial_state),
        state_pool_rows,
        beta_shape,
        composed_rows,
        bool(checkpoint_after_block),
        state_indices_dtype,
        float(qk_l2norm_eps),
        bool(call_invariant),
        open_chunk_shape,
        positions_dtype,
        bool(open_piece),
        train_states_rows,
        bool(window),
    )


def make_bprop_cache_key(
    total,
    N,
    H,
    HK,
    HV,
    K,
    V,
    num_householder,
    io_dtype,
    do_dtype,
    g_dtype,
    beta_dtype,
    state_dtype,
    dstate_in_dtype,
    k_shape,
    v_shape,
    cu_dtype,
    checkpoint_rows,
    checkpoint_dtype,
    checkpoint_every_n_tokens,
    scale,
    use_qk_l2norm,
    batch_invariant,
    use_beta_sigmoid,
    allow_neg_eigval,
    safe_gate,
    gate_domain,
    a_log_dtype,
    dt_bias_dtype,
    device,
    plan_name,
    beta_shape=None,
    composed_rows=None,
    checkpoint_after_block=False,
    qk_l2norm_eps=DEFAULT_QK_L2NORM_EPS,
    call_invariant=False,
):
    return (
        "gdp_bprop",
        total,
        N,
        H,
        HK,
        HV,
        K,
        V,
        num_householder,
        io_dtype,
        do_dtype,
        g_dtype,
        beta_dtype,
        state_dtype,
        dstate_in_dtype,
        k_shape,
        v_shape,
        cu_dtype,
        checkpoint_rows,
        checkpoint_dtype,
        int(checkpoint_every_n_tokens),
        float(scale),
        bool(use_qk_l2norm),
        bool(batch_invariant),
        bool(use_beta_sigmoid),
        bool(allow_neg_eigval),
        bool(safe_gate),
        str(gate_domain),
        a_log_dtype,
        dt_bias_dtype,
        device,
        plan_name,
        beta_shape,
        composed_rows,
        bool(checkpoint_after_block),
        float(qk_l2norm_eps),
        bool(call_invariant),
    )


def check_gdp_rows(op_name, total, num_householder, k, v, beta, g, dO=None) -> None:
    """The two timelines: g / dO carry the ``total`` real tokens; k / v / beta carry ``total * num_householder`` rows,
    either expanded (``[T*n, H, D]`` / ``[T*n, HO]``) or token-major (``[T, n, H, D]`` / ``[T, n, HO]``, any token stride)."""
    expanded = total * num_householder
    for name, t, want in (("g", g, total), ("dO", dO, total)):
        if t is not None and t.shape[0] != want:
            raise ValueError(f"{op_name}: {name} must carry {want} rows (q rows), got {t.shape[0]}")
    for name, t, expanded_rank in (("k", k, 3), ("v", v, 3), ("beta", beta, 2)):
        if t is None:
            continue
        if t.dim() == expanded_rank:
            if t.shape[0] != expanded:
                raise ValueError(f"{op_name}: {name} must carry {expanded} rows (q rows * num_householder), got {t.shape[0]}")
        elif t.dim() == expanded_rank + 1:
            if t.shape[0] != total or t.shape[1] != num_householder:
                raise ValueError(f"{op_name}: token-major {name} must be [{total}, {num_householder}, ...] (q rows, num_householder), got {tuple(t.shape)}")
        else:
            raise ValueError(f"{op_name}: {name} must be rank {expanded_rank} (expanded rows) or rank {expanded_rank + 1} (token-major), got rank {t.dim()}")


KIND_NAMES = {
    torch.bfloat16: "BFLOAT16",
    torch.float16: "HALF",
    torch.float32: "FLOAT",
    torch.int32: "INT32",
    torch.int64: "INT64",
    torch.float8_e4m3fn: "FP8_E4M3",
    torch.float8_e5m2: "FP8_E5M2",
}


HELD_OPERANDS = set()  # element types and extents the rule passed: a repeated call pays one lookup


def check_declared_extents(steps, q, k, v, g, beta, cu_seqlens, a_log=None, dt_bias=None, initial_state=None, state_indices=None) -> None:
    """The forward graph declares every operand by q, v and ``cu_seqlens`` and the kernels index it by that declaration:
    the operands of a call are held to the rule a graph's declarations are held to (``forward_operand_refusal``), and
    one of another element type or extent is refused."""
    operands = (q, k, v, g, beta, cu_seqlens, a_log, dt_bias, initial_state, state_indices)
    seen = (steps, *[t is not None and (t.dtype, t.shape) for t in operands])
    if seen in HELD_OPERANDS:
        return
    names = ("q", "k", "v", "g", "beta", "cu_seqlens", "a_log", "dt_bias", "initial_state", "state_indices")
    ports = {name: (KIND_NAMES.get(t.dtype, t.dtype), t.shape) for name, t in zip(names, operands) if t is not None}
    refusal = forward_operand_refusal(ports, steps)
    if refusal:
        raise refusal[0](f"gated_delta_product: {refusal[1]}")
    if len(HELD_OPERANDS) >= 4096:
        HELD_OPERANDS.clear()
    HELD_OPERANDS.add(seen)


def check_tma_strides(op_name, name, t) -> None:
    """The kernels fetch k / v through TMA: a stride-1 innermost dim, every other stride a multiple of 16 bytes and a
    16-byte aligned base (a joint projection's column slice satisfies this when its offset and width are multiples of 8
    elements)."""
    unit = 16 // t.element_size()
    strides = t.stride()
    if t.shape[-1] > 1 and strides[-1] != 1:
        raise ValueError(f"{op_name}: {name} needs a stride-1 innermost dim, got strides {tuple(strides)}")
    if any(size > 1 and stride % unit for size, stride in zip(t.shape[:-1], strides[:-1])) or t.data_ptr() % 16:
        raise ValueError(f"{op_name}: {name} needs 16-byte aligned outer strides and base, got strides {tuple(strides)} (elements of {t.element_size()} bytes)")


# ---------------------------------------------------------------------------
# Forward graph builder
# ---------------------------------------------------------------------------


def build_fprop_graph(
    total,
    N,
    H,
    HK,
    HV,
    K,
    V,
    num_householder,
    io_dtype,
    g_dtype,
    beta_dtype,
    state_dtype,
    cu_dtype,
    scale,
    output_final_state,
    use_qk_l2norm,
    batch_invariant,
    checkpoint,
    checkpoint_dtype,
    use_beta_sigmoid=False,
    allow_neg_eigval=False,
    safe_gate=False,
    gate_domain="log",
    a_log_dtype=None,
    dt_bias_dtype=None,
    overwrite_initial_state=False,
    state_indices_dtype=None,
    state_pool_rows=None,
    k_shape=None,
    v_shape=None,
    beta_shape=None,
    composed_rows=None,
    input_context=False,
    checkpoint_after_block=False,
    output_context=False,
    qk_l2norm_eps=DEFAULT_QK_L2NORM_EPS,
    call_invariant=False,
    open_chunk_shape=None,
    positions_dtype=None,
    open_piece=False,
    train_states_rows=None,
    window=False,
):
    graph = cudnn.pygraph()
    HO = max(H, HV)
    expanded = total * num_householder
    q_t = graph.tensor([total, H, K], data_type=io_dtype, name="q")
    k_t = graph.tensor(list(k_shape) if k_shape is not None else [expanded, HK, K], data_type=io_dtype, name="k")
    v_t = graph.tensor(list(v_shape) if v_shape is not None else [expanded, HV, V], data_type=io_dtype, name="v")
    g_t = graph.tensor([total, HO], data_type=g_dtype, name="g")
    beta_t = graph.tensor(list(beta_shape) if beta_shape is not None else [expanded, HO], data_type=beta_dtype, name="beta")
    cu_t = graph.tensor([N + 1], data_type=cu_dtype, name="cu_seqlens")
    state0_t = None
    if state_dtype is not None:
        state_rows = N if state_pool_rows is None else state_pool_rows
        state0_t = graph.tensor([state_rows, HO, V, K], data_type=state_dtype, name="initial_state")
    state_indices_t = None
    if state_indices_dtype is not None:
        state_indices_t = graph.tensor([N], data_type=state_indices_dtype, name="state_indices")
    pool_ports = {"state_indices": state_indices_t} if state_indices_t is not None else {}
    if open_chunk_shape is not None:
        pool_ports["open_chunk"] = graph.tensor(list(open_chunk_shape), data_type=cudnn.data_type.UINT8, name="open_chunk")
        pool_ports["positions"] = graph.tensor([N], data_type=positions_dtype, name="positions")
        if window:
            pool_ports["num_accepted_tokens"] = graph.tensor([N], data_type=cudnn.data_type.INT32, name="num_accepted_tokens")
    elif positions_dtype is not None:
        pool_ports["positions"] = graph.tensor([N], data_type=positions_dtype, name="positions")
    if open_piece:
        pool_ports["open_piece"] = graph.tensor([N, HO, OPEN_PIECE_ROWS, K], data_type=cudnn.data_type.FLOAT, name="open_piece")
    if train_states_rows is not None:
        pool_ports["train_states"] = graph.tensor([train_states_rows, HO, V, K], data_type=cudnn.data_type.FLOAT, name="train_states")
    composed_ports = {}
    if composed_rows is not None:
        composed_ports = dict(
            preceding_state_update=graph.tensor([composed_rows, HO, V, K], data_type=cudnn.data_type.FLOAT, name="preceding_state_update"),
            preceding_transition=graph.tensor([composed_rows, HO, K, K], data_type=cudnn.data_type.FLOAT, name="preceding_transition"),
        )
    a_log_t = dt_bias_t = None
    if a_log_dtype is not None:
        a_log_t = graph.tensor([HO], data_type=a_log_dtype, name="a_log")
    if dt_bias_dtype is not None:
        dt_bias_t = graph.tensor([HO], data_type=dt_bias_dtype, name="dt_bias")
    O_t, fs_t, state_checkpoints_t, composed_t = graph.gdp(
        q=q_t,
        k=k_t,
        v=v_t,
        g=g_t,
        beta=beta_t,
        cu_seqlens=cu_t,
        initial_state=state0_t,
        **pool_ports,
        **composed_ports,
        a_log=a_log_t,
        dt_bias=dt_bias_t,
        num_householder=num_householder,
        scale=scale,
        output_final_state=output_final_state,
        use_qk_l2norm=use_qk_l2norm,
        batch_invariant=batch_invariant,
        use_beta_sigmoid=use_beta_sigmoid or None,
        allow_neg_eigval=allow_neg_eigval or None,
        safe_gate=safe_gate or None,
        gate_domain=None if gate_domain == "log" else gate_domain,
        overwrite_initial_state=overwrite_initial_state or None,
        checkpoint_every_n_tokens=checkpoint,
        input_context=input_context or None,
        checkpoint_after_block=checkpoint_after_block or None,
        output_context=output_context or None,
        qk_l2norm_eps=None if qk_l2norm_eps == DEFAULT_QK_L2NORM_EPS else float(qk_l2norm_eps),
        call_invariant=call_invariant or None,
        name="gdp",
    )
    if state_checkpoints_t is not None:
        state_checkpoints_t.set_data_type(torch_dtype_to_cudnn(checkpoint_dtype))
    if composed_t is not None:
        composed_t.set_data_type(cudnn.data_type.FLOAT)
    return graph, dict(
        q=q_t,
        k=k_t,
        v=v_t,
        g=g_t,
        beta=beta_t,
        cu=cu_t,
        state0=state0_t,
        state_indices=state_indices_t,
        open_chunk=pool_ports.get("open_chunk"),
        positions=pool_ports.get("positions"),
        open_piece=pool_ports.get("open_piece"),
        num_accepted_tokens=pool_ports.get("num_accepted_tokens"),
        train_states=pool_ports.get("train_states"),
        a_log=a_log_t,
        dt_bias=dt_bias_t,
        O=O_t,
        fs=fs_t,
        state_checkpoints=state_checkpoints_t,
        composed_initial_state=composed_t,
        **composed_ports,
    )


# ---------------------------------------------------------------------------
# Forward custom op
# ---------------------------------------------------------------------------


@cpp_launched
def run_gdp_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    cu_seqlens: torch.Tensor,
    num_householder: int,
    scale: float,
    initial_state: Optional[torch.Tensor] = None,
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
    batch_invariant: bool = False,
    use_beta_sigmoid_in_kernel: bool = False,
    allow_neg_eigval: bool = False,
    safe_gate: bool = False,
    gate_domain: str = "log",
    a_log: Optional[torch.Tensor] = None,
    dt_bias: Optional[torch.Tensor] = None,
    checkpoint_every_n_tokens: int = 0,
    checkpoint_dtype: Optional[torch.dtype] = None,
    plan_name: Optional[str] = None,
    final_state_out: Optional[torch.Tensor] = None,
    state_indices: Optional[torch.Tensor] = None,
    preceding_state_update: Optional[torch.Tensor] = None,
    preceding_transition: Optional[torch.Tensor] = None,
    context: Optional[torch.Tensor] = None,
    checkpoint_after_block: bool = False,
    output_context: bool = False,
    qk_l2norm_eps: Optional[float] = None,
    call_invariant: bool = False,
    open_chunk: Optional[torch.Tensor] = None,
    positions: Optional[torch.Tensor] = None,
    output: Optional[torch.Tensor] = None,
    train_states: Optional[torch.Tensor] = None,
    num_accepted_tokens: Optional[torch.Tensor] = None,
    open_piece: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Internal GDP forward over a cached single-node GDP pygraph in THD layout.

    Returns ``(o, final_state, state_checkpoints)``; ``final_state`` /
    ``state_checkpoints`` are zero-size tensors when ``output_final_state``
    is ``False`` / ``checkpoint_every_n_tokens`` is ``0``.
    ``final_state_out`` binds the final_state output to a caller buffer (the in-place op passes ``initial_state``);
    ``state_indices`` (int32 or int64 ``[N]``) makes ``initial_state`` a pool whose row ``state_indices[i]`` seeds sequence ``i``
    and receives its final state.  ``preceding_state_update`` / ``preceding_transition`` (fp32 ``[P, HO, V, K]`` /
    ``[P, HO, K, K]``, the forward summaries of the ``P`` preceding context-parallel ranks in rank order) are folded on
    the device into the one-row ``composed_initial_state`` (fp32 ``[1, HO, V, K]``, the fourth output) that the first
    local sequence starts from; the caller's ``initial_state`` row 0, when given, is the state beyond the farthest rank
    and the other rows stay the other sequences' starts (zero without one).  Zero-size without summaries, as with an
    empty ``P = 0`` pair.  ``context`` is the forward summary's context over the same tokens (``output_context``); a
    zero-size tensor is none, and it requires ``use_qk_l2norm_in_kernel``.  ``output_context`` adds a fifth value, the
    uint8 context this forward leaves for the backward of the same tokens (zero-size without it, or when the plan keeps
    nothing).  ``qk_l2norm_eps`` is the additive epsilon of the q/k normalization (``None``: the default ``1e-6``); the
    rows a ``context`` already holds were normalized by the summary that wrote it, at the summary's epsilon.
    ``call_invariant`` selects the ``gdp_step_frost`` forward (:func:`gated_delta_product`); ``open_chunk`` and
    ``positions`` (a CUDA int32 or int64 ``[N]`` tensor) are the slot operands of that forward over the state pool,
    which the engine reads and writes on the device; ``final_state_out`` is then that pool (``initial_state``).
    ``output`` binds ``o`` to a caller buffer (contiguous, 16-byte aligned ``[tokens, max(H, HV), V]`` in ``q``'s dtype on ``q``'s
    device, overlapping no operand: the caller checks that).  ``train_states`` is the caller's fp32 state series of a
    stateless ``call_invariant`` call (:func:`gated_delta_product`), written by the forward's launch.
    """
    if train_states is not None and _train_phase.at is None:  # never back from "launch": verify mode runs the body twice
        _train_phase.at = "checks"
    given = (k, v, beta)
    total, H, K = q.shape
    n = int(num_householder)
    if n < 1:
        raise ValueError(f"gated_delta_product: num_householder must be a positive integer, got {num_householder}")
    eps = check_qk_l2norm_eps("gated_delta_product", qk_l2norm_eps, use_qk_l2norm_in_kernel)
    if 0 in k.stride():
        k = k.contiguous()
    if 0 in v.stride():
        v = v.contiguous()
    if 0 in beta.stride():
        beta = beta.contiguous()
    HK = k.shape[-2]
    HV, V = v.shape[-2], v.shape[-1]
    if HK not in (H, HV):
        raise ValueError(f"k head count ({HK}) must match q's ({H}) or v's ({HV})")
    check_gdp_rows("gated_delta_product", total, n, k, v, beta, g)
    check_tma_strides("gated_delta_product", "k", k)
    check_tma_strides("gated_delta_product", "v", v)
    N = cu_seqlens.shape[0] - 1
    device = q.device
    has_context = context is not None and context.numel() > 0
    if has_context and not use_qk_l2norm_in_kernel:
        raise ValueError("gated_delta_product: context (the forward summary's normalized k rows) requires use_qk_l2norm_in_kernel")
    if output_context and has_context:
        raise ValueError("gated_delta_product: output_context cannot combine with context (one context per call)")
    if cu_seqlens.dtype not in (torch.int32, torch.int64):
        raise ValueError(f"gated_delta_product: cu_seqlens must be int32 or int64; got {cu_seqlens.dtype}")
    if allow_neg_eigval and not use_beta_sigmoid_in_kernel:
        raise ValueError("gated_delta_product: allow_neg_eigval requires use_beta_sigmoid_in_kernel")
    if not safe_gate and (a_log is not None or dt_bias is not None):
        raise ValueError("gated_delta_product: a_log/dt_bias require safe_gate=True")
    if gate_domain not in ("log", "linear"):
        raise ValueError(f"gated_delta_product: gate_domain must be 'log' or 'linear', got {gate_domain!r}")
    if gate_domain == "linear" and safe_gate:
        raise ValueError("gated_delta_product: gate_domain='linear' cannot combine with safe_gate=True")
    if a_log is not None:
        check_dtype("a_log", a_log, (torch.float32, torch.bfloat16, torch.float16))
    if dt_bias is not None:
        check_dtype("dt_bias", dt_bias, (torch.float32, torch.bfloat16, torch.float16))
    cu = cu_seqlens
    check_dtype("g", g, (torch.float32, torch.bfloat16, torch.float16))
    check_dtype("beta", beta, (torch.float32, q.dtype))
    state_pool_rows = None
    if state_indices is not None:
        if initial_state is None:
            raise ValueError("gated_delta_product: state_indices selects rows of the initial_state pool, so initial_state is required")
        check_dtype("state_indices", state_indices, (torch.int32, torch.int64))
        if state_indices.dim() != 1 or state_indices.shape[0] != N:
            raise ValueError(f"gated_delta_product: state_indices must be [N] = [{N}]; got {tuple(state_indices.shape)}")
        state_strides = initial_state.stride()
        state_align = 16 // initial_state.element_size()
        if (
            state_strides[3] != 1
            or any(stride % state_align for stride in state_strides[:3])
            or state_strides[2] < K
            or state_strides[1] < V * state_strides[2]
            or state_strides[0] < max(H, HV) * state_strides[1]
        ):
            raise ValueError(
                "gated_delta_product: state_indices requires a pool of [HO, V, K] rows with unit K stride and 16-byte aligned, non-overlapping row, head and slot strides"
            )
        state_pool_rows = int(initial_state.shape[0])
    if initial_state is not None:
        check_dtype("initial_state", initial_state, (torch.float32, torch.bfloat16, torch.float16, torch.float8_e4m3fn, torch.float8_e5m2))
        if state_indices is None and initial_state.shape[0] != N:
            raise ValueError(f"initial_state must carry one state per sequence: got {initial_state.shape[0]} for {N} sequences")
    for tensor_name, tensor in (
        ("k", k),
        ("v", v),
        ("g", g),
        ("beta", beta),
        ("cu_seqlens", cu_seqlens),
        ("initial_state", initial_state),
        ("state_indices", state_indices),
        ("a_log", a_log),
        ("dt_bias", dt_bias),
        ("open_chunk", open_chunk),
        ("positions", positions),
        ("open_piece", open_piece),
        ("num_accepted_tokens", num_accepted_tokens),
    ):
        if tensor is not None and not isinstance(tensor, torch.Tensor):
            raise TypeError(f"gated_delta_product: {tensor_name} must be a torch.Tensor, got {type(tensor).__name__}")
        if tensor is not None and tensor.device != device:
            raise ValueError(f"gated_delta_product: {tensor_name} must be on q's device ({device}); got {tensor.device}")
    check_declared_extents(n, q, k, v, g, beta, cu_seqlens, a_log, dt_bias, initial_state, state_indices)
    if open_piece is not None and num_accepted_tokens is not None:
        raise ValueError("gated_delta_product: open_piece cannot combine with num_accepted_tokens, the counts of a window call on open_chunk slots")
    if num_accepted_tokens is not None:
        check_accepted(num_accepted_tokens, open_chunk, state_indices)
    if open_chunk is not None:
        others = (("cu_seqlens", cu_seqlens), ("a_log", a_log), ("dt_bias", dt_bias), ("num_accepted_tokens", num_accepted_tokens))
        check_open_chunk(open_chunk, positions, q, k, v, g, beta, initial_state, state_indices, n, use_qk_l2norm_in_kernel, others, given)
    elif positions is not None:
        others = (("cu_seqlens", cu_seqlens), ("a_log", a_log), ("dt_bias", dt_bias), ("output", output))
        check_span(open_piece, positions, q, k, v, g, beta, initial_state, state_indices, N, n, use_qk_l2norm_in_kernel, others, given)
        if not call_invariant or final_state_out is None:
            raise ValueError("gated_delta_product: a span call (positions without open_chunk) requires call_invariant and writes initial_state in place")
    elif open_piece is not None:
        raise ValueError("gated_delta_product: open_piece is the carry of a span call, so positions are required")
    if train_states is not None:
        if not call_invariant or initial_state is not None:
            raise ValueError("gated_delta_product: train_states is written by a stateless call_invariant call from the zero state (no initial_state)")
        read = (("q", q), *zip(("k", "v", "beta"), given), ("g", g), ("cu_seqlens", cu_seqlens), ("a_log", a_log), ("dt_bias", dt_bias))
        check_train_states(train_states, q, max(H, HV), N, n, (("output", output),), read)
    state0 = initial_state if initial_state is not None else None
    state_out_dtype = state0.dtype if state0 is not None else torch.float32
    composed_rows = check_composed_summaries(
        "gated_delta_product",
        "preceding_state_update",
        "preceding_transition",
        preceding_state_update,
        preceding_transition,
        (max(H, HV), V, K),
        (max(H, HV), K, K),
        device,
    )
    composed = torch.empty(0, dtype=torch.float32, device=device)
    if composed_rows:
        if state_indices is not None or final_state_out is not None:
            raise ValueError("gated_delta_product: preceding summaries cannot combine with state_indices or overwrite_initial_state")
        composed = torch.empty(1, max(H, HV), V, K, dtype=torch.float32, device=device)
    state_out_dtype = state0.dtype if state0 is not None else torch.float32
    checkpoint = int(checkpoint_every_n_tokens)
    if checkpoint_dtype not in (None, torch.float32, q.dtype, torch.float8_e4m3fn, torch.float8_e5m2):
        raise ValueError(f"gated_delta_product: checkpoint_dtype must be None, torch.float32 or the io dtype ({q.dtype}), got {checkpoint_dtype}")
    if checkpoint_dtype is None:
        checkpoint_dtype = q.dtype
    if checkpoint_after_block and not checkpoint:
        raise ValueError("gated_delta_product: checkpoint_after_block requires checkpoint_every_n_tokens > 0")

    from ..frost.common.host import family_slots

    cache_key = make_fprop_cache_key(
        total,
        N,
        H,
        HK,
        HV,
        K,
        V,
        n,
        q.dtype,
        g.dtype,
        beta.dtype,
        state0.dtype if state0 is not None else None,
        tuple(k.shape),
        tuple(v.shape),
        cu_seqlens.dtype,
        scale,
        output_final_state,
        use_qk_l2norm_in_kernel,
        batch_invariant,
        use_beta_sigmoid_in_kernel,
        allow_neg_eigval,
        safe_gate,
        gate_domain,
        a_log.dtype if a_log is not None else None,
        dt_bias.dtype if dt_bias is not None else None,
        checkpoint,
        checkpoint_dtype,
        device,
        plan_name,
        final_state_out is not None,
        state_pool_rows,
        tuple(beta.shape),
        composed_rows=composed_rows or None,
        checkpoint_after_block=bool(checkpoint_after_block),
        state_indices_dtype=state_indices.dtype if state_indices is not None else None,
        qk_l2norm_eps=eps,
        call_invariant=bool(call_invariant),
        open_chunk_shape=tuple(open_chunk.shape) if open_chunk is not None else None,
        positions_dtype=positions.dtype if positions is not None else None,
        open_piece=open_piece is not None,
        window=num_accepted_tokens is not None,
        train_states_rows=int(train_states.shape[0]) if train_states is not None else None,
    ) + (family_slots(k, n, 3), family_slots(v, n, 3), family_slots(beta, n, 2), has_context, bool(output_context))
    if cache_key not in fprop_cache:
        built = build_fprop_graph(
            total,
            N,
            H,
            HK,
            HV,
            K,
            V,
            n,
            torch_dtype_to_cudnn(q.dtype),
            torch_dtype_to_cudnn(g.dtype),
            torch_dtype_to_cudnn(beta.dtype),
            torch_dtype_to_cudnn(state0.dtype) if state0 is not None else None,
            torch_dtype_to_cudnn(cu_seqlens.dtype),
            float(scale),
            bool(output_final_state),
            bool(use_qk_l2norm_in_kernel),
            bool(batch_invariant),
            checkpoint,
            checkpoint_dtype,
            use_beta_sigmoid=bool(use_beta_sigmoid_in_kernel),
            allow_neg_eigval=bool(allow_neg_eigval),
            safe_gate=bool(safe_gate),
            gate_domain=str(gate_domain),
            a_log_dtype=torch_dtype_to_cudnn(a_log.dtype) if a_log is not None else None,
            dt_bias_dtype=torch_dtype_to_cudnn(dt_bias.dtype) if dt_bias is not None else None,
            overwrite_initial_state=final_state_out is not None,
            state_indices_dtype=torch_dtype_to_cudnn(state_indices.dtype) if state_indices is not None else None,
            state_pool_rows=state_pool_rows,
            k_shape=tuple(k.shape),
            v_shape=tuple(v.shape),
            beta_shape=tuple(beta.shape),
            composed_rows=composed_rows or None,
            input_context=has_context,
            checkpoint_after_block=bool(checkpoint_after_block),
            output_context=bool(output_context),
            qk_l2norm_eps=eps,
            call_invariant=bool(call_invariant),
            open_chunk_shape=tuple(open_chunk.shape) if open_chunk is not None else None,
            positions_dtype=torch_dtype_to_cudnn(positions.dtype) if positions is not None else None,
            open_piece=open_piece is not None,
            window=num_accepted_tokens is not None,
            train_states_rows=int(train_states.shape[0]) if train_states is not None else None,
        )
        select_plan(built[0], plan_name)
        fprop_cache[cache_key] = built

    graph, t = fprop_cache[cache_key]

    HO = max(H, HV)
    if output is None:
        o = torch.empty(total, HO, V, dtype=q.dtype, device=device)
    else:
        o = output
        if tuple(o.shape) != (total, HO, V) or o.dtype != q.dtype or o.device != q.device or not o.is_contiguous() or o.data_ptr() % 16:
            raise ValueError(
                f"gated_delta_product: output must be a contiguous, 16-byte aligned [{total}, {HO}, {V}] {q.dtype} tensor on {q.device}; "
                f"got {tuple(o.shape)} {o.dtype} on {o.device}, strides {tuple(o.stride())}, data_ptr % 16 = {o.data_ptr() % 16}"
            )
    variant_pack = {
        t["q"]: q,
        t["k"]: k,
        t["v"]: v,
        t["g"]: g,
        t["beta"]: beta,
        t["cu"]: cu,
        t["O"]: o,
    }
    if state0 is not None:
        variant_pack[t["state0"]] = state0
    if state_indices is not None:
        variant_pack[t["state_indices"]] = state_indices
    if open_chunk is not None:
        variant_pack[t["open_chunk"]] = open_chunk
        variant_pack[t["positions"]] = positions
        if num_accepted_tokens is not None:
            variant_pack[t["num_accepted_tokens"]] = num_accepted_tokens
    elif positions is not None:
        variant_pack[t["positions"]] = positions
        variant_pack[t["open_piece"]] = open_piece
    if train_states is not None:
        variant_pack[t["train_states"]] = train_states
    if composed_rows:
        variant_pack[t["preceding_state_update"]] = preceding_state_update
        variant_pack[t["preceding_transition"]] = preceding_transition
        variant_pack[t["composed_initial_state"]] = composed
    if a_log is not None:
        variant_pack[t["a_log"]] = a_log
    if dt_bias is not None:
        variant_pack[t["dt_bias"]] = dt_bias
    final_state = torch.empty(0, dtype=state_out_dtype, device=device)
    if final_state_out is not None:
        final_state = final_state_out
        variant_pack[t["fs"]] = final_state
    elif output_final_state:
        final_state = torch.empty(N, HO, V, K, dtype=state_out_dtype, device=device)
        variant_pack[t["fs"]] = final_state
    state_checkpoints = torch.empty(0, dtype=q.dtype, device=device)
    if checkpoint > 0:
        total_checkpoints = max(total * n // checkpoint + (0 if checkpoint_after_block else N), 1)
        state_checkpoints = torch.empty(total_checkpoints, HO, V, K, dtype=checkpoint_dtype, device=device)
        variant_pack[t["state_checkpoints"]] = state_checkpoints
    workspace, handle = make_execution_resources(graph, device)
    context = check_context("gated_delta_product", context, graph, device) if has_context else None
    context_out = torch.empty(graph.get_context_size() if output_context else 0, dtype=torch.uint8, device=device)
    if train_states is not None:
        _train_phase.at = "launch"
    span_checked.on = open_piece is not None  # check_span held this call's operands
    try:
        execute_graph(graph, variant_pack, workspace, handle, context_out if context_out.numel() else context)
    finally:
        span_checked.on = False
    return o, final_state, state_checkpoints, composed, context_out


class TrainPhase(threading.local):
    """Where a ``train_states`` call is on this thread: ``"checks"`` while its checks run, ``"launch"`` from its launch on."""

    at = None


_train_phase = TrainPhase()


def train_states_call_failed(train_states) -> None:
    """After a :func:`run_gdp_fwd` call with ``train_states`` raised: a failure behind the checks moves the buffer's
    version, a call the checks declined wrote nothing and moves none."""
    if _train_phase.at != "checks" and not train_states.is_inference():
        torch.autograd.graph.increment_version(train_states)


@torch.library.custom_op("cudnn::gated_delta_product_fwd", mutates_args=())
def gdp_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    cu_seqlens: torch.Tensor,
    num_householder: int,
    scale: float,
    initial_state: Optional[torch.Tensor] = None,
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
    batch_invariant: bool = False,
    use_beta_sigmoid_in_kernel: bool = False,
    allow_neg_eigval: bool = False,
    safe_gate: bool = False,
    gate_domain: str = "log",
    a_log: Optional[torch.Tensor] = None,
    dt_bias: Optional[torch.Tensor] = None,
    checkpoint_every_n_tokens: int = 0,
    checkpoint_dtype: Optional[torch.dtype] = None,
    plan_name: Optional[str] = None,
    preceding_state_update: Optional[torch.Tensor] = None,
    preceding_transition: Optional[torch.Tensor] = None,
    context: Optional[torch.Tensor] = None,
    checkpoint_after_block: bool = False,
    output_context: bool = False,
    qk_l2norm_eps: Optional[float] = None,
    call_invariant: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Functional GDP forward: :func:`run_gdp_fwd` with fresh outputs; the autograd formula registers below."""
    return run_gdp_fwd(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        cu_seqlens=cu_seqlens,
        num_householder=num_householder,
        scale=scale,
        initial_state=initial_state,
        output_final_state=output_final_state,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        batch_invariant=batch_invariant,
        use_beta_sigmoid_in_kernel=use_beta_sigmoid_in_kernel,
        allow_neg_eigval=allow_neg_eigval,
        safe_gate=safe_gate,
        gate_domain=gate_domain,
        a_log=a_log,
        dt_bias=dt_bias,
        checkpoint_every_n_tokens=checkpoint_every_n_tokens,
        checkpoint_dtype=checkpoint_dtype,
        plan_name=plan_name,
        preceding_state_update=preceding_state_update,
        preceding_transition=preceding_transition,
        context=context,
        checkpoint_after_block=checkpoint_after_block,
        output_context=output_context,
        qk_l2norm_eps=qk_l2norm_eps,
        call_invariant=call_invariant,
    )


def _run_gdp_fwd_overwrite_state(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    cu_seqlens: torch.Tensor,
    num_householder: int,
    scale: float,
    initial_state: torch.Tensor,
    use_qk_l2norm_in_kernel: bool = False,
    batch_invariant: bool = False,
    use_beta_sigmoid_in_kernel: bool = False,
    allow_neg_eigval: bool = False,
    safe_gate: bool = False,
    gate_domain: str = "log",
    a_log: Optional[torch.Tensor] = None,
    dt_bias: Optional[torch.Tensor] = None,
    checkpoint_every_n_tokens: int = 0,
    checkpoint_dtype: Optional[torch.dtype] = None,
    plan_name: Optional[str] = None,
    state_indices: Optional[torch.Tensor] = None,
    output_final_state: bool = True,
    context: Optional[torch.Tensor] = None,
    checkpoint_after_block: bool = False,
    qk_l2norm_eps: Optional[float] = None,
    call_invariant: bool = False,
    open_chunk: Optional[torch.Tensor] = None,
    positions: Optional[torch.Tensor] = None,
    num_accepted_tokens: Optional[torch.Tensor] = None,
    open_piece: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """GDP forward whose final state overwrites ``initial_state``, the rows ``state_indices`` names when that int32 or int64 ``[N]``
    table addresses a state pool.  The engine runs the chain or the uncut schedule and
    never the split-K cut, so the state a sequence reads at its first chunk is the one it writes at its last.  With
    ``open_chunk`` and ``positions`` the pool rows are slots (:func:`gated_delta_product`) and the buffer is written too;
    with ``positions`` and ``open_piece`` the call is a span call and ``open_piece`` is written too.
    Inference only: a mutating op registers no autograd formula.  Returns ``(o, state_checkpoints)``."""
    o, _, state_checkpoints, _, _ = run_gdp_fwd(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        cu_seqlens=cu_seqlens,
        num_householder=num_householder,
        scale=scale,
        initial_state=initial_state,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        batch_invariant=batch_invariant,
        use_beta_sigmoid_in_kernel=use_beta_sigmoid_in_kernel,
        allow_neg_eigval=allow_neg_eigval,
        safe_gate=safe_gate,
        gate_domain=gate_domain,
        a_log=a_log,
        dt_bias=dt_bias,
        checkpoint_every_n_tokens=checkpoint_every_n_tokens,
        checkpoint_dtype=checkpoint_dtype,
        plan_name=plan_name,
        output_final_state=bool(output_final_state),
        final_state_out=initial_state if output_final_state else None,
        state_indices=state_indices,
        context=context,
        checkpoint_after_block=checkpoint_after_block,
        qk_l2norm_eps=qk_l2norm_eps,
        call_invariant=call_invariant,
        open_chunk=open_chunk,
        positions=positions,
        num_accepted_tokens=num_accepted_tokens,
        open_piece=open_piece,
    )
    return o, state_checkpoints


gdp_fwd_overwrite_state = torch.library.custom_op(
    "cudnn::gated_delta_product_fwd_overwrite_state",
    _run_gdp_fwd_overwrite_state,
    mutates_args=("initial_state", "open_chunk", "open_piece"),
)


# PyTorch drops trailing default arguments before its ADInplaceOrView handler
# indexes each mutable input: slot calls omit open_piece and pool-only calls
# omit both open_chunk and open_piece, so each gets its own mutation schema.
@torch.library.custom_op("cudnn::gated_delta_product_fwd_open_chunk", mutates_args=("initial_state", "open_chunk"))
def gdp_fwd_open_chunk(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    cu_seqlens: torch.Tensor,
    num_householder: int,
    scale: float,
    initial_state: torch.Tensor,
    use_qk_l2norm_in_kernel: bool = False,
    batch_invariant: bool = False,
    use_beta_sigmoid_in_kernel: bool = False,
    allow_neg_eigval: bool = False,
    safe_gate: bool = False,
    gate_domain: str = "log",
    a_log: Optional[torch.Tensor] = None,
    dt_bias: Optional[torch.Tensor] = None,
    checkpoint_every_n_tokens: int = 0,
    checkpoint_dtype: Optional[torch.dtype] = None,
    plan_name: Optional[str] = None,
    state_indices: Optional[torch.Tensor] = None,
    output_final_state: bool = True,
    context: Optional[torch.Tensor] = None,
    checkpoint_after_block: bool = False,
    qk_l2norm_eps: Optional[float] = None,
    call_invariant: bool = False,
    open_chunk: Optional[torch.Tensor] = None,
    positions: Optional[torch.Tensor] = None,
    num_accepted_tokens: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    return _run_gdp_fwd_overwrite_state(**locals())


@torch.library.custom_op("cudnn::gated_delta_product_fwd_state_only", mutates_args=("initial_state",))
def gdp_fwd_state_only(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    cu_seqlens: torch.Tensor,
    num_householder: int,
    scale: float,
    initial_state: torch.Tensor,
    use_qk_l2norm_in_kernel: bool = False,
    batch_invariant: bool = False,
    use_beta_sigmoid_in_kernel: bool = False,
    allow_neg_eigval: bool = False,
    safe_gate: bool = False,
    gate_domain: str = "log",
    a_log: Optional[torch.Tensor] = None,
    dt_bias: Optional[torch.Tensor] = None,
    checkpoint_every_n_tokens: int = 0,
    checkpoint_dtype: Optional[torch.dtype] = None,
    plan_name: Optional[str] = None,
    state_indices: Optional[torch.Tensor] = None,
    output_final_state: bool = True,
    context: Optional[torch.Tensor] = None,
    checkpoint_after_block: bool = False,
    qk_l2norm_eps: Optional[float] = None,
    call_invariant: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    return _run_gdp_fwd_overwrite_state(**locals())


@torch.library.custom_op("cudnn::gated_delta_product_fwd_train_states", mutates_args=("train_states",))
def gdp_fwd_train_states(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    cu_seqlens: torch.Tensor,
    num_householder: int,
    scale: float,
    train_states: torch.Tensor,
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
    batch_invariant: bool = False,
    use_beta_sigmoid_in_kernel: bool = False,
    allow_neg_eigval: bool = False,
    safe_gate: bool = False,
    gate_domain: str = "log",
    a_log: Optional[torch.Tensor] = None,
    dt_bias: Optional[torch.Tensor] = None,
    plan_name: Optional[str] = None,
    qk_l2norm_eps: Optional[float] = None,
    call_invariant: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """The stateless ``call_invariant`` forward that also writes ``train_states`` (:func:`gated_delta_product`).  Forward
    only: a mutating op registers no autograd formula.  Returns ``(o, final_state)``."""
    _train_phase.at = None
    try:
        return run_gdp_fwd(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            cu_seqlens=cu_seqlens,
            num_householder=num_householder,
            scale=scale,
            output_final_state=output_final_state,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
            batch_invariant=batch_invariant,
            use_beta_sigmoid_in_kernel=use_beta_sigmoid_in_kernel,
            allow_neg_eigval=allow_neg_eigval,
            safe_gate=safe_gate,
            gate_domain=gate_domain,
            a_log=a_log,
            dt_bias=dt_bias,
            plan_name=plan_name,
            qk_l2norm_eps=qk_l2norm_eps,
            call_invariant=call_invariant,
            train_states=train_states,
        )[:2]
    except BaseException:
        train_states_call_failed(train_states)
        raise


@gdp_fwd_train_states.register_fake
def gdp_fwd_train_states_fake(
    q,
    k,
    v,
    g,
    beta,
    cu_seqlens,
    num_householder,
    scale,
    train_states,
    output_final_state=False,
    use_qk_l2norm_in_kernel=False,
    batch_invariant=False,
    use_beta_sigmoid_in_kernel=False,
    allow_neg_eigval=False,
    safe_gate=False,
    gate_domain="log",
    a_log=None,
    dt_bias=None,
    plan_name=None,
    qk_l2norm_eps=None,
    call_invariant=False,
):
    HO = max(q.shape[1], v.shape[-2])
    N = cu_seqlens.shape[0] - 1
    final = q.new_empty((N, HO, v.shape[-1], q.shape[2]) if output_final_state else (0,), dtype=torch.float32)
    return q.new_empty(q.shape[0], HO, v.shape[-1]), final


@gdp_fwd.register_fake
def gdp_fwd_fake(
    q,
    k,
    v,
    g,
    beta,
    cu_seqlens,
    num_householder,
    scale,
    initial_state=None,
    output_final_state=False,
    use_qk_l2norm_in_kernel=False,
    batch_invariant=False,
    use_beta_sigmoid_in_kernel=False,
    allow_neg_eigval=False,
    safe_gate=False,
    gate_domain="log",
    a_log=None,
    dt_bias=None,
    checkpoint_every_n_tokens=0,
    checkpoint_dtype=None,
    plan_name: Optional[str] = None,
    preceding_state_update=None,
    preceding_transition=None,
    context=None,
    checkpoint_after_block=False,
    output_context=False,
    qk_l2norm_eps=None,
    call_invariant=False,
):
    total, H, K = q.shape
    HK = k.shape[-2]
    check_qk_l2norm_eps("gated_delta_product", qk_l2norm_eps, use_qk_l2norm_in_kernel)
    if context is not None and context.numel() > 0 and not use_qk_l2norm_in_kernel:
        raise ValueError("gated_delta_product: context (the forward summary's normalized k rows) requires use_qk_l2norm_in_kernel")
    HV, V = v.shape[-2], v.shape[-1]
    if HK not in (H, HV):
        raise ValueError(f"k head count ({HK}) must match q's ({H}) or v's ({HV})")
    HO = max(H, HV)
    N = cu_seqlens.shape[0] - 1
    if cu_seqlens.dtype not in (torch.int32, torch.int64):
        raise ValueError(f"gated_delta_product: cu_seqlens must be int32 or int64; got {cu_seqlens.dtype}")
    if allow_neg_eigval and not use_beta_sigmoid_in_kernel:
        raise ValueError("gated_delta_product: allow_neg_eigval requires use_beta_sigmoid_in_kernel")
    if gate_domain not in ("log", "linear"):
        raise ValueError(f"gated_delta_product: gate_domain must be 'log' or 'linear', got {gate_domain!r}")
    if gate_domain == "linear" and safe_gate:
        raise ValueError("gated_delta_product: gate_domain='linear' cannot combine with safe_gate=True")
    if initial_state is not None and initial_state.shape[0] != N:
        raise ValueError(f"initial_state must carry one state per sequence: got {initial_state.shape[0]} for {N} sequences")
    o = q.new_empty(total, HO, V)
    state_dtype = initial_state.dtype if initial_state is not None else torch.float32
    composed_rows = check_composed_summaries(
        "gated_delta_product", "preceding_state_update", "preceding_transition", preceding_state_update, preceding_transition, (HO, V, K), (HO, K, K), q.device
    )
    composed = q.new_empty((1, HO, V, K) if composed_rows else (0,), dtype=torch.float32)
    final = q.new_empty((N, HO, V, K) if output_final_state else (0,), dtype=state_dtype)
    if checkpoint_every_n_tokens > 0:
        total_checkpoints = max(total * int(num_householder) // int(checkpoint_every_n_tokens) + (0 if checkpoint_after_block else N), 1)
        state_checkpoints = q.new_empty(
            total_checkpoints,
            HO,
            V,
            K,
            dtype=q.dtype if checkpoint_dtype is None else checkpoint_dtype,
        )
    else:
        state_checkpoints = q.new_empty(0)
    context_out = q.new_empty(torch.library.get_ctx().new_dynamic_size() if output_context else 0, dtype=torch.uint8)
    return o, final, state_checkpoints, composed, context_out


@gdp_fwd_state_only.register_fake
@gdp_fwd_open_chunk.register_fake
@gdp_fwd_overwrite_state.register_fake
def gdp_fwd_overwrite_state_fake(
    q,
    k,
    v,
    g,
    beta,
    cu_seqlens,
    num_householder,
    scale,
    initial_state,
    use_qk_l2norm_in_kernel=False,
    batch_invariant=False,
    use_beta_sigmoid_in_kernel=False,
    allow_neg_eigval=False,
    safe_gate=False,
    gate_domain="log",
    a_log=None,
    dt_bias=None,
    checkpoint_every_n_tokens=0,
    checkpoint_dtype=None,
    plan_name=None,
    state_indices=None,
    output_final_state=True,
    context=None,
    checkpoint_after_block=False,
    qk_l2norm_eps=None,
    call_invariant=False,
    open_chunk=None,
    positions=None,
    num_accepted_tokens=None,
    open_piece=None,
):
    o, _, state_checkpoints, _, _ = gdp_fwd_fake(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        cu_seqlens=cu_seqlens,
        num_householder=num_householder,
        scale=scale,
        initial_state=initial_state if state_indices is None else None,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        batch_invariant=batch_invariant,
        use_beta_sigmoid_in_kernel=use_beta_sigmoid_in_kernel,
        allow_neg_eigval=allow_neg_eigval,
        safe_gate=safe_gate,
        gate_domain=gate_domain,
        a_log=a_log,
        dt_bias=dt_bias,
        checkpoint_every_n_tokens=checkpoint_every_n_tokens,
        checkpoint_dtype=checkpoint_dtype,
        plan_name=plan_name,
        output_final_state=bool(output_final_state),
        context=context,
        checkpoint_after_block=checkpoint_after_block,
        qk_l2norm_eps=qk_l2norm_eps,
    )
    return o, state_checkpoints


# ---------------------------------------------------------------------------
# Backward graph builder
# ---------------------------------------------------------------------------


def build_bprop_graph(
    total,
    N,
    H,
    HK,
    HV,
    K,
    V,
    num_householder,
    io_dtype,
    g_dtype,
    beta_dtype,
    state_dtype,
    dstate_in_dtype,
    cu_dtype,
    checkpoint_rows,
    scale,
    use_qk_l2norm,
    batch_invariant,
    use_beta_sigmoid=False,
    allow_neg_eigval=False,
    safe_gate=False,
    gate_domain="log",
    a_log_dtype=None,
    dt_bias_dtype=None,
    checkpoint_every_n_tokens=0,
    k_shape=None,
    v_shape=None,
    beta_shape=None,
    checkpoint_dtype=None,
    composed_rows=None,
    has_composed_state=False,
    input_context=False,
    checkpoint_after_block=False,
    context_from_forward=False,
    qk_l2norm_eps=DEFAULT_QK_L2NORM_EPS,
    call_invariant=False,
):
    graph = cudnn.pygraph()
    HO = max(H, HV)
    expanded = total * num_householder
    q_t = graph.tensor([total, H, K], data_type=io_dtype, name="q")
    k_t = graph.tensor(list(k_shape) if k_shape is not None else [expanded, HK, K], data_type=io_dtype, name="k")
    v_t = graph.tensor(list(v_shape) if v_shape is not None else [expanded, HV, V], data_type=io_dtype, name="v")
    g_t = graph.tensor([total, HO], data_type=g_dtype, name="g")
    beta_t = graph.tensor(list(beta_shape) if beta_shape is not None else [expanded, HO], data_type=beta_dtype, name="beta")
    cu_t = graph.tensor([N + 1], data_type=cu_dtype, name="cu_seqlens")
    dO_t = graph.tensor([total, HO, V], data_type=io_dtype, name="dO")
    composed_state_t = graph.tensor([1, HO, V, K], data_type=cudnn.data_type.FLOAT, name="composed_initial_state") if has_composed_state else None
    state0_t = None
    if state_dtype is not None:
        state0_t = graph.tensor([N, HO, V, K], data_type=state_dtype, name="initial_state")
    dfs_t = None
    if dstate_in_dtype is not None:
        dfs_t = graph.tensor([N, HO, V, K], data_type=dstate_in_dtype, name="d_final_state")
    checkpoints_t = None
    if checkpoint_rows is not None:
        checkpoints_t = graph.tensor([checkpoint_rows, HO, V, K], data_type=checkpoint_dtype, name="state_checkpoints")
    composed_ports = {}
    if composed_rows is not None:
        composed_ports = dict(
            following_state_grad=graph.tensor([composed_rows, HO, V, K], data_type=cudnn.data_type.FLOAT, name="following_state_grad"),
            following_transition=graph.tensor([composed_rows, HO, K, K], data_type=cudnn.data_type.FLOAT, name="following_transition"),
        )
    a_log_t = dt_bias_t = None
    if a_log_dtype is not None:
        a_log_t = graph.tensor([HO], data_type=a_log_dtype, name="a_log")
    if dt_bias_dtype is not None:
        dt_bias_t = graph.tensor([HO], data_type=dt_bias_dtype, name="dt_bias")
    dQ_t, dK_t, dV_t, dG_t, dBeta_t, dstate0_t, d_a_log_t, d_dt_bias_t = graph.gdp_bwd(
        q=q_t,
        k=k_t,
        v=v_t,
        g=g_t,
        beta=beta_t,
        cu_seqlens=cu_t,
        dO=dO_t,
        state_checkpoints=checkpoints_t,
        initial_state=state0_t,
        d_final_state=dfs_t,
        composed_initial_state=composed_state_t,
        **composed_ports,
        a_log=a_log_t,
        dt_bias=dt_bias_t,
        num_householder=num_householder,
        scale=scale,
        use_qk_l2norm=use_qk_l2norm,
        checkpoint_every_n_tokens=checkpoint_every_n_tokens or None,
        checkpoint_after_block=checkpoint_after_block or None,
        batch_invariant=batch_invariant,
        use_beta_sigmoid=use_beta_sigmoid or None,
        allow_neg_eigval=allow_neg_eigval or None,
        safe_gate=safe_gate or None,
        gate_domain=None if gate_domain == "log" else gate_domain,
        input_context=input_context or None,
        context_from_forward=context_from_forward or None,
        qk_l2norm_eps=None if qk_l2norm_eps == DEFAULT_QK_L2NORM_EPS else float(qk_l2norm_eps),
        call_invariant=call_invariant or None,
        name="gdp_bwd",
    )
    return graph, dict(
        q=q_t,
        k=k_t,
        v=v_t,
        g=g_t,
        beta=beta_t,
        cu=cu_t,
        dO=dO_t,
        state0=state0_t,
        dfs=dfs_t,
        dQ=dQ_t,
        dK=dK_t,
        dV=dV_t,
        dG=dG_t,
        dBeta=dBeta_t,
        dstate0=dstate0_t,
        a_log=a_log_t,
        dt_bias=dt_bias_t,
        d_a_log=d_a_log_t,
        d_dt_bias=d_dt_bias_t,
        checkpoints=checkpoints_t,
        composed_initial_state=composed_state_t,
        **composed_ports,
    )


# ---------------------------------------------------------------------------
# Backward custom op
# ---------------------------------------------------------------------------


@cpp_launched
def run_gdp_bwd(
    dO: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    cu_seqlens: torch.Tensor,
    num_householder: int,
    scale: float,
    initial_state: Optional[torch.Tensor] = None,
    d_final_state: Optional[torch.Tensor] = None,
    state_checkpoints: Optional[torch.Tensor] = None,
    checkpoint_every_n_tokens: int = 0,
    use_qk_l2norm_in_kernel: bool = False,
    batch_invariant: bool = False,
    use_beta_sigmoid_in_kernel: bool = False,
    allow_neg_eigval: bool = False,
    safe_gate: bool = False,
    gate_domain: str = "log",
    a_log: Optional[torch.Tensor] = None,
    dt_bias: Optional[torch.Tensor] = None,
    plan_name: Optional[str] = None,
    following_state_grad: Optional[torch.Tensor] = None,
    following_transition: Optional[torch.Tensor] = None,
    composed_initial_state: Optional[torch.Tensor] = None,
    context: Optional[torch.Tensor] = None,
    checkpoint_after_block: bool = False,
    context_from_forward: bool = False,
    qk_l2norm_eps: Optional[float] = None,
    call_invariant: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Internal GDP backward over a cached single-node GDP_BWD pygraph in THD layout.

    Returns ``(dq, dk, dv, dg, dbeta, d_initial_state, d_a_log, d_dt_bias)``;
    ``d_initial_state`` / ``d_a_log`` / ``d_dt_bias`` are zero-size tensors
    when ``initial_state`` / ``a_log`` / ``dt_bias`` is ``None``. With
    ``use_beta_sigmoid_in_kernel``, ``beta`` is raw logits (float32 or the
    io dtype) and ``dbeta`` is the raw-logit gradient in ``beta``'s dtype.
    ``following_state_grad`` / ``following_transition`` (fp32 ``[P, HO, V, K]`` / ``[P, HO, K, K]``, the backward summaries
    of the ``P`` following context-parallel ranks in rank order) are folded on the device into a one-row gradient state
    that the last local sequence starts from (the caller's ``d_final_state`` row, when given, is the gradient beyond the
    farthest rank; every other sequence starts from its ``d_final_state`` row, or zero).  ``composed_initial_state`` (fp32
    ``[1, HO, V, K]``, the forward's fourth output) is the first local sequence's initial state under context
    parallelism, beside the caller's optional ``initial_state``.  ``context`` is the backward summary's context over the
    same tokens (``output_context``), or with ``context_from_forward`` the one the forward of the same tokens left (its
    ``output_context``, prepared at the forward's ``checkpoint_every_n_tokens`` and ``batch_invariant``, which this call
    must be given); a zero-size tensor is none.  ``qk_l2norm_eps`` is the forward's (``None``: the default ``1e-6``): the
    backward normalizes q/k again at this epsilon unless a ``context`` hands it the normalized rows and their inverse
    norms, which then carry the epsilon of the call that wrote them.  ``call_invariant`` is the forward's: no engine
    serves the backward of a ``call_invariant`` forward, and the graph is declined.
    """
    total, H, K = q.shape
    n = int(num_householder)
    eps = check_qk_l2norm_eps("gated_delta_product", qk_l2norm_eps, use_qk_l2norm_in_kernel)
    if 0 in dO.stride():
        dO = dO.contiguous()
    check_dtype("dO", dO, q.dtype)
    if d_final_state is not None and 0 in d_final_state.stride():
        d_final_state = d_final_state.contiguous()
    k_in, v_in, beta_in = k, v, beta
    if 0 in k.stride():
        k = k.contiguous()
    if 0 in v.stride():
        v = v.contiguous()
    if 0 in beta.stride():
        beta = beta.contiguous()
    HK = k.shape[-2]
    HV, V = v.shape[-2], v.shape[-1]
    if HK not in (H, HV):
        raise ValueError(f"k head count ({HK}) must match q's ({H}) or v's ({HV})")
    check_gdp_rows("gated_delta_product", total, n, k, v, beta, g, dO=dO)
    check_tma_strides("gated_delta_product", "k", k)
    check_tma_strides("gated_delta_product", "v", v)
    N = cu_seqlens.shape[0] - 1
    device = q.device
    if cu_seqlens.dtype not in (torch.int32, torch.int64):
        raise ValueError(f"gated_delta_product: cu_seqlens must be int32 or int64; got {cu_seqlens.dtype}")
    if allow_neg_eigval and not use_beta_sigmoid_in_kernel:
        raise ValueError("gated_delta_product: allow_neg_eigval requires use_beta_sigmoid_in_kernel")
    if safe_gate:
        if a_log is not None:
            check_dtype("a_log", a_log, (torch.float32, torch.bfloat16, torch.float16))
        if dt_bias is not None:
            check_dtype("dt_bias", dt_bias, (torch.float32, torch.bfloat16, torch.float16))
    elif a_log is not None or dt_bias is not None:
        raise ValueError("gated_delta_product: a_log/dt_bias require safe_gate=True")
    if gate_domain not in ("log", "linear"):
        raise ValueError(f"gated_delta_product: gate_domain must be 'log' or 'linear', got {gate_domain!r}")
    if gate_domain == "linear" and safe_gate:
        raise ValueError("gated_delta_product: gate_domain='linear' cannot combine with safe_gate=True")
    cu = cu_seqlens
    check_dtype("g", g, (torch.float32, torch.bfloat16, torch.float16))
    check_dtype("beta", beta, (torch.float32, q.dtype))
    if initial_state is not None:
        check_dtype("initial_state", initial_state, (torch.float32, torch.bfloat16, torch.float16))
        if initial_state.shape[0] != N:
            raise ValueError(f"initial_state must carry one state per sequence: got {initial_state.shape[0]} for {N} sequences")
    dstate_dtype = initial_state.dtype if initial_state is not None else torch.float32
    if state_checkpoints is not None:
        check_dtype("state_checkpoints", state_checkpoints, (torch.float32, q.dtype))
    for tensor_name, tensor in (
        ("k", k),
        ("v", v),
        ("g", g),
        ("beta", beta),
        ("cu_seqlens", cu_seqlens),
        ("dO", dO),
        ("d_final_state", d_final_state),
        ("state_checkpoints", state_checkpoints),
        ("a_log", a_log),
        ("dt_bias", dt_bias),
    ):
        if tensor is not None and tensor.device != device:
            raise ValueError(f"gated_delta_product: {tensor_name} must be on q's device ({device}); got {tensor.device}")
    state0 = initial_state if initial_state is not None else None
    if d_final_state is not None:
        check_dtype("d_final_state", d_final_state, (torch.float32, torch.bfloat16, torch.float16))
        if d_final_state.dtype != dstate_dtype:
            raise TypeError(f"gated_delta_product: d_final_state must be {dstate_dtype} (one state dtype per kernel)")
    dstate_in = d_final_state if d_final_state is not None else None

    from ..frost.common.host import family_slots

    composed_rows = check_composed_summaries(
        "gated_delta_product",
        "following_state_grad",
        "following_transition",
        following_state_grad,
        following_transition,
        (max(H, HV), V, K),
        (max(H, HV), K, K),
        device,
    )
    composed_state = check_composed_state("gated_delta_product", composed_initial_state, (max(H, HV), V, K), device)
    has_context = context is not None and context.numel() > 0

    cache_key = (
        make_bprop_cache_key(
            total,
            N,
            H,
            HK,
            HV,
            K,
            V,
            n,
            q.dtype,
            dO.dtype,
            g.dtype,
            beta.dtype,
            state0.dtype if state0 is not None else None,
            dstate_in.dtype if dstate_in is not None else None,
            tuple(k.shape),
            tuple(v.shape),
            cu_seqlens.dtype,
            state_checkpoints.shape[0] if state_checkpoints is not None else None,
            state_checkpoints.dtype if state_checkpoints is not None else None,
            checkpoint_every_n_tokens,
            scale,
            use_qk_l2norm_in_kernel,
            batch_invariant,
            use_beta_sigmoid_in_kernel,
            allow_neg_eigval,
            safe_gate,
            gate_domain,
            a_log.dtype if a_log is not None else None,
            dt_bias.dtype if dt_bias is not None else None,
            device,
            plan_name,
            tuple(beta.shape),
            composed_rows=composed_rows or None,
            checkpoint_after_block=bool(checkpoint_after_block),
            qk_l2norm_eps=eps,
            call_invariant=bool(call_invariant),
        )
        + (family_slots(k, n, 3), family_slots(v, n, 3), family_slots(beta, n, 2), composed_state is not None)
        + (has_context, has_context and bool(context_from_forward))
    )
    if cache_key not in bprop_cache:
        built = build_bprop_graph(
            total,
            N,
            H,
            HK,
            HV,
            K,
            V,
            n,
            torch_dtype_to_cudnn(q.dtype),
            torch_dtype_to_cudnn(g.dtype),
            torch_dtype_to_cudnn(beta.dtype),
            torch_dtype_to_cudnn(state0.dtype) if state0 is not None else None,
            torch_dtype_to_cudnn(dstate_in.dtype) if dstate_in is not None else None,
            torch_dtype_to_cudnn(cu_seqlens.dtype),
            state_checkpoints.shape[0] if state_checkpoints is not None else None,
            float(scale),
            bool(use_qk_l2norm_in_kernel),
            bool(batch_invariant),
            use_beta_sigmoid=bool(use_beta_sigmoid_in_kernel),
            allow_neg_eigval=bool(allow_neg_eigval),
            safe_gate=bool(safe_gate),
            gate_domain=str(gate_domain),
            a_log_dtype=torch_dtype_to_cudnn(a_log.dtype) if a_log is not None else None,
            dt_bias_dtype=torch_dtype_to_cudnn(dt_bias.dtype) if dt_bias is not None else None,
            checkpoint_every_n_tokens=int(checkpoint_every_n_tokens),
            checkpoint_dtype=torch_dtype_to_cudnn(state_checkpoints.dtype) if state_checkpoints is not None else None,
            k_shape=tuple(k.shape),
            v_shape=tuple(v.shape),
            beta_shape=tuple(beta.shape),
            composed_rows=composed_rows or None,
            has_composed_state=composed_state is not None,
            input_context=has_context,
            checkpoint_after_block=bool(checkpoint_after_block),
            context_from_forward=has_context and bool(context_from_forward),
            qk_l2norm_eps=eps,
            call_invariant=bool(call_invariant),
        )
        select_plan(built[0], plan_name)
        bprop_cache[cache_key] = built

    graph, t = bprop_cache[cache_key]

    HO = max(H, HV)
    expanded = total * n
    dq = torch.empty(total, H, K, dtype=q.dtype, device=device)
    dk = torch.empty(expanded, HK, K, dtype=q.dtype, device=device)
    dv = torch.empty(expanded, HV, V, dtype=q.dtype, device=device)
    dg = torch.empty(total, HO, dtype=g.dtype, device=device)
    dbeta = torch.empty(expanded, HO, dtype=beta.dtype, device=device)
    variant_pack = {
        t["q"]: q,
        t["k"]: k,
        t["v"]: v,
        t["g"]: g,
        t["beta"]: beta,
        t["cu"]: cu,
        t["dO"]: dO,
        t["dQ"]: dq,
        t["dK"]: dk,
        t["dV"]: dv,
        t["dG"]: dg,
        t["dBeta"]: dbeta,
    }
    dstate0 = None
    if state0 is not None:
        variant_pack[t["state0"]] = state0
        dstate0 = torch.empty(state0.shape, dtype=dstate_dtype, device=device)
        variant_pack[t["dstate0"]] = dstate0
    if dstate_in is not None:
        variant_pack[t["dfs"]] = dstate_in
    if composed_rows:
        variant_pack[t["following_state_grad"]] = following_state_grad
        variant_pack[t["following_transition"]] = following_transition
    if composed_state is not None:
        variant_pack[t["composed_initial_state"]] = composed_state
    if state_checkpoints is not None:
        variant_pack[t["checkpoints"]] = state_checkpoints
    d_a_log = torch.empty(0, dtype=torch.float32, device=device)
    d_dt_bias = torch.empty(0, dtype=torch.float32, device=device)
    if a_log is not None:
        d_a_log = torch.empty_like(a_log)
        variant_pack[t["a_log"]] = a_log
        variant_pack[t["d_a_log"]] = d_a_log
    if dt_bias is not None:
        d_dt_bias = torch.empty_like(dt_bias)
        variant_pack[t["dt_bias"]] = dt_bias
        variant_pack[t["d_dt_bias"]] = d_dt_bias
    workspace, handle = make_execution_resources(graph, device)
    context = check_context("gated_delta_product", context, graph, device) if has_context else None
    execute_graph(graph, variant_pack, workspace, handle, context)
    if dstate0 is None:
        dstate0 = torch.empty(0, dtype=dstate_dtype, device=device)
    # dk / dv / dbeta are dense in the expanded row order; the token-major input's shape is a free view of them
    return dq, dk.view(k_in.shape), dv.view(v_in.shape), dg, dbeta.view(beta_in.shape), dstate0, d_a_log, d_dt_bias


gdp_bwd = torch.library.custom_op("cudnn::gated_delta_product_bwd", run_gdp_bwd, mutates_args=())


@gdp_bwd.register_fake
def gdp_bwd_fake(
    dO,
    q,
    k,
    v,
    g,
    beta,
    cu_seqlens,
    num_householder,
    scale,
    initial_state=None,
    d_final_state=None,
    state_checkpoints=None,
    checkpoint_every_n_tokens=0,
    use_qk_l2norm_in_kernel=False,
    batch_invariant=False,
    use_beta_sigmoid_in_kernel=False,
    allow_neg_eigval=False,
    safe_gate=False,
    gate_domain="log",
    a_log=None,
    dt_bias=None,
    plan_name=None,
    following_state_grad=None,
    following_transition=None,
    composed_initial_state=None,
    context=None,
    checkpoint_after_block=False,
    context_from_forward=False,
    qk_l2norm_eps=None,
    call_invariant=False,
):
    check_qk_l2norm_eps("gated_delta_product", qk_l2norm_eps, use_qk_l2norm_in_kernel)
    dstate_dtype = initial_state.dtype if initial_state is not None else torch.float32
    if d_final_state is not None and d_final_state.dtype != dstate_dtype:
        raise TypeError(f"gated_delta_product: d_final_state must be {dstate_dtype} (one state dtype per kernel)")
    dstate0 = initial_state.new_empty(initial_state.shape, dtype=dstate_dtype) if initial_state is not None else q.new_empty(0, dtype=dstate_dtype)
    d_a_log = torch.empty_like(a_log) if a_log is not None else q.new_empty(0, dtype=torch.float32)
    d_dt_bias = torch.empty_like(dt_bias) if dt_bias is not None else q.new_empty(0, dtype=torch.float32)
    return (
        q.new_empty(q.shape),
        q.new_empty(k.shape),
        q.new_empty(v.shape),
        g.new_empty(g.shape),
        beta.new_empty(beta.shape),
        dstate0,
        d_a_log,
        d_dt_bias,
    )


# ---------------------------------------------------------------------------
# Autograd registration
# ---------------------------------------------------------------------------


def gdp_setup_context(ctx, inputs, output):
    (
        q,
        k,
        v,
        g,
        beta,
        cu_seqlens,
        num_householder,
        scale,
        initial_state,
        output_final_state,
        use_qk_l2norm_in_kernel,
        batch_invariant,
        use_beta_sigmoid_in_kernel,
        allow_neg_eigval,
        safe_gate,
        gate_domain,
        a_log,
        dt_bias,
        checkpoint_every_n_tokens,
        checkpoint_dtype,
        plan_name,
        preceding_state_update,
        preceding_transition,
        context,
        checkpoint_after_block,
        output_context,
        qk_l2norm_eps,
        call_invariant,
    ) = inputs
    saved = [q, k, v, g, beta, cu_seqlens]
    ctx.checkpoint_reuse = (
        checkpoint_every_n_tokens > 0
        and checkpoint_every_n_tokens % CHECKPOINT_CHUNK == 0
        and output[2].numel() > 0
        and not checkpoint_after_block
        and checkpoint_dtype not in (torch.float8_e4m3fn, torch.float8_e5m2)
    )
    ctx.checkpoint_every_n_tokens = checkpoint_every_n_tokens if ctx.checkpoint_reuse else 0
    if ctx.checkpoint_reuse:
        saved.append(output[2])
    ctx.safe_gate = bool(safe_gate)
    ctx.gate_domain = str(gate_domain)
    ctx.has_a_log = a_log is not None
    ctx.has_dt_bias = dt_bias is not None
    if ctx.has_a_log:
        saved.append(a_log)
    if ctx.has_dt_bias:
        saved.append(dt_bias)
    ctx.context_from_forward = output[4].numel() > 0 and checkpoint_every_n_tokens == ctx.checkpoint_every_n_tokens
    if ctx.context_from_forward:
        saved.append(output[4])
    ctx.save_for_backward(*saved)
    # under context parallelism the backward starts from the composed state, and the caller's initial_state (the
    # state beyond the farthest preceding rank) gets no gradient
    ctx.composed = output[3].numel() > 0
    ctx.initial_state = initial_state
    ctx.composed_state = output[3] if ctx.composed else None
    ctx.num_householder = num_householder
    ctx.scale = scale
    ctx.use_qk_l2norm_in_kernel = use_qk_l2norm_in_kernel
    ctx.qk_l2norm_eps = qk_l2norm_eps
    ctx.call_invariant = bool(call_invariant)
    ctx.batch_invariant = batch_invariant
    ctx.plan_name = plan_name
    ctx.use_beta_sigmoid_in_kernel = bool(use_beta_sigmoid_in_kernel)
    ctx.allow_neg_eigval = bool(allow_neg_eigval)
    ctx.set_materialize_grads(False)
    ctx.mark_non_differentiable(output[2], output[3], output[4])


def gdp_backward(ctx, dO, dFinal, dstate_checkpoints, d_composed_initial_state, d_context, bwd=None):
    # Non-reentrant activation checkpointing allows one saved-tensor unpack.
    saved_tensors = ctx.saved_tensors
    if ctx.checkpoint_reuse:
        q, k, v, g, beta, cu_seqlens, state_checkpoints = saved_tensors[:7]
        gate_params = list(saved_tensors[7:])
    else:
        q, k, v, g, beta, cu_seqlens = saved_tensors[:6]
        state_checkpoints = None
        gate_params = list(saved_tensors[6:])
    a_log = gate_params.pop(0) if ctx.has_a_log else None
    dt_bias = gate_params.pop(0) if ctx.has_dt_bias else None
    context = gate_params.pop(0) if ctx.context_from_forward else None
    initial_state = ctx.initial_state

    if dO is None:
        dO = torch.zeros(q.shape[0], max(q.shape[1], v.shape[-2]), v.shape[-1], dtype=q.dtype, device=q.device)
    dstate_in = dFinal if (dFinal is not None and dFinal.numel() > 0) else None
    dq, dk, dv, dg, dbeta, dstate0, d_a_log, d_dt_bias = (bwd or torch.ops.cudnn.gated_delta_product_bwd)(
        dO,
        q,
        k,
        v,
        g,
        beta,
        cu_seqlens,
        ctx.num_householder,
        ctx.scale,
        initial_state=initial_state,
        d_final_state=dstate_in,
        composed_initial_state=ctx.composed_state,
        state_checkpoints=state_checkpoints,
        checkpoint_every_n_tokens=ctx.checkpoint_every_n_tokens,
        use_qk_l2norm_in_kernel=ctx.use_qk_l2norm_in_kernel,
        batch_invariant=ctx.batch_invariant,
        use_beta_sigmoid_in_kernel=ctx.use_beta_sigmoid_in_kernel,
        allow_neg_eigval=ctx.allow_neg_eigval,
        safe_gate=ctx.safe_gate,
        gate_domain=ctx.gate_domain,
        a_log=a_log,
        dt_bias=dt_bias,
        plan_name=ctx.plan_name,
        context=context,
        context_from_forward=ctx.context_from_forward,
        qk_l2norm_eps=ctx.qk_l2norm_eps,
        call_invariant=ctx.call_invariant,
    )
    return (
        dq,
        dk,
        dv,
        dg,
        dbeta,
        None,
        None,
        None,
        dstate0 if initial_state is not None and not ctx.composed else None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        d_a_log if ctx.has_a_log else None,
        d_dt_bias if ctx.has_dt_bias else None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
    )


torch.library.register_autograd(
    "cudnn::gated_delta_product_fwd",
    gdp_backward,
    setup_context=gdp_setup_context,
)


# ---------------------------------------------------------------------------
# Eager path: the forward op and its autograd formula without the custom op's dispatch
# ---------------------------------------------------------------------------

FWD_ARGS = (
    "q",
    "k",
    "v",
    "g",
    "beta",
    "cu_seqlens",
    "num_householder",
    "scale",
    "initial_state",
    "output_final_state",
    "use_qk_l2norm_in_kernel",
    "batch_invariant",
    "use_beta_sigmoid_in_kernel",
    "allow_neg_eigval",
    "safe_gate",
    "gate_domain",
    "a_log",
    "dt_bias",
    "checkpoint_every_n_tokens",
    "checkpoint_dtype",
    "plan_name",
    "preceding_state_update",
    "preceding_transition",
    "context",
    "checkpoint_after_block",
    "output_context",
    "qk_l2norm_eps",
    "call_invariant",
)


class EagerGdp(torch.autograd.Function):
    """``cudnn::gated_delta_product_fwd`` with its registered autograd formula (:func:`gdp_setup_context`,
    :func:`gdp_backward`), applied directly."""

    @staticmethod
    def forward(*args):
        return run_gdp_fwd(**dict(zip(FWD_ARGS, args)))

    setup_context = staticmethod(gdp_setup_context)

    @staticmethod
    def backward(ctx, *grads):
        # create_graph=True runs the backward with grad on: keep the op, whose missing double-backward formula raises when
        # differentiated (the eager body's outputs would silently carry no graph); a profile names the op's range, and a
        # trace or mode that started after the forward has to see the op
        return gdp_backward(ctx, *grads, bwd=run_gdp_bwd if eager_backward(grads) else None)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def gated_delta_product_open_chunk_size(
    num_heads: int, num_v_heads: Optional[int] = None, num_k_heads: Optional[int] = None, long_sequences: bool = False
) -> int:
    """Bytes of one row of the ``open_chunk`` buffer of :func:`gated_delta_product` for ``num_heads`` query heads
    (``num_v_heads`` value heads and ``num_k_heads`` key heads, each ``num_heads`` when ``None``).  Allocate the buffer
    as ``torch.uint8`` ``[N_pool, size]`` on the device, one row per row of the state pool; its first contents do not
    matter.  The head counts are the call's (the heads of one rank under tensor parallelism).  ``long_sequences``: the
    row for sequences past 8192 tokens, 131072 bytes per head larger (it keeps the open piece of the schedule
    ``call_invariant`` cuts such a sequence by); a buffer of the default size holds sequences of up to 8192 tokens, and
    a call takes the path of the size its buffer has.  A window call (``num_accepted_tokens``) takes rows of either
    size."""
    return open_chunk_size(num_heads, num_v_heads, num_k_heads, long_sequences)


def gated_delta_product_window_limit(positions):
    """The most tokens a window call of :func:`gated_delta_product` (``num_accepted_tokens``) may hold at each of
    ``positions`` for every token behind its first to stay droppable: ``63 - positions % 64``, and 64 where the first
    token is the last of a 64-token block.  A tensor gives a tensor of its dtype and device (no value is read on the
    host), an int an int, a sequence a list."""
    return window_limit(positions)


def gated_delta_product_train_state_slots(total_tokens: int, num_sequences: int) -> int:
    """Rows the ``train_states`` buffer of :func:`gated_delta_product` needs for a call of ``total_tokens`` tokens in
    ``num_sequences`` sequences, however the tokens are split between them (a sequence of ``L`` tokens stores
    ``ceil(L / 64)`` rows).  Allocate the buffer as ``torch.float32`` ``[slots, HO, 64, 128]`` on the device."""
    return train_state_slots(total_tokens, num_sequences)


def gated_delta_product_train_state_rows(seq_lens) -> list:
    """Per sequence of a call with ``train_states``, its rows of the buffer in order: row ``j`` is the state in front of
    the sequence's token ``64 * j``, the zero state for ``j = 0``.  An empty sequence has no row; rows behind the last
    sequence's are not written."""
    return train_state_rows(seq_lens)


def gated_delta_product(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    cu_seqlens: torch.Tensor,
    num_householder: int,
    scale: Optional[float] = None,
    initial_state: Optional[torch.Tensor] = None,
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
    batch_invariant: bool = False,
    use_beta_sigmoid_in_kernel: bool = False,
    allow_neg_eigval: bool = False,
    safe_gate: bool = False,
    gate_domain: str = "log",
    a_log: Optional[torch.Tensor] = None,
    dt_bias: Optional[torch.Tensor] = None,
    checkpoint_every_n_tokens: int = 0,
    checkpoint_dtype: Optional[torch.dtype] = None,
    plan_name: Optional[str] = None,
    overwrite_initial_state: bool = False,
    state_indices: Optional[torch.Tensor] = None,
    preceding_state_update: Optional[torch.Tensor] = None,
    preceding_transition: Optional[torch.Tensor] = None,
    context: Optional[torch.Tensor] = None,
    checkpoint_after_block: bool = False,
    output_context: bool = False,
    qk_l2norm_eps: Optional[float] = None,
    call_invariant: bool = False,
    open_chunk: Optional[torch.Tensor] = None,
    positions=None,
    train_states: Optional[torch.Tensor] = None,
    num_accepted_tokens: Optional[torch.Tensor] = None,
    open_piece: Optional[torch.Tensor] = None,
):
    """Gated DeltaProduct (GDP) linear attention.

    GDP applies ``n = num_householder`` beta-gated Householder updates per
    token with one scalar decay per token (the decay acts before the token's
    updates; the readout follows the last one).  THD layout on two timelines:

        q: ``[total_tokens, H, K]``; g: ``[total_tokens, HO]``;
        k: ``[total_tokens * n, HK, K]`` or token-major ``[total_tokens, n, HK, K]``;
        v: ``[total_tokens * n, HV, V]`` or token-major ``[total_tokens, n, HV, V]``;
        beta: ``[total_tokens * n, HO]`` or token-major ``[total_tokens, n, HO]``;
        cu_seqlens: ``[N+1]`` int32 or int64 over the real tokens; O and the
        states live at HO = max(H, HV) heads (initial_state / final_state:
        ``[N, HO, V, K]``)

    The expanded form numbers rows per update (token ``t``'s updates are rows
    ``t * n`` to ``t * n + n - 1``); the token-major form keeps the caller's
    token stride, so the per-token column slices of a joint ``[V | K | Q]``
    projection (``[T, n * H * D]`` viewed as ``[T, n, H, D]``) go in without a
    copy.  Strides are read as given (a stride-1 innermost dim, 16-byte
    aligned outer strides); ``dk`` / ``dv`` / ``dbeta`` come back in the
    input's shape.

    For BF16, ``gdp_frost`` forms the state-update residual
    ``V - K_decay @ S`` in FP32 before rounding it once, including when
    backward regenerates it. FP16 retains packed residual arithmetic.

    ``num_householder == 1`` is exactly ``gated_delta_net``.  Dtypes are
    kernel-native and strict (callers convert).  ``g`` is float32, bfloat16
    or float16 and ``dG`` comes back in the same dtype.  ``beta`` and
    ``dBeta`` are float32 or the io dtype (raw logits of either dtype under
    ``use_beta_sigmoid_in_kernel``; the fused sigmoid maps to ``(0, 1)``, or
    to ``(0, 2)`` under ``allow_neg_eigval``).  ``initial_state`` is float32
    or bfloat16, and ``final_state`` / the state gradients come back in the
    same dtype.

    Args:
        g: scalar decay per real token: log-space by default (``alpha = exp(g)
            in (0, 1]``), the linear decay ``alpha`` itself when
            ``gate_domain="linear"``, or raw pre-activation logits when
            ``safe_gate=True``.
        beta: per-Householder write strength on the expanded rows.
        num_householder: Householder updates per token (``n >= 1``).
        safe_gate: interpret ``g`` through the safe-gate transform
            ``-exp(a_log) * softplus(g + dt_bias)``. Applied in the expansion
            pass, because the transform has no finite logit that leaves the
            filler sub-token rows neutral. ``a_log`` and ``dt_bias`` are
            optional; an absent ``a_log`` is unit amplitude
            (``exp(a_log) = 1``), an absent ``dt_bias`` is zero bias, and an
            absent parameter gets no gradient. Passing either without
            ``safe_gate=True`` is an error.
        gate_domain: ``"log"`` (default): ``g`` holds ``ln(alpha)``;
            ``"linear"``: ``g`` holds ``alpha in (0, 1]`` (a 1e-10 floor is
            applied in-kernel) and ``dG`` comes back with respect to ``alpha``.
            Cannot combine with ``safe_gate``.
        a_log: ``[HO]`` safe-gate per-head log-amplitude (float32, bfloat16 or
            float16; ``d_a_log`` comes back in the same dtype), or ``None``
            for unit amplitude.
        dt_bias: ``[HO]`` safe-gate per-head bias (float32, bfloat16 or
            float16; ``d_dt_bias`` comes back in the same dtype), or ``None``
            for zero bias.
        allow_neg_eigval: scale the fused beta sigmoid by 2, so the delta-rule
            operator ``I - beta k k^T`` can reach negative eigenvalues
            (a reflection rather than a projection). Requires
            ``use_beta_sigmoid_in_kernel``.
        checkpoint_every_n_tokens: counts EXPANDED sub-tokens and must be a
            positive multiple of the kernel chunk size, 64. ``64`` lets the
            backward reuse the series; a multiple of ``lcm(64, n)`` puts every
            checkpoint on a real-token boundary.
        checkpoint_dtype: ``None`` stores io-dtype rows; ``torch.float32`` stores fp32 rows (the backward reuses io rows at the
            chunk cadence and regenerates the dense series from any other rows).
        checkpoint_after_block: if ``True``, row ``j`` of a sequence holds the state after ``(j + 1) * n`` tokens
            instead of the state before block ``j``: the incoming state is never stored, an aligned sequence end is
            stored and equals ``final_state``, ``floor(L / n)`` rows per sequence and ``T // n`` rows in all (the
            default series stores ``ceil(L / n)`` rows per sequence, row 0 the incoming state).  The backward does not
            seed from after-block rows; it recomputes the series as it does without checkpoints.
        overwrite_initial_state: if ``True``, ``final_state`` is written
            into the ``initial_state`` buffer, which is required and
            returned as the final state; the engine runs the chain or the
            uncut schedule and never the split-K cut, so the aliasing is
            race-free.  Inference only: the in-place op has no autograd
            formula.
        plan_name: optionally pin one execution plan by name (``gdp_frost``).
        state_indices: optional ``[N]`` int32 or int64 table making ``initial_state`` a
            pool ``[N_pool, HO, V, K]``: sequence ``i`` reads row
            ``state_indices[i]`` and, under ``output_final_state``, writes its
            final state back to that row in place, so a serving stack keeps
            its paged state pool without a gather and scatter around the
            call.  Implies ``overwrite_initial_state``.  Forward only.
        qk_l2norm_eps: the additive epsilon of the q/k normalization under
            ``use_qk_l2norm_in_kernel``, ``x / sqrt(sum(x**2) + eps)`` over
            each head's ``K`` channels; ``None`` is the default ``1e-6``.  A
            finite, positive, normal float32 value; another value than the
            default requires ``use_qk_l2norm_in_kernel``.  It is a launch
            argument of the normalize kernel, so changing it between calls
            (a schedule) builds a plan but compiles nothing.  The backward
            runs at the forward's epsilon.  Under context parallelism give
            the summary ops and the raw backward op the same value: a
            context carries the rows its writer normalized.
        call_invariant: if ``True``, a token's output and the state behind it are computed by one rule whatever
            the call around the token is: a prefix of a sequence returns the bytes the whole sequence returns for
            those tokens.  The bytes differ from the default's.  Served by the ``gdp_step_frost`` plan: forward only,
            ``batch_invariant=True``, ``num_householder = 3``, ``K = 128``, ``V = 64``,
            no checkpoints, no context-parallel summaries and no context; anything else is declined.  A sequence
            past 8192 tokens is cut at fixed token positions (8192, then every 2048 tokens up to 32768, then every
            8192) and its pieces run side by side; the schedule is part of the bytes, the same alone and in any batch.
        open_chunk: with ``call_invariant``, the caller-owned uint8 buffer ``[N_pool, size]``
            (:func:`gated_delta_product_open_chunk_size`) that makes a sequence resumable at any token.  Row
            ``state_indices[i]`` of it and of the fp32 ``initial_state`` pool are sequence ``i``'s slot: the pool row is
            the state at the sequence's last 64-token boundary and the buffer row holds the inputs (k, v, beta and g
            rows as given) of the tokens behind that boundary and the open 64-row chunk of the one-token step.  A call
            of several tokens replays the open tokens with its own from the boundary state; a call of one token per
            sequence continues the open chunk.  Either returns ``O`` for its own tokens only and leaves the slot at
            the new position.  The outputs, the pool row and the slot's live bytes are those one call over the whole
            sequence gives, however the sequence is cut into calls.  The kernels read and write the slots on the device: the call's
            launches follow from its shapes alone, so it can be captured in a CUDA graph and replayed at other
            positions.  Requires ``state_indices`` and ``positions``; the pool is always written, and neither it nor
            the buffer may share bytes with another operand of the call (``ValueError``).  A call holds 1 to
            4096 sequences and a sequence over a slot at most 8192 tokens; with rows of
            ``gated_delta_product_open_chunk_size(..., long_sequences=True)`` a sequence may pass them, cut by the
            schedule of ``call_invariant`` with the open piece kept in the buffer row; q and k are normalized by the
            caller (``use_qk_l2norm_in_kernel=False``).
        positions: with ``open_chunk``, the tokens each sequence has consumed before this call: ``[N]`` integers.  A
            CUDA int32 or int64 tensor is used as it is and checked on the device, with no host work; a CPU tensor or
            a sequence is checked on the host against ``cu_seqlens``, which is read back (one synchronization), and
            copied to the device.  At ``0`` the sequence starts: the pool row
            is its initial state and the buffer row's contents are ignored.  Elsewhere the position is checked
            against the count the slot holds; on a mismatch (another sequence's slot, a skipped or repeated call,
            other head counts or dtypes) the sequence's rows of ``O`` are NaN and the slot stays invalid, every later
            call on it returning NaN, until a call at position ``0`` restarts it.  A position on the device that is
            negative or would take the sequence past the slot's token range, a ``state_indices`` entry outside the pool, and two
            sequences of one call that name one slot (both of them) are refused the same way.  The state row of an
            invalid slot is unspecified.  Without ``open_chunk`` (a span call, with ``open_piece``): the token of its
            sequence that each sequence of the call starts at, a multiple of 64.
        num_accepted_tokens: with ``open_chunk``, makes the call a window call of speculative decoding: an int32
            ``[N]`` tensor on the device, as in the fused GDN verify step.  A window call brings each sequence its
            next token and drafts behind it, and the slot's next window call names in ``num_accepted_tokens[i]`` how
            many of those tokens are kept, the first included (at least 1), so its ``positions[i]`` is the window's
            position plus that count.  Behind a call without ``num_accepted_tokens`` (a prefill, a decode step) the
            count is 1 and the position the count the slot holds: 1 serves any call that starts at the count the
            slot holds, where nothing is dropped.  The call drops the tokens the slot holds behind
            ``positions[i]`` and runs its own from there, with the bytes one call over the kept sequence gives; it
            may hold any number of tokens, and a sequence it brings none (with a position and count the slot would
            accept) keeps its slot as it is, drafts included; at position 0 it restarts the slot.
            A call without ``num_accepted_tokens`` then continues at the count the slot holds.  Tokens are droppable
            while the slot's 64-token block is open: :func:`gated_delta_product_window_limit` is the most tokens a
            window may hold for every draft to stay so.  A count that does not lead to the position, a position
            behind the tokens the slot holds or in front of its last block boundary is refused as a position
            mismatch is (NaN rows, the slot invalid).  A window call runs on rows of either size.  On rows of the
            default size a window that would take the sequence past 8192 tokens is refused as a position past the
            slot's token range is; on rows of the ``long_sequences`` size a window runs at any position the rows
            serve (before and past 8192 tokens under the dtypes, gate form and head counts that take a sequence
            past them), with the bytes of the same tokens fed one call at a time.
        train_states: with ``call_invariant`` and no ``initial_state``, a caller-owned fp32 buffer
            ``[slots, HO, 64, 128]`` (:func:`gated_delta_product_train_state_slots` rows or more, contiguous, 16-byte
            aligned, sharing no bytes with another operand) that the forward's own launch fills with the state each
            64-token block of each sequence starts from: per sequence in call order, the zero state, then the state
            after each 64 tokens short of its end (:func:`gated_delta_product_train_state_rows`).  ``O`` keeps the bytes
            of the call without it, and a sequence's rows do not depend on the other sequences of the call; they are
            the state-pool rows an ``open_chunk`` slot holds at the same positions.  A sequence of more than 10239
            tokens is refused on the device: NaN in its rows of ``O``, its ``final_state`` row and its rows of the
            buffer (the call stays uncut at any size, and past that length the cut schedule's bytes differ).  The layout is the one the
            ``cudnn::gated_delta_product_bwd`` op takes as ``state_checkpoints`` at
            ``checkpoint_every_n_tokens=192`` with ``call_invariant=False``.  Forward only: an operand that requires
            grad while grad is enabled is refused (``NotImplementedError``); a wrong dtype is a ``TypeError``, a wrong
            shape, device, alignment, row count or an overlap a ``ValueError``.
        open_piece: with ``call_invariant`` and ``positions`` and without ``open_chunk``, the call is a span call: each
            of its sequences is a run of one longer sequence's tokens that starts at a 64-token block boundary of it,
            as one rank of a context-parallel run holds it.  ``initial_state`` is then fp32 ``[N, HO, V, K]``, one row
            per sequence of the call: the state at the span's start (the caller's initial state at position ``0``), and
            it is written in place with the state at the span's last 64-token boundary.  ``open_piece`` is the
            caller-owned fp32 ``[N, HO, 256, K]`` buffer beside it, read for a span that starts at or past token
            8192 and written in place: per head the state at the start of the open piece of the schedule
            ``call_invariant`` cuts long sequences by (64 rows) and the piece's two summaries at that boundary (64
            and 128 rows), the bytes of the long region of an ``open_chunk`` slot.  Spans cut at multiples of 64 and
            run in order, each from the rows the span in front of it left, return the bytes of the one call over
            the whole sequence, and the rows a span leaves are the pool row and the long region a slot holds after
            a prefill of the same tokens.  A position that is negative, not a multiple of 64 or past the token
            range raises when passed on the host; on the device that sequence's rows of ``O`` are NaN and so are its
            ``initial_state`` and ``open_piece`` rows (the span behind it then returns NaN).  Forward only; it cannot combine with
            ``num_accepted_tokens`` or ``train_states``.  Returns ``(o, initial_state)``.

    ``preceding_state_update`` / ``preceding_transition`` (context parallelism) and the fourth output
    ``composed_initial_state`` they add follow :func:`gated_delta_net` as well, and so do ``context`` (the forward
    summary's context) and ``output_context`` (the context this forward leaves for the backward; the normalized rows
    at ``d_v = 64``).  Other arguments and returns match :func:`gated_delta_net`.
    """
    if q.dim() != 3:
        raise ValueError("expected THD [total_tokens, heads, dim] tensors")
    if scale is None:
        scale = 1.0 / math.sqrt(q.shape[-1])
    if qk_l2norm_eps is not None:  # a plain float for the op's schema (a numpy scalar is not one)
        qk_l2norm_eps = check_qk_l2norm_eps("gated_delta_product", qk_l2norm_eps, use_qk_l2norm_in_kernel)
    if train_states is not None:
        if not call_invariant:
            raise ValueError("gated_delta_product: train_states is written by the call_invariant forward (call_invariant=True)")
        if initial_state is not None or state_indices is not None or open_chunk is not None or overwrite_initial_state:
            raise ValueError(
                "gated_delta_product: train_states is the state series of a stateless call from the zero state; it cannot combine with "
                "initial_state, state_indices, open_chunk or overwrite_initial_state"
            )
        if checkpoint_every_n_tokens or output_context or context is not None or preceding_state_update is not None or preceding_transition is not None:
            raise ValueError("gated_delta_product: train_states cannot combine with checkpoint_every_n_tokens, a context or context-parallel summaries")
        if positions is not None or checkpoint_dtype is not None or checkpoint_after_block:
            raise ValueError("gated_delta_product: train_states cannot combine with positions, checkpoint_dtype or checkpoint_after_block")
        if open_piece is not None:
            raise ValueError("gated_delta_product: train_states cannot combine with open_piece, the carry of a span call")
        if num_accepted_tokens is not None:
            raise ValueError("gated_delta_product: train_states cannot combine with num_accepted_tokens, the counts of a window call on open_chunk slots")
        tensors = (q, k, v, g, beta, cu_seqlens, a_log, dt_bias)
        refuse_train_states_flags(train_states, tensors)
        options = dict(
            output_final_state=bool(output_final_state),
            use_qk_l2norm_in_kernel=bool(use_qk_l2norm_in_kernel),
            batch_invariant=bool(batch_invariant),
            use_beta_sigmoid_in_kernel=bool(use_beta_sigmoid_in_kernel),
            allow_neg_eigval=bool(allow_neg_eigval),
            safe_gate=bool(safe_gate),
            gate_domain=str(gate_domain),
            a_log=a_log,
            dt_bias=dt_bias,
            plan_name=plan_name,
            qk_l2norm_eps=qk_l2norm_eps,
            call_invariant=True,
        )
        steps, scale = int(num_householder), float(scale)
        if eager_dispatch((*tensors, train_states)):
            _train_phase.at = None
            try:
                o, final_state = run_gdp_fwd(
                    q=q, k=k, v=v, g=g, beta=beta, cu_seqlens=cu_seqlens, num_householder=steps, scale=scale, train_states=train_states, **options
                )[:2]
            except BaseException:
                train_states_call_failed(train_states)
                raise
            if not train_states.is_inference():  # a graph that saved the buffer's earlier rows sees the write
                torch.autograd.graph.increment_version(train_states)
            return o, final_state
        plain = all(type(t) in (torch.Tensor, torch.nn.Parameter) for t in (*tensors, train_states) if t is not None)
        if plain and v.dim() >= 2 and cu_seqlens.dim() == 1:  # torch moves a mutated argument's version in front of the op's body
            check_train_states(train_states, q, max(q.shape[1], v.shape[-2]), cu_seqlens.shape[0] - 1, steps, (), tuple(zip(OPERAND_NAMES, tensors)))
        return torch.ops.cudnn.gated_delta_product_fwd_train_states(q, k, v, g, beta, cu_seqlens, steps, scale, train_states, **options)
    if state_indices is not None and initial_state is None:
        raise ValueError("gated_delta_product: state_indices selects rows of the initial_state pool, so initial_state is required")
    span = positions is not None and open_chunk is None
    if open_piece is not None and not span:
        raise ValueError("gated_delta_product: open_piece is the carry of a span call: it requires positions and cannot combine with open_chunk")
    if span and (open_piece is None or initial_state is None or state_indices is not None or not call_invariant):
        raise ValueError(
            "gated_delta_product: positions without open_chunk make a span call, which requires call_invariant, open_piece and one initial_state row per "
            "sequence (no state_indices)"
        )
    if open_piece is not None and num_accepted_tokens is not None:
        raise ValueError("gated_delta_product: open_piece cannot combine with num_accepted_tokens, the counts of a window call on open_chunk slots")
    if open_chunk is not None and state_indices is None:
        raise ValueError("gated_delta_product: open_chunk requires the state pool (initial_state with state_indices)")
    if num_accepted_tokens is not None:
        check_accepted(num_accepted_tokens, open_chunk, state_indices)
    if overwrite_initial_state or state_indices is not None or span:
        if initial_state is None:
            raise ValueError("gated_delta_product: overwrite_initial_state requires initial_state")
        if preceding_state_update is not None or preceding_transition is not None:
            raise ValueError("gated_delta_product: preceding summaries cannot combine with overwrite_initial_state or state_indices")
        if output_context:
            raise ValueError("gated_delta_product: output_context cannot combine with overwrite_initial_state or state_indices (inference only)")
        if open_chunk is not None:
            long_rows = open_chunk.dim() == 2 and open_chunk.shape[1] == open_chunk_size(q.shape[1], v.shape[-2], k.shape[-2], True)
            stepped = q.dtype == torch.bfloat16 and not safe_gate and not use_beta_sigmoid_in_kernel and q.shape[1] == v.shape[-2] == k.shape[-2]
            positions = device_positions(positions, state_indices, cu_seqlens, q.shape[0], q.device, long_rows and stepped, long_rows)
            if q.shape[0] == 0:
                return q.new_empty(0, max(q.shape[1], v.shape[-2]), v.shape[-1]), initial_state
            overwrite = torch.ops.cudnn.gated_delta_product_fwd_open_chunk
            extra_args = dict(open_chunk=open_chunk, positions=positions, num_accepted_tokens=num_accepted_tokens)
        elif span:
            stepped = q.dtype == torch.bfloat16 and not safe_gate and not use_beta_sigmoid_in_kernel and q.shape[1] == v.shape[-2] == k.shape[-2]
            positions = span_positions(positions, cu_seqlens, q.shape[0], q.device, stepped)
            if q.shape[0] == 0:
                return q.new_empty(0, max(q.shape[1], v.shape[-2]), v.shape[-1]), initial_state
            overwrite = torch.ops.cudnn.gated_delta_product_fwd_overwrite_state
            extra_args = dict(open_chunk=None, positions=positions, num_accepted_tokens=None, open_piece=open_piece)
        else:
            overwrite = torch.ops.cudnn.gated_delta_product_fwd_state_only
            extra_args = {}
        o, state_checkpoints = overwrite(
            q,
            k,
            v,
            g,
            beta,
            cu_seqlens,
            int(num_householder),
            float(scale),
            initial_state=initial_state,
            use_qk_l2norm_in_kernel=bool(use_qk_l2norm_in_kernel),
            batch_invariant=bool(batch_invariant),
            use_beta_sigmoid_in_kernel=bool(use_beta_sigmoid_in_kernel),
            allow_neg_eigval=bool(allow_neg_eigval),
            safe_gate=bool(safe_gate),
            gate_domain=str(gate_domain),
            a_log=a_log,
            dt_bias=dt_bias,
            checkpoint_every_n_tokens=int(checkpoint_every_n_tokens),
            checkpoint_dtype=checkpoint_dtype,
            plan_name=plan_name,
            state_indices=state_indices,
            output_final_state=bool(output_final_state) or bool(overwrite_initial_state) or open_chunk is not None or span,
            context=context,
            checkpoint_after_block=bool(checkpoint_after_block),
            qk_l2norm_eps=qk_l2norm_eps,
            call_invariant=bool(call_invariant),
            **extra_args,
        )
        if open_chunk is not None or span:
            return o, initial_state
        final_state = initial_state if (output_final_state or overwrite_initial_state) else initial_state.new_empty(0)
    else:
        args = (
            q,
            k,
            v,
            g,
            beta,
            cu_seqlens,
            int(num_householder),
            float(scale),
            initial_state,
            bool(output_final_state),
            bool(use_qk_l2norm_in_kernel),
            bool(batch_invariant),
            bool(use_beta_sigmoid_in_kernel),
            bool(allow_neg_eigval),
            bool(safe_gate),
            str(gate_domain),
            a_log,
            dt_bias,
            int(checkpoint_every_n_tokens),
            checkpoint_dtype,
            plan_name,
            preceding_state_update,
            preceding_transition,
            context,
            bool(checkpoint_after_block),
            bool(output_context),
            qk_l2norm_eps,
            bool(call_invariant),
        )
        if not eager_dispatch(args):
            outputs = torch.ops.cudnn.gated_delta_product_fwd(*args)
        elif torch.is_grad_enabled() and any(a.requires_grad for a in args if isinstance(a, torch.Tensor)):
            outputs = EagerGdp.apply(*args)
        else:
            outputs = run_gdp_fwd(**dict(zip(FWD_ARGS, args)))
        o, final_state, state_checkpoints, composed_initial_state, context_out = outputs
        if preceding_state_update is not None:
            if output_context:
                return o, final_state, state_checkpoints, composed_initial_state, context_out
            return o, final_state, state_checkpoints, composed_initial_state
        if output_context:
            return (o, final_state, state_checkpoints, context_out) if checkpoint_every_n_tokens > 0 else (o, final_state, context_out)
    if checkpoint_every_n_tokens > 0:
        return o, final_state, state_checkpoints
    return o, final_state


# ---------------------------------------------------------------------------
# GDP summary graph builder
# ---------------------------------------------------------------------------


def build_gdp_summary_graph(
    total,
    N,
    HK,
    HV,
    HO,
    K,
    V,
    num_householder,
    io_dtype,
    g_dtype,
    beta_dtype,
    state_dtype,
    cu_dtype,
    output_transition,
    use_qk_l2norm,
    batch_invariant,
    use_beta_sigmoid=False,
    allow_neg_eigval=False,
    safe_gate=False,
    gate_domain="log",
    a_log_dtype=None,
    dt_bias_dtype=None,
    k_shape=None,
    v_shape=None,
    beta_shape=None,
    output_context=False,
    qk_l2norm_eps=DEFAULT_QK_L2NORM_EPS,
):
    graph = cudnn.pygraph()
    expanded = total * num_householder
    k_t = graph.tensor(list(k_shape) if k_shape is not None else [expanded, HK, K], data_type=io_dtype, name="k")
    v_t = graph.tensor(list(v_shape) if v_shape is not None else [expanded, HV, V], data_type=io_dtype, name="v")
    g_t = graph.tensor([total, HO], data_type=g_dtype, name="g")
    beta_t = graph.tensor(list(beta_shape) if beta_shape is not None else [expanded, HO], data_type=beta_dtype, name="beta")
    cu_t = graph.tensor([N + 1], data_type=cu_dtype, name="cu_seqlens")
    state0_t = None
    if state_dtype is not None:
        state0_t = graph.tensor([N, HO, V, K], data_type=state_dtype, name="initial_state")
    a_log_t = dt_bias_t = None
    if a_log_dtype is not None:
        a_log_t = graph.tensor([HO], data_type=a_log_dtype, name="a_log")
    if dt_bias_dtype is not None:
        dt_bias_t = graph.tensor([HO], data_type=dt_bias_dtype, name="dt_bias")
    fs_t, transition_t = graph.gdp_summary(
        k=k_t,
        v=v_t,
        g=g_t,
        beta=beta_t,
        cu_seqlens=cu_t,
        initial_state=state0_t,
        a_log=a_log_t,
        dt_bias=dt_bias_t,
        num_householder=num_householder,
        output_transition=output_transition,
        use_qk_l2norm=use_qk_l2norm,
        batch_invariant=batch_invariant,
        use_beta_sigmoid=use_beta_sigmoid or None,
        allow_neg_eigval=allow_neg_eigval or None,
        safe_gate=safe_gate or None,
        gate_domain=None if gate_domain == "log" else gate_domain,
        output_context=output_context or None,
        qk_l2norm_eps=None if qk_l2norm_eps == DEFAULT_QK_L2NORM_EPS else float(qk_l2norm_eps),
        name="gdp_summary",
    )
    fs_t.set_data_type(cudnn.data_type.FLOAT)
    if transition_t is not None:
        transition_t.set_data_type(cudnn.data_type.FLOAT)
    return graph, dict(
        k=k_t,
        v=v_t,
        g=g_t,
        beta=beta_t,
        cu=cu_t,
        state0=state0_t,
        a_log=a_log_t,
        dt_bias=dt_bias_t,
        fs=fs_t,
        transition=transition_t,
    )


# ---------------------------------------------------------------------------
# GDP summary custom op
# ---------------------------------------------------------------------------


@cpp_launched
def run_gdp_summary(
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    cu_seqlens: torch.Tensor,
    num_householder: int,
    initial_state: Optional[torch.Tensor] = None,
    output_transition: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
    use_beta_sigmoid_in_kernel: bool = False,
    allow_neg_eigval: bool = False,
    safe_gate: bool = False,
    gate_domain: str = "log",
    a_log: Optional[torch.Tensor] = None,
    dt_bias: Optional[torch.Tensor] = None,
    batch_invariant: bool = False,
    plan_name: Optional[str] = None,
    output_context: bool = False,
    qk_l2norm_eps: Optional[float] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Internal GDP summary over a cached single-node GDP_SUMMARY pygraph; k/v/beta on the expanded timeline, g and
    cu_seqlens at the real tokens.  Returns ``(final_state, transition, context)``: the two float32 outputs,
    ``transition`` zero-size unless ``output_transition``, and the uint8 context for the forward of the same tokens,
    zero-size unless ``output_context`` and ``use_qk_l2norm_in_kernel``.  ``qk_l2norm_eps`` is the additive epsilon of the
    k normalization (``None``: the default ``1e-6``)."""
    total, HO = g.shape[0], g.shape[1]
    n = int(num_householder)
    if n < 1:
        raise ValueError(f"gated_delta_product_summary: num_householder must be a positive integer, got {num_householder}")
    eps = check_qk_l2norm_eps("gated_delta_product_summary", qk_l2norm_eps, use_qk_l2norm_in_kernel)
    if output_context and not output_transition:
        raise ValueError("gated_delta_product_summary: output_context requires output_transition")
    if 0 in k.stride():
        k = k.contiguous()
    if 0 in v.stride():
        v = v.contiguous()
    if 0 in beta.stride():
        beta = beta.contiguous()
    HK, K = k.shape[-2], k.shape[-1]
    HV, V = v.shape[-2], v.shape[-1]
    if beta.shape[-1] != HO:
        raise ValueError(f"gated_delta_product_summary: beta must carry HO = g's head count ({HO}); got {beta.shape[-1]}")
    check_gdp_rows("gated_delta_product_summary", total, n, k, v, beta, g)
    check_tma_strides("gated_delta_product_summary", "k", k)
    check_tma_strides("gated_delta_product_summary", "v", v)
    N = cu_seqlens.shape[0] - 1
    device = k.device
    if cu_seqlens.dtype not in (torch.int32, torch.int64):
        raise ValueError(f"gated_delta_product_summary: cu_seqlens must be int32 or int64; got {cu_seqlens.dtype}")
    if allow_neg_eigval and not use_beta_sigmoid_in_kernel:
        raise ValueError("gated_delta_product_summary: allow_neg_eigval requires use_beta_sigmoid_in_kernel")
    cu = cu_seqlens
    check_dtype("k", k, (torch.float16, torch.bfloat16))
    check_dtype("v", v, k.dtype)
    check_dtype("g", g, (torch.float32, torch.bfloat16, torch.float16))
    check_dtype("beta", beta, (torch.float32, k.dtype))
    if safe_gate:
        if a_log is not None:
            check_dtype("a_log", a_log, (torch.float32, torch.bfloat16, torch.float16))
        if dt_bias is not None:
            check_dtype("dt_bias", dt_bias, (torch.float32, torch.bfloat16, torch.float16))
    elif a_log is not None or dt_bias is not None:
        raise ValueError("gated_delta_product_summary: a_log/dt_bias require safe_gate=True")
    if gate_domain not in ("log", "linear"):
        raise ValueError(f"gated_delta_product_summary: gate_domain must be 'log' or 'linear', got {gate_domain!r}")
    if gate_domain == "linear" and safe_gate:
        raise ValueError("gated_delta_product_summary: gate_domain='linear' cannot combine with safe_gate=True")
    if initial_state is not None:
        check_dtype("initial_state", initial_state, torch.float32)
        if initial_state.shape[0] != N:
            raise ValueError(f"initial_state must carry one state per sequence: got {initial_state.shape[0]} for {N} sequences")
    for tensor_name, tensor in (
        ("v", v),
        ("g", g),
        ("beta", beta),
        ("cu_seqlens", cu_seqlens),
        ("initial_state", initial_state),
        ("a_log", a_log),
        ("dt_bias", dt_bias),
    ):
        if tensor is not None and tensor.device != device:
            raise ValueError(f"gated_delta_product_summary: {tensor_name} must be on k's device ({device}); got {tensor.device}")
    state0 = initial_state if initial_state is not None else None

    from ..frost.common.host import family_slots

    cache_key = make_summary_cache_key(
        "gdp_summary",
        total,
        N,
        HK,
        HV,
        HO,
        K,
        V,
        k.dtype,
        v.dtype,
        tuple(k.shape),
        tuple(v.shape),
        cu_seqlens.dtype,
        g.dtype,
        beta.dtype,
        state0.dtype if state0 is not None else None,
        output_transition,
        use_qk_l2norm_in_kernel,
        batch_invariant,
        use_beta_sigmoid_in_kernel,
        allow_neg_eigval,
        safe_gate,
        a_log.dtype if a_log is not None else None,
        dt_bias.dtype if dt_bias is not None else None,
        device,
        plan_name,
        gate_domain=gate_domain,
        num_householder=n,
        beta_shape=tuple(beta.shape),
    ) + (family_slots(k, n, 3), family_slots(v, n, 3), family_slots(beta, n, 2), bool(output_context), eps)
    if cache_key not in summary_cache:
        built = build_gdp_summary_graph(
            total,
            N,
            HK,
            HV,
            HO,
            K,
            V,
            n,
            torch_dtype_to_cudnn(k.dtype),
            torch_dtype_to_cudnn(g.dtype),
            torch_dtype_to_cudnn(beta.dtype),
            torch_dtype_to_cudnn(state0.dtype) if state0 is not None else None,
            torch_dtype_to_cudnn(cu_seqlens.dtype),
            bool(output_transition),
            bool(use_qk_l2norm_in_kernel),
            bool(batch_invariant),
            use_beta_sigmoid=bool(use_beta_sigmoid_in_kernel),
            allow_neg_eigval=bool(allow_neg_eigval),
            safe_gate=bool(safe_gate),
            gate_domain=str(gate_domain),
            a_log_dtype=torch_dtype_to_cudnn(a_log.dtype) if a_log is not None else None,
            dt_bias_dtype=torch_dtype_to_cudnn(dt_bias.dtype) if dt_bias is not None else None,
            k_shape=tuple(k.shape),
            v_shape=tuple(v.shape),
            beta_shape=tuple(beta.shape),
            output_context=bool(output_context),
            qk_l2norm_eps=eps,
        )
        select_plan(built[0], plan_name)
        summary_cache[cache_key] = built

    graph, t = summary_cache[cache_key]

    final_state = torch.empty(N, HO, V, K, dtype=torch.float32, device=device)
    variant_pack = {
        t["k"]: k,
        t["v"]: v,
        t["g"]: g,
        t["beta"]: beta,
        t["cu"]: cu,
        t["fs"]: final_state,
    }
    if state0 is not None:
        variant_pack[t["state0"]] = state0
    if a_log is not None:
        variant_pack[t["a_log"]] = a_log
    if dt_bias is not None:
        variant_pack[t["dt_bias"]] = dt_bias
    transition = torch.empty(0, dtype=torch.float32, device=device)
    if output_transition:
        transition = torch.empty(N, HO, K, K, dtype=torch.float32, device=device)
        variant_pack[t["transition"]] = transition
    workspace, handle = make_execution_resources(graph, device)
    context = torch.empty(graph.get_context_size() if output_context else 0, dtype=torch.uint8, device=device)
    execute_graph(graph, variant_pack, workspace, handle, context if context.numel() else None)
    return final_state, transition, context


gdp_summary = torch.library.custom_op("cudnn::gated_delta_product_summary", run_gdp_summary, mutates_args=())


@gdp_summary.register_fake
def gdp_summary_fake(
    k,
    v,
    g,
    beta,
    cu_seqlens,
    num_householder,
    initial_state=None,
    output_transition=False,
    use_qk_l2norm_in_kernel=False,
    use_beta_sigmoid_in_kernel=False,
    allow_neg_eigval=False,
    safe_gate=False,
    gate_domain="log",
    a_log=None,
    dt_bias=None,
    batch_invariant=False,
    plan_name: Optional[str] = None,
    output_context=False,
    qk_l2norm_eps=None,
):
    total, HO = g.shape[0], g.shape[1]
    n = int(num_householder)
    if n < 1:
        raise ValueError(f"gated_delta_product_summary: num_householder must be a positive integer, got {num_householder}")
    check_qk_l2norm_eps("gated_delta_product_summary", qk_l2norm_eps, use_qk_l2norm_in_kernel)
    if output_context and not output_transition:
        raise ValueError("gated_delta_product_summary: output_context requires output_transition")
    K = k.shape[-1]
    V = v.shape[-1]
    N = cu_seqlens.shape[0] - 1
    if cu_seqlens.dtype not in (torch.int32, torch.int64):
        raise ValueError(f"gated_delta_product_summary: cu_seqlens must be int32 or int64; got {cu_seqlens.dtype}")
    if allow_neg_eigval and not use_beta_sigmoid_in_kernel:
        raise ValueError("gated_delta_product_summary: allow_neg_eigval requires use_beta_sigmoid_in_kernel")
    if gate_domain not in ("log", "linear"):
        raise ValueError(f"gated_delta_product_summary: gate_domain must be 'log' or 'linear', got {gate_domain!r}")
    if gate_domain == "linear" and safe_gate:
        raise ValueError("gated_delta_product_summary: gate_domain='linear' cannot combine with safe_gate=True")
    if initial_state is not None and initial_state.shape[0] != N:
        raise ValueError(f"initial_state must carry one state per sequence: got {initial_state.shape[0]} for {N} sequences")
    final_state = k.new_empty((N, HO, V, K), dtype=torch.float32)
    transition = k.new_empty((N, HO, K, K) if output_transition else (0,), dtype=torch.float32)
    context = k.new_empty(torch.library.get_ctx().new_dynamic_size() if output_context else 0, dtype=torch.uint8)
    return final_state, transition, context


# ---------------------------------------------------------------------------
# GDP summary-bwd graph builder
# ---------------------------------------------------------------------------


def build_gdp_summary_bwd_graph(
    total,
    N,
    HQ,
    HK,
    HV,
    HO,
    K,
    V,
    num_householder,
    io_dtype,
    g_dtype,
    beta_dtype,
    dstate_dtype,
    cu_dtype,
    scale,
    use_qk_l2norm,
    batch_invariant,
    use_beta_sigmoid=False,
    allow_neg_eigval=False,
    safe_gate=False,
    gate_domain="log",
    a_log_dtype=None,
    dt_bias_dtype=None,
    output_transition=False,
    k_shape=None,
    beta_shape=None,
    output_context=False,
    checkpoint_every_n_tokens=0,
    qk_l2norm_eps=DEFAULT_QK_L2NORM_EPS,
):
    graph = cudnn.pygraph()
    expanded = total * num_householder
    q_t = graph.tensor([total, HQ, K], data_type=io_dtype, name="q")
    k_t = graph.tensor(list(k_shape) if k_shape is not None else [expanded, HK, K], data_type=io_dtype, name="k")
    g_t = graph.tensor([total, HO], data_type=g_dtype, name="g")
    beta_t = graph.tensor(list(beta_shape) if beta_shape is not None else [expanded, HO], data_type=beta_dtype, name="beta")
    dO_t = graph.tensor([total, HV, V], data_type=io_dtype, name="dO")
    cu_t = graph.tensor([N + 1], data_type=cu_dtype, name="cu_seqlens")
    d_final_state_t = None
    if dstate_dtype is not None:
        d_final_state_t = graph.tensor([N, HO, V, K], data_type=dstate_dtype, name="d_final_state")
    a_log_t = dt_bias_t = None
    if a_log_dtype is not None:
        a_log_t = graph.tensor([HO], data_type=a_log_dtype, name="a_log")
    if dt_bias_dtype is not None:
        dt_bias_t = graph.tensor([HO], data_type=dt_bias_dtype, name="dt_bias")
    d_initial_state_t, transition_t = graph.gdp_summary_bwd(
        q=q_t,
        k=k_t,
        g=g_t,
        beta=beta_t,
        cu_seqlens=cu_t,
        dO=dO_t,
        d_final_state=d_final_state_t,
        a_log=a_log_t,
        dt_bias=dt_bias_t,
        num_householder=num_householder,
        output_transition=output_transition,
        scale=scale,
        use_qk_l2norm=use_qk_l2norm,
        batch_invariant=batch_invariant,
        use_beta_sigmoid=use_beta_sigmoid or None,
        allow_neg_eigval=allow_neg_eigval or None,
        safe_gate=safe_gate or None,
        gate_domain=None if gate_domain == "log" else gate_domain,
        output_context=output_context or None,
        checkpoint_every_n_tokens=checkpoint_every_n_tokens or None,
        qk_l2norm_eps=None if qk_l2norm_eps == DEFAULT_QK_L2NORM_EPS else float(qk_l2norm_eps),
        name="gdp_summary_bwd",
    )
    d_initial_state_t.set_data_type(cudnn.data_type.FLOAT)
    if transition_t is not None:
        transition_t.set_data_type(cudnn.data_type.FLOAT)
    return graph, dict(
        q=q_t,
        k=k_t,
        g=g_t,
        beta=beta_t,
        dO=dO_t,
        cu=cu_t,
        d_final_state=d_final_state_t,
        a_log=a_log_t,
        dt_bias=dt_bias_t,
        d_initial_state=d_initial_state_t,
        transition=transition_t,
    )


# ---------------------------------------------------------------------------
# GDP summary-bwd custom op
# ---------------------------------------------------------------------------


@cpp_launched
def run_gdp_summary_bwd(
    dO: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    cu_seqlens: torch.Tensor,
    num_householder: int,
    scale: float,
    d_final_state: Optional[torch.Tensor] = None,
    output_transition: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
    use_beta_sigmoid_in_kernel: bool = False,
    allow_neg_eigval: bool = False,
    safe_gate: bool = False,
    gate_domain: str = "log",
    a_log: Optional[torch.Tensor] = None,
    dt_bias: Optional[torch.Tensor] = None,
    batch_invariant: bool = False,
    plan_name: Optional[str] = None,
    output_context: bool = False,
    checkpoint_every_n_tokens: int = 0,
    qk_l2norm_eps: Optional[float] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Internal GDP backward summary over a cached single-node GDP_SUMMARY_BWD pygraph; k/beta on the expanded timeline,
    q, g, dO and cu_seqlens at the real tokens.  Returns ``d_initial_state`` float32 ``[N, HO, V, K]`` (``G`` with no
    ``d_final_state``, the full ``dh0`` otherwise), ``transition`` float32 ``[N, HO, K, K]`` in the backward's
    stored-domain orientation (``M_buf^T``), zero-size unless ``output_transition``, and ``context``, the uint8 context
    for the backward over the same tokens, zero-size unless ``output_context``.  ``qk_l2norm_eps`` is the additive epsilon
    of the q/k normalization (``None``: the default ``1e-6``)."""
    total, HQ, K = q.shape
    n = int(num_householder)
    if n < 1:
        raise ValueError(f"gated_delta_product_summary_bwd: num_householder must be a positive integer, got {num_householder}")
    eps = check_qk_l2norm_eps("gated_delta_product_summary_bwd", qk_l2norm_eps, use_qk_l2norm_in_kernel)
    if output_context and not output_transition:
        raise ValueError("gated_delta_product_summary_bwd: output_context requires output_transition")
    if 0 in k.stride():
        k = k.contiguous()
    if 0 in beta.stride():
        beta = beta.contiguous()
    HK = k.shape[-2]
    HV, V = dO.shape[1], dO.shape[2]
    HO = g.shape[1]
    if beta.shape[-1] != HO:
        raise ValueError(f"gated_delta_product_summary_bwd: beta must carry HO = g's head count ({HO}); got {beta.shape[-1]}")
    check_gdp_rows("gated_delta_product_summary_bwd", total, n, k, None, beta, g, dO=dO)
    check_tma_strides("gated_delta_product_summary_bwd", "k", k)
    N = cu_seqlens.shape[0] - 1
    device = dO.device
    if cu_seqlens.dtype not in (torch.int32, torch.int64):
        raise ValueError(f"gated_delta_product_summary_bwd: cu_seqlens must be int32 or int64; got {cu_seqlens.dtype}")
    if allow_neg_eigval and not use_beta_sigmoid_in_kernel:
        raise ValueError("gated_delta_product_summary_bwd: allow_neg_eigval requires use_beta_sigmoid_in_kernel")
    cu = cu_seqlens
    check_dtype("k", k, (torch.float16, torch.bfloat16))
    check_dtype("q", q, k.dtype)
    check_dtype("dO", dO, k.dtype)
    check_dtype("g", g, (torch.float32, torch.bfloat16, torch.float16))
    check_dtype("beta", beta, (torch.float32, k.dtype))
    if safe_gate:
        if a_log is not None:
            check_dtype("a_log", a_log, (torch.float32, torch.bfloat16, torch.float16))
        if dt_bias is not None:
            check_dtype("dt_bias", dt_bias, (torch.float32, torch.bfloat16, torch.float16))
    elif a_log is not None or dt_bias is not None:
        raise ValueError("gated_delta_product_summary_bwd: a_log/dt_bias require safe_gate=True")
    if gate_domain not in ("log", "linear"):
        raise ValueError(f"gated_delta_product_summary_bwd: gate_domain must be 'log' or 'linear', got {gate_domain!r}")
    if gate_domain == "linear" and safe_gate:
        raise ValueError("gated_delta_product_summary_bwd: gate_domain='linear' cannot combine with safe_gate=True")
    if d_final_state is not None:
        check_dtype("d_final_state", d_final_state, torch.float32)
        if tuple(d_final_state.shape) != (N, HO, V, K):
            raise ValueError(f"gated_delta_product_summary_bwd: d_final_state must be [N, HO, V, K] = [{N}, {HO}, {V}, {K}]; got {tuple(d_final_state.shape)}")
    for tensor_name, tensor in (
        ("q", q),
        ("k", k),
        ("g", g),
        ("beta", beta),
        ("cu_seqlens", cu_seqlens),
        ("d_final_state", d_final_state),
        ("a_log", a_log),
        ("dt_bias", dt_bias),
    ):
        if tensor is not None and tensor.device != device:
            raise ValueError(f"gated_delta_product_summary_bwd: {tensor_name} must be on dO's device ({device}); got {tensor.device}")

    from ..frost.common.host import family_slots

    cache_key = make_summary_cache_key(
        "gdp_summary_bwd",
        total,
        N,
        HK,
        HV,
        HO,
        K,
        V,
        k.dtype,
        None,
        tuple(k.shape),
        None,
        cu_seqlens.dtype,
        g.dtype,
        beta.dtype,
        None,
        output_transition,
        use_qk_l2norm_in_kernel,
        batch_invariant,
        use_beta_sigmoid_in_kernel,
        allow_neg_eigval,
        safe_gate,
        a_log.dtype if a_log is not None else None,
        dt_bias.dtype if dt_bias is not None else None,
        device,
        plan_name,
        gate_domain=gate_domain,
        num_householder=n,
        scale=float(scale),
        d_final_state_dtype=d_final_state.dtype if d_final_state is not None else None,
        do_dtype=dO.dtype,
        do_shape=tuple(dO.shape),
        q_shape=tuple(q.shape),
        beta_shape=tuple(beta.shape),
    ) + (
        family_slots(k, n, 3),
        1,
        family_slots(beta, n, 2),
        bool(output_context),
        int(checkpoint_every_n_tokens),
        eps,
    )
    if cache_key not in summary_cache:
        built = build_gdp_summary_bwd_graph(
            total,
            N,
            HQ,
            HK,
            HV,
            HO,
            K,
            V,
            n,
            torch_dtype_to_cudnn(k.dtype),
            torch_dtype_to_cudnn(g.dtype),
            torch_dtype_to_cudnn(beta.dtype),
            torch_dtype_to_cudnn(d_final_state.dtype) if d_final_state is not None else None,
            torch_dtype_to_cudnn(cu_seqlens.dtype),
            float(scale),
            bool(use_qk_l2norm_in_kernel),
            bool(batch_invariant),
            use_beta_sigmoid=bool(use_beta_sigmoid_in_kernel),
            allow_neg_eigval=bool(allow_neg_eigval),
            safe_gate=bool(safe_gate),
            gate_domain=str(gate_domain),
            output_transition=bool(output_transition),
            a_log_dtype=torch_dtype_to_cudnn(a_log.dtype) if a_log is not None else None,
            dt_bias_dtype=torch_dtype_to_cudnn(dt_bias.dtype) if dt_bias is not None else None,
            k_shape=tuple(k.shape),
            beta_shape=tuple(beta.shape),
            output_context=bool(output_context),
            checkpoint_every_n_tokens=int(checkpoint_every_n_tokens),
            qk_l2norm_eps=eps,
        )
        select_plan(built[0], plan_name)
        summary_cache[cache_key] = built

    graph, t = summary_cache[cache_key]

    d_initial_state = torch.empty(N, HO, V, K, dtype=torch.float32, device=device)
    variant_pack = {
        t["q"]: q,
        t["k"]: k,
        t["g"]: g,
        t["beta"]: beta,
        t["dO"]: dO,
        t["cu"]: cu,
        t["d_initial_state"]: d_initial_state,
    }
    if d_final_state is not None:
        variant_pack[t["d_final_state"]] = d_final_state
    if a_log is not None:
        variant_pack[t["a_log"]] = a_log
    if dt_bias is not None:
        variant_pack[t["dt_bias"]] = dt_bias
    transition = torch.empty(0, dtype=torch.float32, device=device)
    if output_transition:
        transition = torch.empty(N, HO, K, K, dtype=torch.float32, device=device)
        variant_pack[t["transition"]] = transition
    workspace, handle = make_execution_resources(graph, device)
    context = torch.empty(graph.get_context_size() if output_context else 0, dtype=torch.uint8, device=device)
    execute_graph(graph, variant_pack, workspace, handle, context if context.numel() else None)
    return d_initial_state, transition, context


gdp_summary_bwd = torch.library.custom_op("cudnn::gated_delta_product_summary_bwd", run_gdp_summary_bwd, mutates_args=())


@gdp_summary_bwd.register_fake
def gdp_summary_bwd_fake(
    dO,
    q,
    k,
    g,
    beta,
    cu_seqlens,
    num_householder,
    scale,
    d_final_state=None,
    output_transition=False,
    use_qk_l2norm_in_kernel=False,
    use_beta_sigmoid_in_kernel=False,
    allow_neg_eigval=False,
    safe_gate=False,
    gate_domain="log",
    a_log=None,
    dt_bias=None,
    batch_invariant=False,
    plan_name: Optional[str] = None,
    output_context=False,
    checkpoint_every_n_tokens=0,
    qk_l2norm_eps=None,
):
    n = int(num_householder)
    if n < 1:
        raise ValueError(f"gated_delta_product_summary_bwd: num_householder must be a positive integer, got {num_householder}")
    check_qk_l2norm_eps("gated_delta_product_summary_bwd", qk_l2norm_eps, use_qk_l2norm_in_kernel)
    V = dO.shape[-1]
    K = k.shape[-1]
    HO = g.shape[1]
    N = cu_seqlens.shape[0] - 1
    if cu_seqlens.dtype not in (torch.int32, torch.int64):
        raise ValueError(f"gated_delta_product_summary_bwd: cu_seqlens must be int32 or int64; got {cu_seqlens.dtype}")
    if allow_neg_eigval and not use_beta_sigmoid_in_kernel:
        raise ValueError("gated_delta_product_summary_bwd: allow_neg_eigval requires use_beta_sigmoid_in_kernel")
    if gate_domain not in ("log", "linear"):
        raise ValueError(f"gated_delta_product_summary_bwd: gate_domain must be 'log' or 'linear', got {gate_domain!r}")
    if gate_domain == "linear" and safe_gate:
        raise ValueError("gated_delta_product_summary_bwd: gate_domain='linear' cannot combine with safe_gate=True")
    if d_final_state is not None and tuple(d_final_state.shape) != (N, HO, V, K):
        raise ValueError(f"gated_delta_product_summary_bwd: d_final_state must be [N, HO, V, K] = [{N}, {HO}, {V}, {K}]; got {tuple(d_final_state.shape)}")
    if output_context and not output_transition:
        raise ValueError("gated_delta_product_summary_bwd: output_context requires output_transition")
    d_initial_state = dO.new_empty((N, HO, V, K), dtype=torch.float32)
    transition = dO.new_empty((N, HO, K, K) if output_transition else (0,), dtype=torch.float32)
    context = dO.new_empty(torch.library.get_ctx().new_dynamic_size() if output_context else 0, dtype=torch.uint8)
    return d_initial_state, transition, context


# ---------------------------------------------------------------------------
# Summary autograd registration
# ---------------------------------------------------------------------------


torch.library.register_autograd(
    "cudnn::gated_delta_product_summary",
    summary_backward,
    setup_context=summary_setup_context,
)
torch.library.register_autograd(
    "cudnn::gated_delta_product_summary_bwd",
    summary_backward,
    setup_context=summary_setup_context,
)


# ---------------------------------------------------------------------------
# Summary public API
# ---------------------------------------------------------------------------


def gated_delta_product_summary(
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    cu_seqlens: torch.Tensor,
    num_householder: int,
    *,
    initial_state: Optional[torch.Tensor] = None,
    use_qk_l2norm_in_kernel: bool = False,
    use_beta_sigmoid_in_kernel: bool = False,
    allow_neg_eigval: bool = False,
    safe_gate: bool = False,
    gate_domain: str = "log",
    a_log: Optional[torch.Tensor] = None,
    dt_bias: Optional[torch.Tensor] = None,
    batch_invariant: bool = False,
    plan_name: Optional[str] = None,
    output_context: bool = False,
    qk_l2norm_eps: Optional[float] = None,
):
    """Gated DeltaProduct (GDP) per-span summary for context parallelism: the state-only pass over each sequence, returning
    ``(H, M)`` float32 with ``H`` ``[N, HO, V, K]`` the final state under ``initial_state`` (zero when ``None``) and ``M``
    ``[N, HO, K, K]`` the span transition in stored domain (``M_buf = M^T``), so that across spans ``X_final = X_init @
    M_buf + X_H`` and ``X_dh0 = X_dht @ M_buf^T + X_G``.  Both outputs are non-differentiable.  THD layout and gate
    semantics match :func:`gated_delta_product` (k ``[total_tokens * n, HK, K]``, v ``[total_tokens * n, HV, V]``, beta
    ``[total_tokens * n, HO]`` on the expanded timeline or their token-major forms ``[total_tokens, n, ...]``, ``n =
    num_householder``; g ``[total_tokens, HO]`` and cu_seqlens ``[N+1]`` at the real tokens); ``initial_state`` is float32.

    For BF16, ``gdp_summary_frost`` forms the state-update residual for ``H``
    in FP32 before rounding it once, matching ``gdp_frost``.

    Args:
        use_beta_sigmoid_in_kernel: apply ``sigmoid(beta)`` in the kernel; ``beta`` then holds raw logits.
        safe_gate: ``g`` is read as ``-exp(a_log) * softplus(g + dt_bias)``; ``a_log`` / ``dt_bias`` ``[HO]`` (fp32/bf16/fp16)
            default to unit amplitude / zero bias and require ``safe_gate=True``.
        gate_domain: ``"log"`` (``g = ln(alpha)``) or ``"linear"`` (``g = alpha in (0, 1]``, 1e-10 floor); not with ``safe_gate``.
        plan_name: pin one execution plan by name (e.g. ``gdp_summary_frost``).
        output_context: also return the forward's context as a third value, for
            ``gated_delta_product(..., context=context)``; zero-size without ``use_qk_l2norm_in_kernel``.
        qk_l2norm_eps: the additive epsilon of the k normalization, as in :func:`gated_delta_product` (``None``: the default
            ``1e-6``); the forward that reads this summary's context must be given the same value.
    """
    if k.dim() not in (3, 4):
        raise ValueError("expected THD [total_tokens * n, heads, dim] or token-major [total_tokens, n, heads, dim] tensors")
    if qk_l2norm_eps is not None:  # a plain float for the op's schema (a numpy scalar is not one)
        qk_l2norm_eps = check_qk_l2norm_eps("gated_delta_product_summary", qk_l2norm_eps, use_qk_l2norm_in_kernel)
    final_state, transition, context = summary_dispatch(
        torch.ops.cudnn.gated_delta_product_summary,
        run_gdp_summary,
        k,
        v,
        g,
        beta,
        cu_seqlens,
        int(num_householder),
        initial_state=initial_state,
        output_transition=True,
        use_qk_l2norm_in_kernel=bool(use_qk_l2norm_in_kernel),
        use_beta_sigmoid_in_kernel=bool(use_beta_sigmoid_in_kernel),
        allow_neg_eigval=bool(allow_neg_eigval),
        safe_gate=bool(safe_gate),
        gate_domain=str(gate_domain),
        a_log=a_log,
        dt_bias=dt_bias,
        batch_invariant=bool(batch_invariant),
        plan_name=plan_name,
        output_context=bool(output_context),
        qk_l2norm_eps=qk_l2norm_eps,
    )
    if output_context:
        return final_state, transition, context
    return final_state, transition


def gated_delta_product_summary_bwd(
    q: torch.Tensor,
    k: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    dO: torch.Tensor,
    cu_seqlens: torch.Tensor,
    num_householder: int,
    *,
    scale: Optional[float] = None,
    d_final_state: Optional[torch.Tensor] = None,
    output_transition: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
    use_beta_sigmoid_in_kernel: bool = False,
    allow_neg_eigval: bool = False,
    safe_gate: bool = False,
    gate_domain: str = "log",
    a_log: Optional[torch.Tensor] = None,
    dt_bias: Optional[torch.Tensor] = None,
    batch_invariant: bool = False,
    plan_name: Optional[str] = None,
    output_context: bool = False,
    checkpoint_every_n_tokens: int = 0,
    qk_l2norm_eps: Optional[float] = None,
):
    """Gated DeltaProduct (GDP) per-span backward summary for context parallelism: the reverse state-gradient recurrence
    over each sequence, returning ``G`` ``[N, HO, V, K]`` float32, the incoming state gradient ``d_initial_state`` under
    ``d_final_state`` (the pure summary term with ``None``, the full ``dh0`` otherwise), and with ``output_transition=True``
    also ``transition`` ``[N, HO, K, K]`` float32, the span transition in the backward's stored-domain orientation
    (``M_buf^T``) so that ``X_dh0 = X_dht @ transition + X_G``.  The outputs are non-differentiable.  THD layout and gate
    semantics match :func:`gated_delta_product` (k ``[total_tokens * n, HK, K]`` and beta ``[total_tokens * n, HO]`` on the
    expanded timeline or their token-major forms ``[total_tokens, n, ...]``, ``n = num_householder``; q ``[total_tokens, HQ,
    K]``, g ``[total_tokens, HO]``, dO ``[total_tokens, HO, V]`` in the io dtype and cu_seqlens ``[N+1]`` at the real
    tokens); ``d_final_state`` is float32 ``[N, HO, V, K]``.

    Args:
        scale: attention scale applied to ``q``; defaults to ``1 / sqrt(K)``.
        use_beta_sigmoid_in_kernel: apply ``sigmoid(beta)`` in the kernel; ``beta`` then holds raw logits.
        safe_gate: ``g`` is read as ``-exp(a_log) * softplus(g + dt_bias)``; ``a_log`` / ``dt_bias`` ``[HO]`` (fp32/bf16/fp16)
            default to unit amplitude / zero bias and require ``safe_gate=True``.
        gate_domain: ``"log"`` (``g = ln(alpha)``) or ``"linear"`` (``g = alpha in (0, 1]``, 1e-10 floor); not with ``safe_gate``.
        plan_name: pin one execution plan by name (e.g. ``gdp_summary_frost``).
        output_context: with ``output_transition``, also return the backward's context as a third value, for
            ``torch.ops.cudnn.gated_delta_product_bwd(..., context=context)``; prepared at ``checkpoint_every_n_tokens``, which must
            equal the backward's.
        qk_l2norm_eps: the additive epsilon of the q/k normalization, as in :func:`gated_delta_product` (``None``: the default
            ``1e-6``); the forward's value, and the one the backward that reads this summary's context must be given.
    """
    if q.dim() != 3:
        raise ValueError("expected THD [total_tokens, heads, dim] tensors")
    if scale is None:
        scale = 1.0 / math.sqrt(q.shape[-1])
    if qk_l2norm_eps is not None:  # a plain float for the op's schema (a numpy scalar is not one)
        qk_l2norm_eps = check_qk_l2norm_eps("gated_delta_product_summary_bwd", qk_l2norm_eps, use_qk_l2norm_in_kernel)
    d_initial_state, transition, context = summary_dispatch(
        torch.ops.cudnn.gated_delta_product_summary_bwd,
        run_gdp_summary_bwd,
        dO,
        q,
        k,
        g,
        beta,
        cu_seqlens,
        int(num_householder),
        float(scale),
        d_final_state=d_final_state,
        use_qk_l2norm_in_kernel=bool(use_qk_l2norm_in_kernel),
        use_beta_sigmoid_in_kernel=bool(use_beta_sigmoid_in_kernel),
        allow_neg_eigval=bool(allow_neg_eigval),
        safe_gate=bool(safe_gate),
        gate_domain=str(gate_domain),
        a_log=a_log,
        dt_bias=dt_bias,
        batch_invariant=bool(batch_invariant),
        output_transition=bool(output_transition),
        plan_name=plan_name,
        output_context=bool(output_context),
        checkpoint_every_n_tokens=int(checkpoint_every_n_tokens),
        qk_l2norm_eps=qk_l2norm_eps,
    )
    if output_context:
        return d_initial_state, transition, context
    return (d_initial_state, transition) if output_transition else d_initial_state
