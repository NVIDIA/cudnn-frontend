# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
PyTorch custom operator for Kimi Delta Attention (KDA) linear attention.

KDA is GDN with a per-key-channel decay; GDN's scalar per-token decay
``alpha_t`` becomes a decay vector ``alpha_t in (0, 1]^K``, applied as a
diagonal matrix on the K-axis of the recurrent state:

    S_t = (I - beta_t k_t^T k_t) Diag(alpha_t) S_{t-1} + beta_t k_t^T v_t,
    o_t = q_t S_t,

with ``alpha_t = exp(g_t)`` (``g_t in R^K``, log-space per channel) and
scalar write strength ``beta_t``. The decay is applied first, so the
delta-rule correction reads the already-decayed state.

Layout follows the graph-API KDA node (THD), token-packed ``[total_tokens,
heads, dim]`` tensors plus ``cu_seqlens`` sequence boundaries. ``g`` is the
per-key-channel log decay ``[total_tokens, heads, dim]``; ``beta`` is scalar
``[total_tokens, heads]``.

The op is a thin adapter over the graph API; forward
and backward execute cached single-node ``KDA`` / ``KDA_BWD`` pygraphs.
Engine selection happens at graph planning time over the manifest's python
engines, ``KdaFrostEngine`` (default on SM100/SM103, forward and backward)
with ``KdaCuTileEngine`` as the fallback. Registered through
``torch.library.custom_op`` so it composes with autograd, ``torch.compile``,
and DDP.

Graph caching ensures cuDNN graphs are built once per unique configuration
and reused across calls.
"""

from contextlib import contextmanager
from contextvars import ContextVar
import math
from typing import Dict, Optional, Tuple

import torch
import cudnn
from cudnn.cpp_launcher import cpp_launched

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

# ---------------------------------------------------------------------------
# Module-level state
# ---------------------------------------------------------------------------


CHECKPOINT_CHUNK = 16

fprop_cache: Dict[tuple, tuple] = {}
bprop_cache: Dict[tuple, tuple] = {}
summary_cache: Dict[tuple, tuple] = {}
_cp_graphs = ContextVar("kda_cp_graphs", default=None)


@contextmanager
def _use_cp_graphs(graphs):
    """Keep fragment graph specializations with the owning distributed plan."""
    token = _cp_graphs.set(graphs)
    try:
        yield
    finally:
        _cp_graphs.reset(token)


def _graph_cache(name, default):
    graphs = _cp_graphs.get()
    if graphs is None:
        return default
    return graphs.setdefault(name, {})


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def check_dtype(name, t, want) -> None:
    wants = want if isinstance(want, tuple) else (want,)
    if t.dtype not in wants:
        names = " or ".join(str(w) for w in wants)
        raise TypeError(f"kimi_delta_attention: {name} must be {names} (kernel-native; callers convert), got {t.dtype}")


def _output_or_empty(buffer, shape, like):
    if buffer is None:
        return torch.empty(shape, device=like.device, dtype=like.dtype)
    if buffer.shape != shape or buffer.dtype != like.dtype or buffer.device != like.device or not buffer.is_contiguous():
        raise ValueError("KDA output slice has incompatible shape, dtype, device or strides")
    return buffer


def make_fprop_cache_key(
    total,
    N,
    H,
    HK,
    HV,
    K,
    V,
    io_dtype,
    k_dtype,
    v_dtype,
    k_shape,
    v_shape,
    cu_dtype,
    g_dtype,
    beta_dtype,
    state_dtype,
    scale,
    output_final_state,
    use_qk_l2norm,
    batch_invariant,
    use_beta_sigmoid,
    allow_neg_eigval,
    safe_gate,
    gate_lower_bound,
    gate_domain,
    a_log_dtype,
    dt_bias_dtype,
    checkpoint,
    checkpoint_dtype,
    device,
    plan_name,
    overwrite_initial_state,
    state_pool_rows=None,
    composed_rows=None,
    checkpoint_after_block=False,
    state_indices_dtype=None,
):
    """Return the complete plan-cache identity for a KDA forward graph."""
    return (
        "fprop",
        total,
        N,
        H,
        HK,
        HV,
        K,
        V,
        io_dtype,
        k_dtype,
        v_dtype,
        k_shape,
        v_shape,
        cu_dtype,
        g_dtype,
        beta_dtype,
        state_dtype,
        float(scale),
        bool(output_final_state),
        bool(use_qk_l2norm),
        bool(batch_invariant),
        bool(use_beta_sigmoid),
        bool(allow_neg_eigval),
        bool(safe_gate),
        float(gate_lower_bound) if gate_lower_bound is not None else None,
        str(gate_domain),
        a_log_dtype,
        dt_bias_dtype,
        checkpoint,
        checkpoint_dtype,
        device,
        plan_name,
        bool(overwrite_initial_state),
        state_pool_rows,
        composed_rows,
        bool(checkpoint_after_block),
        state_indices_dtype,
    )


def make_bprop_cache_key(
    total,
    N,
    H,
    HK,
    HV,
    K,
    V,
    io_dtype,
    k_dtype,
    v_dtype,
    do_dtype,
    k_shape,
    v_shape,
    cu_dtype,
    g_dtype,
    beta_dtype,
    state_dtype,
    dstate_in_dtype,
    checkpoint_rows,
    checkpoint_dtype,
    checkpoint_every_n_tokens,
    scale,
    use_qk_l2norm,
    batch_invariant,
    use_beta_sigmoid,
    allow_neg_eigval,
    safe_gate,
    gate_lower_bound,
    gate_domain,
    a_log_dtype,
    dt_bias_dtype,
    device,
    plan_name,
    composed_rows=None,
    composed_state=False,
    checkpoint_after_block=False,
):
    """Return the complete plan-cache identity for a KDA backward graph."""
    return (
        "bprop",
        total,
        N,
        H,
        HK,
        HV,
        K,
        V,
        io_dtype,
        k_dtype,
        v_dtype,
        do_dtype,
        k_shape,
        v_shape,
        cu_dtype,
        g_dtype,
        beta_dtype,
        state_dtype,
        dstate_in_dtype,
        checkpoint_rows,
        checkpoint_dtype,
        int(checkpoint_every_n_tokens),
        float(scale),
        bool(use_qk_l2norm),
        bool(batch_invariant),
        bool(use_beta_sigmoid),
        bool(allow_neg_eigval),
        bool(safe_gate),
        float(gate_lower_bound) if gate_lower_bound is not None else None,
        str(gate_domain),
        a_log_dtype,
        dt_bias_dtype,
        device,
        plan_name,
        composed_rows,
        bool(composed_state),
        bool(checkpoint_after_block),
    )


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
    io_dtype,
    g_dtype,
    beta_dtype,
    state_dtype,
    cu_dtype,
    scale,
    output_final_state,
    use_qk_l2norm,
    batch_invariant,
    use_beta_sigmoid,
    allow_neg_eigval,
    safe_gate,
    gate_lower_bound,
    gate_domain,
    checkpoint,
    checkpoint_dtype,
    a_log_dtype=None,
    dt_bias_dtype=None,
    overwrite_initial_state=False,
    state_indices_dtype=None,
    state_pool_rows=None,
    composed_rows=None,
    checkpoint_after_block=False,
    output_context=False,
    enable_gate_decay_split=False,
):
    """Build a single-node KDA forward graph and its tensor placeholders."""
    graph = cudnn.pygraph()
    HO = max(H, HV)
    q_t = graph.tensor([total, H, K], data_type=io_dtype, name="q")
    k_t = graph.tensor([total, HK, K], data_type=io_dtype, name="k")
    v_t = graph.tensor([total, HV, V], data_type=io_dtype, name="v")
    g_t = graph.tensor([total, HO, K], data_type=g_dtype, name="g")
    beta_t = graph.tensor([total, HO], data_type=beta_dtype, name="beta")
    cu_t = graph.tensor([N + 1], data_type=cu_dtype, name="cu_seqlens")
    state0_t = None
    if state_dtype is not None:
        state_rows = N if state_pool_rows is None else state_pool_rows
        state0_t = graph.tensor([state_rows, HO, V, K], data_type=state_dtype, name="initial_state")
    state_indices_t = None
    if state_indices_dtype is not None:
        state_indices_t = graph.tensor([N], data_type=state_indices_dtype, name="state_indices")
    pool_ports = {"state_indices": state_indices_t} if state_indices_t is not None else {}
    composed_ports = {}
    if composed_rows is not None:
        composed_ports = dict(
            preceding_state_update=graph.tensor([composed_rows, HO, V, K], data_type=cudnn.data_type.FLOAT, name="preceding_state_update"),
            preceding_transition=graph.tensor([composed_rows, HO, K, K], data_type=cudnn.data_type.FLOAT, name="preceding_transition"),
        )
    a_log_t = None
    dt_bias_t = None
    if a_log_dtype is not None:
        a_log_t = graph.tensor([HO], data_type=a_log_dtype, name="a_log")
    if dt_bias_dtype is not None:
        dt_bias_t = graph.tensor([HO, K], data_type=dt_bias_dtype, name="dt_bias")
    O_t, fs_t, state_checkpoints_t, composed_t = graph.kda(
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
        scale=scale,
        output_final_state=output_final_state,
        use_qk_l2norm=use_qk_l2norm,
        batch_invariant=batch_invariant,
        use_beta_sigmoid=use_beta_sigmoid,
        allow_neg_eigval=allow_neg_eigval,
        safe_gate=safe_gate,
        gate_lower_bound=gate_lower_bound,
        gate_domain=None if gate_domain == "log" else gate_domain,
        overwrite_initial_state=overwrite_initial_state or None,
        checkpoint_every_n_tokens=checkpoint,
        checkpoint_after_block=checkpoint_after_block or None,
        output_context=output_context or None,
        enable_gate_decay_split=enable_gate_decay_split or None,
        name="kda",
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
def run_kda_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    cu_seqlens: torch.Tensor,
    scale: float,
    initial_state: Optional[torch.Tensor] = None,
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
    batch_invariant: bool = False,
    use_beta_sigmoid_in_kernel: bool = False,
    allow_neg_eigval: bool = False,
    safe_gate: bool = False,
    gate_lower_bound: Optional[float] = None,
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
    checkpoint_after_block: bool = False,
    output_context: bool = False,
    output_buffer: Optional[torch.Tensor] = None,
    enable_gate_decay_split: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Internal KDA forward over a cached single-node KDA pygraph in THD layout.

    When supplied, ``output_buffer`` is a disjoint, contiguous ``[total_tokens, HO, V]``
    destination with the dtype and device of Q. The returned ``o`` aliases this buffer.
    Returns ``(o, final_state, state_checkpoints, composed_initial_state, context)``.
    ``final_state`` and ``state_checkpoints`` are zero-size
    tensors when ``output_final_state`` is ``False`` /
    ``checkpoint_every_n_tokens`` is ``0``.
    ``final_state_out`` binds the final_state output to a caller buffer (the in-place op passes ``initial_state``);
    ``state_indices`` (int32 or int64 ``[N]``) makes ``initial_state`` a pool whose row ``state_indices[i]`` seeds sequence ``i``
    and receives its final state.  ``preceding_state_update`` / ``preceding_transition`` (fp32 ``[P, HO, V, K]`` /
    ``[P, HO, K, K]``, the forward summaries of the ``P`` preceding context-parallel ranks in rank order) are folded on
    the device into the one-row ``composed_initial_state`` (fp32 ``[1, HO, V, K]``, the fourth output) that the first
    local sequence starts from; the caller's ``initial_state`` row 0, when given, is the state beyond the farthest rank
    and the other rows stay the other sequences' starts (zero without one).  Zero-size without summaries, as with an
    empty ``P = 0`` pair.  ``output_context`` adds a fifth value, the uint8 context this forward leaves for the backward of
    the same tokens (zero-size without it, or when the plan keeps nothing).
    """
    total, H, K = q.shape
    HK = k.shape[1]
    HV, V = v.shape[1], v.shape[2]
    if HK not in (H, HV):
        raise ValueError(f"k head count ({HK}) must match q's ({H}) or v's ({HV})")
    HO = max(H, HV)
    N = cu_seqlens.shape[0] - 1
    device = q.device
    if cu_seqlens.dtype not in (torch.int32, torch.int64):
        raise ValueError(f"kimi_delta_attention: cu_seqlens must be int32 or int64; got {cu_seqlens.dtype}")
    if allow_neg_eigval and not use_beta_sigmoid_in_kernel:
        raise ValueError("kimi_delta_attention: allow_neg_eigval requires use_beta_sigmoid_in_kernel")
    cu = cu_seqlens
    check_dtype("g", g, (torch.float32, torch.bfloat16, torch.float16))
    check_dtype("beta", beta, (torch.float32, q.dtype))
    if safe_gate:
        if a_log is not None:
            check_dtype("a_log", a_log, (torch.float32, torch.bfloat16, torch.float16))
        if dt_bias is not None:
            check_dtype("dt_bias", dt_bias, (torch.float32, torch.bfloat16, torch.float16))
    elif a_log is not None or dt_bias is not None:
        raise ValueError("kimi_delta_attention: a_log/dt_bias require safe_gate=True")
    if gate_domain not in ("log", "linear"):
        raise ValueError(f"kimi_delta_attention: gate_domain must be 'log' or 'linear', got {gate_domain!r}")
    if gate_domain == "linear" and safe_gate:
        raise ValueError("kimi_delta_attention: gate_domain='linear' cannot combine with safe_gate=True")
    state_pool_rows = None
    if state_indices is not None:
        if initial_state is None:
            raise ValueError("kimi_delta_attention: state_indices selects rows of the initial_state pool, so initial_state is required")
        check_dtype("state_indices", state_indices, (torch.int32, torch.int64))
        if state_indices.dim() != 1 or state_indices.shape[0] != N:
            raise ValueError(f"kimi_delta_attention: state_indices must be [N] = [{N}]; got {tuple(state_indices.shape)}")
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
                "kimi_delta_attention: state_indices requires a pool of [HO, V, K] rows with unit K stride and 16-byte aligned, non-overlapping row, head and slot strides"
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
    ):
        if tensor is not None and tensor.device != device:
            raise ValueError(f"kimi_delta_attention: {tensor_name} must be on q's device ({device}); got {tensor.device}")
    state0 = initial_state if initial_state is not None else None
    composed_rows = check_composed_summaries(
        "kimi_delta_attention",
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
            raise ValueError("kimi_delta_attention: preceding summaries cannot combine with state_indices or overwrite_initial_state")
        composed = torch.empty(1, max(H, HV), V, K, dtype=torch.float32, device=device)
    state_out_dtype = state0.dtype if state0 is not None else torch.float32
    checkpoint = int(checkpoint_every_n_tokens)
    if checkpoint_dtype not in (None, torch.float32, q.dtype, torch.float8_e4m3fn, torch.float8_e5m2):
        raise ValueError(f"kimi_delta_attention: checkpoint_dtype must be None, torch.float32 or the io dtype ({q.dtype}), got {checkpoint_dtype}")
    if checkpoint_dtype is None:
        checkpoint_dtype = q.dtype
    if checkpoint_after_block and not checkpoint:
        raise ValueError(f"kimi_delta_attention: checkpoint_after_block requires checkpoint_every_n_tokens > 0")

    cache_key = make_fprop_cache_key(
        total,
        N,
        H,
        HK,
        HV,
        K,
        V,
        q.dtype,
        k.dtype,
        v.dtype,
        tuple(k.shape),
        tuple(v.shape),
        cu_seqlens.dtype,
        g.dtype,
        beta.dtype,
        state0.dtype if state0 is not None else None,
        scale,
        output_final_state,
        use_qk_l2norm_in_kernel,
        batch_invariant,
        use_beta_sigmoid_in_kernel,
        allow_neg_eigval,
        safe_gate,
        gate_lower_bound,
        gate_domain,
        a_log.dtype if a_log is not None else None,
        dt_bias.dtype if dt_bias is not None else None,
        checkpoint,
        checkpoint_dtype,
        device,
        plan_name,
        final_state_out is not None,
        state_pool_rows,
        composed_rows=composed_rows or None,
        checkpoint_after_block=bool(checkpoint_after_block),
        state_indices_dtype=state_indices.dtype if state_indices is not None else None,
    ) + (bool(output_context), bool(enable_gate_decay_split))
    cache = _graph_cache("fprop", fprop_cache)
    if cache_key not in cache:
        entry = build_fprop_graph(
            total,
            N,
            H,
            HK,
            HV,
            K,
            V,
            torch_dtype_to_cudnn(q.dtype),
            torch_dtype_to_cudnn(g.dtype),
            torch_dtype_to_cudnn(beta.dtype),
            torch_dtype_to_cudnn(state0.dtype) if state0 is not None else None,
            torch_dtype_to_cudnn(cu_seqlens.dtype),
            float(scale),
            bool(output_final_state),
            bool(use_qk_l2norm_in_kernel),
            bool(batch_invariant),
            bool(use_beta_sigmoid_in_kernel),
            bool(allow_neg_eigval),
            bool(safe_gate),
            float(gate_lower_bound) if gate_lower_bound is not None else None,
            str(gate_domain),
            checkpoint,
            checkpoint_dtype,
            a_log_dtype=torch_dtype_to_cudnn(a_log.dtype) if a_log is not None else None,
            dt_bias_dtype=torch_dtype_to_cudnn(dt_bias.dtype) if dt_bias is not None else None,
            overwrite_initial_state=final_state_out is not None,
            state_indices_dtype=torch_dtype_to_cudnn(state_indices.dtype) if state_indices is not None else None,
            state_pool_rows=state_pool_rows,
            composed_rows=composed_rows or None,
            checkpoint_after_block=bool(checkpoint_after_block),
            output_context=bool(output_context),
            enable_gate_decay_split=bool(enable_gate_decay_split),
        )
        select_plan(entry[0], plan_name)
        cache[cache_key] = entry

    graph, t = cache[cache_key]

    o = _output_or_empty(output_buffer, (total, HO, V), q)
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
    if composed_rows:
        variant_pack[t["preceding_state_update"]] = preceding_state_update
        variant_pack[t["preceding_transition"]] = preceding_transition
        variant_pack[t["composed_initial_state"]] = composed
    if a_log is not None:
        variant_pack[t["a_log"]] = a_log
    if dt_bias is not None:
        variant_pack[t["dt_bias"]] = dt_bias
    state_out_dtype = state0.dtype if state0 is not None else torch.float32
    final_state = torch.empty(0, dtype=state_out_dtype, device=device)
    if final_state_out is not None:
        final_state = final_state_out
        variant_pack[t["fs"]] = final_state
    elif output_final_state:
        final_state = torch.empty(N, HO, V, K, dtype=state_out_dtype, device=device)
        variant_pack[t["fs"]] = final_state
    state_checkpoints = torch.empty(0, dtype=q.dtype, device=device)
    if checkpoint > 0:
        total_checkpoints = max(total // checkpoint + (0 if checkpoint_after_block else N), 1)
        state_checkpoints = torch.empty(total_checkpoints, HO, V, K, dtype=checkpoint_dtype, device=device)
        variant_pack[t["state_checkpoints"]] = state_checkpoints
    workspace, handle = make_execution_resources(graph, device)
    context_out = torch.empty(graph.get_context_size() if output_context else 0, dtype=torch.uint8, device=device)
    execute_graph(graph, variant_pack, workspace, handle, context_out if context_out.numel() else None)
    return o, final_state, state_checkpoints, composed, context_out


@torch.library.custom_op("cudnn::kimi_delta_attention_fwd", mutates_args=())
def kda_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    cu_seqlens: torch.Tensor,
    scale: float,
    initial_state: Optional[torch.Tensor] = None,
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
    batch_invariant: bool = False,
    use_beta_sigmoid_in_kernel: bool = False,
    allow_neg_eigval: bool = False,
    safe_gate: bool = False,
    gate_lower_bound: Optional[float] = None,
    gate_domain: str = "log",
    a_log: Optional[torch.Tensor] = None,
    dt_bias: Optional[torch.Tensor] = None,
    checkpoint_every_n_tokens: int = 0,
    checkpoint_dtype: Optional[torch.dtype] = None,
    plan_name: Optional[str] = None,
    preceding_state_update: Optional[torch.Tensor] = None,
    preceding_transition: Optional[torch.Tensor] = None,
    checkpoint_after_block: bool = False,
    output_context: bool = False,
    enable_gate_decay_split: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Functional KDA forward: :func:`run_kda_fwd` with fresh outputs; the autograd formula registers below."""
    return run_kda_fwd(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        cu_seqlens=cu_seqlens,
        scale=scale,
        initial_state=initial_state,
        output_final_state=output_final_state,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        batch_invariant=batch_invariant,
        use_beta_sigmoid_in_kernel=use_beta_sigmoid_in_kernel,
        allow_neg_eigval=allow_neg_eigval,
        safe_gate=safe_gate,
        gate_lower_bound=gate_lower_bound,
        gate_domain=gate_domain,
        a_log=a_log,
        dt_bias=dt_bias,
        checkpoint_every_n_tokens=checkpoint_every_n_tokens,
        checkpoint_dtype=checkpoint_dtype,
        plan_name=plan_name,
        preceding_state_update=preceding_state_update,
        preceding_transition=preceding_transition,
        checkpoint_after_block=checkpoint_after_block,
        output_context=output_context,
        enable_gate_decay_split=enable_gate_decay_split,
    )


@torch.library.custom_op("cudnn::kimi_delta_attention_fwd_overwrite_state", mutates_args=("initial_state",))
def kda_fwd_overwrite_state(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    cu_seqlens: torch.Tensor,
    scale: float,
    initial_state: torch.Tensor,
    use_qk_l2norm_in_kernel: bool = False,
    batch_invariant: bool = False,
    use_beta_sigmoid_in_kernel: bool = False,
    allow_neg_eigval: bool = False,
    safe_gate: bool = False,
    gate_lower_bound: Optional[float] = None,
    gate_domain: str = "log",
    a_log: Optional[torch.Tensor] = None,
    dt_bias: Optional[torch.Tensor] = None,
    checkpoint_every_n_tokens: int = 0,
    checkpoint_dtype: Optional[torch.dtype] = None,
    plan_name: Optional[str] = None,
    state_indices: Optional[torch.Tensor] = None,
    output_final_state: bool = True,
    checkpoint_after_block: bool = False,
    enable_gate_decay_split: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """KDA forward whose final state overwrites ``initial_state``, the rows ``state_indices`` names when that int32 or int64 ``[N]``
    table addresses a state pool.  The engine runs the chain or the uncut schedule and
    never the split-K cut, so the state a sequence reads at its first chunk is the one it writes at its last.  Inference
    only: a mutating op registers no autograd formula.  Returns ``(o, state_checkpoints)``."""
    o, _, state_checkpoints, _, _ = run_kda_fwd(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        cu_seqlens=cu_seqlens,
        scale=scale,
        initial_state=initial_state,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        batch_invariant=batch_invariant,
        use_beta_sigmoid_in_kernel=use_beta_sigmoid_in_kernel,
        allow_neg_eigval=allow_neg_eigval,
        safe_gate=safe_gate,
        gate_lower_bound=gate_lower_bound,
        gate_domain=gate_domain,
        a_log=a_log,
        dt_bias=dt_bias,
        checkpoint_every_n_tokens=checkpoint_every_n_tokens,
        checkpoint_dtype=checkpoint_dtype,
        plan_name=plan_name,
        output_final_state=bool(output_final_state),
        final_state_out=initial_state if output_final_state else None,
        state_indices=state_indices,
        checkpoint_after_block=checkpoint_after_block,
        enable_gate_decay_split=enable_gate_decay_split,
    )
    return o, state_checkpoints


@kda_fwd.register_fake
def kda_fwd_fake(
    q,
    k,
    v,
    g,
    beta,
    cu_seqlens,
    scale,
    initial_state=None,
    output_final_state=False,
    use_qk_l2norm_in_kernel=False,
    batch_invariant=False,
    use_beta_sigmoid_in_kernel=False,
    allow_neg_eigval=False,
    safe_gate=False,
    gate_lower_bound=None,
    gate_domain="log",
    a_log=None,
    dt_bias=None,
    checkpoint_every_n_tokens=0,
    checkpoint_dtype=None,
    plan_name: Optional[str] = None,
    preceding_state_update=None,
    preceding_transition=None,
    checkpoint_after_block=False,
    output_context=False,
    enable_gate_decay_split=False,
):
    """Return FakeTensor-compatible output metadata for KDA forward."""
    total, H, K = q.shape
    HK = k.shape[1]
    HV, V = v.shape[1], v.shape[2]
    if HK not in (H, HV):
        raise ValueError(f"k head count ({HK}) must match q's ({H}) or v's ({HV})")
    HO = max(H, HV)
    N = cu_seqlens.shape[0] - 1
    if cu_seqlens.dtype not in (torch.int32, torch.int64):
        raise ValueError(f"kimi_delta_attention: cu_seqlens must be int32 or int64; got {cu_seqlens.dtype}")
    if allow_neg_eigval and not use_beta_sigmoid_in_kernel:
        raise ValueError("kimi_delta_attention: allow_neg_eigval requires use_beta_sigmoid_in_kernel")
    if gate_domain not in ("log", "linear"):
        raise ValueError(f"kimi_delta_attention: gate_domain must be 'log' or 'linear', got {gate_domain!r}")
    if gate_domain == "linear" and safe_gate:
        raise ValueError("kimi_delta_attention: gate_domain='linear' cannot combine with safe_gate=True")
    if initial_state is not None and initial_state.shape[0] != N:
        raise ValueError(f"initial_state must carry one state per sequence: got {initial_state.shape[0]} for {N} sequences")
    o = q.new_empty(total, HO, V)
    state_dtype = initial_state.dtype if initial_state is not None else torch.float32
    composed_rows = check_composed_summaries(
        "kimi_delta_attention", "preceding_state_update", "preceding_transition", preceding_state_update, preceding_transition, (HO, V, K), (HO, K, K), q.device
    )
    composed = q.new_empty((1, HO, V, K) if composed_rows else (0,), dtype=torch.float32)
    final = q.new_empty((N, HO, V, K) if output_final_state else (0,), dtype=state_dtype)
    if checkpoint_every_n_tokens > 0:
        total_checkpoints = max(total // int(checkpoint_every_n_tokens) + (0 if checkpoint_after_block else N), 1)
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


@kda_fwd_overwrite_state.register_fake
def kda_fwd_overwrite_state_fake(
    q,
    k,
    v,
    g,
    beta,
    cu_seqlens,
    scale,
    initial_state,
    use_qk_l2norm_in_kernel=False,
    batch_invariant=False,
    use_beta_sigmoid_in_kernel=False,
    allow_neg_eigval=False,
    safe_gate=False,
    gate_lower_bound=None,
    gate_domain="log",
    a_log=None,
    dt_bias=None,
    checkpoint_every_n_tokens=0,
    checkpoint_dtype=None,
    plan_name=None,
    state_indices=None,
    output_final_state=True,
    checkpoint_after_block=False,
    enable_gate_decay_split=False,
):
    """Return fake outputs for the in-place KDA forward custom op."""
    o, _, state_checkpoints, _, _ = kda_fwd_fake(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        cu_seqlens=cu_seqlens,
        scale=scale,
        initial_state=initial_state if state_indices is None else None,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        batch_invariant=batch_invariant,
        use_beta_sigmoid_in_kernel=use_beta_sigmoid_in_kernel,
        allow_neg_eigval=allow_neg_eigval,
        safe_gate=safe_gate,
        gate_lower_bound=gate_lower_bound,
        gate_domain=gate_domain,
        a_log=a_log,
        dt_bias=dt_bias,
        checkpoint_every_n_tokens=checkpoint_every_n_tokens,
        checkpoint_dtype=checkpoint_dtype,
        plan_name=plan_name,
        output_final_state=bool(output_final_state),
        checkpoint_after_block=checkpoint_after_block,
        enable_gate_decay_split=enable_gate_decay_split,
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
    gate_lower_bound=None,
    gate_domain="log",
    a_log_dtype=None,
    dt_bias_dtype=None,
    checkpoint_every_n_tokens=0,
    checkpoint_dtype=None,
    composed_rows=None,
    has_composed_state=False,
    input_context=False,
    checkpoint_after_block=False,
    context_from_forward=False,
):
    """Build a single-node KDA backward graph and its tensor placeholders."""
    graph = cudnn.pygraph()
    HO = max(H, HV)
    q_t = graph.tensor([total, H, K], data_type=io_dtype, name="q")
    k_t = graph.tensor([total, HK, K], data_type=io_dtype, name="k")
    v_t = graph.tensor([total, HV, V], data_type=io_dtype, name="v")
    g_t = graph.tensor([total, HO, K], data_type=g_dtype, name="g")
    beta_t = graph.tensor([total, HO], data_type=beta_dtype, name="beta")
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
    a_log_t = None
    dt_bias_t = None
    if a_log_dtype is not None:
        a_log_t = graph.tensor([HO], data_type=a_log_dtype, name="a_log")
    if dt_bias_dtype is not None:
        dt_bias_t = graph.tensor([HO, K], data_type=dt_bias_dtype, name="dt_bias")
    dQ_t, dK_t, dV_t, dG_t, dBeta_t, dstate0_t, dA_t, dDt_t = graph.kda_bwd(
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
        scale=scale,
        use_qk_l2norm=use_qk_l2norm,
        checkpoint_every_n_tokens=checkpoint_every_n_tokens or None,
        checkpoint_after_block=checkpoint_after_block or None,
        batch_invariant=batch_invariant,
        use_beta_sigmoid=use_beta_sigmoid or None,
        allow_neg_eigval=allow_neg_eigval or None,
        safe_gate=safe_gate or None,
        gate_lower_bound=gate_lower_bound,
        gate_domain=None if gate_domain == "log" else gate_domain,
        input_context=input_context or None,
        context_from_forward=context_from_forward or None,
        name="kda_bwd",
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
        a_log=a_log_t,
        dt_bias=dt_bias_t,
        dQ=dQ_t,
        dK=dK_t,
        dV=dV_t,
        dG=dG_t,
        dBeta=dBeta_t,
        dstate0=dstate0_t,
        d_a_log=dA_t,
        d_dt_bias=dDt_t,
        checkpoints=checkpoints_t,
        composed_initial_state=composed_state_t,
        **composed_ports,
    )


# ---------------------------------------------------------------------------
# Backward custom op
# ---------------------------------------------------------------------------


@cpp_launched
def run_kda_bwd(
    dO: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    cu_seqlens: torch.Tensor,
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
    gate_lower_bound: Optional[float] = None,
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
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Internal KDA backward over a cached single-node KDA_BWD pygraph in THD layout.

    ``state_checkpoints`` is the forward's state series (io dtype or fp32 at the forward's cadence); when given, the
    engine reuses io-dtype rows at the chunk cadence and regenerates the dense series from any other rows instead of
    running the checkpoint recompute pass.  ``following_state_grad`` / ``following_transition`` (fp32 ``[P, HO, V, K]`` /
    ``[P, HO, K, K]``, the backward summaries of the ``P`` following context-parallel ranks in rank order) are folded on
    the device into a one-row gradient state that the last local sequence starts from (the caller's ``d_final_state``
    row, when given, is the gradient beyond the farthest rank; every other sequence starts from its ``d_final_state``
    row, or zero).  ``composed_initial_state`` (fp32 ``[1, HO, V, K]``, the forward's fourth output) is the first local
    sequence's initial state under context parallelism, beside the caller's optional ``initial_state``.
    ``context`` is the backward summary's context over the same tokens (``output_context``), or with
    ``context_from_forward`` the one the forward of the same tokens left (its ``output_context``, prepared at the
    forward's ``checkpoint_every_n_tokens`` and ``batch_invariant``, which this call must be given); a zero-size tensor
    is none.  Returns ``(dq, dk, dv, dg, dbeta, d_initial_state, d_a_log, d_dt_bias)``.
    """
    return _run_kda_bwd_into(None, **locals())


def _run_kda_bwd_into(
    destinations,
    dO: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    cu_seqlens: torch.Tensor,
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
    gate_lower_bound: Optional[float] = None,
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
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Bind fresh outputs or the CP wrapper's disjoint, contiguous THD output slices."""
    total, H, K = q.shape
    if 0 in dO.stride():
        dO = dO.contiguous()
    check_dtype("dO", dO, q.dtype)
    if d_final_state is not None and 0 in d_final_state.stride():
        d_final_state = d_final_state.contiguous()
    HK = k.shape[1]
    HV, V = v.shape[1], v.shape[2]
    if HK not in (H, HV):
        raise ValueError(f"k head count ({HK}) must match q's ({H}) or v's ({HV})")
    HO = max(H, HV)
    N = cu_seqlens.shape[0] - 1
    device = q.device
    if cu_seqlens.dtype not in (torch.int32, torch.int64):
        raise ValueError(f"kimi_delta_attention: cu_seqlens must be int32 or int64; got {cu_seqlens.dtype}")
    if allow_neg_eigval and not use_beta_sigmoid_in_kernel:
        raise ValueError("kimi_delta_attention: allow_neg_eigval requires use_beta_sigmoid_in_kernel")
    cu = cu_seqlens
    check_dtype("g", g, (torch.float32, torch.bfloat16, torch.float16))
    check_dtype("beta", beta, (torch.float32, q.dtype))
    if safe_gate:
        if a_log is not None:
            check_dtype("a_log", a_log, (torch.float32, torch.bfloat16, torch.float16))
        if dt_bias is not None:
            check_dtype("dt_bias", dt_bias, (torch.float32, torch.bfloat16, torch.float16))
    elif a_log is not None or dt_bias is not None:
        raise ValueError("kimi_delta_attention: a_log/dt_bias require safe_gate=True")
    if gate_domain not in ("log", "linear"):
        raise ValueError(f"kimi_delta_attention: gate_domain must be 'log' or 'linear', got {gate_domain!r}")
    if gate_domain == "linear" and safe_gate:
        raise ValueError("kimi_delta_attention: gate_domain='linear' cannot combine with safe_gate=True")
    if initial_state is not None:
        check_dtype("initial_state", initial_state, (torch.float32, torch.bfloat16, torch.float16))
        if initial_state.shape[0] != N:
            raise ValueError(f"initial_state must carry one state per sequence: got {initial_state.shape[0]} for {N} sequences")
    dstate_dtype = initial_state.dtype if initial_state is not None else torch.float32
    if d_final_state is not None:
        check_dtype("d_final_state", d_final_state, (torch.float32, torch.bfloat16, torch.float16))
        if d_final_state.dtype != dstate_dtype:
            raise TypeError(f"kimi_delta_attention: d_final_state must be {dstate_dtype} (one state dtype per kernel)")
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
            raise ValueError(f"kimi_delta_attention: {tensor_name} must be on q's device ({device}); got {tensor.device}")
    state0 = initial_state if initial_state is not None else None
    dstate_in = d_final_state if d_final_state is not None else None
    composed_rows = check_composed_summaries(
        "kimi_delta_attention",
        "following_state_grad",
        "following_transition",
        following_state_grad,
        following_transition,
        (max(H, HV), V, K),
        (max(H, HV), K, K),
        device,
    )
    composed_state = check_composed_state("kimi_delta_attention", composed_initial_state, (max(H, HV), V, K), device)
    has_context = context is not None and context.numel() > 0

    cache_key = make_bprop_cache_key(
        total,
        N,
        H,
        HK,
        HV,
        K,
        V,
        q.dtype,
        k.dtype,
        v.dtype,
        dO.dtype,
        tuple(k.shape),
        tuple(v.shape),
        cu_seqlens.dtype,
        g.dtype,
        beta.dtype,
        state0.dtype if state0 is not None else None,
        dstate_in.dtype if dstate_in is not None else None,
        state_checkpoints.shape[0] if state_checkpoints is not None else None,
        state_checkpoints.dtype if state_checkpoints is not None else None,
        checkpoint_every_n_tokens,
        scale,
        use_qk_l2norm_in_kernel,
        batch_invariant,
        use_beta_sigmoid_in_kernel,
        allow_neg_eigval,
        safe_gate,
        gate_lower_bound,
        gate_domain,
        a_log.dtype if a_log is not None else None,
        dt_bias.dtype if dt_bias is not None else None,
        device,
        plan_name,
        composed_rows=composed_rows or None,
        composed_state=composed_state is not None,
        checkpoint_after_block=bool(checkpoint_after_block),
    ) + (has_context, has_context and bool(context_from_forward))
    cache = _graph_cache("bprop", bprop_cache)
    if cache_key not in cache:
        entry = build_bprop_graph(
            total,
            N,
            H,
            HK,
            HV,
            K,
            V,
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
            gate_lower_bound=float(gate_lower_bound) if gate_lower_bound is not None else None,
            gate_domain=str(gate_domain),
            a_log_dtype=torch_dtype_to_cudnn(a_log.dtype) if a_log is not None else None,
            dt_bias_dtype=torch_dtype_to_cudnn(dt_bias.dtype) if dt_bias is not None else None,
            checkpoint_every_n_tokens=int(checkpoint_every_n_tokens),
            checkpoint_dtype=torch_dtype_to_cudnn(state_checkpoints.dtype) if state_checkpoints is not None else None,
            composed_rows=composed_rows or None,
            has_composed_state=composed_state is not None,
            input_context=has_context,
            checkpoint_after_block=bool(checkpoint_after_block),
            context_from_forward=has_context and bool(context_from_forward),
        )
        select_plan(entry[0], plan_name)
        cache[cache_key] = entry

    graph, t = cache[cache_key]

    buffers = (None,) * 5 if destinations is None else destinations
    dq, dk, dv, dg, dbeta = (
        _output_or_empty(buffer, shape, like)
        for buffer, shape, like in zip(buffers, ((total, H, K), (total, HK, K), (total, HV, V), (total, HO, K), (total, HO)), (q, q, q, g, beta), strict=True)
    )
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
        variant_pack[t["a_log"]] = a_log
        d_a_log = torch.empty_like(a_log)
        variant_pack[t["d_a_log"]] = d_a_log
    if dt_bias is not None:
        variant_pack[t["dt_bias"]] = dt_bias
        d_dt_bias = torch.empty_like(dt_bias)
        variant_pack[t["d_dt_bias"]] = d_dt_bias
    workspace, handle = make_execution_resources(graph, device)
    context = check_context("kimi_delta_attention", context, graph, device) if has_context else None
    execute_graph(graph, variant_pack, workspace, handle, context)
    if dstate0 is None:
        dstate0 = torch.empty(0, dtype=dstate_dtype, device=device)
    return dq, dk, dv, dg, dbeta, dstate0, d_a_log, d_dt_bias


kda_bwd = torch.library.custom_op("cudnn::kimi_delta_attention_bwd", run_kda_bwd, mutates_args=())


@kda_bwd.register_fake
def kda_bwd_fake(
    dO,
    q,
    k,
    v,
    g,
    beta,
    cu_seqlens,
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
    gate_lower_bound=None,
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
):
    """Return FakeTensor-compatible output metadata for KDA backward."""
    dstate_dtype = initial_state.dtype if initial_state is not None else torch.float32
    if d_final_state is not None and d_final_state.dtype != dstate_dtype:
        raise TypeError(f"kimi_delta_attention: d_final_state must be {dstate_dtype} (one state dtype per kernel)")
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


def kda_setup_context(ctx, inputs, output):
    """Save KDA forward inputs and static options needed by autograd."""
    (
        q,
        k,
        v,
        g,
        beta,
        cu_seqlens,
        scale,
        initial_state,
        output_final_state,
        use_qk_l2norm_in_kernel,
        batch_invariant,
        use_beta_sigmoid_in_kernel,
        allow_neg_eigval,
        safe_gate,
        gate_lower_bound,
        gate_domain,
        a_log,
        dt_bias,
        checkpoint_every_n_tokens,
        checkpoint_dtype,
        plan_name,
        preceding_state_update,
        preceding_transition,
        checkpoint_after_block,
        output_context,
        _enable_gate_decay_split,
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
    ctx.scale = scale
    ctx.use_qk_l2norm_in_kernel = use_qk_l2norm_in_kernel
    ctx.batch_invariant = batch_invariant
    ctx.plan_name = plan_name
    ctx.use_beta_sigmoid_in_kernel = bool(use_beta_sigmoid_in_kernel)
    ctx.allow_neg_eigval = bool(allow_neg_eigval)
    ctx.safe_gate = bool(safe_gate)
    ctx.gate_lower_bound = gate_lower_bound
    ctx.gate_domain = str(gate_domain)
    ctx.set_materialize_grads(False)
    ctx.mark_non_differentiable(output[2], output[3], output[4])


def kda_backward(ctx, dO, dFinal, dstate_checkpoints, d_composed_initial_state, d_context, bwd=None):
    """Apply the registered first-order KDA backward formula; ``bwd`` replaces the raw backward op (the eager path)."""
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
        dO = torch.zeros(q.shape[0], max(q.shape[1], v.shape[1]), v.shape[2], dtype=q.dtype, device=q.device)
    dstate_in = dFinal if (dFinal is not None and dFinal.numel() > 0) else None
    dq, dk, dv, dg, dbeta, dstate0, d_a_log, d_dt_bias = (bwd or torch.ops.cudnn.kimi_delta_attention_bwd)(
        dO,
        q,
        k,
        v,
        g,
        beta,
        cu_seqlens,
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
        gate_lower_bound=ctx.gate_lower_bound,
        gate_domain=ctx.gate_domain,
        a_log=a_log,
        dt_bias=dt_bias,
        plan_name=ctx.plan_name,
        context=context,
        context_from_forward=ctx.context_from_forward,
    )
    return (
        dq,
        dk,
        dv,
        dg,
        dbeta,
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
    )


torch.library.register_autograd(
    "cudnn::kimi_delta_attention_fwd",
    kda_backward,
    setup_context=kda_setup_context,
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
    "scale",
    "initial_state",
    "output_final_state",
    "use_qk_l2norm_in_kernel",
    "batch_invariant",
    "use_beta_sigmoid_in_kernel",
    "allow_neg_eigval",
    "safe_gate",
    "gate_lower_bound",
    "gate_domain",
    "a_log",
    "dt_bias",
    "checkpoint_every_n_tokens",
    "checkpoint_dtype",
    "plan_name",
    "preceding_state_update",
    "preceding_transition",
    "checkpoint_after_block",
    "output_context",
    "enable_gate_decay_split",
)


class EagerKda(torch.autograd.Function):
    """``cudnn::kimi_delta_attention_fwd`` with its registered autograd formula (:func:`kda_setup_context`,
    :func:`kda_backward`), applied directly."""

    @staticmethod
    def forward(*args):
        return run_kda_fwd(**dict(zip(FWD_ARGS, args)))

    setup_context = staticmethod(kda_setup_context)

    @staticmethod
    def backward(ctx, *grads):
        # create_graph=True runs the backward with grad on: keep the op, whose missing double-backward formula raises when
        # differentiated (the eager body's outputs would silently carry no graph); a profile names the op's range, and a
        # trace or mode that started after the forward has to see the op
        return kda_backward(ctx, *grads, bwd=run_kda_bwd if eager_backward(grads) else None)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def kimi_delta_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    cu_seqlens: torch.Tensor,
    scale: Optional[float] = None,
    initial_state: Optional[torch.Tensor] = None,
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
    batch_invariant: bool = False,
    use_beta_sigmoid_in_kernel: bool = False,
    allow_neg_eigval: bool = False,
    safe_gate: bool = False,
    gate_lower_bound: Optional[float] = None,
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
    checkpoint_after_block: bool = False,
    output_context: bool = False,
    enable_gate_decay_split: bool = False,
):
    """Kimi Delta Attention (KDA) linear attention.

    THD layout (matches the graph-API KDA node):

        q: ``[total_tokens, H, K]``; k: ``[total_tokens, HK, K]`` (HK = H or
        HK = HV); v: ``[total_tokens, HV, V]``
        g: ``[total_tokens, HO, K]`` (per-key-channel log decay);
        beta: ``[total_tokens, HO]`` (scalar); cu_seqlens: ``[N+1]`` int32
        initial_state / final_state: ``[N, HO, V, K]``
        (``HO = max(H, HV)``, the gates, output, and state heads)

    A dense batch of N equal-length sequences is expressed as
    ``cu_seqlens = [0, T, 2T, ...]`` over the flattened tokens.

    Dtypes are kernel-native and strict (callers convert).  ``g`` is float32,
    bfloat16 or float16 and ``dG`` comes back in the same dtype.  ``beta`` and
    ``dBeta`` are float32 or the io dtype (raw logits of either dtype under
    ``use_beta_sigmoid_in_kernel``).  ``initial_state`` is float32 or bfloat16
    and ``final_state`` and the state gradients (``d_final_state``,
    ``d_initial_state``) follow it.

    FROST BF16 and FP16 paths retain FP32 projection residuals and apply beta
    in FP32 before rounding the Y operand once. Prep-fed paths already fold
    beta into their records and round only after the FP32 residual subtraction.
    This does not upgrade the MMA operands, chunk inverse, or checkpoint
    storage to FP32.

    The SM90 ``kda_hopper_cuda`` backward preserves ``P = Q_g^T dO`` in FP32
    through its addition into the FP32 recurrent state gradient. Its BF16
    Tensor Core inputs and other BF16 intermediates are unchanged. Relative
    to BF16 P storage, the backward workspace grows by 32 KiB per allocated
    64-token chunk slot per head; query the plan's workspace size when reusing
    caller-owned storage.

    Args:
        g: per-key-channel decay: log-space by default (``alpha = exp(g) in
            (0, 1]^K``), the linear decay ``alpha`` itself when
            ``gate_domain="linear"``, or raw pre-activation logits when
            ``safe_gate=True``.
        beta: per-token scalar write strength (float32 or the io dtype,
            post-sigmoid), or float32/io-dtype logits when
            ``use_beta_sigmoid_in_kernel=True``.
        cu_seqlens: ``[N+1]`` int32/int64 sequence boundaries over the packed tokens.
        scale: attention scale applied to ``q``. Defaults to ``1 / sqrt(K)``.
        initial_state: optional recurrent state (otherwise zero); float32 or
            bfloat16, and ``final_state`` comes back in the same dtype.
        output_final_state: if ``True``, also return the per-sequence state
            after the last token.
        use_qk_l2norm_in_kernel: if ``True``, L2-normalize the Q/K rows inside
            the kernel (the KDA model's feature map); if ``False``, pass Q/K
            as given (the caller owns their conditioning).
        batch_invariant: if ``True``, each sequence's results are bitwise
            independent of the batch composition (whole-sequence scheduling;
            disables split-K load balancing).
        overwrite_initial_state: if ``True``, ``final_state`` is written
            into the ``initial_state`` buffer, which is required and
            returned as the final state; the engine runs the chain or the
            uncut schedule and never the split-K cut, so the aliasing is
            race-free.  Inference only: the in-place op has no autograd
            formula.
        use_beta_sigmoid_in_kernel: apply ``sigmoid(beta)`` inside the kernel;
            the backward returns the raw-logit beta gradient.
        allow_neg_eigval: scale the fused beta sigmoid by 2, so the delta-rule
            operator ``I - beta k k^T`` can reach negative eigenvalues
            (a reflection rather than a projection). Requires
            ``use_beta_sigmoid_in_kernel``.
        safe_gate: interpret ``g`` through the safe-gate transform
            ``gate_lower_bound * sigmoid(exp(a_log) * (g + dt_bias))``.
            ``a_log`` and ``dt_bias`` are optional; an absent ``a_log`` is
            unit amplitude (``exp(a_log) = 1``), an absent ``dt_bias`` is zero
            bias, and an absent parameter gets no gradient. The backward
            returns the raw-logit ``g`` gradient plus the gradients of the
            parameters that were given. Passing either without
            ``safe_gate=True`` is an error.
        gate_lower_bound: safe-gate lower bound in log space (default -5.0).
        gate_domain: ``"log"`` (default): ``g`` holds ``ln(alpha)``;
            ``"linear"``: ``g`` holds ``alpha in (0, 1]^K`` (a 1e-10 floor is
            applied in-kernel) and ``dG`` comes back with respect to ``alpha``.
            Cannot combine with ``safe_gate``.
        a_log: ``[HO]`` safe-gate per-head log-amplitude (float32, bfloat16 or
            float16; ``d_a_log`` comes back in the same dtype), or ``None``
            for unit amplitude.
        dt_bias: ``[HO, K]`` safe-gate channel bias (float32, bfloat16 or
            float16; ``d_dt_bias`` comes back in the same dtype), or ``None``
            for zero bias.
        checkpoint_every_n_tokens: if ``> 0``, also return the per-chunk
            recurrent state series ``state_checkpoints`` (``[total_checkpoints, HO, V, K]``, dtype per ``checkpoint_dtype``,
            one entry per N tokens strictly before each sequence end; the
            FROST engine requires a positive multiple of the kernel chunk size, 16). The series is
            a non-differentiable dump.
        checkpoint_dtype: ``None`` stores io-dtype rows; ``torch.float32`` stores fp32 rows (the backward reuses io rows at the
            chunk cadence and regenerates the dense series from any other rows).
        checkpoint_after_block: if ``True``, row ``j`` of a sequence holds the state after ``(j + 1) * n`` tokens
            instead of the state before block ``j``: the incoming state is never stored, an aligned sequence end is
            stored and equals ``final_state``, ``floor(L / n)`` rows per sequence and ``T // n`` rows in all (the
            default series stores ``ceil(L / n)`` rows per sequence, row 0 the incoming state).  The backward does not
            seed from after-block rows; it recomputes the series as it does without checkpoints.

        plan_name: optionally pin one execution plan by name (the plan
            API's ``get_plan_name_at_index`` names, e.g. ``kda_frost``); a
            graph offering no such plan raises ``cudnnGraphNotSupportedError``.
        state_indices: optional ``[N]`` int32 or int64 table making ``initial_state`` a
            pool ``[N_pool, HO, V, K]``: sequence ``i`` reads row
            ``state_indices[i]`` and, under ``output_final_state``, writes its
            final state back to that row in place, so a serving stack keeps
            its paged state pool without a gather and scatter around the
            call.  Implies ``overwrite_initial_state``.  Forward only.

        preceding_state_update: context parallelism: the ``final_state`` outputs of
            :func:`kimi_delta_attention_summary` over the preceding ranks, stacked in
            rank order as fp32 ``[P, HO, V, K]`` (``P = 0`` for the first rank).
            The op folds them, with ``preceding_transition``, on the device into
            a one-row composed state (fp32 ``[1, HO, V, K]``) that sequence 0 of
            this rank, the one crossing the rank boundary, starts from; the other
            sequences start from their ``initial_state`` rows (zero without one)
            and the caller's row 0 enters the fold as the state beyond the
            farthest rank.  The op returns that row and the backward takes it
            back as ``composed_initial_state``; ``initial_state`` itself then
            gets no gradient.
        preceding_transition: the matching ``transition`` outputs, fp32
            ``[P, HO, K, K]``.
        output_context: also return, as the last value, the uint8 context this forward leaves
            for the backward of the same tokens: the piece transitions of a chained forward
            and, without ``checkpoint_every_n_tokens``, the states its pieces start from
            (zero-size when the plan keeps none).  Autograd gives it to the backward, which then
            does not recompute them; ``torch.ops.cudnn.kimi_delta_attention_bwd`` takes it as
            ``context`` with ``context_from_forward=True``.
        enable_gate_decay_split: allow the forward pass to skip history when the retained suffix
            attenuates incoming state below FP32 range. Requires in-kernel Q/K normalization,
            safe gating with a negative lower bound and sigmoid beta. Defaults to False (full history).
            Batch-invariant calls retain full history. SM90 fused CUDA can truncate a segment's history.
            On SM100, long single-wave FROST chains can skip private summary chunks only when beta
            doubling, checkpoints and context output are disabled. An unsuccessful probe can add overhead.

    Returns:
        ``(o, final_state)`` with ``o`` shaped ``[total_tokens, HO, V]``, or
        ``(o, final_state, state_checkpoints)`` when ``checkpoint_every_n_tokens > 0``, or
        ``(o, final_state, state_checkpoints, composed_initial_state)`` when
        ``preceding_state_update`` is given (the composed state is fp32
        ``[N, HO, V, K]``, the forward's starting state; pass it as
        ``initial_state`` to ``torch.ops.cudnn.kimi_delta_attention_bwd``).
        ``final_state`` is empty unless ``output_final_state=True``; under
        ``overwrite_initial_state`` or ``state_indices`` it is the caller's buffer.
        ``output_context`` appends the context.
    """
    if q.dim() != 3:
        raise ValueError("expected THD [total_tokens, heads, dim] tensors")
    if scale is None:
        scale = 1.0 / math.sqrt(q.shape[-1])
    if state_indices is not None and initial_state is None:
        raise ValueError("kimi_delta_attention: state_indices selects rows of the initial_state pool, so initial_state is required")
    if overwrite_initial_state or state_indices is not None:
        if initial_state is None:
            raise ValueError("kimi_delta_attention: overwrite_initial_state requires initial_state")
        if preceding_state_update is not None or preceding_transition is not None:
            raise ValueError("kimi_delta_attention: preceding summaries cannot combine with overwrite_initial_state or state_indices")
        if output_context:
            raise ValueError("kimi_delta_attention: output_context cannot combine with overwrite_initial_state or state_indices (inference only)")
        o, state_checkpoints = torch.ops.cudnn.kimi_delta_attention_fwd_overwrite_state(
            q,
            k,
            v,
            g,
            beta,
            cu_seqlens,
            float(scale),
            initial_state=initial_state,
            use_qk_l2norm_in_kernel=bool(use_qk_l2norm_in_kernel),
            batch_invariant=bool(batch_invariant),
            use_beta_sigmoid_in_kernel=bool(use_beta_sigmoid_in_kernel),
            allow_neg_eigval=bool(allow_neg_eigval),
            safe_gate=bool(safe_gate),
            gate_lower_bound=float(gate_lower_bound) if gate_lower_bound is not None else None,
            gate_domain=str(gate_domain),
            a_log=a_log,
            dt_bias=dt_bias,
            checkpoint_every_n_tokens=int(checkpoint_every_n_tokens),
            checkpoint_dtype=checkpoint_dtype,
            plan_name=plan_name,
            state_indices=state_indices,
            output_final_state=bool(output_final_state) or bool(overwrite_initial_state),
            checkpoint_after_block=bool(checkpoint_after_block),
            enable_gate_decay_split=bool(enable_gate_decay_split),
        )
        final_state = initial_state if (output_final_state or overwrite_initial_state) else initial_state.new_empty(0)
    else:
        args = (
            q,
            k,
            v,
            g,
            beta,
            cu_seqlens,
            float(scale),
            initial_state,
            bool(output_final_state),
            bool(use_qk_l2norm_in_kernel),
            bool(batch_invariant),
            bool(use_beta_sigmoid_in_kernel),
            bool(allow_neg_eigval),
            bool(safe_gate),
            float(gate_lower_bound) if gate_lower_bound is not None else None,
            str(gate_domain),
            a_log,
            dt_bias,
            int(checkpoint_every_n_tokens),
            checkpoint_dtype,
            plan_name,
            preceding_state_update,
            preceding_transition,
            bool(checkpoint_after_block),
            bool(output_context),
            bool(enable_gate_decay_split),
        )
        if not eager_dispatch(args):
            outputs = torch.ops.cudnn.kimi_delta_attention_fwd(*args)
        elif torch.is_grad_enabled() and any(a.requires_grad for a in args if isinstance(a, torch.Tensor)):
            outputs = EagerKda.apply(*args)
        else:
            outputs = run_kda_fwd(**dict(zip(FWD_ARGS, args)))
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
# KDA summary graph builder
# ---------------------------------------------------------------------------


def build_kda_summary_graph(
    total,
    N,
    HK,
    HV,
    HO,
    K,
    V,
    io_dtype,
    g_dtype,
    beta_dtype,
    state_dtype,
    cu_dtype,
    output_transition,
    use_qk_l2norm,
    batch_invariant,
    use_beta_sigmoid,
    allow_neg_eigval,
    safe_gate,
    gate_lower_bound,
    gate_domain,
    a_log_dtype=None,
    dt_bias_dtype=None,
):
    """Build a KDA forward-summary graph and its tensor placeholders."""
    graph = cudnn.pygraph()
    k_t = graph.tensor([total, HK, K], data_type=io_dtype, name="k")
    v_t = graph.tensor([total, HV, V], data_type=io_dtype, name="v")
    g_t = graph.tensor([total, HO, K], data_type=g_dtype, name="g")
    beta_t = graph.tensor([total, HO], data_type=beta_dtype, name="beta")
    cu_t = graph.tensor([N + 1], data_type=cu_dtype, name="cu_seqlens")
    state0_t = None
    if state_dtype is not None:
        state0_t = graph.tensor([N, HO, V, K], data_type=state_dtype, name="initial_state")
    a_log_t = None
    dt_bias_t = None
    if a_log_dtype is not None:
        a_log_t = graph.tensor([HO], data_type=a_log_dtype, name="a_log")
    if dt_bias_dtype is not None:
        dt_bias_t = graph.tensor([HO, K], data_type=dt_bias_dtype, name="dt_bias")
    fs_t, transition_t = graph.kda_summary(
        k=k_t,
        v=v_t,
        g=g_t,
        beta=beta_t,
        cu_seqlens=cu_t,
        initial_state=state0_t,
        a_log=a_log_t,
        dt_bias=dt_bias_t,
        output_transition=output_transition,
        use_qk_l2norm=use_qk_l2norm,
        batch_invariant=batch_invariant,
        use_beta_sigmoid=use_beta_sigmoid,
        allow_neg_eigval=allow_neg_eigval,
        safe_gate=safe_gate,
        gate_lower_bound=gate_lower_bound,
        gate_domain=None if gate_domain == "log" else gate_domain,
        name="kda_summary",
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
# KDA summary custom op
# ---------------------------------------------------------------------------


@cpp_launched
def run_kda_summary(
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    cu_seqlens: torch.Tensor,
    initial_state: Optional[torch.Tensor] = None,
    output_transition: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
    use_beta_sigmoid_in_kernel: bool = False,
    allow_neg_eigval: bool = False,
    safe_gate: bool = False,
    gate_lower_bound: Optional[float] = None,
    gate_domain: str = "log",
    a_log: Optional[torch.Tensor] = None,
    dt_bias: Optional[torch.Tensor] = None,
    batch_invariant: bool = False,
    plan_name: Optional[str] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Internal KDA summary over a cached single-node KDA_SUMMARY pygraph.  Returns ``(final_state,
    transition)`` float32, ``transition`` zero-size unless ``output_transition``."""
    total, HK, K = k.shape
    HV, V = v.shape[1], v.shape[2]
    HO = g.shape[1]
    if beta.shape[1] != HO:
        raise ValueError(f"kimi_delta_attention_summary: beta must carry HO = g's head count ({HO}); got {beta.shape[1]}")
    N = cu_seqlens.shape[0] - 1
    device = k.device
    if cu_seqlens.dtype not in (torch.int32, torch.int64):
        raise ValueError(f"kimi_delta_attention_summary: cu_seqlens must be int32 or int64; got {cu_seqlens.dtype}")
    if allow_neg_eigval and not use_beta_sigmoid_in_kernel:
        raise ValueError("kimi_delta_attention_summary: allow_neg_eigval requires use_beta_sigmoid_in_kernel")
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
        raise ValueError("kimi_delta_attention_summary: a_log/dt_bias require safe_gate=True")
    if gate_domain not in ("log", "linear"):
        raise ValueError(f"kimi_delta_attention_summary: gate_domain must be 'log' or 'linear', got {gate_domain!r}")
    if gate_domain == "linear" and safe_gate:
        raise ValueError("kimi_delta_attention_summary: gate_domain='linear' cannot combine with safe_gate=True")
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
            raise ValueError(f"kimi_delta_attention_summary: {tensor_name} must be on k's device ({device}); got {tensor.device}")
    state0 = initial_state if initial_state is not None else None

    cache_key = make_summary_cache_key(
        "kda_summary",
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
        gate_lower_bound=gate_lower_bound,
        gate_domain=gate_domain,
    )
    cache = _graph_cache("summary", summary_cache)
    if cache_key not in cache:
        entry = build_kda_summary_graph(
            total,
            N,
            HK,
            HV,
            HO,
            K,
            V,
            torch_dtype_to_cudnn(k.dtype),
            torch_dtype_to_cudnn(g.dtype),
            torch_dtype_to_cudnn(beta.dtype),
            torch_dtype_to_cudnn(state0.dtype) if state0 is not None else None,
            torch_dtype_to_cudnn(cu_seqlens.dtype),
            bool(output_transition),
            bool(use_qk_l2norm_in_kernel),
            bool(batch_invariant),
            bool(use_beta_sigmoid_in_kernel),
            bool(allow_neg_eigval),
            bool(safe_gate),
            float(gate_lower_bound) if gate_lower_bound is not None else None,
            str(gate_domain),
            a_log_dtype=torch_dtype_to_cudnn(a_log.dtype) if a_log is not None else None,
            dt_bias_dtype=torch_dtype_to_cudnn(dt_bias.dtype) if dt_bias is not None else None,
        )
        select_plan(entry[0], plan_name)
        cache[cache_key] = entry

    graph, t = cache[cache_key]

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
    execute_graph(graph, variant_pack, workspace, handle)
    return final_state, transition


kda_summary = torch.library.custom_op("cudnn::kimi_delta_attention_summary", run_kda_summary, mutates_args=())


@kda_summary.register_fake
def kda_summary_fake(
    k,
    v,
    g,
    beta,
    cu_seqlens,
    initial_state=None,
    output_transition=False,
    use_qk_l2norm_in_kernel=False,
    use_beta_sigmoid_in_kernel=False,
    allow_neg_eigval=False,
    safe_gate=False,
    gate_lower_bound=None,
    gate_domain="log",
    a_log=None,
    dt_bias=None,
    batch_invariant=False,
    plan_name: Optional[str] = None,
):
    """Return FakeTensor-compatible outputs for a KDA forward summary."""
    total, HK, K = k.shape
    HV, V = v.shape[1], v.shape[2]
    HO = g.shape[1]
    N = cu_seqlens.shape[0] - 1
    if cu_seqlens.dtype not in (torch.int32, torch.int64):
        raise ValueError(f"kimi_delta_attention_summary: cu_seqlens must be int32 or int64; got {cu_seqlens.dtype}")
    if allow_neg_eigval and not use_beta_sigmoid_in_kernel:
        raise ValueError("kimi_delta_attention_summary: allow_neg_eigval requires use_beta_sigmoid_in_kernel")
    if gate_domain not in ("log", "linear"):
        raise ValueError(f"kimi_delta_attention_summary: gate_domain must be 'log' or 'linear', got {gate_domain!r}")
    if gate_domain == "linear" and safe_gate:
        raise ValueError("kimi_delta_attention_summary: gate_domain='linear' cannot combine with safe_gate=True")
    if initial_state is not None and initial_state.shape[0] != N:
        raise ValueError(f"initial_state must carry one state per sequence: got {initial_state.shape[0]} for {N} sequences")
    final_state = k.new_empty((N, HO, V, K), dtype=torch.float32)
    transition = k.new_empty((N, HO, K, K) if output_transition else (0,), dtype=torch.float32)
    return final_state, transition


# ---------------------------------------------------------------------------
# KDA summary-bwd graph builder
# ---------------------------------------------------------------------------


def build_kda_summary_bwd_graph(
    total,
    N,
    HQ,
    HK,
    HV,
    HO,
    K,
    V,
    io_dtype,
    g_dtype,
    beta_dtype,
    dstate_dtype,
    cu_dtype,
    scale,
    use_qk_l2norm,
    batch_invariant,
    use_beta_sigmoid,
    allow_neg_eigval,
    safe_gate,
    gate_lower_bound,
    gate_domain,
    a_log_dtype=None,
    dt_bias_dtype=None,
    output_transition=False,
    output_context=False,
    checkpoint_every_n_tokens=0,
):
    """Build a KDA backward-summary graph and its tensor placeholders."""
    graph = cudnn.pygraph()
    q_t = graph.tensor([total, HQ, K], data_type=io_dtype, name="q")
    k_t = graph.tensor([total, HK, K], data_type=io_dtype, name="k")
    g_t = graph.tensor([total, HO, K], data_type=g_dtype, name="g")
    beta_t = graph.tensor([total, HO], data_type=beta_dtype, name="beta")
    dO_t = graph.tensor([total, HV, V], data_type=io_dtype, name="dO")
    cu_t = graph.tensor([N + 1], data_type=cu_dtype, name="cu_seqlens")
    d_final_state_t = None
    if dstate_dtype is not None:
        d_final_state_t = graph.tensor([N, HO, V, K], data_type=dstate_dtype, name="d_final_state")
    a_log_t = None
    dt_bias_t = None
    if a_log_dtype is not None:
        a_log_t = graph.tensor([HO], data_type=a_log_dtype, name="a_log")
    if dt_bias_dtype is not None:
        dt_bias_t = graph.tensor([HO, K], data_type=dt_bias_dtype, name="dt_bias")
    d_initial_state_t, transition_t = graph.kda_summary_bwd(
        q=q_t,
        k=k_t,
        g=g_t,
        beta=beta_t,
        cu_seqlens=cu_t,
        dO=dO_t,
        d_final_state=d_final_state_t,
        a_log=a_log_t,
        dt_bias=dt_bias_t,
        output_transition=output_transition,
        scale=scale,
        use_qk_l2norm=use_qk_l2norm,
        batch_invariant=batch_invariant,
        use_beta_sigmoid=use_beta_sigmoid,
        allow_neg_eigval=allow_neg_eigval,
        safe_gate=safe_gate,
        gate_lower_bound=gate_lower_bound,
        gate_domain=None if gate_domain == "log" else gate_domain,
        output_context=output_context or None,
        checkpoint_every_n_tokens=checkpoint_every_n_tokens or None,
        name="kda_summary_bwd",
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
# KDA summary-bwd custom op
# ---------------------------------------------------------------------------


@cpp_launched
def run_kda_summary_bwd(
    dO: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    cu_seqlens: torch.Tensor,
    scale: float,
    d_final_state: Optional[torch.Tensor] = None,
    output_transition: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
    use_beta_sigmoid_in_kernel: bool = False,
    allow_neg_eigval: bool = False,
    safe_gate: bool = False,
    gate_lower_bound: Optional[float] = None,
    gate_domain: str = "log",
    a_log: Optional[torch.Tensor] = None,
    dt_bias: Optional[torch.Tensor] = None,
    batch_invariant: bool = False,
    plan_name: Optional[str] = None,
    output_context: bool = False,
    checkpoint_every_n_tokens: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Internal KDA backward summary over a cached single-node KDA_SUMMARY_BWD pygraph.  Returns
    ``d_initial_state`` float32 ``[N, HO, V, K]`` (``G`` with no ``d_final_state``, the full ``dh0`` otherwise),
    ``transition`` float32 ``[N, HO, K, K]`` in the backward's stored-domain orientation (``M_buf^T``), zero-size unless
    ``output_transition``, and ``context``, the uint8 context for the backward over the same tokens, zero-size unless
    ``output_context``."""
    total, HQ, K = q.shape
    if output_context and not output_transition:
        raise ValueError("kimi_delta_attention_summary_bwd: output_context requires output_transition")
    HK = k.shape[1]
    HV, V = dO.shape[1], dO.shape[2]
    HO = g.shape[1]
    if beta.shape[1] != HO:
        raise ValueError(f"kimi_delta_attention_summary_bwd: beta must carry HO = g's head count ({HO}); got {beta.shape[1]}")
    N = cu_seqlens.shape[0] - 1
    device = dO.device
    if cu_seqlens.dtype not in (torch.int32, torch.int64):
        raise ValueError(f"kimi_delta_attention_summary_bwd: cu_seqlens must be int32 or int64; got {cu_seqlens.dtype}")
    if allow_neg_eigval and not use_beta_sigmoid_in_kernel:
        raise ValueError("kimi_delta_attention_summary_bwd: allow_neg_eigval requires use_beta_sigmoid_in_kernel")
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
        raise ValueError("kimi_delta_attention_summary_bwd: a_log/dt_bias require safe_gate=True")
    if gate_domain not in ("log", "linear"):
        raise ValueError(f"kimi_delta_attention_summary_bwd: gate_domain must be 'log' or 'linear', got {gate_domain!r}")
    if gate_domain == "linear" and safe_gate:
        raise ValueError("kimi_delta_attention_summary_bwd: gate_domain='linear' cannot combine with safe_gate=True")
    if d_final_state is not None:
        check_dtype("d_final_state", d_final_state, torch.float32)
        if tuple(d_final_state.shape) != (N, HO, V, K):
            raise ValueError(f"kimi_delta_attention_summary_bwd: d_final_state must be [N, HO, V, K] = [{N}, {HO}, {V}, {K}]; got {tuple(d_final_state.shape)}")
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
            raise ValueError(f"kimi_delta_attention_summary_bwd: {tensor_name} must be on dO's device ({device}); got {tensor.device}")

    cache_key = make_summary_cache_key(
        "kda_summary_bwd",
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
        gate_lower_bound=gate_lower_bound,
        gate_domain=gate_domain,
        scale=float(scale),
        d_final_state_dtype=d_final_state.dtype if d_final_state is not None else None,
        do_dtype=dO.dtype,
        do_shape=tuple(dO.shape),
        q_shape=tuple(q.shape),
    ) + (bool(output_context), int(checkpoint_every_n_tokens))
    cache = _graph_cache("summary", summary_cache)
    if cache_key not in cache:
        entry = build_kda_summary_bwd_graph(
            total,
            N,
            HQ,
            HK,
            HV,
            HO,
            K,
            V,
            torch_dtype_to_cudnn(k.dtype),
            torch_dtype_to_cudnn(g.dtype),
            torch_dtype_to_cudnn(beta.dtype),
            torch_dtype_to_cudnn(d_final_state.dtype) if d_final_state is not None else None,
            torch_dtype_to_cudnn(cu_seqlens.dtype),
            float(scale),
            bool(use_qk_l2norm_in_kernel),
            bool(batch_invariant),
            bool(use_beta_sigmoid_in_kernel),
            bool(allow_neg_eigval),
            bool(safe_gate),
            float(gate_lower_bound) if gate_lower_bound is not None else None,
            str(gate_domain),
            output_transition=bool(output_transition),
            a_log_dtype=torch_dtype_to_cudnn(a_log.dtype) if a_log is not None else None,
            dt_bias_dtype=torch_dtype_to_cudnn(dt_bias.dtype) if dt_bias is not None else None,
            output_context=bool(output_context),
            checkpoint_every_n_tokens=int(checkpoint_every_n_tokens),
        )
        select_plan(entry[0], plan_name)
        cache[cache_key] = entry

    graph, t = cache[cache_key]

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


kda_summary_bwd = torch.library.custom_op("cudnn::kimi_delta_attention_summary_bwd", run_kda_summary_bwd, mutates_args=())


@kda_summary_bwd.register_fake
def kda_summary_bwd_fake(
    dO,
    q,
    k,
    g,
    beta,
    cu_seqlens,
    scale,
    d_final_state=None,
    output_transition=False,
    use_qk_l2norm_in_kernel=False,
    use_beta_sigmoid_in_kernel=False,
    allow_neg_eigval=False,
    safe_gate=False,
    gate_lower_bound=None,
    gate_domain="log",
    a_log=None,
    dt_bias=None,
    batch_invariant=False,
    plan_name: Optional[str] = None,
    output_context=False,
    checkpoint_every_n_tokens=0,
):
    """Return FakeTensor-compatible outputs for a KDA backward summary."""
    HV, V = dO.shape[1], dO.shape[2]
    K = k.shape[2]
    HO = g.shape[1]
    N = cu_seqlens.shape[0] - 1
    if cu_seqlens.dtype not in (torch.int32, torch.int64):
        raise ValueError(f"kimi_delta_attention_summary_bwd: cu_seqlens must be int32 or int64; got {cu_seqlens.dtype}")
    if allow_neg_eigval and not use_beta_sigmoid_in_kernel:
        raise ValueError("kimi_delta_attention_summary_bwd: allow_neg_eigval requires use_beta_sigmoid_in_kernel")
    if gate_domain not in ("log", "linear"):
        raise ValueError(f"kimi_delta_attention_summary_bwd: gate_domain must be 'log' or 'linear', got {gate_domain!r}")
    if gate_domain == "linear" and safe_gate:
        raise ValueError("kimi_delta_attention_summary_bwd: gate_domain='linear' cannot combine with safe_gate=True")
    if d_final_state is not None and tuple(d_final_state.shape) != (N, HO, V, K):
        raise ValueError(f"kimi_delta_attention_summary_bwd: d_final_state must be [N, HO, V, K] = [{N}, {HO}, {V}, {K}]; got {tuple(d_final_state.shape)}")
    if output_context and not output_transition:
        raise ValueError("kimi_delta_attention_summary_bwd: output_context requires output_transition")
    d_initial_state = dO.new_empty((N, HO, V, K), dtype=torch.float32)
    transition = dO.new_empty((N, HO, K, K) if output_transition else (0,), dtype=torch.float32)
    context = dO.new_empty(torch.library.get_ctx().new_dynamic_size() if output_context else 0, dtype=torch.uint8)
    return d_initial_state, transition, context


# ---------------------------------------------------------------------------
# Summary autograd registration
# ---------------------------------------------------------------------------


torch.library.register_autograd(
    "cudnn::kimi_delta_attention_summary",
    summary_backward,
    setup_context=summary_setup_context,
)
torch.library.register_autograd(
    "cudnn::kimi_delta_attention_summary_bwd",
    summary_backward,
    setup_context=summary_setup_context,
)


# ---------------------------------------------------------------------------
# Summary public API
# ---------------------------------------------------------------------------


def kimi_delta_attention_summary(
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    cu_seqlens: torch.Tensor,
    *,
    initial_state: Optional[torch.Tensor] = None,
    use_qk_l2norm_in_kernel: bool = False,
    use_beta_sigmoid_in_kernel: bool = False,
    allow_neg_eigval: bool = False,
    safe_gate: bool = False,
    gate_lower_bound: Optional[float] = None,
    gate_domain: str = "log",
    a_log: Optional[torch.Tensor] = None,
    dt_bias: Optional[torch.Tensor] = None,
    batch_invariant: bool = False,
    plan_name: Optional[str] = None,
):
    """Kimi Delta Attention (KDA) per-span summary for context parallelism: the state-only pass over each sequence, returning
    ``(H, M)`` float32 with ``H`` ``[N, HO, V, K]`` the final state under ``initial_state`` (zero when ``None``) and ``M``
    ``[N, HO, K, K]`` the span transition in stored domain (``M_buf = M^T``), so that across spans ``X_final = X_init @
    M_buf + X_H`` and ``X_dh0 = X_dht @ M_buf^T + X_G``.  Both outputs are non-differentiable.  THD layout and gate
    semantics match :func:`kimi_delta_attention` (k ``[total_tokens, HK, K]``, v ``[total_tokens, HV, V]``, g
    ``[total_tokens, HO, K]`` per-key-channel log decay, beta ``[total_tokens, HO]``, cu_seqlens ``[N+1]``); ``initial_state`` is float32.

    For composition, request H with ``initial_state=None``; a seeded H already
    includes its boundary state's contribution.

    FROST BF16 and FP16 H/M projection accumulators, residual subtraction and
    beta multiplication remain FP32 until the Y operand is rounded once to the
    io dtype. Prep-fed summary paths already fold beta into their records and
    round only after the FP32 residual subtraction. MMA operands and the chunk
    inverse are not upgraded.

    On SM90, ``kda_summary_hopper_cuda`` computes H and M directly with FP32
    state operands and accumulation; M never reads V or ``initial_state``.
    Do not extract M by subtracting two ordinary KDA forwards: their BF16
    state MMA operands make that subtraction inaccurate. The SM90 summary
    accepts BF16 k/v, FP32 log gates, activated FP32 beta and FP32 state,
    equal head counts and K=V=128. Normalize k and activate gates/beta before
    calling; in-kernel normalization, safe gate and beta sigmoid are not
    supported on this route. INT32/INT64 packed offsets and nonnegative
    outer strides with a unit innermost stride are supported, including empty
    sequences. Outputs must not overlap inputs or each other. No workspace is
    needed by the engine; compilation occurs when the graph plan is built.
    The engine stages 16 tokens of keys and decay factors in shared memory
    for 16 state rows, preserving direct FP32 recurrence order without a
    global scratch buffer. This is not a tensor-core apply kernel. Warm the
    public op before CUDA Graph capture.
    The public wrapper allocates outputs; the graph engine only writes caller
    buffers, on the handle's execution stream. Keep all bindings alive until
    that stream finishes. Execute-time shape changes are rejected; offset
    values may change in-place between replays within the declared capacity.

    Args:
        use_beta_sigmoid_in_kernel: apply ``sigmoid(beta)`` in the kernel; ``beta`` then holds raw logits.
        safe_gate: ``g`` is read as ``gate_lower_bound * sigmoid(exp(a_log) * (g + dt_bias))``; ``a_log`` ``[HO]`` and
            ``dt_bias`` ``[HO, K]`` (fp32/bf16/fp16) default to unit amplitude / zero bias and require ``safe_gate=True``.
        gate_lower_bound: safe-gate lower bound in log space (default -5.0).
        gate_domain: ``"log"`` (``g = ln(alpha)``) or ``"linear"`` (``g = alpha in (0, 1]^K``, 1e-10 floor, ``dG`` with respect
            to ``alpha``); not with ``safe_gate``.
        plan_name: pin one execution plan by name (e.g. ``kda_summary_frost`` or ``kda_summary_hopper_cuda``).
    """
    if k.dim() != 3:
        raise ValueError("expected THD [total_tokens, heads, dim] tensors")
    final_state, transition = summary_dispatch(
        torch.ops.cudnn.kimi_delta_attention_summary,
        run_kda_summary,
        k,
        v,
        g,
        beta,
        cu_seqlens,
        initial_state=initial_state,
        output_transition=True,
        use_qk_l2norm_in_kernel=bool(use_qk_l2norm_in_kernel),
        use_beta_sigmoid_in_kernel=bool(use_beta_sigmoid_in_kernel),
        allow_neg_eigval=bool(allow_neg_eigval),
        safe_gate=bool(safe_gate),
        gate_lower_bound=float(gate_lower_bound) if gate_lower_bound is not None else None,
        gate_domain=str(gate_domain),
        a_log=a_log,
        dt_bias=dt_bias,
        batch_invariant=bool(batch_invariant),
        plan_name=plan_name,
    )
    return final_state, transition


def kimi_delta_attention_summary_bwd(
    q: torch.Tensor,
    k: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    dO: torch.Tensor,
    cu_seqlens: torch.Tensor,
    *,
    scale: Optional[float] = None,
    d_final_state: Optional[torch.Tensor] = None,
    output_transition: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
    use_beta_sigmoid_in_kernel: bool = False,
    allow_neg_eigval: bool = False,
    safe_gate: bool = False,
    gate_lower_bound: Optional[float] = None,
    gate_domain: str = "log",
    a_log: Optional[torch.Tensor] = None,
    dt_bias: Optional[torch.Tensor] = None,
    batch_invariant: bool = False,
    plan_name: Optional[str] = None,
    output_context: bool = False,
    checkpoint_every_n_tokens: int = 0,
):
    """Kimi Delta Attention (KDA) per-span backward summary for context parallelism: the reverse state-gradient recurrence
    over each sequence, returning ``G`` ``[N, HO, V, K]`` float32, the incoming state gradient ``d_initial_state`` under
    ``d_final_state`` (the pure summary term with ``None``, the full ``dh0`` otherwise), and with ``output_transition=True``
    also ``transition`` ``[N, HO, K, K]`` float32, the span transition in the backward's stored-domain orientation
    (``M_buf^T``) so that ``X_dh0 = X_dht @ transition + X_G``.  The outputs are non-differentiable.  THD layout and gate
    semantics match :func:`kimi_delta_attention` (q ``[total_tokens, HQ, K]``, k ``[total_tokens, HK, K]``, g
    ``[total_tokens, HO, K]``, beta ``[total_tokens, HO]``, dO ``[total_tokens, HO, V]`` in the io dtype, cu_seqlens
    ``[N+1]``); ``d_final_state`` is float32 ``[N, HO, V, K]``.

    On SM90, ``kda_summary_hopper_cuda`` uses a direct FP32 reverse recurrence
    with the same dtype, dimension, layout and activation restrictions as
    :func:`kimi_delta_attention_summary`. Q and dO must be BF16. Its transition
    is independent of Q, dO and ``d_final_state``; it represents the transpose
    of the forward summary's transition (within FP32 rounding). This route
    does not produce a backward context or state checkpoints. It computes
    only the state-gradient summary, not dQ/dK/dV/dG/dBeta, and is not an
    autograd implementation for the summary operation itself.

    With ``output_transition=False``, an eligible SM90 graph automatically
    prefers a state-only reverse summary for packed context-parallel callers
    that already own the forward span transition. It accepts only BF16 K=V=128
    inputs with equal head counts, int32 ``cu_seqlens``,
    ``batch_invariant=True``, and no ``d_final_state``. The plan runs the same
    chunk-parallel reverse scan as the ordinary Hopper KDA backward, so its G
    output is bitwise equal to that backward's ``d_initial_state``; it does not
    have the direct-FP32 summary's arithmetic. It stops before
    dQ/dK/dV/dG/dBeta and omits the unused forward scan CTAs. Unsupported graphs
    fall through to another G-only summary provider. The caller-owned workspace
    is sized by ``graph.get_workspace_size()`` and may be large; the plan
    allocates no hidden storage. A complete CUDA toolkit selected by
    ``CUDA_HOME`` may be required.
    Args:
        scale: attention scale applied to ``q``; defaults to ``1 / sqrt(K)``.
        use_beta_sigmoid_in_kernel: apply ``sigmoid(beta)`` in the kernel; ``beta`` then holds raw logits.
        safe_gate: ``g`` is read as ``gate_lower_bound * sigmoid(exp(a_log) * (g + dt_bias))``; ``a_log`` ``[HO]`` and
            ``dt_bias`` ``[HO, K]`` (fp32/bf16/fp16) default to unit amplitude / zero bias and require ``safe_gate=True``.
        gate_lower_bound: safe-gate lower bound in log space (default -5.0).
        gate_domain: ``"log"`` (``g = ln(alpha)``) or ``"linear"`` (``g = alpha in (0, 1]^K``, 1e-10 floor, ``dG`` with respect
            to ``alpha``); not with ``safe_gate``.
        plan_name: optionally pin one execution plan for testing or tuning; normal calls should leave this unset so
            unsupported state-only graphs can fall through to another summary provider.
        output_context: with ``output_transition``, also return the backward's context as a third value, for
            ``torch.ops.cudnn.kimi_delta_attention_bwd(..., context=context)``; prepared at ``checkpoint_every_n_tokens``, which must
            equal the backward's.
    """
    if q.dim() != 3:
        raise ValueError("expected THD [total_tokens, heads, dim] tensors")
    if scale is None:
        scale = 1.0 / math.sqrt(q.shape[-1])
    d_initial_state, transition, context = summary_dispatch(
        torch.ops.cudnn.kimi_delta_attention_summary_bwd,
        run_kda_summary_bwd,
        dO,
        q,
        k,
        g,
        beta,
        cu_seqlens,
        float(scale),
        d_final_state=d_final_state,
        use_qk_l2norm_in_kernel=bool(use_qk_l2norm_in_kernel),
        use_beta_sigmoid_in_kernel=bool(use_beta_sigmoid_in_kernel),
        allow_neg_eigval=bool(allow_neg_eigval),
        safe_gate=bool(safe_gate),
        gate_lower_bound=float(gate_lower_bound) if gate_lower_bound is not None else None,
        gate_domain=str(gate_domain),
        a_log=a_log,
        dt_bias=dt_bias,
        batch_invariant=bool(batch_invariant),
        output_transition=bool(output_transition),
        plan_name=plan_name,
        output_context=bool(output_context),
        checkpoint_every_n_tokens=int(checkpoint_every_n_tokens),
    )
    if output_context:
        return d_initial_state, transition, context
    return (d_initial_state, transition) if output_transition else d_initial_state
