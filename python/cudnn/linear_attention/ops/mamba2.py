# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
PyTorch custom operator for the Mamba-2 state space duality (SSD) layer.

Mamba-2 is the gated delta rule without the erase term, with one per-token scalar dt
playing both the decay and the write strength:

    dt_t  = clamp(softplus(dt_raw_t + dt_bias_h), dt_min, dt_max),
    S_t   = exp(A_h dt_t) S_{t-1} + dt_t B_t^T x_t,
    y_t   = C_t S_t + D_h x_t              (* z_t sigmoid(z_t) when the z gate is fused),

where ``S_t`` is the recurrent state ``[N, P]`` (``N`` the state dimension, ``P`` the
head dimension), ``A_h < 0`` a per-head decay rate, ``D`` a per-head or per-channel skip,
and ``B`` / ``C`` grouped over ``G`` groups of the ``H`` heads.

Layout follows the graph-API MAMBA2 node (THD), token-packed ``[total_tokens, heads, dim]``
tensors plus ``cu_seqlens`` sequence boundaries.  In the node's vocabulary ``C`` is ``q``,
``B`` is ``k``, ``x`` is ``v``, ``dt`` is ``g`` and ``A`` is ``a``.

The op is a thin adapter over the graph API; forward and backward execute cached
single-node ``MAMBA2`` / ``MAMBA2_BWD`` pygraphs.  Engine selection happens at graph
planning time over the manifest's python engines (``Mamba2FrostEngine`` on
SM100 / SM103 / SM107).  Registered through ``torch.library.custom_op`` so it composes
with autograd, ``torch.compile``, and DDP.

Graph caching ensures cuDNN graphs are built once per unique configuration and reused
across calls.
"""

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
    select_plan,
    summary_dispatch,
    torch_dtype_to_cudnn,
)

# ---------------------------------------------------------------------------
# Module-level state
# ---------------------------------------------------------------------------


fprop_cache: Dict[tuple, tuple] = {}
bprop_cache: Dict[tuple, tuple] = {}
summary_cache: Dict[tuple, tuple] = {}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def check_dtype(name, t, want) -> None:
    wants = want if isinstance(want, tuple) else (want,)
    if t.dtype not in wants:
        names = " or ".join(str(w) for w in wants)
        raise TypeError(f"mamba2: {name} must be {names} (kernel-native; callers convert), got {t.dtype}")


def make_fprop_cache_key(
    total,
    N,
    H,
    G,
    K,
    V,
    io_dtype,
    cu_dtype,
    g_dtype,
    a_dtype,
    dt_bias_dtype,
    d_dtype,
    d_per_channel,
    z_dtype,
    state_dtype,
    output_final_state,
    output_pre_gate,
    batch_invariant,
    checkpoint,
    dt_softplus,
    dt_min,
    dt_max,
    device,
    plan_name,
    overwrite_initial_state,
    state_pool_rows=None,
    checkpoint_dtype=None,
    composed_rows=None,
    checkpoint_after_block=False,
    state_indices_dtype=None,
):
    return (
        "fprop",
        total,
        N,
        H,
        G,
        K,
        V,
        io_dtype,
        cu_dtype,
        g_dtype,
        a_dtype,
        dt_bias_dtype,
        d_dtype,
        bool(d_per_channel),
        z_dtype,
        state_dtype,
        bool(output_final_state),
        bool(output_pre_gate),
        bool(batch_invariant),
        checkpoint,
        bool(dt_softplus),
        float(dt_min),
        float(dt_max),
        device,
        plan_name,
        bool(overwrite_initial_state),
        state_pool_rows,
        checkpoint_dtype,
        composed_rows,
        bool(checkpoint_after_block),
        state_indices_dtype,
    )


# ---------------------------------------------------------------------------
# Forward graph builder
# ---------------------------------------------------------------------------


def build_fprop_graph(
    total,
    N,
    H,
    G,
    K,
    V,
    io_dtype,
    g_dtype,
    a_dtype,
    dt_bias_dtype,
    d_dtype,
    d_per_channel,
    z_dtype,
    state_dtype,
    cu_dtype,
    output_final_state,
    output_pre_gate,
    batch_invariant,
    checkpoint,
    dt_softplus,
    dt_min,
    dt_max,
    overwrite_initial_state=False,
    state_indices_dtype=None,
    state_pool_rows=None,
    checkpoint_dtype=None,
    composed_rows=None,
    checkpoint_after_block=False,
    output_context=False,
):
    graph = cudnn.pygraph()
    q_t = graph.tensor([total, G, K], data_type=io_dtype, name="q")
    k_t = graph.tensor([total, G, K], data_type=io_dtype, name="k")
    v_t = graph.tensor([total, H, V], data_type=io_dtype, name="v")
    g_t = graph.tensor([total, H], data_type=g_dtype, name="g")
    a_t = graph.tensor([H], data_type=a_dtype, name="a")
    cu_t = graph.tensor([N + 1], data_type=cu_dtype, name="cu_seqlens")
    state0_t = None
    if state_dtype is not None:
        state_rows = N if state_pool_rows is None else state_pool_rows
        state0_t = graph.tensor([state_rows, H, V, K], data_type=state_dtype, name="initial_state")
    state_indices_t = None
    if state_indices_dtype is not None:
        state_indices_t = graph.tensor([N], data_type=state_indices_dtype, name="state_indices")
    pool_ports = {"state_indices": state_indices_t} if state_indices_t is not None else {}
    composed_ports = {}
    if composed_rows is not None:
        composed_ports = dict(
            preceding_state_update=graph.tensor([composed_rows, H, V, K], data_type=cudnn.data_type.FLOAT, name="preceding_state_update"),
            preceding_transition=graph.tensor([composed_rows, H], data_type=cudnn.data_type.FLOAT, name="preceding_transition"),
        )
    dt_bias_t = None
    if dt_bias_dtype is not None:
        dt_bias_t = graph.tensor([H], data_type=dt_bias_dtype, name="dt_bias")
    d_t = None
    if d_dtype is not None:
        d_t = graph.tensor([H, V] if d_per_channel else [H], data_type=d_dtype, name="d")
    z_t = None
    if z_dtype is not None:
        z_t = graph.tensor([total, H, V], data_type=z_dtype, name="z")
    O_t, fs_t, state_checkpoints_t, o_pre_t, composed_t = graph.mamba2(
        q=q_t,
        k=k_t,
        v=v_t,
        g=g_t,
        a=a_t,
        cu_seqlens=cu_t,
        initial_state=state0_t,
        **pool_ports,
        **composed_ports,
        dt_bias=dt_bias_t,
        d=d_t,
        z=z_t,
        output_final_state=output_final_state,
        checkpoint_every_n_tokens=checkpoint,
        checkpoint_after_block=checkpoint_after_block or None,
        dt_softplus=dt_softplus,
        dt_min=dt_min,
        dt_max=None if dt_max == float("inf") else dt_max,
        output_pre_gate=output_pre_gate or None,
        batch_invariant=batch_invariant,
        overwrite_initial_state=overwrite_initial_state or None,
        output_context=output_context or None,
        name="mamba2",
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
        a=a_t,
        cu=cu_t,
        state0=state0_t,
        state_indices=state_indices_t,
        dt_bias=dt_bias_t,
        d=d_t,
        z=z_t,
        O=O_t,
        fs=fs_t,
        state_checkpoints=state_checkpoints_t,
        O_pre=o_pre_t,
        composed_initial_state=composed_t,
        **composed_ports,
    )


# ---------------------------------------------------------------------------
# Forward custom op
# ---------------------------------------------------------------------------


@cpp_launched
def run_mamba2_fwd(
    x: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    cu_seqlens: torch.Tensor,
    D: Optional[torch.Tensor] = None,
    dt_bias: Optional[torch.Tensor] = None,
    z: Optional[torch.Tensor] = None,
    initial_state: Optional[torch.Tensor] = None,
    output_final_state: bool = False,
    output_pre_gate: bool = False,
    checkpoint_every_n_tokens: int = 0,
    dt_softplus: bool = True,
    dt_min: float = 0.0,
    dt_max: Optional[float] = None,
    batch_invariant: bool = False,
    plan_name: Optional[str] = None,
    final_state_out: Optional[torch.Tensor] = None,
    state_indices: Optional[torch.Tensor] = None,
    checkpoint_dtype: Optional[torch.dtype] = None,
    preceding_state_update: Optional[torch.Tensor] = None,
    preceding_transition: Optional[torch.Tensor] = None,
    checkpoint_after_block: bool = False,
    output_context: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Internal Mamba-2 forward over a cached single-node MAMBA2 pygraph in THD layout.

    Returns ``(y, final_state, state_checkpoints, y_pre, composed_initial_state)``; ``final_state`` /
    ``state_checkpoints`` / ``y_pre`` are zero-size tensors when ``output_final_state`` is ``False`` /
    ``checkpoint_every_n_tokens`` is ``0`` / ``output_pre_gate`` is ``False`` or ``z`` is absent.  ``final_state_out``
    binds the final_state output to a caller buffer (the in-place op passes ``initial_state``); ``state_indices`` (int32 or int64
    ``[N]``) makes ``initial_state`` a pool whose row ``state_indices[i]`` seeds sequence ``i`` and receives its final
    state.  ``checkpoint_dtype`` is the checkpoint row dtype: ``None`` (the io dtype) or ``torch.float32``.
    ``preceding_state_update`` / ``preceding_transition`` (fp32 ``[P, H, P_dim, N_dim]`` / ``[P, H]``, the forward
    summaries of the ``P`` preceding context-parallel ranks in rank order) are folded on the device into the one-row
    ``composed_initial_state`` (fp32 ``[1, H, P_dim, N_dim]``) that the first local sequence starts from; the caller's
    ``initial_state`` row 0, when given, is the state beyond the farthest rank and the other rows stay the other
    sequences' starts (zero without one).  Zero-size without summaries, as with an empty ``P = 0`` pair.
    ``output_context`` adds a sixth value, the uint8 context this forward leaves for the backward of the same tokens
    (zero-size without it, or when the plan keeps nothing).
    """
    total, H, V = x.shape
    G, K = C.shape[1], C.shape[2]
    if B.shape != C.shape:
        raise ValueError(f"mamba2: B and C must share one head count and shape; got {tuple(B.shape)} and {tuple(C.shape)}")
    if H % G != 0:
        raise ValueError(f"mamba2: the head count ({H}) must be a multiple of the B / C group count ({G})")
    if dt.shape != (total, H):
        raise ValueError(f"mamba2: dt must be [total_tokens, H] = [{total}, {H}]; got {tuple(dt.shape)}")
    if A.shape != (H,):
        raise ValueError(f"mamba2: A must be [H] = [{H}]; got {tuple(A.shape)}")
    N = cu_seqlens.shape[0] - 1
    device = x.device
    if cu_seqlens.dtype not in (torch.int32, torch.int64):
        raise ValueError(f"mamba2: cu_seqlens must be int32 or int64; got {cu_seqlens.dtype}")
    check_dtype("x", x, (torch.float16, torch.bfloat16))
    check_dtype("B", B, x.dtype)
    check_dtype("C", C, x.dtype)
    check_dtype("dt", dt, (torch.float32, torch.bfloat16, torch.float16))
    check_dtype("A", A, (torch.float32, torch.bfloat16, torch.float16))
    if dt_bias is not None:
        check_dtype("dt_bias", dt_bias, (torch.float32, torch.bfloat16, torch.float16))
        if dt_bias.shape != (H,):
            raise ValueError(f"mamba2: dt_bias must be [H] = [{H}]; got {tuple(dt_bias.shape)}")
    if D is not None:
        check_dtype("D", D, (torch.float32, torch.bfloat16, torch.float16))
        if D.shape not in ((H,), (H, V)):
            raise ValueError(f"mamba2: D must be [H] or [H, P] = [{H}] / [{H}, {V}]; got {tuple(D.shape)}")
    if z is not None:
        check_dtype("z", z, x.dtype)
        if z.shape != x.shape:
            raise ValueError(f"mamba2: z must match x's shape {tuple(x.shape)}; got {tuple(z.shape)}")
    dt_max_value = float("inf") if dt_max is None else float(dt_max)
    if float(dt_min) > dt_max_value:
        raise ValueError(f"mamba2: dt_min ({dt_min}) must not exceed dt_max ({dt_max_value})")
    state_pool_rows = None
    if state_indices is not None:
        if initial_state is None:
            raise ValueError("mamba2: state_indices selects rows of the initial_state pool, so initial_state is required")
        check_dtype("state_indices", state_indices, (torch.int32, torch.int64))
        if state_indices.dim() != 1 or state_indices.shape[0] != N:
            raise ValueError(f"mamba2: state_indices must be [N] = [{N}]; got {tuple(state_indices.shape)}")
        state_strides = initial_state.stride()
        state_align = 16 // initial_state.element_size()
        if (
            state_strides[3] != 1
            or any(stride % state_align for stride in state_strides[:3])
            or state_strides[2] < K
            or state_strides[1] < V * state_strides[2]
            or state_strides[0] < H * state_strides[1]
        ):
            raise ValueError(
                "mamba2: state_indices requires a pool of [H, P, N] rows with unit K stride and 16-byte aligned, non-overlapping row, head and slot strides"
            )
        state_pool_rows = int(initial_state.shape[0])
    if initial_state is not None:
        check_dtype("initial_state", initial_state, (torch.float32, torch.bfloat16, torch.float16, torch.float8_e4m3fn, torch.float8_e5m2))
        if state_indices is None and initial_state.shape[0] != N:
            raise ValueError(f"initial_state must carry one state per sequence: got {initial_state.shape[0]} for {N} sequences")
    for tensor_name, tensor in (
        ("dt", dt),
        ("A", A),
        ("B", B),
        ("C", C),
        ("cu_seqlens", cu_seqlens),
        ("D", D),
        ("dt_bias", dt_bias),
        ("z", z),
        ("initial_state", initial_state),
        ("state_indices", state_indices),
    ):
        if tensor is not None and tensor.device != device:
            raise ValueError(f"mamba2: {tensor_name} must be on x's device ({device}); got {tensor.device}")
    state0 = initial_state if initial_state is not None else None
    composed_rows = check_composed_summaries(
        "mamba2", "preceding_state_update", "preceding_transition", preceding_state_update, preceding_transition, (H, V, K), (H,), device
    )
    composed = torch.empty(0, dtype=torch.float32, device=device)
    if composed_rows:
        if state_indices is not None or final_state_out is not None:
            raise ValueError("mamba2: preceding summaries cannot combine with state_indices or overwrite_initial_state")
        composed = torch.empty(1, H, V, K, dtype=torch.float32, device=device)
    state_out_dtype = state0.dtype if state0 is not None else torch.float32
    checkpoint = int(checkpoint_every_n_tokens)
    if checkpoint_dtype not in (None, torch.float32, x.dtype, torch.float8_e4m3fn, torch.float8_e5m2):
        raise ValueError(f"mamba2: checkpoint_dtype must be None, torch.float32 or the io dtype ({x.dtype}), got {checkpoint_dtype}")
    if checkpoint_dtype is None:
        checkpoint_dtype = x.dtype
    if checkpoint_after_block and not checkpoint:
        raise ValueError("mamba2: checkpoint_after_block requires checkpoint_every_n_tokens > 0")
    want_pre = bool(output_pre_gate) and z is not None
    cache_key = make_fprop_cache_key(
        total,
        N,
        H,
        G,
        K,
        V,
        x.dtype,
        cu_seqlens.dtype,
        dt.dtype,
        A.dtype,
        dt_bias.dtype if dt_bias is not None else None,
        D.dtype if D is not None else None,
        D is not None and D.dim() == 2,
        z.dtype if z is not None else None,
        state0.dtype if state0 is not None else None,
        output_final_state,
        want_pre,
        batch_invariant,
        checkpoint,
        dt_softplus,
        dt_min,
        dt_max_value,
        device,
        plan_name,
        final_state_out is not None,
        state_pool_rows,
        checkpoint_dtype,
        composed_rows or None,
        checkpoint_after_block=bool(checkpoint_after_block),
        state_indices_dtype=state_indices.dtype if state_indices is not None else None,
    ) + (bool(output_context),)
    if cache_key not in fprop_cache:
        built = build_fprop_graph(
            total,
            N,
            H,
            G,
            K,
            V,
            torch_dtype_to_cudnn(x.dtype),
            torch_dtype_to_cudnn(dt.dtype),
            torch_dtype_to_cudnn(A.dtype),
            torch_dtype_to_cudnn(dt_bias.dtype) if dt_bias is not None else None,
            torch_dtype_to_cudnn(D.dtype) if D is not None else None,
            D is not None and D.dim() == 2,
            torch_dtype_to_cudnn(z.dtype) if z is not None else None,
            torch_dtype_to_cudnn(state0.dtype) if state0 is not None else None,
            torch_dtype_to_cudnn(cu_seqlens.dtype),
            bool(output_final_state),
            want_pre,
            bool(batch_invariant),
            checkpoint,
            bool(dt_softplus),
            float(dt_min),
            dt_max_value,
            overwrite_initial_state=final_state_out is not None,
            state_indices_dtype=torch_dtype_to_cudnn(state_indices.dtype) if state_indices is not None else None,
            state_pool_rows=state_pool_rows,
            checkpoint_dtype=checkpoint_dtype,
            composed_rows=composed_rows or None,
            checkpoint_after_block=bool(checkpoint_after_block),
            output_context=bool(output_context),
        )
        select_plan(built[0], plan_name)
        fprop_cache[cache_key] = built

    graph, t = fprop_cache[cache_key]

    y = torch.empty(total, H, V, dtype=x.dtype, device=device)
    variant_pack = {
        t["q"]: C,
        t["k"]: B,
        t["v"]: x,
        t["g"]: dt,
        t["a"]: A,
        t["cu"]: cu_seqlens,
        t["O"]: y,
    }
    if state0 is not None:
        variant_pack[t["state0"]] = state0
    if state_indices is not None:
        variant_pack[t["state_indices"]] = state_indices
    if composed_rows:
        variant_pack[t["preceding_state_update"]] = preceding_state_update
        variant_pack[t["preceding_transition"]] = preceding_transition
        variant_pack[t["composed_initial_state"]] = composed
    if dt_bias is not None:
        variant_pack[t["dt_bias"]] = dt_bias
    if D is not None:
        variant_pack[t["d"]] = D
    if z is not None:
        variant_pack[t["z"]] = z
    final_state = torch.empty(0, dtype=state_out_dtype, device=device)
    if final_state_out is not None:
        final_state = final_state_out
        variant_pack[t["fs"]] = final_state
    elif output_final_state:
        final_state = torch.empty(N, H, V, K, dtype=state_out_dtype, device=device)
        variant_pack[t["fs"]] = final_state
    state_checkpoints = torch.empty(0, dtype=x.dtype, device=device)
    if checkpoint > 0:
        total_checkpoints = max(total // checkpoint + (0 if checkpoint_after_block else N), 1)
        state_checkpoints = torch.empty(total_checkpoints, H, V, K, dtype=checkpoint_dtype, device=device)
        variant_pack[t["state_checkpoints"]] = state_checkpoints
    y_pre = torch.empty(0, dtype=x.dtype, device=device)
    if want_pre:
        y_pre = torch.empty(total, H, V, dtype=x.dtype, device=device)
        variant_pack[t["O_pre"]] = y_pre
    workspace, handle = make_execution_resources(graph, device)
    context_out = torch.empty(graph.get_context_size() if output_context else 0, dtype=torch.uint8, device=device)
    execute_graph(graph, variant_pack, workspace, handle, context_out if context_out.numel() else None)
    return y, final_state, state_checkpoints, y_pre, composed, context_out


@torch.library.custom_op("cudnn::mamba2_fwd", mutates_args=())
def mamba2_fwd_op(
    x: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    cu_seqlens: torch.Tensor,
    D: Optional[torch.Tensor] = None,
    dt_bias: Optional[torch.Tensor] = None,
    z: Optional[torch.Tensor] = None,
    initial_state: Optional[torch.Tensor] = None,
    output_final_state: bool = False,
    output_pre_gate: bool = False,
    checkpoint_every_n_tokens: int = 0,
    dt_softplus: bool = True,
    dt_min: float = 0.0,
    dt_max: Optional[float] = None,
    batch_invariant: bool = False,
    plan_name: Optional[str] = None,
    checkpoint_dtype: Optional[torch.dtype] = None,
    preceding_state_update: Optional[torch.Tensor] = None,
    preceding_transition: Optional[torch.Tensor] = None,
    checkpoint_after_block: bool = False,
    output_context: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Functional Mamba-2 forward: :func:`run_mamba2_fwd` with fresh outputs; the autograd formula registers below."""
    return run_mamba2_fwd(
        x=x,
        dt=dt,
        A=A,
        B=B,
        C=C,
        cu_seqlens=cu_seqlens,
        D=D,
        dt_bias=dt_bias,
        z=z,
        initial_state=initial_state,
        output_final_state=output_final_state,
        output_pre_gate=output_pre_gate,
        checkpoint_every_n_tokens=checkpoint_every_n_tokens,
        dt_softplus=dt_softplus,
        dt_min=dt_min,
        dt_max=dt_max,
        batch_invariant=batch_invariant,
        plan_name=plan_name,
        checkpoint_dtype=checkpoint_dtype,
        preceding_state_update=preceding_state_update,
        preceding_transition=preceding_transition,
        checkpoint_after_block=checkpoint_after_block,
        output_context=output_context,
    )


@torch.library.custom_op("cudnn::mamba2_fwd_overwrite_state", mutates_args=("initial_state",))
def mamba2_fwd_overwrite_state_op(
    x: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    cu_seqlens: torch.Tensor,
    initial_state: torch.Tensor,
    D: Optional[torch.Tensor] = None,
    dt_bias: Optional[torch.Tensor] = None,
    z: Optional[torch.Tensor] = None,
    checkpoint_every_n_tokens: int = 0,
    dt_softplus: bool = True,
    dt_min: float = 0.0,
    dt_max: Optional[float] = None,
    batch_invariant: bool = False,
    plan_name: Optional[str] = None,
    state_indices: Optional[torch.Tensor] = None,
    output_final_state: bool = True,
    checkpoint_dtype: Optional[torch.dtype] = None,
    checkpoint_after_block: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """In-place Mamba-2 forward: the final state overwrites ``initial_state`` (or the ``state_indices`` rows of the
    pool it addresses).  Inference only: no autograd formula."""
    y, _, state_checkpoints, _, _, _ = run_mamba2_fwd(
        x=x,
        dt=dt,
        A=A,
        B=B,
        C=C,
        cu_seqlens=cu_seqlens,
        D=D,
        dt_bias=dt_bias,
        z=z,
        initial_state=initial_state,
        output_final_state=bool(output_final_state),
        checkpoint_every_n_tokens=checkpoint_every_n_tokens,
        dt_softplus=dt_softplus,
        dt_min=dt_min,
        dt_max=dt_max,
        batch_invariant=batch_invariant,
        plan_name=plan_name,
        final_state_out=initial_state if output_final_state else None,
        state_indices=state_indices,
        checkpoint_dtype=checkpoint_dtype,
        checkpoint_after_block=checkpoint_after_block,
    )
    return y, state_checkpoints


@mamba2_fwd_op.register_fake
def mamba2_fwd_fake(
    x,
    dt,
    A,
    B,
    C,
    cu_seqlens,
    D=None,
    dt_bias=None,
    z=None,
    initial_state=None,
    output_final_state=False,
    output_pre_gate=False,
    checkpoint_every_n_tokens=0,
    dt_softplus=True,
    dt_min=0.0,
    dt_max=None,
    batch_invariant=False,
    plan_name: Optional[str] = None,
    checkpoint_dtype=None,
    preceding_state_update=None,
    preceding_transition=None,
    checkpoint_after_block=False,
    output_context=False,
):
    total, H, V = x.shape
    K = C.shape[2]
    N = cu_seqlens.shape[0] - 1
    if cu_seqlens.dtype not in (torch.int32, torch.int64):
        raise ValueError(f"mamba2: cu_seqlens must be int32 or int64; got {cu_seqlens.dtype}")
    if initial_state is not None and initial_state.shape[0] != N:
        raise ValueError(f"initial_state must carry one state per sequence: got {initial_state.shape[0]} for {N} sequences")
    y = x.new_empty(total, H, V)
    state_dtype = initial_state.dtype if initial_state is not None else torch.float32
    composed_rows = check_composed_summaries(
        "mamba2", "preceding_state_update", "preceding_transition", preceding_state_update, preceding_transition, (H, V, K), (H,), x.device
    )
    composed = x.new_empty((1, H, V, K) if composed_rows else (0,), dtype=torch.float32)
    final = x.new_empty((N, H, V, K) if output_final_state else (0,), dtype=state_dtype)
    if checkpoint_every_n_tokens > 0:
        total_checkpoints = max(total // int(checkpoint_every_n_tokens) + (0 if checkpoint_after_block else N), 1)
        state_checkpoints = x.new_empty(total_checkpoints, H, V, K, dtype=x.dtype if checkpoint_dtype is None else checkpoint_dtype)
    else:
        state_checkpoints = x.new_empty(0)
    y_pre = x.new_empty((total, H, V) if (output_pre_gate and z is not None) else (0,))
    context_out = x.new_empty(torch.library.get_ctx().new_dynamic_size() if output_context else 0, dtype=torch.uint8)
    return y, final, state_checkpoints, y_pre, composed, context_out


@mamba2_fwd_overwrite_state_op.register_fake
def mamba2_fwd_overwrite_state_fake(
    x,
    dt,
    A,
    B,
    C,
    cu_seqlens,
    initial_state,
    D=None,
    dt_bias=None,
    z=None,
    checkpoint_every_n_tokens=0,
    dt_softplus=True,
    dt_min=0.0,
    dt_max=None,
    batch_invariant=False,
    plan_name=None,
    state_indices=None,
    output_final_state=True,
    checkpoint_dtype=None,
    checkpoint_after_block=False,
):
    y, _, state_checkpoints, _, _, _ = mamba2_fwd_fake(
        x=x,
        dt=dt,
        A=A,
        B=B,
        C=C,
        cu_seqlens=cu_seqlens,
        D=D,
        dt_bias=dt_bias,
        z=z,
        initial_state=initial_state if state_indices is None else None,
        output_final_state=bool(output_final_state),
        checkpoint_every_n_tokens=checkpoint_every_n_tokens,
        dt_softplus=dt_softplus,
        dt_min=dt_min,
        dt_max=dt_max,
        batch_invariant=batch_invariant,
        plan_name=plan_name,
        checkpoint_dtype=checkpoint_dtype,
        checkpoint_after_block=checkpoint_after_block,
    )
    return y, state_checkpoints


# ---------------------------------------------------------------------------
# Backward graph + custom op
# ---------------------------------------------------------------------------


def make_bprop_cache_key(*parts):
    return tuple(parts)


def build_bprop_graph(
    total,
    N,
    H,
    G,
    K,
    V,
    io_dtype,
    g_dtype,
    a_dtype,
    dt_bias_dtype,
    d_dtype,
    d_per_channel,
    z_dtype,
    state_dtype,
    dstate_in_dtype,
    cu_dtype,
    checkpoint_rows,
    checkpoint,
    batch_invariant,
    dt_softplus,
    dt_min,
    dt_max,
    checkpoint_dtype=None,
    composed_rows=None,
    has_composed_state=False,
    checkpoint_after_block=False,
    input_context=False,
    context_from_forward=False,
):
    graph = cudnn.pygraph()
    q_t = graph.tensor([total, G, K], data_type=io_dtype, name="q")
    k_t = graph.tensor([total, G, K], data_type=io_dtype, name="k")
    v_t = graph.tensor([total, H, V], data_type=io_dtype, name="v")
    g_t = graph.tensor([total, H], data_type=g_dtype, name="g")
    a_t = graph.tensor([H], data_type=a_dtype, name="a")
    cu_t = graph.tensor([N + 1], data_type=cu_dtype, name="cu_seqlens")
    dO_t = graph.tensor([total, H, V], data_type=io_dtype, name="dO")
    composed_state_t = graph.tensor([1, H, V, K], data_type=cudnn.data_type.FLOAT, name="composed_initial_state") if has_composed_state else None
    checkpoints_t = None
    if checkpoint_rows is not None:
        checkpoints_t = graph.tensor([checkpoint_rows, H, V, K], data_type=checkpoint_dtype, name="state_checkpoints")
    composed_ports = {}
    if composed_rows is not None:
        composed_ports = dict(
            following_state_grad=graph.tensor([composed_rows, H, V, K], data_type=cudnn.data_type.FLOAT, name="following_state_grad"),
            following_transition=graph.tensor([composed_rows, H], data_type=cudnn.data_type.FLOAT, name="following_transition"),
        )
    state0_t = None
    if state_dtype is not None:
        state0_t = graph.tensor([N, H, V, K], data_type=state_dtype, name="initial_state")
    dfs_t = None
    if dstate_in_dtype is not None:
        dfs_t = graph.tensor([N, H, V, K], data_type=dstate_in_dtype, name="d_final_state")
    dt_bias_t = None
    if dt_bias_dtype is not None:
        dt_bias_t = graph.tensor([H], data_type=dt_bias_dtype, name="dt_bias")
    d_t = None
    if d_dtype is not None:
        d_t = graph.tensor([H, V] if d_per_channel else [H], data_type=d_dtype, name="d")
    z_t = None
    o_pre_t = None
    if z_dtype is not None:
        z_t = graph.tensor([total, H, V], data_type=z_dtype, name="z")
        o_pre_t = graph.tensor([total, H, V], data_type=io_dtype, name="O_pre")
    dQ_t, dK_t, dV_t, dG_t, dA_t, dstate0_t, dDt_t, dD_t, dZ_t = graph.mamba2_bwd(
        q=q_t,
        k=k_t,
        v=v_t,
        g=g_t,
        a=a_t,
        cu_seqlens=cu_t,
        dO=dO_t,
        state_checkpoints=checkpoints_t,
        initial_state=state0_t,
        d_final_state=dfs_t,
        composed_initial_state=composed_state_t,
        **composed_ports,
        dt_bias=dt_bias_t,
        d=d_t,
        z=z_t,
        O_pre=o_pre_t,
        checkpoint_every_n_tokens=checkpoint or None,
        checkpoint_after_block=checkpoint_after_block or None,
        dt_softplus=dt_softplus,
        dt_min=dt_min,
        dt_max=None if dt_max == float("inf") else dt_max,
        batch_invariant=batch_invariant,
        input_context=input_context or None,
        context_from_forward=context_from_forward or None,
        name="mamba2_bwd",
    )
    return graph, dict(
        q=q_t,
        k=k_t,
        v=v_t,
        g=g_t,
        a=a_t,
        cu=cu_t,
        dO=dO_t,
        checkpoints=checkpoints_t,
        state0=state0_t,
        dfs=dfs_t,
        dt_bias=dt_bias_t,
        d=d_t,
        z=z_t,
        O_pre=o_pre_t,
        composed_initial_state=composed_state_t,
        dQ=dQ_t,
        dK=dK_t,
        dV=dV_t,
        dG=dG_t,
        dA=dA_t,
        dstate0=dstate0_t,
        d_dt_bias=dDt_t,
        dD=dD_t,
        dZ=dZ_t,
        **composed_ports,
    )


@cpp_launched
def run_mamba2_bwd(
    dy: torch.Tensor,
    x: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    cu_seqlens: torch.Tensor,
    D: Optional[torch.Tensor] = None,
    dt_bias: Optional[torch.Tensor] = None,
    z: Optional[torch.Tensor] = None,
    initial_state: Optional[torch.Tensor] = None,
    d_final_state: Optional[torch.Tensor] = None,
    state_checkpoints: Optional[torch.Tensor] = None,
    y_pre: Optional[torch.Tensor] = None,
    checkpoint_every_n_tokens: int = 0,
    dt_softplus: bool = True,
    dt_min: float = 0.0,
    dt_max: Optional[float] = None,
    batch_invariant: bool = False,
    plan_name: Optional[str] = None,
    following_state_grad: Optional[torch.Tensor] = None,
    following_transition: Optional[torch.Tensor] = None,
    composed_initial_state: Optional[torch.Tensor] = None,
    checkpoint_after_block: bool = False,
    context: Optional[torch.Tensor] = None,
    context_from_forward: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Internal Mamba-2 backward over a cached single-node MAMBA2_BWD pygraph in THD layout.

    ``state_checkpoints`` is the forward's state series (io or fp32 rows); io rows at the kernel chunk cadence are
    consumed in place of the regenerated series, any other rows leave the engine regenerating it.  ``y_pre`` is the forward's pre-gate output,
    required with ``z``.  ``following_state_grad`` / ``following_transition`` (fp32 ``[P, H, P_dim, N_dim]`` / ``[P, H]``,
    the backward summaries of the ``P`` following context-parallel ranks in rank order) are folded on the device into a
    one-row gradient state that the last local sequence starts from (the caller's ``d_final_state`` row, when given, is
    the gradient beyond the farthest rank; every other sequence starts from its ``d_final_state`` row, or zero).
    ``composed_initial_state`` (fp32 ``[1, H, P_dim, N_dim]``, the forward's fifth output) is the first local sequence's
    initial state under context parallelism, beside the caller's optional ``initial_state``.  ``context`` with
    ``context_from_forward`` is the one the forward of the same tokens left (its ``output_context``, prepared at the
    forward's ``checkpoint_every_n_tokens`` and ``batch_invariant``, which this call must be given); a zero-size tensor
    is none.  Returns ``(dx, ddt, dA, dB, dC, dD, ddt_bias, dz, d_initial_state)``; the gradients of absent inputs come
    back as zero-size tensors.
    """
    total, H, V = x.shape
    G, K = C.shape[1], C.shape[2]
    N = cu_seqlens.shape[0] - 1
    device = x.device
    if 0 in dy.stride():
        dy = dy.contiguous()
    check_dtype("x", x, (torch.float16, torch.bfloat16))
    check_dtype("B", B, x.dtype)
    check_dtype("C", C, x.dtype)
    check_dtype("dy", dy, x.dtype)
    if d_final_state is not None and 0 in d_final_state.stride():
        d_final_state = d_final_state.contiguous()
    if z is not None:
        if y_pre is None or y_pre.shape != x.shape:
            raise ValueError("mamba2: the backward of the z gate needs the forward's pre-gate output, shaped like x")
        check_dtype("y_pre", y_pre, x.dtype)
    if state_checkpoints is not None:
        check_dtype("state_checkpoints", state_checkpoints, (x.dtype, torch.float32))
    dstate_dtype = initial_state.dtype if initial_state is not None else torch.float32
    if d_final_state is not None:
        check_dtype("d_final_state", d_final_state, (torch.float32, torch.bfloat16, torch.float16))
        if d_final_state.dtype != dstate_dtype:
            raise TypeError(f"mamba2: d_final_state must be {dstate_dtype} (one state dtype per kernel)")
    composed_rows = check_composed_summaries(
        "mamba2", "following_state_grad", "following_transition", following_state_grad, following_transition, (H, V, K), (H,), device
    )
    composed_state = check_composed_state("mamba2", composed_initial_state, (H, V, K), device)
    dt_max_value = float("inf") if dt_max is None else float(dt_max)
    checkpoint = int(checkpoint_every_n_tokens) if state_checkpoints is not None else 0
    has_context = context is not None and context.numel() > 0
    if has_context and not context_from_forward:
        raise ValueError("mamba2: context is the forward's (its output_context) and requires context_from_forward=True")
    cache_key = make_bprop_cache_key(
        total,
        N,
        H,
        G,
        K,
        V,
        x.dtype,
        cu_seqlens.dtype,
        dt.dtype,
        A.dtype,
        dt_bias.dtype if dt_bias is not None else None,
        D.dtype if D is not None else None,
        D is not None and D.dim() == 2,
        z.dtype if z is not None else None,
        initial_state.dtype if initial_state is not None else None,
        d_final_state.dtype if d_final_state is not None else None,
        state_checkpoints.shape[0] if state_checkpoints is not None else None,
        state_checkpoints.dtype if state_checkpoints is not None else None,
        checkpoint,
        batch_invariant,
        dt_softplus,
        dt_min,
        dt_max_value,
        device,
        plan_name,
        composed_rows or None,
        composed_state is not None,
        bool(checkpoint_after_block),
    ) + (has_context, has_context and bool(context_from_forward))
    if cache_key not in bprop_cache:
        built = build_bprop_graph(
            total,
            N,
            H,
            G,
            K,
            V,
            torch_dtype_to_cudnn(x.dtype),
            torch_dtype_to_cudnn(dt.dtype),
            torch_dtype_to_cudnn(A.dtype),
            torch_dtype_to_cudnn(dt_bias.dtype) if dt_bias is not None else None,
            torch_dtype_to_cudnn(D.dtype) if D is not None else None,
            D is not None and D.dim() == 2,
            torch_dtype_to_cudnn(z.dtype) if z is not None else None,
            torch_dtype_to_cudnn(initial_state.dtype) if initial_state is not None else None,
            torch_dtype_to_cudnn(d_final_state.dtype) if d_final_state is not None else None,
            torch_dtype_to_cudnn(cu_seqlens.dtype),
            state_checkpoints.shape[0] if state_checkpoints is not None else None,
            checkpoint,
            bool(batch_invariant),
            bool(dt_softplus),
            float(dt_min),
            dt_max_value,
            checkpoint_dtype=torch_dtype_to_cudnn(state_checkpoints.dtype) if state_checkpoints is not None else None,
            composed_rows=composed_rows or None,
            has_composed_state=composed_state is not None,
            checkpoint_after_block=bool(checkpoint_after_block),
            input_context=has_context,
            context_from_forward=has_context and bool(context_from_forward),
        )
        select_plan(built[0], plan_name)
        bprop_cache[cache_key] = built

    graph, t = bprop_cache[cache_key]

    dx = torch.empty(total, H, V, dtype=x.dtype, device=device)
    ddt = torch.empty(total, H, dtype=dt.dtype, device=device)
    dB = torch.empty(total, G, K, dtype=x.dtype, device=device)
    dC = torch.empty(total, G, K, dtype=x.dtype, device=device)
    dA = torch.empty(H, dtype=A.dtype, device=device)
    variant_pack = {
        t["q"]: C,
        t["k"]: B,
        t["v"]: x,
        t["g"]: dt,
        t["a"]: A,
        t["cu"]: cu_seqlens,
        t["dO"]: dy,
        t["dQ"]: dC,
        t["dK"]: dB,
        t["dV"]: dx,
        t["dG"]: ddt,
        t["dA"]: dA,
    }
    if state_checkpoints is not None:
        variant_pack[t["checkpoints"]] = state_checkpoints
    dstate0 = torch.empty(0, dtype=dstate_dtype, device=device)
    if initial_state is not None:
        variant_pack[t["state0"]] = initial_state
        dstate0 = torch.empty(initial_state.shape, dtype=dstate_dtype, device=device)
        variant_pack[t["dstate0"]] = dstate0
    if d_final_state is not None:
        variant_pack[t["dfs"]] = d_final_state
    if composed_rows:
        variant_pack[t["following_state_grad"]] = following_state_grad
        variant_pack[t["following_transition"]] = following_transition
    if composed_state is not None:
        variant_pack[t["composed_initial_state"]] = composed_state
    ddt_bias = torch.empty(0, dtype=torch.float32, device=device)
    if dt_bias is not None:
        variant_pack[t["dt_bias"]] = dt_bias
        ddt_bias = torch.empty_like(dt_bias)
        variant_pack[t["d_dt_bias"]] = ddt_bias
    dD = torch.empty(0, dtype=torch.float32, device=device)
    if D is not None:
        variant_pack[t["d"]] = D
        dD = torch.empty(D.shape, dtype=D.dtype, device=device)
        variant_pack[t["dD"]] = dD
    dz = torch.empty(0, dtype=x.dtype, device=device)
    if z is not None:
        variant_pack[t["z"]] = z
        variant_pack[t["O_pre"]] = y_pre
        dz = torch.empty(total, H, V, dtype=z.dtype, device=device)
        variant_pack[t["dZ"]] = dz
    workspace, handle = make_execution_resources(graph, device)
    context = check_context("mamba2", context, graph, device) if has_context else None
    execute_graph(graph, variant_pack, workspace, handle, context)
    return dx, ddt, dA, dB, dC, dD, ddt_bias, dz, dstate0


mamba2_bwd_op = torch.library.custom_op("cudnn::mamba2_bwd", run_mamba2_bwd, mutates_args=())


@mamba2_bwd_op.register_fake
def mamba2_bwd_fake(
    dy,
    x,
    dt,
    A,
    B,
    C,
    cu_seqlens,
    D=None,
    dt_bias=None,
    z=None,
    initial_state=None,
    d_final_state=None,
    state_checkpoints=None,
    y_pre=None,
    checkpoint_every_n_tokens=0,
    dt_softplus=True,
    dt_min=0.0,
    dt_max=None,
    batch_invariant=False,
    plan_name: Optional[str] = None,
    following_state_grad=None,
    following_transition=None,
    composed_initial_state=None,
    checkpoint_after_block=False,
    context=None,
    context_from_forward=False,
):
    total, H, V = x.shape
    G, K = C.shape[1], C.shape[2]
    dstate_dtype = initial_state.dtype if initial_state is not None else torch.float32
    dx = x.new_empty(total, H, V)
    ddt = dt.new_empty(total, H)
    dA = A.new_empty(H)
    dB = x.new_empty(total, G, K)
    dC = x.new_empty(total, G, K)
    dD = D.new_empty(D.shape) if D is not None else x.new_empty(0, dtype=torch.float32)
    ddt_bias = dt_bias.new_empty(H) if dt_bias is not None else x.new_empty(0, dtype=torch.float32)
    dz = z.new_empty(total, H, V) if z is not None else x.new_empty(0)
    dstate0 = initial_state.new_empty(initial_state.shape) if initial_state is not None else x.new_empty(0, dtype=dstate_dtype)
    return dx, ddt, dA, dB, dC, dD, ddt_bias, dz, dstate0


def mamba2_setup_context(ctx, inputs, output):
    (
        x,
        dt,
        A,
        B,
        C,
        cu_seqlens,
        D,
        dt_bias,
        z,
        initial_state,
        output_final_state,
        output_pre_gate,
        checkpoint_every_n_tokens,
        dt_softplus,
        dt_min,
        dt_max,
        batch_invariant,
        plan_name,
        checkpoint_dtype,
        preceding_state_update,
        preceding_transition,
        checkpoint_after_block,
        output_context,
    ) = inputs
    saved = [x, dt, A, B, C, cu_seqlens]
    ctx.checkpoint_reuse = (
        checkpoint_every_n_tokens > 0
        and checkpoint_every_n_tokens % 128 == 0
        and output[2].numel() > 0
        and not checkpoint_after_block
        and checkpoint_dtype not in (torch.float8_e4m3fn, torch.float8_e5m2)
    )
    ctx.checkpoint_every_n_tokens = checkpoint_every_n_tokens if ctx.checkpoint_reuse else 0
    if ctx.checkpoint_reuse:
        saved.append(output[2])
    ctx.has_d = D is not None
    ctx.has_dt_bias = dt_bias is not None
    ctx.has_z = z is not None
    # under context parallelism the backward starts from the composed state, and the caller's initial_state (the
    # state beyond the farthest preceding rank) gets no gradient
    ctx.composed = output[4].numel() > 0
    ctx.has_initial_state = initial_state is not None
    for tensor in (D, dt_bias, z, initial_state):
        if tensor is not None:
            saved.append(tensor)
    if ctx.has_z:
        saved.append(output[3])
    if ctx.composed:
        saved.append(output[4])
    ctx.context_from_forward = output[5].numel() > 0 and checkpoint_every_n_tokens == ctx.checkpoint_every_n_tokens
    if ctx.context_from_forward:
        saved.append(output[5])
    ctx.save_for_backward(*saved)
    ctx.dt_softplus = bool(dt_softplus)
    ctx.dt_min = float(dt_min)
    ctx.dt_max = dt_max
    ctx.batch_invariant = bool(batch_invariant)
    ctx.plan_name = plan_name
    ctx.set_materialize_grads(False)
    ctx.mark_non_differentiable(output[2], output[3], output[4], output[5])


def mamba2_backward(ctx, dy, dFinal, dstate_checkpoints, dy_pre, d_composed_initial_state, d_context, bwd=None):
    # read ctx.saved_tensors once
    saved_tensors = list(ctx.saved_tensors)
    x, dt, A, B, C, cu_seqlens = saved_tensors[:6]
    rest = saved_tensors[6:]
    state_checkpoints = rest.pop(0) if ctx.checkpoint_reuse else None
    D = rest.pop(0) if ctx.has_d else None
    dt_bias = rest.pop(0) if ctx.has_dt_bias else None
    z = rest.pop(0) if ctx.has_z else None
    initial_state = rest.pop(0) if ctx.has_initial_state else None
    y_pre = rest.pop(0) if ctx.has_z else None
    composed_state = rest.pop(0) if ctx.composed else None
    context = rest.pop(0) if ctx.context_from_forward else None

    if dy is None:
        dy = torch.zeros_like(x)
    dstate_in = dFinal if (dFinal is not None and dFinal.numel() > 0) else None
    dx, ddt, dA, dB, dC, dD, ddt_bias, dz, dstate0 = (bwd or torch.ops.cudnn.mamba2_bwd)(
        dy,
        x,
        dt,
        A,
        B,
        C,
        cu_seqlens,
        D=D,
        dt_bias=dt_bias,
        z=z,
        initial_state=initial_state,
        d_final_state=dstate_in,
        composed_initial_state=composed_state,
        state_checkpoints=state_checkpoints,
        y_pre=y_pre,
        checkpoint_every_n_tokens=ctx.checkpoint_every_n_tokens,
        dt_softplus=ctx.dt_softplus,
        dt_min=ctx.dt_min,
        dt_max=ctx.dt_max,
        batch_invariant=ctx.batch_invariant,
        plan_name=ctx.plan_name,
        context=context,
        context_from_forward=ctx.context_from_forward,
    )
    return (
        dx,
        ddt,
        dA,
        dB,
        dC,
        None,
        dD if ctx.has_d else None,
        ddt_bias if ctx.has_dt_bias else None,
        dz if ctx.has_z else None,
        dstate0 if ctx.has_initial_state and not ctx.composed else None,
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
        None,
        None,
        None,
    )


torch.library.register_autograd(
    "cudnn::mamba2_fwd",
    mamba2_backward,
    setup_context=mamba2_setup_context,
)


# ---------------------------------------------------------------------------
# Eager path: the forward op and its autograd formula without the custom op's dispatch
# ---------------------------------------------------------------------------

FWD_ARGS = (
    "x",
    "dt",
    "A",
    "B",
    "C",
    "cu_seqlens",
    "D",
    "dt_bias",
    "z",
    "initial_state",
    "output_final_state",
    "output_pre_gate",
    "checkpoint_every_n_tokens",
    "dt_softplus",
    "dt_min",
    "dt_max",
    "batch_invariant",
    "plan_name",
    "checkpoint_dtype",
    "preceding_state_update",
    "preceding_transition",
    "checkpoint_after_block",
    "output_context",
)


class EagerMamba2(torch.autograd.Function):
    """``cudnn::mamba2_fwd`` with its registered autograd formula (:func:`mamba2_setup_context`,
    :func:`mamba2_backward`), applied directly."""

    @staticmethod
    def forward(*args):
        return run_mamba2_fwd(**dict(zip(FWD_ARGS, args)))

    setup_context = staticmethod(mamba2_setup_context)

    @staticmethod
    def backward(ctx, *grads):
        # create_graph=True runs the backward with grad on: keep the op, whose missing double-backward formula raises when
        # differentiated (the eager body's outputs would silently carry no graph); a profile names the op's range, and a
        # trace or mode that started after the forward has to see the op
        return mamba2_backward(ctx, *grads, bwd=run_mamba2_bwd if eager_backward(grads) else None)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def mamba2(
    x: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    cu_seqlens: torch.Tensor,
    D: Optional[torch.Tensor] = None,
    dt_bias: Optional[torch.Tensor] = None,
    z: Optional[torch.Tensor] = None,
    initial_state: Optional[torch.Tensor] = None,
    output_final_state: bool = False,
    checkpoint_every_n_tokens: int = 0,
    dt_softplus: bool = True,
    dt_min: float = 0.0,
    dt_max: Optional[float] = None,
    batch_invariant: bool = False,
    state_indices: Optional[torch.Tensor] = None,
    overwrite_initial_state: bool = False,
    plan_name: Optional[str] = None,
    checkpoint_dtype: Optional[torch.dtype] = None,
    preceding_state_update: Optional[torch.Tensor] = None,
    preceding_transition: Optional[torch.Tensor] = None,
    checkpoint_after_block: bool = False,
    output_context: bool = False,
):
    """Mamba-2 state space duality (SSD) layer, the chunked scan of ``mamba_chunk_scan_combined``.

    THD layout (matches the graph-API MAMBA2 node):

        x: ``[total_tokens, H, P]``; dt: ``[total_tokens, H]`` (raw, pre-softplus);
        A: ``[H]`` (negative); B, C: ``[total_tokens, G, N]`` with ``H`` a multiple of ``G``;
        cu_seqlens: ``[N_seq + 1]`` int32; D: ``[H]`` or ``[H, P]``; dt_bias: ``[H]``;
        z: ``[total_tokens, H, P]``; the states are ``[N_seq, H, P, N]``.

    The FROST kernels serve ``N = 128`` and ``P = 64``.  A dense batch of N equal-length
    sequences is expressed as ``cu_seqlens = [0, T, 2T, ...]`` over the flattened tokens.

    Dtypes are kernel-native and strict (callers convert).  ``x``, ``B``, ``C`` and ``z`` share
    one io dtype (bfloat16 or float16); ``dt``, ``A``, ``dt_bias`` and ``D`` are float32,
    bfloat16 or float16 and their gradients come back in the same dtype; ``initial_state`` is
    float32 or bfloat16 and ``final_state`` follows it.

    Args:
        x: the SSM input (``v`` in the delta-rule vocabulary).
        dt: raw per-token, per-head step logits; ``dt_t = clamp(softplus(dt_t + dt_bias), dt_min, dt_max)``
            is the write strength and ``exp(A dt_t)`` the decay.
        A: per-head decay rate, negative.
        B: the write key (``k``), grouped over ``G``.
        C: the read key (``q``), grouped over ``G``.
        cu_seqlens: ``[N_seq+1]`` int32/int64 sequence boundaries over the packed tokens.
        D: optional skip connection ``y += D x`` per head (``[H]``) or per channel (``[H, P]``).
        dt_bias: optional per-head bias added to ``dt`` before the softplus.
        z: optional gate, ``y *= z sigmoid(z)``, fused in the output epilogue (the pre-gate
            output is kept for the backward).
        initial_state: optional recurrent state (otherwise zero); float32 or bfloat16, and
            ``final_state`` comes back in the same dtype.
        output_final_state: if ``True``, also return the per-sequence state after the last token.
        checkpoint_every_n_tokens: if ``> 0``, also return the per-chunk recurrent state series
            ``state_checkpoints`` (``[total_checkpoints, H, P, N]``, dtype per ``checkpoint_dtype``, V-major like
            ``final_state``, one entry per N tokens strictly before each sequence end; the FROST
            engine requires a positive multiple of the kernel chunk size, 128).  The series is a
            non-differentiable dump.
        checkpoint_dtype: ``None`` stores io-dtype rows; ``torch.float32`` stores fp32 rows (the backward reuses io rows
            at the chunk cadence and regenerates the dense series from any other rows).
        checkpoint_after_block: if ``True``, row ``j`` of a sequence holds the state after ``(j + 1) * n`` tokens
            instead of the state before block ``j``: the incoming state is never stored, an aligned sequence end is
            stored and equals ``final_state``, ``floor(L / n)`` rows per sequence and ``T // n`` rows in all (the
            default series stores ``ceil(L / n)`` rows per sequence, row 0 the incoming state).  The backward does not
            seed from after-block rows; it recomputes the series as it does without checkpoints.
        dt_softplus: apply the softplus to ``dt + dt_bias`` (``False`` takes ``dt + dt_bias`` as is).
        dt_min, dt_max: clamp range for the transformed ``dt`` (``dt_max=None`` is unbounded); the
            gradient is zero where the clamp is active.
        batch_invariant: if ``True``, each sequence's results are bitwise independent of the batch
            composition (whole-sequence scheduling; disables split-K load balancing).
        state_indices: optional ``[N_seq]`` int32 or int64 table making ``initial_state`` a pool
            ``[N_pool, H, P, N]``: sequence ``i`` reads row ``state_indices[i]`` and, under
            ``output_final_state``, writes its final state back to that row in place.  Implies
            ``overwrite_initial_state``.  Forward only.
        overwrite_initial_state: if ``True``, ``final_state`` is written into the ``initial_state``
            buffer, which is required and returned as the final state.  Inference only.
        plan_name: optionally pin one execution plan by name (``mamba2_frost``); a graph offering no
            such plan raises ``cudnnGraphNotSupportedError``.
        preceding_state_update: context parallelism: the ``final_state`` outputs of :func:`mamba2_summary`
            over the preceding ranks, stacked in rank order as fp32 ``[P, H, P_dim, N_dim]`` (``P = 0`` for the
            first rank).  The op folds them, with ``preceding_transition``, into row 0 of a copy of
            ``initial_state`` (zeros without one): sequence 0 of this rank continues the sequence that
            crosses the rank boundary.  The backward starts from that composed state, which the op returns;
            ``initial_state`` itself then gets no gradient.
        preceding_transition: the matching ``transition`` outputs, fp32 ``[P, H]`` (log2 decay products).
        output_context: also return, as the last value, the uint8 context this forward leaves for the backward of
            the same tokens: without ``checkpoint_every_n_tokens``, the decay products of a chained forward's pieces
            and the states they start from (zero-size when the plan keeps none).  Autograd gives it to the backward,
            which then does not recompute them; ``torch.ops.cudnn.mamba2_bwd`` takes it as ``context`` with
            ``context_from_forward=True``.

    Returns:
        ``(y, final_state)`` with ``y`` shaped like ``x``, or ``(y, final_state, state_checkpoints)``
        when ``checkpoint_every_n_tokens > 0``, or ``(y, final_state, state_checkpoints, composed_initial_state)``
        when ``preceding_state_update`` is given (the composed state is fp32 ``[N_seq, H, P, N]``, the
        forward's starting state; pass it as ``initial_state`` to ``torch.ops.cudnn.mamba2_bwd``).
        ``final_state`` is empty unless ``output_final_state=True``; under ``overwrite_initial_state``
        or ``state_indices`` it is the caller's buffer.  ``output_context`` appends the context.
    """
    if x.dim() != 3 or B.dim() != 3 or C.dim() != 3 or dt.dim() != 2:
        raise ValueError("expected THD [total_tokens, heads, dim] tensors")
    if state_indices is not None and initial_state is None:
        raise ValueError("mamba2: state_indices selects rows of the initial_state pool, so initial_state is required")
    needs_grad = torch.is_grad_enabled() and any(t is not None and t.requires_grad for t in (x, dt, A, B, C, D, dt_bias, z, initial_state))
    if overwrite_initial_state or state_indices is not None:
        if initial_state is None:
            raise ValueError("mamba2: overwrite_initial_state requires initial_state")
        if preceding_state_update is not None or preceding_transition is not None:
            raise ValueError("mamba2: preceding summaries cannot combine with overwrite_initial_state or state_indices")
        if output_context:
            raise ValueError("mamba2: output_context cannot combine with overwrite_initial_state or state_indices (inference only)")
        y, state_checkpoints = torch.ops.cudnn.mamba2_fwd_overwrite_state(
            x,
            dt,
            A,
            B,
            C,
            cu_seqlens,
            initial_state=initial_state,
            D=D,
            dt_bias=dt_bias,
            z=z,
            checkpoint_every_n_tokens=int(checkpoint_every_n_tokens),
            dt_softplus=bool(dt_softplus),
            dt_min=float(dt_min),
            dt_max=None if dt_max is None else float(dt_max),
            batch_invariant=bool(batch_invariant),
            plan_name=plan_name,
            state_indices=state_indices,
            output_final_state=bool(output_final_state) or bool(overwrite_initial_state),
            checkpoint_dtype=checkpoint_dtype,
            checkpoint_after_block=bool(checkpoint_after_block),
        )
        final_state = initial_state if (output_final_state or overwrite_initial_state) else initial_state.new_empty(0)
    else:
        args = (
            x,
            dt,
            A,
            B,
            C,
            cu_seqlens,
            D,
            dt_bias,
            z,
            initial_state,
            bool(output_final_state),
            needs_grad and z is not None,
            int(checkpoint_every_n_tokens),
            bool(dt_softplus),
            float(dt_min),
            None if dt_max is None else float(dt_max),
            bool(batch_invariant),
            plan_name,
            checkpoint_dtype,
            preceding_state_update,
            preceding_transition,
            bool(checkpoint_after_block),
            bool(output_context),
        )
        if not eager_dispatch(args):
            outputs = torch.ops.cudnn.mamba2_fwd(*args)
        elif torch.is_grad_enabled() and any(a.requires_grad for a in args if isinstance(a, torch.Tensor)):
            outputs = EagerMamba2.apply(*args)
        else:
            outputs = run_mamba2_fwd(**dict(zip(FWD_ARGS, args)))
        y, final_state, state_checkpoints, _, composed_initial_state, context_out = outputs
        if preceding_state_update is not None:
            if output_context:
                return y, final_state, state_checkpoints, composed_initial_state, context_out
            return y, final_state, state_checkpoints, composed_initial_state
        if output_context:
            return (y, final_state, state_checkpoints, context_out) if checkpoint_every_n_tokens > 0 else (y, final_state, context_out)
    if checkpoint_every_n_tokens > 0:
        return y, final_state, state_checkpoints
    return y, final_state


summary_cache = {}


def build_summary_graph(
    total,
    N,
    H,
    G,
    K,
    V,
    io_dtype,
    g_dtype,
    a_dtype,
    dt_bias_dtype,
    state_dtype,
    cu_dtype,
    output_transition,
    batch_invariant,
    dt_softplus,
    dt_min,
    dt_max,
):
    graph = cudnn.pygraph()
    k_t = graph.tensor([total, G, K], data_type=io_dtype, name="k")
    v_t = graph.tensor([total, H, V], data_type=io_dtype, name="v")
    g_t = graph.tensor([total, H], data_type=g_dtype, name="g")
    a_t = graph.tensor([H], data_type=a_dtype, name="a")
    cu_t = graph.tensor([N + 1], data_type=cu_dtype, name="cu_seqlens")
    state0_t = None
    if state_dtype is not None:
        state0_t = graph.tensor([N, H, V, K], data_type=state_dtype, name="initial_state")
    dt_bias_t = None
    if dt_bias_dtype is not None:
        dt_bias_t = graph.tensor([H], data_type=dt_bias_dtype, name="dt_bias")
    fs_t, transition_t = graph.mamba2_summary(
        k=k_t,
        v=v_t,
        g=g_t,
        a=a_t,
        cu_seqlens=cu_t,
        initial_state=state0_t,
        dt_bias=dt_bias_t,
        output_transition=output_transition,
        dt_softplus=dt_softplus,
        dt_min=dt_min,
        dt_max=None if dt_max == float("inf") else dt_max,
        batch_invariant=batch_invariant,
        name="mamba2_summary",
    )
    fs_t.set_data_type(state_dtype if state_dtype is not None else cudnn.data_type.FLOAT)
    if transition_t is not None:
        transition_t.set_data_type(cudnn.data_type.FLOAT)
    return graph, dict(k=k_t, v=v_t, g=g_t, a=a_t, cu=cu_t, state0=state0_t, dt_bias=dt_bias_t, fs=fs_t, transition=transition_t)


def build_summary_bwd_graph(
    total,
    N,
    H,
    G,
    K,
    V,
    io_dtype,
    g_dtype,
    a_dtype,
    dt_bias_dtype,
    dstate_dtype,
    cu_dtype,
    output_transition,
    batch_invariant,
    dt_softplus,
    dt_min,
    dt_max,
):
    graph = cudnn.pygraph()
    q_t = graph.tensor([total, G, K], data_type=io_dtype, name="q")
    k_t = graph.tensor([total, G, K], data_type=io_dtype, name="k")
    g_t = graph.tensor([total, H], data_type=g_dtype, name="g")
    a_t = graph.tensor([H], data_type=a_dtype, name="a")
    cu_t = graph.tensor([N + 1], data_type=cu_dtype, name="cu_seqlens")
    do_t = graph.tensor([total, H, V], data_type=io_dtype, name="dO")
    dfs_t = None
    if dstate_dtype is not None:
        dfs_t = graph.tensor([N, H, V, K], data_type=dstate_dtype, name="d_final_state")
    dt_bias_t = None
    if dt_bias_dtype is not None:
        dt_bias_t = graph.tensor([H], data_type=dt_bias_dtype, name="dt_bias")
    dstate0_t, transition_t = graph.mamba2_summary_bwd(
        q=q_t,
        k=k_t,
        g=g_t,
        a=a_t,
        cu_seqlens=cu_t,
        dO=do_t,
        d_final_state=dfs_t,
        dt_bias=dt_bias_t,
        output_transition=output_transition,
        dt_softplus=dt_softplus,
        dt_min=dt_min,
        dt_max=None if dt_max == float("inf") else dt_max,
        batch_invariant=batch_invariant,
        name="mamba2_summary_bwd",
    )
    dstate0_t.set_data_type(dstate_dtype if dstate_dtype is not None else cudnn.data_type.FLOAT)
    if transition_t is not None:
        transition_t.set_data_type(cudnn.data_type.FLOAT)
    return graph, dict(q=q_t, k=k_t, g=g_t, a=a_t, cu=cu_t, dO=do_t, dfs=dfs_t, dt_bias=dt_bias_t, dstate0=dstate0_t, transition=transition_t)


def check_summary_args(op, dt, A, B, cu_seqlens, dt_bias, state, state_name, total, H, device):
    """The shape, dtype and device rules the two summary ops share."""
    if dt.shape != (total, H):
        raise ValueError(f"{op}: dt must be [total_tokens, H] = [{total}, {H}]; got {tuple(dt.shape)}")
    if A.shape != (H,):
        raise ValueError(f"{op}: A must be [H] = [{H}]; got {tuple(A.shape)}")
    if H % B.shape[1] != 0:
        raise ValueError(f"{op}: the head count ({H}) must be a multiple of the B / C group count ({B.shape[1]})")
    N = cu_seqlens.shape[0] - 1
    if cu_seqlens.dtype not in (torch.int32, torch.int64):
        raise ValueError(f"{op}: cu_seqlens must be int32 or int64; got {cu_seqlens.dtype}")
    check_dtype("dt", dt, (torch.float32, torch.bfloat16, torch.float16))
    check_dtype("A", A, (torch.float32, torch.bfloat16, torch.float16))
    if dt_bias is not None:
        check_dtype("dt_bias", dt_bias, (torch.float32, torch.bfloat16, torch.float16))
        if dt_bias.shape != (H,):
            raise ValueError(f"{op}: dt_bias must be [H] = [{H}]; got {tuple(dt_bias.shape)}")
    if state is not None:
        check_dtype(state_name, state, torch.float32)
        if state.shape[0] != N:
            raise ValueError(f"{state_name} must carry one state per sequence: got {state.shape[0]} for {N} sequences")
    for tensor_name, tensor in (("dt", dt), ("A", A), ("B / C", B), ("cu_seqlens", cu_seqlens), ("dt_bias", dt_bias), (state_name, state)):
        if tensor is not None and tensor.device != device:
            raise ValueError(f"{op}: {tensor_name} must be on the same device ({device}); got {tensor.device}")
    return N


@cpp_launched
def run_mamba2_summary(
    x: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    cu_seqlens: torch.Tensor,
    initial_state: Optional[torch.Tensor] = None,
    dt_bias: Optional[torch.Tensor] = None,
    output_transition: bool = False,
    dt_softplus: bool = True,
    dt_min: float = 0.0,
    dt_max: Optional[float] = None,
    batch_invariant: bool = False,
    plan_name: Optional[str] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Internal Mamba-2 summary over a cached single-node MAMBA2_SUMMARY pygraph.  Returns ``(final_state,
    transition)``: the state after the last token of every sequence (float32, like
    ``initial_state``) and the log2 of every sequence's decay product, float32 ``[N, H]``, zero-size unless ``output_transition``."""
    total, H, V = x.shape
    G, K = B.shape[1], B.shape[2]
    device = x.device
    check_dtype("x", x, (torch.float16, torch.bfloat16))
    check_dtype("B", B, x.dtype)
    N = check_summary_args("mamba2_summary", dt, A, B, cu_seqlens, dt_bias, initial_state, "initial_state", total, H, device)
    dt_max_value = float("inf") if dt_max is None else float(dt_max)
    if float(dt_min) > dt_max_value:
        raise ValueError(f"mamba2_summary: dt_min ({dt_min}) must not exceed dt_max ({dt_max_value})")
    state0 = initial_state if initial_state is not None else None
    cache_key = make_bprop_cache_key(
        "mamba2_summary",
        total,
        N,
        H,
        G,
        K,
        V,
        x.dtype,
        cu_seqlens.dtype,
        dt.dtype,
        A.dtype,
        dt_bias.dtype if dt_bias is not None else None,
        state0.dtype if state0 is not None else None,
        bool(output_transition),
        bool(batch_invariant),
        bool(dt_softplus),
        float(dt_min),
        dt_max_value,
        device,
        plan_name,
    )
    if cache_key not in summary_cache:
        built = build_summary_graph(
            total,
            N,
            H,
            G,
            K,
            V,
            torch_dtype_to_cudnn(x.dtype),
            torch_dtype_to_cudnn(dt.dtype),
            torch_dtype_to_cudnn(A.dtype),
            torch_dtype_to_cudnn(dt_bias.dtype) if dt_bias is not None else None,
            torch_dtype_to_cudnn(state0.dtype) if state0 is not None else None,
            torch_dtype_to_cudnn(cu_seqlens.dtype),
            bool(output_transition),
            bool(batch_invariant),
            bool(dt_softplus),
            float(dt_min),
            dt_max_value,
        )
        select_plan(built[0], plan_name)
        summary_cache[cache_key] = built
    graph, t = summary_cache[cache_key]
    final_state = torch.empty(N, H, V, K, dtype=torch.float32, device=device)
    variant_pack = {t["k"]: B, t["v"]: x, t["g"]: dt, t["a"]: A, t["cu"]: cu_seqlens, t["fs"]: final_state}
    if state0 is not None:
        variant_pack[t["state0"]] = state0
    if dt_bias is not None:
        variant_pack[t["dt_bias"]] = dt_bias
    transition = torch.empty(0, dtype=torch.float32, device=device)
    if output_transition:
        transition = torch.empty(N, H, dtype=torch.float32, device=device)
        variant_pack[t["transition"]] = transition
    workspace, handle = make_execution_resources(graph, device)
    execute_graph(graph, variant_pack, workspace, handle)
    return final_state, transition


mamba2_summary_op = torch.library.custom_op("cudnn::mamba2_summary", run_mamba2_summary, mutates_args=())


@mamba2_summary_op.register_fake
def mamba2_summary_fake(
    x,
    dt,
    A,
    B,
    cu_seqlens,
    initial_state=None,
    dt_bias=None,
    output_transition=False,
    dt_softplus=True,
    dt_min=0.0,
    dt_max=None,
    batch_invariant=False,
    plan_name: Optional[str] = None,
):
    total, H, V = x.shape
    K = B.shape[2]
    N = cu_seqlens.shape[0] - 1
    final_state = x.new_empty((N, H, V, K), dtype=torch.float32)
    transition = x.new_empty((N, H) if output_transition else (0,), dtype=torch.float32)
    return final_state, transition


@cpp_launched
def run_mamba2_summary_bwd(
    dy: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    C: torch.Tensor,
    cu_seqlens: torch.Tensor,
    d_final_state: Optional[torch.Tensor] = None,
    dt_bias: Optional[torch.Tensor] = None,
    output_transition: bool = False,
    dt_softplus: bool = True,
    dt_min: float = 0.0,
    dt_max: Optional[float] = None,
    batch_invariant: bool = False,
    plan_name: Optional[str] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Internal Mamba-2 backward summary over a cached single-node MAMBA2_SUMMARY_BWD pygraph.  Returns
    ``(d_initial_state, transition)``: the state gradient at the start of every sequence under ``d_final_state`` (zero
    end gradient without one; float32) and the log2 of every sequence's decay product, float32
    ``[N, H]``, zero-size unless ``output_transition``."""
    total, H, V = dy.shape
    G, K = C.shape[1], C.shape[2]
    device = dy.device
    check_dtype("dy", dy, (torch.float16, torch.bfloat16))
    check_dtype("C", C, dy.dtype)
    N = check_summary_args("mamba2_summary_bwd", dt, A, C, cu_seqlens, dt_bias, d_final_state, "d_final_state", total, H, device)
    dt_max_value = float("inf") if dt_max is None else float(dt_max)
    if float(dt_min) > dt_max_value:
        raise ValueError(f"mamba2_summary_bwd: dt_min ({dt_min}) must not exceed dt_max ({dt_max_value})")
    if 0 in dy.stride():
        dy = dy.contiguous()
    cache_key = make_bprop_cache_key(
        "mamba2_summary_bwd",
        total,
        N,
        H,
        G,
        K,
        V,
        dy.dtype,
        cu_seqlens.dtype,
        dt.dtype,
        A.dtype,
        dt_bias.dtype if dt_bias is not None else None,
        d_final_state.dtype if d_final_state is not None else None,
        bool(output_transition),
        bool(batch_invariant),
        bool(dt_softplus),
        float(dt_min),
        dt_max_value,
        device,
        plan_name,
    )
    if cache_key not in summary_cache:
        built = build_summary_bwd_graph(
            total,
            N,
            H,
            G,
            K,
            V,
            torch_dtype_to_cudnn(dy.dtype),
            torch_dtype_to_cudnn(dt.dtype),
            torch_dtype_to_cudnn(A.dtype),
            torch_dtype_to_cudnn(dt_bias.dtype) if dt_bias is not None else None,
            torch_dtype_to_cudnn(d_final_state.dtype) if d_final_state is not None else None,
            torch_dtype_to_cudnn(cu_seqlens.dtype),
            bool(output_transition),
            bool(batch_invariant),
            bool(dt_softplus),
            float(dt_min),
            dt_max_value,
        )
        select_plan(built[0], plan_name)
        summary_cache[cache_key] = built
    graph, t = summary_cache[cache_key]
    d_initial_state = torch.empty(N, H, V, K, dtype=torch.float32, device=device)
    variant_pack = {t["q"]: C, t["k"]: C, t["g"]: dt, t["a"]: A, t["cu"]: cu_seqlens, t["dO"]: dy, t["dstate0"]: d_initial_state}
    if d_final_state is not None:
        variant_pack[t["dfs"]] = d_final_state
    if dt_bias is not None:
        variant_pack[t["dt_bias"]] = dt_bias
    transition = torch.empty(0, dtype=torch.float32, device=device)
    if output_transition:
        transition = torch.empty(N, H, dtype=torch.float32, device=device)
        variant_pack[t["transition"]] = transition
    workspace, handle = make_execution_resources(graph, device)
    execute_graph(graph, variant_pack, workspace, handle)
    return d_initial_state, transition


mamba2_summary_bwd_op = torch.library.custom_op("cudnn::mamba2_summary_bwd", run_mamba2_summary_bwd, mutates_args=())


@mamba2_summary_bwd_op.register_fake
def mamba2_summary_bwd_fake(
    dy,
    dt,
    A,
    C,
    cu_seqlens,
    d_final_state=None,
    dt_bias=None,
    output_transition=False,
    dt_softplus=True,
    dt_min=0.0,
    dt_max=None,
    batch_invariant=False,
    plan_name: Optional[str] = None,
):
    total, H, V = dy.shape
    K = C.shape[2]
    N = cu_seqlens.shape[0] - 1
    d_initial_state = dy.new_empty((N, H, V, K), dtype=torch.float32)
    transition = dy.new_empty((N, H) if output_transition else (0,), dtype=torch.float32)
    return d_initial_state, transition


def mamba2_summary(
    x: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    cu_seqlens: torch.Tensor,
    *,
    initial_state: Optional[torch.Tensor] = None,
    dt_bias: Optional[torch.Tensor] = None,
    dt_softplus: bool = True,
    dt_min: float = 0.0,
    dt_max: Optional[float] = None,
    batch_invariant: bool = False,
    plan_name: Optional[str] = None,
):
    """Mamba-2 per-span summary for context parallelism: the state chain alone over each sequence, returning
    ``(final_state, transition)`` with ``final_state`` ``[N, H, P, N_state]`` the state after the last token under
    ``initial_state`` (zero when ``None``; float32) and ``transition`` ``[N, H]`` float32 the
    log2 of the span's decay product ``gamma = exp(A sum_t dt_t)``, so that across spans ``S_final = gamma S_init +
    S_H`` (the transition is a scalar per head: no matrix).  Both outputs are non-differentiable.  THD layout and the
    dt transform match :func:`mamba2` (x ``[total_tokens, H, P]``, dt ``[total_tokens, H]`` raw, A ``[H]``, B
    ``[total_tokens, G, N_state]``, cu_seqlens ``[N+1]`` int32/int64).

    Args:
        plan_name: pin one execution plan by name (``mamba2_summary_frost``).
    """
    if x.dim() != 3 or B.dim() != 3 or dt.dim() != 2:
        raise ValueError("expected THD [total_tokens, heads, dim] tensors")
    final_state, transition = summary_dispatch(
        torch.ops.cudnn.mamba2_summary,
        run_mamba2_summary,
        x,
        dt,
        A,
        B,
        cu_seqlens,
        initial_state=initial_state,
        dt_bias=dt_bias,
        output_transition=True,
        dt_softplus=bool(dt_softplus),
        dt_min=float(dt_min),
        dt_max=None if dt_max is None else float(dt_max),
        batch_invariant=bool(batch_invariant),
        plan_name=plan_name,
    )
    return final_state, transition


def mamba2_summary_bwd(
    dy: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    C: torch.Tensor,
    cu_seqlens: torch.Tensor,
    *,
    d_final_state: Optional[torch.Tensor] = None,
    dt_bias: Optional[torch.Tensor] = None,
    output_transition: bool = False,
    dt_softplus: bool = True,
    dt_min: float = 0.0,
    dt_max: Optional[float] = None,
    batch_invariant: bool = False,
    plan_name: Optional[str] = None,
):
    """Mamba-2 per-span backward summary for context parallelism: the reverse state-gradient recurrence over each
    sequence, returning ``d_initial_state`` ``[N, H, P, N_state]`` (the incoming state gradient under ``d_final_state``;
    the pure summary term with ``None``; float32) and, with ``output_transition=True``, also
    ``transition`` ``[N, H]`` float32, the log2 of the span's decay product, so that across spans ``dS_init = gamma
    dS_final + dS_G``.  The outputs are non-differentiable.  THD layout and the dt transform match :func:`mamba2`
    (dy ``[total_tokens, H, P]`` in the io dtype, dt ``[total_tokens, H]`` raw, A ``[H]``, C ``[total_tokens, G,
    N_state]``, cu_seqlens ``[N+1]``); B and x play no part in the state-gradient recurrence.

    Args:
        plan_name: pin one execution plan by name (``mamba2_summary_frost``).
    """
    if dy.dim() != 3 or C.dim() != 3 or dt.dim() != 2:
        raise ValueError("expected THD [total_tokens, heads, dim] tensors")
    d_initial_state, transition = summary_dispatch(
        torch.ops.cudnn.mamba2_summary_bwd,
        run_mamba2_summary_bwd,
        dy,
        dt,
        A,
        C,
        cu_seqlens,
        d_final_state=d_final_state,
        dt_bias=dt_bias,
        output_transition=bool(output_transition),
        dt_softplus=bool(dt_softplus),
        dt_min=float(dt_min),
        dt_max=None if dt_max is None else float(dt_max),
        batch_invariant=bool(batch_invariant),
        plan_name=plan_name,
    )
    if output_transition:
        return d_initial_state, transition
    return d_initial_state
