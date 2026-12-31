# Copyright 2026 Cursor Research
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Derived from Mixture-of-Kittens (https://github.com/cursor/mixture-of-kittens, commit 22fc95ae);
# ported to CuTe DSL and modified by NVIDIA.

"""The operator API: ``cutemok_prepare``, ``cutemok_forward``, ``cutemok_backward``, ``cutemok_quantize_weights`` and
``cutemok_quantize_input`` over the input types ``CuteMoKConfig``, ``CuteMoKPlan`` and ``CuteMoKSplitWeight`` (the names cuDNN frontend exports
as ``cudnn.ops.*``).

The operator functions are thin wrappers over ``functional``: ``prepare`` is ``make_plan``; ``forward`` and
``backward`` run the layer functions' calls (``build_schedule`` + ``forward``, ``backward``) on the plan's workspace,
with every kernel compiled by ``prepare``.  The wrappers add the decline of an input layout or dtype the kernels do
not serve, raised as ``NotImplementedError`` naming the tensor before anything is launched.  ``prepare`` compiles
the kernels and allocates what persists across calls: the symmetric workspace and the backward's counter storage.
``forward`` and ``backward`` compile nothing and allocate their results and their scratch (the scheduler's
intermediate counts and the forward's counters among it) on every call (the current stream's
caching allocator on the plan's device: a CUDA graph capture's private pool inside one); the scratch is released
as soon as the megakernel is enqueued, before the epilogue allocates the output.
``cutemok_quantize_weights`` turns BF16 routed weights into the MXFP8 forms the forward and backward take;
``cutemok_quantize_input`` turns the BF16 shared-expert input into the MXFP8 forms ``x_shared_quantized`` takes.
"""

import torch
import torch.distributed as dist

from cudnn._tupledict import TupleDict
from cudnn.moe_ep._cutemok import ops
from cudnn.moe_ep._cutemok.functional import (
    CuteMoKConfig,
    CuteMoKForwardContext,
    CuteMoKPlan,
    CuteMoKSchedule,
    CuteMoKSplitWeight,
    _backward,
    _build_schedule,
    _decline_neg_view,
    _forward,
    _plan_workspace,
    _require_backward_gate,
    _require_plan_gate,
    _validate_shared_quantized,
    make_plan,
)

#: The keys of the backward's result, in order.  The ninth is the shared output gate weight's gradient (None without
#: the gate).
_BACKWARD_RESULT_NAMES = (
    "d_x",
    "d_router_weights",
    "d_w_routed_gate",
    "d_w_routed_up",
    "d_w_routed_down",
    "d_w_shared_gate",
    "d_w_shared_up",
    "d_w_shared_down",
    "d_w_output_gate",
)

__all__ = [
    "CuteMoKConfig",
    "CuteMoKPlan",
    "CuteMoKSplitWeight",
    "cutemok_backward",
    "cutemok_forward",
    "cutemok_prepare",
    "cutemok_quantize_input",
    "cutemok_quantize_weights",
]
# CuteMoKConfig: the runtime configuration of every call (communication SMs, macrobatch / minibatch sizes, schedule
# capacity).  CuteMoKPlan: what ``cutemok_prepare`` returns; it owns the workspace and the backward's counters.
# CuteMoKSplitWeight: a routed weight held in per-expert allocations (``CuteMoKSplitWeight.from_experts``).


def _decline_layout(name: str, tensor, dtype: torch.dtype) -> None:
    """``NotImplementedError`` for a tensor the execute steps do not read natively: they take contiguous
    ``[num_local_tokens, ...]`` tensors of one dtype and never convert or copy them into another layout."""
    if tensor is None:
        return
    if not isinstance(tensor, torch.Tensor):
        raise NotImplementedError(f"{name} must be a torch.Tensor; got {type(tensor).__name__}")
    if tensor.dtype != dtype or tensor.ndim != 2 or not tensor.is_contiguous():
        raise NotImplementedError(
            f"{name}: only a contiguous 2-D {dtype} tensor is supported; got {tensor.dtype} of shape "
            f"{tuple(tensor.shape)} and strides {tuple(tensor.stride())}"
        )
    _decline_neg_view(name, tensor)


def _decline_shared_weights(plan, weights) -> None:
    """The shared weights' precision must match the plan's ``shared_precision`` (and ``has_shared``)."""
    if not isinstance(plan, CuteMoKPlan):
        raise TypeError("plan must come from cutemok_prepare")
    if not plan.has_shared:
        if any(w is not None for w in weights):
            raise NotImplementedError("shared weights were passed to a routed-only plan (has_shared=False)")
        return
    for name, weight in zip(("shared_gate_weights", "shared_up_weights", "shared_down_weights"), weights):
        if weight is None:
            raise NotImplementedError(f"{name}: required for a plan prepared with has_shared=True")
        if isinstance(weight, tuple):
            form = "mxfp8"
        elif isinstance(weight, torch.Tensor) and weight.dtype == torch.bfloat16:
            form = "bf16"
        else:
            raise NotImplementedError(
                f"{name}: a BF16 tensor or an MXFP8 (data, scale, ...) tuple is supported; " f"got {getattr(weight, 'dtype', type(weight).__name__)}"
            )
        if form != plan.shared_precision:
            raise NotImplementedError(f"{name}: {form} shared weights on a plan prepared for {plan.shared_precision} (cutemok_prepare's shared_precision)")
        _decline_neg_view(name, weight)


def _decline_routed_weights(plan, weights) -> None:
    """The routed weights' form must be the plan's: BF16 tensors (or BF16 ``CuteMoKSplitWeight``) for a BF16 plan,
    MXFP8 tuples (or ``CuteMoKSplitWeight`` with scales) for an MXFP8 plan."""
    if not isinstance(plan, CuteMoKPlan):
        raise TypeError("plan must come from cutemok_prepare")
    for name, weight in zip(("routed_gate_weights", "routed_up_weights", "routed_down_weights"), weights):
        if isinstance(weight, tuple) or (isinstance(weight, CuteMoKSplitWeight) and weight.scale is not None):
            form = "mxfp8"
        elif isinstance(weight, CuteMoKSplitWeight) or (isinstance(weight, torch.Tensor) and weight.dtype == torch.bfloat16):
            form = "bf16"
        else:
            raise NotImplementedError(
                f"{name}: a BF16 tensor, an MXFP8 (data, scale, ...) tuple or a CuteMoKSplitWeight is supported; "
                f"got {getattr(weight, 'dtype', type(weight).__name__)}"
            )
        if form != plan.routed_precision:
            raise NotImplementedError(f"{name}: {form} routed weights on a plan prepared for {plan.routed_precision} " "(cutemok_prepare's routed_precision)")
        _decline_neg_view(name, weight)


def cutemok_prepare(
    config: CuteMoKConfig,
    group: dist.ProcessGroup,
    *,
    device: torch.device,
    max_tokens_per_rank: int,
    hidden_size: int,
    intermediate_size: int,
    num_local_experts: int,
    topk: int,
    routed_hidden_size: int | None = None,
    swiglu_clamped: bool = False,
    situ: bool = False,
    has_shared: bool = True,
    split_routed_weights: bool = False,
    shared_output_gate: bool = False,
    backward: bool = True,
    main_grad_dtype: torch.dtype | None = None,
    routed_precision: str = "bf16",
    native_columnwise: bool = False,
    shared_precision: str = "bf16",
    recompute_forward_context: bool = False,
) -> CuteMoKPlan:
    """Prepare one layer configuration: compile every kernel the forward and backward launch and allocate what
    persists across their calls, the symmetric workspace and the backward's counters.  Collective over ``group``;
    outside CUDA graph capture.

    The arguments are ``cudnn.moe_ep._cutemok.functional.make_plan``'s, which this calls.  The token count, macrobatch /
    minibatch sizes and communication SMs are not part of the plan: they are runtime values of every call (token
    counts up to ``max_tokens_per_rank``; macrobatches up to ``config.macrobatch_size``).

    By default, backward consumes the full forward context. With ``recompute_forward_context=True``, pass
    ``saved.without_routed()`` to replay routed activations from the first macrobatch onward. For an ungated
    layer the same plan also accepts ``None`` to recompute shared FC1 in the backward megakernel.
    Forward returns the full context in both modes.

    The workspace is the plan's own (not cached or shared with another plan): the symmetric buffers, dominated by
    the two BF16 [max_tokens_per_rank * topk, routed_hidden_size] buffers of the routed rows' results (combine) and
    input gradients, next to two [max_tokens_per_rank, routed_hidden_size] BF16 buffers (staged x and dY), the
    router weights and their gradients and the gathered routes.  The backward's counters are small (with the BF16
    backward's router-weight storage, ``config.macrobatch_size * (1 + intermediate_size / 128)`` FP32 values, the
    largest); the forward's counters and the macrobatch-sized scratch are allocated per call, not here.  One plan
    serves every layer of the same configuration: pass it to all of them.  Calls on a plan run in stream order and
    must not overlap.  Each persistent megakernel claims communication roles and compute tasks dynamically from
    per-launch zeroed counters (arrivals alternate communication and compute roles, every communication block is taken
    from an atomic counter), so a single megakernel launch progresses whenever at least two schedulable cluster slots
    (one communication and one compute cluster, 4 SMs) are available in the launch stream's device or Green Context SM
    partition, whatever ``num_comm_sms`` is, and any concurrent work sharing that partition can finish independently
    without waiting on this kernel (do not overlap multiple persistent megakernels on one partition unless two cluster
    slots per megakernel fit).  Keep the plan until every call
    and graph replay that uses it has finished on every rank of
    the group; then drop it on every rank, outside graph capture, which frees the workspace.  Synchronize first (for
    example ``torch.cuda.synchronize()`` and a barrier over the group): the other ranks write into this rank's
    buffers.

    Returns:
        CuteMoKPlan.
    """
    return make_plan(
        config,
        group,
        device=device,
        max_tokens_per_rank=max_tokens_per_rank,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        num_local_experts=num_local_experts,
        topk=topk,
        routed_hidden_size=routed_hidden_size,
        swiglu_clamped=swiglu_clamped,
        situ=situ,
        has_shared=has_shared,
        split_routed_weights=split_routed_weights,
        shared_output_gate=shared_output_gate,
        backward=backward,
        main_grad_dtype=main_grad_dtype,
        routed_precision=routed_precision,
        native_columnwise=native_columnwise,
        shared_precision=shared_precision,
        recompute_forward_context=recompute_forward_context,
    )


def cutemok_forward(
    x: torch.Tensor,
    top_experts: torch.Tensor,
    router_weights: torch.Tensor,
    shared_gate_weights: torch.Tensor | tuple | None,
    shared_up_weights: torch.Tensor | tuple | None,
    shared_down_weights: torch.Tensor | tuple | None,
    routed_gate_weights: torch.Tensor | tuple | CuteMoKSplitWeight,
    routed_up_weights: torch.Tensor | tuple | CuteMoKSplitWeight,
    routed_down_weights: torch.Tensor | tuple | CuteMoKSplitWeight,
    *,
    plan: CuteMoKPlan,
    config: CuteMoKConfig,
    swiglu_limit: float | None = None,
    routed_input: torch.Tensor | None = None,
    shared_output_gate_weight: torch.Tensor | None = None,
    situ_beta: tuple[float, float] | None = None,
    x_shared_quantized: tuple | None = None,
) -> TupleDict:
    """Dispatch the tokens to their top-k experts, run the expert MLPs and combine the results.  Collective over
    the plan's group; every rank passes the same token count.

    Allocates its results (the output, the schedule and the saved activations) and its scratch (``torch.empty``)
    and launches the route all-gather, a barrier and the three scheduler kernels, then the staging copy, a barrier,
    the counter reset, the forward megakernel, a barrier, gated the GEMM and sigmoid of G, and the epilogue.  The
    scratch (MXFP8: the e4m3 x / Hidden of a macrobatch; the routed Y rows) is released once the megakernel is
    enqueued.  Every element of the results is written by the kernels (unused schedule capacity is never read), so
    nothing is zeroed.

    Inputs:
        x:                 bfloat16 [T, hidden_size], T a multiple of 256 in [512, max_tokens_per_rank]
        top_experts:       int32 [T, topk], global expert ids; -1 marks an unused route slot
        router_weights:    float32 [T, topk]
        shared_*_weights:  bfloat16 [I, H], [I, H], [H, I]; MXFP8 (data, scale) tuples (the forward forms of
                           ``cutemok_quantize_weights`` when ``shared_precision="mxfp8"``); or three None for a
                           layer without a shared expert
        routed_*_weights:  bfloat16 [E_local, I, H], [E_local, I, H], [E_local, H, I]; MXFP8 (data, scale)
                           tuples (the forward forms of ``cutemok_quantize_weights``); or CuteMoKSplitWeight
                           (``CuteMoKSplitWeight.from_experts``).  One object as both gate and up: a combined FC1.
        plan:              from cutemok_prepare
        config:            CuteMoKConfig of this call
        shared_output_gate_weight: bfloat16 [1, hidden_size], given exactly when the plan was prepared with
                           ``shared_output_gate=True``: the shared output is scaled by G = sigmoid(x @ w^T)
        swiglu_limit, routed_input, situ_beta: the options of ``cudnn.moe_ep._cutemok.functional.forward_execute``
        x_shared_quantized: with ``shared_precision="mxfp8"``, the MXFP8 forms of ``x`` from
                           ``cutemok_quantize_input(x)`` (4-tuple or the rowwise pair from ``include_transposed=False``).
                           Forward reads the provided rowwise pair. None
                           (default): the call quantizes ``x`` itself.  Either way the results are the same, bit for
                           bit.

    Returns:
        TupleDict(output, schedule, forward_context): ``output`` is bfloat16 [T, routed_hidden_size] (with differing hiddens
        the pair (y_shared, y_routed)). Keep ``schedule`` unchanged until backward. Keep the full ``forward_context``
        by default. With ``recompute_forward_context=True``, retain only ``forward_context.without_routed()``
        or discard the entire context if there is no shared output gate.
    """
    for name, tensor, dtype in (
        ("x", x, torch.bfloat16),
        ("top_experts", top_experts, torch.int32),
        ("router_weights", router_weights, torch.float32),
        ("routed_input", routed_input, torch.bfloat16),
    ):
        _decline_layout(name, tensor, dtype)
    _decline_routed_weights(plan, (routed_gate_weights, routed_up_weights, routed_down_weights))
    _decline_shared_weights(plan, (shared_gate_weights, shared_up_weights, shared_down_weights))
    _decline_neg_view("shared_output_gate_weight", shared_output_gate_weight)
    _decline_neg_view("x_shared_quantized", x_shared_quantized)
    _require_plan_gate(plan, shared_output_gate_weight)
    from cudnn.moe_ep._cutemok.cutedsl._host_common import compiled_only

    workspace = _plan_workspace(plan, x, "x")
    if x_shared_quantized is not None:
        if plan.shared_precision != "mxfp8":
            raise ValueError("x_shared_quantized requires shared_precision='mxfp8'")
        _validate_shared_quantized(workspace, x_shared_quantized)
        from cudnn.moe_ep._cutemok.functional import _check_no_byte_overlap

        full_ws = plan.workspace
        _check_no_byte_overlap(
            [(f"x_shared_quantized[{idx}]", item) for idx, item in enumerate(x_shared_quantized)],
            [
                ("plan.workspace.all_gather_top_experts_buffer", full_ws.all_gather_top_experts_buffer),
                ("plan.workspace.x_buffer", full_ws.x_buffer),
                ("plan.workspace.router_weight_buffer", full_ws.router_weight_buffer),
                ("plan.workspace.combine_buffer", full_ws.combine_buffer),
                ("plan.workspace.d_y_buffer", full_ws.d_y_buffer),
                ("plan.workspace.d_x_routed_buffer", full_ws.d_x_routed_buffer),
                ("plan.workspace.d_router_weight_buffer", full_ws.d_router_weight_buffer),
            ],
            what="cutemok_forward",
        )
    with compiled_only():
        schedule = _build_schedule(workspace, config, top_experts, plan.num_local_experts)
        output, forward_context = _forward(
            config,
            workspace,
            schedule,
            x,
            router_weights,
            shared_gate_weights,
            shared_up_weights,
            shared_down_weights,
            routed_gate_weights,
            routed_up_weights,
            routed_down_weights,
            swiglu_limit,
            routed_input,
            shared_output_gate_weight=shared_output_gate_weight,
            situ_beta=situ_beta,
            x_shared_quantized=x_shared_quantized,
        )
    return TupleDict(output=output, schedule=schedule, forward_context=forward_context)


def cutemok_backward(
    grad_output: torch.Tensor,
    x: torch.Tensor,
    router_weights: torch.Tensor,
    shared_gate_weights: torch.Tensor | tuple | None,
    shared_up_weights: torch.Tensor | tuple | None,
    shared_down_weights: torch.Tensor | tuple | None,
    routed_gate_weights: torch.Tensor | tuple | CuteMoKSplitWeight,
    routed_up_weights: torch.Tensor | tuple | CuteMoKSplitWeight,
    routed_down_weights: torch.Tensor | tuple | CuteMoKSplitWeight,
    schedule: CuteMoKSchedule,
    forward_context: CuteMoKForwardContext | None,
    *,
    plan: CuteMoKPlan,
    config: CuteMoKConfig,
    main_grads: tuple | None = None,
    main_grad_storage_tables: tuple | None = None,
    swiglu_limit: float | None = None,
    routed_grad_output: torch.Tensor | None = None,
    routed_input: torch.Tensor | None = None,
    zero_unrouted_router_grads: bool = True,
    shared_output_gate_weight: torch.Tensor | None = None,
    shared_output_gate_main_grad: torch.Tensor | None = None,
    x_shared_quantized: tuple | None = None,
    d_y_shared_quantized: tuple | None = None,
    situ_beta: tuple[float, float] | None = None,
) -> TupleDict:
    """The gradients of ``cutemok_forward`` with respect to x, the router weights, the six weights and the shared
    output gate's weight.  Collective over the plan's group.  Allocates its results and its scratch
    (``torch.empty``; every element is written by the kernels, so nothing is zeroed) and launches (gated: the fused
    G * dY / dZ kernel;) the staging copy, a barrier, the counter reset, the metadata builder (BF16; MXFP8 when the
    schedule can hold multiple macrobatches or backward replays the first), the MXFP8 tensormap prologue, the backward megakernel, a
    barrier, the epilogue, the router-weight gradient copy and, with
    ``zero_unrouted_router_grads``, the masking of unrouted slots (gated: the gate weight's gradient GEMM and the
    fused merge into d_x).  The megakernel's scratch is released once it is enqueued, before the epilogue and the
    router-gradient copy allocate. Recomputed activations use per-call scratch.

    Inputs: the forward's, with the weights' backward forms (MXFP8: (e4m3, scale, e4m3_t, scale_t) for gate / up,
    (e4m3_t, scale_t) for down, the backward forms of ``cutemok_quantize_weights``), and:
        grad_output:          bfloat16 [T, hidden_size]
        schedule:             the forward's schedule
        forward_context:      the full context by default. With ``recompute_forward_context=True``, pass
                              ``saved.without_routed()`` to replay routed activations or ``None`` to also
                              recompute shared FC1. A shared output gate requires ``saved.without_routed()``
                              in recompute mode to retain the shared output and gate. For MXFP8 shared FC1
                              recomputation, pass both orientations of the shared gate and up weights.
        situ_beta:            for SiTU-GLU with ``forward_context=None``, pass the forward's ``(beta1, beta2)``.
                              A retained context supplies the betas and any explicit values must match.
        main_grads:           the six buffers the weight gradients are accumulated into (FP32 or BF16, the plan's
                              ``main_grad_dtype``), ordered shared / routed per matrix (gate, up, down), None
                              where a routed-only layer has no shared weight; None (default): the gradients are
                              allocated and returned
        main_grad_storage_tables: with CuteMoKSplitWeight routed weights (which accumulate into ``main_grads``),
                              the routed gate / up / down main_grads' per-expert base addresses: three int64
                              [E_local] CUDA tensors, in expert order (a combined FC1 passes one table as both
                              gate and up); ``main_grads`` holds the first expert's buffers. Because these are
                              opaque device address tables (not read back to the host to keep backward zero-sync
                              and CUDA Graph safe), callers passing ``x_shared_quantized`` or
                              ``d_y_shared_quantized`` must ensure they do not overlap any per-expert buffer
                              referenced by ``main_grad_storage_tables``.
        swiglu_limit, routed_grad_output, routed_input, zero_unrouted_router_grads:
                              the options of ``cudnn.moe_ep._cutemok.functional.backward_execute``
        shared_output_gate_weight: the forward's, unchanged (a gated forward context requires it)
        shared_output_gate_main_grad: optional BF16 or FP32 [1, hidden_size] buffer the gate weight's gradient
                              is added into
        x_shared_quantized: optional 4-tuple from ``cutemok_quantize_input(x)`` for an MXFP8 shared expert.
                              Backward requires the transposed pair. Both rowwise entries may be None.
                              Backward reuses available forms and quantizes missing ones from ``x``
                              (the rowwise pair is needed for shared FC1 recomputation).
        d_y_shared_quantized: optional 4-tuple from ``cutemok_quantize_input(grad_output)`` for an MXFP8 shared
                              expert without an output gate. With ``shared_output_gate=True``, omit this argument.
                              Backward quantizes the gated gradient ``G * grad_output`` internally.

    Returns:
        TupleDict of ``backward_execute``'s nine entries, in its order: d_x (bfloat16 [T, hidden_size]; with
        differing hiddens the pair (d_x_shared, d_routed_input)), d_router_weights (float32 [T, topk]),
        d_w_routed_gate, d_w_routed_up, d_w_routed_down, d_w_shared_gate, d_w_shared_up and d_w_shared_down
        (bfloat16, shaped like the weights; a combined FC1's gate and up are the halves of one allocation; with
        ``main_grads`` the entries alias the buffers they were added into), and d_w_output_gate: the gate weight's
        float32 [1, hidden_size] gradient (the ``shared_output_gate_main_grad`` it was added into, if given; None
        without the gate).
    """
    for name, tensor, dtype in (
        ("grad_output", grad_output, torch.bfloat16),
        ("x", x, torch.bfloat16),
        ("router_weights", router_weights, torch.float32),
        ("routed_grad_output", routed_grad_output, torch.bfloat16),
        ("routed_input", routed_input, torch.bfloat16),
    ):
        _decline_layout(name, tensor, dtype)
    _decline_routed_weights(plan, (routed_gate_weights, routed_up_weights, routed_down_weights))
    _decline_shared_weights(plan, (shared_gate_weights, shared_up_weights, shared_down_weights))
    _decline_neg_view("shared_output_gate_weight", shared_output_gate_weight)
    _decline_neg_view("x_shared_quantized", x_shared_quantized)
    _decline_neg_view("d_y_shared_quantized", d_y_shared_quantized)
    _require_backward_gate(plan, forward_context, shared_output_gate_weight)
    workspace = _plan_workspace(plan, x, "x")
    if plan.backward_storage is None:
        raise ValueError("the plan was prepared without the backward (cutemok_prepare(backward=False))")
    if forward_context is not None and not isinstance(forward_context, CuteMoKForwardContext):
        raise TypeError("forward_context must be a CuteMoKForwardContext or None")
    is_recompute = forward_context is None or forward_context.x_routed is None
    if is_recompute and not plan.recompute_forward_context:
        raise ValueError("recompute_forward_context=False requires the full forward_context")
    if not is_recompute and plan.recompute_forward_context:
        raise ValueError("recompute_forward_context=True requires forward_context=None or forward_context.without_routed()")
    if forward_context is None and bool(situ_beta is not None) != plan._situ:
        raise ValueError("with forward_context=None, pass situ_beta exactly when the plan was prepared with situ=True")
    eff_x_sh = x_shared_quantized if x_shared_quantized is not None else getattr(forward_context, "x_shared_mxfp8", None)
    if eff_x_sh is not None or d_y_shared_quantized is not None:
        from cudnn.moe_ep._cutemok.functional import _check_no_byte_overlap

        full_ws = plan.workspace
        bwd_srcs = []
        if isinstance(eff_x_sh, tuple):
            lbl = "x_shared_quantized" if x_shared_quantized is not None else "forward_context.x_shared_mxfp8"
            bwd_srcs.extend((f"{lbl}[{idx}]", item) for idx, item in enumerate(eff_x_sh))
        if isinstance(d_y_shared_quantized, tuple):
            bwd_srcs.extend((f"d_y_shared_quantized[{idx}]", item) for idx, item in enumerate(d_y_shared_quantized))
        if bwd_srcs:
            _check_no_byte_overlap(
                bwd_srcs,
                [
                    ("plan.workspace.all_gather_top_experts_buffer", full_ws.all_gather_top_experts_buffer),
                    ("plan.workspace.x_buffer", full_ws.x_buffer),
                    ("plan.workspace.router_weight_buffer", full_ws.router_weight_buffer),
                    ("plan.workspace.combine_buffer", full_ws.combine_buffer),
                    ("plan.workspace.d_y_buffer", full_ws.d_y_buffer),
                    ("plan.workspace.d_x_routed_buffer", full_ws.d_x_routed_buffer),
                    ("plan.workspace.d_router_weight_buffer", full_ws.d_router_weight_buffer),
                ],
                what="cutemok_backward",
            )
    from cudnn.moe_ep._cutemok.cutedsl._host_common import compiled_only

    with compiled_only():
        gradients = _backward(
            config,
            workspace,
            schedule,
            forward_context,
            grad_output,
            x,
            router_weights,
            shared_gate_weights,
            shared_up_weights,
            shared_down_weights,
            routed_gate_weights,
            routed_up_weights,
            routed_down_weights,
            swiglu_limit,
            main_grads,
            main_grad_storage_tables,
            routed_grad_output,
            routed_input,
            shared_output_gate_weight=shared_output_gate_weight,
            shared_output_gate_main_grad=shared_output_gate_main_grad,
            zero_unrouted_router_grads=zero_unrouted_router_grads,
            storage=plan.backward_storage,
            x_shared_quantized=x_shared_quantized,
            d_y_shared_quantized=d_y_shared_quantized,
            situ_beta=situ_beta,
        )
    return TupleDict(zip(_BACKWARD_RESULT_NAMES, gradients, strict=True))


def cutemok_quantize_input(x: torch.Tensor, *, include_transposed: bool = True) -> tuple:
    """Quantize the BF16 shared-expert input ``x`` to MXFP8 ahead of the call, for a plan prepared with
    ``shared_precision="mxfp8"``: pass the result as ``x_shared_quantized=`` to ``cutemok_forward`` (and the 4-tuple
    to ``cutemok_backward``) so the input quantization runs outside the call; omitted, the calls quantize ``x``
    themselves. For an ungated shared expert, pass the 4-tuple for ``grad_output`` as ``d_y_shared_quantized``.
    With ``shared_output_gate=True``, prequantize only ``x``. Backward applies the gate before quantizing the gradient.
    The results are allocated on ``x``'s device on the current stream.

    Inputs:
        x: bfloat16 [T, H], contiguous, 16-byte aligned, on a CUDA device, T and H positive multiples of 128
           (the call's ``x``, or the backward's ``grad_output``)
        include_transposed: bool; also return the columnwise forms the backward's weight gradient reads (training);
                            False returns the rowwise pair only (forward-only use)

    Returns:
        (x_fp8, x_sc, x_fp8_t, x_sc_t), or (x_fp8, x_sc) with ``include_transposed=False``: x_fp8 float8_e4m3fn
        [T, H], x_sc uint8 [T // 128, H // 128, 32, 16], x_fp8_t float8_e4m3fn [H, T] and x_sc_t uint8
        [H // 128, T // 128, 32, 16] (one E8M0 scale per 32 consecutive elements of a row, tcgen05 layout).
        The tuple must correspond to the same tensor passed to ``cutemok_forward`` / ``cutemok_backward`` (``x``
        for ``x_shared_quantized``, ``grad_output`` for ``d_y_shared_quantized``).
    """
    if not isinstance(include_transposed, bool):
        raise TypeError(f"include_transposed must be a bool; got {type(include_transposed).__name__}")
    if x is None:
        raise TypeError("x must be a torch.Tensor; got None")
    _decline_layout("x", x, torch.bfloat16)
    if not x.is_cuda:
        raise ValueError(f"x must be on a CUDA device; got {x.device}")
    rows, hidden = x.shape
    if rows % 128 or hidden % 128 or not rows or not hidden:
        raise ValueError(f"MXFP8 quantized input needs T, H positive multiples of 128; got T {rows}, H {hidden}")
    if x.data_ptr() % 16:
        raise ValueError("x must be 16-byte aligned")
    with torch.cuda.device(x.device):
        quantized = ops.mxfp8_quantize(x, True, bool(include_transposed))
    return tuple(quantized) if include_transposed else (quantized[0], quantized[1])


def _check_bf16_weight(name: str, weight) -> None:
    if not isinstance(weight, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor; got {type(weight).__name__}")
    if weight.dtype != torch.bfloat16:
        raise TypeError(f"{name} must be bfloat16; got {weight.dtype}")
    if weight.ndim not in (2, 3):
        raise ValueError(f"{name} must be 2-D [rows, columns] (shared) or 3-D [E_local, rows, columns] (routed); got shape {tuple(weight.shape)}")
    _decline_neg_view(name, weight)


def cutemok_quantize_weights(gate: torch.Tensor, up: torch.Tensor, down: torch.Tensor) -> TupleDict:
    """Quantize BF16 routed (3-D ``[E_local, N, K]``) or shared (2-D ``[N, K]``) weights to the MXFP8 forms
    ``cutemok_forward`` and ``cutemok_backward`` take, for a plan prepared with ``routed_precision="mxfp8"``
    (and optionally ``shared_precision="mxfp8"``).  Call after every weight update.

    MXFP8: an E4M3 payload with one E8M0 scale per 32 consecutive elements of a row, the scales in the tcgen05
    layout the kernels read.  Every matrix is quantized in both orientations, ``[N, K]`` (rowwise) and its
    transpose ``[K, N]`` (columnwise, read by the backward's data gradient).  Allocates the results on the weights'
    device; launches on the current stream.

    Inputs:
        gate, up: bfloat16 ``[E_local, I, H]`` (routed; or one ``[E_local, 2I, H]`` tensor passed as both for a
                  combined FC1, quantized once) or bfloat16 ``[I, H]`` (shared; separate gate and up tensors)
        down:     bfloat16 ``[E_local, H, I]`` (routed) or ``[H, I]`` (shared)
        All three contiguous, 16-byte aligned, on one CUDA device; I and H positive multiples of 128.

    Returns:
        TupleDict(forward_weights, backward_weights), each a (gate, up, down) triple of tuples, splatted as the
        weights of the two calls:
            forward_weights:  (e4m3, scale) per matrix
            backward_weights: (e4m3, scale, e4m3_t, scale_t) for gate and up, (e4m3_t, scale_t) for down
        For 3-D routed weights, e4m3 is float8_e4m3fn ``[E_local, N, K]``, scale uint8
        ``[E_local * N // 128, K // 128, 32, 16]``, e4m3_t float8_e4m3fn ``[E_local, K, N]`` and scale_t uint8
        ``[E_local * K // 128, N // 128, 32, 16]``; 2-D shared weights drop the leading ``E_local`` axis.  The two
        triples share their tensors; a combined routed FC1 is one tuple under both gate and up.
    """
    combined = up is gate
    for name, weight in (("gate", gate), ("up", up), ("down", down)):
        _check_bf16_weight(name, weight)
    if up.ndim != gate.ndim or down.ndim != gate.ndim:
        raise ValueError("gate, up and down must have the same rank (all 2-D shared or all 3-D routed)")
    if gate.ndim == 2:
        if combined:
            raise ValueError("combined FC1 (gate is up) is only supported for 3-D routed weights; pass separate 2-D shared gate and up tensors")
        rows, hidden = gate.shape
        intermediate = rows
        if up.shape != gate.shape:
            raise ValueError(f"up must have gate's shape {tuple(gate.shape)}; got {tuple(up.shape)}")
        if down.shape != (hidden, intermediate):
            raise ValueError(f"down must be [H, I] = {(hidden, intermediate)} for gate {tuple(gate.shape)}; got {tuple(down.shape)}")
        if hidden % 128 or intermediate % 128 or not hidden or not intermediate:
            raise ValueError(f"MXFP8 shared weights need I, H positive multiples of 128; got I {intermediate}, H {hidden}")
    else:
        experts, rows, hidden = gate.shape
        intermediate = rows // 2 if combined else rows
        if combined and rows % 2:
            raise ValueError(f"gate is up, a combined FC1 [E_local, 2I, H]: its {rows} rows are odd")
        if up.shape != gate.shape:
            raise ValueError(f"up must have gate's shape {tuple(gate.shape)}; got {tuple(up.shape)}")
        if down.shape != (experts, hidden, intermediate):
            raise ValueError(f"down must be [E_local, H, I] = {(experts, hidden, intermediate)} for gate {tuple(gate.shape)}; got {tuple(down.shape)}")
        if experts < 1 or hidden % 128 or intermediate % 128 or not hidden or not intermediate:
            raise ValueError(f"MXFP8 routed weights need E_local >= 1 and I, H positive multiples of 128; got E_local {experts}, I {intermediate}, H {hidden}")
    for name, weight in (("gate", gate), ("up", up), ("down", down)):
        if not weight.is_cuda or weight.device != gate.device:
            raise ValueError(f"{name} must be on gate's CUDA device; got {weight.device}")
        if not weight.is_contiguous():
            raise ValueError(f"{name} must be contiguous; got strides {tuple(weight.stride())}")
        if weight.data_ptr() % 16:
            raise ValueError(f"{name} must be 16-byte aligned")
    with torch.cuda.device(gate.device):
        gate_q = tuple(ops.mxfp8_quantize(gate, True, True))
        up_q = gate_q if combined else tuple(ops.mxfp8_quantize(up, True, True))
        down_q = tuple(ops.mxfp8_quantize(down, True, True))
    gate_rowwise = gate_q[:2]
    up_rowwise = gate_rowwise if combined else up_q[:2]
    return TupleDict(forward_weights=(gate_rowwise, up_rowwise, down_q[:2]), backward_weights=(gate_q, up_q, down_q[2:]))
