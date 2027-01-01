# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""PyTorch autograd.Function drop-in wrapper for Blackwell NVFP4 MoE-EP training."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import fields
import threading
import weakref
import torch

from ._types import (
    BlockScaledTensor,
    MoeEpNvfp4BackwardWeights,
    MoeEpNvfp4ForwardWeights,
    MoeEpNvfp4FusedForwardWeights,
    MoeEpNvfp4ScaleState,
    MoeEpTrainingBackwardOutputs,
    MoeEpTrainingForwardOutputs,
    MoeFormat,
)
from ._validation import _tensor_byte_range, validate_readonly_against_outputs, validate_training_non_aliasing

# Guard caller-supplied mutable forward_record storage spans against overlapping
# microbatches (including shallow dataclass copies / shared views) and against
# post-overwrite replay on retained autograd graphs.
_LIVE_TOKENS_LOCK = threading.Lock()
_LIVE_TOKENS: list[weakref.ReferenceType[_LeaseToken]] = []


class _LeaseToken:
    __slots__ = ("spans", "active", "overwritten", "__weakref__")

    def __init__(self, spans: tuple[tuple[tuple[str, int], int, int], ...]):
        self.spans = spans
        self.active = True
        self.overwritten = False


def _record_spans(rec: MoeEpTrainingForwardOutputs) -> tuple[tuple[tuple[str, int], int, int], ...]:
    spans = []
    for f in fields(MoeEpTrainingForwardOutputs):
        t = getattr(rec, f.name)
        if isinstance(t, torch.Tensor) and t.numel() > 0:
            start, end = _tensor_byte_range(t)
            dev_key = (t.device.type, -1 if t.device.index is None else int(t.device.index))
            spans.append((dev_key, start, end))
    return tuple(spans)


def _spans_overlap(
    spans_a: tuple[tuple[tuple[str, int], int, int], ...],
    spans_b: tuple[tuple[tuple[str, int], int, int], ...],
) -> bool:
    for dev_a, start_a, end_a in spans_a:
        for dev_b, start_b, end_b in spans_b:
            if dev_a == dev_b and start_a < end_b and start_b < end_a:
                return True
    return False


def _acquire_record_lease(rec: MoeEpTrainingForwardOutputs) -> _LeaseToken:
    spans = _record_spans(rec)
    with _LIVE_TOKENS_LOCK:
        live_refs = []
        overlapping_inactive: list[_LeaseToken] = []
        for ref in _LIVE_TOKENS:
            tok = ref()
            if tok is None:
                continue
            live_refs.append(ref)
            if _spans_overlap(spans, tok.spans):
                if tok.active:
                    raise RuntimeError(
                        "forward_record storage is already owned by an unfinished nvfp4_moe_ep_apply forward; "
                        "complete backward before reusing it or pass forward_record=None for an independent tape"
                    )
                overlapping_inactive.append(tok)
        for tok in overlapping_inactive:
            tok.overwritten = True
        token = _LeaseToken(spans)
        live_refs.append(weakref.ref(token))
        _LIVE_TOKENS[:] = live_refs
        return token


def _release_record_lease(token: _LeaseToken | None) -> None:
    if token is not None:
        with _LIVE_TOKENS_LOCK:
            token.active = False


def _construct_validated(cls, values: dict):
    obj = object.__new__(cls)
    for k, v in values.items():
        object.__setattr__(obj, k, v)
    return obj


def _pack_bst(bst: BlockScaledTensor, saved: list[torch.Tensor]):
    data_idx = len(saved)
    saved.append(bst.data)
    scale_idx = len(saved)
    saved.append(bst.scale)
    return (data_idx, scale_idx, bst.format, bst.logical_shape, bst.axis, bst.scales_swizzled)


def _unpack_bst(meta, saved_tensors) -> BlockScaledTensor:
    data_idx, scale_idx, fmt, logical_shape, axis, scales_swizzled = meta
    return BlockScaledTensor(saved_tensors[data_idx], saved_tensors[scale_idx], fmt, logical_shape, axis, scales_swizzled=scales_swizzled)


def _pack_forward_record(rec: MoeEpTrainingForwardOutputs, saved: list[torch.Tensor]):
    meta = []
    for f in fields(MoeEpTrainingForwardOutputs):
        val = getattr(rec, f.name)
        if val is None:
            meta.append((f.name, None))
        else:
            meta.append((f.name, len(saved)))
            saved.append(val)
    return tuple(meta)


def _unpack_forward_record(meta, saved_tensors) -> MoeEpTrainingForwardOutputs:
    return MoeEpTrainingForwardOutputs(**{name: (None if idx is None else saved_tensors[idx]) for name, idx in meta})


def _pack_backward_weights(bw: MoeEpNvfp4BackwardWeights, saved: list[torch.Tensor]):
    def pack_norm(v):
        if isinstance(v, torch.Tensor):
            idx = len(saved)
            saved.append(v)
            return ("tensor", idx)
        return ("scalar", v)

    return (
        _pack_bst(bw.w1_transpose, saved),
        _pack_bst(bw.w2_transpose, saved),
        pack_norm(bw.w1_norm),
        pack_norm(bw.w2_norm),
        bw.scales_swizzled,
    )


def _unpack_backward_weights(meta, saved_tensors) -> MoeEpNvfp4BackwardWeights:
    w1_meta, w2_meta, n1_meta, n2_meta, scales_swizzled = meta
    return _construct_validated(
        MoeEpNvfp4BackwardWeights,
        {
            "w1_transpose": _unpack_bst(w1_meta, saved_tensors),
            "w2_transpose": _unpack_bst(w2_meta, saved_tensors),
            "w1_norm": saved_tensors[n1_meta[1]] if n1_meta[0] == "tensor" else n1_meta[1],
            "w2_norm": saved_tensors[n2_meta[1]] if n2_meta[0] == "tensor" else n2_meta[1],
            "scales_swizzled": scales_swizzled,
        },
    )


def _pack_forward_weights(fw: MoeEpNvfp4ForwardWeights | MoeEpNvfp4FusedForwardWeights, saved: list[torch.Tensor]):
    if isinstance(fw, MoeEpNvfp4FusedForwardWeights):
        items = []
        for f in fields(MoeEpNvfp4FusedForwardWeights):
            items.append((f.name, len(saved)))
            saved.append(getattr(fw, f.name))
        return ("fused", tuple(items))
    if isinstance(fw, MoeEpNvfp4ForwardWeights):
        scales = []
        for name in ("input_norm", "fc1_norm_const", "fc31_alpha", "fc2_alpha"):
            scales.append((name, len(saved)))
            saved.append(getattr(fw, name))
        return ("logical", _pack_bst(fw.fc1, saved), _pack_bst(fw.fc2, saved), tuple(scales))
    raise TypeError(f"unsupported NVFP4 forward_weights type {type(fw).__name__}")


def _unpack_forward_weights(meta, saved_tensors):
    if meta is None:
        return None
    if meta[0] == "fused":
        return _construct_validated(MoeEpNvfp4FusedForwardWeights, {name: saved_tensors[idx] for name, idx in meta[1]})
    _, fc1_meta, fc2_meta, scales = meta
    values = {"fc1": _unpack_bst(fc1_meta, saved_tensors), "fc2": _unpack_bst(fc2_meta, saved_tensors)}
    for name, idx in scales:
        values[name] = saved_tensors[idx]
    return _construct_validated(MoeEpNvfp4ForwardWeights, values)


class MoeEpNvfp4Function(torch.autograd.Function):
    """Autograd bridge over a prepared ``MoeEp`` NVFP4 training instance.

    Supports both pre-quantized NVFP4 weight packs and master BF16/FP32 weights
    (auto-quantized via 2D 16x16 block scaling), optional in-place FP32
    ``main_grad`` accumulation, ``recompute_fc1``, ``stochastic_rounding``, and
    ``rht_wgrad``.
    """

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        w1_master: torch.Tensor,
        w2_master: torch.Tensor,
        topk_idx: torch.Tensor,
        op,
        forward_weights: MoeEpNvfp4ForwardWeights | MoeEpNvfp4FusedForwardWeights | None = None,
        backward_weights: MoeEpNvfp4BackwardWeights | None = None,
        forward_record: MoeEpTrainingForwardOutputs | None = None,
        backward_out: MoeEpTrainingBackwardOutputs | None = None,
        overlap: bool = True,
        accumulate_wgrad: bool = False,
        rng_seed: int = 0,
        rng_offset: int | None = None,
        w1_main_grad: torch.Tensor | Sequence[torch.Tensor] | None = None,
        w2_main_grad: torch.Tensor | Sequence[torch.Tensor] | None = None,
        scale_state: MoeEpNvfp4ScaleState | None = None,
    ):
        reqs = op._training_requirements
        st = getattr(op, "_training_state", None)
        if reqs is None or st is None:
            raise RuntimeError("call op.prepare_training(device=...) before nvfp4_moe_ep_apply")
        if op.config.data_path.compute_format is not MoeFormat.NVFP4:
            raise ValueError("nvfp4_moe_ep_apply requires a prepared MoeEp configured with compute_format=MoeFormat.NVFP4")
        device = st.device
        if x.device != device:
            raise ValueError(f"activation x resides on {x.device}, expected prepared device {device}")
        if w1_master.device != device or w2_master.device != device:
            raise ValueError(f"w1_master and w2_master must reside on prepared device {device}")

        if (w1_main_grad is None) != (w2_main_grad is None):
            raise ValueError("supply both w1_main_grad and w2_main_grad")
        if accumulate_wgrad and w1_main_grad is None:
            raise ValueError("accumulate_wgrad=True requires w1_main_grad and w2_main_grad")
        caller_targets: dict[str, torch.Tensor] = {}
        if w1_main_grad is not None:
            # Bind the same expert tensors for alias validation and backward, even
            # if the caller subsequently reorders or refills its lists.
            if isinstance(w1_main_grad, Sequence) and not isinstance(w1_main_grad, (str, bytes)):
                w1_main_grad = tuple(w1_main_grad)
            if isinstance(w2_main_grad, Sequence) and not isinstance(w2_main_grad, (str, bytes)):
                w2_main_grad = tuple(w2_main_grad)
            _, _, mg_named, _ = st._prepare_gradients(w1_main_grad, w2_main_grad)
            validate_training_non_aliasing(mg_named)
            caller_targets.update(mg_named)
        if forward_record is not None:
            for f in fields(MoeEpTrainingForwardOutputs):
                buf = getattr(forward_record, f.name, None)
                if isinstance(buf, torch.Tensor):
                    caller_targets[f"forward_record.{f.name}"] = buf
        if backward_out is not None:
            for f in fields(MoeEpTrainingBackwardOutputs):
                buf = getattr(backward_out, f.name, None)
                if isinstance(buf, torch.Tensor):
                    caller_targets[f"backward_out.{f.name}"] = buf
        if scale_state is not None:
            if not op.config.data_path.nvfp4_fused_forward:
                raise ValueError(
                    "scale_state is only used with experimental nvfp4_fused_forward=True delayed scaling; "
                    "unfused NVFP4 training uses stateless exact current scaling"
                )
            if not isinstance(scale_state, MoeEpNvfp4ScaleState):
                raise TypeError(f"scale_state must be a MoeEpNvfp4ScaleState or None, got {type(scale_state).__name__}")
            if scale_state.experts_per_rank != st.topology.experts_per_rank or scale_state.device != device:
                raise ValueError(
                    f"scale_state expects {st.topology.experts_per_rank} local experts on {device}, "
                    f"got {scale_state.experts_per_rank} on {scale_state.device}"
                )
            caller_targets["scale_state.amax_history"] = scale_state.amax_history
            caller_targets["scale_state.fc1_norm_const"] = scale_state.fc1_norm_const
            caller_targets["scale_state.cursor"] = scale_state.cursor
            if scale_state.dgu_amax_history is not None:
                caller_targets["scale_state.dgu_amax_history"] = scale_state.dgu_amax_history
                caller_targets["scale_state.dgu_norm_const"] = scale_state.dgu_norm_const
                caller_targets["scale_state.dgu_cursor"] = scale_state.dgu_cursor
        if (forward_weights is None) != (backward_weights is None):
            raise ValueError("supply both forward_weights and backward_weights together, or omit both to auto-quantize master weights")
        if caller_targets:
            readonly = {"w1_master": w1_master, "w2_master": w2_master}
            if backward_weights is not None:
                # The forward record is written before autograd saves the backward pack.
                readonly.update(st.check_weight(backward_weights, backward=True))
            validate_readonly_against_outputs(readonly, caller_targets)
        if forward_weights is None:
            fused = bool(op.config.data_path.nvfp4_fused_forward)
            forward_weights, backward_weights = MoeEpNvfp4ForwardWeights.from_master_2d(
                w1_master.detach(),
                w2_master.detach(),
                fused_forward=fused,
            )

        caller_record = forward_record is not None
        lease_token = _acquire_record_lease(forward_record) if caller_record else None
        rec = op.alloc_training_forward_outputs() if not caller_record else forward_record
        try:
            y = op.training_forward(x.detach(), topk_idx, topk_weights.detach(), weights=forward_weights, out=rec, scale_state=scale_state)
        except Exception:
            _release_record_lease(lease_token)
            raise

        saved: list[torch.Tensor] = [topk_idx, topk_weights]
        ctx.rec_meta = _pack_forward_record(rec, saved)
        ctx.bw_meta = _pack_backward_weights(backward_weights, saved)
        ctx.fw_meta = _pack_forward_weights(forward_weights, saved) if op.config.data_path.recompute_fc1 else None
        ctx.op = op
        ctx.lease_token = lease_token
        ctx.backward_out = backward_out
        ctx.reuse_backward_out = backward_out is not None
        ctx.overlap = overlap
        ctx.accumulate_wgrad = accumulate_wgrad
        ctx.rng_seed = rng_seed
        ctx.rng_offset = rng_offset
        ctx.w1_main_grad = w1_main_grad
        ctx.w2_main_grad = w2_main_grad
        ctx.scale_state = scale_state
        ctx.x_dtype = x.dtype
        ctx.prob_dtype = topk_weights.dtype
        ctx.w1_dtype = w1_master.dtype
        ctx.w2_dtype = w2_master.dtype
        ctx.w1_shape = tuple(w1_master.shape)
        ctx.w2_shape = tuple(w2_master.shape)
        ctx.save_for_backward(*saved)
        return y.clone() if caller_record else y

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        if ctx.lease_token is not None:
            with _LIVE_TOKENS_LOCK:
                is_overwritten = ctx.lease_token.overwritten
            if is_overwritten:
                raise RuntimeError(
                    "forward_record storage was overwritten by a later nvfp4_moe_ep_apply forward before this backward executed; "
                    "pass forward_record=None when overlapping microbatches or retaining autograd graphs"
                )
        saved_tensors = ctx.saved_tensors
        topk_idx, topk_weights = saved_tensors[0], saved_tensors[1]
        rec = _unpack_forward_record(ctx.rec_meta, saved_tensors)
        backward_weights = _unpack_backward_weights(ctx.bw_meta, saved_tensors)
        forward_weights = _unpack_forward_weights(ctx.fw_meta, saved_tensors)
        op = ctx.op
        st = getattr(op, "_training_state", None)
        if st is None or op._training_requirements is None:
            raise RuntimeError("MoeEp training state is closed or unprepared during nvfp4_moe_ep_apply backward")
        device = st.device
        if grad_output.device != device:
            raise ValueError(f"grad_output resides on {grad_output.device}, expected prepared device {device}")

        dy = grad_output.to(dtype=torch.bfloat16).contiguous()
        use_main_grad = ctx.w1_main_grad is not None and ctx.w2_main_grad is not None
        if use_main_grad:
            dw1, dw2 = ctx.w1_main_grad, ctx.w2_main_grad
        else:
            dw1 = torch.empty(ctx.w1_shape, dtype=torch.float32, device=device)
            dw2 = torch.empty(ctx.w2_shape, dtype=torch.float32, device=device)

        try:
            dx, dp, _ = op.training_backward(
                dy,
                topk_idx,
                topk_weights.detach(),
                weights=backward_weights,
                forward_record=rec,
                out=ctx.backward_out,
                overlap=ctx.overlap,
                dw1=dw1,
                dw2=dw2,
                accumulate_wgrad=ctx.accumulate_wgrad if use_main_grad else False,
                rng_seed=ctx.rng_seed,
                rng_offset=ctx.rng_offset,
                forward_weights=forward_weights,
                scale_state=ctx.scale_state,
            )
        finally:
            _release_record_lease(ctx.lease_token)

        grad_w1 = None if use_main_grad else dw1.to(dtype=ctx.w1_dtype)
        grad_w2 = None if use_main_grad else dw2.to(dtype=ctx.w2_dtype)
        dx_ret = (dx.clone() if ctx.reuse_backward_out else dx).to(dtype=ctx.x_dtype)
        dp_ret = (dp.clone() if ctx.reuse_backward_out else dp).to(dtype=ctx.prob_dtype)
        return (
            dx_ret,
            dp_ret,
            grad_w1,
            grad_w2,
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


def nvfp4_moe_ep_apply(
    x: torch.Tensor,
    topk_weights: torch.Tensor,
    w1_master: torch.Tensor,
    w2_master: torch.Tensor,
    topk_idx: torch.Tensor,
    op,
    *,
    forward_weights: MoeEpNvfp4ForwardWeights | MoeEpNvfp4FusedForwardWeights | None = None,
    backward_weights: MoeEpNvfp4BackwardWeights | None = None,
    forward_record: MoeEpTrainingForwardOutputs | None = None,
    backward_out: MoeEpTrainingBackwardOutputs | None = None,
    overlap: bool = True,
    accumulate_wgrad: bool = False,
    rng_seed: int = 0,
    rng_offset: int | None = None,
    w1_main_grad: torch.Tensor | Sequence[torch.Tensor] | None = None,
    w2_main_grad: torch.Tensor | Sequence[torch.Tensor] | None = None,
    scale_state: MoeEpNvfp4ScaleState | None = None,
) -> torch.Tensor:
    """Apply a prepared NVFP4 ``MoeEp`` layer with full PyTorch autograd support.

    Convenience wrapper around :meth:`MoeEp.training_forward` and
    :meth:`MoeEp.training_backward` (with inline WGrad). Requires ``op`` to be prepared
    with ``compute_format=MoeFormat.NVFP4`` and all input/master-weight tensors colocated
    on ``op``'s prepared CUDA device.

    Behavior & Contracts:
        - **Weights**: Either supply both ``forward_weights`` and ``backward_weights``, or
          omit both to auto-quantize ``w1_master`` / ``w2_master`` via 2D 16x16 block scaling.
          Caller-owned output buffers must not overlap master weights or the backward
          pack's payloads, scales, or tensor norms.
        - **Gradient targets**: When ``w1_main_grad`` and ``w2_main_grad`` are supplied
          (either contiguous 3D FP32 buffers ``(E_local, 2I, H)`` / ``(E_local, H, I)`` or a
          ``Sequence[torch.Tensor]`` of ``E_local`` contiguous 16-byte-aligned non-negative-view
          FP32 expert slices; contiguous slabs are zero-copy, non-contiguous lists stage and
          copy back), WGrad writes/accumulates into them and autograd returns ``None`` for
          ``grad_w1`` / ``grad_w2``. Forward binds the expert tensors. Keep their storage
          valid through backward. Eager windowed WGrad may stage gradients as described in
          :meth:`MoeEp.training_backward`. ``accumulate_wgrad=True`` requires both
          ``w1_main_grad`` and ``w2_main_grad``.
        - **Dtype conversion**: ``grad_output`` is converted to contiguous BF16 before
          backward, and returned ``dx`` / ``dp`` / ``grad_w1`` / ``grad_w2`` are cast back to
          the original dtypes of ``x``, ``topk_weights``, ``w1_master``, and ``w2_master``.
        - **Forward/backward scratch buffers**: Passing ``backward_out=None`` (default) uses
          minimal inline-WGrad outputs (allocating only ``grad_activation`` and ``dprob``).
          When supplying a reusable ``forward_record``, its output is cloned before returning
          and a storage-span lease rejects overlapping unfinished microbatches or
          post-overwrite replay on retained autograd graphs.
        - **Auto scaling (`scale_state`)**: Optional experimental per-layer
          :class:`MoeEpNvfp4ScaleState` for ``nvfp4_fused_forward=True`` delayed scaling
          (forwarded to both :meth:`MoeEp.training_forward` and :meth:`MoeEp.training_backward`).
          Omit (``None``) for the default stateless exact current-scaling unfused path.
        - **Overlap & SR**: ``overlap`` controls cross-stream overlap; ``rng_seed`` and
          ``rng_offset`` are forwarded to backward when ``stochastic_rounding=True``
          (``rng_offset=None`` auto-advances a GPU counter on each call and CUDA Graph replay).
    """
    return MoeEpNvfp4Function.apply(
        x,
        topk_weights,
        w1_master,
        w2_master,
        topk_idx,
        op,
        forward_weights,
        backward_weights,
        forward_record,
        backward_out,
        overlap,
        accumulate_wgrad,
        rng_seed,
        rng_offset,
        w1_main_grad,
        w2_main_grad,
        scale_state,
    )
