# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Frozen Python frame oracle; never imported by production execution."""

import math
from cudnn.sdpa.fwd.prepared_sm80 import ROLES


def _same_geometry(actual, expected):
    # Graph Stats and vector operands may carry extra singleton dimensions.
    return tuple((n, st) for n, st in zip(*actual) if n != 1) == tuple((n, st) for n, st in zip(*expected) if n != 1)


def _same_bias(f, op, exact_batch):
    """The declared [B,H,SQ,SKV] extents by position, and strides wherever an axis has more than one element."""
    shape, strides = tuple(f.shape), tuple(f.strides)
    if len(shape) < 4 or any(n != 1 for n in shape[4:]):
        return False
    first = 0 if exact_batch or op.shape[0] > 1 else 1
    axes = list(zip(shape, strides, op.shape, op.strides))[first:]
    return shape[0] >= 1 and all(n == dn and (n == 1 or st == dst) for n, st, dn, dst in axes)


def bind(spec, facts, stream_int, *, scale=None, overridden=None, raw_storage=False):
    frame = []
    for name, op in zip(ROLES, spec.operands):
        f = facts.get(name)
        if op is None:
            if f is not None:
                raise ValueError(f"sdpa_fwd_sm80: {name} was not compiled into this specialization")
            frame.append(None)
            continue
        if f is None:
            raise ValueError(f"sdpa_fwd_sm80: {name} is required by this specialization")
        if f.device not in ((2, spec.device_index), (-1, -1)):
            raise ValueError(f"sdpa_fwd_sm80: {name} must be on CUDA device {spec.device_index}")
        if f.dtype and f.dtype != op.dtype:
            raise ValueError(f"sdpa_fwd_sm80: {name} must be {op.dtype}; got {f.dtype}")
        if not f.ptr or f.ptr % op.alignment:
            raise ValueError(f"sdpa_fwd_sm80: {name} base address must be {op.alignment}-byte aligned")
        if f.span >= 0 and f.span < op.span:
            raise ValueError(f"sdpa_fwd_sm80: {name} backing storage is too small for the declared strides")
        if not raw_storage and name in ("seq_q", "seq_kv", "sink") and f.shape:
            if not f.contiguous or f.numel != math.prod(op.shape):
                raise ValueError(f"sdpa_fwd_sm80: {name} must be contiguous with {math.prod(op.shape)} elements")
        elif not raw_storage and name == "stats" and f.shape:
            # Preserve the standalone Stats storage contract: compact plans may
            # bind a flat contiguous buffer; strided plans use declared strides.
            if f.numel != math.prod(op.shape) or (op.contiguous and not f.contiguous):
                raise ValueError("sdpa_fwd_sm80: Stats must match the declared element count and storage layout")
        elif not raw_storage and name == "bias" and f.shape:
            if len(f.shape) != 4 or not _same_bias(f, op, spec.exact_bias_batch):
                raise ValueError("sdpa_fwd_sm80: bias must match the declared [B,H,SQ,SKV] extents and strides")
        elif (not raw_storage or (overridden is not None and name in overridden)) and f.shape:
            same = _same_bias(f, op, True) if name == "bias" else _same_geometry((f.shape, f.strides), (op.shape, op.strides))
            if not same:
                raise ValueError(f"sdpa_fwd_sm80: {name} runtime geometry must match this fixed forward plan")
        frame.append(f.ptr)
    scale = spec.scale if scale is None else float(scale)
    if (scale > 0) != (spec.scale > 0) or (scale < 0) != (spec.scale < 0):
        raise ValueError("sdpa_fwd_sm80: attn_scale sign must match the compiled plan's")
    scale = abs(scale) if scale else 1.0
    frame.extend((scale * math.log2(math.e), scale, stream_int))
    return frame
