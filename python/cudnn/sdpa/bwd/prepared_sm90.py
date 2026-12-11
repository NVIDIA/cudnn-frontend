# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Storage-free plan construction for the Hopper dense d64 / d128 backward chain."""

from types import SimpleNamespace

from cudnn.frost.compiled_cache import positional_entry
from cudnn.sdpa.bwd.prepared import ATTRIBUTES, ROLES, BwdLaunchSpec, Operand, _gradients_overlap
from .d128_contract import RELAY, relay_workspace_layout, validate_launch


class _GuardedEntry:
    """Validate current pointer relationships before the first kernel launch."""

    def __init__(self, entry, operands, workspace_bytes):
        self.entry = entry
        self.operands = tuple(operands)
        self.spans = tuple(op.span * op.itemsize for op in operands)
        self.workspace_bytes = workspace_bytes

    def __call__(self, q, k, v, o, do, lse, dq, dk, dv, workspace, scale, stream):
        pointers = (q, k, v, o, do, lse, dq, dk, dv)

        def overlaps(i, j):
            return _gradients_overlap((pointers[i], self.spans[i], self.operands[i]), (pointers[j], self.spans[j], self.operands[j]))

        validate_launch(pointers, self.spans, workspace, self.workspace_bytes, scale, overlaps, signed_scale=True)
        self.entry(q, k, v, o, do, lse, dq, dk, dv, workspace, scale, stream)


def compile_plan(api):
    import cutlass
    import torch

    from cudnn.frost.device import resolve_device
    from .kernels.sm90.prepared_host import compile_host

    geometry, operands = [], []
    for role in ROLES[:9]:
        desc = getattr(api, role + "_desc")
        if role == "stats":
            b, h, s, _ = desc.shape
            shape, strides = (b, h, s), tuple(desc.stride[:3])
            compact = (h * s, s, 1)
            alignment = 4
        else:
            b, h, s, d = desc.shape
            sb, sh, ss, sd = desc.stride
            shape, strides = (b, s, h, d), (sb, ss, sh, sd)
            compact = (s * h * d, h * d, d, 1)
            alignment = 16
        # Singleton pitches address no second element; normalize them for TMA.
        strides = tuple(want if n == 1 else st for n, st, want in zip(shape, strides, compact))
        geometry.append((shape, strides))
        span = 1 + sum((int(n) - 1) * int(st) for n, st in zip(shape, strides))
        operands.append(Operand(str(desc.dtype).split(".")[-1], shape, strides, span, alignment, desc.dtype.itemsize))
    device = resolve_device(api.q_desc.device)
    dtype = cutlass.BFloat16 if api.dtype == torch.bfloat16 else cutlass.Float16
    regions, required = relay_workspace_layout(api.batch_size, api.h_q, api.s_q_max, api.head_dim_qk)
    # compile_cached owns device/context-aware reuse; no argument-only outer cache.
    diagonal_offset = None
    if api.is_causal:
        diagonal_offset = api.s_k_max - api.s_q_max if api.causal_bottom_right else 0
    with torch.cuda.device(device):
        # a deterministic request orders the dQ adds; otherwise they land as staged, as the backend's default does
        entry = compile_host(tuple(geometry), regions, dtype, diagonal_offset, api.h_q // api.h_kv, ordered=bool(api.deterministic))
    fn = positional_entry(entry)
    if fn is None:
        raise NotImplementedError("sdpa_bwd_sm90 requires a positional tvm-ffi entry")
    if required != api.scratch_workspace_bytes():
        raise RuntimeError("the Hopper backward chain's compiled workspace disagrees with its advertised size")
    return BwdLaunchSpec(
        SimpleNamespace(entry=entry, workspace_bytes=required, workspace_regions=regions, implementation=RELAY),
        _GuardedEntry(fn, operands, required),
        tuple(operands),
        required,
        device,
        api.scale_softmax,
        api._NAME,
        roles=ROLES[:9],
        attributes=ATTRIBUTES[:9],
        scale_log2=False,
        native_binding=True,
    )
