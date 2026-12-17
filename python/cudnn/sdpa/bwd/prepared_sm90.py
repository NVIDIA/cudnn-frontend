# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Storage-free plan construction for the Hopper dense d64 / d128 backward chain."""

from types import SimpleNamespace

from cudnn.frost.compiled_cache import positional_entry
from cudnn.sdpa.bwd.prepared import ATTRIBUTES, ROLES, BwdLaunchSpec, Operand, _gradients_overlap, native_frames_runtime_ints
from .d128_contract import RELAY, WORKSPACE_ALIGNMENT, relay_halves, validate_launch

# The plan's runtime sequence extents (``prepared_host.host_runtime_s``), framed after ``scale`` in this order.
RUNTIME_S_DIMS = ("s_q", "s_kv", "s_q_rounded", "s_kv_rounded", "turn_slots")
_KV_SLOTS = (1, 2, 7, 8)
_INT32_MAX = 2**31 - 1


class _GuardedEntry:
    """Validate current pointer relationships before the first kernel launch."""

    def __init__(self, entry, operands, workspace_bytes):
        self.entry = entry
        self.operands = tuple(operands)
        self.spans = tuple(op.span * op.itemsize for op in operands)
        self.workspace_bytes = workspace_bytes

    def __call__(self, *frame):
        """``frame``: the nine operand pointers, workspace, scale, then the plan's runtime ints (if any) and the stream."""
        pointers, workspace, scale = frame[:9], frame[9], frame[10]

        def overlaps(i, j):
            return _gradients_overlap((pointers[i], self.spans[i], self.operands[i]), (pointers[j], self.spans[j], self.operands[j]))

        validate_launch(pointers, self.spans, workspace, self.workspace_bytes, scale, overlaps, signed_scale=True)
        self.entry(*frame)


def _product(values):
    out = 1
    for v in values:
        out = out * v
    return out


def _runtime_s_template(api, geometry, regions):
    """The plan with its sequence extents made runtime (:mod:`.runtime_extent`): ``((geometry, regions) templates, dims)``,
    or None when a layout cannot be spelled from the dims (a pitched or gapped stride) or a span passes Int32; that plan
    keeps the S-specialized artifact.  The templates evaluated at this plan's dims reproduce its exact facts, so every S
    that shares the head geometry, mask and split count shares one artifact."""
    from . import runtime_extent as rx

    sq, skv = int(api.s_q_max), int(api.s_k_max)
    sq_r, skv_r = -(-sq // 128) * 128, -(-skv // 128) * 128
    dims = (sq, skv, sq_r, skv_r, sq_r // 64 + 1)
    geometry_t = []
    for slot, (shape, strides) in enumerate(geometry):
        axis = 2 if slot == 5 else 1  # Stats [B, H, S_q]; every other operand [B, S, H, D]
        extent = rx.dim(1 if slot in _KV_SLOTS else 0)
        shape = tuple(extent if a == axis else n for a, n in enumerate(shape))
        geometry_t.append((shape, rx.symbolic_strides(shape, strides)))
    # ``relay_workspace_layout``: dQ accumulator [B, S_q_r, H, D], delta [B, H, S_q_r], turn slots [B, H, halves * slots],
    # then the split's dK / dV partial planes [B * splits, S_kv_r, H_kv, D].
    turn_slots = relay_halves(api.head_dim_qk) * rx.dim(4)
    region_axes = ({1: rx.dim(2)}, {2: rx.dim(2)}, {2: turn_slots}, {1: rx.dim(3)}, {1: rx.dim(3)})
    regions_t, terms = [], []
    for (_, shape, _), axes in zip(regions, region_axes):
        shape = tuple(axes.get(a, n) for a, n in enumerate(shape))
        regions_t.append((rx.offset_template(0, terms, WORKSPACE_ALIGNMENT), shape, tuple(_product(shape[a + 1 :]) for a in range(len(shape)))))
        terms.append((_product(shape), 4))
    templates = (rx.to_template(tuple(geometry_t)), rx.to_template(tuple(regions_t)))
    if tuple(rx.evaluate(t, dims) for t in templates) != (tuple(geometry), tuple(regions)):
        return None
    spans = [1 + sum((n - 1) * st for n, st in zip(shape, strides)) for shape, strides in geometry]
    spans += [_product(shape) for _, shape, _ in regions]
    if any(span > _INT32_MAX for span in spans):
        return None
    return templates, dims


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
    regions, required = api.relay_workspace()
    # compile_cached owns device/context-aware reuse; no argument-only outer cache.
    diagonal_offset = None
    if api.is_causal:
        diagonal_offset = api.s_k_max - api.s_q_max if api.causal_bottom_right else 0
    geometry = tuple(geometry)
    # The sequence extents are runtime arguments where the binder frames them; the causal diagonal offset stays in the key.
    runtime_s = _runtime_s_template(api, geometry, regions) if native_frames_runtime_ints() else None
    runtime_ints, traced = (), (geometry, regions)
    if runtime_s is not None:
        traced, runtime_ints = runtime_s
    with torch.cuda.device(device):
        # a deterministic request orders the dQ adds; otherwise they land as staged, as the backend's default does
        entry = compile_host(
            *traced, dtype, diagonal_offset, api.h_q // api.h_kv, ordered=bool(api.deterministic), splits=api.group_splits, runtime_s=bool(runtime_ints)
        )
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
        runtime_ints=runtime_ints,
        native_binding=True,
    )
