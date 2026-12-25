# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Packed-THD planning shared by the SM100 backward bodies on the ``_d128_thd_chain`` setup (d192 half, the FP8 pair).

A body keeps its own admission (arch, dtypes, head dims, masks) and calls :func:`plan` for the parts that are the same
concept everywhere: declared capacities, packed rows, packed Stats, the nine-port origin table and the workspace carve.
:func:`operands` and :class:`GuardedFrame` are the matching binding side.
"""

from .d128_thd_contract import KV_PORTS, ORIGIN_PORTS, Q_PORTS, validate_bounds, validate_launch, validate_stats_span, workspace_layout
from .prepared import ROLES, Operand, guard_bytes, origin_min_span

_V_ROLES = ("v", "o", "do", "dv")


def plan(api, require, *, io_dtype, grad_dtype, dq_width):
    """Validate ``api``'s packed declaration and record the plan facts on it (``api._thd_*``).

    Requires ``api.batch_size``, ``h_q``, ``h_kv``, ``s_q_max``, ``s_k_max``, ``head_dim_qk`` and ``head_dim_v`` set; ``require``
    raises the body's typed decline.  ``dq_width`` is the FP32 dQ accumulator's width (0: dQ written in place)."""
    import torch

    from cudnn.sdpa.graph_analyzer import thd_stats_packing

    b, h, hk, sq, sk = api.batch_size, api.h_q, api.h_kv, api.s_q_max, api.s_k_max
    d_qk, d_v = api.head_dim_qk, api.head_dim_v
    require(api.max_total_seq_len_q is not None and api.max_total_seq_len_kv is not None, "requires max_total_seq_len_q and max_total_seq_len_kv")
    require(api.max_total_seq_len_q > 0 and api.max_total_seq_len_kv > 0, "declared packed capacities must be positive")
    declared_q, declared_k = int(api.max_total_seq_len_q), int(api.max_total_seq_len_kv)
    tq, tk = min(b * sq, declared_q), min(b * sk, declared_k)
    ro_spec = api._thd_ro_spec
    require(not set(ro_spec) - set(ORIGIN_PORTS), "ragged offsets name an unknown port")
    tq_phys = declared_q if set(ro_spec) & Q_PORTS else tq
    tk_phys = declared_k if set(ro_spec) & KV_PORTS else tk
    try:
        validate_bounds(b, h, sq, sk, tq, tk, tq_phys, tk_phys, max(d_qk, d_v), dq_width)
    except ValueError as error:
        require(False, str(error))
    for role in ROLES[:9]:
        desc = getattr(api, role + "_desc")
        if role == "stats":
            require(tuple(desc.shape) == (b, h, sq, 1) and desc.dtype == torch.float32, "Stats must be FP32 (B, H, S_q_max, 1)")
            continue
        heads, s = (hk, sk) if role in KV_PORTS else (h, sq)
        width = d_v if role in _V_ROLES else d_qk
        want = grad_dtype if role in ("dq", "dk", "dv") else io_dtype
        expected = (b, heads, s, width)
        require(tuple(desc.shape) == expected and desc.dtype == want, f"{role} must have its declared envelope {expected} and dtype {want}")
        _, sh, ss, sd = map(int, desc.stride)
        require(ss == heads * width and (heads == 1 or sh == width) and sd == 1, f"{role} requires compact packed BSHD rows")
    require(not (api.thd_stats_token_major and api.thd_stats_head_stride), "Stats head stride is head-major-only")
    stats_stride = tuple(map(int, api.stats_desc.stride))
    packing = thd_stats_packing(stats_stride[1], stats_stride[2], h)
    expected_packing = "token_major" if api.thd_stats_token_major else "head_major"
    # H=1 permits both interpretations; both address the same rows when the head is never stepped.
    require(packing == expected_packing or (h == 1 and stats_stride[2] == 1), "Stats strides disagree with the declared packed layout")
    head_pitch = 0 if api.thd_stats_token_major else int(api.thd_stats_head_stride or stats_stride[1])
    require(api.thd_stats_token_major or head_pitch >= tq_phys, "Stats head stride must cover the physical Q-token capacity")
    require(api.thd_stats_token_major or h == 1 or head_pitch == stats_stride[1], "Stats head stride must match its declaration")
    try:
        validate_stats_span(h, tq_phys if api.thd_stats_token_major else head_pitch)
    except ValueError as error:
        require(False, str(error))
    origin_specs, origin_dtypes = [], []
    for row, port in enumerate(ORIGIN_PORTS):
        if port not in ro_spec:
            origin_specs.append(None)
            origin_dtypes.append(None)
            continue
        item = ro_spec[port]
        require(isinstance(item, (tuple, list)) and len(item) == 2, f"{port} offsets require (dtype, multiplier)")
        dtype, multiplier = item
        require(dtype in (torch.int32, torch.int64), f"{port} ragged offset must be INT32 or INT64")
        require(type(multiplier) is int and 0 < multiplier <= 2**63 - 1, f"{port} ragged offset multiplier must be a positive Int64 integer")
        heads = hk if port in KV_PORTS else h
        token_stride = (h if api.thd_stats_token_major else 1) if port == "stats" else heads * (d_v if port in _V_ROLES else d_qk)
        origin_specs.append((row, multiplier, token_stride))
        origin_dtypes.append(str(dtype).split(".")[-1])
    api._thd_t_q, api._thd_t_kv = tq, tk
    api._thd_t_q_phys, api._thd_t_kv_phys = tq_phys, tk_phys
    api._thd_head_pitch = head_pitch
    api._thd_origins, api._thd_origin_dtypes = tuple(origin_specs), tuple(origin_dtypes)
    api._thd_workspace_regions, api._thd_workspace_bytes = workspace_layout(b, h, tq, dq_width)


def operands(api):
    """``(tensors, lengths, offsets)``: the nine packed ``[1, T, H, D]`` / Stats operands, the two length operands (``B`` lengths
    or a ``B+1`` prefix) and the nine origin slots (None where a port binds no offsets)."""
    b, h, hk = api.batch_size, api.h_q, api.h_kv
    bound = {port for port, spec in zip(ORIGIN_PORTS, api._thd_origins) if spec is not None}
    tensors = []
    for role in ROLES[:9]:
        desc = getattr(api, role + "_desc")
        if role == "stats":
            if api.thd_stats_token_major:
                shape, strides = (api._thd_t_q_phys, h), (h, 1)
            else:
                shape, strides = (1, h, api._thd_head_pitch), (h * api._thd_head_pitch, api._thd_head_pitch, 1)
            alignment = 4
        else:
            kv = role in KV_PORTS
            tokens, heads = (api._thd_t_kv_phys, hk) if kv else (api._thd_t_q_phys, h)
            width = api.head_dim_v if role in _V_ROLES else api.head_dim_qk
            shape, strides = (1, tokens, heads, width), (tokens * heads * width, heads * width, width, 1)
            alignment = 16
        span = 1 + sum((n - 1) * st for n, st in zip(shape, strides))
        if span * desc.dtype.itemsize > 2**63 - 1:
            raise NotImplementedError(f"{api._NAME}: THD {role} exceeds the signed pointer range")
        min_span = origin_min_span(role, span, bound, api.thd_stats_token_major)
        tensors.append(Operand(str(desc.dtype).split(".")[-1], shape, strides, span, alignment, desc.dtype.itemsize, min_span=min_span))
    lengths = [Operand("int32", (b,), (1,), b, 4, 4, (b, b + 1)) for _ in range(2)]
    offsets = [
        None if name is None else Operand(name, (b + 1,), (1,), b + 1, 8 if name == "int64" else 4, 8 if name == "int64" else 4)
        for name in api._thd_origin_dtypes
    ]
    return tensors, lengths, offsets


class GuardedFrame:
    """Validates a packed frame before setup writes any scratch: ``operands`` = nine tensors, two lengths, any body-specific slots,
    then the nine origin slots; the frame appends workspace, scale, length form and stream.  Metadata cannot alias a gradient."""

    def __init__(self, entry, operand_list, workspace_bytes):
        self.entry = entry
        self.spans = tuple(guard_bytes(op) for op in operand_list)
        self.workspace_bytes = workspace_bytes
        n = len(self.spans)
        self.checked = tuple(range(11)) + tuple(range(n - len(ORIGIN_PORTS), n))

    def __call__(self, *frame):
        n = len(self.spans)
        if len(frame) != n + 4:
            raise ValueError(f"THD prepared frame must contain {n} operands and four runtime slots")
        form = frame[n + 2]
        if form not in (0, 1, 2, 3):
            raise ValueError("THD length form must encode the Q and KV prefix bits")
        spans = tuple(span + (4 if i == 9 and form & 1 or i == 10 and form & 2 else 0) for i, span in enumerate(self.spans))
        validate_launch(tuple(frame[i] for i in self.checked), tuple(spans[i] for i in self.checked), frame[n], self.workspace_bytes, frame[n + 1])
        self.entry(*frame)


def execute_standalone(api, tensors, workspace, current_stream, scale, optional):
    """The adapter-level ``execute`` of a packed plan: ``tensors`` are the nine role tensors; ``optional`` carries
    ``seq_q_lens`` / ``seq_kv_lens``, ``thd_ragged_offsets`` ({port: tensor}, exactly the declared ports) and any further spec role
    by name (the FP8 pair's scalars and amax outputs)."""
    import math
    from contextlib import nullcontext

    import torch

    from cudnn._device import ensure_current_context
    from cudnn.sdpa.fwd.prepared import facts_of_tensor
    from .prepared import execute

    spec = api._prepared
    optional = dict(optional)
    bound = dict(optional.pop("thd_ragged_offsets", None) or {})
    if set(bound) != set(api._thd_ro_spec):
        raise ValueError(f"{api._NAME}: THD ragged offsets must bind exactly the declared ports")
    values = dict(zip(ROLES[:9], tensors), seq_q=optional.pop("seq_q_lens", None), seq_kv=optional.pop("seq_kv_lens", None))
    values.update(("ragged_" + port, tensor) for port, tensor in bound.items())
    extra = {name: optional.pop(name, None) for name in spec.roles if name not in values and not name.startswith("ragged_")}
    if any(value is not None for value in optional.values()):
        raise ValueError(f"{api._NAME}: THD received optional operands absent from this specialization")
    values.update(extra)
    facts = {role: facts_of_tensor(values.get(role)) for role in spec.roles}
    geometry = []
    for i, (role, op) in enumerate(zip(spec.roles, spec.operands)):
        actual = facts[role]
        geom = None
        if i < 9 and op is not None:
            geom = (op.shape, op.strides)
            if role == "stats" and actual is not None and actual.contiguous and len(actual.shape) == 1 and actual.numel == math.prod(op.shape):
                geom = None
        elif role.startswith("ragged_") and op is not None and actual is not None:
            if not actual.contiguous or actual.numel != api.batch_size + 1:
                raise ValueError(f"{api._NAME}: THD {role} must be contiguous with B+1 elements")
        geometry.append(geom)
    ws = facts_of_tensor(workspace)
    if ws is None or ws.dtype != "uint8" or not ws.contiguous or ws.span < spec.workspace_bytes or ws.device != (2, spec.device_index):
        raise ValueError(f"{api._NAME}: THD requires {spec.workspace_bytes} bytes of contiguous uint8 workspace on CUDA device {spec.device_index}")
    stream = int(torch.cuda.current_stream(api.q_desc.device).cuda_stream if current_stream is None else current_stream)
    context = nullcontext() if torch.cuda.current_device() == spec.device_index else torch.cuda.device(spec.device_index)
    with context:
        ensure_current_context(stream, spec.device_index)
        execute(spec, facts, ws.ptr, stream, scale=scale, geometry=tuple(geometry))
