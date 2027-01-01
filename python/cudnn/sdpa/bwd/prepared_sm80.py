# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SM80 declarations for the shared immutable backward pointer binder."""

import math
from contextlib import nullcontext
from functools import partial

from cudnn.frost.compiled_cache import positional_entry, template_key
from .prepared import ATTRIBUTES, BwdLaunchSpec, Operand, ROLES, execute, origin_min_span

# Bound ragged-offset operands, in ORIGIN_PORTS order; also the SdpaBinding
# field names the graph lowering fills.
RO_ROLES = ("ragged_q", "ragged_k", "ragged_v", "ragged_o", "ragged_do", "ragged_dq", "ragged_dk", "ragged_dv", "ragged_stats")


def stats_storage_facts(tensor, fact, operand):
    """Keep the standalone declared-stride binding without rebuilding a view."""
    if fact.span < operand.span:
        available = tensor.untyped_storage().nbytes() // tensor.element_size() - tensor.storage_offset()
        if available < operand.span:
            raise ValueError("sdpa_bwd_sm80: stats backing storage is too small for the declared strides")
        fact = fact._replace(span=operand.span)
    return fact


def native_layouts(api):
    """Select native vector-aligned operands with complete declarations."""
    return native_decline_reason(api) is None


def native_decline_reason(api):
    from cudnn.sdpa.native_sm80 import data_layout_mismatch

    if api._has_rope:
        return "SM80 RoPE backward requires staging and is not supported by the native adapter"
    for role in ROLES[:5] + ROLES[6:9]:
        desc = getattr(api, role + "_desc")
        reason = data_layout_mismatch(role, desc.shape, desc.stride, thd=api.thd)
        if reason is not None:
            return reason
    if api._has_bias:
        if api.bias_desc is None or api.dbias_desc is None:
            return "SM80 bias and dbias must both be declared for native backward"
    elif api.bias_desc is not None or api.dbias_desc is not None:
        return "SM80 bias and dbias declarations require has_bias=True"
    if (api.sink_desc is not None) != (api.dsink_desc is not None):
        return "SM80 sink and dsink must both be declared for native backward"
    for role in ("sink", "dsink", "bias", "dbias"):
        desc = getattr(api, role + "_desc")
        if desc is not None and not desc.is_contiguous():
            return f"SM80 {role}: native backward requires contiguous storage; got stride {tuple(desc.stride)}"
    return None


def build_spec(api, d64_module, *, host_compile=None, extra_key=None):
    """Compile the chain with plan-time strides and dynamic packed capacities."""
    from .kernels.sm80.prepared_host import compile_host, launch_bounds, thd_origins
    from cudnn.sdpa.fwd.kernels.sm80.packed_init import FROST_SOURCE_DIGEST as init_digest

    for role in ROLES:
        if role in ("seq_q", "seq_kv"):
            continue
        desc = getattr(api, role + "_desc")
        if desc is not None and desc.device != api.q_desc.device:
            raise ValueError(f"sdpa_bwd_sm80: {role} must be on Q's device")
    for role in ("sink", "dsink"):
        desc = getattr(api, role + "_desc")
        if desc is not None and (str(desc.dtype).split(".")[-1] != "float32" or math.prod(desc.shape) != api.h_q):
            raise ValueError(f"sdpa_bwd_sm80: {role} must contain H_q float32 elements")
    for role in ("bias", "dbias"):
        desc = getattr(api, role + "_desc")
        if desc is not None:
            expected = (api._bias_batch, api.h_q, api.s_q_max, api.s_k_max)
            dtype = str(desc.dtype).split(".")[-1]
            if tuple(desc.shape) != expected or dtype not in ("float32", str(api.dtype).split(".")[-1]):
                raise ValueError(f"sdpa_bwd_sm80: {role} must have shape {expected} and float32 or Q's dtype")
            if role == "bias" and (dtype == "float32") != api._bias_is_fp32:
                raise ValueError("sdpa_bwd_sm80: bias dtype must match bias_is_fp32")
    operands, geometry = [], []
    for role in ROLES:
        if role in ("seq_q", "seq_kv"):
            enabled = api.thd or getattr(api, role + "_lens_present")
            op = Operand("int32", (api.batch_size,), (1,), api.batch_size, 4, 4, (api.batch_size, api.batch_size + 1) if api.thd else ()) if enabled else None
        else:
            desc = getattr(api, role + "_desc")
            if desc is None:
                op = None
            else:
                shape, strides = tuple(desc.shape), tuple(desc.stride)
                if api.thd:
                    # Caller ports bind at the physical capacity (the declared
                    # total when the side has ragged offsets), so the binder
                    # checks the supplied storage covers every addressed row.
                    if role in ROLES[:5] + ROLES[6:9]:
                        tokens = api._t_kv_phys if role in ("k", "v", "dk", "dv") else api._t_q_phys
                        token_stride = api._thd_token_strides[role]
                        shape = (1, shape[1], tokens, shape[3])
                        strides = (tokens * token_stride, api._thd_head_strides[role], token_stride, 1)
                    elif role == "stats":
                        if api._thd_lse_token_major:
                            shape, strides = (api._t_q_phys, api.h_q), (api.h_q, 1)
                        else:
                            hs = api._thd_lse_head_stride or api._t_q_phys
                            # Head padding is storage pitch, not additional
                            # logical rows (including after the last head).
                            shape, strides = (1, api.h_q, api._t_q_phys), (api.h_q * hs, hs, 1)
                span = 1 + sum((int(n) - 1) * int(st) for n, st in zip(shape, strides))
                alignment = 16 if role in ROLES[:5] + ROLES[6:9] else desc.dtype.itemsize
                min_span = origin_min_span(role, span, api._thd_ro_spec, api._thd_lse_token_major) if api.thd else -1
                op = Operand(str(desc.dtype).split(".")[-1], shape, strides, span, alignment, desc.dtype.itemsize, min_span=min_span)
        operands.append(op)
        if op is None:
            geometry.append(None)
        elif role in ROLES[:5] + ROLES[6:9]:
            order = (0, 2, 1, 3)
            geometry.append((tuple(op.shape[i] for i in order), tuple(op.strides[i] for i in order)))
        elif role == "stats":
            geometry.append((op.shape[:3], op.strides[:3]))
        else:
            geometry.append(((math.prod(op.shape),), (1,)))
    roles = ROLES
    # Offset operands follow the unchanged native geometry.
    origins = thd_origins(api)
    for o in origins or (None,) * len(RO_ROLES):
        width = 8 if o is not None and o[3] == "int64" else 4
        operands.append(Operand(o[3], (api.batch_size + 1,), (1,), api.batch_size + 1, width, width) if o is not None else None)
    roles += RO_ROLES
    geometry = tuple(geometry)
    compile_geometry = geometry
    if api.thd:
        normalized = list(geometry)
        for i, role in enumerate(ROLES):
            if normalized[i] is None:
                continue
            shape, strides = normalized[i]
            if role in ROLES[:5] + ROLES[6:9]:
                token = -2 if role in ("k", "v", "dk", "dv") else -1
                shape, strides = (1, token, shape[2], shape[3]), (0, *strides[1:])
            elif role == "stats":
                if api._thd_lse_token_major:
                    shape = (-1, api.h_q)
                else:
                    shape, strides = (1, api.h_q, -1), (0, api._thd_lse_head_stride or -1, 1)
            normalized[i] = (shape, strides)
        compile_geometry = tuple(normalized)
    key_args = dict(
        geometry=compile_geometry,
        d64=api._use_d64,
        swa_window=api.swa_window_runtime,
        right_bound=api.right_bound_runtime,
        thd=(api.batch_size, api._thd_lse_token_major) if api.thd else None,
        origins=origins,
        packed_init=init_digest if getattr(api, "_initialize_packed_outputs", False) else None,
    )
    if extra_key is not None:
        key_args.update(extra_key)
    key = template_key(vars(api._kmod), key_args, "prepared_pointer")
    artifact, workspace_bytes = (compile_host if host_compile is None else host_compile)(api, compile_geometry, d64_module, key)
    fn = positional_entry(artifact)
    if fn is None:
        raise NotImplementedError("SM80 backward requires a positional tvm-ffi entry")
    fn = partial(fn, api._t_q_cap if api.thd else 0, api._t_kv_cap if api.thd else 0, *launch_bounds(api))
    return BwdLaunchSpec(
        artifact,
        fn,
        tuple(operands),
        workspace_bytes,
        int(api.q_desc.device.index or 0),
        api.scale_softmax,
        "sdpa_bwd_sm80",
        length_form=True,
        roles=roles,
        attributes=ATTRIBUTES + RO_ROLES,
        native_binding=True,
    )


def execute_tensors(api, tensors, workspace, stream, scale, ro_tensors=()):
    """Validate standalone tensor bindings before any stage touches workspace."""
    import torch
    from cudnn._device import ensure_current_context
    from cudnn.sdpa.fwd.prepared import facts_of_tensor

    spec = api._prepared
    ws = facts_of_tensor(workspace)
    if ws is None or ws.dtype != "uint8" or not ws.contiguous or ws.span < spec.workspace_bytes or ws.device != (2, spec.device_index):
        raise ValueError(f"sdpa_bwd_sm80 requires {spec.workspace_bytes} bytes of contiguous uint8 workspace on CUDA device {spec.device_index}")
    if stream is None:
        stream = torch.cuda.current_stream(tensors[0].device).cuda_stream
    facts = dict(zip(ROLES, map(facts_of_tensor, tensors)))
    facts.update(zip(RO_ROLES, map(facts_of_tensor, ro_tensors or (None,) * len(RO_ROLES))))
    # Moving padded declarations off staging must preserve the standalone
    # auxiliary-output shape checks, before any accumulator is initialized.
    for role in ("dbias", "dsink"):
        desc, fact = getattr(api, role + "_desc"), facts[role]
        if desc is not None and fact is not None and fact.shape != tuple(desc.shape):
            raise ValueError(f"sdpa_bwd_sm80: {role} must match the declared logical shape {tuple(desc.shape)}")
    if api.thd:
        for role in ("seq_q", "seq_kv"):
            f = facts[role]
            if f is not None and f.numel not in (api.batch_size, api.batch_size + 1):
                raise ValueError(f"SM80 bwd THD: {role}_lens must hold B = {api.batch_size} per-batch lengths or B+1 prefixes; got {f.numel}")
    stats = facts["stats"]
    if stats is not None:
        if api.thd:
            op = spec.operands[5]
            if api._thd_lse_token_major:
                matches = stats.shape == op.shape and stats.strides == op.strides
            else:
                # Accept either a logical-row slice or the legacy full-pitch
                # carrier. Only stepped strides determine addressed storage.
                matches = (
                    stats.shape in (op.shape, (1, api.h_q, op.strides[1])) and stats.strides[2] == 1 and (api.h_q == 1 or stats.strides[1] == op.strides[1])
                )
            if not matches:
                raise ValueError("THD stats must match the declared packed layout")
        elif stats.numel != api.batch_size * api.h_q * api.s_q_max or (api._lse_stride is None and not stats.contiguous):
            raise ValueError("stats must match the declared element count and storage layout")
        if not api.thd:
            facts["stats"] = stats_storage_facts(tensors[5], stats, spec.operands[5])
    # Stats has always been a storage binding: compact plans accept flat buffers,
    # and strided plans reinterpret the declared strides after checking capacity.
    geometry = tuple((op.shape, op.strides) if op is not None and i < 9 and i != 5 else None for i, op in enumerate(spec.operands))
    # Launch from the operands' device, as the SM100 standalone path does: the default stream's handle is 0, which the
    # driver resolves against the CALLER's current context, so a caller on another device would run the chain there.
    stream = int(stream)
    device_context = nullcontext() if torch.cuda.current_device() == spec.device_index else torch.cuda.device(spec.device_index)
    with device_context:
        ensure_current_context(stream, spec.device_index)
        execute(spec, facts, ws.ptr, stream, scale=scale, geometry=geometry)
