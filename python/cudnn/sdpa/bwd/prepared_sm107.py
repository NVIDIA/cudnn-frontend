# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Plan-time geometry, workspace regions and launch spec for the SM107 d=256 backward pointer hosts.

The three rows (``sdpa_bwd_sm107``, ``sdpa_bwd_sm107_fp8``, ``sdpa_bwd_sm107_mxfp8``) join the prepared-launch contract of ``bwd/prepared.py``:
``compile_plan*`` turns an adapter's fixed plan facts into a ``BwdLaunchSpec`` whose ``fn`` is the positional tvm-ffi
entry of ONE compiled artifact (``kernels/sm107/prepared_host.py``) that runs the whole chain from device pointers -- the dense
artifact of each row, or the THD sibling (``compile_plan_thd`` / ``compile_plan_fp8_thd`` / ``compile_plan_mxfp8_thd``) with its own
ABI and cache key.
Per call, ``bind()`` validates every operand against its ``Operand`` and hands the artifact a flat pointer frame; the
graph plan binds the normalized variant pack (``PreparedBwdLaunch``), the standalone adapter binds torch tensors
(``execute_standalone``). The standalone adapter observes tensor metadata and selects the plan device context; it does
not convert tensors or allocate execute-time storage.
"""

import math
from dataclasses import replace
from contextlib import nullcontext
from types import SimpleNamespace

from cudnn.frost.compiled_cache import positional_entry
from cudnn.sdpa.fwd.api_dsl import ws_align
from cudnn.sdpa.fwd.config_sm100 import canonical_bhsd_strides
from .d128_contract import WORKSPACE_SLACK
from .prepared import ATTRIBUTES, BwdLaunchSpec, Operand, ROLES, guard_bytes, native_frames_runtime_ints, origin_min_span
from .d128_thd_contract import ORIGIN_PORTS as THD_ORIGIN_PORTS, RAGGED_ROLES, KV_PORTS
from .d128_thd_contract import ORIGIN_PORTS_MXFP8 as THD_ORIGIN_PORTS_MXFP8, RAGGED_ROLES_MXFP8

# Every dense row binds the nine tensor operands plus two APPENDED slots -- the LAST two of its role list, in the order they
# landed, each an operand exactly when its plan fact says so and None-specialized otherwise (the fixed-ABI rule the fp8 row's
# amax operands follow: ``bind()`` requires an operand the plan asked for and refuses one it did not, slot by slot, the two
# independent of each other):
#   ``seq_kv`` / ``SdpaBinding.seq_len_kv`` -- the caller's ``[B]`` int32 per-batch kv lengths under ``seq_kv_lens_present``
#            (the standalone surface; a graph attribute, read strictly).
#   ``delta`` -- STANDALONE-ONLY: the caller's ``[B, H_q, S_q_pad]`` fp32 ``rowsum(dO * O)`` under ``external_delta=True``.  No
#            graph binding carries it -- ``SdpaBinding`` has no such field, so every spec declares it ``standalone_only_roles``
#            and ``PreparedBwdLaunch`` frames it as absent -- and the graph plan keeps the chain's own ``dot`` launch.
# Half row: slots 9 / 10.  The fp8 row appends the twelve scalar descales / scales of ``sdpa_fp8_backward`` and the four
# requested-only amax outputs FIRST (their role names ARE the ``SdpaBinding`` field names), then the two: slots 25 / 26.  The
# MXFP8 row appends its four payloads and seven scale-factor blobs first: slots 20 / 21.  On the fp8 row the delta binds in
# TRUE units, unscaled (the kernel reads it so; nobody applies ``descale_o * descale_dO`` to a caller's delta).
EXTERNAL_DELTA_ROLE = "delta"
_APPENDED_ROLES = ("seq_kv", EXTERNAL_DELTA_ROLE)
_APPENDED_ATTRIBUTES = ("seq_len_kv", EXTERNAL_DELTA_ROLE)
ROLES_F16 = ROLES[:9] + _APPENDED_ROLES
ATTRIBUTES_F16 = ATTRIBUTES[:9] + _APPENDED_ATTRIBUTES
# A dense half plan declared with an additive bias binds it last (slot 11), through the sibling entry ``host_f16_bias``.
ROLES_F16_BIAS = ROLES_F16 + ("bias",)
ATTRIBUTES_F16_BIAS = ATTRIBUTES_F16 + ("bias",)
# A THD plan binds BOTH per-sequence length tensors (``(B,)`` lengths on the graph, ``(B,)`` or ``(B+1,)`` prefixes standalone --
# ``bind()`` derives the form from numel, finding the two roles by NAME) right after the nine packed tensors, at slots 9 / 10 on
# every row (the family's extra operands follow); ``length_form=True`` on its spec.  Every THD spec ends with the same appended,
# STANDALONE-ONLY ``delta`` slot as its dense twin (``_thd_delta_operand``): the caller's PACKED head-major ``[1, H_q, ceil128(T_q)]``
# fp32 ``rowsum(dO * O)`` under ``external_delta=True`` -- the dense layout at ``B = 1, S = T_q`` -- None-specialized otherwise (the
# chain's own ``dot_do_o`` over the packed O / dO fills its region).  Half row: slot 11; fp8 row: slot 27 (after the twelve scalars
# and the four amax); MXFP8 row: slot 22 (after the four payloads and the seven scale-factor blobs).  Both binders are generic over
# an appended role: the python one finds the two lengths by NAME, the C++ one loops over the launch spec's roles and derives the length
# bits from the role names -- so the slot lands with no binder change.
_THD_LENGTH_ROLES = ("seq_q", "seq_kv")
_THD_LENGTH_ATTRIBUTES = ("seq_len_q", "seq_len_kv")
ROLES_F16_THD = ROLES[:9] + _THD_LENGTH_ROLES + (EXTERNAL_DELTA_ROLE,)
ATTRIBUTES_F16_THD = ATTRIBUTES[:9] + _THD_LENGTH_ATTRIBUTES + (EXTERNAL_DELTA_ROLE,)
FP8_SCALARS = (
    "descale_q",
    "descale_k",
    "descale_v",
    "descale_s",
    "scale_s",
    "descale_o",
    "descale_dO",
    "descale_dP",
    "scale_dQ",
    "scale_dK",
    "scale_dV",
    "scale_dP",
)
FP8_AMAX = ("amax_dQ", "amax_dK", "amax_dV", "amax_dP")
ROLES_FP8 = ROLES[:9] + FP8_SCALARS + FP8_AMAX + _APPENDED_ROLES
ATTRIBUTES_FP8 = ATTRIBUTES[:9] + FP8_SCALARS + FP8_AMAX + _APPENDED_ATTRIBUTES
# The fp8 row's THD plan: the two length operands at slots 9 / 10, then the scalars and the requested amax (``compile_plan_fp8_thd``).
ROLES_FP8_THD = ROLES[:9] + _THD_LENGTH_ROLES + FP8_SCALARS + FP8_AMAX + (EXTERNAL_DELTA_ROLE,)
ATTRIBUTES_FP8_THD = ATTRIBUTES[:9] + _THD_LENGTH_ATTRIBUTES + FP8_SCALARS + FP8_AMAX + (EXTERNAL_DELTA_ROLE,)
# The MXFP8 row appends the ``sdpa_mxfp8_backward`` ports the half node lacks: the transposed-quantization payloads, the
# half-precision dO and the seven F8_128x4 scale tensors (the SM100 MXFP8 adapter's role / attribute spelling; the attributes
# are the ``SdpaBinding`` field names).  ``o`` carries the ``o_f16`` port, ``do`` the ROWWISE e4m3 dO.
MXFP8_PAYLOADS = ("q_T", "k_T", "do_T", "do_f16")
MXFP8_SF = ("sf_q", "sf_q_T", "sf_k", "sf_k_T", "sf_v", "sf_do", "sf_do_T")
MXFP8_ATTRIBUTES = ("q_T", "k_T", "dO_T", "dO_f16", "sf_q", "sf_q_T", "sf_k", "sf_k_T", "sf_v", "sf_dO", "sf_dO_T")
ROLES_MXFP8 = ROLES[:9] + MXFP8_PAYLOADS + MXFP8_SF + _APPENDED_ROLES
ATTRIBUTES_MXFP8 = ATTRIBUTES[:9] + MXFP8_ATTRIBUTES + _APPENDED_ATTRIBUTES
# The MXFP8 row's THD plan: the two length operands at slots 9 / 10, then the four packed payloads and the seven PACKED scale-factor
# blobs (``compile_plan_mxfp8_thd``).  The SF tensors travel per-sequence-TILE-padded in cu_seqlens order (the forward's packed
# convention: sequence b's tiles start at ``cu_sf[b] = SUM_{i<b} ceil(s_i / 128)``), so their live byte count is a per-call fact
# of the bound buffer: ``bind()`` derives ONE packed tile count per SIDE (``MXFP8_SF_Q_SIDE`` / ``MXFP8_SF_KV_SIDE``, every tensor
# of a side at the same count) and frames the two counts after ``lens_form`` for the host (``sf_tiles_q``, ``sf_tiles_kv``).
ROLES_MXFP8_THD = ROLES[:9] + _THD_LENGTH_ROLES + MXFP8_PAYLOADS + MXFP8_SF + (EXTERNAL_DELTA_ROLE,)
ATTRIBUTES_MXFP8_THD = ATTRIBUTES[:9] + _THD_LENGTH_ATTRIBUTES + MXFP8_ATTRIBUTES + (EXTERNAL_DELTA_ROLE,)
MXFP8_SF_Q_SIDE = ("sf_q", "sf_q_T", "sf_do", "sf_do_T")
MXFP8_SF_KV_SIDE = ("sf_k", "sf_k_T", "sf_v")

# Workspace region slots the hosts index (``prepared_host.R_*``), by ``_scratch_plan`` name.
_REGION_SLOTS_F16 = (
    "delta",
    "ds_ws",
    "seq_kv",
    "desc_words",
    "q_pad",
    "do_pad",
    "lse_pad",
    "k_pad",
    "v_pad",
    "dv_part",
    "dk_part",
    "dk_fold",
    "dv_fold",
    "thd_origins",
)
_REGION_SLOTS_FP8 = (
    "delta",
    "ds_ws",
    "seq_kv",
    "desc_words",
    "q_pad",
    "do_pad",
    "lse_pad",
    "k_pad",
    "v_pad",
    "dv_part",
    "dk_part",
    "dq_ws",
    "q_bf16",
    "k_bf16",
    "amax_scratch",
    "thd_origins",
)
# The MXFP8 row's slots (``prepared_host.R_DOT_PAD .. R_MX_DV_FOLD``): the shared nine, the dO_T staging copy, the five zero-filled SF
# pad slabs, the two dequantized bf16 stage-3 operands and the half row's partial / fold set.
_REGION_SLOTS_MXFP8 = (
    "delta",
    "ds_ws",
    "seq_kv",
    "desc_words",
    "q_pad",
    "do_pad",
    "lse_pad",
    "k_pad",
    "v_pad",
    "do_T_pad",
    "sf_q_pad",
    "sf_do_pad",
    "sf_doT_pad",
    "sf_k_pad",
    "sf_v_pad",
    "q_T_bf16",
    "k_T_bf16",
    "dv_part",
    "dk_part",
    "dk_fold",
    "dv_fold",
    # appended: the block-scaled dS chain (P-b) -- the second e4m3 payload, the two E8M0 atom tensors, the columnwise q_T / k_T
    # SF pads the block-scale GEMMs read (None under P-c, and where the shape is not ragged)
    "ds_dq",
    "sf_ds_dk",
    "sf_ds_dq",
    "sf_qT_pad",
    "sf_kT_pad",
    # appended: the THD plan's per-sequence scale-factor TILE prefixes ``[cu_sf_q(B+1) | cu_sf_k(B+1)]`` (``config_sm100.
    # STAGE3_THD_SF_*``), a region of its own next to the shared THD metadata (whose layout is fixed by its readers); None dense.
    # The THD plan's zero-filled SF staging copies reuse the ``sf_*_pad`` slots above at the PACKED capacity.
    "sf_meta",
    "thd_origins",
)


def _dtype_name(torch_dtype) -> str:
    return str(torch_dtype).split(".")[-1]


def _payload_operand(desc, role):
    """``(geometry, Operand)`` of one tensor role: the kernels' compact ``[B, S, H, D]`` view of a declared logical-BHSD /
    BSHD-physical descriptor (a permute), or the contiguous ``[B, H, S_q]`` Stats."""
    shape, strides = tuple(int(x) for x in desc.shape), tuple(int(x) for x in desc.stride)
    if role == "stats":
        geom, alignment = (shape[:3], strides[:3]), 4
    else:
        # An extent-1 axis is never stepped: its stride is spelled the compact way, whatever the declaration carries.
        strides = canonical_bhsd_strides(shape, strides)
        geom, alignment = (tuple(shape[i] for i in (0, 2, 1, 3)), tuple(strides[i] for i in (0, 2, 1, 3))), 16
    shape, strides = geom
    span = 0 if not math.prod(shape) else 1 + sum((n - 1) * st for n, st in zip(shape, strides))
    return geom, Operand(_dtype_name(desc.dtype), shape, strides, span, alignment, desc.dtype.itemsize)


def _tensor_operands(api, roles=ROLES[:9]):
    """``(geometry, operands)`` of the tensor roles ``roles`` (default: the nine shared ones) -- see :func:`_payload_operand`."""
    geometry, operands = [], []
    for role in roles:
        geom, op = _payload_operand(getattr(api, role + "_desc"), role)
        geometry.append(geom)
        operands.append(op)
    return tuple(geometry), operands


def _regions(api, slots):
    """The workspace carve, in ``_scratch_plan`` order, as ``(offset, shape, strides)`` per host slot (None = not carved);
    the running 128-B-aligned offset plus the base-rounding slack must reproduce ``scratch_workspace_bytes()`` exactly, which is
    returned as the requirement."""
    offset, by_name = 0, {}
    for name, shape, dtype in api._scratch_shapes():
        shape = tuple(int(x) for x in shape)
        strides = tuple(math.prod(shape[i + 1 :]) for i in range(len(shape)))
        by_name[name] = (offset, shape, strides)
        offset += ws_align(math.prod(shape) * dtype.itemsize)
    offset += WORKSPACE_SLACK
    if offset != api.scratch_workspace_bytes():
        raise RuntimeError(f"{api._NAME}: prepared workspace layout ({offset} B) differs from its advertised requirement ({api.scratch_workspace_bytes()} B)")
    unknown = set(by_name) - set(slots)
    if unknown:
        raise RuntimeError(f"{api._NAME}: scratch plan names without a host slot: {sorted(unknown)}")
    return tuple(by_name.get(name) for name in slots), offset


def _config(api):
    return (
        api.batch_size,
        api.h_q,
        api.h_kv,
        api.head_dim_qk,
        api.s_q_max,
        api.s_k_max,
        api._sq_pad,
        api._skv_pad,
        api._b_chunk,
        api._qh_chunk,
        bool(api._zero_ws),
        api.dtype.itemsize,
        api._bpe_ds,  # the dS workspace's bytes per element (fp8 row: 1 = e4m3, 2 = the bf16 twin)
        # the dQ rendering's B head group (`MatmulTemplateParams.b_head_group`, copied off the record in `compile()`): the GQA
        # group = one dQ launch per chunk, 1 = one per group member (`prepared_host._stage3`)
        int(api._dq_b_head_group),
    )


def _sm(api) -> int:
    from cudnn.frost.device import compute_capability, resolve_device

    major, minor = compute_capability(resolve_device(api.q_desc.device))
    return major * 10 + minor


def _sm_count(api) -> int:
    """The device's multiprocessor count -- a plan fact of the fp8 row (its fold passes run a persistent grid sized on it,
    ``bprop_chain_common.fold_quant_ctas``), folded into the artifact's cache key next to the arch."""
    from cudnn.frost.device import multiprocessor_count, resolve_device

    return int(multiprocessor_count(resolve_device(api.q_desc.device)))


def _dsl_dtype(torch_dtype):
    import cutlass

    return {"bfloat16": cutlass.BFloat16, "float16": cutlass.Float16, "float8_e4m3fn": cutlass.Float8E4M3FN}[_dtype_name(torch_dtype)]


def _delta_geometry(api):
    """The delta's ``(shape, strides)``: ``external_delta_shape`` fp32 contiguous -- ``[B, H_q, S_q_pad]`` dense, the PACKED
    head-major ``[1, H_q, ceil128(T_q)]`` under THD -- the ``dot_do_o`` layout, whether the chain carves it (``api._scratch_shapes()``'s
    ``delta`` entry) or the caller provides it."""
    shape = tuple(int(x) for x in api.external_delta_shape)
    return shape, (shape[1] * shape[2], shape[2], 1)


def _appended_dense_operands(api):
    """The two appended dense slots of every row -- ``(operands, geometry, seq_kv_present, external)``: the caller's ``[B]``
    int32 per-batch kv lengths exactly when the plan was built with ``seq_kv_lens_present`` (``bind()`` then requires it, and
    refuses one on a plan built without -- the fixed-ABI rule the fp8 row's amax operands follow), and the caller's delta
    (fp32, 16-B aligned, ``B * H_q * S_q_pad`` elements -- its exact layout is checked by the adapter's ``_check_external_delta``
    before the bind) exactly when it was built with ``external_delta``; the two independent of each other.  Both geometries
    ride whether or not their operand is bound, and both key the artifact."""
    seq_kv_present = bool(api.seq_kv_lens_present)
    seq_kv_shape, seq_kv_strides = (api.batch_size,), (1,)
    delta_shape, delta_strides = _delta_geometry(api)
    external = bool(api.external_delta)
    operands = [
        Operand("int32", seq_kv_shape, seq_kv_strides, api.batch_size, 4, 4) if seq_kv_present else None,
        Operand("float32", delta_shape, delta_strides, math.prod(delta_shape), 16, 4) if external else None,
    ]
    return operands, ((seq_kv_shape, seq_kv_strides), (delta_shape, delta_strides)), seq_kv_present, external


def bias_geometry(desc):
    """``(shape, strides)`` of an additive bias as the kernel indexes it: ``[1|B, 1|H_q, 1|S_q, S_kv]``, a stride-0
    (broadcast) leading axis folded to extent 1."""
    shape, strides = [int(x) for x in desc.shape], [int(x) for x in desc.stride]
    for axis in range(3):
        if strides[axis] == 0:
            shape[axis] = 1
    for axis in range(4):
        if shape[axis] == 1:
            strides[axis] = math.prod(shape[axis + 1 :])
    return tuple(shape), tuple(strides)


def _bias_operand(api):
    """``(geometry, Operand, DSL dtype)`` of the dense half spec's bias slot; all None on a plan without a bias."""
    import cutlass

    desc = api.bias_desc
    if desc is None:
        return None, None, None
    shape, strides = bias_geometry(desc)
    span = 1 + sum((n - 1) * st for n, st in zip(shape, strides))
    itemsize = desc.dtype.itemsize
    dtype = cutlass.Float32 if _dtype_name(desc.dtype) == "float32" else _dsl_dtype(desc.dtype)
    return (shape, strides), Operand(_dtype_name(desc.dtype), shape, strides, span, itemsize, itemsize), dtype


def _thd_delta_operand(api):
    """The THD specs' appended delta slot -- the LAST role of every THD role list: the caller's PACKED head-major
    ``[1, H_q, ceil128(T_q)]`` fp32 delta (16-B aligned, ``H_q * ceil128(T_q)`` elements; its exact layout is checked by the adapter's
    ``_check_external_delta`` before the bind) exactly when the plan was built with ``external_delta``, None-specialized otherwise --
    the dense slot's rule (``_appended_dense_operands``).  The THD hosts view it from ``config`` (the plan's token capacity), so the
    slot needs no ``geometry`` entry; the plan fact keys the artifact (``compile_plan_*_thd``)."""
    if not api.external_delta:
        return None
    shape, strides = _delta_geometry(api)
    return Operand("float32", shape, strides, math.prod(shape), 16, 4)


# The dense half plan's runtime sequence extents (``prepared_host.host_f16_runtime_s``), framed after ``scale`` in this order.
RUNTIME_S_DIMS = ("s_q", "s_kv", "s_q_pad", "s_kv_pad")
# Operand slots whose S axis is runtime: (geometry slot, shape axis, dim).  Kernel order [B, S, H, D]; Stats [B, H, S_q];
# the delta [B, H, S_q_pad].  The per-batch kv lengths [B] carry none.
_RUNTIME_S_AXES = ((0, 1, 0), (1, 1, 1), (2, 1, 1), (3, 1, 0), (4, 1, 0), (5, 2, 0), (6, 1, 0), (7, 1, 1), (8, 1, 1), (10, 2, 2))
# Dense ``_scratch_shapes`` regions: {axis: dim} of their sequence axes (the GQA partials / folds take S_kv or its pad).
_RUNTIME_S_REGION_AXES = {
    "delta": {2: 2},
    "ds_ws": {2: 3, 3: 2},
    "q_pad": {1: 2},
    "do_pad": {1: 2},
    "lse_pad": {2: 2},
    "k_pad": {1: 3},
    "v_pad": {1: 3},
}
_INT32_MAX = 2**31 - 1


def _runtime_s_template(api, config, geometry, regions):
    """The dense half plan with its sequence extents made runtime (:mod:`.runtime_extent`): ``((config, geometry, regions)
    templates, dims)``, or None when a layout cannot be spelled from the dims (a pitched or gapped stride) or a span passes
    Int32 -- that plan keeps the S-specialized artifact.  Every template evaluated at this plan's dims reproduces the plan's
    exact facts, and the key holds only templates, so all S share one artifact per structure (padding, chunking)."""
    from . import runtime_extent as rx

    dims = (int(api.s_q_max), int(api.s_k_max), int(api._sq_pad), int(api._skv_pad))
    config_t = tuple(rx.dim(i - 4) if 4 <= i <= 7 else v for i, v in enumerate(config))
    geometry_t = list(geometry)
    for slot, axis, i in _RUNTIME_S_AXES:
        shape, strides = geometry[slot]
        shape = tuple(rx.dim(i) if a == axis else n for a, n in enumerate(shape))
        geometry_t[slot] = (shape, rx.symbolic_strides(shape, strides))
    # Workspace regions: the sequence axes of each ``_scratch_shapes`` entry.  A region missing here keeps its ints (then
    # its S is in the key: correct, only not shared); the check below rejects an axis named wrongly.
    region_axes = dict(_RUNTIME_S_REGION_AXES)
    kv_rows = 3 if api._kv_padded else 1
    region_axes.update({name: {1: kv_rows} for name in ("dv_part", "dk_part", "dk_fold", "dv_fold")})
    by_name, base, terms = {}, 0, []
    for name, shape, dtype in api._scratch_shapes():
        axes = region_axes.get(name, {})
        shape = tuple(rx.dim(axes[a]) if a in axes else int(n) for a, n in enumerate(shape))
        strides = tuple(_product(shape[a + 1 :]) for a in range(len(shape)))
        by_name[name] = (rx.offset_template(base, terms), shape, strides)
        numel = _product(shape)
        if isinstance(numel, rx.Extent):
            terms.append((numel, dtype.itemsize))
        else:
            base += ws_align(numel * dtype.itemsize)
    regions_t = tuple(by_name.get(name) for name in _REGION_SLOTS_F16)
    geometry_t = tuple(geometry_t)
    templates = (rx.to_template(config_t), rx.to_template(geometry_t), rx.to_template(regions_t))
    if tuple(rx.evaluate(t, dims) for t in templates) != (tuple(config), tuple(geometry), tuple(regions)):
        return None
    # A span past Int32 needs the widened index math the static layouts select per tensor: that plan keeps its own artifact,
    # so a runtime-extent artifact only ever runs Int32-sized operands.
    spans = [1 + sum((n - 1) * st for n, st in zip(shape, strides)) for shape, strides in geometry[:11]]
    spans += [math.prod(r[1]) for r in regions if r is not None]
    if any(s > _INT32_MAX for s in spans):
        return None
    return templates, dims


def _product(values):
    out = 1
    for v in values:
        out = out * v
    return out


def compile_plan(api, main, mm_dk, mm_dq):
    """The half row's spec.  ``main`` / ``mm_dk`` / ``mm_dq`` are the loaded templates (their ``_host`` functions are baked into the
    artifact; their ``FROST_SOURCE_DIGEST`` keys it together with the plan's geometry and carve).  Two appended operands follow
    the nine tensors, each bound exactly when its plan fact says so and independent of the other: slot 9, the caller's ``[B]``
    int32 per-batch kv lengths under ``seq_kv_lens_present``; slot 10, under ``external_delta``, the caller's delta (fp32, 16-B
    aligned, ``B * H_q * S_q_pad`` elements -- its exact layout is checked by ``SdpaBwdDslSm107.execute`` before the bind), with
    which the carve has no ``delta`` region and the artifact launches no ``dot``."""
    from .kernels.sm107.prepared_host import compile_host_f16

    geometry, operands = _tensor_operands(api)
    # Slots 9 / 10, the caller's per-batch kv lengths and delta (``_appended_dense_operands``).  geometry[i] is operand i's
    # static layout for EVERY slot, the two appended ones included (the sm80 host's convention, so the next appended slot
    # inherits no off-by-one): host_f16 views the lengths with geometry[9] and the delta with geometry[10] (the dot_do_o layout
    # the carved region has too).
    appended, appended_geometry, seq_kv_present, external = _appended_dense_operands(api)
    operands += appended
    geometry += appended_geometry
    # Slot 11 on a plan declared with an additive bias (``_bias_operand``): host_f16_bias views it with geometry[11].
    bias_geom, bias_op, bias_dtype = _bias_operand(api)
    if bias_op is not None:
        operands += [bias_op]
        geometry += (bias_geom,)
    regions, offset = _regions(api, _REGION_SLOTS_F16)
    config = _config(api)
    sm = _sm(api)
    dtype = _dsl_dtype(api.dtype)
    digests = tuple(mod.FROST_SOURCE_DIGEST for mod in (main, mm_dk, mm_dq))
    # Without a bias, the sequence extents are runtime arguments: one artifact serves every S of a structure.  An extension
    # whose binder cannot frame them keeps the S-specialized artifact.
    runtime_s = _runtime_s_template(api, config, geometry, regions) if bias_op is None and native_frames_runtime_ints() else None
    runtime_ints = ()
    if runtime_s is not None:
        (config, geometry, regions), runtime_ints = runtime_s
        key = repr((digests, config, geometry, regions, _dtype_name(api.dtype), sm, seq_kv_present, external, RUNTIME_S_DIMS))
    else:
        key = (digests, config, geometry, regions, _dtype_name(api.dtype), sm, seq_kv_present, external)
        key = repr(key if bias_op is None else key + (bias_op.dtype,))
    entry = compile_host_f16(
        main._host,
        None if getattr(main.CFG, "FUSE_DK", False) else mm_dk._host,
        mm_dq._host,
        config,
        geometry,
        regions,
        dtype,
        sm,
        key,
        seq_kv_present=seq_kv_present,
        external_delta=external,
        # The row's name is the spec's and the artifact symbol's (``frost_sdpa_bwd_sm107_prepared`` on the Rubin row, the SM100
        # d256 row's own on ``sdpa_bwd_sm100_d256``); the host_f16 chain is the same for both.
        symbol=f"frost_{api._NAME}_prepared",
        bias_dtype=bias_dtype,
        runtime_s=bool(runtime_ints),
    )
    return _spec(
        api,
        entry,
        operands,
        offset,
        getattr(api, "_BINDING_NAME", api._NAME),
        ROLES_F16 if bias_op is None else ROLES_F16_BIAS,
        ATTRIBUTES_F16 if bias_op is None else ATTRIBUTES_F16_BIAS,
        scale_log2=False,
        standalone_only_roles=(EXTERNAL_DELTA_ROLE,),
        native_binding=True,
        runtime_ints=runtime_ints,
    )


def check_thd_origins(api, ports=THD_ORIGIN_PORTS):
    """Per-port declarations only: origins remain device operands at every call.  ``ports`` is the row's origin table (the nine
    rows, or the MXFP8 row's thirteen); row ``i`` of the materialized origins is ``ports[i]``."""
    import torch

    spec = api._thd_ro_spec
    fail = api._value_error_if
    fail(bool(set(spec) - set(ports)), f"{api._NAME}: unknown THD origin port")
    fail(api.max_total_seq_len_q is None or api.max_total_seq_len_kv is None, f"{api._NAME}: THD origins require declared capacities")
    tq, tk = int(api.max_total_seq_len_q), int(api.max_total_seq_len_kv)
    fail(min(tq, tk) < 1 or max(tq, tk) > 2**32 - 1, f"{api._NAME}: physical capacities must fit positive tensor-map extents")
    fail(max(api._t_q_cap, api._t_kv_cap, api.s_q_max, api.s_k_max) > 2**31 - 256, f"{api._NAME}: packed prefix or tile count exceeds Int32")
    origins, dtypes = [], []
    for row, port in enumerate(ports):
        if port not in spec:
            origins.append(None)
            dtypes.append(None)
            continue
        item = spec[port]
        fail(not isinstance(item, (tuple, list)) or len(item) != 2, f"{api._NAME}: {port} offsets require (dtype, multiplier)")
        dtype, mult = item
        fail(dtype not in (torch.int32, torch.int64), f"{api._NAME}: {port} offsets must be INT32 or INT64")
        fail(type(mult) is not int or not 0 < mult <= 2**63 - 1, f"{api._NAME}: {port} offset multiplier must be a positive Int64 integer")
        desc = getattr(api, port + "_desc")
        stride = (api.h_q if api._thd_lse_token_major else 1) if port == "stats" else int(desc.stride[2])
        capacity = tk if port in KV_PORTS else tq
        fail(port != "stats" and capacity * stride * desc.dtype.itemsize >= 2**40, f"{api._NAME}: {port} tensor-map byte stride is too large")
        origins.append((row, mult, stride))
        dtypes.append(_dtype_name(dtype))
    if "stats" in spec and not api._thd_lse_token_major:
        pitch = api._thd_lse_head_stride or tq
        fail(pitch < tq, f"{api._NAME}: Stats head stride must cover physical capacity")
    if "stats" in spec:
        # The SM107 bodies index the physical Stats row in Int32 (like their packed row): decline a span past it.
        span = tq * api.h_q if api._thd_lse_token_major else api.h_q * (api._thd_lse_head_stride or tq)
        fail(span > 2**31 - 1, f"{api._NAME}: the physical Stats span ({span} elements) exceeds the Int32 range of the Stats reads")
    api._thd_origins, api._thd_origin_dtypes = tuple(origins), tuple(dtypes)


def _token_rows(op):
    """``(pitch, width)`` in bytes of a packed ``[1, T, H, D]`` payload view, or None (Stats, absent, batched)."""
    if op is None or len(op.shape) != 4 or op.shape[0] != 1:
        return None
    width = 1 + sum((n - 1) * st for n, st in zip(op.shape[2:], op.strides[2:]))
    return op.strides[1] * op.itemsize, width * op.itemsize


class _ThdOriginEntry:
    """Reject gradient/metadata aliases before any prepared setup writes.

    The frame is the row's operands in spec order (nine tensors, two lengths, the row's scalars, the delta slot at ``delta``, then
    the nine ragged-offset slots) followed by its runtime slots: the workspace at ``delta + 10``, the accumulation scale at
    ``scale``, the length form at ``scale + 1`` and the stream.  The half row has no scalars (delta 11, scale 22); the fp8 row
    carries twelve scalars and four amax slots (delta 27, scale 39)."""

    def __init__(self, fn, operands, workspace_bytes, delta=11, scale=22, n_offsets=len(THD_ORIGIN_PORTS), n_tail=0, signed_scale=False):
        self.fn, self.workspace_bytes, self.signed_scale = fn, workspace_bytes, signed_scale
        self.spans = tuple(guard_bytes(op) for op in operands)
        self.rows = tuple(_token_rows(op) for op in operands[:9])
        self.delta, self.scale, self.n_offsets, self.n_tail = delta, scale, n_offsets, n_tail

    def __call__(self, *frame):
        d, sc, n = self.delta, self.scale, self.n_offsets
        if len(frame) != sc + 3 + self.n_tail:
            raise ValueError(f"D256 THD origin frame requires {d + 1 + n} operands and {sc + 3 + self.n_tail - d - 1 - n} runtime slots")
        form = frame[sc + 1]
        if form not in (0, 1, 2, 3):
            raise ValueError("D256 THD length form must encode Q and KV prefix bits")
        spans = tuple(n + (4 if i == 9 and form & 1 or i == 10 and form & 2 else 0) for i, n in enumerate(self.spans))
        from .d128_thd_contract import validate_launch

        validate_launch(
            frame[:11] + frame[d + 1 : d + 1 + n],
            spans[:11] + spans[d + 1 : d + 1 + n],
            frame[d + 1 + n],
            self.workspace_bytes,
            frame[sc],
            n_offsets=n,
            rows=self.rows,
            signed_scale=self.signed_scale,
        )
        if spans[d]:
            lo, hi = frame[d], frame[d] + spans[d]
            for i in (6, 7, 8):
                if lo < frame[i] + spans[i] and frame[i] < hi:
                    raise ValueError("D256 THD external delta overlaps a gradient output")
        self.fn(*frame)


def _thd_geometry(api, roles=ROLES[:9]):
    """``(geometry, operands)`` of the tensor roles ``roles`` (default: the nine shared ones; the MXFP8 THD plan adds its four
    payloads) on a THD plan: PACKED ``[1, T, H, D]`` views at the plan's token capacities with the port's own head / token /
    element strides (a padded token stride is served as declared), the Stats in the forward's packing (``compact((T_q, H))``
    token-major or ``compact((1, H, head_stride))`` head-major -- the compiled artifact binds the head stride as the third
    EXTENT).  The kv-side roles (``k``, ``v``, ``dk``, ``dv`` and the MXFP8 ``k_T``) take the kv capacity, every other role the q one."""
    from .kernels.sm120.prepared_host import compact

    h, tq, tk = api.h_q, api._t_q_cap, api._t_kv_cap
    geometry, operands = [], []
    for role in roles:
        desc = getattr(api, role + "_desc")
        role_tq = int(api.max_total_seq_len_q) if role in api._thd_ro_spec else tq
        role_tk = int(api.max_total_seq_len_kv) if role in api._thd_ro_spec else tk
        shape, strides = tuple(int(x) for x in desc.shape), tuple(int(x) for x in desc.stride)
        if role == "stats":
            geom = compact((role_tq, h)) if api._thd_lse_token_major else compact((1, h, api._thd_lse_head_stride or role_tq))
            alignment = 4
        else:
            tokens = role_tk if role in ("k", "v", "dk", "dv", "k_T") else role_tq
            shape = (1, shape[1], tokens, shape[3])
            strides = (max(tokens, 1) * strides[2], *strides[1:])
            geom = tuple(shape[i] for i in (0, 2, 1, 3)), tuple(strides[i] for i in (0, 2, 1, 3))
            alignment = 16
        geometry.append(geom)
        shape, strides = geom
        span = 0 if not math.prod(shape) else 1 + sum((n - 1) * st for n, st in zip(shape, strides))
        min_span = origin_min_span(role, span, api._thd_ro_spec, api._thd_lse_token_major)
        operands.append(Operand(_dtype_name(desc.dtype), shape, strides, span, alignment, desc.dtype.itemsize, min_span=min_span))
    return tuple(geometry), operands


def compile_plan_thd(api, main, mm_dk, mm_dq):
    """The half row's THD spec (``api.thd``): packed geometry, the two length operands (``allowed_numels`` B / B+1) at slots 9 / 10,
    the appended standalone-only delta at slot 11 (``_thd_delta_operand``: bound under ``external_delta``, with which the carve has no
    ``delta`` region and the artifact launches no ``dot``), the workspace carve (``_REGION_SLOTS_F16`` with the pad / fold slots None:
    no staging under THD), and the SIBLING artifact ``prepared_host.host_f16_thd`` under its own cache key (``thd`` + the THD config +
    the delta fact: the dense artifact's key and ABI are untouched)."""
    from .kernels.sm107.prepared_host import compile_host_f16_thd

    b = api.batch_size
    geometry, operands = _thd_geometry(api)
    operands += [Operand("int32", (b,), (1,), b, 4, 4, (b, b + 1)) for _ in range(2)]
    operands += [_thd_delta_operand(api)]
    external = bool(api.external_delta)
    origins = bool(api._thd_ro_spec)
    if origins:
        for name in api._thd_origin_dtypes:
            width = 8 if name == "int64" else 4
            operands.append(None if name is None else Operand(name, (b + 1,), (1,), b + 1, width, width))
    regions, offset = _regions(api, _REGION_SLOTS_F16)
    config = _thd_config(api)  # the half row's dS element size IS its io itemsize
    sm = _sm(api)
    dtype = _dsl_dtype(api.dtype)
    key = repr(
        (
            tuple(mod.FROST_SOURCE_DIGEST for mod in (main, mm_dk, mm_dq)),
            "thd",
            config,
            geometry,
            regions,
            _dtype_name(api.dtype),
            sm,
            external,
            api._thd_origins if origins else None,
            api._thd_origin_dtypes if origins else None,
        )
    )
    extra = dict(origin_specs=api._thd_origins, origin_dtypes=api._thd_origin_dtypes) if origins else {}
    entry = compile_host_f16_thd(
        main._host_origins if origins else main._host,
        None if getattr(main.CFG, "FUSE_DK", False) else (mm_dk._host_chain if origins else mm_dk._host),
        mm_dq._host_chain if origins else mm_dq._host,
        config,
        geometry,
        regions,
        dtype,
        sm,
        key,
        external_delta=external,
        symbol=f"frost_{api._NAME}_thd_prepared",
        **extra,
    )
    spec = _spec(
        api,
        entry,
        operands,
        offset,
        getattr(api, "_BINDING_NAME", api._NAME),
        ROLES_F16_THD + (RAGGED_ROLES if origins else ()),
        ATTRIBUTES_F16_THD + (RAGGED_ROLES if origins else ()),
        scale_log2=False,
        standalone_only_roles=(EXTERNAL_DELTA_ROLE,),
        length_form=True,
        native_binding=True,
    )
    if origins:
        # The half D256 body selects P to zero on masked cells after the exp2 and applies the scale linearly: any finite sign is served.
        spec = replace(spec, fn=_ThdOriginEntry(spec.fn, operands, offset, signed_scale=True))
    return spec


def _fp8_scalar_operands(api):
    """The fp8 row's twelve fp32 scalar operands (1 element, 4-byte aligned) and an amax operand per requested output
    (None-specialized otherwise, so ``bind()`` refuses an unrequested amax buffer and requires a requested one); returns
    ``(operands, requested)`` with ``requested`` the 4-tuple of bools (dQ, dK, dV, dP) the artifact is keyed on."""
    operands = [Operand("float32", (1,), (1,), 1, 4, 4) for _ in FP8_SCALARS]
    requested = tuple(name in api.amax_requested for name in FP8_AMAX)
    operands += [Operand("float32", (1,), (1,), 1, 4, 4) if flag else None for flag in requested]
    return operands, requested


def compile_plan_fp8(api, main, mm_dk, mm_dq):
    """The fp8 row's spec: the nine tensors, the twelve scalars and the four amax slots (``_fp8_scalar_operands``), then the two
    appended dense slots every row carries (``_appended_dense_operands``): slot 25, the caller's ``[B]`` int32 per-batch kv
    lengths under ``seq_kv_lens_present``; slot 26, under ``external_delta``, the caller's fp32 ``[B, H_q, S_q_pad]`` delta in
    TRUE units (the chain then launches no scaled ``dot`` and the carve has no ``delta`` region).  ``geometry[i]`` is operand i's
    static layout for every slot: the host views the scalars with a fixed ``[1]`` geometry, so slots 9..24 carry None, and the
    two appended geometries sit at 25 / 26 (the half row's convention: the next appended slot inherits no off-by-one)."""
    from .kernels.sm107.prepared_host import compile_host_fp8

    geometry, operands = _tensor_operands(api)
    scalars, requested = _fp8_scalar_operands(api)
    operands += scalars
    geometry += (None,) * len(scalars)
    appended, appended_geometry, seq_kv_present, external = _appended_dense_operands(api)
    operands += appended
    geometry += appended_geometry
    regions, offset = _regions(api, _REGION_SLOTS_FP8)
    config = _config(api)
    sm = _sm(api)
    sm_count = _sm_count(api)
    grad_dtype = _dsl_dtype(api.grad_dtype)
    key = repr(
        (
            tuple(mod.FROST_SOURCE_DIGEST for mod in (main, mm_dk, mm_dq)),
            config,
            geometry,
            regions,
            _dtype_name(api.grad_dtype),
            requested,
            sm,
            seq_kv_present,
            external,
            sm_count,
        )
    )
    entry = compile_host_fp8(
        main._host,
        mm_dk._host,
        mm_dq._host,
        config,
        geometry,
        regions,
        grad_dtype,
        requested,
        sm,
        key,
        seq_kv_present=seq_kv_present,
        external_delta=external,
        sm_count=sm_count,
    )
    return _spec(
        api,
        entry,
        operands,
        offset,
        "sdpa_bwd_sm107_fp8",
        ROLES_FP8,
        ATTRIBUTES_FP8,
        scale_log2=True,
        standalone_only_roles=(EXTERNAL_DELTA_ROLE,),
        native_binding=False,
    )


def _thd_config(api):
    """The THD hosts' ``config``: (B = sequences, H_q, H_kv, D, T_q cap, T_kv cap, S_q_pad (the q envelope padded), R_kv_cap (the
    blocked rows), head chunk, zero-fill, the dS workspace's bytes per element, persistent grid clusters, S_q envelope, S_kv
    envelope, the dQ rendering's B head group) -- all plan facts.  The half row's io itemsize IS its dS element size; the fp8 row's
    is 1 (e4m3) or 2 (the bf16 twin), which is why the slot is spelled as the dS size and never the io size."""
    return (
        api.batch_size,
        api.h_q,
        api.h_kv,
        api.head_dim_qk,
        api._t_q_cap,
        api._t_kv_cap,
        api._sq_pad,
        api._ws_rows_cap,
        api._qh_chunk,
        bool(api._zero_ws),
        api._bpe_ds,
        int(api._thd_units),
        api.s_q_max,
        api.s_k_max,
        # the dQ rendering's B head group (copied off the record in `compile()`, as the dense config does): the GQA group = one
        # dQ launch per head chunk, 1 = one per group member (`prepared_host._stage3_thd`)
        int(api._dq_b_head_group),
    )


def compile_plan_fp8_thd(api, main, mm_dk, mm_dq):
    """The fp8 row's THD spec (``api.thd``): the nine PACKED tensors (``_thd_geometry``), the two length operands at slots 9 / 10
    (``allowed_numels`` B / B+1), the twelve scalars and the requested amax (``_fp8_scalar_operands``), the workspace carve
    (``_REGION_SLOTS_FP8`` with the pad slots None: no staging under THD) and the SIBLING artifact ``prepared_host.host_fp8_thd``
    under its own cache key (``thd`` + the THD config + the delta fact): the dense artifact's key and ABI are untouched.  The delta
    slot is LAST (27, ``_thd_delta_operand``): the caller's PACKED head-major delta in TRUE units, bound under ``external_delta`` (the
    chain then launches no scaled ``dot`` and the carve has no ``delta`` region).  The host views the lengths, the scalars and the
    delta with fixed geometries, so ``geometry`` carries the nine packed layouts only, as the half row's THD plan does."""
    from .kernels.sm107.prepared_host import compile_host_fp8_thd

    b = api.batch_size
    geometry, operands = _thd_geometry(api)
    operands += [Operand("int32", (b,), (1,), b, 4, 4, (b, b + 1)) for _ in _THD_LENGTH_ROLES]
    scalars, requested = _fp8_scalar_operands(api)
    operands += scalars
    operands += [_thd_delta_operand(api)]
    external = bool(api.external_delta)
    origins = bool(api._thd_ro_spec)
    if origins:
        for name in api._thd_origin_dtypes:
            width = 8 if name == "int64" else 4
            operands.append(None if name is None else Operand(name, (b + 1,), (1,), b + 1, width, width))
    regions, offset = _regions(api, _REGION_SLOTS_FP8)
    config = _thd_config(api)
    sm = _sm(api)
    sm_count = _sm_count(api)
    grad_dtype = _dsl_dtype(api.grad_dtype)
    key = repr(
        (
            tuple(mod.FROST_SOURCE_DIGEST for mod in (main, mm_dk, mm_dq)),
            "thd",
            config,
            geometry,
            regions,
            _dtype_name(api.grad_dtype),
            requested,
            sm,
            sm_count,
            external,
            api._thd_origins if origins else None,
            api._thd_origin_dtypes if origins else None,
        )
    )
    extra = dict(origin_specs=api._thd_origins, origin_dtypes=api._thd_origin_dtypes) if origins else {}
    entry = compile_host_fp8_thd(
        main._host_origins if origins else main._host,
        mm_dk._host_chain if origins else mm_dk._host,
        mm_dq._host_chain if origins else mm_dq._host,
        config,
        geometry,
        regions,
        grad_dtype,
        requested,
        sm,
        key,
        sm_count=sm_count,
        external_delta=external,
        **extra,
    )
    spec = _spec(
        api,
        entry,
        operands,
        offset,
        "sdpa_bwd_sm107_fp8",
        ROLES_FP8_THD + (RAGGED_ROLES if origins else ()),
        ATTRIBUTES_FP8_THD + (RAGGED_ROLES if origins else ()),
        scale_log2=True,
        standalone_only_roles=(EXTERNAL_DELTA_ROLE,),
        length_form=True,
        native_binding=False,
    )
    if origins:
        # Frame: 28 operands (delta last) + 9 offsets, then workspace, scale_log2, scale, lens_form, stream.
        spec = replace(spec, fn=_ThdOriginEntry(spec.fn, operands, offset, delta=27, scale=39))
    return spec


def compile_plan_mxfp8(api, main, mm_dk, mm_dq):
    """The MXFP8 row's spec: the nine shared tensors, the four extra payloads (BSHD geometry) and the seven scale-factor tensors
    as OPAQUE byte blobs (``Operand.opaque_bytes``: the graph may declare any dims with the right F8_128x4 byte total -- the
    C++ node rewrites two of their strides before lowering, so nothing but the byte count is trusted; the SM100 adapter's rule),
    then the two appended dense slots every row carries (``_appended_dense_operands``): slot 20, the caller's ``[B]`` int32
    per-batch kv lengths under ``seq_kv_lens_present``; slot 21, under ``external_delta``, the caller's fp32 ``[B, H_q, S_q_pad]``
    delta (the chain then launches no ``dot`` over the ``o_f16`` / ``dO_f16`` ports and the carve has no ``delta`` region)."""
    from .kernels.sm107 import prepared_host as _host

    geometry, operands = _tensor_operands(api, ROLES[:9] + MXFP8_PAYLOADS)
    geometry = list(geometry)
    for name in MXFP8_SF:
        count = api._sf_expected_bytes(name)
        geometry.append(((count,), (1,)))
        operands.append(Operand("int8", (count,), (1,), count, 16, 1, opaque_bytes=True))
    # Slots 20 / 21: the caller's per-batch kv lengths and (TRUE-unit, bitwise the row's own bf16-port dot) delta.
    appended, appended_geometry, seq_kv_present, external = _appended_dense_operands(api)
    operands += appended
    geometry += appended_geometry
    regions, offset = _regions(api, _REGION_SLOTS_MXFP8)
    config = _config(api)
    sm = _sm(api)
    stage_sf_pads = bool(_host.MXFP8_STAGE_SF_PADS)  # read at plan build; part of the key (the poisoned-SF-pad RED twin flips it)
    ds_sf_policy = int(api._ds_policy)  # the adapter's dS policy (P-c bf16 dS | P-b block-scaled e4m3 dS): selects the chain the artifact runs
    # The dQ record's b_head_group (1 or the GQA group) rides in `config` and is the ONE source of the dQ launch count on both chains:
    # the block-scale arm indexes its B scale-factor descriptor by the same grouped head as B itself, and the host
    # (prepared_host._dq_launches) refuses any value that is neither 1 nor the group at trace time.
    key = repr(
        (
            tuple(mod.FROST_SOURCE_DIGEST for mod in (main, mm_dk, mm_dq)),
            config,
            tuple(geometry),
            regions,
            _dtype_name(api.grad_dtype),
            sm,
            stage_sf_pads,
            ds_sf_policy,
            seq_kv_present,
            external,
        )
    )
    entry = _host.compile_host_mxfp8(
        main._host,
        mm_dk._host,
        mm_dq._host,
        config,
        tuple(geometry),
        regions,
        sm,
        key,
        stage_sf_pads,
        ds_sf_policy,
        seq_kv_present=seq_kv_present,
        external_delta=external,
    )
    return _spec(
        api,
        entry,
        operands,
        offset,
        "sdpa_bwd_sm107_mxfp8",
        ROLES_MXFP8,
        ATTRIBUTES_MXFP8,
        scale_log2=True,
        standalone_only_roles=(EXTERNAL_DELTA_ROLE,),
        native_binding=False,
    )


def compile_plan_mxfp8_thd(api, main, mm_dk, mm_dq):
    """The MXFP8 row's THD spec (``api.thd``): the nine PACKED tensors and the four packed payloads (``_thd_geometry``), the two
    length operands at slots 9 / 10 (``allowed_numels`` B / B+1), the seven scale-factor blobs as PACKED per-tile operands
    (``Operand.packed_tile_bytes``: per-sequence-TILE-padded in cu_seqlens order -- the forward's convention -- so the live tile
    count is derived per call from the bound buffer, bounded by the plan's capacity -- the larger of ``ceil(T_cap / 128) + B`` tiles
    per head and the declared sample's own count -- one count per side; ``BwdLaunchSpec.packed_tile_groups`` frames the two counts after ``lens_form``), the workspace carve
    (``_REGION_SLOTS_MXFP8`` with the dense pad / fold slots None and the ``sf_*_pad`` slots re-purposed as the packed staging
    copies of the five SF tensors whose pad bytes the kernel or the GEMMs read, plus ``sf_meta``) and the SIBLING artifact
    ``prepared_host.host_mxfp8_thd`` under its own cache key (``thd`` + the THD config + the SF staging switch + the dS policy + the
    delta fact): the dense artifact's key and ABI are untouched.  The delta slot is LAST (22, ``_thd_delta_operand``): the caller's
    PACKED head-major delta in TRUE units (bitwise the row's own ``dot`` over the packed ``o_f16`` / ``dO_f16`` ports when the producer
    reproduces its order), bound under ``external_delta``; ``geometry`` carries a trailing None for it (the host views it from
    ``config``)."""
    from .kernels.sm107 import prepared_host as _host

    b = api.batch_size
    # Operand order follows the role list: the nine shared packed tensors, the two lengths (the host views them with a fixed
    # (B+1,) geometry: None here), the four packed payloads, then the seven SF blobs.
    geometry, operands = _thd_geometry(api)
    geometry = list(geometry) + [None, None]
    operands += [Operand("int32", (b,), (1,), b, 4, 4, (b, b + 1)) for _ in _THD_LENGTH_ROLES]
    payload_geometry, payload_operands = _thd_geometry(api, MXFP8_PAYLOADS)
    geometry += list(payload_geometry)
    operands += payload_operands
    for name in MXFP8_SF:
        cap = api._sf_capacity_bytes(name)  # the capacity in bytes: the larger of ceil(T_cap / 128) + B tiles per head and the declared count
        geometry.append(((cap,), (1,)))
        operands.append(Operand("int8", (cap,), (1,), cap, 16, 1, opaque_bytes=True, packed_tile_bytes=api._sf_tile_row_bytes(name)))
    # Slot 22, the caller's delta (the host views it from `config`: None here, as for the lengths).
    operands += [_thd_delta_operand(api)]
    geometry.append(None)
    external = bool(api.external_delta)
    origins = bool(api._thd_ro_spec)
    if origins:
        for name in api._thd_origin_dtypes:
            width = 8 if name == "int64" else 4
            operands.append(None if name is None else Operand(name, (b + 1,), (1,), b + 1, width, width))
    regions, offset = _regions(api, _REGION_SLOTS_MXFP8)
    config = _thd_config(api)
    sm = _sm(api)
    stage_sf_pads = bool(_host.MXFP8_STAGE_SF_PADS)  # read at plan build; part of the key (the poisoned-SF-pad RED twin flips it)
    ds_sf_policy = int(api._ds_policy)
    # The dQ record's b_head_group (1 or the GQA group) rides in `config` as on the dense plan: the block-scale arm's THD leg indexes
    # its packed B scale factors by the same grouped head as B (the SF tile prefix is a token-side term), one launch per head chunk.
    key = repr(
        (
            tuple(mod.FROST_SOURCE_DIGEST for mod in (main, mm_dk, mm_dq)),
            "thd",
            config,
            tuple(geometry),
            regions,
            _dtype_name(api.grad_dtype),
            sm,
            stage_sf_pads,
            ds_sf_policy,
            external,
            api._thd_origins if origins else None,
            api._thd_origin_dtypes if origins else None,
        )
    )
    extra = dict(origin_specs=api._thd_origins, origin_dtypes=api._thd_origin_dtypes) if origins else {}
    entry = _host.compile_host_mxfp8_thd(
        main._host,
        mm_dk._host_chain if origins else mm_dk._host,
        mm_dq._host_chain if origins else mm_dq._host,
        config,
        tuple(geometry),
        regions,
        sm,
        key,
        stage_sf_pads,
        ds_sf_policy,
        external_delta=external,
        **extra,
    )
    spec = _spec(
        api,
        entry,
        operands,
        offset,
        "sdpa_bwd_sm107_mxfp8",
        ROLES_MXFP8_THD + (RAGGED_ROLES_MXFP8 if origins else ()),
        ATTRIBUTES_MXFP8_THD + (RAGGED_ROLES_MXFP8 if origins else ()),
        scale_log2=True,
        standalone_only_roles=(EXTERNAL_DELTA_ROLE,),
        length_form=True,
        packed_tile_groups=(MXFP8_SF_Q_SIDE, MXFP8_SF_KV_SIDE),
        native_binding=False,
    )
    if origins:
        # Frame: 23 operands (delta last) + 13 offsets, then workspace, scale_log2, scale, lens_form, the two SF tile counts, stream.
        # The MXFP8 body zeroes P on masked cells after the exp2 and keeps S out of P at zero scale: any finite sign is served.
        spec = replace(
            spec, fn=_ThdOriginEntry(spec.fn, operands, offset, delta=22, scale=38, n_offsets=len(THD_ORIGIN_PORTS_MXFP8), n_tail=2, signed_scale=True)
        )
    return spec


def _spec(
    api,
    entry,
    operands,
    offset,
    name,
    roles,
    attributes,
    *,
    scale_log2,
    standalone_only_roles=(),
    length_form=False,
    packed_tile_groups=(),
    native_binding,
    runtime_ints=(),
):
    owner = SimpleNamespace(entry=entry, workspace_bytes=offset)
    fn = positional_entry(entry)
    if fn is None:
        raise NotImplementedError(f"{name} requires a positional tvm-ffi entry")
    return BwdLaunchSpec(
        owner,
        fn,
        tuple(operands),
        offset,
        int(api.q_desc.device.index or 0),
        api.scale_softmax,
        name,
        length_form=length_form,
        roles=roles,
        attributes=attributes,
        scale_log2=scale_log2,
        standalone_only_roles=tuple(standalone_only_roles),
        packed_tile_groups=tuple(tuple(g) for g in packed_tile_groups),
        runtime_ints=tuple(runtime_ints),
        native_binding=native_binding,
    )


def execute_standalone(api, tensors, workspace, current_stream, scale):
    """The adapter's ``execute``: torch tensors in role order -> facts -> ``bind`` -> the artifact.  The nine tensor roles are
    held to the plan's exact geometry (Stats: contiguous with the plan's element count); scalars and amax bind by facts alone."""
    import torch
    from cudnn._device import ensure_current_context
    from cudnn.sdpa.fwd.prepared import facts_of_tensor
    from .prepared import execute

    spec = api._prepared
    ws = facts_of_tensor(workspace)
    if ws is None or ws.dtype != "uint8" or not ws.contiguous or ws.span < spec.workspace_bytes or ws.device != (2, spec.device_index):
        raise ValueError(f"{spec.name} requires {spec.workspace_bytes} bytes of contiguous uint8 workspace on CUDA device {spec.device_index}")
    if current_stream is None:
        current_stream = torch.cuda.current_stream(api.q_desc.device).cuda_stream
    facts = dict(zip(spec.roles, map(facts_of_tensor, tensors)))
    geometry = []
    for i, op in enumerate(spec.operands):
        geom = None
        if op is not None and not op.opaque_bytes:
            if i == 5:
                stats = facts["stats"]
                if stats is not None and (not stats.contiguous or stats.numel != math.prod(op.shape)):
                    raise ValueError(f"{spec.name}: Stats must be contiguous with {math.prod(op.shape)} elements")
            elif spec.roles[i].startswith("ragged_"):
                actual = facts[spec.roles[i]]
                if actual is not None and (not actual.contiguous or actual.numel != api.batch_size + 1):
                    raise ValueError(f"{spec.name}: {spec.roles[i]} must be contiguous with B+1 elements")
            elif len(op.shape) == 4 and spec.roles[i] != "bias":
                # The declared logical-BHSD geometry of the kernels' [B, S, H, D] operand view (the nine shared roles and the
                # MXFP8 row's four extra payloads); the fp8 row's [1] scalars and the opaque SF blobs bind by facts alone.
                geom = tuple(op.shape[j] for j in (0, 2, 1, 3)), tuple(op.strides[j] for j in (0, 2, 1, 3))
        geometry.append(geom)
    stream = int(current_stream)
    device_context = nullcontext() if torch.cuda.current_device() == spec.device_index else torch.cuda.device(spec.device_index)
    with device_context:
        ensure_current_context(stream, spec.device_index)
        execute(spec, facts, ws.ptr, stream, scale=scale, geometry=tuple(geometry))
