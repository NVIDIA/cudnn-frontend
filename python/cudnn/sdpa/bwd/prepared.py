# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Immutable backward launch metadata and per-call pointer binding.

Half graph, standalone and staged plans share a native fixed-contract binder
on SM80, SM100/SM103, SM107 and SM120. Each half host declares that ownership
when building its spec. Quantized contracts retain the Python implementation;
graph raw storage and standalone carrier rules meet in the same half binder.
"""

from dataclasses import dataclass, field
import math

from cudnn.frost.compiled_cache import positional_entry
from cudnn.sdpa.fwd.prepared import _native_pack_from_facts, facts_of_roles
from cudnn.sdpa.graph_analyzer import attn_scale_positive_in_fp32, positive_scale_refusal, read_runtime_scale

ROLES = ("q", "k", "v", "o", "do", "stats", "dq", "dk", "dv", "seq_q", "seq_kv", "sink", "dsink", "bias", "dbias")
ATTRIBUTES = ("q", "k", "v", "o", "do", "stats", "dq", "dk", "dv", "seq_len_q", "seq_len_kv", "sink_token", "dsink", "bias", "dbias")


def native_frames_runtime_ints() -> bool:
    """The loaded extension's ``_SdpaBwdBinder`` frames ``BwdLaunchSpec.runtime_ints``; an older build omits them."""
    from cudnn import _pybind_module

    return bool(getattr(getattr(_pybind_module, "_SdpaBwdBinder", None), "supports_runtime_ints", False))


@dataclass(frozen=True)
class Operand:
    dtype: str
    shape: tuple
    strides: tuple
    span: int
    alignment: int
    itemsize: int
    allowed_numels: tuple = ()
    opaque_bytes: bool = False
    # A PACKED per-tile byte blob (appended; 0 = fixed): the MXFP8 THD scale-factor tensors, laid out per (head, 128-token tile)
    # in cu_seqlens order at ``packed_tile_bytes`` per tile row.  Their LIVE byte count is a per-call fact of the bound buffer
    # (the forward's convention, native forward scale-factor binding): ``bind()`` requires whole tile rows, derives
    # ``count = nbytes // packed_tile_bytes`` and refuses a count above the plan's capacity (``span`` = the capacity in bytes: the
    # larger of ``ceil(T_cap / 128) + B`` tiles per head and the declared scale-factor sample's own count);
    # the counts reach the artifact as appended Int32 frame entries (``BwdLaunchSpec.packed_tile_groups``).
    packed_tile_bytes: int = 0
    # Smallest bound storage ``bind()`` accepts, in elements (-1 = ``span``): a THD port addressed at bound ragged offsets reads and
    # writes only rows below offsets[B], so the declared token capacity is not an allocation size.
    min_span: int = -1


def origin_min_span(role, span, bound_ports, stats_token_major):
    """``Operand.min_span`` of a THD port: one element when it is addressed at bound ragged offsets (it touches only rows
    below offsets[B]), else -1 (the full span). Head-major Stats keeps its span: its head stride is physical."""
    if role not in bound_ports or (role == "stats" and not stats_token_major):
        return -1
    return min(span, 1)


def guard_bytes(op):
    """Bytes a launch-time overlap guard attributes to ``op``: its span, or ``min_span`` when it may be bound below its
    declared capacity (the binder already bounds it by the storage it was bound with)."""
    if op is None:
        return 0
    return (op.span if op.min_span < 0 else op.min_span) * op.itemsize


@dataclass(frozen=True)
class BwdLaunchSpec:
    artifact: object
    fn: object
    operands: tuple
    workspace_bytes: int
    device_index: int
    scale: float
    name: str = "sdpa_bwd_sm120"
    length_form: bool = False
    roles: tuple = ROLES
    attributes: tuple = ATTRIBUTES
    scale_log2: bool = True
    # Roles only the standalone ``execute`` binds (the sm107 half row's caller-provided ``delta``): no graph declares them, so
    # ``PreparedBwdLaunch`` frames them as absent instead of reading a ``SdpaBinding`` attribute that does not exist.  Every
    # other attribute is read strictly -- a misspelled role in a spec still fails at plan build, never as a silent None.
    standalone_only_roles: tuple = ()
    # Groups of PACKED per-tile roles (appended; empty on every dense plan): each entry names the roles that must share ONE
    # packed tile count -- derived per call from their bound byte sizes (``Operand.packed_tile_bytes``) -- and contributes ONE
    # appended Int32 frame entry (the group's count, in this order) right after ``lens_form``.  The MXFP8 THD plan declares two:
    # the q side (``sf_q``, ``sf_q_T``, ``sf_do``, ``sf_do_T``) and the kv side (``sf_k``, ``sf_k_T``, ``sf_v``); a count of 0 (no live
    # tile on that side) is framed as 1 -- a tensor map needs a positive extent, and the kernels' clamped maps never read it.
    packed_tile_groups: tuple = ()
    # Plan integers the artifact takes at run time rather than baking in (appended; empty on most plans): framed in this
    # order after every other scalar, right before the stream.  The dense half d256 plan frames its sequence extents here
    # (``prepared_sm107.RUNTIME_S_DIMS``), so plans that differ only in S share one artifact.
    runtime_ints: tuple = ()
    native_binding: bool = field(kw_only=True)
    native: object = field(init=False, default=None, repr=False, compare=False)
    native_roles: tuple = field(init=False, default=(), repr=False, compare=False)
    native_indices: tuple = field(init=False, default=(), repr=False, compare=False)

    def __post_init__(self):
        if self.native_binding:
            from cudnn import _pybind_module

            if self.runtime_ints and not native_frames_runtime_ints():
                raise RuntimeError(f"{self.name}: the loaded frontend extension does not frame runtime_ints; rebuild it")
            object.__setattr__(self, "native_roles", self.roles[: len(self.operands)])
            object.__setattr__(self, "native_indices", tuple(range(len(self.operands))))
            object.__setattr__(self, "native", _pybind_module._SdpaBwdBinder(self, (None,) * len(self.operands)))


def build_sm120_spec(api):
    operands = []
    for role in ROLES:
        if role in ("seq_q", "seq_kv"):
            enabled = getattr(api, role + "_lens_present")
            op = Operand("int32", (api.batch_size,), (1,), api.batch_size, 4, 4) if enabled else None
        else:
            desc = getattr(api, role + "_desc")
            if desc is None:
                op = None
            else:
                shape, strides = tuple(desc.shape), tuple(desc.stride)
                span = 1 + sum((int(n) - 1) * int(st) for n, st in zip(shape, strides))
                alignment = 16 if role in ROLES[:5] + ROLES[6:9] else desc.dtype.itemsize
                op = Operand(str(desc.dtype).split(".")[-1], shape, strides, span, alignment, desc.dtype.itemsize)
        operands.append(op)
    owner = api._compiled_kernel
    if owner.workspace_bytes != api.scratch_workspace_bytes():
        raise RuntimeError("SM120 backward compiled workspace layout disagrees with its advertised size")
    fn = positional_entry(owner.entry)
    if fn is None:
        raise NotImplementedError("SM120 backward requires a positional tvm-ffi entry")
    return BwdLaunchSpec(owner, fn, tuple(operands), owner.workspace_bytes, int(api.q_desc.device.index or 0), api.scale_softmax, native_binding=True)


def _address_runs(op):
    """``(block, period)`` in bytes of ``op``'s declared addresses: the innermost contiguous run and the GCD of the outer strides."""
    block, period = op.itemsize, 0
    for n, stride in sorted(((n, st * op.itemsize) for n, st in zip(op.shape, op.strides) if n != 1), key=lambda axis: axis[1]):
        if period == 0 and stride == block:
            block *= n
        else:
            period = math.gcd(period, stride)
    return block, period


def _gradients_overlap(a, b):
    """``a``/``b`` = ``(pointer, extent_bytes, op)``. Disjoint extents, or interleaved runs of a common stride period, do not
    overlap; anything else is reported (conservative: no exact walk)."""
    (ap, abytes, aop), (bp, bbytes, bop) = a, b
    if ap + abytes <= bp or bp + bbytes <= ap:
        return False
    (ablock, aperiod), (bblock, bperiod) = _address_runs(aop), _address_runs(bop)
    period = math.gcd(aperiod, bperiod)
    if period:
        delta = (bp - ap) % period
        return not (delta >= ablock and period - delta >= bblock)
    return True


def bound_bytes(op, observed_span):
    """Bytes ``op`` occupies bound over ``observed_span`` elements of storage (-1 = unknown): its span, or the bound storage
    when it may be bound below its declared capacity."""
    if 0 <= op.min_span < op.span:
        return (max(op.min_span, min(op.span, observed_span)) if observed_span >= 0 else op.span) * op.itemsize
    return op.span * op.itemsize


def _same_geometry(actual, expected):
    # Singleton strides do not address any second element. In particular Stats
    # may add or remove its trailing singleton dimension without changing layout.
    return tuple((n, st) for n, st in zip(*actual) if n != 1) == tuple((n, st) for n, st in zip(*expected) if n != 1)


def bind(spec, facts, workspace_ptr, stream_int, *, scale=None, geometry=None, raw_storage=False, workspace_guard=None):
    """Validate every operand before launching any stage, including bias initialization."""
    if spec.native_binding:
        assert workspace_guard is None, "workspace_guard is a Python-binder option"
        pack = _native_pack_from_facts(facts, spec.native_roles)
        return list(spec.native.bind(pack, spec.native_indices, workspace_ptr, stream_int, (), scale, raw_storage, geometry))
    return _bind_python(spec, facts, workspace_ptr, stream_int, scale=scale, geometry=geometry, raw_storage=raw_storage, workspace_guard=workspace_guard)


def _bind_python(spec, facts, workspace_ptr, stream_int, *, scale=None, geometry=None, raw_storage=False, workspace_guard=None):
    """Python-owned quantized backward contracts (also the differential test reference).

    ``workspace_guard``: ``(ptr, bytes)`` that no operand may overlap, when the launch is one stage of a larger workspace."""
    guard_ptr, guard_bytes = workspace_guard or (workspace_ptr, spec.workspace_bytes)
    if spec.workspace_bytes > 0 and (not workspace_ptr or workspace_ptr % 16):
        raise ValueError(f"{spec.name} needs an aligned caller workspace")
    frame = []
    packed_tiles = {}
    gradients = []
    for i, (name, op) in enumerate(zip(spec.roles, spec.operands)):
        f = facts.get(name)
        label = name + "_lens" if name in ("seq_q", "seq_kv") else name
        if op is None:
            if f is not None:
                raise ValueError(f"{spec.name}: {name} was not compiled into this specialization")
            frame.append(None)
            continue
        if f is None:
            raise ValueError(f"{spec.name}: {name} is required by this specialization")
        if f.device not in ((2, spec.device_index), (-1, -1)):
            raise ValueError(f"{spec.name}: {label} must be on CUDA device {spec.device_index}")
        if f.dtype and f.dtype != op.dtype and not op.opaque_bytes:
            raise ValueError(f"{spec.name}: {name} must be {op.dtype}; got {f.dtype}")
        if not f.ptr or f.ptr % op.alignment:
            raise ValueError(f"{spec.name}: {name} base address must be {op.alignment}-byte aligned")
        observed_span = f.span
        if op.opaque_bytes:
            from cudnn.frost.buffers import DTYPE_ITEMSIZE
            from cudnn.sdpa.fwd.prepared import _sf_byte_count

            width = DTYPE_ITEMSIZE.get(f.dtype, 1)
            observed_span *= width
            if op.packed_tile_bytes:
                # A packed per-tile blob: the LIVE byte count is the bound buffer's (whole tile rows, at most the plan's
                # capacity ``op.span``); its tile count is framed for the artifact below (``packed_tile_groups``).
                nbytes = _sf_byte_count(f.shape, f.strides, f.dtype) if f.shape else observed_span
                if nbytes < 0:
                    raise ValueError(f"{spec.name}: {name} must expose its storage extent (a packed scale-factor tensor's tile count is derived from it)")
                if nbytes % op.packed_tile_bytes:
                    raise ValueError(f"{spec.name}: {name} must hold whole packed SF tile rows of {op.packed_tile_bytes} bytes; got {nbytes} bytes")
                if nbytes > op.span:
                    raise ValueError(
                        f"{spec.name}: {name} holds {nbytes // op.packed_tile_bytes} packed SF tiles per head, above the plan's capacity of "
                        f"{op.span // op.packed_tile_bytes} (the larger of ceil(max_total_seq_len / 128) + B and the declared scale-factor sample's tile count)"
                    )
                packed_tiles[name] = nbytes // op.packed_tile_bytes
            elif f.shape and _sf_byte_count(f.shape, f.strides, f.dtype) != op.span:
                raise ValueError(f"{spec.name}: {name} must contain {op.span} dense storage bytes")
        if not op.packed_tile_bytes and observed_span >= 0 and observed_span < (op.span if op.min_span < 0 else op.min_span):
            raise ValueError(f"{spec.name}: {name} backing storage is too small for the declared strides")
        if (
            not raw_storage
            and name in ("seq_q", "seq_kv", "sink", "dsink", "bias", "dbias")
            and f.shape
            and (not f.contiguous or f.numel not in (op.allowed_numels or (math.prod(op.shape),)))
        ):
            raise ValueError(f"{spec.name}: {label} must be contiguous with {math.prod(op.shape)} elements")
        if geometry is not None and geometry[i] is not None and f.shape and not _same_geometry((f.shape, f.strides), geometry[i]):
            raise ValueError(f"{spec.name}: {name} runtime geometry must match this fixed backward plan")
        # the operand's extent for the overlap test: a packed per-tile blob by its LIVE bytes -- its ``span`` is the plan's
        # capacity, which may run past the bound buffer into a caller workspace placed right after it
        if op.packed_tile_bytes and name in packed_tiles:
            extent = packed_tiles[name] * op.packed_tile_bytes
        elif op.allowed_numels and f.shape and not raw_storage:
            extent = f.numel * op.itemsize
        else:
            extent = bound_bytes(op, observed_span)
        if guard_bytes > 0 and guard_ptr < f.ptr + extent and f.ptr < guard_ptr + guard_bytes:
            raise ValueError(f"{spec.name}: caller workspace overlaps {name}")
        if name in ("dq", "dk", "dv"):
            gradients.append((name, (f.ptr, extent, op)))
        frame.append(f.ptr)
    # A gradient bound below its declared capacity: the launch guards see only its first element.
    if any(0 <= op.min_span < op.span for _, (_, _, op) in gradients):
        for i, (first, a) in enumerate(gradients):
            for second, b in gradients[i + 1 :]:
                if _gradients_overlap(a, b):
                    raise ValueError(f"{spec.name}: {first} overlaps {second}")
    scale = spec.scale if scale is None else float(scale)
    frame.append(workspace_ptr)
    if spec.scale_log2:
        frame.append(scale * math.log2(math.e))
    frame.append(scale)
    if spec.length_form:
        # Graph THD declarations carry B lengths. Standalone also accepts B+1
        # prefixes; their form is host metadata, never a device read.  The two
        # length operands are found by ROLE NAME: a slot index would be a hidden
        # coupling between every THD spec's operand order and this binder (a
        # differently ordered sibling spec would read a scalar's shape as a
        # length form, silently).
        form = 0
        if not raw_storage:
            for bit, name in enumerate(("seq_q", "seq_kv")):
                f = facts.get(name)
                if f is None or name not in spec.roles:
                    continue
                op = spec.operands[spec.roles.index(name)]
                if op is not None and f.numel == op.shape[0] + 1:
                    form |= 1 << bit
        frame.append(form)
    for group in spec.packed_tile_groups:
        # One packed SF tile count per group, derived above from the bound buffers; every role of the group must agree (the
        # forward's "sf_k and sf_v must have the same packed tile count").  0 live tiles is framed as 1 (a positive descriptor
        # extent the kernels' clamped maps never read).
        counts = {name: packed_tiles[name] for name in group if name in packed_tiles}
        if len(set(counts.values())) > 1:
            raise ValueError(f"{spec.name}: {' / '.join(group)} must share one packed SF tile count; got {counts}")
        frame.append(max(1, next(iter(counts.values()), 0)))
    frame.extend(spec.runtime_ints)
    frame.append(stream_int)
    return frame


def execute(spec, facts, workspace_ptr, stream_int, *, scale=None, geometry=None, raw_storage=False):
    frame = bind(spec, facts, workspace_ptr, stream_int, scale=scale, geometry=geometry, raw_storage=raw_storage)
    spec.fn(*frame)


class PreparedBwdLaunch:
    def __init__(self, spec, binding, *, runtime_scale=False, scale_refusal=None, any_sign_engine=None):
        self.spec = spec
        # A runtime attn_scale: read from the pack at every execute and handed to the binder in natural units.
        self._scale_uid = binding.attn_scale.get_uid() if runtime_scale else None
        # Why this plan refuses a runtime scale <= 0 (None = served): the row's constant-scale admission at -1.
        self._scale_refusal = scale_refusal
        self._any_sign_engine = any_sign_engine
        self._scale_index = None
        # A role listed in ``BwdLaunchSpec.standalone_only_roles`` is ABSENT on the graph path (framed as None by ``bind``):
        # the sm107 half row's ``delta`` slot (``prepared_sm107.EXTERNAL_DELTA_ROLE``), which no graph declares.  Every
        # other role is a ``SdpaBinding`` attribute, read strictly.
        tensors = [None if name in spec.standalone_only_roles else getattr(binding, name) for name in spec.attributes]
        self._roles = [name for name, tensor in zip(spec.roles, tensors) if tensor is not None]
        self._uids = [tensor.get_uid() for tensor in tensors if tensor is not None]
        self._geometry = tuple((tuple(t.get_dim()), tuple(t.get_stride())) if t is not None else None for t in tensors)
        self._indices = None
        self._native_indices = None
        self._native = None
        if spec.native_binding:
            from cudnn import _pybind_module

            self._native = _pybind_module._SdpaBwdBinder(spec, self._geometry)

    @property
    def reads_runtime_scale(self) -> bool:
        """Whether execute reads a runtime attn_scale from the pack."""
        return self._scale_uid is not None

    def execute(self, pack, workspace_ptr, stream, stream_int):
        if self._indices is None:
            self._indices = [pack.index_of(uid) for uid in self._uids]
            if self._scale_uid is not None:
                self._scale_index = pack.index_of(self._scale_uid)
        scale = None if self._scale_uid is None else read_runtime_scale(pack, self._scale_index)
        if scale is not None and self._scale_refusal is not None and not attn_scale_positive_in_fp32(scale):
            raise positive_scale_refusal(scale, self._scale_refusal, self._any_sign_engine)
        if self._native is not None:
            if self._native_indices is None:
                indices = dict(zip(self._roles, self._indices))
                self._native_indices = tuple(indices.get(role, -1) for role in self.spec.roles[: len(self.spec.operands)])
            if scale is None:
                self._native.execute(pack.native, self._native_indices, workspace_ptr, stream_int, tuple(pack.overridden))
            else:
                self.spec.fn(*self._native.bind(pack.native, self._native_indices, workspace_ptr, stream_int, tuple(pack.overridden), scale))
            return
        self.spec.fn(*self._python_frame(pack, workspace_ptr, stream_int, scale))

    def bind(self, pack, workspace_ptr, stream_int, workspace_guard=None):
        """The validated launch frame without launching (Python-bound specs without a runtime scale)."""
        assert self._native is None and self._scale_uid is None
        if self._indices is None:
            self._indices = [pack.index_of(uid) for uid in self._uids]
        return self._python_frame(pack, workspace_ptr, stream_int, None, workspace_guard)

    def _python_frame(self, pack, workspace_ptr, stream_int, scale, workspace_guard=None):
        facts = dict(zip(self._roles, facts_of_roles(pack, self._indices)))
        # Graph bindings are raw storage under the declared layout, including
        # strided producer views. Explicit overrides are different: they change
        # the requested operation, which this fixed backward artifact cannot do.
        geometry = None
        if pack.overridden:
            overridden = {role for role, index in zip(self._roles, self._indices) if index in pack.overridden}
            geometry = tuple(g if role in overridden else None for role, g in zip(self.spec.roles, self._geometry))
        return bind(self.spec, facts, workspace_ptr, stream_int, scale=scale, geometry=geometry, raw_storage=True, workspace_guard=workspace_guard)
