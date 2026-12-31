# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fixed SM80 dense declarations and per-call pointer binding.

The graph and standalone adapter share this binder. No runtime tensor views,
layout copies, allocation, compilation or stream state belong to the spec.
"""

from dataclasses import dataclass, field

from cudnn.frost.compiled_cache import positional_entry
from cudnn.sdpa.graph_analyzer import read_runtime_scale

ROLES = ("q", "k", "v", "o", "stats", "seq_kv", "seq_q", "sink", "bias")
PAGED_ROLES = ROLES + ("paged_k", "paged_v")


@dataclass(frozen=True)
class Operand:
    shape: tuple
    strides: tuple
    dtype: str
    span: int
    alignment: int
    contiguous: bool


@dataclass(frozen=True)
class LaunchSpec:
    artifact: object
    fn: object
    operands: tuple
    device_index: int
    scale: float
    workspace_bytes: int = 0
    # FP8 K/V: the frame carries o_scale (descale_v) after the natural scale.
    kv_fp8: bool = False
    # Dense shape overrides: the binder reads each operand's live extent and strides (within the declaration) into the frame.
    bounded: bool = False
    # The bias kernels read the frame's second scale as |scale|. The binder gives an unmarked (older) spec 1 / |scale|.
    natural_bias_scale: bool = True
    # The bias batch extent was declared (sample_bias). Otherwise a declared batch of one reads the carrier's first plane.
    exact_bias_batch: bool = False
    native: object = field(init=False, default=None, repr=False, compare=False)

    def __post_init__(self):
        from cudnn import _pybind_module

        object.__setattr__(self, "native", _pybind_module._SdpaSm80FwdBinder(self))


def native_layouts(api):
    """Admit declarations the vector loads/stores can serve without staging."""
    from cudnn.sdpa.native_sm80 import forward_adapter_mismatch

    return forward_adapter_mismatch(api) is None


def bias_binder_mismatch():
    """Why the loaded native binder cannot launch a bias plan, or None.

    The bias kernels read the frame's second scale as |scale|. A binder built before that change passes 1 / |scale| through
    the same call, which would silently change O and Stats, and does not check which axes a bias broadcasts.
    """
    from cudnn import _pybind_module

    if getattr(_pybind_module._SdpaSm80FwdBinder, "supports_bias_declaration", False):
        return None
    return "SM80 additive bias requires the matching native cuDNN Frontend extension (its binder predates the natural bias scale); rebuild the extension"


def build_spec(api):
    from cudnn.frost.buffers import is_contiguous
    from cudnn.frost.compiled_cache import template_key
    from cudnn.sdpa.fwd.kernels.sm80.prepared_host import compile_bounded_host, compile_host

    # Every graph and standalone bias plan passes here, before anything compiles.
    if api._bias_present and (reason := bias_binder_mismatch()) is not None:
        raise NotImplementedError(reason)
    operands, geometry = [], []

    def add(shape, strides, dtype, alignment, *, bshd=False):
        shape, strides = tuple(shape), tuple(strides)
        span = 1 + sum((int(n) - 1) * int(st) for n, st in zip(shape, strides))
        operands.append(Operand(shape, strides, str(dtype).split(".")[-1], span, alignment, is_contiguous(shape, strides)))
        order = (0, 2, 1, 3) if bshd else tuple(range(len(shape)))
        geometry.append((tuple(shape[i] for i in order), tuple(strides[i] for i in order)))

    for desc in (api.q_desc, api.k_desc, api.v_desc, api.o_desc):
        add(desc.shape, desc.stride, desc.dtype, 16, bshd=True)
    if api.lse_desc is not None:
        add(api.lse_desc.shape, api.lse_desc.stride, "float32", 4)
    else:
        operands.append(None)
        geometry.append(None)
    # A graph declares the sink's head pitch (_sm80_sink_stride, 0 broadcasts one value); a standalone carrier must be contiguous.
    declared_sink_stride = getattr(api, "_sm80_sink_stride", None)
    sink_stride = 1 if declared_sink_stride is None else declared_sink_stride
    for enabled, count, dtype, stride in (
        (api.seq_kv_lens_present, api.batch_size + int(api.cu_seq_kv_lens), "int32", 1),
        (api.seq_q_lens_present, api.batch_size + int(api.cu_seq_q_lens), "int32", 1),
        (api.has_sink, api.h_q, "float32", sink_stride),
    ):
        if enabled:
            add((count,), (stride,), dtype, 4)
        else:
            operands.append(None)
            geometry.append(None)
    if api._bias_present:
        # The declared (1|B, 1|H_q, 1|S_q, S_kv) storage, or the compact (1, H_q, S_q, S_kv) plane without a sample.
        # Unit axes carry stride 0: the kernel reads index 0 there, and equal layouts share one artifact.
        if api.bias_desc is not None:
            shape, strides = tuple(int(n) for n in api.bias_desc.shape), tuple(int(st) for st in api.bias_desc.stride)
        else:
            shape = (1, api.h_q, api.s_q_max, api.s_k_max)
            strides = (api.h_q * api.s_q_max * api.s_k_max, api.s_q_max * api.s_k_max, api.s_k_max, 1)
        strides = tuple(st if n > 1 else 0 for n, st in zip(shape, strides))
        add(shape, strides, "float32" if api._bias_fp32 else api.dtype, 4 if api._bias_fp32 else 2)
    else:
        operands.append(None)
        geometry.append(None)
    if api.paged:
        for shape, strides in api._sm80_paged_table_geometry:
            add(shape, strides, "int32", 4)
    geometry = tuple(geometry)
    from cudnn.sdpa.fwd.kernels.sm100.split_combine import FROST_SOURCE_DIGEST as combine_digest

    key = template_key(
        vars(api._k_mod),
        dict(
            geometry=geometry,
            swa_window=api.swa_window_runtime,
            right_bound=api.right_bound_runtime,
            max_skv=api.s_k_max if api.paged else None,
            combine_digest=combine_digest if api.split_kv > 1 else None,
        ),
        "prepared_dense",
    )
    bounded = bool(getattr(api, "dense_bounded", False))
    if bounded:
        key = template_key(
            vars(api._k_mod),
            dict(heads=(api.h_q, api.h_kv), dimensions=(api.head_dim_qk, api.head_dim_v), right_bound=api.right_bound_runtime),
            "prepared_dense_bounded",
        )
        artifact = compile_bounded_host(api._k_mod, api._params, (api.h_q, api.h_kv), (api.head_dim_qk, api.head_dim_v), api.right_bound_runtime, key)
    else:
        artifact = compile_host(api._k_mod, api._params, geometry, api.swa_window_runtime, api.right_bound_runtime, key, api.s_k_max if api.paged else None)
    fn = positional_entry(artifact)
    if fn is None:
        raise NotImplementedError("SM80 prepared forward requires a positional tvm-ffi entry")
    return LaunchSpec(
        artifact,
        fn,
        tuple(operands),
        int(api.q_desc.device.index or 0),
        api.scale_softmax,
        api.scratch_workspace_bytes(),
        kv_fp8=bool(api._params.kv_fp8),
        bounded=bounded,
        exact_bias_batch=getattr(api, "bias_desc", None) is not None,
    )


def bind(spec, facts, stream_int, *, scale=None, overridden=None, raw_storage=False):
    """Bind native metadata through the template's sole native contract."""
    from .prepared import _native_pack_from_facts

    roles = PAGED_ROLES[: len(spec.operands)]
    pack = _native_pack_from_facts(facts, roles)
    overridden_indices = tuple(i for i, role in enumerate(roles) if overridden is not None and role in overridden)
    return list(spec.native.bind(pack, tuple(range(len(roles))), stream_int, scale, overridden_indices, raw_storage))


def execute(spec, facts, stream_int, *, scale=None, overridden=None, raw_storage=False, workspace_ptr=0):
    _check_workspace_pointer(spec, workspace_ptr)
    frame = bind(spec, facts, stream_int, scale=scale, overridden=overridden, raw_storage=raw_storage)
    spec.fn(*frame, *((workspace_ptr,) if spec.workspace_bytes else ()))


def _check_workspace_pointer(spec, workspace_ptr):
    if spec.workspace_bytes and (not workspace_ptr or workspace_ptr % 16):
        raise ValueError("SM80 split-KV workspace must be non-null and 16-byte aligned")


class PreparedSm80Launch:
    def __init__(self, spec, binding, *, runtime_scale=None, kv_descale=None):
        self.spec = spec
        # runtime_scale: the adapter's runtime_scale_arg for an attn_scale read from the pack at every execute (None: static).
        self._runtime_scale = runtime_scale
        # kv_descale: prepared.KvDescale over the plan's natural attn_scale (the binder applies log2(e)); descale_k
        # multiplies the scale, descale_v is the kernel's o_scale.
        self._kv_descale = kv_descale
        self._scale_uid = binding.attn_scale.get_uid() if runtime_scale is not None else None
        self._scale_index = None
        attributes = ("q", "k", "v", "o", "stats", "seq_len_kv", "seq_len_q", "sink_token", "bias", "paged_k_table", "paged_v_table")
        tensors = [getattr(binding, name) for name in attributes[: len(spec.operands)]]
        for index, name in ((5, "cu_seq_len_kv"), (6, "cu_seq_len_q")):
            cumulative = getattr(binding, name)
            if cumulative is not None:
                tensors[index] = cumulative
        self._roles = [name for name, t in zip(PAGED_ROLES, tensors) if t is not None]
        self._uids = [t.get_uid() for t in tensors if t is not None]
        self._indices = None
        self._native_indices = None

    @property
    def reads_runtime_scale(self) -> bool:
        return self._runtime_scale is not None

    def execute(self, pack, workspace_ptr, stream, stream_int):
        if self._indices is None:
            self._indices = [pack.index_of(uid) for uid in self._uids]
            if self._scale_uid is not None:
                self._scale_index = pack.index_of(self._scale_uid)
            if self._kv_descale is not None:
                self._kv_descale.prepare(pack.index_of)
        scale = None if self._runtime_scale is None else self._runtime_scale(read_runtime_scale(pack, self._scale_index))
        o_scale = None
        if self._kv_descale is not None:
            k_scale, o_scale = self._kv_descale.read(pack)
            scale = scale if k_scale is None else k_scale
        if self._native_indices is None:
            roles = dict(zip(self._roles, self._indices))
            self._native_indices = tuple(roles.get(role, -1) for role in PAGED_ROLES[: len(self.spec.operands)])
        # Half plans keep the six-argument call, which a native extension built before the o_scale slot also takes.
        args = (pack.native, self._native_indices, stream_int, scale, tuple(pack.overridden), True) + ((o_scale,) if self.spec.kv_fp8 else ())
        if self.spec.workspace_bytes:
            _check_workspace_pointer(self.spec, workspace_ptr)
            frame = self.spec.native.bind(*args)
            self.spec.fn(*frame, workspace_ptr)
        else:
            self.spec.native.execute(*args)


def execute_tensors(spec, buffers, stream_int, *, scale=None, workspace=None):
    """Observe current standalone carriers once; keep their stricter contract."""
    from cudnn import _pybind_module
    from cudnn.sdpa.fwd.prepared import _set_native_fact, facts_of_tensor

    workspace_ptr = 0
    if spec.workspace_bytes:
        ws = facts_of_tensor(workspace) if workspace is not None else None
        if ws is None or ws.device != (2, spec.device_index) or not ws.contiguous or ws.numel * workspace.element_size() < spec.workspace_bytes:
            raise ValueError(f"SM80 split-KV requires a contiguous {spec.workspace_bytes}-byte workspace on the plan device")
        workspace_ptr = ws.ptr
        _check_workspace_pointer(spec, workspace_ptr)
    pack, unread = _pybind_module._read_buffer_sequence(buffers)
    for index in unread:
        _set_native_fact(pack, index, facts_of_tensor(buffers[index]))
    if spec.workspace_bytes:
        frame = spec.native.bind(pack, tuple(range(len(spec.operands))), stream_int, scale, (), False)
        spec.fn(*frame, workspace_ptr)
    else:
        spec.native.execute(pack, tuple(range(len(spec.operands))), stream_int, scale, (), False)
