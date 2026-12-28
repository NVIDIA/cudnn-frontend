# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""One native binder for the standalone SM80 packed host ABI."""

from functools import lru_cache
from types import SimpleNamespace


@lru_cache(maxsize=128)
def build_launch(module, device_index, h, h_kv, n_seq, swa_window, prefix_dtypes, sink_dtype, dimensions=None):
    """Cache only the artifact and immutable host contract, never caller storage."""
    from cudnn import _pybind_module
    from cudnn.frost.compiled_cache import memo_device
    from .kernels.sm80.prepared_host import compile_thd_host

    artifact, fn = compile_thd_host(module, h, h_kv, n_seq, swa_window, prefix_dtypes, sink_dtype, dimensions=dimensions, device_key=memo_device())
    params = module.PARAMS
    spec = SimpleNamespace(
        artifact=artifact,
        fn=fn,
        device_index=device_index,
        heads=(h, h_kv),
        dimensions=(params.d_qk, params.d_v) if dimensions is None else tuple(dimensions),
        n_seq=n_seq,
        dtype="bfloat16" if params.io_bf16 else "float16",
        prefix_dtypes=tuple(t.removeprefix("torch.") for t in prefix_dtypes),
        sink_dtype=sink_dtype.removeprefix("torch."),
        has_sink=params.has_sink,
    )
    return _pybind_module._SdpaSm80ThdBinder(spec)


def execute(launch, buffers, max_s_q, scale, right_bound, stream):
    """Observe the current carriers once and invoke the sole native host binder."""
    from cudnn import _pybind_module
    from .prepared import _set_native_fact, facts_of_tensor

    pack, unread = _pybind_module._read_buffer_sequence(buffers)
    for index in unread:
        _set_native_fact(pack, index, facts_of_tensor(buffers[index]))
    launch.execute(pack, max_s_q, scale, right_bound, stream)


_GRAPH_ROLES = ("q", "k", "v", "o", "stats", "q_lens", "kv_lens", "sink", "block_table", "block_table_v") + tuple(
    "ragged_" + n for n in ("q", "k", "v", "o", "stats")
)


def _span(shape, strides) -> int:
    return 1 + sum((int(n) - 1) * int(st) for n, st in zip(shape, strides))


def graph_launch(api, binding, facts, *, lens, origins, logical_scale):
    """The graph's native THD lane for a compiled SM80 adapter, or None to keep the adapter's Python path.

    ``lens`` is the (Q, KV) length tensors the plan forwards, ``origins`` the five ragged-offset tensors (None where
    the plan forwards none), ``logical_scale`` the static attn_scale. Every per-call refusal of ``_execute_thd`` is
    either a fixed fact of the declarations checked here or a storage check of the native binder."""
    import torch

    from cudnn import _pybind_module
    from cudnn.api_base import ws_align
    from cudnn.frost.tile_dsl.thd import THD_META_WORDS

    from . import config_sm80
    from .api_dsl import _LOG2E

    if not hasattr(_pybind_module, "_SdpaSm80GraphThdBinder") or api._thd_launch is None or not api.thd:
        return None
    if facts.dynamic_scale or getattr(api, "_sm80_kv_fp8", False) or getattr(api, "thd_decode_leg", False) or api.has_sink != facts.has_sink:
        return None
    if config_sm80.score_sign(logical_scale) != api._params.score_sign:
        return None
    sink_stride = 1
    if api.has_sink:
        sink_stride = getattr(api, "_sm80_sink_stride", None)
        if sink_stride is None or sink_stride < 0:
            return None
    h, b = int(api.h_q), int(api.batch_size)
    name = lambda dtype: str(dtype).removeprefix("torch.")  # noqa: E731
    half = name(api.q_desc.dtype)

    def role(nm, dtype, alignment, required=0, exact=False, capacity=None):
        return SimpleNamespace(name=nm, dtype=dtype, alignment=alignment, required=int(required), exact=exact, capacity=capacity)

    def packed(desc):
        shape, stride = desc.shape, desc.stride
        return role(desc.name, half, 16, capacity=((int(shape[1]) - 1) * int(stride[1]) + int(shape[3]), int(stride[2])))

    def ir_span(t):
        return _span(t.get_dim(), t.get_stride())

    lse = None
    lse_role = None
    if api.lse_desc is not None:
        if not api._thd_lse_raw_storage:
            return None
        hs, ts = (int(x) for x in api.lse_desc.stride[1:3])
        if api._thd_lse_token_major:
            if (ts, hs) != (h, 1):
                return None
            lse = (hs, ts, 1, h)
        else:
            if ts != 1:
                return None
            lse = (hs, ts, int(api._thd_lse_head_stride), 1)
        lse_role = role("Stats", "float32", 4)
    t_q_bound = int(api._t_q_cap)
    if api.max_total_seq_len_q is not None:
        t_q_bound = min(t_q_bound, int(api.max_total_seq_len_q))
    elif api.lse_desc is not None and not api._thd_lse_token_major:
        t_q_bound = min(t_q_bound, int(api._thd_lse_head_stride))
    t_kv_bound = int(api._t_kv_cap)
    if not api.paged and api.max_total_seq_len_kv is not None:
        t_kv_bound = min(t_kv_bound, int(api.max_total_seq_len_kv))
    roles = [packed(api.q_desc), None, None, packed(api.o_desc), lse_role]
    if api.paged:
        roles[1] = role(api.k_desc.name, half, 16, ir_span(binding.k))
        roles[2] = role(api.v_desc.name, half, 16, ir_span(binding.v))
    else:
        roles[1], roles[2] = packed(api.k_desc), packed(api.v_desc)
    for t, cumulative in zip(lens, (api.cu_seq_q_lens, api.cu_seq_kv_lens)):
        roles.append(None if t is None else role("cu_seq_len" if cumulative else "seq_lens", "int32", 4, b + 1 if cumulative else b, exact=True))
    roles.append(role("sinks", "float32", 4, 1 + (h - 1) * sink_stride) if api.has_sink else None)
    for nm, t in (("block_table", binding.paged_k_table), ("block_table_v", binding.paged_v_table)):
        roles.append(role(nm, "int32", 4, ir_span(t)) if api.paged else None)
    for desc, t in zip(api._sm80_origin_descs, origins):
        if (desc is None) != (t is None):
            return None
        roles.append(
            None if desc is None else role(desc.name, name(desc.dtype), torch.empty(0, dtype=desc.dtype).element_size(), _span(desc.shape, desc.stride))
        )
    scale = config_sm80.kernel_scale(logical_scale)
    spec = SimpleNamespace(
        name="sdpa_fwd_sm80_thd",
        device_index=int(api.q_desc.device.index or 0),
        fn=api._thd_launch,
        artifact=api._compiled_kernel,
        roles=tuple(roles),
        paged=bool(api.paged),
        h=h,
        t_q_bound=t_q_bound,
        t_kv_bound=t_kv_bound,
        s_q_max=int(api.s_q_max),
        cu_q_offset=4 * b,
        cu_kv_offset=4 * (2 * b + 1),
        partials_offset=ws_align(THD_META_WORDS(b) * 4) if api.split_kv > 1 else -1,
        strides=tuple(int(d.stride[i]) for d in (api.q_desc, api.k_desc, api.v_desc) for i in (2, 1)),
        scale_log2=scale * _LOG2E,
        inv_scale=1.0 / scale,
        right_bound=int(api.right_bound_runtime),
        sink_stride=int(sink_stride),
        lse=lse,
        workspace_bytes=int(api.scratch_workspace_bytes()),
    )
    tensors = (binding.q, binding.k, binding.v, binding.o, binding.stats if api.lse_desc is not None else None, *lens)
    tensors += (binding.sink_token if api.has_sink else None,)
    tensors += (binding.paged_k_table, binding.paged_v_table) if api.paged else (None, None)
    tensors += tuple(origins)
    spec.native = _pybind_module._SdpaSm80GraphThdBinder(spec)
    return PreparedSm80ThdLaunch(spec, tuple(None if t is None else t.get_uid() for t in tensors))


class PreparedSm80ThdLaunch:
    """The graph plan's SM80 THD launch over the normalized VariantPack: one native bind and one positional call."""

    reads_runtime_scale = False

    def __init__(self, spec, uids):
        self.spec = spec
        self._uids = uids
        self._native_indices = None

    def _prepare_indices(self, index_of):
        self._native_indices = [-1 if uid is None else index_of(uid) for uid in self._uids]

    def execute(self, pack, workspace_ptr, stream, stream_int):
        if pack.overridden:
            raise ValueError(f"{self.spec.name}: this plan does not support execute-time shape or stride overrides")
        if self._native_indices is None:
            self._prepare_indices(pack.index_of)
        self.spec.native.execute(pack.native, self._native_indices, int(workspace_ptr), int(stream_int))
