# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT
"""One pointer entry for the Hopper dense d64 / d128 / d192x128 backward chain: delta with the scratch reset, the key-owner
kernel, the dQ cast."""

import threading
from pathlib import Path

import cutlass
import cutlass.cute as cute
from cuda.bindings import driver

from cudnn.frost.compiled_cache import compile_cached
from cudnn.frost.template_loader import load_template
from cudnn.sdpa.bwd.d128_contract import ABI_VERSION, relay_halves
from cudnn.sdpa.bwd.kernels.sm100._d128_chain import cast_dq_host, delta_zero_turns_host

# (D, ratio) for a square head, (D_QK, D_V, ratio) for the 192 x 128 pair, as the kernel template takes them.
_TEMPLATE = tuple(int(p) for p in globals().get("FROST_TEMPLATE_PARAMS", (128, 1)))
_BIND_LOCK = threading.Lock()
bprop_host = None


def _bind():
    """Bind the kernel of this head dimension and head ratio on the first compile; it never changes afterwards."""
    global bprop_host
    with _BIND_LOCK:
        if bprop_host is None:
            module = load_template(str(Path(__file__).with_name("bprop_f16.py")), _TEMPLATE, tag=_tag(_TEMPLATE))
            bprop_host = module.bprop_host


@cute.jit
def _view(ptr: cute.Pointer, geometry: cutlass.Constexpr):
    return cute.make_tensor(ptr, cute.make_layout(geometry[0], stride=geometry[1]))


@cute.jit
def _scratch(payload: cutlass.Int64, region: cutlass.Constexpr, dtype: cutlass.Constexpr):
    offset, shape, strides = region
    pointer = cute.make_ptr(dtype, payload + cutlass.Int64(offset), cute.AddressSpace.gmem, assumed_align=256)
    return _view(pointer, (shape, strides))


@cute.jit
def host(
    q_ptr: cute.Pointer,
    k_ptr: cute.Pointer,
    v_ptr: cute.Pointer,
    o_ptr: cute.Pointer,
    do_ptr: cute.Pointer,
    lse_ptr: cute.Pointer,
    dq_ptr: cute.Pointer,
    dk_ptr: cute.Pointer,
    dv_ptr: cute.Pointer,
    workspace: cutlass.Int64,
    scale: cutlass.Float32,
    geometry: cutlass.Constexpr,
    regions: cutlass.Constexpr,
    diagonal_offset: cutlass.Constexpr,
    ordered: cutlass.Constexpr,
    stream: driver.CUstream,
):
    q = _view(q_ptr, geometry[0])
    k = _view(k_ptr, geometry[1])
    v = _view(v_ptr, geometry[2])
    o = _view(o_ptr, geometry[3])
    do = _view(do_ptr, geometry[4])
    lse = _view(lse_ptr, geometry[5])
    dq = _view(dq_ptr, geometry[6])
    dk = _view(dk_ptr, geometry[7])
    dv = _view(dv_ptr, geometry[8])
    payload = (workspace + cutlass.Int64(255)) & cutlass.Int64(-256)
    dq_accum = _scratch(payload, regions[0], cutlass.Float32)
    delta = _scratch(payload, regions[1], cutlass.Float32)
    turns = _scratch(payload, regions[2], cutlass.Int32)
    # key tile 0 reaches every query row unless the causal diagonal starts left of the top-left corner
    store_first = diagonal_offset is None or diagonal_offset >= 0
    delta_zero_turns_host(o, do, delta, dq_accum, turns, stream, relay_halves(_TEMPLATE[0]), not store_first)
    bprop_host(q, k, v, do, lse, delta, dq_accum, turns, dk, dv, scale, diagonal_offset, ordered, stream, store_first)
    cast_dq_host(dq_accum, dq, q.element_type, stream)


def _template(head_dim, head_dim_v, ratio):
    return (head_dim, ratio) if head_dim == head_dim_v else (head_dim, head_dim_v, ratio)


def _tag(template):
    dims = f"d{template[0]}" if len(template) == 2 else f"d{template[0]}x{template[1]}"
    return f"sdpa_bwd_sm90_{dims}_g{template[-1]}"


def compile_host(geometry, regions, dtype, diagonal_offset, ratio=1, ordered=True):
    """Compile from declarations only; addresses and scale remain runtime slots."""
    template = _template(geometry[0][0][3], geometry[2][0][3], int(ratio))
    if template != _TEMPLATE:
        module = load_template(__file__, template, tag=_tag(template) + "_host")
        return module.compile_host(geometry, regions, dtype, diagonal_offset, ratio, ordered)
    _bind()
    types = [dtype] * 5 + [cutlass.Float32] + [dtype] * 3
    args = [cute.runtime.make_ptr(t, 16, cute.AddressSpace.gmem, assumed_align=4 if i == 5 else 16) for i, t in enumerate(types)]
    return compile_cached(
        host,
        *args,
        cutlass.Int64(0),
        cutlass.Float32(1),
        geometry,
        regions,
        diagonal_offset,
        bool(ordered),
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=False),
        options="--enable-tvm-ffi --gpu-arch sm_90a",
        cache_key=repr(("sdpa_bwd_sm90_relay", ABI_VERSION, geometry, regions, str(dtype), diagonal_offset, bool(ordered)) + _TEMPLATE),
        symbol="frost_sdpa_bwd_sm90_prepared",
    )
