# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Plan-time pointer host for the SM120 8-warp FP16/BF16 wide backward chain."""

from typing import Optional

import cutlass
import cutlass.cute as cute
import torch
from cuda.bindings import driver

from cudnn.frost.compiled_cache import compile_cached
from .kernel import bwd_wide_8warp_kernel, delta_half_kernel


def workspace_regions(api):
    """Return ``(regions, bytes)`` for the single FP32 delta scratch buffer."""
    b, h, sq = api.batch_size, api.h_q, api.s_q_max
    shape = (b, h, sq)
    strides = (h * sq, sq, 1)
    size_bytes = ((b * h * sq * 4 + 127) // 128) * 128
    return ((0, shape, strides),), size_bytes


@cute.jit
def _view(ptr: Optional[cute.Pointer], geometry: cutlass.Constexpr):
    if cutlass.const_expr(ptr is None):
        return None
    shape, strides = geometry
    return cute.make_tensor(
        ptr,
        cute.make_layout(shape, stride=tuple(cutlass.Int64(st) if i < len(strides) - 1 else st for i, st in enumerate(strides))),
    )


@cute.jit
def _scratch(workspace: cute.Pointer, region: cutlass.Constexpr, dtype: cutlass.Constexpr):
    offset, shape, strides = region
    ptr = cute.make_ptr(dtype, (workspace + offset).toint(), cute.AddressSpace.gmem, assumed_align=16)
    return cute.make_tensor(ptr, cute.make_layout(shape, stride=strides))


@cute.jit
def host(
    t_q: cutlass.Int64,
    t_kv: cutlass.Int64,
    max_sq: cutlass.Int64,
    max_skv: cutlass.Int64,
    q_ptr: cute.Pointer,
    k_ptr: cute.Pointer,
    v_ptr: cute.Pointer,
    o_ptr: cute.Pointer,
    do_ptr: cute.Pointer,
    stats_ptr: cute.Pointer,
    dq_ptr: cute.Pointer,
    dk_ptr: cute.Pointer,
    dv_ptr: cute.Pointer,
    seq_q_ptr: Optional[cute.Pointer],
    seq_kv_ptr: Optional[cute.Pointer],
    sink_ptr: Optional[cute.Pointer],
    dsink_ptr: Optional[cute.Pointer],
    bias_ptr: Optional[cute.Pointer],
    dbias_ptr: Optional[cute.Pointer],
    ro_q_ptr: Optional[cute.Pointer],
    ro_k_ptr: Optional[cute.Pointer],
    ro_v_ptr: Optional[cute.Pointer],
    ro_o_ptr: Optional[cute.Pointer],
    ro_do_ptr: Optional[cute.Pointer],
    ro_dq_ptr: Optional[cute.Pointer],
    ro_dk_ptr: Optional[cute.Pointer],
    ro_dv_ptr: Optional[cute.Pointer],
    ro_stats_ptr: Optional[cute.Pointer],
    workspace: cute.Pointer,
    scale_log2: cutlass.Float32,
    scale: cutlass.Float32,
    length_form: cutlass.Int32,
    geometry: cutlass.Constexpr,
    delta_region: cutlass.Constexpr,
    dtype: cutlass.Constexpr,
    d_qk: cutlass.Constexpr[int],
    d_v: cutlass.Constexpr[int],
    causal: cutlass.Constexpr[bool],
    bottom_right: cutlass.Constexpr[bool],
    has_swa: cutlass.Constexpr[bool],
    swa_window: cutlass.Constexpr[int],
    right_bound: cutlass.Constexpr[int],
    stream: driver.CUstream,
):
    q = _view(q_ptr, geometry[0])
    k = _view(k_ptr, geometry[1])
    v = _view(v_ptr, geometry[2])
    o = _view(o_ptr, geometry[3])
    do = _view(do_ptr, geometry[4])
    stats = _view(stats_ptr, geometry[5])
    dq = _view(dq_ptr, geometry[6])
    dk = _view(dk_ptr, geometry[7])
    dv = _view(dv_ptr, geometry[8])
    seq_q = _view(seq_q_ptr, geometry[9])
    seq_kv = _view(seq_kv_ptr, geometry[10])
    delta = _scratch(workspace, delta_region, cutlass.Float32)

    b = q.shape[0]
    sq = q.shape[1]
    skv = k.shape[1]
    hq = q.shape[2]
    hk = k.shape[2]

    delta_half_kernel(o, do, delta, seq_q, d_v).launch(grid=(sq, hq, b), block=(128, 1, 1), stream=stream)
    bwd_wide_8warp_kernel(
        q,
        k,
        v,
        do,
        stats,
        delta,
        dk,
        dv,
        seq_q,
        seq_kv,
        scale,
        scale_log2,
        causal,
        bottom_right,
        has_swa,
        swa_window,
        right_bound,
        False,
        d_qk,
        d_v,
        dtype,
    ).launch(grid=((skv + 31) // 32, hk, b), block=(256, 1, 1), stream=stream)
    bwd_wide_8warp_kernel(
        q,
        k,
        v,
        do,
        stats,
        delta,
        dq,
        dv,
        seq_q,
        seq_kv,
        scale,
        scale_log2,
        causal,
        bottom_right,
        has_swa,
        swa_window,
        right_bound,
        True,
        d_qk,
        d_v,
        dtype,
    ).launch(grid=((sq + 31) // 32, hq, b), block=(256, 1, 1), stream=stream)


def compile_host(api, geometry, _d64_module, cache_key):
    dtype = cutlass.BFloat16 if api.dtype == torch.bfloat16 else cutlass.Float16
    regions, workspace_bytes = workspace_regions(api)
    d_qk = int(api.q_desc.shape[-1])
    d_v = int(api.v_desc.shape[-1])
    has_swa = bool(api.swa_window_runtime > 0 or (api.window_size_left is not None and api.window_size_left >= 0))
    swa_window = int(api.swa_window_runtime)
    right_bound = int(api.right_bound_runtime)
    types = [dtype] * 5 + [cutlass.Float32] + [dtype] * 3 + [cutlass.Int32] * 2 + [cutlass.Float32] * 2 + [dtype] * 2
    args = [
        cute.runtime.make_ptr(t, 16, cute.AddressSpace.gmem, assumed_align=16 if i < 5 or 6 <= i < 9 else 4) if g is not None else None
        for i, (t, g) in enumerate(zip(types, geometry))
    ]
    args += [None] * 9
    artifact = compile_cached(
        host,
        cutlass.Int64(0),
        cutlass.Int64(0),
        cutlass.Int64(0),
        cutlass.Int64(0),
        *args,
        cute.runtime.make_ptr(cutlass.Uint8, 16, cute.AddressSpace.gmem, assumed_align=16),
        cutlass.Float32(0),
        cutlass.Float32(0),
        cutlass.Int32(0),
        geometry,
        regions[0],
        dtype,
        d_qk,
        d_v,
        bool(api.is_causal),
        bool(api.causal_bottom_right),
        has_swa,
        swa_window,
        right_bound,
        driver.CUstream(0),
        options="--enable-tvm-ffi",
        cache_key=cache_key,
        symbol="frost_sdpa_bwd_sm120_d512",
    )
    return artifact, workspace_bytes
