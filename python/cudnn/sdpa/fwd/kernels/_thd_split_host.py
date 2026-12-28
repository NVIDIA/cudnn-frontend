# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT
"""Shared prepared packed split host for half-precision attention kernels."""

from typing import Optional, Tuple

import cutlass
import cutlass.cute as cute
from cuda.bindings import driver as _cuda_driver

from cudnn.frost.compiled_cache import compile_cached as _compile_cached
from cudnn.sdpa.fwd.kernels.sm100.split_combine import _host_ptr_packed


@cute.jit
def _combine(
    o_partial_ptr,
    lse_partial_ptr,
    o_ptr,
    lse_ptr,
    shape,
    n_splits,
    o_strides,
    stats_strides,
    total_ptr,
    stats_log2: cutlass.Constexpr,
    stream,
    sinks_ptr,
    cu_q_ptr,
    origin_ptrs,
    origin_specs: cutlass.Constexpr,
    n_batch,
    prefetch_group: cutlass.Constexpr[int],
    split_count_ptr=None,
):
    """The final packed combine at one lean prefetch group (-1: the device count picks it; None: the launch count does).

    A launch count takes the group a compile-time count would: any group covering the count reduces in the same order,
    and counts above 16 take the parallel route either way.
    """
    if cutlass.const_expr(prefetch_group is None):
        a = (o_partial_ptr, lse_partial_ptr, o_ptr, lse_ptr, shape, n_splits, o_strides, stats_strides, total_ptr, stats_log2, stream, sinks_ptr)
        b = (cu_q_ptr, origin_ptrs, origin_specs, n_batch)
        if n_splits <= cutlass.Int32(2):
            _combine(*a, *b, 2)
        elif n_splits <= cutlass.Int32(4):
            _combine(*a, *b, 4)
        elif n_splits <= cutlass.Int32(8):
            _combine(*a, *b, 8)
        else:
            _combine(*a, *b, 16)
        return
    _host_ptr_packed(
        o_partial_ptr,
        lse_partial_ptr,
        o_ptr,
        lse_ptr,
        shape,
        n_splits,
        o_strides,
        stats_strides,
        total_ptr,
        stats_log2,
        stream,
        sinks_ptr=sinks_ptr,
        prefetch_group=prefetch_group,
        cu_q_ptr=cu_q_ptr,
        origin_ptrs=origin_ptrs,
        origin_specs=origin_specs,
        n_batch=n_batch,
        split_count_ptr=split_count_ptr,
    )


@cute.jit
def host_independent_kv(
    q_ptr: cute.Pointer,
    k_ptr: cute.Pointer,
    v_ptr: cute.Pointer,
    o_ptr: cute.Pointer,
    lse_ptr: Optional[cute.Pointer],
    sinks_ptr: cute.Pointer,
    meta_ptr: cute.Pointer,
    o_desc_ptr: cute.Pointer,
    problem_size: Tuple[int, int, int, int, int, int],
    q_strides: Tuple[cutlass.Int64, cutlass.Int64, cutlass.Int64],
    k_strides: Tuple[cutlass.Int64, cutlass.Int64, cutlass.Int64],
    v_strides: Tuple[cutlass.Int64, cutlass.Int64, cutlass.Int64],
    o_strides: Tuple[cutlass.Int64, cutlass.Int64, cutlass.Int64],
    lse_ext: cutlass.Int64,
    scale_softmax_log2: cutlass.Float32,
    n_thd_units: cutlass.Int32,
    thd_q_lens_ptr: cute.Pointer,
    thd_kv_lens_ptr: cute.Pointer,
    thd_lens_form: cutlass.Int32,
    o_partial_ptr: cute.Pointer,
    lse_partial_ptr: cute.Pointer,
    partial_o_strides: Tuple[cutlass.Int64, cutlass.Int64, cutlass.Int64],
    lse_kind: cutlass.Constexpr[str],
    block_table_ptr: Optional[cute.Pointer],
    block_table_v_ptr: Optional[cute.Pointer],
    table_strides: Tuple[cutlass.Int64, cutlass.Int64],
    n_pages: cutlass.Int32,
    paged_hnd: cutlass.Constexpr[bool],
    kernel_host: cutlass.Constexpr,
    config: cutlass.Constexpr,
    ragged_q_slots: cutlass.Constexpr[bool],
    gate_slots: cutlass.Constexpr[bool] = False,
    thd_origin_ptrs=None,
    thd_origin_specs: cutlass.Constexpr = None,
    paged_v_hnd: cutlass.Constexpr = None,
    table_v_strides: Optional[Tuple[cutlass.Int64, cutlass.Int64]] = None,
    o_scale: Optional[cutlass.Float32] = None,
    n_splits: cutlass.Int32 = None,
    split_rows: cutlass.Int32 = None,
    split_sm_count: cutlass.Int32 = None,
    sf_k_ptr: Optional[cute.Pointer] = None,
    sf_v_ptr: Optional[cute.Pointer] = None,
    sf_k_strides: Optional[Tuple[cutlass.Int64, cutlass.Int64, cutlass.Int64]] = None,
    sf_v_strides: Optional[Tuple[cutlass.Int64, cutlass.Int64, cutlass.Int64]] = None,
    attn_scale_ptr: Optional[cute.Pointer] = None,
    stream: _cuda_driver.CUstream = None,
) -> None:
    """One prepared host owns setup, split attention and final packed combine.

    The caller reserves bounded partial storage once. The native binder supplies
    compact partial-O strides: deriving TMA strides in this nested host fails
    the DSL 4.7.0 lowering. The live prefix total stays on the device and bounds
    the combine. Partial Stats always use natural logs.
    """
    d_qk, d_v, splits, stats_log2, has_sink = config
    # A config count of None: the kernel takes the split count at launch (n_splits); 0: n_splits 0 lets the kernel choose it.
    runtime_splits = splits is None or splits == 0
    device_splits = splits == 0
    b, qh, _kh, tq, _tkv, _ = problem_size
    tokens, heads = cutlass.Int64(tq), cutlass.Int64(qh)
    args = (
        q_ptr,
        k_ptr,
        v_ptr,
        o_partial_ptr,
        lse_partial_ptr,
        sinks_ptr,
        meta_ptr,
        o_desc_ptr,
        problem_size,
        q_strides,
        k_strides,
        v_strides,
        partial_o_strides,
        (heads * tokens, tokens, cutlass.Int64(1)),
        cutlass.Int32(tq),
        scale_softmax_log2,
        n_thd_units,
        cutlass.Int64(0),
        thd_q_lens_ptr,
        thd_kv_lens_ptr,
        thd_lens_form,
        o_partial_ptr,
        block_table_ptr,
        block_table_v_ptr,
        table_strides,
        n_pages,
    )
    if cutlass.const_expr(ragged_q_slots):
        args += (cutlass.Int64(0), cutlass.Int64(1))
    args += (d_qk, d_v, "dense", paged_hnd)
    if cutlass.const_expr(ragged_q_slots):
        args += (False,)
    if cutlass.const_expr(gate_slots):
        # The d256 half body's epilogue-gate slots (gate_ptr, gate_strides): required runtime slots of its host ABI, never bound on
        # the split path (the fp32 partials bypass the gated epilogue) -- the no-gate pair, as the prepared binders fill it.
        args += (None, (cutlass.Int64(0),) * 3)
    if cutlass.const_expr(paged_v_hnd is not None):
        # Single-Q and native D576 accept independently laid-out K and V pools and tables.
        args += (paged_v_hnd, table_v_strides)
    # `stream` BY KEYWORD: the kernel host's `stream` is its last, defaulted slot; the keyword keeps it there whatever a host appends
    # ahead of it.
    # FP8 K/V's descale_v scales every split's partial O; the combine weighs the partials linearly.
    scale_kw = {"o_scale": o_scale} if cutlass.const_expr(o_scale is not None) else {}
    if cutlass.const_expr(sf_k_ptr is not None):
        # K/V side scales (NVFP4 block scales, per-key FP32 scales): every split reads its keys' scales.
        scale_kw.update(sf_k_ptr=sf_k_ptr, sf_v_ptr=sf_v_ptr, sf_k_strides=sf_k_strides, sf_v_strides=sf_v_strides)
    if cutlass.const_expr(attn_scale_ptr is not None):
        # A device FP32 attn_scale: every split reads it; the partials and their combine are scale-free.
        scale_kw.update(attn_scale_ptr=attn_scale_ptr)
    count = {}
    if cutlass.const_expr(runtime_splits):
        count = {"n_splits": n_splits}
    if cutlass.const_expr(device_splits):
        # n_splits 0: the kernel chooses the count within split_rows tokens and writes it after the partial Stats.
        count_ptr = lse_partial_ptr + cutlass.Int64(split_rows) * cutlass.Int64(qh)
        count.update(split_rows=split_rows, split_sm_count=split_sm_count, split_pitch=cutlass.Int32(tq), split_count_ptr=count_ptr)
    if cutlass.const_expr(thd_origin_ptrs is not None):
        kernel_host(*args, thd_origin_ptrs=thd_origin_ptrs, thd_origin_specs=thd_origin_specs, **scale_kw, **count, stream=stream)
    else:
        kernel_host(*args, **scale_kw, **count, stream=stream)
    final_stats_strides = (
        (cutlass.Int64(0), cutlass.Int64(lse_ext), cutlass.Int64(1)) if cutlass.const_expr(lse_kind == "head") else (cutlass.Int64(0), cutlass.Int64(1), heads)
    )
    combine = (
        o_partial_ptr,
        lse_partial_ptr,
        o_ptr,
        lse_ptr,
        (1, qh, tq, d_v),
        n_splits if cutlass.const_expr(runtime_splits) else cutlass.Int32(splits),
        (cutlass.Int64(0), o_strides[1], o_strides[2], cutlass.Int64(1)),
        final_stats_strides,
        meta_ptr + cutlass.Int64(2) * cutlass.Int64(b),
        stats_log2,
        stream,
        sinks_ptr if cutlass.const_expr(has_sink) else None,
        meta_ptr + cutlass.Int64(b) if cutlass.const_expr(thd_origin_ptrs is not None) else None,
        thd_origin_ptrs,
        thd_origin_specs,
        cutlass.Int32(b),
    )
    if cutlass.const_expr(device_splits):
        # One reducer serves the entire device-split plan. Pass the launch count through.
        # A nonpositive count asks the reducer to read the count published by attention.
        _combine(*combine, -1, count_ptr)
    elif cutlass.const_expr(runtime_splits):
        _combine(*combine, None)
    else:
        _combine(*combine, 2 if splits <= 2 else 4 if splits <= 4 else 8 if splits <= 8 else 16 if splits <= 16 else 0)


@cute.jit
def host(
    q_ptr: cute.Pointer,
    k_ptr: cute.Pointer,
    v_ptr: cute.Pointer,
    o_ptr: cute.Pointer,
    lse_ptr: Optional[cute.Pointer],
    sinks_ptr: cute.Pointer,
    meta_ptr: cute.Pointer,
    o_desc_ptr: cute.Pointer,
    problem_size: Tuple[int, int, int, int, int, int],
    q_strides: Tuple[cutlass.Int64, cutlass.Int64, cutlass.Int64],
    k_strides: Tuple[cutlass.Int64, cutlass.Int64, cutlass.Int64],
    v_strides: Tuple[cutlass.Int64, cutlass.Int64, cutlass.Int64],
    o_strides: Tuple[cutlass.Int64, cutlass.Int64, cutlass.Int64],
    lse_ext: cutlass.Int64,
    scale_softmax_log2: cutlass.Float32,
    n_thd_units: cutlass.Int32,
    thd_q_lens_ptr: cute.Pointer,
    thd_kv_lens_ptr: cute.Pointer,
    thd_lens_form: cutlass.Int32,
    o_partial_ptr: cute.Pointer,
    lse_partial_ptr: cute.Pointer,
    partial_o_strides: Tuple[cutlass.Int64, cutlass.Int64, cutlass.Int64],
    lse_kind: cutlass.Constexpr[str],
    block_table_ptr: Optional[cute.Pointer],
    block_table_v_ptr: Optional[cute.Pointer],
    table_strides: Tuple[cutlass.Int64, cutlass.Int64],
    n_pages: cutlass.Int32,
    paged_hnd: cutlass.Constexpr[bool],
    kernel_host: cutlass.Constexpr,
    config: cutlass.Constexpr,
    ragged_q_slots: cutlass.Constexpr[bool],
    gate_slots: cutlass.Constexpr[bool] = False,
    thd_origin_ptrs=None,
    thd_origin_specs: cutlass.Constexpr = None,
    o_scale: Optional[cutlass.Float32] = None,
    n_splits: cutlass.Int32 = None,
    split_rows: cutlass.Int32 = None,
    split_sm_count: cutlass.Int32 = None,
    sf_k_ptr: Optional[cute.Pointer] = None,
    sf_v_ptr: Optional[cute.Pointer] = None,
    sf_k_strides: Optional[Tuple[cutlass.Int64, cutlass.Int64, cutlass.Int64]] = None,
    sf_v_strides: Optional[Tuple[cutlass.Int64, cutlass.Int64, cutlass.Int64]] = None,
    stream: _cuda_driver.CUstream = None,
) -> None:
    """Retain the existing packed-split host ABI for shared-table kernels."""
    host_independent_kv(
        q_ptr,
        k_ptr,
        v_ptr,
        o_ptr,
        lse_ptr,
        sinks_ptr,
        meta_ptr,
        o_desc_ptr,
        problem_size,
        q_strides,
        k_strides,
        v_strides,
        o_strides,
        lse_ext,
        scale_softmax_log2,
        n_thd_units,
        thd_q_lens_ptr,
        thd_kv_lens_ptr,
        thd_lens_form,
        o_partial_ptr,
        lse_partial_ptr,
        partial_o_strides,
        lse_kind,
        block_table_ptr,
        block_table_v_ptr,
        table_strides,
        n_pages,
        paged_hnd,
        kernel_host,
        config,
        ragged_q_slots,
        gate_slots,
        thd_origin_ptrs,
        thd_origin_specs,
        o_scale=o_scale,
        n_splits=n_splits,
        split_rows=split_rows,
        split_sm_count=split_sm_count,
        sf_k_ptr=sf_k_ptr,
        sf_v_ptr=sf_v_ptr,
        sf_k_strides=sf_k_strides,
        sf_v_strides=sf_v_strides,
        stream=stream,
    )


def compile_host(
    kernel_host,
    cfg,
    storage_dtype,
    cache_key,
    *,
    has_lse,
    lse_kind,
    paged_hnd,
    ragged_q_slots,
    has_sink=False,
    gate_slots=False,
    thd_origin_specs=None,
    paged_v_hnd=None,
    kv_dtype=None,
    o_scale=False,
    runtime_split=False,
    device_split=False,
    side_scales=None,
    device_scale=False,
):
    """Specialize one common pointer host; extents and strides stay dynamic. ``o_scale``: the kernel host takes FP8 K/V's
    descale_v, bound per call. ``side_scales``: ``(dtype, align)`` of the K/V side-scale pointers the kernel host takes
    (NVFP4 block scales, per-key FP32 scales), bound per call; None: no side scales. ``device_scale``: the kernel host takes a
    device FP32 attn_scale (``attn_scale_ptr``), bound per call; independent-K/V hosts only."""
    if device_scale and paged_v_hnd is None:
        raise ValueError("device_scale: the packed split host takes attn_scale_ptr with independent K/V layouts only")
    if lse_kind not in ("head", "token"):
        raise ValueError("prepared packed split Stats must be head- or token-major")

    def P(dtype, align=16):
        return cute.runtime.make_ptr(dtype, 16, cute.AddressSpace.gmem, assumed_align=align)

    i32, strides = cutlass.Int32(0), (cutlass.Int64(0),) * 3
    return _compile_cached(
        host if paged_v_hnd is None else host_independent_kv,
        P(storage_dtype),
        P(storage_dtype if kv_dtype is None else kv_dtype),
        P(storage_dtype if kv_dtype is None else kv_dtype),
        P(storage_dtype),
        P(cutlass.Float32, 4) if has_lse else None,
        P(cutlass.Float32),
        P(cutlass.Int32),
        P(cutlass.Int64),
        (0, 0, 0, 0, 0, 0),
        strides,
        strides,
        strides,
        strides,
        cutlass.Int64(0),
        cutlass.Float32(0),
        i32,
        P(cutlass.Int32, 4),
        P(cutlass.Int32, 4),
        i32,
        P(cutlass.Float32),
        P(cutlass.Float32, 4),
        strides,
        lse_kind,
        P(cutlass.Int32, 4) if cfg.PAGED_KV else None,
        P(cutlass.Int32, 4) if cfg.PAGED_KV else None,
        (cutlass.Int64(0), cutlass.Int64(0)),
        i32,
        paged_hnd,
        kernel_host,
        (cfg.TILE_K, cfg.TILE_O, 0 if device_split else None if runtime_split else cfg.SPLIT_KV, bool(cfg.STATS_LOG2), bool(has_sink)),
        ragged_q_slots,
        gate_slots,
        thd_origin_ptrs=(
            tuple(P(cutlass.Int64 if spec[3] == 64 else cutlass.Int32, 8 if spec[3] == 64 else 4) if spec is not None else None for spec in thd_origin_specs)
            if thd_origin_specs is not None
            else None
        ),
        thd_origin_specs=thd_origin_specs,
        **({"paged_v_hnd": paged_v_hnd, "table_v_strides": (cutlass.Int64(0), cutlass.Int64(0)) if cfg.PAGED_KV else None} if paged_v_hnd is not None else {}),
        o_scale=cutlass.Float32(1.0) if o_scale else None,
        n_splits=cutlass.Int32(0),
        split_rows=cutlass.Int32(0),
        split_sm_count=cutlass.Int32(0),
        sf_k_ptr=P(*side_scales) if side_scales is not None else None,
        sf_v_ptr=P(*side_scales) if side_scales is not None else None,
        sf_k_strides=strides if side_scales is not None else None,
        sf_v_strides=strides if side_scales is not None else None,
        **({"attn_scale_ptr": P(cutlass.Float32, 4)} if device_scale else {}),
        stream=cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=False),
        options="--enable-tvm-ffi",
        cache_key=cache_key,
        # Template params in the key carry every device fact this kernel uses; SM count and L2 are not baked.
        portable=True,
        symbol="frost_sdpa_fwd_thd_split",
    )
