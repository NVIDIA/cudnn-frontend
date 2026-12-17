# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The attention-sink gradient as fixed-order launches after a backward row's own chain.

    dSink[h] = -sum over (b, q) of exp(sink[h] - Stats[b, h, q]) * rowsum(dO[b, q, h, :] * O[b, q, h, :])

Rows are numbered by token: dense ``t = b * S + q`` over ``T = B * S``; THD ``t`` runs over the packed lengths, sequence
``b`` owning ``[cu[b], cu[b + 1])``, where a one-warp launch first writes ``cu`` (the prefix of the Q lengths) to the
workspace. Stage 1, grid ``(C, H)`` with ``C = ceil(T / ROWS)``: warp ``w`` of CTA ``(c, h)`` walks
``t = c * ROWS + w, + WARPS, ...`` and stores one FP32 partial at ``(h * C + c) * WARPS + w``. Stage 2, one warp per head,
folds that head's ``C * WARPS`` partials in index order. The partition is a function of plan facts only, so every launch
stores the same bits.

A port's row is ``origin_b + q * stride_s + h * stride_h``: dense ``origin_b = b * stride_b``; THD ``origin_b`` is the
port's bound ragged offset times its multiplier, else ``cu[b] * stride_s``. A row at or past its sequence's length, or
whose Stats is not finite, contributes nothing.
"""

from typing import Optional

import cutlass
import cutlass.cute as cute
from cuda.bindings import driver
from cutlass.experimental import primitives as prims

from cudnn.frost.compiled_cache import compile_cached

ROWS = 64
WARPS = 4
_LOG2E = 1.4426950408889634


def chunk_count(tokens: int) -> int:
    return (max(tokens, 1) + ROWS - 1) // ROWS


def workspace_layout(h: int, tokens: int, b: int, thd: bool):
    """``(partials, prefix_offset, bytes)``: FP32 partials, then (THD) the int32 ``cu[B + 1]`` at a 16-byte offset."""
    partials = h * chunk_count(tokens) * WARPS
    prefix = -(-partials * 4 // 16) * 16
    return partials, prefix, prefix + (-(-(b + 1) * 4 // 16) * 16 if thd else 0)


@cute.jit
def _flat(ptr: Optional[cute.Pointer], n: cutlass.Constexpr[int]):
    if cutlass.const_expr(ptr is None):
        return None
    return cute.make_tensor(ptr, cute.make_layout((n,), stride=(1,)))


@cute.jit
def _shfl(val, offset: cutlass.Constexpr[int], kind: cutlass.Constexpr):
    return prims.shfl_sync(thread_mask=0xFFFFFFFF, val=val, offset=offset, mask_and_clamp=0 if kind == prims.Shfl.UP else 0x1F, kind=kind)


@cute.kernel
def _prefix_kernel(seq_q: cute.Tensor, cu: cute.Tensor, geo: cutlass.Constexpr):
    """``cu[0] = 0``, ``cu[i + 1] = cu[i] + clamp(seq_q[i], 0, S)``: lane ``l`` owns lengths ``[l * per, (l + 1) * per)``."""
    B, _, S = geo[0], geo[1], geo[2]
    per = (B + 31) // 32
    lane, _, _ = cute.arch.thread_idx()
    lo = cutlass.Int32(lane) * per
    hi = cute.math.min(lo + cutlass.Int32(per), cutlass.Int32(B))
    own = cutlass.Int32(0)
    i = lo
    while i < hi:
        own = own + cute.math.max(cutlass.Int32(0), cute.math.min(cutlass.Int32(seq_q.iterator[i]), cutlass.Int32(S)))
        i = i + 1
    run = own
    for k in cutlass.range_constexpr(5):
        up = _shfl(run, 1 << k, prims.Shfl.UP)
        if lane >= (1 << k):
            run = run + up
    acc = run - own
    if lane == 0:
        cu.iterator[0] = cutlass.Int32(0)
    i = lo
    while i < hi:
        acc = acc + cute.math.max(cutlass.Int32(0), cute.math.min(cutlass.Int32(seq_q.iterator[i]), cutlass.Int32(S)))
        cu.iterator[i + 1] = acc
        i = i + 1


_prefix_kernel.set_name_prefix("cudnn")


@cute.jit
def _origin(ro: Optional[cute.Tensor], port: cutlass.Constexpr, b: cutlass.Int32, start: cutlass.Int32, thd: cutlass.Constexpr[bool]) -> cutlass.Int64:
    _, stride_b, _, stride_s, mult = port
    origin = cutlass.Int64(b) * cutlass.Int64(stride_b)
    if cutlass.const_expr(thd):
        if cutlass.const_expr(ro is None):
            origin = cutlass.Int64(start) * cutlass.Int64(stride_s)
        else:
            origin = cutlass.Int64(ro.iterator[b]) * cutlass.Int64(mult)
    return origin


@cute.kernel
def _partials_kernel(
    o: cute.Tensor,
    do: cute.Tensor,
    lse: cute.Tensor,
    sink: cute.Tensor,
    seq_q: Optional[cute.Tensor],
    cu: Optional[cute.Tensor],
    ro_o: Optional[cute.Tensor],
    ro_do: Optional[cute.Tensor],
    ro_st: Optional[cute.Tensor],
    partials: cute.Tensor,
    geo: cutlass.Constexpr,
):
    B, _, S, D, T, thd, o_geo, do_geo, st_geo, sink_sh, _ = geo
    C = (max(T, 1) + ROWS - 1) // ROWS
    c, h, _ = cute.arch.block_idx()
    tidx, _, _ = cute.arch.thread_idx()
    warp = tidx // 32
    lane = tidx % 32

    t_end = cutlass.Int32(T)
    if cutlass.const_expr(thd):
        t_end = cute.math.min(cu.iterator[B], cutlass.Int32(T))
    t = c * cutlass.Int32(ROWS) + warp
    hi = cute.math.min(c * cutlass.Int32(ROWS) + cutlass.Int32(ROWS), t_end)
    # The sequence holding row t: dense by division; THD by a binary search once, then by advancing (t only grows).
    b = cutlass.Int32(0)
    start = cutlass.Int32(0)
    end = cutlass.Int32(S)
    if cutlass.const_expr(thd):
        if t < hi:
            lo_b = cutlass.Int32(0)
            hi_b = cutlass.Int32(B)
            while lo_b + 1 < hi_b:
                mid = (lo_b + hi_b) // 2
                if cu.iterator[mid] <= t:
                    lo_b = mid
                else:
                    hi_b = mid
            b = lo_b
            start = cu.iterator[b]
            end = cu.iterator[b + 1]
    s_val = sink.iterator[cutlass.Int64(h) * cutlass.Int64(sink_sh)]
    inf = cutlass.Float32(float("inf"))
    acc = cutlass.Float32(0.0)
    while t < hi:
        q = t
        if cutlass.const_expr(thd):
            while t >= end:
                b = b + 1
                start = end
                end = cu.iterator[b + 1]
            q = t - start
        else:
            b = t // cutlass.Int32(S)
            q = t - b * cutlass.Int32(S)
        live = True
        if cutlass.const_expr(seq_q is not None and not thd):
            live = q < cute.math.min(cutlass.Int32(seq_q.iterator[b]), cutlass.Int32(S))
        if live:
            row_o = _origin(ro_o, o_geo, b, start, thd) + cutlass.Int64(q) * cutlass.Int64(o_geo[3]) + cutlass.Int64(h) * cutlass.Int64(o_geo[2])
            row_do = _origin(ro_do, do_geo, b, start, thd) + cutlass.Int64(q) * cutlass.Int64(do_geo[3]) + cutlass.Int64(h) * cutlass.Int64(do_geo[2])
            row_st = _origin(ro_st, st_geo, b, start, thd) + cutlass.Int64(q) * cutlass.Int64(st_geo[3]) + cutlass.Int64(h) * cutlass.Int64(st_geo[2])
            dot = cutlass.Float32(0.0)
            for k in cutlass.range_constexpr((D + 31) // 32):
                d = lane + k * 32
                if cutlass.const_expr(k * 32 + 32 <= D):
                    dot = dot + o.iterator[row_o + cutlass.Int64(d)].to(cutlass.Float32) * do.iterator[row_do + cutlass.Int64(d)].to(cutlass.Float32)
                else:
                    if d < D:
                        dot = dot + o.iterator[row_o + cutlass.Int64(d)].to(cutlass.Float32) * do.iterator[row_do + cutlass.Int64(d)].to(cutlass.Float32)
            for k in cutlass.range_constexpr(5):
                dot = dot + _shfl(dot, 1 << (4 - k), prims.Shfl.BFLY)
            lv = lse.iterator[row_st]
            if lv > -inf and lv < inf:
                acc = acc + cute.math.exp2((s_val - lv) * cutlass.Float32(_LOG2E), fastmath=True) * dot
        t = t + cutlass.Int32(WARPS)
    if lane == 0:
        partials.iterator[(cutlass.Int64(h) * cutlass.Int64(C) + cutlass.Int64(c)) * WARPS + cutlass.Int64(warp)] = acc


_partials_kernel.set_name_prefix("cudnn")


@cute.kernel
def _fold_kernel(partials: cute.Tensor, dsink: cute.Tensor, geo: cutlass.Constexpr):
    T, dsink_sh = geo[4], geo[10]
    n = (max(T, 1) + ROWS - 1) // ROWS * WARPS
    h, _, _ = cute.arch.block_idx()
    lane, _, _ = cute.arch.thread_idx()
    base = cutlass.Int64(h) * cutlass.Int64(n)
    acc = cutlass.Float32(0.0)
    i = cutlass.Int32(lane)
    while i < n:
        acc = acc + partials.iterator[base + cutlass.Int64(i)]
        i = i + 32
    for k in cutlass.range_constexpr(5):
        acc = acc + _shfl(acc, 1 << (4 - k), prims.Shfl.BFLY)
    if lane == 0:
        dsink.iterator[cutlass.Int64(h) * cutlass.Int64(dsink_sh)] = -acc


_fold_kernel.set_name_prefix("cudnn")


@cute.jit
def host(
    o_ptr: cute.Pointer,
    do_ptr: cute.Pointer,
    lse_ptr: cute.Pointer,
    sink_ptr: cute.Pointer,
    dsink_ptr: cute.Pointer,
    seq_q_ptr: Optional[cute.Pointer],
    ro_o_ptr: Optional[cute.Pointer],
    ro_do_ptr: Optional[cute.Pointer],
    ro_st_ptr: Optional[cute.Pointer],
    workspace: cute.Pointer,
    scale: cutlass.Float32,
    geo: cutlass.Constexpr,
    spans: cutlass.Constexpr,
    stream: driver.CUstream,
):
    """``scale`` is the binder's frame slot; the sink gradient does not depend on it."""
    B, H, T, thd = geo[0], geo[1], geo[4], geo[5]
    n_partials, prefix_offset, _ = workspace_layout(H, T, B, thd)
    o = _flat(o_ptr, spans[0])
    do = _flat(do_ptr, spans[1])
    lse = _flat(lse_ptr, spans[2])
    sink = _flat(sink_ptr, spans[3])
    dsink = _flat(dsink_ptr, spans[4])
    seq_q = _flat(seq_q_ptr, B)
    ro_o = _flat(ro_o_ptr, B + 1)
    ro_do = _flat(ro_do_ptr, B + 1)
    ro_st = _flat(ro_st_ptr, B + 1)
    partials = _flat(cute.make_ptr(cutlass.Float32, workspace.toint(), cute.AddressSpace.gmem, assumed_align=16), n_partials)
    cu = None
    if cutlass.const_expr(thd):
        cu = _flat(cute.make_ptr(cutlass.Int32, workspace.toint() + prefix_offset, cute.AddressSpace.gmem, assumed_align=16), B + 1)
        _prefix_kernel(seq_q, cu, geo).launch(grid=(1, 1, 1), block=(32, 1, 1), stream=stream)
    _partials_kernel(o, do, lse, sink, seq_q, cu, ro_o, ro_do, ro_st, partials, geo).launch(
        grid=(chunk_count(T), H, 1), block=(32 * WARPS, 1, 1), stream=stream
    )
    _fold_kernel(partials, dsink, geo).launch(grid=(H, 1, 1), block=(32, 1, 1), stream=stream)


_DSL = {"bfloat16": cutlass.BFloat16, "float16": cutlass.Float16, "int32": cutlass.Int32, "int64": cutlass.Int64}


def compile_pass(geo, spans, io_dtype: str, seq_q: bool, ragged_dtypes):
    """Compile from declarations only. ``geo``: ``(B, H, S, D, T, thd, o, do, stats, sink_stride_h, dsink_stride_h)`` with each
    port as ``(span, stride_b, stride_h, stride_s, offset_multiplier)`` and ``T`` the token count (dense ``B * S``, THD the
    declared capacity); ``ragged_dtypes``: the O / dO / Stats ragged-offset dtype names, None where none is bound."""

    def ptr(dtype, align):
        return cute.runtime.make_ptr(dtype, 16, cute.AddressSpace.gmem, assumed_align=align)

    io = _DSL[io_dtype]
    args = [ptr(io, 2), ptr(io, 2), ptr(cutlass.Float32, 4), ptr(cutlass.Float32, 4), ptr(cutlass.Float32, 4)]
    args.append(ptr(cutlass.Int32, 4) if seq_q else None)
    args += [None if name is None else ptr(_DSL[name], 4) for name in ragged_dtypes]
    return compile_cached(
        host,
        *args,
        ptr(cutlass.Uint8, 16),
        cutlass.Float32(1),
        geo,
        spans,
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=False),
        options="--enable-tvm-ffi",
        cache_key=repr(("sdpa_bwd_dsink_pass", ROWS, WARPS, geo, spans, io_dtype, bool(seq_q), tuple(ragged_dtypes))),
        symbol="frost_sdpa_bwd_dsink_pass",
    )
