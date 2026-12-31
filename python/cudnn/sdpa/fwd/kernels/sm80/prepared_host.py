# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Pointer-only dense and packed hosts shared by the SM80 forward flavors."""

from functools import lru_cache
from typing import Optional

import cutlass
import cutlass.cute as cute
from cuda.bindings import driver

from cudnn.frost.compiled_cache import compile_cached, positional_entry, template_key
from cudnn.frost.tile_dsl.mask import MASK_CAUSAL, MASK_NONE, MASK_SWA
from .packed_init import FROST_SOURCE_DIGEST as _INIT_DIGEST, zero_outputs
from cudnn.sdpa.fwd.kernels.sm100.split_combine import (
    _launch_combine,
    lean_grid_blocks,
    DECODE_GRID_CHAIN_WALK,
    DECODE_GRID_OFF,
    DECODE_GRID_ON,
    DECODE_SPLITS_PER_CHAIN,
    LOG_SUM_STATS_PLANES,
)

# Past this many lean blocks (B x H x ceil(S_q / 4)) the chain walk outruns the decode-grid kernel on A100.
SM80_DECODE_GRID_MAX_LEAN_BLOCKS = 64


def combine_form(b: int, h: int, s_q: int, d_v: int, splits: int, has_sink: bool, has_bias: bool = False) -> int:
    """The split combine form of an SM80 plan, fixed at trace time.  Up to DECODE_SPLITS_PER_CHAIN splits the module's own
    forms are kept.  Past it a sink-free launch takes the decode-grid kernel on a small grid and the chain walk on a larger
    one.  The two are bitwise equal at every split count, so the batch size may pick between them without changing a row's
    bytes.  Both read one LSE per split; a bias plan's two-plane Stats slab keeps the module's own forms."""
    if splits <= DECODE_SPLITS_PER_CHAIN or has_sink or has_bias or d_v % 4:
        return DECODE_GRID_OFF
    return DECODE_GRID_ON if lean_grid_blocks(b, h, s_q) <= SM80_DECODE_GRID_MAX_LEAN_BLOCKS else DECODE_GRID_CHAIN_WALK


@cute.jit
def _view(ptr: Optional[cute.Pointer], geometry: cutlass.Constexpr):
    if cutlass.const_expr(ptr is None):
        return None
    shape, strides = geometry
    # Keep native outer strides wide before device address multiplication.
    return cute.make_tensor(ptr, cute.make_layout(shape, stride=tuple(cutlass.Int64(st) if i < len(strides) - 1 else st for i, st in enumerate(strides))))


@cute.jit
def _bias_view(ptr: Optional[cute.Pointer], geometry: cutlass.Constexpr):
    if cutlass.const_expr(ptr is None):
        return None
    shape, strides = geometry
    # The kernels address the bias with their own Int64 products, so its strides stay compile-time constants (a
    # dynamic stride is a launch value held in registers through the main loop). Strides past Int32 stay Int64 values.
    return cute.make_tensor(ptr, cute.make_layout(shape, stride=tuple(st if st < 2**31 else cutlass.Int64(st) for st in strides)))


@cute.jit
def _host(
    q: cute.Pointer,
    k: cute.Pointer,
    v: cute.Pointer,
    o: cute.Pointer,
    stats: Optional[cute.Pointer],
    seq_kv: Optional[cute.Pointer],
    seq_q: Optional[cute.Pointer],
    sink: Optional[cute.Pointer],
    bias: Optional[cute.Pointer],
    scale_log2: cutlass.Float32,
    scale_natural: cutlass.Float32,
    module: cutlass.Constexpr,
    geometry: cutlass.Constexpr,
    dtype: cutlass.Constexpr,
    swa_window: cutlass.Constexpr[int],
    right_bound: cutlass.Constexpr[int],
    stream: driver.CUstream,
    paged_k: Optional[cute.Pointer] = None,
    paged_v: Optional[cute.Pointer] = None,
    paged_geometry: cutlass.Constexpr = None,
    max_skv: cutlass.Constexpr = 0,
    workspace: Optional[cute.Pointer] = None,
    o_scale: Optional[cutlass.Float32] = None,
):
    # Reuse the template configuration without a redundant dataclass argument;
    # compiled_cache can then export and reload the pointer-only call ABI.
    params = module.PARAMS
    sq, d = geometry[0][0][1], geometry[0][0][3]
    skv = max_skv if cutlass.const_expr(params.paged_page_size > 0) else geometry[1][0][1]
    mask = (MASK_CAUSAL if params.is_causal else MASK_NONE) | (MASK_SWA if params.has_swa else 0)
    o_view, stats_view = _view(o, geometry[3]), _view(stats, geometry[4])
    if cutlass.const_expr(params.split_kv > 1):
        b, sq, h, dv = geometry[3][0]
        count = params.split_kv * b * sq * h * dv
        # Match scratch_workspace_bytes / ws_align: the caller reserves
        # 128-byte aligned slabs, which need not be 256-byte aligned.
        stats_offset = ((count * 2 + 127) // 128) * 128
        partial_o = _view(cute.recast_ptr(workspace, dtype=dtype), ((params.split_kv * b, sq, h, dv), (sq * h * dv, h * dv, dv, 1)))
        partial_stats = _view(cute.recast_ptr(workspace + stats_offset, dtype=cutlass.Float32), ((params.split_kv * b, h, sq), (h * sq, sq, 1)))
        o_view, stats_view = partial_o, partial_stats
        # A bias split writes ln(sum) one plane past its row maximum; the kernel addresses that plane from the first.
        stats_planes = LOG_SUM_STATS_PLANES if params.has_bias else 1
        scale_word = None
        if cutlass.const_expr(o_scale is not None):
            # The word after the partial stats: the kernel stores descale_v there and the combine scales the FP32 sum by it.
            scale_offset = stats_offset + ((count // dv * 4 + 127) // 128) * 128
            scale_word = _view(cute.recast_ptr(workspace + scale_offset, dtype=cutlass.Float32), ((1,), (1,)))
    module._sdpa_host(
        _view(q, geometry[0]),
        _view(k, geometry[1]),
        _view(v, geometry[2]),
        o_view,
        stats_view,
        _view(seq_kv, geometry[5]),
        _view(seq_q, geometry[6]),
        _view(sink, geometry[7]),
        _bias_view(bias, geometry[8]),
        None,
        None,
        None,
        params.tile_m,
        params.num_warps,
        params.tile_n,
        params.d_qk,
        params.d_v,
        dtype,
        (sq * params.pack_g) % params.tile_m == 0 and skv % params.tile_n == 0,
        d == params.d_qk,
        mask,
        swa_window,
        params.causal_bottom_right,
        params.has_seq_kv_lens,
        params.has_seq_q_lens,
        params.has_sink,
        params.has_bias,
        params.bias_is_fp32,
        False,
        params.has_rope,
        params.sched_policy,
        params.sched_l2_mib * 1024 * 1024,
        cutlass.Int32((skv + params.tile_n - 1) // params.tile_n),
        scale_log2,
        cutlass.Int32(sq),
        cutlass.Int32(skv),
        cutlass.Int32(d),
        cutlass.Int32(right_bound),
        scale_natural,
        cutlass.Int32(0),
        cutlass.Int32(1),
        stream,
        _view(paged_k, paged_geometry[0]) if cutlass.const_expr(paged_geometry is not None) else None,
        _view(paged_v, paged_geometry[1]) if cutlass.const_expr(paged_geometry is not None) else None,
        **({} if cutlass.const_expr(o_scale is None) else {"o_scale": o_scale}),
        **({"o_scale_out": scale_word} if cutlass.const_expr(o_scale is not None and params.split_kv > 1) else {}),
    )

    if cutlass.const_expr(params.split_kv > 1):
        combine_q_lens = _view(seq_q, geometry[6]) if cutlass.const_expr(params.has_sink) else None
        if cutlass.const_expr(params.has_sink and params.cu_seq_q_lens):
            # The shared reduction already accepts adjacent prefix pairs.
            combine_q_lens = cute.make_tensor(seq_q, cute.make_layout((b, 2), stride=(1, 1)))
        decode_grid = combine_form(b, h, sq, dv, params.split_kv, params.has_sink, params.has_bias)
        if cutlass.const_expr(params.has_bias):
            partial_stats = _view(
                cute.recast_ptr(workspace + stats_offset, dtype=cutlass.Float32), ((stats_planes * params.split_kv * b, h, sq), (h * sq, sq, 1))
            )
        _launch_combine(
            partial_o,
            partial_stats,
            _view(o, geometry[3]),
            _view(stats, geometry[4]),
            None,
            scale_word,
            (b, h, sq, dv),
            cutlass.Int32(params.split_kv),
            params.stats_log2,
            None,
            None,
            None,
            (1, 1, 1),
            (0, 0),
            None,
            decode_grid,
            stream,
            _view(sink, geometry[7]),
            combine_q_lens,
            lse_planes=stats_planes,
        )


@cute.jit
def host(
    q: cute.Pointer,
    k: cute.Pointer,
    v: cute.Pointer,
    o: cute.Pointer,
    stats: Optional[cute.Pointer],
    seq_kv: Optional[cute.Pointer],
    seq_q: Optional[cute.Pointer],
    sink: Optional[cute.Pointer],
    bias: Optional[cute.Pointer],
    scale_log2: cutlass.Float32,
    scale_natural: cutlass.Float32,
    module: cutlass.Constexpr,
    geometry: cutlass.Constexpr,
    dtype: cutlass.Constexpr,
    swa_window: cutlass.Constexpr[int],
    right_bound: cutlass.Constexpr[int],
    stream: driver.CUstream,
):
    _host(q, k, v, o, stats, seq_kv, seq_q, sink, bias, scale_log2, scale_natural, module, geometry, dtype, swa_window, right_bound, stream)


@cute.jit
def split_host(
    q: cute.Pointer,
    k: cute.Pointer,
    v: cute.Pointer,
    o: cute.Pointer,
    stats: Optional[cute.Pointer],
    seq_kv: Optional[cute.Pointer],
    seq_q: Optional[cute.Pointer],
    sink: Optional[cute.Pointer],
    bias: Optional[cute.Pointer],
    scale_log2: cutlass.Float32,
    scale_natural: cutlass.Float32,
    module: cutlass.Constexpr,
    geometry: cutlass.Constexpr,
    dtype: cutlass.Constexpr,
    swa_window: cutlass.Constexpr[int],
    right_bound: cutlass.Constexpr[int],
    stream: driver.CUstream,
    workspace: Optional[cute.Pointer] = None,
):
    _host(
        q, k, v, o, stats, seq_kv, seq_q, sink, bias, scale_log2, scale_natural, module, geometry, dtype, swa_window, right_bound, stream, workspace=workspace
    )


@cute.jit
def paged_host(
    q: cute.Pointer,
    k: cute.Pointer,
    v: cute.Pointer,
    o: cute.Pointer,
    stats: Optional[cute.Pointer],
    seq_kv: Optional[cute.Pointer],
    seq_q: Optional[cute.Pointer],
    sink: Optional[cute.Pointer],
    bias: Optional[cute.Pointer],
    paged_k: cute.Pointer,
    paged_v: cute.Pointer,
    scale_log2: cutlass.Float32,
    scale_natural: cutlass.Float32,
    module: cutlass.Constexpr,
    geometry: cutlass.Constexpr,
    dtype: cutlass.Constexpr,
    swa_window: cutlass.Constexpr,
    right_bound: cutlass.Constexpr,
    max_skv: cutlass.Constexpr,
    stream: driver.CUstream,
):
    _host(
        q,
        k,
        v,
        o,
        stats,
        seq_kv,
        seq_q,
        sink,
        bias,
        scale_log2,
        scale_natural,
        module,
        geometry[:9],
        dtype,
        swa_window,
        right_bound,
        stream,
        paged_k,
        paged_v,
        geometry[9:],
        max_skv,
    )


@cute.jit
def split_paged_host(
    q: cute.Pointer,
    k: cute.Pointer,
    v: cute.Pointer,
    o: cute.Pointer,
    stats: Optional[cute.Pointer],
    seq_kv: Optional[cute.Pointer],
    seq_q: Optional[cute.Pointer],
    sink: Optional[cute.Pointer],
    bias: Optional[cute.Pointer],
    paged_k: cute.Pointer,
    paged_v: cute.Pointer,
    scale_log2: cutlass.Float32,
    scale_natural: cutlass.Float32,
    module: cutlass.Constexpr,
    geometry: cutlass.Constexpr,
    dtype: cutlass.Constexpr,
    swa_window: cutlass.Constexpr,
    right_bound: cutlass.Constexpr,
    max_skv: cutlass.Constexpr,
    stream: driver.CUstream,
    workspace: Optional[cute.Pointer] = None,
):
    _host(
        q,
        k,
        v,
        o,
        stats,
        seq_kv,
        seq_q,
        sink,
        bias,
        scale_log2,
        scale_natural,
        module,
        geometry[:9],
        dtype,
        swa_window,
        right_bound,
        stream,
        paged_k,
        paged_v,
        geometry[9:],
        max_skv,
        workspace,
    )


@cute.jit
def fp8_host(
    q: cute.Pointer,
    k: cute.Pointer,
    v: cute.Pointer,
    o: cute.Pointer,
    stats: Optional[cute.Pointer],
    seq_kv: Optional[cute.Pointer],
    seq_q: Optional[cute.Pointer],
    sink: Optional[cute.Pointer],
    bias: Optional[cute.Pointer],
    scale_log2: cutlass.Float32,
    scale_natural: cutlass.Float32,
    o_scale: cutlass.Float32,
    module: cutlass.Constexpr,
    geometry: cutlass.Constexpr,
    dtype: cutlass.Constexpr,
    swa_window: cutlass.Constexpr[int],
    right_bound: cutlass.Constexpr[int],
    stream: driver.CUstream,
):
    _host(q, k, v, o, stats, seq_kv, seq_q, sink, bias, scale_log2, scale_natural, module, geometry, dtype, swa_window, right_bound, stream, o_scale=o_scale)


@cute.jit
def fp8_split_host(
    q: cute.Pointer,
    k: cute.Pointer,
    v: cute.Pointer,
    o: cute.Pointer,
    stats: Optional[cute.Pointer],
    seq_kv: Optional[cute.Pointer],
    seq_q: Optional[cute.Pointer],
    sink: Optional[cute.Pointer],
    bias: Optional[cute.Pointer],
    scale_log2: cutlass.Float32,
    scale_natural: cutlass.Float32,
    o_scale: cutlass.Float32,
    module: cutlass.Constexpr,
    geometry: cutlass.Constexpr,
    dtype: cutlass.Constexpr,
    swa_window: cutlass.Constexpr[int],
    right_bound: cutlass.Constexpr[int],
    stream: driver.CUstream,
    workspace: Optional[cute.Pointer] = None,
):
    _host(
        q,
        k,
        v,
        o,
        stats,
        seq_kv,
        seq_q,
        sink,
        bias,
        scale_log2,
        scale_natural,
        module,
        geometry,
        dtype,
        swa_window,
        right_bound,
        stream,
        workspace=workspace,
        o_scale=o_scale,
    )


@cute.jit
def fp8_paged_host(
    q: cute.Pointer,
    k: cute.Pointer,
    v: cute.Pointer,
    o: cute.Pointer,
    stats: Optional[cute.Pointer],
    seq_kv: Optional[cute.Pointer],
    seq_q: Optional[cute.Pointer],
    sink: Optional[cute.Pointer],
    bias: Optional[cute.Pointer],
    paged_k: cute.Pointer,
    paged_v: cute.Pointer,
    scale_log2: cutlass.Float32,
    scale_natural: cutlass.Float32,
    o_scale: cutlass.Float32,
    module: cutlass.Constexpr,
    geometry: cutlass.Constexpr,
    dtype: cutlass.Constexpr,
    swa_window: cutlass.Constexpr,
    right_bound: cutlass.Constexpr,
    max_skv: cutlass.Constexpr,
    stream: driver.CUstream,
):
    _host(
        q,
        k,
        v,
        o,
        stats,
        seq_kv,
        seq_q,
        sink,
        bias,
        scale_log2,
        scale_natural,
        module,
        geometry[:9],
        dtype,
        swa_window,
        right_bound,
        stream,
        paged_k,
        paged_v,
        geometry[9:],
        max_skv,
        None,
        o_scale,
    )


@cute.jit
def fp8_split_paged_host(
    q: cute.Pointer,
    k: cute.Pointer,
    v: cute.Pointer,
    o: cute.Pointer,
    stats: Optional[cute.Pointer],
    seq_kv: Optional[cute.Pointer],
    seq_q: Optional[cute.Pointer],
    sink: Optional[cute.Pointer],
    bias: Optional[cute.Pointer],
    paged_k: cute.Pointer,
    paged_v: cute.Pointer,
    scale_log2: cutlass.Float32,
    scale_natural: cutlass.Float32,
    o_scale: cutlass.Float32,
    module: cutlass.Constexpr,
    geometry: cutlass.Constexpr,
    dtype: cutlass.Constexpr,
    swa_window: cutlass.Constexpr,
    right_bound: cutlass.Constexpr,
    max_skv: cutlass.Constexpr,
    stream: driver.CUstream,
    workspace: Optional[cute.Pointer] = None,
):
    _host(
        q,
        k,
        v,
        o,
        stats,
        seq_kv,
        seq_q,
        sink,
        bias,
        scale_log2,
        scale_natural,
        module,
        geometry[:9],
        dtype,
        swa_window,
        right_bound,
        stream,
        paged_k,
        paged_v,
        geometry[9:],
        max_skv,
        workspace,
        o_scale,
    )


_FP8_TYPES = {1: cutlass.Float8E4M3FN, 2: cutlass.Float8E5M2}


def _compile_pointer_host(entry, module, params, geometry, swa_window, right_bound, cache_key, max_skv=None):
    dtype = cutlass.BFloat16 if params.io_bf16 else cutlass.Float16
    kv_dtype = _FP8_TYPES[params.kv_fp8] if params.kv_fp8 else dtype
    types = [dtype, kv_dtype, kv_dtype, dtype] + [
        cutlass.Float32,
        cutlass.Int32,
        cutlass.Int32,
        cutlass.Float32,
        cutlass.Float32 if params.bias_is_fp32 else dtype,
    ]
    if params.paged_page_size:
        types.extend((cutlass.Int32, cutlass.Int32))
    args = [
        (
            cute.runtime.make_ptr(t, 16, cute.AddressSpace.gmem, assumed_align=16 if i < 4 else (2 if i == 8 and not params.bias_is_fp32 else 4))
            if g is not None
            else None
        )
        for i, (t, g) in enumerate(zip(types, geometry))
    ]
    return compile_cached(
        entry,
        *args,
        cutlass.Float32(0),
        cutlass.Float32(0),
        *((cutlass.Float32(1),) if params.kv_fp8 else ()),
        module,
        geometry,
        dtype,
        swa_window,
        right_bound,
        *((max_skv,) if params.paged_page_size else ()),
        driver.CUstream(0),
        *((cute.runtime.make_ptr(cutlass.Uint8, 16, cute.AddressSpace.gmem, assumed_align=16),) if params.split_kv > 1 else ()),
        options="--enable-tvm-ffi",
        cache_key=cache_key,
        # The caller's key carries every device fact its kernel bakes (a baked SM count is a key value: one entry per part).
        portable=True,
        symbol="frost_sdpa_fwd",
    )


def compile_host(module, params, geometry, swa_window, right_bound, cache_key, max_skv=None):
    """FP8 K/V plans take ``o_scale`` (descale_v) after ``scale_natural``; half plans keep the pointer ABI without it."""
    if params.kv_fp8:
        split = params.split_kv > 1
        entry = (fp8_split_paged_host if split else fp8_paged_host) if params.paged_page_size else (fp8_split_host if split else fp8_host)
        return _compile_pointer_host(entry, module, params, geometry, swa_window, right_bound, cache_key, max_skv)
    entry = (split_paged_host if params.paged_page_size else split_host) if params.split_kv > 1 else (paged_host if params.paged_page_size else host)
    return _compile_pointer_host(entry, module, params, geometry, swa_window, right_bound, cache_key, max_skv)


@cute.jit
def bounded_host(
    q: cute.Pointer,
    k: cute.Pointer,
    v: cute.Pointer,
    o: cute.Pointer,
    stats: Optional[cute.Pointer],
    b: cutlass.Int32,
    sq: cutlass.Int32,
    skv: cutlass.Int32,
    q_b: cutlass.Int64,
    q_s: cutlass.Int64,
    q_h: cutlass.Int64,
    k_b: cutlass.Int64,
    k_s: cutlass.Int64,
    k_h: cutlass.Int64,
    v_b: cutlass.Int64,
    v_s: cutlass.Int64,
    v_h: cutlass.Int64,
    o_b: cutlass.Int64,
    o_s: cutlass.Int64,
    o_h: cutlass.Int64,
    lse_b: cutlass.Int64,
    lse_h: cutlass.Int64,
    lse_s: cutlass.Int64,
    scale_log2: cutlass.Float32,
    scale_natural: cutlass.Float32,
    module: cutlass.Constexpr,
    heads: cutlass.Constexpr,
    dimensions: cutlass.Constexpr,
    right_bound: cutlass.Constexpr[int],
    stream: driver.CUstream,
):
    """Dense launch on the live (b, s_q, s_kv) and strides the binder read from the bound operands, each within the declaration."""
    p = module.PARAMS
    h, h_kv = heads
    d_qk, d_v = dimensions
    dtype = cutlass.BFloat16 if p.io_bf16 else cutlass.Float16
    mask = MASK_CAUSAL if p.is_causal else MASK_NONE
    module._sdpa_host(
        cute.make_tensor(q, cute.make_layout((b, sq, h, d_qk), stride=(q_b, q_s, q_h, 1))),
        cute.make_tensor(k, cute.make_layout((b, skv, h_kv, d_qk), stride=(k_b, k_s, k_h, 1))),
        cute.make_tensor(v, cute.make_layout((b, skv, h_kv, d_v), stride=(v_b, v_s, v_h, 1))),
        cute.make_tensor(o, cute.make_layout((b, sq, h, d_v), stride=(o_b, o_s, o_h, 1))),
        cute.make_tensor(stats, cute.make_layout((b, h, sq), stride=(lse_b, lse_h, lse_s))) if cutlass.const_expr(stats is not None) else None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        p.tile_m,
        p.num_warps,
        p.tile_n,
        p.d_qk,
        p.d_v,
        dtype,
        False,
        d_qk == p.d_qk,
        mask,
        0,
        p.causal_bottom_right,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        p.sched_policy,
        p.sched_l2_mib * 1024 * 1024,
        (skv + p.tile_n - 1) // p.tile_n,
        scale_log2,
        sq,
        skv,
        cutlass.Int32(d_qk),
        cutlass.Int32(right_bound),
        scale_natural,
        cutlass.Int32(0),
        cutlass.Int32(1),
        stream,
    )


def compile_bounded_host(module, params, heads, dimensions, right_bound, cache_key):
    """The bounded dense entry: pointers, then the live (b, s_q, s_kv), then (batch, row, head) strides of Q, K, V and O and
    (batch, head, row) strides of Stats, all bound per call."""
    dtype = cutlass.BFloat16 if params.io_bf16 else cutlass.Float16
    pointers = [cute.runtime.make_ptr(dtype, 16, cute.AddressSpace.gmem, assumed_align=16) for _ in range(4)]
    pointers.append(cute.runtime.make_ptr(cutlass.Float32, 16, cute.AddressSpace.gmem, assumed_align=4) if params.has_lse else None)
    return compile_cached(
        bounded_host,
        *pointers,
        *(cutlass.Int32(1) for _ in range(3)),
        *(cutlass.Int64(0) for _ in range(15)),
        cutlass.Float32(0),
        cutlass.Float32(0),
        module,
        tuple(heads),
        tuple(dimensions),
        right_bound,
        driver.CUstream(0),
        options="--enable-tvm-ffi",
        cache_key=cache_key,
        portable=True,
        symbol="frost_sdpa_fwd_bounded",
    )


@cute.jit
def _thd_host(
    q: cute.Pointer,
    k: cute.Pointer,
    v: cute.Pointer,
    o: cute.Pointer,
    stats: Optional[cute.Pointer],
    cu_q: cute.Pointer,
    cu_k: cute.Pointer,
    sink: Optional[cute.Pointer],
    t_q: cutlass.Int64,
    t_kv: cutlass.Int64,
    max_sq: cutlass.Int64,
    q_s: cutlass.Int64,
    q_h: cutlass.Int64,
    k_s: cutlass.Int64,
    k_h: cutlass.Int64,
    v_s: cutlass.Int64,
    v_h: cutlass.Int64,
    scale_log2: cutlass.Float32,
    inv_scale: cutlass.Float32,
    right_bound: cutlass.Int32,
    aux_strides: tuple,
    module: cutlass.Constexpr,
    h: cutlass.Constexpr,
    h_kv: cutlass.Constexpr,
    n_seq: cutlass.Constexpr,
    swa_window: cutlass.Constexpr,
    lse_stride: cutlass.Constexpr,
    initialize_outputs: cutlass.Constexpr,
    o_stride: cutlass.Constexpr,
    dimensions: cutlass.Constexpr,
    stream: driver.CUstream,
    paged_k: Optional[cute.Pointer] = None,
    paged_v: Optional[cute.Pointer] = None,
    paged_geometry: cutlass.Constexpr = None,
    max_skv: cutlass.Constexpr = 0,
    ragged_q: Optional[cute.Pointer] = None,
    ragged_k: Optional[cute.Pointer] = None,
    ragged_v: Optional[cute.Pointer] = None,
    ragged_o: Optional[cute.Pointer] = None,
    ragged_stats: Optional[cute.Pointer] = None,
    ragged_geometry: cutlass.Constexpr = (None, None, None, None, None),
    origin_batch_strides: cutlass.Constexpr = (None, None, None, None, None),
    workspace: Optional[cute.Pointer] = None,
    split_rows: cutlass.Constexpr = 0,
    combine_divs: cutlass.Constexpr = (1, 1),
    combine_caps: tuple = (0, 0),
    meta: Optional[cute.Pointer] = None,
    q_lens: Optional[cute.Pointer] = None,
    kv_lens: Optional[cute.Pointer] = None,
    meta_lens_form: cutlass.Constexpr = None,
):
    p = module.PARAMS
    d_qk, d_v = dimensions
    if cutlass.const_expr(meta_lens_form is not None):
        # Lengths -> cumulative offsets in the caller's workspace (``cu_q`` / ``cu_k`` point into ``meta``), launched
        # ahead of the main kernel on the same stream.
        from cudnn.frost.tile_dsl.thd import THD_META_WORDS
        from cudnn.sdpa.bwd.kernels.thd_helpers import thd_meta_host

        thd_meta_host(
            _view(meta, ((THD_META_WORDS(n_seq),), (1,))),
            _view(q_lens, ((n_seq + 1 if meta_lens_form & 1 else n_seq,), (1,))),
            _view(kv_lens, ((n_seq + 1 if meta_lens_form & 2 else n_seq,), (1,))),
            cutlass.Int32(meta_lens_form),
            cutlass.Int32(n_seq),
            stream,
        )
    dtype = cutlass.BFloat16 if p.io_bf16 else cutlass.Float16
    mask = (MASK_CAUSAL if p.is_causal else MASK_NONE) | (MASK_SWA if p.has_swa else 0)
    output_stride = (0, h * d_v, d_v, 1) if o_stride is None else (0, o_stride[0], o_stride[1], 1)
    # Wrapper outputs retain zeroed holes/tails outside the live prefixes.
    # Empty capacities do not launch initialization or step either pointer.
    if cutlass.const_expr(initialize_outputs):
        if t_q > 0:
            zero_outputs((_view(o, ((1, t_q, h, d_v), output_stride)), _view(stats, ((1, h, t_q), (0, t_q, 1)))), stream)
    if cutlass.const_expr(p.paged_page_size > 0):
        k_view = _view(k, paged_geometry[0])
        v_view = _view(v, paged_geometry[1])
        skv = cutlass.Int64(max_skv)
    else:
        k_view = _view(k, ((1, t_kv, h_kv, d_qk), (0, k_s, k_h, 1)))
        v_view = _view(v, ((1, t_kv, h_kv, d_v), (0, v_s, v_h, 1)))
        skv = t_kv
    o_view = _view(o, ((1, t_q, h, d_v), output_stride))
    stats_view = _view(stats, ((1, h, t_q), (0, t_q, 1) if lse_stride is None else lse_stride))
    kernel_o, kernel_stats = o_view, stats_view
    if cutlass.const_expr(p.split_kv > 1):
        # Dense (split * B, split_rows, H, D_v) partials, laid out like the dense split host's.
        rows = p.split_kv * n_seq
        stats_offset = ((rows * split_rows * h * d_v * 2 + 127) // 128) * 128
        kernel_o = _view(cute.recast_ptr(workspace, dtype=dtype), ((rows, split_rows, h, d_v), (split_rows * h * d_v, h * d_v, d_v, 1)))
        kernel_stats = _view(cute.recast_ptr(workspace + stats_offset, dtype=cutlass.Float32), ((rows, h, split_rows), (h * split_rows, split_rows, 1)))
    # Packed capacity and Stats head pitch remain dynamic Int64 values. The
    # never-stepped batch stride is zero, so it cannot specialize on capacity.
    module._sdpa_host(
        _view(q, ((1, t_q, h, d_qk), (0, q_s, q_h, 1))),
        k_view,
        v_view,
        kernel_o,
        kernel_stats,
        None,
        None,
        _view(sink, ((h,), (aux_strides[2],))),
        None,
        _view(cu_q, ((n_seq + 1,), (aux_strides[0],))),
        _view(cu_k, ((n_seq + 1,), (aux_strides[1],))),
        None,
        p.tile_m,
        p.num_warps,
        p.tile_n,
        p.d_qk,
        p.d_v,
        dtype,
        False,
        d_qk == p.d_qk,
        mask,
        swa_window,
        p.causal_bottom_right,
        False,
        False,
        p.has_sink,
        False,
        False,
        True,
        False,
        p.sched_policy,
        p.sched_l2_mib * 1024 * 1024,
        cutlass.Int32((skv + p.tile_n - 1) // p.tile_n),
        scale_log2,
        cutlass.Int32(t_q),
        cutlass.Int32(skv),
        cutlass.Int32(d_qk),
        right_bound,
        inv_scale,  # read by bias plans only, and a THD plan has no bias
        cutlass.Int32((max_sq * p.pack_g + p.tile_m - 1) // p.tile_m),
        cutlass.Int32(n_seq),
        stream,
        _view(paged_k, paged_geometry[2]) if cutlass.const_expr(p.paged_page_size > 0) else None,
        _view(paged_v, paged_geometry[3]) if cutlass.const_expr(p.paged_page_size > 0) else None,
        _view(ragged_q, ((n_seq + 1,), (ragged_geometry[0][1],))) if cutlass.const_expr(ragged_q is not None) else None,
        _view(ragged_k, ((n_seq + 1,), (ragged_geometry[1][1],))) if cutlass.const_expr(ragged_k is not None) else None,
        _view(ragged_v, ((n_seq + 1,), (ragged_geometry[2][1],))) if cutlass.const_expr(ragged_v is not None) else None,
        _view(ragged_o, ((n_seq + 1,), (ragged_geometry[3][1],))) if cutlass.const_expr(ragged_o is not None) else None,
        _view(ragged_stats, ((n_seq + 1,), (ragged_geometry[4][1],))) if cutlass.const_expr(ragged_stats is not None) else None,
        origin_batch_strides,
        tuple(g[2] if g is not None else 1 for g in ragged_geometry),
    )
    if cutlass.const_expr(p.split_kv > 1):
        # Final rows land at each port's own origin: its ragged offsets divided by the elements per token
        # (combine_divs, checked at plan time), or the cumulative Q lengths when the port has none.
        cu_view = _view(cu_q, ((n_seq + 1,), (aux_strides[0],)))
        o_offsets = _view(ragged_o, ((n_seq + 1,), (ragged_geometry[3][1],))) if cutlass.const_expr(ragged_o is not None) else cu_view
        stats_offsets = None
        if cutlass.const_expr(stats is not None):
            stats_offsets = _view(ragged_stats, ((n_seq + 1,), (ragged_geometry[4][1],))) if cutlass.const_expr(ragged_stats is not None) else cu_view
        _launch_combine(
            kernel_o,
            kernel_stats,
            o_view,
            stats_view,
            None,
            None,
            (n_seq, h, split_rows, d_v),
            cutlass.Int32(p.split_kv),
            p.stats_log2,
            cu_view,
            o_offsets,
            stats_offsets,
            (
                cutlass.Int64(1),
                cutlass.Int64(combine_divs[0] if ragged_o is not None else 1),
                cutlass.Int64(combine_divs[1] if ragged_stats is not None else 1),
            ),
            # Physical O / Stats token capacities: an independent origin may sit past the logical Q extent.
            (cutlass.Int32(combine_caps[0]), cutlass.Int32(combine_caps[1])),
            None,
            DECODE_GRID_OFF,
            stream,
            _view(sink, ((h,), (aux_strides[2],))),
            None,
        )


@cute.jit
def thd_host(
    q: cute.Pointer,
    k: cute.Pointer,
    v: cute.Pointer,
    o: cute.Pointer,
    stats: Optional[cute.Pointer],
    cu_q: cute.Pointer,
    cu_k: cute.Pointer,
    sink: Optional[cute.Pointer],
    t_q: cutlass.Int64,
    t_kv: cutlass.Int64,
    max_sq: cutlass.Int64,
    q_s: cutlass.Int64,
    q_h: cutlass.Int64,
    k_s: cutlass.Int64,
    k_h: cutlass.Int64,
    v_s: cutlass.Int64,
    v_h: cutlass.Int64,
    scale_log2: cutlass.Float32,
    inv_scale: cutlass.Float32,
    right_bound: cutlass.Int32,
    aux_strides: tuple,
    module: cutlass.Constexpr,
    h: cutlass.Constexpr,
    h_kv: cutlass.Constexpr,
    n_seq: cutlass.Constexpr,
    swa_window: cutlass.Constexpr,
    lse_stride: cutlass.Constexpr,
    initialize_outputs: cutlass.Constexpr,
    o_stride: cutlass.Constexpr,
    dimensions: cutlass.Constexpr,
    stream: driver.CUstream,
):
    _thd_host(
        q,
        k,
        v,
        o,
        stats,
        cu_q,
        cu_k,
        sink,
        t_q,
        t_kv,
        max_sq,
        q_s,
        q_h,
        k_s,
        k_h,
        v_s,
        v_h,
        scale_log2,
        inv_scale,
        right_bound,
        aux_strides,
        module,
        h,
        h_kv,
        n_seq,
        swa_window,
        lse_stride,
        initialize_outputs,
        o_stride,
        dimensions,
        stream,
    )


@lru_cache(maxsize=128)
def compile_thd_host(
    module,
    h,
    h_kv,
    n_seq,
    swa_window,
    prefix_dtypes=("torch.int32", "torch.int32"),
    sink_dtype="torch.float32",
    lse_stride=None,
    initialize_outputs=True,
    o_stride=None,
    dimensions=None,
    paged_geometry=None,
    max_skv=0,
    ragged_geometry=None,
    origin_batch_strides=(None, None, None, None, None),
    gpu_arch="sm_80",
    device_key=None,
    split_rows=0,
    combine_divs=(1, 1),
    meta_lens_form=None,
):
    """One pointer artifact per immutable flavor/head/mask contract, compile target and device context. ``gpu_arch``
    None compiles for the device's own target. ``device_key`` is the device pair ``compile_cached`` keys its memo by
    (``compiled_cache.memo_device()``): an artifact built in one device context is not handed to another.
    ``meta_lens_form`` (bit 0: cumulative Q lengths, bit 1: cumulative KV lengths) builds the cumulative offsets from the
    lengths inside the same launch: the extended signature then ends with the metadata, Q-length and KV-length pointers."""
    p = module.PARAMS
    dimensions = (p.d_qk, p.d_v) if dimensions is None else tuple(dimensions)
    dtype = cutlass.BFloat16 if p.io_bf16 else cutlass.Float16
    aux_types = {
        "torch.int32": cutlass.Int32,
        "torch.int64": cutlass.Int64,
        "torch.float32": cutlass.Float32,
        "torch.float16": cutlass.Float16,
        "torch.bfloat16": cutlass.BFloat16,
    }
    types = [dtype] * 4 + [cutlass.Float32, *(aux_types[t] for t in prefix_dtypes), aux_types[sink_dtype]]
    pointers = [
        (
            cute.runtime.make_ptr(t, 16, cute.AddressSpace.gmem, assumed_align=16 if i < 4 else t.width // 8)
            if (i != 7 or p.has_sink) and (i != 4 or p.has_lse)
            else None
        )
        for i, t in enumerate(types)
    ]
    key = template_key(
        vars(module),
        dict(
            h=h,
            h_kv=h_kv,
            n_seq=n_seq,
            swa_window=swa_window,
            packed_init=_INIT_DIGEST,
            prefix_dtypes=prefix_dtypes,
            sink_dtype=sink_dtype,
            lse_stride=lse_stride,
            initialize_outputs=initialize_outputs,
            o_stride=o_stride,
            dimensions=dimensions,
            paged_geometry=paged_geometry,
            max_skv=max_skv,
            ragged_geometry=ragged_geometry,
            origin_batch_strides=origin_batch_strides,
            split_rows=split_rows,
            combine_divs=combine_divs,
            meta_lens_form=meta_lens_form,
        ),
        "prepared_thd",
    )
    extended = (
        bool(p.paged_page_size)
        or ragged_geometry is not None
        or any(s is not None for s in origin_batch_strides)
        or p.split_kv > 1
        or meta_lens_form is not None
    )
    extra = ()
    if p.paged_page_size or extended:
        table_ptr = lambda: cute.runtime.make_ptr(cutlass.Int32, 16, cute.AddressSpace.gmem, assumed_align=4)
        extra = (table_ptr() if p.paged_page_size else None, table_ptr() if p.paged_page_size else None, paged_geometry, max_skv)
    if extended:
        ragged_geometry = (None,) * 5 if ragged_geometry is None else ragged_geometry
        extra += tuple(
            cute.runtime.make_ptr(aux_types[g[0]], 16, cute.AddressSpace.gmem, assumed_align=aux_types[g[0]].width // 8) if g is not None else None
            for g in ragged_geometry
        ) + (ragged_geometry, origin_batch_strides)
        workspace = cute.runtime.make_ptr(cutlass.Uint8, 16, cute.AddressSpace.gmem, assumed_align=16) if p.split_kv > 1 else None
        extra += (workspace, split_rows, tuple(combine_divs), (cutlass.Int32(0), cutlass.Int32(0)))
        if meta_lens_form is not None:
            word = lambda: cute.runtime.make_ptr(cutlass.Int32, 16, cute.AddressSpace.gmem, assumed_align=4)  # noqa: E731
            extra += (word(), word(), word(), int(meta_lens_form))
    artifact = compile_cached(
        _thd_host if p.paged_page_size or extended else thd_host,
        *pointers,
        *(cutlass.Int64(0) for _ in range(9)),
        cutlass.Float32(0),
        cutlass.Float32(0),
        cutlass.Int32(0),
        (cutlass.Int64(0), cutlass.Int64(0), cutlass.Int64(0)),
        module,
        h,
        h_kv,
        n_seq,
        swa_window,
        lse_stride,
        initialize_outputs,
        o_stride,
        dimensions,
        driver.CUstream(0),
        *extra,
        options="--enable-tvm-ffi" + (f" --gpu-arch={gpu_arch}" if gpu_arch else ""),
        cache_key=key,
        # The caller's key carries every device fact its kernel bakes (a baked SM count is a key value: one entry per part).
        portable=True,
        symbol="frost_sdpa_fwd_thd",
    )
    fn = positional_entry(artifact)
    if fn is None:
        raise NotImplementedError("SM80 prepared THD forward requires a positional tvm-ffi entry")
    return artifact, fn
