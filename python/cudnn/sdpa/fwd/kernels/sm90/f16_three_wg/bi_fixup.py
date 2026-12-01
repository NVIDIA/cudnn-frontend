# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The ordered fixup of the SM90 batch-invariant class's split placement.

A split plan runs one absolute 512-key chunk per CTA (``kernel.py``, ``bi_split``) and stores the chunk's merged state
raw: O in FP32, ``ms = M * c`` in the Stats slab and ``L`` in a second slab right after it (``c = scale * log2(e)``). An
empty chunk stores the init state ``(-inf, 0, 0)``. This pass folds the slots of each row in the fused walk's chunk order
(DESCENDING for SM90; ``ascending`` for the SM100 class, ``sm100/d128_f16_single_q/batch_invariant.py``) with the class's merge, then finalizes as the fused kernel does (``kernel.bi_normalize``): the sink
merge, ``inv = rcp.rn(L)``, ``O * inv + 0`` and the Stats in the plan's base. Every operation is explicitly rounded, so a
row's bits equal the fused plan's: merging an empty slot is an identity, and ``ms`` carries the scaled maximum losslessly
(``mul(max(a, b), c) = max(mul(a, c), mul(b, c))`` and ``mul(x, -c) = -mul(x, c)`` under round-to-nearest, ``c > 0``).

The pointer entries keep ``sm100/split_combine.compile_ptr``'s dense positional ABI (with and without a sink, and the
sink with padded-Q lengths), so the native binder calls this pass where it calls the combine.
"""

from functools import lru_cache
from typing import Optional, Tuple

import cuda.bindings.driver as _cuda_driver
import cutlass
import cutlass.cute as cute
from cutlass.experimental import primitives as nvvm

from cudnn.frost.compiled_cache import compile_cached as _compile_cached, template_key as _template_key
from cudnn.frost.tile_dsl import fp_rn
from cudnn.sdpa.fwd.kernels.sm90._common_hopper import LN2, LOG2_E

THREADS = 128
# Partial slots loaded together before they are folded in order (the SM100 class's ascending form loads more).
GROUP = 8
# The ascending fold's O prefetch depth (its factors come from a parallel pass, see _fold_ascending).
GROUP_ASCENDING = 32
_ELEM = {"f16": cutlass.Float16, "bf16": cutlass.BFloat16}


@cute.jit
def _fold_ascending(o_partial, ml_partial, acc, n_splits, cols: cutlass.Constexpr[int], token, head, batch, tid, d_v, b_count, planes):
    """The ascending fold (the SM100 class) in segments of THREADS slots, with the sequential fold's exact bits.

    The fold's running max is a prefix max, exact and associative, so a scan computes it; each slot's factors
    ``a1 = ex2(M_prev - M)`` and ``a2 = ex2(m - M)`` then depend only on known values and are computed in parallel. Only
    the ``l`` and O chains, ``fma(x, a2, mul(acc, a1))`` per slot in chunk order, stay sequential. Returns ``(M, L)``."""
    neg_inf, zero = cutlass.Float32(-cutlass.Float32.inf), cutlass.Float32(0.0)
    s_l = cutlass.Array(cutlass.Float32, THREADS, alignment=16, space=cutlass.AddressSpace.smem)
    s_top = cutlass.Array(cutlass.Float32, THREADS, alignment=16, space=cutlass.AddressSpace.smem)
    s_a1 = cutlass.Array(cutlass.Float32, THREADS, alignment=16, space=cutlass.AddressSpace.smem)
    s_a2 = cutlass.Array(cutlass.Float32, THREADS, alignment=16, space=cutlass.AddressSpace.smem)
    s_warp = cutlass.Array(cutlass.Float32, THREADS // 32, alignment=16, space=cutlass.AddressSpace.smem)
    lane, warp = tid % 32, tid // 32
    big_m, big_l = neg_inf, zero
    loaded_o = cutlass.Array(cutlass.Float32, GROUP_ASCENDING * cols, alignment=4)
    for seg in cutlass.range((n_splits + THREADS - 1) // THREADS, unroll=1):
        base = seg * THREADS
        k = base + tid
        m_k, l_k = neg_inf, zero
        if k < n_splits:
            plane = batch + k * b_count
            m_k, l_k = ml_partial[plane, head, token], ml_partial[plane + planes, head, token]
        # Inclusive prefix max over the segment (warp scan, then the earlier warps' totals), then the carried max.
        x = m_k
        for off in cutlass.range_constexpr(5):
            y = cutlass.Float32(nvvm.shfl_sync(0xFFFFFFFF, x, 1 << off, 0, kind=nvvm.Shfl.UP))
            if lane >= (1 << off):
                x = cute.arch.fmax(x, y)
        if lane == 31:
            s_warp[warp] = x
        cute.arch.barrier()
        for w in cutlass.range_constexpr(THREADS // 32):
            if w < warp:
                x = cute.arch.fmax(x, s_warp[w])
        top = cute.arch.fmax(big_m, x)
        s_top[tid] = top
        cute.arch.barrier()
        prev = big_m
        if tid > 0:
            prev = s_top[tid - 1]
        a1, a2 = zero, zero
        if prev != neg_inf:
            a1 = fp_rn.ex2(fp_rn.add(prev, -top))
        if m_k != neg_inf:
            a2 = fp_rn.ex2(fp_rn.add(m_k, -top))
        s_a1[tid], s_a2[tid], s_l[tid] = a1, a2, l_k
        cute.arch.barrier()
        count = n_splits - base
        if count > THREADS:
            count = cutlass.Int32(THREADS)
        for g in cutlass.range((count + GROUP_ASCENDING - 1) // GROUP_ASCENDING, unroll=1):
            for kk in cutlass.range_constexpr(GROUP_ASCENDING):
                idx = g * GROUP_ASCENDING + kk
                if idx < count:
                    plane = batch + (base + idx) * b_count
                    for i in cutlass.range_constexpr(cols):
                        d = tid + i * THREADS
                        if d < d_v:
                            loaded_o[kk * cols + i] = o_partial[plane, token, head, d]
            for kk in cutlass.range_constexpr(GROUP_ASCENDING):
                idx = g * GROUP_ASCENDING + kk
                if idx < count:
                    f1, f2 = s_a1[idx], s_a2[idx]
                    big_l = fp_rn.fma(s_l[idx], f2, fp_rn.mul(big_l, f1))
                    for i in cutlass.range_constexpr(cols):
                        d = tid + i * THREADS
                        if d < d_v:
                            acc[i] = fp_rn.fma(loaded_o[kk * cols + i], f2, fp_rn.mul(acc[i], f1))
        big_m = s_top[count - 1]
        cute.arch.barrier()
    return big_m, big_l


@cute.kernel
def _fixup_kernel(
    o_partial: cute.Tensor,
    ml_partial: cute.Tensor,
    o_out: cute.Tensor,
    lse_out: Optional[cute.Tensor],
    sinks: Optional[cute.Tensor],
    q_lens: Optional[cute.Tensor],
    n_splits: cutlass.Int32,
    cols: cutlass.Constexpr[int],
    stats_log2: cutlass.Constexpr[bool],
    ascending: cutlass.Constexpr[bool] = False,
):
    token, head, batch = cute.arch.block_idx()
    tid = cute.arch.thread_idx()[0]
    b_count, d_v = o_out.shape[0], o_out.shape[3]
    planes = b_count * n_splits
    neg_inf, zero = cutlass.Float32(-cutlass.Float32.inf), cutlass.Float32(0.0)
    big_m, big_l = neg_inf, zero
    acc = cutlass.Array(cutlass.Float32, cols, alignment=4)
    for i in cutlass.range_constexpr(cols):
        acc[i] = zero
    if cutlass.const_expr(ascending):
        big_m, big_l = _fold_ascending(o_partial, ml_partial, acc, n_splits, cols, token, head, batch, tid, d_v, b_count, planes)
    else:
        G = GROUP
        # Slots load G at a time so their latencies overlap; the fold below still visits them one by one in the walk's
        # chunk order, so the bits are the sequential fold's.
        loaded_m = cutlass.Array(cutlass.Float32, G, alignment=4)
        loaded_l = cutlass.Array(cutlass.Float32, G, alignment=4)
        loaded_o = cutlass.Array(cutlass.Float32, G * cols, alignment=4)
        for group in cutlass.range((n_splits + G - 1) // G, unroll=1):
            for k in cutlass.range_constexpr(G):
                chunk = group * G + k if cutlass.const_expr(ascending) else n_splits - 1 - group * G - k
                loaded_m[k], loaded_l[k] = neg_inf, zero
                if (chunk >= 0) & (chunk < n_splits):
                    plane = batch + chunk * b_count
                    loaded_m[k], loaded_l[k] = ml_partial[plane, head, token], ml_partial[plane + planes, head, token]
                    for i in cutlass.range_constexpr(cols):
                        d = tid + i * THREADS
                        if d < d_v:
                            loaded_o[k * cols + i] = o_partial[plane, token, head, d]
            for k in cutlass.range_constexpr(G):
                if group * G + k < n_splits:
                    chunk_m, chunk_l = loaded_m[k], loaded_l[k]
                    top = cute.arch.fmax(big_m, chunk_m)
                    a1, a2 = zero, zero
                    if big_m != neg_inf:
                        a1 = fp_rn.ex2(fp_rn.add(big_m, -top))
                    if chunk_m != neg_inf:
                        a2 = fp_rn.ex2(fp_rn.add(chunk_m, -top))
                    big_l = fp_rn.fma(chunk_l, a2, fp_rn.mul(big_l, a1))
                    big_m = top
                    for i in cutlass.range_constexpr(cols):
                        d = tid + i * THREADS
                        if d < d_v:
                            acc[i] = fp_rn.fma(loaded_o[k * cols + i], a2, fp_rn.mul(acc[i], a1))
    inv, lse2 = zero, neg_inf
    if cutlass.const_expr(sinks is None):
        if big_l > zero:
            inv = fp_rn.rcp(big_l)
            lse2 = fp_rn.add(big_m, fp_rn.lg2(big_l))
    else:
        s2 = fp_rn.mul(sinks[head], cutlass.Float32(LOG2_E))
        sink_top = s2
        sink_a = zero
        if big_l > zero:
            sink_top = cute.arch.fmax(big_m, s2)
            sink_a = fp_rn.ex2(fp_rn.add(big_m, -sink_top))
        mass = fp_rn.fma(big_l, sink_a, fp_rn.ex2(fp_rn.add(s2, -sink_top)))
        inv = fp_rn.mul(sink_a, fp_rn.rcp(mass))
        lse2 = fp_rn.add(sink_top, fp_rn.lg2(mass))
        if cutlass.const_expr(q_lens is not None):
            # A padded query row keeps O = 0 and Stats = -inf whatever the sink, as the fused kernel stores it.
            if token >= q_lens[batch]:
                inv, lse2 = zero, neg_inf
    lse = lse2 if cutlass.const_expr(stats_log2) else fp_rn.mul(lse2, cutlass.Float32(LN2))
    for i in cutlass.range_constexpr(cols):
        d = tid + i * THREADS
        if d < d_v:
            o_out[batch, token, head, d] = o_out.element_type(fp_rn.add(fp_rn.mul(acc[i], inv), zero))
    if cutlass.const_expr(lse_out is not None):
        if tid == 0:
            lse_out[batch, head, token] = lse


_fixup_kernel.set_name_prefix("cudnn", remove_cutlass_symbol=True)


def _operands(o_partial_ptr, ml_partial_ptr, o_out_ptr, lse_out_ptr, problem_size, n_splits, o_strides, lse_strides):
    """The split-major FP32 O slab, the ``(ms, L)`` slabs (``2 * B * splits`` planes) and the strided final views."""
    B, H, SQ, D = problem_size
    b64, h64, sq64, d64 = cutlass.Int64(B), cutlass.Int64(H), cutlass.Int64(SQ), cutlass.Int64(D)
    planes = b64 * cutlass.Int64(n_splits)
    o_partial = cute.make_tensor(o_partial_ptr, cute.make_layout((planes, SQ, H, D), stride=(sq64 * h64 * d64, h64 * d64, d64, 1)))
    ml_partial = cute.make_tensor(ml_partial_ptr, cute.make_layout((planes * 2, H, SQ), stride=(h64 * sq64, sq64, 1)))
    o_out = cute.make_tensor(o_out_ptr, cute.make_layout((B, SQ, H, D), stride=o_strides))
    lse_out = None
    if cutlass.const_expr(lse_out_ptr is not None):
        lse_out = cute.make_tensor(lse_out_ptr, cute.make_layout((B, H, SQ), stride=lse_strides))
    return o_partial, ml_partial, o_out, lse_out


@cute.jit
def _host_ptr(
    o_partial_ptr: cute.Pointer,
    ml_partial_ptr: cute.Pointer,
    o_out_ptr: cute.Pointer,
    lse_out_ptr: Optional[cute.Pointer],
    problem_size: Tuple[int, int, int, int],
    n_splits: cutlass.Int32,
    o_strides: Tuple[cutlass.Int64, cutlass.Int64, cutlass.Int64, cutlass.Int64],
    lse_strides: Tuple[cutlass.Int64, cutlass.Int64, cutlass.Int64],
    stats_log2: cutlass.Constexpr[bool],
    cols: cutlass.Constexpr[int],
    ascending: cutlass.Constexpr[bool] = False,
    stream: _cuda_driver.CUstream = None,
) -> None:
    o_partial, ml_partial, o_out, lse_out = _operands(o_partial_ptr, ml_partial_ptr, o_out_ptr, lse_out_ptr, problem_size, n_splits, o_strides, lse_strides)
    B, H, SQ, _ = problem_size
    _fixup_kernel(o_partial, ml_partial, o_out, lse_out, None, None, n_splits, cols, stats_log2, ascending).launch(
        grid=(SQ, H, B), block=(THREADS, 1, 1), stream=stream
    )


@cute.jit
def _host_ptr_sink(
    o_partial_ptr: cute.Pointer,
    ml_partial_ptr: cute.Pointer,
    o_out_ptr: cute.Pointer,
    lse_out_ptr: Optional[cute.Pointer],
    problem_size: Tuple[int, int, int, int],
    n_splits: cutlass.Int32,
    o_strides: Tuple[cutlass.Int64, cutlass.Int64, cutlass.Int64, cutlass.Int64],
    lse_strides: Tuple[cutlass.Int64, cutlass.Int64, cutlass.Int64],
    sinks_ptr: cute.Pointer,
    stats_log2: cutlass.Constexpr[bool],
    cols: cutlass.Constexpr[int],
    ascending: cutlass.Constexpr[bool] = False,
    stream: _cuda_driver.CUstream = None,
) -> None:
    o_partial, ml_partial, o_out, lse_out = _operands(o_partial_ptr, ml_partial_ptr, o_out_ptr, lse_out_ptr, problem_size, n_splits, o_strides, lse_strides)
    B, H, SQ, _ = problem_size
    sinks = cute.make_tensor(sinks_ptr, cute.make_layout((H,), stride=(1,)))
    _fixup_kernel(o_partial, ml_partial, o_out, lse_out, sinks, None, n_splits, cols, stats_log2, ascending).launch(
        grid=(SQ, H, B), block=(THREADS, 1, 1), stream=stream
    )


@cute.jit
def _host_ptr_sink_q_lens(
    o_partial_ptr: cute.Pointer,
    ml_partial_ptr: cute.Pointer,
    o_out_ptr: cute.Pointer,
    lse_out_ptr: Optional[cute.Pointer],
    problem_size: Tuple[int, int, int, int],
    n_splits: cutlass.Int32,
    o_strides: Tuple[cutlass.Int64, cutlass.Int64, cutlass.Int64, cutlass.Int64],
    lse_strides: Tuple[cutlass.Int64, cutlass.Int64, cutlass.Int64],
    sinks_ptr: cute.Pointer,
    q_lens_ptr: cute.Pointer,
    stats_log2: cutlass.Constexpr[bool],
    cols: cutlass.Constexpr[int],
    ascending: cutlass.Constexpr[bool] = False,
    stream: _cuda_driver.CUstream = None,
) -> None:
    o_partial, ml_partial, o_out, lse_out = _operands(o_partial_ptr, ml_partial_ptr, o_out_ptr, lse_out_ptr, problem_size, n_splits, o_strides, lse_strides)
    B, H, SQ, _ = problem_size
    sinks = cute.make_tensor(sinks_ptr, cute.make_layout((H,), stride=(1,)))
    q_lens = cute.make_tensor(q_lens_ptr, cute.make_layout((B,), stride=(1,)))
    _fixup_kernel(o_partial, ml_partial, o_out, lse_out, sinks, q_lens, n_splits, cols, stats_log2, ascending).launch(
        grid=(SQ, H, B), block=(THREADS, 1, 1), stream=stream
    )


@lru_cache(maxsize=None)
def compile_ptr(
    dtype_o: str, d_v: int, has_lse: bool = False, stats_log2: bool = False, has_sink: bool = False, has_q_lens: bool = False, ascending: bool = False
):
    """Compile the fixup's pointer entry for O dtype ``dtype_o`` ("f16" / "bf16") and V width ``d_v``.

    The positional frame is the dense split combine's: partial O (FP32), the ``(ms, L)`` slabs, O, optional Stats,
    ``(B, H, S_q, D_v)``, the split count, O strides (BSHD) and Stats strides (BHS); the sink entries append the FP32
    ``[H]`` sink logits and, with ``has_q_lens``, the int32 ``(B,)`` padded-Q lengths; then the stream.
    """
    if dtype_o not in _ELEM:
        raise ValueError(f"the batch-invariant fixup stores f16 or bf16 O; got {dtype_o!r}")
    if has_q_lens and not has_sink:
        raise ValueError("has_q_lens is a sink specialization")
    _cache_key = _template_key(globals(), locals(), "compile_ptr")
    gmem = cute.AddressSpace.gmem

    def P(dtype):
        return cute.runtime.make_ptr(dtype, 16, gmem, assumed_align=dtype.width // 8)

    common = (
        P(cutlass.Float32),
        P(cutlass.Float32),
        P(_ELEM[dtype_o]),
        P(cutlass.Float32) if has_lse else None,
        (0, 0, 0, 0),
        cutlass.Int32(0),
        (cutlass.Int64(0),) * 4,
        (cutlass.Int64(0),) * 3,
    )
    if has_q_lens:
        entry, extra = _host_ptr_sink_q_lens, (P(cutlass.Float32), P(cutlass.Int32))
    elif has_sink:
        entry, extra = _host_ptr_sink, (P(cutlass.Float32),)
    else:
        entry, extra = _host_ptr, ()
    return _compile_cached(
        entry,
        *common,
        *extra,
        bool(stats_log2),
        -(-d_v // THREADS),
        bool(ascending),
        stream=cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=False),
        options="--enable-tvm-ffi",
        cache_key=_cache_key,
        symbol="frost_sdpa_fwd_bi_fixup_ptr",
    )
