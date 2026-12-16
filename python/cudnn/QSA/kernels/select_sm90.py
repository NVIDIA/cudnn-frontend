# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Hopper indexer scores in the DSA compact candidate layout."""

from functools import lru_cache
import hashlib
from pathlib import Path

import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64
from cutlass.cute.runtime import (
    make_fake_compact_tensor,
    make_fake_stream,
    make_fake_tensor,
)
from cuda.bindings import driver as cuda

from cudnn.frost.compiled_cache import compile_cached, template_key
from cudnn.frost.tile_dsl.mma import mma_m16n8k16_f32, mma_m16n8k32_f32
from cudnn.frost.tile_dsl.pointwise import opaque_f32_zero

FROST_SOURCE_DIGEST = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


@cute.jit
def _word(ptr, offset: Int64, ELEMENTS: cutlass.Constexpr[int]):
    return (ptr + offset).load(count=ELEMENTS, alignment=4 // ELEMENTS).bitcast(Int32)[0]


@cute.jit
def _words4(ptr, offset: Int64, ELEMENTS: cutlass.Constexpr[int]):
    return (ptr + offset).load(count=4 * ELEMENTS, alignment=16).bitcast(Int32)


@cute.jit
def _prefix(n: Int64, ratio: Int32):
    whole = n // Int64(ratio)
    tail = n - whole * Int64(ratio)
    return Int64(ratio) * whole * (whole - 1) // 2 + whole * (tail + 1)


@cute.kernel
def frost_qsa_select_score_sm90(
    q,
    k,
    w,
    cu,
    pos,
    offsets,
    cand,
    scale: Float32,
    ratio: Int32,
    HEADS: cutlass.Constexpr[int],
    K_VEC: cutlass.Constexpr[bool],
):
    lane = Int32(cute.arch.thread_idx()[0] % 32)
    warp = Int32(cute.arch.thread_idx()[0] // 32)
    tile, key_tile_y, batch_z = cute.arch.block_idx()
    grid_y = cute.arch.grid_dim()[1]
    grid_z = cute.arch.grid_dim()[2]
    group, col = lane // 4, lane % 4
    per_tile = cutlass.const_expr(max(1, 16 // HEADS))
    m_tiles = cutlass.const_expr(max(1, HEADS // 16))
    fp8 = cutlass.const_expr(q.element_type == cutlass.Float8E4M3FN)
    elements = cutlass.const_expr(4 if fp8 else 2)
    steps = cutlass.const_expr(4 if fp8 else 8)
    batch = Int64(batch_z)
    while batch < k.shape[0]:
        first, end = cu[batch], cu[batch + 1]
        # Later tokens see more keys: hand the heaviest tiles out first.
        start = (Int32(cute.arch.grid_dim()[0]) - 1 - Int32(tile)) * per_tile
        origin = Int32(0)
        if cutlass.const_expr(pos is not None):
            origin = pos[batch]
        max_visible = cute.math.min(
            (origin + cute.math.min(start + per_tile, end - first)) // ratio,
            Int32(k.shape[1]),
        )
        if first + start < end and Int32(key_tile_y) * 128 + warp * 32 < max_visible:
            q_ptr, k_ptr = q.iterator.raw_ptr(), k.iterator.raw_ptr()
            a_words, weights = [], []
            for m in cutlass.range_constexpr(m_tiles):
                halves, wh = [], []
                for half in cutlass.range_constexpr(2):
                    mr = m * 16 + group + half * 8
                    token = first + start + mr // HEADS
                    head = mr % HEADS
                    words = []
                    for step in cutlass.range_constexpr(steps):
                        for part in cutlass.range_constexpr(2):
                            # Each thread owns 32 contiguous channels of q and k under one shared
                            # channel order, so the dot product is unchanged and k loads vectorize.
                            d = col * 32 + (step * 2 + part) * elements
                            word = Int32(0)
                            if token < end:
                                offset = Int64(token) * q.stride[0] + Int64(head) * q.stride[1] + d
                                word = _word(q_ptr, offset, elements)
                            words.append(word)
                    halves.append(words)
                    weight = Float32(1)
                    if cutlass.const_expr(w is not None):
                        weight = Float32(0)
                        if token < end:
                            weight = w[token, head].to(Float32)
                    wh.append(weight)
                a_words.append(halves)
                weights.append(wh)
            rows = []
            for half in cutlass.range_constexpr(2 if HEADS < 16 else 1):
                row = start + (group + half * 8) // HEADS
                visible = cute.math.min((origin + row + 1) // ratio, Int32(k.shape[1]))
                if first + row >= end:
                    visible = Int32(0)
                base = offsets[batch] + _prefix(Int64(origin) + row, ratio) - _prefix(Int64(origin), ratio)
                rows.append((visible, base))
            for key_tile in cutlass.range(key_tile_y, (max_visible + 127) // 128, grid_y, unroll=1):
                key0 = Int32(key_tile) * 128 + warp * 32
                if key0 < max_visible:
                    for n in cutlass.range_constexpr(4):
                        # Keys past max_visible read the last visible row; their scores are never stored.
                        key = cute.math.min(key0 + n * 8 + group, max_visible - 1)
                        k_row = (Int64(batch) * k.shape[1] + key) * 128 + col * 32
                        k_words = []
                        if cutlass.const_expr(K_VEC):
                            for c in cutlass.range_constexpr(steps // 2):
                                vec = _words4(k_ptr, k_row + c * 4 * elements, elements)
                                for i in cutlass.range_constexpr(4):
                                    k_words.append(vec[i])
                        else:
                            for i in cutlass.range_constexpr(2 * steps):
                                k_words.append(_word(k_ptr, k_row + i * elements, elements))
                        accum = [[opaque_f32_zero() for _ in range(4)] for _ in range(m_tiles)]
                        for step in cutlass.range_constexpr(steps):
                            kw = [k_words[2 * step], k_words[2 * step + 1]]
                            for m in cutlass.range_constexpr(m_tiles):
                                lo, hi = a_words[m][0], a_words[m][1]
                                if cutlass.const_expr(fp8):
                                    c0, c1, c2, c3 = mma_m16n8k32_f32(
                                        lo[2 * step],
                                        hi[2 * step],
                                        lo[2 * step + 1],
                                        hi[2 * step + 1],
                                        *kw,
                                        *accum[m],
                                        ab_dtype=q.element_type,
                                    )
                                else:
                                    c0, c1, c2, c3 = mma_m16n8k16_f32(
                                        lo[2 * step],
                                        hi[2 * step],
                                        lo[2 * step + 1],
                                        hi[2 * step + 1],
                                        *kw,
                                        *accum[m],
                                        ab_dtype=q.element_type,
                                    )
                                accum[m] = [c0, c1, c2, c3]
                        for half in cutlass.range_constexpr(2 if HEADS < 16 else 1):
                            visible, base = rows[half]
                            for side in cutlass.range_constexpr(2):
                                value = Float32(0)
                                for m in cutlass.range_constexpr(m_tiles):
                                    if cutlass.const_expr(HEADS < 16):
                                        value += cute.math.max(accum[m][half * 2 + side], 0.0) * weights[m][half]
                                    else:
                                        value += cute.math.max(accum[m][side], 0.0) * weights[m][0]
                                        value += cute.math.max(accum[m][2 + side], 0.0) * weights[m][1]
                                for shift in cutlass.range_constexpr((min(HEADS, 8)).bit_length() - 1):
                                    value += cute.arch.shuffle_sync_bfly(value, 4 << shift)
                                output_key = key0 + n * 8 + col * 2 + side
                                if group % min(HEADS, 8) == 0 and output_key < visible:
                                    cand[base + output_key] = value * scale
        batch += Int64(grid_z)


frost_qsa_select_score_sm90.set_name_prefix("cudnn", remove_cutlass_symbol=True)


@cute.jit
def _host(
    q,
    k,
    w,
    cu,
    pos,
    offsets,
    cand,
    scale: Float32,
    ratio: Int32,
    max_q: Int32,
    grid_y: Int32,
    stream: cuda.CUstream,
    HEADS: cutlass.Constexpr[int],
    K_VEC: cutlass.Constexpr[bool],
):
    frost_qsa_select_score_sm90(q, k, w, cu, pos, offsets, cand, scale, ratio, HEADS, K_VEC).launch(
        grid=(
            cute.ceil_div(max_q, max(1, 16 // HEADS)),
            cute.math.max(cute.math.min(grid_y, cute.math.min((Int32(k.shape[1]) + Int32(127)) // Int32(128), Int32(65535))), Int32(1)),
            cute.math.min(Int32(k.shape[0]), Int32(65535)),
        ),
        block=(128, 1, 1),
        stream=stream,
    )


def _compact(dtype, shape, align=4):
    return make_fake_compact_tensor(
        dtype,
        shape,
        stride_order=tuple(reversed(range(len(shape)))),
        assumed_align=align,
    )


def compile_score(heads, dtype, weight_dtype, has_pos, k_vec=False):
    total, batch, blocks, prefixes = (cute.sym_int64() for _ in range(4))
    q = make_fake_tensor(
        dtype,
        (total, heads, 128),
        (cute.sym_int64(), cute.sym_int64(), 1),
        assumed_align=dtype.width // 8,
    )
    w = (
        None
        if weight_dtype is None
        else make_fake_tensor(
            weight_dtype,
            (total, heads),
            (cute.sym_int64(), cute.sym_int64()),
            assumed_align=weight_dtype.width // 8,
        )
    )
    key = template_key(
        globals(),
        dict(heads=heads, dtype=str(dtype), weights=str(weight_dtype), has_pos=has_pos, k_vec=k_vec),
        "compile_score",
    )
    return compile_cached(
        _host,
        q,
        _compact(dtype, (batch, blocks, 128), 16 if k_vec else dtype.width // 8),
        w,
        _compact(Int32, (prefixes,)),
        _compact(Int32, (batch,)) if has_pos else None,
        _compact(Int64, (prefixes,), 8),
        _compact(Float32, (cute.sym_int64(),)),
        Float32(1),
        Int32(4),
        Int32(1),
        Int32(1),
        make_fake_stream(use_tvm_ffi_env_stream=False),
        heads,
        k_vec,
        options="--enable-tvm-ffi --gpu-arch=sm_90a",
        cache_key=key,
        symbol="qsa_select_score_sm90",
    )


@lru_cache(maxsize=None)
def _stage2_digest():
    """The top-k kernel is DSA's, so its source and the util it inlines belong in the key, read once per process."""
    from cudnn.deepseek_sparse_attention.indexer_top_k import compress_top_k_sm100, indexer_top_k_varlen_util

    return hashlib.sha256(b"".join(Path(module.__file__).read_bytes() for module in (compress_top_k_sm100, indexer_top_k_varlen_util))).hexdigest()


def compile_topk(topk, ratio, has_pos, deterministic):
    from cudnn.deepseek_sparse_attention.indexer_top_k.compress_top_k_sm100 import (
        CompressTopkStage2,
    )

    total, batch, prefixes = (cute.sym_int64() for _ in range(3))
    kernel = CompressTopkStage2(
        topk=topk,
        ratio=ratio,
        block_threads=512,
        is_varlen=True,
        deterministic=deterministic,
    )
    key = template_key(
        globals(),
        dict(topk=topk, ratio=ratio, has_pos=has_pos, deterministic=deterministic, stage2=_stage2_digest()),
        "compile_topk",
    )

    def output(dtype):
        return make_fake_tensor(dtype, (total, 1, topk), (cute.sym_int64(), topk, 1), assumed_align=4)

    return compile_cached(
        kernel,
        _compact(Float32, (cute.sym_int64(),), 16),
        output(Int32),
        output(Float32),
        Int32(1),
        Int32(1),
        make_fake_stream(use_tvm_ffi_env_stream=False),
        _compact(Int32, (prefixes,)),
        _compact(Int32, (prefixes,)),
        _compact(Int64, (prefixes,), 8),
        _compact(Int32, (batch,)) if has_pos else None,
        None,
        None,
        options="--enable-tvm-ffi --gpu-arch=sm_90a",
        cache_key=key,
        symbol="qsa_select_topk_sm90",
    )
