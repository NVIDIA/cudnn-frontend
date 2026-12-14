# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Optimized with ADAPT (https://gitlab-master.nvidia.com/gkwasniewski/adapt)

"""Device-computed cutoff for the zero-seeded, safe-gated KDA state adjoint."""

from math import prod

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass.cute import arch
from cutlass.cute.runtime import from_dlpack
from cutlass.memory import SmemAllocator

from cudnn import cpp_launcher
from cudnn.frost.buffers import probe
from cudnn.frost.compiled_cache import compile_cached

BLOCK_TOKENS = 128
WIDTH = 128
WARPS = 8
WARP = 32


@cute.jit
def within(x, limit: cutlass.Constexpr[float]):
    return (x >= -limit) & (x <= limit)


@cute.jit
def packed_bf16(tensor):
    tokens, heads, _ = tensor.shape
    words = WIDTH // 4
    layout = cute.make_layout((tokens, heads, words), stride=(heads * words, words, 1))
    return cute.make_tensor(cute.recast_ptr(tensor.iterator, dtype=cutlass.Uint64), layout)


@cute.jit
def packed_within(raw, magnitude: cutlass.Constexpr[int]):
    # Each 16-bit field has its own high bit, with no borrow between fields.
    high_bits = cutlass.Uint64(0x8000800080008000)
    bounds = cutlass.Uint64((0x8000 + magnitude) * 0x0001000100010001)
    absolute = raw & cutlass.Uint64(0x7FFF7FFF7FFF7FFF)
    return ((bounds - absolute) & high_bits) == high_bits


@cute.kernel
def gate_tiles(gate, query, key, dout, beta, sums, valid):
    tile, head, _ = arch.block_idx()
    thread, _, _ = arch.thread_idx()
    lane = thread % WARP
    warp = thread // WARP
    pool = SmemAllocator()
    warp_sums = pool.allocate_tensor(cutlass.Float32, cute.make_layout(WARPS))
    warp_valid = pool.allocate_tensor(cutlass.Int32, cute.make_layout(WARPS))
    gate_words = packed_bf16(gate)
    query_words = packed_bf16(query)
    key_words = packed_bf16(key)
    dout_words = packed_bf16(dout)
    total = cutlass.Float32(0)
    invalid = cutlass.Int32(0)
    for group in cutlass.range(BLOCK_TOKENS // WARPS):
        row = tile * BLOCK_TOKENS + group * WARPS + warp
        coords = row, head, lane
        raw_gate = gate_words[coords]
        in_range = packed_within(raw_gate, 0x4180)
        in_range &= packed_within(dout_words[coords], 0x4180)
        in_range &= packed_within(query_words[coords], 0x4780)
        in_range &= packed_within(key_words[coords], 0x4780)
        invalid |= cutlass.Int32(not in_range)
        least = cutlass.Float32(16)
        for component in cutlass.range_constexpr(WIDTH // WARP):
            word = (raw_gate >> (16 * component)).to(cutlass.Uint32)
            value = (word << 16).bitcast(cutlass.Float32)
            least = cutlass.min(least, value)
        for step in cutlass.range_constexpr(5):
            least = cutlass.min(least, arch.shuffle_sync_bfly(least, offset=1 << step))
        if lane == 0:
            invalid |= cutlass.Int32(not within(beta[row, head].to(cutlass.Float32), 16.0))
            # Keep the same 1% slack as the reference guard.
            total += cutlass.Float32(-4.95) / (1.0 + cute.math.exp(-least, fastmath=True))

    for step in cutlass.range_constexpr(5):
        invalid |= arch.shuffle_sync_bfly(invalid, offset=1 << step)
    if lane == 0:
        warp_sums[warp] = total
        warp_valid[warp] = invalid
    arch.barrier()
    if warp == 0:
        total = cutlass.Float32(0)
        invalid = cutlass.Int32(0)
        if lane < WARPS:
            total = warp_sums[lane]
            invalid = warp_valid[lane]
        for step in cutlass.range_constexpr(5):
            total += arch.shuffle_sync_bfly(total, offset=1 << step)
            invalid |= arch.shuffle_sync_bfly(invalid, offset=1 << step)
        if lane == 0:
            sums[head, tile] = total
            valid[head, tile] = 1 - invalid


@cute.kernel
def cutoff_from_tiles(sums, valid, cumulative, head_count: cutlass.Constexpr[int], tile_count: cutlass.Constexpr[int]):
    thread, _, _ = arch.thread_idx()
    tile = thread % WARP
    head = thread // WARP
    pool = SmemAllocator()
    by_head = pool.allocate_tensor(cutlass.Int32, cute.make_layout(head_count))
    value = cutlass.Float32(0)
    invalid = cutlass.Int32(0)
    if tile < tile_count:
        value = sums[head, tile]
        invalid = 1 - valid[head, tile]
    for step in cutlass.range_constexpr(5):
        distance = 1 << step
        earlier = arch.shuffle_sync_up(value, offset=distance, mask_and_clamp=0)
        if tile >= distance:
            value += earlier
    chosen = cutlass.Int32(tile_count)
    if tile < tile_count and value <= -32.0:
        chosen = tile + 1
    for step in cutlass.range_constexpr(5):
        chosen = cutlass.min(chosen, arch.shuffle_sync_bfly(chosen, offset=1 << step))
        invalid |= arch.shuffle_sync_bfly(invalid, offset=1 << step)
    if tile == 0:
        if invalid != 0:
            chosen = cutlass.Int32(tile_count)
        by_head[head] = chosen
    arch.barrier()
    if head == 0:
        chosen = cutlass.Int32(0)
        if tile < head_count:
            chosen = by_head[tile]
        for step in cutlass.range_constexpr(5):
            chosen = cutlass.max(chosen, arch.shuffle_sync_bfly(chosen, offset=1 << step))
        if tile == 0:
            cumulative[0] = 0
            cumulative[1] = chosen * BLOCK_TOKENS


@cute.jit
def launch_guard(gate, query, key, dout, beta, sums, valid, cumulative, heads: cutlass.Constexpr[int], tiles: cutlass.Constexpr[int], stream):
    gate_tiles(gate, query, key, dout, beta, sums, valid).launch(
        grid=(tiles, heads, 1),
        block=(WARPS * WARP, 1, 1),
        stream=stream,
    )
    cutoff_from_tiles(sums, valid, cumulative, heads, tiles).launch(
        grid=(1, 1, 1),
        block=(heads * WARP, 1, 1),
        stream=stream,
    )


def build_cutoff(gate, query, key, dout, beta, sums, valid, cu_seqlens, *, stream):
    """Compile the cutoff for one dense BF16 sequence.

    The caller uses safe-gate lower bound -5, Q/K L2 normalization, sigmoid
    beta, and query scale of magnitude at most 0.1. Gate bias and a terminal
    state seed are absent. Only the initial-state gradient is requested.
    With these conditions the omitted adjoint has Frobenius norm below
    1.88e-9 per head in real arithmetic. The caller owns the distinct scratch
    buffers and the returned int32 packed boundary.
    """
    buffers = (gate, query, key, dout, beta, sums, valid, cu_seqlens)
    layouts = tuple(probe(buffer) for buffer in buffers)
    shape = layouts[0][1]
    if len(shape) != 3:
        raise ValueError("gate must have shape [tokens, heads, 128]")
    tokens, heads, width = shape
    if width != WIDTH or not 1 <= heads <= WARP or not BLOCK_TOKENS <= tokens <= BLOCK_TOKENS * WARP or tokens % BLOCK_TOKENS:
        raise ValueError("cutoff requires one full sequence of 128-token tiles and at most 32 heads")
    tiles = tokens // BLOCK_TOKENS
    expected = ((shape, "bfloat16"),) * 4 + (
        ((tokens, heads), "bfloat16"),
        ((heads, tiles), "float32"),
        ((heads, tiles), "int32"),
        ((2,), "int32"),
    )
    for (pointer, actual, strides, dtype, device), (size, required_dtype) in zip(layouts, expected):
        compact = tuple(prod(size[i + 1 :]) for i in range(len(size)))
        if pointer % 16 or actual != size or strides not in (None, compact) or dtype != required_dtype or device != layouts[0][4]:
            raise ValueError("cutoff buffers require matching compact shapes, aligned storage and one device")
    return compile_cached(
        launch_guard,
        *(from_dlpack(buffer, assumed_align=16) for buffer in buffers),
        heads,
        tiles,
        cuda.CUstream(int(stream)),
        cache_key=repr((__name__, heads, tiles)),
        symbol="frost_kda_summary_cutoff_f16",
        options="--enable-tvm-ffi --opt-level 2",
    )


def run_cutoff(compiled, gate, query, key, dout, beta, sums, valid, cu_seqlens, *, stream):
    """Write both packed boundaries on the caller's stream."""
    cpp_launcher.launch(compiled, gate, query, key, dout, beta, sums, valid, cu_seqlens, cuda.CUstream(int(stream)))
