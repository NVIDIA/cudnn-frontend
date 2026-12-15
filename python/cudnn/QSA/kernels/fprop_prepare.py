# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Current-input safety flags, tile bounds, and exact packed key masks."""

import hashlib
from pathlib import Path

import cutlass
import cutlass.cute as cute
from cutlass import Int32, Int64, Float32, Uint32
from cutlass.cute.runtime import make_fake_compact_tensor, make_fake_stream
from cuda.bindings import driver as cuda

from cudnn._cutlass_compat import SmemAllocator
from cudnn.frost.compiled_cache import compile_cached, template_key
from .. import _metadata, _metadata_fast

DIGEST = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
FROST_SOURCE_DIGEST = DIGEST
TILE_M, MAX_SPAN = 128, 8192
MASK_WORDS = MAX_SPAN // 32  # a dense tile's widest key mask row
MAX_SCAN_BLOCKS = 512


@cute.kernel
def frost_qsa_scan_kv(k: cute.Tensor, v: cute.Tensor, partials: cute.Tensor):
    cute.arch.griddepcontrol_launch_dependents()
    tid = Int32(cute.arch.thread_idx()[0])
    block = Int32(cute.arch.block_idx()[0])
    nblocks = Int32(cute.arch.grid_dim()[0])
    exp_lo = cutlass.const_expr(0x7F80 if k.element_type == cutlass.BFloat16 else 0x7C00)
    exp_hi = cutlass.const_expr(exp_lo << 16)
    mask_lo = Uint32(exp_lo)
    mask_hi = Uint32(exp_hi)
    n_vec4 = Int64(k.shape[0]) // Int64(8)
    k_ptr = cute.make_ptr(Uint32, Int64(k.iterator.toint()), cutlass.AddressSpace.gmem, assumed_align=16)
    v_ptr = cute.make_ptr(Uint32, Int64(v.iterator.toint()), cutlass.AddressSpace.gmem, assumed_align=16)
    bad = Int32(0)
    stride = Int64(nblocks) * Int64(256)
    idx = Int64(block) * Int64(256) + Int64(tid)
    while idx < n_vec4:
        kv4 = cute.make_tensor(k_ptr + idx * Int64(4), cute.make_layout(4)).load()
        vv4 = cute.make_tensor(v_ptr + idx * Int64(4), cute.make_layout(4)).load()
        for lane_w in cutlass.range_constexpr(4):
            kw = Uint32(kv4[lane_w])
            vw = Uint32(vv4[lane_w])
            if ((kw & mask_lo) == mask_lo) or ((kw & mask_hi) == mask_hi) or ((vw & mask_lo) == mask_lo) or ((vw & mask_hi) == mask_hi):
                bad = Int32(1)
        idx = idx + stride
    tail = n_vec4 * Int64(8) + Int64(block) * Int64(256) + Int64(tid)
    if tail < k.shape[0]:
        kb = Float32(k[tail]).bitcast(Int32) & Int32(0x7F800000)
        vb = Float32(v[tail]).bitcast(Int32) & Int32(0x7F800000)
        if (kb == Int32(0x7F800000)) or (vb == Int32(0x7F800000)):
            bad = Int32(1)
    bad = cute.arch.warp_reduction_max(bad)
    scratch_smem = SmemAllocator().allocate_tensor(Int32, cute.make_layout(8), byte_alignment=16)
    if tid % 32 == 0:
        scratch_smem[tid // 32] = bad
    cute.arch.sync_threads()
    if tid == 0:
        acc = Int32(0)
        for w in cutlass.range_constexpr(8):
            acc = acc | scratch_smem[w]
        partials[block] = acc


frost_qsa_scan_kv.set_name_prefix("cudnn", remove_cutlass_symbol=True)


@cute.kernel
def frost_qsa_tile_bounds(lo: cute.Tensor, hi: cute.Tensor, partials: cute.Tensor, modes: cute.Tensor, ranges: cute.Tensor, n_partials: Int32):
    tid = Int32(cute.arch.thread_idx()[0])
    tile = Int32(cute.arch.block_idx()[0])
    row = tile * TILE_M + tid
    total = Int32(lo.shape[0])
    low, high = total, Int32(-1)
    if row < total:
        left = cute.math.max(lo[row], Int32(0))
        right = cute.math.min(hi[row], total - 1)
        if left <= right:
            low, high = left, right
    cute.arch.griddepcontrol_wait()
    bad = Int32(0)
    for index in cutlass.range(tid, n_partials, 128):
        bad = bad | partials[index]
    low = cute.arch.warp_reduction(low, lambda x, y: cute.math.min(x, y))
    high = cute.arch.warp_reduction_max(high)
    bad = cute.arch.warp_reduction_max(bad)
    scratch_smem = SmemAllocator().allocate_tensor(Int32, cute.make_layout(12), byte_alignment=4)
    if tid % 32 == 0:
        scratch_smem[tid // 32] = low
        scratch_smem[4 + tid // 32] = high
        scratch_smem[8 + tid // 32] = bad
    cute.arch.sync_threads()
    if tid == 0:
        left, right, unsafe = total, Int32(-1), Int32(0)
        for warp in cutlass.range_constexpr(4):
            left = cute.math.min(left, scratch_smem[warp])
            right = cute.math.max(right, scratch_smem[4 + warp])
            unsafe = unsafe | scratch_smem[8 + warp]
        begin, chunks = Int32(0), Int32(1)
        if left <= right:
            begin = left & Int32(-128)
            end = (right + 128) & Int32(-128)
            chunks = (end - begin) // 128
            if end - begin > MAX_SPAN:
                unsafe = Int32(1)
        modes[tile] = unsafe
        ranges[tile, 0], ranges[tile, 1] = begin, chunks
    cute.arch.griddepcontrol_launch_dependents()


frost_qsa_tile_bounds.set_name_prefix("cudnn", remove_cutlass_symbol=True)


MAX_SORT = 4096


@cute.kernel
def frost_qsa_schedule(modes: cute.Tensor, ranges: cute.Tensor, order: cute.Tensor):
    """Rank query tiles by descending dense work so the largest launch first."""
    cute.arch.griddepcontrol_wait()
    tid = Int32(cute.arch.thread_idx()[0])
    count = Int32(modes.shape[0])
    keys_smem = SmemAllocator().allocate_tensor(Int32, cute.make_layout(MAX_SORT), byte_alignment=16)
    if count <= Int32(MAX_SORT):
        for tile in cutlass.range(tid, count, 128):
            work = Int32(0)
            if modes[tile] == 0:
                work = ranges[tile, 1]
            keys_smem[tile] = work
        cute.arch.sync_threads()
        for tile in cutlass.range(tid, count, 128):
            mine = keys_smem[tile]
            rank = Int32(0)
            for other in cutlass.range(count):
                theirs = keys_smem[other]
                if (theirs > mine) or ((theirs == mine) and (other < tile)):
                    rank = rank + 1
            order[rank] = tile
    else:
        for tile in cutlass.range(tid, count, 128):
            order[tile] = tile
    cute.arch.griddepcontrol_launch_dependents()


frost_qsa_schedule.set_name_prefix("cudnn", remove_cutlass_symbol=True)


@cute.kernel
def frost_qsa_pack_bits(
    sel: cute.Tensor,
    lo: cute.Tensor,
    hi: cute.Tensor,
    bases: cute.Tensor,
    origins: cute.Tensor,
    first: cute.Tensor,
    last: cute.Tensor,
    bits: cute.Tensor,
    modes: cute.Tensor,
    ranges: cute.Tensor,
    ids: cute.Tensor,
    counts: cute.Tensor,
):
    # Release dense early when fast_compact does not follow. Dense waits before reading schedule and mask outputs.
    cute.arch.griddepcontrol_wait()
    if not _metadata._fast_scan(sel):
        cute.arch.griddepcontrol_launch_dependents()
    tid = cute.arch.thread_idx()[0]
    row = Int64(cute.arch.block_idx()[0]) * 4 + tid // 32
    lane = Int32(tid % 32)
    total = Int32(bits.shape[0])
    if row < bits.shape[0]:
        tile = Int32(row // TILE_M)
        if modes[tile] == 0:
            first_word = (ranges[tile, 0] // 128) * 4
            stop_word = first_word + ranges[tile, 1] * 4
            low = cute.math.max(lo[row], Int32(0))
            high = cute.math.min(hi[row], total - 1)
            origin, base = origins[row], bases[row]
            for word_index in cutlass.range(first_word + lane, stop_word, 32, unroll=1):
                word = Int32(0)
                key0 = Int32(word_index) * 32
                if (low <= high) and (high >= key0) and (low <= key0 + 31):
                    block0 = base + ((key0 - origin) >> 2)
                    for group in cutlass.range_constexpr(9):
                        block = block0 + group
                        if (block >= 0) and (block < sel.shape[1]):
                            if sel[row, Int64(block)] != 0:
                                key = origin + 4 * (block - base)
                                left = cute.math.max(cute.math.max(key, key0), cute.math.max(low, first[block]))
                                right = cute.math.min(cute.math.min(key + 3, key0 + 31), cute.math.min(high, last[block]))
                                if left <= right:
                                    mask = ((Int32(1) << (right - left + 1)) - 1) << (left - key0)
                                    word = word | mask
                bits[row, Int64(word_index - first_word)] = word
        elif not _metadata._fast_scan(sel):
            _metadata._compact_row(sel, lo, hi, first, last, ids, counts, row, lane)


frost_qsa_pack_bits.set_name_prefix("cudnn", remove_cutlass_symbol=True)


@cute.jit
def prepare(
    k,
    v,
    sel,
    lo,
    hi,
    bases,
    origins,
    first,
    last,
    partials,
    modes,
    ranges,
    bits,
    order,
    ids,
    counts,
    stream: cuda.CUstream,
):
    # Caller provides at least one Int32 partial slot. Integrated launches reserve MAX_SCAN_BLOCKS.
    scan_cap = cute.math.min(Int64(partials.shape[0]), Int64(MAX_SCAN_BLOCKS))
    scan_blocks = cute.math.min(Int64(cute.ceil_div(k.shape[0], 2048)), scan_cap)
    n_partials = Int32(scan_blocks)
    frost_qsa_scan_kv(k, v, partials).launch(grid=(scan_blocks, 1, 1), block=(256, 1, 1), stream=stream)
    tiles = Int64(cute.ceil_div(lo.shape[0], TILE_M))
    frost_qsa_tile_bounds(lo, hi, partials, modes, ranges, n_partials).launch(grid=(tiles, 1, 1), block=(128, 1, 1), stream=stream, use_pdl=True)
    frost_qsa_schedule(modes, ranges, order).launch(grid=(1, 1, 1), block=(128, 1, 1), stream=stream, use_pdl=True)
    frost_qsa_pack_bits(sel, lo, hi, bases, origins, first, last, bits, modes, ranges, ids, counts).launch(
        grid=(cute.ceil_div(bits.shape[0], 4), 1, 1), block=(128, 1, 1), stream=stream, use_pdl=True
    )
    if _metadata._fast_scan(sel):
        _metadata_fast.frost_qsa_fast_compact_host(sel, lo, hi, first, last, ids, counts, modes, stream)


def compile_kernel(arch):
    def tensor(dtype, shape, alignment=4):
        return make_fake_compact_tensor(dtype, shape, stride_order=tuple(reversed(range(len(shape)))), assumed_align=alignment)

    total, blocks, words, elems, pieces, tiles = (cute.sym_int64() for _ in range(6))
    kv = tensor(cutlass.BFloat16, (elems,), 16)
    row, span = tensor(Int32, (total,)), tensor(Int32, (blocks,))
    return compile_cached(
        prepare,
        kv,
        kv,
        tensor(cutlass.Uint8, (total, blocks), 1),
        row,
        row,
        row,
        row,
        span,
        span,
        tensor(Int32, (pieces,)),
        tensor(Int32, (tiles,)),
        tensor(Int32, (tiles, 2)),
        tensor(Int32, (total, words)),
        tensor(Int32, (tiles,)),
        tensor(Int32, (total, blocks)),
        row,
        make_fake_stream(use_tvm_ffi_env_stream=False),
        cache_key=template_key(globals(), {"arch": arch, "source": DIGEST, "metadata": _metadata.FROST_SOURCE_DIGEST}, "prepare"),
        symbol="qsa_hybrid_prepare",
        options=f"--enable-tvm-ffi --gpu-arch=sm_{arch}a",
    )
