# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The key-outer side of the hybrid MSA attention schedule: gather tiles and the combine of their partial results.

A diverted pair is one (token, KV head, 128-key block) that the token's window moved out of its union walk
(``route.py``). A gather tile is one block and up to 8 pairs of it, from any windows of the chunk: an M = 128 tile of 8
tokens x 16 query heads against the block's keys, every key visible to every row. Each row gets an exact single-block
softmax and writes a partial result to the pool: O normalized by its own sum (BF16) and its log2 sum-exp. A row's bytes
do not depend on which tile or CTA computed it. After the union walk has written every row's result over its remaining
blocks into ``out`` / ``lse``, ``combine`` merges a row's union result and its partials, in that order (partials by
ascending rank), into ``out`` / ``lse``.

Windows run in chunks so that one pool serves them all: one cooperative kernel, ``divert``, with one persistent CTA
per SM, takes every chunk that has diverted pairs (the planner counted them; the others cost nothing) through three
phases, with a grid sync after the first two:

1. index: a warpgroup per (window, KV head) writes a record per diverted pair (the token, its pool slot) in the
   window's (block, token) order, and for every block the window diverted a word into a (KV head, bucket, window)
   table tagged with the chunk: where the block's pairs start and how many there are, and writes each diverted block's
   key start.
2. gather: each CTA takes (KV head, bucket) items in turn: every pair of that block in the chunk's windows, cut into
   tiles of 8 rows (only an item's last tile is short), so K and V load once per item. Warp roles: 0-3 and 4-7
   softmax of the even and odd tiles, 8-11 epilogue, 12 MMA issue, 13 TMA loads, 14 scheduler (items, and their tiles
   into a shared ring). Q, K/V, S/P and O are double-buffered, so a tile's QK overlaps the previous tile's softmax and
   its PV the previous tile's epilogue; the two softmax warpgroups overlap each other's tiles.
3. combine: each half of a CTA merges the rows of a (group, KV head) that have partial results. The next chunk's
   gather rewrites the pool only after the next index sync.

The table, the records and the pool are rewritten for every chunk by other CTAs of the same kernel, so they are read
with volatile loads (L2), never through the read-only cache.

A document's blocks are numbered ``bucket = key_base // 128 + root + block`` (``root`` the document's first segment),
which keeps different documents' blocks apart without reading the offsets on the host.

Pool: per (window of the chunk, KV head) ``MAX_PAIRS`` slots; a token's partials take consecutive slots in rank order
after those of the window's earlier tokens. Slot ``s`` holds O at ``pool[s * 2048 :]`` chunk-major (``[16 chunks of 8
dims][16 heads][8]`` BF16) and the log2 sum-exp at ``pool_lse[s * 16 + head]``.

Gather shared memory: Q (2 x 32 KB, refilled by TMA after the tile's QK completed), K and V (2 x 32 KB each, refilled
per item after the previous item's last PV completed), the tile ring (refilled by the scheduler after the epilogue read
the entry and released it with ``consume_then_arrive``), the softmax statistics (2 x 128 rows, rewritten after the
epilogue released the buffer). Tensor memory: two (S/P, O) buffers of 128 + 128 columns; ``_O_FREE`` releases a
buffer's O and statistics after the epilogue read them. Registers: during the gather each warpgroup sets its budget in
its own branch (``setmaxnreg``): 128 for the softmax, 192 for the epilogue (a row's 128 O values), 64 for the issue
warps; every warpgroup is back at 128 for the other phases.
"""

import cutlass
import cutlass.cute as cute
from cutlass import BFloat16, Float32, Int32, Int64, Uint32
from cutlass.experimental import cuda as cuda_exp
from cutlass.experimental import primitives as prims

from cudnn.frost.tile_dsl.consume import consume_then_arrive, release_zero
from cudnn.frost.tile_dsl.pointwise import exp2_emul_pair

from .attend import _O_PACK, _O_PIECE
from .common import _BOX, _BOX_ELEMS, _GROUP, _LN_2, _TILE, _TOKENS, _WINDOW_GROUPS, _WINDOW_TOKENS, _descriptor, _max3, _pack_bf16, _wait
from .route import _BASE, _K, _MAX_PAIRS, _PAIR_LIST, _PAIR_TOKEN_SHIFT, _TILE_LIST, nibble_sum, token_offset

MAX_PAIRS = _MAX_PAIRS


POOL_ELEMS = _GROUP * _TILE


# A pair record, Int32 words: the token, its pool slot.
PAIR_WORDS = 2


# A ring entry, Int32 words: key start, count | KV head << 8, unused, flags, the rows' tokens, the rows' pool slots.
_ENTRY_WORDS = 32


_ENTRY_TOKENS, _ENTRY_SLOTS = 4, 4 + 8


# Block table word: chunk tag << 19 | the block's first pair in the window's pair list << 8 | its pair count (<= 128).
_TAG_SHIFT, _FIRST_SHIFT = 19, 8


_FLAG_NEW, _FLAG_LAST = 1, 2


_RING = 32


_BATCH = 8


# Windows of one chunk: lanes w and w + 32 of the scheduler warp read their table words.
_CHUNK_WINDOWS = 64


# Counters per chunk (zero at launch): the gather's item counter, the pair total (the planner's), the combine's item
# counter; after every chunk's, the grid-sync counter.
_GATHER_ITEMS, PAIR_TOTAL, _COMBINE_ITEMS, CHUNK_COUNTERS = 0, 1, 2, 3


# Named barriers of the two combine halves of a CTA (0 is the CTA barrier).
_HALF_BARRIER = 1


_PAIR_BLOCK_SHIFT = 11


_LOG2_E = 1.4426950408889634


# Gather mbarriers: pairs per stage or buffer, then the ring's full and empty barriers.
_Q_FULL, _Q_EMPTY, _KV_FULL, _KV_EMPTY, _S_FULL, _P_FULL, _O_FULL, _O_FREE = 0, 2, 4, 6, 8, 10, 12, 14


_RING_FULL = 16


_RING_EMPTY = _RING_FULL + _RING


_BARRIERS = _RING_EMPTY + _RING


# Warp roles: 0-3 softmax of even tiles, 4-7 of odd tiles, 8-11 epilogue, then one warp each.
_SOFTMAX_WARPS, _EPILOGUE, _MMA, _LOADS, _SCHEDULER = 4, 8, 12, 13, 14


GATHER_THREADS = 32 * 16


# Registers per thread after ``setmaxnreg``: the epilogue holds a row's 128 O values; the issue warps hold little.
_EPILOGUE_REGISTERS, _ISSUE_REGISTERS, _UNIFORM_REGISTERS = 192, 64, 128


# Tensor memory column of P for keys 64-127, relative to the tile's S/P buffer: P of keys 0-63 overwrites columns 0-31
# and P of keys 64-127 columns 64-95, each after the softmax read the scores it covers.
_P_HIGH = 64


_TMEM_COLUMNS = 512


# Softmax pairs (of the 32 per 64-key half) whose exp2 runs on the FMA pipe (``exp2_emul_pair``, relative error < 1e-4,
# far below P's BF16 rounding); the rest use MUFU.EX2, whose throughput alone would otherwise bound a tile.
_EMULATED_PAIRS = frozenset(pair for pair in range(32) if pair % 8 in (1, 4, 6))


@cute.jit
def q_token_map(ptr, total_q, q_heads: cutlass.Constexpr):
    """Q of one token's 16 heads, one 64-dimension half: box ``[64, 16, 1, 1]``."""
    return cuda_exp.create_tensor_map_tiled(
        global_address=ptr.toint(),
        dtype=BFloat16,
        global_dims=[_BOX, q_heads, total_q, 2],
        global_strides=[16, q_heads * 16, 8],
        box_dims=[_BOX, _GROUP, 1, 1],
        interleave=cuda_exp.TensorMapInterleave.none,
        swizzle=cuda_exp.TensorMapSwizzle.s128b,
        oob_fill=cuda_exp.TensorMapFloatOOBFill.none,
    )


@cute.jit
def block_map(ptr, total_k, kv_heads: cutlass.Constexpr):
    """K or V of one 128-key block of one KV head: box ``[64, 128, 2]`` (both 64-dimension halves)."""
    return cuda_exp.create_tensor_map_tiled(
        global_address=ptr.toint(),
        dtype=BFloat16,
        global_dims=[_BOX, total_k, 2 * kv_heads],
        global_strides=[16 * kv_heads, 8],
        box_dims=[_BOX, _TILE, 2],
        interleave=cuda_exp.TensorMapInterleave.none,
        swizzle=cuda_exp.TensorMapSwizzle.s128b,
        oob_fill=cuda_exp.TensorMapFloatOOBFill.none,
    )


@cute.jit
def _route(routes, window, head, windows, route_stride: cutlass.Constexpr):
    return cute.make_tensor(routes + (Int64(head) * windows + window) * route_stride, cute.make_layout(route_stride))


@cute.jit
def _meta(metas, window, head, windows, meta_stride: cutlass.Constexpr, meta_offset: cutlass.Constexpr):
    """(first token, segment end, key base, root segment) of a window."""
    meta = metas + (Int64(head) * windows + window) * meta_stride + meta_offset
    return Int32((meta + 0).load()), Int32((meta + 1).load()), Int32((meta + 2).load()), Int32((meta + 4).load())


@cute.jit
def _pair_block(route, tile):
    first = Int32(Uint32(route[_TILE_LIST + tile]) >> Uint32(4))
    return Int32(Uint32(route[_PAIR_LIST + first]) >> Uint32(_PAIR_BLOCK_SHIFT))


# ---------------------------------------------------------------------------------------------------------------------
# index
# ---------------------------------------------------------------------------------------------------------------------


@cute.jit
def _index_window(
    metas,
    routes,
    records,
    table,
    windows,
    first_window,
    local,
    head,
    tid,
    width,
    buckets,
    tag,
    kv_heads: cutlass.Constexpr,
    meta_stride: cutlass.Constexpr,
    meta_offset: cutlass.Constexpr,
    route_stride: cutlass.Constexpr,
):
    """128 threads index one (window of the chunk, KV head): a record per diverted pair, and per diverted block its
    table word and key start."""
    window = first_window + local
    route = _route(routes, window, head, windows, route_stride)
    tiles = Int32(route[0])
    pairs = Int32(route[1])
    first_token, _, key_base, root = _meta(metas, window, head, windows, meta_stride, meta_offset)
    bucket_base = key_base // _TILE + root
    slot_base = (local * kv_heads + head) * MAX_PAIRS
    record_base = Int64(slot_base) * PAIR_WORDS
    key_starts = Int64(width) * kv_heads * MAX_PAIRS * PAIR_WORDS
    for position in cutlass.range(tid, pairs, 128):
        pair = Uint32(route[_PAIR_LIST + position])
        token = Int32((pair >> Uint32(_PAIR_TOKEN_SHIFT)) & Uint32(_WINDOW_TOKENS - 1))
        vec = cutlass.Array(Int32, PAIR_WORDS)
        vec[0] = first_token + token
        vec[1] = slot_base + token_offset(route, token) + Int32(pair & Uint32(15))
        (records.iterator.raw_ptr() + record_base + Int64(position) * PAIR_WORDS).store(vec.load(vector_size=PAIR_WORDS), alignment=8)
    # A block's tiles are consecutive in the tile list: the first of each run writes the block's table word.
    for tile in cutlass.range(tid, tiles, 128):
        block = _pair_block(route, tile)
        starts = Int32(1)
        if tile > 0:
            starts = Int32(cutlass.select_(_pair_block(route, tile - 1) != block, Int32(1), Int32(0)))
        if starts != 0:
            last = tile
            scanning = Int32(1)
            while scanning != 0:
                if last + 1 < tiles:
                    if _pair_block(route, last + 1) == block:
                        last = last + 1
                    else:
                        scanning = Int32(0)
                else:
                    scanning = Int32(0)
            first = Int32(Uint32(route[_TILE_LIST + tile]) >> Uint32(4))
            last_word = Uint32(route[_TILE_LIST + last])
            count = Int32(last_word >> Uint32(4)) + Int32(last_word & Uint32(15)) + 1 - first
            entry = (Int64(head) * buckets + bucket_base + block) * width + local
            table[entry] = (tag << _TAG_SHIFT) | (first << _FIRST_SHIFT) | count
            # Every window and head of the block writes the same key start.
            records[key_starts + bucket_base + block] = key_base + block * _TILE


# ---------------------------------------------------------------------------------------------------------------------
# gather
# ---------------------------------------------------------------------------------------------------------------------


@cute.jit
def _ring_entry(ring, entry):
    return ring.subview(entry * _ENTRY_WORDS)


@cute.jit
def _scheduler(ring, windows, bars, records, table, counter, items, buckets, width, tag, lane, kv_heads: cutlass.Constexpr):
    """Take items until none is left; cut each item's pairs (its windows' pairs in window order) into tiles of 8 rows,
    copy them into the ring in order, flagging an item's first and last tile; end with two entries of count 0.

    ``windows`` (shared): per window of the chunk, the inclusive prefix of the item's pair counts, then the record index
    of the item's pair at position 0 of that window's range, so pair ``g`` of the item is record ``base[w] + g``."""
    key_starts = Int64(width) * kv_heads * MAX_PAIRS * PAIR_WORDS
    # The table and the records are rewritten for every chunk by other CTAs of this kernel: volatile loads (L2), never a
    # stale read-only-cache line.
    sequence = Int32(0)
    tile = Int32(0)
    taking = Int32(1)
    while taking != 0:
        claimed = Int32(0)
        if lane == 0:
            claimed = cute.arch.atomic_add(counter, Int32(1))
        item = cute.arch.shuffle_sync(claimed, 0)
        if item >= items:
            taking = Int32(0)
        else:
            head = item % kv_heads
            bucket = item // kv_heads
            row = (Int64(head) * buckets + bucket) * width
            total = Int32(0)
            for part in cutlass.range_constexpr(2):
                window_local = lane + 32 * part
                word = Int32(0)
                if window_local < width:
                    word = (table.iterator.raw_ptr() + row + window_local).load(is_volatile=True)
                valid = (word >> _TAG_SHIFT) == tag
                count = Int32(cutlass.select_(valid, word & 255, Int32(0)))
                first = (word >> _FIRST_SHIFT) & 2047
                running = count
                for step in cutlass.range_constexpr(5):
                    reach = 1 << step
                    previous = cute.arch.shuffle_sync_up(running, reach, mask_and_clamp=0)
                    running = Int32(cutlass.select_(lane >= reach, running + previous, running))
                windows[window_local] = total + running
                windows[_CHUNK_WINDOWS + window_local] = (window_local * kv_heads + head) * MAX_PAIRS + first - (total + running - count)
                total = total + cute.arch.shuffle_sync(running, 31)
            cute.arch.sync_warp()
            key_start = Int32(0)
            if total > 0:
                key_start = (records.iterator.raw_ptr() + key_starts + bucket).load(is_volatile=True)
            tiles = (total + _TOKENS - 1) // _TOKENS
            # Each 8 lanes fill one tile's rows: 4 tiles per batch.
            member = lane // _TOKENS
            row_token = lane % _TOKENS
            for start in cutlass.range(0, tiles, 32 // _TOKENS):
                batch = cutlass.min(Int32(32 // _TOKENS), tiles - start)
                tile_of_item = start + member
                count = cutlass.min(Int32(_TOKENS), total - tile_of_item * _TOKENS)
                token = Int32(0)
                slot = Int32(0)
                if member < batch:
                    # Rows past the tile's count repeat its last pair (their Q loads are valid; nothing stores them).
                    position = tile_of_item * _TOKENS + cutlass.min(Int32(row_token), count - 1)
                    window_index = Int32(0)
                    for step in cutlass.range_constexpr(6):
                        reach = _CHUNK_WINDOWS >> (step + 1)
                        if windows[window_index + reach - 1] <= position:
                            window_index = window_index + reach
                    record = Int64(windows[_CHUNK_WINDOWS + window_index] + position) * PAIR_WORDS
                    loaded = (records.iterator.raw_ptr() + record).load(count=PAIR_WORDS, alignment=8, is_volatile=True)
                    token = loaded[0]
                    slot = loaded[1]
                if lane == 0:
                    for member_wait in cutlass.range(batch):
                        ring_position = tile + member_wait
                        if ring_position >= _RING:
                            _wait(bars.subview(_RING_EMPTY + ring_position % _RING), ((ring_position // _RING) - 1) & 1)
                cute.arch.sync_warp()
                if member < batch:
                    entry = _ring_entry(ring, (tile + member) % _RING)
                    entry[_ENTRY_TOKENS + row_token] = token
                    entry[_ENTRY_SLOTS + row_token] = slot
                    if row_token == 0:
                        flags = (sequence & 3) << 2
                        if tile_of_item == 0:
                            flags = flags | _FLAG_NEW
                        if tile_of_item == tiles - 1:
                            flags = flags | _FLAG_LAST
                        entry[0] = key_start
                        entry[1] = count | (head << 8)
                        entry[3] = flags
                cute.arch.sync_warp()
                if lane < batch:
                    prims.mbarrier_arrive(bars.subview(_RING_FULL + (tile + lane) % _RING))
                tile = tile + batch
            if total > 0:
                sequence = sequence + 1
            # The next item's prefix overwrites ``windows``; every lane's searches above are done.
            cute.arch.sync_warp()
    # Two end entries: each softmax warpgroup reads every other entry.
    for end in cutlass.range_constexpr(2):
        position = tile + end
        if lane == 0:
            if position >= _RING:
                _wait(bars.subview(_RING_EMPTY + position % _RING), ((position // _RING) - 1) & 1)
            _ring_entry(ring, position % _RING)[1] = Int32(0)
        cute.arch.sync_warp()
        if lane == 0:
            prims.mbarrier_arrive(bars.subview(_RING_FULL + position % _RING))


@cute.jit
def _next_record(ring, bars, tile):
    """Wait for ring entry of ``tile``; returns the entry, its tile count (0 at the end) and the header words."""
    position = tile % _RING
    _wait(bars.subview(_RING_FULL + position), (tile // _RING) & 1)
    entry = _ring_entry(ring, position)
    return entry, entry[1] & 255, entry[1] >> 8, entry[3]


@cute.jit
def _loads(sq, sk, sv, ring, bars, q_map, k_map, v_map):
    tile = Int32(0)
    item = Int32(-1)
    going = Int32(1)
    while going != 0:
        entry, count, head, flags = _next_record(ring, bars, tile)
        if count == 0:
            going = Int32(0)
        else:
            if (flags & _FLAG_NEW) != 0:
                item = item + 1
                stage = item & 1
                if item >= 2:
                    _wait(bars.subview(_KV_EMPTY + stage), ((item >> 1) - 1) & 1)
                if prims.elect_sync():
                    prims.mbarrier_arrive_expect_tx(bars.subview(_KV_FULL + stage), 8 * _BOX_ELEMS)
                    coords = (0, entry[0], head * 2)
                    prims.cp_async_bulk_tensor_shared_cta_global(sk.subview(stage * 2 * _BOX_ELEMS), k_map, coords, bars.subview(_KV_FULL + stage))
                    prims.cp_async_bulk_tensor_shared_cta_global(sv.subview(stage * 2 * _BOX_ELEMS), v_map, coords, bars.subview(_KV_FULL + stage))
            buffer = tile & 1
            if tile >= 2:
                _wait(bars.subview(_Q_EMPTY + buffer), ((tile >> 1) - 1) & 1)
            if prims.elect_sync():
                prims.mbarrier_arrive_expect_tx(bars.subview(_Q_FULL + buffer), 4 * _BOX_ELEMS)
                for row_token in cutlass.range_constexpr(_TOKENS):
                    token = entry[_ENTRY_TOKENS + row_token]
                    for half in cutlass.range_constexpr(2):
                        prims.cp_async_bulk_tensor_shared_cta_global(
                            sq.subview(buffer * 2 * _BOX_ELEMS + half * _BOX_ELEMS + row_token * _GROUP * _BOX),
                            q_map,
                            (0, head * _GROUP, token, half),
                            bars.subview(_Q_FULL + buffer),
                        )
            tile = tile + 1


@cute.jit
def _issue_qk(score, query, key, instruction, done):
    """S = Q K^T over the 128 dimensions, both operands K-major with 64-dimension halves 16 KB apart."""
    if prims.elect_sync():
        for depth in cutlass.range_constexpr(8):
            offset = (depth // 4) * _BOX_ELEMS * 2 + (depth % 4) * 32
            prims.tcgen05_mma(
                prims.Tcgen05MMAKind.F16,
                prims.CTAGroup.CTA_1,
                score,
                query.advance_start_address(offset),
                key.advance_start_address(offset),
                instruction,
                depth != 0,
            )
        prims.tcgen05_commit(done, group=prims.CTAGroup.CTA_1)


@cute.jit
def _issue_pv(out, probabilities, value, instruction, done):
    """O = P V over the 128 keys; P in tensor memory (16 keys per 8 columns; keys 64-127 at ``_P_HIGH``), V MN-major."""
    if prims.elect_sync():
        for depth in cutlass.range_constexpr(8):
            column = depth * 8 if depth < 4 else _P_HIGH + (depth - 4) * 8
            prob = prims.TmemAddr.from_row_col(probabilities.row_id, probabilities.col_id + column).as_ptr(BFloat16)
            prims.tcgen05_mma(
                prims.Tcgen05MMAKind.F16,
                prims.CTAGroup.CTA_1,
                out,
                prob,
                value.advance_start_address(depth * 16 * _BOX * 2),
                instruction,
                depth != 0,
            )
        prims.tcgen05_commit(done, group=prims.CTAGroup.CTA_1)


@cute.jit
def _issue_scores(base, sq, sk, bars, tile, stage, instruction):
    """QK of ``tile`` into its buffer, once its Q is loaded and the PV that last read the buffer completed."""
    buffer = tile & 1
    phase = (tile >> 1) & 1
    score = prims.TmemAddr.from_row_col(base.row_id, base.col_id + buffer * _TILE)
    _wait(bars.subview(_Q_FULL + buffer), phase)
    if tile >= 2:
        _wait(bars.subview(_O_FULL + buffer), phase ^ 1)
    prims.tcgen05_fence(prims.Tcgen05Fence.AFTER_THREAD_SYNC)
    query = _descriptor(sq.subview(buffer * 2 * _BOX_ELEMS), 128)
    key = _descriptor(sk.subview(stage * 2 * _BOX_ELEMS), 128)
    _issue_qk(score.as_ptr(Float32), query, key, instruction, bars.subview(_S_FULL + buffer))
    if prims.elect_sync():
        prims.tcgen05_commit(bars.subview(_Q_EMPTY + buffer), group=prims.CTAGroup.CTA_1)


@cute.jit
def _mma(base, sq, sk, sv, ring, bars):
    """QK of tile t + 1 is issued before PV of tile t waits for its P, so the softmax of one tile overlaps the scores of
    the next."""
    qk = prims.Tcgen05InstrDesc.build(a_dtype=BFloat16, b_dtype=BFloat16, c_dtype=Float32, m_dim=_TILE, n_dim=_TILE, a_major=0, b_major=0)
    pv = prims.Tcgen05InstrDesc.build(a_dtype=BFloat16, b_dtype=BFloat16, c_dtype=Float32, m_dim=_TILE, n_dim=_TILE, a_major=0, b_major=1)
    item = Int32(-1)
    _, count, _, flags = _next_record(ring, bars, Int32(0))
    if count != 0:
        item = Int32(0)
        _wait(bars.subview(_KV_FULL), 0)
        _issue_scores(base, sq, sk, bars, Int32(0), Int32(0), qk)
    tile = Int32(0)
    going = Int32(cutlass.select_(count != 0, Int32(1), Int32(0)))
    while going != 0:
        stage = item & 1
        last = (flags & _FLAG_LAST) != 0
        # The next tile's scores.
        _, next_count, _, next_flags = _next_record(ring, bars, tile + 1)
        if next_count != 0:
            if (next_flags & _FLAG_NEW) != 0:
                item = item + 1
                _wait(bars.subview(_KV_FULL + (item & 1)), (item >> 1) & 1)
            _issue_scores(base, sq, sk, bars, tile + 1, item & 1, qk)
        # This tile's PV.
        buffer = tile & 1
        phase = (tile >> 1) & 1
        _wait(bars.subview(_P_FULL + buffer), phase)
        if tile >= 2:
            _wait(bars.subview(_O_FREE + buffer), phase ^ 1)
        prims.tcgen05_fence(prims.Tcgen05Fence.AFTER_THREAD_SYNC)
        score = prims.TmemAddr.from_row_col(base.row_id, base.col_id + buffer * _TILE)
        output = prims.TmemAddr.from_row_col(base.row_id, base.col_id + 2 * _TILE + buffer * _TILE).as_ptr(Float32)
        value = _descriptor(sv.subview(stage * 2 * _BOX_ELEMS), _BOX_ELEMS * 2)
        _issue_pv(output, score, value, pv, bars.subview(_O_FULL + buffer))
        if last:
            if prims.elect_sync():
                prims.tcgen05_commit(bars.subview(_KV_EMPTY + stage), group=prims.CTAGroup.CTA_1)
        flags = next_flags
        tile = tile + 1
        if next_count == 0:
            going = Int32(0)


@cute.jit
def _row_peak(row_band, column):
    """Maximum of a row's 64 scores at ``column``."""
    raw = prims.tcgen05_ld("32x32b", prims.TmemAddr.from_row_col(row_band, column).as_ptr(Float32), num=64)
    prims.tcgen05_wait(prims.Tcgen05Wait.LOAD)
    peaks = cutlass.Array(Float32, 4)
    for part in cutlass.range_constexpr(4):
        peaks[part] = Float32(float("-inf"))
    for group in cutlass.range_constexpr(8):
        for part in cutlass.range_constexpr(4):
            item = group * 8 + part
            peaks[part] = _max3(peaks[part], raw[item], raw[item + 4])
    return cute.arch.fmax(cute.arch.fmax(peaks[0], peaks[1]), cute.arch.fmax(peaks[2], peaks[3]))


@cute.jit
def _row_probabilities(row_band, column, target, scale, shift):
    """P = 2^(S * scale + shift) of a row's 64 scores at ``column``, BF16 into the 32 columns at ``target``; returns
    their sum."""
    raw = prims.tcgen05_ld("32x32b", prims.TmemAddr.from_row_col(row_band, column).as_ptr(Float32), num=64)
    prims.tcgen05_wait(prims.Tcgen05Wait.LOAD)
    packed = cutlass.Array(Int32, 32)
    sums = [Float32(0.0), Float32(0.0), Float32(0.0), Float32(0.0)]
    for pack in cutlass.range_constexpr(16):
        item = pack * 4
        a, b = cute.arch.fma_packed_f32x2((raw[item], raw[item + 1]), (scale, scale), (shift, shift))
        c, d = cute.arch.fma_packed_f32x2((raw[item + 2], raw[item + 3]), (scale, scale), (shift, shift))
        if cutlass.const_expr(pack * 2 in _EMULATED_PAIRS):
            a, b = exp2_emul_pair(a, b)
        else:
            a, b = cute.math.exp2(a, fastmath=True), cute.math.exp2(b, fastmath=True)
        if cutlass.const_expr(pack * 2 + 1 in _EMULATED_PAIRS):
            c, d = exp2_emul_pair(c, d)
        else:
            c, d = cute.math.exp2(c, fastmath=True), cute.math.exp2(d, fastmath=True)
        packed[pack * 2], packed[pack * 2 + 1] = _pack_bf16(a, b), _pack_bf16(c, d)
        sums[0], sums[1] = cute.arch.add_packed_f32x2((sums[0], sums[1]), (a, b))
        sums[2], sums[3] = cute.arch.add_packed_f32x2((sums[2], sums[3]), (c, d))
    prims.tcgen05_st("32x32b", prims.TmemAddr.from_row_col(row_band, target).as_ptr(Float32), packed.load(vector_size=32))
    return (sums[0] + sums[1]) + (sums[2] + sums[3])


@cute.jit
def _softmax(base, ring, bars, statistics, tid, warp, scale):
    """Every other tile (warps 0-3 the even ones, 4-7 the odd ones), so one tile's softmax overlaps the next one's;
    a row in two 64-key passes (scores reloaded from tensor memory) to fit the register budget."""
    row = tid % _TILE
    row_band = base.row_id + (warp % _SOFTMAX_WARPS) * 32
    tile = warp // _SOFTMAX_WARPS
    going = Int32(1)
    while going != 0:
        _, count, _, _ = _next_record(ring, bars, tile)
        if count == 0:
            going = Int32(0)
        else:
            buffer = tile & 1
            phase = (tile >> 1) & 1
            if tile >= 2:
                # The epilogue two tiles back read this buffer's statistics.
                _wait(bars.subview(_O_FREE + buffer), phase ^ 1)
            _wait(bars.subview(_S_FULL + buffer), phase)
            prims.tcgen05_fence(prims.Tcgen05Fence.AFTER_THREAD_SYNC)
            column = base.col_id + buffer * _TILE
            peak = cute.arch.fmax(_row_peak(row_band, column), _row_peak(row_band, column + 64)) * scale
            high = _row_probabilities(row_band, column + 64, column + _P_HIGH, scale, -peak)
            low = _row_probabilities(row_band, column, column, scale, -peak)
            statistics[buffer * 2 * _TILE + row] = peak
            statistics[buffer * 2 * _TILE + _TILE + row] = low + high
            prims.tcgen05_wait(prims.Tcgen05Wait.STORE)
            prims.tcgen05_fence(prims.Tcgen05Fence.BEFORE_THREAD_SYNC)
            cute.arch.sync_warp()
            if prims.elect_sync():
                prims.mbarrier_arrive(bars.subview(_P_FULL + buffer))
            tile = tile + 2


@cute.jit
def _epilogue(base, ring, bars, statistics, pool_words, pool_lse, tid, warp, rz):
    row = tid - _EPILOGUE * 32
    row_band = base.row_id + (warp - _EPILOGUE) * 32
    row_token = row // _GROUP
    head = row % _GROUP
    tile = Int32(0)
    going = Int32(1)
    while going != 0:
        entry, count, _, _ = _next_record(ring, bars, tile)
        if count == 0:
            going = Int32(0)
        else:
            header = entry[1]
            slot_word = entry[_ENTRY_SLOTS + cutlass.min(Int32(row_token), count - 1)]
            buffer = tile & 1
            phase = (tile >> 1) & 1
            _wait(bars.subview(_O_FULL + buffer), phase)
            _wait(bars.subview(_P_FULL + buffer), phase)
            prims.tcgen05_fence(prims.Tcgen05Fence.AFTER_THREAD_SYNC)
            # The loads, MMA and softmax roles read this entry before the tile's PV and P: release it to the scheduler.
            consume_then_arrive(bars.subview(_RING_EMPTY + tile % _RING), [header, slot_word], rz, pred=prims.elect_sync())
            peak = statistics[buffer * 2 * _TILE + row]
            mass = statistics[buffer * 2 * _TILE + _TILE + row]
            loaded = []
            for piece in cutlass.range_constexpr(_TILE // _O_PIECE):
                column = base.col_id + 2 * _TILE + buffer * _TILE + piece * _O_PIECE
                loaded.append(prims.tcgen05_ld("32x32b", prims.TmemAddr.from_row_col(row_band, column).as_ptr(Float32), num=_O_PIECE))
            prims.tcgen05_wait(prims.Tcgen05Wait.LOAD)
            prims.tcgen05_fence(prims.Tcgen05Fence.BEFORE_THREAD_SYNC)
            # O is in registers once the wait returns; the statistics are shared-memory loads, which the release has to
            # read first (Rule 11).
            consume_then_arrive(bars.subview(_O_FREE + buffer), [peak, mass], rz, pred=prims.elect_sync())
            if row_token < count:
                slot = Int64(slot_word)
                inverse = cute.arch.rcp_approx(mass)
                (pool_lse + slot * _GROUP + head).store(peak + cute.math.log2(mass, fastmath=True))
                for piece in cutlass.range_constexpr(_TILE // _O_PIECE):
                    values = loaded[piece]
                    for chunk in cutlass.range_constexpr(_O_PIECE // _O_PACK):
                        vec = cutlass.Array(Int32, _O_PACK // 2)
                        for item in cutlass.range_constexpr(_O_PACK // 2):
                            index_in_piece = chunk * _O_PACK + item * 2
                            even, odd = cute.arch.mul_packed_f32x2((values[index_in_piece], values[index_in_piece + 1]), (inverse, inverse))
                            vec[item] = _pack_bf16(even, odd)
                        dim_chunk = piece * (_O_PIECE // _O_PACK) + chunk
                        word = slot * (POOL_ELEMS // 2) + dim_chunk * _GROUP * (_O_PACK // 2) + head * (_O_PACK // 2)
                        (pool_words.raw_ptr() + word).store(vec.load(vector_size=_O_PACK // 2), alignment=16)
            tile = tile + 1


@cute.jit
def _grid_sync(counter, target, tid):
    """Wait until every CTA of the cooperative grid arrived here; ``target`` is the CTA count times the number of
    grid syncs so far. A CTA's writes before it are visible to every CTA after it."""
    prims.barrier_cta_sync(0)
    if tid == 0:
        cute.arch.fence_acq_rel_gpu()
        cute.arch.atomic_add(counter, Int32(1), sem="release", scope="gpu")
        while cute.arch.atomic_add(counter, Int32(0), sem="acquire", scope="gpu") < target:
            pass
        cute.arch.fence_acq_rel_gpu()
    prims.barrier_cta_sync(0)


@cute.kernel
def divert(
    q_map: cutlass.GridConstant[cuda_exp.TensorMap],
    k_map: cutlass.GridConstant[cuda_exp.TensorMap],
    v_map: cutlass.GridConstant[cuda_exp.TensorMap],
    metas: cute.Pointer,
    routes: cute.Pointer,
    records: cute.Tensor,
    table: cute.Tensor,
    counters: cute.Tensor,
    pool: cute.Pointer,
    pool_lse: cute.Pointer,
    output: cute.Pointer,
    lse: cute.Pointer,
    windows: Int32,
    width: Int32,
    buckets: Int32,
    scale: Float32,
    kv_heads: cutlass.Constexpr,
    q_heads: cutlass.Constexpr,
    meta_stride: cutlass.Constexpr,
    meta_offset: cutlass.Constexpr,
    route_stride: cutlass.Constexpr,
    rz_arg: Int32,
):
    """One cooperative persistent CTA per SM over every chunk with diverted pairs (module docstring): index, grid sync,
    gather, grid sync, combine. A chunk without pairs (the planner's count) is skipped by every CTA alike."""
    rz = release_zero(rz_arg)
    tid, _, _ = cute.arch.thread_idx()
    cta, _, _ = cute.arch.block_idx()
    ctas, _, _ = cute.arch.grid_dim()
    warp = cute.arch.warp_idx()
    lane = tid % 32
    smem = cutlass.AddressSpace.smem
    sq = cutlass.Array(BFloat16, 4 * _BOX_ELEMS, space=smem, alignment=1024)
    sk = cutlass.Array(BFloat16, 4 * _BOX_ELEMS, space=smem, alignment=1024)
    sv = cutlass.Array(BFloat16, 4 * _BOX_ELEMS, space=smem, alignment=1024)
    ring = cutlass.Array(Int32, _RING * _ENTRY_WORDS, space=smem, alignment=16)
    prefix = cutlass.Array(Int32, 2 * _CHUNK_WINDOWS, space=smem, alignment=16)
    statistics = cutlass.Array(Float32, 4 * _TILE, space=smem, alignment=16)
    bars = cutlass.Array(cutlass.Int64, _BARRIERS, space=smem, alignment=8)
    tmem = cutlass.Array(Int32, 1, space=smem)
    claimed = cutlass.Array(Int32, 2, space=smem, alignment=8)
    chunks = (windows + width - 1) // width
    sync_counter = counters.iterator + CHUNK_COUNTERS * chunks
    pool_words = cute.recast_ptr(pool, dtype=Int32)
    output_words = cute.recast_ptr(output, dtype=Int32)
    if warp == 0:
        prims.tcgen05_alloc(tmem, _TMEM_COLUMNS, group=prims.CTAGroup.CTA_1)
        prims.tcgen05_relinquish_alloc_permit(group=prims.CTAGroup.CTA_1)
    prims.barrier_cta_sync(0)
    base = prims.TmemAddr(tmem[0])
    syncs = Int32(0)
    for chunk in cutlass.range(chunks):
        if counters[CHUNK_COUNTERS * chunk + PAIR_TOTAL] > 0:
            first_window = chunk * width
            chunk_windows = cutlass.min(width, windows - first_window)
            tag = chunk + 1
            # Index: a warpgroup per (window, KV head) of the chunk.
            for unit in cutlass.range(cta * 4 + warp // 4, chunk_windows * kv_heads, ctas * 4):
                _index_window(
                    metas,
                    routes,
                    records,
                    table,
                    windows,
                    first_window,
                    unit // kv_heads,
                    unit % kv_heads,
                    tid % 128,
                    width,
                    buckets,
                    tag,
                    kv_heads,
                    meta_stride,
                    meta_offset,
                    route_stride,
                )
            syncs = syncs + 1
            _grid_sync(sync_counter, syncs * ctas, tid)
            # Gather: the chunk's (KV head, bucket) items.
            if warp == 0:
                if prims.elect_sync():
                    for index_bar in cutlass.range_constexpr(_BARRIERS):
                        arrivals = 1
                        if index_bar in (_P_FULL, _P_FULL + 1, _O_FREE, _O_FREE + 1):
                            arrivals = 4
                        if index_bar >= _RING_EMPTY:
                            arrivals = 4
                        prims.mbarrier_init(bars.subview(index_bar), arrivals)
                    prims.fence_mbarrier_init()
            prims.barrier_cta_sync(0)
            items = buckets * kv_heads
            # Each warpgroup sets its register budget inside its own branch, so ptxas compiles every role for that
            # budget, and restores the uniform budget before the branches join.
            group = warp // 4
            if group == _MMA // 4:
                cute.arch.setmaxregister_decrease(_ISSUE_REGISTERS)
                if warp == _SCHEDULER:
                    _scheduler(
                        ring,
                        prefix,
                        bars,
                        records,
                        table,
                        counters.iterator + CHUNK_COUNTERS * chunk + _GATHER_ITEMS,
                        items,
                        buckets,
                        width,
                        tag,
                        lane,
                        kv_heads,
                    )
                elif warp == _LOADS:
                    _loads(sq, sk, sv, ring, bars, q_map.get_ptr(), k_map.get_ptr(), v_map.get_ptr())
                elif warp == _MMA:
                    _mma(base, sq, sk, sv, ring, bars)
                cute.arch.setmaxregister_increase(_UNIFORM_REGISTERS)
            elif group == _EPILOGUE // 4:
                cute.arch.setmaxregister_increase(_EPILOGUE_REGISTERS)
                _epilogue(base, ring, bars, statistics, pool_words, pool_lse, tid, warp, rz)
                cute.arch.setmaxregister_decrease(_UNIFORM_REGISTERS)
            else:
                _softmax(base, ring, bars, statistics, tid, warp, scale)
            syncs = syncs + 1
            _grid_sync(sync_counter, syncs * ctas, tid)
            # Combine: each half of the CTA takes (group, KV head) items from the chunk's counter. No sync after it: the
            # next chunk's gather rewrites the pool only after the next index sync.
            half = tid // 256
            combine_items = chunk_windows * _WINDOW_GROUPS * kv_heads
            taking = Int32(1)
            while taking != 0:
                if tid % 256 == 0:
                    claimed[half] = cute.arch.atomic_add(counters.iterator + CHUNK_COUNTERS * chunk + _COMBINE_ITEMS, Int32(1))
                cute.arch.barrier(barrier_id=_HALF_BARRIER + half, number_of_threads=256)
                item = claimed[half]
                # Every thread of the half has the item before its first thread can claim the next one.
                cute.arch.barrier(barrier_id=_HALF_BARRIER + half, number_of_threads=256)
                if item >= combine_items:
                    taking = Int32(0)
                else:
                    _combine_group(
                        metas,
                        routes,
                        pool,
                        pool_lse,
                        output,
                        output_words,
                        lse,
                        windows,
                        first_window,
                        item // (_WINDOW_GROUPS * kv_heads),
                        (item // kv_heads) % _WINDOW_GROUPS,
                        item % kv_heads,
                        tid % 256,
                        kv_heads,
                        q_heads,
                        meta_stride,
                        meta_offset,
                        route_stride,
                    )
    prims.barrier_cta_sync(0)
    if warp == 0:
        prims.tcgen05_fence(prims.Tcgen05Fence.AFTER_THREAD_SYNC)
        prims.tcgen05_dealloc(base.as_ptr(Float32), _TMEM_COLUMNS, group=prims.CTAGroup.CTA_1)


divert.set_name_prefix("cudnn", remove_cutlass_symbol=True)


# ---------------------------------------------------------------------------------------------------------------------
# combine
# ---------------------------------------------------------------------------------------------------------------------


_MAX_RANKS = 15


@cute.jit
def _combine_group(
    metas,
    routes,
    pool,
    pool_lse,
    output,
    output_words,
    lse,
    windows,
    first_window,
    local,
    group,
    kv_head,
    tid,
    kv_heads: cutlass.Constexpr,
    q_heads: cutlass.Constexpr,
    meta_stride: cutlass.Constexpr,
    meta_offset: cutlass.Constexpr,
    route_stride: cutlass.Constexpr,
):
    """256 threads merge one (group of a window of the chunk, KV head); thread = (token, head, half of the
    dimensions). A row with partials becomes the union result and the partials weighted by their sum-exps, in that
    order (partials by rank). A row's sum-exp is read and rewritten by lanes of one warp."""
    window = first_window + local
    route = _route(routes, window, kv_head, windows, route_stride)
    counts = Uint32(route[_K + group])
    row_token = tid // 32
    head = tid % _GROUP
    side = (tid // _GROUP) % 2
    partials = Int32((counts >> Uint32(4 * row_token)) & Uint32(15))
    if partials > 0:
        first_token, end, _, _ = _meta(metas, window, kv_head, windows, meta_stride, meta_offset)
        token = first_token + group * _TOKENS + row_token
        if token < end:
            below = (Uint32(1) << Uint32(4 * row_token)) - Uint32(1)
            slot = Int64((local * kv_heads + kv_head) * MAX_PAIRS + Int32(route[_BASE + group]) + nibble_sum(counts & below))
            row = Int64(token) * q_heads + kv_head * _GROUP + head
            union_lse = (lse + row).load() * Float32(_LOG2_E)
            # Every rank's sum-exp at once; ranks past the row's count read its last partial and get weight 0. The pool
            # is rewritten for every chunk by other CTAs of this kernel: volatile loads (L2).
            weights = cutlass.Array(Float32, _MAX_RANKS)
            peak = union_lse
            for rank in cutlass.range_constexpr(_MAX_RANKS):
                weights[rank] = (pool_lse.raw_ptr() + (slot + cutlass.min(Int32(rank), partials - 1)) * _GROUP + head).load(is_volatile=True)
                peak = cute.arch.fmax(peak, weights[rank])
            union_weight = cute.math.exp2(union_lse - peak, fastmath=True)
            total = union_weight
            for rank in cutlass.range_constexpr(_MAX_RANKS):
                weights[rank] = Float32(cutlass.select_(Int32(rank) < partials, cute.math.exp2(weights[rank] - peak, fastmath=True), Float32(0.0)))
                total = total + weights[rank]
            inverse = cute.arch.rcp_approx(total)
            union_weight = union_weight * inverse
            for rank in cutlass.range_constexpr(_MAX_RANKS):
                weights[rank] = weights[rank] * inverse
            union_row = output.raw_ptr() + row * _TILE
            for chunk_pair in cutlass.range(_TILE // _O_PACK // 2):
                dim_chunk = chunk_pair * 2 + side
                union = (union_row + dim_chunk * _O_PACK).load(count=_O_PACK, alignment=16)
                accumulator = cutlass.Array(Float32, _O_PACK)
                for item in cutlass.range_constexpr(_O_PACK):
                    accumulator[item] = Float32(union[item]) * union_weight
                # Only the row's ranks load (each guard is small enough to predicate, so the loads issue together).
                for rank in cutlass.range_constexpr(_MAX_RANKS):
                    if Int32(rank) < partials:
                        source = pool.raw_ptr() + (slot + rank) * POOL_ELEMS + dim_chunk * _GROUP * _O_PACK + head * _O_PACK
                        values = source.load(count=_O_PACK, alignment=16, is_volatile=True)
                        for item in cutlass.range_constexpr(_O_PACK):
                            accumulator[item] = Float32(values[item]) * weights[rank] + accumulator[item]
                vec = cutlass.Array(Int32, _O_PACK // 2)
                for item in cutlass.range_constexpr(_O_PACK // 2):
                    vec[item] = _pack_bf16(accumulator[item * 2], accumulator[item * 2 + 1])
                (output_words.raw_ptr() + row * (_TILE // 2) + dim_chunk * (_O_PACK // 2)).store(vec.load(vector_size=_O_PACK // 2), alignment=16)
            if side == 0:
                (lse + row).store((peak + cute.math.log2(total, fastmath=True)) * Float32(_LN_2))
