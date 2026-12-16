# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Window routing of the hybrid MSA attention schedule: which (token, block) pairs of a 128-token window leave the
union walk for key-outer gather tiles.

One planner CTA per (window, KV head) holds its 16 groups' union schedules in shared memory and applies the rule:

* A union block is a candidate of its group when at most 3 of the group's tokens selected it and it lies before the
  own block of the group's first token, so all its keys are visible to every token of the group, and that token sees
  at least 24 blocks (position 3072): below that a group's union is a large part of what it can see, and the union
  walk is the cheaper schedule. The planner counts a block's tokens per group in 2 bits, so the limit is at most 3.
* In a segment of at least 8 windows every candidate is diverted: a gather tile takes up to 8 pairs of its block from
  any window of the chunk, so a pair costs a fraction of a union step. In a shorter segment the window counts, per
  candidate block, the groups where it is a candidate (``users``) and their tokens that selected it (``n``), and
  diverts it when ``20 * users >= 32 * ceil(n / 8) + 5 * n``: one union step per group against 1.6 steps per gather
  tile, which holds only the window's own pairs (up to 8), and 0.25 per partial result.
* A group keeps its diversions only when it diverts at least 2 blocks, and a window only when they total at least 128
  pairs: the few pairs at the edges of shared selections would not pay for the key-outer pass.
* No block is diverted when the softmax scale is not positive.

The counts are sums, so the decisions do not depend on the order threads add them, and they read only the window's
own selections. A token's own block is never a candidate, so it diverts at most 15 blocks.

Route area of a (window, KV head), Uint32 words:

* ``0``: diverted-block count; ``1``: pair count.
* ``_K + g``: group ``g``'s diverted-block counts, 4 bits per token (token ``i`` of the group at bits ``4i``).
* ``_BASE + g``: the diverted-block counts of the window's tokens before group ``g``, summed: where group ``g``'s
  partial results start among the window's.
* ``_PAIR_LIST + p``: the diverted pairs ascending by (block, token): ``block << 11 | token << 4 | rank``, with the
  token numbered within the window and the rank the pair's place among the token's diverted blocks, ascending. Only
  the distinct diverted blocks are sorted; a pair's place follows from its block's offset and the kept-token counts
  of the earlier groups.
* ``_BLOCK_LIST + j``: the diverted blocks ascending, each as its run of the pair list: ``first pair << 8 | count``.
"""

import cutlass
import cutlass.cute as cute
from cutlass import Int32, Uint32
from cutlass.experimental import primitives as prims

from .common import _TILE, _TOKENS, _WINDOW_GROUPS, _WINDOW_TOKENS
from .schedule import _COUNT_WORD, _MASK_BITS, _MEMBERS, _SLOTS

_MAX_USERS = 3


# A group's blocks are candidates only once its first token sees this many blocks (module docstring).
_MIN_BOUND = 24


_MIN_DIVERTED = 2


# Segments of at least this many windows divert every candidate (module docstring).
_PACKED_WINDOWS = 8


# The fewest pairs a window diverts (module docstring).
_MIN_WINDOW_PAIRS = _WINDOW_TOKENS


# Shared hash table of the window's candidate blocks: at most 16 groups x 128 union records = 2048 keys.
_TABLE = 4096


_EMPTY = -1


_MAX_PAIRS = _WINDOW_TOKENS * (_SLOTS - 1)


# Distinct diverted blocks of a window, at most one per candidate key.
_BLOCK_CAPACITY = 2048


_K = 16


_BASE = _K + _WINDOW_GROUPS


_PAIR_LIST = 64


_BLOCK_LIST = _PAIR_LIST + _MAX_PAIRS


ROUTE_STRIDE = _BLOCK_LIST + _MAX_PAIRS


_PAIR_BLOCK_SHIFT = 11


_PAIR_TOKEN_SHIFT = 4


_THREADS = 32 * _WINDOW_GROUPS


_CHUNKS = _TOKENS * _SLOTS // 32


# Shared Int32 words: counters (distinct diverted blocks, the window's diverted pairs), warp totals of the block scan,
# then per table slot the (groups, tokens) tally and the kept-token fields (2 bits per group: how many of the group's
# tokens divert the block).
_BLOCK_COUNT, _WINDOW_PAIRS = 0, 1


_K_WORDS = 16


_WARP_TOTALS = 32


_VALUES = 64


_FIELDS = _VALUES + _TABLE


SHARED_WORDS = _FIELDS + _TABLE


_LOW_BITS = 0x55555555


@cute.jit
def _hash(block):
    return Int32((Uint32(block) * Uint32(0x9E3779B1)) >> Uint32(20)) & (_TABLE - 1)


@cute.jit
def _insert(keys, values, block, increment):
    """Add ``increment`` to ``block``'s tally, claiming a slot by linear probing on first sight."""
    slot = _hash(block)
    pending = Int32(1)
    while pending != 0:
        owner = cute.arch.atomic_cas(keys.data_ptr() + slot, cmp=Int32(_EMPTY), val=Int32(block), scope="cta")
        if (owner == _EMPTY) | (owner == block):
            cute.arch.atomic_add(values.data_ptr() + slot, Int32(increment))
            pending = Int32(0)
        else:
            slot = (slot + 1) & (_TABLE - 1)


@cute.jit
def _find(keys, block):
    slot = _hash(block)
    while keys[slot] != block:
        slot = (slot + 1) & (_TABLE - 1)
    return slot


def _diverts(users, tokens, packed):
    """The block rule (module docstring) for a candidate block, for traced and host values alike; ``packed``: the
    window's segment has at least ``_PACKED_WINDOWS`` windows."""
    return packed | (20 * users >= 32 * ((tokens + _TOKENS - 1) // _TOKENS) + 5 * tokens)


# The fewest tokens of a window that divert: each diverts at most 15 pairs.
_MIN_TOKENS = -(-_MIN_WINDOW_PAIRS // (_SLOTS - 1))


def diverting_windows(total_q, total_k, windows):
    """An upper bound of the windows of a pack that can divert pairs, from host-known extents: none when no position
    reaches the bound (positions lie below ``total_k``), else at most one per ``_MIN_TOKENS`` tokens."""
    if total_k <= _MIN_BOUND * _TILE:
        return 0
    return min(windows, total_q // _MIN_TOKENS)


@cute.jit
def _nibbles(members):
    """Token mask -> one 4-bit lane per token (token ``i`` at bits ``4i``)."""
    spread = Uint32(0)
    for token in cutlass.range_constexpr(_TOKENS):
        spread |= ((Uint32(members) >> Uint32(token)) & Uint32(1)) << Uint32(4 * token)
    return spread


@cute.jit
def nibble_sum(word):
    """Total of the eight 4-bit counts packed in a word."""
    pairs = (Uint32(word) & Uint32(0x0F0F0F0F)) + ((Uint32(word) >> Uint32(4)) & Uint32(0x0F0F0F0F))
    return Int32((pairs * Uint32(0x01010101)) >> Uint32(24))


@cute.jit
def token_offset(route, token):
    """Where in-window token ``token``'s partial results start among the window's."""
    group = token // _TOKENS
    below = (Uint32(1) << Uint32(4 * (token % _TOKENS))) - Uint32(1)
    return Int32(route[_BASE + group]) + nibble_sum(Uint32(route[_K + group]) & below)


@cute.jit
def _field_sum(fields):
    """Total of 2-bit counts packed in a word."""
    return Int32(cute.arch.popc(fields & Uint32(_LOW_BITS))) + 2 * Int32(cute.arch.popc(fields & Uint32(_LOW_BITS << 1)))


@cute.jit
def _candidate(block, members, bound, scale):
    return (cute.arch.popc(Uint32(members)) <= _MAX_USERS) & (block < bound) & (bound >= _MIN_BOUND) & (scale > cutlass.Float32(0.0))


@cute.jit
def init_routing(keys, shared, tid):
    """Empty the table and the counters; the caller synchronizes before ``route_window``."""
    for item in cutlass.range(tid, _TABLE, _THREADS):
        keys[item] = Int32(_EMPTY)
        shared[_VALUES + item] = Int32(0)
        shared[_FIELDS + item] = Int32(0)
    if tid == 0:
        shared[_BLOCK_COUNT] = Int32(0)
        shared[_WINDOW_PAIRS] = Int32(0)


@cute.jit
def route_window(schedule, panel, live, keys, shared, blocks, route, first_position, packed, scale, tid):
    """The whole CTA routes the window once every warp's group schedule is in shared memory (warp ``g`` owns group
    ``g``'s ``schedule``) and the caller synchronized; ``packed``: the window's segment has at least
    ``_PACKED_WINDOWS`` windows. Writes the route area (module docstring) and, for a ``live`` group, its union without
    the diverted blocks into ``panel``, in the same order."""
    group, lane = tid // 32, tid % 32
    count = Int32(schedule[_COUNT_WORD])
    bound = cutlass.max(first_position, Int32(0)) // _TILE
    values = shared.subview(_VALUES)
    fields = shared.subview(_FIELDS)
    for item in cutlass.range(lane, count, 32):
        record = schedule[item]
        block, members = Int32(record >> _MASK_BITS), Int32(record & Uint32(_MEMBERS))
        if _candidate(block, members, bound, scale):
            _insert(keys, values, block, (1 << 16) | cute.arch.popc(Uint32(members)))
    prims.barrier_cta_sync(0)

    # Decide the group's diversions; keep them only when there are at least two, and the window's only when they move
    # enough pairs.
    slots = cutlass.Array(Int32, _CHUNKS)
    total = Int32(0)
    pairs = Int32(0)
    for chunk in cutlass.range_constexpr(_CHUNKS):
        item = chunk * 32 + lane
        slot = Int32(-1)
        if item < count:
            record = schedule[item]
            block, members = Int32(record >> _MASK_BITS), Int32(record & Uint32(_MEMBERS))
            if _candidate(block, members, bound, scale):
                found = _find(keys, block)
                tally = values[found]
                if _diverts(tally >> 16, tally & 0xFFFF, packed):
                    slot = found
                    pairs += Int32(cute.arch.popc(Uint32(members)))
        slots[chunk] = slot
        total += Int32(cute.arch.popc(Uint32(cute.arch.vote_ballot_sync(slot >= 0))))
    keep = total >= _MIN_DIVERTED
    if keep & (pairs > 0):
        cute.arch.atomic_add(shared.data_ptr() + _WINDOW_PAIRS, pairs)
    prims.barrier_cta_sync(0)
    keep = keep & (shared[_WINDOW_PAIRS] >= _MIN_WINDOW_PAIRS)
    if live:
        lower = (Uint32(1) << Uint32(lane)) - Uint32(1)
        written = Int32(0)
        for chunk in cutlass.range_constexpr(_CHUNKS):
            item = chunk * 32 + lane
            stays = (item < count) & ~(keep & (slots[chunk] >= 0))
            ballot = Uint32(cute.arch.vote_ballot_sync(stays))
            if stays:
                panel[written + Int32(cute.arch.popc(ballot & lower))] = schedule[item]
            written += Int32(cute.arch.popc(ballot))
        if lane == 0:
            panel[_COUNT_WORD] = Uint32(written)
    # Ranks: an inclusive scan of the moved records' token nibbles over the union order. A token's count never
    # exceeds 15, so nibbles do not carry.
    before = cutlass.Array(Uint32, _CHUNKS)
    carry = Uint32(0)
    for chunk in cutlass.range_constexpr(_CHUNKS):
        moved_members = Uint32(0)
        if keep & (slots[chunk] >= 0):
            moved_members = schedule[chunk * 32 + lane] & Uint32(_MEMBERS)
            moved_tokens = Int32(cute.arch.popc(moved_members))
            old = cute.arch.atomic_add(fields.data_ptr() + slots[chunk], moved_tokens << (2 * group))
            if old == 0:
                index = cute.arch.atomic_add(shared.data_ptr() + _BLOCK_COUNT, Int32(1))
                moved_block = Int32(schedule[chunk * 32 + lane] >> _MASK_BITS)
                blocks[index] = (Uint32(moved_block) << Uint32(12)) | Uint32(slots[chunk])
        spread = _nibbles(moved_members)
        running = spread
        for step in cutlass.range_constexpr(5):
            distance = 1 << step
            previous = cute.arch.shuffle_sync_up(running, distance, mask_and_clamp=0)
            running = Uint32(cutlass.select_(lane >= distance, running + previous, running))
        before[chunk] = carry + running - spread
        carry = carry + cute.arch.shuffle_sync(running, 31)
    if lane == 0:
        route[_K + group] = carry
        shared[_K_WORDS + group] = Int32(carry)
    prims.barrier_cta_sync(0)
    if tid < _WINDOW_GROUPS:
        base = Int32(0)
        for earlier in cutlass.range(tid):
            base += nibble_sum(Uint32(shared[_K_WORDS + earlier]))
        route[_BASE + tid] = Uint32(base)

    distinct = shared[_BLOCK_COUNT]
    if distinct == 0:
        if tid == 0:
            route[0] = Uint32(0)
            route[1] = Uint32(0)
    else:
        # Sort the distinct diverted blocks (bitonic, padded to a power of two).
        size = Int32(2)
        while size < distinct:
            size = size * 2
        for item in cutlass.range(distinct + tid, size, _THREADS):
            blocks[item] = Uint32(0xFFFFFFFF)
        prims.barrier_cta_sync(0)
        span = Int32(2)
        while span <= size:
            gap = span // 2
            while gap > 0:
                for item in cutlass.range(tid, size, _THREADS):
                    partner = item ^ gap
                    if partner > item:
                        left, right = blocks[item], blocks[partner]
                        ascending = (item & span) == 0
                        if (left > right) == ascending:
                            blocks[item] = right
                            blocks[partner] = left
                prims.barrier_cta_sync(0)
                gap = gap // 2
            span = span * 2

        # Each block's first pair: an exclusive scan of the blocks' token counts in sorted order; each thread owns 4
        # consecutive blocks.
        per_thread = _BLOCK_CAPACITY // _THREADS
        local = Int32(0)
        for part in cutlass.range_constexpr(per_thread):
            item = tid * per_thread + part
            if item < distinct:
                local += _field_sum(Uint32(fields[Int32(blocks[item] & Uint32(_TABLE - 1))]))
        scanned = local
        for step in cutlass.range_constexpr(5):
            reach = 1 << step
            preceding = cute.arch.shuffle_sync_up(scanned, reach, mask_and_clamp=0)
            scanned = Int32(cutlass.select_(lane >= reach, scanned + preceding, scanned))
        if lane == 31:
            shared[_WARP_TOTALS + group] = scanned
        prims.barrier_cta_sync(0)
        offset = scanned - local
        for other in cutlass.range(group):
            offset += shared[_WARP_TOTALS + other]
        for part in cutlass.range_constexpr(per_thread):
            item = tid * per_thread + part
            if item < distinct:
                table_slot = Int32(blocks[item] & Uint32(_TABLE - 1))
                block_tokens = _field_sum(Uint32(fields[table_slot]))
                values[table_slot] = offset
                route[_BLOCK_LIST + item] = (Uint32(offset) << Uint32(8)) | Uint32(block_tokens)
                offset += block_tokens
        if tid == _THREADS - 1:
            route[0] = Uint32(distinct)
            route[1] = Uint32(offset)
        prims.barrier_cta_sync(0)

        # Place every pair: its block's first pair, then the earlier groups' tokens, then its place in the group.
        if keep:
            for chunk in cutlass.range_constexpr(_CHUNKS):
                if slots[chunk] >= 0:
                    placed = schedule[chunk * 32 + lane]
                    placed_block, placed_members = Int32(placed >> _MASK_BITS), placed & Uint32(_MEMBERS)
                    earlier = Uint32(fields[slots[chunk]]) & ((Uint32(1) << Uint32(2 * group)) - Uint32(1))
                    position = values[slots[chunk]] + _field_sum(earlier)
                    for token in cutlass.range_constexpr(_TOKENS):
                        if ((placed_members >> Uint32(token)) & Uint32(1)) != Uint32(0):
                            rank = (before[chunk] >> Uint32(4 * token)) & Uint32(15)
                            pair = (Uint32(placed_block) << Uint32(_PAIR_BLOCK_SHIFT)) | (Uint32(group * _TOKENS + token) << Uint32(_PAIR_TOKEN_SHIFT)) | rank
                            route[_PAIR_LIST + position] = pair
                            position += 1
