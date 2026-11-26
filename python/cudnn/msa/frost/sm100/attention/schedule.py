# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Per-group union schedule of the MSA attention forward: the ascending union of the 128-key blocks the 8 tokens of a
group selected, with a per-block mask of the tokens that selected it.

A schedule is ``_COUNT_WORD + 1`` Uint32 words: records ``0 .. U - 1``, then the union size ``U`` at ``_COUNT_WORD``.
Bits ``0 .. 7`` of a record are the token mask (bit ``i`` is the group's ``i``-th token), bits ``8 .. 31`` the block id.
"""

import cutlass
import cutlass.cute as cute
from cutlass import Int32, Int64, Uint32
from cutlass.experimental import primitives as prims

from .common import _TILE, _TOKENS

_SLOTS = 16  # selected blocks per token


_WARP = 32


_MASK_BITS = _TOKENS


_MEMBERS = (1 << _MASK_BITS) - 1


_COUNT_WORD = _TOKENS * _SLOTS


_INVALID = 0xFFFFFFFF


_FULL_WARP = 0xFFFFFFFF


@cute.jit
def allocate_union_schedule():
    """A schedule in shared memory."""
    return cutlass.Array(Uint32, _COUNT_WORD + 1, space=cutlass.AddressSpace.smem)


@cute.jit
def _sort_records(records, lane, chunk_count: cutlass.Constexpr):
    """Bitonic sort of the ``chunk_count * 32`` records, ascending in chunk-major lane order."""
    stages = (chunk_count * _WARP).bit_length() - 1
    for stage in cutlass.range_constexpr(1, stages + 1):
        span = 1 << stage
        for step in cutlass.range_constexpr(stage):
            distance = 1 << (stage - step - 1)
            for chunk in cutlass.range_constexpr(chunk_count):
                if cutlass.const_expr(distance < _WARP):
                    value = records[chunk]
                    peer = cute.arch.shuffle_sync_bfly(value, distance)
                    ascending = ((chunk * _WARP + lane) & span) == 0
                    keep_min = ascending == ((lane & distance) == 0)
                    records[chunk] = Uint32(cutlass.select_(keep_min == (value <= peer), value, peer))
                elif cutlass.const_expr((chunk * _WARP & distance) == 0):
                    partner = chunk ^ (distance // _WARP)
                    left, right = records[chunk], records[partner]
                    if cutlass.const_expr((chunk * _WARP & span) == 0):
                        swap = left > right
                    else:
                        swap = left < right
                    records[chunk] = Uint32(cutlass.select_(swap, right, left))
                    records[partner] = Uint32(cutlass.select_(swap, left, right))


@cute.jit
def _write_sorted_union(schedule, ids_ptr, first_token, last_segment_token, first_position, kv_head, id_head_stride, lane):
    """Any block ids: sort the group's ``8 * 16`` (block, token) records, then merge the runs of equal blocks.

    The group starts at packed ``first_token`` and is clipped at the exclusive packed ``last_segment_token``;
    ``first_position`` is its document-relative causal position (negative before the keys start). ``ids_ptr`` points to
    int32 ids, ``id_head_stride`` in elements; consecutive tokens have 16 contiguous slots. Padded and pre-causal tokens
    load no ids. Negative and future ids are excluded; a token's duplicate ids count once.
    """
    chunk_count = _TOKENS * _SLOTS // _WARP
    records = cutlass.Array(Uint32, chunk_count)
    invalid = Uint32(_INVALID)
    lane = Int32(lane)
    live_tokens = Int32(last_segment_token) - Int32(first_token)
    tile_base = Int64(kv_head) * Int64(id_head_stride) + Int64(first_token) * _SLOTS

    for chunk in cutlass.range_constexpr(chunk_count):
        local_token = chunk * (_WARP // _SLOTS) + lane // _SLOTS
        position = Int32(first_position) + local_token
        record = invalid
        if (local_token < live_tokens) & (position >= 0):
            offset = tile_base + chunk * _WARP + lane
            block_id = (ids_ptr + offset).load()
            if (block_id >= 0) & (block_id <= position // _TILE):
                record = (Uint32(block_id) << _MASK_BITS) | (Uint32(1) << Uint32(local_token))
        records[chunk] = record

    _sort_records(records, lane, chunk_count)

    lower_lanes = (Uint32(1) << Uint32(lane)) - Uint32(1)
    unique_count = Int32(0)
    carry = invalid
    for chunk in cutlass.range_constexpr(chunk_count):
        record = records[chunk]
        block_id = record >> _MASK_BITS
        merged = record
        for step in cutlass.range_constexpr(5):
            distance = 1 << step
            previous = cute.arch.shuffle_sync_up(merged, distance, mask_and_clamp=0)
            same_run = (lane >= distance) & ((previous >> _MASK_BITS) == block_id)
            merged = Uint32(cutlass.select_(same_run, merged | previous, merged))
        if cutlass.const_expr(chunk > 0):
            merged = Uint32(cutlass.select_((carry >> _MASK_BITS) == block_id, merged | carry, merged))

        next_record = cute.arch.shuffle_sync_down(record, 1)
        following = invalid
        if cutlass.const_expr(chunk + 1 < chunk_count):
            following = cute.arch.shuffle_sync(records[chunk + 1], 0)
            carry = cute.arch.shuffle_sync(merged, _WARP - 1)
        next_record = Uint32(cutlass.select_(lane == _WARP - 1, following, next_record))
        run_end = (record != invalid) & ((next_record == invalid) | ((next_record >> _MASK_BITS) != block_id))
        ends = Uint32(cute.arch.vote_ballot_sync(run_end))
        if run_end:
            schedule[unique_count + Int32(cute.arch.popc(ends & lower_lanes))] = merged
        unique_count += Int32(cute.arch.popc(ends))

    if lane == 0:
        schedule[_COUNT_WORD] = Uint32(unique_count)


@cute.jit
def read_union_record(schedule, index):
    """(block id, token mask) of record ``index < U``."""
    record = schedule[index]
    return Int32(record >> _MASK_BITS), Int32(record & Uint32(_MEMBERS))


@cute.jit
def _write_register_union(schedule, ids, token, end, position, head, head_stride, lane, two_pages: cutlass.Constexpr):
    """Block ids below 32 (16 with one page): lane ``b`` of a page owns block ``b`` and ORs in the tokens selecting it,
    so the records come out in block order without a sort."""
    panel_base = Int64(head) * head_stride + Int64(token) * _SLOTS
    lane_half = lane & 16
    row_in_pair = lane_half >> 4
    members = Uint32(0)
    for pair in cutlass.range_constexpr(_TOKENS // 2):
        row_offset = pair * 2 + row_in_pair
        causal_position = position + row_offset
        block_id = Int32(-1)
        if (token + row_offset < end) & (causal_position >= 0):
            block_id = (ids + panel_base + pair * 32 + lane).load()
        valid = (block_id >= 0) & (block_id <= (causal_position >> 7))
        bit = Uint32(1) << Uint32(lane_half | (block_id & 15))
        low = Uint32(cutlass.select_(valid & (block_id < 16), bit, Uint32(0)))
        page = Uint32(prims.redux_sync(low, prims.ReductionKind.OR, _FULL_WARP))
        if cutlass.const_expr(two_pages):
            high = Uint32(cutlass.select_(valid & (block_id >= 16), bit, Uint32(0)))
            high = Uint32(prims.redux_sync(high, prims.ReductionKind.OR, _FULL_WARP))
            page = Uint32(cutlass.select_(lane_half == 0, page, high))
        pair_bits = page >> Uint32(lane & 15)
        members |= ((pair_bits & Uint32(1)) | ((pair_bits >> 15) & Uint32(2))) << (pair * 2)

    present = members != Uint32(0)
    if cutlass.const_expr(not two_pages):
        present = present & (lane < 16)
    occupied = Uint32(cute.arch.vote_ballot_sync(present))
    if present:
        lower_lanes = (Uint32(1) << Uint32(lane)) - Uint32(1)
        schedule[Int32(cute.arch.popc(occupied & lower_lanes))] = (Uint32(lane) << _MASK_BITS) | members
    if lane == 0:
        schedule[_COUNT_WORD] = Uint32(cute.arch.popc(occupied))


@cute.jit
def write_union_schedule(schedule, ids, token, end, position, head, head_stride, lane):
    """One full warp writes the group's schedule; the caller publishes it. Groups whose last token sees fewer than 16
    or 32 blocks take the sort-free register path (a branch on the data, uniform across the warp)."""
    last_position = position + cutlass.min(end - token, _TOKENS) - 1
    if last_position < 16 * _TILE:
        _write_register_union(schedule, ids, token, end, position, head, head_stride, lane, False)
    elif last_position < 32 * _TILE:
        _write_register_union(schedule, ids, token, end, position, head, head_stride, lane, True)
    else:
        _write_sorted_union(schedule, ids, token, end, position, head, head_stride, lane)
