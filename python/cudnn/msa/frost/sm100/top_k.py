# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""MSA block selection from caller scores for SM100/SM103.

Contract (``cudnn.msa.ops``): ``block_scores [H, Tq, N]`` fp32 with a contiguous last dim (the other strides are free).
For query token ``i`` at position ``pos`` and head ``h``, the output row ``block_ids[h, i]`` (int32, 16 slots) holds the
own block ``n = pos // 128`` and the 15 highest-scoring blocks ``b < n`` (lower id first among equal scores; every
earlier block stays selectable whatever its score), ascending, then ``-1``. A token with ``pos < 0`` selects nothing.

One warp per query token; it ranks the token's rows four heads at a time, so their load and shuffle chains overlap.

* ``n < 16`` or ``pos < 0``: every earlier block is selected and the scores are not read.
* Pass 1 streams the row (element ``v * 32 + lane`` of each slot ``v``) into per-lane maxima. ``T``, the 15th largest
  lane maximum rounded down to fp16, is a lower bound of the 15th best score: fifteen distinct blocks score ``>= T``.
* Pass 2 appends the survivors (score ``>= T``, typically about 19) to shared memory in ascending block order. The
  lowest scores are dropped, highest block id first among equal scores, until 15 remain. Every decision compares the
  exact fp32 scores; fp16 only bounds which blocks need comparing.
* A row with more than 32 survivors (rare) tightens ``T`` to the larger of the 15th largest lane maximum and the 15th
  largest of the first 32 survivors, and repeats. ``T`` rises strictly and stays at most the 15th best score, so the
  loop ends; once fewer than 15 blocks beat ``T`` strictly, ``T`` is the 15th best score and a last pass emits the
  selection.

The selection is exact, so a row's output depends only on its own scores: deterministic and independent of the other
documents in the pack. Tokens are taken last first, as later tokens rank longer rows.
"""

import hashlib
from functools import lru_cache
from pathlib import Path

import cuda.bindings.driver as cuda_driver
import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64
from cutlass.cute.runtime import make_fake_compact_tensor, make_fake_stream, make_fake_tensor
from cutlass.experimental import primitives as prims

from cudnn.frost.compiled_cache import compile_cached, template_key

FROST_SOURCE_DIGEST = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16]

_SLOTS = 16  # output slots: the own block and the 15 selected earlier blocks
_PICK = _SLOTS - 1
_BLOCK_SHIFT = 7  # 128 keys per block
_WARPS = 8  # tokens per CTA
_MIN_BLOCKS = 4  # resident CTAs per SM that the register budget is sized for
_ROWS = 4  # rows (heads of one token) ranked together: two f16x2 pairs
_REG_SLOTS = 4  # register-resident 32-element slots per row
_SLOT_GROUPS = ((0, 1), (1, 2), (2, _REG_SLOTS))  # register slots, loaded group by group as the row length needs
_CHUNK = 32 * _REG_SLOTS  # row elements per chunk
_BUFFER = 64  # survivor entries per row: 32, plus room for the slot that overflows them
_FULL = 0xFFFFFFFF
_NAN = float("nan")
_NEG_INF = float("-inf")


@cute.jit
def _ballot(pred):
    return prims.vote_sync(_FULL, pred, prims.VoteSync.BALLOT)


@cute.jit
def _pack_f16x2_down(a: Float32, b: Float32):
    """``(a, b)`` rounded toward ``-inf`` to fp16 and packed low/high: order-preserving lower bounds."""
    return prims.inline_ptx(
        "{ .reg .f16 lo, hi; cvt.rm.f16.f32 lo, {$r0}; cvt.rm.f16.f32 hi, {$r1}; mov.b32 {$w0}, {lo, hi}; }",
        write_only_types=[Int32],
        read_only_args=[a, b],
    )


@cute.jit
def _unpack_f16x2(x: Int32):
    return prims.inline_ptx(
        "{ .reg .f16 lo, hi; mov.b32 {lo, hi}, {$r0}; cvt.f32.f16 {$w0}, lo; cvt.f32.f16 {$w1}, hi; }",
        write_only_types=[Float32, Float32],
        read_only_args=[x],
    )


@cute.jit
def _fifteenth_pair(first: Float32, second: Float32, lane: Int32):
    """Lower bounds (fp16, rounded down) of the 15th largest lane value of two rows: one f16x2 bitonic sort."""
    x = _pack_f16x2_down(first, second)
    for stage in cutlass.range_constexpr(1, 6):
        for step in cutlass.range_constexpr(stage - 1, -1, -1):
            peer = prims.shfl_sync(_FULL, x, 1 << step, 0x1F, prims.Shfl.BFLY)
            low = prims.inline_ptx("min.f16x2 {$w0}, {$r0}, {$r1};", write_only_types=[Int32], read_only_args=[x, peer])
            high = prims.inline_ptx("max.f16x2 {$w0}, {$r0}, {$r1};", write_only_types=[Int32], read_only_args=[x, peer])
            x = low if (((lane >> step) ^ (lane >> stage)) & 1) == 0 else high
    return _unpack_f16x2(prims.shfl_sync(_FULL, x, 32 - _PICK, 0x1F, prims.Shfl.IDX))


@cute.jit
def _fifteenth(x: Float32, lane: Int32):
    """The exact 15th largest of the 32 lane values (fp32 bitonic sort)."""
    for stage in cutlass.range_constexpr(1, 6):
        for step in cutlass.range_constexpr(stage - 1, -1, -1):
            peer = prims.shfl_sync(_FULL, x, 1 << step, 0x1F, prims.Shfl.BFLY)
            x = cute.arch.fmin(x, peer) if (((lane >> step) ^ (lane >> stage)) & 1) == 0 else cute.arch.fmax(x, peer)
    return prims.shfl_sync(_FULL, x, 32 - _PICK, 0x1F, prims.Shfl.IDX)


@cute.jit
def _evict_first_policy():
    """L2 policy for data read exactly once (the first chunk stays in registers and is never reread)."""
    return prims.inline_ptx("createpolicy.fractional.L2::evict_first.b64 {$w0}, 1.0;", write_only_types=[Int64], read_only_args=[])


@cute.jit
def _load_or_nan(row, index: Int32, length: Int32):
    """``row[index]``, or NaN past the row end: NaN fails every comparison and ``fmax``/``fmin`` skip it."""
    x = Float32(_NAN)
    if index < length:
        x = (row + index).load()
    return x


@cute.jit
def _load_once_or_nan(row, index: Int32, length: Int32, policy: Int64):
    x = Float32(_NAN)
    if index < length:
        x = prims.load_ext(row + index, dtype=Float32, l2_cache_hint=policy)
    return x


@cute.jit
def _load_chunk(chunk, lane: Int32, remaining: Int32, values, full: cutlass.Constexpr):
    """The register slots of a row chunk; past the row end (``remaining`` elements left) the value is NaN."""
    for slot in cutlass.range_constexpr(_REG_SLOTS):
        if cutlass.const_expr(full):
            values[slot] = (chunk + (slot * 32 + lane)).load()
        else:
            values[slot] = _load_or_nan(chunk, slot * 32 + lane, remaining)


@cute.jit
def _append(score: Float32, block: Int32, bound: Float32, count: Int32, lower_lanes: Int32, keys, ids):
    """Append the lanes with ``score >= bound`` to the survivor buffer in lane order; returns the new count."""
    base = count if count < 32 else 32  # past 32 survivors the buffer only absorbs the overflowing slot
    keep = score >= bound
    kept = _ballot(keep)
    if keep:
        entry = base + cute.arch.popc(kept & lower_lanes)
        (keys + entry).store(score)
        (ids + entry).store(block)
    return count + cute.arch.popc(kept)


@cute.jit
def _max_of(values, peak: Float32):
    for slot in cutlass.range_constexpr(_REG_SLOTS):
        peak = cute.arch.fmax(peak, values[slot])
    return peak


@cute.jit
def _append_chunk(values, first_block: Int32, lane: Int32, bound: Float32, count: Int32, lower_lanes: Int32, keys, ids):
    for slot in cutlass.range_constexpr(_REG_SLOTS):
        count = _append(values[slot], first_block + slot * 32 + lane, bound, count, lower_lanes, keys, ids)
    return count


@cute.jit
def _load_survivor(keys, ids, count: Int32, lane: Int32):
    """This lane's survivor in block order: its score (NaN past ``count``) and block id."""
    key = Float32(_NAN)
    block = Int32(0)
    if lane < count:
        key = (keys + lane).load()
        block = (ids + lane).load()
    return key, block


@cute.jit
def _finish_row(selected: Int32, own: Int32, lane: Int32, out):
    """The own block after ``selected`` ids, then ``-1``. ``selected`` is 15 unless the row holds NaN scores; slot 15
    already holds the own block, so this rewrites it only for a shorter selection."""
    if selected < _PICK:
        if lane > selected and lane < _SLOTS:
            (out + lane).store(Int32(-1))
        if lane == selected:
            (out + lane).store(own)


@cute.jit
def _emit(key: Float32, block: Int32, count: Int32, lower_lanes: Int32, out, own: Int32, lane: Int32):
    """``key`` holds ``count`` live scores (NaN = dropped) in lane = block order. Drop the lowest scores, highest block
    id first among equal scores, until 15 remain; write their block ids ascending, then the own block and ``-1``."""
    if count > _PICK:
        low = prims.redux_sync(key, prims.ReductionKind.FMIN, _FULL)
        lowest = key == low
        lowest_lanes = _ballot(lowest)
        rest = count - cute.arch.popc(lowest_lanes)
        while count > _PICK and rest >= _PICK:
            key = Float32(_NAN) if lowest else key
            count = rest
            low = prims.redux_sync(key, prims.ReductionKind.FMIN, _FULL)
            lowest = key == low
            lowest_lanes = _ballot(lowest)
            rest = count - cute.arch.popc(lowest_lanes)
        if count > _PICK:
            rank = cute.arch.popc(lowest_lanes & lower_lanes)
            key = Float32(_NAN) if (lowest and rank >= _PICK - rest) else key
    alive = key == key
    alive_lanes = _ballot(alive)
    if alive:
        (out + cute.arch.popc(alive_lanes & lower_lanes)).store(block)
    _finish_row(cute.arch.popc(alive_lanes), own, lane, out)


@cute.jit
def _refine_row(row, own: Int32, slots: Int32, bound: Float32, lane: Int32, lower_lanes: Int32, keys, ids, out):
    """A row with more than 32 survivors of ``bound``. Collect mode 0 buffers scores ``>= bound``, mode 1 scores
    ``> bound``; mode 2: the buffer holds every block of the answer; mode 3: ``bound`` is the exact 15th score."""
    mode = Int32(1)
    count = Int32(0)
    while mode < 2:
        strict = mode == 1
        cute.arch.sync_warp()
        count = Int32(0)
        peak = Float32(_NEG_INF)
        for slot in cutlass.range(slots):
            block = slot * 32 + lane
            score = _load_or_nan(row, block, own)
            keep = (score > bound) or ((score == bound) and not strict)
            kept = _ballot(keep)
            entry = cutlass.min(count + cute.arch.popc(kept & lower_lanes), _BUFFER - 1)
            if keep:
                (keys + entry).store(score)
                (ids + entry).store(block)
                peak = cute.arch.fmax(peak, score)
            count = count + cute.arch.popc(kept)
        cute.arch.sync_warp()
        if count <= 32 and count >= _PICK:
            mode = Int32(2)
        elif count < _PICK:
            mode = Int32(3)
        elif mode == 0:
            mode = Int32(1)
        else:
            # A higher bound, still at most the 15th best: the larger of the 15th largest lane maximum of the scores
            # above the bound (15 lanes each hold one at least that high) and the 15th largest of the first 32.
            bound = cute.arch.fmax(_fifteenth(peak, lane), _fifteenth((keys + lane).load(), lane))
            mode = Int32(0)
    if mode == 2:
        key, block = _load_survivor(keys, ids, count, lane)
        _emit(key, block, count, lower_lanes, out, own, lane)
    else:
        # bound is the exact 15th score: every score above it, then the lowest-id blocks that equal it.
        need = _PICK - count
        equal_run = Int32(0)
        out_run = Int32(0)
        for slot in cutlass.range(slots):
            block = slot * 32 + lane
            score = _load_or_nan(row, block, own)
            equal = score == bound
            equal_lanes = _ballot(equal)
            equal_rank = equal_run + cute.arch.popc(equal_lanes & lower_lanes)
            equal_run = equal_run + cute.arch.popc(equal_lanes)
            select = (score > bound) or (equal and equal_rank < need)
            selected_lanes = _ballot(select)
            entry = out_run + cute.arch.popc(selected_lanes & lower_lanes)
            out_run = out_run + cute.arch.popc(selected_lanes)
            if select and entry < _PICK:
                (out + entry).store(block)
        _finish_row(cutlass.min(out_run, _PICK), own, lane, out)


@cute.jit
def _token_position(t: Int32, lane: Int32, cu_q, cu_k, frag, segments: Int32):
    """The position of packed query token ``t``: the last segment whose queries start at or before ``t`` (empty
    segments before it share its start), found by narrowing to 32 segments and reading them one per lane."""
    lo = Int32(0)
    hi = segments
    while hi - lo > 31:
        step = (hi - lo + 31) // 32
        probe = lo + (lane + 1) * step
        start = (cu_q + cutlass.min(probe, hi)).load()
        below = cute.arch.popc(_ballot((probe < hi) and (start <= t)))
        lo = lo + below * step
        hi = cutlass.min(lo + step, hi)
    entry = lo + lane
    q_start = (cu_q + cutlass.min(entry, hi)).load()
    k_start = (cu_k + cutlass.min(entry, hi)).load()
    root = (frag + cutlass.min(entry, hi - 1)).load()
    offset = cute.arch.popc(_ballot(lane >= 1 and entry <= hi and q_start <= t))
    q0 = prims.shfl_sync(_FULL, q_start, offset, 0x1F, prims.Shfl.IDX)
    q1 = prims.shfl_sync(_FULL, q_start, offset + 1, 0x1F, prims.Shfl.IDX)
    k1 = prims.shfl_sync(_FULL, k_start, offset + 1, 0x1F, prims.Shfl.IDX)
    f = prims.shfl_sync(_FULL, root, offset, 0x1F, prims.Shfl.IDX)
    k0 = prims.shfl_sync(_FULL, k_start, (f - lo) & 31, 0x1F, prims.Shfl.IDX)
    if f < lo or f > hi:
        # The fragment's root segment is outside the window.
        k0 = (cu_k + f).load()
    return (k1 - k0) - (q1 - q0) + (t - q0)


@cute.kernel
def _top_k_kernel(
    scores: cute.Tensor,
    cu_q: cute.Tensor,
    cu_k: cute.Tensor,
    frag: cute.Tensor,
    out_ids: cute.Tensor,
    head_stride: Int64,
    token_stride: Int64,
    heads: Int32,
    tokens: Int32,
    segments: Int32,
):
    lane = cute.arch.lane_idx()
    warp = cute.arch.warp_idx()
    cta, _, _ = cute.arch.block_idx()
    lower_lanes = Int32(cute.arch.lanemask_lt())

    smem = cutlass.AddressSpace.smem
    key_buffer = cutlass.Array(Float32, (_WARPS * _ROWS * _BUFFER,), space=smem, alignment=16)
    id_buffer = cutlass.Array(Int32, (_WARPS * _ROWS * _BUFFER,), space=smem, alignment=16)
    keys = [key_buffer.data_ptr() + (warp * _ROWS + r) * _BUFFER for r in range(_ROWS)]
    ids = [id_buffer.data_ptr() + (warp * _ROWS + r) * _BUFFER for r in range(_ROWS)]
    values = [cutlass.Array(Float32, (_REG_SLOTS,), space=cutlass.AddressSpace.rmem) for _ in range(_ROWS)]

    t = tokens - 1 - (cta * _WARPS + warp)
    if t >= 0:
        pos = _token_position(t, lane, cu_q.iterator, cu_k.iterator, frag.iterator, segments)
        own = pos >> _BLOCK_SHIFT  # the own block, and the number of earlier blocks
        out_head_stride = Int64(tokens) * _SLOTS
        out_token = out_ids.iterator + Int64(t) * _SLOTS
        if pos < 0 or own < _SLOTS:
            # Nothing to rank: every earlier block and the own block, or nothing for pos < 0. Two heads per pass.
            slot = lane & (_SLOTS - 1)
            block = Int32(-1)
            if pos >= 0 and slot <= own:
                block = slot
            for pair in cutlass.range(0, heads, 2):
                head = pair + (lane >> 4)
                if head < heads:
                    (out_token + Int64(head) * out_head_stride + slot).store(block)
        else:
            slots = (own + 31) // 32
            chunks = (own + _CHUNK - 1) // _CHUNK
            full_chunks = own // _CHUNK
            has_tail = chunks > full_chunks and chunks > 1
            row0 = scores.iterator + Int64(t) * token_stride
            out0 = out_token
            once = _evict_first_policy()
            for first_head in cutlass.range(0, heads, _ROWS):
                # Rows past the last head repeat the group's first row; their results are not written.
                rows = tuple(row0 + head_stride * r if first_head + r < heads else row0 for r in range(_ROWS))
                # Warm L2 with the next group's rows, one 128-byte line per lane and step.
                if first_head + _ROWS < heads:
                    for base in cutlass.range(0, slots, 32):
                        if base + lane < slots:
                            for r in cutlass.range_constexpr(_ROWS):
                                ahead = row0 + head_stride * (_ROWS + r) if first_head + _ROWS + r < heads else row0 + head_stride * _ROWS
                                prims.prefetch_l2(ahead + (base + lane) * 32)
                # Pass 1: lane maxima. Chunks past the first go through the register slots first (full ones load
                # unpredicated, the trailing partial one masks); the first chunk loads last and stays in registers.
                peaks = tuple(Float32(_NEG_INF) for _ in range(_ROWS))
                for chunk in cutlass.range(1, full_chunks):
                    for r in cutlass.range_constexpr(_ROWS):
                        _load_chunk(rows[r] + chunk * _CHUNK, lane, Int32(_CHUNK), values[r], True)
                    peaks = tuple(_max_of(values[r], peaks[r]) for r in range(_ROWS))
                if has_tail:
                    for r in cutlass.range_constexpr(_ROWS):
                        _load_chunk(rows[r] + (chunks - 1) * _CHUNK, lane, own - (chunks - 1) * _CHUNK, values[r], False)
                    peaks = tuple(_max_of(values[r], peaks[r]) for r in range(_ROWS))
                for group in cutlass.range_constexpr(len(_SLOT_GROUPS)):
                    if slots > _SLOT_GROUPS[group][0]:
                        for slot in cutlass.range_constexpr(_SLOT_GROUPS[group][0], _SLOT_GROUPS[group][1]):
                            for r in cutlass.range_constexpr(_ROWS):
                                values[r][slot] = _load_once_or_nan(rows[r], slot * 32 + lane, own, once)
                for group in cutlass.range_constexpr(len(_SLOT_GROUPS)):
                    if slots > _SLOT_GROUPS[group][0]:
                        for slot in cutlass.range_constexpr(_SLOT_GROUPS[group][0], _SLOT_GROUPS[group][1]):
                            peaks = tuple(cute.arch.fmax(peaks[r], values[r][slot]) for r in range(_ROWS))
                bounds = ()
                for pair in cutlass.range_constexpr(_ROWS // 2):
                    bounds = bounds + _fifteenth_pair(peaks[2 * pair], peaks[2 * pair + 1], lane)

                # Pass 2: the survivors (score >= bound) to shared memory in ascending block order.
                cute.arch.sync_warp()
                counts = tuple(Int32(0) for _ in range(_ROWS))
                for group in cutlass.range_constexpr(len(_SLOT_GROUPS)):
                    if slots > _SLOT_GROUPS[group][0]:
                        for slot in cutlass.range_constexpr(_SLOT_GROUPS[group][0], _SLOT_GROUPS[group][1]):
                            counts = tuple(_append(values[r][slot], slot * 32 + lane, bounds[r], counts[r], lower_lanes, keys[r], ids[r]) for r in range(_ROWS))
                for chunk in cutlass.range(1, full_chunks):
                    for r in cutlass.range_constexpr(_ROWS):
                        _load_chunk(rows[r] + chunk * _CHUNK, lane, Int32(_CHUNK), values[r], True)
                    hit = _max_of(values[0], Float32(_NEG_INF)) >= bounds[0]
                    for r in cutlass.range_constexpr(1, _ROWS):
                        hit = hit or _max_of(values[r], Float32(_NEG_INF)) >= bounds[r]
                    # On long rows most chunks hold no survivor.
                    if prims.vote_sync(_FULL, hit, prims.VoteSync.ANY):
                        counts = tuple(_append_chunk(values[r], chunk * _CHUNK, lane, bounds[r], counts[r], lower_lanes, keys[r], ids[r]) for r in range(_ROWS))
                if has_tail:
                    for r in cutlass.range_constexpr(_ROWS):
                        _load_chunk(rows[r] + (chunks - 1) * _CHUNK, lane, own - (chunks - 1) * _CHUNK, values[r], False)
                    counts = tuple(
                        _append_chunk(values[r], (chunks - 1) * _CHUNK, lane, bounds[r], counts[r], lower_lanes, keys[r], ids[r]) for r in range(_ROWS)
                    )
                cute.arch.sync_warp()

                # Survivors one per lane, in block order (NaN past the count).
                survivors = tuple(_load_survivor(keys[r], ids[r], counts[r], lane) for r in range(_ROWS))
                live = tuple(survivors[r][0] for r in range(_ROWS))
                live_counts = counts
                many = counts[0] > _PICK + 2
                for r in cutlass.range_constexpr(1, _ROWS):
                    many = many or counts[r] > _PICK + 2
                if many:
                    # Several scores to drop: a second fp16 bound over the survivors is cheaper than the drop loop.
                    tight = ()
                    for pair in cutlass.range_constexpr(_ROWS // 2):
                        first, second = live[2 * pair], live[2 * pair + 1]
                        tight = tight + _fifteenth_pair(first if first == first else Float32(_NEG_INF), second if second == second else Float32(_NEG_INF), lane)
                    live = tuple(live[r] if live[r] >= tight[r] else Float32(_NAN) for r in range(_ROWS))
                    live_counts = tuple(cute.arch.popc(_ballot(live[r] == live[r])) for r in range(_ROWS))

                for r in cutlass.range_constexpr(_ROWS):
                    if first_head + r < heads:
                        out = out0 + out_head_stride * r
                        if lane == 0:
                            (out + _PICK).store(own)
                        if counts[r] <= 32:
                            _emit(live[r], survivors[r][1], live_counts[r], lower_lanes, out, own, lane)
                        else:
                            _refine_row(rows[r], own, slots, bounds[r], lane, lower_lanes, keys[r], ids[r], out)
                row0 = row0 + head_stride * _ROWS
                out0 = out0 + out_head_stride * _ROWS


_top_k_kernel.set_name_prefix("cudnn", remove_cutlass_symbol=True)


@cute.jit
def _top_k_host(scores: cute.Tensor, cu_q: cute.Tensor, cu_k: cute.Tensor, frag: cute.Tensor, out_ids: cute.Tensor, stream: cuda_driver.CUstream):
    heads, tokens, _ = scores.shape
    head_stride, token_stride, _ = scores.stride
    _top_k_kernel(scores, cu_q, cu_k, frag, out_ids, Int64(head_stride), Int64(token_stride), Int32(heads), Int32(tokens), Int32(frag.shape[0])).launch(
        grid=(cute.ceil_div(Int32(tokens), _WARPS), 1, 1), block=(_WARPS * 32, 1, 1), stream=stream, min_blocks_per_mp=_MIN_BLOCKS
    )


@lru_cache(maxsize=None)
def _compile_args():
    """Storage-free declarations: symbolic extents and score strides, so one compile serves every call."""
    heads, tokens, blocks, offsets, segments = (cute.sym_int64() for _ in range(5))
    return (
        make_fake_tensor(Float32, (heads, tokens, blocks), (cute.sym_int64(), cute.sym_int64(), 1), assumed_align=4),
        make_fake_compact_tensor(Int32, (offsets,), assumed_align=4),
        make_fake_compact_tensor(Int32, (offsets,), assumed_align=4),
        make_fake_compact_tensor(Int32, (segments,), assumed_align=4),
        make_fake_compact_tensor(Int32, (cute.sym_int64(), cute.sym_int64(), _SLOTS), stride_order=(2, 1, 0), assumed_align=4),
        make_fake_stream(use_tvm_ffi_env_stream=False),
    )


def _compile_key(arch):
    return template_key(globals(), {**locals()}, "compile_top_k")


def compile_top_k(arch):
    """The launcher for ``sm_{arch}a``; cached per device by ``compile_cached``."""
    return compile_cached(
        _top_k_host, *_compile_args(), cache_key=_compile_key(arch), symbol="msa_top_k_forward_host", options=f"--enable-tvm-ffi --gpu-arch=sm_{arch}a"
    )


def launch(block_scores, cu_seqlens_q, cu_seqlens_k, fragment_indices, block_ids, *, arch, stream):
    """Select into the contiguous ``block_ids [H, Tq, 16]`` on ``stream``; ``fragment_indices`` is int32 ``[B]``."""
    if block_ids.numel() == 0:
        return
    compile_top_k(arch)(block_scores, cu_seqlens_q, cu_seqlens_k, fragment_indices, block_ids, stream)
