# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Device helpers for the per-query-head maximum attention logit."""

from dataclasses import dataclass

import cutlass
import cutlass.cute as cute
from cutlass import Boolean, Float32, Int32

from cudnn.flex_attention._compat.cute_dsl_utils import ParamsBase


@cute.jit
def init_max_logit(
    sMaxLogit: cute.Tensor,
    tidx: Int32,
) -> None:
    """Initialize one CTA-local maximum for each query head in the tile."""

    if tidx < cute.size(sMaxLogit):
        sMaxLogit[tidx] = -Float32.inf


@cute.jit
def update_max_logit(
    sMaxLogit: cute.Tensor,
    row_max: Float32,
    row_is_valid: Boolean,
    head_offset: Int32,
    softmax_scale: Float32,
) -> None:
    """Accumulate one valid row maximum into CTA-local shared memory."""

    row_has_visible_score = row_max != -Float32.inf and row_max == row_max
    if row_is_valid and row_has_visible_score:
        value = Float32(0.0) if softmax_scale == Float32(0.0) else row_max * softmax_scale
        cute.arch.atomic_fmax(
            sMaxLogit.iterator + head_offset,
            value,
            sem="relaxed",
            scope="cta",
        )


@cute.jit
def store_max_logit(
    sMaxLogit: cute.Tensor,
    mMaxLogit: cute.Tensor,
    tidx: Int32,
    head_begin: Int32,
) -> None:
    """Commit one CTA-local maximum per query head to the device result."""

    if tidx < cute.size(sMaxLogit):
        value = sMaxLogit[tidx]
        if value != -Float32.inf:
            cute.arch.atomic_fmax(
                mMaxLogit.iterator + head_begin + tidx,
                value,
                sem="relaxed",
                scope="gpu",
            )


@cute.jit
def _cut(cuts, batch, i):
    if cutlass.const_expr(cute.rank(cuts) == 1):
        return cuts[i]
    else:
        return cuts[batch, i]


@cute.jit
def _segment(cuts, batch, position):
    lo = Int32(0)
    if cutlass.const_expr(cuts is not None):
        hi = cuts.shape[-1]
        while lo < hi:
            mid = lo + (hi - lo) // 2
            if _cut(cuts, batch, mid) <= position:
                lo = mid + 1
            else:
                hi = mid
    return lo


@cute.jit
def _store_region(out, q_group, k_group, head, raw, scale):
    if raw != -Float32.inf and raw == raw:
        value = Float32(0) if scale == 0 else raw * scale
        ptr = out.iterator + cute.crd2idx((q_group, k_group, head), out.layout)
        cute.arch.atomic_fmax(ptr, value, sem="relaxed", scope="gpu")


@cute.jit
def accumulate_regions(regions, scores, coords, batch, q_pos, head, q_len, k_start, width: cutlass.Constexpr, coord_offset, scale, pair, tile_max=None):
    """Reduce this lane's masked row fragment, before the score registers become probabilities."""
    out, q_cuts, k_cuts = regions
    if q_pos < q_len:
        if cutlass.const_expr(pair is not None):
            cut = _cut(k_cuts, batch, Int32(0))
            if k_start >= cut:
                pair[1] = (
                    cute.arch.fmax(pair[1], tile_max) if cutlass.const_expr(tile_max is not None) else scores.load().reduce(cute.ReductionOp.MAX, pair[1], 0)
                )
            elif k_start + width - 1 < cut:
                pair[0] = (
                    cute.arch.fmax(pair[0], tile_max) if cutlass.const_expr(tile_max is not None) else scores.load().reduce(cute.ReductionOp.MAX, pair[0], 0)
                )
            else:
                left, right = pair[0], pair[1]
                for c in cutlass.range_constexpr(cute.size(scores)):
                    col = coord_offset + coords[c][1]
                    left = cute.arch.fmax(left, scores[c] if col < cut else -Float32.inf)
                    right = cute.arch.fmax(right, scores[c] if col >= cut else -Float32.inf)
                pair[0], pair[1] = left, right
        else:
            q_group = _segment(q_cuts, batch, q_pos)
            first = _segment(k_cuts, batch, k_start)
            last = _segment(k_cuts, batch, k_start + width - 1)
            if first == last:
                raw = tile_max if cutlass.const_expr(tile_max is not None) else scores.load().reduce(cute.ReductionOp.MAX, -Float32.inf, 0)
                _store_region(out, q_group, first, head, raw, scale)
            elif cutlass.const_expr(k_cuts is not None):
                group = first
                lo = k_start
                while group <= last:
                    hi = Int32(0)
                    if group < last:
                        hi = _cut(k_cuts, batch, group)
                    raw = Float32(-Float32.inf)
                    for c in cutlass.range_constexpr(cute.size(scores)):
                        col = coord_offset + coords[c][1]
                        raw = cute.arch.fmax(raw, scores[c] if col >= lo and (group == last or col < hi) else -Float32.inf)
                    _store_region(out, q_group, group, head, raw, scale)
                    lo = hi
                    if group < last:
                        # Upper bound skips empty intervals from repeated cut points.
                        group = max(group + 1, _segment(k_cuts, batch, hi))
                    else:
                        group = last + 1


@cute.jit
def flush_region_pair(regions, pair, batch, q_pos, head, q_len, scale):
    if q_pos < q_len:
        q_group = _segment(regions[1], batch, q_pos)
        for k_group in cutlass.range_constexpr(2):
            _store_region(regions[0], q_group, k_group, head, pair[k_group], scale)


@dataclass
class _WarpRegionWriter(ParamsBase):
    group: Int32
    head: Int32
    valid: Boolean
    shared: Boolean
    stride: cutlass.Constexpr[int]

    @cute.jit
    def store(self, out, k_group, raw, scale):
        # In PackGQA, lanes for the same query head are interleaved.
        raw = raw if self.valid and raw == raw else -Float32.inf
        if self.shared:
            if cutlass.const_expr(self.stride == 1):
                raw = cute.arch.warp_reduction_max(raw)
            else:
                for bit in cutlass.range_constexpr(5):
                    if cutlass.const_expr((1 << bit) >= self.stride):
                        raw = cute.arch.fmax(raw, cute.arch.shuffle_sync_bfly(raw, offset=1 << bit))
            if cute.arch.lane_idx() < self.stride:
                _store_region(out, self.group, k_group, self.head, raw, scale)
        else:
            _store_region(out, self.group, k_group, self.head, raw, scale)


@cute.jit
def init_row_regions(regions, bins: cutlass.Constexpr, batch, q_pos, head, q_len, head_ratio: cutlass.Constexpr = 1):
    """Prepare one Blackwell softmax lane's logical Q row and output bins."""
    out, q_cuts, k_cuts = regions
    group = _segment(q_cuts, batch, q_pos)
    # PackGQA requires a power-of-two head ratio. Equal lane residues own the same head.
    stride = min(head_ratio, 32)
    source_lane = cute.arch.lane_idx() % stride
    first_group = cute.arch.shuffle_sync(group, source_lane)
    shared = cute.arch.vote_ballot_sync(group == first_group) == -1
    writer = _WarpRegionWriter(group, head, q_pos < q_len, shared, stride)
    maxima, bounds = None, None
    if cutlass.const_expr(bins):
        maxima = cute.make_rmem_tensor(bins, Float32)
        maxima.fill(-Float32.inf)
        if cutlass.const_expr(bins > 1):
            bounds = cute.make_rmem_tensor(bins - 1, Int32)
            for i in cutlass.range_constexpr(bins - 1):
                bounds[i] = _cut(k_cuts, batch, Int32(i))
    return out, k_cuts, batch, writer, maxima, bounds


@cute.jit
def _interval_max(scores, coords, coord_offset, lo, hi):
    selected = cute.make_rmem_tensor(scores.shape, Float32)
    for c in cutlass.range_constexpr(cute.size(scores)):
        col = coord_offset + coords[c][1]
        inside = True
        if cutlass.const_expr(lo is not None):
            inside = col >= lo
        if cutlass.const_expr(hi is not None):
            inside = inside and col < hi
        selected[c] = scores[c] if inside else -Float32.inf
    return selected.load().reduce(cute.ReductionOp.MAX, -Float32.inf, 0)


@cute.jit
def _single_cut_maxima(scores, coords, coord_offset, cut, packet_max):
    # The TMEM load returns consecutive columns in packets of 32. A single
    # cut can split at most one packet. Masked tiles reduce the post-mask scores.
    packet_width: cutlass.Constexpr = 32
    num_packets: cutlass.Constexpr = cute.size(scores) // packet_width
    assert cute.size(scores) == num_packets * packet_width
    if cutlass.const_expr(packet_max is not None):
        assert cute.size(packet_max) == num_packets
    left, right = Float32(-Float32.inf), Float32(-Float32.inf)
    for p in cutlass.range_constexpr(num_packets):
        start = p * packet_width
        packet = cute.make_rmem_tensor(packet_width, Float32)
        for j in cutlass.range_constexpr(packet_width):
            packet[j] = scores[start + j]
        first = coord_offset + coords[start][1]
        last = coord_offset + coords[start + packet_width - 1][1]
        full = packet.load().reduce(cute.ReductionOp.MAX, -Float32.inf, 0) if cutlass.const_expr(packet_max is None) else packet_max[p]
        if last < cut:
            left = cute.arch.fmax(left, full)
        elif cut <= first:
            right = cute.arch.fmax(right, full)
        else:
            before = cute.make_rmem_tensor(packet_width, Float32)
            after = cute.make_rmem_tensor(packet_width, Float32)
            for j in cutlass.range_constexpr(packet_width):
                in_left = coord_offset + coords[start + j][1] < cut
                before[j] = packet[j] if in_left else -Float32.inf
                after[j] = -Float32.inf if in_left else packet[j]
            left = cute.arch.fmax(left, before.load().reduce(cute.ReductionOp.MAX, -Float32.inf, 0))
            right = cute.arch.fmax(right, after.load().reduce(cute.ReductionOp.MAX, -Float32.inf, 0))
    return left, right


@cute.jit
def update_row_regions(state, scores, coords, k_start, width: cutlass.Constexpr, coord_offset, tile_max, scale, packet_max=None):
    """Use the softmax tile maximum directly unless a K cut crosses the tile."""
    out, k_cuts, batch, writer, maxima, bounds = state
    # Real key positions fit int32, including the final partially padded tile.
    end = min(k_start, 0x7FFFFFFF - width) + width
    if cutlass.const_expr(maxima is not None and cute.size(maxima) == 2):
        cut = bounds[0]
        if cut <= k_start:
            maxima[1] = cute.arch.fmax(maxima[1], tile_max)
        elif cut - k_start >= width:
            maxima[0] = cute.arch.fmax(maxima[0], tile_max)
        else:
            left, right = _single_cut_maxima(scores, coords, coord_offset, cut, packet_max)
            maxima[0] = cute.arch.fmax(maxima[0], left)
            maxima[1] = cute.arch.fmax(maxima[1], right)
    elif cutlass.const_expr(maxima is not None):
        bins = cute.size(maxima)
        first, last = Int32(0), Int32(0)
        for i in cutlass.range_constexpr(bins - 1):
            first += Int32(bounds[i] <= k_start)
            last += Int32(bounds[i] < end)
        if first == last:
            for i in cutlass.range_constexpr(bins):
                maxima[i] = cute.arch.fmax(maxima[i], tile_max) if first == i else maxima[i]
        else:
            for i in cutlass.range_constexpr(bins):
                if first <= i and i <= last:
                    lo = None if cutlass.const_expr(i == 0) else bounds[i - 1]
                    hi = None if cutlass.const_expr(i + 1 == bins) else bounds[i]
                    raw = _interval_max(scores, coords, coord_offset, lo, hi)
                    maxima[i] = cute.arch.fmax(maxima[i], raw)
    else:
        # All warp lanes traverse the same K tile. Upper bound skips duplicate cuts.
        lo = k_start
        while lo < end:
            group = _segment(k_cuts, batch, lo)
            hi = end
            if group < k_cuts.shape[-1]:
                hi = min(end, _cut(k_cuts, batch, group))
            raw = tile_max
            if lo != k_start or hi != end:
                raw = _interval_max(scores, coords, coord_offset, lo, hi)
            writer.store(out, group, raw, scale)
            lo = hi


@cute.jit
def finish_row_regions(state, scale):
    out, _, _, writer, maxima, _ = state
    if cutlass.const_expr(maxima is not None):
        for i in cutlass.range_constexpr(cute.size(maxima)):
            writer.store(out, i, maxima[i], scale)


__all__ = [
    "accumulate_regions",
    "finish_row_regions",
    "flush_region_pair",
    "init_max_logit",
    "init_row_regions",
    "store_max_logit",
    "update_max_logit",
    "update_row_regions",
]
