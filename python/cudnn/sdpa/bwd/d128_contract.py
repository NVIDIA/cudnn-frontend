# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Host-only selection and workspace contract for dense d128 backward."""

import functools
import heapq
import math
import re
import struct

ACCUMULATION = "accumulation"
RECOMPUTE = "recompute"
PAIR = "pair"
RELAY = "relay"
WORKSPACE_ALIGNMENT = 256
WORKSPACE_SLACK = WORKSPACE_ALIGNMENT - 16
ABI_VERSION = 3


def validate_dense_bounds(batch, heads, sq, skv, window_left=None):
    """Bound dense MHA declarations before either implementation is selected."""
    if any(type(n) is not int or n <= 0 for n in (batch, heads, sq, skv)):
        raise ValueError("dense d128 dimensions must be positive integers")
    if window_left is not None and (type(window_left) is not int or window_left < 0 or max(sq, skv) + window_left + 129 > 2**31 - 1):
        raise ValueError("dense d128 sliding-window envelope exceeds safe Int32 tile rounding")
    # The recompute body uses Int32 sequence coordinates, including the
    # one-past-tile endpoint and ceil_div(endpoint, 128) in the causal bound.
    if max(sq, skv) > 2**31 - 128:
        raise ValueError("dense d128 sequence envelope exceeds safe Int32 tile rounding")
    # Its one-dimensional grid contains both Q and KV owners. Bounding the
    # full grid also bounds batch/head coordinates and decoder products.
    owners = (sq + 127) // 128 + (skv + 127) // 128
    if batch * heads * owners > 2**31 - 1:
        raise ValueError("dense d128 launch envelope exceeds the grid or Int32 work-id range")
    # The recompute Stats coordinates do not explicitly widen before applying
    # their compact strides; accumulation also uses an Int32 row index.
    if batch * heads * sq > 2**31 - 1:
        raise ValueError("dense d128 Stats index exceeds the Int32 range")
    # Prepared operands normalize singleton pitches to these compact BSHD
    # strides. Every 16-bit tensor-map byte stride must be strictly below 2**40.
    if max(sq, skv) * heads * 128 * 2 >= 2**40:
        raise ValueError("dense d128 BSHD byte stride exceeds the tensor-map stride range")


def _float32(value):
    return struct.unpack("f", struct.pack("f", value))[0]


def validate_accumulation_scale(scale):
    """Check both FP32 scales consumed by the accumulation implementation."""
    try:
        if not math.isfinite(scale) or scale <= 0:
            raise ValueError
        rounded = _float32(scale)
        exponent = _float32(rounded * _float32(1.4426950408889634))
        if not math.isfinite(rounded) or rounded <= 0 or not math.isfinite(exponent) or exponent <= 0:
            raise ValueError
    except (TypeError, ValueError, OverflowError, struct.error):
        raise ValueError("dense d128 accumulation needs a positive attn_scale: attn_scale and attn_scale*log2(e) finite and positive in FP32") from None


def validate_signed_scale(scale):
    """Check the FP32 scales of a body that serves any sign of attn_scale, zero included."""
    try:
        rounded = _float32(scale)
        if not math.isfinite(scale) or not math.isfinite(rounded) or not math.isfinite(_float32(rounded * _float32(1.4426950408889634))):
            raise ValueError
    except (TypeError, ValueError, OverflowError, struct.error):
        raise ValueError("attn_scale requires scale and scale*log2(e) finite in FP32") from None


# The parts the accumulation chain (dense, THD and grouped) is admitted on, BY NAME: GB200 (cc 10.0, the measured part), GB300 (cc 10.3,
# admitted 2026-10-28: the same tcgen05 / cta_group::2 / TMEM / CLC feature set) and Rubin (cc 10.7, admitted 2026-11-03: the same bodies,
# unchanged).  The compile target follows the device in every prepared host (``--gpu-arch sm_{sm}a`` with ``sm = cc[0] * 10 + cc[1]``), so
# admitting a part is this tuple plus the engine row's sm range -- never a copy of a kernel into another arch directory.
ACCUMULATION_CCS = ((10, 0), (10, 3), (10, 7), (11, 0))
# The text every decline off these parts carries (the graph row's declaration check and the THD / grouped standalone adapters pin ONE token).
ACCUMULATION_PARTS = "SM100, SM103, SM107 or SM110 (cc 10.0 / 10.3 / 10.7 / 11.0)"
# The dense MHA envelope of the ``sdpa_bwd_sm100_d128`` row (its ``Capabilities.sm_lo`` / ``sm_hi``, inclusive): the one-launch recompute body
# serves every cc in it, the accumulation chain the ``ACCUMULATION_CCS`` parts only; cc 10.7 closes the range (SM108+ is declined by name
# until a part is admitted).  Read by the engine spec and the dense adapter's ``check_support`` -- one place.
DENSE_SM_RANGE = (100, 107)
# Parts outside that range the row also serves (Thor, cc 11.0: an SM100-class part), as cc pairs and as the engine row's sm codes.
DENSE_EXTRA_CCS = ((11, 0),)
DENSE_EXTRA_SMS = frozenset(major * 10 + minor for major, minor in DENSE_EXTRA_CCS)
DENSE_PARTS = f"SM{DENSE_SM_RANGE[0]}-{DENSE_SM_RANGE[1]}" + "".join(f" or SM{code}" for code in sorted(DENSE_EXTRA_SMS))


def dense_part_admitted(cc) -> bool:
    code = cc[0] * 10 + cc[1]
    return DENSE_SM_RANGE[0] <= code <= DENSE_SM_RANGE[1] or code in DENSE_EXTRA_SMS


# The parts the deterministic kernel pair is measured on; elsewhere a deterministic dense MHA request keeps the recompute body.
PAIR_CCS = ((10, 0), (10, 3), (10, 7))
D192_FP8_CCS = ACCUMULATION_CCS


def select_implementation(cc, dsl_version, batch, heads, sq, skv, scale, d_qk=128, d_v=128, input_bytes=2, ccs=ACCUMULATION_CCS):
    """Choose from plan facts; recompute stays the fallback outside the accumulation envelope.

    The accumulation kernels round both sequence lengths up to whole 128-row
    tiles: TMA zero-fills the tail loads and clips the tail stores and dQ
    reductions, and the tail Stats rows publish -inf, so unaligned S_q / S_kv
    take the same path as aligned ones.
    """
    if tuple(cc) not in ccs or not dsl_version or dsl_version[0] != "nvidia-cutlass-dsl":
        return RECOMPUTE
    match = re.match(r"^(\d+)\.(\d+)\.(\d+)", dsl_version[1])
    if match is None or tuple(map(int, match.groups())) < (4, 8, 0):
        return RECOMPUTE
    if any(type(n) is not int or n <= 0 for n in (batch, heads, sq, skv)):
        return RECOMPUTE
    # The tile rounding and the one-past-tile endpoints must stay Int32.
    if max(sq, skv) > 2**31 - 128:
        return RECOMPUTE
    q_tiles, k_tiles = (sq + 127) // 128, (skv + 127) // 128
    # Stats / delta rows are indexed over the rounded S_q; the grid holds one
    # work item per (batch, head, KV tile).
    if batch > 65535 or heads > 65535 or batch * heads * q_tiles * 128 > 2**31 - 1 or batch * heads * k_tiles > 2**31 - 1:
        return RECOMPUTE
    # The causal scheduler divides Int32 tile ids by swizzle * num_k_tiles.
    # Match the compiled family's Q/dO footprint, including narrower FP8
    # payloads: a smaller row produces a larger scheduler divisor.
    heads_per_l2 = (50 * 1024 * 1024) // (sq * (d_qk + d_v) * input_bytes)
    swizzle = 1 << (heads_per_l2.bit_length() - 1) if heads_per_l2 > 0 else 1
    if swizzle * k_tiles > 2**31 - 1:
        return RECOMPUTE
    if input_bytes == 1:
        # The separate FP8 dQ scheduler sizes its swizzle from K/V, then
        # divides work ids by that swizzle times the number of Q tiles.
        kv_heads_per_l2 = (50 * 1024 * 1024) // (skv * (d_qk + d_v) * input_bytes)
        kv_swizzle = 1 << (kv_heads_per_l2.bit_length() - 1) if kv_heads_per_l2 > 0 else 1
        if kv_swizzle * q_tiles > 2**31 - 1:
            return RECOMPUTE
    if max(sq, skv) * heads * 128 * 2 >= 2**40:
        return RECOMPUTE
    try:
        validate_accumulation_scale(scale)
    except ValueError:
        return RECOMPUTE
    return ACCUMULATION


def workspace_layout(batch, heads, sq, d=128):
    """Return aligned-payload-relative regions and advertised allocation bytes."""
    if any(type(n) is not int or n <= 0 for n in (batch, heads, sq)) or d not in (64, 128, 192):
        raise ValueError("dense d128 workspace dimensions must be positive integers")
    rounded = (sq + 127) // 128 * 128
    dq_bytes = 4 * batch * rounded * heads * d
    delta_bytes = 4 * batch * heads * rounded
    regions = (
        (0, (batch, rounded, heads, d), (rounded * heads * d, heads * d, d, 1)),
        (dq_bytes, (batch, heads, rounded), (heads * rounded, rounded, 1)),
    )
    total = dq_bytes + delta_bytes + WORKSPACE_SLACK
    if total > 2**63 - 1:
        raise ValueError("dense d128 workspace exceeds the signed pointer range")
    return regions, total


PAIR_SPLITS = (1, 2, 4)
# A q-range split's fp32 partial tile costs about this many KV steps of the dK / dV kernel to write and fold back.
_PAIR_SPLIT_STEP_COST = 4.3


def pair_split(batch, heads_kv, skv, sq, ratio, sms, masked=False, causal=False, batch_invariant=False):
    """The split of the pair's dK / dV kernel; 1 without a device SM count.

    Unmasked, the q-range split: the member of PAIR_SPLITS whose wave-quantization tail plus partial traffic is lowest.
    Masked (causal or a left window), a split of the query-head group (:func:`pair_head_split`). Either follows the batch,
    so its bytes may change with the batch; a graph that requests batch invariance gets the batch-1 split for every batch."""
    if not sms or sms <= 0:
        return 1
    if batch_invariant:
        batch = 1
    if masked:
        return pair_head_split(batch, heads_kv, skv, sq, ratio, sms, causal)
    ctas = batch * heads_kv * ((skv + 127) // 128)
    steps = max(1, ratio * ((sq + 127) // 128))

    def cost(split):
        waves = -(-ctas * split // sms)
        tail = (waves * sms - ctas * split) / (waves * sms)
        return tail + _PAIR_SPLIT_STEP_COST * split / steps

    return min(PAIR_SPLITS, key=lambda split: (cost(split), split))


PAIR_MAX_HEAD_SPLIT = 16
# The makespan model prices no partial plane or fold, so past a few waves it still splits into CTAs that walk one or two
# heads each and lose to split 1. Measured caps (B200 / B300): no split once the unsplit grid fills this many waves ...
_PAIR_HEAD_SPLIT_MAX_WAVES = 2.25
# ... and, from one unsplit wave on, past this many waves of the split grid each CTA keeps at least
# _PAIR_HEAD_SPLIT_MIN_HEADS query heads. Below one wave the model's split stands.
_PAIR_HEAD_SPLIT_DENSE_WAVES = 2
_PAIR_HEAD_SPLIT_MIN_HEADS = 4


def pair_head_split(batch, heads_kv, skv, sq, ratio, sms, causal):
    """How many CTAs share each key tile of a masked graph, each walking ``ratio / split`` consecutive query heads: the
    relay chain's makespan model over the pair's grid (top-left diagonal when causal), capped where the split's partial
    planes cost more than it balances. The split depends on the batch count and sets the dK / dV summation order."""
    grid = batch * heads_kv * ((skv + 127) // 128)
    if ratio <= 1 or grid >= _PAIR_HEAD_SPLIT_MAX_WAVES * sms:
        return 1
    model = relay_group_splits(batch, heads_kv, sq, skv, 128, ratio, sms, 0 if causal else None, PAIR_MAX_HEAD_SPLIT)
    return max(
        s
        for s in range(1, model + 1)
        if ratio % s == 0 and (s == 1 or grid < sms or grid * s <= _PAIR_HEAD_SPLIT_DENSE_WAVES * sms or ratio // s >= _PAIR_HEAD_SPLIT_MIN_HEADS)
    )


def pair_workspace_layout(batch, heads, sq, split=1, heads_kv=0, skv=0, d=0):
    """The deterministic pair's scratch: the fp32 delta rows over the 128-row-rounded S_q and, under a split, one fp32 dV
    and one fp32 dK partial plane per (batch, split) over the 128-row-rounded S_kv."""
    if any(type(n) is not int or n <= 0 for n in (batch, heads, sq)):
        raise ValueError("dense d128 workspace dimensions must be positive integers")
    if type(split) is not int or not 1 <= split <= PAIR_MAX_HEAD_SPLIT or (split > 1 and any(type(n) is not int or n <= 0 for n in (heads_kv, skv, d))):
        raise ValueError("dense d128 split must be 1-16 with positive KV dimensions")
    rounded = (sq + 127) // 128 * 128
    regions = [(0, (batch, heads, rounded), (heads * rounded, rounded, 1))]
    total = 4 * batch * heads * rounded
    if split > 1:
        rows = (skv + 127) // 128 * 128
        plane = (split * batch, rows, heads_kv, d)
        strides = (rows * heads_kv * d, heads_kv * d, d, 1)
        part_bytes = 4 * split * batch * rows * heads_kv * d
        regions.append((total, plane, strides))
        regions.append((total + part_bytes, plane, strides))
        total += 2 * part_bytes
    total += WORKSPACE_SLACK
    if total > 2**63 - 1:
        raise ValueError("dense d128 workspace exceeds the signed pointer range")
    return tuple(regions), total


def validate_relay_launch(batch, heads):
    """The relay chain's launches place the batch and the query heads on grid.y / grid.z."""
    if batch > 65535 or heads > 65535:
        raise ValueError("relay chain batch and query-head counts must be at most 65535")


def relay_halves(d):
    """The head-dim halves the relay chain splits a head into: two 128-column halves at D 256, otherwise one."""
    return 2 if d == 256 else 1


# The split model's costs in 64-row query steps: a CTA's fixed work (resident tiles, fp32 partial stores), and the fold's
# per-SM share of each split's partial key tiles. Fit to H100 split sweeps.
_SPLIT_CTA_OVERHEAD = 4
_SPLIT_FOLD_COST = 2
_SPLIT_MAX_ITEMS = 1 << 15
# a split must beat no split by this predicted margin; below it the model's error exceeds the gain
_SPLIT_MIN_GAIN = 0.9


def _split_makespan(batch, kv_heads, sq, skv, d, ratio, splits, sms, diagonal_offset):
    """Greedy start-order makespan of the key-owner grid: each CTA's query steps plus its fixed work, claimed key-tile-major
    (heaviest causal tiles first), plus the fold."""
    nk, tiles = (skv + 127) // 128, (sq + 63) // 64
    counts = []
    for k in range(nk):
        if diagonal_offset is None:
            counts.append(tiles)
        else:
            first = max(0, k * 128 - diagonal_offset) // 64
            counts.append(max(0, tiles - first))
    work = [c * (ratio // splits) + _SPLIT_CTA_OVERHEAD for c in counts for _ in range(splits)]
    slots = [0] * min(sms, batch * kv_heads * relay_halves(d) * len(work))
    end = 0
    for _ in range(batch * kv_heads * relay_halves(d)):
        for w in work:
            t = heapq.heappop(slots) + w
            end = max(end, t)
            heapq.heappush(slots, t)
    fold = _SPLIT_FOLD_COST * splits * batch * kv_heads * nk * 2 / sms if splits > 1 else 0
    return end + fold


@functools.lru_cache(maxsize=1024)
def relay_group_splits(batch, kv_heads, sq, skv, d, ratio, sms, diagonal_offset=None, max_split=None):
    """How many CTAs share each key tile, each walking ``ratio / splits`` of its query heads (a divisor of the ratio).

    Splitting fills a grid of ``batch * kv_heads * ceil(S_kv / 128)`` CTAs (twice that at D 256) that leaves SMs idle, and
    evens out causal key tiles of unequal length; each split adds fixed work per CTA and an fp32 dK / dV partial plane. The
    pick minimizes a greedy schedule of the grid in claim order. The split depends on the batch count and sets the dK / dV
    summation order, so a deterministic (batch-invariant) request must not use it."""
    if ratio <= 1 or sms <= 0:
        return 1
    if batch * kv_heads * relay_halves(d) * ((skv + 127) // 128) * ratio > _SPLIT_MAX_ITEMS:
        return 1
    candidates = [s for s in range(1, min(ratio, max_split or ratio) + 1) if ratio % s == 0]
    cost = {s: _split_makespan(batch, kv_heads, sq, skv, d, ratio, s, sms, diagonal_offset) for s in candidates}
    pick = min(candidates, key=lambda s: (cost[s], s))
    return pick if cost[pick] < _SPLIT_MIN_GAIN * cost[1] else 1


def relay_workspace_layout(batch, heads, sq, d, kv_heads=None, skv=None, dv=None, splits=1):
    """The ordered-relay chain's scratch: the fp32 dQ accumulator and delta rows over the 128-row-rounded S_q, then one
    int32 turn counter per (batch, query head, 64-row query tile) and one key-tile ticket per (batch, query head), both
    repeated per 128-column head-dim half at D 256. A split query-head group (``splits`` > 1) adds the fp32 dK and dV
    partial planes, ``(batch * splits, S_kv rounded to 128, H_kv, D)`` each."""
    if any(type(n) is not int or n <= 0 for n in (batch, heads, sq)) or d not in (64, 128, 192, 256):
        raise ValueError("relay workspace dimensions must be positive integers with a head dimension of 64, 128, 192 or 256")
    if type(splits) is not int or splits <= 0 or (splits > 1 and any(type(n) is not int or n <= 0 for n in (kv_heads, skv, dv))):
        raise ValueError("a split relay workspace needs positive KV heads, S_kv and D_V")
    rounded = (sq + 127) // 128 * 128
    # per half: one turn counter per 64-row query tile, then the head's key-tile ticket
    slots = relay_halves(d) * (rounded // 64 + 1)
    dq_bytes = 4 * batch * rounded * heads * d
    delta_bytes = 4 * batch * heads * rounded
    turn_bytes = 4 * batch * heads * slots
    regions = (
        (0, (batch, rounded, heads, d), (rounded * heads * d, heads * d, d, 1)),
        (dq_bytes, (batch, heads, rounded), (heads * rounded, rounded, 1)),
        (dq_bytes + delta_bytes, (batch, heads, slots), (heads * slots, slots, 1)),
    )
    total = dq_bytes + delta_bytes + turn_bytes
    if splits > 1:
        kv_rounded = (skv + 127) // 128 * 128
        for width in (d, dv):
            offset = (total + WORKSPACE_ALIGNMENT - 1) // WORKSPACE_ALIGNMENT * WORKSPACE_ALIGNMENT
            regions += ((offset, (batch * splits, kv_rounded, kv_heads, width), (kv_rounded * kv_heads * width, kv_heads * width, width, 1)),)
            total = offset + 4 * batch * splits * kv_rounded * kv_heads * width
    total += WORKSPACE_SLACK
    if total > 2**63 - 1:
        raise ValueError("relay workspace exceeds the signed pointer range")
    return regions, total


def validate_launch(pointers, spans, workspace, workspace_bytes, scale, overlaps=None, *, signed_scale=False):
    """Validate current addresses and scale before any of the three launches. ``overlaps(i, j)`` refines a gradient whose
    extent meets operand ``j``'s (interleaved runs of one buffer share an extent without sharing an address). Only a body
    that serves any sign of attn_scale passes ``signed_scale``; the others need it positive."""
    (validate_signed_scale if signed_scale else validate_accumulation_scale)(scale)
    if len(pointers) != 9 or len(spans) != 9:
        raise ValueError("dense d128 accumulation requires nine bound operands")
    if workspace <= 0 or workspace % 16 or workspace + workspace_bytes > 2**63 - 1:
        raise ValueError("dense d128 accumulation needs an aligned caller workspace within the signed pointer range")
    for i, (ptr, span) in enumerate(zip(pointers, spans)):
        if ptr <= 0 or span <= 0 or ptr + span > 2**63 - 1:
            raise ValueError("dense d128 operand exceeds the signed pointer range")
        if ptr < workspace + workspace_bytes and workspace < ptr + span:
            raise ValueError("dense d128 caller workspace overlaps an operand")
        if i >= 6:
            for j in range(i):
                if ptr < pointers[j] + spans[j] and pointers[j] < ptr + span and (overlaps is None or overlaps(i, j)):
                    raise ValueError("dense d128 gradient output overlaps another operand")
