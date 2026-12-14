# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# This kernel is derived from cuDNN, NVIDIA Corporation.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Exact intra-tile decay for steep key channels in the GDN-2 and KDA BT = 16 kernels.

The chunk kernels split the intra-tile decay of key channel d between tokens t >= s,
``2^(g[t, d] - g[s, d])`` with ``g`` the inclusive log2 gate prefix inside the 16-token
tile, across the two operands of one register MMA: K decay / Q decay carry
``exp2(+g[t, d])`` and K inv carries ``rcp(exp2(g[s, d]))``.  Once a prefix falls below
-126, ``exp2(+g)`` leaves the fp32 normal range, the approximate reciprocal returns inf,
and ``0 * inf`` turns KK, A and the state update NaN for the rest of the sequence.

A channel needs exact decay when its prefix falls below the dtype threshold (``-120`` for bf16, ``-14`` for fp16),
or its raw key magnitude makes the inverse operand unsafe. Normalized keys have magnitude at most one;
``channel_needs_exact_decay`` also bounds unnormalized keys before selecting the path.

Dispatch.  The steep path costs registers and code even where it never runs, so a ``STEEP_FAST`` kernel's ``host``
launches it twice (``cfg.steep_mode``):

- ``STEEP_FAST``: the original arithmetic plus a range check and one ballot per scan warp; a warp that finds a steep channel stores 1 into
  the second int32 of the kernel's scheduler slot, which the prologue zeroes every call.  A steep tile's outputs are
  garbage at this point.
- ``STEEP_EXACT``: launched right after, from the same host, with the steep path compiled in.  Every thread exits on
  entry while the flag is 0, so a call without a steep tile pays one empty launch; otherwise the kernel redoes the whole
  launch exactly (pulling tiles off the flag int, past its 1), overwriting every output before the next kernel reads it.
  No host synchronisation is involved, so the pair is safe under CUDA graphs and ``torch.compile``.
- ``STEEP_OFF``: chosen by ``steep_mode_for`` when no tile can be steep.  Under the safe gate with normalized keys a tile's
  log2 prefix stays above ``BT * gate_scale_log2``; when that floor is above the dtype's steep threshold the kernel runs
  once, without the vote or the scratch, and no exact twin is compiled.
A launch whose output aliases a state it reads (``overwrite_initial_state``, a ``state_indices`` pool, the backward's
``d_initial_state`` over ``d_final_state``) reads that state from a workspace snapshot (common/state_snapshot.py), so
the exact launch never reads the fast launch's garbage.

The steep path (``STEEP_EXACT``):

- the gate scan retains individual token decay factors ``exp2(g)`` (at most 1) for steep channels on exchange rows
  ``0 .. BT - 2``; the final token's factor goes to a per-channel array. The last exchange row retains ``exp2(prefix)``
  for state decay. Ballot bits select this representation, including zero gates and padding;
- exact decay multiplies only the intervening token factors: one FMUL per step, no ``exp2``. Subtracting inclusive fp32
  prefixes would lose small gates after a large negative spike; a product of factors at most 1 can only underflow.
  Interval walks run all ``BT`` tokens, multiplying by 1 / adding 0 outside the interval, so loads issue ahead of the chain;
- the row stage selects valid scales before constructing operands (``row_operand_scales``): K decay / Q decay use
  ``exp2(g[t])``, which may underflow to zero harmlessly; K inv and K restore use
  ``k[t] * exp2(g[BT - 1] - g[t])``, whose exponent is never positive;
- ``steep_row_corrections`` adds the steep channels' exact KK and A entries, every
  exponent ``g[t] - g[s] <= 0``, minus the products the register MMAs formed with
  their K inv column; the register-MMA warps add the corrections to their
  accumulators;
- the backward picks bounded per-channel scales before it assembles gradients (``gradient_operand_scales``), so it
  never reads token factors as prefix exponentials and repairs those lanes afterwards; ``steep_grad_corrections`` adds the
  exact intra-tile terms. Where one lane owns a channel at every token (``d_k = 128``), ``steep_grad_corrections_warp``
  and ``steep_dk_restore_warp`` hand a steep channel's tokens to one lane each instead of walking them in series;
- per-element steep work runs in zero- or one-trip loops, and row corrections visit only set ballot bits: ptxas
  predicates a branch-free ``if`` body, which then issues on every mild lane;
- ``common/gdn2_state_grad.py`` retains the steep channels' original state gradients in FP32 scratch. Their tensor-core
  operand is zero; bounded FP32 projections supply dU, restored dK and dGate. Decay is applied before the gate dot
  product. This avoids overflowing a finite FP32 seed or carry when it is packed into FP16.

Synchronisation invariants of the steep path:

- per-group scan ballots alternate between two slots where a mild tile skips the exact path's final group barrier, so
  its next iteration can publish before every warp has read the previous ballots; the next scan's publication barrier
  keeps a group from running two iterations ahead. Last-token and norm scratch stay behind that final barrier. The
  ``alternating`` gate pattern covers mild/steep transitions in every scan group;
- correction rows come from single-lane stores, and the async-proxy fence orders only the issuing thread's accesses:
  every lane fences, the warp joins (``bar.warp.sync``), then one elected lane arrives on the K/Q-ready barriers, so
  both modes keep warp-sized counts. Readers join before an elected lane releases a correction stage;
- on a mild tile the exact backward keeps the fast schedule: compute group 2 releases the FP32 dstate, U and raw stages
  where the fast kernel does, and compute group 1 skips the waits that only feed the steep dU term (the tile's steep
  words are visible since its decay-scale wait);
- the exact backward's dA and dM writers both arrive on the existing diagonal-ready barrier after waiting for its slot,
  counted directly. ``STEEP_FAST`` keeps the single-producer count because it does not consume the dM copy;
- the public summary ops have no overwrite attribute, so their state outputs never alias and their wrappers launch
  ``STEEP_FAST``.
"""

import cutlass
import cutlass.cute as cute
import cutlass.experimental.primitives as nvvm

from cutlass.cute.arch.nvvm_wrappers import inline_ptx

from cudnn.frost.tile_dsl.pointwise import fmax_f32, opaque_f32, sigmoid
from cudnn.frost.tile_dsl.swizzle import swizzle_xor_128b

STEEP_LOG2_PREFIX: float = -120.0
"""bf16 operands: a key channel whose inclusive log2 gate prefix inside a tile falls below this is steep for the tile.
``exp2`` of the prefix reaches the fp32 (and bf16) normal floor, ``2^-126``, six binades further down."""

STEEP_LOG2_PREFIX_FP16: float = -14.0
"""fp16 operands: K inv = k * 2^-g reaches the fp16 maximum, ``65504 ~ 2^16``, two binades further down."""


STEEP_OFF: int = -1
"""Kernel ``cfg.steep_mode``: no tile of this configuration can be steep; the original arithmetic alone, one launch."""

STEEP_FAST: int = 0
"""Kernel ``cfg.steep_mode``: the original arithmetic plus the steep vote; a steep tile raises the call's steep flag.
``host`` follows the launch with a ``STEEP_EXACT`` launch of the same kernel."""

STEEP_EXACT: int = 1
"""The exact kernel of a ``STEEP_FAST`` launch: every thread exits on entry unless the flag is raised, else it redoes
the whole launch with the steep path, pulling tiles from its own ticket."""

STEEP_COOP_MAX: int = 16
"""The most steep channels a warp's exact backward hands out one token per lane (``steep_grad_corrections_warp``,
``steep_dk_restore_warp``). Past this every lane walks its own tokens: with most lanes steep, the gathers and per-pass
state reloads cost more than the parallelism saves."""

STEEP_FLAG_SLOT: int = 1
"""The steep flag and the exact launch's ticket share the second int32 of the kernel's scheduler slot, which the
prologue zeroes with the first: 0 means no steep tile, and the exact launch's tickets start at the 1 the fast launch
stored."""


def steep_mode_for(io_dtype, l2norm: bool, safe_gate: bool, gate_scale_log2: float, b_t: int) -> int:
    """The steep mode of a configuration: ``STEEP_OFF`` when no BT-token tile can hold a steep key channel, else ``STEEP_FAST``.

    Under the safe gate every token's log2 gate lies in ``(gate_scale_log2, 0)``, so a tile's prefix never falls below
    ``b_t * gate_scale_log2``, and normalized keys leave the prefix as the only bound on the inverse operand."""
    if not (safe_gate and l2norm):
        return STEEP_FAST
    threshold = STEEP_LOG2_PREFIX_FP16 if io_dtype == cutlass.Float16 else STEEP_LOG2_PREFIX
    return STEEP_FAST if b_t * abs(float(gate_scale_log2)) >= -threshold else STEEP_OFF


@cute.jit
def steep_exit_unless_flagged(cfg: cutlass.Constexpr, flag_slot):
    """``STEEP_EXACT`` kernel entry, after the grid-dependency wait: leave unless the fast launch raised the flag.

    Do not trigger dependents here. An early trigger lets the next persistent kernel's CTAs be dispatched while this
    grid's CTAs are still being placed, and that kernel then ran about 12% slower (B300, mild gates). Its dependents
    launch when this grid completes, which they wait for anyway."""
    if cutlass.const_expr(cfg.steep_mode == STEEP_EXACT):
        if flag_slot[STEEP_FLAG_SLOT] == cutlass.Int32(0):
            nvvm.exit()


@cute.jit
def steep_raise_flag(cfg: cutlass.Constexpr, flag_slot, steep_word, lane_idx):
    """``STEEP_FAST`` scan: a warp whose ballot found a steep channel raises the flag (idempotent, never read back)."""
    if cutlass.const_expr(cfg.steep_mode == STEEP_FAST):
        if steep_word != 0:
            if lane_idx == 0:
                flag_slot[STEEP_FLAG_SLOT] = cutlass.Int32(1)


@cute.jit
def steep_ticket(cfg: cutlass.Constexpr, mScheduler):
    """The next ticket off the scheduler slot: the first int32, or under ``STEEP_EXACT`` the flag slot past its 1."""
    fetched = cutlass.Int32(0)
    if cutlass.const_expr(cfg.steep_mode == STEEP_EXACT):
        fetched = cutlass.Int32(nvvm.atomicrmw("add", mScheduler.iterator + STEEP_FLAG_SLOT, cutlass.Int32(1), mem_order="relaxed", syncscope="gpu")) - 1
    else:
        fetched = cutlass.Int32(nvvm.atomicrmw("add", mScheduler.iterator, cutlass.Int32(1), mem_order="relaxed", syncscope="gpu"))
    return fetched


@cute.jit
def exchange_offset(cfg: cutlass.Constexpr, row, channel):
    """Element offset of ``(row, channel)`` in one ``[BT, DK]`` fp32 gate-exchange stage."""
    seg = channel // 32
    return seg * (cfg.b_t * 32) + row * 32 + swizzle_xor_128b(row ^ seg, channel - seg * 32, elem_bytes=4)


@cute.jit
def raw_offset(cfg: cutlass.Constexpr, row, channel):
    """Element offset of ``(row, channel)`` in one ``[BT, DK]`` 16-bit row-major operand tile."""
    seg = channel // 64
    return seg * (cfg.b_t * 64) + row * 64 + swizzle_xor_128b(row, channel - seg * 64, elem_bytes=2)


@cute.jit
def channel_needs_exact_decay(cfg: cutlass.Constexpr, prefix, raw_k_ptr, channel):
    """Bound the inverse operand over a channel before selecting its decay path.

    Normalized keys have magnitude at most one. Otherwise scan the raw tile
    and reserve one binade below the operand maximum for reciprocal rounding.
    The last prefix is the minimum, so this bounds every row's inverse.
    """
    threshold = cutlass.Float32(STEEP_LOG2_PREFIX_FP16 if cfg.io_dtype == cutlass.Float16 else STEEP_LOG2_PREFIX)
    if cutlass.const_expr(not cfg.l2norm):
        max_key = cutlass.Float32(1.0)
        for row in cutlass.range(cfg.b_t, unroll=1):
            key = (raw_k_ptr + raw_offset(cfg, row, channel)).load().to(cutlass.Float32)
            max_key = cute.math.max(max_key, cute.math.abs(key))
        limit = cutlass.Float32(15.0 if cfg.io_dtype == cutlass.Float16 else 127.0)
        threshold = cute.math.max(threshold, cute.math.log2(max_key) - limit)
    return prefix < threshold


@cute.jit
def _warp_max_raw_k_bits(
    cfg: cutlass.Constexpr,
    raw_k_ptr,
    channel,
    channel_rows: cutlass.Constexpr,
    lane_idx,
) -> cutlass.Int32:
    """Warp-wide max unsigned 15-bit magnitude across ``raw_k[0..BT-1, warp_channels]``.

    Loads the warp's ``[16, channel_rows]`` BF16/FP16 tile via 128-bit bank-conflict-free
    vector loads (2 loads/lane for 32 channels, 1 load/lane for 16 channels) and reduces
    with packed ``max.NaN`` + ``redux.sync.max.u32``.  Propagates Inf/NaN (>= inf_bits)
    so the caller falls back to the exact per-channel scan whenever any lane could be steep.
    """
    tag = "f16" if cfg.io_dtype == cutlass.Float16 else "bf16"
    if cutlass.const_expr(channel_rows == 32):
        warp_base = channel - lane_idx
        seg = warp_base // 64
        seg_col0 = warp_base - seg * 64
        group = lane_idx // 4
        c_blk = lane_idx & 3
        # Order rows so each 8-lane LDS.128 wavefront hits disjoint 16-byte swizzle halves (0 bank conflicts).
        r0 = (group & 1) * 4 + (group // 2)
        c0 = seg_col0 + c_blk * 8
        off0 = seg * (cfg.b_t * 64) + r0 * 64 + swizzle_xor_128b(r0, c0, elem_bytes=2)
        v0 = (raw_k_ptr + off0).load(count=8, alignment=16).bitcast(cutlass.Int32)
        v1 = (raw_k_ptr + off0 + 8 * 64).load(count=8, alignment=16).bitcast(cutlass.Int32)
        return inline_ptx(
            "{ .reg .b32 a0, a1, a2, a3, b0, b1, b2, b3, m0, m1, m2, m3, lo, hi, lm;\n"
            "and.b32 a0, $1, 0x7fff7fff; and.b32 a1, $2, 0x7fff7fff;\n"
            "and.b32 a2, $3, 0x7fff7fff; and.b32 a3, $4, 0x7fff7fff;\n"
            "and.b32 b0, $5, 0x7fff7fff; and.b32 b1, $6, 0x7fff7fff;\n"
            "and.b32 b2, $7, 0x7fff7fff; and.b32 b3, $8, 0x7fff7fff;\n"
            f"max.NaN.{tag}x2 m0, a0, b0; max.NaN.{tag}x2 m1, a1, b1;\n"
            f"max.NaN.{tag}x2 m2, a2, b2; max.NaN.{tag}x2 m3, a3, b3;\n"
            f"max.NaN.{tag}x2 m0, m0, m1; max.NaN.{tag}x2 m2, m2, m3;\n"
            f"max.NaN.{tag}x2 m0, m0, m2;\n"
            "and.b32 lo, m0, 0xffff; shr.u32 hi, m0, 16;\n"
            "max.u32 lm, lo, hi;\n"
            "redux.sync.max.u32 $0, lm, 0xffffffff; }",
            write_only_types=[cutlass.Int32],
            read_only_args=[v0[0], v0[1], v0[2], v0[3], v1[0], v1[1], v1[2], v1[3]],
        )
    else:
        warp_base = channel - (lane_idx & 15)
        seg = warp_base // 64
        seg_col0 = warp_base - seg * 64
        group = lane_idx // 2
        c_blk = lane_idx & 1
        r0 = (group & 3) * 2 + ((group // 4) & 1) + (group // 8) * 8
        c0 = seg_col0 + c_blk * 8
        off0 = seg * (cfg.b_t * 64) + r0 * 64 + swizzle_xor_128b(r0, c0, elem_bytes=2)
        v0 = (raw_k_ptr + off0).load(count=8, alignment=16).bitcast(cutlass.Int32)
        return inline_ptx(
            "{ .reg .b32 a0, a1, a2, a3, m0, m1, lo, hi, lm;\n"
            "and.b32 a0, $1, 0x7fff7fff; and.b32 a1, $2, 0x7fff7fff;\n"
            "and.b32 a2, $3, 0x7fff7fff; and.b32 a3, $4, 0x7fff7fff;\n"
            f"max.NaN.{tag}x2 m0, a0, a1; max.NaN.{tag}x2 m1, a2, a3;\n"
            f"max.NaN.{tag}x2 m0, m0, m1;\n"
            "and.b32 lo, m0, 0xffff; shr.u32 hi, m0, 16;\n"
            "max.u32 lm, lo, hi;\n"
            "redux.sync.max.u32 $0, lm, 0xffffffff; }",
            write_only_types=[cutlass.Int32],
            read_only_args=[v0[0], v0[1], v0[2], v0[3]],
        )


@cute.jit
def classify_steep_channel(cfg: cutlass.Constexpr, prefix, raw_k_ptr, channel, channel_rows: cutlass.Constexpr, flag_slot, lane_idx):
    """Classify a scan lane, mask duplicate lanes, and flag a FAST relaunch.

    Callers retain ownership of stage offsets, scratch stores and barriers.
    """
    channel_steep = cutlass.Boolean(False)
    word = cutlass.Int32(0)
    if cutlass.const_expr(cfg.steep_mode != STEEP_OFF):
        if cutlass.const_expr(
            not cfg.l2norm
            and cfg.b_t == 16
            and (channel_rows == 32 or channel_rows == 16)
            and (cfg.io_dtype == cutlass.Float16 or cfg.io_dtype == cutlass.BFloat16)
        ):
            warp_max_u32 = _warp_max_raw_k_bits(cfg, raw_k_ptr, channel, channel_rows, lane_idx)
            if cutlass.const_expr(cfg.io_dtype == cutlass.Float16):
                inf_bits = cutlass.Int32(0x7C00)
                exp_bound = (warp_max_u32 >> cutlass.Int32(10)).to(cutlass.Float32) - cutlass.Float32(29.0)
                upper_thresh = fmax_f32(opaque_f32(STEEP_LOG2_PREFIX_FP16), exp_bound)
            else:
                inf_bits = cutlass.Int32(0x7F80)
                exp_bound = (warp_max_u32 >> cutlass.Int32(7)).to(cutlass.Float32) - cutlass.Float32(253.0)
                upper_thresh = fmax_f32(opaque_f32(STEEP_LOG2_PREFIX), exp_bound)
            maybe_steep = (warp_max_u32 >= inf_bits) or (prefix < upper_thresh)
            any_maybe = cutlass.Int32(nvvm.vote_sync(0xFFFFFFFF, maybe_steep, nvvm.VoteSync.BALLOT))
            if cutlass.const_expr(channel_rows < cfg.threads_per_warp):
                any_maybe = any_maybe & cutlass.Int32((1 << channel_rows) - 1)
            if any_maybe != cutlass.Int32(0):
                channel_steep = channel_needs_exact_decay(cfg, prefix, raw_k_ptr, channel)
                word = cutlass.Int32(nvvm.vote_sync(0xFFFFFFFF, channel_steep, nvvm.VoteSync.BALLOT))
                if cutlass.const_expr(channel_rows < cfg.threads_per_warp):
                    word = word & cutlass.Int32((1 << channel_rows) - 1)
                steep_raise_flag(cfg, flag_slot, word, lane_idx)
        else:
            channel_steep = channel_needs_exact_decay(cfg, prefix, raw_k_ptr, channel)
            word = cutlass.Int32(nvvm.vote_sync(0xFFFFFFFF, channel_steep, nvvm.VoteSync.BALLOT))
            if cutlass.const_expr(channel_rows < cfg.threads_per_warp):
                word = word & cutlass.Int32((1 << channel_rows) - 1)
            steep_raise_flag(cfg, flag_slot, word, lane_idx)
    return channel_steep, word


@cute.jit
def encode_gate_exchange(
    cfg: cutlass.Constexpr,
    prefix,
    raw_k_ptr,
    channel,
    channel_rows: cutlass.Constexpr,
    flag_slot,
    lane_idx,
    scan_warp,
    token_logs,
    values,
    words_ptr,
    log_last_ptr,
    channel_active=True,
):
    """Classify a channel and encode its exchange registers and scan metadata.

    ``values`` always holds inclusive log2 prefixes on entry. Exact steep
    channels retain token decay factors ``exp2(g)`` except in the last row,
    which always holds the state-decay exponential. Callers own exchange stores,
    stage selection and publication barriers; this helper never synchronizes.
    """
    channel_steep, word = classify_steep_channel(cfg, prefix, raw_k_ptr, channel, channel_rows, flag_slot, lane_idx)
    if cutlass.const_expr(cfg.steep_mode == STEEP_EXACT):
        if lane_idx == 0:
            (words_ptr + scan_warp).store(word)
        if word != 0:
            if channel_steep:
                if channel_active:
                    (log_last_ptr + channel).store(cute.math.exp2(token_logs[cfg.b_t - 1], fastmath=True))
    for row in cutlass.range_constexpr(cfg.b_t):
        values[row] = cute.math.exp2(values[row], fastmath=True)
    if cutlass.const_expr(cfg.steep_mode == STEEP_EXACT):
        for _ in cutlass.range(cutlass.Int32(channel_steep), unroll=1):
            for row in cutlass.range_constexpr(cfg.b_t - 1):
                values[row] = cute.math.exp2(token_logs[row], fastmath=True)
    return word


@cute.jit
def steep_tile_mask(cfg: cutlass.Constexpr, words_ptr):
    """Read the tile's four scan-warp ballots; FAST never reads exact-path scratch."""
    mask = cutlass.Int32(0)
    if cutlass.const_expr(cfg.steep_mode == STEEP_EXACT):
        mask = (words_ptr.load() | (words_ptr + 1).load()) | ((words_ptr + 2).load() | (words_ptr + 3).load())
    return mask


@cute.jit
def lane_steep_bits(cfg: cutlass.Constexpr, words_ptr, lane_in_row_group, channel_rows: cutlass.Constexpr[int]):
    """The steep channels a row-stage lane owns: bit ``h * 8 + j`` is channel ``h * 64 + lane_in_row_group * 8 + j``.

    ``words_ptr`` holds one ballot word per scan warp; channel ``c`` is bit ``c % channel_rows`` of word
    ``c // channel_rows``."""
    bits = cutlass.Int32(0)
    for dim_half in cutlass.range_constexpr(cfg.d_k // 64):
        first = dim_half * 64 + lane_in_row_group * 8
        word = (words_ptr + first // channel_rows).load()
        bits = bits | (((word >> (first % channel_rows)) & 0xFF) << (dim_half * 8))
    return bits


@cute.jit
def steep_channel_bit(words_ptr, channel, channel_rows: cutlass.Constexpr[int]):
    """1 if ``channel`` is steep in the ballot words at ``words_ptr`` (one word per scan warp of ``channel_rows`` channels), else 0."""
    return ((words_ptr + channel // channel_rows).load() >> (channel % channel_rows)) & 1


@cute.jit
def steep_beta(cfg: cutlass.Constexpr, beta_ptr, row, channel):
    """The erase gate the operands used, from the chunk's raw beta tile (beta_eff under the guard, written back).

    KDA passes ``None``: its scalar beta is applied outside the K decay operand and the strict dM tile, so 1."""
    beta = cutlass.Float32(1.0)
    if cutlass.const_expr(beta_ptr is not None):
        beta = (beta_ptr + raw_offset(cfg, row, channel)).load().to(cutlass.Float32)
        if cutlass.const_expr(cfg.beta_sigmoid and not cfg.beta_guard):
            beta = (sigmoid(beta) * (2.0 if cfg.allow_neg_eigval else 1.0)).to(cfg.io_dtype).to(cutlass.Float32)
    return beta


@cute.jit
def steep_token_factor(cfg: cutlass.Constexpr, exchange_ptr, log_last_ptr, row, channel):
    """Read a steep channel's per-token decay factor ``exp2(g)``, 1 on padding."""
    value = (log_last_ptr + channel).load()
    if row < cfg.b_t - 1:
        value = (exchange_ptr + exchange_offset(cfg, row, channel)).load()
    return value


@cute.jit
def steep_interval_factor(cfg: cutlass.Constexpr, exchange_ptr, log_last_ptr, start, end, channel):
    """Multiply [start, end) directly: prefix subtraction loses mild gates after large spikes."""
    total = cutlass.Float32(1.0)
    for token in cutlass.range_constexpr(cfg.b_t):
        factor = steep_token_factor(cfg, exchange_ptr, log_last_ptr, token, channel)
        if token < start:
            factor = cutlass.Float32(1.0)
        if token >= end:
            factor = cutlass.Float32(1.0)
        total = total * factor
    return total


@cute.jit
def steep_decay_scale(cfg: cutlass.Constexpr, exchange_ptr, log_last_ptr, row, channel):
    """A steep channel's K decay / Q decay scale on ``row``, ``exp2(g[row])``, at most 1 (may underflow to zero)."""
    return steep_interval_factor(cfg, exchange_ptr, log_last_ptr, 0, row + 1, channel)


@cute.jit
def steep_restore_scale(cfg: cutlass.Constexpr, exchange_ptr, log_last_ptr, row, channel):
    """A steep channel's K inv / K restore scale on ``row``, ``exp2(g[BT - 1] - g[row])``, at most 1."""
    return steep_interval_factor(cfg, exchange_ptr, log_last_ptr, row + 1, cfg.b_t, channel)


@cute.jit
def steep_row_scales(cfg: cutlass.Constexpr, exchange_ptr, log_last_ptr, row, channel):
    """:func:`steep_decay_scale` and :func:`steep_restore_scale` of ``row`` from one pass over the tile's factors (same products, same order)."""
    decay = cutlass.Float32(1.0)
    restore = cutlass.Float32(1.0)
    for token in cutlass.range_constexpr(cfg.b_t):
        factor = steep_token_factor(cfg, exchange_ptr, log_last_ptr, token, channel)
        decay_factor = factor
        restore_factor = factor
        if token > row:
            decay_factor = cutlass.Float32(1.0)
        if token <= row:
            restore_factor = cutlass.Float32(1.0)
        decay = decay * decay_factor
        restore = restore * restore_factor
    return decay, restore


@cute.jit
def gradient_operand_scales(cfg: cutlass.Constexpr, channel_steep, row, channel, value, exchange_ptr, log_last_ptr):
    """Return decay, inverse-gradient and restore scales before gradient assembly.

    Steep channels use bounded prefix/suffix factors. Their inverse-gradient
    contribution comes from the exact intra-tile correction, so its scale is zero.
    """
    decay = value
    inverse = cute.math.rcp(value, approx=True, ftz=True)
    restore = inverse
    for _ in cutlass.range(channel_steep, unroll=1):
        decay, restore = steep_row_scales(cfg, exchange_ptr, log_last_ptr, row, channel)
        inverse = cutlass.Float32(0.0)
    return decay, inverse, restore


@cute.jit
def row_operand_scales(cfg: cutlass.Constexpr, bits, reg_idx, row, channel, value, last_value, exchange_ptr, log_last_ptr):
    """Return decay, inverse and restore-multiplier scales before operand construction.

    The fast specialization retains the original factorization. Exact channels
    put the bounded restore scale in K inv; K restore then uses multiplier one.
    All other channels retain the original operation order and rounding.
    """
    decay = value
    inverse = cute.math.rcp(value, approx=True, ftz=True)
    restore_multiplier = last_value
    if cutlass.const_expr(cfg.steep_mode == STEEP_EXACT):
        for _ in cutlass.range((bits >> reg_idx) & 1, unroll=1):
            decay, inverse = steep_row_scales(cfg, exchange_ptr, log_last_ptr, row, channel)
            restore_multiplier = cutlass.Float32(1.0)
    return decay, inverse, restore_multiplier


@cute.jit
def steep_row_corrections(
    cfg: cutlass.Constexpr,
    bits,
    row,
    lane_in_row_group,
    k_norm,
    q_scale,
    exchange_ptr,
    log_last_ptr,
    raw_k_ptr,
    raw_q_ptr,
    beta_ptr,
    k_norm_ptr,
    k_inv_ptr,
    k_decay_ptr,
    q_decay_ptr,
    corr_ptr,
):
    """Add the steep channels' KK and A entries of tile row ``row`` to ``corr_ptr``.

    Called by all lanes of the row stage after its K inv / K decay stores.  ``bits`` is the lane's
    :func:`lane_steep_bits`; ``k_norm`` / ``q_scale`` the row's K inverse norm and Q factor (the inverse norm, times
    the attention scale where the A tile carries it); ``raw_q_ptr`` is ``None`` without an A tile.  Every operand is
    read from the raw and operand tiles. ``corr_ptr`` is ``[2, BT, BT]`` fp32, the KK rows then the A rows.
    Each row group reduces in a fixed order and one lane stores each entry, for
    ``s <= row`` and each steep channel,

        A[row, s]  += q_n[row] k_n[s] 2^(g[row] - g[s]) - Q decay[row] K inv[s]
        KK[row, s] += beta[row] k_n[row] k_n[s] 2^(g[row] - g[s]) - K decay[row] K inv[s]   (s < row)

    using the stored K decay / Q decay / K inv values for the second terms. The correction does not duplicate
    operand rounding. The row-stage barrier must make all operand rows visible before this call."""
    with_a = cutlass.const_expr(raw_q_ptr is not None)
    kk_regs = cutlass.Array(cutlass.Float32, cfg.b_t)
    attn_regs = cutlass.Array(cutlass.Float32, cfg.b_t)
    for source_row in cutlass.range_constexpr(cfg.b_t):
        kk_regs[source_row] = cutlass.Float32(0.0)
        attn_regs[source_row] = cutlass.Float32(0.0)
    remaining = bits.to(cutlass.Uint32)
    while remaining != 0:
        j = cutlass.Int32(31) - cute.arch.bfind(cute.arch.brev(remaining)).to(cutlass.Int32)
        remaining = remaining & (remaining - cutlass.Uint32(1))
        channel = (j // 8) * 64 + lane_in_row_group * 8 + (j % 8)
        x = ((raw_k_ptr + raw_offset(cfg, row, channel)).load().to(cutlass.Float32) * k_norm) * steep_beta(cfg, beta_ptr, row, channel)
        x_decay = (k_decay_ptr + raw_offset(cfg, row, channel)).load().to(cutlass.Float32)
        if cutlass.const_expr(with_a):
            z = (raw_q_ptr + raw_offset(cfg, row, channel)).load().to(cutlass.Float32) * q_scale
            z_decay = (q_decay_ptr + raw_offset(cfg, row, channel)).load().to(cutlass.Float32)
        decay = cutlass.Float32(1.0)
        # Grow an interval backward from its destination. Never subtract prefixes.
        for step in cutlass.range_constexpr(cfg.b_t):
            source_row = cfg.b_t - 1 - step
            if cutlass.const_expr(source_row < cfg.b_t - 1):
                factor = steep_token_factor(cfg, exchange_ptr, log_last_ptr, source_row + 1, channel)
                if source_row >= row:
                    factor = cutlass.Float32(1.0)
                decay = decay * factor
            k_s = (raw_k_ptr + raw_offset(cfg, source_row, channel)).load().to(cutlass.Float32)
            if cutlass.const_expr(k_norm_ptr is not None):
                k_s = k_s * (k_norm_ptr + source_row).load()
            k_inv_s = (k_inv_ptr + raw_offset(cfg, source_row, channel)).load().to(cutlass.Float32)
            k_decayed = k_s * decay
            kk_term = x * k_decayed - x_decay * k_inv_s
            if source_row >= row:
                kk_term = cutlass.Float32(0.0)
            kk_regs[source_row] = kk_regs[source_row] + kk_term
            if cutlass.const_expr(with_a):
                attn_term = z * k_decayed - z_decay * k_inv_s
                if source_row > row:
                    attn_term = cutlass.Float32(0.0)
                attn_regs[source_row] = attn_regs[source_row] + attn_term
    for source_row in cutlass.range_constexpr(cfg.b_t):
        kk = kk_regs[source_row]
        attn = attn_regs[source_row]
        for step in cutlass.range_constexpr(3):
            distance = 4 >> step
            kk = kk + cutlass.Float32(nvvm.shfl_sync(0xFFFFFFFF, kk, distance, 31, kind=nvvm.Shfl.BFLY))
            if cutlass.const_expr(with_a):
                attn = attn + cutlass.Float32(nvvm.shfl_sync(0xFFFFFFFF, attn, distance, 31, kind=nvvm.Shfl.BFLY))
        if lane_in_row_group == 0:
            (corr_ptr + row * cfg.b_t + source_row).store(kk)
            if cutlass.const_expr(with_a):
                (corr_ptr + cfg.b_t * cfg.b_t + row * cfg.b_t + source_row).store(attn)


@cute.jit
def add_steep_corrections(cfg: cutlass.Constexpr, acc, corr_ptr, lane_idx):
    """Add a ``[BT, BT]`` fp32 correction tile to an m16n16 register-MMA accumulator fragment (8 values per lane)."""
    for accum_idx in cutlass.range_constexpr(8):
        row = lane_idx // 4
        if cutlass.const_expr(accum_idx % 4 >= 2):
            row = row + cutlass.Int32(8)
        col = (accum_idx // 4) * 8 + 2 * (lane_idx % 4)
        if cutlass.const_expr(accum_idx % 2 == 1):
            col = col + cutlass.Int32(1)
        acc[accum_idx] = acc[accum_idx] + (corr_ptr + row * cfg.b_t + col).load()
    # Callers release this stage through an elected lane. Join every reader
    # before that lane can let the producer overwrite the correction tile.
    nvvm.bar_warp_sync(cute.arch.FULL_MASK)


@cute.jit
def steep_grad_corrections(
    cfg: cutlass.Constexpr, channel, t, scale, exchange_ptr, log_last_ptr, raw_q_ptr, raw_k_ptr, beta_ptr, q_norm_ptr, k_norm_ptr, dadm_ptr
):
    """The backward's intra-tile terms of steep channel ``channel`` at token ``t`` (bprop compute group 2).

    ``dadm_ptr`` holds the chunk's strict-lower dA and dM tiles, ``[2, BT, BT]`` in the io dtype, exactly as the
    tcgen05 GEMMs read them.  With ``F(t, s) = 2^(g[t] - g[s])`` and ``K inv[s] = k_n[s] * 2^(g[BT - 1] - g[s])``
    rounded to the io dtype (the steep column of the K inv operand), forms

        dq_attn  = sum_{s<t} dA[t, s] k_n[s] F(t, s)          dq_mma  = sum_{s<t} dA[t, s] K inv[s]
        dkd_attn = sum_{s<t} dM[t, s] k_n[s] F(t, s)          dkd_mma = sum_{s<t} dM[t, s] K inv[s]
        dk_inv   = sum_{s>t} (scale q_n[s] dA[s, t] - beta[s] k_n[s] dM[s, t]) F(s, t)

    Every exponent of F is at most 0. ``dq_mma`` and ``dkd_mma`` contain products for the steep column.
    The dQ attn and dK decay GEMMs have already accumulated these products.
    Return the dQ correction, the inverse-side dK term, the beta correction and the
    decay-side dK correction (also used for dgate). Callers only map these onto their register layouts;
    they add the two dK terms in their original accumulation order."""
    dq_attn = cutlass.Float32(0.0)
    dq_mma = cutlass.Float32(0.0)
    dkd_attn = cutlass.Float32(0.0)
    dkd_mma = cutlass.Float32(0.0)
    dk_inv = cutlass.Float32(0.0)
    tile = cutlass.const_expr(cfg.b_t * cfg.b_t)
    # Grow bounded intervals directly. Never subtract cumulative prefixes: a
    # large negative spike can erase later mild gates in FP32.
    decay = cutlass.Float32(1.0)
    restore = steep_interval_factor(cfg, exchange_ptr, log_last_ptr, t + 1, cfg.b_t, channel)
    for distance in cutlass.range_constexpr(1, cfg.b_t):
        s = t - distance
        source = s
        if s < 0:
            source = cutlass.Int32(0)
        gate = steep_token_factor(cfg, exchange_ptr, log_last_ptr, source + 1, channel)
        da = (dadm_ptr + t * cfg.b_t + source).load().to(cutlass.Float32)
        dm = (dadm_ptr + tile + t * cfg.b_t + source).load().to(cutlass.Float32)
        if s < 0:
            gate = cutlass.Float32(1.0)
            da = cutlass.Float32(0.0)
            dm = cutlass.Float32(0.0)
        decay = decay * gate
        restore = restore * gate
        k_s = (raw_k_ptr + raw_offset(cfg, source, channel)).load().to(cutlass.Float32)
        if cutlass.const_expr(cfg.l2norm):
            k_s = k_s * (k_norm_ptr + source).load()
        k_inv_s = (k_s * restore).to(cfg.io_dtype).to(cutlass.Float32)
        dq_attn = dq_attn + da * (k_s * decay)
        dq_mma = dq_mma + da * k_inv_s
        dkd_attn = dkd_attn + dm * (k_s * decay)
        dkd_mma = dkd_mma + dm * k_inv_s
    decay = cutlass.Float32(1.0)
    for s in cutlass.range_constexpr(1, cfg.b_t):
        gate = steep_token_factor(cfg, exchange_ptr, log_last_ptr, s, channel)
        da = (dadm_ptr + s * cfg.b_t + t).load().to(cutlass.Float32)
        dm = (dadm_ptr + tile + s * cfg.b_t + t).load().to(cutlass.Float32)
        if s <= t:
            gate = cutlass.Float32(1.0)
            da = cutlass.Float32(0.0)
            dm = cutlass.Float32(0.0)
        decay = decay * gate
        k_s = (raw_k_ptr + raw_offset(cfg, s, channel)).load().to(cutlass.Float32)
        q_s = (raw_q_ptr + raw_offset(cfg, s, channel)).load().to(cutlass.Float32)
        if cutlass.const_expr(cfg.l2norm):
            k_s = k_s * (k_norm_ptr + s).load()
            q_s = q_s * (q_norm_ptr + s).load()
        dk_inv = dk_inv + ((q_s * scale) * da - (k_s * steep_beta(cfg, beta_ptr, s, channel)) * dm) * decay
    exp_t = steep_decay_scale(cfg, exchange_ptr, log_last_ptr, t, channel)
    k_t = (raw_k_ptr + raw_offset(cfg, t, channel)).load().to(cutlass.Float32)
    if cutlass.const_expr(cfg.l2norm):
        k_t = k_t * (k_norm_ptr + t).load()
    beta_t = steep_beta(cfg, beta_ptr, t, channel)
    dq_delta = scale * (dq_attn - exp_t * dq_mma)
    dkd_delta = exp_t * dkd_mma - dkd_attn
    return dq_delta, dk_inv, k_t * dkd_delta, beta_t * dkd_delta


@cute.jit
def steep_warp_pass(cfg: cutlass.Constexpr, pending, lane_idx):
    """Hand the lowest pending steep owner lanes of a warp to its ``BT``-lane slots, one owner per slot.

    In a warp whose lane ``l`` owns one channel at every token, lane ``l`` of slot ``l // BT`` works on token
    ``l % BT`` of its slot's channel. Returns the owners still pending, the owner lane this lane works for (-1 for an
    empty slot) and the slot an owner lane gathers its tokens from (-1 for every other lane)."""
    owner = cutlass.Int32(-1)
    slot = cutlass.Int32(-1)
    for s in cutlass.range_constexpr(cfg.threads_per_warp // cfg.b_t):
        if pending != 0:
            lowest = cutlass.Int32(31) - cute.arch.bfind(cute.arch.brev(pending)).to(cutlass.Int32)
            pending = pending & (pending - cutlass.Uint32(1))
            if lane_idx // cfg.b_t == s:
                owner = lowest
            if lane_idx == lowest:
                slot = cutlass.Int32(s)
    return pending, owner, slot


@cute.jit
def steep_slot_gather(cfg: cutlass.Constexpr, value, slot, token):
    """Token ``token``'s ``value`` from the lanes of ``slot`` (any lane when ``slot`` is -1; the caller discards it)."""
    source = cutlass.Int32(0)
    if slot >= 0:
        source = slot * cfg.b_t
    return cutlass.Float32(nvvm.shfl_sync(0xFFFFFFFF, value, source + token, 31, kind=nvvm.Shfl.IDX))


@cute.jit
def steep_grad_corrections_warp(
    cfg: cutlass.Constexpr,
    steep,
    lane_idx,
    warp_channel,
    scale,
    exchange_ptr,
    log_last_ptr,
    raw_q_ptr,
    raw_k_ptr,
    beta_ptr,
    q_norm_ptr,
    k_norm_ptr,
    dadm_ptr,
    dq,
    db,
    dgate,
    dk,
):
    """Add :func:`steep_grad_corrections` to ``[BT]`` register rows of a warp whose lane ``l`` owns channel
    ``warp_channel + l`` at every token (``db`` may be ``None``). Called by every lane of the warp.

    Each pass of :func:`steep_warp_pass` computes one token per lane, and each owner gathers its tokens."""
    pending = cutlass.Int32(nvvm.vote_sync(0xFFFFFFFF, steep != 0, nvvm.VoteSync.BALLOT)).to(cutlass.Uint32)
    if cute.arch.popc(pending) > STEEP_COOP_MAX:
        if steep != 0:
            for t in cutlass.range(cfg.b_t, unroll=1):
                dq_delta, dk_inv, db_delta, dgate_delta = steep_grad_corrections(
                    cfg, warp_channel + lane_idx, t, scale, exchange_ptr, log_last_ptr, raw_q_ptr, raw_k_ptr, beta_ptr, q_norm_ptr, k_norm_ptr, dadm_ptr
                )
                dk_delta = dk_inv + dgate_delta
                for u in cutlass.range_constexpr(cfg.b_t):
                    if t == u:
                        dq[u] = dq[u] + dq_delta
                        if cutlass.const_expr(db is not None):
                            db[u] = db[u] + db_delta
                        dgate[u] = dgate[u] + dgate_delta
                        dk[u] = dk[u] + dk_delta
        pending = cutlass.Uint32(0)
    token = lane_idx % cfg.b_t
    while pending != 0:
        pending, owner, slot = steep_warp_pass(cfg, pending, lane_idx)
        dq_delta = cutlass.Float32(0.0)
        db_delta = cutlass.Float32(0.0)
        dgate_delta = cutlass.Float32(0.0)
        dk_delta = cutlass.Float32(0.0)
        if owner >= 0:
            dq_delta, dk_inv, db_delta, dgate_delta = steep_grad_corrections(
                cfg, warp_channel + owner, token, scale, exchange_ptr, log_last_ptr, raw_q_ptr, raw_k_ptr, beta_ptr, q_norm_ptr, k_norm_ptr, dadm_ptr
            )
            dk_delta = dk_inv + dgate_delta
        for u in cutlass.range_constexpr(cfg.b_t):
            dq_u = steep_slot_gather(cfg, dq_delta, slot, u)
            dgate_u = steep_slot_gather(cfg, dgate_delta, slot, u)
            dk_u = steep_slot_gather(cfg, dk_delta, slot, u)
            if cutlass.const_expr(db is not None):
                db_u = steep_slot_gather(cfg, db_delta, slot, u)
            if slot >= 0:
                dq[u] = dq[u] + dq_u
                if cutlass.const_expr(db is not None):
                    db[u] = db[u] + db_u
                dgate[u] = dgate[u] + dgate_u
                dk[u] = dk[u] + dk_u


@cute.jit
def store_steep_beta(cfg: cutlass.Constexpr, bits, beta_regs, beta_ptr, row, lane_in_row_group):
    """Write a row's guarded beta_eff back over the raw beta tile on its steep channels, for steep_beta to read."""
    for reg_idx in cutlass.range_constexpr(cfg.d_k // 64 * 8):
        if ((bits >> reg_idx) & 1) != 0:
            channel = (reg_idx // 8) * 64 + lane_in_row_group * 8 + reg_idx % 8
            (beta_ptr + raw_offset(cfg, row, channel)).store(beta_regs[reg_idx].to(cfg.io_dtype))
