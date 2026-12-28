# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Correctness-first bulk causal-convolution forward kernels.

This is an independent CuTe DSL implementation of the width-four, BF16,
depthwise causal-convolution contract documented by cuDNN Frontend.  FLA's
short-convolution module and Dao-AILab's public causal-conv1d API were consulted
only as semantic and interface references; no external kernel source is
included here.

The kernel consumes contiguous, flattened ``[total_tokens, D]`` input and
output views.  A dense launch derives sequence boundaries from the host-provided
``tokens_per_sequence`` scalar.  A packed launch reads ``cu_seqlens`` in the
kernel, so neither compilation nor execution needs a device-to-host metadata
read.  Optional initial and final states use the full ``[N, D, 4]`` layout that
can be handed directly to the decode-update primitive.

The schedule deliberately stays small and auditable.  Channel extents divisible
by eight use a 128-thread fast path in which each thread owns eight adjacent
channels and moves each input/output row as one aligned 16-byte transaction.
The fallback keeps the original scalar 256-channel schedule for arbitrary
channel tails.  Both schedules retain a rolling three-value causal window, so
every subsequent output loads only the current token.  The CTA derives its
first sequence interval once and advances it whenever the token loop crosses a
boundary, resetting the window from that sequence's initial state or zeros.
Thus a packed tile may safely straddle any number of sequences.  Packed
launches first run a one-CTA device validator which traps unless the prefix
sums start at zero, end at the runtime token total, and never decrease.
A zero-length sequence owns no token; its final state is its initial state (or
zeros).  The token tile covering offsets ``(first_token, tile_end]`` writes it
after its token loop, and tile zero also covers offset zero; stores ahead of
the token loop measurably slow the non-empty path.

Callers must provide non-overlapping input, output, and state storage.  In
particular, in-place output is unsafe because token CTAs execute independently
and may still need earlier input tokens.
"""

from typing import Optional

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass.cute.arch.nvvm_wrappers import inline_ptx

from cudnn.frost.tile_dsl.pointwise import (
    f16x2_to_f32,
    ffma2,
    fmul2,
    fp32_to_fp16,
    opaque_f32_zero,
    sigmoid,
    sigmoid2,
)

THREADS = 256
TOKENS_PER_CTA = 16
VEC_THREADS = 128
VEC_CHANNELS_PER_THREAD = 8
VEC_CHANNELS_PER_CTA = VEC_THREADS * VEC_CHANNELS_PER_THREAD
VEC_TOKENS_PER_CTA = 8
VEC_PIPELINED_TOKENS_PER_CTA = 64
VEC_PIPELINED_PREFETCH = 4
VEC_PIPELINED_MIN_TOKENS = 128
WIDTH = 4


@cute.jit
def _load_bf16x8_packed_nc(address):
    """Load eight aligned BF16 values as four packed words via non-coherent read-only cache."""

    return inline_ptx(
        "ld.global.nc.v4.b32 {$0, $1, $2, $3}, [$4];",
        write_only_types=[cutlass.Int32, cutlass.Int32, cutlass.Int32, cutlass.Int32],
        read_only_args=[address],
    )


@cute.jit
def _store_bf16x8_packed_cs(address, word_0, word_1, word_2, word_3):
    """Store eight packed BF16 values with one streaming 16-byte transaction."""

    inline_ptx(
        "st.global.cs.v4.b32 [$0], {$1, $2, $3, $4};",
        read_only_args=[address, word_0, word_1, word_2, word_3],
    )


@cute.jit
def _compute_vec8_pair(
    h0_word,
    h1_word,
    h2_word,
    cur_word,
    w0_lo,
    w0_hi,
    w1_lo,
    w1_hi,
    w2_lo,
    w2_hi,
    w3_lo,
    w3_hi,
    bias_lo,
    bias_hi,
    has_bias: cutlass.Constexpr,
):
    """Compute one BF16x2 channel pair using packed FP32x2 arithmetic and SiLU."""

    h0_lo, h0_hi = f16x2_to_f32(h0_word, dtype=cutlass.BFloat16)
    h1_lo, h1_hi = f16x2_to_f32(h1_word, dtype=cutlass.BFloat16)
    h2_lo, h2_hi = f16x2_to_f32(h2_word, dtype=cutlass.BFloat16)
    c_lo, c_hi = f16x2_to_f32(cur_word, dtype=cutlass.BFloat16)
    acc_lo, acc_hi = fmul2(h0_lo, h0_hi, w0_lo, w0_hi)
    acc_lo, acc_hi = ffma2(h1_lo, h1_hi, w1_lo, w1_hi, acc_lo, acc_hi)
    acc_lo, acc_hi = ffma2(h2_lo, h2_hi, w2_lo, w2_hi, acc_lo, acc_hi)
    acc_lo, acc_hi = ffma2(c_lo, c_hi, w3_lo, w3_hi, acc_lo, acc_hi)
    if cutlass.const_expr(has_bias):
        acc_lo = acc_lo + bias_lo
        acc_hi = acc_hi + bias_hi
    gate_lo, gate_hi = sigmoid2(acc_lo, acc_hi)
    out_lo, out_hi = fmul2(acc_lo, acc_hi, gate_lo, gate_hi)
    return fp32_to_fp16(out_lo, out_hi, dtype=cutlass.BFloat16)


@cute.jit
def _load_bf16x8(address):
    """Load eight aligned BF16 values as four packed words."""

    word_0, word_1, word_2, word_3 = inline_ptx(
        "ld.global.v4.b32 {$0, $1, $2, $3}, [$4];",
        write_only_types=[cutlass.Int32, cutlass.Int32, cutlass.Int32, cutlass.Int32],
        read_only_args=[address],
    )
    value_0, value_1 = f16x2_to_f32(word_0, dtype=cutlass.BFloat16)
    value_2, value_3 = f16x2_to_f32(word_1, dtype=cutlass.BFloat16)
    value_4, value_5 = f16x2_to_f32(word_2, dtype=cutlass.BFloat16)
    value_6, value_7 = f16x2_to_f32(word_3, dtype=cutlass.BFloat16)
    return value_0, value_1, value_2, value_3, value_4, value_5, value_6, value_7


@cute.jit
def _load_f32x4(address):
    """Load one aligned four-tap FP32 weight row."""

    return inline_ptx(
        "ld.global.v4.f32 {$0, $1, $2, $3}, [$4];",
        write_only_types=[cutlass.Float32] * WIDTH,
        read_only_args=[address],
    )


@cute.jit
def _store_bf16x8(address, value_0, value_1, value_2, value_3, value_4, value_5, value_6, value_7):
    """Store eight BF16 values with one aligned 16-byte transaction."""

    word_0 = fp32_to_fp16(value_0, value_1, dtype=cutlass.BFloat16)
    word_1 = fp32_to_fp16(value_2, value_3, dtype=cutlass.BFloat16)
    word_2 = fp32_to_fp16(value_4, value_5, dtype=cutlass.BFloat16)
    word_3 = fp32_to_fp16(value_6, value_7, dtype=cutlass.BFloat16)
    inline_ptx(
        "st.global.v4.b32 [$0], {$1, $2, $3, $4};",
        read_only_args=[address, word_0, word_1, word_2, word_3],
    )


@cute.jit
def _write_tile_empty_final_states(
    initial_state: Optional[cute.Tensor],
    final_state: cute.Tensor,
    cu_seqlens: cute.Tensor,
    num_sequences: cutlass.Int32,
    start_sequence: cutlass.Int32,
    first_token: cutlass.Int32,
    tile_end: cutlass.Int32,
    channel: cutlass.Int32,
) -> None:
    """Copy one channel's state for the zero-length sequences this token tile owns."""

    sequence = start_sequence + cutlass.Int32(1)
    if first_token == cutlass.Int32(0):
        sequence = cutlass.Int32(0)
    while sequence < num_sequences:
        position = cutlass.Int32(cu_seqlens[sequence])
        if position > tile_end:
            sequence = num_sequences
        else:
            if cutlass.Int32(cu_seqlens[sequence + cutlass.Int32(1)]) == position:
                for lane in cutlass.range_constexpr(WIDTH):
                    if cutlass.const_expr(initial_state is not None):
                        final_state[sequence, channel, lane] = initial_state[sequence, channel, lane]
                    else:
                        final_state[sequence, channel, lane] = cutlass.Float32(0.0).to(cutlass.BFloat16)
            sequence += cutlass.Int32(1)


@cute.jit
def _write_tile_empty_final_states_vec8(
    initial_state: Optional[cute.Tensor],
    final_state: cute.Tensor,
    cu_seqlens: cute.Tensor,
    num_sequences: cutlass.Int32,
    start_sequence: cutlass.Int32,
    first_token: cutlass.Int32,
    tile_end: cutlass.Int32,
    channel_base: cutlass.Int32,
) -> None:
    """Eight-channel form of :func:`_write_tile_empty_final_states`, one 16-byte move per channel pair."""

    sequence = start_sequence + cutlass.Int32(1)
    if first_token == cutlass.Int32(0):
        sequence = cutlass.Int32(0)
    while sequence < num_sequences:
        position = cutlass.Int32(cu_seqlens[sequence])
        if position > tile_end:
            sequence = num_sequences
        else:
            if cutlass.Int32(cu_seqlens[sequence + cutlass.Int32(1)]) == position:
                for channel_pair in cutlass.range_constexpr(VEC_CHANNELS_PER_THREAD // 2):
                    pair_channel = channel_base + cutlass.Int32(2 * channel_pair)
                    final_element = cutlass.Int64(sequence) * cutlass.Int64(final_state.stride[0]) + cutlass.Int64(pair_channel) * cutlass.Int64(
                        final_state.stride[1]
                    )
                    word_0 = cutlass.Int32(0)
                    word_1 = cutlass.Int32(0)
                    word_2 = cutlass.Int32(0)
                    word_3 = cutlass.Int32(0)
                    if cutlass.const_expr(initial_state is not None):
                        initial_element = cutlass.Int64(sequence) * cutlass.Int64(initial_state.stride[0]) + cutlass.Int64(pair_channel) * cutlass.Int64(
                            initial_state.stride[1]
                        )
                        word_0, word_1, word_2, word_3 = inline_ptx(
                            "ld.global.v4.b32 {$0, $1, $2, $3}, [$4];",
                            write_only_types=[cutlass.Int32, cutlass.Int32, cutlass.Int32, cutlass.Int32],
                            read_only_args=[initial_state.iterator.toint() + initial_element * cutlass.Int64(2)],
                        )
                    inline_ptx(
                        "st.global.v4.b32 [$0], {$1, $2, $3, $4};",
                        read_only_args=[final_state.iterator.toint() + final_element * cutlass.Int64(2), word_0, word_1, word_2, word_3],
                    )
            sequence += cutlass.Int32(1)


@cute.kernel
def _validate_cu_seqlens_kernel(
    cu_seqlens: cute.Tensor,
    num_sequences: cutlass.Int32,
    total_tokens: cutlass.Int32,
) -> None:
    """Fail closed on malformed packed boundaries without a host read.

    The CUDA error is asynchronous and, like the decode-update index guards,
    is intentionally implemented with PTX ``trap``.  The validator and the
    convolution launch on the same stream, so an invalid metadata launch cannot
    proceed into tensor reads on that stream.
    """

    tidx = cutlass.Int32(cute.arch.thread_idx()[0])
    if tidx == cutlass.Int32(0):
        inline_ptx(
            "trap;",
            predicate=cutlass.Int32(cu_seqlens[0]) != cutlass.Int32(0),
        )
        inline_ptx(
            "trap;",
            predicate=cutlass.Int32(cu_seqlens[num_sequences]) != total_tokens,
        )

    boundary = tidx
    while boundary < num_sequences:
        left = cutlass.Int32(cu_seqlens[boundary])
        right = cutlass.Int32(cu_seqlens[boundary + cutlass.Int32(1)])
        inline_ptx("trap;", predicate=right < left)
        boundary += cutlass.Int32(THREADS)


@cute.kernel
def _causal_conv1d_bulk_fwd_kernel(
    x: cute.Tensor,
    weight: cute.Tensor,
    bias: Optional[cute.Tensor],
    initial_state: Optional[cute.Tensor],
    cu_seqlens: Optional[cute.Tensor],
    output: cute.Tensor,
    final_state: Optional[cute.Tensor],
    num_sequences: cutlass.Int32,
    tokens_per_sequence: cutlass.Int32,
    n_channels: cutlass.Int32,
) -> None:
    """Emit one token tile by 256 channels and final states at sequence ends.

    ``cu_seqlens`` is ``None``-specialized for dense input.  For packed input,
    lane zero of each warp performs one device-side binary search at the tile
    start and broadcasts the resulting sequence interval.  The token loop
    advances that interval at boundaries.  Every causal read is guarded by the
    local position inside the current interval, preventing reads from a
    preceding packed sequence.  A channel thread keeps its four weights and a
    three-value causal window in registers across the token tile.
    """

    token_tile = cutlass.Int32(cute.arch.block_idx()[0])
    channel_tile = cutlass.Int32(cute.arch.block_idx()[1])
    tidx = cutlass.Int32(cute.arch.thread_idx()[0])
    channel = channel_tile * cutlass.Int32(THREADS) + tidx
    first_token = token_tile * cutlass.Int32(TOKENS_PER_CTA)
    total_tokens = cutlass.Int32(x.shape[0])

    weight_0 = cutlass.Float32(0.0)
    weight_1 = cutlass.Float32(0.0)
    weight_2 = cutlass.Float32(0.0)
    weight_3 = cutlass.Float32(0.0)
    bias_value = cutlass.Float32(0.0)
    if channel < n_channels:
        # Vectorize the naturally contiguous four-tap weight row.  The public
        # model contract admits BF16 weights and the BF16-activation/FP32-weight
        # combination used by GLM. Both specializations compute in FP32.
        weight_element = cutlass.Int64(channel) * cutlass.Int64(weight.stride[0])
        if cutlass.const_expr(weight.element_type == cutlass.Float32):
            weight_address = weight.iterator.toint() + weight_element * cutlass.Int64(4)
            weight_0, weight_1, weight_2, weight_3 = _load_f32x4(weight_address)
        else:
            weight_address = weight.iterator.toint() + weight_element * cutlass.Int64(2)
            weight_01, weight_23 = inline_ptx(
                "ld.global.v2.b32 {$0, $1}, [$2];",
                write_only_types=[cutlass.Int32, cutlass.Int32],
                read_only_args=[weight_address],
            )
            weight_0, weight_1 = f16x2_to_f32(weight_01, dtype=cutlass.BFloat16)
            weight_2, weight_3 = f16x2_to_f32(weight_23, dtype=cutlass.BFloat16)
        if cutlass.const_expr(bias is not None):
            bias_value = bias[channel].to(cutlass.Float32)

    sequence = cutlass.Int32(0)
    sequence_start = cutlass.Int32(0)
    sequence_end = cutlass.Int32(0)
    if cutlass.const_expr(cu_seqlens is None):
        sequence = first_token // tokens_per_sequence
        sequence_start = sequence * tokens_per_sequence
        sequence_end = sequence_start + tokens_per_sequence
    else:
        # All lanes in a warp process the same token tile.  Search once per
        # warp and broadcast before the channel-tail predicate, so all lanes
        # named by shuffle_sync's mask participate.
        if cute.arch.lane_idx() == cutlass.Int32(0):
            lower = cutlass.Int32(0)
            upper = num_sequences
            while lower + cutlass.Int32(1) < upper:
                middle = (lower + upper) // cutlass.Int32(2)
                if first_token < cutlass.Int32(cu_seqlens[middle]):
                    upper = middle
                else:
                    lower = middle
            sequence = lower
            sequence_start = cutlass.Int32(cu_seqlens[sequence])
            sequence_end = cutlass.Int32(cu_seqlens[sequence + cutlass.Int32(1)])

        sequence = cute.arch.shuffle_sync(sequence, 0)
        sequence_start = cute.arch.shuffle_sync(sequence_start, 0)
        sequence_end = cute.arch.shuffle_sync(sequence_end, 0)
    start_sequence = sequence

    history_0 = cutlass.Float32(0.0)
    history_1 = cutlass.Float32(0.0)
    history_2 = cutlass.Float32(0.0)
    if channel < n_channels:
        local_first_token = first_token - sequence_start

        # Initialize the three visible values immediately preceding the tile.
        # Near a sequence start, the missing prefix comes from initial-state
        # lanes 1..3; without initial state it remains zero.
        if local_first_token >= cutlass.Int32(3):
            history_0 = x[first_token - cutlass.Int32(3), channel].to(cutlass.Float32)
        elif cutlass.const_expr(initial_state is not None):
            history_0 = initial_state[sequence, channel, local_first_token + cutlass.Int32(1)].to(cutlass.Float32)

        if local_first_token >= cutlass.Int32(2):
            history_1 = x[first_token - cutlass.Int32(2), channel].to(cutlass.Float32)
        elif cutlass.const_expr(initial_state is not None):
            history_1 = initial_state[sequence, channel, local_first_token + cutlass.Int32(2)].to(cutlass.Float32)

        if local_first_token >= cutlass.Int32(1):
            history_2 = x[first_token - cutlass.Int32(1), channel].to(cutlass.Float32)
        elif cutlass.const_expr(initial_state is not None):
            history_2 = initial_state[sequence, channel, cutlass.Int32(3)].to(cutlass.Float32)

    tile_end = first_token + cutlass.Int32(TOKENS_PER_CTA)
    if tile_end > total_tokens:
        tile_end = total_tokens

    token = first_token
    while token < tile_end:
        if token == sequence_end:
            sequence += cutlass.Int32(1)
            sequence_start = sequence_end
            if cutlass.const_expr(cu_seqlens is None):
                sequence_end += tokens_per_sequence
            else:
                sequence_end = cutlass.Int32(cu_seqlens[sequence + cutlass.Int32(1)])
                # Skip zero-length sequences; their final states are written after the token loop.
                while sequence_end == token:
                    sequence += cutlass.Int32(1)
                    sequence_end = cutlass.Int32(cu_seqlens[sequence + cutlass.Int32(1)])

            if channel < n_channels:
                history_0 = cutlass.Float32(0.0)
                history_1 = cutlass.Float32(0.0)
                history_2 = cutlass.Float32(0.0)
                if cutlass.const_expr(initial_state is not None):
                    history_0 = initial_state[sequence, channel, cutlass.Int32(1)].to(cutlass.Float32)
                    history_1 = initial_state[sequence, channel, cutlass.Int32(2)].to(cutlass.Float32)
                    history_2 = initial_state[sequence, channel, cutlass.Int32(3)].to(cutlass.Float32)

        if channel < n_channels:
            current = x[token, channel].to(cutlass.Float32)
            acc = history_0 * weight_0
            acc = acc + history_1 * weight_1
            acc = acc + history_2 * weight_2
            acc = acc + current * weight_3
            if cutlass.const_expr(bias is not None):
                acc = acc + bias_value
            output[token, channel] = (acc * sigmoid(acc)).to(cutlass.BFloat16)

            if cutlass.const_expr(final_state is not None):
                if token + cutlass.Int32(1) == sequence_end:
                    final_state[sequence, channel, cutlass.Int32(0)] = history_0.to(cutlass.BFloat16)
                    final_state[sequence, channel, cutlass.Int32(1)] = history_1.to(cutlass.BFloat16)
                    final_state[sequence, channel, cutlass.Int32(2)] = history_2.to(cutlass.BFloat16)
                    final_state[sequence, channel, cutlass.Int32(3)] = current.to(cutlass.BFloat16)

            history_0 = history_1
            history_1 = history_2
            history_2 = current

        token += cutlass.Int32(1)

    if cutlass.const_expr(cu_seqlens is not None and final_state is not None):
        if channel < n_channels:
            _write_tile_empty_final_states(initial_state, final_state, cu_seqlens, num_sequences, start_sequence, first_token, tile_end, channel)


@cute.kernel
def _causal_conv1d_bulk_vec8_fwd_kernel(
    x: cute.Tensor,
    weight: cute.Tensor,
    bias: Optional[cute.Tensor],
    initial_state: Optional[cute.Tensor],
    cu_seqlens: Optional[cute.Tensor],
    output: cute.Tensor,
    final_state: Optional[cute.Tensor],
    num_sequences: cutlass.Int32,
    tokens_per_sequence: cutlass.Int32,
    n_channels: cutlass.Int32,
) -> None:
    """Emit eight-token tiles with one aligned eight-channel vector per thread.

    This specialization is launched only when the compile-time channel extent
    is divisible by eight.  The API guarantees 16-byte base alignment and all
    row strides are then multiples of eight BF16 elements.  Consequently every
    valid vector below is aligned; ``channel_base < n_channels`` also proves the
    entire eight-channel group is in bounds.
    """

    token_tile = cutlass.Int32(cute.arch.block_idx()[0])
    channel_tile = cutlass.Int32(cute.arch.block_idx()[1])
    tidx = cutlass.Int32(cute.arch.thread_idx()[0])
    channel_base = channel_tile * cutlass.Int32(VEC_CHANNELS_PER_CTA) + tidx * cutlass.Int32(VEC_CHANNELS_PER_THREAD)
    first_token = token_tile * cutlass.Int32(VEC_TOKENS_PER_CTA)
    total_tokens = cutlass.Int32(x.shape[0])
    valid_channel_group = channel_base < n_channels

    # Four FP32 vectors are the four causal taps for eight channels.  Weight
    # storage is [D, 4], so each 16-byte load naturally covers two complete
    # adjacent channel rows and is transposed into the tap-major registers.
    weight_0 = cutlass.Array(cutlass.Float32, VEC_CHANNELS_PER_THREAD, alignment=16)
    weight_1 = cutlass.Array(cutlass.Float32, VEC_CHANNELS_PER_THREAD, alignment=16)
    weight_2 = cutlass.Array(cutlass.Float32, VEC_CHANNELS_PER_THREAD, alignment=16)
    weight_3 = cutlass.Array(cutlass.Float32, VEC_CHANNELS_PER_THREAD, alignment=16)
    bias_values = cutlass.Array(cutlass.Float32, VEC_CHANNELS_PER_THREAD, alignment=16)
    zero = opaque_f32_zero()
    for channel_offset in cutlass.range_constexpr(VEC_CHANNELS_PER_THREAD):
        weight_0[channel_offset] = zero
        weight_1[channel_offset] = zero
        weight_2[channel_offset] = zero
        weight_3[channel_offset] = zero
        bias_values[channel_offset] = zero

    if valid_channel_group:
        if cutlass.const_expr(weight.element_type == cutlass.Float32):
            for channel_offset in cutlass.range_constexpr(VEC_CHANNELS_PER_THREAD):
                channel = channel_base + cutlass.Int32(channel_offset)
                weight_element = cutlass.Int64(channel) * cutlass.Int64(weight.stride[0])
                values = _load_f32x4(weight.iterator.toint() + weight_element * cutlass.Int64(4))
                weight_0[channel_offset] = values[0]
                weight_1[channel_offset] = values[1]
                weight_2[channel_offset] = values[2]
                weight_3[channel_offset] = values[3]
        else:
            for channel_pair in cutlass.range_constexpr(VEC_CHANNELS_PER_THREAD // 2):
                pair_channel = channel_base + cutlass.Int32(2 * channel_pair)
                weight_element = cutlass.Int64(pair_channel) * cutlass.Int64(weight.stride[0])
                weight_address = weight.iterator.toint() + weight_element * cutlass.Int64(2)
                values = _load_bf16x8(weight_address)
                channel_offset = 2 * channel_pair
                weight_0[channel_offset] = values[0]
                weight_1[channel_offset] = values[1]
                weight_2[channel_offset] = values[2]
                weight_3[channel_offset] = values[3]
                weight_0[channel_offset + 1] = values[4]
                weight_1[channel_offset + 1] = values[5]
                weight_2[channel_offset + 1] = values[6]
                weight_3[channel_offset + 1] = values[7]
        if cutlass.const_expr(bias is not None):
            values = _load_bf16x8(bias.iterator.toint() + cutlass.Int64(channel_base) * cutlass.Int64(2))
            for channel_offset in cutlass.range_constexpr(VEC_CHANNELS_PER_THREAD):
                bias_values[channel_offset] = values[channel_offset]

    sequence = cutlass.Int32(0)
    sequence_start = cutlass.Int32(0)
    sequence_end = cutlass.Int32(0)
    if cutlass.const_expr(cu_seqlens is None):
        sequence = first_token // tokens_per_sequence
        sequence_start = sequence * tokens_per_sequence
        sequence_end = sequence_start + tokens_per_sequence
    else:
        # Search and shuffle before the channel predicate: even threads whose
        # vector falls beyond the final channel tile must participate in the
        # full-warp shuffle mask.
        if cute.arch.lane_idx() == cutlass.Int32(0):
            lower = cutlass.Int32(0)
            upper = num_sequences
            while lower + cutlass.Int32(1) < upper:
                middle = (lower + upper) // cutlass.Int32(2)
                if first_token < cutlass.Int32(cu_seqlens[middle]):
                    upper = middle
                else:
                    lower = middle
            sequence = lower
            sequence_start = cutlass.Int32(cu_seqlens[sequence])
            sequence_end = cutlass.Int32(cu_seqlens[sequence + cutlass.Int32(1)])

        sequence = cute.arch.shuffle_sync(sequence, 0)
        sequence_start = cute.arch.shuffle_sync(sequence_start, 0)
        sequence_end = cute.arch.shuffle_sync(sequence_end, 0)
    start_sequence = sequence

    history_0 = cutlass.Array(cutlass.Float32, VEC_CHANNELS_PER_THREAD, alignment=16)
    history_1 = cutlass.Array(cutlass.Float32, VEC_CHANNELS_PER_THREAD, alignment=16)
    history_2 = cutlass.Array(cutlass.Float32, VEC_CHANNELS_PER_THREAD, alignment=16)
    current = cutlass.Array(cutlass.Float32, VEC_CHANNELS_PER_THREAD, alignment=16)
    output_values = cutlass.Array(cutlass.Float32, VEC_CHANNELS_PER_THREAD, alignment=16)
    for channel_offset in cutlass.range_constexpr(VEC_CHANNELS_PER_THREAD):
        history_0[channel_offset] = zero
        history_1[channel_offset] = zero
        history_2[channel_offset] = zero
        current[channel_offset] = zero
        output_values[channel_offset] = zero

    if valid_channel_group:
        local_first_token = first_token - sequence_start

        if local_first_token >= cutlass.Int32(3):
            x_element = cutlass.Int64(first_token - cutlass.Int32(3)) * cutlass.Int64(x.stride[0]) + cutlass.Int64(channel_base)
            values = _load_bf16x8(x.iterator.toint() + x_element * cutlass.Int64(2))
            for channel_offset in cutlass.range_constexpr(VEC_CHANNELS_PER_THREAD):
                history_0[channel_offset] = values[channel_offset]

        if local_first_token >= cutlass.Int32(2):
            x_element = cutlass.Int64(first_token - cutlass.Int32(2)) * cutlass.Int64(x.stride[0]) + cutlass.Int64(channel_base)
            values = _load_bf16x8(x.iterator.toint() + x_element * cutlass.Int64(2))
            for channel_offset in cutlass.range_constexpr(VEC_CHANNELS_PER_THREAD):
                history_1[channel_offset] = values[channel_offset]

        if local_first_token >= cutlass.Int32(1):
            x_element = cutlass.Int64(first_token - cutlass.Int32(1)) * cutlass.Int64(x.stride[0]) + cutlass.Int64(channel_base)
            values = _load_bf16x8(x.iterator.toint() + x_element * cutlass.Int64(2))
            for channel_offset in cutlass.range_constexpr(VEC_CHANNELS_PER_THREAD):
                history_2[channel_offset] = values[channel_offset]

        # A single 16-byte state load per channel pair provides all four taps.
        # Only the missing prefix is copied; input rows already loaded above
        # remain authoritative farther into a sequence.
        if cutlass.const_expr(initial_state is not None):
            if local_first_token < cutlass.Int32(3):
                for channel_pair in cutlass.range_constexpr(VEC_CHANNELS_PER_THREAD // 2):
                    pair_channel = channel_base + cutlass.Int32(2 * channel_pair)
                    state_element = cutlass.Int64(sequence) * cutlass.Int64(initial_state.stride[0]) + cutlass.Int64(pair_channel) * cutlass.Int64(
                        initial_state.stride[1]
                    )
                    values = _load_bf16x8(initial_state.iterator.toint() + state_element * cutlass.Int64(2))
                    channel_offset = 2 * channel_pair
                    if local_first_token == cutlass.Int32(0):
                        history_0[channel_offset] = values[1]
                        history_1[channel_offset] = values[2]
                        history_2[channel_offset] = values[3]
                        history_0[channel_offset + 1] = values[5]
                        history_1[channel_offset + 1] = values[6]
                        history_2[channel_offset + 1] = values[7]
                    elif local_first_token == cutlass.Int32(1):
                        history_0[channel_offset] = values[2]
                        history_1[channel_offset] = values[3]
                        history_0[channel_offset + 1] = values[6]
                        history_1[channel_offset + 1] = values[7]
                    else:
                        history_0[channel_offset] = values[3]
                        history_0[channel_offset + 1] = values[7]

    tile_end = first_token + cutlass.Int32(VEC_TOKENS_PER_CTA)
    if tile_end > total_tokens:
        tile_end = total_tokens

    # This must remain a genuine runtime loop.  A constexpr-bounded Python
    # while expands every token body and sharply inflates PTX/SASS and register
    # liveness for larger token tiles.
    for token in cutlass.range(first_token, tile_end, 1, unroll=1):
        if token == sequence_end:
            sequence += cutlass.Int32(1)
            sequence_start = sequence_end
            if cutlass.const_expr(cu_seqlens is None):
                sequence_end += tokens_per_sequence
            else:
                sequence_end = cutlass.Int32(cu_seqlens[sequence + cutlass.Int32(1)])
                # Skip zero-length sequences; their final states are written after the token loop.
                while sequence_end == token:
                    sequence += cutlass.Int32(1)
                    sequence_end = cutlass.Int32(cu_seqlens[sequence + cutlass.Int32(1)])

            if valid_channel_group:
                for channel_offset in cutlass.range_constexpr(VEC_CHANNELS_PER_THREAD):
                    history_0[channel_offset] = zero
                    history_1[channel_offset] = zero
                    history_2[channel_offset] = zero
                if cutlass.const_expr(initial_state is not None):
                    for channel_pair in cutlass.range_constexpr(VEC_CHANNELS_PER_THREAD // 2):
                        pair_channel = channel_base + cutlass.Int32(2 * channel_pair)
                        state_element = cutlass.Int64(sequence) * cutlass.Int64(initial_state.stride[0]) + cutlass.Int64(pair_channel) * cutlass.Int64(
                            initial_state.stride[1]
                        )
                        values = _load_bf16x8(initial_state.iterator.toint() + state_element * cutlass.Int64(2))
                        channel_offset = 2 * channel_pair
                        history_0[channel_offset] = values[1]
                        history_1[channel_offset] = values[2]
                        history_2[channel_offset] = values[3]
                        history_0[channel_offset + 1] = values[5]
                        history_1[channel_offset + 1] = values[6]
                        history_2[channel_offset + 1] = values[7]

        if valid_channel_group:
            x_element = cutlass.Int64(token) * cutlass.Int64(x.stride[0]) + cutlass.Int64(channel_base)
            values = _load_bf16x8(x.iterator.toint() + x_element * cutlass.Int64(2))
            for channel_offset in cutlass.range_constexpr(VEC_CHANNELS_PER_THREAD):
                current[channel_offset] = values[channel_offset]

            for channel_pair in cutlass.range_constexpr(VEC_CHANNELS_PER_THREAD // 2):
                lo = 2 * channel_pair
                hi = lo + 1
                acc_lo, acc_hi = fmul2(history_0[lo], history_0[hi], weight_0[lo], weight_0[hi])
                acc_lo, acc_hi = ffma2(history_1[lo], history_1[hi], weight_1[lo], weight_1[hi], acc_lo, acc_hi)
                acc_lo, acc_hi = ffma2(history_2[lo], history_2[hi], weight_2[lo], weight_2[hi], acc_lo, acc_hi)
                acc_lo, acc_hi = ffma2(current[lo], current[hi], weight_3[lo], weight_3[hi], acc_lo, acc_hi)
                if cutlass.const_expr(bias is not None):
                    acc_lo = acc_lo + bias_values[lo]
                    acc_hi = acc_hi + bias_values[hi]
                gate_lo, gate_hi = sigmoid2(acc_lo, acc_hi)
                output_values[lo], output_values[hi] = fmul2(acc_lo, acc_hi, gate_lo, gate_hi)

            output_element = cutlass.Int64(token) * cutlass.Int64(output.stride[0]) + cutlass.Int64(channel_base)
            _store_bf16x8(
                output.iterator.toint() + output_element * cutlass.Int64(2),
                output_values[0],
                output_values[1],
                output_values[2],
                output_values[3],
                output_values[4],
                output_values[5],
                output_values[6],
                output_values[7],
            )

            if cutlass.const_expr(final_state is not None):
                if token + cutlass.Int32(1) == sequence_end:
                    for channel_pair in cutlass.range_constexpr(VEC_CHANNELS_PER_THREAD // 2):
                        pair_channel = channel_base + cutlass.Int32(2 * channel_pair)
                        state_element = cutlass.Int64(sequence) * cutlass.Int64(final_state.stride[0]) + cutlass.Int64(pair_channel) * cutlass.Int64(
                            final_state.stride[1]
                        )
                        channel_offset = 2 * channel_pair
                        _store_bf16x8(
                            final_state.iterator.toint() + state_element * cutlass.Int64(2),
                            history_0[channel_offset],
                            history_1[channel_offset],
                            history_2[channel_offset],
                            current[channel_offset],
                            history_0[channel_offset + 1],
                            history_1[channel_offset + 1],
                            history_2[channel_offset + 1],
                            current[channel_offset + 1],
                        )

            for channel_offset in cutlass.range_constexpr(VEC_CHANNELS_PER_THREAD):
                history_0[channel_offset] = history_1[channel_offset]
                history_1[channel_offset] = history_2[channel_offset]
                history_2[channel_offset] = current[channel_offset]

    if cutlass.const_expr(cu_seqlens is not None and final_state is not None):
        if valid_channel_group:
            _write_tile_empty_final_states_vec8(initial_state, final_state, cu_seqlens, num_sequences, start_sequence, first_token, tile_end, channel_base)


@cute.kernel
def _causal_conv1d_bulk_vec8_pipelined_fwd_kernel(
    x: cute.Tensor,
    weight: cute.Tensor,
    bias: Optional[cute.Tensor],
    output: cute.Tensor,
    tokens_per_sequence: cutlass.Int32,
    tiles_per_sequence: cutlass.Int32,
    n_channels: cutlass.Int32,
) -> None:
    """Low-register 4-token-pipelined vec8 forward for stateless dense sequences."""

    linear_tile = cutlass.Int32(cute.arch.block_idx()[0])
    channel_tile = cutlass.Int32(cute.arch.block_idx()[1])
    tidx = cutlass.Int32(cute.arch.thread_idx()[0])
    channel_base = channel_tile * cutlass.Int32(VEC_CHANNELS_PER_CTA) + tidx * cutlass.Int32(VEC_CHANNELS_PER_THREAD)

    if channel_base < n_channels:
        sequence = linear_tile // tiles_per_sequence
        local_tile = linear_tile - sequence * tiles_per_sequence
        sequence_start = sequence * tokens_per_sequence
        local_first = local_tile * cutlass.Int32(VEC_PIPELINED_TOKENS_PER_CTA)
        remaining = tokens_per_sequence - local_first
        tile_len = cutlass.Int32(VEC_PIPELINED_TOKENS_PER_CTA)
        if remaining < tile_len:
            tile_len = remaining
        first_token = sequence_start + local_first
        last_valid_token = sequence_start + tokens_per_sequence - cutlass.Int32(1)

        weight_0 = cute.make_rmem_tensor((VEC_CHANNELS_PER_THREAD,), cutlass.Float32)
        weight_1 = cute.make_rmem_tensor((VEC_CHANNELS_PER_THREAD,), cutlass.Float32)
        weight_2 = cute.make_rmem_tensor((VEC_CHANNELS_PER_THREAD,), cutlass.Float32)
        weight_3 = cute.make_rmem_tensor((VEC_CHANNELS_PER_THREAD,), cutlass.Float32)
        bias_values = cute.make_rmem_tensor((VEC_CHANNELS_PER_THREAD,), cutlass.Float32)
        zero = opaque_f32_zero()

        if cutlass.const_expr(weight.element_type == cutlass.Float32):
            for channel_offset in cutlass.range_constexpr(VEC_CHANNELS_PER_THREAD):
                w_addr = weight.iterator.toint() + cutlass.Int64(channel_base + cutlass.Int32(channel_offset)) * cutlass.Int64(WIDTH * 4)
                w0, w1, w2, w3 = _load_f32x4(w_addr)
                weight_0[channel_offset] = w0
                weight_1[channel_offset] = w1
                weight_2[channel_offset] = w2
                weight_3[channel_offset] = w3
        else:
            for channel_pair in cutlass.range_constexpr(VEC_CHANNELS_PER_THREAD // 2):
                pair_channel = channel_base + cutlass.Int32(2 * channel_pair)
                w_addr = weight.iterator.toint() + cutlass.Int64(pair_channel) * cutlass.Int64(WIDTH * 2)
                values = _load_bf16x8(w_addr)
                lo = 2 * channel_pair
                weight_0[lo] = values[0]
                weight_1[lo] = values[1]
                weight_2[lo] = values[2]
                weight_3[lo] = values[3]
                weight_0[lo + 1] = values[4]
                weight_1[lo + 1] = values[5]
                weight_2[lo + 1] = values[6]
                weight_3[lo + 1] = values[7]

        if cutlass.const_expr(bias is not None):
            bias_loaded = _load_bf16x8(bias.iterator.toint() + cutlass.Int64(channel_base) * cutlass.Int64(2))
            for channel_offset in cutlass.range_constexpr(VEC_CHANNELS_PER_THREAD):
                bias_values[channel_offset] = bias_loaded[channel_offset]
        else:
            for channel_offset in cutlass.range_constexpr(VEC_CHANNELS_PER_THREAD):
                bias_values[channel_offset] = zero

        x_row_bytes = cutlass.Int64(x.stride[0]) * cutlass.Int64(2)
        out_row_bytes = cutlass.Int64(output.stride[0]) * cutlass.Int64(2)
        x_ch_base = x.iterator.toint() + cutlass.Int64(channel_base) * cutlass.Int64(2)
        out_ch_base = output.iterator.toint() + cutlass.Int64(channel_base) * cutlass.Int64(2)

        zero_word = cutlass.Int32(0)
        h0 = cute.make_rmem_tensor((4,), cutlass.Int32)
        h1 = cute.make_rmem_tensor((4,), cutlass.Int32)
        h2 = cute.make_rmem_tensor((4,), cutlass.Int32)
        for p in cutlass.range_constexpr(4):
            h0[p] = zero_word
            h1[p] = zero_word
            h2[p] = zero_word

        if local_first >= cutlass.Int32(3):
            a0, a1, a2, a3 = _load_bf16x8_packed_nc(x_ch_base + cutlass.Int64(first_token - cutlass.Int32(3)) * x_row_bytes)
            h0[0] = a0
            h0[1] = a1
            h0[2] = a2
            h0[3] = a3
        if local_first >= cutlass.Int32(2):
            b0, b1, b2, b3 = _load_bf16x8_packed_nc(x_ch_base + cutlass.Int64(first_token - cutlass.Int32(2)) * x_row_bytes)
            h1[0] = b0
            h1[1] = b1
            h1[2] = b2
            h1[3] = b3
        if local_first >= cutlass.Int32(1):
            c0, c1, c2, c3 = _load_bf16x8_packed_nc(x_ch_base + cutlass.Int64(first_token - cutlass.Int32(1)) * x_row_bytes)
            h2[0] = c0
            h2[1] = c1
            h2[2] = c2
            h2[3] = c3

        pf = cute.make_rmem_tensor((VEC_PIPELINED_PREFETCH, 4), cutlass.Int32)
        for k in cutlass.range_constexpr(VEC_PIPELINED_PREFETCH):
            load_tok = first_token + cutlass.Int32(k)
            if load_tok > last_valid_token:
                load_tok = last_valid_token
            w0, w1, w2, w3 = _load_bf16x8_packed_nc(x_ch_base + cutlass.Int64(load_tok) * x_row_bytes)
            pf[k, 0] = w0
            pf[k, 1] = w1
            pf[k, 2] = w2
            pf[k, 3] = w3

        has_bias = bias is not None
        out_ptr = out_ch_base + cutlass.Int64(first_token) * out_row_bytes
        safe_tokens = tile_len - cutlass.Int32(VEC_PIPELINED_PREFETCH)
        if safe_tokens < cutlass.Int32(0):
            safe_tokens = cutlass.Int32(0)
        full_chunks = safe_tokens // cutlass.Int32(VEC_PIPELINED_PREFETCH)
        x_pf_ptr = x_ch_base + (cutlass.Int64(first_token) + cutlass.Int64(VEC_PIPELINED_PREFETCH)) * x_row_bytes

        for _ in cutlass.range(full_chunks, unroll=1):
            for k in cutlass.range_constexpr(VEC_PIPELINED_PREFETCH):
                nw0, nw1, nw2, nw3 = _load_bf16x8_packed_nc(x_pf_ptr)
                x_pf_ptr = x_pf_ptr + x_row_bytes
                o0 = _compute_vec8_pair(
                    h0[0],
                    h1[0],
                    h2[0],
                    pf[k, 0],
                    weight_0[0],
                    weight_0[1],
                    weight_1[0],
                    weight_1[1],
                    weight_2[0],
                    weight_2[1],
                    weight_3[0],
                    weight_3[1],
                    bias_values[0],
                    bias_values[1],
                    has_bias,
                )
                o1 = _compute_vec8_pair(
                    h0[1],
                    h1[1],
                    h2[1],
                    pf[k, 1],
                    weight_0[2],
                    weight_0[3],
                    weight_1[2],
                    weight_1[3],
                    weight_2[2],
                    weight_2[3],
                    weight_3[2],
                    weight_3[3],
                    bias_values[2],
                    bias_values[3],
                    has_bias,
                )
                o2 = _compute_vec8_pair(
                    h0[2],
                    h1[2],
                    h2[2],
                    pf[k, 2],
                    weight_0[4],
                    weight_0[5],
                    weight_1[4],
                    weight_1[5],
                    weight_2[4],
                    weight_2[5],
                    weight_3[4],
                    weight_3[5],
                    bias_values[4],
                    bias_values[5],
                    has_bias,
                )
                o3 = _compute_vec8_pair(
                    h0[3],
                    h1[3],
                    h2[3],
                    pf[k, 3],
                    weight_0[6],
                    weight_0[7],
                    weight_1[6],
                    weight_1[7],
                    weight_2[6],
                    weight_2[7],
                    weight_3[6],
                    weight_3[7],
                    bias_values[6],
                    bias_values[7],
                    has_bias,
                )
                _store_bf16x8_packed_cs(out_ptr, o0, o1, o2, o3)
                out_ptr = out_ptr + out_row_bytes
                for p in cutlass.range_constexpr(4):
                    h0[p] = h1[p]
                    h1[p] = h2[p]
                    h2[p] = pf[k, p]
                pf[k, 0] = nw0
                pf[k, 1] = nw1
                pf[k, 2] = nw2
                pf[k, 3] = nw3

        processed = full_chunks * cutlass.Int32(VEC_PIPELINED_PREFETCH)
        rem = tile_len - processed
        for r in cutlass.range(rem, unroll=1):
            cur_tok = first_token + processed + r
            cw0, cw1, cw2, cw3 = _load_bf16x8_packed_nc(x_ch_base + cutlass.Int64(cur_tok) * x_row_bytes)
            o0 = _compute_vec8_pair(
                h0[0],
                h1[0],
                h2[0],
                cw0,
                weight_0[0],
                weight_0[1],
                weight_1[0],
                weight_1[1],
                weight_2[0],
                weight_2[1],
                weight_3[0],
                weight_3[1],
                bias_values[0],
                bias_values[1],
                has_bias,
            )
            o1 = _compute_vec8_pair(
                h0[1],
                h1[1],
                h2[1],
                cw1,
                weight_0[2],
                weight_0[3],
                weight_1[2],
                weight_1[3],
                weight_2[2],
                weight_2[3],
                weight_3[2],
                weight_3[3],
                bias_values[2],
                bias_values[3],
                has_bias,
            )
            o2 = _compute_vec8_pair(
                h0[2],
                h1[2],
                h2[2],
                cw2,
                weight_0[4],
                weight_0[5],
                weight_1[4],
                weight_1[5],
                weight_2[4],
                weight_2[5],
                weight_3[4],
                weight_3[5],
                bias_values[4],
                bias_values[5],
                has_bias,
            )
            o3 = _compute_vec8_pair(
                h0[3],
                h1[3],
                h2[3],
                cw3,
                weight_0[6],
                weight_0[7],
                weight_1[6],
                weight_1[7],
                weight_2[6],
                weight_2[7],
                weight_3[6],
                weight_3[7],
                bias_values[6],
                bias_values[7],
                has_bias,
            )
            _store_bf16x8_packed_cs(out_ptr, o0, o1, o2, o3)
            out_ptr = out_ptr + out_row_bytes
            h0[0] = h1[0]
            h1[0] = h2[0]
            h2[0] = cw0
            h0[1] = h1[1]
            h1[1] = h2[1]
            h2[1] = cw1
            h0[2] = h1[2]
            h1[2] = h2[2]
            h2[2] = cw2
            h0[3] = h1[3]
            h1[3] = h2[3]
            h2[3] = cw3


class CausalConv1dBulkForwardKernel:
    """Host launcher for the BF16-activation, width-four forward slice.

    ``use_vec8`` is selected from the exact compilation target.  Its packed
    FP32 arithmetic requires SM100-or-newer instructions; the scalar schedule
    is the functional fallback on supported pre-SM100 architectures. Both
    BF16 and FP32 filter specializations accumulate in FP32.
    """

    def __init__(self, *, use_vec8: bool = True):
        self.use_vec8 = use_vec8

    @cute.jit
    def __call__(
        self,
        x: cute.Tensor,
        weight: cute.Tensor,
        bias: Optional[cute.Tensor],
        initial_state: Optional[cute.Tensor],
        cu_seqlens: Optional[cute.Tensor],
        output: cute.Tensor,
        final_state: Optional[cute.Tensor],
        num_sequences: cutlass.Int32,
        tokens_per_sequence: cutlass.Int32,
        n_channels: cutlass.Int32,
        stream: cuda.CUstream,
    ) -> None:
        if cutlass.const_expr(cu_seqlens is not None):
            _validate_cu_seqlens_kernel(
                cu_seqlens,
                num_sequences,
                cutlass.Int32(x.shape[0]),
            ).launch(
                grid=(1, 1, 1),
                block=(THREADS, 1, 1),
                stream=stream,
            )

        if cutlass.const_expr(self.use_vec8 and x.shape[1] % VEC_CHANNELS_PER_THREAD == 0):
            if cutlass.const_expr(cu_seqlens is None and initial_state is None and final_state is None):
                if tokens_per_sequence >= cutlass.Int32(VEC_PIPELINED_MIN_TOKENS):
                    tiles_per_seq = (tokens_per_sequence - cutlass.Int32(1)) // cutlass.Int32(VEC_PIPELINED_TOKENS_PER_CTA) + cutlass.Int32(1)
                    _causal_conv1d_bulk_vec8_pipelined_fwd_kernel(
                        x,
                        weight,
                        bias,
                        output,
                        tokens_per_sequence,
                        tiles_per_seq,
                        n_channels,
                    ).launch(
                        grid=(num_sequences * tiles_per_seq, cute.ceil_div(x.shape[1], VEC_CHANNELS_PER_CTA), 1),
                        block=(VEC_THREADS, 1, 1),
                        stream=stream,
                    )
                else:
                    _causal_conv1d_bulk_vec8_fwd_kernel(
                        x,
                        weight,
                        bias,
                        initial_state,
                        cu_seqlens,
                        output,
                        final_state,
                        num_sequences,
                        tokens_per_sequence,
                        n_channels,
                    ).launch(
                        grid=(cute.ceil_div(x.shape[0], VEC_TOKENS_PER_CTA), cute.ceil_div(x.shape[1], VEC_CHANNELS_PER_CTA), 1),
                        block=(VEC_THREADS, 1, 1),
                        stream=stream,
                    )
            else:
                _causal_conv1d_bulk_vec8_fwd_kernel(
                    x,
                    weight,
                    bias,
                    initial_state,
                    cu_seqlens,
                    output,
                    final_state,
                    num_sequences,
                    tokens_per_sequence,
                    n_channels,
                ).launch(
                    grid=(cute.ceil_div(x.shape[0], VEC_TOKENS_PER_CTA), cute.ceil_div(x.shape[1], VEC_CHANNELS_PER_CTA), 1),
                    block=(VEC_THREADS, 1, 1),
                    stream=stream,
                )
        else:
            _causal_conv1d_bulk_fwd_kernel(
                x,
                weight,
                bias,
                initial_state,
                cu_seqlens,
                output,
                final_state,
                num_sequences,
                tokens_per_sequence,
                n_channels,
            ).launch(
                grid=(cute.ceil_div(x.shape[0], TOKENS_PER_CTA), cute.ceil_div(x.shape[1], THREADS), 1),
                block=(THREADS, 1, 1),
                stream=stream,
            )
