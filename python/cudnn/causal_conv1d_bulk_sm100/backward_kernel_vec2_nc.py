# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Zero-shared-memory vec2 pipelined specialization for dense width-four conv backward.

This FE-native schedule targets high-SM-count architectures (such as SM107) where
eight-token register prefetch via ``ld.global.nc.b32``, streaming ``st.global.cs.b32``,
packed-f32x2 arithmetic, and a fast-tanh SiLU derivative saturate HBM bandwidth on both
contiguous and padded channel-last ``[1, T, D]`` layouts without shared memory or
``cp.async`` staging.

Each 128-thread CTA owns 256 adjacent BF16 channels (two channels per thread, 128 bytes
per warp). The main kernel writes one FP32 ``[token_tile, channel, tap]`` partial and
reuses the shared deterministic 16-way FP32 reducer in :mod:`backward_kernel_vec4`.
"""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
from cutlass import cute
from cutlass.cute.arch.nvvm_wrappers import inline_ptx

from cudnn.frost.tile_dsl.pointwise import f16x2_to_f32, fp32_to_fp16

from .backward_kernel_vec4 import _REDUCTION_SPLITS, _reduce_dweight_vec4_partials_kernel

_WIDTH = 4
_VEC = 2
_THREADS = 128
_CHANNELS_PER_CTA = _THREADS * _VEC
_PREFETCH_DEPTH = 8
_F32 = cutlass.Float32


@cute.jit
def _ld_nc_u32(address: cutlass.Int64):
    return inline_ptx(
        "ld.global.nc.b32 $0, [$1];",
        write_only_types=[cutlass.Int32],
        read_only_args=[address],
    )


@cute.jit
def _st_cs_u32(address: cutlass.Int64, value: cutlass.Int32) -> None:
    inline_ptx(
        "st.global.cs.b32 [$0], $1;",
        read_only_args=[address, value],
    )


@cute.jit
def _stream_step_vec2_nc(
    x_packed: cutlass.Int32,
    dy_packed: cutlass.Int32,
    w0,
    w1,
    w2,
    w3,
    xh0: cutlass.Int32,
    xh1: cutlass.Int32,
    xh2: cutlass.Int32,
    dz0,
    dz1,
    dz2,
    dw0,
    dw1,
    dw2,
    dw3,
    dy_mask: cutlass.Float32,
    accumulate_dweight: cutlass.Constexpr,
    produce_dx: cutlass.Constexpr,
    masked: cutlass.Constexpr,
):
    """Advance one token for two adjacent channels using SM100+ packed-f32x2 math."""

    fma2 = cute.arch.fma_packed_f32x2
    mul2 = cute.arch.mul_packed_f32x2
    add2 = cute.arch.add_packed_f32x2
    one2 = (_F32(1.0), _F32(1.0))

    current = f16x2_to_f32(x_packed, dtype=cutlass.BFloat16)
    dy_value = f16x2_to_f32(dy_packed, dtype=cutlass.BFloat16)
    if cutlass.const_expr(masked):
        dy_value = mul2(dy_value, (dy_mask, dy_mask))

    x0 = f16x2_to_f32(xh0, dtype=cutlass.BFloat16)
    x1 = f16x2_to_f32(xh1, dtype=cutlass.BFloat16)
    x2 = f16x2_to_f32(xh2, dtype=cutlass.BFloat16)

    # Weights are pre-scaled by 0.5 so one tanh.approx evaluates SiLU'(z).
    z_half = mul2(x0, w0)
    z_half = fma2(x1, w1, z_half)
    z_half = fma2(x2, w2, z_half)
    z_half = fma2(current, w3, z_half)

    tanh_half = (
        cute.math.tanh(z_half[0], fastmath=True),
        cute.math.tanh(z_half[1], fastmath=True),
    )
    one_minus_tanh_squared = fma2((-tanh_half[0], -tanh_half[1]), tanh_half, one2)
    derivative_twice = fma2(z_half, one_minus_tanh_squared, add2(one2, tanh_half))
    dz_twice = mul2(dy_value, derivative_twice)

    if cutlass.const_expr(accumulate_dweight):
        dw0 = fma2(x0, dz_twice, dw0)
        dw1 = fma2(x1, dz_twice, dw1)
        dw2 = fma2(x2, dz_twice, dw2)
        dw3 = fma2(current, dz_twice, dw3)

    dx_packed = cutlass.Int32(0)
    if cutlass.const_expr(produce_dx):
        dx = mul2(dz0, w3)
        dx = fma2(dz1, w2, dx)
        dx = fma2(dz2, w1, dx)
        dx = fma2(dz_twice, w0, dx)
        dx_packed = fp32_to_fp16(dx[0], dx[1], dtype=cutlass.BFloat16)

    return dx_packed, xh1, xh2, x_packed, dz1, dz2, dz_twice, dw0, dw1, dw2, dw3


@cute.kernel
def _causal_conv1d_bulk_bwd_vec2_nc_kernel(
    x: cute.Tensor,
    weight: cute.Tensor,
    dy: cute.Tensor,
    dx: cute.Tensor,
    dweight_partials: cute.Tensor,
    sequence_length: cutlass.Int32,
    tokens_per_cta: cutlass.Int32,
    n_token_tiles: cutlass.Constexpr,
    n_channels: cutlass.Constexpr,
) -> None:
    """Stream one token tile by two channels per thread with eight-token register prefetch."""

    thread = cutlass.Int32(cute.arch.thread_idx()[0])
    channel_tile = cutlass.Int32(cute.arch.block_idx()[0])
    token_tile = cutlass.Int32(cute.arch.block_idx()[1])

    channel_vectors = n_channels // _VEC
    channel_vector = channel_tile * cutlass.Int32(_THREADS) + thread
    channel_base = channel_vector * cutlass.Int32(_VEC)

    global_weight = cute.make_tensor(
        weight.iterator,
        cute.make_layout((channel_vectors, _WIDTH * _VEC), stride=(_WIDTH * _VEC, 1)),
    )
    packed_weight = cute.make_rmem_tensor((_WIDTH * _VEC,), weight.element_type)
    cute.autovec_copy(global_weight[(channel_vector, None)], packed_weight)
    half = _F32(0.5)
    w0 = (packed_weight[0].to(_F32) * half, packed_weight[4].to(_F32) * half)
    w1 = (packed_weight[1].to(_F32) * half, packed_weight[5].to(_F32) * half)
    w2 = (packed_weight[2].to(_F32) * half, packed_weight[6].to(_F32) * half)
    w3 = (packed_weight[3].to(_F32) * half, packed_weight[7].to(_F32) * half)

    x_stride_bytes = cutlass.Int64(x.stride[0]) * cutlass.Int64(2)
    dy_stride_bytes = cutlass.Int64(dy.stride[0]) * cutlass.Int64(2)
    dx_stride_bytes = cutlass.Int64(dx.stride[0]) * cutlass.Int64(2)
    x_ch_base = x.iterator.toint() + cutlass.Int64(channel_base) * cutlass.Int64(2)
    dy_ch_base = dy.iterator.toint() + cutlass.Int64(channel_base) * cutlass.Int64(2)
    dx_ch_base = dx.iterator.toint() + cutlass.Int64(channel_base) * cutlass.Int64(2)

    token_start = token_tile * tokens_per_cta
    token_end = token_start + tokens_per_cta
    if token_end > sequence_length:
        token_end = sequence_length
    tile_tokens = token_end - token_start

    xh0 = cutlass.Int32(0)
    xh1 = cutlass.Int32(0)
    xh2 = cutlass.Int32(0)
    zero2 = (_F32(0.0), _F32(0.0))
    dz0 = zero2
    dz1 = zero2
    dz2 = zero2
    dw0 = zero2
    dw1 = zero2
    dw2 = zero2
    dw3 = zero2

    if token_start >= cutlass.Int32(3):
        xh0 = _ld_nc_u32(x_ch_base + cutlass.Int64(token_start - cutlass.Int32(3)) * x_stride_bytes)
        xh1 = _ld_nc_u32(x_ch_base + cutlass.Int64(token_start - cutlass.Int32(2)) * x_stride_bytes)
        xh2 = _ld_nc_u32(x_ch_base + cutlass.Int64(token_start - cutlass.Int32(1)) * x_stride_bytes)

    pf_x = cute.make_rmem_tensor((_PREFETCH_DEPTH,), cutlass.Int32)
    pf_dy = cute.make_rmem_tensor((_PREFETCH_DEPTH,), cutlass.Int32)
    last_row = sequence_length - cutlass.Int32(1)
    for k in cutlass.range_constexpr(_PREFETCH_DEPTH):
        t = token_start + cutlass.Int32(k)
        if t > last_row:
            t = last_row
        pf_x[k] = _ld_nc_u32(x_ch_base + cutlass.Int64(t) * x_stride_bytes)
        pf_dy[k] = _ld_nc_u32(dy_ch_base + cutlass.Int64(t) * dy_stride_bytes)

    one = _F32(1.0)
    for prime_idx in cutlass.range_constexpr(3):
        slot = prime_idx % _PREFETCH_DEPTH
        _, xh0, xh1, xh2, dz0, dz1, dz2, dw0, dw1, dw2, dw3 = _stream_step_vec2_nc(
            pf_x[slot],
            pf_dy[slot],
            w0,
            w1,
            w2,
            w3,
            xh0,
            xh1,
            xh2,
            dz0,
            dz1,
            dz2,
            dw0,
            dw1,
            dw2,
            dw3,
            one,
            True,
            False,
            False,
        )
        next_t = token_start + cutlass.Int32(prime_idx + _PREFETCH_DEPTH)
        if next_t > last_row:
            next_t = last_row
        pf_x[slot] = _ld_nc_u32(x_ch_base + cutlass.Int64(next_t) * x_stride_bytes)
        pf_dy[slot] = _ld_nc_u32(dy_ch_base + cutlass.Int64(next_t) * dy_stride_bytes)

    main_tokens = tile_tokens - cutlass.Int32(3)
    safe_end = sequence_length - cutlass.Int32(_PREFETCH_DEPTH)
    safe_tokens = safe_end - (token_start + cutlass.Int32(3))
    if safe_tokens > main_tokens:
        safe_tokens = main_tokens
    if safe_tokens < cutlass.Int32(0):
        safe_tokens = cutlass.Int32(0)
    full_chunks = safe_tokens // cutlass.Int32(_PREFETCH_DEPTH)

    cur_t = token_start + cutlass.Int32(3)
    x_pf_ptr = x_ch_base + cutlass.Int64(cur_t + cutlass.Int32(_PREFETCH_DEPTH)) * x_stride_bytes
    dy_pf_ptr = dy_ch_base + cutlass.Int64(cur_t + cutlass.Int32(_PREFETCH_DEPTH)) * dy_stride_bytes
    dx_ptr = dx_ch_base + cutlass.Int64(token_start) * dx_stride_bytes

    for _ in cutlass.range(full_chunks, unroll=1):
        for k in cutlass.range_constexpr(_PREFETCH_DEPTH):
            slot = (3 + k) % _PREFETCH_DEPTH
            next_x = _ld_nc_u32(x_pf_ptr)
            next_dy = _ld_nc_u32(dy_pf_ptr)
            dx_out, xh0, xh1, xh2, dz0, dz1, dz2, dw0, dw1, dw2, dw3 = _stream_step_vec2_nc(
                pf_x[slot],
                pf_dy[slot],
                w0,
                w1,
                w2,
                w3,
                xh0,
                xh1,
                xh2,
                dz0,
                dz1,
                dz2,
                dw0,
                dw1,
                dw2,
                dw3,
                one,
                True,
                True,
                False,
            )
            _st_cs_u32(dx_ptr, dx_out)
            pf_x[slot] = next_x
            pf_dy[slot] = next_dy
            x_pf_ptr = x_pf_ptr + x_stride_bytes
            dy_pf_ptr = dy_pf_ptr + dy_stride_bytes
            dx_ptr = dx_ptr + dx_stride_bytes
        cur_t = cur_t + cutlass.Int32(_PREFETCH_DEPTH)

    rem = main_tokens - full_chunks * cutlass.Int32(_PREFETCH_DEPTH)
    for _ in cutlass.range(rem, unroll=1):
        x_val = _ld_nc_u32(x_ch_base + cutlass.Int64(cur_t) * x_stride_bytes)
        dy_val = _ld_nc_u32(dy_ch_base + cutlass.Int64(cur_t) * dy_stride_bytes)
        dx_out, xh0, xh1, xh2, dz0, dz1, dz2, dw0, dw1, dw2, dw3 = _stream_step_vec2_nc(
            x_val,
            dy_val,
            w0,
            w1,
            w2,
            w3,
            xh0,
            xh1,
            xh2,
            dz0,
            dz1,
            dz2,
            dw0,
            dw1,
            dw2,
            dw3,
            one,
            True,
            True,
            False,
        )
        _st_cs_u32(dx_ptr, dx_out)
        cur_t = cur_t + cutlass.Int32(1)
        dx_ptr = dx_ptr + dx_stride_bytes

    for drain_idx in cutlass.range_constexpr(3):
        source_token = token_end + cutlass.Int32(drain_idx)
        mask = _F32(0.0)
        clamped_token = last_row
        if source_token < sequence_length:
            mask = _F32(1.0)
            clamped_token = source_token
        x_val = _ld_nc_u32(x_ch_base + cutlass.Int64(clamped_token) * x_stride_bytes)
        dy_val = _ld_nc_u32(dy_ch_base + cutlass.Int64(clamped_token) * dy_stride_bytes)
        dx_out, xh0, xh1, xh2, dz0, dz1, dz2, dw0, dw1, dw2, dw3 = _stream_step_vec2_nc(
            x_val,
            dy_val,
            w0,
            w1,
            w2,
            w3,
            xh0,
            xh1,
            xh2,
            dz0,
            dz1,
            dz2,
            dw0,
            dw1,
            dw2,
            dw3,
            mask,
            False,
            True,
            True,
        )
        _st_cs_u32(dx_ptr, dx_out)
        dx_ptr = dx_ptr + dx_stride_bytes

    global_partials = cute.make_tensor(
        dweight_partials.iterator,
        cute.make_layout(
            (n_token_tiles, n_channels, _WIDTH),
            stride=(n_channels * _WIDTH, _WIDTH, 1),
        ),
    )
    partial_0 = cute.make_rmem_tensor((_WIDTH,), _F32)
    partial_1 = cute.make_rmem_tensor((_WIDTH,), _F32)
    partial_0[0] = dw0[0] * half
    partial_0[1] = dw1[0] * half
    partial_0[2] = dw2[0] * half
    partial_0[3] = dw3[0] * half
    partial_1[0] = dw0[1] * half
    partial_1[1] = dw1[1] * half
    partial_1[2] = dw2[1] * half
    partial_1[3] = dw3[1] * half
    cute.autovec_copy(partial_0, global_partials[(token_tile, channel_base, None)])
    cute.autovec_copy(partial_1, global_partials[(token_tile, channel_base + cutlass.Int32(1), None)])


class CausalConv1dBulkBackwardVec2NcKernel:
    """Host launcher matching the prototype backward API's compiled ABI."""

    def __init__(
        self,
        *,
        sequence_length: int,
        n_channels: int,
        tokens_per_cta: int,
        n_token_tiles: int,
        reduction_threads: int,
    ) -> None:
        if sequence_length < 3:
            raise ValueError(f"sequence_length must be at least 3, got {sequence_length}")
        if n_channels % _CHANNELS_PER_CTA != 0:
            raise ValueError(f"n_channels must be divisible by {_CHANNELS_PER_CTA}, got {n_channels}")
        if tokens_per_cta < 3:
            raise ValueError(f"tokens_per_cta must be at least 3, got {tokens_per_cta}")
        expected_tiles = (sequence_length + tokens_per_cta - 1) // tokens_per_cta
        if n_token_tiles != expected_tiles:
            raise ValueError(f"n_token_tiles mismatch: expected {expected_tiles}, got {n_token_tiles}")
        last_tile_tokens = sequence_length - (n_token_tiles - 1) * tokens_per_cta
        if last_tile_tokens < 3:
            raise ValueError(f"the final token tile must contain at least 3 tokens, got {last_tile_tokens}")
        if reduction_threads <= 0 or reduction_threads % _REDUCTION_SPLITS != 0:
            raise ValueError(f"reduction_threads must be positive and divisible by {_REDUCTION_SPLITS}, got {reduction_threads}")
        channels_per_reduction_block = reduction_threads // _REDUCTION_SPLITS
        if n_channels % channels_per_reduction_block != 0:
            raise ValueError(f"n_channels must be divisible by {channels_per_reduction_block}, got {n_channels}")

        self.sequence_length = sequence_length
        self.n_channels = n_channels
        self.tokens_per_cta = tokens_per_cta
        self.n_token_tiles = n_token_tiles
        self.reduction_threads = reduction_threads

    @cute.jit
    def __call__(
        self,
        x: cute.Tensor,
        weight: cute.Tensor,
        bias: cute.Tensor | None,
        dy: cute.Tensor,
        dx: cute.Tensor,
        dw_accum: cute.Tensor,
        db_accum: cute.Tensor | None,
        dweight_partials: cute.Tensor,
        cu_seqlens: cute.Tensor | None,
        initial_state: cute.Tensor | None,
        d_final_state: cute.Tensor | None,
        d_initial_state: cute.Tensor | None,
        packed_tile_map: cute.Tensor | None,
        stream: cuda.CUstream,
    ) -> None:
        _causal_conv1d_bulk_bwd_vec2_nc_kernel(
            x,
            weight,
            dy,
            dx,
            dweight_partials,
            cutlass.Int32(self.sequence_length),
            cutlass.Int32(self.tokens_per_cta),
            self.n_token_tiles,
            self.n_channels,
        ).launch(
            grid=(self.n_channels // _CHANNELS_PER_CTA, self.n_token_tiles, 1),
            block=(_THREADS, 1, 1),
            stream=stream,
        )
        _reduce_dweight_vec4_partials_kernel(
            dweight_partials,
            dw_accum,
            cutlass.Int32(self.n_token_tiles),
            self.n_channels,
            self.reduction_threads // _REDUCTION_SPLITS,
        ).launch(
            grid=(self.n_channels // (self.reduction_threads // _REDUCTION_SPLITS), 1, 1),
            block=(self.reduction_threads // _REDUCTION_SPLITS, _REDUCTION_SPLITS, 1),
            stream=stream,
        )


__all__ = ["CausalConv1dBulkBackwardVec2NcKernel"]
