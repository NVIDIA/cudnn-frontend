# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Origin-aware THD fold of compact per-Q-head dK/dV partials.

The shared vector reducer owns accumulation and conversion. This module only
maps sequence-local live rows to compact scratch and each output's independent
ragged origin; it adds no architecture-specific instructions or repacking.
"""

import cutlass
import cutlass.cute as cute

from cudnn.frost.tile_dsl.thd import THD_CU_K_TOTAL_OFF, thd_port_origin, thd_token_batch
from .bprop_chain_common import _reduce_group_vec

REDUCE_THREADS = 256
REDUCE_VECTOR = 8
REDUCE_MAX_BLOCKS = 65535


def _reduce_launch_grid(blocks, batch: int, heads: int):
    """Bound the physical grid; kernels stride over logical work with Int64 indices."""
    if batch <= 65535 and heads <= 65535:
        bounded = min(blocks, REDUCE_MAX_BLOCKS) if isinstance(blocks, int) else cute.math.min(blocks, cutlass.Int64(REDUCE_MAX_BLOCKS))
        return (bounded, batch, heads), False
    if batch * heads > 2**31 - 1:
        raise ValueError("THD backward fold exceeds the flat grid.x limit")
    # Do not multiply the runtime block count into grid.x. It can exceed 2^32
    # and silently wrap during launch narrowing even when batch*heads fits.
    return (min(batch * heads, REDUCE_MAX_BLOCKS), 1, 1), True


@cute.jit
def _reduce_thd_port(
    part,
    out,
    origins,
    local_pos,
    batch,
    kv_head,
    start,
    length,
    origin: cutlass.Constexpr,
    D: cutlass.Constexpr,
    group: cutlass.Constexpr,
    io_dtype: cutlass.Constexpr,
):
    """Decode a vector in this port's width before applying its physical origin."""
    row, col = local_pos // D, local_pos % D
    if row < length:
        h_kv, h_q = out.shape[2], part.shape[2]
        index = ((row * h_kv + cutlass.Int64(kv_head)) * D + col) // REDUCE_VECTOR
        token = thd_port_origin(origins, origin, batch, start)
        bias = (
            token * cutlass.Int64(out.stride[1]) + row * (cutlass.Int64(out.stride[1]) - h_kv * D) + cutlass.Int64(kv_head) * (cutlass.Int64(out.stride[2]) - D)
        )
        _reduce_group_vec(
            part.iterator.raw_ptr() + start * cutlass.Int64(part.stride[1]),
            out.iterator.raw_ptr() + bias,
            index,
            h_kv,
            h_q,
            D=D,
            group=group,
            io_dtype=io_dtype,
            wide=True,
        )


@cute.jit
def _reduce_thd_owner(
    dk_part,
    dv_part,
    dk,
    dv,
    meta,
    origins,
    n_batch,
    batch,
    kv_head,
    first_block,
    block_stride,
    dk_origin: cutlass.Constexpr,
    dv_origin: cutlass.Constexpr,
    D: cutlass.Constexpr,
    group: cutlass.Constexpr,
    io_dtype: cutlass.Constexpr,
):
    """Visit actual live vectors, skipping empty owners without scanning max_skv tiles."""
    data = cutlass.make_array_view(meta)
    length = cutlass.Int64(data[batch])
    start = cutlass.Int64(data[2 * cutlass.Int64(n_batch) + 1 + cutlass.Int64(batch)])
    first = cutlass.Int64(first_block) * REDUCE_THREADS + cutlass.Int64(cute.arch.thread_idx()[0])
    stride = cutlass.Int64(block_stride) * REDUCE_THREADS
    vectors = length * cutlass.const_expr(max(D, dv.shape[3]) // REDUCE_VECTOR)
    # Compact dK and dV partials have their own feature widths. Reusing dK's
    # row/column decode for dV would cross rows and miss the final live tokens.
    local_vec = first
    while local_vec < vectors:
        local_pos = local_vec * REDUCE_VECTOR
        _reduce_thd_port(dk_part, dk, origins, local_pos, batch, kv_head, start, length, dk_origin, D, group, io_dtype)
        _reduce_thd_port(dv_part, dv, origins, local_pos, batch, kv_head, start, length, dv_origin, dv.shape[3], group, io_dtype)
        local_vec += stride


@cute.kernel
def dkv_reduce_thd_origins_kernel(
    dk_part: cute.Tensor,
    dv_part: cute.Tensor,
    dk: cute.Tensor,
    dv: cute.Tensor,
    meta: cute.Tensor,
    origins: cute.Tensor,
    n_batch: cutlass.Int32,
    dk_origin: cutlass.Constexpr[int],
    dv_origin: cutlass.Constexpr[int],
    D: cutlass.Constexpr[int],
    group: cutlass.Constexpr[int],
    io_dtype: cutlass.Constexpr,
    flat_grid: cutlass.Constexpr[bool] = False,
    grid_stride: cutlass.Constexpr[bool] = True,
    packed: cutlass.Constexpr[bool] = False,
):
    """Each live 16-byte output vector has one owner; both sums are FP32.

    ``packed``: grid (x, 1, Hkv) strides over the live packed KV vectors (``cu_k[B]`` tokens), each decoded to its sequence through the KV
    prefix, so the grid follows the declared packed total instead of batch x the per-sequence envelope."""
    block, batch, kv_head = cute.arch.block_idx()
    if cutlass.const_expr(packed):
        data = cutlass.make_array_view(meta)
        per_token = cutlass.const_expr(max(D, dv.shape[3]) // REDUCE_VECTOR)
        vectors = cutlass.Int64(data[THD_CU_K_TOTAL_OFF(n_batch)]) * per_token
        vec = cutlass.Int64(block) * REDUCE_THREADS + cutlass.Int64(cute.arch.thread_idx()[0])
        stride = cutlass.Int64(cute.arch.grid_dim()[0]) * REDUCE_THREADS
        while vec < vectors:
            b = thd_token_batch(data, 2 * n_batch + 1, n_batch, cutlass.Int32(vec // per_token))
            start = cutlass.Int64(data[2 * n_batch + 1 + b])
            length = cutlass.Int64(data[b])
            local_pos = (vec - start * per_token) * REDUCE_VECTOR
            _reduce_thd_port(dk_part, dk, origins, local_pos, b, kv_head, start, length, dk_origin, D, group, io_dtype)
            _reduce_thd_port(dv_part, dv, origins, local_pos, b, kv_head, start, length, dv_origin, dv.shape[3], group, io_dtype)
            vec += stride
    elif cutlass.const_expr(flat_grid):
        owners = cutlass.Int64(n_batch) * cutlass.Int64(dk.shape[2])
        owner = cutlass.Int64(block)
        owner_stride = cutlass.Int64(cute.arch.grid_dim()[0])
        while owner < owners:
            _reduce_thd_owner(
                dk_part, dv_part, dk, dv, meta, origins, n_batch, owner % n_batch, owner // n_batch, 0, 1, dk_origin, dv_origin, D, group, io_dtype
            )
            owner += owner_stride
    elif cutlass.const_expr(grid_stride):
        _reduce_thd_owner(
            dk_part, dv_part, dk, dv, meta, origins, n_batch, batch, kv_head, block, cute.arch.grid_dim()[0], dk_origin, dv_origin, D, group, io_dtype
        )
    else:
        # The ordinary grid already has one block per live vector tile. Keep
        # its original straight-line body: the grid-stride loop costs device
        # time even when every lane visits at most one vector. In this branch
        # batch and head fit grid.y/z, so the metadata offset fits Int32.
        tid = cute.arch.thread_idx()[0]
        local_vec = cutlass.Int64(block) * REDUCE_THREADS + cutlass.Int64(tid)
        local_pos = local_vec * REDUCE_VECTOR
        data = cutlass.make_array_view(meta)
        length = cutlass.Int64(data[batch])
        start = cutlass.Int64(data[2 * n_batch + 1 + batch])
        _reduce_thd_port(dk_part, dk, origins, local_pos, batch, kv_head, start, length, dk_origin, D, group, io_dtype)
        _reduce_thd_port(dv_part, dv, origins, local_pos, batch, kv_head, start, length, dv_origin, dv.shape[3], group, io_dtype)


dkv_reduce_thd_origins_kernel.set_name_prefix("cudnn", remove_cutlass_symbol=True)


@cute.jit
def dkv_reduce_thd_origins_host(
    dk_part,
    dv_part,
    dk,
    dv,
    meta,
    origins,
    n_batch,
    max_skv,
    dk_origin: cutlass.Constexpr[int],
    dv_origin: cutlass.Constexpr[int],
    D: cutlass.Constexpr[int],
    group: cutlass.Constexpr[int],
    io_dtype: cutlass.Constexpr,
    stream,
    t_kv=None,
):
    """One fold launch; device lengths guard every input read and output write.

    Partials are compact [1,T,Hq,D] and outputs [1,Tphys,Hkv,D] with unit
    feature stride and vector-aligned token/head strides. D is the dK width;
    dV retains its own declared width. Both are divisible by eight. The output
    origins may differ independently. ``t_kv`` (the declared packed KV total; ``None`` = the per-sequence envelope grid) sizes a packed
    grid over the KV tokens instead. ``n_batch`` may be a runtime Int32 only with ``t_kv``; the envelope grid needs a Python int.
    """
    width = cutlass.const_expr(max(D, dv.shape[3]))
    if cutlass.const_expr(t_kv is not None):
        blocks = cute.math.max((cutlass.Int64(t_kv) * (width // REDUCE_VECTOR) + REDUCE_THREADS - 1) // REDUCE_THREADS, cutlass.Int64(1))
        dkv_reduce_thd_origins_kernel(dk_part, dv_part, dk, dv, meta, origins, n_batch, dk_origin, dv_origin, D, group, io_dtype, False, True, True).launch(
            grid=(cute.math.min(blocks, cutlass.Int64(REDUCE_MAX_BLOCKS)), 1, dk.shape[2]), block=(REDUCE_THREADS, 1, 1), stream=stream
        )
    else:
        blocks = cute.math.max((cutlass.Int64(max_skv) * (width // REDUCE_VECTOR) + REDUCE_THREADS - 1) // REDUCE_THREADS, cutlass.Int64(1))
        grid, flat_grid = _reduce_launch_grid(blocks, n_batch, dk.shape[2])
        if cutlass.const_expr(flat_grid):
            dkv_reduce_thd_origins_kernel(dk_part, dv_part, dk, dv, meta, origins, n_batch, dk_origin, dv_origin, D, group, io_dtype, True).launch(
                grid=grid, block=(REDUCE_THREADS, 1, 1), stream=stream
            )
        elif blocks <= REDUCE_MAX_BLOCKS:
            # max_skv remains a runtime argument. Both launch variants belong to
            # one compiled artifact, with no new key, device read or extra launch.
            dkv_reduce_thd_origins_kernel(dk_part, dv_part, dk, dv, meta, origins, n_batch, dk_origin, dv_origin, D, group, io_dtype, False, False).launch(
                grid=grid, block=(REDUCE_THREADS, 1, 1), stream=stream
            )
        else:
            dkv_reduce_thd_origins_kernel(dk_part, dv_part, dk, dv, meta, origins, n_batch, dk_origin, dv_origin, D, group, io_dtype).launch(
                grid=grid, block=(REDUCE_THREADS, 1, 1), stream=stream
            )
