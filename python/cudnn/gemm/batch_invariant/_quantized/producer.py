# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
#
# Adapted for cuDNN Frontend from FlashInfer's
# flashinfer/gemm/batch_invariant/blocks/producer.py (e2d163fb3d46).
"""TMA producers stream operand tiles in ascending K order."""

from __future__ import annotations

import cutlass
import cutlass.cute as cute


@cute.jit
def tma_produce_ktiles(
    k_tile_cnt: cutlass.Int32,
    ab_producer,
    tma_atom_a: cute.CopyAtom,
    tma_atom_b: cute.CopyAtom,
    tAgA_slice: cute.Tensor,
    tBgB_slice: cute.Tensor,
    tAsA: cute.Tensor,
    tBsB: cute.Tensor,
    a_mcast_mask,
    b_mcast_mask,
    land_producer=None,
):
    """The k-tiles of one tile (or of one chunk of a tile), ascending, into the ring. Returns the producer (loop-carried).
    ``land_producer``: A goes to its own per-CTA ring (the TMEM widen), unicast."""
    ab_producer.reset()
    if cutlass.const_expr(land_producer is not None):
        land_producer.reset()  # its count is the k-tile index
    peek_empty = ab_producer.try_acquire()
    for _ in cutlass.range(0, k_tile_cnt, 1, unroll=1):
        if cutlass.const_expr(land_producer is not None):
            land = land_producer.acquire_and_advance()
            cute.copy(tma_atom_a, tAgA_slice[(None, land.count)], tAsA[(None, land.index)], tma_bar_ptr=land.barrier)
        handle = ab_producer.acquire_and_advance(peek_empty)  # slot empty; leader arms the tx barrier
        if cutlass.const_expr(land_producer is None):
            cute.copy(
                tma_atom_a,
                tAgA_slice[(None, handle.count)],
                tAsA[(None, handle.index)],
                tma_bar_ptr=handle.barrier,
                mcast_mask=a_mcast_mask,
            )
        cute.copy(
            tma_atom_b,
            tBgB_slice[(None, handle.count)],
            tBsB[(None, handle.index)],
            tma_bar_ptr=handle.barrier,
            mcast_mask=b_mcast_mask,
        )
        peek_empty = cutlass.Boolean(1)
        if handle.count + 1 < k_tile_cnt:
            peek_empty = ab_producer.try_acquire()
    if cutlass.const_expr(land_producer is not None):
        return ab_producer, land_producer
    return ab_producer


@cute.jit
def tma_producer_loop(
    atom_thr_size: cutlass.Constexpr,
    k_tile_cnt: cutlass.Int32,
    tile_sched,
    ab_producer,
    tma_atom_a: cute.CopyAtom,
    tma_atom_b: cute.CopyAtom,
    tAgA: cute.Tensor,
    tBgB: cute.Tensor,
    tAsA: cute.Tensor,
    tBsB: cute.Tensor,
    a_mcast_mask,
    b_mcast_mask,
    chunks=1,
    cc: cutlass.Constexpr = False,
    chunk=None,
    land_producer=None,
):
    """``cc``: the in-CTA chunk fold (static); ``chunks`` is then its count, a runtime value (the operands' batch extent).
    ``chunk``: the in-cluster split's rank, the one chunk of the split views this CTA streams for every tile."""
    # the landing ring holds this CTA's own rows: its block index is the CTA's M tile, not the pair's
    a_div = 1 if land_producer is not None else atom_thr_size
    work_tile = tile_sched.initial_work_tile_info()
    while work_tile.is_valid_tile:
        coord = work_tile.tile_idx
        if cutlass.const_expr(not cc):
            # ((atom_v, rest_v), RestK): this tile's A rows / B columns, all k-tiles
            l = coord[2]
            if cutlass.const_expr(chunk is not None):
                l = chunk
            tAgA_slice = tAgA[(None, coord[0] // a_div, None, l)]
            tBgB_slice = tBgB[(None, coord[1], None, l)]
            if cutlass.const_expr(land_producer is not None):
                ab_producer, land_producer = tma_produce_ktiles(
                    k_tile_cnt, ab_producer, tma_atom_a, tma_atom_b, tAgA_slice, tBgB_slice, tAsA, tBsB, None, b_mcast_mask, land_producer
                )
            else:
                ab_producer = tma_produce_ktiles(
                    k_tile_cnt,
                    ab_producer,
                    tma_atom_a,
                    tma_atom_b,
                    tAgA_slice,
                    tBgB_slice,
                    tAsA,
                    tBsB,
                    a_mcast_mask,
                    b_mcast_mask,
                )
        else:
            for c in cutlass.range(0, chunks, 1, unroll=1):  # chunks ascending: the batch mode of the split views
                tAgA_slice = tAgA[(None, coord[0] // a_div, None, c)]
                tBgB_slice = tBgB[(None, coord[1], None, c)]
                if cutlass.const_expr(land_producer is not None):
                    ab_producer, land_producer = tma_produce_ktiles(
                        k_tile_cnt, ab_producer, tma_atom_a, tma_atom_b, tAgA_slice, tBgB_slice, tAsA, tBsB, None, b_mcast_mask, land_producer
                    )
                else:
                    ab_producer = tma_produce_ktiles(
                        k_tile_cnt,
                        ab_producer,
                        tma_atom_a,
                        tma_atom_b,
                        tAgA_slice,
                        tBgB_slice,
                        tAsA,
                        tBsB,
                        a_mcast_mask,
                        b_mcast_mask,
                    )
        tile_sched.advance_to_next_work()
        work_tile = tile_sched.get_current_work()
    ab_producer.tail()
    if cutlass.const_expr(land_producer is not None):
        land_producer.tail()
