# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# ADAPT provenance https://gitlab-master.nvidia.com/gkwasniewski/adapt
"""Exact carry equality check for the 16-head GDN-2 overlap schedule."""

import cutlass
import cutlass.cute as cute
import cutlass.experimental.primitives as nvvm

from cudnn.frost.tile_dsl.tma import ld_global_v4
from cudnn.frost.pdl import graph_pdl_default
from cudnn.frost.tile_dsl.barrier import wait_on_dependent_grids

HEADS = 16
PIECES = 9
CUTS = PIECES - 1
BT = 16
OVERLAP_ROWS = PIECES * HEADS
STATE_WIDTH = 128
STATE_WORDS = CUTS * HEADS * STATE_WIDTH * STATE_WIDTH
COMPARE_BLOCKS = 256
COMPARE_THREADS = 256
VEC_WORDS = 4
RETRY_WORD = 4  # Keep the stock chain's retry view aligned to 16 bytes.
USE_PDL = graph_pdl_default()


@cute.jit
def write_item(table, row, head, write_start, write_end, compute_start, begin, end, final_dst):
    table[row, 0] = 0
    table[row, 1] = head
    table[row, 2] = write_start
    table[row, 3] = write_end
    table[row, 4] = compute_start
    table[row, 5] = write_end
    table[row, 6] = begin
    table[row, 7] = end
    table[row, 8] = final_dst
    table[row, 9] = 0 if write_start == 0 else -1


@cute.jit
def build_overlap_table(tokens: cutlass.Constexpr, thread, cu, gate, table, counts, scheduler):
    eligible = (cu[0] == 0) & (cu[1] == tokens)
    weak_head = cutlass.Boolean(False)
    if eligible:
        if thread < HEADS * 32:
            lane = thread % 32
            # Each head samples four adjacent channels at eight token positions.
            # This hint can bypass speculation; only the later FP32 check can accept it.
            sampled = gate[(lane // 4) * (tokens // 8), thread // 32, lane % 4].to(cutlass.Float32)
            all_weak = cutlass.Boolean(nvvm.vote_sync(0xFFFFFFFF, sampled < cutlass.Float32(-5.5), "all"))
            weak_head = all_weak & (lane == 0)
        weak_batch = cutlass.Boolean(nvvm.barrier_cta_red_aligned(weak_head, 0, "or"))
        eligible = ~weak_batch
    if thread == 0:
        counts[0] = OVERLAP_ROWS if eligible else 0
        counts[RETRY_WORD] = 0 if eligible else 1
        scheduler[0] = 0
        scheduler[1] = 0
    if eligible and thread < OVERLAP_ROWS:
        chunks = tokens // BT
        warmup = (128 if tokens == 2048 else 192) // BT
        head = thread % HEADS
        piece = thread // HEADS
        work = chunks + CUTS * warmup
        begin = piece * work // PIECES - cutlass.max(0, piece - 1) * warmup
        end = (piece + 1) * work // PIECES - piece * warmup
        compute_start = cutlass.max(0, begin - warmup)
        exit_slot = piece if piece < CUTS else -1
        write_item(table, thread, head, begin, end, compute_start, 0, tokens, exit_slot)


@cute.jit
def store_incoming_carry(state, piece, head, row, col, values, columns: cutlass.Constexpr):
    # The two compute roles own disjoint key halves of each FP32 carry row.
    dst = (state.iterator + state.layout((CUTS + piece - 1, head, row, col))).raw_ptr()
    for word in cutlass.range_constexpr(0, columns, 4):
        (dst + word).store(
            cutlass.Vector.from_elements(tuple(values[word + i] for i in range(4)), cutlass.Float32),
            alignment=16,
        )


@cute.kernel
def compare_boundary_carry(state, counts):
    if cutlass.const_expr(USE_PDL):
        wait_on_dependent_grids()
    thread, _, _ = cute.arch.thread_idx()
    block, _, _ = cute.arch.block_idx()
    if counts[0] != 0:
        offset = (block * COMPARE_THREADS + thread) * VEC_WORDS
        stride = COMPARE_BLOCKS * COMPARE_THREADS * VEC_WORDS
        mismatch = cutlass.Boolean(False)
        for i in cutlass.range_constexpr(STATE_WORDS // (COMPARE_BLOCKS * COMPARE_THREADS * VEC_WORDS)):
            word = offset + i * stride
            outgoing = ld_global_v4((state.iterator + word).toint(), cutlass.Int32)
            incoming = ld_global_v4((state.iterator + word + STATE_WORDS).toint(), cutlass.Int32)
            for col in cutlass.range_constexpr(VEC_WORDS):
                a = outgoing[col]
                b = incoming[col]
                nonfinite = (a & cutlass.Int32(0x7F800000)) == cutlass.Int32(0x7F800000)
                mismatch = mismatch | (a != b) | nonfinite
        any_mismatch = cutlass.Boolean(nvvm.vote_sync(0xFFFFFFFF, mismatch, "any"))
        if any_mismatch and thread % 32 == 0:
            nvvm.atomicrmw("or", counts.iterator + RETRY_WORD, cutlass.Int32(1), mem_order="relaxed", syncscope="gpu")


@cute.jit
def check_boundary_carry(state, counts, stream):
    compare_boundary_carry(state, counts).launch(
        grid=(COMPARE_BLOCKS, 1, 1),
        block=(COMPARE_THREADS, 1, 1),
        stream=stream,
        use_pdl=USE_PDL,
    )
