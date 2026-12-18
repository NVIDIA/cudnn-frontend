# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
#
# Adapted from flashinfer/fused_moe/batch_invariant/blocks/swap_w4a16.py (578472bf4378).
"""MXFP4-weight, BF16-activation grouped GEMM for the batch-invariant MoE.

A TMA stage holds packed E2M1 codes, one UE8M0 scale per 32 weights and the BF16 token tile.
Two transform warpgroups alternate K steps. Each thread decodes one weight row directly into
tensor memory. The MMA warp traverses K in the same 16-element steps as the BF16 MoE on
the decoded weights. Both the output width and K must be multiples of 128.

The MMA waits for both the TMA and transform stages. All shared code and scale loads feed
TMEM stores that complete before the transform signals the MMA. Only the MMA releases the
raw and decoded stages, after consuming both operands. Each epilogue warp waits for its
TMEM loads and consumes every accumulator word before releasing the accumulator stage.
"""

from __future__ import annotations

import dataclasses
from typing import Any

import torch
import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils.blackwell_helpers as sm100_utils
from cutlass import Int32, Uint32
from cutlass._mlir.dialects import llvm
from cutlass.base_dsl.version_info import CUDA_VERSION
from cutlass.cutlass_dsl import dsl_user_op
from cutlass.cute.nvgpu import cpasync, tcgen05
from cutlass.pipeline import pipeline_init_arrive, pipeline_init_wait

from cudnn._cutlass_compat import OperandMajorMode, SmemAllocator, TmemAllocator
from cudnn.frost.tile_dsl.barrier import named_barrier_sync_unaligned
from cudnn.frost.tile_dsl.consume import release_zero
from cudnn.gemm.batch_invariant._quantized.operands import ACC_DTYPE, BAR_TMEM_ALLOC
from cudnn.gemm.batch_invariant._quantized.widen import tcgen05_fence_after_thread_sync, tcgen05_fence_before_thread_sync
from cudnn.moe.batch_invariant import _compile as jit, pdl
from cudnn.moe.batch_invariant._gemm.generator import RASTERS, Knobs
from cudnn.moe.batch_invariant.spec_w4a16 import K_ALIGN, MX_BLOCK, W4A16_TOKEN_TILES, W4A16_WEIGHT_TILE

from .epilogue import BAR_EPI_JOIN, GroupedEpilogueBlock
from .scheduler import MAX_E, GroupScheduler, build_group_tables
from .swap import (
    SwappedGroupedGemm,
    epi_warpgroups,
    plan_knobs_of,
    swapped_epilogue_loop,
)

# Older toolkits widen through FP16 and FP32. Both conversions are exact for E2M1.
_HAS_DIRECT_FP4_TO_BF16_CVT = (CUDA_VERSION.major, CUDA_VERSION.minor) >= (13, 2)

TRANSFORM_GROUPS = 2
TRANSFORM_WARPS = 4 * TRANSFORM_GROUPS
#: Columns per ``tcgen05.st`` (a 32-bit column a bf16 pair): 32 columns = two MX blocks, stored as soon as they are decoded
#: (a whole 64-column k-tile at once needs 64 live registers: more than the four-epilogue-warpgroup records leave).
TMEM_ST_COLS = 32
ST_BLOCKS = 2 * TMEM_ST_COLS // MX_BLOCK
#: The decoded operand ring in TMEM (one stage per transform group plus one: the MMA reads one while the groups fill the
#: others; ``tile_k / 2`` columns a stage) and the cap of the raw ring (packed codes, scale words, token box), which takes
#: the shared memory.
W4A16_T_STAGES = TRANSFORM_GROUPS + 1
W4A16_RAW_STAGES_MAX = 16
# Estimated throughput per row of the 128-token tile relative to the 64-token tile.
WIDE_TILE_SPEEDUP = 1.25


def default_token_tile(rows: int) -> int:
    """The dispatcher's token tile for ``rows`` mean routed rows per expert (a placement): the narrowest of 8 / 16 / 32 /
    64 holding them; above 64 rows, 64 or 128 by the padded rows of an expert's tiles over the tile's relative throughput
    (``WIDE_TILE_SPEEDUP``)."""
    if rows <= 64:
        return next(t for t in (8, 16, 32, 64) if t >= rows)
    cost = {
        64: -(-rows // 64) * 64,
        128: -(-rows // 128) * 128 / WIDE_TILE_SPEEDUP,
    }
    return 128 if cost[128] <= cost[64] else 64


TMEM_COLS = 512
# Gated outputs per thread sharing a liveness check.
W4A16_EPI_ILP = 8
#: The long k-step (256 elements: 16 KB of codes per stage instead of 8) for the token tiles up to this width, where the
#: body streams the weights (the decode-bound loads); K must be a multiple of 256. A placement of the same fold (the
#: lowering's inner radix).
K256_MAX_TOKEN_TILE = 64
#: Shared memory kept beside the raw ring: the stage barriers, the TMEM holding word and alignment slack (the group tables
#: are the plan's ``table_bytes``).
RAW_RING_RESERVE = 4096


def is_w4a16_record(knobs: Knobs) -> bool:
    """A record the W4A16 swapped body takes: the bf16 swapped record's form at the 128-row weight tile and one of
    ``W4A16_TOKEN_TILES``, at the format's default stage (``k_block`` 0: the k-step is the ``k256`` flag, which the kernel
    name carries, so a ``k_block`` would compile differently under the same name)."""
    return (
        knobs.swap_ab
        and knobs.tile_m == W4A16_WEIGHT_TILE
        and knobs.tile_n in W4A16_TOKEN_TILES
        and knobs.raster_along in RASTERS
        and knobs.cluster_shape_mn == (1, 1)
        and not knobs.use_2cta_instrs
        and knobs.swizzle_size == 1
        and knobs.cluster_k == 1
        and not knobs.cta_chunks
        and not knobs.gather_a
        and knobs.use_tma_store
        and knobs.k_block == 0
    )


@dsl_user_op
def mxfp4x32_to_bf16(w0, w1, w2, w3, s, *, loc=None, ip=None):
    """One 32-element MXFP4 block -- 16 bytes as four words, the low nibble of a byte the even element -- and its UE8M0
    byte ``s`` -> 16 words of bf16 pairs, ``bf16(e2m1) * 2^(s - 127)`` by one ``mul.rn``: exact for ``s <= 252`` (``s = 0``
    is ``2^-127``, a bf16 subnormal), the largest codes at 253 / 254 round to +-inf, ``s = 255`` is NaN (the MX encoding)."""
    lines = [
        "{",
        ".reg .b8 q<16>;",
        ".reg .b32 t, sc;",
        ".reg .pred p0, p1;",
    ]
    if not _HAS_DIRECT_FP4_TO_BF16_CVT:
        lines.append(".reg .b32 h; .reg .b16 lo, hi; .reg .f32 fa, fb;")
    for w in range(4):
        lines.append(f"mov.b32 {{q{4 * w}, q{4 * w + 1}, q{4 * w + 2}, q{4 * w + 3}}}, ${16 + w};")
    lines += [
        "shl.b32 t, $20, 7;",
        "setp.eq.u32 p0, $20, 0;",
        "selp.b32 t, 64, t, p0;",
        "setp.eq.u32 p1, $20, 255;",
        "selp.b32 t, 32704, t, p1;",
        "prmt.b32 sc, t, t, 0x1010;",
    ]
    for i in range(16):
        if _HAS_DIRECT_FP4_TO_BF16_CVT:
            lines.append(f"cvt.rn.bf16x2.e2m1x2 ${i}, q{i};")
        else:
            # e2m1 -> f16 is exact and f16 -> f32 -> bf16 is exact for e2m1 values
            lines.append(f"cvt.rn.f16x2.e2m1x2 h, q{i}; mov.b32 {{lo, hi}}, h; cvt.f32.f16 fa, lo; cvt.f32.f16 fb, hi;cvt.rn.bf16x2.f32 ${i}, fb, fa;")
        lines.append(f"mul.rn.bf16x2 ${i}, ${i}, sc;")
    lines.append("}")
    result = llvm.inline_asm(
        llvm.StructType.get_literal([Uint32.mlir_type] * 16),
        [Uint32(v).ir_value(loc=loc, ip=ip) for v in (w0, w1, w2, w3, s)],
        "\n".join(lines),
        ",".join(["=r"] * 16 + ["r"] * 5),
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(Uint32(llvm.extractvalue(Uint32.mlir_type, result, [i], loc=loc, ip=ip)) for i in range(16))


@cute.jit
def w4a16_producer_loop(
    st,
    k_tile_cnt: Int32,
    tile_sched,
    tma_producer,
    tma_atom_raw: cute.CopyAtom,
    tma_atom_tok: cute.CopyAtom,
    tRgR: cute.Tensor,
    tRsR: cute.Tensor,
    mTok_nkl: cute.Tensor,
    sTok: cute.Tensor,
    thr_mma,
    b_cta_coord,
    b_cta_layout,
    tma_atom_sf: cute.CopyAtom,
    tSgS: cute.Tensor,
    tSsS: cute.Tensor,
    n_stages: cutlass.Constexpr,
):
    """The swapped body's TMA producer (:func:`.swap.swap_tma_producer_loop`) with the packed weight bytes in place of the
    bf16 weight tile: per k-tile the raw weight box, its scale words and the token box on one stage barrier; the first
    stages' weight boxes are issued before their token boxes (the kernel waits for the predecessor grid at entry, for the
    group tables, so no load overlaps the predecessor's tail)."""
    work_tile = tile_sched.initial_work_tile_info()
    n_pre = cutlass.min(Int32(n_stages), k_tile_cnt)
    if not work_tile.is_valid_tile:
        n_pre = Int32(0)
    tRgR_slice = tRgR[(None, work_tile.n_tile, None, work_tile.e)]
    tSgS_slice = tSgS[(None, work_tile.n_tile, None, work_tile.e)]
    real_tok = cute.domain_offset((work_tile.row0, 0, 0), mTok_nkl)
    gTok = cute.local_tile(real_tok, cute.slice_(st.mma_tiler, (0, None, None)), (None, None, None))
    tCgTok = thr_mma.partition_B(gTok)
    tTsTok, tTgTok = cpasync.tma_partition(
        tma_atom_tok,
        b_cta_coord,
        b_cta_layout,
        cute.group_modes(sTok, 0, 3),
        cute.group_modes(tCgTok, 0, 3),
    )
    tTgTok_slice = tTgTok[(None, 0, None, 0)]
    tma_producer.reset()
    tok_producer = tma_producer.clone()
    for _k_tile in cutlass.range(0, n_pre, 1, unroll=1):
        handle = tma_producer.acquire_and_advance()
        cute.copy(
            tma_atom_raw,
            tRgR_slice[(None, handle.count)],
            tRsR[(None, handle.index)],
            tma_bar_ptr=handle.barrier,
        )
        cute.copy(
            tma_atom_sf,
            tSgS_slice[(None, handle.count)],
            tSsS[(None, handle.index)],
            tma_bar_ptr=handle.barrier,
        )
    cute.arch.griddepcontrol_wait()
    for _k_tile in cutlass.range(0, n_pre, 1, unroll=1):
        handle = tok_producer.current_handle()
        cute.copy(
            tma_atom_tok,
            tTgTok_slice[(None, handle.count)],
            tTsTok[(None, handle.index)],
            tma_bar_ptr=handle.barrier,
        )
        tok_producer.advance()
    k_start = n_pre
    while work_tile.is_valid_tile:
        tRgR_slice = tRgR[(None, work_tile.n_tile, None, work_tile.e)]
        tSgS_slice = tSgS[(None, work_tile.n_tile, None, work_tile.e)]
        real_tok = cute.domain_offset((work_tile.row0, 0, 0), mTok_nkl)
        gTok = cute.local_tile(real_tok, cute.slice_(st.mma_tiler, (0, None, None)), (None, None, None))
        tCgTok = thr_mma.partition_B(gTok)
        tTsTok, tTgTok = cpasync.tma_partition(
            tma_atom_tok,
            b_cta_coord,
            b_cta_layout,
            cute.group_modes(sTok, 0, 3),
            cute.group_modes(tCgTok, 0, 3),
        )
        tTgTok_slice = tTgTok[(None, 0, None, 0)]
        peek_empty = cutlass.Boolean(1)
        if k_start < k_tile_cnt:
            peek_empty = tma_producer.try_acquire()
        for _k_tile in cutlass.range(k_start, k_tile_cnt, 1, unroll=1):
            handle = tma_producer.acquire_and_advance(peek_empty)
            cute.copy(
                tma_atom_raw,
                tRgR_slice[(None, handle.count)],
                tRsR[(None, handle.index)],
                tma_bar_ptr=handle.barrier,
            )
            cute.copy(
                tma_atom_sf,
                tSgS_slice[(None, handle.count)],
                tSsS[(None, handle.index)],
                tma_bar_ptr=handle.barrier,
            )
            cute.copy(
                tma_atom_tok,
                tTgTok_slice[(None, handle.count)],
                tTsTok[(None, handle.index)],
                tma_bar_ptr=handle.barrier,
            )
            peek_empty = cutlass.Boolean(1)
            if handle.count + 1 < k_tile_cnt:
                peek_empty = tma_producer.try_acquire()
        tma_producer.reset()
        k_start = Int32(0)
        tile_sched.advance_to_next_work()
        work_tile = tile_sched.get_current_work()
    pdl.trigger_late()
    tma_producer.tail()


@cute.jit
def w4a16_transform_loop(
    k_tile_cnt: Int32,
    tile_sched,
    ab_pipeline,
    t_pipeline,
    num_stages: cutlass.Constexpr,
    num_t_stages: cutlass.Constexpr,
    sRaw: cute.Tensor,
    sA: cute.Tensor,
    sSF: cute.Tensor,
    row: Int32,
    group: Int32,
    tile_k: cutlass.Constexpr,
):
    """The transform warpgroups: thread ``row`` of group ``group`` decodes weight row ``row`` of the k-steps whose index is
    ``group`` modulo ``TRANSFORM_GROUPS``, k-tiles ascending, the TMA ring's stages in its order (waits on the TMA's full
    barrier, never releases it: the MMA's commit does, after it read the token box) into the TMEM A stage of the transform
    ring. Each thread uses its row of TMEM, storing two MX blocks at a time."""
    ab_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, num_stages)
    t_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, num_t_stages)
    nblk = tile_k // MX_BLOCK
    raw8 = cute.make_rmem_tensor(cute.make_layout(16 * ST_BLOCKS), cutlass.Uint8)
    raw = cute.recast_tensor(raw8, Uint32)
    atom = cute.make_copy_atom(tcgen05.St32x32bOp(tcgen05.Repetition(TMEM_ST_COLS)), cutlass.BFloat16)
    r2t = tcgen05.make_tmem_copy(atom, sA[(None, None, None, 0)])
    thr_r2t = r2t.get_slice(row)
    tDtA = thr_r2t.partition_D(sA)  # (CPY, 1, 1, column group, stage)
    # the row's decoded k-tile: register order = K order (the column groups the last mode)
    rA = cute.make_rmem_tensor(thr_r2t.partition_S(sA[(None, None, None, 0)]).shape, cutlass.BFloat16)
    rA32 = cute.recast_tensor(rA, Uint32)
    step = Int32(0)
    work_tile = tile_sched.initial_work_tile_info()
    while work_tile.is_valid_tile:
        for _k_tile in cutlass.range(0, k_tile_cnt, 1, unroll=1):
            if step % TRANSFORM_GROUPS == group:
                ab_pipeline.consumer_wait(ab_state)
                t_pipeline.producer_acquire(t_state)
                stage = ab_state.index  # the raw ring's stage
                ts = t_state.index  # the decoded ring's stage
                tcgen05_fence_after_thread_sync()  # the MMA's reads of the stage are complete
                # the row's four scale bytes of the k-tile, staged with its codes (a row past the weight's end reads the
                # TMA's zero fill: zero codes, never stored)
                row_bytes = sRaw[(row, None, stage)]
                # the row's scale words of the k-tile (four UE8M0 bytes each, block j: byte j % 4 of word j // 4)
                wds = [Uint32(sSF[(row, i, stage)]) for i in range(nblk // 4)]
                for j in cutlass.range_constexpr(nblk):
                    jj = j % ST_BLOCKS  # the block's place in its column group
                    if cutlass.const_expr(jj == 0):
                        # the column group's blocks: 16-byte chunks of the swizzled row (read as bytes: the swizzle is
                        # in bytes); a row past the weight's end reads the TMA's zero fill (zero codes, never stored)
                        for b in cutlass.range_constexpr(ST_BLOCKS):
                            cute.autovec_copy(
                                cute.logical_divide(row_bytes, cute.make_layout(16))[(None, j + b)],
                                cute.logical_divide(raw8, cute.make_layout(16))[(None, b)],
                            )
                    o = mxfp4x32_to_bf16(
                        raw[4 * jj],
                        raw[4 * jj + 1],
                        raw[4 * jj + 2],
                        raw[4 * jj + 3],
                        (wds[j // 4] >> Uint32(8 * (j % 4))) & Uint32(0xFF),
                    )
                    for w in cutlass.range_constexpr(16):
                        rA32[16 * j + w] = o[w]
                    if cutlass.const_expr(jj == ST_BLOCKS - 1):
                        # column group h (K elements 2 TMEM_ST_COLS h ..), stored as soon as its blocks are decoded
                        h = j // ST_BLOCKS
                        cute.copy(
                            r2t,
                            rA[(None, None, None, h)],
                            tDtA[(None, None, None, h, ts)],
                        )
                # the TMEM stores complete (tcgen05.wait::st) and are ordered before the arrival
                cute.arch.fence_view_async_tmem_store()
                tcgen05_fence_before_thread_sync()
                t_pipeline.producer_commit(t_state)
            ab_state.advance()
            t_state.advance()
            step = step + 1
        tile_sched.advance_to_next_work()
        work_tile = tile_sched.get_current_work()
    t_pipeline.producer_tail(t_state)


@cute.jit
def w4a16_mma_loop(
    lowering,
    num_acc_stage: cutlass.Constexpr,
    num_t_stages: cutlass.Constexpr,
    k_tile_cnt: Int32,
    tile_sched,
    tiled_mma: cute.TiledMma,
    ab_consumer,
    t_pipeline,
    acc_pipeline,
    tCrA: cute.Tensor,
    tCrB: cute.Tensor,
    tCtAcc_base: cute.Tensor,
):
    """Fold K in ascending order, with the accumulator reset on the first step of each tile."""
    acc_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, num_acc_stage)
    t_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, num_t_stages)
    work_tile = tile_sched.initial_work_tile_info()
    while work_tile.is_valid_tile:
        tCtAcc = tCtAcc_base[(None, None, None, acc_state.index)]
        ab_consumer.reset()
        peek_full = ab_consumer.try_wait()
        acc_pipeline.producer_acquire(acc_state)
        for k_tile in range(k_tile_cnt):
            handle = ab_consumer.wait_and_advance(peek_full)
            t_pipeline.consumer_wait(t_state)
            tcgen05_fence_after_thread_sync()  # the transform's TMEM stores of the stage are complete
            for j in cutlass.range_constexpr(lowering.inner):
                tiled_mma.set(tcgen05.Field.ACCUMULATE, lowering.accumulate(k_tile, j))
                cute.gemm(
                    tiled_mma,
                    tCtAcc,
                    tCrA[(None, None, j, t_state.index)],  # the decoded weights: the TMEM ring
                    tCrB[(None, None, j, handle.index)],  # the token box: the raw ring
                    tCtAcc,
                )
            handle.release()
            t_pipeline.consumer_release(t_state)
            t_state.advance()
            peek_full = cutlass.Boolean(1)
            if handle.count + 1 < k_tile_cnt:
                peek_full = ab_consumer.try_wait()
        acc_pipeline.producer_commit(acc_state)
        acc_state.advance()
        tile_sched.advance_to_next_work()
        work_tile = tile_sched.get_current_work()
    acc_pipeline.producer_tail(acc_state)


class SwappedW4A16GroupedGemm(SwappedGroupedGemm):
    """``out[p, n] = chain(sum_k rows[p, k] deq(w)[n, k, e(p)])``: the bf16 swapped body (the chain is a bf16 class's chain)
    with the weight operand decoded from MXFP4 into TMEM in the kernel. Warp roles: the epilogue warpgroup(s), the MMA warp,
    the TMA warp, then the transform warpgroups."""

    def __init__(self, knobs: Knobs, chain: GroupedEpilogueBlock, k256: bool = False):
        super().__init__(knobs, chain)
        assert self.in_fmt == "bf16" and not self.operands.block_scaled, self.in_fmt
        if k256 and knobs.tile_n > K256_MAX_TOKEN_TILE:
            raise ValueError(f"W4A16 K=256 stages require token tiles of at most {K256_MAX_TOKEN_TILE}, got {knobs.tile_n}")
        self.k256 = k256
        self.transform_warp0 = self.tma_warp + 1
        self.threads = 32 * (self.transform_warp0 + TRANSFORM_WARPS)
        # Each epilogue warpgroup handles at most 32 token columns in one TMEM load.
        self.epi_cols = self.token_tile // self.epi_wgs
        assert self.epi_wgs * self.epi_cols == self.token_tile and self.epi_cols <= 32

    def takes_record(self, knobs: Knobs) -> bool:
        return is_w4a16_record(knobs)

    @cute.jit
    def __call__(
        self,
        rows: cute.Tensor,
        w4: cute.Tensor,
        sft: cute.Tensor,
        out: cute.Tensor,
        counts: cute.Tensor,
        max_active_clusters: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        """``rows (R, K, 1)`` bf16 the dense permuted rows, ``w4 (N, K / 2, E)`` uint8 the packed e2m1 weights, ``sft (N, K /
        128, E)`` int32 their UE8M0 scales k-tile-major: word ``(n, t, e)`` holds row ``n``'s four scale bytes of elements
        ``128 t .. 128 t + 127`` (byte ``j`` the block ``4 t + j``), rows contiguous."""
        assert not self.chain.operands
        ops = self.operands
        N = sft.shape[0]
        E = sft.shape[2]
        K = rows.shape[1]
        # the bf16 view of the weights sizes the plan (its dtype and K-major mode); never read
        w_view = cute.make_tensor(
            cute.recast_ptr(w4.iterator, dtype=cutlass.BFloat16),
            cute.make_layout((N, K, E), stride=(K, 1, N * K)),
        )
        body = "swapped_k256" if self.k256 else "swapped"
        st = ops.plan(plan_knobs_of(self.knobs), w_view, rows, ops.table_bytes, body)
        block = ops.mainloop(body)
        tile_k = st.cta_tile_shape_mnk[2]
        assert tile_k == block.k_block == (2 * K_ALIGN if self.k256 else K_ALIGN)
        assert st.cta_tile_shape_mnk[:2] == (self.weight_tile, self.token_tile)
        # The accumulator shares TMEM with three stages of decoded BF16 pairs.
        st.num_acc_stage = min(st.num_acc_stage, (TMEM_COLS - W4A16_T_STAGES * tile_k // 2) // self.token_tile)
        assert st.num_acc_stage >= 1, (self.knobs, "TMEM columns")
        self.st = st
        self.lowering = block.lowering()
        self.sf_words = tile_k // K_ALIGN
        tkb = tile_k // 2
        # the code box: (128 rows, tile_k / 2 bytes) in the 64-byte swizzle (16-byte chunks XOR the row's bits 1-2; the
        # 128-byte swizzle for the 128-byte rows of k256): a transform thread reads its row's chunks; row-major, eight
        # consecutive rows would hit two bank groups
        raw_sw = cute.make_swizzle(3 if tkb == 128 else 2, 4, 3)
        raw_one = cute.make_composed_layout(raw_sw, 0, cute.make_layout((W4A16_WEIGHT_TILE, tkb), stride=(tkb, 1)))
        atom_raw, tensor_raw = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(),
            w4,
            raw_one,
            (W4A16_WEIGHT_TILE, tkb),
        )
        b_one = cute.select(
            st.b_smem_layout_staged,
            mode=list(range(cute.rank(st.b_smem_layout_staged) - 1)),
        )
        b_op = sm100_utils.cluster_shape_to_tma_atom_B(st.cluster_shape_mn, st.tiled_mma.thr_id)
        atom_tok, tensor_tok = cute.nvgpu.make_tiled_tma_atom_B(
            b_op,
            rows,
            b_one,
            st.mma_tiler,
            st.tiled_mma,
            st.cluster_layout_vmnk.shape,
        )
        sw = self.sf_words
        atom_sf, tensor_sf = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(),
            sft,
            cute.make_layout((W4A16_WEIGHT_TILE, sw), stride=(1, W4A16_WEIGHT_TILE)),
            (W4A16_WEIGHT_TILE, sw),
        )
        self.num_tma_load_bytes = W4A16_WEIGHT_TILE * tkb + 4 * W4A16_WEIGHT_TILE * sw + cute.size_in_bytes(st.b_dtype, b_one)
        # the plan's instruction with the A operand read from TMEM (the same kind::f16 shape, B from shared memory)
        tiled_mma = sm100_utils.make_trivial_tiled_mma(
            st.a_dtype,
            st.b_dtype,
            OperandMajorMode.K,
            OperandMajorMode.K,
            ACC_DTYPE,
            tcgen05.CtaGroup.ONE,
            st.mma_tiler[:2],
            tcgen05.OperandSource.TMEM,
        )
        self.num_raw_stage = min(
            W4A16_RAW_STAGES_MAX,
            (st.smem_capacity - ops.table_bytes - RAW_RING_RESERVE) // self.num_tma_load_bytes,
        )
        assert self.num_raw_stage >= 2, (
            self.knobs,
            "the raw ring does not fit the shared memory",
        )
        b_staged = sm100_utils.make_smem_layout_b(st.tiled_mma, st.mma_tiler, st.b_dtype, self.num_raw_stage)
        raw_staged = cute.make_composed_layout(
            raw_sw,
            0,
            cute.make_layout(
                (W4A16_WEIGHT_TILE, tkb, self.num_raw_stage),
                stride=(tkb, 1, W4A16_WEIGHT_TILE * tkb),
            ),
        )
        self.kernel_w4(
            tiled_mma,
            atom_raw,
            tensor_raw,
            atom_tok,
            tensor_tok,
            atom_sf,
            tensor_sf,
            out,
            counts,
            st.cluster_layout_vmnk,
            b_staged,
            raw_staged,
            st.epi_tile,
            Int32(0),
        ).launch(
            grid=(1, 1, max_active_clusters),
            block=[self.threads, 1, 1],
            cluster=(1, 1, 1),
            stream=stream,
            use_pdl=True,
        )

    @cute.kernel
    def kernel_w4(
        self,
        tiled_mma: cute.TiledMma,
        tma_atom_raw: cute.CopyAtom,
        mRaw: cute.Tensor,
        tma_atom_tok: cute.CopyAtom,
        mTok_nkl: cute.Tensor,
        tma_atom_sf: cute.CopyAtom,
        mSFT: cute.Tensor,
        mOut: cute.Tensor,
        counts: cute.Tensor,
        cluster_layout_vmnk: cute.Layout,
        b_smem_layout_staged: cute.ComposedLayout,
        raw_smem_layout_staged: cute.ComposedLayout,
        epi_tile: cute.Tile,
        rz_arg: Int32,
    ):
        rz = release_zero(rz_arg)
        st = self.st
        tn, wt = self.token_tile, self.weight_tile
        mma_warp, tma_warp = self.mma_warp, self.tma_warp
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        if warp_idx == tma_warp:
            cpasync.prefetch_descriptor(tma_atom_raw)
            cpasync.prefetch_descriptor(tma_atom_tok)
            cpasync.prefetch_descriptor(tma_atom_sf)
        cta_rank_in_cluster = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
        block_in_cluster_coord_vmnk = cluster_layout_vmnk.get_flat_coord(cta_rank_in_cluster)
        tidx, _, _ = cute.arch.thread_idx()
        E = counts.shape[0]
        N = mSFT.shape[0]
        Tk = mOut.shape[0]

        smem = SmemAllocator()

        @cute.struct
        class SharedStorage:
            ab_full_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_raw_stage * 2]
            t_full_mbar_ptr: cute.struct.MemRange[cutlass.Int64, W4A16_T_STAGES * 2]
            acc_full_mbar_ptr: cute.struct.MemRange[cutlass.Int64, st.num_acc_stage * 2]
            tmem_dealloc_mbar: cutlass.Int64
            tmem_holding_buf: cutlass.Int32
            group_off: cute.struct.MemRange[cutlass.Int32, MAX_E + 1]
            group_pre: cute.struct.MemRange[cutlass.Int32, MAX_E + 1]

        storage = smem.allocate(SharedStorage)
        ab_pipeline = pipeline.PipelineTmaUmma.create(
            barrier_storage=storage.ab_full_mbar_ptr.data_ptr(),
            num_stages=self.num_raw_stage,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Warp),
            tx_count=self.num_tma_load_bytes,
            cta_layout_vmnk=cluster_layout_vmnk,
            enable_multicast_signaling=True,
            defer_sync=True,
        )
        ab_producer, ab_consumer = ab_pipeline.make_participants()
        t_pipeline = pipeline.PipelineAsyncUmma.create(
            barrier_storage=storage.t_full_mbar_ptr.data_ptr(),
            num_stages=W4A16_T_STAGES,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, W4A16_WEIGHT_TILE),  # one warpgroup decodes a stage
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            cta_layout_vmnk=cluster_layout_vmnk,
            defer_sync=True,
        )
        acc_pipeline = pipeline.PipelineUmmaAsync.create(
            barrier_storage=storage.acc_full_mbar_ptr.data_ptr(),
            num_stages=st.num_acc_stage,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, len(self.epilogue_warps)),
            cta_layout_vmnk=cluster_layout_vmnk,
            defer_sync=True,
        )
        # the epilogue warps, the MMA warp and the transform warps retrieve the TMEM base
        tmem_alloc_barrier = pipeline.NamedBarrier(
            barrier_id=BAR_TMEM_ALLOC,
            num_threads=32 * (len(self.epilogue_warps) + 1 + TRANSFORM_WARPS),
        )
        tmem = TmemAllocator(
            storage.tmem_holding_buf.ptr,
            barrier_for_retrieve=tmem_alloc_barrier,
            allocator_warp_id=self.epilogue_warps[0],
            is_two_cta=False,
            two_cta_tmem_dealloc_mbar_ptr=storage.tmem_dealloc_mbar.ptr,
        )
        s_off = storage.group_off.get_tensor(cute.make_layout((MAX_E + 1,)))
        s_pre = storage.group_pre.get_tensor(cute.make_layout((MAX_E + 1,)))
        cute.arch.griddepcontrol_wait()
        pdl.trigger_early()
        if warp_idx == self.epilogue_warps[0]:
            build_group_tables(counts, E, tn, s_off, s_pre)
        pipeline_init_arrive(cluster_shape_mn=(1, 1), is_relaxed=True)

        sTok = smem.allocate_tensor(
            element_type=st.b_dtype,
            layout=b_smem_layout_staged.outer,
            byte_alignment=128,
            swizzle=b_smem_layout_staged.inner,
        )
        sRaw = smem.allocate_tensor(
            element_type=cutlass.Uint8,
            layout=raw_smem_layout_staged.outer,
            byte_alignment=1024,
            swizzle=raw_smem_layout_staged.inner,
        )
        sw = self.sf_words
        sSF = smem.allocate_tensor(
            element_type=Int32,
            layout=cute.make_layout(
                (W4A16_WEIGHT_TILE, sw, self.num_raw_stage),
                stride=(1, W4A16_WEIGHT_TILE, W4A16_WEIGHT_TILE * sw),
            ),
            byte_alignment=128,
        )
        gSF = cute.local_tile(mSFT, (wt, sw), (None, None, None))  # (wt, sw, RestN, K / tile_k, E)
        tSsS, tSgS = cpasync.tma_partition(
            tma_atom_sf,
            0,
            cute.make_layout(1),
            cute.group_modes(sSF, 0, 2),
            cute.group_modes(gSF, 0, 2),
        )
        tile_k = st.cta_tile_shape_mnk[2]
        gRaw = cute.local_tile(mRaw, (wt, tile_k // 2), (None, None, None))  # (wt, tile_k / 2, RestN, RestK, E)
        k_tile_cnt = cute.size(gRaw, mode=[3])
        tRsR, tRgR = cpasync.tma_partition(
            tma_atom_raw,
            0,
            cute.make_layout(1),
            cute.group_modes(sRaw, 0, 2),
            cute.group_modes(gRaw, 0, 2),
        )
        thr_mma = tiled_mma.get_slice(0)
        b_cta_layout = cute.make_layout(cute.slice_(cluster_layout_vmnk, (0, None, 0, 0)).shape)
        tCrTok = tiled_mma.make_fragment_B(sTok)
        acc_shape = tiled_mma.partition_shape_C(st.mma_tiler[:2])
        tCtAcc_fake = tiled_mma.make_fragment_C(cute.append(acc_shape, st.num_acc_stage))
        # the TMEM columns: the accumulator stages, then the decoded A stages (bf16 pairs: tile_k / 2 columns each). The A
        # fragment is made from its shape (a TMEM operand), not from a shared-memory layout.
        tCtA_fake = thr_mma.make_fragment_A(tiled_mma.partition_shape_A((W4A16_WEIGHT_TILE, tile_k, W4A16_T_STAGES)))
        acc_cols = tcgen05.find_tmem_tensor_col_offset(tCtAcc_fake)
        a_cols = tcgen05.find_tmem_tensor_col_offset(tCtA_fake)
        tmem_cols = max(32, 1 << (acc_cols + a_cols - 1).bit_length())
        assert tmem_cols <= TMEM_COLS, (acc_cols, a_cols, "TMEM columns")
        pipeline_init_wait(cluster_shape_mn=(1, 1))
        cute.arch.barrier()  # the group tables are complete

        raster_m = self.knobs.raster_along == "m"
        if warp_idx == tma_warp:
            tile_sched = GroupScheduler.create(s_off, s_pre, counts, E, N, tn, wt, 1, raster_m, 0, 0)
            w4a16_producer_loop(
                st,
                k_tile_cnt,
                tile_sched,
                ab_producer,
                tma_atom_raw,
                tma_atom_tok,
                tRgR,
                tRsR,
                mTok_nkl,
                sTok,
                thr_mma,
                block_in_cluster_coord_vmnk[1],
                b_cta_layout,
                tma_atom_sf,
                tSgS,
                tSsS,
                self.num_raw_stage,
            )
        if warp_idx >= self.transform_warp0:
            tile_sched = GroupScheduler.create(s_off, s_pre, counts, E, N, tn, wt, 1, raster_m, 0, 0)
            named_barrier_sync_unaligned(BAR_TMEM_ALLOC, tmem_alloc_barrier.num_threads)
            tmem_ptr = tmem.retrieve_ptr(ACC_DTYPE)
            a_dst = cute.make_tensor(
                cute.recast_ptr(tmem_ptr + acc_cols, dtype=cutlass.BFloat16),
                tCtA_fake.layout,
            )
            w4a16_transform_loop(
                k_tile_cnt,
                tile_sched,
                ab_pipeline,
                t_pipeline,
                self.num_raw_stage,
                W4A16_T_STAGES,
                sRaw,
                a_dst,
                sSF,
                # The four warps address disjoint 32-row quadrants of TMEM.
                (warp_idx % 4) * 32 + cute.arch.lane_idx(),
                (warp_idx - self.transform_warp0) // 4,
                tile_k,
            )
        if warp_idx == mma_warp:
            named_barrier_sync_unaligned(BAR_TMEM_ALLOC, tmem_alloc_barrier.num_threads)
            tmem_ptr = tmem.retrieve_ptr(ACC_DTYPE)
            tCtAcc_base = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)
            tCrA_mma = cute.make_tensor(
                cute.recast_ptr(tmem_ptr + acc_cols, dtype=cutlass.BFloat16),
                tCtA_fake.layout,
            )
            tile_sched = GroupScheduler.create(s_off, s_pre, counts, E, N, tn, wt, 1, raster_m, 0, 0)
            w4a16_mma_loop(
                self.lowering,
                st.num_acc_stage,
                W4A16_T_STAGES,
                k_tile_cnt,
                tile_sched,
                tiled_mma,
                ab_consumer,
                t_pipeline,
                acc_pipeline,
                tCrA_mma,
                tCrTok,
                tCtAcc_base,
            )
        if warp_idx < len(self.epilogue_warps):
            tmem.allocate(tmem_cols)
            named_barrier_sync_unaligned(BAR_TMEM_ALLOC, tmem_alloc_barrier.num_threads)
            tmem_ptr = tmem.retrieve_ptr(ACC_DTYPE)
            tCtAcc_base = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)
            tile_sched = GroupScheduler.create(s_off, s_pre, counts, E, N, tn, wt, 1, raster_m, 0, 0)
            cute.arch.griddepcontrol_wait()  # the output rows were the predecessor chain's reads (the entry wait already covers them)
            swapped_epilogue_loop(
                st,
                self.chain,
                tidx % 128,
                tile_sched,
                tCtAcc_base,
                thr_mma,
                mOut,
                Tk,
                N,
                (wt, self.epi_cols) if cutlass.const_expr(self.epi_wgs > 1) else epi_tile,
                acc_pipeline,
                subtile=tidx // 128 if cutlass.const_expr(self.epi_wgs > 1) else None,
                split_pairs=True,
                ilp=W4A16_EPI_ILP,
                rz=rz,
            )
            tmem.relinquish_alloc_permit()
            named_barrier_sync_unaligned(BAR_EPI_JOIN, 32 * len(self.epilogue_warps))
            tmem.free(tmem_ptr)

    kernel_w4.set_name_prefix("cudnn")


def w4a16_kernel_name(cfg: Knobs, chain: GroupedEpilogueBlock, k256: bool = False) -> str:
    knobs = dataclasses.replace(cfg, grid_clusters=0)
    e = epi_warpgroups(knobs.tile_n, chain)
    return jit.sanitize_symbol_name(
        f"swapped_w4a16_{chain.describe()}_{knobs.describe()}"
        + "_tmem"
        + ("_k256" if k256 else "")
        + ("" if _HAS_DIRECT_FP4_TO_BF16_CVT else "_cvtf16")
        + (f"_e{e}" if e > 1 else "")
    )


@jit.device_cache
def get_compiled_swapped_w4a16(cfg: Knobs, chain, k256: bool = False) -> Any:
    """Compile a shape-generic callable with signature kernel(rows3, w4, sft, out2, counts, grid)."""
    from .compile import GRID_PLACEHOLDER, _fakes, as_chain

    chain = as_chain(chain, "bf16")
    if not is_w4a16_record(cfg):
        raise ValueError(f"not a W4A16 record: {cfg}")
    f = _fakes(chain)
    sym_n = cute.sym_int(32, divisibility=8)
    sym_e = cute.sym_int(32)
    kmul = 2 if k256 else 1  # k256: K a multiple of 256
    sym_kt = cute.sym_int(32, divisibility=kmul)
    sym_kb = cute.sym_int(32, divisibility=kmul * K_ALIGN // 2)
    w4 = cute.runtime.make_fake_tensor(
        cutlass.Uint8,
        (sym_n, sym_kb, sym_e),
        (cute.sym_int64(divisibility=16), 1, cute.sym_int64(divisibility=16)),
        assumed_align=16,
    )
    sft = cute.runtime.make_fake_tensor(
        Int32,
        (sym_n, sym_kt, sym_e),
        (1, cute.sym_int64(divisibility=4), cute.sym_int64(divisibility=4)),
        assumed_align=16,
    )
    stream_fake = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    body = SwappedW4A16GroupedGemm(cfg, chain, k256)
    return jit.compile_cached(
        body,
        f["rows"],
        w4,
        sft,
        f["out"],
        f["counts"],
        GRID_PLACEHOLDER,
        stream_fake,
        cache_key="bi_moe_v1_" + w4a16_kernel_name(cfg, chain, k256),
        symbol="bi_moe",
        options=jit.compile_options(torch.cuda.current_device()),
    )
