# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""The combine push with combine dedup, as a role: one pushed row per (source token, this rank).

The producer (e.g. a dGLU with ``token_back_mode=None`` and ``combine_dedup``) leaves every grad_x row in its local
pool and writes one link word per pool row (``links``): ``(previous_pool_row + 1) | has_next``, ascending pool row,
0 for the first copy, bit 30 set when a later copy exists.

Each warp claims ``BATCH_ROWS`` (32) pool rows per atomic (route table and visit order of ``CombinePushRole``), one
row per lane: every lane reads its link word, and for a last copy its routing record and the linked rows below it.
The warp serves each last copy in waves: up to ``wave_copies`` copies share the warp's staging per wave (a single copy
moves its whole row in one wave); tokens with more than ``wave_copies`` copies batch their copies ``wave_copies`` at a
time per ``CHUNK_BYTES`` wave into FP32 accumulators (ascending pool row, one BF16 rounding), pushing each wave to
``pre_reduced[src_token, this rank]``. BF16 only.

SMEM layout: ``[ mbarriers: warps | route table | staging: warps x stage_bytes ]``.
"""
from __future__ import annotations

import cutlass
import cutlass.cute as cute
from cutlass.cutlass_dsl import Float32, Int32, Int64

from ...token_protocol import TokenSrcMetadata
from ....helpers.ptx_helpers import (
    cp_async_bulk_s2g,
    cvt_rn_bf16x2_f32x2,
    f32x2_pack,
    fma_rn_f32x2_bf16x2_unpacked,
    tma_load_1d,
)
from ....helpers.utils import ceil_div, round_up
from ....quant_def import CombineFormat
from .plan import PushRingPlan, route_table_words, row_layout
from .role import CombinePushRole
from .sync import PushSync


class CombinePushDedupRole(CombinePushRole):
    """``warps`` warps per CTA, each claiming 32 pool rows per atomic and staging ``stage_rows`` rows (0 = auto)."""

    BATCH_ROWS = 32
    CHUNK_BYTES = 2048
    ROUND_GROUP = 4
    WAVE_COPIES_MAX = 8
    STAGE_ROWS_AUTO_MAX = 2
    DEFAULT_WARPS_MAX = 28
    LINK_HAS_NEXT = 1 << 30
    LINK_ROW_MASK = (1 << 30) - 1

    @classmethod
    def _layout_offsets(cls, warps: int, stage_bytes: int, experts: int):
        tbl_off = round_up(8 * warps, 16)
        stage_off = round_up(tbl_off + 4 * route_table_words(experts), PushRingPlan.SPAN_ALIGN)
        return tbl_off, stage_off, stage_off + warps * stage_bytes

    @classmethod
    def default_warps(cls, row_bytes: int, span_bytes: int, experts: int) -> int:
        """Largest warp count <= ``DEFAULT_WARPS_MAX`` whose 1-row staging fits ``span_bytes``."""
        stage_bytes = round_up(int(row_bytes), PushRingPlan.SPAN_ALIGN)
        for warps in range(cls.DEFAULT_WARPS_MAX, 1, -1):
            if cls._layout_offsets(warps, stage_bytes, experts)[2] <= span_bytes:
                return warps
        raise ValueError(f"dedup combine push: 2 warps x {stage_bytes} B staging do not fit {span_bytes} B span")

    def __init__(self, hidden: int, num_topk: int, world: int, combine_format: str, *, warps: int, span_bytes: int,
                 experts: int, pad: int, stage_rows: int = 0, free_release: str = "launch_start",
                 extra_aux_words: int = 0) -> None:
        if int(pad) <= 0:
            raise ValueError(f"combine push: pad must be positive, got {pad}")
        self.hidden, self.num_topk, self.world = int(hidden), int(num_topk), int(world)
        if not 1 <= self.world <= 32:
            raise ValueError(f"dedup combine push requires world in [1, 32], got {self.world}")
        if not 1 <= self.num_topk <= 32:
            raise ValueError(f"dedup combine push keeps one copy row per lane; num_topk must be in [1, 32], got {self.num_topk}")
        self.fmt = CombineFormat.parse(str(combine_format))
        if self.fmt.is_quantized or self.fmt.act_dtype is not cutlass.BFloat16:
            raise ValueError("the dedup combine push supports BF16 rows only")
        self.data_bytes, self.scale_bytes, self.row_bytes = row_layout(self.hidden, self.fmt)
        self.chunk_bytes = min(self.CHUNK_BYTES, self.row_bytes)
        if self.row_bytes % 16 or self.chunk_bytes > 16 * 32 * self.ROUND_GROUP:
            raise ValueError("the dedup combine push needs rows of a multiple of 16 B and chunks of one reduce round")
        self.experts, self.pad = int(experts), int(pad)
        self.warps, self.span_bytes = int(warps), int(span_bytes)
        if not 2 <= self.warps <= 32:
            raise ValueError("combine push: needs 2..32 warps (route table, landing-free wait; 1024 threads)")
        stage_rows = int(stage_rows)
        if stage_rows == 0:
            chosen = None
            for cand in range(self.STAGE_ROWS_AUTO_MAX, 0, -1):
                sb = round_up(cand * self.row_bytes, PushRingPlan.SPAN_ALIGN)
                if self._layout_offsets(self.warps, sb, self.experts)[2] <= self.span_bytes:
                    chosen = cand
                    break
            if chosen is None:
                raise ValueError(
                    f"dedup combine push: {self.warps} warps x {self.row_bytes} B staging do not fit "
                    f"{self.span_bytes} B span"
                )
            stage_rows = chosen
        elif not 1 <= stage_rows <= 4:
            raise ValueError(f"stage_rows must be 0 (auto) or in [1, 4], got {stage_rows}")
        self.stage_rows = stage_rows
        self.stage_bytes = round_up(self.stage_rows * self.row_bytes, PushRingPlan.SPAN_ALIGN)
        self.wave_copies = min(self.WAVE_COPIES_MAX, self.stage_bytes // self.chunk_bytes)
        self.mbars_per_warp = 1
        self.mbar_off = 0
        self.tbl_off, self.stage_off, self.total = self._layout_offsets(self.warps, self.stage_bytes, self.experts)
        if self.total > self.span_bytes:
            raise ValueError(
                f"dedup combine push: {self.warps} warps x {self.stage_bytes} B staging need {self.total} B, "
                f"the span is {self.span_bytes} B"
            )
        self.sync = PushSync(self.world, free_release=free_release, extra_words=extra_aux_words)

    def describe(self) -> str:
        return (f"dedup combine push: {self.warps} warps, {self.stage_bytes} B staging per warp "
                f"(waves of up to {self.wave_copies} copies), {self.total} / {self.span_bytes} B SMEM, "
                f"landing free {self.sync.free_release}")

    @cute.jit
    def _reduce_wave_inplace(self, lane: Int32, stage, span: Int32, wave_bytes: Int32, count: Int32,
                             word_atom, vector_layout, one2, words: cute.Tensor, acc: cute.Tensor) -> None:
        """Reduce ``count`` copies (slots 0..count-1 in ascending pool row order) in ``wave_bytes`` into slot 0."""
        chunk_bytes: cutlass.Constexpr[int] = self.chunk_bytes
        wave_copies: cutlass.Constexpr[int] = self.wave_copies
        round_group: cutlass.Constexpr[int] = min(self.ROUND_GROUP, ceil_div(min(chunk_bytes, self.row_bytes) // 16, 32))
        round_base = Int32(0)
        while round_base < wave_bytes:
            current_vectors = cutlass.min(Int32(chunk_bytes), wave_bytes - round_base) // Int32(16)
            for group in cutlass.range_constexpr(round_group):
                for word in cutlass.range_constexpr(4):
                    acc[word, group] = Int64(0)
            for k in cutlass.range_constexpr(wave_copies):
                if Int32(k) < count:
                    for group in cutlass.range_constexpr(round_group):
                        vector_idx = Int32(group * 32) + lane
                        if vector_idx < current_vectors:
                            vector = cute.make_tensor(
                                cute.make_ptr(
                                    cutlass.Int32,
                                    stage + Int32(k) * span + round_base + vector_idx * Int32(16),
                                    cute.AddressSpace.smem,
                                    assumed_align=16,
                                ),
                                vector_layout,
                            )
                            cute.copy(word_atom, vector, words)
                            for word in cutlass.range_constexpr(4):
                                acc[word, group] = fma_rn_f32x2_bf16x2_unpacked(words[word], one2, acc[word, group])
            for group in cutlass.range_constexpr(round_group):
                vector_idx = Int32(group * 32) + lane
                if vector_idx < current_vectors:
                    vector0 = cute.make_tensor(
                        cute.make_ptr(
                            cutlass.Int32,
                            stage + round_base + vector_idx * Int32(16),
                            cute.AddressSpace.smem,
                            assumed_align=16,
                        ),
                        vector_layout,
                    )
                    for word in cutlass.range_constexpr(4):
                        words[word] = cvt_rn_bf16x2_f32x2(acc[word, group])
                    cute.copy(word_atom, words, vector0)
            round_base = round_base + Int32(chunk_bytes)
        cute.arch.fence_proxy("async.shared", space="cta")
        cute.arch.sync_warp()

    @cute.jit
    def _push_token(self, lane: Int32, copy_row: Int32, copy_count: Int32, dst: Int64, sequence: Int32, mbar, stage,
                    src_base) -> Int32:
        """Reduce ``copy_count`` copies (lane c holds ascending pool row c) in waves and push to ``dst``."""
        row_bytes: cutlass.Constexpr[int] = self.row_bytes
        chunk_bytes: cutlass.Constexpr[int] = self.chunk_bytes
        wave_copies: cutlass.Constexpr[int] = self.wave_copies
        round_group: cutlass.Constexpr[int] = min(self.ROUND_GROUP, ceil_div(min(chunk_bytes, row_bytes) // 16, 32))
        word_atom = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), cutlass.Int32, num_bits_per_copy=128)
        vector_layout = cute.make_layout((4,))
        one2 = f32x2_pack(Float32(1.0), Float32(1.0))
        words = cute.make_rmem_tensor((4,), cutlass.Int32)
        acc = cute.make_rmem_tensor((4, round_group), cutlass.Int64)
        stage_ptr = cute.make_ptr(cutlass.Uint8, stage, cute.AddressSpace.smem, assumed_align=16)

        if copy_count <= Int32(wave_copies):
            span = cutlass.min(
                (Int32(self.stage_bytes) // copy_count) // Int32(chunk_bytes) * Int32(chunk_bytes),
                Int32(row_bytes),
            )
            offset = Int32(0)
            while offset < Int32(row_bytes):
                wave_bytes = cutlass.min(span, Int32(row_bytes) - offset)
                cute.arch.cp_async_bulk_wait_group(0, read=True)
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(mbar, copy_count * wave_bytes)
                for k in cutlass.range_constexpr(wave_copies):
                    row = Int32(cute.arch.shuffle_sync(copy_row, Int32(k)))
                    if Int32(k) < copy_count:
                        destination = cute.make_ptr(
                            cutlass.Uint8, stage + Int32(k) * span, cute.AddressSpace.smem, assumed_align=16
                        )
                        source = src_base + Int64(row) * Int64(row_bytes) + Int64(offset)
                        with cute.arch.elect_one():
                            tma_load_1d(destination, source, mbar, wave_bytes)
                cute.arch.mbarrier_wait(mbar, sequence & Int32(1))
                sequence = sequence + Int32(1)
                if copy_count > Int32(1):
                    self._reduce_wave_inplace(
                        lane, stage, span, wave_bytes, copy_count, word_atom, vector_layout, one2, words, acc
                    )
                dst_ptr = cute.make_ptr(cutlass.Uint8, dst + Int64(offset), cute.AddressSpace.gmem, assumed_align=16)
                with cute.arch.elect_one():
                    cp_async_bulk_s2g(dst_ptr, stage_ptr, wave_bytes)
                cute.arch.cp_async_bulk_commit_group()
                offset = offset + wave_bytes
        else:
            offset = Int32(0)
            while offset < Int32(row_bytes):
                wave_bytes = cutlass.min(Int32(chunk_bytes), Int32(row_bytes) - offset)
                current_vectors = wave_bytes // Int32(16)
                for group in cutlass.range_constexpr(round_group):
                    for word in cutlass.range_constexpr(4):
                        acc[word, group] = Int64(0)
                cute.arch.cp_async_bulk_wait_group(0, read=True)
                copy_base = Int32(0)
                while copy_base < copy_count:
                    batch = cutlass.min(Int32(wave_copies), copy_count - copy_base)
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive_and_expect_tx(mbar, batch * wave_bytes)
                    for k in cutlass.range_constexpr(wave_copies):
                        row = Int32(cute.arch.shuffle_sync(copy_row, (copy_base + Int32(k)) & Int32(31)))
                        if Int32(k) < batch:
                            destination = cute.make_ptr(
                                cutlass.Uint8, stage + Int32(k * chunk_bytes), cute.AddressSpace.smem, assumed_align=16
                            )
                            source = src_base + Int64(row) * Int64(row_bytes) + Int64(offset)
                            with cute.arch.elect_one():
                                tma_load_1d(destination, source, mbar, wave_bytes)
                    cute.arch.mbarrier_wait(mbar, sequence & Int32(1))
                    sequence = sequence + Int32(1)
                    for k in cutlass.range_constexpr(wave_copies):
                        if Int32(k) < batch:
                            for group in cutlass.range_constexpr(round_group):
                                vector_idx = Int32(group * 32) + lane
                                if vector_idx < current_vectors:
                                    vector = cute.make_tensor(
                                        cute.make_ptr(
                                            cutlass.Int32,
                                            stage + Int32(k * chunk_bytes) + vector_idx * Int32(16),
                                            cute.AddressSpace.smem,
                                            assumed_align=16,
                                        ),
                                        vector_layout,
                                    )
                                    cute.copy(word_atom, vector, words)
                                    for word in cutlass.range_constexpr(4):
                                        acc[word, group] = fma_rn_f32x2_bf16x2_unpacked(
                                            words[word], one2, acc[word, group]
                                        )
                    cute.arch.sync_warp()
                    copy_base = copy_base + batch
                for group in cutlass.range_constexpr(round_group):
                    vector_idx = Int32(group * 32) + lane
                    if vector_idx < current_vectors:
                        vector0 = cute.make_tensor(
                            cute.make_ptr(
                                cutlass.Int32, stage + vector_idx * Int32(16), cute.AddressSpace.smem, assumed_align=16
                            ),
                            vector_layout,
                        )
                        for word in cutlass.range_constexpr(4):
                            words[word] = cvt_rn_bf16x2_f32x2(acc[word, group])
                        cute.copy(word_atom, words, vector0)
                cute.arch.fence_proxy("async.shared", space="cta")
                cute.arch.sync_warp()
                dst_ptr = cute.make_ptr(cutlass.Uint8, dst + Int64(offset), cute.AddressSpace.gmem, assumed_align=16)
                with cute.arch.elect_one():
                    cp_async_bulk_s2g(dst_ptr, stage_ptr, wave_bytes)
                cute.arch.cp_async_bulk_commit_group()
                offset = offset + wave_bytes
        return sequence

    @cute.jit
    def _work(self, lane: Int32, my_mbar, stage, work_ptr, src_base, md_base, pre_base, links: cute.Tensor,
              tbl: cute.Tensor, mapper, my_rank: Int32, num_valid: Int32, row_stride: Int32) -> Int32:
        world: cutlass.Constexpr[int] = self.world
        row_bytes: cutlass.Constexpr[int] = self.row_bytes
        wave_copies: cutlass.Constexpr[int] = self.wave_copies
        n_rows = Int32(0)
        sequence = Int32(0)
        more = Int32(1)
        chain = cute.make_rmem_tensor((wave_copies,), cutlass.Int32)
        while more != Int32(0):
            claimed = Int32(0)
            if lane == Int32(0):
                claimed = cute.arch.atomic_add(work_ptr, Int32(self.BATCH_ROWS), sem="relaxed", scope="gpu")
            claimed = Int32(cute.arch.shuffle_sync(claimed, Int32(0)))
            if claimed >= num_valid:
                more = Int32(0)
            else:
                idx = claimed + lane
                valid = idx < num_valid
                link = Int32(self.LINK_HAS_NEXT)
                for k in cutlass.range_constexpr(wave_copies):
                    chain[k] = Int32(0)
                if valid:
                    chain[0] = self._pool_row(idx, tbl, num_valid, row_stride)
                    link = links[chain[0]]
                is_last = (link & Int32(self.LINK_HAS_NEXT)) == Int32(0)
                dst = Int64(0)
                previous = Int32(0)
                if is_last:
                    md = TokenSrcMetadata.load(md_base + Int64(chain[0]) * Int64(TokenSrcMetadata.nbytes))
                    slot = (Int64(md.src_token) * Int64(world) + Int64(my_rank)) * Int64(row_bytes)
                    dst = mapper.map(pre_base + slot, md.src_rank)
                    previous = link & Int32(self.LINK_ROW_MASK)
                count = Int32(1)
                for k in cutlass.range_constexpr(1, wave_copies):
                    if previous != Int32(0):
                        chain[k] = previous - Int32(1)
                        count = count + Int32(1)
                        previous = links[previous - Int32(1)] & Int32(self.LINK_ROW_MASK)
                dst_low = Int32(dst & Int64(0xFFFFFFFF))
                dst_high = Int32(dst >> Int64(32))
                n_rows = n_rows + Int32(cute.arch.popc(cute.arch.vote_ballot_sync(valid)))
                pending = Int32(cute.arch.vote_ballot_sync(is_last))
                while pending != Int32(0):
                    owner = Int32(cute.arch.popc((pending & (Int32(0) - pending)) - Int32(1)))
                    pending = pending & (pending - Int32(1))
                    item_more = Int32(cute.arch.shuffle_sync(previous, owner))
                    item_dst = (Int64(Int32(cute.arch.shuffle_sync(dst_high, owner))) << Int64(32)) | (
                        Int64(Int32(cute.arch.shuffle_sync(dst_low, owner))) & Int64(0xFFFFFFFF)
                    )
                    copy_count = Int32(cute.arch.shuffle_sync(count, owner))
                    copy_row = Int32(0)
                    if item_more == Int32(0):
                        for k in cutlass.range_constexpr(wave_copies):
                            rk = Int32(cute.arch.shuffle_sync(chain[k], owner))
                            if lane == copy_count - Int32(1) - Int32(k):
                                copy_row = rk
                    else:
                        walk_row = Int32(cute.arch.shuffle_sync(chain[0], owner))
                        copy_count = Int32(1)
                        prev = links[walk_row] & Int32(self.LINK_ROW_MASK)
                        while prev != Int32(0):
                            cursor = prev - Int32(1)
                            if lane == copy_count:
                                walk_row = cursor
                            copy_count = copy_count + Int32(1)
                            prev = links[cursor] & Int32(self.LINK_ROW_MASK)
                        copy_row = Int32(
                            cute.arch.shuffle_sync(walk_row, cutlass.max(copy_count - Int32(1) - lane, Int32(0)))
                        )
                    sequence = self._push_token(
                        lane, copy_row, copy_count, item_dst, sequence, my_mbar, stage, src_base
                    )
        return n_rows

    @cute.jit
    def run(self, region, tid, src_pool: cute.Tensor, metadata: cute.Tensor, links: cute.Tensor, counts: cute.Tensor,
            pre_reduced: cute.Tensor, counter: cute.Tensor, aux: cute.Tensor, mapper, my_rank: Int32) -> None:
        experts: cutlass.Constexpr[int] = self.experts
        base = region.toint()
        mbars = cute.make_ptr(cutlass.Int64, base + self.mbar_off, region.memspace, assumed_align=8)
        tbl = cute.make_tensor(cute.make_ptr(Int32, base + self.tbl_off, region.memspace, assumed_align=4),
                               cute.make_layout((route_table_words(experts),)))
        warp = tid // Int32(32)
        lane = tid % Int32(32)
        my_mbar = mbars + warp
        stage = base + self.stage_off + warp * Int32(self.stage_bytes)
        with cute.arch.elect_one():
            cute.arch.mbarrier_init(my_mbar, 1)
        if warp == Int32(0):
            self._build_route_table(lane, tbl, counts)
        if warp == Int32(1):
            self.sync.wait_landing_free(lane, counter, aux)
        cute.arch.sync_warp()
        cute.arch.mbarrier_init_fence()
        cute.arch.sync_threads()
        cute.arch.fence_proxy("async.global")
        num_valid = tbl[experts]
        row_stride = tbl[2 * experts + 2]
        self.sync.release_rows_if_empty(tid, num_valid, counter, aux, mapper)
        n_rows = self._work(lane, my_mbar, stage, self.sync.work_ptr(aux), src_pool.iterator.toint(),
                            metadata.iterator.toint(), pre_reduced.iterator.toint(), links, tbl, mapper, my_rank,
                            num_valid, row_stride)
        cute.arch.cp_async_bulk_wait_group(0)
        cute.arch.fence_proxy("async")
        cute.arch.sync_warp()
        with cute.arch.elect_one():
            self.sync.count_rows(n_rows, num_valid, counter, aux, mapper)
        cute.arch.sync_warp()


__all__ = ["CombinePushDedupRole"]
