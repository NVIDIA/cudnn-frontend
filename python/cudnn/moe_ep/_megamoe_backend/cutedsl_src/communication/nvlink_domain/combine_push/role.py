# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""The combine push as a role: every CTA of a host kernel that calls ``run`` pushes rows until none are left.

Each valid pool row (data + scale block, ``plan.row_layout``) goes by one TMA bulk copy to row ``(src_token,
src_topk)`` of ``pre_reduced`` on the owner rank; local rows too, so the producer writes only its pool. Warp 0 turns
``counts`` into a route table in SMEM; row i is valid row ``i * stride % num_valid`` (stride coprime to the count) so
chains spread over destinations instead of following the pool's per-rank runs (V3 power-law T=8192 bf16 953 -> 837 us).
Each chain (one thread) claims ``CHUNK_ROWS`` rows per atomic and keeps a ``stages``-slot ring: g2s -> s2g ->
``wait_group.read 0`` -> refill.

Host contract: a 128 B aligned SMEM span free of other roles' mbarriers (bytes from ``plan.ring_off`` on are reusable
after ``run``); every warp runs ``chains_per_warp`` chains, warp 0 builds the route table, warp 1 waits for the
landing-free releases; any number of CTAs may call ``run``; the host drives ``self.sync`` (``PushSync``).
"""
from __future__ import annotations

import cutlass
import cutlass.cute as cute
from cutlass.cutlass_dsl import Int32, Int64

from cudnn._cutlass_compat import AddressSpace

from ...token_protocol import TokenSrcMetadata
from ....helpers.ptx_helpers import cp_async_bulk_s2g, tma_load_1d
from ....quant_def import CombineFormat
from .plan import PushRingPlan, plan_push_ring, route_table_words, row_layout
from .sync import PushSync


class CombinePushRole:
    """The push for ``world`` ranks run by ``warps`` warps per CTA on ``span_bytes`` of shared memory.

    ``experts``: local experts of the producer's pool (length of ``counts``); ``pad``: the pool's per-expert padding
    block. ``chains_per_warp`` / ``ring_stages``: 0 = derived from the span (``plan.plan_push_ring``), > 0 = explicit
    (must fit). ``free_release`` / ``extra_aux_words``: see ``PushSync``."""

    def __init__(self, hidden: int, num_topk: int, world: int, combine_format: str, *, warps: int, span_bytes: int,
                 experts: int, pad: int, chains_per_warp: int = 0, ring_stages: int = 0,
                 free_release: str = "after_reads", extra_aux_words: int = 0) -> None:
        if int(pad) <= 0:
            raise ValueError(f"combine push: pad must be positive, got {pad}")
        self.hidden, self.num_topk, self.world = int(hidden), int(num_topk), int(world)
        self.fmt = CombineFormat.parse(str(combine_format))
        self.data_bytes, self.scale_bytes, self.row_bytes = row_layout(self.hidden, self.fmt)
        self.experts, self.pad = int(experts), int(pad)
        self.warps, self.span_bytes = int(warps), int(span_bytes)
        self.plan = plan_push_ring(warps=self.warps, row_bytes=self.row_bytes, span_bytes=self.span_bytes,
                                   experts=self.experts, chains_per_warp=chains_per_warp, stages=ring_stages,
                                   stages_max=PushRingPlan.RING_STAGES_MAX)
        self.chains_per_warp, self.stages = self.plan.chains_per_warp, self.plan.stages
        self.sync = PushSync(self.world, free_release=free_release, extra_words=extra_aux_words)

    def describe(self) -> str:
        p = self.plan
        return (f"combine push: {self.warps} warps x {p.chains_per_warp} chains, {p.stages}-slot ring of "
                f"{self.row_bytes} B rows, {p.total} / {self.span_bytes} B SMEM, landing free "
                f"{self.sync.free_release}")

    def validate_src_pool(self, src_pool: cute.Tensor) -> None:
        """Check the byte layout at trace time before the linear bulk copies are launched."""
        shape = src_pool.shape
        # CuTe can expose signless byte storage as Int8.
        if src_pool.element_type not in (cutlass.Uint8, cutlass.Int8) or cute.rank(shape) != 2:
            raise ValueError("src_pool must be a rank-2 byte tensor (uint8 or int8)")
        width = shape[1]
        if not isinstance(width, int) or width != self.row_bytes:
            raise ValueError(f"src_pool must have a static row width of {self.row_bytes} bytes")
        stride = src_pool.stride
        if not all(isinstance(step, int) for step in stride) or stride != (self.row_bytes, 1):
            raise ValueError(f"src_pool must have packed byte strides ({self.row_bytes}, 1)")

    # ------------------------------------------------------------------ route table
    @cute.jit
    def _warp_inclusive_sum(self, value, lane) -> Int32:
        acc = Int32(value)
        for shift in cutlass.range_constexpr(5):
            other = Int32(cute.arch.shuffle_sync_up(acc, Int32(1 << shift), mask_and_clamp=0))
            if lane >= Int32(1 << shift):
                acc = acc + other
        return acc

    @cute.jit
    def _build_route_table(self, lane, tbl: cute.Tensor, counts: cute.Tensor) -> None:
        """One warp: tbl[0..E] valid-row prefix, tbl[E+1..2E+1] padded-row prefix, tbl[2E+2] the visit stride (first
        integer coprime to the row count from golden-ratio x count)."""
        experts: cutlass.Constexpr[int] = self.experts
        pad: cutlass.Constexpr[int] = self.pad
        if lane == Int32(0):
            tbl[0] = Int32(0)
            tbl[experts + 1] = Int32(0)
        carry_v = Int32(0)
        carry_p = Int32(0)
        for blk in cutlass.range_constexpr(-(-experts // 32)):
            e = lane + Int32(32 * blk)
            c = Int32(0)
            if e < Int32(experts):
                c = counts[e]
            sv = self._warp_inclusive_sum(c, lane)
            sp = self._warp_inclusive_sum((c + Int32(pad - 1)) // Int32(pad) * Int32(pad), lane)
            if e < Int32(experts):
                tbl[e + Int32(1)] = carry_v + sv
                tbl[e + Int32(experts + 2)] = carry_p + sp
            carry_v = carry_v + Int32(cute.arch.shuffle_sync(sv, Int32(31)))
            carry_p = carry_p + Int32(cute.arch.shuffle_sync(sp, Int32(31)))
        valid = carry_v
        stride = Int32(1)
        if valid > Int32(2):
            base = Int32((Int64(valid) * Int64(PushRingPlan.GOLDEN_Q16)) >> Int64(16))
            if base < Int32(1):
                base = Int32(1)
            found = Int32(0)
            while found == Int32(0):
                a = base + lane
                b = valid
                while b != Int32(0):
                    t = a % b
                    a = b
                    b = t
                ballot = Int32(cute.arch.vote_ballot_sync(a == Int32(1)))
                if ballot != Int32(0):
                    stride = base + Int32(cute.arch.popc((ballot & (Int32(0) - ballot)) - Int32(1)))   # lowest set bit
                    found = Int32(1)
                else:
                    base = base + Int32(32)
        if lane == Int32(0):
            tbl[2 * experts + 2] = stride

    @cute.jit
    def _pool_row(self, idx, tbl: cute.Tensor, num_valid: Int32, row_stride: Int32) -> Int32:
        """Visit index -> pool row: j = idx x stride mod num_valid, expert e = the last one whose valid-row prefix is
        <= j (empty experts share their successor's prefix, so the last is non-empty), row = e's padded start +
        (j - e's valid start)."""
        experts: cutlass.Constexpr[int] = self.experts
        j = Int32(Int64(idx) * Int64(row_stride) % Int64(num_valid))
        e = Int32(0)
        for k in cutlass.range_constexpr(max(experts - 1, 1).bit_length() - 1, -1, -1):
            cand = e + Int32(1 << k)
            if cand < Int32(experts):
                if tbl[cand] <= j:
                    e = cand
        return tbl[Int32(experts + 1) + e] + j - tbl[e]

    # ------------------------------------------------------------------ transfer chain
    @cute.jit
    def load_row(self, idx, slot, my_mbar, my_dst, my_ring, src_base, md_base, pre_base, tbl: cute.Tensor,
                 mapper, num_valid: Int32, row_stride: Int32) -> None:
        """Issue one row: visit index -> pool row -> (rank, token, topk) destination, g2s of the whole row into ring
        slot ``slot``."""
        topk: cutlass.Constexpr[int] = self.num_topk
        row_bytes: cutlass.Constexpr[int] = self.row_bytes
        row = self._pool_row(idx, tbl, num_valid, row_stride)
        md = TokenSrcMetadata.load(md_base + Int64(row) * Int64(TokenSrcMetadata.nbytes))
        e = (Int64(md.src_token) * Int64(topk) + Int64(md.src_topk)) * Int64(row_bytes)
        my_dst[slot] = mapper.map(pre_base + e, md.src_rank)
        cute.arch.mbarrier_arrive_and_expect_tx(my_mbar + slot, Int32(row_bytes))
        tma_load_1d(my_ring + slot * Int32(row_bytes), src_base + Int64(row) * Int64(row_bytes), my_mbar + slot,
                    Int32(row_bytes))

    @cute.jit
    def chain(self, my_mbar, my_dst, my_ring, work_ptr, src_base, md_base, pre_base, tbl: cute.Tensor, mapper,
              num_valid: Int32, row_stride: Int32) -> Int32:
        """One chain, ONE thread, over its ``stages`` slots: claim ``CHUNK_ROWS`` rows per atomic, keep the ring
        full, drain. Returns the rows it issued; on return every peer write of the chain is complete and visible to
        the generic proxy."""
        stages: cutlass.Constexpr[int] = self.stages
        row_bytes: cutlass.Constexpr[int] = self.row_bytes
        cur = Int32(0)
        ce = Int32(0)
        n_issued = Int32(0)
        n_done = Int32(0)
        more = Int32(1)
        # ---- prologue: fill the ring
        for s in cutlass.range_constexpr(stages):
            if more != Int32(0):
                if cur >= ce:
                    cur = cute.arch.atomic_add(work_ptr, Int32(PushRingPlan.CHUNK_ROWS), sem="relaxed", scope="gpu")
                    ce = cur + Int32(PushRingPlan.CHUNK_ROWS)
                idx = cur
                cur = cur + Int32(1)
                if idx < num_valid:
                    self.load_row(idx, Int32(s), my_mbar, my_dst, my_ring, src_base, md_base, pre_base, tbl, mapper,
                                  num_valid, row_stride)
                    n_issued = n_issued + Int32(1)
                else:
                    more = Int32(0)
        # ---- steady state: consume the oldest slot, refill it
        while n_done < n_issued:
            slot = n_done % Int32(stages)
            ph = (n_done // Int32(stages)) % Int32(2)
            cute.arch.mbarrier_wait(my_mbar + slot, ph)
            dst_ptr = cute.make_ptr(cutlass.Uint8, my_dst[slot], AddressSpace.gmem, assumed_align=16)
            cp_async_bulk_s2g(dst_ptr, my_ring + slot * Int32(row_bytes), Int32(row_bytes))
            cute.arch.cp_async_bulk_commit_group()
            cute.arch.cp_async_bulk_wait_group(0, read=True)    # slot read out; the peer write keeps flying
            if more != Int32(0):
                if cur >= ce:
                    cur = cute.arch.atomic_add(work_ptr, Int32(PushRingPlan.CHUNK_ROWS), sem="relaxed", scope="gpu")
                    ce = cur + Int32(PushRingPlan.CHUNK_ROWS)
                idx = cur
                cur = cur + Int32(1)
                if idx < num_valid:
                    self.load_row(idx, slot, my_mbar, my_dst, my_ring, src_base, md_base, pre_base, tbl, mapper,
                                  num_valid, row_stride)
                    n_issued = n_issued + Int32(1)
                else:
                    more = Int32(0)
            n_done = n_done + Int32(1)
        # ---- drain: all peer writes of this chain complete and visible to the generic proxy
        cute.arch.cp_async_bulk_wait_group(0)
        cute.arch.fence_proxy("async")
        return n_issued

    @cute.jit
    def _run_chain(self, chain, mbars, dsts, ring, src_pool: cute.Tensor, metadata: cute.Tensor, tbl: cute.Tensor,
                   pre_reduced: cute.Tensor, counter: cute.Tensor, aux: cute.Tensor, mapper, num_valid: Int32,
                   row_stride: Int32) -> None:
        stages: cutlass.Constexpr[int] = self.stages
        row_bytes: cutlass.Constexpr[int] = self.row_bytes
        n_issued = self.chain(
            mbars + chain * Int32(stages), dsts + chain * Int32(stages), ring + chain * Int32(stages * row_bytes),
            self.sync.work_ptr(aux), src_pool.iterator.toint(), metadata.iterator.toint(),
            pre_reduced.iterator.toint(), tbl, mapper, num_valid, row_stride,
        )
        self.sync.count_rows(n_issued, num_valid, counter, aux, mapper)

    # ------------------------------------------------------------------ entry point
    @cute.jit
    def run(self, region, tid, src_pool: cute.Tensor, metadata: cute.Tensor, counts: cute.Tensor,
            pre_reduced: cute.Tensor, counter: cute.Tensor, aux: cute.Tensor, mapper) -> None:
        """Every thread of the CTA, once, with ``region`` = the 128 B aligned span. Returns when the row counter is
        exhausted and this CTA's peer writes completed."""
        stages: cutlass.Constexpr[int] = self.stages
        cpw: cutlass.Constexpr[int] = self.chains_per_warp
        experts: cutlass.Constexpr[int] = self.experts
        base = region.toint()
        mbars = cute.make_ptr(cutlass.Int64, base + self.plan.mbar_off, region.memspace, assumed_align=8)
        dsts = cute.make_ptr(cutlass.Int64, base + self.plan.dst_off, region.memspace, assumed_align=8)
        tbl = cute.make_tensor(cute.make_ptr(Int32, base + self.plan.tbl_off, region.memspace, assumed_align=4),
                               cute.make_layout((route_table_words(experts),)))
        ring = cute.make_ptr(cutlass.Uint8, base + self.plan.ring_off, region.memspace, assumed_align=128)
        warp = tid // Int32(32)
        lane = tid % Int32(32)
        with cute.arch.elect_one():
            for s in cutlass.range_constexpr(cpw * stages):
                cute.arch.mbarrier_init(mbars + warp * Int32(cpw * stages) + s, 1)
        if warp == Int32(0):
            self._build_route_table(lane, tbl, counts)
        if warp == Int32(1):
            self.sync.wait_landing_free(lane, counter, aux)
        cute.arch.sync_warp()   # warps 0 / 1 diverged above; the CTA barrier is .aligned
        cute.arch.mbarrier_init_fence()
        cute.arch.sync_threads()
        # the chains' bulk writes into the peers' landing buffers (async proxy) follow warp 1's generic acquire
        cute.arch.fence_proxy("async.global")
        num_valid = tbl[experts]
        row_stride = tbl[2 * experts + 2]
        self.sync.release_rows_if_empty(tid, num_valid, counter, aux, mapper)
        if cutlass.const_expr(cpw == 1):
            with cute.arch.elect_one():
                self._run_chain(warp, mbars, dsts, ring, src_pool, metadata, tbl, pre_reduced, counter, aux, mapper,
                                num_valid, row_stride)
        else:
            if lane < Int32(cpw):
                self._run_chain(warp * Int32(cpw) + lane, mbars, dsts, ring, src_pool, metadata, tbl, pre_reduced,
                                counter, aux, mapper, num_valid, row_stride)
        cute.arch.sync_warp()   # reconverge before any aligned CTA barrier that follows


__all__ = ["CombinePushRole"]
