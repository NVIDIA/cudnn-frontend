# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""``CombineWgradKernel``: dW1, dW2 and the combine (push + top-k reduce) of the backward in one launch.

The order of a CTA's work follows the cluster shape the hardware gives it (mixed-CGA launch, 2x2 preferred, 2x1
fallback); every CTA ends in the reduce:

* 2x2 CTA: dW1 / dW2 tiles (``wgrad_role``), then the push if rows are left, then the reduce.
* 2x1 CTA: the push (``CombinePushRole``) from the start, then dW1 / dW2 tiles if no 2x2 cluster has started (a started
  one runs every ticket left), then the reduce.

So any mix of cluster shapes, down to 2x1 clusters only, runs all of dW1 / dW2, the push and the reduce. The reduce
starts once every rank's rows have landed (``sync.wait_rows``); the last CTA frees the landing buffer for the peers'
next launch and resets the per-launch counters, so back-to-back launches need no host work. Work is claimed from GMEM
counters (wgrad tickets by cluster leaders, push rows and reduce tokens by any CTA). The push and the reduce reuse the
wgrad SMEM arena after a cluster barrier, and a 2x1 CTA's wgrad reuses the push's (``smem_plan``).
"""
from __future__ import annotations

from typing import NamedTuple

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass.base_dsl.dsl import get_mlir_types, new_from_mlir_values
from cutlass.base_dsl.runtime.jit_arg_adapters import JitArgAdapterRegistry
from cutlass.base_dsl.typing import get_c_pointers
from cutlass.cute.nvgpu import OperandMajorMode
from cutlass.cutlass_dsl import Int32

from ......helpers.ptx_helpers import mbarrier_inval
from ......communication.nvlink_domain.combine_push.role import CombinePushRole
from .reduce_role import TopkReduceRole
from .smem_plan import mbarrier_free_span
from .wgrad_role import DualWgradRole, DualWgradScheduler, WgradOperands, gemm_views

from cudnn._cutlass_compat import setmaxregister_decrease, setmaxregister_increase


class CombineBuffers(NamedTuple):
    """Buffers of the push and the reduce. ``counter`` / ``aux`` are zeroed once, before the first launch."""

    src_pool: cute.Tensor   # (pool rows, row_bytes) byte tensor with strides (row_bytes, 1)
    metadata: cute.Tensor   # the pool rows' token source metadata
    counts: cute.Tensor     # Int32[experts]: the producer's per-expert row counts (device)
    landing: cute.Tensor    # (T, topk, row_bytes) uint8, symmetric
    counter: cute.Tensor    # symmetric Int64[counter_words]
    aux: cute.Tensor        # local Int32[aux_words]
    output: cute.Tensor     # (T, hidden): the reduced grad_x
    mapper: object          # SymmetricBufferHost of the symmetric pool
    my_rank: Int32

    # the DSL adapts only top-level arguments, so the group adapts its mapper itself before flattening
    def _jit_fields(self) -> tuple:
        adapter = JitArgAdapterRegistry.get_registered_adapter(self.mapper)
        return tuple(self._replace(mapper=adapter(self.mapper))) if adapter else tuple(self)

    def __c_pointers__(self) -> list:
        return get_c_pointers(self._jit_fields())

    def __get_mlir_types__(self) -> list:
        return get_mlir_types(self._jit_fields())

    def __new_from_mlir_values__(self, values: list) -> "CombineBuffers":
        return CombineBuffers(*new_from_mlir_values(self._jit_fields(), values))


class CombineWgradKernel:
    """Per-rank problem: ``experts`` local experts, dW1 = (E, hidden, 2 x intermediate), dW2 = (E, intermediate,
    hidden) in ``quant_kind``; the pushed rows in ``combine_format``; ``pool_padding`` = the per-expert padding of the
    input pools (a multiple of the wgrad K tile). ``slots`` = persistent grid depth in 2x2 clusters (resident 2x2
    clusters + the SMs they leave idle / 4). Ring depths and chain counts follow from the SMEM span; no tuning knobs.

    Call: ``(dw1, dw2, combine, workspace, stream)``: ``WgradOperands`` per GEMM, ``CombineBuffers``, a local workspace
    of ``get_workspace_size()`` bytes zeroed once."""

    # registers per thread in the push / reduce code, the same in both roles
    shared_body_regs = 152
    # fallback cluster shape = the push CTAs (a 1x1 fallback is not launchable next to 2x2 clusters, CUDA error 912)
    push_cluster_mn = (2, 1)

    def __init__(self, *, experts: int, hidden: int, intermediate: int, num_topk: int, world: int, quant_kind: str,
                 combine_format: str, pool_padding: int, slots: int,
                 dw1_a_major_mode: OperandMajorMode = OperandMajorMode.K) -> None:
        slots = int(slots)
        if slots <= 0:
            raise ValueError("slots must be positive")
        self.wgrad = DualWgradRole(experts=experts, hidden=hidden, intermediate=intermediate, quant_kind=quant_kind,
                                   pool_padding=pool_padding, slots=slots, dw1_a_major_mode=dw1_a_major_mode)
        k_tile = self.wgrad.mma_tiler_mnk[2]
        if int(pool_padding) <= 0 or int(pool_padding) % k_tile:
            raise ValueError(f"pool_padding {pool_padding} must be a positive multiple of the wgrad K tile {k_tile}")
        self.slots = slots
        self.threads_per_cta = self.wgrad.threads_per_cta
        lo, hi = mbarrier_free_span(self.wgrad.smem_workspace)
        self.span_offset = lo
        self.push = CombinePushRole(hidden, num_topk, world, combine_format, warps=self.threads_per_cta // 32,
                                    span_bytes=hi - lo, experts=self.wgrad.dw1.expert_count, pad=int(pool_padding),
                                    free_release="after_reads", extra_aux_words=1)
        self.sync = self.push.sync   # aux extra word 0: the reduce's token cursor
        self.counter_words, self.aux_words = self.sync.counter_words, self.sync.aux_words
        # the reduce ring reuses the push ring's bytes (the push mbarriers / destination slots stay untouched)
        self.reduce = TopkReduceRole(hidden, num_topk, combine_format, row_bytes=self.push.row_bytes,
                                     data_bytes=self.push.data_bytes,
                                     span_bytes=hi - lo - self.push.plan.ring_off)

    def name(self) -> str:
        p = self.push.plan
        return (f"combine_wgrad_s{self.slots}_p{self.push_cluster_mn[0]}x{self.push_cluster_mn[1]}_c{p.chains_per_warp}"
                f"r{p.stages}_rs{self.reduce.stages}_" + self.wgrad.name())

    def describe(self) -> str:
        cm, cn = self.wgrad.cluster_shape_mn
        sched = self.wgrad.scheduler
        return (f"overlap: wgrad {cm}x{cn} clusters, "
                f"push fallback {self.push_cluster_mn[0]}x{self.push_cluster_mn[1]}, "
                f"grid {sched.get_grid_shape()} ({self.threads_per_cta} threads), tickets "
                f"{sched.t1}+{sched.ticket_count - sched.t1}; {self.push.describe()} at SMEM offset {self.span_offset}; "
                f"{self.reduce.describe()}")

    def get_workspace_size(self) -> int:
        return max(self.wgrad.device_workspace.total_bytes("local"), 128)


    @cute.jit
    def __call__(self, dw1: WgradOperands, dw2: WgradOperands, combine: CombineBuffers, workspace: cute.Pointer,
                 stream: cuda.CUstream) -> None:
        self.push.validate_src_pool(combine.src_pool)
        v1 = gemm_views(self.wgrad.dw1, dw1.a, dw1.b, dw1.sfa, dw1.sfb, dw1.out)
        v2 = gemm_views(self.wgrad.dw2, dw2.a, dw2.b, dw2.sfa, dw2.sfb, dw2.out)
        v1f = gemm_views(self.wgrad.dw1f, dw1.a, dw1.b, dw1.sfa, dw1.sfb, dw1.out)   # 2x1-cluster TMA atoms
        v2f = gemm_views(self.wgrad.dw2f, dw2.a, dw2.b, dw2.sfa, dw2.sfb, dw2.out)
        mapper = combine.mapper.make_device_object()
        grad_x = combine.output
        output = cute.make_tensor(grad_x.iterator, cute.make_layout((grad_x.shape[0], self.reduce.hidden),
                                                                    stride=grad_x.stride))
        kernel = self._kernel(*v1, dw1.offs, *v2, dw2.offs, *v1f, *v2f, workspace, combine.src_pool, combine.metadata,
                              combine.counts, combine.landing, combine.counter, combine.aux, output, mapper,
                              combine.my_rank)
        kernel.launch(
            grid=self.wgrad.scheduler.get_grid_shape(), block=(self.threads_per_cta, 1, 1),
            cluster=(*self.wgrad.cluster_shape_mn, 1), fallback_cluster=(*self.push_cluster_mn, 1), stream=stream,
            min_blocks_per_mp=self.wgrad.occupancy,
        )

    @cute.kernel
    def _kernel(
        self,
        ta1, aa1, tb1, ab1, tsfa1, asfa1, tsfb1, asfb1, tma_c_atom1, tma_c_tensor1, real1, real_c1, offs1,
        ta2, aa2, tb2, ab2, tsfa2, asfa2, tsfb2, asfb2, tma_c_atom2, tma_c_tensor2, real2, real_c2, offs2,
        fa1, fea1, fb1, feb1, fsfa1, fesfa1, fsfb1, fesfb1, f_c_atom1, f_c_tensor1, freal1, freal_c1,
        fa2, fea2, fb2, feb2, fsfa2, fesfa2, fsfb2, fesfb2, f_c_atom2, f_c_tensor2, freal2, freal_c2,
        local_workspace: cute.Pointer, src_pool: cute.Tensor, metadata: cute.Tensor, counts: cute.Tensor,
        landing: cute.Tensor, counter: cute.Tensor, aux: cute.Tensor, output: cute.Tensor, mapper, my_rank: Int32,
    ):
        smem_base = self.wgrad.prologue(local_workspace)
        thread_idx, _, _ = cute.arch.thread_idx()
        warp_idx = cute.arch.make_warp_uniform(thread_idx // 32)
        cm, cn = self.wgrad.cluster_shape_mn
        # role by cluster shape, set once (a reassigned flag would stay live through the hot loops)
        active_m, active_n, _ = cute.arch.block_in_cluster_dim()
        is_wgrad_cta = (active_m * active_n) == Int32(cm * cn)
        span = cute.make_ptr(cutlass.Uint8, smem_base.toint() + self.span_offset, smem_base.memspace,
                             assumed_align=128)

        run_wgrad = is_wgrad_cta
        if not is_wgrad_cta:
            if cutlass.const_expr(self.wgrad.epilogue_register_staging):
                setmaxregister_decrease(self.shared_body_regs)
            self.push.run(span, thread_idx, src_pool, metadata, counts, landing, counter, aux, mapper)
            run_wgrad = self.fallback_joins_wgrad(span, thread_idx, counter, aux)
        if run_wgrad:
            self.wgrad.run_wgrad(
                (ta1, aa1, tb1, ab1, tsfa1, asfa1, tsfb1, asfb1, tma_c_atom1, tma_c_tensor1, real1, real_c1), offs1,
                (ta2, aa2, tb2, ab2, tsfa2, asfa2, tsfb2, asfb2, tma_c_atom2, tma_c_tensor2, real2, real_c2), offs2,
                (fa1, fea1, fb1, feb1, fsfa1, fesfa1, fsfb1, fesfb1, f_c_atom1, f_c_tensor1, freal1, freal_c1),
                (fa2, fea2, fb2, feb2, fsfa2, fesfa2, fsfb2, fesfb2, f_c_atom2, f_c_tensor2, freal2, freal_c2),
                smem_base, thread_idx, warp_idx, not is_wgrad_cta,
            )
            # the wgrad loops end in lane-divergent code; setmaxnreg and the cluster barrier are .aligned
            cute.arch.sync_warp()
            # one register budget for the shared code: releases, cluster barrier, then increases (setmaxnreg order)
            if cutlass.const_expr(self.wgrad.epilogue_register_staging):
                if warp_idx < len(self.wgrad.epilogue_warp_ids):
                    setmaxregister_decrease(self.shared_body_regs)
            # the whole cluster is done with the SMEM arena before the push / reduce reuses it
            cute.arch.cluster_arrive()
            cute.arch.cluster_wait()
            if cutlass.const_expr(self.wgrad.epilogue_register_staging):
                if warp_idx >= len(self.wgrad.epilogue_warp_ids):
                    setmaxregister_increase(self.shared_body_regs)
            cute.arch.fence_proxy("async.shared", space="cta")

        # a 2x2 CTA joins the push only if rows are still unclaimed (a 2x1 CTA has pushed until none were left)
        push_left = Int32(0)
        if is_wgrad_cta:
            push_left = self.push_rows_left(span, warp_idx, thread_idx, counts, aux)
        if push_left != Int32(0):
            self.push.run(span, thread_idx, src_pool, metadata, counts, landing, counter, aux, mapper)
        # reduce once every rank's rows have landed here (a 2x1 CTA waited in ``fallback_joins_wgrad``)
        if is_wgrad_cta:
            if thread_idx == Int32(0):
                self.sync.wait_rows(counter, aux)    # thread 0 is the reduce's only TMA issuer
        cute.arch.sync_threads()
        reduce_region = cute.make_ptr(cutlass.Uint8, span.toint() + self.push.plan.ring_off, span.memspace,
                                      assumed_align=128)
        # after its last landing read a CTA reports; the last one frees the landing for the peers' next launch
        self.reduce.run(reduce_region, thread_idx, self.threads_per_cta, self.sync.extra_ptr(aux, 0), landing,
                        output, lambda: self.arrive_done_and_reset(aux),
                        lambda: self.sync.release_landing_free_last(counter, aux, mapper, my_rank))

    @cute.jit
    def fallback_joins_wgrad(self, span, thread_idx, counter: cute.Tensor, aux: cute.Tensor):
        """Every thread of a 2x1 CTA after its push: whether to run wgrad tickets. One decision per launch, taken by the
        first 2x1 CTA to decide (CAS on a GMEM word, reset by ``end_launch``) and read by all, so the two CTAs of a
        cluster agree with no cluster barrier: run them only if no 2x2 cluster has started. A started 2x2 cluster
        claims until none are left, so the 2x1 clusters then go straight to the reduce: a wgrad ticket (>= 10 us, not
        divisible) on a 2x1 cluster delays its reduce by more than it saves (V3 e32 on TS4B c01, 2026-11-27: +2.5 us
        when the 2x1 clusters take tickets only until the rows land, +8 us when they take them until 46 are left, both
        MXFP8). Thread 0 reads the words before it waits for every rank's rows (the reduce's own wait, moved up), so
        their latency hides in that wait. Joining hands the push's SMEM over first (its mbarriers invalidated, its
        generic writes fenced against the wgrad's async-proxy loads)."""
        plan = self.push.plan
        slots: cutlass.Constexpr[int] = plan.chains * plan.stages
        threads: cutlass.Constexpr[int] = self.threads_per_cta
        # chain 0's first destination slot, free once its chain (thread 0's) is done; the reduce does not touch it
        flag = cute.make_ptr(Int32, span.toint() + plan.dst_off, span.memspace, assumed_align=8)
        if thread_idx == Int32(0):
            mode_ptr = self.wgrad.device_workspace.ptr(DualWgradScheduler.fallback_mode_region)
            mode = cute.arch.load(mode_ptr, Int32, sem="relaxed", scope="gpu")
            started = cute.arch.load(self.wgrad.device_workspace.ptr(DualWgradScheduler.started_region), Int32,
                                     sem="relaxed", scope="gpu")
            self.sync.wait_rows(counter, aux)
            if mode == Int32(0):
                want = Int32(DualWgradScheduler.FALLBACK_SKIPS)
                if started == Int32(0):
                    want = Int32(DualWgradScheduler.FALLBACK_JOINS)
                prev = cute.arch.atomic_cas(mode_ptr, cmp=Int32(0), val=want, sem="relaxed", scope="gpu")
                mode = want
                if prev != Int32(0):
                    mode = prev
            cute.arch.store(flag, mode)
        cute.arch.sync_threads()   # also: every chain of the CTA is drained (``push.run`` returns after its writes)
        joins = cute.arch.load(flag, Int32) == Int32(DualWgradScheduler.FALLBACK_JOINS)
        if joins:
            for i in cutlass.range_constexpr(-(-slots // threads)):
                slot = thread_idx + Int32(i * threads)
                if slot < Int32(slots):
                    mbarrier_inval(cute.make_ptr(cutlass.Int64, span.toint() + plan.mbar_off + Int32(8) * slot,
                                                 span.memspace, assumed_align=8))
            cute.arch.fence_proxy("async.shared", space="cta")
        return joins

    @cute.jit
    def push_rows_left(self, span, warp_idx, thread_idx, counts: cute.Tensor, aux: cute.Tensor) -> Int32:
        """1 if the push still has unclaimed rows, or this rank has no rows (the push then only releases them: with no
        2x1 CTA on this rank nobody else would), else 0. Warp 0 computes it and shares it through one SMEM word in the
        push ring, unused until the next CTA barrier."""
        experts: cutlass.Constexpr[int] = self.push.experts
        flag = cute.make_ptr(Int32, span.toint() + self.push.plan.ring_off, span.memspace, assumed_align=4)
        if warp_idx == Int32(0):
            lane = thread_idx % Int32(32)
            claimed = Int32(0)
            if lane == Int32(0):   # issued first: its latency overlaps the count loads
                claimed = cute.arch.load(self.sync.work_ptr(aux), Int32, sem="relaxed", scope="gpu")
            rows = Int32(0)
            for blk in cutlass.range_constexpr(-(-experts // 32)):
                e = lane + Int32(32 * blk)
                if e < Int32(experts):
                    rows = rows + counts[e]
            for step in cutlass.range_constexpr(5):
                rows = rows + Int32(cute.arch.shuffle_sync_bfly(rows, offset=16 >> step))
            if lane == Int32(0):
                cute.arch.store(flag, Int32((claimed < rows) | (rows == Int32(0))))
        cute.arch.sync_threads()
        return cute.arch.make_warp_uniform(cute.arch.load(flag, Int32))

    @cute.jit
    def arrive_done_and_reset(self, aux: cute.Tensor) -> None:
        """Thread 0, right after the CTA's last counter atomic. The grid's last CTA resets the per-launch counters;
        what a CTA still does after its arrive (in-flight reduce tokens) touches no reset word."""
        if self.sync.arrive_done(aux):
            self.wgrad.device_workspace.reset_tail(Int32(0), 1)   # the wgrad ticket, started-cluster and 2x1 mode words
            self.sync.end_launch(aux)


__all__ = ["CombineBuffers", "CombineWgradKernel"]
