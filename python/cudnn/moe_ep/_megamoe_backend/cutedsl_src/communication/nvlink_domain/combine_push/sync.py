# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Cross-rank protocol of the combine push: when a peer's landing buffer may be written, and when it is complete.

Buffers, zeroed once before the first launch:
  ``counter`` symmetric Int64, monotonic: [0] rows-complete (each rank adds 1 on every rank once all its rows of the
              launch are written), [1 + r] landing-free (rank r adds 1 on every rank once done reading its landing);
  ``aux``     local Int32 per-launch words (indices in ``__init__``) plus the Int64 epoch = launches completed.

Launch N on every rank:
  1. landing-free release: ``"launch_start"`` (reduce in a later kernel) the first CTA to start releases;
     ``"after_reads"`` (reduce in the same kernel) the last CTA to finish its landing reads releases;
  2. ``wait_landing_free``: every rank released before any row is written;
  3. ``count_rows``: the chain completing the rank's rows releases ``counter[0]`` (``release_rows_if_empty`` for 0);
  4. ``wait_rows``: ``counter[0] >= (N + 1) x world``;
  5. ``end_launch``: the last CTA resets the per-launch words and bumps the epoch.
Each rank releases before it waits, and a launch N+1 release needs this rank's landing-free release, sent only after
step 4, so nothing is counted early and nothing cycles. A release is one ``fence.acq_rel.sys`` then a relaxed red per
rank (pipelined; EP32 -12..-17 us vs ``red.release.sys`` per rank).
"""
from __future__ import annotations

import cutlass
import cutlass.cute as cute
from cutlass.cutlass_dsl import Boolean, Int32, Int64

from ....helpers.dsl_helpers import spin_wait
from ....helpers.ptx_helpers import fence_acq_rel_sys, red_add_relaxed_sys_u64


class PushSync:
    """The protocol for ``world`` ranks; ``free_release`` as in the module docstring."""

    def __init__(self, world: int, *, free_release: str = "after_reads", extra_words: int = 0) -> None:
        if free_release not in ("launch_start", "after_reads"):
            raise ValueError(f"free_release must be 'launch_start' or 'after_reads', got {free_release!r}")
        self.world = int(world)
        self.free_release = free_release
        self.extra_words = int(extra_words)
        # word indices: counter = [rows-complete, landing-free of rank 0 .. world-1]
        self.counter_rows, self.counter_free = 0, 1
        self.aux_work, self.aux_done, self.aux_epoch, self.aux_rows_done = 0, 1, 2, 4    # epoch: Int64 over [2:4]
        self.aux_empty_release, self.aux_reads_done, self.aux_free_claim, self.aux_extra = 5, 6, 7, 8
        self.counter_words = self.counter_free + self.world                             # Int64 words of ``counter``
        self.aux_words = -(-(self.aux_extra + self.extra_words) // 4) * 4                # Int32 words, 16 B multiple

    # ------------------------------------------------------------------ pointers
    @staticmethod
    def aux_ptr(aux: cute.Tensor, word: int, dtype=Int32, align: int = 4):
        """GMEM pointer to aux word ``word`` (4 B words; the Int64 epoch spans [2:4])."""
        return cute.make_ptr(dtype, aux.iterator.toint() + Int64(4 * word), cute.AddressSpace.gmem,
                             assumed_align=align)

    def extra_ptr(self, aux: cute.Tensor, i: int):
        """GMEM pointer to the host's extra aux word ``i`` (reset by ``end_launch``)."""
        assert 0 <= i < self.extra_words
        return self.aux_ptr(aux, self.aux_extra + i)

    def work_ptr(self, aux: cute.Tensor):
        return self.aux_ptr(aux, self.aux_work, Int32, 16)

    def done_ptr(self, aux: cute.Tensor):
        return self.aux_ptr(aux, self.aux_done)

    @staticmethod
    def _counter_addr(counter: cute.Tensor, word):
        return counter.iterator.toint() + Int64(8) * Int64(word)

    @cute.jit
    def _epoch(self, aux: cute.Tensor) -> Int64:
        # stable inside a launch: only end_launch moves it, after every CTA is done
        return cute.arch.load(self.aux_ptr(aux, self.aux_epoch, Int64, 8), Int64, sem="relaxed", scope="gpu")

    @cute.jit
    def _release_all(self, addr: Int64, mapper) -> None:
        """One thread: +1 on word ``addr`` of every rank (sys release, cumulative over what this thread observed)."""
        fence_acq_rel_sys()
        for r in cutlass.range_constexpr(self.world):
            red_add_relaxed_sys_u64(mapper.map(addr, Int32(r)), Int64(1))

    # ------------------------------------------------------------------ landing free
    @cute.jit
    def release_landing_free(self, tid, counter: cute.Tensor, aux: cute.Tensor, mapper, my_rank: Int32) -> None:
        """Every CTA at its start (``"launch_start"``): the first CTA to get here releases this rank's landing. Not a
        fixed block: one scheduled late would hold up every rank's push."""
        if tid == Int32(0):
            if cute.arch.atomic_add(self.aux_ptr(aux, self.aux_free_claim), Int32(1), sem="relaxed",
                                    scope="gpu") == Int32(0):
                self._release_all(self._counter_addr(counter, Int64(self.counter_free) + Int64(my_rank)), mapper)

    @cute.jit
    def release_landing_free_last(self, counter: cute.Tensor, aux: cute.Tensor, mapper, my_rank: Int32) -> None:
        """One thread per CTA once its landing reads completed (``"after_reads"``): the grid's last arriver fences
        (cumulative over every CTA's release RMW) and releases this rank's landing, then zeroes the read counter."""
        grid = cute.arch.grid_dim()
        nblk = Int32(grid[0]) * Int32(grid[1]) * Int32(grid[2])
        prev = cute.arch.atomic_add(self.aux_ptr(aux, self.aux_reads_done), Int32(1), sem="release", scope="gpu")
        if prev == nblk - Int32(1):
            fence_acq_rel_sys()
            cute.arch.store(self.aux_ptr(aux, self.aux_reads_done), Int32(0))
            mine = self._counter_addr(counter, Int64(self.counter_free) + Int64(my_rank))
            for r in cutlass.range_constexpr(self.world):
                red_add_relaxed_sys_u64(mapper.map(mine, Int32(r)), Int64(1))

    @cute.jit
    def wait_landing_free(self, lane, counter: cute.Tensor, aux: cute.Tensor) -> None:
        """One warp: every rank freed its landing for this launch. The caller then barriers and fences the async proxy
        before its bulk writes."""
        world: cutlass.Constexpr[int] = self.world
        need = self._epoch(aux)
        if cutlass.const_expr(self.free_release == "launch_start"):
            need = need + Int64(1)
        for blk in cutlass.range_constexpr(-(-world // 32)):
            r = lane + Int32(32 * blk)
            if r < Int32(world):
                ptr = cute.make_ptr(Int64, self._counter_addr(counter, Int64(self.counter_free) + Int64(r)),
                                    cute.AddressSpace.gmem, assumed_align=8)
                spin_wait(ptr, lambda v: v >= need, scope="sys")

    # ------------------------------------------------------------------ rows complete
    @cute.jit
    def count_rows(self, n_issued: Int32, num_valid: Int32, counter: cute.Tensor, aux: cute.Tensor, mapper) -> None:
        """A chain thread after its drain: add its rows; the chain completing the rank's count releases ``counter[0]``
        on every rank (its fence covers every chain's rows through the acq_rel RMW chain)."""
        if n_issued > Int32(0):
            prev = cute.arch.atomic_add(self.aux_ptr(aux, self.aux_rows_done), n_issued, sem="acq_rel", scope="gpu")
            if prev + n_issued == num_valid:
                self._release_all(self._counter_addr(counter, self.counter_rows), mapper)

    @cute.jit
    def release_rows_if_empty(self, tid, num_valid: Int32, counter: cute.Tensor, aux: cute.Tensor, mapper) -> None:
        """A rank with no rows: the first CTA to get here releases ``counter[0]``."""
        if num_valid == Int32(0):
            if tid == Int32(0):
                if cute.arch.atomic_add(self.aux_ptr(aux, self.aux_empty_release), Int32(1), sem="relaxed",
                                        scope="gpu") == Int32(0):
                    self._release_all(self._counter_addr(counter, self.counter_rows), mapper)

    @cute.jit
    def wait_rows(self, counter: cute.Tensor, aux: cute.Tensor) -> None:
        """One thread: every rank's rows of this launch landed here; then an async proxy fence for TMA reads."""
        world: cutlass.Constexpr[int] = self.world
        epoch = self._epoch(aux)
        ptr = cute.make_ptr(Int64, self._counter_addr(counter, self.counter_rows), cute.AddressSpace.gmem,
                            assumed_align=8)
        spin_wait(ptr, lambda v: v >= (epoch + Int64(1)) * Int64(world), scope="sys")
        cute.arch.fence_proxy("async.global")

    # ------------------------------------------------------------------ end of launch
    @cute.jit
    def arrive_done(self, aux: cute.Tensor) -> Boolean:
        """Thread 0 of each CTA after its last per-launch atomic: True on the grid's last arriver (then acquired)."""
        grid = cute.arch.grid_dim()
        nblk = Int32(grid[0]) * Int32(grid[1]) * Int32(grid[2])
        prev = cute.arch.atomic_add(self.done_ptr(aux), Int32(1), sem="release", scope="gpu")
        last = prev == nblk - Int32(1)
        if last:
            cute.arch.fence_acq_rel_gpu()
        return last

    @cute.jit
    def end_launch(self, aux: cute.Tensor) -> None:
        """The grid's last arriver: zero the per-launch words (host words too) and bump the epoch."""
        for w in cutlass.range_constexpr(self.aux_words):
            if cutlass.const_expr(w not in (self.aux_epoch, self.aux_epoch + 1, self.aux_reads_done)):
                cute.arch.store(self.aux_ptr(aux, w), Int32(0))
        cute.arch.atomic_add(self.aux_ptr(aux, self.aux_epoch, Int64, 8), Int64(1), sem="release", scope="gpu")


__all__ = ["PushSync"]
