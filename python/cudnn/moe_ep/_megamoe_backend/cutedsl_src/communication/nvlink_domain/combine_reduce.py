# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""``TopkReduceRole``: the top-k reduce of the rows landed on this rank, run by any CTA of the kernel.

A claimed token's topk rows are contiguous in the landing buffer: one TMA copy stages them into SMEM, and
``TopkReduce._reduce_cell`` reduces them, so the result equals a ``TopkReduce`` launch bit for bit.
Thread 0 claims tokens and issues the copies into a ring of ``stages`` slots (``full`` / ``empty`` mbarriers); the
other warps reduce, taking turns over the tokens' cell groups. The ring sits in a given SMEM span
(``combine_smem_plan.plan_reduce_ring``); the landing buffer must be complete before ``run``.
"""
from __future__ import annotations

from typing import NamedTuple

import cutlass
import cutlass.cute as cute
from cutlass.base_dsl.dsl import get_mlir_types, new_from_mlir_values
from cutlass.base_dsl.runtime.jit_arg_adapters import JitArgAdapterRegistry
from cutlass.base_dsl.typing import get_c_pointers
from cutlass.cutlass_dsl import Int32, Int64

from ...helpers.ptx_helpers import tma_load_1d
from ...helpers.topk_reduce import TopkReduce
from ...quant_def import CombineFormat
from .combine_smem_plan import plan_reduce_ring


class CombineBuffers(NamedTuple):
    """Buffers of the push and the reduce. ``counter`` / ``aux`` are zeroed once, before the first launch."""

    src_pool: cute.Tensor   # (pool rows, row_bytes) uint8: the rows to push, CombinePush's row format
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


class TopkReduceRole(TopkReduce):
    """``TopkReduce(hidden, topk, fmt)`` with a staged role driver (``run``) instead of a launch."""

    def __init__(self, hidden: int, num_topk: int, combine_format, *, row_bytes: int, data_bytes: int,
                 span_bytes: int) -> None:
        fmt = combine_format if isinstance(combine_format, CombineFormat) else CombineFormat.parse(str(combine_format))
        super().__init__(int(hidden), int(num_topk), fmt)
        if fmt.act_dtype.width < 8:
            raise NotImplementedError("reduce role: sub-byte (e2m1) staging views are not supported")
        self.row_bytes, self.data_bytes = int(row_bytes), int(data_bytes)
        self.token_bytes = self.num_topk * self.row_bytes
        self.span_bytes = int(span_bytes)
        self.plan = plan_reduce_ring(token_bytes=self.token_bytes, span_bytes=self.span_bytes)
        self.stages = self.plan.stages

    def describe(self) -> str:
        return (f"reduce role: {self.stages}-stage TMA token ring ({self.token_bytes} B / token), "
                f"{self.plan.total} / {self.span_bytes} B SMEM, {self.hidden_tiles} cells/token")

    @cute.jit
    def issue(self, stage, full, toks, ring, counter_ptr, landing_base, num_tokens: Int32, open_: Int32,
               on_exhausted) -> Int32:
        """One thread: claim the next token and stage its topk block (or complete the phase empty). Once a claim
        comes back past the last token the CTA never claims again (the counter is monotonic), and exactly at that
        transition ``on_exhausted()`` runs. Returns the new open flag."""
        t = num_tokens
        if open_ != Int32(0):
            t = cute.arch.atomic_add(counter_ptr, Int32(1), sem="relaxed", scope="gpu")
        toks[stage] = t
        if t < num_tokens:
            cute.arch.mbarrier_arrive_and_expect_tx(full + stage, Int32(self.token_bytes))
            tma_load_1d(ring + stage * Int32(self.plan.stage_stride), landing_base + Int64(t) * Int64(self.token_bytes),
                        full + stage, Int32(self.token_bytes))
        else:
            cute.arch.mbarrier_arrive(full + stage)
        new_open = open_
        if t >= num_tokens:
            new_open = Int32(0)
        if (open_ != Int32(0)) & (t >= num_tokens):
            on_exhausted()
        return new_open

    @cute.jit
    def run(self, region, tid, nthreads: int, counter_ptr, landing: cute.Tensor, output: cute.Tensor, on_exhausted,
            on_reads_done) -> None:
        """Every thread of the CTA. ``region``: the SMEM span; ``landing``: (T, topk, row_bytes) uint8, complete;
        ``output``: (T, hidden) grad_x. Thread 0 calls ``on_exhausted`` right after its last token claim and
        ``on_reads_done`` once all its landing reads have completed."""
        fmt = self.combine_format
        plan = self.plan
        stages: cutlass.Constexpr[int] = self.stages
        nwarps: cutlass.Constexpr[int] = nthreads // 32
        ncons: cutlass.Constexpr[int] = nwarps - 1
        groups: cutlass.Constexpr[int] = -(-self.hidden_tiles // 32)
        hidden = self.hidden
        base = region.toint()
        full = cute.make_ptr(cutlass.Int64, base + plan.full_off, region.memspace, assumed_align=8)
        empty = cute.make_ptr(cutlass.Int64, base + plan.empty_off, region.memspace, assumed_align=8)
        toks = cute.make_tensor(cute.make_ptr(Int32, base + plan.tok_off, region.memspace, assumed_align=4),
                                cute.make_layout((stages,)))
        ring = cute.make_ptr(cutlass.Uint8, base + plan.stage_off, region.memspace, assumed_align=128)
        num_tokens = Int32(output.shape[0])
        landing_base = landing.iterator.toint()

        cute.arch.fence_proxy("async.shared", space="cta")
        if tid == Int32(0):
            for st in cutlass.range_constexpr(stages):
                cute.arch.mbarrier_init(full + st, 1)
                cute.arch.mbarrier_init(empty + st, ncons)
        cute.arch.mbarrier_init_fence()
        cute.arch.sync_threads()
        warp = cute.arch.make_warp_uniform(tid // Int32(32))
        if warp == Int32(0):
            if tid == Int32(0):
                claims_open = Int32(1)
                for st in cutlass.range_constexpr(stages):
                    claims_open = self.issue(Int32(st), full, toks, ring, counter_ptr, landing_base, num_tokens,
                                             claims_open, on_exhausted)
                j = Int32(stages)
                while claims_open != Int32(0):
                    stage = j % Int32(stages)
                    cute.arch.mbarrier_wait(empty + stage, (j // Int32(stages) + Int32(1)) % Int32(2))
                    claims_open = self.issue(stage, full, toks, ring, counter_ptr, landing_base, num_tokens,
                                             claims_open, on_exhausted)
                    j = j + Int32(1)
                # the last ``stages`` uses may still be loading: wait for them, then this CTA's reads are done
                for k in cutlass.range_constexpr(stages):
                    i = j - Int32(stages - k)
                    cute.arch.mbarrier_wait(full + i % Int32(stages), (i // Int32(stages)) % Int32(2))
                on_reads_done()
        else:
            act_w = fmt.act_dtype.width // 8
            rbe = self.row_bytes // act_w                 # row stride in data elements
            lane = tid % Int32(32)
            cw = warp - Int32(1)
            i = Int32(0)
            go = Int32(1)
            while go != Int32(0):
                stage = i % Int32(stages)
                cute.arch.mbarrier_wait(full + stage, (i // Int32(stages)) % Int32(2))
                tok = toks[stage]
                if tok < num_tokens:
                    sbase = base + plan.stage_off + stage * Int32(plan.stage_stride)
                    quant = cute.make_tensor(
                        cute.make_ptr(fmt.act_dtype, sbase, region.memspace, assumed_align=16),
                        cute.make_layout((1, self.num_topk, hidden), stride=(self.num_topk * rbe, rbe, 1)),
                    )
                    sf = None
                    if cutlass.const_expr(fmt.is_quantized):
                        sf_vec = fmt.scale_block
                        rbs = self.row_bytes * 8 // fmt.scale_dtype.width
                        sf = cute.make_tensor(
                            cute.make_ptr(fmt.scale_dtype, sbase + self.data_bytes, region.memspace,
                                          assumed_align=fmt.scale_dtype.width // 8),
                            cute.make_layout((1, self.num_topk, (sf_vec, hidden // sf_vec)),
                                             stride=(self.num_topk * rbs, rbs, (0, 1))),
                        )
                    out = cute.make_tensor(output.iterator + tok * Int32(hidden),
                                           cute.make_layout((1, hidden), stride=(hidden, 1)))
                    # first group of this warp in token sequence i: g = (cw - i * G) mod C
                    g = (cw + Int32(ncons) - (i * Int32(groups)) % Int32(ncons)) % Int32(ncons)
                    while g < Int32(groups):
                        self._reduce_cell(g * Int32(32) + lane, quant, sf, topk_score=None, reduced_output=out,
                                          num_tokens=Int32(1), needs_guard=True)
                        g = g + Int32(ncons)
                    cute.arch.sync_warp()
                    if lane == Int32(0):
                        cute.arch.mbarrier_arrive(empty + stage)
                    i = i + Int32(1)
                else:
                    go = Int32(0)


__all__ = ["CombineBuffers", "TopkReduceRole"]
