# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Standalone combine push kernel: moves a producer's pool rows into the owner ranks' landing buffers on
``push_ctas`` SMs (default 28: what 2x2-cluster wgrad leaves free on GR100), then ``TopkReduce`` reduces the topk axis.

Composition: ``role.CombinePushRole`` on the CTA's whole SMEM, wrapped in ``sync.PushSync`` (landing-free release at
launch start -> push -> last CTA waits for every rank's rows, resets the per-launch words). On return every row this
rank owns has landed. 28 CTAs reach 1.08-1.14 TB/s one way (copy engine ~1.07 TB/s).

Arguments (identical every launch, CUDA-graph capturable):
  ``src_pool``    (P, row_bytes) byte pool with strides (row_bytes, 1), per expert a ``pad``-row block with the valid
                  rows first;
  ``metadata``    (P,) Int64 ``TokenSrcMetadata`` (src_rank, src_token, src_topk) per row;
  ``counts``      (experts,) Int32 valid rows per local expert (device only);
  ``pre_reduced`` (T, topk, row_bytes) symmetric landing buffer; its reader must be stream-ordered before the next
                  push launch;
  ``counter`` / ``aux``  ``counter_words`` Int64 symmetric / ``aux_words`` Int32 local, zeroed once before the first
                  launch.
"""
from __future__ import annotations

from typing import Optional

import cuda.bindings.driver as cuda

import cutlass
import cutlass.cute as cute
from cutlass.cutlass_dsl import Int32

from .dedup_role import CombinePushDedupRole
from .plan import PushRingPlan, default_push_warps, row_layout
from .role import CombinePushRole


class CombinePush:
    """Compile once per (hidden, topk, world, format, experts, pad, push_ctas, combine_dedup)."""

    row_layout = staticmethod(row_layout)

    def __init__(self, hidden: int, num_topk: int, world: int, *, experts: int, pad: int, push_ctas: int = 28,
                 combine_format: str = "bf16", combine_dedup: bool = False) -> None:
        self.push_ctas = int(push_ctas)
        self.combine_dedup = bool(combine_dedup)
        row_bytes = row_layout(hidden, combine_format)[2]
        span = int(cutlass.utils.get_smem_capacity_in_bytes()) - PushRingPlan.SPAN_ALIGN   # allocator alignment slack
        if self.combine_dedup:
            warps = CombinePushDedupRole.default_warps(row_bytes, span, experts)
            self.role = CombinePushDedupRole(
                hidden, num_topk, world, combine_format, warps=warps, span_bytes=span,
                experts=experts, pad=pad, free_release="launch_start",
            )
            self.smem_bytes = self.role.total
        else:
            self.role = CombinePushRole(
                hidden, num_topk, world, combine_format, warps=default_push_warps(row_bytes),
                span_bytes=span, experts=experts, pad=pad, chains_per_warp=1, free_release="launch_start",
            )
            self.smem_bytes = self.role.plan.total
        self.sync = self.role.sync
        self.counter_words, self.aux_words = self.sync.counter_words, self.sync.aux_words
        self.row_bytes, self.data_bytes = self.role.row_bytes, self.role.data_bytes

    def describe(self) -> str:
        return f"standalone {self.push_ctas} CTAs; {self.role.describe()}"

    @cute.kernel
    def _kernel(self, src_pool: cute.Tensor, metadata: cute.Tensor, counts: cute.Tensor, pre_reduced: cute.Tensor,
                counter: cute.Tensor, aux: cute.Tensor, mapper, my_rank: Int32,
                links: Optional[cute.Tensor] = None) -> None:
        tid = cute.arch.thread_idx()[0]
        smem = cutlass.utils.SmemAllocator()
        region = smem.allocate_array(cutlass.Uint8, self.smem_bytes, byte_alignment=PushRingPlan.SPAN_ALIGN)
        # stream order put this rank's previous reduce (the landing's reader) before this launch
        self.sync.release_landing_free(tid, counter, aux, mapper, my_rank)
        if cutlass.const_expr(self.combine_dedup):
            self.role.run(region, tid, src_pool, metadata, links, counts, pre_reduced, counter, aux, mapper, my_rank)
        else:
            self.role.run(region, tid, src_pool, metadata, counts, pre_reduced, counter, aux, mapper)
        cute.arch.sync_threads()   # every chain of the CTA past its last per-launch atomic
        if tid == Int32(0):
            if self.sync.arrive_done(aux):
                self.sync.wait_rows(counter, aux)
                self.sync.end_launch(aux)

    @cute.jit
    def __call__(self, src_pool: cute.Tensor, metadata: cute.Tensor, counts: cute.Tensor, pre_reduced: cute.Tensor,
                 counter: cute.Tensor, aux: cute.Tensor, mapper_host, my_rank: Int32, stream: cuda.CUstream,
                 links: Optional[cute.Tensor] = None) -> None:
        if cutlass.const_expr(self.combine_dedup and links is None):
            raise ValueError("CombinePush(combine_dedup=True) requires links.")
        self.role.validate_src_pool(src_pool)
        mapper = mapper_host.make_device_object()
        self._kernel(src_pool, metadata, counts, pre_reduced, counter, aux, mapper, my_rank, links).launch(
            grid=[self.push_ctas, 1, 1], block=[self.role.warps * 32, 1, 1], stream=stream)


__all__ = ["CombinePush"]
