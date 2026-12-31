# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Four monotonic streams; retain one owned candidate per stream until publication.

Stream order is relay FC2, relay FC1, local FC2, local FC1. Physical rows,
ready slots and consumer transport are inherited from the original mapping.
"""

import cutlass
import cutlass.cute as cute
from cutlass.cutlass_dsl import Boolean, Int32, extract_mlir_values, new_from_mlir_values

from .fc12_scheduler import PhaseInterleavedFc12Scheduler
from .fc12_mapping import (
    BlockPhase,
    _make_phase_cursor,
    _advance_phase_cursor,
    _decode_phase_work_id,
    make_fc12_done_tile,
)
from .non_clc_mixed_cga import NonClcMixedCgaSchedulerWorker
from ...helpers.ptx_helpers import nanosleep
from ...helpers.macro_batch import macro_batch_geometry


class _QueueState:
    def __init__(self, fields):
        self.fields = tuple(fields)

    def __extract_mlir_values__(self):
        return [v for field in self.fields for v in extract_mlir_values(field)]

    def __new_from_mlir_values__(self, values):
        result = []
        offset = 0
        for field in self.fields:
            count = len(extract_mlir_values(field))
            result.append(new_from_mlir_values(field, values[offset:offset + count]))
            offset += count
        assert offset == len(values)
        return type(self)(result)


class RelayFirstFc12Scheduler(PhaseInterleavedFc12Scheduler):
    def __init__(self, problem_desc, impl_desc):
        super().__init__(problem_desc, impl_desc)
        self.macro_batches = impl_desc.get("macro_batch_mode", "off") != "off"
        self.macro_count, _ = macro_batch_geometry(problem_desc.get("max_tokens_per_rank", 16384),
            impl_desc.get("macro_batch_mode", "off"), impl_desc.get("macro_batch_size", 8192))
        self.stream_count = 2 * self.macro_count + 2 if self.macro_batches else 4
        self._work_id_worker = NonClcMixedCgaSchedulerWorker(
            config=self.non_clc_mixed_cga_config, work_id_mode=self.work_id_mode, stream_count=self.stream_count
        )

    @cute.jit
    def assign_device_members(self, *, expert_token_sizes, expert_token_prefix_sum,
                              actual_expert_shape, block_idx, smem_workspace, smem_base,
                              device_workspace, is_fallback_cluster=None):
        super().assign_device_members(
            expert_token_sizes=expert_token_sizes, expert_token_prefix_sum=expert_token_prefix_sum,
            actual_expert_shape=actual_expert_shape, block_idx=block_idx,
            smem_workspace=smem_workspace, smem_base=smem_base,
            device_workspace=device_workspace, is_fallback_cluster=is_fallback_cluster)
        self._queues = _QueueState([
            _QueueState([_make_phase_cursor(self.blocks_fc2 if i % 2 == 0 else self.blocks_fc1),
                         make_fc12_done_tile(True), Boolean(False), Boolean(False)])
            for i in range(getattr(self, "stream_count", 4))
        ])

    @cute.jit
    def bind_readiness(self, workspace, input_ready, fc1_done):
        self._readiness = _QueueState([
            workspace.tensor("relay_first.layout"), input_ready, fc1_done,
            workspace.ptr("relay_first.fc1_issued"),
        ])

    @cute.jit
    def _claim(self, stream: int, cursor, worker):
        work_id = worker.claim_next_work(Int32(stream))
        layout = self._readiness.fields[0]
        mapping = self._task_mapping_state
        relay_stream = stream < 2 * getattr(self, "macro_count", 1) if getattr(self, "macro_batches", False) else stream < 2
        # The cursor accumulates FULL physical rows/ready slots, but its work
        # interval counts only this domain. It never rewinds across experts.
        while work_id >= cursor.expert_tile_end and cursor.expert_idx + Int32(1) < Int32(self.expert_count):
            cursor = _advance_phase_cursor(cursor, mapping)
            tiles = layout[cursor.expert_idx, Int32(1 if relay_stream else 0)]
            if cutlass.const_expr(getattr(self, "macro_batches", False)):
                target_group = stream // 2 + 1 if relay_stream else 0
                if cursor.expert_idx // Int32(self.expert_count // (getattr(self, "macro_count", 2) + 1)) != Int32(target_group):
                    tiles = Int32(0)
            cursor.expert_tile_end = cursor.expert_tile_start + tiles * Int32(cursor.blocks_per_token_block)
        tile = make_fc12_done_tile(True)
        valid = work_id < cursor.expert_tile_end
        if valid:
            physical_id = work_id
            if cutlass.const_expr(relay_stream):
                physical_id = physical_id + layout[cursor.expert_idx, Int32(0)] * Int32(cursor.blocks_per_token_block)
            tile = _decode_phase_work_id(physical_id,
                Int32(BlockPhase.Linear2 if stream % 2 == 0 else BlockPhase.Linear1),
                (Int32(0), Int32(0), Int32(0)), cursor, mapping)
        return tile, valid, cursor, worker

    @cute.jit
    def gen_next_work(self):
        queues = self._queues
        worker = self._work_id_worker
        result = make_fc12_done_tile(True)
        resolved = Boolean(False)
        while not resolved:
            all_exhausted = Boolean(True)
            for stream in cutlass.range_constexpr(getattr(self, "stream_count", 4)):
                cursor, candidate, held, exhausted = queues.fields[stream].fields
                if not held and not exhausted:
                    candidate, valid, cursor, worker = self._claim(stream, cursor, worker)
                    held = valid
                    exhausted = not valid
                all_exhausted = all_exhausted & exhausted
                ready = Boolean(False)
                if held and not resolved:
                    slot = candidate.cumulative_token_block_count + candidate.tile_n_idx
                    _, input_ready, fc1_done, issued = self._readiness.fields
                    if cutlass.const_expr(stream % 2 == 1):
                        ready = cute.arch.load(input_ready + slot, Int32, sem="acquire", scope="gpu") >= candidate.valid_tokens_in_cta_tile
                    else:
                        published = cute.arch.load(issued + slot * Int32(32), Int32, sem="acquire", scope="gpu")
                        done = cute.arch.load(fc1_done + slot, Int32, sem="acquire", scope="gpu")
                        ready = (published >= Int32(self.blocks_fc1)) & (done >= Int32(self.blocks_fc1))
                    ready = cute.arch.shuffle_sync(Int32(ready), Int32(0)) != Int32(0)
                    if ready:
                        result = candidate
                        held = Boolean(False)
                        resolved = Boolean(True)
                queues = _QueueState([_QueueState([cursor, candidate, held, exhausted]) if i == stream
                                      else queues.fields[i] for i in range(getattr(self, "stream_count", 4))])
            if all_exhausted:
                resolved = Boolean(True)
            if not resolved:
                nanosleep(200)
        self._queues = queues
        self._work_id_worker = worker
        return result

    @cute.jit
    def mark_issued(self, tile):
        if tile.phase == Int32(BlockPhase.Linear1):
            if cute.arch.thread_idx()[0] % Int32(32) == Int32(0):
                slot = tile.cumulative_token_block_count + tile.tile_n_idx
                cute.arch.atomic_add(self._readiness.fields[3] + slot * Int32(32), Int32(1), sem="release", scope="gpu")

    @cute.jit
    def produce_tail(self):
        # CuTeDSL resolves zero-argument super from type(self). The upstream
        # PhaseInterleaved tail therefore recurses when inherited here; keep
        # its transport drain and work-ID release as explicit steps.
        self._pipeline.producer_tail(self._producer_state)
        self._work_id_worker.produce_tail()

    def __extract_mlir_values__(self):
        values = super().__extract_mlir_values__()
        for name in ("_queues", "_readiness"):
            if hasattr(self, name):
                values.extend(extract_mlir_values(getattr(self, name)))
        return values

    def __new_from_mlir_values__(self, values):
        count = len(super().__extract_mlir_values__())
        result = super().__new_from_mlir_values__(values[:count])
        for name in ("stream_count", "macro_batches", "macro_count"):
            setattr(result, name, getattr(self, name))
        for name in ("_queues", "_readiness"):
            if hasattr(self, name):
                field = getattr(self, name)
                size = len(extract_mlir_values(field))
                setattr(result, name, new_from_mlir_values(field, values[count:count + size]))
                count += size
        assert count == len(values)
        return result
