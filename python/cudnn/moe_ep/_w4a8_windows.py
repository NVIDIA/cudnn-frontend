# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Lossless device-scheduled token windows for W4A8 activation checkpointing."""

from __future__ import annotations

from contextlib import suppress
from copy import copy
from dataclasses import dataclass, replace
from weakref import finalize

import torch
import torch.distributed as dist

from ._contracts import training_preflight
from ._megamoe_backend.mxfp8._compile import prepare_kernel
from ._megamoe_backend.mxfp8._training_execute import launch_training_backward, launch_training_forward, launch_training_wgrad
from ._megamoe_backend.mxfp8._training_wgrad import assemble_training_wgrad_operands
from ._types import (
    MoeEpTrainingBackwardOutputs,
    MoeEpTrainingDiscreteWgradOutputs,
    MoeEpTrainingForwardOutputs,
    MoeEpTrainingSavedState,
    MoeEpTrainingWgradOutputs,
)
from ._validation import validate_training_expert_ids, validate_training_input, validate_training_non_aliasing, validate_training_wgrad_outputs


class RouteWindows:
    """Fit whole source tokens, including every top-k choice, into each window.

    Each chunk fits even if every source sends every route to one destination.
    A single small EP sum produces identical cumulative loads on all ranks.
    Greedily consume as many contiguous chunks as will fit every receiver.
    Empty chunks (including different input lengths per rank) need no special
    case. The maximum number of launches is the number of chunks.
    """

    def __init__(self, config, capacity, device):
        group = config.parallel.ep_group
        if group is not None and (not dist.is_available() or not dist.is_initialized()):
            raise RuntimeError("ep_group requires an initialized torch.distributed process group")
        world = dist.get_world_size(group) if group is not None else 1
        k = config.model.top_k
        tokens = config.parallel.max_tokens_per_rank
        chunk = capacity // (world * k)
        if chunk < 1:
            raise ValueError("one route window must hold at least one complete token from each rank")
        self.chunks = (tokens + chunk - 1) // chunk
        self.capacity = capacity
        self.local_experts = config.model.num_experts // world
        self.group = group
        self.chunk_ids = (torch.arange(tokens, device=device) // chunk).view(-1, 1)
        self.routes = torch.empty((tokens, k), device=device, dtype=torch.int32)
        self.bin_offsets = self.chunk_ids * world
        self.bins = torch.empty_like(self.routes, dtype=torch.long)
        self.counts = torch.empty_like(self.routes)
        self.prefix = torch.empty((self.chunks + 1, world), device=device, dtype=torch.int32)
        # A rank prefix can approach the int32 route limit. Compare
        # differences rather than overflowing prefix[start] + capacity.
        self.base = torch.empty_like(self.prefix[:1])
        self.loads = torch.empty_like(self.prefix[1:])
        self.fits = torch.empty_like(self.prefix[1:], dtype=torch.bool)
        self.valid = torch.empty(self.chunks, dtype=torch.bool, device=device)
        # A conditional child graph is captured on a driver stream outside
        # the parent graph's allocator pool. Never capture temporary cast
        # storage here. empty_cache() can release it before the next replay.
        self.valid_count = torch.empty_like(self.valid, dtype=torch.long)
        self.start = torch.empty(1, dtype=torch.long, device=device)
        self.stop = torch.empty_like(self.start)
        self.more = torch.empty(1, dtype=torch.bool, device=device)
        self.active = torch.empty((tokens, 1), dtype=torch.bool, device=device)
        self.before_end = torch.empty_like(self.active)
        self.invalid = torch.full((), -1, dtype=torch.int32, device=device)

    def schedule(self, ids):
        # The staging kernel fills the inactive capacity tail with -1.
        torch.ge(ids, 0, out=self.counts)
        self.bins.copy_(ids).clamp_min_(0).div_(self.local_experts, rounding_mode="floor").add_(self.bin_offsets)
        self.prefix.zero_()
        self.prefix[1:].view(-1).scatter_add_(0, self.bins.flatten(), self.counts.flatten())
        if self.group is not None:
            dist.all_reduce(self.prefix, group=self.group)
        self.prefix.cumsum_(0)
        # Each outstanding autograd record owns its schedule. All other
        # routing storage can be shared by serialized layer invocations.
        return self.prefix.clone()

    def next_stop(self, start, end):
        torch.index_select(self.prefix, 0, start, out=self.base)
        torch.sub(self.prefix[1:], self.base, out=self.loads)
        torch.le(self.loads, self.capacity, out=self.fits)
        torch.all(self.fits, 1, out=self.valid)
        # Prefixes before start also fit, so the count is the absolute end.
        self.valid_count.copy_(self.valid)
        torch.sum(self.valid_count, dim=0, keepdim=True, out=end)

    def advance(self, ids, end=None):
        self.start.copy_(self.stop)
        if end is None:
            self.next_stop(self.start, self.stop)
        else:
            self.stop.copy_(end)
        torch.lt(self.stop, self.chunks, out=self.more)
        torch.ge(self.chunk_ids, self.start, out=self.active)
        torch.lt(self.chunk_ids, self.stop, out=self.before_end)
        self.active.logical_and_(self.before_end)
        torch.where(self.active, self.routes, self.invalid, out=ids)


@dataclass(frozen=True)
class _WindowSlot:
    record: MoeEpTrainingForwardOutputs | None
    out: MoeEpTrainingBackwardOutputs

    def operands(self):
        return assemble_training_wgrad_operands(
            fc1_a=self.record.fc1_a,
            fc1_sfa=self.record.fc1_sfa,
            expert_offsets=self.record.expert_offsets,
            valid_route_counts=self.record.valid_route_counts,
            backward=self.out,
        )


class _WgradRing:
    """Capture a bounded producer pipeline and one ordered WGrad consumer.

    Only the producer uses dispatch, replay and DGrad scratch. Only the
    consumer uses the grouped-GEMM descriptors and writes weight gradients.
    Both use the slot's private operands, offsets and scale planes.
    """

    def __init__(self, slots, device):
        from ._route_conditions import RouteConditions

        self.device = torch.device(device)
        self.slots = slots
        self.ends = tuple(torch.empty(1, device=device, dtype=torch.long) for _ in slots)
        self.valid = tuple(torch.empty(1, device=device, dtype=torch.bool) for _ in slots)
        self.partial = torch.empty_like(self.valid[0])
        self.drain = torch.empty_like(self.partial)
        self.branch = RouteConditions(device)

    def close(self):
        self.branch.close()

    def capture(self, loop, windows, produce, consume):
        from ._route_conditions import CaptureDependencies

        depth = len(self.slots)

        def trip(first):
            # Plan the boundaries without changing the producer cursor. Empty
            # suffixes stay at chunks. All ranks see the same prefix table.
            start = windows.stop
            for valid, end in zip(self.valid, self.ends):
                torch.lt(start, windows.chunks, out=valid)
                windows.next_stop(start, end)
                start = end

            # Keep the two chains in the SAME conditional body. Independent
            # IF nodes may serialize even with no edges between them.
            full = self.valid[-1]
            with self.branch.if_true(full):
                edges = CaptureDependencies(self.device)
                consumed = ()
                for i, slot in enumerate(self.slots):
                    ready = edges.current()
                    edges.resume(ready + consumed)
                    consume(slot, first and i == 0)
                    consumed = edges.current()
                    if i == 0:
                        retired = consumed
                    nxt = (i + 1) % depth
                    # The refill of slot zero waits for both its last reader
                    # and the previous producer. Other slots started free.
                    edges.resume(ready + retired if nxt == 0 else ready)
                    produce(self.slots[nxt], self.ends[i])
                edges.resume(edges.current() + consumed)

            # A short final trip has fewer than depth successors. Pair each
            # valid successor with a consumer, then retire the last slot once.
            torch.logical_not(full, out=self.partial)
            for i, slot in enumerate(self.slots):
                if i + 1 < depth:
                    torch.logical_and(self.partial, self.valid[i], out=self.drain)
                    with self.branch.if_true(self.drain):
                        edges = CaptureDependencies(self.device)
                        ready = edges.current()
                        consume(slot, first and i == 0)
                        done = edges.current()
                        edges.resume(ready)
                        produce(self.slots[i + 1], self.ends[i])
                        edges.resume(edges.current() + done)
                torch.logical_not(self.valid[i], out=self.drain)
                if i:
                    self.drain.logical_and_(self.valid[i - 1])
                with self.branch.if_true(self.drain):
                    consume(slot, first and i == 0, concurrent=False)

        trip(True)
        with loop.while_true(self.valid[-1]) as update:
            trip(False)
            update()


def _concurrent_producers(resolved, replay, backward):
    """Partition resident clusters with WGrad, preserving the original workspace ABI."""
    from ._megamoe_backend.mxfp8._backward_compile import prepare_backward_kernel

    def partition(plan):
        config = plan.config
        # All metadata-push CTAs must fit concurrently, even at high EP.
        # Keep user-specified scheduler hints and full-size router grids.
        clusters = plan.launch_cluster_count // 2
        if config.group_hint != plan.launch_cluster_count or clusters * config.cluster_size < plan.kernel.token_comm.router_grid_cta_count:
            return config
        return replace(config, launch_cluster_count=clusters, group_hint=clusters)

    # The first window keeps the full producer grid. Reuse its allocation
    # and metadata views. If a smaller grid changes the layout, retain the
    # original kernel for that phase instead of moving scratch or metadata.
    shared_bwd = prepare_backward_kernel(resolved, partition(backward), backward.device, architecture=backward.architecture)
    if shared_bwd.workspace_requirements != backward.workspace_requirements or shared_bwd.local_workspace_zero_bytes != backward.local_workspace_zero_bytes:
        shared_bwd = backward
    shared_replay = prepare_kernel(
        resolved, partition(replay), replay.device, architecture=replay.architecture, backward_state_bytes=backward.local_workspace_zero_bytes
    )
    if (
        shared_replay.workspace_requirements != replay.workspace_requirements
        or shared_replay.col_quant_sizes_offset != replay.col_quant_sizes_offset
        or shared_replay.backward_state_offset != replay.backward_state_offset
        or shared_replay.local_workspace_zero_bytes != replay.local_workspace_zero_bytes
    ):
        shared_replay = replay
    return shared_replay, shared_bwd


class _NonPoolStreamHandle:
    """Single shared owner for one non-pool stream so bound layers never double-release."""

    def __init__(self, device, raw_stream, torch_stream):
        from ._route_conditions import release_non_pool_stream

        self.raw = raw_stream
        self.stream = torch_stream
        self._release = finalize(self, release_non_pool_stream, device, raw_stream)
        self._release.atexit = False

    def close(self):
        self._release()


class TrainingPlan:
    """Plan the route loop and its optional concurrent WGrad consumer."""

    def __init__(self, state, io, *, recompute, windowed, recycle_wgrad=False, wgrad_ring_slots=1):
        self.state = state
        self.config = state.resolved_config.public_config
        self.recompute = recompute
        self.requirements = state.public_requirements()
        device = state.device
        self.execution = state.views(token_count=self.config.parallel.max_tokens_per_rank)
        self.io = io
        self.ids = self.execution.scratch.routing_topk_idx
        self.scores = self.execution.scratch.routing_topk_weights
        base = state.forward_prepared

        def variant(mode):
            plan = prepare_kernel(
                state.resolved_config,
                replace(base.config, fc1_pass=mode),
                device,
                architecture=base.architecture,
                backward_state_bytes=state.backward_prepared.local_workspace_zero_bytes,
            )
            if (
                plan.workspace_requirements != base.workspace_requirements
                or plan.col_quant_sizes_offset != base.col_quant_sizes_offset
                or plan.backward_state_offset != base.backward_state_offset
                or plan.local_workspace_zero_bytes != base.local_workspace_zero_bytes
            ):
                raise RuntimeError("checkpoint passes must share the training workspace ABI")
            return plan

        self.forward_plan = variant("checkpoint") if recompute else base
        self.replay_plan = variant("recompute") if recompute else None
        self.primary = self._slot(recompute, recycle_wgrad)
        self.record, self.out = self.primary.record, self.primary.out
        self.ring = None
        self.windows = None
        self.graphs = {}
        if windowed:
            from ._route_conditions import RouteConditions, acquire_non_pool_stream

            self.windows = RouteWindows(self.config, state.resolved_config.receive_capacity.training_logical_route_capacity, device)
            self.result = self._allocate("output")
            self.dp = self._allocate("dprob")
            experts = state.resolved_config.topology.experts_per_rank
            self.expert = torch.arange(experts, dtype=torch.int64, device=device)
            self.tables = tuple(torch.empty_like(self.expert) for _ in range(2))
            self.conditions = RouteConditions(device)
            raw_stream, torch_stream = acquire_non_pool_stream(device)
            self._stream_handle = _NonPoolStreamHandle(device, raw_stream, torch_stream)
            self.raw, self.stream = self._stream_handle.raw, self._stream_handle.stream

            depth = min(wgrad_ring_slots, self.windows.chunks)
            if depth > 1:
                slots = (self.primary, *(self._slot(recompute, recycle_wgrad) for _ in range(depth - 1)))
                self.ring = _WgradRing(slots, device)
                self.concurrent_replay, self.concurrent_backward = _concurrent_producers(state.resolved_config, self.replay_plan, state.backward_prepared)

    def _slot(self, recompute, recycle_wgrad):
        planes = {}
        if recycle_wgrad:
            from ._w4a8_memory import _WgradSlot

            planes = _WgradSlot.from_contracts(self.requirements).allocate(self.requirements, self.state.device)
        record = self._record(planes) if recompute else None
        inline_operands = {
            name: planes[name] if name in planes else self._allocate(name) for name in ("fc1_b", "fc1_sfb", "fc2_a", "fc2_sfa", "fc2_b", "fc2_sfb")
        }
        out = MoeEpTrainingBackwardOutputs(grad_activation=self.io["grad_activation"], dprob=self.io["dprob"], **inline_operands)
        return _WindowSlot(record, out)

    def _allocate(self, name):
        shape, stride, dtype, _ = self.requirements[name]
        return torch.empty_strided(shape, stride, dtype=dtype, device=self.state.device)

    def _record(self, planes=None):
        saved = {n: planes[n] if planes is not None and n in planes else self._allocate(n) for n in MoeEpTrainingSavedState._fields}
        return MoeEpTrainingForwardOutputs(output=self.io["output"], **saved)

    def bind_layer(self):
        # Captured tails embed this layer's native weight pointers. Share
        # all storage and streams, but never share these graph executables.
        binding = copy(self)
        binding.graphs = {}
        return binding

    def release_graphs(self):
        for graph in self.graphs.values():
            graph.reset()
        self.graphs.clear()

    def close(self):
        if self.windows is not None:
            self.release_graphs()
            if self.ring is not None:
                self.ring.close()
            self.conditions.close()
            self._stream_handle.close()
            self.windows = None

    def validate_batch(self, value, idx, probs):
        if not isinstance(value, torch.Tensor):
            raise TypeError(f"MoeEpW4A8 requires a plain BF16 or FP32 torch.Tensor, got {type(value).__name__}")
        validate_training_input(
            self.state.resolved_config,
            "forward",
            value,
            idx,
            probs,
            device=self.state.device,
            validate_expert_ids=self.config.validation_mode == "strict",
        )

    def _stage(self, value, idx, probs, *, backward=False):
        prefix = "backward" if backward else "forward"
        self.state.stager.stage(value, idx, probs, self.io[prefix + "_input"], self.io[prefix + "_input_scale"], self.ids, self.scores)

    def _run_forward(self, weights, record=None, *, cold_start=None):
        return launch_training_forward(
            self.state,
            self.execution,
            self.io["forward_input"],
            self.ids,
            self.scores,
            weights=weights,
            out=record,
            prepared=self.forward_plan,
            staged=True,
            cold_start=cold_start,
        )

    def _run_backward(self, weights, dest, layouts, accumulate, saved=None, slot=None, *, warm=False, cold_start=None):
        concurrent = slot is not None
        slot = self.primary if slot is None else slot
        if self.recompute:
            launch_training_forward(
                self.state,
                self.execution,
                self.io["forward_input"],
                self.ids,
                self.scores,
                weights=weights.forward,
                out=slot.record,
                prepared=self.concurrent_replay if concurrent else self.replay_plan,
                prewarm=self.concurrent_replay if warm else None,
                cold_start=cold_start,
                staged=True,
            )
            if cold_start is not None:
                cold_start.enter_context(training_preflight(self.state.resolved_config, device=self.state.device, stage="first W4A8 DGrad"))
            saved = slot.record.saved_state()
        dx, dp, operands = launch_training_backward(
            self.state,
            self.execution,
            self.io["backward_input"],
            self.ids,
            self.scores,
            weights=weights.backward,
            out=slot.out,
            caller_tensors=None,
            prepared=self.concurrent_backward if concurrent else None,
            prewarm=self.concurrent_backward if warm else None,
            cold_start=cold_start,
            **saved._asdict(),
            staged=True,
        )
        if dest is not None:
            launch_training_wgrad(self.state, self.execution, operands, out=dest, dense_layouts=layouts, accumulate=accumulate)
        return dx, dp, operands

    def _tail(self, key, body):
        # Every address used in the conditional graph belongs to the plan or
        # the layer's fixed native cache. Rebind gradients through expert
        # tables. Neither live token counts nor external pointers key a graph.
        def capture():
            with self.conditions.while_true(self.windows.more) as update:
                self.windows.advance(self.ids)
                body()
                update()

        self._graph(key, capture)

    def _graph(self, key, capture):
        if torch.cuda.is_current_stream_capturing():
            capture()
            return
        graph = self.graphs.get(key)
        if graph is None:
            graph = torch.cuda.CUDAGraph()
            exc_raised = False
            with torch.cuda.stream(self.stream):
                graph.capture_begin(capture_error_mode="thread_local")
                try:
                    capture()
                except BaseException:
                    exc_raised = True
                    raise
                finally:
                    try:
                        graph.capture_end()
                    except Exception:
                        if not exc_raised:
                            raise
                    if exc_raised:
                        with suppress(Exception):
                            graph.reset()
            self.graphs[key] = graph
        graph.replay()

    def _begin(self):
        self.windows.routes.copy_(self.ids)
        self.windows.stop.zero_()
        self.windows.advance(self.ids)

    def forward(self, x, idx, probs, weights, *, cold_start=None):
        with torch.cuda.device(self.state.device):
            if self.config.validation_mode == "async":
                validate_training_expert_ids(self.state.resolved_config, idx)
            self._stage(x, idx, probs)
            record = None if self.recompute else self._record()
            if cold_start is not None:
                # Finish staging on all ranks before reducing route counts.
                cold_start.close()
            if self.windows is not None:
                schedule = self.windows.schedule(self.ids)
            if cold_start is not None:
                cold_start.enter_context(training_preflight(self.state.resolved_config, device=self.state.device, stage="first W4A8 forward compilation"))
            if self.windows is None:
                output = self._run_forward(weights, record, cold_start=cold_start)
                return output[: len(x)], (x,) if self.recompute else tuple(record.saved_state())
            self._begin()
            self.result.copy_(self._run_forward(weights, cold_start=cold_start))

            def body():
                torch.where(self.windows.active, self._run_forward(weights), self.result, out=self.result)

            self._tail("forward", body)
            return self.result[: len(x)], (x, schedule)

    def backward(self, idx, probs, dy, tensors, weights, gradients, accumulate, *, cold_start=None):
        with torch.cuda.device(self.state.device):
            validate_training_input(self.state.resolved_config, "backward", dy, idx, probs, device=self.state.device, validate_expert_ids=False)
            saved = None if self.recompute else MoeEpTrainingSavedState(*tensors)
            dest = layouts = None
            if gradients is not None:
                dest = MoeEpTrainingWgradOutputs(gradients[0].mT, gradients[1].mT)
                layouts = validate_training_wgrad_outputs(self.state.resolved_config, dest, device=self.state.device)
                validate_training_non_aliasing(
                    dict(idx=idx, probs=probs, dw1=dest.fc1, dw2=dest.fc2, **({"x": tensors[0]} if self.recompute else saved._asdict()))
                )
                validate_training_non_aliasing(dict(dy=dy, dw1=dest.fc1, dw2=dest.fc2))
            if self.recompute:
                self._stage(tensors[0], idx, probs)
            self._stage(dy, idx, probs, backward=True)
            if self.windows is None:
                dx, dp, _ = self._run_backward(weights, dest, layouts, accumulate, saved, cold_start=cold_start)
                return dx[: len(idx)], dp[: len(idx)]
            self.windows.prefix.copy_(tensors[1])
            self._begin()
            pipeline = self.ring is not None and dest is not None
            # Compile both grids with the same stable operand layouts before
            # capturing conditional branches, even for a one-window warmup.
            warm = pipeline and ("pipeline", dest.fc1.dtype, accumulate) not in self.graphs and not torch.cuda.is_current_stream_capturing()
            dx, dp, operands = self._run_backward(weights, None if pipeline else dest, layouts, accumulate, warm=warm, cold_start=cold_start)
            self.result.copy_(dx)
            self.dp.copy_(dp)
            tail_dest = None
            dtype = None
            if dest is not None:
                dtype = dest.fc1.dtype
                for g, ptrs in zip(gradients, self.tables):
                    torch.mul(self.expert, g.stride(0) * g.element_size(), out=ptrs)
                    ptrs.add_(g.data_ptr())
                tail_dest = MoeEpTrainingDiscreteWgradOutputs(*self.tables, dtype)
                if pipeline:
                    self._pipeline(weights, tail_dest, accumulate)
                    return self.result[: len(idx)], self.dp[: len(idx)]
                if ("backward", dtype) not in self.graphs and not torch.cuda.is_current_stream_capturing():
                    launch_training_wgrad(self.state, self.execution, operands, out=tail_dest, dense_layouts=None, accumulate=True, compile_only=True)

            def body():
                dx, dp, _ = self._run_backward(weights, tail_dest, None, True)
                torch.where(self.windows.active, dx, self.result, out=self.result)
                torch.where(self.windows.active, dp, self.dp, out=self.dp)

            self._tail(("backward", dtype), body)
            return self.result[: len(idx)], self.dp[: len(idx)]

    def _pipeline(self, weights, dest, accumulate):
        key = ("pipeline", dest.dtype, accumulate)
        if key not in self.graphs and not torch.cuda.is_current_stream_capturing():
            for add in (True,) if accumulate else (False, True):
                for concurrent in (True, False):
                    launch_training_wgrad(
                        self.state,
                        self.execution,
                        self.primary.operands(),
                        out=dest,
                        dense_layouts=None,
                        accumulate=add,
                        compile_only=True,
                        concurrent=concurrent,
                    )

        def produce(slot, end):
            self.windows.advance(self.ids, end)
            dx, dp, _ = self._run_backward(weights, None, None, False, slot=slot)
            torch.where(self.windows.active, dx, self.result, out=self.result)
            torch.where(self.windows.active, dp, self.dp, out=self.dp)

        def consume(slot, first, *, concurrent=True):
            launch_training_wgrad(
                self.state, self.execution, slot.operands(), out=dest, dense_layouts=None, accumulate=accumulate or not first, concurrent=concurrent
            )

        self._graph(key, lambda: self.ring.capture(self.conditions, self.windows, produce, consume))
