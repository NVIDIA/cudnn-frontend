# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Memory policy and local, preallocation W4A8 training estimates."""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch

from ._types import MoeEpTrainingSavedState


@dataclass(frozen=True, kw_only=True)
class MoeEpW4A8MemoryPolicy:
    """Lossless checkpoint policy. One WGrad slot serializes consumers. Larger depths pipeline successive windows."""

    recompute_fc1: bool = True
    route_window_size: int | None = None
    fc1_ring_slots: int | None = None
    dgrad_ring_slots: int | None = 0
    recycle_wgrad: bool = False
    wgrad_ring_slots: int = 1

    def __post_init__(self):
        if type(self.recompute_fc1) is not bool:
            raise TypeError("recompute_fc1 must be a bool")
        if type(self.wgrad_ring_slots) is not int or self.wgrad_ring_slots < 1:
            raise ValueError("wgrad_ring_slots must be a positive integer")
        if self.wgrad_ring_slots > 1 and (not self.recompute_fc1 or self.route_window_size == 0):
            raise ValueError("the WGrad pipeline requires recompute_fc1=True and route windows")
        if type(self.recycle_wgrad) is not bool:
            raise TypeError("recycle_wgrad must be a bool")
        if self.recycle_wgrad and not self.recompute_fc1:
            raise ValueError("WGrad recycling requires recompute_fc1=True")
        for name in ("route_window_size", "fc1_ring_slots", "dgrad_ring_slots"):
            value = getattr(self, name)
            if value is not None and (type(value) is not int or value < 0):
                raise ValueError(f"{name} must be None or a non-negative integer")
        if self.route_window_size and not self.recompute_fc1:
            raise ValueError("route windows require recompute_fc1=True")


def resolve_policy(policy, recompute, window):
    if policy is None:
        return None
    if recompute is not False or window is not None:
        raise ValueError("use memory_policy or the individual checkpoint settings")
    if isinstance(policy, str) and policy in ("compact", "pipelined"):
        return MoeEpW4A8MemoryPolicy(dgrad_ring_slots=None, recycle_wgrad=True, wgrad_ring_slots=2 if policy == "pipelined" else 1)
    if isinstance(policy, str) and policy in ("full", "balanced"):
        return MoeEpW4A8MemoryPolicy(recompute_fc1=policy == "balanced")
    if not isinstance(policy, MoeEpW4A8MemoryPolicy):
        raise ValueError("memory_policy must be 'full', 'balanced', 'compact', 'pipelined' or MoeEpW4A8MemoryPolicy")
    return policy


@dataclass(frozen=True)
class MoeEpW4A8MemoryPlan:
    """Immutable per-rank layout. Byte counts exclude compilation caches, allocator rounding, transport heaps and optimizer state."""

    ep_size: int
    experts_per_rank: int
    recompute_fc1: bool
    receive_capacity: int
    route_window_size: int
    physical_recv_pool_rows: int
    max_windows: int
    fc1_ring_slots: int
    dgrad_optimization: str
    overflow_policy: str
    buffers: tuple[tuple[str, int], ...]
    saved_per_forward_bytes: int
    gradient_bytes: int
    dgrad_ring_slots: int = 0
    recycled_wgrad_bytes: int = 0
    wgrad_ring_slots: int = 1
    wgrad_slot_bytes: int = 0
    symmetric_backend: str = "nvshmem"

    @property
    def workspace_bytes(self) -> int:
        """Reusable storage paid once for a serialized group of like layers."""
        return sum(size for name, size in self.buffers if name not in ("masters", "packed_weights", "weight_scales"))

    def shared_resident_bytes(self, layers: int) -> int:
        """Total resident bytes for identically configured layers sharing one workspace."""
        if type(layers) is not int or layers < 1:
            raise ValueError("layers must be a positive integer")
        return self.workspace_bytes + layers * (self.resident_bytes - self.workspace_bytes)

    @property
    def resident_bytes(self) -> int:
        """Masters, both native orientations and reusable local and symmetric buffers."""
        return sum(size for _, size in self.buffers)


@dataclass(frozen=True)
class _WgradSlot:
    """Replay and dW2 views for one slot. The two phases have disjoint lifetimes."""

    preact: int
    data: int
    scales: int

    @classmethod
    def from_contracts(cls, contracts):
        def size(name):
            shape, _, dtype, alignment = contracts[name]
            nbytes = math.prod(shape) * dtype.itemsize
            if nbytes % 128 or alignment > 128:
                raise ValueError("WGrad recycling requires aligned dense planes")
            return nbytes

        return cls(size("fc1_preact"), size("fc2_b"), size("fc2_sfb"))

    @property
    def nbytes(self):
        return max(self.preact, self.data + self.scales)

    def allocate(self, contracts, device):
        storage = torch.empty(self.nbytes, dtype=torch.uint8, device=device)

        def plane(name, offset, length):
            shape, stride, dtype, _ = contracts[name]
            return storage.narrow(0, offset, length).view(dtype).as_strided(shape, stride)

        # FC1 replay -> dGLU reads preact -> grad_y2_col_quant writes
        # data/SF -> grouped dW2 reads them -> next replay. These are
        # separate launches on one stream, including in the graph loop.
        return dict(
            fc1_preact=plane("fc1_preact", 0, self.preact),
            fc2_b=plane("fc2_b", 0, self.data),
            fc2_sfb=plane("fc2_sfb", self.data, self.scales),
        )


def describe_memory(state, dtype, recompute, capacity, recycle_wgrad=False, wgrad_ring_slots=1):
    from ._megamoe_backend._workspace import BufferLayout
    from ._w4a8_windows import RouteWindows

    resolved = state.resolved_config
    config = resolved.public_config
    ep = resolved.topology.ep_size
    e = resolved.topology.experts_per_rank
    model = config.model
    t = config.parallel.max_tokens_per_rank
    limit = resolved.receive_capacity.training_logical_route_capacity
    rows = resolved.receive_capacity.physical_recv_pool_rows
    contracts = state.public_requirements()
    elements = 3 * e * model.hidden_size * model.intermediate_size
    buffers = {"masters": elements * dtype.itemsize, "packed_weights": elements, "weight_scales": 2 * elements // 32, "beta": state.beta.nbytes}
    for space in ("local", "symmetric"):
        regions = getattr(state.requirements, space + "_regions")
        for region in regions:
            buffers[region.name] = region.nbytes
        buffers[space + ".alignment"] = BufferLayout.build(regions).total_bytes - sum(r.nbytes for r in regions)

    def size(name):
        shape, _, typ, _ = contracts[name]
        return math.prod(shape) * typ.itemsize

    for name in ("fc1_b", "fc1_sfb", "fc2_a", "fc2_sfa", "fc2_b", "fc2_sfb"):
        buffers["inline." + name] = size(name)
    record = {n: size(n) for n in MoeEpTrainingSavedState._fields}
    saved = sum(record.values())
    if recompute:
        buffers.update({"replay." + n: val for n, val in record.items()})
        saved = 0
    recycled = 0
    if recycle_wgrad:
        slot = _WgradSlot.from_contracts(contracts)
        recycled = sum(buffers.pop(n) for n in ("replay.fc1_preact", "inline.fc2_b", "inline.fc2_sfb")) - slot.nbytes
        buffers["window.wgrad_slot"] = slot.nbytes
    slot_bytes = sum(size for name, size in buffers.items() if name.startswith(("inline.", "replay.")) or name == "window.wgrad_slot")
    passes = 1
    if limit < capacity:
        windows = RouteWindows(config, limit, torch.device("meta"))
        passes = windows.chunks
        for name, tensor in vars(windows).items():
            if isinstance(tensor, torch.Tensor):
                buffers["window." + name] = tensor.nbytes
        buffers.update({"window.output": size("output"), "window.dprob": size("dprob"), "window.expert_tables": 3 * e * 8})
        saved = windows.prefix.nbytes

    depth = min(wgrad_ring_slots, passes)
    if depth > 1:
        buffers["window.additional_wgrad_slots"] = slot_bytes * (depth - 1)
        buffers["window.slot_schedule"] = depth * torch.long.itemsize + (depth + 2) * torch.bool.itemsize
    overflow = "full"
    if limit < capacity:
        overflow = "window"
    elif capacity < ep * t * model.top_k:
        overflow = "drop" if config.parallel.drop_on_overflow else "error"
    return MoeEpW4A8MemoryPlan(
        ep_size=ep,
        experts_per_rank=e,
        recompute_fc1=recompute,
        receive_capacity=capacity,
        route_window_size=limit,
        physical_recv_pool_rows=rows,
        max_windows=passes,
        fc1_ring_slots=state.forward_prepared.config.fc1_ring_slots or 0,
        dgrad_optimization=config.training_backward_tuning.dgrad_optimization,
        overflow_policy=overflow,
        buffers=tuple(buffers.items()),
        saved_per_forward_bytes=saved,
        gradient_bytes=buffers["masters"],
        dgrad_ring_slots=state.backward_prepared.config.dgrad_ring_slots or 0,
        recycled_wgrad_bytes=recycled * depth,
        wgrad_ring_slots=depth,
        wgrad_slot_bytes=slot_bytes,
        symmetric_backend=config.parallel.training_symmetric_backend,
    )
