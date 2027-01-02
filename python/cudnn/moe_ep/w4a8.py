# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""PyTorch ownership and autograd for contiguous W4A8 MegaMoE training."""

from __future__ import annotations

from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass, replace
from functools import wraps
import math
from typing import Callable, Iterator, Literal, TypeVar
import weakref

import torch
from torch.autograd.function import once_differentiable

from ._config import MoeEpConfig, MoeEpFc1WeightLayout, MoeEpModelConfig, _required_padded_rows
from ._contracts import first_w4a8_launch, gather_training_preflight, training_preflight
from ._types import (
    MoeEpNativeWeightStorageMode,
    MoeEpTrainingSavedState,
    MoeEpW4A8Weights,
    MoeFormat,
)
from ._validation import validate_readonly_against_outputs, validate_training_forward_state, validate_training_non_aliasing
from ._w4a8_checkpoint import CANONICAL, CHECKPOINT_VERSION, NATIVE, convert_fc1, upgrade_legacy
from ._w4a8_memory import MoeEpW4A8MemoryPlan, MoeEpW4A8MemoryPolicy, describe_memory, resolve_policy
from .api import MoeEp

_Result = TypeVar("_Result")
_CAPTURE_LAYER = ContextVar("moe_ep_capture_layer", default=None)


@dataclass
class _Accumulation:
    buffers: tuple[torch.Tensor, torch.Tensor]
    accumulate: bool
    written: bool = False


@dataclass(frozen=True)
class _MasterVersion:
    parameter: weakref.ReferenceType
    version: int
    address: int
    dtype: torch.dtype

    @classmethod
    def read(cls, p):
        return cls(weakref.ref(p), p._version, p.data_ptr(), p.dtype)

    def matches(self, p):
        return self.parameter() is p and self.version == p._version and self.address == p.data_ptr() and self.dtype == p.dtype


def _capture_id(device):
    return _capture_id_on_stream(torch.cuda.current_stream(device))


def _capture_id_on_stream(stream):
    from ..frost.capture import capture_state

    capturing, capture_id = capture_state(stream.cuda_stream)
    if capturing and capture_id is None:
        raise RuntimeError("invalid CUDA graph capture")
    return capture_id


def _training_plan(config: MoeEpConfig, recompute: bool, window: int | None) -> tuple[MoeEpConfig, int | None]:
    """Resolve physical storage separately from the public logical route guarantee."""
    if type(recompute) is not bool:
        raise TypeError("recompute_fc1 must be a bool")
    if window is not None and (type(window) is not int or window < 0):
        raise ValueError("route_window_size must be None or a non-negative route count")
    if window and not recompute:
        raise ValueError("route windows require recompute_fc1=True")
    plan = replace(config, data_path=replace(config.data_path, fc1_weight_layout=NATIVE))
    if not recompute:
        return plan, None
    if config.training_forward_tuning.scheduling != "phase_interleave":
        raise ValueError("FC1 recomputation requires phase_interleave training forward")
    if config.parallel.drop_on_overflow:
        raise ValueError("FC1 recomputation requires lossless routing")
    if config.parallel.physical_recv_pool_rows is not None and window:
        raise ValueError("route windows and a fixed receive cap are mutually exclusive")
    if config.parallel.physical_recv_pool_rows is not None or window == 0:
        return plan, None

    group = config.parallel.ep_group
    if group is not None and (not torch.distributed.is_available() or not torch.distributed.is_initialized()):
        raise RuntimeError("ep_group requires an initialized torch.distributed process group")
    world = torch.distributed.get_world_size(group) if group is not None else 1
    tokens = config.parallel.max_tokens_per_rank
    if not tokens:
        raise ValueError("route windows require positive max_tokens_per_rank")
    k = config.model.top_k
    if window is None:
        # Keep 25% headroom above the mean, with at least one complete
        # token per source even if all routes target one receiver.
        window = max(world * k, (tokens * k * 5 + 3) // 4)
    if window < world * k:
        raise ValueError("route_window_size must hold at least top_k routes per source rank")
    full = world * tokens * k
    if window >= full:
        return plan, None
    rows = _required_padded_rows(window, experts_per_rank=config.model.num_experts // world, padding_block=128)
    tuning = config.training_backward_tuning
    if tuning._effective_input_dedup_mode == "rank":
        # The deduplicated transport assumes a full physical receive pool.
        if tuning._kernel_dgrad_optimization == "ds3_ep4_pattern":
            tuning = replace(tuning, dgrad_optimization="rolling", input_dedup_mode="off")
        else:
            tuning = replace(tuning, input_dedup_mode="off")
    return replace(plan, parallel=replace(config.parallel, physical_recv_pool_rows=rows), training_backward_tuning=tuning), full


class MoeEpW4A8(torch.nn.Module):
    """An expert-parallel SwiGLU layer with BF16 or FP32 master parameters.

    The config describes the *master* FC1 layout. Only the two local expert
    parameters are checkpointed. Call prepare() collectively after moving the
    module to its final CUDA device, or let the first eager forward do so.
    Serialize all uses on one stream and close collectively after the last
    backward. Finish all backwards before updating or replacing parameters.
    """

    def __init__(
        self,
        config: MoeEpConfig,
        *,
        device=None,
        dtype: torch.dtype = torch.bfloat16,
        recompute_fc1: bool = False,
        route_window_size: int | None = None,
        memory_policy: MoeEpW4A8MemoryPolicy | str | None = None,
    ):
        super().__init__()
        if config.data_path.operand_format is not MoeFormat.MXFP4_MXFP8 or config.training_weight_storage_mode is not MoeEpNativeWeightStorageMode.CONTIGUOUS:
            raise ValueError("MoeEpW4A8 requires MXFP4_MXFP8 with contiguous expert storage")
        if dtype not in (torch.bfloat16, torch.float32):
            raise TypeError("master weights must be BF16 or FP32")
        policy = resolve_policy(memory_policy, recompute_fc1, route_window_size)
        if policy is not None:
            if policy.recompute_fc1 and policy.route_window_size != 0 and config.parallel.physical_recv_pool_rows is not None:
                raise ValueError("a fixed receive cap is incompatible with automatic or explicit lossless windows")
            config = replace(config, data_path=replace(config.data_path, fc1_ring_slots=policy.fc1_ring_slots, dgrad_ring_slots=policy.dgrad_ring_slots))
            recompute_fc1, route_window_size = policy.recompute_fc1, policy.route_window_size
        self.config = config
        plan, self._full_capacity = _training_plan(config, recompute_fc1, route_window_size)
        self._recycle_wgrad = policy is not None and policy.recycle_wgrad
        self._wgrad_ring_slots = 1 if policy is None else policy.wgrad_ring_slots
        self._recompute_fc1 = recompute_fc1
        self._executor = None
        self._peers = None
        self._op = MoeEp(plan)
        self._device = None
        self._stream = None
        self._closed = False
        self._accumulator: _Accumulation | None = None
        self._weights: MoeEpW4A8Weights | None = None
        self._versions: tuple[_MasterVersion, _MasterVersion] | None = None
        self._capture_id = None
        self._generation = 0
        self._cold_roles = {"forward", "backward"} if config.parallel.ep_group is not None else set()
        self._captured_replays: weakref.WeakSet = weakref.WeakSet()
        e, h, i = self._op.experts_per_rank, config.model.hidden_size, config.model.intermediate_size
        self.fc1_weight = torch.nn.Parameter(torch.empty(e, 2 * i, h, device=device, dtype=dtype))
        self.fc2_weight = torch.nn.Parameter(torch.empty(e, h, i, device=device, dtype=dtype))
        self.reset_parameters()

    _version = CHECKPOINT_VERSION

    @classmethod
    def from_model(
        cls,
        model: MoeEpModelConfig,
        *,
        max_tokens_per_rank: int,
        ep_group=None,
        capacity_factor: float | None = None,
        device=None,
        dtype: torch.dtype = torch.bfloat16,
        recompute_fc1: bool = False,
        route_window_size: int | None = None,
        fc1_ring_slots: int | None = None,
        memory_policy: MoeEpW4A8MemoryPolicy | str | None = None,
        swiglu_io_precision: Literal["fp32", "bf16"] = "fp32",
        combine_reduction: Literal["flat", "rank_bf16"] = "flat",
        symmetric_backend: Literal["nvshmem", "torch"] = "nvshmem",
    ) -> MoeEpW4A8:
        """Build a native-layout layer with device-side routing checks and automatic scheduling.

        The default supports full routing. With recompute_fc1, backward
        rebuilds preactivations and a device loop bounds temporary memory.
        route_window_size sets the per-pass route budget before padding
        (None selects automatically, 0 uses one pass). fc1_ring_slots sets
        a minimum number of token blocks (None selects automatically, 0
        disables). A fixed capacity_factor instead limits total receive
        capacity relative to mean load. Exceeding that limit is fatal.

        memory_policy="pipelined" double-buffers the compact checkpoint
        policy. combine_reduction="rank_bf16" rounds rank-local partials in
        forward and DGrad. symmetric_backend="torch" requires direct peer
        mappings through PyTorch CUDA symmetric memory on every EP rank.
        """
        if memory_policy is not None and fc1_ring_slots is not None:
            raise ValueError("specify fc1_ring_slots inside memory_policy")
        config = MoeEpConfig.for_w4a8_training(
            model,
            max_tokens_per_rank=max_tokens_per_rank,
            ep_group=ep_group,
            capacity_factor=capacity_factor,
            fc1_ring_slots=fc1_ring_slots,
            swiglu_io_precision=swiglu_io_precision,
            combine_reduction=combine_reduction,
            symmetric_backend=symmetric_backend,
        )
        return cls(config, device=device, dtype=dtype, recompute_fc1=recompute_fc1, route_window_size=route_window_size, memory_policy=memory_policy)

    def memory_plan(self, *, device=None) -> MoeEpW4A8MemoryPlan:
        """Resolve the local layout before prepare. A meta module needs a target CUDA device.

        Uses the actual backend planners. No runtime acquisition, collective,
        master materialization or training workspace allocation is performed.
        """
        if self._closed:
            raise RuntimeError("MoeEpW4A8 is closed")
        target = self.fc1_weight.device if device is None else torch.device(device)
        if target.type != "cuda":
            raise ValueError("specify a target CUDA device for memory planning")
        with torch.cuda.device(target):
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("query the memory plan before graph capture")
            target = torch.device("cuda", torch.cuda.current_device())
            state = self._op._w4a8_plan_state(target)
            return describe_memory(state, self.fc1_weight.dtype, self.recompute_fc1, self.receive_capacity, self._recycle_wgrad, self._wgrad_ring_slots)

    @property
    def recompute_fc1(self) -> bool:
        """Whether backward rebuilds the FC1 preactivation and WGrad inputs."""
        return self._recompute_fc1

    @property
    def receive_capacity(self) -> int:
        """Worst-case guaranteed route count per rank, excluding padding."""
        return self._full_capacity or self._op.training_route_capacity

    @property
    def route_window_size(self) -> int:
        """Maximum routes per receiving rank in one physical window."""
        return self._op.training_route_capacity

    @property
    def physical_recv_pool_rows(self) -> int:
        """Allocated receive rows per rank, including expert padding."""
        return self._op.physical_recv_pool_rows

    @staticmethod
    def convert_fc1_layout(tensor: torch.Tensor, *, source: MoeEpFc1WeightLayout, target: MoeEpFc1WeightLayout) -> torch.Tensor:
        """Convert an FC1 master or same-shaped optimizer slot. Matching layouts return the input."""
        return convert_fc1(tensor, source, target)

    @staticmethod
    def upgrade_legacy_state_dict(state_dict, *, fc1_layout: MoeEpFc1WeightLayout, prefix: str = ""):
        """Return a versioned copy for one v1 or metadata-free layer, e.g. prefix='blocks.0.experts.'."""
        return upgrade_legacy(state_dict, fc1_layout, prefix)

    def _check_checkpoint_boundary(self):
        if self._closed or self._accumulator is not None or self.fc1_weight.is_meta or self.fc2_weight.is_meta:
            raise RuntimeError("training checkpoints require materialized parameters outside an accumulation scope")
        if self._device is not None:
            self._check_stream()
        for weight in (self.fc1_weight, self.fc2_weight):
            if weight.is_cuda and _capture_id(weight.device) is not None:
                raise RuntimeError("training checkpoint I/O is unavailable during capture")

    def training_state_dict(self, optimizer) -> dict:
        """Snapshot local masters and unflattened optimizer slots on CPU.

        Save optimizer group settings, scheduler and RNG state separately.
        """
        from ._w4a8_checkpoint import training_shard

        self._check_checkpoint_boundary()
        return training_shard(self, optimizer)

    def load_training_state_dict(self, optimizer, shards) -> None:
        """Restore this rank's expert range from a shard or iterable of source shards.

        Clears the two parameter gradients. Call between steps on every rank.
        Recreate the optimizer with the original group options before loading.
        """
        from ._w4a8_checkpoint import restore_training_shards

        self._check_checkpoint_boundary()
        restore_training_shards(self, optimizer, shards)

    def _save_to_state_dict(self, destination, prefix, keep_vars):
        super()._save_to_state_dict(destination, prefix, keep_vars)
        name = prefix + "fc1_weight"
        layout = self.config.data_path.fc1_weight_layout
        if layout is not CANONICAL:
            with torch.no_grad():
                destination[name] = convert_fc1(destination[name], layout, CANONICAL)

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs):
        name = prefix + "fc1_weight"
        if name in state_dict:
            version = local_metadata.get("version")
            if version is None or version == 1:
                raise RuntimeError(f"{name} layout is ambiguous. Call MoeEpW4A8.upgrade_legacy_state_dict with the source fc1_layout before loading")
            if version != CHECKPOINT_VERSION:
                raise RuntimeError(f"unsupported checkpoint version {version} for {name}")
            # The input mapping can back another module's checkpoint or be read-only.
            state_dict = dict(state_dict)
            incoming = state_dict[name]
            if isinstance(incoming, torch.Tensor) and incoming.shape == self.fc1_weight.shape:
                state_dict[name] = convert_fc1(incoming, CANONICAL, self.config.data_path.fc1_weight_layout)
        self.invalidate_weights()
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs)

    def reset_parameters(self) -> None:
        """Initialize each expert like a pair of bias-free linear layers."""
        for weight in (self.fc1_weight, self.fc2_weight):
            bound = 1 / math.sqrt(weight.size(-1))
            torch.nn.init.uniform_(weight, -bound, bound)

    def prepare(self) -> None:
        """Collectively prepare the runtime. Weight refresh is separate."""
        self._prepare(())

    @staticmethod
    def prepare_shared(layers) -> None:
        """Collectively prepare like layers on one stream with a single workspace.

        Call once before any layer is prepared. Only temporary storage is
        shared. All ranks must use the same layer order and close every
        layer after its final backward. The last close releases the runtime.
        """
        layers = tuple(layers)
        if not layers or not isinstance(layers[0], MoeEpW4A8):
            raise ValueError("expected a nonempty sequence of W4A8 layers")
        layers[0]._prepare(layers)

    def _check_masters(self, device: torch.device) -> None:
        if self._device is not None and (device != self._device or self.fc2_weight.device != self._device):
            raise RuntimeError("cannot move a prepared MoeEpW4A8 to another device")
        if self._device is None and (device.type != "cuda" or self.fc2_weight.device != device):
            raise ValueError("place both parameters on the same CUDA device before prepare")
        if self.fc1_weight.dtype != self.fc2_weight.dtype or self.fc1_weight.dtype not in (torch.bfloat16, torch.float32):
            raise TypeError("master weights must share BF16 or FP32 dtype")

    def _prepare(self, shared):
        register = _CAPTURE_LAYER.get()
        if register is not None:
            register(self)
        if self._device is not None:
            if self._closed:
                raise RuntimeError("MoeEpW4A8 is closed")
            if shared:
                raise RuntimeError("prepare_shared requires unprepared layers")
            self._check_masters(self.fc1_weight.device)
            self._check_stream()
            return

        resolved = self._op._execution_state.resolved_config
        device = None
        error = None
        try:
            if self._closed:
                raise RuntimeError("MoeEpW4A8 is closed")
            device = self.fc1_weight.device
            self._check_masters(device)
            if _capture_id(device) is not None:
                raise RuntimeError("prepare and warm up MoeEpW4A8 before graph capture")
            for layer in shared:
                if not isinstance(layer, MoeEpW4A8) or layer._closed or layer._device is not None:
                    raise ValueError("workspace sharing requires open, unprepared W4A8 layers")
                if (
                    layer._op.config != self._op.config
                    or layer.config != self.config
                    or layer._recycle_wgrad != self._recycle_wgrad
                    or layer._wgrad_ring_slots != self._wgrad_ring_slots
                    or layer.recompute_fc1 != self.recompute_fc1
                    or layer.receive_capacity != self.receive_capacity
                    or any(w.device != device or w.dtype != self.fc1_weight.dtype for w in (layer.fc1_weight, layer.fc2_weight))
                ):
                    raise ValueError("shared layers must match in configuration, EP group, policy, device and dtype")
            if len(set(shared)) != len(shared):
                raise ValueError("shared layers must be distinct")
        except BaseException as exc:
            error = exc
        policy = (self.recompute_fc1, self.receive_capacity, self.route_window_size, self._recycle_wgrad, self._wgrad_ring_slots, len(shared))
        policies = gather_training_preflight(resolved, policy, device=device, stage="W4A8 memory policy", error=error)
        if any(other != policy for other in policies):
            raise RuntimeError("W4A8 checkpoint and route window policies must agree across the EP group")
        assert device is not None
        # A first evaluation can run in inference mode. Persistent storage
        # must remain writable when a later call enables autograd.
        with torch.inference_mode(False):
            self._op.prepare_training(device=device)
        try:
            with (
                torch.inference_mode(False),
                torch.cuda.device(device),
                self._op._guard_training_preparation(),
                training_preflight(resolved, device=device, stage="W4A8 execution plan"),
            ):
                self._executor = self._op._w4a8_executor(
                    recompute=self.recompute_fc1,
                    windowed=self.route_window_size < self.receive_capacity,
                    recycle_wgrad=self._recycle_wgrad,
                    wgrad_ring_slots=self._wgrad_ring_slots,
                )
        except BaseException:
            self.close()
            raise
        self._stream = torch.cuda.current_stream(device)
        self._device = device
        if shared:
            peers = weakref.WeakSet(shared)
            self._peers = peers
            for layer in shared[1:]:
                layer._op.close()  # unused, has never acquired a backend
                layer._op = self._op
                layer._executor = self._executor.bind_layer()
                layer._stream = self._stream
                layer._device = device
                layer._peers = peers
        self._check_stream()

    def _check_stream(self) -> None:
        if torch.cuda.current_stream(self._device) != self._stream:
            raise RuntimeError("use the CUDA stream bound by prepare() for all training operations")

    def invalidate_weights(self) -> None:
        """Call after external writes that bypass PyTorch version counters."""
        self._versions = None
        self._generation += 1

    def _current(self) -> bool:
        return self._versions is not None and self._versions[0].matches(self.fc1_weight) and self._versions[1].matches(self.fc2_weight)

    def refresh_weights(self) -> None:
        """Quantize both master parameters into reusable forward and DGrad buffers."""
        self.prepare()
        self.invalidate_weights()
        with torch.inference_mode(False):
            self._weights = self._op.quantize_weights(self.fc1_weight, self.fc2_weight, fc1_layout=self.config.data_path.fc1_weight_layout, out=self._weights)
        self._capture_id = _capture_id(self._device)
        self._versions = _MasterVersion.read(self.fc1_weight), _MasterVersion.read(self.fc2_weight)

    def forward(self, activation: torch.Tensor, topk_idx: torch.Tensor, topk_weights: torch.Tensor, *, is_first_microbatch: bool | None = None) -> torch.Tensor:
        """Return an owned BF16 (tokens, hidden) tensor on the module's CUDA device.

        Pass contiguous BF16 or FP32 activations and (tokens, top_k) int32 IDs
        and FP32 scores on that device. Keep tokens within max_tokens_per_rank.
        By default, refresh on master updates and first use in each capture.
        is_first_microbatch=True forces a refresh. False requires a valid cache.
        """
        return self.forward_microbatches(((activation, topk_idx, topk_weights),), is_first_microbatch=is_first_microbatch)[0]

    def forward_microbatches(self, batches, *, is_first_microbatch: bool | None = None) -> tuple[torch.Tensor, ...]:
        """Group a sequence of (x, ids, probabilities) triples in one first-order autograd operation.

        Backpropagate all outputs together. The shared WGrad destination is
        returned through ordinary parameter edges exactly once. Every EP rank
        must supply the same positive number of batches in the same order.
        Saved tensor hooks must restore the native layouts and alignments.
        """
        cold = "forward" in self._cold_roles
        if self._device is None or not cold:
            self.prepare()
        with torch.cuda.device(self._device):
            if cold:
                # A rank-local input or quantization error must reach the other
                # ranks before they enter the count reduction or peer kernel.
                if _capture_id(self._device) is not None:
                    raise RuntimeError("warm up the first EP forward before graph capture")
                error = None
                inputs = ()
                try:
                    # A previously prepared layer still needs stream and master
                    # checks. Exchange those failures with the input checks.
                    self._check_stream()
                    self._check_masters(self.fc1_weight.device)
                    inputs = self._prepare_batches(batches, is_first_microbatch)
                except BaseException as exc:
                    error = exc
                counts = gather_training_preflight(
                    self._executor.state.resolved_config, len(inputs) // 3, device=self._device, stage="first W4A8 forward", error=error
                )
                if len(set(counts)) != 1:
                    raise RuntimeError("W4A8 microbatch count must agree across the EP group")
            else:
                inputs = self._prepare_batches(batches, is_first_microbatch)
            return _W4A8Function.apply(self, self.fc1_weight, self.fc2_weight, *inputs)

    def _first_launch(self, role):
        if self._closed:
            raise RuntimeError("MoeEpW4A8 is closed")
        return first_w4a8_launch(self._executor.state, self._cold_roles, role)

    def _prepare_batches(self, batches, is_first_microbatch):
        if is_first_microbatch is not None and not isinstance(is_first_microbatch, bool):
            raise TypeError("is_first_microbatch must be bool or None")
        batches = tuple(batches)
        if not batches or any(not isinstance(batch, (tuple, list)) or len(batch) != 3 for batch in batches):
            raise ValueError("expected nonempty (activation, ids, probabilities) triples")
        for batch in batches:
            self._executor.validate_batch(*batch)
        current = self._current() and _capture_id(self._device) == self._capture_id
        if is_first_microbatch is False and not current:
            raise RuntimeError("cannot reuse stale or missing W4A8 weights")
        if not current or is_first_microbatch is True:
            self.refresh_weights()
        return tuple(t for batch in batches for t in batch)

    def make_replica_reducer(self, group, *, average: bool = True):
        """Collectively validate a data-parallel group and build a two-gradient reducer.

        Construct once outside capture. Each participant must own the same
        expert range and layout. Never reduce disjoint EP shards together.
        """
        dist = torch.distributed
        if group is None or not isinstance(average, bool):
            raise ValueError("provide an explicit replica group and a boolean average")
        self.prepare()
        self._check_graph_boundary()
        device = self._device
        with torch.cuda.device(device):
            size = dist.get_world_size(group)
            if size < 1:
                raise ValueError("the current rank must belong to the replica group")
            identity = (self._op.ep_rank, self._op.ep_size, self.config.model, self.config.data_path.fc1_weight_layout, self.fc1_weight.dtype, average)
            facts = [None] * size
            dist.all_gather_object(facts, identity, group=group)
            if any(other != identity for other in facts):
                raise ValueError("replica group must contain identical expert shards and reduction policies")

        def reduce_gradients(buffers):
            with torch.cuda.device(device):
                for tensor in buffers:
                    dist.all_reduce(tensor, op=dist.ReduceOp.AVG if average else dist.ReduceOp.SUM, group=group)

        return reduce_gradients

    @contextmanager
    def accumulate_gradients(
        self,
        *,
        out: tuple[torch.Tensor, torch.Tensor] | None = None,
        accumulate: bool = False,
        reducer: Callable[[tuple[torch.Tensor, torch.Tensor]], None] | None = None,
    ) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
        """Fuse WGrad into master-layout buffers across backward calls.

        Enter after zero_grad(set_to_none=True) and exit before optimizer.step().
        The default publishes .grad on successful exit. Explicit BF16 or FP32
        buffers must be disjoint from all inputs and are never assigned to .grad.
        Use accumulate=True to add to initialized buffers. Forward and backward must
        run inside this scope. Use ordinary autograd for parameter hooks or grad().
        An in-place reducer runs once after a successful nonempty scope, before
        publication. It must order its work on the current stream. Until both
        forward and backward are warm, all EP ranks must enter together.
        """
        preflight = nullcontext()
        if self._cold_roles:
            if self._device is None:
                self.prepare()
            with torch.cuda.device(self._device):
                if torch.cuda.is_current_stream_capturing():
                    raise RuntimeError("warm up EP forward and backward before graph capture")
            preflight = training_preflight(self._executor.state.resolved_config, device=self._device, stage="W4A8 accumulation")
        with preflight:
            masters = self.fc1_weight, self.fc2_weight
            buffers = self._gradient_buffers(masters, out, accumulate, reducer)
            self.prepare()
            versions = tuple(_MasterVersion.read(p) for p in masters)
        window = _Accumulation(buffers, accumulate)
        self._accumulator = window
        try:
            yield buffers
            if not versions[0].matches(self.fc1_weight) or not versions[1].matches(self.fc2_weight):
                raise RuntimeError("master weights changed during gradient accumulation")
            if window.written and reducer is not None:
                self._check_stream()
                with torch.cuda.device(self._device), torch.no_grad():
                    reducer(buffers)
            if out is None and window.written:
                for param, grad in zip(masters, buffers):
                    param.grad = grad
        finally:
            self._accumulator = None

    def _gradient_buffers(self, masters, out, accumulate, reducer):
        if reducer is not None and not callable(reducer):
            raise TypeError("reducer must be callable")
        if self._accumulator is not None:
            raise RuntimeError("nested gradient accumulation is unsupported")
        if self.config.data_path.fc1_weight_layout is not NATIVE:
            raise ValueError("fused accumulation requires interleaved FC1 masters")
        if not all(p.requires_grad for p in masters):
            raise ValueError("fused accumulation requires both trainable weights")
        if not isinstance(accumulate, bool):
            raise TypeError("accumulate must be a bool")
        if out is None:
            if accumulate:
                raise ValueError("accumulate=True requires initialized out buffers")
            if any(p.grad is not None for p in masters):
                raise RuntimeError("clear existing gradients with zero_grad(set_to_none=True)")
            return tuple(torch.empty_like(p) for p in masters)
        if not isinstance(out, tuple) or len(out) != 2 or not all(isinstance(t, torch.Tensor) for t in out):
            raise TypeError("out must be a pair of gradient tensors")
        for g, p in zip(out, masters):
            if g.shape != p.shape or g.device != p.device or g.requires_grad or not g.is_contiguous() or g.is_neg() or g.is_conj():
                raise ValueError("gradient buffers must be detached, contiguous and match master shapes and device")
        if out[0].dtype != out[1].dtype or out[0].dtype not in (torch.bfloat16, torch.float32):
            raise TypeError("gradient buffers require the same BF16 or FP32 dtype")
        if any(g.data_ptr() % 16 for g in out):
            raise ValueError("gradient buffers must be 16-byte aligned")
        validate_training_non_aliasing(dict(fc1=masters[0], fc2=masters[1], grad1=out[0], grad2=out[1]))
        return out

    def capture_step(self, step: Callable[[], _Result]) -> Callable[[], _Result]:
        """Capture a warmed step on the bound side stream and return a replay callable.

        Warm up all participating W4A8 layers on the same stream. Keep
        inputs and optimizer state at fixed addresses. Replay returns
        the same output objects each time. Copy results that must survive it.
        Call ``replay.reset()`` to release the CUDA Graph before freeing tensors.
        """
        self.prepare()
        members = {}

        def storage(p):
            return p.data_ptr(), p.shape, p.stride(), p.dtype

        def register(layer):
            if layer in members:
                return
            if layer._weights is None or layer._stream != self._stream or self._stream == torch.cuda.default_stream(self._device):
                raise RuntimeError("warm up the step on a single non-default CUDA stream before capture")
            members[layer] = tuple((p, storage(p)) for p in (layer.fc1_weight, layer.fc2_weight))

        for member in (self,) if self._peers is None else self._peers:
            register(member)
            member._check_graph_boundary()
        graph = torch.cuda.CUDAGraph()
        # A step can also call layers with independent workspaces. Retain
        # their masters and invalidate their cached packs on every replay.
        token = _CAPTURE_LAYER.set(register)
        try:
            with torch.cuda.device(self._device), torch.cuda.graph(graph, stream=self._stream):
                outputs = step()
                if self._capture_id != _capture_id(self._device):
                    raise RuntimeError("step must use this layer during capture")
        except BaseException:
            graph.reset()
            raise
        finally:
            _CAPTURE_LAYER.reset(token)
            for member in members:
                member.invalidate_weights()

        reset_done = False

        @wraps(step)
        def replay():
            self.prepare()
            self._check_graph_boundary()
            if reset_done:
                raise RuntimeError("captured step was reset")
            for member, params in members.items():
                member._check_graph_boundary()
                for (old, spec), current in zip(params, (member.fc1_weight, member.fc2_weight)):
                    if old is not current or spec != storage(current):
                        raise RuntimeError("master storage changed since capture")
                member.invalidate_weights()
            with torch.cuda.device(self._device):
                graph.replay()
            return outputs

        def reset() -> None:
            nonlocal reset_done
            if reset_done:
                return
            reset_done = True
            graph.reset()
            for member in members:
                member._captured_replays.discard(replay)

        replay.reset = reset
        for member in members:
            member._captured_replays.add(replay)
        return replay

    def _check_graph_boundary(self) -> None:
        if self._accumulator is not None or _capture_id_on_stream(self._stream) is not None:
            raise RuntimeError("operation is unavailable during capture or gradient accumulation")

    def close(self) -> None:
        """Release the cache and collectively close the MegaMoE runtime."""
        if self._closed:
            return
        if self._device is not None:
            if _capture_id(self._device) is not None:
                raise RuntimeError("cannot close MoeEpW4A8 during capture")
            self._check_graph_boundary()
            self._stream.synchronize()
        for replay in list(self._captured_replays):
            replay.reset()
        self._captured_replays.clear()
        if self._peers is not None:
            self._peers.discard(self)
        if self._executor is not None:
            if self._peers:
                self._executor.release_graphs()
            else:
                self._executor.close()
            self._executor = None
        if not self._peers:
            self._op.close()
        self._peers = None
        self._closed = True
        self._stream = None
        self.invalidate_weights()
        self._weights = None
        self._device = None

    def __enter__(self):
        if self._closed:
            raise RuntimeError("MoeEpW4A8 is closed")
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()


class _W4A8Function(torch.autograd.Function):
    @staticmethod
    def forward(ctx, layer, w1, w2, *inputs):
        # An unused output must be distinguishable from a supplied zero gradient.
        ctx.set_materialize_grads(False)
        saved, outputs = [], []
        for offset in range(0, len(inputs), 3):
            x, ids, probs = inputs[offset : offset + 3]
            with layer._first_launch("forward") as local:
                y, state = layer._executor.forward(x, ids, probs, layer._weights.forward, cold_start=local)
            saved.extend((ids, probs, *state))
            # Subsequent collectives reuse the plan's output storage.
            outputs.append(y.clone())
        ctx.save_for_backward(*saved)
        ctx.layer = layer
        ctx.accumulator = layer._accumulator
        ctx.generation = layer._generation
        return tuple(outputs)

    @staticmethod
    @once_differentiable
    def backward(ctx, *grad_outputs):
        layer = ctx.layer
        with layer._first_launch("backward") as local:
            return _W4A8Function._backward(ctx, grad_outputs, local)

    @staticmethod
    def _backward(ctx, grad_outputs, local):
        layer = ctx.layer
        saved = ctx.saved_tensors
        if ctx.generation != layer._generation or not layer._current():
            raise RuntimeError("W4A8 weights were changed or refreshed before backward")
        if any(dy is None for dy in grad_outputs):
            raise ValueError("all MoeEpW4A8 forward outputs require a gradient during backward")
        layer._check_stream()
        window = ctx.accumulator
        if window is not layer._accumulator:
            raise RuntimeError("forward and backward must use the same accumulation scope")
        _, need_w1, need_w2, *needs = ctx.needs_input_grad
        with torch.cuda.device(layer._device):
            gradients = None
            if window is not None:
                # A write in the first batch must not overwrite any later input.
                gradients = window.buffers
                outputs = dict(dw1=gradients[0], dw2=gradients[1])
                validate_training_non_aliasing(outputs)
                validate_readonly_against_outputs({f"saved[{i}]": t for i, t in enumerate(saved)}, outputs)
                validate_readonly_against_outputs({f"dy[{i}]": t for i, t in enumerate(grad_outputs)}, outputs)
            elif need_w1 or need_w2:
                gradients = torch.empty_like(layer.fc1_weight), torch.empty_like(layer.fc2_weight)
            dest, layouts = layer._executor.wgrad_destinations(gradients)
            accumulate = window is not None and (window.accumulate or window.written)
            width = len(saved) // len(grad_outputs)
            if not layer.recompute_fc1:
                # Unpack hooks can change storage. Check every batch before the first peer launch.
                names = MoeEpTrainingSavedState._fields
                requirements = {name: layer._executor.requirements[name] for name in names}
                for start in range(0, len(saved), width):
                    planes = dict(zip(names, saved[start + 2 : start + width], strict=True))
                    validate_training_forward_state(**planes, requirements=requirements, device=layer._device)
            inputs = []
            for i, dy in enumerate(grad_outputs):
                idx, probs, *tensors = saved[i * width : (i + 1) * width]
                dx, dp = layer._executor.backward(
                    idx, probs, dy.contiguous(), tensors, layer._weights, dest, layouts, accumulate, cold_start=local if i == 0 else None
                )
                inputs.extend((dx.clone() if needs[3 * i] else None, None, dp.clone() if needs[3 * i + 2] else None))
                accumulate = True
            dw1 = dw2 = None
            if window is not None:
                window.written = True
            elif gradients is not None:
                dw1, dw2 = gradients
                if need_w1:
                    dw1 = convert_fc1(dw1, NATIVE, layer.config.data_path.fc1_weight_layout)
        return None, dw1 if need_w1 else None, dw2 if need_w2 else None, *inputs
