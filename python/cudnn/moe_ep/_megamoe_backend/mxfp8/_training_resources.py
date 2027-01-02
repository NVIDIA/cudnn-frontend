# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Private instance state for graph-capable stateless MXFP8 training."""

from __future__ import annotations

import hashlib
import math
import threading
import uuid
from contextlib import nullcontext, suppress
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping, Optional

import torch
import torch.distributed as dist

from ..._backend import _note_cleanup_error
from ..._contracts import _TrainingCollectiveError, _training_collective, gather_training_preflight, training_preflight
from ..._config import ResolvedMoeEpConfig
from ..._math import round_up
from ..._types import MoeEpNativeWeightLayout
from .._comm import SymmetricMemoryProvider, TorchSymmetricMemoryProvider
from .._plan import PreparedResources
from .._runtime import (
    RuntimeHandle,
    RuntimeManager,
    _RuntimeWatchdog,
    _runtime_debug,
    get_runtime_manager,
)
from .._workspace import (
    BufferRegion,
    LocalMemoryProvider,
    WorkspaceOwner,
    WorkspaceRequirements,
    WorkspaceViews,
    padded_mxfp8_scale_columns,
)
from ._adapter import _typed_view
from ._backward_compile import PreparedMxfp8BackwardKernel
from ._combine_wgrad_compile import PreparedCombineWgrad, bind_combine_wgrad
from ._compile import PreparedMxfp8Kernel
from ._fingerprint import canonical_json_sha256, source_tree_sha256
from ._overflow import apply_overflow_policy
from ._training_stage import Mxfp8TrainingStager
from ._wgrad_compile import PreparedMxfp8Wgrad

_SCALE_DTYPE = torch.float8_e8m0fnu

_SHARED_LOCAL = frozenset({"kernel_local_workspace", "local_guard"})
_ROUTING_SYMMETRIC = frozenset({"topk_weights"})
_ROUTING_LOCAL = frozenset({"topk_idx"})
_CALLER_OWNED_FORWARD_LOCAL = frozenset({"col_quant_data", "col_quant_sf"})
_FORWARD_PRIVATE_SYMMETRIC = frozenset({"output_data", *_ROUTING_SYMMETRIC})
_FORWARD_PRIVATE_LOCAL = frozenset({"overflow_flag", "overflow_ok", *_CALLER_OWNED_FORWARD_LOCAL, *_ROUTING_LOCAL})
_BACKWARD_PRIVATE_SYMMETRIC = frozenset({"output_data", "backward_dprob", *_ROUTING_SYMMETRIC})
_BACKWARD_PRIVATE_LOCAL = frozenset(
    {
        "overflow_flag",
        "overflow_ok",
        *_ROUTING_LOCAL,
    }
)


def _resource_name(
    phase: str,
    space: str,
    name: str,
) -> str:
    return f"{phase}.{space}.{name}"


def _clone_region(name: str, region: BufferRegion) -> BufferRegion:
    return BufferRegion(
        name=name,
        nbytes=region.nbytes,
        alignment=region.alignment,
    )


def _region_map(
    requirements: WorkspaceRequirements,
    space: str,
) -> dict[str, BufferRegion]:
    regions = requirements.symmetric_regions if space == "symmetric" else requirements.local_regions
    return {region.name: region for region in regions}


def _add_phase_regions(
    output: list[BufferRegion],
    requirements: WorkspaceRequirements,
    *,
    phase: str,
    space: str,
    excluded_names: frozenset[str],
) -> None:
    regions = requirements.symmetric_regions if space == "symmetric" else requirements.local_regions
    for region in regions:
        if region.name in excluded_names:
            continue
        output.append(
            _clone_region(
                _resource_name(phase, space, region.name),
                region,
            )
        )


def build_training_workspace_requirements(
    forward: PreparedMxfp8Kernel,
    backward: PreparedMxfp8BackwardKernel | None,
    wgrad: PreparedMxfp8Wgrad | None = None,
    *,
    combine: PreparedCombineWgrad | None = None,
    standalone: Any = None,
) -> WorkspaceRequirements:
    """Build one deterministic root layout for private instance resources."""

    forward_config = forward.config
    phases = [("forward", forward_config)]
    if backward is not None:
        phases.append(("backward", backward.config))
    for name, config in phases:
        if not config.generate_c:
            raise ValueError(f"training {name} preparation requires generate_c=True")
        if config.token_padding_block != 128 or config.sf_padding_block != 128:
            raise ValueError(f"training {name} preparation requires token/SF padding 128")
        if not config.kernel_drop_on_overflow:
            raise ValueError(f"training {name} kernel requires drop_on_overflow=True")
    if not forward_config.enable_col_quant:
        raise ValueError("training forward preparation requires column quantization")
    forward_requirements = forward.workspace_requirements
    backward_requirements = None if backward is None else backward.workspace_requirements
    symmetric_regions: list[BufferRegion] = []
    local_regions: list[BufferRegion] = []

    local_regions.extend(
        (
            BufferRegion(
                _resource_name("finalizer", "local", "overflow_ok"),
                torch.bool.itemsize,
                16,
            ),
        )
    )
    # prepare_training requires one serialized stream. Both kernels place all
    # persistent local state before scratch, and GLU skips the dGLU state slot.
    # Neither the symmetric buffers nor caller-owned WGrad operands overlap.
    offset = forward.backward_state_offset
    shared_local = frozenset()
    if offset is not None:
        fwd = _region_map(forward_requirements, "local")
        bwd = _region_map(backward_requirements, "local")
        name = "kernel_local_workspace"
        if (
            offset < forward.local_workspace_zero_bytes
            or offset % bwd[name].alignment
            or forward.kernel.backward_state_bytes < backward.local_workspace_zero_bytes
            or offset + forward.kernel.backward_state_bytes > fwd[name].nbytes
        ):
            raise ValueError("invalid backward state reservation in the forward workspace")
        shared_local = _SHARED_LOCAL
        local_regions.append(
            BufferRegion(
                _resource_name("training", "local", name),
                max(fwd[name].nbytes, offset + bwd[name].nbytes),
                max(fwd[name].alignment, bwd[name].alignment),
            )
        )
        local_regions.append(_clone_region("training.local.local_guard", fwd["local_guard"]))
    _add_phase_regions(
        symmetric_regions,
        forward_requirements,
        phase="forward",
        space="symmetric",
        excluded_names=_FORWARD_PRIVATE_SYMMETRIC,
    )
    _add_phase_regions(
        local_regions,
        forward_requirements,
        phase="forward",
        space="local",
        excluded_names=_FORWARD_PRIVATE_LOCAL | shared_local,
    )
    forward_symmetric = _region_map(forward_requirements, "symmetric")
    forward_local = _region_map(forward_requirements, "local")
    backward_symmetric = {}
    backward_local = {}
    if backward is not None:
        backward_config = backward.config
        if not (backward_config.dfc2_recompute and backward_config.dfc2_col_output and backward_config.enable_grad_y2_col_quant):
            raise ValueError("training backward preparation requires operands specialization")
        if forward.pool_token_capacity != backward.pool_token_capacity:
            raise ValueError(f"forward/backward pool capacities must match, got {forward.pool_token_capacity} and {backward.pool_token_capacity}")
        fc1_c_shape = tuple(int(extent) for extent in forward.kernel.get_aux_output_shapes()["fc1_c"])
        backward_fc1_preact_shape = tuple(int(extent) for extent in backward.kernel.get_fc1_preact_shape())
        if fc1_c_shape != backward_fc1_preact_shape:
            raise ValueError(f"forward fc1_c and backward fc1_preact shapes differ: {fc1_c_shape} != {backward_fc1_preact_shape}")
        assert backward_requirements is not None
        for regions, space, excluded in (
            (symmetric_regions, "symmetric", _BACKWARD_PRIVATE_SYMMETRIC),
            (local_regions, "local", _BACKWARD_PRIVATE_LOCAL | shared_local),
        ):
            _add_phase_regions(regions, backward_requirements, phase="backward", space=space, excluded_names=excluded)
        backward_symmetric = _region_map(backward_requirements, "symmetric")
        backward_local = _region_map(backward_requirements, "local")
    for name in sorted(_FORWARD_PRIVATE_SYMMETRIC):
        if name in _ROUTING_SYMMETRIC:
            continue
        symmetric_regions.append(
            _clone_region(
                _resource_name("forward", "symmetric", name),
                forward_symmetric[name],
            )
        )
    for name in sorted(_BACKWARD_PRIVATE_SYMMETRIC - _ROUTING_SYMMETRIC if backward is not None else ()):
        symmetric_regions.append(
            _clone_region(
                _resource_name("backward", "symmetric", name),
                backward_symmetric[name],
            )
        )
    for name in sorted(_FORWARD_PRIVATE_LOCAL):
        if name in _ROUTING_LOCAL or name in _CALLER_OWNED_FORWARD_LOCAL:
            continue
        region = forward_local.get(name)
        if region is not None:
            local_regions.append(
                _clone_region(
                    _resource_name("forward", "local", name),
                    region,
                )
            )
    for name in sorted(_BACKWARD_PRIVATE_LOCAL - _ROUTING_LOCAL if backward is not None else ()):
        local_regions.append(
            _clone_region(
                _resource_name("backward", "local", name),
                backward_local[name],
            )
        )
    local_regions.append(
        BufferRegion(
            _resource_name("routing", "local", "routing_topk_idx"),
            forward_config.max_tokens_per_rank * forward_config.top_k * torch.int32.itemsize,
            alignment=16,
        )
    )
    symmetric_regions.append(
        BufferRegion(
            _resource_name(
                "routing",
                "symmetric",
                "routing_topk_weights",
            ),
            forward_config.max_tokens_per_rank * forward_config.top_k * torch.float32.itemsize,
            alignment=16,
        )
    )
    if wgrad is not None:
        assert backward is not None
        if wgrad.pool_rows != backward.pool_token_capacity:
            raise ValueError("WGrad pool rows must match the backward pool capacity, got " f"{wgrad.pool_rows} and {backward.pool_token_capacity}")
        local_regions.append(
            BufferRegion(
                _resource_name("wgrad", "local", "kernel_local_workspace"),
                wgrad.local_workspace_bytes,
                alignment=128,
            )
        )
    consumer = combine or standalone
    if consumer is not None:
        assert backward is not None
        resources = consumer.resources
        experts = backward_config.num_experts
        symmetric_regions.extend(
            (
                BufferRegion("combine.landing", consumer.landing_bytes, 128),
                BufferRegion("combine.counter", resources.counter_words * torch.int64.itemsize, 128),
            )
        )
        local_regions.append(BufferRegion("combine.aux", resources.aux_words * torch.int32.itemsize, 128))
    if combine is not None:
        local_regions.extend(
            (
                BufferRegion("combine.workspace", resources.workspace_bytes, 128),
                BufferRegion("combine.ends2", experts * torch.int32.itemsize, 16),
            )
        )
    return WorkspaceRequirements(
        max_tokens_per_rank=forward_config.max_tokens_per_rank,
        symmetric_regions=tuple(symmetric_regions),
        local_regions=tuple(local_regions),
    )


def _reduce_symmetric_region_sizes(
    requirements: WorkspaceRequirements,
    runtime: RuntimeHandle,
    device: torch.device,
    *,
    preflight,
) -> torch.Tensor:
    """Agree on the schema and reduce sizes before any rank rebuilds its layout."""

    regions = requirements.symmetric_regions
    with preflight("symmetric layout temporary buffers"):
        count = torch.tensor([len(regions)], dtype=torch.int64, device=device)
        minimum_count = count.clone()
        maximum_count = count.clone()
        metadata = "\0".join(f"{region.name}:{region.alignment}" for region in regions).encode()
        signature_value = int.from_bytes(hashlib.blake2b(metadata, digest_size=8).digest(), "little") & ((1 << 63) - 1)
        signature = torch.tensor([signature_value], dtype=torch.int64, device=device)
        minimum_signature = signature.clone()
        maximum_signature = signature.clone()
        maximum_sizes = torch.tensor([region.nbytes for region in regions], dtype=torch.int64, device=device)
    with _training_collective():
        dist.all_reduce(minimum_count, op=dist.ReduceOp.MIN, group=runtime.group)
        dist.all_reduce(maximum_count, op=dist.ReduceOp.MAX, group=runtime.group)
        smallest, largest = int(minimum_count.item()), int(maximum_count.item())
    if smallest != largest:
        raise RuntimeError(f"symmetric workspace region counts differ across EP ranks: min={smallest}, max={largest}")

    with _training_collective():
        dist.all_reduce(minimum_signature, op=dist.ReduceOp.MIN, group=runtime.group)
        dist.all_reduce(maximum_signature, op=dist.ReduceOp.MAX, group=runtime.group)
        same_schema = int(minimum_signature.item()) == int(maximum_signature.item())
    if not same_schema:
        raise RuntimeError(
            "symmetric workspace region names, order, or alignments differ "
            "across EP ranks: "
            f"local_signature={signature_value}, "
            "local_regions="
            f"{tuple((region.name, region.alignment) for region in regions)}"
        )

    with _training_collective():
        dist.all_reduce(maximum_sizes, op=dist.ReduceOp.MAX, group=runtime.group)
    return maximum_sizes


def _harmonize_symmetric_regions(requirements: WorkspaceRequirements, maximum_sizes: torch.Tensor) -> WorkspaceRequirements:
    """Materialize the reduced layout locally inside the next coordinated preparation block."""

    regions = requirements.symmetric_regions
    harmonized_sizes = tuple(int(value) for value in maximum_sizes.cpu().tolist())
    changes = tuple(
        f"{region.name}:{region.nbytes}->{harmonized_size}" for region, harmonized_size in zip(regions, harmonized_sizes) if region.nbytes != harmonized_size
    )
    _runtime_debug(
        "training-state.symmetric-layout-harmonized",
        region_count=len(regions),
        changed_regions=changes,
    )
    if not changes:
        return requirements

    return WorkspaceRequirements(
        max_tokens_per_rank=requirements.max_tokens_per_rank,
        symmetric_regions=tuple(
            BufferRegion(
                region.name,
                harmonized_size,
                alignment=region.alignment,
            )
            for region, harmonized_size in zip(regions, harmonized_sizes)
        ),
        local_regions=requirements.local_regions,
    )


def _workspace_abi(requirements: WorkspaceRequirements) -> dict[str, object]:
    def regions(values) -> list[dict[str, object]]:
        return [
            {
                "name": region.name,
                "nbytes": int(region.nbytes),
                "alignment": int(region.alignment),
            }
            for region in values
        ]

    return {
        "max_tokens_per_rank": requirements.max_tokens_per_rank,
        "symmetric_regions": regions(requirements.symmetric_regions),
        "local_regions": regions(requirements.local_regions),
    }


def _prepared_kernel_abi(prepared) -> dict[str, object]:
    kernel = prepared.kernel
    return {
        "name": str(kernel.name()),
        "architecture": list(prepared.architecture),
        "effective_config": prepared.config.effective_config(),
        "launch": {
            "cluster_count": int(prepared.launch_cluster_count),
            "threads_per_cta": int(kernel.threads_per_cta),
            "occupancy": int(kernel.occupancy),
            "smem_capacity": int(kernel.smem_capacity),
        },
        "workspace": _workspace_abi(prepared.workspace_requirements),
        "pool_token_capacity": int(prepared.pool_token_capacity),
    }


def _build_training_abi_facts(
    config: ResolvedMoeEpConfig,
    forward: PreparedMxfp8Kernel,
    backward: PreparedMxfp8BackwardKernel | None,
    requirements: WorkspaceRequirements,
    *,
    source_tree_digest: str | None = None,
    wgrad: PreparedMxfp8Wgrad | None = None,
) -> dict[str, object]:
    """Return rank-independent JSON-safe facts for the stateless training ABI."""

    if source_tree_digest is None:
        source_root = Path(__file__).resolve().parents[1] / "cutedsl_src"
        source_tree_digest = source_tree_sha256(source_root)
    public = config.public_config
    topology = config.topology
    capacity = config.receive_capacity
    return {
        "schema_version": 8,
        "source_tree_sha256": source_tree_digest,
        "ep": {
            "size": topology.ep_size,
            "global_ranks": list(topology.ep_global_ranks),
        },
        "geometry": {
            "num_experts": public.model.num_experts,
            "experts_per_rank": topology.experts_per_rank,
            "hidden": public.model.hidden_size,
            "intermediate": public.model.intermediate_size,
            "top_k": public.model.top_k,
            "max_tokens_per_rank": public.parallel.max_tokens_per_rank,
            "physical_recv_pool_rows": capacity.physical_recv_pool_rows,
            "logical_recv_route_capacity": capacity.raw_route_count,
            "required_padded_rows": capacity.training_required_padded_rows,
            "activation_sf_pool_rows": capacity.training_sf_pool_rows,
            "combine_sf_pool_rows": capacity.physical_recv_pool_rows,
        },
        "policy": {
            "drop_on_overflow": public.parallel.drop_on_overflow,
            "symmetric_backend": public.parallel.training_symmetric_backend,
            "combine_format": public.data_path.combine_format.value,
            "output_format": public.data_path.output_format.value,
            "apply_topk_in_fc1": public.data_path.apply_topk_in_fc1,
            "fc1_weight_layout": public.data_path.fc1_weight_layout.value,
            "native_weight_storage_mode": forward.config.weight_storage_mode,
            "gate_up_clamp": public.data_path.gate_up_clamp,
            "swiglu_io_precision": public.data_path.swiglu_io_precision,
            "combine_reduction": public.data_path.combine_reduction,
        },
        "resources": {
            "workspace": _workspace_abi(requirements),
        },
        "native_weight_layouts": [layout.value for layout in MoeEpNativeWeightLayout],
        "forward_kernel": _prepared_kernel_abi(forward),
        "backward_kernel": None if backward is None else _prepared_kernel_abi(backward),
        "wgrad_kernel": None if wgrad is None else wgrad.abi(),
    }


def _training_abi_reduction_buffers(digest: str, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    digest_value = int(digest[:16], 16) & ((1 << 63) - 1)
    minimum = torch.tensor([digest_value], dtype=torch.int64, device=device)
    return minimum, minimum.clone()


def _verify_training_abi_across_ranks(
    facts: dict[str, object],
    runtime: RuntimeHandle,
    digest: str,
    minimum: torch.Tensor,
    maximum: torch.Tensor,
) -> None:
    """Collectively reject rank-divergent training ABI before allocation."""

    with _training_collective():
        dist.all_reduce(minimum, op=dist.ReduceOp.MIN, group=runtime.group)
        dist.all_reduce(maximum, op=dist.ReduceOp.MAX, group=runtime.group)
        if int(minimum.item()) == int(maximum.item()):
            return

        rank_digests: list[Any] = [None] * runtime.world_size
        dist.all_gather_object(rank_digests, digest, group=runtime.group)
    raise RuntimeError(
        "MoeEp training ABI differs across expert-parallel ranks before " "workspace allocation: " f"digests={rank_digests}, local_facts={facts}"
    )


@dataclass(frozen=True)
class Mxfp8TrainingScratch:
    """Private fixed-capacity transport and routing tensors for one instance."""

    routing_topk_idx: torch.Tensor
    routing_topk_weights: torch.Tensor
    forward_output: torch.Tensor
    backward_output: torch.Tensor | None
    dprob: torch.Tensor | None
    forward_overflow: torch.Tensor
    backward_overflow: torch.Tensor | None


@dataclass(frozen=True)
class Mxfp8TrainingExecutionViews:
    """Prepared workspaces and private scratch for one execution."""

    scratch: Mxfp8TrainingScratch
    forward: PreparedResources
    backward: PreparedResources | None
    forward_expert_size_snapshot: torch.Tensor
    wgrad_workspace: torch.Tensor | None = None


def _prepare_status_store(config: ResolvedMoeEpConfig, device: torch.device) -> dist.Store | None:
    """Select a fresh namespace while the group can still run device collectives."""
    if config.topology.ep_size == 1:
        return None
    group = config.public_config.parallel.ep_group
    error = None
    store = token = None
    try:
        if hasattr(group, "get_group_store"):
            store = group.get_group_store()
        else:
            # Older PyTorch versions expose the same group-scoped store through c10d.
            store = dist.distributed_c10d._get_process_group_store(group)
        if store is None:
            raise RuntimeError("training preparation requires the EP process group store")
        if config.topology.ep_rank == 0:
            token = uuid.uuid4().hex
    except Exception as exc:
        error = exc
    tokens = gather_training_preflight(config, token, device=device, stage="training status store", error=error)
    return dist.PrefixStore(f"moe_ep/training/{tokens[0]}", store)


def _synchronize_training_stream(device: torch.device) -> None:
    watchdog = _RuntimeWatchdog("training-state.stream-synchronize")
    watchdog.start()
    try:
        torch.cuda.current_stream(device).synchronize()
    finally:
        watchdog.close()


def _exchange_status(store: dist.Store | None, topology, phase: str, error: BaseException | None) -> None:
    """A host rendezvous, including when a CUDA error makes NCCL unsafe."""
    if store is None:
        if error is not None:
            raise error
        return
    keys = [str(rank) for rank in range(topology.ep_size)]
    expected = phase.encode()
    # A local completion is only a vote. A timeout and the last arrival can
    # race, so neither may return until the same immutable decision is known.
    wait_error = None
    failed = []
    try:
        store.set(keys[topology.ep_rank], b"error" if error is not None else expected)
        try:
            store.wait(keys, store.timeout)
        except RuntimeError as exc:
            wait_error = exc
        else:
            failed = [rank for rank, status in enumerate(store.multi_get(keys)) if status != expected]
        proposal = b"abort" if wait_error is not None or failed else expected
        decision = store.compare_set("decision", b"", proposal)
    except Exception as exc:
        if error is not None:
            raise error from exc
        raise
    # Even an abort must remain visible until every participant has read it.
    # An incomplete attempt is isolated by the next preparation's fresh prefix.
    with suppress(Exception):
        readers = "readers"
        if store.add(readers, 1) == topology.ep_size:
            for key in (*keys, "decision", readers):
                store.delete_key(key)
    if error is not None:
        if wait_error is not None:
            raise error from wait_error
        raise error
    if failed:
        raise RuntimeError(f"MoeEp training {phase} failed on EP ranks {failed}")
    if decision != expected:
        if wait_error is not None:
            raise wait_error
        raise RuntimeError(f"MoeEp training {phase} aborted by an EP peer")
    # A peer can commit before our timeout proposal only after observing
    # every rank's successful vote for this phase, including ours.


class _Mxfp8TrainingState:
    """Own private runtime and one set of instance training resources."""

    def __init__(
        self,
        config: ResolvedMoeEpConfig,
        device: torch.device,
        forward: PreparedMxfp8Kernel,
        backward: PreparedMxfp8BackwardKernel | None,
        *,
        runtime_manager: Optional[RuntimeManager] = None,
        symmetric_provider: Optional[SymmetricMemoryProvider] = None,
        local_provider: Optional[LocalMemoryProvider] = None,
        wgrad: PreparedMxfp8Wgrad | None = None,
        wgrad_unavailable_reason: str | None = None,
        combine: PreparedCombineWgrad | None = None,
        combine_callable: Any = None,
        standalone: Any = None,
        plan_only: bool = False,
    ) -> None:
        self.resolved_config = config
        self.device = torch.device(device)
        self.forward_prepared = forward
        self.backward_prepared = backward
        self.shared_enabled = forward.shared_expert is not None
        self.shared_compiled = None
        self.wgrad_prepared = wgrad
        if combine is not None and standalone is not None:
            raise ValueError("a backward producer cannot have two combine consumers")
        if (
            backward is not None
            and config.public_config.training_backward_tuning.dgrad_optimization == "sm_specialized"
            and combine is None
            and standalone is None
        ):
            raise ValueError("sm_specialized backward requires a prepared combine consumer")
        self.standalone_prepared = standalone
        self.standalone_buffers = None
        self.combine_prepared = combine
        self.combine_callable = combine_callable
        self.combine_buffers = None
        self._public_requirements = None
        self.wgrad_unavailable_reason = None if wgrad is not None else (wgrad_unavailable_reason or "MoeEp training WGrad was not prepared")
        if backward is not None and forward.config.weight_storage_mode != backward.config.weight_storage_mode:
            raise ValueError(
                "forward/backward native weight storage modes must match, got "
                f"{forward.config.weight_storage_mode!r} and "
                f"{backward.config.weight_storage_mode!r}"
            )
        self.weight_storage_mode = forward.config.weight_storage_mode
        model = config.public_config.model
        self.stager = Mxfp8TrainingStager(
            model.hidden_size,
            model.top_k,
        )
        self.beta = (
            None
            if backward is None
            else torch.ones(
                (config.topology.experts_per_rank,),
                dtype=torch.float32,
                device="meta" if plan_only else self.device,
            )
        )
        self.requirements = build_training_workspace_requirements(
            forward,
            backward,
            wgrad,
            combine=combine,
            standalone=standalone,
        )
        self._runtime_manager = runtime_manager or get_runtime_manager()
        self._symmetric_provider = symmetric_provider
        self._local_provider = local_provider
        self._runtime: RuntimeHandle | None = None
        self._workspace: WorkspaceOwner | None = None
        self.requires_teardown = False
        self._closed = False
        self._lock = threading.RLock()

    def prepare(self) -> None:
        with self._lock:
            if self.beta is not None and self.beta.is_meta:
                raise RuntimeError("cannot prepare a layout-only training state")
            if self._closed or self.requires_teardown:
                raise RuntimeError("private training state is closed or requires teardown")
            if self._runtime is not None and self._workspace is not None and self._workspace.allocated:
                return
            with torch.cuda.device(self.device):
                if torch.cuda.is_current_stream_capturing():
                    raise RuntimeError("private training state must be prepared before CUDA graph capture")
            _runtime_debug(
                "training-state.prepare.begin",
                local_bytes=sum(region.nbytes for region in self.requirements.local_regions),
                symmetric_bytes=sum(region.nbytes for region in self.requirements.symmetric_regions),
            )
            store = _prepare_status_store(self.resolved_config, self.device)
            _runtime_debug("training-state.runtime-acquire.begin")
            direct = self.resolved_config.public_config.parallel.training_symmetric_backend == "torch"
            if direct:
                runtime = RuntimeHandle.for_process_group(self.resolved_config, self.device)
            else:
                runtime = self._runtime_manager.acquire(self.resolved_config, self.device)
            _runtime_debug(
                "training-state.runtime-acquire.end",
                runtime_ref_count=self._runtime_manager.ref_count,
            )
            self._runtime = runtime
            combined = self.combine_prepared or self.standalone_prepared
            coordinated = runtime.world_size > 1 or combined is not None or self.shared_enabled

            def preflight(stage):
                return training_preflight(self.resolved_config, device=self.device, stage=stage) if coordinated else nullcontext()

            try:
                if runtime.world_size > 1:
                    layout_watchdog = _RuntimeWatchdog("training-state.symmetric-layout-harmonize")
                    layout_watchdog.start()
                    _runtime_debug("training-state.symmetric-layout-harmonize.begin")
                    try:
                        maximum_sizes = _reduce_symmetric_region_sizes(self.requirements, runtime, self.device, preflight=preflight)
                    finally:
                        layout_watchdog.close()
                        _runtime_debug("training-state.symmetric-layout-harmonize.end")
                    abi_watchdog = _RuntimeWatchdog("training-state.abi-handshake")
                    abi_watchdog.start()
                    _runtime_debug("training-state.abi-handshake.begin")
                    try:
                        # Coordinate all rank-local failures together before the first ABI collective.
                        with preflight("training ABI preparation"):
                            requirements = _harmonize_symmetric_regions(self.requirements, maximum_sizes)
                            abi_facts = _build_training_abi_facts(
                                self.resolved_config,
                                self.forward_prepared,
                                self.backward_prepared,
                                requirements,
                                wgrad=self.wgrad_prepared,
                            )
                            if combined is not None:
                                mode = "standalone" if self.standalone_prepared is not None else "combine_wgrad"
                                abi_facts[mode] = combined.abi()
                            if self.shared_enabled:
                                entry = self.forward_prepared.shared_expert
                                abi_facts["shared_expert"] = {
                                    "name": entry.name(),
                                    "outputs": entry.get_aux_output_shapes(),
                                    "workspace": repr(entry.workspace_layout),
                                }
                            abi_fingerprint = canonical_json_sha256(abi_facts)
                            minimum, maximum = _training_abi_reduction_buffers(abi_fingerprint, self.device)
                        _verify_training_abi_across_ranks(abi_facts, runtime, abi_fingerprint, minimum, maximum)
                        self.requirements = requirements
                    finally:
                        abi_watchdog.close()
                    _runtime_debug(
                        "training-state.abi-handshake.end",
                        fingerprint=abi_fingerprint,
                    )
                _runtime_debug("training-state.workspace-create.begin")
                with preflight("training workspace layout"):
                    provider = self._symmetric_provider
                    if direct and runtime.world_size > 1:
                        provider = TorchSymmetricMemoryProvider(runtime, preflight)
                    workspace = WorkspaceOwner(
                        self.requirements,
                        runtime,
                        symmetric_provider=provider,
                        local_provider=self._local_provider,
                    )
                _runtime_debug(
                    "training-state.workspace-create.end",
                    local_bytes=workspace.local_layout.total_bytes,
                    symmetric_bytes=workspace.symmetric_layout.total_bytes,
                )
                self._workspace = workspace
                allocation_watchdog = _RuntimeWatchdog("training-state.workspace-allocate")
                allocation_watchdog.start()
                try:
                    if coordinated:
                        workspace.allocate_collectively(preflight)
                    else:
                        workspace.ensure_allocated()
                    if combined is not None:
                        with preflight("standalone combine bindings" if self.standalone_prepared is not None else "Combine–WGrad workspace bindings"):
                            assert self.backward_prepared is not None
                            flat = workspace.views(0)
                            backward = self._phase_workspace(flat, self.backward_prepared.workspace_requirements, phase="backward")
                            if self.standalone_prepared is not None:
                                self.standalone_buffers = combined.bind(flat, backward)
                            else:
                                self.combine_buffers = bind_combine_wgrad(combined, flat, backward)
                finally:
                    allocation_watchdog.close()
                _runtime_debug("training-state.workspace-allocate.end")
            except BaseException as primary:
                # Keep the lease until the workspace has been released. Never
                # silently retry a partial free in the outer backend.
                cleanup_error = None
                try:
                    self.close()
                except Exception as exc:
                    cleanup_error = exc
                try:
                    # A failed collective must veto reuse even when every local release succeeded.
                    if isinstance(primary, _TrainingCollectiveError):
                        self.requires_teardown = True
                        if cleanup_error is None:
                            cleanup_error = primary
                    _exchange_status(store, self.resolved_config.topology, "rollback", cleanup_error)
                except Exception as exc:
                    self.requires_teardown = True
                    if exc is not primary:
                        _note_cleanup_error(primary, exc)
                raise

            if runtime.world_size > 1:
                # Every root must have completed asynchronous zeroing before
                # any rank can publish its state. A failed stream can no longer
                # be used for a device barrier, including during rollback.
                self.requires_teardown = True
                sync_error = None
                try:
                    _synchronize_training_stream(self.device)
                except BaseException as exc:
                    sync_error = exc
                _exchange_status(store, self.resolved_config.topology, "stream synchronization", sync_error)
                self.requires_teardown = False
                if direct:
                    # A failed setup can only have enqueued local initialization.
                    # Never enter a device barrier to roll back a failed collective.
                    provider.published = True
            _runtime_debug("training-state.prepare.end")

    def _flat_views(self, token_count: int) -> WorkspaceViews:
        self.prepare()
        assert self._workspace is not None
        return self._workspace.views(token_count)

    def _phase_workspace(
        self,
        flat: WorkspaceViews,
        requirements: WorkspaceRequirements,
        *,
        phase: str,
    ) -> WorkspaceViews:
        symmetric = {}
        local = {}
        for region in requirements.symmetric_regions:
            if region.name in _ROUTING_SYMMETRIC:
                symmetric[region.name] = flat.symmetric[_resource_name("routing", "symmetric", "routing_topk_weights")]
                continue
            symmetric[region.name] = flat.symmetric[_resource_name(phase, "symmetric", region.name)]
        offset = self.forward_prepared.backward_state_offset
        for region in requirements.local_regions:
            if phase == "forward" and region.name in _CALLER_OWNED_FORWARD_LOCAL:
                continue
            if region.name in _ROUTING_LOCAL:
                local[region.name] = flat.local[_resource_name("routing", "local", "routing_topk_idx")]
                continue
            if offset is not None and region.name in _SHARED_LOCAL:
                start = offset if phase == "backward" and region.name == "kernel_local_workspace" else 0
                local[region.name] = flat.local[_resource_name("training", "local", region.name)].narrow(0, start, region.nbytes)
                continue
            local[region.name] = flat.local[_resource_name(phase, "local", region.name)]
        return WorkspaceViews(
            token_count=flat.token_count,
            symmetric=MappingProxyType(symmetric),
            local=MappingProxyType(local),
            peer_mapping=flat.peer_mapping,
        )

    def _scratch_views(
        self,
        flat: WorkspaceViews,
    ) -> Mxfp8TrainingScratch:
        public = self.resolved_config.public_config
        capacity = int(public.parallel.max_tokens_per_rank)

        def local_bytes(name: str) -> torch.Tensor:
            return flat.local[_resource_name("routing", "local", name)]

        def backward_buffer(space: str, name: str, dtype: torch.dtype, shape: tuple[int, ...]) -> torch.Tensor | None:
            if self.backward_prepared is None:
                return None
            regions = flat.symmetric if space == "symmetric" else flat.local
            return _typed_view(regions[_resource_name("backward", space, name)], dtype, shape)

        dprob_shape = () if self.backward_prepared is None else self.backward_prepared.kernel.get_aux_output_shapes()["dprob"]
        return Mxfp8TrainingScratch(
            routing_topk_idx=_typed_view(
                local_bytes("routing_topk_idx"),
                torch.int32,
                (capacity, public.model.top_k),
            ),
            routing_topk_weights=_typed_view(
                flat.symmetric[
                    _resource_name(
                        "routing",
                        "symmetric",
                        "routing_topk_weights",
                    )
                ],
                torch.float32,
                (capacity, public.model.top_k),
            ),
            forward_output=_typed_view(
                flat.symmetric[
                    _resource_name(
                        "forward",
                        "symmetric",
                        "output_data",
                    )
                ],
                torch.bfloat16,
                (capacity, public.model.hidden_size),
            ),
            backward_output=backward_buffer("symmetric", "output_data", torch.bfloat16, (capacity, public.model.hidden_size)),
            dprob=backward_buffer("symmetric", "backward_dprob", torch.float32, tuple(map(int, dprob_shape))),
            forward_overflow=_typed_view(
                flat.local[
                    _resource_name(
                        "forward",
                        "local",
                        "overflow_flag",
                    )
                ],
                torch.int32,
                (1,),
            ),
            backward_overflow=backward_buffer("local", "overflow_flag", torch.int32, (1,)),
        )

    def public_symmetric_buffers(
        self,
    ) -> Mapping[str, torch.Tensor]:
        """Return caller-visible views over the instance's symmetric I/O buffers."""

        public = self.resolved_config.public_config
        capacity = int(public.parallel.max_tokens_per_rank)
        hidden = public.model.hidden_size
        execution = self.views(token_count=capacity)

        def activation_views(
            workspace: WorkspaceViews,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            return (
                _typed_view(
                    workspace.symmetric["activation_data"],
                    public.data_path.operand_format._mxfp8_dtype,
                    (capacity, hidden),
                ),
                _typed_view(
                    workspace.symmetric["activation_scale"],
                    _SCALE_DTYPE,
                    (round_up(capacity, 128), padded_mxfp8_scale_columns(hidden)),
                ),
            )

        forward_data, forward_scale = activation_views(execution.forward.workspace)
        if execution.backward is None:
            return MappingProxyType({"forward_input": forward_data, "forward_input_scale": forward_scale, "output": execution.scratch.forward_output})
        backward_data, backward_scale = activation_views(execution.backward.workspace)
        return MappingProxyType(
            {
                "forward_input": forward_data,
                "forward_input_scale": forward_scale,
                "backward_input": backward_data,
                "backward_input_scale": backward_scale,
                "output": execution.scratch.forward_output,
                "grad_activation": execution.scratch.backward_output,
                "dprob": execution.scratch.dprob,
            }
        )

    def public_requirements(
        self,
    ) -> Mapping[
        str,
        tuple[tuple[int, ...], tuple[int, ...], torch.dtype, int],
    ]:
        """Return exact caller-owned output contracts without buffer objects."""

        if self._public_requirements is not None:
            return self._public_requirements
        public = self.resolved_config.public_config
        model = public.model
        capacity = int(public.parallel.max_tokens_per_rank)
        pool_rows = int(self.forward_prepared.pool_token_capacity)
        forward_shapes = {name: tuple(int(extent) for extent in shape) for name, shape in self.forward_prepared.kernel.get_aux_output_shapes().items()}
        fc1_sfa_rows = round_up(model.hidden_size, 128)
        fc1_sfa_elements = math.prod(forward_shapes["col_quant_sf"])
        if fc1_sfa_elements % fc1_sfa_rows:
            raise ValueError("forward fc1_sfa producer size is not atom aligned")
        requirements = {
            "output": (
                (capacity, model.hidden_size),
                (model.hidden_size, 1),
                torch.bfloat16,
                16,
            ),
            "fc1_preact": (
                forward_shapes["fc1_c"],
                (forward_shapes["fc1_c"][1], 1),
                torch.bfloat16,
                128,
            ),
            "fc1_a": (
                (pool_rows, model.hidden_size),
                (model.hidden_size, 1),
                public.data_path.operand_format._mxfp8_dtype,
                128,
            ),
            "fc1_sfa": (
                (fc1_sfa_rows, fc1_sfa_elements // fc1_sfa_rows),
                (fc1_sfa_elements // fc1_sfa_rows, 1),
                _SCALE_DTYPE,
                128,
            ),
            "valid_route_counts": (
                (self.resolved_config.topology.experts_per_rank,),
                (1,),
                torch.int32,
                16,
            ),
            "expert_offsets": (
                (self.resolved_config.topology.experts_per_rank,),
                (1,),
                torch.int32,
                16,
            ),
        }
        if self.shared_enabled:
            shared_shapes = self.forward_prepared.shared_expert.get_aux_output_shapes()
            preact = shared_shapes["shared_fc1_c"]
            payload = shared_shapes["shared_col_quant_data"]
            requirements.update(
                # The shared FC2 epilogue writes 16 BF16 values per 256-bit store.
                shared_output=(*requirements["output"][:3], 32),
                shared_fc1_preact=(preact, (preact[1], 1), torch.bfloat16, 128),
                shared_fc1_a=(payload, (1, payload[0]), public.data_path.operand_format._mxfp8_dtype, 128),
                shared_fc1_sfa=(shared_shapes["shared_col_quant_sf"], (1,), _SCALE_DTYPE, 128),
            )
        if self.backward_prepared is not None:
            requirements.update(self._backward_requirements(pool_rows))
        self._public_requirements = MappingProxyType(requirements)
        return self._public_requirements

    def _backward_requirements(self, pool_rows: int) -> dict:
        assert self.backward_prepared is not None
        public = self.resolved_config.public_config
        model = public.model
        capacity = int(public.parallel.max_tokens_per_rank)
        backward_shapes = {name: tuple(int(extent) for extent in shape) for name, shape in self.backward_prepared.kernel.get_aux_output_shapes().items()}
        fc2_sfb_rows = round_up(model.hidden_size, 128)
        fc2_sfb_elements = math.prod(backward_shapes["grad_y2_sf"])
        if fc2_sfb_elements % fc2_sfb_rows:
            raise ValueError("backward fc2_sfb producer size is not atom aligned")
        return {
            "grad_activation": (
                (capacity, model.hidden_size),
                (model.hidden_size, 1),
                torch.bfloat16,
                16,
            ),
            "dprob": (
                backward_shapes["dprob"],
                (backward_shapes["dprob"][1], 1),
                torch.float32,
                16,
            ),
            "fc1_b": (
                backward_shapes["fc1_col_output"],
                (2 * model.intermediate_size, 1),
                public.data_path.operand_format._mxfp8_dtype,
                128,
            ),
            "fc1_sfb": (
                backward_shapes["fc1_col_output_sf"],
                (backward_shapes["fc1_col_output_sf"][1], 1),
                _SCALE_DTYPE,
                128,
            ),
            "fc2_a": (
                backward_shapes["fc1_recompute"],
                (backward_shapes["fc1_recompute"][1], 1),
                public.data_path.operand_format._mxfp8_dtype,
                128,
            ),
            "fc2_sfa": (
                backward_shapes["fc1_recompute_sf"],
                (backward_shapes["fc1_recompute_sf"][1], 1),
                _SCALE_DTYPE,
                128,
            ),
            "fc2_b": (
                backward_shapes["grad_y2"],
                (1, pool_rows),
                public.data_path.operand_format._mxfp8_dtype,
                128,
            ),
            "fc2_sfb": (
                (fc2_sfb_rows, fc2_sfb_elements // fc2_sfb_rows),
                (fc2_sfb_elements // fc2_sfb_rows, 1),
                _SCALE_DTYPE,
                128,
            ),
        }

    def views(
        self,
        *,
        token_count: int,
    ) -> Mxfp8TrainingExecutionViews:
        with self._lock:
            col_quant_sizes_offset = self.forward_prepared.col_quant_sizes_offset
            if col_quant_sizes_offset is None:
                raise RuntimeError("training preparation requires a persistent col-quant expert-size snapshot")
            flat = self._flat_views(token_count)
            forward_workspace = self._phase_workspace(
                flat,
                self.forward_prepared.workspace_requirements,
                phase="forward",
            )
            snapshot_bytes = forward_workspace.local["kernel_local_workspace"].narrow(
                0,
                col_quant_sizes_offset,
                self.forward_prepared.col_quant_sizes_bytes,
            )
            snapshot = _typed_view(
                snapshot_bytes,
                torch.int32,
                (self.resolved_config.topology.experts_per_rank,),
            )
            assert self._runtime is not None
            wgrad_workspace = None
            if self.wgrad_prepared is not None:
                wgrad_workspace = flat.local[_resource_name("wgrad", "local", "kernel_local_workspace")]
            backward = None
            if self.backward_prepared is not None:
                backward = PreparedResources(
                    runtime=self._runtime,
                    workspace=self._phase_workspace(flat, self.backward_prepared.workspace_requirements, phase="backward"),
                )
            return Mxfp8TrainingExecutionViews(
                scratch=self._scratch_views(flat),
                forward=PreparedResources(
                    runtime=self._runtime,
                    workspace=forward_workspace,
                ),
                backward=backward,
                forward_expert_size_snapshot=snapshot,
                wgrad_workspace=wgrad_workspace,
            )

    def close(self, *, from_finalizer: bool = False) -> None:
        with self._lock:
            if self._closed:
                return
            self.standalone_buffers = None
            self.combine_buffers = None
            if self._workspace is not None:
                if from_finalizer:
                    self._workspace.close(from_finalizer=True)
                else:
                    self._workspace.close()
                self._workspace = None
            if self._runtime is not None:
                self._runtime.close()
                self._runtime = None
            self._closed = True

    def apply_overflow(
        self,
        *,
        phase: str,
    ) -> torch.Tensor:
        """Apply the configured policy to one phase's private overflow flag."""

        if phase not in ("forward", "backward"):
            raise ValueError(f"phase must be 'forward' or 'backward', got {phase!r}")
        _runtime_debug("training-overflow.begin", phase=phase)
        flat = self._flat_views(0)
        flag = _typed_view(
            flat.local[
                _resource_name(
                    phase,
                    "local",
                    "overflow_flag",
                )
            ],
            torch.int32,
            (1,),
        )
        overflow_ok = _typed_view(
            flat.local[
                _resource_name(
                    "finalizer",
                    "local",
                    "overflow_ok",
                )
            ],
            torch.bool,
            (1,),
        )
        apply_overflow_policy(
            flag,
            drop_on_overflow=(self.resolved_config.public_config.parallel.drop_on_overflow),
            overflow_ok=overflow_ok,
            message=(f"MegaMoE receive route-pool overflow; the {phase} " "outputs are invalid"),
        )
        _runtime_debug("training-overflow.end", phase=phase)
        return flag


__all__ = [
    "Mxfp8TrainingExecutionViews",
]
