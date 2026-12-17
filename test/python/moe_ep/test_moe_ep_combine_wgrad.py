# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Functional checks for the opt-in fused MoeEP training entry."""

from dataclasses import replace

import pytest
import torch
import torch.distributed as dist

from moe_ep.moe_ep_distributed_workers import _combine_wgrad_overflow_worker, _run_combine_wgrad_case
from moe_ep.moe_ep_test_support import _training_config
from moe_ep.test_moe_ep_multinode import torchrun_world  # noqa: F401


@pytest.mark.L0
@pytest.mark.gpu_exclusive
@pytest.mark.parametrize("combine_format", ["bf16", "mxfp8"])
def test_combine_wgrad_ep1(combine_format):
    device = torch.device("cuda", torch.cuda.current_device())
    if torch.cuda.get_device_capability(device) != (10, 7):
        pytest.skip("Combine–WGrad requires a Rubin SM107 device")
    for rank_dedup in (False, True):
        _run_combine_wgrad_case(
            device=device,
            ep_group=None,
            rank=0,
            world=1,
            combine_format=combine_format,
            peer_stride=0,
            replays=4,
            cover_boundaries=True,
            rank_dedup=rank_dedup,
        )


@pytest.mark.L0
@pytest.mark.gpu_exclusive
def test_combine_wgrad_public_output_contracts():
    device = torch.device("cuda", torch.cuda.current_device())
    if torch.cuda.get_device_capability(device) != (10, 7):
        pytest.skip("Combine–WGrad requires a Rubin SM107 device")
    _run_combine_wgrad_case(
        device=device,
        ep_group=None,
        rank=0,
        world=1,
        combine_format="bf16",
        peer_stride=0,
        replays=2,
        check_contracts=True,
    )


@pytest.mark.L1
@pytest.mark.gpu_exclusive
@pytest.mark.parametrize("combine_format", ["bf16", "mxfp8"])
def test_combine_wgrad_single_node(torchrun_world, combine_format):
    world = torchrun_world
    if world.world_size not in (2, 4) or world.local_world_size != world.world_size:
        pytest.skip("requires EP2 or EP4 in one node")
    assert torch.cuda.get_device_capability(world.device) == (10, 7)
    _run_combine_wgrad_case(
        device=world.device,
        ep_group=dist.group.WORLD,
        rank=world.rank,
        world=world.world_size,
        combine_format=combine_format,
        peer_stride=1,
        replays=4,
        empty_source=True,
    )


@pytest.mark.L1
@pytest.mark.gpu_exclusive
@pytest.mark.parametrize("combine_format", ["bf16", "mxfp8"])
def test_combine_wgrad_small_pool(torchrun_world, combine_format):
    world = torchrun_world
    if world.world_size != 2 or world.local_world_size != 2:
        pytest.skip("requires one-node EP2")
    _run_combine_wgrad_case(
        device=world.device,
        ep_group=dist.group.WORLD,
        rank=world.rank,
        world=2,
        combine_format=combine_format,
        peer_stride=1,
        replays=4,
        small_pool=True,
    )


@pytest.mark.L1
@pytest.mark.gpu_exclusive
@pytest.mark.parametrize("combine_format", ["bf16", "mxfp8"])
@pytest.mark.parametrize("use_graph", [False, True], ids=["eager", "graph"])
def test_combine_wgrad_small_pool_overflow(tmp_path, combine_format, use_graph):
    if torch.cuda.device_count() < 2 or any(torch.cuda.get_device_capability(rank) != (10, 7) for rank in range(2)):
        pytest.skip("requires two Rubin GPUs")
    for probe in (True, False):
        torch.multiprocessing.spawn(
            _combine_wgrad_overflow_worker,
            args=(str(tmp_path / f"rendezvous-{probe}"), str(tmp_path), combine_format, use_graph, probe),
            nprocs=2,
        )
    evidence = sorted((tmp_path / f"assert-{rank}").read_text() for rank in range(2))
    assert all("backward outputs are invalid" in message for message in evidence)


@pytest.mark.L1
@pytest.mark.gpu_exclusive
def test_combine_wgrad_prepare_transaction(torchrun_world, monkeypatch):
    from cudnn import MoeEp
    from cudnn.moe_ep import _backend
    from cudnn.moe_ep._megamoe_backend import _workspace
    from cudnn.moe_ep._megamoe_backend._comm import SymmetricSlab
    from cudnn.moe_ep._megamoe_backend.mxfp8 import _combine_wgrad_compile, _training_resources

    world = torchrun_world
    if world.world_size != 2:
        pytest.skip("requires EP2")
    config = _training_config(
        ep_size=2,
        ep_rank=world.rank,
        ep_global_ranks=(0, 1),
        ep_group=dist.group.WORLD,
        num_experts=4,
        hidden_size=1024,
        intermediate_size=512,
        physical_recv_pool_rows=None,
        drop_on_overflow=False,
    ).public_config
    faults = (
        (_combine_wgrad_compile, "prepare_combine_wgrad", False),
        (_training_resources, "_Mxfp8TrainingState", False),
        (_training_resources._Mxfp8TrainingState, "public_requirements", False),
        (_training_resources, "_build_training_abi_facts", False),
        (_workspace, "_LocalSlab", False),
        (SymmetricSlab, "initialize_mapping", True),
        (_training_resources, "bind_combine_wgrad", True),
    )
    gather = dist.all_gather_object
    close = SymmetricSlab.close

    with MoeEp(config) as op:
        initial = op._execution_state
        backend = _backend.create_backend(initial.resolved_config, world.device)
        op._execution_state = replace(initial, backend=backend)
        with pytest.raises(RuntimeError, match="enable_combine_wgrad must match"):
            op.prepare_training(device=world.device, enable_combine_wgrad=world.rank == 0)
        with pytest.raises((TypeError, RuntimeError), match="enable_combine_wgrad must be a bool"):
            op.prepare_training(device=world.device, enable_combine_wgrad=1 if world.rank == 0 else True)
        for owner, name, has_root in faults:
            original = getattr(owner, name)
            message = f"injected preparation fault in {name}"
            events = []

            def inject_failure(*args, **kwargs):
                if world.rank == 0:
                    raise RuntimeError(message)
                return original(*args, **kwargs)

            def observe_exchange(output, payload, group=None):
                gather(output, payload, group=group)
                if any(getattr(reply, "message", None) == message for reply in output):
                    events.append("exchange")

            def observe_cleanup(slab):
                if slab._root is not None:
                    events.append("free")
                close(slab)

            with monkeypatch.context() as local:
                local.setattr(owner, name, inject_failure)
                local.setattr(dist, "all_gather_object", observe_exchange)
                local.setattr(SymmetricSlab, "close", observe_cleanup)
                with pytest.raises(RuntimeError, match=message):
                    op.prepare_training(device=world.device, enable_combine_wgrad=True)
            assert events == (["exchange", "free"] if has_root else ["exchange"]), (world.rank, name, events)
            assert op._execution_state.backend is backend
            assert op._training_state is None and backend._training_state is None
        assert op.prepare_training(device=world.device, enable_combine_wgrad=True)["grad_activation"]


@pytest.mark.L1
@pytest.mark.gpu_exclusive
def test_combine_wgrad_empty_group_and_noncontiguous_subgroup(torchrun_world):
    world = torchrun_world
    if world.world_size != 4 or world.local_world_size != 4:
        pytest.skip("requires a single-node WORLD4")
    from cudnn.moe_ep._megamoe_backend._runtime import get_runtime_manager

    # Earlier cases close their instances but leave an idle WORLD binding.
    manager = get_runtime_manager()
    dist.barrier()
    manager.shutdown()
    dist.barrier()
    groups = [dist.new_group(list(members)) for members in ((0, 2), (1, 3))]
    group = groups[world.rank % 2]
    try:
        rank = dist.get_rank(group)
        assert dist.get_global_rank(group, 1) in (2, 3)
        for all_empty in (False, True):
            for fmt in ("bf16", "mxfp8"):
                _run_combine_wgrad_case(
                    device=world.device,
                    ep_group=group,
                    rank=rank,
                    world=2,
                    combine_format=fmt,
                    peer_stride=1,
                    replays=2,
                    empty_source=True,
                    all_empty=all_empty,
                )
        # Finalize while each noncontiguous group is still valid.
        dist.barrier(group=group)
        manager.shutdown()
        dist.barrier(group=group)
    finally:
        dist.destroy_process_group(group)
    dist.barrier()


@pytest.mark.L0
def test_combine_wgrad_prepare_config_contracts():
    from cudnn import MoeEp, MoeEpFc1WeightLayout, MoeEpNativeWeightStorageMode, MoeEpTuningConfig
    from cudnn.moe_ep._megamoe_backend.mxfp8._combine_wgrad_compile import validate_combine_wgrad

    shapes = dict(hidden_size=1024, intermediate_size=512, drop_on_overflow=False, physical_recv_pool_rows=None)
    config = _training_config(**shapes)
    with MoeEp(config.public_config) as op:
        with pytest.raises(TypeError, match="enable_combine_wgrad must be a bool"):
            op.prepare_training(enable_combine_wgrad=1)
    invalid_layout = _training_config(**shapes, fc1_weight_layout=MoeEpFc1WeightLayout.GATE_THEN_UP)
    with MoeEp(invalid_layout.public_config) as op:
        with pytest.raises(ValueError, match="requires fc1_weight_layout=GATE_UP_INTERLEAVED_32"):
            op.prepare_training(enable_combine_wgrad=True)

    with pytest.raises(NotImplementedError, match="requires a Rubin SM107 device"):
        validate_combine_wgrad(config, (10, 0))
    cases = (
        ({"batch_invariant": True, "operand_format": "mxfp8_e5m2"}, NotImplementedError, "E4M3"),
        ({"drop_on_overflow": True}, ValueError, "requires drop_on_overflow=False"),
        ({"intermediate_size": 256}, NotImplementedError, "multiples of 512"),
        ({"training_weight_storage_mode": MoeEpNativeWeightStorageMode.DISCRETE}, NotImplementedError, "contiguous native training weights"),
        (
            {"training_backward_tuning": MoeEpTuningConfig(dgrad_optimization="rolling", input_dedup_mode="off")},
            NotImplementedError,
            "requires baseline .* rolling",
        ),
        ({"training_backward_tuning": MoeEpTuningConfig(token_back_mode="standalone_warps")}, ValueError, "conflicts with an explicit token_back_mode"),
    )
    for overrides, error, message in cases:
        with pytest.raises(error, match=message):
            validate_combine_wgrad(_training_config(**(shapes | overrides)), (10, 7))

    with pytest.raises(ValueError, match="rank input deduplication requires"):
        _training_config(
            **(shapes | {"physical_recv_pool_rows": 128}),
            training_backward_tuning=MoeEpTuningConfig(dgrad_optimization="rolling", input_dedup_mode="rank"),
        )


@pytest.mark.L0
def test_combine_wgrad_rejects_cu12_before_kernel_import(monkeypatch):
    from types import SimpleNamespace

    from cutlass.base_dsl import version_info
    from cudnn.moe_ep._megamoe_backend.mxfp8 import _combine_wgrad_compile as fuse

    config = _training_config(hidden_size=1024, intermediate_size=512, drop_on_overflow=False)
    monkeypatch.setattr(version_info, "CUDA_VERSION", SimpleNamespace(major=12, minor=9))
    monkeypatch.setattr(fuse, "require_rubin_wgrad_cutedsl", lambda: None)
    with pytest.raises(RuntimeError, match=r"CUDA compiler >=13\.4; loaded 12\.9"):
        fuse.validate_combine_wgrad(config, (10, 7))
