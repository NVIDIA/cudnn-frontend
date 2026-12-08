# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Functional checks for the opt-in fused MoeEP training entry."""

import os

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
    from cudnn.moe_ep._megamoe_backend._comm import SymmetricSlab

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
    original = SymmetricSlab.initialize_mapping

    def inject_failure(slab):
        if world.rank == 0:
            raise RuntimeError("injected peer mapping failure")
        original(slab)

    with MoeEp(config) as op:
        with pytest.raises(RuntimeError, match="enable_combine_wgrad must match"):
            op.prepare_training(device=world.device, enable_combine_wgrad=world.rank == 0)
        with monkeypatch.context() as local:
            local.setattr(SymmetricSlab, "initialize_mapping", inject_failure)
            with pytest.raises(RuntimeError, match="injected peer mapping failure"):
                op.prepare_training(device=world.device, enable_combine_wgrad=True)
        assert op.prepare_training(device=world.device, enable_combine_wgrad=True)["grad_activation"]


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
