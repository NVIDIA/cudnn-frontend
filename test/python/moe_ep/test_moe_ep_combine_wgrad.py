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
        original_abi = _combine_wgrad_compile.PreparedCombineWgrad.abi

        def mismatched_abi(prepared):
            facts = original_abi(prepared)
            if world.rank == 0:
                facts["dw1_a_major"] = "K"
            return facts

        with monkeypatch.context() as local:
            local.setattr(_combine_wgrad_compile.PreparedCombineWgrad, "abi", mismatched_abi)
            with pytest.raises(RuntimeError, match="training ABI differs"):
                op.prepare_training(device=world.device, enable_combine_wgrad=True)
        assert op._training_state is None and backend._training_state is None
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
        for all_empty, sm in ((False, False), (True, False), (False, True), (True, True)):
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
                    sm_dispatch=sm,
                )
        # Finalize while each noncontiguous group is still valid.
        dist.barrier(group=group)
        manager.shutdown()
        dist.barrier(group=group)
    finally:
        dist.destroy_process_group(group)
    dist.barrier()


@pytest.mark.cpu_only_test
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


@pytest.mark.cpu_only_test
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


@pytest.mark.L0
def test_combine_wgrad_problem_contract(monkeypatch):
    from cudnn.moe_ep._megamoe_backend.mxfp8 import _combine_wgrad_compile as fused
    from cudnn.moe_ep._megamoe_backend.mxfp8 import _wgrad_compile as ordinary
    from cudnn.moe_ep._megamoe_backend.mxfp8._backward_compile import Mxfp8KernelConfig, prepare_backward_kernel
    from cudnn.moe_ep._megamoe_backend.mxfp8._cutedsl import require_megamoe_cutedsl

    try:
        require_megamoe_cutedsl()
    except RuntimeError as error:
        pytest.skip(str(error))
    from cutlass.base_dsl import Arch
    from cutlass.cutlass_dsl import CuTeDSL

    monkeypatch.setattr(CuTeDSL._get_dsl(), "get_arch_enum", lambda: Arch.from_string("sm_107a"))
    monkeypatch.setattr(fused, "_prepare_environment", lambda *args, **kwargs: ((10, 7), 4))
    resolved = _training_config(hidden_size=1024, intermediate_size=512, physical_recv_pool_rows=None, drop_on_overflow=False)
    config = replace(Mxfp8KernelConfig.for_training_backward(resolved, launch_cluster_count=16), token_back_mode=None)
    producer = prepare_backward_kernel(resolved, config, torch.device("cuda", 0), architecture=(10, 7))
    standalone = ordinary.wgrad_problems(config.hidden, config.intermediate, fused=False)
    assert standalone[0].input_order == "tensor_ragged"
    assert (replace(standalone[0], input_order="tensor2d"), standalone[1]) == ordinary.wgrad_problems(config.hidden, config.intermediate, fused=True)
    monkeypatch.setattr(ordinary, "select_wgrad_tile", lambda *args: pytest.fail("unexpected standalone tile selection"))
    prepared = fused.prepare_combine_wgrad(producer)
    assert prepared.abi()["dw1_a_major"] == "MN"
    assert prepared.resources.row_bytes == producer.kernel.combine_row_bytes
    assert prepared.landing_bytes == config.max_tokens_per_rank * config.top_k * producer.kernel.combine_row_bytes

    calls = []

    def compile_entry(**kwargs):
        calls.append(kwargs)
        return object()

    monkeypatch.setattr(fused, "_COMPILE_CACHE", {})
    monkeypatch.setattr(prepared.entry, "aot_compile", compile_entry)
    compiled = fused.compile_combine_wgrad_or_get(prepared)
    assert fused.compile_combine_wgrad_or_get(prepared) is compiled
    assert calls == [dict(pool_token_capacity=producer.pool_token_capacity, max_tokens_per_rank=config.max_tokens_per_rank)]
    other = replace(prepared, producer=replace(producer, pool_token_capacity=producer.pool_token_capacity + 128))
    assert fused.compile_combine_wgrad_or_get(other) is not compiled

    def wrong_padding(problem, **kwargs):
        kwargs["token_padding"] *= 2
        return ordinary.build_wgrad_problem_desc(problem, **kwargs)

    monkeypatch.setattr(fused, "build_wgrad_problem_desc", wrong_padding)
    with pytest.raises(ValueError, match="backward producer"):
        fused.prepare_combine_wgrad(producer)


@pytest.mark.L0
@pytest.mark.gpu_exclusive
@pytest.mark.parametrize("combine_format", ["bf16", "mxfp8"])
def test_combine_wgrad_sm_ep1(combine_format, record_property):
    device = torch.device("cuda", torch.cuda.current_device())
    if torch.cuda.get_device_capability(device) != (10, 7):
        pytest.skip("Combine–WGrad requires a Rubin SM107 device")
    for rank_dedup in (False, True):
        _run_combine_wgrad_case(
            device=device,
            sm_dispatch=True,
            ep_group=None,
            rank=0,
            world=1,
            record_metrics=record_property,
            combine_format=combine_format,
            peer_stride=0,
            replays=4,
            cover_boundaries=True,
            rank_dedup=rank_dedup,
        )


@pytest.mark.L1
@pytest.mark.gpu_exclusive
@pytest.mark.parametrize("combine_format", ["bf16", "mxfp8"])
def test_combine_wgrad_sm_single_node(torchrun_world, combine_format, record_property):
    world = torchrun_world
    if world.world_size not in (2, 4) or world.local_world_size != world.world_size:
        pytest.skip("requires EP2 or EP4 in one node")
    assert torch.cuda.get_device_capability(world.device) == (10, 7)
    from cudnn.moe_ep._megamoe_backend.mxfp8._compile_common import _prepare_environment

    _, n = _prepare_environment(world.device, cluster_size=2, context="SM role boundaries")
    cases = [(world.world_size == 4, None)]
    if combine_format == "bf16":
        cases.extend([(False, (n + 2) // 3), (True, n - 1)])
    for dedup, k in cases:
        _run_combine_wgrad_case(
            device=world.device,
            sm_dispatch=True,
            ep_group=dist.group.WORLD,
            rank=world.rank,
            world=world.world_size,
            record_metrics=record_property,
            combine_format=combine_format,
            peer_stride=1,
            replays=4,
            empty_source=True,
            rank_dedup=dedup,
            sm_clusters=k,
        )


@pytest.mark.L1
@pytest.mark.gpu_exclusive
def test_combine_wgrad_sm_preflight(torchrun_world, monkeypatch):
    from cudnn import MoeEp, MoeEpTuningConfig
    from cudnn.moe_ep._megamoe_backend.mxfp8._standalone_combine import PreparedStandalone

    world = torchrun_world
    if world.world_size != 2:
        pytest.skip("requires EP2")
    tuning = MoeEpTuningConfig(dgrad_optimization="sm_specialized")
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
        training_backward_tuning=tuning,
    ).public_config
    with MoeEp(config) as op:
        with pytest.raises(RuntimeError, match="enable_combine_wgrad must match"):
            op.prepare_training(device=world.device, enable_combine_wgrad=world.rank == 0)
        assert op._training_state is None

    from cudnn.moe_ep._megamoe_backend.mxfp8._compile_common import _prepare_environment

    _, n = _prepare_environment(world.device, cluster_size=2, context="SM preflight")
    for other in (MoeEpTuningConfig(), replace(tuning, dfc2_role_clusters=n - 1)):
        with MoeEp(replace(config, training_backward_tuning=other if world.rank else tuning)) as op:
            with pytest.raises(RuntimeError, match="prepare_training config must match"):
                op.prepare_training(device=world.device, enable_combine_wgrad=True)
            assert op._training_state is None

    original = PreparedStandalone.bind

    def fail_one_rank(*args):
        bound = original(*args)
        if world.rank == 0:
            raise RuntimeError("injected standalone binding failure")
        return bound

    with MoeEp(config) as op:
        with monkeypatch.context() as patch:
            patch.setattr(PreparedStandalone, "bind", fail_one_rank)
            with pytest.raises(RuntimeError, match="injected standalone binding failure"):
                op.prepare_training(device=world.device)
        assert op._training_state is None
        assert op.prepare_training(device=world.device)["grad_activation"]
