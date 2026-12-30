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
        (_training_resources, "_harmonize_symmetric_regions", False),
        (_training_resources, "_build_training_abi_facts", False),
        (_training_resources, "canonical_json_sha256", False),
        (_training_resources, "_training_abi_reduction_buffers", False),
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
    standalone = ordinary.wgrad_problems(config.hidden, config.intermediate)
    assert standalone[0].input_order == "tensor_ragged"
    monkeypatch.setattr(ordinary, "select_wgrad_tile", lambda *args: pytest.fail("unexpected standalone tile selection"))
    prepared = fused.prepare_combine_wgrad(producer)
    assert prepared.abi()["dw1_a_major"] == "MN"
    assert prepared.entry.expert_count == config.num_experts * config.world_size
    assert prepared.entry.wgrad.dw1.a_major_mode.name == prepared.entry.wgrad.dw1f.a_major_mode.name == "MN"
    assert prepared.entry.token_padding_block == config.sf_padding_block
    for capacity in (0, True, 129, 1 << 31):
        with pytest.raises(ValueError):
            fused._validate_launch_geometry(prepared.entry, capacity, 1024)
    with pytest.raises(ValueError, match="work counter"):
        fused._validate_launch_geometry(prepared.entry, producer.pool_token_capacity, (1 << 31) // config.hidden)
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
    assert calls == [{}]
    other = replace(prepared, producer=replace(producer, pool_token_capacity=producer.pool_token_capacity + 128))
    assert fused.compile_combine_wgrad_or_get(other) is not compiled

    with pytest.raises(ValueError, match="backward producer"):
        fused.prepare_combine_wgrad(replace(producer, config=replace(config, sf_padding_block=2 * config.token_padding_block)))


@pytest.mark.L0
@pytest.mark.cpu_only_test
def test_combine_wgrad_accepts_ep16(monkeypatch):
    from types import SimpleNamespace

    from cudnn.moe_ep._megamoe_backend import _capability
    from cudnn.moe_ep._megamoe_backend.mxfp8 import _combine_wgrad_compile as fused

    version_info = pytest.importorskip("cutlass.base_dsl.version_info")
    monkeypatch.setattr(version_info, "CUDA_VERSION", SimpleNamespace(major=13, minor=4))
    monkeypatch.setattr(fused, "require_rubin_wgrad_cutedsl", lambda: None)
    config = _training_config(
        ep_size=16, ep_rank=15, num_experts=64, hidden_size=1024, intermediate_size=512, physical_recv_pool_rows=None, drop_on_overflow=False
    )
    _capability.validate_config(config)
    _capability.validate_training_config(config)
    fused.validate_combine_wgrad(config, (10, 7))


@pytest.mark.L0
@pytest.mark.cpu_only_test
@pytest.mark.parametrize("world", [2, 16])
def test_combine_wgrad_dynamic_bindings(monkeypatch, world):
    from types import SimpleNamespace as NS

    from cudnn.moe_ep._megamoe_backend._comm import PeerMapping
    from cudnn.moe_ep._megamoe_backend.mxfp8 import _combine_wgrad_compile as fused

    pytest.importorskip("cuda.bindings.driver")
    config = NS(num_experts=2, hidden=128, intermediate=128)
    prepared = NS(producer=NS(config=config, pool_token_capacity=128), resources=NS(workspace_bytes=128), entry=NS(world_size=world))
    flat = NS(peer_mapping=PeerMapping(42, (0,) * (world // 2), 0))
    with pytest.raises(ValueError, match="peer mapping"):
        fused.bind_combine_wgrad(prepared, flat, None)
    offsets = tuple(128 * (peer - (world - 1)) for peer in range(world))
    flat.peer_mapping = PeerMapping(42, offsets, world - 1)
    storage = torch.empty(256, dtype=torch.uint8)
    start = (-storage.data_ptr()) % 128
    flat.local = {"combine.workspace": storage[start : start + 128], "combine.ends2": torch.empty(8, dtype=torch.uint8)}
    landing = torch.empty(7, 2, 256, dtype=torch.uint8)
    monkeypatch.setattr(fused, "bind_combine_views", lambda *args: dict(rows=None, metadata=None, counts=None, landing=landing, counter=None, aux=None))
    buffers = fused.bind_combine_wgrad(prepared, flat, None)
    a, sf = torch.empty(128, 128), torch.empty(128, 4)
    out = NS(fc1_b=a, fc1_sfb=torch.empty(256, 4), fc2_a=a, fc2_b=a.T, fc2_sfa=sf, fc2_sfb=sf, grad_activation=torch.empty(7, 128))
    ends = torch.empty(2, dtype=torch.int32)
    for tokens in (7, 0, 1, 7):
        grad_activation = out.grad_activation[:tokens]
        args = fused.build_combine_wgrad_args(prepared, buffers, a, sf, ends, out, NS(fc1=a, fc2=a), grad_activation, NS(cuda_stream=0))
        assert len(args) == 22 and args[20] == (42, offsets, world - 1)
        assert args[0].stride() == args[6].stride() == (1, 128)
        assert args[5] is ends and args[11] is buffers.ends2
        assert args[18] is grad_activation
        assert args[15] is landing and args[18].shape == (tokens, 128)
        assert args[18].untyped_storage().data_ptr() == out.grad_activation.untyped_storage().data_ptr()
        assert args[19] == buffers.workspace.data_ptr()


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


def _initialization_case(world, mode):
    from cudnn import MoeEpTuningConfig

    if world.world_size != 4 or torch.cuda.get_device_capability(world.device) != (10, 7):
        pytest.skip("requires Rubin EP4")
    config = _training_config(
        ep_size=4,
        ep_rank=world.rank,
        ep_global_ranks=tuple(range(4)),
        ep_group=dist.group.WORLD,
        num_experts=8,
        hidden_size=1024,
        intermediate_size=512,
        physical_recv_pool_rows=None,
        combine_format="bf16",
        drop_on_overflow=False,
        training_backward_tuning=MoeEpTuningConfig(dgrad_optimization="sm_specialized" if mode == "standalone" else "baseline"),
    ).public_config
    options = dict(device=world.device, enable_shared_expert=mode == "shared", enable_combine_wgrad=mode == "fused")
    return config, options


@pytest.mark.L1
@pytest.mark.gpu_exclusive
@pytest.mark.moe_ep_multinode
@pytest.mark.parametrize("mode", ["ordinary", "shared", "standalone", "fused"])
def test_training_initialization_recovery(torchrun_world, monkeypatch, mode):
    from cudnn import MoeEp
    from cudnn.moe_ep._megamoe_backend import _workspace
    from cudnn.moe_ep._megamoe_backend._runtime import get_runtime_manager
    from cudnn.moe_ep._megamoe_backend.mxfp8 import _training_resources

    world = torchrun_world
    config, options = _initialization_case(world, mode)
    manager = get_runtime_manager()
    initial = manager.ref_count

    def fail_allocation(*args, **kwargs):
        raise ValueError("injected local allocation error")

    with MoeEp(config) as healthy:
        # Only the smaller rank needs to rebuild a region after the size reduction.
        original_prepare = _training_resources._Mxfp8TrainingState.prepare

        def prepare_smaller_layout(state):
            regions = state.requirements.symmetric_regions
            smaller = tuple(replace(region, nbytes=0) for region in regions)
            state.requirements = replace(state.requirements, symmetric_regions=smaller)
            with monkeypatch.context() as local:
                local.setattr(_training_resources, "BufferRegion", fail_region)
                return original_prepare(state)

        def fail_region(*args, **kwargs):
            raise MemoryError("injected region reconstruction error")

        with monkeypatch.context() as patch:
            if world.rank == 1:
                patch.setattr(_training_resources._Mxfp8TrainingState, "prepare", prepare_smaller_layout)
            with pytest.raises(MemoryError if world.rank == 1 else RuntimeError, match="injected region reconstruction error"):
                healthy.prepare_training(**options)
        assert healthy._training_state is None and manager.ref_count == initial

        with monkeypatch.context() as patch:
            if world.rank == 1:
                patch.setattr(_workspace, "_LocalSlab", fail_allocation)
            with pytest.raises(ValueError if world.rank == 1 else RuntimeError, match="injected local allocation error"):
                healthy.prepare_training(**options)
        assert healthy._training_state is None and manager.ref_count == initial
        assert healthy.prepare_training(**options)["output"]
        assert manager.ref_count == initial + 1

        # Simulate a failed stream only after real writes have completed. The
        # test must leave CUDA usable for ordered teardown of both instances.
        synchronize = _training_resources._synchronize_training_stream

        def fail_sync(device):
            synchronize(device)
            if world.rank == 1:
                raise RuntimeError("injected stream error")

        def unexpected_collective(*args, **kwargs):
            pytest.fail("a failed training instance must not re-enter a device collective")

        failed = MoeEp(config)
        try:
            with monkeypatch.context() as patch:
                patch.setattr(_training_resources, "_synchronize_training_stream", fail_sync)
                message = "injected stream error" if world.rank == 1 else r"stream synchronization failed on EP ranks \[1\]"
                with pytest.raises(RuntimeError, match=message):
                    failed.prepare_training(**options)
            assert failed._training_state is None and manager.ref_count == initial + 2
            with monkeypatch.context() as patch:
                patch.setattr(dist, "all_gather_object", unexpected_collective)
                patch.setattr(dist, "barrier", unexpected_collective)
                with pytest.raises(RuntimeError, match="unusable"):
                    failed.prepare_training(**options)
        finally:
            failed.close()
        failed.close()
        assert manager.ref_count == initial + 1
        assert healthy.training_symmetric_buffers()["output"].device == world.device
    assert manager.ref_count == initial


@pytest.mark.L1
@pytest.mark.gpu_exclusive
@pytest.mark.moe_ep_multinode
@pytest.mark.parametrize("mode", ["ordinary", "shared"])
def test_training_initialization_late_rank(torchrun_world, monkeypatch, mode):
    from datetime import timedelta
    from unittest.mock import Mock

    from cudnn import MoeEp
    from cudnn.moe_ep._megamoe_backend._runtime import get_runtime_manager
    from cudnn.moe_ep._megamoe_backend.mxfp8 import _training_resources

    world = torchrun_world
    config, options = _initialization_case(world, mode)
    manager = get_runtime_manager()
    initial = manager.ref_count
    exchange = _training_resources._exchange_status

    def stagger(store, topology, phase, error):
        assert phase == "stream synchronization" and error is None
        # Let actual stream synchronization finish on all ranks. Hold rank 1
        # until rank 0 has exited the exchange, without changing the group timeout.
        if world.rank == 1:
            store.wait(["test-release"], timedelta(seconds=60))
        try:
            view = Mock(wraps=store, timeout=timedelta(milliseconds=300)) if world.rank == 0 else store
            exchange(view, topology, phase, error)
        finally:
            if world.rank == 0:
                store.set("test-release", b"1")

    with MoeEp(config) as op:
        with monkeypatch.context() as patch:
            patch.setattr(_training_resources, "_exchange_status", stagger)
            message = r"(?i)time.?out|timed out" if world.rank == 0 else "aborted by an EP peer"
            with pytest.raises(RuntimeError, match=message):
                op.prepare_training(**options)
        assert op._training_state is None and manager.ref_count == initial + 1
        with pytest.raises(RuntimeError, match="unusable"):
            op.training_symmetric_buffers()
        with pytest.raises(RuntimeError, match="unusable"):
            op.prepare_training(**options)
    op.close()
    assert manager.ref_count == initial
    # Only the injected rendezvous timed out. The group and devices are healthy.
    with MoeEp(config) as fresh:
        assert fresh.prepare_training(**options)["output"]
    assert manager.ref_count == initial
