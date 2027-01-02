# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Torchrun-native multi-node MoE EP forward/backward acceptance tests."""

from __future__ import annotations

import os
import socket
from dataclasses import dataclass, replace
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist

from moe_ep.moe_ep_distributed_workers import (
    _run_backward_reference_case,
    _run_combine_wgrad_case,
    _run_forward_output_case,
)
from moe_ep.moe_ep_test_support import (
    _allocate_stateless_training_outputs,
    _moe_ep_config,
    make_distributed_forward_inputs,
)

pytestmark = [
    pytest.mark.L1,
    pytest.mark.gpu_exclusive,
    pytest.mark.moe_ep_multinode,
]

_TORCHRUN_ENV = ("LOCAL_RANK", "LOCAL_WORLD_SIZE", "RANK", "WORLD_SIZE")
_PROCESS_GROUP_TIMEOUT = timedelta(minutes=10)


def _bind_torchrun_device_before_pytest_fixtures() -> None:
    """Bind before the root conftest creates its session CUDA handle."""

    value = os.environ.get("LOCAL_RANK")
    if value is None or not torch.cuda.is_available():
        return
    local_rank = int(value)
    if 0 <= local_rank < torch.cuda.device_count():
        torch.cuda.set_device(local_rank)


_bind_torchrun_device_before_pytest_fixtures()


@dataclass(frozen=True)
class _TorchrunWorld:
    rank: int
    world_size: int
    local_rank: int
    local_world_size: int
    device: torch.device
    supports_w4a8: bool


def _require_torchrun_environment() -> tuple[int, int, int, int]:
    missing = [name for name in _TORCHRUN_ENV if name not in os.environ]
    if missing:
        pytest.skip("multi-node MoE EP tests require torchrun environment variables: " + ", ".join(missing))
    return (
        int(os.environ["RANK"]),
        int(os.environ["WORLD_SIZE"]),
        int(os.environ["LOCAL_RANK"]),
        int(os.environ["LOCAL_WORLD_SIZE"]),
    )


@pytest.fixture(autouse=True)
def _require_transport(request):
    params = getattr(getattr(request.node, "callspec", None), "params", {})
    if params.get("backend") == "torch":
        symm = pytest.importorskip("torch.distributed._symmetric_memory")
        if not all(hasattr(symm, name) for name in ("empty", "rendezvous", "get_backend")):
            pytest.skip("PyTorch CUDA symmetric memory is unavailable")
    else:
        try:
            import nvshmem.core  # noqa: F401
        except (ImportError, OSError):
            pytest.skip("requires NVSHMEM")


@pytest.fixture(scope="session")
def torchrun_world():
    if not dist.is_available() or not dist.is_nccl_available():
        pytest.skip("multi-node MegaMoE MXFP8 tests require NCCL")

    rank, world_size, local_rank, local_world_size = _require_torchrun_environment()
    if local_rank < 0 or local_rank >= torch.cuda.device_count():
        pytest.skip(f"torchrun LOCAL_RANK={local_rank} is not backed by a visible GPU")

    device = torch.device("cuda", local_rank)
    from cudnn.moe_ep._megamoe_backend.mxfp8._arch import architecture_for

    try:
        architecture = architecture_for(torch.cuda.get_device_capability(device))
    except NotImplementedError as error:
        pytest.skip(str(error))
    os.environ.setdefault("NVIDIA_IMEX_CHANNELS", "0")
    torch.cuda.set_device(device)
    if dist.is_initialized():
        if dist.get_rank() != rank or dist.get_world_size() != world_size:
            raise RuntimeError("existing process group does not match torchrun RANK/WORLD_SIZE")
    else:
        dist.init_process_group(
            backend="nccl",
            init_method="env://",
            device_id=device,
            timeout=_PROCESS_GROUP_TIMEOUT,
        )

    context = _TorchrunWorld(
        rank=rank,
        world_size=world_size,
        local_rank=local_rank,
        local_world_size=local_world_size,
        device=device,
        supports_w4a8=architecture.supports_w4a8,
    )
    try:
        yield context
    finally:
        if dist.is_initialized():
            try:
                dist.barrier()
                from cudnn.moe_ep._megamoe_backend._runtime import (
                    get_runtime_manager,
                )

                get_runtime_manager().shutdown()
                dist.barrier()
            finally:
                dist.destroy_process_group()


@pytest.mark.parametrize(
    (
        "ep_size",
        "required_world_size",
        "required_local_world_size",
        "ep_global_ranks",
    ),
    [
        pytest.param(
            4,
            8,
            4,
            (0, 1, 4, 5),
            id="forward-ep4-world8",
        ),
        pytest.param(
            6,
            8,
            4,
            (0, 1, 2, 4, 5, 6),
            id="forward-ep6-world8",
        ),
        pytest.param(
            8,
            8,
            4,
            tuple(range(8)),
            id="forward-ep8-world8",
        ),
        pytest.param(
            12,
            12,
            4,
            tuple(range(12)),
            id="forward-ep12-world12",
        ),
        pytest.param(
            16,
            16,
            4,
            tuple(range(16)),
            id="forward-ep16-world16",
        ),
    ],
)
@pytest.mark.parametrize("combine_format", ["bf16", "mxfp8"])
def test_mxfp8_forward_multinode_matches_reference(
    torchrun_world,
    ep_size,
    required_world_size,
    required_local_world_size,
    ep_global_ranks,
    combine_format,
):
    from cudnn.moe_ep._megamoe_backend.mxfp8._arch import inference_architecture_for

    world = torchrun_world
    try:
        inference_architecture_for(torch.cuda.get_device_capability(world.device))
    except NotImplementedError as error:
        pytest.skip(str(error))
    if world.world_size != required_world_size or world.local_world_size != required_local_world_size:
        pytest.skip(
            f"EP{ep_size} requires torchrun WORLD_SIZE={required_world_size}, "
            f"LOCAL_WORLD_SIZE={required_local_world_size}; got "
            f"WORLD_SIZE={world.world_size}, "
            f"LOCAL_WORLD_SIZE={world.local_world_size}"
        )

    if ep_size == world.world_size:
        ep_group = dist.group.WORLD
    else:
        # All WORLD ranks must create subgroups in the same order, including
        # idle ranks that are not members of this balanced EP group.
        ep_group = dist.new_group(
            list(ep_global_ranks),
            backend="nccl",
            timeout=_PROCESS_GROUP_TIMEOUT,
        )

    is_ep_member = world.rank in ep_global_ranks
    try:
        if is_ep_member:
            ep_rank = dist.get_rank(ep_group)
            _run_forward_output_case(
                device=world.device,
                ep_group=ep_group,
                ep_rank=ep_rank,
                ep_size=ep_size,
                combine_format=combine_format,
                expected_global_ranks=ep_global_ranks,
            )
        dist.barrier()
    finally:
        if is_ep_member:
            # The runtime manager intentionally remains alive after op.close(),
            # bound to this EP group's membership. Finalize it while this exact
            # group is still valid so the next parametrized case may create a
            # fresh ProcessGroup object with the same membership, or bind the
            # runtime to a different one (a subgroup after a WORLD case, or the
            # reverse). The EP6 case after the EP8 case otherwise finds the
            # runtime bound to WORLD and never finishes its teardown.
            from cudnn.moe_ep._megamoe_backend._runtime import (
                get_runtime_manager,
            )

            get_runtime_manager().shutdown()
            dist.barrier(group=ep_group)
            if ep_group is not dist.group.WORLD:
                dist.destroy_process_group(ep_group)
        dist.barrier()


@pytest.mark.parametrize(
    ("ep_size", "required_world_size", "combine_format", "dedup_transport"),
    [
        pytest.param(
            8,
            8,
            "bf16",
            False,
            id="backward-ep8-world8-bf16",
        ),
        pytest.param(
            8,
            8,
            "mxfp8",
            False,
            id="backward-ep8-world8-mxfp8",
        ),
        pytest.param(8, 8, "mxfp8", True, id="backward-ep8-world8-rolling-standalone-rank-dedup"),
        pytest.param(
            16,
            16,
            "bf16",
            False,
            id="backward-ep16-world16-bf16",
        ),
        pytest.param(
            32,
            32,
            "bf16",
            False,
            id="backward-ep32-world32-bf16-minimal",
        ),
        pytest.param(
            32,
            32,
            "mxfp8",
            False,
            id="backward-ep32-world32-mxfp8",
        ),
    ],
)
def test_stateless_training_multinode_matches_independent_reference(
    torchrun_world,
    ep_size,
    required_world_size,
    combine_format,
    dedup_transport,
):
    world = torchrun_world
    if world.world_size != required_world_size:
        pytest.skip(f"EP{ep_size} requires torchrun WORLD_SIZE={required_world_size}; " f"got WORLD_SIZE={world.world_size}")
    if dedup_transport:
        rank_layout = [None] * world.world_size
        local_layout = (socket.gethostname(), world.local_world_size, torch.cuda.get_device_capability(world.device))
        dist.all_gather_object(rank_layout, local_layout)
        if any(local_size != 4 for _, local_size, _ in rank_layout):
            pytest.skip("EP8 rank deduplication requires two nodes with four ranks each")
        if any(capability != (10, 7) for _, _, capability in rank_layout):
            pytest.skip("EP8 rank deduplication requires Rubin SM107")
        hosts = [hostname for hostname, _, _ in rank_layout]
        assert all(hosts[index] != hosts[index + 4] for index in range(4)), f"EP8 routes must cross nodes: {hosts}"

    _run_backward_reference_case(
        device=world.device,
        ep_group=dist.group.WORLD,
        ep_rank=world.rank,
        ep_size=ep_size,
        combine_format=combine_format,
        backward_tuning_kwargs=dict(dgrad_optimization="rolling", token_back_mode="standalone_warps", input_dedup_mode="rank") if dedup_transport else None,
        dedup_peer_stride=world.local_world_size if dedup_transport else None,
        graph_replay=dedup_transport,
    )


# Mixed-CGA acceptance (G3/G4): upstream CI covers training-GLU mixed CGA only at EP1.
_MIXED_CGA_PHASE_INTERLEAVE = {"mixed_cga": True, "scheduling": "phase_interleave"}


@pytest.mark.parametrize(
    "ep_size,combine_format,sm_dispatch,rank_dedup",
    [
        pytest.param(ep, fmt, mode == "sm", dedup == "rank", id=f"combine-wgrad-ep{ep}-world{ep}-{mode}-{dedup}-{fmt}")
        for ep in (8, 16, 32)
        for mode, dedup in (("sm", "rank"), ("rolling", "rank"), ("sm", "off"), ("baseline", "off"))
        if ep == 16 or dedup == "rank"
        for fmt in ("bf16", "mxfp8")
    ],
)
def test_combine_wgrad_multinode(torchrun_world, ep_size, combine_format, sm_dispatch, rank_dedup, record_property):
    world = torchrun_world
    if world.world_size != ep_size or world.local_world_size != 4:
        pytest.skip(f"Combine–WGrad EP{ep_size} test requires {ep_size // 4} nodes with four ranks each")
    layout = [None] * ep_size
    dist.all_gather_object(layout, (socket.gethostname(), torch.cuda.get_device_capability(world.device)))
    assert all(capability == (10, 7) for _, capability in layout), layout
    hosts = [host for host, _ in layout]
    assert len(set(hosts)) == ep_size // 4 and hosts == [host for host in hosts[::4] for _ in range(4)], hosts
    # Route to the opposite half of the group so EP16 traffic crosses the old eight-offset boundary.
    _run_combine_wgrad_case(
        device=world.device,
        ep_group=dist.group.WORLD,
        rank=world.rank,
        world=ep_size,
        record_metrics=record_property,
        combine_format=combine_format,
        peer_stride=ep_size // 2,
        check_routes=True,
        sm_dispatch=sm_dispatch,
        rank_dedup=rank_dedup,
        replays=20,
    )


def _skip_unless_inference(world) -> None:
    from cudnn.moe_ep._megamoe_backend.mxfp8._arch import inference_architecture_for

    try:
        inference_architecture_for(torch.cuda.get_device_capability(world.device))
    except NotImplementedError as error:
        pytest.skip(str(error))


def _skip_forward_tuning_declined(world, tuning: dict, combine_format: str) -> None:
    """Skip a training case whose forward tuning this architecture declines (see MegaMoeArchitecture)."""

    from cudnn import MoeEpTuningConfig
    from cudnn.moe_ep._megamoe_backend.mxfp8._arch import architecture_for

    architecture = architecture_for(torch.cuda.get_device_capability(world.device))
    try:
        architecture.validate_forward_tuning("training_forward_tuning", MoeEpTuningConfig(**tuning), combine_format)
    except NotImplementedError as error:
        pytest.skip(str(error))


@pytest.mark.parametrize("ep_size", [pytest.param(ep, id=f"ep{ep}") for ep in (8, 12, 16)])
def test_mxfp8_forward_multinode_mixed_cga_matches_reference(torchrun_world, ep_size):
    world = torchrun_world
    _skip_unless_inference(world)
    if world.world_size != ep_size or world.local_world_size != 4:
        pytest.skip(
            f"EP{ep_size} mixed-CGA inference requires torchrun WORLD_SIZE={ep_size}, LOCAL_WORLD_SIZE=4; "
            f"got WORLD_SIZE={world.world_size}, LOCAL_WORLD_SIZE={world.local_world_size}"
        )
    try:
        _run_forward_output_case(
            device=world.device,
            ep_group=dist.group.WORLD,
            ep_rank=world.rank,
            ep_size=ep_size,
            expected_global_ranks=tuple(range(ep_size)),
            tuning_kwargs=_MIXED_CGA_PHASE_INTERLEAVE,
        )
        dist.barrier()
    finally:
        from cudnn.moe_ep._megamoe_backend._runtime import (
            get_runtime_manager,
        )

        get_runtime_manager().shutdown()
        dist.barrier()


@pytest.mark.parametrize("ep_size", [pytest.param(ep, id=f"ep{ep}") for ep in (8, 16, 32)])
def test_stateless_training_multinode_mixed_cga_matches_independent_reference(torchrun_world, ep_size):
    world = torchrun_world
    _skip_forward_tuning_declined(world, _MIXED_CGA_PHASE_INTERLEAVE, "bf16")
    if world.world_size != ep_size:
        pytest.skip(f"EP{ep_size} mixed-CGA training requires torchrun WORLD_SIZE={ep_size}; got WORLD_SIZE={world.world_size}")

    _run_backward_reference_case(
        device=world.device,
        ep_group=dist.group.WORLD,
        ep_rank=world.rank,
        ep_size=ep_size,
        combine_format="bf16",
        forward_tuning_kwargs=_MIXED_CGA_PHASE_INTERLEAVE,
    )


@pytest.mark.parametrize("token_back_mode", ["epi_warps", "standalone_warps"])
def test_mxfp8_forward_multinode_fc2_bulk_store_matches_reference(torchrun_world, token_back_mode):
    world = torchrun_world
    _skip_unless_inference(world)
    if world.world_size != 8 or world.local_world_size != 4:
        pytest.skip(
            "EP8 FC2 bulk-store inference requires torchrun WORLD_SIZE=8, LOCAL_WORLD_SIZE=4; "
            f"got WORLD_SIZE={world.world_size}, LOCAL_WORLD_SIZE={world.local_world_size}"
        )
    try:
        _run_forward_output_case(
            device=world.device,
            ep_group=dist.group.WORLD,
            ep_rank=world.rank,
            ep_size=8,
            expected_global_ranks=tuple(range(8)),
            hidden=256,
            tuning_kwargs={"fc2_bulk_store": "auto", "token_back_mode": token_back_mode},
        )
        dist.barrier()
    finally:
        from cudnn.moe_ep._megamoe_backend._runtime import (
            get_runtime_manager,
        )

        get_runtime_manager().shutdown()
        dist.barrier()


@pytest.mark.parametrize("combine_format", ["bf16", "mxfp8"])
@pytest.mark.parametrize("token_back_mode", ["epi_warps", "standalone_warps"])
def test_stateless_training_multinode_fc2_bulk_store_matches_independent_reference(torchrun_world, token_back_mode, combine_format):
    world = torchrun_world
    _skip_forward_tuning_declined(world, {"fc2_bulk_store": "auto", "token_back_mode": token_back_mode}, combine_format)
    if world.world_size != 8:
        pytest.skip(f"EP8 FC2 bulk-store training requires torchrun WORLD_SIZE=8; got WORLD_SIZE={world.world_size}")

    _run_backward_reference_case(
        device=world.device,
        ep_group=dist.group.WORLD,
        ep_rank=world.rank,
        ep_size=8,
        combine_format=combine_format,
        forward_tuning_kwargs={"fc2_bulk_store": "auto", "token_back_mode": token_back_mode},
        hidden=256,
    )


def test_stateless_training_ep32_uneven_tokens_forward_backward_matches_reference(
    torchrun_world,
):
    world = torchrun_world
    if world.world_size != 32:
        pytest.skip("EP32 uneven-token training requires torchrun WORLD_SIZE=32; " f"got WORLD_SIZE={world.world_size}")

    _run_backward_reference_case(
        device=world.device,
        ep_group=dist.group.WORLD,
        ep_rank=world.rank,
        ep_size=32,
        combine_format="bf16",
        uneven_token_input=True,
    )


@pytest.mark.parametrize(
    "rank_zero_schema_delta",
    [
        pytest.param(
            1,
            id="backward-ep8-world8-abi-mismatch",
        ),
    ],
)
def test_training_prepare_multinode_rejects_rank_schema_mismatch(
    torchrun_world,
    monkeypatch,
    rank_zero_schema_delta,
):
    world = torchrun_world
    if world.world_size != 8 or world.local_world_size != 4:
        pytest.skip(
            "EP8 ABI mismatch requires torchrun WORLD_SIZE=8, "
            "LOCAL_WORLD_SIZE=4; got "
            f"WORLD_SIZE={world.world_size}, "
            f"LOCAL_WORLD_SIZE={world.local_world_size}"
        )

    from cudnn import MoeEp, MoeEpFc1WeightLayout
    from cudnn.moe_ep._megamoe_backend.mxfp8 import (
        _training_resources as training_resources,
    )

    build_facts = training_resources._build_training_abi_facts

    def build_rank_divergent_facts(*args, **kwargs):
        facts = build_facts(*args, **kwargs)
        if world.rank == 0:
            facts = {
                **facts,
                "schema_version": int(facts["schema_version"]) + rank_zero_schema_delta,
            }
        return facts

    monkeypatch.setattr(
        training_resources,
        "_build_training_abi_facts",
        build_rank_divergent_facts,
    )

    op = MoeEp(
        _moe_ep_config(
            num_experts=16,
            hidden_size=128,
            intermediate_size=256,
            top_k=2,
            ep_group=dist.group.WORLD,
            max_tokens_per_rank=8,
            physical_recv_pool_rows=128,
            drop_on_overflow=True,
            combine_format="bf16",
            fc1_weight_layout=(MoeEpFc1WeightLayout.GATE_UP_INTERLEAVED_32),
        )
    )
    caught_error = None
    try:
        try:
            op.prepare_training(device=world.device)
        except Exception as error:
            caught_error = error

        # Reachable only after the collective prepare path returns or raises on
        # every rank. The NCCL barrier blocks the host and launches no MoE
        # kernel or device-side assertion.
        dist.barrier(
            group=dist.group.WORLD,
            device_ids=[world.local_rank],
        )

        assert isinstance(caught_error, RuntimeError), f"rank {world.rank} expected RuntimeError from collective prepare, " f"got {caught_error!r}"
        message = str(caught_error)
        assert "symmetric workspace region counts differ" in message or "ABI differs" in message, f"rank {world.rank} got unexpected prepare error: {message}"
    finally:
        op.close()


@pytest.mark.parametrize("fused", [False, True])
def test_nvfp4_training_ep8_peer_preparation(torchrun_world, fused):
    """Use the same global batch and weight banks to check both kinds of peer arena."""
    from cudnn.moe_ep import (
        MoeEp,
        MoeEpConfig,
        MoeEpDataPathConfig,
        MoeEpModelConfig,
        MoeEpNvfp4ForwardWeights,
        MoeEpParallelConfig,
        MoeEpTrainingBackwardOutputs,
        MoeEpTrainingForwardOutputs,
        MoeFormat,
    )
    from moe_ep.test_nvfp4_megamoe_backward import _alloc_bundle, _ref_moe_swiglu_autograd, _require_sm100

    world = torchrun_world
    if world.world_size != 8:
        pytest.skip("requires EP8")
    _require_sm100()
    t, e, h, i, k = 32, 2, 256, 256, 2
    device = world.device
    batch, experts = t * world.world_size, e * world.world_size
    tokens = slice(world.rank * t, (world.rank + 1) * t)
    bank = slice(world.rank * e, (world.rank + 1) * e)
    cfg = MoeEpConfig(
        model=MoeEpModelConfig(num_experts=experts, hidden_size=h, intermediate_size=i, top_k=k),
        parallel=MoeEpParallelConfig(ep_group=dist.group.WORLD, max_tokens_per_rank=t),
        data_path=MoeEpDataPathConfig(compute_format=MoeFormat.NVFP4, nvfp4_fused_forward=fused),
    )
    with MoeEp(cfg) as op:
        requirements = op.prepare_training(device=device)
        record = _alloc_bundle(requirements, MoeEpTrainingForwardOutputs, device)
        out = _alloc_bundle(requirements, MoeEpTrainingBackwardOutputs, device)
        # Each rank has just 64 probability gradients per batch. Test each full
        # batch and each rank across batches, using the same cosine limits for both.
        generator = torch.Generator(device=device)

        def sample(*shape):
            return torch.randn(shape, device=device, generator=generator, dtype=torch.bfloat16)

        statistics = []
        for seed in range(17, 21):
            generator.manual_seed(seed)
            x, dy = sample(batch, h) * 0.5, sample(batch, h) * 0.5
            w1, w2 = sample(experts, 2 * i, h) * 0.1, sample(experts, h, i) * 0.1
            ids = sample(batch, experts).float().topk(k, dim=-1).indices.int()
            prob = sample(batch, k).float().softmax(dim=-1)
            fw, bw = MoeEpNvfp4ForwardWeights.from_master_2d(
                w1[bank],
                w2[bank],
                input_norm=2688.0 / x.abs().amax().float().reshape(1),
                fc1_norm_const=torch.full((e,), 1344.0, device=device),
                fused_forward=fused,
            )
            dw1, dw2 = torch.empty_like(w1[bank], dtype=torch.float32), torch.empty_like(w2[bank], dtype=torch.float32)
            y = op.training_forward(x[tokens], ids[tokens], prob[tokens], weights=fw, out=record)
            dx, dp, _ = op.training_backward(dy[tokens], ids[tokens], prob[tokens], weights=bw, forward_record=record, out=out, dw1=dw1, dw2=dw2)
            refs = _ref_moe_swiglu_autograd(x, w1, w2, ids, prob, dy)
            products = []
            for actual, ref, rows in zip((y, dx, dw1, dw2, dp), refs, (tokens, tokens, bank, bank, tokens)):
                a, b = actual.float().flatten(), ref[rows].flatten()
                products.append(torch.stack((a @ b, a @ a, b @ b)))
            statistics.append(torch.stack(products))

        local = torch.stack(statistics)
        gathered = [torch.empty_like(local) for _ in range(world.world_size)]
        dist.all_gather(gathered, local)
        stats = torch.stack(gathered)
        for group, totals in (("seed", stats.sum(dim=0)), ("rank", stats.sum(dim=1))):
            dot, norm_a_sq, norm_b_sq = totals.unbind(dim=-1)
            scores = dot / (norm_a_sq * norm_b_sq).sqrt()
            for name, values, limit in zip(("y", "dx", "dw1", "dw2", "dprob"), scores.T.tolist(), (0.96, 0.94, 0.94, 0.94, 0.94)):
                assert all(score > limit for score in values), f"{name} cosine by {group} must exceed {limit}: {values}"


@pytest.mark.parametrize("tokens,capacity_factor", [(256, None), (256, 2.0), (16, None)], ids=["full", "bounded", "sparse-static"])
def test_w4a8_training_peer_rotation(torchrun_world, tokens, capacity_factor):
    """Every rank both sends and receives, including the wraparound to group rank zero."""
    from cudnn import MoeEpConfig, MoeEpModelConfig, MoeEpTuningConfig, MoeEpW4A8

    world = torchrun_world
    if not world.supports_w4a8 or world.world_size < 2:
        pytest.skip("requires multiple W4A8 peers")
    local = 4
    sparse = tokens == 16
    model = MoeEpModelConfig(num_experts=local * world.world_size, hidden_size=512, intermediate_size=512, top_k=1 if sparse else 2)
    config = MoeEpConfig.for_w4a8_training(model, max_tokens_per_rank=tokens, ep_group=dist.group.WORLD, capacity_factor=capacity_factor)
    if sparse:
        # With one active expert a cluster can start directly on Linear2.
        config = replace(config, training_forward_tuning=MoeEpTuningConfig(), training_backward_tuning=MoeEpTuningConfig())
    torch.manual_seed(700 + world.rank)
    with MoeEpW4A8(config, device=world.device) as layer:
        # Identical inputs on every source, distinct weights on each destination.
        generator = torch.Generator(device=world.device).manual_seed(2301)
        x = torch.randn(tokens, model.hidden_size, device=world.device, dtype=torch.bfloat16, generator=generator, requires_grad=True)
        dy = torch.randn(x.shape, device=world.device, dtype=x.dtype, generator=generator)
        p = torch.rand(tokens, model.top_k, device=world.device, generator=generator, requires_grad=True)
        slots = torch.arange(tokens * model.top_k, device=world.device, dtype=torch.int32).view(tokens, -1) % (1 if sparse else local)

        def run(dest):
            x.grad = p.grad = None
            layer.zero_grad(set_to_none=True)
            with layer.accumulate_gradients():
                y = layer(x, slots + dest * local, p)
                y.backward(dy)
            return (y.detach(), x.grad, p.grad), (layer.fc1_weight.grad, layer.fc2_weight.grad)

        own, expected_dw = run(world.rank)
        neighbor = (world.rank + 1) % world.world_size
        expected = []
        for tensor in own:
            gathered = torch.empty((world.world_size, *tensor.shape), device=world.device, dtype=tensor.dtype)
            dist.all_gather_into_tensor(gathered.flatten(0, 1), tensor.contiguous())
            expected.append(gathered[neighbor])
        # Finish every collective before a rank-local numerical assertion.
        destinations = [neighbor, world.rank] * 4 if sparse else [neighbor]
        results = [run(dest) for dest in destinations]
        for dest, (routed, dw) in zip(destinations, results, strict=True):
            reference = own if dest == world.rank else expected
            for actual, target in zip((*routed, *dw), (*reference, *expected_dw), strict=True):
                torch.testing.assert_close(actual, target, rtol=1e-5, atol=1e-5)


def test_w4a8_all_peer_pairs(torchrun_world):
    """Check every source/destination pair in one step against a separate NCCL exchange."""
    from cudnn import MoeEpModelConfig, MoeEpW4A8

    world = torchrun_world
    if not world.supports_w4a8 or world.world_size < 2:
        pytest.skip("requires multiple W4A8 peers")
    # Keep whole MXFP8 blocks together when the receive side groups by expert.
    block, local = 32, 4
    tokens = block * world.world_size
    model = MoeEpModelConfig(num_experts=local * world.world_size, hidden_size=512, intermediate_size=512, top_k=2)
    device = world.device

    def exchange(value):
        result = torch.empty_like(value)
        dist.all_to_all_single(result, value.contiguous())
        return result

    torch.manual_seed(1103 + world.rank)
    with MoeEpW4A8.from_model(
        model, max_tokens_per_rank=tokens, ep_group=dist.group.WORLD, device=device, dtype=torch.float32, memory_policy="balanced", swiglu_io_precision="bf16"
    ) as layer:
        x = torch.randn(tokens, model.hidden_size, device=device, dtype=torch.bfloat16)
        dy = torch.randn_like(x)
        p = torch.rand(tokens, model.top_k, device=device)
        destinations = torch.arange(world.world_size, dtype=torch.int32, device=device).repeat_interleave(block)
        slots = torch.arange(model.top_k, dtype=torch.int32, device=device) + (world.rank % 2) * model.top_k
        ids = destinations[:, None] * local + slots

        def step(inputs, indices, scores, grad):
            inputs.requires_grad_()
            scores.requires_grad_()
            y = layer(inputs, indices, scores)
            dx, dp, dw1, dw2 = torch.autograd.grad(y, (inputs, scores, *layer.parameters()), grad)
            return (y.detach(), dx, dp), (dw1, dw2)

        # NCCL transposes the source-major blocks to expert owners. Their
        # reference calls route entirely locally, with identical weights.
        owned, expected_dw = step(exchange(x), exchange(ids), exchange(p), exchange(dy))
        expected = tuple(exchange(t) for t in owned)
        actual, dw = step(x, ids, p, dy)
        for result, reference in zip(actual, expected, strict=True):
            torch.testing.assert_close(result, reference, rtol=1e-5, atol=1e-5)
        for result, reference in zip(dw, expected_dw, strict=True):
            # Arrival order permutes entire 32-row blocks in the WGrad
            # reduction. Check both aggregate and worst-element error
            # relative to each expert's own scale, including idle experts.
            for order in (2, float("inf")):
                scale = torch.linalg.vector_norm(reference, ord=order, dim=(-2, -1))
                error = torch.linalg.vector_norm(result - reference, ord=order, dim=(-2, -1))
                assert torch.all(error <= 1e-5 * scale), (order, error, scale)


def test_w4a8_rank_partial_combine(torchrun_world):
    """Each owner contributes one rounded BF16 partial for Y and dX."""
    from cudnn import MoeEpModelConfig, MoeEpW4A8

    world = torchrun_world
    if not world.supports_w4a8 or world.world_size < 2:
        pytest.skip("requires multiple W4A8 peers")
    device = world.device
    tokens = 128
    model = MoeEpModelConfig(num_experts=4 * world.world_size, hidden_size=512, intermediate_size=512, top_k=4)
    options = dict(max_tokens_per_rank=tokens, ep_group=dist.group.WORLD, device=device, swiglu_io_precision="bf16")
    torch.manual_seed(913 + world.rank)
    x = torch.randn(tokens, 512, device=device, dtype=torch.bfloat16, requires_grad=True)
    dy = torch.randn_like(x)
    scores = torch.rand(tokens, 4, device=device)
    # Non-adjacent choices belong to the same expert owner.
    ids = torch.tensor([0, 4, 1, 5], device=device, dtype=torch.int32).repeat(tokens, 1)
    ids.add_(4 * world.rank).remainder_(model.num_experts)

    def evaluate(layer, probs):
        y = layer(x, ids, probs)
        return y.detach(), torch.autograd.grad(y, x, dy)[0]

    with MoeEpW4A8.from_model(model, **options) as flat:
        masters = flat.state_dict()
        first = evaluate(flat, scores * (ids // 4 == world.rank))
        second = evaluate(flat, scores * (ids // 4 != world.rank))
        expected = tuple((a.float() + b.float()).bfloat16() for a, b in zip(first, second))
        unrounded = evaluate(flat, scores)

    with MoeEpW4A8.from_model(model, **options, combine_reduction="rank_bf16") as grouped:
        grouped.load_state_dict(masters)
        result = evaluate(grouped, scores)
        for value, want, control in zip(result, expected, unrounded, strict=True):
            assert not torch.equal(want, control)
            torch.testing.assert_close(value, want, rtol=0, atol=0)


def test_w4a8_training_resume(torchrun_world):
    """Resume AdamW on live shards, including packed-weight invalidation after a later step."""
    from cudnn import MoeEpModelConfig, MoeEpW4A8

    world = torchrun_world
    if not world.supports_w4a8 or world.world_size < 2:
        pytest.skip("requires multiple W4A8 peers")
    model = MoeEpModelConfig(num_experts=4 * world.world_size, hidden_size=512, intermediate_size=512, top_k=2)
    device = world.device
    torch.manual_seed(903 + world.rank)
    with MoeEpW4A8.from_model(model, max_tokens_per_rank=256, ep_group=dist.group.WORLD, device=device, dtype=torch.float32, memory_policy="balanced") as layer:
        opt = torch.optim.AdamW(layer.parameters(), lr=0.001)
        x = torch.randn(128, 512, device=device, dtype=torch.bfloat16)
        ids = torch.rand(128, model.num_experts, device=device).topk(2).indices.int()
        p = torch.rand(128, 2, device=device)
        dy = torch.randn_like(x)

        def step():
            opt.zero_grad(set_to_none=True)
            y = layer(x, ids, p)
            y.backward(dy)
            opt.step()
            return y.detach()

        step()
        saved = layer.training_state_dict(opt)
        expected = step()
        reference = layer.training_state_dict(opt)
        layer.refresh_weights()
        layer.load_training_state_dict(opt, saved)
        assert all(param.grad is None for param in layer.parameters())
        with pytest.raises(RuntimeError, match="stale"):
            layer(x, ids, p, is_first_microbatch=False)
        torch.testing.assert_close(step(), expected, rtol=0, atol=0)
        resumed = layer.training_state_dict(opt)
        for key in ("weights", "state"):
            torch.testing.assert_close(resumed[key], reference[key], atol=1e-6, rtol=1e-5)


def test_w4a8_first_forward_preflight(torchrun_world, monkeypatch):
    """Reject one rank's invalid second batch before any rank dispatches the first."""
    from cudnn import MoeEpModelConfig, MoeEpW4A8

    world = torchrun_world
    if not world.supports_w4a8 or world.world_size < 2:
        pytest.skip("requires multiple W4A8 peers")
    model = MoeEpModelConfig(num_experts=4 * world.world_size, hidden_size=512, intermediate_size=512, top_k=2)
    with MoeEpW4A8.from_model(model, max_tokens_per_rank=8, ep_group=dist.group.WORLD, device=world.device) as layer:
        layer.prepare()
        x = torch.zeros(8, 512, device=world.device, dtype=torch.bfloat16)
        ids = torch.zeros(8, 2, device=world.device, dtype=torch.int32)
        p = torch.full((8, 2), 0.5, device=world.device)
        with monkeypatch.context() as patch:
            patch.setattr(layer._executor, "forward", lambda *args, **kwargs: pytest.fail("dispatched before preflight"))
            stream = torch.cuda.Stream() if world.rank == 0 else torch.cuda.current_stream()
            with torch.cuda.stream(stream), pytest.raises(RuntimeError, match="stream bound"), layer.accumulate_gradients():
                pytest.fail("entered accumulation on an invalid stream")
            with (
                pytest.raises(TypeError if world.rank == 0 else RuntimeError, match="pair of gradient tensors"),
                layer.accumulate_gradients(out=() if world.rank == 0 else None),
            ):
                pytest.fail("accepted invalid gradient buffers")
            with torch.cuda.stream(stream), pytest.raises(RuntimeError, match="stream bound"):
                layer(x, ids, p)
            with pytest.raises(TypeError if world.rank == 0 else RuntimeError, match="contiguous torch.int32"):
                layer.forward_microbatches([(x, ids, p), (x, ids.long() if world.rank == 0 else ids, p)])
            with pytest.raises(RuntimeError, match="microbatch count"):
                layer.forward_microbatches([(x, ids, p)] * (1 if world.rank == 0 else 2))

        def fail(*args, **kwargs):
            raise RuntimeError("staging failed")

        def fail_before_launch(*args, **kwargs):
            raise RuntimeError("launched before staging succeeded")

        with monkeypatch.context() as patch:
            if world.rank == 0:
                patch.setattr(layer._executor, "_stage", fail)
            patch.setattr(layer._executor, "_run_forward", fail_before_launch)
            with pytest.raises(RuntimeError) as caught:
                layer(x, ids, p)
        # Agree before retry so a regression cannot send one rank into the kernel alone.
        errors = [None] * world.world_size
        dist.all_gather_object(errors, str(caught.value))
        assert all("staging failed" in error for error in errors), errors
        with layer.accumulate_gradients():
            assert layer(x, ids, p).shape == x.shape


def test_w4a8_direct_training_preflight(torchrun_world, monkeypatch):
    """A rejected first call must leave every rank able to retry the same role."""
    from cudnn import MoeEp, MoeEpConfig, MoeEpModelConfig, MoeEpTrainingBackwardOutputs, MoeEpTrainingWgradOutputs
    from cudnn.moe_ep import _autotune
    from cudnn.moe_ep._megamoe_backend.mxfp8 import _training_execute

    world = torchrun_world
    if not world.supports_w4a8 or world.world_size < 2:
        pytest.skip("requires multiple W4A8 peers")
    model = MoeEpModelConfig(num_experts=4 * world.world_size, hidden_size=512, intermediate_size=512, top_k=2)
    config = MoeEpConfig.for_w4a8_training(model, max_tokens_per_rank=8, ep_group=dist.group.WORLD)
    device = world.device
    with MoeEp(config) as op:
        w1 = torch.zeros(4, 1024, 512, device=device)
        w2 = torch.zeros(4, 512, 512, device=device)
        weights = op.quantize_weights(w1, w2)
        x = torch.ones(8, 512, device=device, dtype=torch.bfloat16)
        ids = torch.arange(16, device=device, dtype=torch.int32).view(8, 2) % model.num_experts
        p = torch.full((8, 2), 0.5, device=device)

        def fail(*args, **kwargs):
            raise RuntimeError("injected candidate failure")

        def tune():
            return op.autotune_training_backward(
                x,
                x,
                ids,
                p,
                forward_weights=weights.forward,
                backward_weights=weights.backward,
                candidates=[config.training_backward_tuning],
                warmup_iters=0,
                timed_iters=1,
            )

        for module, name in ((_autotune, "allocate_training_outputs"), (_training_execute, "compile_backward_or_get")):
            with monkeypatch.context() as patch:
                if world.rank == 0:
                    patch.setattr(module, name, fail)
                with pytest.raises(RuntimeError, match="injected candidate failure"):
                    tune()
        assert tune().winner == config.training_backward_tuning

        reqs = op.prepare_training(device=device, enable_inline_wgrad=True)
        fwd, bwd = _allocate_stateless_training_outputs(reqs, device, op.training_symmetric_buffers())
        for rank in (0, 1):
            out = replace(fwd, fc1_sfa=fwd.fc1_sfa[:0]) if world.rank == rank else fwd
            with pytest.raises(ValueError if world.rank == rank else RuntimeError, match="fc1_sfa shape"):
                op.training_forward(x, ids, p, weights=weights.forward, out=out)
        op.training_forward(x, ids, p, weights=weights.forward, out=fwd)
        saved = fwd.saved_state()
        with pytest.raises(TypeError if world.rank == 0 else RuntimeError, match="saved_state"):
            op.training_backward(x, ids, p, weights=weights.backward, saved_state=() if world.rank == 0 else saved, out=bwd)
        dx, dp, _ = op.training_backward(x, ids, p, weights=weights.backward, saved_state=saved, out=bwd)
        assert dx.count_nonzero() == dp.count_nonzero() == 0

        def inline(dw):
            out = MoeEpTrainingBackwardOutputs(grad_activation=bwd.grad_activation, dprob=bwd.dprob)
            return op.training_backward_with_wgrad(x, ids, p, weights=weights.backward, out=out, wgrad_out=dw, **saved._asdict())

        dw = MoeEpTrainingWgradOutputs(torch.empty(4, 512, 1024, device=device), torch.empty_like(w2))
        with pytest.raises(TypeError if world.rank == 1 else RuntimeError, match="MoeEpTrainingWgradOutputs"):
            inline(None if world.rank == 1 else dw)
        inline(dw)
        assert dw.fc1.count_nonzero() == dw.fc2.count_nonzero() == 0


def test_w4a8_training_peer_mapping_failure(torchrun_world, monkeypatch):
    """One missing peer must abort preparation on every rank before transport."""
    from cudnn import MoeEpModelConfig, MoeEpW4A8
    from cudnn.moe_ep._megamoe_backend._comm import SymmetricSlab

    world = torchrun_world
    if not world.supports_w4a8 or world.world_size < 2:
        pytest.skip("requires multiple W4A8 peers")
    model = MoeEpModelConfig(num_experts=4 * world.world_size, hidden_size=512, intermediate_size=512, top_k=2)

    def unavailable(slab):
        raise RuntimeError("injected missing peer mapping")

    if world.rank == world.world_size - 1:
        monkeypatch.setattr(SymmetricSlab, "initialize_mapping", unavailable)
    with MoeEpW4A8.from_model(model, max_tokens_per_rank=256, ep_group=dist.group.WORLD, device=world.device) as layer:
        with pytest.raises(RuntimeError, match="injected missing peer mapping"):
            layer.prepare()


@pytest.mark.parametrize("policy,backend", [("balanced", "nvshmem"), ("compact", "nvshmem"), ("pipelined", "nvshmem"), ("pipelined", "torch")])
def test_w4a8_lossless_skew_replay(torchrun_world, policy, backend):
    """Change from a single window to all routes targeting one rank inside a captured step."""
    from cudnn import MoeEpModelConfig, MoeEpW4A8

    world = torchrun_world
    if not world.supports_w4a8 or world.world_size < 2:
        pytest.skip("requires multiple W4A8 peers")
    tokens = 513
    model = MoeEpModelConfig(num_experts=4 * world.world_size, hidden_size=512, intermediate_size=512, top_k=2)
    options = dict(max_tokens_per_rank=tokens, ep_group=dist.group.WORLD, device=world.device, symmetric_backend=backend)
    stream = torch.cuda.Stream(device=world.device)
    stream.wait_stream(torch.cuda.current_stream(world.device))
    with torch.cuda.stream(stream):
        torch.manual_seed(731 + world.rank)
        x = torch.randn((tokens, 512), device=world.device, dtype=torch.bfloat16, requires_grad=True)
        p = torch.rand(tokens, 2, device=world.device, requires_grad=True)
        dy = torch.randn_like(x)
        hot = torch.arange(2 * tokens, dtype=torch.int32, device=world.device).view(-1, 2) % 4
        ids = hot + 4 * world.rank

        def step(layer, routes):
            y = layer(x, routes, p)
            return y.detach(), *torch.autograd.grad(y, (x, p, *layer.parameters()), dy)

        with MoeEpW4A8.from_model(model, **options, fc1_ring_slots=0) as full:
            masters = full.state_dict()
            reference = step(full, hot)

        with MoeEpW4A8.from_model(model, **options, memory_policy=policy, combine_reduction="rank_bf16") as layer:
            layer.load_state_dict(masters)
            with pytest.raises(ValueError, match="identical expert shards"):
                layer.make_replica_reducer(dist.group.WORLD)
            assert layer.route_window_size < layer.receive_capacity
            step(layer, ids)
            graph = torch.cuda.CUDAGraph()
            try:
                with torch.cuda.graph(graph, stream=stream):
                    actual = step(layer, ids)
                ids.copy_(hot)
                graph.replay()
                for got, want in zip(actual[:3], reference[:3], strict=True):
                    torch.testing.assert_close(got, want, atol=1e-5, rtol=1e-5)
                # Splitting the reduction changes the rounding of each BF16 partial gradient.
                for got, want in zip(actual[3:], reference[3:], strict=True):
                    norm = torch.linalg.vector_norm(want.float())
                    assert torch.linalg.vector_norm(got.float() - want.float()) <= 0.04 * norm
            finally:
                graph.reset()


@pytest.fixture
def replica_world(torchrun_world):
    # This case switches from the suite's WORLD EP group to one EP shard
    # per process. Release the previous binding before and after the switch.
    from cudnn.moe_ep._megamoe_backend._runtime import get_runtime_manager

    manager = get_runtime_manager()
    manager.shutdown()
    dist.barrier()
    try:
        yield torchrun_world
    finally:
        manager.shutdown()
        dist.barrier()


def test_w4a8_replica_reduction(replica_world):
    """Check two optimizer steps and one reduction per step over identical replicas."""
    from cudnn import MoeEpModelConfig, MoeEpW4A8

    world = replica_world
    if not world.supports_w4a8 or world.world_size < 2:
        pytest.skip("requires multiple W4A8 ranks")
    device = world.device
    model = MoeEpModelConfig(num_experts=8, hidden_size=512, intermediate_size=512, top_k=2)
    torch.manual_seed(739)
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream), MoeEpW4A8.from_model(model, max_tokens_per_rank=128, device=device, dtype=torch.float32, memory_policy="balanced") as layer:
        reducer = layer.make_replica_reducer(dist.group.WORLD)
        params = tuple(layer.parameters())
        optimizer = torch.optim.SGD(params, lr=0.1)
        calls = []

        def reduce_once(buffers):
            calls.append(1)
            reducer(buffers)

        torch.manual_seed(world.rank + 1)
        for iteration in range(2):
            optimizer.zero_grad(set_to_none=True)
            x = torch.randn(63, 512, dtype=torch.bfloat16, device=device)
            ids = torch.rand(63, 8, device=device).topk(2).indices.int()
            scores = torch.rand(63, 2, device=device)
            dy = torch.randn_like(x)
            expected = torch.autograd.grad(layer(x, ids, scores), params, dy)
            for g in expected:
                dist.all_reduce(g, group=dist.group.WORLD)
                g.div_(world.world_size)
            before = [p.detach().clone() for p in params]
            with layer.accumulate_gradients(reducer=reduce_once):
                layer(x, ids, scores).backward(dy)
            assert len(calls) == iteration + 1
            optimizer.step()
            for p, initial, grad in zip(params, before, expected):
                torch.testing.assert_close(p.grad, grad, rtol=1e-5, atol=1e-5)
                torch.testing.assert_close(p, initial - 0.1 * grad, rtol=1e-5, atol=1e-5)
