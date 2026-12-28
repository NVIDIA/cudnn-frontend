# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Product ABI and CUDA Graph replay checks for Rubin BF16 Shared Expert forward."""

import errno
import functools
import socket
from dataclasses import replace

import pytest
import torch
import torch.distributed as dist

from determinism_utils import assert_bitwise, snapshot
from moe_ep.moe_ep_test_support import _training_config, _training_operand_replay_tensors, quantize_mxfp8
from moe_ep.test_moe_ep_multinode import torchrun_world as torchrun_world


def _pack_probe_weights(experts, hidden, intermediate, device, *, fc2_byte=0x38):
    from cudnn import MoeEpNativeForwardWeights, MoeEpNativeWeight, MoeEpNativeWeightLayout

    def make_weight(reduction, output, layout, columns, value):
        payload = torch.empty_strided(
            (experts, reduction, output),
            (reduction * output, 1, reduction),
            dtype=torch.float8_e4m3fn,
            device=device,
        )
        raw = payload.view(torch.uint8)
        raw.zero_()
        # E4M3 1.0 and E8M0 unit scale. Two FC1 columns are gate/up for the
        # first neuron in the native 32-column strip order.
        for column in columns:
            raw[:, 0, column].fill_(value)
        scale = torch.full((experts, output * (reduction // 32)), 127, dtype=torch.uint8, device=device)
        return MoeEpNativeWeight(payload, scale.view(torch.float8_e8m0fnu), layout)

    return MoeEpNativeForwardWeights(
        fc1=make_weight(hidden, 2 * intermediate, MoeEpNativeWeightLayout.FORWARD_FC1_GATE_UP_INTERLEAVED_32_V1, (0, 32), 0x38),
        fc2=make_weight(intermediate, hidden, MoeEpNativeWeightLayout.FORWARD_FC2_K_MAJOR_V1, (0,), fc2_byte),
    )


@pytest.mark.L0
@pytest.mark.gpu_exclusive
@pytest.mark.moe_ep_multinode
def test_shared_expert_bf16_product_abi(torchrun_world):
    import cuda.bindings.driver as cuda
    import cutlass
    from cutlass.cutlass_dsl import Int32, Int64

    from cudnn.moe_ep._contracts import training_preflight
    from cudnn.moe_ep._megamoe_backend._runtime import get_runtime_manager
    from cudnn.moe_ep._megamoe_backend._workspace import BufferRegion, WorkspaceOwner, WorkspaceRequirements
    from cudnn.moe_ep._megamoe_backend.cutedsl_src.kernel_src.rubin.training.mega.fwd_glu.shared_expert_entry import (
        RubinTrainingSharedExpertFwd,
    )
    from cudnn.moe_ep._megamoe_backend.cutedsl_src.quant_def import CombineFormat
    from cudnn.moe_ep._megamoe_backend.mxfp8._adapter import _to_blocked_bytes
    from cudnn.moe_ep._megamoe_backend.mxfp8._compile import prepare_environment, prepare_mixed_cga_launch
    from cudnn.moe_ep._megamoe_backend.mxfp8._launch import _to_cute, _to_cute_ptr
    from cudnn.moe_ep._megamoe_backend.mxfp8._training_stage import Mxfp8TrainingStager

    world = torchrun_world
    if world.world_size != 4 or world.local_world_size != 4:
        pytest.skip("shared-forward ABI probe requires single-node EP4")
    device, rank = world.device, world.rank
    hidden, intermediate, capacity, padding = 1024, 512, 129, 128
    physical_rows = 640
    config = _training_config(
        ep_size=4,
        ep_rank=rank,
        ep_global_ranks=(0, 1, 2, 3),
        ep_group=dist.group.WORLD,
        num_experts=8,
        hidden_size=hidden,
        intermediate_size=intermediate,
        max_tokens_per_rank=capacity,
        physical_recv_pool_rows=physical_rows,
    )
    preflight = functools.partial(training_preflight, config, device=device)
    with preflight(stage="shared ABI construct"):
        arch, clusters = prepare_environment(device)
        assert arch == (10, 7)
        mix = prepare_mixed_cga_launch(device, fallback_max_active_clusters=clusters)
        assert mix.fallback_cluster_count > 0
        kernel = RubinTrainingSharedExpertFwd(
            mma_tiler_mnk=(256, 256, 128),
            cluster_shape_mnk=(4, 1, 1),
            use_2cta_instrs=True,
            group_hint=384,
            schedule_mode="grouped",
            token_padding_block=padding,
            sf_padding_block=padding,
            load_balance_mode="atomic_counter",
            static_expert_shape=(2, 2 * intermediate, hidden),
            force_static_sched=True,
            ab_dtype=cutlass.Float8E4M3FN,
            sf_vec_size=32,
            world_size=4,
            local_rank=0,
            num_topk=2,
            max_tokens_per_rank=capacity,
            data_token_capacity=physical_rows,
            hidden=hidden,
            launch_cluster_count=mix.launch_cluster_count,
            fallback_cluster_shape_mn=(2, 1),
            preferred_cluster_count=mix.preferred_cluster_count,
            fallback_cluster_count=mix.fallback_cluster_count,
            comm_clusters=9,
            comm_warps=(4, 2),
            token_back_mode="standalone_warps",
            epi_flag_batch=(4, 2),
            flag_batch=1,
            gate_up_clamp=None,
            generate_c=True,
            use_stg_fc1=True,
            combine_format=CombineFormat.parse("bf16"),
            enable_col_quant=True,
        )
        assert kernel.routed.pool_token_capacity == physical_rows
        local, symmetric = kernel.workspace_layout
        requirements = WorkspaceRequirements(
            max_tokens_per_rank=capacity,
            symmetric_regions=(
                BufferRegion("input", capacity * hidden, 128),
                BufferRegion("input_sf", 2 * padding * (hidden // 32), 128),
                BufferRegion("output", capacity * hidden * 2, 128),
                BufferRegion("kernel_shared_workspace", symmetric[0], symmetric[1]),
            ),
            local_regions=(BufferRegion("kernel_local_workspace", local[0], local[1]),),
        )
    runtime = get_runtime_manager().acquire(config, device)
    owner = WorkspaceOwner(requirements, runtime)
    try:
        owner.allocate_collectively(lambda label: preflight(stage=label))
        view = owner.views(capacity)
        torch.cuda.current_stream(device).synchronize()
        dist.barrier()
        with preflight(stage="shared ABI buffers"):
            activation = view.symmetric["input"].view(torch.float8_e4m3fn).view(capacity, hidden)
            activation_sf = view.symmetric["input_sf"].view(torch.float8_e8m0fnu).view(2 * padding, hidden // 32)
            output = view.symmetric["output"].view(torch.bfloat16).view(capacity, hidden)
            overflow = torch.zeros((1,), dtype=torch.int32, device=device)
            routing = torch.empty((capacity, 2), dtype=torch.int32, device=device)
            scores = torch.empty((capacity, 2), dtype=torch.float32, device=device)
            # The GEMM reads the extents from a rank-2 view and builds its own
            # atom layout over the blocked bytes.
            shared_sf = torch.empty_like(activation_sf)
            shared_output = torch.empty_like(output)
            source = torch.zeros((capacity, hidden), dtype=torch.bfloat16, device=device)
            source[:, 0].fill_(1)
            source_routes = torch.empty_like(routing)
            source_scores = torch.ones_like(scores)
            stager = Mxfp8TrainingStager(hidden, 2)
            routed_weights = _pack_probe_weights(2, hidden, intermediate, device)
            shared_weights = [
                _pack_probe_weights(1, hidden, intermediate, device),
                _pack_probe_weights(1, hidden, intermediate, device, fc2_byte=0x40),
            ]
            aux = kernel.get_aux_output_shapes()

            def saved_outputs():
                result = {}
                for name, shape in aux.items():
                    if name.endswith("_c"):
                        result[name] = torch.empty(shape, dtype=torch.bfloat16, device=device)
                    elif name.endswith("_sf"):
                        result[name] = torch.empty(shape, dtype=torch.uint8, device=device)
                    else:
                        stride = (1, shape[0]) if name.startswith("shared") else (shape[1], 1)
                        result[name] = torch.empty_strided(shape, stride, dtype=torch.float8_e4m3fn, device=device)
                return result

            saved = [saved_outputs(), saved_outputs()]
            mapping = view.peer_mapping
            peer_offsets = mapping.offsets + (0,) * (kernel.mapper_offset_count - mapping.world_size)
            peer_addresses = (mapping.base_address, *peer_offsets)
            shared_ptr = _to_cute_ptr(view.symmetric["kernel_shared_workspace"], assumed_align=symmetric[1])
            local_workspace = view.local["kernel_local_workspace"]
            local_ptr = _to_cute_ptr(local_workspace, assumed_align=local[1])
            workspace = kernel.routed._mega_device_workspace
            active_rows = local_workspace.narrow(0, kernel._token_count_offset, 4).view(torch.int32)
            count_region = kernel.routed.col_quant_sizes_region
            route_counts = local_workspace.narrow(0, workspace.offset(count_region), workspace.nbytes(count_region)).view(torch.int32)

            def bind(tokens, bundle, *, compile_signature=False):
                weights = shared_weights[bundle]
                scalar_args = (
                    (Int32(tokens), *(Int64(address) for address in peer_addresses), Int32(mapping.rank))
                    if compile_signature
                    else (tokens, *peer_addresses, mapping.rank)
                )
                return (
                    _to_cute(activation),
                    _to_cute(activation_sf),
                    _to_cute(routing),
                    _to_cute(scores, assumed_align=4),
                    _to_cute(routed_weights.fc1.payload),
                    _to_cute(routed_weights.fc1.scale),
                    _to_cute(routed_weights.fc2.payload),
                    _to_cute(routed_weights.fc2.scale),
                    _to_cute(activation),
                    _to_cute(shared_sf, dynamic_layout=False),
                    _to_cute(weights.fc1.payload),
                    _to_cute(weights.fc1.scale),
                    _to_cute(weights.fc2.payload),
                    _to_cute(weights.fc2.scale),
                    _to_cute(output),
                    _to_cute(shared_output),
                    *(
                        _to_cute(saved[bundle][name], assumed_align=128, dynamic_layout=False)
                        for name in (
                            "fc1_c",
                            "shared_fc1_c",
                            "col_quant_data",
                            "col_quant_sf",
                            "shared_col_quant_data",
                            "shared_col_quant_sf",
                        )
                    ),
                    _to_cute(overflow, assumed_align=4, dynamic_layout=False),
                    local_ptr,
                    shared_ptr,
                    *scalar_args,
                    cuda.CUstream(runtime.current_stream().cuda_stream),
                )

        def stage(tokens, owner_rank):
            source_routes[:, 0].fill_(owner_rank * 2)
            source_routes[:, 1].fill_(owner_rank * 2 + 1)
            # Poison unused rows with a finite neutral scale before packing.
            activation_sf.view(torch.uint8).fill_(127)
            stager.stage(source[:tokens], source_routes[:tokens], source_scores[:tokens], activation, activation_sf, routing, scores)
            shared_sf.view(torch.uint8).flatten().copy_(_to_blocked_bytes(activation_sf))

        with preflight(stage="shared ABI compile before communication"):
            compiled = kernel.aot_compile(*bind(capacity, 0, compile_signature=True))

        def eager(tokens, owner_rank, bundle=0):
            with preflight(stage="shared ABI stage bindings"):
                stage(tokens, owner_rank)
                args = bind(tokens, bundle)
            compiled(*args)

        eager(capacity, (rank + 1) % 4)
        all_routes = output[:capacity, 0].clone()
        shared_reference = shared_output[:capacity].clone()
        with preflight(stage="shared ABI baseline outputs"):
            assert overflow.item() == 0
            assert bool((all_routes > 0).all())
            assert bool((shared_reference[:, 0] > 0).all())

        eager(0, (rank + 1) % 4, bundle=1)
        with preflight(stage="shared ABI empty group"):
            assert active_rows.item() == 0
            assert overflow.item() == 0
            assert torch.count_nonzero(route_counts).item() == 0
        eager(0 if rank == 0 else 1, (rank + 1) % 4, bundle=1)
        with preflight(stage="shared ABI empty local rank"):
            assert overflow.item() == 0
            expected = 0 if rank == 1 else 1
            assert torch.equal(route_counts, torch.full_like(route_counts, expected))
        eager(1, (rank + 1) % 4, bundle=1)
        eager(capacity, (rank + 1) % 4, bundle=1)
        with preflight(stage="shared ABI dynamic extent and new addresses"):
            torch.testing.assert_close(output[:, 0], all_routes, atol=0, rtol=0)
            torch.testing.assert_close(shared_output, shared_reference * 2, atol=0, rtol=0)

        eager(capacity, 0)
        # All 516 first-expert routes fit, occupying all five padded blocks.
        with preflight(stage="shared ABI one-sided overflow"):
            assert overflow.item() == 1
            torch.testing.assert_close(shared_output, shared_reference, atol=0, rtol=0)
            retained_whole, retained_tail = divmod(min(world.world_size * capacity, physical_rows), capacity)
            expected_retained = capacity if rank < retained_whole else retained_tail if rank == retained_whole else 0
            torch.testing.assert_close(output[:expected_retained, 0], all_routes[:expected_retained] * 0.5, atol=0, rtol=0)
            assert torch.count_nonzero(output[expected_retained:, 0]).item() == 0
        eager(capacity, (rank + 1) % 4)

        def replay_outputs():
            # On the balanced route each expert receives capacity routes.
            return {
                "routed": output,
                "shared": shared_output,
                "routed_preact0": saved[0]["fc1_c"][:capacity],
                "routed_preact1": saved[0]["fc1_c"][2 * padding : 2 * padding + capacity],
                "shared_preact": saved[0]["shared_fc1_c"][:capacity],
                "shared_col_quant": saved[0]["shared_col_quant_data"][:capacity],
                "counts": route_counts,
            }

        reference = snapshot(replay_outputs())
        producer = torch.cuda.current_stream(device)
        graph_stream = torch.cuda.Stream(device=device)
        graph_stream.wait_stream(producer)
        graph = torch.cuda.CUDAGraph()
        try:
            with torch.cuda.stream(graph_stream):
                args = bind(capacity, 0)
                with torch.cuda.graph(graph, stream=graph_stream):
                    compiled(*args)
                for _ in range(20):
                    graph.replay()
                    with preflight(stage="shared ABI graph replay"):
                        assert overflow.item() == 0
                        assert_bitwise(snapshot(replay_outputs()), reference)
        finally:
            graph_stream.synchronize()
            graph.reset()
    finally:
        try:
            owner.close()
        finally:
            runtime.close()


@pytest.mark.L0
@pytest.mark.gpu_exclusive
@pytest.mark.moe_ep_multinode
@pytest.mark.parametrize(
    ("ep_size", "token_back_warps", "hidden", "workers"),
    ((4, None, 1024, 4), (4, 2, 1024, 4), (4, 4, 1024, 4), (4, 8, 1024, 4), (32, None, 1024, 4), (4, 8, 1280, 4), (4, None, 1024, 2)),
    ids=("default", "back2", "back4", "back8", "ep32", "compact40", "cross"),
)
def test_shared_expert_bf16_public_forward(torchrun_world, monkeypatch, ep_size, token_back_warps, hidden, workers):
    from types import SimpleNamespace

    from cudnn import MoeEp, MoeEpTrainingForwardOutputs, MoeEpTuningConfig
    from cudnn.moe_ep._contracts import training_preflight
    from cudnn.moe_ep._megamoe_backend.mxfp8._adapter import _to_blocked_bytes

    world = torchrun_world
    if world.world_size != ep_size or world.local_world_size != workers or torch.cuda.get_device_capability(world.device) != (10, 7):
        pytest.skip(f"shared expert forward requires Rubin EP{ep_size} with {workers} workers per node")
    device, rank = world.device, world.rank
    topology = [None] * ep_size
    dist.all_gather_object(topology, (socket.gethostname(), world.local_rank, torch.cuda.current_device()))
    hosts = [host for host, _, _ in topology]
    assert len(set(hosts)) == ep_size // workers
    assert all(local == gpu for _, local, gpu in topology)
    groups = [[i for i, host in enumerate(hosts) if host == name] for name in sorted(set(hosts))]
    assert all(sorted(topology[i][1] for i in group) == list(range(workers)) for group in groups)
    if workers == 2:
        owners = [None] * ep_size
        updated = [None] * ep_size
        for here, there in (groups, groups[::-1]):
            for i, src in enumerate(here):
                owners[src], updated[src] = there[i], there[1 - i]
                assert hosts[src] != hosts[owners[src]] == hosts[updated[src]]
    else:
        shift = next(index for index, host in enumerate(hosts) if host != hosts[0]) if ep_size == 32 else 1
        owners = [(i + shift) % ep_size for i in range(ep_size)]
        updated = [(i + 2 * shift) % ep_size for i in range(ep_size)]
        if ep_size == 32:
            assert all(host != hosts[owners[i]] for i, host in enumerate(hosts))
    intermediate, capacity, physical_rows = 512, 129, 640
    config = _training_config(
        ep_size=ep_size,
        ep_rank=rank,
        ep_global_ranks=tuple(range(ep_size)),
        ep_group=dist.group.WORLD,
        num_experts=2 * ep_size,
        hidden_size=hidden,
        intermediate_size=intermediate,
        max_tokens_per_rank=capacity,
        physical_recv_pool_rows=physical_rows,
        validation_mode="trusted" if token_back_warps == 2 else "strict",
        combine_format="bf16",
        training_forward_tuning=MoeEpTuningConfig(
            shared_expert_token_back_warps=token_back_warps, input_dedup_mode="off" if ep_size == 4 and rank == 1 else None
        ),
    )
    preflight = functools.partial(training_preflight, config, device=device)
    if token_back_warps is None:
        mismatched = replace(
            config.public_config,
            training_forward_tuning=MoeEpTuningConfig(shared_expert_token_back_warps=2 if rank == 0 else 8),
        )
        with MoeEp(mismatched) as op, pytest.raises(RuntimeError, match="prepare_training config must match"):
            op.prepare_training(device=device, enable_shared_expert=True)
        with MoeEp(mismatched) as op, pytest.raises(RuntimeError, match="prepare_training config must match"):
            op.prepare_training(device=device)
        explicit_default = replace(
            config.public_config,
            training_forward_tuning=MoeEpTuningConfig(shared_expert_token_back_warps=None if rank == 0 else 8),
        )
        with MoeEp(explicit_default) as op, pytest.raises(RuntimeError, match="prepare_training config must match"):
            op.prepare_training(device=device, enable_shared_expert=True)
    elif token_back_warps == 2:
        with MoeEp(config.public_config) as op, pytest.raises((RuntimeError, ValueError), match="requires enable_shared_expert=True"):
            op.prepare_training(device=device)
    stream = torch.cuda.Stream(device=device)
    with torch.cuda.stream(stream), MoeEp(config.public_config) as op:
        if token_back_warps is None:
            invalid = torch.ones(2, dtype=torch.bool) if rank == 0 else True
            with pytest.raises(TypeError if rank == 0 else RuntimeError, match="enable_shared_expert must be a bool"):
                op.prepare_training(device=device, enable_shared_expert=invalid)
            with pytest.raises(RuntimeError, match="enable_shared_expert must match"):
                op.prepare_training(device=device, enable_shared_expert=rank != 0)
        requirements = op.prepare_training(device=device, enable_shared_expert=True)
        buffers = op.training_symmetric_buffers()
        with preflight(stage="public shared destinations"):
            views = op._training_state.views(token_count=capacity)
            mapping = views.forward.workspace.peer_mapping
            overflow_flag = views.scratch.forward_overflow
            assert mapping.rank == rank and mapping.world_size == ep_size
            assert len(set(mapping.offsets)) == ep_size and mapping.offsets[rank] == 0
            assert set(buffers) == {"forward_input", "forward_input_scale", "output"}
            assert set(requirements) == {
                "output",
                "fc1_preact",
                "fc1_a",
                "fc1_sfa",
                "valid_route_counts",
                "expert_offsets",
                "shared_fc1_preact",
                "shared_fc1_a",
                "shared_fc1_sfa",
                "shared_output",
            }

            def make_out():
                tensors = {}
                for name, (shape, stride, dtype, _) in requirements.items():
                    if name == "output":
                        continue
                    tensor = torch.empty_strided(shape, stride, dtype=dtype, device=device)
                    (tensor.view(torch.uint8) if tensor.element_size() == 1 else tensor).zero_()
                    tensors[name] = tensor
                return MoeEpTrainingForwardOutputs(output=buffers["output"], **tensors)

            out = make_out()
            other = make_out()
            routed = _pack_probe_weights(2, hidden, intermediate, device)
            shared = _pack_probe_weights(1, hidden, intermediate, device, fc2_byte=0x40)
            source = torch.zeros((capacity, hidden), dtype=torch.bfloat16, device=device)
            source[:, 0] = 1
            source[::2, 0] = 0.5
            owner = owners[rank]
            routes = torch.tensor([2 * owner, 2 * owner + 1], dtype=torch.int32, device=device).expand(capacity, -1).contiguous()
            overflow_routes = torch.tensor([0, 1], dtype=torch.int32, device=device).expand(capacity, -1).contiguous()
            scores = torch.tensor([1.0, 0.5], device=device).expand(capacity, -1).contiguous()
            prequantized = quantize_mxfp8(source)
            shape, stride, dtype, alignment = op.training_shared_activation_scale_spec()
            assert shape == (256, hidden // 32)
            blocked = torch.empty_strided(shape, stride, dtype=dtype, device=device)
            assert blocked.data_ptr() % alignment == 0
            blocked.view(torch.uint8).flatten().copy_(_to_blocked_bytes(prequantized.scale))
            if hidden == 1280:
                assert buffers["forward_input_scale"].shape == (256, 48)
                # Probe the last block using a different scale from the first one.
                for native in (routed, shared):
                    raw = native.fc1.payload.view(torch.uint8)
                    raw[:, -1, :].copy_(raw[:, 0, :])
                    raw[:, 0, :].zero_()
                source[:, -1] = source[:, 0]
                source[:, 0] *= 8
                prequantized = quantize_mxfp8(source)
                blocked.view(torch.uint8).flatten().copy_(_to_blocked_bytes(prequantized.scale))
                for row in (0, 31, 32, 127, 128):
                    for col in (0, 39):
                        index = ((((row // 128) * 10 + col // 4) * 32 + row % 32) * 4 + (row % 128) // 32) * 4 + col % 4
                        assert blocked.view(torch.uint8).flatten()[index] == prequantized.scale.view(torch.uint8)[row, col]

        kwargs = dict(weights=routed, shared_weights=shared)
        with pytest.raises(TypeError, match="shared_activation_scale"):
            op.training_forward(source, routes, scores, out=out, **kwargs)
        for invalid_scale in (
            blocked.view(torch.uint8),
            torch.empty(shape, dtype=dtype),
            torch.empty_like(blocked.t()).contiguous().t(),
            torch.empty(blocked.numel() + 1, dtype=dtype, device=device)[1:].view(shape),
        ):
            with pytest.raises(ValueError, match="shared_activation_scale"):
                op.training_forward(source, routes, scores, out=out, shared_activation_scale=invalid_scale, **kwargs)
        with pytest.raises(ValueError, match="shared_activation_scale shape"):
            op.training_forward(source, routes, scores, out=out, shared_activation_scale=blocked[:-1], **kwargs)
        with pytest.raises(ValueError, match="must not alias|shared_activation_scale shape"):
            op.training_forward(source, routes, scores, out=out, shared_activation_scale=buffers["forward_input_scale"], **kwargs)
        with pytest.raises(ValueError, match="must not alias"):
            op.training_forward(source, routes, scores, out=replace(out, shared_output=out.output), shared_activation_scale=blocked, **kwargs)
        with pytest.raises(TypeError, match="shared_output"):
            op.training_forward(source, routes, scores, out=replace(out, shared_output=None), shared_activation_scale=blocked, **kwargs)

        if ep_size == 4 and token_back_warps in (None, 2):
            raw = buffers["forward_input"].view(torch.uint8).flatten()
            for field in ("shared_output", "shared_fc1_preact", "shared_fc1_a", "shared_fc1_sfa", "shared_activation_scale"):
                raw.fill_(127)
                bad_out = out if field == "shared_activation_scale" else replace(out, **{field: getattr(out, field)._neg_view()})
                scale = blocked._neg_view() if field == "shared_activation_scale" else blocked
                with pytest.raises(ValueError, match=f"{field} must not be a negative view"):
                    op.training_forward(prequantized, routes, scores, out=bad_out, shared_activation_scale=scale, **kwargs)
                with preflight(stage=f"shared negative view before staging {field}"):
                    assert bool((raw == 127).all())

            # Both routed and shared scales can fit inside the activation data slab.
            for field, bundle in kwargs.items():
                scale = bundle.fc2.scale
                alias = raw[16 : 16 + scale.numel()].view(scale.dtype).view_as(scale)
                bad = dict(kwargs)
                bad[field] = replace(bundle, fc2=replace(bundle.fc2, scale=alias))
                raw.fill_(127)
                with pytest.raises(ValueError, match="fc2.scale must not alias forward_input"):
                    op.training_forward(prequantized, routes, scores, out=out, shared_activation_scale=blocked, **bad)
                with preflight(stage="shared alias before staging"):
                    assert bool((raw == 127).all())

        if ep_size == 4 and token_back_warps is None:
            from unittest.mock import Mock
            from cudnn.moe_ep._megamoe_backend.mxfp8 import _shared_forward

            entry = op._training_state.forward_prepared.shared_expert
            for fault in ("scale", "negative", "binding", "compile"):
                # Peers finish local preparation without launching a real distributed kernel.
                compiled = Mock()
                with monkeypatch.context() as patch:
                    compiler = Mock(return_value=compiled)
                    patch.setattr(type(entry), "aot_compile", compiler)
                    invalid = rank == 1
                    if invalid and fault == "binding":
                        patch.setattr(_shared_forward, "_to_cute", Mock(side_effect=ValueError("injected binding")))
                    if invalid and fault == "compile":
                        compiler.side_effect = ValueError("injected compile")
                    scale = blocked[:-1] if invalid and fault == "scale" else blocked
                    reason = "shared_activation_scale shape" if fault == "scale" else f"injected {fault}"
                    if fault == "negative":
                        scale = blocked._neg_view() if invalid else blocked
                        reason = "shared_activation_scale must not be a negative view"
                    with pytest.raises(ValueError if invalid else RuntimeError, match=reason):
                        op.training_forward(source, routes, scores, out=out, shared_activation_scale=scale, **kwargs)
                with preflight(stage=f"shared cold retry after {fault}"):
                    compiled.assert_not_called()
                    assert op._training_state.shared_compiled is None

        feature = -1 if hidden == 1280 else 0

        def reference(activation, routed_fc2=(1.0, 1.0), shared_fc2=2.0):
            # The sparse weights select one SwiGLU channel and produce only hidden column 0.
            gate = activation[:, feature].float()
            post = torch.nn.functional.silu(gate) * gate
            post_blocks = torch.zeros((capacity, 32), device=device)

            def quantized_post(score):
                post_blocks[:, 0] = post * score
                return quantize_mxfp8(post_blocks).dequantize()[:, 0]

            first = (quantized_post(1.0) * routed_fc2[0]).to(torch.bfloat16).float()
            second = (quantized_post(0.5) * routed_fc2[1]).to(torch.bfloat16).float()
            shared_result = (quantized_post(1.0) * shared_fc2).to(torch.bfloat16).float()
            routed_result = (first + second).to(torch.bfloat16).float()
            expected = torch.zeros_like(activation)
            expected[:, 0] = routed_result
            local = torch.zeros_like(activation)
            local[:, 0] = shared_result
            return expected, first, local

        with preflight(stage="public shared build numerical reference"):
            expected, first, shared_reference = reference(source)
            # A 128-bit router vector carries two tokens at K=2. Each warp
            # scatters its even-token entries before its odd-token entries.
            token_indices = torch.arange(capacity, device=device)
            routed_order = torch.cat([torch.cat((warp[::2], warp[1::2])) for warp in token_indices.split(64)])
            routed_preact_reference = source[routed_order, feature]

        def forward(activation, indices, weights, destinations):
            return op.training_forward(activation, indices, weights, weights=routed, out=destinations, shared_weights=shared, shared_activation_scale=blocked)

        with monkeypatch.context() as diagnostics:
            diagnostics.setenv("MOE_EP_DEBUG_RUNTIME", "1")
            if ep_size == 4 and rank == 1 and token_back_warps is None:
                from unittest.mock import Mock

                diagnostics.setattr("cudnn.moe_ep._megamoe_backend._runtime.socket", SimpleNamespace(gethostname=Mock(side_effect=OSError("no host"))))
            result = forward(source, routes, scores, out)
        with preflight(stage="public shared numerical reference"):
            assert overflow_flag.item() == 0
            kernel = op._training_state.forward_prepared.shared_expert.name()
            assert kernel.startswith("cta_sp_")
            assert f"_ep{ep_size}_" in kernel
            assert f"_commw4x{token_back_warps or 8}_" in kernel
            assert result.data_ptr() == buffers["output"].data_ptr()
            torch.testing.assert_close(out.shared_output, shared_reference, atol=0.0625, rtol=0.05)
            torch.testing.assert_close(result, expected, atol=0.0625, rtol=0.05)
            assert out.valid_route_counts.tolist() == [capacity, capacity]
            assert out.expert_offsets.tolist() == [256, 512]
            for start in (0, 256):
                assert torch.equal(out.fc1_preact[start : start + capacity, 0], routed_preact_reference)
                assert torch.equal(out.fc1_preact[start : start + capacity, 32], routed_preact_reference)
            assert torch.equal(out.shared_fc1_preact[:capacity, 0], source[:, feature])
            assert torch.equal(out.shared_fc1_preact[:capacity, 32], source[:, feature])
            saved = snapshot(
                {"shared": out.shared_output, "preact": out.shared_fc1_preact[:capacity], "a": out.shared_fc1_a[:capacity], "sfa": out.shared_fc1_sfa}
            )

        if hidden == 1280:
            for n in (127, 128):
                partial = forward(source[:n].float(), routes[:n], scores[:n], other)
                with preflight(stage="compact scale FP32 boundary"):
                    torch.testing.assert_close(partial, expected[:n], atol=0.0625, rtol=0.05)
                    torch.testing.assert_close(other.shared_output[:n], shared_reference[:n], atol=0.0625, rtol=0.05)
            for poison in (119, 130):
                buffers["forward_input_scale"].view(torch.uint8)[:, 40:].fill_(poison)
                actual = forward(prequantized, routes, scores, other)
                with preflight(stage="compact scale padding sentinel"):
                    torch.testing.assert_close(actual, expected, atol=0.0625, rtol=0.05)
                    torch.testing.assert_close(other.shared_output, shared_reference, atol=0.0625, rtol=0.05)
            last = blocked.view(torch.uint8).flatten()[-(32 * 4 * 4) + 3]
            last.add_(1)
            changed = forward(prequantized, routes, scores, other)
            with preflight(stage="wrong shared scale negative control"):
                torch.testing.assert_close(changed, expected, atol=0.0625, rtol=0.05)
                assert not torch.allclose(other.shared_output[128], shared_reference[128], atol=0.0625, rtol=0.05)
            last.sub_(1)

        empty = forward(source[:0], routes[:0], scores[:0], other)
        short = forward(source[:1], routes[:1], scores[:1], other)
        with preflight(stage="public shared dynamic tokens"):
            assert empty.shape == (0, hidden)
            torch.testing.assert_close(other.shared_output[:1], shared_reference[:1], atol=0.0625, rtol=0.05)
            torch.testing.assert_close(short, expected[:1], atol=0.0625, rtol=0.05)
        active = capacity if rank != 0 else 0
        uneven = forward(source[:active], routes[:active], scores[:active], other)
        with preflight(stage="public shared empty local rank"):
            torch.testing.assert_close(uneven, expected[:active], atol=0.0625, rtol=0.05)
            torch.testing.assert_close(other.shared_output[:active], shared_reference[:active], atol=0.0625, rtol=0.05)
            expected_received = 0 if rank == owners[0] else capacity
            assert other.valid_route_counts.tolist() == [expected_received] * 2
        result = forward(prequantized, routes, scores, other)
        with preflight(stage="public shared prequantized input and saved-state lifetime"):
            torch.testing.assert_close(result, expected, atol=0.0625, rtol=0.05)
            torch.testing.assert_close(other.shared_output, shared_reference, atol=0.0625, rtol=0.05)
            assert_bitwise(
                snapshot(
                    {"shared": out.shared_output, "preact": out.shared_fc1_preact[:capacity], "a": out.shared_fc1_a[:capacity], "sfa": out.shared_fc1_sfa}
                ),
                saved,
            )

        # The previous external call populated the two symmetric views.
        inplace = replace(prequantized, data=buffers["forward_input"], scale=buffers["forward_input_scale"][:capacity, : hidden // 32])
        with monkeypatch.context() as patch:

            def unexpected_gather(*args, **kwargs):
                raise AssertionError("warm shared forward must not enter a host preflight")

            patch.setattr("cudnn.moe_ep._contracts.gather_training_preflight", unexpected_gather)
            patch.setattr("cudnn.moe_ep.api.gather_training_preflight", unexpected_gather)
            result = forward(inplace, routes, scores, other)
        with preflight(stage="shared paired in-place activation"):
            torch.testing.assert_close(result, expected, atol=0.0625, rtol=0.05)
            torch.testing.assert_close(other.shared_output, shared_reference, atol=0.0625, rtol=0.05)

        overflowed = forward(source, overflow_routes, scores, other)
        with preflight(stage="public shared single-destination overflow"):
            assert overflow_flag.item() == 1
            # The first expert fills all padded blocks even at EP4 (516 rows).
            admitted = min(ep_size * capacity, physical_rows)
            keep = max(0, min(capacity, admitted - rank * capacity))
            retained = routed_order[:keep]
            overflow_reference = torch.zeros_like(source)
            overflow_reference[retained, 0] = first[retained].to(torch.bfloat16)
            torch.testing.assert_close(other.shared_output, shared_reference, atol=0.0625, rtol=0.05)
            torch.testing.assert_close(overflowed, overflow_reference, atol=0.0625, rtol=0.05)
            assert other.valid_route_counts.tolist() == ([admitted, 0] if rank == 0 else [0, 0])

        result = forward(source, routes, scores, out)

        def replay_snapshot():
            return snapshot(
                {
                    "y": result,
                    "shared_output": out.shared_output,
                    "fc1_preact": torch.cat((out.fc1_preact[:capacity], out.fc1_preact[256 : 256 + capacity])),
                    **_training_operand_replay_tensors(out, ("fc1_a",)),
                    "shared_preact": out.shared_fc1_preact[:capacity],
                    "shared_a": out.shared_fc1_a[:capacity],
                    "shared_sfa": out.shared_fc1_sfa,
                }
            )

        with preflight(stage="public shared overflow recovery"):
            assert overflow_flag.item() == 0
            torch.testing.assert_close(result, expected, atol=0.0625, rtol=0.05)
            torch.testing.assert_close(result + out.shared_output, expected + shared_reference, atol=0.125, rtol=0.05)
            eager = replay_snapshot()
            # Fixed-input replays also check the entire scale allocation, including padding.
            fixed_scales = snapshot({"fc1_sfa": out.fc1_sfa})
        graph = torch.cuda.CUDAGraph()
        try:
            with torch.cuda.graph(graph, stream=stream):
                result = forward(source, routes, scores, out)
            for _ in range(20):
                graph.replay()
                with preflight(stage="public shared L0 byte replay"):
                    assert_bitwise(replay_snapshot(), eager)
                    assert_bitwise({"fc1_sfa": out.fc1_sfa}, fixed_scales)

            # Keep each rank's raw CUDA event samples alongside the sync-test evidence.
            import os
            from pathlib import Path

            folder = os.environ.get("MOE_EP_SYNC_EVIDENCE")
            if ep_size == 4 and folder:

                def pack():
                    blocked.view(torch.uint8).flatten().copy_(_to_blocked_bytes(prequantized.scale))

                def add():
                    torch.add(result, out.shared_output, out=other.shared_output)

                def end_to_end():
                    pack()
                    graph.replay()
                    add()

                rows = ["case,rank,hidden,warps,tokens,iteration,ms"]
                for label, run in (("graph", graph.replay), ("pack", pack), ("add", add), ("pack_graph_add", end_to_end)):
                    for _ in range(5):
                        run()
                    samples = [torch.cuda.Event(enable_timing=True) for _ in range(31)]
                    stream.synchronize()
                    dist.barrier()
                    samples[0].record(stream)
                    for mark in samples[1:]:
                        run()
                        mark.record(stream)
                    stream.synchronize()
                    for i, (start, end) in enumerate(zip(samples, samples[1:])):
                        rows.append(f"{label},{rank},{hidden},{token_back_warps or 'default'},{capacity},{i},{start.elapsed_time(end)}")
                with preflight(stage="shared timing evidence"):
                    import json

                    layout = dict(topology=topology, rank=rank, owners=owners, updated=updated, peer_count=mapping.world_size)
                    Path(folder).mkdir(parents=True, exist_ok=True)
                    (Path(folder) / f"topology-{rank}.json").write_text(json.dumps(layout))
                    Path(folder).mkdir(parents=True, exist_ok=True)
                    filename = f"shared-{hidden}-{token_back_warps or 'default'}-rank{rank}.csv"
                    (Path(folder) / filename).write_text("\n".join(rows) + "\n")
                    assert_bitwise(replay_snapshot(), eager)
                    assert_bitwise({"fc1_sfa": out.fc1_sfa}, fixed_scales)

            if ep_size == 4 and token_back_warps is None and folder:
                with torch.profiler.profile(
                    activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA], record_shapes=True
                ) as profiler:
                    with torch.profiler.record_function("shared.eager"):
                        forward(source, routes, scores, out)
                    with torch.profiler.record_function("shared.replay"):
                        graph.replay()
                    with torch.profiler.record_function("caller.add"):
                        torch.add(result, out.shared_output, out=other.shared_output)
                    stream.synchronize()
                if rank == 0:
                    Path(folder).mkdir(parents=True, exist_ok=True)
                    profiler.export_chrome_trace(str(Path(folder) / "shared-trace.json"))

            # Reuse the populated landing plane with a dropped second route, then restore the captured inputs.
            balanced_routes = routes.clone()
            routes.copy_(overflow_routes)
            graph.replay()
            with preflight(stage="public shared graph dropped route"):
                assert overflow_flag.item() == 1
                assert out.valid_route_counts.tolist() == ([admitted, 0] if rank == 0 else [0, 0])
                torch.testing.assert_close(result, overflow_reference, atol=0.0625, rtol=0.05)
                torch.testing.assert_close(out.shared_output, shared_reference, atol=0.0625, rtol=0.05)
            routes.copy_(balanced_routes)
            graph.replay()
            with preflight(stage="public shared graph recovery"):
                assert overflow_flag.item() == 0
                # Overflow can populate previously unused scale blocks. Only live routes
                # and their scale groups are defined after restoring the original layout.
                assert_bitwise(replay_snapshot(), eager)

            def check_updated_replay(stage, routed_fc2=(1.0, 1.0), shared_fc2=2.0):
                graph.replay()
                with preflight(stage=stage):
                    updated, _, local = reference(source, routed_fc2, shared_fc2)
                    torch.testing.assert_close(out.shared_output, local, atol=0.0625, rtol=0.05)
                    torch.testing.assert_close(result, updated, atol=0.0625, rtol=0.05)
                    assert torch.equal(out.shared_fc1_preact[:capacity, 0], source[:, feature])
                    assert out.valid_route_counts.tolist() == [capacity, capacity]
                    assert out.expert_offsets.tolist() == [256, 512]

            # Reuse every address from the capture while changing one operand group at a time.
            source[:, feature] = 0.5 + (rank % 4) / 4
            source[::2, feature] = 1.5 - (rank % 4) / 4
            blocked.view(torch.uint8).flatten().copy_(_to_blocked_bytes(quantize_mxfp8(source).scale))
            check_updated_replay("public shared graph updated activation")

            routed_fc2_bytes = routed.fc2.payload.view(torch.uint8)
            shared_fc2_bytes = shared.fc2.payload.view(torch.uint8)
            first_expert_weights = (2.0, 3.0, 4.0, 6.0)
            first_expert_bytes = (0x40, 0x44, 0x48, 0x4C)
            routed_fc2_bytes[0, 0, 0].fill_(first_expert_bytes[(rank + rank // 4) % 4])
            routed_fc2_bytes[1, 0, 0].fill_(0x30)  # 0.5
            shared_fc2_bytes[0, 0, 0].fill_(0x48)  # 4.0
            weight_at_owner = first_expert_weights[(owner + owner // 4) % 4]
            check_updated_replay("public shared graph updated weights", (weight_at_owner, 0.5), 4.0)

            owner = updated[rank]
            routes[:, 0].fill_(2 * owner + 1)
            routes[:, 1].fill_(2 * owner)
            weight_at_owner = first_expert_weights[(owner + owner // 4) % 4]
            check_updated_replay("public shared graph updated routes", (0.5, weight_at_owner), 4.0)
        finally:
            stream.synchronize()
            graph.reset()


@pytest.mark.L0
@pytest.mark.cpu_only_test
@pytest.mark.parametrize("field", ("weights.fc1.payload", "weights.fc2.scale", "shared_weights.fc1.scale", "shared_weights.fc2.payload"))
def test_shared_forward_staging_ranges(field):
    from cudnn.moe_ep._validation import validate_training_non_aliasing

    data = torch.empty(129, 1280, dtype=torch.float8_e4m3fn)
    scale = torch.empty(256, 48, dtype=torch.float8_e8m0fnu)
    external = {"activation.data": torch.empty_like(data), "activation.scale": torch.empty(129, 40, dtype=scale.dtype)}
    paired = {"activation.data": data, "activation.scale": scale[:129, :40]}
    check = functools.partial(validate_training_non_aliasing, staging=(data, scale))
    check(external)
    check(paired)
    for region in (data, scale):
        alias = region.view(torch.uint8).flatten()[16:144]
        for inputs in (external, paired):
            with pytest.raises(ValueError, match="must not alias forward_input"):
                check({**inputs, field: alias})
    for key in paired:
        with pytest.raises(ValueError, match="must not alias forward_input"):
            check({**external, key: paired[key]})
    # Same scale address with compact stride cannot represent padded in-place rows.
    with pytest.raises(ValueError, match="must not alias forward_input"):
        check({**paired, "activation.scale": scale.flatten()[: 129 * 40].view(129, 40)})


@pytest.mark.L0
@pytest.mark.cpu_only_test
@pytest.mark.parametrize("fault", ("hostname", "format", "stderr"))
def test_runtime_diagnostics_do_not_interrupt_training(monkeypatch, fault):
    from types import SimpleNamespace
    from unittest.mock import Mock
    from cudnn.moe_ep._megamoe_backend import _runtime

    monkeypatch.setenv("MOE_EP_DEBUG_RUNTIME", "1")
    hostname = Mock(return_value="node")
    stream = Mock()
    detail = Mock()
    monkeypatch.setattr(_runtime, "socket", SimpleNamespace(gethostname=hostname))
    monkeypatch.setattr(_runtime, "sys", SimpleNamespace(stderr=stream))
    if fault == "hostname":
        hostname.side_effect = OSError("hostname unavailable")
    elif fault == "format":
        detail.__str__ = Mock(side_effect=ValueError("bad detail"))
    else:
        stream.write.side_effect = OSError(errno.EPIPE, "closed stderr")
    _runtime._runtime_debug("training-forward.shared-compilation", fingerprint=detail)
    hostname.assert_called_once()
    if fault == "stderr":
        assert stream.write.called


@pytest.mark.L0
@pytest.mark.cpu_only_test
@pytest.mark.parametrize("mode", ["strict", "trusted"])
def test_shared_raw_bindings_reject_negative_views(mode):
    from cudnn import MoeEpTrainingForwardOutputs
    from cudnn.moe_ep._validation import (
        shared_activation_scale_spec,
        validate_native_forward_weights,
        validate_shared_activation_scale,
        validate_training_forward_outputs,
    )

    device = torch.device("cpu")
    config = _training_config(ep_size=4, num_experts=8, hidden_size=256, intermediate_size=256, validation_mode=mode)
    for field, dtype in (
        ("shared_output", torch.bfloat16),
        ("shared_fc1_preact", torch.bfloat16),
        ("shared_fc1_a", torch.float8_e4m3fn),
        ("shared_fc1_sfa", torch.float8_e8m0fnu),
    ):
        tensor = torch.empty(16, dtype=dtype)
        out = MoeEpTrainingForwardOutputs(fc1_preact=torch.empty(0), **{field: tensor._neg_view()})
        with pytest.raises(ValueError, match=f"out.{field} must not be a negative view"):
            validate_training_forward_outputs(out, {field: ((16,), (1,), dtype, 16)}, device=device)
    shape, stride, dtype, _ = shared_activation_scale_spec(config)
    scale = torch.empty_strided(shape, stride, dtype=dtype)
    with pytest.raises(ValueError, match="shared_activation_scale must not be a negative view"):
        validate_shared_activation_scale(config, scale._neg_view(), device=device)
    for shared in (True, False):
        weights = _pack_probe_weights(1 if shared else 2, 256, 256, device)
        validate_native_forward_weights(config, weights, shared=shared, device=device)
        for layer in ("fc1", "fc2"):
            weight = getattr(weights, layer)
            for field in ("payload", "scale"):
                bad = replace(weight, **{field: getattr(weight, field)._neg_view()})
                with pytest.raises(ValueError, match=f"weights.{layer}.{field} must not be a negative view"):
                    validate_native_forward_weights(config, replace(weights, **{layer: bad}), shared=shared, device=device)


@pytest.mark.L0
@pytest.mark.cpu_only_test
def test_shared_incompatible_switches_before_environment_queries(monkeypatch):
    from cudnn import MoeEp

    def unexpected_query(*args):
        pytest.fail("incompatible switches must be rejected before environment queries")

    with MoeEp(_training_config(num_experts=8).public_config) as op, monkeypatch.context() as patch:
        patch.setattr(socket, "gethostname", unexpected_query)
        patch.setattr("cudnn.moe_ep.api._resolve_training_device", unexpected_query)
        with pytest.raises(ValueError, match="mutually exclusive"):
            op.prepare_training(enable_shared_expert=True, enable_combine_wgrad=True)
