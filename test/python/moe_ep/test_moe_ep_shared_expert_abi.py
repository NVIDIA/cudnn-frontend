# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Product ABI probe for BF16-combine shared forward on a single Rubin EP4 node."""

import functools

import pytest
import torch
import torch.distributed as dist

from determinism_utils import assert_bitwise, snapshot
from moe_ep.moe_ep_test_support import _training_config
from moe_ep.test_moe_ep_multinode import torchrun_world  # noqa: F401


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

    from cudnn.moe_ep._backend import training_preflight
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
    logical_limit, physical_rows = capacity * 2, 640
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
            max_recv_size_per_rank=logical_limit,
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
        # Expert-major truncation keeps all first-expert routes until the
        # logical limit. The remaining returned slots on source ranks are zero.
        with preflight(stage="shared ABI one-sided overflow"):
            assert overflow.item() == 1
            torch.testing.assert_close(shared_output, shared_reference, atol=0, rtol=0)
            retained_whole, retained_tail = divmod(logical_limit, capacity)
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
