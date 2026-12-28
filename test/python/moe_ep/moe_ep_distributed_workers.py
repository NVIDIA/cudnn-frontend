# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Picklable multiprocessing workers for distributed MoE EP tests."""

from __future__ import annotations

import faulthandler
import os
from contextlib import ExitStack
from dataclasses import replace
from datetime import timedelta
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist

from determinism_utils import assert_bitwise, snapshot
from moe_ep.moe_ep_test_support import (
    _BACKWARD_CLOSE_KWARGS,
    _WGRAD_CLOSE_KWARGS,
    _allocate_stateless_training_outputs,
    _allocate_training_wgrad_outputs,
    _allocate_training_weight_staging,
    _assert_backward_matches,
    _assert_grouped_wgrads_match_reference,
    _assert_matches_reference,
    _assert_training_wgrads_match,
    _assert_wgrad_padding_rows_contribute_zero,
    _assert_wgrads_match_reference,
    _dense_wgrads_from_grouped_kernel,
    _dense_wgrads_from_operands,
    _fixed_training_reference,
    _fixed_training_weights,
    _forward_config,
    _grad_output,
    _interleave_fc1_wgrad,
    _make_discrete_training_weights,
    _moe_ep_config,
    _output_as_float,
    _poison_training_outputs_for_test,
    _reference_forward,
    _replay_cuda_graph,
    _run_stateless_training_step,
    _run_training_wgrad,
    _training_replay_tensors,
    make_distributed_forward_inputs,
    quantize_mxfp8,
)

__all__ = [
    "_distributed_autotune_worker",
    "_distributed_backward_worker",
    "_distributed_ds3_numerics_worker",
    "_distributed_inference_overflow_worker",
    "_distributed_inference_policy_mismatch_worker",
    "_distributed_output_worker",
    "_distributed_subgroup_output_worker",
    "_run_backward_reference_case",
    "_run_forward_output_case",
]


def _distributed_autotune_worker(
    rank: int,
    world_size: int,
    init_file: str,
) -> None:
    """Tune before and after backend creation on rank-local CUDA devices."""

    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    dist.init_process_group(
        backend="nccl",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=world_size,
        device_id=device,
        timeout=timedelta(seconds=180),
    )
    op = None
    try:
        from cudnn import MoeEp

        args = make_distributed_forward_inputs(rank, world_size, device)
        config = _forward_config(
            num_experts=2 * world_size,
            ep_group=dist.group.WORLD,
            max_tokens_per_rank=8,
        )
        expected = _reference_forward(args, **config)
        records = []
        for warm_backend in (False, True):
            op = MoeEp(_moe_ep_config(**config))
            warm_snapshot = None
            backend_created_before_tuning = None
            if warm_backend:
                warm = op(*args)
                warm_snapshot = _output_as_float(warm).clone()
                torch.cuda.synchronize(device)
                backend_created_before_tuning = op._execution_state.backend is not None

            result = op.autotune_inference(
                *args,
                candidates=[op.inference_tuning],
                warmup_iters=0,
                timed_iters=1,
            )
            actual = op(*args)
            actual_snapshot = _output_as_float(actual).clone()
            torch.cuda.synchronize(device)
            winners = [None] * world_size
            dist.all_gather_object(winners, result.winner)
            records.append(
                (
                    warm_backend,
                    warm_snapshot,
                    backend_created_before_tuning,
                    actual_snapshot,
                    result,
                    winners,
                    op.inference_tuning,
                )
            )

            dist.barrier()
            op.close()
            op = None
            dist.barrier()

        assertion_error = None
        try:
            for (
                warm_backend,
                warm_snapshot,
                backend_created_before_tuning,
                actual_snapshot,
                result,
                winners,
                applied_tuning,
            ) in records:
                assert all(winner == result.winner for winner in winners)
                assert applied_tuning == result.winner
                if warm_backend:
                    assert backend_created_before_tuning
                    assert warm_snapshot is not None
                    _assert_matches_reference(warm_snapshot, expected)
                _assert_matches_reference(actual_snapshot, expected)
        except BaseException as error:
            assertion_error = error

        local_error = None if assertion_error is None else (type(assertion_error).__name__, str(assertion_error))
        rank_errors = [None] * world_size
        dist.all_gather_object(rank_errors, local_error)
        dist.barrier()
        if any(error is not None for error in rank_errors):
            raise AssertionError(f"distributed autotune assertions failed: {rank_errors}") from assertion_error
    finally:
        if op is not None:
            op.close()
        if dist.is_initialized():
            dist.destroy_process_group()


def _run_forward_output_case(
    *,
    device: torch.device,
    ep_group,
    ep_rank: int,
    ep_size: int,
    combine_format: str = "bf16",
    expected_global_ranks: tuple[int, ...] | None = None,
    hidden: int = 128,
    tuning_kwargs: dict | None = None,
) -> None:
    """Run inference-forward parity across two dense routing patterns.

    With ``tuning_kwargs`` the tuned operator must also reproduce the default
    tuning's output bytes and survive CUDA Graph replay.
    """

    from cudnn import MoeEp, MoeEpTuningConfig

    args = make_distributed_forward_inputs(ep_rank, ep_size, device, hidden=hidden)
    config = _forward_config(
        num_experts=2 * ep_size,
        hidden_size=hidden,
        ep_group=ep_group,
        max_tokens_per_rank=8,
        combine_format=combine_format,
    )
    expected = _reference_forward(args, **config)
    original_topk_idx = args[3].clone()
    alternate_topk_idx = args[3].flip(1).contiguous()
    alternate_args = (*args[:3], alternate_topk_idx, args[4])
    alternate_expected = _reference_forward(alternate_args, **config)
    default_bytes = None
    if tuning_kwargs is not None:
        with MoeEp(_moe_ep_config(**config)) as default_op:
            default_bytes = [default_op(*args).clone()]
            args[3].copy_(alternate_topk_idx)
            default_bytes.append(default_op(*args).clone())
            args[3].copy_(original_topk_idx)
            torch.cuda.synchronize(device)
        dist.barrier(group=ep_group)
        config["inference_tuning"] = MoeEpTuningConfig(**tuning_kwargs)
    op = MoeEp(_moe_ep_config(**config))
    try:
        actual = op(*args)
        actual_snapshot = _output_as_float(actual).clone()
        torch.cuda.synchronize(device)

        args[3].copy_(alternate_topk_idx)
        alternate = op(*args)
        alternate_snapshot = _output_as_float(alternate).clone()
        torch.cuda.synchronize(device)

        dist.barrier(group=ep_group)
        assertion_error = None
        try:
            assert op.ep_rank == ep_rank
            if expected_global_ranks is not None:
                assert op.ep_global_ranks == expected_global_ranks
            _assert_matches_reference(actual_snapshot, expected)
            _assert_matches_reference(alternate_snapshot, alternate_expected)
            if default_bytes is not None:
                # Tuning knobs change scheduling and transport only: raw bytes must match.
                assert torch.equal(actual.view(torch.int16), default_bytes[0].view(torch.int16))
                assert torch.equal(alternate.view(torch.int16), default_bytes[1].view(torch.int16))
        except BaseException as error:
            assertion_error = error
        dist.barrier(group=ep_group)
        if assertion_error is not None:
            raise assertion_error

        if tuning_kwargs is not None:
            args[3].copy_(original_topk_idx)
            _replay_cuda_graph(
                op,
                args,
                original_topk_idx,
                expected,
                device,
                alternate_topk_idx=alternate_topk_idx,
                alternate_expected=alternate_expected,
                synchronize_ranks=lambda: dist.barrier(group=ep_group),
            )
            dist.barrier(group=ep_group)

        op.close()
        op = None
        dist.barrier(group=ep_group)
    finally:
        if op is not None:
            op.close()


def _distributed_output_worker(
    rank: int,
    world_size: int,
    init_file: str,
    combine_format: str = "bf16",
    hidden: int = 128,
    tuning_kwargs: dict | None = None,
) -> None:
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    dist.init_process_group(
        backend="nccl",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=world_size,
        device_id=device,
        timeout=timedelta(seconds=180),
    )
    try:
        _run_forward_output_case(
            device=device,
            ep_group=dist.group.WORLD,
            ep_rank=rank,
            ep_size=world_size,
            combine_format=combine_format,
            expected_global_ranks=tuple(range(world_size)),
            hidden=hidden,
            tuning_kwargs=tuning_kwargs,
        )
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def _distributed_inference_overflow_worker(
    rank: int,
    world_size: int,
    init_file: str,
    drop_on_overflow: bool,
) -> None:
    """Exercise one-destination overflow with identical raw flags on all ranks."""

    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    dist.init_process_group(
        backend="nccl",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=world_size,
        device_id=device,
        timeout=timedelta(seconds=180),
    )
    op = None
    try:
        from cudnn import MoeEp

        non_overflow_tokens = 128 // world_size
        overflow_tokens = non_overflow_tokens + 1
        generator = torch.Generator(device=device).manual_seed(20260921 + rank)
        fc1_weight = quantize_mxfp8(
            torch.randn(
                1,
                128,
                512,
                generator=generator,
                device=device,
            )
            / 8,
            axis=1,
        )
        fc2_weight = quantize_mxfp8(
            torch.randn(
                1,
                256,
                128,
                generator=generator,
                device=device,
            )
            / 8,
            axis=1,
        )

        def make_args(tokens: int):
            activation = quantize_mxfp8(
                torch.randn(
                    tokens,
                    128,
                    generator=generator,
                    device=device,
                ),
                axis=1,
            )
            topk_idx = torch.zeros(
                (tokens, 1),
                dtype=torch.int32,
                device=device,
            )
            if rank == 0:
                # Keep one under-capacity route to rank 1 while rank 0
                # overflows, making local-only truncation observable.
                topk_idx[0, 0] = 1
            topk_weights = torch.ones(
                (tokens, 1),
                dtype=torch.bfloat16,
                device=device,
            )
            return (
                activation,
                fc1_weight,
                fc2_weight,
                topk_idx,
                topk_weights,
            )

        config = _forward_config(
            num_experts=world_size,
            hidden_size=128,
            intermediate_size=256,
            top_k=1,
            ep_group=dist.group.WORLD,
            max_tokens_per_rank=overflow_tokens,
            physical_recv_pool_rows=128,
            drop_on_overflow=drop_on_overflow,
        )
        warmup_args = make_args(non_overflow_tokens)
        overflow_args = make_args(overflow_tokens)
        reference_config = dict(config)
        reference_config.pop("physical_recv_pool_rows")
        reference_config.pop("drop_on_overflow")
        expected = _reference_forward(overflow_args, **reference_config) if drop_on_overflow else None
        op = MoeEp(_moe_ep_config(**config))
        op(*warmup_args)
        torch.cuda.synchronize(device)

        local_receive_counts = [overflow_tokens] + [0] * (world_size - 1)
        if rank == 0:
            local_receive_counts[0] -= 1
            local_receive_counts[1] += 1
        gathered_receive_counts = [None] * world_size
        dist.all_gather_object(
            gathered_receive_counts,
            local_receive_counts,
        )
        host_receive_counts = [sum(counts[destination] for counts in gathered_receive_counts) for destination in range(world_size)]
        expected_overflow = any(count > 128 for count in host_receive_counts)
        assert expected_overflow

        if not drop_on_overflow:
            try:
                op(*overflow_args)
                torch.cuda.synchronize(device)
            except BaseException as exc:
                message = str(exc).lower()
                expected_errors = (
                    "device-side assert",
                    "unspecified launch failure",
                    "cudaerrorlaunchfailure",
                    "cuda_error_launch_failed",
                    "receive route-pool overflow",
                )
                os._exit(0 if any(error in message for error in expected_errors) else 2)
            os._exit(1)

        actual = op(*overflow_args)
        torch.cuda.synchronize(device)
        assert actual.shape == (overflow_tokens, 128)
        if rank == 0:
            assert expected is not None
            _assert_matches_reference(actual[:1], expected[:1])

        backend = op._execution_state.backend
        assert backend is not None
        owner = backend._inference_resources
        assert owner is not None and owner._workspace is not None
        overflow_flag = owner._workspace.views(overflow_tokens).local["overflow_flag"][: torch.int32.itemsize].view(torch.int32)
        gathered_flags = [torch.empty_like(overflow_flag) for _ in range(world_size)]
        dist.all_gather(gathered_flags, overflow_flag)
        assert [int(flag.item()) for flag in gathered_flags] == [int(expected_overflow)] * world_size

        probe = torch.ones(1, device=device) + 1
        torch.cuda.synchronize(device)
        assert float(probe.item()) == 2.0
        dist.barrier()
        op.close()
        op = None
        dist.barrier()
    finally:
        if op is not None:
            op.close()
        if dist.is_initialized():
            dist.destroy_process_group()


def _distributed_inference_policy_mismatch_worker(
    rank: int,
    world_size: int,
    init_file: str,
    mismatch: str = "drop_on_overflow",
) -> None:
    """Reject mismatched inference configurations before entering the kernel."""

    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    dist.init_process_group(
        backend="nccl",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=world_size,
        device_id=device,
        timeout=timedelta(seconds=180),
    )
    try:
        from cudnn import MoeEp, MoeEpTuningConfig
        from cudnn.moe_ep._megamoe_backend._runtime import RuntimeManager

        if mismatch == "drop_on_overflow":
            overrides = {"drop_on_overflow": bool(rank % 2)}
        elif mismatch == "small_pool":
            overrides = {"physical_recv_pool_rows": 128, "token_padding_size": 256 if rank == 0 else 128}
        elif mismatch == "forward_tuning":
            overrides = {"inference_tuning": MoeEpTuningConfig(scheduling="atomic" if rank % 2 else "static")}
        elif mismatch == "combine_format":
            overrides = {"combine_format": "mxfp8" if rank else "bf16"}
        elif mismatch == "bi_format":
            overrides = {"batch_invariant": True, "operand_format": "bf16" if rank else "mxfp8"}
        else:
            raise ValueError(f"unknown mismatch {mismatch!r}")
        args = make_distributed_forward_inputs(rank, world_size, device)
        if mismatch == "bi_format" and rank:
            args = tuple(tensor.dequantize(torch.bfloat16) for tensor in args[:3]) + tuple(args[3:])
        op = MoeEp(
            _moe_ep_config(
                **_forward_config(
                    num_experts=2 * world_size,
                    ep_group=dist.group.WORLD,
                    max_tokens_per_rank=8,
                    **overrides,
                )
            )
        )
        with op, patch.object(RuntimeManager, "acquire", side_effect=AssertionError("rank mismatch reached runtime acquisition")):
            if mismatch == "small_pool":
                message = "token_padding_block" if rank == 0 else "rank 0.*token_padding_block"
                with pytest.raises((ValueError, RuntimeError), match=message):
                    op(*args)
            else:
                with pytest.raises(RuntimeError, match="must match on every expert-parallel rank"):
                    op(*args)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def _distributed_subgroup_output_worker(
    global_rank: int,
    global_world_size: int,
    init_file: str,
) -> None:
    """Run one of two disjoint, non-contiguous EP2 groups inside WORLD4."""

    device = torch.device("cuda", global_rank)
    torch.cuda.set_device(device)
    dist.init_process_group(
        backend="nccl",
        init_method=f"file://{init_file}",
        rank=global_rank,
        world_size=global_world_size,
        device_id=device,
        timeout=timedelta(seconds=180),
    )
    try:
        subgroup_memberships = ((0, 2), (1, 3))
        subgroups = [dist.new_group(list(members), backend="nccl") for members in subgroup_memberships]
        subgroup_index = global_rank % 2
        ep_group = subgroups[subgroup_index]
        ep_rank = dist.get_rank(ep_group)
        ep_size = dist.get_world_size(ep_group)
        actual_global_ranks = tuple(dist.get_global_rank(ep_group, group_rank) for group_rank in range(ep_size))

        _run_forward_output_case(
            device=device,
            ep_group=ep_group,
            ep_rank=ep_rank,
            ep_size=ep_size,
            expected_global_ranks=subgroup_memberships[subgroup_index],
        )
        dist.barrier()
        assert actual_global_ranks == subgroup_memberships[subgroup_index]
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def _make_distributed_backward_inputs(
    ep_rank: int,
    ep_size: int,
    device: torch.device,
    hidden: int = 128,
    *,
    token_count: int = 2,
    dedup_peer_stride: int | None = None,
    local_experts: int = 2,
    intermediate: int = 256,
):
    """Build the legacy routing case or send each token to two experts on one peer."""

    generator = torch.Generator(device=device).manual_seed(20260828 + ep_rank)
    activation = (
        torch.randn(
            token_count,
            hidden,
            generator=generator,
            device=device,
        )
        / 4
    ).to(torch.bfloat16)
    fc1_weight = quantize_mxfp8(
        torch.randn(
            local_experts,
            hidden,
            2 * intermediate,
            generator=generator,
            device=device,
        )
        / 8,
        axis=1,
    )
    fc2_weight = quantize_mxfp8(
        torch.randn(
            local_experts,
            intermediate,
            hidden,
            generator=generator,
            device=device,
        )
        / 8,
        axis=1,
    )
    local_expert = ep_rank * local_experts
    remote_expert = ((ep_rank + 1) % ep_size) * local_experts
    topk_idx = torch.tensor(
        [[local_expert, remote_expert], [local_expert, local_expert]],
        dtype=torch.int32,
        device=device,
    )
    topk_weights = torch.tensor(
        [[0.625, 0.375], [0.25, 0.75]],
        dtype=torch.float32,
        device=device,
    )
    if dedup_peer_stride is not None:
        destination = ((ep_rank + dedup_peer_stride) % ep_size) * local_experts
        topk_idx = torch.tensor([[destination, destination + 1], [destination + 1, destination]], dtype=torch.int32, device=device)
        repeats = (token_count + 1) // 2
        topk_idx = topk_idx.repeat(repeats, 1)[:token_count]
        topk_weights = topk_weights.repeat(repeats, 1)[:token_count]
    grad_output = _grad_output(
        device,
        token_count,
        seed=20260901 + ep_rank,
        hidden_size=hidden,
    )
    return (
        activation,
        fc1_weight,
        fc2_weight,
        topk_idx,
        topk_weights,
    ), grad_output


def _check_sm_landing(state, group, rank, world, tokens):
    """Reconstruct every active landing slot from the actual producer rows."""
    rows, metadata, counts, landing = state.standalone_buffers[0][:4]
    records = []
    base = 0
    for count in counts.tolist():
        for offset, word in enumerate(metadata[base : base + count].tolist()):
            records.append(((word >> 24) & 255, word & 65535, (word >> 16) & 255, bytes(rows[base + offset].cpu().numpy())))
        base += (count + 127) // 128 * 128
    all_rows = [records]
    if group is not None:
        all_rows = [None] * world
        dist.all_gather_object(all_rows, records, group=group)

    def check():
        active = landing[:tokens].cpu().numpy()
        seen = set()
        for peer in all_rows:
            for source, token, slot, row in peer:
                if source == rank:
                    assert (token, slot) not in seen
                    seen.add((token, slot))
                    assert row == bytes(active[token, slot]), (rank, token, slot)
        assert len(seen) == tokens * landing.shape[1]

    _check_training_on_all_ranks(group, check)


def _run_combine_wgrad_case(
    *,
    device,
    ep_group,
    rank,
    world,
    combine_format,
    peer_stride,
    replays,
    empty_source=False,
    all_empty=False,
    small_pool=False,
    cover_boundaries=False,
    check_routes=False,
    rank_dedup=None,
    check_contracts=False,
    sm_dispatch=False,
    sm_clusters=None,
    record_metrics=None,
):
    """Compare the real fused entry with independent and legacy training steps."""

    import time

    from cudnn import MoeEp, MoeEpFc1WeightLayout, MoeEpTuningConfig

    max_tokens = 128 if small_pool else (129 if cover_boundaries else 3)
    experts = 2 if small_pool else 4
    if rank_dedup is None:
        rank_dedup = world > 1 and not small_pool
    hidden, intermediate = 1024, 512
    tokens = (65, 64)[rank] if small_pool else max_tokens
    args, grad = _make_distributed_backward_inputs(
        rank,
        world,
        device,
        hidden,
        token_count=tokens,
        dedup_peer_stride=peer_stride,
        local_experts=experts,
        intermediate=intermediate,
    )
    if all_empty or (empty_source and rank == 0):
        args = (args[0][:0], *args[1:3], args[3][:0], args[4][:0])
        grad = grad[:0]
    route = args[3]
    gates = args[4]
    if small_pool:
        route.copy_(_combine_small_pool_routes(rank, device))
    if sm_clusters is not None:
        # All sources target one expert twice. Keep the two top-k slots distinct.
        route.zero_()
    swapped = route.flip(1).contiguous()
    if not small_pool:
        swapped.add_(1)
    if cover_boundaries:
        swapped[:2].masked_fill_(swapped[:2] == 1, 3)
        swapped[2:3].masked_fill_(swapped[2:3] == 2, 0)
    routes = (route.clone(), swapped)
    weights_per_route = (gates.clone(), gates.flip(1).contiguous())
    shapes = dict(
        num_experts=world * experts, max_tokens_per_rank=max_tokens, physical_recv_pool_rows=None, drop_on_overflow=False, combine_format=combine_format
    )
    independent = []
    for indices, gate in zip(routes, weights_per_route, strict=True):
        y, dx, dprob, operands = _fixed_training_reference(
            (*args[:3], indices, gate),
            grad,
            ep_group=ep_group,
            gate_up_clamp=None,
            quantized_router_grad=True,
            **shapes,
        )
        dw1, dw2 = operands.dense_wgrads()
        independent.append((y, dx, dprob, _interleave_fc1_wgrad(dw1).contiguous(), dw2.contiguous()))
    if small_pool:
        shapes["physical_recv_pool_rows"] = 256

    weights = _fixed_training_weights(args)

    def make_op(fused, sm=False):
        tuning = MoeEpTuningConfig(
            dfc2_role_clusters=sm_clusters if sm else None,
            dgrad_optimization="sm_specialized" if sm else ("rolling" if rank_dedup else "baseline"),
            input_dedup_mode="rank" if rank_dedup else "off",
            token_back_mode="standalone_warps" if rank_dedup and not fused and not sm else "epi_warps",
        )
        return MoeEp(
            _moe_ep_config(
                **shapes,
                hidden_size=hidden,
                intermediate_size=intermediate,
                top_k=2,
                ep_group=ep_group,
                validation_mode="trusted",
                fc1_weight_layout=MoeEpFc1WeightLayout.GATE_UP_INTERLEAVED_32,
                training_backward_tuning=tuning,
            )
        )

    def buffers(op, fused):
        contracts = op.prepare_training(device=device, enable_combine_wgrad=fused)
        staging = _allocate_training_weight_staging(weights)
        native = (op.pack_forward_weights(weights[0], out=staging[0]), op.pack_backward_weights(weights[1], out=staging[1]))
        outputs = _allocate_stateless_training_outputs(contracts, device, op.training_symmetric_buffers())
        return native, outputs, _allocate_training_wgrad_outputs(independent[0][3:])

    def select(case):
        route.copy_(routes[case])
        gates.copy_(weights_per_route[case])

    def measure(op, native, outputs, gradients, consumer):
        if record_metrics is None:
            return
        from cudnn.moe_ep._autotune import benchmark_candidate, synchronize_candidate

        select(0)
        forward, backward = outputs
        op.training_forward(args[0], route, gates, weights=native[0], out=forward)
        kwargs = dict(
            weights=native[1],
            fc1_preact=forward.fc1_preact,
            fc1_a=forward.fc1_a,
            fc1_sfa=forward.fc1_sfa,
            valid_route_counts=forward.valid_route_counts,
            expert_offsets=forward.expert_offsets,
            out=backward,
        )

        def run():
            if consumer == "fused":
                op.training_backward_with_wgrad(grad, route, gates, **kwargs, wgrad_out=gradients)
            else:
                _, _, operands = op.training_backward(grad, route, gates, **kwargs)
                if consumer == "independent":
                    op.training_wgrad(operands, out=gradients)

        run()
        synchronize_candidate(device=device, group=ep_group)
        graph = torch.cuda.CUDAGraph()
        try:
            with torch.cuda.graph(graph):
                run()
            graph.replay()
            synchronize_candidate(device=device, group=ep_group)
            median, samples = benchmark_candidate(graph.replay, device=device, group=ep_group, timed_iters=10)
        finally:
            graph.reset()
        state = op._training_state
        workspace = state._workspace
        kernel = state.backward_prepared.kernel
        record_metrics(
            f"{op.training_backward_tuning.dgrad_optimization}-{consumer}-rank_dedup={rank_dedup}-requested_k={sm_clusters}",
            dict(
                ep=world,
                rank=rank,
                tokens=len(route),
                hidden=hidden,
                intermediate=intermediate,
                combine=combine_format,
                clusters=kernel.launch_cluster_count,
                k=kernel.sm_dfc2_role_clusters,
                workspace_bytes=workspace.local_layout.total_bytes + workspace.symmetric_layout.total_bytes,
                median_ms=median,
                slow_rank_ms=samples,
            ),
        )

    baseline = []
    with make_op(False) as legacy:
        native, outputs, gradients = buffers(legacy, False)
        if check_contracts:
            with pytest.raises(RuntimeError, match=r"requires prepare_training\(enable_combine_wgrad=True\)"):
                legacy.training_backward_with_wgrad(
                    grad,
                    route,
                    gates,
                    weights=native[1],
                    fc1_preact=None,
                    fc1_a=None,
                    fc1_sfa=None,
                    valid_route_counts=None,
                    expert_offsets=None,
                    out=outputs[1],
                    wgrad_out=gradients,
                )
        for case in range(2):
            select(case)
            y, dx, dprob, operands = _run_stateless_training_step(legacy, args, grad, native, outputs)
            legacy.training_wgrad(operands, out=gradients)
            baseline.append(tuple(value.clone() for value in (y, dx, dprob, gradients.fc1, gradients.fc2)))
        torch.cuda.synchronize(device)

        measure(legacy, native, outputs, gradients, "dx")
        measure(legacy, native, outputs, gradients, "independent")

    if sm_dispatch:
        with make_op(False, sm=True) as ordinary:
            native, outputs, gradients = buffers(ordinary, False)
            state = ordinary._training_state
            kernel = state.backward_prepared.kernel
            assert kernel.sm_specialized_dispatch and kernel.token_back_mode is None
            assert state.standalone_prepared is not None and state.combine_prepared is None
            assert kernel.sm_dfc2_role_clusters == (sm_clusters or kernel.launch_cluster_count // 2)

            def ordinary_step():
                _poison_training_outputs_for_test(*outputs)
                return _run_stateless_training_step(ordinary, args, grad, native, outputs)

            # Check dx before asking for any weight gradient. Only take host
            # assertions after the last collective launch on all ranks.
            snapshots = []
            for case in range(2):
                select(case)
                y, dx, dprob, operands = ordinary_step()
                result = tuple(t.clone() for t in (y, dx, dprob))
                _check_sm_landing(state, ep_group, rank, world, dx.shape[0])
                ordinary.training_wgrad(operands, out=gradients)
                dw = (gradients.fc1.clone(), gradients.fc2.clone())
                ordinary.training_wgrad(operands, out=gradients, accumulate=True)
                snapshots.append((result, dw, (gradients.fc1.clone(), gradients.fc2.clone())))
            graph = torch.cuda.CUDAGraph()
            try:
                # Delay one nonempty receiver after push, before reading landing.
                # The next replay on peers must wait for this reader to release it.
                consumer = state.standalone_prepared

                def delayed_reduce(*launch_args):
                    torch.cuda._sleep(500000)
                    consumer.reduce(*launch_args)

                capture_consumer = replace(consumer, reduce=delayed_reduce) if world > 1 and rank == 1 else consumer
                with patch.object(state, "standalone_prepared", capture_consumer), torch.cuda.graph(graph):
                    captured = ordinary_step()[:3]
                replayed = []
                for index in range(replays):
                    if (rank + index) % 3 == 0:
                        time.sleep(0.002)
                    select(index % 2)
                    graph.replay()
                    replayed.append(tuple(t.clone() for t in captured))
                torch.cuda.synchronize(device)
            finally:
                graph.reset()

            def check_ordinary():
                for case, (result, dw, accumulated) in enumerate(snapshots):
                    _assert_matches_reference(result[0], independent[case][0])
                    _assert_backward_matches(result[1:], independent[case][1:3], routes[case])
                    for actual, twice, ref in zip(dw, accumulated, independent[case][3:], strict=True):
                        torch.testing.assert_close(actual.float(), ref.float(), rtol=0.1, atol=0.1)
                        torch.testing.assert_close(twice.float(), 2 * actual.float(), rtol=0.1, atol=0.1)
                for index, result in enumerate(replayed):
                    case = index % 2
                    _assert_backward_matches(result[1:], independent[case][1:3], routes[case])
                    # Match the same routes and gates. Atomic FP32 dprob keeps its numerical check above.
                    assert_bitwise({"dx": result[1]}, {"dx": snapshots[case][0][1]}, label=f"SM backward replay {index}, case {case}")

            _check_training_on_all_ranks(ep_group, check_ordinary)
            measure(ordinary, native, outputs, gradients, "dx")
            measure(ordinary, native, outputs, gradients, "independent")

    with make_op(True, sm=sm_dispatch) as op:
        native, outputs, gradients = buffers(op, True)
        forward, backward = outputs
        producer = op._training_state.backward_prepared.kernel
        assert producer.sm_specialized_dispatch == sm_dispatch
        if sm_dispatch:
            assert producer.sm_dfc2_role_clusters == (sm_clusters or producer.launch_cluster_count // 2)
        assert producer.token_back_mode is None
        assert producer.input_dedup_mode == ("rank" if rank_dedup else "off")
        assert op._training_state.combine_prepared.entry.wgrad.dw1.a_major_mode.name == "MN"
        combine = op._training_state.combine_buffers

        if check_contracts:
            select(0)
            op.training_forward(args[0], route, gates, weights=native[0], out=forward)
            _check_combine_wgrad_output_contracts(op, grad, route, gates, native[1], forward, backward, gradients)

        def step(take=None):
            active = slice(0, take)
            _poison_training_outputs_for_test(forward, backward)
            gradients.fc1.fill_(float("nan"))
            gradients.fc2.fill_(float("nan"))
            y = op.training_forward(args[0][active], route[active], gates[active], weights=native[0], out=forward)
            dx, dprob = op.training_backward_with_wgrad(
                grad[active],
                route[active],
                gates[active],
                weights=native[1],
                fc1_preact=forward.fc1_preact,
                fc1_a=forward.fc1_a,
                fc1_sfa=forward.fc1_sfa,
                valid_route_counts=forward.valid_route_counts,
                expert_offsets=forward.expert_offsets,
                out=backward,
                wgrad_out=gradients,
            )
            result = (y, dx, dprob, gradients.fc1, gradients.fc2, forward.expert_offsets, combine.ends2)
            return (*result, combine.metadata, combine.counts) if check_routes else result

        eager = []
        for case in range(2):
            select(case)
            eager.append(tuple(value.clone() for value in step()))
            if cover_boundaries:
                expected_counts = (129, 129, 0, 0) if case == 0 else (1, 127, 128, 2)
                assert tuple(forward.valid_route_counts.tolist()) == expected_counts
            if small_pool:
                counts = (128, 1) if rank == 0 else (65, 64)
                assert tuple(op._training_state.combine_buffers.counts.tolist()) == counts
                assert op.physical_recv_pool_rows == 256
                assert op._training_state.views(token_count=tokens).scratch.backward_overflow.item() == 0
        torch.cuda.synchronize(device)
        if ep_group is not None:
            dist.barrier(group=ep_group)
        graph = torch.cuda.CUDAGraph()
        try:
            select(0)
            with torch.cuda.graph(graph):
                captured = step()
            snapshots = []
            for index in range(replays):
                case = index % 2
                if (rank + index) % 3 == 0:
                    time.sleep(0.002)
                select(case)
                graph.replay()
                snapshots.append((case, tuple(value.clone() for value in captured)))
            torch.cuda.synchronize(device)
        finally:
            graph.reset()

        error = None
        try:
            if check_routes:
                for lhs, rhs in zip(eager[0][5:7], eager[1][5:7], strict=True):
                    assert lhs[-1].item() == rhs[-1].item() and not torch.equal(lhs, rhs)
            for case, actual in enumerate(eager):
                torch.testing.assert_close(actual[2], baseline[case][2], rtol=1e-5, atol=1e-4)
                _assert_matches_reference(actual[0], independent[case][0])
                _assert_backward_matches(actual[1:3], independent[case][1:3], routes[case])
                for result, reference, legacy in zip(actual[3:5], independent[case][3:], baseline[case][3:], strict=True):
                    assert torch.isfinite(result).all()
                    torch.testing.assert_close(result.float(), reference.float(), rtol=0.1, atol=0.1)
                    torch.testing.assert_close(result, legacy, rtol=0.1, atol=0.1)
                if all_empty:
                    assert all(value.count_nonzero().item() == 0 for value in (*actual[3:5], *actual[5:7]))
            for case, actual in snapshots:
                reference = eager[case]
                replay_fields = ((0, "y"), (1, "dx"), (3, "dW1"), (4, "dW2"), (5, "dW1 ends"), (6, "dW2 ends"))
                assert_bitwise(
                    {name: actual[index] for index, name in replay_fields},
                    {name: reference[index] for index, name in replay_fields},
                    label=f"Combine–WGrad replay case {case}",
                )
                torch.testing.assert_close(actual[2], reference[2], rtol=1e-5, atol=1e-4)
                if check_routes:
                    _check_combine_wgrad_routes(actual[6:], routes[case], rank, world, peer_stride, experts)
        except BaseException as exc:
            error = exc
        if ep_group is not None:
            errors = [None] * world
            dist.all_gather_object(errors, None if error is None else repr(error), group=ep_group)
            if error is None and any(errors):
                raise AssertionError(f"Combine–WGrad checks failed on peers: {errors}")
        if error is not None:
            raise error
        measure(op, native, outputs, gradients, "fused")
        if cover_boundaries:
            compiled = op._training_state.combine_callable
            select(0)
            for active_tokens in (0, 1):
                eager_short = tuple(value.clone() for value in step(active_tokens))
                torch.cuda.synchronize(device)
                assert eager_short[0].shape[0] == eager_short[1].shape[0] == active_tokens
                assert backward.grad_activation[active_tokens:].isnan().all()
                assert all(torch.isfinite(value).all() for value in eager_short[:5])
                if active_tokens == 0:
                    assert not eager_short[3].count_nonzero().item() and not eager_short[4].count_nonzero().item()
                short_graph = torch.cuda.CUDAGraph()
                try:
                    with torch.cuda.graph(short_graph):
                        short = step(active_tokens)
                    short_graph.replay()
                    torch.cuda.synchronize(device)
                    indices = (0, 1, 3, 4, 5, 6)
                    assert_bitwise(
                        {str(index): short[index] for index in indices},
                        {str(index): eager_short[index] for index in indices},
                        label=f"EP1 T={active_tokens}",
                    )
                    torch.testing.assert_close(short[2], eager_short[2], rtol=1e-5, atol=1e-4)
                finally:
                    short_graph.reset()
            assert op._training_state.combine_callable is compiled


def _check_combine_wgrad_output_contracts(op, grad, route, gates, weight, forward, backward, gradients):
    backward_kwargs = dict(
        weights=weight,
        fc1_preact=forward.fc1_preact,
        fc1_a=forward.fc1_a,
        fc1_sfa=forward.fc1_sfa,
        valid_route_counts=forward.valid_route_counts,
        expert_offsets=forward.expert_offsets,
        out=backward,
    )
    with pytest.raises(RuntimeError, match="fused training instance requires training_backward_with_wgrad"):
        op.training_backward(grad, route, gates, **backward_kwargs)
    with pytest.raises(RuntimeError, match="fused training instance requires training_backward_with_wgrad"):
        op.training_wgrad(None, out=gradients)
    with pytest.raises(ValueError, match="dense BF16 GEMM_ROW_MAJOR"):
        op.training_backward_with_wgrad(
            grad,
            route,
            gates,
            **backward_kwargs,
            wgrad_out=replace(gradients, fc1=gradients.fc1.float()),
        )

    for name, tensor in (("fc1_preact", forward.fc1_preact), ("out.fc1_b", backward.fc1_b)):
        # Preserve the real layout and alignment when constructing overlapping views.
        span = (1 + sum((size - 1) * stride for size, stride in zip(tensor.shape, tensor.stride(), strict=True))) * tensor.element_size()
        grad_bytes = gradients.fc1.numel() * gradients.fc1.element_size()
        slab = torch.empty(grad_bytes + span, dtype=torch.uint8, device=grad.device)
        aliased_gradients = replace(gradients, fc1=slab[:grad_bytes].view(gradients.fc1.dtype).view(gradients.fc1.shape))

        def arguments(offset):
            view = torch.as_strided(slab.view(tensor.dtype), tensor.shape, tensor.stride(), storage_offset=offset // tensor.element_size())
            if name == "fc1_preact":
                return {**backward_kwargs, name: view}
            return {**backward_kwargs, "out": replace(backward, fc1_b=view)}

        with pytest.raises(ValueError, match=rf"wgrad_out\.fc1 must not alias {name}"):
            op.training_backward_with_wgrad(grad, route, gates, **arguments(0), wgrad_out=aliased_gradients)
        separate = arguments(grad_bytes)
        if name == "fc1_preact":
            separate[name].copy_(tensor)
        aliased_gradients.fc1.fill_(float("nan"))
        op.training_backward_with_wgrad(grad, route, gates, **separate, wgrad_out=aliased_gradients)
        assert torch.isfinite(aliased_gradients.fc1).all()


def _check_combine_wgrad_routes(snapshots, source_routes, rank, world, peer_stride, experts):
    """Verify every active producer pool row against the deterministic fixture."""

    ends, metadata, counts = (tensor.tolist() for tensor in snapshots)
    source_rank = (rank - peer_stride) % world
    # Every sender uses the same local expert pattern on its one destination rank.
    expected = [[] for _ in range(experts)]
    for token, expert_ids in enumerate(source_routes.tolist()):
        for slot, expert_id in enumerate(expert_ids):
            expected[expert_id % experts].append((source_rank, token, slot))
    start = 0
    for expert, (end, count) in enumerate(zip(ends, counts, strict=True)):
        assert count == len(expected[expert]) and start + count <= end
        # TokenSrcMetadata stores token at bits 0–15, top-k slot at 16–23, and rank at 24–31.
        observed = [((word >> 24) & 0xFF, word & 0xFFFF, (word >> 16) & 0xFF) for word in metadata[start : start + count]]
        assert sorted(observed) == expected[expert], (expert, observed, expected[expert])
        start = end


def _combine_small_pool_routes(rank, device, *, overflow=False):
    if rank == 0:
        route = torch.tensor([[0, 2]], dtype=torch.int32, device=device).repeat(65, 1)
    else:
        route = torch.tensor([[0, 3]], dtype=torch.int32, device=device).repeat(64, 1)
        route[-1, 0] = 1
        if overflow:
            route[-1, 1] = 0
    return route


def _combine_wgrad_overflow_worker(rank, init_file, evidence, combine_format, use_graph, probe):
    """Run an isolated overflow check with one more route on EP rank zero."""

    import os
    from pathlib import Path

    from cudnn import MoeEp, MoeEpFc1WeightLayout, MoeEpTrainingWgradOutputs

    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    dist.init_process_group(
        "nccl",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=2,
        device_id=device,
        timeout=timedelta(seconds=120),
    )
    args, grad = _make_distributed_backward_inputs(rank, 2, device, 1024, token_count=(65, 64)[rank], dedup_peer_stride=1, intermediate=512)
    weights = _fixed_training_weights(args)
    route, gates = args[3:]
    route.copy_(_combine_small_pool_routes(rank, device))
    excessive = _combine_small_pool_routes(rank, device, overflow=True)
    op = MoeEp(
        _moe_ep_config(
            num_experts=4,
            hidden_size=1024,
            intermediate_size=512,
            top_k=2,
            ep_group=dist.group.WORLD,
            max_tokens_per_rank=128,
            physical_recv_pool_rows=256,
            drop_on_overflow=False,
            combine_format=combine_format,
            fc1_weight_layout=MoeEpFc1WeightLayout.GATE_UP_INTERLEAVED_32,
            validation_mode="trusted",
        )
    )
    requirements = op.prepare_training(device=device, enable_combine_wgrad=True)
    staging = _allocate_training_weight_staging(weights)
    forward_weight = op.pack_forward_weights(weights[0], out=staging[0])
    backward_weight = op.pack_backward_weights(weights[1], out=staging[1])
    forward, backward = _allocate_stateless_training_outputs(requirements, device, op.training_symmetric_buffers())
    wgrad = MoeEpTrainingWgradOutputs(
        fc1=torch.empty(2, 1024, 1024, dtype=torch.bfloat16, device=device),
        fc2=torch.empty(2, 512, 1024, dtype=torch.bfloat16, device=device),
    )
    state = op._training_state
    original_apply = state.apply_overflow
    original_assert = torch._assert_async
    recorded = torch.ones(1, dtype=torch.bool, device=device)
    backward_check = []

    def record_assert(predicate, message):
        assert "receive route-pool overflow" in message and "backward" in message
        backward_check.append(message)
        if probe:
            recorded.copy_(predicate)
        else:
            original_assert(predicate, message)

    def apply_overflow(*, phase):
        if phase == "backward":
            with patch.object(torch, "_assert_async", record_assert):
                original_apply(phase=phase)

    state.apply_overflow = apply_overflow

    def step():
        op.training_forward(args[0], route, gates, weights=forward_weight, out=forward)
        op.training_backward_with_wgrad(
            grad,
            route,
            gates,
            weights=backward_weight,
            fc1_preact=forward.fc1_preact,
            fc1_a=forward.fc1_a,
            fc1_sfa=forward.fc1_sfa,
            valid_route_counts=forward.valid_route_counts,
            expert_offsets=forward.expert_offsets,
            out=backward,
            wgrad_out=wgrad,
        )

    step()
    torch.cuda.synchronize(device)
    if probe:
        assert recorded.item(), "valid warm-up triggered the backward overflow predicate"
    backward_check.clear()
    dist.barrier()
    graph = None
    if use_graph:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            step()
    route.copy_(excessive)
    try:
        if graph is None:
            step()
        else:
            graph.replay()
        torch.cuda.synchronize(device)
    except RuntimeError as error:
        if probe or not backward_check or "device-side assert" not in str(error):
            raise
        assert (Path(evidence) / f"probe-{rank}").is_file()
        (Path(evidence) / f"assert-{rank}").write_text(backward_check[-1])
        # A device assert leaves a sticky context. The parent validates both
        # ranks and each worker exits without collective device cleanup.
        os._exit(0)

    assert probe, "expected a device assert from the fused backward overflow check"
    assert backward_check and not recorded.item(), "fused backward did not report overflow"
    assert int(state.combine_buffers.ends2[-1].item()) <= 256
    if graph is not None:
        graph.reset()
    (Path(evidence) / f"probe-{rank}").write_text(backward_check[-1])
    op.close()
    dist.destroy_process_group()


def _make_distributed_uneven_backward_inputs(
    ep_rank: int,
    ep_size: int,
    device: torch.device,
):
    """Build training inputs with rank-dependent local token counts."""

    base_args = make_distributed_forward_inputs(ep_rank, ep_size, device)
    token_count = ep_rank + 1
    base_token_count = int(base_args[0].shape[0])
    repeats = (token_count + base_token_count - 1) // base_token_count
    activation = quantize_mxfp8(
        base_args[0].dequantize(torch.float32).repeat((repeats, 1))[:token_count].contiguous(),
        axis=1,
    )
    args = (
        activation,
        base_args[1],
        base_args[2],
        base_args[3].repeat((repeats, 1))[:token_count].contiguous(),
        base_args[4].float().repeat((repeats, 1))[:token_count].contiguous(),
    )
    grad_output = quantize_mxfp8(
        _grad_output(
            device,
            args[0].shape[0],
            seed=20261001 + ep_rank,
        ),
        axis=1,
    )
    return args, grad_output


def _check_training_on_all_ranks(ep_group, check):
    """Propagate an assertion before peers start the next collective launch."""
    if ep_group is None:
        check()
        return
    error = None
    try:
        check()
    except Exception as exc:
        error = exc
    failures = [None] * dist.get_world_size(ep_group)
    dist.all_gather_object(failures, None if error is None else repr(error), group=ep_group)
    if error is not None:
        raise error
    assert not any(failures), f"training comparison failed on an EP peer: {failures}"


def _check_training_graph_replays(run, cases, *, device, ep_group):
    graphs = []
    for args, grad_output, reference, expected_wgrads in cases:
        y, dx, dprob, operands, wgrads = run(args, grad_output)
        torch.cuda.synchronize(device)
        eager = {}

        def check_eager():
            _assert_matches_reference(y, reference[0])
            _assert_backward_matches((dx, dprob), (reference[1], reference[2]), args[3])
            _assert_wgrads_match_reference(operands, reference[3], expected_dense=expected_wgrads)
            _assert_training_wgrads_match(wgrads, expected_wgrads)
            eager.update(snapshot(_training_replay_tensors(y, dx, operands, wgrads)))

        _check_training_on_all_ranks(ep_group, check_eager)
        expected_dprob = dprob.clone()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = run(args, grad_output)
        graphs.append((graph, captured, eager, expected_dprob))

    # Captures of different shapes share caller buffers and the prepared state.
    for _ in range(3):
        for graph, outputs, expected, expected_dprob in graphs:
            graph.replay()
            torch.cuda.synchronize(device)

            def check_replay():
                y, dx, dprob, operands, wgrads = outputs
                assert_bitwise(_training_replay_tensors(y, dx, operands, wgrads), expected, "training Graph replay")
                torch.testing.assert_close(dprob, expected_dprob, rtol=1e-5, atol=1e-4)

            _check_training_on_all_ranks(ep_group, check_replay)


def _run_backward_reference_case(
    *,
    device: torch.device,
    ep_group,
    ep_rank: int,
    ep_size: int,
    combine_format: str = "bf16",
    gate_up_clamp: float | None = None,
    expected_global_ranks: tuple[int, ...] | None = None,
    native_weight_storage_mode: str = "contiguous",
    uneven_token_input: bool = False,
    forward_tuning_kwargs: dict | None = None,
    hidden: int = 128,
    backward_tuning_kwargs: dict | None = None,
    dedup_peer_stride: int | None = None,
    empty_source_rank: bool = False,
    graph_replay: bool = False,
    token_count: int = 2,
    sm_drop: bool = False,
) -> None:
    """Run stateless training after the independent distributed oracle."""

    from cudnn import (
        MoeEp,
        MoeEpFc1WeightLayout,
        MoeEpNativeWeightStorageMode,
        MoeEpTuningConfig,
    )

    if uneven_token_input:
        if hidden != 128:
            raise ValueError("uneven-token training inputs have hidden 128")
        args, grad_output = _make_distributed_uneven_backward_inputs(
            ep_rank,
            ep_size,
            device,
        )
        max_tokens_per_rank = ep_size
        physical_recv_pool_rows = 256
        local_token_count = torch.tensor(
            [args[0].shape[0]],
            dtype=torch.int64,
            device=device,
        )
        gathered_token_counts = [torch.empty_like(local_token_count) for _ in range(ep_size)]
        dist.all_gather(
            gathered_token_counts,
            local_token_count,
            group=ep_group,
        )
        token_counts = tuple(int(count.item()) for count in gathered_token_counts)
    else:
        args, grad_output = _make_distributed_backward_inputs(
            ep_rank,
            ep_size,
            device,
            hidden=hidden,
            token_count=token_count,
            dedup_peer_stride=dedup_peer_stride,
        )
        max_tokens_per_rank = int(args[0].shape[0])
        physical_recv_pool_rows = 128
        token_counts = None
        if empty_source_rank and ep_rank == 0:
            args = (args[0][:0], args[1], args[2], args[3][:0], args[4][:0])
            grad_output = grad_output[:0]
        if dedup_peer_stride is not None:
            physical_recv_pool_rows = None
    drop_on_overflow = dedup_peer_stride is None or sm_drop
    num_experts = 2 * ep_size

    # Finish all collective reference work, including dense local dW, before
    # constructing or launching the production operator.
    reference_grad_output = grad_output if isinstance(grad_output, torch.Tensor) else grad_output.dequantize(torch.float32)
    expected = _fixed_training_reference(
        args,
        reference_grad_output,
        combine_format=combine_format,
        gate_up_clamp=gate_up_clamp,
        ep_group=ep_group,
        num_experts=num_experts,
        max_tokens_per_rank=max_tokens_per_rank,
        physical_recv_pool_rows=physical_recv_pool_rows,
        drop_on_overflow=drop_on_overflow,
    )
    expected_y, expected_dx, expected_dprob, expected_wgrads = expected
    expected_fc1_wgrad, expected_fc2_wgrad = expected_wgrads.dense_wgrads()
    expected_dense_wgrads = (
        _interleave_fc1_wgrad(expected_fc1_wgrad),
        expected_fc2_wgrad,
    )
    weights = _fixed_training_weights(args)

    op = MoeEp(
        _moe_ep_config(
            num_experts=num_experts,
            hidden_size=hidden,
            intermediate_size=256,
            top_k=2,
            ep_group=ep_group,
            max_tokens_per_rank=max_tokens_per_rank,
            physical_recv_pool_rows=physical_recv_pool_rows,
            drop_on_overflow=drop_on_overflow,
            combine_format=combine_format,
            gate_up_clamp=gate_up_clamp,
            fc1_weight_layout=(MoeEpFc1WeightLayout.GATE_UP_INTERLEAVED_32),
            training_weight_storage_mode=MoeEpNativeWeightStorageMode(native_weight_storage_mode),
            training_forward_tuning=MoeEpTuningConfig(**(forward_tuning_kwargs or {})),
            training_backward_tuning=MoeEpTuningConfig(**(backward_tuning_kwargs or {})),
        )
    )
    try:
        requirements = op.prepare_training(device=device)
        forward_staging, backward_staging = _allocate_training_weight_staging(weights)
        native_forward = op.pack_forward_weights(
            weights[0],
            out=forward_staging,
        )
        native_backward = op.pack_backward_weights(
            weights[1],
            out=backward_staging,
        )
        discrete_owners = None
        if native_weight_storage_mode == "discrete":
            (
                native_forward,
                native_backward,
                discrete_owners,
            ) = _make_discrete_training_weights(native_forward, native_backward)
            assert discrete_owners
        forward_out, backward_out = _allocate_stateless_training_outputs(
            requirements,
            device,
            op.training_symmetric_buffers(),
        )
        _poison_training_outputs_for_test(forward_out, backward_out)
        actual_y, actual_dx, actual_dprob, actual_wgrads = _run_stateless_training_step(
            op, args, grad_output, (native_forward, native_backward), (forward_out, backward_out)
        )
        grouped_wgrads = None if empty_source_rank else _dense_wgrads_from_grouped_kernel(actual_wgrads)
        wgrad_outputs = _allocate_training_wgrad_outputs(expected_dense_wgrads if grouped_wgrads is None else grouped_wgrads)
        training_wgrads = _run_training_wgrad(
            op,
            actual_wgrads,
            wgrad_outputs,
        )
        torch.cuda.synchronize(device)

        # Finish collective kernels before checking rank-local outputs.
        if ep_group is not None:
            dist.barrier(group=ep_group)

        def check_eager():
            assert op.ep_rank == ep_rank
            assert op.ep_size == ep_size
            if expected_global_ranks is not None:
                assert op.ep_global_ranks == expected_global_ranks
            if dedup_peer_stride is None:
                assert args[3][0, 0] // 2 == ep_rank
                assert args[3][0, 1] // 2 == (ep_rank + 1) % ep_size
                if uneven_token_input:
                    assert token_counts == tuple(range(1, ep_size + 1))
                    assert len(set(token_counts)) == ep_size
                else:
                    assert expected_wgrads.valid_route_counts[1].eq(0)
                    assert actual_wgrads.valid_route_counts[1].eq(0)
            else:
                tuning = op.training_backward_tuning
                kernel = op._training_state.backward_prepared.kernel
                if tuning.dgrad_optimization == "sm_specialized":
                    assert kernel.sm_specialized_dispatch and kernel.token_back_mode is None
                    assert kernel.sm_dfc2_role_clusters == tuning.dfc2_role_clusters
                    assert kernel.token_comm.dispatch_pull_every_route == (tuning._effective_input_dedup_mode == "off")
                else:
                    assert kernel.token_back_mode == tuning.token_back_mode
                    assert kernel.token_comm.input_dedup_mode == tuning._effective_input_dedup_mode
                assert kernel.input_dedup_mode == tuning._effective_input_dedup_mode
                destination = (ep_rank + dedup_peer_stride) % ep_size
                assert (args[3] // 2 == destination).all()
                assert (args[3][:, 0] != args[3][:, 1]).all()
                source = (ep_rank - dedup_peer_stride) % ep_size
                incoming_count = 0 if empty_source_rank and source == 0 else max_tokens_per_rank
                assert (actual_wgrads.valid_route_counts == incoming_count).all()
            _assert_matches_reference(actual_y, expected_y)
            _assert_backward_matches(
                (actual_dx, actual_dprob),
                (expected_dx, expected_dprob),
                args[3],
            )
            _assert_wgrads_match_reference(
                actual_wgrads,
                expected_wgrads,
                expected_dense=expected_dense_wgrads,
            )
            expected_offsets = torch.cumsum(
                torch.div(
                    actual_wgrads.valid_route_counts + 127,
                    128,
                    rounding_mode="floor",
                )
                * 128,
                dim=0,
                dtype=actual_wgrads.expert_offsets.dtype,
            )
            torch.testing.assert_close(
                actual_wgrads.expert_offsets,
                expected_offsets,
                rtol=0,
                atol=0,
            )
            if grouped_wgrads is not None:
                _assert_grouped_wgrads_match_reference(
                    grouped_wgrads,
                    expected_dense_wgrads,
                    reference_name="the independent PyTorch MXFP8 reference",
                )
            _assert_wgrad_padding_rows_contribute_zero(actual_wgrads)
            _assert_training_wgrads_match(
                training_wgrads,
                expected_dense_wgrads,
                grouped=grouped_wgrads,
            )

        _check_training_on_all_ranks(ep_group, check_eager)
        if graph_replay:

            def run(graph_args, graph_grad):
                _poison_training_outputs_for_test(forward_out, backward_out)
                y, dx, dprob, operands = _run_stateless_training_step(
                    op, graph_args, graph_grad, (native_forward, native_backward), (forward_out, backward_out)
                )
                return y, dx, dprob, operands, _run_training_wgrad(op, operands, wgrad_outputs)

            cases = [(args, grad_output, expected, expected_dense_wgrads)]
            if ep_size == 1:
                for count in (0, 1):
                    sliced = (args[0][:count], args[1], args[2], args[3][:count], args[4][:count])
                    grad = grad_output[:count]
                    reference = _fixed_training_reference(
                        sliced, grad, combine_format=combine_format, gate_up_clamp=gate_up_clamp, max_tokens_per_rank=max_tokens_per_rank
                    )
                    fc1, fc2 = reference[3].dense_wgrads()
                    cases.append((sliced, grad, reference, (_interleave_fc1_wgrad(fc1), fc2)))
            _check_training_graph_replays(run, cases, device=device, ep_group=ep_group)
    finally:
        op.close()


def _distributed_backward_worker(
    rank: int,
    world_size: int,
    init_file: str,
    native_weight_storage_mode: str = "contiguous",
    forward_tuning_kwargs: dict | None = None,
    backward_tuning_kwargs: dict | None = None,
    empty_source_rank: bool = False,
) -> None:
    """Run one WORLD-scoped distributed training parity case."""

    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    dist.init_process_group(
        backend="nccl",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=world_size,
        device_id=device,
        timeout=timedelta(seconds=180),
    )
    try:
        _run_backward_reference_case(
            device=device,
            ep_group=dist.group.WORLD,
            ep_rank=rank,
            ep_size=world_size,
            expected_global_ranks=tuple(range(world_size)),
            native_weight_storage_mode=native_weight_storage_mode,
            forward_tuning_kwargs=forward_tuning_kwargs,
            backward_tuning_kwargs=backward_tuning_kwargs,
            dedup_peer_stride=1 if backward_tuning_kwargs is not None else None,
            empty_source_rank=empty_source_rank,
            graph_replay=backward_tuning_kwargs is not None,
        )
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def _distributed_training_preflight_worker(rank: int, world_size: int, init_file: str, mode: str) -> None:
    """Inject a single-rank failure while the peers use real NCCL collectives."""
    from cudnn import MoeEp, MoeEpFc1WeightLayout, MoeEpTuningConfig
    from cudnn.moe_ep import _backend
    from cudnn.moe_ep._megamoe_backend._runtime import RuntimeManager
    from cudnn.moe_ep._megamoe_backend.mxfp8 import _training_resources

    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    faulthandler.dump_traceback_later(100)
    dist.init_process_group(
        backend="nccl",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=world_size,
        device_id=device,
        timeout=timedelta(seconds=120),
    )
    try:
        tuning = MoeEpTuningConfig()
        if mode == "config" and rank == 0:
            tuning = MoeEpTuningConfig(token_back_mode="standalone_warps", input_dedup_mode="rank")
        config = _moe_ep_config(
            num_experts=world_size * 2,
            hidden_size=128,
            intermediate_size=256,
            top_k=2,
            max_tokens_per_rank=2,
            ep_group=dist.group.WORLD,
            physical_recv_pool_rows=None,
            fc1_weight_layout=MoeEpFc1WeightLayout.GATE_UP_INTERLEAVED_32,
            training_backward_tuning=tuning,
        )
        expected = {
            "config": "config must match on every expert-parallel rank",
            "device": "training device must be CUDA",
            "create": "injected backend creation failure",
            "construct": "injected state construction failure",
            "autotune-create": "injected backend creation failure",
        }[mode]
        error_type = ValueError if mode == "device" and rank == 0 else RuntimeError

        with MoeEp(config) as op, ExitStack() as stack:
            acquire = stack.enter_context(patch.object(RuntimeManager, "acquire", side_effect=AssertionError("entered NVSHMEM after preflight failed")))
            if rank == 0:
                if mode in ("create", "autotune-create"):
                    stack.enter_context(patch.object(_backend, "create_backend", side_effect=RuntimeError(expected)))
                elif mode == "construct":
                    stack.enter_context(patch.object(_training_resources, "_Mxfp8TrainingState", side_effect=RuntimeError(expected)))
            if mode == "autotune-create":
                args, grad = _make_distributed_backward_inputs(rank, world_size, device)
                weights = _fixed_training_weights(args)
                forward_out, backward_out = _allocate_training_weight_staging(weights)
                native_forward = op.pack_forward_weights(weights[0], out=forward_out)
                native_backward = op.pack_backward_weights(weights[1], out=backward_out)
                with pytest.raises(error_type, match=expected):
                    op.autotune_training_backward(
                        args[0],
                        grad,
                        args[3],
                        args[4],
                        forward_weights=native_forward,
                        backward_weights=native_backward,
                        candidates=[tuning],
                        warmup_iters=0,
                        timed_iters=1,
                    )
            else:
                requested_device = "cpu" if mode == "device" and rank == 0 else device
                with pytest.raises(error_type, match=expected):
                    op.prepare_training(device=requested_device)
            acquire.assert_not_called()
            assert op._execution_state.backend is None
            assert op._training_state is None
        dist.barrier()
    finally:
        try:
            dist.destroy_process_group()
        finally:
            faulthandler.cancel_dump_traceback_later()


# Qualified DS3 EP4 workload of the upstream ds3_ep4_v1 dgrad preset.
_DS3_EP4_SHAPE = {
    "num_experts": 32,
    "hidden_size": 7168,
    "intermediate_size": 2048,
    "top_k": 8,
    "max_tokens_per_rank": 4096,
    "physical_recv_pool_rows": 131968,
}
_DS3_DGRAD_PROFILES = ("baseline", "rolling", "ds3_ep4_pattern")
# Relative Frobenius error bounds against the independent oracle, whose fp32 GEMMs run in
# IEEE fp32. The oracle computes dprob from the unquantized output gradient, so kernel and
# oracle share one MXFP8 gradient; otherwise dprob would differ by that gradient's
# quantization noise instead of by kernel error.
_DS3_REFERENCE_REL_FRO = {"y": 2e-3, "dx": 5e-3, "dprob": 2e-4, "dw1": 5e-4, "dw2": 5e-4}
# The element-wise dprob bound scales with the tensor, atol = TOL * max(|dprob|.max(), 1):
# each entry is a long reduction whose rounding error follows the tensor's scale, so a
# fixed atol fails entries near zero.
_DS3_DPROB_RTOL = 1e-2
_DS3_DPROB_ATOL = 1e-2
_DS3_REFERENCE_MIN_COSINE = 0.999
# A profile may not be noticeably less accurate than baseline on the same inputs.
_DS3_BASELINE_ERROR_RATIO = 1.1
_DS3_WGRAD_OPERANDS = ("fc1_a", "fc1_sfa", "fc1_b", "fc1_sfb", "fc2_a", "fc2_sfa", "fc2_b", "fc2_sfb")


def _make_ds3_ep4_training_inputs(ep_rank: int, ep_size: int, device: torch.device, routing: str):
    """Build random DS3 EP4 training inputs with uniform or skewed routing.

    The output gradient is returned pre-quantized as MXFP8 along the hidden axis.
    """

    shape = _DS3_EP4_SHAPE
    tokens = shape["max_tokens_per_rank"]
    hidden = shape["hidden_size"]
    intermediate = shape["intermediate_size"]
    num_experts = shape["num_experts"]
    local_experts = num_experts // ep_size
    generator = torch.Generator(device=device).manual_seed(20261105 + 1000 * ep_rank)
    activation = torch.randn(tokens, hidden, generator=generator, device=device).to(torch.bfloat16)
    fc1_weight = quantize_mxfp8(
        torch.randn(local_experts, hidden, 2 * intermediate, generator=generator, device=device) / hidden**0.5,
        axis=1,
    )
    fc2_weight = quantize_mxfp8(
        torch.randn(local_experts, intermediate, hidden, generator=generator, device=device) / intermediate**0.5,
        axis=1,
    )
    scores = torch.rand(tokens, num_experts, generator=generator, device=device)
    if routing == "skewed":
        # Four hot experts, one per rank, are in the top-k of every token that is not rank-local.
        scores[:, torch.arange(1, num_experts, local_experts + 1, device=device)] += 2.0
        # Every fourth token sends all of its routes to one rank, the input-dedup extreme.
        token_index = torch.arange(tokens, device=device)
        target_rank = (ep_rank + token_index // 4) % ep_size
        on_target = torch.arange(num_experts, device=device)[None, :] // local_experts == target_rank[:, None]
        scores = torch.where((token_index % 4 == 0)[:, None] & on_target, scores + 10.0, scores)
    elif routing != "uniform":
        raise ValueError(f"unknown DS3 routing {routing!r}")
    topk_idx = scores.topk(shape["top_k"], dim=1).indices.to(torch.int32).contiguous()
    raw_weights = torch.rand(tokens, shape["top_k"], generator=generator, device=device) + 0.05
    topk_weights = (raw_weights / raw_weights.sum(dim=1, keepdim=True)).contiguous()
    grad_output = quantize_mxfp8(
        _grad_output(device, tokens, seed=20261112 + ep_rank, hidden_size=hidden),
        axis=1,
    )
    return (activation, fc1_weight, fc2_weight, topk_idx, topk_weights), grad_output


def _relative_fro(actual: torch.Tensor, expected: torch.Tensor) -> float:
    return ((actual.float() - expected.float()).norm() / expected.float().norm()).item()


def _assert_same_bits(name: str, actual: torch.Tensor, expected: torch.Tensor) -> None:
    assert actual.dtype == expected.dtype and actual.shape == expected.shape, name
    if actual.element_size() == 1:
        actual, expected = actual.view(torch.uint8), expected.view(torch.uint8)
    assert torch.equal(actual, expected), f"{name} differs bitwise from the baseline profile"


def _run_ds3_profile(args, grad_output, weights, *, device, ep_group, profile):
    """Run one training step and return cloned outputs plus the resolved dgrad config."""

    from cudnn import MoeEp, MoeEpFc1WeightLayout, MoeEpTuningConfig

    op = MoeEp(
        _moe_ep_config(
            **_DS3_EP4_SHAPE,
            ep_group=ep_group,
            drop_on_overflow=True,
            combine_format="mxfp8",
            fc1_weight_layout=MoeEpFc1WeightLayout.GATE_UP_INTERLEAVED_32,
            training_backward_tuning=MoeEpTuningConfig(dgrad_optimization=profile),
        )
    )
    try:
        requirements = op.prepare_training(device=device)
        resolved = dict(op._training_state.backward_prepared.kernel.resolved_dgrad_config)
        forward_staging, backward_staging = _allocate_training_weight_staging(weights)
        native_forward = op.pack_forward_weights(weights[0], out=forward_staging)
        native_backward = op.pack_backward_weights(weights[1], out=backward_staging)
        forward_out, backward_out = _allocate_stateless_training_outputs(
            requirements,
            device,
            op.training_symmetric_buffers(),
        )
        _poison_training_outputs_for_test(forward_out, backward_out)
        y = op.training_forward(args[0], args[3], args[4], weights=native_forward, out=forward_out)
        dx, dprob, wgrads = op.training_backward(
            grad_output,
            args[3],
            args[4],
            weights=native_backward,
            fc1_preact=forward_out.fc1_preact,
            fc1_a=forward_out.fc1_a,
            fc1_sfa=forward_out.fc1_sfa,
            valid_route_counts=forward_out.valid_route_counts,
            expert_offsets=forward_out.expert_offsets,
            out=backward_out,
        )
        torch.cuda.synchronize(device)
        # y, dx and dprob are views of instance-owned symmetric storage; copy them before close.
        outputs = {
            "y": y.clone(),
            "dx": dx.clone(),
            "dprob": dprob.clone(),
            "valid_route_counts": wgrads.valid_route_counts.clone(),
            "expert_offsets": wgrads.expert_offsets.clone(),
            "operands": {name: getattr(wgrads, name).clone() for name in _DS3_WGRAD_OPERANDS},
        }
        outputs["dw1"], outputs["dw2"] = _dense_wgrads_from_operands(wgrads)
        torch.cuda.synchronize(device)
        dist.barrier(group=ep_group)
        return outputs, resolved
    finally:
        op.close()


def _check_ds3_profiles(outputs, resolved, expected) -> None:
    from cudnn.moe_ep._megamoe_backend.mxfp8._arch import BLACKWELL_SM100, architecture_for
    from cudnn.moe_ep._megamoe_backend.mxfp8._backward_compile import (
        _BLACKWELL_RESOLVED_DGRAD_PROFILES,
        _RESOLVED_DGRAD_PROFILES,
    )

    expected_y, expected_dx, expected_dprob, expected_dense, expected_route_counts = expected
    references = {"y": expected_y, "dx": expected_dx, "dprob": expected_dprob, "dw1": expected_dense[0], "dw2": expected_dense[1]}

    # Each profile must resolve to its own upstream schedule bundle, so ds3 cannot
    # silently fall back. On Blackwell this includes the upstream preset name, which
    # becomes ds3_ep4_v1_custom when the preset resolves with overrides.
    architecture = architecture_for(torch.cuda.get_device_capability())
    contract = _BLACKWELL_RESOLVED_DGRAD_PROFILES if architecture is BLACKWELL_SM100 else _RESOLVED_DGRAD_PROFILES
    for profile in _DS3_DGRAD_PROFILES:
        actual = {name: resolved[profile][name] for name in contract[profile]}
        assert actual == contract[profile], f"{profile} resolved to {actual!r}, expected {contract[profile]!r}"

    baseline = outputs["baseline"]
    baseline_errors = {name: _relative_fro(_output_as_float(baseline[name]), reference) for name, reference in references.items()}
    dprob_atol = _DS3_DPROB_ATOL * max(expected_dprob.abs().max().item(), 1.0)
    for profile, actual in outputs.items():
        torch.testing.assert_close(actual["valid_route_counts"], expected_route_counts, rtol=0, atol=0)
        for name, reference in references.items():
            value = _output_as_float(actual[name])
            assert torch.isfinite(value).all(), f"{profile} {name} is not finite"
            error = _relative_fro(value, reference)
            assert error <= _DS3_REFERENCE_REL_FRO[name], f"{profile} {name} relative error {error:.3e} exceeds {_DS3_REFERENCE_REL_FRO[name]:.1e}"
            assert error <= _DS3_BASELINE_ERROR_RATIO * baseline_errors[name], (
                f"{profile} {name} relative error {error:.3e} exceeds " f"{_DS3_BASELINE_ERROR_RATIO}x baseline {baseline_errors[name]:.3e}"
            )
            # cosine_similarity keeps a bf16 operand's norm in bf16, and that rounding biases the cosine; compare in fp32.
            cosine = torch.nn.functional.cosine_similarity(value.flatten(), reference.float().flatten(), dim=0).item()
            assert cosine >= _DS3_REFERENCE_MIN_COSINE, f"{profile} {name} cosine {cosine:.6f}"
        _assert_matches_reference(actual["y"], expected_y)
        torch.testing.assert_close(actual["dx"].float(), expected_dx, **_BACKWARD_CLOSE_KWARGS[0])
        torch.testing.assert_close(actual["dw1"], expected_dense[0], **_WGRAD_CLOSE_KWARGS)
        torch.testing.assert_close(actual["dw2"], expected_dense[1], **_WGRAD_CLOSE_KWARGS)
        torch.testing.assert_close(actual["dprob"], expected_dprob, rtol=_DS3_DPROB_RTOL, atol=dprob_atol)

    # The architecture selects the same FP8 conversion for all three profiles.
    # Only dprob may differ due to the FP32 reduction order.
    for profile in ("rolling", "ds3_ep4_pattern"):
        actual = outputs[profile]
        for name in ("y", "dx", "valid_route_counts", "expert_offsets"):
            _assert_same_bits(f"{profile} {name}", actual[name], baseline[name])
        for name in _DS3_WGRAD_OPERANDS:
            _assert_same_bits(f"{profile} {name}", actual["operands"][name], baseline["operands"][name])
        torch.testing.assert_close(actual["dprob"], baseline["dprob"], rtol=1e-5, atol=1e-4)


def _distributed_ds3_numerics_worker(
    rank: int,
    world_size: int,
    init_file: str,
    routing: str,
) -> None:
    """Compare every dgrad profile on the qualified DS3 EP4 workload."""

    # Run the oracle's fp32 GEMMs in IEEE fp32 whatever the container's default: NGC images set
    # TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=1 and pip torch does not. This worker is its own spawned
    # process, so the setting needs no restore. fp32_precision is torch >= 2.9; allow_tf32 is
    # the older spelling of the same switch, and torch raises when one process mixes the two.
    matmul = torch.backends.cuda.matmul
    if hasattr(matmul, "fp32_precision"):
        matmul.fp32_precision = "ieee"
    else:
        matmul.allow_tf32 = False
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    dist.init_process_group(
        backend="nccl",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=world_size,
        device_id=device,
        timeout=timedelta(seconds=600),
    )
    try:
        ep_group = dist.group.WORLD
        args, grad_output = _make_ds3_ep4_training_inputs(rank, world_size, device, routing)
        # Finish the collective oracle before any production operator exists.
        expected_y, expected_dx, expected_dprob, expected_wgrads = _fixed_training_reference(
            args,
            grad_output.dequantize(torch.float32),
            combine_format="mxfp8",
            gate_up_clamp=None,
            ep_group=ep_group,
            num_experts=_DS3_EP4_SHAPE["num_experts"],
            max_tokens_per_rank=_DS3_EP4_SHAPE["max_tokens_per_rank"],
            physical_recv_pool_rows=_DS3_EP4_SHAPE["physical_recv_pool_rows"],
            drop_on_overflow=True,
        )
        expected_fc1, expected_fc2 = expected_wgrads.dense_wgrads()
        expected = (
            expected_y,
            expected_dx,
            expected_dprob,
            (_interleave_fc1_wgrad(expected_fc1), expected_fc2),
            expected_wgrads.valid_route_counts,
        )
        weights = _fixed_training_weights(args)
        outputs = {}
        resolved = {}
        for profile in _DS3_DGRAD_PROFILES:
            outputs[profile], resolved[profile] = _run_ds3_profile(
                args,
                grad_output,
                weights,
                device=device,
                ep_group=ep_group,
                profile=profile,
            )

        dist.barrier(group=ep_group)
        assertion_error = None
        try:
            _check_ds3_profiles(outputs, resolved, expected)
        except Exception as error:
            assertion_error = error
        dist.barrier(group=ep_group)
        if assertion_error is not None:
            raise assertion_error
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()
