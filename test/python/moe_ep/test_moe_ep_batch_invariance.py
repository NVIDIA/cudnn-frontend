# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""MoeEp batch invariance covers the BF16 output of rollout and training forward.

The saved, expert-packed training buffers are checked only on identical-batch
replays. No batch-invariance contract applies to gradients or saved buffers.
"""

import os
from contextlib import nullcontext
from dataclasses import replace
from datetime import timedelta
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from determinism_utils import assert_bitwise, assert_golden, snapshot
from moe_ep.moe_ep_test_support import (
    _allocate_stateless_training_outputs,
    _allocate_training_weight_staging,
    _assert_matches_reference,
    _dequantize_wgrad_operand,
    _fixed_training_weights,
    _join_spawned_with_deadline,
    _moe_ep_config,
    _mxfp8_test_device,
    _reference_forward,
    _run_isolated,
    _training_operand_replay_tensors,
    make_distributed_forward_inputs,
    quantize_mxfp8,
)

_SUPPORTED_ARCHITECTURES = ((10, 0), (10, 3), (10, 7))


def _select_tokens(activation, rows):
    if isinstance(activation, torch.Tensor):
        return activation.index_select(0, rows)

    # Keep the exact FP8 payload and E8M0 scales even on Torch versions without FP8 indexing.
    def select_bytes(tensor):
        return tensor.view(torch.uint8).index_select(0, rows).view(tensor.dtype)

    return replace(activation, data=select_bytes(activation.data), scale=select_bytes(activation.scale), logical_shape=(len(rows), activation.shape[1]))


def _check_rollout_and_training(rank, world_size, device, group, *, operand_format="mxfp8", check_golden=True):
    from cudnn import MoeEp, MoeEpFc1WeightLayout, MoeEpTuningConfig

    tokens, hidden = 129, 128
    _, fc1, fc2, _, _ = make_distributed_forward_inputs(rank, world_size, device, hidden=hidden, operand_format=operand_format)
    generator = torch.Generator(device=device).manual_seed(7927 + rank)
    x = torch.randn(tokens, hidden, device=device, generator=generator)
    activations = {"bf16": x.bfloat16(), "fp32": x, "mxfp8": quantize_mxfp8(x, axis=1, operand_format=operand_format)}
    # Route each row to both a local expert and an expert on the next rank.
    ordinal = torch.arange(tokens, dtype=torch.int32, device=device) % 2
    ids = torch.stack((2 * rank + ordinal, 2 * ((rank + 1) % world_size) + (1 - ordinal)), dim=1)
    scores = torch.rand((tokens, 2), generator=generator, device=device)
    config = dict(num_experts=2 * world_size, hidden_size=hidden, intermediate_size=256, top_k=2, ep_group=group, max_tokens_per_rank=tokens)
    base = _moe_ep_config(**config, operand_format=operand_format, batch_invariant=True, inference_tuning=MoeEpTuningConfig(epi_flag_batch=(4, 2)))
    training = replace(base, data_path=replace(base.data_path, fc1_weight_layout=MoeEpFc1WeightLayout.GATE_UP_INTERLEAVED_32))

    inputs = {
        "fp32": x,
        "bf16": activations["bf16"],
        "mxfp8": activations["mxfp8"].data,
        "activation_sf": activations["mxfp8"].scale,
        "expert_ids": ids,
        "routing_weights": scores,
        "fc1": fc1.data,
        "fc1_sf": fc1.scale,
        "fc2": fc2.data,
        "fc2_sf": fc2.scale,
    }
    before = {name: tensor.clone() for name, tensor in inputs.items()}

    # Both roles start from the same logical gate-then-up bank. Training takes the caller's packed weights.
    source = _fixed_training_weights((x, fc1, fc2, ids, scores))
    staging, _ = _allocate_training_weight_staging(source)
    expected = {}
    with MoeEp(training) as train:
        weights = train.pack_forward_weights(source[0], out=staging)
        requirements = train.prepare_training(device=device)
        out, _ = _allocate_stateless_training_outputs(requirements, device, train.training_symmetric_buffers())
        assert out.fc1_a.dtype == fc1.data.dtype
        assert weights.fc1.payload.dtype == fc1.data.dtype
        if world_size == 1 and operand_format == "mxfp8_e5m2":
            with pytest.raises(RuntimeError, match="E4M3"):
                train.training_wgrad(None, out=None)

        def run(activation):
            result = train.training_forward(activation, ids, scores, weights=weights, out=out)
            saved = _training_operand_replay_tensors(out, ("fc1_a",))
            begin = 0
            for expert, (end, count) in enumerate(zip(out.expert_offsets.tolist(), out.valid_route_counts.tolist())):
                saved[f"fc1_preact.{expert}"] = out.fc1_preact[begin : begin + count]
                begin = end
            return {"output": result, **saved}

        # The persistent kernel requires the full resident grid, so replays run serially.
        for fmt, activation in activations.items():
            first = snapshot(run(activation))
            assert_bitwise(run(activation), first, f"{fmt} training replay")
            if world_size == 1 and isinstance(activation, torch.Tensor):
                assert_bitwise(run(torch._neg_view(-activation)), first, f"{fmt} training negative view")
            expected[fmt] = first["output"]
            assert torch.count_nonzero(expected[fmt]) > 0
            # Compare the independent MXFP8 numerical reference separately from cross-role byte equality.
            reference_input = quantize_mxfp8(activation, axis=1, operand_format=operand_format) if isinstance(activation, torch.Tensor) else activation
            _assert_matches_reference(expected[fmt], _reference_forward((reference_input, fc1, fc2, ids, scores), **config, intermediate_format=operand_format))

        assert_bitwise({"output": expected["fp32"]}, {"output": expected["mxfp8"]}, "ordinary FP32 staging versus prequantized FP8")

        # Capacity beyond the new expert offsets is unspecified. Only the live token must match.
        out.fc1_a.view(torch.uint8).fill_(0x42)
        y = train.training_forward(x[64:65], ids[64:65], scores[64:65], weights=weights, out=out)
        assert_bitwise({"output": y}, {"output": expected["fp32"][64:65]}, "short training after FC1 buffer reuse")

        if world_size == 1 and operand_format == "mxfp8_e5m2":
            # Each expert receives this one token. Its token-axis E5M2
            # requantization can exactly represent the original FP8 activation.
            row = torch.tensor([64], device=device)
            selected = _select_tokens(activations["mxfp8"], row)
            train.training_forward(selected, ids[row], scores[row], weights=weights, out=out)
            saved = _dequantize_wgrad_operand(out.fc1_a, out.fc1_sfa, out.expert_offsets, out.valid_route_counts, k_dim=0)
            starts = torch.tensor([0, int(out.expert_offsets[0])], device=device)
            assert_bitwise({"saved": saved[starts]}, {"saved": selected.dequantize().expand(2, -1)}, "training FC1 activation and token-axis scales")

        # Empty source ranks still contribute their local experts to peers.
        prefix = torch.arange(0 if rank == 0 else 1, device=device)
        for fmt, activation in activations.items():
            y = train.training_forward(_select_tokens(activation, prefix), ids[prefix], scores[prefix], weights=weights, out=out)
            assert_bitwise({"output": y}, {"output": expected[fmt][prefix]}, f"{fmt} short training")

    # A shorter rollout selects the same row alone, with new neighbors, out of order and twice.
    batches = ([64], [] if rank == 0 else [1], [128, 64, 0, 64, 1][: 4 + rank % 2])
    with MoeEp(replace(base, parallel=replace(base.parallel, max_tokens_per_rank=5))) as rollout:
        if world_size == 2 and operand_format == "mxfp8":
            from cudnn.moe_ep._megamoe_backend import _workspace
            from cudnn.moe_ep._megamoe_backend.mxfp8 import _backend

            # Fail before signature agreement, before symmetric allocation, and
            # after allocation. Each retry reuses the same rollout instance.
            for target, name in ((_backend, "prepare_kernel"), (_workspace, "_LocalSlab"), (_backend.Mxfp8InputAdapter, "_prepare_weights")):
                failure = f"injected failure in {name}"
                fault = patch.object(target, name, side_effect=ValueError(failure)) if rank == 0 else nullcontext()
                with fault, pytest.raises(ValueError if rank == 0 else RuntimeError, match=failure):
                    rollout(x[:1], fc1, fc2, ids[:1], scores[:1])
            with pytest.raises(ValueError if rank == 0 else RuntimeError, match="topk_idx"):
                rollout(x[:1], fc1, fc2, ids[:0] if rank == 0 else ids[:1], scores[:1])
        for selection in batches:
            rows = torch.tensor(selection, dtype=torch.int64, device=device)
            for fmt, activation in activations.items():
                args = (_select_tokens(activation, rows), fc1, fc2, ids[rows], scores[rows])
                for _ in range(2):
                    assert_bitwise({"output": rollout(*args)}, {"output": expected[fmt][rows]}, f"{fmt} rows={selection}")
                if world_size == 1 and len(selection) > 1 and isinstance(activation, torch.Tensor):
                    view = torch._neg_view(-args[0])
                    resolved = snapshot({"output": rollout(view.resolve_neg(), *args[1:])})
                    assert_bitwise({"output": rollout(view, *args[1:])}, resolved, f"{fmt} rollout negative view")

        if world_size == 1 and operand_format == "mxfp8_e5m2":
            row = slice(64, 65)
            result = rollout(x[row], fc1.dequantize(), fc2.dequantize(), ids[row], scores[row])
            assert_bitwise({"output": result}, {"output": expected["fp32"][row]}, "E5M2 staging of plain expert weights")

    assert_bitwise(inputs, before, "inputs after rollout and training")
    if world_size == 1 and check_golden:
        row = 64
        golden_inputs = {name: tensor if name.startswith("fc") else tensor[row] for name, tensor in inputs.items()}
        golden_name = "moe_ep_batch_invariant_forward_e5m2" if operand_format == "mxfp8_e5m2" else "moe_ep_batch_invariant_forward"
        assert_golden(golden_name, golden_inputs, {fmt: output[row] for fmt, output in expected.items()})


def _distributed_worker(rank, world_size, init_file, operand_format):
    from cudnn.moe_ep._megamoe_backend._runtime import get_runtime_manager

    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", init_method=f"file://{init_file}", rank=rank, world_size=world_size, device_id=device, timeout=timedelta(seconds=180))
    try:
        _check_rollout_and_training(rank, world_size, device, dist.group.WORLD, operand_format=operand_format)
    finally:
        # MoeEp keeps its NVSHMEM runtime alive across instances. Finalize while all peers are present.
        get_runtime_manager().shutdown()
        dist.destroy_process_group()


@pytest.mark.gpu_exclusive
@pytest.mark.parametrize(
    ("world_size", "operand_format"),
    [
        pytest.param(1, "mxfp8", marks=pytest.mark.L0, id="ep1"),
        pytest.param(2, "mxfp8", marks=pytest.mark.L0, id="ep2"),
        pytest.param(4, "mxfp8", marks=pytest.mark.L1, id="ep4"),
        pytest.param(1, "mxfp8_e5m2", marks=pytest.mark.L0, id="ep1-e5m2"),
        pytest.param(2, "mxfp8_e5m2", marks=pytest.mark.L0, id="ep2-e5m2"),
        pytest.param(4, "mxfp8_e5m2", marks=pytest.mark.L1, id="ep4-e5m2"),
    ],
)
def test_batch_invariant_rollout_matches_training(world_size, operand_format, tmp_path, monkeypatch):
    device = _mxfp8_test_device(world_size, architectures=_SUPPORTED_ARCHITECTURES)
    if world_size == 1:
        _check_rollout_and_training(0, 1, device, None, operand_format=operand_format)
    else:
        monkeypatch.setenv("NVIDIA_IMEX_CHANNELS", "0")
        workers = mp.spawn(_distributed_worker, args=(world_size, str(tmp_path / "init"), operand_format), nprocs=world_size, join=False)
        _join_spawned_with_deadline(workers, timeout_seconds=360, what="batch-invariant MoeEp workers")


def _check_nondefault_device(ordinal):
    from cudnn.moe_ep._megamoe_backend._runtime import get_runtime_manager

    device = torch.device("cuda", ordinal)
    with torch.cuda.device(device):
        try:
            _check_rollout_and_training(0, 1, device, None, check_golden=bool(os.environ.get("CUDNN_DETERMINISM_GOLDENS")))
        finally:
            get_runtime_manager().shutdown()


@pytest.mark.L1
@pytest.mark.gpu_exclusive
def test_batch_invariant_heterogeneous_device():
    if os.environ.get("CUTE_DSL_ARCH"):
        pytest.skip("requires automatic DSL architecture detection")
    capabilities = [torch.cuda.get_device_capability(i) for i in range(torch.cuda.device_count())]
    for ordinal, capability in enumerate(capabilities[1:], start=1):
        if capability in _SUPPORTED_ARCHITECTURES and capability != capabilities[0]:
            _run_isolated(_check_nondefault_device, (ordinal,), what="batch-invariant forward on a nondefault GPU architecture")
            return
    pytest.skip("requires a supported device whose architecture differs from CUDA device zero")


@pytest.mark.L0
@pytest.mark.parametrize("kind, payload_dtype", [("mxfp8_e4m3", torch.float8_e4m3fn), ("mxfp8_e5m2", torch.float8_e5m2)])
def test_mxfp8_fused_staging_matches_megamoe_input_quantization(kind, payload_dtype):
    """The standalone quantizer and MoeEp's fused route stage must encode the same logical rows."""
    from cuda.bindings.driver import CUstream

    from cudnn.moe_ep._megamoe_backend.mxfp8._cutedsl import require_megamoe_cutedsl

    require_megamoe_cutedsl()

    from cudnn.moe_ep._megamoe_backend.cutedsl_src.api import ProblemDesc
    from cudnn.moe_ep._megamoe_backend.cutedsl_src.batch_invariant import BatchInvariantMegaMoE
    from cudnn.moe_ep._megamoe_backend.mxfp8._training_stage import Mxfp8TrainingStager

    device = _mxfp8_test_device(1, architectures=_SUPPORTED_ARCHITECTURES)
    hidden, tokens, top_k = 128, 17, 2
    problem = ProblemDesc(dict(batch_invariant=True, quant_kind=kind, hidden_size=hidden))
    quantize = BatchInvariantMegaMoE.input_quantization(problem).aot_compile()
    stager = Mxfp8TrainingStager(hidden, top_k)
    x = torch.randn((tokens, hidden), device=device, dtype=torch.bfloat16, generator=torch.Generator(device=device).manual_seed(7436))
    x[0].zero_()
    x[1].mul_(2.0**-110)
    ids = torch.ones((tokens, top_k), device=device, dtype=torch.int32)
    scores = torch.ones((tokens, top_k), device=device)
    payload = torch.empty_like(x, dtype=payload_dtype)
    scales = torch.empty((128, 16), device=device, dtype=torch.float8_e8m0fnu)
    stager.stage(x, ids, scores, payload, scales, ids, scores, batch_invariant=True)
    for rows in (tokens, 1):
        actual = torch.empty_like(payload[:rows])
        actual_sf = torch.empty_like(scales[:rows])
        actual_sf.view(torch.uint8).fill_(0x42)
        quantize(x[:rows], actual, actual_sf, CUstream(torch.cuda.current_stream().cuda_stream), None)
        assert_bitwise({"payload": actual, "scales": actual_sf[:, :4]}, {"payload": payload[:rows], "scales": scales[:rows, :4]}, kind)
        assert not actual_sf[:, 4:].view(torch.uint8).any()
