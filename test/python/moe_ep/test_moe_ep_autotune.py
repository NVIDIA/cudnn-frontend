# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Contracts and smoke coverage for the explicit MoeEP sweep autotuner."""

from __future__ import annotations

import contextlib
import inspect
import os
import time
from types import SimpleNamespace

import pytest
import torch
import torch.multiprocessing as mp

from moe_ep.moe_ep_distributed_workers import _distributed_autotune_worker
from moe_ep.moe_ep_test_support import (
    _allocate_stateless_training_outputs,
    _allocate_training_weight_staging,
    _assert_backward_matches,
    _assert_matches_reference,
    _fixed_training_reference,
    _fixed_training_weights,
    _forward_config,
    _grad_output,
    _make_discrete_training_weights,
    _moe_ep_config,
    _reference_forward,
    _replay_cuda_graph,
    _require_distributed_sm107,
    _run_stateless_training_step,
    _sm107_device,
    _training_device,
    make_forward_inputs,
)


def _validated_request(config, *args, **kwargs):
    del args, kwargs
    return SimpleNamespace(config=config, device=torch.device("cuda", 0))


def _patch_common_inference_dependencies(
    patch,
    *,
    api_module,
    backend_module,
    create_backend,
) -> None:
    patch.setattr(api_module, "validate_forward", _validated_request)
    patch.setattr(backend_module, "validate_config", lambda config: None)
    patch.setattr(
        backend_module,
        "validate_request",
        lambda config, request: None,
    )
    patch.setattr(backend_module, "create_backend", create_backend)
    patch.setattr(torch.cuda, "device", lambda device: contextlib.nullcontext())
    patch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_autotune_core_contracts(monkeypatch):
    import cudnn.moe_ep._autotune as autotune_module
    from cudnn import (
        MoeEpAutotuneCandidateResult,
        MoeEpAutotuneResult,
        MoeEpTuningConfig,
    )

    baseline = MoeEpTuningConfig()
    candidate = MoeEpTuningConfig(token_in_flag_batch=2)
    normalize = autotune_module.normalize_candidates
    assert normalize(
        baseline,
        [candidate, baseline, candidate],
        warmup_iters=0,
        timed_iters=1,
        max_candidates=2,
    ) == (baseline, candidate)
    ds3_default = MoeEpTuningConfig(
        dgrad_optimization="ds3_ep4_pattern",
    )
    ds3_explicit = MoeEpTuningConfig(
        epi_flag_batch=(4, 2),
        dgrad_optimization="ds3_ep4_pattern",
    )
    assert normalize(
        baseline,
        [ds3_default, ds3_explicit],
        warmup_iters=0,
        timed_iters=1,
        max_candidates=2,
    ) == (baseline, ds3_default)

    invalid_limits = (
        ({"warmup_iters": -1}, "warmup_iters"),
        ({"timed_iters": 0}, "timed_iters"),
        ({"max_candidates": 33}, "max_candidates"),
    )
    for overrides, message in invalid_limits:
        arguments = {
            "warmup_iters": 0,
            "timed_iters": 1,
            "max_candidates": 32,
            **overrides,
        }
        with pytest.raises(ValueError, match=message):
            normalize(baseline, [baseline], **arguments)

    with pytest.raises(ValueError, match="exceeding max_candidates=1"):
        normalize(
            baseline,
            [candidate],
            warmup_iters=0,
            timed_iters=1,
            max_candidates=1,
        )

    first = MoeEpAutotuneCandidateResult(baseline, 1.0, (1.0,))
    second = MoeEpAutotuneCandidateResult(candidate, 1.0, (1.0,))
    assert autotune_module.select_winner((first, second)) is first
    result = MoeEpAutotuneResult("inference", first.tuning, (first, second))
    assert result.evaluated_candidates == 2

    requirements = {
        name: ((2, 3), (3, 1), torch.float32, 1)
        for name in (
            "fc1_preact",
            "fc1_a",
            "fc1_sfa",
            "valid_route_counts",
            "expert_offsets",
            "fc1_b",
            "fc1_sfb",
            "fc2_a",
            "fc2_sfa",
            "fc2_b",
            "fc2_sfb",
        )
    }
    symmetric_buffers = {
        "output": torch.empty(2, 3),
        "grad_activation": torch.empty(2, 3),
        "dprob": torch.empty(2, 3),
    }
    forward_out, backward_out = autotune_module.allocate_training_outputs(
        requirements,
        torch.device("cpu"),
        symmetric_buffers,
    )
    assert forward_out.output is symmetric_buffers["output"]
    assert backward_out.grad_activation is symmetric_buffers["grad_activation"]
    assert backward_out.dprob is symmetric_buffers["dprob"]

    with monkeypatch.context() as patch:
        remote = (candidate,)
        patch.setattr(autotune_module.dist, "get_world_size", lambda group: 2)

        def gather(output, value, *, group):
            del group
            output[:] = [value, remote]

        patch.setattr(autotune_module.dist, "all_gather_object", gather)
        with pytest.raises(RuntimeError, match="must match on every EP rank"):
            autotune_module.verify_candidates_across_ranks((baseline,), object())

    with monkeypatch.context() as patch:
        local_state = (True, False)
        remote_state = (False, False)
        patch.setattr(autotune_module.dist, "get_world_size", lambda group: 2)

        def gather(output, value, *, group):
            del group
            output[:] = [value, remote_state]

        patch.setattr(autotune_module.dist, "all_gather_object", gather)
        with pytest.raises(RuntimeError, match="matching lifecycle state"):
            autotune_module.verify_state_across_ranks(local_state, object())

    with monkeypatch.context() as patch:
        local_samples = iter((1.0, 7.0, 3.0))

        class Event:
            def record(self, stream):
                del stream

            def synchronize(self):
                pass

            def elapsed_time(self, end):
                del end
                return next(local_samples)

        patch.setattr(torch.cuda, "current_stream", lambda device: object())
        patch.setattr(torch.cuda, "Event", lambda enable_timing: Event())
        patch.setattr(
            autotune_module.dist,
            "all_reduce",
            lambda values, **kwargs: values.copy_(torch.tensor([5.0, 8.0, 4.0], dtype=values.dtype)),
        )
        latency, samples = autotune_module.benchmark_candidate(
            lambda: None,
            device=torch.device("cpu"),
            group=object(),
            timed_iters=3,
        )
        assert samples == (5.0, 8.0, 4.0)
        assert latency == 5.0


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_training_dedup_candidate_keys_use_effective_mode():
    from dataclasses import replace

    from cudnn import MoeEpTuningConfig
    from cudnn.moe_ep._autotune import normalize_candidates
    from cudnn.moe_ep.api import _training_prepare_signature, _training_tuning_key
    from moe_ep.moe_ep_test_support import _training_config

    baseline = MoeEpTuningConfig()
    explicit_off = replace(baseline, input_dedup_mode="off")
    explicit_rank = replace(baseline, input_dedup_mode="rank")
    ds3 = replace(baseline, dgrad_optimization="ds3_ep4_pattern")
    ds3_rank = replace(ds3, input_dedup_mode="rank")
    sm = replace(baseline, dgrad_optimization="sm_specialized")
    assert _training_tuning_key(sm) == _training_tuning_key(replace(sm, input_dedup_mode="off"))
    assert _training_tuning_key(sm) != _training_tuning_key(replace(sm, dfc2_role_clusters=6))
    standalone = replace(explicit_rank, token_back_mode="standalone_warps")
    rank_dedup = replace(baseline, dgrad_optimization="rank_dedup")
    candidates = [explicit_off, explicit_rank, ds3, ds3_rank, rank_dedup, standalone]
    assert normalize_candidates(baseline, candidates, warmup_iters=0, timed_iters=1, max_candidates=4, key=_training_tuning_key) == (
        baseline,
        explicit_rank,
        ds3,
        standalone,
    )
    for implicit, explicit in ((baseline, explicit_off), (ds3, ds3_rank), (rank_dedup, ds3)):
        implicit_config = _training_config(physical_recv_pool_rows=None, training_backward_tuning=implicit)
        explicit_config = _training_config(physical_recv_pool_rows=None, training_backward_tuning=explicit)
        assert _training_prepare_signature(implicit_config) == _training_prepare_signature(explicit_config)


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_autotune_lifecycle_state_excludes_rank_local_device(monkeypatch):
    import cudnn.moe_ep._autotune as autotune_module
    import cudnn.moe_ep.api as api_module
    from cudnn import MoeEp, MoeEpTuningConfig

    captured_states = []
    monkeypatch.setattr(
        autotune_module,
        "verify_state_across_ranks",
        lambda state, group: captured_states.append(state),
    )
    monkeypatch.setattr(api_module, "validate_forward", _validated_request)

    op = MoeEp(_moe_ep_config(**_forward_config()))
    state = op._execution_state
    active_backend = SimpleNamespace(
        resolved_config=state.resolved_config,
        device=torch.device("cuda", 1),
    )
    op._execution_state = type(state)(
        resolved_config=state.resolved_config,
        backend=active_backend,
    )
    try:
        with pytest.raises(RuntimeError, match="cannot autotune on cuda:0"):
            op.autotune_inference(
                None,
                None,
                None,
                None,
                None,
                candidates=[MoeEpTuningConfig()],
                warmup_iters=0,
                timed_iters=1,
            )
        assert captured_states.pop(0) == (True, False)

        value = SimpleNamespace(device=torch.device("cuda", 0))
        with pytest.raises(ValueError, match="cannot autotune on cuda:0"):
            op.autotune_training_forward(
                value,
                None,
                None,
                forward_weights=object(),
                candidates=[MoeEpTuningConfig()],
                warmup_iters=0,
                timed_iters=1,
            )
        assert captured_states.pop(0) == (True, False, "contiguous")
        assert not captured_states
    finally:
        op.close()


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_autotune_api_transactions(monkeypatch):
    import cudnn.moe_ep._autotune as autotune_module
    import cudnn.moe_ep._backend as backend_module
    import cudnn.moe_ep._megamoe_backend.mxfp8._training_execute as execute_module
    import cudnn.moe_ep.api as api_module
    from cudnn import MoeEp, MoeEpTuningConfig

    baseline = MoeEpTuningConfig()
    candidate = MoeEpTuningConfig(token_in_flag_batch=2)

    # Validation failures happen before teardown and preserve active state.
    op = MoeEp(_moe_ep_config(**_forward_config()))
    state = op._execution_state
    active_backend = SimpleNamespace(
        resolved_config=state.resolved_config,
        device=torch.device("cuda", 0),
    )
    op._execution_state = type(state)(
        resolved_config=state.resolved_config,
        backend=active_backend,
    )
    with pytest.raises(ValueError, match="candidates must not be empty"):
        op.autotune_inference(
            None,
            None,
            None,
            None,
            None,
            candidates=[],
            warmup_iters=0,
            timed_iters=1,
        )
    assert op.inference_tuning == baseline
    assert op._execution_state.backend is active_backend
    op._execution_state = type(state)(
        resolved_config=state.resolved_config,
        backend=None,
    )
    op.close()

    # Candidate failure is fail-fast but leaves the active execution state
    # usable and unchanged.
    with monkeypatch.context() as patch:
        calls = []

        class FailingBackend:
            def __init__(self, config):
                self.resolved_config = config
                self.device = torch.device("cuda", 0)

            def forward(self, request):
                calls.append(request.config.public_config.inference_tuning)
                raise RuntimeError("launch failed")

            def close(self):
                pass

        _patch_common_inference_dependencies(
            patch,
            api_module=api_module,
            backend_module=backend_module,
            create_backend=lambda config, device: FailingBackend(config),
        )
        patch.setattr(
            autotune_module,
            "verify_state_across_ranks",
            lambda state, group: None,
        )
        op = MoeEp(_moe_ep_config(**_forward_config()))
        original_state = op._execution_state
        with pytest.raises(RuntimeError, match="candidate 0.*compile/prime"):
            op.autotune_inference(
                None,
                None,
                None,
                None,
                None,
                candidates=[candidate],
                warmup_iters=0,
                timed_iters=1,
            )
        assert calls == [baseline]
        assert op._execution_state is original_state
        assert not op._poisoned
        with pytest.raises(RuntimeError, match="candidate 0.*compile/prime"):
            op.autotune_inference(
                None,
                None,
                None,
                None,
                None,
                candidates=[candidate],
                warmup_iters=0,
                timed_iters=1,
            )
        assert calls == [baseline, baseline]
        assert op._execution_state is original_state
        op.close()

    # Inference commits only the measured winner and retains its rebuilt backend.
    with monkeypatch.context() as patch:
        active_backends = []

        class InferenceBackend:
            def __init__(self, config):
                self.resolved_config = config
                self.device = torch.device("cuda", 0)
                self.closed = False

            def forward(self, request):
                assert request.config == self.resolved_config
                return object()

            def close(self):
                self.closed = True

        def create_inference_backend(config, device):
            del device
            active_backends.append(InferenceBackend(config))
            return active_backends[-1]

        def benchmark_inference(run, *, device, group, timed_iters):
            del device, group, timed_iters
            assert not original_backend.closed
            run()
            tuning = active_backends[-1].resolved_config.public_config.inference_tuning
            latency = 1.0 if tuning == candidate else 2.0
            return latency, (latency,)

        _patch_common_inference_dependencies(
            patch,
            api_module=api_module,
            backend_module=backend_module,
            create_backend=create_inference_backend,
        )
        patch.setattr(
            autotune_module,
            "benchmark_candidate",
            benchmark_inference,
        )
        patch.setattr(
            autotune_module,
            "synchronize_candidate",
            lambda device, group: None,
        )
        op = MoeEp(_moe_ep_config(**_forward_config()))
        original_state = op._execution_state
        original_backend = InferenceBackend(original_state.resolved_config)
        op._execution_state = type(original_state)(
            resolved_config=original_state.resolved_config,
            backend=original_backend,
        )
        result = op.autotune_inference(
            None,
            None,
            None,
            None,
            None,
            candidates=[candidate],
            warmup_iters=0,
            timed_iters=1,
        )
        assert result.winner == candidate
        assert result.evaluated_candidates == 2
        assert op.inference_tuning == candidate
        assert op.config.inference_tuning == candidate
        assert op._execution_state.backend is active_backends[-1]
        assert not active_backends[-1].closed
        assert original_backend.closed
        op.close()

    # Training times forward/backward pairs and leaves preparation to the caller.
    with monkeypatch.context() as patch:
        launches = []
        active_backends = []
        requirement_names = (
            "output",
            "fc1_preact",
            "fc1_a",
            "fc1_sfa",
            "valid_route_counts",
            "expert_offsets",
            "grad_activation",
            "dprob",
            "fc1_b",
            "fc1_sfb",
            "fc2_a",
            "fc2_sfa",
            "fc2_b",
            "fc2_sfb",
        )
        symmetric_buffers = {
            "output": object(),
            "grad_activation": object(),
            "dprob": object(),
        }

        class TrainingState:
            def public_requirements(self):
                return {name: None for name in requirement_names}

            def public_symmetric_buffers(self):
                return symmetric_buffers

            def views(self, *, token_count):
                return token_count

        class TrainingBackend:
            def __init__(self, config):
                self.resolved_config = config
                self.device = torch.device("cuda", 0)

            def prepare_training(self):
                from cudnn import MoeEpNativeWeightStorageMode

                assert self.resolved_config.public_config.training_weight_storage_mode is MoeEpNativeWeightStorageMode.CONTIGUOUS
                return TrainingState()

            def close(self):
                pass

        forward_outputs = SimpleNamespace(
            fc1_preact=object(),
            output=object(),
            fc1_a=object(),
            fc1_sfa=object(),
            valid_route_counts=object(),
            expert_offsets=object(),
        )
        backward_outputs = SimpleNamespace()

        patch.setattr(
            api_module,
            "_validate_training_assert_capability",
            lambda config: None,
        )
        for validation_name in (
            "validate_native_forward_weights",
            "validate_native_backward_weights",
            "validate_training_forward_outputs",
            "validate_training_backward_outputs",
            "validate_training_forward_state",
        ):
            patch.setattr(
                api_module,
                validation_name,
                lambda *args, **kwargs: None,
            )
        patch.setattr(
            api_module,
            "validate_training_input",
            lambda *args, **kwargs: 2,
        )
        patch.setattr(backend_module, "validate_config", lambda config: None)

        def create_training_backend(config, device):
            del device
            active_backends.append(TrainingBackend(config))
            return active_backends[-1]

        patch.setattr(backend_module, "create_backend", create_training_backend)
        patch.setattr(
            autotune_module,
            "allocate_training_outputs",
            lambda requirements, device, symmetric: (
                (forward_outputs, backward_outputs) if symmetric is symmetric_buffers else pytest.fail("autotune used the wrong symmetric buffers")
            ),
        )
        patch.setattr(
            autotune_module,
            "synchronize_candidate",
            lambda device, group: None,
        )

        def benchmark_training(run, *, device, group, timed_iters):
            del device, group, timed_iters
            run()
            public = active_backends[-1].resolved_config.public_config
            tuning = public.training_backward_tuning if launches[-1] == "backward" else public.training_forward_tuning
            latency = 1.0 if tuning == candidate else 2.0
            return latency, (latency,)

        patch.setattr(
            autotune_module,
            "benchmark_candidate",
            benchmark_training,
        )
        patch.setattr(
            torch.cuda,
            "device",
            lambda device: contextlib.nullcontext(),
        )
        patch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
        patch.setattr(
            execute_module,
            "launch_training_forward",
            lambda *args, **kwargs: launches.append("forward"),
        )
        patch.setattr(
            execute_module,
            "launch_training_backward",
            lambda *args, **kwargs: launches.append("backward"),
        )

        from cudnn import MoeEpFc1WeightLayout

        op = MoeEp(
            _moe_ep_config(
                **_forward_config(),
                fc1_weight_layout=(MoeEpFc1WeightLayout.GATE_UP_INTERLEAVED_32),
            )
        )
        value = SimpleNamespace(device=torch.device("cuda", 0))
        forward_result = op.autotune_training_forward(
            value,
            None,
            None,
            forward_weights=object(),
            candidates=[candidate],
            warmup_iters=0,
            timed_iters=1,
        )
        backward_result = op.autotune_training_backward(
            value,
            value,
            None,
            None,
            forward_weights=object(),
            backward_weights=object(),
            candidates=[candidate],
            warmup_iters=0,
            timed_iters=1,
        )
        assert forward_result.mode == "training_forward"
        assert backward_result.mode == "training_backward"
        assert forward_result.winner == backward_result.winner == candidate
        assert launches.count("forward") == 6
        assert launches.count("backward") == 4
        assert op._training_state is None
        assert op._execution_state.backend is None
        for method in (
            op.autotune_training_forward,
            op.autotune_training_backward,
            op.prepare_training,
        ):
            assert "native_weight_storage_mode" not in inspect.signature(method).parameters
        op.close()


def _print_candidate_timings(label, result) -> None:
    print(f"\n{label} autotune timings:", flush=True)
    for index, measurement in enumerate(result.candidates):
        samples = ", ".join(f"{sample:.4f}" for sample in measurement.samples_ms)
        print(
            f"  [{index}] median={measurement.latency_ms:.4f} ms " f"samples=[{samples}] tuning={measurement.tuning}",
            flush=True,
        )


@pytest.mark.L1
@pytest.mark.gpu_exclusive
def test_autotune_ep2_accepts_rank_local_cuda_ordinals(tmp_path):
    world_size = 2
    _require_distributed_sm107(world_size)
    os.environ.setdefault("NVIDIA_IMEX_CHANNELS", "0")
    init_file = tmp_path / "autotune_rank_local_devices.init"
    process_context = mp.spawn(
        _distributed_autotune_worker,
        args=(world_size, str(init_file)),
        nprocs=world_size,
        join=False,
    )
    deadline = time.monotonic() + 240
    while time.monotonic() < deadline:
        if process_context.join(timeout=min(1.0, max(0.0, deadline - time.monotonic()))):
            break
    else:
        for process in process_context.processes:
            if process.is_alive():
                process.terminate()
        for process in process_context.processes:
            process.join(timeout=30)
            if process.is_alive():
                process.kill()
                process.join(timeout=30)
        pytest.fail("distributed autotune workers did not complete")


@pytest.mark.L1
@pytest.mark.gpu_exclusive
def test_autotune_sm107_inference_training_and_graph():
    from cudnn import MoeEp, MoeEpFc1WeightLayout, MoeEpTuningConfig

    device = _sm107_device()
    candidates = [
        MoeEpTuningConfig(),
        MoeEpTuningConfig(token_in_flag_batch=2),
        MoeEpTuningConfig(token_in_flag_batch=4),
        MoeEpTuningConfig(epi_flag_batch=(2, 1)),
        MoeEpTuningConfig(group_hint=64),
        # Forward-kernel knobs (inference and training forward only).
        MoeEpTuningConfig(scheduling="atomic"),
        MoeEpTuningConfig(scheduling="phase_interleave"),
        MoeEpTuningConfig(mixed_cga=True),
    ]

    inference_args = make_forward_inputs(device)
    inference_expected = _reference_forward(inference_args)
    original_topk_idx = inference_args[3].clone()
    alternate_topk_idx = original_topk_idx.flip(1).contiguous()
    alternate_expected = _reference_forward(
        (*inference_args[:3], alternate_topk_idx, inference_args[4]),
    )
    with MoeEp(_moe_ep_config(**_forward_config())) as op:
        result = op.autotune_inference(
            *inference_args,
            candidates=candidates,
            warmup_iters=1,
            timed_iters=2,
        )
        _print_candidate_timings("inference", result)
        actual = op(*inference_args)
        torch.cuda.synchronize(device)
        assert result.evaluated_candidates == len(candidates) == 8
        assert result.winner in candidates
        assert op.inference_tuning == result.winner
        assert op._execution_state.backend is not None
        _assert_matches_reference(actual, inference_expected)
        _replay_cuda_graph(
            op,
            inference_args,
            original_topk_idx,
            inference_expected,
            device,
            alternate_topk_idx=alternate_topk_idx,
            alternate_expected=alternate_expected,
        )

    base_args = make_forward_inputs(device)
    training_args = (
        base_args[0].dequantize(torch.bfloat16),
        base_args[1],
        base_args[2],
        base_args[3],
        base_args[4].float().contiguous(),
    )
    grad_output = _grad_output(
        device,
        training_args[0].shape[0],
        seed=20260903,
    )
    training_expected = _fixed_training_reference(
        training_args,
        grad_output,
        combine_format="bf16",
        gate_up_clamp=None,
    )
    source_weights = _fixed_training_weights(training_args)
    with MoeEp(
        _moe_ep_config(
            num_experts=2,
            hidden_size=128,
            intermediate_size=256,
            top_k=2,
            max_tokens_per_rank=training_args[0].shape[0],
            physical_recv_pool_rows=None,
            drop_on_overflow=True,
            combine_format="bf16",
            fc1_weight_layout=(MoeEpFc1WeightLayout.GATE_UP_INTERLEAVED_32),
        )
    ) as op:
        forward_staging, backward_staging = _allocate_training_weight_staging(source_weights)
        native_forward = op.pack_forward_weights(
            source_weights[0],
            out=forward_staging,
        )
        native_backward = op.pack_backward_weights(
            source_weights[1],
            out=backward_staging,
        )
        forward_result = op.autotune_training_forward(
            training_args[0],
            training_args[3],
            training_args[4],
            forward_weights=native_forward,
            candidates=candidates,
            warmup_iters=1,
            timed_iters=2,
        )
        # Sweep the existing transport knobs and the new Rubin backward path.
        backward_candidates = [
            candidate for candidate in candidates if candidate.token_back_mode == "epi_warps" and candidate.scheduling == "static" and not candidate.mixed_cga
        ]
        transport = MoeEpTuningConfig(dgrad_optimization="rolling", token_back_mode="standalone_warps", input_dedup_mode="rank", token_in_flag_batch=2)
        backward_candidates.append(transport)
        backward_result = op.autotune_training_backward(
            training_args[0],
            grad_output,
            training_args[3],
            training_args[4],
            forward_weights=native_forward,
            backward_weights=native_backward,
            candidates=backward_candidates,
            warmup_iters=1,
            timed_iters=2,
        )
        _print_candidate_timings("training forward", forward_result)
        _print_candidate_timings("training backward", backward_result)
        requirements = op.prepare_training(device=device)
        outputs = _allocate_stateless_training_outputs(
            requirements,
            device,
            op.training_symmetric_buffers(),
        )
        assert any(candidate.tuning == transport and len(candidate.samples_ms) == 2 for candidate in backward_result.candidates)
        assert forward_result.evaluated_candidates == len(candidates) == 8
        assert forward_result.winner in candidates
        assert backward_result.evaluated_candidates == len(backward_candidates)
        assert backward_result.winner in backward_candidates
        assert op.training_forward_tuning == forward_result.winner
        assert op.training_backward_tuning == backward_result.winner
        kernel = op._training_state.backward_prepared.kernel
        assert kernel.token_back_mode == backward_result.winner.token_back_mode
        assert kernel.input_dedup_mode == backward_result.winner._effective_input_dedup_mode

        def run():
            return _run_stateless_training_step(op, training_args, grad_output, (native_forward, native_backward), outputs)

        def check(result):
            _assert_matches_reference(result[0], training_expected[0])
            _assert_backward_matches(result[1:3], training_expected[1:3], training_args[3])

        eager = run()
        torch.cuda.synchronize(device)
        check(eager)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = run()
        graph.replay()
        torch.cuda.synchronize(device)
        check(captured)


@pytest.mark.L1
@pytest.mark.gpu_exclusive
def test_autotune_training_discrete_config_binds_prepare_specialization():
    from cudnn import (
        MoeEp,
        MoeEpFc1WeightLayout,
        MoeEpNativeWeightStorageMode,
        MoeEpTuningConfig,
    )

    device = _training_device()
    base_args = make_forward_inputs(device)
    training_args = (
        base_args[0].dequantize(torch.bfloat16),
        base_args[1],
        base_args[2],
        base_args[3],
        base_args[4].float().contiguous(),
    )
    grad_output = _grad_output(
        device,
        training_args[0].shape[0],
        seed=20260911,
    )
    source_weights = _fixed_training_weights(training_args)
    with MoeEp(
        _moe_ep_config(
            num_experts=2,
            hidden_size=128,
            intermediate_size=256,
            top_k=2,
            max_tokens_per_rank=training_args[0].shape[0],
            physical_recv_pool_rows=256,
            drop_on_overflow=True,
            combine_format="bf16",
            fc1_weight_layout=(MoeEpFc1WeightLayout.GATE_UP_INTERLEAVED_32),
            training_weight_storage_mode=(MoeEpNativeWeightStorageMode.DISCRETE),
        )
    ) as op:
        forward_staging, backward_staging = _allocate_training_weight_staging(source_weights)
        packed_forward = op.pack_forward_weights(
            source_weights[0],
            out=forward_staging,
        )
        packed_backward = op.pack_backward_weights(
            source_weights[1],
            out=backward_staging,
        )
        native_forward, native_backward, owners = _make_discrete_training_weights(
            packed_forward,
            packed_backward,
        )
        assert owners
        result = op.autotune_training_forward(
            training_args[0],
            training_args[3],
            training_args[4],
            forward_weights=native_forward,
            candidates=[MoeEpTuningConfig(token_in_flag_batch=2)],
            warmup_iters=0,
            timed_iters=1,
        )
        assert result.mode == "training_forward"
        op.prepare_training(device=device)
        assert op._training_state.weight_storage_mode == "discrete"
