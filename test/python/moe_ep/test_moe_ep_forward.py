# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Core MoE EP forward contract, parity, runtime, and distributed tests."""

from __future__ import annotations

import os
import importlib
import inspect
import sys
import time
from dataclasses import FrozenInstanceError, replace
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from moe_ep.moe_ep_distributed_workers import (
    _distributed_inference_overflow_worker,
    _distributed_inference_policy_mismatch_worker,
    _distributed_output_worker,
    _distributed_subgroup_output_worker,
)
from moe_ep.moe_ep_test_support import (
    _assert_matches_reference,
    _forward_config,
    _join_spawned_with_deadline,
    _make_forward_case,
    _moe_ep_config,
    _naive_reference,
    _poison_pre_reduced_for_test,
    _reference_forward,
    _replay_cuda_graph,
    _require_distributed_sm107,
    _run_isolated,
    _sm107_device,
    _stress_backend_reuse,
    make_forward_inputs,
    quantize_mxfp8,
)
from moe_ep.moe_ep_reference import (
    MoeEpReference,
    MoeFormat,
    forward_combine_round_trip,
    quantize_blockwise,
)


def _inference_overflow_config(*, drop_on_overflow: bool):
    return _moe_ep_config(
        **_forward_config(
            num_experts=1,
            hidden_size=128,
            intermediate_size=256,
            top_k=1,
            max_tokens_per_rank=129,
            physical_recv_pool_rows=128,
            drop_on_overflow=drop_on_overflow,
        )
    )


def _inference_overflow_args(device: torch.device, tokens: int):
    return _make_forward_case(
        device,
        experts=1,
        tokens=tokens,
        hidden=128,
        intermediate=256,
        top_k=1,
        index_dtype=torch.int32,
        weight_dtype=torch.bfloat16,
    )


def _inference_overflow_prefix(args, tokens: int):
    from cudnn import BlockScaledTensor

    activation = args[0]
    prefix = BlockScaledTensor(
        data=activation.data[:tokens],
        scale=activation.scale[:tokens],
        format=activation.format,
        logical_shape=(tokens, *activation.logical_shape[1:]),
        axis=activation.axis,
    )
    return (
        prefix,
        args[1],
        args[2],
        args[3][:tokens],
        args[4][:tokens],
    )


def _inference_overflow_error_mode_worker(graph_mode: bool = False) -> None:
    try:
        from cudnn import MoeEp

        device = _sm107_device()
        overflow_args = _inference_overflow_args(device, 129)
        with MoeEp(_inference_overflow_config(drop_on_overflow=False)) as op:
            op(*_inference_overflow_prefix(overflow_args, 128))
            torch.cuda.synchronize(device)
            if graph_mode:
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    op(*overflow_args)
                graph.replay()
            else:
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


# Public API, capability, layout, and workspace contracts.


@pytest.mark.cpu_only_test
@pytest.mark.L0
@pytest.mark.parametrize("physical_capacity", (128, 256, 384))
def test_prescribed_physical_pool_keeps_raw_route_bound(physical_capacity):
    from cudnn import MoeEp
    from cudnn.moe_ep._megamoe_backend.mxfp8._config import (
        Mxfp8KernelConfig,
    )

    with MoeEp(
        _moe_ep_config(
            num_experts=2,
            hidden_size=128,
            intermediate_size=256,
            top_k=2,
            max_tokens_per_rank=256,
            apply_topk_in_fc1=True,
            combine_format="bf16",
            output_format="bf16",
            physical_recv_pool_rows=physical_capacity,
        ),
    ) as op:
        config = Mxfp8KernelConfig.for_inference(
            op._execution_state.resolved_config,
            launch_cluster_count=16,
        )

    assert config.physical_recv_pool_size == physical_capacity
    assert config.max_recv_size_per_rank == 512


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_capacity_preserves_overprovisioned_physical_pool():
    from cudnn import MoeEp
    from cudnn.moe_ep._megamoe_backend.mxfp8._config import (
        Mxfp8KernelConfig,
    )

    with MoeEp(
        _moe_ep_config(
            **_forward_config(),
            physical_recv_pool_rows=384,
        ),
    ) as op:
        config = Mxfp8KernelConfig.for_inference(
            op._execution_state.resolved_config,
            launch_cluster_count=16,
        )

    assert config.physical_recv_pool_size == 384
    assert config.max_recv_size_per_rank == 10


@pytest.mark.cpu_only_test
@pytest.mark.L0
@pytest.mark.parametrize("drop_on_overflow", [False, True])
def test_inference_kernel_transport_always_uses_safe_drop(drop_on_overflow):
    from cudnn import MoeEp
    from cudnn.moe_ep._megamoe_backend.mxfp8._config import (
        Mxfp8KernelConfig,
    )

    with MoeEp(_moe_ep_config(**_forward_config(drop_on_overflow=drop_on_overflow))) as op:
        config = Mxfp8KernelConfig.for_inference(
            op._execution_state.resolved_config,
            launch_cluster_count=16,
        )

    assert config.kernel_drop_on_overflow is True


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_overflow_policy_honors_drop_mode(monkeypatch):
    from cudnn.moe_ep._megamoe_backend.mxfp8._overflow import (
        apply_overflow_policy,
    )

    assertions = []

    def fake_assert_async(condition, message):
        assertions.append((bool(condition.item()), message))

    monkeypatch.setattr(torch, "_assert_async", fake_assert_async)
    overflow_flag = torch.tensor([1], dtype=torch.int32)
    overflow_ok = torch.empty(1, dtype=torch.bool)

    apply_overflow_policy(
        overflow_flag,
        drop_on_overflow=True,
        overflow_ok=overflow_ok,
        message="overflow",
    )
    assert assertions == []

    apply_overflow_policy(
        overflow_flag,
        drop_on_overflow=False,
        overflow_ok=overflow_ok,
        message="overflow",
    )
    assert assertions == [(False, "overflow")]


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_receive_capacity_covers_both_padding_domains():
    from cudnn import MoeEp
    from cudnn.moe_ep._megamoe_backend.mxfp8._config import (
        Mxfp8KernelConfig,
    )

    with MoeEp(
        _moe_ep_config(
            **_forward_config(),
            token_padding_size=256,
        ),
    ) as op:
        resolved = op._execution_state.resolved_config
        inference = Mxfp8KernelConfig.for_inference(
            resolved,
            launch_cluster_count=16,
        )
        training = Mxfp8KernelConfig.for_training_forward(
            resolved,
            launch_cluster_count=16,
        )

        assert op.physical_recv_pool_rows == 512
        assert inference.physical_recv_pool_size == 512
        assert training.physical_recv_pool_size == 512
        assert inference.max_recv_size_per_rank == 10
        assert training.max_recv_size_per_rank == 10


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_explicit_pool_resolves_each_padding_domain_independently():
    from cudnn import MoeEp
    from cudnn.moe_ep._megamoe_backend.mxfp8._config import (
        Mxfp8KernelConfig,
    )

    with MoeEp(
        _moe_ep_config(
            **_forward_config(),
            token_padding_size=256,
            physical_recv_pool_rows=256,
        ),
    ) as op:
        resolved = op._execution_state.resolved_config
        inference = Mxfp8KernelConfig.for_inference(
            resolved,
            launch_cluster_count=16,
        )
        training = Mxfp8KernelConfig.for_training_forward(
            resolved,
            launch_cluster_count=16,
        )

    assert inference.max_recv_size_per_rank == 10
    assert training.max_recv_size_per_rank == 10


@pytest.mark.cpu_only_test
@pytest.mark.L0
@pytest.mark.parametrize("rows, capacity", [(128, 0), (256, 1), (512, 257)])
def test_nvfp4_training_route_capacity_uses_256_row_tiles(rows, capacity):
    from cudnn import MoeEp, MoeFormat

    config = _moe_ep_config(**_forward_config(num_experts=2, top_k=1, physical_recv_pool_rows=rows, max_tokens_per_rank=512))
    with MoeEp(replace(config, data_path=replace(config.data_path, compute_format=MoeFormat.NVFP4))) as op:
        assert op.training_route_capacity == capacity


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_small_pool_rejects_only_the_phase_that_cannot_fit_a_block():
    from cudnn import MoeEp
    from cudnn.moe_ep._megamoe_backend.mxfp8._config import Mxfp8KernelConfig

    with MoeEp(_moe_ep_config(**_forward_config(), token_padding_size=256, physical_recv_pool_rows=128)) as op:
        resolved = op._execution_state.resolved_config
        assert Mxfp8KernelConfig.for_training_forward(resolved, launch_cluster_count=16).physical_recv_pool_size == 128
        with pytest.raises(ValueError, match="token_padding_block"):
            Mxfp8KernelConfig.for_inference(resolved, launch_cluster_count=16)


@pytest.mark.L0
@pytest.mark.parametrize("block, sf, rows, usable, sf_rows", [(256, 128, 384, 256, 384), (128, 256, 256, 256, 512)])
def test_physical_pool_matches_router_padding_bounds(block, sf, rows, usable, sf_rows):
    from cudnn import MoeEp
    from cudnn.moe_ep._megamoe_backend.mxfp8._compile import prepare_kernel
    from cudnn.moe_ep._megamoe_backend.mxfp8._config import Mxfp8KernelConfig

    with MoeEp(_moe_ep_config(**_forward_config(), token_padding_size=block, sf_padding_size=sf, physical_recv_pool_rows=rows)) as op:
        resolved = op._execution_state.resolved_config
        config = Mxfp8KernelConfig.for_inference(resolved, launch_cluster_count=16)
        prepared = prepare_kernel(resolved, config, torch.device("cuda", 0), architecture=(10, 7))
        comm = prepared.kernel.token_comm
        assert prepared.pool_token_capacity == rows
        assert comm.effective_token_capacity == usable
        assert comm.worst_case_sf_token_count == resolved.receive_capacity.inference_sf_pool_rows == sf_rows


@pytest.mark.L0
@pytest.mark.parametrize("physical_capacity", (127, 129))
def test_capacity_rejects_misaligned_physical_pool(physical_capacity):
    from cudnn import MoeEp

    with pytest.raises(ValueError, match=r"P % 128 == 0"):
        MoeEp(
            _moe_ep_config(
                **_forward_config(),
                physical_recv_pool_rows=physical_capacity,
            ),
        )


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_physical_pool_rejects_values_outside_kernel_index_range():
    from cudnn import MoeEpParallelConfig

    with pytest.raises(ValueError, match="Int32 route-index"):
        MoeEpParallelConfig(physical_recv_pool_rows=1 << 31)


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_legacy_public_receive_capacity_name_is_not_an_alias():
    from cudnn import MoeEpParallelConfig

    with pytest.raises(TypeError, match="max_recv_size_per_rank"):
        MoeEpParallelConfig(max_recv_size_per_rank=128)


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_upstream_receive_capacity_applies_per_expert_padding():
    from cudnn.moe_ep._megamoe_backend.cutedsl_src.communication.nvlink_domain.token_comm_deterministic import (
        _compute_receive_capacity,
    )

    capacity = _compute_receive_capacity(
        world_size=4,
        max_tokens_per_rank=64,
        topk=2,
        experts_per_rank=2,
        max_recv_size_per_rank=129,
        padding_block=128,
    )

    assert capacity.raw_route_count == 512
    assert capacity.logical_route_count == 129
    assert capacity.padded_route_count == 256


@pytest.mark.cpu_only_test
@pytest.mark.L0
@pytest.mark.parametrize("logical_limit", (1, 2, 129, 257, 512))
def test_frontend_padding_formula_matches_vendored_upstream(logical_limit):
    from cudnn.moe_ep._config import _required_padded_rows
    from cudnn.moe_ep._megamoe_backend.cutedsl_src.communication.nvlink_domain.token_comm_deterministic import (
        _compute_receive_capacity,
    )

    capacity = _compute_receive_capacity(
        world_size=1,
        max_tokens_per_rank=512,
        topk=1,
        experts_per_rank=2,
        max_recv_size_per_rank=logical_limit,
        padding_block=128,
    )
    assert capacity.padded_route_count == _required_padded_rows(
        logical_limit,
        experts_per_rank=2,
        padding_block=128,
    )


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_upstream_receive_capacity_restores_topology_clamp():
    from cudnn.moe_ep._megamoe_backend.cutedsl_src.communication.nvlink_domain.token_comm_deterministic import (
        _compute_receive_capacity,
    )

    capacity = _compute_receive_capacity(
        world_size=1,
        max_tokens_per_rank=4,
        topk=2,
        experts_per_rank=2,
        max_recv_size_per_rank=257,
        padding_block=128,
    )

    assert capacity.raw_route_count == 8
    assert capacity.logical_route_count == 8
    assert capacity.padded_route_count == 256


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_router_uses_independent_exact_physical_data_capacity():
    from cudnn.moe_ep._megamoe_backend.cutedsl_src.api import (
        ImplDesc,
        ProblemDesc,
    )
    from cudnn.moe_ep._megamoe_backend.cutedsl_src.communication.nvlink_domain.token_comm_deterministic import (
        _MetadataPushRouter,
    )

    problem = {
        "world_size": 1,
        "expert_count": 2,
        "topk": 2,
        "max_tokens_per_rank": 5,
        "max_recv_size_per_rank": 257,
        "apply_topk_at_fc1": True,
    }
    implementation = {
        "token_padding_block": 128,
        "promised_launchable_sm_count": 16,
        "drop_on_overflow": True,
    }
    default_router = _MetadataPushRouter(
        ProblemDesc(problem),
        ImplDesc(implementation),
    )
    exact_router = _MetadataPushRouter(
        ProblemDesc({**problem, "data_token_capacity": 384}),
        ImplDesc(implementation),
    )

    assert default_router.logical_route_capacity == 10
    assert default_router.worst_case_token_count == 256
    assert exact_router.logical_route_capacity == 10
    assert exact_router.worst_case_token_count == 384

    del problem["max_recv_size_per_rank"]
    small = _MetadataPushRouter(ProblemDesc({**problem, "data_token_capacity": 128}), ImplDesc(implementation))
    assert small.logical_route_capacity == 10
    assert small.effective_token_capacity == 128
    with pytest.raises(ValueError, match="max_recv_size_per_rank"):
        _MetadataPushRouter(
            ProblemDesc({**problem, "data_token_capacity": 128, "max_recv_size_per_rank": 1}),
            ImplDesc(implementation),
        )


@pytest.mark.cpu_only_test
@pytest.mark.L0
@pytest.mark.parametrize(
    ("module_name", "class_name"),
    [
        ("rubin.training.mega.fwd_glu.glu_mxfp8_mega_moe_kernel", "Sm107MegaMoEMxfp8GluKernel"),
        ("rubin.training.mega.bwd_dglu.dglu_mxfp8_mega_moe_kernel", "Sm107MegaMoEMxfp8DgluKernel"),
        ("blackwell.training.mega.fwd_glu.glu_mxfp8_mega_moe_kernel", "Sm100MegaMoEMxfp8GluKernel"),
        ("blackwell.training.mega.bwd_dglu.dglu_mxfp8_mega_moe_kernel", "Sm100MegaMoEMxfp8DgluKernel"),
    ],
)
def test_vendored_mega_kernels_accept_physical_capacity(module_name, class_name):
    from cudnn.moe_ep._megamoe_backend.mxfp8._cutedsl import (
        require_megamoe_cutedsl,
    )

    try:
        require_megamoe_cutedsl()
    except RuntimeError as error:
        pytest.skip(str(error))
    module = importlib.import_module(f"cudnn.moe_ep._megamoe_backend.cutedsl_src.kernel_src.{module_name}")
    kernel_class = getattr(module, class_name)

    params = inspect.signature(kernel_class.from_kwargs).parameters
    assert params["max_recv_size_per_rank"].default is None
    assert "data_token_capacity" in params
    assert "data_token_capacity" in kernel_class.problem_desc_require()


@pytest.mark.cpu_only_test
@pytest.mark.L0
@pytest.mark.parametrize("validation_mode", ["strict", "trusted", "async"])
def test_moe_ep_accepts_validation_modes(validation_mode):
    from cudnn import MoeEp

    with MoeEp(_moe_ep_config(**_forward_config(), validation_mode=validation_mode)) as op:
        assert op.validation_mode == validation_mode


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_strict_expert_id_validation_requires_dense_routes():
    from cudnn import MoeEp
    from cudnn.moe_ep._validation import _validate_expert_ids

    with MoeEp(_moe_ep_config(**_forward_config())) as op:
        config = op._execution_state.resolved_config
        _validate_expert_ids(config, torch.tensor([[0, 1]], dtype=torch.int32))
        with pytest.raises(ValueError, match="dropped-route sentinel"):
            _validate_expert_ids(config, torch.tensor([[0, -1]], dtype=torch.int32))
        with pytest.raises(ValueError, match="valid global expert id"):
            _validate_expert_ids(
                config,
                torch.tensor(
                    [[0, config.public_config.model.num_experts]],
                    dtype=torch.int32,
                ),
            )


@pytest.mark.cpu_only_test
@pytest.mark.L0
@pytest.mark.parametrize("validation_mode", [None, True, "fast"])
def test_moe_ep_rejects_invalid_validation_mode(validation_mode):
    from cudnn import MoeEp

    with pytest.raises(ValueError, match="validation_mode"):
        MoeEp(
            _moe_ep_config(
                **_forward_config(),
                validation_mode=validation_mode,
            )
        )


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_moe_ep_constructor_is_config_only():
    from cudnn import MoeEp, MoeEpDataPathConfig

    assert tuple(inspect.signature(MoeEp).parameters) == ("config",)
    with pytest.raises(TypeError, match="unexpected keyword"):
        MoeEp(num_experts=2)
    with pytest.raises(TypeError, match="unexpected keyword"):
        MoeEpDataPathConfig(weight_interleave_size=32)
    with pytest.raises(TypeError, match="MoeEpFc1WeightLayout"):
        MoeEpDataPathConfig(fc1_weight_layout="gate_then_up")


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_moe_ep_config_defaults_are_frozen_and_phase_independent():
    from cudnn import (
        MoeEp,
        MoeEpDataPathConfig,
        MoeEpFc1WeightLayout,
        MoeEpNativeWeightStorageMode,
        MoeEpParallelConfig,
        MoeEpTuningConfig,
        MoeFormat,
    )

    inference_tuning = MoeEpTuningConfig(
        token_back_mode="standalone_warps",
        epi_flag_batch=(4, 2),
        token_in_flag_batch=8,
        group_hint=768,
    )
    config = _moe_ep_config(
        **_forward_config(),
        inference_tuning=inference_tuning,
    )
    independent = _moe_ep_config(**_forward_config())
    assert config.parallel is not independent.parallel
    assert config.data_path is not independent.data_path
    assert config.training_forward_tuning is not independent.training_forward_tuning
    assert config.training_backward_tuning is not independent.training_backward_tuning
    assert independent.inference_tuning is not independent.training_forward_tuning
    assert independent.inference_tuning is not independent.training_backward_tuning
    assert independent.training_forward_tuning is not independent.training_backward_tuning
    with MoeEp(config) as op:
        assert op.config is config
        assert op.inference_tuning is inference_tuning
        assert op.training_forward_tuning == MoeEpTuningConfig()
        assert op.training_backward_tuning == MoeEpTuningConfig()
        assert config.training_weight_storage_mode is MoeEpNativeWeightStorageMode.CONTIGUOUS
        assert op.training_weight_storage_mode is MoeEpNativeWeightStorageMode.CONTIGUOUS
        assert config.parallel == MoeEpParallelConfig(max_tokens_per_rank=5)
        assert config.data_path == MoeEpDataPathConfig(
            output_format=MoeFormat.BF16,
            combine_format=MoeFormat.BF16,
            apply_topk_in_fc1=True,
            fc1_weight_layout=MoeEpFc1WeightLayout.GATE_THEN_UP,
        )
        with pytest.raises(FrozenInstanceError):
            config.validation_mode = "trusted"
        with pytest.raises(FrozenInstanceError):
            config.data_path.gate_up_clamp = 1.0
        with pytest.raises(TypeError, match="training_weight_storage_mode"):
            replace(
                config,
                training_weight_storage_mode="discrete",
            )
        with pytest.raises(AttributeError):
            op.config = config
        for legacy_name in (
            "tuning",
            "forward_tuning",
            "backward_tuning",
        ):
            assert not hasattr(op, legacy_name)


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_dgrad_optimization_public_contract_and_phase_scope():
    from cudnn import MoeEpTuningConfig

    baseline = MoeEpTuningConfig()
    assert baseline.dgrad_optimization == "baseline"

    ds3_default = MoeEpTuningConfig(
        dgrad_optimization="ds3_ep4_pattern",
    )
    ds3_explicit = MoeEpTuningConfig(
        epi_flag_batch=(4, 2),
        dgrad_optimization="ds3_ep4_pattern",
    )
    assert ds3_default == ds3_explicit
    assert ds3_default.epi_flag_batch == (4, 2)

    with pytest.raises(ValueError, match="dgrad_optimization must be one of"):
        MoeEpTuningConfig(dgrad_optimization="unknown")

    invalid_ds3 = (
        {"token_back_mode": "standalone_warps"},
        {"epi_flag_batch": (2, 2)},
        {"token_in_flag_batch": 2},
        {"group_hint": 64},
    )
    for overrides in invalid_ds3:
        with pytest.raises(ValueError, match="ds3_ep4_pattern"):
            MoeEpTuningConfig(
                dgrad_optimization="ds3_ep4_pattern",
                **overrides,
            )

    rolling = MoeEpTuningConfig(dgrad_optimization="rolling")
    with pytest.raises(ValueError, match="supported only by training_backward"):
        _moe_ep_config(
            **_forward_config(),
            inference_tuning=rolling,
        )
    with pytest.raises(ValueError, match="supported only by training_backward"):
        _moe_ep_config(
            **_forward_config(),
            training_forward_tuning=rolling,
        )
    config = _moe_ep_config(
        **_forward_config(),
        training_backward_tuning=rolling,
    )
    assert config.training_backward_tuning is rolling


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_forward_kernel_tuning_public_contract_and_phase_scope():
    from cudnn import MoeEpTuningConfig

    baseline = MoeEpTuningConfig()
    assert (baseline.scheduling, baseline.fc2_bulk_store, baseline.mixed_cga) == ("static", "off", False)

    for scheduling in ("static", "atomic", "phase_interleave"):
        assert MoeEpTuningConfig(scheduling=scheduling).scheduling == scheduling
    for fc2_bulk_store in ("off", "auto", 1, 2, 4, 8):
        assert MoeEpTuningConfig(fc2_bulk_store=fc2_bulk_store).fc2_bulk_store == fc2_bulk_store
    assert MoeEpTuningConfig(mixed_cga=True).mixed_cga is True
    assert baseline.shared_expert_token_back_warps is None
    for warps in (2, 4, 8):
        tuning = MoeEpTuningConfig(shared_expert_token_back_warps=warps)
        assert _moe_ep_config(**_forward_config(), training_forward_tuning=tuning).training_forward_tuning is tuning
        for phase in ("inference_tuning", "training_backward_tuning"):
            with pytest.raises(ValueError, match=rf"{phase}\.shared_expert_token_back_warps"):
                _moe_ep_config(**_forward_config(), **{phase: tuning})
    for invalid in (True, False, 0, 3, 16, "8", 8.0):
        with pytest.raises(ValueError, match="shared_expert_token_back_warps"):
            MoeEpTuningConfig(shared_expert_token_back_warps=invalid)

    with pytest.raises(ValueError, match="scheduling must be one of"):
        MoeEpTuningConfig(scheduling="cluster_launch_control")
    # bool is an int subclass: True must not alias a one-stage bulk store.
    for invalid in (True, False, 0, 3, 16, "on", None, 2.0):
        with pytest.raises(ValueError, match="fc2_bulk_store must be one of"):
            MoeEpTuningConfig(fc2_bulk_store=invalid)
    with pytest.raises(ValueError, match="mixed_cga must be a bool"):
        MoeEpTuningConfig(mixed_cga=1)

    # The DS3 backward preset is unaffected by the forward-kernel fields.
    assert MoeEpTuningConfig(dgrad_optimization="ds3_ep4_pattern").epi_flag_batch == (4, 2)

    forward_knobs = (
        {"scheduling": "atomic"},
        {"scheduling": "phase_interleave"},
        {"fc2_bulk_store": "auto"},
        {"fc2_bulk_store": 8},
        {"mixed_cga": True},
    )
    for overrides in forward_knobs:
        tuning = MoeEpTuningConfig(**overrides)
        for phase in ("inference_tuning", "training_forward_tuning"):
            config = _moe_ep_config(**_forward_config(), **{phase: tuning})
            assert getattr(config, phase) is tuning
        with pytest.raises(ValueError, match="training_backward_tuning does not support"):
            _moe_ep_config(**_forward_config(), training_backward_tuning=tuning)


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_kernel_fingerprint_distinguishes_blackwell_targets():
    from cudnn.moe_ep._megamoe_backend.mxfp8._fingerprint import (
        FINGERPRINT_SCHEMA_VERSION,
        kernel_identity_sha256,
    )

    assert FINGERPRINT_SCHEMA_VERSION == 4
    assert kernel_identity_sha256({"architecture": [10, 0]}) != kernel_identity_sha256({"architecture": [10, 3]})


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_gate_up_clamp_is_canonicalized_in_public_config():
    import math

    from cudnn import MoeEpDataPathConfig

    assert MoeEpDataPathConfig(gate_up_clamp=3).gate_up_clamp == 3.0
    clamp = MoeEpDataPathConfig(gate_up_clamp=-0.0).gate_up_clamp
    assert clamp == 0.0
    assert math.copysign(1.0, clamp) == 1.0
    with pytest.raises(ValueError, match="finite non-negative"):
        MoeEpDataPathConfig(gate_up_clamp=-1.0)


# Single-rank and distributed forward numerical parity.


@pytest.mark.L0
def test_bf16_forward_matches_reference_and_returns_fresh_outputs():
    from cudnn import MoeEp

    device = _sm107_device()
    args = make_forward_inputs(device)
    activation, fc1_weight, fc2_weight = args[:3]
    expected = _reference_forward(args)

    assert activation.logical_shape == (5, 128)
    assert fc1_weight.logical_shape == (2, 128, 512)
    assert fc2_weight.logical_shape == (2, 256, 128)

    with MoeEp(_moe_ep_config(**_forward_config())) as op:
        first = op(*args)
        snapshot = first.clone()
        second = op(*args)
        torch.cuda.synchronize(device)

    assert isinstance(first, torch.Tensor)
    assert isinstance(second, torch.Tensor)
    assert first.shape == second.shape == (5, 128)
    assert first.dtype == second.dtype == torch.bfloat16
    assert first.device == second.device == device
    assert first is not second
    assert first.data_ptr() != second.data_ptr()
    torch.testing.assert_close(first, snapshot, rtol=0, atol=0)
    torch.testing.assert_close(first, second, rtol=0, atol=0)
    _assert_matches_reference(first, expected)


@pytest.mark.L1
@pytest.mark.gpu_exclusive
def test_mxfp8_combine_matches_direct_fp32_training_reference():
    from cudnn import MoeEp

    device = _sm107_device()
    args = make_forward_inputs(device)
    config = _forward_config(
        combine_format="mxfp8",
    )
    expected = _reference_forward(args, **config)

    with MoeEp(_moe_ep_config(**config)) as op:
        actual = op(*args)
        torch.cuda.synchronize(device)

    _assert_matches_reference(actual, expected)


@pytest.mark.L1
@pytest.mark.gpu_exclusive
def test_inference_accepts_exact_padded_fit_above_conservative_limit():
    from cudnn import MoeEp

    device = _sm107_device()
    args = _make_forward_case(device, experts=2, tokens=256, hidden=128, intermediate=256, top_k=1, index_dtype=torch.int32, weight_dtype=torch.bfloat16)
    # Each expert receives exactly 128 rows. The worst-case split would need 384.
    config = _forward_config(num_experts=2, top_k=1, max_tokens_per_rank=256)
    expected = _reference_forward(args, **config)
    with MoeEp(_moe_ep_config(**config, physical_recv_pool_rows=256, drop_on_overflow=False)) as op:
        actual = op(*args)
        torch.cuda.synchronize(device)
    _assert_matches_reference(actual, expected)


@pytest.mark.L1
@pytest.mark.gpu_exclusive
def test_inference_drop_mode_survives_yang_receive_pool_overflow():
    from cudnn import MoeEp

    device = _sm107_device()
    with MoeEp(_inference_overflow_config(drop_on_overflow=True)) as op:
        op(*_inference_overflow_args(device, 128))
        torch.cuda.synchronize(device)
        actual = op(*_inference_overflow_args(device, 129))
        torch.cuda.synchronize(device)

    assert actual.shape == (129, 128)
    probe = torch.ones(1, device=device) + 1
    torch.cuda.synchronize(device)
    assert float(probe.item()) == 2.0


@pytest.mark.L1
@pytest.mark.gpu_exclusive
def test_inference_error_mode_fails_fast_on_yang_receive_pool_overflow():
    _sm107_device()
    process = mp.get_context("spawn").Process(target=_inference_overflow_error_mode_worker)
    process.start()
    process.join(timeout=180)
    if process.is_alive():
        process.terminate()
        process.join(timeout=30)
        pytest.fail("inference overflow error mode did not fail fast")
    assert process.exitcode == 0


@pytest.mark.L1
@pytest.mark.gpu_exclusive
def test_inference_drop_mode_graph_survives_receive_pool_overflow():
    from cudnn import MoeEp

    device = _sm107_device()
    overflow_args = _inference_overflow_args(device, 129)
    with MoeEp(_inference_overflow_config(drop_on_overflow=True)) as op:
        op(*_inference_overflow_prefix(overflow_args, 128))
        torch.cuda.synchronize(device)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            graph_output = op(*overflow_args)
        graph.replay()
        torch.cuda.synchronize(device)

    assert graph_output.shape == (129, 128)
    probe = torch.ones(1, device=device) + 1
    torch.cuda.synchronize(device)
    assert float(probe.item()) == 2.0


@pytest.mark.L1
@pytest.mark.gpu_exclusive
def test_inference_error_mode_graph_fails_fast_on_receive_pool_overflow():
    _sm107_device()
    process = mp.get_context("spawn").Process(
        target=_inference_overflow_error_mode_worker,
        args=(True,),
    )
    process.start()
    process.join(timeout=180)
    if process.is_alive():
        process.terminate()
        process.join(timeout=30)
        pytest.fail("inference graph overflow error mode did not fail fast")
    assert process.exitcode == 0


@pytest.mark.L1
@pytest.mark.gpu_exclusive
@pytest.mark.parametrize(
    ("plain_mask", "plain_dtype"),
    [
        pytest.param(
            (True, False, False),
            torch.bfloat16,
            id="activation-bf16",
        ),
        pytest.param(
            (False, True, False),
            torch.float16,
            id="fc1-fp16",
        ),
        pytest.param(
            (False, False, True),
            torch.float32,
            id="fc2-fp32",
        ),
    ],
)
def test_plain_and_mixed_inputs_match_staged_reference(
    plain_mask,
    plain_dtype,
):
    from cudnn import MoeEp

    device = _sm107_device()
    args = list(make_forward_inputs(device))
    for index, make_plain in enumerate(plain_mask):
        if make_plain:
            args[index] = args[index].dequantize(dtype=plain_dtype)
    args = tuple(args)
    expected = _reference_forward(args)

    with MoeEp(_moe_ep_config(**_forward_config())) as op:
        actual = op(*args)
        torch.cuda.synchronize(device)

    _assert_matches_reference(actual, expected)


@pytest.mark.L1
@pytest.mark.gpu_exclusive
def test_one_operator_switches_mxfp8_and_plain_weight_families():
    from cudnn import MoeEp

    device = _sm107_device()
    quantized_args = make_forward_inputs(device)
    plain_args = (
        quantized_args[0].dequantize(dtype=torch.bfloat16),
        quantized_args[1].dequantize(dtype=torch.bfloat16),
        quantized_args[2].dequantize(dtype=torch.bfloat16),
        *quantized_args[3:],
    )
    expected_quantized = _reference_forward(quantized_args)
    expected_plain = _reference_forward(plain_args)

    with MoeEp(_moe_ep_config(**_forward_config())) as op:
        quantized = op(*quantized_args)
        backend = op._execution_state.backend
        refresh_before = backend._adapter.weight_refresh_count
        plain = op(*plain_args)
        refresh_after = backend._adapter.weight_refresh_count
        torch.cuda.synchronize(device)

    assert op._execution_state.backend is None
    assert refresh_after == refresh_before + 1
    _assert_matches_reference(quantized, expected_quantized)
    _assert_matches_reference(plain, expected_plain)


@pytest.mark.L0
def test_nondefault_inference_tuning_reuses_runtime_workspace():
    from cudnn import MoeEp, MoeEpTuningConfig

    device = _sm107_device()
    args = make_forward_inputs(device)
    expected = _reference_forward(args)
    tuning = MoeEpTuningConfig(
        token_back_mode="standalone_warps",
        epi_flag_batch=(4, 2),
        token_in_flag_batch=4,
        group_hint=64,
    )

    with MoeEp(
        _moe_ep_config(
            **_forward_config(),
            inference_tuning=tuning,
        )
    ) as op:
        first = op(*args)
        backend = op._execution_state.backend
        assert backend is not None
        prepared = backend._prepared_kernel
        assert prepared is not None
        compiled = backend._compiled
        workspace = backend._inference_resources._workspace
        second = op(*args)
        torch.cuda.synchronize(device)

        assert backend._prepared_kernel is prepared
        assert backend._compiled is compiled
        assert backend._inference_resources._workspace is workspace
        assert prepared.config.tuning_signature() == (
            "standalone_warps",
            (4, 2),
            4,
            64,
            False,
            None,
            "static",
            "grouped",
            (2, 1, 1),
            None,
        )

    _assert_matches_reference(first, expected)
    _assert_matches_reference(second, expected)


@pytest.mark.L0
def test_gate_up_clamp_matches_moe_ep_reference():
    from cudnn import MoeEp

    device = _sm107_device()
    args = make_forward_inputs(device)
    clamp = 0.5
    expected = _reference_forward(args, gate_up_clamp=clamp)
    unclamped = _reference_forward(args)

    with MoeEp(_moe_ep_config(**_forward_config(gate_up_clamp=clamp))) as op:
        actual = op(*args)
        torch.cuda.synchronize(device)

    assert not torch.equal(expected, unclamped)
    _assert_matches_reference(actual, expected)


@pytest.mark.L1
@pytest.mark.gpu_exclusive
@pytest.mark.parametrize(
    (
        "experts",
        "tokens",
        "hidden",
        "intermediate",
        "top_k",
        "index_dtype",
        "weight_dtype",
    ),
    [
        pytest.param(
            2,
            3,
            128,
            256,
            1,
            torch.int32,
            torch.bfloat16,
            id="topk1-h128-i256-int32-bf16",
        ),
        pytest.param(
            2,
            5,
            128,
            256,
            2,
            torch.int64,
            torch.float32,
            id="topk2-h128-i256-int64-fp32",
        ),
        pytest.param(
            4,
            1,
            128,
            256,
            3,
            torch.int64,
            torch.float32,
            id="topk3-single-token-vector-tail-int64-fp32",
        ),
        pytest.param(
            4,
            3,
            128,
            256,
            3,
            torch.int32,
            torch.float32,
            id="topk3-vector-tail-int32-fp32",
        ),
        pytest.param(
            4,
            3,
            256,
            256,
            4,
            torch.int32,
            torch.float16,
            id="topk4-h256-i256-int32-fp16",
        ),
        pytest.param(
            32,
            1,
            128,
            256,
            8,
            torch.int64,
            torch.float32,
            id="topk8-boundary-int64-fp32",
        ),
    ],
)
def test_supported_topk_shape_and_routing_format_matrix(
    experts,
    tokens,
    hidden,
    intermediate,
    top_k,
    index_dtype,
    weight_dtype,
):
    from cudnn import MoeEp

    device = _sm107_device()
    args = _make_forward_case(
        device,
        experts=experts,
        tokens=tokens,
        hidden=hidden,
        intermediate=intermediate,
        top_k=top_k,
        index_dtype=index_dtype,
        weight_dtype=weight_dtype,
    )
    config = _forward_config(
        num_experts=experts,
        hidden_size=hidden,
        intermediate_size=intermediate,
        top_k=top_k,
        max_tokens_per_rank=tokens,
    )
    expected = _reference_forward(args, **config)

    with MoeEp(_moe_ep_config(**config)) as op:
        actual = op(*args)
        torch.cuda.synchronize(device)

    assert actual.shape == (tokens, hidden)
    assert actual.dtype == torch.bfloat16
    _assert_matches_reference(actual, expected)


@pytest.mark.L1
@pytest.mark.gpu_exclusive
@pytest.mark.parametrize("combine_format", ["bf16", "mxfp8"])
@pytest.mark.parametrize("capacity", [5, 129])
def test_single_gpu_stress_and_cuda_graph_replay(combine_format, capacity):
    from cudnn import MoeEp

    device = _sm107_device()
    args = make_forward_inputs(device)
    original_topk_idx = args[3].clone()
    original_topk_weights = args[4].clone()
    config = _forward_config(
        combine_format=combine_format,
        max_tokens_per_rank=capacity,
    )
    expected = _reference_forward(args, **config)
    alternate_topk_idx = original_topk_idx.flip(1).contiguous()
    alternate_args = (*args[:3], alternate_topk_idx, args[4])
    alternate_expected = _reference_forward(alternate_args, **config)

    with MoeEp(_moe_ep_config(**config)) as op:
        op.warmup(*args)
        _stress_backend_reuse(
            op,
            args,
            original_topk_idx,
            original_topk_weights,
            device,
            check_weight_refresh=True,
        )

        args[3].copy_(original_topk_idx)
        args[4].copy_(original_topk_weights)
        backend = op._execution_state.backend
        assert backend is not None
        assert backend._prepared_kernel is not None
        assert backend._inference_resources is not None
        assert backend._inference_resources._workspace is not None

        def poison_pre_reduced():
            workspace = backend._inference_resources._workspace.views(args[0].logical_shape[0])
            _poison_pre_reduced_for_test(
                backend._prepared_kernel,
                workspace.symmetric["kernel_shared_workspace"],
            )

        poison_pre_reduced()
        eager = op(*args)
        torch.cuda.synchronize(device)
        _assert_matches_reference(eager, expected)
        _replay_cuda_graph(
            op,
            args,
            original_topk_idx,
            expected,
            device,
            alternate_topk_idx=alternate_topk_idx,
            alternate_expected=alternate_expected,
            poison_before_replay=poison_pre_reduced,
        )


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_forward_mxfp8_combine_is_direct_fp32():
    generator = torch.Generator().manual_seed(20260819)
    accumulator = torch.randn(4, 128, generator=generator) * 3.25

    forward = forward_combine_round_trip(accumulator, MoeFormat.MXFP8)
    direct_fp32 = quantize_blockwise(
        accumulator,
        MoeFormat.MXFP8,
    ).dequantize()
    bf16_preround = quantize_blockwise(
        accumulator.to(torch.bfloat16).float(),
        MoeFormat.MXFP8,
    ).dequantize()

    torch.testing.assert_close(
        forward,
        direct_fp32,
        rtol=0,
        atol=0,
    )
    assert not torch.equal(forward, bf16_preround)


@pytest.mark.L1
@pytest.mark.gpu_exclusive
@pytest.mark.parametrize(
    ("world_size", "combine_format"),
    [
        pytest.param(2, "bf16", id="ep2-bf16"),
        pytest.param(2, "mxfp8", id="ep2-mxfp8"),
        pytest.param(3, "mxfp8", id="ep3-mxfp8"),
        pytest.param(4, "bf16", id="ep4-bf16"),
    ],
)
def test_mxfp8_forward_multi_gpu_matches_reference(
    world_size,
    combine_format,
    tmp_path,
):
    _require_distributed_sm107(world_size)
    os.environ.setdefault("NVIDIA_IMEX_CHANNELS", "0")
    init_file = tmp_path / f"{combine_format}_combine_ep{world_size}.init"
    mp.spawn(
        _distributed_output_worker,
        args=(world_size, str(init_file), combine_format),
        nprocs=world_size,
        join=True,
    )


_FORWARD_TUNING_CASES = {
    "bulk-auto-bf16": ({"fc2_bulk_store": "auto"}, "bf16"),
    "bulk-auto-mxfp8": ({"fc2_bulk_store": "auto"}, "mxfp8"),
    "bulk-4-epi": ({"fc2_bulk_store": 4}, "bf16"),
    "bulk-8-dispatch": ({"fc2_bulk_store": 8, "token_back_mode": "standalone_warps"}, "bf16"),
    "atomic": ({"scheduling": "atomic"}, "bf16"),
    "phase-mixed-bulk": ({"scheduling": "phase_interleave", "mixed_cga": True, "fc2_bulk_store": "auto"}, "bf16"),
    # atomic and phase_interleave switch token-back to atomic-counter claiming; standalone warps then claim that way too.
    "atomic-standalone": ({"scheduling": "atomic", "token_back_mode": "standalone_warps"}, "bf16"),
    "phase-mixed-standalone": (
        {"scheduling": "phase_interleave", "mixed_cga": True, "token_back_mode": "standalone_warps"},
        "bf16",
    ),
}


def _forward_tuning_inference_worker(case_name: str) -> None:
    from cudnn import MoeEp, MoeEpTuningConfig

    tuning_kwargs, combine_format = _FORWARD_TUNING_CASES[case_name]
    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    hidden = 256  # FC2 bulk stores need whole 256-column FC2 tiles.
    args = _make_forward_case(
        device,
        experts=2,
        tokens=5,
        hidden=hidden,
        intermediate=256,
        top_k=2,
        index_dtype=torch.int32,
        weight_dtype=torch.float32,
    )
    config = _forward_config(hidden_size=hidden, combine_format=combine_format)
    expected = _reference_forward(args, **config)
    original_topk_idx = args[3].clone()
    alternate_topk_idx = original_topk_idx.flip(1).contiguous()
    alternate_expected = _reference_forward((*args[:3], alternate_topk_idx, args[4]), **config)

    with MoeEp(_moe_ep_config(**config)) as op:
        default_output = op(*args).clone()
        torch.cuda.synchronize(device)

    tuning = MoeEpTuningConfig(**tuning_kwargs)
    with MoeEp(_moe_ep_config(**config, inference_tuning=tuning)) as op:
        outputs = [op(*args).clone() for _ in range(2)]
        torch.cuda.synchronize(device)
        for output in outputs:
            _assert_matches_reference(output, expected)
            # Tuning changes scheduling and transport only: raw bytes match the default.
            assert torch.equal(output.view(torch.int16), default_output.view(torch.int16))
        prepared = op._execution_state.backend._prepared_kernel
        expected_cluster = (4, 1, 1) if tuning.mixed_cga else (2, 1, 1)
        assert prepared.config.cluster_shape_mnk == expected_cluster
        _replay_cuda_graph(
            op,
            args,
            original_topk_idx,
            expected,
            device,
            alternate_topk_idx=alternate_topk_idx,
            alternate_expected=alternate_expected,
        )


@pytest.mark.L1
@pytest.mark.gpu_exclusive
@pytest.mark.parametrize("case_name", sorted(_FORWARD_TUNING_CASES))
def test_forward_kernel_tuning_inference_matches_reference_and_replays(case_name):
    _sm107_device()
    _run_isolated(
        _forward_tuning_inference_worker,
        (case_name,),
        what=f"inference forward tuning case {case_name}",
    )


_MIXED_CGA_INFERENCE_TUNINGS = {
    "mixed": {"mixed_cga": True},
    "mixed-phase-bulk": {"mixed_cga": True, "scheduling": "phase_interleave", "fc2_bulk_store": "auto"},
    "mixed-phase-standalone": {"mixed_cga": True, "scheduling": "phase_interleave", "token_back_mode": "standalone_warps"},
}


@pytest.mark.L1
@pytest.mark.gpu_exclusive
# EP4 covers EP2's single-node transport; the multi-node cases cover EP8 and above.
@pytest.mark.parametrize("world_size", [4])
@pytest.mark.parametrize("tuning_name", sorted(_MIXED_CGA_INFERENCE_TUNINGS))
def test_mxfp8_forward_multi_gpu_mixed_cga_matches_reference(world_size, tuning_name, tmp_path):
    """Mixed-CGA acceptance G1: upstream CI covers mixed CGA only at EP1."""

    _require_distributed_sm107(world_size)
    os.environ.setdefault("NVIDIA_IMEX_CHANNELS", "0")
    init_file = tmp_path / f"mixed_cga_{tuning_name}_ep{world_size}.init"
    context = mp.spawn(
        _distributed_output_worker,
        args=(world_size, str(init_file), "bf16", 256, _MIXED_CGA_INFERENCE_TUNINGS[tuning_name]),
        nprocs=world_size,
        join=False,
    )
    _join_spawned_with_deadline(context, what=f"EP{world_size} mixed-CGA inference {tuning_name}")


@pytest.mark.L1
@pytest.mark.gpu_exclusive
# EP4 covers EP2's single-node transport; the multi-node cases cover EP8 and above.
@pytest.mark.parametrize("world_size", [4])
@pytest.mark.parametrize("token_back_mode", ["epi_warps", "standalone_warps"])
def test_mxfp8_forward_multi_gpu_fc2_bulk_store_matches_reference(world_size, token_back_mode, tmp_path):
    _require_distributed_sm107(world_size)
    os.environ.setdefault("NVIDIA_IMEX_CHANNELS", "0")
    init_file = tmp_path / f"fc2_bulk_{token_back_mode}_ep{world_size}.init"
    context = mp.spawn(
        _distributed_output_worker,
        args=(world_size, str(init_file), "bf16", 256, {"fc2_bulk_store": "auto", "token_back_mode": token_back_mode}),
        nprocs=world_size,
        join=False,
    )
    _join_spawned_with_deadline(context, what=f"EP{world_size} FC2 bulk-store inference {token_back_mode}")


@pytest.mark.L1
@pytest.mark.gpu_exclusive
@pytest.mark.parametrize("world_size", [2, 4])
@pytest.mark.parametrize("drop_on_overflow", [True, False])
def test_inference_ep_asymmetric_overflow_policy(
    tmp_path,
    world_size,
    drop_on_overflow,
):
    _require_distributed_sm107(world_size)
    os.environ.setdefault("NVIDIA_IMEX_CHANNELS", "0")
    init_file = tmp_path / (f"asymmetric_overflow_ep{world_size}_" f"drop_{int(drop_on_overflow)}.init")
    process_context = mp.spawn(
        _distributed_inference_overflow_worker,
        args=(world_size, str(init_file), drop_on_overflow),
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
        pytest.fail("asymmetric overflow workers did not complete")


@pytest.mark.L1
@pytest.mark.gpu_exclusive
@pytest.mark.parametrize("mismatch", ["drop_on_overflow", "forward_tuning", "combine_format", "bi_format", "small_pool"])
def test_inference_ep2_rejects_overflow_policy_mismatch(tmp_path, mismatch):
    world_size = 2
    _require_distributed_sm107(world_size)
    os.environ.setdefault("NVIDIA_IMEX_CHANNELS", "0")
    init_file = tmp_path / "overflow_policy_mismatch.init"
    workers = mp.spawn(
        _distributed_inference_policy_mismatch_worker,
        args=(world_size, str(init_file), mismatch),
        nprocs=world_size,
        join=False,
    )
    _join_spawned_with_deadline(workers, timeout_seconds=180, what=f"EP2 inference {mismatch} mismatch")


@pytest.mark.L1
@pytest.mark.gpu_exclusive
def test_mxfp8_forward_noncontiguous_ep_subgroups(tmp_path):
    global_world_size = 4
    _require_distributed_sm107(global_world_size)
    os.environ.setdefault("NVIDIA_IMEX_CHANNELS", "0")
    init_file = tmp_path / "two_noncontiguous_ep2.init"
    mp.spawn(
        _distributed_subgroup_output_worker,
        args=(global_world_size, str(init_file)),
        nprocs=global_world_size,
        join=True,
    )


# Input staging and workspace layout.


@pytest.mark.L0
def test_plain_tensor_staging_matches_logical_mxfp8_quantization():
    if not torch.cuda.is_available():
        pytest.skip("MXFP8 staging test requires CUDA")
    from cudnn.moe_ep._megamoe_backend.mxfp8._adapter import (
        _quantize_plain_mxfp8,
    )

    device = torch.device("cuda", 0)
    plain = torch.randn(2, 128, 3, device=device).to(torch.bfloat16)
    actual = _quantize_plain_mxfp8(plain, axis=1)
    expected = quantize_mxfp8(plain, axis=1)

    torch.testing.assert_close(
        actual.data.view(torch.uint8),
        expected.data.view(torch.uint8),
        rtol=0,
        atol=0,
    )
    torch.testing.assert_close(
        actual.scale.view(torch.uint8),
        expected.scale.view(torch.uint8),
        rtol=0,
        atol=0,
    )


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_inference_activation_scale_uses_unpadded_prefix(monkeypatch):
    from cudnn import MoeEp
    from cudnn.moe_ep._megamoe_backend.mxfp8._config import Mxfp8KernelConfig
    from cudnn.moe_ep._megamoe_backend._workspace import (
        WorkspaceRequirements,
        padded_mxfp8_scale_columns,
    )
    from cudnn.moe_ep._megamoe_backend.mxfp8._adapter import (
        Mxfp8InputAdapter,
        Mxfp8Weights,
    )

    assert padded_mxfp8_scale_columns(128) == 16
    assert padded_mxfp8_scale_columns(512) == 16
    assert padded_mxfp8_scale_columns(640) == 32

    with MoeEp(_moe_ep_config(**_forward_config())) as op:
        config = Mxfp8KernelConfig.for_inference(op._execution_state.resolved_config, launch_cluster_count=1)
        requirements = WorkspaceRequirements.for_mxfp8(
            op._execution_state.resolved_config,
            kernel_local_workspace_bytes=128,
            kernel_shared_workspace_bytes=128,
        )
    activation_scale = next(region for region in requirements.symmetric_regions if region.name == "activation_scale")
    assert activation_scale.nbytes == 128 * 16

    capacity = 5
    hidden = 128
    top_k = 2
    symmetric = {
        "activation_data": torch.empty(capacity * hidden, dtype=torch.uint8),
        "activation_scale": torch.empty(activation_scale.nbytes, dtype=torch.uint8),
        "topk_weights": torch.empty(capacity * top_k * 4, dtype=torch.uint8),
        "output_data": torch.empty(capacity * hidden * 2, dtype=torch.uint8),
        "kernel_shared_workspace": torch.empty(128, dtype=torch.uint8),
    }
    symmetric["output_data"].fill_(0xAB)
    local = {
        "topk_idx": torch.empty(capacity * top_k * 4, dtype=torch.uint8),
        "overflow_flag": torch.empty(4, dtype=torch.uint8),
        "overflow_ok": torch.empty(1, dtype=torch.uint8),
        "kernel_local_workspace": torch.empty(128, dtype=torch.uint8),
    }
    request = SimpleNamespace(
        token_count=1,
        activation=quantize_mxfp8(torch.zeros((1, hidden))),
        topk_idx=torch.arange(top_k, dtype=torch.int64).view(1, top_k),
        expert_ids_checked=False,
        topk_weights=torch.ones((1, top_k), dtype=torch.float32),
    )
    resources = SimpleNamespace(
        workspace=SimpleNamespace(symmetric=symmetric, local=local),
    )
    weights = Mxfp8Weights(*(torch.empty(0) for _ in range(4)))
    from cudnn import MoeEpFc1WeightLayout

    adapter = Mxfp8InputAdapter(MoeEpFc1WeightLayout.GATE_THEN_UP)
    monkeypatch.setattr(adapter, "_prepare_weights", lambda *_: weights)
    # Staging a trusted Int64 route must not read device values back to the host.
    monkeypatch.setattr(torch.Tensor, "item", lambda self: pytest.fail("unexpected scalar read"))

    launch = adapter.stage(
        request,
        resources,
        config,
        local_workspace_zero_bytes=0,
        shared_workspace_zero_bytes=0,
        pre_reduced_activation_offset=0,
        pre_reduced_activation_bytes_per_token=top_k * hidden * 2,
        pre_reduced_activation_sf_offset=None,
        pre_reduced_activation_sf_bytes_per_token=0,
        col_quant_data_rows=0,
        col_quant_sf_elements=0,
    )

    assert torch.equal(launch.topk_indices[:1], request.topk_idx.int())
    assert launch.activation_sf.shape == (capacity, 16)
    assert launch.activation_sf.data_ptr() == symmetric["activation_scale"].data_ptr()
    assert launch.overflow_ok is not None
    assert launch.overflow_ok.dtype is torch.bool
    assert launch.overflow_ok.data_ptr() == local["overflow_ok"].data_ptr()
    # The standalone top-k reduction writes the output itself: staging leaves output_data untouched.
    assert (symmetric["output_data"] == 0xAB).all()


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_column_requant_workspace_is_allocated_only_when_enabled():
    from cudnn import MoeEp
    from cudnn.moe_ep._megamoe_backend._workspace import WorkspaceRequirements

    with MoeEp(_moe_ep_config(**_forward_config())) as op:
        disabled = WorkspaceRequirements.for_mxfp8(
            op._execution_state.resolved_config,
            kernel_local_workspace_bytes=128,
            kernel_shared_workspace_bytes=128,
        )
        enabled = WorkspaceRequirements.for_mxfp8(
            op._execution_state.resolved_config,
            kernel_local_workspace_bytes=128,
            kernel_shared_workspace_bytes=128,
            col_quant_data_bytes=640,
            col_quant_sf_bytes=80,
        )

    disabled_names = {region.name for region in disabled.local_regions}
    assert "col_quant_data" not in disabled_names
    assert "col_quant_sf" not in disabled_names
    assert "overflow_ok" in disabled_names
    enabled_sizes = {region.name: region.nbytes for region in enabled.local_regions}
    assert enabled_sizes["col_quant_data"] == 640
    assert enabled_sizes["col_quant_sf"] == 80

    with pytest.raises(ValueError, match="must be enabled together"):
        WorkspaceRequirements.for_mxfp8(
            op._execution_state.resolved_config,
            kernel_local_workspace_bytes=128,
            kernel_shared_workspace_bytes=128,
            col_quant_data_bytes=640,
        )


# Reference and quantization self-checks.


@pytest.mark.cpu_only_test
@pytest.mark.L0
@pytest.mark.parametrize(
    "intermediate_format",
    [None, MoeFormat.MXFP8],
    ids=["fp32-intermediate", "mxfp8-intermediate"],
)
def test_reference_mxfp8_inputs_bf16_combine_matches_naive(
    intermediate_format,
):
    torch.manual_seed(19)
    experts, tokens, hidden, intermediate = 2, 3, 128, 128
    activation = torch.randn(tokens, hidden)
    fc1_weight = torch.randn(experts, hidden, 2 * intermediate) / 8
    fc2_weight = torch.randn(experts, intermediate, hidden) / 8
    q_activation = quantize_blockwise(activation, MoeFormat.MXFP8, axis=1)
    q_fc1 = quantize_blockwise(fc1_weight, MoeFormat.MXFP8, axis=1)
    q_fc2 = quantize_blockwise(fc2_weight, MoeFormat.MXFP8, axis=1)
    topk_idx = torch.tensor([[0], [1], [0]], dtype=torch.int64)
    topk_weights = torch.ones(tokens, 1)
    op = MoeEpReference(
        num_experts=experts,
        hidden_size=hidden,
        intermediate_size=intermediate,
        top_k=1,
        combine_format="bf16",
        output_format="bf16",
        intermediate_format=intermediate_format,
    )

    actual = op(q_activation, q_fc1, q_fc2, topk_idx, topk_weights)
    expected = _naive_reference(
        q_activation.dequantize(),
        q_fc1.dequantize(),
        q_fc2.dequantize(),
        topk_idx,
        topk_weights,
        apply_topk_in_fc1=True,
        combine_format=MoeFormat.BF16,
        intermediate_format=intermediate_format,
    )
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


# Host-side EP topology and runtime bootstrap.


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_e5m2_operand_format_contract():
    from cudnn import MoeFormat as PublicFormat
    from cudnn.moe_ep._config import resolve_moe_ep_config
    from cudnn.moe_ep._megamoe_backend.mxfp8._config import Mxfp8KernelConfig

    base = _moe_ep_config(**_forward_config())
    e5_data_path = replace(base.data_path, operand_format=PublicFormat.MXFP8_E5M2)
    with pytest.raises(ValueError, match="batch_invariant=True"):
        replace(base, data_path=e5_data_path)
    with pytest.raises(ValueError, match="BF16 combine_format"):
        replace(base, data_path=replace(e5_data_path, combine_format=PublicFormat.MXFP8), batch_invariant=True)
    for field in ("combine_format", "output_format"):
        with pytest.raises(ValueError, match=f"MXFP8_E5M2 .*{field}"):
            replace(base.data_path, **{field: PublicFormat.MXFP8_E5M2})

    e4 = resolve_moe_ep_config(replace(base, batch_invariant=True))
    e5_public = replace(base, data_path=e5_data_path, batch_invariant=True)
    e5 = resolve_moe_ep_config(e5_public)
    # Rollout can select E5M2 independently of an unused training backward profile.
    rolling = replace(e5_public, training_backward_tuning=replace(base.training_backward_tuning, dgrad_optimization="rolling"))
    assert Mxfp8KernelConfig.for_inference(resolve_moe_ep_config(rolling), launch_cluster_count=1) == Mxfp8KernelConfig.for_inference(
        e5, launch_cluster_count=1
    )
    for build in (Mxfp8KernelConfig.for_inference, Mxfp8KernelConfig.for_training_forward, Mxfp8KernelConfig.for_training_backward):
        old = build(e4, launch_cluster_count=1)
        new = build(e5, launch_cluster_count=1)
        assert new.effective_config()["operand_format"] == "mxfp8_e5m2"
        assert old.compile_key(torch.device("cuda:0"), (10, 7), ()) != new.compile_key(torch.device("cuda:0"), (10, 7), ())


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_blackwell_batch_invariant_forward_descriptors(monkeypatch):
    from cudnn import MoeFormat
    from cudnn.moe_ep._config import resolve_moe_ep_config
    from cudnn.moe_ep._megamoe_backend.mxfp8._compile import prepare_kernel
    from cudnn.moe_ep._megamoe_backend.mxfp8._config import Mxfp8KernelConfig

    cutlass = pytest.importorskip("cutlass")
    from cutlass.base_dsl import Arch

    monkeypatch.setattr(cutlass.cutlass_dsl.CuTeDSL._get_dsl(), "get_arch_enum", lambda: Arch.from_string("sm_103a"))
    for fmt in (MoeFormat.MXFP8, MoeFormat.MXFP8_E5M2):
        config = _moe_ep_config(**_forward_config(operand_format=fmt, batch_invariant=True, physical_recv_pool_rows=None))
        resolved = resolve_moe_ep_config(config)
        for build in (Mxfp8KernelConfig.for_inference, Mxfp8KernelConfig.for_training_forward):
            cfg = build(resolved, launch_cluster_count=64)
            plan = prepare_kernel(resolved, cfg, torch.device("cuda:0"), architecture=(10, 3))
            assert plan.kernel.batch_invariant


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_batch_invariant_forward_kernel_selection():
    from cudnn import MoeEp, MoeEpTuningConfig
    from cudnn.moe_ep._config import resolve_moe_ep_config
    from cudnn.moe_ep._megamoe_backend._capability import validate_config
    from cudnn.moe_ep._megamoe_backend.mxfp8._config import Mxfp8KernelConfig

    base = _moe_ep_config(**_forward_config())
    assert base.batch_invariant is False
    with pytest.raises(ValueError, match="batch_invariant"):
        replace(base, batch_invariant=1)
    exact = replace(base, batch_invariant=True, training_forward_tuning=MoeEpTuningConfig(epi_flag_batch=(4, 2)))
    with MoeEp(exact) as op:
        assert op.batch_invariant is True

    ordinary = resolve_moe_ep_config(base)
    resolved = resolve_moe_ep_config(exact)
    validate_config(resolved)
    compile_args = (torch.device("cuda:0"), (10, 7), ())
    for make_config in (Mxfp8KernelConfig.for_inference, Mxfp8KernelConfig.for_training_forward):
        cfg = make_config(resolved, launch_cluster_count=64)
        assert cfg.effective_config()["batch_invariant"] is True
        assert cfg.group_hint == cfg.launch_cluster_count
        assert cfg.compile_key(*compile_args) != replace(cfg, batch_invariant=False).compile_key(*compile_args)
    assert Mxfp8KernelConfig.for_training_backward(resolved, launch_cluster_count=64) == Mxfp8KernelConfig.for_training_backward(
        ordinary, launch_cluster_count=64
    )

    hint = replace(exact, inference_tuning=MoeEpTuningConfig(group_hint=64))
    assert Mxfp8KernelConfig.for_inference(resolve_moe_ep_config(hint), launch_cluster_count=64).group_hint == 64
    with pytest.raises(ValueError, match="batch_invariant requires group_hint"):
        Mxfp8KernelConfig.for_inference(resolve_moe_ep_config(hint), launch_cluster_count=32)


@pytest.mark.cpu_only_test
@pytest.mark.L0
@pytest.mark.parametrize(
    "overrides,field",
    [
        ({"combine_format": "mxfp8"}, "combine_format"),
        ({"token_padding_size": 256}, "token_padding_size"),
        ({"sf_padding_size": 256}, "sf_padding_size"),
        ({"max_tokens_per_rank": 129, "physical_recv_pool_rows": 256}, "physical_recv_pool_rows"),
    ],
)
def test_batch_invariant_rejects_incompatible_data_path(overrides, field):
    from cudnn.moe_ep._config import resolve_moe_ep_config
    from cudnn.moe_ep._megamoe_backend._capability import validate_config

    public = _moe_ep_config(**_forward_config(**overrides))
    validate_config(resolve_moe_ep_config(public))
    with pytest.raises((ValueError, NotImplementedError), match=field):
        validate_config(resolve_moe_ep_config(replace(public, batch_invariant=True)))


@pytest.mark.cpu_only_test
@pytest.mark.L0
@pytest.mark.parametrize("phase", ["inference_tuning", "training_forward_tuning"])
@pytest.mark.parametrize(
    "knob,value",
    [
        ("scheduling", "atomic"),
        ("mixed_cga", True),
        ("token_back_mode", "standalone_warps"),
        ("token_in_flag_batch", 2),
        ("fc2_bulk_store", "auto"),
        ("epi_flag_batch", (2, 2)),
    ],
)
def test_batch_invariant_rejects_incompatible_forward_tuning(phase, knob, value):
    from cudnn import MoeEpTuningConfig
    from cudnn.moe_ep._config import resolve_moe_ep_config
    from cudnn.moe_ep._megamoe_backend._capability import validate_config

    public = _moe_ep_config(**_forward_config(**{phase: MoeEpTuningConfig(**{knob: value})}))
    with pytest.raises(NotImplementedError, match=rf"{phase}\.{knob}"):
        validate_config(resolve_moe_ep_config(replace(public, batch_invariant=True)))


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_megamoe_capability_and_kernel_config_accept_ep_above_16():
    from cudnn import MoeEp
    from cudnn.moe_ep._megamoe_backend._capability import validate_config
    from cudnn.moe_ep._megamoe_backend.mxfp8._config import (
        Mxfp8KernelConfig,
    )

    with MoeEp(_moe_ep_config(**_forward_config())) as op:
        config = replace(
            op._execution_state.resolved_config,
            public_config=replace(
                op.config,
                model=replace(op.config.model, num_experts=32),
            ),
            topology=replace(
                op._execution_state.resolved_config.topology,
                experts_per_rank=1,
                ep_size=32,
                ep_rank=31,
                ep_global_ranks=tuple(range(32)),
            ),
        )

    validate_config(config)
    kernel_config = Mxfp8KernelConfig.for_inference(
        config,
        launch_cluster_count=16,
    )
    assert kernel_config.world_size == 32
    assert kernel_config.num_experts == 1
    assert config.topology.ep_rank == 31


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_megamoe_capability_bounds_tokens_by_routing_metadata():
    from cudnn import MoeEp
    from cudnn.moe_ep._megamoe_backend._capability import (
        _MAX_TOKENS_PER_RANK,
        validate_config,
    )
    from cudnn.moe_ep._megamoe_backend.cutedsl_src.communication.token_protocol import (
        TokenSrcMetadata,
    )

    # The capability bound mirrors the vendored record's 16-bit token field.
    assert _MAX_TOKENS_PER_RANK == TokenSrcMetadata.MAX_TOKENS

    with MoeEp(_moe_ep_config(**_forward_config())) as op:
        resolved = op._execution_state.resolved_config

    def with_max_tokens(max_tokens_per_rank):
        public = resolved.public_config
        parallel = replace(public.parallel, max_tokens_per_rank=max_tokens_per_rank)
        return replace(resolved, public_config=replace(public, parallel=parallel))

    validate_config(with_max_tokens(_MAX_TOKENS_PER_RANK))
    with pytest.raises(NotImplementedError, match=f"max_tokens_per_rank must be <= {_MAX_TOKENS_PER_RANK}"):
        validate_config(with_max_tokens(_MAX_TOKENS_PER_RANK + 1))


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_megamoe_capability_bounds_ep_size_by_routing_metadata():
    from cudnn import MoeEp
    from cudnn.moe_ep._megamoe_backend._capability import (
        _MAX_EP_SIZE,
        validate_config,
    )
    from cudnn.moe_ep._megamoe_backend.cutedsl_src.communication.token_protocol import (
        TokenSrcMetadata,
    )

    # The capability bound mirrors the vendored record's 8-bit rank field.
    assert _MAX_EP_SIZE == TokenSrcMetadata.MAX_RANKS

    with MoeEp(_moe_ep_config(**_forward_config())) as op:
        resolved = op._execution_state.resolved_config

    def with_ep_size(ep_size):
        return replace(
            resolved,
            public_config=replace(
                resolved.public_config,
                model=replace(resolved.public_config.model, num_experts=ep_size),
            ),
            topology=replace(
                resolved.topology,
                experts_per_rank=1,
                ep_size=ep_size,
                ep_rank=ep_size - 1,
                ep_global_ranks=tuple(range(ep_size)),
            ),
        )

    validate_config(with_ep_size(_MAX_EP_SIZE))
    with pytest.raises(NotImplementedError, match=f"expert-parallel size must be <= {_MAX_EP_SIZE}"):
        validate_config(with_ep_size(_MAX_EP_SIZE + 1))


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_megamoe_capability_bounds_fc2_bulk_store():
    from cudnn import MoeEp, MoeEpTuningConfig
    from cudnn.moe_ep._megamoe_backend._capability import validate_config
    from cudnn.moe_ep._megamoe_backend.mxfp8._config import Mxfp8KernelConfig

    # The bulk-store hidden multiple is the FC2 CTA tile N of the vendored kernel.
    assert Mxfp8KernelConfig.__dataclass_fields__["mma_tiler_mnk"].default[1] == 256

    with MoeEp(_moe_ep_config(**_forward_config())) as op:
        base = op._execution_state.resolved_config

    def resolved(*, phase="training_forward_tuning", hidden_size=256, combine_format="bf16", **tuning):
        public = _moe_ep_config(
            **_forward_config(hidden_size=hidden_size, combine_format=combine_format),
            **{phase: MoeEpTuningConfig(**tuning)},
        )
        return replace(base, public_config=public)

    for phase in ("inference_tuning", "training_forward_tuning"):
        validate_config(resolved(phase=phase, fc2_bulk_store="auto"))
        with pytest.raises(NotImplementedError, match=f"{phase}.fc2_bulk_store requires hidden_size divisible by 256"):
            validate_config(resolved(phase=phase, hidden_size=128, fc2_bulk_store="auto"))

    # Stage limits follow the store path: peer UBLKs under epi_warps, TMA under dispatch.
    allowed = {
        ("epi_warps", "bf16"): (1, 2, 4),
        ("epi_warps", "mxfp8"): (1, 2),
        ("standalone_warps", "bf16"): (1, 2, 4, 8),
        ("reuse_dispatch_warps", "mxfp8"): (1, 2, 4, 8),
    }
    for (token_back_mode, combine_format), stages in allowed.items():
        for stage in (1, 2, 4, 8):
            config = resolved(combine_format=combine_format, token_back_mode=token_back_mode, fc2_bulk_store=stage)
            if stage in stages:
                validate_config(config)
            else:
                with pytest.raises(NotImplementedError, match=f"exceeds the {stages[-1]}-stage limit"):
                    validate_config(config)


@pytest.mark.cpu_only_test
@pytest.mark.L0
@pytest.mark.parametrize(
    ("capability", "name", "cute_dsl_arch", "supports_inference", "supports_forward_schedule_options", "bulk_store_requires_quantized_combine"),
    [
        ((10, 0), "Blackwell SM100", "sm_100a", False, False, True),
        ((10, 7), "Rubin SM107", "sm_107a", True, True, False),
    ],
)
def test_megamoe_architecture_table(
    capability, name, cute_dsl_arch, supports_inference, supports_forward_schedule_options, bulk_store_requires_quantized_combine
):
    from cudnn.moe_ep._megamoe_backend.mxfp8._arch import architecture_for

    architecture = architecture_for(capability)

    assert architecture.name == name
    assert architecture.cute_dsl_arch == cute_dsl_arch
    assert architecture.supports_inference is supports_inference
    assert architecture.supports_forward_schedule_options is supports_forward_schedule_options
    assert architecture.forward_bulk_store_requires_quantized_combine is bulk_store_requires_quantized_combine


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_megamoe_architecture_declines_unsupported_forward_tuning_on_blackwell():
    from cudnn import MoeEpTuningConfig
    from cudnn.moe_ep._megamoe_backend.mxfp8._arch import BLACKWELL_SM100, RUBIN_SM107

    name = "training_forward_tuning"
    for tuning, combine_format in (
        (MoeEpTuningConfig(), "bf16"),
        (MoeEpTuningConfig(scheduling="static"), "bf16"),
        (MoeEpTuningConfig(scheduling="atomic"), "bf16"),
        (MoeEpTuningConfig(scheduling="phase_interleave"), "bf16"),
        (MoeEpTuningConfig(scheduling="phase_interleave"), "mxfp8"),
        (MoeEpTuningConfig(fc2_bulk_store="auto"), "mxfp8"),
        (MoeEpTuningConfig(fc2_bulk_store=2), "mxfp8"),
    ):
        BLACKWELL_SM100.validate_forward_tuning(name, tuning, combine_format)
    with pytest.raises(
        NotImplementedError,
        match=r"training_forward_tuning.scheduling='phase_interleave' requires token_back_mode='epi_warps' on Blackwell SM100",
    ):
        BLACKWELL_SM100.validate_forward_tuning(
            name,
            MoeEpTuningConfig(scheduling="phase_interleave", token_back_mode="standalone_warps"),
            "bf16",
        )
    with pytest.raises(NotImplementedError, match=r"training_forward_tuning.mixed_cga=True is not supported on Blackwell SM100"):
        BLACKWELL_SM100.validate_forward_tuning(name, MoeEpTuningConfig(mixed_cga=True), "bf16")
    # The Blackwell forward kernel stages FC2 bulk stores only for an MXFP8 combine.
    for fc2_bulk_store in ("auto", 1):
        with pytest.raises(NotImplementedError, match=r"training_forward_tuning.fc2_bulk_store requires combine_format='mxfp8' on Blackwell SM100"):
            BLACKWELL_SM100.validate_forward_tuning(name, MoeEpTuningConfig(fc2_bulk_store=fc2_bulk_store), "bf16")

    for tuning in (
        MoeEpTuningConfig(scheduling="phase_interleave"),
        MoeEpTuningConfig(mixed_cga=True),
        MoeEpTuningConfig(fc2_bulk_store="auto"),
    ):
        RUBIN_SM107.validate_forward_tuning(name, tuning, "bf16")


@pytest.mark.cpu_only_test
@pytest.mark.L0
@pytest.mark.parametrize("capability", [(9, 0), (12, 0)])
def test_megamoe_architecture_declines_unsupported_devices(capability):
    from cudnn.moe_ep._megamoe_backend.mxfp8._arch import architecture_for

    with pytest.raises(
        NotImplementedError,
        match=r"Blackwell SM100 \(compute capability 10\.0\) or Blackwell SM103 \(compute capability 10\.3\) or Rubin SM107",
    ):
        architecture_for(capability)


@pytest.mark.cpu_only_test
@pytest.mark.L0
@pytest.mark.parametrize("capability", [(10, 0), (10, 3), (10, 7), (9, 0), (12, 0)])
def test_batch_invariant_device_admission(capability):
    from cudnn.moe_ep._megamoe_backend.mxfp8._arch import architecture_for, inference_architecture_for

    if capability not in ((10, 0), (10, 3), (10, 7)):
        with pytest.raises(NotImplementedError, match="compute capability"):
            inference_architecture_for(capability, batch_invariant=True)
        return

    training = architecture_for(capability, batch_invariant=True)
    assert training.compute_capability == capability
    assert training.supports_inference
    assert inference_architecture_for(capability, batch_invariant=True) == training
    if capability != (10, 7):
        with pytest.raises(NotImplementedError, match="Blackwell|10.3"):
            inference_architecture_for(capability)


@pytest.mark.cpu_only_test
@pytest.mark.L0
@pytest.mark.parametrize(
    ("capability", "forward_class", "backward_class"),
    [
        ((10, 0), "Sm100MegaMoEMxfp8GluKernel", "Sm100MegaMoEMxfp8DgluKernel"),
        ((10, 3), "Sm100MegaMoEMxfp8GluKernel", "Sm100MegaMoEMxfp8DgluKernel"),
        ((10, 7), "Sm107MegaMoEMxfp8GluKernel", "Sm107MegaMoEMxfp8DgluKernel"),
    ],
)
def test_megamoe_architecture_selects_vendored_kernels(capability, forward_class, backward_class):
    from cudnn.moe_ep._megamoe_backend.mxfp8._arch import architecture_for
    from cudnn.moe_ep._megamoe_backend.mxfp8._cutedsl import (
        require_megamoe_cutedsl,
    )

    try:
        require_megamoe_cutedsl()
    except RuntimeError as error:
        pytest.skip(str(error))
    architecture = architecture_for(capability)

    assert architecture.forward_kernel_class().__name__ == forward_class
    assert architecture.backward_kernel_class().__name__ == backward_class


@pytest.mark.L0
def test_inference_call_declines_on_blackwell_device():
    from cudnn import MoeEp

    if not torch.cuda.is_available() or torch.cuda.get_device_capability(0) != (10, 0):
        pytest.skip("requires a Blackwell SM100 device")
    args = make_forward_inputs(torch.device("cuda", 0))

    with MoeEp(_moe_ep_config(**_forward_config())) as op:
        with pytest.raises(NotImplementedError, match="inference is not supported on Blackwell SM100"):
            op(*args)


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_megamoe_inference_declines_blackwell(monkeypatch):
    from cudnn.moe_ep._megamoe_backend import _capability

    device = torch.device("cuda", 0)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: (10, 0))
    with pytest.raises(NotImplementedError, match="inference is not supported on Blackwell SM100"):
        _capability._validate_inference_device(device)

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: (10, 7))
    _capability._validate_inference_device(device)


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_ep32_peer_mapping_selects_version_compatible_payload():
    import cutlass
    from cutlass._mlir import ir
    from packaging.version import Version

    from cudnn.moe_ep._megamoe_backend._comm import PeerMapping
    from cudnn.moe_ep._megamoe_backend.cutedsl_src.communication.nvlink_domain.symmetric_buffer import (
        SymmetricBufferDevice,
    )

    offsets = tuple(index * 4096 for index in range(32))
    mapping = PeerMapping(
        base_address=0x1000,
        offsets=offsets,
        rank=0,
    )
    host = mapping.to_sym_buffer_host()
    with ir.Context():
        device_type = SymmetricBufferDevice(
            None,
            host.max_ranks,
        ).__get_mlir_types__()[0]
        device_type_text = str(device_type)

    assert host.offsets == offsets
    assert int(host.max_ranks) == 32
    dsl_release = Version(Version(cutlass.__version__).base_version)
    grid_constant_width_is_free = dsl_release < Version("4.0.0") or dsl_release >= Version("4.7.0")
    expected_type = "!llvm.ptr" if grid_constant_width_is_free else "vector<32xi64>"
    assert device_type_text == expected_type


@pytest.fixture
def runtime_module():
    from cudnn.moe_ep._megamoe_backend import _runtime

    with _runtime._PROCESS_RUNTIME_REGISTRY.lock:
        _runtime._PROCESS_RUNTIME_REGISTRY.active = None
    yield _runtime
    with _runtime._PROCESS_RUNTIME_REGISTRY.lock:
        _runtime._PROCESS_RUNTIME_REGISTRY.active = None


class _FakeRuntimeProvider:
    def __init__(self, runtime_module, state=None):
        self._runtime_module = runtime_module
        self._state = state or runtime_module.RuntimeInitState.NOT_INITIALIZED
        self._world = None
        self.initialize_count = 0
        self.finalize_count = 0

    def initialization_state(self):
        return self._state

    def initialize(self, device, world):
        del device
        self.initialize_count += 1
        self._world = world
        self._state = self._runtime_module.RuntimeInitState.INITIALIZED

    def rank(self):
        return self._world.rank

    def world_size(self):
        return self._world.size

    def device(self):
        return torch.device("cuda", 0)

    def finalize(self):
        self.finalize_count += 1
        self._state = self._runtime_module.RuntimeInitState.NOT_INITIALIZED


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_runtime_manager_shares_only_identical_subgroup(runtime_module):
    world = runtime_module.RuntimeWorld(
        rank=1,
        size=2,
        group=object(),
        global_ranks=(1, 3),
    )
    provider = _FakeRuntimeProvider(runtime_module)
    manager = runtime_module.RuntimeManager(
        provider_factory=lambda: provider,
        world_resolver=lambda config: world,
    )

    first = manager.acquire(object(), torch.device("cuda", 0))
    second = manager.acquire(object(), torch.device("cuda", 0))
    assert manager.ref_count == 2
    assert second.global_ranks == (1, 3)

    second.close()
    assert manager.ref_count == 1
    first.close()
    assert manager.ref_count == 0
    assert provider.finalize_count == 1


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_runtime_manager_keep_alive_reuses_until_explicit_shutdown(runtime_module):
    world = runtime_module.RuntimeWorld(
        rank=0,
        size=2,
        group=object(),
        global_ranks=(0, 1),
    )
    provider = _FakeRuntimeProvider(runtime_module)
    manager = runtime_module.RuntimeManager(
        provider_factory=lambda: provider,
        world_resolver=lambda config: world,
        keep_alive=True,
    )

    first = manager.acquire(object(), torch.device("cuda", 0))
    first.close()
    assert manager.ref_count == 0
    assert provider.initialize_count == 1
    assert provider.finalize_count == 0

    second = manager.acquire(object(), torch.device("cuda", 0))
    assert manager.ref_count == 1
    assert provider.initialize_count == 1
    second.close()

    manager.shutdown()
    assert manager.ref_count == 0
    assert provider.finalize_count == 1


@pytest.mark.cpu_only_test
@pytest.mark.L0
@pytest.mark.parametrize("after_cleanup", [False, True])
def test_runtime_manager_failed_shutdown_blocks_process_reuse(runtime_module, monkeypatch, after_cleanup):
    device = torch.device("cuda", 0)
    world = runtime_module.RuntimeWorld(rank=0, size=2, group=object(), global_ranks=(0, 1))
    provider = _FakeRuntimeProvider(runtime_module)
    manager = runtime_module.RuntimeManager(provider_factory=lambda: provider, world_resolver=lambda _: world, keep_alive=True)
    manager.acquire(object(), device).close()
    failure = RuntimeError("injected finalize failure")
    finalize = provider.finalize
    calls = []

    def fail_shutdown():
        calls.append(True)
        if after_cleanup:
            finalize()
        raise failure

    monkeypatch.setattr(provider, "finalize", fail_shutdown)
    with pytest.raises(RuntimeError) as error:
        manager.shutdown()
    assert error.value is failure

    other = runtime_module.RuntimeManager(provider_factory=lambda: provider, world_resolver=lambda _: world)
    for caller in (manager, other):
        with pytest.raises(RuntimeError, match="shutdown"):
            caller.acquire(object(), device)
        with pytest.raises(RuntimeError, match="shutdown"):
            caller.shutdown()
        with pytest.raises(RuntimeError, match="does not have retryable cleanup"):
            caller.retry_cleanup()
    assert manager.ref_count == 0
    assert provider.initialize_count == 1
    assert len(calls) == 1


@pytest.mark.cpu_only_test
@pytest.mark.L0
@pytest.mark.parametrize("external", [False, True])
def test_runtime_manager_shutdown_preserves_ownership_and_allows_clean_rebind(runtime_module, monkeypatch, external):
    device = torch.device("cuda", 0)
    world = runtime_module.RuntimeWorld(rank=0, size=2, group=object(), global_ranks=(0, 1))
    provider = _FakeRuntimeProvider(runtime_module)
    if external:
        provider._state = runtime_module.RuntimeInitState.INITIALIZED
        provider._world = world
        monkeypatch.setattr(runtime_module, "_spans_default_distributed_world", lambda _: True)
    manager = runtime_module.RuntimeManager(provider_factory=lambda: provider, world_resolver=lambda _: world, keep_alive=True)
    for _ in range(2):
        handle = manager.acquire(object(), device)
        with pytest.raises(RuntimeError, match="handles remain active"):
            manager.shutdown()
        manager.acquire(object(), device).close()
        handle.close()
        manager.shutdown()
        manager.shutdown()
    assert provider.initialize_count == provider.finalize_count == (0 if external else 2)


@pytest.mark.cpu_only_test
@pytest.mark.L0
@pytest.mark.parametrize("via_shutdown", [False, True])
def test_runtime_manager_initialization_rollback_remains_retryable(runtime_module, monkeypatch, via_shutdown):
    device = torch.device("cuda", 0)
    world = runtime_module.RuntimeWorld(rank=0, size=2, group=object(), global_ranks=(0, 1))
    provider = _FakeRuntimeProvider(runtime_module)
    manager = runtime_module.RuntimeManager(provider_factory=lambda: provider, world_resolver=lambda _: world, keep_alive=True)

    def fail():
        raise RuntimeError("injected error")

    with monkeypatch.context() as patch:
        patch.setattr(provider, "rank", fail)
        patch.setattr(provider, "finalize", fail)
        with pytest.raises(RuntimeError, match="cleanup requires retry"):
            manager.acquire(object(), device)
        with pytest.raises(RuntimeError, match="requires cleanup"):
            manager.acquire(object(), device)
        with pytest.raises(RuntimeError, match="injected error"):
            (manager.shutdown if via_shutdown else manager.retry_cleanup)()
    manager.retry_cleanup()
    manager.acquire(object(), device).close()
    manager.shutdown()
    assert provider.initialize_count == provider.finalize_count == 2


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_runtime_manager_rejects_different_same_geometry_subgroup(
    runtime_module,
):
    first_world = runtime_module.RuntimeWorld(
        rank=0,
        size=2,
        group=object(),
        global_ranks=(0, 2),
    )
    second_world = runtime_module.RuntimeWorld(
        rank=0,
        size=2,
        group=object(),
        global_ranks=(0, 3),
    )
    provider = _FakeRuntimeProvider(runtime_module)
    first_manager = runtime_module.RuntimeManager(
        provider_factory=lambda: provider,
        world_resolver=lambda config: first_world,
    )
    second_manager = runtime_module.RuntimeManager(
        provider_factory=lambda: provider,
        world_resolver=lambda config: second_world,
    )

    handle = first_manager.acquire(object(), torch.device("cuda", 0))
    with pytest.raises(RuntimeError, match="different EP subgroup"):
        second_manager.acquire(object(), torch.device("cuda", 0))
    handle.close()


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_runtime_manager_rejects_unverifiable_external_subgroup(
    runtime_module,
    monkeypatch,
):
    world = runtime_module.RuntimeWorld(
        rank=0,
        size=2,
        group=object(),
        global_ranks=(1, 3),
    )
    provider = _FakeRuntimeProvider(
        runtime_module,
        runtime_module.RuntimeInitState.INITIALIZED,
    )
    provider._world = world
    manager = runtime_module.RuntimeManager(
        provider_factory=lambda: provider,
        world_resolver=lambda config: world,
    )
    monkeypatch.setattr(
        runtime_module,
        "_spans_default_distributed_world",
        lambda selected: False,
    )

    with pytest.raises(RuntimeError, match="cannot safely attach"):
        manager.acquire(object(), torch.device("cuda", 0))


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_nvshmem_uid_broadcast_uses_subgroup_root_global_rank(
    runtime_module,
    monkeypatch,
):
    class _FakeDevice:
        def __init__(self, index):
            self.index = index

        def set_current(self):
            return None

    cuda_module = ModuleType("cuda")
    cuda_core_module = ModuleType("cuda.core")
    cuda_experimental_module = ModuleType("cuda.core.experimental")
    cuda_experimental_module.Device = _FakeDevice
    cuda_core_module.experimental = cuda_experimental_module
    cuda_module.core = cuda_core_module
    monkeypatch.setitem(sys.modules, "cuda", cuda_module)
    monkeypatch.setitem(sys.modules, "cuda.core", cuda_core_module)
    monkeypatch.setitem(
        sys.modules,
        "cuda.core.experimental",
        cuda_experimental_module,
    )

    init_args = {}

    class _FakeUid:
        def __init__(self):
            self._data = np.arange(16, dtype=np.uint8)

    core = SimpleNamespace(
        get_unique_id=lambda empty: _FakeUid(),
        init=lambda **kwargs: init_args.update(kwargs),
    )
    monkeypatch.setattr(runtime_module, "_load_nvshmem_core", lambda: core)
    monkeypatch.setattr(torch.cuda, "set_device", lambda device: None)

    group = object()
    broadcast_args = {}
    monkeypatch.setattr(dist, "get_backend", lambda selected: "gloo")
    monkeypatch.setattr(
        dist,
        "get_global_rank",
        lambda selected, group_rank: (1, 3)[group_rank],
    )

    def _broadcast(tensor, *, src, group):
        broadcast_args.update(tensor=tensor, src=src, group=group)

    monkeypatch.setattr(dist, "broadcast", _broadcast)
    monkeypatch.setattr(dist, "barrier", lambda *, group: None)

    world = runtime_module.RuntimeWorld(
        rank=0,
        size=2,
        group=group,
        global_ranks=(1, 3),
    )
    runtime_module._DefaultNvshmemRuntimeProvider().initialize(
        torch.device("cuda", 0),
        world,
    )

    assert broadcast_args["src"] == 1
    assert broadcast_args["group"] is group
    assert broadcast_args["tensor"].device.type == "cpu"
    assert init_args["rank"] == 0
    assert init_args["nranks"] == 2


@pytest.mark.L0
@pytest.mark.cpu_only_test
@pytest.mark.parametrize(
    "version, cuda_major, expected_error",
    [
        ("4.8.1", 13, None),
        ("4.9.0", 13, None),
        ("4.9.0+cu13", 13, None),
        ("4.8.0", 13, "CuTe DSL"),
        ("4.9.0rc1", 13, "CuTe DSL"),
        ("4.9.1", 13, "CuTe DSL"),
        ("4.8.1", 12, "CUDA 13"),
        ("4.9.0", 12, "CUDA 13"),
    ],
)
def test_shared_forward_toolchain(monkeypatch, version, cuda_major, expected_error):
    from cutlass.base_dsl import version_info
    from cudnn.moe_ep._megamoe_backend.mxfp8 import _shared_forward

    monkeypatch.setattr(_shared_forward, "_public_cutedsl_version", lambda: version)
    monkeypatch.setattr(version_info, "CUDA_VERSION", SimpleNamespace(major=cuda_major))
    error = _shared_forward._shared_forward_toolchain_error()
    if expected_error is None:
        assert error is None
    else:
        assert expected_error in error


@pytest.mark.L0
@pytest.mark.cpu_only_test
def test_shared_forward_contract(monkeypatch):
    from cudnn import MoeEp, MoeEpTrainingForwardOutputs, MoeEpTuningConfig
    from cudnn.moe_ep._megamoe_backend.mxfp8 import _shared_forward
    from cudnn.moe_ep._validation import shared_activation_scale_spec
    from moe_ep.moe_ep_test_support import _training_config

    prepare = inspect.signature(MoeEp.prepare_training).parameters
    assert prepare["enable_shared_expert"].default is False
    call = inspect.signature(MoeEp.training_forward).parameters
    for name in ("shared_weights", "shared_activation_scale"):
        assert call[name].kind == inspect.Parameter.KEYWORD_ONLY
        assert call[name].default is None
    out = MoeEpTrainingForwardOutputs(fc1_preact=torch.empty(0))
    assert all(getattr(out, name) is None for name in ("shared_output", "shared_fc1_preact", "shared_fc1_a", "shared_fc1_sfa"))
    config = _training_config(ep_size=4, num_experts=8, hidden_size=1280, max_tokens_per_rank=129, physical_recv_pool_rows=640, combine_format="bf16")
    assert shared_activation_scale_spec(config) == ((256, 40), (40, 1), torch.float8_e8m0fnu, 16)
    device = torch.device("cuda:0")
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _: (10, 0))
    with pytest.raises(NotImplementedError, match="SM107"):
        _shared_forward.prepare_shared_forward(config, device)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _: (10, 7))
    public = replace(config.public_config, training_forward_tuning=MoeEpTuningConfig(scheduling="atomic"))
    with pytest.raises(ValueError, match="shared_expert_token_back_warps"):
        _shared_forward.prepare_shared_forward(replace(config, public_config=public), device)

    from cudnn.moe_ep.api import _training_prepare_signature

    monkeypatch.setattr(_shared_forward, "_public_cutedsl_version", lambda: None)
    for mode in (None, "off"):
        public = replace(config.public_config, training_forward_tuning=MoeEpTuningConfig(input_dedup_mode=mode))
        equivalent = replace(config, public_config=public)
        assert _training_prepare_signature(equivalent) == _training_prepare_signature(config)
        with pytest.raises(NotImplementedError, match="CuTe DSL"):
            _shared_forward.prepare_shared_forward(equivalent, device)
    explicit = replace(config.public_config, training_forward_tuning=MoeEpTuningConfig(shared_expert_token_back_warps=8))
    assert _training_prepare_signature(replace(config, public_config=explicit)) != _training_prepare_signature(config)


@pytest.mark.cpu_only_test
@pytest.mark.L0
@pytest.mark.parametrize("failed", [False, True])
def test_torch_symmetric_finalizer_skips_collective_close(monkeypatch, failed):
    from contextlib import nullcontext
    from unittest.mock import Mock

    from cudnn import MoeEp, MoeEpConfig, MoeEpModelConfig
    from cudnn.moe_ep._megamoe_backend.mxfp8._backend import Mxfp8Backend

    monkeypatch.setattr(torch.cuda, "device", nullcontext)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "synchronize", Mock())
    model = MoeEpModelConfig(num_experts=2, hidden_size=128, intermediate_size=128, top_k=1)
    op = MoeEp(MoeEpConfig.for_w4a8_training(model, max_tokens_per_rank=8, symmetric_backend="torch"))
    backend = Mxfp8Backend(op._execution_state.resolved_config, torch.device("cuda:0"))
    training = Mock()
    if failed:
        op._failed_training_backend = backend
        backend._failed_training_state = training
    else:
        op._execution_state = replace(op._execution_state, backend=backend)
        op._training_state = backend._training_state = training
    op.__del__()
    training.close.assert_called_once_with(from_finalizer=True)


@pytest.mark.cpu_only_test
@pytest.mark.L0
@pytest.mark.parametrize("published", [False, True])
def test_torch_symmetric_mapping_release(monkeypatch, published):
    from contextlib import nullcontext
    from unittest.mock import Mock

    from cudnn.moe_ep._megamoe_backend._comm import SymmetricSlab, TorchSymmetricMemoryProvider

    runtime = Mock(world_size=2, device=torch.device("cuda"))
    provider = TorchSymmetricMemoryProvider(runtime, preflight=nullcontext)
    provider.handle = handle = object()
    provider.published = published
    monkeypatch.setattr(provider, "allocate", lambda *args: torch.empty(1, dtype=torch.uint8))
    monkeypatch.setattr(torch.cuda, "device", nullcontext)
    monkeypatch.setattr(torch.cuda, "synchronize", Mock())
    monkeypatch.setattr(dist, "is_available", lambda: True)
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    barrier = Mock(side_effect=[RuntimeError("barrier failed"), None])
    monkeypatch.setattr(dist, "barrier", barrier)
    slab = SymmetricSlab(runtime, 1, provider=provider)
    slab.allocate_root()
    if not published:
        # A failed mapping exchange may leave a local zero in flight.
        slab.close()
        torch.cuda.synchronize.assert_called_once_with(runtime.device)
        barrier.assert_not_called()
        assert provider.handle is None
        return
    with pytest.raises(RuntimeError, match="barrier failed"):
        slab.close()
    assert not slab.closed and provider.handle is handle
    slab.close()
    assert barrier.call_count == 2 and provider.handle is None


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_torch_symmetric_rendezvous_failure_is_collective(monkeypatch):
    from contextlib import nullcontext
    from unittest.mock import Mock

    from cudnn.moe_ep._contracts import _TrainingCollectiveError
    from cudnn.moe_ep._megamoe_backend._comm import TorchSymmetricMemoryProvider

    symm = pytest.importorskip("torch.distributed._symmetric_memory")
    monkeypatch.setattr(symm, "get_backend", lambda device: None, raising=False)
    monkeypatch.setattr(symm, "empty", Mock(), raising=False)
    monkeypatch.setattr(symm, "rendezvous", Mock(side_effect=RuntimeError("rendezvous failed")), raising=False)
    provider = TorchSymmetricMemoryProvider(Mock(), preflight=nullcontext)
    with pytest.raises(_TrainingCollectiveError, match="rendezvous failed"):
        provider.allocate(1, torch.device("cuda"))


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_training_workspace_release_retry_keeps_other_runtime_lease(runtime_module):
    from cudnn.moe_ep._megamoe_backend.mxfp8._training_resources import _Mxfp8TrainingState
    from moe_ep.moe_ep_test_support import _training_config, _training_prepared_pair

    config = _training_config()
    state = _Mxfp8TrainingState(config, torch.device("cpu"), *_training_prepared_pair(config))
    world = runtime_module.RuntimeWorld(rank=0, size=2, group=object(), global_ranks=(0, 1))
    provider = _FakeRuntimeProvider(runtime_module)
    manager = runtime_module.RuntimeManager(provider_factory=lambda: provider, world_resolver=lambda _: world)
    other = manager.acquire(config, torch.device("cuda", 0))
    state._runtime = manager.acquire(config, torch.device("cuda", 0))
    calls = []

    def close_workspace():
        calls.append(manager.ref_count)
        if len(calls) == 1:
            raise RuntimeError("workspace release failed")

    state._workspace = SimpleNamespace(close=close_workspace)
    with pytest.raises(RuntimeError, match="workspace release failed"):
        state.close()
    assert manager.ref_count == 2 and not state._runtime.closed and state._workspace is not None
    state.close()
    state.close()
    assert calls == [2, 2] and manager.ref_count == 1 and not other.closed
    assert provider.finalize_count == 0
    other.close()
    assert manager.ref_count == 0 and provider.finalize_count == 1
