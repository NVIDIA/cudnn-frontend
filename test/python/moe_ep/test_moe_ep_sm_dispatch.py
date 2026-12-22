# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Manual Rubin dispatch selection and real producer/consumer contracts."""

from dataclasses import fields, replace

import pytest
import torch

from cudnn.moe_ep import MoeEpTuningConfig
from moe_ep.moe_ep_test_support import _training_config

SM = "sm_specialized"


@pytest.mark.L0
@pytest.mark.cpu_only_test
def test_sm_public_contract():
    from cudnn import MoeEpTuningConfig as exported
    from cudnn.moe_ep._megamoe_backend.mxfp8._arch import architecture_for

    assert exported is MoeEpTuningConfig
    assert [field.name for field in fields(exported)[-2:]] == ["dfc2_role_clusters", "shared_expert_token_back_warps"]
    assert exported().dfc2_role_clusters is None
    assert exported().dgrad_optimization == "baseline"
    with pytest.raises(ValueError, match="dfc2_role_clusters"):
        exported(dfc2_role_clusters=8)
    tuning = exported(dgrad_optimization=SM)
    for k in (False, True, 0, -1, 1.5):
        with pytest.raises(ValueError, match="dfc2_role_clusters"):
            replace(tuning, dfc2_role_clusters=k)
    for override in (dict(token_back_mode="standalone_warps"), dict(token_in_flag_batch=2), dict(epi_flag_batch=(4, 2))):
        with pytest.raises(ValueError):
            replace(tuning, **override)
    with pytest.raises(NotImplementedError, match="sm_specialized"):
        architecture_for((10, 0), batch_invariant=False).validate_backward_tuning(tuning)
    for phase in ("inference_tuning", "training_forward_tuning"):
        with pytest.raises(ValueError, match="dgrad_optimization"):
            _training_config(**{phase: tuning})


@pytest.mark.L0
@pytest.mark.cpu_only_test
@pytest.mark.parametrize("dedup", [None, "off", "rank"])
@pytest.mark.parametrize("drop", [False, True])
def test_sm_full_pool(dedup, drop):
    tuning = MoeEpTuningConfig(dgrad_optimization=SM, input_dedup_mode=dedup)
    args = dict(training_backward_tuning=tuning, drop_on_overflow=drop)
    with pytest.raises(ValueError, match="sm_specialized.*256.*128"):
        _training_config(**args, physical_recv_pool_rows=128)
    for pool in (None, 256, 384):
        resolved = _training_config(**args, physical_recv_pool_rows=pool)
        assert resolved.receive_capacity.physical_recv_pool_rows == (pool or 256)


@pytest.mark.L0
@pytest.mark.cpu_only_test
def test_sm_role_limits_and_signature():
    from cudnn.moe_ep._megamoe_backend.mxfp8._config import Mxfp8KernelConfig

    def config(n, k=None, hint=None):
        tuning = MoeEpTuningConfig(dgrad_optimization=SM, dfc2_role_clusters=k, group_hint=hint)
        resolved = _training_config(training_backward_tuning=tuning, physical_recv_pool_rows=None)
        return Mxfp8KernelConfig.for_training_backward(resolved, launch_cluster_count=n)

    for n in (2, 3, 16, 64, 92, 106):
        assert config(n).dfc2_role_clusters == n // 2
        for k in ((n + 2) // 3, n - 1):
            assert config(n, k).dfc2_role_clusters == k
    assert config(64, hint=64) == config(64)
    assert config(16, 6).tuning_signature() != config(16).tuning_signature()
    for args in ((1,), (16, 5), (16, 16), (16, None, 64)):
        with pytest.raises(ValueError):
            config(*args)


@pytest.mark.L0
@pytest.mark.cpu_only_test
@pytest.mark.parametrize("dedup,k", [("off", None), ("rank", 6)])
@pytest.mark.parametrize("fmt", ["bf16", "mxfp8"])
def test_sm_producer_contract(monkeypatch, dedup, k, fmt):
    from cudnn.moe_ep._megamoe_backend.mxfp8._cutedsl import require_megamoe_cutedsl

    try:
        require_megamoe_cutedsl()
    except RuntimeError as error:
        pytest.skip(str(error))
    from cutlass.base_dsl import Arch
    from cutlass.cutlass_dsl import CuTeDSL
    from cudnn.moe_ep._megamoe_backend.mxfp8 import _backward_compile as bwd
    from cudnn.moe_ep._megamoe_backend.mxfp8 import _combine_wgrad_compile as fused
    from cudnn.moe_ep._megamoe_backend.mxfp8 import _standalone_combine as standalone

    monkeypatch.setattr(CuTeDSL._get_dsl(), "get_arch_enum", lambda: Arch.from_string("sm_107a"))
    monkeypatch.setattr(fused, "_prepare_environment", lambda *args, **kwargs: ((10, 7), 4))
    tuning = MoeEpTuningConfig(dgrad_optimization=SM, input_dedup_mode=dedup, dfc2_role_clusters=k)
    resolved = _training_config(
        hidden_size=1024, intermediate_size=512, physical_recv_pool_rows=None, training_backward_tuning=tuning, drop_on_overflow=False, combine_format=fmt
    )
    config = bwd.Mxfp8KernelConfig.for_training_backward(resolved, launch_cluster_count=16)
    producer = bwd.prepare_backward_kernel(resolved, config, torch.device("cuda", 0), architecture=(10, 7))
    kernel = producer.kernel
    assert kernel.sm_specialized_dispatch and kernel.sm_dfc2_role_clusters == (k or 8)
    assert kernel.token_comm.dispatch_pull_every_route == (dedup == "off")
    monkeypatch.setattr(standalone, "_CACHE", {})
    monkeypatch.setattr(standalone._Launch, "compile", lambda *args: (None, None))
    ordinary = standalone.prepare_standalone(producer)
    combined = fused.prepare_combine_wgrad(producer)
    assert ordinary.landing_bytes == combined.landing_bytes
    assert ordinary.abi()["offsets"] == combined.abi()["producer_offsets"]
    monkeypatch.setattr(kernel, "sm_specialized_dispatch", False)
    with pytest.raises(RuntimeError, match="sm_specialized"):
        bwd._validate_resolved_dgrad_profile(config, kernel, bwd.architecture_for((10, 7), batch_invariant=False))


@pytest.mark.L0
@pytest.mark.cpu_only_test
@pytest.mark.parametrize("baseline", [False, True])
def test_sm_autotune_rejects_request_before_preparing(monkeypatch, baseline):
    from contextlib import nullcontext
    from types import SimpleNamespace

    from cudnn import MoeEp
    from cudnn.moe_ep import _backend

    tuning = MoeEpTuningConfig(dgrad_optimization=SM)
    ordinary = MoeEpTuningConfig()
    initial = tuning if baseline else ordinary
    public = _training_config(physical_recv_pool_rows=None, training_backward_tuning=initial).public_config
    monkeypatch.setattr(_backend, "validate_training_device", lambda *args: None)
    monkeypatch.setattr(_backend, "training_collective_device", lambda *args: nullcontext())
    value = SimpleNamespace(device=torch.device("cuda", 0))
    with MoeEp(public) as op:
        original = op._execution_state
        with pytest.raises(NotImplementedError, match="manual tuning"):
            op.autotune_training_backward(
                value,
                value,
                None,
                None,
                forward_weights=object(),
                backward_weights=object(),
                candidates=[ordinary if baseline else tuning],
                warmup_iters=0,
                timed_iters=1,
            )
        assert op._execution_state is original and op.training_backward_tuning == initial
        assert op._training_state is None


@pytest.mark.L0
@pytest.mark.cpu_only_test
def test_sm_rank_capacity_guard_and_signature():
    from cudnn.moe_ep._megamoe_backend._capability import validate_training_config
    from cudnn.moe_ep.api import _training_prepare_signature

    def resolve(mode, k=None):
        tuning = MoeEpTuningConfig(dgrad_optimization=SM, input_dedup_mode=mode, dfc2_role_clusters=k)
        return _training_config(
            physical_recv_pool_rows=None,
            max_tokens_per_rank=65536,
            top_k=32,
            num_experts=64,
            ep_size=2,
            ep_global_ranks=(0, 1),
            training_backward_tuning=tuning,
        )

    off = resolve("off")
    assert off.receive_capacity.training_required_padded_rows >= 2**22
    validate_training_config(off)
    with pytest.raises(NotImplementedError, match="rank input deduplication"):
        validate_training_config(resolve("rank"))
    assert _training_prepare_signature(off) == _training_prepare_signature(resolve(None))
    assert _training_prepare_signature(off) != _training_prepare_signature(resolve("off", 6))
