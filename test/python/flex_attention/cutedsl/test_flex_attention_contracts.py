# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from pathlib import Path
import re

import pytest
import torch
from cutlass import Boolean

import cudnn
import cudnn.flex_attention as flex_attention
import cudnn.flex_attention.api as flex_attention_api
from cudnn.api_base import APIBase
from cudnn.flex_attention._compat import sm90_utils
from cudnn.flex_attention.autograd import FlexAttnFunc
from cudnn.flex_attention.execution import FlexAttentionBwd, FlexAttentionFwd
from cudnn.flex_attention.kernels.sm90.bwd.backward_config import resolve_sm90_bwd_consumer_config
from cudnn.flex_attention.kernels.sm100.bwd.backward_config import resolve_sm100_bwd_consumer_config
from cudnn.flex_attention.plan.mask_plan import (
    ArbitraryPlanRuntimeBinding,
    MaskPlan,
    resolve_arbitrary_bwd_pack_gqa,
    validate_arbitrary_plan_runtime_binding,
)
from cudnn.flex_attention.plan.topology import _consumer_plan_signature
from cudnn.flex_attention.plan.validation import is_supported_head_dims, validate_call_options
from cudnn.flex_attention.runtime.arch import SUPPORTED_ARCHES
from cudnn.flex_attention.runtime.dsl_utils import _cute_dsl_bulk_copy_self_elects

pytestmark = [pytest.mark.L0, pytest.mark.cpu_only_test]


@pytest.mark.parametrize(
    ("version", "expected"),
    (
        ((4, 5, 2), False),
        ((4, 6, 0), True),
        ((4, 6, 1), True),
        ((4, 6, 2), False),
        ((4, 6, 3), False),
        ((4, 7, 0), False),
    ),
)
def test_bulk_copy_internal_election_version_window(version, expected):
    assert _cute_dsl_bulk_copy_self_elects(version) is expected


def test_public_exports_are_lazy_top_level_aliases():
    assert cudnn.flex_attention is flex_attention
    for name in (
        "FlexAttentionBwd",
        "FlexAttentionFwd",
        "create_mask_plan",
        "flex_attn_func",
    ):
        assert getattr(cudnn, name) is getattr(flex_attention, name)
        assert getattr(flex_attention, name) is getattr(flex_attention_api, name)
    assert flex_attention.MaskPlan is flex_attention_api.MaskPlan
    assert not hasattr(cudnn, "MaskPlan")
    assert issubclass(FlexAttentionFwd, APIBase)
    assert issubclass(FlexAttentionBwd, APIBase)
    for internal_name in ("flex_attention_forward", "flex_attention_backward"):
        assert not hasattr(cudnn, internal_name)
        assert not hasattr(flex_attention, internal_name)
        assert not hasattr(flex_attention_api, internal_name)


def test_kernel_sources_have_no_quack_imports():
    package_root = Path(flex_attention.__file__).resolve().parent
    sources = "\n".join(path.read_text(encoding="utf-8") for path in package_root.rglob("*.py"))
    assert re.search(r"^\s*(?:from|import)\s+quack\b", sources, flags=re.MULTILINE) is None
    assert "quack." not in sources


def test_supported_arch_and_head_dimension_contracts():
    assert SUPPORTED_ARCHES == (90, 100, 103)
    for dims in ((8, 8), (64, 128), (128, 8), (192, 128), (256, 256)):
        assert is_supported_head_dims(*dims)
    for dims in ((7, 8), (136, 128), (192, 192), (256, 128)):
        assert not is_supported_head_dims(*dims)


def test_sm90_gemm_zero_init_is_runtime_boolean():
    assert sm90_utils.gemm.__annotations__["zero_init"] is Boolean


def test_call_option_validation():
    validate_call_options(softmax_scale=None, deterministic=False, return_lse=False)
    validate_call_options(softmax_scale=0.125, deterministic=True, return_lse=True)
    with pytest.raises(ValueError, match="softmax_scale"):
        validate_call_options(softmax_scale=float("nan"), deterministic=False, return_lse=False)
    with pytest.raises(TypeError, match="deterministic"):
        validate_call_options(softmax_scale=None, deterministic=1, return_lse=False)


def test_mask_plan_mode_is_inferred_from_cumulative_sequence_lengths():
    plan = object.__new__(MaskPlan)
    plan._cu_seqlens_q = None
    plan._cu_seqlens_k = None
    assert not plan._is_varlen

    prefix = object()
    plan._cu_seqlens_q = prefix
    plan._cu_seqlens_k = prefix
    assert plan._is_varlen

    plan._cu_seqlens_k = None
    with pytest.raises(RuntimeError, match="both cu_seqlens_q and cu_seqlens_k"):
        _ = plan._is_varlen


@pytest.mark.parametrize("mutated_name", ("cu_seqlens_q", "cu_seqlens_k"))
def test_arbitrary_plan_runtime_binding_rejects_in_place_prefix_mutation(mutated_name):
    prefixes = {
        "cu_seqlens_q": torch.tensor((0, 96, 160), dtype=torch.int32),
        "cu_seqlens_k": torch.tensor((0, 80, 128), dtype=torch.int32),
    }
    runtime_args = {
        "is_varlen": True,
        "batch_size": 2,
        "seqlen_q": None,
        "seqlen_k": None,
        "total_q": 160,
        "total_k": 128,
        "max_seqlen_q": 96,
        "max_seqlen_k": 80,
        **prefixes,
    }
    binding = ArbitraryPlanRuntimeBinding.capture(**runtime_args)

    prefixes[mutated_name].add_(1)

    with pytest.raises(ValueError, match=rf"{mutated_name} was modified in-place"):
        validate_arbitrary_plan_runtime_binding(binding, context="Flex Attention plan", **runtime_args)


def test_functional_return_contract(monkeypatch):
    plan = object.__new__(MaskPlan)
    runtime_calls = []
    apply_calls = []

    def validate_runtime(self, q, k, v):
        runtime_calls.append((self, q, k, v))

    def apply(*args):
        apply_calls.append(args)
        return "out", "lse", "max_logit"

    monkeypatch.setattr(MaskPlan, "_validate_runtime", validate_runtime)
    monkeypatch.setattr(FlexAttnFunc, "apply", staticmethod(apply))
    q, k, v = object(), object(), object()
    assert flex_attention.flex_attn_func(q, k, v, mask_plan=plan) == "out"
    assert flex_attention.flex_attn_func(q, k, v, mask_plan=plan, return_lse=True) == ("out", "lse")
    assert flex_attention.flex_attn_func(q, k, v, mask_plan=plan, return_max_logit=True) == ("out", "max_logit")
    assert flex_attention.flex_attn_func(q, k, v, mask_plan=plan, return_lse=True, return_max_logit=True) == ("out", "lse", "max_logit")
    assert runtime_calls == [(plan, q, k, v)] * 4
    assert [call[-2:] for call in apply_calls] == [(False, False), (True, False), (False, True), (True, True)]


def test_allocating_wrappers_stay_internal():
    from cudnn.flex_attention import execution

    assert callable(execution._flex_attention_forward)
    assert callable(execution._flex_attention_backward)
    assert "_flex_attention_forward" not in execution.__all__
    assert "_flex_attention_backward" not in execution.__all__


@pytest.mark.parametrize("value", [1, None, "yes"])
def test_max_logit_option_requires_bool(value):
    with pytest.raises(TypeError, match="return_max_logit"):
        validate_call_options(softmax_scale=None, deterministic=False, return_lse=False, return_max_logit=value)


def test_max_logit_requires_nonnegative_scale():
    with pytest.raises(ValueError, match="non-negative"):
        validate_call_options(softmax_scale=-1.0, deterministic=False, return_lse=False, return_max_logit=True)
    validate_call_options(softmax_scale=-1.0, deterministic=False, return_lse=False)
    validate_call_options(softmax_scale=0.0, deterministic=False, return_lse=False, return_max_logit=True)


def test_resolve_arbitrary_bwd_pack_gqa_contracts():
    # MHA never folds regardless of explicit pack_gqa.
    for requested in (None, False, True):
        assert resolve_arbitrary_bwd_pack_gqa(requested_pack_gqa=requested, num_q_heads=8, num_kv_heads=8, hmask=1, tile_m=128) == (False, 1)

    # G <= 4 auto-enables when Hmask == 1 and G divides tile_m.
    for num_q_heads, num_kv_heads, group in ((8, 4, 2), (32, 8, 4)):
        assert resolve_arbitrary_bwd_pack_gqa(requested_pack_gqa=None, num_q_heads=num_q_heads, num_kv_heads=num_kv_heads, hmask=1, tile_m=128) == (
            True,
            group,
        )
        assert resolve_arbitrary_bwd_pack_gqa(requested_pack_gqa=False, num_q_heads=num_q_heads, num_kv_heads=num_kv_heads, hmask=1, tile_m=128) == (
            False,
            group,
        )
        assert resolve_arbitrary_bwd_pack_gqa(requested_pack_gqa=True, num_q_heads=num_q_heads, num_kv_heads=num_kv_heads, hmask=1, tile_m=128) == (
            True,
            group,
        )

    # G >= 8 defaults to False in auto mode to avoid long-loop tail imbalance,
    # while explicit pack_gqa=True still enables any power-of-two G dividing tile_m.
    assert resolve_arbitrary_bwd_pack_gqa(requested_pack_gqa=None, num_q_heads=32, num_kv_heads=4, hmask=1, tile_m=128) == (False, 8)
    assert resolve_arbitrary_bwd_pack_gqa(requested_pack_gqa=True, num_q_heads=32, num_kv_heads=4, hmask=1, tile_m=128) == (True, 8)
    assert resolve_arbitrary_bwd_pack_gqa(requested_pack_gqa=False, num_q_heads=32, num_kv_heads=4, hmask=1, tile_m=128) == (False, 8)

    # Head-dependent masks, non-power-of-two G, and G > tile_m fall back in auto mode
    # and raise when pack_gqa=True is requested explicitly.
    for kwargs in (
        {"num_q_heads": 8, "num_kv_heads": 2, "hmask": 8, "tile_m": 128},
        {"num_q_heads": 6, "num_kv_heads": 2, "hmask": 1, "tile_m": 128},
        {"num_q_heads": 128, "num_kv_heads": 1, "hmask": 1, "tile_m": 64},
    ):
        assert resolve_arbitrary_bwd_pack_gqa(requested_pack_gqa=None, **kwargs)[0] is False
        with pytest.raises(ValueError, match="backward pack_gqa=True"):
            resolve_arbitrary_bwd_pack_gqa(requested_pack_gqa=True, **kwargs)


def test_bwd_consumer_config_pack_gqa_signatures():
    sm100_packed = resolve_sm100_bwd_consumer_config(
        arch=100,
        dtype=torch.bfloat16,
        head_dim=128,
        head_dim_v=128,
        num_q_heads=32,
        num_kv_heads=8,
        is_varlen=False,
        hmask=1,
        pack_gqa=None,
    )
    sm100_unpacked = resolve_sm100_bwd_consumer_config(
        arch=100,
        dtype=torch.bfloat16,
        head_dim=128,
        head_dim_v=128,
        num_q_heads=32,
        num_kv_heads=8,
        is_varlen=False,
        hmask=1,
        pack_gqa=False,
    )
    assert sm100_packed.pack_gqa is True
    assert sm100_unpacked.pack_gqa is False
    assert sm100_packed.plan_signature.pack_gqa is True
    assert sm100_unpacked.plan_signature.pack_gqa is False
    assert sm100_packed.plan_signature.compile_key != sm100_unpacked.plan_signature.compile_key
    assert sm100_packed.topology_planner_compile_key != sm100_unpacked.topology_planner_compile_key

    sm90_packed = resolve_sm90_bwd_consumer_config(
        arch=90,
        dtype=torch.bfloat16,
        head_dim=128,
        head_dim_v=128,
        num_q_heads=32,
        num_kv_heads=8,
        is_varlen=False,
        hmask=1,
        pack_gqa=None,
    )
    sm90_unpacked = resolve_sm90_bwd_consumer_config(
        arch=90,
        dtype=torch.bfloat16,
        head_dim=128,
        head_dim_v=128,
        num_q_heads=32,
        num_kv_heads=8,
        is_varlen=False,
        hmask=1,
        pack_gqa=False,
    )
    sm90_d256 = resolve_sm90_bwd_consumer_config(
        arch=90,
        dtype=torch.bfloat16,
        head_dim=256,
        head_dim_v=256,
        num_q_heads=8,
        num_kv_heads=2,
        is_varlen=False,
        hmask=1,
        pack_gqa=None,
    )
    assert sm90_packed.pack_gqa is True
    assert sm90_unpacked.pack_gqa is False
    assert sm90_d256.pack_gqa is False
    assert _consumer_plan_signature(sm90_packed).pack_gqa is True
    assert _consumer_plan_signature(sm90_unpacked).pack_gqa is False
    assert sm90_packed.planner_compile_key != sm90_unpacked.planner_compile_key
