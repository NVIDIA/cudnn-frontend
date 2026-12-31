# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Replay checks for the shared-expert dense GEMM forward and dGLU backward."""

import pytest
import torch

pytest.importorskip("cutlass")

from determinism_utils import assert_replays
from cudnn.gemm.cutedsl.dense.shared_expert.api import (
    shared_expert_gemm_dglu_backward,
    shared_expert_gemm_forward,
    shared_expert_gemm_workspace_size,
)
from gemm.cutedsl.test_shared_expert_gemm_utils import device_supported, make_operands

pytestmark = pytest.mark.L0

M, N, K = 1024, 512, 1024


@pytest.fixture(autouse=True)
def require_device():
    if not device_supported():
        pytest.skip("shared expert GEMM requires SM100 or SM107")


@pytest.mark.parametrize("scheduler", ("clc", "counter"))
@pytest.mark.parametrize("recipe", ("bf16", "mxfp8"))
@pytest.mark.parametrize("epilogue", ("none", "swiglu"))
def test_forward_replays(recipe, scheduler, epilogue):
    a, b, a_scales, b_scales, _, _ = make_operands(recipe, M, N, K)
    workspace = torch.zeros(shared_expert_gemm_workspace_size(scheduler), dtype=torch.uint8, device="cuda")

    def run():
        workspace.zero_()
        result = shared_expert_gemm_forward(
            a,
            b,
            a_scales=a_scales,
            b_scales=b_scales,
            workspace=workspace if scheduler == "counter" else None,
            recipe=recipe,
            scheduler=scheduler,
            epilogue=epilogue,
        )
        return {"c": result["c_tensor"]}

    assert_replays(run)


@pytest.mark.parametrize("recipe", ("bf16", "mxfp8"))
def test_forward_swiglu_preactivation_replays(recipe):
    a, b, a_scales, b_scales, _, _ = make_operands(recipe, M, N, K)

    def run():
        result = shared_expert_gemm_forward(
            a,
            b,
            a_scales=a_scales,
            b_scales=b_scales,
            recipe=recipe,
            epilogue="swiglu",
            store_preactivation=True,
        )
        return {"c": result["c_tensor"], "h": result["preactivation_tensor"]}

    assert_replays(run)


@pytest.mark.parametrize("recipe", ("bf16", "mxfp8"))
def test_dglu_replays(recipe):
    a, b, a_scales, b_scales, _, _ = make_operands(recipe, M, N, K)
    h = torch.randn((M, 2 * N), device="cuda", generator=torch.Generator(device="cuda").manual_seed(1)).to(torch.bfloat16)

    def run():
        result = shared_expert_gemm_dglu_backward(a, b, h, a_scales=a_scales, b_scales=b_scales, recipe=recipe, store_act=True)
        return {"dh": result["dh_tensor"], "act": result["act_tensor"]}

    assert_replays(run)
