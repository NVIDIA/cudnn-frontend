# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Forward replay checks for partially populated routing vectors."""

import pytest
import torch

from determinism_utils import assert_bitwise, assert_replays, snapshot
from moe_ep.moe_ep_test_support import (
    _assert_matches_reference,
    _forward_config,
    _make_forward_case,
    _moe_ep_config,
    _reference_forward,
    _sm107_device,
)


@pytest.mark.L0
@pytest.mark.gpu_exclusive
@pytest.mark.parametrize(
    ("tokens", "index_dtype"),
    [(1, torch.int64), (3, torch.int32)],
    ids=["fprop-mxfp8-bf16-t1-k3-int64", "fprop-mxfp8-bf16-t3-k3-int32"],
)
def test_inference_router_tail_replays_bitwise(tokens, index_dtype):
    from cudnn import MoeEp

    device = _sm107_device()
    args = _make_forward_case(
        device,
        experts=4,
        tokens=tokens,
        hidden=128,
        intermediate=256,
        top_k=3,
        index_dtype=index_dtype,
        weight_dtype=torch.float32,
    )
    config = _forward_config(num_experts=4, max_tokens_per_rank=tokens, top_k=3)
    expected = _reference_forward(args, **config)
    inputs = {
        "activation": args[0].data,
        "activation_scale": args[0].scale,
        "fc1_weight": args[1].data,
        "fc1_scale": args[1].scale,
        "fc2_weight": args[2].data,
        "fc2_scale": args[2].scale,
        "topk_idx": args[3],
        "topk_weights": args[4],
    }
    before = snapshot(inputs)
    with MoeEp(_moe_ep_config(**config)) as op:
        actual = assert_replays(lambda: {"output": op(*args)}, repeats=8)
        _assert_matches_reference(actual["output"], expected)
        assert_bitwise(inputs, before, "inputs after replay")
