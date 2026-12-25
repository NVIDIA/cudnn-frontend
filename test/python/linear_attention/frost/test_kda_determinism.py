# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from determinism_utils import assert_bitwise, assert_replays
from linear_attention.determinism import LinearAttentionDeterminism, pack, sequences


class TestKDA(LinearAttentionDeterminism):
    variant = "kda"

    @pytest.mark.L0
    @pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
    def test_summary_replay_and_batch_invariance(self, dtype):
        """Check H and M across stage reuse, an empty sequence and repeated batch entries."""
        from cudnn.linear_attention.ops import kimi_delta_attention_summary

        samples = sequences("kda", (265, 0, 129, 17), dtype=dtype, key_dim=128, value_dim=64)

        def summary(order):
            inputs = pack([samples[i] for i in order])
            h, m = kimi_delta_attention_summary(
                inputs["k"],
                inputs["v"],
                inputs["g"],
                inputs["beta"],
                inputs["cu"],
                initial_state=inputs["initial_state"],
                batch_invariant=True,
                plan_name="kda_summary_frost",
            )
            return {"H": h, "M": m}

        expected = assert_replays(lambda: summary(range(len(samples))))
        for order in ([0], [2, 0], [1, 3, 0, 2], [2, 0, 2, 1]):
            assert_bitwise(summary(order), {name: value[order] for name, value in expected.items()}, f"summary batch {order}")
