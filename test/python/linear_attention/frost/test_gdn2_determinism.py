# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# ADAPT provenance https://gitlab-master.nvidia.com/gkwasniewski/adapt

import pytest
import torch

from determinism_utils import assert_bitwise
from linear_attention.determinism import LinearAttentionDeterminism, sequences
from linear_attention.test_la import LEAF_NAMES, op


class TestGDN2(LinearAttentionDeterminism):
    variant = "gdn2"

    @pytest.mark.L0
    @pytest.mark.parametrize("length", (2048, 8192), ids=("bf16_2048", "bf16_8192"))
    def test_exact_overlap_replays_with_changed_inputs(self, length):
        (sample,) = sequences(self.variant, (length,), heads=16, key_dim=128, value_dim=128)
        gate = sample["g"]
        strong = torch.full_like(gate, -2.0)
        gate.copy_(strong)
        cu = torch.tensor((0, length), dtype=torch.int32, device=gate.device)
        args = tuple(sample[name] for name in LEAF_NAMES[self.variant])

        def forward(exact=False, stock=False):
            out, _ = op(self.variant)(
                *args,
                cu,
                batch_invariant=exact,
                output_final_state=stock,
                use_qk_l2norm_in_kernel=True,
                use_beta_sigmoid_in_kernel=True,
                safe_gate=True,
                gate_lower_bound=-5.0,
                plan_name="gdn2_frost",
            )
            return out

        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            forward()
            forward(exact=True)
            forward(stock=True)
        stream.synchronize()
        graph = torch.cuda.CUDAGraph()
        variants = (
            ("strong", 0, length),
            ("weak", 0, length),
            ("mixed", 0, length),
            ("unsampled", 0, length),
            ("short", 0, length - 16),
            ("shifted", 16, length - 16),
            ("restored", 0, length),
        )
        try:
            with torch.cuda.graph(graph, stream=stream):
                captured = forward()
            first = None
            for draw, start, end in variants:
                with torch.cuda.stream(stream):
                    cu.copy_(torch.tensor((start, end), dtype=cu.dtype, device=cu.device))
                    gate.copy_(strong)
                    if draw in ("weak", "unsampled"):
                        gate.fill_(-8.0)
                    if draw == "mixed":
                        gate[:, ::2].fill_(-8.0)
                    if draw == "unsampled":
                        gate[:: length // 8, :, :4].zero_()
                    captured.fill_(2.0)
                    graph.replay()
                    fast_admitted = draw in ("strong", "restored")
                    reference = forward(exact=fast_admitted, stock=not fast_admitted)
                stream.synchronize()
                assert_bitwise({"out": captured[start:end]}, {"out": reference[start:end]}, draw)
                assert bool((captured[:start] == 2.0).all() & (captured[end:] == 2.0).all()), draw
                if draw == "strong":
                    first = captured.clone()
                if draw == "restored":
                    assert_bitwise({"out": captured}, {"out": first}, draw)
        finally:
            graph.reset()
