# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Optimized with ADAPT (https://gitlab-master.nvidia.com/gkwasniewski/adapt)

import pytest
import torch

from determinism_utils import assert_bitwise, snapshot
from linear_attention.determinism import LinearAttentionDeterminism
from linear_attention.reference_kda import kda_reference
from linear_attention.test_la import FWD_TOL, assert_rms_close, frost_la_unavailable, l2norm_ref


class TestKDA(LinearAttentionDeterminism):
    variant = "kda"


@pytest.mark.L0
@pytest.mark.gpu_exclusive
@pytest.mark.xdist_group(name="gpu_exclusive")
def test_seedless_prefill_gate_rebind():
    """Rebind strong and weak head decays in a single captured prefill."""
    reason = frost_la_unavailable()
    if reason:
        pytest.skip(reason)
    from cudnn.linear_attention.ops import kimi_delta_attention

    tokens, heads, channels = 2047, 12, 128
    inputs = (tokens, heads, channels)
    generator = torch.Generator(device="cuda").manual_seed(28431)
    q, k, v = [torch.randn(inputs, dtype=torch.bfloat16, device="cuda", generator=generator) for _ in range(3)]
    strong = torch.randn(inputs, dtype=torch.bfloat16, device="cuda", generator=generator)
    mixed = strong.clone()
    mixed[:, ::2].fill_(-12)
    gate = strong.clone()
    beta = torch.rand((tokens, heads), dtype=torch.float32, device="cuda", generator=generator)
    cu = torch.tensor([0, tokens], dtype=torch.int32, device="cuda")
    a_log = torch.zeros(heads, dtype=torch.float32, device="cuda")
    dt_bias = torch.zeros((heads, channels), dtype=torch.float32, device="cuda")
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())

    def run():
        out, _ = kimi_delta_attention(
            q,
            k,
            v,
            gate,
            beta,
            cu,
            plan_name="kda_frost",
            safe_gate=True,
            gate_lower_bound=-5.0,
            use_qk_l2norm_in_kernel=True,
        )
        return out

    graph = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.stream(stream):
            run()
            with torch.cuda.graph(graph, stream=stream):
                captured = run()

            q_norm, k_norm = [l2norm_ref(t.float()).unsqueeze(0) for t in (q, k)]
            expected = []
            for raw_gate in (strong, mixed):
                gate.copy_(raw_gate)
                eager = run()
                ref, _ = kda_reference(
                    q_norm,
                    k_norm,
                    v.unsqueeze(0),
                    raw_gate.unsqueeze(0),
                    beta.unsqueeze(0),
                    safe_gate=True,
                    gate_lower_bound=-5.0,
                    a_log=a_log,
                    dt_bias=dt_bias,
                )
                assert_rms_close("seedless KDA prefill", eager, ref[0], FWD_TOL[q.dtype])
                expected.append(snapshot({"o": eager}))

            for raw_gate, want in ((strong, expected[0]), (mixed, expected[1]), (strong, expected[0])):
                gate.copy_(raw_gate)
                captured.fill_(float("nan"))
                graph.replay()
                assert_bitwise(snapshot({"o": captured}), want, "seedless KDA prefill replay")
    finally:
        stream.synchronize()
        graph.reset()
        torch.cuda.current_stream().wait_stream(stream)
