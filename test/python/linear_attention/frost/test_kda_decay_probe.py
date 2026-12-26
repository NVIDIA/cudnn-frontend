# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""KDA summary windows on SM100: the slowest channel can change every token."""

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass.cute.runtime import from_dlpack
import pytest
import torch

from cudnn.linear_attention.frost.kernel import kda_chain_forward_f16, kda_summary_f16
from determinism_utils import assert_bitwise, snapshot
from linear_attention.test_la import frost_la_unavailable

pytestmark = [pytest.mark.L0, pytest.mark.gpu_exclusive, pytest.mark.xdist_group(name="gpu_exclusive")]


@cute.jit
def _probe(cfg: cutlass.Constexpr, gate, items, count, stream):
    kda_chain_forward_f16.prune_summary_prefix(cfg, gate, None, None, items, count).launch(grid=(items.shape[0], 1, 1), block=(512, 1, 1), stream=stream)


@pytest.fixture
def graph():
    captured = torch.cuda.CUDAGraph()
    try:
        yield captured
    finally:
        captured.reset()


def test_summary_decay_probe_replay(graph):
    reason = frost_la_unavailable()
    if reason:
        pytest.skip(reason)
    # A partial last chunk, a sequence starting mid-tile, and a canary row
    # beyond the live count exercise packed addressing and capacity bounds.
    gate = torch.zeros((2064, 2, 128), dtype=torch.bfloat16, device="cuda")
    items = torch.zeros((4, 10), dtype=torch.int32, device="cuda")
    items[:3, 1] = torch.tensor([0, 1, 0], device="cuda")
    items[:3, 6] = 7
    items[:3, 7] = torch.tensor([2055, 2055, 2056], device="cuda")
    items[3] = -17
    count = torch.tensor([3], dtype=torch.int32, device="cuda")
    operands = (gate, items, count)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        cu_stream = cuda.CUstream(stream.cuda_stream)
        cfg = kda_summary_f16.build_cfg(
            cutlass.BFloat16,
            cutlass.BFloat16,
            use_initial_state=False,
            l2norm=True,
            safe_gate=True,
            gate_scale_log2=-5.0 * kda_summary_f16.LOG2_E,
            log_gate=True,
            beta_sigmoid=True,
            allow_neg_eigval=False,
            max_active_clusters=1,
            d_k=128,
            d_v=128,
        )
        fn = cute.compile(_probe, cfg, *[from_dlpack(x).mark_layout_dynamic() for x in operands], cu_stream)
        with torch.cuda.graph(graph, stream=stream):
            fn(*operands, cu_stream)
        for alternating_head in (0, 1):
            gate.zero_()
            # Every fixed channel forgets, but at each token one channel
            # preserves history. A max after summation gets this case wrong.
            gate[0::2, alternating_head, 0] = -20
            gate[1::2, alternating_head, 1] = -20
            items[:3, 4] = 0
            graph.replay()
            starts = items[:, 4].cpu().tolist()
            assert starts[alternating_head] == 0
            assert starts[1 - alternating_head] == 120
            assert starts[2:] == [0, -17]

        # At -3.140625 the bound crosses -300 only in the last group (960 tokens give -287, 1024 give -306).
        gate[:, 0].fill_(-3.140625)
        gate[:, 1].fill_(-8)
        items[:3, 4] = 0
        graph.replay()
        assert items[:, 4].cpu().tolist() == [64, 0, 0, -17]


@pytest.fixture
def sm100_plans(monkeypatch):
    from cudnn.linear_attention.frost import kda_engine
    from cudnn.linear_attention.ops import kda

    reason = frost_la_unavailable()
    if reason:
        pytest.skip(reason)
    # Exercise the SM100 admission decision on every supported FROST test lane.
    monkeypatch.setattr(kda_engine, "compute_capability", lambda device: (10, 0))
    monkeypatch.setattr(kda, "fprop_cache", {})
    built = []
    build = kda_engine.build_kda

    def record(graph):
        plan = build(graph)
        built.append(plan.prune_prefix)
        return plan

    monkeypatch.setattr(kda_engine, "build_kda", record)
    return built


@pytest.mark.parametrize("dim", [64, 128])
def test_cross_channel_history_at_piece_boundary(dim, graph, sm100_plans):
    from cudnn.linear_attention import kimi_delta_attention

    t = 8193
    q = torch.zeros(t, 1, dim, dtype=torch.bfloat16, device="cuda")
    k, v = torch.zeros_like(q), torch.zeros_like(q)
    q[:, 0, 1] = 1
    k[:, 0, 2] = 1
    k[15, 0, 2] = 0
    k[15, 0, 0] = 1
    v[15, 0, 0] = 1
    k[255, 0, 2] = 0
    k[255, 0, [0, 1, 3, 4]] = 0.5
    gate = torch.zeros_like(q, dtype=torch.float32)
    beta = torch.zeros_like(q[:, :, 0]).contiguous()
    cu = torch.tensor([0, t], dtype=torch.int32, device="cuda")
    options = dict(
        plan_name="kda_frost",
        safe_gate=True,
        use_beta_sigmoid_in_kernel=True,
        use_qk_l2norm_in_kernel=True,
        output_final_state=True,
        enable_gate_decay_split=True,
    )
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        kimi_delta_attention(q, k, v, gate, beta, cu, **options)
        assert sm100_plans == [True]
        with torch.cuda.graph(graph, stream=stream):
            out, state = kimi_delta_attention(q, k, v, gate, beta, cu, **options)
        first = {}
        for keep in (True, False, True, False):
            gate.fill_(20)
            if keep:
                gate[:256, 0, 0] = -20
                gate[256:, 0, 1] = -20
            graph.replay()
            result = {"out": out, "final_state": state}
            if keep in first:
                assert_bitwise(result, first[keep], f"keep={keep}")
            else:
                first[keep] = snapshot(result)
            # beta=.5 writes the impulse; the mixing token moves -.5/4 of it
            # into channel 1. Every token on this path then has near-unit decay.
            want = -0.0625 if keep else 0.0
            assert out[-1, 0, 0].item() == pytest.approx(want / dim**0.5, rel=0.02, abs=1e-9)
            assert state[0, 0, 0, 1].item() == pytest.approx(want, rel=0.02, abs=1e-9)


def test_summary_decay_requires_opt_in(sm100_plans):
    """Changing only the opt-in selects another plan; omission and False share the uncut plan."""
    from cudnn.linear_attention import kimi_delta_attention

    q = torch.zeros((8195, 1, 64), dtype=torch.bfloat16, device="cuda")
    beta = torch.zeros(q.shape[:2], dtype=q.dtype, device=q.device)
    cu = torch.tensor([0, len(q)], dtype=torch.int32, device=q.device)
    options = dict(plan_name="kda_frost", safe_gate=True, use_qk_l2norm_in_kernel=True, use_beta_sigmoid_in_kernel=True)
    for flags, expected in (({}, [False]), ({"enable_gate_decay_split": True}, [False, True]), ({"enable_gate_decay_split": False}, [False, True])):
        kimi_delta_attention(q, q, q, q, beta, cu, **options, **flags)
        assert sm100_plans == expected
