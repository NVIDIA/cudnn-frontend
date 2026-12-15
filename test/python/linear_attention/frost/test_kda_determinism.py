# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Optimized with ADAPT (https://gitlab-master.nvidia.com/gkwasniewski/adapt)

import pytest
import torch

from determinism_utils import assert_bitwise, snapshot
from linear_attention.determinism import LinearAttentionDeterminism
from linear_attention.reference_kda import kda_reference
from linear_attention.test_la import (
    FWD_TOL,
    assert_rms_close,
    frost_la_unavailable,
    l2norm_ref,
)


class TestKDA(LinearAttentionDeterminism):
    variant = "kda"


@pytest.mark.L0
@pytest.mark.gpu_exclusive
@pytest.mark.xdist_group(name="gpu_exclusive")
@pytest.mark.parametrize("dtype", (torch.bfloat16, torch.float16), ids=("bf16", "fp16"))
def test_seeded_one_wave_prologue_rebind(dtype, monkeypatch):
    reason = frost_la_unavailable()
    if reason:
        pytest.skip(reason)
    from cudnn.linear_attention.frost.kernel import kda_chain_forward_f16 as chain
    from cudnn.linear_attention.ops import kda

    tokens, heads, width = 2517, 24, 128
    generator = torch.Generator(device="cuda").manual_seed(5728)
    shape = (tokens, heads, width)
    q, k, v, gate = [torch.randn(shape, dtype=dtype, device="cuda", generator=generator) for _ in range(4)]
    beta = torch.rand((tokens, heads), dtype=torch.float32, device="cuda", generator=generator)
    initial = (
        torch.randn(
            (1, heads, width, width),
            dtype=torch.float32,
            device="cuda",
            generator=generator,
        )
        * 0.05
    )
    cu = torch.tensor([0, tokens], dtype=torch.int64, device="cuda")
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())

    def run():
        return kda.kimi_delta_attention(
            q,
            k,
            v,
            gate,
            beta,
            cu,
            initial_state=initial,
            output_final_state=True,
            plan_name="kda_frost",
            safe_gate=True,
            gate_lower_bound=-5.0,
            use_qk_l2norm_in_kernel=True,
        )

    shape_fits = chain.single_wave_chain_shape
    exercised = []

    def record_shape(*args):
        fits = shape_fits(*args)
        exercised.append(fits)
        return fits

    graph = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.stream(stream), monkeypatch.context() as direct:
            direct.setattr(kda, "fprop_cache", {})
            direct.setattr(chain, "single_wave_chain_shape", record_shape)
            run()
            with torch.cuda.graph(graph, stream=stream):
                captured, captured_state = run()
        assert exercised and all(exercised)

        with torch.cuda.stream(stream), monkeypatch.context() as ordinary:
            ordinary.setattr(kda, "fprop_cache", {})
            ordinary.setattr(chain, "single_wave_chain_shape", lambda *args: False)
            for start, end in (
                (0, tokens),
                (16, tokens - 17),
                (0, 97),
                (32, 32),
                (0, tokens),
            ):
                cu.copy_(torch.tensor((start, end), dtype=cu.dtype, device=cu.device))
                captured.fill_(float("nan"))
                captured_state.fill_(float("nan"))
                graph.replay()
                expected, expected_state = run()
                assert_bitwise(
                    {"output": captured[start:end], "state": captured_state},
                    {"output": expected[start:end], "state": expected_state},
                    f"seeded KDA extent [{start}, {end})",
                )
    finally:
        stream.synchronize()
        graph.reset()


@pytest.mark.L0
@pytest.mark.gpu_exclusive
@pytest.mark.xdist_group(name="gpu_exclusive")
def test_seedless_prefill_gate_rebind(monkeypatch):
    """Check both piece-chain arms when gate strengths change during replay."""
    reason = frost_la_unavailable()
    if reason:
        pytest.skip(reason)
    from cudnn.linear_attention.frost.kda_engine import CompiledKda
    from cudnn.linear_attention.ops import kimi_delta_attention

    # Use a long piece chain and keep a partial final tile.
    tokens, heads, channels = 4095, 12, 128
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
    all_fast = torch.ones(heads, dtype=torch.bool, device="cuda")
    mixed_fast = all_fast.clone()
    mixed_fast[::2] = False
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

    observed_state = []
    run_plan = CompiledKda.run

    def observe_chain(plan, views, workspace, stream, context=None):
        assert plan.chain, "test shape must exercise the piece chain"
        state = next(region for region in plan.workspace_regions if region[0] == "state_x")
        observed_state.append(workspace.view(*state[1:]))
        return run_plan(plan, views, workspace, stream, context)

    graph = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.stream(stream):
            run()
            with monkeypatch.context() as observed:
                observed.setattr(CompiledKda, "run", observe_chain)
                with torch.cuda.graph(graph, stream=stream):
                    captured = run()
            (state,) = observed_state
            first_piece = torch.from_dlpack(state)[0]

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

            for raw_gate, want, fast_heads in ((strong, expected[0], all_fast), (mixed, expected[1], mixed_fast), (strong, expected[0], all_fast)):
                gate.copy_(raw_gate)
                captured.fill_(float("nan"))
                first_piece.fill_(float("nan"))
                graph.replay()
                assert_bitwise(snapshot({"o": captured}), want, "seedless KDA prefill replay")
                # The fold writes a zero entry into the aliased H/X slot on fallback.
                # Accepted heads skip that write and leave the computed summary there.
                assert torch.isfinite(first_piece).all()
                assert torch.equal(first_piece.ne(0).any(dim=(1, 2)), fast_heads)
    finally:
        stream.synchronize()
        graph.reset()
        torch.cuda.current_stream().wait_stream(stream)
