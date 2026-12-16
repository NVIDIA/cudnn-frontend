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
    @pytest.mark.parametrize("offset_dtype", (torch.int32, torch.int64), ids=("int32-offsets", "int64-offsets"))
    def test_dense_reverse_summary_replays_live_bounds(self, offset_dtype):
        from cudnn.frost.device import current_device, multiprocessor_count
        from cudnn.linear_attention.frost.common.host import tensormap_workspace_bytes
        from cudnn.linear_attention.frost.common.split_k import WORK_ITEM_FIELDS
        from cudnn.linear_attention.frost.kernel import kda_bprop_summary_f16, kda_uncut_backward_f16 as summary
        from cudnn.linear_attention.frost.kernel.kda_certified_reverse_f16 import CertifiedReverseWorkspace

        device = current_device()
        sms = multiprocessor_count(device)
        if torch.cuda.get_device_capability(device) != (10, 0) or sms < 144:
            pytest.skip("the certified KDA reverse summary requires a 144-item wave on SM100")

        tokens, heads, width = 4096, 24, 128
        opts = {"device": torch.device("cuda", device)}
        rng = torch.Generator(device=opts["device"]).manual_seed(2946)
        q, k, do, gate = [torch.randn((tokens, heads, width), dtype=torch.bfloat16, generator=rng, **opts) for _ in range(4)]
        beta = torch.randn((tokens, heads), dtype=torch.bfloat16, generator=rng, **opts)
        offsets = torch.tensor((0, tokens), dtype=offset_dtype, **opts)
        state_shape = (1, heads, width, width)
        expected, actual = [torch.empty(state_shape, dtype=torch.float32, **opts) for _ in range(2)]
        scheduler = torch.empty(2, dtype=torch.int32, **opts)
        buffers = dict(
            q=q, k=k, do=do, gate=gate, beta=beta, cu_seqlens=offsets, dstate0=expected, dstate_in=None, a_log=None, dt_bias=None,
            work_items=torch.empty((heads, WORK_ITEM_FIELDS), dtype=torch.int32, **opts),
            work_count=torch.empty(1, dtype=torch.int32, **opts), scheduler=scheduler, scheduler_all=scheduler,
            workspace=torch.empty(tensormap_workspace_bytes(kda_bprop_summary_f16, 1) // 8, dtype=torch.int64, **opts),
            dstate_scratch=torch.empty(state_shape, dtype=torch.float32, **opts),
            transition=None, transition_m=None, transition_words=None, scheduler_transition=None,
        )
        scratch = torch.empty(CertifiedReverseWorkspace(summary.dtype_name(offset_dtype)).size, dtype=torch.uint8, **opts)
        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(torch.cuda.current_stream(device))
        options = dict(
            scale=width**-0.5, device=device, num_sm=sms, b_t=16, log_gate=True, safe_gate=True, gate_lower_bound=-5.0,
            use_qk_l2norm=True, use_beta_sigmoid=True, allow_neg_eigval=False, transition_rows=1, stream=stream.cuda_stream,
        )
        with torch.cuda.stream(stream):
            reference = summary.build_uncut_summary_backward(**buffers, **options)
            candidate = dict(buffers, dstate0=actual)
            prepared = summary.prepare_dense_uncut_summary_backward(scratch, candidate, reference, **options)
            assert prepared is not None
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                prepared.run(scratch, candidate, stream=stream.cuda_stream)
            try:
                for raw_gate, begin, last, outlier in (
                    (1.0, 0, tokens, 0.125), (-12.0, 0, tokens, 0.125), (1.0, 17, tokens - 1, 0.125),
                    (1.0, 0, tokens, float("inf")), (1.0, 0, tokens, float("nan")), (1.0, 0, tokens, 0.125),
                ):
                    gate.fill_(raw_gate)
                    offsets[0], offsets[1] = begin, last
                    do[1979, 7, 63] = outlier
                    summary.run_uncut_summary_backward(reference, **buffers, stream=stream.cuda_stream, scale=options["scale"])
                    for _ in range(2):
                        scratch.fill_(0x5A)
                        actual.fill_(2.0)
                        graph.replay()
                        assert_bitwise({"state": actual}, {"state": expected}, f"KDA reverse summary with gate {raw_gate} and offsets {begin, last}")
            finally:
                stream.synchronize()
                graph.reset()

    @pytest.mark.L0
    def test_dense_recompute_with_rebound_values(self):
        from cudnn.frost.device import current_device, multiprocessor_count
        from cudnn.linear_attention.frost.common.host import tensormap_workspace_bytes
        from cudnn.linear_attention.frost.common.split_k import WORK_ITEM_FIELDS
        from cudnn.linear_attention.frost.kernel import kda_recompute_f16, kda_uncut_forward_f16 as summary
        from cudnn.linear_attention.frost.kernel.kda_certified_recompute_f16 import CertifiedRecomputeWorkspace

        device = current_device()
        sms = multiprocessor_count(device)
        if torch.cuda.get_device_capability(device) != (10, 0) or sms < 144:
            pytest.skip("the dense certified launch requires one 144-item wave on SM100")

        tokens, heads, width = 4096, 24, 128
        opts = {"device": torch.device("cuda", device)}
        rng = torch.Generator(device=opts["device"]).manual_seed(2946)
        k, v, gate = [torch.randn((tokens, heads, width), dtype=torch.bfloat16, generator=rng, **opts) for _ in range(3)]
        beta = torch.randn((tokens, heads), dtype=torch.bfloat16, generator=rng, **opts)
        offsets = torch.tensor([0, tokens], dtype=torch.int32, **opts)
        explicit = torch.tensor([17, 81], dtype=torch.int32, **opts)
        states = [torch.empty((1, heads, width, width), dtype=torch.float32, **opts) for _ in range(2)]
        scheduler = torch.empty(2, dtype=torch.int32, **opts)
        buffers = dict(
            k=k, v=v, gate=gate, beta=beta, a_log=None, dt_bias=None, cu_seqlens=offsets,
            state_in=None, state_out=states[0], transition=None,
            work_items=torch.empty((heads, WORK_ITEM_FIELDS), dtype=torch.int32, **opts),
            work_count=torch.empty(1, dtype=torch.int32, **opts), scheduler=scheduler, scheduler_all=scheduler,
            workspace=torch.empty(tensormap_workspace_bytes(kda_recompute_f16, 1) // 8, dtype=torch.int64, **opts),
        )
        scratch = torch.empty(CertifiedRecomputeWorkspace("int32").size, dtype=torch.uint8, **opts)
        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(torch.cuda.current_stream(device))
        options = dict(
            device=device, num_sm=sms, b_t=16, log_gate=True, safe_gate=True, gate_lower_bound=-5.0,
            use_qk_l2norm=True, use_beta_sigmoid=True, allow_neg_eigval=False, stream=stream.cuda_stream,
        )
        with torch.cuda.stream(stream):
            reference = summary.build_uncut_summary(**buffers, **options)
            candidate = dict(buffers, state_out=states[1])
            prepared = summary.prepare_dense_uncut_summary(scratch, candidate, reference, **options)
            assert prepared is not None
            graphs = (torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph())
            try:
                for graph, bounds in zip(graphs, (offsets, explicit), strict=True):
                    with torch.cuda.graph(graph, stream=stream):
                        prepared.run(scratch, dict(candidate, cu_seqlens=bounds), stream=stream.cuda_stream)
                for raw_gate, nonfinite in ((-2.0, False), (-12.0, False), (-2.0, True), (-2.0, False)):
                    gate.fill_(raw_gate)
                    v[0, 0, 0] = float("inf") if nonfinite else 0.125
                    for graph, bounds in zip(graphs, (offsets, explicit), strict=True):
                        summary.run_uncut_summary(reference, **dict(buffers, cu_seqlens=bounds), stream=stream.cuda_stream)
                        expected = {"state": states[0].clone()} if nonfinite else snapshot({"state": states[0]})
                        for _ in range(2):
                            scratch.fill_(0x5A)
                            states[1].fill_(2.0)
                            graph.replay()
                            assert_bitwise({"state": states[1]}, expected, f"KDA recompute gate={raw_gate} nonfinite={nonfinite}")
            finally:
                stream.synchronize()
                for graph in graphs:
                    graph.reset()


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
