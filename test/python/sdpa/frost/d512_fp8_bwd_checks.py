# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT
"""Large-head per-tensor FP8 backward through the graph contract."""

import pytest
import torch


@pytest.mark.parametrize(
    "kwargs", [dict(d=192), dict(d_v=128), dict(bottom_right=True), dict(right_bound=4), dict(padded=True), dict(sink=True), dict(bhsd=True)]
)
def test_unsupported_graphs_decline(d512, monkeypatch, kwargs):
    kwargs = dict(kwargs)
    if kwargs.pop("bhsd", False):
        kwargs["stride_fn"] = d512._bhsd
    reason = d512._decline_reason(monkeypatch, engine="sdpa_bwd_d512_fp8", cc=torch.cuda.get_device_capability(), **{"d": d512._D, **kwargs})
    assert reason is not None


@pytest.mark.parametrize("dtype", [torch.float8_e4m3fn, torch.float16, torch.bfloat16], ids=["e4m3", "fp16", "bf16"])
@pytest.mark.parametrize(
    "shape",
    [(129, 257, 2, 1, True, 127), (257, 129, 4, 2, False, None), (17, 256, 1, 1, True, 1)],
    ids=["gqa-swa-tail", "rect-gqa-full", "self-window-empty-k"],
)
def test_graph_numerics(d512, dtype, shape):
    sq, sk, hq, hk, causal, left = shape
    run = d512._run_fp8(sq=sq, skv=sk, hq=hq, hkv=hk, causal=causal, left=left, grad_dtype=dtype, runs=2, ws_poison=255).check()
    for name in run.outs[0]:
        assert torch.equal(run.outs[0][name].view(torch.uint8), run.outs[1][name].view(torch.uint8)), name
    for name in run.amax[0]:
        assert torch.equal(run.amax[0][name].view(torch.uint8), run.amax[1][name].view(torch.uint8)), name


@pytest.mark.parametrize("dtype", [torch.float8_e4m3fn, torch.float16, torch.bfloat16], ids=["e4m3", "fp16", "bf16"])
def test_replay_batch_and_golden(d512, dtype):
    _check_replay_batch_and_golden(d512, dtype)


def _check_replay_batch_and_golden(d512, dtype, payload_dtypes=None):
    """``payload_dtypes`` (Q/K/V/O dtype, dO dtype) overrides the harness's payload; its goldens carry a payload tag."""
    import cudnn
    from cudnn.datatypes import torch_to_cudnn_data_type
    from determinism_utils import assert_bitwise, assert_golden, assert_replays, snapshot
    from frost_test_utils import select_engine

    left = getattr(d512, "_REPLAY_LEFT", 9)  # the D128 pair serves no window; D64 runs it with this one
    split = getattr(d512, "_SPLIT_K", None)  # a pinned SPLIT_K_SLC knob, on every graph of the check
    pinned = {} if split is None else {"split_k": split}
    if payload_dtypes is not None:
        pinned.update(input_dtype=payload_dtypes[0], do_dtype=payload_dtypes[1])
    run = d512._run_fp8(b=3, hq=2, hkv=1, sq=17, skv=33, causal=True, left=left, grad_dtype=dtype, seed=91457, **pinned).check()
    payload = run.inputs["q"].dtype
    do_payload = run.inputs["dO"].dtype
    sources = {name: value.clone() for name, value in run.inputs.items()}
    scalars = {name: run.pack[run.ts[name]].clone() for name in d512._SCALARS}
    before = snapshot({**sources, **scalars})
    plans = {}

    def prepare(order):
        batch = len(order)
        if batch not in plans:
            dt = torch_to_cudnn_data_type(dtype)
            graph, ports = d512._graph_and_ports(
                batch,
                2,
                17,
                d512._D,
                fp8=torch_to_cudnn_data_type(payload),
                do_dtype=torch_to_cudnn_data_type(do_payload),
                hkv=1,
                skv=33,
                causal=True,
                left_bound=left,
                deterministic=True,
                grad_dtypes=(dt,) * 3,
                scale=run.scale,
            )
            graph.validate()
            graph.build_operation_graph()
            graph.create_execution_plans([cudnn.heur_mode.A])
            selected = select_engine(graph, d512._ENGINE)
            if split is not None:
                graph.create_execution_plan(selected.engine_id, {cudnn.knob_type.SPLIT_K_SLC: split})
                graph.select_plan(len(graph.plans) - 1)
            graph.check_support()
            graph.build_plans()
            partials = 0 if split is None else 2 * 4 * split * batch * 128 * d512._D + 512  # 256-aligned fp32 dK and dV planes per split
            assert graph.get_workspace_size() < 4 * batch * 2 * 128 + 256 + partials
            plans[batch] = graph, ports, torch.empty(graph.get_workspace_size(), device="cuda", dtype=torch.uint8)
        graph, ports, workspace = plans[batch]
        inputs = {name: torch.cat([value[i : i + 1] for i in order], 0) for name, value in sources.items()}
        out = {name: torch.empty((batch, *run.outs_t[name].shape[1:]), device="cuda", dtype=dtype) for name in run.outs_t}
        am = {name: torch.empty_like(value) for name, value in run.amax_t.items()}
        pack = {ports[name]: value if name == "stats" else d512._view_bhsd(value) for name, value in inputs.items()}
        pack.update({ports[name]: value for name, value in scalars.items()})
        pack.update({ports[name]: d512._view_bhsd(value) for name, value in out.items()})
        pack.update({ports["amax_" + name]: value for name, value in am.items()})

        def execute():
            for value in (*out.values(), *am.values()):
                value.fill_(float("nan"))
            workspace.fill_(255)
            graph.execute(pack, workspace)
            return {**out, **{"amax_" + name: value for name, value in am.items()}}

        return graph, pack, workspace, inputs, out, am, execute

    single = [snapshot(prepare([i])[-1]()) for i in range(3)]
    for i, result in enumerate(single):
        assert_bitwise({name: result[name] for name in run.outs_t}, {name: value[i : i + 1] for name, value in run.outs[0].items()}, "singleton")
    baseline = None
    for order in ([0, 1, 2], [2, 0, 1], [1, 0, 1, 2], [0, 2, 1] * 43):
        graph, pack, workspace, inputs, out, am, execute = prepare(order)
        result = assert_replays(execute, repeats=3)
        expected = {name: torch.cat([single[i][name] for i in order], 0) for name in out}
        expected.update({"amax_" + name: torch.stack([single[i]["amax_" + name] for i in order]).amax(0) for name in am})
        assert_bitwise(result, expected, "reordered/duplicated batch")
        if len(order) == 3 and order[0] == 0:
            baseline = result
        captured = torch.cuda.CUDAGraph()
        try:
            with torch.cuda.graph(captured):
                graph.execute(pack, workspace)
            inputs["dO"][1:].view(torch.uint8).bitwise_xor_(128)
            eager_changed = snapshot(execute())
            for name in out:
                assert_bitwise({name: eager_changed[name][:1]}, {name: result[name][:1]}, "changed neighbor")
                torch.testing.assert_close(eager_changed[name][1:].float(), -result[name][1:].float(), atol=0, rtol=0)
            for value in (*out.values(), *am.values()):
                value.fill_(float("nan"))
            workspace.fill_(255)
            captured.replay()
            assert_bitwise(snapshot({**out, **{"amax_" + name: value for name, value in am.items()}}), eager_changed, "changed-input CUDA Graph")
        finally:
            captured.reset()
        torch.cuda.set_sync_debug_mode("error")
        try:
            graph.execute(pack, workspace)
        finally:
            torch.cuda.set_sync_debug_mode("default")
    assert_bitwise(snapshot({**sources, **scalars}), before, "inputs preserved")
    golden = getattr(d512, "_GOLDEN", None)
    if golden is False:  # a configuration with no recorded baseline: the replay and batch checks above are the test
        return
    if golden is not None:
        tag = "" if payload_dtypes is None else ("hybrid_" if payload != do_payload else str(payload).split(".")[-1] + "_")
        assert_golden(f"{golden}_{tag}" + str(dtype).split(".")[-1], before, baseline)
    elif d512._D in (512, 128, 64):
        assert_golden(f"sdpa_d{d512._D}_fp8_bwd_" + str(dtype).split(".")[-1], before, baseline)
    elif dtype == torch.bfloat16:
        assert_golden(f"sdpa_d256_fp8_bwd_{payload}_bf16", before, baseline)


def test_default_planning_serves_large_head(d512, monkeypatch):
    """Default planning reaches the trailing owner when the backend declines."""
    if torch.cuda.get_device_capability() not in ((10, 0), (10, 3)):
        pytest.skip("the backend's D512 quantized backward coverage was checked on cc 10.0 / 10.3")
    monkeypatch.delenv("CUDNN_FRONTEND_ENABLE_FROST_ENGINES", raising=False)
    run = d512._run_fp8(sq=129, skv=257, hq=2, hkv=1, causal=True, left=127, pin=False)
    engine = run.graph.selected_engine
    assert engine is not None and engine.name == "sdpa_bwd_d512_fp8", engine
    run.check()


@pytest.mark.parametrize("s_descale_mul", [0.25, 2.0])
def test_non_reciprocal_s_scales(d512, s_descale_mul):
    """dS uses unscaled P; only the dV path consumes the P scale pair."""
    d512._run_fp8(
        sq=256,
        skv=200,
        hq=4,
        hkv=2,
        causal=True,
        left=127,
        grad_dtype=torch.bfloat16,
        s_descale_mul=s_descale_mul,
    ).check()
