# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SM120 wide-head FP8 / MXFP8 records name and fix their body across rebuild, rebind and retained capture."""

import pytest
import torch

from frost_test_utils import requires_blackwell_geforce, requires_dsl

pytestmark = [pytest.mark.L0, requires_dsl, requires_blackwell_geforce]

_FP8, _FP8_ID, _FP8_LEGACY_ID = "sdpa_fwd_sm120_d512_fp8_paired", 20533, 20507
_MXFP8, _MXFP8_LEGACY_ID = "sdpa_fwd_sm120_d512_mxfp8_paired", 20518


def _identity(graph, name, template, split):
    assert graph.selected_engine.name == name
    compiled = graph._compiled_plans[graph._plan_index]._compiled
    assert compiled.kernel_template == template
    metadata = compiled.implementation_config
    assert (metadata["query_tile"], metadata["kv_tile"], metadata["split_kv"]) == (64, 64, split)
    return metadata


@pytest.mark.parametrize("dtype", [torch.float8_e4m3fn, torch.float8_e5m2])
@pytest.mark.parametrize("output", [torch.bfloat16, torch.float8_e4m3fn])
@pytest.mark.parametrize("split", [1, 3])
def test_fp8_public_record_rebuild_rebind_and_retained_capture(monkeypatch, dtype, output, split):
    from cudnn.sdpa.fwd import heuristics
    import test_sdpa_prepared_fp8 as shared

    case = dict(arch="sm120", d=512, sq=97, skv=301, dtype=dtype, output_dtype=output, split_kv=split)
    g, vp, ws, bufs, tensors = shared._case(**case)
    record = g.get_engine_and_knobs_at_index(g._plan_index)
    assert record[0] == _FP8_ID
    metadata = _identity(g, _FP8, "prefill_d512_fp8", split)
    g.execute(vp, ws)
    shared._check(bufs, thd=False, sq=97, skv=301)

    def forbidden(*args, **kwargs):
        raise AssertionError("explicit public replay consulted candidate selection")

    monkeypatch.setattr(heuristics, "recommend", forbidden)
    rebuilt, rvp, rws, rbufs, rtensors = shared._case(**case, record=record)
    assert rebuilt.get_engine_and_knobs_at_index(rebuilt._plan_index) == record
    assert _identity(rebuilt, _FP8, "prefill_d512_fp8", split) == metadata

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    capture = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(capture, stream=stream):
            rebuilt.execute(rvp, rws)
        torch.cuda.current_stream().wait_stream(stream)
        rbufs["descale_q"].fill_(0.5)
        rbufs["scale_o"].fill_(1.7)
        for name in ("o", "lse", "amax_o"):
            rbufs[name].fill_(float("nan"))
        capture.replay()
        shared._check(rbufs, thd=False, sq=97, skv=301)
    finally:
        capture.reset()
    for name in ("q", "k", "v", "o", "lse", "amax_o", "descale_q", "scale_o"):
        rbufs[name] = rbufs[name].clone()
        rvp[rtensors[name]] = rbufs[name]
    rebuilt.execute(rvp, torch.empty_like(rws))
    shared._check(rbufs, thd=False, sq=97, skv=301)


def test_fp8_retired_legacy_record_is_declined_and_envelope_has_an_owner():
    import test_sdpa_prepared_fp8 as shared

    g, *_ = shared._case(arch="sm120", d=512, sq=97, skv=301)
    _, knobs = g.get_engine_and_knobs_at_index(g._plan_index)
    with pytest.raises((ValueError, RuntimeError, NotImplementedError), match="owned by|No execution plans"):
        shared._case(arch="sm120", d=512, sq=97, skv=301, record=(_FP8_LEGACY_ID, knobs))
    envelope, vp, ws, bufs, _ = shared._case(arch="sm120", d=384, dv=320, sq=97, skv=301)
    assert envelope.selected_engine.name == _FP8
    assert envelope._compiled_plans[envelope._plan_index]._compiled.implementation_config is not None
    envelope.execute(vp, ws)
    shared._check(bufs, thd=False, sq=97, skv=301)
    with pytest.raises((ValueError, RuntimeError, NotImplementedError), match="owned by|No execution plans"):
        shared._case(arch="sm120", d=384, dv=320, sq=97, skv=301, record=(_FP8_LEGACY_ID, knobs))


@pytest.mark.parametrize("split", [None, 3])
def test_mxfp8_selected_body_and_retired_legacy_record(monkeypatch, split):
    import cudnn
    import test_sdpa_fwd_mxfp8_sm120 as mx

    graphs = []
    select = mx._select_engine

    def recording(graph, *args, **kwargs):
        graphs.append(graph)
        return select(graph, *args, **kwargs)

    monkeypatch.setattr(mx, "_select_engine", recording)
    res = mx._run(2, 4, 2, 97, 301, d_qk=512, split_kv=split)
    mx._check(res, d_qk=512)
    (g,) = graphs
    _identity(g, _MXFP8, "prefill_d512_mxfp8", g.plans[g._plan_index].knobs.split_kv or 1)
    _, knobs = g.get_engine_and_knobs_at_index(g._plan_index)
    g.create_execution_plan(_MXFP8_LEGACY_ID, knobs)
    g.select_plan(len(g.plans) - 1)
    with pytest.raises((NotImplementedError, RuntimeError, cudnn.cudnnGraphNotSupportedError), match="owned by"):
        g.check_support()


def _verify_launch_grid(launch, expected_blocks: int, case_name: str) -> bool:
    """Verify the main CUDA launch grid via launch_records.kernel_records when CUPTI records it."""
    from launch_records import kernel_records

    launch_error = None

    def checked_launch() -> None:
        nonlocal launch_error
        try:
            launch()
            torch.cuda.synchronize()
        except Exception as exc:
            launch_error = exc
            raise

    try:
        records = kernel_records(checked_launch)
    except Exception:  # noqa: BLE001 -- CUPTI unavailable on this box
        if launch_error is not None:
            raise launch_error
        return False
    kernels = [r for r in records if all(tok not in r.name.lower() for tok in ("memset", "memcpy", "_reset_amax_kernel", "_unscale_amax_kernel"))]
    if not kernels or any(r.grid is None for r in kernels):
        return False
    grids = [r.grid for r in kernels]
    assert grids == [(expected_blocks, 1, 1)], f"{case_name}: expected launch grid [({expected_blocks}, 1, 1)], got {grids}"
    return True


@pytest.mark.gpu_exclusive
@pytest.mark.xdist_group("gpu_exclusive")
@pytest.mark.parametrize("body", ["fp8", "mxfp8"])
@pytest.mark.parametrize("in_dtype", [torch.float8_e4m3fn, torch.float8_e5m2])
def test_d512_fp8_mxfp8_slab_refill_warm_stress(body, in_dtype):
    """Warm stress of Q-slab handoff and K/V refills across persistent SM120 CTAs (Rule 11)."""
    import inspect
    import math
    import os

    from cudnn.sdpa.fwd.api_dsl import _device_sm_count
    from warm_stress import StressCase, assert_warm_stress

    forced = int(os.environ.get("FROST_THD_CTAS", "0"))
    per_sm = max(1, int(os.environ.get("FROST_THD_CTAS_PER_SM", "1")))
    cap = forced if forced > 0 else max(1, _device_sm_count(torch.device("cuda")) * per_sm)
    hq, hk, sq, skv, d = 8, 4, 256, 1024, 512
    b = max(4, math.ceil(2 * cap / (hq * (sq // 64))))
    units = b * hq * (sq // 64)
    blocks = min(units, cap)
    assert units >= 2 * blocks

    if body == "fp8":
        import test_sdpa_prepared_fp8 as shared

        g, vp, ws, bufs, _ = shared._case(arch="sm120", b=b, heads=(hq, hk), d=d, sq=sq, skv=skv, dtype=in_dtype, output_dtype=torch.bfloat16, split_kv=1)
        _identity(g, _FP8, "prefill_d512_fp8", 1)
        compiled = g._compiled_plans[g._plan_index]._compiled
        api = inspect.getclosurevars(compiled.default_stream).nonlocals["api"]
        assert api._persistent_ctas(bufs["q"].device) == cap
        launch = lambda: g.execute(vp, ws)
        launch()
        shared._check(bufs, thd=False, sq=sq, skv=skv)
        outputs = {"o": bufs["o"].transpose(1, 2), "lse": bufs["lse"], "amax_o": bufs["amax_o"]}
    else:
        import cudnn
        import test_sdpa_fwd_mxfp8_sm120 as mx

        q_op, k_op, v_op = mx._draw(b, hq, hk, sq, skv, d, d, in_dtype)
        qb, kb, vb = mx._bshd(q_op.data), mx._bshd(k_op.data), mx._bshd(v_op.data)
        ob_storage = torch.full((b, sq, hq, d), float("nan"), device="cuda", dtype=torch.bfloat16)
        ob = ob_storage.transpose(1, 2)
        lseb = torch.full((b, hq, sq, 1), float("nan"), device="cuda", dtype=torch.float32)
        amax_buf = torch.full((1, 1, 1, 1), float("nan"), device="cuda", dtype=torch.float32)
        io_dt = cudnn.data_type.FP8_E4M3 if in_dtype == torch.float8_e4m3fn else cudnn.data_type.FP8_E5M2
        g = cudnn.pygraph(
            io_data_type=io_dt,
            intermediate_data_type=cudnn.data_type.FLOAT,
            compute_data_type=cudnn.data_type.FLOAT,
        )
        tq, tk, tv = g.tensor_like(qb), g.tensor_like(kb), g.tensor_like(vb)
        sfq_t, sfk_t, sfv_t = (mx._sf_tensor(g, op.sf_dims) for op in (q_op, k_op, v_op))
        to, ts, tamax = g.sdpa_mxfp8(
            q=tq,
            k=tk,
            v=tv,
            descale_q=sfq_t,
            descale_k=sfk_t,
            descale_v=sfv_t,
            generate_stats=True,
            attn_scale=d**-0.5,
            use_causal_mask=True,
        )
        to.set_output(True).set_dim([b, hq, sq, d]).set_stride(list(ob.stride())).set_data_type(cudnn.data_type.BFLOAT16)
        ts.set_output(True).set_dim([b, hq, sq, 1]).set_stride(list(lseb.stride())).set_data_type(cudnn.data_type.FLOAT)
        tamax.set_output(True).set_dim([1, 1, 1, 1]).set_stride([1, 1, 1, 1]).set_data_type(cudnn.data_type.FLOAT)
        g.validate()
        g.build_operation_graph()
        g.create_execution_plans([cudnn.heur_mode.A])
        mx._select_engine(g, _MXFP8, pack_gqa=False, split_kv=1)
        g.check_support()
        g.build_plans()
        _identity(g, _MXFP8, "prefill_d512_mxfp8", 1)
        compiled = g._compiled_plans[g._plan_index]._compiled
        api = inspect.getclosurevars(compiled.default_stream).nonlocals["api"]
        assert api._persistent_ctas(qb.device) == cap
        ws = torch.empty(max(g.get_workspace_size(), 1), dtype=torch.uint8, device="cuda")
        vp = {
            tq: qb,
            tk: kb,
            tv: vb,
            sfq_t: q_op.sf,
            sfk_t: k_op.sf,
            sfv_t: v_op.sf,
            to: ob,
            ts: lseb,
            tamax: amax_buf,
        }
        launch = lambda: g.execute(vp, ws)
        launch()
        assert torch.isfinite(ob_storage).all() and torch.isfinite(lseb).all() and torch.isfinite(amax_buf).all()
        o_ref, lse_ref = mx._ref(q_op.dequant, k_op.dequant, v_op.dequant, scale=d**-0.5, is_causal=True)
        mx._check(mx._RunResult(ob, o_ref, in_dtype, amax_buf, lseb.squeeze(-1), lse_ref), d_qk=d)
        outputs = {"o": ob_storage, "lse": lseb, "amax_o": amax_buf}

    _verify_launch_grid(launch, blocks, f"sm120-d512-{body}-{in_dtype}")
    assert_warm_stress(
        StressCase(
            name=f"sm120-d512-{body}-{in_dtype}",
            launch=launch,
            outputs=outputs,
            thread_blocks=blocks,
            refills_per_launch=units // blocks,
        ),
    )
