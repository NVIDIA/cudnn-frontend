# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Public SM120 wide-head half records fix the body across rebuild, rebind and retained capture."""

import inspect
import math
import os

import cudnn
import pytest
import torch
from cudnn.frost.tile_dsl.constants import SCHED_NATURAL

from frost_test_utils import requires_blackwell_geforce, requires_dsl

pytestmark = [pytest.mark.L0, requires_dsl, requires_blackwell_geforce]

_NAME, _ID, _LEGACY_ID = "sdpa_fwd_sm120_d512_paired", 20526, 20505


def _graph(dq, dv, dtype, *, record=None, split=None, b=2, sq=97, skv=301):
    torch.manual_seed(5120 + dq)
    io = cudnn.data_type.BFLOAT16 if dtype == torch.bfloat16 else cudnn.data_type.HALF
    g = cudnn.pygraph(io_data_type=io, intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)
    bufs, tensors, vp = {}, {}, {}
    for name, heads, seq, dim in (("q", 8, sq, dq), ("k", 2, skv, dq), ("v", 2, skv, dv), ("o", 8, sq, dv)):
        raw = torch.randn(b, seq, heads, dim, dtype=dtype, device="cuda") * 0.4
        if name == "o":
            bufs["o_storage"] = raw
        bufs[name] = raw.transpose(1, 2)
        if name != "o":
            tensors[name] = g.tensor_like(bufs[name], name=name)
            vp[tensors[name]] = bufs[name]
    o, lse = g.sdpa(q=tensors["q"], k=tensors["k"], v=tensors["v"], attn_scale=dq**-0.5, generate_stats=True, use_causal_mask=True)
    o.set_output(True).set_dim(bufs["o"].shape).set_stride(bufs["o"].stride())
    bufs["lse"] = torch.full((b, 8, sq, 1), float("nan"), device="cuda")
    lse.set_output(True).set_data_type(cudnn.data_type.FLOAT).set_dim(bufs["lse"].shape).set_stride(bufs["lse"].stride())
    tensors.update(o=o, lse=lse)
    vp[o], vp[lse] = bufs["o"], bufs["lse"]
    g.validate()
    g.build_operation_graph()
    if record is None:
        g.create_execution_plans([cudnn.heur_mode.A])
        index = next(i for i in range(len(g.plans)) if g.get_plan_name_at_index(i).startswith(_NAME))
        if split is not None:
            engine_id, knobs = g.get_engine_and_knobs_at_index(index)
            if split > 1:
                # The unsplit heuristic can choose LPT_L2 on GB10. Split-KV uses the NATURAL grid's batch axis.
                knobs = {**knobs, cudnn.knob_type.SCHED_POLICY: SCHED_NATURAL}
            g.create_execution_plan(engine_id, {**knobs, cudnn.knob_type.SPLIT_KV: split})
            index = len(g.plans) - 1
        g.select_plan(index)
    else:
        g.create_execution_plan(*record)
        g.select_plan(0)
    g.check_support()
    g.build_plans()
    ws = torch.empty(max(g.get_workspace_size(), 1), device="cuda", dtype=torch.uint8)
    return g, vp, ws, bufs, tensors


def _check(bufs):
    q, k, v = (bufs[n].double() for n in ("q", "k", "v"))
    group = q.shape[1] // k.shape[1]
    scores = q @ k.repeat_interleave(group, 1).transpose(-1, -2) / math.sqrt(q.shape[-1])
    s_q, s_kv = scores.shape[-2:]
    scores.masked_fill_(torch.ones(s_q, s_kv, dtype=torch.bool, device=scores.device).triu(1), -math.inf)
    torch.testing.assert_close(bufs["o"].double(), scores.softmax(-1) @ v.repeat_interleave(group, 1), atol=3e-3, rtol=2e-2)
    torch.testing.assert_close(bufs["lse"][..., 0].double(), scores.logsumexp(-1), atol=3e-4, rtol=3e-4)


@pytest.mark.parametrize("dims", [(512, 512), (576, 512), (384, 320), (568, 504)])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("split", [1, 3])
def test_public_record_rebuild_rebind_and_retained_capture(monkeypatch, dims, dtype, split):
    from cudnn.sdpa.fwd import heuristics

    g, vp, ws, bufs, tensors = _graph(*dims, dtype, split=split)
    record = g.get_engine_and_knobs_at_index(g._plan_index)
    assert record[0] == _ID and g.selected_engine.name == _NAME
    compiled = g._compiled_plans[g._plan_index]._compiled
    assert compiled.kernel_template == "prefill_d512_f16"
    metadata = compiled.implementation_config
    assert (metadata["query_tile"], metadata["kv_tile"], metadata["split_kv"]) == (64, 32, split)
    g.execute(vp, ws)
    _check(bufs)

    def forbidden(*args, **kwargs):
        raise AssertionError("explicit public replay consulted candidate selection")

    monkeypatch.setattr(heuristics, "recommend", forbidden)
    rebuilt, rvp, rws, rbufs, rtensors = _graph(*dims, dtype, record=record)
    assert rebuilt.get_engine_and_knobs_at_index(rebuilt._plan_index) == record
    assert rebuilt._compiled_plans[rebuilt._plan_index]._compiled.implementation_config == metadata

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    capture = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(capture, stream=stream):
            previous = torch.cuda.get_sync_debug_mode()
            torch.cuda.set_sync_debug_mode("error")
            try:
                rebuilt.execute(rvp, rws)
            finally:
                torch.cuda.set_sync_debug_mode(previous)
        torch.cuda.current_stream().wait_stream(stream)
        for scale in (0.5, 1.7):
            rbufs["v"].mul_(scale)
            rbufs["o"].fill_(float("nan"))
            rbufs["lse"].fill_(float("nan"))
            capture.replay()
            _check(rbufs)
    finally:
        capture.reset()

    # Eager execution rebinds caller storage independently of the retained capture's pointers.
    for name in ("q", "k", "v", "o", "lse"):
        rbufs[name] = rbufs[name].clone()
        rvp[rtensors[name]] = rbufs[name]
    rbufs["o"].fill_(float("nan"))
    rebuilt.execute(rvp, torch.empty_like(rws))
    _check(rbufs)


@pytest.mark.parametrize("dims", [(512, 512), (576, 512), (384, 320), (568, 504)])
def test_retired_legacy_record_is_declined_without_substitution(dims):
    g, *_ = _graph(*dims, torch.bfloat16)
    _, knobs = g.get_engine_and_knobs_at_index(g._plan_index)
    with pytest.raises((ValueError, RuntimeError, NotImplementedError), match="owned by"):
        _graph(*dims, torch.bfloat16, record=(_LEGACY_ID, knobs))


def test_padded_envelope_record_uses_the_explicit_owner():
    g, vp, ws, bufs, _ = _graph(384, 320, torch.bfloat16, record=(_ID, {}))
    assert g.selected_engine.name == _NAME
    assert g._compiled_plans[g._plan_index]._compiled.implementation_config is not None
    g.execute(vp, ws)
    _check(bufs)


def _verify_launch_grid(launch, expected_blocks: int, case_name: str) -> bool:
    """Verify the CUDA launch grid via launch_records.kernel_records when CUPTI records it."""
    from launch_records import kernel_records

    def report(text: str) -> None:
        try:
            import frost_routing

            frost_routing.measured(f"d512 warm stress launch grid {case_name}", text)
        except ImportError:
            pass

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
    except Exception as exc:  # noqa: BLE001 -- CUPTI unavailable on this box
        if launch_error is not None:
            if exc is launch_error:
                raise
            raise launch_error from exc
        report(f"unverified ({type(exc).__name__}: {exc})")
        return False
    kernels = [r for r in records if "memset" not in r.name.lower() and "memcpy" not in r.name.lower()]
    if not kernels:
        report("unverified (CUPTI recorded no kernels)")
        return False
    if any(r.grid is None for r in kernels):
        report("unverified (profiler trace omitted grid metadata)")
        return False
    grids = [r.grid for r in kernels]
    expected = [(expected_blocks, 1, 1)]
    assert grids == expected, f"expected launch grid {expected}, got {grids}"
    report(f"verified: {grids}")
    return True


@pytest.mark.gpu_exclusive
@pytest.mark.xdist_group("gpu_exclusive")
@pytest.mark.parametrize("mode", ["dense", "paged"])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_d512_slab_refill_warm_stress(mode, dtype):
    """Warm stress of the D512 Q-slab handoff to K/V refills across persistent CTAs (Rule 11)."""
    from cudnn.sdpa.fwd.api_dsl import SdpaFwdDslSm120, _device_sm_count
    from warm_stress import StressCase, assert_warm_stress

    forced = int(os.environ.get("FROST_THD_CTAS", "0"))
    per_sm = max(1, int(os.environ.get("FROST_THD_CTAS_PER_SM", "1")))
    cap = forced if forced > 0 else max(1, _device_sm_count(torch.device("cuda")) * per_sm)

    if mode == "dense":
        b = max(4, math.ceil(2 * cap / 32))
        g, vp, ws, bufs, _ = _graph(512, 512, dtype, split=1, b=b, sq=256, skv=1024)
        compiled = g._compiled_plans[g._plan_index]._compiled
        metadata = compiled.implementation_config
        assert (metadata["query_tile"], metadata["kv_tile"], metadata["split_kv"], metadata["pack_gqa"]) == (64, 32, 1, False)
        api = inspect.getclosurevars(compiled.default_stream).nonlocals["api"]
        assert api._persistent_ctas(bufs["q"].device) == cap
        units = b * 8 * (256 // 64)
        blocks = min(units, cap)
        assert units >= 2 * blocks
        launch = lambda: g.execute(vp, ws)
        launch()
        _check(bufs)
        outputs = {"o": bufs["o_storage"], "lse": bufs["lse"]}
        # Each persistent CTA handles at least units // blocks work units, handing off the Q slab once per unit.
        refills = units // blocks
    else:
        b, h, kh, sq, page, seq_kv, dq, dv = max(16, math.ceil(2 * cap / 8)), 8, 2, 64, 64, 512, 512, 512
        max_pages = seq_kv // page
        num_pages = b * max_pages
        torch.manual_seed(5632)
        q = (torch.randn(b, sq, h, dq, device="cuda", dtype=dtype) * 0.3).transpose(1, 2)
        k_pool = torch.randn(num_pages, kh, page, dq, device="cuda", dtype=dtype) * 0.3
        v_pool = torch.randn(num_pages, kh, page, dv, device="cuda", dtype=dtype) * 0.3
        o_storage = torch.full((b, sq, h, dv), float("nan"), device="cuda", dtype=dtype)
        o = o_storage.transpose(1, 2)
        lse = torch.full((b, h, sq), float("nan"), device="cuda", dtype=torch.float32)
        bt = torch.arange(num_pages, device="cuda", dtype=torch.int32).view(b, max_pages)
        ql = torch.full((b,), sq, device="cuda", dtype=torch.int32)
        kl = torch.full((b,), seq_kv, device="cuda", dtype=torch.int32)
        api = SdpaFwdDslSm120(
            q,
            k_pool,
            v_pool,
            o,
            sample_lse=lse,
            tile_m=64,
            tile_n=32,
            seq_q_lens_present=True,
            seq_kv_lens_present=True,
            pack_gqa=True,
            split_kv=1,
            is_causal=True,
            causal_bottom_right=True,
            paged_page_size=page,
            paged_max_seq_len_kv=seq_kv,
        )
        api.check_support()
        api.compile()
        assert api._k_mod.__file__.replace("\\", "/").endswith("/sm120/d512_f16_paired/kernel.py")
        assert api._k_mod.PARAMS.split_kv == 1 and api._k_mod.PARAMS.pack_gqa is True
        assert api._persistent_ctas(q.device) == cap
        ws = torch.empty(max(api.scratch_workspace_bytes(), 1), device="cuda", dtype=torch.uint8)
        units = b * kh * ((sq * (h // kh)) // 64)
        blocks = min(units, cap)
        assert units >= 2 * blocks
        launch = lambda: api.execute(q, k_pool, v_pool, o, lse_tensor=lse, seq_q_lens=ql, seq_kv_lens=kl, workspace=ws, block_table=bt)
        launch()
        # Check every fourth sequence against FP64 before comparing cold replay bytes.
        rep = h // kh
        for bi in range(0, b, 4):
            rows_k = k_pool[bt[bi]].permute(1, 0, 2, 3).reshape(kh, seq_kv, dq).double().repeat_interleave(rep, 0)
            rows_v = v_pool[bt[bi]].permute(1, 0, 2, 3).reshape(kh, seq_kv, dv).double().repeat_interleave(rep, 0)
            scores = q[bi].double() @ rows_k.transpose(-1, -2) / math.sqrt(dq)
            qr = torch.arange(sq, device="cuda")[:, None]
            kr = torch.arange(seq_kv, device="cuda")[None, :]
            scores.masked_fill_(kr > qr + (seq_kv - sq), -math.inf)
            ref = scores.softmax(-1) @ rows_v
            torch.testing.assert_close(o[bi].double(), ref, atol=3e-3, rtol=2e-2)
            torch.testing.assert_close(lse[bi].double(), scores.logsumexp(-1), atol=3e-4, rtol=3e-4)
        outputs = {"o": o_storage, "lse": lse}
        refills = units // blocks
    _verify_launch_grid(launch, blocks, f"sm120-d512-{mode}-{dtype}")
    assert_warm_stress(
        StressCase(
            name=f"sm120-d512-{mode}-{dtype}",
            launch=launch,
            outputs=outputs,
            thread_blocks=blocks,
            refills_per_launch=refills,
        ),
    )
