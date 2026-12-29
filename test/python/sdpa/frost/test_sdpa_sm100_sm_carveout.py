# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SM100 / SM103 FROST SDPA forward ``sm_count`` (SM carve-out) unit, grid-census,
serialization, and hardware co-residency tests (issue #3322)."""

from __future__ import annotations

from dataclasses import replace
import math
import os
import subprocess
import sys
import types
from types import SimpleNamespace

import pytest
import torch

import cudnn
from cudnn._pygraph import _effective_sm_budget
from cudnn.frost import compiled_cache
from cudnn.frost import device as frost_device
from cudnn.sdpa import graph_analyzer as ga
from cudnn.sdpa.fwd import engines as fwd_engines
from frost_test_utils import _SM, requires_dsl, requires_pre_rubin_blackwell


def _record_grids(launch):
    """Return non-memset/memcpy CUDA kernel grids recorded via CUPTI, or None if unavailable."""
    from launch_records import kernel_records

    launch_error = None

    def checked():
        nonlocal launch_error
        try:
            launch()
            torch.cuda.synchronize()
        except Exception as exc:
            launch_error = exc
            raise

    try:
        records = kernel_records(checked)
    except Exception:  # noqa: BLE001 -- CUPTI unavailable on this box
        if launch_error is not None:
            raise launch_error
        return None
    kernels = [r for r in records if all(tok not in r.name.lower() for tok in ("memset", "memcpy"))]
    if not kernels or any(r.grid is None for r in kernels):
        return None
    return [(r.name, tuple(r.grid)) for r in kernels]


def _pack_thd(seqlens: list[int], h: int, d: int, dtype: torch.dtype, device="cuda", scale: float = 0.25):
    total = sum(seqlens)
    cap = max(total, len(seqlens) * max(seqlens))
    buf = (torch.randn(cap, h, d, device=device, dtype=torch.float32) * scale).to(dtype)
    cu = torch.tensor([0] + list(torch.cumsum(torch.tensor(seqlens), dim=0).tolist()), device=device, dtype=torch.int32)
    return buf, cu


# =============================================================================
# 1. Host / CPU unit tests: budget scopes, cache keys, and cluster-aware gating
# =============================================================================


@pytest.mark.L0
@pytest.mark.cpu_only_test
def test_build_sm_budget_nesting_normalization_and_partition_clamp(monkeypatch):
    import cudnn._device as dev_mod

    monkeypatch.setattr(frost_device, "device_info", lambda ordinal: SimpleNamespace(sm_count=148))
    monkeypatch.setattr(dev_mod, "device_info", lambda ordinal: SimpleNamespace(sm_count=148))

    assert frost_device.build_scope_sm_budget() is None
    assert frost_device.multiprocessor_count(0) == 148

    with frost_device.build_sm_budget(74):
        assert frost_device.build_scope_sm_budget() == 74
        assert frost_device.multiprocessor_count(0) == 74
        with frost_device.build_sm_budget(32):
            assert frost_device.build_scope_sm_budget() == 32
            assert frost_device.multiprocessor_count(0) == 32
        assert frost_device.build_scope_sm_budget() == 74
        # Budget exceeding physical SMs clamps to physical SMs
        with frost_device.build_sm_budget(200):
            assert frost_device.multiprocessor_count(0) == 148
        # Non-positive / None clears any outer budget inside the nested scope
        with frost_device.build_sm_budget(0):
            assert frost_device.build_scope_sm_budget() is None
            assert frost_device.multiprocessor_count(0) == 148
        assert frost_device.build_scope_sm_budget() == 74
    assert frost_device.build_scope_sm_budget() is None
    assert frost_device.multiprocessor_count(0) == 148

    assert _effective_sm_budget(None, 0) is None
    assert _effective_sm_budget(0, 0) is None
    assert _effective_sm_budget(-1, 0) is None
    assert _effective_sm_budget(148, 0) is None
    assert _effective_sm_budget(200, 0) is None
    assert _effective_sm_budget(74, 0) == 74

    part = SimpleNamespace(device=0, sm_count=64, is_whole_device=False, context=1234)
    with frost_device.build_partition(part):
        assert frost_device.multiprocessor_count(0) == 64
        with frost_device.build_sm_budget(40):
            assert frost_device.multiprocessor_count(0) == 40
        with frost_device.build_sm_budget(96):
            assert frost_device.multiprocessor_count(0) == 64


@pytest.mark.L0
@pytest.mark.cpu_only_test
def test_planning_scope_keeps_sm_count_inside_build_device(monkeypatch):
    import cudnn._device as dev_mod

    monkeypatch.setattr(dev_mod, "device_info", lambda ordinal: SimpleNamespace(sm_count=148))
    g = cudnn.pygraph(sm_count=36)
    with frost_device.build_device(0):
        with g._planning_scope():
            assert frost_device.build_scope_sm_budget() == 36
        assert frost_device.build_scope_sm_budget() is None
    g_full = cudnn.pygraph(sm_count=148)
    with frost_device.build_device(0):
        with g_full._planning_scope():
            assert frost_device.build_scope_sm_budget() is None


@pytest.mark.L0
@pytest.mark.cpu_only_test
def test_compiled_cache_memo_key_separates_sm_budget(monkeypatch):
    calls = []
    fake_cute = types.SimpleNamespace(compile=lambda fn, *a, **kw: calls.append(len(calls)) or object())
    monkeypatch.setitem(sys.modules, "cutlass", types.SimpleNamespace(cute=fake_cute))
    monkeypatch.setitem(sys.modules, "cutlass.cute", fake_cute)
    monkeypatch.setenv(compiled_cache._ENV_DISABLE, "1")
    monkeypatch.setattr(compiled_cache, "_MEMO", {})
    monkeypatch.setattr(compiled_cache, "_memo_device", lambda: (0, 0))

    with frost_device.build_sm_budget(None):
        a = compiled_cache.compile_cached(lambda: None, cache_key="k", options="--enable-tvm-ffi")
    with frost_device.build_sm_budget(74):
        b = compiled_cache.compile_cached(lambda: None, cache_key="k", options="--enable-tvm-ffi")
    with frost_device.build_sm_budget(74):
        assert compiled_cache.compile_cached(lambda: None, cache_key="k", options="--enable-tvm-ffi") is b
    assert a is not b and len(calls) == 2
    assert {k[-1] for k in compiled_cache._MEMO} == {None, 74}

    with frost_device.build_sm_budget(None):
        pa = compiled_cache.compile_cached(lambda: None, cache_key="kp", options="--enable-tvm-ffi", portable=True)
    with frost_device.build_sm_budget(74):
        pb = compiled_cache.compile_cached(lambda: None, cache_key="kp", options="--enable-tvm-ffi", portable=True)
    assert pa is pb and len(calls) == 3


@pytest.mark.L0
@pytest.mark.cpu_only_test
def test_deserialize_seeds_nonportable_kernel_under_green_stream_partition_and_budget(tmp_path, monkeypatch):
    """Restoring a non-portable kernel (e.g. D192 half THD) built with ``sm_count=96`` on a 64-SM
    green stream scopes both the handle's stream partition and ``sm_count`` so ``seed_entry``
    matches ``min(64, 96) == 64`` instead of comparing against ``96``."""
    import json as _json
    import cudnn._device as dev_mod
    import cudnn._plan_serdes as ps

    monkeypatch.setenv("CUDNN_FRONTEND_COMPILED_CACHE", str(tmp_path / "cache"))
    monkeypatch.setenv(compiled_cache._ENV_DISABLE, "0")
    monkeypatch.setattr(dev_mod, "device_info", lambda ordinal: SimpleNamespace(sm_count=148))
    monkeypatch.setattr(frost_device, "device_info", lambda ordinal: SimpleNamespace(sm_count=148))
    monkeypatch.setattr(frost_device, "resolve_device", lambda device=None: 0 if device is None else int(device))

    part_64 = SimpleNamespace(device=0, context=777, sm_count=64, is_whole_device=False)
    part_148 = SimpleNamespace(device=0, context=None, sm_count=148, is_whole_device=True)
    monkeypatch.setattr(dev_mod, "execution_partition", lambda stream, ordinal: part_64 if stream == 4242 else part_148)

    def _fake_manifest(device=None, portable=False):
        d = frost_device.resolve_device(device)
        m = {"schema": compiled_cache._SCHEMA, "cudnn_frontend": "test"}
        if portable:
            m["tier"] = "portable"
        else:
            m["sm_count"] = str(frost_device.multiprocessor_count(d))
        return m

    monkeypatch.setattr(compiled_cache, "environment_manifest", _fake_manifest)
    notes = []
    monkeypatch.setattr(ps, "_rebuild", lambda graph, header, handle, enforce_precompiled, seeded_note: notes.append(seeded_note))

    def _make_blob():
        payload = b"nonportable_cubin_bytes"
        header = {
            "format": ps.FORMAT,
            "graph": {"graph_kwargs": {"sm_count": 96}},
            "kernels": [
                {
                    "environment": {"schema": compiled_cache._SCHEMA, "cudnn_frontend": "test", "sm_count": "64"},
                    "entry": "a" * 24,
                    "record": {"schema": compiled_cache._SCHEMA},
                    "offset": 0,
                    "size": len(payload),
                }
            ],
        }
        h_bytes = _json.dumps(header).encode("utf-8")
        return ps.MAGIC + ps._LEN.pack(len(h_bytes)) + h_bytes + payload

    green_handle = SimpleNamespace(device=SimpleNamespace(ordinal=0), stream=4242)
    whole_handle = SimpleNamespace(device=SimpleNamespace(ordinal=0), stream=0)

    # Whole-device stream sees min(148, 96) == 96 != 64, rejecting the 64-SM non-portable artifact.
    ps.deserialize(cudnn.pygraph(), _make_blob(), handle=whole_handle, enforce_precompiled=True)
    assert notes[-1].startswith("0 of the blob's 1 kernels match"), notes[-1]

    # Same handle on the 64-SM green stream sees min(64, 96) == 64 == 64 and seeds the kernel.
    ps.deserialize(cudnn.pygraph(), _make_blob(), handle=green_handle, enforce_precompiled=True)
    assert notes[-1].startswith("1 of the blob's 1 kernels match"), notes[-1]

    # Handle-less restore while the caller's current stream is the 64-SM green stream also seeds it.
    monkeypatch.setenv("CUDNN_FRONTEND_COMPILED_CACHE", str(tmp_path / "cache_ambient"))
    monkeypatch.setattr(frost_device, "current_device", lambda: 0)
    monkeypatch.setattr("cudnn._pygraph._current_stream", lambda ordinal: 4242)
    ps.deserialize(cudnn.pygraph(), _make_blob(), handle=None, enforce_precompiled=True)
    assert notes[-1].startswith("1 of the blob's 1 kernels match"), notes[-1]


@pytest.mark.L0
@pytest.mark.cpu_only_test
def test_sm100_mismatch_declines_nonpersistent_split_and_undersized_cga(monkeypatch):
    monkeypatch.setattr(fwd_engines, "cutedsl_state", lambda: (True, ("nvidia-cutlass-dsl", "4.9.0")))
    monkeypatch.setattr(fwd_engines, "cutedsl_too_old", lambda version: False)
    monkeypatch.setattr(fwd_engines, "cutedsl_arch_requirement_error", lambda cc: None)
    monkeypatch.setattr(fwd_engines, "cutedsl_compiler_requirement_error", lambda cc: None)
    monkeypatch.setattr(frost_device, "dsl_target_error", lambda: None)

    by_name = {spec.name: spec for spec in fwd_engines.ENGINE_SPECS}
    d128_half = by_name["sdpa_fwd_sm100_d128_multi_q"]
    d128_single = by_name["sdpa_fwd_sm100_d128_single_q"]
    d256_half = by_name["sdpa_fwd_sm100_d256_lookahead"]
    d512_role = by_name["sdpa_fwd_sm100_d512_role_split"]
    d512_mxfp8 = by_name["sdpa_fwd_sm100_d512_mxfp8_slice_recompute"]

    assert d128_half.capabilities.sm_carveout_mode == "persistent_thd"
    assert d128_single.capabilities.sm_carveout_mode == "persistent_thd"
    assert d256_half.capabilities.sm_carveout_mode == "persistent_thd"
    assert d512_role.capabilities.sm_carveout_mode == "persistent_thd"
    assert d512_mxfp8.capabilities.sm_carveout_mode == ""

    base_facts = ga.SdpaGraphFacts(
        b=2,
        h_q=8,
        h_kv=8,
        s_q=512,
        s_kv=512,
        d_qk=128,
        d_v=128,
        dtype=cudnn.data_type.BFLOAT16,
        dtype_o=cudnn.data_type.BFLOAT16,
        uniform_dtype=True,
        uniform_qo_dtype=True,
        uniform_out_dtype=True,
        dense_layout=True,
        bshd_layout=True,
        packed_layout=True,
        device_cc=(10, 3),
        device_sm_count=74,
        sm_carveout=(74, 148),
        thd=False,
        padded=False,
    )
    # 1. Dense non-persistent graph is declined under sm_carveout on persistent_thd engine
    reason_dense = fwd_engines.mismatch(d128_half.capabilities, base_facts)
    assert reason_dense is not None and "sm_count" in reason_dense

    # 2. THD unsplit is admitted at sm_carveout=(74, 148)
    thd_facts = replace(base_facts, thd=True, padded=True)
    assert fwd_engines.mismatch(d128_half.capabilities, thd_facts) is None

    # 3. THD with split_kv > 1 is declined under sm_carveout
    reason_split = fwd_engines.mismatch(d128_single.capabilities, thd_facts, fwd_engines.SdpaFwdKnobs(cga=1, split_kv=2))
    assert reason_split is not None and "split" in reason_split.lower()

    # 4. cga=2-only engine (sdpa_fwd_sm100_d256_lookahead) declines sm_count=1, admits sm_count=2
    d256_thd_1sm = replace(thd_facts, d_qk=256, d_v=256, device_sm_count=1, sm_carveout=(1, 148))
    d256_thd_2sm = replace(thd_facts, d_qk=256, d_v=256, device_sm_count=2, sm_carveout=(2, 148))
    reason_cga2 = fwd_engines.mismatch(d256_half.capabilities, d256_thd_1sm)
    assert reason_cga2 is not None and "cluster" in reason_cga2.lower() and "sm_count" in reason_cga2
    assert fwd_engines.mismatch(d256_half.capabilities, d256_thd_2sm) is None

    # 5. cga in {1, 2} MHA engine (sdpa_fwd_sm100_d128_multi_q) admits sm_count=1 at cga=1, declines cga=2
    d128_thd_1sm = replace(thd_facts, device_sm_count=1, sm_carveout=(1, 148))
    assert fwd_engines.mismatch(d128_half.capabilities, d128_thd_1sm) is None
    assert fwd_engines.mismatch(d128_half.capabilities, d128_thd_1sm, fwd_engines.SdpaFwdKnobs(cga=1, split_kv=1)) is None
    reason_d128_cga2 = fwd_engines.mismatch(d128_half.capabilities, d128_thd_1sm, fwd_engines.SdpaFwdKnobs(cga=2, split_kv=1))
    assert reason_d128_cga2 is not None and "cluster" in reason_d128_cga2.lower()

    # 6. cga=4-only engine (sdpa_fwd_sm100_d512_role_split) declines sm_count=3, admits sm_count=4
    d512_thd_3sm = replace(thd_facts, d_qk=512, d_v=512, device_sm_count=3, sm_carveout=(3, 148))
    d512_thd_4sm = replace(thd_facts, d_qk=512, d_v=512, device_sm_count=4, sm_carveout=(4, 148))
    reason_cga4 = fwd_engines.mismatch(d512_role.capabilities, d512_thd_3sm)
    assert reason_cga4 is not None and "cluster" in reason_cga4.lower()
    assert fwd_engines.mismatch(d512_role.capabilities, d512_thd_4sm) is None


# =============================================================================
# 2. GPU Grid-Census & Numerical Equivalence Tests (Half, Paged, FP8, MXFP8)
# =============================================================================


def _build_and_run_half_thd(seqlens_q, seqlens_kv, h_q, h_kv, d_qk, d_v, q_buf, k_buf, v_buf, cu_q, cu_kv, sm_count):
    b = len(seqlens_q)
    max_sq = max(seqlens_q)
    max_skv = max(seqlens_kv)
    total_q = sum(seqlens_q)
    o_buf = torch.full((q_buf.shape[0], h_q, d_v), float("nan"), device="cuda", dtype=torch.bfloat16)
    stats_buf = torch.full((total_q, h_q), float("nan"), device="cuda", dtype=torch.float32)
    cu_q_64 = cu_q.to(torch.int64)
    cu_kv_64 = cu_kv.to(torch.int64)
    qo_off = (cu_q_64 * (h_q * d_qk)).view(b + 1, 1, 1, 1)
    o_off = (cu_q_64 * (h_q * d_v)).view(b + 1, 1, 1, 1)
    k_off = (cu_kv_64 * (h_kv * d_qk)).view(b + 1, 1, 1, 1)
    v_off = (cu_kv_64 * (h_kv * d_v)).view(b + 1, 1, 1, 1)
    st_off = (cu_q_64 * h_q).view(b + 1, 1, 1, 1)

    g = cudnn.pygraph(
        io_data_type=cudnn.data_type.BFLOAT16,
        intermediate_data_type=cudnn.data_type.FLOAT,
        compute_data_type=cudnn.data_type.FLOAT,
        sm_count=sm_count,
    )
    q_t = g.tensor(dim=[b, h_q, max_sq, d_qk], stride=[max_sq * h_q * d_qk, d_qk, h_q * d_qk, 1], data_type=cudnn.data_type.BFLOAT16)
    k_t = g.tensor(dim=[b, h_kv, max_skv, d_qk], stride=[max_skv * h_kv * d_qk, d_qk, h_kv * d_qk, 1], data_type=cudnn.data_type.BFLOAT16)
    v_t = g.tensor(dim=[b, h_kv, max_skv, d_v], stride=[max_skv * h_kv * d_v, d_v, h_kv * d_v, 1], data_type=cudnn.data_type.BFLOAT16)
    cu_q_v = cu_q.view(b + 1, 1, 1, 1)
    cu_kv_v = cu_kv.view(b + 1, 1, 1, 1)
    cu_q_t = g.tensor_like(cu_q_v)
    cu_kv_t = g.tensor_like(cu_kv_v)
    qo_off_t = g.tensor_like(qo_off)
    o_off_t = g.tensor_like(o_off)
    k_off_t = g.tensor_like(k_off)
    v_off_t = g.tensor_like(v_off)
    st_off_t = g.tensor_like(st_off)
    q_t.set_ragged_offset(qo_off_t)
    k_t.set_ragged_offset(k_off_t)
    v_t.set_ragged_offset(v_off_t)

    o_t, stats_t = g.sdpa(
        q=q_t,
        k=k_t,
        v=v_t,
        generate_stats=True,
        attn_scale=1.0 / math.sqrt(d_qk),
        use_causal_mask=True,
        use_padding_mask=True,
        cu_seq_len_q=cu_q_t,
        cu_seq_len_kv=cu_kv_t,
    )
    o_t.set_output(True).set_dim([b, h_q, max_sq, d_v]).set_stride([max_sq * h_q * d_v, d_v, h_q * d_v, 1]).set_data_type(cudnn.data_type.BFLOAT16)
    o_t.set_ragged_offset(o_off_t)
    stats_t.set_output(True).set_dim([b, h_q, max_sq, 1]).set_stride([max_sq * h_q, 1, h_q, 1]).set_data_type(cudnn.data_type.FLOAT)
    stats_t.set_ragged_offset(st_off_t)

    g.validate()
    g.build_operation_graph()
    g.create_execution_plans([cudnn.heur_mode.A])
    frost_idx = next((i for i, p in enumerate(g._plans) if g._engine_for(p) is not None), None)
    assert frost_idx is not None, f"Expected a FROST plan for D={d_qk}x{d_v} sm_count={sm_count}, got plans={g._plans}"
    g.select_plan(frost_idx)
    g.build_plans()
    ws = torch.empty(max(g.get_workspace_size(), 1), device="cuda", dtype=torch.uint8)
    vp = {
        q_t: q_buf,
        k_t: k_buf,
        v_t: v_buf,
        o_t: o_buf,
        stats_t: stats_buf,
        cu_q_t: cu_q_v,
        cu_kv_t: cu_kv_v,
        qo_off_t: qo_off,
        o_off_t: o_off,
        k_off_t: k_off,
        v_off_t: v_off,
        st_off_t: st_off,
    }
    g.execute(vp, ws)
    torch.cuda.synchronize()
    grids = _record_grids(lambda: g.execute(vp, ws))
    return g, o_buf[:total_q].clone(), stats_buf[:total_q].clone(), grids


@pytest.mark.L0
@requires_dsl
@requires_pre_rubin_blackwell
@pytest.mark.parametrize("d_qk,d_v", [(128, 128), (192, 128), (256, 256), (512, 512)])
def test_sm100_half_thd_carveout_grid_and_numerics(d_qk, d_v):
    torch.manual_seed(42)
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    seqlens = [640, 512, 768, 384, 640, 512]
    h_q, h_kv = 16, 4
    q_buf, cu_q = _pack_thd(seqlens, h_q, d_qk, torch.bfloat16)
    k_buf, cu_kv = _pack_thd(seqlens, h_kv, d_qk, torch.bfloat16)
    v_buf, _ = _pack_thd(seqlens, h_kv, d_v, torch.bfloat16)

    _, o_ref, st_ref, _ = _build_and_run_half_thd(seqlens, seqlens, h_q, h_kv, d_qk, d_v, q_buf, k_buf, v_buf, cu_q, cu_kv, sm_count=None)

    budgets = [16, sms // 2, sms - 1]
    if (d_qk, d_v) in ((128, 128), (192, 128), (256, 256)):
        budgets.append(2)  # 1 cluster of cga=2
    elif (d_qk, d_v) == (512, 512):
        budgets.append(4)  # 1 cluster of cga=4

    for budget in budgets:
        g, o_carve, st_carve, launches = _build_and_run_half_thd(seqlens, seqlens, h_q, h_kv, d_qk, d_v, q_buf, k_buf, v_buf, cu_q, cu_kv, sm_count=budget)
        assert g.selected_engine is not None and g.selected_engine.honors_sm_count
        torch.testing.assert_close(o_carve, o_ref, atol=0, rtol=0)
        torch.testing.assert_close(st_carve, st_ref, atol=0, rtol=0)
        if launches is not None:
            for kname, grid in launches:
                ctas = math.prod(grid)
                assert 1 <= ctas <= budget, f"{kname} launched grid={grid} ({ctas} CTAs) > sm_count={budget}"

    # Also verify sm_count=1 boundary on MHA D128 Half THD (where single-CTA cga=1 is supported!)
    if (d_qk, d_v) == (128, 128):
        q_mha, cu_mha = _pack_thd([256, 384], 8, 128, torch.bfloat16)
        k_mha, _ = _pack_thd([256, 384], 8, 128, torch.bfloat16)
        v_mha, _ = _pack_thd([256, 384], 8, 128, torch.bfloat16)
        _, o_mha_ref, st_mha_ref, _ = _build_and_run_half_thd([256, 384], [256, 384], 8, 8, 128, 128, q_mha, k_mha, v_mha, cu_mha, cu_mha, sm_count=None)
        g1, o_mha_1, st_mha_1, launches_1 = _build_and_run_half_thd([256, 384], [256, 384], 8, 8, 128, 128, q_mha, k_mha, v_mha, cu_mha, cu_mha, sm_count=1)
        assert g1.selected_engine is not None and g1.selected_engine.honors_sm_count
        torch.testing.assert_close(o_mha_1, o_mha_ref, atol=0, rtol=0)
        torch.testing.assert_close(st_mha_1, st_mha_ref, atol=0, rtol=0)
        if launches_1 is not None:
            for kname, grid in launches_1:
                assert math.prod(grid) == 1, f"{kname} launched grid={grid} > sm_count=1"


@pytest.mark.L0
@requires_dsl
@requires_pre_rubin_blackwell
def test_sm100_half_paged_thd_and_env_overrides_respect_budget(monkeypatch):
    """Paged-KV THD (where multi-wave THD_INITIAL_WAVES / 2*resident expansion and paged_thd_split_choice
    normally fire) and FROST_THD_CLUSTERS debug override must stay unsplit and strictly clamped <= sm_count."""
    torch.manual_seed(7)
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    budget = 24
    monkeypatch.setenv("FROST_THD_CLUSTERS", "999")

    b, h_q, h_kv, d = 1, 32, 8, 128
    seqlens_q = [1025]
    seqlens_kv = [2048]
    page_size = 128
    pages_per_seq = seqlens_kv[0] // page_size
    num_pages = pages_per_seq + 4

    q_buf, cu_q = _pack_thd(seqlens_q, h_q, d, torch.bfloat16)
    k_pool = (torch.randn(num_pages, h_kv, page_size, d, device="cuda") * 0.25).to(torch.bfloat16)
    v_pool = (torch.randn(num_pages, h_kv, page_size, d, device="cuda") * 0.25).to(torch.bfloat16)
    page_table = torch.arange(pages_per_seq, device="cuda", dtype=torch.int32).view(1, 1, pages_per_seq, 1)
    seq_kv = torch.tensor(seqlens_kv, device="cuda", dtype=torch.int32).view(1, 1, 1, 1)
    cu_q_v = cu_q.view(b + 1, 1, 1, 1)
    qo_off = (cu_q.to(torch.int64) * (h_q * d)).view(b + 1, 1, 1, 1)
    st_off = (cu_q.to(torch.int64) * h_q).view(b + 1, 1, 1, 1)

    def run_paged(sm_c):
        o_buf = torch.full_like(q_buf, float("nan"))
        st_buf = torch.full((seqlens_q[0], h_q), float("nan"), device="cuda", dtype=torch.float32)
        g = cudnn.pygraph(
            io_data_type=cudnn.data_type.BFLOAT16,
            intermediate_data_type=cudnn.data_type.FLOAT,
            compute_data_type=cudnn.data_type.FLOAT,
            sm_count=sm_c,
        )
        q_t = g.tensor(dim=[b, h_q, seqlens_q[0], d], stride=[seqlens_q[0] * h_q * d, d, h_q * d, 1], data_type=cudnn.data_type.BFLOAT16)
        k_t = g.tensor_like(k_pool)
        v_t = g.tensor_like(v_pool)
        pt_k = g.tensor_like(page_table)
        pt_v = g.tensor_like(page_table)
        cu_q_t = g.tensor_like(cu_q_v)
        skv_t = g.tensor_like(seq_kv)
        qo_off_t = g.tensor_like(qo_off)
        st_off_t = g.tensor_like(st_off)
        q_t.set_ragged_offset(qo_off_t)
        o_t, st_t = g.sdpa(
            q=q_t,
            k=k_t,
            v=v_t,
            generate_stats=True,
            attn_scale=1.0 / math.sqrt(d),
            use_causal_mask_bottom_right=True,
            use_padding_mask=True,
            cu_seq_len_q=cu_q_t,
            seq_len_kv=skv_t,
            paged_attention_k_table=pt_k,
            paged_attention_v_table=pt_v,
            paged_attention_max_seq_len_kv=seqlens_kv[0],
        )
        o_t.set_output(True).set_dim([b, h_q, seqlens_q[0], d]).set_stride([seqlens_q[0] * h_q * d, d, h_q * d, 1]).set_data_type(cudnn.data_type.BFLOAT16)
        o_t.set_ragged_offset(qo_off_t)
        st_t.set_output(True).set_dim([b, h_q, seqlens_q[0], 1]).set_stride([seqlens_q[0] * h_q, 1, h_q, 1]).set_data_type(cudnn.data_type.FLOAT)
        st_t.set_ragged_offset(st_off_t)
        g.validate()
        g.build_operation_graph()
        g.create_execution_plans([cudnn.heur_mode.A])
        frost_idx = next(i for i, p in enumerate(g._plans) if g._engine_for(p) is not None)
        g.select_plan(frost_idx)
        g.build_plans()
        ws = torch.empty(max(g.get_workspace_size(), 1), device="cuda", dtype=torch.uint8)
        vp = {
            q_t: q_buf,
            k_t: k_pool,
            v_t: v_pool,
            pt_k: page_table,
            pt_v: page_table,
            cu_q_t: cu_q_v,
            skv_t: seq_kv,
            qo_off_t: qo_off,
            st_off_t: st_off,
            o_t: o_buf,
            st_t: st_buf,
        }
        g.execute(vp, ws)
        torch.cuda.synchronize()
        launches = _record_grids(lambda: g.execute(vp, ws))
        return o_buf[: seqlens_q[0]].clone(), st_buf[: seqlens_q[0]].clone(), launches

    monkeypatch.delenv("FROST_THD_CLUSTERS", raising=False)
    o_ref, st_ref, _ = run_paged(None)
    monkeypatch.setenv("FROST_THD_CLUSTERS", "999")
    o_c, st_c, launches = run_paged(budget)
    torch.testing.assert_close(o_c, o_ref, atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(st_c, st_ref, atol=1e-3, rtol=1e-3)
    if launches is not None:
        for kname, grid in launches:
            assert 1 <= math.prod(grid) <= budget <= sms, f"{kname} launched {grid} > budget {budget}"


@pytest.mark.L0
@requires_dsl
@requires_pre_rubin_blackwell
@pytest.mark.parametrize("d_qk,d_v", [(128, 128), (192, 128), (256, 256)])
def test_sm100_fp8_and_mxfp8_thd_carveout(d_qk, d_v):
    """Per-tensor FP8 and block-scaled MXFP8 THD plans both honor sm_count and preserve exact outputs."""
    from mxfp8_test_reference import _cdiv, _quantize_seq

    torch.manual_seed(19)
    budget = 20
    seqlens = [384, 512, 256, 512]
    b = len(seqlens)
    total = sum(seqlens)
    max_s = max(seqlens)
    h_q, h_kv = 8, 8

    # --- 1. Per-tensor FP8 THD ---
    q_f8, cu_q = _pack_thd(seqlens, h_q, d_qk, torch.float8_e4m3fn)
    k_f8, cu_kv = _pack_thd(seqlens, h_kv, d_qk, torch.float8_e4m3fn)
    v_f8, _ = _pack_thd(seqlens, h_kv, d_v, torch.float8_e4m3fn)
    one = torch.ones((1, 1, 1, 1), device="cuda", dtype=torch.float32)
    cu_q_v = cu_q.view(b + 1, 1, 1, 1)
    cu_kv_v = cu_kv.view(b + 1, 1, 1, 1)
    cu_q_64 = cu_q.to(torch.int64)
    cu_kv_64 = cu_kv.to(torch.int64)
    qo_off = (cu_q_64 * (h_q * d_qk)).view(b + 1, 1, 1, 1)
    o_off = (cu_q_64 * (h_q * d_v)).view(b + 1, 1, 1, 1)
    k_off = (cu_kv_64 * (h_kv * d_qk)).view(b + 1, 1, 1, 1)
    v_off = (cu_kv_64 * (h_kv * d_v)).view(b + 1, 1, 1, 1)
    st_off = (cu_q_64 * h_q).view(b + 1, 1, 1, 1)

    def run_pt_fp8(sm_c):
        o_buf = torch.full((q_f8.shape[0], h_q, d_v), float("nan"), device="cuda", dtype=torch.bfloat16)
        st_buf = torch.full((b * max_s, h_q), float("nan"), device="cuda", dtype=torch.float32)
        amax_buf = torch.zeros((1, 1, 1, 1), device="cuda", dtype=torch.float32)
        g = cudnn.pygraph(
            io_data_type=cudnn.data_type.FP8_E4M3,
            intermediate_data_type=cudnn.data_type.FLOAT,
            compute_data_type=cudnn.data_type.FLOAT,
            sm_count=sm_c,
        )
        q_t = g.tensor(dim=[b, h_q, max_s, d_qk], stride=[max_s * h_q * d_qk, d_qk, h_q * d_qk, 1], data_type=cudnn.data_type.FP8_E4M3)
        k_t = g.tensor(dim=[b, h_kv, max_s, d_qk], stride=[max_s * h_kv * d_qk, d_qk, h_kv * d_qk, 1], data_type=cudnn.data_type.FP8_E4M3)
        v_t = g.tensor(dim=[b, h_kv, max_s, d_v], stride=[max_s * h_kv * d_v, d_v, h_kv * d_v, 1], data_type=cudnn.data_type.FP8_E4M3)
        dq_t, dk_t, dv_t, ds_t, ss_t, so_t = [g.tensor_like(one) for _ in range(6)]
        cu_q_t = g.tensor_like(cu_q_v)
        cu_kv_t = g.tensor_like(cu_kv_v)
        qo_ot, o_ot, k_ot, v_ot, st_ot = [g.tensor_like(x) for x in (qo_off, o_off, k_off, v_off, st_off)]
        q_t.set_ragged_offset(qo_ot)
        k_t.set_ragged_offset(k_ot)
        v_t.set_ragged_offset(v_ot)
        o_t, st_t, _, amax_t = g.sdpa_fp8(
            q=q_t,
            k=k_t,
            v=v_t,
            descale_q=dq_t,
            descale_k=dk_t,
            descale_v=dv_t,
            descale_s=ds_t,
            scale_s=ss_t,
            scale_o=so_t,
            generate_stats=True,
            attn_scale=1.0 / math.sqrt(d_qk),
            use_causal_mask=True,
            use_padding_mask=True,
            cu_seq_len_q=cu_q_t,
            cu_seq_len_kv=cu_kv_t,
        )
        o_t.set_output(True).set_dim([b, h_q, max_s, d_v]).set_stride([max_s * h_q * d_v, d_v, h_q * d_v, 1]).set_data_type(cudnn.data_type.BFLOAT16)
        o_t.set_ragged_offset(o_ot)
        st_t.set_output(True).set_dim([b, h_q, max_s, 1]).set_stride([max_s * h_q, 1, h_q, 1]).set_data_type(cudnn.data_type.FLOAT)
        st_t.set_ragged_offset(st_ot)
        amax_t.set_output(True).set_dim([1, 1, 1, 1]).set_stride([1, 1, 1, 1]).set_data_type(cudnn.data_type.FLOAT)
        g.validate()
        g.build_operation_graph()
        g.create_execution_plans([cudnn.heur_mode.A])
        frost_idx = next(i for i, p in enumerate(g._plans) if g._engine_for(p) is not None)
        g.select_plan(frost_idx)
        g.build_plans()
        ws = torch.empty(max(g.get_workspace_size(), 1), device="cuda", dtype=torch.uint8)
        vp = {
            q_t: q_f8,
            k_t: k_f8,
            v_t: v_f8,
            dq_t: one,
            dk_t: one,
            dv_t: one,
            ds_t: one,
            ss_t: one,
            so_t: one,
            cu_q_t: cu_q_v,
            cu_kv_t: cu_kv_v,
            qo_ot: qo_off,
            o_ot: o_off,
            k_ot: k_off,
            v_ot: v_off,
            st_ot: st_off,
            o_t: o_buf,
            st_t: st_buf,
            amax_t: amax_buf,
        }
        g.execute(vp, ws)
        torch.cuda.synchronize()
        launches = _record_grids(lambda: g.execute(vp, ws))
        return o_buf[:total].clone(), st_buf[:total].clone(), amax_buf.clone(), launches

    o_ref, st_ref, am_ref, _ = run_pt_fp8(None)
    o_c, st_c, am_c, launches = run_pt_fp8(budget)
    torch.testing.assert_close(o_c, o_ref, atol=0, rtol=0)
    torch.testing.assert_close(st_c, st_ref, atol=0, rtol=0)
    torch.testing.assert_close(am_c, am_ref, atol=1e-5, rtol=1e-5)
    if launches is not None:
        for kname, grid in launches:
            assert 1 <= math.prod(grid) <= budget, f"FP8 {kname} launched {grid} > budget {budget}"

    # --- 2. Block-scaled MXFP8 THD ---
    q_parts, k_parts, v_parts = [], [], []
    sfq_parts, sfk_parts, sfv_parts = [], [], []
    for sl in seqlens:
        q8, _, sfq = _quantize_seq(torch.randn(1, h_q, sl, d_qk, device="cuda") * 0.5, h_q, sl, d_qk, torch.float8_e4m3fn, columnwise=False)
        k8, _, sfk = _quantize_seq(torch.randn(1, h_kv, sl, d_qk, device="cuda") * 0.5, h_kv, sl, d_qk, torch.float8_e4m3fn, columnwise=False)
        v8, _, sfv = _quantize_seq(torch.randn(1, h_kv, sl, d_v, device="cuda") * 0.5, h_kv, sl, d_v, torch.float8_e4m3fn, columnwise=True)
        q_parts.append(q8.squeeze(0).permute(1, 0, 2))
        k_parts.append(k8.squeeze(0).permute(1, 0, 2))
        v_parts.append(v8.squeeze(0).permute(1, 0, 2))
        sfq_parts.append(sfq)
        sfk_parts.append(sfk)
        sfv_parts.append(sfv)

    q_pk = torch.cat(q_parts, dim=0).contiguous()
    k_pk = torch.cat(k_parts, dim=0).contiguous()
    v_pk = torch.cat(v_parts, dim=0).contiguous()

    def _dense_cap(pk, h, d):
        stor = torch.zeros((b * max_s, h, d), device="cuda", dtype=pk.dtype)
        stor[: pk.shape[0]] = pk
        return stor

    q_mx = _dense_cap(q_pk, h_q, d_qk)
    k_mx = _dense_cap(k_pk, h_kv, d_qk)
    v_mx = _dense_cap(v_pk, h_kv, d_v)
    sf_q = torch.cat(sfq_parts, dim=1).contiguous()
    sf_k = torch.cat(sfk_parts, dim=1).contiguous()
    sf_v = torch.cat(sfv_parts, dim=1).contiguous()
    sq_pad = _cdiv(max_s, 128) * 128
    dqk_sc = _cdiv(_cdiv(d_qk, 32), 4) * 4
    dv_pad = _cdiv(_cdiv(d_v, 32), 4) * 4 * 32
    v_tile_rows = _cdiv(max_s, 128) * 4

    def _sf_tensor(g, dims):
        return g.tensor(
            dim=list(dims),
            stride=[dims[1] * dims[2] * dims[3], dims[2] * dims[3], dims[3], 1],
            data_type=cudnn.data_type.FP8_E8M0,
            reordering_type=cudnn.tensor_reordering.F8_128x4,
        )

    def run_mxfp8(sm_c):
        o_buf = torch.full((b * max_s, h_q, d_v), float("nan"), device="cuda", dtype=torch.bfloat16)
        st_buf = torch.full((b * max_s, h_q), float("nan"), device="cuda", dtype=torch.float32)
        amax_buf = torch.zeros((1, 1, 1, 1), device="cuda", dtype=torch.float32)
        g = cudnn.pygraph(
            io_data_type=cudnn.data_type.FP8_E4M3,
            intermediate_data_type=cudnn.data_type.FLOAT,
            compute_data_type=cudnn.data_type.FLOAT,
            sm_count=sm_c,
        )
        q_t = g.tensor(dim=[b, h_q, max_s, d_qk], stride=[max_s * h_q * d_qk, d_qk, h_q * d_qk, 1], data_type=cudnn.data_type.FP8_E4M3)
        k_t = g.tensor(dim=[b, h_kv, max_s, d_qk], stride=[max_s * h_kv * d_qk, d_qk, h_kv * d_qk, 1], data_type=cudnn.data_type.FP8_E4M3)
        v_t = g.tensor(dim=[b, h_kv, max_s, d_v], stride=[max_s * h_kv * d_v, d_v, h_kv * d_v, 1], data_type=cudnn.data_type.FP8_E4M3)
        sfq_t = _sf_tensor(g, (b, h_q, sq_pad, dqk_sc))
        sfk_t = _sf_tensor(g, (b, h_kv, sq_pad, dqk_sc))
        sfv_t = _sf_tensor(g, (b, h_kv, v_tile_rows, dv_pad))
        cu_q_t = g.tensor_like(cu_q_v)
        cu_kv_t = g.tensor_like(cu_kv_v)
        qo_ot, o_ot, k_ot, v_ot, st_ot = [g.tensor_like(x) for x in (qo_off, o_off, k_off, v_off, st_off)]
        q_t.set_ragged_offset(qo_ot)
        k_t.set_ragged_offset(k_ot)
        v_t.set_ragged_offset(v_ot)
        o_t, st_t, amax_t = g.sdpa_mxfp8(
            q=q_t,
            k=k_t,
            v=v_t,
            descale_q=sfq_t,
            descale_k=sfk_t,
            descale_v=sfv_t,
            generate_stats=True,
            attn_scale=1.0 / math.sqrt(d_qk),
            use_causal_mask=True,
            use_padding_mask=True,
            cu_seq_len_q=cu_q_t,
            cu_seq_len_kv=cu_kv_t,
        )
        o_t.set_output(True).set_dim([b, h_q, max_s, d_v]).set_stride([max_s * h_q * d_v, d_v, h_q * d_v, 1]).set_data_type(cudnn.data_type.BFLOAT16)
        o_t.set_ragged_offset(o_ot)
        st_t.set_output(True).set_dim([b, h_q, max_s, 1]).set_stride([max_s * h_q, 1, h_q, 1]).set_data_type(cudnn.data_type.FLOAT)
        st_t.set_ragged_offset(st_ot)
        amax_t.set_output(True).set_dim([1, 1, 1, 1]).set_stride([1, 1, 1, 1]).set_data_type(cudnn.data_type.FLOAT)
        g.validate()
        g.build_operation_graph()
        g.create_execution_plans([cudnn.heur_mode.A])
        frost_idx = next(i for i, p in enumerate(g._plans) if g._engine_for(p) is not None)
        g.select_plan(frost_idx)
        g.build_plans()
        ws = torch.empty(max(g.get_workspace_size(), 1), device="cuda", dtype=torch.uint8)
        vp = {
            q_t: q_mx,
            k_t: k_mx,
            v_t: v_mx,
            sfq_t: sf_q,
            sfk_t: sf_k,
            sfv_t: sf_v,
            cu_q_t: cu_q_v,
            cu_kv_t: cu_kv_v,
            qo_ot: qo_off,
            o_ot: o_off,
            k_ot: k_off,
            v_ot: v_off,
            st_ot: st_off,
            o_t: o_buf,
            st_t: st_buf,
            amax_t: amax_buf,
        }
        g.execute(vp, ws)
        torch.cuda.synchronize()
        launches = _record_grids(lambda: g.execute(vp, ws))
        return o_buf[:total].clone(), st_buf[:total].clone(), amax_buf.clone(), launches

    o_mx_ref, st_mx_ref, am_mx_ref, _ = run_mxfp8(None)
    o_mx_c, st_mx_c, am_mx_c, mx_launches = run_mxfp8(budget)
    torch.testing.assert_close(o_mx_c, o_mx_ref, atol=0, rtol=0)
    torch.testing.assert_close(st_mx_c, st_mx_ref, atol=0, rtol=0)
    torch.testing.assert_close(am_mx_c, am_mx_ref, atol=1e-5, rtol=1e-5)
    if mx_launches is not None:
        for kname, grid in mx_launches:
            assert 1 <= math.prod(grid) <= budget, f"MXFP8 {kname} launched {grid} > budget {budget}"


# =============================================================================
# 3. Precompiled Serialization Round-Trip & Silicon Co-Residency Overlap Proof
# =============================================================================


@pytest.mark.L0
@requires_dsl
@requires_pre_rubin_blackwell
def test_sm100_carveout_serialize_deserialize_precompiled_roundtrip(tmp_path):
    """A carved-out plan serialized with ``include_kernels=True`` deserializes in a fresh
    subprocess with ``enforce_precompiled=True``, preserves ``sm_count``, and launches ``<= budget`` CTAs."""
    blob_path = tmp_path / "carved_plan.bin"
    cache_src = tmp_path / "cache_src"
    cache_dst = tmp_path / "cache_dst"
    cache_src.mkdir()
    cache_dst.mkdir()

    budget = 28
    script = r"""
import json, math, os, sys, torch, cudnn
from launch_records import kernel_records

mode, blob_path, budget = sys.argv[1], sys.argv[2], int(sys.argv[3])
torch.manual_seed(101)
seqlens = [512, 384, 640, 256]
b, h_q, h_kv, d = len(seqlens), 16, 4, 128
max_s, total = max(seqlens), sum(seqlens)
q_buf = (torch.randn(b * max_s, h_q, d, device="cuda") * 0.25).to(torch.bfloat16)
k_buf = (torch.randn(b * max_s, h_kv, d, device="cuda") * 0.25).to(torch.bfloat16)
v_buf = (torch.randn(b * max_s, h_kv, d, device="cuda") * 0.25).to(torch.bfloat16)
cu = torch.tensor([0, 512, 896, 1536, 1792], device="cuda", dtype=torch.int32).view(b + 1, 1, 1, 1)
cu64 = cu.to(torch.int64)
qo_off = cu64 * (h_q * d)
kv_off = cu64 * (h_kv * d)
st_off = cu64 * h_q
o_buf = torch.zeros_like(q_buf)
st_buf = torch.zeros((b * max_s, h_q), device="cuda", dtype=torch.float32)

if mode == "serialize":
    g = cudnn.pygraph(
        io_data_type=cudnn.data_type.BFLOAT16,
        intermediate_data_type=cudnn.data_type.FLOAT,
        compute_data_type=cudnn.data_type.FLOAT,
        sm_count=budget,
    )
    q_t = g.tensor(dim=[b, h_q, max_s, d], stride=[max_s * h_q * d, d, h_q * d, 1], data_type=cudnn.data_type.BFLOAT16, uid=1)
    k_t = g.tensor(dim=[b, h_kv, max_s, d], stride=[max_s * h_kv * d, d, h_kv * d, 1], data_type=cudnn.data_type.BFLOAT16, uid=2)
    v_t = g.tensor(dim=[b, h_kv, max_s, d], stride=[max_s * h_kv * d, d, h_kv * d, 1], data_type=cudnn.data_type.BFLOAT16, uid=3)
    cu_q_t = g.tensor(dim=[b + 1, 1, 1, 1], stride=[1, 1, 1, 1], data_type=cudnn.data_type.INT32, uid=4)
    cu_kv_t = g.tensor(dim=[b + 1, 1, 1, 1], stride=[1, 1, 1, 1], data_type=cudnn.data_type.INT32, uid=5)
    qo_ot = g.tensor(dim=[b + 1, 1, 1, 1], stride=[1, 1, 1, 1], data_type=cudnn.data_type.INT64, uid=6)
    kv_ot = g.tensor(dim=[b + 1, 1, 1, 1], stride=[1, 1, 1, 1], data_type=cudnn.data_type.INT64, uid=7)
    st_ot = g.tensor(dim=[b + 1, 1, 1, 1], stride=[1, 1, 1, 1], data_type=cudnn.data_type.INT64, uid=8)
    q_t.set_ragged_offset(qo_ot)
    k_t.set_ragged_offset(kv_ot)
    v_t.set_ragged_offset(kv_ot)
    o_t, st_t = g.sdpa(
        q=q_t,
        k=k_t,
        v=v_t,
        generate_stats=True,
        attn_scale=d**-0.5,
        use_causal_mask=True,
        use_padding_mask=True,
        cu_seq_len_q=cu_q_t,
        cu_seq_len_kv=cu_kv_t,
    )
    o_t.set_output(True).set_dim([b, h_q, max_s, d]).set_stride([max_s * h_q * d, d, h_q * d, 1]).set_data_type(cudnn.data_type.BFLOAT16).set_uid(9).set_ragged_offset(qo_ot)
    st_t.set_output(True).set_dim([b, h_q, max_s, 1]).set_stride([max_s * h_q, 1, h_q, 1]).set_data_type(cudnn.data_type.FLOAT).set_uid(10).set_ragged_offset(st_ot)
    g.validate()
    g.build_operation_graph()
    g.create_execution_plans([cudnn.heur_mode.A])
    frost_idx = next(i for i, p in enumerate(g._plans) if g._engine_for(p) is not None)
    g.select_plan(frost_idx)
    g.build_plans()
    blob = bytes(g.serialize(include_kernels=True))
    open(blob_path, "wb").write(blob)
    ws = torch.empty(max(g.get_workspace_size(), 1), device="cuda", dtype=torch.uint8)
    g.execute({1: q_buf, 2: k_buf, 3: v_buf, 4: cu, 5: cu, 6: qo_off, 7: kv_off, 8: st_off, 9: o_buf, 10: st_buf}, ws)
    torch.cuda.synchronize()
    torch.save({"o": o_buf[:total].cpu(), "st": st_buf[:total].cpu()}, blob_path + ".pt")
    print("SERIALIZED_OK")
else:
    g = cudnn.pygraph()
    g.deserialize(open(blob_path, "rb").read(), enforce_precompiled=True)
    assert g._cpp_graph_kwargs.get("sm_count") == budget, f"Expected sm_count={budget}, got {g._cpp_graph_kwargs}"
    ws = torch.empty(max(g.get_workspace_size(), 1), device="cuda", dtype=torch.uint8)
    vp = {1: q_buf, 2: k_buf, 3: v_buf, 4: cu, 5: cu, 6: qo_off, 7: kv_off, 8: st_off, 9: o_buf, 10: st_buf}
    g.execute(vp, ws)
    torch.cuda.synchronize()
    launch_err = None

    def _run_checked():
        nonlocal launch_err
        try:
            g.execute(vp, ws)
            torch.cuda.synchronize()
        except BaseException as exc:
            launch_err = exc
            raise

    try:
        recs = kernel_records(_run_checked)
    except Exception:
        if launch_err is not None:
            raise launch_err
        recs = None
    if recs is None:
        grids = []
        grid_status = "GRID_CHECK_SKIPPED"
    else:
        grids = [math.prod(r.grid) for r in recs if r.grid is not None and all(tok not in r.name.lower() for tok in ("memset", "memcpy"))]
        if grids:
            assert max(grids) <= budget, f"Deserialized plan exceeded budget {budget}: {grids}"
            grid_status = "GRID_CHECK_OK"
        else:
            grid_status = "GRID_CHECK_SKIPPED"
    ref = torch.load(blob_path + ".pt")
    assert torch.equal(o_buf[:total].cpu(), ref["o"])
    assert torch.equal(st_buf[:total].cpu(), ref["st"])
    print("DESERIALIZED_OK", grid_status, json.dumps(grids))
"""
    script_file = tmp_path / "serdes_child.py"
    script_file.write_text(script)
    py_paths = [p for p in sys.path if p]
    if os.environ.get("PYTHONPATH"):
        py_paths.append(os.environ["PYTHONPATH"])
    base_env = dict(
        os.environ,
        CUDNN_FRONTEND_DISABLE_COMPILED_CACHE="0",
        PYTHONPATH=os.pathsep.join(py_paths),
    )

    p1 = subprocess.run(
        [sys.executable, str(script_file), "serialize", str(blob_path), str(budget)],
        env={**base_env, "CUDNN_FRONTEND_COMPILED_CACHE": str(cache_src)},
        capture_output=True,
        text=True,
    )
    assert p1.returncode == 0 and "SERIALIZED_OK" in p1.stdout, f"Serialize failed:\n{p1.stdout}\n{p1.stderr}"

    p2 = subprocess.run(
        [sys.executable, str(script_file), "deserialize", str(blob_path), str(budget)],
        env={**base_env, "CUDNN_FRONTEND_COMPILED_CACHE": str(cache_dst)},
        capture_output=True,
        text=True,
    )
    assert p2.returncode == 0 and "DESERIALIZED_OK" in p2.stdout, f"Deserialize failed:\n{p2.stdout}\n{p2.stderr}"


@pytest.mark.L0
@requires_dsl
@requires_pre_rubin_blackwell
def test_sm100_carveout_leaves_remaining_sms_free_for_concurrent_stream():
    """Real Blackwell silicon co-residency proof:
    - Launch a long multi-wave carved-out BF16 D128 THD SDPA at ``sm_count = sms // 2`` on Stream A.
    - Launch ``sms - budget - 2`` full-SMEM (1 CTA/SM) ``%globaltimer`` probe CTAs on Stream B.
    - Under ``sm_count = sms // 2``, Stream B's probe CTAs enter the unreserved SMs concurrently
      early in SDPA execution (``max(probe_starts) < s0 + 0.75 * span``).
    - Under ``sm_count = None``, SDPA occupies all physical SMs and serializes the probe past 75% of SDPA."""
    import ctypes
    from cuda.bindings import driver as cu
    from cuda.bindings import nvrtc

    def _ck(result):
        err, *rest = result
        assert int(err) == 0, f"CUDA driver/NVRTC error {err}"
        return rest[0] if len(rest) == 1 else rest

    props = torch.cuda.get_device_properties(0)
    sms = props.multi_processor_count
    if sms < 16:
        pytest.skip(f"Requires >= 16 SMs for meaningful co-residency test, got {sms}")
    cc_major, cc_minor = props.major, props.minor
    probe_smem = props.shared_memory_per_block_optin

    src = r"""
    extern "C" __global__ void delay_mark(unsigned long long* t, unsigned long long ns) {
        if (threadIdx.x == 0) {
            unsigned long long s, now;
            asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(s));
            do {
                asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
            } while (now - s < ns);
            *t = now;
        }
    }
    extern "C" __global__ void stamp(unsigned long long* t) {
        extern __shared__ char s[];
        if (threadIdx.x == 0) {
            unsigned long long g;
            asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(g));
            t[blockIdx.x] = g;
            s[0] = 1;
        }
    }
    extern "C" __global__ void mark(unsigned long long* t) {
        if (threadIdx.x == 0) {
            unsigned long long g;
            asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(g));
            *t = g;
        }
    }
    """
    torch.cuda.init()
    _ = torch.empty(1, device="cuda")
    prog = _ck(nvrtc.nvrtcCreateProgram(src.encode(), b"sm_probe.cu", 0, [], []))
    opts = [f"--gpu-architecture=sm_{cc_major}{cc_minor}".encode()]
    assert int(nvrtc.nvrtcCompileProgram(prog, len(opts), opts)[0]) == 0
    cubin = b" " * _ck(nvrtc.nvrtcGetCUBINSize(prog))
    _ck(nvrtc.nvrtcGetCUBIN(prog, cubin))
    mod = _ck(cu.cuModuleLoadData(cubin))
    fn_delay, fn_stamp, fn_mark = (_ck(cu.cuModuleGetFunction(mod, n)) for n in (b"delay_mark", b"stamp", b"mark"))
    _ck(cu.cuFuncSetAttribute(fn_stamp, cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, probe_smem))

    # Heavy multi-wave THD workload (~15-35 ms on B300)
    torch.manual_seed(2026)
    seqlens = [8192] * 16
    b, h_q, h_kv, d = len(seqlens), 32, 8, 128
    max_s, total = 8192, sum(seqlens)
    q_buf, cu_q = _pack_thd(seqlens, h_q, d, torch.bfloat16)
    k_buf, cu_kv = _pack_thd(seqlens, h_kv, d, torch.bfloat16)
    v_buf, _ = _pack_thd(seqlens, h_kv, d, torch.bfloat16)
    cu_q_v = cu_q.view(b + 1, 1, 1, 1)
    cu_kv_v = cu_kv.view(b + 1, 1, 1, 1)
    qo_off = (cu_q.to(torch.int64) * (h_q * d)).view(b + 1, 1, 1, 1)
    kv_off = (cu_kv.to(torch.int64) * (h_kv * d)).view(b + 1, 1, 1, 1)
    st_off = (cu_q.to(torch.int64) * h_q).view(b + 1, 1, 1, 1)

    budget = (sms // 4) * 2  # even cluster-aligned half-GPU budget (74 on 148-SM B300)
    probe_ctas = max(1, sms - budget - 2)

    def measure_overlap(sm_c):
        o_buf = torch.empty_like(q_buf)
        st_buf = torch.empty((total, h_q), device="cuda", dtype=torch.float32)
        g = cudnn.pygraph(
            io_data_type=cudnn.data_type.BFLOAT16,
            intermediate_data_type=cudnn.data_type.FLOAT,
            compute_data_type=cudnn.data_type.FLOAT,
            sm_count=sm_c,
        )
        q_t = g.tensor(dim=[b, h_q, max_s, d], stride=[max_s * h_q * d, d, h_q * d, 1], data_type=cudnn.data_type.BFLOAT16)
        k_t = g.tensor(dim=[b, h_kv, max_s, d], stride=[max_s * h_kv * d, d, h_kv * d, 1], data_type=cudnn.data_type.BFLOAT16)
        v_t = g.tensor(dim=[b, h_kv, max_s, d], stride=[max_s * h_kv * d, d, h_kv * d, 1], data_type=cudnn.data_type.BFLOAT16)
        cu_q_t = g.tensor_like(cu_q_v)
        cu_kv_t = g.tensor_like(cu_kv_v)
        qo_ot, kv_ot, st_ot = g.tensor_like(qo_off), g.tensor_like(kv_off), g.tensor_like(st_off)
        q_t.set_ragged_offset(qo_ot)
        k_t.set_ragged_offset(kv_ot)
        v_t.set_ragged_offset(kv_ot)
        o_t, st_t = g.sdpa(
            q=q_t,
            k=k_t,
            v=v_t,
            generate_stats=True,
            attn_scale=d**-0.5,
            use_padding_mask=True,
            cu_seq_len_q=cu_q_t,
            cu_seq_len_kv=cu_kv_t,
        )
        o_t.set_output(True).set_dim([b, h_q, max_s, d]).set_stride([max_s * h_q * d, d, h_q * d, 1]).set_data_type(cudnn.data_type.BFLOAT16).set_ragged_offset(
            qo_ot
        )
        st_t.set_output(True).set_dim([b, h_q, max_s, 1]).set_stride([max_s * h_q, 1, h_q, 1]).set_data_type(cudnn.data_type.FLOAT).set_ragged_offset(st_ot)
        g.validate()
        g.build_operation_graph()
        g.create_execution_plans([cudnn.heur_mode.A])
        frost_idx = next(i for i, p in enumerate(g._plans) if g._engine_for(p) is not None)
        g.select_plan(frost_idx)
        g.build_plans()
        ws = torch.empty(max(g.get_workspace_size(), 1), device="cuda", dtype=torch.uint8)
        vp = {
            q_t: q_buf,
            k_t: k_buf,
            v_t: v_buf,
            cu_q_t: cu_q_v,
            cu_kv_t: cu_kv_v,
            qo_ot: qo_off,
            kv_ot: kv_off,
            st_ot: st_off,
            o_t: o_buf,
            st_t: st_buf,
        }

        stream_a = torch.cuda.Stream()
        stream_b = torch.cuda.Stream()
        sdpa_t0 = torch.zeros(1, device="cuda", dtype=torch.int64)
        sdpa_t1 = torch.zeros(1, device="cuda", dtype=torch.int64)
        t_delay_end = torch.zeros(1, device="cuda", dtype=torch.int64)
        p_starts = torch.zeros(probe_ctas, device="cuda", dtype=torch.int64)
        ev_started = torch.cuda.Event()
        w0 = torch.cuda.Event(enable_timing=True)
        w1 = torch.cuda.Event(enable_timing=True)

        def launch_mark(buf, st):
            ptr = ctypes.c_void_p(buf.data_ptr())
            args = (ctypes.c_void_p * 1)(ctypes.addressof(ptr))
            _ck(cu.cuLaunchKernel(fn_mark, 1, 1, 1, 1, 1, 1, 0, st.cuda_stream, args, 0))

        def launch_delay(delay_ns):
            ptr = ctypes.c_void_p(t_delay_end.data_ptr())
            ns = ctypes.c_uint64(delay_ns)
            args = (ctypes.c_void_p * 2)(ctypes.addressof(ptr), ctypes.addressof(ns))
            _ck(cu.cuLaunchKernel(fn_delay, 1, 1, 1, 32, 1, 1, 0, stream_b.cuda_stream, args, 0))

        def launch_stamp():
            ptr = ctypes.c_void_p(p_starts.data_ptr())
            args = (ctypes.c_void_p * 1)(ctypes.addressof(ptr))
            _ck(cu.cuLaunchKernel(fn_stamp, probe_ctas, 1, 1, 32, 1, 1, probe_smem, stream_b.cuda_stream, args, 0))

        # Warmup and measure SDPA duration
        g.execute(vp, ws)
        torch.cuda.synchronize()
        w0.record()
        g.execute(vp, ws)
        w1.record()
        torch.cuda.synchronize()
        warmup_ns = int(w0.elapsed_time(w1) * 1e6)
        delay_ns = min(500_000, max(150_000, warmup_ns // 8))

        with torch.cuda.stream(stream_a):
            launch_mark(sdpa_t0, stream_a)
            ev_started.record(stream_a)
            g.execute(vp, ws)
            launch_mark(sdpa_t1, stream_a)
        stream_b.wait_event(ev_started)
        with torch.cuda.stream(stream_b):
            launch_delay(delay_ns)
            launch_stamp()
        torch.cuda.synchronize()

        s0 = int(sdpa_t0.item())
        s1 = int(sdpa_t1.item())
        td = int(t_delay_end.item())
        ps = sorted(int(x) for x in p_starts.cpu().tolist())
        span = max(1, s1 - s0)
        med_frac = (ps[len(ps) // 2] - s0) / span
        max_frac = (ps[-1] - s0) / span
        min_frac = (ps[0] - s0) / span
        return span / 1e6, s0, td, s1, ps, min_frac, med_frac, max_frac

    carved_ms, cs0, ctd, cs1, cps, c_min, c_med, c_max = measure_overlap(budget)
    full_ms, fs0, ftd, fs1, fps, f_min, f_med, f_max = measure_overlap(None)
    print(
        f"\nCo-residency silicon proof (SMS={sms}, budget={budget}, probe_ctas={probe_ctas}):\n"
        f"  sm_count={budget}: sdpa={carved_ms:.2f} ms, probe start min/med/max={c_min:.3f}/{c_med:.3f}/{c_max:.3f}x span\n"
        f"  sm_count=None: sdpa={full_ms:.2f} ms, probe start min/med/max={f_min:.3f}/{f_med:.3f}/{f_max:.3f}x span"
    )
    assert cs0 < ctd < cps[0] and cps[-1] < cs0 + (cs1 - cs0) * 3 // 4, (
        f"Carved-out SDPA (sm_count={budget}) did not leave {probe_ctas} SMs free for concurrent execution: "
        f"min={c_min:.3f}, med={c_med:.3f}, max={c_max:.3f}"
    )
    assert fps[0] > fs0 + (fs1 - fs0) * 3 // 4, (
        f"Full-GPU SDPA (sm_count=None) did not serialize probe past 75% of span ({full_ms:.2f} ms): " f"min={f_min:.3f}, med={f_med:.3f}"
    )
