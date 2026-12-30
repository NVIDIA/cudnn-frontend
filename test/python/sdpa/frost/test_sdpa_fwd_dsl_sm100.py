# Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT

"""End-to-end tests for the FROST SM100 DSL SDPA-forward engines against a torch reference."""

import math
import os

from frost_test_utils import fp8_engine_names, half_engine_names, _is_plan_for

import pytest
import torch

from test_utils import torch_fork_set_rng

from cudnn.sdpa.fwd.engines import engine_name
from frost_test_utils import _SM, make_dense_stats, requires_blackwell, requires_dsl, _dsl_installed, run_sass_probe, forward_sass_probe_source


from frost_test_utils import select_engine as _select_ranked_engine

_D512_GRAPH_ARM = None


def _select_engine(graph, *args, **kwargs):
    """Keep default selection, with an explicit record for the role-split test arm."""
    plan = _select_ranked_engine(graph, *args, **kwargs)
    if _D512_GRAPH_ARM != "role_split" or not _is_plan_for(graph.get_plan_name_at_index(graph._plan_index), "sdpa_fwd_sm100_d512_2x2"):
        return plan
    import cudnn
    from cudnn.engines.manifest import family_for
    from cudnn.sdpa import graph_analyzer

    facts = graph._facts_for(graph_analyzer.analyze)
    if (facts.d_qk, facts.d_v) != (512, 512):
        return plan
    _, knobs = graph.get_engine_and_knobs_at_index(graph._plan_index)
    graph.create_execution_plan(family_for(graph).offered_ids()["sdpa_fwd_sm100_d512_role_split"], {**knobs, cudnn.knob_type.TILE_M: 128})
    graph.select_plan(graph.get_execution_plan_count() - 1)
    return graph.plans[graph._plan_index]


pytestmark = requires_blackwell


@pytest.mark.L0
@requires_dsl
class TestServiceRegisterRelease:
    from service_register_release_checks import test_sm100_service_register_release as _release

    test_service_register_release = staticmethod(_release)


# Feature tests admit the half implementations for their architecture; routing tests pin a concrete body.
# ``half_engine_names(_ARCH)`` defaults to arch="sm100", whose row stops at cc 10.6, so an
# unqualified pin fails on Rubin with "no plan for engine" for routing reasons
# that have nothing to do with the kernel.  Same shape as
# test_sdpa_fwd_fp8_sm100.py / test_sdpa_fwd_mxfp8_sm100.py.
_ARCH = "sm107" if _SM == 107 else "sm100"

# Features the Rubin f16 row DECLINES (it is a strict subset of its Blackwell
# counterpart -- see engines._sm107_spec).  These are capability declines the
# row states honestly, not kernel bugs: the graph is never served, so the test
# cannot run.  Flip each condition when the gap closes.
_skip_split_kv_on_rubin = pytest.mark.skipif(_SM == 107, reason="the ported Rubin f16 kernels wire no SplitHelpers (row: split_kv_supported=False)")
_skip_pack_gqa_on_rubin = pytest.mark.skipif(_SM == 107, reason="no PackGQA path in the ported Rubin f16 kernels (row: pack_gqas={False})")
# FULLY INVERTED 2026-09-09: every Rubin f16 flavor (d128 / d192x128 / d256 /
# d512) now serves THD, so the THD cases below run on BOTH arch lines and the
# `_skip_thd_on_rubin` marker is RETIRED rather than left as a no-op that reads
# like a live gate.  What the Rubin f16 row still declines is per-FEATURE --
# split-KV and PackGQA -- and those keep their own markers.


def _ref_sdpa(q, k, v, *, is_causal, scale):
    """Reference SDPA in fp32 (dense, top-left causal or none)."""
    q_ref, k_ref, v_ref = q.to(torch.float32), k.to(torch.float32), v.to(torch.float32)
    scores = torch.matmul(q_ref, k_ref.transpose(-1, -2)) * scale
    if is_causal:
        s_q, s_kv = q.shape[2], k.shape[2]
        i = torch.arange(s_q, device=q.device).view(s_q, 1)
        j = torch.arange(s_kv, device=q.device).view(1, s_kv)
        keep = j <= (i + (s_kv - s_q))
        scores = scores.masked_fill(~keep, float("-inf"))
    probs = torch.softmax(scores, dim=-1)
    return torch.matmul(probs, v_ref).to(q.dtype)


@pytest.mark.L0
@pytest.mark.parametrize("d", [512, 256, 128], ids=["dsv4_d512", "qwen_d256", "llama_d128"])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=["fp16", "bf16"])
@pytest.mark.parametrize("is_causal", [False, True], ids=["dense", "causal"])
@torch_fork_set_rng(seed=0)
def test_sdpa_fwd_dsl_sm100_graph_api(dtype, is_causal, d):
    try:
        import cudnn
        import cudnn.sdpa  # noqa: F401 — registers the FROST DSL engines
    except ImportError as e:
        pytest.skip(f"SM100 DSL engine not available: {e}")
    if not _dsl_installed():
        pytest.skip("cutlass/dsl not installed")

    b, h, s = 2, 8, 256
    device = "cuda"
    scale = 1.0 / math.sqrt(d)

    # BSHD-physical / BHSD-logical (transpose gives the strides the kernel expects).
    q_gpu = torch.randn(b, s, h, d, device=device, dtype=dtype).transpose(1, 2)
    k_gpu = torch.randn(b, s, h, d, device=device, dtype=dtype).transpose(1, 2)
    v_gpu = torch.randn(b, s, h, d, device=device, dtype=dtype).transpose(1, 2)
    o_gpu = torch.empty(b, s, h, d, device=device, dtype=dtype).transpose(1, 2)

    io_dtype = cudnn.data_type.HALF if dtype == torch.float16 else cudnn.data_type.BFLOAT16
    graph = cudnn.pygraph(
        io_data_type=io_dtype,
        intermediate_data_type=cudnn.data_type.FLOAT,
        compute_data_type=cudnn.data_type.FLOAT,
    )
    q = graph.tensor_like(q_gpu)
    k = graph.tensor_like(k_gpu)
    v = graph.tensor_like(v_gpu)
    o, _ = graph.sdpa(
        name="sdpa",
        q=q,
        k=k,
        v=v,
        generate_stats=False,
        attn_scale=scale,
        use_causal_mask=is_causal,
    )
    o.set_output(True).set_dim(q_gpu.shape).set_stride(q_gpu.stride())

    graph.validate()
    graph.build_operation_graph()
    graph.create_execution_plans([cudnn.heur_mode.A])
    _select_engine(graph, half_engine_names(_ARCH))
    graph.check_support()
    graph.build_plans()
    # Honest workspace: no Stats output, so the kernel compiles the LSE store
    # out (has_lse=False) — no dummy buffer exists at any level.
    assert graph.get_workspace_size() == 0

    workspace = torch.empty(max(graph.get_workspace_size(), 1), device=device, dtype=torch.uint8)
    graph.execute({q: q_gpu, k: k_gpu, v: v_gpu, o: o_gpu}, workspace)
    torch.cuda.synchronize()

    o_ref = _ref_sdpa(q_gpu, k_gpu, v_gpu, is_causal=is_causal, scale=scale)
    torch.testing.assert_close(o_gpu, o_ref, atol=5e-2, rtol=3e-2)


@pytest.mark.L0
@pytest.mark.skipif(_SM != 107, reason="the fused epilogue gate (O * sigmoid(G)) is served by the Rubin (sm107) d256 rows only")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=["fp16", "bf16"])
@pytest.mark.parametrize("is_causal", [False, True], ids=["dense", "causal"])
@torch_fork_set_rng(seed=0)
def test_sdpa_fwd_gate_tail_graph_api(dtype, is_causal):
    """Rubin graph-path e2e for the fused epilogue gate (PR-A): the 3-node tail
    ``sdpa(virtual O_v) -> sigmoid(G) -> mul(O_v, s)`` -- O_v, G and the final O
    all DECLARED (dim + stride) BSHD -- is recognised by the analyzer, claimed by
    ``sdpa_fwd_prefill_sm107`` at d=256, validated python-natively, and lowered
    onto the gated d256 kernel: the plan is the pinned Rubin f16 engine, the
    workspace stays 0 (no Stats, no scratch), and O matches the fp32 reference
    times sigmoid(G) at the shared tolerance."""
    import cudnn
    import cudnn.sdpa  # noqa: F401 — registers the FROST DSL engines
    from sdpa.helpers import note_frost_routing

    if not _dsl_installed():
        pytest.skip("cutlass/dsl not installed")

    b, h, s, d = 2, 8, 512, 256
    device = "cuda"
    scale = 1.0 / math.sqrt(d)
    q_gpu = torch.randn(b, s, h, d, device=device, dtype=dtype).transpose(1, 2)
    k_gpu = torch.randn(b, s, h, d, device=device, dtype=dtype).transpose(1, 2)
    v_gpu = torch.randn(b, s, h, d, device=device, dtype=dtype).transpose(1, 2)
    g_gpu = (torch.randn(b, s, h, d, device=device) * 2.0).to(dtype).transpose(1, 2)
    # Sentinel: an unclaimed / unwritten tile stays visible -- compared against the CAST value (inf in fp16;
    # bf16 rounds 1.5e30 to 1.4954e30, so the fp32 literal would never match and the check would be a no-op).
    o_gpu = torch.full((b, s, h, d), 1.5e30, device=device, dtype=torch.float32).to(dtype).transpose(1, 2)
    sentinel = o_gpu[0, 0, 0, 0].item()

    io_dtype = cudnn.data_type.HALF if dtype == torch.float16 else cudnn.data_type.BFLOAT16
    graph = cudnn.pygraph(io_data_type=io_dtype, intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)
    q, k, v, gate = (graph.tensor_like(t) for t in (q_gpu, k_gpu, v_gpu, g_gpu))
    o_v, _ = graph.sdpa(name="sdpa", q=q, k=k, v=v, generate_stats=False, attn_scale=scale, use_causal_mask=is_causal)
    # The virtual O_v must be DECLARED (the user contract behind the classic pre-validation); it is never bound.
    o_v.set_dim(q_gpu.shape).set_stride(q_gpu.stride())
    sig = graph.sigmoid(input=gate, name="sig")
    o = graph.mul(a=o_v, b=sig, name="gated")
    o.set_output(True).set_dim(q_gpu.shape).set_stride(q_gpu.stride())

    graph.validate()
    assert graph._lowered_graph is None, "the tail must validate python-natively"
    graph.build_operation_graph()
    graph.create_execution_plans([cudnn.heur_mode.A])
    _select_engine(graph, half_engine_names(_ARCH))
    graph.check_support()
    graph.build_plans()
    assert graph.selected_engine is not None and graph.selected_engine.name in half_engine_names(_ARCH)
    note_frost_routing(graph, label="sdpa-gate-tail")
    assert graph.get_workspace_size() == 0

    workspace = torch.empty(max(graph.get_workspace_size(), 1), device=device, dtype=torch.uint8)
    graph.execute({q: q_gpu, k: k_gpu, v: v_gpu, gate: g_gpu, o: o_gpu}, workspace)
    torch.cuda.synchronize()
    first = o_gpu.clone()
    graph.execute({q: q_gpu, k: k_gpu, v: v_gpu, gate: g_gpu, o: o_gpu}, workspace)  # two-launch trick
    torch.cuda.synchronize()
    assert torch.equal(o_gpu, first), "two-launch delta: a first-launch race"
    assert torch.isfinite(o_gpu.float()).all() and not (o_gpu == sentinel).any(), "unwritten (sentinel) or non-finite O cells"

    o_ref = _ref_sdpa(q_gpu, k_gpu, v_gpu, is_causal=is_causal, scale=scale).float() * torch.sigmoid(g_gpu.float())
    torch.testing.assert_close(o_gpu.float(), o_ref, atol=5e-2, rtol=3e-2)


# Feature coverage — mask / sink / GQA. _ref_sdpa_full below encodes the kernel's
# exact mask + sink semantics (masks OR-ed; sink = one extra softmax column, V=0).
_FLAVORS = [512, 256, 128, 64]
_FLAVOR_IDS = ["dsv4_d512", "qwen_d256", "llama_d128", "gptoss_d64"]
_DTYPES = [torch.float16, torch.bfloat16]
_DTYPE_IDS = ["fp16", "bf16"]

# --- the d512 2x2 twin arm --------------------------------------------------------------------------------------
# Every case of this file that can name the d512 flavor runs under BOTH values of api_dsl.D512_2X2 (default True since
# 2026-10-06): two_by_two lowers its d512 half plans onto sm100/d512_f16_2x2/kernel.py, role_split onto the 4x1 kernel
# (the same ids `-k "d512 or dsv4"` lists, suffixed -role_split / -two_by_two;
# conftest deselects the twin arm of the other flavors' cells).  Plans the twin declines (split_kv > 1 from the
# heuristics, PackGQA G=128) keep the role-split kernel under both arms; test_sdpa_fwd_d512_2x2_sm100.py asserts the
# served template on its own cells.
_D512_ARMS = ["role_split", "two_by_two"]


def _names_d512(metafunc) -> bool:
    name = metafunc.function.__name__
    if "d512" in name or "dsv4" in name:
        return True
    for mark in metafunc.definition.iter_markers("parametrize"):
        ids = mark.kwargs.get("ids") or ()
        if any(isinstance(i, str) and ("d512" in i or "dsv4" in i) for i in ids):
            return True
        for v in mark.args[1] if len(mark.args) > 1 else ():
            vals = v.values if hasattr(v, "values") else (v if isinstance(v, (tuple, list)) else (v,))
            if any(x == 512 for x in vals if isinstance(x, int)):
                return True
    return False


def pytest_generate_tests(metafunc):
    # A test module's hook is handed to pluggy's call_extra, which ignores hookimpl options (trylast / wrapper), so it runs
    # BEFORE pytest applies the function's own parametrize marks: the arm is the FIRST id component
    # ([two_by_two-fp16-dense-dsv4_d512]; `-k "(d512 or dsv4) and two_by_two"` selects the twin run).
    if "d512_arm" in metafunc.fixturenames and _names_d512(metafunc):
        metafunc.parametrize("d512_arm", _D512_ARMS, ids=_D512_ARMS, indirect=True)


@pytest.fixture(autouse=True)
def d512_arm(request, monkeypatch):
    """Both arms set api_dsl.D512_2X2 EXPLICITLY (the switch defaults to True since 2026-10-06): ``two_by_two`` -> mma_2x2=True
    on every eligible d512 half record (cc 10.0 lowers it onto sm100/d512_f16_2x2/kernel.py, cc 10.7 onto
    sm107/d512_f16_2x2/kernel.py); ``role_split`` -> the 4x1 kernel.  Unparametrized cases (no d512 in their name) keep the
    module default.  Added only to the d512-naming cases by pytest_generate_tests above."""
    from cudnn.sdpa.fwd import api_dsl

    arm = getattr(request, "param", None)
    if arm is not None:
        # Standalone and unmigrated architectures retain their switch. Exact
        # SM100 graph rows use the test-local explicit record above.
        monkeypatch.setitem(globals(), "_D512_GRAPH_ARM", arm)
        monkeypatch.setattr(api_dsl, "D512_2X2", arm == "two_by_two")
    yield


# Exact in fp16/bf16/fp32: pre-fills O/Stats storages in the THD harness so
# no-op paths (t_q == 0) can assert the buffers came back untouched.
_THD_SENTINEL = 2048.0


def _ref_sdpa_full(
    q, k, v, *, scale, is_causal=False, bottom_right=False, band_right=0, swa_window=None, seq_q_lens=None, seq_kv_lens=None, sinks=None, return_stats=False
):
    """fp32 reference matching the SM100 DSL kernel's mask + sink semantics.
    q/k/v are BHSD; GQA (h_q > h_kv) is handled by expanding K/V. Bottom-right
    anchors the diagonal at the per-batch (seq_len_q[b], seq_len_kv[b]) corner
    — the global (S_q, S_kv) when no lengths are given. With ``return_stats``
    also returns the (B, H_q, S_q) LSE — logsumexp over the masked scores
    (the sink joins as one extra column; fully-masked rows are -inf without
    one; rows at/past seq_len_q[b] are -inf even with one)."""
    b, h_q, s_q, _ = q.shape
    _, h_kv, s_kv, _ = v.shape
    dev = q.device
    g = h_q // h_kv
    k_ref = k.repeat_interleave(g, dim=1).float()
    v_ref = v.repeat_interleave(g, dim=1).float()
    scores = torch.matmul(q.float(), k_ref.transpose(-1, -2)) * scale

    q_lens = seq_q_lens.flatten().to(device=dev, dtype=torch.int64) if seq_q_lens is not None else torch.full((b,), s_q, dtype=torch.int64, device=dev)
    kv_lens = seq_kv_lens.flatten().to(device=dev, dtype=torch.int64) if seq_kv_lens is not None else torch.full((b,), s_kv, dtype=torch.int64, device=dev)
    i = torch.arange(s_q, device=dev).view(1, 1, s_q, 1)
    j = torch.arange(s_kv, device=dev).view(1, 1, 1, s_kv)
    diag = i + (kv_lens - q_lens).view(b, 1, 1, 1) if bottom_right else i
    dead_q = i >= q_lens.view(b, 1, 1, 1)
    masked = dead_q | (j >= kv_lens.view(b, 1, 1, 1))
    if is_causal:
        masked = masked | (j > diag + band_right)
    if swa_window is not None:
        masked = masked | (j < diag - swa_window)
    scores = scores.masked_fill(masked, float("-inf"))

    if sinks is not None:
        sink_col = sinks.view(1, h_q, 1, 1).float().expand(b, h_q, s_q, 1).to(dev)
        full_scores = torch.cat([scores, sink_col], dim=-1)
        probs = torch.softmax(full_scores, dim=-1)
        o = torch.matmul(probs[..., :s_kv], v_ref)
    else:
        full_scores = scores
        o = torch.matmul(torch.softmax(scores, dim=-1).nan_to_num(0.0), v_ref)
    if not return_stats:
        return o.to(q.dtype)
    lse = torch.logsumexp(full_scores, dim=-1)  # fully-masked rows -> -inf (sink-less)
    # Rows at/past seq_len_q[b] trim to -inf even with a sink.
    lse = lse.masked_fill(dead_q.squeeze(-1), float("-inf"))
    return o.to(q.dtype), lse


def _require_dsl():
    try:
        import cudnn  # noqa: F401
        import cudnn.sdpa  # noqa: F401 — registers the FROST DSL engines
    except ImportError as e:
        pytest.skip(f"SM100 DSL engine not available: {e}")
    if not _dsl_installed():
        pytest.skip("cutlass/dsl not installed")


def _bhsd(b, h, s, d, dtype, device="cuda"):
    """Random BHSD tensor with BSHD-physical strides (notebook convention)."""
    return torch.randn(b, s, h, d, device=device, dtype=dtype).transpose(1, 2)


def _run_dsl_graph(
    q_gpu,
    k_gpu,
    v_gpu,
    *,
    scale,
    dtype,
    sdpa_kwargs,
    seq_len_kv=None,
    seq_len_q=None,
    sink=None,
    pack_gqa=None,
    return_stats=False,
    stats_layout="contiguous",
    want_cga=None,
):
    """Build the graph, opt into the matching FROST DSL engine, execute, return O (BHSD).
    ``want_cga`` asserts the cluster width the heuristics led with for this graph."""
    import cudnn

    b, h_q, s_q, _ = q_gpu.shape
    d_v = v_gpu.shape[-1]
    o_gpu = torch.empty(b, s_q, h_q, d_v, device="cuda", dtype=dtype).transpose(1, 2)
    io = cudnn.data_type.HALF if dtype == torch.float16 else cudnn.data_type.BFLOAT16
    g = cudnn.pygraph(io_data_type=io, intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)
    q = g.tensor_like(q_gpu)
    k = g.tensor_like(k_gpu)
    v = g.tensor_like(v_gpu)
    kw = dict(name="sdpa", q=q, k=k, v=v, generate_stats=return_stats, attn_scale=scale)
    vp = {q: q_gpu, k: k_gpu, v: v_gpu}
    if seq_len_kv is not None:
        slk = g.tensor_like(seq_len_kv)
        kw["seq_len_kv"] = slk
        kw["use_padding_mask"] = True
        vp[slk] = seq_len_kv
        # padding_mask requires a seq_len_q companion; without a caller-provided
        # seq_len_q the kernel trims only KV (Q full).
        slq_t = seq_len_q if seq_len_q is not None else torch.full((b, 1, 1, 1), s_q, dtype=torch.int32, device="cuda")
        slq = g.tensor_like(slq_t)
        kw["seq_len_q"] = slq
        vp[slq] = slq_t
    if sink is not None:
        st = g.tensor_like(sink)
        kw["sink_token"] = st
        vp[st] = sink
    kw.update(sdpa_kwargs)
    o, stats = g.sdpa(**kw)
    o.set_output(True).set_dim(o_gpu.shape).set_stride(o_gpu.stride())
    stats_gpu = None
    if return_stats:
        assert stats is not None
        stats_gpu = make_dense_stats(b, h_q, s_q, stats_layout)
        stats.set_output(True).set_dim(stats_gpu.shape).set_stride(stats_gpu.stride()).set_data_type(cudnn.data_type.FLOAT)

    g.validate()
    g.build_operation_graph()
    g.create_execution_plans([cudnn.heur_mode.A])
    plan = _select_engine(g, half_engine_names(_ARCH), pack_gqa=pack_gqa)
    if want_cga is not None:
        assert plan.knobs.cga == want_cga, f"expected the heuristics to lead with cga={want_cga}; got {plan.knobs}"
    g.check_support()
    g.build_plans()
    vp[o] = o_gpu
    if stats_gpu is not None:
        vp[stats] = stats_gpu
    g.execute(vp, torch.empty(max(g.get_workspace_size(), 1), device="cuda", dtype=torch.uint8))
    torch.cuda.synchronize()
    if return_stats:
        return o_gpu, stats_gpu
    return o_gpu


def _check_dsl_sm100_strided_stats(d_qk, d_v, stats_use_log2=False):
    _require_dsl()
    b, h, s = 2, 4, 128
    dtype = torch.float16
    scale = 1.0 / math.sqrt(d_qk)
    q = _bhsd(b, h, s, d_qk, dtype)
    k = _bhsd(b, h, s, d_qk, dtype)
    v = _bhsd(b, h, s, d_v, dtype)

    sdpa_kwargs = dict(use_causal_mask=True, stats_use_log2=stats_use_log2)
    _, contiguous_stats = _run_dsl_graph(q, k, v, scale=scale, dtype=dtype, sdpa_kwargs=sdpa_kwargs, return_stats=True)
    o, strided_stats = _run_dsl_graph(q, k, v, scale=scale, dtype=dtype, sdpa_kwargs=sdpa_kwargs, return_stats=True, stats_layout="strided")
    o_ref, stats_ref = _ref_sdpa_full(q, k, v, scale=scale, is_causal=True, return_stats=True)
    if stats_use_log2:
        stats_ref = stats_ref * math.log2(math.e)
    torch.testing.assert_close(o, o_ref, atol=5e-2, rtol=3e-2)
    torch.testing.assert_close(strided_stats, contiguous_stats, atol=0, rtol=0)
    torch.testing.assert_close(strided_stats.squeeze(-1), stats_ref, atol=5e-2, rtol=3e-2)


@pytest.mark.L0
@pytest.mark.parametrize("stats_use_log2", [False, True], ids=["ln", "log2"])
@torch_fork_set_rng(seed=59)
def test_dsl_sm100_strided_stats(stats_use_log2):
    """The SM100 half L0 flavor writes permuted, gapped LSE directly, in either base."""
    _check_dsl_sm100_strided_stats(128, 128, stats_use_log2=stats_use_log2)


@pytest.mark.L1
@pytest.mark.parametrize(("d_qk", "d_v"), [(192, 128), (256, 256), (512, 512)], ids=["d192_d128", "d256", "d512"])
@pytest.mark.parametrize("stats_use_log2", [False, True], ids=["ln", "log2"])
@torch_fork_set_rng(seed=59)
def test_dsl_sm100_strided_stats_other_flavors(d_qk, d_v, stats_use_log2):
    """The remaining SM100 half flavors preserve dense Stats strides."""
    _check_dsl_sm100_strided_stats(d_qk, d_v, stats_use_log2=stats_use_log2)


@pytest.mark.L0
@pytest.mark.parametrize("dtype", _DTYPES, ids=_DTYPE_IDS)
@pytest.mark.parametrize("is_causal", [False, True], ids=["dense", "causal"])
@torch_fork_set_rng(seed=0)
def test_dsl_sm100_d192_d128(dtype, is_causal):
    """Native DSv3 MLA shape: Q/K use d_qk=192 while V/O use d_v=128."""
    _require_dsl()
    b, h, s = 2, 8, 256
    d_qk, d_v = 192, 128
    scale = 1.0 / math.sqrt(d_qk)
    q = _bhsd(b, h, s, d_qk, dtype)
    k = _bhsd(b, h, s, d_qk, dtype)
    v = _bhsd(b, h, s, d_v, dtype)

    o = _run_dsl_graph(q, k, v, scale=scale, dtype=dtype, sdpa_kwargs=dict(use_causal_mask=is_causal))
    o_ref = _ref_sdpa(q, k, v, is_causal=is_causal, scale=scale)
    torch.testing.assert_close(o, o_ref, atol=5e-2, rtol=3e-2)


@pytest.mark.L0
@pytest.mark.parametrize("singleton", ["q", "kv"])
@pytest.mark.parametrize("d", _FLAVORS, ids=_FLAVOR_IDS)
@torch_fork_set_rng(seed=61)
def test_dsl_sm100_singleton_seq_bhsd_storage(singleton, d):
    """S=1 operands in BHSD-contiguous storage: the transposed view is contiguous
    (torch wildcards size-1 dims) but its seq stride is D, not H*D, so the batch
    stride must come from the caller, never from S * seq_stride (PR #1099 review)."""
    _require_dsl()
    b, h, hk, s = 3, 4, 2, 128
    dtype = torch.bfloat16
    scale = 1.0 / math.sqrt(d)
    s_q, s_kv = (1, s) if singleton == "q" else (s, 1)
    q = torch.randn(b, h, s_q, d, device="cuda", dtype=dtype)
    k = torch.randn(b, hk, s_kv, d, device="cuda", dtype=dtype)
    v = torch.randn(b, hk, s_kv, d, device="cuda", dtype=dtype)
    o, stats = _run_dsl_graph(q, k, v, scale=scale, dtype=dtype, sdpa_kwargs=dict(use_causal_mask=False), return_stats=True)
    o_ref, stats_ref = _ref_sdpa_full(q, k, v, scale=scale, return_stats=True)
    torch.testing.assert_close(o, o_ref, atol=5e-2, rtol=3e-2)
    torch.testing.assert_close(stats.squeeze(-1), stats_ref, atol=5e-2, rtol=3e-2)


@pytest.mark.L0
@pytest.mark.parametrize("d", [128, 512], ids=["d128", "d512"])
@torch_fork_set_rng(seed=67)
def test_dsl_sm100_omitted_attn_scale_is_no_scaling(d):
    """attn_scale omitted on the graph means no scaling (1.0), as the backend lowers it. The engine applied 1/sqrt(d)
    there, so one graph computed a different O and Stats depending on which engine ran it."""
    _require_dsl()
    b, h, s = 1, 2, 256
    dtype = torch.bfloat16
    q, k, v = (_bhsd(b, h, s, d, dtype) for _ in range(3))
    q.mul_(d**-0.5)  # keeps the unscaled logits in their usual range
    o, stats = _run_dsl_graph(q, k, v, scale=None, dtype=dtype, sdpa_kwargs=dict(use_causal_mask=False), return_stats=True)
    o_ref, stats_ref = _ref_sdpa_full(q, k, v, scale=1.0, return_stats=True)
    torch.testing.assert_close(o, o_ref, atol=5e-2, rtol=3e-2)
    torch.testing.assert_close(stats.squeeze(-1), stats_ref, atol=5e-2, rtol=3e-2)


@pytest.mark.L0
def test_dsl_sm100_device_attn_scale_standalone():
    """A device_scale adapter passes check_support twice and reads attn_scale_tensor at each execute, at each sign and at
    zero. A tensor with torch's lazy negative bit shares its storage with the positive value it negates: it is refused
    before any launch, and its resolve_neg() copy runs at the negative value."""
    _require_dsl()
    from cudnn.sdpa.fwd.api_dsl import SdpaFwdDslSm100

    if _SM not in (100, 103):
        pytest.skip(f"a device attn_scale is read on sm_100 / sm_103; have sm_{_SM}")
    b, h, s, d = 1, 2, 256, 128
    q, k, v = (_bhsd(b, h, s, d, torch.bfloat16) for _ in range(3))
    o = torch.empty_like(q)
    api = SdpaFwdDslSm100(sample_q=q, sample_k=k, sample_v=v, sample_o=o, device_scale=True)
    assert api.check_support() and api.check_support()
    api.compile()
    value = torch.empty(1, device="cuda", dtype=torch.float32)
    for scale in (d**-0.5, -(d**-0.5), 0.0):
        value.fill_(scale)
        api.execute(q_tensor=q, k_tensor=k, v_tensor=v, o_tensor=o, attn_scale_tensor=value)
        torch.cuda.synchronize()
        torch.testing.assert_close(o, _ref_sdpa_full(q, k, v, scale=scale), atol=5e-2, rtol=3e-2)
    value.fill_(d**-0.5)
    negated = value._neg_view()
    assert negated.is_neg() and negated.data_ptr() == value.data_ptr() and negated.item() == -value.item()
    o.fill_(float("nan"))
    with pytest.raises(ValueError, match="attn_scale_tensor"):
        api.execute(q_tensor=q, k_tensor=k, v_tensor=v, o_tensor=o, attn_scale_tensor=negated)
    torch.cuda.synchronize()
    assert o.isnan().all(), "a refused execute launched"
    api.execute(q_tensor=q, k_tensor=k, v_tensor=v, o_tensor=o, attn_scale_tensor=negated.resolve_neg())
    torch.cuda.synchronize()
    torch.testing.assert_close(o, _ref_sdpa_full(q, k, v, scale=-(d**-0.5)), atol=5e-2, rtol=3e-2)


@pytest.mark.L0
def test_dsl_sm100_zero_attn_scale():
    """An explicit scale_softmax = 0.0 is a zero scale, not the 1/sqrt(d) default the adapter used to substitute. A plan is
    not compiled for it (0 * -inf on masked scores, #1435); a positive plan whose kernel takes a signed runtime scale serves
    it at execute, and one whose kernel does not (the Rubin body) raises ValueError. Every valid key gets equal weight even
    when the raw logits are +-2^100."""
    _require_dsl()
    from cudnn.sdpa.fwd.api_dsl import SdpaFwdDslSm100

    b, h, s, d = 1, 2, 256, 128
    q, k, v = (_bhsd(b, h, s, d, torch.bfloat16) for _ in range(3))
    o = torch.empty_like(q)
    with pytest.raises(NotImplementedError, match="#1435"):
        SdpaFwdDslSm100(sample_q=q, sample_k=k, sample_v=v, sample_o=o, scale_softmax=0.0).check_support()
    api = SdpaFwdDslSm100(sample_q=q, sample_k=k, sample_v=v, sample_o=o, scale_softmax=d**-0.5)
    assert api.check_support()
    api.compile()
    if not api.runtime_scale_sign:
        # Rubin loads its own body, whose attn_scale sign is fixed at compile time: an execute-time zero is a ValueError.
        assert torch.cuda.get_device_capability() == (10, 7)
        with pytest.raises(ValueError, match="#1435"):
            api.execute(q_tensor=q, k_tensor=k, v_tensor=v, o_tensor=o, scale_softmax=0.0)
        return
    api.execute(q_tensor=q, k_tensor=k, v_tensor=v, o_tensor=o, scale_softmax=0.0)
    torch.cuda.synchronize()
    torch.testing.assert_close(o, _ref_sdpa_full(q, k, v, scale=0.0), atol=5e-2, rtol=3e-2)
    # Logits +-2^100 over two equal halves of the keys, V +1 / -1 on them: at scale 0, O is exactly 0.
    half = (torch.arange(s, device="cuda") < s // 2)[None, None, :]
    q[..., 0] = 2.0**50
    k[..., 0] = torch.where(half, 2.0**50, -(2.0**50))
    v.copy_(torch.where(half, 1.0, -1.0)[..., None].expand_as(v))
    api.execute(q_tensor=q, k_tensor=k, v_tensor=v, o_tensor=o, scale_softmax=0.0)
    torch.cuda.synchronize()
    assert torch.equal(o, torch.zeros_like(o))


@pytest.mark.L0
@pytest.mark.parametrize(
    "d,d_v", [(512, 512), (256, 256), (192, 128), (128, 128), (64, 64)], ids=["dsv4_d512", "qwen_d256", "mla_d192_d128", "llama_d128", "gptoss_d64"]
)
@pytest.mark.parametrize("dtype", _DTYPES, ids=_DTYPE_IDS)
@pytest.mark.parametrize("mask", ["none", "causal", "padded_sink_bottom_right"])
@torch_fork_set_rng(seed=0)
def test_dsl_sm100_negative_attn_scale(dtype, d, d_v, mask):
    """A negative attn_scale negates S in BMM1 (a_negate) and runs at |scale|, so the raw-score max and the -inf
    mask fill stay valid; before #1435 every masked case returned NaN."""
    _require_dsl()
    b, h, s_q, s_kv = 2, 4, 192, 320
    scale = -0.7 / math.sqrt(d)
    q, k, v = _bhsd(b, h, s_q, d, dtype), _bhsd(b, h, s_kv, d, dtype), _bhsd(b, h, s_kv, d_v, dtype)
    kw, ref = {}, {}
    if mask == "causal":
        kw, ref = dict(sdpa_kwargs=dict(use_causal_mask=True)), dict(is_causal=True)
    elif mask == "padded_sink_bottom_right":
        lq = torch.tensor([150, 192], dtype=torch.int32, device="cuda").view(b, 1, 1, 1)
        lk = torch.tensor([200, 320], dtype=torch.int32, device="cuda").view(b, 1, 1, 1)
        sink = torch.randn(1, h, 1, 1, device="cuda", dtype=torch.float32)
        kw = dict(sdpa_kwargs=dict(use_causal_mask_bottom_right=True), seq_len_q=lq, seq_len_kv=lk, sink=sink)
        ref = dict(is_causal=True, bottom_right=True, seq_q_lens=lq, seq_kv_lens=lk, sinks=sink.flatten())
    o, stats = _run_dsl_graph(q, k, v, scale=scale, dtype=dtype, return_stats=True, **{"sdpa_kwargs": {}, **kw})
    o_ref, stats_ref = _ref_sdpa_full(q, k, v, scale=scale, return_stats=True, **ref)
    if mask == "padded_sink_bottom_right":
        live = (torch.arange(s_q, device="cuda").view(1, 1, s_q) < lq.view(b, 1, 1)).unsqueeze(-1)
        o, o_ref = o * live, o_ref * live
    assert not o.isnan().any()
    torch.testing.assert_close(o, o_ref, atol=5e-2, rtol=3e-2)
    torch.testing.assert_close(stats.squeeze(-1), stats_ref, atol=5e-2, rtol=3e-2)


@pytest.mark.L0
@pytest.mark.parametrize("d", [128, 256], ids=["llama_d128", "qwen_d256"])
@pytest.mark.parametrize("s_q", [1, 4])
@torch_fork_set_rng(seed=0)
def test_dsl_sm100_decode_negative_attn_scale(d, s_q):
    """The decode kernels (d128 tile, d256 swapped-operand BMM1) at a negative scale, with a ragged KV tail (#1435)."""
    _require_dsl()
    b, h, s_kv = 2, 8, 333
    scale = -0.7 / math.sqrt(d)
    q, k, v = _bhsd(b, h, s_q, d, torch.bfloat16), _bhsd(b, h, s_kv, d, torch.bfloat16), _bhsd(b, h, s_kv, d, torch.bfloat16)
    lk = torch.tensor([200, 333], dtype=torch.int32, device="cuda").view(b, 1, 1, 1)
    o = _run_dsl_graph(q, k, v, scale=scale, dtype=torch.bfloat16, sdpa_kwargs=dict(use_causal_mask_bottom_right=True), seq_len_kv=lk)
    o_ref = _ref_sdpa_full(q, k, v, scale=scale, is_causal=True, bottom_right=True, seq_kv_lens=lk)
    assert not o.isnan().any()
    torch.testing.assert_close(o, o_ref, atol=5e-2, rtol=3e-2)


@pytest.mark.L0
def test_dsl_sm100_execute_scale_sign():
    """A positive plan whose kernel takes a signed runtime scale serves an execute-time scale of either sign; a plan
    compiled for a negative scale (negate_scores) keeps that sign and refuses a positive one, and so does a positive plan
    whose kernel fixes the sign at compile time (the Rubin D128 body)."""
    _require_dsl()
    from cudnn.sdpa.fwd.api_dsl import SdpaFwdDslSm100

    b, h, s, d = 1, 2, 256, 128
    q, k, v = (_bhsd(b, h, s, d, torch.bfloat16) for _ in range(3))
    o = torch.empty_like(q)
    for planned, other in ((d**-0.5, -(d**-0.5)), (-(d**-0.5), d**-0.5)):
        api = SdpaFwdDslSm100(sample_q=q, sample_k=k, sample_v=v, sample_o=o, scale_softmax=planned)
        assert api.check_support()
        api.compile()
        if planned > 0 and api.runtime_scale_sign:
            api.execute(q_tensor=q, k_tensor=k, v_tensor=v, o_tensor=o, scale_softmax=other)
            torch.cuda.synchronize()
            torch.testing.assert_close(o, _ref_sdpa_full(q, k, v, scale=other), atol=5e-2, rtol=3e-2)
        else:
            assert planned < 0 or torch.cuda.get_device_capability() == (10, 7)
            with pytest.raises(ValueError, match="sign"):
                api.execute(q_tensor=q, k_tensor=k, v_tensor=v, o_tensor=o, scale_softmax=other)
        api.execute(q_tensor=q, k_tensor=k, v_tensor=v, o_tensor=o, scale_softmax=2 * planned)
        torch.cuda.synchronize()
        torch.testing.assert_close(o, _ref_sdpa_full(q, k, v, scale=2 * planned), atol=5e-2, rtol=3e-2)


def _require_free_gib(gib):
    free, _ = torch.cuda.mem_get_info()
    if free < gib * 2**30:
        pytest.skip(f"needs ~{gib} GiB free device memory, have {free / 2**30:.1f} GiB")


def _ref_rows(q, k, v, rows, scale):
    """fp32 reference for query rows [0, rows) of one batch; a wrapped stride aliases whole operands, so a slice proves the batch."""
    scores = torch.matmul(q[:, :rows].float(), k.float().transpose(-1, -2)) * scale
    return torch.matmul(torch.softmax(scores, dim=-1), v.float())


@pytest.mark.L0
@pytest.mark.parametrize(
    "d,b,s_q,s_kv,dtype",
    [
        (128, 1, 8192, 128, torch.float16),  # Q / O batch extent 2^27 = 8192 * 128 * 128
        (512, 1, 16, 2048, torch.bfloat16),  # K / V batch extent 2^27 = 2048 * 128 * 512 (the benchmark repro's K/V)
        (128, 2, 16384, 128, torch.float16),  # Q / O batch stride 2^28 at B = 2
        (256, 2, 16, 8192, torch.float16),  # K / V batch stride 2^28 at B = 2 (the reported silent case, decode-shaped)
    ],
    ids=["q_2p27_d128", "kv_2p27_d512", "q_2p28_b2_d128", "kv_2p28_b2_d256"],
)
@torch_fork_set_rng(seed=0)
def test_dsl_sm100_stride_leaves_are_int64(d, b, s_q, s_kv, dtype):
    """Per-batch extents of 2^27 / 2^28 16-bit elements, H = 128. The host binds the (batch, seq,
    head) strides as Int64 leaves; an Int32 leaf wraps in the TMA-unit scaling (stride * 16 // 128):
    2^27 encodes negative (cuTensorMapEncodeTiled rejects, the launch aborts with
    cudaErrorInvalidValue), 2^28 encodes 0 (every batch aliases batch 0, silently)."""
    _require_dsl()
    _require_free_gib(6)
    h = 128
    scale = 1.0 / math.sqrt(d)
    q, k, v = _bhsd(b, h, s_q, d, dtype), _bhsd(b, h, s_kv, d, dtype), _bhsd(b, h, s_kv, d, dtype)
    assert max(q.stride(0), k.stride(0)) in (2**27, 2**28), "the geometry under test drifted"
    o = _run_dsl_graph(q, k, v, scale=scale, dtype=dtype, sdpa_kwargs=dict(use_causal_mask=False))
    rows = min(s_q, 256)
    for i in range(b):
        torch.testing.assert_close(o[i, :, :rows].float(), _ref_rows(q[i], k[i], v[i], rows, scale), atol=5e-2, rtol=3e-2)


@pytest.mark.L0
@pytest.mark.parametrize("d", _FLAVORS, ids=_FLAVOR_IDS)
@pytest.mark.parametrize("dtype", _DTYPES, ids=_DTYPE_IDS)
@torch_fork_set_rng(seed=0)
def test_dsl_sm100_causal_swa(dtype, d):
    """Causal + sliding-window (the standard SWA band): keep q-W <= kv <= q."""
    _require_dsl()
    b, h, s, W = 2, 8, 256, 64
    scale = 1.0 / math.sqrt(d)
    q, k, v = (_bhsd(b, h, s, d, dtype) for _ in range(3))
    o = _run_dsl_graph(q, k, v, scale=scale, dtype=dtype, sdpa_kwargs=dict(use_causal_mask=True, sliding_window_length=W + 1))
    o_ref = _ref_sdpa_full(q, k, v, scale=scale, is_causal=True, swa_window=W)
    torch.testing.assert_close(o, o_ref, atol=5e-2, rtol=3e-2)


@pytest.mark.L0
@pytest.mark.parametrize("d", _FLAVORS, ids=_FLAVOR_IDS)
@pytest.mark.parametrize("dtype", _DTYPES, ids=_DTYPE_IDS)
@torch_fork_set_rng(seed=0)
def test_dsl_sm100_causal_bottom_right(dtype, d):
    """Bottom-right causal with SQ != SKV: keep kv <= q + (SKV - SQ)."""
    _require_dsl()
    b, h, s_q, s_kv = 2, 8, 128, 256
    scale = 1.0 / math.sqrt(d)
    q = _bhsd(b, h, s_q, d, dtype)
    k = _bhsd(b, h, s_kv, d, dtype)
    v = _bhsd(b, h, s_kv, d, dtype)
    o = _run_dsl_graph(q, k, v, scale=scale, dtype=dtype, sdpa_kwargs=dict(use_causal_mask_bottom_right=True))
    o_ref = _ref_sdpa_full(q, k, v, scale=scale, is_causal=True, bottom_right=True)
    torch.testing.assert_close(o, o_ref, atol=5e-2, rtol=3e-2)


@pytest.mark.L0
@pytest.mark.parametrize("d,d_v", [(128, 128), (192, 128), (256, 256), (512, 512)], ids=["llama", "dsv3", "qwen", "dsv4"])
@torch_fork_set_rng(seed=0)
def test_dsl_sm100_band_right_partial_kv_tile(d, d_v):
    """Right-widened band over a PARTIAL final KV tile, tail covered by the band.

    S_kv % 128 != 0 with no padding mask is only admitted when the widened band
    provably masks the garbage tail columns (s_q + R <= s_kv — see
    engines._band_covers_kv_tail); this pins that the fast causal mask paths
    (which never consult eff_seqlen_kv) really do keep the tail masked."""
    _require_dsl()
    dtype = torch.bfloat16
    b, h, s_q, s_kv, R = 2, 4, 192, 328, 40  # s_q + R = 232 <= 328; 328 % 128 = 72
    scale = 1.0 / math.sqrt(d)
    q = _bhsd(b, h, s_q, d, dtype)
    k = _bhsd(b, h, s_kv, d, dtype)
    v = _bhsd(b, h, s_kv, d_v, dtype)
    o = _run_dsl_graph(q, k, v, scale=scale, dtype=dtype, sdpa_kwargs=dict(diagonal_band_right_bound=R))
    o_ref = _ref_sdpa_full(q, k, v, scale=scale, is_causal=True, band_right=R)
    torch.testing.assert_close(o, o_ref, atol=5e-2, rtol=3e-2)


@pytest.mark.L0
@pytest.mark.parametrize("d", _FLAVORS, ids=_FLAVOR_IDS)
@torch_fork_set_rng(seed=0)
def test_dsl_sm100_band_right_multi_cluster(d):
    """Right-widened band across MULTIPLE Q-tile clusters: the widened columns
    of a cluster's bottom rows spill past the cluster's plain-causal KV-tile
    bound, so this fails if the widening reaches the per-element mask but not
    compute_kv_loop_bounds (the two must widen together — regression for the
    CFG.WINDOW_RIGHT bounds feed)."""
    _require_dsl()
    dtype = torch.bfloat16
    b, h, s, R = 1, 2, 1280, 40
    scale = 1.0 / math.sqrt(d)
    q, k, v = (_bhsd(b, h, s, d, dtype) for _ in range(3))
    o = _run_dsl_graph(q, k, v, scale=scale, dtype=dtype, sdpa_kwargs=dict(diagonal_band_right_bound=R))
    o_ref = _ref_sdpa_full(q, k, v, scale=scale, is_causal=True, band_right=R)
    torch.testing.assert_close(o, o_ref, atol=5e-2, rtol=3e-2)


@pytest.mark.L0
@pytest.mark.parametrize("d", _FLAVORS, ids=_FLAVOR_IDS)
@torch_fork_set_rng(seed=0)
def test_dsl_sm100_ragged_skv_tail_via_padding(d):
    """Ragged S_kv (not a multiple of 128) with NO mask covering the tail:
    served through the kernel's padded mask compiled against the scalar S_kv
    (Capabilities.skv_tail_via_padding, the adapter's kv_tail_mask; #1425)."""
    _require_dsl()
    dtype = torch.bfloat16
    b, h, s_q, s_kv = 2, 4, 128, 200  # 200 % 128 != 0, no mask at all
    scale = 1.0 / math.sqrt(d)
    q = _bhsd(b, h, s_q, d, dtype)
    k = _bhsd(b, h, s_kv, d, dtype)
    v = _bhsd(b, h, s_kv, d, dtype)
    o = _run_dsl_graph(q, k, v, scale=scale, dtype=dtype, sdpa_kwargs=dict())
    o_ref = _ref_sdpa_full(q, k, v, scale=scale)
    torch.testing.assert_close(o, o_ref, atol=5e-2, rtol=3e-2)


@pytest.mark.L0
@torch_fork_set_rng(seed=0)
def test_dsl_sm100_band_right_uncovered_tail_via_padding():
    """A widened band whose last unmasked column reaches past S_kv
    (s_q + R > s_kv) cannot rely on the band to mask the ragged tail; the
    adapter adds the KV-tail mask (kv_tail_mask), so the tail columns stay masked."""
    _require_dsl()
    dtype = torch.bfloat16
    b, h, s_q, s_kv, d, R = 2, 4, 192, 200, 128, 40  # s_q + R = 232 > 200; 200 % 128 != 0
    scale = 1.0 / math.sqrt(d)
    q = _bhsd(b, h, s_q, d, dtype)
    k = _bhsd(b, h, s_kv, d, dtype)
    v = _bhsd(b, h, s_kv, d, dtype)
    o = _run_dsl_graph(q, k, v, scale=scale, dtype=dtype, sdpa_kwargs=dict(diagonal_band_right_bound=R))
    o_ref = _ref_sdpa_full(q, k, v, scale=scale, is_causal=True, band_right=R)
    torch.testing.assert_close(o, o_ref, atol=5e-2, rtol=3e-2)


@pytest.mark.L0
@pytest.mark.parametrize(
    "input_dtype,output_dtype,splits,cga",
    [(dt, dt, sp, cga) for dt in (torch.float16, torch.bfloat16) for sp, cga in ((1, 2), (4, 1), (4, 2), (16, 1))]
    + [(dt, torch.bfloat16, sp, 2) for dt in (torch.float8_e4m3fn, torch.float8_e5m2) for sp in (1, 4, 16)]
    + [(dt, dt, 4, 2) for dt in (torch.float8_e4m3fn, torch.float8_e5m2)],
)
@torch_fork_set_rng(seed=0)
def test_dsl_sm100_kv_tail_mask_takes_the_native_prepared_launch(
    input_dtype, output_dtype, monkeypatch, splits, cga, d_shape=(128, 128), stats_output=True, knob_overrides=None, query_length=64
):
    """A mask-free S_kv off the KV tile compiles the padded mask against the scalar S_kv (#1425): no lengths buffer,
    the native prepared launch, and execute-time S_kv overrides on and off the tile within the declared envelope."""
    _require_dsl()
    import cudnn
    from cudnn.sdpa.fwd import prepared as prep

    b, hq, hk, s_q, declared = 2, 4, 2, query_length, 257
    d, dv = d_shape
    fp8 = input_dtype in (torch.float8_e4m3fn, torch.float8_e5m2)
    dtype_enum = {
        torch.float16: cudnn.data_type.HALF,
        torch.bfloat16: cudnn.data_type.BFLOAT16,
        torch.float8_e4m3fn: cudnn.data_type.FP8_E4M3,
        torch.float8_e5m2: cudnn.data_type.FP8_E5M2,
    }
    io = dtype_enum[input_dtype]

    def make(h, s, width=d):
        # Poison backing storage beyond the live logical tensor extent. TMA
        # must zero-fill it; masking logits alone cannot remove NaNs from PV.
        x = torch.randn(b, s + 16, h, width, device="cuda")
        x[:, s:] = torch.nan
        x = x.to(input_dtype)
        return x[:, :s].transpose(1, 2)

    def bshd_stride(h, s, width=d):
        return [(s + 16) * h * width, width, h * width, 1]

    g = cudnn.pygraph(io_data_type=io, intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT, is_override_shape_enabled=True)
    q0, k0, v0 = make(hq, s_q), make(hk, declared), make(hk, declared, dv)
    qd, kd, vd = (g.tensor_like(t) for t in (q0, k0, v0))
    pack = {}
    if fp8:
        scales = [g.tensor(dim=[1, 1, 1, 1], stride=[1, 1, 1, 1], data_type=cudnn.data_type.FLOAT) for _ in range(6)]
        od, stats, _, ad = g.sdpa_fp8(
            q=qd,
            k=kd,
            v=vd,
            descale_q=scales[0],
            descale_k=scales[1],
            descale_v=scales[2],
            descale_s=scales[3],
            scale_s=scales[4],
            scale_o=scales[5],
            attn_scale=d**-0.5,
            generate_stats=stats_output,
        )
        ad.set_output(True).set_dim([1, 1, 1, 1]).set_stride([1, 1, 1, 1]).set_data_type(cudnn.data_type.FLOAT)
        pack.update({t: torch.full((1, 1, 1, 1), val, device="cuda") for t, val in zip(scales, (2.0, 0.5, 0.25, 1.0, 1.0, 2.0))})
        pack[ad] = torch.zeros(1, 1, 1, 1, device="cuda")
    else:
        od, stats = g.sdpa(q=qd, k=kd, v=vd, attn_scale=d**-0.5, generate_stats=stats_output)
    o = torch.empty(b, s_q, hq, dv, device="cuda", dtype=output_dtype).transpose(1, 2)
    od.set_output(True).set_dim(list(o.shape)).set_stride(list(o.stride())).set_data_type(dtype_enum[output_dtype])
    lse = torch.full((b, hq, s_q, 1), 77.0, device="cuda")
    if stats_output:
        stats.set_output(True).set_dim(list(lse.shape)).set_stride(list(lse.stride())).set_data_type(cudnn.data_type.FLOAT)
        pack[stats] = lse
    g.validate()
    g.build_operation_graph()
    g.create_execution_plans([cudnn.heur_mode.A])
    name = engine_name(arch="sm107" if _SM == 107 else "sm100", fp8=fp8)
    physical_shape = d_shape
    if _SM in (100, 103, 107):
        from types import SimpleNamespace

        if _SM == 107:
            if fp8:
                from cudnn.sdpa.fwd.kernels.sm107.fp8_flavor_contract import padded_shape
            else:
                from cudnn.sdpa.fwd.kernels.sm107.half_flavor_contract import padded_shape
        elif fp8:
            from cudnn.sdpa.fwd.kernels.sm100.fp8_flavor_contract import padded_shape
        else:
            from cudnn.sdpa.fwd.kernels.sm100.half_flavor_contract import padded_shape

        physical_shape = padded_shape(SimpleNamespace(d_qk=d, d_v=dv))
        assert physical_shape is not None
        if physical_shape == (512, 512):
            cga = 4
    if fp8 and _SM in (100, 103):
        name = {
            (64, 64): "sdpa_fwd_sm100_d128_fp8_multi_q",
            (128, 128): "sdpa_fwd_sm100_d128_fp8_multi_q",
            (192, 128): "sdpa_fwd_sm100_d192_fp8_multi_q",
            (256, 256): "sdpa_fwd_sm100_d256_fp8_single_q",
            (512, 512): "sdpa_fwd_sm100_d512_fp8_role_split",
        }.get(physical_shape, name)
    if fp8 and _SM == 107:
        name = {
            (64, 64): "sdpa_fwd_sm107_d128_fp8_multi_q",
            (128, 128): "sdpa_fwd_sm107_d128_fp8_multi_q",
            (192, 128): "sdpa_fwd_sm107_d192_fp8_multi_q",
            (256, 256): "sdpa_fwd_sm107_d256_fp8_single_q",
            (512, 512): "sdpa_fwd_sm107_d512_fp8_role_split",
        }.get(physical_shape, name)
        if physical_shape == (256, 256):
            cga = 1  # the native D256 single-Q body has one physical CTA
        if physical_shape == (512, 512):
            cga = 4  # public physical cluster; the MMA group has two CTAs
    if not fp8 and _SM in (100, 103) and physical_shape == (192, 128):
        name = "sdpa_fwd_sm100_d192_multi_q"
    if not fp8 and _SM in (100, 103) and physical_shape == (256, 256):
        # This fixture explicitly requests the two-CTA scalar-tail split body.
        name = "sdpa_fwd_sm100_d256_lookahead"
    if not fp8 and _SM == 107:
        _select_engine(g, half_engine_names(_ARCH))
        engine, knobs = g.get_engine_and_knobs_at_index(g._plan_index)
        if d_shape == (512, 512):
            cga = 4
    elif fp8 and _SM in (100, 103, 107):
        from cudnn.engines.manifest import family_for

        # Keep the ranked packing/scheduler knobs, but bind this fixture's
        # explicit CTA width to its owner. The automatic list may contain
        # only dual-KV/CGA1 while this fixture requests multi-Q/CGA2.
        _select_engine(g, fp8_engine_names(_ARCH))
        _, knobs = g.get_engine_and_knobs_at_index(g._plan_index)
        engine = family_for(g).offered_ids()[name]
    elif not fp8 and _SM in (100, 103) and physical_shape[0] == physical_shape[1] and physical_shape[0] in (32, 64, 128):
        from cudnn.engines.manifest import family_for

        # The scalar-tail fixture requests a prefill body at this CTA width;
        # the ranked list may instead lead with a short-Q implementation.
        _select_engine(g, half_engine_names(_ARCH))
        _, knobs = g.get_engine_and_knobs_at_index(g._plan_index)
        engine = family_for(g).offered_ids()["sdpa_fwd_sm100_d128_multi_q"]
    elif not fp8 and _SM in (100, 103) and physical_shape == (512, 512):
        from cudnn.engines.manifest import family_for

        # This test explicitly requests split-KV, whose wide owner is the
        # role-split body even when automatic unsplit selection prefers 2x2.
        engine = family_for(g).offered_ids()["sdpa_fwd_sm100_d512_role_split"]
        knobs = {cudnn.knob_type.TILE_M: 128, cudnn.knob_type.TILE_N: 128}
        cga = 4
    else:
        _select_engine(g, name)
        engine, knobs = g.get_engine_and_knobs_at_index(g._plan_index)
    record = {**knobs, cudnn.knob_type.SPLIT_KV: splits, cudnn.knob_type.TILE_CGA_M: cga, **(knob_overrides or {})}
    if not fp8 and _SM == 107:
        from cudnn.engines.manifest import family_for
        from cudnn.sdpa.fwd.kernels.sm107.half_flavor_contract import padded_shape
        from cudnn.sdpa.fwd.engines import SdpaFwdKnobs
        from cudnn.sdpa.fwd.heuristics import select_sm107_d512_geometry, select_sm107_half_geometry
        from cudnn.sdpa.graph_analyzer import analyze

        facts = analyze(g)
        shape = padded_shape(facts)
        assert shape is not None
        requested = SdpaFwdKnobs.from_public(record)
        selector = select_sm107_d512_geometry if shape[0] >= 512 else select_sm107_half_geometry
        geometry = selector(facts, requested)
        engine = family_for(g).offered_ids()[geometry.implementation]
        record = geometry.canonical_knobs(requested).to_public()
    g.create_execution_plan(engine, record)
    g.select_plan(g.get_execution_plan_count() - 1)
    g.check_support()
    g.build_plans()
    launch = g._compiled_plans[g._plan_index]._prepared
    assert isinstance(launch, prep.PreparedDenseLaunch) and launch.spec.native is not None and launch.spec.kv_tail_native
    assert not launch.spec.seq_kv_present
    if not fp8 and splits == 1:  # split partials and FP8 auxiliaries use caller-owned workspace
        assert g.get_workspace_size() == 0
    from sdpa.frost.native_binding_utils import forbid_python_forward_binding

    forbid_python_forward_binding(monkeypatch)
    ws = torch.empty(max(g.get_workspace_size(), 1), device="cuda", dtype=torch.uint8)
    for s_kv in (declared, 1, 127, 128, 129, 255):
        q, k, v = q0, make(hk, s_kv), make(hk, s_kv, dv)
        o.zero_()

        def run():
            g.execute(
                {**pack, qd: q, kd: k, vd: v, od: o},
                ws,
                override_uids=[kd.get_uid(), vd.get_uid()],
                override_shapes=[[b, hk, s_kv, d], [b, hk, s_kv, dv]],
                override_strides=[bshd_stride(hk, s_kv), bshd_stride(hk, s_kv, dv)],
            )

        run()
        captured = torch.cuda.CUDAGraph()
        try:
            with torch.cuda.graph(captured):
                run()
            v.copy_((-v.float()).to(input_dtype))
            captured.replay()
            torch.cuda.synchronize()
            qf, kf, vf = (t.float().repeat_interleave(hq // t.shape[1], dim=1) for t in (q, k, v))
            o_ref = torch.nn.functional.scaled_dot_product_attention(qf, kf, vf, scale=d**-0.5)
            if stats_output:
                torch.testing.assert_close(lse[..., 0], (qf.double() @ kf.double().transpose(-1, -2) * d**-0.5).logsumexp(-1).float(), atol=1e-3, rtol=1e-3)
            else:
                assert (lse == 77).all()
            if fp8:
                torch.testing.assert_close(pack[ad].flatten()[0], o_ref.abs().max() * 0.25, atol=0.03, rtol=0.03)
                o_ref = o_ref * 0.25 * 2.0  # descale_v, then scale_o; Amax excludes scale_o
            torch.testing.assert_close(o.float(), o_ref, atol=5e-2 if fp8 else 2e-2, rtol=3e-2, msg=lambda m: f"S_kv={s_kv}: {m}")
        finally:
            captured.reset()


@pytest.mark.L0
@pytest.mark.parametrize("d", _FLAVORS, ids=_FLAVOR_IDS)
@pytest.mark.parametrize("dtype", _DTYPES, ids=_DTYPE_IDS)
@torch_fork_set_rng(seed=0)
def test_dsl_sm100_padded(dtype, d):
    """Per-batch KV lengths (padded mask): keep kv < seq_kv_len[b]."""
    _require_dsl()
    b, h, s = 2, 8, 256
    scale = 1.0 / math.sqrt(d)
    q, k, v = (_bhsd(b, h, s, d, dtype) for _ in range(3))
    seq_len_kv = torch.tensor([180, 240], dtype=torch.int32, device="cuda").view(b, 1, 1, 1)
    o = _run_dsl_graph(q, k, v, scale=scale, dtype=dtype, sdpa_kwargs=dict(), seq_len_kv=seq_len_kv)
    o_ref = _ref_sdpa_full(q, k, v, scale=scale, seq_kv_lens=seq_len_kv.flatten())
    torch.testing.assert_close(o, o_ref, atol=5e-2, rtol=3e-2)


@pytest.mark.L0
@torch_fork_set_rng(seed=0)
def test_dsl_sm100_graph_api_padded_bottom_right_gqa():
    """Dense padded graph carrying SHORT per-batch seq_len_q + bottom-right
    causal + SWA + GQA, served end to end through the graph probe (the
    conjunction the retired bottom_right_padded_seq_q capability used to
    decline while the kernels anchored the BR diagonal at the global S_q)."""
    _require_dsl()
    d = 128
    b, h_q, h_kv, s_q, s_kv, W = 2, 8, 2, 128, 256, 47
    scale = 1.0 / math.sqrt(d)
    dtype = torch.float16
    q = _bhsd(b, h_q, s_q, d, dtype)
    k = _bhsd(b, h_kv, s_kv, d, dtype)
    v = _bhsd(b, h_kv, s_kv, d, dtype)
    seq_len_q = torch.tensor([93, 51], dtype=torch.int32, device="cuda").view(b, 1, 1, 1)
    seq_len_kv = torch.tensor([137, 79], dtype=torch.int32, device="cuda").view(b, 1, 1, 1)
    o = _run_dsl_graph(
        q,
        k,
        v,
        scale=scale,
        dtype=dtype,
        sdpa_kwargs=dict(use_causal_mask_bottom_right=True, sliding_window_length=W + 1),
        seq_len_kv=seq_len_kv,
        seq_len_q=seq_len_q,
    )
    o_ref = _ref_sdpa_full(q, k, v, scale=scale, is_causal=True, bottom_right=True, swa_window=W, seq_q_lens=seq_len_q, seq_kv_lens=seq_len_kv)
    rows = torch.arange(s_q, device="cuda").view(1, 1, s_q, 1)
    dead = rows >= seq_len_q.view(b, 1, 1, 1)
    assert o[dead.expand_as(o)].abs().max().item() == 0.0, "trimmed Q rows are not zero"
    torch.testing.assert_close(o, o_ref, atol=5e-2, rtol=3e-2)


@pytest.mark.L0
@pytest.mark.parametrize("d_qk,d_v", [(128, 128), (192, 128), (256, 256), (512, 512)], ids=["llama_d128", "mla_d192_d128", "qwen_d256", "dsv4_d512"])
@torch_fork_set_rng(seed=0)
def test_dsl_sm100_bottom_right_padded_seq_q(d_qk, d_v):
    """Dense bottom-right causal with per-batch seq_len_q: the diagonal (and
    the SWA lower bound riding it) must anchor at the per-batch
    (seq_len_q[b], seq_len_kv[b]) corner, not the global S_q. GQA + LSE;
    batches one full-length / one trimming mid-tile / one zero-length, S_q
    spanning several CGA tiles so both the dead-tile collapse and a mid-tile
    diagonal are hit. Keep seq_len_kv[b] >= seq_len_q[b] — the suite-wide BR
    convention (no sequence starts with rows that see no keys)."""
    _require_dsl()
    from cudnn.sdpa.fwd.api_dsl import SdpaFwdDslSm100

    dtype = torch.float16
    b, h_q, h_kv, W = 3, 8, 4, 200
    s_q = s_kv = 1024
    scale = 1.0 / math.sqrt(d_qk)
    q = _bhsd(b, h_q, s_q, d_qk, dtype)
    k = _bhsd(b, h_kv, s_kv, d_qk, dtype)
    v = _bhsd(b, h_kv, s_kv, d_v, dtype)
    o = torch.full((b, s_q, h_q, d_v), _THD_SENTINEL, device="cuda", dtype=dtype).transpose(1, 2)
    lse = torch.full((b, h_q, s_q), _THD_SENTINEL, dtype=torch.float32, device="cuda")
    seq_q_lens = torch.tensor([1024, 517, 0], dtype=torch.int32, device="cuda")
    seq_kv_lens = torch.tensor([1024, 800, 640], dtype=torch.int32, device="cuda")

    api = SdpaFwdDslSm100(
        sample_q=q,
        sample_k=k,
        sample_v=v,
        sample_o=o,
        sample_lse=lse,
        is_causal=True,
        causal_bottom_right=True,
        window_size_left=W,
        scale_softmax=scale,
        seq_kv_lens_present=True,
        seq_q_lens_present=True,
    )
    assert api.check_support()
    api.compile()
    api.execute(q_tensor=q, k_tensor=k, v_tensor=v, o_tensor=o, lse_tensor=lse, seq_q_lens=seq_q_lens, seq_kv_lens=seq_kv_lens)
    torch.cuda.synchronize()

    o_ref, lse_ref = _ref_sdpa_full(
        q, k, v, scale=scale, is_causal=True, bottom_right=True, swa_window=W, seq_q_lens=seq_q_lens, seq_kv_lens=seq_kv_lens, return_stats=True
    )
    rows = torch.arange(s_q, device="cuda").view(1, 1, s_q, 1)
    dead = (rows >= seq_q_lens.view(b, 1, 1, 1)).expand_as(o)
    assert o[dead].abs().max().item() == 0.0, "trimmed Q rows are not zero"
    torch.testing.assert_close(o, o_ref, atol=5e-2, rtol=3e-2)
    torch.testing.assert_close(lse, lse_ref, atol=2e-2, rtol=2e-2)


@pytest.mark.L0
@pytest.mark.parametrize("d_qk,d_v", [(128, 128), (192, 128), (256, 256), (512, 512)], ids=["llama_d128", "mla_d192_d128", "qwen_d256", "dsv4_d512"])
@pytest.mark.parametrize("with_sink", [False, True], ids=["nosink", "sink"])
@torch_fork_set_rng(seed=0)
def test_dsl_sm100_bottom_right_keyless_rows(d_qk, d_v, with_sink):
    """Bottom-right with seq_len_kv[b] < seq_len_q[b]: rows above the diagonal
    have no live key inside a live tile. Without a sink they are exactly
    O = 0 / LSE = -inf; with one the row's mass is the sink alone, so
    LSE = sink_logit and O = 0. scale * log2(e) > 1 overflows a finite mask
    sentinel, the case a softmax-sum dead-row test misses (NaN under a sink)."""
    _require_dsl()
    dtype = torch.float16
    b, h_q, h_kv, s = 3, 8, 4, 256
    scale = 0.75
    q = _bhsd(b, h_q, s, d_qk, dtype)
    k = _bhsd(b, h_kv, s, d_qk, dtype)
    v = _bhsd(b, h_kv, s, d_v, dtype)
    seq_q_lens = torch.tensor([256, 129, 0], dtype=torch.int32, device="cuda").view(b, 1, 1, 1)
    seq_kv_lens = torch.tensor([200, 256, 128], dtype=torch.int32, device="cuda").view(b, 1, 1, 1)
    sink = torch.randn(1, h_q, 1, 1, dtype=torch.float32, device="cuda") if with_sink else None
    o, lse = _run_dsl_graph(
        q,
        k,
        v,
        scale=scale,
        dtype=dtype,
        sdpa_kwargs=dict(use_causal_mask_bottom_right=True),
        seq_len_kv=seq_kv_lens,
        seq_len_q=seq_q_lens,
        sink=sink,
        return_stats=True,
    )
    lse = lse.squeeze(-1)  # dense Stats storage is (B, H, S, 1)
    o_ref, lse_ref = _ref_sdpa_full(
        q,
        k,
        v,
        scale=scale,
        is_causal=True,
        bottom_right=True,
        seq_q_lens=seq_q_lens,
        seq_kv_lens=seq_kv_lens,
        sinks=sink.flatten() if with_sink else None,
        return_stats=True,
    )
    assert torch.isfinite(o.float()).all(), "keyless rows must not NaN the output"
    # batch 0: diagonal 200 - 256 = -56 -> rows 0..55 keyless; batch 1 trims at 129; batch 2 is empty
    assert (o[0, :, :56] == 0).all() and (o[1, :, 129:] == 0).all() and (o[2] == 0).all()
    assert torch.isneginf(lse[1, :, 129:]).all() and torch.isneginf(lse[2]).all()
    if with_sink:
        torch.testing.assert_close(lse[0, :, :56], sink.view(h_q, 1).expand(h_q, 56), atol=1e-4, rtol=0)
    else:
        assert torch.isneginf(lse[0, :, :56]).all()
    torch.testing.assert_close(o, o_ref, atol=5e-2, rtol=3e-2)
    torch.testing.assert_close(lse[0], lse_ref[0], atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(lse[1, :, :129], lse_ref[1, :, :129], atol=2e-2, rtol=2e-2)


@pytest.mark.L0
@pytest.mark.parametrize("d_qk,d_v", [(128, 128), (192, 128), (256, 256), (512, 512)], ids=["llama_d128", "mla_d192_d128", "qwen_d256", "dsv4_d512"])
@pytest.mark.parametrize("empty_by", ["kv_zero", "q_trim"])
@torch_fork_set_rng(seed=0)
def test_dsl_sm100_empty_tiles_between_live_tiles_multiwave(d_qk, d_v, empty_by):
    """Empty tiles (a zero-length KV batch, or a batch whose Q length collapses
    every tile) interleaved with live tiles across more tiles than SMs, so a
    persistent worker handles an empty tile and then another one. Every warp
    role must keep its barrier phases in lockstep through the empty tile: the
    SM107 d256 templates once consumed the softmax's end-of-tile stats only for
    non-empty tiles and deadlocked on the tile after an empty one. Runs under a
    hard timeout so a regression fails instead of hanging the session."""
    _require_dsl()
    import threading

    from cudnn.sdpa.fwd.api_dsl import SdpaFwdDslSm100

    dtype = torch.float16
    b, h, s_q, s_kv = 16, 32, 1, 300  # 512 single-row tiles
    q = _bhsd(b, h, s_q, d_qk, dtype)
    k = _bhsd(b, h, s_kv, d_qk, dtype)
    v = _bhsd(b, h, s_kv, d_v, dtype)
    o = torch.full((b, s_q, h, d_v), _THD_SENTINEL, device="cuda", dtype=dtype).transpose(1, 2)
    lse = torch.full((b, h, s_q), _THD_SENTINEL, dtype=torch.float32, device="cuda")
    if empty_by == "kv_zero":
        kv_lens = torch.tensor([s_kv, 0] * (b // 2), dtype=torch.int32, device="cuda")
        q_lens = None
    else:
        kv_lens = torch.tensor([s_kv, s_kv // 2] * (b // 2), dtype=torch.int32, device="cuda")
        q_lens = torch.tensor([1, 0] * (b // 2), dtype=torch.int32, device="cuda")
    api = SdpaFwdDslSm100(
        sample_q=q,
        sample_k=k,
        sample_v=v,
        sample_o=o,
        sample_lse=lse,
        scale_softmax=1.0 / math.sqrt(d_qk),
        is_causal=True,
        seq_kv_lens_present=True,
        seq_q_lens_present=q_lens is not None,
    )
    assert api.check_support()
    api.compile()
    kw = dict(q_tensor=q, k_tensor=k, v_tensor=v, o_tensor=o, lse_tensor=lse, seq_kv_lens=kv_lens)
    if q_lens is not None:
        kw["seq_q_lens"] = q_lens
    done = threading.Event()

    def _run():
        api.execute(**kw)
        torch.cuda.synchronize()
        done.set()

    t = threading.Thread(target=_run, daemon=True)
    t.start()
    assert done.wait(timeout=120), "kernel did not finish in 120 s: a persistent worker deadlocked after an empty tile"
    dead = torch.zeros(b, dtype=torch.bool, device="cuda")
    dead[1::2] = True
    assert (o[dead] == 0).all() and torch.isneginf(lse[dead]).all()
    o_ref, lse_ref = _ref_sdpa_full(q, k, v, scale=1.0 / math.sqrt(d_qk), is_causal=True, seq_q_lens=q_lens, seq_kv_lens=kv_lens, return_stats=True)
    torch.testing.assert_close(o[~dead], o_ref[~dead], atol=5e-2, rtol=3e-2)
    torch.testing.assert_close(lse[~dead], lse_ref[~dead], atol=2e-2, rtol=2e-2)


@pytest.mark.L0
@pytest.mark.parametrize("d", _FLAVORS, ids=_FLAVOR_IDS)
@pytest.mark.parametrize("dtype", _DTYPES, ids=_DTYPE_IDS)
@torch_fork_set_rng(seed=0)
def test_dsl_sm100_sink(dtype, d):
    """Causal + attention sink: per-Q-head logit in the softmax denominator."""
    _require_dsl()
    b, h, s = 2, 8, 256
    scale = 1.0 / math.sqrt(d)
    q, k, v = (_bhsd(b, h, s, d, dtype) for _ in range(3))
    sink = torch.randn(1, h, 1, 1, dtype=torch.float32, device="cuda")
    o = _run_dsl_graph(q, k, v, scale=scale, dtype=dtype, sdpa_kwargs=dict(use_causal_mask=True), sink=sink)
    o_ref = _ref_sdpa_full(q, k, v, scale=scale, is_causal=True, sinks=sink.flatten())
    torch.testing.assert_close(o, o_ref, atol=5e-2, rtol=3e-2)


@pytest.mark.L0
@pytest.mark.parametrize(
    "d,s_q,pack_gqa",
    [(128, 1, False), (128, 1, True), (128, 2, True), (128, 4, True), (64, 1, True)],
    ids=["d128_sq1_unpacked", "d128_sq1_packed", "d128_sq2_packed", "d128_sq4_packed", "d64_sq1_packed"],
)
@torch_fork_set_rng(seed=0)
def test_dsl_sm100_decode_sink(d, s_q, pack_gqa):
    """Decode-shaped dense graphs (S_q in {1, 2, 4}) with an attention sink over
    bottom-right causal, padded KV lengths incl. a zero-length batch: a keyless row
    is O = 0 / LSE = sink, live rows match the sink-as-extra-column reference.
    sink_token at s_q == 1 used to be rejected by the python validator as a
    graph-validity error; it is the backend engines' support-surface rule, and
    this row serves the combination (the sink fold is independent of S_q)."""
    _require_dsl()
    if _SM == 107 and pack_gqa:
        # Only the packed cases lack a path on the ported Rubin f16 kernels
        # (row: pack_gqas={False}); the unpacked S_q == 1 sink case must still run there.
        pytest.skip("no PackGQA path in the ported Rubin f16 kernels")
    dtype = torch.float16
    b, h_q, h_kv, s_kv = 3, 8, 2, 1024
    scale = 1.0 / math.sqrt(d)
    q = _bhsd(b, h_q, s_q, d, dtype)
    k = _bhsd(b, h_kv, s_kv, d, dtype)
    v = _bhsd(b, h_kv, s_kv, d, dtype)
    seq_kv_lens = torch.tensor([1000, 0, 129], dtype=torch.int32, device="cuda").view(b, 1, 1, 1)
    sink = torch.randn(1, h_q, 1, 1, dtype=torch.float32, device="cuda")
    o, lse = _run_dsl_graph(
        q,
        k,
        v,
        scale=scale,
        dtype=dtype,
        sdpa_kwargs=dict(use_causal_mask_bottom_right=True),
        seq_len_kv=seq_kv_lens,
        sink=sink,
        pack_gqa=pack_gqa,
        return_stats=True,
    )
    lse = lse.squeeze(-1)
    o_ref, lse_ref = _ref_sdpa_full(q, k, v, scale=scale, is_causal=True, bottom_right=True, seq_kv_lens=seq_kv_lens, sinks=sink.flatten(), return_stats=True)
    assert torch.isfinite(o.float()).all(), "keyless rows must not NaN the output"
    assert (o[1] == 0).all(), "a zero-length KV batch writes O := 0 even with a sink"
    torch.testing.assert_close(lse[1], sink.view(h_q, 1).expand(h_q, s_q), atol=1e-4, rtol=0)
    torch.testing.assert_close(o, o_ref, atol=5e-2, rtol=3e-2)
    torch.testing.assert_close(lse, lse_ref, atol=2e-2, rtol=2e-2)


@_skip_pack_gqa_on_rubin
@pytest.mark.L0
@pytest.mark.parametrize("h_q,h_kv", [(24, 2), (12, 2)], ids=["g12_packs4", "g6_packs2"])
@pytest.mark.parametrize("s_q", [1, 4])
@torch_fork_set_rng(seed=0)
def test_dsl_sm100_decode_sink_partial_pack_gqa(h_q, h_kv, s_q):
    """Sink + partial PackGQA (#1104) on the dense path: G = 12 packs 4 heads per
    token row-group (three packed heads per KV head), G = 6 packs 2.  The sink fold
    indexes ``sinks[row_head_idx]`` (``packed_head * PACK_G + row % PACK_G``, the Q
    head) and every head draws its own logit, so the live rows' LSE and the keyless
    rows' LSE (= sink; the zero-length batch, and the rows above the bottom-right
    diagonal of the 1-key batch at S_q = 4) both pin the head mapping."""
    _require_dsl()
    d, dtype = 128, torch.float16
    b, s_kv = 3, 1024
    scale = 1.0 / math.sqrt(d)
    q = _bhsd(b, h_q, s_q, d, dtype)
    k = _bhsd(b, h_kv, s_kv, d, dtype)
    v = _bhsd(b, h_kv, s_kv, d, dtype)
    seq_kv_lens = torch.tensor([1000, 0, 1], dtype=torch.int32, device="cuda").view(b, 1, 1, 1)
    sink = torch.randn(1, h_q, 1, 1, dtype=torch.float32, device="cuda")
    o, lse = _run_dsl_graph(
        q,
        k,
        v,
        scale=scale,
        dtype=dtype,
        sdpa_kwargs=dict(use_causal_mask_bottom_right=True),
        seq_len_kv=seq_kv_lens,
        sink=sink,
        pack_gqa=True,
        return_stats=True,
    )
    lse = lse.squeeze(-1)
    o_ref, lse_ref = _ref_sdpa_full(q, k, v, scale=scale, is_causal=True, bottom_right=True, seq_kv_lens=seq_kv_lens, sinks=sink.flatten(), return_stats=True)
    assert torch.isfinite(o.float()).all(), "keyless rows must not NaN the output"
    assert (o[1] == 0).all(), "a zero-length KV batch writes O := 0 even with a sink"
    torch.testing.assert_close(lse[1], sink.view(h_q, 1).expand(h_q, s_q), atol=1e-4, rtol=0)
    if s_q > 1:
        # The 1-key batch: rows 0..S_q-2 sit above the bottom-right diagonal -> keyless.
        torch.testing.assert_close(lse[2, :, : s_q - 1], sink.view(h_q, 1).expand(h_q, s_q - 1), atol=1e-4, rtol=0)
        assert (o[2, :, : s_q - 1] == 0).all(), "rows above the bottom-right diagonal write O := 0 even with a sink"
    torch.testing.assert_close(o, o_ref, atol=5e-2, rtol=3e-2)
    torch.testing.assert_close(lse, lse_ref, atol=2e-2, rtol=2e-2)


@pytest.mark.L0
@pytest.mark.parametrize(
    "d_qk,d_v,stats_use_log2",
    [(128, 128, False), (128, 128, True), (192, 128, False), (256, 256, False), (512, 512, False)],
    ids=["d128_ln", "d128_log2", "d192_d128_ln", "d256_ln", "d512_ln"],
)
@torch_fork_set_rng(seed=0)
def test_dsl_sm100_keyless_rows_very_negative_sink(d_qk, d_v, stats_use_log2):
    """Dense padded multi-token decode (S_q = 4, bottom-right causal) with a
    zero-length KV batch, a one-key batch and a sink of -120 on every head, on all
    four SM100 f16 flavors.  A keyless row (the empty batch's four rows, the one-key
    batch's three rows above the diagonal) holds the sink's mass alone: O := 0,
    LSE := sink (times log2(e) under stats_use_log2).  Review regression (PR #1095):
    the softmax publishes total_sum = 0 and a 0-substituted max for such a row, and a
    fold that computes exp(sink - 0) underflows to 0 in fp32 -> O = 0 * inf = NaN,
    LSE = log(0) = -inf.  test_dsl_sm100_decode_sink draws its sinks from randn (|sink|
    < 4) and cannot see this."""
    _require_dsl()
    dtype = torch.bfloat16
    b, h_q, h_kv, s_q, s_kv = 3, 8, 2, 4, 512
    scale = 1.0 / math.sqrt(d_qk)
    q = _bhsd(b, h_q, s_q, d_qk, dtype)
    k = _bhsd(b, h_kv, s_kv, d_qk, dtype)
    v = _bhsd(b, h_kv, s_kv, d_v, dtype)
    seq_kv_lens = torch.tensor([300, 0, 1], dtype=torch.int32, device="cuda").view(b, 1, 1, 1)
    sink = torch.full((1, h_q, 1, 1), -120.0, dtype=torch.float32, device="cuda")
    o, lse = _run_dsl_graph(
        q,
        k,
        v,
        scale=scale,
        dtype=dtype,
        sdpa_kwargs=dict(use_causal_mask_bottom_right=True, stats_use_log2=stats_use_log2),
        seq_len_kv=seq_kv_lens,
        sink=sink,
        return_stats=True,
    )
    lse = lse.squeeze(-1)
    o_ref, lse_ref = _ref_sdpa_full(q, k, v, scale=scale, is_causal=True, bottom_right=True, seq_kv_lens=seq_kv_lens, sinks=sink.flatten(), return_stats=True)
    if stats_use_log2:
        lse_ref = lse_ref * math.log2(math.e)
    rows = torch.arange(s_q, device="cuda").view(1, s_q)
    keyless = (seq_kv_lens.view(b, 1) - s_q + rows < 0).view(b, 1, s_q).expand(b, h_q, s_q)
    assert keyless.sum().item() == h_q * (s_q + s_q - 1), "batch 1 is keyless on every row, batch 2 on all but its last"
    assert torch.isfinite(o.float()).all(), "keyless rows must not NaN the output"
    assert (o[keyless] == 0).all(), "a keyless row writes O := 0 even with a sink"
    want = -120.0 * (math.log2(math.e) if stats_use_log2 else 1.0)
    torch.testing.assert_close(lse[keyless], torch.full_like(lse[keyless], want), atol=1e-4, rtol=0)
    torch.testing.assert_close(o, o_ref, atol=5e-2, rtol=3e-2)
    torch.testing.assert_close(lse[~keyless], lse_ref[~keyless], atol=2e-2, rtol=2e-2)


@pytest.mark.L0
@pytest.mark.skipif(
    _SM == 107, reason="the SM100 standalone default width; on cc 10.7 the graph path serves the decode tile since issue #1472 (test_mhas_v2.py's P3 block)"
)
@pytest.mark.parametrize("dtype", _DTYPES, ids=_DTYPE_IDS)
@torch_fork_set_rng(seed=0)
def test_dsl_sm100_d128_decode_shaped_cga1_sink_swa(dtype):
    """Decode-shaped d128 (MTP S_q=4, GQA 64:8 packed, b=8: 32 rows per unit):
    the heuristics lead with cga1 -- the d128 decode tile -- and here it runs under
    bottom-right causal + sliding window + attention sink + per-batch KV lengths
    (incl. lengths below S_q, whose keyless rows hold the sink's mass alone) on a
    dense padded graph: every epilogue and mask feature of the decode band in one
    graph, with the exact LSE contract (sink = the keyless rows' whole mass)."""
    _require_dsl()
    b, h_q, h_kv, s_q, s_kv, d, W = 8, 64, 8, 4, 2048, 128, 300
    scale = 1.0 / math.sqrt(d)
    q = _bhsd(b, h_q, s_q, d, dtype)
    k = _bhsd(b, h_kv, s_kv, d, dtype)
    v = _bhsd(b, h_kv, s_kv, d, dtype)
    sink = torch.randn(1, h_q, 1, 1, dtype=torch.float32, device="cuda")
    seq_len_q = torch.full((b, 1, 1, 1), s_q, dtype=torch.int32, device="cuda")
    seq_len_kv = torch.tensor([2048, 1, 3, 5, 700, 2047, 129, 1024], dtype=torch.int32, device="cuda").view(b, 1, 1, 1)
    o, lse = _run_dsl_graph(
        q,
        k,
        v,
        scale=scale,
        dtype=dtype,
        sdpa_kwargs=dict(use_causal_mask_bottom_right=True, sliding_window_length=W + 1),
        seq_len_kv=seq_len_kv,
        seq_len_q=seq_len_q,
        sink=sink,
        want_cga=1,
        return_stats=True,
    )
    o_ref, lse_ref = _ref_sdpa_full(
        q,
        k,
        v,
        scale=scale,
        is_causal=True,
        bottom_right=True,
        swa_window=W,
        seq_q_lens=seq_len_q,
        seq_kv_lens=seq_len_kv,
        sinks=sink.flatten(),
        return_stats=True,
    )
    torch.testing.assert_close(o, o_ref, atol=5e-2, rtol=3e-2)
    torch.testing.assert_close(lse.view(b, h_q, s_q), lse_ref, atol=2e-2, rtol=2e-2)


@pytest.mark.L0
@torch_fork_set_rng(seed=0)
def test_dsl_sm100_execute_sink_lse_contract():
    """execute() rejects sinks inconsistent with the compiled specialization.

    has_sink is a compile-time specialization: substituting a zeros dummy for
    missing sinks would silently change the softmax denominator (a zero sink
    logit still contributes exp(0) mass), and sinks passed to a sink-less
    kernel would be silently dropped. Same for the LSE: has_lse is keyed on
    sample_lse (no Stats output -> the store is compiled out), so a requested
    LSE must be bound and an unrequested one is rejected, both directions.
    """
    _require_dsl()
    from cudnn.sdpa.fwd.api_dsl import SdpaFwdDslSm100

    b, h, s, d = 1, 4, 256, 128
    q, k, v = (_bhsd(b, h, s, d, torch.float16) for _ in range(3))
    o = torch.empty_like(q)
    lse = torch.empty(b, h, s, dtype=torch.float32, device="cuda")
    sink = torch.randn(1, h, 1, 1, dtype=torch.float32, device="cuda")
    scale = 1.0 / math.sqrt(d)

    api = SdpaFwdDslSm100(sample_q=q, sample_k=k, sample_v=v, sample_o=o, sample_lse=lse, is_causal=True, has_sink=True)
    assert api.check_support()
    api.compile()
    with pytest.raises(ValueError, match="sinks is required"):
        api.execute(q_tensor=q, k_tensor=k, v_tensor=v, o_tensor=o, lse_tensor=lse)
    with pytest.raises(ValueError, match="lse_tensor is required"):
        api.execute(q_tensor=q, k_tensor=k, v_tensor=v, o_tensor=o, sinks=sink)
    # Sinks are consumed as fp32 directly — no implicit cast (which would
    # allocate and launch a kernel on the execute hot path).
    with pytest.raises(ValueError, match="sinks must be float32"):
        api.execute(q_tensor=q, k_tensor=k, v_tensor=v, o_tensor=o, lse_tensor=lse, sinks=sink.to(torch.bfloat16))

    api = SdpaFwdDslSm100(sample_q=q, sample_k=k, sample_v=v, sample_o=o, is_causal=True)
    assert api.check_support()
    api.compile()
    with pytest.raises(ValueError, match="without sink support"):
        api.execute(q_tensor=q, k_tensor=k, v_tensor=v, o_tensor=o, sinks=sink)
    # Same contract for per-batch lengths: a specialization compiled without
    # them must not silently ignore a provided tensor (nor, the other way,
    # substitute a zeros dummy that would mask every row).
    seq_kv = torch.full((b,), s, dtype=torch.int32, device="cuda")
    with pytest.raises(ValueError, match="without per-batch KV lengths"):
        api.execute(q_tensor=q, k_tensor=k, v_tensor=v, o_tensor=o, seq_kv_lens=seq_kv)
    with pytest.raises(ValueError, match="without per-batch Q lengths"):
        api.execute(q_tensor=q, k_tensor=k, v_tensor=v, o_tensor=o, seq_q_lens=seq_kv)
    # No sample_lse: the kernel compiles with has_lse=False (LSE store folded
    # out, no dummy buffer anywhere) and the output is still correct — while
    # an unrequested lse_tensor is rejected (there is no LSE slot to bind).
    with pytest.raises(ValueError, match="without an LSE output"):
        api.execute(q_tensor=q, k_tensor=k, v_tensor=v, o_tensor=o, lse_tensor=lse)
    api.execute(q_tensor=q, k_tensor=k, v_tensor=v, o_tensor=o)
    torch.cuda.synchronize()
    o_ref = _ref_sdpa_full(q, k, v, scale=scale, is_causal=True)
    torch.testing.assert_close(o, o_ref, atol=5e-2, rtol=3e-2)

    # THD LSE must be declared packed: token-major [t, h] or head-major
    # [h, t]. A dense-contiguous declaration (stride (H*S, S, 1)) is valid
    # head-major (head_stride S); a padded sequence stride matches NEITHER
    # layout and is rejected up front instead of being silently mis-addressed.
    lse_padded = torch.empty(h * s * 2, dtype=torch.float32, device="cuda").as_strided((b, h, s), (h * s * 2, s * 2, 2))
    with pytest.raises(ValueError, match="token-major"):
        SdpaFwdDslSm100(sample_q=q, sample_k=k, sample_v=v, sample_o=o, sample_lse=lse_padded, thd=True).check_support()
    api = SdpaFwdDslSm100(sample_q=q, sample_k=k, sample_v=v, sample_o=o, sample_lse=lse, thd=True)
    assert api.check_support() and api.thd_stats_head_major and api.thd_stats_head_stride == s
    lse_tm = torch.empty(s * h, dtype=torch.float32, device="cuda").as_strided((b, h, s), (s * h, 1, h))
    api = SdpaFwdDslSm100(sample_q=q, sample_k=k, sample_v=v, sample_o=o, sample_lse=lse_tm, thd=True)
    assert api.check_support() and not api.thd_stats_head_major

    # THD execute keeps the same strict presence contract in both directions:
    # the raises fire before any packing or launch.
    api = SdpaFwdDslSm100(sample_q=q, sample_k=k, sample_v=v, sample_o=o, sample_lse=lse_tm, thd=True)
    assert api.check_support()
    api.compile()
    with pytest.raises(ValueError, match="lse_tensor is required"):
        api.execute(q_tensor=q, k_tensor=k, v_tensor=v, o_tensor=o, seq_q_lens=seq_kv, seq_kv_lens=seq_kv)
    api = SdpaFwdDslSm100(sample_q=q, sample_k=k, sample_v=v, sample_o=o, thd=True)
    assert api.check_support()
    api.compile()
    with pytest.raises(ValueError, match="without an LSE output"):
        api.execute(q_tensor=q, k_tensor=k, v_tensor=v, o_tensor=o, seq_q_lens=seq_kv, seq_kv_lens=seq_kv, lse_tensor=lse_tm)


@pytest.mark.L0
@pytest.mark.parametrize("length_device", ["cpu", "meta"])
def test_dsl_sm100_q_trim_rejects_non_cuda_lengths(monkeypatch, length_device):
    """A dense Q-length buffer becomes a raw address: reject host/meta storage before launch."""
    _require_dsl()
    from cudnn.sdpa.fwd.api_dsl import SdpaFwdDslSm100

    b, h, s, d = 2, 4, 128, 128
    q, k, v = (_bhsd(b, h, s, d, torch.float16) for _ in range(3))
    o = torch.empty_like(q)
    api = SdpaFwdDslSm100(sample_q=q, sample_k=k, sample_v=v, sample_o=o, seq_q_lens_present=True, seq_kv_lens_present=True)
    assert api.check_support()
    launches = []
    # Stop at the launch boundary: the unfixed adapter must fail this test
    # without handing an invalid pointer to a real kernel and poisoning CUDA.
    monkeypatch.setattr(api, "_compiled_kernel", lambda *args, **kwargs: launches.append(args))
    q_lens = torch.full((b,), s, dtype=torch.int32, device=length_device)
    kv_lens = torch.full((b,), s, dtype=torch.int32, device=q.device)
    with pytest.raises(ValueError, match="seq_q_lens must be a CUDA tensor on the same device as q_tensor"):
        api.execute(q_tensor=q, k_tensor=k, v_tensor=v, o_tensor=o, seq_q_lens=q_lens, seq_kv_lens=kv_lens)
    assert not launches


@pytest.mark.L0
@pytest.mark.parametrize("storage_order", [(0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0), None])
@pytest.mark.parametrize("pack_gqa", [False, True], ids=["unpacked", "packed"])
@torch_fork_set_rng(seed=0)
def test_dsl_sm100_thd_padded_stats_in_a_non_self_inverse_layout(storage_order, pack_gqa):
    """A padded Stats whose (b, h, s_max) storage order is (h, s_max, b) --
    logical strides (1, s_max*b, b). The order and its inverse differ, and the
    wrong one pins the h axis to stride 1 in the compiled fake, so the kernel
    (whose other strides are dynamic) binds a layout the buffer does not have.
    Rows must equal the contiguous layout's, tails -inf."""
    _require_dsl()
    from cudnn.sdpa.fwd.api_dsl import SdpaFwdDslSm100

    b, h, s, d = 2, 4, 256, 128
    q = _bhsd(b, h, s, d, torch.float16)
    k, v = (_bhsd(b, 1 if pack_gqa else h, s, d, torch.float16) for _ in range(2))
    o = torch.empty_like(q)
    lens = torch.tensor([200, 150], dtype=torch.int32, device="cuda")

    def run(lse, packed=False):
        api = SdpaFwdDslSm100(sample_q=q, sample_k=k, sample_v=v, sample_o=o, sample_lse=lse, thd=True, thd_stats_padded=True, pack_gqa=packed)
        assert api.check_support()
        api.compile()
        api.execute(q_tensor=q, k_tensor=k, v_tensor=v, o_tensor=o, seq_q_lens=lens, seq_kv_lens=lens, lse_tensor=lse)
        torch.cuda.synchronize()
        return api

    ref = torch.full((b, h, s), float("nan"), dtype=torch.float32, device="cuda")
    run(ref)
    shape = (b, h, s)
    strides, span = [0, 0, 0], 2 if storage_order is None else 1
    for axis in reversed(storage_order or (0, 1, 2)):
        strides[axis] = span
        span *= shape[axis]
    hsb = torch.empty_strided(shape, strides, dtype=torch.float32, device="cuda").fill_(float("nan"))
    api = run(hsb, packed=pack_gqa)
    # The prepared host carries the caller's actual strides, including gaps;
    # no compact fake tensor or inverse permutation is left to infer them.
    assert api._thd_spec.lse_stride == tuple(strides)
    for i, n in enumerate(lens.tolist()):
        torch.testing.assert_close(hsb[i, :, :n], ref[i, :, :n], atol=0, rtol=0)
        assert torch.isneginf(hsb[i, :, n:]).all(), f"batch {i}: rows past the length are not -inf"


@pytest.mark.L0
@torch_fork_set_rng(seed=0)
def test_dsl_sm100_thd_padded_stats_from_a_fresh_thread_with_a_workspace():
    """execute() on a thread that never touched CUDA, with the caller's workspace: the padded-Stats
    seed (a driver memset) and the launch both need the calling thread's context bound FIRST -- for a
    live batch, for all-zero lengths over addressable buffers (the binder sizes the launch from the
    buffers, so this still launches), and for a zero-CAPACITY packed Q / O, which seeds -inf and
    returns without launching."""
    _require_dsl()
    import threading

    from cudnn.sdpa.fwd.api_dsl import SdpaFwdDslSm100

    b, h, s, d = 2, 4, 256, 128
    q, k, v = (_bhsd(b, h, s, d, torch.float16) for _ in range(3))
    o = torch.empty_like(q)
    lse = torch.full((b, h, s), float("nan"), dtype=torch.float32, device="cuda")
    api = SdpaFwdDslSm100(sample_q=q, sample_k=k, sample_v=v, sample_o=o, sample_lse=lse, thd=True, thd_stats_padded=True)
    assert api.check_support()
    api.compile()
    ws = torch.empty(max(api.scratch_workspace_bytes(), 1), dtype=torch.uint8, device="cuda")
    outcome = {}
    launches = []
    spec = api._thd_spec
    fn = spec.fn
    spec.fn = lambda *args: launches.append(1) or fn(*args)  # counts the positional-entry launches
    native = spec.native
    if native is not None:
        spec.native = type(native)(spec)

    def run(lens, q_buf=q, o_buf=o):
        try:
            api.execute(q_tensor=q_buf, k_tensor=k, v_tensor=v, o_tensor=o_buf, seq_q_lens=lens, seq_kv_lens=lens, lse_tensor=lse, workspace=ws)
            torch.cuda.synchronize()
            outcome["ok"] = True
        except BaseException as exc:  # pragma: no cover - reported below
            outcome["err"] = exc

    def on_fresh_thread(*args):
        outcome.clear()
        launches.clear()
        lse.fill_(float("nan"))
        t = threading.Thread(target=run, args=args, daemon=True)
        t.start()
        t.join(timeout=120)
        assert not t.is_alive() and outcome.get("ok"), outcome.get("err")

    try:
        for lens in (torch.tensor([200, 150], dtype=torch.int32, device="cuda"), torch.zeros(b, dtype=torch.int32, device="cuda")):
            on_fresh_thread(lens)
            assert launches == [1], "addressable buffers launch once, whatever the lengths"
            for i, n in enumerate(lens.tolist()):
                assert torch.isneginf(lse[i, :, n:]).all(), f"batch {i}: rows past the length are not -inf"
                assert not torch.isnan(lse[i, :, :n]).any(), f"batch {i}: live rows unwritten"
        # zero capacity: no addressable Q / O row, so the declared seed runs and the kernel is never launched
        on_fresh_thread(torch.zeros(b, dtype=torch.int32, device="cuda"), q[:, :, :0, :], o[:, :, :0, :])
        assert launches == [], "a zero-capacity call must not launch"
        assert torch.isneginf(lse).all(), "every declared Stats row reads -inf after the seed"
    finally:
        spec.fn = fn
        spec.native = native


@pytest.mark.L0
@torch_fork_set_rng(seed=0)
def test_dsl_sm100_thd_padded_stats_execute_checks_the_buffer():
    """A per-batch padded Stats buffer is bound through the DECLARED (b, h, s_max)
    strides, so execute() first checks that the runtime buffer is exactly
    B*H_q*s_max fp32 values: a larger or smaller storage would be silently
    re-addressed (or fail inside as_strided) otherwise. The right-sized buffer
    runs, and its rows past each sequence's length read -inf."""
    _require_dsl()
    from cudnn.sdpa.fwd.api_dsl import SdpaFwdDslSm100

    b, h, s, d = 2, 4, 256, 128
    q, k, v = (_bhsd(b, h, s, d, torch.float16) for _ in range(3))
    o = torch.empty_like(q)
    lse = torch.full((b, h, s), float("nan"), dtype=torch.float32, device="cuda")
    lens = torch.tensor([200, 150], dtype=torch.int32, device="cuda")
    api = SdpaFwdDslSm100(sample_q=q, sample_k=k, sample_v=v, sample_o=o, sample_lse=lse, thd=True, thd_stats_padded=True)
    assert api.check_support() and api.thd_stats_padded
    api.compile()
    with pytest.raises(ValueError, match="padded lse_tensor must have"):
        api.execute(
            q_tensor=q,
            k_tensor=k,
            v_tensor=v,
            o_tensor=o,
            seq_q_lens=lens,
            seq_kv_lens=lens,
            lse_tensor=torch.empty(b, h, s + 1, dtype=torch.float32, device="cuda"),
        )
    with pytest.raises(ValueError, match="padded lse_tensor must have"):
        api.execute(q_tensor=q, k_tensor=k, v_tensor=v, o_tensor=o, seq_q_lens=lens, seq_kv_lens=lens, lse_tensor=lse[:, :, :-1])
    with pytest.raises(ValueError, match="lse_tensor must be on"):  # a host pointer would reach the raw CUDA fill
        api.execute(q_tensor=q, k_tensor=k, v_tensor=v, o_tensor=o, seq_q_lens=lens, seq_kv_lens=lens, lse_tensor=lse.cpu())
    with pytest.raises(ValueError, match="lse_tensor must be float32"):
        api.execute(q_tensor=q, k_tensor=k, v_tensor=v, o_tensor=o, seq_q_lens=lens, seq_kv_lens=lens, lse_tensor=lse.to(torch.bfloat16))
    api.execute(q_tensor=q, k_tensor=k, v_tensor=v, o_tensor=o, seq_q_lens=lens, seq_kv_lens=lens, lse_tensor=lse)
    torch.cuda.synchronize()
    for i, n in enumerate(lens.tolist()):
        assert torch.isfinite(lse[i, :, :n]).all(), f"batch {i}: valid rows not written"
        assert torch.isneginf(lse[i, :, n:]).all(), f"batch {i}: rows past the length are not -inf"


@pytest.mark.L0
@pytest.mark.parametrize("d", _FLAVORS, ids=_FLAVOR_IDS)
@pytest.mark.parametrize("dtype", _DTYPES, ids=_DTYPE_IDS)
@torch_fork_set_rng(seed=0)
def test_dsl_sm100_gqa(dtype, d):
    """GQA: H_q=8, H_kv=2 (K/V shared across groups), causal."""
    _require_dsl()
    b, h_q, h_kv, s = 2, 8, 2, 256
    scale = 1.0 / math.sqrt(d)
    q = _bhsd(b, h_q, s, d, dtype)
    k = _bhsd(b, h_kv, s, d, dtype)
    v = _bhsd(b, h_kv, s, d, dtype)
    o = _run_dsl_graph(q, k, v, scale=scale, dtype=dtype, sdpa_kwargs=dict(use_causal_mask=True))
    o_ref = _ref_sdpa_full(q, k, v, scale=scale, is_causal=True)
    torch.testing.assert_close(o, o_ref, atol=5e-2, rtol=3e-2)


@pytest.mark.L0
@pytest.mark.parametrize("d_qk,d_v", [(128, 128), (192, 128), (256, 256), (512, 512)], ids=["d128", "d192_d128", "d256", "d512"])
@pytest.mark.parametrize("h_q,h_kv", [(8, 4), (8, 2), (8, 1)], ids=["g2", "g4", "mqa"])
@torch_fork_set_rng(seed=0)
def test_dsl_sm100_dense_gqa_ratios(d_qk, d_v, h_q, h_kv):
    """DENSE GQA/MQA across every ratio and every native f16 shape.

    `test_dsl_sm100_gqa` above covers ONE ratio (8:2) and MQA (h_kv=1) appeared
    only inside the PackGQA cases -- which the Rubin f16 row declines -- so the
    widest head-sharing case went untested on exactly the shapes this arch
    serves.  Dense GQA is NATIVE: `qh_per_kh` is threaded to the kernel, which
    maps a Q head to its KV head; nothing expands K/V.  A wrong mapping is
    therefore a silent wrong answer, and MQA is the case where an off-by-one
    still lands on a VALID head and so cannot fault.

    The FP8 and MXFP8 suites carry the same sweep."""
    _require_dsl()
    b, s = 2, 256
    scale = 1.0 / math.sqrt(d_qk)
    q = _bhsd(b, h_q, s, d_qk, torch.float16)
    k = _bhsd(b, h_kv, s, d_qk, torch.float16)
    v = _bhsd(b, h_kv, s, d_v, torch.float16)
    o = _run_dsl_graph(q, k, v, scale=scale, dtype=torch.float16, sdpa_kwargs=dict(use_causal_mask=True))
    o_ref = _ref_sdpa_full(q, k, v, scale=scale, is_causal=True)
    torch.testing.assert_close(o, o_ref, atol=5e-2, rtol=3e-2)


# --- PackGQA: TILE_M/G tokens x G query heads per tile -------
def _pack_gqa_case(d, h_q, h_kv, s_q, s_kv, dtype, *, sdpa_kwargs):
    q = _bhsd(2, h_q, s_q, d, dtype)
    k = _bhsd(2, h_kv, s_kv, d, dtype)
    v = _bhsd(2, h_kv, s_kv, d, dtype)
    scale = 1.0 / math.sqrt(d)
    o = _run_dsl_graph(q, k, v, scale=scale, dtype=dtype, sdpa_kwargs=sdpa_kwargs, pack_gqa=True)
    return q, k, v, scale, o


@_skip_pack_gqa_on_rubin
@pytest.mark.L0
@torch_fork_set_rng(seed=0)
def test_dsl_sm100_pack_gqa_false_pinned():
    """pack_gqa=False pinned on a GQA graph runs the classic unpacked kernel
    and matches the reference — the knob's False side verified numerically,
    independent of what the auto rule would rank first on this device."""
    _require_dsl()
    d, h_q, h_kv = 128, 8, 2
    q = _bhsd(2, h_q, 40, d, torch.float16)
    k = _bhsd(2, h_kv, 256, d, torch.float16)
    v = _bhsd(2, h_kv, 256, d, torch.float16)
    scale = 1.0 / math.sqrt(d)
    o = _run_dsl_graph(q, k, v, scale=scale, dtype=torch.float16, sdpa_kwargs=dict(use_causal_mask=True), pack_gqa=False)
    o_ref = _ref_sdpa_full(q, k, v, scale=scale, is_causal=True)
    torch.testing.assert_close(o, o_ref, atol=5e-2, rtol=3e-2)


@_skip_pack_gqa_on_rubin
@pytest.mark.L0
@pytest.mark.parametrize(
    "h_q,h_kv",
    [(8, 4), (8, 2), (8, 1), (16, 1)],
    ids=["g2", "g4", "g8_mqa", "g16_mqa"],
)
@pytest.mark.parametrize("d", [128, 256], ids=["d128", "d256"])
@torch_fork_set_rng(seed=0)
def test_dsl_sm100_pack_gqa_ratios(d, h_q, h_kv):
    """Packed plans across GQA ratios (incl. MQA), causal, tile-unaligned s_q."""
    _require_dsl()
    q, k, v, scale, o = _pack_gqa_case(d, h_q, h_kv, 40, 256, torch.float16, sdpa_kwargs=dict(use_causal_mask=True))
    o_ref = _ref_sdpa_full(q, k, v, scale=scale, is_causal=True)
    torch.testing.assert_close(o, o_ref, atol=5e-2, rtol=3e-2)


@_skip_pack_gqa_on_rubin
@pytest.mark.L1
@pytest.mark.parametrize("h_q,h_kv", [(8, 2), (64, 1), (128, 1)], ids=["g4", "g64_mqa", "g128_mqa"])
@pytest.mark.parametrize("dtype", _DTYPES, ids=_DTYPE_IDS)
@torch_fork_set_rng(seed=0)
def test_dsl_sm100_pack_gqa_d512(dtype, h_q, h_kv):
    """Packed d512 flavor (SPLIT_PIPELINE / cga4; epilogue in the softmax WG).

    G=64 packs 2 tokens per tile and G=128 one token per tile — the whole
    tile is a single token's head family (MQA decode geometry)."""
    _require_dsl()
    q, k, v, scale, o = _pack_gqa_case(512, h_q, h_kv, 40, 256, dtype, sdpa_kwargs=dict(use_causal_mask=True))
    o_ref = _ref_sdpa_full(q, k, v, scale=scale, is_causal=True)
    torch.testing.assert_close(o, o_ref, atol=5e-2, rtol=3e-2)


@_skip_pack_gqa_on_rubin
@pytest.mark.L0
@pytest.mark.parametrize("h_q,s_q", [(64, 1), (64, 3), (128, 4)], ids=["g64_q1", "g64_q3_mtp", "g128_q4_mtp"])
@torch_fork_set_rng(seed=0)
def test_dsl_sm100_pack_gqa_d512_mqa_decode(h_q, s_q):
    """MQA decode/MTP geometry on d512 (single shared KV head, long cache):
    q_tokens 1-4 against s_kv=2048 with a bottom-right band — the packed
    tile is dominated by one token's head family, and the whole q span fits
    inside one packed tile span."""
    _require_dsl()
    dtype = torch.bfloat16
    q = _bhsd(2, h_q, s_q, 512, dtype)
    k = _bhsd(2, 1, 2048, 512, dtype)
    v = _bhsd(2, 1, 2048, 512, dtype)
    scale = 1.0 / math.sqrt(512)
    kw = dict(use_causal_mask_bottom_right=True) if s_q > 1 else dict()
    o = _run_dsl_graph(q, k, v, scale=scale, dtype=dtype, sdpa_kwargs=kw, pack_gqa=True)
    o_ref = _ref_sdpa_full(q, k, v, scale=scale, is_causal=s_q > 1, bottom_right=s_q > 1)
    torch.testing.assert_close(o, o_ref, atol=5e-2, rtol=3e-2)


@_skip_pack_gqa_on_rubin
@pytest.mark.L1
@pytest.mark.parametrize("dtype", _DTYPES, ids=_DTYPE_IDS)
@torch_fork_set_rng(seed=0)
def test_dsl_sm100_pack_gqa_d192_d128(dtype):
    """Packed native DSv3 shape (d_qk=192 / d_v=128, QO_ALIAS, LPT-only)."""
    _require_dsl()
    b, h_q, h_kv, s_q, s_kv = 2, 8, 2, 40, 256
    scale = 1.0 / math.sqrt(192)
    q = _bhsd(b, h_q, s_q, 192, dtype)
    k = _bhsd(b, h_kv, s_kv, 192, dtype)
    v = _bhsd(b, h_kv, s_kv, 128, dtype)
    o = _run_dsl_graph(q, k, v, scale=scale, dtype=dtype, sdpa_kwargs=dict(use_causal_mask=True), pack_gqa=True)
    o_ref = _ref_sdpa_full(q, k, v, scale=scale, is_causal=True)
    torch.testing.assert_close(o, o_ref, atol=5e-2, rtol=3e-2)


@_skip_pack_gqa_on_rubin
@pytest.mark.L0
@pytest.mark.parametrize(
    "d,h_q,h_kv,s_q",
    [
        # d128: CGA token span 512/G.  G=8: sub-span (8), exact span (64), tail (100).
        (128, 64, 8, 8),
        (128, 64, 8, 64),
        (128, 64, 8, 100),
        # d256: CGA token span 256/G.  G=16: sub-span (4), exact span (16), tail (25).
        (256, 32, 2, 4),
        (256, 32, 2, 16),
        (256, 32, 2, 25),
    ],
    ids=["d128_subspan", "d128_exact", "d128_tail", "d256_subspan", "d256_exact", "d256_tail"],
)
@torch_fork_set_rng(seed=0)
def test_dsl_sm100_pack_gqa_tiles(d, h_q, h_kv, s_q):
    """Packed tile geometry edges: s_q*G below / at / past the CGA tile span."""
    _require_dsl()
    q, k, v, scale, o = _pack_gqa_case(d, h_q, h_kv, s_q, 256, torch.float16, sdpa_kwargs=dict(use_causal_mask=True))
    o_ref = _ref_sdpa_full(q, k, v, scale=scale, is_causal=True)
    torch.testing.assert_close(o, o_ref, atol=5e-2, rtol=3e-2)


@_skip_pack_gqa_on_rubin
@pytest.mark.L1
@pytest.mark.parametrize("s_q", [1, 129, 1023, 2048])
@torch_fork_set_rng(seed=0)
def test_dsl_sm100_pack_gqa_tiles_deep(s_q):
    """Packed multi-wave / odd-length shapes (persistent scheduler wraps)."""
    _require_dsl()
    q, k, v, scale, o = _pack_gqa_case(128, 64, 8, s_q, 2048, torch.float16, sdpa_kwargs=dict(use_causal_mask=True))
    o_ref = _ref_sdpa_full(q, k, v, scale=scale, is_causal=True)
    torch.testing.assert_close(o, o_ref, atol=5e-2, rtol=3e-2)


@_skip_pack_gqa_on_rubin
@pytest.mark.L0
@pytest.mark.parametrize(
    "mask",
    ["none", "causal", "causal_br", "swa", "band_right", "padded", "sink_swa"],
)
@torch_fork_set_rng(seed=0)
def test_dsl_sm100_pack_gqa_features(mask):
    """Packed plans x the dense mask/sink/stats envelope, with LSE checked —
    the packed epilogue scatters LSE across G head rows and reads per-row
    sinks, so stats are the sharpest probe of the row-identity math."""
    _require_dsl()
    d, b, h_q, h_kv, s_q, s_kv = 128, 2, 8, 2, 40, 256
    dtype = torch.float16
    scale = 1.0 / math.sqrt(d)
    q = _bhsd(b, h_q, s_q, d, dtype)
    k = _bhsd(b, h_kv, s_kv, d, dtype)
    v = _bhsd(b, h_kv, s_kv, d, dtype)
    kw = dict()
    ref = dict()
    seq_len_kv = None
    sink = None
    if mask == "causal":
        kw, ref = dict(use_causal_mask=True), dict(is_causal=True)
    elif mask == "causal_br":
        kw, ref = dict(use_causal_mask_bottom_right=True), dict(is_causal=True, bottom_right=True)
    elif mask == "swa":
        kw, ref = dict(use_causal_mask=True, sliding_window_length=17), dict(is_causal=True, swa_window=16)
    elif mask == "band_right":
        # diagonal_band_right_bound implies the causal diagonal (the graph API
        # rejects combining it with use_causal_mask).
        kw, ref = dict(diagonal_band_right_bound=8), dict(is_causal=True, band_right=8)
    elif mask == "padded":
        seq_len_kv = torch.tensor([180, 240], dtype=torch.int32, device="cuda").view(b, 1, 1, 1)
        ref = dict(seq_kv_lens=seq_len_kv.flatten())
    elif mask == "sink_swa":
        sink = torch.randn(1, h_q, 1, 1, dtype=torch.float32, device="cuda")
        kw, ref = dict(use_causal_mask=True, sliding_window_length=17), dict(is_causal=True, swa_window=16, sinks=sink.flatten())
    o, lse = _run_dsl_graph(q, k, v, scale=scale, dtype=dtype, sdpa_kwargs=kw, seq_len_kv=seq_len_kv, sink=sink, pack_gqa=True, return_stats=True)
    o_ref, lse_ref = _ref_sdpa_full(q, k, v, scale=scale, return_stats=True, **ref)
    torch.testing.assert_close(o, o_ref, atol=5e-2, rtol=3e-2)
    torch.testing.assert_close(lse.squeeze(-1), lse_ref, atol=5e-2, rtol=3e-2)


@_skip_pack_gqa_on_rubin
@pytest.mark.L0
@torch_fork_set_rng(seed=0)
def test_dsl_sm100_pack_gqa_qtrim():
    """Packed dense padded-Q trim: rows past seq_len_q[b] write O := 0 and
    LSE := -inf — under packing the trim predicate is per-TOKEN, exercised
    here with per-batch lengths that are not multiples of the token span."""
    _require_dsl()
    d, b, h_q, h_kv, s_q, s_kv = 128, 2, 8, 2, 128, 256
    dtype = torch.float16
    scale = 1.0 / math.sqrt(d)
    q = _bhsd(b, h_q, s_q, d, dtype)
    k = _bhsd(b, h_kv, s_kv, d, dtype)
    v = _bhsd(b, h_kv, s_kv, d, dtype)
    q_lens = [37, 90]
    kv_lens = [180, 240]
    seq_len_q = torch.tensor(q_lens, dtype=torch.int32, device="cuda").view(b, 1, 1, 1)
    seq_len_kv = torch.tensor(kv_lens, dtype=torch.int32, device="cuda").view(b, 1, 1, 1)
    o, lse = _run_dsl_graph(
        q, k, v, scale=scale, dtype=dtype, sdpa_kwargs=dict(use_causal_mask=True), seq_len_kv=seq_len_kv, seq_len_q=seq_len_q, pack_gqa=True, return_stats=True
    )
    o_ref, lse_ref = _ref_sdpa_full(q, k, v, scale=scale, is_causal=True, seq_kv_lens=seq_len_kv.flatten(), return_stats=True)
    for i, ql in enumerate(q_lens):
        o_ref[i, :, ql:, :] = 0.0
        lse_ref[i, :, ql:] = float("-inf")
    torch.testing.assert_close(o, o_ref, atol=5e-2, rtol=3e-2)
    torch.testing.assert_close(lse.squeeze(-1), lse_ref, atol=5e-2, rtol=3e-2)


@_skip_pack_gqa_on_rubin
@pytest.mark.L0
@pytest.mark.parametrize("d", [128, 256], ids=["d128", "d256"])
@pytest.mark.parametrize("h_q,h_kv", [(24, 2), (12, 2)], ids=["g12_packs4", "g6_packs2"])
@pytest.mark.parametrize("s_q", [1, 2, 4, 8])
@torch_fork_set_rng(seed=0)
def test_dsl_sm100_pack_gqa_partial_group(d, h_q, h_kv, s_q):
    """Partial PackGQA on the dense path: a GQA group that does not divide the
    128-row tile packs its largest divisor that does (G=12 -> 4 heads per token
    row-group, three packed heads per KV head; G=6 -> 2).  Decode / MTP shape
    with per-batch KV lengths and bottom-right causal at S_q > 1, Stats checked:
    the packed epilogue scatters LSE over p head rows, the mask predicate is per
    token and the KV head is packed head // (G / p).  The causal shapes ride the
    LPT_L2 primary, whose L2 groups are the G / p packed heads of one KV head."""
    _require_dsl()
    b, s_kv = 2, 300
    dtype = torch.bfloat16 if d == 256 else torch.float16
    scale = 1.0 / math.sqrt(d)
    q = _bhsd(b, h_q, s_q, d, dtype)
    k = _bhsd(b, h_kv, s_kv, d, dtype)
    v = _bhsd(b, h_kv, s_kv, d, dtype)
    seq_len_kv = torch.tensor([300, 129], dtype=torch.int32, device="cuda").view(b, 1, 1, 1)
    kw = dict(use_causal_mask_bottom_right=True) if s_q > 1 else dict()
    o, lse = _run_dsl_graph(q, k, v, scale=scale, dtype=dtype, sdpa_kwargs=kw, seq_len_kv=seq_len_kv, pack_gqa=True, return_stats=True)
    o_ref, lse_ref = _ref_sdpa_full(q, k, v, scale=scale, is_causal=s_q > 1, bottom_right=s_q > 1, seq_kv_lens=seq_len_kv.flatten(), return_stats=True)
    torch.testing.assert_close(o, o_ref, atol=5e-2, rtol=3e-2)
    torch.testing.assert_close(lse.squeeze(-1), lse_ref, atol=5e-2, rtol=3e-2)


@_skip_pack_gqa_on_rubin
@pytest.mark.L0
@torch_fork_set_rng(seed=0)
def test_dsl_sm100_pack_gqa_knob_contract():
    """pack_gqa is honored-or-ineligible: no packed plan exists for MHA or a
    ratio that shares no factor with tile_m, a ratio that shares one but does
    not divide it packs that factor (partial PackGQA), and an unpacked plan
    always exists."""
    _require_dsl()
    import cudnn

    def _plans_for(h_q, h_kv, s, b=2):
        d, dtype = 128, torch.float16
        g = cudnn.pygraph(io_data_type=cudnn.data_type.HALF, intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)
        q = g.tensor_like(_bhsd(b, h_q, s, d, dtype))
        k = g.tensor_like(_bhsd(b, h_kv, s, d, dtype))
        v = g.tensor_like(_bhsd(b, h_kv, s, d, dtype))
        o, _ = g.sdpa(name="sdpa", q=q, k=k, v=v, generate_stats=False, attn_scale=1.0 / math.sqrt(d), use_causal_mask=True)
        o.set_output(True).set_dim((b, h_q, s, d)).set_stride((s * h_q * d, d, h_q * d, 1))
        g.validate()
        g.build_operation_graph()
        g.create_execution_plans([cudnn.heur_mode.A])
        name = half_engine_names(_ARCH)
        out = []
        for i in range(len(g.plans)):
            pn = g.get_plan_name_at_index(i)
            if _is_plan_for(pn, name):
                out.append(getattr(g.plans[i].knobs, "pack_gqa", None))
        return out

    # MHA: only unpacked plans.
    pg = _plans_for(8, 8, 64)
    assert pg and True not in pg, f"MHA graph must not rank a packed plan; got {pg}"
    # ratios with no factor in common with tile_m (G=3, G=5): only unpacked plans.
    pg = _plans_for(6, 2, 64)
    assert pg and True not in pg, f"ratio-3 graph must not rank a packed plan; got {pg}"
    pg = _plans_for(10, 2, 64)
    assert pg and True not in pg, f"ratio-5 graph must not rank a packed plan; got {pg}"
    # INVERTED (partial PackGQA): a ratio that shares a factor with tile_m but
    # does not divide it packs that factor (G=6 -> 2 heads per row group,
    # G=12 -> 4) and ranks packed first at small s_q like any other GQA group.
    pg = _plans_for(12, 2, 64)
    assert pg[0] is True and False in pg, f"ratio-6 graph should rank packed first with unpacked runner-up; got {pg}"
    pg = _plans_for(24, 2, 64)
    assert pg[0] is True and False in pg, f"ratio-12 graph should rank packed first with unpacked runner-up; got {pg}"
    # GQA small s_q (s_q < the CGA tile): both variants ranked, packed
    # first — the rule is shape-only, so no batch/SM-count staging needed.
    pg = _plans_for(64, 8, 64)
    assert pg[0] is True and False in pg, f"small-s_q GQA should rank packed first with unpacked runner-up; got {pg}"
    # GQA full prefill under the causal band: both variants ranked, PACKED first
    # (heuristics._sm100_banded_gqa_packs -- B200-measured on the llama 3.1
    # layer: bf16 S=2K 1.23x -> 0.99x of cuDNN, 8K/32K neutral-to-better);
    # the unpacked plan stays the runner-up for autotune.
    pg = _plans_for(64, 8, 8192)
    assert pg[0] is True and False in pg, f"full-prefill causal GQA should rank packed first with unpacked runner-up; got {pg}"


# THD/varlen: packed [T,H,D] + per-operand ragged_offset (exclusive-prefix-sum of
# seq_len) + seq_len_q/kv + use_padding_mask. Each sequence attends only within
# itself (no cross-sequence attention).
@pytest.mark.L0
@pytest.mark.parametrize("d", _FLAVORS, ids=_FLAVOR_IDS)
@pytest.mark.parametrize("dtype", _DTYPES, ids=_DTYPE_IDS)
@torch_fork_set_rng(seed=0)
def test_dsl_sm100_thd(dtype, d):
    """THD/varlen self-attention, per-sequence causal; two packed sequences of unequal length (tight offsets).

    The public graph declines the legs that never read the bound offsets (a padded layout would be mis-addressed; the audit
    in test_sdpa_fwd_thd_padded_audit.py owns that contract); this tight layout keeps running their kernel path."""
    _require_dsl()
    import cudnn

    dev = "cuda"
    H = 8
    seq_lens = [200, 150]
    B = len(seq_lens)
    S_max = max(seq_lens)
    T = sum(seq_lens)
    cu = [0]
    for s in seq_lens:
        cu.append(cu[-1] + s)
    scale = 1.0 / math.sqrt(d)

    q_pk = torch.randn(T, H, d, device=dev, dtype=dtype)
    k_pk = torch.randn(T, H, d, device=dev, dtype=dtype)
    v_pk = torch.randn(T, H, d, device=dev, dtype=dtype)

    # Dense-sized storage [B*S_max*H*D] with the packed data in the first T*H*D
    # elements, viewed as dense [B,H,S_max,D]; ragged_offset maps each sequence to
    # its packed slice.
    stride = (S_max * H * d, d, H * d, 1)

    def _dense_buf(packed):
        stor = torch.zeros(B * S_max * H * d, device=dev, dtype=dtype)
        stor[: T * H * d] = packed.reshape(-1)
        return stor, stor.as_strided((B, H, S_max, d), stride)

    q_stor, q_gpu = _dense_buf(q_pk)
    k_stor, k_gpu = _dense_buf(k_pk)
    v_stor, v_gpu = _dense_buf(v_pk)
    o_stor = torch.zeros(B * S_max * H * d, device=dev, dtype=dtype)
    o_gpu = o_stor.as_strided((B, H, S_max, d), stride)

    slq = torch.tensor(seq_lens, dtype=torch.int32, device=dev).view(B, 1, 1, 1)
    slk = slq.clone()
    cu_t = torch.tensor(cu, dtype=torch.int64, device=dev)
    ro = (cu_t * H * d).view(B + 1, 1, 1, 1)

    io = cudnn.data_type.HALF if dtype == torch.float16 else cudnn.data_type.BFLOAT16
    g = cudnn.pygraph(io_data_type=io, intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)
    tq = g.tensor(dim=[B, H, S_max, d], stride=list(stride), data_type=io, name="q")
    tk = g.tensor(dim=[B, H, S_max, d], stride=list(stride), data_type=io, name="k")
    tv = g.tensor(dim=[B, H, S_max, d], stride=list(stride), data_type=io, name="v")
    sq = g.tensor_like(slq)
    skv = g.tensor_like(slk)
    qro = g.tensor_like(ro)
    kro = g.tensor_like(ro)
    vro = g.tensor_like(ro)
    oro = g.tensor_like(ro)
    tq.set_ragged_offset(qro)
    tk.set_ragged_offset(kro)
    tv.set_ragged_offset(vro)
    o, _ = g.sdpa(
        name="sdpa", q=tq, k=tk, v=tv, generate_stats=False, attn_scale=scale, use_causal_mask=True, use_padding_mask=True, seq_len_q=sq, seq_len_kv=skv
    )
    o.set_output(True).set_dim([B, H, S_max, d]).set_stride(list(stride))
    o.set_ragged_offset(oro)

    g.validate()
    g.build_operation_graph()
    g.create_execution_plans([cudnn.heur_mode.A])
    _select_engine(g, half_engine_names(_ARCH))
    g.check_support()
    g.build_plans()
    vp = {tq: q_gpu, tk: k_gpu, tv: v_gpu, o: o_gpu, sq: slq, skv: slk, qro: ro, kro: ro, vro: ro, oro: ro}
    g.execute(vp, torch.empty(max(g.get_workspace_size(), 1), device=dev, dtype=torch.uint8))
    torch.cuda.synchronize()

    o_ref = torch.zeros(T, H, d, device=dev, dtype=dtype)
    for b in range(B):
        lo, hi = cu[b], cu[b + 1]
        qb = q_pk[lo:hi].permute(1, 0, 2).unsqueeze(0)
        kb = k_pk[lo:hi].permute(1, 0, 2).unsqueeze(0)
        vb = v_pk[lo:hi].permute(1, 0, 2).unsqueeze(0)
        ob = _ref_sdpa_full(qb, kb, vb, scale=scale, is_causal=True)
        o_ref[lo:hi] = ob.squeeze(0).permute(1, 0, 2)

    o_out = o_stor[: T * H * d].reshape(T, H, d)
    torch.testing.assert_close(o_out, o_ref, atol=5e-2, rtol=3e-2)


# Issue #624: a THD caller binds K/V at BUFFER CAPACITY, not at the packed
# total, and the descriptor extent is the host-derived capacity. Rows in
# [total, capacity) are therefore inside the extent and get loaded. They are
# masked, so P == 0 -- but 0 * NaN == NaN, so an UNINITIALIZED capacity tail
# wipes whole tiles of O. The setup kernel patches the K/V descriptor extent to
# the packed total cu_k[B] device-side so those rows are TMA-OOB and land as
# exact zeros instead. Total 397 is deliberately not a multiple of TILE_N, so
# the last sequence's tail tile steps past it.
@pytest.mark.L0
# (d_qk, d_v) rather than a single d: d192/d128 is its own kernel flavor, and
# a single-d parametrization cannot reach it.
@pytest.mark.parametrize("d_qk,d_v", [(128, 128), (192, 128), (256, 256), (512, 512)], ids=["llama", "dsv3", "qwen", "dsv4"])
@pytest.mark.parametrize("dtype", _DTYPES, ids=_DTYPE_IDS)
@torch_fork_set_rng(seed=0)
def test_dsl_sm100_thd_nan_capacity_tail(dtype, d_qk, d_v):
    """THD with a NaN-poisoned capacity tail: O must be finite and correct."""
    _require_dsl()
    import cudnn

    dev = "cuda"
    H = 8
    seq_lens = [200, 150, 47]
    B = len(seq_lens)
    S_max = max(seq_lens)
    T = sum(seq_lens)
    cu = [0]
    for s_i in seq_lens:
        cu.append(cu[-1] + s_i)
    scale = 1.0 / math.sqrt(d_qk)

    q_pk = torch.randn(T, H, d_qk, device=dev, dtype=dtype)
    k_pk = torch.randn(T, H, d_qk, device=dev, dtype=dtype)
    v_pk = torch.randn(T, H, d_v, device=dev, dtype=dtype)

    def _stride(dd):
        return (S_max * H * dd, dd, H * dd, 1)

    def _poisoned_buf(packed, dd):
        """Capacity-sized storage; only [0, T) is live, the tail is NaN.

        Returns the strided view only -- it keeps the storage alive, so there
        is no need to bind the flat tensor as well."""
        stor = torch.full((B * S_max * H * dd,), float("nan"), device=dev, dtype=dtype)
        stor[: T * H * dd] = packed.reshape(-1)
        return stor.as_strided((B, H, S_max, dd), _stride(dd))

    q_gpu = _poisoned_buf(q_pk, d_qk)
    k_gpu = _poisoned_buf(k_pk, d_qk)
    v_gpu = _poisoned_buf(v_pk, d_v)
    o_stor = torch.zeros(B * S_max * H * d_v, device=dev, dtype=dtype)
    o_gpu = o_stor.as_strided((B, H, S_max, d_v), _stride(d_v))

    slq = torch.tensor(seq_lens, dtype=torch.int32, device=dev).view(B, 1, 1, 1)
    slk = slq.clone()
    cu_t = torch.tensor(cu, dtype=torch.int64, device=dev)
    ro_qk = (cu_t * H * d_qk).view(B + 1, 1, 1, 1)
    ro_v = (cu_t * H * d_v).view(B + 1, 1, 1, 1)

    io = cudnn.data_type.HALF if dtype == torch.float16 else cudnn.data_type.BFLOAT16
    g = cudnn.pygraph(io_data_type=io, intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)
    tq = g.tensor(dim=[B, H, S_max, d_qk], stride=list(_stride(d_qk)), data_type=io, name="q")
    tk = g.tensor(dim=[B, H, S_max, d_qk], stride=list(_stride(d_qk)), data_type=io, name="k")
    tv = g.tensor(dim=[B, H, S_max, d_v], stride=list(_stride(d_v)), data_type=io, name="v")
    sq = g.tensor_like(slq)
    skv = g.tensor_like(slk)
    qro = g.tensor_like(ro_qk)
    kro = g.tensor_like(ro_qk)
    vro = g.tensor_like(ro_v)
    oro = g.tensor_like(ro_v)
    tq.set_ragged_offset(qro)
    tk.set_ragged_offset(kro)
    tv.set_ragged_offset(vro)
    o, _ = g.sdpa(
        name="sdpa", q=tq, k=tk, v=tv, generate_stats=False, attn_scale=scale, use_causal_mask=True, use_padding_mask=True, seq_len_q=sq, seq_len_kv=skv
    )
    o.set_output(True).set_dim([B, H, S_max, d_v]).set_stride(list(_stride(d_v)))
    o.set_ragged_offset(oro)

    g.validate()
    g.build_operation_graph()
    g.create_execution_plans([cudnn.heur_mode.A])
    _select_engine(g, half_engine_names(_ARCH))
    g.check_support()
    g.build_plans()
    vp = {tq: q_gpu, tk: k_gpu, tv: v_gpu, o: o_gpu, sq: slq, skv: slk, qro: ro_qk, kro: ro_qk, vro: ro_v, oro: ro_v}
    g.execute(vp, torch.empty(max(g.get_workspace_size(), 1), device=dev, dtype=torch.uint8))
    torch.cuda.synchronize()

    o_out = o_stor[: T * H * d_v].reshape(T, H, d_v)
    assert not torch.isnan(o_out).any(), f"{int(torch.isnan(o_out).sum())} NaNs in O -- the capacity tail reached BMM2"

    o_ref = torch.zeros(T, H, d_v, device=dev, dtype=dtype)
    for b in range(B):
        lo, hi = cu[b], cu[b + 1]
        qb = q_pk[lo:hi].permute(1, 0, 2).unsqueeze(0)
        kb = k_pk[lo:hi].permute(1, 0, 2).unsqueeze(0)
        vb = v_pk[lo:hi].permute(1, 0, 2).unsqueeze(0)
        ob = _ref_sdpa_full(qb, kb, vb, scale=scale, is_causal=True)
        o_ref[lo:hi] = ob.squeeze(0).permute(1, 0, 2)
    torch.testing.assert_close(o_out, o_ref, atol=5e-2, rtol=3e-2)


@pytest.mark.L0
@pytest.mark.parametrize("d", _FLAVORS, ids=_FLAVOR_IDS)
@pytest.mark.parametrize("dtype", _DTYPES, ids=_DTYPE_IDS)
@torch_fork_set_rng(seed=0)
def test_dsl_sm100_thd_cross(dtype, d):
    """THD/varlen cross-attention: unequal per-sequence Q and K/V lengths, with unequal packed totals."""
    _require_dsl()
    import cudnn

    dev = "cuda"
    H = 8
    seq_lens_q = [200, 150]
    seq_lens_kv = [180, 120]
    B = len(seq_lens_q)
    scale = 1.0 / math.sqrt(d)

    def _cu(seq_lens):
        cu = [0]
        for s in seq_lens:
            cu.append(cu[-1] + s)
        return cu

    cu_q, cu_k = _cu(seq_lens_q), _cu(seq_lens_kv)
    S_max_q, S_max_kv = max(seq_lens_q), max(seq_lens_kv)
    T_q, T_kv = cu_q[-1], cu_k[-1]

    q_pk = torch.randn(T_q, H, d, device=dev, dtype=dtype)
    k_pk = torch.randn(T_kv, H, d, device=dev, dtype=dtype)
    v_pk = torch.randn(T_kv, H, d, device=dev, dtype=dtype)

    def _dense_buf(packed, s_max, t):
        stride = (s_max * H * d, d, H * d, 1)
        stor = torch.zeros(B * s_max * H * d, device=dev, dtype=dtype)
        stor[: t * H * d] = packed.reshape(-1)
        return stor, stor.as_strided((B, H, s_max, d), stride), stride

    q_stor, q_gpu, stride_q = _dense_buf(q_pk, S_max_q, T_q)
    k_stor, k_gpu, stride_kv = _dense_buf(k_pk, S_max_kv, T_kv)
    v_stor, v_gpu, _ = _dense_buf(v_pk, S_max_kv, T_kv)
    o_stor = torch.zeros(B * S_max_q * H * d, device=dev, dtype=dtype)
    o_gpu = o_stor.as_strided((B, H, S_max_q, d), stride_q)

    slq = torch.tensor(seq_lens_q, dtype=torch.int32, device=dev).view(B, 1, 1, 1)
    slk = torch.tensor(seq_lens_kv, dtype=torch.int32, device=dev).view(B, 1, 1, 1)
    ro_q = (torch.tensor(cu_q, dtype=torch.int64, device=dev) * H * d).view(B + 1, 1, 1, 1)
    ro_k = (torch.tensor(cu_k, dtype=torch.int64, device=dev) * H * d).view(B + 1, 1, 1, 1)

    io = cudnn.data_type.HALF if dtype == torch.float16 else cudnn.data_type.BFLOAT16
    g = cudnn.pygraph(io_data_type=io, intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)
    tq = g.tensor(dim=[B, H, S_max_q, d], stride=list(stride_q), data_type=io, name="q")
    tk = g.tensor(dim=[B, H, S_max_kv, d], stride=list(stride_kv), data_type=io, name="k")
    tv = g.tensor(dim=[B, H, S_max_kv, d], stride=list(stride_kv), data_type=io, name="v")
    sq = g.tensor_like(slq)
    skv = g.tensor_like(slk)
    qro = g.tensor_like(ro_q)
    kro = g.tensor_like(ro_k)
    vro = g.tensor_like(ro_k)
    oro = g.tensor_like(ro_q)
    tq.set_ragged_offset(qro)
    tk.set_ragged_offset(kro)
    tv.set_ragged_offset(vro)
    o, _ = g.sdpa(
        name="sdpa", q=tq, k=tk, v=tv, generate_stats=False, attn_scale=scale, use_causal_mask=True, use_padding_mask=True, seq_len_q=sq, seq_len_kv=skv
    )
    o.set_output(True).set_dim([B, H, S_max_q, d]).set_stride(list(stride_q))
    o.set_ragged_offset(oro)

    g.validate()
    g.build_operation_graph()
    g.create_execution_plans([cudnn.heur_mode.A])
    _select_engine(g, half_engine_names(_ARCH))
    g.check_support()
    g.build_plans()
    vp = {tq: q_gpu, tk: k_gpu, tv: v_gpu, o: o_gpu, sq: slq, skv: slk, qro: ro_q, kro: ro_k, vro: ro_k, oro: ro_q}
    g.execute(vp, torch.empty(max(g.get_workspace_size(), 1), device=dev, dtype=torch.uint8))
    torch.cuda.synchronize()

    o_ref = torch.zeros(T_q, H, d, device=dev, dtype=dtype)
    for b in range(B):
        qb = q_pk[cu_q[b] : cu_q[b + 1]].permute(1, 0, 2).unsqueeze(0)
        kb = k_pk[cu_k[b] : cu_k[b + 1]].permute(1, 0, 2).unsqueeze(0)
        vb = v_pk[cu_k[b] : cu_k[b + 1]].permute(1, 0, 2).unsqueeze(0)
        ob = _ref_sdpa_full(qb, kb, vb, scale=scale, is_causal=True)
        o_ref[cu_q[b] : cu_q[b + 1]] = ob.squeeze(0).permute(1, 0, 2)

    o_out = o_stor[: T_q * H * d].reshape(T_q, H, d)
    torch.testing.assert_close(o_out, o_ref, atol=5e-2, rtol=3e-2)


# Full-cartesian combo sweep: d x mask x sink x gqa/mha x layout x dtype. THD
# forces padding internally, so its mask axis is on top of that (no standalone
# "padded" entry); dense carries the explicit "padded" case.
_COMBO_SWA_W = 64
_COMBO_BAND_R = 40  # right-band widening bound (diagonal_band_right_bound)


def _mask_graph_kwargs(mask):
    """graph.sdpa kwargs for the causal-family masks (padded handled separately)."""
    import cudnn

    return {
        "none": {},
        "causal": dict(use_causal_mask=True),
        "causal_br": dict(use_causal_mask_bottom_right=True),
        "swa": dict(use_causal_mask=True, sliding_window_length=_COMBO_SWA_W + 1),
        "band": dict(diagonal_band_right_bound=_COMBO_BAND_R),
        "band_br": dict(diagonal_band_right_bound=_COMBO_BAND_R, diagonal_alignment=cudnn.diagonal_alignment.BOTTOM_RIGHT),
        "band_swa": dict(diagonal_band_right_bound=_COMBO_BAND_R, diagonal_band_left_bound=_COMBO_SWA_W + 1),
        "swa_br": dict(use_causal_mask_bottom_right=True, sliding_window_length=_COMBO_SWA_W + 1),
    }[mask]


def _mask_ref_kwargs(mask):
    """_ref_sdpa_full kwargs matching _mask_graph_kwargs."""
    return {
        "none": {},
        "causal": dict(is_causal=True),
        "causal_br": dict(is_causal=True, bottom_right=True),
        "swa": dict(is_causal=True, swa_window=_COMBO_SWA_W),
        "band": dict(is_causal=True, band_right=_COMBO_BAND_R),
        "band_br": dict(is_causal=True, bottom_right=True, band_right=_COMBO_BAND_R),
        "band_swa": dict(is_causal=True, band_right=_COMBO_BAND_R, swa_window=_COMBO_SWA_W),
        "swa_br": dict(is_causal=True, bottom_right=True, swa_window=_COMBO_SWA_W),
    }[mask]


def _run_dsl_thd_graph(
    q_pk,
    k_pk,
    v_pk,
    cu_q,
    cu_k,
    seq_lens_q,
    seq_lens_kv,
    *,
    scale,
    dtype,
    H_q,
    H_kv,
    d,
    sink=None,
    mask="causal",
    check_stats=False,
    stats_layout="token_major",
    cu_lens=False,
    pack_gqa=None,
    capture=False,
    on_graph=None,
    sdpa_kwargs=None,
    knob_overrides=None,
):
    """Build + execute a packed THD/varlen graph; returns the flat packed O
    storage buffer — plus, with ``check_stats``, the flat Stats storage and
    the padded token capacity of its head-major head stride.  ``on_graph``
    (callable) sees the built graph before execute (served-template asserts).
    ``sdpa_kwargs`` are merged into the ``g.sdpa`` call last (extra op attributes,
    e.g. ``attn_scale_prefolded=True`` together with ``scale=None``).

    ``stats_layout`` selects the ragged Stats declaration: ``token_major``
    (``[t, h]``, sequence stride ``h_q``) or ``head_major`` (``[h, t]``,
    sequence stride 1 with a padded token-capacity head stride —
    FlashAttention's ``softmax_lse`` layout).  ``sdpa_kwargs`` (dict) adds
    graph.sdpa attributes on top of the mask / scale ones built here."""
    import cudnn

    dev = "cuda"
    B = len(seq_lens_q)
    T_q, T_kv = cu_q[-1], cu_k[-1]
    # Clamp the declared extents: an all-zero seq_len batch still needs a
    # rank-legal (>0) graph dim; the padding mask carries the real lengths.
    S_max_q, S_max_kv = max(max(seq_lens_q), 1), max(max(seq_lens_kv), 1)

    def _dense_buf(packed, s_max, t, H):
        stride = (s_max * H * d, d, H * d, 1)
        stor = torch.zeros(B * s_max * H * d, device=dev, dtype=dtype)
        stor[: t * H * d] = packed.reshape(-1)
        return stor, stor.as_strided((B, H, s_max, d), stride), stride

    _, q_gpu, stride_q = _dense_buf(q_pk, S_max_q, T_q, H_q)
    _, k_gpu, stride_kv = _dense_buf(k_pk, S_max_kv, T_kv, H_kv)
    _, v_gpu, _ = _dense_buf(v_pk, S_max_kv, T_kv, H_kv)
    # Output/Stats storages carry a SENTINEL: the valid packed region is fully
    # written by the kernel (compared against the reference), while everything
    # else — the whole buffer when t_q == 0 — must come back untouched.
    o_stor = torch.full((B * S_max_q * H_q * d,), _THD_SENTINEL, device=dev, dtype=dtype)
    o_gpu = o_stor.as_strided((B, H_q, S_max_q, d), stride_q)

    slq = torch.tensor(seq_lens_q, dtype=torch.int32, device=dev).view(B, 1, 1, 1)
    slk = torch.tensor(seq_lens_kv, dtype=torch.int32, device=dev).view(B, 1, 1, 1)
    # cu_lens: bind the (B+1,) prefix-sum form (cu_seq_len_q/kv, cuDNN 9.24+)
    # instead of per-batch lengths.
    cuq_t = torch.tensor(cu_q, dtype=torch.int32, device=dev).view(B + 1, 1, 1, 1)
    cuk_t = torch.tensor(cu_k, dtype=torch.int32, device=dev).view(B + 1, 1, 1, 1)
    ro_q = (torch.tensor(cu_q, dtype=torch.int64, device=dev) * H_q * d).view(B + 1, 1, 1, 1)
    ro_k = (torch.tensor(cu_k, dtype=torch.int64, device=dev) * H_kv * d).view(B + 1, 1, 1, 1)

    io = cudnn.data_type.HALF if dtype == torch.float16 else cudnn.data_type.BFLOAT16
    g = cudnn.pygraph(io_data_type=io, intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)
    tq = g.tensor(dim=[B, H_q, S_max_q, d], stride=list(stride_q), data_type=io, name="q")
    tk = g.tensor(dim=[B, H_kv, S_max_kv, d], stride=list(stride_kv), data_type=io, name="k")
    tv = g.tensor(dim=[B, H_kv, S_max_kv, d], stride=list(stride_kv), data_type=io, name="v")
    sq = g.tensor_like(cuq_t if cu_lens else slq)
    skv = g.tensor_like(cuk_t if cu_lens else slk)
    qro = g.tensor_like(ro_q)
    kro = g.tensor_like(ro_k)
    vro = g.tensor_like(ro_k)
    oro = g.tensor_like(ro_q)
    tq.set_ragged_offset(qro)
    tk.set_ragged_offset(kro)
    tv.set_ragged_offset(vro)
    kw = dict(name="sdpa", q=tq, k=tk, v=tv, generate_stats=check_stats, attn_scale=scale, use_padding_mask=True)
    if cu_lens:
        kw.update(cu_seq_len_q=sq, cu_seq_len_kv=skv)
    else:
        kw.update(seq_len_q=sq, seq_len_kv=skv)
    kw.update(_mask_graph_kwargs(mask))
    if sdpa_kwargs:
        kw.update(sdpa_kwargs)  # extra graph.sdpa attributes (e.g. attn_scale_prefolded=True with scale=None)
    vp = {tq: q_gpu, tk: k_gpu, tv: v_gpu, sq: (cuq_t if cu_lens else slq), skv: (cuk_t if cu_lens else slk), qro: ro_q, kro: ro_k, vro: ro_k, oro: ro_q}
    if sink is not None:
        st = g.tensor_like(sink)
        kw["sink_token"] = st
        vp[st] = sink
    o, stats = g.sdpa(**kw)
    o.set_output(True).set_dim([B, H_q, S_max_q, d]).set_stride(list(stride_q))
    o.set_ragged_offset(oro)
    stats_stor = None
    t_cap = max(64, -(-T_q // 64) * 64)
    if check_stats:
        assert stats is not None
        stats.set_output(True)
        stats.set_data_type(cudnn.data_type.FLOAT)
        if stats_layout == "head_major":
            # [h, t]: tokens contiguous within a head, heads strided by the
            # padded token capacity; offsets = cu_q * stride_s = cu_q.
            stats_stor = torch.full((H_q * t_cap,), _THD_SENTINEL, dtype=torch.float32, device=dev)
            stats.set_dim((B, H_q, S_max_q, 1)).set_stride((H_q * t_cap, t_cap, 1, 1))
            stats_ro_t = (ro_q.flatten() // (H_q * d)).view(B + 1, 1, 1, 1).contiguous()
        else:
            # [t, h]: heads contiguous within a token; offsets = cu_q * h_q.
            stats_stor = torch.full((B * S_max_q * H_q,), _THD_SENTINEL, dtype=torch.float32, device=dev)
            stats.set_dim((B, H_q, S_max_q, 1)).set_stride((S_max_q * H_q, 1, H_q, 1))
            stats_ro_t = (ro_q.flatten() // d).view(B + 1, 1, 1, 1).contiguous()
        stats_ro = g.tensor_like(stats_ro_t, name="stats_ro")
        stats.set_ragged_offset(stats_ro)
        vp[stats_ro] = stats_ro_t
        vp[stats] = stats_stor

    g.validate()
    g.build_operation_graph()
    g.create_execution_plans([cudnn.heur_mode.A])
    _select_engine(g, half_engine_names(_ARCH))
    if pack_gqa is not None or knob_overrides:
        # Exercise the requested support directly, independently of automatic candidate proposals.
        engine, knobs = g.get_engine_and_knobs_at_index(g._plan_index)
        if pack_gqa is not None:
            knobs.update({cudnn.knob_type.PACK_GQA: int(pack_gqa), cudnn.knob_type.SPLIT_KV: 1})
        if knob_overrides:
            knobs.update(knob_overrides)
        g.create_execution_plan(engine, knobs)
        g.select_plan(g.get_execution_plan_count() - 1)
    g.check_support()
    g.build_plans()
    if on_graph is not None:
        on_graph(g)
    vp[o] = o_gpu
    workspace = torch.empty(max(g.get_workspace_size(), 1), device=dev, dtype=torch.uint8)
    g.execute(vp, workspace)
    if capture:
        graph = torch.cuda.CUDAGraph()
        try:
            with torch.cuda.graph(graph):
                g.execute(vp, workspace)
            # The replay must write the live region itself, not inherit eager O/LSE.
            o_stor.fill_(_THD_SENTINEL)
            if stats_stor is not None:
                stats_stor.fill_(_THD_SENTINEL)
            graph.replay()
            torch.cuda.synchronize()
        finally:
            graph.reset()
    torch.cuda.synchronize()
    return (o_stor, stats_stor, t_cap) if check_stats else o_stor


def _combo_dense(d, dtype, H_q, H_kv, scale, sink_t, mask):
    b = 2
    s_q, s_kv = (128, 256) if mask in ("causal_br", "band_br", "swa_br") else (256, 256)
    q = _bhsd(b, H_q, s_q, d, dtype)
    k = _bhsd(b, H_kv, s_kv, d, dtype)
    v = _bhsd(b, H_kv, s_kv, d, dtype)
    seq_len_kv = None
    ref_kw = {}
    graph_kw = {}
    if mask == "padded":
        kv0, kv1 = max(1, s_kv - 76), s_kv - 16
        seq_len_kv = torch.tensor([kv0, kv1], dtype=torch.int32, device="cuda").view(b, 1, 1, 1)
        ref_kw = dict(seq_kv_lens=seq_len_kv.flatten())
    else:
        graph_kw = _mask_graph_kwargs(mask)
        ref_kw = _mask_ref_kwargs(mask)
    o = _run_dsl_graph(q, k, v, scale=scale, dtype=dtype, sdpa_kwargs=graph_kw, seq_len_kv=seq_len_kv, sink=sink_t)
    o_ref = _ref_sdpa_full(q, k, v, scale=scale, sinks=(sink_t.flatten() if sink_t is not None else None), **ref_kw)
    torch.testing.assert_close(o, o_ref, atol=5e-2, rtol=3e-2)


def _combo_thd(d, dtype, H_q, H_kv, scale, sink_t, mask):
    dev = "cuda"
    seq_lens_q = [200, 150]
    seq_lens_kv = [180, 120]
    if mask in ("causal_br", "band_br", "swa_br"):
        # Bottom-right masks: keep seq_len_kv[b] >= seq_len_q[b] so no sequence
        # has fully-masked rows (the torch softmax reference NaNs on those).
        seq_lens_q = [150, 90]
        seq_lens_kv = [180, 120]
    B = len(seq_lens_q)

    def _cu(sl):
        c = [0]
        for s in sl:
            c.append(c[-1] + s)
        return c

    cu_q, cu_k = _cu(seq_lens_q), _cu(seq_lens_kv)
    T_q, T_kv = cu_q[-1], cu_k[-1]
    q_pk = torch.randn(T_q, H_q, d, device=dev, dtype=dtype)
    k_pk = torch.randn(T_kv, H_kv, d, device=dev, dtype=dtype)
    v_pk = torch.randn(T_kv, H_kv, d, device=dev, dtype=dtype)

    o_stor = _run_dsl_thd_graph(
        q_pk, k_pk, v_pk, cu_q, cu_k, seq_lens_q, seq_lens_kv, scale=scale, dtype=dtype, H_q=H_q, H_kv=H_kv, d=d, sink=sink_t, mask=mask
    )

    ref_kw = _mask_ref_kwargs(mask)
    sinks = sink_t.flatten() if sink_t is not None else None
    o_ref = torch.zeros(T_q, H_q, d, device=dev, dtype=dtype)
    for b in range(B):
        qb = q_pk[cu_q[b] : cu_q[b + 1]].permute(1, 0, 2).unsqueeze(0)
        kb = k_pk[cu_k[b] : cu_k[b + 1]].permute(1, 0, 2).unsqueeze(0)
        vb = v_pk[cu_k[b] : cu_k[b + 1]].permute(1, 0, 2).unsqueeze(0)
        ob = _ref_sdpa_full(qb, kb, vb, scale=scale, sinks=sinks, **ref_kw)
        o_ref[cu_q[b] : cu_q[b + 1]] = ob.squeeze(0).permute(1, 0, 2)

    o_out = o_stor[: T_q * H_q * d].reshape(T_q, H_q, d)
    torch.testing.assert_close(o_out, o_ref, atol=5e-2, rtol=3e-2)


def _run_thd_stats_case(
    *,
    seq_lens_q,
    seq_lens_kv,
    d=128,
    dtype=torch.float16,
    H_q=8,
    H_kv=8,
    mask="causal",
    with_sink=False,
    stats_layout="token_major",
    cu_lens=False,
    pack_gqa=None,
    capture=False,
    knob_overrides=None,
    poison_unused_v=False,
):
    """Run a THD (ragged) graph with generate_stats and check O and the ragged
    Stats against per-sequence references, in the declared Stats layout."""
    _require_dsl()

    dev = "cuda"
    scale = 1.0 / math.sqrt(d)
    B = len(seq_lens_q)

    def _cu(sl):
        c = [0]
        for s in sl:
            c.append(c[-1] + s)
        return c

    cu_q, cu_k = _cu(seq_lens_q), _cu(seq_lens_kv)
    T_q, T_kv = cu_q[-1], cu_k[-1]
    q_pk = torch.randn(T_q, H_q, d, device=dev, dtype=dtype)
    k_pk = torch.randn(T_kv, H_kv, d, device=dev, dtype=dtype)
    v_pk = torch.randn(T_kv, H_kv, d, device=dev, dtype=dtype)
    if poison_unused_v:
        for i, nq in enumerate(seq_lens_q):
            if nq == 0:
                v_pk[cu_k[i] : cu_k[i + 1]].fill_(float("nan"))
    sink_t = torch.randn(1, H_q, 1, 1, dtype=torch.float32, device=dev) if with_sink else None

    o_stor, stats_stor, t_cap = _run_dsl_thd_graph(
        q_pk,
        k_pk,
        v_pk,
        cu_q,
        cu_k,
        seq_lens_q,
        seq_lens_kv,
        scale=scale,
        dtype=dtype,
        H_q=H_q,
        H_kv=H_kv,
        d=d,
        sink=sink_t,
        mask=mask,
        check_stats=True,
        stats_layout=stats_layout,
        cu_lens=cu_lens,
        pack_gqa=pack_gqa,
        capture=capture,
        knob_overrides=knob_overrides,
    )

    if T_q == 0:
        # No query token exists anywhere: execute must be a complete no-op —
        # the sentinel-filled O and ragged Stats storages come back untouched.
        assert (o_stor == _THD_SENTINEL).all(), "t_q == 0 wrote to O"
        assert (stats_stor == _THD_SENTINEL).all(), "t_q == 0 wrote to the ragged Stats"
        return

    if stats_layout == "head_major":
        packed_stats = stats_stor.view(H_q, t_cap)  # (H, head_stride); tokens at [:, cu[i]:cu[i+1]]
    else:
        packed_stats = stats_stor[: max(T_q, 1) * H_q].view(max(T_q, 1), H_q)  # (T, H)
    ref_kw = _mask_ref_kwargs(mask)
    sinks = sink_t.flatten() if sink_t is not None else None
    packed_o = o_stor[: max(T_q, 1) * H_q * d].view(max(T_q, 1), H_q, d)
    for i, (nq, _nkv) in enumerate(zip(seq_lens_q, seq_lens_kv)):
        if nq == 0:
            continue
        qb = q_pk[cu_q[i] : cu_q[i + 1]].permute(1, 0, 2).unsqueeze(0)
        kb = k_pk[cu_k[i] : cu_k[i + 1]].permute(1, 0, 2).unsqueeze(0)
        vb = v_pk[cu_k[i] : cu_k[i + 1]].permute(1, 0, 2).unsqueeze(0)
        expected, expected_lse = _ref_sdpa_full(qb, kb, vb, scale=scale, sinks=sinks, return_stats=True, **ref_kw)
        got_o = packed_o[cu_q[i] : cu_q[i + 1]].permute(1, 0, 2).unsqueeze(0)
        torch.testing.assert_close(got_o, expected, atol=5e-2, rtol=3e-2)
        if stats_layout == "head_major":
            got_lse = packed_stats[:, cu_q[i] : cu_q[i + 1]].unsqueeze(0)  # (H, T_i) -> (1, H, T_i)
        else:
            got_lse = packed_stats[cu_q[i] : cu_q[i + 1]].t().unsqueeze(0)  # (T_i, H) -> (1, H, T_i)
        torch.testing.assert_close(got_lse, expected_lse, atol=2e-2, rtol=2e-2)

    assert (o_stor[T_q * H_q * d :] == _THD_SENTINEL).all(), "wrote beyond packed O"
    stats_tail = stats_stor.view(H_q, t_cap)[:, T_q:] if stats_layout == "head_major" else stats_stor[T_q * H_q :]
    assert (stats_tail == _THD_SENTINEL).all(), "wrote beyond packed Stats"


@pytest.mark.L0
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=["fp16", "bf16"])
@pytest.mark.parametrize("stats_layout", ["token_major", "head_major"])
@pytest.mark.parametrize("H_q,H_kv", [(32, 8), (64, 8), (48, 8), (96, 8), (256, 1)])
@torch_fork_set_rng(seed=30)
def test_dsl_sm100_thd_pack_gqa_stats_capture(dtype, stats_layout, H_q, H_kv):
    """Packed worklists and LSE stores handle tails, partial groups and empty KV."""
    _run_thd_stats_case(
        seq_lens_q=[257, 0, 513],
        seq_lens_kv=[1025, 0, 0],
        dtype=dtype,
        H_q=H_q,
        H_kv=H_kv,
        mask="causal_br",
        stats_layout=stats_layout,
        cu_lens=True,
        pack_gqa=True,
        capture=True,
    )


@pytest.mark.L0
@pytest.mark.skipif(_SM not in (100, 103), reason="SM100 D128 multi-Q")
@pytest.mark.parametrize("pack_gqa", [False, True])
@torch_fork_set_rng(seed=1140)
def test_dsl_sm100_thd_standalone_adjacent_v_tail(pack_gqa):
    """A live neighbor must not change the preceding sequence, including with NaNs in V."""
    _require_dsl()
    from cudnn.sdpa.fwd.api_dsl import SdpaFwdDslSm100

    b, h, hk, s, d = 2, 8, 2, 384, 128
    q = _bhsd(b, h, s, d, torch.bfloat16)
    k, v = (_bhsd(b, hk, s, d, torch.bfloat16) for _ in range(2))
    o = torch.empty_like(q)
    scale = 1.0 / math.sqrt(d)
    api = SdpaFwdDslSm100(sample_q=q, sample_k=k, sample_v=v, sample_o=o, thd=True, cga=2, sched_policy=1, pack_gqa=pack_gqa, scale_softmax=scale)
    assert api.check_support()
    api.compile()
    nq, nk = 339, 155
    lens_q = torch.tensor([nq, 49], dtype=torch.int32, device="cuda")
    lens_kv = torch.tensor([nk, 181], dtype=torch.int32, device="cuda")

    def run(out):
        api.execute(q_tensor=q, k_tensor=k, v_tensor=v, o_tensor=out, seq_q_lens=lens_q, seq_kv_lens=lens_kv)
        return out[:1, :, :nq].contiguous()

    expected, _ = _ref_sdpa_full(q[:1, :, :nq], k[:1, :, :nk], v[:1, :, :nk], scale=scale, return_stats=True)
    clean = run(o)
    torch.testing.assert_close(clean, expected, atol=5e-2, rtol=3e-2)
    v[0, :, nk : nk + 181].fill_(float("nan"))
    adjacent = run(torch.empty_like(o))
    torch.testing.assert_close(adjacent, expected, atol=5e-2, rtol=3e-2)
    assert torch.equal(clean.view(torch.uint8), adjacent.view(torch.uint8))


@pytest.mark.L0
@pytest.mark.skipif(_SM not in (100, 103), reason="SM100 D128 multi-Q")
@pytest.mark.parametrize("pack_gqa", [False, True])
@pytest.mark.parametrize("mask", ["none", "causal"])
@torch_fork_set_rng(seed=1139)
def test_dsl_sm100_thd_adjacent_v_tail(pack_gqa, mask):
    """A masked probability of zero still propagates NaN from the next sequence in PV."""
    import cudnn

    _run_thd_stats_case(
        seq_lens_q=[513, 0, 257, 0, 129],
        seq_lens_kv=[153, 128, 31, 128, 256],
        dtype=torch.bfloat16,
        H_q=8,
        H_kv=2,
        mask=mask,
        cu_lens=True,
        pack_gqa=pack_gqa,
        capture=True,
        knob_overrides={cudnn.knob_type.TILE_CGA_M: 2, cudnn.knob_type.SCHED_POLICY: 1},
        poison_unused_v=True,
    )


@pytest.mark.L0
@pytest.mark.skipif(_SM not in (100, 103), reason="SM100 D128 multi-Q")
@pytest.mark.parametrize("pack_gqa,one_row", [(False, False), (True, False), (False, True), (True, True)])
@torch_fork_set_rng(seed=1138)
def test_dsl_sm100_thd_final_p1_reuse_under_mma_skew(monkeypatch, pack_gqa, one_row):
    """Exercise the last alias handoff with the previous P1 read still in flight."""
    _run_thd_skew_case(monkeypatch, pack_gqa, one_row, "_DEBUG_MMA_P1_DELAY_US", copies=1)


@pytest.mark.L0
@pytest.mark.skipif(_SM not in (100, 103), reason="SM100 D128 multi-Q")
@pytest.mark.parametrize("pack_gqa,one_row", [(False, False), (True, False), (False, True), (True, True)])
@torch_fork_set_rng(seed=1138)
def test_dsl_sm100_thd_output_reuse_under_store_skew(monkeypatch, pack_gqa, one_row):
    """Delay the output read across consecutive partial and empty tiles."""
    # Use enough tiles for persistent CTAs to recycle the output slots.
    _run_thd_skew_case(monkeypatch, pack_gqa, one_row, "_DEBUG_O_READ_US", copies=10)


def _run_thd_skew_case(monkeypatch, pack_gqa, one_row, delay_attr, copies):
    from pathlib import Path

    import cudnn
    from cudnn.sdpa.fwd import api_dsl

    loader = api_dsl.load_template
    seen = []
    delay_us = 100

    def skewed(path, params, tag="template", extra_key=None):
        if not Path(path).as_posix().endswith("sm100/d128_f16_multi_q/kernel.py"):
            return loader(path, params, tag=tag, extra_key=extra_key)
        # Isolate the skewed module and its compiled plans from normal execution.
        mod = loader(path, params, tag=tag, extra_key=(extra_key, delay_attr, delay_us))
        monkeypatch.setattr(mod, delay_attr, delay_us)
        seen.append(mod._INTERLEAVE_Q if delay_attr == "_DEBUG_O_READ_US" else mod._XP)
        return mod

    monkeypatch.setattr(api_dsl, "load_template", skewed)
    # In the last cluster either the second group is empty or only its first
    # row of tokens is live. The other CTA still owes every barrier arrival.
    group_tokens = 64 if pack_gqa else 256
    lengths = [512, 513, 257, 128, 511]
    if one_row:
        lengths = [2 * group_tokens, 3 * group_tokens + 1, group_tokens + 1, group_tokens, 2 * group_tokens - 1]
    _run_thd_stats_case(
        seq_lens_q=lengths * copies,
        seq_lens_kv=[256, 385, 0, 128, 257] * copies,
        dtype=torch.bfloat16,
        H_q=8,
        H_kv=2,
        mask="none",
        cu_lens=True,
        pack_gqa=pack_gqa,
        capture=True,
        knob_overrides={cudnn.knob_type.TILE_CGA_M: 2, cudnn.knob_type.SCHED_POLICY: 1},
    )
    assert seen and all(seen), seen


@pytest.mark.L0
@pytest.mark.parametrize("H_q,H_kv,mask,with_sink", [(40, 8, "none", False), (24, 8, "none", True), (56, 8, "causal_br", False), (5, 1, "swa", False)])
@torch_fork_set_rng(seed=1215)
def test_dsl_sm100_thd_pack_gqa_whole_odd_group(monkeypatch, H_q, H_kv, mask, with_sink):
    """A group with no factor in common with the 128-row tile packs whole on nonpaged THD: 128 // G tokens per tile, dead
    tail rows that store neither O nor Stats, over ragged, empty and one-tile sequences."""
    from cudnn.sdpa.fwd.api_dsl import SdpaFwdDslSm100

    original = SdpaFwdDslSm100.compile
    seen = []

    def compile_checked(api):
        original(api)
        seen.append((api._k_mod.CFG.PACK_G, api._k_mod.LIVE_Q_ROWS))

    monkeypatch.setattr(SdpaFwdDslSm100, "compile", compile_checked)
    _run_thd_stats_case(
        seq_lens_q=[257, 0, 1000, 26, 25],
        seq_lens_kv=[513, 7, 1000, 26, 300],
        dtype=torch.bfloat16,
        H_q=H_q,
        H_kv=H_kv,
        mask=mask,
        with_sink=with_sink,
        stats_layout="head_major" if H_q % 3 else "token_major",
        cu_lens=True,
        pack_gqa=True,
        capture=True,
    )
    g = H_q // H_kv
    assert seen and all(s == (g, (128 // g) * g) for s in seen), seen


@pytest.mark.L0
@pytest.mark.parametrize("mask", ["none", "causal", "causal_br", "swa"])
@pytest.mark.parametrize("with_sink", [False, True])
@torch_fork_set_rng(seed=1909)
def test_dsl_sm100_thd_pack_gqa_masks(mask, with_sink):
    """Partial head groups preserve masks and the per-query-head sink under packing."""
    _run_thd_stats_case(
        seq_lens_q=[33, 129, 0],
        seq_lens_kv=[65, 257, 0],
        dtype=torch.bfloat16,
        H_q=12,
        H_kv=2,
        mask=mask,
        with_sink=with_sink,
        stats_layout="head_major",
        cu_lens=True,
        pack_gqa=True,
        capture=True,
    )


@pytest.mark.L0
@pytest.mark.parametrize("stats_layout", ["token_major", "head_major"])
@pytest.mark.parametrize("mask", ["none", "causal", "causal_br", "swa"])
@torch_fork_set_rng(seed=30)
def test_thd_d128_runs_on_every_arch_line(mask, stats_layout):
    """f16 THD at d128, UNSKIPPED on Rubin as of 2026-09-09.

    This is the coverage for the SM107 f16 THD port, and it deliberately
    exercises the three things that port touched rather than a happy path:

    - **both Stats layouts.** The kernel picks its store arm from the STATIC
      rank compile() baked in.  Before the port the body implemented only the
      head-major (rank-3) arm, while `_thd_compile_kwargs` defaults to
      TOKEN-major -- so the common path would have transposed every LSE.
    - **ragged, non-tile-aligned sequences** ([200, 150] against TILE_M=128),
      so a tail tile is partly masked and the per-sequence Q length actually
      gates the LSE store.
    - **the mask arms**, because every one of them is `const_expr`-folded: a
      dense THD pass proves nothing about the causal THD specialization.

    On Rubin this also pins the metadata contract: the body now allocates 4B+4
    with a batch_remap, which is what the SHARED decode reads.  When the two
    disagreed the failure was not an error -- it was tiles reading the remap
    out of the metadata's tail and attributing rows to the wrong sequence."""
    _run_thd_stats_case(seq_lens_q=[200, 150], seq_lens_kv=[200, 150], d=128, mask=mask, stats_layout=stats_layout)


@pytest.mark.L0
@pytest.mark.parametrize("stats_layout", ["token_major", "head_major"])
@pytest.mark.parametrize("d", _FLAVORS, ids=_FLAVOR_IDS)
@torch_fork_set_rng(seed=30)
def test_dsl_sm100_thd_stats(d, stats_layout):
    """THD + generate_stats: the ragged Stats output is written in the
    caller's declared layout — token-major [t, h] or head-major [h, t] —
    across every f16 flavor."""

    _run_thd_stats_case(seq_lens_q=[200, 150], seq_lens_kv=[200, 150], d=d, mask="causal", stats_layout=stats_layout)


@pytest.mark.L1
@torch_fork_set_rng(seed=32)
def test_dsl_sm100_thd_swa_stats():
    """THD + causal left sliding window + ragged Stats: the window trims the
    per-sequence LSE denominator."""

    _run_thd_stats_case(seq_lens_q=[150, 90], seq_lens_kv=[150, 90], mask="swa", stats_layout="token_major")


@pytest.mark.L1
@pytest.mark.parametrize("stats_layout", ["token_major", "head_major"])
@torch_fork_set_rng(seed=25)
def test_dsl_sm100_thd_gqa_sink_stats(stats_layout):
    """THD + GQA + attention sink, with the sink entering the ragged Stats
    (both declared layouts)."""

    _run_thd_stats_case(seq_lens_q=[130, 70], seq_lens_kv=[130, 70], H_q=8, H_kv=2, mask="causal", with_sink=True, stats_layout=stats_layout)


@pytest.mark.L1
@torch_fork_set_rng(seed=26)
def test_dsl_sm100_thd_zero_length_sequence_stats():
    """A zero-length sequence contributes no tokens and must not perturb its
    packed neighbors (O and ragged Stats). The last sequence has Q tokens but
    ZERO keys inside a live launch: its rows must come back O := 0 with
    LSE := -inf through the kernel's row_dead guard, not stale memory."""

    _run_thd_stats_case(seq_lens_q=[128, 0, 64], seq_lens_kv=[100, 0, 0], mask="causal", stats_layout="token_major")


@pytest.mark.L1
@pytest.mark.parametrize("stats_layout", ["token_major", "head_major"])
@pytest.mark.parametrize("with_sink", [False, True], ids=["no_sink", "sink"])
@torch_fork_set_rng(seed=31)
def test_dsl_sm100_thd_all_kv_zero_stats(with_sink, stats_layout):
    """Every KV length zero: the launch goes through the KERNEL's dead-row
    path (O := 0, LSE := -inf, or the sink value alone — the sink column
    keeps the softmax denominator alive) with the packed KV extent clamped
    to one never-dereferenced token (a zero-token K/V view cannot back a
    CuTe layout) — no adapter-side fills, in either declared layout."""

    _run_thd_stats_case(seq_lens_q=[64, 32], seq_lens_kv=[0, 0], mask="none", with_sink=with_sink, stats_layout=stats_layout)


@pytest.mark.L1
@pytest.mark.parametrize("stats_layout", ["token_major", "head_major"])
@torch_fork_set_rng(seed=34)
def test_dsl_sm100_thd_all_q_zero_stats(stats_layout):
    """Every Q length zero (t_q == 0): no query token exists anywhere, so the
    packed O/Stats have zero rows and execute must be a complete NO-OP — the
    sentinel-filled buffers come back untouched, with live KV and with the
    fully-degenerate all-zero KV as well."""

    _run_thd_stats_case(seq_lens_q=[0, 0], seq_lens_kv=[50, 30], mask="none", stats_layout=stats_layout)
    _run_thd_stats_case(seq_lens_q=[0, 0], seq_lens_kv=[0, 0], mask="none", stats_layout=stats_layout)


@pytest.mark.L0
@pytest.mark.parametrize("stats_layout", ["token_major", "head_major"])
@torch_fork_set_rng(seed=35)
def test_dsl_sm100_thd_cu_seq_len_stats(stats_layout):
    """THD with the cu_seq_len_q/kv length form ((B+1,) prefix sums, cuDNN
    9.24+ — the form TE/PyT/vLLM natively hold): the lowering derives the
    per-batch lengths host-side from the same inherent tolist round-trip, so
    results are identical to the seq_len form, ragged Stats included."""

    _run_thd_stats_case(seq_lens_q=[200, 150], seq_lens_kv=[200, 150], mask="causal", stats_layout=stats_layout, cu_lens=True)


@pytest.mark.L1
@torch_fork_set_rng(seed=36)
def test_dsl_sm100_thd_cu_seq_len_zero_lens():
    """cu_seq_len form with degenerate lengths: a zero-length sequence
    (repeated prefix value) and an all-zero KV side keep the same dead-row /
    no-op semantics as the seq_len form."""

    _run_thd_stats_case(seq_lens_q=[128, 0, 64], seq_lens_kv=[100, 0, 0], mask="causal", cu_lens=True)
    _run_thd_stats_case(seq_lens_q=[64, 32], seq_lens_kv=[0, 0], mask="none", cu_lens=True)


@pytest.mark.L0
@torch_fork_set_rng(seed=37)
def test_dsl_sm100_thd_compile_key_plan_time_only():
    """Issue #552: the THD compile key carries NO packed totals.

    ``compile()`` builds the one artifact at plan time (the token extents
    compile dynamic), and executes with DIFFERENT packed totals re-bind it —
    zero ``cute.compile`` calls on the execute path. Keying the compile on
    the totals degenerated into a fresh multi-second compile per step under
    continuous batching (the totals change every step), and correctness is
    checked per total to prove one artifact serves them all.
    """
    _require_dsl()
    from cudnn.sdpa.fwd.api_dsl import SdpaFwdDslSm100

    b, h, s, d = 2, 4, 256, 128
    dtype = torch.float16
    scale = 1.0 / math.sqrt(d)
    q, k, v = (_bhsd(b, h, s, d, dtype) for _ in range(3))
    o = torch.zeros_like(q)
    api = SdpaFwdDslSm100(sample_q=q, sample_k=k, sample_v=v, sample_o=o, thd=True)
    assert api.check_support()
    api.compile()
    # Plan-time compile: no deferred sentinel, the artifact already exists.
    assert api._compiled_kernel != "thd-deferred"
    info_plan = api._k_mod.compile.cache_info()

    def _run_and_check(seq_lens):
        lens = torch.tensor(seq_lens, dtype=torch.int32, device="cuda")
        api.execute(q_tensor=q, k_tensor=k, v_tensor=v, o_tensor=o, seq_q_lens=lens, seq_kv_lens=lens)
        torch.cuda.synchronize()
        base_q = q.transpose(1, 2).reshape(b * s, h, d)
        base_k = k.transpose(1, 2).reshape(b * s, h, d)
        base_v = v.transpose(1, 2).reshape(b * s, h, d)
        base_o = o.transpose(1, 2).reshape(b * s, h, d)
        off = 0
        for length in seq_lens:
            qs = base_q[off : off + length].float()
            ks = base_k[off : off + length].float()
            vs = base_v[off : off + length].float()
            scores = torch.einsum("lhd,mhd->hlm", qs, ks) * scale
            ref = torch.einsum("hlm,mhd->lhd", torch.softmax(scores, dim=-1), vs)
            torch.testing.assert_close(base_o[off : off + length].float(), ref, atol=5e-2, rtol=3e-2)
            off += length

    _run_and_check([200, 150])
    _run_and_check([64, 33])
    info_exec = api._k_mod.compile.cache_info()
    assert info_exec.misses == info_plan.misses, "a THD execute minted a new kernel compile (runtime data leaked into the compile key)"
    # The plan-time artifact is launched directly: execute does not even re-key the cache.
    assert info_exec.hits == info_plan.hits, "a THD execute re-derived its compile key per call"


@pytest.mark.L0
@torch_fork_set_rng(seed=38)
def test_dsl_sm100_thd_over_launched_units_are_dead(monkeypatch):
    """Issue #552 (envelope-grid enabler): grid units past the live total are
    DEAD by kernel contract — the decode maps them to the batch == n_batch
    sentinel, every role takes the empty-KV path (eff_seqlen_kv reads
    cu_q[0] == 0), and neither O nor the ragged Stats is written (LSE
    predicate goes negative; the O-store role skips the TMA store). Padding
    the launch grid must therefore change nothing. Covers a zero-length
    LEADING sequence (pre-fix, dead units decoded to batch 0 and ran full KV
    loops there), a zero-length middle sequence, all-KV-zero (dead units on
    top of the packed-KV clamp), and both Stats layouts."""
    _require_dsl()
    from cudnn.sdpa.fwd.api_dsl import SdpaFwdDslSm100

    envelope = SdpaFwdDslSm100._thd_unit_envelope
    monkeypatch.setattr(SdpaFwdDslSm100, "_thd_unit_envelope", lambda self: envelope(self) + 7)
    _run_thd_stats_case(seq_lens_q=[128, 0, 64], seq_lens_kv=[100, 0, 30], mask="causal", stats_layout="token_major")
    _run_thd_stats_case(seq_lens_q=[0, 64, 32], seq_lens_kv=[50, 40, 0], mask="none", stats_layout="head_major")
    _run_thd_stats_case(seq_lens_q=[64, 32], seq_lens_kv=[0, 0], mask="none", stats_layout="token_major")


@pytest.mark.L0
@pytest.mark.parametrize("d", _FLAVORS, ids=_FLAVOR_IDS)
@torch_fork_set_rng(seed=41)
def test_dsl_sm100_thd_multi_unit_per_cta(monkeypatch, d):
    """THD with more live units than the grid has clusters (issue #618).

    The persistent grid is sized to the MACHINE, so a cluster claims units
    repeatedly off the device-bounded counter. Every other THD case here is
    small enough that each cluster is handed at most one unit, so none of them
    re-enters the K/V pipeline for a second one -- the regime where an
    unmatched consumer arrival used to desynchronise the next unit's producer
    handshake. These lengths give 48-80 live units depending on the flavor's
    CGA tile; FROST_THD_CLUSTERS pins the grid to 4 clusters so the claim loop
    runs deep regardless of the device's SM count, and the unpinned pass covers
    the natural sizing.
    """
    _require_dsl()
    lens = [1024, 768, 512, 256]

    monkeypatch.setenv("FROST_THD_CLUSTERS", "4")
    _run_thd_stats_case(seq_lens_q=lens, seq_lens_kv=lens, d=d, mask="causal", stats_layout="token_major")

    monkeypatch.delenv("FROST_THD_CLUSTERS")
    _run_thd_stats_case(seq_lens_q=lens, seq_lens_kv=lens, d=d, mask="causal", stats_layout="head_major")


@pytest.mark.L0
@torch_fork_set_rng(seed=39)
def test_dsl_sm100_thd_lens_never_reach_host():
    """Issue #552 (D2H removal): the length tensors are consumed ONLY on
    device — the setup kernel builds the metadata, the views bind buffer
    capacities, and the grid is the plan-time envelope. The old host
    round-trip helper (_thd_host_lens) is GONE from the adapter entirely —
    a host read of the lengths is structurally impossible — while full
    numerics run in both length forms."""
    _require_dsl()
    from cudnn.sdpa.fwd.api_dsl import SdpaFwdDsl, SdpaFwdDslSm100

    assert not hasattr(SdpaFwdDsl, "_thd_host_lens") and not hasattr(SdpaFwdDslSm100, "_thd_host_lens")
    _run_thd_stats_case(seq_lens_q=[200, 150], seq_lens_kv=[180, 120], mask="causal", stats_layout="token_major")
    _run_thd_stats_case(seq_lens_q=[200, 150], seq_lens_kv=[180, 120], mask="causal", stats_layout="head_major", cu_lens=True)


@pytest.mark.L0
@torch_fork_set_rng(seed=41)
def test_dsl_sm100_thd_execute_never_syncs():
    """Issue #552 endgame (d128): the THD execute performs NO synchronizing
    CUDA call — no length D2H, no pageable H2D, no device/stream sync —
    pinned by torch's sync debug mode ("error"), which raises on any. The
    grid is the plan-time envelope, the ragged views bind buffer
    capacities, and the metadata is built device-side; results are bitwise
    identical to an unguarded execute."""
    _require_dsl()
    from cudnn.sdpa.fwd.api_dsl import SdpaFwdDslSm100

    b, h, s, d = 2, 4, 256, 128
    dtype = torch.float16
    q, k, v = (_bhsd(b, h, s, d, dtype) for _ in range(3))
    o = torch.zeros_like(q)
    api = SdpaFwdDslSm100(sample_q=q, sample_k=k, sample_v=v, sample_o=o, thd=True)
    assert api.check_support()
    api.compile()
    lens = torch.tensor([200, 150], dtype=torch.int32, device="cuda")

    # Warm-up outside the guarded region: allocator pools and lazy launcher
    # state populate here, so the guarded execute reuses cached blocks.
    api.execute(q_tensor=q, k_tensor=k, v_tensor=v, o_tensor=o, seq_q_lens=lens, seq_kv_lens=lens)
    torch.cuda.synchronize()
    o_ref = o.clone()
    o.zero_()
    prev_sync_mode = torch.cuda.get_sync_debug_mode()
    torch.cuda.set_sync_debug_mode(2)
    try:
        api.execute(q_tensor=q, k_tensor=k, v_tensor=v, o_tensor=o, seq_q_lens=lens, seq_kv_lens=lens)
    finally:
        torch.cuda.set_sync_debug_mode(prev_sync_mode)
    torch.cuda.synchronize()
    assert torch.equal(o, o_ref)


@pytest.mark.L1
@torch_fork_set_rng(seed=44)
def test_dsl_sm100_thd_cu_nonzero_base_normalized():
    """The device-side metadata build NORMALIZES cu prefix sums (subtracts
    element 0): the packed buffers are addressed from token 0, so a cu
    tensor sliced from a larger prefix (cu[0] != 0) means the same lengths
    and must produce bitwise-identical results. The old host path errored
    on cu[0] != 0; a device-side build cannot raise (Rule 3), it
    normalizes."""
    _require_dsl()
    from cudnn.sdpa.fwd.api_dsl import SdpaFwdDslSm100

    b, h, s, d = 2, 4, 256, 128
    dtype = torch.float16
    q, k, v = (_bhsd(b, h, s, d, dtype) for _ in range(3))
    o = torch.zeros_like(q)
    api = SdpaFwdDslSm100(sample_q=q, sample_k=k, sample_v=v, sample_o=o, thd=True, cu_seq_q_lens=True, cu_seq_kv_lens=True)
    assert api.check_support()
    api.compile()

    def _run(base_q, base_kv):
        # Distinct Q/KV prefix tensors with DIFFERENT lengths and bases: a
        # normalization that subtracts one side's base from the other (or
        # shares one tensor for both) cannot pass this by accident.
        cu_q = torch.tensor([base_q, base_q + 200, base_q + 350], dtype=torch.int32, device="cuda")
        cu_kv = torch.tensor([base_kv, base_kv + 180, base_kv + 310], dtype=torch.int32, device="cuda")
        o.zero_()
        api.execute(q_tensor=q, k_tensor=k, v_tensor=v, o_tensor=o, seq_q_lens=cu_q, seq_kv_lens=cu_kv)
        torch.cuda.synchronize()
        return o.clone()

    assert torch.equal(_run(0, 0), _run(1000, 7000))


@pytest.mark.L1
@torch_fork_set_rng(seed=43)
def test_dsl_sm100_thd_d192_d128_device_meta():
    """d192/d128 (native MLA head dims) THD through the device-meta +
    envelope path: per-sequence numerics via the direct API — the graph THD
    harness assumes d_qk == d_v, so this flavor's THD leg is pinned here."""
    _require_dsl()
    from cudnn.sdpa.fwd.api_dsl import SdpaFwdDslSm100

    b, h, s = 2, 4, 256
    d_qk, d_v = 192, 128
    dtype = torch.float16
    scale = 1.0 / math.sqrt(d_qk)
    q, k = (_bhsd(b, h, s, d_qk, dtype) for _ in range(2))
    v = _bhsd(b, h, s, d_v, dtype)
    o = torch.zeros_like(v)
    api = SdpaFwdDslSm100(sample_q=q, sample_k=k, sample_v=v, sample_o=o, thd=True)
    assert api.check_support()
    api.compile()
    seq_lens = [200, 150]
    lens = torch.tensor(seq_lens, dtype=torch.int32, device="cuda")
    api.execute(q_tensor=q, k_tensor=k, v_tensor=v, o_tensor=o, seq_q_lens=lens, seq_kv_lens=lens)
    torch.cuda.synchronize()
    base_q = q.transpose(1, 2).reshape(b * s, h, d_qk)
    base_k = k.transpose(1, 2).reshape(b * s, h, d_qk)
    base_v = v.transpose(1, 2).reshape(b * s, h, d_v)
    base_o = o.transpose(1, 2).reshape(b * s, h, d_v)
    off = 0
    for length in seq_lens:
        qs = base_q[off : off + length].float()
        ks = base_k[off : off + length].float()
        vs = base_v[off : off + length].float()
        scores = torch.einsum("lhd,mhd->hlm", qs, ks) * scale
        ref = torch.einsum("hlm,mhd->lhd", torch.softmax(scores, dim=-1), vs)
        torch.testing.assert_close(base_o[off : off + length].float(), ref, atol=5e-2, rtol=3e-2)
        off += length


@pytest.mark.L0
@torch_fork_set_rng(seed=44)
def test_dsl_sm100_thd_d192_d128_multi_unit_per_cta(monkeypatch):
    """d192/d128 THD where a cluster claims more than one unit (issue #618).

    The sibling device_meta case is one unit per cluster, so it never re-enters
    the K/V pipeline. FROST_THD_CLUSTERS pins the persistent grid to 4 clusters
    against 16 live units, making every cluster run four unit ranges."""
    _require_dsl()
    from cudnn.sdpa.fwd.api_dsl import SdpaFwdDslSm100

    monkeypatch.setenv("FROST_THD_CLUSTERS", "4")
    b, h, s = 2, 4, 1024
    d_qk, d_v = 192, 128
    dtype = torch.float16
    scale = 1.0 / math.sqrt(d_qk)
    q, k = (_bhsd(b, h, s, d_qk, dtype) for _ in range(2))
    v = _bhsd(b, h, s, d_v, dtype)
    o = torch.zeros_like(v)
    api = SdpaFwdDslSm100(sample_q=q, sample_k=k, sample_v=v, sample_o=o, thd=True)
    assert api.check_support()
    api.compile()
    seq_lens = [1024, 768]
    lens = torch.tensor(seq_lens, dtype=torch.int32, device="cuda")
    api.execute(q_tensor=q, k_tensor=k, v_tensor=v, o_tensor=o, seq_q_lens=lens, seq_kv_lens=lens)
    torch.cuda.synchronize()
    base_q = q.transpose(1, 2).reshape(b * s, h, d_qk)
    base_k = k.transpose(1, 2).reshape(b * s, h, d_qk)
    base_v = v.transpose(1, 2).reshape(b * s, h, d_v)
    base_o = o.transpose(1, 2).reshape(b * s, h, d_v)
    off = 0
    for length in seq_lens:
        qs = base_q[off : off + length].float()
        ks = base_k[off : off + length].float()
        vs = base_v[off : off + length].float()
        scores = torch.einsum("lhd,mhd->hlm", qs, ks) * scale
        ref = torch.einsum("hlm,mhd->lhd", torch.softmax(scores, dim=-1), vs)
        torch.testing.assert_close(base_o[off : off + length].float(), ref, atol=5e-2, rtol=3e-2)
        off += length


@pytest.mark.L0
@torch_fork_set_rng(seed=42)
def test_dsl_sm100_thd_execute_cuda_graph_capture():
    """Issue #552 endgame (d128): THD execute is CUDA-GRAPH CAPTURABLE — no
    D2H, no pageable H2D, plan-time envelope grid. Capture once, then
    replay with DIFFERENT lengths written into the same device tensors: the
    replay must honor them (per-sequence lengths are read on device by the
    setup and main kernels), proving no host value was baked into the
    graph."""
    _require_dsl()
    from cudnn.sdpa.fwd.api_dsl import SdpaFwdDslSm100

    b, h, s, d = 2, 4, 256, 128
    dtype = torch.float16
    scale = 1.0 / math.sqrt(d)
    q, k, v = (_bhsd(b, h, s, d, dtype) for _ in range(3))
    o = torch.zeros_like(q)
    api = SdpaFwdDslSm100(sample_q=q, sample_k=k, sample_v=v, sample_o=o, thd=True)
    assert api.check_support()
    api.compile()
    lens = torch.tensor([200, 150], dtype=torch.int32, device="cuda")

    def _check(seq_lens):
        base_q = q.transpose(1, 2).reshape(b * s, h, d)
        base_k = k.transpose(1, 2).reshape(b * s, h, d)
        base_v = v.transpose(1, 2).reshape(b * s, h, d)
        base_o = o.transpose(1, 2).reshape(b * s, h, d)
        off = 0
        for length in seq_lens:
            qs = base_q[off : off + length].float()
            ks = base_k[off : off + length].float()
            vs = base_v[off : off + length].float()
            scores = torch.einsum("lhd,mhd->hlm", qs, ks) * scale
            ref = torch.einsum("hlm,mhd->lhd", torch.softmax(scores, dim=-1), vs)
            torch.testing.assert_close(base_o[off : off + length].float(), ref, atol=5e-2, rtol=3e-2)
            off += length

    # Warm-up (compile artifacts, allocator, launcher state), then capture.
    api.execute(q_tensor=q, k_tensor=k, v_tensor=v, o_tensor=o, seq_q_lens=lens, seq_kv_lens=lens)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(graph):
            api.execute(q_tensor=q, k_tensor=k, v_tensor=v, o_tensor=o, seq_q_lens=lens, seq_kv_lens=lens)
        # Clobber O before each replay: the warm-up (and nothing else) has already
        # produced the [200, 150] answer, so without this the first assertion
        # would be satisfied by stale warm-up output even if replay did nothing.
        o.zero_()
        graph.replay()
        torch.cuda.synchronize()
        _check([200, 150])
        # New lengths into the SAME device tensor — replay must honor them.
        lens.copy_(torch.tensor([64, 33], dtype=torch.int32, device="cuda"))
        o.zero_()
        graph.replay()
        torch.cuda.synchronize()
        _check([64, 33])
    finally:
        graph.reset()


@pytest.mark.L0
@torch_fork_set_rng(seed=0)
def test_dsl_sm100_thd_declared_total_bounds_capacity_tail():
    """``sdpa(max_total_seq_len_q/kv=...)`` makes the THD token extent EXACT.

    A ragged graph declares ``(B, H, S_max, D)`` plus device ragged offsets, so
    the packed total is not expressible as a dim: without the attribute the
    execute path infers an upper bound from buffer geometry. That bound is
    memory-safe but loose, and the rows between the real total and the capacity
    are masked yet still multiplied (``P == 0`` times V), so they must be
    FINITE. A caller that over-allocates and leaves the tail unwritten
    therefore poisons whole tiles through ``0 * NaN`` (issue #624).

    Two mechanisms now put that tail out of reach: declaring the total clamps
    the host-derived extent, and the THD setup kernel clamps the K/V extent to
    ``cu_k[B]`` device-side regardless. Same graph, same data, only the tail
    fill differs -- a NaN tail must be inert either way, and the two paths must
    agree bit for bit."""
    _require_dsl()
    import cudnn

    dev = "cuda"
    H, d = 8, 128
    dtype = torch.bfloat16
    seq_lens = [200, 150, 47]  # total 397 -- deliberately not a TILE_N multiple
    B, S_max, T = len(seq_lens), max(seq_lens), sum(seq_lens)
    CAP = 640  # > T: rows [T, CAP) are the over-allocated, unwritten tail
    cu = [0]
    for s_i in seq_lens:
        cu.append(cu[-1] + s_i)
    scale = 1.0 / math.sqrt(d)

    q_pk = torch.randn(T, H, d, device=dev, dtype=dtype)
    k_live = torch.randn(T, H, d, device=dev, dtype=dtype)
    v_live = torch.randn(T, H, d, device=dev, dtype=dtype)

    def _run(tail_value, declare_total):
        k_buf = torch.full((CAP, H, d), tail_value, device=dev, dtype=dtype)
        v_buf = torch.full((CAP, H, d), tail_value, device=dev, dtype=dtype)
        k_buf[:T], v_buf[:T] = k_live, v_live

        stride = (S_max * H * d, d, H * d, 1)
        io = cudnn.data_type.BFLOAT16
        g = cudnn.pygraph(io_data_type=io, intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)
        tq = g.tensor(dim=[B, H, S_max, d], stride=list(stride), data_type=io, name="q")
        tk = g.tensor(dim=[B, H, S_max, d], stride=list(stride), data_type=io, name="k")
        tv = g.tensor(dim=[B, H, S_max, d], stride=list(stride), data_type=io, name="v")
        slq = torch.tensor(seq_lens, dtype=torch.int32, device=dev).view(B, 1, 1, 1)
        cu_t = torch.tensor(cu, dtype=torch.int64, device=dev)
        ro = (cu_t * H * d).view(B + 1, 1, 1, 1)
        sq, skv = g.tensor_like(slq), g.tensor_like(slq)
        qro, kro, vro, oro = (g.tensor_like(ro) for _ in range(4))
        tq.set_ragged_offset(qro)
        tk.set_ragged_offset(kro)
        tv.set_ragged_offset(vro)
        totals = dict(max_total_seq_len_q=T, max_total_seq_len_kv=T) if declare_total else {}
        o, _ = g.sdpa(
            name="sdpa",
            q=tq,
            k=tk,
            v=tv,
            generate_stats=False,
            attn_scale=scale,
            use_causal_mask=True,
            use_padding_mask=True,
            seq_len_q=sq,
            seq_len_kv=skv,
            **totals,
        )
        o.set_output(True).set_dim([B, H, S_max, d]).set_stride(list(stride))
        o.set_ragged_offset(oro)
        g.validate()
        g.build_operation_graph()
        g.create_execution_plans([cudnn.heur_mode.A])
        _select_engine(g, half_engine_names(_ARCH))
        g.check_support()
        g.build_plans()
        o_buf = torch.zeros(T, H, d, device=dev, dtype=dtype)
        vp = {tq: q_pk, tk: k_buf, tv: v_buf, o: o_buf, sq: slq, skv: slq, qro: ro, kro: ro, vro: ro, oro: ro}
        g.execute(vp, torch.empty(max(g.get_workspace_size(), 1), device=dev, dtype=torch.uint8))
        torch.cuda.synchronize()
        return o_buf

    declared_nan = _run(float("nan"), declare_total=True)
    declared_zero = _run(0.0, declare_total=True)
    assert not torch.isnan(declared_nan).any(), (
        f"declared max_total_seq_len must clamp the TMA extent to the packed total, but the "
        f"unwritten capacity tail still reached P@V: {int(torch.isnan(declared_nan).sum())} NaNs in O"
    )
    assert torch.equal(declared_nan, declared_zero), "O must not depend on the capacity tail once the total is declared"

    # The undeclared path is NaN-safe too, and deliberately so: the THD setup
    # kernel now patches the K/V descriptor extent to cu_k[B] device-side on
    # every flavor, which bounds the tail without any host declaration. Before
    # that clamp this same call poisoned ~50% of O, and this assertion was
    # inverted -- it asserted the NaN to prove the tail was reachable.
    undeclared_nan = _run(float("nan"), declare_total=False)
    undeclared_zero = _run(0.0, declare_total=False)
    assert not torch.isnan(undeclared_nan).any(), (
        f"the device-side K/V extent clamp must bound the capacity tail with or without a declared "
        f"total: {int(torch.isnan(undeclared_nan).sum())} NaNs in O"
    )
    assert torch.equal(undeclared_nan, undeclared_zero), "O must not depend on the capacity tail"
    # Declaring the total is now a host-side tightening (capacity, grid and
    # workspace sizing) rather than the only thing standing between the kernel
    # and the tail -- so both paths must agree bit for bit.
    assert torch.equal(declared_nan, undeclared_nan), "declaring the packed total must not change the result"


@pytest.mark.L0
@torch_fork_set_rng(seed=0)
def test_dsl_sm100_thd_interleaved_kv_views():
    """THD K/V bound as strided VIEWS of one fused [T, 2, H, D] record — the
    layout torch.nn.attention.varlen users produce by slicing a fused KV
    projection (declared token stride 2*H*D, V at element offset H*D).

    Regression for issue #613: the execute-time token capacity must come from
    the view's element SPAN. numel()-derived extents HALVE for these views
    (the TMA descriptors then cut off half the tokens — silently wrong O),
    and storage-derived extents over-claim into allocator slack, whose NaN
    bit patterns poison masked rows through P(=0) * V."""
    _require_dsl()
    import cudnn

    dev = "cuda"
    H, d = 8, 128
    dtype = torch.bfloat16
    seq_lens = [200, 150, 47]
    B, S_max, T = len(seq_lens), max(seq_lens), sum(seq_lens)
    cu = [0]
    for s_i in seq_lens:
        cu.append(cu[-1] + s_i)
    scale = 1.0 / math.sqrt(d)

    q_pk = torch.randn(T, H, d, device=dev, dtype=dtype)
    kv_rec = torch.randn(T, 2, H, d, device=dev, dtype=dtype)  # fused record
    k_view, v_view = kv_rec[:, 0], kv_rec[:, 1]  # token stride 2*H*d, V offset H*d

    def _graph_run(k_buf, v_buf, kv_token_stride):
        q_stride = (S_max * H * d, d, H * d, 1)
        kv_stride = (S_max * kv_token_stride, d, kv_token_stride, 1)
        io = cudnn.data_type.BFLOAT16
        g = cudnn.pygraph(io_data_type=io, intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)
        tq = g.tensor(dim=[B, H, S_max, d], stride=list(q_stride), data_type=io, name="q")
        tk = g.tensor(dim=[B, H, S_max, d], stride=list(kv_stride), data_type=io, name="k")
        tv = g.tensor(dim=[B, H, S_max, d], stride=list(kv_stride), data_type=io, name="v")
        slq = torch.tensor(seq_lens, dtype=torch.int32, device=dev).view(B, 1, 1, 1)
        cu_t = torch.tensor(cu, dtype=torch.int64, device=dev)
        ro_q = (cu_t * H * d).view(B + 1, 1, 1, 1)
        ro_kv = (cu_t * kv_token_stride).view(B + 1, 1, 1, 1)
        sq, skv = g.tensor_like(slq), g.tensor_like(slq)
        qro, kro, vro, oro = (g.tensor_like(ro_q) for _ in range(4))
        tq.set_ragged_offset(qro)
        tk.set_ragged_offset(kro)
        tv.set_ragged_offset(vro)
        o, _ = g.sdpa(
            name="sdpa", q=tq, k=tk, v=tv, generate_stats=False, attn_scale=scale, use_causal_mask=True, use_padding_mask=True, seq_len_q=sq, seq_len_kv=skv
        )
        o.set_output(True).set_dim([B, H, S_max, d]).set_stride(list(q_stride))
        o.set_ragged_offset(oro)
        g.validate()
        g.build_operation_graph()
        g.create_execution_plans([cudnn.heur_mode.A])
        _select_engine(g, half_engine_names(_ARCH))
        g.check_support()
        g.build_plans()
        o_buf = torch.zeros(T, H, d, device=dev, dtype=dtype)
        vp = {tq: q_pk, tk: k_buf, tv: v_buf, o: o_buf, sq: slq, skv: slq, qro: ro_q, kro: ro_kv, vro: ro_kv, oro: ro_q}
        g.execute(vp, torch.empty(max(g.get_workspace_size(), 1), device=dev, dtype=torch.uint8))
        torch.cuda.synchronize()
        return o_buf

    o_views = _graph_run(k_view, v_view, 2 * H * d)
    o_packed = _graph_run(k_view.contiguous(), v_view.contiguous(), H * d)
    assert torch.equal(o_views, o_packed), f"interleaved K/V views diverge from packed binding: max|diff|={(o_views - o_packed).abs().max().item()}"


@pytest.mark.L1
@torch_fork_set_rng(seed=40)
def test_dsl_sm100_thd_kv_zero_capacity_clamp():
    """All-zero KV lengths, both storage shapes (issue #552): with LIVE K/V
    storage the launch binds the buffers' capacity and the kernel's
    per-sequence dead-row path zeroes O; with ZERO-numel K/V buffers the
    packed-KV clamp binds the one never-dereferenced dummy token instead (a
    zero-token view cannot back a TMA descriptor). Both must produce O == 0
    on every live row."""
    _require_dsl()
    from cudnn.sdpa.fwd.api_dsl import SdpaFwdDslSm100

    b, h, s, d = 2, 4, 128, 128
    dtype = torch.float16
    q = _bhsd(b, h, s, d, dtype)
    k, v = _bhsd(b, h, s, d, dtype), _bhsd(b, h, s, d, dtype)
    o = torch.full_like(q, 7.0)
    api = SdpaFwdDslSm100(sample_q=q, sample_k=k, sample_v=v, sample_o=o, thd=True)
    assert api.check_support()
    api.compile()
    lens_q = torch.tensor([100, 80], dtype=torch.int32, device="cuda")
    lens_kv = torch.zeros(2, dtype=torch.int32, device="cuda")

    def _run(k_buf, v_buf):
        o.fill_(7.0)
        api.execute(q_tensor=q, k_tensor=k_buf, v_tensor=v_buf, o_tensor=o, seq_q_lens=lens_q, seq_kv_lens=lens_kv)
        torch.cuda.synchronize()
        return o.transpose(1, 2).reshape(b * s, h, d)[: 100 + 80].clone()

    live_capacity = _run(k, v)
    zero_capacity = _run(torch.empty(0, dtype=dtype, device="cuda"), torch.empty(0, dtype=dtype, device="cuda"))
    assert (live_capacity == 0).all(), "dead rows must be zeroed by the kernel's dead-row path"
    assert torch.equal(live_capacity, zero_capacity)


_COMBO_MASKS = {
    "dense": ["none", "causal", "causal_br", "swa", "padded", "band", "band_br", "band_swa", "swa_br"],
    # THD forces padding internally, so its mask axis rides on top of that.
    # causal_br: the kernels anchor the BR diagonal at each sequence's own
    # (seq_len_q[b], seq_len_kv[b]) from the cu_seqlen metadata.
    # band/band_br: diagonal-band right-bound widening (BAND_RIGHT).
    "thd": ["none", "causal", "swa", "causal_br", "band", "band_br", "swa_br"],
}


def _sm100_combo_l0(dtype, heads, sink, layout, mask):
    # For each masked row, four triples cover every pair of dtype, head grouping and sink.
    odd_parity = (dtype == torch.bfloat16) ^ (heads == "gqa") ^ sink
    return mask == "none" or odd_parity == (layout == "dense")


def _combo_cases():
    import itertools

    cases, ids = [], []
    for flavor, dtype, heads, sink, layout in itertools.product(_FLAVORS, _DTYPES, ["mha", "gqa"], [False, True], ["dense", "thd"]):
        for mask in _COMBO_MASKS[layout]:
            in_l0 = _SM != 100 or _sm100_combo_l0(dtype, heads, sink, layout, mask)
            level = pytest.mark.L0 if in_l0 else pytest.mark.L1
            cases.append(pytest.param(flavor, dtype, heads, sink, layout, mask, marks=level))
            ids.append(
                "-".join(
                    [
                        {512: "dsv4", 256: "qwen", 128: "llama", 64: "gptoss"}[flavor],
                        "fp16" if dtype == torch.float16 else "bf16",
                        heads,
                        "sink" if sink else "nosink",
                        layout,
                        mask,
                    ]
                )
            )
    return cases, ids


_COMBO_CASES, _COMBO_IDS = _combo_cases()


@pytest.mark.parametrize("flavor,dtype,heads,sink,layout,mask", _COMBO_CASES, ids=_COMBO_IDS)
@torch_fork_set_rng(seed=0)
def test_dsl_sm100_combo(flavor, dtype, heads, sink, layout, mask):
    """Compare dtype, head grouping, sink, layout and mask interactions with the reference."""
    _require_dsl()
    d = flavor
    scale = 1.0 / math.sqrt(d)
    H_q, H_kv = (8, 8) if heads == "mha" else (8, 2)
    sink_t = torch.randn(1, H_q, 1, 1, dtype=torch.float32, device="cuda") if sink else None
    if layout == "dense":
        _combo_dense(d, dtype, H_q, H_kv, scale, sink_t, mask)
    else:
        _combo_thd(d, dtype, H_q, H_kv, scale, sink_t, mask)


# Compile the D192 half-precision specialization for each selected target.
_SM100_D192_F16_SASS_PROBE = forward_sass_probe_source("""
    # The PRODUCTION geometry of the DSv3 chart layer the split was measured on (B200, B=1 H=128/128 d_qk=192 d_v=128
    # bf16 S=8K, Stats, cga2 = the adapter's default for an f16 build); the per-arch field (exp2_fma_split) and the causal
    # specialization (window_right / sched_policy) come from the caller as the record api_dsl.template_params() builds.
    params = TemplateParams(dtype_qkv=2, dtype_o=2, cta_mma=2, qh_per_kh=1, **params_kw)
    mod = _load_sm100_kernel_module((192, 128), params, fp8=False, pertensor=False, rubin=False)
    # MUFU.EX2 the kernel must carry: per traced softmax body one alpha exp2 plus the non-emulated columns; the body is
    # traced once per softmax warpgroup and, on a masked specialization, once more for the masked arm.
    n_bodies = (2 if getattr(mod.CFG, "SOFTMAX_WARPGROUPS", 2) == 2 else 1) * (2 if mod.CFG.MASK_FLAGS else 1)
    print("EXPECT_MUFU_EX2", n_bodies * (mod.CFG.TILE_N - mod._E2E_EMULATED_COLS + 1))
    print("EMULATED_COLS", mod._E2E_EMULATED_COLS)
    print("CAUSAL_SPLIT_SPELLING", int(mod._DENSE_CAUSAL_PUBLIC_EXP2_MIX))
    print("E2E_ENABLED", int(mod._E2E_ENABLED))
    mod.compile(d_qk=192, d_v=128, has_lse=True)
    """)
# The two specializations the breadth measurement covered: dense (NATURAL) and top-left causal (LPT_L2, the heuristics'
# pick on both trees), as extra TemplateParams fields on top of the per-arch record.
_D192_F16_SPECS = {"dense": {}, "causal": {"window_right": 0, "sched_policy": 2}}


@pytest.mark.host_only(100)
@pytest.mark.L0
@requires_dsl
@pytest.mark.parametrize("spec", sorted(_D192_F16_SPECS))
def test_sm100_d192_f16_exp2_split_sass_pins(tmp_path, spec):
    """Compile each specialization and check the selected attention configuration."""
    from cudnn.sdpa.fwd.api_dsl import _exp2_fma_split_for

    assert _exp2_fma_split_for((10, 0), kind="f16", flavor=(192, 128)) is True, "the cc 10.0 record must switch the split ON for this kernel"
    probe = run_sass_probe(
        tmp_path, probe_src=_SM100_D192_F16_SASS_PROBE, arch="sm_100a", params={"exp2_fma_split": True, **_D192_F16_SPECS[spec]}, tag=f"d192_f16_{spec}"
    )
    assert probe.expect["E2E_ENABLED"] == 1, "the cc 10.0 record must switch the split ON"
    assert probe.expect["EMULATED_COLS"] == 32, f"the shipped pattern emulates 32 of 128 columns, the module says {probe.expect['EMULATED_COLS']}"
    assert probe.expect["CAUSAL_SPLIT_SPELLING"] == (1 if spec == "causal" else 0), "the dense top-left causal arm takes the split's spelling with the claim"


@pytest.mark.host_only(100)
@pytest.mark.L0
@requires_dsl
@pytest.mark.parametrize("spec", sorted(_D192_F16_SPECS))
def test_sm103_d192_f16_exp2_split_is_folded_out_sass_pins(tmp_path, spec):
    """Compile each specialization and check the selected attention configuration."""
    from cudnn.sdpa.fwd.api_dsl import _exp2_fma_split_for

    assert _exp2_fma_split_for((10, 3), kind="f16", flavor=(192, 128)) is False, "the cc 10.3 record must fold the split OUT"
    probe = run_sass_probe(
        tmp_path, probe_src=_SM100_D192_F16_SASS_PROBE, arch="sm_103a", params={"exp2_fma_split": False, **_D192_F16_SPECS[spec]}, tag=f"d192_f16_{spec}"
    )
    assert probe.expect["E2E_ENABLED"] == 0, "the cc 10.3 record must fold the split OUT"
    assert probe.expect["EMULATED_COLS"] == 0, f"no column may be emulated by the split with the gate off, the module says {probe.expect['EMULATED_COLS']}"
    assert probe.expect["CAUSAL_SPLIT_SPELLING"] == 0, "the causal arm's exp2-split spelling must fold out with the claim"


# The CI arch targets select this module explicitly; imported tests need L0.
import native_forward_half_cases as _native_half_checks


@pytest.mark.L0
@requires_dsl
class TestNativeHalfStrides:
    test_current_storage = staticmethod(_native_half_checks.test_half_native_has_no_execute_allocations_and_replays_current_storage)
    test_mixed_layout = staticmethod(_native_half_checks.test_half_native_preserves_native_operands_and_split_output)
    test_wrapper_workspace = staticmethod(_native_half_checks.test_sm100_wrapper_supplies_current_workspace)
    test_compiled_budget = staticmethod(_native_half_checks.test_half_compiled_workspace_query_uses_prepared_budget)
    test_invalid_bindings = staticmethod(_native_half_checks.test_half_native_rejects_invalid_bindings_before_launch)
    test_physical_wide_stride = staticmethod(_native_half_checks.test_half_native_physical_wide_stride)
    test_artifact_reload = staticmethod(_native_half_checks.test_half_native_artifact_reloads_without_jit)
    test_launch_stream = staticmethod(_native_half_checks.test_half_native_follows_launch_stream)


# Keep native stride coverage in the architecture-specific CI entry.
from native_forward_stride_cases import check_native_dense_permutations as _native_dense_permutations


@pytest.mark.L0
@requires_dsl
class TestNativeDenseStrides:
    test_permutations = staticmethod(_native_dense_permutations)


@pytest.mark.L0
@requires_dsl
@pytest.mark.skipif(_SM not in (100, 103), reason="D192 LPT on SM100/SM103; native SM107 has its own CI entry")
class TestD192Lpt:
    """D192 work scheduling through retained dense and ragged replay."""

    import sdpa_d192_lpt as _checks

    test_dense_replay = staticmethod(_checks.test_dense_replay)
    test_ragged_replay = staticmethod(_checks.test_ragged_replay)


@pytest.mark.L0
@requires_dsl
@pytest.mark.skipif(_SM not in (100, 103), reason="D192 origins on SM100/SM103; SM107 has its own CI entry")
class TestD192PhysicalOrigins:
    """Independent Q/K/V/O/Stats offsets through the native CI entrypoint."""

    import sdpa_d192_origins as _checks

    test_independent_origins = staticmethod(_checks.test_independent_origins)
    test_split_independent_origins = staticmethod(_checks.test_split_independent_origins)
    test_split_origins_require_matching_extension = staticmethod(_checks.test_split_origins_require_matching_extension)


@pytest.mark.L0
@requires_dsl
@pytest.mark.skipif(_SM not in (100, 103), reason="D64 THD split on SM100/SM103; SM107 has its own CI entry")
class TestD64ThdSplit:
    """Nonpaged D64 split and physical origins through the native CI entrypoint."""

    import sdpa_d64_thd_split as _checks

    test_explicit_contract_and_template = staticmethod(_checks.test_explicit_contract_and_template)
    test_origins_and_replay = staticmethod(_checks.test_origins_and_replay)
    test_proper_divisor_pack_replay = staticmethod(_checks.test_proper_divisor_pack_replay)
    test_standalone_compact_replay = staticmethod(_checks.test_standalone_compact_replay)


@pytest.mark.L0
@requires_dsl
@pytest.mark.skipif(_SM not in (100, 103), reason="native SM100/SM103; SM107 has its own CI entry")
class TestNativeScalarTailSplit:
    """Run native regression coverage from the architecture CI entrypoint."""

    import sdpa_scalar_tail_split as _checks

    test_half_scalar_tail_explicit_candidate_admission = staticmethod(_checks.test_half_scalar_tail_explicit_candidate_admission)
    test_half_scalar_tail_graph_overrides_and_replay = staticmethod(_checks.test_half_scalar_tail_graph_overrides_and_replay)


@pytest.mark.L0
@requires_dsl
@pytest.mark.skipif(_SM not in (100, 103), reason="D256 paged packed split on SM100/SM103")
class TestPagedD256PackedSplit:
    """Combined packing/splitting, physical origins and standalone replay."""

    import sdpa_d256_paged_split_checks as _checks

    test_origins_and_replay = staticmethod(_checks.test_origins_and_replay)
    test_batch_and_golden = staticmethod(_checks.test_batch_and_golden)


@pytest.mark.L0
@requires_dsl
@pytest.mark.skipif(_SM not in (100, 103), reason="D64 paged origins on SM100/SM103")
class TestPagedD64PhysicalOrigins:
    """Paged queries keep physical row origins distinct from valid lengths."""

    @pytest.mark.parametrize(
        "dtype,layout,stats,splits,packed,page,q_bound",
        [
            ("bfloat16", "hnd", "token", 1, False, 16, None),
            ("bfloat16", "hnd", "token", 1, False, 16, 64),
            ("float16", "nhd", "head", 1, False, 64, 64),
            ("bfloat16", "hnd", "head", 2, True, 16, None),
            ("float16", "nhd", "token", 3, False, 128, None),
            ("float16", "mixed", "head", 9, True, 256, None),
        ],
        ids=["bf16-unsplit", "bf16-short-unsplit", "fp16-short-unsplit", "bf16-packed-split2", "fp16-unpacked-split3", "fp16-packed-split9"],
    )
    def test_origins_and_replay(self, dtype, layout, stats, splits, packed, page, q_bound):
        from sdpa.frost.test_sdpa_fwd_paged_thd_origins import test_paged_thd_origins_rebind_and_capture as check

        check(64, dtype, layout, stats, 1, splits, packed, page_size=page, kv_bound=1024, cpu_reference=True, q_bound=q_bound)


@pytest.mark.L0
@requires_dsl
@pytest.mark.skipif(_SM not in (100, 103), reason="D64/D128 single-sequence setup on SM100/SM103")
class TestSingleSequenceSetup:
    """The one-sequence setup and generic batch path compute identical bytes."""

    import sdpa_single_sequence_setup_sm100 as _checks

    test_physical_origins = staticmethod(_checks.test_single_sequence_physical_origins)
    test_batch_bytes = staticmethod(_checks.test_single_sequence_batch_bytes)
    test_paged_origins = staticmethod(_checks.test_single_sequence_paged_origins)


@pytest.mark.L0
@requires_dsl
@pytest.mark.skipif(_SM not in (100, 103), reason="D64/D128 split setup on SM100/SM103")
class TestUnifiedSplitSetup:
    """Split partials and final physical origins survive runtime batch changes."""

    import sdpa_split_setup_sm100 as _checks

    test_paged_origins = staticmethod(_checks.test_single_sequence_paged_origins)
    test_dense_origins = staticmethod(_checks.test_single_sequence_dense_origins)
    test_mixed_origins = staticmethod(_checks.test_single_sequence_mixed_origins)
    test_batch_bytes = staticmethod(_checks.test_runtime_batch_bytes)
    test_device_split = staticmethod(_checks.test_runtime_batch_device_split)
    test_device_split_reservation = staticmethod(_checks.test_device_split_fits_padded_reservation)
    test_device_split_empty_slots = staticmethod(_checks.test_device_split_empty_slots)


@pytest.mark.L0
@requires_dsl
@pytest.mark.skipif(_SM not in (100, 103), reason="D128 live-column decode on SM100/SM103")
class TestDecodeLiveColumns:
    """Numerical routes, retained replay, batch invariance and refill coverage."""

    import test_sdpa_fwd_decode_live_columns_sm100 as _graph
    import test_sdpa_fwd_decode_live_columns_determinism as _determinism

    live_column_route = staticmethod(_graph.live_column_route)
    test_graph = staticmethod(_graph.test_live_columns_graph)
    test_features = staticmethod(_graph.test_live_columns_graph_features)
    test_existing_routes = staticmethod(_graph.test_live_columns_keep_existing_routes)
    test_replay_batch = staticmethod(_determinism.test_live_columns_replay_batch)
    test_whole_group_replay_batch = staticmethod(_determinism.test_whole_group_replay_batch)
    test_window_boundary_replay_batch = staticmethod(_determinism.test_window_one_wave_boundary_replay_batch)
    test_golden = staticmethod(_determinism.test_live_columns_golden)
    test_warm_refill = staticmethod(_determinism.test_live_columns_warm_refill)


@pytest.mark.L0
@requires_dsl
@pytest.mark.skipif(_SM not in (100, 103), reason="SM100/SM103 native D64 packed THD prefill")
class TestD64ThdPackedUnsplit:
    """Direct final stores, independent origins and retained batch/replay bytes."""

    import sdpa_d64_thd_packed_unsplit as _checks

    test_contract = staticmethod(_checks.test_contract)
    test_paged_origins = staticmethod(_checks.test_paged_origins)
    test_nonpaged_origins = staticmethod(_checks.test_nonpaged_origins)
    test_standalone = staticmethod(_checks.test_standalone)
    test_batch_and_golden = staticmethod(_checks.test_batch_and_golden)
    test_warm_refill = staticmethod(_checks.test_warm_refill)


@pytest.mark.L0
@requires_dsl
@pytest.mark.skipif(_SM is None or not 100 <= _SM <= 106, reason="SM100-family entry; native SM107 entry owns Rubin")
class TestSplitCombineZeroWeight:
    """The fixed-order combine excludes zero-weight payloads before multiplication."""

    import split_combine_zero_weight_checks as _checks

    test_partial_and_chain = staticmethod(_checks.test_zero_weight_partial_and_chain_are_excluded)
    test_replay_and_batch_invariance = staticmethod(_checks.test_zero_weight_replay_and_batch_invariance)


def _override_default_plan_case(d_shape, declared):
    """Dense BSHD bf16 bottom-right causal with execute-time overrides, declared at ``declared`` rows and run at 300 (off the KV
    tile). Rows past the run hold NaN in Q / K / V and a sentinel in O."""
    import cudnn

    b, hq, hk = 1, 4, 4
    d, dv = d_shape
    s = 300

    def make(h, width, fill):
        t = torch.full((b, declared, h, width), fill, device="cuda", dtype=torch.bfloat16)
        t[:, :s] = torch.randn(b, s, h, width, device="cuda").to(torch.bfloat16)
        return t

    q, k, v, o = make(hq, d, float("nan")), make(hk, d, float("nan")), make(hk, dv, float("nan")), make(hq, dv, -7.0)
    st = lambda h, w: [declared * h * w, w, h * w, 1]  # noqa: E731
    g = cudnn.pygraph(
        io_data_type=cudnn.data_type.BFLOAT16,
        intermediate_data_type=cudnn.data_type.FLOAT,
        compute_data_type=cudnn.data_type.FLOAT,
        is_override_shape_enabled=True,
    )
    tq, tk, tv = (g.tensor(dim=[b, h, declared, w], stride=st(h, w), data_type=cudnn.data_type.BFLOAT16) for h, w in ((hq, d), (hk, d), (hk, dv)))
    to, _ = g.sdpa(q=tq, k=tk, v=tv, generate_stats=False, attn_scale=d**-0.5, use_causal_mask_bottom_right=True)
    to.set_output(True).set_dim([b, hq, declared, dv]).set_stride(st(hq, dv)).set_data_type(cudnn.data_type.BFLOAT16)
    g.validate()
    g.build_operation_graph()
    g.create_execution_plans([cudnn.heur_mode.A, cudnn.heur_mode.FALLBACK])
    g.check_support()
    g.build_plans()
    plan = g.get_plan_name_at_index(g._plan_index)
    tensors = (tq, tk, tv, to)
    ov = dict(
        override_uids=[t.get_uid() for t in tensors],
        override_shapes=[[b, h, s, w] for h, w in ((hq, d), (hk, d), (hk, dv), (hq, dv))],
        override_strides=[st(h, w) for h, w in ((hq, d), (hk, d), (hk, dv), (hq, dv))],
    )
    ws = torch.empty(max(1, g.get_workspace_size(**ov)), device="cuda", dtype=torch.uint8)
    g.execute({tq: q, tk: k, tv: v, to: o}, ws, **ov)
    torch.cuda.synchronize()
    ref = torch.nn.functional.scaled_dot_product_attention(*(x[:, :s].transpose(1, 2).float() for x in (q, k, v)), is_causal=True).transpose(1, 2)
    return plan, o[:, :s].float(), ref


@pytest.mark.skipif(_SM not in (100, 103), reason="the backend misreads dense overrides on cc 10.0 / 10.3")
@pytest.mark.parametrize(
    "d_shape,declared",
    [
        pytest.param((128, 128), 1024, marks=pytest.mark.L0),
        pytest.param((64, 64), 1024, marks=pytest.mark.L1),
        pytest.param((192, 128), 16384, marks=pytest.mark.L1),
        pytest.param((256, 256), 1024, marks=pytest.mark.L1),
        pytest.param((512, 512), 1024, marks=pytest.mark.L1),
    ],
)
def test_dense_override_default_plan_ignores_the_unused_rows(d_shape, declared, monkeypatch):
    """The default plan of a dense causal override-enabled graph serves a shorter run whose unused rows hold NaN: O's live rows
    match the reference, and it is a FROST plan. The suite's FROST opt-in is cleared, so placement picks the plan."""
    _require_dsl()
    monkeypatch.delenv("CUDNN_FRONTEND_ENABLE_FROST_ENGINES", raising=False)
    plan, out, ref = _override_default_plan_case(d_shape, declared)
    assert not plan.startswith("eng"), plan
    torch.testing.assert_close(out, ref, atol=2e-2, rtol=2e-2)


@pytest.mark.L1
@pytest.mark.skipif(_SM not in (100, 103), reason="the backend misreads dense overrides on cc 10.0 / 10.3")
def test_dense_override_pinned_lowering_refuses_a_changed_run(monkeypatch):
    """A D192/V128 causal square declared at 8192 lowers to a plan that pins the declaration. Under overrides the default
    plan is still that FROST plan, and a shorter run raises instead of reaching the backend, which misreads the unused rows."""
    _require_dsl()
    monkeypatch.delenv("CUDNN_FRONTEND_ENABLE_FROST_ENGINES", raising=False)
    with pytest.raises(Exception, match="S_q"):
        _override_default_plan_case((192, 128), 8192)


@pytest.mark.skipif(_SM not in (100, 103), reason="SM100 / SM103 dense split-KV plans")
@pytest.mark.parametrize(
    "b,s_q,s_kv,decl_s_q,decl_s_kv",
    [
        pytest.param(1, 16, 8192, 32, 16384, marks=pytest.mark.L0, id="b1_short_q"),
        pytest.param(8, 4, 4096, 8, 8192, marks=pytest.mark.L1, id="b8_short_q"),
    ],
)
def test_dense_override_default_plan_serves_a_shorter_query_run(b, s_q, s_kv, decl_s_q, decl_s_kv, monkeypatch):
    """Short-Q dense GQA declared at a bucket and run at fewer query rows: the default plan serves the run. A split-KV plan
    launches only the declared S_q, so overrides may not offer one."""
    import cudnn

    _require_dsl()
    monkeypatch.delenv("CUDNN_FRONTEND_ENABLE_FROST_ENGINES", raising=False)
    hq, hk, d = 32, 8, 128
    st = lambda h, s: [s * h * d, d, h * d, 1]  # noqa: E731  declaration-sized BSHD storage
    q = torch.randn(b, decl_s_q, hq, d, device="cuda", dtype=torch.bfloat16)
    k, v = (torch.randn(b, decl_s_kv, hk, d, device="cuda", dtype=torch.bfloat16) for _ in range(2))
    g = cudnn.pygraph(
        io_data_type=cudnn.data_type.BFLOAT16,
        intermediate_data_type=cudnn.data_type.FLOAT,
        compute_data_type=cudnn.data_type.FLOAT,
        is_override_shape_enabled=True,
    )
    tq = g.tensor(dim=[b, hq, decl_s_q, d], stride=st(hq, decl_s_q), data_type=cudnn.data_type.BFLOAT16)
    tk, tv = (g.tensor(dim=[b, hk, decl_s_kv, d], stride=st(hk, decl_s_kv), data_type=cudnn.data_type.BFLOAT16) for _ in range(2))
    to, _ = g.sdpa(q=tq, k=tk, v=tv, generate_stats=False, attn_scale=d**-0.5, use_causal_mask_bottom_right=True)
    to.set_output(True).set_dim([b, hq, decl_s_q, d]).set_stride(st(hq, decl_s_q)).set_data_type(cudnn.data_type.BFLOAT16)
    g.validate()
    g.build_operation_graph()
    g.create_execution_plans([cudnn.heur_mode.A, cudnn.heur_mode.FALLBACK])
    g.check_support()
    g.build_plans()
    ov = dict(
        override_uids=[t.get_uid() for t in (tq, tk, tv, to)],
        override_shapes=[[b, hq, s_q, d], [b, hk, s_kv, d], [b, hk, s_kv, d], [b, hq, s_q, d]],
        override_strides=[st(hq, decl_s_q), st(hk, decl_s_kv), st(hk, decl_s_kv), st(hq, decl_s_q)],
    )
    ref = torch.nn.functional.scaled_dot_product_attention(
        q[:, :s_q].transpose(1, 2).float(),
        *(x[:, :s_kv].transpose(1, 2).float().repeat_interleave(hq // hk, dim=1) for x in (k, v)),
        attn_mask=torch.ones(s_q, s_kv, dtype=torch.bool, device="cuda").tril(s_kv - s_q),
    ).transpose(1, 2)
    ws = torch.empty(max(1, g.get_workspace_size(**ov)), device="cuda", dtype=torch.uint8)
    o = torch.full((b, decl_s_q, hq, d), -7.0, device="cuda", dtype=torch.bfloat16)
    g.execute({tq: q, tk: k, tv: v, to: o}, ws, **ov)
    torch.cuda.synchronize()
    torch.testing.assert_close(o[:, :s_q].float(), ref, atol=2e-2, rtol=2e-2)
