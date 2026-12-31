# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The SM90 native D192/V128 forward template, through the direct adapter and the graph.

``SdpaFwdDslSm90`` runs ``sm90/d192x128_f16_multi_q/kernel.py`` for an exact (192, 128) dense declaration it serves
(``config_sm90.pick_flavor``). O and Stats start as NaN, so a row or column the kernel never writes cannot pass.
The graph cases reuse the SM100 suite's (192, 128) runners through the SM90 suite's ``sm100`` fixture and check that
every such graph compiles this template, never the three-warpgroup body's padded D256 storage.
"""

import math
import os

import pytest
import torch

from test_utils import torch_fork_set_rng

from cudnn.frost.tile_dsl.constants import SCHED_LPT, SCHED_LPT_L2, SCHED_NATURAL
from frost_test_utils import _SM, requires_dsl
from test_sdpa_fwd_dsl_sm90 import sm100  # noqa: F401 (the strict SM90 graph-route fixture)
from test_sdpa_fwd_dsl_sm100 import _bhsd, _ref_sdpa_full

pytestmark = [
    pytest.mark.skipif(_SM != 90, reason="needs an SM90 Hopper GPU, have " + ("none" if _SM is None else f"sm_{_SM}")),
    requires_dsl,
]

_DQK, _DV = 192, 128
_SCALE = 1.0 / math.sqrt(_DQK)
_OWNER = "sdpa_fwd_sm90_d192x128_multi_q"
_FILE = "sm90/d192x128_f16_multi_q/kernel.py"
_DTYPES = (torch.float16, torch.bfloat16)


def _inputs(b, h_q, h_kv, s_q, s_kv, dtype):
    return _bhsd(b, h_q, s_q, _DQK, dtype), _bhsd(b, h_kv, s_kv, _DQK, dtype), _bhsd(b, h_kv, s_kv, _DV, dtype)


def _run(q, k, v, *, stats=False, **kw):
    """Plan on the direct adapter (asserting the D192/V128 flavor), execute once over NaN-filled outputs."""
    from cudnn.sdpa.fwd.api_dsl import SdpaFwdDslSm90

    b, h_q, s_q, _ = q.shape
    o = torch.full((b, s_q, h_q, _DV), float("nan"), dtype=q.dtype, device="cuda").transpose(1, 2)
    lse = torch.full((b, h_q, s_q), float("nan"), dtype=torch.float32, device="cuda") if stats else None
    api = SdpaFwdDslSm90(q, k, v, o, sample_lse=lse, **kw)
    assert api.check_support() and api.flavor == (_DQK, _DV), api.flavor
    api.compile()
    assert api.kernel_template == "prefill_d192x128_f16", api.kernel_template
    ws = torch.empty(api.scratch_workspace_bytes(), dtype=torch.uint8, device="cuda") if kw.get("split_kv", 1) > 1 else None
    api.execute(q_tensor=q, k_tensor=k, v_tensor=v, o_tensor=o, lse_tensor=lse, workspace=ws)
    torch.cuda.synchronize()
    return o, lse


def _check(o, lse, q, k, v, *, is_causal=False, bottom_right=False):
    o_ref, lse_ref = _ref_sdpa_full(q, k, v, scale=_SCALE, is_causal=is_causal, bottom_right=bottom_right, return_stats=True)
    assert not torch.isnan(o).any(), "an O element kept its NaN prefill: a row or column was never stored"
    torch.testing.assert_close(o, o_ref, atol=5e-2, rtol=3e-2)
    if lse is not None:
        assert not torch.isnan(lse).any(), "a Stats row kept its NaN prefill"
        torch.testing.assert_close(lse, lse_ref, atol=2e-2, rtol=2e-2)


@pytest.mark.L0
@pytest.mark.parametrize("dtype", _DTYPES, ids=["fp16", "bf16"])
@pytest.mark.parametrize("causal", [False, True], ids=["dense", "causal"])
@torch_fork_set_rng(seed=0)
def test_d192x128_direct_matches_the_reference(dtype, causal):
    """Partial Q and KV tiles (S 1000 / 1111 against the 128 x 96 tile), Stats on."""
    q, k, v = _inputs(1, 4, 4, 1000, 1111 if not causal else 1000, dtype)
    o, lse = _run(q, k, v, stats=True, is_causal=causal, scale_softmax=_SCALE)
    _check(o, lse, q, k, v, is_causal=causal)


@pytest.mark.L0
@pytest.mark.parametrize("h_q, h_kv", [(8, 2), (8, 1)], ids=["gqa4", "mqa"])
@torch_fork_set_rng(seed=1)
def test_d192x128_gqa_is_bitwise_repeated_mha(h_q, h_kv):
    """A GQA plan reads KV head h // ratio: its O equals the MHA plan over the repeated K/V, bit for bit."""
    q, k, v = _inputs(2, h_q, h_kv, 200, 300, torch.bfloat16)
    o, _ = _run(q, k, v, is_causal=False, scale_softmax=_SCALE)
    ratio = h_q // h_kv
    o_mha, _ = _run(q, k.repeat_interleave(ratio, dim=1).contiguous(), v.repeat_interleave(ratio, dim=1).contiguous(), is_causal=False, scale_softmax=_SCALE)
    assert torch.equal(o, o_mha)


@pytest.mark.L0
@pytest.mark.parametrize("sched", [SCHED_NATURAL, SCHED_LPT, SCHED_LPT_L2], ids=["natural", "lpt", "lpt_l2"])
@torch_fork_set_rng(seed=2)
def test_d192x128_schedulers_are_bitwise_equal(sched):
    """The CTA order changes no byte of O or Stats."""
    q, k, v = _inputs(2, 4, 4, 520, 520, torch.bfloat16)
    o_ref, lse_ref = _run(q, k, v, stats=True, is_causal=True, scale_softmax=_SCALE, sched_policy=SCHED_NATURAL)
    o, lse = _run(q, k, v, stats=True, is_causal=True, scale_softmax=_SCALE, sched_policy=sched)
    assert torch.equal(o, o_ref) and torch.equal(lse, lse_ref)


@pytest.mark.L0
@pytest.mark.parametrize("s_q", [65, 129], ids=["one_tile", "one_row_past"])
@torch_fork_set_rng(seed=3)
def test_d192x128_incomplete_q_tile_stays_inside_its_rows(s_q):
    """An incomplete last Q tile runs unpredicated interior KV tiles: its rows past S_q stay row-local and unstored.

    Bottom-right causal over 1000 keys, so the tile crosses several interior KV tiles. O and Stats live inside larger
    NaN buffers; the rows past S_q must keep their NaN.
    """
    from cudnn.sdpa.fwd.api_dsl import SdpaFwdDslSm90

    q, k, v = _inputs(1, 4, 4, s_q, 1000, torch.bfloat16)
    o_buf = torch.full((1, s_q + 128, 4, _DV), float("nan"), dtype=q.dtype, device="cuda")
    lse_buf = torch.full((1, 4, s_q + 128), float("nan"), dtype=torch.float32, device="cuda")
    o, lse = o_buf[:, :s_q].transpose(1, 2), lse_buf[:, :, :s_q]
    api = SdpaFwdDslSm90(q, k, v, o, sample_lse=lse, is_causal=True, causal_bottom_right=True, scale_softmax=_SCALE)
    assert api.check_support() and api.flavor == (_DQK, _DV), api.flavor
    api.compile()
    api.execute(q_tensor=q, k_tensor=k, v_tensor=v, o_tensor=o, lse_tensor=lse)
    torch.cuda.synchronize()
    _check(o, lse, q, k, v, is_causal=True, bottom_right=True)
    assert torch.isnan(o_buf[:, s_q:]).all() and torch.isnan(lse_buf[:, :, s_q:]).all(), "a row past S_q was stored"


@pytest.mark.L0
@pytest.mark.parametrize(
    "split, s_q, s_kv, causal",
    [(2, 200, 1000, True), (3, 1000, 1111, False), (4, 130, 200, True)],
    ids=["causal_br_split2", "dense_split3", "empty_split4"],
)
@pytest.mark.parametrize("stats_log2", [False, True], ids=["ln", "log2"])
@torch_fork_set_rng(seed=4)
def test_d192x128_split_kv_matches_the_reference(split, s_q, s_kv, causal, stats_log2):
    """A KV split stores per-split partials that the shared combine merges: partial Q and KV tiles, a bottom-right
    diagonal crossing the chunks, and a split past the KV-tile count (200 keys are three 96-key tiles, so one of four
    chunks is empty)."""
    q, k, v = _inputs(2, 8, 2, s_q, s_kv, torch.bfloat16)
    o, lse = _run(q, k, v, stats=True, is_causal=causal, causal_bottom_right=causal, scale_softmax=_SCALE, split_kv=split, stats_log2=stats_log2)
    if stats_log2:
        lse = lse / math.log2(math.e)
    _check(o, lse, q, k, v, is_causal=causal, bottom_right=causal)


@pytest.mark.L0
@torch_fork_set_rng(seed=5)
def test_d192x128_split_kv_graph_api_pins_the_split():
    """A SPLIT_KV knob on this engine's graph plan builds and runs the split."""
    import cudnn
    from cudnn.engines import manifest

    engine_id = next(f for f in manifest.MANIFEST if f.name == "frost_sdpa_fwd").offered_ids()[_OWNER]
    b, h_q, h_kv, s_q, s_kv = 1, 16, 2, 128, 2048
    q, k, v = _inputs(b, h_q, h_kv, s_q, s_kv, torch.bfloat16)
    o = torch.full((b, s_q, h_q, _DV), float("nan"), dtype=q.dtype, device="cuda").transpose(1, 2)
    g = cudnn.pygraph(io_data_type=cudnn.data_type.BFLOAT16, intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)
    tq, tk, tv = (g.tensor_like(t) for t in (q, k, v))
    to, _ = g.sdpa(name="sdpa", q=tq, k=tk, v=tv, attn_scale=_SCALE, use_causal_mask_bottom_right=True, generate_stats=False)
    to.set_output(True).set_dim(list(o.shape)).set_stride(list(o.stride()))
    g.validate()
    g.build_operation_graph()
    g.create_execution_plans([cudnn.heur_mode.A])
    index = next(i for i, p in enumerate(g.plans) if p.engine_id == engine_id)
    engine, knobs = g.get_engine_and_knobs_at_index(index)
    g.create_execution_plan(engine, {**knobs, cudnn.knob_type.SPLIT_KV: 2})
    g.build_plan_at_index(g.get_execution_plan_count() - 1)
    workspace = torch.empty(max(g.get_workspace_size(), 1), dtype=torch.uint8, device="cuda")
    g.execute({tq: q, tk: k, tv: v, to: o}, workspace)
    torch.cuda.synchronize()
    _check(o, None, q, k, v, is_causal=True, bottom_right=True)


@pytest.fixture
def graph_d192(sm100, monkeypatch):
    """``sm100`` pinned to this engine, plus a record of every template the case loads, checked when the case ends: this body's file only."""
    from cudnn.sdpa.fwd import api_dsl

    monkeypatch.setattr(sm100, "half_engine_names", lambda arch="sm100": (_OWNER,))

    loaded, load = [], api_dsl._load_kernel_template
    monkeypatch.setattr(api_dsl, "_load_kernel_template", lambda filename, *a, **kw: loaded.append(filename) or load(filename, *a, **kw))
    yield sm100
    assert loaded and set(loaded) == {_FILE}, f"a (192, 128) graph loaded {loaded}, not only {_FILE}"


@pytest.mark.L0
@pytest.mark.parametrize("dtype", _DTYPES, ids=["fp16", "bf16"])
@pytest.mark.parametrize("causal", [False, True], ids=["dense", "causal"])
@torch_fork_set_rng(seed=0)
def test_d192x128_graph_api(graph_d192, dtype, causal):
    """The SM100 suite's MLA smoke case, repinned to the SM90 row."""
    graph_d192.test_dsl_sm100_d192_d128(dtype, causal)


@pytest.mark.L0
@torch_fork_set_rng(seed=0)
def test_d192x128_graph_names_its_template(graph_d192, monkeypatch):
    """The executor names its template and keeps its module."""
    graphs, pin = [], graph_d192._select_engine
    monkeypatch.setattr(graph_d192, "_select_engine", lambda graph, name, **kw: graphs.append(graph) or pin(graph, name, **kw))
    q, k, v = _inputs(2, 4, 4, 96, 96, torch.float16)
    o = graph_d192._run_dsl_graph(q, k, v, scale=_SCALE, dtype=torch.float16, sdpa_kwargs=dict(use_causal_mask=True))
    torch.testing.assert_close(o, _ref_sdpa_full(q, k, v, scale=_SCALE, is_causal=True), atol=5e-2, rtol=3e-2)
    (graph,) = graphs
    executor = graph._compiled_plans[graph._plan_index]._compiled
    assert executor.kernel_template == "prefill_d192x128_f16", executor.kernel_template
    assert executor.kernel_module.__file__.endswith(os.path.join("sm90", "d192x128_f16_multi_q", "kernel.py")), executor.kernel_module.__file__


@pytest.mark.L0
@pytest.mark.parametrize("stats_log2", [False, True], ids=["ln", "log2"])
@torch_fork_set_rng(seed=59)
def test_d192x128_graph_strided_stats(graph_d192, stats_log2):
    graph_d192._check_dsl_sm100_strided_stats(_DQK, _DV, stats_use_log2=stats_log2)


@pytest.mark.L0
@pytest.mark.parametrize("dtype", _DTYPES, ids=["fp16", "bf16"])
@torch_fork_set_rng(seed=3)
def test_d192x128_graph_padded_bottom_right(graph_d192, dtype):
    """A rectangular padded GQA graph, bottom-right causal: each request's diagonal sits at its own (Q, KV) corner,
    95 / 96 / 97 live keys straddle the 96-key tile, a Q length ends inside the 128-row tile, and NaN fills the unread
    Q/K/V rows."""
    q_lens, kv_lens = [256, 95, 129], [385, 97, 193]
    q, k, v = _inputs(3, 8, 2, 256, 385, dtype)
    for batch, (q_len, kv_len) in enumerate(zip(q_lens, kv_lens)):
        q[batch, :, q_len:] = float("nan")
        k[batch, :, kv_len:] = float("nan")
        v[batch, :, kv_len:] = float("nan")
    seq_len_q = torch.tensor(q_lens, dtype=torch.int32, device="cuda").view(3, 1, 1, 1)
    seq_len_kv = torch.tensor(kv_lens, dtype=torch.int32, device="cuda").view(3, 1, 1, 1)
    o = graph_d192._run_dsl_graph(
        q, k, v, scale=_SCALE, dtype=dtype, sdpa_kwargs=dict(use_causal_mask_bottom_right=True), seq_len_q=seq_len_q, seq_len_kv=seq_len_kv
    )
    o_ref = _ref_sdpa_full(
        q.nan_to_num(),
        k.nan_to_num(),
        v.nan_to_num(),
        scale=_SCALE,
        is_causal=True,
        bottom_right=True,
        seq_q_lens=seq_len_q.flatten(),
        seq_kv_lens=seq_len_kv.flatten(),
    )
    for batch, q_len in enumerate(q_lens):
        torch.testing.assert_close(o[batch, :, :q_len], o_ref[batch, :, :q_len], atol=5e-2, rtol=3e-2)


@pytest.mark.L0
def test_d192x128_keeps_its_overlapped_loop_when_d128_turns_overlap_off(monkeypatch):
    """The D192/V128 template has only the overlapped loop; D128's overlap switch must not reach its record."""
    from cudnn.sdpa.fwd import api_dsl

    monkeypatch.setattr(api_dsl, "D128_INTRA_WG_OVERLAP", False)
    q, k, v = _inputs(1, 2, 2, 128, 128, torch.bfloat16)
    o = torch.empty(1, 128, 2, _DV, dtype=q.dtype, device="cuda").transpose(1, 2)
    api = api_dsl.SdpaFwdDslSm90(q, k, v, o, scale_softmax=_SCALE)
    assert api.check_support() and api.flavor == (_DQK, _DV) and api.params.intra_wg_overlap


def _d192_facts(**over):
    import cudnn
    from cudnn.sdpa.graph_analyzer import SdpaGraphFacts

    values = dict(b=2, h_q=8, h_kv=2, s_q=512, s_kv=512, d_qk=_DQK, d_v=_DV, dtype=cudnn.data_type.BFLOAT16, device_cc=(9, 0))
    values.update(over)
    return SdpaGraphFacts(**values)


@pytest.mark.L0
@pytest.mark.parametrize(
    "extra",
    [
        dict(thd=True),
        dict(has_paged_kv=True, page_size=64),
        dict(window_left=64),
        dict(has_sink=True),
        dict(right_band_widening=True),
        dict(has_dropout=True),
        dict(has_bias=True),
        dict(d_qk=_DQK + 8),
    ],
    ids=["thd", "paged", "window", "sink", "band", "dropout", "bias", "d200"],
)
def test_d192x128_engine_declines_what_it_does_not_serve(extra):
    """The dedicated engine admits the dense (192, 128) graph and declines every feature its body does not implement, so those
    graphs keep their previous plan; a PackGQA knob declines too, and a dense KV split is admitted."""
    from cudnn.sdpa.fwd import engines

    caps = next(spec.capabilities for spec in engines.ENGINE_SPECS if spec.name == _OWNER)
    assert engines.mismatch(caps, _d192_facts()) is None
    assert engines.mismatch(caps, _d192_facts(**extra)) is not None
    assert engines.mismatch(caps, _d192_facts(), engines.SdpaFwdKnobs(pack_gqa=True)) is not None
    assert engines.mismatch(caps, _d192_facts(), engines.SdpaFwdKnobs(split_kv=2)) is None


@pytest.mark.L0
@pytest.mark.parametrize("dtype", _DTYPES, ids=["fp16", "bf16"])
@pytest.mark.parametrize("causal", [False, True], ids=["dense", "causal"])
@pytest.mark.parametrize("runtime", [False, True], ids=["static", "runtime"])
@torch_fork_set_rng(seed=11)
def test_d192x128_graph_api_offers_and_serves_the_engine(dtype, causal, runtime):
    """Through the public graph API alone (no pinned family, no monkeypatch), a dense (192, 128) graph's ranked plans include
    this engine, and selecting that plan runs it and matches the reference. A runtime (pass-by-value) attn_scale writes the
    static plan's bytes; a runtime value <= 0 is refused at execute."""
    o = _graph_api_o(dtype, causal, runtime)
    if runtime:
        assert torch.equal(o.view(torch.uint8), _graph_api_o(dtype, causal, False).view(torch.uint8)), "runtime scale differs from the static plan"


def _graph_api_o(dtype, causal, runtime):
    import cudnn
    from cudnn.engines import manifest

    engine_id = next(f for f in manifest.MANIFEST if f.name == "frost_sdpa_fwd").offered_ids()[_OWNER]
    io = {torch.float16: cudnn.data_type.HALF, torch.bfloat16: cudnn.data_type.BFLOAT16}[dtype]
    b, h_q, h_kv, s = 2, 8, 2, 640
    torch.manual_seed(11)  # the static and runtime plans of one case see the same inputs
    q, k, v = _inputs(b, h_q, h_kv, s, s, dtype)
    o = torch.full((b, s, h_q, _DV), float("nan"), dtype=dtype, device="cuda").transpose(1, 2)

    g = cudnn.pygraph(io_data_type=io, intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)
    tq, tk, tv = (g.tensor_like(t) for t in (q, k, v))
    pack = {tq: q, tk: k, tv: v}
    scale = _SCALE
    if runtime:
        scale = g.tensor(name="attn_scale", dim=(1, 1, 1, 1), stride=(1, 1, 1, 1), data_type=cudnn.data_type.FLOAT, is_pass_by_value=True)
        pack[scale] = torch.full((1, 1, 1, 1), _SCALE, dtype=torch.float32)
    to, _ = g.sdpa(name="sdpa", q=tq, k=tk, v=tv, attn_scale=scale, use_causal_mask=causal, generate_stats=False)
    to.set_output(True).set_dim(list(o.shape)).set_stride(list(o.stride()))
    pack[to] = o
    g.validate()
    g.build_operation_graph()
    g.create_execution_plans([cudnn.heur_mode.A])
    names = [g.get_plan_name_at_index(i) for i in range(len(g.plans))]
    index = next((i for i, p in enumerate(g.plans) if p.engine_id == engine_id), None)
    assert index is not None, f"engine {engine_id} ({_OWNER}) is not among the ranked plans {names}"
    assert names[index].startswith(_OWNER), names[index]
    g.select_plan(index)
    g.check_support()
    g.build_plans()
    workspace = torch.empty(max(g.get_workspace_size(), 1), dtype=torch.uint8, device="cuda")
    g.execute(pack, workspace)
    torch.cuda.synchronize()
    _check(o, None, q, k, v, is_causal=causal)
    if runtime:
        for bad in (-_SCALE, 0.0):
            pack[scale] = torch.full((1, 1, 1, 1), bad, dtype=torch.float32)
            with pytest.raises(ValueError, match="attn_scale"):
                g.execute(pack, workspace)
    return o
