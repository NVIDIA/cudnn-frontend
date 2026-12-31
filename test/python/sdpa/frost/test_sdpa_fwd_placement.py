# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SDPA-forward proposal contracts, independent of performance-policy rankings.

Synthetic recommendations and placement verdicts exercise the hook's marker,
ordering and override behavior. Performance measurements belong in offline
validation; tuning a real workload's ranking must not change these contracts.
"""

from unittest.mock import Mock

import itertools
import re
from dataclasses import replace
from types import SimpleNamespace

import pytest

import cudnn
from cudnn.engines import manifest
from cudnn.engines.base import PlanConfig
from cudnn.engines.heuristics import BACKEND, is_backend_block
from cudnn.sdpa.fwd import heuristics, placement
from cudnn.sdpa.graph_analyzer import SdpaGraphFacts

pytestmark = pytest.mark.host_only(100)

_FAMILY = next(f for f in manifest.MANIFEST if f.name == "frost_sdpa_fwd")
_SM100 = "sdpa_fwd_prefill_sm100"
_SM120 = "sdpa_fwd_prefill_sm120"
_OFFERED = {name: _FAMILY.engine_id + slot.slot for name, slot in _FAMILY.slots.items()}


def _facts(**over):
    base = dict(
        b=1,
        h_q=8,
        h_kv=1,
        s_q=1,
        s_kv=8192,
        d_qk=128,
        d_v=128,
        dtype=cudnn.data_type.BFLOAT16,
        causal=True,
        bottom_right=True,
        device_cc=(10, 0),
        device_sm_count=148,
    )
    base.update(over)
    return SdpaGraphFacts(**base)


@pytest.fixture(autouse=True)
def _no_opt_in_flag(monkeypatch):
    """Override the suite's autouse opt-in so each test controls the flag."""
    monkeypatch.delenv("CUDNN_FRONTEND_ENABLE_FROST_ENGINES", raising=False)


@pytest.fixture
def recommendations(monkeypatch):
    # Opaque knobs deliberately carry no real performance-policy assumptions.
    plans = [PlanConfig(_OFFERED[_SM100], object()), PlanConfig(_OFFERED[_SM100], object())]
    recommend = Mock(return_value=plans)
    monkeypatch.setattr(heuristics, "recommend", recommend)
    return plans, recommend


@pytest.mark.L0
def test_known_default_and_opt_in_rows_are_offered(monkeypatch):
    default_rows = {
        _SM100,
        _SM120,
        "sdpa_fwd_prefill_sm107",
        "sdpa_fwd_sm90_d64_one_wg",
        "sdpa_fwd_sm90_f16_three_wg",
        "sdpa_fwd_sm90_d128_multi_q",
        "sdpa_fwd_sm90_d192x128_multi_q",
        "sdpa_fwd_prefill_sm100_fp8",
        "sdpa_fwd_prefill_sm107_fp8",
        "sdpa_fwd_prefill_sm107_mxfp8",
        "sdpa_fwd_prefill_sm80",
        "sdpa_fwd_prefill_sm120_fp8",
        "sdpa_fwd_prefill_sm120_mxfp8",
        "sdpa_fwd_sm100_d256_mxfp8_single_q",
        "sdpa_fwd_sm100_d128_mxfp8_multi_q",
        "sdpa_fwd_sm100_d192_mxfp8_multi_q",
        "sdpa_fwd_sm100_d512_mxfp8_slice_recompute",
        "sdpa_fwd_sm100_d512_mxfp8_retained_p",
    }
    opt_in_rows = {"sdpa_fwd_prefill_sm100_mxfp8"}
    offered = _FAMILY.offered_ids()
    assert default_rows <= offered.keys()
    assert opt_in_rows.isdisjoint(offered)
    monkeypatch.setenv("CUDNN_FRONTEND_ENABLE_FROST_ENGINES", "1")
    assert default_rows | opt_in_rows <= _FAMILY.offered_ids().keys()


@pytest.mark.L0
def test_trail_only_rows_rank_behind_the_backend():
    """A default row with no measured lead shard serves only graphs the backend declines (a correctness fallback)."""
    from cudnn.sdpa.fwd.engines import ENGINE_SPECS

    assert placement.TRAIL_ONLY_ROWS <= _FAMILY.offered_ids().keys()
    for spec in ENGINE_SPECS:
        if spec.name in placement.TRAIL_ONLY_ROWS:
            assert placement.place(spec, _facts(device_cc=(8, 0))) == placement.TRAIL, spec.name
    from cudnn.engines.heuristics import LAST_RESORT, _assemble

    # Across modes: a backend that offers only FALLBACK entries still precedes a last-resort row (review on #1962).
    frost = PlanConfig(_OFFERED[_SM100], object())
    proposals = lambda kind: [BACKEND, LAST_RESORT, frost]
    backend_fb = [PlanConfig(7, "fb", mode=cudnn.heur_mode.FALLBACK)]
    final = _assemble([cudnn.heur_mode.A, cudnn.heur_mode.FALLBACK], proposals, backend_fb)
    assert [p.engine_id for p in final] == [7, frost.engine_id]
    assert [p.engine_id for p in _assemble([cudnn.heur_mode.A, cudnn.heur_mode.FALLBACK], proposals, [])] == [frost.engine_id]
    assert [p.engine_id for p in _assemble([cudnn.heur_mode.OPENSOURCE], proposals, backend_fb)] == [frost.engine_id]


_SM100_MXFP8_OWNERS = (
    "sdpa_fwd_sm100_d256_mxfp8_single_q",
    "sdpa_fwd_sm100_d128_mxfp8_multi_q",
    "sdpa_fwd_sm100_d192_mxfp8_multi_q",
    "sdpa_fwd_sm100_d512_mxfp8_slice_recompute",
    "sdpa_fwd_sm100_d512_mxfp8_retained_p",
)


@pytest.mark.L0
@pytest.mark.parametrize("flag", [None, "0"])
@pytest.mark.parametrize("cc", [(10, 0), (10, 3)])
def test_sm100_mxfp8_owners_trail_the_backend_by_default(monkeypatch, flag, cc):
    """The SM100 MXFP8 explicit owners (default since 2026-11-16) and their opt-in row rank after the backend's block and the
    LAST_RESORT marker with the flag unset or 0; the flag puts them first."""
    from cudnn.engines.heuristics import LAST_RESORT, is_last_resort
    from cudnn.sdpa.fwd.engines import ENGINE_SPECS

    if flag is not None:
        monkeypatch.setenv("CUDNN_FRONTEND_ENABLE_FROST_ENGINES", flag)
    specs = {s.name: s for s in ENGINE_SPECS}
    facts = _facts(s_q=2048, s_kv=2048, h_kv=8, dtype=cudnn.data_type.FP8_E4M3, is_mxfp8=True, device_cc=cc)
    tag = lambda p: "backend" if is_backend_block(p) else "last_resort" if is_last_resort(p) else "frost"  # noqa: E731
    for name in _SM100_MXFP8_OWNERS:
        assert name in _FAMILY.offered_ids() and placement.place(specs[name], facts) == placement.TRAIL, name
        ours = [PlanConfig(_OFFERED[name], None)]
        monkeypatch.setattr(heuristics, "recommend", lambda kind, facts, offered, ours=ours: list(ours))
        assert [tag(p) for p in heuristics.propose("A", facts, _OFFERED)] == ["backend", "last_resort", "frost"], name
    assert placement.place(specs["sdpa_fwd_prefill_sm100_mxfp8"], facts) == placement.TRAIL
    monkeypatch.setenv("CUDNN_FRONTEND_ENABLE_FROST_ENGINES", "1")
    assert [tag(p) for p in heuristics.propose("A", facts, _OFFERED)] == ["frost", "backend"]
    assert LAST_RESORT not in heuristics.propose("A", facts, _OFFERED)


@pytest.mark.L0
@pytest.mark.parametrize("entry", [None, "always", "never"])
def test_a_trail_only_row_leads_where_a_generated_entry_says_so(monkeypatch, entry):
    """SM80 plans go after the last-resort marker unless a placement_table entry leads the graph; then they lead the backend."""
    from cudnn.engines.heuristics import LAST_RESORT
    from cudnn.sdpa import placement_table
    from cudnn.sdpa.fwd.engines import ENGINE_SPECS

    name = "sdpa_fwd_prefill_sm80"
    spec = next(s for s in ENGINE_SPECS if s.name == name)
    facts = _facts(s_q=2048, s_kv=2048, h_q=32, h_kv=8, device_cc=(8, 0), device_sm_count=108)
    table = {} if entry is None else {placement_table.class_key(name, facts): placement_table.Entry(entry, None, "synthetic")}
    monkeypatch.setattr(placement_table, "TABLE", table)
    ours = [PlanConfig(_OFFERED[name], object())]
    monkeypatch.setattr(heuristics, "recommend", Mock(return_value=ours))
    plans = heuristics.propose("A", facts, {name: _OFFERED[name]})
    assert plans == (ours + [BACKEND] if entry == "always" else [BACKEND, LAST_RESORT] + ours)
    assert placement.place(spec, facts) == (placement.LEAD if entry == "always" else placement.TRAIL)


@pytest.mark.L0
@pytest.mark.parametrize("cc", [(10, 0), (10, 3)])
@pytest.mark.parametrize("dims", [(64, 64), (128, 128), (192, 128), (256, 256), (512, 512)], ids=lambda d: f"d{d[0]}x{d[1]}")
def test_dense_override_graphs_put_every_frost_plan_ahead_of_the_backend(monkeypatch, cc, dims):
    """A ranking hold (placement._sm100_dense_override_hold): on these parts every FROST plan of a dense causal
    override-enabled half graph, the trail-only rows included, ranks ahead of the backend's block, whatever a table entry or
    hand rule says of the shape."""
    from cudnn.sdpa import placement_table
    from cudnn.sdpa.fwd.engines import ENGINE_SPECS

    facts = _facts(b=1, h_q=16, h_kv=16, s_q=65536, s_kv=65536, d_qk=dims[0], d_v=dims[1], device_cc=cc, shape_overrides=True, causal=True)
    for spec in ENGINE_SPECS:
        assert placement.place(spec, facts) == placement.LEAD, spec.name
    monkeypatch.setattr(placement_table, "lookup", Mock(return_value=False))
    ours = [PlanConfig(_OFFERED[_SM100], object()), PlanConfig(_OFFERED["sdpa_fwd_prefill_sm80_later_parts"], object())]
    monkeypatch.setattr(heuristics, "recommend", Mock(return_value=ours))
    assert heuristics.propose("A", facts, _OFFERED) == ours + [BACKEND]
    for outside in (dict(shape_overrides=False), dict(device_cc=(9, 0)), dict(thd=True), dict(has_paged_kv=True, page_size=16), dict(causal=False)):
        assert not placement._sm100_dense_override_hold(replace(facts, **outside)), outside


@pytest.mark.L0
@pytest.mark.parametrize("kind", ["A", "FALLBACK"])
@pytest.mark.parametrize("verdict", [placement.LEAD, placement.TRAIL])
def test_propose_preserves_recommendations_and_places_one_marker(monkeypatch, recommendations, kind, verdict):
    ours, recommend = recommendations
    original = tuple(ours)
    facts, offered = _facts(), {_SM100: _OFFERED[_SM100]}
    monkeypatch.setattr(placement, "place", Mock(return_value=verdict))
    plans = heuristics.propose(kind, facts, offered)
    expected = ours + [BACKEND] if verdict == placement.LEAD else [BACKEND] + ours
    assert plans == expected
    assert sum(is_backend_block(plan) for plan in plans) == 1
    assert tuple(ours) == original, "propose must not mutate recommend's list"
    recommend.assert_called_once_with(kind, facts, offered)


@pytest.mark.L0
@pytest.mark.parametrize("kind", ["A", "FALLBACK"])
def test_propose_opt_in_overrides_placement(monkeypatch, recommendations, kind):
    ours, _ = recommendations
    monkeypatch.setattr(placement, "place", Mock(return_value=placement.TRAIL))
    monkeypatch.setenv("CUDNN_FRONTEND_ENABLE_FROST_ENGINES", "1")
    assert heuristics.propose(kind, _facts(), {_SM100: _OFFERED[_SM100]}) == ours + [BACKEND]


@pytest.mark.L0
@pytest.mark.parametrize("opt_in", ["0", "1"])
def test_propose_keeps_an_empty_recommendation_empty(monkeypatch, opt_in):
    monkeypatch.setattr(heuristics, "recommend", Mock(return_value=[]))
    monkeypatch.setattr(placement, "place", Mock(return_value=placement.LEAD))
    monkeypatch.setenv("CUDNN_FRONTEND_ENABLE_FROST_ENGINES", opt_in)
    assert heuristics.propose("A", _facts(), {_SM100: _OFFERED[_SM100]}) == []


@pytest.mark.L0
def test_propose_is_empty_when_nothing_is_eligible():
    assert heuristics.propose("A", _facts(device_cc=(9, 0), device_sm_count=132), {_SM100: _OFFERED[_SM100]}) == []
    assert heuristics.propose("A", _facts(), {}) == []


@pytest.mark.L0
def test_marker_never_reaches_a_ranked_list():
    from cudnn.engines.heuristics import _assemble

    backend = [PlanConfig(-1, None), PlanConfig(7, {"k": 1}, cpp_index=0, mode=cudnn.heur_mode.A)]
    for hook in (lambda kind: [BACKEND, PlanConfig(20511, "x")], lambda kind: [PlanConfig(20511, "x"), BACKEND], lambda kind: [BACKEND]):
        for modes in ([cudnn.heur_mode.A], [cudnn.heur_mode.OPENSOURCE], [cudnn.heur_mode.A, cudnn.heur_mode.FALLBACK]):
            assert not any(is_backend_block(p) for p in _assemble(modes, hook, backend))


@pytest.mark.L0
@pytest.mark.parametrize("d,s_q", [(512, 64), (512, 256)])
@pytest.mark.parametrize("min_kv", [512, 4096])
def test_short_query_placement_respects_configured_domain(monkeypatch, d, s_q, min_kv):
    """Exercise the d512 prefill domain guard without pinning a measured threshold or winner."""
    from cudnn.sdpa.fwd.engines import ENGINE_SPECS

    monkeypatch.setattr(placement, "SHORT_QUERY_MIN_KV_TOKENS", min_kv, raising=False)
    spec = next(spec for spec in ENGINE_SPECS if spec.name == _SM100)
    assert placement.place(spec, _facts(d_qk=d, d_v=d, s_q=s_q, s_kv=min_kv - 1)) == placement.TRAIL


@pytest.mark.L0
@pytest.mark.parametrize(
    "outside",
    [
        None,
        {"has_paged_kv": False},
        {"wants_stats": True},
        {"dtype": cudnn.data_type.FP8_E4M3},
        {"d_qk": 192},
        {"s_q": 63},
        {"s_kv": 257},
        {"b": 3},
        {"device_cc": (10, 3)},
        {"page_size": 16},
        {"h_q": 8},
        {"bottom_right": False},
        {"window_left": 128},
    ],
)
def test_paged_prefill_placement_stays_inside_configured_domain(monkeypatch, outside):
    """Synthetic shard bounds check isolation, not measured workload winners: the generated table is emptied so only the
    hand-written shard decides."""
    from cudnn.sdpa import placement_table
    from cudnn.sdpa.fwd.engines import ENGINE_SPECS

    monkeypatch.setattr(placement_table, "TABLE", {})

    monkeypatch.setattr(placement, "PAGED_D256_PREFILL_HEADS", frozenset({(6, 2)}), raising=False)
    monkeypatch.setattr(placement, "PAGED_D256_PREFILL_PAGE_SIZES", frozenset({32}), raising=False)
    monkeypatch.setattr(placement, "PAGED_D256_PREFILL_MIN_Q", 64, raising=False)
    monkeypatch.setattr(placement, "PAGED_D256_PREFILL_MAX_KV", 256, raising=False)
    monkeypatch.setattr(placement, "PAGED_D256_PREFILL_MAX_BATCH", 2, raising=False)
    spec = next(spec for spec in ENGINE_SPECS if spec.name == _SM100)
    values = dict(h_q=6, h_kv=2, s_q=128, s_kv=256, d_qk=256, d_v=256, has_paged_kv=True, thd=True, page_size=32)
    values.update(outside or {})
    assert placement.place(spec, _facts(**values)) == (placement.TRAIL if outside else placement.LEAD)


@pytest.mark.L0
@pytest.mark.parametrize("row,cc", [(_SM100, (10, 0)), ("sdpa_fwd_prefill_sm107", (10, 7))])
@pytest.mark.parametrize(
    "outside",
    [
        None,
        {"has_paged_kv": True},
        {"mixed_qkv_ragged": True},
        {"dtype": cudnn.data_type.HALF},
        {"d_qk": 256, "d_v": 256},
        {"s_q": 63, "s_kv": 63},
        {"s_kv": 512},
        {"h_q": 12},
        {"window_left": 128},
        {"has_sink": True},
        {"device_cc": (12, 0)},
        {"b": 3},
    ],
)
def test_d512_thd_prefill_placement_stays_inside_configured_domain(monkeypatch, row, cc, outside):
    """Synthetic d512 THD prefill bounds check isolation, not measured winners: the generated table is emptied so only the
    hand-written rule decides, and the box is moved off its measured values."""
    from cudnn.sdpa import placement_table
    from cudnn.sdpa.fwd.engines import ENGINE_SPECS

    monkeypatch.setattr(placement_table, "TABLE", {})
    monkeypatch.setattr(placement, "D512_THD_PREFILL_MAX_BATCH", {cc: 2}, raising=False)
    monkeypatch.setattr(placement, "D512_THD_PREFILL_MIN_S_Q", 64, raising=False)
    monkeypatch.setattr(placement, "D512_THD_PREFILL_MAX_GROUP", 2, raising=False)
    spec = next(spec for spec in ENGINE_SPECS if spec.name == row)
    values = dict(b=2, h_q=4, h_kv=2, s_q=64, s_kv=64, d_qk=512, d_v=512, thd=True, padded=True, causal=False, bottom_right=False, device_cc=cc)
    values.update(outside or {})
    assert placement.place(spec, _facts(**values)) == (placement.TRAIL if outside else placement.LEAD)


@pytest.mark.L0
@pytest.mark.parametrize("dtype", [cudnn.data_type.HALF, cudnn.data_type.BFLOAT16])
@pytest.mark.parametrize(
    "chooser,decision",
    [
        ("_prefer_paged_d256_lpt", True),
        ("paged_d256_prefix_launch", object()),
        ("nonpaged_thd_split_choice", (3, True)),
        ("paged_thd_split_choice", (3, False)),
    ],
)
def test_sm107_placement_consumes_qualified_choices(monkeypatch, dtype, chooser, decision):
    """A qualified chooser result reaches public placement; no workload winner is fixed."""
    from cudnn.sdpa.fwd.engines import ENGINE_SPECS

    spec = next(spec for spec in ENGINE_SPECS if spec.name == "sdpa_fwd_prefill_sm107")
    for name, empty in (
        ("_prefer_paged_d256_lpt", False),
        ("paged_d256_prefix_launch", None),
        ("nonpaged_thd_split_choice", (1, False)),
        ("paged_thd_split_choice", (1, False)),
    ):
        monkeypatch.setattr(heuristics, name, lambda *args, value=empty: value)
    monkeypatch.setattr(heuristics, chooser, lambda *args: decision)
    facts = _facts(device_cc=(10, 7), dtype=dtype)
    assert placement.place(spec, facts) == placement.LEAD
    # An architecture-specific choice cannot promote this row on another GPU.
    assert placement.place(spec, _facts(device_cc=(10, 0), dtype=dtype)) == placement.TRAIL


@pytest.mark.L0
@pytest.mark.parametrize(
    "outside",
    [
        None,
        dict(device_cc=(10, 0)),
        dict(thd=True, padded=True),
        dict(has_paged_kv=True, page_size=16, padded=True),
        dict(attn_scale_prefolded=True),
        dict(has_sink=False, causal=False, bottom_right=False, s_q=1),  # sink-free s_q 2-16 leads by the dense decode-shaped arm
        dict(window_left=128),
        dict(right_band_widening=True, right_bound=8),
        dict(s_q=17, b=64),  # past the band; b=64 keeps it off the one-decode-tile-wave prefill arm
        dict(b=1),
        dict(s_kv=512),
        dict(s_kv=65536),
        dict(shape_overrides=True),
        dict(h_q=8, h_kv=8),  # MHA: not in the measured family
        dict(h_q=16, h_kv=8),  # GQA2: not measured
        dict(h_q=96, h_kv=8),  # 12 does not divide the tile (runs unpacked): not measured
        dict(h_q=64, h_kv=2),  # GQA32: not measured
        dict(h_q=36, h_kv=8),  # a partial group
        dict(d_qk=256, d_v=256),  # the d256 flavor has no shared dense leg
        dict(causal=False, bottom_right=False, s_q=4),  # plain (mask-free) multi-token: not measured
    ],
    ids=[
        "inside",
        "sm100",
        "thd",
        "paged",
        "prefolded",
        "no_sink",
        "swa",
        "right_band",
        "s_q_17",
        "b1",
        "kv512",
        "kv64k",
        "overrides",
        "mha",
        "g2",
        "g12",
        "g32",
        "partial_group",
        "d256",
        "nomask_q4",
    ],
)
def test_sm107_sink_decode_shard_stays_inside_its_configured_domain(monkeypatch, outside):
    """The measured dense d128 sink decode / verify shard LEADs exactly inside its configured band (issue #1472): the
    constants are monkeypatched, so the contract under test is the shard's SHAPE -- the shared dense d128 half leg
    (engines.rubin_dense_d128_shared_leg), a sink, bottom-right verify rows or plain decode, a measured GQA group,
    units and cache inside the band -- never the measured numbers (those live in the module docstring)."""
    from cudnn.sdpa.fwd.engines import ENGINE_SPECS

    monkeypatch.setattr(placement, "SM107_SINK_DECODE_MAX_S_Q", 16)
    monkeypatch.setattr(placement, "SM107_SINK_DECODE_GROUPS", (4, 8, 16))
    monkeypatch.setattr(placement, "SM107_SINK_DECODE_MIN_UNITS", 16)
    monkeypatch.setattr(placement, "SM107_SINK_DECODE_KV_TOKENS", (1024, 16384))
    spec = next(spec for spec in ENGINE_SPECS if spec.name == "sdpa_fwd_prefill_sm107")
    values = dict(
        b=4,
        h_q=32,
        h_kv=8,
        s_q=8,
        s_kv=2048,
        d_qk=128,
        d_v=128,
        dtype=cudnn.data_type.BFLOAT16,
        causal=True,
        bottom_right=True,
        has_sink=True,
        device_cc=(10, 7),
        device_sm_count=216,
    )
    values.update(outside or {})
    assert placement.place(spec, _facts(**values)) == (placement.TRAIL if outside else placement.LEAD)
    if outside is None:
        # The plain-decode arm of the same band (s_q == 1 without a mask), the 256-row packed head (16 rows x GQA16: the
        # packed cga2 prefill body rather than the decode tile), f16, the d64 and d96 envelopes, the 64-unit / 16k-cache
        # corner, and the 32-unit bound at G = 4 with other head counts (16/4 b8, 4/1 b32) -- every one a measured cell
        # (the module docstring's band and its review-fix corner pass).
        assert placement.place(spec, _facts(**dict(values, causal=False, bottom_right=False, s_q=1))) == placement.LEAD
        assert placement.place(spec, _facts(**dict(values, s_q=16, h_q=64, h_kv=4))) == placement.LEAD
        assert placement.place(spec, _facts(**dict(values, dtype=cudnn.data_type.HALF))) == placement.LEAD
        # The d64 envelope selects the row's native 64-wide prefill tile, not the shared decode tile; study
        # sm107_d64_sink_prefill_20261112 measured it (verify rows 0.04-0.11 of the backend) and leads it.
        assert placement.place(spec, _facts(**dict(values, d_qk=64, d_v=64))) == placement.LEAD
        assert placement.place(spec, _facts(**dict(values, d_qk=96, d_v=96))) == placement.LEAD
        assert placement.place(spec, _facts(**dict(values, b=8, s_kv=16384))) == placement.LEAD
        assert placement.place(spec, _facts(**dict(values, b=8, h_q=16, h_kv=4, s_q=4))) == placement.LEAD
        assert placement.place(spec, _facts(**dict(values, b=32, h_q=4, h_kv=1, s_q=4, s_kv=1024))) == placement.LEAD


@pytest.mark.L0
@pytest.mark.parametrize(
    "over",
    [
        dict(),
        dict(s_q=1),
        dict(s_q=1, has_sink=True),
        dict(d_qk=512, d_v=512),
        dict(d_qk=256, d_v=256, wants_stats=True, causal=False),
        dict(d_qk=192, d_v=128, dtype=cudnn.data_type.FP8_E5M2),
    ],
)
def test_sm107_mxfp8_placement_leads_on_exact_cc107_only(over):
    """The cc 10.7 MXFP8 row leads the backend on exact cc 10.7 for every graph it admits and trails on any other
    device (its arch range reaches cc 11.9; only cc 10.7 is qualified).  A contract, not a workload winner."""
    from cudnn.sdpa.fwd.engines import ENGINE_SPECS

    spec = next(s for s in ENGINE_SPECS if s.name == "sdpa_fwd_prefill_sm107_mxfp8")
    quant = dict(b=2, h_q=8, h_kv=2, s_q=4096, s_kv=4096, dtype=cudnn.data_type.FP8_E4M3, dtype_o=cudnn.data_type.BFLOAT16, is_mxfp8=True)
    quant.update(over)
    assert placement.place(spec, _facts(device_cc=(10, 7), device_sm_count=216, **quant)) == placement.LEAD
    for cc in ((10, 0), (10, 3), (10, 8), (11, 0)):
        assert placement.place(spec, _facts(device_cc=cc, **quant)) == placement.TRAIL, cc


@pytest.mark.L0
@pytest.mark.parametrize("kind", ["A", "FALLBACK"])
def test_propose_ranks_the_rubin_mxfp8_row_first_without_the_flag(monkeypatch, kind):
    """The arm is wired into place(): with recommend mocked, propose puts the row ahead of the backend block on
    cc 10.7 and behind it elsewhere, with the flag deleted."""
    name = "sdpa_fwd_prefill_sm107_mxfp8"
    plans = [PlanConfig(_OFFERED[name], object())]
    monkeypatch.setattr(heuristics, "recommend", Mock(return_value=plans))
    quant = dict(dtype=cudnn.data_type.FP8_E4M3, dtype_o=cudnn.data_type.BFLOAT16, is_mxfp8=True, s_q=4096)
    assert heuristics.propose(kind, _facts(device_cc=(10, 7), **quant), {name: _OFFERED[name]}) == plans + [BACKEND]
    assert heuristics.propose(kind, _facts(device_cc=(10, 0), **quant), {name: _OFFERED[name]}) == [BACKEND] + plans


_SM107_FP8_DENSE = dict(b=1, h_q=16, h_kv=2, s_q=4096, s_kv=4096, d_qk=256, d_v=256, causal=True, bottom_right=True)
_SM107_FP8_QUANT = dict(dtype=cudnn.data_type.FP8_E4M3, dtype_o=cudnn.data_type.BFLOAT16, is_fp8=True, device_sm_count=216)


@pytest.mark.L0
@pytest.mark.parametrize(
    "over",
    [
        dict(d_qk=128, d_v=128),
        dict(d_qk=192, d_v=128),
        dict(dtype=cudnn.data_type.FP8_E5M2),
        dict(thd=True),
        dict(has_paged_kv=True),
        dict(padded=True),
        dict(window_left=127),
        dict(right_band_widening=True, right_bound=16),
        dict(has_sink=True),
        dict(o_block_scale=32),
        dict(has_epilogue_gate=True),
    ],
)
def test_sm107_fp8_placement_trails_outside_the_measured_domain(over):
    """d128 / d192 and every graph feature the A/B did not cover keep the backend first."""
    from cudnn.sdpa.fwd.engines import ENGINE_SPECS

    spec = next(s for s in ENGINE_SPECS if s.name == "sdpa_fwd_prefill_sm107_fp8")
    values = {**_SM107_FP8_DENSE, **_SM107_FP8_QUANT, **over}
    assert placement.place(spec, _facts(device_cc=(10, 7), **values)) == placement.TRAIL


@pytest.mark.L0
def test_sm107_fp8_d64_sink_decode_placement_structure():
    """cc 10.7 FP8 d64 decode with a sink: s_q 2-4 leads; s_q == 1 leads from the module's KV-unit floor, and below it over a
    whole cache its plan splits; a short window leads only for a power-of-two group from the same floor; a longer window, paging,
    or no sink keeps the backend. Bounds come from the module, so this pins the gate's structure, not a measured boundary."""
    from cudnn.sdpa.fwd.engines import ENGINE_SPECS

    spec = next(s for s in ENGINE_SPECS if s.name == "sdpa_fwd_prefill_sm107_fp8")
    units = placement.SM107_FP8_D64_SINK_DECODE_MIN_UNITS
    base = {**_SM107_FP8_QUANT, "d_qk": 64, "d_v": 64, "h_q": 64, "h_kv": 8, "s_kv": 131072, "has_sink": True, "device_cc": (10, 7)}
    mtp = {**base, "b": 1, "s_q": 4, "causal": True, "bottom_right": True}
    q1 = {**base, "s_q": 1, "causal": False, "bottom_right": False}
    assert placement.place(spec, _facts(**mtp)) == placement.LEAD
    assert placement.place(spec, _facts(**{**q1, "b": units // 8})) == placement.LEAD
    assert placement.place(spec, _facts(**{**q1, "b": units // 8 - 1})) == placement.LEAD  # the whole cache splits
    # an unaligned dense KV tail keeps the unsplit plan (heuristics._synth_kv_padding)
    assert placement.place(spec, _facts(**{**q1, "b": units // 8 - 1, "s_kv": 131071})) == placement.TRAIL
    for over in (dict(window_left=127), dict(has_paged_kv=True), dict(has_sink=False), dict(device_cc=(10, 0))):
        assert placement.place(spec, _facts(**{**mtp, **over})) == placement.TRAIL, over
    window = placement.SM107_FP8_D64_SINK_MAX_WINDOW
    for shape in (mtp, q1):
        swa = {**shape, "b": units // 8, "window_left": window}
        assert placement.place(spec, _facts(**swa)) == placement.LEAD
        assert placement.place(spec, _facts(**{**swa, "b": units // 8 - 1})) == placement.TRAIL
        assert placement.place(spec, _facts(**{**swa, "h_q": 48})) == placement.TRAIL  # group 6 does not pack whole
        assert placement.place(spec, _facts(**{**swa, "b": 128, "window_left": window + 1})) == placement.TRAIL


@pytest.mark.L0
def test_sm107_fp8_d128_chunk_placement_structure():
    """The d128 chunk arm reads every bound from the module, so this pins the gate's structure, not a measured boundary."""
    from cudnn.sdpa.fwd.engines import ENGINE_SPECS

    spec = next(s for s in ENGINE_SPECS if s.name == "sdpa_fwd_prefill_sm107_fp8")
    long_kv, max_q = placement.SM107_FP8_D128_LONG_KV, placement.SM107_FP8_D128_CAUSAL_MAX_S_Q
    chunk = {**_SM107_FP8_DENSE, **_SM107_FP8_QUANT, "d_qk": 128, "d_v": 128, "b": 1, "h_q": 64, "h_kv": 8, "s_q": max_q, "s_kv": long_kv}
    place = lambda **over: placement.place(spec, _facts(device_cc=(10, 7), **{**chunk, **over}))
    assert place() == placement.LEAD
    assert place(s_q=max_q + 1) == placement.TRAIL
    assert place(s_kv=long_kv - 128) == placement.TRAIL  # below the long cache and under the KV-per-Q ratio
    ratio_q = placement.SM107_FP8_D128_MIN_KV // placement.SM107_FP8_D128_KV_PER_Q
    assert place(s_q=ratio_q, s_kv=placement.SM107_FP8_D128_MIN_KV) == placement.LEAD
    assert place(s_q=ratio_q, s_kv=placement.SM107_FP8_D128_MIN_KV - 128) == placement.TRAIL
    assert place(s_q=long_kv, s_kv=long_kv) == placement.TRAIL  # square
    assert place(h_q=48, h_kv=8) == placement.TRAIL  # GQA group 6 cannot pack
    assert place(bottom_right=False) == placement.TRAIL  # top-left causal chunks were not measured
    free = {"causal": False, "bottom_right": False, "s_q": placement.SM107_FP8_D128_MASKFREE_MAX_S_Q}
    assert place(**free) == placement.LEAD
    assert place(**{**free, "s_kv": long_kv + 1}) == placement.TRAIL  # off the KV tile: the mask-free graph cannot split
    assert place(**{**free, "s_q": placement.SM107_FP8_D128_MASKFREE_MAX_S_Q + 1}) == placement.TRAIL
    # MHA: one 2-SM cluster wave of units, causal only, within one 512-row Q tile
    mha = {"h_q": 108, "h_kv": 108, "s_q": placement.SM107_FP8_D128_MHA_MAX_S_Q}
    assert place(**mha) == placement.LEAD
    assert place(**{**mha, "b": 2}) == placement.TRAIL
    assert place(**{**mha, "device_sm_count": None}) == placement.TRAIL
    assert place(**{**mha, "s_q": placement.SM107_FP8_D128_MHA_MAX_S_Q + 1}) == placement.TRAIL
    assert place(**{**mha, **free}) == placement.TRAIL


_FP8_PAGED_DECODE = dict(b=8, h_q=32, h_kv=8, s_q=4, s_kv=16384, causal=True, bottom_right=True, has_paged_kv=True, padded=True, page_size=16)


@pytest.mark.L0
def test_sm107_fp8_paged_decode_placement_structure():
    """cc 10.7 per-tensor FP8 decode / MTP over E4M3 page pools: a packed d128 group of 2 leads at any batch, a sink takes the d64 /
    d128 verdict of the same graph without it, and every other graph feature the A/B did not cover keeps the backend first. This pins
    the gate's structure, not a measured boundary."""
    from cudnn.sdpa.fwd.engines import ENGINE_SPECS

    spec = next(s for s in ENGINE_SPECS if s.name == "sdpa_fwd_prefill_sm107_fp8")
    base = dict(_FP8_PAGED_DECODE, d_qk=128, d_v=128, device_cc=(10, 7))

    def place(**over):
        return placement.place(spec, _facts(**{**base, **_SM107_FP8_QUANT, "dtype_o": cudnn.data_type.FP8_E4M3, **over}))

    assert [place(b=b, h_q=16) for b in (1, 64, 1024)] == [placement.LEAD] * 3
    for over in (dict(padded=False), dict(thd=True, max_total_seq_len_q=256), dict(causal=False, bottom_right=False)):
        assert place(b=1, **over) == placement.TRAIL, over
    for graph in (dict(b=1), dict(b=1024, h_q=16), dict(b=1, d_qk=64, d_v=64, window_left=128), dict(b=1, h_q=40)):
        assert place(**graph, has_sink=True) == place(**graph), graph
    assert place(b=1, d_qk=256, d_v=256, h_q=40, has_sink=True) == placement.TRAIL
    assert place(b=1, s_q=placement.DECODE_SHAPED_MAX_S_Q + 1) == placement.TRAIL


@pytest.mark.L0
def test_sm107_fp8_paged_d128_q1_placement_structure():
    """cc 10.7 per-tensor FP8 paged d128 single-row decode: a packed group up to the module's bound leads at any cache length, unit
    count and window; MHA and wider groups keep the backend; a sink takes the verdict of the same graph without it. This pins the
    gate's structure, not a measured boundary."""
    from cudnn.sdpa.fwd.engines import ENGINE_SPECS

    spec = next(s for s in ENGINE_SPECS if s.name == "sdpa_fwd_prefill_sm107_fp8")
    sms = 208
    base = dict(_FP8_PAGED_DECODE, **_SM107_FP8_QUANT, d_qk=128, d_v=128, device_cc=(10, 7), s_q=1, causal=False, bottom_right=False)
    hi = placement.SM107_FP8_PAGED_D128_MAX_GROUP

    def place(units, s_kv, group=hi, **over):
        graph = {**base, "device_sm_count": sms, "b": units, "h_kv": 1, "h_q": group, "s_kv": s_kv}
        return placement.place(spec, _facts(**{**graph, **over}))

    L, T = placement.LEAD, placement.TRAIL
    for group in (2, 5, hi):
        for units, s_kv in ((1, 1024), (sms - 1, 1024), (sms, 4096), (4 * sms, 65536)):
            assert place(units, s_kv, group=group) == L, (group, units, s_kv)
            assert place(units, s_kv, group=group, window_left=511) == L, (group, units, s_kv)
    assert [place(sms - 1, 4096, group=g) for g in (1, 2 * hi)] == [T, T]
    for units, s_kv in ((sms - 1, 1024), (1, 65536)):
        assert place(units, s_kv, has_sink=True) == place(units, s_kv), (units, s_kv)


@pytest.mark.L0
@pytest.mark.parametrize("name,cc", [("sdpa_fwd_prefill_sm100_fp8", (10, 0)), ("sdpa_fwd_prefill_sm100_fp8", (10, 3)), ("sdpa_fwd_prefill_sm107_fp8", (10, 7))])
def test_fp8_decode_half_o_takes_the_e4m3_o_verdict(name, cc):
    """SM10x per-tensor FP8 decode / MTP: a BF16 or FP16 O (what FlashInfer and vLLM bind) takes the verdict of the same graph
    with E4M3 O, and some of those graphs lead."""
    import itertools

    from cudnn.sdpa.fwd.engines import ENGINE_SPECS

    spec = next(s for s in ENGINE_SPECS if s.name == name)
    sms = 216 if cc == (10, 7) else 148
    heads = [(64, 64, True, None), (64, 64, True, 128), (64, 64, False, 128), (128, 128, False, None), (128, 128, False, 128), (256, 256, False, None)]
    if cc != (10, 7):
        # cc 10.7 keeps its own E4M3-O rule for dense D192 x 128 (study sm107_fp8_d192_decode_20261118)
        heads += [(192, 128, False, None), (512, 512, False, None)]
    layouts = {"paged": dict(has_paged_kv=True, page_size=16), "dense": dict(padded=False), "dense_padded": dict(padded=True)}
    verdicts = {}
    for (d_qk, d_v, sink, window), layout in itertools.product(heads, layouts):
        for s_q, b in itertools.product((1, 2, 4, 8, 16), (1, 4, 64)):
            graph = {**_FP8_PAGED_DECODE, **_SM107_FP8_QUANT, "device_cc": cc, "device_sm_count": sms, "d_qk": d_qk, "d_v": d_v, "has_sink": sink}
            graph.update({"s_q": s_q, "b": b, "window_left": window, "has_paged_kv": False, "page_size": 0, **layouts[layout]})
            e4m3 = placement.place(spec, _facts(**{**graph, "dtype_o": cudnn.data_type.FP8_E4M3}))
            half = [placement.place(spec, _facts(**{**graph, "dtype_o": o})) for o in (cudnn.data_type.BFLOAT16, cudnn.data_type.HALF)]
            if cc != (10, 7) and (d_qk, sink, layout, s_q) == (128, False, "paged", 1):
                # cc 10.0 / 10.3 paged d128 s_q == 1 keeps a bound per O dtype, with or without a window
                assert half[0] == half[1], graph
            else:
                assert half == [e4m3, e4m3], graph
            verdicts.setdefault((d_qk, layout), []).append(e4m3)
    assert placement.LEAD in verdicts[(128, "paged")]
    if cc != (10, 7):
        assert placement.LEAD in verdicts[(192, "dense")], "the dense unpadded D192 x 128 gap class must be exercised"


@pytest.mark.L0
@pytest.mark.parametrize("cc", [(10, 0), (10, 3), (10, 7)])
def test_sm100_fp8_windowed_d64_sink_decode_leads_at_any_batch(cc):
    """The SM100 per-tensor FP8 row leads a windowed d64 sink decode / MTP graph at any batch: every S_q on cc 10.0 / 10.3,
    one query row elsewhere; the full cache below the KV-unit floor keeps the backend unsplit."""
    from cudnn.sdpa.fwd.engines import ENGINE_SPECS

    spec = next(s for s in ENGINE_SPECS if s.name == "sdpa_fwd_prefill_sm100_fp8")
    base = {**_FP8_PAGED_DECODE, **_SM107_FP8_QUANT, "device_cc": cc, "device_sm_count": 148, "d_qk": 64, "d_v": 64, "has_sink": True}
    for b, h_kv in ((1, 2), (3, 8), (1, 8)):
        assert b * h_kv < placement.SM100_FP8_SINK_DECODE_MIN_KV_UNITS
        graph = {**base, "b": b, "h_q": 8 * h_kv, "h_kv": h_kv, "window_left": 255}
        assert placement.place(spec, _facts(**{**graph, "s_q": 1, "causal": False, "bottom_right": False})) == placement.LEAD
        for s_q in (2, 4, 16):
            expected = placement.LEAD if cc != (10, 7) else placement.TRAIL
            assert placement.place(spec, _facts(**{**graph, "s_q": s_q})) == expected, (b, h_kv, s_q)


@pytest.mark.L0
@pytest.mark.parametrize("cc", [(10, 0), (10, 3)])
def test_sm100_fp8_paged_d128_q1_unit_cap_per_o_dtype(cc):
    """cc 10.0 / 10.3 paged d128 decode at s_q == 1 over a long cache: a packed graph at its O dtype's KV-unit cap leads and one more
    request past it keeps the backend; an FP16 O takes the BF16 verdict. A row without a cap is covered below."""
    from cudnn.sdpa.fwd.engines import ENGINE_SPECS

    spec = next(s for s in ENGINE_SPECS if s.name == "sdpa_fwd_prefill_sm100_fp8")
    h_kv = 8
    for o, half in ((cudnn.data_type.FP8_E4M3, False), (cudnn.data_type.BFLOAT16, True)):
        max_units = placement.SM100_FP8_PAGED_D128_Q1[(cc, o.name)]
        if max_units is None:
            continue
        b = max_units // h_kv
        graph = {**_FP8_PAGED_DECODE, **_SM107_FP8_QUANT, "device_cc": cc, "device_sm_count": 148, "s_q": 1, "h_kv": h_kv, "s_kv": 65536}
        for b_, want in ((b, placement.LEAD), (b + 1, placement.TRAIL)):
            dtypes = (o, cudnn.data_type.HALF) if half else (o,)
            for dtype_o in dtypes:
                assert placement.place(spec, _facts(**{**graph, "b": b_, "dtype_o": dtype_o})) == want, (cc, dtype_o, b_)


@pytest.mark.L0
def test_sm100_fp8_paged_d128_q1_half_o_has_no_unit_cap():
    """A cc 10.0 / 10.3 half-O graph at s_q == 1 leads at any unit count for every packed group; an FP8 O keeps its cap."""
    from cudnn.sdpa.fwd.engines import ENGINE_SPECS

    spec = next(s for s in ENGINE_SPECS if s.name == "sdpa_fwd_prefill_sm100_fp8")
    graph = {**_FP8_PAGED_DECODE, **_SM107_FP8_QUANT, "device_cc": (10, 0), "device_sm_count": 148, "s_q": 1, "h_kv": 4, "s_kv": 4096}
    past = {**graph, "b": 1024}
    for cc in ((10, 0), (10, 3)):
        for dtype_o in (cudnn.data_type.BFLOAT16, cudnn.data_type.HALF):
            for h_q in (8, 32, 64):
                assert placement.place(spec, _facts(**{**past, "h_q": h_q, "dtype_o": dtype_o, "device_cc": cc})) == placement.LEAD
    fp8_cap = placement.SM100_FP8_PAGED_D128_Q1[((10, 0), "FP8_E4M3")]
    assert placement.place(spec, _facts(**{**graph, "b": fp8_cap // 4 + 1, "h_q": 64, "dtype_o": cudnn.data_type.FP8_E4M3})) == placement.TRAIL


@pytest.mark.L0
@pytest.mark.parametrize("kind", ["A", "FALLBACK"])
def test_propose_ranks_the_rubin_fp8_row_first_without_the_flag(monkeypatch, kind):
    """The arm is wired into place(): with recommend mocked and the flag deleted, propose puts the row ahead of the backend
    block on cc 10.7 at d256 and behind it at d128."""
    name = "sdpa_fwd_prefill_sm107_fp8"
    plans = [PlanConfig(_OFFERED[name], object())]
    monkeypatch.setattr(heuristics, "recommend", Mock(return_value=plans))
    values = {**_SM107_FP8_DENSE, **_SM107_FP8_QUANT}
    offered = {name: _OFFERED[name]}
    assert heuristics.propose(kind, _facts(device_cc=(10, 7), **values), offered) == plans + [BACKEND]
    assert heuristics.propose(kind, _facts(device_cc=(10, 7), **{**values, "d_qk": 128, "d_v": 128}), offered) == [BACKEND] + plans


_SM120_FP8 = "sdpa_fwd_prefill_sm120_fp8"
_SM120_FP8_DENSE = dict(b=1, h_q=32, h_kv=8, s_q=4096, s_kv=4096, d_qk=128, d_v=128, causal=True, bottom_right=False)
_SM120_FP8_QUANT = dict(dtype=cudnn.data_type.FP8_E4M3, dtype_o=cudnn.data_type.BFLOAT16, is_fp8=True, device_cc=(12, 0), device_sm_count=188)


def _place_sm120(name, **over):
    from cudnn.sdpa.fwd.engines import ENGINE_SPECS

    spec = next(s for s in ENGINE_SPECS if s.name == name)
    return placement.place(spec, _facts(**{**_SM120_FP8_DENSE, **_SM120_FP8_QUANT, **over}))


@pytest.mark.L0
def test_sm120_paged_sq1_mla_group_gate_structure():
    """Single-row paged MLA over K/V of Q's dtype leads from its own group bound; paged D512 and FP8 K/V keep the D512 bound."""
    mla, wide = placement.SM120_PAGED_SQ1_MLA_MIN_GROUP, placement.SM120_PAGED_SQ1_D512_MIN_GROUP
    assert mla < wide
    graph = dict(b=8, h_kv=1, s_q=1, s_kv=16384, has_paged_kv=True, page_size=64, device_cc=(12, 0), device_sm_count=188)
    half = dict(d_qk=576, d_v=512, kv_dtype=cudnn.data_type.BFLOAT16)

    def place(**over):
        from cudnn.sdpa.fwd.engines import ENGINE_SPECS

        spec = next(s for s in ENGINE_SPECS if s.name == _SM120)
        return placement.place(spec, _facts(**{**graph, **over}))

    assert place(h_q=mla, **half) == placement.LEAD
    assert place(h_q=mla // 2, **half) == placement.TRAIL
    assert place(h_q=mla, d_qk=512, d_v=512, kv_dtype=cudnn.data_type.BFLOAT16) == placement.TRAIL
    assert place(h_q=wide, d_qk=512, d_v=512, kv_dtype=cudnn.data_type.BFLOAT16) == placement.LEAD
    assert place(h_q=mla, d_qk=576, d_v=512, kv_dtype=None) == placement.TRAIL
    for fp8 in (cudnn.data_type.FP8_E4M3, cudnn.data_type.FP8_E5M2):
        assert place(h_q=mla, d_qk=576, d_v=512, kv_dtype=fp8) == placement.TRAIL, fp8
        assert place(h_q=wide, d_qk=576, d_v=512, kv_dtype=fp8) == placement.LEAD, fp8


@pytest.mark.L0
def test_sm120_fp8_short_cache_d128_band_structure():
    """The band reads its bounds from the module, so this pins the gate's structure, not a measured boundary."""
    short, maskfree = placement.SM120_FP8_SHORT_KV, placement.SM120_FP8_MASKFREE_SHORT_KV
    assert _place_sm120(_SM120_FP8, s_q=short, s_kv=short) == placement.TRAIL
    assert _place_sm120(_SM120_FP8, s_q=short + 1, s_kv=short + 1) == placement.LEAD
    assert _place_sm120(_SM120_FP8, s_q=maskfree, s_kv=maskfree, causal=False) == placement.TRAIL
    assert _place_sm120(_SM120_FP8, s_q=maskfree + 1, s_kv=maskfree + 1, causal=False) == placement.LEAD
    assert _place_sm120(_SM120_FP8, d_qk=96, d_v=96, s_q=short, s_kv=short) == placement.TRAIL
    assert _place_sm120(_SM120_FP8, d_qk=64, d_v=64, s_q=short, s_kv=short) == placement.LEAD
    decode = placement.DECODE_SHAPED_MAX_S_Q
    assert _place_sm120(_SM120_FP8, s_q=decode, s_kv=short, bottom_right=True) == placement.LEAD
    assert _place_sm120(_SM120_FP8, s_q=decode + 1, s_kv=short, bottom_right=True) == placement.TRAIL


@pytest.mark.L0
@pytest.mark.parametrize(
    "over",
    [
        dict(thd=True),
        dict(padded=True),
        dict(right_band_widening=True, right_bound=16),
        dict(has_sink=True),
        dict(has_sink=True, s_q=8, s_kv=4096, bottom_right=True, window_left=511),
        dict(has_sink=True, d_qk=64, d_v=64, s_q=512, s_kv=4096, bottom_right=False),
        dict(has_sink=True, d_qk=64, d_v=64, s_q=8, s_kv=4096, causal=False, bottom_right=False),
        dict(has_sink=True, d_qk=96, d_v=96, s_q=1, s_kv=4096, causal=False),
        dict(has_sink=True, d_qk=64, d_v=64, s_q=1, s_kv=8192, causal=True, bottom_right=False),
        dict(has_sink=True, s_q=1, s_kv=8192, causal=True, bottom_right=False),
        dict(o_block_scale=16),
        dict(has_epilogue_gate=True),
        dict(dtype=cudnn.data_type.FP8_E5M2),
    ],
)
def test_sm120_fp8_placement_trails_outside_the_measured_domain(over):
    """Every graph feature the benchmark did not cover keeps the backend first."""
    assert _place_sm120(_SM120_FP8, **over) == placement.TRAIL


@pytest.mark.L0
def test_sm120_fp8_sink_band_structure():
    """The d128 decode band reads DECODE_SHAPED_MAX_S_Q, so this pins the gate's structure, not a measured boundary."""
    decode = placement.DECODE_SHAPED_MAX_S_Q
    sink = dict(has_sink=True, s_kv=8192, bottom_right=True)
    assert _place_sm120(_SM120_FP8, s_q=decode, **sink) == placement.LEAD
    assert _place_sm120(_SM120_FP8, s_q=decode + 1, **sink) == placement.TRAIL
    assert _place_sm120(_SM120_FP8, d_qk=64, d_v=64, s_q=decode + 1, **sink) == placement.LEAD
    assert _place_sm120(_SM120_FP8, has_sink=True, padded=True, d_qk=64, d_v=64, s_q=1, causal=False) == placement.TRAIL
    short, mtp = placement.SM120_FP8_SINK_SHORT_WINDOW, placement.SM120_FP8_SINK_SHORT_WINDOW_MAX_S_Q
    d64 = dict(sink, d_qk=64, d_v=64)
    assert _place_sm120(_SM120_FP8, s_q=mtp + 1, window_left=short - 1, **d64) == placement.TRAIL
    assert _place_sm120(_SM120_FP8, s_q=mtp, window_left=short - 1, **d64) == placement.LEAD
    assert _place_sm120(_SM120_FP8, s_q=mtp + 1, window_left=short, **d64) == placement.LEAD


@pytest.mark.L0
def test_sm120_fp8_paged_decode_placement_structure():
    """cc 12.0 per-tensor FP8 decode / MTP over E4M3 page pools with a dense Q leads at every group; a sink, a THD Q or a
    query past the decode-shaped rows keeps the backend first."""
    paged = dict(_FP8_PAGED_DECODE, dtype_o=cudnn.data_type.FP8_E4M3)
    for h_q in (8, 16, 32, 40, 64):
        assert _place_sm120(_SM120_FP8, **{**paged, "h_q": h_q}) == placement.LEAD, h_q
    for over in (dict(has_sink=True), dict(thd=True), dict(s_q=placement.DECODE_SHAPED_MAX_S_Q + 1)):
        assert _place_sm120(_SM120_FP8, **{**paged, **over}) == placement.TRAIL, over


@pytest.mark.L0
def test_sm120_fp8_paged_thd_placement_structure():
    """cc 12.0 per-tensor FP8 THD queries over E4M3 page pools lead under the bottom-right diagonal at every measured head dim;
    every mask, feature or dtype the ledger did not cover keeps the backend first."""
    thd = dict(b=8, h_q=32, h_kv=8, s_q=1024, s_kv=2048, causal=True, bottom_right=True, has_paged_kv=True, thd=True, page_size=16)
    thd["dtype_o"] = cudnn.data_type.FP8_E4M3
    for d in placement.SM120_FP8_PAGED_THD_HEAD_DIMS:
        for h_q, h_kv in ((32, 8), (32, 32), (64, 8)):
            assert _place_sm120(_SM120_FP8, **{**thd, "d_qk": d, "d_v": d, "h_q": h_q, "h_kv": h_kv}) == placement.LEAD, (d, h_q)
    for over in (
        dict(causal=False, bottom_right=False),
        dict(bottom_right=False),
        dict(window_left=511),
        dict(has_sink=True),
        dict(right_band_widening=True, right_bound=16),
        dict(d_qk=192, d_v=128),
        dict(d_qk=96, d_v=96),
        dict(dtype_o=cudnn.data_type.BFLOAT16),
        dict(dtype=cudnn.data_type.FP8_E5M2),
        dict(has_epilogue_gate=True),
        dict(has_paged_kv=False),
        dict(s_q=placement.SM120_FP8_PAGED_THD_MIN_S_Q - 1),
        dict(s_kv=placement.SM120_FP8_PAGED_THD_MIN_KV - 1),
        dict(page_size=128),
    ):
        assert _place_sm120(_SM120_FP8, **{**thd, **over}) == placement.TRAIL, over


@pytest.mark.L0
@pytest.mark.parametrize("over", [dict(), dict(d_qk=64, d_v=64, s_q=512, s_kv=512, causal=False), dict(s_q=1, causal=False), dict(device_cc=(12, 1))])
def test_sm120_mxfp8_placement_leads_everywhere(over):
    """The backend has no MXFP8 SDPA on cc 12.x, so the row leads every graph it admits."""
    assert _place_sm120("sdpa_fwd_prefill_sm120_mxfp8", **{"is_fp8": False, "is_mxfp8": True, **over}) == placement.LEAD


@pytest.mark.L0
def test_sm120_paged_thd_half_placement_properties():
    """SM120 THD queries over paged K/V on the half general tile. Decode rows lead only packed, unmasked and within the small-launch
    bound, and a bigger batch never turns their trail into a lead; short queries lead only unmasked, and at D128
    only packed or as a launch small enough to split KV; a bigger batch never turns their trail into a lead; a smaller GPU never
    turns a trail into a lead; and a backend engine measured fast never makes FROST lead where a slower one trails."""
    from cudnn.sdpa.fwd.engines import ENGINE_SPECS

    spec = next(s for s in ENGINE_SPECS if s.name == _SM120)
    fast = next(iter(placement.SM120_PAGED_THD_FAST_BACKEND_ENGINES))
    short = placement.SM120_PAGED_THD_SHORT_Q
    paged = dict(thd=True, has_paged_kv=True, page_size=16, device_cc=(12, 0), dtype=cudnn.data_type.BFLOAT16)
    lengths = (1, 2, 4, 16, 128, 129, 256, 512, 2048, 8192)
    batches = (1, 2, 8, 32)

    def at(engine, sms=188, **over):
        facts = _facts(**{**paged, **over, "device_sm_count": sms, "backend_lead_engine": engine})
        return placement.place(spec, facts) == placement.LEAD

    for (h_q, h_kv), s_kv, d, window, sink in itertools.product(((8, 1), (32, 4), (64, 8)), (8192, 131072), (64, 128), (None, 127), (False, True)):
        for engine, q in itertools.product((None, 8, fast), lengths):
            row = [at(engine, s_q=q, b=b, h_q=h_q, h_kv=h_kv, s_kv=s_kv, d_qk=d, d_v=d, window_left=window, has_sink=sink) for b in batches]
            where = f"h{h_q}/{h_kv} kv{s_kv} d{d} window {window} sink {sink} q{q} behind {engine}"
            if q == 1:
                for b, lead in zip(batches, row):
                    small = b * h_kv <= placement.SM120_PAGED_THD_SQ1_MAX_UNITS.get(d, 0)
                    assert not lead or (h_q > h_kv and window is None and not sink and small), f"{where} b{b}: a decode row leads"
                assert row == sorted(row, reverse=True), f"{where}: a bigger batch turns a decode trail into a lead"
            if q <= short:
                packed_d128 = q <= placement.SM120_PAGED_THD_PACK_WIDE_MAX_SQ and h_q // h_kv >= placement.SM120_PAGED_THD_PACK_WIDE_MIN_GROUP
                assert not any(row) or (window is None and not sink), f"{where}: a masked short query leads"
                for b, lead in zip(batches, row):
                    split = b * h_q * -(-q // placement.SM120_PAGED_THD_Q_TILE) < placement.SM120_PAGED_THD_SPLIT_MAX_UNITS
                    assert not lead or d <= placement.SM120_PAGED_THD_NARROW_HEAD or packed_d128 or split, f"{where} b{b}: leads"
                if q > placement.SM120_PAGED_THD_PACK_MAX_SQ:
                    assert row == sorted(row, reverse=True), f"{where}: a bigger batch turns a trail into a lead"
            for b, lead in zip(batches, row):
                cell = dict(s_q=q, b=b, h_q=h_q, h_kv=h_kv, s_kv=s_kv, d_qk=d, d_v=d, window_left=window, has_sink=sink)
                assert not lead or at(engine, sms=376, **cell), f"{where} b{b}: a bigger GPU trails"
                if engine == fast:
                    assert not lead or at(8, **cell), f"{where} b{b}: a fast backend lead engine hands FROST the lead"


@pytest.mark.L0
def test_sm120_paged_thd_packed_placement_properties():
    """SM120 short GQA THD queries over paged K/V that lead on the packed general tile: only plain D64 / D128 graphs. A launch too
    small to fill the GPU splits KV and leads; a filled D128 launch leads only at the shorter queries and larger groups, and once
    a filled launch leads, a bigger batch, a longer cache or a bigger GPU keeps it leading; MHA leads no filled D128 cell."""
    from cudnn.sdpa.fwd.engines import ENGINE_SPECS

    spec = next(s for s in ENGINE_SPECS if s.name == _SM120)
    paged = dict(thd=True, has_paged_kv=True, page_size=16, device_cc=(12, 0), dtype=cudnn.data_type.BFLOAT16)
    batches = (1, 2, 4, 8, 16, 32, 64)

    def lead(sms=188, **over):
        return placement.place(spec, _facts(**{**paged, **over, "device_sm_count": sms})) == placement.LEAD

    for (h_q, h_kv), d, q, s_kv in itertools.product(((16, 8), (32, 8), (64, 4), (64, 16), (128, 8)), (64, 128), (2, 16, 32, 48, 64), (512, 65536)):
        group = h_q // h_kv
        for window, sink in ((None, False), (127, False), (None, True)):
            row = [lead(s_q=q, b=b, h_q=h_q, h_kv=h_kv, s_kv=s_kv, d_qk=d, d_v=d, window_left=window, has_sink=sink) for b in batches]
            where = f"h{h_q}/{h_kv} d{d} q{q} kv{s_kv} window {window} sink {sink}"
            if window is not None or sink:
                assert not any(row), f"{where}: a masked short query leads"
                continue
            units = [b * h_kv * -(-q * group // placement.SM120_PAGED_THD_Q_TILE) for b in batches]
            filled = [led for led, u in zip(row, units) if u >= placement.SM120_PAGED_THD_SPLIT_MAX_UNITS]
            if d == 128:
                wide = q <= placement.SM120_PAGED_THD_PACK_WIDE_MAX_SQ and group >= placement.SM120_PAGED_THD_PACK_WIDE_MIN_GROUP
                assert not any(filled) or wide, f"{where}: D128 leads a filled launch outside the packed band"
            assert filled == sorted(filled), f"{where}: a bigger batch turns a filled packed lead into a trail"
            if d == 64 or s_kv >= placement.SM120_PAGED_THD_SPLIT_WIDE_MIN_KV:
                assert all(led for led, u in zip(row, units) if u < placement.SM120_PAGED_THD_SPLIT_MAX_UNITS), f"{where}: a split launch trails"
            for b, led in zip(batches, row):
                cell = dict(s_q=q, b=b, h_q=h_q, h_kv=h_kv, s_kv=s_kv, d_qk=d, d_v=d)
                assert not led or lead(sms=376, **cell), f"{where} b{b}: a bigger GPU trails"
                if led and s_kv == 512:
                    assert lead(**{**cell, "s_kv": 65536}), f"{where} b{b}: a longer cache trails"
    for (h_q, h_kv), q, b in itertools.product(((129, 1), (192, 1), (512, 2)), (2, 16, 32), batches):
        assert not lead(s_q=q, b=b, h_q=h_q, h_kv=h_kv, s_kv=2048, d_qk=128, d_v=128), f"h{h_q}/{h_kv} q{q} b{b}: leads with no packed plan"
    big = dict(s_q=16, b=64, h_kv=8, s_kv=4096)
    assert not lead(h_q=8, d_qk=128, d_v=128, **big), "MHA leads a packed D128 cell"
    assert lead(h_q=32, d_qk=128, d_v=128, **big) and lead(h_q=64, d_qk=64, d_v=64, **big), "no packed lead at all"
    # Below SM120_PAGED_THD_SHORT_MIN_KV keys no KV split leads, so a lead here could only come from the decode-tile rule.
    mtp = dict(s_q=2, b=2, h_q=64, h_kv=8, s_kv=placement.SM120_PAGED_THD_SHORT_MIN_KV // 2, d_qk=128, d_v=128, causal=True, bottom_right=True)
    assert not lead(**mtp), "a THD multi-token D128 graph leads on the decode-tile rule (the decode tile is dense-only)"
    short_cache = dict(s_q=16, b=1, h_q=16, h_kv=8, d_qk=64, d_v=64)
    assert lead(s_kv=placement.SM120_PAGED_THD_SHORT_MIN_KV, **short_cache) and not lead(s_kv=placement.SM120_PAGED_THD_SHORT_MIN_KV - 1, **short_cache)
    # Padded (per-sequence) Stats have no THD split, so a launch that leads only on the split stays with the backend.
    for split_only in (dict(s_q=16, b=1, h_q=16, h_kv=8), dict(s_q=8, b=8, h_q=1, h_kv=1)):  # packed GQA, unpacked MHA
        split_only.update(s_kv=4096, d_qk=128, d_v=128)
        assert lead(**split_only) and not lead(stats_t=SimpleNamespace(ragged_offset=None), **split_only), f"{split_only}: padded Stats lead"
        assert lead(stats_t=SimpleNamespace(ragged_offset=object()), **split_only), f"{split_only}: ragged Stats lose the split lead"


@pytest.mark.L0
def test_sm100_paged_d192x128_short_prefill_trails_only_a_fast_backend_engine(monkeypatch):
    """B200 paged d192 x 128 GQA context at the shortest query length its entries lead from: behind a backend engine in
    SM100_PAGED_D192X128_FAST_BACKEND_ENGINES, on a backend that runs it, the d192 body trails once its 128-row query tiles
    overflow one wave, and leads below it. Behind any other engine, on an older backend, on B300, or at a longer query, the
    table decides as before; a bigger launch never turns a trail back into a lead."""
    from cudnn.sdpa.fwd.engines import ENGINE_SPECS

    since = placement.SM100_PAGED_D192X128_FAST_BACKEND_SINCE
    version = [since]
    monkeypatch.setattr(placement.cudnn, "backend_version", lambda: version[0])

    spec = next(s for s in ENGINE_SPECS if s.name == _SM100)
    fast = next(iter(placement.SM100_PAGED_D192X128_FAST_BACKEND_ENGINES))
    q = placement.SM100_PAGED_D192X128_FAST_BACKEND_MAX_S_Q
    paged = dict(has_paged_kv=True, page_size=16, thd=True, padded=True, d_qk=192, d_v=128, h_kv=8, s_kv=16384)

    def lead(engine=fast, cc=(10, 0), s_q=q, **over):
        facts = _facts(**{**paged, "device_cc": cc, "s_q": s_q, "backend_lead_engine": engine, **over})
        return placement.place(spec, facts) == placement.LEAD

    heads = (16, 32, 64, 96, 128, 256, 512)
    row = [lead(h_q=h) for h in heads]
    assert row == sorted(row, reverse=True), "a bigger launch turns a trail back into a lead"
    assert row[0] and not row[-1]
    for h in heads:
        assert lead(h_q=h, engine=fast + 1) and lead(h_q=h, engine=None), f"{h} heads: trails behind an engine the gate does not name"
        assert lead(h_q=h, cc=(10, 3)), f"{h} heads: B300 trails"
        version[0] = since - 1
        assert lead(h_q=h), f"{h} heads: trails on a backend that ranks the engine first but does not run it"
        version[0] = since
        assert lead(h_q=h, s_q=2 * q), f"{h} heads: a longer query trails"
        assert lead(h_q=h, device_sm_count=2 * 148) or not lead(h_q=h), f"{h} heads: a bigger GPU trails where a smaller one leads"


@pytest.mark.L0
def test_sm100_paged_unpacked_short_q_trails_only_a_fast_backend_engine(monkeypatch):
    """B200 paged THD d128 prefill in the `prefill_short_q` class, MHA or group 2: behind a backend engine in
    SM100_PAGED_UNPACKED_FAST_BACKEND_ENGINES on a backend that runs it, FROST trails once its 2-CTA clusters overflow one wave. Within
    one wave, behind any other engine, on an older backend, at a wider group, on B300, or outside the class, the table decides as before."""
    from cudnn.sdpa import placement_table
    from cudnn.sdpa.fwd.engines import ENGINE_SPECS

    since = placement.SM100_PAGED_UNPACKED_FAST_BACKEND_SINCE
    version = [since]
    monkeypatch.setattr(placement.cudnn, "backend_version", lambda: version[0])
    spec = next(s for s in ENGINE_SPECS if s.name == _SM100)
    fast = next(iter(placement.SM100_PAGED_UNPACKED_FAST_BACKEND_ENGINES))
    behind = placement._sm100_paged_unpacked_behind_fast_backend
    paged = dict(has_paged_kv=True, thd=True, padded=True, d_qk=128, d_v=128)
    cells = (dict(b=32, h_q=32, h_kv=32, s_q=128, s_kv=8320, page_size=64), dict(b=32, h_q=48, h_kv=24, s_q=72, s_kv=18983, page_size=16))

    for cell in cells:
        f = lambda **over: _facts(**{**paged, **cell, "backend_lead_engine": fast, **over})  # noqa: E731
        assert placement_table.class_key(_SM100, f())[4] == "prefill_short_q", cell
        assert behind(f()) and placement.place(spec, f()) == placement.TRAIL, cell
        for engine in (8, None):
            assert not behind(f(backend_lead_engine=engine)), f"{cell}: trails behind engine {engine}"
        bounded = (dict(shape_overrides=True), dict(has_paged_kv=False, page_size=0, s_kv=65536, shape_overrides=True))
        for outside in (dict(device_cc=(10, 3)), dict(s_q=192), dict(h_q=3 * cell["h_kv"]), dict(d_qk=64, d_v=64), *bounded):
            assert not behind(f(**outside)), f"{cell}: trails at {outside}"
        version[0] = since - 1
        assert not behind(f()), f"{cell}: trails on a backend that does not run the engine here"
        version[0] = since

    one_wave = dict(b=3, h_q=14, h_kv=14, s_q=111, s_kv=28288, page_size=64)
    f = _facts(**paged, **one_wave, backend_lead_engine=fast)
    assert placement_table.class_key(_SM100, f)[4] == "prefill_short_q" and not behind(f), "a launch within one wave trails"
    row = [behind(_facts(**paged, **{**one_wave, "b": b}, backend_lead_engine=fast)) for b in (1, 2, 3, 4, 6, 8, 16, 64)]
    assert row == sorted(row) and row[-1], "a bigger launch turns a trail back into a lead"


@pytest.mark.L0
def test_sm100_paged_unpacked_short_q_keeps_frost_past_group_two(monkeypatch):
    """Groups past SM100_PAGED_UNPACKED_FAST_BACKEND_MAX_GROUP stay on FROST behind eng10. The row packs them (another class); run
    unpacked they would key `prefill_short_q`, where no timing backs a trail."""
    from cudnn.sdpa import placement_table
    from cudnn.sdpa.fwd import heuristics
    from cudnn.sdpa.fwd.engines import ENGINE_SPECS

    monkeypatch.setattr(placement.cudnn, "backend_version", lambda: placement.SM100_PAGED_UNPACKED_FAST_BACKEND_SINCE)
    spec = next(s for s in ENGINE_SPECS if s.name == _SM100)
    fast = next(iter(placement.SM100_PAGED_UNPACKED_FAST_BACKEND_ENGINES))
    cells = [dict(b=32, h_q=g * 8, h_kv=8, s_q=96, s_kv=4096, page_size=64) for g in (3, 4, 5, 6, 7, 8)]
    f = lambda cell: _facts(has_paged_kv=True, thd=True, padded=True, d_qk=128, d_v=128, backend_lead_engine=fast, **cell)  # noqa: E731
    assert all(placement_table.class_key(_SM100, f(c))[4] != "prefill_short_q" for c in cells)
    monkeypatch.setattr(heuristics, "_prefer_thd_pack_gqa", lambda caps, facts: False)
    for c in cells:
        assert placement_table.class_key(_SM100, f(c))[4] == "prefill_short_q", c
        assert not placement._sm100_paged_unpacked_behind_fast_backend(f(c)) and placement.place(spec, f(c)) != placement.TRAIL, c


@pytest.mark.L0
def test_thd_one_row_trails_only_a_fast_backend_engine(monkeypatch):
    """Native nonpaged THD with one query row behind a backend engine in THD_Q1_FAST_BACKEND_ENGINES: an unsplit launch in a listed class
    trails, a split one trails only below its device's cache floor and a longer cache never turns its trail back into a lead. Behind
    any other engine, paged, with more query rows, or on another device, the predicate stays out of the way, except behind an eng10 a
    cc 10.0 / 10.3 backend cannot run, where it trails split launches as behind eng8 and unsplit ones in their own listed classes."""
    from cudnn.sdpa import placement_table
    from cudnn.sdpa.fwd.engines import ENGINE_SPECS

    spec = next(s for s in ENGINE_SPECS if s.name == _SM100)
    fast = next(iter(placement.THD_Q1_FAST_BACKEND_ENGINES))
    thd = dict(thd=True, padded=True, has_cu_seq_len=True)
    behind = placement._thd_q1_behind_fast_backend
    since = placement.THD_Q1_ENG10_RUNS_SINCE
    version = [since]
    monkeypatch.setattr(placement.cudnn, "backend_version", lambda: version[0])

    for key in placement.THD_Q1_BEHIND_FAST_BACKEND_KEYS:
        assert key[0] == placement.THD_Q1_FAST_BACKEND_ROWS[key[1]] and key[4:7] == ("q1", "thd", "none"), key

    # A one-tile cache: a longer one-row D128 GQA cache is halved (test_thd_one_row_short_cache_split_trails_a_fast_backend).
    unsplit = [
        dict(d_qk=d, d_v=d, h_q=h_q, h_kv=h_kv, b=b, s_kv=128 if d == 128 and h_q > h_kv else 1536)
        for d in (64, 128)
        for h_q, h_kv, b in ((32, 8, 64), (32, 32, 32))
    ]
    for cell in unsplit:
        f = _facts(**thd, **cell, backend_lead_engine=fast)
        assert not placement_table._sm100_thd_split(_SM100, f), cell
        assert (placement_table.class_key(_SM100, f) in placement.THD_Q1_BEHIND_FAST_BACKEND_KEYS) == behind(f), cell
        if behind(f):
            assert placement.place(spec, f) == placement.TRAIL, cell
            for engine in (fast + 2, None):
                assert not behind(_facts(**thd, **cell, backend_lead_engine=engine)), f"{cell}: trails behind engine {engine}"
            for outside in (dict(has_paged_kv=True, page_size=16), dict(s_q=2), dict(device_cc=(9, 0)), dict(device_cc=(11, 0))):
                assert not behind(_facts(**{**thd, **cell, "backend_lead_engine": fast, **outside})), f"{cell}: trails at {outside}"

    floor = placement.THD_Q1_FAST_BACKEND_SPLIT_MIN_KV[(10, 0)]
    split = dict(h_q=32, h_kv=8, b=2, backend_lead_engine=fast)
    kvs = (1024, floor - 1, floor, 8192, 32768)
    row = []
    for s_kv in kvs:
        f = _facts(**thd, **split, s_kv=s_kv)
        assert placement_table._sm100_thd_split(_SM100, f), s_kv
        row.append(behind(f))
    assert row == sorted(row, reverse=True), "a longer cache turns a split trail back into a lead"
    assert row[kvs.index(floor - 1)] and not row[kvs.index(floor)]
    assert not behind(_facts(**thd, **split, s_kv=1024, device_cc=(10, 3))), "a device without a measured floor trails a split launch"

    # A backend before THD_Q1_ENG10_RUNS_SINCE ranks eng10 first on cc 10.0 and cc 10.3 but runs eng8: there a split launch places as
    # behind eng8 and an unsplit one trails in its own listed classes; from that backend on, and on cc 10.7, an eng10 lead places as before.
    for key in placement.THD_Q1_BEHIND_UNRUN_ENG10_KEYS:
        assert key[0] == placement.THD_Q1_FAST_BACKEND_ROWS[key[1]] and key[4:7] == ("q1", "thd", "none"), key
    cc103 = [dict(d_qk=d, d_v=d, h_q=h_q, h_kv=h_kv, b=b, s_kv=s_kv) for d in (64, 128) for h_q, h_kv, b, s_kv in ((64, 4, 48, 896), (64, 64, 24, 1536))]
    cells = [(cc, c) for cc in ((10, 0), (10, 3)) for c in unsplit + cc103 + [dict(split, s_kv=s) for s in kvs]]
    version[0] = since - 1
    for cc, cell in cells:
        cell = {k: v for k, v in cell.items() if k != "backend_lead_engine"}
        f = _facts(**thd, **cell, backend_lead_engine=10, device_cc=cc)
        if placement_table._sm100_thd_split(_SM100, f):
            expected = behind(_facts(**thd, **cell, backend_lead_engine=fast, device_cc=cc))
        else:
            expected = placement_table.class_key(_SM100, f) in placement.THD_Q1_BEHIND_UNRUN_ENG10_KEYS
        assert behind(f) == expected, f"{cell} on {cc}"
        assert not behind(_facts(**thd, **cell, backend_lead_engine=10, device_cc=(10, 7))), f"{cell}: cc 10.7 reads the version"
        version[0] = since
        assert not behind(f), f"{cell} on {cc}: trails an eng10 the backend runs"
        version[0] = since - 1

    # The measured verdicts behind the older eng8: cc 10.0 D64 GQA and cc 10.3 D128 GQA unsplit trail it, cc 10.3 D64 GQA / MHA keep FROST.
    def unsplit_behind_unrun(cc, cell):
        f = _facts(**thd, **cell, backend_lead_engine=10, device_cc=cc)
        assert not placement_table._sm100_thd_split(_SM100, f), (cc, cell)
        return behind(f)

    assert unsplit_behind_unrun((10, 0), unsplit[0]) and unsplit_behind_unrun((10, 3), cc103[2])
    assert not unsplit_behind_unrun((10, 3), cc103[0]) and not unsplit_behind_unrun((10, 3), cc103[1])
    assert behind(_facts(**thd, **cc103[0], backend_lead_engine=fast, device_cc=(10, 3))), "cc 10.3 D64 GQA trails 9.30.0.39's eng8"


@pytest.mark.L0
def test_paged_thd_one_row_leads_an_eng10_the_backend_runs(monkeypatch):
    """Paged THD D64 one-row graphs of the PAGED_THD_Q1_AHEAD_OF_ENG10 classes lead behind an eng10 the backend runs. Before
    PAGED_THD_Q1_ENG10_RUNS_SINCE (eng10 ranked, eng8 run), behind another engine, with padded Q or in another class, every graph
    places as without the rule."""
    from cudnn.sdpa import placement_table
    from cudnn.sdpa.fwd.engines import ENGINE_SPECS

    spec = next(s for s in ENGINE_SPECS if s.name == _SM100)
    since = placement.PAGED_THD_Q1_ENG10_RUNS_SINCE
    version = [since]
    monkeypatch.setattr(placement.cudnn, "backend_version", lambda: version[0])

    def place(f, rule=True):
        if rule:
            return placement.place(spec, f)
        with monkeypatch.context() as m:
            m.setattr(placement, "_paged_thd_q1_ahead_of_eng10", lambda spec, facts: False)
            return placement.place(spec, f)

    paged = dict(thd=True, padded=True, has_cu_seq_len=True, has_paged_kv=True, page_size=32, d_qk=64, d_v=64, causal=False, bottom_right=False)
    cells = [(6, 1, 1, 2599), (32, 2, 3, 721), (12, 2, 46, 260), (40, 8, 10, 284), (32, 8, 2, 6528), (16, 8, 64, 4096), (6, 1, 1, 2560), (40, 8, 10, 2048)]
    listed = set()
    for (cc, sms), (h_q, h_kv, b, s_kv), dtype in itertools.product((((10, 0), 148), ((10, 3), 152)), cells, (cudnn.data_type.BFLOAT16, cudnn.data_type.HALF)):
        f = _facts(**paged, h_q=h_q, h_kv=h_kv, b=b, s_kv=s_kv, device_cc=cc, device_sm_count=sms, dtype=dtype, backend_lead_engine=10)
        key = placement_table.class_key(_SM100, f)
        cell = (cc, h_q, h_kv, b, s_kv, dtype)
        version[0] = since
        if key in placement.PAGED_THD_Q1_AHEAD_OF_ENG10:
            listed.add(key)
            assert place(f) == placement.LEAD, cell
        else:
            assert place(f) == place(f, rule=False), cell
        for engine in (8, None):
            assert place(replace(f, backend_lead_engine=engine)) == place(replace(f, backend_lead_engine=engine), rule=False), (cell, engine)
        for older in (since - 1, 92400):
            version[0] = older
            assert place(f) == place(f, rule=False), (cell, older)
    assert listed == placement.PAGED_THD_Q1_AHEAD_OF_ENG10
    # Both dtypes lead, on and off the 128-key decode tile.
    version[0] = since
    for dtype, (h_q, h_kv, b, s_kv) in ((cudnn.data_type.HALF, (6, 1, 1, 2599)), (cudnn.data_type.BFLOAT16, (32, 8, 2, 6528))):
        for cc, sms in (((10, 0), 148), ((10, 3), 152)):
            f = _facts(**paged, h_q=h_q, h_kv=h_kv, b=b, s_kv=s_kv, device_cc=cc, device_sm_count=sms, dtype=dtype, backend_lead_engine=10)
            assert place(f) == placement.LEAD, (cc, dtype, h_q, h_kv, b, s_kv)

    # Padded-Q paged decode keys into the same classes (the class key reads the KV layout only); the study timed THD graphs only.
    version[0] = since
    padded = dict(paged, thd=False, has_cu_seq_len=False)
    keyed = 0
    for (cc, sms), (h_q, h_kv, b, s_kv) in itertools.product((((10, 0), 148), ((10, 3), 152)), cells):
        f = _facts(**padded, h_q=h_q, h_kv=h_kv, b=b, s_kv=s_kv, device_cc=cc, device_sm_count=sms, backend_lead_engine=10)
        keyed += placement_table.class_key(_SM100, f) in placement.PAGED_THD_Q1_AHEAD_OF_ENG10
        assert place(f) == place(f, rule=False), ("padded Q", cc, h_q, h_kv, b, s_kv)
    assert keyed, "no padded-Q graph keys into a listed class: the case above no longer guards the THD check"


@pytest.mark.L0
@pytest.mark.parametrize("d,h_q,h_kv", [(64, 48, 8), (128, 32, 8)])
def test_thd_one_row_short_cache_split_trails_a_fast_backend(d, h_q, h_kv, monkeypatch):
    """A one-row launch the row splits only through its short-cache halving trails a fast backend engine past
    THD_Q1_FAST_BACKEND_SPLIT_MIN_KV too; a launch the wave budget splits at the same cache length keeps the floor's lead."""
    from cudnn.sdpa import placement_table
    from cudnn.sdpa.fwd.engines import ENGINE_SPECS

    # A backend that runs the eng10 it ranks, so eng10 below stands for a slow engine whatever backend the suite loads.
    monkeypatch.setattr(placement.cudnn, "backend_version", lambda: placement.THD_Q1_ENG10_RUNS_SINCE)

    spec = next(s for s in ENGINE_SPECS if s.name == _SM100)
    fast = next(iter(placement.THD_Q1_FAST_BACKEND_ENGINES))
    floor = placement.THD_Q1_FAST_BACKEND_SPLIT_MIN_KV[(10, 0)]
    s_kv = 1800  # past the floor, under the overfull halving's 16 KV tiles
    assert floor <= s_kv < 128 * 2 * heuristics.SM100_THD_SHORT_Q_OVERFULL_MIN_TILES
    cell = dict(thd=True, padded=True, has_cu_seq_len=True, d_qk=d, d_v=d, h_q=h_q, h_kv=h_kv, s_kv=s_kv, backend_lead_engine=fast)
    short = _facts(**cell, b=48)
    wave = _facts(**cell, b=2)
    for f in (short, wave):
        assert placement_table._sm100_thd_split(_SM100, f)
    assert placement._thd_q1_behind_fast_backend(short) and placement.place(spec, short) == placement.TRAIL
    assert not placement._thd_q1_behind_fast_backend(wave)
    assert heuristics.sm100_q1_short_kv_split(heuristics.sm100_legacy_policy_spec().capabilities, short)
    assert not heuristics.sm100_q1_short_kv_split(heuristics.sm100_legacy_policy_spec().capabilities, wave)
    assert not placement._thd_q1_behind_fast_backend(_facts(**{**cell, "backend_lead_engine": fast + 2}, b=48)), "trails a slow engine"


@pytest.mark.L0
@pytest.mark.parametrize(
    "d,h_q,h_kv,b,s_kv,trails",
    [(128, 24, 8, 24, 1024, True), (64, 8, 8, 24, 2048, True), (64, 48, 8, 48, 6144, True), (128, 32, 32, 64, 4096, False)],
)
def test_thd_one_row_cc103_halving_keeps_the_unsplit_verdict(d, h_q, h_kv, b, s_kv, trails, monkeypatch):
    """A cc 10.3 one-row launch the short-Q overfull or short_q halving splits places behind a fast backend engine as the unsplit
    tile it replaces: it trails in a listed class (D64, D128 GQA) and keeps the lead in an unlisted one (D128 MHA)."""
    from cudnn.sdpa import placement_table

    # A backend that runs the eng10 it ranks, so eng10 below stands for a slow engine whatever backend the suite loads.
    monkeypatch.setattr(placement.cudnn, "backend_version", lambda: placement.THD_Q1_ENG10_RUNS_SINCE)
    fast = next(iter(placement.THD_Q1_FAST_BACKEND_ENGINES))
    f = _facts(thd=True, padded=True, has_cu_seq_len=True, d_qk=d, d_v=d, h_q=h_q, h_kv=h_kv, b=b, s_kv=s_kv, device_cc=(10, 3), backend_lead_engine=fast)
    caps = heuristics.sm100_legacy_policy_spec().capabilities
    assert placement_table._sm100_thd_split(_SM100, f)
    assert heuristics.sm100_short_q_split_reason(caps, f) in ("overfull", "short_q")
    assert placement._thd_q1_behind_fast_backend(f) == trails
    assert not placement._thd_q1_behind_fast_backend(replace(f, backend_lead_engine=fast + 2)), "trails a slow engine"


@pytest.mark.L0
@pytest.mark.parametrize("scale", ["float", "host", "device"])
def test_cc103_short_q_halving_stays_off_a_runtime_scale(scale):
    """The cc 10.3 short-Q halving leaves a host runtime attn_scale graph on the unsplit multi-Q tile, which trails the backend
    (placement._runtime_scale_behind_backend); a float scale and a device-resident one, which leads the backend
    (placement._device_scale_guarded_lead), halve the same launch."""
    runtime = {}
    if scale != "float":
        scale_t = Mock(**{"get_data_type.return_value": cudnn.data_type.FLOAT, "get_dim.return_value": [1, 1, 1, 1]})
        scale_t.get_is_pass_by_value.return_value = scale == "host"
        runtime = dict(dynamic_scale=True, scale_t=scale_t)
    f = _facts(thd=True, padded=True, has_cu_seq_len=True, d_qk=64, d_v=64, h_q=8, h_kv=8, b=48, s_q=4, s_kv=4096, device_cc=(10, 3), **runtime)
    offered = _FAMILY.offered_ids()
    plan = heuristics.recommend("A", f, offered)[0]
    spec = next(s for s in heuristics.ENGINE_SPECS if offered.get(s.name) == plan.engine_id)
    caps = heuristics.sm100_legacy_policy_spec().capabilities
    if scale == "host":
        assert heuristics.sm100_short_q_split_reason(caps, f) == "wave" and (plan.knobs.split_kv or 1) == 1
        assert placement.place(spec, f, plan.knobs) == placement.TRAIL
        return
    assert heuristics.sm100_short_q_split_reason(caps, f) == "overfull" and plan.knobs.split_kv == 2
    if scale == "device":
        assert placement.place(spec, f, plan.knobs) == placement.LEAD


@pytest.mark.L0
@pytest.mark.parametrize("d,h_q,h_kv", [(64, 8, 1), (256, 16, 4)])
def test_device_scale_generates_the_float_scale_split(d, h_q, h_kv):
    """A device-resident attn_scale leaves knob generation as for a float scale: a paged GQA decode keeps its split and packing."""
    scale_t = Mock(**{"get_data_type.return_value": cudnn.data_type.FLOAT, "get_dim.return_value": [1, 1, 1, 1]})
    scale_t.get_is_pass_by_value.return_value = False
    shape = dict(thd=True, padded=True, has_cu_seq_len=True, has_paged_kv=True, page_size=64, d_qk=d, d_v=d, h_q=h_q, h_kv=h_kv, b=8, s_q=1, s_kv=4096)
    offered = _FAMILY.offered_ids()
    for cc in ((10, 0), (10, 3)):
        float_plan = heuristics.recommend("A", _facts(device_cc=cc, **shape), offered)[0]
        device_plan = heuristics.recommend("A", _facts(device_cc=cc, scale=None, dynamic_scale=True, scale_t=scale_t, **shape), offered)[0]
        assert float_plan.knobs.split_kv > 1 and float_plan.knobs.pack_gqa
        assert device_plan == float_plan, cc


@pytest.mark.L0
def test_sm120_paged_dense_q_placement_properties():
    """SM120 dense (padded, non-THD) queries over paged half K/V past the decode tile. Every measured head dim leads somewhere, D128
    short queries never lead, inputs, masks, pages, caches and widths outside the measured domain trail, more batch or a smaller GPU
    never turns a trail into a lead, and the lead ends where the 64-row query tiles outgrow one wave."""
    from cudnn.sdpa.fwd.engines import ENGINE_SPECS

    spec = next(s for s in ENGINE_SPECS if s.name == _SM120)
    bf16 = cudnn.data_type.BFLOAT16
    paged = dict(has_paged_kv=True, padded=True, page_size=64, device_cc=(12, 0), device_sm_count=188, dtype=bf16, kv_dtype=bf16)

    def at(**over):
        return placement.place(spec, _facts(**{**paged, **over})) == placement.LEAD

    shapes = [
        dict(b=b, h_q=hq, h_kv=hk, s_q=q, s_kv=kv)
        for b, (hq, hk), q, kv in itertools.product((1, 8), ((32, 8), (64, 8), (32, 32), (8, 1)), (64, 256, 1024, 4096), (4096, 32768))
        if kv >= q
    ]
    for d in placement.SM120_PAGED_DENSE_Q_HEAD_DIMS:
        assert any(at(d_qk=d, d_v=d, **s) for s in shapes), f"d{d} never leads"
    short = placement.SM120_PAGED_DENSE_Q_D128_MIN_S_Q - 1
    assert not any(at(**{**s, "s_q": min(s["s_q"], short)}) for s in shapes), "a short d128 query leads"
    led = [s for s in shapes if at(d_qk=64, d_v=64, **s)]
    outside = (
        dict(kv_dtype=cudnn.data_type.FP8_E4M3),
        dict(kv_dtype=cudnn.data_type.FP8_E5M2),
        dict(kv_dtype=None),
        dict(bottom_right=False),
        dict(causal=False, bottom_right=False),
        dict(window_left=127),
        dict(has_sink=True),
        dict(page_size=128),
        dict(s_kv=placement.SM120_PAGED_DENSE_Q_MIN_KV - 1),
        dict(s_kv=placement.SM120_PAGED_DENSE_Q_MAX_KV + 1),
        dict(d_qk=96, d_v=96),
        dict(d_qk=128, d_v=64),
    )
    for s, over in itertools.product(led, outside):
        if over == dict(bottom_right=False) and s["s_q"] == s["s_kv"]:
            continue  # a square causal mask is the same at either corner
        if "s_kv" in over and over["s_kv"] < s["s_q"]:
            continue
        assert not at(**{"d_qk": 64, "d_v": 64, **s, **over}), (s, over)
    for d, s in itertools.product(placement.SM120_PAGED_DENSE_Q_HEAD_DIMS, shapes):
        if not at(d_qk=d, d_v=d, **s):
            assert not at(d_qk=d, d_v=d, **{**s, "b": 2 * s["b"]}), f"d{d} {s}: more batch leads"
            assert not at(d_qk=d, d_v=d, device_sm_count=94, **s), f"d{d} {s}: a smaller GPU leads"
    # 2 * 32 query heads * two 64-row tiles = 128 tiles: one wave on 128 SMs, two on 127.
    edge = dict(d_qk=64, d_v=64, b=2, h_q=32, h_kv=8, s_q=128, s_kv=4096, page_size=32)
    assert at(device_sm_count=128, **edge) and not at(device_sm_count=127, **edge)


@pytest.mark.L0
def test_sm120_paged_mtp_d192_placement_properties():
    """SM120 padded D192 MTP rows over paged half K/V past the decode tile. They lead somewhere, more batch or more KV heads never
    turn a lead into a trail, a left band does not change the verdict, and inputs, masks, pages and caches outside the measured domain
    trail."""
    from cudnn.sdpa.fwd.engines import ENGINE_SPECS

    spec = next(s for s in ENGINE_SPECS if s.name == _SM120)
    bf16 = cudnn.data_type.BFLOAT16
    paged = dict(has_paged_kv=True, padded=True, page_size=16, device_cc=(12, 0), device_sm_count=188, dtype=bf16, kv_dtype=bf16)
    paged.update(d_qk=192, d_v=192, causal=True, bottom_right=True)

    def at(**over):
        return placement.place(spec, _facts(**{**paged, **over})) == placement.LEAD

    # Packed rows s_q * group past 32: the decode tile declines and the prefill body runs.
    shapes = [
        dict(b=b, h_q=hq, h_kv=hk, s_q=q, s_kv=kv, window_left=w)
        for b, (hq, hk), q, kv, w in itertools.product((1, 2, 8, 32), ((64, 4), (32, 4), (16, 2)), (8, 16), (4096, 131072), (None, 511))
    ]
    led = [s for s in shapes if at(**s)]
    assert led and len(led) < len(shapes)
    for s in shapes:
        if at(**s):
            assert at(**{**s, "b": 2 * s["b"]}), f"{s}: more batch trails"
    outside = (
        dict(kv_dtype=cudnn.data_type.FP8_E4M3),
        dict(bottom_right=False),
        dict(has_sink=True),
        dict(page_size=128),
        dict(s_kv=placement.SM120_PAGED_MTP_D192_MIN_KV - 1),
    )
    for s, over in itertools.product(led, outside):
        assert not at(**{**s, **over}), (s, over)
    for s in shapes:
        assert at(**{**s, "window_left": 127}) == at(**{**s, "window_left": None}), s


@pytest.mark.L0
def test_sm120_paged_thd_single_d128_placement_properties():
    """One unmasked D128 THD sequence over a long paged cache past the short-query rows: it leads somewhere, a longer query (more
    tiles) or a smaller GPU never turns a trail into a lead, a short cache or a right band trails, and the FALLBACK plan leads
    only when it is the measured launch (the unpacked 128-row tile with a KV split)."""
    from cudnn.sdpa.fwd.engines import ENGINE_SPECS

    spec = next(s for s in ENGINE_SPECS if s.name == _SM120)
    bf16 = cudnn.data_type.BFLOAT16
    paged = dict(thd=True, padded=True, has_paged_kv=True, page_size=16, device_cc=(12, 0), dtype=bf16, kv_dtype=bf16, b=1, d_qk=128, d_v=128)

    def at(sms=188, **over):
        return placement.place(spec, _facts(**{**paged, **over, "device_sm_count": sms})) == placement.LEAD

    lengths = (512, 1024, 2048, 4096, 8192)
    led = 0
    for (h_q, h_kv), s_kv in itertools.product(((6, 1), (8, 1), (16, 2), (32, 8), (64, 8)), (8192, 32768, 131072)):
        row = [at(h_q=h_q, h_kv=h_kv, s_q=q, s_kv=max(s_kv, q)) for q in lengths]
        assert row == sorted(row, reverse=True), f"h{h_q}/{h_kv} kv{s_kv}: a longer query leads where a shorter trails"
        for q, lead in zip(lengths, row):
            cell = dict(h_q=h_q, h_kv=h_kv, s_q=q, s_kv=max(s_kv, q))
            assert lead or not at(sms=94, **cell), f"{cell}: a smaller GPU leads"
            if lead and q < placement.SM120_PAGED_THD_SINGLE_D128_MIN_KV:
                assert not at(**{**cell, "s_kv": placement.SM120_PAGED_THD_SINGLE_D128_MIN_KV - 1}), f"{cell}: a short cache leads"
        led += sum(row)
    assert led

    cell = dict(h_q=16, h_kv=2, s_q=512, s_kv=8192)
    assert at(**cell)
    assert not at(**cell, right_band_widening=True, right_bound=8)
    facts = _facts(**{**paged, **cell, "device_sm_count": 188})
    assert not is_backend_block(heuristics.propose("A", facts, _OFFERED)[0])
    fallback = heuristics.recommend("FALLBACK", facts, _OFFERED)[0]
    fallback_spec = next(s for s in ENGINE_SPECS if _OFFERED.get(s.name) == fallback.engine_id)
    launch = heuristics.planned_launch(facts, fallback_spec, fallback.knobs)
    measured = launch.tile_m == 128 and launch.pack_g == 1 and launch.split_kv > 1
    assert is_backend_block(heuristics.propose("FALLBACK", facts, _OFFERED)[0]) != measured


@pytest.mark.L0
def test_sm120_later_parts_d512_thd_placement_properties():
    """The SM80 later-parts body on cc 12.0: causal bf16 D512 GQA THD prefill over paged K/V leads at every measured size, and
    graphs outside that domain keep the row's trail-only default."""
    from cudnn.sdpa.fwd.engines import ENGINE_SPECS

    spec = next(s for s in ENGINE_SPECS if s.name == "sdpa_fwd_prefill_sm80_later_parts")
    bf16 = cudnn.data_type.BFLOAT16
    base = dict(thd=True, padded=True, has_paged_kv=True, page_size=16, device_cc=(12, 0), device_sm_count=188, dtype=bf16, kv_dtype=bf16)
    base.update(d_qk=512, d_v=512, causal=True, bottom_right=True)

    def at(**over):
        return placement.place(spec, _facts(**{**base, **over})) == placement.LEAD

    shapes = [
        dict(b=b, h_q=hq, h_kv=hk, s_q=q, s_kv=kv)
        for b, (hq, hk), q, kv in itertools.product((1, 4), ((32, 4), (16, 2), (40, 8)), (128, 2048, 32768), (2048, 131072))
        if kv >= q
    ]
    assert all(at(**s) for s in shapes)
    assert at(**{**shapes[0], "s_kv": shapes[0]["s_q"], "bottom_right": False}), "a square causal mask is the same at either corner"
    outside = (
        dict(device_cc=(12, 1)),
        dict(device_cc=(8, 9)),
        dict(thd=False),
        dict(dtype=cudnn.data_type.HALF, kv_dtype=cudnn.data_type.HALF),
        dict(d_qk=256, d_v=256),
        dict(bottom_right=False),
        dict(causal=False, bottom_right=False),
        dict(window_left=1023),
        dict(has_sink=True),
        dict(page_size=128),
        dict(h_q=8, h_kv=8),
        dict(s_q=1),
        dict(s_q=placement.SM120_LATER_PARTS_D512_MIN_S_Q - 1),
    )
    for s, over in itertools.product(shapes, outside):
        if s["s_q"] == s["s_kv"] and over == dict(bottom_right=False):
            continue
        assert not at(**{**s, **over}), (s, over)


@pytest.mark.L0
@pytest.mark.parametrize("window", [None, 127, 255])
def test_sm120_fp8_paged_sink_d64_decode_leads(window):
    """Per-tensor FP8 d64 decode / MTP rows over paged E4M3 K/V with a sink lead, window or not; d128 with a sink keeps its rule."""
    paged = dict(has_paged_kv=True, padded=True, page_size=16, kv_dtype=cudnn.data_type.FP8_E4M3, dtype_o=cudnn.data_type.FP8_E4M3)
    paged.update(has_sink=True, window_left=window, bottom_right=True, d_qk=64, d_v=64, h_q=64, h_kv=8)
    for b, s_q, s_kv in itertools.product((1, 8, 128), (1, 2, 4, 8, 16), (4096, 131072)):
        assert _place_sm120(_SM120_FP8, b=b, s_q=s_q, s_kv=s_kv, **paged) == placement.LEAD, (b, s_q, s_kv)
    assert _place_sm120(_SM120_FP8, s_q=placement.DECODE_SHAPED_MAX_S_Q + 1, s_kv=4096, **paged) == placement.TRAIL
    if window is not None:
        wide = {**paged, "d_qk": 128, "d_v": 128}
        assert _place_sm120(_SM120_FP8, s_q=1, s_kv=4096, **wide) == placement.TRAIL


def _sm120_dense_q(**over):
    """SM120 padded-Q half (bf16 unless ``dtype`` says) prefill over paged K/V, with the Q / O operands the row's plan admission reads."""
    kw = dict(b=2, h_q=32, h_kv=8, s_q=512, s_kv=4096, d_qk=64, d_v=64, has_paged_kv=True, padded=True, page_size=32)
    kw.update(device_cc=(12, 0), device_sm_count=188, dtype=cudnn.data_type.BFLOAT16, kv_dtype=cudnn.data_type.BFLOAT16)
    kw.update(over)
    b, h, s = kw["b"], kw["h_q"], kw["s_q"]
    for name, d in (("q_t", kw["d_qk"]), ("o_t", kw["d_v"])):
        kw.setdefault(
            name,
            SimpleNamespace(get_dim=lambda d=d: (b, h, s, d), get_stride=lambda d=d: (s * h * d, d, h * d, 1), get_data_type=lambda t=kw["dtype"]: t),
        )
    return _facts(**kw)


@pytest.mark.L0
def test_sm120_dense_q_class_follows_the_planned_launch(monkeypatch):
    """SM120 dense-query paged prefill keys on the first FROST plan's query tile and packing (`heuristics.planned_launch`), so
    a different plan re-keys the graph; outside the shipped range (heads, pages, caches, the timed part's SM count, padded Q, D128 below
    its query floor) it keeps the shape's class, as does a class another part's transfer check did not pass. f16 runs the bf16 plan
    and borrows the verdict of the classes its transfer study timed."""
    from cudnn.sdpa import placement_table as pt

    for over in (dict(), dict(h_kv=32), dict(b=16, s_q=4096, s_kv=8192), dict(h_q=40, h_kv=8, b=4), dict(d_qk=128, d_v=128)):
        f = _sm120_dense_q(**over)
        launch = heuristics.planned_launch(f)
        assert launch is not None and launch.tile_m in (64, 128), over
        group = ("mha" if f.h_q == f.h_kv else "gqa") + f"_m{launch.tile_m}" + ("p" if launch.pack_g > 1 else "")
        assert pt.class_key(_SM120, f)[8] == group, over
    for over in (
        dict(device_sm_count=84),
        dict(page_size=128),
        dict(s_kv=pt.SM120_DENSE_Q_PLAN_KV[1] + 128),
        dict(s_q=16),
        dict(d_qk=128, d_v=128, s_q=placement.SM120_PAGED_DENSE_Q_D128_MIN_S_Q - 1),
        dict(window_left=1023),
    ):
        assert not re.fullmatch(r"(gqa|mha)_m\d+p?", pt.class_key(_SM120, _sm120_dense_q(**over))[8] or ""), over
    for over in (dict(), dict(h_kv=32), dict(b=16, s_q=4096, s_kv=8192), dict(d_qk=128, d_v=128)):
        f = _sm120_dense_q(device_sm_count=170, **over)
        group = pt.class_key(_SM120, f)[8]
        admitted = (pt._dtype_name(f.dtype), f.d_qk, group) in pt.SM120_DENSE_Q_PLAN_PART_CLASSES[170]
        assert admitted or not re.fullmatch(r"(gqa|mha)_m\d+p?s?", group), over
    half, borrowed = cudnn.data_type.HALF, 0
    lent = pt.DTYPE_TRANSFERS[(_SM120, "f16")][1]
    for over in (dict(), dict(h_kv=32), dict(b=16, s_q=4096, s_kv=8192), dict(d_qk=128, d_v=128, s_q=1024), dict(d_qk=128, d_v=128, b=8, s_q=512)):
        bf, f16 = _sm120_dense_q(**over), _sm120_dense_q(dtype=half, kv_dtype=half, **over)
        assert heuristics.planned_launch(f16)[1:] == heuristics.planned_launch(bf)[1:], over
        kb, kf = pt.class_key(_SM120, bf), pt.class_key(_SM120, f16)
        assert kf[2] == "f16" and kf[:2] + kf[3:] == kb[:2] + kb[3:], over
        entry = pt.matched_entry(_SM120, bf)
        lends = entry is not None and entry.study in lent
        assert pt.lookup(_SM120, f16) == (pt.lookup(_SM120, bf) if lends else None), over
        borrowed += lends
    assert borrowed, "no f16 case borrowed a bf16 entry"
    first = heuristics.recommend
    for tile_m, pack in ((64, False), (128, False), (128, True)):
        flip = lambda kind, facts, offered, t=tile_m, p=pack: [
            PlanConfig(x.engine_id, replace(x.knobs, tile_m=t, pack_gqa=p)) for x in first(kind, facts, offered)[:1]
        ]
        monkeypatch.setattr(heuristics, "recommend", flip)
        assert pt.class_key(_SM120, _sm120_dense_q())[8] == f"gqa_m{tile_m}" + ("p" if pack else ""), (tile_m, pack)


@pytest.mark.L0
def test_sm120_planned_launch_counts_the_kernel_grid():
    """`planned_launch` counts the CTAs the SM120 half body launches: ceil(S_q / query rows per tile) tiles for each batch and
    head on the head axis (H_q / pack width when packed, which is a part of the group when the group overflows the tile), times the
    KV split; waves divide by the part's SMs."""
    packed = partial = 0
    wide = dict(b=1, h_q=128, h_kv=1, s_q=1, s_kv=131072, d_qk=512, d_v=512, has_paged_kv=False, padded=False)  # G overflows the tile
    for over in (dict(), dict(d_qk=128, d_v=128, s_q=1024), dict(h_kv=32, s_q=96), dict(b=8, h_q=64, h_kv=8, s_q=2048, s_kv=16384), dict(b=1, s_q=16), wide):
        f = _sm120_dense_q(**over)
        launch = heuristics.planned_launch(f)
        rows = launch.tile_m // launch.pack_g
        assert rows >= 1 and f.h_q % launch.pack_g == 0, over
        assert launch.ctas == -(-f.s_q // rows) * f.b * (f.h_q // launch.pack_g) * launch.split_kv, over
        assert launch.waves == launch.ctas / f.device_sm_count, over
        packed += launch.pack_g > 1
        partial += 1 < launch.pack_g < f.h_q // f.h_kv
    assert packed and partial, "no packed or partially packed plan exercised"


@pytest.mark.L0
def test_sm120_dense_q_mtp_in_decode_rows_proposes_the_packed_split_first():
    """SM120 paged D64 / D128 MTP whose packed rows fit the decode tile, through `propose`: a small plain launch puts FROST first
    on the packed 64-row KV split; a cache shorter than the split's floor keeps the decode tile."""
    for d in (64, 128):
        mtp = dict(b=1, h_q=6, h_kv=1, s_q=4, d_qk=d, d_v=d, page_size=16, causal=True, bottom_right=True)
        f = _sm120_dense_q(s_kv=131072, **mtp)
        plans = heuristics.propose("A", f, _OFFERED)
        launch = heuristics.planned_launch(f)
        assert launch.tile_m == 64 and launch.pack_g > 1 and launch.split_kv > 1, d
        assert not is_backend_block(plans[0]), d
        short = _sm120_dense_q(s_kv=16, **mtp)
        heuristics.propose("A", short, _OFFERED)
        assert heuristics.planned_launch(short).tile_m in (16, 32), d


@pytest.mark.L0
def test_sm120_dense_q_placement_reads_the_proposed_plan(monkeypatch):
    """`propose` hands its own first plan to placement: the class key reads that launch rather than running `recommend` again,
    the verdict is the table entry of the plan's class, and a later proposal of another kind leaves the default lookup alone."""
    from cudnn.sdpa import placement_table as pt

    calls = []
    first = heuristics.recommend

    def counted(kind, facts, offered):
        calls.append(kind)
        return first(kind, facts, offered)

    monkeypatch.setattr(heuristics, "recommend", counted)
    for over in (dict(), dict(h_kv=32, s_q=96), dict(b=16, s_q=4096, s_kv=8192), dict(b=1, s_q=32), dict(b=2, h_q=64, h_kv=8, s_q=1024)):
        f = _sm120_dense_q(**over)
        calls.clear()
        plans = heuristics.propose("A", f, _OFFERED)
        assert calls == ["A"], over
        assert pt.class_key(_SM120, f)[8].split("_")[-1].startswith("m"), over
        frost_first = not is_backend_block(plans[0])
        measured = pt.lookup(_SM120, f)
        assert measured is not None and frost_first == measured, over
        # Another kind's proposal does not leave its plan behind for the default lookup of the same graph.
        heuristics.propose("FALLBACK", f, _OFFERED)
        assert pt.lookup(_SM120, f) == measured and pt.class_key(_SM120, f) == pt.class_key(_SM120, replace(f)), over


@pytest.mark.L0
def test_sm120_paged_thd_wide_placement_properties():
    """SM120 THD queries over paged K/V past D128. Decode and 16-row queries trail, and short queries trail a band, a sink and a
    short cache; more batch or a longer band never turns a lead into a trail, nor does a smaller GPU; D_v < D_qk under a short band
    or with a half-empty last tile of two to eight trails; V wider than a QK past D64 trails short queries; dense queries over the
    same pages trail; and every width leads somewhere. D_v < D_qk queries one 64-row tile holds lead plain, sink and wide-band launches within one
    wave of units under the bottom-right diagonal instead (masked ones only over the measured caches, pages and tile counts) (other masks, unmeasured padded widths and padded Stats trail), so there more batch or a smaller GPU only turns a lead into
    a trail."""
    from cudnn.sdpa.fwd.engines import ENGINE_SPECS

    spec = next(s for s in ENGINE_SPECS if s.name == _SM120)
    paged = dict(has_paged_kv=True, page_size=16, device_cc=(12, 0), dtype=cudnn.data_type.BFLOAT16, h_q=32, h_kv=4)
    batches = (1, 2, 8, 32)
    bands = (127, 511, 1023, None)
    # Masks the short D_v < D_qk study did not measure (it ran bottom-right causal only): top-left causal, mask-free, and a widened
    # right band at either corner.
    unmeasured = (
        dict(bottom_right=False),
        dict(causal=False, bottom_right=False),
        dict(causal=False, bottom_right=True, right_band_widening=True),
        dict(causal=False, bottom_right=False, right_band_widening=True),
    )

    def at(sms=188, thd=True, **over):
        facts = _facts(**{**paged, **over, "thd": thd, "device_sm_count": sms, "backend_lead_engine": 8})
        return placement.place(spec, facts) == placement.LEAD

    widths = ((192, 128), (192, 192), (256, 128), (256, 256), (64, 192), (64, 256), (128, 192), (128, 256))
    for (d_qk, d_v), s_kv in itertools.product(widths, (512, 8192, 131072)):
        led = False
        for q in (1, 16, placement.SM120_PAGED_THD_WIDE_MIN_SQ, 128, 129, 257, 384, 512, 777, 2048, 8192):
            grid = [[at(s_q=q, b=b, s_kv=s_kv, d_qk=d_qk, d_v=d_v, window_left=w) for w in bands] for b in batches]
            where = f"d{d_qk}x{d_v} kv{s_kv} q{q}"
            led |= any(map(any, grid))
            m64 = (d_qk, d_v) in placement.SM120_PAGED_THD_WIDE_M64_WIDTHS and 1 < q <= placement.SM120_PAGED_THD_WIDE_M64_SQ
            if m64:
                one_wave = [b * paged["h_q"] <= 188 for b in batches]
                assert [row[-1] for row in grid] == [w and s_kv >= placement.SM120_PAGED_THD_WIDE_SHORT_MIN_KV for w in one_wave], f"{where}: plain lead"
                for mask in unmeasured:
                    assert not any(at(s_q=q, b=b, s_kv=s_kv, d_qk=d_qk, d_v=d_v, **mask) for b in batches), f"{where}: leads under {mask}"
                # A sink or a band at least SM120_PAGED_THD_WIDE_MIN_WINDOW wide leads the same one wave over a long cache; narrower bands trail.
                long_cache = placement.SM120_PAGED_THD_WIDE_M64_MASKED_MIN_KV <= s_kv <= placement.SM120_PAGED_THD_WIDE_M64_MASKED_MAX_KV
                for i, w in enumerate(bands[:-1]):
                    wide = w + 1 >= placement.SM120_PAGED_THD_WIDE_MIN_WINDOW
                    assert [row[i] for row in grid] == [o and wide and long_cache for o in one_wave], f"{where}: band {w}"
                sinks = [at(s_q=q, b=b, s_kv=s_kv, d_qk=d_qk, d_v=d_v, has_sink=True) for b in batches]
                assert sinks == [o and long_cache for o in one_wave], f"{where}: sink"
                if long_cache:
                    # Unmeasured pages and launches below the measured tile count trail under a mask; plain launches keep leading.
                    masks = (dict(has_sink=True), dict(window_left=1023))
                    for page in (8, 128):
                        assert not any(at(s_q=q, b=1, s_kv=s_kv, d_qk=d_qk, d_v=d_v, page_size=page, **m) for m in masks), f"{where}: page {page}"
                    few = placement.SM120_PAGED_THD_WIDE_M64_MASKED_MIN_UNITS - 1
                    edge = dict(s_q=q, b=1, s_kv=s_kv, d_qk=d_qk, d_v=d_v, h_kv=1)
                    assert not any(at(h_q=few, **edge, **m) for m in masks), f"{where}: {few} tiles lead masked"
                    assert all(at(h_q=few + 1, **edge, **m) for m in masks), f"{where}: {few + 1} tiles trail masked"
                    assert at(h_q=few, **edge), f"{where}: {few} tiles trail plain"
            elif q < placement.SM120_PAGED_THD_WIDE_MIN_SQ:
                assert not any(map(any, grid)), f"{where}: a decode-shaped query leads"
            if q <= placement.SM120_PAGED_THD_SHORT_Q and not m64:
                assert not any(any(row[:-1]) for row in grid), f"{where}: a short query leads under a band"
                assert not at(s_q=q, b=batches[-1], s_kv=s_kv, d_qk=d_qk, d_v=d_v, has_sink=True), f"{where}: a short query leads with a sink"
                assert s_kv >= placement.SM120_PAGED_THD_WIDE_SHORT_MIN_KV or not any(map(any, grid)), f"{where}: a short query leads a short cache"
            if d_v < d_qk and q in (129, 257, 777):
                assert not any(map(any, grid)), f"{where}: D_v < D_qk leads with a half-empty last tile"
            if d_v > d_qk > placement.SM120_PAGED_THD_NARROW_HEAD and q < placement.SM120_PAGED_THD_WIDE_V_MIN_SQ:
                assert not any(map(any, grid)), f"{where}: V wider than QK leads a short query"
            for row in grid:
                assert row == sorted(row), f"{where}: a longer band turns a lead into a trail"
                if d_v < d_qk:
                    assert not row[0], f"{where}: D_v < D_qk leads under a short band"
            for col in zip(*grid):
                assert list(col) == sorted(col, reverse=m64), f"{where}: batch moves the lead the wrong way"
            for b in batches:
                cell = dict(s_q=q, b=b, s_kv=s_kv, d_qk=d_qk, d_v=d_v)
                if_led, then_led = (at(**cell), at(sms=376, **cell)) if m64 else (at(sms=376, **cell), at(**cell))
                assert not if_led or then_led, f"{where} b{b}: the GPU size moves the lead the wrong way"
                assert q <= 16 or not at(thd=False, **cell), f"{where} b{b}: dense queries over paged K/V lead on the prefill body"
        assert led, f"d{d_qk}x{d_v} kv{s_kv}: never leads"
    # A padded D_v < D_qk width runs the all-compute body, which the short-query study did not time: it trails where V128 leads.
    for q, b in itertools.product((8, placement.SM120_PAGED_THD_WIDE_M64_SQ), (1, 2)):
        short = dict(s_q=q, b=b, s_kv=8192, d_qk=256, h_q=1, h_kv=1)
        assert at(d_v=128, **short) and not at(d_v=248, **short), f"q{q} b{b}: D256/V248 leads like D256/V128"
        assert at(d_v=128, stats_t=SimpleNamespace(ragged_offset=object()), **short), f"q{q} b{b}: ragged Stats lose the lead"
        assert not at(d_v=128, stats_t=SimpleNamespace(ragged_offset=None), **short), f"q{q} b{b}: padded Stats (no split) lead"


@pytest.mark.L0
def test_sm120_paged_thd_d256_packed_or_split_plan_leads():
    """SM120 D256 THD queries over paged K/V lead wherever the D256 tile's first plan packs the GQA group or splits KV under the
    bottom-right diagonal, one-row queries included; any other first plan and a top-left diagonal keep the wide rule."""
    from cudnn.sdpa.fwd.engines import ENGINE_SPECS

    spec = next(s for s in ENGINE_SPECS if s.name == _SM120)
    d256 = next(s for s in ENGINE_SPECS if s.name == "sdpa_fwd_sm120_d256_all_compute")
    base = dict(has_paged_kv=True, page_size=16, device_cc=(12, 0), device_sm_count=188, thd=True, d_qk=256, d_v=256, s_kv=8192)
    base.update(backend_lead_engine=8, stats_t=SimpleNamespace(ragged_offset=object()))
    seen = set()
    for (h_q, h_kv), s_q, b in itertools.product(((40, 8), (48, 8), (12, 2), (16, 16)), (1, 8, 16, 32, 128), (1, 8, 16, 32)):
        for over in ({}, dict(bottom_right=False)):
            facts = _facts(**{**base, "h_q": h_q, "h_kv": h_kv, "s_q": s_q, "b": b, **over})
            knobs = heuristics._knob_sets(d256, facts)[0]
            with heuristics.holding_plan(facts, d256, knobs):
                launch = heuristics.planned_launch(facts)
                lead = placement.place(spec, facts) == placement.LEAD
            first = (launch.pack_g > 1, launch.split_kv > 1)
            where = (h_q, h_kv, s_q, b, over)
            if not over:
                seen.add(first)
                assert lead == any(first) or (not any(first) and s_q >= placement.SM120_PAGED_THD_WIDE_MIN_SQ), where
            else:
                assert launch.split_kv == 1, where
                assert not lead or s_q >= placement.SM120_PAGED_THD_WIDE_MIN_SQ, where
    # (True, False): a one-wave packed launch whose KV heads fill over half the SMs, e.g. 16 x 40/8 at S_q 1, leads on packing alone.
    assert {(True, True), (True, False), (False, True), (False, False)} <= seen, seen


@pytest.mark.L0
def test_sm120_paged_thd_d256_split_skips_bandwidth_bound_launches():
    """The SM120 D256 THD split splits a short bottom-right launch, but not one of at most one wave whose KV heads alone fill over
    half the SMs (past one wave it splits again), nor a top-left diagonal."""
    from cudnn.sdpa.fwd.engines import ENGINE_SPECS

    d256 = next(s for s in ENGINE_SPECS if s.name == "sdpa_fwd_sm120_d256_all_compute")
    base = dict(has_paged_kv=True, page_size=16, device_cc=(12, 0), device_sm_count=188, thd=True, d_qk=256, d_v=256, s_kv=32768, s_q=16)
    base.update(causal=True, bottom_right=True, h_q=16, h_kv=16, stats_t=SimpleNamespace(ragged_offset=object()))
    share = heuristics._SM120_PAGED_THD_D256_UNSPLIT_KV_SHARE * 188

    def split(b):
        facts = _facts(**{**base, "b": b})
        return heuristics._knob_sets(d256, facts)[0].split_kv

    for b in (1, 4, 8, 16):
        kv_heads, units = b * 16, b * 16
        assert (split(b) == 1) == (kv_heads > share and units <= 188), b
    base["bottom_right"] = False
    assert split(1) == 1


def _sm120_paged_thd_d256_graph_facts(mask, b=1, s_kv=8192, h=32, kh=8, d=256, page=16):
    """Facts of a one-row THD D256 graph over paged K/V as the analyzer reads them, on an SM120 part."""
    from cudnn.sdpa.graph_analyzer import analyze

    i32, f32 = cudnn.data_type.INT32, cudnn.data_type.FLOAT
    g = cudnn.pygraph(io_data_type=cudnn.data_type.BFLOAT16, intermediate_data_type=f32, compute_data_type=f32)
    pages = -(-s_kv // page)
    q = g.tensor(dim=(b, h, 1, d), stride=(h * d, d, h * d, 1), data_type=cudnn.data_type.BFLOAT16)
    ro, ro_s = (g.tensor(dim=(b + 1, 1, 1, 1), stride=(1, 1, 1, 1), data_type=i32) for _ in range(2))
    q.set_ragged_offset(ro)
    k, v = (g.tensor(dim=(b * pages, kh, page, d), stride=(kh * page * d, page * d, d, 1), data_type=cudnn.data_type.BFLOAT16) for _ in range(2))
    tk, tv = (g.tensor(dim=(b, 1, pages, 1), stride=(pages, pages, 1, 1), data_type=i32) for _ in range(2))
    slq, slk = (g.tensor(dim=(b, 1, 1, 1), stride=(1, 1, 1, 1), data_type=i32) for _ in range(2))
    masks = {"bottom_right": dict(use_causal_mask_bottom_right=True), "top_left": dict(use_causal_mask=True), "none": {}}
    masks["band"] = dict(diagonal_band_right_bound=8, diagonal_alignment=cudnn.diagonal_alignment.TOP_LEFT)
    o, s = g.sdpa(
        q=q,
        k=k,
        v=v,
        generate_stats=True,
        attn_scale=d**-0.5,
        use_padding_mask=True,
        seq_len_q=slq,
        seq_len_kv=slk,
        paged_attention_k_table=tk,
        paged_attention_v_table=tv,
        paged_attention_max_seq_len_kv=s_kv,
        **masks[mask],
    )
    o.set_output(True).set_dim((b, h, 1, d)).set_stride((h * d, d, h * d, 1)).set_ragged_offset(ro)
    s.set_output(True).set_dim((b, h, 1, 1)).set_stride((h, 1, h, 1)).set_data_type(f32).set_ragged_offset(ro_s)
    return replace(analyze(g), device_cc=(12, 0), device_sm_count=188, backend_lead_engine=8)


@pytest.mark.L0
def test_sm120_paged_thd_d256_one_row_without_a_mask_splits_and_leads_like_bottom_right():
    """One query row without a mask is the bottom-right causal row: the D256 THD split and its lead take it as the analyzer reads it,
    and a one-row top-left diagonal or right band, which see only the first keys, stay out (the band even on a packed launch), as do
    a sink, bias or kv_mask."""
    from cudnn.sdpa.fwd.engines import ENGINE_SPECS

    spec = next(s for s in ENGINE_SPECS if s.name == _SM120)
    d256 = next(s for s in ENGINE_SPECS if s.name == "sdpa_fwd_sm120_d256_all_compute")
    seen = {}
    for mask in ("bottom_right", "none", "top_left"):
        facts = _sm120_paged_thd_d256_graph_facts(mask)
        assert facts.thd and facts.s_q == 1 and facts.has_paged_kv, mask
        knobs = heuristics._knob_sets(d256, facts)[0]
        with heuristics.holding_plan(facts, d256, knobs):
            launch = heuristics.planned_launch(facts)
            seen[mask] = (facts.causal, launch.split_kv > 1, placement.place(spec, facts) == placement.LEAD)
    assert seen["none"][0] is False and seen["none"][1:] == seen["bottom_right"][1:] == (True, True), seen
    assert seen["top_left"][1:] == (False, False), seen
    band = _sm120_paged_thd_d256_graph_facts("band", b=16)
    assert band.right_band_widening and not band.causal
    knobs = heuristics._knob_sets(d256, band)[0]
    with heuristics.holding_plan(band, d256, knobs):
        launch = heuristics.planned_launch(band)
        assert (launch.pack_g > 1, launch.split_kv, placement.place(spec, band) == placement.LEAD) == (True, 1, False)
    # An additive bias packs the same launch, which the D256 tile does not serve; the lead and split take neither.
    plain = _sm120_paged_thd_d256_graph_facts("bottom_right", b=16)
    for extra in (dict(has_bias=True), dict(has_kv_mask=True), dict(has_sink=True)):
        facts = replace(plain, **extra)
        knobs = heuristics._knob_sets(d256, facts)[0]
        with heuristics.holding_plan(facts, d256, knobs):
            launch = heuristics.planned_launch(facts)
            assert launch.split_kv == 1 and placement.place(spec, facts) != placement.LEAD, extra


@pytest.mark.L0
def test_sm120_paged_thd_d256_untimed_launches_keep_the_rules_below():
    """Top-left diagonals, unmasked launches past one query row and caches under the split floor neither split nor pack below the
    packing floor, and their one-row queries trail; a packed, unsplit one-row plan leads only from the cache floor and within one
    wave of KV heads."""
    from cudnn.sdpa.fwd.engines import ENGINE_SPECS

    spec = next(s for s in ENGINE_SPECS if s.name == _SM120)
    d256 = next(s for s in ENGINE_SPECS if s.name == "sdpa_fwd_sm120_d256_all_compute")
    base = dict(has_paged_kv=True, page_size=16, device_cc=(12, 0), device_sm_count=188, thd=True, d_qk=256, d_v=256, h_q=32, h_kv=8)
    base.update(backend_lead_engine=8, stats_t=SimpleNamespace(ragged_offset=object()))

    def first(**over):
        facts = _facts(**{**base, **over})
        knobs = heuristics._knob_sets(d256, facts)[0]
        with heuristics.holding_plan(facts, d256, knobs):
            launch = heuristics.planned_launch(facts)
            return launch, placement.place(spec, facts) == placement.LEAD

    masks = (dict(causal=True, bottom_right=False), dict(causal=False, bottom_right=False))
    short = dict(causal=True, bottom_right=True, s_kv=heuristics._SM120_PAGED_THD_D256_SPLIT_MIN_KV // 2)
    for over, s_q, b in itertools.product((*(dict(m, s_kv=32768) for m in masks), short), (1, 4, 16), (1, 4)):
        if s_q == 1 and not over["causal"]:
            continue  # one unmasked row is the bottom-right causal row
        launch, lead = first(**over, s_q=s_q, b=b)
        units = b * 8 * -(-s_q * 4 // 128)
        assert launch.split_kv == 1 and (launch.pack_g > 1) == (units >= heuristics._SM120_THD_PACK_MIN_UNITS), (over, s_q, b)
        assert not (lead and s_q == 1), (over, s_q, b)
    floor = placement.SM120_PAGED_THD_D256_SQ1_PACK_MIN_KV
    # 16 x 8 KV heads fit one wave; 64 x 8 run deeper than the split's waves and also stay packed and unsplit.
    for s_kv, b, leads in ((floor // 2, 16, False), (floor, 16, True), (floor, 64, False), (4 * floor, 64, False)):
        launch, lead = first(causal=True, bottom_right=True, s_q=1, s_kv=s_kv, b=b)
        assert (launch.pack_g > 1, launch.split_kv, lead) == (True, 1, leads), (s_kv, b)


@pytest.mark.L0
@pytest.mark.parametrize("kind", ["A", "FALLBACK"])
def test_propose_ranks_the_sm120_fp8_row_per_its_band_without_the_flag(monkeypatch, kind):
    """The arm is wired into place(): with recommend mocked and the flag deleted, propose puts the row ahead of the backend
    block on a long d128 cache and behind it on a short one."""
    plans = [PlanConfig(_OFFERED[_SM120_FP8], object())]
    monkeypatch.setattr(heuristics, "recommend", Mock(return_value=plans))
    offered = {_SM120_FP8: _OFFERED[_SM120_FP8]}
    values = {**_SM120_FP8_DENSE, **_SM120_FP8_QUANT}
    assert heuristics.propose(kind, _facts(**values), offered) == plans + [BACKEND]
    assert heuristics.propose(kind, _facts(**{**values, "s_q": 512, "s_kv": 512}), offered) == [BACKEND] + plans


def _hnd_pool(h_kv, page_size, d=256):
    from types import SimpleNamespace

    return SimpleNamespace(
        get_stride=lambda: (h_kv * page_size * d, page_size * d, d, 1)
    )  # [pages, H_kv, page, D] head-major: each head's page contiguous (vLLM's cache; measured on the 24/2 chunk)


def _nhd_pool(h_kv, page_size, d=256):
    from types import SimpleNamespace

    return SimpleNamespace(get_stride=lambda: (page_size * h_kv * d, d, h_kv * d, 1))  # [pages, H_kv, page, D] token-major in the page: the band's pool


def _sm107_paged_d256_decode_facts(**over):
    """FlashInfer's cuDNN decode graph shape on cc 10.7: a dense Q over a page pool with the padding mask (per-request KV lengths), no
    mask / sink / Stats (the pool strided as FlashInfer's benchmark strides it: token-major in the page -- the band's pool; the head-major
    pool is the measured twin: the 24/2 chunk)."""
    values = dict(
        b=4,
        h_q=24,
        h_kv=2,
        s_q=1,
        s_kv=8192,
        d_qk=256,
        d_v=256,
        dtype=cudnn.data_type.BFLOAT16,
        causal=False,
        bottom_right=False,
        has_paged_kv=True,
        padded=True,
        page_size=16,
        device_cc=(10, 7),
        device_sm_count=212,
    )
    values.update(over)
    values.setdefault("k_t", _nhd_pool(values["h_kv"], values["page_size"]))
    return _facts(**values)


@pytest.mark.L0
@pytest.mark.parametrize(
    "outside",
    [
        None,
        dict(device_cc=(10, 0)),
        dict(padded=False),  # a paged decode WITHOUT per-request KV lengths: every band cell carried the padding mask -> unmeasured
        dict(s_q=2),  # two query tokens WITHOUT the diagonal: not FlashInfer's MTP graph, unmeasured (the MTP band keys on the diagonal)
        dict(h_q=64, b=4, s_kv=8192),  # group 32 one step below its band (2**16 tokens in flight holds the parity cell)
        dict(h_q=64, page_size=32),  # group 32 at page 32: measured on 24/2 only, not on 64/2
        dict(h_q=4),  # group 2: not measured
        dict(h_q=2),  # MHA: not measured
        dict(h_q=36, h_kv=8),  # a partial group
        dict(d_qk=128, d_v=128),  # the d128 flavor has no paged decode tile on cc 10.7
        dict(dtype=cudnn.data_type.FLOAT),
        dict(wants_stats=True),
        dict(has_sink=True),
        dict(causal=True, bottom_right=True),
        dict(right_band_widening=True, right_bound=8),
        dict(attn_scale_prefolded=True),
        dict(has_epilogue_gate=True),
        dict(page_size=128),
        dict(thd=True),  # ragged queries never ride the dense-Q decode tile
    ],
    ids=[
        "inside",
        "sm100",
        "unpadded",
        "q2_no_diagonal",
        "g32_below_band",
        "g32_page32",
        "g2",
        "mha",
        "partial_group",
        "d128",
        "fp32",
        "stats",
        "sink",
        "causal",
        "right_band",
        "prefolded",
        "gate",
        "page128",
        "thd",
    ],
)
def test_sm107_paged_d256_decode_tile_shard_stays_inside_its_measured_shape(outside):
    """Inside the band the shard's SHAPE is FlashInfer's decode graph on the Rubin d256 decode tile (``engines.d256_decode_tile_selected``
    with the whole group packed; a page pool of a measured page size; no mask / window / sink / Stats / gate); every variant outside it
    keeps the backend first.  The leading cell (24/2, b 32, declared KV 8k = 64 units x 8k) holds for f16, pages 32 / 64, the CUDA-graph
    replay hint, execute-time shape overrides and both in-page pool layouts alike -- the token-major one the band measured (FlashInfer's
    benchmark pool) and the head-major one (each head's page contiguous, vLLM's cache) measured on the 24/2 chunk: the tile faster on every
    in-band cell in both regimes -- so the arm reads no pool stride at all (a pool without readable strides is placed like any other)."""
    from cudnn.sdpa.fwd.engines import ENGINE_SPECS

    spec = next(spec for spec in ENGINE_SPECS if spec.name == "sdpa_fwd_prefill_sm107")
    values = dict(b=32)
    values.update(outside or {})
    assert placement.place(spec, _sm107_paged_d256_decode_facts(**values)) == (placement.TRAIL if outside else placement.LEAD)
    if outside is None:
        assert placement.place(spec, _sm107_paged_d256_decode_facts(b=32, s_q=2, causal=True, bottom_right=True)) == placement.LEAD  # the MTP rows (table)
        # a window leaves the shard: study sm107_window_gaps_20261118 (table) leads windowed paged d256 decode
        assert placement.place(spec, _sm107_paged_d256_decode_facts(b=32, window_left=128, causal=True, bottom_right=True)) == placement.LEAD
        # dense K/V leaves the shard: the dense d256 decode arm leads this cell (64 planned CTAs)
        assert placement.place(spec, _sm107_paged_d256_decode_facts(b=32, has_paged_kv=False, page_size=0, padded=False)) == placement.LEAD
        assert placement.place(spec, _sm107_paged_d256_decode_facts(b=32, h_q=64)) == placement.LEAD  # group 32 inside its band (64 units x 8k)
        # paged bf16 d192 x 128 decode leaves the shard: study sm107_decode_q1_20261226 (table) leads it
        assert placement.place(spec, _sm107_paged_d256_decode_facts(b=32, d_qk=192, d_v=128)) == placement.LEAD
        assert placement.place(spec, _sm107_paged_d256_decode_facts(b=32, h_q=64, dtype=cudnn.data_type.HALF)) == placement.LEAD  # its f16 twin
        assert placement.place(spec, _sm107_paged_d256_decode_facts(b=32, dtype=cudnn.data_type.HALF)) == placement.LEAD
        assert placement.place(spec, _sm107_paged_d256_decode_facts(b=32, page_size=32)) == placement.LEAD
        assert placement.place(spec, _sm107_paged_d256_decode_facts(b=32, page_size=64)) == placement.LEAD
        assert placement.place(spec, _sm107_paged_d256_decode_facts(b=32, cuda_graph_replay=True)) == placement.LEAD
        assert placement.place(spec, _sm107_paged_d256_decode_facts(b=32, shape_overrides=True)) == placement.LEAD
        assert placement.place(spec, _sm107_paged_d256_decode_facts(b=32, k_t=_hnd_pool(2, 16))) == placement.LEAD  # the head-major pool: the 24/2 chunk
        assert placement.place(spec, _sm107_paged_d256_decode_facts(b=32, k_t=None)) == placement.LEAD  # no pool strides to read: the layout is not a key
        assert (
            placement.place(spec, _sm107_paged_d256_decode_facts(h_q=8, h_kv=1, b=64, k_t=_hnd_pool(1, 16))) == placement.LEAD
        )  # one KV head: one in-page order
        assert placement.place(spec, _sm107_paged_d256_decode_facts(h_q=8, h_kv=1, b=64, k_t=_nhd_pool(1, 16))) == placement.LEAD


def _sm107_paged_facts(**over):
    from types import SimpleNamespace

    base = dict(
        b=3,
        h_q=8,
        h_kv=2,
        s_q=864,
        s_kv=16384,
        d_qk=128,
        d_v=128,
        dtype=cudnn.data_type.BFLOAT16,
        causal=True,
        bottom_right=True,
        thd=True,
        padded=True,
        has_paged_kv=True,
        page_size=16,
        k_t=SimpleNamespace(get_stride=lambda: (8192, 4096, 256, 1)),
        max_total_seq_len_q=3 * 864,
        device_cc=(10, 7),
        device_sm_count=216,
    )
    base.update(over)
    return _facts(**base)


@pytest.mark.L0
def test_sm100_fp8_sink_lead_follows_the_proposed_split():
    """Below 32 KV units the whole-cache d64 FP8 sink graph leads only on a split plan: a proposal that runs it unsplit
    (mode B's fallback knobs) keeps the backend first."""
    facts = _facts(**{**_SM107_FP8_QUANT, "dtype_o": cudnn.data_type.FP8_E4M3, "device_sm_count": 148}, d_qk=64, d_v=64, has_sink=True, s_q=4, s_kv=32768)
    lead = heuristics.propose("A", facts, _OFFERED)[0]
    assert not is_backend_block(lead) and (lead.knobs.split_kv or 1) >= 2, lead
    plans = heuristics.propose("B", facts, _OFFERED)
    assert is_backend_block(plans[0]) and all((p.knobs.split_kv or 1) == 1 for p in plans if not is_backend_block(p)), plans


@pytest.mark.L0
def test_sm107_fp8_sink_lead_follows_the_proposed_split():
    """cc 10.7: below 32 KV units the single-query d64 FP8 sink graph leads only on a split plan; mode B's unsplit fallback
    knobs keep the backend first."""
    quant = {**_SM107_FP8_QUANT, "dtype_o": cudnn.data_type.FP8_E4M3}
    facts = _facts(**quant, device_cc=(10, 7), d_qk=64, d_v=64, has_sink=True, s_q=1, s_kv=131072, causal=False, bottom_right=False)
    lead = heuristics.propose("A", facts, _OFFERED)[0]
    assert not is_backend_block(lead) and (lead.knobs.split_kv or 1) >= 2, lead
    assert is_backend_block(heuristics.propose("B", facts, _OFFERED)[0])


@pytest.mark.L0
def test_sm90_mla_decode_leads_exactly_where_engine_20540_serves_it():
    """SM90 (576, 512) MLA decode, paged or dense K/V, leads exactly on the graphs engine 20540 admits (study sm90_mla_decode_20261201), and
    every planned knob set is admissible with its split partials under the SM90 element limit."""
    import itertools

    from cudnn.sdpa.fwd.engines import mismatch, sm100_legacy_policy_spec, sm90_wide_head_mismatch

    spec = sm100_legacy_policy_spec("sdpa_fwd_prefill_sm90")
    mla = dict(d_qk=576, d_v=512, padded=True, device_cc=(9, 0), device_sm_count=132)
    served = 0
    for h_q, h_kv, s_q, page, b, s_kv in itertools.product((8, 12, 32, 96, 128), (1, 2), (1, 4, 9), (0, 32, 64), (1, 128), (37, 131072)):
        causal = s_q > 1
        paged = dict(has_paged_kv=True, page_size=page) if page else {}
        facts = _facts(h_q=h_q, h_kv=h_kv, s_q=s_q, b=b, s_kv=s_kv, causal=causal, bottom_right=causal, **paged, **mla)
        admitted = sm90_wide_head_mismatch(facts) is None
        assert (placement.place(spec, facts) == placement.LEAD) == admitted, facts
        if admitted:
            served += 1
            for knobs in heuristics._knob_sets(spec, facts):
                assert mismatch(spec.capabilities, facts, knobs) is None, (facts, knobs)
                assert b * h_q * s_q * (knobs.split_kv or 1) * 512 < heuristics._SM90_SPLIT_PARTIAL_ELEMENTS_LIMIT
    assert served


@pytest.mark.L0
def test_square_causal_places_the_same_from_either_corner():
    """A square causal mask covers the same tiles anchored top-left or bottom-right, so both get one verdict."""
    from cudnn.sdpa.fwd.engines import ENGINE_SPECS

    spec = next(s for s in ENGINE_SPECS if s.name == "sdpa_fwd_prefill_sm100")
    place = lambda **over: placement.place(spec, _sm107_paged_facts(**{"device_cc": (10, 0), "device_sm_count": 148, **over}))
    paged_d512 = dict(h_q=64, h_kv=1, d_qk=512, d_v=512, page_size=64, max_total_seq_len_q=None)
    for over in (dict(paged_d512, s_q=2048, s_kv=2048), dict(paged_d512, s_q=8192, s_kv=8192), dict(h_q=32, h_kv=2, s_q=4096, s_kv=4096)):
        assert place(bottom_right=False, **over) == place(bottom_right=True, **over), over
    assert place(bottom_right=False, s_q=8192, s_kv=8192, **paged_d512) == placement.LEAD


@pytest.mark.L0
@pytest.mark.parametrize(
    "over, want",
    [
        pytest.param(dict(h_q=32, h_kv=8, s_q=2048, s_kv=1024), placement.TRAIL, id="bottom-right-sq-over-skv"),
    ],
)
def test_sm90_d128_declined_graphs_trail(monkeypatch, over, want):
    """A d128 graph the D128 template declines runs the 64 x 64 tile, which no study of these classes timed: the backend
    stays first. Default placement: the FROST flag unset in the body (Rule S12)."""
    monkeypatch.delenv("CUDNN_FRONTEND_ENABLE_FROST_ENGINES", raising=False)
    from cudnn.sdpa.fwd.engines import ENGINE_SPECS

    spec = next(s for s in ENGINE_SPECS if s.name == "sdpa_fwd_sm90_f16_three_wg")
    shape = dict(b=8, d_qk=128, d_v=128, dtype=cudnn.data_type.BFLOAT16, device_cc=(9, 0), device_sm_count=132, causal=True, bottom_right=True)
    assert placement.place(spec, _facts(**{**shape, **over})) == want


@pytest.mark.L0
def test_sm90_bounded_thd_lists_the_multi_q_owner_and_leads_loose_declarations_behind_engine_9(monkeypatch):
    """A THD graph with shape overrides gets the SM90 multi-Q owner listed; it leads once the declared batch reaches the threshold
    behind the backend engine that pays per declared batch entry, and is monotone in the declared batch."""
    owner = "sdpa_fwd_sm90_d128_multi_q"
    offered = {owner: _OFFERED[owner]}
    graph = dict(h_q=32, h_kv=8, s_q=1024, s_kv=1024, thd=True, padded=True, shape_overrides=True, device_cc=(9, 0), device_sm_count=132)
    lead_b = placement.SM90_THD_OVERRIDE_LEAD_MIN_DECL_B

    def order(b, engine):
        plans = heuristics.propose("A", _facts(b=b, backend_lead_engine=engine, **graph), offered)
        assert [p.engine_id for p in plans if not is_backend_block(p)] == [_OFFERED[owner]], plans
        return is_backend_block(plans[-1])

    monkeypatch.setattr(cudnn, "backend_version", lambda: placement.SM90_THD_OVERRIDE_ENG8_BACKENDS[1])
    leads = [order(b, 9) for b in (1, lead_b // 2, lead_b - 1, lead_b, 4 * lead_b)]
    assert leads == sorted(leads) and leads[-1] and not leads[0]
    assert order(lead_b - 1, 9) is False and order(lead_b, 9) is True
    assert order(4 * lead_b, 8) is False
    assert heuristics.propose("A", _facts(b=4 * lead_b, backend_lead_engine=9, **{**graph, "shape_overrides": False}), offered) == []


@pytest.mark.L0
def test_sm90_bounded_thd_leads_a_loose_kv_declaration_at_any_declared_batch(monkeypatch):
    """Behind engine 9 the multi-Q owner leads a THD override graph whose declared KV cache reaches the threshold, below the
    declared-batch threshold too; the lead is monotone in the declared KV."""
    owner = "sdpa_fwd_sm90_d128_multi_q"
    offered = {owner: _OFFERED[owner]}
    graph = dict(h_q=32, h_kv=8, s_q=128, thd=True, padded=True, shape_overrides=True, device_cc=(9, 0), device_sm_count=132)
    kv = placement.SM90_THD_OVERRIDE_LEAD_MIN_DECL_KV
    monkeypatch.setattr(cudnn, "backend_version", lambda: placement.SM90_THD_OVERRIDE_ENG8_BACKENDS[1])

    def leads(b, s_kv):
        plans = heuristics.propose("A", _facts(b=b, s_kv=s_kv, backend_lead_engine=9, **graph), offered)
        return bool(plans) and is_backend_block(plans[-1])

    for b in (1, 8, placement.SM90_THD_OVERRIDE_LEAD_MIN_DECL_B - 1):
        order = [leads(b, s) for s in (1024, kv // 2, kv - 1, kv, 2 * kv)]
        assert order == sorted(order) and order[-1] and not order[0], (b, order)


@pytest.mark.L0
def test_sm90_bounded_thd_leads_a_chunked_declaration_and_leaves_squares_behind_engine_9(monkeypatch):
    """Behind engine 9, below the declared-batch threshold, the multi-Q owner leads a tight THD override graph whose declared KV is
    many times its declared S_q, up to the declared S_q the rule was timed at, and leaves square declarations to the backend; the
    lead is monotone in the declared KV."""
    owner = "sdpa_fwd_sm90_d128_multi_q"
    offered = {owner: _OFFERED[owner]}
    graph = dict(h_q=32, h_kv=8, thd=True, padded=True, shape_overrides=True, device_cc=(9, 0), device_sm_count=132)
    per_q = placement.SM90_THD_OVERRIDE_LEAD_MIN_DECL_KV_PER_Q
    max_q = placement.SM90_THD_OVERRIDE_CHUNK_MAX_DECL_S_Q
    monkeypatch.setattr(cudnn, "backend_version", lambda: placement.SM90_THD_OVERRIDE_ENG8_BACKENDS[1])

    def leads(b, s_q, s_kv, engine=9):
        plans = heuristics.propose("A", _facts(b=b, s_q=s_q, s_kv=s_kv, backend_lead_engine=engine, **graph), offered)
        return bool(plans) and is_backend_block(plans[-1])

    for b in (1, 32, placement.SM90_THD_OVERRIDE_LEAD_MIN_DECL_B - 1):
        for s_q in (16, max_q):
            order = [leads(b, s_q, s) for s in (s_q, per_q * s_q // 2, per_q * s_q - 1, per_q * s_q, 2 * per_q * s_q)]
            assert order == sorted(order) and order[-1] and not order[0], (b, s_q, order)
        assert not any(leads(b, s_q, 2 * per_q * s_q) for s_q in (max_q + 1, 4 * max_q))
        assert not any(leads(b, s, s) for s in (64, 1024, 4096))
    assert not leads(1, 128, per_q * 128, engine=8)


@pytest.mark.L0
@pytest.mark.parametrize("h_q, h_kv", [(32, 8), (32, 32), (64, 8)])
@pytest.mark.parametrize("s_q", [1, 128])
def test_sm100_bounded_thd_decode_and_short_q_lead_at_any_declared_batch(h_q, h_kv, s_q):
    """FlashInfer's THD override form on B200 (no total-Q bound, declared S_kv 65536) declared at a decode or short-Q extent runs
    a FROST plan first whatever the declared batch, ahead of the backend's engine 10."""
    from cudnn.sdpa.fwd.engines import ENGINE_SPECS

    graph = dict(h_q=h_q, h_kv=h_kv, s_q=s_q, s_kv=65536, thd=True, padded=True, shape_overrides=True, backend_lead_engine=10)

    def frost_first(b, **over):
        plans = heuristics.propose("A", _facts(b=b, **{**graph, **over}), _OFFERED)
        return bool(plans) and not is_backend_block(plans[0])

    assert all(frost_first(b) for b in (1, 8, 32, 128, 4096))
    quantized = [spec for spec in ENGINE_SPECS if spec.capabilities.sm_lo == 100 and (spec.capabilities.is_fp8 or spec.capabilities.is_mxfp8)]
    assert quantized and all(placement.place(spec, _facts(b=8, **graph)) == placement.TRAIL for spec in quantized)


@pytest.mark.L0
@pytest.mark.parametrize("b", [1, 64, 4096])
@pytest.mark.parametrize("engine", [8, 9])
@pytest.mark.parametrize("causal", [False, True])
def test_sm90_bounded_dense_d128_leads_on_the_multi_q_owner(b, engine, causal):
    """A dense D128 graph with shape overrides runs FROST's multi-Q owner ahead of the backend whatever the declaration: the
    backend's dense override engines read or write past the live extent. Paged K/V and fixed graphs keep their own rules."""
    owner = "sdpa_fwd_sm90_d128_multi_q"

    class _Bshd:
        def __init__(self, h, s):
            self.dim, self.stride = [b, h, s, 128], [s * h * 128, 128, h * 128, 1]

        def get_dim(self):
            return self.dim

        def get_stride(self):
            return self.stride

        def get_data_type(self):
            return cudnn.data_type.BFLOAT16

    operands = dict(q_t=_Bshd(32, 1024), k_t=_Bshd(8, 1024), v_t=_Bshd(8, 1024), o_t=_Bshd(32, 1024))
    graph = dict(
        b=b,
        h_q=32,
        h_kv=8,
        s_q=1024,
        s_kv=1024,
        causal=causal,
        bottom_right=causal,
        device_cc=(9, 0),
        device_sm_count=132,
        backend_lead_engine=engine,
        **operands,
    )
    plans = heuristics.propose("A", _facts(shape_overrides=True, **graph), _OFFERED)
    frost = [p.engine_id for p in plans if not is_backend_block(p)]
    assert frost and frost[0] == _OFFERED[owner], plans
    assert is_backend_block(plans[-1]) and not any(is_backend_block(p) for p in plans[:-1]), plans
    offered = {owner: _OFFERED[owner]}
    paged = heuristics.propose("A", _facts(shape_overrides=True, has_paged_kv=True, **graph), offered)
    assert _OFFERED[owner] not in [p.engine_id for p in paged if not is_backend_block(p)], paged


@pytest.mark.L0
@pytest.mark.parametrize("b, s_q, s_kv, split", [(32, 2, 8192, False), (8, 8, 8192, True), (1, 32, 16384, True)])
def test_sm90_bounded_dense_short_q_declaration_proposes_three_wg_packgqa_first(b, s_q, s_kv, split):
    """A dense D128 GQA graph with shape overrides declared at a decode or short-Q extent takes the declaration's fixed-shape
    candidate order: the three-warpgroup owner's PackGQA plan (split or not) in NATURAL order first, the multi-Q owner still a candidate."""
    three_wg, multi_q = "sdpa_fwd_sm90_f16_three_wg", "sdpa_fwd_sm90_d128_multi_q"

    class _Bshd:
        def __init__(self, h, s):
            self.dim, self.stride = [b, h, s, 128], [s * h * 128, 128, h * 128, 1]

        def get_dim(self):
            return self.dim

        def get_stride(self):
            return self.stride

        def get_data_type(self):
            return cudnn.data_type.BFLOAT16

    operands = dict(q_t=_Bshd(32, s_q), k_t=_Bshd(8, s_kv), v_t=_Bshd(8, s_kv), o_t=_Bshd(32, s_q))
    graph = dict(b=b, h_q=32, h_kv=8, s_q=s_q, s_kv=s_kv, causal=True, bottom_right=True, device_cc=(9, 0), device_sm_count=132, **operands)
    facts = _facts(shape_overrides=True, **graph)
    plans = heuristics.propose("A", facts, _OFFERED)
    frost = [p for p in plans if not is_backend_block(p)]
    assert frost and frost[0].engine_id == _OFFERED[three_wg], plans
    assert frost[0].knobs.pack_gqa and frost[0].knobs.sched_policy == 0, frost[0]
    assert _OFFERED[multi_q] in [p.engine_id for p in frost], plans
    if split:
        # The bounded three-warpgroup split binds the live S_q, so a run shorter than the declaration keeps it.
        recommended = heuristics.recommend("A", facts, _OFFERED)
        assert any(p.engine_id == _OFFERED[three_wg] and (p.knobs.split_kv or 1) > 1 for p in recommended), recommended


@pytest.mark.L0
@pytest.mark.parametrize("engine", [8, 9])
def test_sm90_bounded_thd_leads_behind_engine_8_only_on_the_listed_backends(monkeypatch, engine):
    """Behind engine 8 the multi-Q owner leads bounded THD at every declared batch, only on the backend versions the interim
    names; elsewhere, and behind engine 9, the declared-batch rule above decides."""
    owner = "sdpa_fwd_sm90_d128_multi_q"
    offered = {owner: _OFFERED[owner]}
    graph = dict(h_q=32, h_kv=8, s_q=1024, s_kv=1024, thd=True, padded=True, shape_overrides=True, device_cc=(9, 0), device_sm_count=132)
    lo, hi = placement.SM90_THD_OVERRIDE_ENG8_BACKENDS
    small = placement.SM90_THD_OVERRIDE_LEAD_MIN_DECL_B - 1

    def leads(version, b, **over):
        monkeypatch.setattr(cudnn, "backend_version", lambda: version)
        plans = heuristics.propose("A", _facts(b=b, backend_lead_engine=engine, **{**graph, **over}), offered)
        return bool(plans) and is_backend_block(plans[-1])

    inside = [leads(v, b) for v in (lo, hi - 1) for b in (1, small)]
    assert all(inside) if engine == 8 else not any(inside)
    assert not any(leads(v, b) for v in (lo - 1, hi) for b in (1, small))
    assert not leads(lo, 1, shape_overrides=False)


@pytest.mark.L0
@pytest.mark.parametrize(
    "version, fixed_in, over, want",
    [
        pytest.param(92801, None, {}, placement.LEAD, id="guarded-backend-leads"),
        pytest.param(92801, None, dict(has_score_sum_exp=False), placement.LEAD, id="max-only-leads"),
        pytest.param(93000, 92900, {}, placement.TRAIL, id="fixed-backend-flips-back"),
        pytest.param(91900, None, {}, placement.TRAIL, id="before-the-regression"),
        pytest.param(92801, None, dict(has_score_max=False, has_score_sum_exp=False), placement.TRAIL, id="stats-only-unchanged"),
    ],
)
def test_sm90_ragged_score_graph_leads_only_while_the_backend_plan_is_guarded_off(monkeypatch, version, fixed_in, over, want):
    """FROST's SM90 body leads a ragged score-output graph exactly while ``backend_guard`` keeps the backend's SM90 plan off it
    (NVIDIA/cudnn-frontend#3085); the backend leads again once a fixed build is recorded."""
    from cudnn.sdpa.fwd import backend_guard
    from cudnn.sdpa.fwd.engines import sm100_legacy_policy_spec

    monkeypatch.setattr(cudnn, "backend_version", lambda: version)
    monkeypatch.setattr(backend_guard, "SM90_RAGGED_SCORE_NVRTC_FIXED_IN", fixed_in)
    spec = sm100_legacy_policy_spec("sdpa_fwd_prefill_sm90")
    graph = dict(
        b=2, h_q=4, h_kv=4, s_q=8192, s_kv=8192, d_qk=192, d_v=128, thd=True, padded=True, has_score_max=True, has_score_sum_exp=True,
        device_cc=(9, 0), device_sm_count=132,
    )  # fmt: skip
    facts = _facts(**{**graph, **over})
    assert placement.place(spec, facts) == want


@pytest.mark.L0
def test_sm90_paged_thd_packed_domain_packs_splits_and_places():
    """SM90 paged THD causal graphs on D 64 / 128 / 256 with groups 4 / 8 / 16 pack and take the SM90 split model; a group of up to 16
    that does not divide the 64-row tile packs whole and splits below 64 query rows, and past that only while the packed launch fits
    one wave; MHA keeps the unpacked, unsplit plan. Placement properties: queries of up to 64 rows lead whatever the backend; behind a backend engine that
    runs D256 fast, the D256 verdict is monotone in the share of that engine's launched tile capacity doing useful work (leads below
    some share, trails above); behind any other backend lead, or none, D256 keeps the packed body."""
    from cudnn.sdpa.fwd.engines import ENGINE_SPECS, mismatch, sm100_legacy_policy_spec

    row = sm100_legacy_policy_spec("sdpa_fwd_prefill_sm90")
    engine = next(s for s in ENGINE_SPECS if s.name == "sdpa_fwd_sm90_f16_three_wg")
    f = lambda **over: _sm107_paged_facts(
        **{**dict(b=4, h_q=8, h_kv=1, s_q=16, s_kv=65536, max_total_seq_len_q=64, device_cc=(9, 0), device_sm_count=132), **over}
    )

    def first(x):
        return next(k for k in heuristics._knob_sets(engine, x) if mismatch(engine.capabilities, x, k) is None)

    short = f()
    assert heuristics._sm90_paged_thd_packed(row.capabilities, short)
    assert first(short).pack_gqa is True and first(short).split_kv > 1
    fast = next(iter(placement.SM90_PAGED_THD_D256_FAST_BACKEND_ENGINES))
    lengths = (16, 32, 64, 65, 96, 128, 160, 192, 256, 512, 2048)
    by_use = []
    for (h_q, h_kv), b, s_kv in itertools.product(((8, 2), (16, 4), (32, 4), (32, 2)), (1, 2, 4, 16), (8192, 65536)):
        for d in (64, 128, 256):
            for q in lengths:
                at = lambda engine: placement.place(
                    row, f(d_qk=d, d_v=d, h_q=h_q, h_kv=h_kv, b=b, s_kv=s_kv, s_q=q, max_total_seq_len_q=4 * q, backend_lead_engine=engine)
                )
                cell = f"D{d} {h_q}/{h_kv} b{b} {s_kv} keys {q} rows"
                if q <= 64:
                    assert all(at(e) == placement.LEAD for e in (None, 8, fast)), f"{cell}: a query of up to 64 rows trails"
                if d == 256:
                    assert at(None) == placement.LEAD and at(8) == placement.LEAD, f"{cell}: D256 trails a backend not measured fast"
                    x = placement._sm90_backend_tile_use(f(d_qk=d, d_v=d, h_q=h_q, h_kv=h_kv, b=b, s_kv=s_kv, s_q=q))
                    by_use.append((x, at(fast) == placement.LEAD, cell))
    by_use.sort()
    first_trail = next((i for i, (_, lead, _) in enumerate(by_use) if not lead), len(by_use))
    assert all(not lead for _, lead, _ in by_use[first_trail:]), [c for _, lead, c in by_use[first_trail:] if lead][:3]
    # A backend grid of full tiles in (nearly) full waves leaves the packed body nothing to win back.
    full = [(lead, c) for x, lead, c in by_use if x >= 0.9]
    assert full and not any(lead for lead, _ in full), [c for lead, c in full if lead][:3]
    for h_q, h_kv in ((40, 8), (24, 8)):  # groups 5, 3 past decode
        x = f(h_q=h_q, h_kv=h_kv, s_q=32, max_total_seq_len_q=128)
        assert heuristics._sm90_paged_thd_packed(row.capabilities, x)
        assert first(x).pack_gqa is True and first(x).split_kv > 1
    for b in (1, 2, 4, 8, 16):  # group 3 at 128 rows: 21 tokens per tile, 7 tiles x 8 packed heads x b CTAs before the split
        x = f(h_q=24, h_kv=8, b=b, s_q=128, max_total_seq_len_q=128 * b)
        assert heuristics._sm90_paged_thd_packed(row.capabilities, x) == (7 * 8 * b < 132), b
    mha = f(h_q=16, h_kv=16, s_q=32, max_total_seq_len_q=128)
    assert not heuristics._sm90_paged_thd_packed(row.capabilities, mha)
    assert first(mha).pack_gqa is not True and first(mha).split_kv in (None, 1)


@pytest.mark.L0
def test_sm120_paged_thd_split_proposed_and_admitted():
    """SM120 THD queries over paged K/V: an underfilled short-Q launch on the general tile leads with an admitted split that fills
    one wave without spilling a tail; a launch already several waves deep, windows and sinks stay unsplit."""
    from cudnn.sdpa.fwd.engines import ENGINE_SPECS, mismatch
    from cudnn.sdpa.fwd.kernels.sm120.half_exact_contract import GENERAL

    row = next(s for s in ENGINE_SPECS if s.name == GENERAL)
    f = lambda **over: _sm107_paged_facts(
        **{**dict(b=1, h_q=16, h_kv=16, s_q=8, s_kv=8192, max_total_seq_len_q=8, device_cc=(12, 0), device_sm_count=188), **over}
    )

    def first(row, x):
        return next(k for k in heuristics._knob_sets(row, x) if mismatch(row.capabilities, x, k) is None)

    under = (
        f(),
        f(d_qk=64, d_v=64),
        f(causal=False, bottom_right=False),
        f(h_q=64, h_kv=8, s_q=2, max_total_seq_len_q=2),
        f(b=3, h_q=24, h_kv=8, s_q=48, max_total_seq_len_q=48, s_kv=3000),  # no power of two fills the wave
    )
    for x in under:
        k = first(row, x)
        g = x.h_q // x.h_kv if k.pack_gqa else 1
        ctas = x.b * (x.h_q // g) * -(-x.s_q * g // 128) * (k.split_kv or 1)
        assert k.split_kv > 1 and ctas <= 188 < 2 * ctas, (x, k)
    assert (first(row, f(b=64, max_total_seq_len_q=512)).split_kv or 1) == 1  # 1024 unsplit units: past five waves
    for x in (f(window_left=1024), f(has_sink=True), f(stats_t=SimpleNamespace(ragged_offset=None))):
        assert first(row, x).split_kv in (None, 1), x


@pytest.mark.L0
def test_sm90_paged_thd_decode_splits_and_places():
    """Study sm90_paged_thd_decode_20261201: SM90 THD-Q paged decode / MTP (S_q <= 16) of any group, causal or mask-free, takes
    the SM90 split model (packed where the group divides the 64-row tile or packs whole) and leads ahead of the padded-Q paged table, except
    single-row and unpacked graphs past one wave of unsplit CTAs. One cell per class."""
    from cudnn.sdpa.fwd.engines import ENGINE_SPECS, mismatch, sm100_legacy_policy_spec

    row = sm100_legacy_policy_spec("sdpa_fwd_prefill_sm90")
    engine = next(s for s in ENGINE_SPECS if s.name == "sdpa_fwd_sm90_f16_three_wg")
    f = lambda **over: _sm107_paged_facts(
        **{**dict(b=1, h_q=32, h_kv=8, s_q=1, s_kv=32768, max_total_seq_len_q=1, device_cc=(9, 0), device_sm_count=132), **over}
    )

    def first(x):
        return next(k for k in heuristics._knob_sets(engine, x) if mismatch(engine.capabilities, x, k) is None)

    for x in (f(), f(causal=False, bottom_right=False), f(d_qk=64, d_v=64, s_q=16, max_total_seq_len_q=16)):  # GQA decode, mask-free, D64 MTP
        assert first(x).pack_gqa is True and first(x).split_kv > 1
        assert placement.place(row, x) == placement.LEAD
    mha = f(h_q=16, h_kv=16, s_q=4, max_total_seq_len_q=4)
    assert first(mha).pack_gqa is not True and first(mha).split_kv > 1
    assert placement.place(row, mha) == placement.LEAD
    g5_mtp = f(h_q=40, h_kv=8, s_q=4, max_total_seq_len_q=4)  # group 5 MTP: the three-WG body packs it whole
    assert heuristics._sm90_paged_thd_packed(row.capabilities, g5_mtp) and first(g5_mtp).pack_gqa is True
    assert placement.place(row, g5_mtp) == placement.LEAD
    g5_single = f(h_q=40, h_kv=8)  # group 5 single row: packed whole as well
    assert first(g5_single).pack_gqa is True and placement.place(row, g5_single) == placement.LEAD
    wide = f(b=64, s_kv=4096, max_total_seq_len_q=64)  # 512 unsplit CTAs
    assert placement.place(row, wide) == placement.TRAIL
    assert first(wide).split_kv in (None, 1)
    # Windows (left or right) and sinks stay outside both studies: unpacked, unsplit and behind the backend, decode and prefill alike.
    right = dict(causal=False, right_band_widening=True, right_bound=8, max_total_seq_len_q=4, s_q=4)
    for x in (
        f(window_left=1024),
        f(has_sink=True),
        f(**right),
        f(s_q=64, max_total_seq_len_q=64, window_left=1024),
        f(s_q=64, max_total_seq_len_q=64, has_sink=True),
    ):
        assert first(x).pack_gqa is not True and first(x).split_kv in (None, 1)
        assert placement.place(row, x) == placement.TRAIL


def _native_d128_split_binding() -> bool:
    return getattr(cudnn._pybind_module._SdpaThdBinder, "supports_nonpaged_d128_packed_split", False)


@pytest.mark.L0
@pytest.mark.parametrize("cc,sms,s_q", [((10, 0), 148, 768), ((10, 3), 148, 768), ((10, 3), 152, 768), ((10, 3), 152, 800)])
def test_sm100_thd_split_keeps_its_lead_apart_from_the_packed_class(cc, sms, s_q):
    """A nonpaged THD GQA graph the SM100 row splits over KV keys apart from the unsplit packed class and keeps the split lead."""
    from cudnn.sdpa import placement_table
    from cudnn.sdpa.fwd.engines import ENGINE_SPECS

    row = next(s for s in ENGINE_SPECS if s.name == _SM100)

    def f(**over):
        return _facts(**dict(dict(h_q=24, h_kv=3, s_q=s_q, s_kv=8192, thd=True, causal=False, bottom_right=False, device_cc=cc, device_sm_count=sms), **over))

    if not _native_d128_split_binding():
        pytest.skip("this backend binding does not offer the native nonpaged split")
    split = f()
    assert heuristics.nonpaged_thd_split_choice(heuristics.sm100_legacy_policy_spec().capabilities, split)[0] > 1
    assert placement_table.class_key(_SM100, split)[8] == "gqa_split"
    assert placement.place(row, split) == placement.LEAD
    unsplit = f(s_kv=2048)
    assert heuristics.nonpaged_thd_split_choice(heuristics.sm100_legacy_policy_spec().capabilities, unsplit)[0] == 1
    assert placement_table.class_key(_SM100, unsplit)[8] == "gqa"
    assert placement.place(row, unsplit) == placement.LEAD


@pytest.mark.L0
@pytest.mark.parametrize("cc", [(10, 0), (10, 3)])
@pytest.mark.parametrize(
    "feature", [pytest.param(dict(right_band_widening=True, right_bound=64), id="right-band"), pytest.param(dict(has_sink=True), id="sink")]
)
def test_sm100_short_thd_pack_first_requires_plain_attention(cc, feature):
    """A backend-first graph can still run its first FROST proposal on fallback."""

    def first_pack(**extra):
        facts = _facts(h_q=32, h_kv=4, s_q=256, s_kv=256, thd=True, causal=False, bottom_right=False, device_cc=cc, **extra)
        return next(p.knobs.pack_gqa for p in heuristics.propose("A", facts, _OFFERED) if p.knobs is not None)

    assert first_pack() is True
    assert first_pack(**feature) is False


@pytest.mark.L0
def test_sm100_thd_pack_first_leaves_split_graphs_alone():
    """PACK_GQA-first for mask-free THD GQA applies to unsplit graphs only, at any length."""
    caps = heuristics.sm100_legacy_policy_spec().capabilities
    for s_q in (256, 16384):
        assert heuristics._sm100_mask_free_thd_pack(caps, _facts(h_q=24, h_kv=3, s_q=s_q, s_kv=s_q, thd=True, causal=False, bottom_right=False))
    if not _native_d128_split_binding():
        pytest.skip("this backend binding does not offer the native nonpaged split")
    split = _facts(h_q=24, h_kv=3, s_q=256, s_kv=8192, thd=True, causal=False, bottom_right=False)
    assert heuristics.nonpaged_thd_split_choice(caps, split)[0] > 1
    assert not heuristics._sm100_mask_free_thd_pack(caps, split)


@pytest.mark.L0
@pytest.mark.parametrize("cc", [(10, 0), (10, 3)])
@pytest.mark.parametrize("bounded", [False, True])
def test_sm100_thd_mask_free_gqa_places_by_packability_not_length(cc, bounded):
    """Mask-free nonpaged THD GQA on SM100: a group the row packs (whole or in part) leads with a packed plan first from S 512
    up, exact or under a declared envelope; a group it cannot pack keys `gqa_unpacked` and trails."""
    from cudnn.sdpa import placement_table
    from cudnn.sdpa.fwd.engines import ENGINE_SPECS

    row = next(s for s in ENGINE_SPECS if s.name == _SM100)

    def f(h_q, s):
        return _facts(h_q=h_q, h_kv=8, s_q=s, s_kv=s, b=4, thd=True, causal=False, bottom_right=False, device_cc=cc, shape_overrides=bounded)

    for s in (512, 4096, 65536):
        for h_q in (24, 32, 40, 48, 56, 64):
            x = f(h_q, s)
            if heuristics.nonpaged_thd_split_choice(heuristics.sm100_legacy_policy_spec().capabilities, x)[0] > 1:
                continue
            assert placement_table.class_key(_SM100, x)[8] == "gqa"
            assert placement.place(row, x) == placement.LEAD
            assert heuristics._pack_gqa_points(heuristics.sm100_legacy_policy_spec().capabilities, x, 128)[0] is True
        unpackable = f(8 * 129, s)
        assert placement_table.class_key(_SM100, unpackable)[8] == "gqa_unpacked"
        assert placement.place(row, unpackable) == placement.TRAIL


@pytest.mark.L0
@pytest.mark.parametrize("cc", [(10, 0), (10, 3)])
def test_sm100_paged_window_prefill_keys_a_group_off_the_tile_as_unpacked(cc):
    """Windowed paged d128 GQA prefill on SM100 / SM103: a group the 128-row tile does not divide keys `gqa_unpacked` even when
    the row packs it whole with dead tail rows, since the packed class was fit on dividing groups only; a dividing group keys `gqa`."""
    from cudnn.sdpa import placement_table

    def f(h_q, h_kv):
        return _facts(b=1, h_q=h_q, h_kv=h_kv, s_q=1024, s_kv=131072, has_paged_kv=True, page_size=16, padded=True, thd=True, window_left=512, device_cc=cc)

    for h_q, h_kv in ((72, 8), (80, 8), (96, 8), (24, 8), (40, 8)):
        assert placement_table.class_key(_SM100, f(h_q, h_kv))[8] == "gqa_unpacked", (h_q, h_kv)
    for h_q, h_kv in ((32, 8), (64, 8), (128, 8)):
        assert placement_table.class_key(_SM100, f(h_q, h_kv))[8] == "gqa", (h_q, h_kv)


@pytest.mark.L0
@pytest.mark.parametrize("cc", [(10, 0), (10, 3)])
@pytest.mark.parametrize("s_q", [8, 25, 26, 128, 2048])
def test_sm100_thd_mask_free_class_follows_the_first_candidates_packing(cc, s_q):
    """The class reads the row's first FROST candidate: a group 5 graph whose short Q fits one tile (where single-Q could pack
    the whole group) still runs an unpacked multi-Q first, so it keys `gqa_unpacked`, and no unpacked FROST plan leads."""
    from cudnn.sdpa import placement_table
    from cudnn.engines.manifest import MANIFEST

    offered = next(f for f in MANIFEST if f.name == "frost_sdpa_fwd").offered_ids()
    x = _facts(b=32, h_q=40, h_kv=8, s_q=s_q, s_kv=2048, thd=True, causal=False, bottom_right=False, device_cc=cc)
    plans = heuristics.propose("A", x, offered)
    first = next(p for p in plans if not is_backend_block(p))
    if first.knobs.pack_gqa is not True:
        assert placement_table.class_key(_SM100, x)[8] != "gqa"
        assert is_backend_block(plans[0])


@pytest.mark.L0
@pytest.mark.parametrize("cc", [(10, 0), (10, 3)])
def test_sm100_thd_mask_free_bounded_short_q_keeps_its_own_phase(cc):
    """A declared envelope of at most 128 query rows keys `prefill_short_q`, which the packed study did not time: it keeps the
    backend, while 129 rows lead like any longer envelope."""
    from cudnn.sdpa import placement_table
    from cudnn.sdpa.fwd.engines import ENGINE_SPECS

    row = next(s for s in ENGINE_SPECS if s.name == _SM100)

    def f(s):
        return _facts(b=4, h_q=32, h_kv=8, s_q=s, s_kv=s, thd=True, causal=False, bottom_right=False, device_cc=cc, shape_overrides=True)

    assert placement_table.class_key(_SM100, f(128))[4] == "prefill_short_q"
    assert placement.place(row, f(128)) == placement.TRAIL
    assert placement_table.class_key(_SM100, f(129))[4] == "prefill"
    assert placement.place(row, f(129)) == placement.LEAD


@pytest.mark.L0
def test_sm100_paged_d512_decode_leads_on_the_swap_ab_tile():
    """Paged bf16 D512 single-row decode on cc 10.0 leads where the packed group fits the swap-AB decode tile, whatever the
    batch or cache; a wider group, f16, cc 10.3 and small pages keep their earlier verdicts."""
    from cudnn.sdpa.fwd.engines import ENGINE_SPECS

    spec = next(s for s in ENGINE_SPECS if s.name == "sdpa_fwd_prefill_sm100")
    base = dict(s_q=1, d_qk=512, d_v=512, has_paged_kv=True, page_size=16, padded=True, causal=False, bottom_right=False)
    for b, h_q, h_kv, s_kv in ((1, 8, 1, 1536), (8, 16, 2, 4096), (160, 16, 1, 2048), (5, 32, 4, 200000)):
        assert placement.place(spec, _facts(**base, b=b, h_q=h_q, h_kv=h_kv, s_kv=s_kv)) == placement.LEAD, (b, h_q, h_kv, s_kv)
    small = dict(base, b=1, h_q=8, h_kv=1, s_kv=1536)
    off = (dict(h_q=64), dict(dtype=cudnn.data_type.HALF), dict(device_cc=(10, 3)), dict(page_size=4))
    for over in off:
        assert not placement._sm100_d512_swap_ab_decode_lead(spec, _facts(**{**small, **over})), over


@pytest.mark.L0
@pytest.mark.parametrize("device_cc", [(10, 0), (10, 3)], ids=["cc100", "cc103"])
def test_sm100_paged_d192_decode_leads_on_the_swap_ab_tile_from_its_kv_work(device_cc):
    """Paged half D192 / V128 single-row decode on cc 10.0 / 10.3 leads on the swap-AB decode tile from the contract's KV-work
    bound (b * h_kv * s_kv), MHA or a group dividing 128; below the bound, other groups, small pages and a window do not."""
    from cudnn.sdpa.fwd.engines import ENGINE_SPECS
    from cudnn.sdpa.fwd.kernels.sm100.d256_f16_swap_ab.contract import D192_DECODE_MIN_KV_WORK as T

    spec = next(s for s in ENGINE_SPECS if s.name == "sdpa_fwd_sm100_d256_swap_ab")
    base = dict(s_q=1, d_qk=192, d_v=128, has_paged_kv=True, page_size=16, padded=True, device_cc=device_cc)
    lead = ((1, 64, 4, T // 4), (128, 16, 1, 1024), (2, 32, 32, 2048), (8, 128, 4, 4096), (1, 16, 1, T))
    for b, h_q, h_kv, s_kv in lead:
        facts = _facts(**base, b=b, h_q=h_q, h_kv=h_kv, s_kv=s_kv)
        assert b * h_kv * s_kv >= T and placement.place(spec, facts) == placement.LEAD, (b, h_q, h_kv, s_kv)
    big = dict(base, b=1, h_q=64, h_kv=4, s_kv=T // 4)
    off = (dict(s_kv=T // 4 - 1), dict(h_q=48), dict(page_size=8), dict(window_left=511), dict(dtype=cudnn.data_type.FLOAT))
    for over in off:
        assert not placement._sm100_d192_swap_ab_decode_lead(spec, _facts(**{**big, **over})), over


def _sm100_paged_bf16_d128_facts(b, h_q, h_kv, s_q=64, s_kv=8192, page_size=32):
    pool = _hnd_pool(h_kv, page_size, d=128)
    return _sm107_paged_facts(
        b=b,
        h_q=h_q,
        h_kv=h_kv,
        s_q=s_q,
        s_kv=s_kv,
        page_size=page_size,
        dtype_o=cudnn.data_type.BFLOAT16,
        k_t=pool,
        v_t=pool,
        device_cc=(10, 0),
        device_sm_count=148,
        max_total_seq_len_q=b * s_q,
    )


def _assert_split_before_backend_unsplit_after(facts):
    ours = heuristics.recommend("A", facts, _OFFERED)
    assert (ours[0].knobs.split_kv or 1) > 1
    assert any((p.knobs.split_kv or 1) <= 1 for p in ours[1:])
    plans = heuristics.propose("A", facts, _OFFERED)
    assert sum(is_backend_block(p) for p in plans) == 1
    be_idx = next(i for i, p in enumerate(plans) if is_backend_block(p))
    assert all((p.knobs.split_kv or 1) > 1 for p in plans[:be_idx])
    assert all((p.knobs.split_kv or 1) <= 1 for p in plans[be_idx + 1 :])
    assert plans[:be_idx] + plans[be_idx + 1 :] == ours
    return ours


@pytest.mark.L0
@pytest.mark.cpu_only_test
@pytest.mark.parametrize("b,h_q,h_kv,raise_cap", [(64, 16, 8, False), (128, 64, 32, True), (256, 16, 8, True)])
def test_propose_places_trailing_unsplit_runner_ups_behind_backend(monkeypatch, b, h_q, h_kv, raise_cap):
    """When a split plan leads on a paged SM100 D128 G2 graph whose unsplit runner-ups trail, BACKEND sits between them."""
    if raise_cap:
        monkeypatch.setattr(heuristics, "SM100_PAGED_D128_PACKED_SPLIT_BYTES", 1 << 32)
    facts = _sm100_paged_bf16_d128_facts(b, h_q, h_kv)
    ours = _assert_split_before_backend_unsplit_after(facts)

    spec_of = {s.name: s for s in heuristics.ENGINE_SPECS}
    id_to_name = {v: k for k, v in _OFFERED.items()}
    unsplit = next(p for p in ours if (p.knobs.split_kv or 1) <= 1)
    assert placement.place(spec_of[id_to_name[unsplit.engine_id]], facts, unsplit.knobs) == placement.TRAIL
    assert placement.place(spec_of[_SM100], facts) == placement.LEAD

    monkeypatch.setenv("CUDNN_FRONTEND_ENABLE_FROST_ENGINES", "1")
    assert heuristics.propose("A", facts, _OFFERED) == ours + [BACKEND]


@pytest.mark.L0
@pytest.mark.cpu_only_test
def test_propose_keeps_leading_unsplit_runner_ups_ahead_of_backend():
    """On a paged SM100 D128 G4 prefix where unsplit plans also lead, all candidates stay ahead of BACKEND."""
    facts = _sm100_paged_bf16_d128_facts(16, 16, 4)
    ours = heuristics.recommend("A", facts, _OFFERED)
    assert (ours[0].knobs.split_kv or 1) > 1
    assert any((p.knobs.split_kv or 1) <= 1 for p in ours[1:])
    assert heuristics.propose("A", facts, _OFFERED) == ours + [BACKEND]


@pytest.mark.L0
@pytest.mark.cpu_only_test
def test_propose_keeps_backend_first_when_primary_trails(monkeypatch):
    """When rest[0] trails, propose keeps [BACKEND] + rest even if a later candidate would lead."""
    facts = _sm100_paged_bf16_d128_facts(128, 64, 32)
    ours = heuristics.recommend("A", facts, _OFFERED)
    assert heuristics.propose("A", facts, _OFFERED) == [BACKEND] + ours

    plans = [PlanConfig(_OFFERED[_SM100], object()), PlanConfig(_OFFERED[_SM100], object())]
    monkeypatch.setattr(heuristics, "recommend", Mock(return_value=plans))
    verdicts = iter([placement.TRAIL, placement.LEAD])
    monkeypatch.setattr(placement, "place", lambda *args: next(verdicts))
    assert heuristics.propose("A", _facts(), {_SM100: _OFFERED[_SM100]}) == [BACKEND] + plans


@pytest.mark.L0
@pytest.mark.cpu_only_test
def test_propose_places_sm107_trailing_unsplit_runner_ups_behind_backend():
    """On an SM107 nonpaged THD graph where only the split choice leads, unsplit runner-ups sit behind BACKEND."""
    facts = _facts(
        b=1,
        h_q=16,
        h_kv=4,
        s_q=64,
        s_kv=8192,
        d_qk=128,
        d_v=128,
        dtype=cudnn.data_type.BFLOAT16,
        dtype_o=cudnn.data_type.BFLOAT16,
        causal=True,
        bottom_right=True,
        thd=True,
        device_cc=(10, 7),
        device_sm_count=216,
        max_total_seq_len_q=64,
    )
    _assert_split_before_backend_unsplit_after(facts)


@pytest.mark.L0
def test_sm100_window_decode_single_q_trails_split_launches_and_a_fast_backend(monkeypatch):
    """cc 10.0 windowed paged single-row D128 decode in the single-Q class: FROST trails a plan that reduces its KV split in a second
    launch or folds too few visible KV tiles, and, behind eng10 on a backend from SM100_WINDOW_DECODE_FAST_BACKEND_SINCE, a launch of
    SM100_WINDOW_DECODE_FAST_BACKEND_WAVES or more waves. An older backend, another lead engine or a smaller launch keeps the table's lead."""
    from cudnn.sdpa import placement_table
    from cudnn.sdpa.fwd.engines import ENGINE_SPECS

    since = placement.SM100_WINDOW_DECODE_FAST_BACKEND_SINCE
    version = [since]
    monkeypatch.setattr(placement.cudnn, "backend_version", lambda: version[0])
    spec = next(s for s in ENGINE_SPECS if s.name == _SM100)
    fast = next(iter(placement.SM100_WINDOW_DECODE_FAST_BACKEND_ENGINES))
    trails = placement._sm100_window_decode_single_q_trails
    decode = dict(has_paged_kv=True, padded=True, page_size=16, h_q=156, h_kv=13, s_kv=33408, window_left=135, backend_lead_engine=fast)
    f = lambda **over: _facts(**{**decode, **over})  # noqa: E731
    big = f(b=64)
    assert placement_table.class_key(_SM100, big)[3:] == ((128, 128), "q1", "paged", "window", False, "gqa", False)
    assert big.b * big.h_kv >= placement.SM100_WINDOW_DECODE_FAST_BACKEND_WAVES * big.device_sm_count
    assert placement_table.lookup(_SM100, big) and trails(big) and placement.place(spec, big) == placement.TRAIL
    assert not trails(f(b=64, backend_lead_engine=8)), "trails behind an engine the gate does not name"
    version[0] = since - 1
    assert not trails(big) and placement.place(spec, big) == placement.LEAD, "trails on a backend before the fast one"
    version[0] = since
    row = [trails(f(b=b)) for b in (16, 24, 32, 40, 48, 64, 96, 128)]
    assert row == sorted(row) and not row[0] and row[-1], "a smaller launch trails where a bigger one leads"

    for split, cluster_reduce, window, want in ((2, False, 1023, True), (2, True, 255, True), (2, True, 1023, False), (1, None, 255, False)):
        knobs = replace(heuristics.SdpaFwdKnobs(), split_kv=split, cluster_reduce=cluster_reduce)
        small = f(b=1, window_left=window)
        monkeypatch.setattr(heuristics, "planned_plan", lambda facts, k=knobs: (spec, k))
        assert trails(small) == want, (split, cluster_reduce, window)
