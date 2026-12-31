# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Model inputs follow candidate geometry; no timing/rank golden assertions."""

from dataclasses import replace
from itertools import product
from types import SimpleNamespace

import pytest

from frost_test_utils import requires_dsl

import cudnn
from cudnn.sdpa.fwd import heuristics as heur
from cudnn.sdpa.fwd.config_sm100 import CfgD512, cga_ctas
from cudnn.sdpa.fwd.engines import ENGINE_SPECS, device_split_domain, effective_cgas, mismatch, sm100_legacy_policy_spec, unbounded_override_split
from cudnn.sdpa.graph_analyzer import SdpaGraphFacts

pytestmark = [pytest.mark.L0, pytest.mark.host_only(100)]
# Geometry-model tests exercise the shared union policy. Public exact-head
# admission belongs to the explicit owners, covered by their record tests.
SPEC = sm100_legacy_policy_spec()


def _d192_owner(facts, knobs, fallback=SPEC):
    if facts.device_cc in ((10, 0), (10, 3)) and (facts.d_qk, facts.d_v) == (192, 128):
        name = "sdpa_fwd_sm100_d128_single_q" if facts.thd and not facts.has_paged_kv and knobs.cga == 1 else "sdpa_fwd_sm100_d192_multi_q"
        return next(s for s in ENGINE_SPECS if s.name == name)
    if facts.device_cc == (10, 7) and (facts.d_qk, facts.d_v) == (192, 128):
        name = "sdpa_fwd_sm107_shared_single_q" if facts.thd and not facts.has_paged_kv and knobs.cga == 1 else "sdpa_fwd_sm107_d192_multi_q"
        return next(s for s in ENGINE_SPECS if s.name == name)
    return fallback


def _rubin_offered():
    from cudnn.engines.manifest import MANIFEST

    return next(f for f in MANIFEST if f.name == "frost_sdpa_fwd").offered_ids()


def _rubin_record(facts, knobs):
    geometry = heur.select_sm107_half_geometry(facts, knobs)
    return next(s for s in ENGINE_SPECS if s.name == geometry.implementation), geometry.canonical_knobs(knobs)


def _facts(**kw):
    base = dict(b=1, h_q=32, h_kv=4, s_q=33, s_kv=512, d_qk=128, d_v=128, dtype=cudnn.data_type.BFLOAT16, device_cc=(10, 0), device_sm_count=148)
    base.update(kw)
    return SdpaGraphFacts(**base)


def _visible_tile_oracle(facts, token_span, tile_n):
    # Enumerate actual key indices independently of the optimized floor/ceil
    # formula. Include the full last cluster's padded Q span: the kernel's
    # loop bounds do too, even though its output masks the padded Q rows.
    diagonal = facts.s_kv - facts.s_q if facts.bottom_right else 0
    causal = facts.causal or facts.right_band_widening
    right = facts.right_bound if facts.right_band_widening else 0
    largest = 0
    for start in range(0, facts.s_q, token_span):
        kept = {
            k // tile_n
            for k in range(facts.s_kv)
            if k >= start + diagonal - facts.window_left and (not causal or k <= start + token_span - 1 + diagonal + right)
        }
        largest = max(largest, len(kept))
    return largest


@pytest.mark.parametrize("bottom_right", [False, True])
@pytest.mark.parametrize("s_q,s_kv", [(1, 256), (17, 511), (129, 256), (385, 512), (513, 257)])
@pytest.mark.parametrize("token_span", [1, 16, 64, 128, 256, 512])
@pytest.mark.parametrize("window,right", [(0, 0), (95, 0), (127, 0), (160, 31), (1024, 0)])
def test_swa_work_matches_visible_tile_oracle(bottom_right, s_q, s_kv, token_span, window, right):
    facts = _facts(s_q=s_q, s_kv=s_kv, causal=True, bottom_right=bottom_right, window_left=window, right_band_widening=right > 0, right_bound=right)
    assert heur._swa_kv_tiles(facts, token_span=token_span, tile_n=128) == _visible_tile_oracle(facts, token_span, 128)


@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("token_span", [16, 64, 256])
def test_paged_bottom_right_work_bounds_unknown_device_lengths(causal, token_span):
    declared = _facts(s_q=129, s_kv=511, causal=causal, bottom_right=True, window_left=95, padded=True, has_paged_kv=True)
    bound = heur._swa_kv_tiles(declared, token_span=token_span, tile_n=128)
    for actual_kv in range(1, 512):
        actual = replace(declared, s_kv=actual_kv)
        assert _visible_tile_oracle(actual, token_span, 128) <= bound


def test_swa_large_q_uses_bounded_residue_work(monkeypatch):
    # Count the iteration domain rather than timing a unit test.
    real_range, sizes = range, []

    def recording_range(stop):
        sizes.append(stop)
        return real_range(stop)

    monkeypatch.setattr(heur, "range", recording_range, raising=False)
    facts = _facts(s_q=1 << 30, s_kv=1 << 30, causal=True, window_left=127)
    assert heur._swa_kv_tiles(facts, token_span=1, tile_n=128) <= 2
    assert sizes == [128]


@pytest.mark.parametrize("dim,cga,physical", [(128, 1, 1), (128, 2, 2), (192, 1, 1), (192, 2, 2), (256, 2, 2), (512, 2, 4)])
def test_public_mma_width_is_not_always_physical_cta_count(dim, cga, physical):
    assert cga_ctas(dim, cga) == physical


def test_d512_model_counts_all_roles_in_split_and_unsplit(monkeypatch):
    seen = []
    real = heur.choose_split_kv

    def recording(**kw):
        seen.append(kw)
        return real(**kw)

    monkeypatch.setattr(heur, "choose_split_kv", recording)
    plans = heur.recommend(
        "A", _facts(h_kv=1, s_q=1, s_kv=131072, d_qk=512, d_v=512), {"sdpa_fwd_sm100_d512_role_split": 20521, "sdpa_fwd_sm100_d512_2x2": 20522}
    )
    assert plans and seen
    # D512 is scored twice per leg: with the physical 4-CTA cluster and with the
    # MMA width the constants were fitted with; the physical count may only
    # LOWER the split (the increases it asks for are unmeasured).
    counts = {kw["ctas_per_tile"] for kw in seen}
    assert counts == {CfgD512.CGA_M, CfgD512.CTA_MMA}, counts
    for kw in seen:
        assert kw["unsplit_launch"].ctas_per_tile == kw["ctas_per_tile"]
    physical = [kw for kw in seen if kw["ctas_per_tile"] == CfgD512.CGA_M]
    fitted = [kw for kw in seen if kw["ctas_per_tile"] == CfgD512.CTA_MMA]
    assert plans[0].knobs.split_kv == min(heur.choose_split_kv(**physical[0]), heur.choose_split_kv(**fitted[0]))
    # Every scoring leg still uses the graph's output, not packed head count.
    assert all(kw["combine_rows"] == 32 for kw in seen)


def test_each_geometry_runner_recomputes_split_and_obeys_cap(monkeypatch):
    seen = []
    real = heur._split_points

    def recording(caps, facts, tile_m, tile_n, cga, pack_g=1, *, unsplit_knobs=None):
        seen.append((tile_m, tile_n, cga, pack_g))
        return real(caps, facts, tile_m, tile_n, cga, pack_g, unsplit_knobs=unsplit_knobs)

    monkeypatch.setattr(heur, "_split_points", recording)
    facts = _facts(h_q=32, h_kv=4, s_q=17, s_kv=8192)
    knobs = heur._knob_sets(SPEC, facts)
    assert len(knobs) == len(set(knobs)) <= heur._MAX_SETS_PER_ENGINE
    assert {k.pack_gqa for k in knobs} == {False, True}
    # 17 unpacked rows fit one 128-row decode tile (cga 1); the 17 * 8 packed rows overflow it, so both widths serve
    # the packed legs (the dense other-width runner).
    assert {k.cga for k in knobs if k.pack_gqa} == {1, 2} and {k.cga for k in knobs if not k.pack_gqa} == {1}
    for k in knobs:
        assert mismatch(SPEC.capabilities, facts, k) is None
        group = heur._pack_gqa_group(SPEC.capabilities, facts, k.tile_m, k.pack_gqa)
        assert (k.tile_m, k.tile_n, k.cga, group) in seen
        if k.split_kv > 1:
            assert k.sched_policy == 0


def test_swa_split_model_receives_live_cluster_work(monkeypatch):
    seen = []
    real = heur.choose_split_kv

    def recording(**kw):
        seen.append(kw)
        return real(**kw)

    monkeypatch.setattr(heur, "choose_split_kv", recording)
    facts = _facts(s_q=256, s_kv=8192, causal=True, bottom_right=True, window_left=127)
    # Pin a candidate's geometry, not the performance policy's preferred one.
    knobs = heur.SdpaFwdKnobs(tile_m=128, tile_n=128, cga=2, pack_gqa=True, split_kv=1, sched_policy=0)
    heur._split_points(SPEC.capabilities, facts, knobs.tile_m, knobs.tile_n, knobs.cga, pack_g=8, unsplit_knobs=knobs)
    assert len(seen) == 1
    assert seen[0]["kv_tiles"] == 2  # full 64-token packed cluster plus its aligned band
    assert seen[0]["unsplit_launch"].kv_tiles == 2
    assert seen[0]["q_tiles"] == 4 and seen[0]["heads_q"] == 4


def _paged_split_facts(**overrides):
    pool = SimpleNamespace(get_stride=lambda: [4096, 2048, 128, 1])
    base = dict(h_q=8, h_kv=2, s_q=128, s_kv=8192, thd=True, padded=True, has_paged_kv=True, page_size=16, causal=True, bottom_right=True, k_t=pool)
    base.update(overrides)
    return _facts(**base)


@requires_dsl
@pytest.mark.parametrize("splits", [3, 4, 6, 7, 12])
@pytest.mark.parametrize("device_cc", [(10, 0), (10, 3)])
def test_paged_split_record_and_older_native_extension_fallback(monkeypatch, splits, device_cc):
    facts = _paged_split_facts(device_cc=device_cc)
    knobs = heur.SdpaFwdKnobs(cga=1, split_kv=splits, pack_gqa=False)
    assert mismatch(SPEC.capabilities, facts, knobs) is None
    assert heur.SdpaFwdKnobs.from_public({int(k): v for k, v in knobs.to_public().items()}) == knobs
    monkeypatch.setattr(cudnn._pybind_module, "_SdpaThdBinder", type("PreviousNativeBinder", (), {}))
    assert "matching native" in mismatch(SPEC.capabilities, facts, knobs)
    candidates = heur._knob_sets(SPEC, facts)
    assert candidates and all(k.split_kv in (None, 1) for k in candidates)
    fallback = heur._fallback_knobs(SPEC, facts)
    assert fallback.split_kv == 1 and mismatch(SPEC.capabilities, facts, fallback) is None


@requires_dsl
@pytest.mark.parametrize("batch,h_q,h_kv", [(1, 8, 2), (2, 8, 8), (4, 32, 4)])
@pytest.mark.parametrize("wants_stats", [False, True])
@pytest.mark.parametrize("d,device_cc,cga,packed", [(128, (10, 0), 1, False), (128, (10, 0), 1, True), (256, (10, 7), 2, False)])
def test_paged_split_proposal_preserves_selected_packing(monkeypatch, packed, batch, h_q, h_kv, d, device_cc, cga, wants_stats):
    """Transport the measured choice without asserting a performance ranking. SM100 / SM103 paged D128 keeps the packing and
    leaves the count to the kernel (SPLIT_KV_RUNTIME)."""
    from cudnn.sdpa.fwd import placement

    from cudnn.frost import buffers

    monkeypatch.setattr(buffers, "_cutedsl_has_sm107", lambda: True)
    spec = sm100_legacy_policy_spec("sdpa_fwd_prefill_sm107") if d == 256 else SPEC
    facts = _paged_split_facts(b=batch, h_q=h_q, h_kv=h_kv, d_qk=d, d_v=d, device_cc=device_cc, wants_stats=wants_stats)
    monkeypatch.setattr(heur, "paged_thd_split_choice", lambda caps, facts, **_: (3, packed), raising=False)
    selected = heur._knob_sets(spec, facts)[0]
    device = d == 128 and device_cc in ((10, 0), (10, 3))
    assert (selected.cga, selected.split_kv, selected.pack_gqa, bool(selected.split_kv_runtime)) == (cga, 2 if device else 3, packed, device)
    if device_cc == (10, 7):
        spec, selected = _rubin_record(facts, selected)
    assert mismatch(spec.capabilities, facts, selected) is None
    assert placement.place(spec, facts, selected) == placement.LEAD


@requires_dsl
@pytest.mark.parametrize("device_cc", [(10, 0), (10, 3)])
def test_nonpaged_d256_thd_lead_excludes_unmeasured_structure(device_cc):
    """A non-integral group, a window, a sink or a top-left mask never puts the d256 THD prefill ahead of the backend."""
    from cudnn.sdpa.fwd import placement

    base = dict(h_q=32, h_kv=4, s_q=8192, s_kv=8192, d_qk=256, d_v=256, thd=True, padded=True, causal=True, bottom_right=True, device_cc=device_cc)
    for other in (dict(h_kv=3), dict(window_left=127), dict(has_sink=True), dict(bottom_right=False)):
        assert placement._place_sm100_f16(SPEC.capabilities, _facts(**{**base, **other})) == placement.TRAIL, other


def _mla_split_facts(**overrides):
    base = dict(h_q=4, h_kv=4, s_q=129, s_kv=4097, d_qk=192, d_v=128, thd=True, padded=True)
    base.update(overrides)
    return _facts(**base)


@requires_dsl
@pytest.mark.parametrize("wants_stats", [False, True])
@pytest.mark.parametrize("device_cc", [(10, 0), (10, 3)])
@pytest.mark.parametrize("d,packed", [(128, False), (128, True), (192, False)])
def test_nonpaged_split_choice_transport_and_native_fallback(monkeypatch, wants_stats, device_cc, d, packed):
    """A supplied choice drives both proposals and placement, not a timing golden."""
    from cudnn.sdpa.fwd import placement

    facts = _mla_split_facts(wants_stats=wants_stats, device_cc=device_cc, d_qk=d, **({"h_q": 8, "h_kv": 2} if packed else {}))
    policy = heur.sm100_legacy_policy_spec()
    with monkeypatch.context() as m:
        m.setattr(heur, "nonpaged_thd_split_choice", lambda caps, facts: (3, packed))
        selected = heur._knob_sets(policy, facts)[0]
        assert (selected.cga, selected.split_kv, selected.pack_gqa) == (1, 3, packed)
        assert mismatch(_d192_owner(facts, selected).capabilities, facts, selected) is None
        assert placement._place_sm100_f16(policy.capabilities, facts) == placement.LEAD
    monkeypatch.setattr(cudnn._pybind_module, "_SdpaThdBinder", type("PreviousNativeBinder", (), {}))
    assert heur.nonpaged_thd_split_choice(policy.capabilities, facts) == (1, False)
    assert all(k.split_kv in (None, 1) for k in heur._knob_sets(policy, facts))
    assert placement._place_sm100_f16(policy.capabilities, facts) == placement.TRAIL


@requires_dsl
@pytest.mark.parametrize(
    "batch,heads,q,kv",
    [
        (1, 4, 64, 32768),
        (3, 4, 129, 4097),
        (4, 8, 128, 8192),
        (1, 64, 512, 8192),
        (1, 64, 69, 8192),
        (2, 16, 8, 8192),
        (4, 32, 37, 16384),
        (1, 16, 512, 65536),
        (2, 8, 96, 131072),
    ],
)
@pytest.mark.parametrize("sm_count", [0, 64, 148])
@pytest.mark.parametrize("d,group", [(128, 1), (128, 4), (128, 16), (192, 1)])
@pytest.mark.parametrize("total", [None, "sum"])
def test_nonpaged_split_choice_obeys_physical_launch_bounds(batch, heads, q, kv, sm_count, d, group, total):
    h_kv = max(1, heads // group)
    # A declared token total below b * s_q: the batch is ragged.
    max_total = batch * q // 2 + 1 if total else None
    facts = _mla_split_facts(b=batch, h_q=heads, h_kv=h_kv, s_q=q, s_kv=kv, device_sm_count=sm_count, d_qk=d, max_total_seq_len_q=max_total)
    splits, packed = heur.nonpaged_thd_split_choice(SPEC.capabilities, facts)
    if splits > 1:
        # Count physical CTAs: 128 // group packed tokens of one KV head's group, or 128 rows of one Q head,
        # with at most one partial tile per sequence.
        g = heads // h_kv if packed else 1
        tokens = max_total if max_total is not None and d == 128 else batch * q
        tiles = min(batch * len(range(0, q, 128 // g)), (tokens + batch * (128 // g - 1)) // (128 // g))
        assert tiles * (heads // g) * splits <= sm_count * (2 if d == 128 else 1)
        assert len(range(0, kv, 128)) // splits >= 4
        knobs = heur.SdpaFwdKnobs(cga=1, split_kv=splits, pack_gqa=packed)
        assert mismatch(_d192_owner(facts, knobs).capabilities, facts, knobs) is None
    elif not sm_count:
        assert (splits, packed) == (1, False)


def _short_q_thd(**kw):
    base = dict(b=2, h_q=32, h_kv=8, s_q=1, s_kv=8192, thd=True, padded=True, has_cu_seq_len=True, causal=True, bottom_right=True)
    base.update(kw)
    return _facts(**base)


@requires_dsl
@pytest.mark.parametrize("d,h_q,h_kv", [(128, 32, 8), (128, 56, 8), (128, 32, 32), (64, 64, 8), (64, 16, 2)])
@pytest.mark.parametrize("b,s_q,s_kv", [(1, 1, 8192), (2, 4, 4096), (64, 7, 32768), (8, 2, 1024), (2, 1, 300)])
def test_short_q_nonpaged_thd_split_obeys_launch_budget(d, h_q, h_kv, b, s_q, s_kv):
    """Native nonpaged THD at 1-7 query rows splits within the shared budget (two waves of CTAs, four KV tiles per split), or,
    on a launch the budget cannot hold, in two halves: of at least the overfull minimum of KV tiles, or of a shorter GQA cache;
    the split set leads the row's sets on a plan the single-Q engine admits."""
    facts = _short_q_thd(b=b, h_q=h_q, h_kv=h_kv, s_q=s_q, s_kv=s_kv, d_qk=d, d_v=d)
    splits, packed = heur.nonpaged_thd_split_choice(SPEC.capabilities, facts)
    if splits == 1:
        return
    g = h_q // h_kv if packed else 1
    units = facts.b * -(-s_q // (128 // g)) * (h_q // g)
    tiles = -(-s_kv // 128)
    if units * splits > 2 * facts.device_sm_count or tiles // splits < 4:
        assert splits == 2 and packed == (h_q > h_kv)
        assert tiles // 2 >= heur.SM100_THD_SHORT_Q_OVERFULL_MIN_TILES or (h_q > h_kv and tiles >= 2)
    lead = heur._knob_sets(SPEC, facts)[0]
    assert (lead.cga, lead.split_kv, lead.pack_gqa) == (1, splits, packed)
    single_q = next(s for s in ENGINE_SPECS if s.name == "sdpa_fwd_sm100_d128_single_q")
    assert mismatch(single_q.capabilities, facts, lead) is None


@requires_dsl
@pytest.mark.parametrize("device_cc", [(10, 0), (10, 3)])
@pytest.mark.parametrize("d", [64, 128])
@pytest.mark.parametrize("h_q,h_kv", [(64, 8), (32, 32)])
def test_short_q_nonpaged_thd_overfull_launch_halves_a_long_cache(d, h_q, h_kv, device_cc):
    """A short-Q launch past the wave budget still halves a long cache (packed for GQA); a shorter cache stays unsplit for MHA
    and D64 power-of-two groups."""
    tiles = 2 * heur.SM100_THD_SHORT_Q_OVERFULL_MIN_TILES
    long_kv = _short_q_thd(b=64, h_q=h_q, h_kv=h_kv, s_q=7, s_kv=128 * tiles, d_qk=d, d_v=d, device_cc=device_cc)
    assert heur.nonpaged_thd_split_choice(SPEC.capabilities, long_kv) == (2, h_q > h_kv)
    if h_q == h_kv or d == 64:
        assert heur.nonpaged_thd_split_choice(SPEC.capabilities, replace(long_kv, s_kv=128 * (tiles - 1))) == (1, False)


@requires_dsl
@pytest.mark.parametrize("d", [64, 128])
@pytest.mark.parametrize("h_q,h_kv", [(48, 8), (56, 8), (64, 8), (32, 32)])
@pytest.mark.parametrize("b,s_kv", [(64, 1536), (2, 300)])
def test_short_q_nonpaged_thd_gqa_halves_a_short_cache(d, h_q, h_kv, b, s_kv):
    """A short-Q launch the budget leaves unsplit halves a GQA cache on the packed single-Q split, except a D64 power-of-two group,
    which the unsplit tile packs: at any cache on cc 10.0 for one row and for D64, otherwise from eight KV tiles. MHA keeps the
    budget's choice. Only the cc 10.0 one-row halving is the q=1 short-cache split the placement trails."""
    facts = _short_q_thd(b=b, h_q=h_q, h_kv=h_kv, s_q=1, s_kv=s_kv, d_qk=d, d_v=d)
    group = h_q // h_kv
    gqa = group > 1 and (d == 128 or 128 % group != 0)
    long = -(-s_kv // 128) >= 8
    for f, halves in (
        (facts, gqa),
        (replace(facts, s_q=2), gqa and (long or d == 64)),
        (replace(facts, device_cc=(10, 3)), gqa and long),
        (replace(facts, s_q=2, device_cc=(10, 3)), gqa and long),
    ):
        assert heur.nonpaged_thd_split_choice(SPEC.capabilities, f) == ((2, True) if halves else (1, False))
        assert heur.sm100_q1_short_kv_split(SPEC.capabilities, f) == (halves and f is facts)
        if halves:
            lead = heur._knob_sets(SPEC, f)[0]
            assert (lead.cga, lead.split_kv, lead.pack_gqa) == (1, 2, True)
            single_q = next(s for s in ENGINE_SPECS if s.name == "sdpa_fwd_sm100_d128_single_q")
            assert mismatch(single_q.capabilities, f, lead) is None


@requires_dsl
@pytest.mark.parametrize("dtype", [cudnn.data_type.BFLOAT16, cudnn.data_type.HALF])
@pytest.mark.parametrize("d", [64, 128])
def test_short_q_nonpaged_thd_split_serves_underfilled_long_cache(d, dtype):
    """One query row per request over a long cache on a launch far below one wave splits the cache."""
    assert heur.nonpaged_thd_split_choice(SPEC.capabilities, _short_q_thd(d_qk=d, d_v=d, dtype=dtype))[0] > 1


@requires_dsl
@pytest.mark.parametrize("dtype", [cudnn.data_type.BFLOAT16, cudnn.data_type.HALF])
@pytest.mark.parametrize("s_q", [1, 4])
def test_mask_free_short_q_split_keeps_the_lead_under_pack_first(dtype, s_q):
    """A mask-free short-Q graph the native split serves still leads with its split set; pack-first orders only the unsplit sets."""
    facts = _short_q_thd(b=4, h_q=64, h_kv=8, s_q=s_q, s_kv=8192, d_qk=64, d_v=64, dtype=dtype, causal=False, bottom_right=False)
    splits, packed = heur.nonpaged_thd_split_choice(SPEC.capabilities, facts)
    assert splits > 1
    lead = heur._knob_sets(SPEC, facts)[0]
    assert (lead.split_kv, lead.pack_gqa) == (splits, packed)


@requires_dsl
@pytest.mark.parametrize(
    "other",
    [
        dict(shape_overrides=True),
        dict(s_q=8),
        dict(h_q=34, h_kv=2),
        dict(window_left=127),
        dict(has_sink=True),
        dict(bottom_right=False),
        dict(d_qk=192, d_v=128),
    ],
)
def test_short_q_nonpaged_thd_split_stays_in_measured_domain(other):
    """Outside the measured short-Q domain the row keeps its previous split policy."""
    for cc in heur.SM100_THD_SHORT_Q_CCS:
        assert heur._sm100_short_q_thd_split(SPEC.capabilities, _short_q_thd(device_cc=cc))
    assert not heur._sm100_short_q_thd_split(SPEC.capabilities, _short_q_thd(**other))


@requires_dsl
@pytest.mark.parametrize(
    "d,h_q,h_kv,s_q,packed_first",
    [
        (64, 64, 8, 32, True),
        (64, 64, 8, heur.SM100_THD_D64_PACK_MAX_S_Q, True),
        (64, 64, 8, 2 * heur.SM100_THD_D64_PACK_MAX_S_Q, False),
        (128, 40, 8, 12, True),
        (128, 48, 4, 64, True),
    ],
)
def test_nonpaged_thd_pack_first_follows_group_and_length(d, h_q, h_kv, s_q, packed_first):
    """Where the multi-Q row can pack the group, nonpaged causal THD lists packing first: every integral d128 group, d64 up to its
    query-length bound."""
    multi_q = next(s for s in ENGINE_SPECS if s.name == "sdpa_fwd_sm100_d128_multi_q")
    facts = _short_q_thd(b=4, h_q=h_q, h_kv=h_kv, s_q=s_q, s_kv=4096, d_qk=d, d_v=d)
    assert heur._pack_gqa_points(multi_q.capabilities, facts, 128)[0] is packed_first


@requires_dsl
@pytest.mark.parametrize(
    "d,dtype,s_q",
    [(64, cudnn.data_type.BFLOAT16, 1), (64, cudnn.data_type.HALF, 1), (64, cudnn.data_type.HALF, 4), (128, cudnn.data_type.HALF, 2)],
)
def test_nonpaged_mask_free_thd_pack_first(d, dtype, s_q):
    """Mask-free nonpaged THD (a single-row causal graph reads as mask-free) lists packing first up to its query-length bound; a sink
    or a longer query keeps the previous order."""
    multi_q = next(s for s in ENGINE_SPECS if s.name == "sdpa_fwd_sm100_d128_multi_q")
    facts = _short_q_thd(b=4, h_q=64, h_kv=8, s_q=s_q, s_kv=4096, d_qk=d, d_v=d, dtype=dtype, causal=False, bottom_right=False)
    assert heur._pack_gqa_points(multi_q.capabilities, facts, 128)[0] is True
    assert not heur._sm100_nonpaged_thd_pack_first(multi_q.capabilities, replace(facts, has_sink=True))
    assert not heur._sm100_nonpaged_thd_pack_first(multi_q.capabilities, replace(facts, s_q=2 * heur.SM100_THD_MASK_FREE_PACK_MAX_S_Q))


@requires_dsl
@pytest.mark.parametrize(
    "b,h_q,h_kv,packed_first",
    [(110, 32, 4, True), (5, 32, 4, True), (4, 32, 4, False), (5, 32, 8, True), (4, 32, 8, False), (7, 64, 2, True), (1, 32, 8, False)],
)
def test_paged_thd_d64_decode_packs_first_past_one_wave(b, h_q, h_kv, packed_first):
    """Paged THD D64 at one query row lists packing first once the unpacked launch (b x h_q CTAs) is deeper than one wave."""
    multi_q = next(s for s in ENGINE_SPECS if s.name == "sdpa_fwd_sm100_d128_multi_q")
    facts = _short_q_thd(b=b, h_q=h_q, h_kv=h_kv, s_kv=4096, d_qk=64, d_v=64, has_paged_kv=True, page_size=32)
    assert heur._pack_gqa_points(multi_q.capabilities, facts, 128)[0] is packed_first


@pytest.mark.parametrize(
    "change",
    [
        dict(device_cc=(10, 3)),
        dict(s_q=2),
        dict(d_qk=128, d_v=128),
        dict(has_sink=True),
        dict(window_left=256),
        dict(bottom_right=False),
        dict(h_q=128, h_kv=2),
        dict(h_q=16, h_kv=8),
        dict(has_paged_kv=False, page_size=0),
    ],
)
def test_paged_thd_d64_decode_pack_first_scope(change):
    """The rule covers the measured domain only: cc 10.0, one bottom-right or mask-free row, D64, groups 4 to 32, paged KV."""
    multi_q = next(s for s in ENGINE_SPECS if s.name == "sdpa_fwd_sm100_d128_multi_q")
    facts = _short_q_thd(b=110, h_q=32, h_kv=4, s_kv=4096, d_qk=64, d_v=64, has_paged_kv=True, page_size=32)
    assert heur._sm100_paged_thd_d64_decode_pack_first(multi_q.capabilities, facts)
    assert not heur._sm100_paged_thd_d64_decode_pack_first(multi_q.capabilities, replace(facts, **change))


@pytest.mark.parametrize("cc,sms", [((10, 0), 148), ((10, 3), 152)])
@pytest.mark.parametrize("b,h_q,h_kv,s_kv", [(2, 32, 8, 6528), (2, 16, 8, 24960), (3, 32, 4, 18315), (11, 16, 8, 31020)])
def test_paged_thd_d64_decode_splits_its_unpacked_launch(b, h_q, h_kv, s_kv, cc, sms):
    """Paged THD D64 at one query row splits the unpacked launch (b x h_q CTAs) that leaves SMs idle or a part-filled last wave,
    keeps the unsplit plan as runner-up, and takes fewer waves per KV tile than the unsplit launch; 96 CTAs take a wave-filling
    odd split."""
    single_q = next(s for s in ENGINE_SPECS if s.name == "sdpa_fwd_sm100_d128_single_q")
    facts = _short_q_thd(b=b, h_q=h_q, h_kv=h_kv, s_kv=s_kv, d_qk=64, d_v=64, has_paged_kv=True, page_size=32, device_cc=cc, device_sm_count=sms)
    points = heur._split_points(single_q.capabilities, facts, 128, 128, 1, 1)
    assert points[0] > 1 and points[-1] == 1
    sms, split = facts.device_sm_count, points[0]
    assert -(-b * h_q * split // sms) / split < -(-b * h_q // sms)
    if b * h_q == 96:
        assert points[0] in heur._SM100_PAGED_THD_D64_DECODE_ODD_SPLITS


@pytest.mark.parametrize(
    "change,pack_g,cga",
    [
        (dict(device_cc=(10, 7)), 1, 1),
        (dict(device_cc=(11, 0)), 1, 1),
        (dict(s_q=2), 1, 1),
        (dict(d_qk=128, d_v=128), 1, 1),
        (dict(has_sink=True), 1, 1),
        (dict(window_left=256), 1, 1),
        (dict(bottom_right=False), 1, 1),
        (dict(has_paged_kv=False, page_size=0), 1, 1),
        ({}, 4, 1),
        ({}, 1, 2),
    ],
)
def test_paged_thd_d64_decode_split_scope(change, pack_g, cga):
    """The split covers the measured domain only: cc 10.0 / 10.3, one bottom-right or mask-free row, D64, paged KV, the unpacked
    cga-1 set."""
    single_q = next(s for s in ENGINE_SPECS if s.name == "sdpa_fwd_sm100_d128_single_q")
    facts = _short_q_thd(b=2, h_q=32, h_kv=8, s_kv=6528, d_qk=64, d_v=64, has_paged_kv=True, page_size=32)
    assert heur._sm100_paged_thd_d64_decode_split(single_q.capabilities, facts, 1, 1)
    assert heur._sm100_paged_thd_d64_decode_split(single_q.capabilities, replace(facts, device_cc=(10, 3), device_sm_count=152), 1, 1)
    assert not heur._sm100_paged_thd_d64_decode_split(single_q.capabilities, replace(facts, **change), pack_g, cga)


def test_nonpaged_thd_pack_first_follows_the_measured_parts():
    """cc 10.0, 10.3 and the cc 10.7 multi-Q body (and the half row that plans it) pack first; another SM100-row cc and the other
    cc 10.7 bodies keep the previous pack order."""
    multi_q = next(s for s in ENGINE_SPECS if s.name == "sdpa_fwd_sm100_d128_multi_q")
    assert (10, 3) in heur.SM100_THD_SHORT_Q_CCS
    for cc in heur.SM100_THD_SHORT_Q_CCS:
        assert heur._sm100_nonpaged_thd_pack_first(multi_q.capabilities, _short_q_thd(b=4, h_q=64, h_kv=8, s_q=32, d_qk=64, d_v=64, device_cc=cc))
    assert not heur._sm100_nonpaged_thd_pack_first(multi_q.capabilities, _short_q_thd(b=4, h_q=64, h_kv=8, s_q=32, d_qk=64, d_v=64, device_cc=(10, 1)))
    rubin = _short_q_thd(b=4, h_q=64, h_kv=8, s_q=4, device_cc=(10, 7))
    for name in ("sdpa_fwd_prefill_sm107", "sdpa_fwd_sm107_d128_multi_q"):
        caps = next(s for s in ENGINE_SPECS if s.name == name).capabilities
        assert heur._sm100_nonpaged_thd_pack_first(caps, rubin)
        assert heur._pack_gqa_points(caps, rubin, 128)[0] is True
    for name in ("sdpa_fwd_sm107_shared_single_q", "sdpa_fwd_sm107_d256_lookahead"):
        other = next(s for s in ENGINE_SPECS if s.name == name)
        assert not heur._sm100_nonpaged_thd_pack_first(other.capabilities, rubin)


@requires_dsl
@pytest.mark.parametrize("kv_past_bound", [False, True])
def test_nonpaged_d192_split_reaches_long_caches(kv_past_bound):
    """Short MLA chunks over caches past 32K keys split up to THD_D192_SPLIT_MAX_KV, and not beyond it."""
    kv = heur.THD_D192_SPLIT_MAX_KV + 128 if kv_past_bound else heur.THD_D192_SPLIT_MAX_KV // 2
    facts = _mla_split_facts(b=1, h_q=16, h_kv=16, s_q=512, s_kv=kv, device_sm_count=148, d_qk=192)
    splits, _ = heur.nonpaged_thd_split_choice(SPEC.capabilities, facts)
    assert (splits > 1) != kv_past_bound


@requires_dsl
@pytest.mark.parametrize("capacity", [None, 0, 64, 128, 129])
@pytest.mark.parametrize("paged,d", [(True, 128), (False, 192), (False, 128)])
def test_packed_split_override_requires_bounded_workspace(capacity, paged, d):
    facts = _paged_split_facts(shape_overrides=True, max_total_seq_len_q=capacity, has_paged_kv=paged, d_qk=d)
    knobs = heur.SdpaFwdKnobs(cga=1, split_kv=4, pack_gqa=False)
    assert (mismatch(_d192_owner(facts, knobs).capabilities, facts, knobs) is None) == (capacity in (64, 128))


@requires_dsl
@pytest.mark.parametrize("overrides", [{"device_cc": (10, 7)}, {"d_qk": 64, "d_v": 128}, {"has_paged_kv": False, "d_qk": 256, "d_v": 256}, {"has_sink": True}])
def test_paged_split_public_request_declines_unsupported_geometry(overrides):
    facts = _paged_split_facts(**overrides)
    assert mismatch(SPEC.capabilities, facts, heur.SdpaFwdKnobs(cga=1, split_kv=4, pack_gqa=False)) is not None


@requires_dsl
@pytest.mark.parametrize("wants_stats", [False, True])
@pytest.mark.parametrize("paged,d,arch", [(False, 128, "sm100"), (False, 192, "sm100"), (True, 128, "sm100"), (True, 128, "sm107")])
@pytest.mark.parametrize("batch,heads,q,kv", [(1, 4, 128, 4096), (4, 8, 128, 8192), (1, 16, 512, 32768)])
def test_bounded_overrides_use_declared_geometry(batch, heads, q, kv, paged, d, arch, wants_stats, monkeypatch):
    # An explicit upper bound permits the same plan-time policy as the fixed
    # declaration. Do not pin a split count or a winning engine.
    from cudnn.frost import buffers

    monkeypatch.setattr(buffers, "_cutedsl_has_sm107", lambda: True)
    spec = next(s for s in ENGINE_SPECS if s.name == "sdpa_fwd_prefill_" + arch)
    args = dict(
        b=batch,
        h_q=heads,
        h_kv=heads // 4 if paged else heads,
        s_q=q,
        s_kv=kv,
        device_sm_count=148,
        device_cc=(10, 7) if arch == "sm107" else (10, 0),
        d_qk=d,
        wants_stats=wants_stats,
    )
    facts = _paged_split_facts if paged else _mla_split_facts
    choose = heur.paged_thd_split_choice if paged else heur.nonpaged_thd_split_choice
    exact = facts(**args)
    bounded = facts(**args, shape_overrides=True, max_total_seq_len_q=batch * q)
    assert choose(spec.capabilities, bounded) == choose(spec.capabilities, exact)
    unbounded = facts(**args, shape_overrides=True, max_total_seq_len_q=None)
    if unbounded_override_split(unbounded) and device_split_domain(spec.capabilities, unbounded):
        # A fixed partial budget lets the declared choice stand; the device picks the count at launch.
        assert choose(spec.capabilities, unbounded) == choose(spec.capabilities, exact)
    else:
        assert choose(spec.capabilities, unbounded) == (1, False)


@requires_dsl
@pytest.mark.parametrize("device_cc", [(10, 0), (10, 3), (10, 7)])
@pytest.mark.parametrize("pack_gqa", [False, True])
def test_nonpaged_d128_split_explicit_contract(device_cc, pack_gqa, monkeypatch):
    """New packed geometry is legal only with its matching native binder."""
    from cudnn.frost import buffers

    monkeypatch.setattr(buffers, "_cutedsl_has_sm107", lambda: True)
    spec = next(s for s in ENGINE_SPECS if s.name == ("sdpa_fwd_sm107_shared_single_q" if device_cc == (10, 7) else "sdpa_fwd_sm100_d128_single_q"))
    facts = _mla_split_facts(d_qk=128, h_q=8, h_kv=2, device_cc=device_cc)
    knobs = heur.SdpaFwdKnobs(cga=1, split_kv=3, pack_gqa=pack_gqa)
    assert mismatch(spec.capabilities, facts, knobs) is None
    unsplit = mismatch(spec.capabilities, facts, replace(knobs, split_kv=1))
    if device_cc == (10, 7):
        assert unsplit is not None
        native = next(s for s in ENGINE_SPECS if s.name == "sdpa_fwd_sm107_d128_multi_q")
        assert mismatch(native.capabilities, facts, replace(knobs, split_kv=1)) is None
    else:
        assert unsplit is not None
    for invalid in (replace(facts, has_sink=True), replace(facts, has_epilogue_gate=True), replace(facts, d_qk=256, d_v=256)):
        assert mismatch(spec.capabilities, invalid, knobs) is not None
    mla = replace(facts, d_qk=192)
    mla_spec = _d192_owner(mla, knobs, spec)
    assert mismatch(mla_spec.capabilities, mla, replace(knobs, pack_gqa=False)) is None
    previous = type("PreviousNativeBinder", (), {"supports_nonpaged_packed_split": True, "supports_paged_packed_split": True})
    monkeypatch.setattr(cudnn._pybind_module, "_SdpaThdBinder", previous)
    assert "matching native" in mismatch(spec.capabilities, facts, knobs)
    assert "matching native" in mismatch(mla_spec.capabilities, mla, replace(knobs, pack_gqa=False))


@requires_dsl
@pytest.mark.parametrize("group", [1, 2, 4, 8, 16])
@pytest.mark.parametrize("causal", [True, False])
@pytest.mark.parametrize("batch,q,kv", [(1, 2048, 2048), (4, 128, 16384), (8, 128, 512), (16, 128, 1024), (2, 1024, 32768)])
@pytest.mark.parametrize("dtype", [cudnn.data_type.BFLOAT16, cudnn.data_type.HALF])
def test_nonpaged_d128_thd_lead_serves_a_valid_packed_first_plan(group, causal, batch, q, kv, dtype):
    """An unsplit THD lead is backed by the packed plan it puts first, and every first plan is legal."""
    from cudnn.sdpa.fwd import placement

    facts = _mla_split_facts(d_qk=128, b=batch, h_q=64, h_kv=64 // group, s_q=q, s_kv=kv, causal=causal, bottom_right=causal, dtype=dtype)
    first = heur._knob_sets(SPEC, facts)[0]
    assert mismatch(SPEC.capabilities, facts, first) is None
    if placement._place_sm100_f16(SPEC.capabilities, facts) == placement.LEAD and heur.nonpaged_thd_split_choice(SPEC.capabilities, facts)[0] == 1:
        assert (first.pack_gqa or facts.h_q == facts.h_kv) and first.split_kv in (None, 1)  # MHA leads unpacked


@pytest.mark.parametrize("device_cc", [(10, 0), (10, 3)])
def test_nonpaged_d128_mha_thd_lead_follows_the_module_bounds(device_cc, monkeypatch):
    """Unpacked MHA d128 causal THD leads where the rule's own constants say so: a declaration without a prefix chunk (equal
    extents, equal totals when declared), a cache of at least NONPAGED_D128_MHA_THD_MIN_KV_TOKENS and
    NONPAGED_D128_MHA_THD_MIN_TOKENS declared Q tokens per sequence, on a cc in NONPAGED_D128_MHA_THD_CCS.  The bounds are read
    from the module and moved under a monkeypatch, so no measured boundary is pinned; the declaration contract and the structural
    exclusions (a Q total alone, HALF, non-causal, windowed, another cc) are the test."""
    from cudnn.sdpa.fwd import placement

    min_tokens, min_kv = placement.NONPAGED_D128_MHA_THD_MIN_TOKENS, placement.NONPAGED_D128_MHA_THD_MIN_KV_TOKENS
    s = max(min_tokens, min_kv)

    def place(**kw):
        base = dict(d_qk=128, b=4, h_q=32, h_kv=32, s_q=s, s_kv=s, causal=True, bottom_right=True, dtype=cudnn.data_type.BFLOAT16, device_cc=device_cc)
        return placement._place_sm100_f16(SPEC.capabilities, _mla_split_facts(**{**base, **kw}))

    assert place() == placement.LEAD
    assert place(s_q=min_kv - 1, s_kv=min_kv - 1) == placement.TRAIL  # the cache floor
    assert place(max_total_seq_len_q=4 * (min_tokens - 1), max_total_seq_len_kv=4 * (min_tokens - 1)) == placement.TRAIL  # below the per-sequence tokens
    assert place(max_total_seq_len_q=4 * min_tokens, max_total_seq_len_kv=4 * min_tokens) == placement.LEAD  # at them
    with monkeypatch.context() as m:
        m.setattr(placement, "NONPAGED_D128_MHA_THD_MIN_KV_TOKENS", 2 * s)
        assert place() == placement.TRAIL
        assert place(s_q=2 * s, s_kv=2 * s) == placement.LEAD
    # Declarations that admit a chunk over a longer cache.
    assert place(s_q=s // 2) == placement.TRAIL  # unequal extents
    assert place(max_total_seq_len_q=2 * s) == placement.TRAIL  # a Q total declared alone
    cache = dict(b=4096, s_q=16 * s, s_kv=16 * s)
    assert place(**cache) == placement.LEAD  # a cache-shape declaration
    assert place(**cache, max_total_seq_len_q=4 * s) == placement.TRAIL  # a Q total declared alone
    assert place(**cache, max_total_seq_len_q=4 * s, max_total_seq_len_kv=4 * s) == placement.TRAIL  # equal totals, a few tokens per declared sequence
    for other in (
        dict(dtype=cudnn.data_type.HALF),
        dict(causal=False, bottom_right=False),
        dict(window_left=128),
        dict(max_total_seq_len_q=0),  # an explicit zero total
        dict(device_cc=(12, 0)),
    ):
        assert place(**other) == placement.TRAIL, other


@pytest.mark.parametrize("device_cc", [(10, 0), (10, 3)])
@pytest.mark.parametrize("h_q,h_kv", [(32, 4), (32, 32), (64, 8)])
def test_nonpaged_d64_thd_lead_follows_the_module_bounds(device_cc, h_q, h_kv, monkeypatch):
    """Unpacked d64 causal THD leads where NONPAGED_D64_THD_MIN_TOKENS (the per-sequence Q tokens and the cache floor) and
    NONPAGED_D64_THD_CCS say so, under a declaration without a prefix chunk; the bounds are read from the module and moved under a
    monkeypatch, the declaration contract and the structural exclusions are the test."""
    from cudnn.sdpa.fwd import placement

    s = placement.NONPAGED_D64_THD_MIN_TOKENS

    def place(**kw):
        base = dict(
            d_qk=64, d_v=64, b=4, h_q=h_q, h_kv=h_kv, s_q=s, s_kv=s, causal=True, bottom_right=True, dtype=cudnn.data_type.BFLOAT16, device_cc=device_cc
        )
        return placement._place_sm100_f16(SPEC.capabilities, _mla_split_facts(**{**base, **kw}))

    assert place() == placement.LEAD
    assert place(s_q=s - 1, s_kv=s - 1) == placement.TRAIL  # the cache floor
    assert place(s_q=2 * s, s_kv=2 * s, max_total_seq_len_q=4 * (s - 1), max_total_seq_len_kv=4 * (s - 1)) == placement.TRAIL  # below the per-sequence tokens
    assert place(s_q=2 * s, s_kv=2 * s, max_total_seq_len_q=4 * s, max_total_seq_len_kv=4 * s) == placement.LEAD  # at them
    with monkeypatch.context() as m:
        m.setattr(placement, "NONPAGED_D64_THD_MIN_TOKENS", 2 * s)
        assert place() == placement.TRAIL
        assert place(s_q=2 * s, s_kv=2 * s) == placement.LEAD
    assert place(s_q=2 * s, s_kv=8 * s) == placement.TRAIL  # unequal extents: a chunk over a longer cache
    assert place(s_q=8 * s, s_kv=8 * s, max_total_seq_len_q=16 * s) == placement.TRAIL  # a Q total declared alone
    cache = dict(b=4096, s_q=128 * s, s_kv=128 * s)
    assert place(**cache) == placement.LEAD  # a cache-shape declaration
    assert place(**cache, max_total_seq_len_q=32 * s) == placement.TRAIL  # a Q total declared alone
    assert place(**cache, max_total_seq_len_q=32 * s, max_total_seq_len_kv=32 * s) == placement.TRAIL  # equal totals, a few tokens per declared sequence
    for other in (
        dict(dtype=cudnn.data_type.HALF),
        dict(causal=False, bottom_right=False),
        dict(window_left=128),
        dict(max_total_seq_len_q=0),  # an explicit zero total
        dict(device_cc=(12, 0)),
    ):
        assert place(**other) == placement.TRAIL, other


@requires_dsl
@pytest.mark.parametrize("batch,h_q,h_kv,q,kv", [(2, 8, 2, 128, 16384), (1, 32, 4, 64, 32768), (4, 16, 16, 257, 8192), (2, 16, 2, 8, 16384)])
@pytest.mark.parametrize("bounded_total", [False, True])
def test_nonpaged_d128_rubin_split_obeys_physical_wave_budget(monkeypatch, batch, h_q, h_kv, q, kv, bounded_total):
    from cudnn.frost import buffers

    monkeypatch.setattr(buffers, "_cutedsl_has_sm107", lambda: True)
    spec = sm100_legacy_policy_spec("sdpa_fwd_prefill_sm107")
    total = q + batch - 1 if bounded_total else None
    facts = _mla_split_facts(d_qk=128, b=batch, h_q=h_q, h_kv=h_kv, s_q=q, s_kv=kv, device_cc=(10, 7), device_sm_count=204, max_total_seq_len_q=total)
    splits, packed = heur.nonpaged_thd_split_choice(spec.capabilities, facts)
    if splits > 1:
        # Count the selected candidate's physical CTAs, including a possible
        # partial tile per sequence, without pinning its split or pack choice.
        group = h_q // h_kv if packed else 1
        rows = 128 // group
        # Independently enumerate the shortest sequence that needs each
        # tile count, then all small-batch distributions within the capacity.
        lengths = [0, *range(1, q + 1, rows)]
        tiles = max(
            sum(len(range(0, length, rows)) for length in batch_lengths)
            for batch_lengths in product(lengths, repeat=batch)
            if total is None or sum(batch_lengths) <= total
        )
        # Rubin's budget: two waves.
        assert tiles * (h_q // group) * splits <= 2 * 204
        assert len(range(0, kv, 128)) // splits >= 4
        owner, record = _rubin_record(facts, heur.SdpaFwdKnobs(cga=1, split_kv=splits, pack_gqa=packed))
        assert mismatch(owner.capabilities, facts, record) is None


@requires_dsl
@pytest.mark.parametrize("device_cc", [(10, 0), (10, 3)])
@pytest.mark.parametrize("dtype", [cudnn.data_type.BFLOAT16, cudnn.data_type.HALF])
@pytest.mark.parametrize("mask", ["bottom_right", "top_left", "none"])
def test_sm100_nonpaged_d128_mha_thd_leads_with_the_single_cta_body(device_cc, dtype, mask):
    """A nonpaged D128 half THD graph with one query head per KV head lists the single-CTA and the pair tile, both admissible;
    the plan-time THD split choice is the first proposal's split."""
    causal = mask != "none"
    facts = _mla_split_facts(
        d_qk=128,
        b=4,
        h_q=32,
        h_kv=32,
        s_q=4096,
        s_kv=4096,
        causal=causal,
        bottom_right=mask == "bottom_right",
        dtype=dtype,
        device_cc=device_cc,
        max_total_seq_len_q=16384,
        max_total_seq_len_kv=16384,
    )
    assert effective_cgas(SPEC.capabilities, facts, 1) == frozenset({1, 2})
    sets = heur._knob_sets(SPEC, facts)
    assert any(k.cga == 1 and k.split_kv == 1 for k in sets) and any(k.cga == 2 and k.split_kv == 1 for k in sets)
    for k in sets:
        assert mismatch(SPEC.capabilities, facts, k) is None, k
    if mask != "top_left":
        chunk = replace(facts, b=1, s_q=256, s_kv=8192, max_total_seq_len_q=None, max_total_seq_len_kv=None)
        splits, _ = heur.nonpaged_thd_split_choice(SPEC.capabilities, chunk)
        assert (heur._knob_sets(SPEC, chunk)[0].split_kv or 1) == splits


@requires_dsl
@pytest.mark.parametrize(
    "other",
    [
        dict(h_kv=8),
        dict(window_left=512),
        dict(has_sink=True),
        dict(has_bias=True),
        dict(has_kv_mask=True),
        dict(attn_scale_prefolded=True),
        dict(right_band_widening=True, right_bound=16),
    ],
    ids=["gqa", "window", "sink", "bias", "kv_mask", "prefolded_scale", "band"],
)
def test_sm100_d128_thd_graphs_off_the_single_cta_leg_keep_the_pair_tile(other):
    """Grouped heads, a window or band, a sink, a bias, a kv_mask or a pre-folded scale keep the pair tile first, and the
    single-CTA width is not admitted for them."""
    base = dict(d_qk=128, b=4, h_q=32, h_kv=32, s_q=4096, s_kv=4096, causal=True, bottom_right=True, max_total_seq_len_q=16384, max_total_seq_len_kv=16384)
    facts = _mla_split_facts(**{**base, **other})
    assert heur._knob_sets(SPEC, facts)[0].cga == 2
    assert mismatch(SPEC.capabilities, facts, heur.SdpaFwdKnobs(cga=1, split_kv=1, pack_gqa=False, sched_policy=0, tile_m=128, tile_n=128)) is not None


@requires_dsl
def test_nonpaged_d128_rubin_short_kv_split_needs_the_cache_ratio(monkeypatch):
    """Below 2048 tokens the cc 10.7 D128 nonpaged split is proposed only above the module's KV floor and only when the
    cache holds the module's ratio of query rows; the SM100 line keeps its 2048 floor.  Bounds are read from the module,
    so no measured boundary is pinned here."""
    from cudnn.frost import buffers

    monkeypatch.setattr(buffers, "_cutedsl_has_sm107", lambda: True)
    rubin = sm100_legacy_policy_spec("sdpa_fwd_prefill_sm107")
    kv = (heur._SM107_THD_SPLIT_MIN_KV + 2048) // 2
    fits = kv // heur._SM107_THD_SPLIT_SHORT_KV_RATIO
    facts = lambda q, cc, sms: _mla_split_facts(d_qk=128, b=1, h_q=8, h_kv=2, s_q=q, s_kv=kv, device_cc=cc, device_sm_count=sms)
    splits, packed = heur.nonpaged_thd_split_choice(rubin.capabilities, facts(fits, (10, 7), 204))
    assert splits > 1, "an underfilled short-cache launch inside the ratio splits"
    owner, record = _rubin_record(facts(fits, (10, 7), 204), heur.SdpaFwdKnobs(cga=1, split_kv=splits, pack_gqa=packed))
    assert mismatch(owner.capabilities, facts(fits, (10, 7), 204), record) is None
    assert heur.nonpaged_thd_split_choice(rubin.capabilities, facts(fits * 2, (10, 7), 204)) == (1, False), "past the ratio it does not"
    assert heur.nonpaged_thd_split_choice(SPEC.capabilities, facts(fits, (10, 0), 148)) == (1, False), "SM100 keeps 2048"


@pytest.mark.parametrize("split", [1, 2])
@requires_dsl
def test_sm107_paged_d128_cga1_geometry_matches_selected_template(split):
    from cudnn.sdpa.fwd.api_dsl import _load_sm100_kernel_module
    from cudnn.sdpa.fwd.config_sm100 import TemplateParams
    from cudnn.frost.tile_dsl.constants import DTYPE_BF16

    spec = next(s for s in ENGINE_SPECS if s.name == "sdpa_fwd_prefill_sm107")
    facts = _paged_split_facts(device_cc=(10, 7), device_sm_count=204, s_q=65)
    params = TemplateParams(dtype_qkv=DTYPE_BF16, cta_mma=1, thd_varlen=True, paged_kv=True, page_size=16, seq_kv_lens_present=True, split_kv=split)
    mod = _load_sm100_kernel_module((128, 128), params, rubin=True)
    rows = heur._pack_gqa_tile_q(spec.capabilities, facts, 128, 1, split_kv=split)
    assert rows == mod.CGA_TILE_M
    launch = heur._split_launch(spec.capabilities, facts, 128, 128, 1, 4, split_kv=split)
    assert launch.q_tiles == len(range(0, facts.s_q * 4, mod.CGA_TILE_M))


@requires_dsl
def test_sm107_paged_cga1_domain_is_distinct_from_dense_and_quantized(monkeypatch):
    from cudnn.frost import buffers

    monkeypatch.setattr(buffers, "_cutedsl_has_sm107", lambda: True)
    from cudnn.sdpa.fwd.engines import effective_cgas

    spec = next(s for s in ENGINE_SPECS if s.name == "sdpa_fwd_prefill_sm107")
    facts = _paged_split_facts(device_cc=(10, 7), device_sm_count=204)
    for packing in (False, True):
        owner, record = _rubin_record(facts, heur.SdpaFwdKnobs(cga=1, split_kv=1, pack_gqa=packing))
        assert owner.name == "sdpa_fwd_sm107_d128_multi_q"
        assert mismatch(owner.capabilities, facts, record) is None
    assert effective_cgas(spec.capabilities, replace(facts, has_paged_kv=False, page_size=0), 1) == frozenset({1, 2})
    for other in (replace(facts, d_qk=256, d_v=256), replace(facts, is_fp8=True)):
        assert 1 not in effective_cgas(spec.capabilities, other, 1)
    # dense PAGED d128 queries admit native cga1 and cga2 since #2375
    assert effective_cgas(spec.capabilities, replace(facts, thd=False), 1) == frozenset({1, 2})
    # dense d128: cga1 is the shared decode tile (issue #1472)
    assert 1 in effective_cgas(spec.capabilities, replace(facts, thd=False, has_paged_kv=False, page_size=0), 1)


@requires_dsl
@pytest.mark.parametrize("splits", [2, 3, 8])
@pytest.mark.parametrize("cga", [None, 2])
@pytest.mark.parametrize("device_cc", [(10, 0), (10, 3), (10, 7)])
@pytest.mark.parametrize("paged", [False, True])
def test_d256_thd_split_explicit_contract(monkeypatch, splits, cga, device_cc, paged):
    """The D256 packed ABI requires CGA2, half storage and its native binder."""
    from cudnn.frost import buffers

    monkeypatch.setattr(buffers, "_cutedsl_has_sm107", lambda: True)
    spec = next(s for s in ENGINE_SPECS if s.name == ("sdpa_fwd_sm107_shared_d256_lookahead" if device_cc == (10, 7) else "sdpa_fwd_sm100_d256_lookahead"))
    facts = _paged_split_facts(device_cc=device_cc, d_qk=256, d_v=256, has_paged_kv=paged, page_size=16 if paged else 0)
    knobs = heur.SdpaFwdKnobs(cga=cga, split_kv=splits, pack_gqa=False)
    assert mismatch(spec.capabilities, facts, knobs) is None
    assert heur.SdpaFwdKnobs.from_public({int(k): v for k, v in knobs.to_public().items()}) == knobs
    assert mismatch(spec.capabilities, facts, replace(knobs, cga=1)) is not None
    packed = replace(knobs, pack_gqa=True)
    if paged and device_cc in ((10, 0), (10, 3)):
        assert mismatch(spec.capabilities, facts, packed) is None
        assert heur.SdpaFwdKnobs.from_public({int(k): v for k, v in packed.to_public().items()}) == packed
    else:
        assert mismatch(spec.capabilities, facts, packed) is not None
    for invalid in (
        replace(facts, has_sink=True),
        replace(facts, has_epilogue_gate=True),
        replace(facts, attn_scale_prefolded=True),
        replace(facts, wants_stats=True, stats_t=SimpleNamespace(ragged_offset=None)),
    ):
        assert mismatch(spec.capabilities, invalid, knobs) is not None
    previous = type("PreviousNativeBinder", (), {"supports_paged_packed_split": True})
    monkeypatch.setattr(cudnn._pybind_module, "_SdpaThdBinder", previous)
    assert "matching native" in mismatch(spec.capabilities, facts, knobs)
    unsplit_spec = next(s for s in ENGINE_SPECS if s.name == "sdpa_fwd_sm107_d256_lookahead") if device_cc == (10, 7) and not paged else spec
    assert mismatch(unsplit_spec.capabilities, facts, replace(knobs, split_kv=1)) is None


@requires_dsl
@pytest.mark.parametrize("device_cc", [(10, 0), (10, 3)])
@pytest.mark.parametrize("splits", [2, 3, 16, 64])
@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("cga", [None, 1])
def test_paged_d64_split_explicit_contract(monkeypatch, device_cc, splits, packed, cga):
    """D64 THD uses its physical-width single-Q tile for explicit splits."""
    facts = _paged_split_facts(device_cc=device_cc, d_qk=64, d_v=64)
    knobs = heur.SdpaFwdKnobs(cga=cga, split_kv=splits, pack_gqa=packed)
    assert mismatch(SPEC.capabilities, facts, knobs) is None
    assert heur.SdpaFwdKnobs.from_public({int(k): v for k, v in knobs.to_public().items()}) == knobs
    assert mismatch(SPEC.capabilities, facts, replace(knobs, cga=2)) is not None
    # Unsplit D64 PackGQA uses the shared final-output prefill body. Its
    # N128 path is independent of the single-CTA split geometry above.
    unsplit = replace(knobs, split_kv=1, pack_gqa=True, tile_n=128)
    assert mismatch(SPEC.capabilities, facts, unsplit) is None
    assert mismatch(SPEC.capabilities, facts, replace(unsplit, cga=2)) is None
    assert mismatch(SPEC.capabilities, facts, replace(unsplit, tile_n=64)) is not None
    assert mismatch(SPEC.capabilities, replace(facts, has_paged_kv=False), knobs) is None
    for invalid in (replace(facts, has_sink=True), replace(facts, has_epilogue_gate=True)):
        assert mismatch(SPEC.capabilities, invalid, knobs) is not None
    previous = type("PreviousNativeBinder", (), {"supports_paged_packed_split": True})
    monkeypatch.setattr(cudnn._pybind_module, "_SdpaThdBinder", previous)
    assert "matching native" in mismatch(SPEC.capabilities, facts, knobs)
    assert mismatch(SPEC.capabilities, facts, replace(knobs, split_kv=1, pack_gqa=False)) is None


@requires_dsl
@pytest.mark.parametrize("split", [1, 2, 3])
def test_d64_paged_split_geometry_matches_selected_template(split):
    from cudnn.sdpa.fwd.api_dsl import _load_sm100_kernel_module
    from cudnn.sdpa.fwd.config_sm100 import TemplateParams
    from cudnn.frost.tile_dsl.constants import DTYPE_BF16

    facts = _paged_split_facts(d_qk=64, d_v=64, s_q=257)
    params = TemplateParams(
        dtype_qkv=DTYPE_BF16,
        d_flavor=64,
        cta_mma=1,
        decode_tile=split > 1,
        thd_varlen=True,
        paged_kv=True,
        page_size=16,
        seq_kv_lens_present=True,
        split_kv=split,
    )
    mod = _load_sm100_kernel_module((64, 64), params)
    assert heur._pack_gqa_tile_q(SPEC.capabilities, facts, 128, 1, split_kv=split) == mod.CGA_TILE_M
    launch = heur._split_launch(SPEC.capabilities, facts, 128, 128, 1, 1, split_kv=split)
    assert launch.q_tiles == len(range(0, facts.s_q, mod.CGA_TILE_M))


@pytest.mark.parametrize("batch,max_q,group", [(1, 129, 1), (2, 129, 1), (3, 17, 8), (3, 33, 4), (4, 9, 16), (3, 0, 4)])
def test_d128_thd_grid_bound_matches_all_ragged_partitions(batch, max_q, group):
    """Declared packed capacity bounds every legal distribution, including empty slots."""
    # Enumerate real sequence tiles instead of mirroring the closed-form bound.
    by_total = [0] * (batch * max_q + 1)
    for lengths in product(range(max_q + 1), repeat=batch):
        units = sum(len(range(0, q * group, 128)) for q in lengths) * 2
        total = sum(lengths)
        by_total[total] = max(by_total[total], units)
    facts = _paged_split_facts(b=batch, h_q=2 * group, h_kv=2, s_q=max_q)
    worst = 0
    for total, units in enumerate(by_total):
        worst = max(worst, units)
        bounded = replace(facts, max_total_seq_len_q=total)
        assert heur._d128_thd_split_units(bounded, group) == worst
    assert heur._d128_thd_split_units(facts, group) == worst


@requires_dsl
@pytest.mark.parametrize("device_cc", [(10, 0), (10, 7)])
@pytest.mark.parametrize("group", [1, 4, 8])
@pytest.mark.parametrize("shape_overrides", [False, True])
@pytest.mark.parametrize("wants_stats", [False, True])
def test_paged_split_redundant_sequence_bound_preserves_geometry(device_cc, group, shape_overrides, wants_stats):
    """A total-token bound already limits every sequence; extra rectangular slack adds no work."""
    spec = next(s for s in ENGINE_SPECS if s.name == ("sdpa_fwd_prefill_sm107" if device_cc == (10, 7) else "sdpa_fwd_prefill_sm100"))
    facts = _paged_split_facts(
        device_cc=device_cc,
        device_sm_count=204,
        b=3,
        h_q=4 * group,
        h_kv=4,
        s_q=127,
        max_total_seq_len_q=127,
        shape_overrides=shape_overrides,
        wants_stats=wants_stats,
    )
    # Both declarations admit exactly the same query-length distributions.
    # Compare them to each other, without pinning a winning split or packing.
    assert heur.paged_thd_split_choice(spec.capabilities, facts) == heur.paged_thd_split_choice(spec.capabilities, replace(facts, s_q=1024))


@requires_dsl
def test_paged_split_empty_declared_capacity_has_no_division():
    spec = next(s for s in ENGINE_SPECS if s.name == "sdpa_fwd_prefill_sm107")
    facts = _paged_split_facts(device_cc=(10, 7), max_total_seq_len_q=0)
    assert heur.paged_thd_split_choice(spec.capabilities, facts)[0] == 1


@requires_dsl
@pytest.mark.L0
def test_sm120_thd_packs_short_plain_gqa_first():
    """SM120 THD queries rank the packed set first only on a short, plain GQA graph at D64 / D128 whose packed launch fills
    _SM120_THD_PACK_MIN_UNITS or, over paged K/V, splits KV; a longer query, a window, a sink, MHA, a small unsplit packed launch,
    a group the tile cannot hold or a wider head keep unpacked first."""
    spec = next(s for s in ENGINE_SPECS if s.name == "sdpa_fwd_prefill_sm120")
    base = dict(thd=True, has_paged_kv=True, page_size=16, causal=True, bottom_right=True, device_cc=(12, 0), device_sm_count=188)
    base.update(s_kv=4096, b=16, h_q=64, h_kv=8, s_q=16)

    def first_packed(**over):
        sets = heur._knob_sets(spec, _facts(**{**base, **over}))
        return bool(sets) and bool(sets[0].pack_gqa)

    max_sq = heur._SM120_THD_PACK_MAX_SQ
    for d in (64, 128):
        assert first_packed(d_qk=d, d_v=d)
        assert first_packed(d_qk=d, d_v=d, s_q=max_sq)
        assert not first_packed(d_qk=d, d_v=d, s_q=max_sq + 1)
        small = dict(b=1, h_q=16, h_kv=2, s_q=2)
        assert first_packed(d_qk=d, d_v=d, **small)
        for over in (dict(window_left=127), dict(has_sink=True), dict(h_kv=64), dict(small, has_paged_kv=False), dict(h_q=192, h_kv=1)):
            assert not first_packed(d_qk=d, d_v=d, **over), over
    assert not first_packed(d_qk=192, d_v=128)


@requires_dsl
@pytest.mark.L0
def test_sm120_paged_mtp_body_small_launch_leads_on_the_packed_split():
    """SM120 paged D128 MTP whose packed rows pass the decode tile: a small plain launch leads with a packed KV split on the smallest
    packed tile holding the rows (the 128-row tile past it) and its narrowest KV tile, and placement leads that plan; a filled launch, a window or a sink
    keeps the unsplit first plan."""
    from cudnn.sdpa.fwd import placement

    spec = next(s for s in ENGINE_SPECS if s.name == "sdpa_fwd_prefill_sm120")
    general = next(s for s in ENGINE_SPECS if s.name == "sdpa_fwd_sm120_f16_general")
    base = dict(has_paged_kv=True, page_size=16, padded=True, causal=True, bottom_right=True, device_cc=(12, 0), device_sm_count=188)
    base.update(s_kv=131072, b=1, d_qk=128, d_v=128)
    max_units = heur._SM120_PAGED_BODY_SPLIT_MAX_UNITS

    def first(**over):
        facts = _facts(**{**base, **over})
        sets = heur._knob_sets(spec, facts)
        with heur.holding_plan(facts, general, sets[0]):
            return sets[0], placement.place(spec, facts) == placement.LEAD, sets

    for h_q, h_kv, s_q in ((10, 1, 4), (6, 1, 8), (40, 8, 8), (80, 8, 8), (80, 8, 16)):
        rows = s_q * (h_q // h_kv)
        assert rows > 32
        for b in (1, 8, 64):
            knobs, lead, sets = first(h_q=h_q, h_kv=h_kv, s_q=s_q, b=b)
            small = b * h_kv * -(-rows // 128) <= max_units
            assert (knobs.split_kv > 1) == small, (h_q, h_kv, s_q, b)
            if small:
                assert knobs.pack_gqa and lead, (h_q, h_kv, s_q, b)
                assert knobs.tile_m >= min(rows, 128) and (knobs.tile_m == 64 or rows > 64), (h_q, h_kv, s_q, b)
                same_tile = [k.tile_n for k in sets if k.pack_gqa and k.split_kv > 1 and k.tile_m == knobs.tile_m]
                assert knobs.tile_n == min(same_tile), (h_q, h_kv, s_q, b)
        for over in (dict(window_left=1023), dict(has_sink=True)):
            facts = _facts(**{**base, "h_q": h_q, "h_kv": h_kv, "s_q": s_q, **over})
            assert heur._sm120_paged_body_split(facts, heur._knob_sets(spec, facts)) is None, (h_q, h_kv, s_q, over)


@pytest.mark.L0
def test_sm120_paged_mtp_d192x128_past_the_decode_tile_leads_frost():
    """SM120 paged D192 / V128 MTP whose packed rows pass the decode tile, causal bottom-right or unmasked: FROST leads the backend
    exactly when its first plan packs the group; a small launch leads with the packed KV split on the smallest packed tile holding the
    rows at its narrowest KV tile, a filled launch keeps its unsplit first plan; a window, a sink, FP8 K/V or GB10 (cc 12.1, unmeasured)
    leave the domain."""
    from cudnn.sdpa.fwd import placement

    spec = next(s for s in ENGINE_SPECS if s.name == "sdpa_fwd_prefill_sm120")
    general = next(s for s in ENGINE_SPECS if s.name == "sdpa_fwd_sm120_f16_general")
    base = dict(has_paged_kv=True, page_size=16, padded=True, device_cc=(12, 0), device_sm_count=188, s_kv=131072, b=1, d_qk=192, d_v=128)
    masks = (dict(causal=True, bottom_right=True), dict(causal=False, bottom_right=False))
    max_units = heur._SM120_PAGED_BODY_SPLIT_MAX_UNITS

    def first(**over):
        facts = _facts(**{**base, **over})
        sets = heur._knob_sets(spec, facts)
        with heur.holding_plan(facts, general, sets[0]):
            return sets[0], placement.place(spec, facts) == placement.LEAD, sets

    for (h_q, h_kv, s_q), b, mask in product(((64, 4, 4), (64, 4, 8), (64, 8, 8), (32, 2, 3), (128, 8, 16)), (1, 8, 64), masks):
        rows = s_q * (h_q // h_kv)
        assert rows > 32
        knobs, lead, sets = first(h_q=h_q, h_kv=h_kv, s_q=s_q, b=b, **mask)
        assert lead == bool(knobs.pack_gqa), (h_q, h_kv, s_q, b, mask)
        small = b * h_kv * -(-rows // 128) <= max_units
        assert (knobs.split_kv > 1) == small, (h_q, h_kv, s_q, b, mask)
        if small:
            assert knobs.pack_gqa and knobs.tile_m >= min(rows, 128), (h_q, h_kv, s_q, b, mask)
            assert not any(k.pack_gqa and k.split_kv > 1 and rows <= k.tile_m < knobs.tile_m for k in sets), (h_q, h_kv, s_q, b, mask)
            same_tile = [k.tile_n for k in sets if k.pack_gqa and k.split_kv > 1 and k.tile_m == knobs.tile_m]
            assert knobs.tile_n == min(same_tile), (h_q, h_kv, s_q, b, mask)
    knobs, lead, _ = first(h_q=128, h_kv=8, s_q=6, b=16, s_kv=163947, page_size=64, **masks[1])
    assert not knobs.pack_gqa and not lead
    for over in (dict(window_left=1023), dict(has_sink=True), dict(kv_dtype=cudnn.data_type.FP8_E4M3), dict(device_cc=(12, 1), device_sm_count=48)):
        facts = _facts(**{**base, "h_q": 64, "h_kv": 4, "s_q": 4, "causal": True, "bottom_right": True, **over})
        assert not heur._sm120_paged_mtp_d192x128(facts), over


@requires_dsl
@pytest.mark.L0
def test_sm120_paged_mtp_decode_shaped_small_launch_takes_the_packed_split():
    """SM120 paged D64 / D128 MTP whose packed rows fit the decode tile: a small plain launch leaves it for the packed KV split on
    the 64-row tile, which placement leads; a launch past the unit bound, one-row queries, a sink and a short cache keep the decode
    tile."""
    from cudnn.sdpa.fwd import placement

    spec = next(s for s in ENGINE_SPECS if s.name == "sdpa_fwd_prefill_sm120")
    general = next(s for s in ENGINE_SPECS if s.name == "sdpa_fwd_sm120_f16_general")
    base = dict(has_paged_kv=True, page_size=16, padded=True, causal=True, bottom_right=True, device_cc=(12, 0), device_sm_count=188, s_kv=131072)
    max_units = heur._SM120_PAGED_BODY_SPLIT_MAX_UNITS

    def first(**over):
        facts = _facts(**{**base, **over})
        sets = heur._knob_sets(spec, facts)
        with heur.holding_plan(facts, general, sets[0]):
            return sets[0], placement.place(spec, facts) == placement.LEAD

    for d, (h_q, h_kv, s_q) in product((64, 128), ((6, 1, 4), (8, 2, 4), (16, 8, 2), (4, 1, 8))):
        assert 1 < s_q * (h_q // h_kv) <= 32
        for b in (1, 4, 2 * max_units):
            knobs, lead = first(d_qk=d, d_v=d, h_q=h_q, h_kv=h_kv, s_q=s_q, b=b)
            if b * h_kv <= max_units:
                assert knobs.tile_m == 64 and knobs.pack_gqa and knobs.split_kv > 1 and lead, (d, h_q, h_kv, s_q, b)
            else:
                assert knobs.tile_m in (16, 32), (d, h_q, h_kv, s_q, b)
        for over in (dict(s_q=1), dict(has_sink=True), dict(s_kv=16), dict(s_kv=heur._SM120_PAGED_MTP_OFF_DECODE_MIN_KV - 1)):
            knobs, _ = first(**{"d_qk": d, "d_v": d, "h_q": h_q, "h_kv": h_kv, "s_q": s_q, "b": 1, **over})
            assert knobs.tile_m in (16, 32), (d, h_q, h_kv, s_q, over)


@requires_dsl
@pytest.mark.L0
def test_sm120_thd_wide_short_query_takes_the_64_row_tile():
    """SM120 THD queries over paged K/V with a wide D_v < D_qk head take the 64-row query tile while one such tile holds every
    query, at any launch size or mask; a longer query, equal widths and an unmeasured padded width (D256/V248) keep the 128-row tile."""
    from cudnn.sdpa.fwd.kernels.sm120.half_exact_contract import GENERAL

    spec = next(s for s in ENGINE_SPECS if s.name == GENERAL)
    base = dict(thd=True, has_paged_kv=True, page_size=16, causal=True, bottom_right=True, device_cc=(12, 0), device_sm_count=188)
    base.update(s_kv=4096, h_q=16, h_kv=2)

    def tile_m(**over):
        return heur._sm120_tiles(spec.capabilities, _facts(**{**base, **over}))[0]

    rows = heur._SM120_THD_WIDE_SHORT_TILE_M
    for d_qk, b, mask in product((192, 256), (1, 64), (dict(), dict(window_left=127), dict(has_sink=True))):
        for s_q in (2, rows // 2, rows):
            assert tile_m(d_qk=d_qk, d_v=128, b=b, s_q=s_q, **mask) == 64, (d_qk, b, s_q, mask)
        assert tile_m(d_qk=d_qk, d_v=128, b=b, s_q=rows + 1, **mask) == 128, (d_qk, b, mask)
        assert d_qk != 192 or tile_m(d_qk=d_qk, d_v=d_qk, b=b, s_q=rows, **mask) == 128, (b, mask)
        assert d_qk != 256 or tile_m(d_qk=d_qk, d_v=248, b=b, s_q=8, **mask) == 128, (b, mask)


@requires_dsl
@pytest.mark.L0
@pytest.mark.parametrize("device_cc,sm_count", [((12, 1), 48), ((12, 0), 188)])
def test_sm120_dense_mha_prices_tile_and_split_together(device_cc, sm_count):
    """A dense MHA half prefill on SM120 leads with the (tile, split) choose_split_kv prices cheapest: the tile minimizes
    _sm120_tile_cost and the lead split is that tile's own split. Other graphs keep the tile rule."""
    spec = next(s for s in ENGINE_SPECS if s.name == "sdpa_fwd_prefill_sm120")
    caps = spec.capabilities

    def facts(**kw):
        return _facts(**{**dict(h_kv=kw.get("h_q", 32), device_cc=device_cc, device_sm_count=sm_count), **kw})

    for b, h, s_q, s_kv, d, causal in product((1, 4), (8, 32), (33, 2048), (33, 4096, 62208), (64, 128), (False, True)):
        f = facts(b=b, h_q=h, s_q=s_q, s_kv=s_kv, d_qk=d, d_v=d, causal=causal, bottom_right=causal)
        assert heur._sm120_priced_tiles(caps, f)
        lead = heur._knob_sets(spec, f)[0]
        tiles = [t for t in heur._SM120_KV_TILE_PRICE if heur._sm120_fits_smem(f, *t)]
        assert (lead.tile_m, lead.tile_n) == min(tiles, key=lambda t: heur._sm120_tile_cost(caps, f, *t))
        launch = heur._split_launch(caps, f, lead.tile_m, lead.tile_n, None, 1)
        split, _ = heur.split_kv_choice(
            q_tiles=launch.q_tiles,
            heads_q=launch.heads_q,
            batch=b,
            kv_tiles=launch.kv_tiles,
            sm_count=sm_count,
            combine_rows=s_q * h * b,
            serial_combine=s_q >= heur._SERIAL_COMBINE_MIN_SQ,
            **heur._sm120_split_model(lead.tile_m, lead.tile_n),
        )
        assert lead.split_kv == split, (b, h, s_q, s_kv, d, causal)
    for unpriced in (
        dict(h_kv=4),
        dict(thd=True),
        dict(has_paged_kv=True, page_size=16),
        dict(window_left=127),
        dict(has_sink=True),
        dict(d_qk=256, d_v=256),
        dict(causal=True),
    ):
        assert not heur._sm120_priced_tiles(caps, facts(b=1, h_q=32, s_q=33, s_kv=4096, **unpriced)), unpriced
    assert heur._sm120_priced_tiles(caps, facts(b=1, h_q=32, s_q=33, s_kv=4096, causal=True, bottom_right=True))


@requires_dsl
@pytest.mark.parametrize(
    "row,device_cc,sm_count,dtype",
    [
        ("sdpa_fwd_prefill_sm120", (12, 0), 188, cudnn.data_type.BFLOAT16),
        ("sdpa_fwd_prefill_sm120_fp8", (12, 0), 188, cudnn.data_type.FP8_E4M3),
        ("sdpa_fwd_prefill_sm100", (10, 0), 148, cudnn.data_type.BFLOAT16),
    ],
)
def test_split_chooser_receives_the_row_cost_profile(monkeypatch, row, device_cc, sm_count, dtype):
    """SM120 half hands its own split floor/coefficient to the shared chooser; the SM100 half row's d128 decode (this S_q 4 graph) its
    decode constants (test_sm100_decode_split_uses_its_own_constants); FP8 keeps the defaults."""
    spec = next(s for s in ENGINE_SPECS if s.name == row)
    seen = []
    real = heur.choose_split_kv
    monkeypatch.setattr(heur, "choose_split_kv", lambda **kw: seen.append(kw) or real(**kw))
    heur._knob_sets(
        spec,
        _facts(
            b=1,
            h_q=8,
            h_kv=1,
            s_q=4,
            s_kv=8192,
            causal=True,
            bottom_right=True,
            device_cc=device_cc,
            device_sm_count=sm_count,
            dtype=dtype,
            is_fp8=dtype == cudnn.data_type.FP8_E4M3,
        ),
    )
    assert seen
    sm120 = row == "sdpa_fwd_prefill_sm120"
    sm100_decode = row == "sdpa_fwd_prefill_sm100"
    assert not sm100_decode or any("combine_launch" in kw for kw in seen)
    for kw in seen:
        assert kw.get("min_tiles") == (heur._SM120_SPLIT_KV_MIN_TILES if sm120 else None)
        floor = heur._SM100_DECODE_SPLIT["combine_floor"] if "combine_launch" in kw else None
        assert kw.get("combine_floor") == (heur._SM120_SPLIT_KV_COMBINE_FLOOR if sm120 else floor)


@requires_dsl
@pytest.mark.parametrize(
    "s_q,causal,window,sink,d,sm90",
    [
        (1, False, None, False, 128, True),  # a single-row graph's facts drop its no-op causal mask
        (4, True, None, False, 128, True),
        (16, True, None, False, 256, True),
        (4, True, 128, False, 128, False),
        (4, True, None, True, 128, False),
        (32, True, None, False, 128, False),
        (4, True, None, True, 64, True),
    ],
)
def test_sm90_decode_split_uses_its_own_constants(monkeypatch, s_q, causal, window, sink, d, sm90):
    """SM90 half decode (S_q <= 16, no window, the calibrated head dims; a sink only at D64) hands the chooser SM90's constants; the
    rest of the row keeps the shared ones."""
    from cudnn.sdpa.fwd.engines import _sm90_spec

    spec = _sm90_spec()
    seen = []
    real = heur.choose_split_kv
    monkeypatch.setattr(heur, "choose_split_kv", lambda **kw: seen.append(kw) or real(**kw))
    facts = _facts(b=1, h_q=16, h_kv=2, s_q=s_q, s_kv=32768, d_qk=d, d_v=d, causal=causal, bottom_right=True, window_left=window, has_sink=sink)
    heur._knob_sets(spec, replace(facts, device_cc=(9, 0), device_sm_count=132))
    want = (heur._SM90_SPLIT_KV_CTA_COST, heur._SM90_SPLIT_KV_COMBINE_COST, heur._SM90_SPLIT_KV_COMBINE_FLOOR) if sm90 else (None, None, None)
    assert seen or not sm90
    for kw in seen:
        assert (kw.get("cta_cost"), kw.get("combine_cost"), kw.get("combine_floor")) == want


@requires_dsl
@pytest.mark.parametrize(
    "s_q,causal,window,sink,d,cc,own",
    [
        (1, False, None, False, 128, (10, 0), True),  # a single-row graph's facts drop its no-op causal mask
        (2, True, None, False, 128, (10, 0), True),
        (8, True, None, False, 128, (10, 0), True),
        (2, True, None, False, 128, (10, 3), False),
        (2, True, None, False, 128, (10, 0, 152), True),  # a Grace-Blackwell board (152 SMs)
        (2, True, None, False, 128, (10, 0, 160), False),  # an SM count the constants were not timed on
        (16, True, None, False, 128, (10, 0), False),
        (2, True, 128, False, 128, (10, 0), False),
        (2, True, None, True, 128, (10, 0), False),
        (2, True, None, False, 64, (10, 0), False),
        (2, True, None, False, 128, (10, 7), False),
    ],
)
def test_sm100_decode_split_uses_its_own_constants(monkeypatch, s_q, causal, window, sink, d, cc, own):
    """cc 10.0 half d128 decode at cga1 (S_q <= 8, no window or sink) hands the chooser its own constants and the combine-launch
    term, through either row that lowers onto the single-Q tile; the rest keeps the shared ones."""
    from cudnn.sdpa.fwd.engines import _sm100_d192_half_specs, _sm100_spec

    for spec in (_sm100_spec(), _sm100_d192_half_specs()[1]):
        _check_sm100_decode_split_constants(monkeypatch, spec, s_q, causal, window, sink, d, cc, own)


def _check_sm100_decode_split_constants(monkeypatch, spec, s_q, causal, window, sink, d, cc, own):
    sm_count = cc[2] if len(cc) > 2 else 148
    cc = cc[:2]
    seen = []
    real = heur.choose_split_kv
    monkeypatch.setattr(heur, "choose_split_kv", lambda **kw: seen.append(kw) or real(**kw))
    facts = _facts(b=16, h_q=32, h_kv=4, s_q=s_q, s_kv=16384, d_qk=d, d_v=d, causal=causal, bottom_right=True, window_left=window, has_sink=sink)
    heur._knob_sets(spec, replace(facts, device_cc=cc, device_sm_count=sm_count))
    want = dict(heur._SM100_DECODE_SPLIT) if own else {}
    assert seen or not own
    for kw in seen:
        assert {k: kw[k] for k in ("cta_cost", "combine_floor", "combine_launch") if k in kw} == want


@pytest.mark.parametrize("q_tiles,heads_q,batch", [(1, 2, 32), (1, 8, 8), (1, 4, 128), (1, 1, 1), (2, 8, 64)])
@pytest.mark.parametrize("kv_tiles", [4, 8, 32, 128, 512])
def test_combine_launch_never_raises_the_split(q_tiles, heads_q, batch, kv_tiles):
    """A per-launch combine price makes every split dearer by the same amount and unsplit no dearer, so the choice can only fall."""
    picks = [
        heur.choose_split_kv(
            q_tiles=q_tiles, heads_q=heads_q, batch=batch, kv_tiles=kv_tiles, sm_count=148, combine_rows=2 * heads_q * 16 * batch, combine_launch=x
        )
        for x in (0.0, 1.0, 3.0, 10.0, 1e9)
    ]
    assert all(a >= b for a, b in zip(picks, picks[1:]))
    assert picks[-1] == 1


@requires_dsl
@pytest.mark.parametrize("d", [64, 128])
@pytest.mark.parametrize("s_q,window", [(1, None), (1, 128), (4, None), (4, 128)])
@pytest.mark.parametrize("sink", [True, False])
def test_rubin_decode_packing_uses_selected_flavor(monkeypatch, d, s_q, window, sink):
    """D128 retains the shared decode tile; D64 packing keeps its native width.

    Retain the shared decode proposal regression on D128. D64's native packed
    capability is independent of its recommendation rank, including split-KV.
    """
    from cudnn.frost import buffers
    from cudnn.sdpa.fwd.engines import _selected_d_shape

    monkeypatch.setattr(buffers, "_cutedsl_has_sm107", lambda: True)
    spec = next(s for s in ENGINE_SPECS if s.name == "sdpa_fwd_prefill_sm107")
    causal = s_q > 1 or window is not None
    facts = _facts(
        b=128,
        h_q=64,
        h_kv=8,
        s_q=s_q,
        s_kv=131072,
        d_qk=d,
        d_v=d,
        causal=causal,
        bottom_right=causal,
        window_left=window,
        has_sink=sink,
        device_cc=(10, 7),
        device_sm_count=204,
    )
    offered = _rubin_offered()
    plans = heur.recommend("A", facts, offered)
    assert plans
    packed = heur.SdpaFwdKnobs(tile_m=128, tile_n=128, cga=1, pack_gqa=True, split_kv=1, sched_policy=0)
    owner, record = _rubin_record(facts, packed)
    assert mismatch(owner.capabilities, facts, record) is None
    assert _selected_d_shape(spec.capabilities, facts, packed) == ((64, 64) if d == 64 else (128, 128))
    if d == 128:
        assert any(p.knobs.pack_gqa for p in plans)
    split_packed = replace(packed, split_kv=2)
    owner, record = _rubin_record(facts, split_packed)
    assert mismatch(owner.capabilities, facts, record) is None
    assert _selected_d_shape(spec.capabilities, facts, split_packed) == (d, d)
    if sink and window is not None:
        assert all(p.knobs.split_kv == 1 for p in plans)  # a window bounds the KV walk; the sink split is not proposed
    else:
        assert any((p.knobs.split_kv or 1) > 1 for p in plans)
    by_id = {offered[s.name]: s for s in ENGINE_SPECS if s.name in offered}
    assert all(mismatch(by_id[p.engine_id].capabilities, facts, p.knobs) is None for p in plans)


@requires_dsl
@pytest.mark.parametrize(
    "d_qk,d_v,h_q,h_kv", [(192, 128, 64, 4), (192, 128, 48, 8), (512, 512, 64, 1), (512, 512, 96, 8)], ids=["d192", "d192_partial", "d512", "d512_partial"]
)
@pytest.mark.parametrize("s_q", [1, 4])
def test_rubin_nonpaged_wide_gqa_decode_packs_on_its_owner(monkeypatch, d_qk, d_v, h_q, h_kv, s_q):
    """Nonpaged half D192 / D512 GQA decode on cc 10.7 leads with a packed set, whole or partial: each flavor's own admission
    decides packing, and every proposed plan is one its owner admits."""
    from cudnn.frost import buffers

    monkeypatch.setattr(buffers, "_cutedsl_has_sm107", lambda: True)
    causal = s_q > 1
    facts = _facts(
        b=1, h_q=h_q, h_kv=h_kv, s_q=s_q, s_kv=131072, d_qk=d_qk, d_v=d_v, causal=causal, bottom_right=causal, device_cc=(10, 7), device_sm_count=208
    )
    offered = _rubin_offered()
    plans = heur.recommend("A", facts, offered)
    assert plans and plans[0].knobs.pack_gqa
    by_id = {offered[s.name]: s for s in ENGINE_SPECS if s.name in offered}
    assert all(mismatch(by_id[p.engine_id].capabilities, facts, p.knobs) is None for p in plans)


@requires_dsl
@pytest.mark.parametrize("paged", [False, True], ids=["dense", "paged"])
@pytest.mark.parametrize("s_q", [1, 8])
def test_rubin_d192_v128_rides_the_swap_ab_tile_for_single_token_only(monkeypatch, s_q, paged):
    """Half D192 / V128 GQA decode on cc 10.7 leads with the D256 swap-AB tile at one query token; a multi-token graph stays on
    a multi-Q body."""
    from cudnn.frost import buffers

    monkeypatch.setattr(buffers, "_cutedsl_has_sm107", lambda: True)
    kw = dict(has_paged_kv=True, page_size=16, padded=True) if paged else {}
    causal = s_q > 1
    facts = _facts(
        b=1, h_q=64, h_kv=4, s_q=s_q, s_kv=131072, d_qk=192, d_v=128, causal=causal, bottom_right=causal, device_cc=(10, 7), device_sm_count=208, **kw
    )
    offered = _rubin_offered()
    plans = heur.recommend("A", facts, offered)
    assert plans and (plans[0].engine_id == offered["sdpa_fwd_sm107_d256_swap_ab"]) == (s_q == 1)


@requires_dsl
@pytest.mark.L0
@pytest.mark.parametrize("device_cc", [(10, 0), (10, 3)], ids=["cc100", "cc103"])
@pytest.mark.parametrize(
    ("h_q", "h_kv", "s_q", "over", "lead"),
    [
        (64, 4, 1, {}, True),
        (64, 4, 1, dict(s_kv=32767), False),
        (64, 4, 4, {}, True),
        (64, 8, 2, {}, True),
        (64, 2, 2, {}, True),
        (16, 16, 3, {}, True),
        (64, 8, 8, dict(causal=False, bottom_right=False), True),
        (32, 16, 8, {}, True),
        (64, 4, 8, {}, False),
        (16, 16, 16, {}, False),
        (32, 16, 16, {}, False),
        (24, 8, 2, {}, False),
        (48, 4, 2, {}, False),
        (64, 4, 4, dict(window_left=511), False),
        (64, 4, 4, dict(has_paged_kv=False, page_size=0), False),
    ],
    ids=[
        "g16_sq1",
        "g16_sq1_below_kv_work",
        "g16_sq4",
        "g8_sq2",
        "g32_sq2",
        "mha_sq3",
        "g8_sq8_nomask",
        "g2_sq8",
        "rows128",
        "mha_sq16",
        "g2_sq16",
        "g3",
        "g12",
        "window",
        "dense_kv",
    ],
)
def test_sm100_d192_v128_mtp_leads_the_swap_ab_tile_to_64_packed_rows(device_cc, h_q, h_kv, s_q, over, lead):
    """Half paged D192 / V128 MTP on cc 10.0 / 10.3 leads with the D256 swap-AB tile up to 64 packed rows (bottom-right causal or
    unmasked) at s_q 2-8 and a group dividing 128, packed on a 16-row tile up to 16 rows and a 32-row tile past them, unpacked only
    for MHA, and single-token decode from the contract's KV-work bound (b * h_kv * s_kv); more rows, longer query blocks, other groups,
    a window or a dense cache, or a smaller decode launch, stay on the multi-Q body."""
    kw = dict(causal=True, bottom_right=True, has_paged_kv=True, page_size=16, padded=True, s_kv=131072)
    kw.update(over)
    facts = _facts(b=1, h_q=h_q, h_kv=h_kv, s_q=s_q, d_qk=192, d_v=128, device_cc=device_cc, device_sm_count=148, **kw)
    offered = _rubin_offered()
    plans = heur.recommend("A", facts, offered)
    assert plans and (plans[0].engine_id == offered["sdpa_fwd_sm100_d256_swap_ab"]) == lead
    if lead:
        group = h_q // h_kv
        assert plans[0].knobs.pack_gqa == (group > 1)
        assert plans[0].knobs.tile_m == (16 if s_q * group <= 16 else 32)


@requires_dsl
@pytest.mark.parametrize(
    "d_qk,d_v,h_q,h_kv",
    [(192, 128, 64, 4), (512, 512, 64, 1), (128, 128, 8, 1), (128, 128, 24, 8), (256, 256, 8, 1)],
    ids=["d192", "d512", "d128", "d128_g3", "d256"],
)
@pytest.mark.parametrize("long_cache", [True, False], ids=["long", "short"])
def test_rubin_nonpaged_wide_offtile_cache_splits_from_min_tiles(monkeypatch, d_qk, d_v, h_q, h_kv, long_cache):
    """A dense cache off the 128-key tile (the scalar KV-tail mask) splits on Rubin once it holds
    SM107_WIDE_TAIL_SPLIT_MIN_TILES KV tiles, and stays unsplit below: the wide flavors packed, D128 / D256 packed or not
    (a group of 3 packs only on a swap-AB tile, TILE_M < 128); every proposed plan is one its owner admits."""
    from cudnn.frost import buffers

    monkeypatch.setattr(buffers, "_cutedsl_has_sm107", lambda: True)
    tiles = 8 * heur.SM107_WIDE_TAIL_SPLIT_MIN_TILES if long_cache else heur.SM107_WIDE_TAIL_SPLIT_MIN_TILES - 1
    facts = _facts(b=1, h_q=h_q, h_kv=h_kv, s_q=1, s_kv=128 * tiles - 37, d_qk=d_qk, d_v=d_v, device_cc=(10, 7), device_sm_count=208)
    offered = _rubin_offered()
    plans = heur.recommend("A", facts, offered)
    assert plans and bool(plans[0].knobs.pack_gqa) == (h_q // h_kv != 3 or plans[0].knobs.tile_m < 128)
    assert ((plans[0].knobs.split_kv or 1) > 1) == long_cache
    by_id = {offered[s.name]: s for s in ENGINE_SPECS if s.name in offered}
    assert all(mismatch(by_id[p.engine_id].capabilities, facts, p.knobs) is None for p in plans)


@requires_dsl
@pytest.mark.parametrize("sink", [True, False])
@pytest.mark.parametrize("window", [None, 128])
@pytest.mark.parametrize("b", [1, 16])
@pytest.mark.parametrize("s_q", [1, 2])
@pytest.mark.parametrize("s_kv", [131072, 100000])
def test_rubin_native_d64_packs_past_one_unpacked_wave(monkeypatch, window, b, s_q, s_kv, sink):
    """Native D64 packing leads under a window, once the unpacked launch needs a second wave, or when the packed set splits
    (which then splits the one-wave launch); a one-wave unpacked launch whose packed set cannot split keeps the unpacked plan
    first and the packed one listed. Without a window a sink does not stop the split: only single-Q off the 128-key tile
    stays unsplit."""
    from cudnn.frost import buffers

    monkeypatch.setattr(buffers, "_cutedsl_has_sm107", lambda: True)
    spec = next(s for s in ENGINE_SPECS if s.name == "sdpa_fwd_prefill_sm107")
    causal = s_q > 1 or window is not None
    facts = _facts(
        b=b,
        h_q=16,
        h_kv=2,
        s_q=s_q,
        s_kv=s_kv,
        d_qk=64,
        d_v=64,
        causal=causal,
        bottom_right=causal,
        window_left=window,
        has_sink=sink,
        device_cc=(10, 7),
        device_sm_count=216,
    )
    offered = _rubin_offered()
    # The D64 swap-AB decode row's own lead is pinned in test_sdpa_fwd_decode_swap_ab_d128_sm107.py.
    plans = [p for p in heur.recommend("A", facts, offered) if p.engine_id != offered["sdpa_fwd_sm107_shared_swap_ab"]]
    one_wave = b * facts.h_q <= facts.device_sm_count
    packed_splits = any(p.knobs.pack_gqa and (p.knobs.split_kv or 1) > 1 for p in plans)
    assert plans[0].knobs.pack_gqa == (window is not None or not one_wave or packed_splits)
    assert any(p.knobs.pack_gqa for p in plans) and any(not p.knobs.pack_gqa for p in plans)
    if window is None:
        assert packed_splits == (s_kv % 128 == 0 or s_q > 1)
        if one_wave and packed_splits:
            assert (plans[0].knobs.split_kv or 1) > 1


@pytest.mark.L0
def test_native_d576_has_launch_geometry_for_the_split_model():
    """The native D576x512 shape (one 2x2 CTA pair) is a key of the geometry the wave model reads; planning a D576 graph
    raised KeyError: 576 in _split_launch before."""
    from cudnn.sdpa.fwd.config_sm100 import cga_ctas, cga_tile_m

    assert (cga_ctas(576), cga_ctas(576, 2), cga_tile_m(576)) == (2, 2, 128)
    facts = _facts(b=64, h_q=96, h_kv=1, s_q=1, s_kv=8192, d_qk=576, d_v=512, causal=False)
    assert heur._selected_d_shape(SPEC.capabilities, facts) == (576, 512)
    launch = heur._split_launch(SPEC.capabilities, facts, 64, 128, 2, 1, split_kv=2)
    assert launch.ctas_per_tile == 2
    # 128 Q rows per tile, not D512's 256: S_q=129 is two unpacked tiles, or ceil(129 / (128 // 32)) packed.
    facts = _facts(b=1, h_q=96, h_kv=1, s_q=129, s_kv=8192, d_qk=576, d_v=512, causal=False)
    assert heur._split_launch(SPEC.capabilities, facts, 64, 128, 2, 1).q_tiles == 2
    assert heur._split_launch(SPEC.capabilities, facts, 64, 128, 2, 32).q_tiles == 33


@pytest.mark.parametrize("order", [((10, 0), (10, 3)), ((10, 3), (10, 0))], ids=["sm100_then_sm103", "sm103_then_sm100"])
@requires_dsl
def test_sm100_line_parts_load_their_own_template_modules(order):
    """cc 10.0 and cc 10.3 trace the same SM100 bodies, but a module's outer ``compile()`` cache and its compiled artifacts belong to the
    part that loaded it: the loader keys cc 10.3 by itself, in either load order, while cc 10.0 keeps the key every caller has had."""
    from cudnn.sdpa.fwd.api_dsl import _load_sm100_kernel_module
    from cudnn.sdpa.fwd.config_sm100 import TemplateParams
    from cudnn.frost.tile_dsl.constants import DTYPE_BF16, DTYPE_FP16

    # a fresh record per order, so each order loads its modules for the first time
    params = TemplateParams(dtype_qkv=DTYPE_BF16 if order[0] == (10, 0) else DTYPE_FP16)
    mods = {cc: _load_sm100_kernel_module((128, 128), params, part=cc) for cc in order}
    assert mods[(10, 0)] is _load_sm100_kernel_module((128, 128), params)
    assert mods[(10, 3)] is not mods[(10, 0)] and mods[(10, 3)].compile is not mods[(10, 0)].compile
    assert all(_load_sm100_kernel_module((128, 128), params, part=cc) is mods[cc] for cc in order)


@requires_dsl
@pytest.mark.L0
def test_sm120_paged_dense_q_split_runs_behind_unsplit():
    """SM120 half dense-Q prefill over paged K/V lists the unsplit plan first and its split behind it, so placement keys on the
    unsplit launch; THD queries, the D256 template and mixed FP8 K/V are not this rule's."""
    spec = next(s for s in ENGINE_SPECS if s.name == "sdpa_fwd_prefill_sm120")
    base = dict(has_paged_kv=True, page_size=16, padded=True, device_cc=(12, 0), device_sm_count=188, b=1, h_q=8, h_kv=8, s_q=64, s_kv=32768)
    for d, causal in product((64, 128), (False, True)):
        f = _facts(**base, d_qk=d, d_v=d, causal=causal, bottom_right=causal)
        sets = heur._knob_sets(spec, f)
        assert (sets[0].split_kv or 1) == 1, (d, causal)
        assert any((k.split_kv or 1) > 1 for k in sets), (d, causal)
        assert heur._sm120_paged_dense_q_prefill_split(spec.capabilities, f)
        for other in (dict(thd=True), dict(d_qk=256, d_v=256), dict(kv_dtype=cudnn.data_type.FP8_E4M3)):
            assert not heur._sm120_paged_dense_q_prefill_split(spec.capabilities, replace(f, **other)), other


@requires_dsl
@pytest.mark.L0
def test_sm120_paged_dense_q_split_leads_only_where_placed():
    """The SM120 paged dense-Q lead splits only where placement holds an entry for its split class: the lead keeps its query and KV
    tiles, CGA and packing, the unsplit lead follows it, and placement keys the split launch. Elsewhere the unsplit plan leads."""
    from cudnn.sdpa import placement_table as pt

    spec = next(s for s in ENGINE_SPECS if s.name == "sdpa_fwd_prefill_sm120")
    led = 0
    for d, (h_q, h_kv), (b, s_q, s_kv), causal, sms in product(
        (64, 128), ((32, 8), (8, 8)), ((2, 121, 1792), (1, 300, 32768), (16, 1024, 4096)), (False, True), (188, 170)
    ):
        f = _facts(
            has_paged_kv=True,
            page_size=32,
            padded=True,
            device_cc=(12, 0),
            device_sm_count=sms,
            b=b,
            h_q=h_q,
            h_kv=h_kv,
            s_q=s_q,
            s_kv=s_kv,
            kv_dtype=cudnn.data_type.BFLOAT16,
        )
        f = replace(f, d_qk=d, d_v=d, causal=causal, bottom_right=causal)
        sets = heur._knob_sets(spec, f)
        if (sets[0].split_kv or 1) == 1:
            continue
        led += 1
        unsplit = sets[1]
        assert (unsplit.split_kv or 1) == 1 and replace(sets[0], split_kv=None, sched_policy=unsplit.sched_policy) == replace(unsplit, split_kv=None)
        assert pt.sm120_dense_q_split_leads(f, spec, sets[0])
        with heur.holding_plan(f, spec, sets[0]):
            assert pt.class_key(spec.name, f)[8].endswith("s") and pt.matched_entry(spec.name, f) is not None
        assert sms in pt.SM120_DENSE_Q_PLAN_SMS and causal, (d, h_q, b, s_q, s_kv)
    assert led
