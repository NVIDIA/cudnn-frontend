# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The generated placement table's machinery: well-formed entries, the runtime class key the generator also uses, how an entry
answers (thresholds, second conditions, transfers, the verify fallback) and the boundary between table-decided and hand-rule
graphs. Entries are exercised synthetically; whether the measured entries pick near-best plans is
``test_placement_near_best.py``'s job, on recorded timings."""

import dataclasses

import pytest

import cudnn
from cudnn.sdpa import placement_table as pt
from cudnn.sdpa.graph_analyzer import SdpaGraphFacts

ROW = "sdpa_fwd_prefill_sm100"


def _facts(**over):
    base = dict(
        b=8,
        h_q=64,
        h_kv=1,
        s_q=1,
        s_kv=8192,
        d_qk=576,
        d_v=512,
        dtype=cudnn.data_type.BFLOAT16,
        causal=False,
        bottom_right=False,
        window_left=None,
        has_sink=False,
        has_paged_kv=True,
        thd=False,
        max_total_seq_len_q=None,
        device_cc=(10, 0),
        has_bias=False,
        has_dropout=False,
        right_band_widening=False,
    )
    base.update(over)
    return SdpaGraphFacts(**base)


def _install(monkeypatch, entries):
    """Replace the table with synthetic ``{class key: Entry}``."""
    monkeypatch.setattr(pt, "TABLE", dict(entries))


@pytest.mark.L0
def test_entries_are_well_formed_and_name_known_rows():
    from cudnn.sdpa.bwd.engines import ENGINE_SPECS as BWD
    from cudnn.sdpa.fwd.engines import ENGINE_SPECS as FWD

    # Retired SM90 records keep their measured study key through a private
    # policy domain; no public engine registration is implied by that key.
    from cudnn.sdpa.fwd.engines import sm100_legacy_policy_spec

    rows = {s.name for s in FWD} | {s.name for s in BWD} | {sm100_legacy_policy_spec("sdpa_fwd_prefill_sm90").name}
    for key, entry in pt.TABLE.items():
        row, cc, dtype, heads, phase, layout, mask, sink, group, kv_off_tile = key
        assert row in rows, key
        assert isinstance(cc, tuple) and len(cc) == 2 and dtype in ("bf16", "f16") and len(heads) == 2
        assert phase.removesuffix("_det") in (
            "q1",
            "mtp",
            "verify",
            "prefill",
            "prefill_short_square",
            "prefill_short_q",
            "prefill_short_q_long_kv",
            "prefill_one_q_tile",
            "prefill_cga_tile",
            "prefill_cga_tile_waves",
            "prefill_split",
            "prefill_thd",
        )
        assert not phase.endswith("_det") or row in pt.DETERMINISTIC_KEYED_ROWS, key
        assert layout.removesuffix("_bounded") in ("dense", "paged", "thd", "thd_ragged")
        assert (
            mask in ("none", "window", "window_narrow", "causal_br", "causal_tl")
            and isinstance(sink, bool)
            and group in ("mha", "gqa", "gqa_unpacked", "gqa_split", "gqa_body", "gqa_partial", "gqa_long_cache")
        )
        assert mask != "window_narrow" or (row, phase) == ("sdpa_bwd_sm80", "prefill_det"), key  # a row-local key
        assert group != "gqa_body" or (row, layout, phase in ("mtp", "prefill")) == ("sdpa_fwd_prefill_sm120", "paged", True), key
        sm100_window_q1 = (row, phase, layout, mask) == ("sdpa_fwd_prefill_sm100", "q1", "paged", "window")
        sm107_paged_thd = (row, phase, layout) == ("sdpa_fwd_prefill_sm107", "prefill_thd", "paged") and heads in ((512, 512), (192, 192))
        assert phase != "prefill_thd" or sm107_paged_thd, key
        assert (
            group != "gqa_partial"
            or (row, phase) in (("sdpa_fwd_prefill_sm107", "verify"), ("sdpa_fwd_prefill_sm90", "q1"))
            or sm100_window_q1
            or sm107_paged_thd
        ), key
        assert group != "gqa_long_cache" or (row, heads, layout, mask, kv_off_tile) == ("sdpa_fwd_prefill_sm100", (192, 128), "dense", "window", False), key
        assert isinstance(kv_off_tile, bool)
        assert entry.direction in ("always", "never", "ge", "le") and entry.study
        assert (entry.log2_work is None) == (entry.direction in ("always", "never"))
        assert entry.feature in pt.FEATURES
        assert entry.also is None or (
            entry.direction in ("ge", "le") and entry.also[0] in ("ge", "le") and isinstance(entry.also[1], float) and entry.also[2] in pt.FEATURES
        ), key


@pytest.mark.L0
def test_class_key_ignores_bottom_right_causal_for_one_query_row():
    """A single bottom-right row sees every key (no mask); a single top-left row sees only key 0 -- a different graph."""
    assert pt.class_key("r", _facts(causal=True, bottom_right=True)) == pt.class_key("r", _facts(causal=False))
    assert pt.class_key("r", _facts(causal=True, bottom_right=False))[6] == "causal_tl"
    assert pt.class_key("r", _facts(s_q=2, causal=True, bottom_right=True))[6] == "causal_br"


@pytest.mark.L0
@pytest.mark.parametrize("feature", [dict(has_bias=True), dict(has_dropout=True), dict(right_band_widening=True), dict(is_fp8=True)])
def test_unmeasured_features_never_reach_the_table(monkeypatch, feature):
    _install(monkeypatch, {pt.class_key(ROW, _facts()): pt.Entry("always", None, "synthetic")})
    assert pt.lookup(ROW, _facts()) is True
    assert pt.lookup(ROW, _facts(**feature)) is None


@pytest.mark.L0
def test_bounded_declaration_is_its_own_class(monkeypatch):
    """A bounded declaration (``shape_overrides``) serves every live shape up to the declared one, so an exact graph's entry
    never answers it: its class differs only in the layout."""
    exact, bounded = pt.class_key(ROW, _facts()), pt.class_key(ROW, _facts(shape_overrides=True))
    assert bounded[5] == exact[5] + "_bounded" and bounded[:5] + bounded[6:] == exact[:5] + exact[6:]
    _install(monkeypatch, {exact: pt.Entry("always", None, "synthetic")})
    assert pt.lookup(ROW, _facts()) is True and pt.lookup(ROW, _facts(shape_overrides=True)) is None


@pytest.mark.L0
@pytest.mark.parametrize("feature", ["cost", "tiles", "kv"])
def test_threshold_entries_split_on_their_feature(monkeypatch, feature):
    """``ge T`` leads from T up and ``le T`` up to T, read on the entry's feature; another part's class has no entry."""
    low, high = _facts(h_q=64, b=1, s_kv=2048), _facts(h_q=64, b=128, s_kv=131072)
    key = pt.class_key(ROW, low)
    assert pt.class_key(ROW, high) == key
    f = pt.FEATURES[feature]
    mid = (f(low) + f(high)) / 2
    assert f(low) < mid < f(high)
    for direction, below in (("ge", False), ("le", True)):
        _install(monkeypatch, {key: pt.Entry(direction, mid, "synthetic", feature)})
        assert pt.lookup(ROW, low) is below and pt.lookup(ROW, high) is (not below)
    assert pt.lookup(ROW, _facts(device_cc=(10, 1))) is None


@pytest.mark.L0
def test_two_condition_entry_leads_only_where_both_hold(monkeypatch):
    """``Entry.also``: a lead needs the entry's own condition and the second one."""
    grid = {(b, s_kv): _facts(h_q=64, b=b, s_kv=s_kv) for b in (1, 128) for s_kv in (2048, 131072)}
    (key,) = {pt.class_key(ROW, f) for f in grid.values()}
    cost = (pt.log2_work(grid[1, 131072]) + pt.log2_work(grid[128, 2048])) / 2
    kv = (pt.log2_kv(grid[1, 2048]) + pt.log2_kv(grid[1, 131072])) / 2
    _install(monkeypatch, {key: pt.Entry("ge", cost, "synthetic", "cost", also=("ge", kv, "kv"))})
    holds = {k: (pt.log2_work(f) >= cost, pt.log2_kv(f) >= kv) for k, f in grid.items()}
    assert set(holds.values()) == {(False, False), (False, True), (True, False), (True, True)}
    for k, f in grid.items():
        assert pt.lookup(ROW, f) is all(holds[k]), k


@pytest.mark.L0
def test_cost_proxy_is_byte_bound_for_decode_and_flop_bound_for_prefill():
    """Decode cost follows KV bytes (independent of h_q at a fixed group of KV heads); prefill follows FLOPs."""
    dec = dict(d_qk=256, d_v=256, s_q=1, h_kv=1, b=16, s_kv=32768)
    assert pt.log2_work(_facts(h_q=4, **dec)) == pytest.approx(pt.log2_work(_facts(h_q=16, **dec)), abs=0.01)
    pre = dict(d_qk=256, d_v=256, s_kv=4096, h_kv=2, b=1, h_q=32)
    assert pt.log2_work(_facts(s_q=4096, **pre)) == pytest.approx(pt.log2_work(_facts(s_q=2048, **pre)) + 1)


@pytest.mark.L0
def test_kv_off_the_tile_is_its_own_class_with_its_own_entry():
    """S_kv off the 128-key tile is a separate class for dense and paged KV (an off-tile dense d256 decode was 11-13x slower on
    FROST; off-tile paged d256 decode wins at lower cost than on-tile). Measured classes that cover both tile regimes
    need paired entries (review on #1957: an off-tile paged D576 decode, B1 H_q16 S_kv 49151, lost its FROST split route)."""
    row = "sdpa_fwd_prefill_sm100"
    for kw in (dict(), dict(has_paged_kv=False, d_qk=256, d_v=256, h_q=16)):
        assert pt.class_key(row, _facts(s_kv=8191, **kw))[-1] is True
        assert pt.class_key(row, _facts(s_kv=8192, **kw))[-1] is False
    for key in pt.TABLE:
        if key[5].endswith("_bounded"):
            continue  # FlashInfer declares capacities on the tile (128, powers of two, 65536); an off-tile one keeps the hand rules
        if key[0] == "sdpa_bwd_sm89_f16_d64":
            # The dedicated Ada body requires a whole KV tile.
            assert key[-1] is False, key
            continue
        if key[8] == "gqa_long_cache":
            # Keyed on the tile only: off it the graph keeps `gqa`, whose off-tile entry answers every cache length.
            assert key[-1] is False and key[:8] + ("gqa", True) in pt.TABLE, key
            continue
        twin = key[:-1] + (not key[-1],)
        assert twin in pt.TABLE or twin in pt.HAND_RULE_SIDES, key


@pytest.mark.L0
def test_rubin_paged_thd_prefill_keys_its_pack_regime():
    """Rubin THD prefill over page pools at D512 / D192x192 keys `prefill_thd` (dense-Q prefill and verify keep `prefill`) and splits
    whole, partial and unpacked GQA packs: a partial pack (D512 2x2: 8 of 24 heads per tile) and an unpacked group (D192 G = 12) run
    different regimes from whole packs."""
    row = "sdpa_fwd_prefill_sm107"
    base = dict(device_cc=(10, 7), device_sm_count=208, b=2, s_q=64, s_kv=512, page_size=64, padded=True, thd=True, has_paged_kv=True)
    assert pt.class_key(row, _facts(d_qk=512, d_v=512, h_q=24, h_kv=1, **base))[4::4] == ("prefill_thd", "gqa_partial")
    assert pt.class_key(row, _facts(d_qk=512, d_v=512, h_q=16, h_kv=2, **base))[8] == "gqa"
    assert pt.class_key(row, _facts(d_qk=192, d_v=192, h_q=24, h_kv=2, **base))[8] == "gqa_unpacked"
    assert pt.class_key(row, _facts(d_qk=192, d_v=192, h_q=16, h_kv=2, **base))[8] == "gqa"
    dense_q = pt.class_key(row, _facts(d_qk=192, d_v=192, h_q=24, h_kv=2, **dict(base, thd=False, s_q=256)))
    assert dense_q[4] == "prefill" and dense_q[8] == "gqa"


@pytest.mark.L0
def test_decode_the_row_cannot_pack_is_its_own_group():
    """A decode-shaped GQA graph the FROST row cannot pack re-reads K/V per query head -- another kernel regime (paged d512
    at G = 12-96: 5-21x slower than packed neighbours). The row's own pack decision splits the class, so the packed study
    never answers for it; a flavor that packs a partial group (D576 at G = 96 packs 32) keeps the packed class."""
    row = "sdpa_fwd_prefill_sm100"
    d512 = dict(d_qk=512, d_v=512, h_kv=1, b=8, s_kv=65536, page_size=64, padded=True)
    assert pt.class_key(row, _facts(h_q=96, **d512))[8] == "gqa_unpacked"
    assert pt.class_key(row, _facts(h_q=64, **d512))[8] == "gqa"
    assert pt.class_key(row, _facts(h_q=96, page_size=64, padded=True))[8] == "gqa"  # D576 packs 32 of 96
    assert pt.class_key(row, _facts(h_q=96, s_q=1024, **d512))[8] == "gqa"  # prefill: s_q fills the tile, no packing regime


@pytest.mark.L0
def test_cc103_borrows_only_the_studies_its_transfer_check_named(monkeypatch):
    """Where cc 10.3 has no entry of its own, it answers with a cc 10.0 entry only when that entry's study is in
    PART_TRANSFERS[(10, 3)] -- never a later cc 10.0 study by default."""
    base, studies = pt.PART_TRANSFERS[(10, 3)]
    assert base == (10, 0) and studies
    key = pt.class_key(ROW, _facts())
    for study, borrowed in ((sorted(studies)[0], True), ("a_later_cc100_study", None)):
        _install(monkeypatch, {key: pt.Entry("always", None, study)})
        assert pt.lookup(ROW, _facts()) is True
        assert pt.lookup(ROW, _facts(device_cc=(10, 3))) is borrowed, study


@pytest.mark.L0
@pytest.mark.parametrize("s", [1, 512])
def test_a_square_entry_reaches_the_runtime_from_either_corner(monkeypatch, s):
    """The generator classifies through class_key; an entry it emits for a top-left square must be the one place() honors."""
    from cudnn.sdpa.fwd import placement
    from cudnn.sdpa.fwd.engines import ENGINE_SPECS

    spec = next(s for s in ENGINE_SPECS if s.name == "sdpa_fwd_prefill_sm100")
    tl, br = (_facts(s_q=s, s_kv=s, h_q=16, h_kv=2, d_qk=128, d_v=128, causal=True, bottom_right=a) for a in (False, True))
    key = pt.class_key(spec.name, tl)
    assert key == pt.class_key(spec.name, br) and ("none" if s == 1 else "causal_br") in key  # one row sees its only key
    for verdict, expected in (("never", placement.TRAIL), ("always", placement.LEAD)):
        monkeypatch.setattr(pt, "TABLE", {key: pt.Entry(verdict, None, "synthetic")})
        assert placement.place(spec, tl) == placement.place(spec, br) == expected


@pytest.mark.L0
@pytest.mark.parametrize("s_q", [5, 8, 16])
def test_a_verify_class_without_an_entry_keeps_its_prefill_entry(monkeypatch, s_q):
    """A spec-decode verify class no study answers falls back to the prefill entry it had before the verify phase existed; its own
    entry, once one exists, answers first."""
    row = "sdpa_fwd_prefill_sm80"
    facts = _facts(b=64, h_q=32, h_kv=4, s_q=s_q, s_kv=8193, d_qk=64, d_v=64, causal=True, bottom_right=True, has_paged_kv=False, device_cc=(8, 0))
    verify, prefill = pt.class_key(row, facts), pt.class_key(row, facts, verify=False)
    assert verify[4] == "verify" and prefill[4] == "prefill"
    _install(monkeypatch, {prefill: pt.Entry("always", None, "synthetic")})
    assert pt.matched_entry(row, facts) is pt.TABLE[prefill] and pt.lookup(row, facts) is True
    _install(monkeypatch, {prefill: pt.Entry("always", None, "synthetic"), verify: pt.Entry("never", None, "synthetic")})
    assert pt.lookup(row, facts) is False


@pytest.mark.L0
def test_sm80_dense_split_class_reads_the_planner():
    """A100 dense d128 GQA causal prefill that k_prefetch splits SM80_DENSE_SPLIT_KEY_MIN or more ways keys `gqa_split`, read from the
    planner itself."""
    from cudnn.sdpa.fwd import heuristics

    row = "sdpa_fwd_prefill_sm80"

    def f(**over):
        base = dict(b=1, h_q=32, h_kv=4, s_q=512, s_kv=131072, d_qk=128, d_v=128, causal=True, bottom_right=True)
        base.update(device_cc=(8, 0), has_paged_kv=False, device_sm_count=108)
        base.update(over)
        return _facts(**base)

    shapes = [dict(), dict(b=2, h_kv=8), dict(b=4, h_kv=8, s_q=1024), dict(b=8, h_kv=8, s_q=2048, s_kv=2048, bottom_right=False), dict(s_q=64, s_kv=4096)]
    for over in shapes:
        x = f(**over)
        split = heuristics.sm80_dense_split_choice(x) >= pt.SM80_DENSE_SPLIT_KEY_MIN
        assert pt.class_key(row, x)[8] == ("gqa_split" if split else "gqa"), over
    assert {pt.class_key(row, f(**over))[8] for over in shapes} == {"gqa", "gqa_split"}

    assert pt.class_key(row, f(device_sm_count=None))[8] == "gqa"  # the planner splits nothing without the SM count
    assert pt.class_key(row, f(s_q=8))[4:9:4] == ("verify", "gqa")  # spec-decode verify keeps its own classes


@pytest.mark.L0
@pytest.mark.parametrize("cc, sm", [((10, 0), 152), ((10, 7), 224)], ids=["b200", "rubin"])
def test_sm100_dense_split_class_reads_the_planner(cc, sm):
    """B200 and Rubin dense d128 GQA causal prefill that the row's planner splits over KV keys `gqa_split`, read from the planner
    itself. Graphs the row does not split keep their classes, as does Rubin
    below S_q 256 or in a group it does not pack whole, and cc 10.3 keeps one class."""
    from cudnn.sdpa.fwd import heuristics

    row = "sdpa_fwd_prefill_sm100" if cc == (10, 0) else "sdpa_fwd_prefill_sm107"

    def f(**over):
        base = dict(b=1, h_q=64, h_kv=8, s_q=2048, s_kv=65536, d_qk=128, d_v=128, causal=True, bottom_right=True)
        base.update(device_cc=cc, has_paged_kv=False, device_sm_count=sm)
        base.update(over)
        return _facts(**base)

    shapes = [dict(), dict(s_kv=131072), dict(s_kv=8192), dict(b=8, s_q=8192, s_kv=131072), dict(h_q=56)]
    for over in shapes:
        x = f(**over)
        split = heuristics.sm100_dense_split_choice(row, x) >= 2
        assert pt.class_key(row, x)[8] == ("gqa_split" if split else "gqa"), over
    assert {pt.class_key(row, f(**over))[8] for over in shapes} == {"gqa", "gqa_split"}

    assert pt.class_key(row, f(h_q=8, h_kv=8))[8] == "mha"
    assert pt.class_key(row, f(device_cc=(10, 3)))[8] == "gqa"
    if cc == (10, 7):
        unpacked = f(h_q=40, s_q=512, s_kv=131072)  # group 5: the row splits it but packs one head per row group
        assert heuristics.sm100_dense_split_choice(row, unpacked) >= 2 and pt.class_key(row, unpacked)[8] == "gqa"
        short = f(s_q=128)
        assert heuristics.sm100_dense_split_choice(row, short) >= 2 and pt.class_key(row, short)[8] == "gqa"


@pytest.mark.L0
def test_sm107_f16_borrows_the_transferred_studies():
    """Studies f16_transfer_rubin_20261127, f16_transfer_rubin_gen*_20261129 and rubin_f16_prefill_20261127: a Rubin f16 graph answers
    from its bf16 twin's entry exactly when that entry's study is in the Rubin f16 transfer, a prefill class is not excluded (nonpaged
    THD at d128 / d192 x 128), and the study lends the graph's phase (the gen studies lend decode / verify only, also where a verify graph
    falls back to a prefill class); the window-sink, non-causal dense and paged d64 sink studies keep f16 on the hand rules."""
    row = "sdpa_fwd_prefill_sm107"
    base, studies = pt.DTYPE_TRANSFERS[(row, "f16")]
    phases = pt.DTYPE_TRANSFER_PHASES[(row, "f16")]
    excluded = pt.DTYPE_TRANSFER_EXCLUDED[(row, "f16")]
    assert base == "bf16" and set(phases) <= studies
    assert not any(p.startswith("prefill") for ps in phases.values() for p in ps)
    assert {"sm107_thd_prefill_20261111", "sm107_paged_prefill_20261109", "rubin_paged_unpacked_waves_20261128"} <= studies - set(phases)
    assert not {"sm107_paged_d64_sink_v2_20261117", "sm107_dense_d128_nc_mha_v2_20261117"} & studies
    borrowed = set()
    for key, entry in pt.TABLE.items():
        if key[0] != row or key[2] != "bf16":
            continue
        twin = key[:2] + ("f16",) + key[3:]
        assert twin not in pt.TABLE, key  # f16 answers only through the transfer
        kept = key[4].startswith("prefill") and (key[3], key[5]) in excluded
        lends = entry.study in studies and not kept and key[4] in phases.get(entry.study, {key[4]})
        assert (pt._class_entry(twin) is entry) == lends, key
        if key[4] == "prefill":  # a verify graph that falls back to this class borrows it
            assert (pt._class_entry(twin, phase="verify") is entry) == (entry.study in studies), key
        borrowed |= {entry.study} if lends else set()
    assert borrowed == set(studies)  # every transferred study lends at least one class


@pytest.mark.L0
@pytest.mark.parametrize("dtype", [cudnn.data_type.BFLOAT16, cudnn.data_type.HALF], ids=["bf16", "f16"])
def test_small_part_trails_only_below_its_sm_bound(dtype):
    """Study h20_d256_q1_20261129: a class in SMALL_PART_TRAILS trails on a part of its cc with fewer SMs than the bound, and answers from its
    entry as before on larger parts and on a graph whose SM count is unknown."""
    for (row, cc), (bound, classes) in pt.SMALL_PART_TRAILS.items():
        for key, entry in pt.TABLE.items():
            if key[0] != row or key[1] != cc or key[2] != "bf16" or key[3:9] not in classes:
                continue
            (dims, phase, layout, mask, sink, group), kv = key[3:9], 8192 + (1 if key[9] else 0)
            assert (phase, mask, sink) == ("q1", "none", False) and group == "gqa", key  # the facts below build this class only
            f = dict(b=8, h_q=32, h_kv=2, s_q=1, s_kv=kv, d_qk=dims[0], d_v=dims[1], dtype=dtype, device_cc=cc, has_paged_kv=layout == "paged")
            assert pt.class_key(row, _facts(**f))[3:10] == key[3:10], key
            assert pt.lookup(row, _facts(**f, device_sm_count=bound - 1)) is False, key
            big = pt.lookup(row, _facts(**f, device_sm_count=bound))
            assert big is not None and big == pt.lookup(row, _facts(**f)), key


@pytest.mark.L0
def test_lookup_builds_the_class_key_once(monkeypatch):
    """The SMALL_PART_TRAILS check and the entry match share one class key (it dominates a lookup's host cost)."""
    calls = []
    class_key = pt.class_key
    monkeypatch.setattr(pt, "class_key", lambda row, facts, verify=True: calls.append(verify) or class_key(row, facts, verify))
    f = dict(b=8, h_q=32, h_kv=2, s_q=1, s_kv=8192, d_qk=256, d_v=256, has_paged_kv=False, device_cc=(9, 0), device_sm_count=132)
    pt.lookup("sdpa_fwd_prefill_sm90", _facts(**f))
    assert calls == [True]


@pytest.mark.L0
@pytest.mark.parametrize("part", [(8, 6), (8, 9)], ids=["sm86", "sm89"])
def test_ampere_parts_borrow_the_transferred_studies(part):
    """Studies sm86_part_transfer_20261129 (A10) and sm89_part_transfer_20261129 (L40S): a cc 8.6 / 8.9 bf16 graph answers from the cc 8.0
    entry of its class exactly when that entry's study is in the part's transfer and the class is not held back."""
    base, studies = pt.PART_TRANSFERS[part]
    held = pt.PART_TRANSFER_HELD_BACK.get(part, frozenset())
    assert base == (8, 0) and studies
    borrowed, held_seen = set(), set()
    for key, entry in pt.TABLE.items():
        if key[0] != "sdpa_fwd_prefill_sm80" or key[1] != base or key[2] != "bf16":
            continue
        twin = key[:1] + (part,) + key[2:]
        assert twin not in pt.TABLE, key  # the part answers only through the transfer
        kept = key[:1] + key[3:9] in held
        held_seen |= {key[:1] + key[3:9]} if kept else set()
        assert (pt._class_entry(twin) is entry) == (entry.study in studies and not kept), key
        assert not kept or pt._class_entry(twin[:2] + ("f16",) + twin[3:]) is None, key  # f16 borrows through the bf16 class
        borrowed |= {entry.study} & studies
    assert borrowed == set(studies) and held_seen == set(held)


@pytest.mark.L0
@pytest.mark.parametrize(
    "row",
    ["sdpa_fwd_prefill_sm80", "sdpa_fwd_prefill_sm90", "sdpa_fwd_prefill_sm100", "sdpa_fwd_prefill_sm120"]
    + ["sdpa_bwd_sm80", "sdpa_bwd_sm100_d128", "sdpa_bwd_sm100_d256", "sdpa_bwd_sm107", "sdpa_bwd_sm120"],
)
def test_f16_borrows_the_transferred_studies(row):
    """Studies f16_transfer_ampere_hopper_20261129, f16_transfer_sm100_20261129, f16_transfer_sm120_20261129 and (backward)
    f16_bwd_transfer_20261129: an f16 graph answers from its bf16 twin's entry when that entry's study is in the row's f16 transfer, unless
    f16 has an entry of its own there (SM120 / SM80 native f16 backward studies) or a dense prefill study of f16 itself timed the class
    (A100 d64 / d128 / d256 outside _OWN_DTYPE_UNTIMED, B300 d64 / d128 / d192)."""
    base, studies = pt.DTYPE_TRANSFERS[(row, "f16")]
    assert base == "bf16" and studies
    borrowed = set()
    for key, entry in pt.TABLE.items():
        if key[0] != row or key[2] != "bf16":
            continue
        twin = key[:2] + ("f16",) + key[3:]
        if twin in pt.TABLE:
            assert pt._class_entry(twin) is pt.TABLE[twin], key
            continue
        lends = entry.study in studies and not pt._timed_in_own_dtype(twin)
        assert (pt._class_entry(twin) is entry) == lends, key
        borrowed |= {entry.study} if lends else set()
    assert borrowed == set(studies)  # every transferred study lends at least one class


# Entries with no cells in the near-best fixture (their study data is not on disk, or develop now runs another FROST plan than
# the study timed) keep a pinned check until a re-study adds cells there; then delete the test.

_SM107_PAGED_MTP_SHORT_KV = [
    # (head pair, (h_q, h_kv), mask, on-tile (KV, verdict) pairs, off-tile (KV, verdict) pairs) at b 1, s_q 2: where the thresholds
    # of study sm107_paged_mtp_20261110 fall; one KV tile is the backend's, and d512 / D576 lead at any length.
    ((64, 64), (32, 4), {}, ((128, False), (256, True)), ((49, False), (59, True))),
    ((64, 64), (64, 8), dict(has_sink=True), ((128, False), (256, True)), ((104, False), (140, True))),
    ((64, 64), (64, 8), dict(has_sink=True, window_left=128), ((128, True),), ((24, True),)),
    ((128, 128), (16, 2), {}, ((128, False), (8192, True)), ((24, False), (8191, True))),
    ((256, 256), (16, 1), {}, ((128, False), (256, True)), ((125, False), (133, True))),
    ((512, 512), (16, 2), {}, ((128, True),), ((24, True),)),
    ((512, 512), (128, 1), {}, ((128, True),), ((24, True),)),
    ((576, 512), (96, 1), {}, ((128, True),), ((24, True),)),
]


def _fi_ragged(d, h_q, h_kv, b=4096, s_q=128, s_kv=65536, total=None, causal=True, **over):
    """FlashInfer's ragged cudnn declaration on cc 10.7: the broad envelope (b 4096, S_q 128 or 65536) or a power-of-two
    bounded class (b <= 4, with its packed-Q capacity), always with execute-time shape overrides."""
    base = dict(b=b, h_q=h_q, h_kv=h_kv, s_q=s_q, s_kv=s_kv, d_qk=d[0], d_v=d[1], causal=causal, bottom_right=causal)
    base.update(thd=True, padded=True, has_paged_kv=False, max_total_seq_len_q=total, shape_overrides=True, device_cc=(10, 7))
    base.update(over)
    return _facts(**base)


_SM90_D128_STUDY = "sm90_d128_h100_refit_20261114"

_SM90_D128_ENTRIES = [
    pytest.param(
        ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (128, 128), "mtp", "dense", "causal_br", False, "gqa", False),
        "always",
        None,
        "cost",
        id="mtp-gqa-causal_br-on",
    ),
    pytest.param(
        ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (128, 128), "mtp", "dense", "causal_br", False, "gqa", True),
        "always",
        None,
        "cost",
        id="mtp-gqa-causal_br-off",
    ),
    pytest.param(
        ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (128, 128), "mtp", "dense", "none", False, "gqa", False), "always", None, "cost", id="mtp-gqa-none-on"
    ),
    pytest.param(
        ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (128, 128), "mtp", "dense", "none", False, "gqa", True), "always", None, "cost", id="mtp-gqa-none-off"
    ),
    pytest.param(
        ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (128, 128), "mtp", "dense", "none", False, "gqa_unpacked", False),
        "never",
        None,
        "cost",
        id="mtp-gqa_unpacked-none-on",
    ),
    pytest.param(
        ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (128, 128), "mtp", "dense", "none", False, "gqa_unpacked", True),
        "le",
        23.977,
        "cost",
        id="mtp-gqa_unpacked-none-off",
    ),
    pytest.param(
        ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (128, 128), "prefill", "dense", "causal_tl", False, "gqa", False),
        "ge",
        8.293,
        "kv",
        id="prefill-gqa-causal_tl-on",
    ),
    pytest.param(
        ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (128, 128), "prefill", "dense", "causal_tl", False, "gqa", True),
        "always",
        None,
        "cost",
        id="prefill-gqa-causal_tl-off",
    ),
]


def _sm90_d128_candidates(key):
    """Graphs of the SM90 exact dense d128 class ``key``: the class lattice the study timed, searched in a fixed order."""
    phase, layout, mask, has_sink, group, off = key[4], key[5], key[6], key[7], key[8], key[9]
    heads = [(16, 16), (32, 32), (24, 24)] if group == "mha" else [(32, 8), (64, 8), (32, 4), (16, 2), (32, 1), (40, 8), (24, 8), (56, 8), (28, 4), (12, 4)]
    s_qs = {"prefill": [32, 64, 128, 256, 512, 1024, 2048, 4096], "mtp": [2, 3, 4], "verify": [5, 8, 12, 16]}[phase]
    for s_q in s_qs:
        for ratio in (1, 2, 4, 8, 32):
            s_kv = s_q * ratio if s_q * ratio >= 128 else 128 * ratio
            s_kv = s_kv + 64 if off else s_kv
            if mask == "causal_tl" and s_kv == s_q:
                continue
            for b in (1, 4, 16, 64):
                for h_q, h_kv in heads:
                    yield _facts(
                        b=b,
                        h_q=h_q,
                        h_kv=h_kv,
                        s_q=s_q,
                        s_kv=s_kv,
                        d_qk=128,
                        d_v=128,
                        dtype=cudnn.data_type.BFLOAT16,
                        causal=mask != "none",
                        bottom_right=mask == "causal_br",
                        has_sink=has_sink,
                        has_paged_kv=False,
                        padded=False,
                        page_size=0,
                        device_cc=(9, 0),
                        device_sm_count=132,
                    )


_SM90_D128_HAND_RULE_CLASSES = frozenset(
    {
        ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (128, 128), "mtp", "dense", "causal_br", False, "gqa_unpacked", True),
        ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (128, 128), "mtp", "dense", "causal_br", False, "gqa_unpacked", False),
        ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (128, 128), "mtp", "dense", "none", False, "mha", True),
        ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (128, 128), "mtp", "dense", "none", False, "mha", False),
        ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (128, 128), "prefill", "dense", "causal_br", False, "gqa", True),
        ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (128, 128), "prefill", "dense", "causal_br", False, "gqa", False),
        ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (128, 128), "prefill", "dense", "none", False, "gqa", True),
        ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (128, 128), "prefill", "dense", "none", False, "gqa", False),
        ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (128, 128), "prefill", "dense", "causal_br", False, "mha", True),
        ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (128, 128), "prefill", "dense", "causal_br", False, "mha", False),
        ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (128, 128), "prefill", "dense", "causal_tl", False, "mha", True),
        ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (128, 128), "prefill", "dense", "causal_tl", False, "mha", False),
        ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (128, 128), "prefill", "dense", "none", False, "mha", True),
        ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (128, 128), "prefill", "dense", "none", False, "mha", False),
        ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (128, 128), "verify", "dense", "causal_br", False, "gqa", True),
        ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (128, 128), "verify", "dense", "causal_br", False, "gqa", False),
        ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (128, 128), "verify", "dense", "none", False, "gqa", True),
        ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (128, 128), "verify", "dense", "none", False, "gqa", False),
    }
)


@pytest.mark.L0
def test_off_tile_dense_d576_decode_reads_query_rows():
    """Off the KV tile the unsplit tile runs every head of a request, so dense D576 decode follows the query rows b * h_q,
    not the cost: 256 rows lose (1.13-1.25 on the training grid) and 384 win (0.86-0.90), for any b / h_q split."""
    row = "sdpa_fwd_prefill_sm100"
    dense = dict(has_paged_kv=False, d_qk=576, d_v=512, h_kv=1, s_kv=32765)
    assert pt.TABLE[pt.class_key(row, _facts(b=1, h_q=8, **dense))].feature == "rows"
    for b, h_q in ((8, 32), (2, 128), (32, 8)):
        assert pt.lookup(row, _facts(b=b, h_q=h_q, **dense)) is False
    for b, h_q in ((4, 96), (3, 128), (48, 8)):
        assert pt.lookup(row, _facts(b=b, h_q=h_q, **dense)) is True


@pytest.mark.L0
def test_cc103_d256_backward_thd_entries_are_its_own():
    """cc 10.3's own d256 backward entries answer with no transfer: THD on the 128-key tile (study sm103_d256_bwd_v2_20261031,
    THD half) and off it (study sm103_d256_bwd_thd_offtile_20261031). The same graph on cc 10.0 has no entry, so the
    hand-written box decides there. The mask-free MHA classes split on the cost proxy, at their own threshold off the tile.
    Dense graphs belong to study sm100_d256_bwd_dense_20261122, which ships causal classes only on cc 10.3."""
    row = "sdpa_bwd_sm100_d256"

    def bwd(b, h_q, h_kv, s, causal=True, **over):
        base = dict(b=b, h_q=h_q, h_kv=h_kv, s_q=s, s_kv=s, d_qk=256, d_v=256, causal=causal, has_paged_kv=False, device_cc=(10, 3))
        base.update(thd=True, max_total_seq_len_q=b * s)
        base.update(over)
        return _facts(**base)

    assert pt.lookup(row, bwd(2, 16, 2, 4096)) is True  # THD causal GQA: always
    assert pt.lookup(row, bwd(2, 16, 2, 4096, max_total_seq_len_q=6 * 1024)) is True  # ragged causal GQA: always
    assert pt.lookup(row, bwd(2, 16, 2, 4096, device_cc=(10, 0))) is None
    small, large = bwd(1, 8, 8, 256, causal=False), bwd(1, 16, 16, 1024, causal=False)
    assert pt.log2_work(small) < 28.5 <= pt.log2_work(large)
    assert (pt.lookup(row, small), pt.lookup(row, large)) == (False, True)
    dense = dict(thd=False, max_total_seq_len_q=None)
    assert pt.matched_entry(row, bwd(2, 16, 2, 4096, **dense)).study == "sm100_d256_bwd_dense_20261122"
    assert pt.lookup(row, bwd(2, 16, 2, 4096, causal=False, **dense)) is None  # dense mask-free: no entry
    assert pt.lookup(row, bwd(2, 16, 2, 4096, dtype=cudnn.data_type.HALF)) is None  # f16: not measured
    assert pt.lookup(row, bwd(2, 16, 2, 4000)) is True  # off the 128-key tile: THD causal GQA, always
    assert pt.lookup(row, bwd(2, 16, 2, 4000, max_total_seq_len_q=6 * 1000)) is True  # ragged, off the tile
    assert pt.lookup(row, bwd(2, 16, 2, 4000, device_cc=(10, 0))) is None
    small, large = bwd(1, 8, 8, 1000, causal=False), bwd(1, 16, 16, 3000, causal=False)
    assert pt.log2_work(small) < 30.374 <= pt.log2_work(large)
    assert (pt.lookup(row, small), pt.lookup(row, large)) == (False, True)
    assert pt.matched_entry(row, bwd(2, 16, 2, 4000, **dense)).study == "sm100_d256_bwd_dense_20261122"
    assert pt.lookup(row, bwd(2, 16, 2, 4000, causal=False, **dense)) is None  # dense mask-free off the tile: no entry


@pytest.mark.L0
def test_cc103_d128_forward_dense_chunk_gqa_entries_are_its_own():
    """cc 10.3's own d128 forward entries for dense bottom-right causal GQA chunks (study sm103_d128_fwd_chunk_20261031, GQA
    half): they lead on and off the 128-key tile, past the hand rules' chunk-size and cache bounds, with no transfer. The same
    graphs on cc 10.0, MHA and f16 have no entry; top-left chunks belong to a separate study."""
    row = "sdpa_fwd_prefill_sm100"

    def chunk(b, h_q, h_kv, s_q, s_kv, **over):
        base = dict(b=b, h_q=h_q, h_kv=h_kv, s_q=s_q, s_kv=s_kv, d_qk=128, d_v=128, causal=True, bottom_right=True, has_paged_kv=False, device_cc=(10, 3))
        base.update(over)
        return _facts(**base)

    assert pt.lookup(row, chunk(4, 64, 8, 128, 2048)) is True  # 256 Q tiles from a 2k cache: past both hand-rule bounds
    assert pt.lookup(row, chunk(2, 16, 2, 512, 10000)) is True  # off the tile: its own class and entry
    assert pt.lookup(row, chunk(4, 64, 8, 128, 2048, device_cc=(10, 0))) is None
    assert pt.lookup(row, chunk(4, 32, 32, 128, 2048)) is None  # MHA: no entry
    assert pt.lookup(row, chunk(4, 64, 8, 128, 2048, dtype=cudnn.data_type.HALF)) is None  # f16: not measured
    # The top-left counterpart has its own measured entry after #2120.
    top_left = chunk(4, 64, 8, 128, 2048, bottom_right=False)
    key = pt.class_key(row, top_left)
    assert key[6] == "causal_tl"
    assert pt.TABLE[key].study == "sm103_d128_fwd_dense_20261031"


@pytest.mark.L0
def test_cc103_d128_forward_dense_causal_gqa_entries_are_its_own():
    """cc 10.3's own d128 forward entries (study sm103_d128_fwd_dense_20261031, causal GQA half): dense unequal-length top-left causal GQA graphs lead
    on and off the 128-key tile, with no transfer. The same graphs on cc 10.0, mask-free graphs and MHA have no entry."""
    row = "sdpa_fwd_prefill_sm100"

    def fwd(b, h_q, h_kv, s, causal=True, **over):
        base = dict(b=b, h_q=h_q, h_kv=h_kv, s_q=s // 2, s_kv=s, d_qk=128, d_v=128, causal=causal, has_paged_kv=False, device_cc=(10, 3))
        base.update(over)
        return _facts(**base)

    assert pt.lookup(row, fwd(2, 32, 8, 4096)) is True  # on the tile
    assert pt.lookup(row, fwd(4, 16, 2, 3000)) is True  # off the tile: its own class and entry
    assert pt.lookup(row, fwd(2, 32, 8, 4096, device_cc=(10, 0))) is None
    assert pt.lookup(row, fwd(2, 32, 8, 4096, causal=False)) is None  # mask-free: lost on its holdout
    assert pt.lookup(row, fwd(2, 16, 16, 4096)) is None  # MHA: no entry
    assert pt.lookup(row, fwd(2, 32, 8, 4096, dtype=cudnn.data_type.HALF)) is None  # f16: not measured
    # Squares share the bottom-right class; the top-left study must not claim them.
    square = fwd(2, 32, 8, 4096, s_q=4096)
    key = pt.class_key(row, square)
    assert key[6] == "causal_br"
    assert pt.TABLE[key].study == "sm103_d128_fwd_chunk_20261031"
    for s_q in (5, 64, 8192):
        facts = fwd(1, 16, 2, 2048, s_q=s_q)
        assert pt.lookup(row, facts) is True
        assert pt.TABLE[pt.class_key(row, facts)].study == "sm103_d128_fwd_dense_20261031"


@pytest.mark.L0
def test_b300_dense_prefill_entries_lead_the_sm100_row():
    """bf16 dense prefill-phase d192 and windowed d64 lead on cc 10.3 from their own study; f16, other head dims, a paged cache
    and cc 10.0 are not answered by these entries."""
    from cudnn.sdpa.fwd import placement
    from cudnn.sdpa.fwd.engines import ENGINE_SPECS

    row = "sdpa_fwd_prefill_sm100"
    spec = next(s for s in ENGINE_SPECS if s.name == row)

    def prefill(**over):
        base = {"b": 16, "h_q": 32, "h_kv": 4, "s_q": 65, "s_kv": 3072, "d_qk": 192, "d_v": 192, "dtype": cudnn.data_type.BFLOAT16}
        base.update(causal=True, bottom_right=True, has_paged_kv=False, device_cc=(10, 3))
        base.update(over)
        return _facts(**base)

    half = cudnn.data_type.HALF
    d64 = {"d_qk": 64, "d_v": 64, "window_left": 1024}
    assert pt.TABLE[pt.class_key(row, prefill())].study == "sm103_dense_prefill_bf16_20261107"
    led = (
        prefill(),
        prefill(causal=False, bottom_right=False),
        prefill(h_q=8, h_kv=8, window_left=1024),
        prefill(s_kv=3073),
        prefill(h_q=8, h_kv=8, **d64),
        prefill(h_q=8, h_kv=8, s_kv=3073, **d64),
    )
    for facts in led:
        assert pt.lookup(row, facts) is True
        assert placement.place(spec, facts) == placement.LEAD

    assert pt.class_key(row, prefill(d_qk=64, d_v=64)) not in pt.TABLE  # d64 without a window
    assert pt.class_key(row, prefill(dtype=half)) not in pt.TABLE  # f16 keeps the hand rules
    assert pt.class_key(row, prefill(dtype=half, **d64)) not in pt.TABLE
    assert pt.class_key(row, prefill(dtype=half, d_qk=128, d_v=128)) not in pt.TABLE
    # a paged cache is another study's class (paged THD d192 x 192 context, sm100_prefill_d192_gaps_20261118)
    assert pt.TABLE[pt.class_key(row, prefill(has_paged_kv=True, page_size=64))].study == "sm100_prefill_d192_gaps_20261118"
    assert pt.class_key(row, prefill(device_cc=(10, 0))) not in pt.TABLE


@pytest.mark.L0
def test_sm107_te_thd_prefill_follows_its_study():
    """Studies sm107_thd_te_prefill_20261122 and sm107_thd_ragged_gqa_v2_20261122 (Rubin): Transformer Engine's THD form (ragged
    Q / K / V / O, packed totals declared) owns its causal classes. A context-parallel d256 chunk leads at equal and ragged lengths
    and a short cache trails; d128 ragged-length GQA keeps the hand rule, and FlashInfer's bounded declarations keep their own study."""
    from cudnn.sdpa.fwd import placement
    from cudnn.sdpa.fwd.engines import ENGINE_SPECS

    row = "sdpa_fwd_prefill_sm107"

    def f(**over):
        base = dict(b=64, h_q=32, h_kv=8, s_q=512, s_kv=8192, d_qk=256, d_v=256, causal=True, bottom_right=True, has_paged_kv=False, thd=True)
        base.update(device_cc=(10, 7), max_total_seq_len_q=64 * 512)
        base.update(over)
        return _facts(**base)

    chunk = f()
    assert pt.class_key(row, chunk)[5] == "thd" and pt.matched_entry(row, chunk).study == "sm107_thd_te_prefill_20261122"
    assert pt.lookup(row, chunk) is True and pt.lookup(row, f(s_kv=8193)) is True
    spec = next(s for s in ENGINE_SPECS if s.name == row)
    assert placement.place(spec, chunk) == placement.LEAD
    assert pt.lookup(row, f(s_q=128, s_kv=256)) is False  # a short cache
    ragged = f(max_total_seq_len_q=64 * 384)
    assert pt.class_key(row, ragged)[5] == "thd_ragged" and pt.matched_entry(row, ragged).study == "sm107_thd_ragged_gqa_v2_20261122"
    assert pt.lookup(row, ragged) is True
    assert pt.lookup(row, f(s_q=64, s_kv=65, max_total_seq_len_q=64 * 40)) is False  # off the tile, few query tokens per sequence
    assert pt.matched_entry(row, f(d_qk=128, d_v=128, max_total_seq_len_q=64 * 384)) is None  # d128 ragged GQA
    assert pt.matched_entry(row, f(h_q=8, max_total_seq_len_q=64 * 384)).study == "sm107_thd_te_prefill_20261122"  # ragged MHA
    assert pt.class_key(row, f(shape_overrides=True))[5] == "thd_bounded"
    assert pt.matched_entry(row, f(shape_overrides=True)).study == "sm107_thd_prefill_20261111"


@pytest.mark.L0
@pytest.mark.parametrize("window_left", [None, 127], ids=["causal", "window"])
def test_sm107_dense_d64_sink_prefill_follows_its_study(window_left):
    """Study sm107_d64_sink_prefill_20261112 (Rubin): dense d64 prefill with a sink leads off the 128-key tile at any length and on the
    tile up to 2^8.5 parallel tiles; without a sink, f16, or another part the hand rules keep deciding."""
    row = "sdpa_fwd_prefill_sm107"

    def f(**over):
        base = dict(b=1, h_q=64, h_kv=8, s_q=128, s_kv=131072, d_qk=64, d_v=64, causal=True, bottom_right=True, has_sink=True, window_left=window_left)
        base.update(has_paged_kv=False, padded=False, page_size=0, device_cc=(10, 7), device_sm_count=208)
        base.update(over)
        return _facts(**base)

    for s_kv in (131072, 131071):
        assert pt.lookup(row, f(s_kv=s_kv)) is True
        assert pt.matched_entry(row, f(s_kv=s_kv)).study == "sm107_d64_sink_prefill_20261112"
    assert pt.lookup(row, f(b=4, s_q=8192, s_kv=131072)) is False  # 4 x 8 x 64 tiles: past the on-tile threshold
    assert pt.lookup(row, f(b=4, s_q=8192, s_kv=131071)) is True
    assert getattr(pt.matched_entry(row, f(has_sink=False)), "study", None) != "sm107_d64_sink_prefill_20261112"
    assert pt.lookup(row, f(dtype=cudnn.data_type.HALF)) is None
    assert pt.lookup(row, f(device_cc=(10, 3))) is None


@pytest.mark.L0
@pytest.mark.parametrize("s_kv", [32768, 32769], ids=["on_tile", "off_tile"])
def test_sm80_paged_d128_mha_mtp_follows_its_study(s_kv):
    """Study sm80_d128_decode_place_20261128 (A100): d128 paged MHA MTP (S_q 2-4) leads small launches and keeps the backend for large
    ones, on and off the tile. MHA and GQA decode (S_q 1) do not take its entries."""
    row = "sdpa_fwd_prefill_sm80"
    study = "sm80_d128_decode_place_20261128"

    def gen(**over):
        base = dict(b=1, h_q=32, h_kv=32, s_q=2, s_kv=s_kv, d_qk=128, d_v=128, causal=True, bottom_right=True)
        base.update(device_cc=(8, 0), page_size=16, padded=True)
        base.update(over)
        return _facts(**base)

    for b, h, s_q in ((1, 32, 2), (2, 40, 4), (4, 16, 3)):
        f = gen(b=b, h_q=h, h_kv=h, s_q=s_q)
        assert pt.class_key(row, f)[4] == "mtp" and pt.class_key(row, f)[8] == "mha"
        assert pt.lookup(row, f) is True and pt.matched_entry(row, f).study == study, (b, h, s_q)
    for b, h in ((8, 32), (64, 12), (128, 40)):
        f = gen(b=b, h_q=h, h_kv=h, s_q=4)
        assert pt.lookup(row, f) is False and pt.matched_entry(row, f).study == study, (b, h)
    for h_q, h_kv in ((32, 32), (32, 8)):
        decode = pt.matched_entry(row, gen(h_q=h_q, h_kv=h_kv, s_q=1, causal=False, bottom_right=False))
        assert decode is None or decode.study != study


@pytest.mark.L0
@pytest.mark.parametrize("s_kv", [131072, 131073], ids=["on_tile", "off_tile"])
def test_sm80_dense_chunk_follows_its_study(s_kv):
    """Study sm80_dense_chunk_20261117 (A100): dense d256 GQA causal prefill leads past a cost floor, so qwen3.5's b 1 long-KV chunks
    (FROST 2.3-3.0x faster) lead and small squares keep the backend; d64 MHA causal leads past a floor off the tile. d128 GQA answers
    from its own re-study."""
    row = "sdpa_fwd_prefill_sm80"
    study = "sm80_dense_chunk_20261117"

    def f(**over):
        base = dict(b=1, h_q=4, h_kv=1, s_q=512, s_kv=s_kv, d_qk=256, d_v=256, causal=True, bottom_right=True)
        base.update(device_cc=(8, 0), has_paged_kv=False)
        base.update(over)
        return _facts(**base)

    assert pt.matched_entry(row, f()).study == study
    assert pt.lookup(row, f()) is True
    assert pt.lookup(row, f(s_q=128, s_kv=128)) is False  # a small square
    mha64 = dict(d_qk=64, d_v=64, h_q=16, h_kv=16)
    assert pt.matched_entry(row, f(**mha64)).study == study
    assert pt.lookup(row, f(**mha64)) is True
    assert pt.matched_entry(row, f(d_qk=128, d_v=128, h_q=8, h_kv=1)).study == "sm80_dense_d128_gqa_v4_split_20261117"  # its own re-study


@pytest.mark.L0
def test_sm120_decode_entries_follow_their_study():
    """Study sm120_decode_20261112 (RTX PRO 6000): paged d256 single-row decode keeps the backend, dense D576 single-row decode
    leads; d512 s_q 1 and paged D576 s_q 1 have no entry (hand rules decide: #2497, sm120_paged_d512_q1_v2_20261117 and its D576
    transfer check); sink-only d64 MTP has no entry, and windowed sink d64 MTP belongs to a later study."""
    row = "sdpa_fwd_prefill_sm120"

    def f(**over):
        base = dict(b=8, h_q=32, h_kv=2, s_q=1, s_kv=32768, d_qk=256, d_v=256, page_size=16, padded=True, device_cc=(12, 0), device_sm_count=188)
        base.update(over)
        return _facts(**base)

    for s_kv in (32768, 32767):
        assert pt.lookup(row, f(s_kv=s_kv)) is False
        assert pt.matched_entry(row, f(s_kv=s_kv)).study == "sm120_decode_20261112"
    assert pt.lookup(row, f(h_q=96, h_kv=1, d_qk=576, d_v=512, page_size=32)) is None
    assert pt.lookup(row, f(h_q=96, h_kv=1, d_qk=576, d_v=512, has_paged_kv=False, padded=False, page_size=0)) is True
    assert pt.lookup(row, f(b=64, h_q=64, h_kv=1, d_qk=512, d_v=512, page_size=64, s_kv=131072)) is None
    assert pt.lookup(row, f(b=8, h_q=64, h_kv=1, d_qk=512, d_v=512, page_size=64, s_kv=131071)) is None
    assert pt.lookup(row, f(h_q=128, h_kv=1, d_qk=512, d_v=512, has_paged_kv=False, padded=False, page_size=0)) is None
    sink = dict(h_q=64, h_kv=8, d_qk=64, d_v=64, s_q=2, has_sink=True, causal=True, bottom_right=True)
    assert pt.lookup(row, f(**sink)) is None
    assert pt.matched_entry(row, f(window_left=127, **sink)).study == "sm120_paged_d64_swa_sink_mtp_20261121"


@pytest.mark.L0
@pytest.mark.parametrize("s_kv", [131072, 131071], ids=["on_tile", "off_tile"])
def test_sm120_paged_window_decode_follows_its_study(s_kv):
    """Study sm120_paged_window_decode_20261117: paged sliding-window decode at s_q 1 leads on few KV-head units at d64 / d128 and
    always at d256 (gemma4 31B SWA at TP4 and muse_spark SWA ran the backend at 2.3-4.4x); an unwindowed graph is another class."""
    row = "sdpa_fwd_prefill_sm120"

    def dec(**over):
        base = dict(b=1, h_q=8, h_kv=4, s_q=1, s_kv=s_kv, d_qk=256, d_v=256, causal=True, bottom_right=True, window_left=1023)
        base.update(device_cc=(12, 0), page_size=16, padded=True)
        base.update(over)
        return _facts(**base)

    for over in (dict(), dict(b=64), dict(h_q=16, h_kv=2, d_qk=64, d_v=64, window_left=2047), dict(h_q=32, h_kv=4, d_qk=128, d_v=128)):
        assert pt.lookup(row, dec(**over)) is True, over
        assert pt.matched_entry(row, dec(**over)).study == "sm120_paged_window_decode_20261117"
    assert pt.lookup(row, dec(b=128, h_q=64, h_kv=8, d_qk=128, d_v=128)) is False  # 1024 KV-head units
    unwindowed = pt.matched_entry(row, dec(window_left=None))
    assert unwindowed is None or unwindowed.study != "sm120_paged_window_decode_20261117"  # another class: not this study's
    # d192 x V128: its own study, groups 2-16 (sm120_paged_window_decode_d192_v2_20261117)
    wide_k = dict(h_q=64, h_kv=4, d_qk=192, d_v=128, window_left=511)
    assert pt.lookup(row, dec(**wide_k)) is True
    assert pt.matched_entry(row, dec(**wide_k)).study == "sm120_paged_window_decode_d192_v2_20261117"
    assert pt.lookup(row, dec(**dict(wide_k, b=32, h_q=96, h_kv=8))) is False  # 256 KV-head units, group 12


@pytest.mark.L0
@pytest.mark.parametrize("s", [8192, 3000], ids=["on_tile", "off_tile"])
def test_sm120_deterministic_backward_follows_its_study(s):
    """Study sm120_det_bwd_20261117: deterministic SM120 backward graphs are classes of their own (phase prefill_det) and lead where
    the holdout exercised them (gpt-oss d64 SWA ran engine 7 at 9.8x); non-deterministic graphs keep their study, the unexercised
    pairs keep the hand rule, and on other rows a deterministic graph stays unmeasured."""
    row = "sdpa_bwd_sm120"

    def bwd(**over):
        base = dict(b=2, h_q=64, h_kv=64, s_q=s, s_kv=s, d_qk=64, d_v=64, causal=True, bottom_right=False, window_left=128)
        base.update(has_paged_kv=False, device_cc=(12, 0), deterministic=True)
        base.update(over)
        return _facts(**base)

    assert pt.class_key(row, bwd())[4] == "prefill_det"
    assert pt.lookup(row, bwd()) is True
    assert pt.matched_entry(row, bwd()).study == "sm120_det_bwd_20261117"
    assert pt.matched_entry(row, bwd(deterministic=False)).study == "sm120_bwd_bf16_20261107"
    d128 = dict(d_qk=128, d_v=128, h_q=32, h_kv=8)
    assert pt.lookup(row, bwd(s_q=1024, s_kv=1024, **d128)) is False  # the d128 window classes lead from S 2048
    assert pt.lookup(row, bwd(s_q=2048, s_kv=2048, **d128)) is True
    assert pt.lookup(row, bwd(d_qk=128, d_v=128, window_left=None)) is None  # d128 causal MHA: no holdout cell
    assert pt.class_key("sdpa_bwd_sm89", bwd(device_cc=(8, 9))) is None  # an unkeyed row: deterministic stays unmeasured


@pytest.mark.L0
@pytest.mark.parametrize("s", [8192, 5000], ids=["on_tile", "off_tile"])
def test_sm80_deterministic_backward_follows_its_study(s):
    """Study sm80_det_bwd_20261117: on A100 deterministic backward is keyed like SM120's; windowed d128 and windowed d64 GQA lead from
    S 4096, unwindowed classes keep the hand rule (measured `never`). d64 windowed MHA (gpt-oss) answers from its own study
    (sm80_det_bwd_d64mha_v3_20261117) from S ~3.5k on the tile, ~3.9k off it. Windows of up to ~384 keys key apart on this row
    (sm80_det_bwd_narrow_window_20261117) and lead from S ~900, except d128 MHA, which keeps its `window` rule."""
    row = "sdpa_bwd_sm80"

    def bwd(**over):
        base = dict(b=2, h_q=32, h_kv=8, s_q=s, s_kv=s, d_qk=128, d_v=128, causal=True, bottom_right=False, window_left=1023)
        base.update(has_paged_kv=False, device_cc=(8, 0), deterministic=True)
        base.update(over)
        return _facts(**base)

    assert pt.class_key(row, bwd())[4] == "prefill_det"
    for over in (dict(), dict(d_qk=64, d_v=64)):
        assert pt.lookup(row, bwd(**over)) is True, over
        assert pt.matched_entry(row, bwd(**over)).study == "sm80_det_bwd_20261117"
    assert pt.lookup(row, bwd(s_q=2048, s_kv=2048)) is False
    assert pt.lookup(row, bwd(window_left=None)) is None
    d64_mha = dict(h_q=64, h_kv=64, d_qk=64, d_v=64)
    assert pt.lookup(row, bwd(**d64_mha)) is True
    assert pt.matched_entry(row, bwd(**d64_mha)).study == "sm80_det_bwd_d64mha_v3_20261117"
    assert pt.lookup(row, bwd(s_q=3000, s_kv=3000, **d64_mha)) is False
    narrow = bwd(s_q=2048, s_kv=2048, window_left=127, **d64_mha)  # gpt-oss: engine 7 at 2.61x before the narrow class
    assert pt.class_key(row, narrow)[6] == "window_narrow"
    assert pt.lookup(row, narrow) is True
    assert pt.matched_entry(row, narrow).study == "sm80_det_bwd_narrow_window_20261117"
    assert pt.lookup(row, bwd(s_q=512, s_kv=512, window_left=127, **d64_mha)) is False
    assert pt.matched_entry(row, bwd(window_left=127, h_q=64, h_kv=64)).study == "sm80_det_bwd_20261117"  # d128 MHA keeps its rule
    assert pt.class_key("sdpa_bwd_sm120", bwd(window_left=127, device_cc=(12, 0)))[6] == "window"  # row-local


@pytest.mark.L0
def test_sm80_f16_dense_prefill_entries_are_their_own_study():
    """The A100 f16 dense prefill classes answer from their own study (sm80_f16_dense_prefill_20261106), not the bf16 one, and
    another Ampere part has no entry: the hand rules decide there."""
    row = "sdpa_fwd_prefill_sm80"

    def prefill(s_q, s_kv, d, h_q=16, h_kv=16, **over):
        base = dict(b=2, h_q=h_q, h_kv=h_kv, s_q=s_q, s_kv=s_kv, d_qk=d, d_v=d, dtype=cudnn.data_type.HALF, causal=True, bottom_right=True)
        base.update(has_paged_kv=False, device_cc=(8, 0))
        base.update(over)
        return _facts(**base)

    causal_d64 = prefill(1024, 1024, 64)
    assert pt.TABLE[pt.class_key(row, causal_d64)].study == "sm80_f16_dense_prefill_20261106"
    assert pt.lookup(row, causal_d64) is True  # d64 bottom-right causal MHA: FROST leads from 2^7.86 query tokens per request
    long_d128 = prefill(4096, 4096, 128, causal=False, bottom_right=False)
    assert pt.lookup(row, long_d128) is False  # d128 mask-free MHA: FROST leads only up to a cost of 2^23.02
    assert pt.lookup(row, prefill(1024, 1024, 64, causal=False, bottom_right=False)) is None  # a class the hand rules keep
    assert pt.lookup(row, prefill(16, 128, 128, causal=False, bottom_right=False)) is True  # small mask-free d128 MHA: FROST leads
    bf16 = prefill(1024, 1024, 64, dtype=cudnn.data_type.BFLOAT16)
    assert pt.TABLE[pt.class_key(row, bf16)].study == "sm80_dense_chunk_20261117"  # a bf16 study keeps the bf16 class
    assert pt.lookup(row, prefill(1024, 1024, 64, device_cc=(8, 6))) is None


@pytest.mark.L0
def test_a100_sxm_dense_prefill_entries_lead_only_their_classes():
    """MHA d64 windowed context leads on cc 8.0 from their own study; a class whose fit kept a threshold, whose tile
    twin did not fit `always`, or that failed qualification has no entry, and another Ampere part keeps the hand rules."""
    row = "sdpa_fwd_prefill_sm80"

    def prefill(d, dtype=cudnn.data_type.HALF, **over):
        base = dict(
            b=2,
            h_q=16,
            h_kv=16,
            s_q=512,
            s_kv=4096,
            d_qk=d,
            d_v=d,
            dtype=dtype,
            causal=False,
            bottom_right=False,
            has_paged_kv=False,
            device_cc=(8, 0),
        )
        base.update(over)
        return _facts(**base)

    window = dict(causal=True, bottom_right=True, window_left=256)
    assert pt.lookup(row, prefill(256)) is None  # MHA failed native qualification; keep the prior rule
    assert pt.lookup(row, prefill(256, h_q=32, h_kv=8)) is None  # GQA also failed qualification
    assert pt.lookup(row, prefill(256, h_q=32, h_kv=8, s_kv=4100)) is None  # keep the tile twin on the prior rule too
    assert pt.TABLE[pt.class_key(row, prefill(64, **window))].study == "sm80_dense_prefill_f16_20261107"
    assert pt.lookup(row, prefill(64, cudnn.data_type.BFLOAT16, **window)) is True
    assert pt.TABLE[pt.class_key(row, prefill(64, cudnn.data_type.BFLOAT16, **window))].study == "sm80_dense_prefill_bf16_20261107"

    assert pt.lookup(row, prefill(64, h_q=32, h_kv=8, **window)) is None  # f16 d64 windowed GQA: its on-tile class kept a threshold
    assert pt.lookup(row, prefill(64, cudnn.data_type.BFLOAT16, h_q=32, h_kv=8, **window)) is None  # bf16 d64 windowed GQA: failed qualification
    assert pt.lookup(row, prefill(256, causal=True, bottom_right=True)) is None  # f16 d256 causal: the off-tile class kept a threshold
    assert pt.lookup(row, prefill(256, device_cc=(8, 6))) is None


@pytest.mark.L0
@pytest.mark.parametrize("heads", [(32, 8), (32, 32)], ids=["gqa", "mha"])
def test_sm107_paged_prefill_entries_lead_their_classes(heads):
    """Study sm107_paged_prefill_20261109 (Rubin, FlashInfer's paged path): D192/V128 leads on the 128-key tile from 512 KV
    tokens and always off it; D256 leads everywhere. D128 belongs to the D128 studies; f16 borrows these entries
    (rubin_f16_prefill_20261127); a window, a mask-free D192 graph and another part keep the hand rules."""
    row = "sdpa_fwd_prefill_sm107"
    h_q, h_kv = heads

    def paged(d=(192, 128), **over):
        base = dict(b=4, h_q=h_q, h_kv=h_kv, s_q=128, s_kv=512, d_qk=d[0], d_v=d[1], causal=True, bottom_right=True)
        base.update(thd=True, max_total_seq_len_q=4 * 128, device_cc=(10, 7))
        base.update(over)
        return _facts(**base)

    assert pt.matched_entry(row, paged()).study == "sm107_paged_prefill_20261109"
    assert pt.lookup(row, paged(s_kv=384)) is False  # on the tile below 512 KV the backend keeps the lead
    assert pt.lookup(row, paged(s_kv=512)) is True
    assert pt.lookup(row, paged(s_kv=385)) is True  # off the tile: always
    assert pt.matched_entry(row, paged(s_kv=385)).study == "sm107_paged_prefill_20261109"
    for s_kv in (256, 257, 65536):
        assert pt.lookup(row, paged(d=(256, 256), s_kv=s_kv)) is True
        assert pt.matched_entry(row, paged(d=(256, 256), s_kv=s_kv)).study == "sm107_paged_prefill_20261109"
    d128 = "sm107_thd_prefill_20261111" if h_q != h_kv else "rubin_paged_unpacked_waves_20261128"  # unpacked MHA keys `prefill_one_q_tile`
    assert pt.matched_entry(row, paged(d=(128, 128))).study == d128
    assert pt.lookup(row, paged(dtype=cudnn.data_type.HALF)) is True
    assert pt.lookup(row, paged(dtype=cudnn.data_type.HALF, s_kv=384)) is False  # f16 answers like bf16 on both sides of the threshold
    assert pt.lookup(row, paged(window_left=128)) is None
    assert pt.lookup(row, paged(causal=False, bottom_right=False)) is None
    assert pt.lookup(row, paged(device_cc=(10, 3))) is None  # no transfer names this study


@pytest.mark.L0
@pytest.mark.parametrize(
    "d, heads, mask, on_tile, off_tile", _SM107_PAGED_MTP_SHORT_KV, ids=["d64", "d64_sink", "d64_sink_window", "d128", "d256", "d512_gqa", "d512", "d576"]
)
def test_sm107_paged_mtp_entries_lead_their_classes(d, heads, mask, on_tile, off_tile):
    """Study sm107_paged_mtp_20261110 (Rubin, the inference benchmark's paged generation graph): the bf16 MTP rows (s_q 2-4 under the
    bottom-right diagonal) lead from long caches down to the short-KV threshold of each class; d512 / D576 and the windowed d64 sink
    rows lead at any length; f16 borrows them (study f16_transfer_rubin_20261127). Without the diagonal, and on another part, the hand
    rules decide."""
    row = "sdpa_fwd_prefill_sm107"

    def mtp(**over):
        base = dict(b=1, h_q=heads[0], h_kv=heads[1], s_q=2, s_kv=8192, d_qk=d[0], d_v=d[1], causal=True, bottom_right=True)
        base.update(device_cc=(10, 7), page_size=16, padded=True, **mask)
        base.update(over)
        return _facts(**base)

    for s_kv in (8192, 8191, 1048576):
        assert pt.lookup(row, mtp(b=4, s_q=3, s_kv=s_kv)) is True
    for s_kv, verdict in on_tile + off_tile:
        assert pt.lookup(row, mtp(s_kv=s_kv)) is verdict, s_kv
        assert pt.matched_entry(row, mtp(s_kv=s_kv)).study == "sm107_paged_mtp_20261110"
    assert pt.lookup(row, mtp(causal=False, bottom_right=False, window_left=None)) is None
    for s_kv, verdict in on_tile + off_tile:
        assert pt.lookup(row, mtp(dtype=cudnn.data_type.HALF, s_kv=s_kv)) is verdict, s_kv
    assert pt.matched_entry(row, mtp(dtype=cudnn.data_type.HALF)).study == "sm107_paged_mtp_20261110"
    assert pt.lookup(row, mtp(device_cc=(10, 3))) is None  # no transfer names this study


@pytest.mark.L0
@pytest.mark.parametrize("device_cc", [(10, 0), (10, 3)])
def test_sm100_paged_d192_prefill_entries_follow_the_study(device_cc):
    """Study sm100_prefill_d192_gaps_20261118 (B200, B300 transfer): paged THD d192 x 192 context (step5) leads with the full cache and
    with a window, on and off the tile, on cc 10.0 and 10.3. The mimo d192 x 128 classes failed their holdout there; paged d192 x 128
    now has its own study (sm100_d192x128_paged_924_20261123). f16 borrows the bf16 entries (f16_transfer_sm100_20261129)."""
    row = "sdpa_fwd_prefill_sm100"

    def paged(**over):
        base = dict(b=1, h_q=64, h_kv=4, s_q=8192, s_kv=8192, d_qk=192, d_v=192, causal=True, bottom_right=True, thd=True)
        base.update(device_cc=device_cc, has_paged_kv=True, page_size=16, padded=True)
        base.update(over)
        return _facts(**base)

    for over in (dict(), dict(s_q=512, s_kv=131072), dict(s_q=512, s_kv=131073), dict(window_left=511), dict(window_left=511, s_kv=131073, s_q=2048)):
        assert pt.lookup(row, paged(**over)) is True, over
        assert pt.matched_entry(row, paged(**over)).study == "sm100_prefill_d192_gaps_20261118"
    assert pt.matched_entry(row, paged(d_v=128)).study == "sm100_d192x128_paged_924_20261123"  # mimo d192 x 128: its own study
    assert pt.matched_entry(row, paged(dtype=cudnn.data_type.HALF)).study == "sm100_prefill_d192_gaps_20261118"


@pytest.mark.L0
@pytest.mark.parametrize("device_cc", [(10, 0), (10, 3)])
def test_sm100_windowed_d128_prefill_keys_unpacked_groups_apart(device_cc):
    """Study sm100_d128_window_prefill_unpacked_20261118: SM100 / SM103 windowed paged d128 prefill whose GQA group the row does not
    pack whole keys `gqa_unpacked` and leads on the tile only up to 2k keys, off the tile as before. Group 8 packs whole and keeps the
    swa_prefill_20261031 entries; dense caches keep their key."""
    row = "sdpa_fwd_prefill_sm100"

    def paged(**over):
        base = dict(b=1, h_q=72, h_kv=8, s_q=1024, s_kv=131072, d_qk=128, d_v=128, causal=True, bottom_right=True, thd=True, window_left=511)
        base.update(device_cc=device_cc, has_paged_kv=True, page_size=16, padded=True)
        base.update(over)
        return _facts(**base)

    for h_q, h_kv in ((72, 8), (80, 8), (10, 1), (48, 8), (24, 2)):  # groups 9 / 10 / 10 / 6 / 12
        facts = paged(h_q=h_q, h_kv=h_kv)
        assert pt.class_key(row, facts)[8] == "gqa_unpacked", (h_q, h_kv)
        assert pt.lookup(row, facts) is False, (h_q, h_kv)
        assert pt.matched_entry(row, facts).study == "sm100_d128_window_prefill_unpacked_20261118"
        assert pt.lookup(row, paged(h_q=h_q, h_kv=h_kv, s_q=2048, s_kv=2048)) is True, (h_q, h_kv)
        assert pt.lookup(row, paged(h_q=h_q, h_kv=h_kv, s_kv=131073)) is True, (h_q, h_kv)
    packed = paged(h_q=64, h_kv=8)
    assert pt.class_key(row, packed)[8] == "gqa"
    assert pt.lookup(row, packed) is True
    assert pt.matched_entry(row, packed).study.endswith("_swa_prefill_20261031")
    for verify in (paged(h_q=80, h_kv=8, s_q=8, thd=False), paged(h_q=72, h_kv=8, s_q=255)):  # below the measured S_q: as before
        assert pt.class_key(row, verify)[8] == "gqa"
        assert pt.matched_entry(row, verify).study.endswith("_swa_prefill_20261031")
    assert pt.class_key(row, paged(has_paged_kv=False, padded=False, page_size=0))[8] == "gqa"


@pytest.mark.L0
@pytest.mark.parametrize("device_cc", [(10, 0), (10, 3)])
def test_sm100_dense_d192x128_window_sink_prefill_entries_follow_the_study(device_cc):
    """Study sm100_d192x128_swa_sink_pack_20261118: mimo swa dense d192 x 128 context (128-key window, sink) keys `gqa` when the row
    packs the group whole and `gqa_unpacked` otherwise; on the tile each leads past its tiles floor (the b 1 2048-square 16-head rows,
    1.27-1.31 on GB200, stay with the backend), off the tile both lead. Paged caches keep their key."""
    row = "sdpa_fwd_prefill_sm100"

    def dense(**over):
        base = dict(b=1, h_q=64, h_kv=8, s_q=2048, s_kv=2048, d_qk=192, d_v=128, causal=True, bottom_right=True, window_left=127, has_sink=True)
        base.update(device_cc=device_cc, has_paged_kv=False)
        base.update(over)
        return _facts(**base)

    v1, v2 = "sm100_d192x128_swa_sink_pack_20261118", "sm100_d192x128_swa_sink_v2_20261121"  # v2 re-fit the packed side on the tile
    for over, key, lead, study in (
        (dict(), "gqa", True, v2),
        (dict(h_q=128), "gqa", True, v2),
        (dict(h_q=16, h_kv=1), "gqa", False, v2),
        (dict(h_q=16, h_kv=2), "gqa", False, v2),
        (dict(h_q=16, h_kv=1, s_q=8192, s_kv=8192), "gqa", True, v2),
        (dict(h_q=16, h_kv=1, s_kv=2049), "gqa", True, v1),
        (dict(h_q=48), "gqa_unpacked", False, v1),
        (dict(h_q=96, s_q=16384, s_kv=16384, b=2), "gqa_unpacked", True, v1),
        (dict(h_q=48, s_kv=2049), "gqa_unpacked", True, v1),
    ):
        facts = dense(**over)
        assert pt.class_key(row, facts)[8] == key, over
        assert pt.lookup(row, facts) is lead, over
        assert pt.matched_entry(row, facts).study == study, over
    assert pt.class_key(row, dense(has_paged_kv=True, page_size=16, padded=True, thd=True, h_q=48))[8] == "gqa"
    for over in (dict(h_q=16, h_kv=1, s_q=8, s_kv=131072, b=128), dict(h_q=48, s_q=255)):  # below the measured S_q: the hand rules
        assert pt.class_key(row, dense(**over))[8] == "gqa_short", over
        assert pt.lookup(row, dense(**over)) is None, over


@pytest.mark.L0
@pytest.mark.parametrize("device_cc", [(10, 0), (10, 3)])
def test_sm100_dense_d192x128_window_long_cache_follows_its_study(device_cc):
    """Study sm100_d192x128_swa_sink_v2_20261121: on the tile, packed mimo swa dense d192 x 128 context over a cache of 2^16 keys or
    more keys `gqa_long_cache`. FROST leads from a smaller grid there than over a short cache, and its lead only grows with the grid or
    the cache. Off the tile, unpacked groups, paged caches and S_q below the measured floor keep their keys."""
    row = "sdpa_fwd_prefill_sm100"

    def f(b, h_q, h_kv, s_q, s_kv, **over):
        base = dict(b=b, h_q=h_q, h_kv=h_kv, s_q=s_q, s_kv=s_kv, d_qk=192, d_v=128, causal=True, bottom_right=True, window_left=127, has_sink=True)
        base.update(device_cc=device_cc, has_paged_kv=False)
        base.update(over)
        return _facts(**base)

    long_key = pt.class_key(row, f(1, 16, 1, 512, 131072))
    assert long_key == (row, device_cc, "bf16", (192, 128), "prefill", "dense", "window", True, "gqa_long_cache", False)
    assert pt.matched_entry(row, f(1, 16, 1, 512, 131072)).study == "sm100_d192x128_swa_sink_v2_20261121"
    assert pt.class_key(row, f(1, 16, 1, 512, 1 << 16))[8] == "gqa_long_cache"
    assert pt.class_key(row, f(1, 16, 1, 512, (1 << 16) - 128))[8] == "gqa"
    assert pt.class_key(row, f(1, 16, 1, 512, 131073))[8:] == ("gqa", True)
    assert pt.class_key(row, f(1, 48, 8, 512, 131072))[8] == "gqa_unpacked"
    assert pt.class_key(row, f(1, 16, 1, 255, 131072))[8] == "gqa_short"
    assert pt.class_key(row, f(1, 16, 1, 512, 131072, has_paged_kv=True, page_size=16, padded=True, thd=True))[8] != "gqa_long_cache"
    assert pt.class_key(row, f(1, 16, 1, 512, 131072, d_qk=128, d_v=128))[8] != "gqa_long_cache"
    # the same chunk leads over a long cache but not over a short one
    assert pt.lookup(row, f(1, 16, 1, 512, 131072)) is True
    assert pt.lookup(row, f(1, 16, 1, 512, 32768)) is False
    # both verdicts inside the class, and the lead is monotone in the grid and the cache
    assert pt.lookup(row, f(1, 16, 1, 256, 1 << 16)) is False
    for s_q, s_kv in ((256, 1 << 16), (512, 1 << 16), (256, 1 << 17), (1024, 1 << 17)):
        leads = [pt.lookup(row, f(b, 16 * k, k, s_q, s_kv)) for b in (1, 2, 4) for k in (1, 2, 4)]
        assert leads == sorted(leads), (s_q, s_kv)
    for b, h_q, h_kv, s_q in ((1, 16, 1, 256), (1, 16, 2, 512), (2, 64, 8, 256)):
        leads = [pt.lookup(row, f(b, h_q, h_kv, s_q, kv)) for kv in (1 << 16, 1 << 17, 1 << 18)]
        assert leads == sorted(leads), (b, h_q, h_kv, s_q)


@pytest.mark.L0
@pytest.mark.parametrize("device_cc", [(10, 0), (10, 3)])
def test_sm100_window_decode_follows_its_study(device_cc):
    """Study sm100_window_decode_v2_20261121: windowed paged single-row decode at d128 / d64. A GQA group the row packs only in part
    keys `gqa_partial`, apart from whole packs; FROST leads whole packs between a grid floor and a ceiling, and the partial-pack
    rows of the nightly keep the backend. Unpacked groups, unwindowed decode, MTP and other head dims keep their keys and entries."""
    row = "sdpa_fwd_prefill_sm100"
    study = "sm100_window_decode_v2_20261121"

    def f(b, h_q, h_kv, s_kv=131072, d=128, **over):
        base = dict(b=b, h_q=h_q, h_kv=h_kv, s_q=1, s_kv=s_kv, d_qk=d, d_v=d, causal=True, bottom_right=True, window_left=511)
        base.update(device_cc=device_cc, has_paged_kv=True, page_size=16, padded=True)
        base.update(over)
        return _facts(**base)

    for d, h_q, h_kv, group in ((128, 16, 2, "gqa"), (128, 80, 8, "gqa_partial"), (128, 24, 2, "gqa_partial"), (64, 16, 2, "gqa")):
        for s_kv in (131072, 131073):
            key = pt.class_key(row, f(128, h_q, h_kv, s_kv, d))
            assert key == (row, device_cc, "bf16", (d, d), "q1", "paged", "window", False, group, s_kv % 128 != 0), key
            assert pt.matched_entry(row, f(128, h_q, h_kv, s_kv, d)).study == study
    # unpacked groups keep no entry; unwindowed decode, MTP and d256 do not key the partial pack
    for d, h_q, h_kv in ((128, 72, 8), (64, 80, 8)):
        assert pt.class_key(row, f(128, h_q, h_kv, d=d))[8] == "gqa_unpacked" and pt.matched_entry(row, f(128, h_q, h_kv, d=d)) is None
    assert pt.class_key(row, f(128, 80, 8, window_left=None, causal=False, bottom_right=False))[8] == "gqa"
    assert pt.class_key(row, f(128, 80, 8, s_q=4))[8] != "gqa_partial"
    assert pt.class_key(row, f(128, 80, 8, d=256))[8] != "gqa_partial"
    # whole packs: both verdicts, the lead between a floor and a ceiling of the grid
    for d in (128, 64):
        assert pt.lookup(row, f(1, 16, 2, d=d)) is False
        assert pt.lookup(row, f(64, 16, 2, s_kv=8192, d=d)) is True
    assert pt.lookup(row, f(128, 16, 2)) is True
    assert pt.lookup(row, f(128, 128, 16)) is False
    # the nightly's partial packs (ripple_swa) keep the backend at b 128
    for h_q, h_kv in ((80, 8), (10, 1)):
        assert pt.lookup(row, f(128, h_q, h_kv, window_left=1023)) is False


@pytest.mark.L0
@pytest.mark.parametrize("device_cc", [(10, 0), (10, 3)])
def test_sm100_paged_d192x128_context_entries_follow_the_study(device_cc):
    """Study sm100_d192x128_paged_924_20261123 (cuDNN 9.24.0.43): mimo full paged d192 x 128 context (THD Q) leads from S_q 256 on and
    off the tile, including the 512-query chunks over a 128k cache and the small squares the earlier pooled-build fit left on the
    backend; graphs below S_q 256 (spec-decode verify included) key `gqa_short` and keep the hand rules."""
    row = "sdpa_fwd_prefill_sm100"

    def paged(**over):
        base = dict(b=1, h_q=64, h_kv=4, s_q=8192, s_kv=8192, d_qk=192, d_v=128, causal=True, bottom_right=True, thd=True)
        base.update(device_cc=device_cc, has_paged_kv=True, page_size=16, padded=True)
        base.update(over)
        return _facts(**base)

    for over in (
        dict(),
        dict(h_q=128, h_kv=8, s_q=32768, s_kv=32768),
        dict(s_q=512, s_kv=131072),
        dict(h_q=128, h_kv=8, s_q=512, s_kv=131072),
        dict(s_q=768, s_kv=768),
        dict(s_q=256, s_kv=256),
        dict(s_q=256, s_kv=1024),
        dict(s_q=300, s_kv=4097),
    ):
        facts = paged(**over)
        assert pt.class_key(row, facts)[8] == "gqa", over
        assert pt.lookup(row, facts) is True, over
        assert pt.matched_entry(row, facts).study == "sm100_d192x128_paged_924_20261123"
    for short in (paged(s_q=8, s_kv=131072, thd=False), paged(s_q=255, s_kv=16384)):
        assert pt.class_key(row, short)[8] == "gqa_short"
        assert pt.lookup(row, short) is None


@pytest.mark.L0
def test_sm90_d192x128_verify_entries_follow_the_study():
    """Study sm90_d192x128_verify_20261118 (H100): mimo d192 x 128 spec-decode verify. Dense full cache leads on the KV tile past a cost
    floor and always off it; paged leads with the full cache and with a window + sink on and off the tile; dense window + sink failed
    its holdout here (the v2 study answers it)."""
    row = "sdpa_fwd_prefill_sm90"

    def g(**over):
        base = dict(b=128, h_q=64, h_kv=4, s_q=8, s_kv=131072, d_qk=192, d_v=128, causal=True, bottom_right=True, device_cc=(9, 0), has_paged_kv=False)
        base.update(over)
        return _facts(**base)

    study = "sm90_d192x128_verify_20261118"
    assert pt.class_key(row, g())[4] == "verify"
    assert pt.lookup(row, g()) is True and pt.matched_entry(row, g()).study == study
    assert pt.lookup(row, g(b=1, h_q=16, h_kv=1, s_q=5, s_kv=2048)) is False  # below the on-tile dense cost floor
    assert pt.lookup(row, g(b=1, h_q=16, h_kv=1, s_q=5, s_kv=2049)) is True  # off the tile: always
    paged = dict(has_paged_kv=True, page_size=16, padded=True)
    for kv in (131072, 131073):
        assert pt.lookup(row, g(**paged, b=1, h_q=16, h_kv=1, s_kv=kv)) is True
        assert pt.matched_entry(row, g(**paged, window_left=127, has_sink=True, b=1, h_q=16, h_kv=2, s_kv=kv)).study == study
    dense_sink = pt.matched_entry(row, g(window_left=127, has_sink=True, h_q=64, h_kv=8))
    assert dense_sink is None or dense_sink.study != study


@pytest.mark.L0
@pytest.mark.parametrize("d", [(512, 512), (576, 512)], ids=["d512", "d576"])
@pytest.mark.parametrize("h_kv", [1, 2])
def test_sm107_paged_mla_single_row_decode_follows_the_q1_study(d, h_kv):
    """Study sm107_decode_q1_20261112 leads paged d512 / D576 s_q == 1 at every length on and off the tile, h_kv 1 and 2 (FROST
    0.12-0.83 of the backend). f16 borrows the bf16 entries (f16_transfer_rubin_gen_20261129); another part keeps the hand rules."""
    row = "sdpa_fwd_prefill_sm107"
    for s_kv in (131072, 131071, 1024, 1023):
        facts = _facts(b=128, h_q=16 * h_kv, h_kv=h_kv, s_q=1, s_kv=s_kv, d_qk=d[0], d_v=d[1], device_cc=(10, 7), page_size=64, padded=True)
        assert pt.lookup(row, facts) is True
        assert pt.matched_entry(row, facts).study == "sm107_decode_q1_20261112"
    facts = dict(b=8, h_q=64, h_kv=1, s_q=1, s_kv=8192, d_qk=d[0], d_v=d[1], page_size=64, padded=True)
    assert pt.matched_entry(row, _facts(device_cc=(10, 7), dtype=cudnn.data_type.HALF, **facts)).study == "sm107_decode_q1_20261112"
    assert pt.lookup(row, _facts(device_cc=(10, 3), **facts)) is None


@pytest.mark.L0
@pytest.mark.parametrize("s_kv", [131072, 131073], ids=["on_tile", "off_tile"])
def test_d576_mla_prefill_follows_its_study(s_kv):
    """Study sm100_d576_prefill_20261117: absorbed-MLA (576, 512) dense prefill leads on B200, B300 (its transfer check) and Rubin;
    FROST ran 0.09-0.20 of the default backend. The paged twin is retired after an edge supplement (a small square at 1.157)."""
    study = "sm100_d576_prefill_20261117"

    def chunk(cc, paged, **over):
        base = dict(b=1, h_q=96, h_kv=1, s_q=1024, s_kv=s_kv, d_qk=576, d_v=512, causal=True, bottom_right=True, device_cc=cc)
        base.update(has_paged_kv=paged, padded=paged, page_size=32 if paged else 0, thd=paged, max_total_seq_len_q=1024 if paged else None)
        base.update(over)
        return _facts(**base)

    for row, cc, layouts in (("sdpa_fwd_prefill_sm100", (10, 0), (False,)), ("sdpa_fwd_prefill_sm107", (10, 7), (False,))):
        for paged in layouts:
            for over in (dict(), dict(b=16, h_q=24, s_q=8)):
                # Rubin's padded-Q GQA verify keys `verify` and answers from the prefill entry while its own class has none
                verify = row == "sdpa_fwd_prefill_sm107" and over
                assert pt.class_key(row, chunk(cc, paged, **over))[4] == ("verify" if verify else "prefill")
                assert pt.lookup(row, chunk(cc, paged, **over)) is True, (row, paged, over)
                assert pt.matched_entry(row, chunk(cc, paged, **over)).study == study
    assert getattr(pt.matched_entry("sdpa_fwd_prefill_sm107", chunk((10, 7), True)), "study", None) != study
    assert pt.lookup("sdpa_fwd_prefill_sm100", chunk((10, 3), False)) is True
    assert pt.matched_entry("sdpa_fwd_prefill_sm100", chunk((10, 3), False)).study == study
    # the paged twin was retired (edge_supp_20261117: 1.157 on a small square); its re-study answers cc 10.0 and, by transfer, cc 10.3
    for cc in ((10, 0), (10, 3)):
        assert pt.matched_entry("sdpa_fwd_prefill_sm100", chunk(cc, True)).study == "sm100_d576_paged_v2_20261117"
        assert pt.lookup("sdpa_fwd_prefill_sm100", chunk(cc, True)) is True
    if s_kv % 128:  # off the tile: a tiny square sits below the cost floor
        assert pt.lookup("sdpa_fwd_prefill_sm100", chunk((10, 0), True, b=1, h_q=8, s_q=33, s_kv=33, max_total_seq_len_q=33)) is False


@pytest.mark.L0
def test_sm107_thd_prefill_bounded_declarations_follow_the_study():
    """Study sm107_thd_prefill_20261111 answers FlashInfer's ragged declarations by what they declare. The short-row envelope
    (S_q 128) leads at d64 / D192 causal / d256, where the backend's short-row engine ran 1.5-6.5x behind FROST; at d128 it
    keeps the backend from 64 query heads (FROST runs that declaration unpacked) and leads on the small bounded classes. The long
    envelope leads at d64; at d128 the holdout dropped the entry, so the hand rules decide. An exact graph of the same shape
    is another class, Transformer Engine's (sm107_thd_te_prefill_20261122)."""
    row = "sdpa_fwd_prefill_sm107"
    study = "sm107_thd_prefill_20261111"
    for d in ((64, 64), (192, 128), (256, 256)):
        assert pt.lookup(row, _fi_ragged(d, 32, 8)) is True, d
        assert pt.matched_entry(row, _fi_ragged(d, 32, 8)).study == study
    assert pt.class_key(row, _fi_ragged((256, 256), 32, 8))[4:6] == ("prefill_short_q", "thd_bounded")
    assert pt.lookup(row, _fi_ragged((128, 128), 32, 8)) is True
    assert pt.lookup(row, _fi_ragged((128, 128), 64, 8)) is False
    assert pt.lookup(row, _fi_ragged((128, 128), 32, 8, b=2, s_kv=4096, total=256)) is True
    assert pt.lookup(row, _fi_ragged((64, 64), 32, 8, s_q=65536)) is True
    assert pt.lookup(row, _fi_ragged((128, 128), 32, 8, s_q=65536)) is None
    exact = _fi_ragged((256, 256), 32, 8, b=4, s_q=96, s_kv=4000, total=384, shape_overrides=False)
    assert pt.class_key(row, exact)[5] == "thd" and pt.matched_entry(row, exact).study == "sm107_thd_te_prefill_20261122"
    half = _fi_ragged((256, 256), 32, 8, dtype=cudnn.data_type.HALF)  # f16 borrows the study (rubin_f16_prefill_20261127)
    assert pt.lookup(row, half) is True and pt.matched_entry(row, half).study == study
    assert pt.lookup(row, _fi_ragged((128, 128), 32, 8, dtype=cudnn.data_type.HALF)) is None  # d128 / D192 nonpaged THD: hand rules
    assert pt.lookup(row, _fi_ragged((192, 128), 32, 8, dtype=cudnn.data_type.HALF)) is None
    te = dict(b=4, s_q=96, s_kv=4000, total=384, shape_overrides=False, dtype=cudnn.data_type.HALF)  # Transformer Engine's exact THD
    assert pt.matched_entry(row, _fi_ragged((256, 256), 32, 8, **te)).study == "sm107_thd_te_prefill_20261122"
    assert pt.matched_entry(row, _fi_ragged((128, 128), 32, 8, **te)) is None


@pytest.mark.L0
def test_sm107_thd_prefill_paged_entries_follow_the_study():
    """The same study's exact paged classes: d256 mask-free leads everywhere (0.38-0.80 of the default on the holdout), d128
    mask-free GQA squares past the threshold keep the backend, and d128 mask-free MHA keeps the hand rules (the holdout dropped
    both tile twins)."""
    row = "sdpa_fwd_prefill_sm107"

    def paged(d, h_q, h_kv, b=4, s_q=512, s_kv=4096, causal=False, **over):
        base = dict(b=b, h_q=h_q, h_kv=h_kv, s_q=s_q, s_kv=s_kv, d_qk=d[0], d_v=d[1], causal=causal, bottom_right=causal)
        base.update(thd=True, padded=True, page_size=16, max_total_seq_len_q=b * s_q, device_cc=(10, 7))
        base.update(over)
        return _facts(**base)

    for s_kv in (4096, 4100):
        assert pt.lookup(row, paged((256, 256), 32, 8, s_kv=s_kv)) is True
        assert pt.matched_entry(row, paged((256, 256), 32, 8, s_kv=s_kv)).study == "sm107_thd_prefill_20261111"
    assert pt.lookup(row, paged((128, 128), 32, 8, b=16, s_q=2688, s_kv=2688)) is False
    assert pt.lookup(row, paged((128, 128), 32, 32)) is None
    assert pt.lookup(row, paged((128, 128), 32, 32, s_kv=4100)) is None
    assert pt.lookup(row, paged((128, 128), 32, 8, causal=True)) is True


@pytest.mark.L0
@pytest.mark.parametrize("s_kv", [62208, 62209], ids=["on_tile", "off_tile"])
def test_sm90_mha_mtp_follows_its_study(s_kv):
    """Study sm90_mha_mtp_v2_20261117 (H100): dense d128 MHA MTP leads while few head-batch units cover a long cache (FROST splits
    KV; the h200 auto-regressive DiT 9/9 ran 6.4x on the backend) and keeps the backend from about 2^6 tiles."""
    row = "sdpa_fwd_prefill_sm90"

    def mtp(**over):
        base = dict(b=1, h_q=9, h_kv=9, s_q=2, s_kv=s_kv, d_qk=128, d_v=128, causal=True, bottom_right=True)
        base.update(has_paged_kv=False, device_cc=(9, 0))
        base.update(over)
        return _facts(**base)

    for over in (dict(), dict(s_q=4), dict(b=4, h_q=12, h_kv=12)):
        assert pt.lookup(row, mtp(**over)) is True, over
        assert pt.matched_entry(row, mtp(**over)).study == "sm90_mha_mtp_v2_20261117"
    assert pt.lookup(row, mtp(b=16, h_q=32, h_kv=32)) is False
    assert pt.matched_entry(row, mtp(h_q=32, h_kv=8)).study == "sm90_d128_h100_refit_20261114"  # GQA keeps its study


@pytest.mark.L0
@pytest.mark.parametrize("key, direction, threshold, feature", _SM90_D128_ENTRIES)
def test_sm90_d128_classes_follow_their_study(key, direction, threshold, feature):
    """Study sm90_d128_h100_refit_20261114 (Rule S12): each SM90 exact dense d128 class the D128 template serves answers from its own entry, on both
    sides of a threshold; the on- and off-tile classes are each their own and a long off-tile length stays in its class."""
    row = "sdpa_fwd_prefill_sm90"
    found = [f for f in _sm90_d128_candidates(key) if pt.class_key(row, f) == key]
    assert found, key
    for f in found[:8]:
        entry = pt.matched_entry(row, f)
        assert entry is not None and entry.study == _SM90_D128_STUDY, (key, entry)
    if direction in ("always", "never"):
        assert all(pt.lookup(row, f) is (direction == "always") for f in found)
    else:
        values = sorted(((pt.FEATURES[feature](f), f) for f in found), key=lambda vf: vf[0])
        below = [f for v, f in values if (v < threshold if direction == "ge" else v > threshold)]
        above = [f for v, f in values if (v >= threshold if direction == "ge" else v <= threshold)]
        assert below and above, (key, threshold, [v for v, _ in values][:3], [v for v, _ in values][-3:])
        assert pt.lookup(row, below[-1]) is False and pt.lookup(row, above[0]) is True
    # the twin class across the first placement tile, and a long off-tile control in the off-tile class
    f = found[0]
    twin = dataclasses.replace(f, s_kv=f.s_kv - 64 if key[9] else f.s_kv + 64)
    assert pt.class_key(row, twin)[9] is (not key[9])
    if key[9]:
        long = dataclasses.replace(f, s_kv=65535)
        assert pt.class_key(row, long) == key and pt.matched_entry(row, long).study == _SM90_D128_STUDY


@pytest.mark.L0
def test_sm90_d128_square_causal_reads_bottom_right():
    """A square causal mask reads causal_br from either corner; top-left is its own class only with S_q != S_kv."""
    row = "sdpa_fwd_prefill_sm90"
    base = dict(
        b=4,
        h_q=32,
        h_kv=8,
        d_qk=128,
        d_v=128,
        dtype=cudnn.data_type.BFLOAT16,
        causal=True,
        has_paged_kv=False,
        padded=False,
        page_size=0,
        device_cc=(9, 0),
        device_sm_count=132,
    )
    assert pt.class_key(row, _facts(s_q=1024, s_kv=1024, bottom_right=False, **base))[6] == "causal_br"
    assert pt.class_key(row, _facts(s_q=1024, s_kv=1024, bottom_right=True, **base))[6] == "causal_br"
    assert pt.class_key(row, _facts(s_q=512, s_kv=1024, bottom_right=False, **base))[6] == "causal_tl"


@pytest.mark.L0
def test_sm90_d128_hand_rule_answers_exactly_its_classes(monkeypatch):
    """Study sm90_d128_h100_refit_20261114: _place_sm90_d128 answers exactly the exact dense d128 classes whose generated entries did not qualify on
    the fresh holdout (Rule S12's allowed case, its reason in the rule); every other class the study fitted is answered by
    its table entry. Default placement: the FROST flag unset in the body."""
    monkeypatch.delenv("CUDNN_FRONTEND_ENABLE_FROST_ENGINES", raising=False)
    from cudnn.sdpa.fwd import placement
    from cudnn.sdpa.fwd.engines import ENGINE_SPECS

    spec = next(s for s in ENGINE_SPECS if s.name == "sdpa_fwd_sm90_f16_three_wg")
    row = "sdpa_fwd_prefill_sm90"
    assert placement.SM90_D128_HAND_RULE_CLASSES == _SM90_D128_HAND_RULE_CLASSES
    for key in sorted(_SM90_D128_HAND_RULE_CLASSES, key=repr):
        found = [f for f in _sm90_d128_candidates(key) if pt.class_key(row, f) == key]
        assert found, key
        for f in found[:4]:
            assert pt.lookup(row, f) is None, key
            assert placement.place(spec, f) == placement._place_sm90_d128(f), key
    for param in _SM90_D128_ENTRIES:
        key = param.values[0]
        assert key not in _SM90_D128_HAND_RULE_CLASSES
        f = next(f for f in _sm90_d128_candidates(key) if pt.class_key(row, f) == key)
        assert placement.place(spec, f) == (placement.LEAD if pt.lookup(row, f) else placement.TRAIL), key
