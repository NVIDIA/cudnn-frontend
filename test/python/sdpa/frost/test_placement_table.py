# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The generated placement table's machinery: well-formed entries, the runtime class key the generator also uses, how an entry
answers (thresholds, second conditions, transfers, the verify fallback) and the boundary between table-decided and hand-rule
graphs. Entries are exercised synthetically; whether the measured entries pick near-best plans is
``test_placement_near_best.py``'s job, on recorded timings."""

import math
import re

import pytest

import cudnn
from cudnn.sdpa import placement_table as pt
from cudnn.sdpa.graph_analyzer import SdpaGraphFacts

# Host-side and arch-independent. The owner lane is the sm100 GPU lane, which every placement change runs;
# GPU lanes deselect cpu_only_test, so that marker would leave this to the separately gated CPU lane.
pytestmark = pytest.mark.host_only(100)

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


_SM120_PLAN_GROUP = re.compile(r"(gqa|mha)_m(64|128)p?s?")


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
            and (
                group
                in (
                    "mha",
                    "gqa",
                    "gqa_unpacked",
                    "gqa_split",
                    "gqa_body",
                    "gqa_partial",
                    "gqa_long_cache",
                    "gqa_fill",
                    "gqa_wide",
                    "gqa_untimed",
                    "gqa_xwide",
                    "gqa_thd",
                    "gqa_swap_ab",
                    "gqa_swap_ab16",
                )
                or _SM120_PLAN_GROUP.fullmatch(group)
            )
        )
        # A planned-launch group (`_sm120_dense_q_plan`) keys SM120 padded-Q paged prefill only.
        assert not _SM120_PLAN_GROUP.fullmatch(group) or (row, phase, layout) == ("sdpa_fwd_prefill_sm120", "prefill", "paged"), key
        assert mask != "window_narrow" or (row in pt.SM80_DET_NARROW_WINDOW_ROWS and phase == "prefill_det"), key  # a row-local key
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
        assert group != "gqa_wide" or (row, heads, phase, layout) == ("sdpa_fwd_prefill_sm100", (64, 64), "q1", "paged"), key
        assert group != "gqa_untimed" or (row, heads, phase, layout) == ("sdpa_fwd_prefill_sm100", (128, 128), "q1", "paged"), key
        assert group != "gqa_xwide" or (row, heads, phase, layout) == ("sdpa_fwd_prefill_sm100", (64, 64), "q1", "paged"), key
        assert group != "gqa_thd" or (row, phase, layout) == ("sdpa_fwd_prefill_sm100", "q1", "paged"), key
        assert group != "gqa_long_cache" or (row, heads, layout, mask, kv_off_tile) == ("sdpa_fwd_prefill_sm100", (192, 128), "dense", "window", False), key
        assert isinstance(kv_off_tile, bool)
        assert entry.direction in ("always", "never", "ge", "le", "tree") and entry.study
        assert (entry.log2_work is None) == (entry.direction in ("always", "never", "tree"))
        assert (entry.tree is not None) == (entry.direction == "tree") and _tree_leaves(entry.tree) <= 16, key
        assert entry.feature in pt.FEATURES
        assert entry.also is None or (
            entry.direction in ("ge", "le") and entry.also[0] in ("ge", "le") and isinstance(entry.also[1], float) and entry.also[2] in pt.FEATURES
        ), key


def _tree_leaves(node) -> int:
    """Verdict leaves; a None leaf (no verdict) does not count."""
    if node is None or isinstance(node, bool):
        return int(node is not None)
    feature, threshold, low, high = node
    assert feature in pt.FEATURES and isinstance(threshold, float), node
    return _tree_leaves(low) + _tree_leaves(high)


@pytest.mark.L0
def test_tree_entry_takes_the_low_branch_at_its_threshold():
    facts = _facts()
    kv, q = pt.FEATURES["kv"](facts), pt.FEATURES["q"](facts)
    assert pt._answer(pt.Entry("tree", None, "synthetic", tree=("kv", float(kv), ("q", float(q), True, False), False)), facts) is True
    assert pt._answer(pt.Entry("tree", None, "synthetic", tree=("kv", float(kv) - 1.0, True, False)), facts) is False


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
@pytest.mark.parametrize("tail", [0, 1], ids=["aligned", "off-tile"])
def test_sm103_underfilled_thd_gqa_does_not_borrow_the_prefill_entry(monkeypatch, tail):
    """Changing just the cache can leave query tiles unchanged while taking a graph outside the transfer."""

    def graph(q, kv, **over):
        cfg = dict(b=1, h_q=12, h_kv=4, d_qk=128, d_v=128, thd=True, has_paged_kv=False, s_q=q, s_kv=kv - tail, device_cc=(10, 3), device_sm_count=148)
        return _facts(**dict(cfg, **over))

    source = graph(512, 1024, device_cc=(10, 0))
    monkeypatch.setattr(pt, "PART_TRANSFERS", {(10, 3): ((10, 0), frozenset({"synthetic"}))})
    _install(monkeypatch, {pt.class_key(ROW, source): pt.Entry("always", None, "synthetic")})
    short, long = graph(512, 1024), graph(512, 32768)
    assert pt.log2_tiles(short) == pt.log2_tiles(long)
    assert pt.lookup(ROW, short) is True
    assert pt.lookup(ROW, long) is None
    assert pt.lookup(ROW, graph(5, 32768)) is None
    assert pt.lookup(ROW, graph(512, 32768, device_cc=(10, 0))) is True
    assert pt.lookup(ROW, graph(512, 32768, device_sm_count=152)) is True
    # At the same query size the longer cache can justify the backend at a higher launch count.
    assert pt.lookup(ROW, graph(768, 4608, h_q=20)) is True
    assert pt.lookup(ROW, graph(768, 12288, h_q=20)) is None
    assert pt.lookup(ROW, graph(824, 12288, h_q=20)) is True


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
def test_window_share_feature_splits_one_class_by_window(monkeypatch):
    """``kvw``: 0 without a window or when it spans every key, one more per halving of the window at one S_kv; a ``ge`` entry on it
    leads under a class's narrow window and not under its wide one."""
    dense = dict(s_q=4096, s_kv=4096, d_qk=128, d_v=128, h_kv=64, has_paged_kv=False, causal=True)
    wide, narrow = _facts(window_left=2047, **dense), _facts(window_left=511, **dense)
    assert pt.log2_kv_over_window(_facts(**dense)) == 0 == pt.log2_kv_over_window(_facts(window_left=8191, **dense))
    assert pt.log2_kv_over_window(wide) == 1 and pt.log2_kv_over_window(narrow) == 3
    key = pt.class_key(ROW, wide)
    assert pt.class_key(ROW, narrow) == key
    _install(monkeypatch, {key: pt.Entry("ge", 2.0, "synthetic", "kvw")})
    assert pt.lookup(ROW, narrow) is True and pt.lookup(ROW, wide) is False


@pytest.mark.L0
def test_cost_proxy_is_byte_bound_for_decode_and_flop_bound_for_prefill():
    """Decode cost follows KV bytes (independent of h_q at a fixed group of KV heads); prefill follows FLOPs."""
    dec = dict(d_qk=256, d_v=256, s_q=1, h_kv=1, b=16, s_kv=32768)
    assert pt.log2_work(_facts(h_q=4, **dec)) == pytest.approx(pt.log2_work(_facts(h_q=16, **dec)), abs=0.01)
    pre = dict(d_qk=256, d_v=256, s_kv=4096, h_kv=2, b=1, h_q=32)
    assert pt.log2_work(_facts(s_q=4096, **pre)) == pytest.approx(pt.log2_work(_facts(s_q=2048, **pre)) + 1)


@pytest.mark.L0
def test_kv_tiles_counts_logical_key_tiles():
    """``kv_tiles`` counts logical key tiles, b * h_kv * ceil(S_kv / 128): unchanged by the query heads sharing a KV head, and one
    more tile per partial 128-key tile."""
    f = lambda **o: _facts(**dict(dict(has_paged_kv=False, s_q=4096, s_kv=4096, d_qk=128, d_v=128, b=1, h_q=32, h_kv=2), **o))  # noqa: E731
    assert pt.log2_kv_tiles(f()) == pytest.approx(6.0)
    assert pt.log2_kv_tiles(f(h_q=16)) == pt.log2_kv_tiles(f())
    assert pt.log2_kv_tiles(f(b=2)) == pytest.approx(7.0) and pt.log2_kv_tiles(f(h_kv=4, h_q=32)) == pytest.approx(7.0)
    assert pt.log2_kv_tiles(f(s_kv=4097)) == pytest.approx(math.log2(66))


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
        if key[8] == "gqa_swap_ab16" and key[6] != "none":
            # Window decode keys off the tile only: on it the graph keeps `gqa`, whose on-tile entry answers it.
            assert key[-1] is True and key[:8] + ("gqa", False) in pt.TABLE, key
            continue
        twin = key[:-1] + (not key[-1],)
        assert twin in pt.TABLE or twin in pt.HAND_RULE_SIDES, key


@pytest.mark.L0
@pytest.mark.parametrize("h_q, h_kv, wide", [(32, 4, False), (64, 8, False), (64, 4, True), (128, 4, True), (64, 1, False), (128, 1, False)])
def test_sm100_q1_paged_d64_wide_groups_key_apart(h_q, h_kv, wide):
    """cc 10.0 paged single-row D64 decode keys the measured groups 16 and 32 apart of the rest; wider groups were not timed."""
    key = pt.class_key(ROW, _facts(h_q=h_q, h_kv=h_kv, d_qk=64, d_v=64))
    assert (key[8] == "gqa_wide") == wide, key
    assert pt.class_key(ROW, _facts(h_q=h_q, h_kv=h_kv, d_qk=128, d_v=128))[8] != "gqa_wide"  # D128 timed groups 2-32 as one class


@pytest.mark.L0
@pytest.mark.parametrize(
    "h_q, h_kv, timed", [(16, 8, True), (32, 4, True), (64, 2, True), (40, 8, False), (80, 8, False), (6, 1, False), (64, 1, False), (128, 1, False)]
)
def test_sm100_q1_paged_d128_entry_covers_timed_groups_only(h_q, h_kv, timed):
    """The cc 10.0 paged single-row D128 GQA entries were timed at power-of-two groups 2-32; other groups key apart of them."""
    key = pt.class_key(ROW, _facts(h_q=h_q, h_kv=h_kv, d_qk=128, d_v=128))
    assert (key[8] in ("gqa", "gqa_swap_ab", "gqa_swap_ab16") and key in pt.TABLE) == timed and (key[8] == "gqa_untimed") != timed, key


@pytest.mark.L0
@pytest.mark.parametrize("h_q, h_kv, xwide", [(64, 1, True), (256, 2, True), (192, 3, True), (128, 4, False), (96, 1, False), (256, 1, False)])
def test_sm100_q1_paged_d64_xwide_groups_key_apart(h_q, h_kv, xwide):
    """cc 10.0 paged single-row padded-Q D64 decode keys the timed groups 64 and 128 apart; D128 and THD Q never take that key."""
    key = pt.class_key(ROW, _facts(h_q=h_q, h_kv=h_kv, d_qk=64, d_v=64))
    assert (key[8] == "gqa_xwide") == xwide, key
    assert pt.class_key(ROW, _facts(h_q=h_q, h_kv=h_kv, d_qk=128, d_v=128))[8] != "gqa_xwide"
    assert pt.class_key(ROW, _facts(h_q=h_q, h_kv=h_kv, d_qk=64, d_v=64, thd=True, max_total_seq_len_q=8))[8] != "gqa_xwide"


@pytest.mark.L0
@pytest.mark.parametrize("d", [64, 128])
@pytest.mark.parametrize("h_q, h_kv, timed", [(16, 8, True), (32, 1, True), (64, 1, False), (128, 2, False)])
def test_sm100_q1_paged_thd_keys_timed_groups_apart(d, h_q, h_kv, timed):
    """THD Q over a paged cache keys groups 2-32 as gqa_thd and wider groups as gqa_untimed (D128 groups 3 / 6 / 12 were timed too)."""
    key = pt.class_key(ROW, _facts(h_q=h_q, h_kv=h_kv, d_qk=d, d_v=d, thd=True, max_total_seq_len_q=8))
    assert key[8] == ("gqa_thd" if timed else "gqa_untimed"), key
    assert pt.class_key(ROW, _facts(h_q=24, h_kv=8, d_qk=128, d_v=128, thd=True, max_total_seq_len_q=8))[8] == "gqa_thd"


@pytest.mark.L0
@pytest.mark.parametrize("d", [64, 128])
@pytest.mark.parametrize("thd", [False, True])
def test_sm100_q1_paged_entry_covers_padded_q_only(d, thd):
    """The cc 10.0 paged single-row D64 / D128 GQA entries were timed on padded Q; a THD Q over the same page pool keys apart of them
    and takes the entries its own study timed."""
    f = _facts(h_q=32, h_kv=4, d_qk=d, d_v=d, thd=thd, max_total_seq_len_q=8 if thd else None)
    key = pt.class_key(ROW, f)
    padded = "gqa_swap_ab" if d == 128 else "gqa"  # D128 G 8 runs the swap-AB eight-row body
    assert key[8] == ("gqa_thd" if thd else padded) and key in pt.TABLE, key
    assert (pt.TABLE[key].study == "sm100_q1_paged_untimed_v5_20261228") == thd, key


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
def test_sm80_small_grid_decode_class_reads_the_planner():
    """A100 paged single-row bf16 GQA decode whose launch has at most eight units (B x H_kv Q tiles) keys `gqa_fill`, and the SM80
    planner leads it with two CTAs per SM over those units; larger launches, other parts, f16 and multi-row graphs keep their classes."""
    from cudnn.sdpa.fwd import heuristics

    row = "sdpa_fwd_prefill_sm80"

    def f(**over):
        base = dict(b=1, h_q=16, h_kv=2, s_q=1, s_kv=8192, d_qk=128, d_v=128, causal=True, bottom_right=True, page_size=16, padded=True)
        base.update(device_cc=(8, 0), has_paged_kv=True, device_sm_count=108)
        base.update(over)
        return _facts(**base)

    # (overrides, launch units at one Q tile per (batch, KV head))
    shapes = [(dict(), 2), (dict(b=4, h_kv=2), 8), (dict(b=8, h_kv=1, d_qk=256, d_v=256), 8), (dict(h_q=32, h_kv=8, d_qk=64, d_v=64), 8)]
    shapes += [(dict(b=16), 32), (dict(b=4, h_q=32, h_kv=4), 16)]
    for over, units in shapes:
        x = f(**over)
        assert pt.class_key(row, x)[8] == ("gqa_fill" if units <= 8 else "gqa"), over
        if units <= 8:
            # a batch may be ragged, so B > 1 never splits shallower than the planner's length model
            split, fill = heuristics.sm80_dense_split_choice(x), min(2 * 108 // units, 108)
            assert split == fill if x.b == 1 else split >= fill, over

    assert pt.class_key(row, f(device_sm_count=84, device_cc=(8, 6)))[8] == "gqa"
    assert pt.class_key(row, f(dtype=cudnn.data_type.HALF))[8] == "gqa"
    assert pt.class_key(row, f(s_q=2))[8] != "gqa_fill"  # multi-token decode keeps its own classes
    assert pt.class_key(row, f(has_paged_kv=False))[8] != "gqa_fill"
    # caches outside the range the study measured keep `gqa`, including one 32-key tile the planner leaves unsplit
    short = dict(h_q=16, h_kv=2, d_qk=256, d_v=256)
    for s_kv in (pt.SM80_SMALL_GRID_MIN_S_KV, pt.SM80_SMALL_GRID_MAX_S_KV):
        assert pt.class_key(row, f(s_kv=s_kv, **short))[8] == "gqa_fill", s_kv
    for s_kv in (32, pt.SM80_SMALL_GRID_MIN_S_KV - 1, pt.SM80_SMALL_GRID_MAX_S_KV + 1):
        assert pt.class_key(row, f(s_kv=s_kv, **short))[8] == "gqa", s_kv


@pytest.mark.L0
def test_sm120_dense_q_part_keys_only_the_classes_its_transfer_check_passed(monkeypatch):
    """On a part listed in SM120_DENSE_Q_PLAN_PART_CLASSES a dense-query plan class keys only when its (dtype, head dim, group) is
    listed; the rest keep the class the part had before (no plan suffix). Parts not listed key every plan class."""
    from types import SimpleNamespace

    from cudnn.sdpa.fwd import heuristics

    row = "sdpa_fwd_prefill_sm120"
    for sm, classes in pt.SM120_DENSE_Q_PLAN_PART_CLASSES.items():
        assert sm in pt.SM120_DENSE_Q_PLAN_SMS and classes
        for dtype, d, group in classes:
            assert dtype in ("bf16", "f16") and (d, d) in pt.SM120_DENSE_Q_PLAN_HEADS and _SM120_PLAN_GROUP.fullmatch(group), (sm, dtype, d, group)

    monkeypatch.setattr(heuristics, "planned_launch", lambda facts: SimpleNamespace(tile_m=64, pack_g=1, split_kv=1))
    monkeypatch.setattr(pt, "SM120_DENSE_Q_PLAN_PART_CLASSES", {170: frozenset({("bf16", 64, "gqa_m64")})})

    def f(**over):
        base = dict(b=1, h_q=32, h_kv=8, s_q=1024, s_kv=4096, d_qk=64, d_v=64, causal=True, bottom_right=True, page_size=64)
        base.update(device_cc=(12, 0), device_sm_count=170)
        base.update(over)
        return _facts(**base, kv_dtype=base.get("dtype", cudnn.data_type.BFLOAT16))

    assert pt._sm120_dense_q_plan(row, f()) == "m64"
    assert pt._sm120_dense_q_plan(row, f(h_kv=32)) is None  # mha_m64 is not listed
    assert pt._sm120_dense_q_plan(row, f(dtype=cudnn.data_type.HALF)) is None
    assert pt._sm120_dense_q_plan(row, f(h_kv=32, device_sm_count=188)) == "m64"
    assert pt._sm120_dense_q_plan(row, f(device_sm_count=150)) is None  # a part the studies never reached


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
        entry = pt.TRANSFER_RETAINED.get(key, entry)  # a class refit on bf16 alone lends the entry the transfer validated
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
def test_non_bshd_trails_only_off_the_bshd_layout():
    """Studies sm90_bwd_xfer_20261212 and sm8x_bwd_bhsd_xfer_20261226: a class in NON_BSHD_TRAILS trails on a graph whose tensors are not
    all BSHD-physical, and answers from its entry as before on a BSHD graph."""
    for (row, cc), classes in pt.NON_BSHD_TRAILS.items():
        seen, led = set(), False
        for key, entry in pt.TABLE.items():
            if key[0] != row or key[1] != cc or key[2] != "bf16" or key[3:9] not in classes:
                continue
            (dims, phase, layout, mask, sink, group), s = key[3:9], 2048 + (1 if key[9] else 0)
            assert phase.startswith("prefill") and layout == "dense" and mask in ("none", "causal_br", "window") and not sink, key  # built below
            f = dict(b=2, h_q=16, h_kv=16 if group == "mha" else 4, s_q=s, s_kv=s, d_qk=dims[0], d_v=dims[1], has_paged_kv=False)
            f.update(causal=mask != "none", window_left=1023 if mask == "window" else None)  # 1023: wider than any narrow-window key
            f.update(deterministic=phase.endswith("_det"), device_cc=cc, device_sm_count=132)
            assert pt.class_key(row, _facts(**f))[3:10] == key[3:10], key
            assert pt.lookup(row, _facts(**f, bshd_layout=False)) is False, key
            assert pt.lookup(row, _facts(**f)) == pt._answer(entry, _facts(**f)), key
            seen.add(key[3:9])
            led |= pt._answer(entry, _facts(**f))
        assert seen == classes and led  # every gated class has an entry, and the gate flips at least one lead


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
        entry = pt.TRANSFER_RETAINED.get(key, entry)  # a class refit on the base part alone lends the entry the transfer validated
        kept = key[:1] + key[3:9] in held
        held_seen |= {key[:1] + key[3:9]} if kept else set()
        assert (pt._class_entry(twin) is entry) == (entry.study in studies and not kept), key
        assert not kept or pt._class_entry(twin[:2] + ("f16",) + twin[3:]) is None, key  # f16 borrows through the bf16 class
        borrowed |= {entry.study} & studies
    assert borrowed == set(studies) and held_seen == set(held)


@pytest.mark.L0
def test_transfer_retained_entries_answer_the_borrowers_not_the_base_part():
    """A retained class answers its base part from the table, and its part / dtype borrowers from the entry their transfer study
    validated (a study in their transfer), never from the base part's newer entry."""
    assert pt.TRANSFER_RETAINED
    for key, kept in pt.TRANSFER_RETAINED.items():
        assert pt._class_entry(key) is pt.TABLE[key] and pt.TABLE[key] != kept, key
        for part, (base, studies) in pt.PART_TRANSFERS.items():
            if base == key[1] and kept.study in studies:
                assert pt._class_entry(key[:1] + (part,) + key[2:]) is kept, (part, key)
        for (row, dtype), (base, studies) in pt.DTYPE_TRANSFERS.items():
            twin = key[:2] + (dtype,) + key[3:]
            if row == key[0] and base == key[2] and kept.study in studies and twin not in pt.TABLE and not pt._timed_in_own_dtype(twin):
                assert pt._class_entry(twin) is kept, (dtype, key)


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
        entry = pt.TRANSFER_RETAINED.get(key, entry)
        lends = entry.study in studies and not pt._timed_in_own_dtype(twin)
        assert (pt._class_entry(twin) is entry) == lends, key
        borrowed |= {entry.study} if lends else set()
    assert borrowed == set(studies)  # every transferred study lends at least one class


@pytest.mark.L0
def test_sm90_d192x128_prefill_is_keyed_only_where_its_template_leads():
    """SM90 dense (192, 128) prefill gets a class key only from D128_LEAD_MIN_SQ query rows, where the D192/V128 template
    serves it; shorter graphs keep the hand-written rules."""
    from cudnn.sdpa.fwd.config_sm90 import D128_LEAD_MIN_SQ, d192_128_graph_decline

    row = "sdpa_fwd_prefill_sm90"
    dense = dict(h_q=16, h_kv=16, s_kv=4096, d_qk=192, d_v=128, causal=True, bottom_right=True, has_paged_kv=False, device_cc=(9, 0))
    served = _facts(**dense, s_q=D128_LEAD_MIN_SQ)
    assert d192_128_graph_decline(served) is None and pt.class_key(row, served) is not None
    assert pt.class_key(row, _facts(**dense, s_q=D128_LEAD_MIN_SQ - 1)) is None


@pytest.mark.L0
def test_square_only_backward_entry_answers_only_full_length_squares(monkeypatch):
    """A backward entry whose study timed full-length squares only does not answer a non-square or padded graph of its class:
    the row's hand rule decides those (dense D128 trails the backend)."""
    import dataclasses

    from cudnn.sdpa.bwd import heuristics as H

    spec = next(s for s in H.ENGINE_SPECS if H.policy_name(s) == "sdpa_bwd_sm100_d128")
    square = _facts(b=2, h_q=32, h_kv=8, s_q=16384, s_kv=16384, d_qk=128, d_v=128, has_paged_kv=False, is_backward=True)
    key = pt.class_key(H._placement_row(spec), square)
    _install(monkeypatch, {key: pt.Entry("always", None, H.SQUARE_ONLY_STUDIES[-1] + "synthetic")})
    short_q = dataclasses.replace(square, s_q=4096)
    assert pt.class_key(H._placement_row(spec), short_q) == key
    assert H._leads(spec, square) is True
    assert H._leads(spec, short_q) is False
    assert H._leads(spec, dataclasses.replace(square, padded=True)) is False


@pytest.mark.L0
@pytest.mark.parametrize(
    "row, cc, window_left, study",
    [
        ("sdpa_bwd_sm80", (8, 0), 1023, "sm80_det_bwd_"),
        ("sdpa_bwd_sm80", (8, 0), 255, "sm80_det_bwd_"),
        ("sdpa_bwd_sm89", (8, 9), 1023, "sm89_bwd_grad_"),
        ("sdpa_bwd_sm100_d128", (10, 0), 1023, "sm100_det_bwd_"),
        ("sdpa_bwd_sm120", (12, 0), 1023, "sm120_det_bwd_"),
        ("sdpa_bwd_sm120", (12, 1), 1023, "sm121_bwd_"),
    ],
)
def test_causal_window_only_backward_entry_answers_only_causal_windows(monkeypatch, row, cc, window_left, study):
    """A backward entry whose study timed causal windows only does not answer a left-only window of its class: the row trails the
    backend there."""
    import dataclasses

    from cudnn.sdpa.bwd import heuristics as H

    spec = next(s for s in H.ENGINE_SPECS if H._placement_row(s) == row)
    causal = _facts(b=1, h_q=32, h_kv=8, s_q=4096, s_kv=4096, d_qk=128, d_v=128, has_paged_kv=False, is_backward=True, device_cc=cc)
    causal = dataclasses.replace(causal, causal=True, window_left=window_left, deterministic=True)
    key = pt.class_key(H._placement_row(spec), causal)
    assert study in H.CAUSAL_WINDOW_ONLY_STUDIES
    _install(monkeypatch, {key: pt.Entry("always", None, study + "synthetic")})
    left_only = dataclasses.replace(causal, causal=False)
    assert key is not None and pt.class_key(H._placement_row(spec), left_only) == key
    assert H._leads(spec, causal) is True
    assert H._leads(spec, left_only) is False


@pytest.mark.L0
def test_sm120_dense_q_long_cache_keys_only_the_classes_its_study_passed(monkeypatch):
    """Past SM120_DENSE_Q_PLAN_LONG_KV a dense-query plan class keys only on a part listed in SM120_DENSE_Q_PLAN_LONG_KV_CLASSES and
    when its (dtype, head dim, group) is listed for that part; the rest keep the shape's class. Up to it every plan class keys."""
    from types import SimpleNamespace

    from cudnn.sdpa.fwd import heuristics

    row = "sdpa_fwd_prefill_sm120"
    assert pt.SM120_DENSE_Q_PLAN_KV[0] < pt.SM120_DENSE_Q_PLAN_LONG_KV < pt.SM120_DENSE_Q_PLAN_KV[1]
    for sm, classes in pt.SM120_DENSE_Q_PLAN_LONG_KV_CLASSES.items():
        assert sm in pt.SM120_DENSE_Q_PLAN_SMS and classes
        for dtype, d, group in classes:
            assert dtype in ("bf16", "f16") and (d, d) in pt.SM120_DENSE_Q_PLAN_HEADS and _SM120_PLAN_GROUP.fullmatch(group), (sm, dtype, d, group)

    monkeypatch.setattr(heuristics, "planned_launch", lambda facts: SimpleNamespace(tile_m=128, pack_g=8, split_kv=4))
    monkeypatch.setattr(pt, "SM120_DENSE_Q_PLAN_SMS", (188, 170))
    monkeypatch.setattr(pt, "SM120_DENSE_Q_PLAN_LONG_KV_CLASSES", {188: frozenset({("bf16", 64, "gqa_m128ps")})})
    long_kv = pt.SM120_DENSE_Q_PLAN_LONG_KV * 2

    def f(**over):
        base = dict(b=2, h_q=8, h_kv=1, s_q=64, s_kv=long_kv, d_qk=64, d_v=64, causal=True, bottom_right=True, page_size=64)
        base.update(device_cc=(12, 0), device_sm_count=188)
        base.update(over)
        return _facts(**base, kv_dtype=base.get("dtype", cudnn.data_type.BFLOAT16))

    assert pt._sm120_dense_q_plan(row, f()) == "m128ps"
    assert pt._sm120_dense_q_plan(row, f(h_q=8, h_kv=8)) is None  # mha_m128ps is not listed
    assert pt._sm120_dense_q_plan(row, f(dtype=cudnn.data_type.HALF)) is None
    assert pt._sm120_dense_q_plan(row, f(d_qk=128, d_v=128)) is None
    assert pt._sm120_dense_q_plan(row, f(h_q=8, h_kv=8, s_kv=pt.SM120_DENSE_Q_PLAN_LONG_KV)) == "m128ps"
    assert pt._sm120_dense_q_plan(row, f(s_kv=pt.SM120_DENSE_Q_PLAN_KV[1] + 64)) is None  # past the timed range
    assert pt._sm120_dense_q_plan(row, f(device_sm_count=170)) is None  # a part whose long caches no study timed
    assert pt._sm120_dense_q_plan(row, f(device_sm_count=170, s_kv=pt.SM120_DENSE_Q_PLAN_LONG_KV)) == "m128ps"


def _transfer_drift():
    from pathlib import Path
    import importlib.util

    path = Path(__file__).resolve().parents[4] / "benchmark" / "placement_gen" / "transfer_drift.py"
    spec = importlib.util.spec_from_file_location("placement_gen_transfer_drift", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.L0
def test_every_lent_study_still_lends_a_class_to_its_borrower():
    """A study a part or dtype transfer lists answers at least one borrower class: a listed study whose entries were all replaced is a
    transfer that silently lends nothing."""
    borrowed = _transfer_drift().borrowed(pt)
    for part, (_, studies) in pt.PART_TRANSFERS.items():
        assert set(studies) <= {e.study for k, e in borrowed.items() if k[1] == part}, part
    for (row, dtype), (_, studies) in pt.DTYPE_TRANSFERS.items():
        assert set(studies) <= {e.study for k, e in borrowed.items() if (k[0], k[2]) == (row, dtype)}, (row, dtype)


@pytest.mark.L0
@pytest.mark.parametrize("retain", [False, True], ids=["replaced", "retained"])
def test_replacing_a_lent_entry_drops_its_borrowers_unless_retained(monkeypatch, retain):
    """Transfers lend by study id: a base-part refit under a new study drops every borrower of the replaced entry to the default unless
    the replaced entry moves to TRANSFER_RETAINED. ``transfer_drift.py <base-ref>`` reports such drops between two tables. Every lent
    base entry is replaced at once, so the check does not depend on which borrower comes first."""
    td = _transfer_drift()
    before = td.borrowed(pt)
    kept = set(pt.TRANSFER_RETAINED.values())
    lent = {k: e for k, e in pt.TABLE.items() if k not in pt.TRANSFER_RETAINED}
    monkeypatch.setattr(pt, "TABLE", {k: pt.Entry("always", None, "synthetic_refit") for k in pt.TABLE})
    if retain:
        monkeypatch.setattr(pt, "TRANSFER_RETAINED", {**lent, **pt.TRANSFER_RETAINED})
    after = td.borrowed(pt)
    changed = {k for k, _, _ in td.drift(before, after)}
    if retain:
        assert before and not changed
    else:  # only retained entries still lend, and drift names every borrower that lost its entry
        assert set(after.values()) <= kept and changed == set(before) - set(after) and changed


@pytest.mark.L0
def test_verify_fallback_classes_follow_class_key():
    """``verify_fallback_classes`` names the prefill class ``class_key(verify=False)`` gives every spec-decode verify graph, and a graph
    that never keys ``verify`` (MHA, Rubin THD Q, MTP depth) has no verify class to map."""
    rows = {
        "sdpa_fwd_prefill_sm80": dict(device_cc=(8, 0), device_sm_count=108),
        "sdpa_fwd_prefill_sm90": dict(device_cc=(9, 0), device_sm_count=132),
        "sdpa_fwd_prefill_sm107": dict(device_cc=(10, 7), device_sm_count=160),
    }
    shapes = [
        dict(d_qk=128, d_v=128, has_paged_kv=False, causal=True, bottom_right=True, s_kv=131072, b=1, h_q=32, h_kv=4),
        dict(d_qk=128, d_v=128, has_paged_kv=False, causal=True, bottom_right=True, s_kv=2048, b=16, h_q=32, h_kv=8),
        dict(d_qk=64, d_v=64, has_paged_kv=False, causal=True, bottom_right=True, s_kv=8193, b=64, h_q=32, h_kv=4),
        dict(d_qk=128, d_v=128, has_paged_kv=True, page_size=64, causal=True, bottom_right=True, s_kv=8192, b=8, h_q=48, h_kv=8),
        dict(d_qk=192, d_v=128, has_paged_kv=False, s_kv=8192, b=8, h_q=32, h_kv=4),
        dict(d_qk=256, d_v=256, has_paged_kv=True, page_size=64, s_kv=4096, b=4, h_q=24, h_kv=4),
        dict(d_qk=128, d_v=128, has_paged_kv=False, s_kv=4096, b=4, h_q=32, h_kv=4, shape_overrides=True),
        dict(d_qk=128, d_v=128, has_paged_kv=False, thd=True, s_kv=4096, b=4, h_q=32, h_kv=4),
        dict(d_qk=128, d_v=128, has_paged_kv=False, s_kv=4096, b=4, h_q=8, h_kv=8),
    ]
    seen = set()
    for row, part in rows.items():
        for shape in shapes:
            for s_q in (3, 8, 16):
                facts = _facts(**{**shape, **part, "s_q": s_q})
                verify = pt.class_key(row, facts)
                if verify is None or verify[4] != "verify":
                    continue
                assert not verify[8].startswith("mha"), (row, shape, s_q)
                prefill = pt.class_key(row, facts, verify=False)
                assert (prefill in pt.verify_fallback_classes(verify)) if prefill is not None else not pt.verify_fallback_classes(verify), (row, shape, s_q)
                seen.add((row, verify[8], None if prefill is None else prefill[8], None if prefill is None else prefill[4]))
    assert ("sdpa_fwd_prefill_sm107", "gqa_partial", "gqa", "prefill") in seen
    assert ("sdpa_fwd_prefill_sm80", "gqa", "gqa_split", "prefill") in seen
    assert any(phase == "prefill_short_q" for *_, phase in seen)
    assert ("sdpa_fwd_prefill_sm90", "gqa", None, None) in seen  # dense d192 x 128: no prefill class at the verify depth


@pytest.mark.L0
def test_verify_fallback_classes_of_keys_no_graph_has():
    """Verify classes no graph keys map to no prefill class, so the transfer tooling tracks no phantom borrower for them."""
    base = ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (128, 128), "verify", "dense", "causal_br", False, "gqa", False)
    assert {k[8] for k in pt.verify_fallback_classes(base)} == {"gqa", "gqa_split"}
    for over in ({8: "mha"}, {8: "gqa_split"}, {8: "gqa_partial"}, {0: "sdpa_fwd_prefill_sm100", 1: (10, 0)}, {0: "sdpa_bwd_sm80"}, {4: "prefill"}):
        assert pt.verify_fallback_classes(tuple(over.get(i, v) for i, v in enumerate(base))) == (), over
    rubin_thd = ("sdpa_fwd_prefill_sm107", (10, 7), "f16", (128, 128), "verify", "thd", "causal_br", False, "gqa", False)
    assert pt.verify_fallback_classes(rubin_thd) == ()
    hopper_d192 = ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (192, 128), "verify", "dense", "none", False, "gqa", False)
    assert pt.verify_fallback_classes(hopper_d192) == ()


@pytest.mark.L0
def test_transfer_drift_tracks_verify_borrowers_that_fall_back_to_prefill(monkeypatch):
    """A verify graph with no entry of its own answers from its prefill class at the verify phase, so a transfer lends to it through
    that class: replacing every lent entry must drop those borrowers too. The borrower is keyed by the prefill class
    ``verify_fallback_classes`` maps it to, which can differ from its verify class in more than the phase (Rubin's partial pack)."""
    td = _transfer_drift()
    fallback = {k for k in td.borrowed(pt) if len(k) == 11}
    assert all(k[4] == "verify" and k[10] in pt.verify_fallback_classes(k[:10]) for k in fallback)
    assert any(k[0] == "sdpa_fwd_prefill_sm107" and k[8] == "gqa_partial" and k[10][4:9:4] == ("prefill", "gqa") for k in fallback)
    monkeypatch.setattr(pt, "TABLE", {k: pt.Entry("always", None, "synthetic_refit") for k in pt.TABLE})
    monkeypatch.setattr(pt, "TRANSFER_RETAINED", {})
    assert not fallback & set(td.borrowed(pt))


@pytest.mark.L0
@pytest.mark.parametrize(
    "key", sorted(pt.TRANSFER_RETAINED, key=str), ids=lambda k: f"{k[0].rsplit('_', 1)[1]}-{k[3][0]}-{k[4]}-{k[5]}-{k[8]}-{'off' if k[9] else 'on'}"
)
def test_each_retained_entry_answers_its_borrowers(monkeypatch, key):
    """A TRANSFER_RETAINED entry is the one its part / dtype borrowers resolve to, and dropping it takes their answer away."""
    td = _transfer_drift()
    entry = pt.TRANSFER_RETAINED[key]
    served = {k for k, e in td.borrowed(pt).items() if e is entry}
    assert served, key
    monkeypatch.setattr(pt, "TRANSFER_RETAINED", {k: e for k, e in pt.TRANSFER_RETAINED.items() if k != key})
    after = td.borrowed(pt)
    assert all(after.get(k) is not entry for k in served), key


@pytest.mark.L0
@pytest.mark.parametrize("refit", ["graduated", "replaced"])
def test_transfer_drift_counts_a_borrower_lost_only_when_it_resolves_to_no_entry(monkeypatch, refit):
    """``transfer_drift.py --lost-only`` (the ``placement-transfer-drift`` pre-commit hook) fails on lost borrowers only. A borrower
    that gains its own TABLE entry leaves ``borrowed`` and so reads as changed, but it still resolves and is not lost; a borrower
    whose lent entry is replaced under a study its transfer never timed is lost."""
    td = _transfer_drift()
    before = td.borrowed(pt)
    if refit == "graduated":  # a verify-fallback borrower graduates through its own verify class
        monkeypatch.setattr(pt, "TABLE", {**pt.TABLE, **{k[:10]: e for k, e in before.items()}})
    else:
        monkeypatch.setattr(pt, "TABLE", {k: pt.Entry("always", None, "synthetic_refit") for k in pt.TABLE})
        monkeypatch.setattr(pt, "TRANSFER_RETAINED", {})
    changed = td.drift(before, td.borrowed(pt))
    assert changed
    if refit == "graduated":
        assert any(len(k) == 11 for k in before)  # the verify-fallback form is exercised
        assert {k for k, _, _ in changed} == set(before) and not td.lost(changed, pt)
    else:
        assert td.lost(changed, pt) == changed


@pytest.mark.L0
def test_window_decode_swap_ab_class_answers_both_dtypes_and_only_swap_ab_graphs():
    decode = dict(b=16, h_q=32, h_kv=8, d_qk=128, d_v=128, s_kv=4096, window_left=511, causal=True, bottom_right=True, page_size=16)
    bf16, f16 = _facts(**decode), _facts(dtype=cudnn.data_type.HALF, **decode)
    key = pt.class_key(ROW, bf16)
    assert key[8] == "gqa_swap_ab" and pt.class_key(ROW, f16)[8] == "gqa_swap_ab"
    assert pt.matched_entry(ROW, bf16) is pt.TABLE[key] and pt.matched_entry(ROW, f16) is pt.TABLE[key]
    # A THD Q never runs the swap-AB tile, so it keeps the single-Q family's key.
    thd = _facts(**{**decode, "b": 4, "thd": True, "max_total_seq_len_q": 4})
    assert pt.class_key(ROW, thd)[8] != "gqa_swap_ab"


@pytest.mark.L0
def test_window_decode_g16_keys_its_sixteen_row_swap_ab_body_off_the_kv_tile_only():
    """G = 16 runs the swap-AB tile's sixteen-row body: off the 128-key tile it keys its own class (both dtypes); on the tile, and at
    the neighbouring groups, the single-Q class keeps it."""
    decode = dict(b=96, h_q=176, h_kv=11, d_qk=128, d_v=128, s_kv=32832, window_left=199, causal=True, bottom_right=True, page_size=16)
    bf16, f16 = _facts(**decode), _facts(dtype=cudnn.data_type.HALF, **decode)
    key = pt.class_key(ROW, bf16)
    assert key[8:] == ("gqa_swap_ab16", True) and pt.class_key(ROW, f16)[8:] == ("gqa_swap_ab16", True)
    assert pt.matched_entry(ROW, bf16) is pt.TABLE[key] and pt.matched_entry(ROW, f16) is pt.TABLE[key]
    assert pt.class_key(ROW, _facts(**{**decode, "s_kv": 32768}))[8:] == ("gqa", False)
    for h_q in (165, 187):  # G = 15 and 17 run the single-Q tile
        assert pt.class_key(ROW, _facts(**{**decode, "h_q": h_q}))[8] == "gqa"


@pytest.mark.L0
@pytest.mark.parametrize("h_q, h_kv, group", [(16, 8, "gqa_swap_ab"), (32, 4, "gqa_swap_ab"), (64, 8, "gqa_swap_ab"), (64, 4, "gqa_swap_ab16"), (64, 2, "gqa")])
@pytest.mark.parametrize("s_kv", [8192, 8191])
def test_sm100_q1_paged_d128_keys_its_swap_ab_body(h_q, h_kv, group, s_kv):
    """Unwindowed padded single-row D128 decode keys by the tile body it runs: the swap-AB eight-row body (G 2-8), its sixteen-row body
    (G 16), the single-Q tile (G 32), on and off the KV tile, both dtypes on one entry. A THD Q keeps `gqa_thd`."""
    shape = dict(b=64, h_q=h_q, h_kv=h_kv, d_qk=128, d_v=128, s_kv=s_kv)
    bf16, f16 = _facts(**shape), _facts(dtype=cudnn.data_type.HALF, **shape)
    key = pt.class_key(ROW, bf16)
    assert key[6] == "none" and key[8:] == (group, s_kv % 128 != 0) and key in pt.TABLE, key
    assert pt.class_key(ROW, f16)[8:] == key[8:] and pt.matched_entry(ROW, f16) is pt.matched_entry(ROW, bf16) is pt.TABLE[key]
    assert pt.class_key(ROW, _facts(thd=True, max_total_seq_len_q=64, **shape))[8] == "gqa_thd"
