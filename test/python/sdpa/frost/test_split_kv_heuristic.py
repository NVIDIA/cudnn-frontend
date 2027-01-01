# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for the KV-split chooser: properties it guarantees whatever the timings, and its contracts with the lowerings.

Pure arithmetic over (tile count, KV length, SM count) and the planner's own proposals -- no GPU, no kernel build. Which split
is fastest for a shape is a measurement, not asserted here: the near-best placement fixture prices recorded plans. The B200
numbers below come from the d128 geometry: a cga2 cluster covers TILES_Q * TILE_M * CTA_MMA = 512 Q rows on 2 CTAs, and
TILE_N = 128 sets the KV tile.
"""

import sdpa_binding_reference as binding_reference

import pytest

from cudnn.sdpa.fwd.engines import Capabilities, SdpaFwdKnobs, mismatch
from frost_test_utils import requires_dsl
from cudnn.sdpa.fwd.heuristics import _SERIAL_COMBINE_MIN_SQ, _SPLIT_KV_MIN_TILES, choose_decode_tile_split_kv, choose_split_kv, split_kv_candidates

# Pure arithmetic — no device, no kernel build — so every case is L0.
pytestmark = pytest.mark.L0

B200_SMS = 148


def _d128_cga2(s_q, s_kv, heads, batch, sm_count=B200_SMS, **kw):
    """choose_split_kv for the d128 cga2 geometry.

    ``combine_rows`` is the combine kernel's grid (S_q, H, B) — derived here so
    every case exercises the real two-kernel model rather than a configuration
    production never builds."""
    kw.setdefault("combine_rows", s_q * heads * batch)
    return choose_split_kv(
        q_tiles=-(-s_q // 512),
        heads_q=heads,
        batch=batch,
        kv_tiles=-(-s_kv // 128),
        sm_count=sm_count,
        ctas_per_tile=2,
        **kw,
    )


def _ladder(sm_count=B200_SMS, kv_tiles=1 << 20):
    return split_kv_candidates(sm_count=sm_count, kv_tiles=kv_tiles)


# --- the case the feature exists for --------------------------------------


@pytest.mark.host_only(100)
def test_more_heads_need_less_split():
    """Heads are already parallelism: the more there are, the less splitting."""
    few = _d128_cga2(128, 32768, 4, 1)
    many = _d128_cga2(128, 32768, 64, 1)
    assert few >= many


@pytest.mark.host_only(100)
def test_bigger_batch_needs_less_split():
    assert _d128_cga2(128, 32768, 8, 1) >= _d128_cga2(128, 32768, 8, 8)


@pytest.mark.host_only(100)
def test_smaller_chip_needs_less_split():
    """The same shape on a smaller part needs fewer splits to fill it."""
    big = _d128_cga2(128, 32768, 16, 1, sm_count=148)
    small = _d128_cga2(128, 32768, 16, 1, sm_count=48)
    assert small <= big


# --- cases that must NOT split --------------------------------------------


@pytest.mark.host_only(100)
def test_chip_already_full_does_not_split():
    """Long prefill: 4096 Q rows x 16 heads is 8 * 16 * 2 = 256 CTAs > 148."""
    assert _d128_cga2(4096, 2048, 16, 1) == 1


@pytest.mark.host_only(100)
def test_exactly_full_does_not_split():
    """base_ctas == sm_count is 'filled' — no reduction for zero gain."""
    assert choose_split_kv(q_tiles=1, heads_q=B200_SMS, batch=1, kv_tiles=256, sm_count=B200_SMS, combine_rows=128 * B200_SMS) == 1


@pytest.mark.host_only(100)
def test_single_kv_tile_cannot_split():
    assert _d128_cga2(128, 128, 1, 1) == 1


@pytest.mark.host_only(100)
def test_short_kv_does_not_over_split():
    """Splits below _SPLIT_KV_MIN_TILES KV tiles are prologue-dominated."""
    kv_tiles = 4
    split = choose_split_kv(q_tiles=1, heads_q=1, batch=1, kv_tiles=kv_tiles, sm_count=B200_SMS, combine_rows=128)
    assert split <= kv_tiles // _SPLIT_KV_MIN_TILES


@pytest.mark.host_only(100)
def test_degenerate_inputs_do_not_split():
    for kw in (
        {"q_tiles": 0},
        {"heads_q": 0},
        {"batch": 0},
        {"kv_tiles": 0},
        {"sm_count": 0},
        {"sm_count": -1},
    ):
        args = {"q_tiles": 1, "heads_q": 1, "batch": 1, "kv_tiles": 256, "sm_count": B200_SMS, "combine_rows": 128}
        args.update(kw)
        assert choose_split_kv(**args) == 1, f"{kw} must fall back to no split"


# --- invariants over a sweep ----------------------------------------------


@pytest.mark.host_only(100)
@pytest.mark.parametrize("s_kv", [1024, 4096, 16384, 32768, 131072])
@pytest.mark.parametrize("heads", [1, 2, 8, 16, 64])
def test_invariants(s_kv, heads):
    kv_tiles = -(-s_kv // 128)
    split = _d128_cga2(128, s_kv, heads, 1)
    assert 1 <= split <= max(_ladder(kv_tiles=kv_tiles))
    assert split <= kv_tiles, "more splits than KV tiles would leave empty splits"
    if split > 1:
        assert -(-kv_tiles // split) >= _SPLIT_KV_MIN_TILES


@pytest.mark.host_only(100)
def test_longer_kv_never_needs_fewer_splits():
    """Monotone in KV length: a longer loop is never served by less splitting."""
    prev = 0
    for s_kv in (256, 512, 1024, 2048, 4096, 8192, 16384, 32768):
        split = _d128_cga2(128, s_kv, 16, 1)
        assert split >= prev, f"S_kv={s_kv} chose {split} after {prev}"
        prev = split


@pytest.mark.host_only(100)
@pytest.mark.parametrize("heads", [1, 2, 3, 5, 8, 11, 16, 32, 64])
@pytest.mark.parametrize("s_kv", [4096, 65536, 131072])
def test_choice_is_always_a_power_of_two(heads, s_kv):
    """split_kv is a compile-cache key, so the search is a power-of-two ladder."""
    split = _d128_cga2(512, s_kv, heads, 1)
    assert split & (split - 1) == 0, f"{split} is not a power of two"
    assert split in _ladder(kv_tiles=-(-s_kv // 128))


@pytest.mark.host_only(100)
def test_may_exceed_the_sm_count_to_smooth_a_tail():
    """Over-subscribing the SMs is allowed, and sometimes required: 160 CTAs on
    148 SMs already wastes most of a second wave, and splitting finer shrinks
    that tail rather than adding a wave."""
    split = choose_split_kv(q_tiles=1, heads_q=80, batch=1, kv_tiles=512, sm_count=148, ctas_per_tile=2, combine_rows=512 * 80)
    assert split > 1
    assert 160 * split > 148, "this shape is exactly the case that wants over-subscription"


@pytest.mark.host_only(100)
def test_exactly_balanced_launch_never_splits():
    """base_ctas = k * sm_count has no tail to recover, so every split is pure
    overhead. Provable rather than fitted."""
    for sm_count in (16, 48, 108, 148, 256):
        for k in (1, 2, 3, 4):
            for kv_tiles in (16, 64, 256, 512, 1024):
                split = choose_split_kv(
                    q_tiles=1, heads_q=k * sm_count, batch=1, kv_tiles=kv_tiles, sm_count=sm_count, ctas_per_tile=1, combine_rows=128 * k * sm_count
                )
                assert split == 1, f"base={k * sm_count} == {k}x{sm_count} SMs: nothing to smooth, got {split}"


# The Q extent the fit below is pinned at: one full cga2 cluster tile
# (TILES_Q*TILE_M*CTA_MMA = 512 rows), so q_tiles == 1 and the combine grid is
# 512 * heads rows.
_FIT_S_Q = 512

# (base_ctas, chosen split) pinned against a per-split sweep on B300 (148 SMs,
# d128, 512 KV tiles, S_q=512, bf16, mask-free). A change that moves any of
# these is a policy change and needs its own measurement.
#
# Re-swept end-to-end (split kernel + combine) once SM100 splits started writing
# fp32 partials, which changed BOTH kernels: the epilogue stopped staging O
# through SMEM and TMA, and the combine reads wider partials. The measured
# optimum moved at 88 (1 -> 4), 150 (2 -> 4) and 160 (2 -> 4), so these entries
# and _SPLIT_KV_COMBINE_COST were refitted together.
#
# The model now matches the measured optimum on 11 of 12; mean regret 1.0001,
# worst 1.0007. The one miss is base=100, where split 1 and split 4 measure
# 0.6701 vs 0.6706 ms -- a 0.07% tie the ranking cannot meaningfully resolve.
# Regret, not exact agreement, is the bar.


@pytest.mark.host_only(100)
def test_response_is_not_monotone_in_occupancy():
    """At 88 and 100 CTAs split 2 loses while 4 and 8 win, because 2 lands just
    over a wave boundary and 4 does not. The chooser must search, not
    interpolate."""
    assert choose_split_kv(q_tiles=1, heads_q=44, batch=1, kv_tiles=512, sm_count=148, ctas_per_tile=2, combine_rows=_FIT_S_Q * 44) != 2
    assert choose_split_kv(q_tiles=1, heads_q=50, batch=1, kv_tiles=512, sm_count=148, ctas_per_tile=2, combine_rows=_FIT_S_Q * 50) != 2


@pytest.mark.host_only(100)
def test_candidates_bound_the_choice():
    """The chooser never returns a split outside the list it was given."""
    for cand in ([1], [1, 2], [1, 2, 4], [1, 2, 4, 8, 16]):
        got = _d128_cga2(128, 1 << 20, 1, 1, candidates=cand)
        assert got in cand


# --- the knob plumbing ------------------------------------------------------


@pytest.mark.host_only(100)
@pytest.mark.parametrize("requested", [2, 4, 8, 16])
def test_split_request_outside_the_domain_makes_the_engine_ineligible(requested):
    """The default row serves only split_kv=1 ("off"): a split request on a row
    whose lowering has no split path is honored-or-ineligible, never silently
    dropped."""
    caps = Capabilities(sm_lo=100, sm_hi=100, phase="prefill", d_shapes=frozenset({(128, 128)}))
    assert caps.split_kv_supported is False
    why = mismatch(caps, _facts(), SdpaFwdKnobs(split_kv=requested))
    assert why is not None and "split_kv" in why


@pytest.mark.host_only(100)
def test_no_split_and_explicit_one_leave_the_engine_eligible():
    """No preference passes; so does an EXPLICIT split_kv=1 — "do not split"
    is a real point on the axis, not an ignored request."""
    caps = Capabilities(sm_lo=100, sm_hi=100, phase="prefill", d_shapes=frozenset({(128, 128)}))
    for knobs in (SdpaFwdKnobs(split_kv=None), SdpaFwdKnobs(split_kv=1)):
        why = mismatch(caps, _facts(), knobs) or ""
        assert "split_kv" not in why


def _facts():
    from cudnn.sdpa import graph_analyzer as ga

    return ga.SdpaGraphFacts()


@pytest.mark.host_only(100)
def test_split_declines_when_the_kv_tail_needs_synthesized_padding():
    """A ragged S_kv on a skv_tail_via_padding row is served through the
    kernel's KV-tail mask (kv_tail_mask, #1425). Outside the qualified
    native architectures this remains declined before plan build."""
    from cudnn.sdpa import graph_analyzer as ga

    caps = Capabilities(
        sm_lo=100,
        sm_hi=100,
        phase="prefill",
        d_shapes=frozenset({(128, 128)}),
        skv_tail_via_padding=True,
        split_kv_supported=True,
    )
    ragged = ga.SdpaGraphFacts(s_q=128, s_kv=1000)  # 1000 % 128 != 0, mask-free
    why = mismatch(caps, ragged, SdpaFwdKnobs(split_kv=2))
    assert why is not None and "split_kv" in why
    # A causal band that provably masks the tail needs no synthesized padding,
    # so the same request passes the split gate (later gates may still apply).
    covered = ga.SdpaGraphFacts(s_q=128, s_kv=1000, causal=True)
    why = mismatch(caps, covered, SdpaFwdKnobs(split_kv=2)) or ""
    assert "split_kv" not in why


@pytest.mark.host_only(100)
@pytest.mark.parametrize("device_cc", [(10, 0), (10, 3), (10, 7)])
@pytest.mark.parametrize("fp8", [False, True])
def test_explicit_scalar_tail_split_admission(device_cc, fp8):
    """Tail admission follows the native lowerings, without pinning a heuristic winner."""
    from dataclasses import replace
    from cudnn.sdpa import graph_analyzer as ga

    caps = Capabilities(
        sm_lo=100,
        sm_hi=107,
        phase="prefill",
        d_shapes=frozenset({(128, 128)}),
        skv_tail_via_padding=True,
        split_kv_supported=True,
    )
    facts = ga.SdpaGraphFacts(s_q=64, s_kv=257, d_qk=128, d_v=128, device_cc=device_cc, is_fp8=fp8)
    knobs = SdpaFwdKnobs(split_kv=4)
    assert "split_kv" not in (mismatch(caps, facts, knobs) or "")
    for other in (
        replace(facts, device_cc=(10, 8)),
        *([replace(facts, d_qk=112)] if fp8 else []),
        replace(facts, d_qk=576),
        replace(facts, is_fp8=False, is_mxfp8=True),
    ):
        assert "split_kv" in (mismatch(caps, other, knobs) or "")


@pytest.mark.host_only(100)
def test_split_kv_tail_rule_exempts_paged_but_not_dense_padded():
    """The synthesized-padding exclusion is about the DENSE mask-free path. A
    paged graph is padded by construction (per-batch KV lengths are mandatory
    and bound the walk on device), so a declared ``paged_attention_max_seq_len_kv``
    that is not a 128-multiple — FlashInfer passes its true max, e.g. 4000 —
    must not block the split. The neighbouring dense cases keep their verdicts:
    a dense padded graph still declines the split (its padded path yields no
    per-split partials), and scalar-tail splitting still needs a qualified
    native dimension and architecture."""
    from cudnn.sdpa import graph_analyzer as ga

    caps = Capabilities(
        sm_lo=100,
        sm_hi=100,
        phase="prefill",
        d_shapes=frozenset({(128, 128)}),
        skv_tail_via_padding=True,
        split_kv_supported=True,
        paged_kv=True,
        padded=True,
    )
    paged = ga.SdpaGraphFacts(s_q=1, s_kv=4000, padded=True, has_paged_kv=True, page_size=16)
    why = mismatch(caps, paged, SdpaFwdKnobs(split_kv=2)) or ""
    assert "split_kv" not in why, why
    # Unchanged: a dense padded graph never splits, whatever its S_kv.
    for s_kv in (4000, 4096):
        dense_padded = ga.SdpaGraphFacts(s_q=1, s_kv=s_kv, padded=True)
        why = mismatch(caps, dense_padded, SdpaFwdKnobs(split_kv=2))
        assert why is not None and "split_kv" in why, (s_kv, why)
    # Unchanged: a dense mask-free ragged S_kv rides the synthesized padding.
    dense_ragged = ga.SdpaGraphFacts(s_q=1, s_kv=4000)
    why = mismatch(caps, dense_ragged, SdpaFwdKnobs(split_kv=2))
    assert why is not None and "split_kv" in why, why


def _bi_plans(**kw):
    """The BATCH_INVARIANT note's plans for an SM100 dense-Q paged decode step, as (engine name, knobs)."""
    from cudnn import data_type
    from cudnn.engines.manifest import MANIFEST
    from cudnn.sdpa import graph_analyzer as ga
    from cudnn.sdpa.fwd.heuristics import recommend

    family = next(f for f in MANIFEST if f.name == "frost_sdpa_fwd")
    offered = {name: family.engine_id + slot.slot for name, slot in family.slots.items()}
    names = {engine_id: name for name, engine_id in offered.items()}
    facts = dict(s_q=1, s_kv=9600, h_kv=4, dtype=data_type.BFLOAT16, kv_dtype=data_type.BFLOAT16, causal=True, bottom_right=True)
    facts.update(has_paged_kv=True, page_size=128)
    facts.update(padded=True, wants_stats=True, batch_invariant=True, device_sm_count=B200_SMS)
    facts.update(kw)
    return [(names[p.engine_id], p.knobs) for p in recommend("A", ga.SdpaGraphFacts(**facts), offered)]


@pytest.mark.host_only(100)
@pytest.mark.parametrize("device_cc", [(10, 0), (10, 3)])
@pytest.mark.parametrize("d", [64, 128])
def test_bi_short_unit_split_leads_only_while_grid_rows_per_chunk_fit(device_cc, d):
    """An SM100 / SM103 BI grid of short units (at most 128 query rows each) on at most half the SMs leads its split only
    while the grid's live query rows per KV chunk stay within BI_SPLIT_ROWS_PER_CHUNK; one row more and it leads fused."""
    from cudnn.sdpa.fwd.heuristics import BI_SPLIT_ROWS_PER_CHUNK

    b, h, s_kv = 4, 8, 2048
    shape = dict(device_cc=device_cc, b=b, h_q=h, h_kv=h, d_qk=d, d_v=d, page_size=64, s_kv=s_kv)
    chunks = next(k.split_kv for _, k in _bi_plans(**shape, s_q=1) if (k.split_kv or 1) > 1)
    s_q = BI_SPLIT_ROWS_PER_CHUNK * chunks // (b * h)
    assert 1 <= s_q < 128
    fits = _bi_plans(**shape, s_q=s_q)
    over = _bi_plans(**shape, s_q=s_q + 1)
    assert (fits[0][1].split_kv or 1) == chunks, fits[:2]
    assert (over[0][1].split_kv or 1) == 1 and any((k.split_kv or 1) > 1 for _, k in over), over[:3]


@pytest.mark.host_only(100)
@pytest.mark.parametrize("device_cc", [(10, 0), (10, 3)])
@pytest.mark.parametrize("s_kv", [8192, 32768])
def test_bi_multi_wave_split_leads_only_while_unit_rows_fit(device_cc, s_kv):
    """On an SM100 / SM103 BI grid of more than a quarter of the SMs, the split leads only while a packed unit holds at
    most max(BI_SPLIT_WAVE_ROWS, chunks) query rows (there the swap-AB placement leads it over a GQA group up to
    BI_SWAP_SPLIT_ROWS rows); one query more and the fused plan leads, with the split still offered."""
    from cudnn.sdpa.fwd.heuristics import BI_SPLIT_WAVE_ROWS, BI_SPLIT_WAVE_UNITS_DIV, BI_SWAP_SPLIT_ROWS

    b, h_q, h_kv = 8, 32, 8
    g = h_q // h_kv
    assert BI_SPLIT_WAVE_UNITS_DIV * b * h_kv > B200_SMS
    shape = dict(device_cc=device_cc, b=b, h_q=h_q, h_kv=h_kv, d_qk=128, d_v=128, page_size=64, s_kv=s_kv)
    chunks = next(k.split_kv for _, k in _bi_plans(**shape, s_q=1) if (k.split_kv or 1) > 1)
    s_q = max(BI_SPLIT_WAVE_ROWS, chunks) // g
    fits = _bi_plans(**shape, s_q=s_q)
    over = _bi_plans(**shape, s_q=s_q + 1)
    assert (fits[0][1].split_kv or 1) == chunks, fits[:2]
    assert (fits[0][0] == "sdpa_fwd_sm100_bi_swap") == (s_q * g <= BI_SWAP_SPLIT_ROWS), fits[:2]
    assert (over[0][1].split_kv or 1) == 1 and any((k.split_kv or 1) > 1 for _, k in over), over[:3]


@pytest.mark.host_only(100)
@pytest.mark.parametrize("device_cc", [(10, 0), (10, 3)])
def test_bi_split_swap_ab_leads_gqa_up_to_swap_split_rows(device_cc):
    """A split SM100 / SM103 BI decode over a GQA group leads with the swap-AB placement while the group's packed query
    rows stay within BI_SWAP_SPLIT_ROWS; one query more and the single-Q body leads the split."""
    from cudnn.sdpa.fwd.heuristics import BI_SWAP_SPLIT_ROWS

    g = 4
    shape = dict(device_cc=device_cc, b=4, h_q=8 * g, h_kv=8, d_qk=128, d_v=128, page_size=64, s_kv=8192)
    s_q = BI_SWAP_SPLIT_ROWS // g
    assert s_q * g > 8
    fits = _bi_plans(**shape, s_q=s_q)
    over = _bi_plans(**shape, s_q=s_q + 1)
    assert fits[0][0] == "sdpa_fwd_sm100_bi_swap" and fits[0][1].kv_chunk_split, fits[:2]
    assert over[0][0] == "sdpa_fwd_sm100_bi" and over[0][1].kv_chunk_split, over[:2]


@pytest.mark.host_only(100)
@pytest.mark.parametrize("device_cc", [(10, 0), (10, 3), (10, 7)])
def test_bi_ragged_thd_gqa_prefill_leads_packed(device_cc):
    """A ragged-K/V THD GQA prefill on the SM100 / SM103 decode-optimized BI class leads with the single-Q PackGQA plan, ahead of
    the 2-Q plans, and keeps the unpacked one; the prefill-optimized class keeps the 2-Q lead; the Rubin class, which runs the
    body unmeasured on that form, offers the unpacked plans only."""
    shape = dict(device_cc=device_cc, b=8, h_q=32, h_kv=8, d_qk=128, d_v=128, s_q=4096, s_kv=4096, thd=True, has_paged_kv=False, page_size=0, padded=False)
    plans = _bi_plans(**shape)
    bi = [k for name, k in plans if name.endswith("_bi")]
    assert bi, plans[:2]
    if device_cc == (10, 7):
        assert not any(k.pack_gqa for k in bi), bi
        return
    assert plans[0][0] == "sdpa_fwd_sm100_bi" and plans[0][1].pack_gqa, plans[:2]
    assert any(not k.pack_gqa for k in bi), bi
    prefill = _bi_plans(**shape, bi_class="prefill_optimized")
    assert prefill[0][0] == "sdpa_fwd_sm100_bi_multi_q", prefill[:2]


@pytest.mark.host_only(100)
@pytest.mark.parametrize("device_cc", [(10, 0), (10, 3)])
def test_bi_short_gqa_query_leads_unpacked_while_unpacked_grid_fits(device_cc):
    """An SM100 / SM103 BI GQA query shorter than the tile leads unpacked while the unpacked grid (query heads x chunks)
    fits the SMs; at twice the batch it no longer fits and the packed plan leads."""
    shape = dict(device_cc=device_cc, h_q=32, h_kv=8, d_qk=128, d_v=128, page_size=64, s_kv=2048, s_q=32)
    small = _bi_plans(**shape, b=1)
    large = _bi_plans(**shape, b=2)
    chunks = small[0][1].split_kv or 1
    assert 32 * chunks <= B200_SMS < 2 * 32 * chunks
    assert small[0][0] == "sdpa_fwd_sm100_bi" and not small[0][1].pack_gqa, small[:2]
    assert any(k.pack_gqa for _, k in small), small[:3]
    assert large[0][0] == "sdpa_fwd_sm100_bi" and large[0][1].pack_gqa, large[:2]


@pytest.mark.host_only(100)
@pytest.mark.parametrize("device_cc", [(9, 0), (10, 0), (10, 3)])
@pytest.mark.parametrize("thd", [False, True])
def test_bi_causal_prefill_leads_plain_lpt_while_kv_fits_l2(device_cc, thd):
    """A causal SM100 / SM103 BI prefill whose whole K/V fits the device L2 leads plain LPT on the placements that weigh
    the fit (the single-Q body, and the 2-Q body in the prefill class); one byte less of L2 and they lead the per-head L2
    choice again. SM90 keeps the per-head choice whatever the L2."""
    from cudnn.frost.tile_dsl.constants import SCHED_LPT, SCHED_LPT_L2

    b, h_kv, s, d = 4, 8, 2048, 128
    kv_bytes = b * h_kv * s * 2 * d * 2
    shape = dict(device_cc=device_cc, b=b, h_q=32, h_kv=h_kv, d_qk=d, d_v=d, page_size=64, s_q=s, s_kv=s, thd=thd)
    weighed = [(None, None)] if device_cc == (9, 0) else [("sdpa_fwd_sm100_bi", None), ("sdpa_fwd_sm100_bi_multi_q", "prefill_optimized")]
    for name, bi_class in weighed:
        cls = {} if bi_class is None else dict(bi_class=bi_class)
        fits = _bi_plans(**shape, **cls, device_l2_bytes=kv_bytes)
        spills = _bi_plans(**shape, **cls, device_l2_bytes=kv_bytes - 1)
        unknown = _bi_plans(**shape, **cls)
        lead = [next(k.sched_policy for n, k in p if name in (None, n)) for p in (fits, spills, unknown)]
        if device_cc == (9, 0):
            assert len(set(lead)) == 1, lead
        else:
            assert lead == [SCHED_LPT, SCHED_LPT_L2, SCHED_LPT_L2], (name, lead)


@pytest.mark.host_only(100)
@pytest.mark.parametrize("device_cc", [(9, 0), (10, 0), (10, 3), (10, 7)])
@pytest.mark.parametrize("d", [64, 128])
def test_bi_causal_thd_prefill_leads_the_dense_scheduler_order(device_cc, d):
    """A causal THD prefill on SM100 / SM103 leads with the scheduler order dense Q leads with (the order keeps the bits);
    SM90, whose body walks THD units in natural order only, and a THD decode step keep the natural order."""
    shape = dict(device_cc=device_cc, b=8, h_q=32, h_kv=8, d_qk=d, d_v=d, page_size=64)
    dense = _bi_plans(**shape, s_q=4096, s_kv=4096)
    thd = _bi_plans(**shape, thd=True, s_q=4096, s_kv=4096)
    assert dense and thd
    if device_cc == (9, 0):
        assert all((k.sched_policy or 0) == 0 for _, k in thd)
    else:
        assert (thd[0][1].sched_policy or 0) == (dense[0][1].sched_policy or 0)
    if device_cc in ((10, 0), (10, 3)):
        assert (thd[0][1].sched_policy or 0) != 0
    decode = _bi_plans(**shape, thd=True, s_q=1, s_kv=8192)
    assert decode and all((k.sched_policy or 0) == 0 for _, k in decode)


@pytest.mark.host_only(100)
@pytest.mark.parametrize("device_cc", [(10, 0), (10, 3), (10, 7)])
def test_bi_class_admits_the_same_graphs_on_every_blackwell_arch(device_cc):
    """The SM100 class and its Rubin row admit exact D64 / D128 half graphs and decline additive bias, a KV mask, score side
    outputs, padded head dims and mixed FP8 K/V alike (the Rubin row derives from a body whose exclusions key on its name)."""
    from cudnn import data_type
    from cudnn.engines.manifest import MANIFEST
    from cudnn.sdpa import graph_analyzer as ga
    from cudnn.sdpa.fwd.heuristics import recommend

    family = next(f for f in MANIFEST if f.name == "frost_sdpa_fwd")
    offered = {name: family.engine_id + slot.slot for name, slot in family.slots.items()}
    names = {engine_id: name for name, engine_id in offered.items()}
    bi = "sdpa_fwd_sm107_bi" if device_cc == (10, 7) else "sdpa_fwd_sm100_bi"

    def plans(**kw):
        facts = dict(b=2, h_q=8, h_kv=2, s_q=128, s_kv=128, d_qk=64, d_v=64, dtype=data_type.BFLOAT16, causal=True, bottom_right=True)
        facts.update(wants_stats=True, batch_invariant=True, device_cc=device_cc, device_sm_count=148, **kw)
        return {names[p.engine_id] for p in recommend("A", ga.SdpaGraphFacts(**facts), offered)}

    # The SM100 / SM103 2-Q placement also serves the D128 prefill (S_q * G > 128 packed rows).
    multi_q = set() if device_cc == (10, 7) else {"sdpa_fwd_sm100_bi_multi_q"}
    assert plans() == {bi} and plans(d_qk=128, d_v=128) == {bi} | multi_q
    assert plans(has_bias=True) == set()
    assert plans(has_kv_mask=True) == set()
    assert plans(has_score_max=True) == set()
    assert plans(d_qk=96, d_v=96) == set()
    assert plans(d_qk=128, d_v=128, kv_dtype=data_type.FP8_E4M3, uniform_dtype=False) == set()


@pytest.mark.host_only(100)
@pytest.mark.parametrize("device_cc", [(10, 0), (10, 3)])
@pytest.mark.parametrize("thd", [False, True])
@pytest.mark.parametrize("s_q, s_kv", [(512, 32768), (4096, 4096)])
def test_bi_d128_narrow_prefill_2q_leads_only_in_the_prefill_class(device_cc, thd, s_q, s_kv):
    """A D128 prefill over a narrow grid (or a long cache per CTA) leads with the 2-Q placement in the prefill-optimized
    class only; the decode-optimized class leads with the single-Q placement and still offers the 2-Q one."""
    shape = dict(device_cc=device_cc, b=8, h_q=32, h_kv=8, d_qk=128, d_v=128, page_size=64, s_q=s_q, s_kv=s_kv, thd=thd)
    decode = _bi_plans(**shape)
    prefill = _bi_plans(**shape, bi_class="prefill_optimized")
    assert decode[0][0] == "sdpa_fwd_sm100_bi" and any(n == "sdpa_fwd_sm100_bi_multi_q" for n, _ in decode), decode[:3]
    assert prefill[0][0] == "sdpa_fwd_sm100_bi_multi_q", prefill[:2]


@pytest.mark.host_only(100)
@pytest.mark.parametrize("device_cc", [(10, 0), (10, 3)])
@pytest.mark.parametrize("s_q, h_q, causal", [(512, 32, True), (1024, 32, True), (512, 64, True), (512, 32, False)])
def test_bi_decode_class_2q_leads_wide_dense_prefill(device_cc, s_q, h_q, causal):
    """In the decode-optimized class a dense-Q D128 prefill leads with the 2-Q placement, in the natural order, once its
    grid is wide enough: monotone in the batch, single-Q at batch 1, 2-Q at batch 128. THD queries keep the single-Q lead."""
    from cudnn.sdpa.fwd.heuristics import SCHED_NATURAL

    shape = dict(device_cc=device_cc, h_q=h_q, h_kv=8, d_qk=128, d_v=128, page_size=64, s_q=s_q, s_kv=s_q, causal=causal, bottom_right=causal)
    leads = []
    for b in (1, 2, 4, 8, 16, 32, 64, 128):
        name, knobs = _bi_plans(**shape, b=b)[0]
        leads.append(name == "sdpa_fwd_sm100_bi_multi_q")
        assert not leads[-1] or knobs.sched_policy == SCHED_NATURAL, (b, knobs)
    assert leads == sorted(leads) and leads[-1] and not leads[0], leads
    assert _bi_plans(**shape, b=128, thd=True)[0][0] == "sdpa_fwd_sm100_bi", "THD"


@pytest.mark.host_only(100)
@pytest.mark.parametrize("device_cc", [(10, 0), (10, 3)])
@pytest.mark.parametrize("group", [4, 6, 8])
@pytest.mark.parametrize("batch", [1, 4, 16, 100])
@pytest.mark.parametrize("d", [128, 256])
def test_bi_d128_d256_decode_leads_with_the_swap_placement(device_cc, group, batch, d):
    """A D128 or D256 decode step whose packed rows fit one swap-AB unit leads with the swap-AB placement, not with a
    128-row tile it would leave almost empty."""
    plans = _bi_plans(b=batch, h_q=4 * group, d_qk=d, d_v=d, device_cc=device_cc)
    assert plans and plans[0][0] == "sdpa_fwd_sm100_bi_swap", plans[:2]


@pytest.mark.host_only(100)
@pytest.mark.parametrize("device_cc", [(10, 0), (10, 3)])
@pytest.mark.parametrize("s_kv", [2048, 6144, 32768])
def test_bi_d128_unsplit_partial_wave_leads_by_cache_length(device_cc, s_kv):
    """An unsplit D128 decode grid smaller than the SM count leads with the single-Q body over a long cache and with the
    swap-AB placement over a short one; where the persistent walk leads the swap-AB plans (a cache of at least
    BI_PERSIST_LEAD_MIN_CHUNKS chunks), the walk leads instead. A full grid keeps the swap-AB lead."""
    from cudnn.sdpa.fwd.heuristics import BI_PERSIST_LEAD_MIN_CHUNKS, BI_SWAP_D128_PARTIAL_WAVE_MAX_KV

    partial = _bi_plans(b=32, h_q=16, s_kv=s_kv, d_qk=128, d_v=128, device_cc=device_cc)
    walk = -(-s_kv // 512) >= BI_PERSIST_LEAD_MIN_CHUNKS
    assert (partial[0][1].kv_chunk_split == 2) == walk, partial[:2]
    single_q = s_kv > BI_SWAP_D128_PARTIAL_WAVE_MAX_KV and not walk
    assert (partial[0][0] == "sdpa_fwd_sm100_bi") == single_q, partial[:2]
    if not walk:
        assert not partial[0][1].kv_chunk_split, partial[:2]
    full = _bi_plans(b=64, h_q=16, s_kv=s_kv, d_qk=128, d_v=128, device_cc=device_cc)
    assert full[0][0] == "sdpa_fwd_sm100_bi_swap", full[:2]


@pytest.mark.host_only(100)
@pytest.mark.parametrize("device_cc", [(10, 0), (10, 7)])
@pytest.mark.parametrize("d", [64, 128, 256])
def test_bi_swap_split_checks_batch_and_chunks_on_their_own_axes(device_cc, d):
    """The swap-AB split launches batch on gridDim.y and its chunks on gridDim.z: 1024 x 65 chunks is offered, while a
    65536-chunk split is not (65535 chunks still is)."""
    from dataclasses import replace

    from cudnn import data_type
    from cudnn.sdpa import graph_analyzer as ga
    from cudnn.sdpa.fwd.engines import ENGINE_SPECS

    swap = "sdpa_fwd_sm100_bi_swap" if device_cc != (10, 7) else "sdpa_fwd_sm107_bi_swap"
    caps = next(s.capabilities for s in ENGINE_SPECS if s.name == swap)

    def split_plans(**kw):
        plans = _bi_plans(d_qk=d, d_v=d, device_cc=device_cc, page_size=64, **kw)
        return [k for name, k in plans if name.endswith("_bi_swap") and k.kv_chunk_split == 1]

    wide = split_plans(b=4, h_q=8, h_kv=2, s_kv=65 * 512)
    assert wide, d
    facts = dict(s_q=1, s_kv=65 * 512, b=1024, h_q=8, h_kv=2, d_qk=d, d_v=d, dtype=data_type.BFLOAT16, causal=True, bottom_right=True)
    facts.update(has_paged_kv=True, page_size=64, padded=True, wants_stats=True, batch_invariant=True, device_sm_count=B200_SMS, device_cc=device_cc)
    assert mismatch(caps, ga.SdpaGraphFacts(**facts), replace(wide[0], split_kv=65)) is None
    over = split_plans(b=1, h_q=1, h_kv=1, s_kv=65536 * 512)
    assert all(k.split_kv <= 65535 for k in over), [k.split_kv for k in over]
    assert any(k.split_kv == 65535 for k in split_plans(b=1, h_q=1, h_kv=1, s_kv=65535 * 512))


@pytest.mark.host_only(100)
@pytest.mark.parametrize("d", [128, 256])
@pytest.mark.parametrize("batch", [1, 2, 8, 16])
@pytest.mark.parametrize("s_kv", [1024, 2048, 4096])
def test_bi_sm107_cluster_fold_leads_within_its_grid_budget(d, batch, s_kv):
    """On SM107 the swap-AB split folded in its cluster leads a small decode grid from 2 chunks while units x chunks stays
    within BI_SM107_FOLD_CTAS_PER_SM per SM; past it, a split that still leads runs the two-launch form first."""
    from cudnn.sdpa.fwd.heuristics import BI_SM107_FOLD_CTAS_PER_SM

    sms, h_kv = 208, 8 if d == 128 else 2
    plans = _bi_plans(b=batch, h_q=4 * h_kv, h_kv=h_kv, s_kv=s_kv, d_qk=d, d_v=d, page_size=64, device_cc=(10, 7), device_sm_count=sms)
    name, first = plans[0]
    units, chunks = batch * h_kv, s_kv // 512
    if units * chunks <= BI_SM107_FOLD_CTAS_PER_SM * sms and 2 * units <= sms:
        assert name == "sdpa_fwd_sm107_bi_swap" and first.cluster_reduce and first.split_kv == chunks, plans[:2]
    else:
        assert not first.cluster_reduce, plans[:2]


@pytest.mark.host_only(100)
@pytest.mark.parametrize("d", [64, 128, 256])
@pytest.mark.parametrize("batch", [1, 2, 8, 16])
@pytest.mark.parametrize("s_kv", [1024, 2048, 4096])
@pytest.mark.parametrize("sms", [148, 152])
def test_bi_sm100_cluster_fold_leads_within_its_cluster_bound(d, batch, s_kv, sms):
    """On SM100 the swap-AB split folded in its cluster comes before the two-launch form only over at most
    BI_FOLD_CLUSTER_BOUND units for its part and chunk count; past it, or on a part without a row, the two-launch form
    comes first and the fold stays offered behind it, for the first packing offered."""
    from cudnn.sdpa.fwd.heuristics import BI_FOLD_CLUSTER_BOUND

    h_kv = 8 if d == 128 else 2
    plans = _bi_plans(b=batch, h_q=4 * h_kv, h_kv=h_kv, s_kv=s_kv, d_qk=d, d_v=d, page_size=64, device_cc=(10, 0), device_sm_count=sms)
    split = [k for name, k in plans if name == "sdpa_fwd_sm100_bi_swap" and k.kv_chunk_split == 1]
    assert split, plans
    folds = [bool(k.cluster_reduce) for k in split if k.pack_gqa == split[0].pack_gqa]
    units, chunks = batch * h_kv, s_kv // 512
    leads = units <= BI_FOLD_CLUSTER_BOUND.get((sms, chunks), 0)
    assert folds == [leads, not leads], split


@pytest.mark.host_only(100)
@pytest.mark.parametrize("device_cc", [(10, 0), (10, 7)])
def test_bi_swap_persistent_walk_stays_in_32_bit_indexes(device_cc):
    """The persistent walk's dead-slot loop multiplies head groups x dead chunks x box rows in Int32: at 1024 query heads
    and a 262145-chunk capacity neither packing offers it, while a realistic long-KV decode still does."""
    from cudnn import data_type
    from cudnn.sdpa import graph_analyzer as ga
    from cudnn.sdpa.fwd.engines import ENGINE_SPECS

    walk = "sdpa_fwd_sm100_bi_swap" if device_cc != (10, 7) else "sdpa_fwd_sm107_bi_swap"
    caps = next(s.capabilities for s in ENGINE_SPECS if s.name == walk)
    huge = dict(b=1, h_q=1024, h_kv=64, d_qk=64, d_v=64, device_cc=device_cc, page_size=128, s_kv=262145 * 512)
    persistent = [k for name, k in _bi_plans(**huge) if name == walk and k.kv_chunk_split == 2]
    assert not persistent, persistent
    facts = dict(s_q=1, s_kv=262145 * 512, b=1, h_q=1024, h_kv=64, d_qk=64, d_v=64, dtype=data_type.BFLOAT16, causal=True, bottom_right=True)
    facts.update(has_paged_kv=True, page_size=128, padded=True, wants_stats=True, batch_invariant=True, device_sm_count=B200_SMS, device_cc=device_cc)
    for pack in (0, 1):
        knobs = SdpaFwdKnobs(sched_policy=0, tile_m=16, tile_n=128, cga=1, pack_gqa=pack, split_kv=262145, kv_chunk_split=2)
        assert "32-bit" in (mismatch(caps, ga.SdpaGraphFacts(**facts), knobs) or ""), pack
    realistic = dict(b=64, h_q=64, h_kv=8, d_qk=128, d_v=128, device_cc=device_cc, page_size=64, s_kv=128 * 1024)
    facts.update(b=64, h_q=64, h_kv=8, d_qk=128, d_v=128, s_kv=128 * 1024, page_size=64)
    knobs = SdpaFwdKnobs(sched_policy=0, tile_m=16, tile_n=128, cga=1, pack_gqa=1, split_kv=256, kv_chunk_split=2)
    assert "32-bit" not in (mismatch(caps, ga.SdpaGraphFacts(**facts), knobs) or ""), realistic


@pytest.mark.host_only(100)
@pytest.mark.parametrize("group", [4, 6, 8])
@pytest.mark.parametrize("batch", [1, 4, 16, 100])
def test_bi_swap_split_leads_by_its_own_unit_count(group, batch):
    """The swap-AB placement packs a KV head's whole group into one unit, so its split leads exactly when those units
    fill at most half the SMs."""
    # The persistent walk's lead is test_bi_swap_persistent_walk_placement's.
    plans = [
        (name, k)
        for name, k in _bi_plans(b=batch, h_q=4 * group, d_qk=256, d_v=256, device_cc=(10, 0))
        if name == "sdpa_fwd_sm100_bi_swap" and k.kv_chunk_split != 2
    ]
    assert bool(plans[0][1].kv_chunk_split) == (2 * batch * 4 <= B200_SMS), plans[:2]


@pytest.mark.host_only(100)
@pytest.mark.parametrize("batch", [8, 32, 64, 100])
def test_bi_swap_persistent_walk_placement(batch):
    """KV_CHUNK_SPLIT=2 (the persistent walk) is offered beside every swap-AB split plan and leads, past the grid where the
    one-chunk-per-CTA split leads, a grid of at most BI_PERSIST_LEAD_UNITS_PER_SM units per SM over a long cache; it never reaches a gathered page,
    a window or another engine."""
    from cudnn.sdpa.fwd.heuristics import BI_PERSIST_LEAD_MIN_CHUNKS, BI_PERSIST_LEAD_UNITS_PER_SM

    hk = 8
    plans = _bi_plans(b=batch, h_q=4 * hk, h_kv=hk, d_qk=128, d_v=128, s_kv=32768, device_cc=(10, 0))
    assert all(name == "sdpa_fwd_sm100_bi_swap" for name, k in plans if k.kv_chunk_split == 2), plans
    assert any(k.kv_chunk_split == 2 for _, k in plans), plans
    assert 32768 // 512 >= BI_PERSIST_LEAD_MIN_CHUNKS
    leads = B200_SMS < 2 * batch * hk and batch * hk <= BI_PERSIST_LEAD_UNITS_PER_SM * B200_SMS
    swap = [k for name, k in plans if name == "sdpa_fwd_sm100_bi_swap"]
    assert (swap[0].kv_chunk_split == 2) == leads, swap[:2]
    if leads and batch * hk >= B200_SMS:  # a full grid keeps the swap-AB engine's lead
        assert plans[0][1].kv_chunk_split == 2, plans[:2]
    for kw in (dict(page_size=1), dict(window_left=1024)):
        assert not any(k.kv_chunk_split == 2 for _, k in _bi_plans(b=batch, h_q=4 * hk, h_kv=hk, d_qk=128, d_v=128, s_kv=32768, device_cc=(10, 0), **kw)), kw
    # A top-left causal Q1 row reaches only key 0: one chunk, so the walk keeps its place behind the fused plan.
    top_left = [
        k
        for name, k in _bi_plans(b=batch, h_q=4 * hk, h_kv=hk, d_qk=128, d_v=128, s_kv=32768, device_cc=(10, 0), bottom_right=False)
        if name == "sdpa_fwd_sm100_bi_swap"
    ]
    assert top_left[0].kv_chunk_split != 2, top_left[:2]


@pytest.mark.host_only(100)
@pytest.mark.parametrize("s_kv, admitted", [(128, False), (512, False), (513, True), (1024, True)])
def test_bi_swap_persistent_walk_pin_needs_a_split_launch(s_kv, admitted):
    """A pinned KV_CHUNK_SPLIT=2 is admitted exactly where the swap-AB configuration builds it: two chunks or more."""
    from cudnn import data_type
    from cudnn.sdpa import graph_analyzer as ga
    from cudnn.sdpa.fwd.engines import SdpaFwdKnobs
    from cudnn.sdpa.fwd.kernels.sm100.d256_f16_swap_ab import batch_invariant as swap

    facts = ga.SdpaGraphFacts(
        b=1,
        h_q=32,
        h_kv=8,
        s_q=1,
        s_kv=s_kv,
        d_qk=128,
        d_v=128,
        dtype=data_type.BFLOAT16,
        has_paged_kv=True,
        page_size=16,
        padded=True,
        batch_invariant=True,
        device_sm_count=B200_SMS,
        device_cc=(10, 0),
    )
    knobs = SdpaFwdKnobs(kv_chunk_split=2, pack_gqa=True)
    assert (swap.mismatch(facts, knobs) is None) == admitted, swap.mismatch(facts, knobs)


@pytest.mark.host_only(100)
@pytest.mark.parametrize("device_cc", [(10, 0), (10, 3)])
@pytest.mark.parametrize("d", [64, 128, 256])
def test_bi_swap_split_leads_a_gathered_decode_past_half_the_sms(device_cc, d):
    """Over gathered pages a D64 / D128 swap-AB decode grid past half the SMs puts split first in the swap-AB row's order
    once the cache spans enough chunks and the grid is not too large; a TMA-loaded page, a short cache, a large grid or
    D256 keeps fused first. Over gathered pages the quad row leads the step at D64, the swap-AB row at D128 and D256."""
    from cudnn.sdpa.fwd.config_swap_ab import BI_GATHER_PAGES
    from cudnn.sdpa.fwd.heuristics import BI_GATHER_SPLIT_MAX_UNITS

    hk = 8
    b = -(-B200_SMS // hk)  # 2 * units > SMs: the half-SM rule alone keeps this grid fused
    assert 2 * b * hk > B200_SMS and b * hk <= BI_GATHER_SPLIT_MAX_UNITS
    common = dict(h_q=4 * hk, h_kv=hk, d_qk=d, d_v=d, device_cc=device_cc)

    def lead(**kw):
        # The fused / one-chunk-per-CTA order; the persistent walk's lead is test_bi_swap_persistent_walk_placement's.
        plans = [(name, k) for name, k in _bi_plans(**{**common, **kw}) if k.kv_chunk_split != 2]
        swap = [k for name, k in plans if name == "sdpa_fwd_sm100_bi_swap"]
        step_lead = "sdpa_fwd_sm100_bi_quad" if d == 64 else "sdpa_fwd_sm100_bi_swap"
        assert swap and (plans[0][0] == step_lead or kw["page_size"] not in BI_GATHER_PAGES), plans[:2]
        return bool(swap[0].kv_chunk_split)

    for page in BI_GATHER_PAGES:
        assert lead(b=b, s_kv=32768, page_size=page) == (d <= 128), page
        assert not lead(b=b, s_kv=2048, page_size=page), page
    assert not lead(b=b, s_kv=32768, page_size=16)
    big = BI_GATHER_SPLIT_MAX_UNITS // hk + 1
    assert not lead(b=big, s_kv=32768, page_size=1)


@pytest.mark.host_only(100)
@pytest.mark.parametrize("device_cc", [(10, 0), (10, 3)])
@pytest.mark.parametrize("page", [1, 2, 4])
@pytest.mark.parametrize("d", [128, 256])
def test_bi_gathered_decode_split_stays_within_the_split_workspace_budget(device_cc, page, d):
    """A gathered swap-AB decode that the chunk and unit bounds would split, but whose split partials exceed
    BI_SPLIT_ALTERNATIVE_BYTES, neither leads nor offers the split."""
    from cudnn import data_type
    from cudnn.sdpa import graph_analyzer as ga
    from cudnn.sdpa.fwd.heuristics import (
        BI_GATHER_SPLIT_MAX_UNITS,
        BI_GATHER_SPLIT_MIN_CHUNKS,
        BI_SPLIT_ALTERNATIVE_BYTES,
        bi_split_partial_bytes,
    )

    shape = dict(h_q=64, h_kv=8, s_q=1, s_kv=262144, d_qk=d, d_v=d, page_size=page, device_cc=device_cc)
    chunks = next(k.split_kv for _, k in _bi_plans(**shape, b=1) if k.kv_chunk_split)
    b = 64
    facts = ga.SdpaGraphFacts(dtype=data_type.BFLOAT16, b=b, **{k: v for k, v in shape.items() if k != "device_cc"})
    assert chunks >= BI_GATHER_SPLIT_MIN_CHUNKS and b * 8 <= BI_GATHER_SPLIT_MAX_UNITS
    assert bi_split_partial_bytes(facts, chunks) > BI_SPLIT_ALTERNATIVE_BYTES
    plans = _bi_plans(**shape, b=b)
    assert plans and plans[0][0] == "sdpa_fwd_sm100_bi_swap", plans[:2]
    assert not any(k.kv_chunk_split for _, k in plans), plans[:3]


@pytest.mark.host_only(100)
@pytest.mark.parametrize("device_cc", [(10, 0), (10, 3)])
@pytest.mark.parametrize("paged", [False, True])
@pytest.mark.parametrize("s", [128, 512, 4096])
@pytest.mark.parametrize("d", [64, 128])
def test_bi_sm100_gqa_prefill_leads_packed(device_cc, paged, s, d):
    """An SM100 GQA prefill leads with PackGQA."""
    kw = dict(has_paged_kv=True, page_size=64) if paged else dict(has_paged_kv=False, page_size=None)
    plans = _bi_plans(b=2, s_q=s, s_kv=s, h_q=32, d_qk=d, d_v=d, device_cc=device_cc, **kw)
    assert plans and plans[0][1].pack_gqa, plans[:2]


@pytest.mark.parametrize("device_cc", [(9, 0), (10, 0), (10, 3)])
@pytest.mark.parametrize("paged", [False, True])
@pytest.mark.parametrize("s_q, h_q, h_kv", [(129, 4, 4), (257, 4, 4), (129, 8, 1)])
@pytest.mark.parametrize("d", [64, 128])
def test_bi_prefill_split_leads_a_long_cache_on_a_small_grid(device_cc, paged, s_q, h_q, h_kv, d):
    """A prefill grid far below one wave leads with the split placement over a long cache, and fused over a cache of a
    few chunks or once the grid fills the SMs."""
    if device_cc == (9, 0) and d == 128 and not paged:
        pytest.skip("an SM90 dense D128 prefill leads with the D128 body placement")
    kw = dict(has_paged_kv=True, page_size=64) if paged else dict(has_paged_kv=False, page_size=None, padded=False)
    common = dict(s_q=s_q, h_q=h_q, h_kv=h_kv, d_qk=d, d_v=d, device_cc=device_cc, **kw)
    plans = _bi_plans(b=1, s_kv=32768, **common)
    assert plans and plans[0][1].kv_chunk_split, plans[:2]
    plans = _bi_plans(b=1, s_kv=s_q, **common)
    assert plans and not plans[0][1].kv_chunk_split, plans[:2]
    plans = _bi_plans(b=64, s_kv=32768, **common)
    assert plans and not plans[0][1].kv_chunk_split, plans[:2]


@pytest.mark.host_only(100)
@requires_dsl
def test_bi_fixup_compile_reaches_the_device_aware_cache(monkeypatch):
    """Two plans with the same fixup specialization (as on two devices) each reach compiled_cache, which keys the
    artifact by device and context; no argument-only cache answers first (Python Rule 4)."""
    from cudnn.sdpa.fwd.kernels.sm90.f16_three_wg import bi_fixup

    calls = []
    monkeypatch.setattr(bi_fixup, "_compile_cached", lambda *args, **kwargs: calls.append(kwargs["cache_key"]) or object())
    first, second = (bi_fixup.compile_ptr("bf16", 128, has_lse=True) for _ in range(2))
    assert len(calls) == 2 and first is not second
    # A key, so the cache memoizes and persists the fixup (a serialized split plan restores precompiled).
    assert calls[0] is not None and calls[0] == calls[1]


@pytest.mark.host_only(100)
@pytest.mark.parametrize("s", [1100, 8192, 65536])
@pytest.mark.parametrize("batch", [1, 8])
def test_bi_split_alternatives_fit_the_workspace_bound(s, batch):
    """Every split plan the batch-invariant note lists for a dense prefill fits BI_SPLIT_ALTERNATIVE_BYTES, unless it
    leads (a fused grid of at most half the SMs)."""
    from cudnn import data_type
    from cudnn.engines.manifest import MANIFEST
    from cudnn.sdpa import graph_analyzer as ga
    from cudnn.sdpa.fwd.heuristics import BI_SPLIT_ALTERNATIVE_BYTES, bi_split_partial_bytes, recommend

    family = next(f for f in MANIFEST if f.name == "frost_sdpa_fwd")
    offered = {name: family.engine_id + slot.slot for name, slot in family.slots.items()}
    facts = ga.SdpaGraphFacts(
        b=batch, h_q=32, h_kv=8, s_q=s, s_kv=s, d_qk=128, d_v=128, dtype=data_type.BFLOAT16, causal=True, bottom_right=True,
        wants_stats=True, batch_invariant=True, device_cc=(9, 0), device_sm_count=132,
    )  # fmt: skip
    plans = recommend("A", facts, offered)
    assert plans and not plans[0].knobs.kv_chunk_split
    for plan in plans:
        if plan.knobs.kv_chunk_split:
            assert bi_split_partial_bytes(facts, plan.knobs.split_kv) <= BI_SPLIT_ALTERNATIVE_BYTES, plan


@pytest.mark.host_only(100)
@pytest.mark.parametrize(
    "h_q,s_q,b",
    [(20, 8, 8), (20, 32, 8), (24, 8, 8), (24, 32, 8), (44, 11, 6)],
    ids=["g5_q8", "g5_q32", "g6_q8", "g6_q32", "g11_q11_live_rows"],
)
def test_bi_packed_plans_follow_the_launched_group(h_q, s_q, b):
    """The SM90 batch-invariant class admits and sizes a packed plan by the group the three-WG body launches: the whole
    non-dividing group on its MTP band, gcd(G, 64) above it. Its split placement leads exactly when that packed grid
    fills at most half the SMs; a tile holds 64 // G whole groups of query rows (G = 11, S_q = 11: three tiles, not two)."""
    from cudnn import data_type
    from cudnn.engines.manifest import MANIFEST
    from cudnn.sdpa import graph_analyzer as ga
    from cudnn.sdpa.fwd.config_sm90 import pack_group
    from cudnn.sdpa.fwd.engines import sm90_packs_whole_group
    from cudnn.sdpa.fwd.heuristics import recommend

    family = next(f for f in MANIFEST if f.name == "frost_sdpa_fwd")
    offered = {name: family.engine_id + slot.slot for name, slot in family.slots.items()}
    facts = ga.SdpaGraphFacts(
        b=b, h_q=h_q, h_kv=4, s_q=s_q, s_kv=2048, d_qk=128, d_v=128, dtype=data_type.BFLOAT16, causal=True, bottom_right=True,
        wants_stats=True, batch_invariant=True, device_cc=(9, 0), device_sm_count=132,
    )  # fmt: skip
    whole = sm90_packs_whole_group(facts)
    assert whole == (s_q <= 16)
    group = pack_group(h_q // 4, whole)
    plans = recommend("A", facts, offered)
    assert plans and any(p.knobs.pack_gqa for p in plans) == (group > 1)
    if group > 1:
        units = facts.b * (h_q // group) * -(-s_q // (64 // group))
        assert plans[0].knobs.pack_gqa and bool(plans[0].knobs.kv_chunk_split) == (2 * units <= 132), (plans[0], units)


@pytest.mark.host_only(100)
def test_sm90_whole_group_band():
    """The SM90 three-WG body packs a non-dividing group whole on decode / MTP graphs (S_q 1-16) at equal head dims, left-windowed
    or not; a widened right band, unequal head dims, longer graphs and dividing groups keep the divisor pack."""
    from cudnn.sdpa.fwd.config_sm90 import pack_group, packs_whole_group

    for d in (64, 128, 192, 256, 512):
        for s_q in (1, 4, 16):
            assert packs_whole_group(6, s_q, d, d, False)
    assert not packs_whole_group(6, 17, 128, 128, False)
    assert not packs_whole_group(6, 4, 192, 128, False)
    assert not packs_whole_group(6, 4, 128, 128, True)
    assert not packs_whole_group(8, 4, 128, 128, False)
    assert pack_group(6, packs_whole_group(6, 4, 64, 64, False)) == 6
    assert pack_group(6, packs_whole_group(6, 4, 192, 128, False)) == 2


@pytest.mark.host_only(100)
def test_split_domains_match_the_wired_lowerings():
    """Guards the pairing: a row sets split_kv_supported exactly when its
    adapter forwards the knob into TemplateParams and launches the combine.
    Setting one without the plumbing reintroduces the silently-dropped knob."""
    from cudnn.sdpa.fwd.engines import ENGINE_SPECS

    advertising = {sp.name for sp in ENGINE_SPECS if sp.capabilities.split_kv_supported}
    assert advertising == {
        "sdpa_fwd_prefill_sm80",
        "sdpa_fwd_prefill_sm80_later_parts",
        "sdpa_fwd_sm90_f16_three_wg",
        "sdpa_fwd_sm90_d192x128_multi_q",
        "sdpa_fwd_sm90_decode_fp8",
        # The batch-invariant classes: KV_CHUNK_SPLIT forwards the absolute-chunk count and launches bi_fixup.
        "sdpa_fwd_sm90_bi",
        "sdpa_fwd_sm100_bi",
        "sdpa_fwd_sm100_bi_quad",
        "sdpa_fwd_sm100_bi_swap",
        "sdpa_fwd_sm100_bi_lookahead",
        "sdpa_fwd_sm107_bi",
        "sdpa_fwd_sm107_bi_quad",
        "sdpa_fwd_sm107_bi_swap",
        "sdpa_fwd_prefill_sm100",
        "sdpa_fwd_sm100_d128_multi_q",
        "sdpa_fwd_sm100_d64_quadrant",
        "sdpa_fwd_sm100_d192_multi_q",
        "sdpa_fwd_sm100_d128_single_q",
        "sdpa_fwd_sm100_d256_lookahead",
        "sdpa_fwd_sm100_d256_swap_ab",
        "sdpa_fwd_sm100_d512_role_split",
        "sdpa_fwd_sm100_d512_2x2",
        "sdpa_fwd_sm100_d512_fp8_role_split",
        "sdpa_fwd_sm107_d512_fp8_role_split",
        "sdpa_fwd_sm107_d192_fp8_multi_q",
        "sdpa_fwd_sm107_d128_fp8_multi_q",
        "sdpa_fwd_sm107_d128_fp8_swap_ab",
        "sdpa_fwd_sm107_d256_fp8_single_q",
        "sdpa_fwd_sm100_d256_fp8_single_q",
        "sdpa_fwd_sm100_d192_fp8_multi_q",
        "sdpa_fwd_sm100_d128_fp8_multi_q",
        "sdpa_fwd_sm100_d128_fp8_dual_kv",
        "sdpa_fwd_sm100_d128_fp8_swap_ab",
        "sdpa_fwd_prefill_sm100_mxfp8",
        "sdpa_fwd_sm100_d256_mxfp8_single_q",
        "sdpa_fwd_sm100_d128_mxfp8_multi_q",
        "sdpa_fwd_sm100_d192_mxfp8_multi_q",
        "sdpa_fwd_sm100_d512_mxfp8_slice_recompute",
        "sdpa_fwd_prefill_sm100_fp8",
        "sdpa_fwd_prefill_sm107",
        "sdpa_fwd_sm107_d128_multi_q",
        "sdpa_fwd_sm107_d192_multi_q",
        "sdpa_fwd_sm107_d256_lookahead",
        "sdpa_fwd_sm107_d256_swap_ab",
        "sdpa_fwd_sm107_shared_single_q",
        "sdpa_fwd_sm107_shared_d256_lookahead",
        "sdpa_fwd_sm107_shared_swap_ab",
        "sdpa_fwd_sm107_d512_2x2",
        "sdpa_fwd_prefill_sm107_fp8",
        "sdpa_fwd_prefill_sm107_mxfp8",
        "sdpa_fwd_sm107_d128_mxfp8_multi_q",
        "sdpa_fwd_prefill_sm120",
        "sdpa_fwd_prefill_sm120_fp8",
        "sdpa_fwd_prefill_sm120_mxfp8",
        "sdpa_fwd_sm120_d512_paired",
        "sdpa_fwd_sm120_d512_fp8_paired",
        "sdpa_fwd_sm120_d512_mxfp8_paired",
        "sdpa_fwd_sm120_d256_all_compute",
        "sdpa_fwd_sm120_decode_key_group",
        "sdpa_fwd_sm120_fp8_general",
        "sdpa_fwd_sm120_mxfp8_general",
        "sdpa_fwd_sm120_f16_general",
        "sdpa_fwd_sm80_f16_k_prefetch",
        "sdpa_fwd_sm80_d256_kv_prefetch",
        "sdpa_fwd_sm80_wide_cooperative",
    }, f"split domains drifted from the wired lowerings: {sorted(advertising)}"


@pytest.mark.host_only(100)
def test_split_points_feeds_the_exact_cluster_extent():
    """_split_points must measure the launch in CLUSTERS, not CTA tiles.

    The SM100 d128 cluster covers TILES_Q * TILE_M * CTA_MMA = 512 Q rows on
    its 2 CTAs — the same extent every helper above assumes. Feeding the model
    ``tile_m * cga`` (256) instead doubles the apparent tile count, so a
    half-empty machine reads as full and the chooser under-splits: the ar_dit
    chunked-prefill shape below measured 4 on the true geometry and 2 on the
    approximation, worth 1.72x vs 1.33x on B300.
    """
    import cudnn
    from cudnn.sdpa import graph_analyzer as ga
    from cudnn.sdpa.fwd.engines import ENGINE_SPECS
    from cudnn.sdpa.fwd.heuristics import _split_points

    caps = next(sp for sp in ENGINE_SPECS if sp.name == "sdpa_fwd_prefill_sm100").capabilities
    # ar_dit: B1 x H9 x D128 bf16, 985 new tokens against a 62208-token clip.
    facts = ga.SdpaGraphFacts(
        b=1,
        h_q=9,
        h_kv=9,
        s_q=985,
        s_kv=62208,
        d_qk=128,
        d_v=128,
        dtype=cudnn.data_type.BFLOAT16,
        dtype_o=cudnn.data_type.BFLOAT16,
        device_sm_count=B200_SMS,
        device_cc=(10, 0),
    )
    points = _split_points(caps, facts, 128, 128, 2)
    assert points[0] == 4, f"expected the 512-row cluster extent to choose 4, got {points}"
    assert points[-1] == 1, "no-split must remain reachable behind the chosen split"


# --- the candidate ladder ---------------------------------------------------


@pytest.mark.host_only(100)
@pytest.mark.parametrize("sm_count,top", [(148, 256), (132, 256), (108, 128), (84, 128), (16, 16), (1, 1)])
def test_ladder_is_derived_from_the_device(sm_count, top):
    """THE single split list, derived per device rather than declared per row:
    powers of two up to 2**ceil(log2(sm_count)) — you never need more CTA-tiles
    than the machine has SMs."""
    got = split_kv_candidates(sm_count=sm_count, kv_tiles=1 << 20)
    assert got[0] == 1 and got[-1] == top
    assert got == [1 << i for i in range(len(got))]


@pytest.mark.host_only(100)
def test_ladder_is_bounded_by_the_thinnest_split():
    """kv_tiles // MIN_TILES is the largest split whose thinnest chunk still
    clears the floor — the loop guard restated as a bound."""
    for kv_tiles in (4, 17, 64, 486, 512):
        got = split_kv_candidates(sm_count=B200_SMS, kv_tiles=kv_tiles)
        assert max(got) <= max(1, kv_tiles // _SPLIT_KV_MIN_TILES)
        for s in got:
            if s > 1:
                assert kv_tiles // s >= _SPLIT_KV_MIN_TILES


@pytest.mark.host_only(100)
def test_degenerate_device_yields_the_no_split_ladder():
    assert split_kv_candidates(sm_count=0, kv_tiles=512) == [1]
    assert split_kv_candidates(sm_count=148, kv_tiles=0) == [1]


# --- the combine term -------------------------------------------------------


@pytest.mark.host_only(100)
@pytest.mark.parametrize("heads", [1, 2, 4, 8, 16])
def test_longer_q_never_splits_more(heads):
    """The combine's grid is (S_q, H, B), so more Q rows means more combine
    waves to pay per split. At a FIXED base_ctas (every S_q here is one cga2
    cluster tile, so q_tiles == 1) a longer Q extent must never ask for a
    LARGER split. Only the combine term can express this — the wave term does
    not see S_q at all."""
    got = [
        choose_split_kv(q_tiles=1, heads_q=heads, batch=1, kv_tiles=512, sm_count=B200_SMS, ctas_per_tile=2, combine_rows=s_q * heads)
        for s_q in (64, 128, 256, 512)
    ]
    assert all(a >= b for a, b in zip(got, got[1:])), f"S_q 64/128/256/512 -> {got}"


@pytest.mark.host_only(100)
def test_decode_rows_barely_pay_for_the_combine():
    """A decode-shaped launch reduces one block per (row, head, batch) — far
    fewer rows than SMs, so one combine wave. The reduction must not price it
    out of the splitting it exists for."""
    decode = choose_split_kv(q_tiles=1, heads_q=8, batch=1, kv_tiles=512, sm_count=B200_SMS, ctas_per_tile=2, combine_rows=8)
    prefill = choose_split_kv(q_tiles=1, heads_q=8, batch=1, kv_tiles=512, sm_count=B200_SMS, ctas_per_tile=2, combine_rows=8 * 4096)
    assert decode > 1
    assert decode >= prefill


@pytest.mark.host_only(100)
def test_unsplit_leg_pays_no_combine():
    """The unsplit leg runs ONE kernel -- no combine is launched -- so the model
    charges it none. Charging it one combine wave-set (``s = 1`` in the combine
    term) under-priced the reduction a split adds by exactly that much, which
    flipped small-KV launches with many output rows to a split that measures
    slower (B200, d128 bf16, S_kv=4096 = 32 KV tiles, kernel time):

        b=8 h=32/8 S_q=64 paged, cga1, 16384 rows:  unsplit 67.6 us, split 2 75.0 us
        b=4 h=32/8 S_q=128 dense causal, cga2:      unsplit 120.2 us, split 2 155.5 us

    while a cheap combine still lets the model split where that pays:

        b=8 h=32/8 S_q=16 paged, cga1, 4096 rows:   split 2 49.4 us, unsplit 65.3 us
        b=8 h=64/4 S_q=1 paged, cga1, 512 rows:     split 4 27.5 us, unsplit 63.6 us
    """
    common = dict(q_tiles=1, kv_tiles=32, sm_count=B200_SMS)
    assert choose_split_kv(heads_q=8, batch=8, ctas_per_tile=1, combine_rows=64 * 32 * 8, **common) == 1
    assert choose_split_kv(heads_q=8, batch=4, ctas_per_tile=2, combine_rows=128 * 32 * 4, **common) == 1
    assert choose_split_kv(heads_q=8, batch=8, ctas_per_tile=1, combine_rows=16 * 32 * 8, **common) == 2
    assert choose_split_kv(heads_q=4, batch=8, ctas_per_tile=1, combine_rows=1 * 64 * 8, **common) == 4


# d128 cga1, 8/2 heads packed 4:1 (one 128-row Q tile for 16 queries, 2 KV-head
# CTAs), the 16-query verify step of a speculative decode, 148 SMs.  Measured
# with pinned splits on B200 after the serial combine's 16-deep walk, main +
# combine in us:
#   2048 keys:  split 4 12.5, split 8 11.8            (combine 3.4 / 4.1)
#   8192 keys:  split 8 17.2, split 32 14.1           (combine 4.1 / 5.4)
# Before the deep walk (0.27 us a split) the serial combine made split 32 at
# 8192 keys 28 % slower than split 8 (19.0 against 14.8 us on B300).
_SERIAL_Q16 = dict(q_tiles=1, heads_q=2, batch=1, sm_count=148, ctas_per_tile=1, combine_rows=16 * 8)


@pytest.mark.host_only(100)
def test_serial_combine_term_grows_with_kv_but_never_runs_away():
    """Longer KV still earns more splits -- the main kernel's saving grows --
    but the serial walk caps the depth below the 128-split pick the per-row
    model made at 128k keys for a 3-query, 1-KV-head launch, where 64 and 128
    splits measured alike (d64, B200: 27.4 us) and 32 lost (37.3 us)."""
    tp8_q3 = dict(q_tiles=1, heads_q=1, batch=1, sm_count=148, ctas_per_tile=1, combine_rows=3 * 4)
    got = [choose_split_kv(kv_tiles=-(-kv // 128), serial_combine=True, **tp8_q3) for kv in (8192, 32768, 131072)]
    assert all(a <= b for a, b in zip(got, got[1:])), got
    assert 32 <= got[-1] <= 64, got
    # The per-row model's lone-block floor already curbs this launch; the serial
    # term can only lower the pick further, never raise it.
    assert choose_split_kv(kv_tiles=1024, **tp8_q3) >= got[-1]


@pytest.mark.host_only(100)
def test_serial_combine_term_leaves_decode_and_saturated_launches_alone():
    """The decode form (S_q <= 2) is priced by the per-row term alone, so the
    flag must not move a one-row launch; and a launch already past the SM
    count (b=128 x 8 KV-head CTAs) never split anyway, so the serial term
    cannot change what it does."""
    one_row = dict(q_tiles=1, heads_q=2, batch=1, kv_tiles=64, sm_count=148, ctas_per_tile=1, combine_rows=8)
    assert choose_split_kv(**one_row) == choose_split_kv(serial_combine=False, **one_row)
    full = dict(q_tiles=1, heads_q=8, batch=128, kv_tiles=64, sm_count=148, ctas_per_tile=1, combine_rows=16 * 32 * 128)
    assert choose_split_kv(**full) == choose_split_kv(serial_combine=True, **full) == 1
    # No combine runs at split 1, so the serial term never makes unsplit dearer.
    assert choose_split_kv(kv_tiles=1, serial_combine=True, **_SERIAL_Q16) == 1


@pytest.mark.host_only(100)
@requires_dsl
def test_serial_combine_threshold_matches_the_kernel_routing():
    """The model's S_q threshold must be the one sm100/split_combine routes
    on: ``SQ <= ROWS_PER_BLOCK // 2`` takes the decode form, everything above
    the serial one."""
    from cudnn.sdpa.fwd.kernels.sm100 import split_combine

    assert _SERIAL_COMBINE_MIN_SQ == split_combine.ROWS_PER_BLOCK // 2 + 1


# --- the d256 decode tile's own model ----------------------------------------
#
# sm100/d256_f16_swap_ab/kernel.py runs one cta_group::1 CTA per (KV-head group, batch,
# split) unit and is HBM-bound, so its split trades the device's idle SMs
# against the split path's second launch.  The model has TWO LINES, two fits of
# two sibling kernels: the Blackwell line (``device_cc=(10, 0)``: the B200 / B300
# fit, 148 SMs, the second launch at its device-side latency, the combine's
# decode / serial forms priced apart) and the cc 10.7 line (``device_cc=None``
# or (10, 7): the Rubin performance class's fit -- per-width stream rates, the
# wave term, the combine priced by the form its grid takes).  ``_decode_tile``
# reads the cc 10.7 line (the model's default), ``_blackwell_tile`` the Blackwell
# line; a cell measured on one line is pinned on that line, a statement that
# holds on both is pinned on both.  The shapes are Qwen3.5 32/2 (2 KV heads,
# packed 16:1) unless a cell says otherwise.
_LINES = {"blackwell": (10, 0), "rubin": None}


def _decode_tile(units, s_kv, sm_count=B200_SMS, **kw):
    return choose_decode_tile_split_kv(units=units, kv_tiles=-(-s_kv // 128), sm_count=sm_count, **kw)


def _blackwell_tile(units, s_kv, sm_count=B200_SMS, **kw):
    kw.setdefault("device_cc", (10, 0))
    return _decode_tile(units, s_kv, sm_count=sm_count, **kw)


@pytest.mark.host_only(100)
@pytest.mark.parametrize("line", sorted(_LINES))
def test_decode_tile_saturated_launch_never_splits(line):
    """256 units (b=128) already saturate HBM twice over, 128 once: the bytes
    do not change with the split, only the fixed costs, so neither regime
    splits -- on both lines."""
    cc = _LINES[line]
    for units in (128, 256):
        assert _decode_tile(units, 4096, device_cc=cc) == 1
        assert _decode_tile(units, 4096, device_cc=cc, launch_cost=0.0) == 1


@pytest.mark.host_only(100)
@pytest.mark.parametrize("q_tile", [16, 32, 64])
@pytest.mark.parametrize("units", [2, 16, 64, 128])
@pytest.mark.parametrize("grid", [None, (1, 24, 1), (4, 24, 4)], ids=["lean", "grid_b1", "grid_b4_sq4"])
def test_decode_tile_longer_kv_never_splits_less(units, q_tile, grid):
    """On tile-aligned KV lengths the cc 10.7 line's choice is monotone in the length and a member
    of the decode ladder (the powers of two plus the wave-filling 3 / 5 / 6 / 7: split_kv is a
    kernel-module cache key, so the ladder is a closed list), under the lean and the
    decode-grid combine forms alike."""
    from cudnn.sdpa.fwd.heuristics import decode_tile_split_candidates

    got = [_decode_tile(units, 128 << i, q_tile=q_tile, combine_grid=grid) for i in range(12)]
    assert all(a <= b for a, b in zip(got, got[1:])), got
    for i, s in enumerate(got):
        assert s in decode_tile_split_candidates(sm_count=B200_SMS, kv_tiles=1 << i), (i, s, got)


@pytest.mark.host_only(100)
@pytest.mark.parametrize("q_tile", [16, 32])
@pytest.mark.parametrize("units", [2, 16, 64, 128])
@pytest.mark.parametrize("serial", [False, True], ids=["decode_form", "serial_form"])
def test_decode_tile_longer_kv_never_splits_less_on_the_blackwell_line(units, q_tile, serial):
    """On tile-aligned KV lengths the Blackwell line's choice is monotone in the length and a
    power of two (its ladder is :func:`split_kv_candidates`), under either combine form."""
    got = [_blackwell_tile(units, 128 << i, q_tile=q_tile, serial_combine=serial) for i in range(12)]
    assert all(a <= b for a, b in zip(got, got[1:])), got
    assert all(s & (s - 1) == 0 for s in got), got


@pytest.mark.host_only(100)
def test_decode_tile_ladder_fills_the_machine_and_reaches_one_tile_per_cta():
    """The decode tile's own candidate list: the powers of two up to the device's (the shared
    ladder) PLUS the splits that fill a wave of SMs that no power of two fills -- 3 / 5 / 6 / 7
    -- and, unlike the prefill ladder, down to ONE KV tile per CTA (the tile handles any
    chunking, empty ranges included; a batch-1 step on a 4K cache measured its optimum at
    32 splits x 1 tile).  Bounded by the tile count, ascending, starting at 1."""
    from cudnn.sdpa.fwd.heuristics import _DECODE_TILE_ODD_SPLITS, decode_tile_split_candidates

    assert _DECODE_TILE_ODD_SPLITS == (3, 5, 6, 7)
    assert decode_tile_split_candidates(sm_count=212, kv_tiles=256) == [1, 2, 3, 4, 5, 6, 7, 8, 16, 32, 64, 128, 256]
    assert decode_tile_split_candidates(sm_count=148, kv_tiles=32) == [1, 2, 3, 4, 5, 6, 7, 8, 16, 32]
    assert decode_tile_split_candidates(sm_count=212, kv_tiles=4) == [1, 2, 3, 4]
    assert decode_tile_split_candidates(sm_count=212, kv_tiles=1) == [1]
    assert decode_tile_split_candidates(sm_count=0, kv_tiles=32) == [1] and decode_tile_split_candidates(sm_count=212, kv_tiles=0) == [1]
    for sm in (148, 152, 204, 212):
        lad = decode_tile_split_candidates(sm_count=sm, kv_tiles=1 << 12)
        assert lad == sorted(set(lad)) and lad[0] == 1 and lad[-1] == 256, (sm, lad)
        assert set(split_kv_candidates(sm_count=sm, kv_tiles=1 << 12)) <= set(lad)


@pytest.mark.host_only(100)
@pytest.mark.parametrize("units", [1, 2, 8])
def test_decode_tile_serial_combine_never_splits_more(units):
    """Pricing the serial walk can only lower the split, never raise it (the Blackwell line, which
    reads the flag; the cc 10.7 line prices its combine by the form the grid takes and does not)."""
    for s_kv in (2048, 8192, 32768, 131072):
        assert _blackwell_tile(units, s_kv, serial_combine=True) <= _blackwell_tile(units, s_kv)
        assert _decode_tile(units, s_kv, serial_combine=True) == _decode_tile(units, s_kv)


@pytest.mark.host_only(100)
@requires_dsl
def test_decode_combine_lean_blocks_is_the_combine_modules_own_grid():
    """The heuristics' reading of the lean combine grid (``decode_combine_lean_blocks``) is the kernel module's
    ``lean_grid_blocks`` -- the host twin of what ``_launch_combine`` computes -- over a grid of shapes, so the split
    model and the launch agree on which form a launch takes."""
    from cudnn.sdpa.fwd.heuristics import DECODE_COMBINE_LEAN_ROWS_PER_BLOCK, decode_combine_lean_blocks
    from cudnn.sdpa.fwd.kernels.sm100 import split_combine as comb

    assert DECODE_COMBINE_LEAN_ROWS_PER_BLOCK == comb.ROWS_PER_BLOCK
    for b in (1, 2, 3, 4, 32, 128):
        for h in (1, 4, 24, 32, 34):
            for s_q in (1, 2, 3, 4, 5, 8, 17, 1024):
                assert decode_combine_lean_blocks(b, h, s_q) == comb.lean_grid_blocks(b, h, s_q), (b, h, s_q)


@pytest.mark.host_only(100)
@pytest.mark.parametrize("line", sorted(_LINES))
def test_decode_tile_degenerate_inputs_do_not_split(line):
    cc = _LINES[line]
    assert choose_decode_tile_split_kv(units=0, kv_tiles=32, sm_count=B200_SMS, device_cc=cc) == 1
    assert choose_decode_tile_split_kv(units=64, kv_tiles=0, sm_count=B200_SMS, device_cc=cc) == 1
    assert choose_decode_tile_split_kv(units=64, kv_tiles=32, sm_count=0, device_cc=cc) == 1


@pytest.mark.host_only(100)
def test_decode_tile_lines_are_named_by_the_device_cc_and_the_row():
    """The line selector: cc 10.0 / 10.3 read the Blackwell fit, ``None`` and cc 10.7 the Rubin one; a ROW
    names its line by its arch (the Rubin f16 row cc 10.7, every other row the Blackwell line), so the
    ranked plans of a graph do not depend on the host device; the line's default eager charge is its own
    (the Blackwell line's device-side launch latency, the cc 10.7 row's charge)."""
    from cudnn.sdpa.fwd import heuristics as heur
    from cudnn.sdpa.fwd.engines import ENGINE_SPECS

    assert [heur._decode_tile_blackwell_line(cc) for cc in ((10, 0), (10, 3), (10, 7), None, (8, 0), (12, 0))] == [True, True, False, False, False, False]
    rows = {s.capabilities.sm_lo: heur.decode_tile_line_cc(s.capabilities) for s in ENGINE_SPECS}
    assert rows[107] == (10, 7) and rows[100] == (10, 0)
    assert (
        heur.decode_tile_split_launch_cost(next(s.capabilities for s in ENGINE_SPECS if s.capabilities.sm_lo == 107))
        == heur._DECODE_TILE_SPLIT_LAUNCH_COST_CC107
    )
    assert heur.decode_tile_split_launch_cost(next(s.capabilities for s in ENGINE_SPECS if s.capabilities.sm_lo == 100)) == heur._DECODE_TILE_SPLIT_LAUNCH_COST
    # the default charge is the line's: naming it changes nothing
    for units, s_kv in ((64, 4096), (64, 8192), (2, 2048), (2, 1024)):
        assert _blackwell_tile(units, s_kv) == _blackwell_tile(units, s_kv, launch_cost=heur._DECODE_TILE_SPLIT_LAUNCH_COST)
        assert _decode_tile(units, s_kv) == _decode_tile(units, s_kv, launch_cost=heur._DECODE_TILE_SPLIT_LAUNCH_COST_CC107)
        assert _decode_tile(units, s_kv, device_cc=(10, 7)) == _decode_tile(units, s_kv)


# --- a quantized O is a legal split target ---------------------------------
#
# The split kernels write HALF partials whatever the O dtype and the combine
# performs the only cast down to it, so nothing about an FP8 output makes the
# reduction narrower. Both the eligibility gate and the candidate generator
# used to decline it; these pin that they no longer do.


def _fp8_caps():
    from cudnn.sdpa.fwd.engines import ENGINE_SPECS

    return next(sp for sp in ENGINE_SPECS if sp.name == "sdpa_fwd_sm100_d128_fp8_multi_q").capabilities


def _fp8_facts(dtype_o, *, mx=False):
    import cudnn
    from cudnn.sdpa import graph_analyzer as ga

    return ga.SdpaGraphFacts(
        b=1,
        h_q=8,
        h_kv=1,
        s_q=512,
        s_kv=16384,
        d_qk=128,
        d_v=128,
        dtype=cudnn.data_type.FP8_E4M3,
        dtype_o=dtype_o,
        is_fp8=not mx,
        is_mxfp8=mx,
        device_sm_count=B200_SMS,
        device_cc=(10, 0),
    )


@pytest.mark.host_only(100)
@pytest.mark.parametrize("out_name", ["FP8_E4M3", "FP8_E5M2", "HALF", "BFLOAT16"])
@pytest.mark.parametrize("mx", [False, True], ids=["fp8", "mxfp8"])
def test_quantized_output_does_not_block_a_split(out_name, mx):
    """mismatch() must not decline split_kv on the O dtype alone."""
    import cudnn

    why = mismatch(_fp8_caps(), _fp8_facts(getattr(cudnn.data_type, out_name), mx=mx), SdpaFwdKnobs(split_kv=4)) or ""
    assert "split_kv" not in why, f"quantized O declined the split: {why}"


@pytest.mark.host_only(100)
@pytest.mark.parametrize("out_name", ["FP8_E4M3", "FP8_E5M2"])
def test_quantized_output_still_gets_split_candidates(out_name):
    """And the generator must actually PROPOSE one — passing the eligibility
    gate is not enough if the candidate list is still hard-coded to [1]."""
    import cudnn

    from cudnn.sdpa.fwd.heuristics import _split_points

    points = _split_points(_fp8_caps(), _fp8_facts(getattr(cudnn.data_type, out_name)), 128, 128, 2)
    assert points[0] > 1, f"a decode-shaped FP8-out graph got no split: {points}"
    assert points[-1] == 1, "no-split must remain reachable behind the chosen split"


@pytest.mark.host_only(100)
def test_quantized_and_half_outputs_choose_the_same_split():
    """The O dtype is not a performance input: partials are half either way, so
    the chooser must land on the same split for an FP8 and a bf16 output."""
    import cudnn

    from cudnn.sdpa.fwd.heuristics import _split_points

    caps = _fp8_caps()
    fp8 = _split_points(caps, _fp8_facts(cudnn.data_type.FP8_E4M3), 128, 128, 2)
    half = _split_points(caps, _fp8_facts(cudnn.data_type.BFLOAT16), 128, 128, 2)
    assert fp8 == half, f"O dtype moved the split choice: {fp8} vs {half}"


@pytest.mark.host_only(100)
@requires_dsl
@pytest.mark.parametrize("kind", ["dense", "ragged", "quantized"])
@pytest.mark.parametrize("stats", [False, True])
def test_every_combine_call_site_matches_the_compiled_arity(kind, stats):
    """Actual prepared frames must match each pointer host's runtime ABI.

    The fixture contains metadata and sentinel addresses only. Both compiled
    launch functions are intercepted; no CUDA operation receives these addresses.
    """
    import inspect
    from typing import get_origin

    import cutlass
    from cudnn.sdpa.fwd import prepared as prep
    from cudnn.sdpa.fwd.kernels.sm100 import split_combine
    from test_sdpa_prepared_geometry import _split_fixture

    host = {"dense": split_combine._host_ptr, "ragged": split_combine._host_ptr_ragged, "quantized": split_combine._host_ptr_quantized}[kind]
    params = [
        param
        for param in inspect.signature(host).parameters.values()
        if param.annotation is not cutlass.Constexpr and get_origin(param.annotation) is not cutlass.Constexpr
    ]
    signature = inspect.Signature(params)
    seen = []

    def check_frame(*args):
        assert len(args) == len(params), (kind, len(args), list(signature.parameters))
        signature.bind(*args)
        assert args[-1] == 17
        seen.append(args)

    spec, facts = _split_fixture(stats)
    spec.fn = lambda *args: None
    spec.combine = spec.combine._replace(fn=check_frame)
    if kind == "ragged":
        spec.ragged, spec.ragged_i64 = True, False
        spec.ragged_lse_head_major = False  # The fixture below declares token-major Stats.
        spec.total_q = spec.b * spec.s_q_max
        spec.ragged_divs = (spec.qh * spec.d_qk, spec.qh * spec.d_v, spec.qh)
        for i, role in enumerate(("ragged_q", "ragged_o", "ragged_lse")):
            if role != "ragged_lse" or stats:
                facts[role] = prep.BufferFacts(0x50000 + i * 0x1000, "int32", (2, 0), spec.b + 1, (spec.b + 1,), (1,))
        if stats:
            facts["lse"] = facts["lse"]._replace(shape=(spec.total_q, spec.qh), strides=(spec.qh, 1))
    if kind == "quantized":
        spec.quant = prep.QuantizedLaunchSpec(True, 65536)
        for role in ("q", "k", "v"):
            spec.expect[role] = "float8_e4m3fn"
            facts[role] = facts[role]._replace(dtype="float8_e4m3fn")
        for i, role in enumerate(prep._QUANT_ROLES):
            facts[role] = prep.BufferFacts(0x60000 + i * 0x1000, "float32", (2, 0), 1, (1,), (1,))
            spec.index[role + "_ptr"] = len(spec.template)
            spec.template.append(None)
        # All scalars are present, so execute_quantized needs no CUDA fill.
        assert binding_reference.execute_quantized(spec, facts, 0x100000, 17, 17)
    else:
        _, args = binding_reference.bind_dense_split(spec, facts, 0x100000, 17, 17)
        spec.combine.fn(*args)
    assert len(seen) == 1, "no prepared combine frame checked"


@pytest.mark.host_only(80)
def test_every_split_capable_sm100_kernel_has_the_slot():
    """A split-capable SM100 kernel either carries the o_partial_f32 slot, or the
    adapter must know it does not.

    _fp32_partial_split() is unconditional for SM100, so a kernel that wires
    make_split_helpers WITHOUT the slot gets handed an argument it never
    declares -- a launch-time arity error on whatever shape happens to split.
    That is exactly how the SM100 D512 MXFP8 body arrived: split-capable from the
    day it landed, written against the staged epilogue. Scanning the directory
    means the NEXT such kernel fails here instead of in production.

    A kernel without the slot is fine, provided _SLOTLESS_FLAVORS records it and
    the predicate excludes that flavor.
    """
    import pathlib

    from cudnn.sdpa.fwd import api_dsl

    # (mxfp8, d_shape) pairs the adapter deliberately keeps on half partials.
    _SLOTLESS_FLAVORS = {"d512_mxfp8_slice_recompute/kernel.py", "d512_mxfp8_retained_p/kernel.py"}

    kdir = pathlib.Path(api_dsl.__file__).parent / "kernels" / "sm100"
    assert kdir.is_dir(), f"kernel directory moved: {kdir}"

    offenders = []

    def has_slot(src: str) -> bool:
        if "\nEXPLICIT_ABI = True" in src:
            # explicit host entry: the slot is the o_partial_ptr parameter (the shared prologue
            # names o_partial_f32 in every host, so the source string is no evidence)
            sig = src[src.index("\ndef _host(") : src.index(") -> None:", src.index("\ndef _host("))]
            return "o_partial_ptr" in sig
        return "o_partial_f32" in src

    # Explicit implementations keep their body in <implementation>/kernel.py.
    for f in sorted([*kdir.glob("prefill_*.py"), *kdir.glob("*/kernel.py")]):
        src = f.read_text()
        name = f.relative_to(kdir).as_posix()
        if "make_split_helpers" not in src:
            continue  # not split-capable, nothing to carry
        if has_slot(src):
            continue  # wired
        if name in _SLOTLESS_FLAVORS:
            continue  # known, and excluded by _fp32_partial_split
        offenders.append(name)

    assert not offenders, (
        f"split-capable SM100 kernels with no o_partial_f32 slot: {offenders}. "
        "Either port the fp32 partial store into them, or exclude their flavor in "
        "api_dsl.SdpaFwdDsl._fp32_partial_split and list them in _SLOTLESS_FLAVORS."
    )

    # ...and the recorded exceptions must still be real, or this guard rots.
    for name in _SLOTLESS_FLAVORS:
        src = (kdir / name).read_text()
        assert "make_split_helpers" in src, f"{name}: no longer split-capable; drop it from _SLOTLESS_FLAVORS"
        assert not has_slot(src), f"{name}: now carries the slot; drop it from _SLOTLESS_FLAVORS and let the predicate return True"


@pytest.mark.host_only(100)
@pytest.mark.parametrize("min_tiles", [1, 2, 4])
def test_candidates_and_choice_respect_a_supplied_min_tiles(min_tiles):
    for kv_tiles in (1, 3, 16, 17, 512):
        assert all(kv_tiles // s >= min_tiles for s in split_kv_candidates(sm_count=188, kv_tiles=kv_tiles, min_tiles=min_tiles) if s > 1)
        s = choose_split_kv(q_tiles=1, heads_q=1, batch=1, kv_tiles=kv_tiles, sm_count=188, combine_rows=8, min_tiles=min_tiles, combine_floor=0.1)
        assert s == 1 or kv_tiles // s >= min_tiles


@pytest.mark.host_only(100)
@pytest.mark.parametrize(
    "device_cc", [None, (10, 7), (10, 0), (10, 3), (12, 0), (12, 1), (9, 0), (8, 0)], ids=lambda cc: "default" if cc is None else f"cc{cc[0]}_{cc[1]}"
)
def test_decode_combine_form_rule_holds_on_the_cc_10_7_line_only(device_cc):
    """``decode_combine_grid_selected`` / ``decode_combine_force_lean`` read the plan's DEVICE: the split-aware rule is the cc 10.7
    line's (measured on the Rubin performance class), so on cc 10.7 -- and on the model's default line, ``device_cc=None`` -- it
    answers the measured rule, while on EVERY other device (the Blackwell line, whose combine module's own forms are measured on
    B200 / B300 by their author, and any line the rule was never run on: SM120, Hopper, Ampere) it answers False and the adapter
    forces the module's own forms on every launch inside the kernel module's bound, and nothing outside it, where the module's
    entry is its own forms by construction.  The adapter's plan-time pin is pinned per line beside this
    (test_sdpa_prepared_geometry.py)."""
    from cudnn.sdpa.fwd import heuristics as heur

    def sel(*grid_and_split):
        return heur.decode_combine_grid_selected(*grid_and_split, device_cc=device_cc)

    def force(*grid_and_split):
        return heur.decode_combine_force_lean(*grid_and_split, device_cc=device_cc)

    rule_line = device_cc is None or tuple(device_cc) == (10, 7)
    # the small serving grid (B 1 x 24 heads x S_q 1 = 24 lean blocks, 24 rows): the rule takes the decode-grid kernel from split 8
    assert [sel(1, 24, 1, s) for s in (4, 8, 16, 32, 128)] == ([False, True, True, True, True] if rule_line else [False] * 5)
    assert [force(1, 24, 1, s) for s in (4, 8, 16, 32, 128)] == ([True, False, False, False, False] if rule_line else [True] * 5)
    # the B 4 x S_q 4 crossover (96 lean blocks, 384 rows): the rule takes the decode-grid kernel from split 32
    assert [sel(4, 24, 4, s) for s in (16, 32, 64)] == ([False, True, True] if rule_line else [False] * 3)
    assert [force(4, 24, 4, s) for s in (16, 32, 64)] == ([True, False, False] if rule_line else [True] * 3)
    # past the kernel module's bound (B 8 x 32 heads x S_q 1 = 256 lean blocks) nothing is selected or forced on any line
    assert not any(sel(8, 32, 1, s) or force(8, 32, 1, s) for s in (8, 32, 128))
    # ... and there the LEAN GROUP WALK (decode_combine_lean_walk_selected, the module's restored former lean kernel) serves
    # the launch on the cc 10.7 line -- the measured B 32 / B 128 x 24 heads cells at split 2-3 (768 / 3072 lean blocks), up to
    # the walk's up-front group (split 4: the measured regime; a deeper split keeps the module's own forms on every line) -- and
    # never inside the bound (the small grids keep the decode-grid kernel or the module's own forms) nor on any other line
    walk = lambda *grid_and_split: heur.decode_combine_lean_walk_selected(*grid_and_split, device_cc=device_cc)
    assert all(walk(8, 32, 1, s) is rule_line for s in (2, 3, 4))
    assert not any(walk(8, 32, 1, s) for s in (5, 8, 32, 128))
    assert heur.DECODE_COMBINE_LEAN_WALK_MAX_SPLIT == 4
    assert all(walk(*cell) is rule_line for cell in ((32, 24, 1, 2), (128, 24, 1, 2), (32, 24, 4, 3), (128, 24, 4, 2), (32, 32, 4, 3)))
    assert not any(walk(*grid, s) for grid in ((1, 24, 1), (4, 24, 4), (4, 32, 1)) for s in (2, 4, 8, 16, 32, 128))
    assert heur.DECODE_COMBINE_LEAN_WALK_MIN_LEAN_BLOCKS == heur.DECODE_COMBINE_MAX_LEAN_BLOCKS + 1


# --- per-tensor FP8 sinks and windows -----------------------------------------


def _fp8_sink_decode(device_cc, d=64, **kw):
    import cudnn
    from cudnn.sdpa import graph_analyzer as ga

    fields = dict(
        b=1,
        h_q=8,
        h_kv=1,
        s_q=1,
        s_kv=131072,
        d_qk=d,
        d_v=d,
        dtype=cudnn.data_type.FP8_E4M3,
        dtype_o=cudnn.data_type.FP8_E4M3,
        is_fp8=True,
        has_sink=True,
        device_sm_count=B200_SMS,
        device_cc=device_cc,
    )
    fields.update(kw)
    return ga.SdpaGraphFacts(**fields)


def _row_caps(name):
    """The row's policy domain (exact shapes not delegated), the capabilities the chooser plans with."""
    from cudnn.sdpa.fwd.engines import sm100_legacy_policy_spec

    return sm100_legacy_policy_spec(name).capabilities


@pytest.mark.host_only(100)
@pytest.mark.parametrize(
    "row,device_cc,d,proposes",
    [
        ("sdpa_fwd_prefill_sm100_fp8", (10, 0), 64, True),
        ("sdpa_fwd_prefill_sm100_fp8", (10, 3), 64, True),
        ("sdpa_fwd_prefill_sm107_fp8", (10, 7), 64, True),
        ("sdpa_fwd_prefill_sm120_fp8", (12, 0), 128, True),
        ("sdpa_fwd_prefill_sm120_fp8", (12, 0), 64, False),
    ],
)
def test_fp8_sink_split_is_proposed_where_mismatch_admits_it(row, device_cc, d, proposes):
    """A per-tensor FP8 sink folds once in the split combine wherever supports_quantized_split_sink admits the split (#1929, #2184);
    the chooser proposes it there and nowhere else. One request over a 128k cache at 8/1 is one packed unit on a 148-SM part."""
    from cudnn.sdpa.fwd.heuristics import _split_points

    caps = _row_caps(row)
    facts = _fp8_sink_decode(device_cc, d)
    points = _split_points(caps, facts, 128, 128, 1, 8)
    if not proposes:
        assert points == [1], points
        return
    assert points[0] > 1 and points[-1] == 1, points
    assert mismatch(caps, facts, SdpaFwdKnobs(tile_m=128, tile_n=128, cga=1, pack_gqa=True, split_kv=points[0])) is None


@pytest.mark.host_only(100)
def test_sm80_half_sink_split_is_proposed_over_the_whole_cache():
    """The SM80 half split folds a sink once in its combine (#2399), so the chooser proposes it for a sink graph over the whole cache
    as it does without one (study sm80_sink_split_20261128: one gpt-oss request over a 128k cache ran 4.4 ms unsplit on A100); a
    windowed sink graph keeps the unsplit plan. 8/1 over 131072 keys is one packed unit on a 108-SM part."""
    from dataclasses import replace

    import cudnn
    from cudnn.sdpa import graph_analyzer as ga
    from cudnn.sdpa.fwd.engines import ENGINE_SPECS
    from cudnn.sdpa.fwd.heuristics import _split_points

    caps = next(s for s in ENGINE_SPECS if s.name == "sdpa_fwd_sm80_f16_k_prefetch").capabilities
    facts = ga.SdpaGraphFacts(
        b=1,
        h_q=8,
        h_kv=1,
        s_q=1,
        s_kv=131072,
        d_qk=64,
        d_v=64,
        dtype=cudnn.data_type.BFLOAT16,
        has_sink=True,
        has_paged_kv=True,
        page_size=16,
        padded=True,
        device_sm_count=108,
        device_cc=(8, 0),
    )
    points = _split_points(caps, facts, 128, 64, 1, 8)
    assert points[0] > 1 and points[-1] == 1, points
    # The sink-free graph is a small launch, split by _sm80_small_grid_split instead of the paged model.
    assert _split_points(caps, replace(facts, has_sink=False), 128, 64, 1, 8)[0] > 1
    assert mismatch(caps, facts, SdpaFwdKnobs(pack_gqa=True, split_kv=points[0])) is None
    assert _split_points(caps, replace(facts, window_left=128, causal=True, bottom_right=True), 128, 64, 1, 8) == [1]


@pytest.mark.host_only(100)
def test_choose_split_kv_counts_ctas_per_sm_in_the_wave():
    """ctas_per_sm widens a wave, so an under-full launch splits at least as finely; the default keeps the shared model's answer."""
    constants = dict(cta_cost=1.0, combine_cost=0.0, combine_floor=0.0)
    for heads_q, batch, kv_tiles in ((8, 1, 2048), (8, 4, 512), (1, 64, 128), (8, 16, 2048)):
        kw = dict(q_tiles=1, heads_q=heads_q, batch=batch, kv_tiles=kv_tiles, sm_count=108, combine_rows=8 * heads_q * batch)
        assert choose_split_kv(**kw) == choose_split_kv(**kw, ctas_per_sm=1)
        one, two = choose_split_kv(**kw, **constants), choose_split_kv(**kw, **constants, ctas_per_sm=2)
        assert two >= one, (kw, one, two)


@pytest.mark.host_only(100)
def test_sm80_paged_decode_split_model_covers_its_fitted_domain(monkeypatch):
    """SM80 paged half decode up to _SM80_PAGED_DECODE_MAX_S_Q, d64 / d128, no window (sink or not) splits with its own constants
    (study sm80_paged_decode_split_fit_20261128, two CTAs per SM); a window, THD, a dense cache, d256, a longer query block and another
    row keep theirs. In the domain the split is at least the shared model's: the shared constants under-split it."""
    from dataclasses import replace

    import cudnn
    from cudnn.sdpa import graph_analyzer as ga
    from cudnn.sdpa.fwd import heuristics as H
    from cudnn.sdpa.fwd.engines import ENGINE_SPECS

    caps = next(s for s in ENGINE_SPECS if s.name == "sdpa_fwd_sm80_f16_k_prefetch").capabilities
    facts = ga.SdpaGraphFacts(
        b=1,
        h_q=64,
        h_kv=8,
        s_q=1,
        s_kv=131072,
        d_qk=64,
        d_v=64,
        dtype=cudnn.data_type.BFLOAT16,
        has_sink=True,
        has_paged_kv=True,
        page_size=16,
        padded=True,
        device_sm_count=108,
        device_cc=(8, 0),
    )
    for f in (facts, replace(facts, has_sink=False, d_qk=128, d_v=128), replace(facts, s_q=H._SM80_PAGED_DECODE_MAX_S_Q, causal=True, bottom_right=True)):
        assert H._split_model_overrides(caps, f, 128) == H._SM80_PAGED_DECODE_SPLIT
    outside = (
        replace(facts, window_left=128, causal=True, bottom_right=True),
        replace(facts, has_paged_kv=False, page_size=0),
        replace(facts, d_qk=256, d_v=256),
        replace(facts, s_q=H._SM80_PAGED_DECODE_MAX_S_Q + 1, causal=True, bottom_right=True),
        replace(facts, thd=True),
    )
    for f in outside:
        assert H._split_model_overrides(caps, f, 128) != H._SM80_PAGED_DECODE_SPLIT, f
    sm90 = H.sm100_legacy_policy_spec("sdpa_fwd_prefill_sm90").capabilities
    assert H._split_model_overrides(sm90, replace(facts, device_cc=(9, 0), device_sm_count=132), 128) != H._SM80_PAGED_DECODE_SPLIT
    fitted = H._split_points(caps, facts, 128, 64, 1, 8)[0]
    monkeypatch.setattr(H, "_split_model_overrides", lambda *a, **k: {})
    assert fitted >= H._split_points(caps, facts, 128, 64, 1, 8)[0] > 1


@pytest.mark.host_only(100)
def test_sm80_paged_thd_split_model_is_its_own_and_monotone_in_cache():
    """SM80 paged THD-Q prefill (_sm80_paged_thd_split) prices splits on A100 with its own constants, not the paged decode model's,
    and its split never shrinks as the cache grows. cc 8.9 / 8.6, untimed, keep the paged decode constants."""
    from dataclasses import replace
    from types import SimpleNamespace

    from cudnn import data_type
    from cudnn.sdpa import graph_analyzer as ga
    from cudnn.sdpa.fwd import heuristics as H
    from cudnn.sdpa.fwd.engines import ENGINE_SPECS

    caps = next(s for s in ENGINE_SPECS if s.name == "sdpa_fwd_sm80_f16_k_prefetch").capabilities
    b, h_q, h_kv, s_q, d = 4, 32, 4, 64, 128
    ragged = SimpleNamespace(get_data_type=lambda: data_type.INT64)
    o_t = SimpleNamespace(get_dim=lambda: (b, h_q, s_q, d), get_stride=lambda: (s_q * h_q * d, d, h_q * d, 1), get_data_type=lambda: data_type.BFLOAT16)
    o_t.ragged_offset, o_t.get_ragged_offset_multiplier = ragged, lambda: 1
    facts = ga.SdpaGraphFacts(
        b=b,
        h_q=h_q,
        h_kv=h_kv,
        s_q=s_q,
        s_kv=4096,
        d_qk=d,
        d_v=d,
        dtype=data_type.BFLOAT16,
        causal=True,
        bottom_right=True,
        has_paged_kv=True,
        page_size=16,
        padded=True,
        thd=True,
        o_t=o_t,
        device_sm_count=108,
        device_cc=(8, 0),
    )
    assert H._sm80_paged_thd_split(caps, facts)
    assert H._split_model_overrides(caps, facts, None) == H._SM80_PAGED_THD_SPLIT != H._SM80_PAGED_DECODE_SPLIT
    for cc, sms in (((8, 9), 142), ((8, 6), 84)):  # untimed parts keep the constants they ran before the A100 refit
        assert H._split_model_overrides(caps, replace(facts, device_cc=cc, device_sm_count=sms), None) == H._SM80_PAGED_DECODE_SPLIT
    splits = [H._split_points(caps, replace(facts, s_kv=kv), None, None, None, h_q // h_kv)[0] for kv in (256, 1024, 4096, 16384, 65536, 131072)]
    assert splits == sorted(splits) and splits[-1] > 1, splits


@pytest.mark.host_only(100)
def test_sm89_fp8_kv_paged_decode_takes_its_own_split_constants():
    """On cc 8.9, E4M3 paged K/V under half Q in the SM80 paged decode domain splits with its head width's _SM89_FP8_KV_PAGED_DECODE_SPLIT
    entry (D64 and D128 differ); half K/V there, E5M2 K/V, E4M3 K/V on cc 8.0, and a query block past the domain keep theirs."""
    from dataclasses import replace

    import cudnn
    from cudnn.sdpa import graph_analyzer as ga
    from cudnn.sdpa.fwd import heuristics as H
    from cudnn.sdpa.fwd.engines import ENGINE_SPECS

    caps = next(s for s in ENGINE_SPECS if s.name == "sdpa_fwd_sm80_f16_k_prefetch").capabilities
    facts = ga.SdpaGraphFacts(
        b=1,
        h_q=32,
        h_kv=8,
        s_q=1,
        s_kv=4096,
        d_qk=128,
        d_v=128,
        dtype=cudnn.data_type.BFLOAT16,
        kv_dtype=cudnn.data_type.FP8_E4M3,
        has_paged_kv=True,
        page_size=16,
        padded=True,
        device_sm_count=142,
        device_cc=(8, 9),
    )
    d64 = replace(facts, d_qk=64, d_v=64)
    assert H._split_model_overrides(caps, facts, 128) == H._SM89_FP8_KV_PAGED_DECODE_SPLIT[128]
    assert H._split_model_overrides(caps, d64, 128) == H._SM89_FP8_KV_PAGED_DECODE_SPLIT[64] != H._SM89_FP8_KV_PAGED_DECODE_SPLIT[128]
    for base in (facts, d64):
        for f in (
            replace(base, kv_dtype=cudnn.data_type.BFLOAT16),
            replace(base, kv_dtype=cudnn.data_type.FP8_E5M2),
            replace(base, device_cc=(8, 0), device_sm_count=108),
        ):
            assert H._split_model_overrides(caps, f, 128) == H._SM80_PAGED_DECODE_SPLIT, f
        past = replace(base, s_q=H._SM80_PAGED_DECODE_MAX_S_Q + 1, causal=True, bottom_right=True)
        assert H._split_model_overrides(caps, past, 128) not in H._SM89_FP8_KV_PAGED_DECODE_SPLIT.values()


@pytest.mark.cpu_only_test
def test_sm80_small_grid_split_fills_two_ctas_per_sm(monkeypatch):
    """A100 paged PackGQA decode on at most _SM80_SMALL_GRID_MAX_UNITS launch units splits to fill two CTAs per SM, bounded by
    _SM80_SMALL_GRID_MAX_SPLIT and the KV tiles, at a count that need not be a power of two, and the plan admits it; a batch of more
    than one sequence never splits less than the rule-free planner. A larger launch, a sink, a window, THD, another part and an
    unpacked graph keep the split the rule-free planner gives."""
    from dataclasses import replace

    import cudnn
    from cudnn.sdpa import graph_analyzer as ga
    from cudnn.sdpa.fwd import heuristics as H
    from cudnn.sdpa.fwd.engines import ENGINE_SPECS

    caps = next(s for s in ENGINE_SPECS if s.name == "sdpa_fwd_sm80_f16_k_prefetch").capabilities
    base = ga.SdpaGraphFacts(
        b=1,
        h_q=4,
        h_kv=1,
        s_q=2,
        s_kv=2252,
        d_qk=128,
        d_v=128,
        dtype=cudnn.data_type.BFLOAT16,
        causal=True,
        bottom_right=True,
        has_paged_kv=True,
        page_size=16,
        padded=True,
        device_sm_count=108,
        device_cc=(8, 0),
    )
    inside = [
        replace(base, b=b, h_q=4 * h_kv, h_kv=h_kv, s_q=s_q, s_kv=s_kv)
        for b, h_kv, s_q, s_kv in ((1, 1, 2, 2252), (4, 1, 2, 1629), (1, 2, 4, 131072), (2, 4, 8, 4096))
    ]
    counts = []
    for f in inside:
        pack_g = f.h_q // f.h_kv
        assert H._sm80_small_grid_split(caps, f, None, None, pack_g), f
        units, kv_tiles = H._sm80_small_grid_launch(f, None, None, pack_g)
        split = H._split_points(caps, f, None, None, 1, pack_g)[0]
        assert 1 < split <= min(H._SM80_SMALL_GRID_MAX_SPLIT, kv_tiles) and units * split <= 2 * f.device_sm_count, (f, split)
        assert units * split > f.device_sm_count or split in (H._SM80_SMALL_GRID_MAX_SPLIT, kv_tiles), (f, split)
        assert mismatch(caps, f, SdpaFwdKnobs(pack_gqa=True, split_kv=split)) is None
        counts.append(split)
    assert any(c & (c - 1) for c in counts), counts
    outside = (
        replace(base, b=16),
        replace(base, has_sink=True),
        replace(base, window_left=128),
        replace(base, thd=True),
        replace(base, device_cc=(8, 6), device_sm_count=84),
        replace(base, device_sm_count=56),
    )
    for f in outside:
        assert not H._sm80_small_grid_split(caps, f, None, None, 4), f
    assert not H._sm80_small_grid_split(caps, replace(base, h_q=4, h_kv=4), None, None, 1)
    rule = [H._split_points(caps, f, None, None, 1, 4) for f in outside]
    batched = [(f, H._split_points(caps, f, None, None, 1, f.h_q // f.h_kv)[0]) for f in inside if f.b > 1]
    assert batched
    monkeypatch.setattr(H, "_sm80_small_grid_split", lambda *a, **k: False)
    assert rule == [H._split_points(caps, f, None, None, 1, 4) for f in outside]
    for f, split in batched:
        assert split >= H._split_points(caps, f, None, None, 1, f.h_q // f.h_kv)[0], f


@pytest.mark.host_only(100)
@pytest.mark.L0
def test_rubin_half_d128_paged_decode_split_prices_partials_on_its_own_domain(monkeypatch):
    """cc 10.7 half d128 paged decode with dense Q (S_q <= 16, no window or sink, the timed part's SM count) prices partials with its
    own constants; a window, THD, d64, a longer query block, another SM count or a sink keep the shared ones. In the domain a small
    launch over a 16k cache splits past the shared model, and no split leaves a partition fewer than min_tiles KV tiles."""
    import cudnn
    from dataclasses import replace
    from cudnn.sdpa import graph_analyzer as ga
    from cudnn.sdpa.fwd import heuristics as H
    from cudnn.sdpa.fwd.engines import ENGINE_SPECS

    caps = next(s for s in ENGINE_SPECS if s.name == "sdpa_fwd_sm107_d128_multi_q").capabilities
    facts = ga.SdpaGraphFacts(
        b=1,
        h_q=10,
        h_kv=1,
        s_q=4,
        s_kv=16384,
        d_qk=128,
        d_v=128,
        dtype=cudnn.data_type.BFLOAT16,
        causal=True,
        bottom_right=True,
        has_paged_kv=True,
        page_size=16,
        padded=True,
        device_sm_count=212,
        device_cc=(10, 7),
    )
    for f in (facts, replace(facts, s_q=1, causal=False, bottom_right=False), replace(facts, s_q=H._SM107_DECODE_SPLIT_MAX_S_Q)):
        assert H._split_model_overrides(caps, f, 128) == H._SM107_DECODE_SPLIT
    outside = (
        replace(facts, window_left=1024),
        replace(facts, thd=True),
        replace(facts, d_qk=64, d_v=64),
        replace(facts, s_q=H._SM107_DECODE_SPLIT_MAX_S_Q + 1),
        replace(facts, device_sm_count=208),
        replace(facts, has_sink=True),
    )
    for f in outside:
        assert H._split_model_overrides(caps, f, 128) != H._SM107_DECODE_SPLIT, f
    shapes = [replace(facts, b=b, s_kv=s_kv) for b in (1, 2, 4, 8) for s_kv in (4096, 8192, 16384, 65536, 131072)]
    fitted = {f: H._split_points(caps, f, 128, 128, 1, 10)[0] or 1 for f in shapes}
    assert all(H._ceil_div(f.s_kv, 128) // s >= H._SM107_DECODE_SPLIT["min_tiles"] for f, s in fitted.items() if s > 1)
    monkeypatch.setattr(H, "_split_model_overrides", lambda *a, **k: {})
    shared = {f: H._split_points(caps, f, 128, 128, 1, 10)[0] or 1 for f in shapes}
    assert fitted[facts] > shared[facts] > 1, "a small launch over a 16k cache splits past the shared model's choice"


def _fp8_paged_d64_decode(device_cc=(10, 0), b=2, h_q=8, h_kv=2, s_q=1, s_kv=65536, window=None, sink=False, page=64, sm=B200_SMS, **kw):
    """Facts of a paged per-tensor FP8 D64 decode graph, spelled as the swap-AB split study (f12_sm100_fp8_d64_swap_split) timed it."""
    import cudnn
    from cudnn.sdpa import graph_analyzer as ga

    banded = window is not None or s_q > 1
    fields = dict(
        b=b,
        h_q=h_q,
        h_kv=h_kv,
        s_q=s_q,
        s_kv=s_kv,
        d_qk=64,
        d_v=64,
        dtype=cudnn.data_type.FP8_E4M3,
        dtype_o=cudnn.data_type.FP8_E4M3,
        is_fp8=True,
        causal=banded,
        bottom_right=banded,
        window_left=window,
        has_sink=sink,
        has_paged_kv=True,
        page_size=page,
        padded=True,
        device_cc=tuple(device_cc),
        device_sm_count=sm,
    )
    fields.update(kw)
    return ga.SdpaGraphFacts(**fields)


def _swap_ab_split(facts):
    """The split of the first swap-AB plan recommend() proposes (None when it proposes none)."""
    from cudnn.engines.manifest import MANIFEST
    from cudnn.sdpa.fwd import heuristics

    offered = next(fam for fam in MANIFEST if fam.name == "frost_sdpa_fwd").offered_ids()
    swap = offered["sdpa_fwd_sm100_d128_fp8_swap_ab"]
    return next((p.knobs.split_kv for p in heuristics.recommend("A", facts, offered) if p.engine_id == swap), None)


@pytest.mark.host_only(100)
def test_sm100_fp8_paged_d64_swap_split_model_covers_its_fitted_domain():
    """Paged per-tensor FP8 D64 decode with S_q x G within d64_paged_max_rows (32 on cc 10.0 / 10.3 with G dividing 8, else 8),
    window and sink or not, splits with the swap-AB constants; D128, more live rows, THD, a dense cache and another row keep
    theirs."""
    from dataclasses import replace

    from cudnn.sdpa.fwd import heuristics as H

    caps = _row_caps("sdpa_fwd_prefill_sm100_fp8")
    facts = _fp8_paged_d64_decode()

    def packed(f):
        return f.h_q // f.h_kv

    inside = (
        facts,
        replace(facts, device_cc=(10, 3)),
        replace(facts, has_sink=True, window_left=128, causal=True, bottom_right=True),
        replace(facts, h_q=8, h_kv=2, s_q=2, causal=True, bottom_right=True),
        replace(facts, h_q=16, h_kv=2),
        replace(facts, h_q=8, h_kv=8),
        replace(facts, h_q=16, h_kv=2, s_q=2, causal=True, bottom_right=True),
        replace(facts, h_q=16, h_kv=2, s_q=4, causal=True, bottom_right=True),
        replace(facts, h_q=16, h_kv=2, s_q=2, causal=True, bottom_right=True, device_cc=(10, 3)),
    )
    for f in inside:
        assert H._split_model_overrides(caps, f, 16, packed(f), 1) == H._SM100_FP8_D64_PAGED_SWAP_SPLIT, f
    outside = (
        replace(facts, d_qk=128, d_v=128),
        replace(facts, h_q=32, h_kv=2),
        replace(facts, h_q=16, h_kv=2, s_q=5, causal=True, bottom_right=True),
        replace(facts, h_q=6, h_kv=2, s_q=4, causal=True, bottom_right=True),
        replace(facts, thd=True),
        replace(facts, has_paged_kv=False, page_size=0),
    )
    for f in outside:
        assert H._split_model_overrides(caps, f, 16, packed(f), 1) != H._SM100_FP8_D64_PAGED_SWAP_SPLIT, f
    # Inside the facts domain, an unpacked GQA candidate resolves to multi-Q and keeps the shared model.
    for f in (facts, replace(facts, h_q=6, h_kv=2, s_q=2, causal=True, bottom_right=True)):
        assert H._split_model_overrides(caps, f, 128, 1, 1) != H._SM100_FP8_D64_PAGED_SWAP_SPLIT, f
    # cc 10.7 shares the model up to its eight-row D64 unit.
    sm107 = _row_caps("sdpa_fwd_prefill_sm107_fp8")
    rubin = replace(facts, device_cc=(10, 7))
    assert H._split_model_overrides(sm107, rubin, 16, 4, 1) == H._SM100_FP8_D64_PAGED_SWAP_SPLIT
    wide = replace(rubin, h_q=16, h_kv=2, s_q=2, causal=True, bottom_right=True)
    assert H._split_model_overrides(sm107, wide, 16, packed(wide), 1) != H._SM100_FP8_D64_PAGED_SWAP_SPLIT


@pytest.mark.host_only(100)
@pytest.mark.parametrize("device_cc", [(10, 0), (10, 3), (10, 7)])
def test_fp8_paged_d64_split_model_follows_the_in_launch_domain(device_cc):
    """A paged D64 swap-AB graph whose split can reduce inside the launch (half O; no sink, Amax or base-2 Stats) is priced by the
    swap-AB split model; an FP8 O, a sink, base-2 Stats or Amax keeps _SM100_FP8_D64_PAGED_SWAP_SPLIT."""
    from dataclasses import replace

    import cudnn
    from cudnn.sdpa.fwd import heuristics as H

    rubin = device_cc == (10, 7)
    caps = _row_caps("sdpa_fwd_prefill_sm107_fp8" if rubin else "sdpa_fwd_prefill_sm100_fp8")
    priced = H._sm107_fp8_swap_ab_unit if rubin else H._sm100_fp8_swap_ab_split
    half = _fp8_paged_d64_decode(device_cc, dtype_o=cudnn.data_type.BFLOAT16)
    assert priced(caps, half, 1, 4) and H._split_model_overrides(caps, half, 16, 4, 1) != H._SM100_FP8_D64_PAGED_SWAP_SPLIT
    for f in (_fp8_paged_d64_decode(device_cc), replace(half, has_sink=True), replace(half, has_stats_log2=True), replace(half, amax_o_t=object())):
        assert not priced(caps, f, 1, 4), f
        assert H._split_model_overrides(caps, f, 16, 4, 1) == H._SM100_FP8_D64_PAGED_SWAP_SPLIT, f


@pytest.mark.host_only(100)
@pytest.mark.parametrize("window", [None, 128])
@pytest.mark.parametrize("fp8_o", [False, True])
def test_fp8_d64_split_prices_the_top_left_band_the_kernel_walks(window, fp8_o, monkeypatch):
    """A top-left band (the analyzer's facts: not causal, a 383-key right bound) over a long cache, with or without a 128-key left
    window: one query of a G = 4 group fills two tokens of the D64 unit's eight-column Q box, and the kernel walks keys 0 to
    1 + 383, four 128-key tiles. The split model of either form prices that walk: the swap-AB model for a half O, the two-launch
    D64 model for an FP8 O."""
    import cudnn
    from cudnn.sdpa.fwd import heuristics as H

    facts = _fp8_paged_d64_decode(
        (10, 0),
        b=1,
        s_kv=16384,
        window=window,
        causal=False,
        bottom_right=False,
        right_band_widening=True,
        right_bound=383,
        dtype_o=cudnn.data_type.FP8_E4M3 if fp8_o else cudnn.data_type.BFLOAT16,
    )
    box_tokens = 8 // (facts.h_q // facts.h_kv)
    walked = (box_tokens - 1 + facts.right_bound) // 128 + 1
    seen = []
    swap_cost, shared = H.fp8_swap_ab_split_cost, H.choose_split_kv

    def record_swap(split, **kw):
        seen.append(kw["kv_tiles"])
        return swap_cost(split, **kw)

    def record_shared(**kw):
        if all(kw.get(k) == v for k, v in H._SM100_FP8_D64_PAGED_SWAP_SPLIT.items()):
            seen.append(kw["kv_tiles"])
        return shared(**kw)

    monkeypatch.setattr(H, "fp8_swap_ab_split_cost", record_swap)
    monkeypatch.setattr(H, "choose_split_kv", record_shared)
    assert _swap_ab_split(facts) is not None
    assert seen and set(seen) == {walked}, seen


@pytest.mark.host_only(100)
@pytest.mark.parametrize("device_cc", [(10, 0), (10, 3)])
def test_sm100_fp8_paged_swap_route_stays_in_its_split_domain(device_cc):
    """The automatic paged swap-AB route and its split model share one domain: logical D64 / V64 with the packed S_q x G
    within d64_paged_max_rows. Narrower widths pad to the same tile, and an unpacked GQA candidate can fit eight rows when the packed group does
    not; both keep the multi-Q route, so no swap-AB plan carries a split the model never priced."""
    from cudnn.engines.manifest import MANIFEST
    from cudnn.sdpa.fwd import heuristics

    offered = next(fam for fam in MANIFEST if fam.name == "frost_sdpa_fwd").offered_ids()
    swap = offered["sdpa_fwd_sm100_d128_fp8_swap_ab"]
    for window in (None, 128):
        assert heuristics.recommend("A", _fp8_paged_d64_decode(device_cc, window=window), offered)[0].engine_id == swap, window
        outside = [dict(d_qk=d_qk, d_v=d_v) for d_qk, d_v in ((32, 64), (64, 32), (48, 48), (16, 16))]
        outside.append(dict(h_q=6, h_kv=2, s_q=4, s_kv=16384, page=16))
        for kw in outside:
            plans = heuristics.recommend("A", _fp8_paged_d64_decode(device_cc, window=window, **kw), offered)
            assert plans and all(p.engine_id != swap for p in plans), (kw, window)
        for h_q, h_kv in ((8, 2), (8, 8)):
            facts = _fp8_paged_d64_decode(device_cc, window=window, h_q=h_q, h_kv=h_kv)
            for p in heuristics.recommend("A", facts, offered):
                if p.engine_id == swap:
                    assert p.knobs.pack_gqa or h_q == h_kv, (h_q, h_kv, window, p.knobs)


@pytest.mark.host_only(100)
@pytest.mark.parametrize("device_cc", [(10, 0), (10, 3)])
def test_sm100_fp8_paged_swap_split_prices_only_swap_ab_plans(device_cc, monkeypatch):
    """The swap-AB split constants reach only plans that resolve to the swap-AB body: perturbing them leaves every other
    plan's split unchanged (an unpacked multi-Q plan on the same facts included) and moves a swap-AB plan's."""
    from cudnn.engines.manifest import MANIFEST
    from cudnn.sdpa.fwd import heuristics as H

    offered = next(fam for fam in MANIFEST if fam.name == "frost_sdpa_fwd").offered_ids()
    swap = offered["sdpa_fwd_sm100_d128_fp8_swap_ab"]
    cells = [_fp8_paged_d64_decode(device_cc, h_q=6, h_kv=2, s_q=2, s_kv=16384, page=16, window=w) for w in (None, 128, 1024)]
    cells.append(_fp8_paged_d64_decode(device_cc))

    def plans():
        return [[(p.engine_id, p.knobs) for p in H.recommend("A", f, offered)] for f in cells]

    before = plans()
    monkeypatch.setattr(H, "_SM100_FP8_D64_PAGED_SWAP_SPLIT", dict(H._SM100_FP8_D64_PAGED_SWAP_SPLIT, cta_cost=1000.0, min_tiles=64))
    after = plans()
    assert [[k for e, k in c if e != swap] for c in before] == [[k for e, k in c if e != swap] for c in after]
    assert [k for e, k in before[-1] if e == swap] != [k for e, k in after[-1] if e == swap]


# Recorded split x reduction-form ladders of the paged FP8 swap-AB tile's D64, D128 and D256 flavors (GB200 and GB300, 152 SMs;
# VR200, 212 SMs): every cell's time in us at each split, "<split>" over two launches and "<split>c" in-launch (an MHA cell, whose
# default plan never takes the form, records the two launches only). One file per flavor (each cell names its "d"); the D128 file
# has the 16- and 32-column units first, then the 64-row body; the D64 file holds half-O graphs without a sink, some under a window
# or over 64-key pages, each timed at every split and form its chooser can return (a cell with a leg above 5% between-run CV is
# left out). FP8_SWAP_AB_SPLIT_COSTS serves cc 10.0 and 10.3 with one model and cc 10.7 with its own; the bounds
# (geomean per part, cell) sit above each capability's regret. The D64 bounds cover the cc 10.7 cells of more than two waves of
# units over a long cache (848 units, 16K-64K keys), which run unsplit at up to 1.44 of their fastest split.
_SWAP_SPLIT_FORM_LADDERS = (
    ("swap_split_ladders_sm100_fp8_d64_forms.json", 1.04, 1.45),
    ("swap_split_ladders_sm100_fp8_d128.json", 1.02, 1.12),
    ("swap_split_ladders_sm100_fp8_d256.json", 1.02, 1.2),
)


@pytest.mark.host_only(80)
@pytest.mark.parametrize("ladders,geomean_bound,cell_bound", _SWAP_SPLIT_FORM_LADDERS, ids=["d64", "d128", "d256"])
def test_sm100_fp8_swap_split_is_near_best_on_recorded_form_ladders(ladders, geomean_bound, cell_bound, monkeypatch):
    """The first FROST plan of a recorded cell runs the swap-AB tile at a timed split and reduction form within the bounds of
    the cell's best, and within the geomean bound per part."""
    import json
    import math
    from pathlib import Path

    from cudnn.engines.heuristics import is_backend_block
    from cudnn.engines.manifest import MANIFEST
    from cudnn.sdpa.fwd import engines
    from cudnn.sdpa.fwd import heuristics as H

    # The Rubin cells plan for cc 10.7 on any lane: model its compiler target, whatever the lane's DSL compiles.
    monkeypatch.setattr(engines, "cutedsl_arch_requirement_error", lambda cc: None)
    monkeypatch.setattr(engines, "cutedsl_compiler_requirement_error", lambda cc: None)

    offered = next(f for f in MANIFEST if f.name == "frost_sdpa_fwd").offered_ids()
    cells = json.loads((Path(__file__).parent / ladders).read_text())
    by_cc, over = {}, []
    for c in cells:
        facts = _fp8_paged_decode(dict(c, d=c.get("d", 128)))
        plan = next(p for p in H.recommend("A", facts, offered) if not is_backend_block(p))
        arch = "sm107" if tuple(c["cc"]) == (10, 7) else "sm100"
        assert plan.engine_id == offered[f"sdpa_fwd_{arch}_d128_fp8_swap_ab"], (c, plan)
        key = f"{plan.knobs.split_kv or 1}{'c' if plan.knobs.cluster_reduce else ''}"
        assert key in c["us"], (c, key)
        regret = c["us"][key] / min(c["us"].values())
        by_cc.setdefault(tuple(c["cc"]), []).append(regret)
        if regret > cell_bound:
            over.append((round(regret, 3), key, c))
    assert not over, over
    for cc, regrets in by_cc.items():
        geomean = math.exp(sum(map(math.log, regrets)) / len(regrets))
        assert geomean <= geomean_bound, (cc, geomean)


@pytest.mark.host_only(100)
@pytest.mark.parametrize("cc, sm", [((10, 0), 148), ((10, 3), 152), ((10, 7), 212)])
def test_fp8_d256_swap_ab_route_tile_and_residency(cc, sm, monkeypatch):
    """Paged D256 decode runs the swap-AB tile's D256 flavor on the unit its packed rows name (eight live columns up to 8 rows,
    sixteen up to 16, the 32-column unit up to 32; an explicit TILE_M of 16 or 32 past 16 rows), at two CTAs per SM only for a
    16-column launch past one wave. The route's first plan is admitted by the engine row; dense K/V, more than 32 rows, a
    window past eight rows and SWAP_AB=0 keep the single-Q body."""
    from dataclasses import replace

    from cudnn.engines.heuristics import is_backend_block
    from cudnn.engines.manifest import MANIFEST
    from cudnn.sdpa.fwd import engines
    from cudnn.sdpa.fwd import heuristics as H
    from cudnn.sdpa.fwd.kernels.sm100.d128_fp8_swap_ab.contract import d256_resident_ctas, d256_tile

    monkeypatch.setattr(engines, "cutedsl_arch_requirement_error", lambda c: None)
    monkeypatch.setattr(engines, "cutedsl_compiler_requirement_error", lambda c: None)
    assert [d256_tile(rows, 8, cc) for rows in (8, 16, 24, 32, 40)] == [(16, 8), (16, 16), (32, 16), (32, 16), None]
    assert [d256_tile(24, 8, cc, tile_m) for tile_m in (16, 32, 64)] == [(16, 16), (32, 16), None]
    assert d256_tile(8, 8, cc, 32) is None and d256_tile(16, 32, cc) is None
    assert [d256_resident_ctas(16, units, 2, sm) for units in (sm // 2, sm // 2 + 1)] == [1, 2]
    assert d256_resident_ctas(32, 4 * sm, 1, sm) == 1
    offered = next(f for f in MANIFEST if f.name == "frost_sdpa_fwd").offered_ids()
    swap = offered[f"sdpa_fwd_{'sm107' if cc == (10, 7) else 'sm100'}_d128_fp8_swap_ab"]

    def first(f):
        return next(p for p in H.recommend("A", f, offered) if not is_backend_block(p))

    for s_q, h_q, tile in ((1, 16, 16), (2, 16, 16), (4, 16, 32)):
        f = _fp8_paged_decode(dict(cc=cc, sm=sm, b=8, h_q=h_q, h_kv=2, s_q=s_q, s_kv=8192, d=256))
        plan = first(f)
        assert plan.engine_id == swap and plan.knobs.tile_m == tile, (s_q, plan)
        assert engines.mismatch(next(x for x in engines.ENGINE_SPECS if offered.get(x.name) == swap).capabilities, f, plan.knobs) is None
    declined = (
        _fp8_paged_decode(dict(cc=cc, sm=sm, b=8, h_q=32, h_kv=2, s_q=4, s_kv=8192, d=256)),
        _fp8_paged_decode(dict(cc=cc, sm=sm, b=8, h_q=16, h_kv=2, s_q=2, s_kv=8192, d=256, window=1023)),
        replace(_fp8_paged_decode(dict(cc=cc, sm=sm, b=8, h_q=16, h_kv=2, s_q=1, s_kv=8192, d=256)), has_paged_kv=False, page_size=0),
    )
    for f in declined:
        assert first(f).engine_id != swap, f
    f = _fp8_paged_decode(dict(cc=cc, sm=sm, b=8, h_q=16, h_kv=2, s_q=1, s_kv=8192, d=256))
    assert not H.fp8_d256_swap_ab_route(f, engines.SdpaFwdKnobs(pack_gqa=True, cga=1, swap_ab=0))


@pytest.mark.host_only(100)
@pytest.mark.parametrize("cc, sm", [((10, 0), 148), ((10, 3), 152), ((10, 7), 212)])
def test_fp8_d256_swap_split_past_one_wave_counts_the_built_residency(cc, sm, monkeypatch):
    """Up to one wave of units the D256 flavor's own split model prices its launch; one unit past it the shared model does, at
    the CTAs per SM the unit is built for (contract.d256_resident_ctas): two for a 16-column unit, one for a 32-column unit."""
    from cudnn.sdpa.fwd import heuristics as H
    from cudnn.sdpa.fwd.engines import ENGINE_SPECS
    from cudnn.sdpa.fwd.kernels.sm100.d128_fp8_swap_ab.contract import d256_resident_ctas

    caps = next(sp for sp in ENGINE_SPECS if sp.name == f"sdpa_fwd_{'sm107' if cc == (10, 7) else 'sm100'}_d128_fp8_swap_ab").capabilities
    shared, residency = H.choose_split_kv, []
    monkeypatch.setattr(H, "choose_split_kv", lambda **kw: residency.append(kw.get("ctas_per_sm", 1)) or shared(**kw))
    for s_q, tile in ((1, 16), (4, 32)):
        for units in (sm, sm + 2):
            residency.clear()
            facts = _fp8_paged_decode(dict(cc=cc, sm=sm, b=units // 2, h_q=16, h_kv=2, s_q=s_q, s_kv=8192, d=256))
            H._split_points(caps, facts, tile, 128, 1, 8)
            assert residency == ([] if units <= sm else [d256_resident_ctas(tile, units, 1, sm)]), (s_q, units, residency)
    assert d256_resident_ctas(16, sm + 2, 1, sm) == 2 and d256_resident_ctas(32, sm + 2, 1, sm) == 1


@pytest.mark.host_only(100)
@pytest.mark.parametrize("cc, sm", [((10, 0), 148), ((10, 3), 152), ((10, 7), 212)])
def test_fp8_d256_swap_ab_releases_its_dependent_grid_early_only_for_short_chunks(cc, sm, monkeypatch):
    """A one-wave D256 launch releases its dependent grid after the prologue only while each CTA streams at most PDL_WIDE_KEYS
    keys; D128 always. CUDNN_FRONTEND_DISABLE_PDL=1 turns off both the launch and the release."""
    from cudnn.frost import pdl
    from cudnn.sdpa.fwd import engines
    from cudnn.sdpa.fwd.kernels.sm100.d128_fp8_swap_ab.contract import PDL_WIDE_KEYS, pdl_fields

    knobs = engines.SdpaFwdKnobs(pack_gqa=True, cga=1, split_kv=2)
    cells = ((256, 2 * PDL_WIDE_KEYS, True), (256, 2 * PDL_WIDE_KEYS + 128, False), (128, 8 * PDL_WIDE_KEYS, True))
    monkeypatch.setattr(pdl, "_SEEN", set())
    monkeypatch.delenv(pdl.ENV_DISABLE, raising=False)
    for d, s_kv, early in cells:
        fields = pdl_fields(_fp8_paged_decode(dict(cc=cc, sm=sm, b=8, h_q=16, h_kv=2, s_q=1, s_kv=s_kv, d=d)), knobs, 8)
        assert fields["use_pdl"] and (fields["pdl_release_ctas"] == sm) == early, (d, s_kv, fields)
    monkeypatch.setenv(pdl.ENV_DISABLE, "1")
    for d, s_kv, _ in cells:
        fields = pdl_fields(_fp8_paged_decode(dict(cc=cc, sm=sm, b=8, h_q=16, h_kv=2, s_q=1, s_kv=s_kv, d=d)), knobs, 8)
        assert fields == dict(use_pdl=False, pdl_release_ctas=0), (d, s_kv, fields)


@pytest.mark.host_only(100)
@pytest.mark.parametrize("device_cc", [(10, 0), (10, 3)])
def test_sm100_fp8_d128_swap_split_counts_the_keys_it_walks(device_cc):
    """The swap-AB split prices the keys a unit walks: a top-left diagonal or band that stops short of the cache and a window
    never split deeper than the full cache, a longer cache never splits less, and a walk of one KV tile does not split."""
    from dataclasses import replace

    prev = 1
    for s_kv in (4096, 16384, 65536):
        full = _fp8_paged_decode(dict(cc=device_cc, b=1, h_q=8, h_kv=1, s_q=1, s_kv=s_kv, d=128, sm=152))
        split = _swap_ab_split(full)
        assert split is not None and split >= prev, (s_kv, split, prev)
        prev = split
        clipped = (
            replace(full, causal=True, bottom_right=False),
            replace(full, right_band_widening=True, right_bound=1),
            replace(full, causal=True, bottom_right=True, window_left=1024),
        )
        for f in clipped:
            assert _swap_ab_split(f) <= split, (s_kv, f.causal, f.bottom_right, f.window_left)
        assert _swap_ab_split(clipped[0]) == 1, s_kv


@pytest.mark.host_only(100)
def test_sm100_fp8_swap_ab_split_cost_orders_by_its_terms():
    """The swap-AB split model's cost grows with the CTAs an SM runs in turn and with the reduction it adds: on every tile an
    in-launch split costs less than the same split over two launches, a deeper split of a launch of whole waves costs more,
    and an unsplit launch pays no reduction."""
    from cudnn.sdpa.fwd import heuristics as H
    from cudnn.sdpa.fwd.heuristics import fp8_swap_ab_split_cost

    for (q_tile, live, flavor), costs in ((key, c) for c in H.FP8_SWAP_AB_SPLIT_COSTS.values() for key in c.tiles):
        geometry = dict(costs=costs, kv_tiles=128, q_tile=q_tile, live=live, sm_count=152, flavor=flavor)
        for split in (2, 4, 8, 16):
            fold, combine = (fp8_swap_ab_split_cost(split, units=4, in_launch=f, **geometry) for f in (True, False))
            assert fold < combine, (q_tile, split)
        assert fp8_swap_ab_split_cost(1, units=4, in_launch=True, **geometry) == fp8_swap_ab_split_cost(1, units=4, in_launch=False, **geometry)
        full = [fp8_swap_ab_split_cost(s, units=2 * 152, in_launch=False, **geometry) for s in (1, 2, 4, 8)]
        assert full == sorted(full), (q_tile, full)
        if costs.tiles[(q_tile, live, flavor)].partial_bytes_per_us:
            # The combine reads d_v-wide partials; the in-launch fold reads none.
            narrow, wide = (fp8_swap_ab_split_cost(4, units=4, in_launch=False, d_v=d_v, **geometry) for d_v in (96, 128))
            assert narrow < wide, (q_tile, narrow, wide)
            folds = {fp8_swap_ab_split_cost(4, units=4, in_launch=True, d_v=d_v, **geometry) for d_v in (96, 128)}
            assert len(folds) == 1, (q_tile, folds)


_BODY64_PARTS = [((10, 0), 152), ((10, 3), 152), ((10, 7), 212)]


def _body64_split(cc, sm, b, s_kv):
    """The first FROST plan's split for a 40-row paged FP8 D128 decode (8 / 1 heads, 5 tokens: the 64-row body, b units)."""
    from cudnn.engines.heuristics import is_backend_block
    from cudnn.engines.manifest import MANIFEST
    from cudnn.sdpa.fwd import heuristics as H

    offered = next(f for f in MANIFEST if f.name == "frost_sdpa_fwd").offered_ids()
    facts = _fp8_paged_decode(dict(cc=cc, sm=sm, b=b, h_q=8, h_kv=1, s_q=5, s_kv=s_kv, d=128))
    plan = next(p for p in H.recommend("A", facts, offered) if not is_backend_block(p))
    assert plan.knobs.tile_m == 64, plan
    return plan.knobs.split_kv or 1


def _with_body64_entry(monkeypatch, cc, **change):
    """Replace one field of capability ``cc``'s 64-row entry in the swap-AB split model."""
    from cudnn.sdpa.fwd import heuristics as H

    costs = H.fp8_swap_ab_split_costs(cc)
    tiles = {**costs.tiles, (64, 16, 128): costs.tiles[(64, 16, 128)]._replace(**change)}
    monkeypatch.setitem(H.FP8_SWAP_AB_SPLIT_COSTS, H.fp8_swap_ab_line(cc), costs._replace(tiles=tiles))


@pytest.mark.host_only(100)
@pytest.mark.parametrize("cc, sm", _BODY64_PARTS)
def test_fp8_d128_body64_split_model_prices_its_fitted_domain(cc, sm, monkeypatch):
    """The 64-row entry prices launches inside the domain it was fitted on (up to one wave of units, a walk of up to
    max_kv_tiles KV tiles): changing it moves the split of a launch at either edge and leaves a launch one unit or one KV tile
    past it on the shared model."""
    from cudnn.sdpa.fwd import engines
    from cudnn.sdpa.fwd import heuristics as H

    monkeypatch.setattr(engines, "cutedsl_arch_requirement_error", lambda c: None)
    monkeypatch.setattr(engines, "cutedsl_compiler_requirement_error", lambda c: None)
    longest = H.fp8_swap_ab_split_costs(cc).tiles[(64, 16, 128)].max_kv_tiles * 128
    cells = [(sm, 16384), (sm + 1, 16384), (sm, longest), (sm, longest + 128)]
    before = [_body64_split(cc, sm, b, s_kv) for b, s_kv in cells]
    _with_body64_entry(monkeypatch, cc, shared=0.25)
    after = [_body64_split(cc, sm, b, s_kv) for b, s_kv in cells]
    moved = [a != b for a, b in zip(after, before)]
    assert moved == [True, False, True, False], (cells, before, after)


@pytest.mark.host_only(100)
@pytest.mark.parametrize("cc, sm", _BODY64_PARTS)
def test_fp8_d128_body64_two_launch_chunks_keep_the_thinnest(cc, sm, monkeypatch):
    """Past the in-launch range a 64-row split keeps at least the entry's thinnest chunk of KV tiles, a rule that binds on a
    long cache: without it the split goes deeper."""
    from cudnn.sdpa.fwd import engines
    from cudnn.sdpa.fwd import heuristics as H
    from cudnn.sdpa.fwd.kernels.sm100.d128_fp8_swap_ab.contract import CLUSTER_REDUCE_SPLITS

    monkeypatch.setattr(engines, "cutedsl_arch_requirement_error", lambda c: None)
    monkeypatch.setattr(engines, "cutedsl_compiler_requirement_error", lambda c: None)
    s_kv = 65536
    thinnest = H.fp8_swap_ab_split_costs(cc).tiles[(64, 16, 128)].min_chunk_tiles
    kept = _body64_split(cc, sm, 1, s_kv)
    assert kept <= CLUSTER_REDUCE_SPLITS[1] or s_kv // 128 // kept >= thinnest, kept
    _with_body64_entry(monkeypatch, cc, min_chunk_tiles=1)
    assert _body64_split(cc, sm, 1, s_kv) > kept


@pytest.mark.host_only(100)
@pytest.mark.parametrize("cc, sm", _BODY64_PARTS)
def test_fp8_d128_body64_split_model_reads_the_graph_v_width(cc, sm, monkeypatch):
    """The split model prices a 64-row launch with the graph's V width, which sets the partials a two-launch combine reads."""
    from cudnn.engines.heuristics import is_backend_block
    from cudnn.engines.manifest import MANIFEST
    from cudnn.sdpa.fwd import engines
    from cudnn.sdpa.fwd import heuristics as H

    monkeypatch.setattr(engines, "cutedsl_arch_requirement_error", lambda c: None)
    monkeypatch.setattr(engines, "cutedsl_compiler_requirement_error", lambda c: None)
    priced = H.fp8_swap_ab_split_cost
    widths = set()

    def spy(split, **kw):
        widths.add(kw.get("d_v"))
        return priced(split, **kw)

    monkeypatch.setattr(H, "fp8_swap_ab_split_cost", spy)
    offered = next(f for f in MANIFEST if f.name == "frost_sdpa_fwd").offered_ids()
    facts = _fp8_paged_decode(dict(cc=cc, sm=sm, b=6, h_q=8, h_kv=1, s_q=5, s_kv=65536, d=128, d_v=96))
    plan = next(p for p in H.recommend("A", facts, offered) if not is_backend_block(p))
    assert plan.knobs.tile_m == 64 and widths == {96}, (plan.knobs, widths)


@pytest.mark.host_only(100)
@pytest.mark.parametrize("device_cc", [(10, 0), (10, 3)])
def test_sm100_fp8_paged_d64_swap_split_counts_the_window(device_cc):
    """The swap-AB tile splits the window-clipped KV range of its S_q live tokens, so a windowed graph's split is bounded by
    those tiles, not the cache's nor a whole Q tile's (MHA included), and a windowed sink graph splits there like any other
    (the combine folds the sink once)."""
    from cudnn.sdpa.fwd import heuristics as H

    for sink in (False, True):
        for window in (128, 1024):
            for heads in (dict(), dict(h_q=8, h_kv=8, b=8, s_kv=16384, page=16), dict(h_q=8, h_kv=8, b=8, s_q=2, s_kv=16384, page=16)):
                f = _fp8_paged_d64_decode(device_cc, window=window, sink=sink, **heads)
                split = _swap_ab_split(f)
                tiles = H._swa_kv_tiles(f, token_span=f.s_q, tile_n=128)
                assert split is not None and split * H._SM100_FP8_D64_PAGED_SWAP_SPLIT["min_tiles"] <= max(tiles, 1), (sink, window, heads, split, tiles)
        assert _swap_ab_split(_fp8_paged_d64_decode(device_cc, window=1024, sink=sink)) > 1, sink


# Recorded swap-AB split ladders (study f12_sm100_fp8_d64_swap_split pass B, train grid, B200 and B300 x86_64): every cell's
# kernel time in us at each split the chooser can return. Bounds sit above the fitted regret (geomean 1.010, worst 1.16).
_SWAP_SPLIT_LADDERS = "swap_split_ladders_sm100_fp8_d64.json"
_SWAP_SPLIT_GEOMEAN_BOUND = 1.03
_SWAP_SPLIT_CELL_BOUND = 1.25


@pytest.mark.host_only(80)
def test_sm100_fp8_paged_d64_swap_split_is_near_best_on_recorded_ladders():
    import json
    import math
    from pathlib import Path

    cells = json.loads((Path(__file__).parent / _SWAP_SPLIT_LADDERS).read_text())
    by_cc, over = {}, []
    for c in cells:
        f = _fp8_paged_d64_decode(
            c["cc"], b=c["b"], h_q=c["h_q"], h_kv=c["h_kv"], s_q=c["s_q"], s_kv=c["s_kv"], window=c["window"], sink=c["sink"], page=c["page"], sm=c["sm"]
        )
        split = _swap_ab_split(f)
        ladder = {int(k): v for k, v in c["us"].items()}
        assert split in ladder, (c, split)
        regret = ladder[split] / min(ladder.values())
        by_cc.setdefault(tuple(c["cc"]), []).append(regret)
        if regret > _SWAP_SPLIT_CELL_BOUND:
            over.append((round(regret, 3), split, c))
    assert not over, over
    for cc, regrets in by_cc.items():
        geomean = math.exp(sum(map(math.log, regrets)) / len(regrets))
        assert geomean <= _SWAP_SPLIT_GEOMEAN_BOUND, (cc, geomean)


def _fp8_paged_decode(c):
    """Facts of FlashInfer's paged per-tensor FP8 decode graph (page 16 unless recorded, bf16 O; bottom-right causal past S_q 1 or
    under a recorded window) for a recorded cell."""
    import cudnn
    from cudnn.sdpa.graph_analyzer import SdpaGraphFacts

    banded = c["s_q"] > 1 or c.get("window") is not None
    return SdpaGraphFacts(
        b=c["b"], h_q=c["h_q"], h_kv=c["h_kv"], s_q=c["s_q"], s_kv=c["s_kv"], d_qk=c["d"], d_v=c.get("d_v", c["d"]), dtype=cudnn.data_type.FP8_E4M3,
        is_fp8=True, dtype_o=cudnn.data_type.BFLOAT16, causal=banded, bottom_right=banded, has_paged_kv=True, page_size=c.get("page", 16),
        padded=True, device_cc=tuple(c["cc"]), device_sm_count=c.get("sm", B200_SMS), window_left=c.get("window"),
    )  # fmt: skip


def _first_fp8_decode_key(facts):
    """(body, pack_gqa, split_kv, cga, sched_policy) of the first FROST plan recommend() proposes."""
    from cudnn.engines.heuristics import is_backend_block
    from cudnn.engines.manifest import MANIFEST
    from cudnn.sdpa.fwd import heuristics as H

    offered = next(f for f in MANIFEST if f.name == "frost_sdpa_fwd").offered_ids()
    k = next(p for p in H.recommend("A", facts, offered) if not is_backend_block(p)).knobs
    body = type(H.select_sm100_small_fp8_geometry(facts, k)).__module__.split(".")[-2].split("fp8_")[-1]
    return f"{body}/{int(bool(k.pack_gqa))}/{k.split_kv or 1}/{k.cga or 1}/{0 if body == 'swap_ab' else k.sched_policy or 0}"


@pytest.mark.host_only(100)
@pytest.mark.parametrize("device_cc", [(10, 0), (10, 3)])
def test_sm100_fp8_paged_decode_split_model_covers_dual_kv_and_multi_q_only(device_cc):
    """The FP8 decode split constants price dual-KV / multi-Q candidates only: never a swap-AB tile (its own models), a window or a sink."""
    from dataclasses import replace

    from cudnn.sdpa.fwd import heuristics as H

    caps = _row_caps("sdpa_fwd_prefill_sm100_fp8")
    d128 = _fp8_paged_decode(dict(cc=device_cc, b=8, h_q=32, h_kv=8, s_q=1, s_kv=1024, d=128))
    on_swap_ab = H._sm100_fp8_swap_ab_split(caps, d128, 1, 4)
    assert H._sm100_fp8_paged_decode_split(caps, d128, 4, 1) is (not on_swap_ab)
    assert H._sm100_fp8_paged_decode_split(caps, d128, 1, 2)
    assert not H._sm100_fp8_paged_decode_split(caps, replace(d128, window_left=256, causal=True, bottom_right=True), 1, 2)
    assert not H._sm100_fp8_paged_decode_split(caps, replace(d128, has_sink=True), 1, 2)
    d64 = _fp8_paged_decode(dict(cc=device_cc, b=8, h_q=32, h_kv=4, s_q=1, s_kv=1024, d=64))
    assert H._fp8_paged_d64_swap_ab(caps, d64, 8, 1) and not H._sm100_fp8_paged_decode_split(caps, d64, 8, 1)
    assert H._split_model_overrides(caps, d128, 128, 1, 2) == H._SM100_FP8_DECODE_SPLIT


@pytest.mark.host_only(100)
@pytest.mark.parametrize("device_cc", [(10, 0), (10, 3)])
@pytest.mark.parametrize("s_q", [1, 4])
def test_sm100_fp8_decode_split_keeps_clipped_top_left_prefixes_on_the_previous_model(device_cc, s_q, monkeypatch):
    """A top-left band that stops short of the cache walks s_q + right keys, not the s_kv the FP8 decode fit charged: it keeps the
    previous split choice. Bands that reach the last key, and bottom-right causal, stay in the fitted domain."""
    from dataclasses import replace

    from cudnn.sdpa.fwd import heuristics as H

    caps = _row_caps("sdpa_fwd_prefill_sm100_fp8")
    full = replace(_fp8_paged_decode(dict(cc=device_cc, b=1, h_q=8, h_kv=1, s_q=s_q, s_kv=8192, d=128)), causal=False, bottom_right=False)
    top_left = replace(full, causal=True, right_bound=0)
    right_1 = replace(full, right_bound=1, right_band_widening=True)
    for clipped in (top_left, right_1):
        assert not H._sm100_fp8_paged_decode_split(caps, clipped, 1, 2)
    chosen = {name: _first_fp8_decode_key(f) for name, f in (("top_left", top_left), ("right_1", right_1))}
    monkeypatch.setattr(H, "_sm100_fp8_paged_decode_split", lambda *a: False)
    assert chosen == {name: _first_fp8_decode_key(f) for name, f in (("top_left", top_left), ("right_1", right_1))}
    monkeypatch.undo()
    for reaching in (
        replace(full, causal=True, bottom_right=True, right_bound=0),
        replace(top_left, s_kv=s_q),
        replace(right_1, s_kv=s_q + 1),
    ):
        assert H._sm100_fp8_paged_decode_split(caps, reaching, 1, 2)


@pytest.mark.host_only(100)
def test_mxfp8_sink_keeps_the_unsplit_plan():
    from dataclasses import replace

    from cudnn.sdpa.fwd.heuristics import _split_points

    facts = replace(_fp8_sink_decode((10, 0)), is_fp8=False, is_mxfp8=True)
    assert _split_points(_row_caps("sdpa_fwd_prefill_sm100_mxfp8"), facts, 128, 128, 1, 8) == [1]


@pytest.mark.host_only(100)
def test_windowed_fp8_sink_keeps_the_unsplit_plan():
    """Only a full-cache FP8 sink graph splits: a windowed sink graph keeps the unsplit plan, whose splits are unmeasured
    (sm100_fp8_sink_split_20261126)."""
    from dataclasses import replace

    from cudnn.sdpa.fwd.heuristics import _split_points

    caps = _row_caps("sdpa_fwd_prefill_sm100_fp8")
    full = _fp8_sink_decode((10, 0))
    windowed = replace(full, window_left=128, causal=True, bottom_right=True)
    assert _split_points(caps, full, 128, 128, 1, 8)[0] > 1
    assert _split_points(caps, windowed, 128, 128, 1, 8) == [1]


@pytest.mark.host_only(100)
@pytest.mark.parametrize("d, short_walk_rule", [(64, True), (128, True), (256, False)])
def test_fp8_short_window_walk_unsplit_rule_covers_only_the_small_head_bodies(d, short_walk_rule):
    """The short-walk unsplit exception is measured on the D64 / D128 bodies only; wider FP8 flavors keep the wave rule alone."""
    from cudnn.sdpa.fwd.heuristics import _sm100_fp8_window_unsplit

    caps = _row_caps("sdpa_fwd_prefill_sm100_fp8")
    facts = _fp8_sink_decode((10, 0), d=d, has_sink=False, window_left=256, causal=True, bottom_right=True)
    assert _sm100_fp8_window_unsplit(caps, facts, 128, 128, 1, 8) is short_walk_rule


# SM100 / SM103 per-tensor FP8 paged decode (page 16, bf16 O, bottom-right causal): the timed plans of a cell, keyed
# (body, pack_gqa, split_kv, cga, sched_policy), in us of CUDA-graph replay (cuDNN 9.30; B200 148 SMs, or the cell's ``sms``:
# GB300 152; swap-AB ignores sched). One cell per chooser: the window-clipped split model, the short-walk unsplit rule, NATURAL
# under a window, swap-AB residency, the windowed split's units cutoff, the B200 unpacked swap-AB lead, and the cc 10.3 swap-AB
# split over groups that divide the tile and groups that pack whole, single-token and MTP.
_FP8_DECODE_NEAR_BEST = 1.10
_FP8_DECODE_CELLS = (
    ((10, 3), dict(d=64, h_q=16, h_kv=2, window=2048, b=1, s_q=4, s_kv=131072, sms=152),
     {("swap_ab", 1, 8, 1, 0): 8.0, ("swap_ab", 1, 4, 1, 0): 9.2, ("swap_ab", 1, 16, 1, 0): 9.5, ("swap_ab", 1, 2, 1, 0): 11.0,
      ("multi_q", 1, 8, 1, 0): 11.8, ("swap_ab", 1, 32, 1, 0): 11.8, ("multi_q", 1, 16, 1, 0): 13.1, ("swap_ab", 1, 1, 1, 0): 13.5,
      ("multi_q", 1, 4, 1, 0): 13.5, ("multi_q", 0, 4, 1, 0): 14.6, ("multi_q", 0, 8, 1, 0): 15.1, ("swap_ab", 1, 64, 1, 0): 15.4,
      ("multi_q", 1, 2, 1, 0): 17.4, ("multi_q", 0, 2, 1, 0): 18.0, ("multi_q", 0, 16, 1, 0): 18.6, ("multi_q", 1, 64, 1, 0): 19.4,
      ("multi_q", 1, 1, 1, 0): 22.3, ("multi_q", 1, 1, 1, 1): 22.3, ("multi_q", 0, 32, 1, 0): 22.7, ("multi_q", 0, 1, 1, 0): 23.1,
      ("multi_q", 1, 1, 1, 2): 23.2, ("multi_q", 0, 64, 1, 0): 31.8}),
    ((10, 3), dict(d=128, h_q=16, h_kv=2, window=256, b=2, s_q=2, s_kv=131072, sms=152),
     {("swap_ab", 0, 1, 1, 0): 6.2, ("swap_ab", 1, 8, 1, 0): 6.2, ("swap_ab", 1, 4, 1, 0): 6.2, ("swap_ab", 1, 1, 1, 0): 6.2,
      ("swap_ab", 1, 16, 1, 0): 6.2, ("swap_ab", 1, 2, 1, 0): 6.8, ("swap_ab", 0, 4, 1, 0): 7.2, ("swap_ab", 0, 2, 1, 0): 8.3,
      ("swap_ab", 0, 8, 1, 0): 9.3, ("dual_kv", 1, 1, 1, 0): 9.3, ("dual_kv", 1, 1, 1, 1): 9.3, ("dual_kv", 1, 1, 1, 2): 10.3,
      ("swap_ab", 1, 32, 1, 0): 11.3, ("multi_q", 1, 1, 2, 0): 11.3, ("swap_ab", 0, 16, 1, 0): 11.3, ("dual_kv", 1, 4, 1, 0): 11.3,
      ("dual_kv", 1, 8, 1, 0): 11.4, ("dual_kv", 1, 2, 1, 0): 11.8, ("dual_kv", 1, 16, 1, 0): 12.4, ("swap_ab", 1, 64, 1, 0): 14.4,
      ("dual_kv", 1, 32, 1, 0): 15.4, ("swap_ab", 0, 32, 1, 0): 16.5, ("dual_kv", 1, 64, 1, 0): 20.4, ("swap_ab", 0, 64, 1, 0): 25.7}),
    ((10, 3), dict(d=128, h_q=8, h_kv=4, window=1024, b=64, s_q=2, s_kv=131072, sms=152),
     {("swap_ab", 1, 1, 1, 0): 12.5, ("swap_ab", 1, 2, 1, 0): 16.6, ("swap_ab", 1, 4, 1, 0): 24.7, ("dual_kv", 1, 1, 1, 0): 26.9,
      ("dual_kv", 1, 1, 1, 1): 28.8, ("dual_kv", 1, 1, 1, 2): 30.5, ("swap_ab", 1, 8, 1, 0): 34.7, ("dual_kv", 1, 2, 1, 0): 39.1,
      ("swap_ab", 1, 16, 1, 0): 49.3, ("dual_kv", 1, 4, 1, 0): 51.4, ("multi_q", 1, 1, 2, 0): 65.7, ("dual_kv", 1, 8, 1, 0): 69.4,
      ("swap_ab", 1, 32, 1, 0): 80.2, ("dual_kv", 1, 16, 1, 0): 97.6, ("swap_ab", 1, 64, 1, 0): 139.9, ("dual_kv", 1, 64, 1, 0): 265.9}),
    ((10, 0), dict(d=128, h_q=4, h_kv=1, window=None, b=24, s_q=2, s_kv=65536),
     {("swap_ab", 1, 8, 1, 0): 75.0, ("swap_ab", 1, 16, 1, 0): 86.0, ("dual_kv", 1, 16, 1, 0): 97.2, ("dual_kv", 1, 4, 1, 0): 103.3,
      ("dual_kv", 1, 8, 1, 0): 110.5, ("swap_ab", 1, 4, 1, 0): 112.9, ("dual_kv", 1, 64, 1, 0): 114.2, ("dual_kv", 1, 2, 1, 0): 189.4,
      ("swap_ab", 1, 2, 1, 0): 215.9, ("swap_ab", 0, 16, 1, 0): 233.5, ("swap_ab", 0, 4, 1, 0): 272.8, ("dual_kv", 1, 1, 1, 0): 335.2,
      ("dual_kv", 1, 1, 1, 2): 342.6, ("swap_ab", 1, 1, 1, 0): 444.7, ("swap_ab", 0, 1, 1, 0): 497.3, ("multi_q", 1, 1, 2, 0): 633.5}),
    ((10, 3), dict(d=128, h_q=8, h_kv=2, window=1152, b=24, s_q=1, s_kv=131072, sms=152),
     {("swap_ab", 1, 2, 1, 0): 10.3, ("swap_ab", 1, 4, 1, 0): 10.3, ("swap_ab", 1, 1, 1, 0): 10.5, ("swap_ab", 1, 8, 1, 0): 14.5,
      ("dual_kv", 1, 1, 1, 0): 16.5, ("swap_ab", 1, 16, 1, 0): 16.6, ("dual_kv", 1, 2, 1, 0): 16.7, ("dual_kv", 1, 4, 1, 0): 22.2,
      ("swap_ab", 1, 32, 1, 0): 22.8, ("dual_kv", 1, 8, 1, 0): 24.5, ("dual_kv", 1, 16, 1, 0): 28.8, ("swap_ab", 1, 64, 1, 0): 35.1}),
    ((10, 0), dict(d=128, h_q=8, h_kv=2, window=1408, b=4, s_q=3, s_kv=131072),
     {("swap_ab", 0, 4, 1, 0): 10.4, ("swap_ab", 0, 8, 1, 0): 10.4, ("dual_kv", 1, 8, 1, 0): 12.4, ("dual_kv", 1, 4, 1, 0): 14.4,
      ("swap_ab", 0, 2, 1, 0): 14.4, ("dual_kv", 1, 16, 1, 0): 14.9, ("dual_kv", 1, 2, 1, 0): 15.0, ("swap_ab", 0, 1, 1, 0): 16.3,
      ("dual_kv", 1, 1, 1, 0): 16.5}),
    ((10, 3), dict(d=128, h_q=40, h_kv=8, window=None, b=1, s_q=1, s_kv=131072, sms=152),
     {("swap_ab", 1, 16, 1, 0): 49.3, ("swap_ab", 1, 32, 1, 0): 50.4, ("swap_ab", 1, 64, 1, 0): 55.2, ("dual_kv", 1, 16, 1, 0): 59.8,
      ("dual_kv", 1, 32, 1, 0): 63.3, ("swap_ab", 1, 8, 1, 0): 67.6, ("dual_kv", 1, 64, 1, 0): 69.4, ("dual_kv", 1, 8, 1, 0): 92.4,
      ("swap_ab", 1, 4, 1, 0): 119.0, ("dual_kv", 1, 4, 1, 0): 167.5, ("swap_ab", 1, 2, 1, 0): 229.1, ("swap_ab", 1, 1, 1, 0): 444.9,
      ("dual_kv", 1, 1, 1, 0): 667.3}),
    ((10, 3), dict(d=128, h_q=3, h_kv=1, window=None, b=128, s_q=1, s_kv=131072, sms=152),
     {("swap_ab", 1, 4, 1, 0): 598.1, ("swap_ab", 1, 8, 1, 0): 600.7, ("swap_ab", 1, 16, 1, 0): 600.9, ("swap_ab", 1, 32, 1, 0): 601.2,
      ("swap_ab", 1, 64, 1, 0): 609.7, ("swap_ab", 1, 2, 1, 0): 621.8, ("swap_ab", 1, 1, 1, 0): 650.9, ("dual_kv", 1, 8, 1, 0): 659.6,
      ("dual_kv", 1, 16, 1, 0): 664.1, ("dual_kv", 1, 32, 1, 0): 669.1, ("dual_kv", 1, 64, 1, 0): 696.1, ("dual_kv", 1, 4, 1, 0): 719.9,
      ("dual_kv", 1, 1, 1, 0): 732.4}),
    ((10, 3), dict(d=128, h_q=6, h_kv=1, window=None, b=1, s_q=4, s_kv=131072, sms=152),
     {("swap_ab", 1, 64, 1, 0): 24.4, ("swap_ab", 1, 32, 1, 0): 28.3, ("dual_kv", 1, 64, 1, 0): 29.2, ("dual_kv", 1, 32, 1, 0): 34.3,
      ("swap_ab", 1, 16, 1, 0): 39.7, ("dual_kv", 1, 16, 1, 0): 52.5, ("swap_ab", 1, 8, 1, 0): 71.5, ("dual_kv", 1, 8, 1, 0): 88.1,
      ("swap_ab", 1, 4, 1, 0): 139.5, ("dual_kv", 1, 4, 1, 0): 164.4, ("swap_ab", 1, 2, 1, 0): 268.4, ("dual_kv", 1, 1, 1, 0): 605.2,
      ("swap_ab", 1, 1, 1, 0): 623.5}),
    ((10, 3), dict(d=128, h_q=4, h_kv=1, window=None, b=1, s_q=13, s_kv=131072, sms=152),
     {("swap_ab", 1, 64, 1, 0): 25.6, ("swap_ab", 1, 32, 1, 0): 28.6, ("dual_kv", 1, 64, 1, 0): 30.7, ("dual_kv", 1, 32, 1, 0): 36.2,
      ("swap_ab", 1, 16, 1, 0): 41.6, ("dual_kv", 1, 16, 1, 0): 54.0, ("swap_ab", 1, 8, 1, 0): 70.2, ("dual_kv", 1, 8, 1, 0): 90.8,
      ("swap_ab", 1, 4, 1, 0): 130.4, ("dual_kv", 1, 4, 1, 0): 167.6, ("swap_ab", 1, 2, 1, 0): 250.1, ("swap_ab", 1, 1, 1, 0): 485.3,
      ("dual_kv", 1, 1, 1, 0): 610.7}),
    ((10, 3), dict(d=128, h_q=64, h_kv=8, window=None, b=32, s_q=4, s_kv=131072, sms=152),
     {("swap_ab", 1, 2, 1, 0): 1172.8, ("swap_ab", 1, 8, 1, 0): 1190.4, ("swap_ab", 1, 4, 1, 0): 1206.2, ("swap_ab", 1, 1, 1, 0): 1220.3,
      ("swap_ab", 1, 16, 1, 0): 1221.4, ("swap_ab", 1, 32, 1, 0): 1264.6, ("dual_kv", 1, 4, 1, 0): 1267.9, ("dual_kv", 1, 8, 1, 0): 1292.7,
      ("dual_kv", 1, 16, 1, 0): 1315.5, ("dual_kv", 1, 1, 1, 0): 1326.5, ("swap_ab", 1, 64, 1, 0): 1334.7, ("dual_kv", 1, 32, 1, 0): 1375.9,
      ("dual_kv", 1, 64, 1, 0): 1499.0}),
    ((10, 3), dict(d=128, h_q=80, h_kv=8, window=None, b=32, s_q=4, s_kv=131072, sms=152),
     {("swap_ab", 1, 4, 1, 0): 1210.4, ("swap_ab", 1, 1, 1, 0): 1220.6, ("swap_ab", 1, 8, 1, 0): 1243.8, ("dual_kv", 1, 4, 1, 0): 1275.6,
      ("swap_ab", 1, 16, 1, 0): 1288.4, ("dual_kv", 1, 8, 1, 0): 1301.3, ("swap_ab", 1, 2, 1, 0): 1304.6, ("dual_kv", 1, 1, 1, 0): 1332.9,
      ("dual_kv", 1, 16, 1, 0): 1336.9, ("swap_ab", 1, 32, 1, 0): 1383.1, ("dual_kv", 1, 32, 1, 0): 1408.0, ("dual_kv", 1, 64, 1, 0): 1556.0,
      ("swap_ab", 1, 64, 1, 0): 1573.2}),
)  # fmt: skip


@pytest.mark.host_only(100)
@pytest.mark.parametrize(
    "device_cc, shape, timings",
    _FP8_DECODE_CELLS,
    ids=[
        "window_clip",
        "short_walk",
        "natural",
        "swap_ab",
        "window_units",
        "unpacked_swap_ab",
        "q1_g5",
        "q1_g3_b128",
        "mtp_g6",
        "mtp_g4_q13",
        "mtp_g8_b32",
        "mtp_g10_b32",
    ],
)
def test_fp8_decode_first_plan_is_near_best(device_cc, shape, timings):
    """The first FROST plan of a recorded FP8 decode cell is one of its timed plans and within _FP8_DECODE_NEAR_BEST of the best."""
    import cudnn
    from cudnn.engines.heuristics import is_backend_block
    from cudnn.engines.manifest import MANIFEST
    from cudnn.sdpa.fwd import heuristics
    from cudnn.sdpa.graph_analyzer import SdpaGraphFacts

    s = dict(shape)
    facts = SdpaGraphFacts(
        b=s["b"], h_q=s["h_q"], h_kv=s["h_kv"], s_q=s["s_q"], s_kv=s["s_kv"], d_qk=s["d"], d_v=s["d"], dtype=cudnn.data_type.FP8_E4M3,
        is_fp8=True, dtype_o=cudnn.data_type.BFLOAT16, causal=True, bottom_right=True, window_left=s["window"], has_paged_kv=True,
        page_size=16, padded=True, device_cc=device_cc, device_sm_count=s.get("sms", B200_SMS),
    )  # fmt: skip
    offered = next(f for f in MANIFEST if f.name == "frost_sdpa_fwd").offered_ids()
    plan = next(p for p in heuristics.recommend("A", facts, offered) if not is_backend_block(p))
    k = plan.knobs
    body = type(heuristics.select_sm100_small_fp8_geometry(facts, k)).__module__.split(".")[-2].split("fp8_")[-1]
    key = (body, int(bool(k.pack_gqa)), k.split_kv or 1, k.cga or 1, 0 if body == "swap_ab" else k.sched_policy or 0)
    assert key in timings, f"untimed plan {key}: re-time the cell"
    assert timings[key] <= _FP8_DECODE_NEAR_BEST * min(timings.values()), (key, timings[key], min(timings.values()))


# Invariants of the planned split on the real planning path (the first FROST plan ``recommend`` proposes), over a seeded
# random sample of parts, head shapes, phases, layouts, windows and sinks, each swept over KV lengths 1k-128k.
_PARTS = (((8, 0), 108), ((9, 0), 132), ((10, 0), 148), ((10, 3), 148), ((10, 7), 212), ((12, 0), 188))
_DIMS = ((64, 64), (128, 128), (192, 128), (256, 256), (512, 512), (576, 512))
_HEADS = ((8, 1), (32, 8), (64, 8), (16, 16), (40, 8), (128, 1))


def _bf16_facts(cc, sm, b, hq, hkv, s_q, s_kv, dqk, dv, window=None, sink=False, paged=False):
    """Facts of a BSHD bf16 graph (a page-64 pool when ``paged``); decode (S_q 1) without a window carries no mask."""
    from types import SimpleNamespace

    import cudnn
    from cudnn.sdpa.graph_analyzer import SdpaGraphFacts

    def tensor(dims):
        _, h, s, d = dims
        return SimpleNamespace(get_dim=lambda: dims, get_stride=lambda: (s * h * d, d, h * d, 1), get_data_type=lambda: cudnn.data_type.BFLOAT16)

    band = s_q > 1 or window is not None
    return SdpaGraphFacts(
        b=b, h_q=hq, h_kv=hkv, s_q=s_q, s_kv=s_kv, d_qk=dqk, d_v=dv, dtype=cudnn.data_type.BFLOAT16, kv_dtype=cudnn.data_type.BFLOAT16, causal=band, bottom_right=band,
        window_left=window, has_sink=sink, has_paged_kv=paged, page_size=64 if paged else 0, padded=paged, device_cc=cc, device_sm_count=sm,
        q_t=tensor((b, hq, s_q, dqk)), o_t=tensor((b, hq, s_q, dv)),
        k_t=tensor((1, hkv, 64, dqk) if paged else (b, hkv, s_kv, dqk)), v_t=tensor((1, hkv, 64, dv) if paged else (b, hkv, s_kv, dv)),
    )  # fmt: skip


def _first_plan(f):
    from cudnn.engines.manifest import MANIFEST
    from cudnn.sdpa.fwd import heuristics

    plans = heuristics.recommend("A", f, next(fam for fam in MANIFEST if fam.name == "frost_sdpa_fwd").offered_ids())
    return (f, plans[0].engine_id, plans[0].knobs) if plans else None


def _planned_split_chains(n, seed=0):
    """``n`` shapes, each a list of (facts, engine id, knobs) over doubling KV lengths (None where no FROST plan is proposed)."""
    import random

    rng = random.Random(seed)
    for _ in range(n):
        (cc, sm), (dqk, dv), (hq, hkv) = rng.choice(_PARTS), rng.choice(_DIMS), rng.choice(_HEADS)
        b, s_q, paged = rng.choice((1, 2, 8, 32)), rng.choice((1, 2, 4, 8, 16, 64, 512)), rng.random() < 0.5
        window, sink = rng.choice((None, None, 128)), rng.random() < 0.2
        yield [_first_plan(_bf16_facts(cc, sm, b, hq, hkv, s_q, s_kv, dqk, dv, window, sink, paged)) for s_kv in (1 << e for e in range(10, 18)) if s_kv >= s_q]


def _any_dsl(mp):
    """Plan for every sampled part, whatever DSL this host has."""
    from cudnn.frost import buffers

    mp.setattr(buffers, "_cutedsl_has_sm107", lambda: True)
    mp.delenv("CUDNN_FRONTEND_ENABLE_FROST_ENGINES", raising=False)


@pytest.fixture(scope="module")
def _chains():
    with pytest.MonkeyPatch.context() as mp:
        _any_dsl(mp)
        return list(_planned_split_chains(60))


@pytest.mark.host_only(100)
def test_planned_split_is_admissible_and_gives_every_split_kv(_chains):
    """The planned split passes the row's own probe, and no split is left without a KV tile (at the engine's own default tile)."""
    from cudnn.sdpa.fwd import config_sm80
    from cudnn.sdpa.fwd.engines import ENGINE_SPECS

    def tile_n(caps, f, knobs):
        if knobs.tile_n or caps.sm_hi != 80:
            return knobs.tile_n or 128
        return config_sm80.default_tile_n(f.d_qk, f.d_v, f.s_q, f.thd, knobs.tile_m or config_sm80.default_tile_m(f.d_qk, f.d_v, f.s_q, f.thd))

    specs = {s.name: s for s in ENGINE_SPECS}
    from cudnn.engines.manifest import MANIFEST

    by_id = {v: specs[k] for k, v in next(f for f in MANIFEST if f.name == "frost_sdpa_fwd").offered_ids().items() if k in specs}
    checked = 0
    for chain in _chains:
        for f, engine, knobs in filter(None, chain):
            split = knobs.split_kv or 1
            assert mismatch(by_id[engine].capabilities, f, knobs) is None, (f, knobs)
            assert 1 <= split <= -(-f.s_kv // tile_n(by_id[engine].capabilities, f, knobs)), (f, knobs)
            checked += 1
    assert checked > 100
    planned = {(f.device_cc, f.device_sm_count) for chain in _chains for f, _, _ in filter(None, chain)}
    assert planned == set(_PARTS)  # every sampled part keeps a FROST plan somewhere in the sweep


@pytest.mark.host_only(100)
@pytest.mark.parametrize("cc, sm", _PARTS, ids=[f"cc{cc[0]}{cc[1]}" for cc, _ in _PARTS])
def test_an_underfilled_long_cache_decode_splits(cc, sm, monkeypatch):
    """Positive control: one bf16 d128 GQA 32/8 decode row (8 CTAs) over a 64k cache has a FROST plan on every part and
    splits its KV. The split count is the chooser's own."""
    _any_dsl(monkeypatch)
    planned = _first_plan(_bf16_facts(cc, sm, b=1, hq=32, hkv=8, s_q=1, s_kv=65536, dqk=128, dv=128))
    assert planned is not None
    assert (planned[2].split_kv or 1) > 1, planned[2]


@pytest.mark.host_only(100)
def test_planned_split_never_falls_as_the_kv_grows(_chains):
    """At a fixed shape and engine, a longer cache is never planned with fewer splits."""
    for chain in _chains:
        plans = [(engine, knobs.split_kv or 1, f.s_kv) for f, engine, knobs in filter(None, chain)]
        for (e0, s0, kv0), (e1, s1, kv1) in zip(plans, plans[1:]):
            assert e0 != e1 or s1 >= s0, (plans, kv0, kv1)


@pytest.mark.host_only(100)
def test_planned_split_is_deterministic(_chains, monkeypatch):
    """The same facts plan the same split, and a copy of the facts plans it again."""
    import dataclasses

    _any_dsl(monkeypatch)
    from cudnn.engines.manifest import MANIFEST
    from cudnn.sdpa.fwd import heuristics

    offered = next(f for f in MANIFEST if f.name == "frost_sdpa_fwd").offered_ids()
    for chain in _chains[:20]:
        for f, engine, knobs in filter(None, chain):
            again = heuristics.recommend("A", dataclasses.replace(f), offered)[0]
            assert (again.engine_id, again.knobs) == (engine, knobs)


@pytest.mark.host_only(100)
@pytest.mark.L0
@pytest.mark.parametrize("device_cc", [(10, 0), (10, 3)], ids=["sm100", "sm103"])
def test_d128_swap_ab_decode_splits_at_least_as_deep_as_its_d256_twin(device_cc):
    """A packed D128 paged decode runs on the swap-AB decode tile, the D256 tile's machine at half the bytes per KV tile:
    twice as many of its streams fit under HBM saturation, so on the same grid its two-launch split never splits less than
    the D256 graph (a split reduced inside the launch pays no combine pass and may stream fewer chunks), and a longer cache
    never splits it less."""
    from dataclasses import replace

    from cudnn.engines.manifest import MANIFEST

    names = {i: n for n, i in next(fam for fam in MANIFEST if fam.name == "frost_sdpa_fwd").offered_ids().items()}
    for b, hq, hkv in ((1, 8, 1), (1, 16, 2), (2, 32, 4), (4, 64, 8)):
        prev = 1
        for s_kv in (16384, 32768, 65536):
            d128, d256 = (_first_plan(_bf16_facts(device_cc, B200_SMS, b, hq, hkv, 1, s_kv, d, d, paged=True)) for d in (128, 256))
            assert "swap_ab" in names[d128[1]] and d128[2].pack_gqa, (b, hq, hkv, s_kv, d128[2])
            cell = f"b{b} {hq}/{hkv} {s_kv} keys"
            if not d128[2].cluster_reduce:
                assert d128[2].split_kv >= d256[2].split_kv, f"{cell}: D128 split {d128[2].split_kv} < D256 split {d256[2].split_kv}"
            assert d128[2].split_kv >= prev, f"{cell}: split {d128[2].split_kv} below the shorter cache's {prev}"
            prev = d128[2].split_kv
            # a top-left causal single query sees only the first key: it never splits deeper than the full cache
            top_left = _first_plan(replace(d128[0], causal=True, bottom_right=False))
            if not d128[2].cluster_reduce:
                assert top_left[2].split_kv <= d128[2].split_kv, f"{cell}: top-left causal split {top_left[2].split_kv} past the full cache's"
            # a top-left band one key wider sees two keys: it never splits deeper than the top-left causal graph, eager or replayed
            for replay in (False, True):
                band = _first_plan(replace(d128[0], causal=False, bottom_right=False, right_band_widening=True, right_bound=1, cuda_graph_replay=replay))
                assert band[2].split_kv <= top_left[2].split_kv, f"{cell} replay={replay}: top-left band split {band[2].split_kv} past top-left causal's"
                # a right bound reaching the last key binds nothing: the graph reads the whole cache and splits like it
                full = _first_plan(replace(d128[0], cuda_graph_replay=replay))
                for right in (s_kv - 1, s_kv):
                    wide = _first_plan(replace(band[0], right_bound=right))
                    assert wide[2].split_kv == full[2].split_kv, f"{cell} replay={replay} right={right}: split {wide[2].split_kv} != full cache's"


@pytest.mark.host_only(100)
@pytest.mark.L0
def test_d128_swap_ab_g16_decode_splits_like_g8_on_the_same_grid():
    """The D128 swap-AB decode tile runs one CTA per (batch, KV head) over that head's whole stream, whatever the group packed
    into its columns: G16 over 2B sequences and one KV head launches the grid of G8 over B sequences and two KV heads, so
    both take the same split and the same reduce, eager or replayed."""
    from dataclasses import replace

    for units in (2, 4, 8, 12, 16, 24, 32, 64, 72, 160, 320):
        for s_kv in (4096, 16384, 65536) if units <= 64 else (16384, 65536):
            for replay in (False, True):
                g16, g8 = (
                    _first_plan(replace(_bf16_facts((10, 0), B200_SMS, b, 16, hkv, 1, s_kv, 128, 128, paged=True), cuda_graph_replay=replay))
                    for b, hkv in ((units, 1), (units // 2, 2))
                )
                got = [(p[2].split_kv, bool(p[2].cluster_reduce)) for p in (g16, g8)]
                assert got[0] == got[1], f"{units} units, {s_kv} keys, replay={replay}: G16 {got[0]} != G8 {got[1]}"


@pytest.mark.host_only(100)
@pytest.mark.L0
def test_d128_swap_ab_decode_just_past_a_wave_of_resident_ctas_splits():
    """Two D128 swap-AB CTAs stay resident per SM, so an unsplit launch of 320 or 600 units on 148 SMs ends in a short tail
    wave that streams at a lone CTA's rate: the decode splits it, eager or replayed, with eight or sixteen live columns."""
    from dataclasses import replace

    for b, hq, hkv in ((40, 32, 8), (75, 32, 8), (320, 16, 1)):
        for s_kv in (16384, 65536):
            for replay in (False, True):
                p = _first_plan(replace(_bf16_facts((10, 0), B200_SMS, b, hq, hkv, 1, s_kv, 128, 128, paged=True), cuda_graph_replay=replay))
                assert (p[2].split_kv or 1) > 1, (b, hq, hkv, s_kv, replay, p[2])


@pytest.mark.host_only(100)
@pytest.mark.L0
@pytest.mark.parametrize("sms", [B200_SMS, 152])
def test_d128_swap_ab_decode_split_does_not_land_just_past_a_resident_wave(sms):
    """Under 64 units over a long cache, the D128 swap-AB decode does not take a split whose CTAs (two resident per SM) land
    just past a full wave: that tail streams at a lone CTA's rate."""
    from dataclasses import replace

    for b, hq, hkv in ((5, 32, 8), (40, 8, 1), (20, 32, 2)):
        for s_kv in (49152, 65536):
            for replay in (False, True):
                p = _first_plan(replace(_bf16_facts((10, 0), sms, b, hq, hkv, 1, s_kv, 128, 128, paged=True), cuda_graph_replay=replay))
                ctas = b * hkv * (p[2].split_kv or 1)
                assert not 2 * sms < ctas <= 2.2 * sms, (b, hq, hkv, s_kv, replay, p[2])


@pytest.mark.host_only(100)
@pytest.mark.L0
@pytest.mark.parametrize("sms", [B200_SMS])
def test_d128_swap_ab_sm103_decode_ranks_without_the_cc100_measurements(monkeypatch, sms):
    """The 152-SM rows and the wave term at 64 units or fewer hold on cc 10.3 only at 152 SMs (test_sdpa_fwd_decode_cluster_reduce
    covers that part): a cc 10.3 D128 swap-AB decode on another SM count ranks the same with the 152-SM rows removed and the wave
    term off."""
    from dataclasses import replace

    from cudnn.sdpa.fwd import heuristics

    def leads():
        out = []
        for b, hq, hkv in ((1, 16, 1), (9, 16, 2), (5, 32, 8), (40, 8, 1), (20, 32, 2)):
            for s_kv in (16384, 65536):
                for replay in (False, True):
                    p = _first_plan(replace(_bf16_facts((10, 3), sms, b, hq, hkv, 1, s_kv, 128, 128, paged=True), cuda_graph_replay=replay))
                    out.append((b, hq, hkv, s_kv, replay, p[1], p[2].split_kv, bool(p[2].cluster_reduce)))
        return out

    ranked = leads()
    monkeypatch.setattr(heuristics, "FUSED_D128_SWAP_AB_UNIT_BOUND", {k: v for k, v in heuristics.FUSED_D128_SWAP_AB_UNIT_BOUND.items() if k[0] != 152})
    monkeypatch.setattr(heuristics, "_D128_SWAP_AB_WAVE_MIN_TILES", 1 << 30)
    assert ranked == leads()


@pytest.mark.host_only(100)
@pytest.mark.L0
def test_d128_swap_ab_g16_decode_takes_the_priced_model_only_on_a_fitted_part(monkeypatch):
    """The sixteen-live-column decode takes the D128 swap-AB split model only on a part whose reduce rows were fitted: on a
    cc 10.0 part of another SM count its plans are those of the tree with that model switched off."""
    from dataclasses import replace

    from cudnn.sdpa.fwd import heuristics

    def leads():
        out = []
        for b in (1, 4, 8, 16, 32):
            for s_kv in (4096, 16384, 65536):
                for replay in (False, True):
                    f = replace(_bf16_facts((10, 0), 140, b, 16, 1, 1, s_kv, 128, 128, paged=True), cuda_graph_replay=replay)
                    p = _first_plan(f)
                    out.append((b, s_kv, replay, p[2].split_kv, bool(p[2].cluster_reduce)))
        return out

    priced = leads()
    monkeypatch.setattr(heuristics, "_D128_SWAP_AB_FUSED_PRICED_UNITS", 0)
    assert priced == leads()


def _d64_quadrant_decode_leads(cells):
    return [(cell, _first_plan(f)[2].split_kv) for cell, f in cells]


def _d64_quadrant_decode_cells(**over):
    from dataclasses import replace

    for b in (1, 3, 8, 26, 64, 160):
        for hq, hkv in ((16, 2), (32, 4), (64, 2)):
            for s_kv in (600, 2048, 9000, 40000):
                yield (b, hq, hkv, s_kv), replace(_bf16_facts((10, 0), B200_SMS, b, hq, hkv, 1, s_kv, 64, 64, paged=True), **over)


@pytest.mark.host_only(100)
@pytest.mark.L0
def test_d64_quadrant_decode_split_stays_on_its_ladder():
    """A single-row paged GQA D64 decode on the quadrant tile splits only into a count of its split ladder, and every chunk
    keeps at least the shared minimum of KV tiles."""
    from cudnn.engines.manifest import MANIFEST
    from cudnn.sdpa.fwd import heuristics

    quad = next(fam for fam in MANIFEST if fam.name == "frost_sdpa_fwd").offered_ids()["sdpa_fwd_sm100_d64_quadrant"]
    ladder = heuristics._SM100_D64_QUADRANT_DECODE_SPLIT["candidates"]
    for cell, f in _d64_quadrant_decode_cells():
        _, engine, knobs = _first_plan(f)
        split = knobs.split_kv or 1
        assert engine == quad, cell
        assert split in ladder and (split == 1 or -(-f.s_kv // 128) // split >= heuristics._SPLIT_KV_MIN_TILES), (cell, split)


@pytest.mark.host_only(100)
@pytest.mark.L0
@pytest.mark.parametrize(
    "outside",
    [dict(device_sm_count=152), dict(window_left=256, causal=True, bottom_right=True), dict(has_sink=True)],
    ids=["152_sms", "window", "sink"],
)
def test_d64_quadrant_decode_takes_its_split_model_only_in_its_domain(monkeypatch, outside):
    """The D64 quadrant decode split model applies only to the measured domain: outside it the plans are those of the tree
    with that model switched off; inside it the model moves some split."""
    from cudnn.sdpa.fwd import heuristics

    inside = _d64_quadrant_decode_leads(_d64_quadrant_decode_cells())
    moved = _d64_quadrant_decode_leads(_d64_quadrant_decode_cells(**outside))
    monkeypatch.setattr(heuristics, "_sm100_d64_quadrant_decode_split", lambda *a, **k: False)
    assert moved == _d64_quadrant_decode_leads(_d64_quadrant_decode_cells(**outside))
    assert inside != _d64_quadrant_decode_leads(_d64_quadrant_decode_cells())


@pytest.mark.host_only(100)
@pytest.mark.L0
@pytest.mark.parametrize("device_cc", [(10, 0), (10, 3)], ids=["sm100", "sm103"])
@pytest.mark.parametrize("page", [1, 2, 4])
def test_bi_d128_decode_over_warp_gathered_pages_leads_swap_ab(device_cc, page):
    """Over pages the single-Q body's warps gather one at a time, a D128 decode leads the swap-AB placement whatever the
    grid: the single-Q body leads an under-full grid over a long cache only where it streams the pages by TMA."""
    for b in (1, 4, 16, 64):
        for s_kv in (8192, 32768):
            plans = _bi_plans(b=b, h_q=32, h_kv=8, s_kv=s_kv, d_qk=128, d_v=128, page_size=page, causal=False, bottom_right=False, device_cc=device_cc)
            assert plans and plans[0][0] == "sdpa_fwd_sm100_bi_swap", (b, s_kv, plans[:2])


def _bi_paged_d256_decode_graph(kv_dtype):
    """A host graph of one BF16 decode row over 1024 paged keys (page 64) at D256, 8/2 heads, under the BATCH_INVARIANT note;
    FP8 K/V carry per-tensor descales."""
    import cudnn

    io, fp32, i32 = cudnn.data_type.BFLOAT16, cudnn.data_type.FLOAT, cudnn.data_type.INT32
    g = cudnn.pygraph(io_data_type=io, intermediate_data_type=fp32, compute_data_type=fp32)
    hq, hk, d, page, s_kv = 8, 2, 256, 64, 1024
    q = g.tensor(dim=(1, hq, 1, d), stride=(hq * d, d, hq * d, 1), data_type=io)
    k, v = (g.tensor(dim=(s_kv // page, hk, page, d), stride=(hk * page * d, d, hk * d, 1), data_type=kv_dtype) for _ in range(2))
    kt, vt = (g.tensor(dim=(1, 1, s_kv // page, 1), stride=(s_kv // page, s_kv // page, 1, 1), data_type=i32) for _ in range(2))
    ql, kl = (g.tensor(dim=(1, 1, 1, 1), stride=(1, 1, 1, 1), data_type=i32) for _ in range(2))
    descales = {}
    if kv_dtype not in (io, cudnn.data_type.HALF):
        descales = {n: g.tensor(dim=(1, 1, 1, 1), stride=(1, 1, 1, 1), data_type=fp32, is_pass_by_value=True) for n in ("descale_k", "descale_v")}
    o, st = g.sdpa(
        q=q,
        k=k,
        v=v,
        generate_stats=True,
        attn_scale=d**-0.5,
        use_causal_mask_bottom_right=True,
        use_padding_mask=True,
        seq_len_q=ql,
        seq_len_kv=kl,
        paged_attention_k_table=kt,
        paged_attention_v_table=vt,
        paged_attention_max_seq_len_kv=s_kv,
        **descales,
    )
    o.set_output(True).set_dim((1, hq, 1, d)).set_stride((hq * d, d, hq * d, 1)).set_data_type(io)
    st.set_output(True).set_data_type(fp32)
    g.select_numeric_notes([cudnn.numerical_note.BATCH_INVARIANT])
    return g


@pytest.mark.host_only(100)
@pytest.mark.parametrize("kv", ["FP8_E4M3", "FP8_E5M2"])
@pytest.mark.parametrize("row,device_cc,admits", [("sdpa_fwd_sm100_bi_swap", (10, 0), True), ("sdpa_fwd_sm107_bi_swap", (10, 7), False)])
def test_bi_swap_fp8_d256_admission_ignores_the_cga_spelling(row, device_cc, admits, kv, monkeypatch):
    """The swap-AB decode tile is one CTA, so an omitted TILE_CGA_M and an explicit 1 name the same plan and admission answers
    both alike, fused, split and walked. SM107 serves FP8 K/V at D256 on its lookahead placement only; its half K/V twin
    still runs swap-AB."""
    import cudnn
    from cudnn.sdpa import graph_analyzer as ga
    from cudnn.sdpa.fwd import engines

    monkeypatch.setattr(ga, "_device_cc", lambda: device_cc)
    monkeypatch.setattr(ga, "_device_sm_count", lambda: B200_SMS)
    spec = next(s for s in engines.ENGINE_SPECS if s.name == row)
    forms = {"fused": {}, "split": dict(split_kv=2, kv_chunk_split=1), "walk": dict(split_kv=2, kv_chunk_split=2)}
    for dtype, expected in ((getattr(cudnn.data_type, kv), admits), (cudnn.data_type.BFLOAT16, True)):
        g = _bi_paged_d256_decode_graph(dtype)
        for form, kw in forms.items():
            for cga in (None, 1):
                _, why = engines.analyze_for(spec, g, SdpaFwdKnobs(tile_m=16, cga=cga, **kw))
                assert (why is None) == expected, (dtype, form, cga, why)


@pytest.mark.host_only(100)
@pytest.mark.parametrize(
    "d_qk,d_v,body",
    [(192, 128, "sdpa_fwd_sm107_d192_fp8_multi_q"), (256, 256, "sdpa_fwd_sm107_d256_fp8_single_q"), (512, 512, "sdpa_fwd_sm107_d512_fp8_role_split")],
)
@pytest.mark.parametrize("b,s_q,h_q,window", [(1, 1, 8, 1024), (1, 8, 8, 4096), (8, 1, 32, 1024), (32, 8, 32, 256)])
def test_sm107_fp8_window_split_counts_the_window(b, s_q, h_q, window, d_qk, d_v, body):
    """The cc 10.7 per-tensor FP8 D192 / D256 / D512 bodies walk only the window, so their split model counts the
    window-clipped KV tiles and the windowed decode never splits more than the same graph over the whole cache."""
    from dataclasses import replace

    import cudnn
    from cudnn.engines.manifest import MANIFEST
    from cudnn.sdpa import graph_analyzer as ga
    from cudnn.sdpa.fwd import heuristics as H

    caps = _row_caps("sdpa_fwd_prefill_sm107_fp8")
    full = ga.SdpaGraphFacts(
        b=b,
        h_q=h_q,
        h_kv=4,
        s_q=s_q,
        s_kv=131072,
        d_qk=d_qk,
        d_v=d_v,
        dtype=cudnn.data_type.FP8_E4M3,
        dtype_o=cudnn.data_type.FP8_E4M3,
        is_fp8=True,
        causal=s_q > 1,
        bottom_right=s_q > 1,
        has_paged_kv=True,
        page_size=16,
        padded=True,
        device_cc=(10, 7),
        device_sm_count=212,
    )
    windowed = replace(full, window_left=window, causal=True, bottom_right=True)
    pack_g = h_q // 4
    cga = 1 if d_qk == 256 else 2
    launch = H._split_launch(caps, windowed, 128, 128, cga, pack_g)
    assert launch.kv_tiles < H._split_launch(caps, full, 128, 128, cga, pack_g).kv_tiles == 131072 // 128

    offered = next(fam for fam in MANIFEST if fam.name == "frost_sdpa_fwd").offered_ids()
    engine_id = offered[body]

    def first_split(facts):
        return next(p.knobs.split_kv for p in H.recommend("A", facts, offered) if p.engine_id == engine_id)

    assert first_split(windowed) <= first_split(full)
    assert first_split(windowed) <= launch.kv_tiles


def test_sm90_fp8_paged_decode_prices_its_split_in_waves(monkeypatch):
    """The SM90 FP8 decode body on a measured part (_SM90_FP8_DECODE_SPLIT_DEVICES) on paged K/V (pages 16 / 32 / 64, S_q <= 8,
    no window, sink or THD) splits by
    _sm90_fp8_decode_split_us: a candidate of the shared list, a launch whose unsplit grid already fills whole waves stays
    unsplit, one KV head over a long cache splits, and a longer cache never splits less. Off that domain, another part
    included, the shared model holds."""
    from dataclasses import replace

    import cudnn
    from cudnn.sdpa import graph_analyzer as ga
    from cudnn.sdpa.fwd import heuristics as H
    from cudnn.sdpa.fwd.engines import ENGINE_SPECS

    caps = next(s for s in ENGINE_SPECS if s.name == "sdpa_fwd_sm90_decode_fp8").capabilities
    facts = ga.SdpaGraphFacts(
        b=1,
        h_q=8,
        h_kv=1,
        s_q=1,
        s_kv=65536,
        d_qk=128,
        d_v=128,
        dtype=cudnn.data_type.FP8_E4M3,
        has_paged_kv=True,
        page_size=32,
        padded=True,
        device_sm_count=132,
        device_cc=(9, 0),
        device_name="NVIDIA H100 NVL",
    )
    domain = [
        facts,
        replace(facts, page_size=16, s_q=8, h_q=16, h_kv=2, causal=True, bottom_right=True),
        replace(facts, page_size=64, b=7, device_name="NVIDIA H200"),
    ]
    for f in domain:
        split = H._split_points(caps, f, 64, 128, 1, f.h_q // f.h_kv)[0]
        assert split == H._sm90_fp8_decode_wave_split_choice(f, 132)
        assert split in H.split_kv_candidates(sm_count=132, kv_tiles=-(-f.s_kv // 128), min_tiles=H._SM90_FP8_DECODE_SPLIT_MIN_TILES)
    assert H._sm90_fp8_decode_wave_split_choice(facts, 132) > 1
    assert H._sm90_fp8_decode_wave_split_choice(replace(facts, b=132), 132) == 1
    splits = [H._sm90_fp8_decode_wave_split_choice(replace(facts, s_kv=kv), 132) for kv in (2048, 8192, 32768, 131072)]
    assert splits == sorted(splits)

    outside = (
        replace(facts, has_paged_kv=False, page_size=0),
        replace(facts, page_size=128),
        replace(facts, s_q=H._SM90_FP8_DECODE_SPLIT_MAX_S_Q + 1, causal=True, bottom_right=True),
        replace(facts, window_left=128, causal=True, bottom_right=True),
        replace(facts, has_sink=True),
        replace(facts, device_name="NVIDIA H100 80GB HBM3"),
        replace(facts, device_name=None),
    )
    monkeypatch.setattr(H, "_sm90_fp8_decode_wave_split_choice", lambda *a: pytest.fail("priced off its domain"))
    for f in outside:
        assert not H._sm90_fp8_decode_wave_split(caps, f), f
        H._split_points(caps, f, 64, 128, 1, f.h_q // f.h_kv)
