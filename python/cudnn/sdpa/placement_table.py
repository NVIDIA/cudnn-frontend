# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Measured placement table: FROST row vs the backend, per shape class, generated from frozen sweeps.

A class is read off the graph facts (row, device, dtype, head pair, phase, layout, mask, sink, MHA vs GQA, and whether
S_kv is off the 128-key tile; a decode-shaped GQA graph the row cannot pack is its own group). A bounded declaration
(``shape_overrides``: one plan serves every live shape up to the declared one, e.g. FlashInfer's ragged path) is a layout of
its own (``*_bounded``), keyed and thresholded on what it declares; an exact graph's entry never answers it, and a bounded
prefill declaring at most one 128-row Q tile per request is ``prefill_short_q``. SM120 backward on
cc 12.0 separates square prefills below that first tile into ``prefill_short_square``; their studies cannot be
borrowed from longer off-tile squares. Each entry
is a monotone rule on ONE scalar from :data:`FEATURES` -- the roofline-shaped cost proxy :func:`log2_work`, the
parallel-tile count :func:`log2_tiles`, the query rows :func:`log2_q_rows` or the KV per request :func:`log2_kv`, whichever the class's data is monotone in: ``always``, ``never``, ``ge T`` (FROST leads
from T up) or ``le T`` (FROST leads up to T). Entries are produced by ``benchmark/placement_gen`` from a training grid
and qualified on a frozen holdout; every entry names its study. Do not edit entries by hand -- regenerate.

:func:`lookup` answers ``True`` (lead), ``False`` (trail) or ``None`` (no entry, or a feature no study measured); the
hand-written rules in ``sdpa/fwd/placement.py`` / ``sdpa/bwd/heuristics.py`` decide every ``None``.
"""

from __future__ import annotations

import math
from typing import Dict, FrozenSet, NamedTuple, Optional, Tuple, Union

import cudnn


class Entry(NamedTuple):
    direction: str  # "always" | "never" | "ge" | "le" | "tree"
    log2_work: Optional[float]  # the threshold for "ge" / "le", in the entry's feature
    study: str  # the frozen study that produced it (grid + holdout hashes live in its record)
    feature: str = "cost"  # which scalar the threshold reads: a key of FEATURES
    also: Optional[Tuple[str, float, str]] = None  # (direction, threshold, feature): a second condition a lead must also meet
    # direction "tree": a generated decision tree, a leaf (True LEAD, False TRAIL, None: no verdict, the hand rules decide)
    # or (feature, threshold, node if <= threshold, node if above)
    tree: Optional[Union[bool, Tuple]] = None


def _dtype_name(dtype) -> Optional[str]:
    if dtype == cudnn.data_type.BFLOAT16:
        return "bf16"
    if dtype == cudnn.data_type.HALF:
        return "f16"
    return None


DETERMINISTIC_KEYED_ROWS = frozenset({"sdpa_bwd_sm120", "sdpa_bwd_sm80", "sdpa_bwd_sm89", "sdpa_bwd_sm100_d128", "sdpa_bwd_sm100_d256", "sdpa_bwd_sm90"})
SM80_DET_NARROW_WINDOW_MAX_LEFT = 383  # window_left at or below keys `window_narrow` on SM80_DET_NARROW_WINDOW_ROWS prefill_det (256 measured, 512 not)
SM80_DET_NARROW_WINDOW_ROWS = frozenset({"sdpa_bwd_sm80", "sdpa_bwd_sm89"})
SM89_D64_BODY_ENVELOPE = ((1, 32), (4, 64), 8192)  # B, H_q and max S the cc 8.9 D64-body entries measured (RTX 4090 and L40S studies)
SM120_PAGED_BODY_MAX_S_Q = 16  # sdpa_fwd_prefill_sm120 paged d128 up to this s_q, off the decode tile, keys `gqa_body`
# sdpa_fwd_prefill_sm120 dense-query paged prefill past SM120_PAGED_BODY_MAX_S_Q (D128: from SM120_PAGED_DENSE_Q_D128_MIN_S_Q) keys on its
# planned launch (`_sm120_dense_q_plan`) over the range the sm120_dense_q_plan studies timed: these heads, pages and caches, on parts of
# these SM counts.
SM120_DENSE_Q_PLAN_HEADS = ((64, 64), (128, 128))
SM120_DENSE_Q_PLAN_PAGES = (16, 32, 64)
SM120_DENSE_Q_PLAN_KV = (1024, 131072)
SM120_DENSE_Q_PLAN_SMS = (188, 170)
# Parts other than the one the studies ran on admit only the (dtype, head dim, group) classes their transfer check passed;
# `_sm120_dense_q_plan` is None for the rest. 170 SMs: sm120_dense_q_plan_5090_20261225 (bf16 D128 `gqa_m128ps` and D64
# `mha_m64` failed its holdout; f16 D64 `*_m64*` was not reached).
SM120_DENSE_Q_PLAN_PART_CLASSES = {
    170: frozenset(
        {("bf16", 64, g) for g in ("gqa_m64", "gqa_m64p", "gqa_m128", "gqa_m128p", "gqa_m128ps", "mha_m128")}
        | {("bf16", 128, "gqa_m128")}
        | {("f16", 64, g) for g in ("gqa_m128", "gqa_m128p", "gqa_m128ps", "mha_m128")}
        | {("f16", 128, g) for g in ("gqa_m128", "gqa_m128ps")}
    )
}
# Past this cache a plan class keys only on a listed part, for the (dtype, head dim, group) classes its study passed; the rest keep the
# shape's class. 188 SMs: sm120_dense_q_plan_kv128k_20261226 (bf16 D64 `gqa_m64` and `mha_m64`, bf16 and f16 D64 `mha_m128` failed its
# holdout; classes it did not reach are left out).
SM120_DENSE_Q_PLAN_LONG_KV = 65536
SM120_DENSE_Q_PLAN_LONG_KV_CLASSES = {
    188: frozenset(
        {("bf16", 128, g) for g in ("gqa_m128", "gqa_m128ps")}
        | {("bf16", 64, g) for g in ("gqa_m128", "gqa_m128p", "gqa_m128ps", "gqa_m64p")}
        | {("f16", 128, g) for g in ("gqa_m128", "gqa_m128ps")}
        | {("f16", 64, g) for g in ("gqa_m128", "gqa_m128ps")}
    )
}
SM100_WINDOW_PREFILL_MIN_S_Q = 256  # the smallest S_q the SM100 windowed packing studies timed (sm100_d192x128_swa_sink_pack_20261118)
SM100_WINDOW_LONG_CACHE_MIN_S_KV = 1 << 16  # dense d192 x 128 windowed packed prefill from this KV length keys `gqa_long_cache`
"""Rows whose deterministic graphs are classes of their own (phase ``<phase>_det``): the row's deterministic body is a different kernel
(SM120: the two-kernel dS / dQ split; SM100 d64 / d128: the dense dK / dV + dQ kernel pair), so those graphs neither share the default
classes' entries nor count as unmeasured. The SM100 d256 body is deterministic by construction, but its classes are decided against
the backend's deterministic engine, which a study times separately."""


def _unmeasured(facts, row: Optional[str] = None, *, bias_measured: bool = False) -> bool:
    """Features no study sweeps: such a graph keeps the hand-written rules. ``bias_measured`` asks about every feature but
    an additive bias, for a hand rule that measured biased graphs itself (``placement._sm90_bias_lead``)."""
    return bool(
        getattr(facts, "is_fp8", False)
        or getattr(facts, "is_mxfp8", False)
        or (facts.has_bias and not bias_measured)
        or facts.has_dropout
        or getattr(facts, "has_score_mod", False)
        or getattr(facts, "has_alibi", False)
        or getattr(facts, "has_block_mask", False)
        or facts.right_band_widening
        or (getattr(facts, "deterministic", False) and row not in DETERMINISTIC_KEYED_ROWS)
        or getattr(facts, "has_dbias", False)
        or getattr(facts, "o_block_scale", False)
    )


def _decode_pack_group(row: str, facts) -> Optional[int]:
    """The query heads one packed tile row-group of the FROST forward row holds for a decode-shaped GQA graph, None for any other
    graph. 1 is :func:`_unpacked_decode`: a decode-shaped GQA graph the row cannot pack (every query head re-reads K/V), a different kernel regime
    from the packed graphs the studies measured (paged d512 at G = 12-96 ran 5-21x slower than its packed neighbours). The
    row's own heuristics decide it, so the class follows the kernel rather than a shape proxy.

    The SM80 k_prefetch / d256 engines reach the verify depth. Their THD Q packs and splits only inside the paged split domain
    (``heuristics._sm80_paged_thd_split``); elsewhere it runs unpacked and unsplit, and paged THD-Q verify there ran 1.25-3.3x behind
    the backend, where the padded-Q graphs sm80_decode_20261112 measured ran packed at 0.2-0.5. The SM80 wide engine's THD-Q verify
    won unpacked (sm80_d576_prefill_20261117: 0.34-0.55); SM90's is unmeasured."""
    depth = 4
    if row == "sdpa_fwd_prefill_sm80":
        from cudnn.sdpa.fwd.kernels.sm80 import half_flavor_contract as sm80_half
        from cudnn.sdpa.fwd.kernels.sm80.wide_cooperative.contract import NAME as SM80_WIDE

        if sm80_half.owner(facts) not in (None, SM80_WIDE):
            depth = _VERIFY_MAX_S_Q
    if not row.startswith("sdpa_fwd") or facts.s_q > depth or facts.h_q == facts.h_kv:
        return None
    if facts.thd and row == "sdpa_fwd_prefill_sm120":
        return 1  # the SM120 decode tile is dense-only: a THD decode-shaped graph runs the prefill tile and keys with the unpacked
    return _row_pack_group(row, facts)


def _row_pack_group(row: str, facts) -> Optional[int]:
    """The FROST forward row's own GQA packing for ``facts`` at its 128-row tile (the query heads one packed row-group holds),
    whatever the phase; None when the row has no spec."""
    from cudnn.sdpa.fwd import heuristics
    from cudnn.sdpa.fwd.engines import ENGINE_SPECS, sm100_legacy_policy_spec

    spec = (
        sm100_legacy_policy_spec(row) if row in ("sdpa_fwd_prefill_sm90", "sdpa_fwd_prefill_sm107") else next((s for s in ENGINE_SPECS if s.name == row), None)
    )
    if spec is None:
        return None
    from cudnn.sdpa.fwd.kernels.sm100.d256_f16_contract import in_pilot_domain
    from cudnn.sdpa.fwd.kernels.sm100.d512_f16_contract import in_domain as in_wide_half_domain
    from cudnn.sdpa.fwd.kernels.sm100.d192_half_contract import in_domain as in_d192_half_domain
    from cudnn.sdpa.fwd.kernels.sm100.small_half_contract import in_domain as in_small_half_domain
    from cudnn.sdpa.fwd.kernels.sm100.d512_fp8_role_split.contract import LEGACY_ROW as FP8_LEGACY_ROW, in_domain as in_d512_fp8_domain
    from cudnn.sdpa.fwd.kernels.sm100.d256_mxfp8_single_q.contract import LEGACY_ROW as MXFP8_LEGACY_ROW, in_domain as in_d256_mxfp8_domain
    from cudnn.sdpa.fwd.kernels.sm100.d256_fp8_single_q.contract import in_domain as in_d256_fp8_domain
    from cudnn.sdpa.fwd.kernels.sm100.d192_fp8_multi_q.contract import in_domain as in_d192_fp8_domain
    from cudnn.sdpa.fwd.kernels.sm100.small_fp8_contract import in_domain as in_small_fp8_domain
    from cudnn.sdpa.fwd.kernels.sm107.d512_fp8_role_split import contract as sm107_d512_fp8
    from cudnn.sdpa.fwd.kernels.sm107.d192_fp8_multi_q import contract as sm107_d192_fp8
    from cudnn.sdpa.fwd.kernels.sm107.d256_fp8_single_q import contract as sm107_d256_fp8
    from cudnn.sdpa.fwd.kernels.sm107.d128_fp8_multi_q import contract as sm107_small_fp8

    from cudnn.sdpa.fwd.kernels.sm120.d512_f16_paired.contract import LEGACY_ROW as SM120_LEGACY_ROW, in_domain as in_sm120_paired_domain

    caps = (
        heuristics.sm100_legacy_policy_spec().capabilities
        if row == "sdpa_fwd_prefill_sm100"
        and (in_pilot_domain(facts) or in_wide_half_domain(facts) or in_d192_half_domain(facts) or in_small_half_domain(facts))
        else spec.capabilities
    )
    from cudnn.sdpa.fwd.kernels.sm120.d512_fp8_paired import contract as fp8_wide
    from cudnn.sdpa.fwd.kernels.sm120.d512_mxfp8_paired import contract as mxfp8_wide

    from cudnn.sdpa.fwd.kernels.sm100.d128_mxfp8_multi_q.contract import in_domain as in_small_mxfp8_domain
    from cudnn.sdpa.fwd.kernels.sm100.d192_mxfp8_multi_q.contract import in_domain as in_mid_mxfp8_domain

    if row == MXFP8_LEGACY_ROW and (in_d256_mxfp8_domain(facts) or in_small_mxfp8_domain(facts) or in_mid_mxfp8_domain(facts)):
        caps = heuristics.sm100_legacy_policy_spec(row).capabilities
    from cudnn.sdpa.fwd.kernels.sm120 import half_exact_contract as sm120_half
    from cudnn.sdpa.fwd.kernels.sm120 import quantized_general_contract as sm120_quant_general

    sm120_wide = ((SM120_LEGACY_ROW, in_sm120_paired_domain), (sm120_half.LEGACY_ROW, sm120_half.in_domain)) + tuple(
        (m.LEGACY_ROW, m.in_domain) for m in (fp8_wide, mxfp8_wide)
    )
    sm120_wide += tuple((row, sm120_quant_general.in_domain) for row in sm120_quant_general.LEGACY_ROWS)
    from cudnn.sdpa.fwd.kernels.sm80 import half_flavor_contract as sm80_half

    sm120_wide += ((sm80_half.LEGACY_ROW, sm80_half.in_domain), (sm107_d512_fp8.LEGACY_ROW, sm107_d512_fp8.in_domain))
    from cudnn.sdpa.fwd.kernels.sm100 import d512_mxfp8_contract as d512_mxfp8

    sm120_wide += ((d512_mxfp8.LEGACY_ROW, d512_mxfp8.in_domain),)
    sm120_wide += tuple((owner.LEGACY_ROW, owner.in_domain) for owner in (sm107_d192_fp8, sm107_d256_fp8, sm107_small_fp8))
    from cudnn.sdpa.fwd.kernels.sm107 import mxfp8_contract as sm107_mxfp8

    sm120_wide += ((sm107_mxfp8.LEGACY_ROW, sm107_mxfp8.in_domain),)
    if (row == FP8_LEGACY_ROW and (in_d512_fp8_domain(facts) or in_d256_fp8_domain(facts) or in_d192_fp8_domain(facts) or in_small_fp8_domain(facts))) or any(
        row == legacy and in_domain(facts) for legacy, in_domain in sm120_wide
    ):
        caps = heuristics.sm100_legacy_policy_spec(row).capabilities
    return heuristics._pack_gqa_group(caps, facts, 128, heuristics._pack_gqa_eligible(caps, facts, 128))


def _unpacked_decode(row: str, facts) -> bool:
    return _decode_pack_group(row, facts) == 1


def _sm100_window_prefill_measured(row: str, facts) -> Optional[bool]:
    """Whether an SM100 / SM103 windowed GQA graph of the two packing studies' classes (paged d128; dense d192 x 128) lies in their
    measured S_q range; None outside those classes. Both studies timed S_q >= 256 only. A spec-decode verify graph (S_q 5-16) keys
    `prefill` here too, and on the GB300 / GB200 nightlies the row's existing order led those 2-4.7x (ripple / laguna d128, mimo
    d192 x 128 at S_q 8): below the floor the packed / unpacked split does not apply."""
    if row != "sdpa_fwd_prefill_sm100" or tuple(facts.device_cc or ()) not in ((10, 0), (10, 3)):
        return None
    if ((facts.d_qk, facts.d_v), bool(facts.has_paged_kv)) not in (((128, 128), True), ((192, 128), False)):
        return None
    if facts.window_left is None or facts.s_q <= 4 or facts.h_q == facts.h_kv:
        return None
    return facts.s_q >= SM100_WINDOW_PREFILL_MIN_S_Q


def _sm100_unpacked_window_prefill(row: str, facts) -> bool:
    """SM100 / SM103 windowed prefill whose GQA group the row does not pack whole (the packed group must divide its tile), in the
    measured classes: paged d128, where groups 5 / 6 / 9 / 10 / 12 ran unpacked at parity with the backend (up to 1.23) and group 8
    ran 0.75-0.80 (sm100_prefill_d192_gaps_20261118, d128 diagnostic family); dense d192 x 128 with a window, where group 6 ran
    at parity and groups 4 / 8 / 16 ran 0.66-0.72 (sm100_d192x128_swa_sink_pack_20261118). A group packed whole that does not
    divide the tile (dead tail rows) keys here too: the packed class's entries were fit on dividing groups only."""
    if not _sm100_window_prefill_measured(row, facts):
        return False
    pack = _row_pack_group(row, facts)
    return pack is not None and (pack < facts.h_q // facts.h_kv or 128 % pack != 0)


def _sm100_long_cache_window_d192(row: str, facts) -> bool:
    """SM100 / SM103 dense d192 x 128 windowed prefill on the KV tile over a long cache. The backend's windowed time grows with the
    KV length and FROST's does not, so the grid size at which FROST leads falls as the cache grows; one threshold cannot place both
    cache ranges. Off the tile the class leads at every length and keeps its key."""
    if not _sm100_window_prefill_measured(row, facts) or (facts.d_qk, facts.d_v) != (192, 128):
        return False
    return facts.s_kv >= SM100_WINDOW_LONG_CACHE_MIN_S_KV and facts.s_kv % 128 == 0


def _sm100_short_window_d192(row: str, facts) -> bool:
    """SM100 / SM103 d192 x 128 GQA graphs below the S_q their studies timed (256): dense with a window
    (sm100_d192x128_swa_sink_pack_20261118) and paged without one (sm100_d192x128_paged_v2_20261118). Their own class with no
    entry, so the row's hand rules keep deciding them as before the studies."""
    if _sm100_window_prefill_measured(row, facts) is False and (facts.d_qk, facts.d_v) == (192, 128):
        return True
    if row != "sdpa_fwd_prefill_sm100" or tuple(facts.device_cc or ()) not in ((10, 0), (10, 3)) or (facts.d_qk, facts.d_v) != (192, 128):
        return False
    return bool(facts.has_paged_kv) and facts.window_left is None and facts.h_q != facts.h_kv and 4 < facts.s_q < SM100_WINDOW_PREFILL_MIN_S_Q


def _sm90_partial_pack(row: str, facts) -> bool:
    """SM90 single-row decode whose GQA group the row packs only in part (the packed group must divide the tile). Each packed CTA
    still re-reads K/V G / pack times, a different cost regime from a whole pack, so it keys apart. Scoped to the classes whose
    studies timed the two regimes apart: d256, and paged windowed d192 x 192."""
    if row != "sdpa_fwd_prefill_sm90" or facts.s_q != 1 or facts.thd:
        return False
    d192_window = (facts.d_qk, facts.d_v) == (192, 192) and facts.has_paged_kv and facts.window_left is not None
    if (facts.d_qk, facts.d_v) != (256, 256) and not d192_window:
        return False
    # The class follows the divisor pack the studies timed (gcd(G, 64) heads per row-group), whether or not the row now launches the
    # group whole: a whole pack reads K/V once, so the measured FROST answers of the class still bound it from above.
    group = facts.h_q // facts.h_kv
    return _decode_pack_group(row, facts) is not None and 1 < math.gcd(group, 64) < group


def _sm100_window_decode_partial_pack(row: str, facts) -> bool:
    """SM100 / SM103 windowed single-row decode whose GQA group the row packs only in part: each packed CTA still re-reads K/V
    G / pack times, a different regime from whole packs, so it keys apart. Scoped to the measured head dims."""
    if row != "sdpa_fwd_prefill_sm100" or tuple(facts.device_cc or ()) not in ((10, 0), (10, 3)) or facts.window_left is None or facts.s_q != 1:
        return False
    if (facts.d_qk, facts.d_v) not in ((128, 128), (64, 64)):
        return False
    pack = _decode_pack_group(row, facts)
    return pack is not None and 1 < pack < facts.h_q // facts.h_kv


def _sm100_window_decode_swap_ab(row: str, facts) -> bool:
    """cc 10.0 windowed single-row D128 decode on the swap-AB tile's eight-row body (the heuristics' own eligibility: paged, padded
    Q, G <= 8), the family sm100_window_decode_famkey_20261229 timed apart from the single-Q tile. G = 16 rides the 16-row body:
    `_sm100_window_decode_swap_ab16`."""
    from cudnn.sdpa.fwd import heuristics

    group = facts.h_q // max(1, facts.h_kv)
    return (
        row == "sdpa_fwd_prefill_sm100"
        and tuple(facts.device_cc or ()) == (10, 0)
        and facts.s_q == 1
        and facts.window_left is not None
        and (facts.d_qk, facts.d_v) == (128, 128)
        and group <= 8
        and heuristics.sm100_d128_paged_swap_ab(facts, 1, group, 1) > 0
    )


def _sm100_window_decode_swap_ab16(row: str, facts) -> bool:
    """cc 10.0 windowed single-row D128 decode off the 128-key tile at G = 16, which runs the swap-AB tile's sixteen-row body: the
    class sm100_window_decode_g16_20261230 timed. On the tile, G = 16 stays in the single-Q class (no rule beat its entry there)."""
    from cudnn.sdpa.fwd import heuristics

    return (
        row == "sdpa_fwd_prefill_sm100"
        and tuple(facts.device_cc or ()) == (10, 0)
        and facts.s_q == 1
        and facts.window_left is not None
        and (facts.d_qk, facts.d_v) == (128, 128)
        and facts.s_kv % 128 != 0
        and facts.h_q == 16 * facts.h_kv
        and heuristics.sm100_d128_paged_swap_ab(facts, 1, 16, 1) == 16
    )


def _sm100_q1_paged_decode(row: str, facts, thd: bool = False) -> bool:
    """cc 10.0 unwindowed paged single-row GQA decode at D64 or D128 (the domain of sm100_q1_paged_d64_d128_v2_20261227 and its D128
    re-score sm100_q1_paged_d128_v4_20261227), with a padded Q, or with a THD Q when ``thd``."""
    return (
        row == "sdpa_fwd_prefill_sm100"
        and tuple(facts.device_cc or ()) == (10, 0)
        and facts.s_q == 1
        and facts.has_paged_kv
        and bool(facts.thd) == thd
        and facts.window_left is None
        and (facts.d_qk, facts.d_v) in ((64, 64), (128, 128))
    )


def _sm100_q1_paged_decode_partial_pack(row: str, facts) -> bool:
    """A :func:`_sm100_q1_paged_decode` graph whose GQA group the row packs only in part: its launch and split differ from the whole
    packs the study measured, so it keys apart."""
    if not _sm100_q1_paged_decode(row, facts):
        return False
    pack = _decode_pack_group(row, facts)
    return pack is not None and 1 < pack < facts.h_q // facts.h_kv


def _sm100_q1_paged_d64_wide_group(row: str, facts) -> bool:
    """A :func:`_sm100_q1_paged_decode` graph at GQA group 16 or 32, the groups sm100_q1_paged_d64_wide_group_v3_20261227 timed:
    FROST's lead there runs past the cost ceiling where smaller groups trail, so it keys apart. Wider groups stay unmeasured."""
    return _sm100_q1_paged_decode(row, facts) and facts.d_qk == 64 and facts.h_q // max(1, facts.h_kv) in (16, 32)


def _sm100_q1_paged_d64_xwide_group(row: str, facts) -> bool:
    """A padded-Q D64 :func:`_sm100_q1_paged_decode` graph at GQA group 64 or 128, the groups sm100_q1_paged_untimed_v5 timed: past
    the D64 entry's cost ceiling these ran the backend at up to 9.4x FROST's single-row plan, so they key apart."""
    return _sm100_q1_paged_decode(row, facts) and facts.d_qk == 64 and facts.h_q // max(1, facts.h_kv) in (64, 128)


def _sm100_q1_paged_d128_untimed_group(row: str, facts) -> bool:
    """A D128 :func:`_sm100_q1_paged_decode` graph at a GQA group sm100_q1_paged_d128_v4_20261227 did not time: it timed the powers of
    two 2-32 only, and other groups run other kernels and splits (G10 on the single-row tile ran 2.8x the backend on GB200)."""
    g = facts.h_q // max(1, facts.h_kv)
    return _sm100_q1_paged_decode(row, facts) and facts.d_qk == 128 and (g & (g - 1) != 0 or g > 32)


def _sm100_q1_paged_d128_swap_ab_rows(row: str, facts) -> int:
    """The swap-AB body rows (8 or 16) a padded D128 :func:`_sm100_q1_paged_decode` graph at a timed group runs, else 0. Groups 2-8 run
    the eight-row body, 16 the sixteen-row body, 32 the single-Q tile: each keys apart, as its windowed twins do."""
    from cudnn.sdpa.fwd import heuristics

    g = facts.h_q // max(1, facts.h_kv)
    if not (_sm100_q1_paged_decode(row, facts) and facts.d_qk == 128 and g in (2, 4, 8, 16)):
        return 0
    return heuristics.sm100_d128_paged_swap_ab(facts, 1, g, 1)


def _sm107_verify_partial_pack(row: str, facts) -> bool:
    """Rubin padded-Q spec-decode verify whose GQA group the row packs only in part (2 of 6 or 10 heads, 4 of 12 per tile): group 6 ran
    1.04-1.09x the backend at b >= 16 where whole packs ran 0.20-0.66 (sm107_d192x128_sink_verify_20261118), so it keys apart."""
    if row != "sdpa_fwd_prefill_sm107":
        return False
    pack = _row_pack_group(row, facts)
    return pack is not None and pack < facts.h_q // facts.h_kv


def _sm107_paged_thd_wide(row: str, facts) -> bool:
    """Rubin THD-Q prefill over page pools at D512 / D192x192 (the packing D512 2x2 and shared-lookahead classes): its own phase,
    apart from dense-Q paged prefill and the verify graphs that fall back to it (rubin_paged_thd_pack_v4_20261202)."""
    return row == "sdpa_fwd_prefill_sm107" and facts.thd and facts.has_paged_kv and (facts.d_qk, facts.d_v) in ((512, 512), (192, 192))


def _sm107_paged_thd_pack_regime(row: str, facts) -> Optional[str]:
    """Within :func:`_sm107_paged_thd_wide`: groups the row packs only in part (D512 2x2: 8 of 24 heads per tile) or not at all
    (D192 groups not dividing the tile, e.g. 10 / 12) run a different regime from whole packs, so they key apart. None for a whole
    pack."""
    if not _sm107_paged_thd_wide(row, facts):
        return None
    pack = _row_pack_group(row, facts)
    if pack is None or pack >= facts.h_q // facts.h_kv:
        return None
    return "gqa_unpacked" if pack <= 1 else "gqa_partial"


def _sm120_paged_body(row: str, facts) -> bool:
    """SM120 paged d128 MTP / short prefill that the decode tile declines (packed rows past 32) runs the prefill body, which leads
    only once enough query rows are in flight; the decode tile's group rule does not transfer (sm120_paged_d128_body_20261117).
    The row's own tile choice decides, so the class follows the kernel. Padded Q only: no study timed THD Q here."""
    if row != "sdpa_fwd_prefill_sm120" or not facts.has_paged_kv or facts.thd or not 1 < facts.s_q <= SM120_PAGED_BODY_MAX_S_Q:
        return False
    if (facts.d_qk, facts.d_v) != (128, 128):
        return False
    from cudnn.sdpa.fwd import heuristics
    from cudnn.sdpa.fwd.engines import ENGINE_SPECS

    spec = next((s for s in ENGINE_SPECS if s.name == row), None)
    return spec is not None and heuristics._sm120_decode_tile_m(spec.capabilities, facts) == 0


def _sm120_dense_q_plan(row: str, facts) -> Optional[str]:
    """``m<TILE_M>`` (``p`` when packed, then ``s`` when split) of the first FROST plan for an SM120 dense-query paged half prefill
    inside the timed range, else None. The class follows the plan the row runs (``heuristics.planned_launch``): its query tile, packing
    and KV split set the launch, which the shape alone does not (sm120_dense_q_plan_v2_20261217). Mask and phase are checked by the
    caller."""
    if row != "sdpa_fwd_prefill_sm120" or not facts.has_paged_kv or facts.thd or facts.s_q <= SM120_PAGED_BODY_MAX_S_Q:
        return None
    if (facts.d_qk, facts.d_v) not in SM120_DENSE_Q_PLAN_HEADS or facts.kv_dtype != facts.dtype:
        return None
    if facts.page_size not in SM120_DENSE_Q_PLAN_PAGES or not SM120_DENSE_Q_PLAN_KV[0] <= facts.s_kv <= SM120_DENSE_Q_PLAN_KV[1]:
        return None
    if facts.device_sm_count not in SM120_DENSE_Q_PLAN_SMS:
        return None
    from cudnn.sdpa.fwd import heuristics
    from cudnn.sdpa.fwd.placement import SM120_PAGED_DENSE_Q_D128_MIN_S_Q

    launch = heuristics.planned_launch(facts)
    if launch is None or launch.tile_m not in (64, 128):
        return None
    if facts.d_qk == 128 and facts.s_q < SM120_PAGED_DENSE_Q_D128_MIN_S_Q and launch.split_kv == 1:
        return None  # shorter D128 queries trail on every unsplit plan (the hand rule's floor)
    plan = f"m{launch.tile_m}" + ("p" if launch.pack_g > 1 else "") + ("s" if launch.split_kv > 1 else "")
    admitted = SM120_DENSE_Q_PLAN_PART_CLASSES.get(facts.device_sm_count)
    group = ("mha_" if facts.h_q == facts.h_kv else "gqa_") + plan
    if admitted is not None and (_dtype_name(facts.dtype), facts.d_qk, group) not in admitted:
        return None
    long_kv = SM120_DENSE_Q_PLAN_LONG_KV_CLASSES.get(facts.device_sm_count, frozenset())
    if facts.s_kv > SM120_DENSE_Q_PLAN_LONG_KV and (_dtype_name(facts.dtype), facts.d_qk, group) not in long_kv:
        return None
    return plan


def sm120_dense_q_split_leads(facts, spec, knobs) -> bool:
    """Whether the split set ``knobs`` leads ``spec``'s plans for an SM120 dense-query paged half prefill: where its split class
    (``_sm120_dense_q_plan``) has an entry, i.e. where a study timed the split lead against the unsplit one."""
    from cudnn.sdpa.fwd import heuristics

    with heuristics.holding_plan(facts, spec, knobs):
        plan = _sm120_dense_q_plan(spec.name, facts)
        key = class_key(spec.name, facts) if plan and plan.endswith("s") else None
        return key is not None and key[8].endswith(f"_{plan}") and _matched_entry(spec.name, facts, key) is not None


def _packed_split(row: str, facts) -> bool:
    """A paged GQA prefix the SM100 row packs and splits (``heuristics.sm100_paged_packed_split_choice``, or at D128
    ``heuristics.paged_thd_split_choice``): a different kernel
    regime from the unsplit graphs beside it (B200 D64: 0.02-0.61 of the backend split, 0.24-1.08 unsplit), so it is a class
    of its own, read from the row's own decision as ``_unpacked_decode`` is."""
    if row != "sdpa_fwd_prefill_sm100" or not facts.has_paged_kv or facts.h_q == facts.h_kv:
        return False
    from cudnn.sdpa.fwd import heuristics
    from cudnn.sdpa.fwd.engines import ENGINE_SPECS

    spec = next((s for s in ENGINE_SPECS if s.name == row), None)
    if spec is None:
        return False
    from cudnn.sdpa.fwd.kernels.sm100.d256_f16_contract import in_pilot_domain
    from cudnn.sdpa.fwd.kernels.sm100.d512_f16_contract import in_domain as in_wide_half_domain
    from cudnn.sdpa.fwd.kernels.sm100.small_half_contract import in_domain as in_small_half_domain

    caps = (
        heuristics.sm100_legacy_policy_spec().capabilities
        if in_pilot_domain(facts) or in_wide_half_domain(facts) or in_small_half_domain(facts)
        else spec.capabilities
    )
    if (facts.d_qk, facts.d_v) == (128, 128) and heuristics.paged_thd_split_choice(spec.capabilities, facts)[0] > 1:
        return True  # the D128 split chooser places these ahead of any class entry; a tree fitted on unsplit plans never answers them
    return heuristics.sm100_paged_packed_split_choice(caps, facts) > 1


def _sm103_thd_short_q_long_kv(facts) -> bool:
    """Separate underfilled, unsplit THD launches from the near-square prefill study transferred to SM103.

    The packed query tile count is independent of the cache length. Count 256-row query groups per head
    as a proxy for parallel work. Longer caches amortize the backend's extra setup over more keys.
    """
    if facts.device_cc != (10, 3) or facts.device_sm_count != 148 or not (4096 <= facts.s_kv <= 32768 and facts.s_kv > 2 * facts.s_q):
        return False
    groups = facts.b * facts.h_q * -(-facts.s_q // 256)
    return groups * (4 if facts.s_kv < 8192 else 2) <= facts.device_sm_count


def _sm100_thd_split(row: str, facts) -> bool:
    """A nonpaged THD graph the SM100 row splits over KV (``heuristics.nonpaged_thd_split_choice``): the split single-Q body, not the
    unsplit multi-Q the row's THD prefill entries were fit on, so it keys apart and the row's split rule places it."""
    if row != "sdpa_fwd_prefill_sm100" or facts.has_paged_kv or not facts.thd:
        return False
    from cudnn.sdpa.fwd import heuristics

    return heuristics.nonpaged_thd_split_choice(heuristics.sm100_legacy_policy_spec().capabilities, facts)[0] > 1


def _sm100_thd_unpacked(row: str, facts) -> bool:
    """A nonpaged THD GQA graph whose first FROST candidate on the SM100 row does not pack the group. Packed multi-Q leads its
    class at every length, while unpacked plans depend on the live lengths, which a declared envelope hides. The class reads
    the row's own first candidate, so it cannot disagree with the plan the entry promotes."""
    if row != "sdpa_fwd_prefill_sm100" or not facts.thd or facts.has_paged_kv:
        return False
    from cudnn.sdpa.fwd import heuristics

    plan = heuristics.planned_plan(facts)
    return plan is None or getattr(plan[1], "pack_gqa", None) is not True


def _sm107_paged_mha_split(row: str, facts) -> bool:
    """A paged THD MHA prefix the Rubin row splits (``heuristics.paged_thd_split_choice``): a different kernel regime from the unsplit
    graphs sm107_thd_prefill_20261111 fit (d128 split: 0.05-0.85 of the backend), so it keys apart, read from the row's own decision
    as ``_packed_split`` is (study paged_thd_mha_placement_20261127)."""
    if row != "sdpa_fwd_prefill_sm107" or not (facts.has_paged_kv and facts.thd) or facts.h_q != facts.h_kv:
        return False
    from cudnn.sdpa.fwd import heuristics

    return heuristics.paged_thd_split_choice(heuristics.sm100_legacy_policy_spec(row).capabilities, facts)[0] > 1


SM80_DENSE_SPLIT_KEY_MIN = 4  # a 2-way split runs like the unsplit tile; from 4 ways it is the split regime


def _sm80_dense_split(row: str, facts) -> bool:
    """A100 dense d128 GQA causal prefill that the k_prefetch engine splits at least SM80_DENSE_SPLIT_KEY_MIN ways over KV: split
    partials plus a combine, a different regime from the unsplit tile beside it, so it keys apart. Read from the engine's own
    planned split, as ``_packed_split`` is."""
    if row != "sdpa_fwd_prefill_sm80" or facts.has_paged_kv or facts.thd or facts.h_q == facts.h_kv or (facts.d_qk, facts.d_v) != (128, 128):
        return False
    from cudnn.sdpa.fwd import heuristics

    return heuristics.sm80_dense_split_choice(facts) >= SM80_DENSE_SPLIT_KEY_MIN


SM80_SMALL_GRID_MIN_S_KV = 1024  # the q1-fill study's shortest cache; shorter ones (a one-tile cache stays unsplit) are unmeasured
SM80_SMALL_GRID_MAX_S_KV = 131073  # the longest cache timed (2^17 + 1); fill entries that do not fall with length stop here


def _sm80_small_grid(row: str, facts) -> bool:
    """A100 paged single-row GQA decode that the SM80 engines split to fill two CTAs per SM (``heuristics.sm80_small_grid``): a
    launch of at most eight units, a different regime from the model-split grids beside it, so it keys apart. bf16 only: the study timed
    no f16, and f16 keeps `gqa`, whose entries it borrows through its qualified transfer."""
    if row != "sdpa_fwd_prefill_sm80" or facts.dtype != cudnn.data_type.BFLOAT16 or not facts.has_paged_kv or facts.s_q != 1 or facts.h_q == facts.h_kv:
        return False
    if not SM80_SMALL_GRID_MIN_S_KV <= facts.s_kv <= SM80_SMALL_GRID_MAX_S_KV:
        return False
    from cudnn.sdpa.fwd import heuristics

    return heuristics.sm80_small_grid(facts)


SM107_DENSE_SPLIT_KEY_MIN_S_Q = 256  # placement.SM107_D128_CHUNKED_MIN_S_Q: shorter Rubin d128 chunks lost to the backend (1.37x)


def _sm100_dense_split(row: str, facts) -> bool:
    """B200 (cc 10.0) and Rubin dense d128 GQA prefill that the row's planner splits over KV: the same split regime as
    ``_sm80_dense_split``, from a 2-way split. Rubin keys only the groups its row packs whole, from S_q
    SM107_DENSE_SPLIT_KEY_MIN_S_Q; its split unpacked groups ran 0.63-1.48 of the backend. cc 10.3 keeps one class, which its
    generated entry already leads."""
    if row not in ("sdpa_fwd_prefill_sm100", "sdpa_fwd_prefill_sm107") or facts.device_cc not in ((10, 0), (10, 7)):
        return False
    if facts.has_paged_kv or facts.thd or facts.h_q == facts.h_kv or (facts.d_qk, facts.d_v) != (128, 128):
        return False
    if row == "sdpa_fwd_prefill_sm107" and (facts.s_q < SM107_DENSE_SPLIT_KEY_MIN_S_Q or _row_pack_group(row, facts) != facts.h_q // facts.h_kv):
        return False
    from cudnn.sdpa.fwd import heuristics

    return heuristics.sm100_dense_split_choice(row, facts) >= 2


SM107_PAGED_CGA_TILE_S_Q = (128, 256)  # Rubin paged THD d128 unpacked prefill keyed `prefill_cga_tile` for lo < S_q <= hi
SM107_PAGED_UNPACKED_SHORT_MAX_S_Q = 64  # ... `prefill_short_q` up to this S_q
SM107_PAGED_UNPACKED_SHORT_MAX_KV = 8192  # ... over a cache of at most this many keys, `prefill_short_q_long_kv` past it
SM100_PAGED_UNPACKED_SHORT_MAX_S_Q = 128  # cc 10.0 / 10.3 paged THD d128 unpacked prefill keyed `prefill_short_q` up to this S_q
SM100_PAGED_UNPACKED_WAVE_MAX_S_Q = 64  # ... and up to this S_q only while its clusters fit one wave
PAGED_UNPACKED_CLUSTER_CTAS = 2  # the unpacked plan runs each sequence's head in one 2-CTA cluster (TILE_CGA_M)


def _paged_unpacked_band(row: str, facts) -> Optional[str]:
    """Blackwell / Rubin paged THD d128 causal prefill whose plan runs unpacked (MHA and the groups the row does not pack) and unsplit,
    keyed by query length where FROST's standing against the backend moves unlike the rest of the class. Read from the row's own pack
    and split decisions.

    Rubin (study rubin_paged_unpacked_waves_20261128): up to SM107_PAGED_UNPACKED_SHORT_MAX_S_Q queries per head over at most
    SM107_PAGED_UNPACKED_SHORT_MAX_KV keys (`prefill_short_q`) or more (`prefill_short_q_long_kv`, where FROST holds out to more waves),
    one 128-row Q tile per head (`prefill_one_q_tile`), and inside one 2-CTA Q tile, apart by whether the clusters fit one wave
    (`prefill_cga_tile`, `prefill_cga_tile_waves`): FROST wins every launch within one wave and loses every launch past it. MHA over a
    long cache keys apart only while its clusters fit one wave: past it FROST against the backend swings with the wave count, ordered by
    no single feature.

    cc 10.0 / 10.3: up to SM100_PAGED_UNPACKED_SHORT_MAX_S_Q, the S_q the backend runs its short-row engine to (`prefill_short_q`; study
    sm100_paged_unpacked_short_q_20261128). At most SM100_PAGED_UNPACKED_WAVE_MAX_S_Q it keys only while the clusters fit one wave:
    past it FROST loses at nearly every launch size, with nothing for a threshold to order."""
    sm100 = row == "sdpa_fwd_prefill_sm100" and tuple(facts.device_cc or ()) in ((10, 0), (10, 3))
    if not (row == "sdpa_fwd_prefill_sm107" or sm100) or not (facts.has_paged_kv and facts.thd) or (facts.d_qk, facts.d_v) != (128, 128):
        return None
    if not (facts.causal and facts.bottom_right) or facts.window_left is not None or facts.has_sink or facts.right_band_widening:
        return None
    from cudnn.sdpa.fwd import heuristics

    caps = heuristics.sm100_legacy_policy_spec(row).capabilities
    if heuristics._prefer_thd_pack_gqa(caps, facts) or heuristics.paged_thd_split_choice(caps, facts)[0] != 1:
        return None
    one_wave = PAGED_UNPACKED_CLUSTER_CTAS * facts.b * facts.h_q <= (facts.device_sm_count or 0)
    if sm100:
        if facts.s_q <= SM100_PAGED_UNPACKED_WAVE_MAX_S_Q:
            return "prefill_short_q" if one_wave else None
        return "prefill_short_q" if facts.s_q <= SM100_PAGED_UNPACKED_SHORT_MAX_S_Q else None
    lo, hi = SM107_PAGED_CGA_TILE_S_Q
    if facts.s_q <= SM107_PAGED_UNPACKED_SHORT_MAX_S_Q:
        if facts.s_kv <= SM107_PAGED_UNPACKED_SHORT_MAX_KV:
            return "prefill_short_q"
        return "prefill_short_q_long_kv" if facts.h_q != facts.h_kv or one_wave else None
    if facts.s_q <= lo:
        return "prefill_one_q_tile"
    if facts.s_q > hi:
        return None
    return "prefill_cga_tile" if one_wave else "prefill_cga_tile_waves"


def _sm107_thd_split(row: str, facts) -> bool:
    """Rubin exact nonpaged THD d128 prefill whose plan splits over KV: FROST runs the shared single-Q body there, not the multi-Q
    plan the row's other THD prefill classes were measured on, and leads the backend across cache lengths (study
    rubin_thd_d128_longkv_20261127), so these key apart and the row's split rule places them."""
    if row != "sdpa_fwd_prefill_sm107" or facts.has_paged_kv or not facts.thd or getattr(facts, "shape_overrides", False):
        return False
    if (facts.d_qk, facts.d_v) != (128, 128):
        return False
    from cudnn.sdpa.fwd import heuristics

    caps = heuristics.sm100_legacy_policy_spec(row).capabilities
    return heuristics.nonpaged_thd_split_choice(caps, facts)[0] > 1


_VERIFY_ROWS = frozenset({"sdpa_fwd_prefill_sm80", "sdpa_fwd_prefill_sm90"})
_VERIFY_MAX_S_Q = 16  # placement.DECODE_SHAPED_MAX_S_Q: the spec-decode verify depth


def class_key(row: str, facts, verify: bool = True) -> Optional[Tuple]:
    dtype = _dtype_name(facts.dtype)
    if dtype is None or _unmeasured(facts, row) or not facts.h_kv or facts.h_q % facts.h_kv:
        return None
    if row == "sdpa_bwd_sm89_f16_d64":
        from cudnn.sdpa.bwd.kernels.sm80.half_contract import D64_TILE

        # The Ada studies span square graphs in this B/H/S range, and the fixed body requires whole tiles.
        (b_lo, b_hi), (h_lo, h_hi), s_hi = SM89_D64_BODY_ENVELOPE
        if not (D64_TILE[1] <= facts.s_q == facts.s_kv <= s_hi and facts.s_kv % D64_TILE[1] == 0 and b_lo <= facts.b <= b_hi and h_lo <= facts.h_q <= h_hi):
            return None
    if facts.s_q == 1:
        phase = "q1"
    elif facts.s_q <= 4:
        phase = "mtp"
    elif row == "sdpa_bwd_sm120" and facts.device_cc == (12, 0) and facts.s_q == facts.s_kv and facts.s_q < 128:
        # Separate the first partial 128-key placement tile from later partial tiles. On RTX 5090, short wide
        # squares lose while long squares win; one threshold fitted to both sacrifices the long-S leads (#2349).
        # No study has qualified this new class yet, so it falls back to the existing backend-first order.
        # This is row/part-local: GB10 and every other row keep their existing classification and studies.
        phase = "prefill_short_square"
    elif verify and facts.s_q <= _VERIFY_MAX_S_Q and facts.h_q != facts.h_kv and (row in _VERIFY_ROWS or (row == "sdpa_fwd_prefill_sm107" and not facts.thd)):
        # SM80 / SM90 GQA spec-decode verify rows run the packed split-KV decode tile, a different regime from the prefill bodies the
        # older prefill studies of these rows measured (sm80_dense_prefill_*: s_q 8-16 GQA there predates SM80 split-KV, #2399).
        # Rubin's padded-Q verify likewise; its THD-Q verify rides the THD leg and keeps the prefill classes.
        phase = "verify"  # verify_fallback_classes restates how these graphs key at verify=False: change both
    else:
        phase = "prefill"
    bounded = bool(getattr(facts, "shape_overrides", False))
    sm100_paged_d64 = row == "sdpa_fwd_prefill_sm100" and facts.has_paged_kv and (facts.d_qk, facts.d_v) == (64, 64)
    if phase == "prefill" and facts.s_q <= 128 and (bounded or sm100_paged_d64):
        # One 128-row Q tile per request at most, where the backend switches to its short-row engine and FROST runs one Q tile
        # per head: FlashInfer's short-row declaration, and SM100 paged D64 (FROST 0.24-0.46 of the backend past a 2k cache,
        # 0.67-1.08 above one Q tile; study sm100_paged_d64_d256_prefill_20261111).
        phase = "prefill_short_q"
    if phase == "prefill":
        phase = _paged_unpacked_band(row, facts) or phase
    if phase == "prefill" and _sm107_thd_split(row, facts):
        phase = "prefill_split"
    if phase == "prefill" and _sm107_paged_thd_wide(row, facts):
        phase = "prefill_thd"
    if getattr(facts, "deterministic", False):
        phase += "_det"  # only DETERMINISTIC_KEYED_ROWS get here
    if facts.has_paged_kv:
        layout = "paged"
    elif facts.thd:
        total = facts.max_total_seq_len_q
        layout = "thd_ragged" if total is not None and total < facts.b * facts.s_q else "thd"
    else:
        layout = "dense"
    if bounded:
        layout += "_bounded"
    bottom_right = facts.bottom_right or facts.s_q == facts.s_kv  # a square reads the same from either corner
    if facts.window_left is not None:
        # SM80-family deterministic backward: a window of up to ~384 keys wins from S ~900, a 1024-key one only from S ~3k; neither S
        # nor S / window orders both (sm80_det_bwd_d64mha_v4_20261117), so narrow windows key apart on these rows only.
        narrow = row in SM80_DET_NARROW_WINDOW_ROWS and phase == "prefill_det" and facts.window_left <= SM80_DET_NARROW_WINDOW_MAX_LEFT
        mask = "window_narrow" if narrow else "window"
    elif facts.causal and not (facts.s_q == 1 and bottom_right):  # one bottom-right row sees every key: no mask
        mask = "causal_br" if bottom_right else "causal_tl"
    else:
        mask = "none"
    if facts.h_q == facts.h_kv:
        group = "mha_split" if _sm107_paged_mha_split(row, facts) else "mha"
    elif _unpacked_decode(row, facts) or _sm100_unpacked_window_prefill(row, facts):
        group = "gqa_unpacked"
    elif _sm90_partial_pack(row, facts) or _sm100_window_decode_partial_pack(row, facts) or _sm100_q1_paged_decode_partial_pack(row, facts):
        group = "gqa_partial"
    else:
        dense_split = phase == "prefill" and mask == "causal_br" and (_sm80_dense_split(row, facts) or _sm100_dense_split(row, facts))
        group = "gqa_split" if _packed_split(row, facts) or dense_split or _sm100_thd_split(row, facts) else "gqa"
    if group == "gqa" and _sm100_thd_unpacked(row, facts):
        group = "gqa_unpacked"
    if group == "gqa" and _sm120_paged_body(row, facts):
        group = "gqa_body"
    if group == "gqa" and _sm100_q1_paged_d64_wide_group(row, facts):
        group = "gqa_wide"
    if group == "gqa" and _sm100_q1_paged_d64_xwide_group(row, facts):
        group = "gqa_xwide"
    if group == "gqa" and _sm100_q1_paged_d128_untimed_group(row, facts):
        group = "gqa_untimed"
    if group == "gqa":
        swap_ab_rows = _sm100_q1_paged_d128_swap_ab_rows(row, facts)
        if swap_ab_rows in (8, 16):
            group = "gqa_swap_ab" if swap_ab_rows == 8 else "gqa_swap_ab16"
    if group == "gqa" and _sm100_window_decode_swap_ab(row, facts):
        group = "gqa_swap_ab"
    if group == "gqa" and _sm100_window_decode_swap_ab16(row, facts):
        group = "gqa_swap_ab16"
    if group == "gqa" and _sm100_q1_paged_decode(row, facts, thd=True):
        # THD Q keys apart of the padded-Q entries; sm100_q1_paged_untimed_v5 timed THD groups 2-32 only.
        group = "gqa_untimed" if facts.h_q // max(1, facts.h_kv) > 32 else "gqa_thd"
    if group in ("gqa", "mha") and phase == "prefill" and layout == "paged" and mask == "causal_br" and not facts.has_sink:
        plan = _sm120_dense_q_plan(row, facts)
        group = f"{group}_{plan}" if plan else group
    if group == "gqa" and phase == "q1" and _sm80_small_grid(row, facts):
        group = "gqa_fill"
    if group == "gqa" and _sm100_short_window_d192(row, facts):
        group = "gqa_short"
    if group == "gqa" and _sm100_long_cache_window_d192(row, facts):
        group = "gqa_long_cache"
    if group == "gqa" and phase == "verify" and _sm107_verify_partial_pack(row, facts):
        group = "gqa_partial"
    if group == "gqa" and phase == "prefill_thd":
        group = _sm107_paged_thd_pack_regime(row, facts) or group
    if (
        row == "sdpa_fwd_prefill_sm100"
        and dtype == "bf16"
        and (facts.d_qk, facts.d_v) == (128, 128)
        and (phase, layout, mask, group) == ("prefill", "thd", "none", "gqa")
        and not facts.has_sink
        and _sm103_thd_short_q_long_kv(facts)
    ):
        # Native split graphs already key as gqa_split. Leave this class to the pre-table order.
        phase = "prefill_short_q_long_kv"
    # Off the 128-key tile dense KV cannot split and paged KV measures differently near the boundary: its own class, which
    # an on-tile study never answers.
    kv_off_tile = facts.s_kv % 128 != 0
    if row == "sdpa_fwd_prefill_sm90" and (facts.d_qk, facts.d_v) == (128, 128) and layout == "dense" and phase in ("prefill", "verify"):
        # The row's own decision (Rule S12: a key follows the kernel): the D128 template's entries answer the graphs it serves;
        # a graph it declines (per-batch lengths, unpadded bottom-right S_q > S_kv, ...) runs the 64 x 64 tile, which no
        # study of these classes timed, so it keeps the hand-written rules.
        from cudnn.sdpa.fwd.config_sm90 import d128_graph_decline

        if d128_graph_decline(facts) is not None:
            return None
    if row == "sdpa_fwd_prefill_sm90" and (facts.d_qk, facts.d_v) == (192, 128) and layout == "dense" and phase == "prefill":
        # Likewise for the D192/V128 template: its entries answer the graphs it leads with (S_q from D128_LEAD_MIN_SQ, the
        # features it serves); every other dense (192, 128) prefill runs the 64 x 64 tile and keeps the hand-written rules.
        from cudnn.sdpa.fwd.config_sm90 import D128_LEAD_MIN_SQ, d192_128_graph_decline

        if facts.s_q < D128_LEAD_MIN_SQ or d192_128_graph_decline(facts) is not None:
            return None
    return (row, tuple(facts.device_cc or ()), dtype, (facts.d_qk, facts.d_v), phase, layout, mask, bool(facts.has_sink), group, kv_off_tile)


COST_BALANCE = 16.0
"""FLOPs per byte at which the cost proxy switches from bytes to FLOPs. Chosen from the data, not the part's peak: with
16, one threshold per class fits the three B200 studies at once (prefill-shaped backward is FLOP-bound, d256 decode is
KV-byte-bound and independent of h_q, D576 MLA decode with up to 128 query heads is FLOP-bound); 8, 32 and the
part's ~280 each lose one of them."""


def log2_work(facts) -> float:
    """log2 of a roofline-shaped cost proxy, max(FLOPs / COST_BALANCE, bytes), for bf16 / f16 Q, K, V, O."""
    width = facts.d_qk + facts.d_v
    flops = 2.0 * facts.b * facts.h_q * facts.s_q * facts.s_kv * width
    nbytes = 2.0 * facts.b * (facts.h_kv * facts.s_kv + facts.h_q * facts.s_q) * width
    return math.log2(max(1.0, flops / COST_BALANCE, nbytes))


def log2_tiles(facts) -> float:
    """log2 of the grid's parallel tiles before any KV split: b * h_kv * ceil(s_q * G / 128) (packed Q rows per KV head)."""
    group = max(1, facts.h_q // max(1, facts.h_kv))
    return math.log2(max(1, facts.b * facts.h_kv * -(-facts.s_q * group // 128)))


def log2_kv_tiles(facts) -> float:
    """log2 of the logical key tiles a key-owner backward splits its work into, b * h_kv * ceil(s_kv / 128), however many query
    heads share a KV head (``tiles`` counts the query side). Few KV heads or short keys leave the launch under one wave. The launch
    is this count times a constant per head dim (two CTAs per tile at D256 on SM90), which a per-class threshold absorbs."""
    return math.log2(max(1, facts.b * facts.h_kv * -(-facts.s_kv // 128)))


def log2_q_rows(facts) -> float:
    """log2 of the query rows in flight, b * h_q * s_q: what fills the SMs when KV cannot split and one tile runs all heads."""
    return math.log2(max(1, facts.b * facts.h_q * facts.s_q))


def log2_kv(facts) -> float:
    """log2 of the KV tokens per request: what amortizes a kernel's fixed per-launch cost over its KV loop."""
    return math.log2(max(1, facts.s_kv))


def log2_q(facts) -> float:
    """log2 of the query tokens per request: separates decode-shaped graphs (one Q tile) from prefill in a class that holds both."""
    return math.log2(max(1, facts.s_q))


def log2_cluster_waves(facts) -> float:
    """log2 of the SM waves the unpacked unsplit paged plan fills: one PAGED_UNPACKED_CLUSTER_CTAS-CTA cluster per sequence's head and
    2-CTA Q tile, over the part's SMs; <= 0 within one wave. ``tiles`` counts packed Q rows per KV head, which undercounts this grid."""
    sms = facts.device_sm_count or 0
    clusters = facts.b * facts.h_q * -(-facts.s_q // (128 * PAGED_UNPACKED_CLUSTER_CTAS))
    return math.log2(max(1, PAGED_UNPACKED_CLUSTER_CTAS * clusters) / sms) if sms else math.inf


def log2_kv_over_window(facts) -> float:
    """log2 of the KV tokens per key a left window spans: how much of the score matrix the window masks; 0 without a window or when it
    spans every key."""
    s_kv = max(1, facts.s_kv)
    return 0.0 if facts.window_left is None else math.log2(s_kv / min(s_kv, facts.window_left + 1))


def _group(facts) -> float:
    return float(facts.h_q // max(1, facts.h_kv))


def _token_major_pool(facts) -> float:
    """1.0 for a token-major (NHD) paged K pool, 0.0 for head-major (HND) or dense K."""
    k = getattr(facts, "k_t", None)
    return float(bool(facts.has_paged_kv and k is not None and k.get_stride()[2] >= k.get_stride()[1]))


FEATURES = {
    "cost": log2_work,
    "tiles": log2_tiles,
    "rows": log2_q_rows,
    "kv": log2_kv,
    "q": log2_q,
    "waves": log2_cluster_waves,
    "kv_tiles": log2_kv_tiles,
    "kvw": log2_kv_over_window,
    "group": _group,
    "page": lambda facts: float(facts.page_size or 0),
    "pool_nhd": _token_major_pool,
    "total_declared": lambda facts: float(facts.max_total_seq_len_q is not None),
    "thd": lambda facts: float(bool(facts.thd)),
}
"""The scalars a class may be thresholded on; the generator picks, per class, the one its data is monotone in. A tree entry may also
split on the categorical facts its class holds (group, page size, pool order, total-Q declaration, THD Q), read as numbers."""


PART_TRANSFERS: Dict[Tuple[int, int], Tuple[Tuple[int, int], FrozenSet[str]]] = {
    # study sm103_transfer_20261031 (B300 SXM6 1100 W, cuDNN 9.29.0.17): a cost-stratified sample of each listed study's frozen
    # cc 10.0 grid (201 cases) plus 56 off-lattice holdout cases, timed on cc 10.3 and scored through the full placement:
    # regret 1.000-1.025 per family (holdout 1.000) against develop's 1.035-2.98; of 115 changed routes one is slower than
    # develop (1.11x, the 32-tile d256 boundary the cc 10.0 grid also measured as mixed). Only these studies answer for
    # cc 10.3 -- a new cc 10.0 study does not, until a transfer check names it here. Entries keyed (10, 3) themselves (a
    # study run on cc 10.3, e.g. the d256 backward below) answer first and need no transfer.
    # sm100_d256_decode_v4_924_20261116 replaces v3 after its own check (B300 SXM6 AC 1100 W, cuDNN 9.24.0.43; 80 cost-stratified
    # train cells): regret 1.002, worst 1.038; the 15 verdicts that differ from v3 run 0.861 of v3's choice, worst 1.032.
    # sm100_d576_dense_decode_rt924_20261030 replaces its parent study after the same check (20 train cells): regret 1.000.
    # sm100_d576_decode_v3_924_20261116 (D576 paged s_q 1 on the tile): a 20-cell check missed the regret bound (1.040, worst 1.339;
    # every changed verdict still beat v2, 0.751), so the class was studied on cc 10.3 itself (B300, 103 train cells): its own fit is
    # the same threshold, cost 25.503, and a fresh 20-cell cc 10.3 holdout scores 1.000 vs v2's 1.058, no cell slower.
    # sm100_paged_d64_d256_prefill_20261111 after its own check (study b300_d64_transfer_20261117: B300 SXM6 AC 1100 W, cuDNN
    # 9.24.0.43, FE 9bdf9a8ab; 76 of its d64 train cells + its 45 off-lattice d64 holdout cells through FlashInfer's paged path):
    # regret 1.020 vs today's cc 10.3 default 1.155; the 31 changed verdicts run 0.614 (worst 0.928). Unsplit short-Q d64 (the
    # GB300 nightly's 3-4x serving-prefill loss) goes 3.39 -> 1.00 on the tile. Its d256 entries are the split classes, which
    # cc 10.3 already led through the split rule.
    # sm100_d576_prefill_20261117 after its own check (B300 SXM6 AC 1100 W, cuDNN 9.24.0.43, FE 6f17f2973; all 384 of its B200 cells):
    # every twin passes, 278 changed verdicts at 0.130-0.153 of cc 10.3's default, worst 0.456.
    # sm100_d576_paged_v2_20261117 after its own check (B300 SXM6 AC 1100 W, cuDNN 9.24.0.43, FE 680f1ace7; all 264 of its B200 cells):
    # every twin passes, 261 changed verdicts at 0.225-0.230 of cc 10.3's default, worst 1.088.
    # s21_thd_gqa_packed_20261215 after its own check (B300 SXM6 1100 W, cuDNN 9.30): every packable THD cell at geomean 0.929 of the
    # backend, worst 1.068.
    (10, 3): (
        (10, 0),
        frozenset(
            {
                "sm100_d256_decode_v4_924_20261116",
                "sm100_d576_decode_v2_20261028",
                "sm100_d512_paged_decode_b100_20261030",
                "sm100_d512_paged_context_20261030",
                "sm100_d256_paged_context_20261030",
                "sm100_d576_dense_decode_rt924_20261030",
                "sm100_d576_decode_v3_924_20261116",
                "sm100_paged_d64_d256_prefill_20261111",
                "sm100_d576_prefill_20261117",
                "sm100_d576_paged_v2_20261117",
                "s21_thd_gqa_packed_20261215",
            }
        ),
    ),
    # study sm89_part_transfer_20261129 (L40S 350 W, 142 SMs, cuDNN 9.24.0.43): bf16 and f16 graphs of the A100 nightly's rows whose
    # verdict the transfer changes, timed against these studies' cc 8.0 verdicts (pre-registered holdout, scored once): 176 changed cells
    # ran 0.322 of the FE default before, every shipped class at geomean <= 1.0 and worst <= 1.10. sm80_paged_d256_q1_v3_pcie_20261118 and
    # sm80_thd_verify_d64_pcie_20261118 failed there; studies with no changed row to time stay cc 8.0 only. Study
    # sm89_l4_generalization_20261129 re-timed the transfer on an L4 (58 SMs, 72 W): 170 changed cells at 0.358, worst 1.028;
    # sm80_dense_d256_q1_v3_pcie_20261121 failed there (1.008) and is not transferred.
    (8, 9): (
        (8, 0),
        frozenset(
            {
                "sm80_d192_gqa_r5_20261112",
                "sm80_d512_decode_v3_pcie_20261121",
                "sm80_d64_verify_place_20261128",
                "sm80_decode_20261112",
                "sm80_decode_gaps_20261117",
                "sm80_dense_chunk_20261117",
                "sm80_dense_d128_gqa_v4_split_20261117",
                "sm80_dense_d128_split_key_v2_20261122",
                "sm80_dense_prefill_20261031",
                "sm80_dense_prefill_r4_20261101",
                "sm80_gen_gaps_20261117",
                "sm80_paged_d192x128_pcie_20261121",
                "sm80_paged_d192x192_swa_pcie_20261124",
                "sm80_paged_d192x192_v2_20261117",
                "sm80_paged_d256_swa_v4_pcie_20261121",
                "sm80_paged_d256_v7_pcie_20261118",
                "sm80_paged_d64_ontile_pcie_20261118",
                "sm80_paged_d64_swa_pcie_20261118",
                "sm80_paged_mtp_sink_20261117",
                "sm80_paged_wide_verify_20261117",
                "sm80_paged_wide_verify_v2_20261117",
                "sm80_paged_window_decode_pcie_20261118",
                "sm80_prefill_gaps_20261117",
                "sm80_sink_split_20261128",
            }
        ),
    ),
    # study sm86_part_transfer_20261129 (A10 150 W, 72 SMs, cuDNN 9.24.0.43), the same check: 176 changed cells at 0.270. The two d256 q1
    # cost thresholds failed there. sm80_decode_20261112 failed on one class (PART_TRANSFER_HELD_BACK); its other 13 passed a fresh A10
    # holdout (sm86_part_decode_v2_20261129): 36 changed cells at 0.112, worst 0.507.
    (8, 6): (
        (8, 0),
        frozenset(
            {
                "sm80_d192_gqa_r5_20261112",
                "sm80_d512_decode_v3_pcie_20261121",
                "sm80_d64_verify_place_20261128",
                "sm80_decode_20261112",
                "sm80_decode_gaps_20261117",
                "sm80_dense_chunk_20261117",
                "sm80_dense_d128_gqa_v4_split_20261117",
                "sm80_dense_d128_split_key_v2_20261122",
                "sm80_dense_prefill_20261031",
                "sm80_dense_prefill_r4_20261101",
                "sm80_gen_gaps_20261117",
                "sm80_paged_d192x128_pcie_20261121",
                "sm80_paged_d192x192_swa_pcie_20261124",
                "sm80_paged_d192x192_v2_20261117",
                "sm80_paged_d256_swa_v4_pcie_20261121",
                "sm80_paged_d256_v7_pcie_20261118",
                "sm80_paged_d64_ontile_pcie_20261118",
                "sm80_paged_d64_swa_pcie_20261118",
                "sm80_paged_mtp_sink_20261117",
                "sm80_paged_wide_verify_20261117",
                "sm80_paged_wide_verify_v2_20261117",
                "sm80_paged_window_decode_pcie_20261118",
                "sm80_prefill_gaps_20261117",
                "sm80_sink_split_20261128",
                "sm80_thd_verify_d64_pcie_20261118",
            }
        ),
    ),
}
"""A part with no study of its own may borrow a measured part's entries, study by study, once a transfer check timed that
study's classes on it."""


PART_TRANSFER_HELD_BACK: Dict[Tuple[int, int], FrozenSet[Tuple]] = {
    # sm86_part_transfer_20261129: sm80_decode_20261112's windowed d64 sink MTP class read 1.02 (worst 1.03) on A10.
    (8, 6): frozenset({("sdpa_fwd_prefill_sm80", (64, 64), "mtp", "dense", "window", True, "gqa")}),
}
"""Classes (row, dims, phase, layout, mask, sink, group) a part keeps on the hand rules although their study is in its transfer."""


TRANSFER_RETAINED: Dict[Tuple, Entry] = {
    # sm80_dense_chunk_v2_20261227 refit these A100 bf16 dense causal classes and was timed on A100 bf16 only. cc 8.9 / 8.6
    # (PART_TRANSFERS) and f16 d256 GQA (DTYPE_TRANSFERS) borrowed the replaced entries under transfer studies that never timed v2.
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (128, 128), "prefill", "dense", "causal_br", False, "mha", False): Entry(
        "le", 10.0, "sm80_dense_prefill_20261031", "kv"
    ),
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (128, 128), "prefill", "dense", "causal_br", False, "mha", True): Entry(
        "le", 10.758, "sm80_dense_prefill_20261031", "kv"
    ),
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (256, 256), "prefill", "dense", "causal_br", False, "mha", False): Entry(
        "ge", 6.293, "sm80_dense_prefill_20261031", "tiles"
    ),
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (256, 256), "prefill", "dense", "causal_br", False, "mha", True): Entry(
        "ge", 6.293, "sm80_dense_prefill_20261031", "tiles"
    ),
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (64, 64), "prefill", "dense", "causal_br", False, "gqa", False): Entry(
        "ge", 8.085, "sm80_dense_prefill_20261031", "q"
    ),
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (64, 64), "prefill", "dense", "causal_br", False, "gqa", True): Entry(
        "ge", 5.782, "sm80_dense_prefill_20261031", "tiles"
    ),
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (256, 256), "prefill", "dense", "causal_br", False, "gqa", False): Entry(
        "ge", 23.904, "sm80_dense_chunk_20261117"
    ),
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (256, 256), "prefill", "dense", "causal_br", False, "gqa", True): Entry(
        "ge", 28.406, "sm80_dense_chunk_20261117"
    ),
    # sm80_d64_sink_mtp_v2_20261228 (A100 bf16 only) replaced these; cc 8.9 / 8.6 (PART_TRANSFERS) and f16 (DTYPE_TRANSFERS) borrowed them.
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (64, 64), "mtp", "dense", "causal_br", True, "gqa", False): Entry("ge", 3.5, "sm80_decode_20261112", "tiles"),
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (64, 64), "mtp", "dense", "causal_br", True, "gqa", True): Entry("ge", 3.5, "sm80_decode_20261112", "tiles"),
    # sm90_paged_verify_window_sink_20261228 (H200 bf16 only) replaced these; f16 (DTYPE_TRANSFERS) borrowed them.
    ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (128, 128), "verify", "paged", "window", False, "gqa", True): Entry(
        "ge", 1.5, "sm90_paged_window_mtp_gaps_20261121", "tiles"
    ),
    ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (64, 64), "verify", "paged", "window", True, "gqa", False): Entry(
        "le", 31.153, "sm90_d64_decode_pack_split_20261201"
    ),
    ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (64, 64), "verify", "paged", "window", True, "gqa", True): Entry(
        "ge", 3.5, "sm90_d64_decode_pack_split_20261201", "q"
    ),
    # sm80_d256_paged_prefill_v8_20261228 (A100 bf16 only) replaced this; cc 8.9 / 8.6 (PART_TRANSFERS) and f16 (DTYPE_TRANSFERS) borrowed it.
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (256, 256), "prefill", "paged", "causal_br", False, "gqa", False): Entry(
        "ge", 35.357, "sm80_paged_d256_v7_pcie_20261118", "cost", ("ge", 6.5, "q")
    ),
    # sm90_d128_window_q1_20261228 (H200 bf16 only) replaced this; f16 (DTYPE_TRANSFERS) borrowed it.
    ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (128, 128), "q1", "paged", "window", False, "gqa", False): Entry(
        "le", 6.161, "sm90_paged_window_mtp_gaps_20261121", "rows"
    ),
    # sm107_d128_q1_window_mtp_verify_20261228 (Rubin bf16 only) replaced this; f16 (DTYPE_TRANSFERS) borrowed it.
    ("sdpa_fwd_prefill_sm107", (10, 7), "bf16", (128, 128), "verify", "paged", "window", False, "gqa", True): Entry(
        "ge", 5.292, "sm107_d128_window_mtp_verify_20261118", "tiles"
    ),
}
"""Base-part classes whose transfer borrowers (a part transfer or a dtype transfer) keep the entry they were validated with, after a
later study timed on the base part alone replaced it there."""


HAND_RULE_SIDES: FrozenSet[Tuple] = frozenset(
    {("sdpa_fwd_prefill_sm107", (10, 7), "bf16", (128, 128), "mtp", "paged", "window", False, "gqa", False)}
    | {
        ("sdpa_fwd_prefill_sm120", (12, 0), "bf16", (64, 64), "prefill", "paged", "causal_br", False, group, True)
        for group in ("gqa_m128", "gqa_m128p", "gqa_m64", "gqa_m64p", "mha_m128", "mha_m64")
    }
    | {
        ("sdpa_fwd_prefill_sm120", (12, 0), "bf16", heads, "prefill", "paged", "causal_br", False, group, True)
        for heads, group in (((128, 128), "gqa_m128"), ((64, 64), "gqa_m128ps"), ((128, 128), "gqa_m128ps"))
    }
    | {("sdpa_bwd_sm100_d128", (10, 0), "bf16", (128, 128), "prefill", "dense", "causal_br", False, "gqa", True)}
    | {("sdpa_fwd_prefill_sm107", (10, 7), "bf16", (128, 128), "q1", "paged", "none", False, "gqa", True)}
    | {("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (192, 128), "q1", "paged", "none", False, "mha", False)}
)
"""Class sides a placement hand rule answers while the twin keeps its table entry (sm107_d128_window_mtp_v4_20261118; the off-tile
sides of the sm120_dense_q_plan and sm120_paged_dense_q_split studies, which timed caches on the 128-key tile only; the off-tile
causal side of b200_d128_gqa_bwd_20261222, whose fitted entry lost on the holdout; the off-tile side of
sm107_d128_paged_q1_lead_20261223 and of sm90_paged_unmeasured_20261228's d192 x 128 single-row MHA, where no holdout cell
moved)."""


def _answer(entry: Entry, facts) -> Optional[bool]:
    if entry.direction == "tree":
        node = entry.tree
        while isinstance(node, tuple):
            node = node[2] if FEATURES[node[0]](facts) <= node[1] else node[3]
        return node
    if entry.direction in ("always", "never"):
        return entry.direction == "always"
    lead = _holds(entry.direction, entry.log2_work, entry.feature, facts)
    return lead and (entry.also is None or _holds(*entry.also, facts))


def _holds(direction: str, threshold: float, feature: str, facts) -> bool:
    w = FEATURES[feature](facts)
    return w >= threshold if direction == "ge" else w <= threshold


def matched_entry(row: str, facts) -> Optional[Entry]:
    """The entry :func:`lookup` answers from: the graph's own class, else a part transfer's borrowed class. A ``verify`` class
    no study answers keeps the ``prefill`` class it had before that phase existed."""
    return _matched_entry(row, facts, class_key(row, facts))


def _matched_entry(row: str, facts, key: Optional[Tuple]) -> Optional[Entry]:
    entry = _class_entry(key)
    if entry is None and key is not None and key[4] == "verify":
        entry = _class_entry(class_key(row, facts, verify=False), phase="verify")
    return entry


_VERIFY_GROUPS = {
    "sdpa_fwd_prefill_sm80": frozenset({"gqa", "gqa_unpacked"}),  # its k_prefetch / d256 engines run decode-shaped up to the verify depth
    "sdpa_fwd_prefill_sm90": frozenset({"gqa"}),
    "sdpa_fwd_prefill_sm107": frozenset({"gqa", "gqa_partial"}),
}


def verify_fallback_classes(key: Optional[Tuple]) -> Tuple[Tuple, ...]:
    """The prefill classes ``class_key(row, facts, verify=False)`` can give a graph whose verify class is ``key``: the classes
    ``_matched_entry`` falls back to while ``key`` has no entry. Empty when no graph keys ``key``. The fallback runs the prefill phase
    (``prefill_short_q`` under shape overrides); Rubin's partially packed verify group keys ``gqa`` there; an A100 dense d128 causal
    group keys ``gqa`` or ``gqa_split`` by the planner's split, which the verify class does not carry. SM90 dense d192 x 128 has no
    prefill class below the D192/V128 template's lead S_q, so its verify graphs have no fallback."""
    # Restates class_key's phase and group rules for verify graphs; test_verify_fallback_classes_follow_class_key ties the two.
    if key is None or key[4] != "verify":
        return ()
    row, _, _, dims, _, layout, mask, _, group, _ = key
    if group not in _VERIFY_GROUPS.get(row, ()) or (row == "sdpa_fwd_prefill_sm107" and layout.startswith("thd")):
        return ()
    if row == "sdpa_fwd_prefill_sm90" and dims == (192, 128) and layout == "dense":
        return ()
    phase = "prefill_short_q" if layout.endswith("_bounded") else "prefill"
    groups = ["gqa" if group == "gqa_partial" else group]
    if row == "sdpa_fwd_prefill_sm80" and (phase, layout, dims, mask, group) == ("prefill", "dense", (128, 128), "causal_br", "gqa"):
        groups.append("gqa_split")
    return tuple(key[:4] + (phase,) + key[5:8] + (g,) + key[9:] for g in groups)


DTYPE_TRANSFERS: Dict[Tuple[str, str], Tuple[str, FrozenSet[str]]] = {
    # study f16_transfer_ampere_hopper_20261129 (A100 80GB PCIe 300 W, cuDNN 9.24.0.43): f16 twins of the A100 nightly's rows whose
    # verdict the transfer changes, up to three per class, timed against these studies' bf16 verdicts (pre-registered holdout, scored
    # once): 166 changed cells ran 0.236 of develop's FE default, worst 0.950, every class at geomean <= 1.0. The other SM80 studies had no
    # changed nightly row to time and stay bf16 only. sm80_dense_chunk_20261117 and sm80_dense_d128_split_key_v2_20261122 answer only in
    # _OWN_DTYPE_UNTIMED's classes (study f16_untimed_sm80_20261129).
    ("sdpa_fwd_prefill_sm80", "f16"): (
        "bf16",
        frozenset(
            {
                "sm80_d192_gqa_r5_20261112",
                "sm80_d512_decode_v3_pcie_20261121",
                "sm80_d64_verify_place_20261128",
                "sm80_decode_20261112",
                "sm80_decode_gaps_20261117",
                "sm80_dense_chunk_20261117",
                "sm80_dense_d128_split_key_v2_20261122",
                "sm80_dense_d256_q1_v3_pcie_20261121",
                "sm80_dense_prefill_20261031",
                "sm80_dense_prefill_r4_20261101",
                "sm80_gen_gaps_20261117",
                "sm80_paged_d192x128_pcie_20261121",
                "sm80_paged_d192x192_swa_pcie_20261124",
                "sm80_paged_d192x192_v2_20261117",
                "sm80_paged_d256_q1_v3_pcie_20261118",
                "sm80_paged_d256_swa_v4_pcie_20261121",
                "sm80_paged_d256_v7_pcie_20261118",
                "sm80_paged_d64_ontile_pcie_20261118",
                "sm80_paged_d64_swa_pcie_20261118",
                "sm80_paged_mtp_sink_20261117",
                "sm80_paged_wide_verify_20261117",
                "sm80_paged_wide_verify_v2_20261117",
                "sm80_paged_window_decode_pcie_20261118",
                "sm80_prefill_gaps_20261117",
                "sm80_sink_split_20261128",
                "sm80_thd_verify_d64_pcie_20261118",
            }
        ),
    ),
    # study sm90_d128_h100_refit_20261114: 24 f16 cells of its classes timed against the bf16 entries, none slower than the measured
    # default beyond the noise band. study f16_transfer_ampere_hopper_20261129 (H100 80GB HBM3 700 W, cuDNN 9.24.0.43): f16 twins of the
    # H200 nightly's rows whose verdict the transfer changes, timed against the other studies' bf16 verdicts: 87 changed cells ran 0.224
    # of develop's FE default, worst 1.019, every class at geomean <= 1.0. study sm90_q1_whole_pack_refit_20261211: its 140 holdout
    # cells timed in f16 (H200, cuDNN 9.24.0.43 / 9.30.0.21) against develop's f16 default: every entry's changed cells at geomean
    # 0.38-0.79, worst 1.038.
    ("sdpa_fwd_prefill_sm90", "f16"): (
        "bf16",
        frozenset(
            {
                "sm90_d128_h100_refit_20261114",
                "sm90_d192x128_dense_sink_verify_v2_20261118",
                "sm90_d192x128_verify_20261118",
                "sm90_d64_sink_mtp_20261118",
                "sm90_d64_decode_pack_split_20261201",
                "sm90_d64_window_decode_20261201",
                "sm90_decode_20261112",
                "sm90_decode_gaps_20261117",
                "sm90_dense_d256_chunk_v2_20261117",
                "sm90_dense_d256_q1_fullpack_h100_20261118",
                "sm90_mha_mtp_v2_20261117",
                "sm90_paged_decode_gaps_20261118",
                "sm90_paged_unmeasured_20261228",
                "sm90_paged_window_mtp_gaps_20261121",
                "sm90_paged_window_q1_v2_20261121",
                "sm90_q1_decode_resplit_20261124",
                "sm90_q1_whole_pack_refit_20261211",
            }
        ),
    ),
    # study sm100_paged_f16_transfer_20261112: FlashInfer's exact paged f16 prefill timed against these studies' bf16 verdicts.
    # sm100_d256_decode_v4_924_20261116: 32 of its train cells timed in f16 (B200, cuDNN 9.24.0.43): regret 1.000, worst 1.015.
    # sm100_paged_unpacked_short_q_20261128: study sm100_paged_unpacked_f16_transfer_20261128 timed f16 graphs of its classes against
    # its bf16 entries (pre-registered holdouts, cuDNN 9.24.0.43): 60 changed cells per board ran 0.816 (B200, worst 1.038) and 0.661
    # (B300, worst 0.864) of the measured default.
    # study f16_transfer_sm100_20261129 (B200 1000 W and B300 SXM6 1100 W, cuDNN 9.24.0.43): f16 twins of the GB200 / GB300 nightly rows
    # whose verdict the transfer changes, up to three per class, timed against the other studies' bf16 verdicts: 49 changed cells ran
    # 0.615 (B200) and 47 ran 0.557 (B300) of the FE default before, every shipped class at geomean <= 1.0 and worst <= 1.10.
    # sm100_d128_window_prefill_unpacked_20261118 failed (1.04, worst 1.11; its bf16 twins lose there too) and is not transferred.
    # sm100_q1_paged_d64_d128_v2_20261227: its 144 holdout cells timed in f16 (B200, cuDNN 9.24.0.43, cold) passed the bf16 rules'
    # net-value bar on both D64 class sides (changed-cell geomean 0.938 / 0.888, net time saved > 0).
    # sm100_q1_paged_d64_wide_group_v3_20261227: its 96 holdout cells timed in f16 (same board and backend) passed the same bar on both
    # sides (changed-cell geomean 0.603 / 0.617, no losing cell).
    # sm100_q1_paged_d128_v4_20261227: its 168 holdout cells timed in f16 (same board and backend) passed the same bar on both D128
    # sides (changed-cell geomean 0.886 / 0.928).
    # sm100_q1_paged_d128_swap_ab_20261231: its 80 holdout cells timed in f16 (B200, cuDNN 9.24.0.43 and 9.30.0.39) under the bf16 rules:
    # changed-cell geomean 0.921 / 0.904 (G 16 off the tile, no losing cell); G 2-8 on the tile changed no cell. Its 40 G 16 on-tile
    # holdout2 cells in f16 under the bf16 tree: changed-cell geomean 0.717 / 0.711, no losing cell.
    # sm100_q1_paged_untimed_v5_20261228: its 172 holdout cells timed in f16 (same board and backend) passed the same bar on all six class sides
    # (changed-cell geomean 0.163-0.586, net time saved > 0).
    # sm100_window_decode_famkey_20261229: its 144 holdout cells timed in f16 (B200, cuDNN 9.24.0.43 and 9.30.0.39) passed the bf16 rules'
    # bar on both swap-AB class sides (changed-cell geomean 0.843-0.874 / 0.796-0.801, worst 1.083).
    # sm100_window_decode_g16_20261230: its 80 holdout cells timed in f16 (B200, cuDNN 9.24.0.43 and 9.30.0.39) under the bf16 rule: changed-cell
    # geomean 0.813 / 0.854, net time saved 328 / 242 us, worst 1.140.
    # sm100_window_decode_v930_20261230: its 120 holdout cells timed in f16 (B200, cuDNN 9.24.0.43 and 9.30.0.39) under the bf16 rule: changed-cell
    # geomean 0.827 / 0.760, net time saved 1822 / 1417 us, worst 1.131.
    ("sdpa_fwd_prefill_sm100", "f16"): (
        "bf16",
        frozenset(
            {
                "dense_d128_split_key_bw_20261123",
                "sm100_d192x128_paged_924_20261123",
                "sm100_d192x128_swa_sink_v2_20261121",
                "sm100_d256_decode_v4_924_20261116",
                "sm100_d256_paged_context_20261030",
                "sm100_d512_paged_context_20261030",
                "sm100_d512_paged_decode_b100_20261030",
                "sm100_d576_decode_v3_924_20261116",
                "sm100_d576_dense_decode_rt924_20261030",
                "sm100_paged_d64_d256_prefill_20261111",
                "sm100_paged_unpacked_short_q_20261128",
                "sm100_prefill_d192_gaps_20261118",
                "sm100_q1_paged_d128_swap_ab_20261231",
                "sm100_q1_paged_d128_v4_20261227",
                "sm100_q1_paged_d64_d128_v2_20261227",
                "sm100_q1_paged_d64_wide_group_v3_20261227",
                "sm100_q1_paged_untimed_v5_20261228",
                "sm100_swa_prefill_20261031",
                "sm100_window_decode_famkey_20261229",
                "sm100_window_decode_g16_20261230",
                "sm100_window_decode_v930_20261230",
                "sm100_window_decode_v2_20261121",
                "sm103_swa_prefill_20261031",
            }
        ),
    ),
    # study f16_transfer_sm120_20261129 (RTX PRO 6000 Blackwell Server Edition 600 W, 188 SMs, cuDNN 9.24.0.43): f16 twins of the RTX
    # nightly's rows whose verdict the transfer changes, up to three per class, timed against these studies' bf16 verdicts (pre-registered
    # holdout, scored once): 26 changed cells at 0.534 of the FE default before. sm120_paged_d64_swa_sink_mtp_20261121 failed (1.013, worst
    # 1.035); the other SM120 studies had no changed nightly row to time. sm120_dense_q_plan_v2_20261217 timed its own f16 holdout cells
    # (f16 runs the bf16 plans): its classes passed in f16 on 9.24 and 9.30, as did sm120_paged_dense_q_split_20261218's.
    ("sdpa_fwd_prefill_sm120", "f16"): (
        "bf16",
        frozenset(
            {
                "sm120_decode_20261112",
                "sm120_dense_q_plan_v2_20261217",
                "sm120_paged_d128_body_20261117",
                "sm120_paged_dense_q_split_20261218",
                "sm120_paged_window_decode_20261117",
            }
        ),
    ),
    # study f16_transfer_rubin_20261127: Rubin f16 paged / dense MTP and decode timed against these studies' bf16 verdicts (208 SMs, a
    # pre-registered 115-cell holdout): the 53 changed f16 cells ran 0.107 of the measured default, worst 1.031.
    # study f16_transfer_rubin_gen_20261129 (208 SMs): f16 twins of the Rubin nightly's decode and verify rows of three more studies
    # (d512 / D576 q1, d192 x 128 sink verify, d128 window verify), timed against their bf16 verdicts in a pre-registered holdout: the 22
    # changed cells ran 0.262 of the FE default before, worst 0.569. Study f16_transfer_rubin_gen2_20261129 adds sm107_window_gaps_20261118's
    # decode / verify classes (DTYPE_TRANSFER_PHASES): 24 changed cells at 0.195, worst 0.485. Study f16_transfer_rubin_gen3_20261129 adds
    # the prefill studies' MTP / verify answers, verify graphs included where they fall back to a prefill class: 63 changed cells at
    # 0.068, worst 0.966.
    # study rubin_f16_prefill_20261127: Rubin f16 prefill (paged THD, ragged THD, dense chunks) timed against the bf16 verdicts of the
    # prefill studies below, except the classes in DTYPE_TRANSFER_EXCLUDED, gated relative to the bf16 twin (S12).
    # studies sm107_thd_short_q_{d64,d128}_f16_20261227: the same short-Q graphs timed in FP16 and held out pass every key the BF16
    # studies lead.
    ("sdpa_fwd_prefill_sm107", "f16"): (
        "bf16",
        frozenset(
            {
                "dense_d128_split_key_bw_20261123",
                "rubin_paged_unpacked_bands_20261128",
                "rubin_paged_unpacked_waves_20261128",
                "sm107_d128_paged_mtp_unpacked_20261118",
                "sm107_d128_window_mtp_verify_20261118",
                "sm107_d192x128_sink_verify_20261118",
                "sm107_decode_q1_20261112",
                "sm107_dense_decode_20261031",
                "sm107_paged_mtp_20261110",
                "sm107_paged_prefill_20261109",
                "sm107_paged_wide_gaps_20261118",
                "sm107_thd_prefill_20261111",
                "sm107_thd_ragged_gqa_v2_20261122",
                "sm107_thd_short_q_d128_bf16_20261227",
                "sm107_thd_short_q_d64_bf16_20261227",
                "sm107_thd_te_prefill_20261122",
                "sm107_window_gaps_20261118",
            }
        ),
    ),
    # Backward. Study f16_bwd_transfer_20261129 (v2, pre-registered, fresh cells; B200 / B300 / 208-SM Rubin / A100 80GB / RTX PRO 6000):
    # f16 twins of the classes these bf16 studies lead ran 0.143-0.891 of develop's FE default per board and unit, worst 1.039, every class
    # at geomean <= 1.0. The other bf16-only backward studies changed no timed cell and stay bf16 only; sm80_bwd_grad_*, sm120_bwd_*
    # and sm121_* have native f16 studies. sm100_det_bwd_headsplit_20261223's f16 check: its 80 holdout cells re-timed in f16 on B200 / B300
    # ran 0.529-0.897 of the backend-first default per class, worst 0.997.
    ("sdpa_bwd_sm80", "f16"): ("bf16", frozenset({"sm80_det_bwd_narrow_window_20261117"})),
    ("sdpa_bwd_sm100_d128", "f16"): ("bf16", frozenset({"sm100_det_bwd_20261122", "sm100_det_bwd_headsplit_20261223"})),
    ("sdpa_bwd_sm100_d256", "f16"): ("bf16", frozenset({"sm100_d256_bwd_dense_20261122"})),
    ("sdpa_bwd_sm107", "f16"): ("bf16", frozenset({"sm107_d256_bwd_causal_v2_20261122"})),
    ("sdpa_bwd_sm120", "f16"): ("bf16", frozenset({"sm120_det_bwd_20261117"})),
}
"""A dtype with no study of its own may borrow another dtype's entries on a row, study by study, once a transfer check timed
those studies' classes in it."""

DTYPE_TRANSFER_EXCLUDED: Dict[Tuple[str, str], FrozenSet[Tuple[Tuple[int, int], str]]] = {
    # study rubin_f16_prefill_20261127: the borrowed bf16 verdicts lost on Rubin f16 nonpaged THD at d128 / d192 x 128 (long caches past
    # the measured range of sm107_thd_te_prefill_20261122, and FlashInfer's d128 / d192 x 128 declarations); these keep the hand rules.
    ("sdpa_fwd_prefill_sm107", "f16"): frozenset(
        (dims, layout) for dims in ((128, 128), (192, 128)) for layout in ("thd", "thd_ragged", "thd_bounded", "thd_ragged_bounded")
    ),
}
"""(dims, layout) classes whose prefill graphs a transfer leaves to the hand rules although their study is transferred."""


_OWN_DTYPE_DENSE_PREFILL: Dict[Tuple[str, Tuple[int, int], str], Tuple[Tuple[int, int], ...]] = {
    # sm80_f16_dense_prefill_20261106 and sm80_dense_prefill_f16_20261107: A100 f16 dense prefill without a sink at these widths.
    ("sdpa_fwd_prefill_sm80", (8, 0), "f16"): ((64, 64), (128, 128), (256, 256)),
    # cc 8.9 / 8.6 borrow the A100 entries (PART_TRANSFERS); their f16 dense prefill in the A100 f16 studies' scope keeps the hand rules too.
    ("sdpa_fwd_prefill_sm80", (8, 9), "f16"): ((64, 64), (128, 128), (256, 256)),
    ("sdpa_fwd_prefill_sm80", (8, 6), "f16"): ((64, 64), (128, 128), (256, 256)),
    # sm103_dense_prefill_bf16_20261107's f16 holdout: B300 f16 dense prefill without a sink at these widths keeps the hand rules.
    ("sdpa_fwd_prefill_sm100", (10, 3), "f16"): ((64, 64), (128, 128), (192, 192)),
}


_SM80_F16_UNTIMED = frozenset({((128, 128), "causal_br", "gqa_split"), ((256, 256), "causal_br", "gqa")})
_OWN_DTYPE_UNTIMED: Dict[Tuple[str, Tuple[int, int], str], FrozenSet[Tuple]] = {
    # (dims, mask, group) classes inside a width above that no study of the dtype timed: sm80_f16_dense_prefill_20261106 timed d128
    # over S_kv <= 35k before the split key existed, and sm80_dense_prefill_f16_20261107 timed d256 mask-free only. Study
    # f16_untimed_sm80_20261129 (cuDNN 9.24.0.43; f16 nightly rows of these classes, pre-registered, scored once per part): A100 16 changed
    # cells at 0.561 (worst 0.702), L40S 0.451 (worst 1.028), A10 0.506 (worst 1.007); every class passed on every part.
    ("sdpa_fwd_prefill_sm80", (8, 0), "f16"): _SM80_F16_UNTIMED,
    ("sdpa_fwd_prefill_sm80", (8, 9), "f16"): _SM80_F16_UNTIMED,
    ("sdpa_fwd_prefill_sm80", (8, 6), "f16"): _SM80_F16_UNTIMED,
}


def _timed_in_own_dtype(key: Tuple) -> bool:
    """A class a study of the graph's own dtype timed: its own entries or the hand rules answer there, never a dtype transfer."""
    if key[4:6] != ("prefill", "dense") or key[3] not in _OWN_DTYPE_DENSE_PREFILL.get(key[:3], ()) or key[7]:
        return False
    return (key[3], key[6], key[8]) not in _OWN_DTYPE_UNTIMED.get(key[:3], ())


_RUBIN_F16_DECODE_PHASES = frozenset({"q1", "mtp", "verify"})
DTYPE_TRANSFER_PHASES: Dict[Tuple[str, str], Dict[str, FrozenSet[str]]] = {
    # f16_transfer_rubin_gen*_20261129 timed these studies' decode / verify classes only; their prefill classes keep the hand rules.
    ("sdpa_fwd_prefill_sm107", "f16"): {
        study: _RUBIN_F16_DECODE_PHASES
        for study in (
            "sm107_d128_window_mtp_verify_20261118",
            "sm107_d192x128_sink_verify_20261118",
            "sm107_decode_q1_20261112",
            "sm107_paged_wide_gaps_20261118",
            "sm107_window_gaps_20261118",
        )
    },
}
"""Transferred studies that lend only some class phases (gated on the graph's own phase); a study not listed lends every phase."""


def _class_entry(key: Optional[Tuple], phase: Optional[str] = None) -> Optional[Entry]:
    """``phase`` is the graph's own phase when ``key`` is the prefill class a verify graph falls back to: a dtype transfer's phases
    gate on it."""
    entry = _measured_entry(key)
    if entry is None and key is not None and (key[0], key[2]) in DTYPE_TRANSFERS and not _timed_in_own_dtype(key):
        base, studies = DTYPE_TRANSFERS[(key[0], key[2])]
        base_key = key[:2] + (base,) + key[3:]
        borrowed = TRANSFER_RETAINED.get(base_key) or _measured_entry(base_key)
        if borrowed is None or borrowed.study not in studies:
            return None
        phases = DTYPE_TRANSFER_PHASES.get((key[0], key[2]), {}).get(borrowed.study)
        own = phase or key[4]
        excluded = own.startswith("prefill") and (key[3], key[5]) in DTYPE_TRANSFER_EXCLUDED.get((key[0], key[2]), frozenset())
        entry = None if excluded or (phases is not None and own not in phases) else borrowed
    return entry


def _measured_entry(key: Optional[Tuple]) -> Optional[Entry]:
    if key is None:
        return None
    entry = TABLE.get(key)
    if entry is not None:
        return entry
    if key[1] not in PART_TRANSFERS or key[:1] + key[3:9] in PART_TRANSFER_HELD_BACK.get(key[1], ()):
        return None
    base, studies = PART_TRANSFERS[key[1]]
    base_key = key[:1] + (base,) + key[2:]
    entry = TRANSFER_RETAINED.get(base_key) or TABLE.get(base_key)
    return entry if entry is not None and entry.study in studies else None


SMALL_PART_TRAILS: Dict[Tuple[str, Tuple[int, int]], Tuple[int, FrozenSet[Tuple]]] = {
    # study h20_d256_q1_20261129 (H20 500 W, 78 SMs, cuDNN 9.24.0.43; pre-registered holdout on fresh nightly rows, scored once): dense d256 q1
    # GQA trailing ran 0.833 of the FE default before over 12 changed cells (worst 0.930); its entry was fit on 132-SM parts, where it leads.
    # The paged d256 q1 class failed there (worst 1.171) and keeps its entry. H100 PCIe (114 SMs) leads both (same_cc_small_parts_audit).
    ("sdpa_fwd_prefill_sm90", (9, 0)): (100, frozenset({((256, 256), "q1", "dense", "none", False, "gqa")})),
}
"""Classes (dims, phase, layout, mask, sink, group) that trail on a part of the row's cc with fewer SMs than the bound, whatever the cc's
entries say: those entries were fit on larger parts."""

NON_BSHD_TRAILS: Dict[Tuple[str, Tuple[int, int]], FrozenSet[Tuple]] = {
    # study sm90_bwd_xfer_20261212 (pre-registered transfer of sm90_bwd_20261211 to BHSD tensors on H100 / H200 SXM and to H100 PCIe,
    # 114 SMs, scored once): every class held on PCIe; these two passed on BSHD but not on BHSD.
    ("sdpa_bwd_sm90", (9, 0)): frozenset({((128, 128), "prefill", "dense", "causal_br", False, "gqa"), ((256, 256), "prefill", "dense", "none", False, "gqa")}),
    # study sm8x_bwd_bhsd_xfer_20261226 (pre-registered transfer of sm89_bwd_grad_20261225 and sm80_bwd_grad_20261225 to BHSD tensors on
    # L40S and A100 PCIe 40GB, their holdout cells, scored once): every A100 class held; these two L40S classes did not off the tile.
    ("sdpa_bwd_sm89", (8, 9)): frozenset(
        {((64, 64), "prefill_det", "dense", "causal_br", False, "mha"), ((64, 64), "prefill_det", "dense", "window", False, "mha")}
    ),
}
"""Classes (dims, phase, layout, mask, sink, group) that trail on a graph whose Q/K/V/O are not all in BSHD physical order, whatever the
row's entries say: those entries were fit on BSHD tensors."""


def divisor_pack_key(row: str, facts) -> Optional[Tuple]:
    """The class a Rubin decode / verify graph whose GQA group does not divide the 128-row tile had while the row packed only
    divisors of it: ``gqa_unpacked`` up to the decode depth, ``gqa_partial`` at verify depth. None for every other graph. The row
    now packs such groups whole, which reads K/V once where those classes' FROST plans read it per head, so their measured
    FROST answers still hold (placement.place consults them first)."""
    if row != "sdpa_fwd_prefill_sm107":
        return None
    key = class_key(row, facts)
    if key is None or key[8] != "gqa" or key[4] not in ("q1", "mtp", "verify"):
        return None
    group = facts.h_q // facts.h_kv
    if group <= 1 or 128 % group == 0:
        return None
    return key[:8] + ("gqa_partial" if key[4] == "verify" else "gqa_unpacked",) + key[9:]


def lookup(row: str, facts, key: Optional[Tuple] = None) -> Optional[bool]:
    """The measured verdict for ``facts`` in its class, or in ``key`` when given; None where no entry answers."""
    key = class_key(row, facts) if key is None else key
    small = None if key is None else SMALL_PART_TRAILS.get(key[:2])
    if small is not None and 0 < (facts.device_sm_count or 0) < small[0] and key[3:9] in small[1]:
        return False
    if key is not None and not facts.bshd_layout and key[3:9] in NON_BSHD_TRAILS.get(key[:2], ()):
        return False
    entry = _matched_entry(row, facts, key)
    return None if entry is None else _answer(entry, facts)


# ---------------------------------------------------------------------------------------------------------------- generated
# benchmark/placement_gen/gen.py --emit; one block per study, keys sorted. Do not edit by hand.
TABLE: Dict[Tuple, Entry] = {
    # study sm100_d256_decode_v4_924_20261116 (full-power B200, cuDNN 9.24.0.43; v3's frozen 448-cell grid re-timed with the backend's
    # split-KV reduction kernel counted, see benchmark/placement_gen/README.md)
    ("sdpa_fwd_prefill_sm100", (10, 0), "bf16", (256, 256), "q1", "dense", "none", False, "gqa", False): Entry(
        "ge", 23.507, "sm100_d256_decode_v4_924_20261116"
    ),
    ("sdpa_fwd_prefill_sm100", (10, 0), "bf16", (256, 256), "q1", "dense", "none", False, "gqa", True): Entry(
        "ge", 4.5, "sm100_d256_decode_v4_924_20261116", "tiles"
    ),
    ("sdpa_fwd_prefill_sm100", (10, 0), "bf16", (256, 256), "q1", "paged", "none", False, "gqa", False): Entry(
        "always", None, "sm100_d256_decode_v4_924_20261116"
    ),
    ("sdpa_fwd_prefill_sm100", (10, 0), "bf16", (256, 256), "q1", "paged", "none", False, "gqa", True): Entry(
        "always", None, "sm100_d256_decode_v4_924_20261116"
    ),
    # study sm100_q1_paged_d64_d128_v2_20261227 (B200 1000 W, cold timing, cuDNN 9.24.0.43 fit, 9.24 + 9.30.0.32 holdout): unwindowed paged single-row
    # packed GQA decode at D64, FE-native and FlashInfer graphs; FROST leads up to a cost ceiling, from a cache floor. Its D128 rules ship
    # under sm100_q1_paged_d128_v4_20261227 below.
    ("sdpa_fwd_prefill_sm100", (10, 0), "bf16", (64, 64), "q1", "paged", "none", False, "gqa", False): Entry(
        "le", 29.181, "sm100_q1_paged_d64_d128_v2_20261227", "cost", ("ge", 9.989, "kv")
    ),
    ("sdpa_fwd_prefill_sm100", (10, 0), "bf16", (64, 64), "q1", "paged", "none", False, "gqa", True): Entry(
        "le", 30.427, "sm100_q1_paged_d64_d128_v2_20261227", "cost", ("ge", 9.908, "kv")
    ),
    # study sm100_paged_d128_tree_20261229 (benchmark/placement_gen/tree; B200 1000 W, cuDNN 9.30.0.39, S12 paired-clock ABBA):
    # verdict trees for paged d128 GQA causal prefill, bf16 and f16 pooled; THD Q at groups 3-16 only (elsewhere a None leaf
    # leaves the hand rules to decide). cc 10.0: 660 train cells, a fresh 150-cell holdout.
    # fmt: off
    ('sdpa_fwd_prefill_sm100', (10, 0), 'bf16', (128, 128), 'prefill', 'paged', 'causal_br', False, 'gqa', False): Entry("tree", None, "sm100_paged_d128_tree_20261229", tree=('thd', 0.5, None, ('group', 2.5, None, ('group', 16.5, ('kv_tiles', 3.084963, False, ('q', 9.292481, ('cost', 26.775373, ('total_declared', 0.5, True, False), ('q', 7.292481, True, ('group', 6.5, ('cost', 32.453445, True, ('kv', 16.792481, False, True)), True))), ('thd', 0.5, ('group', 7.5, False, ('page', 24.0, False, True)), True))), None)))),
    ('sdpa_fwd_prefill_sm100', (10, 0), 'f16', (128, 128), 'prefill', 'paged', 'causal_br', False, 'gqa', False): Entry("tree", None, "sm100_paged_d128_tree_20261229", tree=('thd', 0.5, None, ('group', 2.5, None, ('group', 16.5, ('kv_tiles', 3.084963, False, ('q', 9.292481, ('cost', 26.775373, ('total_declared', 0.5, True, False), ('q', 7.292481, True, ('group', 6.5, ('cost', 32.453445, True, ('kv', 16.792481, False, True)), True))), ('thd', 0.5, ('group', 7.5, False, ('page', 24.0, False, True)), True))), None)))),
    ('sdpa_fwd_prefill_sm100', (10, 0), 'bf16', (128, 128), 'prefill', 'paged', 'causal_br', False, 'gqa', True): Entry("tree", None, "sm100_paged_d128_tree_20261229", tree=('thd', 0.5, None, ('group', 2.5, None, ('group', 16.5, ('cost', 25.881043, ('thd', 0.5, ('cost', 23.781121, ('kv', 6.292481, False, ('kv_tiles', 2.292481, False, True)), True), ('kv', 7.509795, False, ('waves', -0.916972, True, False))), ('group', 3.5, ('kv_tiles', 12.011888, ('rows', 14.12337, True, False), True), ('kv', 17.000148, True, ('thd', 0.5, False, True)))), None)))),
    ('sdpa_fwd_prefill_sm100', (10, 0), 'f16', (128, 128), 'prefill', 'paged', 'causal_br', False, 'gqa', True): Entry("tree", None, "sm100_paged_d128_tree_20261229", tree=('thd', 0.5, None, ('group', 2.5, None, ('group', 16.5, ('cost', 25.881043, ('thd', 0.5, ('cost', 23.781121, ('kv', 6.292481, False, ('kv_tiles', 2.292481, False, True)), True), ('kv', 7.509795, False, ('waves', -0.916972, True, False))), ('group', 3.5, ('kv_tiles', 12.011888, ('rows', 14.12337, True, False), True), ('kv', 17.000148, True, ('thd', 0.5, False, True)))), None)))),
    ('sdpa_fwd_prefill_sm100', (10, 0), 'bf16', (128, 128), 'prefill', 'paged_bounded', 'causal_br', False, 'gqa', False): Entry("tree", None, "sm100_paged_d128_tree_20261229", tree=('thd', 0.5, None, ('group', 2.5, None, ('group', 16.5, ('kv', 16.5, ('tiles', 7.953445, ('page', 24.0, True, False), True), ('rows', 32.775373, ('rows', 31.084963, ('pool_nhd', 0.5, True, False), False), True)), None)))),
    ('sdpa_fwd_prefill_sm100', (10, 0), 'f16', (128, 128), 'prefill', 'paged_bounded', 'causal_br', False, 'gqa', False): Entry("tree", None, "sm100_paged_d128_tree_20261229", tree=('thd', 0.5, None, ('group', 2.5, None, ('group', 16.5, ('kv', 16.5, ('tiles', 7.953445, ('page', 24.0, True, False), True), ('rows', 32.775373, ('rows', 31.084963, ('pool_nhd', 0.5, True, False), False), True)), None)))),
    # cc 10.3 (GB300, cuDNN 9.30.0.39; q1 pools also scored on 9.24.0.43): 1,100 train cells, a fresh 250-cell holdout.
    ('sdpa_fwd_prefill_sm100', (10, 3), 'bf16', (128, 128), 'prefill', 'paged', 'causal_br', False, 'gqa', False): Entry("tree", None, "sm100_paged_d128_tree_20261229", tree=('thd', 0.5, None, ('group', 2.5, None, ('group', 16.5, ('kv_tiles', 2.792481, False, ('kv', 8.292481, ('cost', 26.696158, False, True), ('q', 7.292481, True, ('thd', 0.5, ('kv', 11.377444, ('cost', 30.860336, True, ('group', 5.5, False, True)), ('rows', 20.199372, True, False)), ('group', 3.5, ('kv_tiles', 9.792481, True, ('waves', 5.00696, False, True)), True))))), None)))),
    ('sdpa_fwd_prefill_sm100', (10, 3), 'f16', (128, 128), 'prefill', 'paged', 'causal_br', False, 'gqa', False): Entry("tree", None, "sm100_paged_d128_tree_20261229", tree=('thd', 0.5, None, ('group', 2.5, None, ('group', 16.5, ('kv_tiles', 2.792481, False, ('kv', 8.292481, ('cost', 26.696158, False, True), ('q', 7.292481, True, ('thd', 0.5, ('kv', 11.377444, ('cost', 30.860336, True, ('group', 5.5, False, True)), ('rows', 20.199372, True, False)), ('group', 3.5, ('kv_tiles', 9.792481, True, ('waves', 5.00696, False, True)), True))))), None)))),
    ('sdpa_fwd_prefill_sm100', (10, 3), 'bf16', (128, 128), 'prefill', 'paged', 'causal_br', False, 'gqa', True): Entry("tree", None, "sm100_paged_d128_tree_20261229", tree=('thd', 0.5, None, ('group', 2.5, None, ('group', 16.5, ('cost', 25.881043, ('thd', 0.5, ('cost', 23.781121, ('kv', 6.292481, False, ('kv_tiles', 2.292481, False, True)), True), ('kv', 7.509795, False, ('waves', -0.955446, True, False))), ('group', 3.5, ('kv', 11.332348, False, True), ('kv', 8.038408, ('cost', 26.669925, False, ('q', 7.292481, True, ('kv_tiles', 7.660964, True, False))), ('cost', 38.670681, True, ('cost', 38.997406, False, True))))), None)))),
    ('sdpa_fwd_prefill_sm100', (10, 3), 'f16', (128, 128), 'prefill', 'paged', 'causal_br', False, 'gqa', True): Entry("tree", None, "sm100_paged_d128_tree_20261229", tree=('thd', 0.5, None, ('group', 2.5, None, ('group', 16.5, ('cost', 25.881043, ('thd', 0.5, ('cost', 23.781121, ('kv', 6.292481, False, ('kv_tiles', 2.292481, False, True)), True), ('kv', 7.509795, False, ('waves', -0.955446, True, False))), ('group', 3.5, ('kv', 11.332348, False, True), ('kv', 8.038408, ('cost', 26.669925, False, ('q', 7.292481, True, ('kv_tiles', 7.660964, True, False))), ('cost', 38.670681, True, ('cost', 38.997406, False, True))))), None)))),
    ('sdpa_fwd_prefill_sm100', (10, 3), 'bf16', (128, 128), 'prefill', 'paged_bounded', 'causal_br', False, 'gqa', False): Entry("tree", None, "sm100_paged_d128_tree_20261229", tree=('thd', 0.5, None, ('group', 2.5, None, ('group', 16.5, True, None)))),
    ('sdpa_fwd_prefill_sm100', (10, 3), 'f16', (128, 128), 'prefill', 'paged_bounded', 'causal_br', False, 'gqa', False): Entry("tree", None, "sm100_paged_d128_tree_20261229", tree=('thd', 0.5, None, ('group', 2.5, None, ('group', 16.5, True, None)))),
    ('sdpa_fwd_prefill_sm100', (10, 3), 'bf16', (128, 128), 'q1', 'paged', 'none', False, 'gqa', False): Entry("tree", None, "sm100_paged_d128_tree_20261229", tree=('thd', 0.5, None, ('group', 2.5, None, ('group', 16.5, ('kv', 9.0, ('thd', 0.5, True, False), ('thd', 0.5, ('cost', 23.457575, False, ('tiles', 6.292481, ('kv', 11.5, True, ('kv_tiles', 8.292481, True, ('waves', -1.162965, ('kv_tiles', 10.792481, True, False), True))), ('page', 48.0, True, False))), True)), None)))),
    ('sdpa_fwd_prefill_sm100', (10, 3), 'f16', (128, 128), 'q1', 'paged', 'none', False, 'gqa', False): Entry("tree", None, "sm100_paged_d128_tree_20261229", tree=('thd', 0.5, None, ('group', 2.5, None, ('group', 16.5, ('kv', 9.0, ('thd', 0.5, True, False), ('thd', 0.5, ('cost', 23.457575, False, ('tiles', 6.292481, ('kv', 11.5, True, ('kv_tiles', 8.292481, True, ('waves', -1.162965, ('kv_tiles', 10.792481, True, False), True))), ('page', 48.0, True, False))), True)), None)))),
    ('sdpa_fwd_prefill_sm100', (10, 3), 'bf16', (128, 128), 'q1', 'paged', 'none', False, 'gqa', True): Entry("tree", None, "sm100_paged_d128_tree_20261229", tree=('thd', 0.5, None, ('group', 2.5, None, ('group', 16.5, ('kv', 9.22431, ('thd', 0.5, ('page', 96.0, False, ('tiles', 5.5, False, True)), False), ('thd', 0.5, False, True)), None)))),
    ('sdpa_fwd_prefill_sm100', (10, 3), 'f16', (128, 128), 'q1', 'paged', 'none', False, 'gqa', True): Entry("tree", None, "sm100_paged_d128_tree_20261229", tree=('thd', 0.5, None, ('group', 2.5, None, ('group', 16.5, ('kv', 9.22431, ('thd', 0.5, ('page', 96.0, False, ('tiles', 5.5, False, True)), False), ('thd', 0.5, False, True)), None)))),
    # fmt: on
    # study sm100_q1_paged_d128_v4_20261227 (B200 1000 W, cold timing; GB200 check): sm100_q1_paged_d64_d128_v2_20261227's frozen D128 rules,
    # re-scored on fresh head pairs (G2-G32) and re-timed v2 holdout cells with the cluster-reduce split at 148 and 152 SMs.
    ("sdpa_fwd_prefill_sm100", (10, 0), "bf16", (128, 128), "q1", "paged", "none", False, "gqa", False): Entry(
        "le", 30.195, "sm100_q1_paged_d128_v4_20261227", "cost", ("ge", 9.696, "kv")
    ),
    ("sdpa_fwd_prefill_sm100", (10, 0), "bf16", (128, 128), "q1", "paged", "none", False, "gqa", True): Entry(
        "le", 15.364, "sm100_q1_paged_d128_v4_20261227", "kv"
    ),
    # study sm100_q1_paged_d128_swap_ab_20261231 (B200 1000 W and GB200, cold timing, cuDNN 9.24.0.43 and 9.30.0.39): the swap-AB bodies of
    # the classes above, keyed apart (`_sm100_q1_paged_d128_swap_ab_rows`). Fitted where the holdout passed (G 16 on the tile: a second,
    # fresh holdout); the other sides keep the entries above, under their study.
    ("sdpa_fwd_prefill_sm100", (10, 0), "bf16", (128, 128), "q1", "paged", "none", False, "gqa_swap_ab", False): Entry(
        "le", 30.324, "sm100_q1_paged_d128_swap_ab_20261231", "cost", ("ge", 9.904, "kv")
    ),
    ("sdpa_fwd_prefill_sm100", (10, 0), "bf16", (128, 128), "q1", "paged", "none", False, "gqa_swap_ab", True): Entry(
        "le", 15.364, "sm100_q1_paged_d128_v4_20261227", "kv"
    ),
    # G 16 on the tile: the entry above, or FROST at any cache past 2^9.696 keys when the launch has fewer tile units than SMs (log2 6.281).
    ("sdpa_fwd_prefill_sm100", (10, 0), "bf16", (128, 128), "q1", "paged", "none", False, "gqa_swap_ab16", False): Entry(
        "tree",
        None,
        "sm100_q1_paged_d128_swap_ab_20261231",
        tree=("tiles", 6.281, ("kv", 9.696, False, True), ("kv", 9.696, False, ("cost", 30.195, True, False))),
    ),
    ("sdpa_fwd_prefill_sm100", (10, 0), "bf16", (128, 128), "q1", "paged", "none", False, "gqa_swap_ab16", True): Entry(
        "ge", 1.953, "sm100_q1_paged_d128_swap_ab_20261231", "tiles", ("ge", 9.574, "kv")
    ),
    # study sm100_q1_paged_d64_wide_group_v3_20261227 (B200 1000 W, cold timing, cuDNN 9.24.0.43 fit, 9.24 + 9.30.0.32 holdout, GB200 check):
    # whole packs at GQA group 16 / 32 (`_sm100_q1_paged_d64_wide_group`); FROST leads the whole class.
    ("sdpa_fwd_prefill_sm100", (10, 0), "bf16", (64, 64), "q1", "paged", "none", False, "gqa_wide", False): Entry(
        "always", None, "sm100_q1_paged_d64_wide_group_v3_20261227"
    ),
    ("sdpa_fwd_prefill_sm100", (10, 0), "bf16", (64, 64), "q1", "paged", "none", False, "gqa_wide", True): Entry(
        "always", None, "sm100_q1_paged_d64_wide_group_v3_20261227"
    ),
    # study sm100_q1_paged_untimed_v5_20261228 (B200 1000 W, cold timing, cuDNN 9.24.0.43 fit, 9.24 + 9.30.0.38 holdout, GB200 check): padded-Q D64 at
    # GQA group 64 / 128 (`_sm100_q1_paged_d64_xwide_group`) and THD Q over the page pool at D64 (power-of-two groups 2-32) and D128
    # (groups 2-32). FROST leads padded G64 / G128 always, THD D64 off the KV tile always and on it past a KV floor, THD D128 on the
    # KV tile past a KV floor and off it up to a KV-tile ceiling.
    ("sdpa_fwd_prefill_sm100", (10, 0), "bf16", (64, 64), "q1", "paged", "none", False, "gqa_xwide", False): Entry(
        "always", None, "sm100_q1_paged_untimed_v5_20261228"
    ),
    ("sdpa_fwd_prefill_sm100", (10, 0), "bf16", (64, 64), "q1", "paged", "none", False, "gqa_xwide", True): Entry(
        "always", None, "sm100_q1_paged_untimed_v5_20261228"
    ),
    ("sdpa_fwd_prefill_sm100", (10, 0), "bf16", (64, 64), "q1", "paged", "none", False, "gqa_thd", False): Entry(
        "ge", 10.629, "sm100_q1_paged_untimed_v5_20261228", "kv"
    ),
    ("sdpa_fwd_prefill_sm100", (10, 0), "bf16", (64, 64), "q1", "paged", "none", False, "gqa_thd", True): Entry(
        "always", None, "sm100_q1_paged_untimed_v5_20261228"
    ),
    ("sdpa_fwd_prefill_sm100", (10, 0), "bf16", (128, 128), "q1", "paged", "none", False, "gqa_thd", False): Entry(
        "ge", 9.696, "sm100_q1_paged_untimed_v5_20261228", "kv"
    ),
    ("sdpa_fwd_prefill_sm100", (10, 0), "bf16", (128, 128), "q1", "paged", "none", False, "gqa_thd", True): Entry(
        "le", 10.647, "sm100_q1_paged_untimed_v5_20261228", "tiles"
    ),
    # study sm100_window_decode_v2_20261121: windowed paged single-row decode, each cc fit on its own board (B200 for cc 10.0, B300
    # for cc 10.3). FROST leads between a grid floor and a rows / cost ceiling; partial packs key apart (`_sm100_window_decode_partial_pack`),
    # and unpacked groups keep no entry.
    # study sm100_window_decode_v930_20261230 replaces the single-Q class on the KV tile (B200 and GB200, cuDNN 9.24.0.43 and 9.30.0.39);
    # its launch-form, fold and backend-version terms are `placement._sm100_window_decode_single_q_trails`.
    ("sdpa_fwd_prefill_sm100", (10, 0), "bf16", (128, 128), "q1", "paged", "window", False, "gqa", False): Entry(
        "le", 10.696, "sm100_window_decode_v930_20261230", "tiles", ("ge", 11.044, "kv")
    ),
    ("sdpa_fwd_prefill_sm100", (10, 0), "bf16", (128, 128), "q1", "paged", "window", False, "gqa", True): Entry(
        "le", 11.246, "sm100_window_decode_v2_20261121", "rows", ("ge", 6.904, "tiles")
    ),
    ("sdpa_fwd_prefill_sm100", (10, 0), "bf16", (128, 128), "q1", "paged", "window", False, "gqa_swap_ab", False): Entry(
        "le", 9.624, "sm100_window_decode_famkey_20261229", "kvw", ("ge", 11.357, "kv")
    ),
    ("sdpa_fwd_prefill_sm100", (10, 0), "bf16", (128, 128), "q1", "paged", "window", False, "gqa_swap_ab", True): Entry(
        "le", 12.085, "sm100_window_decode_famkey_20261229", "rows", ("ge", 6.696, "tiles")
    ),
    # study sm100_window_decode_g16_20261230: G = 16 off the KV tile runs the swap-AB tile's sixteen-row body (B200 and GB200, cuDNN
    # 9.24.0.43 and 9.30.0.39); FROST leads below a grid ceiling once the cache is long.
    ("sdpa_fwd_prefill_sm100", (10, 0), "bf16", (128, 128), "q1", "paged", "window", False, "gqa_swap_ab16", True): Entry(
        "le", 10.489, "sm100_window_decode_g16_20261230", "tiles", ("ge", 12.01, "kv")
    ),
    ("sdpa_fwd_prefill_sm100", (10, 0), "bf16", (128, 128), "q1", "paged", "window", False, "gqa_partial", False): Entry(
        "le", 11.246, "sm100_window_decode_v2_20261121", "rows", ("ge", 7.292, "tiles")
    ),
    ("sdpa_fwd_prefill_sm100", (10, 0), "bf16", (128, 128), "q1", "paged", "window", False, "gqa_partial", True): Entry(
        "le", 27.861, "sm100_window_decode_v2_20261121", "cost", ("ge", 15.704, "kv")
    ),
    ("sdpa_fwd_prefill_sm100", (10, 0), "bf16", (64, 64), "q1", "paged", "window", False, "gqa", False): Entry(
        "le", 32.422, "sm100_window_decode_v2_20261121", "cost", ("ge", 6.292, "tiles")
    ),
    ("sdpa_fwd_prefill_sm100", (10, 0), "bf16", (64, 64), "q1", "paged", "window", False, "gqa", True): Entry(
        "le", 11.377, "sm100_window_decode_v2_20261121", "rows", ("ge", 6.292, "tiles")
    ),
    ("sdpa_fwd_prefill_sm100", (10, 3), "bf16", (128, 128), "q1", "paged", "window", False, "gqa", False): Entry(
        "le", 11.246, "sm100_window_decode_v2_20261121", "rows", ("ge", 6.696, "tiles")
    ),
    ("sdpa_fwd_prefill_sm100", (10, 3), "bf16", (128, 128), "q1", "paged", "window", False, "gqa", True): Entry(
        "le", 10.453, "sm100_window_decode_v2_20261121", "rows", ("ge", 6.696, "tiles")
    ),
    ("sdpa_fwd_prefill_sm100", (10, 3), "bf16", (128, 128), "q1", "paged", "window", False, "gqa_partial", False): Entry(
        "le", 11.246, "sm100_window_decode_v2_20261121", "rows", ("ge", 7.292, "tiles")
    ),
    ("sdpa_fwd_prefill_sm100", (10, 3), "bf16", (128, 128), "q1", "paged", "window", False, "gqa_partial", True): Entry(
        "le", 27.861, "sm100_window_decode_v2_20261121", "cost", ("ge", 16.744, "kv")
    ),
    ("sdpa_fwd_prefill_sm100", (10, 3), "bf16", (64, 64), "q1", "paged", "window", False, "gqa", False): Entry(
        "le", 32.422, "sm100_window_decode_v2_20261121", "cost", ("ge", 6.292, "tiles")
    ),
    ("sdpa_fwd_prefill_sm100", (10, 3), "bf16", (64, 64), "q1", "paged", "window", False, "gqa", True): Entry(
        "le", 11.377, "sm100_window_decode_v2_20261121", "rows", ("ge", 6.292, "tiles")
    ),
    # study sm100_d576_prefill_20261117 (B200 1000 W, cuDNN 9.24.0.43, FE 8014a2c75; benchmark/attention_inference's context graph:
    # absorbed-MLA (576, 512) MQA prefill chunks, h_q 8-128, b 1-16, S_q 8-2048, KV 4k-128k on and off the tile; dense BSHD and paged
    # THD with an exact total-Q; 320 train cells). FROST's prefill_d512_f16_2x2 leads everywhere: changed train cells 0.137-0.149
    # (worst 0.452); holdout at fresh h_q, scored once, 0.110-0.196 (worst 0.431). Only h_kv 1 was measured. cc 10.3 borrows these
    # entries (PART_TRANSFERS). Edge supplements at S_q 5-7 and over squares / short caches (edge_supp_20261117) passed the dense twin
    # (0.29-0.33); the paged twin is retired (1.157 on a b 1 square of 32 off the tile).
    ("sdpa_fwd_prefill_sm100", (10, 0), "bf16", (576, 512), "prefill", "dense", "causal_br", False, "gqa", False): Entry(
        "always", None, "sm100_d576_prefill_20261117"
    ),
    ("sdpa_fwd_prefill_sm100", (10, 0), "bf16", (576, 512), "prefill", "dense", "causal_br", False, "gqa", True): Entry(
        "always", None, "sm100_d576_prefill_20261117"
    ),
    # study sm100_d576_paged_v2_20261117 (B200 1000 W, cuDNN 9.24.0.43, FE 5841acc2e; paged THD exact total-Q absorbed-MLA (576, 512)
    # MQA causal prefill over the class's whole range: chunks S_q 5-2048 over KV 256-128k and squares 8-4096, on and off the tile;
    # 200 train cells). On the tile `always` (changed train 0.240), off it from cost 2^20.47 (0.224); holdout at fresh h_q, scored once,
    # 0.209 / 0.231 (worst 1.034). cc 10.3 borrows it (PART_TRANSFERS).
    ("sdpa_fwd_prefill_sm100", (10, 0), "bf16", (576, 512), "prefill", "paged", "causal_br", False, "gqa", False): Entry(
        "always", None, "sm100_d576_paged_v2_20261117"
    ),
    ("sdpa_fwd_prefill_sm100", (10, 0), "bf16", (576, 512), "prefill", "paged", "causal_br", False, "gqa", True): Entry(
        "ge", 20.472, "sm100_d576_paged_v2_20261117"
    ),
    # study sm100_d576_decode_v2_20261028 (full-power B200, cuDNN 9.28.0.38; frozen 128-case grid on the tile + the same grid off it)
    ("sdpa_fwd_prefill_sm100", (10, 0), "bf16", (576, 512), "mtp", "paged", "causal_br", False, "gqa", False): Entry(
        "always", None, "sm100_d576_decode_v2_20261028"
    ),
    ("sdpa_fwd_prefill_sm100", (10, 0), "bf16", (576, 512), "mtp", "paged", "causal_br", False, "gqa", True): Entry(
        "always", None, "sm100_d576_decode_v2_20261028"
    ),
    # study sm100_d576_decode_v3_924_20261116 (on the tile only): v2's grid with the backend re-timed on a full-power B200 at cuDNN
    # 9.24.0.43 (its split-KV reduction counted) plus a 40-cell supplement at cost 24.5-27 timed at develop 5304d19df; fresh 20-cell
    # boundary holdout: regret 1.059 vs v2's 1.293, no cell slower, 9 faster. Off the tile and MTP keep v2 (no holdout cell moved).
    ("sdpa_fwd_prefill_sm100", (10, 0), "bf16", (576, 512), "q1", "paged", "none", False, "gqa", False): Entry(
        "ge", 25.503, "sm100_d576_decode_v3_924_20261116"
    ),
    # study sm100_d576_decode_v4_20261226 (off the tile; v2 + v3 grids re-timed at cuDNN 9.24 and 9.30). Its GB300 holdout failed, so
    # cc 10.3 keeps v3 / v2 through its own entries: an off-the-tile entry needs its on-the-tile twin under the same cc.
    ("sdpa_fwd_prefill_sm100", (10, 0), "bf16", (576, 512), "q1", "paged", "none", False, "gqa", True): Entry(
        "ge", 5.055, "sm100_d576_decode_v4_20261226", "kv_tiles"
    ),
    ("sdpa_fwd_prefill_sm100", (10, 3), "bf16", (576, 512), "q1", "paged", "none", False, "gqa", False): Entry(
        "ge", 25.503, "sm100_d576_decode_v3_924_20261116"
    ),
    ("sdpa_fwd_prefill_sm100", (10, 3), "bf16", (576, 512), "q1", "paged", "none", False, "gqa", True): Entry("ge", 26.131, "sm100_d576_decode_v2_20261028"),
    # study sm100_d512_paged_decode_b100_20261030 (cc 10.0 B100 850 W, cuDNN 9.29.0.17; 120 on-tile + 27 off-tile cells, one KV head,
    # h_q 8-128, b 1-128, S_kv 4k-128k, page 16/64, fill 0.25/1; the same threshold on the B200 grid: regret 1.002)
    ("sdpa_fwd_prefill_sm100", (10, 0), "bf16", (512, 512), "q1", "paged", "none", False, "gqa", False): Entry(
        "ge", 26.5, "sm100_d512_paged_decode_b100_20261030"
    ),
    ("sdpa_fwd_prefill_sm100", (10, 0), "bf16", (512, 512), "q1", "paged", "none", False, "gqa", True): Entry(
        "ge", 26.486, "sm100_d512_paged_decode_b100_20261030"
    ),
    # study sm100_d512_paged_context_20261030 (cuDNN 9.29.0.17; one KV head, h_q 8-128, THD Q 16-8192 over S_kv 16-128k, b 1-4; B200 for
    # the 512+ grid, B100 for off-tile and short-KV cells; short KV runs the kernel's fixed cost, so the on-tile class reads S_kv)
    ("sdpa_fwd_prefill_sm100", (10, 0), "bf16", (512, 512), "prefill", "paged", "causal_br", False, "gqa", False): Entry(
        "ge", 9.0, "sm100_d512_paged_context_20261030", "kv"
    ),
    ("sdpa_fwd_prefill_sm100", (10, 0), "bf16", (512, 512), "prefill", "paged", "causal_br", False, "gqa", True): Entry(
        "ge", 30.5, "sm100_d512_paged_context_20261030"
    ),
    # study sm100_d256_paged_context_20261030 (cuDNN 9.29.0.17; GQA 4-32x, THD Q 16-8192 over S_kv 16-128k, page 16/64, b 1-4; same split
    # of parts as the d512 context study)
    ("sdpa_fwd_prefill_sm100", (10, 0), "bf16", (256, 256), "prefill", "paged", "causal_br", False, "gqa", False): Entry(
        "ge", 9.0, "sm100_d256_paged_context_20261030", "kv"
    ),
    ("sdpa_fwd_prefill_sm100", (10, 0), "bf16", (256, 256), "prefill", "paged", "causal_br", False, "gqa", True): Entry(
        "ge", 28.999, "sm100_d256_paged_context_20261030"
    ),
    # study sm100_paged_d64_d256_prefill_20261111 (full-power B200, cuDNN 9.24.0.43; FlashInfer's paged cudnn path, recorded facts;
    # bf16 HND page 16/64, GQA 2-16, causal: D64 / D256 b 1-16, Q 8-1024, KV 2k-64k on and off the 128-key tile, plus D64 short
    # KV 128-1536, b 32-128 and Q 1024-8192; 752 train cells). Its ``gqa_split`` classes (the row's packed split, #2471) keep no
    # entry: the hand rule's split arm leads exactly those graphs. D256 unsplit keeps sm100_d256_paged_context_20261030's entries above.
    ("sdpa_fwd_prefill_sm100", (10, 0), "bf16", (64, 64), "prefill", "paged", "causal_br", False, "gqa", False): Entry(
        "le", 11.5, "sm100_paged_d64_d256_prefill_20261111", "kv"
    ),
    ("sdpa_fwd_prefill_sm100", (10, 0), "bf16", (64, 64), "prefill", "paged", "causal_br", False, "gqa", True): Entry(
        "le", 12.026, "sm100_paged_d64_d256_prefill_20261111", "kv"
    ),
    ("sdpa_fwd_prefill_sm100", (10, 0), "bf16", (64, 64), "prefill_short_q", "paged", "causal_br", False, "gqa", False): Entry(
        "ge", 7.5, "sm100_paged_d64_d256_prefill_20261111", "kv"
    ),
    ("sdpa_fwd_prefill_sm100", (10, 0), "bf16", (64, 64), "prefill_short_q", "paged", "causal_br", False, "gqa", True): Entry(
        "ge", 8.219, "sm100_paged_d64_d256_prefill_20261111", "kv"
    ),
    # study sm100_paged_unpacked_short_q_20261128 (cuDNN 9.24.0.43; the inference harness's paged context graph, bf16 THD causal d128
    # that the row runs unpacked and unsplit: MHA and groups 2 / 3 / 5 / 6 / 7, S_q 16-192, b 1-64, 2049-131072 keys, pages 16 / 64).
    # cc 10.0: B200 1000 W, 360 train cells plus a 200-cell probe, 188 keyed `prefill_short_q`. cc 10.3: B300 1100 W, the same 360
    # train cells, 158 keyed.
    ("sdpa_fwd_prefill_sm100", (10, 3), "bf16", (128, 128), "prefill_short_q", "paged", "causal_br", False, "gqa", False): Entry(
        "always", None, "sm100_paged_unpacked_short_q_20261128"
    ),
    ("sdpa_fwd_prefill_sm100", (10, 3), "bf16", (128, 128), "prefill_short_q", "paged", "causal_br", False, "gqa", True): Entry(
        "always", None, "sm100_paged_unpacked_short_q_20261128"
    ),
    ("sdpa_fwd_prefill_sm100", (10, 3), "bf16", (128, 128), "prefill_short_q", "paged", "causal_br", False, "mha", False): Entry(
        "always", None, "sm100_paged_unpacked_short_q_20261128"
    ),
    ("sdpa_fwd_prefill_sm100", (10, 3), "bf16", (128, 128), "prefill_short_q", "paged", "causal_br", False, "mha", True): Entry(
        "always", None, "sm100_paged_unpacked_short_q_20261128"
    ),
    ("sdpa_fwd_prefill_sm100", (10, 0), "bf16", (128, 128), "prefill_short_q", "paged", "causal_br", False, "gqa", False): Entry(
        "always", None, "sm100_paged_unpacked_short_q_20261128"
    ),
    ("sdpa_fwd_prefill_sm100", (10, 0), "bf16", (128, 128), "prefill_short_q", "paged", "causal_br", False, "gqa", True): Entry(
        "le", 38.306, "sm100_paged_unpacked_short_q_20261128"
    ),
    ("sdpa_fwd_prefill_sm100", (10, 0), "bf16", (128, 128), "prefill_short_q", "paged", "causal_br", False, "mha", False): Entry(
        "always", None, "sm100_paged_unpacked_short_q_20261128"
    ),
    ("sdpa_fwd_prefill_sm100", (10, 0), "bf16", (128, 128), "prefill_short_q", "paged", "causal_br", False, "mha", True): Entry(
        "always", None, "sm100_paged_unpacked_short_q_20261128"
    ),
    # study sm100_d576_dense_decode_rt924_20261030: study sm100_d576_dense_decode_20261030's grid (dense K/V, h_q 8-128, b 1-128,
    # S_kv 4k-128k; off the tile KV cannot split, so the unsplit tile follows b * h_q) with the backend re-timed on a full-power B200
    # at cuDNN 9.24.0.43, its split-KV reduction counted; FROST times from the original study; fresh 24-cell holdout at develop
    # 5304d19df: regret 1.000 vs the old entries' 1.031, no cell slower
    ("sdpa_fwd_prefill_sm100", (10, 0), "bf16", (576, 512), "q1", "dense", "none", False, "gqa", False): Entry(
        "ge", 25.588, "sm100_d576_dense_decode_rt924_20261030"
    ),
    ("sdpa_fwd_prefill_sm100", (10, 0), "bf16", (576, 512), "q1", "dense", "none", False, "gqa", True): Entry(
        "ge", 8.293, "sm100_d576_dense_decode_rt924_20261030", "rows"
    ),
    # study sm107_paged_prefill_20261109 (208-SM Rubin, cuDNN 9.30.0.2; FlashInfer's paged cudnn path, recorded graph facts; bf16
    # D128 / D192x128 / D256 causal chunks and squares, MHA / GQA 4-8 / MQA, b 1-16, s_q 5-8192, page 16 / 64, HND / NHD; 953
    # train cells; D128 keeps the hand-written paged rules (no feature splits its GQA class); 96 off-tile + 48 on-tile holdout cells:
    # the entries never >5% behind the measured default, geo regret 1.00-1.02 vs 1.97-6.01; FROST also 0.03-0.61 of the backend on
    # the dense-Q decode graph at s_q 5-16)
    ("sdpa_fwd_prefill_sm107", (10, 7), "bf16", (192, 128), "prefill", "paged", "causal_br", False, "gqa", False): Entry(
        "ge", 9.0, "sm107_paged_prefill_20261109", "kv"
    ),
    ("sdpa_fwd_prefill_sm107", (10, 7), "bf16", (192, 128), "prefill", "paged", "causal_br", False, "gqa", True): Entry(
        "always", None, "sm107_paged_prefill_20261109"
    ),
    ("sdpa_fwd_prefill_sm107", (10, 7), "bf16", (192, 128), "prefill", "paged", "causal_br", False, "mha", False): Entry(
        "ge", 9.0, "sm107_paged_prefill_20261109", "kv"
    ),
    ("sdpa_fwd_prefill_sm107", (10, 7), "bf16", (192, 128), "prefill", "paged", "causal_br", False, "mha", True): Entry(
        "always", None, "sm107_paged_prefill_20261109"
    ),
    ("sdpa_fwd_prefill_sm107", (10, 7), "bf16", (256, 256), "prefill", "paged", "causal_br", False, "gqa", False): Entry(
        "always", None, "sm107_paged_prefill_20261109"
    ),
    ("sdpa_fwd_prefill_sm107", (10, 7), "bf16", (256, 256), "prefill", "paged", "causal_br", False, "gqa", True): Entry(
        "always", None, "sm107_paged_prefill_20261109"
    ),
    ("sdpa_fwd_prefill_sm107", (10, 7), "bf16", (256, 256), "prefill", "paged", "causal_br", False, "mha", False): Entry(
        "always", None, "sm107_paged_prefill_20261109"
    ),
    ("sdpa_fwd_prefill_sm107", (10, 7), "bf16", (256, 256), "prefill", "paged", "causal_br", False, "mha", True): Entry(
        "always", None, "sm107_paged_prefill_20261109"
    ),
    # study sm107_paged_mtp_20261110 (208-SM Rubin, cuDNN 9.30.0.3; benchmark/attention_inference's paged generation graph: dense Q,
    # shuffled HND page pool, per-request KV, recorded graph facts; bf16 MTP rows s_q 2-4 under the bottom-right diagonal at
    # d64 (sink, sink + window 128, neither) / d128 / d256 GQA and d512 / D576xV512 absorbed MLA and GQA; GQA 4-128, b 1-256,
    # page 16 / 32 / 64, declared KV 16 to 1M on and off the tile; calls timed N per captured graph; 1421 train cells (incl. a
    # consumed first holdout) + a fresh 144-cell holdout: never >5% behind the measured default. The absorbed-MLA s_q == 1 classes
    # are not included: d512 lost 1.32x on the holdout at h_kv 2, and D576 was not measured at h_kv > 1)
    ("sdpa_fwd_prefill_sm107", (10, 7), "bf16", (128, 128), "mtp", "paged", "causal_br", False, "gqa", False): Entry("ge", 18.793, "sm107_paged_mtp_20261110"),
    ("sdpa_fwd_prefill_sm107", (10, 7), "bf16", (128, 128), "mtp", "paged", "causal_br", False, "gqa", True): Entry("ge", 22.325, "sm107_paged_mtp_20261110"),
    ("sdpa_fwd_prefill_sm107", (10, 7), "bf16", (256, 256), "mtp", "paged", "causal_br", False, "gqa", False): Entry(
        "ge", 7.5, "sm107_paged_mtp_20261110", "kv"
    ),
    ("sdpa_fwd_prefill_sm107", (10, 7), "bf16", (256, 256), "mtp", "paged", "causal_br", False, "gqa", True): Entry(
        "ge", 7.011, "sm107_paged_mtp_20261110", "kv"
    ),
    ("sdpa_fwd_prefill_sm107", (10, 7), "bf16", (512, 512), "mtp", "paged", "causal_br", False, "gqa", False): Entry(
        "always", None, "sm107_paged_mtp_20261110"
    ),
    ("sdpa_fwd_prefill_sm107", (10, 7), "bf16", (512, 512), "mtp", "paged", "causal_br", False, "gqa", True): Entry("always", None, "sm107_paged_mtp_20261110"),
    ("sdpa_fwd_prefill_sm107", (10, 7), "bf16", (576, 512), "mtp", "paged", "causal_br", False, "gqa", False): Entry(
        "always", None, "sm107_paged_mtp_20261110"
    ),
    ("sdpa_fwd_prefill_sm107", (10, 7), "bf16", (576, 512), "mtp", "paged", "causal_br", False, "gqa", True): Entry("always", None, "sm107_paged_mtp_20261110"),
    ("sdpa_fwd_prefill_sm107", (10, 7), "bf16", (64, 64), "mtp", "paged", "causal_br", False, "gqa", False): Entry("ge", 7.5, "sm107_paged_mtp_20261110", "kv"),
    ("sdpa_fwd_prefill_sm107", (10, 7), "bf16", (64, 64), "mtp", "paged", "causal_br", False, "gqa", True): Entry(
        "ge", 5.749, "sm107_paged_mtp_20261110", "kv"
    ),
    ("sdpa_fwd_prefill_sm107", (10, 7), "bf16", (64, 64), "mtp", "paged", "causal_br", True, "gqa", False): Entry("ge", 7.5, "sm107_paged_mtp_20261110", "kv"),
    ("sdpa_fwd_prefill_sm107", (10, 7), "bf16", (64, 64), "mtp", "paged", "causal_br", True, "gqa", True): Entry("ge", 6.915, "sm107_paged_mtp_20261110", "kv"),
    ("sdpa_fwd_prefill_sm107", (10, 7), "bf16", (64, 64), "mtp", "paged", "window", True, "gqa", False): Entry("always", None, "sm107_paged_mtp_20261110"),
    ("sdpa_fwd_prefill_sm107", (10, 7), "bf16", (64, 64), "mtp", "paged", "window", True, "gqa", True): Entry("always", None, "sm107_paged_mtp_20261110"),
    # study sm107_paged_wide_gaps_20261118 (208-SM Rubin, cuDNN 9.30.0.8; the inference benchmark's paged generation graph, page 64,
    # bottom-right causal; mean of 100 cold launches under 1 ms; D576xV512 MLA over one KV head, d512 and d192x192 GQA; S_q 5-1024 in
    # the prefill classes (spec-decode verify keys `prefill` on SM107), 2-4 at d192 MTP; b 1-128, KV 8k-128k on and off the tile;
    # 504 train cells + a 96-cell holdout at fresh head pairs, scored once: changed 0.018-0.072 of the default, worst 0.299;
    # vr200 run-561 gate: 18 rows at 0.011, worst 0.035)
    ("sdpa_fwd_prefill_sm107", (10, 7), "bf16", (192, 192), "mtp", "paged", "causal_br", False, "gqa", False): Entry(
        "always", None, "sm107_paged_wide_gaps_20261118"
    ),
    ("sdpa_fwd_prefill_sm107", (10, 7), "bf16", (192, 192), "mtp", "paged", "causal_br", False, "gqa", True): Entry(
        "always", None, "sm107_paged_wide_gaps_20261118"
    ),
    ("sdpa_fwd_prefill_sm107", (10, 7), "bf16", (192, 192), "prefill", "paged", "causal_br", False, "gqa", False): Entry(
        "always", None, "sm107_paged_wide_gaps_20261118"
    ),
    ("sdpa_fwd_prefill_sm107", (10, 7), "bf16", (192, 192), "prefill", "paged", "causal_br", False, "gqa", True): Entry(
        "always", None, "sm107_paged_wide_gaps_20261118"
    ),
    ("sdpa_fwd_prefill_sm107", (10, 7), "bf16", (512, 512), "prefill", "paged", "causal_br", False, "gqa", False): Entry(
        "always", None, "sm107_paged_wide_gaps_20261118"
    ),
    ("sdpa_fwd_prefill_sm107", (10, 7), "bf16", (512, 512), "prefill", "paged", "causal_br", False, "gqa", True): Entry(
        "always", None, "sm107_paged_wide_gaps_20261118"
    ),
    ("sdpa_fwd_prefill_sm107", (10, 7), "bf16", (576, 512), "prefill", "paged", "causal_br", False, "gqa", False): Entry(
        "always", None, "sm107_paged_wide_gaps_20261118"
    ),
    ("sdpa_fwd_prefill_sm107", (10, 7), "bf16", (576, 512), "prefill", "paged", "causal_br", False, "gqa", True): Entry(
        "always", None, "sm107_paged_wide_gaps_20261118"
    ),
    # study sm107_d128_paged_mtp_unpacked_20261118 (Rubin, cuDNN 9.30.0.8; the inference benchmark's paged generation graph, page 16, padded
    # Q, bottom-right causal, full cache: d128 MTP at GQA groups the row does not pack whole, 3-12; mean of 100 cold launches; 900 train
    # cells, b 1-128, KV 2k-128k on and off the tile). FROST runs these unpacked with a KV split: on the tile it leads below cost 2^36.7
    # (447 of 450 train cells changed at 0.548, worst 1.043), off it below 2^9.25 query rows (180 at 0.293, worst 0.997). Holdout at fresh
    # head pairs, scored once: 24 changed at 0.334 (worst 0.906) / 14 at 0.146 (worst 0.226).
    ("sdpa_fwd_prefill_sm107", (10, 7), "bf16", (128, 128), "mtp", "paged", "causal_br", False, "gqa_unpacked", False): Entry(
        "le", 36.696, "sm107_d128_paged_mtp_unpacked_20261118"
    ),
    ("sdpa_fwd_prefill_sm107", (10, 7), "bf16", (128, 128), "mtp", "paged", "causal_br", False, "gqa_unpacked", True): Entry(
        "le", 9.246, "sm107_d128_paged_mtp_unpacked_20261118", "rows"
    ),
    # study sm107_d192x128_dense_q1_20261228 (208-SM Rubin, cuDNN 9.30.0.38 fit, 9.29.0.40 scored; 9.24 builds no backend plan for this graph; dense
    # D192 x V128 GQA single-row decode, 160 train cells, a 60-cell holdout at fresh head pairs scored once per backend). Past the
    # cost threshold FROST runs 0.66-0.68 of the backend on the holdout's changed cells with no loser.
    ("sdpa_fwd_prefill_sm107", (10, 7), "bf16", (192, 128), "q1", "dense", "none", False, "gqa", False): Entry(
        "ge", 25.828, "sm107_d192x128_dense_q1_20261228"
    ),
    ("sdpa_fwd_prefill_sm107", (10, 7), "bf16", (192, 128), "q1", "dense", "none", False, "gqa", True): Entry("ge", 25.31, "sm107_d192x128_dense_q1_20261228"),
    # study sm107_d192x128_sink_verify_20261118 (Rubin, cuDNN 9.30.0.8; mimo swa spec-decode verify: the inference benchmark's paged
    # generation graph, page 16, padded Q, S_q 5-16, window 128 / 512 + attention sink; 768 train cells at groups 6-16, b 1-128, KV 8k /
    # 128k on and off the tile; 48 holdout cells at fresh head pairs and windows, scored once). Groups the row packs whole lead from 2^2
    # parallel tiles (holdout 0.464 / 0.381): under it, 12-25 us b 1-2 graphs, the study's event timing and the nightly's profiler disagree
    # past 10% (amendment 2). Partial packs (gqa_partial) lead up to 2^6.5 parallel tiles (0.681 / 0.711).
    ("sdpa_fwd_prefill_sm107", (10, 7), "bf16", (192, 128), "verify", "paged", "window", True, "gqa", False): Entry(
        "ge", 2.0, "sm107_d192x128_sink_verify_20261118", "tiles"
    ),
    ("sdpa_fwd_prefill_sm107", (10, 7), "bf16", (192, 128), "verify", "paged", "window", True, "gqa", True): Entry(
        "ge", 2.0, "sm107_d192x128_sink_verify_20261118", "tiles"
    ),
    ("sdpa_fwd_prefill_sm107", (10, 7), "bf16", (192, 128), "verify", "paged", "window", True, "gqa_partial", False): Entry(
        "le", 6.5, "sm107_d192x128_sink_verify_20261118", "tiles"
    ),
    ("sdpa_fwd_prefill_sm107", (10, 7), "bf16", (192, 128), "verify", "paged", "window", True, "gqa_partial", True): Entry(
        "le", 6.5, "sm107_d192x128_sink_verify_20261118", "tiles"
    ),
    # study sm107_d128_window_mtp_verify_20261118 (Rubin, cuDNN 9.30.0.8; windowed paged d128 spec-decode verify priced at the 104th
    # commit's split; 1200 train cells at groups 2-16, windows 128-2048; 84 holdout cells at fresh head pairs and windows 256 / 1024, scored
    # once): groups the row packs whole lead from 2^10.8 query rows on the tile (holdout 0.733) and 2^5.3 parallel tiles off it (0.271).
    # Partial packs keep the backend; the MTP twin failed its holdout (1.557), so the 91st commit's MTP entries stay.
    # study sm107_d128_q1_window_mtp_verify_20261228 (208-SM Rubin, cuDNN 9.30.0.38 fit, 9.29.0.40 scored; 9.24 builds no backend plan here; paged
    # d128 GQA windowed verify and MTP, page 16, groups that divide the tile, windows 128-2048; 160 train cells per family, 32-cell holdouts at
    # fresh head pairs, then 48 more at groups 3 / 5 / 6 / 7, scored once per backend): verify off the tile leads (holdout 0.82-0.87 of
    # the old default, worst 1.31) and so does MTP off the tile (0.75-0.78, worst 1.01). Verify on the tile keeps the older entry: a
    # group-6 cell (8 x 24/4 heads, 8 rows, 128k keys, window 512) runs FROST 1.39x the backend. The MTP on-tile side and the dense
    # single-row decode family failed or had no changed holdout cell and get no entry.
    ("sdpa_fwd_prefill_sm107", (10, 7), "bf16", (128, 128), "verify", "paged", "window", False, "gqa", False): Entry(
        "ge", 10.792, "sm107_d128_window_mtp_verify_20261118", "rows"
    ),
    ("sdpa_fwd_prefill_sm107", (10, 7), "bf16", (128, 128), "verify", "paged", "window", False, "gqa", True): Entry(
        "always", None, "sm107_d128_q1_window_mtp_verify_20261228"
    ),
    # study rubin_paged_thd_pack_v4_20261202 (208-SM Rubin, cuDNN 9.30.0.17; the inference benchmark's paged context graph (THD Q, keyed
    # `prefill_thd`; dense-Q prefill and verify keep the `prefill` entries),
    # bottom-right causal or windowed, at the packing head; mean of 100 cold launches; train = v3's 284 cells pooled (D512 / D192x192,
    # KV 16-16384 on and off the tile, whole / partial / unpacked GQA groups keyed apart), fresh 90-cell holdout at new head pairs and
    # windows, scored once: changed 0.60-0.88 of the default, worst 1.060, and no holdout cell of these classes leads slower than the
    # backend. Windowed D192 failed the holdout both ways (no feature separates it): whole packs keep the v3 rules (v4 refit the same
    # thresholds), unpacked groups keep the earlier `always`. Classes whose holdout changed no cell keep their earlier entries)
    ("sdpa_fwd_prefill_sm107", (10, 7), "bf16", (192, 192), "prefill_thd", "paged", "causal_br", False, "gqa", False): Entry(
        "ge", 22.585, "rubin_paged_thd_pack_v4_20261202"
    ),
    ("sdpa_fwd_prefill_sm107", (10, 7), "bf16", (192, 192), "prefill_thd", "paged", "causal_br", False, "gqa", True): Entry(
        "ge", 21.199, "rubin_paged_thd_pack_v4_20261202"
    ),
    ("sdpa_fwd_prefill_sm107", (10, 7), "bf16", (192, 192), "prefill_thd", "paged", "causal_br", False, "gqa_unpacked", False): Entry(
        "ge", 8.0, "rubin_paged_thd_pack_v4_20261202", "kv"
    ),
    ("sdpa_fwd_prefill_sm107", (10, 7), "bf16", (192, 192), "prefill_thd", "paged", "causal_br", False, "gqa_unpacked", True): Entry(
        "ge", 7.355, "rubin_paged_thd_pack_v4_20261202", "kv"
    ),
    ("sdpa_fwd_prefill_sm107", (10, 7), "bf16", (192, 192), "prefill_thd", "paged", "window", False, "gqa", False): Entry(
        "ge", 7.5, "rubin_paged_thd_pack_v3_20261202", "kv"
    ),
    ("sdpa_fwd_prefill_sm107", (10, 7), "bf16", (192, 192), "prefill_thd", "paged", "window", False, "gqa", True): Entry(
        "ge", 22.492, "rubin_paged_thd_pack_v3_20261202"
    ),
    ("sdpa_fwd_prefill_sm107", (10, 7), "bf16", (192, 192), "prefill_thd", "paged", "window", False, "gqa_unpacked", False): Entry(
        "always", None, "sm107_window_gaps_20261118"
    ),
    ("sdpa_fwd_prefill_sm107", (10, 7), "bf16", (192, 192), "prefill_thd", "paged", "window", False, "gqa_unpacked", True): Entry(
        "always", None, "sm107_window_gaps_20261118"
    ),
    ("sdpa_fwd_prefill_sm107", (10, 7), "bf16", (512, 512), "prefill_thd", "paged", "causal_br", False, "gqa", False): Entry(
        "always", None, "rubin_paged_thd_pack_v4_20261202"
    ),
    ("sdpa_fwd_prefill_sm107", (10, 7), "bf16", (512, 512), "prefill_thd", "paged", "causal_br", False, "gqa", True): Entry(
        "ge", 21.983, "rubin_paged_thd_pack_v4_20261202"
    ),
    ("sdpa_fwd_prefill_sm107", (10, 7), "bf16", (512, 512), "prefill_thd", "paged", "causal_br", False, "gqa_partial", False): Entry(
        "always", None, "rubin_paged_thd_pack_v4_20261202"
    ),
    ("sdpa_fwd_prefill_sm107", (10, 7), "bf16", (512, 512), "prefill_thd", "paged", "causal_br", False, "gqa_partial", True): Entry(
        "ge", 24.594, "rubin_paged_thd_pack_v4_20261202"
    ),
    ("sdpa_fwd_prefill_sm107", (10, 7), "bf16", (512, 512), "prefill_thd", "paged", "causal_br", False, "gqa_unpacked", False): Entry(
        "always", None, "sm107_paged_wide_gaps_20261118"
    ),
    ("sdpa_fwd_prefill_sm107", (10, 7), "bf16", (512, 512), "prefill_thd", "paged", "causal_br", False, "gqa_unpacked", True): Entry(
        "always", None, "sm107_paged_wide_gaps_20261118"
    ),
    # study sm107_window_gaps_20261118 (208-SM Rubin, cuDNN 9.30.0.8; the inference benchmark's windowed paged generation graph, page 16,
    # bottom-right causal; mean of 100 cold launches under 1 ms; 2914 train cells at GQA 2-16, S_q 1-1024, windows 512-4096 + a 288-cell
    # holdout at fresh head pairs and windows, scored once (changed 0.12-0.89 of the default); vr200 run-561 gate: 44 rows at 0.266,
    # worst 0.642. Windowed d128 verify / prefill and the d192 x 128 sink classes changed no holdout cell or failed one twin: no entry)
    ("sdpa_fwd_prefill_sm107", (10, 7), "bf16", (64, 64), "mtp", "paged", "window", False, "gqa", False): Entry("always", None, "sm107_window_gaps_20261118"),
    ("sdpa_fwd_prefill_sm107", (10, 7), "bf16", (64, 64), "mtp", "paged", "window", False, "gqa", True): Entry("always", None, "sm107_window_gaps_20261118"),
    ("sdpa_fwd_prefill_sm107", (10, 7), "bf16", (64, 64), "prefill", "paged", "window", False, "gqa", False): Entry(
        "le", 5.5, "sm107_window_gaps_20261118", "q"
    ),
    ("sdpa_fwd_prefill_sm107", (10, 7), "bf16", (64, 64), "prefill", "paged", "window", False, "gqa", True): Entry(
        "le", 5.5, "sm107_window_gaps_20261118", "q"
    ),
    # (128, 128) mtp paged window gqa on the tile: retired; the SM107 hand rule decides it (sm107_d128_window_mtp_v4_20261118).
    # (128, 128) mtp paged window gqa off the tile: study sm107_d128_q1_window_mtp_verify_20261228 (above).
    ("sdpa_fwd_prefill_sm107", (10, 7), "bf16", (128, 128), "mtp", "paged", "window", False, "gqa", True): Entry(
        "always", None, "sm107_d128_q1_window_mtp_verify_20261228"
    ),
    ("sdpa_fwd_prefill_sm107", (10, 7), "bf16", (192, 192), "mtp", "paged", "window", False, "gqa", False): Entry("always", None, "sm107_window_gaps_20261118"),
    ("sdpa_fwd_prefill_sm107", (10, 7), "bf16", (192, 192), "mtp", "paged", "window", False, "gqa", True): Entry("always", None, "sm107_window_gaps_20261118"),
    ("sdpa_fwd_prefill_sm107", (10, 7), "bf16", (192, 192), "prefill", "paged", "window", False, "gqa", False): Entry(
        "always", None, "sm107_window_gaps_20261118"
    ),
    ("sdpa_fwd_prefill_sm107", (10, 7), "bf16", (192, 192), "prefill", "paged", "window", False, "gqa", True): Entry(
        "always", None, "sm107_window_gaps_20261118"
    ),
    ("sdpa_fwd_prefill_sm107", (10, 7), "bf16", (192, 192), "q1", "paged", "window", False, "gqa", False): Entry("always", None, "sm107_window_gaps_20261118"),
    ("sdpa_fwd_prefill_sm107", (10, 7), "bf16", (192, 192), "q1", "paged", "window", False, "gqa", True): Entry("always", None, "sm107_window_gaps_20261118"),
    ("sdpa_fwd_prefill_sm107", (10, 7), "bf16", (256, 256), "mtp", "paged", "window", False, "gqa", False): Entry("always", None, "sm107_window_gaps_20261118"),
    ("sdpa_fwd_prefill_sm107", (10, 7), "bf16", (256, 256), "mtp", "paged", "window", False, "gqa", True): Entry("ge", 29.0, "sm107_window_gaps_20261118"),
    ("sdpa_fwd_prefill_sm107", (10, 7), "bf16", (256, 256), "prefill", "paged", "window", False, "gqa", False): Entry(
        "always", None, "sm107_window_gaps_20261118"
    ),
    ("sdpa_fwd_prefill_sm107", (10, 7), "bf16", (256, 256), "prefill", "paged", "window", False, "gqa", True): Entry("ge", 29.0, "sm107_window_gaps_20261118"),
    ("sdpa_fwd_prefill_sm107", (10, 7), "bf16", (256, 256), "q1", "paged", "window", False, "gqa", False): Entry("always", None, "sm107_window_gaps_20261118"),
    ("sdpa_fwd_prefill_sm107", (10, 7), "bf16", (256, 256), "q1", "paged", "window", False, "gqa", True): Entry("always", None, "sm107_window_gaps_20261118"),
    # study rubin_paged_unpacked_bands_20261128 (208-SM Rubin, a newer development cuDNN build; the inference harness's paged context
    # graph, gen.py adapter inference_context, bf16; gen.py --constrained over the train, an off-tile supplement, two holdouts and a
    # MHA / long-cache train pooled, 565 cells keyed prefill_short_q or prefill_short_q_long_kv). Its GQA prefill_short_q entries remain;
    # rubin_paged_unpacked_waves_20261128 refit the rest.
    ("sdpa_fwd_prefill_sm107", (10, 7), "bf16", (128, 128), "prefill_short_q", "paged", "causal_br", False, "gqa", False): Entry(
        "le", 6.377, "rubin_paged_unpacked_bands_20261128", "tiles"
    ),
    ("sdpa_fwd_prefill_sm107", (10, 7), "bf16", (128, 128), "prefill_short_q", "paged", "causal_br", False, "gqa", True): Entry(
        "le", 6.085, "rubin_paged_unpacked_bands_20261128", "tiles"
    ),
    # study rubin_paged_unpacked_waves_20261128 (208-SM Rubin, a newer development cuDNN build; the inference harness's paged context
    # graph, gen.py adapter inference_context, bf16; gen.py --constrained against develop's verdict over the unpacked unsplit plan's cells
    # pooled from the train and holdouts of rubin_paged_unpacked_prefill_20261127 and rubin_paged_unpacked_bands_20261128, 84 cells at new
    # head pairs and this study's first holdout. Supersedes rubin_paged_unpacked_prefill_20261127 and the rest of
    # rubin_paged_unpacked_bands_20261128. Only the unpacked classes ship.)
    ("sdpa_fwd_prefill_sm107", (10, 7), "bf16", (128, 128), "prefill_cga_tile", "paged", "causal_br", False, "gqa", False): Entry(
        "always", None, "rubin_paged_unpacked_waves_20261128"
    ),
    ("sdpa_fwd_prefill_sm107", (10, 7), "bf16", (128, 128), "prefill_cga_tile", "paged", "causal_br", False, "gqa", True): Entry(
        "le", 14.451, "rubin_paged_unpacked_waves_20261128", "rows"
    ),
    ("sdpa_fwd_prefill_sm107", (10, 7), "bf16", (128, 128), "prefill_cga_tile", "paged", "causal_br", False, "mha", False): Entry(
        "always", None, "rubin_paged_unpacked_waves_20261128"
    ),
    ("sdpa_fwd_prefill_sm107", (10, 7), "bf16", (128, 128), "prefill_cga_tile", "paged", "causal_br", False, "mha", True): Entry(
        "always", None, "rubin_paged_unpacked_waves_20261128"
    ),
    ("sdpa_fwd_prefill_sm107", (10, 7), "bf16", (128, 128), "prefill_one_q_tile", "paged", "causal_br", False, "gqa", False): Entry(
        "always", None, "rubin_paged_unpacked_waves_20261128"
    ),
    ("sdpa_fwd_prefill_sm107", (10, 7), "bf16", (128, 128), "prefill_one_q_tile", "paged", "causal_br", False, "gqa", True): Entry(
        "always", None, "rubin_paged_unpacked_waves_20261128"
    ),
    ("sdpa_fwd_prefill_sm107", (10, 7), "bf16", (128, 128), "prefill_one_q_tile", "paged", "causal_br", False, "mha", False): Entry(
        "ge", 30.307, "rubin_paged_unpacked_waves_20261128"
    ),
    ("sdpa_fwd_prefill_sm107", (10, 7), "bf16", (128, 128), "prefill_one_q_tile", "paged", "causal_br", False, "mha", True): Entry(
        "always", None, "rubin_paged_unpacked_waves_20261128"
    ),
    ("sdpa_fwd_prefill_sm107", (10, 7), "bf16", (128, 128), "prefill_short_q", "paged", "causal_br", False, "mha", False): Entry(
        "le", 6.696, "rubin_paged_unpacked_waves_20261128", "tiles"
    ),
    ("sdpa_fwd_prefill_sm107", (10, 7), "bf16", (128, 128), "prefill_short_q", "paged", "causal_br", False, "mha", True): Entry(
        "le", 6.904, "rubin_paged_unpacked_waves_20261128", "tiles"
    ),
    ("sdpa_fwd_prefill_sm107", (10, 7), "bf16", (128, 128), "prefill_short_q_long_kv", "paged", "causal_br", False, "gqa", False): Entry(
        "le", 2.322, "rubin_paged_unpacked_waves_20261128", "waves"
    ),
    ("sdpa_fwd_prefill_sm107", (10, 7), "bf16", (128, 128), "prefill_short_q_long_kv", "paged", "causal_br", False, "gqa", True): Entry(
        "le", 33.951, "rubin_paged_unpacked_waves_20261128"
    ),
    ("sdpa_fwd_prefill_sm107", (10, 7), "bf16", (128, 128), "prefill_short_q_long_kv", "paged", "causal_br", False, "mha", False): Entry(
        "always", None, "rubin_paged_unpacked_waves_20261128"
    ),
    ("sdpa_fwd_prefill_sm107", (10, 7), "bf16", (128, 128), "prefill_short_q_long_kv", "paged", "causal_br", False, "mha", True): Entry(
        "always", None, "rubin_paged_unpacked_waves_20261128"
    ),
    # study sm107_thd_prefill_20261111 (208-SM Rubin, cuDNN 9.30.0.3; FlashInfer's cudnn path, recorded graph facts; bf16 HND
    # paged page 16/64 and ragged THD, d64/d128 all masks, D192xV128 / d256 ragged all masks and paged mask-free (paged causal
    # D192/D256 is sm107_paged_prefill_20261109's); short-Q, chunks, squares; GQA groups 3-12 incl. 8/1 and 12/1, MHA 16-128.
    # Train 664 frozen cells, holdout 200, scored once; 14 entries dropped by the holdout. Ragged reaches FE as bounded
    # declarations (shape_overrides): those classes are the declaration's, scored on the realized shapes.)
    ("sdpa_fwd_prefill_sm107", (10, 7), "bf16", (128, 128), "prefill", "paged", "causal_br", False, "gqa", False): Entry(
        "always", None, "sm107_thd_prefill_20261111"
    ),
    ("sdpa_fwd_prefill_sm107", (10, 7), "bf16", (128, 128), "prefill", "paged", "causal_br", False, "gqa", True): Entry(
        "always", None, "sm107_thd_prefill_20261111"
    ),
    ("sdpa_fwd_prefill_sm107", (10, 7), "bf16", (128, 128), "prefill", "paged", "causal_br", False, "mha", False): Entry(
        "ge", 32.17, "sm107_thd_prefill_20261111"
    ),
    ("sdpa_fwd_prefill_sm107", (10, 7), "bf16", (128, 128), "prefill", "paged", "causal_br", False, "mha", True): Entry(
        "ge", 13.304, "sm107_thd_prefill_20261111", "kv"
    ),
    ("sdpa_fwd_prefill_sm107", (10, 7), "bf16", (128, 128), "prefill", "paged", "none", False, "gqa", False): Entry("le", 27.584, "sm107_thd_prefill_20261111"),
    ("sdpa_fwd_prefill_sm107", (10, 7), "bf16", (128, 128), "prefill", "paged", "none", False, "gqa", True): Entry("le", 26.976, "sm107_thd_prefill_20261111"),
    ("sdpa_fwd_prefill_sm107", (10, 7), "bf16", (128, 128), "prefill", "thd_bounded", "none", False, "mha", False): Entry(
        "le", 33.5, "sm107_thd_prefill_20261111"
    ),
    ("sdpa_fwd_prefill_sm107", (10, 7), "bf16", (128, 128), "prefill_short_q", "thd_bounded", "causal_br", False, "gqa", False): Entry(
        "le", 45.5, "sm107_thd_prefill_20261111"
    ),
    ("sdpa_fwd_prefill_sm107", (10, 7), "bf16", (128, 128), "prefill_short_q", "thd_bounded", "causal_br", False, "mha", False): Entry(
        "le", 38.0, "sm107_thd_prefill_20261111"
    ),
    ("sdpa_fwd_prefill_sm107", (10, 7), "bf16", (192, 128), "prefill", "thd_bounded", "none", False, "mha", False): Entry(
        "ge", 55.322, "sm107_thd_prefill_20261111"
    ),
    ("sdpa_fwd_prefill_sm107", (10, 7), "bf16", (192, 128), "prefill_short_q", "thd_bounded", "causal_br", False, "gqa", False): Entry(
        "always", None, "sm107_thd_prefill_20261111"
    ),
    ("sdpa_fwd_prefill_sm107", (10, 7), "bf16", (192, 128), "prefill_short_q", "thd_bounded", "causal_br", False, "mha", False): Entry(
        "always", None, "sm107_thd_prefill_20261111"
    ),
    ("sdpa_fwd_prefill_sm107", (10, 7), "bf16", (192, 128), "prefill_short_q", "thd_bounded", "none", False, "gqa", False): Entry(
        "ge", 45.822, "sm107_thd_prefill_20261111"
    ),
    ("sdpa_fwd_prefill_sm107", (10, 7), "bf16", (256, 256), "prefill", "paged", "none", False, "gqa", False): Entry(
        "always", None, "sm107_thd_prefill_20261111"
    ),
    ("sdpa_fwd_prefill_sm107", (10, 7), "bf16", (256, 256), "prefill", "paged", "none", False, "gqa", True): Entry(
        "always", None, "sm107_thd_prefill_20261111"
    ),
    ("sdpa_fwd_prefill_sm107", (10, 7), "bf16", (256, 256), "prefill", "paged", "none", False, "mha", False): Entry(
        "always", None, "sm107_thd_prefill_20261111"
    ),
    ("sdpa_fwd_prefill_sm107", (10, 7), "bf16", (256, 256), "prefill", "paged", "none", False, "mha", True): Entry(
        "always", None, "sm107_thd_prefill_20261111"
    ),
    ("sdpa_fwd_prefill_sm107", (10, 7), "bf16", (256, 256), "prefill", "thd_bounded", "causal_br", False, "gqa", False): Entry(
        "le", 26.5, "sm107_thd_prefill_20261111", "tiles"
    ),
    ("sdpa_fwd_prefill_sm107", (10, 7), "bf16", (256, 256), "prefill_short_q", "thd_bounded", "causal_br", False, "gqa", False): Entry(
        "always", None, "sm107_thd_prefill_20261111"
    ),
    ("sdpa_fwd_prefill_sm107", (10, 7), "bf16", (256, 256), "prefill_short_q", "thd_bounded", "causal_br", False, "mha", False): Entry(
        "always", None, "sm107_thd_prefill_20261111"
    ),
    ("sdpa_fwd_prefill_sm107", (10, 7), "bf16", (256, 256), "prefill_short_q", "thd_bounded", "none", False, "gqa", False): Entry(
        "always", None, "sm107_thd_prefill_20261111"
    ),
    ("sdpa_fwd_prefill_sm107", (10, 7), "bf16", (256, 256), "prefill_short_q", "thd_bounded", "none", False, "mha", False): Entry(
        "always", None, "sm107_thd_prefill_20261111"
    ),
    ("sdpa_fwd_prefill_sm107", (10, 7), "bf16", (64, 64), "prefill", "paged", "causal_br", False, "gqa", False): Entry(
        "always", None, "sm107_thd_prefill_20261111"
    ),
    ("sdpa_fwd_prefill_sm107", (10, 7), "bf16", (64, 64), "prefill", "paged", "causal_br", False, "gqa", True): Entry(
        "always", None, "sm107_thd_prefill_20261111"
    ),
    ("sdpa_fwd_prefill_sm107", (10, 7), "bf16", (64, 64), "prefill", "paged", "causal_br", False, "mha", False): Entry(
        "le", 38.764, "sm107_thd_prefill_20261111"
    ),
    ("sdpa_fwd_prefill_sm107", (10, 7), "bf16", (64, 64), "prefill", "paged", "causal_br", False, "mha", True): Entry(
        "le", 39.287, "sm107_thd_prefill_20261111"
    ),
    ("sdpa_fwd_prefill_sm107", (10, 7), "bf16", (64, 64), "prefill", "paged", "none", False, "gqa", False): Entry("le", 34.475, "sm107_thd_prefill_20261111"),
    ("sdpa_fwd_prefill_sm107", (10, 7), "bf16", (64, 64), "prefill", "paged", "none", False, "gqa", True): Entry("always", None, "sm107_thd_prefill_20261111"),
    ("sdpa_fwd_prefill_sm107", (10, 7), "bf16", (64, 64), "prefill", "thd_bounded", "causal_br", False, "gqa", False): Entry(
        "always", None, "sm107_thd_prefill_20261111"
    ),
    ("sdpa_fwd_prefill_sm107", (10, 7), "bf16", (64, 64), "prefill", "thd_bounded", "causal_br", False, "mha", False): Entry(
        "always", None, "sm107_thd_prefill_20261111"
    ),
    ("sdpa_fwd_prefill_sm107", (10, 7), "bf16", (64, 64), "prefill", "thd_bounded", "none", False, "gqa", False): Entry(
        "ge", 16.5, "sm107_thd_prefill_20261111", "kv"
    ),
    ("sdpa_fwd_prefill_sm107", (10, 7), "bf16", (64, 64), "prefill", "thd_bounded", "none", False, "mha", False): Entry(
        "always", None, "sm107_thd_prefill_20261111"
    ),
    ("sdpa_fwd_prefill_sm107", (10, 7), "bf16", (64, 64), "prefill_short_q", "thd_bounded", "causal_br", False, "gqa", False): Entry(
        "always", None, "sm107_thd_prefill_20261111"
    ),
    ("sdpa_fwd_prefill_sm107", (10, 7), "bf16", (64, 64), "prefill_short_q", "thd_bounded", "causal_br", False, "mha", False): Entry(
        "always", None, "sm107_thd_prefill_20261111"
    ),
    ("sdpa_fwd_prefill_sm107", (10, 7), "bf16", (64, 64), "prefill_short_q", "thd_bounded", "none", False, "gqa", False): Entry(
        "ge", 42.5, "sm107_thd_prefill_20261111"
    ),
    ("sdpa_fwd_prefill_sm107", (10, 7), "bf16", (64, 64), "prefill_short_q", "thd_bounded", "none", False, "mha", False): Entry(
        "always", None, "sm107_thd_prefill_20261111"
    ),
    # study sm107_thd_te_prefill_20261122: Transformer Engine's THD form on Rubin (ragged Q / K / V / O, packed totals declared),
    # causal. FROST leads past a cache or query floor; ragged-length GQA is the next study's (d256) or the hand rule's (d128).
    ("sdpa_fwd_prefill_sm107", (10, 7), "bf16", (128, 128), "prefill", "thd", "causal_br", False, "gqa", False): Entry(
        "le", 7.5, "sm107_thd_te_prefill_20261122", "tiles", ("ge", 7.5, "q")
    ),
    ("sdpa_fwd_prefill_sm107", (10, 7), "bf16", (128, 128), "prefill", "thd", "causal_br", False, "gqa", True): Entry(
        "le", 12.3, "sm107_thd_te_prefill_20261122", "tiles", ("ge", 8.503, "q")
    ),
    ("sdpa_fwd_prefill_sm107", (10, 7), "bf16", (128, 128), "prefill", "thd", "causal_br", False, "mha", False): Entry(
        "ge", 11.5, "sm107_thd_te_prefill_20261122", "kv"
    ),
    ("sdpa_fwd_prefill_sm107", (10, 7), "bf16", (128, 128), "prefill", "thd", "causal_br", False, "mha", True): Entry(
        "ge", 8.003, "sm107_thd_te_prefill_20261122", "q"
    ),
    ("sdpa_fwd_prefill_sm107", (10, 7), "bf16", (128, 128), "prefill", "thd_ragged", "causal_br", False, "mha", False): Entry(
        "le", 10.5, "sm107_thd_te_prefill_20261122", "tiles", ("ge", 8.5, "q")
    ),
    ("sdpa_fwd_prefill_sm107", (10, 7), "bf16", (128, 128), "prefill", "thd_ragged", "causal_br", False, "mha", True): Entry(
        "ge", 8.5, "sm107_thd_te_prefill_20261122", "q"
    ),
    ("sdpa_fwd_prefill_sm107", (10, 7), "bf16", (256, 256), "prefill", "thd", "causal_br", False, "gqa", False): Entry(
        "ge", 8.5, "sm107_thd_te_prefill_20261122", "kv"
    ),
    ("sdpa_fwd_prefill_sm107", (10, 7), "bf16", (256, 256), "prefill", "thd", "causal_br", False, "gqa", True): Entry(
        "ge", 6.5, "sm107_thd_te_prefill_20261122", "q"
    ),
    ("sdpa_fwd_prefill_sm107", (10, 7), "bf16", (256, 256), "prefill", "thd", "causal_br", False, "mha", False): Entry(
        "ge", 8.5, "sm107_thd_te_prefill_20261122", "kv"
    ),
    ("sdpa_fwd_prefill_sm107", (10, 7), "bf16", (256, 256), "prefill", "thd", "causal_br", False, "mha", True): Entry(
        "ge", 28.634, "sm107_thd_te_prefill_20261122"
    ),
    ("sdpa_fwd_prefill_sm107", (10, 7), "bf16", (256, 256), "prefill", "thd_ragged", "causal_br", False, "mha", False): Entry(
        "ge", 9.5, "sm107_thd_te_prefill_20261122", "kv"
    ),
    ("sdpa_fwd_prefill_sm107", (10, 7), "bf16", (256, 256), "prefill", "thd_ragged", "causal_br", False, "mha", True): Entry(
        "ge", 8.504, "sm107_thd_te_prefill_20261122", "kv"
    ),
    # study sm107_thd_ragged_gqa_v2_20261122: the ragged-length d256 GQA twin the study above dropped, re-fit with small squares at many
    # sequences in train; few query tokens per sequence keep the backend off the tile.
    ("sdpa_fwd_prefill_sm107", (10, 7), "bf16", (256, 256), "prefill", "thd_ragged", "causal_br", False, "gqa", False): Entry(
        "le", 12.5, "sm107_thd_ragged_gqa_v2_20261122", "q", ("ge", 10.5, "kv")
    ),
    ("sdpa_fwd_prefill_sm107", (10, 7), "bf16", (256, 256), "prefill", "thd_ragged", "causal_br", False, "gqa", True): Entry(
        "ge", 26.014, "sm107_thd_ragged_gqa_v2_20261122", "cost", ("ge", 6.5, "q")
    ),
    # study sm107_dense_d128_nc_mha_v2_20261117 (208-SM Rubin, cuDNN 9.30.0.4, FE 50a9943c0; dense d128 MHA non-causal: chunks S_q 5-65536
    # over KV 4k-128k, squares 32-65536 and DiT-style cross-attention S_q 2k-64k over KV 256-1024, b 1-8, heads 8-48; 342 train cells,
    # stratified by S_q x KV). Holdout at fresh heads, scored once: 0.907 (7 changed, worst 1.013) on the tile, 0.589 (10, worst 1.005)
    # off it. It supersedes v1 (sm107_dense_d128_nc_mha_20261117, also passed) whose grid barely sampled few-head long-KV chunks. The
    # on-tile floor hands the hand rule's 256-tile S_q 256 chunks (FROST 1.36-1.53x) back to the backend; large shapes sit at parity.
    ("sdpa_fwd_prefill_sm107", (10, 7), "bf16", (128, 128), "prefill", "dense", "none", False, "mha", False): Entry(
        "le", 14.246, "sm107_dense_d128_nc_mha_v2_20261117", "rows"
    ),
    ("sdpa_fwd_prefill_sm107", (10, 7), "bf16", (128, 128), "prefill", "dense", "none", False, "mha", True): Entry(
        "le", 32.953, "sm107_dense_d128_nc_mha_v2_20261117", "cost", ("ge", 10.501, "kv")
    ),
    # study sm80_thd_prefill_20261117 (A100 THD d256 GQA causal, trained at S_q >= 500): its four `always` entries are retired. The SM80
    # GQA prefill class starts at S_q 17, and an edge supplement at S_q 17-499 lost on every side (worst 1.13-1.53, geomean 0.68-0.88).
    # Re-studied over S_q 17-8192 as sm80_thd_d256_v2_20261117 (below).
    # study sm80_thd_d256_v2_20261117 (A100-SXM4 80GB, cuDNN 9.24.0.43, FE 835bbdb9b; the training harness's THD forward, recorded facts:
    # d256 GQA causal, squares and bottom-right chunks over S_q 17-8192, groups 2-8, b 8-96; 200 train cells). Ragged lengths lead from
    # S_q 2^7.5 on the tile and from 2^9.09 tiles off it (changed train 0.537 / 0.531); holdout at fresh heads, scored once, 0.516 /
    # 0.566 (worst 0.705). Equal lengths (`thd`) are sm80_train_fwd_gaps_pcie_20261123's (below).
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (256, 256), "prefill", "thd_ragged", "causal_br", False, "gqa", False): Entry(
        "ge", 7.5, "sm80_thd_d256_v2_20261117", "q"
    ),
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (256, 256), "prefill", "thd_ragged", "causal_br", False, "gqa", True): Entry(
        "ge", 9.085, "sm80_thd_d256_v2_20261117", "tiles"
    ),
    # study sm80_train_fwd_gaps_pcie_20261123 (A100 80GB PCIe; the training harness's forward, recorded facts): equal-length THD d256
    # and ragged THD MHA lead from a floor, and dense d512 sliding-window prefill leads (GQA off the tile from a cost floor). Equal-length
    # THD d128 keeps the hand rule; ragged THD d128 GQA is sm80_thd_ragged_d128_gqa_v2_20261130's; ragged d256 GQA keeps the entries above.
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (128, 128), "prefill", "thd_ragged", "causal_br", False, "mha", False): Entry(
        "ge", 28.5, "sm80_train_fwd_gaps_pcie_20261123", "cost", ("ge", 8.5, "q")
    ),
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (128, 128), "prefill", "thd_ragged", "causal_br", False, "mha", True): Entry(
        "ge", 7.5, "sm80_train_fwd_gaps_pcie_20261123", "tiles", ("ge", 7.006, "q")
    ),
    # study sm80_thd_ragged_d128_gqa_v2_20261130 (A100 80GB PCIe; the training harness's forward, recorded facts): ragged THD d128 GQA
    # leads from a cost floor and a query-token floor on each tile side; the short launches below them keep the backend.
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (128, 128), "prefill", "thd_ragged", "causal_br", False, "gqa", False): Entry(
        "ge", 30.357, "sm80_thd_ragged_d128_gqa_v2_20261130", "cost", ("ge", 8.5, "q")
    ),
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (128, 128), "prefill", "thd_ragged", "causal_br", False, "gqa", True): Entry(
        "ge", 27.598, "sm80_thd_ragged_d128_gqa_v2_20261130", "cost", ("ge", 7.006, "q")
    ),
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (256, 256), "prefill", "thd", "causal_br", False, "gqa", False): Entry(
        "ge", 6.292, "sm80_train_fwd_gaps_pcie_20261123", "tiles", ("ge", 7.5, "kv")
    ),
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (256, 256), "prefill", "thd", "causal_br", False, "gqa", True): Entry(
        "ge", 29.0, "sm80_train_fwd_gaps_pcie_20261123"
    ),
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (256, 256), "prefill", "thd", "causal_br", False, "mha", False): Entry(
        "ge", 27.5, "sm80_train_fwd_gaps_pcie_20261123"
    ),
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (256, 256), "prefill", "thd", "causal_br", False, "mha", True): Entry(
        "ge", 28.003, "sm80_train_fwd_gaps_pcie_20261123"
    ),
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (256, 256), "prefill", "thd_ragged", "causal_br", False, "mha", False): Entry(
        "ge", 5.5, "sm80_train_fwd_gaps_pcie_20261123", "tiles", ("ge", 6.5, "q")
    ),
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (256, 256), "prefill", "thd_ragged", "causal_br", False, "mha", True): Entry(
        "ge", 5.5, "sm80_train_fwd_gaps_pcie_20261123", "tiles", ("ge", 6.5, "q")
    ),
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (512, 512), "prefill", "dense", "window", False, "gqa", False): Entry(
        "always", None, "sm80_train_fwd_gaps_pcie_20261123"
    ),
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (512, 512), "prefill", "dense", "window", False, "gqa", True): Entry(
        "ge", 24.0, "sm80_train_fwd_gaps_pcie_20261123"
    ),
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (512, 512), "prefill", "dense", "window", False, "mha", False): Entry(
        "always", None, "sm80_train_fwd_gaps_pcie_20261123"
    ),
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (512, 512), "prefill", "dense", "window", False, "mha", True): Entry(
        "always", None, "sm80_train_fwd_gaps_pcie_20261123"
    ),
    # study sm80_dense_prefill_20261031 (its d128 MHA, d256 MHA and d64 GQA causal entries are refit by sm80_dense_chunk_v2_20261227,
    # below) (cuDNN 9.29.0.18; A100 80GB PCIe; dense bf16 context d64 / d128 / d192x128 / d256, causal,
    # mask-free and d64 sink / window + sink, s_q 8-8192 over S_kv on and off the tile; 2,448 train cells incl. two consumed
    # holdouts, 96-cell holdout 3; d128 GQA causal is non-monotone and keeps the hand-written order; d256 mask-free MHA,
    # dropped after holdout 3, is refit in round 4 below; d128 mask-free trailed everywhere, which the row does without an entry)
    # study sm80_d192_gqa_r5_20261112 replaces this study's four D192/V128 GQA entries (ge 8.085 on q): after native split-KV,
    # smaller tiles and packed GQA (#2399 / #2400 / #2403) FROST leads every short-q cell the threshold sent to the backend.
    # A100 80GB PCIe, cuDNN 9.29.0.18 (this study's), 512 train cells (GQA 8/1 / 16/2 / 32/8 / 64/8, b 1-16, s_q 16-4096,
    # S_kv 2k-16.5k on and off the tile, causal and mask-free) all FROST-first (backend-only regret 2.62 geomean, max 26x);
    # a 96-cell seeded holdout scored once: 64 changed cells at 0.28-0.46 geomean per class, worst 0.75. Its s_q 8-16 cells, all
    # FROST-first too, key the verify phase, which these entries answer through _matched_entry's verify fallback.
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (192, 128), "prefill", "dense", "causal_br", False, "gqa", False): Entry(
        "always", None, "sm80_d192_gqa_r5_20261112"
    ),
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (192, 128), "prefill", "dense", "causal_br", False, "gqa", True): Entry(
        "always", None, "sm80_d192_gqa_r5_20261112"
    ),
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (192, 128), "prefill", "dense", "none", False, "gqa", False): Entry("always", None, "sm80_d192_gqa_r5_20261112"),
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (192, 128), "prefill", "dense", "none", False, "gqa", True): Entry("always", None, "sm80_d192_gqa_r5_20261112"),
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (64, 64), "prefill", "dense", "causal_br", True, "gqa", False): Entry(
        "ge", 6.793, "sm80_dense_prefill_20261031", "q"
    ),
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (64, 64), "prefill", "dense", "causal_br", True, "gqa", True): Entry(
        "ge", 8.085, "sm80_dense_prefill_20261031", "q"
    ),
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (64, 64), "prefill", "dense", "causal_br", True, "mha", False): Entry(
        "ge", 5.793, "sm80_dense_prefill_20261031", "tiles"
    ),
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (64, 64), "prefill", "dense", "causal_br", True, "mha", True): Entry(
        "always", None, "sm80_dense_prefill_20261031"
    ),
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (64, 64), "prefill", "dense", "none", False, "gqa", False): Entry(
        "ge", 8.085, "sm80_dense_prefill_20261031", "q"
    ),
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (64, 64), "prefill", "dense", "none", False, "gqa", True): Entry("ge", 8.085, "sm80_dense_prefill_20261031", "q"),
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (64, 64), "prefill", "dense", "none", False, "mha", False): Entry(
        "ge", 6.293, "sm80_dense_prefill_20261031", "tiles"
    ),
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (64, 64), "prefill", "dense", "none", False, "mha", True): Entry("ge", 28.534, "sm80_dense_prefill_20261031"),
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (64, 64), "prefill", "dense", "window", True, "gqa", False): Entry("always", None, "sm80_dense_prefill_20261031"),
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (64, 64), "prefill", "dense", "window", True, "gqa", True): Entry("always", None, "sm80_dense_prefill_20261031"),
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (64, 64), "prefill", "dense", "window", True, "mha", False): Entry("always", None, "sm80_dense_prefill_20261031"),
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (64, 64), "prefill", "dense", "window", True, "mha", True): Entry("always", None, "sm80_dense_prefill_20261031"),
    # study sm80_dense_prefill_r4_20261101 (round 4 after the SM80 short-query tiles: D128 / D256 S_q <= 128 and D192 S_q <= 64
    # re-timed, 575 cells, plus consumed holdout 3 outside that domain; an entry replaces its round-3 parent only where no
    # training cell runs > 5 % slower than under the parent -- the D192 GQA classes keep theirs; 108-cell holdout 4)
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (192, 128), "prefill", "dense", "causal_br", False, "mha", False): Entry(
        "always", None, "sm80_dense_prefill_r4_20261101"
    ),
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (192, 128), "prefill", "dense", "causal_br", False, "mha", True): Entry(
        "always", None, "sm80_dense_prefill_r4_20261101"
    ),
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (192, 128), "prefill", "dense", "none", False, "mha", False): Entry(
        "always", None, "sm80_dense_prefill_r4_20261101"
    ),
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (192, 128), "prefill", "dense", "none", False, "mha", True): Entry(
        "always", None, "sm80_dense_prefill_r4_20261101"
    ),
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (256, 256), "prefill", "dense", "none", False, "gqa", False): Entry(
        "ge", 6.793, "sm80_dense_prefill_r4_20261101", "tiles"
    ),
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (256, 256), "prefill", "dense", "none", False, "gqa", True): Entry(
        "ge", 7.155, "sm80_dense_prefill_r4_20261101", "tiles"
    ),
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (256, 256), "prefill", "dense", "none", False, "mha", False): Entry(
        "ge", 6.293, "sm80_dense_prefill_r4_20261101", "tiles"
    ),
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (256, 256), "prefill", "dense", "none", False, "mha", True): Entry(
        "always", None, "sm80_dense_prefill_r4_20261101"
    ),
    # study sm80_f16_dense_prefill_20261106 (cuDNN 9.28.1.4; A100 80GB PCIe; dense f16 context d64 / d128, MHA and GQA 2-8x,
    # mask-free and bottom-right causal, s_q 5-8.8k and S_kv 128-35k drawn independently, on and off the 128-key tile, h_q 4-64,
    # b 1-16; 768 train cells, each distinct plan timed once with the plans interleaved; a 192-cell holdout off the training
    # lattice (h_q 10-80, GQA 2-7x, b 1-12). Three classes, each on and off the tile: d64 bottom-right causal MHA and GQA, and d128
    # mask-free MHA. The other ten f16 classes are non-monotone, regressed on the holdout, or lost their tile twin, and stay with
    # the hand rules. SM80 had no f16 entry.)
    ("sdpa_fwd_prefill_sm80", (8, 0), "f16", (128, 128), "prefill", "dense", "none", False, "mha", False): Entry(
        "le", 23.02, "sm80_f16_dense_prefill_20261106"
    ),
    ("sdpa_fwd_prefill_sm80", (8, 0), "f16", (128, 128), "prefill", "dense", "none", False, "mha", True): Entry(
        "le", 23.438, "sm80_f16_dense_prefill_20261106"
    ),
    ("sdpa_fwd_prefill_sm80", (8, 0), "f16", (64, 64), "prefill", "dense", "causal_br", False, "gqa", False): Entry(
        "ge", 9.603, "sm80_f16_dense_prefill_20261106", "q"
    ),
    ("sdpa_fwd_prefill_sm80", (8, 0), "f16", (64, 64), "prefill", "dense", "causal_br", False, "gqa", True): Entry(
        "ge", 6.937, "sm80_f16_dense_prefill_20261106", "q"
    ),
    ("sdpa_fwd_prefill_sm80", (8, 0), "f16", (64, 64), "prefill", "dense", "causal_br", False, "mha", False): Entry(
        "ge", 7.863, "sm80_f16_dense_prefill_20261106", "q"
    ),
    ("sdpa_fwd_prefill_sm80", (8, 0), "f16", (64, 64), "prefill", "dense", "causal_br", False, "mha", True): Entry(
        "ge", 8.217, "sm80_f16_dense_prefill_20261106", "q"
    ),
    # study sm80_dense_prefill_{bf16,f16}_20261107: train-only gen.py --margin 0.05 --emit, keeping always tile twins.
    # BF16 d64 windowed GQA remains excluded after the original qualification. FP16 d256 mask-free MHA/GQA also
    # retain their prior rules after native A100 qualification found repeatable losses; keep only MHA d64 windows.
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (64, 64), "prefill", "dense", "window", False, "mha", False): Entry(
        "always", None, "sm80_dense_prefill_bf16_20261107"
    ),
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (64, 64), "prefill", "dense", "window", False, "mha", True): Entry(
        "always", None, "sm80_dense_prefill_bf16_20261107"
    ),
    ("sdpa_fwd_prefill_sm80", (8, 0), "f16", (64, 64), "prefill", "dense", "window", False, "mha", False): Entry(
        "always", None, "sm80_dense_prefill_f16_20261107"
    ),
    ("sdpa_fwd_prefill_sm80", (8, 0), "f16", (64, 64), "prefill", "dense", "window", False, "mha", True): Entry(
        "always", None, "sm80_dense_prefill_f16_20261107"
    ),
    # study sm80_decode_20261112 (A100 80GB PCIe, cuDNN 9.30.0.4; benchmark/attention_inference's generation graph, GQA only: d128 /
    # d256 dense and paged page 16, D576xV512 absorbed MLA dense and paged page 32, d64 with a sink (with and without a 128-key
    # window); s_q 1 / 2-4 (mtp) / 8-16 (verify), b 1-128, S_kv 4k-131k on and off the tile; 778 train cells + an 87-cell seeded
    # holdout scored once per class: mtp / verify 0.02-0.49 geomean of the measured default, worst 0.87. d256 q1 failed the holdout
    # (groups 12, 1.26-1.32x) and its paged q1 move had no holdout cell: no entry; d128 q1 dense is non-monotone: no entry)
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (128, 128), "mtp", "dense", "causal_br", False, "gqa", False): Entry("always", None, "sm80_decode_20261112"),
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (128, 128), "mtp", "dense", "causal_br", False, "gqa", True): Entry("always", None, "sm80_decode_20261112"),
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (128, 128), "mtp", "paged", "causal_br", False, "gqa", False): Entry("always", None, "sm80_decode_20261112"),
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (128, 128), "mtp", "paged", "causal_br", False, "gqa", True): Entry("always", None, "sm80_decode_20261112"),
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (128, 128), "q1", "paged", "none", False, "gqa", False): Entry("never", None, "sm80_decode_20261112"),
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (128, 128), "q1", "paged", "none", False, "gqa", True): Entry("never", None, "sm80_decode_20261112"),
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (128, 128), "verify", "dense", "causal_br", False, "gqa", False): Entry("always", None, "sm80_decode_20261112"),
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (128, 128), "verify", "dense", "causal_br", False, "gqa", True): Entry("always", None, "sm80_decode_20261112"),
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (128, 128), "verify", "paged", "causal_br", False, "gqa", False): Entry("always", None, "sm80_decode_20261112"),
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (128, 128), "verify", "paged", "causal_br", False, "gqa", True): Entry("always", None, "sm80_decode_20261112"),
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (256, 256), "mtp", "dense", "causal_br", False, "gqa", False): Entry("always", None, "sm80_decode_20261112"),
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (256, 256), "mtp", "dense", "causal_br", False, "gqa", True): Entry("always", None, "sm80_decode_20261112"),
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (256, 256), "mtp", "paged", "causal_br", False, "gqa", False): Entry("always", None, "sm80_decode_20261112"),
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (256, 256), "mtp", "paged", "causal_br", False, "gqa", True): Entry("always", None, "sm80_decode_20261112"),
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (256, 256), "verify", "dense", "causal_br", False, "gqa", False): Entry("always", None, "sm80_decode_20261112"),
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (256, 256), "verify", "dense", "causal_br", False, "gqa", True): Entry("always", None, "sm80_decode_20261112"),
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (256, 256), "verify", "paged", "causal_br", False, "gqa", False): Entry("always", None, "sm80_decode_20261112"),
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (256, 256), "verify", "paged", "causal_br", False, "gqa", True): Entry("always", None, "sm80_decode_20261112"),
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (576, 512), "mtp", "dense", "causal_br", False, "gqa", False): Entry("always", None, "sm80_decode_20261112"),
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (576, 512), "mtp", "dense", "causal_br", False, "gqa", True): Entry("always", None, "sm80_decode_20261112"),
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (576, 512), "mtp", "paged", "causal_br", False, "gqa", False): Entry("always", None, "sm80_decode_20261112"),
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (576, 512), "mtp", "paged", "causal_br", False, "gqa", True): Entry("always", None, "sm80_decode_20261112"),
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (576, 512), "q1", "dense", "none", False, "gqa", False): Entry("always", None, "sm80_decode_20261112"),
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (576, 512), "q1", "dense", "none", False, "gqa", True): Entry("always", None, "sm80_decode_20261112"),
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (576, 512), "q1", "paged", "none", False, "gqa", False): Entry("ge", 25.381, "sm80_decode_20261112"),
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (576, 512), "q1", "paged", "none", False, "gqa", True): Entry("ge", 25.376, "sm80_decode_20261112"),
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (64, 64), "mtp", "dense", "window", True, "gqa", False): Entry("always", None, "sm80_decode_20261112"),
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (64, 64), "mtp", "dense", "window", True, "gqa", True): Entry("always", None, "sm80_decode_20261112"),
    # study sm80_d64_sink_mtp_v2_20261228 (A100-SXM4 80GB, cuDNN 9.24.0.43 + 9.30.0.38 pooled fit, 9.29.0.40 scored; dense d64 GQA
    # MTP with a sink, s_q 2-4, keys up to 131k; 320 train cells, a 96-cell holdout at fresh head pairs scored once per backend).
    # FROST's split plans run 0.09-0.11 of the old default on the holdout's changed cells with no loser on any backend.
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (64, 64), "mtp", "dense", "causal_br", True, "gqa", False): Entry(
        "always", None, "sm80_d64_sink_mtp_v2_20261228"
    ),
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (64, 64), "mtp", "dense", "causal_br", True, "gqa", True): Entry("always", None, "sm80_d64_sink_mtp_v2_20261228"),
    # study sm80_decode_gaps_20261117 (A100-SXM4 80GB, cuDNN 9.24.0.43, FE dbae6eec5; SM80 decode / MTP / verify classes no study
    # answered, found by re-timing the a100 nightly on the branch: ar_dit d128 MHA MTP, MiMo-V2 SWA verify (d192 x V128, window 128
    # + sink), gemma4 SWA paged d256 (window 1024), d192 x V128 and paged d256 single-row decode; 1580 train cells fitted under the
    # criterion, a 96-cell holdout scored once, plus a 24-cell supplement for the windowed single-row twins). FROST runs 0.28-0.55
    # of the backend on the windowed classes (the nightly ran them on the backend at 2.2-6x); dense d256 single-row decode failed
    # its holdout (1.53) and keeps the hand rules.
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (128, 128), "mtp", "dense", "causal_br", False, "mha", False): Entry(
        "le", 5.792, "sm80_decode_gaps_20261117", "tiles"
    ),
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (128, 128), "mtp", "dense", "causal_br", False, "mha", True): Entry(
        "le", 5.792, "sm80_decode_gaps_20261117", "tiles"
    ),
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (192, 128), "q1", "dense", "none", False, "gqa", False): Entry("ge", 23.824, "sm80_decode_gaps_20261117"),
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (192, 128), "q1", "dense", "none", False, "gqa", True): Entry("ge", 23.325, "sm80_decode_gaps_20261117"),
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (192, 128), "q1", "paged", "none", False, "gqa", False): Entry("ge", 8.5, "sm80_decode_gaps_20261117", "tiles"),
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (192, 128), "q1", "paged", "none", False, "gqa", True): Entry("ge", 30.823, "sm80_decode_gaps_20261117"),
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (192, 128), "verify", "dense", "window", True, "gqa", False): Entry("always", None, "sm80_decode_gaps_20261117"),
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (192, 128), "verify", "dense", "window", True, "gqa", True): Entry("always", None, "sm80_decode_gaps_20261117"),
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (192, 128), "verify", "paged", "window", True, "gqa", False): Entry("always", None, "sm80_decode_gaps_20261117"),
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (192, 128), "verify", "paged", "window", True, "gqa", True): Entry("always", None, "sm80_decode_gaps_20261117"),
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (256, 256), "mtp", "paged", "window", False, "gqa", False): Entry("always", None, "sm80_decode_gaps_20261117"),
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (256, 256), "mtp", "paged", "window", False, "gqa", True): Entry("always", None, "sm80_decode_gaps_20261117"),
    # study sm80_dense_d256_q1_v3_pcie_20261121: dense d256 single-row decode under the d256 split rule. Off the tile a small base grid
    # (b x h_kv) over a short cache keeps the backend, so that floor needs both the work and the grid.
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (256, 256), "q1", "dense", "none", False, "gqa", False): Entry(
        "ge", 23.095, "sm80_dense_d256_q1_v3_pcie_20261121"
    ),
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (256, 256), "q1", "dense", "none", False, "gqa", True): Entry(
        "ge", 23.756, "sm80_dense_d256_q1_v3_pcie_20261121", "cost", ("ge", 2.161, "tiles")
    ),
    # study sm80_paged_d256_q1_v3_pcie_20261118 (A100 80GB PCIe, after the 82nd commit's split): paged d256 single-row decode on the tile
    # leads from cost 2^24.511 (was 2^31.5). Fit in v2 (80 cells), confirmed once on 24 fresh cells: 19 changed at 0.802, worst 1.012;
    # the nightly's qwen rows move at 0.874. Off the tile the gaps study's entry stays (v1 / v2 fits failed there at a 1k-key cache).
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (256, 256), "q1", "paged", "none", False, "gqa", False): Entry(
        "ge", 24.511, "sm80_paged_d256_q1_v3_pcie_20261118"
    ),
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (256, 256), "q1", "paged", "none", False, "gqa", True): Entry("ge", 31.001, "sm80_decode_gaps_20261117"),
    # study sm80_paged_q1_fill_20261224 (A100-SXM4-80GB 400 W, cuDNN 9.24.0.43 and 9.30.0.32; 240 train cells, a 96-cell holdout per backend
    # scored once): paged single-row GQA decode on the small-grid split. Changed holdout cells ran 0.857 / 0.853 of the default, worst 1.020.
    # The d64 on-tile rule had no holdout cell under its threshold and passes vacuously, as the pre-registration allows.
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (64, 64), "q1", "paged", "none", False, "gqa_fill", False): Entry("le", 20.855, "sm80_paged_q1_fill_20261224"),
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (64, 64), "q1", "paged", "none", False, "gqa_fill", True): Entry(
        "le", 3.161, "sm80_paged_q1_fill_20261224", "rows"
    ),
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (128, 128), "q1", "paged", "none", False, "gqa_fill", False): Entry(
        "le", 1.5, "sm80_paged_q1_fill_20261224", "tiles"
    ),
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (128, 128), "q1", "paged", "none", False, "gqa_fill", True): Entry("le", 26.246, "sm80_paged_q1_fill_20261224"),
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (256, 256), "q1", "paged", "none", False, "gqa_fill", False): Entry(
        "always", None, "sm80_paged_q1_fill_20261224"
    ),
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (256, 256), "q1", "paged", "none", False, "gqa_fill", True): Entry("le", 27.294, "sm80_paged_q1_fill_20261224"),
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (256, 256), "q1", "paged", "window", False, "gqa", False): Entry("le", 6.5, "sm80_decode_gaps_20261117", "tiles"),
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (256, 256), "q1", "paged", "window", False, "gqa", True): Entry("le", 32.001, "sm80_decode_gaps_20261117"),
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (256, 256), "verify", "paged", "window", False, "gqa", False): Entry("always", None, "sm80_decode_gaps_20261117"),
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (256, 256), "verify", "paged", "window", False, "gqa", True): Entry("always", None, "sm80_decode_gaps_20261117"),
    # study sm80_paged_wide_verify_20261117 (A100-SXM4 80GB, cuDNN 9.24.0.43, FE 688f00136; paged speculative decode with wide heads: D576 x V512 and
    # d512 at s_q 5-16, d192 x V128 at s_q 2-16; groups 1-128, b 1-64, KV 8k / 128k on and off the tile; 960 train cells, a 100-cell
    # holdout over other head pairs scored once). FROST runs 0.13-0.20 of the backend; the a100 nightly (run-557) ran these on the
    # backend at 10-53x (kimi_k2 / deepseek_v3 verify, gemma4 global, MiMo-V2). Its d512 and D576 verify twins are retired: a KV-edge
    # supplement at KV 128-4096 (edge_supp_20261117/kvdecode) lost 1.10-1.16x on small-head, short-cache cells; the d192 twins passed.
    # They are re-studied over KV 128-128k as sm80_paged_wide_verify_v2_20261117 (below).
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (192, 128), "mtp", "paged", "causal_br", False, "gqa", False): Entry(
        "always", None, "sm80_paged_wide_verify_20261117"
    ),
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (192, 128), "mtp", "paged", "causal_br", False, "gqa", True): Entry(
        "always", None, "sm80_paged_wide_verify_20261117"
    ),
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (192, 128), "verify", "paged", "causal_br", False, "gqa", False): Entry(
        "always", None, "sm80_paged_wide_verify_20261117"
    ),
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (192, 128), "verify", "paged", "causal_br", False, "gqa", True): Entry(
        "always", None, "sm80_paged_wide_verify_20261117"
    ),
    # study sm80_paged_wide_verify_v2_20261117 (A100-SXM4 80GB, cuDNN 9.24.0.43, FE decaa0520; paged d512 and D576 x V512 verify at s_q
    # 5-16 over KV 128-128k, on and off the tile, b 1-64; 200 train cells). d512 leads from cost 2^23.9 / 2^23.3, D576 from 2^25.2 on
    # the tile and always off it (changed train 0.15-0.21); holdout at fresh heads, scored once, 0.128-0.212 (worst 0.842).
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (512, 512), "verify", "paged", "causal_br", False, "gqa", False): Entry(
        "ge", 23.877, "sm80_paged_wide_verify_v2_20261117"
    ),
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (512, 512), "verify", "paged", "causal_br", False, "gqa", True): Entry(
        "ge", 23.304, "sm80_paged_wide_verify_v2_20261117"
    ),
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (576, 512), "verify", "paged", "causal_br", False, "gqa", False): Entry(
        "ge", 25.248, "sm80_paged_wide_verify_v2_20261117"
    ),
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (576, 512), "verify", "paged", "causal_br", False, "gqa", True): Entry(
        "always", None, "sm80_paged_wide_verify_v2_20261117"
    ),
    # study sm80_d576_prefill_20261117 (A100-SXM4 80GB, cuDNN 9.24.0.43, FE 9fe376094; absorbed-MLA (576, 512) MQA causal over the whole
    # range: chunks S_q 5-2048 over KV 256-128k and squares 8-4096, on and off the tile, dense and paged THD; 200 train cells). Dense
    # prefill always (dense verify too, which the hand rules answer the same), paged prefill from 2^7.5 / 2^3.0 tiles (changed train
    # 0.12-0.69); holdout at fresh h_q, scored once, 0.08-0.70 (worst 0.878). Paged verify keeps sm80_paged_wide_verify_v2_20261117's entries.
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (576, 512), "prefill", "dense", "causal_br", False, "gqa", False): Entry(
        "always", None, "sm80_d576_prefill_20261117"
    ),
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (576, 512), "prefill", "dense", "causal_br", False, "gqa", True): Entry(
        "always", None, "sm80_d576_prefill_20261117"
    ),
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (576, 512), "prefill", "paged", "causal_br", False, "gqa", True): Entry(
        "ge", 3.0, "sm80_d576_prefill_20261117", "tiles"
    ),
    # study h200_d576_later_parts_20261222 (H200 700 W, cuDNN 9.24.0.43, FE 2792b6a31b; (576, 512) dense BSHD prefill, MHA and MQA,
    # causal bottom-right and mask-free, chunks S_q 64-2048 over KV 512-32k and squares 128-8192, on and off the tile; 112 train cells,
    # the backend's eng8 the only other plan). Changed train cells 0.44-0.57 geomean (worst 0.887); holdout at fresh h_q, scored once,
    # 0.46-0.57 geomean (worst 0.819), every twin passes.
    ("sdpa_fwd_prefill_sm80_later_parts", (9, 0), "bf16", (576, 512), "prefill", "dense", "causal_br", False, "gqa", False): Entry(
        "ge", 4.0, "h200_d576_later_parts_20261222", "tiles"
    ),
    ("sdpa_fwd_prefill_sm80_later_parts", (9, 0), "bf16", (576, 512), "prefill", "dense", "causal_br", False, "gqa", True): Entry(
        "ge", 3.0, "h200_d576_later_parts_20261222", "tiles"
    ),
    ("sdpa_fwd_prefill_sm80_later_parts", (9, 0), "bf16", (576, 512), "prefill", "dense", "causal_br", False, "mha", False): Entry(
        "always", None, "h200_d576_later_parts_20261222"
    ),
    ("sdpa_fwd_prefill_sm80_later_parts", (9, 0), "bf16", (576, 512), "prefill", "dense", "causal_br", False, "mha", True): Entry(
        "always", None, "h200_d576_later_parts_20261222"
    ),
    ("sdpa_fwd_prefill_sm80_later_parts", (9, 0), "bf16", (576, 512), "prefill", "dense", "none", False, "gqa", False): Entry(
        "ge", 25.587, "h200_d576_later_parts_20261222"
    ),
    ("sdpa_fwd_prefill_sm80_later_parts", (9, 0), "bf16", (576, 512), "prefill", "dense", "none", False, "gqa", True): Entry(
        "always", None, "h200_d576_later_parts_20261222"
    ),
    ("sdpa_fwd_prefill_sm80_later_parts", (9, 0), "bf16", (576, 512), "prefill", "dense", "none", False, "mha", False): Entry(
        "ge", 26.587, "h200_d576_later_parts_20261222"
    ),
    ("sdpa_fwd_prefill_sm80_later_parts", (9, 0), "bf16", (576, 512), "prefill", "dense", "none", False, "mha", True): Entry(
        "always", None, "h200_d576_later_parts_20261222"
    ),
    # study sm80_dense_d128_gqa_v4_split_20261117 (A100 80GB PCIe 300 W, cuDNN 9.24.0.43, FE 0f8b0426d; dense BSHD d128 GQA causal
    # prefill, refit on the 252 v3 cells at the SM80 split fix (FROST timed at the split the fixed planner picks)). On the tile: lead
    # iff launch tiles <= 2^6.453 and KV >= 2^10.5; off it: iff b * h_q * S_q <= 2^13.497. Holdout at 8 fresh head pairs, measured at
    # 0f8b0426d and scored once: 4 changed at 0.974 (worst 1.041) / 8 changed at 0.916 (worst 1.098). Supersedes v2's
    # rows <= 2^12.79 and KV >= 2^10.5 (fit on a 275 W board).
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (128, 128), "prefill", "dense", "causal_br", False, "gqa", False): Entry(
        "le", 6.453, "sm80_dense_d128_gqa_v4_split_20261117", "tiles", ("ge", 10.5, "kv")
    ),
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (128, 128), "prefill", "dense", "causal_br", False, "gqa", True): Entry(
        "le", 13.497, "sm80_dense_d128_gqa_v4_split_20261117", "rows"
    ),
    # study sm80_dense_d128_split_key_v2_20261122: A100 dense d128 GQA causal prefill that k_prefetch splits >= 4 ways over KV keys
    # `gqa_split` (`_sm80_dense_split`); FROST leads it below a launch-tile ceiling. Graphs split fewer ways keep v4's entries above.
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (128, 128), "prefill", "dense", "causal_br", False, "gqa_split", False): Entry(
        "le", 7.292, "sm80_dense_d128_split_key_v2_20261122", "tiles"
    ),
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (128, 128), "prefill", "dense", "causal_br", False, "gqa_split", True): Entry(
        "le", 7.377, "sm80_dense_d128_split_key_v2_20261122", "tiles"
    ),
    # study sm100_thd_short_q_lead_20261225 (B200 1000 W, cuDNN 9.30): native nonpaged THD built at its live shape, 1-4 query rows
    # per request. The backend's first plan is its 128x128 flash prefill, which does not split the cache. FROST leads every q1 graph;
    # at 2-4 rows, packed GQA leads from a launch cost, and MHA in a short-launch, long-cache band. Groups the first candidate runs
    # unpacked keep the backend.
    ("sdpa_fwd_prefill_sm100", (10, 0), "bf16", (128, 128), "q1", "thd", "none", False, "gqa", False): Entry("always", None, "sm100_thd_short_q_lead_20261225"),
    ("sdpa_fwd_prefill_sm100", (10, 0), "bf16", (128, 128), "q1", "thd", "none", False, "gqa", True): Entry("always", None, "sm100_thd_short_q_lead_20261225"),
    ("sdpa_fwd_prefill_sm100", (10, 0), "bf16", (128, 128), "q1", "thd", "none", False, "mha", False): Entry("always", None, "sm100_thd_short_q_lead_20261225"),
    ("sdpa_fwd_prefill_sm100", (10, 0), "bf16", (128, 128), "q1", "thd", "none", False, "mha", True): Entry("always", None, "sm100_thd_short_q_lead_20261225"),
    ("sdpa_fwd_prefill_sm100", (10, 0), "bf16", (128, 128), "mtp", "thd", "causal_br", False, "gqa", False): Entry(
        "ge", 24.511, "sm100_thd_short_q_lead_20261225"
    ),
    ("sdpa_fwd_prefill_sm100", (10, 0), "bf16", (128, 128), "mtp", "thd", "causal_br", False, "gqa", True): Entry(
        "ge", 24.138, "sm100_thd_short_q_lead_20261225"
    ),
    ("sdpa_fwd_prefill_sm100", (10, 0), "bf16", (128, 128), "mtp", "thd", "causal_br", False, "mha", False): Entry(
        "le", 30.002, "sm100_thd_short_q_lead_20261225", "cost", also=("ge", 11.0, "kv")
    ),
    ("sdpa_fwd_prefill_sm100", (10, 0), "bf16", (128, 128), "mtp", "thd", "causal_br", False, "mha", True): Entry(
        "le", 30.551, "sm100_thd_short_q_lead_20261225", "cost", also=("ge", 10.758, "kv")
    ),
    # studies sm100_thd_short_q_{d64_bf16,d64_f16,d128_f16}_20261227 (B200 1000 W, cuDNN 9.30): the same native nonpaged THD graphs
    # at 1-4 query rows for D64 BF16 / FP16 and D128 FP16. FROST leads every q1 graph and D64 mtp GQA; D128 FP16 mtp GQA takes the
    # BF16 study's launch-cost thresholds, re-scored on FP16. Keys a pre-registered holdout failed (mtp MHA, D64 mtp `gqa_unpacked`)
    # have no entry and keep the backend.
    ("sdpa_fwd_prefill_sm100", (10, 0), "bf16", (64, 64), "mtp", "thd", "causal_br", False, "gqa", False): Entry(
        "always", None, "sm100_thd_short_q_d64_bf16_20261227"
    ),
    ("sdpa_fwd_prefill_sm100", (10, 0), "bf16", (64, 64), "mtp", "thd", "causal_br", False, "gqa", True): Entry(
        "always", None, "sm100_thd_short_q_d64_bf16_20261227"
    ),
    ("sdpa_fwd_prefill_sm100", (10, 0), "bf16", (64, 64), "q1", "thd", "none", False, "gqa", False): Entry(
        "always", None, "sm100_thd_short_q_d64_bf16_20261227"
    ),
    ("sdpa_fwd_prefill_sm100", (10, 0), "bf16", (64, 64), "q1", "thd", "none", False, "gqa", True): Entry(
        "always", None, "sm100_thd_short_q_d64_bf16_20261227"
    ),
    ("sdpa_fwd_prefill_sm100", (10, 0), "bf16", (64, 64), "q1", "thd", "none", False, "gqa_unpacked", False): Entry(
        "always", None, "sm100_thd_short_q_d64_bf16_20261227"
    ),
    ("sdpa_fwd_prefill_sm100", (10, 0), "bf16", (64, 64), "q1", "thd", "none", False, "gqa_unpacked", True): Entry(
        "always", None, "sm100_thd_short_q_d64_bf16_20261227"
    ),
    ("sdpa_fwd_prefill_sm100", (10, 0), "bf16", (64, 64), "q1", "thd", "none", False, "mha", False): Entry(
        "always", None, "sm100_thd_short_q_d64_bf16_20261227"
    ),
    ("sdpa_fwd_prefill_sm100", (10, 0), "bf16", (64, 64), "q1", "thd", "none", False, "mha", True): Entry(
        "always", None, "sm100_thd_short_q_d64_bf16_20261227"
    ),
    ("sdpa_fwd_prefill_sm100", (10, 0), "f16", (64, 64), "mtp", "thd", "causal_br", False, "gqa", False): Entry(
        "always", None, "sm100_thd_short_q_d64_f16_20261227"
    ),
    ("sdpa_fwd_prefill_sm100", (10, 0), "f16", (64, 64), "mtp", "thd", "causal_br", False, "gqa", True): Entry(
        "always", None, "sm100_thd_short_q_d64_f16_20261227"
    ),
    ("sdpa_fwd_prefill_sm100", (10, 0), "f16", (64, 64), "q1", "thd", "none", False, "gqa", False): Entry("always", None, "sm100_thd_short_q_d64_f16_20261227"),
    ("sdpa_fwd_prefill_sm100", (10, 0), "f16", (64, 64), "q1", "thd", "none", False, "gqa", True): Entry("always", None, "sm100_thd_short_q_d64_f16_20261227"),
    ("sdpa_fwd_prefill_sm100", (10, 0), "f16", (64, 64), "q1", "thd", "none", False, "gqa_unpacked", False): Entry(
        "always", None, "sm100_thd_short_q_d64_f16_20261227"
    ),
    ("sdpa_fwd_prefill_sm100", (10, 0), "f16", (64, 64), "q1", "thd", "none", False, "gqa_unpacked", True): Entry(
        "always", None, "sm100_thd_short_q_d64_f16_20261227"
    ),
    ("sdpa_fwd_prefill_sm100", (10, 0), "f16", (64, 64), "q1", "thd", "none", False, "mha", False): Entry("always", None, "sm100_thd_short_q_d64_f16_20261227"),
    ("sdpa_fwd_prefill_sm100", (10, 0), "f16", (64, 64), "q1", "thd", "none", False, "mha", True): Entry("always", None, "sm100_thd_short_q_d64_f16_20261227"),
    ("sdpa_fwd_prefill_sm100", (10, 0), "f16", (128, 128), "mtp", "thd", "causal_br", False, "gqa", False): Entry(
        "ge", 24.511, "sm100_thd_short_q_d128_f16_20261227"
    ),
    ("sdpa_fwd_prefill_sm100", (10, 0), "f16", (128, 128), "mtp", "thd", "causal_br", False, "gqa", True): Entry(
        "ge", 24.138, "sm100_thd_short_q_d128_f16_20261227"
    ),
    ("sdpa_fwd_prefill_sm100", (10, 0), "f16", (128, 128), "q1", "thd", "none", False, "gqa", False): Entry(
        "always", None, "sm100_thd_short_q_d128_f16_20261227"
    ),
    ("sdpa_fwd_prefill_sm100", (10, 0), "f16", (128, 128), "q1", "thd", "none", False, "gqa", True): Entry(
        "always", None, "sm100_thd_short_q_d128_f16_20261227"
    ),
    ("sdpa_fwd_prefill_sm100", (10, 0), "f16", (128, 128), "q1", "thd", "none", False, "mha", False): Entry(
        "always", None, "sm100_thd_short_q_d128_f16_20261227"
    ),
    ("sdpa_fwd_prefill_sm100", (10, 0), "f16", (128, 128), "q1", "thd", "none", False, "mha", True): Entry(
        "always", None, "sm100_thd_short_q_d128_f16_20261227"
    ),
    # study s21_thd_gqa_packed_20261215 (GB200 cuDNN 9.24 / 9.29, B200 1000 W 9.24 / 9.30, B300 SXM6 1100 W 9.30): nonpaged THD
    # mask-free GQA whose first FROST candidate packs leads at every length, exact or under a declared envelope. Graphs whose first
    # candidate runs unpacked key `gqa_unpacked` and keep the backend. A declared envelope of at most 128 query rows keys
    # `prefill_short_q`, which this study did not time.
    ("sdpa_fwd_prefill_sm100", (10, 0), "bf16", (128, 128), "prefill", "thd", "none", False, "gqa", False): Entry(
        "always", None, "s21_thd_gqa_packed_20261215"
    ),
    ("sdpa_fwd_prefill_sm100", (10, 0), "bf16", (128, 128), "prefill", "thd", "none", False, "gqa", True): Entry("always", None, "s21_thd_gqa_packed_20261215"),
    ("sdpa_fwd_prefill_sm100", (10, 0), "bf16", (128, 128), "prefill", "thd_ragged", "none", False, "gqa", False): Entry(
        "always", None, "s21_thd_gqa_packed_20261215"
    ),
    ("sdpa_fwd_prefill_sm100", (10, 0), "bf16", (128, 128), "prefill", "thd_ragged", "none", False, "gqa", True): Entry(
        "always", None, "s21_thd_gqa_packed_20261215"
    ),
    ("sdpa_fwd_prefill_sm100", (10, 0), "bf16", (128, 128), "prefill", "thd_bounded", "none", False, "gqa", False): Entry(
        "always", None, "s21_thd_gqa_packed_20261215"
    ),
    ("sdpa_fwd_prefill_sm100", (10, 0), "bf16", (128, 128), "prefill", "thd_bounded", "none", False, "gqa", True): Entry(
        "always", None, "s21_thd_gqa_packed_20261215"
    ),
    ("sdpa_fwd_prefill_sm100", (10, 0), "bf16", (128, 128), "prefill", "thd_ragged_bounded", "none", False, "gqa", False): Entry(
        "always", None, "s21_thd_gqa_packed_20261215"
    ),
    ("sdpa_fwd_prefill_sm100", (10, 0), "bf16", (128, 128), "prefill", "thd_ragged_bounded", "none", False, "gqa", True): Entry(
        "always", None, "s21_thd_gqa_packed_20261215"
    ),
    # studies sm103_thd_short_q_* (GB300 1400 W) and sm107_thd_short_q_* (cc 10.7), D64 / D128 x BF16 / FP16, _20261227 (cuDNN 9.30):
    # native nonpaged THD at 1-4 query rows. FROST leads every q1 graph and mtp GQA; mtp MHA and cc 10.3 D64 q1 `gqa_unpacked` follow the
    # fitted thresholds. Keys a pre-registered holdout failed (cc 10.3 D64 mtp `gqa_unpacked` and D128 mtp MHA, cc 10.7 D128 BF16 mtp
    # MHA) have no entry and keep the backend. cc 10.7 FP16 answers through the BF16 studies (DTYPE_TRANSFERS).
    ("sdpa_fwd_prefill_sm100", (10, 3), "bf16", (64, 64), "mtp", "thd", "causal_br", False, "gqa", False): Entry(
        "always", None, "sm103_thd_short_q_d64_bf16_20261227"
    ),
    ("sdpa_fwd_prefill_sm100", (10, 3), "bf16", (64, 64), "mtp", "thd", "causal_br", False, "gqa", True): Entry(
        "always", None, "sm103_thd_short_q_d64_bf16_20261227"
    ),
    ("sdpa_fwd_prefill_sm100", (10, 3), "bf16", (64, 64), "mtp", "thd", "causal_br", False, "mha", False): Entry(
        "le", 31.001, "sm103_thd_short_q_d64_bf16_20261227"
    ),
    ("sdpa_fwd_prefill_sm100", (10, 3), "bf16", (64, 64), "mtp", "thd", "causal_br", False, "mha", True): Entry(
        "le", 31.551, "sm103_thd_short_q_d64_bf16_20261227"
    ),
    ("sdpa_fwd_prefill_sm100", (10, 3), "bf16", (64, 64), "q1", "thd", "none", False, "gqa", False): Entry(
        "always", None, "sm103_thd_short_q_d64_bf16_20261227"
    ),
    ("sdpa_fwd_prefill_sm100", (10, 3), "bf16", (64, 64), "q1", "thd", "none", False, "gqa", True): Entry(
        "always", None, "sm103_thd_short_q_d64_bf16_20261227"
    ),
    ("sdpa_fwd_prefill_sm100", (10, 3), "bf16", (64, 64), "q1", "thd", "none", False, "gqa_unpacked", False): Entry(
        "always", None, "sm103_thd_short_q_d64_bf16_20261227"
    ),
    ("sdpa_fwd_prefill_sm100", (10, 3), "bf16", (64, 64), "q1", "thd", "none", False, "gqa_unpacked", True): Entry(
        "always", None, "sm103_thd_short_q_d64_bf16_20261227"
    ),
    ("sdpa_fwd_prefill_sm100", (10, 3), "bf16", (64, 64), "q1", "thd", "none", False, "mha", False): Entry(
        "always", None, "sm103_thd_short_q_d64_bf16_20261227"
    ),
    ("sdpa_fwd_prefill_sm100", (10, 3), "bf16", (64, 64), "q1", "thd", "none", False, "mha", True): Entry(
        "always", None, "sm103_thd_short_q_d64_bf16_20261227"
    ),
    ("sdpa_fwd_prefill_sm100", (10, 3), "f16", (64, 64), "mtp", "thd", "causal_br", False, "gqa", False): Entry(
        "always", None, "sm103_thd_short_q_d64_f16_20261227"
    ),
    ("sdpa_fwd_prefill_sm100", (10, 3), "f16", (64, 64), "mtp", "thd", "causal_br", False, "gqa", True): Entry(
        "always", None, "sm103_thd_short_q_d64_f16_20261227"
    ),
    ("sdpa_fwd_prefill_sm100", (10, 3), "f16", (64, 64), "mtp", "thd", "causal_br", False, "mha", False): Entry(
        "le", 31.001, "sm103_thd_short_q_d64_f16_20261227"
    ),
    ("sdpa_fwd_prefill_sm100", (10, 3), "f16", (64, 64), "mtp", "thd", "causal_br", False, "mha", True): Entry(
        "le", 31.551, "sm103_thd_short_q_d64_f16_20261227"
    ),
    ("sdpa_fwd_prefill_sm100", (10, 3), "f16", (64, 64), "q1", "thd", "none", False, "gqa", False): Entry("always", None, "sm103_thd_short_q_d64_f16_20261227"),
    ("sdpa_fwd_prefill_sm100", (10, 3), "f16", (64, 64), "q1", "thd", "none", False, "gqa", True): Entry("always", None, "sm103_thd_short_q_d64_f16_20261227"),
    ("sdpa_fwd_prefill_sm100", (10, 3), "f16", (64, 64), "q1", "thd", "none", False, "gqa_unpacked", False): Entry(
        "always", None, "sm103_thd_short_q_d64_f16_20261227"
    ),
    ("sdpa_fwd_prefill_sm100", (10, 3), "f16", (64, 64), "q1", "thd", "none", False, "gqa_unpacked", True): Entry(
        "always", None, "sm103_thd_short_q_d64_f16_20261227"
    ),
    ("sdpa_fwd_prefill_sm100", (10, 3), "f16", (64, 64), "q1", "thd", "none", False, "mha", False): Entry("always", None, "sm103_thd_short_q_d64_f16_20261227"),
    ("sdpa_fwd_prefill_sm100", (10, 3), "f16", (64, 64), "q1", "thd", "none", False, "mha", True): Entry("always", None, "sm103_thd_short_q_d64_f16_20261227"),
    ("sdpa_fwd_prefill_sm100", (10, 3), "bf16", (128, 128), "mtp", "thd", "causal_br", False, "gqa", False): Entry(
        "always", None, "sm103_thd_short_q_d128_bf16_20261227"
    ),
    ("sdpa_fwd_prefill_sm100", (10, 3), "bf16", (128, 128), "mtp", "thd", "causal_br", False, "gqa", True): Entry(
        "always", None, "sm103_thd_short_q_d128_bf16_20261227"
    ),
    ("sdpa_fwd_prefill_sm100", (10, 3), "bf16", (128, 128), "q1", "thd", "none", False, "gqa", False): Entry(
        "always", None, "sm103_thd_short_q_d128_bf16_20261227"
    ),
    ("sdpa_fwd_prefill_sm100", (10, 3), "bf16", (128, 128), "q1", "thd", "none", False, "gqa", True): Entry(
        "always", None, "sm103_thd_short_q_d128_bf16_20261227"
    ),
    ("sdpa_fwd_prefill_sm100", (10, 3), "bf16", (128, 128), "q1", "thd", "none", False, "mha", False): Entry(
        "always", None, "sm103_thd_short_q_d128_bf16_20261227"
    ),
    ("sdpa_fwd_prefill_sm100", (10, 3), "bf16", (128, 128), "q1", "thd", "none", False, "mha", True): Entry(
        "always", None, "sm103_thd_short_q_d128_bf16_20261227"
    ),
    ("sdpa_fwd_prefill_sm100", (10, 3), "f16", (128, 128), "mtp", "thd", "causal_br", False, "gqa", False): Entry(
        "always", None, "sm103_thd_short_q_d128_f16_20261227"
    ),
    ("sdpa_fwd_prefill_sm100", (10, 3), "f16", (128, 128), "mtp", "thd", "causal_br", False, "gqa", True): Entry(
        "always", None, "sm103_thd_short_q_d128_f16_20261227"
    ),
    ("sdpa_fwd_prefill_sm100", (10, 3), "f16", (128, 128), "q1", "thd", "none", False, "gqa", False): Entry(
        "always", None, "sm103_thd_short_q_d128_f16_20261227"
    ),
    ("sdpa_fwd_prefill_sm100", (10, 3), "f16", (128, 128), "q1", "thd", "none", False, "gqa", True): Entry(
        "always", None, "sm103_thd_short_q_d128_f16_20261227"
    ),
    ("sdpa_fwd_prefill_sm100", (10, 3), "f16", (128, 128), "q1", "thd", "none", False, "mha", False): Entry(
        "always", None, "sm103_thd_short_q_d128_f16_20261227"
    ),
    ("sdpa_fwd_prefill_sm100", (10, 3), "f16", (128, 128), "q1", "thd", "none", False, "mha", True): Entry(
        "always", None, "sm103_thd_short_q_d128_f16_20261227"
    ),
    ("sdpa_fwd_prefill_sm107", (10, 7), "bf16", (64, 64), "mtp", "thd", "causal_br", False, "gqa", False): Entry(
        "always", None, "sm107_thd_short_q_d64_bf16_20261227"
    ),
    ("sdpa_fwd_prefill_sm107", (10, 7), "bf16", (64, 64), "mtp", "thd", "causal_br", False, "gqa", True): Entry(
        "always", None, "sm107_thd_short_q_d64_bf16_20261227"
    ),
    ("sdpa_fwd_prefill_sm107", (10, 7), "bf16", (64, 64), "mtp", "thd", "causal_br", False, "mha", False): Entry(
        "always", None, "sm107_thd_short_q_d64_bf16_20261227"
    ),
    ("sdpa_fwd_prefill_sm107", (10, 7), "bf16", (64, 64), "mtp", "thd", "causal_br", False, "mha", True): Entry(
        "always", None, "sm107_thd_short_q_d64_bf16_20261227"
    ),
    ("sdpa_fwd_prefill_sm107", (10, 7), "bf16", (64, 64), "q1", "thd", "none", False, "gqa", False): Entry(
        "always", None, "sm107_thd_short_q_d64_bf16_20261227"
    ),
    ("sdpa_fwd_prefill_sm107", (10, 7), "bf16", (64, 64), "q1", "thd", "none", False, "gqa", True): Entry(
        "always", None, "sm107_thd_short_q_d64_bf16_20261227"
    ),
    ("sdpa_fwd_prefill_sm107", (10, 7), "bf16", (64, 64), "q1", "thd", "none", False, "mha", False): Entry(
        "always", None, "sm107_thd_short_q_d64_bf16_20261227"
    ),
    ("sdpa_fwd_prefill_sm107", (10, 7), "bf16", (64, 64), "q1", "thd", "none", False, "mha", True): Entry(
        "always", None, "sm107_thd_short_q_d64_bf16_20261227"
    ),
    ("sdpa_fwd_prefill_sm107", (10, 7), "bf16", (128, 128), "mtp", "thd", "causal_br", False, "gqa", False): Entry(
        "always", None, "sm107_thd_short_q_d128_bf16_20261227"
    ),
    ("sdpa_fwd_prefill_sm107", (10, 7), "bf16", (128, 128), "mtp", "thd", "causal_br", False, "gqa", True): Entry(
        "always", None, "sm107_thd_short_q_d128_bf16_20261227"
    ),
    ("sdpa_fwd_prefill_sm107", (10, 7), "bf16", (128, 128), "q1", "thd", "none", False, "gqa", False): Entry(
        "always", None, "sm107_thd_short_q_d128_bf16_20261227"
    ),
    ("sdpa_fwd_prefill_sm107", (10, 7), "bf16", (128, 128), "q1", "thd", "none", False, "gqa", True): Entry(
        "always", None, "sm107_thd_short_q_d128_bf16_20261227"
    ),
    ("sdpa_fwd_prefill_sm107", (10, 7), "bf16", (128, 128), "q1", "thd", "none", False, "mha", False): Entry(
        "always", None, "sm107_thd_short_q_d128_bf16_20261227"
    ),
    ("sdpa_fwd_prefill_sm107", (10, 7), "bf16", (128, 128), "q1", "thd", "none", False, "mha", True): Entry(
        "always", None, "sm107_thd_short_q_d128_bf16_20261227"
    ),
    # study dense_d128_split_key_bw_20261123: the same split class on B200 and Rubin (`_sm100_dense_split`). B200 is fit on
    # sm100_d128_dense_prefill_cc100_20261121's cells (cuDNN 9.24.0.43), Rubin on the sm107_dense_d128_longkv cells; FROST leads below a
    # cost / tile ceiling on B200 and across Rubin's whole-pack split class. Graphs the row does not split keep the hand rules.
    ("sdpa_fwd_prefill_sm100", (10, 0), "bf16", (128, 128), "prefill", "dense", "causal_br", False, "gqa_split", False): Entry(
        "le", 39.452, "dense_d128_split_key_bw_20261123"
    ),
    ("sdpa_fwd_prefill_sm100", (10, 0), "bf16", (128, 128), "prefill", "dense", "causal_br", False, "gqa_split", True): Entry(
        "le", 7.065, "dense_d128_split_key_bw_20261123", "tiles"
    ),
    ("sdpa_fwd_prefill_sm107", (10, 7), "bf16", (128, 128), "prefill", "dense", "causal_br", False, "gqa_split", False): Entry(
        "always", None, "dense_d128_split_key_bw_20261123"
    ),
    ("sdpa_fwd_prefill_sm107", (10, 7), "bf16", (128, 128), "prefill", "dense", "causal_br", False, "gqa_split", True): Entry(
        "always", None, "dense_d128_split_key_bw_20261123"
    ),
    # study sm80_d576_paged_v3_20261117 (A100-SXM4 80GB, cuDNN 9.24.0.43, FE b085f3499; paged THD-Q D576 x 512 MQA causal prefill over the
    # whole range, stratified by launch tiles and cache; 120 train cells). On the tile it replaces sm80_d576_prefill_20261117's floor of
    # 2^7.5 tiles, set by one short-cache square, with 2^4.79: kimi_k3-tp8 / tp4 long-KV chunks lead (backend 1.56-1.60x). Holdout at fresh
    # h_q, scored once: 9 changed at 0.507 (worst 0.747). Off the tile the fit matched the existing entry on every train cell; it stays.
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (576, 512), "prefill", "paged", "causal_br", False, "gqa", False): Entry(
        "ge", 4.7925, "sm80_d576_paged_v3_20261117", "tiles"
    ),
    # study sm80_prefill_gaps_20261117 (A100-SXM4 80GB, cuDNN 9.24.0.43, FE b085f3499; causal prefill S_q >= 17 over the whole range:
    # chunks S_q 17-4096 over KV 256-128k and squares 128-8192, on and off the tile, b 1-8; paged THD Q (the context path) d64, d64 + sink,
    # d64 + sink + 128-key window, d192 x 128, d256, d512 MQA, and dense d512 MQA; 640 train cells). Holdout at fresh heads, scored once:
    # 0.38-0.74 geomean of changed cells (worst 1.049). Paged d128 changed no holdout cell: no entry. The paged d192 x 128 and d256 twins
    # are retired: an edge supplement at few query tokens over a long cache with many heads (sm80_prefill_gaps_edge_20261117) lost
    # 1.30-1.47x on their cost floors (THD Q cannot split KV); the d64, d64 + sink and d512 twins passed it (worst 1.015).
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (512, 512), "prefill", "dense", "causal_br", False, "gqa", False): Entry(
        "ge", 23.544, "sm80_prefill_gaps_20261117"
    ),
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (512, 512), "prefill", "dense", "causal_br", False, "gqa", True): Entry(
        "always", None, "sm80_prefill_gaps_20261117"
    ),
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (512, 512), "prefill", "paged", "causal_br", False, "gqa", False): Entry(
        "ge", 2.5, "sm80_prefill_gaps_20261117", "tiles"
    ),
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (512, 512), "prefill", "paged", "causal_br", False, "gqa", True): Entry(
        "ge", 3.085, "sm80_prefill_gaps_20261117", "tiles"
    ),
    # study sm80_paged_d64_ontile_pcie_20261118 (A100 80GB PCIe 300 W, FE e0d68be47): the on-tile paged THD-Q d64 causal floors, re-fit
    # in their own form on the nightly's board (the 2^34.161 / 2^33.792 floors came from a 275 W board that slowed the FROST leg), 100
    # train cells per class. Fresh holdout at 8 new head pairs, scored once: no sink 17 changed at 0.739 (worst 0.921), sink 16 changed
    # at 0.807 (worst 1.016). Nightly rows moved: 8 llama3.2 at 0.798 of the backend, 4 gpt-oss (sink) at 0.575. Off the tile unchanged.
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (64, 64), "prefill", "paged", "causal_br", False, "gqa", False): Entry(
        "ge", 29.292, "sm80_paged_d64_ontile_pcie_20261118"
    ),
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (64, 64), "prefill", "paged", "causal_br", False, "gqa", True): Entry("ge", 26.588, "sm80_prefill_gaps_20261117"),
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (64, 64), "prefill", "paged", "causal_br", True, "gqa", False): Entry(
        "ge", 30.044, "sm80_paged_d64_ontile_pcie_20261118"
    ),
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (64, 64), "prefill", "paged", "causal_br", True, "gqa", True): Entry("ge", 27.047, "sm80_prefill_gaps_20261117"),
    # study sm80_paged_thd_splitpack_20261223 (A100-SXM4-80GB, cuDNN 9.24.0.43 and 9.30.0.32): paged GQA, bottom-right causal, after
    # the SM80 bodies gained THD-Q split and PackGQA; THD-Q context and padded-Q generation cells of each class, 720 train cells
    # (constrained fit on 9.24) and a 252-cell holdout at fresh head pairs, scored once per tier. Twins passed on both tiers:
    # d128 prefill (changed cells at geomean 0.33-0.68 of the measured default, worst 0.78) and d64 mtp. The d64 mtp key holds
    # sm80_gen_gaps_20261117's entries, which cc 8.6 / 8.9 and f16 borrow, so it stays. The other classes failed or had a side with
    # no changed cell, and keep their entries or the hand rules.
    # study sm80_paged_d128_prefill_v4_20261226 (A100-SXM4-80GB, cuDNN 9.24.0.43 and 9.30.0.32) replaces that study's d128 pair: 288
    # train cells (THD-Q context and padded-Q generation, S_q 17-4096, KV 256-128k), fit for the largest net time saved, and a 64-cell
    # holdout at fresh head pairs, scored once per tier. FROST leads from ~23 KV tiles on the 128-key tile and ~111 off it; smaller
    # launches keep the backend, where FROST's metadata and split-combine kernels outweigh its main kernel.
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (128, 128), "prefill", "paged", "causal_br", False, "gqa", False): Entry(
        "ge", 4.5, "sm80_paged_d128_prefill_v4_20261226", "kv_tiles"
    ),
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (128, 128), "prefill", "paged", "causal_br", False, "gqa", True): Entry(
        "ge", 6.798, "sm80_paged_d128_prefill_v4_20261226", "kv_tiles"
    ),
    # study sm80_paged_d64_swa_pcie_20261118 (A100 80GB PCIe 300 W; paged THD-Q d64 sliding-window prefill, 80 train cells per class):
    # with or without a sink, FROST leads from 256 query tokens per request (without a sink, off the tile, from 2^6.5 parallel tiles).
    # Shorter chunks keep the backend (S_q <= 128: FROST 1.03-1.20). Holdout at fresh heads, scored once: 0.607 / 0.631 without a
    # sink, 0.804 / 0.876 (worst 0.978) with one. Replaces the gaps study's sink `tiles` floors, which no lower threshold could fix.
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (64, 64), "prefill", "paged", "window", False, "gqa", False): Entry(
        "ge", 8.0, "sm80_paged_d64_swa_pcie_20261118", "q"
    ),
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (64, 64), "prefill", "paged", "window", False, "gqa", True): Entry(
        "ge", 6.5, "sm80_paged_d64_swa_pcie_20261118", "tiles"
    ),
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (64, 64), "prefill", "paged", "window", True, "gqa", False): Entry(
        "ge", 8.0, "sm80_paged_d64_swa_pcie_20261118", "q"
    ),
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (64, 64), "prefill", "paged", "window", True, "gqa", True): Entry(
        "ge", 8.0, "sm80_paged_d64_swa_pcie_20261118", "q"
    ),
    # study sm80_paged_d192x192_v2_20261117 (A100, cuDNN 9.24.0.43, FE bb01aa882; paged THD-Q d192 x 192 causal prefill, e.g. step5 64/4):
    # fit on v1's train and holdout (sm80_paged_d192x192_20261117, whose on-tile floor lost 1.35x on short-cache squares), chunks S_q
    # 17-4096 over KV 256-128k and squares, groups 2-16. Fresh holdout, scored once: 0.612 (13 changed, worst 0.729) on the tile, 0.626
    # (11, worst 0.844) off it. The 512-key window class keeps the backend (v1 fit `never`).
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (192, 192), "prefill", "paged", "causal_br", False, "gqa", False): Entry(
        "ge", 35.442, "sm80_paged_d192x192_v2_20261117", "cost", ("ge", 7.5, "q")
    ),
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (192, 192), "prefill", "paged", "causal_br", False, "gqa", True): Entry(
        "ge", 35.878, "sm80_paged_d192x192_v2_20261117", "cost", ("ge", 5.5, "q")
    ),
    # study sm80_paged_d256_d192_v3_20261117 (A100, FE 72184216d): the retired d256 and d192 x 128 paged THD-Q causal prefill classes,
    # refit on every earlier cell of them pooled (sm80_prefill_gaps_20261117, its edge supplement, sm80_paged_d256_d192_v2_20261117; 744
    # cells, default = the backend) with a query-token condition that keeps few-query long-cache chunks on the backend. Fresh holdout at
    # new head pairs incl. that edge, scored once: d192 x 128 0.680 / 0.678 (worst 0.917), d256 0.587 / 0.592 (worst 1.055).
    # study sm80_paged_d192x128_pcie_20261121: v3's on-tile d192 x 128 floor, same form, re-fit on the nightly's board. The off-tile entry
    # below stays v3's.
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (192, 128), "prefill", "paged", "causal_br", False, "gqa", False): Entry(
        "ge", 29.226, "sm80_paged_d192x128_pcie_20261121", "cost", ("ge", 6.5, "q")
    ),
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (192, 128), "prefill", "paged", "causal_br", False, "gqa", True): Entry(
        "ge", 6.792, "sm80_paged_d256_d192_v3_20261117", "tiles", ("ge", 7.506, "q")
    ),
    # study sm80_paged_d256_v7_pcie_20261118 (A100 80GB PCIe 300 W, FE e0d68be47): v3's on-tile d256 floor re-fit on the nightly's board
    # (v3 was fit on a 275 W board that slowed the FROST leg), same form, on 198 cells. qwen3.5 rows at cost 2^36.0 ran the backend at
    # 1.14-1.47x. Fresh on-tile holdout incl. single-KV-head pairs, scored once: 13 changed at 0.702 (worst 0.896); the nightly rows
    # it moves run at 0.780 of the backend (worst 0.872). Off the tile v3 stays: a lower floor there lost 1.33x on a single-KV-head chunk.
    # study sm80_d256_paged_prefill_v8_20261228 (A100-SXM4 80GB, cuDNN 9.24.0.43 + 9.30.0.38 pooled fit, 9.29.0.40 scored; paged
    # THD-Q d256 GQA causal prefill under the refit SM80 paged THD split chooser, chunks of 17-2048 queries over 8k-131k keys and
    # squares; 200 train cells, a 64-cell holdout at fresh head pairs scored once per backend). Holdout changed cells: on the tile
    # 0.38 of the old default with no loser; off the tile 0.45-0.54, worst 1.22.
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (256, 256), "prefill", "paged", "causal_br", False, "gqa", False): Entry(
        "ge", 4.5, "sm80_d256_paged_prefill_v8_20261228", "kv_tiles"
    ),
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (256, 256), "prefill", "paged", "causal_br", False, "gqa", True): Entry(
        "ge", 4.5, "sm80_d256_paged_prefill_v8_20261228", "kv_tiles"
    ),
    # study sm80_paged_d256_swa_v4_pcie_20261121: windowed d256 prefill. `cost` ignores the window, so the floors also need a wide grid:
    # with few parallel tiles FROST's time stays flat as heads drop while the backend's falls. Off the tile the grid alone decides.
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (256, 256), "prefill", "paged", "window", False, "gqa", False): Entry(
        "ge", 27.792, "sm80_paged_d256_swa_v4_pcie_20261121", "cost", ("ge", 7.453, "tiles")
    ),
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (256, 256), "prefill", "paged", "window", False, "gqa", True): Entry(
        "ge", 8.085, "sm80_paged_d256_swa_v4_pcie_20261121", "tiles"
    ),
    # study sm80_gen_gaps_20261117 (A100-SXM4 80GB, cuDNN 9.24.0.43, FE c9d0bcb7d; the generation path's padded-Q paged GQA decode
    # shapes with no entry: d64 MTP / verify, d64 windowed, d128 windowed and d192 x 192 causal / windowed MTP / verify; b 1-128, KV 1k-128k
    # on and off the tile, windows 512-2048 keys; 660 train cells; the backend ran them 1.2-5.1x behind). Holdout at fresh heads, scored
    # once: 0.21-0.53 geomean of changed cells (worst 0.932). d64 windowed single-row failed (1.381) there. d512 is #2636's.
    # study sm80_paged_window_decode_pcie_20261118 (A100 80GB PCIe 300 W; padded-Q paged window decode without a sink, the gaps study's
    # cells re-timed plus d128 single-row): d128 MTP on the tile leads at every S_q (holdout 0.366); single-row decode leads up to 2^5.5
    # parallel tiles (d128, 0.590 / 0.644) and, for d64, up to 2^7.5 tiles on the tile and 2^10.661 query rows off it (0.738 / 0.545).
    # Past them the two run close (FROST 0.82-1.35 of the backend), so the backend keeps them.
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (128, 128), "mtp", "paged", "window", False, "gqa", False): Entry(
        "always", None, "sm80_paged_window_decode_pcie_20261118"
    ),
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (128, 128), "q1", "paged", "window", False, "gqa", False): Entry(
        "le", 5.5, "sm80_paged_window_decode_pcie_20261118", "tiles"
    ),
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (128, 128), "q1", "paged", "window", False, "gqa", True): Entry(
        "le", 5.5, "sm80_paged_window_decode_pcie_20261118", "tiles"
    ),
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (64, 64), "q1", "paged", "window", False, "gqa", False): Entry(
        "le", 7.5, "sm80_paged_window_decode_pcie_20261118", "tiles"
    ),
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (64, 64), "q1", "paged", "window", False, "gqa", True): Entry(
        "le", 10.661, "sm80_paged_window_decode_pcie_20261118", "rows"
    ),
    # study sm80_paged_d192x192_swa_pcie_20261124 (A100 80GB PCIe 300 W): padded-Q paged d192 x 192 window single-row decode without a
    # sink leads up to 2^4.792 parallel tiles on the tile and 2^7.161 query rows off it. Windowed d192 x 192 prefill has no entry.
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (192, 192), "q1", "paged", "window", False, "gqa", False): Entry(
        "le", 4.792, "sm80_paged_d192x192_swa_pcie_20261124", "tiles"
    ),
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (192, 192), "q1", "paged", "window", False, "gqa", True): Entry(
        "le", 7.161, "sm80_paged_d192x192_swa_pcie_20261124", "rows"
    ),
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (128, 128), "mtp", "paged", "window", False, "gqa", True): Entry("ge", 0.5, "sm80_gen_gaps_20261117", "tiles"),
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (128, 128), "verify", "paged", "window", False, "gqa", False): Entry("ge", 22.292, "sm80_gen_gaps_20261117"),
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (128, 128), "verify", "paged", "window", False, "gqa", True): Entry(
        "ge", 9.483, "sm80_gen_gaps_20261117", "rows"
    ),
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (192, 192), "mtp", "paged", "causal_br", False, "gqa", False): Entry("always", None, "sm80_gen_gaps_20261117"),
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (192, 192), "mtp", "paged", "causal_br", False, "gqa", True): Entry("always", None, "sm80_gen_gaps_20261117"),
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (192, 192), "mtp", "paged", "window", False, "gqa", False): Entry("ge", 0.5, "sm80_gen_gaps_20261117", "tiles"),
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (192, 192), "mtp", "paged", "window", False, "gqa", True): Entry("always", None, "sm80_gen_gaps_20261117"),
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (192, 192), "verify", "paged", "causal_br", False, "gqa", False): Entry("always", None, "sm80_gen_gaps_20261117"),
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (192, 192), "verify", "paged", "causal_br", False, "gqa", True): Entry("ge", 26.832, "sm80_gen_gaps_20261117"),
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (192, 192), "verify", "paged", "window", False, "gqa", False): Entry("always", None, "sm80_gen_gaps_20261117"),
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (192, 192), "verify", "paged", "window", False, "gqa", True): Entry("le", 33.585, "sm80_gen_gaps_20261117"),
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (64, 64), "mtp", "paged", "causal_br", False, "gqa", False): Entry("always", None, "sm80_gen_gaps_20261117"),
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (64, 64), "mtp", "paged", "causal_br", False, "gqa", True): Entry("always", None, "sm80_gen_gaps_20261117"),
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (64, 64), "mtp", "paged", "window", False, "gqa", False): Entry("always", None, "sm80_gen_gaps_20261117"),
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (64, 64), "mtp", "paged", "window", False, "gqa", True): Entry("ge", 7.792, "sm80_gen_gaps_20261117", "rows"),
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (64, 64), "verify", "paged", "causal_br", False, "gqa", True): Entry("always", None, "sm80_gen_gaps_20261117"),
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (64, 64), "verify", "paged", "window", False, "gqa", False): Entry("always", None, "sm80_gen_gaps_20261117"),
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (64, 64), "verify", "paged", "window", False, "gqa", True): Entry("always", None, "sm80_gen_gaps_20261117"),
    # study sm80_thd_verify_unpacked_20261117 (A100-SXM4 80GB, cuDNN 9.24.0.43, FE fa4f913c2; paged THD-Q GQA verify, S_q 5-16, b 1-64,
    # KV 256-128k on and off the tile; the k_prefetch / d256 engines run it unpacked and unsplit; 420 train cells). d128, d256 and d256
    # windowed fit `never` (the backend leads: no entry). d192 x 128 leads on few rows, d64 past a rows / cost floor; holdout at fresh heads,
    # scored once: 0.866-0.880 and 0.833-0.859 (worst 1.095). Its d64 floors are re-fit below.
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (192, 128), "verify", "paged", "causal_br", False, "gqa_unpacked", False): Entry(
        "le", 9.5, "sm80_thd_verify_unpacked_20261117", "rows"
    ),
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (192, 128), "verify", "paged", "causal_br", False, "gqa_unpacked", True): Entry(
        "le", 9.377, "sm80_thd_verify_unpacked_20261117", "rows"
    ),
    # study sm80_thd_verify_d64_pcie_20261118 (A100 80GB PCIe 300 W, the nightly's board; the d64 train cells above re-timed, 120 cells):
    # no sink keeps the incumbent form with lower floors (rows 11.453 -> 9.877, cost 27.161 -> 24.455). Holdout at fresh heads, scored
    # once: 0.889 / 0.991 (worst 1.028). Its sink twin failed off the tile (1.150 at a 257-key cache); see sm80_thd_verify_sink_v2 below.
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (64, 64), "verify", "paged", "causal_br", False, "gqa_unpacked", False): Entry(
        "ge", 9.877, "sm80_thd_verify_d64_pcie_20261118", "rows"
    ),
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (64, 64), "verify", "paged", "causal_br", False, "gqa_unpacked", True): Entry(
        "ge", 24.455, "sm80_thd_verify_d64_pcie_20261118"
    ),
    # study sm80_thd_verify_sink_v2_20261227 (A100-SXM4 80GB, cuDNN 9.24.0.43 and 9.30.0.32; paged THD-Q d64 GQA verify with a sink, S_q
    # 5-16, causal and a 128-key window; sm80_thd_verify_unpacked_20261117's 168 sink cells re-timed busy-warm as train, a 64-cell holdout
    # at fresh heads scored once per tier). FROST leads past a cost floor (causal) and on window launches of >= 2^8.5 tiles on the tile
    # or <= 2^13 keys off it. Holdout: 40 changed cells at 0.794-0.954 per side, net +20.8 ms, worst 1.182 (4 us).
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (64, 64), "verify", "paged", "causal_br", True, "gqa_unpacked", False): Entry(
        "ge", 19.953, "sm80_thd_verify_sink_v2_20261227"
    ),
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (64, 64), "verify", "paged", "causal_br", True, "gqa_unpacked", True): Entry(
        "ge", 20.591, "sm80_thd_verify_sink_v2_20261227"
    ),
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (64, 64), "verify", "paged", "window", True, "gqa_unpacked", False): Entry(
        "ge", 8.5, "sm80_thd_verify_sink_v2_20261227", "tiles"
    ),
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (64, 64), "verify", "paged", "window", True, "gqa_unpacked", True): Entry(
        "le", 13.0, "sm80_thd_verify_sink_v2_20261227", "kv"
    ),
    # study sm80_dense_chunk_20261117 (A100-SXM4 80GB, cuDNN 9.24.0.43, FE fa4f913c2; dense BSHD causal prefill over the whole range:
    # chunks S_q 5-4096 over KV 256-128k and squares 128-8192, on and off the tile, b 1-8; 480 train cells). Replaces the d256 GQA causal
    # (sm80_dense_prefill_r4_20261101) and d64 MHA causal (sm80_dense_prefill_20261031) entries, which trailed long-KV chunks FROST ran
    # 2-3x faster. Holdout at fresh heads, scored once: d256 GQA 0.332 / 0.612, d64 MHA 0.712 / 0.730 (worst 1.052). d128 (MHA failed,
    # GQA's off-tile side changed no holdout cell), d256 MHA and d64 GQA failed: they keep their entries / hand rules.
    # Its d256 GQA entries are refit by sm80_dense_chunk_v2_20261227 (below); its d64 MHA entries stay.
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (64, 64), "prefill", "dense", "causal_br", False, "mha", False): Entry(
        "always", None, "sm80_dense_chunk_20261117"
    ),
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (64, 64), "prefill", "dense", "causal_br", False, "mha", True): Entry("ge", 20.329, "sm80_dense_chunk_20261117"),
    # study sm80_dense_chunk_v2_20261227 (A100-SXM4 80GB, cuDNN 9.24.0.43 and 9.30.0.32; the inference harness's dense BSHD causal prefill:
    # chunks S_q 5-4096 over KV 256-128k and squares 128-8192, on and off the tile; sm80_dense_chunk_20261117's 672 cells re-timed busy-warm
    # as train, a 192-cell holdout at fresh heads scored once per tier). d128 MHA, d256 and d64 GQA lead from the floors below (holdout
    # over these 8 sides: net +38.8 ms on 9.24, worst 1.348). d64 MHA failed and keeps the entries above. d128 GQA passed the holdout but
    # moves recorded cells past the near-best cell bound: it keeps sm80_dense_d128_gqa_v4_split_20261117's entries. Timed on A100 bf16
    # only: the parts and dtype that borrowed the entries it replaced keep them (TRANSFER_RETAINED).
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (128, 128), "prefill", "dense", "causal_br", False, "mha", False): Entry(
        "ge", 25.344, "sm80_dense_chunk_v2_20261227"
    ),
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (128, 128), "prefill", "dense", "causal_br", False, "mha", True): Entry(
        "ge", 9.502, "sm80_dense_chunk_v2_20261227", "kv"
    ),
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (256, 256), "prefill", "dense", "causal_br", False, "gqa", False): Entry(
        "ge", 3.5, "sm80_dense_chunk_v2_20261227", "kv_tiles", ("ge", 7.5, "kv")
    ),
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (256, 256), "prefill", "dense", "causal_br", False, "gqa", True): Entry(
        "ge", 3.67, "sm80_dense_chunk_v2_20261227", "kv_tiles"
    ),
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (256, 256), "prefill", "dense", "causal_br", False, "mha", False): Entry(
        "ge", 6.085, "sm80_dense_chunk_v2_20261227", "kv_tiles"
    ),
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (256, 256), "prefill", "dense", "causal_br", False, "mha", True): Entry(
        "ge", 6.255, "sm80_dense_chunk_v2_20261227", "kv_tiles", ("ge", 7.508, "kv")
    ),
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (64, 64), "prefill", "dense", "causal_br", False, "gqa", False): Entry(
        "ge", 19.544, "sm80_dense_chunk_v2_20261227"
    ),
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (64, 64), "prefill", "dense", "causal_br", False, "gqa", True): Entry(
        "ge", 7.508, "sm80_dense_chunk_v2_20261227", "kv"
    ),
    # study sm80_paged_mtp_sink_20261117 (A100-SXM4 80GB, cuDNN 9.24.0.43, FE 9bdf9a8ab; the same generation graph, paged page 16,
    # d64 with a sink, full and 128-key window, s_q 2-4, b 1-128, KV 4k-128k; 280 train cells, a 60-cell seeded holdout scored once:
    # the four classes moved 47 cells at 0.29-0.41 geomean, worst 1.07). The a100 nightly (run-547) had gpt-oss paged MTP at 3.9-8.4x.
    # Its full-cache entries were refit by study sm80_sink_split_20261128 (A100 80GB PCIe 300 W, cuDNN 9.24.0.43) once the row split
    # these graphs: FROST leads at every launch size (train 120 changed cells at 0.097-0.103, holdout at fresh head pairs 15 at 0.106).
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (64, 64), "mtp", "paged", "causal_br", True, "gqa", False): Entry("always", None, "sm80_sink_split_20261128"),
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (64, 64), "mtp", "paged", "causal_br", True, "gqa", True): Entry("always", None, "sm80_sink_split_20261128"),
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (64, 64), "mtp", "paged", "window", True, "gqa", False): Entry(
        "ge", 2.5, "sm80_paged_mtp_sink_20261117", "tiles"
    ),
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (64, 64), "mtp", "paged", "window", True, "gqa", True): Entry("ge", 4.0, "sm80_paged_mtp_sink_20261117", "tiles"),
    # study sm80_d64_verify_place_20261128 (A100 80GB PCIe 300 W, cuDNN 9.24.0.43; the row splitting sink graphs with its paged decode
    # split model): d64 paged verify with a sink over the whole cache leads at every launch size. Before, the class had no verify entry
    # and fell back to the d64 prefill floor (train 280 changed cells at 0.136-0.160, holdout at fresh head pairs 9 at 0.161). Without a
    # sink, on the tile, it also leads below sm80_gen_gaps_20261117's floor (train 36 changed cells at 0.191; a supplementary holdout at
    # fresh head pairs below that floor, 48 at 0.329, worst 0.717).
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (64, 64), "verify", "paged", "causal_br", False, "gqa", False): Entry(
        "always", None, "sm80_d64_verify_place_20261128"
    ),
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (64, 64), "verify", "paged", "causal_br", True, "gqa", False): Entry(
        "always", None, "sm80_d64_verify_place_20261128"
    ),
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (64, 64), "verify", "paged", "causal_br", True, "gqa", True): Entry(
        "always", None, "sm80_d64_verify_place_20261128"
    ),
    # study sm80_d128_decode_place_20261128 v2 (A100 80GB PCIe 300 W, cuDNN 9.24.0.43; the row's paged decode split model; full and
    # ragged batches): d128 paged MHA MTP had no entry and trailed; FROST leads up to 2^7.45 parallel tiles (train 401 changed cells at
    # 0.568-0.586, holdout at fresh head pairs 31 at 0.65, worst 1.005). GQA and MHA decode (S_q 1) did not move at fresh head pairs.
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (128, 128), "mtp", "paged", "causal_br", False, "mha", False): Entry(
        "le", 7.453, "sm80_d128_decode_place_20261128", "tiles"
    ),
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (128, 128), "mtp", "paged", "causal_br", False, "mha", True): Entry(
        "le", 7.453, "sm80_d128_decode_place_20261128", "tiles"
    ),
    # study sm80_d512_decode_v3_pcie_20261121: d512 decode over one or more KV heads, K / V shared or distinct. The floors are on `cost`,
    # which grows with h_kv, so a cache with more KV heads reaches them at fewer keys.
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (512, 512), "mtp", "dense", "causal_br", False, "gqa", False): Entry(
        "always", None, "sm80_d512_decode_v3_pcie_20261121"
    ),
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (512, 512), "mtp", "dense", "causal_br", False, "gqa", True): Entry(
        "always", None, "sm80_d512_decode_v3_pcie_20261121"
    ),
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (512, 512), "mtp", "paged", "causal_br", False, "gqa", False): Entry(
        "ge", 22.792, "sm80_d512_decode_v3_pcie_20261121"
    ),
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (512, 512), "mtp", "paged", "causal_br", False, "gqa", True): Entry(
        "ge", 22.86, "sm80_d512_decode_v3_pcie_20261121"
    ),
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (512, 512), "q1", "dense", "none", False, "gqa", False): Entry("ge", 25.002, "sm80_d512_decode_v3_pcie_20261121"),
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (512, 512), "q1", "dense", "none", False, "gqa", True): Entry("ge", 25.296, "sm80_d512_decode_v3_pcie_20261121"),
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (512, 512), "q1", "paged", "none", False, "gqa", False): Entry("ge", 26.002, "sm80_d512_decode_v3_pcie_20261121"),
    ("sdpa_fwd_prefill_sm80", (8, 0), "bf16", (512, 512), "q1", "paged", "none", False, "gqa", True): Entry("ge", 26.305, "sm80_d512_decode_v3_pcie_20261121"),
    # study sm90_decode_gaps_20261117 (H100 80GB HBM3, cuDNN 9.24.0.43, FE dbae6eec5; SM90 decode classes no study answered, found by
    # re-timing the h200 nightly on the branch: paged d512 verify (gemma4 global) and paged d256 sliding-window decode / MTP / verify
    # (gemma4 SWA, window 1024); 763 train cells fitted under the criterion, a 48-cell holdout scored once). FROST runs 0.05 of the
    # backend on paged d512 verify (the nightly ran the backend at 32-84x) and 0.31-0.44 on the windowed d256 classes (2.8-3.8x).
    ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (256, 256), "mtp", "paged", "window", False, "gqa_unpacked", False): Entry(
        "always", None, "sm90_decode_gaps_20261117"
    ),
    ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (256, 256), "mtp", "paged", "window", False, "gqa_unpacked", True): Entry(
        "always", None, "sm90_decode_gaps_20261117"
    ),
    ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (256, 256), "q1", "paged", "window", False, "gqa_unpacked", False): Entry(
        "le", 6.0, "sm90_decode_gaps_20261117", "tiles"
    ),
    ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (256, 256), "q1", "paged", "window", False, "gqa_unpacked", True): Entry(
        "le", 6.0, "sm90_decode_gaps_20261117", "tiles"
    ),
    ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (256, 256), "verify", "paged", "window", False, "gqa", False): Entry("always", None, "sm90_decode_gaps_20261117"),
    ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (256, 256), "verify", "paged", "window", False, "gqa", True): Entry("always", None, "sm90_decode_gaps_20261117"),
    ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (512, 512), "verify", "paged", "causal_br", False, "gqa", False): Entry(
        "always", None, "sm90_decode_gaps_20261117"
    ),
    ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (512, 512), "verify", "paged", "causal_br", False, "gqa", True): Entry(
        "always", None, "sm90_decode_gaps_20261117"
    ),
    # study sm90_decode_gaps_20261117, supplement (36 fresh cells, scored once): gemma4 SWA's own windowed paged d256 single-row /
    # MTP twins (groups 2 / 4) lead too: 0.32-0.41 of the backend, worst 0.68.
    ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (256, 256), "mtp", "paged", "window", False, "gqa", False): Entry("always", None, "sm90_decode_gaps_20261117"),
    ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (256, 256), "mtp", "paged", "window", False, "gqa", True): Entry("always", None, "sm90_decode_gaps_20261117"),
    ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (256, 256), "q1", "paged", "window", False, "gqa", False): Entry("always", None, "sm90_decode_gaps_20261117"),
    ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (256, 256), "q1", "paged", "window", False, "gqa", True): Entry("le", 32.001, "sm90_decode_gaps_20261117"),
    # study sm90_decode_20261112 (H200 700 W, cuDNN 9.30.0.4; the same graphs and lattice as sm80_decode_20261112 without d64 /
    # D576, which the SM90 row does not serve, plus d512 absorbed MLA dense and paged page 64; 820 train cells + an 88-cell holdout:
    # mtp / verify 0.01-0.20 geomean, d512 q1 0.25-0.33, d256 paged q1 0.94. Dense verify d128 lost 1.08-1.14x at 40/8 b24-96
    # (group 5) and d256 q1 1.74-1.83x (group 12): no entry for those classes)
    ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (128, 128), "mtp", "paged", "causal_br", False, "gqa", False): Entry("always", None, "sm90_decode_20261112"),
    ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (128, 128), "mtp", "paged", "causal_br", False, "gqa", True): Entry("always", None, "sm90_decode_20261112"),
    ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (128, 128), "q1", "paged", "none", False, "gqa", False): Entry("never", None, "sm90_decode_20261112"),
    ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (128, 128), "q1", "paged", "none", False, "gqa", True): Entry("never", None, "sm90_decode_20261112"),
    ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (128, 128), "verify", "paged", "causal_br", False, "gqa", False): Entry("always", None, "sm90_decode_20261112"),
    ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (128, 128), "verify", "paged", "causal_br", False, "gqa", True): Entry("always", None, "sm90_decode_20261112"),
    ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (256, 256), "mtp", "dense", "causal_br", False, "gqa", False): Entry("always", None, "sm90_decode_20261112"),
    ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (256, 256), "mtp", "dense", "causal_br", False, "gqa", True): Entry("always", None, "sm90_decode_20261112"),
    ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (256, 256), "mtp", "paged", "causal_br", False, "gqa", False): Entry("always", None, "sm90_decode_20261112"),
    ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (256, 256), "mtp", "paged", "causal_br", False, "gqa", True): Entry("always", None, "sm90_decode_20261112"),
    # study sm90_q1_decode_resplit_20261124 (H200, under the SM90 decode split constants): paged d256 single-row decode leads from
    # 2^24.503 cost on the tile, and off it from 2^24.004 cost with at least 2^1.5 parallel tiles.
    ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (256, 256), "q1", "paged", "none", False, "gqa", False): Entry("ge", 24.503, "sm90_q1_decode_resplit_20261124"),
    ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (256, 256), "q1", "paged", "none", False, "gqa", True): Entry(
        "ge", 24.004, "sm90_q1_decode_resplit_20261124", "cost", ("ge", 1.5, "tiles")
    ),
    ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (256, 256), "verify", "dense", "causal_br", False, "gqa", False): Entry("always", None, "sm90_decode_20261112"),
    ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (256, 256), "verify", "dense", "causal_br", False, "gqa", True): Entry("always", None, "sm90_decode_20261112"),
    ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (256, 256), "verify", "paged", "causal_br", False, "gqa", False): Entry("always", None, "sm90_decode_20261112"),
    ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (256, 256), "verify", "paged", "causal_br", False, "gqa", True): Entry("always", None, "sm90_decode_20261112"),
    ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (512, 512), "mtp", "paged", "causal_br", False, "gqa", False): Entry("always", None, "sm90_decode_20261112"),
    ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (512, 512), "mtp", "paged", "causal_br", False, "gqa", True): Entry("always", None, "sm90_decode_20261112"),
    ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (512, 512), "q1", "dense", "none", False, "gqa", False): Entry("ge", 24.5, "sm90_decode_20261112"),
    ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (512, 512), "q1", "dense", "none", False, "gqa", True): Entry("ge", 23.505, "sm90_decode_20261112"),
    ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (512, 512), "q1", "paged", "none", False, "gqa", False): Entry("ge", 24.5, "sm90_decode_20261112"),
    ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (512, 512), "q1", "paged", "none", False, "gqa", True): Entry("always", None, "sm90_decode_20261112"),
    # study sm90_d128_h100_refit_20261114 (1x H100 SXM (Lambda), cuDNN 9.27.0): exact dense d128 bf16 graphs the SM90 D128
    # template serves; 356 training cells from an earlier frozen sweep on the same part, the FROST time the plan this tree
    # ships, qualified on a fresh 136-cell holdout off the training lattice (odd heads and batches, off-tile lengths); legs
    # backend-only, FROST-first and default dispatch, profiler kernel time after an L2 flush. No entry (the fresh holdout failed
    # the generated entry or its twin's); _place_sm90_d128 answers them: mtp/gqa_unpacked/causal_br/off,
    # mtp/gqa_unpacked/causal_br/on, mtp/mha/none/off, mtp/mha/none/on, prefill/gqa/causal_br/off, prefill/gqa/causal_br/on,
    # prefill/gqa/none/off, prefill/gqa/none/on, prefill/mha/causal_br/off, prefill/mha/causal_br/on, prefill/mha/causal_tl/off,
    # prefill/mha/causal_tl/on, prefill/mha/none/off, prefill/mha/none/on, verify/gqa/causal_br/off, verify/gqa/causal_br/on,
    # verify/gqa/none/off, verify/gqa/none/on. Replaces an older study's entries for the same keys, refit here under this
    # tree's plan order: mtp/gqa/causal_br/on, mtp/gqa/causal_br/off.
    ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (128, 128), "mtp", "dense", "causal_br", False, "gqa", False): Entry(
        "always", None, "sm90_d128_h100_refit_20261114"
    ),
    ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (128, 128), "mtp", "dense", "causal_br", False, "gqa", True): Entry(
        "always", None, "sm90_d128_h100_refit_20261114"
    ),
    # study sm90_dense_d256_chunk_v2_20261117 (H100 80GB, cuDNN 9.24.0.43, FE 7c63bf4ff; dense bottom-right d256 chunks, groups 2-16,
    # b 1-4, q 128-2048, KV 4k-131k with an off-tile lattice of its own; 726 train cells fitted under the criterion, a 72-cell holdout
    # of new head pairs scored once: 7 changed at 0.70 / 0.57, worst 1.06). FROST leads while few query tiles are in flight (the h200
    # nightly's qwen3.5 TP4 / TP8 chunks ran the backend at 1.8-4.1x); v1 failed at group 2, outside its train grid.
    ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (256, 256), "prefill", "dense", "causal_br", False, "gqa", False): Entry(
        "le", 6.085, "sm90_dense_d256_chunk_v2_20261117", "tiles"
    ),
    ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (256, 256), "prefill", "dense", "causal_br", False, "gqa", True): Entry(
        "le", 5.407, "sm90_dense_d256_chunk_v2_20261117", "tiles"
    ),
    # study sm90_dense_d256_q1_fullpack_h100_20261118 (H100 80GB, cuDNN 9.24.0.43, FE 4faf13dea; dense d256 single-row decode, groups
    # 2-16, b 1-128, KV 2k-131k on and off the tile, mean of 100 cold launches; 152 train cells of whole-group packs, a 40-cell holdout of
    # new head pairs scored once: 20 + 20 changed at 0.83 / 0.81, worst 0.92). FROST leads once the decode carries enough work; graphs
    # the row packs only in part (gqa_partial) or not at all lost 1.35-2.6x and keep the backend. h200 run-564 qwen3.5: 24 rows at 0.85.
    ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (256, 256), "q1", "dense", "none", False, "gqa", False): Entry(
        "ge", 26.001, "sm90_dense_d256_q1_fullpack_h100_20261118"
    ),
    ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (256, 256), "q1", "dense", "none", False, "gqa", True): Entry(
        "ge", 1.5, "sm90_dense_d256_q1_fullpack_h100_20261118", "tiles"
    ),
    # study sm90_mha_mtp_v2_20261117 re-fits the MHA twins (H100 80GB, cuDNN 9.24.0.43, FE ba0b35370; heads 4-64 MHA, b 1-64, s_q 2/4,
    # KV 8k-128k with a full off-tile lattice; 240 train cells, a 60-cell holdout scored once: 34 changed at 0.54-0.59, worst 0.98).
    # FROST splits the cache where the backend does not, so few head-batch units over a long KV lead (h200 ar_dit 9/9 ran 6.4x).
    ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (128, 128), "mtp", "dense", "causal_br", False, "mha", False): Entry(
        "le", 6.08, "sm90_mha_mtp_v2_20261117", "tiles"
    ),
    ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (128, 128), "mtp", "dense", "causal_br", False, "mha", True): Entry(
        "le", 6.29, "sm90_mha_mtp_v2_20261117", "tiles"
    ),
    ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (128, 128), "mtp", "dense", "none", False, "gqa", False): Entry("always", None, "sm90_d128_h100_refit_20261114"),
    ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (128, 128), "mtp", "dense", "none", False, "gqa", True): Entry("always", None, "sm90_d128_h100_refit_20261114"),
    ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (128, 128), "mtp", "dense", "none", False, "gqa_unpacked", False): Entry(
        "never", None, "sm90_d128_h100_refit_20261114"
    ),
    ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (128, 128), "mtp", "dense", "none", False, "gqa_unpacked", True): Entry(
        "le", 23.977, "sm90_d128_h100_refit_20261114"
    ),
    ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (128, 128), "prefill", "dense", "causal_tl", False, "gqa", False): Entry(
        "ge", 8.293, "sm90_d128_h100_refit_20261114", "kv"
    ),
    ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (128, 128), "prefill", "dense", "causal_tl", False, "gqa", True): Entry(
        "always", None, "sm90_d128_h100_refit_20261114"
    ),
    # study sm107_dense_decode_20261031 (cuDNN 9.29.0.18; cc 10.7, 216 SMs; dense bf16 decode and MTP, s_q 1-4: d64 with the gpt-oss
    # masks (sink, window + sink, neither), GQA 4 / 8; d256 without a sink, GQA 4-16; b 1-128, S_kv 3k-128k on and off the tile;
    # 396 train + 52 scored random holdout cells incl. groups 5, 6, 12; d256 single-row decode keeps the hand order: its
    # frontier moves with the group, which one cost threshold per class cannot follow). The sink-free MTP classes and the mask-free
    # d64 single-row decode keep no entry: _place_sm107_f16 leads every dense decode-shaped graph and trails dense single-row decode.
    ("sdpa_fwd_prefill_sm107", (10, 7), "bf16", (64, 64), "mtp", "dense", "causal_br", True, "gqa", False): Entry(
        "always", None, "sm107_dense_decode_20261031"
    ),
    ("sdpa_fwd_prefill_sm107", (10, 7), "bf16", (64, 64), "mtp", "dense", "causal_br", True, "gqa", True): Entry("always", None, "sm107_dense_decode_20261031"),
    ("sdpa_fwd_prefill_sm107", (10, 7), "bf16", (64, 64), "mtp", "dense", "window", True, "gqa", False): Entry("always", None, "sm107_dense_decode_20261031"),
    ("sdpa_fwd_prefill_sm107", (10, 7), "bf16", (64, 64), "mtp", "dense", "window", True, "gqa", True): Entry("always", None, "sm107_dense_decode_20261031"),
    # study sm107_d64_sink_prefill_20261112 (208-SM Rubin, cuDNN 9.30.0.4; benchmark/attention_inference's context graph: dense d64
    # with a sink, bottom-right causal with and without a 128-key window, GQA 8, s_q 128-8192, S_kv 2k-131k on and off the tile,
    # b 1 / 4; 264 train cells (measured default regret 1.52, up to 37.8x) + a 48-cell seeded holdout scored once: 0.61 geomean
    # of the measured default per class, worst 1.08)
    ("sdpa_fwd_prefill_sm107", (10, 7), "bf16", (64, 64), "prefill", "dense", "causal_br", True, "gqa", False): Entry(
        "le", 8.5, "sm107_d64_sink_prefill_20261112", "tiles"
    ),
    ("sdpa_fwd_prefill_sm107", (10, 7), "bf16", (64, 64), "prefill", "dense", "causal_br", True, "gqa", True): Entry(
        "always", None, "sm107_d64_sink_prefill_20261112"
    ),
    ("sdpa_fwd_prefill_sm107", (10, 7), "bf16", (64, 64), "prefill", "dense", "window", True, "gqa", False): Entry(
        "le", 8.5, "sm107_d64_sink_prefill_20261112", "tiles"
    ),
    ("sdpa_fwd_prefill_sm107", (10, 7), "bf16", (64, 64), "prefill", "dense", "window", True, "gqa", True): Entry(
        "always", None, "sm107_d64_sink_prefill_20261112"
    ),
    # study sm107_paged_d64_sink_prefill_20261117 (Rubin paged gpt-oss d64 + sink prefill, trained on chunks over KV >= 4k): its two
    # entries are retired. A KV-edge supplement (edge_supp_20261117/d64sinkkv: squares and short caches) lost 1.36x on the tile and 1.65x
    # off it on small squares; re-studied as sm107_paged_d64_sink_v2_20261117 (below).
    # study sm107_paged_d64_sink_v2_20261117 (208-SM Rubin, cuDNN 9.30.0.4, FE c80a51fdb; paged THD exact total-Q gpt-oss d64 + sink
    # bottom-right causal prefill over the class's whole range: chunks S_q 5-4096 over KV 256-128k and squares 32-8192, on and off the
    # tile, groups 3-8, b 1-32; 200 train cells). Lead from KV 2^13.5 on the tile and 2^8.5 off it (changed train 0.520 / 0.702);
    # holdout at fresh heads, scored once, 0.531 / 0.601 (worst 0.996).
    ("sdpa_fwd_prefill_sm107", (10, 7), "bf16", (64, 64), "prefill", "paged", "causal_br", True, "gqa", False): Entry(
        "ge", 13.5, "sm107_paged_d64_sink_v2_20261117", "kv"
    ),
    ("sdpa_fwd_prefill_sm107", (10, 7), "bf16", (64, 64), "prefill", "paged", "causal_br", True, "gqa", True): Entry(
        "ge", 8.504, "sm107_paged_d64_sink_v2_20261117", "kv"
    ),
    # study sm120_decode_20261112 (RTX PRO 6000 Server, cuDNN 9.30.0.4; benchmark/attention_inference's generation graph, s_q 1-4:
    # paged d128 / d256 GQA page 16, d512 / D576xV512 absorbed MLA dense and paged, d64 sink (and window 128) paged MTP; b 1-64, S_kv
    # 8k-131k on and off the tile; 333 train cells + a seeded holdout scored once per class: 0.34-0.67 geomean of the measured default,
    # worst 0.65. The sink-only d64 MTP class lost 1.21x on the holdout and dense d512 s_q 1 stays with the #2497 rule: no entry.
    # Its paged d512 and D576 s_q 1 entries are retired: the group, which the key cannot carry, decides there
    # (sm120_paged_d512_q1_v2_20261117 and the D576 transfer check sm120_paged_d576_q1_xfer_20261117; fwd/placement._place_sm120_f16))
    # Its d128 paged MTP entries (sm120_paged_d128_mtp_20261117, `le 5.5 tiles`) are retired the same way: FROST's time is flat in
    # the GQA group and the backend's grows with it, so the group decides (sm120_paged_d128_mtp_v6_20261117; fwd/placement._place_sm120_f16).
    # study sm120_dense_q_plan_20261215 (RTX PRO 6000 Server, 188 SMs, cuDNN 9.24.0.43; 9.30 checked): padded-Q bf16 prefill over paged K/V
    # past 16 query rows, keyed on the first FROST plan's query tile and packing (`_sm120_dense_q_plan`). 168 train cells fitted under the
    # criterion. Two seeded holdouts (h2 seed 1215, 47 bf16 cells; dq_hold, 37): 12 and 9 changed cells in these D64 classes, worst 1.062
    # and 1.008 (9.30: 1.048, 1.063). bf16 only: the f16 twins of these classes failed sm120_dense_q_plan_v2_20261217's holdout.
    # On the 128-key tile only (no off-tile cell was timed).
    ("sdpa_fwd_prefill_sm120", (12, 0), "bf16", (64, 64), "prefill", "paged", "causal_br", False, "gqa_m64", False): Entry(
        "le", 8.5, "sm120_dense_q_plan_20261215", "tiles"
    ),
    ("sdpa_fwd_prefill_sm120", (12, 0), "bf16", (64, 64), "prefill", "paged", "causal_br", False, "gqa_m64p", False): Entry(
        "always", None, "sm120_dense_q_plan_20261215"
    ),
    ("sdpa_fwd_prefill_sm120", (12, 0), "bf16", (64, 64), "prefill", "paged", "causal_br", False, "mha_m64", False): Entry(
        "le", 8.5, "sm120_dense_q_plan_20261215", "tiles"
    ),
    # study sm120_dense_q_plan_v2_20261217 (RTX PRO 6000 Server, 188 SMs; each cell against the faster of cuDNN 9.24.0.43 and 9.30.0.22):
    # the same plan classes refit on sm120_dense_q_plan_20261215's train cells and both its holdouts plus 19 f16 twins (f16 runs the bf16
    # plans), with D128 keyed from 256 query rows. Pre-registered seeded holdout (seed 1217, 112 cells whose verdict changes, up to 8 per
    # dtype and class), scored once on 9.24 and 9.30. These classes passed both, bf16 and f16 (changed cells geomean 0.69-0.99, worst
    # 1.080); bf16 D64 `gqa_m128` / `gqa_m128p` keep sm120_dense_q_plan_20261215's verdict. D128 MHA plans failed (bf16 m128 geomean 1.012 on 9.30, m64 worst 1.21) and keep the hand rule, as does D128 `gqa_m64`.
    ("sdpa_fwd_prefill_sm120", (12, 0), "bf16", (128, 128), "prefill", "paged", "causal_br", False, "gqa_m128", False): Entry(
        "le", 10.5, "sm120_dense_q_plan_v2_20261217", "q"
    ),
    ("sdpa_fwd_prefill_sm120", (12, 0), "bf16", (64, 64), "prefill", "paged", "causal_br", False, "gqa_m128", False): Entry(
        "always", None, "sm120_dense_q_plan_v2_20261217"
    ),
    ("sdpa_fwd_prefill_sm120", (12, 0), "bf16", (64, 64), "prefill", "paged", "causal_br", False, "gqa_m128p", False): Entry(
        "always", None, "sm120_dense_q_plan_v2_20261217"
    ),
    ("sdpa_fwd_prefill_sm120", (12, 0), "bf16", (64, 64), "prefill", "paged", "causal_br", False, "mha_m128", False): Entry(
        "always", None, "sm120_dense_q_plan_v2_20261217"
    ),
    # study sm120_paged_dense_q_split_20261218 (RTX PRO 6000 Server, 188 SMs; each cell against the faster of cuDNN 9.24.0.43 and
    # 9.30.0.22): the same dense-query paged prefill with FROST's first plan split at the heuristic's own count (`...s`), timed against
    # the unsplit lead, the backend and pinned counts 2-16. 120 train cells (96 bf16, 24 f16 twins running the bf16 entries), a seeded
    # holdout of 48 changed cells scored once on 9.24 and 9.30: these packed 128-row classes passed in bf16 and f16 (changed cells
    # geomean 0.23-0.62, worst 0.987). The 64-row split classes did not (D128 worst 1.87) and keep the unsplit lead.
    ("sdpa_fwd_prefill_sm120", (12, 0), "bf16", (64, 64), "prefill", "paged", "causal_br", False, "gqa_m128ps", False): Entry(
        "always", None, "sm120_paged_dense_q_split_20261218"
    ),
    ("sdpa_fwd_prefill_sm120", (12, 0), "bf16", (128, 128), "prefill", "paged", "causal_br", False, "gqa_m128ps", False): Entry(
        "ge", 10.746, "sm120_paged_dense_q_split_20261218", "kv"
    ),
    # study sm120_paged_d128_body_20261117 (RTX PRO 6000 Server, cuDNN 9.24.0.43, FE a09a291e7; paged d128 at s_q 2-16 past 32
    # packed rows, which the decode tile declines (`gqa_body`), causal and windowed; groups 2-16, b 1-64, KV 4k-131k on and off the
    # tile; 480 train cells fitted under the criterion, a 70-cell holdout scored once: 37 changed at 0.39-0.81, worst 0.985). The
    # prefill body runs 0.32-0.67 of the backend from about 2^9-2^11 query rows in flight and 1.5x behind it at b 1, so ripple /
    # laguna / step37 MTP and verify leave the backend (rtxpro6000 run-553, 1.9-2.7x) while one-request MTP keeps it.
    ("sdpa_fwd_prefill_sm120", (12, 0), "bf16", (128, 128), "mtp", "paged", "causal_br", False, "gqa_body", False): Entry(
        "ge", 8.792, "sm120_paged_d128_body_20261117", "rows"
    ),
    ("sdpa_fwd_prefill_sm120", (12, 0), "bf16", (128, 128), "mtp", "paged", "causal_br", False, "gqa_body", True): Entry(
        "ge", 10.161, "sm120_paged_d128_body_20261117", "rows"
    ),
    ("sdpa_fwd_prefill_sm120", (12, 0), "bf16", (128, 128), "mtp", "paged", "window", False, "gqa_body", False): Entry(
        "ge", 8.792, "sm120_paged_d128_body_20261117", "rows"
    ),
    ("sdpa_fwd_prefill_sm120", (12, 0), "bf16", (128, 128), "mtp", "paged", "window", False, "gqa_body", True): Entry(
        "ge", 10.161, "sm120_paged_d128_body_20261117", "rows"
    ),
    ("sdpa_fwd_prefill_sm120", (12, 0), "bf16", (128, 128), "prefill", "paged", "causal_br", False, "gqa_body", False): Entry(
        "ge", 10.792, "sm120_paged_d128_body_20261117", "rows"
    ),
    ("sdpa_fwd_prefill_sm120", (12, 0), "bf16", (128, 128), "prefill", "paged", "causal_br", False, "gqa_body", True): Entry(
        "ge", 4.5, "sm120_paged_d128_body_20261117", "tiles"
    ),
    ("sdpa_fwd_prefill_sm120", (12, 0), "bf16", (128, 128), "prefill", "paged", "window", False, "gqa_body", False): Entry(
        "ge", 4.5, "sm120_paged_d128_body_20261117", "tiles"
    ),
    ("sdpa_fwd_prefill_sm120", (12, 0), "bf16", (128, 128), "prefill", "paged", "window", False, "gqa_body", True): Entry(
        "ge", 4.5, "sm120_paged_d128_body_20261117", "tiles"
    ),
    # study sm120_paged_window_decode_20261117 (RTX PRO 6000 Server, cuDNN 9.24.0.43, FE b9eb6fead; paged sliding-window decode at s_q 1,
    # d64 / d128 / d256, groups 2-16, windows 256-4096, KV 4k-131k on and off the tile; 256 train cells fitted under the criterion, a
    # 60-cell holdout scored once: 25 changed at 0.20-0.63, worst 1.00). The decode split clips KV to the window (c59994a55), so FROST
    # leads windowed decode the hand rule trails at d64 / d128 (gemma4 31B SWA at TP4 ran the backend at 3.7x; muse_spark SWA at 2.3-4.4x).
    ("sdpa_fwd_prefill_sm120", (12, 0), "bf16", (128, 128), "q1", "paged", "window", False, "gqa", False): Entry(
        "le", 5.5, "sm120_paged_window_decode_20261117", "tiles"
    ),
    ("sdpa_fwd_prefill_sm120", (12, 0), "bf16", (128, 128), "q1", "paged", "window", False, "gqa", True): Entry(
        "le", 4.5, "sm120_paged_window_decode_20261117", "tiles"
    ),
    ("sdpa_fwd_prefill_sm120", (12, 0), "bf16", (256, 256), "q1", "paged", "window", False, "gqa", False): Entry(
        "always", None, "sm120_paged_window_decode_20261117"
    ),
    ("sdpa_fwd_prefill_sm120", (12, 0), "bf16", (256, 256), "q1", "paged", "window", False, "gqa", True): Entry(
        "always", None, "sm120_paged_window_decode_20261117"
    ),
    ("sdpa_fwd_prefill_sm120", (12, 0), "bf16", (64, 64), "q1", "paged", "window", False, "gqa", False): Entry(
        "le", 5.5, "sm120_paged_window_decode_20261117", "tiles"
    ),
    ("sdpa_fwd_prefill_sm120", (12, 0), "bf16", (64, 64), "q1", "paged", "window", False, "gqa", True): Entry(
        "le", 6.5, "sm120_paged_window_decode_20261117", "tiles"
    ),
    # study sm120_paged_window_decode_d192_v2_20261117 (RTX PRO 6000 Server, cuDNN 9.24.0.43, FE 9d464839d; paged sliding-window decode at s_q 1,
    # d192 x V128, groups 2-16 including ones that do not divide the decode tile, windows 512-4096, KV 8k-128k on and off the tile;
    # 417 train cells plus v1's 197, fitted under the criterion; a 70-cell holdout over groups 4-14 scored once: 45 changed at
    # 0.31-0.39, worst 1.07). v1 failed at group 12 on a train grid of groups 8 / 16. MiMo-V2's SWA decode (this geometry) carries a
    # sink, another class; step5 SWA is d192 x 192.
    ("sdpa_fwd_prefill_sm120", (12, 0), "bf16", (192, 128), "q1", "paged", "window", False, "gqa", False): Entry(
        "le", 6.5, "sm120_paged_window_decode_d192_v2_20261117", "tiles"
    ),
    ("sdpa_fwd_prefill_sm120", (12, 0), "bf16", (192, 128), "q1", "paged", "window", False, "gqa", True): Entry(
        "le", 6.5, "sm120_paged_window_decode_d192_v2_20261117", "tiles"
    ),
    # study sm120_window_prefill_20261117 (RTX PRO 6000 Server, cuDNN 9.24.0.43, FE c59994a55; dense bottom-right chunks and squares,
    # d256 window 1024 and d512 MQA window 128; 221 train cells, a served-pair and an other-group holdout, each scored once: 0.34-0.58
    # geomean, worst 0.70). The hand rule trailed every windowed square; DSv4 d512 SWA squares ran 0.31-0.34 of the backend. The d256
    # twin is retired: an edge supplement at S_q 5-193 (edge_supp_20261117) lost 1.125 off the tile on a b 16 square of 33; the d512
    # twin passed it (0.484, worst 0.792). The d256 class is re-studied over its whole S_q range (sm120_window_d256_v2_20261117).
    ("sdpa_fwd_prefill_sm120", (12, 0), "bf16", (512, 512), "prefill", "dense", "window", False, "gqa", False): Entry(
        "always", None, "sm120_window_prefill_20261117"
    ),
    ("sdpa_fwd_prefill_sm120", (12, 0), "bf16", (512, 512), "prefill", "dense", "window", False, "gqa", True): Entry(
        "always", None, "sm120_window_prefill_20261117"
    ),
    ("sdpa_fwd_prefill_sm120", (12, 0), "bf16", (128, 128), "q1", "paged", "none", False, "gqa", False): Entry("never", None, "sm120_decode_20261112"),
    ("sdpa_fwd_prefill_sm120", (12, 0), "bf16", (128, 128), "q1", "paged", "none", False, "gqa", True): Entry("never", None, "sm120_decode_20261112"),
    ("sdpa_fwd_prefill_sm120", (12, 0), "bf16", (256, 256), "q1", "paged", "none", False, "gqa", False): Entry("never", None, "sm120_decode_20261112"),
    ("sdpa_fwd_prefill_sm120", (12, 0), "bf16", (256, 256), "q1", "paged", "none", False, "gqa", True): Entry("never", None, "sm120_decode_20261112"),
    ("sdpa_fwd_prefill_sm120", (12, 0), "bf16", (576, 512), "q1", "dense", "none", False, "gqa", False): Entry("always", None, "sm120_decode_20261112"),
    ("sdpa_fwd_prefill_sm120", (12, 0), "bf16", (576, 512), "q1", "dense", "none", False, "gqa", True): Entry("always", None, "sm120_decode_20261112"),
    # study sm120_paged_d64_swa_sink_mtp_20261121: windowed sink d64 speculative decode under FROST's current split. Only a one-tile grid
    # keeps the backend on the tile; off it FROST leads throughout.
    ("sdpa_fwd_prefill_sm120", (12, 0), "bf16", (64, 64), "mtp", "paged", "window", True, "gqa", False): Entry(
        "ge", 0.5, "sm120_paged_d64_swa_sink_mtp_20261121", "tiles"
    ),
    ("sdpa_fwd_prefill_sm120", (12, 0), "bf16", (64, 64), "mtp", "paged", "window", True, "gqa", True): Entry(
        "always", None, "sm120_paged_d64_swa_sink_mtp_20261121"
    ),
    # study sm107_decode_q1_20261112 (208-SM Rubin, cuDNN 9.30.0.4; benchmark/attention_inference's generation graph, s_q == 1:
    # dense d256 GQA 4-16 and paged d512 / D576xV512 absorbed MLA over one KV head, page 64 / 32; b 1-128, S_kv 2k-131k on and off
    # the tile; 309 train cells + a 48-cell seeded holdout scored once per class (new / measured default 0.20-0.48 geomean, worst
    # 0.64); the d512 / D576 entries also cover h_kv 2, checked separately. d128 is not included: no holdout cell moved). Its dense
    # d256 entries (on the tile `ge cost 25.506`, off it `ge tiles 5.5`) are retired: FROST's wins and losses there follow its planned
    # launch's CTA count, not cost, and the SM107 hand rule decides the class (study sm107_dense_d256_q1_cta_v2_20261118).
    ("sdpa_fwd_prefill_sm107", (10, 7), "bf16", (512, 512), "q1", "paged", "none", False, "gqa", False): Entry("always", None, "sm107_decode_q1_20261112"),
    ("sdpa_fwd_prefill_sm107", (10, 7), "bf16", (512, 512), "q1", "paged", "none", False, "gqa", True): Entry("always", None, "sm107_decode_q1_20261112"),
    ("sdpa_fwd_prefill_sm107", (10, 7), "bf16", (576, 512), "q1", "paged", "none", False, "gqa", False): Entry("always", None, "sm107_decode_q1_20261112"),
    ("sdpa_fwd_prefill_sm107", (10, 7), "bf16", (576, 512), "q1", "paged", "none", False, "gqa", True): Entry("always", None, "sm107_decode_q1_20261112"),
    # study sm107_decode_q1_20261226 (208 / 216-SM Rubin, cuDNN 9.30.0.32; benchmark/attention_inference's generation graph, s_q == 1,
    # bf16: 588 cells of the near-best fixture re-timed, constrained single-feature fit, then a 192-cell seeded holdout off the train
    # lattice scored once). Only the paged d192 x 128 GQA twin passed: 10 changed holdout cells at 0.639 of the measured default,
    # worst 0.914. The other head pairs keep their hand rules.
    ("sdpa_fwd_prefill_sm107", (10, 7), "bf16", (192, 128), "q1", "paged", "none", False, "gqa", False): Entry("always", None, "sm107_decode_q1_20261226"),
    ("sdpa_fwd_prefill_sm107", (10, 7), "bf16", (192, 128), "q1", "paged", "none", False, "gqa", True): Entry("always", None, "sm107_decode_q1_20261226"),
    # study sm107_d128_paged_q1_lead_20261223 (212-SM Rubin, cuDNN 9.30.0, FE 7c9dd7e478; paged dense-Q d128 s_q == 1 over the
    # split-KV decode model of sm107_d128_decode_split_partials_20261223; GQA 4-16, h_kv 1-8, b 1-64, KV 4k-131k on and off the tile,
    # page 16 / 32 / 64; 360 train cells, constrained fit): one parallel tile from KV 2^15 leads (changed train 0.741, worst 1.013);
    # a seeded holdout moved one cell, 0.977. Off the tile no holdout cell moved, so that side has no entry.
    ("sdpa_fwd_prefill_sm107", (10, 7), "bf16", (128, 128), "q1", "paged", "none", False, "gqa", False): Entry(
        "le", 0.5, "sm107_d128_paged_q1_lead_20261223", "tiles", ("ge", 15.0, "kv")
    ),
    # study sm107_dense_chunk_20261117 (Rubin dense d256 chunks, trained at S_q >= 256): its two `always` entries are retired. The
    # class starts at S_q 5, and an edge supplement there (edge_supp_20261117) lost 1.58x off the tile on a b 8 square of 64. The
    # class was re-studied as sm107_dense_d256_v2_20261117 (also retired, below).
    # study sm107_dense_d256_v2_20261117 (its `ge kv 11.5` floor): retired. A short-cache chunk supplement (edge_supp_20261117/
    # shortkv) found it trailing decode-shaped chunks (S_q 8 over KV 0.5-2k) that the hand rule leads, at 5.9-7.8x.
    # study sm100_d576_prefill_20261117, Rubin part (208-SM Rubin, cuDNN 9.30.0.4, FE 8014a2c75): the B200 study's dense cells
    # (160 train). FROST leads everywhere: changed train cells 0.115 (worst 0.310); holdout 0.091-0.104 (worst 0.251). Paged
    # D576 prefill has no FROST plan on Rubin and no entry. Only h_kv 1 was measured.
    ("sdpa_fwd_prefill_sm107", (10, 7), "bf16", (576, 512), "prefill", "dense", "causal_br", False, "gqa", False): Entry(
        "always", None, "sm100_d576_prefill_20261117"
    ),
    ("sdpa_fwd_prefill_sm107", (10, 7), "bf16", (576, 512), "prefill", "dense", "causal_br", False, "gqa", True): Entry(
        "always", None, "sm100_d576_prefill_20261117"
    ),
    # study sm120_window_sink_prefill_20261117 (dense window-128 sink d192 x 128, trained at S_q >= 256): its two entries are retired.
    # An edge supplement at S_q 5-192 lost up to 2.94x (on the tile, S_q 5) and 1.75x (off it) against the hand rule's lead.
    # study sm120_window_d256_v2_20261117 (RTX PRO 6000 Server, cuDNN 9.24.0.43, FE 65ce81615; benchmark/attention_inference's context
    # graph: dense d256 window 1024, bottom-right chunks S_q 5-2048 to KV 128k and squares 32-2048, on and off the tile, groups 2-5,
    # b 1-16; 200 train cells). Lead from KV 2^7.5 (changed train 0.563 / 0.650, worst 0.919); holdout at fresh heads, scored once,
    # 0.634 / 0.585 (worst 0.806).
    ("sdpa_fwd_prefill_sm120", (12, 0), "bf16", (256, 256), "prefill", "dense", "window", False, "gqa", False): Entry(
        "ge", 7.5, "sm120_window_d256_v2_20261117", "kv"
    ),
    ("sdpa_fwd_prefill_sm120", (12, 0), "bf16", (256, 256), "prefill", "dense", "window", False, "gqa", True): Entry(
        "ge", 7.508, "sm120_window_d256_v2_20261117", "kv"
    ),
    # study sm100_swa_prefill_20261031 (cuDNN 9.29.0.18; B100 850 W, cc 10.0; the sm103 study's grid and seeds: 320 train + 64 random
    # holdout cells; 90 training cells timed while another process held the GPU were re-timed, 32 of them moved > 5%)
    ("sdpa_fwd_prefill_sm100", (10, 0), "bf16", (128, 128), "prefill", "dense", "window", False, "gqa", False): Entry(
        "always", None, "sm100_swa_prefill_20261031"
    ),
    ("sdpa_fwd_prefill_sm100", (10, 0), "bf16", (128, 128), "prefill", "dense", "window", False, "gqa", True): Entry(
        "always", None, "sm100_swa_prefill_20261031"
    ),
    ("sdpa_fwd_prefill_sm100", (10, 0), "bf16", (128, 128), "prefill", "paged", "window", False, "gqa", False): Entry(
        "always", None, "sm100_swa_prefill_20261031"
    ),
    ("sdpa_fwd_prefill_sm100", (10, 0), "bf16", (128, 128), "prefill", "paged", "window", False, "gqa", True): Entry(
        "always", None, "sm100_swa_prefill_20261031"
    ),
    ("sdpa_fwd_prefill_sm100", (10, 0), "bf16", (256, 256), "prefill", "dense", "window", False, "gqa", False): Entry("le", 41.0, "sm100_swa_prefill_20261031"),
    ("sdpa_fwd_prefill_sm100", (10, 0), "bf16", (256, 256), "prefill", "dense", "window", False, "gqa", True): Entry(
        "always", None, "sm100_swa_prefill_20261031"
    ),
    ("sdpa_fwd_prefill_sm100", (10, 0), "bf16", (256, 256), "prefill", "paged", "window", False, "gqa", False): Entry(
        "always", None, "sm100_swa_prefill_20261031"
    ),
    ("sdpa_fwd_prefill_sm100", (10, 0), "bf16", (256, 256), "prefill", "paged", "window", False, "gqa", True): Entry(
        "always", None, "sm100_swa_prefill_20261031"
    ),
    ("sdpa_fwd_prefill_sm100", (10, 0), "bf16", (64, 64), "prefill", "dense", "window", False, "gqa", False): Entry(
        "always", None, "sm100_swa_prefill_20261031"
    ),
    ("sdpa_fwd_prefill_sm100", (10, 0), "bf16", (64, 64), "prefill", "dense", "window", False, "gqa", True): Entry(
        "always", None, "sm100_swa_prefill_20261031"
    ),
    ("sdpa_fwd_prefill_sm100", (10, 0), "bf16", (64, 64), "prefill", "dense", "window", True, "gqa", False): Entry(
        "always", None, "sm100_swa_prefill_20261031"
    ),
    ("sdpa_fwd_prefill_sm100", (10, 0), "bf16", (64, 64), "prefill", "dense", "window", True, "gqa", True): Entry("always", None, "sm100_swa_prefill_20261031"),
    ("sdpa_fwd_prefill_sm100", (10, 0), "bf16", (64, 64), "prefill", "paged", "window", False, "gqa", False): Entry(
        "always", None, "sm100_swa_prefill_20261031"
    ),
    ("sdpa_fwd_prefill_sm100", (10, 0), "bf16", (64, 64), "prefill", "paged", "window", False, "gqa", True): Entry(
        "always", None, "sm100_swa_prefill_20261031"
    ),
    ("sdpa_fwd_prefill_sm100", (10, 0), "bf16", (64, 64), "prefill", "paged", "window", True, "gqa", False): Entry(
        "always", None, "sm100_swa_prefill_20261031"
    ),
    ("sdpa_fwd_prefill_sm100", (10, 0), "bf16", (64, 64), "prefill", "paged", "window", True, "gqa", True): Entry("always", None, "sm100_swa_prefill_20261031"),
    # study sm103_swa_prefill_20261031 (cuDNN 9.29.0.18; B300; sliding-window context, dense and paged, d64 with and without
    # a sink, d128 / d256 without, windows 128 / 4096 in training; 320 train + 64 random + 32 on-tile holdout cells)
    ("sdpa_fwd_prefill_sm100", (10, 3), "bf16", (128, 128), "prefill", "dense", "window", False, "gqa", False): Entry(
        "always", None, "sm103_swa_prefill_20261031"
    ),
    ("sdpa_fwd_prefill_sm100", (10, 3), "bf16", (128, 128), "prefill", "dense", "window", False, "gqa", True): Entry(
        "always", None, "sm103_swa_prefill_20261031"
    ),
    ("sdpa_fwd_prefill_sm100", (10, 3), "bf16", (128, 128), "prefill", "paged", "window", False, "gqa", False): Entry(
        "always", None, "sm103_swa_prefill_20261031"
    ),
    ("sdpa_fwd_prefill_sm100", (10, 3), "bf16", (128, 128), "prefill", "paged", "window", False, "gqa", True): Entry(
        "always", None, "sm103_swa_prefill_20261031"
    ),
    ("sdpa_fwd_prefill_sm100", (10, 3), "bf16", (256, 256), "prefill", "dense", "window", False, "gqa", False): Entry("le", 41.0, "sm103_swa_prefill_20261031"),
    ("sdpa_fwd_prefill_sm100", (10, 3), "bf16", (256, 256), "prefill", "dense", "window", False, "gqa", True): Entry(
        "always", None, "sm103_swa_prefill_20261031"
    ),
    ("sdpa_fwd_prefill_sm100", (10, 3), "bf16", (256, 256), "prefill", "paged", "window", False, "gqa", False): Entry(
        "always", None, "sm103_swa_prefill_20261031"
    ),
    ("sdpa_fwd_prefill_sm100", (10, 3), "bf16", (256, 256), "prefill", "paged", "window", False, "gqa", True): Entry(
        "always", None, "sm103_swa_prefill_20261031"
    ),
    ("sdpa_fwd_prefill_sm100", (10, 3), "bf16", (64, 64), "prefill", "dense", "window", False, "gqa", False): Entry(
        "always", None, "sm103_swa_prefill_20261031"
    ),
    ("sdpa_fwd_prefill_sm100", (10, 3), "bf16", (64, 64), "prefill", "dense", "window", False, "gqa", True): Entry(
        "always", None, "sm103_swa_prefill_20261031"
    ),
    ("sdpa_fwd_prefill_sm100", (10, 3), "bf16", (64, 64), "prefill", "dense", "window", True, "gqa", False): Entry(
        "always", None, "sm103_swa_prefill_20261031"
    ),
    ("sdpa_fwd_prefill_sm100", (10, 3), "bf16", (64, 64), "prefill", "dense", "window", True, "gqa", True): Entry("always", None, "sm103_swa_prefill_20261031"),
    ("sdpa_fwd_prefill_sm100", (10, 3), "bf16", (64, 64), "prefill", "paged", "window", False, "gqa", False): Entry(
        "always", None, "sm103_swa_prefill_20261031"
    ),
    ("sdpa_fwd_prefill_sm100", (10, 3), "bf16", (64, 64), "prefill", "paged", "window", False, "gqa", True): Entry(
        "always", None, "sm103_swa_prefill_20261031"
    ),
    ("sdpa_fwd_prefill_sm100", (10, 3), "bf16", (64, 64), "prefill", "paged", "window", True, "gqa", False): Entry(
        "always", None, "sm103_swa_prefill_20261031"
    ),
    ("sdpa_fwd_prefill_sm100", (10, 3), "bf16", (64, 64), "prefill", "paged", "window", True, "gqa", True): Entry("always", None, "sm103_swa_prefill_20261031"),
    # study sm100_prefill_d192_gaps_20261118 (B200 1000 W on cuDNN 9.24.0.43 and 9.30.0.8, B300 1100 W transfer; the inference
    # benchmark's paged THD context, page 16, bottom-right causal, d192 x 192 full cache and 512 / 2048-key windows, GQA 4-16; 686 train
    # cells over all families + a 120-cell holdout at fresh head pairs, scored once on each board: changed 0.41-0.58 of the default;
    # run-559 gates GB200 10 rows at 0.540, GB300 10 rows at 0.513. The mimo d192 x 128 classes failed their B200 holdout at GQA 12: no entry)
    ("sdpa_fwd_prefill_sm100", (10, 0), "bf16", (192, 192), "prefill", "paged", "causal_br", False, "gqa", False): Entry(
        "always", None, "sm100_prefill_d192_gaps_20261118"
    ),
    ("sdpa_fwd_prefill_sm100", (10, 0), "bf16", (192, 192), "prefill", "paged", "causal_br", False, "gqa", True): Entry(
        "always", None, "sm100_prefill_d192_gaps_20261118"
    ),
    ("sdpa_fwd_prefill_sm100", (10, 0), "bf16", (192, 192), "prefill", "paged", "window", False, "gqa", False): Entry(
        "always", None, "sm100_prefill_d192_gaps_20261118"
    ),
    ("sdpa_fwd_prefill_sm100", (10, 0), "bf16", (192, 192), "prefill", "paged", "window", False, "gqa", True): Entry(
        "always", None, "sm100_prefill_d192_gaps_20261118"
    ),
    ("sdpa_fwd_prefill_sm100", (10, 3), "bf16", (192, 192), "prefill", "paged", "causal_br", False, "gqa", False): Entry(
        "always", None, "sm100_prefill_d192_gaps_20261118"
    ),
    ("sdpa_fwd_prefill_sm100", (10, 3), "bf16", (192, 192), "prefill", "paged", "causal_br", False, "gqa", True): Entry(
        "always", None, "sm100_prefill_d192_gaps_20261118"
    ),
    ("sdpa_fwd_prefill_sm100", (10, 3), "bf16", (192, 192), "prefill", "paged", "window", False, "gqa", False): Entry(
        "always", None, "sm100_prefill_d192_gaps_20261118"
    ),
    ("sdpa_fwd_prefill_sm100", (10, 3), "bf16", (192, 192), "prefill", "paged", "window", False, "gqa", True): Entry(
        "always", None, "sm100_prefill_d192_gaps_20261118"
    ),
    # study sm100_d128_window_prefill_unpacked_20261118 (B200 1000 W train on cuDNN 9.24.0.43 and 9.30.0.8; holdout at fresh unpacked
    # head pairs scored once: B200 18 changed cells at 0.923, B300 at 0.905, worst 1.067; run-559 gates GB200 12 rows at 0.903, GB300
    # 12 at 0.872): windowed paged d128 prefill the row does not pack whole (`_sm100_unpacked_window_prefill`) leads on the tile only
    # up to 2k keys. Off the tile it keeps the `always` it had under the swa_prefill_20261031 entries
    ("sdpa_fwd_prefill_sm100", (10, 0), "bf16", (128, 128), "prefill", "paged", "window", False, "gqa_unpacked", False): Entry(
        "le", 11.0, "sm100_d128_window_prefill_unpacked_20261118", "kv"
    ),
    ("sdpa_fwd_prefill_sm100", (10, 0), "bf16", (128, 128), "prefill", "paged", "window", False, "gqa_unpacked", True): Entry(
        "always", None, "sm100_d128_window_prefill_unpacked_20261118"
    ),
    ("sdpa_fwd_prefill_sm100", (10, 3), "bf16", (128, 128), "prefill", "paged", "window", False, "gqa_unpacked", False): Entry(
        "le", 11.0, "sm100_d128_window_prefill_unpacked_20261118", "kv"
    ),
    ("sdpa_fwd_prefill_sm100", (10, 3), "bf16", (128, 128), "prefill", "paged", "window", False, "gqa_unpacked", True): Entry(
        "always", None, "sm100_d128_window_prefill_unpacked_20261118"
    ),
    # study sm90_d192x128_verify_20261118 (H100 700 W, cuDNN 9.24.0.43 and 9.30.0.8; 900 train + 648 off-tile train cells, 120 holdout
    # cells at fresh head pairs scored once): mimo d192 x 128 spec-decode verify. Dense full cache from cost 2^28.1 on the tile (holdout
    # 0.312), always off it (0.309); paged always (full cache 0.201 / 0.206, window + sink 0.418 / 0.461). Dense window + sink failed
    # its on-tile holdout (1.189) and is answered by sm90_d192x128_dense_sink_verify_v2_20261118 below
    ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (192, 128), "verify", "dense", "causal_br", False, "gqa", False): Entry(
        "ge", 28.114, "sm90_d192x128_verify_20261118"
    ),
    ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (192, 128), "verify", "dense", "causal_br", False, "gqa", True): Entry(
        "always", None, "sm90_d192x128_verify_20261118"
    ),
    ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (192, 128), "verify", "paged", "causal_br", False, "gqa", False): Entry(
        "always", None, "sm90_d192x128_verify_20261118"
    ),
    ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (192, 128), "verify", "paged", "causal_br", False, "gqa", True): Entry(
        "always", None, "sm90_d192x128_verify_20261118"
    ),
    ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (192, 128), "verify", "paged", "window", True, "gqa", False): Entry(
        "always", None, "sm90_d192x128_verify_20261118"
    ),
    ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (192, 128), "verify", "paged", "window", True, "gqa", True): Entry(
        "always", None, "sm90_d192x128_verify_20261118"
    ),
    # study sm90_d192x128_dense_sink_verify_v2_20261118 (H100 700 W, cuDNN 9.24.0.43 and 9.30.0.8; the first study's dense window + sink
    # cells and its scored holdout as train, plus 774 cells at windows 128-4096, b 1-128, on and off the tile; 48 holdout cells at fresh
    # head pairs and windows scored once per build): mimo dense d192 x 128 verify with a window and a sink leads from 2^4.16 / 2^4.40
    # parallel tiles on / off the tile (holdout 0.360-0.399, worst 1.013 / 0.314-0.347, worst 0.612).
    ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (192, 128), "verify", "dense", "window", True, "gqa", False): Entry(
        "ge", 4.161, "sm90_d192x128_dense_sink_verify_v2_20261118", "tiles"
    ),
    ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (192, 128), "verify", "dense", "window", True, "gqa", True): Entry(
        "ge", 4.404, "sm90_d192x128_dense_sink_verify_v2_20261118", "tiles"
    ),
    # study sm90_d192x128_prefill_20261205_930 (H200 700 W, cuDNN 9.30.0.22 and 9.28.1.4; 426 train cells, 80 holdout cells at fresh head
    # pairs scored once per build): dense d192 x 128 causal prefill on the dedicated D192/V128 body leads from 2^11.5 / 2^11.0 KV tokens
    # (MHA, on / off the tile) and 2^10.5 / 2^10.0 (GQA); holdout 0.93-0.97, worst 1.067. Unmasked prefill keeps the backend: its fit
    # leads every on-tile MHA graph, and the training graph B1 H128 S2048 (Stats on, which these classes do not separate) is slower.
    ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (192, 128), "prefill", "dense", "causal_br", False, "gqa", False): Entry(
        "ge", 10.5, "sm90_d192x128_prefill_20261205_930", "kv"
    ),
    ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (192, 128), "prefill", "dense", "causal_br", False, "gqa", True): Entry(
        "ge", 10.008, "sm90_d192x128_prefill_20261205_930", "kv"
    ),
    ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (192, 128), "prefill", "dense", "causal_br", False, "mha", False): Entry(
        "ge", 11.5, "sm90_d192x128_prefill_20261205_930", "kv"
    ),
    ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (192, 128), "prefill", "dense", "causal_br", False, "mha", True): Entry(
        "ge", 11.002, "sm90_d192x128_prefill_20261205_930", "kv"
    ),
    # study sm90_paged_decode_gaps_20261118 (H100 NVL 400 W, cuDNN 9.30.0.8; 1380 train cells, 100 holdout cells at fresh head pairs
    # and windows scored once): the h200 nightly's new paged generation models. Windowed d128 MTP leads always and verify from 2^9.2
    # query rows (step37 / ripple / laguna; holdout 0.32-0.48); d192 x 192 MTP / verify leads always, full cache or windowed, except
    # windowed MTP under 2^1.5 parallel tiles on the KV tile (step5; holdout 0.12-0.36). d256 single-row decode the row packs only in
    # part (gqa_partial) keeps the backend (qwen36_27b 24/4; holdout 0.380 / 0.426) off the KV tile; its on-tile twin moved to
    # sm90_q1_whole_pack_refit_20261211.
    ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (128, 128), "mtp", "paged", "window", False, "gqa", False): Entry(
        "always", None, "sm90_paged_decode_gaps_20261118"
    ),
    ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (128, 128), "mtp", "paged", "window", False, "gqa", True): Entry(
        "always", None, "sm90_paged_decode_gaps_20261118"
    ),
    ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (128, 128), "verify", "paged", "window", False, "gqa", False): Entry(
        "ge", 9.246, "sm90_paged_decode_gaps_20261118", "rows"
    ),
    ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (192, 192), "mtp", "paged", "causal_br", False, "gqa", False): Entry(
        "always", None, "sm90_paged_decode_gaps_20261118"
    ),
    ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (192, 192), "mtp", "paged", "causal_br", False, "gqa", True): Entry(
        "always", None, "sm90_paged_decode_gaps_20261118"
    ),
    ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (192, 192), "mtp", "paged", "window", False, "gqa", False): Entry(
        "ge", 1.5, "sm90_paged_decode_gaps_20261118", "tiles"
    ),
    ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (192, 192), "mtp", "paged", "window", False, "gqa", True): Entry(
        "always", None, "sm90_paged_decode_gaps_20261118"
    ),
    ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (192, 192), "verify", "paged", "causal_br", False, "gqa", False): Entry(
        "always", None, "sm90_paged_decode_gaps_20261118"
    ),
    ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (192, 192), "verify", "paged", "causal_br", False, "gqa", True): Entry(
        "always", None, "sm90_paged_decode_gaps_20261118"
    ),
    ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (192, 192), "verify", "paged", "window", False, "gqa", False): Entry(
        "always", None, "sm90_paged_decode_gaps_20261118"
    ),
    ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (192, 192), "verify", "paged", "window", False, "gqa", True): Entry(
        "always", None, "sm90_paged_decode_gaps_20261118"
    ),
    ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (256, 256), "q1", "paged", "none", False, "gqa_partial", True): Entry(
        "never", None, "sm90_paged_decode_gaps_20261118"
    ),
    # study sm90_paged_window_mtp_gaps_20261121: paged d128 MTP whose group the decode tile does not divide (gqa_unpacked). Its windowed
    # d128 single-row decode on the KV tile moved to sm90_d128_window_q1_20261228, its windowed d128 verify off the tile to
    # sm90_paged_verify_window_sink_20261228, and its windowed d64 MTP and verify entries to sm90_d64_decode_pack_split_20261201.
    ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (128, 128), "mtp", "paged", "causal_br", False, "gqa_unpacked", False): Entry(
        "le", 4.0, "sm90_paged_window_mtp_gaps_20261121", "tiles", ("ge", 9.0, "kv")
    ),
    ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (128, 128), "mtp", "paged", "causal_br", False, "gqa_unpacked", True): Entry(
        "le", 4.0, "sm90_paged_window_mtp_gaps_20261121", "tiles"
    ),
    # study sm90_paged_window_q1_v2_20261121: windowed paged d192 x 192 single-row decode, keyed by the row's pack group
    # (`_sm90_partial_pack`): a power-of-two group keys gqa; its gqa_partial entries moved to sm90_q1_whole_pack_refit_20261211.
    ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (192, 192), "q1", "paged", "window", False, "gqa", False): Entry(
        "always", None, "sm90_paged_window_q1_v2_20261121"
    ),
    ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (192, 192), "q1", "paged", "window", False, "gqa", True): Entry(
        "always", None, "sm90_paged_window_q1_v2_20261121"
    ),
    # study sm90_q1_whole_pack_refit_20261211 (H200 700 W; fit on cuDNN 9.24.0.43, 2376 train cells, also held on 9.30.0.21; holdout 140
    # cells at fresh head pairs scored once on H200 9.24 / 9.30 and H100 NVL 9.30): single-row decode whose even non-dividing group the
    # row now packs whole (gqa_partial), and windowed d128 off the KV tile. Holdout changed cells ran 0.38-0.87 of the default.
    ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (128, 128), "q1", "paged", "window", False, "gqa", True): Entry(
        "le", 7.5, "sm90_q1_whole_pack_refit_20261211", "tiles"
    ),
    ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (192, 192), "q1", "paged", "window", False, "gqa_partial", False): Entry(
        "always", None, "sm90_q1_whole_pack_refit_20261211"
    ),
    ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (192, 192), "q1", "paged", "window", False, "gqa_partial", True): Entry(
        "always", None, "sm90_q1_whole_pack_refit_20261211"
    ),
    ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (256, 256), "q1", "dense", "none", False, "gqa_partial", False): Entry(
        "ge", 24.169, "sm90_q1_whole_pack_refit_20261211"
    ),
    ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (256, 256), "q1", "dense", "none", False, "gqa_partial", True): Entry(
        "ge", 21.505, "sm90_q1_whole_pack_refit_20261211"
    ),
    ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (256, 256), "q1", "paged", "none", False, "gqa_partial", False): Entry(
        "ge", 24.169, "sm90_q1_whole_pack_refit_20261211"
    ),
    # Windowed paged d64 MTP keeps the verdict of its earlier studies (always). The packed plans key whole power-of-two packs gqa where
    # the unpacked ones keyed gqa_unpacked; sm90_d64_decode_pack_split_20261201 fitted no entry for these classes that passed both its
    # holdouts.
    ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (64, 64), "mtp", "paged", "window", True, "gqa_unpacked", False): Entry(
        "always", None, "sm90_d64_sink_mtp_20261118"
    ),
    ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (64, 64), "mtp", "paged", "window", True, "gqa_unpacked", True): Entry(
        "always", None, "sm90_d64_sink_mtp_20261118"
    ),
    ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (64, 64), "mtp", "paged", "window", False, "gqa_unpacked", False): Entry(
        "always", None, "sm90_paged_window_mtp_gaps_20261121"
    ),
    ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (64, 64), "mtp", "paged", "window", False, "gqa_unpacked", True): Entry(
        "always", None, "sm90_paged_window_mtp_gaps_20261121"
    ),
    ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (64, 64), "mtp", "paged", "window", False, "gqa", False): Entry(
        "always", None, "sm90_paged_window_mtp_gaps_20261121"
    ),
    ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (64, 64), "mtp", "paged", "window", False, "gqa", True): Entry(
        "always", None, "sm90_paged_window_mtp_gaps_20261121"
    ),
    ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (64, 64), "mtp", "paged", "window", True, "gqa", False): Entry("always", None, "sm90_d64_sink_mtp_20261118"),
    ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (64, 64), "mtp", "paged", "window", True, "gqa", True): Entry("always", None, "sm90_d64_sink_mtp_20261118"),
    # study sm90_d64_decode_pack_split_20261201: SM90 d64 GQA decode and MTP on the packed / split plans of the three-WG body, paged
    # (S_q > 1) or with a sink, classes with >= 8 train cells over both sides of the KV tile that passed the study's second holdout.
    # Replaces the d64 entries of
    # sm90_d64_sink_mtp_20261118, sm90_d64_sink_mtp_longkv_20261128 and sm90_paged_window_mtp_gaps_20261121.
    ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (64, 64), "mtp", "dense", "window", True, "gqa", False): Entry(
        "always", None, "sm90_d64_decode_pack_split_20261201"
    ),
    ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (64, 64), "mtp", "dense", "window", True, "gqa", True): Entry(
        "always", None, "sm90_d64_decode_pack_split_20261201"
    ),
    ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (64, 64), "mtp", "paged", "causal_br", False, "gqa", False): Entry(
        "ge", 18.506, "sm90_d64_decode_pack_split_20261201"
    ),
    ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (64, 64), "mtp", "paged", "causal_br", False, "gqa", True): Entry(
        "always", None, "sm90_d64_decode_pack_split_20261201"
    ),
    ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (64, 64), "mtp", "paged", "causal_br", True, "gqa", False): Entry(
        "always", None, "sm90_d64_decode_pack_split_20261201"
    ),
    ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (64, 64), "mtp", "paged", "causal_br", True, "gqa", True): Entry(
        "always", None, "sm90_d64_decode_pack_split_20261201"
    ),
    ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (64, 64), "mtp", "paged", "causal_br", True, "gqa_unpacked", False): Entry(
        "ge", 8.5, "sm90_d64_decode_pack_split_20261201", "kv"
    ),
    ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (64, 64), "mtp", "paged", "causal_br", True, "gqa_unpacked", True): Entry(
        "always", None, "sm90_d64_decode_pack_split_20261201"
    ),
    ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (64, 64), "verify", "dense", "window", True, "gqa", False): Entry(
        "always", None, "sm90_d64_decode_pack_split_20261201"
    ),
    ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (64, 64), "verify", "dense", "window", True, "gqa", True): Entry(
        "always", None, "sm90_d64_decode_pack_split_20261201"
    ),
    ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (64, 64), "verify", "paged", "causal_br", False, "gqa", False): Entry(
        "always", None, "sm90_d64_decode_pack_split_20261201"
    ),
    ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (64, 64), "verify", "paged", "causal_br", False, "gqa", True): Entry(
        "ge", 8.362, "sm90_d64_decode_pack_split_20261201", "kv"
    ),
    ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (64, 64), "verify", "paged", "causal_br", True, "gqa", False): Entry(
        "always", None, "sm90_d64_decode_pack_split_20261201"
    ),
    ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (64, 64), "verify", "paged", "causal_br", True, "gqa", True): Entry(
        "ge", 9.222, "sm90_d64_decode_pack_split_20261201", "kv"
    ),
    ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (64, 64), "verify", "paged", "window", False, "gqa", False): Entry(
        "always", None, "sm90_d64_decode_pack_split_20261201"
    ),
    ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (64, 64), "verify", "paged", "window", False, "gqa", True): Entry(
        "always", None, "sm90_d64_decode_pack_split_20261201"
    ),
    # study sm90_d512_paged_prefill_20261228 (H200, cuDNN 9.24.0.43 + 9.30.0.32 pooled fit, 9.29.0.40 scored; paged d512 context
    # prefill, GQA and MLA head pairs; 100 train cells, a 48-cell holdout at fresh head pairs scored once per backend). FROST runs
    # 0.19-0.23 of the backend on the holdout with no loser on any backend.
    ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (512, 512), "prefill", "paged", "causal_br", False, "gqa", False): Entry(
        "always", None, "sm90_d512_paged_prefill_20261228"
    ),
    ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (512, 512), "prefill", "paged", "causal_br", False, "gqa", True): Entry(
        "always", None, "sm90_d512_paged_prefill_20261228"
    ),
    # study sm90_d64_sink_mtp_20261228 (H200, cuDNN 9.24.0.43 + 9.30.0.32 pooled fit, 9.29.0.40 scored; dense d64 GQA MTP with a
    # sink, s_q 2-4, keys up to 131k; 320 train cells, a 96-cell holdout at fresh head pairs scored once per backend). FROST runs
    # 0.11-0.16 of the backend on the holdout with no loser on any backend.
    ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (64, 64), "mtp", "dense", "causal_br", True, "gqa", False): Entry("always", None, "sm90_d64_sink_mtp_20261228"),
    ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (64, 64), "mtp", "dense", "causal_br", True, "gqa", True): Entry("always", None, "sm90_d64_sink_mtp_20261228"),
    # study sm90_paged_verify_window_sink_20261228 (H200, cuDNN 9.24.0.43 + 9.30.0.32 pooled fit, 9.29.0.40 scored; paged padded-Q
    # spec-decode verify, page 16: d128 windowed and d64 windowed with a sink, 240 / 160 train cells, 32-cell holdouts at fresh head
    # pairs scored once per backend). FROST's split verify plans lead: holdout changed cells at 0.20-0.34 of the default. The d64 causal
    # sink twin had no feasible rule and keeps its entries. The d128 on-tile twin keeps its rows entry: on 9.24 a recorded b 1, 16/2,
    # 8-row, window-128 cell runs FROST 1.24x the backend (ABBA re-time), within noise of the 1.25 cell bound.
    ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (64, 64), "verify", "paged", "window", True, "gqa", False): Entry(
        "always", None, "sm90_paged_verify_window_sink_20261228"
    ),
    ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (64, 64), "verify", "paged", "window", True, "gqa", True): Entry(
        "always", None, "sm90_paged_verify_window_sink_20261228"
    ),
    ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (128, 128), "verify", "paged", "window", False, "gqa", True): Entry(
        "always", None, "sm90_paged_verify_window_sink_20261228"
    ),
    # study sm90_d128_window_q1_20261228 (H200, cuDNN 9.24.0.43 + 9.30.0.32 pooled fit, 9.29.0.40 scored; paged windowed d128 single-row
    # decode, page 16, windows 128-4096; 240 train cells, a 48-cell holdout at fresh head pairs including groups 3 / 5 / 6 / 7, scored
    # once per backend): on the KV tile FROST leads up to 2^9 keys per window (holdout 0.79-0.81 of the default, worst 1.31). Off the
    # tile had no feasible rule; sm90_q1_whole_pack_refit_20261211 keeps it.
    ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (128, 128), "q1", "paged", "window", False, "gqa", False): Entry(
        "le", 8.993, "sm90_d128_window_q1_20261228", "kvw"
    ),
    # study sm90_d64_window_decode_20261201 (H200 700 W, cuDNN 9.24.0.43; 224 train cells stratified over the launch, holdout at a fresh
    # seed scored once): windowed paged d64 single-row decode without a sink, whole GQA packs. On the KV tile FROST leads past a 2^14
    # key cache; off it, up to 2^7.5 packed tiles.
    ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (64, 64), "q1", "paged", "window", False, "gqa", False): Entry(
        "ge", 14.138, "sm90_d64_window_decode_20261201", "kv"
    ),
    ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (64, 64), "q1", "paged", "window", False, "gqa", True): Entry(
        "le", 7.5, "sm90_d64_window_decode_20261201", "tiles"
    ),
    # study sm90_paged_unmeasured_20261228 (H100 NVL; train and holdout each on cuDNN 9.30.0.32, 9.29.0.40 and 9.24.0.43, holdout at fresh
    # head pairs scored once per backend): padded-Q paged decode, MTP and short prefill that _place_sm90_f16 trailed as unmeasured. Holdout:
    # 240 changed cells at 0.48-0.65, worst 1.08. f16 holdout (9.30, 9.29) passed all but d192 x 128 MTP MHA, which keys bf16 only
    # (sm90_paged_unmeasured_bf16_20261228, outside the f16 transfer). d64 / d192 x 128 single-row GQA and d128 single-row MHA keep the
    # backend.
    ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (128, 128), "mtp", "paged", "causal_br", False, "mha", False): Entry(
        "always", None, "sm90_paged_unmeasured_20261228"
    ),
    ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (128, 128), "mtp", "paged", "causal_br", False, "mha", True): Entry(
        "always", None, "sm90_paged_unmeasured_20261228"
    ),
    ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (128, 128), "prefill", "paged", "causal_br", False, "mha", False): Entry(
        "always", None, "sm90_paged_unmeasured_20261228"
    ),
    ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (128, 128), "prefill", "paged", "causal_br", False, "mha", True): Entry(
        "always", None, "sm90_paged_unmeasured_20261228"
    ),
    ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (192, 128), "mtp", "paged", "causal_br", False, "gqa", False): Entry(
        "always", None, "sm90_paged_unmeasured_20261228"
    ),
    ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (192, 128), "mtp", "paged", "causal_br", False, "gqa", True): Entry(
        "always", None, "sm90_paged_unmeasured_20261228"
    ),
    ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (192, 128), "mtp", "paged", "causal_br", False, "gqa_unpacked", False): Entry(
        "always", None, "sm90_paged_unmeasured_20261228"
    ),
    ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (192, 128), "mtp", "paged", "causal_br", False, "gqa_unpacked", True): Entry(
        "always", None, "sm90_paged_unmeasured_20261228"
    ),
    ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (192, 128), "mtp", "paged", "causal_br", False, "mha", False): Entry(
        "always", None, "sm90_paged_unmeasured_bf16_20261228"
    ),
    ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (192, 128), "mtp", "paged", "causal_br", False, "mha", True): Entry(
        "always", None, "sm90_paged_unmeasured_bf16_20261228"
    ),
    ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (192, 128), "prefill", "paged", "causal_br", False, "mha", False): Entry(
        "always", None, "sm90_paged_unmeasured_20261228"
    ),
    ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (192, 128), "prefill", "paged", "causal_br", False, "mha", True): Entry(
        "always", None, "sm90_paged_unmeasured_20261228"
    ),
    ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (192, 128), "q1", "paged", "none", False, "mha", True): Entry(
        "ge", 16.508, "sm90_paged_unmeasured_20261228", "kv"
    ),
    ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (192, 192), "mtp", "paged", "causal_br", False, "mha", False): Entry(
        "always", None, "sm90_paged_unmeasured_20261228"
    ),
    ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (192, 192), "mtp", "paged", "causal_br", False, "mha", True): Entry(
        "always", None, "sm90_paged_unmeasured_20261228"
    ),
    ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (192, 192), "prefill", "paged", "causal_br", False, "mha", False): Entry(
        "always", None, "sm90_paged_unmeasured_20261228"
    ),
    ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (192, 192), "prefill", "paged", "causal_br", False, "mha", True): Entry(
        "always", None, "sm90_paged_unmeasured_20261228"
    ),
    ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (192, 192), "q1", "paged", "none", False, "gqa", False): Entry("ge", 24.514, "sm90_paged_unmeasured_20261228"),
    ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (192, 192), "q1", "paged", "none", False, "gqa", True): Entry("always", None, "sm90_paged_unmeasured_20261228"),
    ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (192, 192), "q1", "paged", "none", False, "mha", False): Entry("always", None, "sm90_paged_unmeasured_20261228"),
    ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (192, 192), "q1", "paged", "none", False, "mha", True): Entry("ge", 25.685, "sm90_paged_unmeasured_20261228"),
    ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (256, 256), "mtp", "paged", "causal_br", False, "mha", False): Entry(
        "always", None, "sm90_paged_unmeasured_20261228"
    ),
    ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (256, 256), "mtp", "paged", "causal_br", False, "mha", True): Entry(
        "always", None, "sm90_paged_unmeasured_20261228"
    ),
    ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (256, 256), "prefill", "paged", "causal_br", False, "mha", False): Entry(
        "always", None, "sm90_paged_unmeasured_20261228"
    ),
    ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (256, 256), "prefill", "paged", "causal_br", False, "mha", True): Entry(
        "always", None, "sm90_paged_unmeasured_20261228"
    ),
    ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (256, 256), "q1", "paged", "none", False, "mha", False): Entry("always", None, "sm90_paged_unmeasured_20261228"),
    ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (256, 256), "q1", "paged", "none", False, "mha", True): Entry("ge", 25.851, "sm90_paged_unmeasured_20261228"),
    ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (64, 64), "mtp", "paged", "causal_br", False, "mha", False): Entry(
        "always", None, "sm90_paged_unmeasured_20261228"
    ),
    ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (64, 64), "mtp", "paged", "causal_br", False, "mha", True): Entry(
        "always", None, "sm90_paged_unmeasured_20261228"
    ),
    ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (64, 64), "prefill", "paged", "causal_br", False, "mha", False): Entry(
        "always", None, "sm90_paged_unmeasured_20261228"
    ),
    ("sdpa_fwd_prefill_sm90", (9, 0), "bf16", (64, 64), "prefill", "paged", "causal_br", False, "mha", True): Entry(
        "always", None, "sm90_paged_unmeasured_20261228"
    ),
    # study sm100_d192x128_paged_924_20261123 (B200 1000 W / B300 1100 W, cuDNN 9.24.0.43 only; sm100_d192x128_paged_v2_20261118's 9.24
    # cells plus a lower-edge supplement as train, holdout at fresh head pairs scored once): mimo full paged d192 x 128 context leads
    # from S_q 256, on and off the tile; on 9.24 the backend runs eng8 on this class. Graphs below S_q 256 key `gqa_short`
    ("sdpa_fwd_prefill_sm100", (10, 0), "bf16", (192, 128), "prefill", "paged", "causal_br", False, "gqa", False): Entry(
        "always", None, "sm100_d192x128_paged_924_20261123"
    ),
    ("sdpa_fwd_prefill_sm100", (10, 0), "bf16", (192, 128), "prefill", "paged", "causal_br", False, "gqa", True): Entry(
        "always", None, "sm100_d192x128_paged_924_20261123"
    ),
    ("sdpa_fwd_prefill_sm100", (10, 3), "bf16", (192, 128), "prefill", "paged", "causal_br", False, "gqa", False): Entry(
        "always", None, "sm100_d192x128_paged_924_20261123"
    ),
    ("sdpa_fwd_prefill_sm100", (10, 3), "bf16", (192, 128), "prefill", "paged", "causal_br", False, "gqa", True): Entry(
        "always", None, "sm100_d192x128_paged_924_20261123"
    ),
    # study sm100_d192x128_swa_sink_pack_20261118 (B200 1000 W train on cuDNN 9.24.0.43 and 9.30.0.8, B200 + B300 holdout at fresh head
    # pairs scored once; run-559 gates GB200 11 rows at 0.690, GB300 11 at 0.591): mimo swa dense d192 x 128 with a window and a sink,
    # keyed by whether the row packs the GQA group whole (`_sm100_unpacked_window_prefill`). On the tile both lead past a tiles floor
    # (the b 1 2048-square 16-head rows stay below it); off the tile both lead.
    # study sm100_d192x128_swa_sink_v2_20261121 re-fit the packed side on the tile, keyed apart from 2^16 keys
    # (`_sm100_long_cache_window_d192`): over a long cache FROST leads from a smaller grid, which one tiles floor cannot place
    ("sdpa_fwd_prefill_sm100", (10, 0), "bf16", (192, 128), "prefill", "dense", "window", True, "gqa", False): Entry(
        "ge", 9.085, "sm100_d192x128_swa_sink_v2_20261121", "tiles"
    ),
    ("sdpa_fwd_prefill_sm100", (10, 0), "bf16", (192, 128), "prefill", "dense", "window", True, "gqa_long_cache", False): Entry(
        "ge", 33.618, "sm100_d192x128_swa_sink_v2_20261121"
    ),
    ("sdpa_fwd_prefill_sm100", (10, 0), "bf16", (192, 128), "prefill", "dense", "window", True, "gqa", True): Entry(
        "always", None, "sm100_d192x128_swa_sink_pack_20261118"
    ),
    ("sdpa_fwd_prefill_sm100", (10, 0), "bf16", (192, 128), "prefill", "dense", "window", True, "gqa_unpacked", False): Entry(
        "ge", 12.953, "sm100_d192x128_swa_sink_pack_20261118", "tiles"
    ),
    ("sdpa_fwd_prefill_sm100", (10, 0), "bf16", (192, 128), "prefill", "dense", "window", True, "gqa_unpacked", True): Entry(
        "always", None, "sm100_d192x128_swa_sink_pack_20261118"
    ),
    ("sdpa_fwd_prefill_sm100", (10, 3), "bf16", (192, 128), "prefill", "dense", "window", True, "gqa", False): Entry(
        "ge", 9.085, "sm100_d192x128_swa_sink_v2_20261121", "tiles"
    ),
    ("sdpa_fwd_prefill_sm100", (10, 3), "bf16", (192, 128), "prefill", "dense", "window", True, "gqa_long_cache", False): Entry(
        "ge", 33.618, "sm100_d192x128_swa_sink_v2_20261121"
    ),
    ("sdpa_fwd_prefill_sm100", (10, 3), "bf16", (192, 128), "prefill", "dense", "window", True, "gqa", True): Entry(
        "always", None, "sm100_d192x128_swa_sink_pack_20261118"
    ),
    ("sdpa_fwd_prefill_sm100", (10, 3), "bf16", (192, 128), "prefill", "dense", "window", True, "gqa_unpacked", False): Entry(
        "ge", 12.953, "sm100_d192x128_swa_sink_pack_20261118", "tiles"
    ),
    ("sdpa_fwd_prefill_sm100", (10, 3), "bf16", (192, 128), "prefill", "dense", "window", True, "gqa_unpacked", True): Entry(
        "always", None, "sm100_d192x128_swa_sink_pack_20261118"
    ),
    # study sm103_d256_bwd_v2_20261031, THD half (B300 SXM6 1100 W, cuDNN 9.28.0.38; 129 train cases: S 128-32k, b 1-128, GQA 16/2 /
    # 32/4 / 32/1 / 64/2 and MHA 16/16; 24 off-lattice holdout cases). Its dense classes lost on small-work holdout cases there, and
    # their refit (study sm103_d256_bwd_v3_20261031) lost again on its own holdout; the dense causal entries below are a later study's.
    ("sdpa_bwd_sm100_d256", (10, 3), "bf16", (256, 256), "prefill", "thd", "causal_br", False, "gqa", False): Entry(
        "always", None, "sm103_d256_bwd_v2_20261031"
    ),
    ("sdpa_bwd_sm100_d256", (10, 3), "bf16", (256, 256), "prefill", "thd", "causal_br", False, "mha", False): Entry("ge", 28.0, "sm103_d256_bwd_v2_20261031"),
    ("sdpa_bwd_sm100_d256", (10, 3), "bf16", (256, 256), "prefill", "thd", "none", False, "gqa", False): Entry("ge", 28.5, "sm103_d256_bwd_v2_20261031"),
    ("sdpa_bwd_sm100_d256", (10, 3), "bf16", (256, 256), "prefill", "thd", "none", False, "mha", False): Entry("ge", 28.5, "sm103_d256_bwd_v2_20261031"),
    ("sdpa_bwd_sm100_d256", (10, 3), "bf16", (256, 256), "prefill", "thd_ragged", "causal_br", False, "gqa", False): Entry(
        "always", None, "sm103_d256_bwd_v2_20261031"
    ),
    ("sdpa_bwd_sm100_d256", (10, 3), "bf16", (256, 256), "prefill", "thd_ragged", "causal_br", False, "mha", False): Entry(
        "ge", 28.5, "sm103_d256_bwd_v2_20261031"
    ),
    ("sdpa_bwd_sm100_d256", (10, 3), "bf16", (256, 256), "prefill", "thd_ragged", "none", False, "gqa", False): Entry(
        "always", None, "sm103_d256_bwd_v2_20261031"
    ),
    ("sdpa_bwd_sm100_d256", (10, 3), "bf16", (256, 256), "prefill", "thd_ragged", "none", False, "mha", False): Entry("ge", 28.5, "sm103_d256_bwd_v2_20261031"),
    # study sm103_d256_bwd_thd_offtile_20261031, the off-tile twins of the classes above (B300 SXM6 1100 W, cuDNN 9.28.0.38;
    # 80 train cases: S 200-30000 off the 128-key tile, b 1-164, GQA 16/2 / 8/1 and MHA 16/16 / 6/6; 24 off-lattice holdout cases)
    ("sdpa_bwd_sm100_d256", (10, 3), "bf16", (256, 256), "prefill", "thd", "causal_br", False, "gqa", True): Entry(
        "always", None, "sm103_d256_bwd_thd_offtile_20261031"
    ),
    ("sdpa_bwd_sm100_d256", (10, 3), "bf16", (256, 256), "prefill", "thd", "causal_br", False, "mha", True): Entry(
        "always", None, "sm103_d256_bwd_thd_offtile_20261031"
    ),
    ("sdpa_bwd_sm100_d256", (10, 3), "bf16", (256, 256), "prefill", "thd", "none", False, "gqa", True): Entry(
        "always", None, "sm103_d256_bwd_thd_offtile_20261031"
    ),
    ("sdpa_bwd_sm100_d256", (10, 3), "bf16", (256, 256), "prefill", "thd", "none", False, "mha", True): Entry(
        "ge", 30.374, "sm103_d256_bwd_thd_offtile_20261031"
    ),
    ("sdpa_bwd_sm100_d256", (10, 3), "bf16", (256, 256), "prefill", "thd_ragged", "causal_br", False, "gqa", True): Entry(
        "always", None, "sm103_d256_bwd_thd_offtile_20261031"
    ),
    ("sdpa_bwd_sm100_d256", (10, 3), "bf16", (256, 256), "prefill", "thd_ragged", "causal_br", False, "mha", True): Entry(
        "always", None, "sm103_d256_bwd_thd_offtile_20261031"
    ),
    ("sdpa_bwd_sm100_d256", (10, 3), "bf16", (256, 256), "prefill", "thd_ragged", "none", False, "gqa", True): Entry(
        "always", None, "sm103_d256_bwd_thd_offtile_20261031"
    ),
    ("sdpa_bwd_sm100_d256", (10, 3), "bf16", (256, 256), "prefill", "thd_ragged", "none", False, "mha", True): Entry(
        "ge", 30.374, "sm103_d256_bwd_thd_offtile_20261031"
    ),
    # study sm100_d256_bwd_dense_20261122: dense d256 backward on cc 10.0 and cc 10.3, deterministic graphs as classes of their own.
    # Small work, short queries and short key ranges keep the backend. On cc 10.0 the non-deterministic entries answer before
    # bwd.heuristics._d256_leads' box. Classes without an entry lost on short-query holdout cells (mask-free on cc 10.3, and
    # deterministic mask-free on cc 10.0) or had no holdout cell the rule changed (non-deterministic causal GQA on cc 10.0).
    ("sdpa_bwd_sm100_d256", (10, 0), "bf16", (256, 256), "prefill", "dense", "causal_br", False, "mha", False): Entry(
        "ge", 26.5, "sm100_d256_bwd_dense_20261122", "cost", ("ge", 8.0, "kv")
    ),
    ("sdpa_bwd_sm100_d256", (10, 0), "bf16", (256, 256), "prefill", "dense", "causal_br", False, "mha", True): Entry(
        "ge", 7.006, "sm100_d256_bwd_dense_20261122", "q"
    ),
    ("sdpa_bwd_sm100_d256", (10, 0), "bf16", (256, 256), "prefill", "dense", "none", False, "gqa", False): Entry(
        "always", None, "sm100_d256_bwd_dense_20261122"
    ),
    ("sdpa_bwd_sm100_d256", (10, 0), "bf16", (256, 256), "prefill", "dense", "none", False, "gqa", True): Entry("ge", 31.002, "sm100_d256_bwd_dense_20261122"),
    ("sdpa_bwd_sm100_d256", (10, 0), "bf16", (256, 256), "prefill", "dense", "none", False, "mha", False): Entry(
        "ge", 7.5, "sm100_d256_bwd_dense_20261122", "kv"
    ),
    ("sdpa_bwd_sm100_d256", (10, 0), "bf16", (256, 256), "prefill", "dense", "none", False, "mha", True): Entry(
        "ge", 9.501, "sm100_d256_bwd_dense_20261122", "q"
    ),
    ("sdpa_bwd_sm100_d256", (10, 0), "bf16", (256, 256), "prefill_det", "dense", "causal_br", False, "gqa", False): Entry(
        "ge", 26.292, "sm100_d256_bwd_dense_20261122"
    ),
    ("sdpa_bwd_sm100_d256", (10, 0), "bf16", (256, 256), "prefill_det", "dense", "causal_br", False, "gqa", True): Entry(
        "ge", 8.003, "sm100_d256_bwd_dense_20261122", "q"
    ),
    ("sdpa_bwd_sm100_d256", (10, 0), "bf16", (256, 256), "prefill_det", "dense", "causal_br", False, "mha", False): Entry(
        "ge", 26.5, "sm100_d256_bwd_dense_20261122", "cost", ("ge", 8.0, "kv")
    ),
    ("sdpa_bwd_sm100_d256", (10, 0), "bf16", (256, 256), "prefill_det", "dense", "causal_br", False, "mha", True): Entry(
        "ge", 9.001, "sm100_d256_bwd_dense_20261122", "q"
    ),
    ("sdpa_bwd_sm100_d256", (10, 3), "bf16", (256, 256), "prefill", "dense", "causal_br", False, "gqa", False): Entry(
        "ge", 26.292, "sm100_d256_bwd_dense_20261122"
    ),
    ("sdpa_bwd_sm100_d256", (10, 3), "bf16", (256, 256), "prefill", "dense", "causal_br", False, "gqa", True): Entry(
        "ge", 8.003, "sm100_d256_bwd_dense_20261122", "q"
    ),
    ("sdpa_bwd_sm100_d256", (10, 3), "bf16", (256, 256), "prefill", "dense", "causal_br", False, "mha", False): Entry(
        "ge", 26.5, "sm100_d256_bwd_dense_20261122", "cost", ("ge", 8.0, "kv")
    ),
    ("sdpa_bwd_sm100_d256", (10, 3), "bf16", (256, 256), "prefill", "dense", "causal_br", False, "mha", True): Entry(
        "ge", 9.001, "sm100_d256_bwd_dense_20261122", "q"
    ),
    ("sdpa_bwd_sm100_d256", (10, 3), "bf16", (256, 256), "prefill_det", "dense", "causal_br", False, "gqa", False): Entry(
        "ge", 26.292, "sm100_d256_bwd_dense_20261122"
    ),
    ("sdpa_bwd_sm100_d256", (10, 3), "bf16", (256, 256), "prefill_det", "dense", "causal_br", False, "gqa", True): Entry(
        "ge", 8.003, "sm100_d256_bwd_dense_20261122", "q"
    ),
    ("sdpa_bwd_sm100_d256", (10, 3), "bf16", (256, 256), "prefill_det", "dense", "causal_br", False, "mha", False): Entry(
        "ge", 26.5, "sm100_d256_bwd_dense_20261122", "cost", ("ge", 8.0, "kv")
    ),
    ("sdpa_bwd_sm100_d256", (10, 3), "bf16", (256, 256), "prefill_det", "dense", "causal_br", False, "mha", True): Entry(
        "ge", 9.001, "sm100_d256_bwd_dense_20261122", "q"
    ),
    # study sm103_d128_fwd_chunk_20261031, GQA half (B300 SXM6 1100 W, cuDNN 9.28.0.38; dense K/V, bottom-right causal chunks
    # s_q < s_kv: 84 train cases, s_q 128-2048 over S_kv 2048-32768 on the 128-key tile and 3000 / 10000 off it, b 1 / 4, GQA 32/8 /
    # 16/2 / 64/8; 12 off-lattice holdout cases). FROST ran 0.076-0.994 of the backend's time on every one, so past
    # fwd/placement's CHUNKED_MAX_Q_TILES / CHUNKED_MIN_KV_TOKENS bounds (B200) as well. Its MHA classes have no entry: on the
    # tile MHA 16/16 lost a holdout case (1.78x at b 3, s_q 768, S_kv 16384).
    ("sdpa_fwd_prefill_sm100", (10, 3), "bf16", (128, 128), "prefill", "dense", "causal_br", False, "gqa", False): Entry(
        "always", None, "sm103_d128_fwd_chunk_20261031"
    ),
    ("sdpa_fwd_prefill_sm100", (10, 3), "bf16", (128, 128), "prefill", "dense", "causal_br", False, "gqa", True): Entry(
        "always", None, "sm103_d128_fwd_chunk_20261031"
    ),
    # study sm103_d128_fwd_dense_20261031, causal GQA half (B300 SXM6 1100 W, cuDNN 9.28.0.38; dense BSHD squares, 39 train
    # cases: S 512-16384 on the 128-key tile and 700-12000 off it, b 1-64, GQA 32/8 / 16/2 / 64/4; 8 off-lattice holdout cases).
    # Its mask-free classes lost on short-S large-batch holdout cases (S 768: 1.34x GQA 48/6, 1.24x MHA 20/20) and its MHA
    # classes are thin and non-uniform: no entry, so those graphs keep fwd/placement's hand rules.
    ("sdpa_fwd_prefill_sm100", (10, 3), "bf16", (128, 128), "prefill", "dense", "causal_tl", False, "gqa", False): Entry(
        "always", None, "sm103_d128_fwd_dense_20261031"
    ),
    ("sdpa_fwd_prefill_sm100", (10, 3), "bf16", (128, 128), "prefill", "dense", "causal_tl", False, "gqa", True): Entry(
        "always", None, "sm103_d128_fwd_dense_20261031"
    ),
    # study sm103_dense_prefill_bf16_20261107 (B300 SXM6 1100 W, cuDNN 9.27.0; dense BSHD prefill-phase graphs, s_q >= 5, no sink: d64 / d128 / d192 x no mask /
    # causal / causal + left window x MHA / GQA x S_kv on and off the 128-key tile, less the classes already keyed on cc 10.3; 360 train + 120 off-lattice holdout
    # cases). Only the classes gen.py --margin 0.15 fits as always on and off the tile: at 12 train cases per class thresholds did not hold under
    # cross-validation, so the rest keep the hand rules. The f16 twin is not keyed: its fresh B300 holdout (2026-11-08) had three short graphs
    # beyond noise, so f16 keeps the hand rules.
    # Withdraw both d192 window GQA classes after the 2026-11-09 retime confirmed the q19/kv45248 holdout regression
    # (PR #2346). The other 12 generated entries are unchanged; withdrawn classes retain the prior default route.
    ("sdpa_fwd_prefill_sm100", (10, 3), "bf16", (192, 192), "prefill", "dense", "causal_br", False, "gqa", False): Entry(
        "always", None, "sm103_dense_prefill_bf16_20261107"
    ),
    ("sdpa_fwd_prefill_sm100", (10, 3), "bf16", (192, 192), "prefill", "dense", "causal_br", False, "gqa", True): Entry(
        "always", None, "sm103_dense_prefill_bf16_20261107"
    ),
    ("sdpa_fwd_prefill_sm100", (10, 3), "bf16", (192, 192), "prefill", "dense", "causal_br", False, "mha", False): Entry(
        "always", None, "sm103_dense_prefill_bf16_20261107"
    ),
    ("sdpa_fwd_prefill_sm100", (10, 3), "bf16", (192, 192), "prefill", "dense", "causal_br", False, "mha", True): Entry(
        "always", None, "sm103_dense_prefill_bf16_20261107"
    ),
    ("sdpa_fwd_prefill_sm100", (10, 3), "bf16", (192, 192), "prefill", "dense", "none", False, "gqa", False): Entry(
        "always", None, "sm103_dense_prefill_bf16_20261107"
    ),
    ("sdpa_fwd_prefill_sm100", (10, 3), "bf16", (192, 192), "prefill", "dense", "none", False, "gqa", True): Entry(
        "always", None, "sm103_dense_prefill_bf16_20261107"
    ),
    ("sdpa_fwd_prefill_sm100", (10, 3), "bf16", (192, 192), "prefill", "dense", "none", False, "mha", False): Entry(
        "always", None, "sm103_dense_prefill_bf16_20261107"
    ),
    ("sdpa_fwd_prefill_sm100", (10, 3), "bf16", (192, 192), "prefill", "dense", "none", False, "mha", True): Entry(
        "always", None, "sm103_dense_prefill_bf16_20261107"
    ),
    ("sdpa_fwd_prefill_sm100", (10, 3), "bf16", (192, 192), "prefill", "dense", "window", False, "mha", False): Entry(
        "always", None, "sm103_dense_prefill_bf16_20261107"
    ),
    ("sdpa_fwd_prefill_sm100", (10, 3), "bf16", (192, 192), "prefill", "dense", "window", False, "mha", True): Entry(
        "always", None, "sm103_dense_prefill_bf16_20261107"
    ),
    ("sdpa_fwd_prefill_sm100", (10, 3), "bf16", (64, 64), "prefill", "dense", "window", False, "mha", False): Entry(
        "always", None, "sm103_dense_prefill_bf16_20261107"
    ),
    ("sdpa_fwd_prefill_sm100", (10, 3), "bf16", (64, 64), "prefill", "dense", "window", False, "mha", True): Entry(
        "always", None, "sm103_dense_prefill_bf16_20261107"
    ),
    # study sm121_bwd_bf16_20261107 (GB10, cuDNN 9.27.0.42; dense BSHD squares, 288 train cases: d64 / d128, no mask / causal / causal + left window,
    # MHA / GQA, S on and off the 128-key tile, 128-16k; 96 off-lattice holdout cases: FROST / backend geomean 0.75, 0.47-0.98).
    ("sdpa_bwd_sm120", (12, 1), "bf16", (128, 128), "prefill", "dense", "causal_br", False, "gqa", False): Entry("always", None, "sm121_bwd_bf16_20261107"),
    ("sdpa_bwd_sm120", (12, 1), "bf16", (128, 128), "prefill", "dense", "causal_br", False, "gqa", True): Entry("always", None, "sm121_bwd_bf16_20261107"),
    ("sdpa_bwd_sm120", (12, 1), "bf16", (128, 128), "prefill", "dense", "causal_br", False, "mha", False): Entry("always", None, "sm121_bwd_bf16_20261107"),
    ("sdpa_bwd_sm120", (12, 1), "bf16", (128, 128), "prefill", "dense", "causal_br", False, "mha", True): Entry("always", None, "sm121_bwd_bf16_20261107"),
    ("sdpa_bwd_sm120", (12, 1), "bf16", (128, 128), "prefill", "dense", "none", False, "gqa", False): Entry("always", None, "sm121_bwd_bf16_20261107"),
    ("sdpa_bwd_sm120", (12, 1), "bf16", (128, 128), "prefill", "dense", "none", False, "gqa", True): Entry("always", None, "sm121_bwd_bf16_20261107"),
    ("sdpa_bwd_sm120", (12, 1), "bf16", (128, 128), "prefill", "dense", "none", False, "mha", False): Entry("always", None, "sm121_bwd_bf16_20261107"),
    ("sdpa_bwd_sm120", (12, 1), "bf16", (128, 128), "prefill", "dense", "none", False, "mha", True): Entry("always", None, "sm121_bwd_bf16_20261107"),
    ("sdpa_bwd_sm120", (12, 1), "bf16", (128, 128), "prefill", "dense", "window", False, "gqa", False): Entry("always", None, "sm121_bwd_bf16_20261107"),
    ("sdpa_bwd_sm120", (12, 1), "bf16", (128, 128), "prefill", "dense", "window", False, "gqa", True): Entry("always", None, "sm121_bwd_bf16_20261107"),
    ("sdpa_bwd_sm120", (12, 1), "bf16", (128, 128), "prefill", "dense", "window", False, "mha", False): Entry("always", None, "sm121_bwd_bf16_20261107"),
    ("sdpa_bwd_sm120", (12, 1), "bf16", (128, 128), "prefill", "dense", "window", False, "mha", True): Entry("always", None, "sm121_bwd_bf16_20261107"),
    ("sdpa_bwd_sm120", (12, 1), "bf16", (64, 64), "prefill", "dense", "causal_br", False, "gqa", False): Entry("always", None, "sm121_bwd_bf16_20261107"),
    ("sdpa_bwd_sm120", (12, 1), "bf16", (64, 64), "prefill", "dense", "causal_br", False, "gqa", True): Entry("always", None, "sm121_bwd_bf16_20261107"),
    ("sdpa_bwd_sm120", (12, 1), "bf16", (64, 64), "prefill", "dense", "causal_br", False, "mha", False): Entry("always", None, "sm121_bwd_bf16_20261107"),
    ("sdpa_bwd_sm120", (12, 1), "bf16", (64, 64), "prefill", "dense", "causal_br", False, "mha", True): Entry("always", None, "sm121_bwd_bf16_20261107"),
    ("sdpa_bwd_sm120", (12, 1), "bf16", (64, 64), "prefill", "dense", "none", False, "gqa", False): Entry("always", None, "sm121_bwd_bf16_20261107"),
    ("sdpa_bwd_sm120", (12, 1), "bf16", (64, 64), "prefill", "dense", "none", False, "gqa", True): Entry("always", None, "sm121_bwd_bf16_20261107"),
    ("sdpa_bwd_sm120", (12, 1), "bf16", (64, 64), "prefill", "dense", "none", False, "mha", False): Entry("always", None, "sm121_bwd_bf16_20261107"),
    ("sdpa_bwd_sm120", (12, 1), "bf16", (64, 64), "prefill", "dense", "none", False, "mha", True): Entry("always", None, "sm121_bwd_bf16_20261107"),
    ("sdpa_bwd_sm120", (12, 1), "bf16", (64, 64), "prefill", "dense", "window", False, "gqa", False): Entry("always", None, "sm121_bwd_bf16_20261107"),
    ("sdpa_bwd_sm120", (12, 1), "bf16", (64, 64), "prefill", "dense", "window", False, "gqa", True): Entry("always", None, "sm121_bwd_bf16_20261107"),
    ("sdpa_bwd_sm120", (12, 1), "bf16", (64, 64), "prefill", "dense", "window", False, "mha", False): Entry("always", None, "sm121_bwd_bf16_20261107"),
    ("sdpa_bwd_sm120", (12, 1), "bf16", (64, 64), "prefill", "dense", "window", False, "mha", True): Entry("always", None, "sm121_bwd_bf16_20261107"),
    # study sm121_bwd_fp16_20261107 (GB10, cuDNN 9.27.0.42; dense BSHD squares, 288 train cases: d64 / d128, no mask / causal / causal + left window,
    # MHA / GQA, S on and off the 128-key tile, 128-16k; 96 off-lattice holdout cases: FROST / backend geomean 0.74, 0.37-1.00).
    ("sdpa_bwd_sm120", (12, 1), "f16", (128, 128), "prefill", "dense", "causal_br", False, "gqa", False): Entry("always", None, "sm121_bwd_fp16_20261107"),
    ("sdpa_bwd_sm120", (12, 1), "f16", (128, 128), "prefill", "dense", "causal_br", False, "gqa", True): Entry("always", None, "sm121_bwd_fp16_20261107"),
    ("sdpa_bwd_sm120", (12, 1), "f16", (128, 128), "prefill", "dense", "causal_br", False, "mha", False): Entry("always", None, "sm121_bwd_fp16_20261107"),
    ("sdpa_bwd_sm120", (12, 1), "f16", (128, 128), "prefill", "dense", "causal_br", False, "mha", True): Entry("always", None, "sm121_bwd_fp16_20261107"),
    ("sdpa_bwd_sm120", (12, 1), "f16", (128, 128), "prefill", "dense", "none", False, "gqa", False): Entry("always", None, "sm121_bwd_fp16_20261107"),
    ("sdpa_bwd_sm120", (12, 1), "f16", (128, 128), "prefill", "dense", "none", False, "gqa", True): Entry("always", None, "sm121_bwd_fp16_20261107"),
    ("sdpa_bwd_sm120", (12, 1), "f16", (128, 128), "prefill", "dense", "none", False, "mha", False): Entry("always", None, "sm121_bwd_fp16_20261107"),
    ("sdpa_bwd_sm120", (12, 1), "f16", (128, 128), "prefill", "dense", "none", False, "mha", True): Entry("always", None, "sm121_bwd_fp16_20261107"),
    ("sdpa_bwd_sm120", (12, 1), "f16", (128, 128), "prefill", "dense", "window", False, "gqa", False): Entry("always", None, "sm121_bwd_fp16_20261107"),
    ("sdpa_bwd_sm120", (12, 1), "f16", (128, 128), "prefill", "dense", "window", False, "gqa", True): Entry("always", None, "sm121_bwd_fp16_20261107"),
    ("sdpa_bwd_sm120", (12, 1), "f16", (128, 128), "prefill", "dense", "window", False, "mha", False): Entry("always", None, "sm121_bwd_fp16_20261107"),
    ("sdpa_bwd_sm120", (12, 1), "f16", (128, 128), "prefill", "dense", "window", False, "mha", True): Entry("always", None, "sm121_bwd_fp16_20261107"),
    ("sdpa_bwd_sm120", (12, 1), "f16", (64, 64), "prefill", "dense", "causal_br", False, "gqa", False): Entry("always", None, "sm121_bwd_fp16_20261107"),
    ("sdpa_bwd_sm120", (12, 1), "f16", (64, 64), "prefill", "dense", "causal_br", False, "gqa", True): Entry("always", None, "sm121_bwd_fp16_20261107"),
    ("sdpa_bwd_sm120", (12, 1), "f16", (64, 64), "prefill", "dense", "causal_br", False, "mha", False): Entry("always", None, "sm121_bwd_fp16_20261107"),
    ("sdpa_bwd_sm120", (12, 1), "f16", (64, 64), "prefill", "dense", "causal_br", False, "mha", True): Entry("always", None, "sm121_bwd_fp16_20261107"),
    ("sdpa_bwd_sm120", (12, 1), "f16", (64, 64), "prefill", "dense", "none", False, "gqa", False): Entry("always", None, "sm121_bwd_fp16_20261107"),
    ("sdpa_bwd_sm120", (12, 1), "f16", (64, 64), "prefill", "dense", "none", False, "gqa", True): Entry("always", None, "sm121_bwd_fp16_20261107"),
    ("sdpa_bwd_sm120", (12, 1), "f16", (64, 64), "prefill", "dense", "none", False, "mha", False): Entry("always", None, "sm121_bwd_fp16_20261107"),
    ("sdpa_bwd_sm120", (12, 1), "f16", (64, 64), "prefill", "dense", "none", False, "mha", True): Entry("always", None, "sm121_bwd_fp16_20261107"),
    ("sdpa_bwd_sm120", (12, 1), "f16", (64, 64), "prefill", "dense", "window", False, "gqa", False): Entry("always", None, "sm121_bwd_fp16_20261107"),
    ("sdpa_bwd_sm120", (12, 1), "f16", (64, 64), "prefill", "dense", "window", False, "gqa", True): Entry("always", None, "sm121_bwd_fp16_20261107"),
    ("sdpa_bwd_sm120", (12, 1), "f16", (64, 64), "prefill", "dense", "window", False, "mha", False): Entry("always", None, "sm121_bwd_fp16_20261107"),
    ("sdpa_bwd_sm120", (12, 1), "f16", (64, 64), "prefill", "dense", "window", False, "mha", True): Entry("always", None, "sm121_bwd_fp16_20261107"),
    # study sm120_bwd_{bf16,f16}_20261107 (RTX 5090, cuDNN 9.27.0; dense BSHD backward, s_q == s_kv, 288 train cases per dtype: d64 / d128, mask-free / causal /
    # causal + left window, MHA / GQA, S on and off the 128-key tile). gen.py --margin 0.05 on train, keeping only `always` classes whose on/off-tile twin is also
    # `always`. The key is cc 12.0, so these also apply to other cc 12.0 parts; only the RTX 5090 was timed.
    ("sdpa_bwd_sm120", (12, 0), "bf16", (128, 128), "prefill", "dense", "causal_br", False, "gqa", False): Entry("always", None, "sm120_bwd_bf16_20261107"),
    ("sdpa_bwd_sm120", (12, 0), "bf16", (128, 128), "prefill", "dense", "causal_br", False, "gqa", True): Entry("always", None, "sm120_bwd_bf16_20261107"),
    ("sdpa_bwd_sm120", (12, 0), "bf16", (128, 128), "prefill", "dense", "causal_br", False, "mha", False): Entry("always", None, "sm120_bwd_bf16_20261107"),
    ("sdpa_bwd_sm120", (12, 0), "bf16", (128, 128), "prefill", "dense", "causal_br", False, "mha", True): Entry("always", None, "sm120_bwd_bf16_20261107"),
    ("sdpa_bwd_sm120", (12, 0), "bf16", (128, 128), "prefill", "dense", "none", False, "gqa", False): Entry("always", None, "sm120_bwd_bf16_20261107"),
    ("sdpa_bwd_sm120", (12, 0), "bf16", (128, 128), "prefill", "dense", "none", False, "gqa", True): Entry("always", None, "sm120_bwd_bf16_20261107"),
    ("sdpa_bwd_sm120", (12, 0), "bf16", (128, 128), "prefill", "dense", "none", False, "mha", False): Entry("always", None, "sm120_bwd_bf16_20261107"),
    ("sdpa_bwd_sm120", (12, 0), "bf16", (128, 128), "prefill", "dense", "none", False, "mha", True): Entry("always", None, "sm120_bwd_bf16_20261107"),
    ("sdpa_bwd_sm120", (12, 0), "bf16", (128, 128), "prefill", "dense", "window", False, "gqa", False): Entry("always", None, "sm120_bwd_bf16_20261107"),
    ("sdpa_bwd_sm120", (12, 0), "bf16", (128, 128), "prefill", "dense", "window", False, "gqa", True): Entry("always", None, "sm120_bwd_bf16_20261107"),
    ("sdpa_bwd_sm120", (12, 0), "bf16", (128, 128), "prefill", "dense", "window", False, "mha", False): Entry("always", None, "sm120_bwd_bf16_20261107"),
    ("sdpa_bwd_sm120", (12, 0), "bf16", (128, 128), "prefill", "dense", "window", False, "mha", True): Entry("always", None, "sm120_bwd_bf16_20261107"),
    ("sdpa_bwd_sm120", (12, 0), "bf16", (64, 64), "prefill", "dense", "causal_br", False, "gqa", False): Entry("always", None, "sm120_bwd_bf16_20261107"),
    ("sdpa_bwd_sm120", (12, 0), "bf16", (64, 64), "prefill", "dense", "causal_br", False, "gqa", True): Entry("always", None, "sm120_bwd_bf16_20261107"),
    ("sdpa_bwd_sm120", (12, 0), "bf16", (64, 64), "prefill", "dense", "causal_br", False, "mha", False): Entry("always", None, "sm120_bwd_bf16_20261107"),
    ("sdpa_bwd_sm120", (12, 0), "bf16", (64, 64), "prefill", "dense", "causal_br", False, "mha", True): Entry("always", None, "sm120_bwd_bf16_20261107"),
    ("sdpa_bwd_sm120", (12, 0), "bf16", (64, 64), "prefill", "dense", "none", False, "gqa", False): Entry("always", None, "sm120_bwd_bf16_20261107"),
    ("sdpa_bwd_sm120", (12, 0), "bf16", (64, 64), "prefill", "dense", "none", False, "gqa", True): Entry("always", None, "sm120_bwd_bf16_20261107"),
    ("sdpa_bwd_sm120", (12, 0), "bf16", (64, 64), "prefill", "dense", "none", False, "mha", False): Entry("always", None, "sm120_bwd_bf16_20261107"),
    ("sdpa_bwd_sm120", (12, 0), "bf16", (64, 64), "prefill", "dense", "none", False, "mha", True): Entry("always", None, "sm120_bwd_bf16_20261107"),
    ("sdpa_bwd_sm120", (12, 0), "bf16", (64, 64), "prefill", "dense", "window", False, "gqa", False): Entry("always", None, "sm120_bwd_bf16_20261107"),
    ("sdpa_bwd_sm120", (12, 0), "bf16", (64, 64), "prefill", "dense", "window", False, "gqa", True): Entry("always", None, "sm120_bwd_bf16_20261107"),
    ("sdpa_bwd_sm120", (12, 0), "bf16", (64, 64), "prefill", "dense", "window", False, "mha", False): Entry("always", None, "sm120_bwd_bf16_20261107"),
    ("sdpa_bwd_sm120", (12, 0), "bf16", (64, 64), "prefill", "dense", "window", False, "mha", True): Entry("always", None, "sm120_bwd_bf16_20261107"),
    # study sm80_bwd_grad_20261225 (A100 80GB and 40GB PCIe, cuDNN 9.24.0.43 and 9.30.0.26; dense BSHD squares, d64 / d128, MHA / GQA,
    # bf16 and f16, holdout scored once). Its non-deterministic `window` classes trail the backend; deterministic `window` is answered by
    # sm80_det_bwd_window_20261226 below.
    # Of its `window_narrow` fit only D128 MHA ships: no feature of the fit sees the window, so the other narrow-window classes keep
    # the entries below. Squares only (bwd/heuristics.SQUARE_ONLY_STUDIES).
    ("sdpa_bwd_sm80", (8, 0), "bf16", (128, 128), "prefill_det", "dense", "window_narrow", False, "mha", False): Entry(
        "ge", 10.5, "sm80_bwd_grad_20261225", "kv"
    ),
    ("sdpa_bwd_sm80", (8, 0), "bf16", (128, 128), "prefill_det", "dense", "window_narrow", False, "mha", True): Entry(
        "ge", 34.177, "sm80_bwd_grad_20261225", "cost"
    ),
    ("sdpa_bwd_sm80", (8, 0), "f16", (128, 128), "prefill_det", "dense", "window_narrow", False, "mha", False): Entry(
        "ge", 10.5, "sm80_bwd_grad_20261225", "kv"
    ),
    ("sdpa_bwd_sm80", (8, 0), "f16", (128, 128), "prefill_det", "dense", "window_narrow", False, "mha", True): Entry(
        "ge", 34.177, "sm80_bwd_grad_20261225", "cost"
    ),
    ("sdpa_bwd_sm80", (8, 0), "bf16", (64, 64), "prefill", "dense", "none", False, "mha", False): Entry("always", None, "sm80_bwd_grad_20261225"),
    ("sdpa_bwd_sm80", (8, 0), "bf16", (64, 64), "prefill", "dense", "none", False, "mha", True): Entry("never", None, "sm80_bwd_grad_20261225"),
    ("sdpa_bwd_sm80", (8, 0), "f16", (64, 64), "prefill", "dense", "none", False, "mha", False): Entry("always", None, "sm80_bwd_grad_20261225"),
    ("sdpa_bwd_sm80", (8, 0), "f16", (64, 64), "prefill", "dense", "none", False, "mha", True): Entry("never", None, "sm80_bwd_grad_20261225"),
    # study sm80_det_bwd_window_20261226 (A100 80GB and 40GB PCIe, cuDNN 9.24.0.43 and 9.30.0.26; deterministic backward under a left
    # window of at least 385 keys, dense BSHD squares, d64 / d128, MHA / GQA, on and off the tile; 240 train cells on an S_kv x window
    # lattice, one rule per class fitted on bf16 and f16 together, 128-cell holdout scored once). FROST leads where the window masks
    # most of the keys (`kvw`). Squares only (bwd/heuristics.SQUARE_ONLY_STUDIES).
    ("sdpa_bwd_sm80", (8, 0), "bf16", (64, 64), "prefill_det", "dense", "window", False, "gqa", False): Entry(
        "ge", 10.292, "sm80_det_bwd_window_20261226", "kv", also=("ge", 1.085, "kvw")
    ),
    ("sdpa_bwd_sm80", (8, 0), "bf16", (64, 64), "prefill_det", "dense", "window", False, "gqa", True): Entry(
        "ge", 10.208, "sm80_det_bwd_window_20261226", "kv", also=("ge", 0.916, "kvw")
    ),
    ("sdpa_bwd_sm80", (8, 0), "f16", (64, 64), "prefill_det", "dense", "window", False, "gqa", False): Entry(
        "ge", 10.292, "sm80_det_bwd_window_20261226", "kv", also=("ge", 1.085, "kvw")
    ),
    ("sdpa_bwd_sm80", (8, 0), "f16", (64, 64), "prefill_det", "dense", "window", False, "gqa", True): Entry(
        "ge", 10.208, "sm80_det_bwd_window_20261226", "kv", also=("ge", 0.916, "kvw")
    ),
    ("sdpa_bwd_sm80", (8, 0), "bf16", (64, 64), "prefill_det", "dense", "window", False, "mha", False): Entry(
        "ge", 32.315, "sm80_det_bwd_window_20261226", "cost", also=("ge", 1.085, "kvw")
    ),
    ("sdpa_bwd_sm80", (8, 0), "bf16", (64, 64), "prefill_det", "dense", "window", False, "mha", True): Entry(
        "ge", 32.209, "sm80_det_bwd_window_20261226", "cost", also=("ge", 0.916, "kvw")
    ),
    ("sdpa_bwd_sm80", (8, 0), "f16", (64, 64), "prefill_det", "dense", "window", False, "mha", False): Entry(
        "ge", 32.315, "sm80_det_bwd_window_20261226", "cost", also=("ge", 1.085, "kvw")
    ),
    ("sdpa_bwd_sm80", (8, 0), "f16", (64, 64), "prefill_det", "dense", "window", False, "mha", True): Entry(
        "ge", 32.209, "sm80_det_bwd_window_20261226", "cost", also=("ge", 0.916, "kvw")
    ),
    ("sdpa_bwd_sm80", (8, 0), "bf16", (128, 128), "prefill_det", "dense", "window", False, "gqa", False): Entry(
        "ge", 1.228, "sm80_det_bwd_window_20261226", "kvw"
    ),
    ("sdpa_bwd_sm80", (8, 0), "bf16", (128, 128), "prefill_det", "dense", "window", False, "gqa", True): Entry(
        "ge", 1.708, "sm80_det_bwd_window_20261226", "kvw"
    ),
    ("sdpa_bwd_sm80", (8, 0), "f16", (128, 128), "prefill_det", "dense", "window", False, "gqa", False): Entry(
        "ge", 1.228, "sm80_det_bwd_window_20261226", "kvw"
    ),
    ("sdpa_bwd_sm80", (8, 0), "f16", (128, 128), "prefill_det", "dense", "window", False, "gqa", True): Entry(
        "ge", 1.708, "sm80_det_bwd_window_20261226", "kvw"
    ),
    ("sdpa_bwd_sm80", (8, 0), "bf16", (128, 128), "prefill_det", "dense", "window", False, "mha", False): Entry(
        "ge", 33.315, "sm80_det_bwd_window_20261226", "cost", also=("ge", 1.085, "kvw")
    ),
    ("sdpa_bwd_sm80", (8, 0), "bf16", (128, 128), "prefill_det", "dense", "window", False, "mha", True): Entry(
        "ge", 1.708, "sm80_det_bwd_window_20261226", "kvw"
    ),
    ("sdpa_bwd_sm80", (8, 0), "f16", (128, 128), "prefill_det", "dense", "window", False, "mha", False): Entry(
        "ge", 33.315, "sm80_det_bwd_window_20261226", "cost", also=("ge", 1.085, "kvw")
    ),
    ("sdpa_bwd_sm80", (8, 0), "f16", (128, 128), "prefill_det", "dense", "window", False, "mha", True): Entry(
        "ge", 1.708, "sm80_det_bwd_window_20261226", "kvw"
    ),
    # study sm80_det_bwd_narrow_window_20261117 (A100, cuDNN 9.24.0.43, FE 7c63bf4ff; deterministic backward at windows of up to ~384
    # keys, d64 / d128, MHA and GQA; the earlier A100 studies' narrow-window cells plus 128 short-S cells (S 256-1024) as train, fitted
    # under the criterion; a 56-cell holdout scored once). Narrow windows lead from S ~900 (the `window` class from S ~3k), so
    # gpt-oss's d64 SWA backward at S 2048 leaves engine 7 (2.61x on the a100 nightly).
    ("sdpa_bwd_sm80", (8, 0), "bf16", (128, 128), "prefill_det", "dense", "window_narrow", False, "gqa", False): Entry(
        "ge", 9.792, "sm80_det_bwd_narrow_window_20261117", "kv"
    ),
    ("sdpa_bwd_sm80", (8, 0), "bf16", (128, 128), "prefill_det", "dense", "window_narrow", False, "gqa", True): Entry(
        "ge", 10.682, "sm80_det_bwd_narrow_window_20261117", "kv"
    ),
    ("sdpa_bwd_sm80", (8, 0), "bf16", (64, 64), "prefill_det", "dense", "window_narrow", False, "gqa", False): Entry(
        "ge", 9.792, "sm80_det_bwd_narrow_window_20261117", "kv"
    ),
    ("sdpa_bwd_sm80", (8, 0), "bf16", (64, 64), "prefill_det", "dense", "window_narrow", False, "gqa", True): Entry(
        "ge", 32.449, "sm80_det_bwd_narrow_window_20261117", "cost"
    ),
    ("sdpa_bwd_sm80", (8, 0), "bf16", (64, 64), "prefill_det", "dense", "window_narrow", False, "mha", False): Entry(
        "ge", 9.792, "sm80_det_bwd_narrow_window_20261117", "kv"
    ),
    ("sdpa_bwd_sm80", (8, 0), "bf16", (64, 64), "prefill_det", "dense", "window_narrow", False, "mha", True): Entry(
        "ge", 9.521, "sm80_det_bwd_narrow_window_20261117", "kv"
    ),
    # study sm120_det_bwd_20261117 (RTX PRO 6000 Server, cuDNN 9.24.0.43, FE 9bdf9a8ab; deterministic backward, dense BSHD squares,
    # d64 / d128, MHA and GQA 4 / 8, no mask, causal and 128 / 1024-key windows, S 1k-8k; 128 train cells and a 40-cell holdout
    # scored once: 36 changed cells in 16 classes at 0.14-0.92 geomean, worst 0.93; the two class pairs no holdout cell exercised (d128 causal MHA, d64 no-mask GQA) have no entry). FROST's deterministic body (two kernels) runs 0.1-0.9 of the backend's deterministic engine;
    # gpt-oss d64 SWA backward ran engine 7 at 9.8x. Squares only (bwd/heuristics.SQUARE_ONLY_STUDIES).
    ("sdpa_bwd_sm120", (12, 0), "bf16", (64, 64), "prefill_det", "dense", "causal_br", False, "gqa", False): Entry("always", None, "sm120_det_bwd_20261117"),
    ("sdpa_bwd_sm120", (12, 0), "bf16", (64, 64), "prefill_det", "dense", "causal_br", False, "gqa", True): Entry("always", None, "sm120_det_bwd_20261117"),
    ("sdpa_bwd_sm120", (12, 0), "bf16", (64, 64), "prefill_det", "dense", "causal_br", False, "mha", False): Entry("always", None, "sm120_det_bwd_20261117"),
    ("sdpa_bwd_sm120", (12, 0), "bf16", (64, 64), "prefill_det", "dense", "causal_br", False, "mha", True): Entry("always", None, "sm120_det_bwd_20261117"),
    ("sdpa_bwd_sm120", (12, 0), "bf16", (64, 64), "prefill_det", "dense", "none", False, "mha", False): Entry("always", None, "sm120_det_bwd_20261117"),
    ("sdpa_bwd_sm120", (12, 0), "bf16", (64, 64), "prefill_det", "dense", "none", False, "mha", True): Entry("always", None, "sm120_det_bwd_20261117"),
    ("sdpa_bwd_sm120", (12, 0), "bf16", (64, 64), "prefill_det", "dense", "window", False, "gqa", False): Entry("always", None, "sm120_det_bwd_20261117"),
    ("sdpa_bwd_sm120", (12, 0), "bf16", (64, 64), "prefill_det", "dense", "window", False, "gqa", True): Entry("always", None, "sm120_det_bwd_20261117"),
    ("sdpa_bwd_sm120", (12, 0), "bf16", (64, 64), "prefill_det", "dense", "window", False, "mha", False): Entry("always", None, "sm120_det_bwd_20261117"),
    ("sdpa_bwd_sm120", (12, 0), "bf16", (64, 64), "prefill_det", "dense", "window", False, "mha", True): Entry("always", None, "sm120_det_bwd_20261117"),
    ("sdpa_bwd_sm120", (12, 0), "bf16", (128, 128), "prefill_det", "dense", "causal_br", False, "gqa", False): Entry("always", None, "sm120_det_bwd_20261117"),
    ("sdpa_bwd_sm120", (12, 0), "bf16", (128, 128), "prefill_det", "dense", "causal_br", False, "gqa", True): Entry("always", None, "sm120_det_bwd_20261117"),
    ("sdpa_bwd_sm120", (12, 0), "bf16", (128, 128), "prefill_det", "dense", "none", False, "gqa", False): Entry("always", None, "sm120_det_bwd_20261117"),
    ("sdpa_bwd_sm120", (12, 0), "bf16", (128, 128), "prefill_det", "dense", "none", False, "gqa", True): Entry("always", None, "sm120_det_bwd_20261117"),
    ("sdpa_bwd_sm120", (12, 0), "bf16", (128, 128), "prefill_det", "dense", "none", False, "mha", False): Entry("always", None, "sm120_det_bwd_20261117"),
    ("sdpa_bwd_sm120", (12, 0), "bf16", (128, 128), "prefill_det", "dense", "none", False, "mha", True): Entry("always", None, "sm120_det_bwd_20261117"),
    ("sdpa_bwd_sm120", (12, 0), "bf16", (128, 128), "prefill_det", "dense", "window", False, "gqa", False): Entry("ge", 10.5, "sm120_det_bwd_20261117", "kv"),
    ("sdpa_bwd_sm120", (12, 0), "bf16", (128, 128), "prefill_det", "dense", "window", False, "gqa", True): Entry("ge", 10.5, "sm120_det_bwd_20261117", "kv"),
    ("sdpa_bwd_sm120", (12, 0), "bf16", (128, 128), "prefill_det", "dense", "window", False, "mha", False): Entry("ge", 10.5, "sm120_det_bwd_20261117", "kv"),
    ("sdpa_bwd_sm120", (12, 0), "bf16", (128, 128), "prefill_det", "dense", "window", False, "mha", True): Entry("ge", 10.5, "sm120_det_bwd_20261117", "kv"),
    ("sdpa_bwd_sm120", (12, 0), "f16", (128, 128), "prefill", "dense", "causal_br", False, "gqa", False): Entry("always", None, "sm120_bwd_f16_20261107"),
    ("sdpa_bwd_sm120", (12, 0), "f16", (128, 128), "prefill", "dense", "causal_br", False, "gqa", True): Entry("always", None, "sm120_bwd_f16_20261107"),
    ("sdpa_bwd_sm120", (12, 0), "f16", (128, 128), "prefill", "dense", "causal_br", False, "mha", False): Entry("always", None, "sm120_bwd_f16_20261107"),
    ("sdpa_bwd_sm120", (12, 0), "f16", (128, 128), "prefill", "dense", "causal_br", False, "mha", True): Entry("always", None, "sm120_bwd_f16_20261107"),
    ("sdpa_bwd_sm120", (12, 0), "f16", (128, 128), "prefill", "dense", "none", False, "gqa", False): Entry("always", None, "sm120_bwd_f16_20261107"),
    ("sdpa_bwd_sm120", (12, 0), "f16", (128, 128), "prefill", "dense", "none", False, "gqa", True): Entry("always", None, "sm120_bwd_f16_20261107"),
    ("sdpa_bwd_sm120", (12, 0), "f16", (128, 128), "prefill", "dense", "none", False, "mha", False): Entry("always", None, "sm120_bwd_f16_20261107"),
    ("sdpa_bwd_sm120", (12, 0), "f16", (128, 128), "prefill", "dense", "none", False, "mha", True): Entry("always", None, "sm120_bwd_f16_20261107"),
    ("sdpa_bwd_sm120", (12, 0), "f16", (128, 128), "prefill", "dense", "window", False, "gqa", False): Entry("always", None, "sm120_bwd_f16_20261107"),
    ("sdpa_bwd_sm120", (12, 0), "f16", (128, 128), "prefill", "dense", "window", False, "gqa", True): Entry("always", None, "sm120_bwd_f16_20261107"),
    ("sdpa_bwd_sm120", (12, 0), "f16", (128, 128), "prefill", "dense", "window", False, "mha", False): Entry("always", None, "sm120_bwd_f16_20261107"),
    ("sdpa_bwd_sm120", (12, 0), "f16", (128, 128), "prefill", "dense", "window", False, "mha", True): Entry("always", None, "sm120_bwd_f16_20261107"),
    ("sdpa_bwd_sm120", (12, 0), "f16", (64, 64), "prefill", "dense", "causal_br", False, "gqa", False): Entry("always", None, "sm120_bwd_f16_20261107"),
    ("sdpa_bwd_sm120", (12, 0), "f16", (64, 64), "prefill", "dense", "causal_br", False, "gqa", True): Entry("always", None, "sm120_bwd_f16_20261107"),
    ("sdpa_bwd_sm120", (12, 0), "f16", (64, 64), "prefill", "dense", "causal_br", False, "mha", False): Entry("always", None, "sm120_bwd_f16_20261107"),
    ("sdpa_bwd_sm120", (12, 0), "f16", (64, 64), "prefill", "dense", "causal_br", False, "mha", True): Entry("always", None, "sm120_bwd_f16_20261107"),
    ("sdpa_bwd_sm120", (12, 0), "f16", (64, 64), "prefill", "dense", "none", False, "gqa", False): Entry("always", None, "sm120_bwd_f16_20261107"),
    ("sdpa_bwd_sm120", (12, 0), "f16", (64, 64), "prefill", "dense", "none", False, "gqa", True): Entry("always", None, "sm120_bwd_f16_20261107"),
    ("sdpa_bwd_sm120", (12, 0), "f16", (64, 64), "prefill", "dense", "none", False, "mha", False): Entry("always", None, "sm120_bwd_f16_20261107"),
    ("sdpa_bwd_sm120", (12, 0), "f16", (64, 64), "prefill", "dense", "none", False, "mha", True): Entry("always", None, "sm120_bwd_f16_20261107"),
    ("sdpa_bwd_sm120", (12, 0), "f16", (64, 64), "prefill", "dense", "window", False, "gqa", False): Entry("always", None, "sm120_bwd_f16_20261107"),
    ("sdpa_bwd_sm120", (12, 0), "f16", (64, 64), "prefill", "dense", "window", False, "gqa", True): Entry("always", None, "sm120_bwd_f16_20261107"),
    ("sdpa_bwd_sm120", (12, 0), "f16", (64, 64), "prefill", "dense", "window", False, "mha", False): Entry("always", None, "sm120_bwd_f16_20261107"),
    ("sdpa_bwd_sm120", (12, 0), "f16", (64, 64), "prefill", "dense", "window", False, "mha", True): Entry("always", None, "sm120_bwd_f16_20261107"),
    # study b200_d128_gqa_bwd_20261222 (B200 1000 W, cuDNN 9.30.0.32 and 9.24.0.43, FE 2792b6a31b): bf16 d128 dense BSHD GQA / MQA
    # backward, squares S 512-32768 on and one key off the 128-key tile, causal and mask-free, determinism unspecified; 144 train cells,
    # fitted on 9.30.0.32. On the tile the row's 2-CTA accumulation body runs 0.92-0.96 of the backend (mask-free S >= 8192, causal
    # S >= 16384). Holdout at fresh heads, scored once on both versions: mask-free twin passes (0.93 geomean, worst 0.945). The causal
    # twin failed off the tile, so its on-tile side was confirmed alone on 24 fresh causal squares (S 4096-32768): the 12 changed cells
    # ran 0.94 geomean, worst 0.965.
    ("sdpa_bwd_sm100_d128", (10, 0), "bf16", (128, 128), "prefill", "dense", "causal_br", False, "gqa", False): Entry(
        "ge", 13.5, "b200_d128_gqa_bwd_20261222", "kv"
    ),
    ("sdpa_bwd_sm100_d128", (10, 0), "bf16", (128, 128), "prefill", "dense", "none", False, "gqa", False): Entry(
        "ge", 12.5, "b200_d128_gqa_bwd_20261222", "kv"
    ),
    ("sdpa_bwd_sm100_d128", (10, 0), "bf16", (128, 128), "prefill", "dense", "none", False, "gqa", True): Entry("never", None, "b200_d128_gqa_bwd_20261222"),
    # study sm100_det_bwd_20261122: deterministic dense d64 / d128 backward on cc 10.0 and cc 10.3, the row's dK / dV + dQ kernel pair
    # against the backend's deterministic engine. The row serves no bottom-right causal graph, so the causal classes answer squares and
    # the windowed ones top-left graphs. d128 mask-free GQA on cc 10.0 has no entry: it lost on GQA holdout cells with few KV heads.
    # The other causal and windowed GQA classes are keyed by study sm100_det_bwd_headsplit_20261223 below.
    ("sdpa_bwd_sm100_d128", (10, 0), "bf16", (128, 128), "prefill_det", "dense", "causal_br", False, "mha", False): Entry("le", 39.5, "sm100_det_bwd_20261122"),
    ("sdpa_bwd_sm100_d128", (10, 0), "bf16", (128, 128), "prefill_det", "dense", "causal_br", False, "mha", True): Entry(
        "always", None, "sm100_det_bwd_20261122"
    ),
    ("sdpa_bwd_sm100_d128", (10, 0), "bf16", (128, 128), "prefill_det", "dense", "none", False, "mha", False): Entry("always", None, "sm100_det_bwd_20261122"),
    ("sdpa_bwd_sm100_d128", (10, 0), "bf16", (128, 128), "prefill_det", "dense", "none", False, "mha", True): Entry("always", None, "sm100_det_bwd_20261122"),
    ("sdpa_bwd_sm100_d128", (10, 0), "bf16", (128, 128), "prefill_det", "dense", "window", False, "mha", False): Entry(
        "ge", 7.5, "sm100_det_bwd_20261122", "tiles"
    ),
    ("sdpa_bwd_sm100_d128", (10, 0), "bf16", (128, 128), "prefill_det", "dense", "window", False, "mha", True): Entry("always", None, "sm100_det_bwd_20261122"),
    ("sdpa_bwd_sm100_d128", (10, 0), "bf16", (64, 64), "prefill_det", "dense", "causal_br", False, "mha", False): Entry(
        "always", None, "sm100_det_bwd_20261122"
    ),
    ("sdpa_bwd_sm100_d128", (10, 0), "bf16", (64, 64), "prefill_det", "dense", "causal_br", False, "mha", True): Entry(
        "always", None, "sm100_det_bwd_20261122"
    ),
    ("sdpa_bwd_sm100_d128", (10, 0), "bf16", (64, 64), "prefill_det", "dense", "none", False, "gqa", False): Entry("le", 7.5, "sm100_det_bwd_20261122", "q"),
    ("sdpa_bwd_sm100_d128", (10, 0), "bf16", (64, 64), "prefill_det", "dense", "none", False, "gqa", True): Entry(
        "ge", 6.85, "sm100_det_bwd_20261122", "tiles"
    ),
    ("sdpa_bwd_sm100_d128", (10, 0), "bf16", (64, 64), "prefill_det", "dense", "none", False, "mha", False): Entry("always", None, "sm100_det_bwd_20261122"),
    ("sdpa_bwd_sm100_d128", (10, 0), "bf16", (64, 64), "prefill_det", "dense", "none", False, "mha", True): Entry("always", None, "sm100_det_bwd_20261122"),
    ("sdpa_bwd_sm100_d128", (10, 0), "bf16", (64, 64), "prefill_det", "dense", "window", False, "mha", False): Entry("ge", 26.0, "sm100_det_bwd_20261122"),
    ("sdpa_bwd_sm100_d128", (10, 0), "bf16", (64, 64), "prefill_det", "dense", "window", False, "mha", True): Entry("always", None, "sm100_det_bwd_20261122"),
    ("sdpa_bwd_sm100_d128", (10, 3), "bf16", (128, 128), "prefill_det", "dense", "causal_br", False, "mha", False): Entry("ge", 25.5, "sm100_det_bwd_20261122"),
    ("sdpa_bwd_sm100_d128", (10, 3), "bf16", (128, 128), "prefill_det", "dense", "causal_br", False, "mha", True): Entry(
        "always", None, "sm100_det_bwd_20261122"
    ),
    ("sdpa_bwd_sm100_d128", (10, 3), "bf16", (128, 128), "prefill_det", "dense", "none", False, "gqa", False): Entry("ge", 30.161, "sm100_det_bwd_20261122"),
    ("sdpa_bwd_sm100_d128", (10, 3), "bf16", (128, 128), "prefill_det", "dense", "none", False, "gqa", True): Entry("ge", 26.167, "sm100_det_bwd_20261122"),
    ("sdpa_bwd_sm100_d128", (10, 3), "bf16", (128, 128), "prefill_det", "dense", "none", False, "mha", False): Entry("always", None, "sm100_det_bwd_20261122"),
    ("sdpa_bwd_sm100_d128", (10, 3), "bf16", (128, 128), "prefill_det", "dense", "none", False, "mha", True): Entry("always", None, "sm100_det_bwd_20261122"),
    ("sdpa_bwd_sm100_d128", (10, 3), "bf16", (128, 128), "prefill_det", "dense", "window", False, "mha", False): Entry(
        "ge", 7.5, "sm100_det_bwd_20261122", "tiles"
    ),
    ("sdpa_bwd_sm100_d128", (10, 3), "bf16", (128, 128), "prefill_det", "dense", "window", False, "mha", True): Entry("always", None, "sm100_det_bwd_20261122"),
    ("sdpa_bwd_sm100_d128", (10, 3), "bf16", (64, 64), "prefill_det", "dense", "causal_br", False, "mha", False): Entry("le", 40.5, "sm100_det_bwd_20261122"),
    ("sdpa_bwd_sm100_d128", (10, 3), "bf16", (64, 64), "prefill_det", "dense", "causal_br", False, "mha", True): Entry(
        "always", None, "sm100_det_bwd_20261122"
    ),
    ("sdpa_bwd_sm100_d128", (10, 3), "bf16", (64, 64), "prefill_det", "dense", "none", False, "gqa", False): Entry(
        "le", 17.792, "sm100_det_bwd_20261122", "rows", ("ge", 7.292, "tiles")
    ),
    ("sdpa_bwd_sm100_d128", (10, 3), "bf16", (64, 64), "prefill_det", "dense", "none", False, "gqa", True): Entry(
        "ge", 6.85, "sm100_det_bwd_20261122", "tiles"
    ),
    ("sdpa_bwd_sm100_d128", (10, 3), "bf16", (64, 64), "prefill_det", "dense", "none", False, "mha", False): Entry("always", None, "sm100_det_bwd_20261122"),
    ("sdpa_bwd_sm100_d128", (10, 3), "bf16", (64, 64), "prefill_det", "dense", "none", False, "mha", True): Entry("always", None, "sm100_det_bwd_20261122"),
    ("sdpa_bwd_sm100_d128", (10, 3), "bf16", (64, 64), "prefill_det", "dense", "window", False, "mha", False): Entry("ge", 27.5, "sm100_det_bwd_20261122"),
    ("sdpa_bwd_sm100_d128", (10, 3), "bf16", (64, 64), "prefill_det", "dense", "window", False, "mha", True): Entry("always", None, "sm100_det_bwd_20261122"),
    # study sm100_det_bwd_headsplit_20261223: the deterministic GQA causal and windowed classes of the row after the pair (20629)
    # split its dK / dV kernel over the query-head group under a mask, against the backend's deterministic engine (B200 -> cc 10.0,
    # B300 -> cc 10.3; cuDNN 9.24.0.43, checked on 9.30.0.32). It replaces sm100_det_bwd_20261122's entries for these classes except
    # d128 causal on the 128-key tile and, on cc 10.3, d128 windowed on it, which lost on a fresh holdout (B200 / GB300) and keep them.
    ("sdpa_bwd_sm100_d128", (10, 0), "bf16", (128, 128), "prefill_det", "dense", "causal_br", False, "gqa", False): Entry(
        "le", 10.5, "sm100_det_bwd_20261122", "kv", ("ge", 8.5, "tiles")
    ),
    ("sdpa_bwd_sm100_d128", (10, 0), "bf16", (128, 128), "prefill_det", "dense", "causal_br", False, "gqa", True): Entry(
        "always", None, "sm100_det_bwd_headsplit_20261223"
    ),
    ("sdpa_bwd_sm100_d128", (10, 0), "bf16", (128, 128), "prefill_det", "dense", "window", False, "gqa", False): Entry(
        "ge", 6.5, "sm100_det_bwd_headsplit_20261223", "tiles"
    ),
    ("sdpa_bwd_sm100_d128", (10, 0), "bf16", (128, 128), "prefill_det", "dense", "window", False, "gqa", True): Entry(
        "always", None, "sm100_det_bwd_headsplit_20261223"
    ),
    ("sdpa_bwd_sm100_d128", (10, 0), "bf16", (64, 64), "prefill_det", "dense", "causal_br", False, "gqa", False): Entry(
        "le", 14.5, "sm100_det_bwd_headsplit_20261223", "kv"
    ),
    ("sdpa_bwd_sm100_d128", (10, 0), "bf16", (64, 64), "prefill_det", "dense", "causal_br", False, "gqa", True): Entry(
        "always", None, "sm100_det_bwd_headsplit_20261223"
    ),
    ("sdpa_bwd_sm100_d128", (10, 0), "bf16", (64, 64), "prefill_det", "dense", "window", False, "gqa", False): Entry(
        "always", None, "sm100_det_bwd_headsplit_20261223"
    ),
    ("sdpa_bwd_sm100_d128", (10, 0), "bf16", (64, 64), "prefill_det", "dense", "window", False, "gqa", True): Entry(
        "always", None, "sm100_det_bwd_headsplit_20261223"
    ),
    ("sdpa_bwd_sm100_d128", (10, 3), "bf16", (128, 128), "prefill_det", "dense", "causal_br", False, "gqa", False): Entry(
        "le", 10.5, "sm100_det_bwd_20261122", "kv", ("ge", 8.5, "tiles")
    ),
    ("sdpa_bwd_sm100_d128", (10, 3), "bf16", (128, 128), "prefill_det", "dense", "causal_br", False, "gqa", True): Entry(
        "always", None, "sm100_det_bwd_headsplit_20261223"
    ),
    ("sdpa_bwd_sm100_d128", (10, 3), "bf16", (128, 128), "prefill_det", "dense", "window", False, "gqa", False): Entry(
        "ge", 10.161, "sm100_det_bwd_20261122", "tiles"
    ),
    ("sdpa_bwd_sm100_d128", (10, 3), "bf16", (128, 128), "prefill_det", "dense", "window", False, "gqa", True): Entry(
        "always", None, "sm100_det_bwd_headsplit_20261223"
    ),
    ("sdpa_bwd_sm100_d128", (10, 3), "bf16", (64, 64), "prefill_det", "dense", "causal_br", False, "gqa", False): Entry(
        "le", 14.5, "sm100_det_bwd_headsplit_20261223", "kv"
    ),
    ("sdpa_bwd_sm100_d128", (10, 3), "bf16", (64, 64), "prefill_det", "dense", "causal_br", False, "gqa", True): Entry(
        "always", None, "sm100_det_bwd_headsplit_20261223"
    ),
    ("sdpa_bwd_sm100_d128", (10, 3), "bf16", (64, 64), "prefill_det", "dense", "window", False, "gqa", False): Entry(
        "ge", 28.5, "sm100_det_bwd_headsplit_20261223"
    ),
    ("sdpa_bwd_sm100_d128", (10, 3), "bf16", (64, 64), "prefill_det", "dense", "window", False, "gqa", True): Entry(
        "always", None, "sm100_det_bwd_headsplit_20261223"
    ),
    # L40S against cuDNN 9.24 and 9.30, square dense BSHD (bwd.heuristics.SQUARE_ONLY_STUDIES). cc 8.9 keys also cover the RTX 4090,
    # whose earlier D64-body entries these replace without a re-time there; the class key bounds the D64 body to SM89_D64_BODY_ENVELOPE.
    ("sdpa_bwd_sm89", (8, 9), "bf16", (128, 128), "prefill_det", "dense", "window", False, "mha", False): Entry("ge", 10.5, "sm89_bwd_grad_20261225", "kv"),
    ("sdpa_bwd_sm89", (8, 9), "bf16", (128, 128), "prefill_det", "dense", "window", False, "mha", True): Entry("never", None, "sm89_bwd_grad_20261225"),
    ("sdpa_bwd_sm89", (8, 9), "bf16", (128, 128), "prefill_det", "dense", "window_narrow", False, "gqa", False): Entry(
        "ge", 10.5, "sm89_bwd_grad_20261225", "kv"
    ),
    ("sdpa_bwd_sm89", (8, 9), "bf16", (128, 128), "prefill_det", "dense", "window_narrow", False, "gqa", True): Entry(
        "ge", 34.177, "sm89_bwd_grad_20261225", "cost"
    ),
    ("sdpa_bwd_sm89", (8, 9), "bf16", (64, 64), "prefill_det", "dense", "causal_br", False, "gqa", False): Entry("always", None, "sm89_bwd_grad_20261225"),
    ("sdpa_bwd_sm89", (8, 9), "bf16", (64, 64), "prefill_det", "dense", "causal_br", False, "gqa", True): Entry("never", None, "sm89_bwd_grad_20261225"),
    ("sdpa_bwd_sm89", (8, 9), "bf16", (64, 64), "prefill_det", "dense", "causal_br", False, "mha", False): Entry("always", None, "sm89_bwd_grad_20261225"),
    ("sdpa_bwd_sm89", (8, 9), "bf16", (64, 64), "prefill_det", "dense", "causal_br", False, "mha", True): Entry("le", 32.432, "sm89_bwd_grad_20261225", "cost"),
    ("sdpa_bwd_sm89", (8, 9), "bf16", (64, 64), "prefill_det", "dense", "none", False, "gqa", False): Entry("always", None, "sm89_bwd_grad_20261225"),
    ("sdpa_bwd_sm89", (8, 9), "bf16", (64, 64), "prefill_det", "dense", "none", False, "gqa", True): Entry("never", None, "sm89_bwd_grad_20261225"),
    ("sdpa_bwd_sm89", (8, 9), "bf16", (64, 64), "prefill_det", "dense", "none", False, "mha", False): Entry("always", None, "sm89_bwd_grad_20261225"),
    ("sdpa_bwd_sm89", (8, 9), "bf16", (64, 64), "prefill_det", "dense", "none", False, "mha", True): Entry("never", None, "sm89_bwd_grad_20261225"),
    ("sdpa_bwd_sm89", (8, 9), "bf16", (64, 64), "prefill_det", "dense", "window", False, "gqa", False): Entry("always", None, "sm89_bwd_grad_20261225"),
    ("sdpa_bwd_sm89", (8, 9), "bf16", (64, 64), "prefill_det", "dense", "window", False, "gqa", True): Entry("ge", 33.177, "sm89_bwd_grad_20261225", "cost"),
    ("sdpa_bwd_sm89", (8, 9), "bf16", (64, 64), "prefill_det", "dense", "window", False, "mha", False): Entry("always", None, "sm89_bwd_grad_20261225"),
    ("sdpa_bwd_sm89", (8, 9), "bf16", (64, 64), "prefill_det", "dense", "window", False, "mha", True): Entry("always", None, "sm89_bwd_grad_20261225"),
    ("sdpa_bwd_sm89", (8, 9), "bf16", (64, 64), "prefill_det", "dense", "window_narrow", False, "gqa", False): Entry("always", None, "sm89_bwd_grad_20261225"),
    ("sdpa_bwd_sm89", (8, 9), "bf16", (64, 64), "prefill_det", "dense", "window_narrow", False, "gqa", True): Entry("always", None, "sm89_bwd_grad_20261225"),
    ("sdpa_bwd_sm89", (8, 9), "bf16", (64, 64), "prefill_det", "dense", "window_narrow", False, "mha", False): Entry("always", None, "sm89_bwd_grad_20261225"),
    ("sdpa_bwd_sm89", (8, 9), "bf16", (64, 64), "prefill_det", "dense", "window_narrow", False, "mha", True): Entry("always", None, "sm89_bwd_grad_20261225"),
    ("sdpa_bwd_sm89", (8, 9), "f16", (128, 128), "prefill_det", "dense", "window", False, "mha", False): Entry("ge", 10.5, "sm89_bwd_grad_20261225", "kv"),
    ("sdpa_bwd_sm89", (8, 9), "f16", (128, 128), "prefill_det", "dense", "window", False, "mha", True): Entry("never", None, "sm89_bwd_grad_20261225"),
    ("sdpa_bwd_sm89", (8, 9), "f16", (128, 128), "prefill_det", "dense", "window_narrow", False, "gqa", False): Entry(
        "ge", 10.5, "sm89_bwd_grad_20261225", "kv"
    ),
    ("sdpa_bwd_sm89", (8, 9), "f16", (128, 128), "prefill_det", "dense", "window_narrow", False, "gqa", True): Entry(
        "ge", 34.177, "sm89_bwd_grad_20261225", "cost"
    ),
    ("sdpa_bwd_sm89", (8, 9), "f16", (64, 64), "prefill_det", "dense", "causal_br", False, "gqa", False): Entry("always", None, "sm89_bwd_grad_20261225"),
    ("sdpa_bwd_sm89", (8, 9), "f16", (64, 64), "prefill_det", "dense", "causal_br", False, "gqa", True): Entry("never", None, "sm89_bwd_grad_20261225"),
    ("sdpa_bwd_sm89", (8, 9), "f16", (64, 64), "prefill_det", "dense", "causal_br", False, "mha", False): Entry("always", None, "sm89_bwd_grad_20261225"),
    ("sdpa_bwd_sm89", (8, 9), "f16", (64, 64), "prefill_det", "dense", "causal_br", False, "mha", True): Entry("le", 32.432, "sm89_bwd_grad_20261225", "cost"),
    ("sdpa_bwd_sm89", (8, 9), "f16", (64, 64), "prefill_det", "dense", "none", False, "gqa", False): Entry("always", None, "sm89_bwd_grad_20261225"),
    ("sdpa_bwd_sm89", (8, 9), "f16", (64, 64), "prefill_det", "dense", "none", False, "gqa", True): Entry("never", None, "sm89_bwd_grad_20261225"),
    ("sdpa_bwd_sm89", (8, 9), "f16", (64, 64), "prefill_det", "dense", "none", False, "mha", False): Entry("always", None, "sm89_bwd_grad_20261225"),
    ("sdpa_bwd_sm89", (8, 9), "f16", (64, 64), "prefill_det", "dense", "none", False, "mha", True): Entry("never", None, "sm89_bwd_grad_20261225"),
    ("sdpa_bwd_sm89", (8, 9), "f16", (64, 64), "prefill_det", "dense", "window", False, "mha", False): Entry("always", None, "sm89_bwd_grad_20261225"),
    ("sdpa_bwd_sm89", (8, 9), "f16", (64, 64), "prefill_det", "dense", "window", False, "mha", True): Entry("le", 11.953, "sm89_bwd_grad_20261225", "kv_tiles"),
    ("sdpa_bwd_sm89", (8, 9), "f16", (64, 64), "prefill_det", "dense", "window_narrow", False, "gqa", False): Entry("always", None, "sm89_bwd_grad_20261225"),
    ("sdpa_bwd_sm89", (8, 9), "f16", (64, 64), "prefill_det", "dense", "window_narrow", False, "gqa", True): Entry("always", None, "sm89_bwd_grad_20261225"),
    ("sdpa_bwd_sm89", (8, 9), "f16", (64, 64), "prefill_det", "dense", "window_narrow", False, "mha", False): Entry("always", None, "sm89_bwd_grad_20261225"),
    ("sdpa_bwd_sm89", (8, 9), "f16", (64, 64), "prefill_det", "dense", "window_narrow", False, "mha", True): Entry("always", None, "sm89_bwd_grad_20261225"),
    ("sdpa_bwd_sm89_f16_d64", (8, 9), "bf16", (64, 64), "prefill", "dense", "none", False, "mha", False): Entry("always", None, "sm89_bwd_grad_20261225"),
    ("sdpa_bwd_sm89_f16_d64", (8, 9), "f16", (64, 64), "prefill", "dense", "none", False, "mha", False): Entry("le", 35.5, "sm89_bwd_grad_20261225", "cost"),
    # study sm107_d256_bwd_20261122: the sm107 row's d256 body on Rubin, bf16 non-deterministic backward, BSHD and THD, mask-free and
    # causal (top-left squares, bottom-right chunks). cuDNN 9.24.0.43 builds no backend plan for these graphs there, so the classes were
    # decided on a newer development build. Dense causal graphs are the next study's.
    ("sdpa_bwd_sm107", (10, 7), "bf16", (256, 256), "prefill", "dense", "none", False, "gqa", False): Entry("always", None, "sm107_d256_bwd_20261122"),
    ("sdpa_bwd_sm107", (10, 7), "bf16", (256, 256), "prefill", "dense", "none", False, "gqa", True): Entry("ge", 6.5, "sm107_d256_bwd_20261122", "q"),
    ("sdpa_bwd_sm107", (10, 7), "bf16", (256, 256), "prefill", "dense", "none", False, "mha", False): Entry("ge", 7.5, "sm107_d256_bwd_20261122", "kv"),
    ("sdpa_bwd_sm107", (10, 7), "bf16", (256, 256), "prefill", "dense", "none", False, "mha", True): Entry("ge", 10.5, "sm107_d256_bwd_20261122", "q"),
    ("sdpa_bwd_sm107", (10, 7), "bf16", (256, 256), "prefill", "thd", "causal_br", False, "gqa", False): Entry("always", None, "sm107_d256_bwd_20261122"),
    ("sdpa_bwd_sm107", (10, 7), "bf16", (256, 256), "prefill", "thd", "causal_br", False, "gqa", True): Entry("always", None, "sm107_d256_bwd_20261122"),
    ("sdpa_bwd_sm107", (10, 7), "bf16", (256, 256), "prefill", "thd", "causal_br", False, "mha", False): Entry("always", None, "sm107_d256_bwd_20261122"),
    ("sdpa_bwd_sm107", (10, 7), "bf16", (256, 256), "prefill", "thd", "causal_br", False, "mha", True): Entry("always", None, "sm107_d256_bwd_20261122"),
    ("sdpa_bwd_sm107", (10, 7), "bf16", (256, 256), "prefill", "thd", "none", False, "gqa", False): Entry("always", None, "sm107_d256_bwd_20261122"),
    ("sdpa_bwd_sm107", (10, 7), "bf16", (256, 256), "prefill", "thd", "none", False, "gqa", True): Entry("always", None, "sm107_d256_bwd_20261122"),
    ("sdpa_bwd_sm107", (10, 7), "bf16", (256, 256), "prefill", "thd", "none", False, "mha", False): Entry("always", None, "sm107_d256_bwd_20261122"),
    ("sdpa_bwd_sm107", (10, 7), "bf16", (256, 256), "prefill", "thd", "none", False, "mha", True): Entry("always", None, "sm107_d256_bwd_20261122"),
    ("sdpa_bwd_sm107", (10, 7), "bf16", (256, 256), "prefill", "thd_ragged", "causal_br", False, "gqa", False): Entry(
        "always", None, "sm107_d256_bwd_20261122"
    ),
    ("sdpa_bwd_sm107", (10, 7), "bf16", (256, 256), "prefill", "thd_ragged", "causal_br", False, "gqa", True): Entry("always", None, "sm107_d256_bwd_20261122"),
    ("sdpa_bwd_sm107", (10, 7), "bf16", (256, 256), "prefill", "thd_ragged", "causal_br", False, "mha", False): Entry(
        "always", None, "sm107_d256_bwd_20261122"
    ),
    ("sdpa_bwd_sm107", (10, 7), "bf16", (256, 256), "prefill", "thd_ragged", "causal_br", False, "mha", True): Entry("always", None, "sm107_d256_bwd_20261122"),
    ("sdpa_bwd_sm107", (10, 7), "bf16", (256, 256), "prefill", "thd_ragged", "none", False, "gqa", False): Entry("always", None, "sm107_d256_bwd_20261122"),
    ("sdpa_bwd_sm107", (10, 7), "bf16", (256, 256), "prefill", "thd_ragged", "none", False, "gqa", True): Entry("always", None, "sm107_d256_bwd_20261122"),
    ("sdpa_bwd_sm107", (10, 7), "bf16", (256, 256), "prefill", "thd_ragged", "none", False, "mha", False): Entry("always", None, "sm107_d256_bwd_20261122"),
    ("sdpa_bwd_sm107", (10, 7), "bf16", (256, 256), "prefill", "thd_ragged", "none", False, "mha", True): Entry("always", None, "sm107_d256_bwd_20261122"),
    # study sm107_d256_bwd_causal_v2_20261122: the dense causal classes, which failed sm107_d256_bwd_20261122's holdout off the tile, re-fit
    # with train cells at short-query chunks pooled with that study's. Off the tile, small work and few query tokens keep the backend.
    ("sdpa_bwd_sm107", (10, 7), "bf16", (256, 256), "prefill", "dense", "causal_br", False, "gqa", False): Entry(
        "always", None, "sm107_d256_bwd_causal_v2_20261122"
    ),
    ("sdpa_bwd_sm107", (10, 7), "bf16", (256, 256), "prefill", "dense", "causal_br", False, "gqa", True): Entry(
        "ge", 33.002, "sm107_d256_bwd_causal_v2_20261122"
    ),
    ("sdpa_bwd_sm107", (10, 7), "bf16", (256, 256), "prefill", "dense", "causal_br", False, "mha", False): Entry(
        "always", None, "sm107_d256_bwd_causal_v2_20261122"
    ),
    ("sdpa_bwd_sm107", (10, 7), "bf16", (256, 256), "prefill", "dense", "causal_br", False, "mha", True): Entry(
        "ge", 31.503, "sm107_d256_bwd_causal_v2_20261122", "cost", ("ge", 9.001, "q")
    ),
    # study sm90_bwd_grad_20261215 (refit of every sm90 backward entry on develop 473b09d4f2: the sm90_bwd_20261211 cases, legs and fit,
    # re-timed on H100 SXM 80GB and H200 SXM against cuDNN 9.24.0.43 and 9.30.0.26; bf16 dense BSHD squares, d64 / d128 / d192x128 / d256,
    # mask-free and top-left causal, default and deterministic, MHA and GQA groups 2-16; 640 train and 256 holdout cells, one rule per
    # class held on both boards against both builds, holdout scored once, then the nightly rows re-timed). Forty-four class sides ship, and the
    # two sm90_bwd_20261211 deterministic causal d128 MHA sides below are kept; every other sm90 backward class trails the backend.
    ("sdpa_bwd_sm90", (9, 0), "bf16", (128, 128), "prefill", "dense", "causal_br", False, "gqa", False): Entry("le", 30.792, "sm90_bwd_grad_20261215", "cost"),
    ("sdpa_bwd_sm90", (9, 0), "bf16", (128, 128), "prefill", "dense", "causal_br", False, "gqa", True): Entry("le", 11.501, "sm90_bwd_grad_20261215", "kv"),
    ("sdpa_bwd_sm90", (9, 0), "bf16", (128, 128), "prefill", "dense", "causal_br", False, "mha", False): Entry("le", 34.5, "sm90_bwd_grad_20261215", "cost"),
    ("sdpa_bwd_sm90", (9, 0), "bf16", (128, 128), "prefill", "dense", "causal_br", False, "mha", True): Entry("le", 35.006, "sm90_bwd_grad_20261215", "cost"),
    ("sdpa_bwd_sm90", (9, 0), "bf16", (128, 128), "prefill", "dense", "none", False, "mha", False): Entry("le", 32.5, "sm90_bwd_grad_20261215", "cost"),
    ("sdpa_bwd_sm90", (9, 0), "bf16", (128, 128), "prefill", "dense", "none", False, "mha", True): Entry("le", 27.017, "sm90_bwd_grad_20261215", "cost"),
    ("sdpa_bwd_sm90", (9, 0), "bf16", (192, 128), "prefill", "dense", "causal_br", False, "gqa", False): Entry("le", 35.614, "sm90_bwd_grad_20261215", "cost"),
    ("sdpa_bwd_sm90", (9, 0), "bf16", (192, 128), "prefill", "dense", "causal_br", False, "gqa", True): Entry("always", None, "sm90_bwd_grad_20261215"),
    ("sdpa_bwd_sm90", (9, 0), "bf16", (192, 128), "prefill", "dense", "causal_br", False, "mha", False): Entry("le", 37.322, "sm90_bwd_grad_20261215", "cost"),
    ("sdpa_bwd_sm90", (9, 0), "bf16", (192, 128), "prefill", "dense", "causal_br", False, "mha", True): Entry("always", None, "sm90_bwd_grad_20261215"),
    ("sdpa_bwd_sm90", (9, 0), "bf16", (192, 128), "prefill", "dense", "none", False, "gqa", False): Entry("always", None, "sm90_bwd_grad_20261215"),
    ("sdpa_bwd_sm90", (9, 0), "bf16", (192, 128), "prefill", "dense", "none", False, "gqa", True): Entry("always", None, "sm90_bwd_grad_20261215"),
    ("sdpa_bwd_sm90", (9, 0), "bf16", (192, 128), "prefill", "dense", "none", False, "mha", False): Entry("always", None, "sm90_bwd_grad_20261215"),
    ("sdpa_bwd_sm90", (9, 0), "bf16", (192, 128), "prefill", "dense", "none", False, "mha", True): Entry("always", None, "sm90_bwd_grad_20261215"),
    ("sdpa_bwd_sm90", (9, 0), "bf16", (192, 128), "prefill_det", "dense", "causal_br", False, "mha", False): Entry("ge", 9.5, "sm90_bwd_grad_20261215", "kv"),
    ("sdpa_bwd_sm90", (9, 0), "bf16", (192, 128), "prefill_det", "dense", "causal_br", False, "mha", True): Entry(
        "le", 25.336, "sm90_bwd_grad_20261215", "cost"
    ),
    ("sdpa_bwd_sm90", (9, 0), "bf16", (192, 128), "prefill_det", "dense", "none", False, "gqa", False): Entry("ge", 6.0, "sm90_bwd_grad_20261215", "kv_tiles"),
    ("sdpa_bwd_sm90", (9, 0), "bf16", (192, 128), "prefill_det", "dense", "none", False, "gqa", True): Entry("ge", 33.984, "sm90_bwd_grad_20261215", "cost"),
    ("sdpa_bwd_sm90", (9, 0), "bf16", (192, 128), "prefill_det", "dense", "none", False, "mha", False): Entry("always", None, "sm90_bwd_grad_20261215"),
    ("sdpa_bwd_sm90", (9, 0), "bf16", (192, 128), "prefill_det", "dense", "none", False, "mha", True): Entry("always", None, "sm90_bwd_grad_20261215"),
    ("sdpa_bwd_sm90", (9, 0), "bf16", (256, 256), "prefill", "dense", "causal_br", False, "mha", False): Entry("le", 36.5, "sm90_bwd_grad_20261215", "cost"),
    ("sdpa_bwd_sm90", (9, 0), "bf16", (256, 256), "prefill", "dense", "causal_br", False, "mha", True): Entry("le", 11.501, "sm90_bwd_grad_20261215", "kv"),
    ("sdpa_bwd_sm90", (9, 0), "bf16", (256, 256), "prefill", "dense", "none", False, "gqa", False): Entry("always", None, "sm90_bwd_grad_20261215"),
    ("sdpa_bwd_sm90", (9, 0), "bf16", (256, 256), "prefill", "dense", "none", False, "gqa", True): Entry("always", None, "sm90_bwd_grad_20261215"),
    ("sdpa_bwd_sm90", (9, 0), "bf16", (256, 256), "prefill", "dense", "none", False, "mha", False): Entry("always", None, "sm90_bwd_grad_20261215"),
    ("sdpa_bwd_sm90", (9, 0), "bf16", (256, 256), "prefill", "dense", "none", False, "mha", True): Entry("always", None, "sm90_bwd_grad_20261215"),
    ("sdpa_bwd_sm90", (9, 0), "bf16", (256, 256), "prefill_det", "dense", "causal_br", False, "gqa", False): Entry(
        "le", 30.792, "sm90_bwd_grad_20261215", "cost", also=("ge", 6.0, "tiles")
    ),
    ("sdpa_bwd_sm90", (9, 0), "bf16", (256, 256), "prefill_det", "dense", "causal_br", False, "gqa", True): Entry(
        "ge", 6.315, "sm90_bwd_grad_20261215", "kv_tiles"
    ),
    ("sdpa_bwd_sm90", (9, 0), "bf16", (256, 256), "prefill_det", "dense", "none", False, "mha", False): Entry("always", None, "sm90_bwd_grad_20261215"),
    ("sdpa_bwd_sm90", (9, 0), "bf16", (256, 256), "prefill_det", "dense", "none", False, "mha", True): Entry("always", None, "sm90_bwd_grad_20261215"),
    ("sdpa_bwd_sm90", (9, 0), "bf16", (64, 64), "prefill", "dense", "causal_br", False, "gqa", False): Entry("le", 9.5, "sm90_bwd_grad_20261215", "kv"),
    ("sdpa_bwd_sm90", (9, 0), "bf16", (64, 64), "prefill", "dense", "causal_br", False, "gqa", True): Entry("le", 29.96, "sm90_bwd_grad_20261215", "cost"),
    ("sdpa_bwd_sm90", (9, 0), "bf16", (64, 64), "prefill", "dense", "causal_br", False, "mha", False): Entry("le", 35.5, "sm90_bwd_grad_20261215", "cost"),
    ("sdpa_bwd_sm90", (9, 0), "bf16", (64, 64), "prefill", "dense", "causal_br", False, "mha", True): Entry("always", None, "sm90_bwd_grad_20261215"),
    ("sdpa_bwd_sm90", (9, 0), "bf16", (64, 64), "prefill", "dense", "none", False, "gqa", False): Entry("le", 34.5, "sm90_bwd_grad_20261215", "cost"),
    ("sdpa_bwd_sm90", (9, 0), "bf16", (64, 64), "prefill", "dense", "none", False, "gqa", True): Entry("le", 9.502, "sm90_bwd_grad_20261215", "kv"),
    ("sdpa_bwd_sm90", (9, 0), "bf16", (64, 64), "prefill", "dense", "none", False, "mha", False): Entry("le", 9.5, "sm90_bwd_grad_20261215", "kv"),
    ("sdpa_bwd_sm90", (9, 0), "bf16", (64, 64), "prefill", "dense", "none", False, "mha", True): Entry("le", 9.502, "sm90_bwd_grad_20261215", "kv"),
    ("sdpa_bwd_sm90", (9, 0), "bf16", (64, 64), "prefill_det", "dense", "causal_br", False, "mha", False): Entry("always", None, "sm90_bwd_grad_20261215"),
    ("sdpa_bwd_sm90", (9, 0), "bf16", (64, 64), "prefill_det", "dense", "causal_br", False, "mha", True): Entry("always", None, "sm90_bwd_grad_20261215"),
    ("sdpa_bwd_sm90", (9, 0), "bf16", (64, 64), "prefill_det", "dense", "none", False, "gqa", False): Entry("ge", 7.161, "sm90_bwd_grad_20261215", "tiles"),
    ("sdpa_bwd_sm90", (9, 0), "bf16", (64, 64), "prefill_det", "dense", "none", False, "gqa", True): Entry("ge", 25.017, "sm90_bwd_grad_20261215", "cost"),
    ("sdpa_bwd_sm90", (9, 0), "bf16", (64, 64), "prefill_det", "dense", "none", False, "mha", False): Entry("always", None, "sm90_bwd_grad_20261215"),
    ("sdpa_bwd_sm90", (9, 0), "bf16", (64, 64), "prefill_det", "dense", "none", False, "mha", True): Entry("always", None, "sm90_bwd_grad_20261215"),
    # study sm90_bwd_20261211, kept: deterministic causal d128 MHA. The sm90_bwd_grad_20261215 refit dropped this class only because its
    # off-tile rule failed that study's holdout; these incumbent rules still hold on sm90_bwd_grad_20261215's cells on both boards against
    # both builds, so they stay as they are (not a new fit).
    ("sdpa_bwd_sm90", (9, 0), "bf16", (128, 128), "prefill_det", "dense", "causal_br", False, "mha", False): Entry("le", 30.5, "sm90_bwd_20261211", "cost"),
    ("sdpa_bwd_sm90", (9, 0), "bf16", (128, 128), "prefill_det", "dense", "causal_br", False, "mha", True): Entry("le", 28.506, "sm90_bwd_20261211", "cost"),
}
