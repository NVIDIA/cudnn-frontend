# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SDPA-backward family heuristics: list each eligible engine's plan WITH the
tiles it will build, so a recorded ``(engine_id, knobs)`` pins the kernel.

``(kind, facts, offered) -> [PlanConfig]``, backend-blind and graph-blind like
``sdpa.fwd.heuristics.recommend``. The backward engines have no runner-up
candidates: every eligible row contributes exactly one entry, for ``"A"`` and
``"FALLBACK"`` alike. What the entry spells is what the lowering would pick
when handed no knobs:

- a row whose kernel takes a tile choice (``Capabilities.tile_ms`` /
  ``tile_ns`` non-empty) gets its default pair as ``TILE_M`` / ``TILE_N`` --
  the SM120 kernel's per-head-dim table, or the sole point of a fixed domain;
- the FP8 pair (``Capabilities.split_ks``) gets its default head split as
  ``SPLIT_K_SLC`` on the dense unwindowed D64 graphs that have that axis;
- a row with no tile axis lists no knobs: its geometry is not a tuning
  decision, so ``{}`` is the complete record.

Replaying the listed knobs through ``create_execution_plan`` builds the same
kernel the automatic pick builds today, and keeps building it if the default
table moves in a later release.
"""

from __future__ import annotations

from typing import Callable, Dict, Iterator, List, Optional, Tuple

import cudnn
from cudnn.engines.base import PlanConfig

from .engines import ENGINE_SPECS, EngineSpec, SdpaBwdKnobs, legal_implementations, mismatch, policy_name


def _sm120_default_tiles(facts) -> Optional[Tuple[int, int]]:
    """The SM120 f16 kernel's default (q_tile, kv_tile) for these head dims
    (``config_sm120.DEFAULT_TILES``, keyed by the padded d_qk the kernel runs at)."""
    from .config_sm120 import DEFAULT_TILES, padded_head_dims
    from .sm120_wide_contract import is_wide

    if is_wide(facts.d_qk, facts.d_v):
        return (16, 16)
    if facts.thd:
        from .sm120_thd_contract import native_tiles

        return native_tiles(int(facts.d_qk), int(facts.d_v))
    pads = padded_head_dims(int(facts.d_qk), int(facts.d_v))
    return None if pads is None else DEFAULT_TILES[pads[0]]


# Rows whose kernel resolves an unset tile from a table of its own. A row with a
# single-point tile domain needs no entry (the sole point is the default); a row
# without a tile axis needs none either. test_sdpa_bwd_heuristics guards that
# every row with a wider domain is listed here.
_DEFAULT_TILE_RESOLVERS: Dict[str, Callable[[object], Optional[Tuple[int, int]]]] = {
    "sdpa_bwd_sm120": _sm120_default_tiles,
}


def _default_split(facts) -> Optional[SdpaBwdKnobs]:
    """The FP8 pair's head split for this graph and device, or None where it has no split axis."""
    from .kernels.sm100.quantized_contract import fp8_pair_split, fp8_pair_splits_serve

    if not fp8_pair_splits_serve(facts.d_qk, facts.window_left, facts.thd) or not facts.h_kv:
        return None
    return SdpaBwdKnobs(
        split_k=fp8_pair_split(facts.b, facts.h_kv, facts.h_q // facts.h_kv, facts.s_kv, facts.causal, facts.device_sm_count, facts.batch_invariant)
    )


def default_knobs(spec: EngineSpec, facts) -> Optional[SdpaBwdKnobs]:
    """The knobs the lowering would resolve for ``facts`` when handed none:
    ``None`` for a row with no tile axis, else a complete ``SdpaBwdKnobs``."""
    caps = spec.capabilities
    if caps.split_ks:
        return _default_split(facts)
    if not caps.tile_ms and not caps.tile_ns:
        return None
    resolver = _DEFAULT_TILE_RESOLVERS.get(policy_name(spec))
    if resolver is not None:
        tiles = resolver(facts)
        if tiles is None:
            return None
        return SdpaBwdKnobs(tile_m=tiles[0], tile_n=tiles[1])
    if len(caps.tile_ms) == 1 and len(caps.tile_ns) == 1:
        return SdpaBwdKnobs(tile_m=next(iter(caps.tile_ms)), tile_n=next(iter(caps.tile_ns)))
    raise NotImplementedError(f"{spec.name} advertises a tile domain but no default-tile resolver is registered for it")


def _eligible(facts, offered: Dict[str, int]) -> Iterator[Tuple[int, EngineSpec]]:
    """(engine_id, spec) for each offered row whose capability row admits ``facts``."""
    for spec in ENGINE_SPECS:
        engine_id = offered.get(spec.name)
        if engine_id is not None and mismatch(spec.capabilities, facts, None) is None:
            yield engine_id, spec


def _placement_row(spec: EngineSpec) -> str:
    # The Ada D64 study timed the dedicated body. Its shared policy still
    # governs the generic owner and fallback order.
    if spec.name == "sdpa_bwd_sm89_f16_d64":
        return spec.name
    return policy_name(spec)


def _leads(spec: EngineSpec, facts) -> bool:
    """Whether a default row's plans go ahead of the backend's block.

    ``sdpa_bwd_sm100_d128`` (measured 2026-10-26 against cuDNN 9.28.0.38, 216 cases at 32k tokens: d64/d128, GQA
    32/8 16/2 and MHA, S 1k-16k, causal / mask-free / SWA1024, BSHD and THD at equal and half-to-full lengths): THD at
    d128 wins 0.79-0.95 (one 1.07) -> ahead; dense BSHD d128 is parity (0.93-1.27), a window loses ~2x and dense D64
    loses 1.7-2.3x -> behind the backend.  Measured on cc 10.0; cc 10.3 runs the same rule (the sm103 admission,
    2026-10-28); cc 10.7 (Rubin, admitted 2026-11-03 with the same bodies compiled for sm_107a) runs the same rule on the
    evidence of 2026-11-03 (a Rubin class node, 212 SMs, A/B/A x3 x100 both build orders): the backend offers NO plan for
    d128 THD backward on cc 10.7 with cuDNN 9.24.0.43 or 9.27.0.42, so the FROST row is the only candidate there; dense MHA d128 vs the backend's engine (9.27.0.42) is +1.6 % at 16K and inside noise at 8K = the parity band of
    the cc 10.0 rule -> dense stays behind the backend there too.

    ``sdpa_bwd_sm100_d256`` (measured 2026-10-27 on a full-power B200 against cuDNN 9.28.0.38, 108 cases at 32k tokens:
    d256 GQA 16/2, 32/4 and MHA 16/16, D192x128 MHA 16-128 heads, S 1k-16k, causal / mask-free, BSHD and THD at equal and
    half-to-full lengths): d256 wins 0.73-0.98 -> ahead, except a mask-free ragged THD declaration (declared total below
    b * S_q) at S_q >= 4096 (0.95-1.10); D192x128 loses 1.08-1.91 everywhere -> behind. Only cc 10.0 was measured, and
    deterministic / bias / dropout / window / sink graphs were not. Every other row keeps ours-first. On cc 10.3 the d256
    row's bf16 THD graphs are decided by the placement table (studies sm103_d256_bwd_v2_20261031 on the 128-key tile and
    sm103_d256_bwd_thd_offtile_20261031 off it); its dense graphs, which lost on small-work holdout cases in two studies,
    still trail the backend there.

    A measured entry in ``cudnn.sdpa.placement_table`` answers first, except where its study is in :data:`SQUARE_ONLY_STUDIES`
    and the graph is not a full-length square, or in :data:`CAUSAL_WINDOW_ONLY_STUDIES` and its window has no causal right bound;
    the rules above decide every other graph."""
    from cudnn.sdpa import placement_table

    name = policy_name(spec)
    row = _placement_row(spec)
    measured = placement_table.lookup(row, facts)
    entry = placement_table.matched_entry(row, facts) if measured is not None else None
    if entry is not None and (
        entry.study.startswith(SQUARE_ONLY_STUDIES) and (facts.s_q != facts.s_kv or _runtime_lengths(facts)) or _untimed_window(entry, facts)
    ):
        measured = None
    if measured is not None:
        return measured
    if name == "sdpa_bwd_sm100_d128":
        return facts.device_cc in D128_LEAD_CCS and facts.thd and facts.window_left is None and (facts.d_qk, facts.d_v) == (128, 128)
    if name == "sdpa_bwd_sm100_d256":
        return _d256_leads(facts)
    if name in SM100_QUANTIZED_ROWS:
        return _sm100_quantized_leads(facts)
    return name not in TRAIL_ONLY_ROWS


TRAIL_ONLY_ROWS = frozenset(
    {
        "sdpa_bwd_sm80",
        "sdpa_bwd_sm89",
        "sdpa_bwd_sm120",
        "sdpa_bwd_sm107",
        "sdpa_bwd_sm107_d512",
        "sdpa_bwd_sm100_mxfp8",
        "sdpa_bwd_sm100_d192_fp8",
        "sdpa_bwd_sm100_d128_fp8",
        "sdpa_bwd_sm107_fp8",
        "sdpa_bwd_sm107_mxfp8",
        "sdpa_bwd_sm107_d192",
        "sdpa_bwd_sm107_d256_envelope",
        "sdpa_bwd_sm90",
        "sdpa_bwd_sm100_d256_fp8",
        "sdpa_bwd_sm90_f16_two_subgroup",
        "sdpa_bwd_sm100_f16_two_subgroup",
        "sdpa_bwd_d512_fp8",
        "sdpa_bwd_d512_mxfp8",
        "sdpa_bwd_sm120_fp8",
        "sdpa_bwd_sm120_mxfp8",
    }
)
"""Default-offered rows with no hand-written lead shard: ranked after the backend's block, so they serve a graph only when the
backend declines it (a correctness fallback, not a performance claim) -- except where a measured ``placement_table`` entry
leads the graph's class (:func:`_measured_lead`) or the graph is in the quantized lead box (:func:`_sm100_quantized_leads`)."""


SQUARE_ONLY_STUDIES = ("sm120_bwd_", "sm120_det_bwd_", "sm80_det_bwd_", "sm90_bwd_", "b200_d128_gqa_bwd_", "sm80_bwd_grad_", "sm89_bwd_grad_")
"""Study name prefixes whose train and holdout timed square graphs only. ``class_key`` excludes squareness (Rule S12: a feature the key does not
hold), so a non-square graph that one of their entries answers for keeps trailing. A100 under a left window: every square holdout case ran faster
than the backend, while q < kv ran up to 1.45x slower in the same classes (b12 40/8 d64 q128 kv8960, 7.0 vs 4.8 ms). RTX 5090 (cc 12.0): the
studies timed s_q == s_kv only, and an earlier single-timing sweep had 2 of 200 non-square d64 / d128 cases above 1.05 of the backend. The GB10
(cc 12.1) studies are not listed: their entries keep answering for non-square graphs as merged."""


CAUSAL_WINDOW_ONLY_STUDIES = ("sm80_det_bwd_", "sm80_bwd_grad_", "sm89_bwd_grad_", "sm100_det_bwd_", "sm120_bwd_", "sm120_det_bwd_", "sm121_bwd_")
"""Study name prefixes whose windowed cases all had a causal right bound. ``class_key`` files a left-only window (future keys
visible) under the same ``window`` mask, so such a graph that one of their entries answers for keeps trailing."""


def _untimed_window(entry, facts) -> bool:
    return entry.study.startswith(CAUSAL_WINDOW_ONLY_STUDIES) and facts.window_left is not None and not facts.causal


def _measured_lead(spec: EngineSpec, facts) -> bool:
    """A trail-only row whose class a ``placement_table`` study measured as a lead goes ahead of the backend like any row. A
    BSHD graph with runtime lengths (a padding mask, or ``seq_len_q`` without one) keeps trailing: ``class_key`` files it with
    the full-length graphs its class's study timed and does not see the lengths. A THD graph keys ``thd`` / ``thd_ragged``,
    classes only a study that timed THD graphs answers, so it follows its entry. A non-square graph whose entry comes from a
    study in :data:`SQUARE_ONLY_STUDIES` keeps trailing too, as does a window without a causal right bound whose entry comes from
    a study in :data:`CAUSAL_WINDOW_ONLY_STUDIES`."""
    from cudnn.sdpa import placement_table

    name = _placement_row(spec)
    entry = placement_table.matched_entry(name, facts)
    if entry is not None and (facts.s_q != facts.s_kv and entry.study.startswith(SQUARE_ONLY_STUDIES) or _untimed_window(entry, facts)):
        return False
    return not _runtime_lengths(facts) and placement_table.lookup(name, facts) is True


def _runtime_lengths(facts) -> bool:
    """A BSHD graph whose live lengths are runtime values (a padding mask, or ``seq_len_q`` without one)."""
    return bool((facts.padded and not facts.thd) or facts.seq_q_trim)


SM100_QUANTIZED_ROWS = ("sdpa_bwd_sm100_d128_fp8", "sdpa_bwd_sm100_mxfp8")


def _sm100_quantized_leads(facts) -> bool:
    """The measured lead box of the SM100 / SM103 per-tensor FP8 and MXFP8 backward rows (study sm100_fp8_bwd_default_v2_20261201):
    square, full-length graphs in the classes where FROST led the backend on two holdouts. Inside it: a sliding window with
    GQA (D64 / D128), or with FP8 at D64; causal GQA D128 for MXFP8, and on cc 10.0 for FP8. Every other graph trails the
    backend, including D64 without a window (parity), tile-aligned D128 MHA and D128 without a mask. Only the measured
    gradient dtypes lead: E4M3 for the per-tensor FP8 row, BF16 for MXFP8. A deterministic per-tensor FP8 graph trails
    except unwindowed D64 GQA on cc 10.0. Off the 128-key tile the box widens (:func:`_sm100_quantized_off_tile_leads`), and on cc 10.0 so does
    unwindowed D64 GQA with the per-tensor FP8 row (:func:`_sm100_fp8_d64_gqa_leads`)."""
    if _sm100_fp8_d64_gqa_leads(facts):
        return True
    if facts.device_cc not in ((10, 0), (10, 3)) or facts.s_q != facts.s_kv or facts.padded or facts.seq_q_trim:
        return False
    if facts.is_fp8 and facts.deterministic:
        return False
    if (facts.d_qk, facts.d_v) not in ((64, 64), (128, 128)) or facts.right_band_widening:
        return False
    if facts.dtype_o != (cudnn.data_type.FP8_E4M3 if facts.is_fp8 else cudnn.data_type.BFLOAT16):
        return False
    gqa = facts.h_q != facts.h_kv
    if facts.window_left is not None:
        box = gqa or (facts.d_qk == 64 and facts.is_fp8)
    else:
        box = facts.d_qk == 128 and facts.causal and gqa and (facts.is_mxfp8 or facts.device_cc == (10, 0))
    return box or (facts.s_q % 128 != 0 and _sm100_quantized_off_tile_leads(facts, gqa))


SM100_FP8_D64_GQA_HALF_GRAD_LEADS = {
    # S_kv off the 128-key tile -> conditions on placement_table.FEATURES that must all hold (mask-free graphs only)
    False: (("le", 8.5, "q"), ("ge", 6.5, "tiles")),
    True: (("ge", 6.533, "kv_tiles"),),
}

SM100_FP8_D64_GQA_PAIR_MAX_KV_TILES = {
    # (deterministic, causal) -> the most 128-key tiles at which the pair, at its default head split, leads (study
    # sm100_fp8_pair_split_20261222). Without determinism this box covers FP16 gradients only.
    (True, True): 48,
    (True, False): 17,
    (False, True): 24,
    (False, False): 8,
}


def _sm100_fp8_d64_gqa_leads(facts) -> bool:
    """Unwindowed D64 GQA on the per-tensor FP8 row, cc 10.0 (studies sm100_bwd_pair_unspec_20261217 and
    sm100_fp8_pair_split_20261222, B200 against cuDNN 9.24.0.43, and 9.30.0.26 for the first). Without a determinism request
    and with E4M3 gradients the row's accumulation body leads on causal squares (S_q == S_kv) and on mask-free graphs with
    S_kv >= S_q. The pair serves deterministic requests and FP16 gradients; it leads up to the key-tile counts in
    SM100_FP8_D64_GQA_PAIR_MAX_KV_TILES, and FP16-gradient mask-free graphs also lead where the conditions hold.
    placement_table keys no FP8 class, hence the hand-written conditions."""
    if not facts.is_fp8 or facts.device_cc != (10, 0) or facts.thd or facts.padded or facts.seq_q_trim:
        return False
    if (facts.d_qk, facts.d_v) != (64, 64) or facts.h_q == facts.h_kv or facts.window_left is not None or facts.right_band_widening:
        return False
    if facts.s_q != facts.s_kv if facts.causal else facts.s_kv < facts.s_q:
        return False
    if not facts.deterministic and facts.dtype_o == cudnn.data_type.FP8_E4M3:
        return True
    if not facts.deterministic and facts.dtype_o != cudnn.data_type.HALF:
        return False
    if (facts.s_kv + 127) // 128 <= SM100_FP8_D64_GQA_PAIR_MAX_KV_TILES[(facts.deterministic, facts.causal)]:
        return True
    if facts.deterministic or facts.causal:
        return False
    from cudnn.sdpa import placement_table

    conditions = SM100_FP8_D64_GQA_HALF_GRAD_LEADS[facts.s_kv % 128 != 0]
    return all(placement_table._holds(d, t, feature, facts) for d, t, feature in conditions)


def _sm100_quantized_off_tile_leads(facts, gqa: bool) -> bool:
    """Classes of the quantized box's graphs that lead only when S is not a multiple of 128 (study
    sm100_fp8_bwd_offtile_20261201): the backend's partial last key tile costs it more than FROST. Every timed class leads
    except mask-free GQA with MXFP8. Untimed: a window at D128 without GQA, and deterministic D64 without a window."""
    if facts.window_left is not None:
        return facts.d_qk == 64
    if facts.deterministic and facts.d_qk == 64:
        return False
    return not (facts.is_mxfp8 and gqa and not facts.causal)


def _lifted(spec: EngineSpec, facts) -> bool:
    """A trail-only row that leads this graph: a measured ``placement_table`` class or the quantized lead box."""
    return _measured_lead(spec, facts) or (policy_name(spec) in SM100_QUANTIZED_ROWS and _sm100_quantized_leads(facts))


D128_LEAD_CCS = ((10, 0), (10, 3), (10, 7))
"""The parts where ``sdpa_bwd_sm100_d128``'s lead box (unwindowed d128 THD) applies: cc 10.0 measured (2026-10-26), cc 10.3
carried with the sm103 admission, cc 10.7 measured 2026-11-03 on a Rubin class node -- the backend serves no d128 THD backward
plan there (cuDNN 9.24.0.43 and 9.27.0.42), so the FROST row is the only candidate in the box; its dense d128 graphs read
parity against the backend (+1.6 % at 16K, noise at 8K) and trail, as on cc 10.0."""


SM100_D256_BWD_RAGGED_MASKFREE_MAX_S_Q = 4095  # mask-free ragged THD d256 past this length: 0.95-1.10 of the backend

SM100_D256_CAPACITY_MIN_B = 4


def thd_capacity_shaped(facts, min_b: int) -> bool:
    """A THD graph whose per-sequence extent S_q spans the whole declared token total, over at least ``min_b`` sequences
    (TransformerEngine's backward declares B a bucket of 32 and S_q the token capacity). The d256 backward's grids follow
    B x S_q, not the packed totals, so its lead box leaves such graphs to the backend. (The d128 backward sizes its grids by
    the packed totals and keeps them.)"""
    total = facts.max_total_seq_len_q
    return bool(facts.thd and total is not None and facts.s_q >= int(total) and facts.b >= min_b)


def _d256_leads(facts) -> bool:
    """The measured d256 lead box for ``sdpa_bwd_sm100_d256`` (see :func:`_leads`)."""
    if (facts.d_qk, facts.d_v) != (256, 256) or facts.device_cc != (10, 0):
        return False
    if facts.deterministic or facts.has_bias or facts.has_dropout or facts.has_sink or facts.window_left is not None:
        return False
    if thd_capacity_shaped(facts, SM100_D256_CAPACITY_MIN_B):
        return False
    ragged = facts.thd and facts.max_total_seq_len_q is not None and facts.max_total_seq_len_q < facts.b * facts.s_q
    return not (ragged and not facts.causal and facts.s_q > SM100_D256_BWD_RAGGED_MASKFREE_MAX_S_Q)


def propose(kind: str, facts, offered: Dict[str, int]) -> List[PlanConfig]:
    """The manifest hook: :func:`recommend`'s plans, the backend's block placed after the rows that lead
    (:func:`_leads`) and before the rest. ``CUDNN_FRONTEND_ENABLE_FROST_ENGINES`` set keeps ours first everywhere."""
    ours = recommend(kind, facts, offered)
    from cudnn.engines.manifest import opt_in_engines_enabled

    if not ours or opt_in_engines_enabled():
        return ours
    from cudnn.engines.heuristics import BACKEND, LAST_RESORT

    spec_of = {offered[s.name]: s for s in ENGINE_SPECS if s.name in offered}
    last = [p for p in ours if policy_name(spec_of[p.engine_id]) in TRAIL_ONLY_ROWS and not _lifted(spec_of[p.engine_id], facts)]
    lead = [p for p in ours if p not in last and _leads(spec_of[p.engine_id], facts)]
    trail = [p for p in ours if p not in last and p not in lead]
    if last:
        return lead + [BACKEND] + trail + [LAST_RESORT] + last
    return lead + [BACKEND] + trail if trail else lead


def _lists_last(spec: EngineSpec, facts) -> int:
    """Rows listed after the other eligible rows: the d192 half row on a dense graph, where the d256 row's native
    192/128 geometry serves the same declaration, and the d256 row on a head pair below its native geometries, which
    the rows native to that pair serve first. The SM80 body compiled for a later part lists after all of them."""
    name = policy_name(spec)
    if name in ("sdpa_bwd_sm90_f16_two_subgroup", "sdpa_bwd_sm100_f16_two_subgroup"):
        return 2
    if name == "sdpa_bwd_sm100_d256":
        return (facts.d_qk, facts.d_v) not in ((256, 256), (192, 128))
    if name == "sdpa_bwd_sm107_d256_envelope":
        return True  # every pair it serves is below the native geometries
    return name == "sdpa_bwd_sm100_d192" and not facts.thd


def _default_rank(spec: EngineSpec, facts) -> int:
    """An explicit engine's place among its row's legal bodies for ``facts`` (0 = the row's default)."""
    legal = legal_implementations(spec.capabilities, facts)
    return legal.index(spec.capabilities.implementation) if spec.capabilities.implementation in legal else 0


def recommend(kind: str, facts, offered: Dict[str, int]) -> List[PlanConfig]:
    """One complete entry per eligible engine, in ``ENGINE_SPECS`` order except for :func:`_lists_last` and, among
    owners legal for the same graph, the row's default first; ``kind`` does not change the answer (no runner-up
    candidates to thin out)."""
    out: List[Tuple[EngineSpec, PlanConfig]] = []
    for engine_id, spec in _eligible(facts, offered):
        knobs = default_knobs(spec, facts)
        if knobs is None or mismatch(spec.capabilities, facts, knobs) is None:
            out.append((spec, PlanConfig(engine_id, knobs)))
    row_position = {}
    for position, spec in enumerate(ENGINE_SPECS):
        row_position.setdefault(policy_name(spec), position)
    out.sort(key=lambda entry: (_lists_last(entry[0], facts), row_position[policy_name(entry[0])], _default_rank(entry[0], facts)))
    return [plan for _, plan in out]
