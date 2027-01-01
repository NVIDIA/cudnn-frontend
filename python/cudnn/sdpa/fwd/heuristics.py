# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The SDPA-forward family's proposals: which cells, with which knob sets.

:func:`recommend` is the family's ENTIRE heuristic surface — the PURE core:
``(kind, facts, offered) -> [PlanConfig]``. Backend-blind, graph-blind,
import-light. For every offered cell whose capability row admits the facts,
the cell's rule emits an ORDERED list of COMPLETE knob assignments (every
axis the row declares a domain for carries a concrete value; ``None`` only on
undeclared axes), each re-validated through ``mismatch(caps, facts, knobs)``
— a set is honored or never listed. The same engine appears once per
surviving set. Standalone callers (wrappers, autotuners) invoke this directly
with a hand-built :class:`~cudnn.sdpa.graph_analyzer.SdpaGraphFacts`; nothing
here touches the backend, a graph object, or heuristic modes.

``kind`` is ``"A"`` (candidates worth timing, best guess first, runners-up
behind for a caller that autotunes) or ``"FALLBACK"`` (the config expected to
build where A's choice may not — nothing chosen for speed).

Everything else about the final list — mode blocks, the backend's entries,
the delegating entry, dedup, the mode strip — is PLACEMENT and lives once in
``engines/heuristics._assemble``. The one placement opinion this family holds
is WHERE the backend's block goes, and :func:`propose` (the manifest hook)
states it per measured shard through ``placement.place``: ours first where
FROST is timed ahead of the backend, the backend's block first where it is
not. With ``CUDNN_FRONTEND_ENABLE_FROST_ENGINES`` set the caller asked for
FROST and ours lead everywhere.

Cross-ENGINE order within a proposal batch is ``ENGINE_SPECS`` declaration
order. Today that is unambiguous in practice — co-eligible cells are the
envelope-overlap family, which all lower to the same kernel — and the seam
for a real ranking, when one is measured, is a score stage here in
:func:`recommend`, not a new layer.

To add a rule for a cell: write a generator (:func:`_sm120_tiles` is the
worked example), register the cell in ``_TILE_RULE_CELLS`` (or grow a new
axis via the five-part checklist in ``engines.py``), put the measurement in
the commit. A cell with no rule runs its row's sole point per axis, which is
the honest answer while nobody has timed it.
"""

from __future__ import annotations

import contextlib
import sys
import threading
from dataclasses import replace
from math import gcd
from typing import Dict, Iterator, List, NamedTuple, Optional, Tuple

import cudnn

from cudnn.engines.base import PlanConfig
from .implementation_selection import select_sm107_d512_geometry
from cudnn.frost.tile_dsl.constants import (
    DECODE_COMBINE_LEAN_GROUP,
    DECODE_COMBINE_MAX_LEAN_BLOCKS,
    DTYPE_BF16,
    DTYPE_E4M3,
    DTYPE_E5M2,
    DTYPE_FP16,
    SCHED_LPT,
    SCHED_LPT_L2,
    SCHED_NATURAL,
)
from cudnn.sdpa.fwd import config_sm80 as _sm80_config
from cudnn.sdpa.fwd.config_sm90 import d128_causal_route as _sm90_d128_causal_route, pack_group as sm90_pack_group
from cudnn.sdpa.fwd.config_swap_ab import BI_GATHER_PAGES
from cudnn.sdpa.fwd.kernels.sm90.decode_fp8 import contract as _sm90_decode_fp8
from cudnn.sdpa.fwd.kernels.sm107.d128_f16_multi_q import contract as _sm107_multi_q
from cudnn.sdpa.fwd.config_sm100 import (
    d256_mxfp8_pair_leg,
    FP8_DUAL_KV_STREAM_MAX_ROWS,
    fp8_dual_kv_stream_routed,
    TemplateParams as Sm100TemplateParams,
    cga_tile_m,
    cga_ctas,
    d192_square_br_as_tl,
    d256_square_br_as_tl,
    decode_d256_q_tile,
    decode_d256_q_units,
    pack_gqa_group_size,
    pack_gqa_supported,
    supports_paged_d256_pack_gqa,
    supports_paged_prefill_cga1,
    supports_quantized_split_sink,
)
from cudnn.sdpa.fwd.sparse_tile_rules import (
    LEAN_SPARSE_MAX_SUB_TILES_PER_CTA,
    LEAN_SPARSE_SERVED_MAX_S_Q,
    LEAN_SPARSE_TOPK_MIN,
    lean_sparse_n_sub,
    lean_sparse_split,
)
from cudnn.sdpa.fwd.config_sm107 import (
    sm107_bias_auto_cga,
    sm107_pair_item_active,
    sm107_tile_n_pick,
    supports_native_d64_pack,
)
from cudnn.sdpa.fwd import config_sm107 as _config_sm107
from cudnn.sdpa.fwd.config_sm100 import SM100_BIAS_D_SHAPES, sm100_bias_auto_cga, sm100_tile_n_pick
from cudnn.sdpa.fwd.config_sm120 import (
    D256_FLAVOR as _SM120_D256_FLAVOR,
    D512_FLAVOR,
    DECODE_Q_TILES as _SM120_DECODE_Q_TILES,
    FP8_HEAD_TILE_GRANULE,
    GENERAL_HEAD_TILE_MAX as _SM120_GENERAL_HEAD_TILE_MAX,
    HEAD_TILE_GRANULE,
    SMEM_CAPACITY_BYTES,
    WIDE_F16_FLAVORS as _SM120_WIDE_F16_FLAVORS,
    decode_kv_stage as _sm120_decode_kv_stage,
    decode_stage_bytes as _sm120_decode_stage_bytes,
    head_tiles,
    is_decode_tile as _sm120_is_decode_tile,
    kv_tile_preference,
    pick_flavor,
    smem_bytes,
    tile_domain,
)
from cudnn.sdpa.fwd.engines import (
    LIVE_S_Q_SPLIT_OWNERS,
    device_split_domain,
    unbounded_override_split,
    select_sm107_half_geometry,
    sm100_legacy_policy_spec,
    ENGINE_SPECS,
    Capabilities,
    EngineSpec,
    SdpaFwdKnobs,
    paged_thd_split_domain,
    packed_thd_split,
    thd_split_domain,
    sm90_paged_thd_domain,
    sm120_thd_split_domain,
    sm80_thd_split_domain,
    _selected_d_shape,
    _synth_kv_padding,
    _thd_decode_leg,
    d256_decode_tile_selected,
    _facts_decode_form_kw,
    d256_wide_decode_launch_for_facts,
    decode_d256_q_tile_for_row,
    effective_cgas,
    effective_sched_policies,
    effective_tile_ms,
    launch_grid_mismatch,
    mismatch,
    pack_gqa_partial,
    pack_gqa_requires_divisible,
    rubin_dense_d128_shared_leg,
    sm100_nonpaged_d128_thd_single_cta_leg,
    sm120_decode_tile,
    sm90_packs_whole_group,
)

# Cells whose (tile_m, tile_n) choice _sm120_tiles makes.
_TILE_RULE_CELLS = frozenset({"sdpa_fwd_prefill_sm120", "sdpa_fwd_prefill_sm120_fp8", "sdpa_fwd_prefill_sm120_mxfp8"})

# Cap on complete knob sets emitted per engine per kind. The combiner grows
# Σ|axis runners|, never the cartesian product; this bound keeps the plan list
# legible and an autotune-ALL pass affordable even as axes accumulate.
_MAX_SETS_PER_ENGINE = 6

# The causal-balancing budget for the CLC/static LPT_L2 policy on SM100/SM120:
# LPT_L2's block-cyclic head grouping only pays when ONE head's K+V working set
# can actually stay L2-resident.
_SM100_L2_BUDGET_BYTES = 50 * 1024 * 1024
# Below this per-head K+V footprint the SM100 d128 / d64 f16 and per-tensor FP8
# causal walks take plain LPT (see _sched_points): 8 MiB sits between the measured
# S=8K bf16 (4 MiB, LPT ahead) and S=32K bf16 (16 MiB, LPT_L2 ahead) points.
_SM100_D128_LPT_L2_MIN_BYTES = 8 * 1024 * 1024
# Per-KV-head K+V footprint below which the quantized d128 GQA causal arm of the 107 line proposes plain LPT first.
_SM107_QUANT_D128_GQA_LPT_MAX_HEAD_BYTES = 2 * 1024 * 1024
# Rubin, causal, NO GQA (h_q == h_kv): the LPT-vs-NATURAL crossover in grid WAVES
# (work items per persistent 2-CTA cluster).  Perf node, kernel-level, d192x128
# FP8 H128 causal, NATURAL = 1.00: LPT 1.00 / 1.16 / 0.93 / 0.87 / 0.92 and
# LPT_L2 0.90 / - / 1.00 / - / 0.99 at S = 2K / 4K / 8K / 16K / 32K, i.e. LPT
# pays at 10-19 waves and costs from 39 waves on, LPT_L2 never pays there.
# 256 = the 2-CTA flavors' q rows per cluster; measured on the 212-SM part (106 clusters).
_SM107_CGA_Q_ROWS = 256
_SM107_MEASURED_SMS = 212
_SM107_NO_GQA_LPT_MAX_WAVES = 8
# Rubin half THD causal prefill on the d128 flavor without packing: LPT ahead of NATURAL up to ~10 waves (9.48 and 11.85
# measured; 311 FI-path cells, ragged and paged, 2026-11-01). d256 measured mixed from 5 waves on and keeps NATURAL.
_SM107_THD_LPT_MAX_WAVES = 10
# SM100 d192x128 f16/bf16 causal without GQA (h_q == h_kv): plain LPT up to this many grid waves of 512-row 2-CTA
# pair units (one unit per persistent cluster); above it the L2-grouped LPT walk, except
# on cc 10.3 with more (batch, head) K/V streams than SMs, where the natural walk stays.
_SM100_D192_PAIR_ROWS = 512
_SM100_MEASURED_SMS = 148
_SM100_D192_LPT_MAX_WAVES = 12
# GB10 (cc 12.1): its SM count, the fallback where the graph facts carry none (the causal NATURAL rule in _sched_points).
_SM121_MEASURED_SMS = 48
# The SM90 D128 causal route's CTA count where the facts carry no device (a host without CUDA): an H100 SXM's SM count,
# the board the route was measured on (config_sm90.D128_ROUTE_MAX_L).
_SM90_MEASURED_SMS = 132
# api_dsl's call-time switches that decide whether a causal D128 plan runs the walk's record, at the values api_dsl
# ships them with: _sm90_d128_causal_walks reads the module's own once it is loaded.
_SM90_D128_SHIPPED_SWITCHES = (
    ("D128_INTRA_WG_OVERLAP", True),
    ("D128_PERSISTENT", True),
    ("D128_PERSISTENT_CAUSAL_WALK", 2),
    ("D128_CAUSAL_WALK_ROUTE", True),
)
# cc 10.7 half, the shared d128 DECODE tile (sm100/d128_f16_single_q/kernel.py compiled for sm_107a, issue #1472) carrying a
# packed GQA group: plain LPT leads NATURAL from a 2k cache on.  MEASURED on a 216-SM cc 10.7 board (cuDNN 9.26.0.51
# and 9.27.0.28, CUDA-graph replay, kernel time, every plan of the unified list timed round-robin; the dense sink decode /
# verify tables, bottom-right causal, no window): LPT / NATURAL median 0.989 over 224 (cell, policy) pairs at KV 2k-16k
# (LPT more than 3 % ahead in 58, NATURAL in 1), 0.944 at 32k (8 pairs; b1 / b4 64/8 q1 / q8: 153 -> 135 us), parity
# below 2k (26 pairs, median 1.000, 4 past 3 % each way; b8 64/8 q1 KV 1k 9.3 -> 13.1 us) and NATURAL under a sliding
# window (GPT-OSS d64 SWA128: 1.05-1.16).  Per-cell exceptions exist both ways (b8 32/4 q8 KV 2k: LPT 1.32x slower;
# b32 32/8 q8 KV 8k f16: 0.80x), so the other policy stays listed as the runner.  The unpacked (MHA) decode tile
# measured parity (b128 64/8 unpacked 0.997-1.025) and keeps the Rubin no-GQA wave rule.
_SM107_DECODE_TILE_LPT_MIN_KV = 2048
# cc 10.7 D128 nonpaged THD split: the shortest cache it is proposed for (the SM100 line keeps 2048; 1024-token caches
# lost up to 1.29x warm), and below 2048 the cache must hold this many query rows' worth (Q256 over 1-2k caches lost up
# to 1.39x to the backend).
_SM107_THD_SPLIT_MIN_KV = 1280
_SM107_THD_SPLIT_SHORT_KV_RATIO = 12
# Dense d128 half past one decode tile: one cga2 wave (512-row clusters on SMs / 2 slots) costs this many single-CTA
# decode-tile waves (128-row CTAs on every SM); the narrower tile leads while its grid quantizes into no more than that.
# Fit on cc 10.7 (216 SMs) and B300 (148 SMs) bottom-right causal prefill / chunk cells (issue #1518).
_D128_CGA2_WAVE_COST = 1.6
# ... below this cache: past it the cga2 pair's shared K/V reads win (B200 / cc 10.7 chunks at 32k-128k KV ran 0.86-0.97
# on the decode tile without it; with it the 68 changed first plans run 0.98x or faster).
_D128_CGA1_MAX_KV = 16384

# The SM80 kernels' L2 grouping budget is a per-flavor MiB table fed to the
# template (sched_l2_mib); the adapter owns that table. For POINT ORDERING all
# that matters here is that SM80's measured primary for causal is LPT_L2.


# ---------------------------------------------------------------------------
# axis generators — each returns an ORDERED candidate list, best first
# ---------------------------------------------------------------------------


def _sole(values):
    """The only value on an axis, or None where the row declares no domain."""
    return next(iter(values)) if len(values) == 1 else None


def _ceil_div(a: int, b: int) -> int:
    return -(-a // b)


# --- KV split (see choose_split_kv) ----------------------------------------
# A split thinner than this is prologue/epilogue dominated.
_SPLIT_KV_MIN_TILES = 2
# What a CTA-tile costs beyond its KV loop (Q load, prologue, epilogue), in
# units of one KV tile. Empirical: re-measure if the per-tile fixed cost moves.
_SPLIT_KV_CTA_COST = 21.0
# What ONE split's partials cost the combine pass, per wave of combine blocks,
# in units of one KV tile of main-kernel work. The combine's own occupancy
# (blocks/SM of sm100/split_combine) is ABSORBED into this coefficient: it is
# one fixed kernel, so blocks/SM is a constant, and folding it in keeps a
# cuOccupancy query -- which would need a compiled CUfunction -- off the
# planning path. Empirical: re-measure if sm100/split_combine changes.
#
# Re-measured for the fp32 partials the SM100 split kernels now write (was 0.2,
# fitted when partials were half). Widening them turned out to cost the combine
# almost nothing -- 1.05x on a 148-row x 512-split sweep, because the pass is
# not purely bandwidth-bound -- so the move is NOT a consequence of the extra
# bytes. It corrects a coefficient that was too large for the shapes this model
# is asked about: the split kernel also stopped staging O through SMEM and TMA,
# which made splitting cheaper on the main-kernel side.
#
# Two independent fits agree. Timing the combine directly against one KV tile of
# main-kernel work, with the partials large enough to live in HBM rather than
# L2, gives 0.037 (f16) / 0.039 (f32). Minimising regret over the end-to-end
# sweep in test_split_kv_heuristic._B300_FIT gives an optimum PLATEAU of
# [0.04, 0.155] -- every value in it makes the same 12 choices. 0.1 is that
# plateau's midpoint, so it is the value furthest from flipping either way.
_SPLIT_KV_COMBINE_COST = 0.1
# What ONE partial costs a combine block that has nothing to hide behind, in
# units of one KV tile of main-kernel work. sm100/split_combine runs one block
# per output row and walks the split axis three times per block with a
# dependent global load per step (``unroll=1``), so a block is a latency chain
# ~3 s loads long. The per-WAVE coefficient above absorbed the blocks/SM that
# overlap such chains -- which presumes enough rows to fill them. A launch with
# FEWER rows than the machine holds at once (decode: S_q * H_q * B in the tens
# or hundreds, at most one block per SM) overlaps nothing, and its one round
# costs what a lone block costs however the wave count reads. Measured on B200
# (d128 bf16 paged, kernel time along a split ladder whose grid stays inside
# one wave, so only the loop and combine terms move): 0.60 us per partial
# against 1.69 us per KV tile at b=1 h=64/4 S_q=1 S_kv=32k (splits 8/16/32:
# 69.5/47.2/43.2 us) and 0.64 against 1.86 us at b=1 h=16/2 (splits 16/32/64:
# 44.5/39.8/52.7 us) -- 0.35 and 0.34 KV tiles. The floor and the per-wave
# price meet at 3.5 combine waves (~520 rows on 148 SMs); the fitted sweep
# (_B300_FIT) starts at 2048 rows, so the floor moves none of its choices.
_SPLIT_KV_COMBINE_FLOOR = 0.35
# SM120 (RTX PRO 6000, 188 SMs): a lone CTA walks a KV tile in ~3.7 us at d128, so thinner splits keep
# paying and a partial costs ~0.05 tile. Fitted on a 161-case decode split ladder (2026-10-08): mean
# regret 5.3% -> 0.5%, worst 43% -> 21%; any floor in [0.02, 0.1] makes the same choices.
_SM120_SPLIT_KV_MIN_TILES = 1
_SM120_SPLIT_KV_COMBINE_FLOOR = 0.1
# SM120 paged THD prefill on the general tile (_sm120_paged_thd_split): a CTA costs about one KV tile beyond its loop and a partial
# about 0.02, so the launch splits until one wave is full. 3 and 6 fill it where 4 and 8 spill a tail wave. The forced ladder
# (study sm120_paged_thd_split_20261210) ran splits up to 16 on launches up to 1.4 waves deep; deeper launches keep the constants above.
_SM120_PAGED_THD_SPLIT_MAX_WAVES = 1.5
_SM120_PAGED_THD_SPLIT = dict(min_tiles=1, cta_cost=1.0, combine_cost=0.02, combine_floor=0.02, candidates=[1, 2, 3, 4, 6, 8, 16])
# The D256 template splits bottom-right causal launches from this many keys (the timed envelope; study
# sm120_paged_thd_d256_split_20261223) ...
_SM120_PAGED_THD_D256_SPLIT_MIN_KV = 4096
# ... and not one of at most one wave whose KV heads (b * h_kv) alone occupy more than this share of the SMs: that launch is bound by
# K/V bandwidth, and the split ran up to 1.09x slower.
_SM120_PAGED_THD_D256_UNSPLIT_KV_SHARE = 0.5
# SM120 THD prefill packs GQA by default up to this many query tokens (packing shares each K/V tile across the group) ...
_SM120_THD_PACK_MAX_SQ = 64
# ... once the packed launch has this many 128-row units. A smaller launch packs only over paged K/V, where the KV split
# refills the machine; unsplit, it idles either way.
_SM120_THD_PACK_MIN_UNITS = 64
# Paged D128 MTP / verify off the decode tile (placement_table._sm120_paged_body): up to this many packed 128-row units the packed
# KV split leads, on the smallest tile that holds the packed rows (study sm120_paged_body_split_20261223).
_SM120_PAGED_BODY_SPLIT_MAX_UNITS = 64
# ... and, for packed rows the decode tile holds, from this cache length (the study's shortest); a shorter cache keeps the decode tile.
_SM120_PAGED_MTP_OFF_DECODE_MIN_KV = 1024
# SM120 THD over paged KV, wide D_v < D_qk heads: the query length up to which the 64-row tile holds every query (_sm120_prefers_tile_m_64).
_SM120_THD_WIDE_SHORT_TILE_M = 64
# SM120 half dense MHA prefill (_sm120_priced_tiles): choose_split_kv prices every (tile, split) of the general tile and the
# cheapest leads. Prices are in the time of one 128 x 128 KV tile; a CTA costs nothing beyond its KV loop.
_SM120_KV_TILE_PRICE = {(64, 64): 0.31, (64, 128): 0.57, (128, 64): 0.52, (128, 128): 1.0}
_SM120_COMBINE_LAUNCH = 0.2
_SM120_COMBINE_PER_PARTIAL = 0.02
# (D_qk, D_v) widths that take it: the general tile's D_v < D_qk pairs the study timed; padded widths run other bodies.
_SM120_THD_WIDE_SHORT_WIDTHS = ((192, 128), (256, 128))
# SM80 (A100, 108 SMs), half d128 dense causal graphs on the adapter's 128-row query tile: the model sees that
# tile and the 64-key KV tile (_sm80_chunk_split), with these two constants. Fitted on a forced split ladder
# (study sm80_d128_gqa_split_cal_20261117): regret 1.050 -> 1.005 on 99 train cells, 1.025 -> 1.002 on 37
# holdout cells, no changed cell past 1.04 / 1.01 of today's choice. The 64-row tile keeps the shared model.
_SM80_SPLIT_KV_CTA_COST = 3.0
_SM80_SPLIT_KV_COMBINE_COST = 0.02
# SM80 (A100, 108 SMs) paged half decode / MTP / verify up to _SM80_PAGED_DECODE_MAX_S_Q, d64 / d128, no window, with or without a sink
# (_sm80_paged_decode_split): waves count two CTAs per SM, a CTA re-pays about one KV tile, and the combine is free. Fitted on a forced
# split ladder 1-128 (study sm80_paged_decode_split_fit_20261128): regret 1.312 -> 1.011 on 558 train cells, 1.274 -> 1.022 on 63
# holdout cells, 1.267 -> 1.005 on the A100 nightly's 114 shapes; no changed cell past 1.030 / 1.008 / 1.017 of the previous choice.
_SM80_PAGED_DECODE_SPLIT = dict(ctas_per_sm=2, cta_cost=1.0, combine_cost=0.0, combine_floor=0.0, min_tiles=2)
_SM80_PAGED_DECODE_MAX_S_Q = 8
# SM89 (L40S, 142 SMs) under BF16 / FP16 Q with E4M3 paged K/V in the same domain, by head width. D128: one CTA per SM per wave, a CTA
# re-pays eight KV tiles, and a split keeps one KV tile; the A100 constants under-split small launches (study
# sm89_fp8kv_decode_split_20261226). D64: two CTAs per SM, half a KV tile per CTA, a 0.02-tile combine per partial with a 0.1 floor,
# one KV tile per split (study sm89_fp8kv_d64_decode_split_20261227). Each fitted on a forced split ladder with a fresh holdout.
_SM89_FP8_KV_PAGED_DECODE_SPLIT = {
    128: dict(ctas_per_sm=1, cta_cost=8.0, combine_cost=0.0, combine_floor=0.0, min_tiles=1),
    64: dict(ctas_per_sm=2, cta_cost=0.5, combine_cost=0.02, combine_floor=0.1, min_tiles=1),
}
# SM80 paged THD-Q (serving prefill / mixed batches, _sm80_paged_thd_split), on the THD launch (one CTA per tile_m packed rows of
# the longest sequence): one CTA per SM per wave, a CTA re-pays four KV tiles, and any split pays four more once for its metadata and
# combine kernels, so a launch that fits one wave stays unsplit unless the split shortens its walk by more than that. Fitted on a
# forced split ladder 1-128 (study sm80_paged_thd_split_refit_20261227, D64 / D128 / D256) on A100 only: cc 8.6 / 8.9 are untimed
# and keep _SM80_PAGED_DECODE_SPLIT, the constants they ran before.
_SM80_PAGED_THD_SPLIT = dict(ctas_per_sm=1, cta_cost=4.0, combine_cost=0.0, combine_floor=0.0, min_tiles=1, combine_launch=4.0)
# SM100 / SM103 paged per-tensor FP8 D64 decode on the swap-AB tile whose split cannot reduce inside the launch (an FP8 O, a sink,
# Amax or base-2 Stats: _fp8_d64_folds_in_launch is False): waves count two light CTAs per SM, a CTA re-pays eight KV tiles, each
# partial costs a tenth of a tile in the combine, and a split keeps two KV tiles. Fitted on a forced split ladder of kernel time
# (study f12_sm100_fp8_d64_swap_split, B200 + B300, one constant set for both parts).
_SM100_FP8_D64_PAGED_SWAP_SPLIT = dict(ctas_per_sm=2, cta_cost=8.0, combine_cost=0.1, combine_floor=0.0, min_tiles=2)
# cc 10.0 half paged single-row GQA decode on the D64 quadrant tile (_sm100_d64_quadrant_decode_split): a CTA re-pays six KV tiles and
# the combine's second launch six more, and the split may take any count of the measured ladder, not only powers of two. The shared
# constants price no second launch, so a short cache split in two where one kernel is faster.
_SM100_D64_QUADRANT_DECODE_SPLIT = dict(cta_cost=6.0, combine_floor=0.2, combine_launch=6.0, candidates=[1, 2, 3, 4, 6, 8, 12, 16, 32])
# SM90 (H200, 132 SMs) half decode without a window (_sm90_decode_split): the shared model with these constants in place of SM100's.
# With no per-wave combine term, the floor prices every partial. Fitted on a forced split ladder (study sm90_decode_split_cal_20261123,
# two timing passes): regret 1.080 -> 1.052 on 157 train cells and 1.099 -> 1.073 on 64 holdout cells, no changed cell past 1.027 /
# 0.946 of today's choice. Windowed graphs keep the shared constants (sm90_window_split_model_20261123 found none that fit).
# Paged MLA (576, 512) takes the same constants (study sm90_mla_decode_20261201).
_SM90_SPLIT_KV_CTA_COST = 16.0
_SM90_SPLIT_KV_COMBINE_COST = 0.0
_SM90_SPLIT_KV_COMBINE_FLOOR = 0.2
_SM90_DECODE_SPLIT_D_SHAPES = frozenset({(64, 64), (128, 128), (192, 128), (192, 192), (256, 256), (576, 512)})
# The SM90 FP8 decode body (_sm90_decode_fp8) on paged KV prices its split in microseconds instead (_sm90_fp8_decode_split_us).
# One CTA is resident per SM, so a launch runs ceil(CTAs / SMs) waves. A CTA pays a fixed cost plus its KV tiles at a per-tile time:
# the row compute at its N (the table, keyed by the padded query rows per CTA; ``two_chunk`` scales it where two CTAs share a KV
# head's K/V) soft-maxed with its wave's share of HBM bandwidth (``beta`` per CTA). The combine is priced per form split_combine
# takes: lean (S_q <= 2, split <= DECODE_COMBINE_LEAN_GROUP), decode (S_q <= 2, past it), serial (S_q >= 3). Fitted on a forced split ladder on
# H100 NVL (study sm90_fp8_decode_wave_20261227).
# Measured per-N tile times, not a curve: N 40 and 56 run slower than 48 and 64 on the timed part. Do not smooth them.
_SM90_FP8_DECODE_SPLIT_TILE_US = {8: 1.01975, 16: 1.09882, 24: 1.22996, 32: 1.33331, 40: 1.67784, 48: 1.61943, 56: 2.11853, 64: 1.9187}
_SM90_FP8_DECODE_SPLIT = dict(
    k=3.50308,
    two_chunk=0.955102,
    beta=0.00829812,
    f0=1.22358,
    f1=0.0670688,
    lean=(2.71581, 8.70157e-05, 0.0027091),
    decode=(4.21522, 0.0534157, 0.000191619),
    serial=(2.05137, 0.323991, 0.00021983, 0.000462411),
)
# The parts the model passed its holdout on. beta and the tile times are per part: on H100 SXM (same cc and SM count, less HBM
# bandwidth) the same frozen model missed the bar, so every part not named here keeps the shared constants.
_SM90_FP8_DECODE_SPLIT_DEVICES = frozenset({"NVIDIA H100 NVL", "NVIDIA H200"})
_SM90_FP8_DECODE_SPLIT_PAGES = frozenset({16, 32, 64})
_SM90_FP8_DECODE_SPLIT_MAX_S_Q = 8
_SM90_FP8_DECODE_SPLIT_MIN_TILES = 2
# SM90 split partials (B * H_Q * S_q * split rows of D_V) at 2^32 elements or more fault with an illegal address; the planner keeps
# its split below that until the kernel fix lands.
_SM90_SPLIT_PARTIAL_ELEMENTS_LIMIT = 2**32
# SM90 paged THD prefill on the three-WG body (sm90_paged_thd_split_20261130) takes the same constants with this many CTAs resident per
# SM: the body is latency-bound (one K/V stage), so its best splits measured past one wave of single CTAs. Decode (S_q <= 16) prices
# one CTA per SM on the SM count its study timed (sm90_paged_thd_decode_waves_20261228, 132-SM H100 / H200): at three it over-splits,
# typically by 2x. Other SM90 parts (H100 PCIe 114, H20 78) keep three until timed.
_SM90_PAGED_THD_CTAS_PER_SM = 3
_SM90_PAGED_THD_DECODE_SMS = 132
SM90_PAGED_THD_DECODE_MAX_S_Q = 16
SM90_PAGED_THD_DECODE_UNSPLIT_WAVES = 2
# cc 10.0 half d128 decode on the single-Q tile, S_q <= 8, causal, no window or sink (_sm100_half_decode_split): the shared model
# takes its own constants plus combine_launch, the KV tiles a split pays once for its combine being a second kernel. Without that term a
# short launch over a short cache split where one kernel is faster (b 32 32/2 S_q 2 over 1024 keys on B200: 16.1 us at split 2, 14.1
# unsplit). Fitted on a forced split ladder (study sm100_d128_decode_split_cal_20261202, B200): regret 1.037 -> 1.011 on 102 train
# cells and 1.048 -> 1.014 on 47 holdout cells; no changed cell past 1.040 / 1.037 of the previous choice.
_SM100_DECODE_SPLIT = dict(cta_cost=12.0, combine_floor=0.2, combine_launch=3.0)
_SM100_DECODE_SPLIT_MAX_S_Q = 8
# cc 10.0 paged THD D64 at one query row on the unpacked set (_sm100_paged_thd_d64_decode_split): splits beyond the power-of-two
# ladder that fill a wave the ladder leaves part-empty or spills (96 CTAs: 3 splits make two full waves where 2 and 4 leave a tail).
_SM100_PAGED_THD_D64_DECODE_ODD_SPLITS = (3, 6, 12)
# SM100 / SM103 paged per-tensor FP8 D64 / D128 decode on the dual-KV / multi-Q bodies (_sm100_fp8_paged_decode_split): a CTA
# re-pays eight KV tiles, a partial costs no floor, and the second (combine) launch costs six tiles whatever the split. Under the shared
# constants a short cache split where one kernel is faster (b 8 32/8 S_q 1 over 1024 keys on B300, dual-KV: 16.4 us at split 2, 11.7
# unsplit). Fitted on a forced pack x split x CGA ladder (study f5k_sm100_fp8_decode_split, B200 + B300, FlashInfer's paged decode
# graph, pages 16 / 32 / 64): regret 1.057 -> 1.026 on 73 train cells (KV 1k-128k) and 1.025 -> 1.014 on 55 holdout cells; no
# changed cell past 1.10 of the previous choice.
_SM100_FP8_DECODE_SPLIT = dict(cta_cost=8.0, combine_floor=0.0, combine_launch=6.0)
_SM100_FP8_DECODE_SPLIT_MAX_S_Q = 8
# The SM count of the part the calibration timed (B200). Grace-Blackwell boards (152 SMs) keep the shared constants until timed there.
_SM100_DECODE_SPLIT_SM_COUNT = 148
# The SM counts _SM100_DECODE_SPLIT itself was timed on: B200 (148) and Grace-Blackwell (152).
_SM100_HALF_DECODE_SPLIT_SM_COUNTS = (148, 152)
# SM80 half d256 decode on the short-d256 tile (64-row Q tile, 32-key KV tiles), paged at S_q <= 16 and dense single-row: the wave
# model mis-splits it in both directions, so it takes a direct rule (_sm80_d256_decode_split_choice): the largest power-of-two split
# that keeps >= 8 KV tiles per split and <= 16 waves of CTAs. Dense S_q 2-16 keeps the shared model: its S_q 16 cells conflict with
# the rule. Single-row decode on a one-CTA base grid (b 1, one KV head) may split to 128; multi-row decode stays at 64, where a
# 128 split did not always win.
_SM80_D256_DECODE_SPLIT_MIN_KV_TILES = 8
_SM80_D256_DECODE_SPLIT_MAX_WAVES = 16
_SM80_SPLIT_PARTIAL_O_MAX_ELEMS = 1 << 31  # SM80 split-KV faults once the partial-O buffer reaches 2^31 elements
# A100 paged half decode / MTP / verify on a small packed launch (_sm80_small_grid_split): at most this many launch units split to
# fill two CTAs per SM, at most _SM80_SMALL_GRID_MAX_SPLIT splits and one KV tile per split, at any count. Larger launches keep the models
# above, which win there. Partials stay under 2 x 108 Q tiles of 64 rows x d_v.
_SM80_SMALL_GRID_MAX_UNITS = 8
_SM80_SMALL_GRID_MAX_SPLIT = 108
_SM80_SMALL_GRID_SM_COUNT = 108
# What ONE split adds to the combine's LATENCY, in the same units, when the
# combine runs its serial one-warp-per-row form -- sm100/split_combine routes
# S_q of _SERIAL_COMBINE_MIN_SQ and up there. That kernel walks the split axis
# in a dependent-load loop, so every block pays the walk however few rows the
# launch has: a term the per-row COMBINE_COST, fitted on one-row decode shapes,
# cannot carry. The decode form (S_q <= 2) spreads the split axis over the
# block's spare warps and keeps its per-split cost near COMBINE_COST, so it adds
# nothing here.
#
# Fitted to the 16-deep walk (split_combine._SERIAL_UNROLL): B200, d128, one Q
# tile x 2 KV heads x b=1, S_q=16, the serial combine takes 3.4 / 4.1 / 5.4 us
# at 4 / 8 / 32 splits, ~0.055 us a split against a 0.36 us KV tile (0.27 us a
# split before the deep walk, when this term was 0.4).  At 0.1 the measured
# optima hold -- kv2048 split 8 (11.8 us against 12.5 at 4), kv8192 16-32 (14.1
# at 32 against 17.2 at 8) -- and one KV head at 128k keys with S_q=3 stops at
# 64 splits (d64: 27.4 us at 64 and 128 against 37.3 at 32).
_SPLIT_KV_SERIAL_COMBINE_COST = 0.1
# The same latency against the per-tensor fp8 / mxfp8 d128 tile, which is
# MMA-bound on a decode shape (256 rows per CTA whatever the live row count:
# ~1.1 us a 128-key tile on B300 against the bf16 decode tile's 0.36), so one
# split of serial combine is a third as many tile units.
_SPLIT_KV_SERIAL_COMBINE_COST_QUANTIZED = 0.03
# cc 10.7 half d128 paged decode (_sm107_half_decode_split): a split's partials cost a tenth of the shared prices, so a small launch
# splits past 16, and no partition keeps fewer than four KV tiles, which stops a short cache from over-splitting
# (study sm107_d128_decode_split_partials_20261223).
_SM107_DECODE_SPLIT = dict(
    combine_floor=0.1 * _SPLIT_KV_COMBINE_FLOOR, combine_cost=0.1 * _SPLIT_KV_COMBINE_COST, serial_combine_cost=0.1 * _SPLIT_KV_SERIAL_COMBINE_COST, min_tiles=4
)
_SM107_DECODE_SPLIT_MAX_S_Q = 16
# The S_q from which sm100/split_combine launches the serial combine; mirrors
# its ``SQ <= ROWS_PER_BLOCK // 2`` routing (pinned by test_split_kv_heuristic).
_SERIAL_COMBINE_MIN_SQ = 3


class _SplitKvLaunch(NamedTuple):
    q_tiles: int
    heads_q: int
    kv_tiles: int
    ctas_per_tile: int


def split_kv_candidates(*, sm_count: int, kv_tiles: int, min_tiles: Optional[int] = None) -> List[int]:
    """The splits worth scoring on this device, ascending, always starting at 1.

    THE single split-KV list -- what a row can BUILD is a separate boolean
    (``Capabilities.split_kv_supported``), so this is free to be device-derived
    rather than a hand-maintained per-row literal.

    Powers of two from 1 up to ``2**ceil(log2(sm_count))``: you never need more
    CTA-tiles than the machine has SMs, so that is where the occupancy argument
    for splitting runs out. Rounding UP rather than down offers the first
    over-subscribing point and lets the cost model reject it on the wave term,
    instead of the bound pre-judging it. Powers of two because ``split_kv`` is a
    TemplateParams field and so a kernel-module cache key -- an unrestricted
    choice mints a compiled specialization per shape.

    Also bounded by ``kv_tiles // _SPLIT_KV_MIN_TILES``. The chunking hands the
    remainder to the LEADING splits, so the thinnest gets ``floor(kv_tiles/s)``
    tiles, and ``floor(kv_tiles/s) >= m`` is exactly ``s <= floor(kv_tiles/m)``.
    On a short KV that bound binds first.

    No workspace bound here: the partial slabs grow with s, but so does the
    combine term in :func:`choose_split_kv`, and it grows with the Q rows --
    which is what makes the slabs big in the first place. The model self-limits;
    a caller needing a hard ceiling has ``deselect_workspace_greater_than``.
    """
    if sm_count <= 0 or kv_tiles <= 0:
        return [1]
    hi = 1 << max(0, (sm_count - 1).bit_length())  # 2**ceil(log2(sm_count))
    hi = min(hi, max(1, kv_tiles // (min_tiles or _SPLIT_KV_MIN_TILES)))
    out, s = [], 1
    while s <= hi:
        out.append(s)
        s <<= 1
    return out


def split_kv_choice(
    *,
    q_tiles: int,
    heads_q: int,
    batch: int,
    kv_tiles: int,
    sm_count: int,
    combine_rows: int,
    ctas_per_tile: int = 1,
    candidates: Optional[List[int]] = None,
    unsplit_launch: Optional[_SplitKvLaunch] = None,
    min_tiles: Optional[int] = None,
    combine_floor: Optional[float] = None,
    serial_combine: bool = False,
    serial_combine_cost: float = _SPLIT_KV_SERIAL_COMBINE_COST,
    cta_cost: Optional[float] = None,
    combine_cost: Optional[float] = None,
    ctas_per_sm: int = 1,
    combine_launch: float = 0.0,
) -> Tuple[int, float]:
    """How many KV chunks to cut each Q tile into (1 = do not split), and what the model prices that launch at, in KV tiles.

    A prefill launch is ``q_tiles * heads_q * batch`` independent tiles, each
    walking the whole KV loop.  When that product is below the SM count the chip
    idles however long the loop is; splitting multiplies the tile count by ``s``
    and divides each tile's KV work by it, then pays one reduction over the
    partials.

    Splitting runs TWO kernels, so the model is two LATENCIES summed -- each one
    (sequential rounds) x (what one round costs).  Both terms must be latency:
    mixing in an aggregate-work term would double-count the parallelism the wave
    factor has already divided out.

        waves(s)      = ceil(base_ctas * s / sm_count)      # main grid
        combine_waves = ceil(combine_rows / sm_count)       # combine grid, NO s
        per_partial   = max(combine_waves * COMBINE_COST, COMBINE_FLOOR)
        cost(1)       = waves(1)      * (kv_tiles + CTA_COST)        # one kernel
        cost(s > 1)   = waves(s)      * (ceil(kv_tiles / s) + CTA_COST)
                      + s * per_partial

    CTA_COST is what a tile re-pays whatever its loop length, so it sits INSIDE
    the wave term -- once per CTA-tile, not once per split.  COMBINE_COST is
    outside it: the combine is a separate launch whose grid is ``(S_q, H, B)``
    (sm100/split_combine), one block per output row and independent of ``s`` --
    only the per-block work grows with ``s``, since each block reduces ``s``
    partials.  Hence ``combine_rows`` (= S_q * H_q * B) and not ``base_ctas``.
    COMBINE_FLOOR is the least a partial can cost: what one block pays for one
    step of its serial split walk when there are too few rows for the blocks
    to hide each other's latency (_SPLIT_KV_COMBINE_FLOOR).  Without it a
    few-unit launch -- b=1, a handful of KV heads, a long KV -- read the
    combine as nearly free and split until the wave was full: b=1 h=16/2
    S_q=1 S_kv=32k at cga1 (2 units, 256 KV tiles, 16 rows) took 64 splits at
    50.8 us where 32 measure 39.7 us (B200); b=1 h=64/4 S_q=1 S_kv=4k took 16
    at 22.3 us where 8 measure 20.3 us.  The floor prices those extra partials
    at what they cost and leaves every launch with 3.5 or more combine waves
    exactly as it was.
    The unsplit leg runs the classic single-pass kernel and NO combine, so it
    carries no combine term at all.  It used to be charged one (``s = 1`` in
    the formula above), which under-priced the combine a split adds by exactly
    one combine wave-set -- invisible on the fitted shapes (512 KV tiles, where
    that is < 3% of the loop term), decisive on a 4k KV with many output rows:
    b=8 h=32/8 S_q=64 S_kv=4096 paged, 16384 combine rows, split 2 modelled
    8% cheaper than unsplit and measured 11% slower (B200, 75.0 vs 67.6 us);
    dense b=4 h=32/8 S_q=128 S_kv=4096 causal, split 2 measured 155.5 us
    against 120.2 us unsplit.  Where the combine is one wave (decode: b=8
    h=64/4 S_q=1, 512 rows) the term is 0.1 tile and nothing moves: cga1 with
    SPLIT_KV=4 stays at 27.5 us against 63.6 us unsplit.

    Why the combine term matters: ``s`` reaches the first term ONLY through
    ``waves(s)``, a step function.  Between wave boundaries a larger split is
    free there while the loop term keeps falling, so without a second term the
    model always takes the largest split that fits the current wave.  That is
    harmless while the candidate list stops at 4 and a runaway once it does not.

    What falls out: an under-full launch splits until the wave is full; an
    over-full one with a partial-wave tail splits FINER to smooth it, even past
    the SM count; an exactly balanced one (base_ctas = k * sm_count) has no tail
    and never splits; and a long-S_q chunk splits less than a short one, because
    its combine has more rows to reduce.

    ``serial_combine`` says the combine will run its serial one-warp-per-row
    kernel (S_q >= _SERIAL_COMBINE_MIN_SQ), whose latency grows with ``s`` on
    every block alike; it adds ``s * serial_combine_cost`` outside the wave
    terms (the bf16 constant by default, the quantized one where the main
    tile is MMA-bound), so a long-KV multi-row decode stops splitting where
    the serial walk, not the main kernel, sets the time.

    ``q_tiles`` / ``heads_q`` / ``kv_tiles`` / ``ctas_per_tile`` describe the
    split leg. ``unsplit_launch`` may describe a different complete no-split
    assignment, as happens when D192 uses CGA1 unsplit but requires CGA2 for a
    split. It defaults to the split geometry, preserving the ordinary case.

    ``cta_cost`` / ``combine_cost`` replace CTA_COST / COMBINE_COST for a
    machine fitted on its own (_SM80_SPLIT_KV_CTA_COST). ``ctas_per_sm`` is how
    many CTAs of the main kernel one SM runs at once in that fit: a wave holds
    ``sm_count * ctas_per_sm`` of them (_SM80_PAGED_DECODE_SPLIT). The combine's
    waves still count one block per SM.
    ``combine_launch`` is what any split pays once for its combine being a second
    kernel, in KV tiles (_SM100_DECODE_SPLIT); 0 leaves the fitted machines as they were.

    The split is 1 when there is nothing to split or nothing beats not splitting.
    ``candidates`` defaults to :func:`split_kv_candidates` for the device.
    """
    cta_cost = _SPLIT_KV_CTA_COST if cta_cost is None else cta_cost
    combine_cost = _SPLIT_KV_COMBINE_COST if combine_cost is None else combine_cost
    split_launch = _SplitKvLaunch(q_tiles, heads_q, kv_tiles, ctas_per_tile)
    if unsplit_launch is None:
        unsplit_launch = split_launch
    if min(*split_launch, *unsplit_launch, batch, sm_count) <= 0:
        return 1, 0.0
    unsplit_ctas = unsplit_launch.q_tiles * unsplit_launch.heads_q * batch * unsplit_launch.ctas_per_tile
    unsplit_cost = _ceil_div(unsplit_ctas, sm_count * max(1, ctas_per_sm)) * (unsplit_launch.kv_tiles + cta_cost)
    if kv_tiles <= 1:
        return 1, unsplit_cost
    if candidates is None:
        candidates = split_kv_candidates(sm_count=sm_count, kv_tiles=kv_tiles, min_tiles=min_tiles)
    # The combine reads every partial of every output row, so its grid is sized
    # by the rows; max(1, ...) because a decode-shaped launch has fewer rows
    # than SMs and still pays one wave.
    combine_waves = max(1, _ceil_div(max(0, combine_rows), sm_count))
    # ... and that one wave costs no less than a lone block's serial walk of
    # its partials: with fewer rows than the machine holds at once there is
    # nothing to hide the chain behind (_SPLIT_KV_COMBINE_FLOOR).
    per_partial = max(combine_waves * combine_cost, _SPLIT_KV_COMBINE_FLOOR if combine_floor is None else combine_floor)

    best_split, best_cost = 1, None
    for split in candidates:
        if split < 1 or split > kv_tiles:
            continue
        # Every split must stay thick enough to amortise its own prologue and
        # epilogue. The chunking hands the remainder to the leading splits, so
        # the THINNEST gets floor(kv_tiles / split) -- that is what must clear.
        if split > 1 and kv_tiles // split < (min_tiles or _SPLIT_KV_MIN_TILES):
            continue
        launch = unsplit_launch if split == 1 else split_launch
        base_ctas = launch.q_tiles * launch.heads_q * batch * launch.ctas_per_tile
        waves = _ceil_div(base_ctas * split, sm_count * max(1, ctas_per_sm))
        # No combine runs unsplit: the single-pass kernel writes O itself.
        combine = split * per_partial + combine_launch if split > 1 else 0.0
        cost = waves * (_ceil_div(launch.kv_tiles, split) + cta_cost) + combine
        if serial_combine and split > 1:
            cost += split * serial_combine_cost
        if best_cost is None or cost < best_cost:
            best_split, best_cost = split, cost
    return best_split, unsplit_cost if best_cost is None else best_cost


def choose_split_kv(**kwargs) -> int:
    """The split of :func:`split_kv_choice`."""
    return split_kv_choice(**kwargs)[0]


# --- KV split on the d256 decode tile (see choose_decode_tile_split_kv) ------
# sm100/d256_f16_swap_ab/kernel.py is not the machine choose_split_kv was fitted on: one
# cta_group::1 CTA per (KV-head group, batch, split) unit streams 128-key K/V
# tiles (128 KiB each at d256 half) with about one tile of fixed cost, and the
# kernel is HBM-bound rather than MMA-bound. Its costs, in units of one KV tile
# streamed by a lone CTA (1.75 us on B200):
#
# The share of the device's SMs whose concurrent K/V streams saturate HBM. Past
# it every CTA slows in proportion to the stream count (the bandwidth is
# shared), which for an HBM-bound kernel is the same statement as "waves".
# Fitted on B200 (148 SMs): 64 CTAs x 32 tiles ran 56.9 us (1.78 us/tile,
# per-CTA-bound), 128 CTAs x 16 tiles 45 us (1.57x per tile), 256 CTAs x 32
# tiles 184 us (3.2x per tile) -- all consistent with ~81 CTAs.
_DECODE_TILE_SATURATION_FRACTION = 0.55
# What a CTA costs beyond its KV loop (Q^T load, prologue, the epilogue's column
# reductions and partial stores), in KV-tile units, BY THE TILE'S ROWS: one tile
# per 16 packed rows -- the cc 10.7 line's reading.  The 16-column value is the
# B200 fit above; the 64-column one is what the Rubin performance class measured
# on many waves of short CTAs (B 128 x kv 4K x S_q 4, 256 units of the 64-column
# tile at forced splits: the tile ran 111.5 / 115.6 / 147.6 us at splits 2 / 4 /
# 8 = 16 / 8 / 4 KV tiles per CTA, a fixed cost of 3.6 tiles per CTA against the
# stream term alone); the 32-column tile sits between.  It is what keeps the
# model from cutting a saturated launch into many waves of short CTAs, where the
# wave term alone would see no loss.  The Blackwell line keeps one tile of fixed
# cost whatever the rows (_DECODE_TILE_UNIT_CTA_COST, its B200 fit).
_DECODE_TILE_CTA_COST_BY_Q_TILE = {16: 1.0, 32: 2.0, 64: 4.0}


def _decode_tile_cta_cost_for(q_tile: int) -> float:
    """A CTA's fixed cost at ``q_tile`` packed rows on the cc 10.7 line (one tile per 16 rows; a width outside the table scales the same way)."""
    return _DECODE_TILE_CTA_COST_BY_Q_TILE.get(int(q_tile), max(1.0, int(q_tile) / 16.0))


# The decode tile's own candidate splits beyond the shared power-of-two ladder
# (the cc 10.7 line; the Blackwell line scores :func:`split_kv_candidates`):
# the splits that fill ONE wave of SMs where no power of two does -- 64 units on
# 212 SMs fill it at 3 (192 CTAs) where 2 leaves 84 SMs idle and 4 spills a
# 44-CTA tail wave (measured on the Rubin performance class, B 32 x kv 32K x
# S_q 4 on the 64-column tile: 166.3 us at split 3 against 215.2 at 2 and 241.2
# at 4).  A non-power-of-two split is still a kernel-module cache key, so one is
# taken only when it beats the best power of two by more than the margin -- the
# per-tile fits scatter by about that much (0.90-1.00 us on the 16-column tile),
# and the Blackwell 16-unit serving shape prices 5 and 8 one percent apart.
_DECODE_TILE_ODD_SPLITS = (3, 5, 6, 7)
_DECODE_TILE_ODD_SPLIT_MARGIN = 0.05


def decode_tile_split_candidates(*, sm_count: int, kv_tiles: int) -> List[int]:
    """The splits the decode tile's cc 10.7 model scores, ascending from 1: the shared power-of-two ladder
    (:func:`split_kv_candidates`) down to ONE KV tile per CTA -- the tile handles any chunking, empty
    ranges included, and a batch-1 step on a 4K cache measured its optimum at 32 splits of one tile --
    plus the wave-filling :data:`_DECODE_TILE_ODD_SPLITS` within the same bound."""
    if sm_count <= 0 or kv_tiles <= 0:
        return [1]
    base = split_kv_candidates(sm_count=sm_count, kv_tiles=kv_tiles, min_tiles=1)
    hi = base[-1]
    return sorted(set(base) | {s for s in _DECODE_TILE_ODD_SPLITS if s <= hi})


# A KV tile's cost to a lone CTA on the 32-column tile OF THE BLACKWELL LINE
# (S_q x G in (16, 32]: two softmax column groups over the same 128 TMEM lanes,
# issue-bound where the 16-column tile is bandwidth-bound): 64 CTAs x 32 tiles
# ran 90.2 us against the 16-column tile's 57.1 us (B200).  HBM saturates at the
# same byte rate, so a slower stream also needs proportionally more CTAs to
# reach it.  The Blackwell line routes that tile only for a launch big enough to
# be HBM-bound (config_sm100.d256_wide_decode_launch; S_q x G in (16, 32] stays
# on the prefill tile below it) and prices every width past 16 at this fit; the
# Rubin line routes its own widths and carries its own measured table below.
_DECODE_TILE_WIDE_Q_TILE_COST = 1.6
# A KV tile's cost to a lone CTA by the tile's N extent (its packed Q rows), in
# units of the 16-column tile's, PER ARCH LINE -- the two lines' decode tiles are
# sibling kernels (sm100/ and sm107/d256_f16_swap_ab/kernel.py), so each carries its own
# fit and the model reads the caller's ``device_cc``:
#   * the Blackwell line (B200 fit): the 32-column tile at _DECODE_TILE_WIDE_Q_TILE_COST.
#   * cc 10.7 (measured on the Rubin performance class, 212 SMs, per-CTA device
#     time per 128-key tile): 16-column 0.90-1.00 us, 32-column 1.03-1.07 (x1.07-1.14),
#     64-column 1.55-1.60 (x1.60-1.74) -- so one 64-column unit streams a KV range in
#     three quarters of the time of two 32-column units, which is why the route takes
#     the 64-column tile wherever two 32-column units would be needed
#     (config_sm107.decode_d256_q_tile).  The Rubin line routes all three widths.
# ``device_cc=None`` reads the cc 10.7 table: it is the only line that routes a
# width past 16 unconditionally, and the 16-column tile costs 1.0 on both.
_DECODE_TILE_COST_BY_Q_TILE_SM100 = {16: 1.0, 32: _DECODE_TILE_WIDE_Q_TILE_COST}
_DECODE_TILE_COST_BY_Q_TILE_SM107 = {16: 1.0, 32: 1.1, 64: 1.65}
# The device capabilities the Blackwell line's fit (B200 / B300) is read for; every other
# ``device_cc`` (and None) reads the cc 10.7 line's.
_DECODE_TILE_BLACKWELL_CCS = ((10, 0), (10, 3))


def _decode_tile_blackwell_line(device_cc: Optional[Tuple[int, int]]) -> bool:
    """Whether ``device_cc`` names the Blackwell line of the decode split model (cc 10.0 / 10.3, the
    line measured on B200 / B300); ``None`` and cc 10.7 are the Rubin line."""
    return device_cc is not None and tuple(device_cc)[:2] in _DECODE_TILE_BLACKWELL_CCS


def decode_tile_line_cc(caps: Capabilities) -> Tuple[int, int]:
    """The ``device_cc`` the decode split model prices a ROW's launch with: the row decides the line
    (the Rubin f16 row routes the cc 10.7 decode tile, every other row the Blackwell line's), not the
    host's device -- so the ranked plans of a graph are the same on every host."""
    return (10, 7) if caps.sm_lo == 107 else (10, 0)


def _decode_tile_cost_for(q_tile: int, device_cc: Optional[Tuple[int, int]]) -> float:
    """The per-tile cost of a lone CTA at ``q_tile`` packed rows on the line ``device_cc`` names
    (``None`` / cc 10.7 = the Rubin table; cc 10.0 / 10.3 = the Blackwell fit); a width the
    line's table does not price falls back to the Rubin table (the line that compiles it)."""
    table = _DECODE_TILE_COST_BY_Q_TILE_SM100 if _decode_tile_blackwell_line(device_cc) else _DECODE_TILE_COST_BY_Q_TILE_SM107
    if int(q_tile) in table:
        return table[int(q_tile)]
    return _DECODE_TILE_COST_BY_Q_TILE_SM107.get(int(q_tile), 1.0)


# The shared sm100/split_combine pass over a decode-shaped grid: one combine
# wave.  Measured on B200/B300: 5.1-5.8 us at b=32 x 2 KV heads x 2 splits and
# 4.0-5.2 us at b=1 (8-32 splits, the decode form of the combine); ~6 us at
# b=32 x 32 heads on the earlier combine.
_DECODE_TILE_COMBINE_COST = 3.5
# What EVERY partial adds to that pass, in KV-tile units.  A decode-shaped grid
# is one wave of warps with nothing to hide a serial split walk behind, so the
# pass grows with the split count -- ~0.3 us per partial on the one-at-a-time
# walk, 0.11-0.19 us measured on the grouped-load walk at 16-64 partials
# (Rubin performance class, b=1 x 2 KV heads; 0.17 keeps every measured optimum
# below), and the model must charge it: without the term the stream term alone
# let the model split past the point where the combine outweighs the kernel at
# batch 1 wherever the KV was long (the per-wave term is flat in s) and paid a
# 40 us combine for a 12 us kernel; with it the batch-1 optima measured at
# kv 4K / 32K / 128K (16 / 32 / 64) and the batch-4 x 128K one (16) all fall
# out, and every B200 pin below holds (the term is 0.3-2.7 tiles there).  This
# is the cc 10.7 row's price of a partial on the LEAN forms of the combine
# (decode_tile_combine_per_partial); the DECODE-GRID form's own price follows,
# and the Blackwell line's fit, which prices the decode and the serial form of
# the combine apart, after it.  The grouped-load walk this was measured on IS
# the combine module's LEAN GROUP WALK (split_combine._combine_lean_walk_kernel),
# the form the cc 10.7 line's lean-grid-overflow launches run again up to the
# walk's split bound (decode_combine_lean_walk_selected); inside the grid bound,
# and past the split bound, the module's own forms run (measured faster than the
# walk on the small grids) and keep this price, conservative for them there --
# so the restore of the walk moves no pick.
_DECODE_TILE_COMBINE_PER_PARTIAL = 0.17
# What every partial adds to the DECODE-GRID form of the combine, in KV-tile
# units: that kernel spreads the split axis over a block's eight lane chains and
# merges them once, so its time is flat in the split count -- measured on the
# Rubin performance class (212 SMs) at B 1 x 24 heads: 2.0-2.1 us (S_q 1) and
# 2.4-2.7 us (S_q 4) standalone from 4 to 128 splits, 3.1-3.7 us inside the step,
# a slope of 0.0004-0.0026 us per partial at B 1 and 0.009 at B 4 (the lean
# kernel re-measured at 0.127-0.177 us per partial there, today's constant
# above); 0.01 tiles is the conservative end of the in-step slopes.  With it a
# batch-1 launch splits as deep as its stream saturation allows: the measured
# step optima move to 64 at kv 32K (14.4 us against 23.4 at the lean split 32)
# and stay at 64 / 16 at kv 128K / B 4 x 128K.
_DECODE_TILE_COMBINE_PER_PARTIAL_DECODE_GRID = 0.01
# The decode-grid combine's intercept grows with the combine's ROWS (S_q x H_q
# x B: one block per (row, 64-column chunk), four blocks per row at d 256), not
# with the lean kernel's block count -- B 4 x S_q 1 and B 1 x S_q 4 are the same
# 96 rows and measured alike; measured standalone 2.08 / 2.41-2.45 / 4.93 us at
# 24 / 96 / 384 rows (B 1 x 24 heads x S_q 1; B 1 x S_q 4 and B 4 x S_q 1;
# B 4 x S_q 4).  Flat at the in-step intercept (_DECODE_TILE_COMBINE_COST) up to
# DECODE_COMBINE_SMALL_GRID_ROWS, then this many tiles more per row (0.0085 x 256
# = 2.2 tiles at 384 rows: the measured 2.5-us standalone rise).  It keeps a
# mid-sized grid from splitting past what its combine actually saves.
_DECODE_TILE_COMBINE_COST_PER_ROW = 0.0085
# What each split adds to the combine pass ON THE BLACKWELL LINE, in the same
# units (one d256 KV tile, 1.75 us).  Its decode form (S_q <= 2) spreads the
# split axis over the block's warps and grows slowly (~0.15 us a split on the
# 256-wide rows); the serial one-warp-per-row form (S_q >= _SERIAL_COMBINE_MIN_SQ)
# walks the splits 16 at a time (split_combine._SERIAL_UNROLL) and pays ~0.135 us
# a split (B200, d256, S_q=4: 6.5 / 11.1 / 19.4 us at 32 / 64 / 128 splits; 0.45
# us a split before the deep walk).  Without the term the model took 128
# splits for one KV head at 128k keys at every S_q (qwen3.5-tp8 b=1: 50 us at
# q=1 against 45 at 64 splits, 79 against 59 at q=4 before the deep walk, 51
# against 45 after it).  0.15 keeps 64 there for q=1..4 and 32 for two KV
# heads at q=4 (64.8 us against 67.4 at 64).
_DECODE_TILE_COMBINE_PER_SPLIT = 0.09
_DECODE_TILE_SERIAL_COMBINE_PER_SPLIT = 0.15
# The lean combine kernel's grid: one warp per (q_row, head, batch) and this
# many rows per block (sm100/split_combine.ROWS_PER_BLOCK = THREADS // 32; the
# kernel module cannot be imported here -- it imports this one -- so the test
# suite pins the two equal), read by the form rule below and by the split model
# through :func:`decode_combine_lean_blocks`.
DECODE_COMBINE_LEAN_ROWS_PER_BLOCK = 4
# Which FORM of the shared sm100/split_combine serves a launch ON THE cc 10.7
# LINE (the selection constant; the kernel module reads it).  The lean
# fp32-partial path has, beside the module's own three forms (the wide lean
# group, the serial walk and its decode form, which the Blackwell line keeps)
# and the lean group walk of the overflow launches (below),
# the DECODE-GRID kernel (one block per (row, head, batch, 64-column chunk) --
# 4x the blocks at d 256 -- with the split axis spread over the block's eight
# 16-lane chains and merged once through SMEM in a fixed order, so a lane's
# dependent-load chain is ONE round trip up to 128 splits instead of one per 16
# splits per pass).  The decode-grid kernel is taken when the lean kernel's
# grid, ceil(S_q / 4) x H_q x B blocks, holds at most this many blocks: fewer
# blocks than SMs on every SM100-line part (148 .. 212), i.e. a launch the lean
# kernel could not fill one wave with (B 1 x 24 Q heads = 24 blocks; B 4 x 24 =
# 96; B 4 x 32 = 128), where nothing hides a serial walk; the decode-grid kernel
# never serves a prefill grid (thousands of blocks) or a large-batch decode: on
# cc 10.7 those take the lean group walk up to its split bound (below), else the
# module's own forms.  The constant is GEOMETRY, not a fit: both kernels move the same
# bytes and the decode-grid kernel is never the longer chain, so the threshold
# only bounds which launches change at all.  :func:`decode_combine_grid_selected`
# is the rule's host reading, the one the split model prices a launch's combine
# by; it answers False off cc 10.7, where the module's own forms (measured on
# B200 / B300 by their author) serve every launch.
# DECODE_COMBINE_MAX_LEAN_BLOCKS is re-exported from the shared tile constants
# so the reduction kernel can read the same bound without an adapter cycle.
# The split-aware FORM rule the adapter pins a split launch's combine entry to
# (decode_combine_grid_selected; the kernel module's own entry takes the
# decode-grid kernel on every launch inside its bound, so the adapter forces the
# module's own forms where this rule says so: decode_combine_force_lean).
# Measured on the Rubin performance class with the combine alone at 24 heads: on
# a SMALL grid -- up to DECODE_COMBINE_SMALL_GRID_ROWS rows (B 1 x S_q 1 = 24
# rows, B 1 x S_q 4 and B 4 x S_q 1 = 96) -- the decode-grid kernel wins from
# split 8 on (2.1-2.5 us flat against the lean kernel's 3.4-18 us) and loses only
# at split 4 (by 0.03-0.4 us: more blocks for four partials), while at 384 rows
# (B 4 x S_q 4) its 4.9-5.4 us loses to the lean walk up to split 16 (3.9 us) and
# wins from split 32 (6.0 us), the crossover near 23.  So: the decode-grid kernel
# when the split is at least DECODE_COMBINE_MIN_SPLIT and the grid is small or
# the split at least DECODE_COMBINE_DEEP_SPLIT, always inside the kernel module's
# own bound; the module's own forms otherwise.  The serving decode cells (B 1 and
# B 4 at 24 heads, S_q 1 and 4, up to 96 rows) are small grids, and up to the
# small-grid bound the decode-grid intercept is the measured in-step 3.1-3.7 us
# (_DECODE_TILE_COMBINE_COST).
DECODE_COMBINE_SMALL_GRID_ROWS = 128
DECODE_COMBINE_MIN_SPLIT = 8
DECODE_COMBINE_DEEP_SPLIT = 32
# The ONE device line the split-aware form rule was measured on and holds for; every other device (the
# Blackwell line, measured on B200 / B300 by the combine module's author, and any line the rule was never
# run on) keeps the combine module's own forms on every launch.
_DECODE_COMBINE_RULE_CC = (10, 7)
# The LEAN GROUP WALK (``split_combine.DECODE_GRID_LEAN_WALK``: the combine module's FORMER lean kernel -- one warp per
# (q_row, head, batch), four splits loaded up front, then sixteen per memory round trip, the row accumulated in split order --
# restored as the module's fifth form) serves the lean-grid OVERFLOW launches of the cc 10.7 line: a lean grid of at least
# this many blocks, one past DECODE_COMBINE_MAX_LEAN_BLOCKS, so the two rules partition the grid axis and the decode-grid
# kernel is never eligible where the walk is -- at a split of at most DECODE_COMBINE_LEAN_WALK_MAX_SPLIT (below).  Measured on
# the Rubin performance class (212 SMs, 24 Q heads, d 256, the combine inside the serving step; device us per launch, the
# module's form -> the walk): at B 32 (768 lean blocks) and B 128 (3072) the wide lean group costs 5.9 / 12.4 us at split 2
# where the walk costs 3.3-3.4 / 5.9, and at S_q 4 (split 2-3) the serial walk 5.3-5.5 / 11.7 where the walk costs 4.0 / 8.9
# -- the serving step +0.7 .. +6.2 % (geomean +3.4 %) on the six B 32 / B 128 cells with the module's forms (B 32 x 4K 53.3 ->
# 55.7 us, B 128 x 4K 121.5 -> 127.7, B 32 x 32 heads 62.0 -> 65.9; S_q 4: 196.8 -> 199.5, 169.2 -> 173.7, 208.9 -> 210.4).
# The counter-evidence that bounds the rule from below, same class, the SMALL grids inside the bound (24-96 rows): the
# module's forms are the faster ones -- the wide lean group 4.1 us against the walk's 5.6 at B 1 x 4K x 16 splits (4.7 against
# 6.0 at B 4 x 128K x 16), the decode form past 16 splits 5.8 / 8.1 / 6.1 against 8.4 / 14.0 / 8.5 at B 1 x 32K / 128K -- so
# inside the bound nothing changes, and the eight decode-grid cells (the B 1 class, B 4 x 128K) keep their kernels.  A refit
# moves this one line.  The split model prices the lean forms at _DECODE_TILE_COMBINE_PER_PARTIAL, measured on this walk, so
# no pick moves with the restore.
DECODE_COMBINE_LEAN_WALK_MIN_LEAN_BLOCKS = DECODE_COMBINE_MAX_LEAN_BLOCKS + 1
# The walk's SPLIT bound: the measured regime above (split 2-3) is the one where the walk's up-front group holds the whole
# split axis (split_combine.LEAN_WALK_G_S = 4 splits' LSE and partial-O rows; the kernel module cannot be imported here -- it
# imports this one -- so the test suite pins the two equal): ONE memory round trip of at most 4 slot pairs where the module's
# own forms issue 8 (their narrow lean group, split_combine.G_LEAN_SMALL, up to 8 splits -- the wide lean group at S_q <= 2 and
# the one-warp-per-row form at S_q >= 3 alike).  From split 5 the walk pays two more DEPENDENT round trips per 16 splits (the
# tail groups' max pass, then their weighted pass) where the module's forms still issue every load in one trip up to 8 splits
# (16 at S_q <= 2), and past 16 splits the decode form beat the walk 1.4-1.7x on the small grids (above); the one-warp-per-row
# form's deep split walk (S_q >= 3, past 8 splits) is unmeasured against the walk on an overflow grid.  So past this bound an
# overflow launch keeps the module's own forms (the forms it ran before the restore), and widening the bound takes a measurement
# at a mid-overflow grid (B 8-16 x 24 heads at kv 32K-128K, where the split model picks 8-16) -- a refit of this one line.
DECODE_COMBINE_LEAN_WALK_MAX_SPLIT = 4
# The fused gated e4m3 store's ROUNDING CONVENTIONS (``COMBINE_OUT_ROUNDING_SINGLE`` / ``_STAGED`` / ``COMBINE_OUT_ROUNDINGS``: the sparse adapter's
# ``out_rounding=`` attribute, ``sm100/split_combine.compile_ptr(out_rounding=)``) live in the DSL-free sparse_tile_rules: the adapter validates the
# attribute at construction, BEFORE the DSL gate, and a declaration's construction must not import ``cudnn.frost.tile_dsl`` (this module does, at
# module level).  Re-exported below under their original names.


def decode_combine_lean_blocks(b: int, h_q: int, s_q: int) -> int:
    """The lean combine kernel's grid in blocks, ``ceil(S_q / 4) x H_q x B`` -- the quantity the
    form rule reads (the REAL head count: the combine reduces one row per (q_row, head, batch) of
    the graph's own output, packing or not).  The kernel module's ``lean_grid_blocks`` is the same
    arithmetic; the test suite pins them equal."""
    return _ceil_div(int(s_q), DECODE_COMBINE_LEAN_ROWS_PER_BLOCK) * int(h_q) * int(b)


def decode_combine_rows(b: int, h_q: int, s_q: int) -> int:
    """The combine's output rows, ``S_q x H_q x B`` -- the decode-grid kernel's blocks per 64-column chunk
    (four per row at d 256), the quantity its time grows with."""
    return int(s_q) * int(h_q) * int(b)


def decode_combine_grid_selected(b: int, h_q: int, s_q: int, split: int, device_cc: Optional[Tuple[int, int]] = None) -> bool:
    """Whether a split launch of a ``(B, H_q, S_q)`` graph takes the DECODE-GRID combine kernel at
    ``split`` partials (else the combine module's own forms): the split-aware rule (the constants above),
    which the adapter pins the compiled combine entry to and the split model prices a candidate split's
    combine by -- inside the kernel module's own grid bound, at a split of at least
    ``DECODE_COMBINE_MIN_SPLIT``, on a small grid (``DECODE_COMBINE_SMALL_GRID_ROWS`` rows) or from
    ``DECODE_COMBINE_DEEP_SPLIT`` on.  ``device_cc`` (appended) names the device: the rule is the cc 10.7
    line's (measured on the Rubin performance class), so it answers False on EVERY other device -- the
    Blackwell line (cc 10.0 / 10.3), whose launches keep the module's own forms, and any line the rule was
    never measured on (``_DECODE_COMBINE_RULE_CC`` is the one line it holds for); ``None`` reads the cc 10.7
    rule (the model's direct callers; a plan always names its device).  The sparse adapter's LEAN plans on the Blackwell parts of
    ``sparse_tile_rules.SPARSE_LEAN_COMBINE_RULE_CCS`` (cc 10.0 / 10.3) evaluate this rule at the measured line's cc on purpose
    (``sparse_lean_combine_rule_cc``: the rule's shape was measured for the lean grids on the GB200 and GB300 classes; the tables sit there)."""
    if device_cc is not None and tuple(device_cc)[:2] != _DECODE_COMBINE_RULE_CC:
        return False
    if decode_combine_lean_blocks(b, h_q, s_q) > DECODE_COMBINE_MAX_LEAN_BLOCKS or int(split) < DECODE_COMBINE_MIN_SPLIT:
        return False
    return decode_combine_rows(b, h_q, s_q) <= DECODE_COMBINE_SMALL_GRID_ROWS or int(split) >= DECODE_COMBINE_DEEP_SPLIT


def decode_combine_lean_walk_selected(b: int, h_q: int, s_q: int, split: int, device_cc: Optional[Tuple[int, int]] = None) -> bool:
    """Whether a split launch of a ``(B, H_q, S_q)`` graph takes the combine module's LEAN GROUP WALK
    (``split_combine.DECODE_GRID_LEAN_WALK``) at ``split`` partials: the lean-grid-overflow rule above -- the lean grid
    (:func:`decode_combine_lean_blocks`) at least ``DECODE_COMBINE_LEAN_WALK_MIN_LEAN_BLOCKS`` blocks, i.e. past the
    decode-grid kernel's bound, at a split of at most ``DECODE_COMBINE_LEAN_WALK_MAX_SPLIT`` (the measured regime: the whole
    split axis in the walk's up-front group; a deeper split keeps the module's own forms until a measurement widens the
    bound) -- on the cc 10.7 line only: ``device_cc`` has :func:`decode_combine_grid_selected`'s semantics (None reads the
    cc 10.7 rule, the line it was measured on, ``_DECODE_COMBINE_RULE_CC``; every other device answers False and keeps the
    module's own forms).  Where it answers True, :func:`decode_combine_grid_selected` answers False by construction."""
    if device_cc is not None and tuple(device_cc)[:2] != _DECODE_COMBINE_RULE_CC:
        return False
    return decode_combine_lean_blocks(b, h_q, s_q) >= DECODE_COMBINE_LEAN_WALK_MIN_LEAN_BLOCKS and int(split) <= DECODE_COMBINE_LEAN_WALK_MAX_SPLIT


def decode_combine_force_lean(b: int, h_q: int, s_q: int, split: int, device_cc: Optional[Tuple[int, int]] = None) -> bool:
    """Whether the adapter must pin a split launch's combine entry OFF the decode-grid kernel
    (``split_combine.DECODE_GRID_OFF``: the module's own forms): the launch is inside the kernel
    module's decode-grid bound (its default entry would take the decode-grid kernel) but the
    split-aware rule says otherwise -- on every device off cc 10.7 (``device_cc``) every such launch.
    Outside the bound the module's entry is its own forms by construction, so nothing is forced;
    where the rule says decode-grid the module's entry agrees."""
    return decode_combine_lean_blocks(b, h_q, s_q) <= DECODE_COMBINE_MAX_LEAN_BLOCKS and not decode_combine_grid_selected(b, h_q, s_q, split, device_cc)


# The SM107 index-list sparse decode's tile_form vocabulary and lean-tile rules, and the fused gated e4m3 store's rounding vocabulary, live in
# the DSL-free sparse_tile_rules (the gated attention block reads them at declaration); re-exported here under their original names.
from cudnn.sdpa.fwd.sparse_tile_rules import (  # noqa: E402,F401
    COMBINE_OUT_ROUNDING_SINGLE,
    COMBINE_OUT_ROUNDING_STAGED,
    COMBINE_OUT_ROUNDINGS,
    SPARSE_TILE_FORM_AUTO,
    SPARSE_TILE_FORM_LEAN,
    SPARSE_TILE_FORM_TCGEN05,
    SPARSE_TILE_FORMS,
    SPARSE_TILE_TCGEN05,
    SPARSE_TILE_LEAN,
    LEAN_SPARSE_MAX_UNITS,
    SPARSE_LEAN_TILE_DEFAULT_CCS,
    SPARSE_LEAN_TILE_EXPLICIT_CCS,
    _SPARSE_LEAN_TILE_RULE_CC,
    LEAN_SPARSE_DEFAULT_MAX_SUB_TILES_PER_CTA,
    _LEAN_FILL_OCCUPANCY_BY_S_Q,
    sparse_lean_splits,
    sparse_tcgen05_max_split,
    sparse_lean_max_sub_tiles_per_cta,
    sparse_lean_tile_decline,
    sparse_tile_part_decline,
    SPARSE_LEAN_COMBINE_RULE_CCS,
    _SPARSE_LEAN_COMBINE_RULE_SOURCE_CC,
    sparse_lean_combine_rule_cc,
    sparse_decode_lean_tile_selected,
    sparse_lean_fill_sub_tiles,
    sparse_lean_sub_tiles_per_cta,
    sparse_tile_form_auto,
)

# The COMBINE FORM the lean splits take on the cc 10.7 line (``sparse_gqa_sm107._sparse_combine_decode_grid`` = the split-aware rule
# above applied to the lean split), per (B, H_q, S_q, lean split, k) on the 24 / 2 geometry at top_k 512 -- the table DESIGN 2.2 / 14.3
# asks for, with the measured cells NAMED (212-SM class, the kill-line record: the combine term = lean_chain - lean) and the unmeasured
# ones owed to the gate.  "decode_grid" = the decode-grid kernel inside its bound (the AUTO entry), "own" = the module's own forms
# (DECODE_GRID_OFF), "auto_past_bound" = the AUTO entry past the decode-grid bound (= the module's own forms by construction), "lean_walk"
# = the lean group walk.  The test suite pins every row against the rule.
SPARSE_LEAN_COMBINE_FORM_CELLS: Tuple[Tuple[int, int, int, int, int, str, str], ...] = (
    (1, 24, 1, 65, 1, "decode_grid", "MEASURED 212 SMs: 2.40 us (lean_chain 5.745 - lean 3.341 at B 1 x 8K; the model said 3.1)"),
    (1, 24, 1, 33, 2, "decode_grid", "UNMEASURED (k 2 is off the default)"),
    (4, 24, 1, 65, 1, "decode_grid", "MEASURED 212 SMs: 2.73 us (lean_chain 8.266 - lean 5.538 at B 4 x 8K)"),
    (1, 24, 4, 65, 1, "decode_grid", "UNMEASURED: the default k at S_q 4 (96 rows, split 65 >= 8; the step's three m-tiles in one CTA)"),
    (1, 24, 4, 33, 2, "decode_grid", "UNMEASURED: 96 rows, split 33 >= 8 (k 2 is off the default)"),
    (4, 24, 4, 65, 1, "decode_grid", "UNMEASURED: the default k at B 4 x S_q 4 (384 rows; 96 lean blocks inside the decode-grid bound at split 65)"),
    (4, 24, 4, 22, 3, "own", "UNMEASURED: 384 rows below split 32 -- the one-warp-per-row form past 8 splits (DESIGN 14.3: measure, or k 2 -> split 33)"),
    (8, 24, 1, 33, 2, "auto_past_bound", "UNMEASURED: 192 lean blocks past the decode-grid bound at split 33 > 4 -- the module's own forms"),
    (16, 24, 1, 17, 4, "auto_past_bound", "UNMEASURED: 384 lean blocks, split 17 -- the bound's edge (B 16: 0 .. +5 % modeled)"),
    (32, 24, 1, 10, 7, "auto_past_bound", "outside the placement bound (the tcgen05 core's cell: its lean walk at split 3)"),
)


def _decode_tile_combine_cost(split: int, *, grid: Optional[Tuple[int, int, int]], per_partial: Optional[float] = None) -> float:
    """The combine's cost at ``split`` partials, in KV-tile units, for the form the launch takes on the
    cc 10.7 line: ``grid`` = the graph's ``(B, H_q, S_q)``, None = the lean forms (a caller that cannot
    name the grid prices the conservative form); the decode-grid kernel's price carries its row-count
    intercept term.  ``per_partial`` is the lean forms' price of a partial (the module constant
    _DECODE_TILE_COMBINE_PER_PARTIAL when None: the cc 10.7 row's measured rate)."""
    if grid is not None and decode_combine_grid_selected(*grid, split):
        over = max(0, decode_combine_rows(*grid) - DECODE_COMBINE_SMALL_GRID_ROWS)
        return _DECODE_TILE_COMBINE_COST + over * _DECODE_TILE_COMBINE_COST_PER_ROW + split * _DECODE_TILE_COMBINE_PER_PARTIAL_DECODE_GRID
    if per_partial is None:
        per_partial = _DECODE_TILE_COMBINE_PER_PARTIAL
    return _DECODE_TILE_COMBINE_COST + split * per_partial


# What the two-launch split path costs an EAGER caller per graph.execute
# beyond the one-launch path.  On the Python launch path this was a second
# CuTe-DSL launch plus the partial-slab carving (62 -> 92 us host on the
# b=32 x 2 KV heads x 4096 keys serving shape, B200 host); the native dense
# binder issues both launches from C++ and shows NO extra host time (17.6 us
# per execute split 8 vs 20.9 us unsplit, b=1 x 2 KV heads x 2048 keys), so
# what remains is the second kernel's own launch latency on the device.  The
# default charges that; the captured caller's optimum (this term at 0) is
# still listed as the runner-up plan where it differs, and a caller that
# declared the replay (pygraph(is_cuda_graph_replay_expected=True) ->
# facts.cuda_graph_replay) gets the two in the other order.  Pinned on the
# b=32 x 2 KV heads x 4096 keys serving shape, where split 2 measured 8 %
# SLOWER than unsplit on B200 (58.0 -> 62.9 us) and must not lead, while
# b=1 x 2048 keys (25 -> 14 us split 8) and b=8 x 2048 keys (50 -> 19 us) must.
_DECODE_TILE_SPLIT_LAUNCH_COST = 3.0
# The cc 10.7 row keeps the Python-launch-era charge: the Rubin decode tile's
# split model was refit on the Rubin performance class (the per-width stream
# rates, the combine forms, the wave term) with this charge in place and its
# rows pin the b=32 serving shape unsplit on it, so its eager choices stay put
# (decode_tile_split_launch_cost picks per row; the Blackwell line takes the
# measured charge above).
_DECODE_TILE_SPLIT_LAUNCH_COST_CC107 = 17.0


def decode_tile_split_launch_cost(caps: Capabilities) -> float:
    """The eager second-launch charge a row's decode-tile split model carries
    (_DECODE_TILE_SPLIT_LAUNCH_COST, or the cc 10.7 row's)."""
    return _DECODE_TILE_SPLIT_LAUNCH_COST_CC107 if caps.sm_lo == 107 else _DECODE_TILE_SPLIT_LAUNCH_COST


def decode_tile_combine_per_partial(caps: Capabilities) -> Optional[float]:
    """What every partial adds to the decode-shaped combine pass on a row that measured
    its own price -- the cc 10.7 row's lean forms (_DECODE_TILE_COMBINE_PER_PARTIAL; the
    decode-grid form's own price applies where the row's ``combine_grid`` selects that
    form) -- else None: the Blackwell line's fit (_DECODE_TILE_COMBINE_PER_SPLIT /
    _DECODE_TILE_SERIAL_COMBINE_PER_SPLIT) prices the decode form and the serial form of
    the combine apart."""
    return _DECODE_TILE_COMBINE_PER_PARTIAL if caps.sm_lo == 107 else None


def _decode_tile_cost(
    split: int,
    *,
    units: int,
    kv_tiles: int,
    sm_count: int,
    tile_cost: float,
    launch_cost: float,
    per_split: Optional[float] = None,
    grid: Optional[Tuple[int, int, int]] = None,
    q_tile: int = 16,
    token_units: int = 1,
    wave_term: bool = True,
    blackwell: bool = False,
    stream_bytes: float = 1.0,
    ctas_per_sm: int = 0,
) -> float:
    """One split's cost on either line.  ``blackwell`` prices the Blackwell line: every CTA streams at a
    lone CTA's rate or at the rate the launch's streams set against the saturation point, one tile of
    fixed cost per CTA, the combine at ``per_split`` per partial (its decode or serial form's price) --
    the B200 / B300 fit, which ignores ``grid`` / ``q_tile`` / ``token_units``; ``stream_bytes`` scales each stream's
    bytes per KV tile against that fit's d256 tile on either line.  ``ctas_per_sm`` (Blackwell line) adds the wave
    term for a tile that many CTAs of which stay resident on an SM: the launch pays each full wave of
    ``ctas_per_sm x sm_count`` CTAs and its tail wave, each at the rate its own streams set.  Otherwise the cc 10.7
    line: the wave term (below) with the per-width CTA cost, or -- ``wave_term=False`` -- the
    saturation-only pricing (:func:`_decode_tile_saturation_cost`), both pricing the combine by the form
    its ``grid`` takes (:func:`_decode_tile_combine_cost`, ``per_split`` the lean forms' per-partial)."""
    if blackwell:
        rate = lambda ctas: max(tile_cost, ctas * stream_bytes / (_DECODE_TILE_SATURATION_FRACTION * sm_count))  # noqa: E731
        per_cta = _ceil_div(kv_tiles, split) + _DECODE_TILE_UNIT_CTA_COST
        if ctas_per_sm > 0:
            full_waves, tail = divmod(units * split, ctas_per_sm * sm_count)
            cost = per_cta * (full_waves * rate(ctas_per_sm * sm_count) + (rate(tail) if tail else 0.0))
        else:
            cost = per_cta * rate(units * split)
        if split > 1:
            cost += _DECODE_TILE_COMBINE_COST + launch_cost + split * per_split
        return cost
    ctas = units * split
    shared = max(1, int(token_units))
    saturation = _DECODE_TILE_SATURATION_FRACTION * sm_count
    if wave_term:
        # The wave term: a CTA streams its KV chunk serially, so the launch takes every FULL wave of
        # sm_count CTAs plus its TAIL wave, each wave at the rate its UNIQUE KV streams set against the
        # saturation point -- never below a lone CTA's rate.  The token units of one (sequence, KV
        # head) read the SAME KV range (one HBM stream per split for the pair; the twin's reads are
        # L2 hits), so a wave of sm_count CTAs on a two-unit route carries sm_count / 2 streams: a
        # single-unit wave past the saturation point runs at 1 / SATURATION per tile (the measured
        # two-wave trap: 256 CTAs on 212 SMs cost two waves of streaming, not 1.2), a two-unit wave of
        # 212 CTAs at 106 streams runs at the lone rate (the measured two-unit MTP step: 384 CTAs at
        # split 3, 192 streams, in 219 us where the single-unit pricing of the same CTAs said 294).
        slots = sm_count
        full_waves, tail = divmod(ctas, slots)
        full_rate = max(tile_cost, (slots / shared) * stream_bytes / saturation)
        tail_rate = max(tile_cost, (tail / shared) * stream_bytes / saturation)
        per_cta = full_waves * full_rate + (tail_rate if tail else 0.0)
        cost = (_ceil_div(kv_tiles, split) + _decode_tile_cta_cost_for(q_tile)) * per_cta
    else:
        streams = ctas / shared * stream_bytes
        per_tile = max(tile_cost, streams / saturation)
        cost = (_ceil_div(kv_tiles, split) + _DECODE_TILE_UNIT_CTA_COST) * per_tile
    if split > 1:
        cost += _decode_tile_combine_cost(split, grid=grid, per_partial=per_split) + launch_cost
    return cost


# The D512 swap-AB decode tile (sm100/d256_f16_swap_ab at TILE_K 512), Blackwell line, fit on B200 graph replay: one CTA per
# SM, so a launch pays each full wave of SMs plus its tail wave, each at the rate its CTAs' streams set against the
# saturation point; every CTA carries a fixed cost of CTA_COST tiles and every partial PER_SPLIT tiles of combine.
_D512_DECODE_SATURATION_FRACTION = 0.55
_D512_DECODE_CTA_COST = 3.0
_D512_DECODE_PER_SPLIT = 0.1
_D512_DECODE_MAX_SPLIT = 64


def _d512_decode_cost(split: int, *, units: int, kv_tiles: int, sm_count: int, launch_cost: float) -> float:
    """One split's cost on the D512 decode tile, in lone-CTA tile times."""
    full_waves, tail = divmod(units * split, sm_count)
    per_cta = _ceil_div(kv_tiles, split) + _D512_DECODE_CTA_COST
    rate = lambda ctas: max(1.0, ctas / (_D512_DECODE_SATURATION_FRACTION * sm_count))  # noqa: E731
    cost = full_waves * per_cta * rate(sm_count) + (per_cta * rate(tail) if tail else 0.0)
    if split > 1:
        cost += launch_cost + _D512_DECODE_PER_SPLIT * split
    return cost


def choose_d512_decode_split_kv(*, units: int, kv_tiles: int, sm_count: int, launch_cost: float = 0.0) -> int:
    """How many KV chunks the D512 swap-AB decode tile cuts each unit into (powers of two up to 64; ties go to the
    smaller split); ``units`` is the unsplit launch's CTAs and ``kv_tiles`` the 128-key tiles each one walks.

    Unlike the D256 Blackwell line this pricing keeps the wave term: a launch just past one wave of SMs (160 units
    on 148 SMs) runs fastest split 8, not unsplit, and a split that lands just past a wave loses to its neighbours."""
    if min(units, kv_tiles, sm_count) <= 0:
        return 1
    kw = dict(units=units, kv_tiles=kv_tiles, sm_count=sm_count, launch_cost=launch_cost)
    best, best_cost, split = 1, _d512_decode_cost(1, **kw), 2
    while split <= min(_D512_DECODE_MAX_SPLIT, kv_tiles):
        cost = _d512_decode_cost(split, **kw)
        if cost < best_cost:
            best, best_cost = split, cost
        split *= 2
    return best


# The measured floor of a launch that is already past one wave of SMs unsplit (256 units on a
# 212-SM part): the Rubin performance class ran the B 128 x kv 4K MTP step on the 64-column tile
# at splits 1 / 2 / 3 / 4 / 6 / 8 and found the floor at 2-3 (120.8 us at 2 against 125.9 unsplit,
# 156 and 169 at 6 / 8), so a split up to this many is inside the measured regime there.
DECODE_TILE_MEASURED_WAVE_FLOOR = 2


def decode_tile_split_inside_measured_waves(split: int, *, units: int, sm_count: int, token_units: int = 1) -> bool:
    """Whether ``split`` keeps a launch of ``units`` CTAs (before the split) inside the regime the
    wave term was measured in: within one wave of SMs (``units x split <= sm_count``: the
    saturation regime, every B 1 / B 4 / B 32 optimum), or -- on a route in several token units --
    within one wave of UNIQUE KV streams (the two-unit MTP step's optimum, 384 CTAs sharing 192
    streams), or, for a launch already past one wave unsplit, up to the measured floor
    :data:`DECODE_TILE_MEASURED_WAVE_FLOOR`.  Past it the model's wave arithmetic extrapolates:
    many waves of short CTAs, which no row has measured yet."""
    if units <= 0 or sm_count <= 0:
        return True
    ctas = int(units) * int(split)
    if ctas <= sm_count or ctas / max(1, int(token_units)) <= sm_count:
        return True
    return units > sm_count and int(split) <= DECODE_TILE_MEASURED_WAVE_FLOOR


# The fixed cost of a CTA in the saturation-only pricing and on the Blackwell line: one KV tile
# whatever its rows (the B200 fit of the 16-column tile), the figure the model carried before the
# per-width CTA cost.
_DECODE_TILE_UNIT_CTA_COST = 1.0


def _decode_tile_saturation_cost(split: int, **kw) -> float:
    """The cc 10.7 pricing WITHOUT the wave term and the per-width CTA cost -- the two terms fitted on the
    fewest measured rows: every CTA streams at a lone CTA's rate or at the rate the launch's unique
    KV streams set against the saturation point, whatever the wave count, plus one tile of fixed
    cost; the per-width stream rates and the combine's form prices (measured broadly) stay.  This is
    the model's reading before the wave term landed, and what :func:`choose_decode_tile_split_kv`
    returns to where the wave term is an extrapolation (:func:`decode_tile_split_inside_measured_waves`).
    Takes :func:`_decode_tile_cost`'s keywords."""
    return _decode_tile_cost(split, wave_term=False, **kw)


def _decode_tile_argmin(candidates: List[int], kw: dict, cost_of=None) -> int:
    """The cheapest split of ``candidates`` under ``cost_of`` (:func:`_decode_tile_cost` by default):
    the best power of two (1 is one) unless a wave-filling odd split beats it by more than
    _DECODE_TILE_ODD_SPLIT_MARGIN; ties go to the smaller split."""
    cost_of = _decode_tile_cost if cost_of is None else cost_of
    best, best_cost = 1, cost_of(1, **kw)
    odd, odd_cost = None, None  # the best wave-filling non-power-of-two split
    for split in candidates:
        if split <= 1:
            continue
        cost = cost_of(split, **kw)
        if split & (split - 1) == 0:
            if cost < best_cost:
                best, best_cost = split, cost
        elif odd_cost is None or cost < odd_cost:
            odd, odd_cost = split, cost
    if odd is not None and odd_cost < (1.0 - _DECODE_TILE_ODD_SPLIT_MARGIN) * best_cost:
        return odd
    return best


def choose_decode_tile_split_kv(
    *,
    units: int,
    kv_tiles: int,
    sm_count: int,
    q_tile: int = 16,
    launch_cost: Optional[float] = None,
    serial_combine: bool = False,
    per_split: Optional[float] = None,
    device_cc: Optional[Tuple[int, int]] = None,
    combine_grid: Optional[Tuple[int, int, int]] = None,
    token_units: int = 1,
    stream_bytes: float = 1.0,
) -> int:
    """How many KV chunks the d256 decode tile cuts each unit into; 1 = do not split.

    ``units`` is the number of CTAs the unsplit launch has: batch x KV-head
    groups (a packed group is one unit, an unpacked head one each) x the token
    units a group is cut into (:func:`config_sm100.decode_d256_q_units`: one,
    or two for the Rubin MTP step); ``kv_tiles`` the 128-key tiles of the
    declared S_kv; ``q_tile`` the tile's N extent (16, 32 or 64 packed Q rows,
    :func:`config_sm107.decode_d256_q_tile`).  ``device_cc`` names the ARCH LINE
    the launch is priced on, and the two lines are two fits of two sibling
    kernels (sm100/ and sm107/d256_f16_swap_ab/kernel.py), each measured on its own
    part -- the model answers for one line exactly as that line's fit says:

    * the Blackwell line (cc 10.0 / 10.3, measured on B200 / B300):

          streams(s)  = units * s                                   # concurrent K/V streams
          per_tile(s) = max(TILE_COST(q_tile), streams(s) / (SATURATION * sm_count))
          cost(s)     = (ceil(kv_tiles / s) + CTA_COST) * per_tile(s)
                      + [s > 1] * (COMBINE_COST + launch_cost + s * PER_SPLIT)

      A lone CTA streams a KV tile at TILE_COST (1 on the 16-column tile, 1.6 on
      the issue-bound 32-column one); once the streams saturate HBM every CTA
      slows with their count instead.  What falls out: an under-full launch
      splits until its streams saturate HBM; a launch already past it never
      splits (the bytes are the same, only the fixed costs grow); in between,
      the split must SAVE more than it ADDS.  ``PER_SPLIT`` is the combine's
      growth with the split count: the decode form's small one by default, the
      serial form's when ``serial_combine`` says S_q routes there (S_q >=
      _SERIAL_COMBINE_MIN_SQ); ``per_split`` is a row's own measured price
      (:func:`decode_tile_combine_per_partial`) and replaces both.  The default
      ``launch_cost`` here is the second kernel's device-side launch latency
      (the native binder adds no host time, see _DECODE_TILE_SPLIT_LAUNCH_COST),
      so on the 16-column tile the b=32 x 2 KV heads x 4096-key serving shape
      stays unsplit (split 2 measured 8 % slower there), a longer KV at b=32
      (8192+) splits 2 ways, a small batch or a short KV at b=1 splits deeper
      (b=1 x 2048 keys: 8 ways, 25 -> 14 us), and a saturated launch (b=128)
      never splits; the 32-column tile is costed the same way with its slower
      lone CTA.  Candidates come from :func:`split_kv_candidates`; ties go to
      the smaller split.

    * the cc 10.7 line (``None`` or cc 10.7; measured on the Rubin performance
      class, 212 SMs):

          ctas(s)      = units * s                                  # CTAs; unique K/V streams = ctas / token_units
          waves, tail  = divmod(ctas(s), sm_count)                  # full waves of SMs, and the tail wave
          rate(n)      = max(TILE_COST(q_tile, line), (n / token_units) / (SATURATION * sm_count))   # a wave of n CTAs, per tile
          per_cta(s)   = waves * rate(sm_count) + [tail > 0] * rate(tail)
          cost(s)      = (ceil(kv_tiles / s) + CTA_COST(q_tile)) * per_cta(s)
                       + [s > 1] * (COMBINE_COST(form, grid) + s * COMBINE_PER_PARTIAL(form) + launch_cost)

      A lone CTA streams a KV tile at TILE_COST (1 on the 16-column tile, 1.1 on
      the 32-column and 1.65 on the 64-column tile, measured on the Rubin
      performance class); once the streams saturate HBM every CTA slows with
      their count instead; and past one wave of SMs the launch pays every full
      wave at the saturated rate plus its tail wave in full -- a CTA streams its
      chunk serially, so 256 CTAs on 212 SMs take two waves' worth of time (the
      measured two-wave trap: the one-wave split 3 of the B 32 x kv 32K MTP
      step streams 166 us where split 4 takes 241).  What falls out: an
      under-full launch splits until its streams saturate HBM, and to the split
      that fills ONE wave (the odd candidates 3 / 5 / 6 / 7 of
      :func:`decode_tile_split_candidates`, taken over a power of two only past
      _DECODE_TILE_ODD_SPLIT_MARGIN); a launch already past it never splits into
      many waves of short CTAs (the bytes are the same, the per-CTA fixed cost
      -- one tile per 16 rows -- and the waves grow); in between, the split
      must SAVE more than it ADDS -- and every partial it adds costs the
      combine its per-partial step (COMBINE_PER_PARTIAL of the form the launch
      takes), which is what stops a few-unit launch on the lean combine from
      splitting past the point where the combine outweighs the kernel.
      ``combine_grid`` is the graph's ``(B, H_q, S_q)`` over its REAL heads --
      the combine's grid, from which the lean kernel's blocks
      (:func:`decode_combine_lean_blocks`) and the rows
      (:func:`decode_combine_rows`) follow -- which decides the combine kernel
      the launch takes and so the combine's price
      (:func:`decode_combine_grid_selected`, :func:`_decode_tile_combine_cost`);
      ``None`` prices the lean forms, the conservative ones, at ``per_split``
      per partial (the row's measured _DECODE_TILE_COMBINE_PER_PARTIAL when
      None; ``serial_combine`` is not read on this line, whose row measured one
      lean price whatever the form).  ``token_units`` is the token units
      ``units`` counts per (head group, batch): the units of one (sequence, KV
      head) stream the SAME KV range, so a wave of their CTAs carries
      ``1 / token_units`` as many HBM streams as CTAs (1, the default, is the
      single-unit pricing exactly).  The default ``launch_cost`` is the cc 10.7
      row's charge (_DECODE_TILE_SPLIT_LAUNCH_COST_CC107): on the 16-column tile
      the b=32 x 2 KV heads x 4096-key serving shape stays unsplit for an eager
      caller while a small batch or a long KV (b=8; s_kv=16384 at b=32) still
      splits.

      A route in several token units (the two-unit MTP step) is priced on its
      shared streams: measured on the Rubin performance class, the B 32 x kv 32K
      step on the two-unit 32-column route ran 219.4 us at split 3 (384 CTAs,
      192 unique streams: one wave of streams) against 277.6 unsplit, 249.1 at
      4 and 307.8 at 2 -- the order the shared pricing gives, where the
      single-unit pricing of the same CTAs had unsplit leading.  Past one wave
      of unique streams no two-unit cell is measured, so such a route takes
      the best split that keeps its streams within one wave
      (:func:`decode_tile_split_inside_measured_waves`) rather than the wave
      arithmetic's extrapolation to many waves of short CTAs.

      The wave term's measured regime is bounded the same way for a single-unit
      launch: within one wave of SMs, or the measured floor (a split up to 2) of
      a launch that is past one wave unsplit.  A pick beyond it -- many waves of
      short CTAs: B 4 x kv 128K at S_q 3 / 4 on the 64-column tile (512 CTAs),
      B 128 at kv 32K / 128K (1024) -- rests on the per-width CTA cost fitted on
      one row, and the one measured analog (B 4 x kv 128K at S_q 1, 16-column:
      16 < 64 < 128 < 32) orders the splits unlike the wave arithmetic does for
      the S_q 4 twin (64 < 128 < 16 < 32); until those cells are measured the
      model returns the saturation-only pricing's pick there
      (:func:`_decode_tile_saturation_cost`: the reading before the wave term,
      32 and unsplit on those cells), the candidate list unchanged.

      Candidates come from :func:`decode_tile_split_candidates`; ties go to the
      smaller split, and a non-power-of-two split is taken only when it beats
      the best power of two by more than _DECODE_TILE_ODD_SPLIT_MARGIN.

    ``stream_bytes`` is one unit's HBM bytes per KV tile against the d256 tile the fit measured: the D128
    swap-AB tile (:func:`sm100_d128_paged_swap_ab`) streams half of them, so twice as many of its streams saturate
    HBM.

    ``launch_cost=0`` on either line is the optimum of a caller replaying a
    captured CUDA graph (the LEADING entry of a graph created with
    ``is_cuda_graph_replay_expected=True``, see :func:`_split_points`; the
    serving shape's runner-up is its split 2).  Returns 1 for degenerate inputs.
    """
    if min(units, kv_tiles, sm_count) <= 0:
        return 1
    blackwell = _decode_tile_blackwell_line(device_cc)
    if launch_cost is None:
        launch_cost = _DECODE_TILE_SPLIT_LAUNCH_COST if blackwell else _DECODE_TILE_SPLIT_LAUNCH_COST_CC107
    if blackwell:
        tile_cost = _DECODE_TILE_WIDE_Q_TILE_COST if q_tile > 16 else 1.0
        if per_split is None:
            per_split = _DECODE_TILE_SERIAL_COMBINE_PER_SPLIT if serial_combine else _DECODE_TILE_COMBINE_PER_SPLIT
        kw = dict(
            units=units,
            kv_tiles=kv_tiles,
            sm_count=sm_count,
            tile_cost=tile_cost,
            launch_cost=launch_cost,
            per_split=per_split,
            blackwell=True,
            stream_bytes=stream_bytes,
        )
        best, best_cost = 1, _decode_tile_cost(1, **kw)
        for split in split_kv_candidates(sm_count=sm_count, kv_tiles=kv_tiles):
            if split <= 1:
                continue
            cost = _decode_tile_cost(split, **kw)
            if cost < best_cost:
                best, best_cost = split, cost
        return best
    token_units = max(1, int(token_units))
    tile_cost = _decode_tile_cost_for(q_tile, device_cc)
    kw = dict(
        units=units,
        kv_tiles=kv_tiles,
        sm_count=sm_count,
        tile_cost=tile_cost,
        launch_cost=launch_cost,
        per_split=per_split,
        grid=combine_grid,
        q_tile=q_tile,
        token_units=token_units,
        stream_bytes=stream_bytes,
    )
    slots = sm_count
    candidates = decode_tile_split_candidates(sm_count=slots, kv_tiles=kv_tiles)
    pick = _decode_tile_argmin(candidates, kw)
    if not decode_tile_split_inside_measured_waves(pick, units=units, sm_count=slots, token_units=token_units):
        if token_units > 1:
            # a multi-unit route past one wave of its unique streams: unmeasured -- the best split inside the measured regime
            inside = [s for s in candidates if decode_tile_split_inside_measured_waves(s, units=units, sm_count=slots, token_units=token_units)]
            pick = _decode_tile_argmin(inside, kw)
        else:
            # a single-unit launch cut into many waves of short CTAs: unmeasured -- the pick of the pricing before the wave term
            pick = _decode_tile_argmin(candidates, kw, _decode_tile_saturation_cost)
    return pick


def choose_sm120_decode_split_kv(
    *, units: int, kv_stages: int, stage_bytes: int, d_v: int, sm_count: int, paged: bool = False, streams: Optional[int] = None
) -> int:
    """How many KV chunks the SM120 decode tile cuts each unit into; 1 = do not split.

    ``units`` is the launch's CTA count before splitting (Q tiles x batch x
    packed KV-head groups, or query heads unpacked); ``kv_stages`` the K/V
    stages of the longest unit, ``stage_bytes`` each; ``d_v`` the O width the
    combine reduces; ``paged`` whether the stages gather KV pages.

    The tile streams K/V from DRAM, one CTA per SM. Its time is the longer of
    the longest unit's stage chain at one CTA's stream rate and all the units'
    bytes at the DRAM rate, so a split pays until the DRAM bound takes over and
    past it only adds combine work. The rates are an RTX PRO 6000 Blackwell
    Workstation's; gathering paged KV, one CTA streams about 6x slower and the
    whole board about 0.6x (studies sm120_decode_split_20261117 and _v2, RTX PRO
    6000 Server). Unsplit, the paged tile streams slower again: at 512-2048
    units split 1 ran 1.34-1.49x the best split at the same bytes, so split 1
    prices paged bytes at its own rate (study _v5; raising the shared rates
    instead over-split small launches, _v3 / _v4). ``streams`` is the number of
    distinct K/V ranges the units read (default ``units``): Q tiles of one KV
    head read its range concurrently, so DRAM serves it once. Candidates are
    :func:`split_kv_candidates`; ties keep the smaller split.
    """
    if min(units, kv_stages, stage_bytes, d_v, sm_count) <= 0:
        return 1
    cta_rate, dram_rate = (7.0e3, 9.0e5) if paged else (4.0e4, 1.55e6)  # bytes / us: one CTA streaming alone; all CTAs together
    unsplit_rate = 8.75e5 if paged else dram_rate
    nbytes = (streams or units) * kv_stages * stage_bytes

    def cost_us(split: int) -> float:
        chain_us = _ceil_div(units * split, sm_count) * _ceil_div(kv_stages, split) * stage_bytes / cta_rate
        combine_us = 2.0 + split * 0.055 * d_v / 128 if split > 1 else 0.0
        return max(chain_us, nbytes / (dram_rate if split > 1 else unsplit_rate)) + combine_us

    return min(split_kv_candidates(sm_count=sm_count, kv_tiles=kv_stages, min_tiles=1), key=cost_us)


def _sm120_envelope(facts) -> Tuple[int, int]:
    """(D_QK, D_V) rounded up to the head-tile granule: the ENVELOPE tiles the
    SM120 kernels stage, so a fit check must use them or a tile offered here
    declines at build (and a knob-carried tile skips the adapter's fallback)."""
    return head_tiles(facts.d_qk, facts.d_v, FP8_HEAD_TILE_GRANULE if (facts.is_fp8 or facts.is_mxfp8) else HEAD_TILE_GRANULE)


def _sm120_fits_smem(facts, tile_m: int, tile_n: int) -> bool:
    """Whether a (tile_m, tile_n) CTA fits SM120 SMEM. FP8 stages a byte per KV
    element but still writes O in half, so the two SMEM terms size differently
    (config_sm120.smem_bytes); MXFP8 adds its K/V scale tiles."""
    quantized = facts.is_fp8 or facts.is_mxfp8
    d_qp, d_vp = _sm120_envelope(facts)
    return smem_bytes(d_qp, d_vp, tile_m, tile_n, 1 if quantized else 2, 2, mxfp8=facts.is_mxfp8) <= SMEM_CAPACITY_BYTES


_SM120_DENSE_VERIFY_MAX_S_Q = 16
_SM120_DENSE_VERIFY_MAX_Q_TILES = 2
_SM120_DENSE_VERIFY_SHORT_KV = 2048


def _sm120_paged_mtp_off_decode(facts) -> bool:
    """Dense-Q paged D64 / D128 MTP whose packed rows fit the decode tile, in a plain bottom-right launch of at most
    ``_SM120_PAGED_BODY_SPLIT_MAX_UNITS`` KV heads over at least ``_SM120_PAGED_MTP_OFF_DECODE_MIN_KV`` keys: the 64-row packed KV
    split (:func:`_sm120_paged_body_split`) beats the decode tile there, so the decode tile declines it (study
    sm120_paged_decode_boundary_20261223)."""
    return (
        facts.has_paged_kv
        and not (facts.thd or facts.is_fp8 or facts.is_mxfp8)
        and 0 < facts.h_kv < facts.h_q
        and facts.s_q > 1
        and facts.s_q * (facts.h_q // facts.h_kv) <= 32
        and facts.b * facts.h_kv <= _SM120_PAGED_BODY_SPLIT_MAX_UNITS
        and facts.s_kv >= _SM120_PAGED_MTP_OFF_DECODE_MIN_KV
        and (facts.d_qk, facts.d_v) in ((64, 64), (128, 128))
        and facts.kv_dtype in (None, facts.dtype)
        and facts.causal
        and facts.bottom_right
        and facts.window_left is None
        and not (facts.has_sink or facts.right_band_widening or facts.has_bias)
    )


def _sm120_paged_mtp_d192x128(facts) -> bool:
    """Dense-Q paged D192 / V128 MTP on cc 12.0 whose packed rows pass the decode tile (``s_q * G`` past 32), unmasked or bottom-right
    causal, over same-dtype K/V: the packed KV split on the smallest tile holding the rows leads it (:func:`_sm120_paged_body_split`) and
    FROST leads the backend there (``placement._sm120_paged_dense_q_lead``). Measured on RTX PRO 6000 only, so GB10 (cc 12.1) keeps
    the prior order."""
    from .placement import DECODE_SHAPED_MAX_S_Q

    return (
        tuple(facts.device_cc or ()) == (12, 0)
        and facts.has_paged_kv
        and not (facts.thd or facts.is_fp8 or facts.is_mxfp8)
        and (facts.d_qk, facts.d_v) == (192, 128)
        and 0 < facts.h_kv
        and facts.h_q % facts.h_kv == 0
        and 1 < facts.s_q <= DECODE_SHAPED_MAX_S_Q
        and facts.s_q * (facts.h_q // facts.h_kv) > 32
        and facts.kv_dtype in (None, facts.dtype)
        and ((facts.causal and facts.bottom_right) or (not facts.causal and facts.right_bound is None))
        and facts.window_left is None
        and not (facts.has_sink or facts.right_band_widening or facts.has_bias)
    )


def _sm120_decode_tile_m(caps: Capabilities, facts) -> int:
    """The decode tile's Q tile (16 or 32) for a decode-shaped graph on the SM120
    half row, else 0.

    Decode-shaped: one KV head's packed rows, ``S_q x G``, fit 32. Such a unit
    leaves most rows of a 64- or 128-row prefill tile dead while every compute
    warp still runs its MMAs, and the prefill templates single-buffer K/V; the
    decode tile puts its warps on the key axis and rings the K/V stages. Wider
    units keep the prefill rule (MQA at 64 heads: the 128-row packed tile reads
    the shared KV head once per 128 rows). Plain paged D64 / D128 MTP launches of
    few KV heads take the packed KV split instead (:func:`_sm120_paged_mtp_off_decode`).

    Paged d256 MTP and verify rows past 32 rows (``s_q <= 8``, ``G <= 32``) take
    the 32-row tile over several Q tiles: the prefill body has no paged d256
    plan, and there the decode tile ran 0.04-0.87 of the backend (studies
    sm120_paged_d256_multiq_probe / _verify_v2_20261117). Past ``s_q`` 8 a group
    that does not divide 32 lost up to 1.19x (_verify_20261117). Paged d64
    verify rows (``5 <= s_q <= 8``) take it too, over the prefill body the
    paged guard trails: 0.37 of the backend, worst 0.89 (_d64_verify_v2); d128
    lost up to 1.36x at groups 5 / 10 / 12 (_d64_d128_verify) and keeps its path.

    Dense verify past 32 rows (``s_q <= 16``, ``rows <= 128``, no sink or window)
    takes it too while one KV head's Q tiles share its cache: at most two Q tiles,
    or more on a short cache while the decode launch fits one wave. Past that each
    extra Q tile streams the cache again and the prefill tile wins (study
    sm120_dense_verify_decode_20261222).
    """
    if facts.is_fp8 or facts.is_mxfp8 or facts.thd:
        return 0
    if max(facts.d_qk, facts.d_v) > _SM120_GENERAL_HEAD_TILE_MAX or facts.h_kv <= 0 or facts.h_q % facts.h_kv != 0:
        return 0
    if _sm120_paged_mtp_off_decode(facts):
        return 0
    group = facts.h_q // facts.h_kv
    rows = facts.s_q * group
    tile_m = next((tile_m for tile_m in _SM120_DECODE_Q_TILES if tile_m in caps.tile_ms and rows <= tile_m), 0)
    head = max(facts.d_qk, facts.d_v)
    verify = 5 <= facts.s_q <= 8
    multi_q = facts.has_paged_kv and group <= 32 and 32 in caps.tile_ms and ((head == 256 and facts.s_q <= 8) or (head == 64 and verify))
    q_tiles = -(-facts.s_q // max(1, 32 // group))
    dense_verify = (
        not (facts.has_paged_kv or facts.has_sink or facts.window_left is not None)
        and 1 < facts.s_q <= _SM120_DENSE_VERIFY_MAX_S_Q
        and rows <= 128
        and group <= 32
        and 32 in caps.tile_ms
        and (
            q_tiles <= _SM120_DENSE_VERIFY_MAX_Q_TILES
            or (facts.s_kv <= _SM120_DENSE_VERIFY_SHORT_KV and q_tiles * facts.b * facts.h_kv <= (facts.device_sm_count or 0))
        )
    )
    return tile_m or (32 if multi_q or dense_verify else 0)


def _sm120_prefers_tile_m_64(facts) -> bool:
    """The prefill grid cannot fill the machine and each CTA has enough KV tiles to amortize the extra Q-tile loop (see
    :func:`_sm120_tiles`)."""
    sm_count = facts.device_sm_count or 0
    grid = -(-facts.s_q // 128) * facts.h_q * facts.b
    if facts.causal:
        grid //= 2
    kv_tiles = -(-facts.s_kv // 128)
    fine = sm_count > 0 and (grid * 2 <= sm_count or (grid * 2 <= 3 * sm_count and kv_tiles >= 12))
    # THD over paged KV runs a persistent machine-sized grid that claims units, so a
    # smaller Q tile adds no occupancy and only doubles the K/V page gathers ...
    if facts.thd and facts.has_paged_kv:
        # ... unless one 64-row tile holds every query of a measured wide D_v < D_qk head, where the 128-row tile computes half empty.
        return facts.s_q <= _SM120_THD_WIDE_SHORT_TILE_M and (facts.d_qk, facts.d_v) in _SM120_THD_WIDE_SHORT_WIDTHS
    return fine


def _sm120_priced_tiles(caps: Capabilities, facts) -> bool:
    """A dense MHA half prefill at D64 / D128, unmasked or bottom-right causal: the graphs the tile prices were fitted on."""
    return (
        caps.sm_lo == 120
        and not (facts.is_fp8 or facts.is_mxfp8 or facts.thd or facts.has_paged_kv or facts.padded)
        and not (facts.has_sink or facts.has_bias or facts.window_left is not None or facts.right_band_widening)
        and facts.h_q == facts.h_kv
        and facts.d_qk == facts.d_v
        and facts.d_qk in (64, 128)
        and (not facts.causal or facts.bottom_right)
        and bool(facts.device_sm_count)
    )


def _sm120_split_model(tile_m: int, tile_n: int) -> dict:
    """choose_split_kv's constants for one general tile, in KV tiles of that tile. The serial combine stays in KV tiles of
    the tile: it was measured to scale with the tile."""
    price = _SM120_KV_TILE_PRICE[tile_m, tile_n]
    return dict(
        min_tiles=_SM120_SPLIT_KV_MIN_TILES,
        cta_cost=0.0,
        combine_cost=_SM120_COMBINE_PER_PARTIAL / price,
        combine_floor=_SM120_COMBINE_PER_PARTIAL / price,
        combine_launch=_SM120_COMBINE_LAUNCH / price,
    )


def _sm120_tile_cost(caps: Capabilities, facts, tile_m: int, tile_n: int) -> float:
    """The tile's launch at its best split, in the time of one 128 x 128 KV tile."""
    launch = _split_launch(caps, facts, tile_m, tile_n, None, 1)
    _, cost = split_kv_choice(
        q_tiles=launch.q_tiles,
        heads_q=launch.heads_q,
        batch=facts.b,
        kv_tiles=launch.kv_tiles,
        sm_count=facts.device_sm_count,
        combine_rows=facts.s_q * facts.h_q * facts.b,
        serial_combine=facts.s_q >= _SERIAL_COMBINE_MIN_SQ,
        **_sm120_split_model(tile_m, tile_n),
    )
    return _SM120_KV_TILE_PRICE[tile_m, tile_n] * cost


def _sm120_tiles(caps: Capabilities, facts) -> Tuple[int, int]:
    """(tile_m, tile_n) for the SM120 SDPA-forward prefill cell.

    A decode-shaped half graph (:func:`_sm120_decode_tile_m`) takes the decode
    tile at its stage width (``config_sm120.decode_kv_stage``). A dense MHA half
    graph (:func:`_sm120_priced_tiles`) takes the tile whose launch, at its own
    best split, :func:`split_kv_choice` prices cheapest (``_SM120_KV_TILE_PRICE``).
    The rule below covers every other graph.

    ``tile_m=64`` when the grid cannot fill the machine AND each CTA has enough
    KV tiles to amortize the extra Q-tile loop; a causal mask counts as a
    halved grid because it halves the work per CTA. ``tile_n`` is the first of
    ``config_sm120.kv_tile_preference`` that fits SMEM: 128 is fastest, but a
    wide head has no room for it (D>=208 in half, further out in FP8 -- its KV
    tile is a byte per element).

    Fit is a KERNEL property, so ``config_sm120.smem_bytes`` is the one
    implementation and the adapter's check calls it too. So is the tuning: an
    earlier revision of this template staged P through SMEM and wanted
    ``tile_n=64``. Re-measure when a kernel changes -- the sweeps are in PR #528
    (f16: regret 1.009 geomean, 1.054 worst) and PR #509 (fp8: 1.0046 geomean,
    1.039 worst over 30 seeded cells).

    Read those worst cases with care. Most cells here are within the ~1%
    run-to-run floor of each other, so a single sweep's worst cell is often
    noise: an unseeded run of the SAME code reported 1.155 at B1xH16xS2048
    causal, which the seeded repeat shows as a tie. What survives repetition is
    that the misses cluster on CAUSAL shapes, where the triangular mask shifts
    the per-CTA balance in a way `grid` alone does not capture.
    """
    decode_tile_m = _sm120_decode_tile_m(caps, facts)
    if decode_tile_m:
        return decode_tile_m, _sm120_decode_kv_stage(*_sm120_envelope(facts))
    if _sm120_priced_tiles(caps, facts):
        priced = [(m, n) for m, n in _SM120_KV_TILE_PRICE if m in caps.tile_ms and n in caps.tile_ns and _sm120_fits_smem(facts, m, n)]
        if priced:
            return min(priced, key=lambda tile: _sm120_tile_cost(caps, facts, *tile))
    preferred_tile_m = 64 if _sm120_prefers_tile_m_64(facts) else 128
    kv_order = kv_tile_preference(facts.d_qk, mxfp8=facts.is_mxfp8)
    # Prefer the selected query tile, then larger query tiles and faster KV tiles.
    candidate_tiles = sorted(
        (tile for tile in tile_domain(facts.d_qk, facts.d_v, facts.is_fp8 or facts.is_mxfp8) if not _sm120_is_decode_tile(tile[0])),
        key=lambda tile: (tile[0] == preferred_tile_m, tile[0], -kv_order.index(tile[1])),
        reverse=True,
    )
    for m, n in candidate_tiles:
        if m not in caps.tile_ms or n not in caps.tile_ns:
            continue
        if _sm120_fits_smem(facts, m, n):
            return m, n
    # Nothing fits: fall back to the smallest tile the kernel table admits for
    # the row, so the decline comes from the SMEM check rather than at build.
    admitted = [(m, n) for m, n in candidate_tiles if m in caps.tile_ms and n in caps.tile_ns] or candidate_tiles
    return min(admitted, key=lambda tile: (tile[1], tile[0]))


def _tile_points(spec: EngineSpec, facts) -> List[Tuple[Optional[int], Optional[int]]]:
    """Ordered (tile_m, tile_n) candidates: the rule's best guess first, then
    the rest of the SMEM-fitting domain for a caller that autotunes. Configs
    the kernel cannot fit are not runners-up — they would sit in the list only
    to decline at build."""
    caps = spec.capabilities
    if spec.name not in _TILE_RULE_CELLS:
        # No rule measured for this cell: its capability row has one point per
        # axis, so there is nothing to choose between anyway.
        return [(_sole(caps.tile_ms), _sole(caps.tile_ns))]
    best = _sm120_tiles(caps, facts)
    tile_choices = tile_domain(facts.d_qk, facts.d_v, facts.is_fp8 or facts.is_mxfp8)
    # The decode tiles are candidates on decode-shaped graphs only: elsewhere they
    # would only spend set-cap slots on a 16-row tile over a prefill grid.
    decode_shaped = _sm120_decode_tile_m(caps, facts) > 0
    domain = [
        (m, n)
        for m in caps.tile_ms
        for n in caps.tile_ns
        if (m, n) in tile_choices and _sm120_fits_smem(facts, m, n) and (decode_shaped or not _sm120_is_decode_tile(m))
    ]
    return sorted(domain or [best], key=lambda mn: (mn != best, mn[1] != best[1], -mn[0]))


def _prefer_paged_d256_lpt(facts) -> bool:
    """Qualified full-prefill envelopes; current lengths may change after capture."""
    return (
        facts.device_cc in ((10, 0), (10, 7))
        and facts.thd
        and facts.has_paged_kv
        and facts.bottom_right
        and facts.causal
        and facts.window_left is None
        and (facts.right_bound or 0) == 0
        and facts.dtype in (cudnn.data_type.BFLOAT16, cudnn.data_type.HALF)
        and (facts.d_qk, facts.d_v) == (256, 256)
        and facts.b == 1
        and (facts.h_q, facts.h_kv) in ((8, 1), (16, 2))
        and (4096 if facts.h_q == 8 else 2048) <= facts.s_q <= 16384
        and facts.s_q == facts.s_kv
        and facts.page_size in (16, 128)
        and not (facts.has_sink or facts.has_epilogue_gate)
    )


def _sm107_cluster_waves(facts) -> float:
    """Rubin causal grid size in waves: (batch, head, 256-row Q block) units per 2-CTA cluster."""
    return (int(facts.b) * int(facts.h_q) * -(-int(facts.s_q) // _SM107_CGA_Q_ROWS)) / ((facts.device_sm_count or _SM107_MEASURED_SMS) // 2)


def _sm90_d128_causal_walks(facts) -> bool:
    """Whether check_support gives a causal SM90 D128 graph of ``facts`` the walk's record (persistent, causal_walk 1,
    the NATURAL order unless pinned) rather than the one-tile record (the causal order): the choice a check_support
    without a pinned order makes, mirrored here because a graph-route plan carries its proposal as a pin. A record
    check_support then hands to the claim counter (api_dsl.D128_CAUSAL_CLAIM, past its gate) is persistent and NATURAL
    too, so the counter's switches do not move this answer. The walk's
    record needs api_dsl's switches at the walk (D128_INTRA_WG_OVERLAP, D128_PERSISTENT, D128_PERSISTENT_CAUSAL_WALK 2,
    as api_dsl._sm90_d128_persistence reads them) and a plan the route keeps (config_sm90.d128_causal_route, while
    D128_CAUSAL_WALK_ROUTE is on) at the device's SM count, the CTA count compile() gives the record. The switches are
    api_dsl's call-time module constants, read from the module once it is loaded; it imports torch, so this module does
    not load it, and until something does they hold the values it ships with (_SM90_D128_SHIPPED_SWITCHES; getattr on
    the absent module's None returns them)."""
    api = sys.modules.get("cudnn.sdpa.fwd.api_dsl")
    overlap, persistent, walk, route = (getattr(api, name, shipped) for name, shipped in _SM90_D128_SHIPPED_SWITCHES)
    if not (overlap and persistent and walk == 2):
        return False
    shape = (int(facts.b), int(facts.h_q), int(facts.h_kv), int(facts.s_q), int(facts.s_kv))
    return not (route and _sm90_d128_causal_route(shape, bool(facts.bottom_right), int(facts.device_sm_count or _SM90_MEASURED_SMS)))


def _sm107_fp8_swap_decode(caps: Capabilities, facts) -> bool:
    """A cc 10.7 per-tensor FP8 graph whose packed NATURAL candidate select_sm107_small_fp8_geometry resolves to swap-AB."""
    if not (caps.sm_lo == 107 and facts.is_fp8 and not facts.is_mxfp8 and facts.h_kv):
        return False
    from .kernels.sm107.d128_fp8_swap_ab.contract import Geometry as SwapAB
    from .kernels.sm107.small_fp8_contract import in_domain

    knobs = SdpaFwdKnobs(sched_policy=SCHED_NATURAL, pack_gqa=facts.h_q != facts.h_kv)
    return in_domain(facts) and isinstance(select_sm107_small_fp8_geometry(facts, knobs), SwapAB)


def _sched_points(caps: Capabilities, facts, *, d128: bool = False) -> List[Optional[int]]:
    """Ordered scheduler-policy candidates.

    The PRIMARY follows the measured preference for the graph's shape; the
    remaining domain follows for autotune. This is the one causal LPT/LPT_L2 oracle on
    the graph path — the adapters keep a None-input derivation only for
    standalone wrapper users who bypass ranking. ``d128`` asks for the SM90 row's
    128 x 128 sets (the dedicated D128 template, :func:`_sm90_d128_knob_sets`),
    whose causal walk record takes its own order; every other set leaves it False.
    """
    # The FLAVOR's domain, not the row-wide floor: a `sched_policies_by_d_shape`
    # claim (the Rubin f16 / FP8 (256, 256) LPT entries) must reach the ranking,
    # or LPT is only ever honoured when a caller REQUESTS the knob and is never
    # proposed for the first plan -- which is the whole point of claiming it.
    domain = effective_sched_policies(caps, facts)
    if len(domain) <= 1:
        return [_sole(domain)]
    if facts.thd and SCHED_NATURAL in domain:
        if caps.sm_lo == 90 and caps.score_stats_thd and SCHED_LPT in domain:
            # Long causal MLA walks put the most expensive tiles in the last wave under natural scheduling.
            prefer_lpt = facts.s_q >= 2048 and facts.h_q <= 128 and facts.window_left is None and not facts.right_band_widening
            return [SCHED_LPT, SCHED_NATURAL] if prefer_lpt else [SCHED_NATURAL, SCHED_LPT]
        # A ragged batch walks LIVE units through batch_remap over a
        # machine-sized grid. Only flavors with a THD policy decoder can tune
        # its ordering; the dense rectangular LPT decoder cannot serve it.
        # D64/D128/D256 half THD implements policy ordering within the live list.
        # Expose alternatives for tuning and prefer LPT only
        # for the measured prefill families below.
        if 100 <= caps.sm_lo < 120 and not (facts.is_fp8 or facts.is_mxfp8) and _selected_d_shape(caps, facts) in ((64, 64), (128, 128), (256, 256)):
            primary = SCHED_NATURAL
            # The SM100 d64 half THD prefill takes LPT under a sliding window
            # as well, with or without an attention sink.
            d64_banded = caps.sm_lo == 100 and (facts.d_qk, facts.d_v) == (64, 64) and facts.causal and facts.window_left is not None
            if (
                SCHED_LPT in domain
                and (_prefer_thd_pack_gqa(caps, facts) or (caps.sm_lo == 100 and (facts.d_qk, facts.d_v) == (64, 64) and facts.causal))
                and (facts.window_left is None or d64_banded)
                and not facts.right_band_widening
                and (not facts.has_sink or _sm107_paged_half(caps, facts) or d64_banded)
            ):
                # Packing does not remove the causal load imbalance: order the
                # live token tiles by their GPU-resident lengths. The decoder
                # still uses current lengths when a cached full-prefill plan
                # replays a prefix chunk, including tiny Q and low TP heads.
                # An attention sink changes nothing in that walk: on cc 10.7
                # paged THD (216 SMs, cuDNN 9.26 / 9.27, CUDA-graph replay) LPT
                # beat NATURAL on every sink cell measured -- 64/8 b128 q 1 / 4 /
                # 8 KV 2k 363 -> 269 us at cga2, 223 -> 178 us at cga1, b24 mixed
                # 61 -> 57 / 43 -> 41 us; 64/4 b128 225 -> 170 / 153 -> 129 us --
                # the same ranking as the sink-free twins.  The SM100 line keeps
                # the exclusion until it is measured there.
                primary = SCHED_LPT
            elif SCHED_LPT in domain and _prefer_paged_d256_lpt(facts):
                primary = SCHED_LPT
            elif (
                SCHED_LPT in domain
                and caps.sm_lo == 107
                and facts.causal
                and facts.window_left is None
                and not (facts.has_sink or facts.right_band_widening)
                and (
                    _selected_d_shape(caps, facts) == (64, 64)
                    or (_selected_d_shape(caps, facts) == (128, 128) and _sm107_cluster_waves(facts) <= _SM107_THD_LPT_MAX_WAVES)
                )
            ):
                # Unpacked cc 10.7 causal THD: LPT balances the triangle while the d128 grid is a few waves; the 1-CTA d64
                # flavor never measured behind NATURAL (rubin_sched_thd study, 2026-11-01).
                primary = SCHED_LPT
            return [primary] + sorted(domain - {primary})
        return [SCHED_NATURAL]
    causal_ish = facts.causal or facts.right_band_widening
    if caps.sm_hi == 80:
        # SM80's measured choices (see the adapter's flavor table): causal
        # always groups for L2; pure SWA prefers plain LPT only in the band
        # where the window walk is long enough to imbalance rows.
        if causal_ish:
            primary = SCHED_LPT_L2
        elif facts.window_left is not None and facts.window_left >= 0:
            primary = SCHED_LPT if 1024 <= facts.s_kv <= 16384 else SCHED_NATURAL
        else:
            primary = SCHED_NATURAL
    elif causal_ish and _sm120_d512_windowed(caps, facts):
        # Sliding window on the d512 flavor: a unit's K/V working set is a few
        # tiles whichever head it belongs to, so LPT_L2's per-KV-group batching
        # has nothing to protect in L2 and its row order only costs; the plain
        # heads-fastest LPT walk is the faster one for packed and unpacked units.
        primary = SCHED_LPT
    elif causal_ish and 107 <= caps.sm_lo < 120 and int(facts.h_q) == int(facts.h_kv):
        # Rubin (cc 10.7-11.x) without GQA: every KV head is read by exactly one Q head, so
        # LPT_L2 has no K/V sharing to group -- and it is not free (-10 % at
        # S=2K, see the constants above).  Plain LPT balances the triangle
        # while the grid is a few waves and costs at many, so choose by wave
        # count.  GQA shapes keep the L2 rule below (llama d128 H64/8 on the
        # same node: LPT_L2 +4..8 % over NATURAL at every S).  Rubin only until
        # the SM100 line is measured the same way.
        # The bound is the arch LINE, not `>= 107`: the SM120 rows sit at sm_lo=120 and
        # keep the SM100/SM120 L2-budget rule below (the wave-count constants above
        # are Rubin's cluster count and CGA rows, unmeasured on GeForce Blackwell).
        primary = SCHED_LPT if _sm107_cluster_waves(facts) <= _SM107_NO_GQA_LPT_MAX_WAVES else SCHED_NATURAL
    elif causal_ish and rubin_dense_d128_shared_leg(caps, facts) and _q_clusters_per_unit(caps, facts, None) == 1:
        # The cc 10.7 half row's shared d128 bodies (issue #1472) measured the one-cluster band their own way, so they
        # take this arm instead of the SM100 rule below.  Decode tile (S_q x PACK_G <= 128), a packed group, no window
        # and a cache of at least _SM107_DECODE_TILE_LPT_MIN_KV keys: plain LPT first (the measured 1-6 % median lead,
        # 11 % at 32k).  Everything else in the band keeps NATURAL first: a short cache (parity; the cells past 3 %
        # favour NATURAL), a sliding window (every unit's walk IS the window: GPT-OSS d64 SWA128 NATURAL 1.05-1.16
        # ahead), an unpacked unit (parity), and the packed cga2 prefill body one two-CTA cluster wide (128 < S_q x G
        # <= 512: 30 (cell, policy) pairs, median 1.013, LPT more than 3 % slower on 9 and never ahead; b128 64/4
        # q16 KV 1k 63 -> 67 us).  The other policy stays listed as the runner for autotune.
        if (
            _d128_decode_tile_fits(caps, facts)
            and _sm100_pack_g(caps, facts) > 1
            and facts.window_left is None
            and int(facts.s_kv) >= _SM107_DECODE_TILE_LPT_MIN_KV
        ):
            primary = SCHED_LPT
        else:
            primary = SCHED_NATURAL
    elif causal_ish and rubin_dense_d128_shared_leg(caps, facts) and _sm100_pack_g(caps, facts) > 1 and facts.window_left is not None:
        # Past one cluster, a sliding window on the packed shared prefill body (a GQA group under a band packs first,
        # _sm100_banded_gqa_packs): every packed unit walks the same window-bounded range, and the heads-fastest LPT
        # walk scatters the units that share a K/V window over the KV heads, so NATURAL's adjacent-tile order keeps
        # the window L2-resident -- MEASURED on the cc 10.7 board (216 SMs, cuDNN 9.26.0.51, CUDA-graph replay, kernel
        # time): b2 64/8 S4096 window 1024 NATURAL 214 us vs LPT 281 (1.31x; with a sink 215 vs 282), b8 64/8 S2048
        # window 512 373 vs 385, b1 64/8 S8192 window 2048 379 vs 393.  The unpacked Rubin body (the runner) keeps the
        # L2-budget rule below.
        primary = SCHED_NATURAL
    elif causal_ish and _d128_f16_flavor(caps, facts) and _q_clusters_per_unit(caps, facts, None) == 1:
        # One Q cluster per (batch, packed head) unit on the SM100 f16 row's
        # d128 flavor -- S_q * PACK_G <= 512: the decode tile's band
        # (S_q * PACK_G <= 128, one 128-row tile per unit -- decode and MTP)
        # and the one-cga2-cluster band above it (a chunk or speculative burst
        # of up to 512 / PACK_G tokens on the prefill tile).  Every unit walks
        # the same per-batch KV range with the same static tile weight, so LPT
        # has nothing to balance; LPT_L2's head grouping groups nothing when
        # the packed head IS the KV head (only the G / PACK_G packed heads of a
        # partially packed group).  Measured on B200 (S_kv=4096 paged, bf16,
        # bottom-right causal, kernel time): b=32 H=64/4 S_q=4 on the prefill
        # tile NATURAL 120.0 us vs LPT_L2 125.4 us (the decode tile keeps the
        # order); b=8 H=32/8 S_q=128 (512 rows, one cga2 cluster) NATURAL 62.9
        # us vs LPT_L2 65.3 us.  One row more restores the L2-budget rule
        # below.  The LPT variants stay behind as runners for autotune, as on
        # every causal graph.  (d256 32/2 packed at cga2 flips sign between
        # S_q=4 and 8 -- LPT_L2 / LPT / NATURAL 65.9 / 63.3 / 62.1 vs 64.8 /
        # 65.0 / 66.6 us -- so that flavor keeps the rule below until it is
        # measured on its own.)  On the cc 10.7 half row the shared d128 legs
        # take the arms above; its Rubin prefill body (the pre-folded scale)
        # keeps this rule -- NATURAL 1221 us vs LPT 1232 us at B128 64/8 Q8
        # KV2056 unpacked at cga2, parity, the LPT runner stays for autotune.
        primary = SCHED_NATURAL
    elif (
        causal_ish
        and caps.sm_lo == 100
        and not (facts.is_fp8 or facts.is_mxfp8)
        and _selected_d_shape(caps, facts) == (64, 64)
        and 1 in effective_cgas(caps, facts)
        and _d128_decode_tile_fits(caps, facts)
    ):
        # The d64 f16 decode tile (bottom-right causal MTP, S_q * PACK_G <= 128,
        # api_dsl._D64_DECODE_TILE_ROWS): one Q tile per (packed head, batch),
        # so every unit walks the same per-batch KV range and LPT has nothing
        # to balance -- the d128 decode band's reasoning above, on the flavor
        # whose prefill runs 256-row cga1 CTAs rather than cga2 clusters; its
        # band above the decode tile is unmeasured and keeps the L2-budget rule.
        primary = SCHED_NATURAL
    elif (
        causal_ish
        and facts.window_left is not None
        and _sm100_small_fp8(caps, facts)
        and facts.h_kv
        and facts.s_q * (facts.h_q // facts.h_kv) <= _D128_DECODE_TILE_ROWS
    ):
        # Windowed per-tensor FP8 decode on the SM100 / SM103 D64 / D128 bodies, one Q tile per (KV head, batch) unit: every
        # unit walks the same window, so neither LPT variant has load to balance or a head's K / V to keep in L2.
        primary = SCHED_NATURAL
    elif causal_ish and _sm107_fp8_swap_decode(caps, facts):
        # The cc 10.7 per-tensor FP8 decode the swap-AB body serves: it schedules only NATURAL, so an LPT set would fall back
        # to the multi-Q body, which runs these decode-shaped launches slower.
        primary = SCHED_NATURAL
    elif _sm100_mxfp8_d128_unpacked_causal_cga1(caps, facts):
        # Its cga1 leg runs LPT_L2 first (measured with the width, see the predicate); LPT stays the runner.
        primary = SCHED_LPT_L2
    elif causal_ish and caps.sm_lo == 100 and facts.is_mxfp8 and _selected_d_shape(caps, facts) == (128, 128):
        # SM100 d128 MXFP8 (sm100/d128_mxfp8_multi_q/kernel.py), measured at the cga2 pair: plain LPT beats the L2-budget
        # arm's LPT_L2 on EVERY measured causal shape -- MEASURED on B200 (cc 10.0,
        # 148 SMs, 2026-09-22; CUPTI device time, L2 flushed per launch, 3 rounds,
        # one process per slot, controls <= 0.35 %): LPT over LPT_L2 +5.1 / +7.2 /
        # +5.0 / +4.3 / +7.9 / +10.4 % at B1 H24/8 S16K / S8K / S32K, B1 H128/128
        # S16K, B1 H8/8 S4K, B4 H24/8 S4K (GQA 1 and 3, 1.7-111 waves, 1-8 MiB per
        # head), and on three of the six LPT_L2 is slower than NATURAL.  O / Stats /
        # Amax_O are bitwise identical across the three policies, so this moves
        # only the PROPOSAL: LPT_L2 stays the first runner through order[SCHED_LPT]
        # for autotune and the row's domain is untouched.  The per-tensor FP8 d128
        # row measured SHAPE-DEPENDENT on the same node (LPT +2.9..+4.0 % at S=4K,
        # LPT_L2 +0.5..+0.9 % at S=16K, S=8K / 32K inside 1.5x their control) and
        # keeps the L2-budget arm below, unchanged; the other MXFP8 flavors
        # (d192x128 / d256 / d512) and the Rubin rows are unmeasured here and unchanged.
        # Row-keyed (``caps.sm_lo == 100`` names a cc RANGE, not a device): this also
        # proposes LPT on cc 10.3, where LPT vs LPT_L2 is unmeasured; it follows the
        # existing B200-measured precedent of the decode-tile arm above, keyed the same way.
        primary = SCHED_LPT
    elif (
        causal_ish
        and 107 <= caps.sm_lo < 120
        and (facts.is_fp8 or facts.is_mxfp8)
        and _selected_d_shape(caps, facts) == (128, 128)
        and int(facts.h_q) != int(facts.h_kv)
        and int(facts.s_kv) * (int(facts.d_qk) + int(facts.d_v)) < _SM107_QUANT_D128_GQA_LPT_MAX_HEAD_BYTES
    ):
        # Quantized d128 with GQA under a causal band on the 107 line: plain LPT first, LPT_L2 the runner.
        primary = SCHED_LPT
    elif (
        causal_ish
        and 107 <= caps.sm_lo < 120
        and facts.is_fp8
        and not facts.is_mxfp8
        and _selected_d_shape(caps, facts) == (128, 128)
        and facts.h_kv
        and 128 % (facts.h_q // facts.h_kv) != 0
        and facts.s_q <= 2 * (128 // (facts.h_q // facts.h_kv))
    ):
        # The cc 10.7 per-tensor FP8 multi-Q body packing a whole non-dividing group (dead tail rows), decode-shaped: one
        # Q cluster per (KV head, batch) unit, all walking the same cache, so LPT_L2's head grouping has nothing to keep in
        # L2 and only reorders units.
        primary = SCHED_NATURAL
    elif causal_ish and d128 and not facts.thd and _sm90_d128_causal_walks(facts):
        # The SM90 row's 128 x 128 tile (the D128 template; ``d128``, _sm90_d128_knob_sets), on a causal plan
        # check_support gives the walk's record (_sm90_d128_causal_walks): its
        # persistent loop walks the work in NATURAL order, a head's Q tiles side by side, so they run at once on
        # neighbouring CTAs and share the head's K and V in L2 (the stride deals its rounds straight or snaked by the
        # planner's busiest-CTA cost). MEASURED on an H100 SXM (2026-11-06, Nsight, 8 causal shapes): the LPT_L2 walk
        # read K and V from HBM 1.26 to 2.16 times the read-once floor where cuDNN 9.27 read it once; the NATURAL stride
        # read it 1.00 to 1.03 times. A graph-route plan carries this knob, and the adapter honours a carried knob as a
        # pin, so the proposal here is what a causal D128 graph runs. LPT and LPT_L2 stay behind for autotune. A plan
        # the route sends one tile per CTA takes the causal rule below instead, the order the one-tile record keeps and
        # the route was measured on (config_sm90.D128_ROUTE_MAX_L).
        primary = SCHED_NATURAL
    elif causal_ish:
        # SM100/SM120: balance the triangular load; pick the LPT variant by
        # whether one head's K+V working set fits the L2 budget.
        elem = 1 if (facts.is_fp8 or facts.is_mxfp8) else 2
        one_head_bytes = int(facts.s_kv) * (int(facts.d_qk) + int(facts.d_v)) * elem
        primary = SCHED_LPT_L2 if one_head_bytes <= _SM100_L2_BUDGET_BYTES else SCHED_LPT
        if (
            caps.sm_lo == 100
            and not (facts.is_fp8 or facts.is_mxfp8)
            and _selected_d_shape(caps, facts) == (192, 128)
            and int(facts.h_q) == int(facts.h_kv)
            and facts.window_left is None
        ):
            # SM100 d192x128 f16/bf16 without GQA: the plain LPT walk while the causal grid is at most
            # _SM100_D192_LPT_MAX_WAVES waves of 512-row pair units; above that the L2-grouped walk, except on cc 10.3
            # with more (batch, head) K/V streams than SMs, which keeps the natural walk.
            sm_count = int(facts.device_sm_count or _SM100_MEASURED_SMS)
            streams = int(facts.b) * int(facts.h_q)
            waves = (streams * -(-int(facts.s_q) // _SM100_D192_PAIR_ROWS)) / (sm_count // 2)
            if waves <= _SM100_D192_LPT_MAX_WAVES:
                primary = SCHED_LPT
            elif tuple(facts.device_cc or ()) == (10, 3) and streams > sm_count:
                primary = SCHED_NATURAL
            else:
                primary = SCHED_LPT_L2
        elif caps.sm_lo == 100 and _selected_d_shape(caps, facts) in ((128, 128), (64, 64)) and one_head_bytes < _SM100_D128_LPT_L2_MIN_BYTES:
            # The SM100 d128 / d64 f16 and per-tensor FP8 kernels: below a few
            # MiB per head the K/V of a head stays L2-resident under ANY walk, so
            # LPT_L2's head grouping only costs balance.  MEASURED on B200
            # (cuDNN 9.30 yardstick, profiler kernel sums, 2026-09-28), LPT vs
            # LPT_L2: llama 64/8 bf16 S=2K unpacked 1.14x vs 1.23x, S=8K packed
            # 1.04x vs 1.07x, S=32K packed 1.11x vs 1.07x (16 MiB/head: L2 wins);
            # e4m3 64/64 S=2K cga1 1.19x vs 1.33x, 64/8 S=2K/8K packed equal.
            primary = SCHED_LPT
        if (
            tuple(facts.device_cc or ()) == (12, 1)
            and caps.sm_lo == 120
            and not (facts.is_fp8 or facts.is_mxfp8)
            and _selected_d_shape(caps, facts) in ((64, 64), (128, 128))
            and facts.window_left is None
            and int(facts.b) * int(facts.h_q) > int(facts.device_sm_count or _SM121_MEASURED_SMS)
        ):
            # GB10 (cc 12.1: 48 SMs, 24 MiB L2, LPDDR5X): with more (batch, head) streams than SMs the natural walk
            # keeps each resident wave on a few heads' K/V, while both LPT walks spread it over as many heads as there
            # are SMs -- the cc 10.3 d192 rule above, measured here on the d64 / d128 half kernels.  MEASURED on GB10
            # (cuDNN 9.27.0.42, bf16, bottom-right causal dense prefill, every policy of the 128x128 tile timed
            # round-robin): a 145-cell MHA grid (b 1-16, h 8-32, S 512-8192) and a 320-cell holdout off it (b 3-12,
            # h 12-40, GQA 1 / 4 / 8, S 768-6144); against LPT_L2 first, NATURAL/LPT_L2 ran 0.49x at b*h = 512 and 1.08-1.11x
            # at b*h <= 16, and the rule took the holdout's geomean regret from 1.384 to 1.005, two of 320 cells over 3 % slower
            # (max 1.083x, within run-to-run spread).
            # RTX 5060 Ti / PRO 6000 (cc 12.0) keep the L2-budget rule: LPT_L2 measured even or ahead there.
            primary = SCHED_NATURAL
        elif tuple(facts.device_cc or ()) == (12, 1) and _sm120_priced_tiles(caps, facts) and facts.d_qk == 128 and 4096 <= facts.s_q == facts.s_kv <= 16384:
            primary = SCHED_NATURAL
    else:
        primary = SCHED_NATURAL
    order = {SCHED_LPT_L2: (SCHED_LPT, SCHED_NATURAL), SCHED_LPT: (SCHED_LPT_L2, SCHED_NATURAL), SCHED_NATURAL: (SCHED_LPT, SCHED_LPT_L2)}
    # The primary may be outside a row's DOMAIN (the SM107 f16 rows and the
    # d256 / d512 flavors carry no SCHED_LPT_L2 -- their kernels do not thread
    # its decode inputs).  Fall back along the
    # SAME preference order rather than to NATURAL: dropping straight to NATURAL
    # cost a causal Rubin FP8 graph the LPT load-balancing win, and listed
    # NATURAL twice ([0, 1, 0]), burning an autotune slot on a duplicate plan.
    # When the primary IS in domain this is byte-identical to the old form
    # (order[primary] never contains primary).
    chosen = next((p for p in (primary, *order[primary]) if p in domain), SCHED_NATURAL)
    runners = [p for p in order[primary] if p in domain and p != chosen]
    # A mask-free graph gains nothing from either LPT remap — the grid is
    # already balanced — so don't spend autotune slots on them.
    if not causal_ish and facts.window_left is None:
        runners = []
    return [chosen, *runners]


def select_d192_auto_knobs(
    params: Sm100TemplateParams,
    *,
    pertensor: bool,
    s_q: int,
    s_kv: int,
    paged: bool = False,
    has_sink: bool = False,
    gqa_ratio: int = 1,
    device_cc: Optional[tuple[int, int]] = None,
) -> tuple[int, int]:
    """Select the measured D192 scheduler and CGA defaults.

    This function is shared by graph heuristics and standalone callers. It
    chooses public knobs only; lowering canonicalizations and private codegen
    fields are derived separately in ``config_sm100``.  ``paged`` / ``has_sink`` /
    ``gqa_ratio`` (Q heads per KV head) / ``device_cc`` (the build target) are
    the facts the half-input single-CTA rule reads; the graph-side ``params``
    carry their defaults, and a caller that passes no target gets the pair.
    """

    if params.split_kv > 1:
        return SCHED_NATURAL, 2

    fp8 = params.dtype_qkv in (DTYPE_E4M3, DTYPE_E5M2)
    mxfp8 = fp8 and not pertensor
    window_left = params.window_left
    window_right = params.window_right
    top_left = not params.bottom_right or d192_square_br_as_tl(params, s_q=s_q, s_kv=s_kv)

    mx_dense_mid_causal_cga1 = (
        mxfp8
        and not params.thd_varlen
        and window_left is None
        and window_right == 0
        and top_left
        and 4096 < s_kv <= 8192
        and (params.dtype_qkv == DTYPE_E5M2 or s_q >= 4096)
    )
    sched_policy = SCHED_NATURAL if mx_dense_mid_causal_cga1 else params.sched_policy

    pt_cga1 = (
        pertensor
        and not params.thd_varlen
        and (
            window_left is not None
            or (params.dtype_qkv == DTYPE_E5M2 and window_right is None)
            or (params.dtype_qkv == DTYPE_E4M3 and params.dtype_o in (DTYPE_E4M3, DTYPE_E5M2) and window_left is None and window_right == 0 and top_left)
        )
    )

    mx_cga1 = False
    if mxfp8:
        masked = window_right is not None
        sliding = window_left is not None
        if params.thd_varlen:
            if params.dtype_qkv == DTYPE_E5M2 and not masked:
                mx_cga1 = True
            elif masked and sliding:
                min_s_kv = 4096 if params.dtype_qkv == DTYPE_E4M3 else 2048
                mx_cga1 = s_kv >= min_s_kv
            elif masked:
                mx_cga1 = s_kv >= 2048
        elif masked:
            mx_cga1 = params.dtype_qkv == DTYPE_E4M3 or sliding or s_kv <= 4096
    mx_cga1 = mx_cga1 or mx_dense_mid_causal_cga1

    # Half input, dense MHA, unsplit, plain mask (top-left causal or none): the single-CTA tile wherever the 2-CTA
    # pair's second CTA would have no rows -- a tail of at most 256 rows past a 512-row multiple (that CTA still
    # walks the pair's whole union KV range) -- and on the one 512-row sequence, where the pair's two wasted
    # diagonal steps outweigh the tile's own.  The tile's K ring releases per TMA D-subtile, V is double-buffered
    # (config_sm100.CfgD192.K_SUB / STAGES_V) and its unit prologue loads K and V ahead of the Q u O alias wait --
    # the LPT walk below pays only together with that prologue order.  MEASURED on B300 (cuDNN 9.30
    # yardstick, harness medians, 2026-10-22; cga2 / cga1, ms): S 128 b256 0.948 / 0.505, S 256 b128 0.736 / 0.443,
    # S 512 b64 0.583 / 0.564, S 768 b32 0.629 / 0.516, S 1280 b16 0.632 / 0.587, S 1792 b16 1.034 / 0.990; at the
    # other 512-row multiples (S 1024 0.753 / 0.811, S 2048 0.161 / 0.172, S 4096 0.483 / 0.497) and where the
    # tile's own last unit is the half-empty one (S 384 0.475 / 0.568) the pair stays ahead.  The single-CTA tile
    # walks LPT up to 1536 rows (NATURAL -> LPT: S 256 0.530 -> 0.443, S 512 0.620 -> 0.564, S 1280 0.613 -> 0.587)
    # and NATURAL above (S 1792 1.042 vs 0.990); a mask-free graph has nothing to balance.
    # GQA, paged, sink, THD, SWA, bottom-right, padded and non-square (S_kv != S_q) graphs keep the pair: not
    # measured on the tile.  So does every other target: the rule is measured on cc 10.0 / 10.3, and the SM107 d192
    # tile has no single-CTA configuration (config_sm107.make_cfg_d192 rejects it) although the standalone adapter
    # asks this selector there.
    half_pair_tail_cga1 = (
        not fp8
        and device_cc is not None
        and tuple(device_cc) in ((10, 0), (10, 3))
        and not params.thd_varlen
        and not paged
        and not has_sink
        and gqa_ratio == 1
        and window_left is None
        and window_right in (None, 0)
        and not params.bottom_right
        and not params.seq_q_lens_present
        and not params.seq_kv_lens_present
        and s_kv == s_q
        and (0 < s_q % 512 <= 256 or s_q == 512)
    )
    if half_pair_tail_cga1:
        sched_policy = SCHED_LPT if (window_right == 0 and s_q <= 1536) else SCHED_NATURAL
    return sched_policy, 1 if pt_cga1 or mx_cga1 or half_pair_tail_cga1 else 2


def select_d256_auto_knobs(
    params: Sm100TemplateParams,
    *,
    pertensor: bool,
    s_q: int,
    s_kv: int,
    device_cc: Optional[tuple[int, int]] = None,
    paged: bool = False,
) -> tuple[int, int]:
    """Select the measured D256 scheduler and CTA geometry: the 2-CTA pair for f16 and for the cc 10.7 MXFP8 dense
    unsplit legs (config_sm100.d256_mxfp8_pair_leg), one CTA for the other quantized legs."""

    fp8 = params.dtype_qkv in (DTYPE_E4M3, DTYPE_E5M2)
    if not fp8:
        return params.sched_policy, 2
    if params.split_kv > 1 or params.thd_varlen:
        return SCHED_NATURAL, 1
    cga = 2 if d256_mxfp8_pair_leg(device_cc=device_cc, pertensor=pertensor, thd=params.thd_varlen, paged=paged, split_kv=params.split_kv) else 1

    no_mask = params.window_left is None and params.window_right is None and not params.seq_kv_lens_present
    if no_mask:
        return SCHED_NATURAL, cga

    top_left = not params.bottom_right or d256_square_br_as_tl(params, s_q=s_q, s_kv=s_kv)
    pt_lpt_l2 = (
        pertensor
        and params.window_left is None
        and params.window_right is not None
        and not params.seq_kv_lens_present
        and top_left
        and _ceil_div(s_q, 256) >= 16
    )
    if pt_lpt_l2:
        return params.sched_policy, cga
    return SCHED_LPT, cga


def select_d512_auto_knobs(params: Sm100TemplateParams) -> tuple[int, int]:
    """Select the measured D512 scheduler and fixed MXFP8 CTA1 geometry."""

    if params.thd_varlen:
        return SCHED_NATURAL, 1
    if params.window_right is not None:
        return SCHED_LPT, 1
    return params.sched_policy, 1


# --- d128 decode-shaped launches (SM100-line f16/bf16) ----------------------
#
# The SM100 f16 row's (128, 128) flavor has two tiles behind TILE_CGA_M
# (_d128_decode_tile_fits below): cga1 IS the decode tile -- one independent
# 128-row CTA per (batch, packed head) unit, sm100/d128_f16_single_q/kernel.py -- and
# cga2 the prefill pipeline, 512 rows per cluster.  The rules here measure a
# unit by its live rows, S_q * PACK_G -- the kernel's packed subgroup (the
# whole GQA group when it divides the tile, its largest divisor that does
# under partial PackGQA, 96/8 -> 4; 1 unpacked), not the raw ratio G:
#
#   * width: cga1 while one decode tile covers the unit (select_d128_auto_cga,
#     the one rule behind _d128_decode_tile_fits on the graph path and the
#     standalone adapter's default in api_dsl.SdpaFwdDslSm100.template_params);
#   * scheduler: NATURAL first while one cga2 cluster covers the unit -- the
#     decode tile's band and the band above it up to 512 rows (_sched_points;
#     the cc 10.7 shared legs re-measured that band and lead the packed decode
#     tile with plain LPT from a 2k cache, _SM107_DECODE_TILE_LPT_MIN_KV);
#   * split: the wave-cost model sees the true CTA count (ctas_per_tile=1 at
#     cga1), so a small-batch decode splits finer than the cga2 plan did --
#     b=8 h=64/4 S_q=1 S_kv=4096 paged bf16, B200 kernel time: SPLIT_KV=4 at
#     27.5 us where the cga2 plan split in two at 39.1 us -- and choose_split_kv
#     carries two corrections that band exposed at its edges.  The unsplit leg
#     pays no combine, so a many-row chunk no longer splits (b=8 h=32/8 S_q=64
#     paged bottom-right, 16384 combine rows: split 2 measured 75.0 us against
#     67.6 us unsplit; dense b=4 h=32/8 S_q=128 causal at cga2: 155.5 vs 120.2
#     us), and a lone combine block's serial walk over its partials is priced
#     at its latency floor, so a few-unit b=1 launch stops one power of two
#     short of the full wave (h=16/2 S_kv=32768: split 32 at 39.7 us where 64
#     measured 50.8; h=64/4 S_kv=4096: split 8 at 20.3 us where 16 measured
#     22.3).  Neither correction is d128's alone: the floor moves the d256
#     paged b=1 h=64/4 S_q=1 S_kv=4096 lead from split 16 (29.8 us) to 8
#     (24.5 us), and the unsplit-leg accounting the d256 / d192x128 2k-KV chunk
#     leads (choose_split_kv's docstring).
#
# Provenance: the split-model numbers above were measured on the d128 prefill
# kernel's cga1 configuration (one 256-row Q/O-aliased CTA per unit), the
# width the graph path led with before the decode tile took over TILE_CGA_M=1
# (PR #1094).  The model's inputs are unchanged on the decode tile (one CTA
# per unit, 128-row KV tiles, the shared sm100/split_combine), so the choices
# carry over; the floor is expressed in KV tiles of MAIN-kernel time, and a
# decode-tile KV tile may run faster than the prefill kernel's, so a
# re-measurement on the decode tile could only raise it.
_D128_SHAPE = (128, 128)


def _d128_f16_flavor(caps: Capabilities, facts) -> bool:
    """The d128 flavor of the half-precision rows whose (128, 128) cga domain
    holds two tiles (cga1 the decode tile, cga2 the prefill pipeline): the SM100
    f16 row and, since issue #1472, the cc 10.7 f16 row (the shared tile compiled
    for cc 10.7); the fp8 / mxfp8 rows keep d128 on the row-wide cga2
    (``caps.sm_lo == 100`` names the cc 10.0-10.6 range, 107 the cc 10.7+ line)."""
    return (
        caps.sm_lo in (100, 107)
        and _selected_d_shape(caps, facts) == _D128_SHAPE
        and not (facts.is_fp8 or facts.is_mxfp8)
        and any(shape == _D128_SHAPE for shape, _ in caps.cgas_by_d_shape)
    )


def _sm100_pack_g(caps: Capabilities, facts) -> int:
    """The heads a packed set folds into one Q tile row-group -- the kernel's
    ``Cfg.PACK_G`` (:func:`_pack_gqa_group`: the whole ratio G when it divides
    the tile, its largest divisor that does under partial PackGQA, 96/8 -> 4);
    1 when the row cannot pack this graph (MHA, THD, an epilogue gate, or a
    ratio with no factor in common with the tile). A (batch, packed head) unit
    holds ``S_q * PACK_G`` live rows, so this -- not the raw ratio -- is what
    the one-cluster scheduler rule measures the unit by."""
    return _pack_gqa_group(caps, facts, 128, _pack_gqa_eligible(caps, facts, 128))


def _q_clusters_per_unit(caps: Capabilities, facts, cga: Optional[int]) -> int:
    """Q clusters one (batch, packed head) unit launches at cluster width ``cga``
    (``None`` = the flavor's default width, the cga2 prefill cluster)."""
    return _ceil_div(facts.s_q * _sm100_pack_g(caps, facts), _pack_gqa_tile_q(caps, facts, 128, cga))


def select_d128_auto_cga(*, s_q: int, pack_g: int, thd: bool, thd_decode_leg: bool = False) -> int:
    """The d128 f16 cluster width for a unit of ``S_q * pack_g`` live rows:
    cga1 -- the decode tile -- when one of its 128-row tiles covers them
    (``cga_tile_m(128, 1)``, config_sm100.CfgD128Decode), cga2 -- the prefill
    pipeline -- otherwise.  A ragged (THD) graph keeps cga2 unless it rides the
    decode tile's ragged-Q leg (``thd_decode_leg``: S_q(max) == 1 over paged
    KV, engines._thd_decode_leg); the prefill tile's THD_VARLEN leg is the only
    other ragged form, and engines.mismatch / api_dsl.check_support decline a
    pinned cga1 there.  The one rule behind the graph path
    (:func:`_d128_decode_tile_fits`, which derives ``pack_g`` from the
    candidate's packing) and the standalone adapter's default width
    (api_dsl.SdpaFwdDslSm100.template_params)."""
    if thd and not thd_decode_leg:
        return 2
    return 1 if s_q * pack_g <= cga_tile_m(128, 1) else 2


def _sm100_params_from_facts(facts, *, split_kv: int, sched_policy: int) -> Sm100TemplateParams:
    dtype_codes = {
        cudnn.data_type.FP8_E4M3: DTYPE_E4M3,
        cudnn.data_type.FP8_E5M2: DTYPE_E5M2,
        cudnn.data_type.BFLOAT16: DTYPE_BF16,
        cudnn.data_type.HALF: DTYPE_FP16,
    }
    return Sm100TemplateParams(
        dtype_qkv=dtype_codes[facts.dtype],
        dtype_o=dtype_codes.get(facts.dtype_o, -1),
        window_left=facts.window_left,
        window_right=(facts.right_bound if facts.right_band_widening else 0 if facts.causal else None),
        bottom_right=facts.bottom_right,
        seq_kv_lens_present=facts.padded,
        seq_q_lens_present=facts.seq_q_trim,
        sched_policy=sched_policy,
        thd_varlen=facts.thd,
        split_kv=split_kv,
    )


# The d128 decode tile's Q rows per CTA (config_sm100.CfgD128Decode: TILES_Q=1 x
# TILE_M=128 x CTA_MMA=1).  The SM100 f16 row's (128, 128) flavor has two
# tiles behind TILE_CGA_M: cga2 is the prefill pipeline (512 rows per
# cluster), cga1 the decode tile (sm100/d128_f16_single_q/kernel.py).
_D128_DECODE_TILE_ROWS = 128
# The d64 f16 decode tile's Q rows (api_dsl._D64_DECODE_TILE_ROWS): the one d64 leg
# narrower than the flavor's 256-row cga1 prefill, selected by the adapter once
# S_q x packed heads fit it (and the cga knob is unset or 1).
_D64_DECODE_TILE_ROWS = 128


def _d128_dense_two_widths(caps: Capabilities, facts) -> bool:
    """A dense d128 half graph both widths serve at any S_q: the SM100 f16 row and the cc 10.7 shared leg."""
    sm100_dense = _sm100_f16(caps, facts) and _d128_f16_flavor(caps, facts) and not facts.thd and not facts.has_paged_kv
    return sm100_dense or rubin_dense_d128_shared_leg(caps, facts)


def d128_dense_waves(caps: Capabilities, facts, pack_gqa: Optional[bool] = None) -> Optional[Tuple[int, int]]:
    """(decode-tile waves, cga2 waves) of a dense d128 half graph both widths serve; ``None`` elsewhere."""
    if not _d128_dense_two_widths(caps, facts):
        return None
    if pack_gqa is None:
        pack_gqa = _pack_gqa_eligible(caps, facts, _D128_DECODE_TILE_ROWS)
    pack_g = _pack_gqa_group(caps, facts, _D128_DECODE_TILE_ROWS, pack_gqa)
    units, rows = facts.b * (facts.h_q // pack_g), facts.s_q * pack_g
    sms = facts.device_sm_count or (_SM107_MEASURED_SMS if caps.sm_lo == 107 else 148)
    return (
        _ceil_div(units * _ceil_div(rows, _D128_DECODE_TILE_ROWS), sms),
        _ceil_div(units * _ceil_div(rows, 4 * _D128_DECODE_TILE_ROWS), sms // 2),
    )


def _d128_dense_cga1_waves_win(caps: Capabilities, facts, pack_gqa: Optional[bool] = None) -> bool:
    """Whether the dense d128 decode tile beats the cga2 prefill cluster on wave count (_D128_CGA2_WAVE_COST)."""
    waves = d128_dense_waves(caps, facts, pack_gqa)
    return waves is not None and facts.s_kv < _D128_CGA1_MAX_KV and waves[0] <= _D128_CGA2_WAVE_COST * waves[1]


def _d128_decode_tile_fits(caps: Capabilities, facts, pack_gqa: Optional[bool] = None) -> bool:
    """Whether one d128 decode tile covers a KV head's live Q rows.

    ``S_q * pack_g <= 128`` with ``pack_g`` the CANDIDATE's own packing:
    ``pack_gqa=True`` is the packed leg (one unit carries the packed group
    ``p = Cfg.PACK_G`` -- the whole GQA group ``G`` when it divides the tile,
    else its largest divisor that does (partial PackGQA: 96/8 packs 4) --
    ``p`` rows per token), ``False`` the unpacked one (one head, ``S_q`` rows),
    and ``None`` -- the graph-level question -- reads as the packed leg when
    the row can pack this graph, which is the leg a decode-shaped graph
    proposes first.  The fit is a property of the candidate, not the graph:
    at ``S_q * p > 128 >= S_q`` the packed leg keeps the prefill tile while
    the unpacked runner-up rides the decode tile.  THD: the decode tile has no
    THD_VARLEN leg; a ragged graph rides it only as the ragged-Q-over-paged-KV
    leg (``engines._thd_decode_leg``: S_q(max) == 1, page pools, ragged Stats)
    and keeps the prefill tile otherwise.  Measured on B200 (b=32, H=64/4,
    d128, S_kv=4096, page 16, bf16): the prefill tile at cga2 119 us, the
    decode tile 49 us -- see the kernel docstring; at S_q * G > 128 the prefill
    tile's second sub-tile is live and cga2's collective MMA halves per-CTA K/V
    traffic, so the rule stops there rather than at a measured crossover.
    """
    thd_decode_leg = bool(facts.thd and _thd_decode_leg(caps, facts))
    if facts.thd and not thd_decode_leg:
        return False
    if pack_gqa is None:
        pack_gqa = _pack_gqa_eligible(caps, facts, _D128_DECODE_TILE_ROWS)
    # The kernel's HEADS_PER_TILE for this leg (1 unpacked): the launch the
    # split model sees, and the rows one unit really carries.
    pack_g = _pack_gqa_group(caps, facts, _D128_DECODE_TILE_ROWS, pack_gqa)
    return select_d128_auto_cga(s_q=facts.s_q, pack_g=pack_g, thd=facts.thd, thd_decode_leg=thd_decode_leg) == 1


# Longest average per-tile K/V walk (keys) at which the packed MXFP8 d128 leg still takes the single 256-row CTA
# (causal: half of S_kv; sliding window: the window plus one tile).  Causal S=2K / S=4K and window 1024 sit at or
# below it, causal S=8K and above keep the cga2 pair -- see _auto_sched_cga.
_SM100_MXFP8_D128_CGA1_MAX_WALK = 2048


def _sm100_mxfp8_d128_unpacked_causal_cga1(caps: Capabilities, facts) -> bool:
    """Dense causal MXFP8 d128 on the SM100 row whose group cannot pack (MHA, or a ratio that does not divide the tile)
    and whose 256-row cga1 grid fills at least one wave: these run cga1 with LPT_L2, measured faster than the cga2 / LPT
    pair on B200 and B300 (O bit-identical across the knobs).  Packed groups keep the pair and LPT, which is faster
    there; sub-wave grids keep the pair.  Windows and non-causal graphs are unmeasured and keep the rules below."""
    if not (caps.sm_lo == 100 and facts.is_mxfp8 and _selected_d_shape(caps, facts) == (128, 128)):
        return False
    if not facts.causal or facts.window_left is not None or facts.thd or facts.has_paged_kv:
        return False
    if facts.h_q != facts.h_kv and _pack_gqa_eligible(caps, facts, 128):
        return False
    sms = facts.device_sm_count or 148
    return facts.b * facts.h_q * _ceil_div(facts.s_q, 256) >= sms


def _in_flavor_sched_domain(caps: Capabilities, facts, selected: int, seed: int) -> int:
    """``selected`` when the selected flavor's scheduler domain honours it, else ``seed`` (drawn from that
    domain by the caller), else the domain's lowest policy.  The measured D192 / D256 / D512 pickers answer
    for the SM100 kernels; a row whose kernel of that flavor threads no LPT inputs (the cc 10.7 MXFP8 row at
    (256, 256)) claims NATURAL only, and a set outside the domain is dropped by recommend()'s re-validation --
    which cost every masked d256 MXFP8 graph on cc 10.7 its FALLBACK entry and its leading A set (only the
    NATURAL runner survived)."""
    domain = effective_sched_policies(caps, facts)
    if selected in domain:
        return selected
    return seed if seed in domain else min(domain)


def _resident_arm_tile_n(spec: EngineSpec, facts, default: Optional[int]) -> Optional[int]:
    """The KV tile width of a plan on the Rubin small head-dim tiles: the knob sweep's measured table,
    ``config_sm107.sm107_tile_n_pick`` -- 64 for a bias TOGETHER WITH a kv_mask (any form; for the fp32 ADDITIVE vector it is also
    the only width that serves the pair, ``SM107_FP32_VECTOR_WITH_BIAS_TILE_N``: the 128-wide rendering spills on the softmax role and
    ``engines._bias_arm_decline`` refuses an explicit 128 typed), for a bias at one or two 128-wide kv tiles and for the plain / bias
    body on the padding leg at the 32-wide tile (the 64-wide one up to two tiles); 128 everywhere else -- the ``sm107_bias_auto_cga``
    idiom for the other knob of the form.  The engine row evaluates the pair / one-batch-entry form at the same width
    (``engines._bias_arm_decline``) and the adapter defaults to it (rule 8b').  Every plan off those tiles keeps ``default``."""
    caps = spec.capabilities
    selected = _selected_d_shape(caps, facts, None)
    domain = dict(caps.tile_ns_by_d_shape).get(selected)
    if selected is None or domain is None:
        return default
    if caps.sm_lo == 100:
        # The SM100 small tiles: the same question through config_sm100.sm100_tile_n_pick (128 unless the fp32 vector WITH a bias, which the
        # 128-wide rendering does not serve, the bias body on the PADDING leg inside the 64-wide resident budget (measured on GB200), or the
        # BUDGET rule); the row's _bias_arm_decline and the adapter read the same arithmetic (rule 8b').
        pick = sm100_tile_n_pick(
            selected[0],
            facts.s_kv,
            has_bias=facts.has_bias,
            has_kv_mask=facts.has_kv_mask,
            kv_mask_fp32=facts.kv_mask_dtype == cudnn.data_type.FLOAT,
            padded=facts.padded,
            domain=domain,
        )
        return pick if pick in domain else default
    if caps.sm_lo != 107:
        return default
    pick = sm107_tile_n_pick(selected[0], facts.s_kv, has_bias=facts.has_bias, has_kv_mask=facts.has_kv_mask, padded=facts.padded, domain=domain)
    return pick if pick in domain else default


def _auto_sched_cga(spec: EngineSpec, facts, *, split_kv: int, sched_policy: int, pack_gqa: Optional[bool] = None) -> tuple[int, Optional[int]]:
    """``pack_gqa`` is the candidate's packing where the width depends on it
    (the d128 f16 SM100 flavor, :func:`_d128_decode_tile_fits`); ``None`` asks
    the graph-level question.  The other flavors' rules ignore it."""
    caps = spec.capabilities
    domain = effective_cgas(caps, facts, split_kv)
    # The leg's knobs ride along: on a row with dense-only tiles (the Rubin d32 / d64) a split or packed leg at D <= 64
    # selects the d128 flavor, so the rule below reasons about the shape that leg actually lands on.
    selected_shape = _selected_d_shape(caps, facts, SdpaFwdKnobs(split_kv=split_kv, pack_gqa=pack_gqa))
    if selected_shape == (192, 128) and (split_kv or 1) > 1 and domain == frozenset({1}):
        # The packed THD split ABI uses the single-Q tile. The existing dense
        # D192 split remains a two-CTA lowering.
        return sched_policy, 1
    if caps.sm_lo == 107 and selected_shape is not None and facts.has_bias and caps.bias_d_shapes is not None:
        # The resident bias block of the Rubin 32- / 64-wide tiles (a kv_mask ALONE stages nothing in SMEM -- no block, no
        # budget -- and takes the flavor's own rule below): the NARROWEST width whose block holds S_kv
        # (config_sm107.sm107_bias_auto_cga -- the arithmetic engines._bias_arm_decline and the adapter read, rule 8b'):
        # a d64 graph at S_kv 256 lands on cga2 (two tiles), S_kv <= 128 keeps the tuned cga1 below.  No width holding it
        # falls through: mismatch() declines every plan of such a graph whatever the pick.
        bias_shapes = caps.bias_d_shapes if caps.bias_d_shapes is not None else caps.d_shapes
        # The (n, n+1) pair item (a batch-broadcast bias on >= 2 rows, cga1) holds twice the kv columns of the 256-row item --
        # the width pick evaluates the block of the form each width would run (config_sm107.sm107_bias_pair_form).
        _bias_b = facts.bias_dim[0] if len(facts.bias_dim) == 4 else 1
        # the item form depends on the plan's KV tile width (the one-batch-entry guard holds at 128 only): the width pick first
        _tile_n = _resident_arm_tile_n(spec, facts, 128) or 128
        _pair = sm107_pair_item_active(
            _bias_b, facts.b, facts.h_q, facts.s_q, facts.device_sm_count or 0, 1, s_kv=facts.s_kv, d_flavor=selected_shape[0], tile_n=_tile_n
        )
        bias_cga = sm107_bias_auto_cga(selected_shape[0], facts.s_kv, domain, pair=_pair) if selected_shape in bias_shapes else None
        if bias_cga is not None:
            return sched_policy, bias_cga
    if caps.sm_lo == 100 and selected_shape is not None and facts.has_bias and caps.bias_d_shapes is not None and selected_shape in SM100_BIAS_D_SHAPES:
        # The SM100 twin of the rule above at the SM100 budget (config_sm100.sm100_bias_auto_cga -- the arithmetic the row's
        # _bias_arm_decline and the adapter's _resident_arm_cga read, rule 8b'): the NARROWEST width whose resident block holds S_kv --
        # a D 64 bias graph lands on cga2 (its cga1 holds no block at 227 KiB), the 32-wide tile on its cga1.  No width holding it
        # falls through: mismatch() declined every plan of such a graph already (the ring is not on the SM100 file yet).
        bias_cga = sm100_bias_auto_cga(selected_shape[0], facts.s_kv, domain, tile_n=_resident_arm_tile_n(spec, facts, 128) or 128)
        if bias_cga is not None:
            return sched_policy, bias_cga
    if selected_shape == (64, 64) and domain == frozenset({1, 2}) and not (facts.is_fp8 or facts.is_mxfp8):
        # d64 runs cga1 on BOTH legs -- it is the prefill width (the narrow
        # slabs need no collective MMA, and a 512-row cga2 cluster wastes most
        # of a narrow diagonal band) and the decode tile's width. The two are
        # told apart by TemplateParams.decode_tile, not by this knob.
        return sched_policy, 1
    if selected_shape == (128, 128) and facts.is_fp8 and not facts.is_mxfp8 and 1 in domain and not facts.thd:
        # Per-tensor FP8 d128 on a dense or paged graph: one 256-row CTA (cga1)
        # on BOTH legs, the geometry cuDNN's own fp8 kernel runs.  Unsplit,
        # MEASURED on B200 (cuDNN 9.30 yardstick, 2026-09-28): llama 64/8 e4m3
        # causal S=2K 1.18x -> 1.14x, S=8K 1.09x -> 1.07x, 64/64 S=2K 1.49x ->
        # 1.33x, AR-DiT no-split 1.07x -> 1.05x, dense S=2K unchanged.  The
        # split leg follows: a decode-shaped split at cga2 runs the 256-row tile
        # on both CTAs of the pair against the same keys, twice the MMA of cga1
        # for the same bytes, and the kernel is MMA-bound there (B300, llama
        # 64/8, 128k keys, b=1: 134 us at cga2, flat from split 8 to 32).  The
        # paged K/V walk is the same TMA path at either width (checked against
        # a gathered reference at cga1 x split 8 / unsplit, HND pools, page 16
        # and 128); the THD leg keeps the row default (cga2) -- its packed
        # descriptors are not wired at cga1.
        return sched_policy, 1
    if selected_shape == (128, 128) and facts.is_mxfp8 and caps.sm_lo == 100 and 1 in domain and not facts.thd and not facts.has_paged_kv:
        # MXFP8 d128 on a dense graph.  cga1 = one 256-row CTA of the prefill body (the geometry cuDNN's own MXFP8
        # d128 kernel runs; no pair handshake at the tile boundary, but no K/V multicast either).  MEASURED 2026-10-07
        # against the cga2 pair in the benchmark regime (same-node A/B, cuDNN 9.27; O bit-identical between the
        # widths): a windowed or non-causal PACKED GQA leg wins at cga1 while its K/V walk is short (sliding window
        # 1024 at S=2K 0.96x B200 / 0.95x B300) and loses once it is long, where the pair's shared K/V stream pays. A
        # dense causal packed leg keeps the pair at every length; the split leg keeps the pair (AR-DiT split +2..3 %),
        # and an unpacked leg keeps it except where _sm100_mxfp8_d128_unpacked_causal_cga1 takes cga1.
        packed = pack_gqa if pack_gqa is not None else _sm100_banded_gqa_packs(caps, facts)
        if (split_kv or 1) > 1:
            return sched_policy, 2
        if not packed:
            return sched_policy, 1 if _sm100_mxfp8_d128_unpacked_causal_cga1(caps, facts) else 2
        if facts.window_left is not None:
            kv_walk = min(facts.s_kv, facts.window_left + 128)
        elif facts.causal:
            return sched_policy, 2
        else:
            kv_walk = facts.s_kv
        return sched_policy, 1 if kv_walk <= _SM100_MXFP8_D128_CGA1_MAX_WALK else 2
    if facts.device_cc == (10, 7) and supports_paged_prefill_cga1(
        (facts.d_qk, facts.d_v),
        device_cc=facts.device_cc,
        fp8=facts.is_fp8 or facts.is_mxfp8,
        thd=facts.thd,
        paged=facts.has_paged_kv,
        split_kv=split_kv,
        max_q=facts.s_q,
    ):
        # A packed query fits the two-slab single-CTA tile at 256 rows.
        # Prefer it only when the two-CTA tile would need another grid wave.
        # Split/decode keeps its separate 128-row tile and existing choice.
        sm_count = facts.device_sm_count or 0
        group = facts.h_q // facts.h_kv if facts.h_kv else 0
        units = facts.b * facts.h_kv
        # On cc 10.7 paged THD the sink, GQA16 and single-token packed batches take the same choice (216 SMs,
        # cuDNN 9.26 / 9.27, CUDA-graph replay, kernel time; the sink cells' ranking matched their sink-free
        # twins'): 64/8 b128 q 1 / 4 / 8 KV 2k two-slab cga1 LPT 178-180 us against the cga2 plan's 269-276
        # (the wave rule below prefers cga1: 1024 units), b24 mixed 41 vs 57 us (192 units); 64/4 (GQA16) b128
        # q 4 / 8 129-131 vs 170-172 us, and b24 mixed (96 units: one wave either way) keeps cga2 at 40 vs 42 us.
        # SM100 automatic single-CTA paged prefill selection remains disabled pending separate qualification: the
        # device guard on this branch keeps the preference on cc 10.7 while the capability helper admits the two-slab
        # body on SM100 for explicit candidates (#1493; an explicit cga=1 pin is honoured there regardless).
        rubin_paged = _sm107_paged_half(caps, facts)
        prefer = (
            pack_gqa is not False
            and _prefer_thd_pack_gqa(caps, facts)
            and (facts.dtype == cudnn.data_type.BFLOAT16 or (facts.has_paged_kv and facts.dtype == cudnn.data_type.HALF))
            and facts.bottom_right
            and facts.window_left is None
            and not facts.right_band_widening
            and (rubin_paged or not facts.has_sink)
            and not facts.has_epilogue_gate
            and group in ((4, 8, 16) if rubin_paged else (4, 8))
            and (rubin_paged or 1 < facts.s_q)
            and facts.s_q * group <= 256
            and 2048 <= facts.s_kv <= 32768
            and facts.s_kv >= 4 * facts.s_q
            and sm_count >= 2
            and _ceil_div(units, sm_count) < _ceil_div(units, sm_count // 2)
        )
        return sched_policy, 1 if prefer else 2
    if selected_shape == (128, 128) and (split_kv or 1) == 1 and sm100_nonpaged_d128_thd_single_cta_leg(caps, facts, cga=1, split_kv=1):
        # The SM100 nonpaged D128 half THD graphs with one query head per KV head run the single-CTA two-slab prefill body
        # (engines.sm100_nonpaged_d128_thd_single_cta_leg); the pair tile stays a runner.
        return sched_policy, 1
    if selected_shape == (128, 128) and caps.sm_lo == 107 and (caps.is_fp8 or caps.is_mxfp8) and domain == frozenset({1, 2}):
        return sched_policy, 1
    if selected_shape == (128, 128) and domain == frozenset({1, 2}) and caps.sm_lo == 100 and (facts.has_bias or facts.has_kv_mask):
        # The masked softmax body of the 128-wide tile lives on the two-CTA multi-Q pipeline, at any Q row count.
        return sched_policy, 2
    if selected_shape == (128, 128) and domain == frozenset({1, 2}) and not (facts.is_fp8 or facts.is_mxfp8):
        # The f16 SM100 and cc 10.7 rows: cga1 = the decode tile when one of its 128-row
        # tiles covers the head's Q rows, else the cga2 prefill pipeline.
        return sched_policy, (1 if _d128_decode_tile_fits(caps, facts, pack_gqa) or _d128_dense_cga1_waves_win(caps, facts, pack_gqa) else 2)
    if selected_shape == (256, 256) and any(shape == selected_shape for shape, _ in caps.cgas_by_d_shape):
        params = _sm100_params_from_facts(facts, split_kv=split_kv, sched_policy=sched_policy)
        selected_sched, selected_cga = select_d256_auto_knobs(
            params, pertensor=facts.is_fp8, s_q=facts.s_q, s_kv=facts.s_kv, device_cc=facts.device_cc, paged=facts.has_paged_kv
        )
        if selected_cga not in domain:
            raise ValueError(f"D256 heuristic selected cga={selected_cga} outside the declared domain {sorted(domain)}")
        return _in_flavor_sched_domain(caps, facts, selected_sched, sched_policy), selected_cga
    if selected_shape == (512, 512) and facts.is_mxfp8 and caps.sm_lo == 100:
        params = _sm100_params_from_facts(facts, split_kv=split_kv, sched_policy=sched_policy)
        selected_sched, selected_cga = select_d512_auto_knobs(params)
        if selected_cga not in domain:
            raise ValueError(f"D512 heuristic selected cga={selected_cga} outside the declared domain {sorted(domain)}")
        return _in_flavor_sched_domain(caps, facts, selected_sched, sched_policy), selected_cga
    if selected_shape == (192, 128) and caps.sm_lo == 107 and (caps.is_fp8 or caps.is_mxfp8) and domain == frozenset({1, 2}):
        return SCHED_LPT, 1
    if selected_shape != (192, 128) or not any(shape == (192, 128) for shape, _ in caps.cgas_by_d_shape):
        return sched_policy, _sole(domain)
    params = _sm100_params_from_facts(facts, split_kv=split_kv, sched_policy=sched_policy)
    selected_sched, selected_cga = select_d192_auto_knobs(
        params,
        pertensor=facts.is_fp8,
        s_q=facts.s_q,
        s_kv=facts.s_kv,
        paged=bool(facts.has_paged_kv),
        has_sink=bool(facts.has_sink),
        gqa_ratio=int(facts.h_q) // max(int(facts.h_kv), 1),
        device_cc=tuple(facts.device_cc) if facts.device_cc is not None else None,
    )
    if selected_cga not in domain:
        raise ValueError(f"D192 heuristic selected cga={selected_cga} outside the declared domain {sorted(domain)}")
    return _in_flavor_sched_domain(caps, facts, selected_sched, sched_policy), selected_cga


# --- pack_gqa (GQA head packing) --------------------------------------------


def _pack_gqa_wins(facts, tile_q: int) -> bool:
    """Pack when the Q sequence does not fill a single tile, then we can further
    apply split_kv on top of GQA packing.

    TODO: we may enhance this heuristic logic in the future by considering more
    factors such as the device SM count.
    """
    return facts.s_q < tile_q


def _sm100_banded_gqa_packs(caps: Capabilities, facts) -> bool:
    """The SM100 prefill rows pack a GQA group under a diagonal band (causal,
    bottom-right causal, sliding window) at ANY S_q, not only on decode shapes.

    A packed unit holds ``tile_m / G`` tokens of every head in the group, so
    under a band its K/V walk is bounded by those few tokens' diagonal instead
    of a whole 128-token tile's, and the group's heads share every K/V tile the
    unit streams.  MEASURED on B200 (llama 3.1 layer, B=2, H=64/8, d=128,
    S=2048 top-left causal, profiler kernel sums, cuDNN 9.30 as the yardstick):
    bf16 unpacked 0.155 ms (1.23x cuDNN) -> packed 0.125 ms (0.99x); e4m3
    unpacked 0.150 ms (1.39x) -> packed 0.127 ms (1.18x); S=8192 e4m3 causal
    1.17x -> 1.09x.  Dense (no band) graphs are unmoved (e4m3 0.184 vs 0.183
    ms), so the plain decode rule keeps them.  SM120 keeps its own row's rules.

    The cc 10.7 half row's shared dense d128 leg (:func:`rubin_dense_d128_shared_leg`:
    the SM100 prefill body under PackGQA, issue #1472) takes the same rule -- MEASURED
    on a 216-SM cc 10.7 board (cuDNN 9.26.0.51, CUDA-graph replay, kernel time,
    bottom-right causal, every listed plan timed): b2 64/8 S=2048 packed 66.7 us vs
    unpacked 76.8 (backend 70.6), b4 64/4 S=1024 50.8 vs 60.8 (54.2), b1 32/8 S=4096
    60.5 vs 64.0 (61.0), b1 64/4 S=512 15.3 vs 16.3 (17.0), with and without a sink;
    the unpacked Rubin tile stays listed as the runner-up."""
    banded = not facts.thd and (facts.causal or facts.window_left is not None) and facts.h_q != facts.h_kv
    return banded and ((caps.sm_lo == 100 and caps.sm_hi < 107) or rubin_dense_d128_shared_leg(caps, facts))


def _sm100_fp8_dual_kv_stream(caps: Capabilities, facts, cga: Optional[int]) -> bool:
    """Mirror of api_dsl.SdpaFwdDslSm100._fp8_dual_kv_stream for the heuristics'
    row-count model: per-tensor fp8 d128 at cga1 on a dense or paged (not THD)
    SM100 graph whose S_q x packed heads fit one 128-row Q tile."""
    if not fp8_dual_kv_stream_routed() or not facts.is_fp8 or facts.is_mxfp8 or facts.thd or cga != 1:
        return False
    if not (caps.sm_lo == 100 and caps.sm_hi < 107) or _selected_d_shape(caps, facts) != (128, 128):
        return False
    pack_g = facts.h_q // facts.h_kv if _sm100_banded_gqa_packs(caps, facts) or facts.s_q < 256 else 1
    return facts.s_q * pack_g <= FP8_DUAL_KV_STREAM_MAX_ROWS


def _pack_gqa_tile_q(caps: Capabilities, facts, tile_m: Optional[int], cga: Optional[int] = None, *, split_kv: int = 1) -> int:
    """The Q rows one grid tile covers, for :func:`_pack_gqa_wins`.

    The SM100 family runs CGA tiles. D192 accepts CGA1 and CGA2, so callers must
    pass the CGA of the complete assignment they are evaluating. SM90 and SM120
    launch one CTA per tile, so it is ``tile_m`` itself.
    """
    if caps.sm_lo == 90 and caps.sm_hi == 90:
        # One 64-row CTA per grid tile; the cluster chain below would answer 128.
        return tile_m or _sole(caps.tile_ms)
    if caps.sm_lo >= 120 and caps.sm_hi < 130:
        return tile_m or 128
    if facts.d_qk <= 128 and facts.d_v <= 128:
        if _selected_d_shape(caps, facts) == (64, 64):
            if cga == 1 and split_kv > 1 and thd_split_domain(caps, facts):
                return _D64_DECODE_TILE_ROWS
            # The native d64 flavor is a TILES_Q=2 prefill on every row that has
            # it (f16, per-tensor FP8, MXFP8): 256 rows at cga1, the width its
            # rows run (config_sm100.CfgD64; an unset knob means that width, not
            # CfgD128's cga2 default).  Only its f16 decode tile is narrower (128
            # rows): _split_launch keys that off the packed row count, and the
            # pack decision is the same either way (S_q x G <= 128 is < 256).
            return cga_tile_m(64, 1 if cga is None else cga)
        if (facts.is_fp8 or facts.is_mxfp8) and cga == 1:
            # The quantized d128 prefill at cga1 keeps TILES_Q=2 (256 rows), unlike
            # the half decode/split tile that cga_tile_m models.  The per-tensor
            # fp8 two-KV-stream decode (api_dsl._fp8_dual_kv_stream) is the
            # exception: its second sub-tile re-uses the first's rows.
            if _sm100_fp8_dual_kv_stream(caps, facts, cga):
                return FP8_DUAL_KV_STREAM_MAX_ROWS
            return 256
        if cga == 1 and supports_paged_prefill_cga1(
            (facts.d_qk, facts.d_v),
            device_cc=facts.device_cc,
            fp8=facts.is_fp8 or facts.is_mxfp8,
            thd=facts.thd,
            paged=facts.has_paged_kv,
            split_kv=split_kv,
            max_q=facts.s_q,
        ):
            return 256
        return cga_tile_m(128, cga)
    if facts.d_qk <= 192 and facts.d_v <= 128:
        if cga == 1 and _sm100_f16(caps, facts) and facts.thd and not facts.has_paged_kv:
            return _D128_DECODE_TILE_ROWS
        return cga_tile_m(192, cga)
    if facts.d_qk <= 256 and facts.d_v <= 256:
        return cga_tile_m(256, cga)
    if _selected_d_shape(caps, facts) == (576, 512):
        return cga_tile_m(576, cga)
    return cga_tile_m(512, cga)


def _sm120_d512_windowed(caps: Capabilities, facts) -> bool:
    """A sliding-window graph on the SM120 d512 flavor.

    Two rules key on it. Pack the GQA group into the Q tile: a packed unit holds
    ``tile_m / G`` tokens, so its key span is that many tokens plus the window
    instead of ``tile_m`` plus the window, fewer K/V tiles through the L2->SMEM
    path and less masked-out MMA at the same DRAM bytes. And walk the units with
    plain LPT (see :func:`_sched_points`). Without a window the decode rule
    alone decides the packing. The FP8 and MXFP8 flavors take only the LPT
    walk: their 64-key tile covers a 64-token unit's window in as many tiles as
    a packed one-token unit, so packing saves no MMA there (measured 8-11%
    slower on FP8, 1-3% on MXFP8).
    """
    return caps.sm_lo >= 120 and caps.sm_hi < 130 and facts.window_left is not None and pick_flavor(facts.d_qk, facts.d_v, fp8=facts.is_fp8) == D512_FLAVOR


def _d256_decode_tile_selected(caps: Capabilities, facts, pack_g: int, split_kv: Optional[int] = None) -> bool:
    """Whether the f16/bf16 row lowers this graph onto the d256 decode tile
    (sm100/d256_f16_swap_ab/kernel.py on the Blackwell row, sm107/d256_f16_swap_ab/kernel.py on
    the Rubin row) -- the twin of ``SdpaFwdDslSm100._decode_q_tile``: the
    (256, 256) flavor, half inputs, dense (not THD), no pre-folded scale,
    S_q x packed heads within the tile's N extent, ``pack_g`` being the DECODE
    tile's group (:func:`_decode_tile_pack_g`); a GATED graph rides it only
    through a split (``split_kv`` >= 2: the gate moves into the split combine;
    None = some plan).  ONE definition for the three consumers:
    ``engines.d256_decode_tile_selected``."""
    return d256_decode_tile_selected(caps, facts, pack_g, split_kv)


def _decode_tile_pack_g(facts, pack_g: int) -> int:
    """The heads the DECODE tile packs per token for a set whose prefill-tile
    group is ``pack_g`` (:func:`_pack_gqa_group`; 1 = unpacked): the whole GQA
    ratio.  sm100/d256_f16_swap_ab/kernel.py packs ``HEADS_PER_TILE = QH_PER_KH`` --
    one unit per (KV head, batch) with every head of the group in its 16-column
    tile (96/8: 12 live rows, four zero-filled) -- and has no partial form, so
    the prefill tile's ``gcd(G, 128)`` (4 for 96/8, partial PackGQA) is not
    this launch's geometry: fed that, S_q = 2 x 96/8 (24 packed rows, the
    prefill tile's graph -- the adapter counts S_q x G) would read as an
    8-row decode launch and be costed with the decode model."""
    return (facts.h_q // facts.h_kv) if pack_g > 1 else 1


def _pack_gqa_eligible(caps: Capabilities, facts, tile_m: int, split_kv: Optional[int] = None, cga: Optional[int] = None) -> bool:
    """Whether a packed set can be built at ``tile_m``: the row offers packing,
    the graph carries no fused epilogue gate (its per-head
    gate tile cannot address a packed tile's interleaved rows -- mismatch()
    declines the same pair) -- unless the set rides the d256 decode tile's
    SPLIT, whose combine applies the gate (``split_kv``: the set's split, None =
    some plan) -- there is a group to pack and the ratio divides
    the tile -- or, on a flavor with partial PackGQA, shares a factor with it
    (96/8 packs 4 of its 12 heads; 24/8 has nothing to pack and stays unpacked),
    and on a row that does not require divisibility (SM120) fits it (24/4 packs ten
    tokens in 60 rows of a 64-row tile).
    THD prefill packs only on a flavor advertising token-unit worklists and
    packed-head Stats stores; the decode tile's ragged-Q leg remains separate.
    cc 10.7 half packs nonpaged graphs through each flavor's own admission: dense D128 on the shared SM100 bodies
    (issue #1472), D64 on its native tile (#2053), D192 on the multi-Q body, D512 / D576 on the 2x2 body and d256
    on the decode tile only (below).
    The row's per-flavor wiring (``pack_gqa_d_shapes``) is honoured here as
    ``mismatch()`` honours it: a packed proposal on a flavor the row keeps
    unpacked would only be declined there, and when the base leg is a split the
    unpacked alternative is never emitted, so the engine would offer NOTHING
    (the Rubin half row at d256, once its paged decode-shaped graphs reached
    the heuristics).

    The d256 DECODE tile is the one packing that ignores ``tile_m``: it packs the
    WHOLE group into its 16-row Q tile (``HEADS_PER_TILE = QH_PER_KH``; 24/2 = 12
    live rows + 4 zero tail rows), dense or paged.  On the Rubin half row the
    dense d256 prefill kernel runs unpacked, so a packed d256 proposal there is
    eligible exactly when the whole group rides the tile -- the predicate
    ``mismatch()`` reads (``d256_decode_tile_selected``) -- or when the graph is
    the paged half THD prefill's own d256 packing (CGA2, unsplit;
    ``config_sm100.supports_paged_d256_pack_gqa``, the route the row served
    before the tile; ``cga`` is the set's CGA span, None = some plan); the
    dense-cache exclusion of the Rubin half row applies to neither.
    The SM100 line keeps its rules: its partial PackGQA already admits such
    groups on the prefill tile."""
    half = not (facts.is_fp8 or facts.is_mxfp8)
    group = (facts.h_q // facts.h_kv) if facts.h_kv else 0
    rubin_decode_tile = caps.sm_lo == 107 and half and group > 1 and facts.h_q % facts.h_kv == 0 and _d256_decode_tile_selected(caps, facts, group, split_kv)
    # The paged half THD prefill pipeline packs d256 too (CGA2, unsplit) -- the route the Rubin row served before the
    # decode tile existed; the tile's d256 rule exempts it exactly as engines.mismatch does.
    rubin_paged_thd_d256 = (
        caps.sm_lo == 107
        and half
        and supports_paged_d256_pack_gqa(
            (facts.d_qk, facts.d_v), device_cc=facts.device_cc, fp8=not half, thd=facts.thd, paged=facts.has_paged_kv, cga=cga, split_kv=split_kv or 1
        )
    )
    # The flavor the PACKED leg lands on, as mismatch() selects it: a dense-only small tile (Rubin d32 / d64) walks to d128.
    packed = SdpaFwdKnobs(pack_gqa=True, split_kv=split_kv, cga=cga)
    packed_shape = _selected_d_shape(caps, facts, packed)
    sm90_paged_thd = _sm90_paged_thd_split(caps, facts)
    rubin_paged_thd_pack = _rubin_paged_thd_pack(facts, packed_shape, split_kv, cga)
    return (
        True in caps.pack_gqas
        and (caps.pack_gqa_d_shapes is None or packed_shape in caps.pack_gqa_d_shapes or sm90_paged_thd)
        and not (caps.sm_lo == 107 and half and packed_shape == (256, 256) and not rubin_decode_tile and not rubin_paged_thd_d256 and not rubin_paged_thd_pack)
        and not (
            facts.thd
            and not _thd_decode_leg(caps, facts)
            and not sm90_paged_thd
            and (facts.d_qk, facts.d_v) not in caps.thd_pack_gqa_d_shapes
            and not rubin_paged_thd_pack
            # SM80 THD packs in its timed split domain only; elsewhere the class keys stay those of the unpacked plan.
            and not _sm80_paged_thd_split(caps, facts)
        )
        and not (facts.has_epilogue_gate and not rubin_decode_tile)
        and facts.h_q != facts.h_kv
        and (
            rubin_decode_tile
            or pack_gqa_supported(
                facts.h_q, facts.h_kv, tile_m, partial=pack_gqa_partial(caps, facts), requires_divisible=_requires_divisible(caps, facts, packed)
            )
        )
    )


def _rubin_paged_thd_pack(facts, packed_shape, split_kv: Optional[int], cga: Optional[int] = None) -> bool:
    return _config_sm107.supports_paged_thd_pack_gqa(
        packed_shape,
        device_cc=facts.device_cc,
        fp8=facts.is_fp8 or facts.is_mxfp8,
        thd=facts.thd,
        paged=facts.has_paged_kv,
        split_kv=split_kv or 1,
        cga=cga,
    )


def _pack_gqa_group(caps: Capabilities, facts, tile_m: Optional[int], packed: Optional[bool], split_kv: Optional[int] = None) -> int:
    """The heads one packed Q tile row-group holds for a ``pack_gqa=packed``
    set: 1 unpacked, else ``Cfg.PACK_G`` -- the whole ratio G when it divides
    the tile (or, on a row that does not require divisibility, fits it), its
    largest divisor that does on a partial-PackGQA flavor (96/8 -> 4).  The
    launch geometry the wave-cost model must see is the PACKED one: ``h_q //
    p`` packed heads of ``s_q * p`` rows each -- feeding it G where the kernel
    packs p (96/8: 8 heads instead of 24) shrinks the apparent grid 3x and
    over-proposes the split at mid batch sizes.

    When NO prefill tile can pack the group (the full contract at a ratio that
    does not divide the tile: the Rubin half row's 24/2, G = 12 at tile_m 128,
    no partial form) but the whole group rides the d256 decode tile, that
    tile's ``HEADS_PER_TILE = QH_PER_KH`` is the launch geometry -- the group is
    G, not 0 (which :func:`_decode_tile_pack_g` would read as unpacked and
    cost the launch at G times its unit count)."""
    if not packed:
        return 1
    g = facts.h_q // facts.h_kv
    if caps.implementation == _sm90_decode_fp8.NAME:
        return g
    # The launched geometry: the owner's contract, not _requires_divisible's decode-only preference.
    p = pack_gqa_group_size(
        g, tile_m or 128, partial=pack_gqa_partial(caps, facts), requires_divisible=pack_gqa_requires_divisible(caps, facts, SdpaFwdKnobs(split_kv=split_kv))
    )
    if p == 0 and _d256_decode_tile_selected(caps, facts, g, split_kv):
        return g
    return p


def _sm107_paged_half(caps: Capabilities, facts) -> bool:
    """The cc 10.7 half row over paged K/V (the shared SM100 paged bodies compiled for sm_107a): the family whose
    THD plan ordering was measured with and without an attention sink (issue #1472's paged serving contract)."""
    return caps.sm_lo == 107 and facts.has_paged_kv and facts.dtype in (cudnn.data_type.HALF, cudnn.data_type.BFLOAT16)


def _sm90_paged_thd_split(caps: Capabilities, facts) -> bool:
    """SM90 paged THD graphs that take the SM90 split model: causal prefill on the timed groups (sm90_paged_thd_split_20261130), and
    decode / MTP (S_q <= 16) of any group, causal or mask-free (sm90_paged_thd_decode_20261201). Neither study timed windows (left or
    right), sinks, bias or kv_mask."""
    if not (sm90_paged_thd_domain(caps, facts) and facts.d_qk == facts.d_v and facts.d_qk in (64, 128, 256) and facts.h_kv > 0 and facts.h_q % facts.h_kv == 0):
        return False
    if facts.window_left is not None or facts.right_band_widening or facts.has_sink or facts.has_bias or facts.has_kv_mask:
        return False
    g = facts.h_q // facts.h_kv
    if (facts.causal and g in (4, 8, 16)) or facts.s_q <= SM90_PAGED_THD_DECODE_MAX_S_Q:
        return True
    if not (facts.causal and 64 % g != 0 and g <= 16):
        return False
    # A whole non-dividing group (64 // G tokens per tile) pays for a part-empty last tile; past 63 query rows that costs more
    # than packing saves unless the packed launch fits one wave.
    launch = _split_launch(caps, facts, 64, 64, 1, g)
    return facts.s_q < 64 or launch.q_tiles * launch.heads_q * facts.b < (facts.device_sm_count or 0)


def sm120_d256_split_mask(facts) -> bool:
    """The D256 THD split's timed graphs: no window, band, sink, bias or kv_mask, under a bottom-right causal mask or on one query row
    without a mask (the same function)."""
    if facts.window_left is not None or facts.right_band_widening or facts.has_sink or facts.has_bias or facts.has_kv_mask:
        return False
    return (facts.causal and facts.bottom_right) or (facts.s_q == 1 and not facts.causal)


def _sm120_paged_thd_split(caps: Capabilities, facts, tile_m: Optional[int]) -> bool:
    """SM120 paged THD graphs whose general-tile launch takes the split model: plain or causal masks without a sink, window, bias
    or kv_mask (the timed domain); on the D256 tile, sm120_d256_split_mask launches over at least _SM120_PAGED_THD_D256_SPLIT_MIN_KV keys."""
    if not (facts.has_paged_kv and sm120_thd_split_domain(caps, facts) and not sm120_decode_tile(caps, tile_m)):
        return False
    if _selected_d_shape(caps, facts) == _SM120_D256_FLAVOR and not (sm120_d256_split_mask(facts) and facts.s_kv >= _SM120_PAGED_THD_D256_SPLIT_MIN_KV):
        return False
    return not (facts.window_left is not None or facts.right_band_widening or facts.has_sink or facts.has_bias or facts.has_kv_mask)


def _sm80_paged_thd_split(caps: Capabilities, facts) -> bool:
    """A100 half THD-Q over a paged cache whose split and packing the SM80 bodies serve (engines.sm80_thd_split_domain), in the
    timed domain: D64 / D128 / D256, bottom-right causal, no window, sink, bias or kv_mask. Other graphs keep the unsplit,
    unpacked plan their placement entries were fitted on."""
    return (
        caps.sm_hi == 80
        and facts.has_paged_kv
        and facts.dtype in (cudnn.data_type.HALF, cudnn.data_type.BFLOAT16)
        and facts.d_qk == facts.d_v
        and facts.d_qk in (64, 128, 256)
        and facts.causal
        and facts.bottom_right
        and sm80_thd_split_domain(caps, facts)
        and not (facts.window_left is not None or facts.right_band_widening or facts.has_sink or facts.has_bias or facts.has_kv_mask)
    )


def _sm120_paged_dense_q_prefill_split(caps: Capabilities, facts) -> bool:
    """SM120 FP16/BF16 dense-Q graphs over paged FP16/BF16 KV whose 64/128-row general tile splits the KV walk."""
    return (
        caps.sm_lo == 120
        and facts.has_paged_kv
        and not facts.thd
        and not (facts.is_fp8 or facts.is_mxfp8)
        and facts.kv_dtype in (None, facts.dtype)
        and _selected_d_shape(caps, facts) not in _SM120_WIDE_F16_FLAVORS | {_SM120_D256_FLAVOR}
    )


def _sm120_paged_body_split(facts, prefill_split: List[SdpaFwdKnobs]) -> Optional[SdpaFwdKnobs]:
    """The packed split that leads a small plain paged D128 MTP launch off the decode tile (D64 too when the decode tile declines it,
    :func:`_sm120_paged_mtp_off_decode`; D192 / V128 past the decode tile, :func:`_sm120_paged_mtp_d192x128`), on the smallest packed tile holding the group's rows (the largest when none does) and its
    narrowest KV tile, else None."""
    from cudnn.sdpa.placement_table import _sm120_paged_body

    if not _sm120_paged_mtp_d192x128(facts):
        if facts.window_left is not None or facts.has_sink or not (facts.causal and facts.bottom_right):
            return None
        if not (_sm120_paged_body("sdpa_fwd_prefill_sm120", facts) or _sm120_paged_mtp_off_decode(facts)):
            return None
    rows = facts.s_q * (facts.h_q // facts.h_kv)
    if facts.b * facts.h_kv * _ceil_div(rows, 128) > _SM120_PAGED_BODY_SPLIT_MAX_UNITS:
        return None
    packed = [k for k in prefill_split if k.pack_gqa]
    fits = [k for k in packed if k.tile_m >= rows]
    return min(fits, key=lambda k: (k.tile_m, k.tile_n)) if fits else max(packed, key=lambda k: (k.tile_m, -k.tile_n), default=None)


def _sm90_paged_thd_packed(caps: Capabilities, facts) -> bool:
    """The SM90 paged THD split domain packs every group the 64-row Q tile divides (packed 0.22-0.99 of unpacked on F1K's rows), and
    on the three-WG body's whole-group band (config_sm90.packs_whole_group) a group it does not divide."""
    group = facts.h_q // facts.h_kv if facts.h_kv > 0 else 1
    return _sm90_paged_thd_split(caps, facts) and group > 1 and (64 % group == 0 or sm90_packs_whole_group(facts))


def _sm120_thd_packed(caps: Capabilities, facts) -> bool:
    """SM120 THD queries pack a short, plain (unwindowed, sink-free) GQA graph whose packed launch fills the machine or splits KV."""
    group = facts.h_q // facts.h_kv if facts.h_kv > 0 else 1
    units = facts.b * facts.h_kv * _ceil_div(facts.s_q * group, 128)
    return (
        (facts.d_qk, facts.d_v) in caps.thd_pack_gqa_d_shapes
        and group > 1
        and pack_gqa_supported(facts.h_q, facts.h_kv, 128, requires_divisible=False)
        and facts.s_q <= _SM120_THD_PACK_MAX_SQ
        and facts.window_left is None
        and not facts.has_sink
        and (units >= _SM120_THD_PACK_MIN_UNITS or _sm120_paged_thd_split(caps, facts, None))
    )


def _prefer_thd_pack_gqa(caps: Capabilities, facts) -> bool:
    """The measured native-half THD causal family, separate from decode."""
    if caps.sm_lo == 80:
        return _sm80_paged_thd_split(caps, facts) and facts.h_kv > 0 and facts.h_q // facts.h_kv > 1
    if caps.sm_lo == 90:
        return _sm90_paged_thd_packed(caps, facts)
    if caps.sm_lo == 120:
        return _sm120_thd_packed(caps, facts)
    from .kernels.sm100.d128_f16_multi_q.contract import packs_whole_group as _multi_q_packs_whole

    native_half = _sm100_f16(caps, facts) or _sm107_paged_half(caps, facts)
    group = facts.h_q // facts.h_kv if facts.h_kv else 0
    return (
        native_half
        and (facts.d_qk, facts.d_v) == (128, 128)
        and facts.thd
        and not _thd_decode_leg(caps, facts)
        and facts.causal
        and not facts.has_epilogue_gate
        and (facts.d_qk, facts.d_v) in caps.thd_pack_gqa_d_shapes
        # Nonpaged SM100 also packs GQA16 (unpacked 1.04-2.58x the backend, packed 0.53-0.99) and GQA2
        # (packed matched or beat unpacked on all 72 measured cases, e.g. 1.58 -> 0.94). So does cc 10.7
        # paged THD with GQA16 (216 SMs, cuDNN 9.26 / 9.27, CUDA-graph replay, with or without a sink): unpacked
        # cga2 2.8 ms against the packed set's 0.22 ms at b128 64/4 q 1 / 4 / 8 KV 2k (page 16 and 128), 184 vs 43 us at b24 mixed.
        and (
            group in ((2, 4, 8, 16) if _sm100_f16(caps, facts) and not facts.has_paged_kv else (4, 8, 16))
            # SM100 paged: multi-Q packs a group the tile does not divide whole.
            or (_sm100_f16(caps, facts) and facts.has_paged_kv and _multi_q_packs_whole(group, thd=True, paged=True, split_kv=1))
        )
    )


SM100_THD_SHORT_Q_CCS = ((10, 0), (10, 3))  # nonpaged THD pack-first and short-Q split; B300 unmeasured
SM100_THD_D64_PACK_MAX_S_Q = 128  # past it packed and unpacked d64 multi-Q tie
SM100_THD_MASK_FREE_PACK_MAX_S_Q = 128  # past it mask-free d128 FP16 unpacked multi-Q leads


def _sm100_nonpaged_thd_pack_first(caps: Capabilities, facts) -> bool:
    """Nonpaged causal or mask-free half THD GQA on cc 10.0 / 10.3 and the cc 10.7 half row's multi-Q body (20559) where the packed multi-Q plan leads the unpacked one beyond the groups
    _prefer_thd_pack_gqa and _sm100_mask_free_thd_pack name: every integral d128 group up to 16, and d64 up to
    SM100_THD_D64_PACK_MAX_S_Q query rows. Mask-free (no window, sink or right band) graphs pack up to
    SM100_THD_MASK_FREE_PACK_MAX_S_Q query rows."""
    group = facts.h_q // facts.h_kv if facts.h_kv and facts.h_q % facts.h_kv == 0 else 0
    mask_free = facts.window_left is None and not (facts.right_band_widening or facts.has_sink) and facts.s_q <= SM100_THD_MASK_FREE_PACK_MAX_S_Q
    return (
        (
            (_sm100_f16(caps, facts) and tuple(facts.device_cc or ()) in SM100_THD_SHORT_Q_CCS)
            # The unmigrated cc 10.7 half row plans this body before it picks an implementation, so it carries none.
            or (caps.sm_lo == 107 and caps.implementation in ("", _sm107_multi_q.NAME) and facts.dtype in (cudnn.data_type.HALF, cudnn.data_type.BFLOAT16))
        )
        and facts.thd
        and not facts.has_paged_kv
        and (facts.causal or mask_free)
        and not facts.has_epilogue_gate
        and (facts.d_qk, facts.d_v) in caps.thd_pack_gqa_d_shapes
        and 2 <= group <= 16
        and ((facts.d_qk, facts.d_v) == (128, 128) or ((facts.d_qk, facts.d_v) == (64, 64) and facts.s_q <= SM100_THD_D64_PACK_MAX_S_Q))
    )


def _sm100_paged_thd_d64_decode_split(caps: Capabilities, facts, pack_g: int, cga: Optional[int]) -> bool:
    """Paged mask-free half THD D64 at one query row on cc 10.0 / 10.3, on the unpacked set (one CTA per query head and sequence) over
    the packed THD split host: its KV walk splits on the single-Q decode model (_SM100_DECODE_SPLIT) where the launch leaves SMs idle
    or a part-filled last wave, scoring the wave-filling odd splits too (_SM100_PAGED_THD_D64_DECODE_ODD_SPLITS)."""
    return (
        _sm100_f16(caps, facts)
        and tuple(facts.device_cc or ()) in ((10, 0), (10, 3))
        and facts.thd
        and facts.has_paged_kv
        and (facts.d_qk, facts.d_v) == (64, 64)
        and facts.s_q == 1
        and pack_g == 1
        and cga in (None, 1)
        and (facts.bottom_right or not facts.causal)
        and facts.window_left is None
        and not (facts.right_band_widening or facts.has_sink or facts.has_epilogue_gate)
        and paged_thd_split_domain(caps, facts)
    )


def _sm100_paged_thd_d64_decode_pack_first(caps: Capabilities, facts) -> bool:
    """Paged mask-free half THD D64 at one query row (a bottom-right causal row is mask-free) on cc 10.0 with an integral group
    of 4 to 32, whose unpacked launch (one CTA per query head and sequence) is deeper than one wave: there the packed multi-Q plan
    leads the unpacked single-Q one. Within one wave every unpacked CTA streams its KV head once in parallel and leads; group 2
    past one wave is a wash."""
    group = facts.h_q // facts.h_kv if facts.h_kv and facts.h_q % facts.h_kv == 0 else 0
    return (
        _sm100_f16(caps, facts)
        and tuple(facts.device_cc or ()) == (10, 0)
        and facts.thd
        and facts.has_paged_kv
        and (facts.d_qk, facts.d_v) == (64, 64)
        and facts.s_q == 1
        and (facts.bottom_right or not facts.causal)
        and facts.window_left is None
        and not (facts.right_band_widening or facts.has_sink or facts.has_epilogue_gate)
        and (facts.d_qk, facts.d_v) in caps.thd_pack_gqa_d_shapes
        and 4 <= group <= 32
        and facts.b * facts.h_q > (facts.device_sm_count or _SM100_MEASURED_SMS)
    )


def _sm100_mask_free_thd_pack(caps: Capabilities, facts) -> bool:
    """Nonpaged mask-free THD d128 bf16 GQA prefill on the SM100 half row: packing leads at every length (unpacked loses on short
    multi-sequence batches and only matches it on long ones), so a declared envelope gets the same order as exact lengths. A
    graph the native split serves keeps its own order."""
    return (
        _sm100_f16(caps, facts)
        and facts.dtype == cudnn.data_type.BFLOAT16
        and (facts.d_qk, facts.d_v) == (128, 128)
        and facts.thd
        and not facts.has_paged_kv
        and not facts.causal
        and facts.window_left is None
        and not (facts.right_band_widening or facts.has_sink)
        and not facts.has_epilogue_gate
        and not _thd_decode_leg(caps, facts)
        and nonpaged_thd_split_choice(caps, facts)[0] <= 1
    )


def _sm100_paged_multi_q_whole_pack(caps: Capabilities, facts, knobs: Optional[SdpaFwdKnobs]) -> bool:
    """Paged THD d128 prefill on the SM100 half row whose unsplit multi-Q body packs a group the tile does not divide whole."""
    from .kernels.sm100.d128_f16_multi_q.contract import packs_whole_group

    g = facts.h_q // facts.h_kv if facts.h_kv else 0
    split = (knobs.split_kv if knobs else None) or 1
    return (
        _sm100_f16(caps, facts)
        and facts.has_paged_kv
        and (facts.d_qk, facts.d_v) == (128, 128)
        and packs_whole_group(g, thd=facts.thd, paged=True, split_kv=split)
    )


def _requires_divisible(caps: Capabilities, facts, knobs: Optional[SdpaFwdKnobs] = None, tile_m: int = 128) -> bool:
    """``pack_gqa_requires_divisible`` as the row prefers it. Where the Rubin policy row's owner packs a whole group that leaves
    dead tail rows, the plan offers packing for such a group only on decode-shaped graphs, whose S_q tokens fit one cluster of
    the selected body (``query_tile // G`` tokens per slab, as its grid counts them: decode / MTP / verify); on prefill it offers
    packing only where the divisor form it was fitted with would. The launched group stays the owner's (:func:`_pack_gqa_group`)."""
    if not caps.pack_gqa_requires_divisible or pack_gqa_requires_divisible(caps, facts, knobs):
        return caps.pack_gqa_requires_divisible
    g = facts.h_q // facts.h_kv if facts.h_kv else 0
    if g <= 1 or tile_m % g == 0 or caps.sm_lo == 90:
        # SM90: the owner's decode / MTP band (config_sm90.packs_whole_group) is the preference too.
        return False
    if caps.sm_lo != 107:
        if not caps.is_fp8:
            # The SM100 half row and its owners: mask-free THD prefill, whose multi-Q body packs the whole group at every length;
            # elsewhere decode-shaped graphs only (S_q tokens within one tile).
            return not (_sm100_mask_free_thd_pack(caps, facts) or _sm100_paged_multi_q_whole_pack(caps, facts, knobs)) and facts.s_q > tile_m // g
        # The SM100 FP8 bodies leave the choice to the packed-win test on the D128 / D256 flavors (the measured ones) for decode-shaped
        # graphs (S_q tokens within one cluster's packed rows), except where the split model would split a windowed packed
        # launch: it counts the whole cache, not the window the kernel walks.
        from .kernels.sm100.fp8_flavor_contract import padded_shape

        if padded_shape(facts) not in ((128, 128), (256, 256)) or facts.s_q > (tile_m // g) * ((knobs.cga if knobs else None) or 1):
            return True
        return _sm100_fp8_window_split_pack(caps, facts, knobs.cga if knobs else None)
    if caps.is_fp8:
        # The Rubin FP8 multi-Q body (CGA 2 unless pinned) and the D256 single-Q body (CGA 1): decode-shaped graphs only (S_q
        # tokens within one cluster's packed rows).
        from .kernels.sm107.fp8_flavor_contract import padded_shape

        body_cga = 1 if padded_shape(facts) == (256, 256) else 2
        return facts.s_q > (tile_m // g) * ((knobs.cga if knobs else None) or body_cga)
    body = select_sm107_half_geometry(facts, replace(knobs or SdpaFwdKnobs(), pack_gqa=True))
    return facts.s_q > body.softmax_wgs * (body.query_tile // g) * body.cga


def _sm90_one_wg_graph(caps: Capabilities, facts) -> bool:
    """A graph the SM90 policy row serves on the one-WG D64 body, which neither packs nor splits."""
    if caps.sm_lo != 90 or caps.implementation:
        return False
    from .kernels.sm90.d64_f16_one_wg import contract as native

    return native.in_domain(facts) and native.declaration_mismatch(facts) is None


def _pack_gqa_points(caps: Capabilities, facts, tile_m: int, cga: Optional[int] = None, split_kv: Optional[int] = None) -> Tuple[bool, ...]:
    """The pack_gqa axis, best first: ``(True, False)`` when packing wins,
    ``(False, True)`` when it is only eligible, ``(False,)`` when it is not.
    ``split_kv`` is the set's split (None = some plan): a GATED d256 graph packs
    only on the decode tile's split, whose combine applies the gate."""
    if caps.implementation == _sm90_decode_fp8.NAME:
        # The decode body packs the whole group into its MMA N axis, whatever the group's divisibility of tile_m.
        return (facts.h_q != facts.h_kv,)
    if not _pack_gqa_eligible(caps, facts, tile_m, split_kv, cga) or _sm90_one_wg_graph(caps, facts):
        return (False,)
    if facts.thd and not _thd_decode_leg(caps, facts):
        # On the admitted d128 half prefill tile, packing shortens the token
        # span along the causal diagonal and shares KV across query heads.
        # Keep the default bounded to the measured GQA4/GQA8 family; other
        # supported groups remain explicit tuning candidates. This also
        # covers a long declared envelope replayed with short live lengths.
        # Rubin paged THD on the D512 2x2 and the shared lookahead's envelope widths (measured: D512, D192/V192): packing
        # shares each K/V page across the group and keeps a short-Q graph from launching one mostly-empty tile per head.
        # Other envelope widths, exact D256 included, keep their order (unmeasured as a default).
        packed_shape = _selected_d_shape(caps, facts, SdpaFwdKnobs(pack_gqa=True, split_kv=split_kv, cga=cga))
        measured = (facts.d_qk, facts.d_v) in ((192, 192), (512, 512)) and _rubin_paged_thd_pack(facts, packed_shape, split_kv, cga)
        prefer = (
            _prefer_thd_pack_gqa(caps, facts)
            or measured
            or _sm100_mask_free_thd_pack(caps, facts)
            or _sm100_nonpaged_thd_pack_first(caps, facts)
            or _sm100_paged_thd_d64_decode_pack_first(caps, facts)
        )
        return (True, False) if prefer else (False, True)
    tile_q = _pack_gqa_tile_q(caps, facts, tile_m, cga)
    if caps.sm_lo == 90 and caps.sm_hi == 90:
        # SM90 runs one CTA per (Q tile, head, batch) and each walks the whole KV
        # range, so cost is the CTA COUNT: pack when it needs fewer grid tiles. A
        # packed tile holds tile_q // g whole tokens (a whole group that does not
        # divide the tile leaves its tail rows dead).
        g = _pack_gqa_group(caps, facts, tile_m, True)
        wins = 0 < g <= tile_q and _ceil_div(facts.s_q, tile_q // g) < _ceil_div(facts.s_q, tile_q) * g
    else:
        wins = _pack_gqa_wins(facts, tile_q)
        if wins and not _requires_divisible(caps, facts, SdpaFwdKnobs(cga=cga, split_kv=split_kv)):
            # When tile_q % G != 0 a packed tile holds tile_q // G tokens, its tail rows dead: packing wins only while it launches no
            # more Q tiles than the unpacked set (G per KV head here, since S_q < tile_q).  48/1 at S_q = 120 would
            # launch 60 two-token tiles against 48, 71/1 at S_q = 100 one-token tiles 100 against 71.  A group that
            # divides the tile always passes: ceil(S_q * G / tile_q) <= G.  Under partial PackGQA the tile holds the
            # packed subgroup p, not G (96/1 at a 64-row tile packs 32): the same test per subgroup, G / p of them.
            g = _pack_gqa_group(caps, facts, tile_m, True, split_kv)
            wins = 1 < g <= tile_q and _ceil_div(facts.s_q, tile_q // g) <= g
        if (
            wins
            and rubin_dense_d128_shared_leg(caps, facts)
            and not (facts.causal or facts.window_left is not None)
            and facts.s_q <= _D128_DECODE_TILE_ROWS
            and not _d128_decode_tile_fits(caps, facts, True)
        ):
            # Mask-free cc 10.7 dense d128 GQA whose UNPACKED unit fits the shared decode tile while the packed one
            # overflows it (S_q <= 128 < S_q x G): the unpacked decode tile leads -- MEASURED on the 216-SM cc 10.7
            # board (cuDNN 9.26.0.51, CUDA-graph replay, kernel time, 2026-10-08): b2 64/8 q128 KV 4k unpacked
            # decode tile 32.0 us against the packed cga2 body's 90.9 (split 2) / 98.1 (unsplit) and the backend's
            # 103.7; b2 64/8 q64 KV 4k 31.2 vs 31.9 (the packed body's split-4 arm) and b8 64/4 q128 KV 2k 97.2 vs
            # 97.3 at parity.  Packing keeps the lead where no unpacked tile fits (b2 64/8 q256 KV 4k: packed 93.9 vs
            # unpacked 191.2) and under a band (_sm100_banded_gqa_packs below).  The packed set stays listed.
            wins = False
        if (
            wins
            and facts.window_left is None
            and supports_native_d64_pack(
                _selected_d_shape(caps, facts, SdpaFwdKnobs(pack_gqa=True, split_kv=split_kv, cga=cga)),
                device_cc=facts.device_cc,
                fp8=facts.is_fp8 or facts.is_mxfp8,
                paged=facts.has_paged_kv,
                split_kv=split_kv or 1,
                cga=cga,
            )
            and facts.b * facts.h_q * _ceil_div(facts.s_q, tile_q) <= (facts.device_sm_count or 0)
            and _split_points(caps, facts, tile_m, None, cga, _pack_gqa_group(caps, facts, tile_m, True, split_kv))[0] == 1
        ):
            # Native D64 without a window whose packed set does not split: while the unpacked launch fits one wave, every CTA
            # streams the whole KV once either way and the packed CTA also computes G heads' rows, so unpacked leads; past one
            # wave, or under a window, packed does. A packed set that splits leads (cc 10.7 studies, 2026-10-31 / 11-01).
            wins = False
        if _sm107_fp8_dense_d128(caps, facts):
            # Packed never trails unpacked here at any S_q: unpacked pads every head's last 512-row tile (q576: 1.43-1.75x
            # the backend vs packed 0.85-0.87) and walks the causal band per head (q2048 square: 1.09 vs 0.93).
            wins = True
    if _sm100_fp8_unpacked_swap_ab_leads(caps, facts, cga):
        return (False, True)
    if wins or (_sm120_d512_windowed(caps, facts) and not (facts.is_fp8 or facts.is_mxfp8)) or _sm100_banded_gqa_packs(caps, facts):
        return (True, False)
    return (False, True)


# Most (batch, query head) units a windowed cc 10.0 FP8 decode runs unpacked on the swap-AB route
# (:func:`_sm100_fp8_unpacked_swap_ab_leads`).
SM100_FP8_UNPACKED_SWAP_AB_MAX_UNITS = 64
# Most packed query rows the cc 10.0 / 10.3 swap-AB route takes without an explicit SWAP_AB=1: past it the 32-column tile's token
# units run slower than the dual-KV plan. The 64-row body serves no token units (d128_tile): whether they lead turns on the
# batch, and the tile follows the rows alone.
SM100_FP8_SWAP_AB_MAX_ROWS = 64


def _sm100_fp8_unpacked_swap_ab_leads(caps: Capabilities, facts, cga: Optional[int]) -> bool:
    """A windowed cc 10.0 paged D128 per-tensor FP8 decode whose packed S_q x G rows overflow the swap-AB decode route while its
    unpacked S_q rows ride it: with at most SM100_FP8_UNPACKED_SWAP_AB_MAX_UNITS units the unpacked swap-AB launch leads the
    packed dual-KV one."""
    if not (_sm100_small_fp8(caps, facts) and facts.window_left is not None and facts.h_kv):
        return False
    from .kernels.sm100.fp8_flavor_contract import padded_shape

    shape, span = padded_shape(facts), 1 if cga is None else cga
    return (
        facts.b * facts.h_q <= SM100_FP8_UNPACKED_SWAP_AB_MAX_UNITS
        and _sm100_fp8_d128_swap_ab_route(facts, shape, span, facts.s_q)
        and not _sm100_fp8_d128_swap_ab_route(facts, shape, span, facts.s_q * (facts.h_q // facts.h_kv))
    )


def _sm107_fp8_dense_d128(caps: Capabilities, facts) -> bool:
    """The cc 10.7 per-tensor E4M3 dense (not THD, paged or padded) d128 prefill (the measured scope)."""
    return (
        caps.sm_lo == 107
        and facts.device_cc == (10, 7)
        and facts.is_fp8
        and not facts.is_mxfp8
        and facts.dtype == cudnn.data_type.FP8_E4M3
        and not facts.thd
        and not facts.has_paged_kv
        and not facts.padded
        and _selected_d_shape(caps, facts) == (128, 128)
    )


def _sm100_f16(caps: Capabilities, facts) -> bool:
    """The Blackwell datacenter f16 rows below Rubin (the row's capability range,
    not the device: ``sdpa_fwd_prefill_sm100`` spans cc 10.0-10.6, so B200 and
    GB300 both take this geometry)."""
    return 100 <= caps.sm_lo and caps.sm_hi < 107 and facts.dtype in (cudnn.data_type.HALF, cudnn.data_type.BFLOAT16)


def _sm100_small_fp8(caps: Capabilities, facts) -> bool:
    """The SM100 / SM103 per-tensor FP8 D64 / D128 bodies (dual-KV, multi-Q, swap-AB)."""
    return 100 <= caps.sm_lo and caps.sm_hi < 107 and facts.is_fp8 and not facts.is_mxfp8 and _selected_d_shape(caps, facts) in ((64, 64), (128, 128))


def _swa_kv_tiles(facts, *, token_span: int, tile_n: int) -> int:
    """Maximum issued KV range of this candidate's Q clusters under SWA.

    Mirrors the range, not the element mask: the last Q cluster retains its
    full token span, including padding, just as compute_kv_loop_bounds does.
    Distinct Q-start residues repeat after tile_n/gcd(token_span,tile_n)
    clusters. Within one residue, both unclipped bounds move by whole tiles;
    their clipped intersection is largest at one of the two integer points
    nearest its center. Thus planning never scans an unbounded Q sequence.
    """
    kv_tiles = _ceil_div(facts.s_kv, tile_n)
    if facts.window_left is None:
        return kv_tiles
    causal = facts.causal or facts.right_band_widening
    right = facts.right_bound if facts.right_band_widening else 0
    if facts.padded and facts.bottom_right:
        # Device KV lengths change the diagonal's tile residue. Bound every
        # possible alignment without reading a device value on the host.
        return min(kv_tiles, _ceil_div(token_span + facts.window_left + right + tile_n - 1, tile_n)) if causal else kv_tiles
    diagonal = facts.s_kv - facts.s_q if facts.bottom_right else 0
    if not causal:
        return max(0, kv_tiles - max(0, (diagonal - facts.window_left) // tile_n))
    q_tiles = _ceil_div(facts.s_q, token_span)
    period = tile_n // gcd(token_span, tile_n)
    step = period * token_span // tile_n
    longest = 0
    for residue in range(min(period, q_tiles)):
        lo = (residue * token_span + diagonal - facts.window_left) // tile_n
        hi = _ceil_div(residue * token_span + diagonal + token_span + right, tile_n)
        last = (q_tiles - 1 - residue) // period
        center = max(0, min(last, (kv_tiles - lo - hi) // (2 * step)))
        for index in (center, min(last, center + 1)):
            longest = max(longest, min(kv_tiles, hi + index * step) - max(0, lo + index * step))
    return longest


def _sm90_decode_fp8_kv_tiles(facts, tile_n: int) -> int:
    """KV tiles of the longest row-chunk walk on the SM90 FP8 decode body. A window clips a chunk's walk from its first
    token's window start to its last token's diagonal; the second chunk can start inside a token's group, so each chunk is
    priced over its own tokens rather than as disjoint equal spans."""
    kv_tiles = _ceil_div(facts.s_kv, tile_n)
    if facts.window_left is None or not facts.causal:
        return kv_tiles
    g = facts.h_q // facts.h_kv
    chunks, rows = _sm90_decode_fp8.row_chunks(facts.h_q, facts.h_kv, facts.s_q)
    longest = 0
    for c in range(chunks):
        first_tok = c * rows // g
        last_tok = (min((c + 1) * rows, g * facts.s_q) - 1) // g
        if facts.padded and facts.bottom_right:
            # Device KV lengths move the diagonal's tile residue: bound every alignment.
            span = _ceil_div(last_tok - first_tok + 1 + facts.window_left + tile_n - 1, tile_n)
        else:
            diagonal = facts.s_kv - facts.s_q if facts.bottom_right else 0
            lo = max(0, first_tok + diagonal - facts.window_left) // tile_n
            span = min(kv_tiles, _ceil_div(max(0, last_tok + diagonal + 1), tile_n)) - lo
        longest = max(longest, min(kv_tiles, span))
    return max(0, longest)


def _sm90_fp8_decode_wave_split(caps: Capabilities, facts) -> bool:
    """The domain of _sm90_fp8_decode_split_us: the SM90 FP8 decode body on a part it was measured on, on the measured pages,
    S_q <= 8, no window or sink."""
    return (
        caps.implementation == _sm90_decode_fp8.NAME
        and facts.device_name in _SM90_FP8_DECODE_SPLIT_DEVICES
        and facts.has_paged_kv
        and facts.page_size in _SM90_FP8_DECODE_SPLIT_PAGES
        and facts.s_q <= _SM90_FP8_DECODE_SPLIT_MAX_S_Q
        and facts.window_left is None
        and not facts.has_sink
        and not facts.thd
    )


def _sm90_fp8_decode_split_us(facts, split: int, sm_count: int) -> float:
    """Modelled latency in us of the SM90 FP8 decode body plus its combine at ``split`` (_SM90_FP8_DECODE_SPLIT)."""
    m = _SM90_FP8_DECODE_SPLIT
    chunks, n = _sm90_decode_fp8.row_chunks(facts.h_q, facts.h_kv, facts.s_q)
    tiles_per_cta = _ceil_div(_ceil_div(facts.s_kv, _sm90_decode_fp8.KV_TILE), split)
    t_n = _SM90_FP8_DECODE_SPLIT_TILE_US[n] * (m["two_chunk"] if chunks == 2 else 1.0)
    cta_us = m["f0"] + m["f1"] * n

    def wave_us(ctas: int) -> float:
        tau = (t_n ** m["k"] + (ctas * m["beta"]) ** m["k"]) ** (1.0 / m["k"])
        return cta_us + tiles_per_cta * tau

    full, tail = divmod(facts.b * facts.h_kv * chunks * split, sm_count)
    us = full * wave_us(sm_count) + (wave_us(tail) if tail else 0.0)
    if split == 1:
        return us
    rows = facts.s_q * facts.h_q * facts.b
    if facts.s_q >= _SERIAL_COMBINE_MIN_SQ:
        a, b, c, e = m["serial"]
        return us + a + b * max(0, split - 8) + c * rows * split + e * rows
    if split > DECODE_COMBINE_LEAN_GROUP:
        a, b, c = m["decode"]
        return us + a + b * split + c * rows * split
    a, c, e = m["lean"]
    return us + a + c * rows * split + e * rows


def _sm90_fp8_decode_wave_split_choice(facts, sm_count: int) -> int:
    if sm_count <= 0:
        return 1
    kv_tiles = _ceil_div(facts.s_kv, _sm90_decode_fp8.KV_TILE)
    candidates = split_kv_candidates(sm_count=sm_count, kv_tiles=kv_tiles, min_tiles=_SM90_FP8_DECODE_SPLIT_MIN_TILES)
    return min(candidates, key=lambda s: _sm90_fp8_decode_split_us(facts, s, sm_count))


def _sm80_d256_decode_split(caps: Capabilities, facts, tile_m: Optional[int]) -> bool:
    """SM80 half d256 decode on the short-d256 tile, the domain of _sm80_d256_decode_split_choice: paged at S_q <= 16, dense at S_q 1,
    no window. A window caps the keys each row reads, but the rule counts the whole cache, so windowed and longer padded graphs keep the
    shared model."""
    return (
        caps.sm_hi == 80
        and facts.dtype in (cudnn.data_type.HALF, cudnn.data_type.BFLOAT16)
        and facts.d_qk == facts.d_v == 256
        and not facts.thd
        and (facts.s_q <= 16 if facts.has_paged_kv else facts.s_q == 1)
        and facts.window_left is None
        and (tile_m or _sm80_config.default_tile_m(facts.d_qk, facts.d_v, facts.s_q, facts.thd)) == 64
    )


def _sm80_d256_decode_split_choice(facts, tile_m: Optional[int], tile_n: Optional[int], pack_g: int, sm_count: int) -> int:
    """The largest power-of-two split <= 64 (128 for single-row decode on a one-CTA grid) with >= _SM80_D256_DECODE_SPLIT_MIN_KV_TILES KV tiles
    per split, <= _SM80_D256_DECODE_SPLIT_MAX_WAVES waves of CTAs and a partial-O buffer under _SM80_SPLIT_PARTIAL_O_MAX_ELEMS."""
    kv_tiles = _ceil_div(facts.s_kv, tile_n or _sm80_config.default_tile_n(facts.d_qk, facts.d_v, facts.s_q, facts.thd, tile_m or 64))
    ctas = facts.b * (facts.h_q // pack_g) * _ceil_div(facts.s_q * pack_g, tile_m or 64)
    cap = 128 if facts.s_q == 1 and ctas == 1 else 64
    split = 1
    while (
        split < cap
        and kv_tiles // (2 * split) >= _SM80_D256_DECODE_SPLIT_MIN_KV_TILES
        and ctas * 2 * split <= _SM80_D256_DECODE_SPLIT_MAX_WAVES * sm_count
        and 2 * split * facts.b * facts.s_q * facts.h_q * facts.d_v < _SM80_SPLIT_PARTIAL_O_MAX_ELEMS
    ):
        split *= 2
    return split


def _sm80_small_grid_launch(facts, tile_m: Optional[int], tile_n: Optional[int], pack_g: int) -> Tuple[int, int]:
    """(launch units, KV tiles) of an SM80 paged PackGQA decode at the tiles the adapter runs when the graph requests none."""
    tm = (
        tile_m
        or _sm80_config.packed_decode_tile_m(facts.d_qk, facts.d_v, facts.s_q, pack_g)
        or _sm80_config.default_tile_m(facts.d_qk, facts.d_v, facts.s_q, facts.thd)
    )
    tn = tile_n or _sm80_config.default_tile_n(facts.d_qk, facts.d_v, facts.s_q, facts.thd, tm)
    return facts.b * (facts.h_q // pack_g) * _ceil_div(facts.s_q * pack_g, tm), _ceil_div(facts.s_kv, tn)


def _sm80_small_grid_split(caps: Capabilities, facts, tile_m: Optional[int], tile_n: Optional[int], pack_g: int) -> bool:
    """A100 paged half PackGQA decode / MTP / verify (S_q <= _SM80_PAGED_DECODE_MAX_S_Q, d64 / d128 / d256, no window, sink or bias,
    the whole cache visible) whose launch has at most _SM80_SMALL_GRID_MAX_UNITS units: the domain of _sm80_small_grid_split_choice."""
    top_left = (facts.causal or facts.right_band_widening) and not facts.bottom_right
    right = facts.right_bound if facts.right_band_widening else 0
    return (
        caps.sm_hi == 80
        and tuple(facts.device_cc or ()) == (8, 0)
        and facts.device_sm_count == _SM80_SMALL_GRID_SM_COUNT
        and facts.dtype in (cudnn.data_type.HALF, cudnn.data_type.BFLOAT16)
        and facts.has_paged_kv
        and not facts.thd
        and facts.window_left is None
        and not (facts.has_sink or facts.has_bias)
        and not (top_left and facts.s_q + right < facts.s_kv)
        and facts.d_qk == facts.d_v
        and facts.d_qk in (64, 128, 256)
        and facts.s_q <= _SM80_PAGED_DECODE_MAX_S_Q
        and pack_g > 1
        and pack_g * facts.h_kv == facts.h_q
        and _sm80_small_grid_launch(facts, tile_m, tile_n, pack_g)[0] <= _SM80_SMALL_GRID_MAX_UNITS
    )


def _sm80_small_grid_split_choice(facts, tile_m: Optional[int], tile_n: Optional[int], pack_g: int, sm_count: int) -> int:
    """Two CTAs per SM over the launch's units, capped at _SM80_SMALL_GRID_MAX_SPLIT and one split per KV tile. The count need not be a
    power of two."""
    units, kv_tiles = _sm80_small_grid_launch(facts, tile_m, tile_n, pack_g)
    return max(1, min(2 * sm_count // units, _SM80_SMALL_GRID_MAX_SPLIT, kv_tiles))


def _sm80_window_decode(caps: Capabilities, facts) -> bool:
    """SM80 half sliding-window decode without a sink, S_q <= 16 and not THD: the domain of _sm80_window_split_cap, the range its study timed."""
    return (
        caps.sm_hi == 80
        and facts.dtype in (cudnn.data_type.HALF, cudnn.data_type.BFLOAT16)
        and facts.window_left is not None
        and not facts.has_sink
        and not facts.thd
        and facts.s_q <= 16
    )


def _sm80_window_split_cap(facts, tile_m: Optional[int], tile_n: Optional[int], pack_g: int) -> int:
    """The smallest power of two covering the window's issued KV tiles for one Q tile. The SM80 kernels partition only the clipped
    window, so further splits run empty and add combine work; the shared model counts the whole cache (A100 nightly: b 1 over 131k keys
    split 64 under a 1024-key window ran 1.5x the best; study sm80_window_decode_split_cap_pcie_20261118)."""
    tile_m = tile_m or _sm80_config.default_tile_m(facts.d_qk, facts.d_v, facts.s_q, facts.thd)
    tile_n = tile_n or _sm80_config.default_tile_n(facts.d_qk, facts.d_v, facts.s_q, facts.thd, tile_m)
    tiles = _swa_kv_tiles(facts, token_span=max(1, tile_m // pack_g), tile_n=tile_n)
    cap = 1
    while cap < tiles:
        cap *= 2
    return cap


SM107_WINDOW_SPLIT_MIN_TILES = 5  # a window issuing fewer KV tiles per Q tile runs unsplit (sm107_swa_split_v3_20261118)
SM107_WINDOW_SPLIT_MAX_UNITS = 96  # so does a launch of this many (Q tile, head group, batch) units
SM107_WINDOW_SPLIT_CAP_FACTOR = 4  # elsewhere at most this many splits per window tile (power of two at or above)


SM107_WIDE_SPLIT_SHAPES = ((192, 128), (512, 512), (576, 512))  # the D192 multi-Q and D512 / D576 2x2 flavors
SM107_WIDE_TAIL_SPLIT_MIN_TILES = 16  # a dense cache off the KV tile splits from this many KV tiles (shorter ones lost to unsplit)
SM107_TAIL_SPLIT_SHAPES = ((128, 128), (256, 256))  # D128 single-/multi-Q and D256, packed or not


def _sm107_wide_packed_split(caps: Capabilities, facts, cga, pack_g: int) -> bool:
    """Rubin half splits that compose with the scalar KV-tail mask (a dense cache off the KV tile): the wide flavors packed, and
    D128 / D256 packed or not."""
    if not (caps.sm_lo == 107 and facts.dtype in (cudnn.data_type.HALF, cudnn.data_type.BFLOAT16) and not (facts.is_fp8 or facts.is_mxfp8)):
        return False
    shape = _selected_d_shape(caps, facts, SdpaFwdKnobs(split_kv=2, pack_gqa=pack_g > 1, cga=cga))
    return (pack_g > 1 and shape in SM107_WIDE_SPLIT_SHAPES) or shape in SM107_TAIL_SPLIT_SHAPES


def _window_split_decode(caps: Capabilities, facts) -> bool:
    """Half sliding-window decode, S_q <= 16, not THD, where _window_split caps the split: Rubin on a paged cache with padded Q, and
    SM90 D64 on either layout. The ranges their studies timed (Rubin: sm107_swa_split_v2_20261118; SM90 D64:
    sm90_d64_decode_pack_split_20261201)."""
    return (
        (caps.sm_lo == 107 and facts.has_paged_kv or caps.sm_lo == 90 and (facts.d_qk, facts.d_v) == (64, 64))
        and facts.dtype in (cudnn.data_type.HALF, cudnn.data_type.BFLOAT16)
        and not (facts.is_fp8 or facts.is_mxfp8)
        and facts.window_left is not None
        and not facts.thd
        and facts.s_q <= 16
    )


def _window_split(caps: Capabilities, facts, tile_m, tile_n, cga, pack_g: int, split: int) -> int:
    """The shared model counts the whole cache, but the Rubin kernels cut only the clipped window into SPLIT_KV chunks, and any split
    costs a fixed 1.3-1.8x at the low end (split 2 never led). Over a narrow window or a wide grid the unsplit kernel leads; elsewhere
    the model's split leads up to a few chunks per window tile (study sm107_swa_split_v2_20261118: 128-key windows ran unsplit at
    0.40-0.75 of the shipped split)."""
    launch = _split_launch(caps, facts, tile_m, tile_n, cga, pack_g, split_kv=2)
    rows = _pack_gqa_tile_q(caps, facts, tile_m, cga, split_kv=2)
    tiles = _swa_kv_tiles(facts, token_span=rows // pack_g, tile_n=tile_n or 128)
    if tiles < SM107_WINDOW_SPLIT_MIN_TILES or launch.q_tiles * launch.heads_q * facts.b >= SM107_WINDOW_SPLIT_MAX_UNITS:
        return 1
    cap = 1
    while cap < tiles:
        cap *= 2
    return min(split, SM107_WINDOW_SPLIT_CAP_FACTOR * cap)


def _sm90_decode_split(caps: Capabilities, facts) -> bool:
    """SM90 half causal decode without a window or sink, S_q <= 16, not THD, on the head dims its study timed: the domain of the SM90
    split constants (_SM90_SPLIT_KV_CTA_COST). A single-row graph counts as causal (its mask is a no-op, and the facts drop it).
    Windowed graphs keep the shared constants. The FP8 decode body takes the same constants until its own fit."""
    if caps.implementation == _sm90_decode_fp8.NAME:
        return True
    return (
        caps.sm_lo == 90
        and caps.sm_hi == 90
        and facts.dtype in (cudnn.data_type.HALF, cudnn.data_type.BFLOAT16)
        and not (facts.is_fp8 or facts.is_mxfp8)
        and facts.window_left is None
        and (facts.causal or facts.s_q == 1)
        and (not facts.has_sink or (facts.d_qk, facts.d_v) == (64, 64))
        and not facts.thd
        and facts.s_q <= 16
        and (facts.d_qk, facts.d_v) in _SM90_DECODE_SPLIT_D_SHAPES
    )


# A windowed SM100 / SM103 per-tensor FP8 launch that fills this many waves unsplit, over a window of at most this many KV tiles,
# runs unsplit: its kernels walk only the window, so a split adds waves and a combine and finds no idle SM to fill.
SM100_FP8_WINDOW_UNSPLIT_MIN_WAVES = 1.5
SM100_FP8_WINDOW_UNSPLIT_MAX_TILES = 20
# On the D64 / D128 bodies (measured there only), a window walk of at most this many KV tiles runs unsplit at any launch size: a
# split's second launch costs more than the few tiles it takes off the walk.
SM100_FP8_WINDOW_UNSPLIT_SHORT_TILES = 8
# On the D128 dual-KV / multi-Q bodies a longer walk splits only while the unsplit launch has fewer than this many CTAs per tile
# past SHORT_TILES: below one wave a split still costs more with every CTA it adds, and pays back only the tiles it cuts.
SM100_FP8_WINDOW_SPLIT_CTAS_PER_TILE = 5


def _sm100_fp8_window_unsplit(caps: Capabilities, facts, tile_m, tile_n, cga, pack_g: int) -> bool:
    """A windowed per-tensor FP8 graph on the SM100 / SM103 row whose unsplit launch already fills the part, a D64 / D128 one
    with a short window walk, or a D128 dual-KV / multi-Q one with too many CTAs for its walk (see the constants)."""
    if not (100 <= caps.sm_lo and caps.sm_hi < 107 and facts.is_fp8 and not facts.is_mxfp8 and facts.window_left is not None):
        return False
    rows = _pack_gqa_tile_q(caps, facts, tile_m, cga, split_kv=1)
    walk = _swa_kv_tiles(facts, token_span=rows // pack_g, tile_n=tile_n or 128)
    # Not on the paged D64 swap-AB tile: its split models (FP8_SWAP_AB_SPLIT_COSTS, _SM100_FP8_D64_PAGED_SWAP_SPLIT) price the
    # window-clipped walk.
    if walk <= SM100_FP8_WINDOW_UNSPLIT_SHORT_TILES and _sm100_small_fp8(caps, facts) and not _fp8_paged_d64_swap_ab(caps, facts, pack_g, cga):
        return True
    launch = _split_launch(caps, facts, tile_m, tile_n, cga, pack_g)
    ctas = launch.q_tiles * launch.heads_q * facts.b * launch.ctas_per_tile
    if (
        _sm100_small_fp8(caps, facts)
        and _selected_d_shape(caps, facts) == (128, 128)
        and not _sm100_fp8_swap_ab_split(caps, facts, cga, pack_g)
        and ctas >= SM100_FP8_WINDOW_SPLIT_CTAS_PER_TILE * (walk - SM100_FP8_WINDOW_UNSPLIT_SHORT_TILES)
    ):
        return True
    return walk <= SM100_FP8_WINDOW_UNSPLIT_MAX_TILES and ctas >= SM100_FP8_WINDOW_UNSPLIT_MIN_WAVES * (facts.device_sm_count or 0) > 0


class Fp8SwapAbTileCosts(NamedTuple):
    """One tile's entry of :class:`Fp8SwapAbSplitCosts`, in us of device time: a CTA's fixed cost (prologue, epilogue), its cost
    per 128-key KV tile streamed alone, the factor each of two CTAs sharing an SM runs slower by (2 where a CTA holds a whole
    SM: the 64-row body and the D256 flavor's 32-column unit), and its in-launch cluster fold, fixed plus per chunk (the fold
    moves the tile's rows).

    ``one_wave`` and ``max_kv_tiles`` bound the domain the entry was fitted on: launches whose unsplit CTAs fit one wave
    (units <= SMs) and whose walk is at most ``max_kv_tiles`` 128-key tiles. A launch outside it keeps the shared model
    (:func:`choose_split_kv`). ``min_chunk_tiles``: past the in-launch range (``CLUSTER_REDUCE_SPLITS``), where only
    two-launch splits exist, a split keeps at least this many KV tiles per chunk. ``partial_bytes_per_us``, when set, adds the
    combine launch's read of the split's FP32 partials, counted in the launch's MMA columns (units x MMA columns x chunks x
    d_v words), which bound the live rows' partials. ``hbm_bytes_per_us``, when set, is the HBM rate that floors the CTAs'
    streaming time at the launch's K / V bytes (units x walk tiles x 128 keys x a K and a V row of ``flavor`` bytes): a
    launch that saturates HBM gains nothing from more chunks."""

    fixed: float
    per_tile: float
    shared: float
    fold: Tuple[float, float]
    one_wave: bool = False
    min_chunk_tiles: int = 1
    partial_bytes_per_us: Optional[float] = None
    max_kv_tiles: Optional[int] = None
    hbm_bytes_per_us: Optional[float] = None


class Fp8SwapAbSplitCosts(NamedTuple):
    """One line's split model of the paged FP8 swap-AB decode tile (:func:`fp8_swap_ab_line`, :func:`fp8_swap_ab_split_cost`). ``tiles``
    is keyed by the tile ``contract.d64_columns``, ``contract.d128_tile`` or ``contract.d256_tile`` picks (MMA columns, live
    columns per sixteen-column group) and its flavor (:func:`fp8_swap_ab_flavor`: 64, 128 or 256); ``combine`` is the second
    (combine) launch, fixed plus per chunk, in us.
    ``cluster_residency`` maps (CTAs per SM, cluster size) to the co-resident clusters of that many CTAs, each built for that
    many CTAs per SM, as (clusters, SMs) on the line's measured part where they are fewest per SM: a cluster's CTAs share one
    GPC, so GPC sizes leave SMs idle, and parts of one line differ in GPC sizes. It bounds the in-launch form of the D64
    flavor (two CTAs per SM), the 64-row body and the D256 flavor (one) to one wave of clusters (:func:`resident_clusters`)."""

    tiles: Dict[Tuple[int, int, int], Fp8SwapAbTileCosts]
    combine: Tuple[float, float]
    cluster_residency: Dict[Tuple[int, int], Tuple[int, int]]


# Fitted on forced split x reduction-form ladders of CUDA-graph replay over a cold cache, keyed by fp8_swap_ab_line (cc 10.3 shares
# cc 10.0's model). Another part of a capability scales the cluster residency by its own SM count. The recorded ladders
# (swap_split_ladders_sm100_fp8_d64_forms.json, swap_split_ladders_sm100_fp8_d128.json, swap_split_ladders_sm100_fp8_d256.json) bound
# each model's regret; ``cluster_residency`` comes from cudnn.frost.occupancy.
FP8_SWAP_AB_SPLIT_COSTS: Dict[Tuple[int, int], Fp8SwapAbSplitCosts] = {
    (10, 0): Fp8SwapAbSplitCosts(
        tiles={
            # The D64 flavor's units, built for two CTAs per SM. Past the in-launch range a chunk keeps at least eight KV tiles,
            # which keeps the split among those its ladders time.
            (16, 8, 64): Fp8SwapAbTileCosts(2.6, 0.34, 1.36, (0.37, 0.045), min_chunk_tiles=8),
            (16, 16, 64): Fp8SwapAbTileCosts(4.8, 0.53, 1.35, (0.38, 0.071), min_chunk_tiles=8),
            (32, 16, 64): Fp8SwapAbTileCosts(5.1, 0.55, 1.28, (0.0, 0.116), min_chunk_tiles=8),
            (16, 8, 128): Fp8SwapAbTileCosts(5.0, 0.42, 1.34, (0.08, 0.095)),
            (16, 16, 128): Fp8SwapAbTileCosts(2.0, 0.42, 1.82, (0.08, 0.095)),
            (32, 16, 128): Fp8SwapAbTileCosts(2.0, 0.42, 1.82, (0.08, 0.095)),
            (64, 16, 128): Fp8SwapAbTileCosts(4.0, 0.35, 2.0, (1.4, 0.03), one_wave=True, min_chunk_tiles=16, max_kv_tiles=512),
            # The D256 flavor: one CTA per SM, or two for a 16-column launch past one wave (contract.d256_resident_ctas).
            (16, 8, 256): Fp8SwapAbTileCosts(
                1.0, 0.61, 1.01, (1.18, 0.02), one_wave=True, min_chunk_tiles=16, partial_bytes_per_us=4.5e6, hbm_bytes_per_us=7.0e6
            ),
            (16, 16, 256): Fp8SwapAbTileCosts(
                1.0, 0.40, 1.04, (1.58, 0.003), one_wave=True, min_chunk_tiles=8, partial_bytes_per_us=5.4e6, hbm_bytes_per_us=7.0e6
            ),
            (32, 16, 256): Fp8SwapAbTileCosts(
                2.7, 0.44, 2.0, (2.01, 0.024), one_wave=True, min_chunk_tiles=16, partial_bytes_per_us=5.8e6, hbm_bytes_per_us=7.0e6
            ),
        },
        combine=(2.1, 0.07),
        cluster_residency={
            (1, 2): (76, 152),
            (1, 4): (33, 148),
            (1, 8): (15, 152),
            (1, 16): (7, 152),
            (2, 2): (152, 152),
            (2, 4): (74, 152),
            (2, 8): (34, 148),
            (2, 16): (14, 152),
        },
    ),
    (10, 7): Fp8SwapAbSplitCosts(
        tiles={
            # The D64 flavor's unit (cc 10.7 holds at most eight packed rows in one, d64_paged_max_rows).
            (16, 8, 64): Fp8SwapAbTileCosts(1.26, 0.39, 1.31, (0.3, 0.081), min_chunk_tiles=8),
            (16, 8, 128): Fp8SwapAbTileCosts(7.0, 0.34, 1.34, (0.12, 0.043)),
            (16, 16, 128): Fp8SwapAbTileCosts(7.0, 0.34, 1.34, (0.12, 0.043)),
            (32, 16, 128): Fp8SwapAbTileCosts(3.5, 0.30, 2.0, (0.12, 0.043)),
            (64, 16, 128): Fp8SwapAbTileCosts(3.0, 0.3, 2.0, (1.8, 0.03), one_wave=True, min_chunk_tiles=16, partial_bytes_per_us=2.0e6, max_kv_tiles=512),
            (16, 8, 256): Fp8SwapAbTileCosts(
                1.0, 0.334, 1.99, (1.47, 0.0449), one_wave=True, min_chunk_tiles=16, partial_bytes_per_us=4.48e6, hbm_bytes_per_us=13.0e6
            ),
            (16, 16, 256): Fp8SwapAbTileCosts(
                1.0, 0.335, 1.94, (1.54, 0.0517), one_wave=True, min_chunk_tiles=8, partial_bytes_per_us=3.46e6, hbm_bytes_per_us=13.0e6
            ),
            (32, 16, 256): Fp8SwapAbTileCosts(
                1.11, 0.345, 2.0, (1.86, 0.00847), one_wave=True, min_chunk_tiles=16, partial_bytes_per_us=6.27e6, hbm_bytes_per_us=13.0e6
            ),
        },
        combine=(2.4, 0.055),
        cluster_residency={
            (1, 2): (106, 212),
            (1, 4): (46, 212),
            (1, 8): (22, 212),
            (1, 16): (8, 212),
            (2, 2): (212, 212),
            (2, 4): (92, 212),
            (2, 8): (46, 212),
            (2, 16): (22, 212),
        },
    ),
}


def fp8_swap_ab_line(device_cc) -> Tuple[int, int]:
    """The data line of the FP8 swap-AB engines ``device_cc`` reads (:data:`FP8_SWAP_AB_SPLIT_COSTS`,
    :data:`FUSED_FP8_SWAP_AB_UNIT_BOUND`): (10, 7), else (10, 0), which cc 10.0 and 10.3 share."""
    return (10, 7) if tuple(device_cc or ())[:2] == (10, 7) else (10, 0)


def fp8_swap_ab_split_costs(device_cc) -> Fp8SwapAbSplitCosts:
    """The split model of ``device_cc``'s line (:func:`fp8_swap_ab_line`, :data:`FP8_SWAP_AB_SPLIT_COSTS`)."""
    return FP8_SWAP_AB_SPLIT_COSTS[fp8_swap_ab_line(device_cc)]


def fp8_swap_ab_flavor(facts) -> int:
    """The flavor of the swap-AB tile that serves ``facts``: its padded head width, 64, 128 or 256 (the D64 flavor runs on the
    D128 physical tile)."""
    from .kernels.sm100.fp8_flavor_contract import padded_shape

    return padded_shape(facts)[0]


def resident_clusters(facts, split: int, ctas_per_sm: int) -> int:
    """Clusters of ``split`` CTAs, each built for ``ctas_per_sm`` CTAs per SM, the graph's device runs at once: the capability's
    cluster residency per SM (:class:`Fp8SwapAbSplitCosts`) times the device's SM count, rounded down; 0 for an unlisted size."""
    clusters, part_sms = fp8_swap_ab_split_costs(facts.device_cc).cluster_residency.get((int(ctas_per_sm), int(split)), (0, 1))
    return clusters * int(facts.device_sm_count or 0) // part_sms


def fp8_swap_ab_split_cost(
    split: int,
    *,
    costs: Fp8SwapAbSplitCosts,
    units: int,
    kv_tiles: int,
    q_tile: int,
    live: int,
    sm_count: int,
    in_launch: bool,
    d_v: int = 128,
    flavor: int = 128,
) -> float:
    """What a paged FP8 swap-AB launch of ``units`` units over ``kv_tiles`` 128-key tiles costs at ``split`` chunks, in us.

    Each CTA streams its chunk at a lone CTA's rate (``costs.tiles`` for the unit's ``q_tile`` columns and ``live`` columns of
    ``flavor``).
    The busiest SM holds ceil(CTAs / SMs) of them and runs them in waves of two co-resident CTAs, each slower by the tile's
    shared factor, and a lone CTA for an odd count: a partial last wave costs a whole one. A split adds its reduction: the
    tile's cluster fold when ``in_launch``, else the combine launch and, where the tile prices them, the ``d_v``-wide FP32
    partials it reads. HBM's share of the time is the same at every split and is left out, except where the tile sets an HBM
    rate: the launch then streams no faster than its K / V bytes at that rate."""
    entry = costs.tiles[(q_tile, live, flavor)]
    per_sm = _ceil_div(units * split, sm_count)
    cost = ((per_sm // 2) * entry.shared + per_sm % 2) * (entry.fixed + entry.per_tile * _ceil_div(kv_tiles, split))
    if entry.hbm_bytes_per_us:
        cost = max(cost, units * kv_tiles * 128 * 2 * flavor / entry.hbm_bytes_per_us)
    if split > 1 and not in_launch and entry.partial_bytes_per_us:
        cost += units * q_tile * split * d_v * 4 / entry.partial_bytes_per_us
    if split > 1:
        base, per_chunk = entry.fold if in_launch else costs.combine
        cost += base + per_chunk * split
    return cost


def _fp8_swap_ab_walk_tiles(facts, box_tokens: int) -> int:
    """The 128-key tiles a swap-AB unit of ``box_tokens`` Q tokens walks (_unit_bounds): a window clips the walk; a top-left
    diagonal or band sees only the first keys. A top-left unit walks its whole Q box, its padded tokens included, as the
    kernel's loop bounds count them; a bottom-right unit's live tokens end at the diagonal."""
    top_left = (facts.causal or facts.right_band_widening) and not facts.bottom_right
    kv_tiles = _swa_kv_tiles(facts, token_span=box_tokens if top_left else facts.s_q, tile_n=128)
    if top_left:
        box_end = _ceil_div(facts.s_q, box_tokens) * box_tokens
        kv_tiles = min(kv_tiles, _ceil_div(box_end + (facts.right_bound if facts.right_band_widening else 0), 128))
    return kv_tiles


def _fp8_swap_ab_box_tokens(q_tile: int, live: int, pack_g: int) -> int:
    """The Q tokens one swap-AB unit's Q box holds (the kernel's Q_BOX_TOKENS): its live columns over the packed group."""
    return max(1, q_tile * live // 16 // max(pack_g, 1))


def _fp8_swap_ab_unit_split(facts, q_tile: int, live: int, units: int, pack_g: int, sm_count: int) -> int:
    """The cheapest split of the swap-AB tile's launch on the device's capability (:func:`fp8_swap_ab_split_cost`),
    each priced with the reduction form its knob set takes (:func:`_fused_fp8_swap_ab_selected`), over the walk of
    :func:`_fp8_swap_ab_walk_tiles`."""
    kv_tiles = _fp8_swap_ab_walk_tiles(facts, _fp8_swap_ab_box_tokens(q_tile, live, pack_g))
    if kv_tiles <= 1:
        return 1
    costs = fp8_swap_ab_split_costs(facts.device_cc)
    flavor = fp8_swap_ab_flavor(facts)

    def cost(split: int) -> float:
        knobs = SdpaFwdKnobs(tile_m=q_tile, tile_n=128, cga=1, pack_gqa=pack_g > 1, split_kv=split)
        in_launch = split > 1 and _fused_fp8_swap_ab_selected(facts, knobs)
        return fp8_swap_ab_split_cost(
            split,
            costs=costs,
            units=units,
            kv_tiles=kv_tiles,
            q_tile=q_tile,
            live=live,
            sm_count=sm_count,
            in_launch=in_launch,
            d_v=int(facts.d_v),
            flavor=flavor,
        )

    from .kernels.sm100.d128_fp8_swap_ab.contract import CLUSTER_REDUCE_SPLITS

    # Past the in-launch range only two-launch splits exist; they keep the tile's thinnest chunk.
    thinnest = costs.tiles[(q_tile, live, flavor)].min_chunk_tiles
    candidates = [
        s for s in split_kv_candidates(sm_count=sm_count, kv_tiles=kv_tiles, min_tiles=1) if s <= CLUSTER_REDUCE_SPLITS[1] or kv_tiles // s >= thinnest
    ]
    return min(candidates, key=lambda split: (cost(split), split))


def _fp8_swap_ab_priced(facts, q_tile: int, live: int, units: int, pack_g: int, sm_count: int) -> bool:
    """Whether the swap-AB split model (:func:`_fp8_swap_ab_unit_split`) prices this launch: its tile has an entry and the
    launch is inside the domain the entry was fitted on (``one_wave``, ``max_kv_tiles``)."""
    entry = fp8_swap_ab_split_costs(facts.device_cc).tiles.get((q_tile, live, fp8_swap_ab_flavor(facts)))
    if entry is None or (entry.one_wave and units > sm_count):
        return False
    return entry.max_kv_tiles is None or _fp8_swap_ab_walk_tiles(facts, _fp8_swap_ab_box_tokens(q_tile, live, pack_g)) <= entry.max_kv_tiles


def _sm107_fp8_swap_ab_unit(caps: Capabilities, facts, cga: Optional[int], pack_g: int) -> bool:
    """A cc 10.7 split candidate that select_sm107_small_fp8_geometry (paged D64 and D128) or select_sm107_d256_fp8_geometry (paged
    D256) resolves to the swap-AB tile and that its split model prices (at D64 where the split can reduce inside the launch,
    :func:`_fp8_d64_folds_in_launch`)."""
    if not (caps.sm_lo == 107 and facts.is_fp8 and not facts.is_mxfp8 and facts.has_paged_kv and not facts.thd and facts.h_kv > 0):
        return False
    from .kernels.sm107.d128_fp8_swap_ab.contract import Geometry as SwapAB
    from .kernels.sm107.d256_fp8_single_q.contract import in_domain as in_d256_domain
    from .kernels.sm107.fp8_flavor_contract import padded_shape
    from .kernels.sm107.small_fp8_contract import in_domain

    knobs = SdpaFwdKnobs(pack_gqa=pack_g > 1, cga=cga)
    if padded_shape(facts) == (256, 256) and in_d256_domain(facts):
        return isinstance(select_sm107_d256_fp8_geometry(facts, knobs), SwapAB)
    if padded_shape(facts) == (64, 64):
        return _fp8_paged_d64_swap_ab(caps, facts, pack_g, cga) and _fp8_d64_folds_in_launch(facts)
    if padded_shape(facts) != (128, 128) or not in_domain(facts):
        return False
    return isinstance(select_sm107_small_fp8_geometry(facts, knobs), SwapAB)


def _sm100_fp8_swap_ab_split(caps: Capabilities, facts, cga: Optional[int], pack_g: int) -> bool:
    """A split candidate that lands on the automatic swap-AB decode body and is priced by its split model
    (:func:`_sm100_fp8_d128_swap_ab_route`, :func:`fp8_d256_swap_ab_route`; at D64 :func:`_fp8_paged_d64_swap_ab` where the split can
    reduce inside the launch, :func:`_fp8_d64_folds_in_launch`)."""
    if not (100 <= caps.sm_lo and caps.sm_hi < 107 and facts.is_fp8 and not facts.is_mxfp8):
        return False
    from .kernels.sm100.fp8_flavor_contract import padded_shape

    if padded_shape(facts) == (256, 256):
        return fp8_d256_swap_ab_route(facts, SdpaFwdKnobs(pack_gqa=pack_g > 1, cga=cga))
    if padded_shape(facts) == (64, 64):
        return _fp8_paged_d64_swap_ab(caps, facts, pack_g, cga) and _fp8_d64_folds_in_launch(facts)
    rows = facts.s_q * pack_g
    return rows <= SM100_FP8_SWAP_AB_MAX_ROWS and _sm100_fp8_d128_swap_ab_route(facts, padded_shape(facts), 1 if cga is None else cga, rows)


def _sm100_fp8_window_split_pack(caps: Capabilities, facts, cga: Optional[int]) -> bool:
    """A windowed per-tensor FP8 graph on the SM100 / SM103 row, short enough for the window to bound the walk, whose packed
    launch the split model splits (the launch underfills the part and :func:`_sm100_fp8_window_unsplit` does not apply)."""
    if not (100 <= caps.sm_lo and caps.sm_hi < 107 and facts.is_fp8 and not facts.is_mxfp8 and facts.window_left is not None and facts.h_kv):
        return False
    g = facts.h_q // facts.h_kv
    tokens = _pack_gqa_tile_q(caps, facts, 128, cga, split_kv=1) // g
    return _swa_kv_tiles(facts, token_span=tokens, tile_n=128) <= SM100_FP8_WINDOW_UNSPLIT_MAX_TILES and _split_points(caps, facts, 128, 128, cga, g)[0] > 1


def _split_model_overrides(caps: Capabilities, facts, tile_m: Optional[int], pack_g: int = 1, cga: Optional[int] = None, tile_n: Optional[int] = None) -> dict:
    """The constants choose_split_kv takes in place of the shared (SM100-fitted) ones, for the machines fitted on their own."""
    if _sm120_priced_tiles(caps, facts) and pack_g == 1 and (tile_m, tile_n) in _SM120_KV_TILE_PRICE:
        return _sm120_split_model(tile_m, tile_n)
    if caps.sm_lo == 120 and not (caps.is_fp8 or caps.is_mxfp8):
        units = facts.b * (facts.h_q // pack_g) * _ceil_div(facts.s_q * pack_g, tile_m or 128)
        if _sm120_paged_thd_split(caps, facts, tile_m):
            sms = facts.device_sm_count or 0
            if _selected_d_shape(caps, facts) == _SM120_D256_FLAVOR and units <= sms and facts.b * facts.h_kv > _SM120_PAGED_THD_D256_UNSPLIT_KV_SHARE * sms:
                return dict(_SM120_PAGED_THD_SPLIT, candidates=[1])
            if units <= _SM120_PAGED_THD_SPLIT_MAX_WAVES * sms:
                return dict(_SM120_PAGED_THD_SPLIT)
        return dict(min_tiles=_SM120_SPLIT_KV_MIN_TILES, combine_floor=_SM120_SPLIT_KV_COMBINE_FLOOR)
    if _sm80_chunk_split(caps, facts, tile_m):
        return dict(cta_cost=_SM80_SPLIT_KV_CTA_COST, combine_cost=_SM80_SPLIT_KV_COMBINE_COST)
    if _sm80_paged_thd_split(caps, facts):
        return dict(_SM80_PAGED_THD_SPLIT if facts.device_cc == (8, 0) else _SM80_PAGED_DECODE_SPLIT)
    if _sm80_paged_decode_split(caps, facts):
        if facts.device_cc == (8, 9) and facts.kv_dtype == cudnn.data_type.FP8_E4M3 and facts.d_qk in _SM89_FP8_KV_PAGED_DECODE_SPLIT:
            return dict(_SM89_FP8_KV_PAGED_DECODE_SPLIT[facts.d_qk])
        return dict(_SM80_PAGED_DECODE_SPLIT)
    if _fp8_paged_d64_swap_ab(caps, facts, pack_g, cga) and not _fp8_d64_folds_in_launch(facts):
        return dict(_SM100_FP8_D64_PAGED_SWAP_SPLIT)
    if _sm100_fp8_paged_decode_split(caps, facts, pack_g, cga):
        return dict(_SM100_FP8_DECODE_SPLIT)
    if _sm90_decode_split(caps, facts) or _sm90_paged_thd_split(caps, facts):
        return dict(
            cta_cost=_SM90_SPLIT_KV_CTA_COST,
            combine_cost=_SM90_SPLIT_KV_COMBINE_COST,
            combine_floor=_SM90_SPLIT_KV_COMBINE_FLOOR,
            ctas_per_sm=(
                1
                if not facts.thd or (facts.s_q <= SM90_PAGED_THD_DECODE_MAX_S_Q and facts.device_sm_count == _SM90_PAGED_THD_DECODE_SMS)
                else _SM90_PAGED_THD_CTAS_PER_SM
            ),
        )
    if _sm100_half_decode_split(caps, facts, cga):
        return dict(_SM100_DECODE_SPLIT)
    if _sm100_paged_thd_d64_decode_split(caps, facts, pack_g, cga):
        base = split_kv_candidates(sm_count=facts.device_sm_count or 0, kv_tiles=_ceil_div(facts.s_kv, tile_n or 128))
        odd = {s for s in _SM100_PAGED_THD_D64_DECODE_ODD_SPLITS if s <= base[-1]}
        return dict(_SM100_DECODE_SPLIT, candidates=sorted(set(base) | odd))
    if _sm100_d64_quadrant_decode_split(caps, facts, tile_m, tile_n, pack_g, cga):
        return dict(_SM100_D64_QUADRANT_DECODE_SPLIT, candidates=list(_SM100_D64_QUADRANT_DECODE_SPLIT["candidates"]))
    if _sm107_half_decode_split(caps, facts):
        return dict(_SM107_DECODE_SPLIT)
    return {}


def _sm107_half_decode_split(caps: Capabilities, facts) -> bool:
    """cc 10.7 half d128 paged decode with dense Q on the timed part's SM count: S_q <= 16, causal (or one row), no window or sink, not
    THD. The domain of _SM107_DECODE_SPLIT."""
    return (
        caps.sm_lo == 107
        and not (caps.is_fp8 or caps.is_mxfp8 or facts.is_fp8 or facts.is_mxfp8)
        and facts.dtype in (cudnn.data_type.HALF, cudnn.data_type.BFLOAT16)
        and (facts.d_qk, facts.d_v) == (128, 128)
        and facts.device_sm_count == _SM107_MEASURED_SMS
        and facts.has_paged_kv
        and not facts.thd
        and facts.window_left is None
        and not facts.has_sink
        and (facts.causal or facts.s_q == 1)
        and facts.s_q <= _SM107_DECODE_SPLIT_MAX_S_Q
    )


def _sm100_fp8_paged_decode_split(caps: Capabilities, facts, pack_g: int, cga: Optional[int]) -> bool:
    """A paged per-tensor FP8 D64 / D128 decode candidate (S_q <= 8, no window or sink, not THD) on the timed parts' SM count that
    resolves to the dual-KV or multi-Q body, not a swap-AB tile: the domain of _SM100_FP8_DECODE_SPLIT. Grace-Blackwell boards keep
    the shared constants until timed there, and so does a top-left band that stops short of the cache: its walk is s_q + right keys,
    not the s_kv the fit charged."""
    top_left = (facts.causal or facts.right_band_widening) and not facts.bottom_right
    right = facts.right_bound if facts.right_band_widening else 0
    return (
        _sm100_small_fp8(caps, facts)
        and facts.device_sm_count == _SM100_DECODE_SPLIT_SM_COUNT
        and facts.has_paged_kv
        and not facts.thd
        and facts.window_left is None
        and not facts.has_sink
        and facts.s_q <= _SM100_FP8_DECODE_SPLIT_MAX_S_Q
        and not (top_left and facts.s_q + right < facts.s_kv)
        and not _sm100_fp8_swap_ab_split(caps, facts, cga, pack_g)
        and not _fp8_paged_d64_swap_ab(caps, facts, pack_g, cga)
    )


def _sm100_half_decode_split(caps: Capabilities, facts, cga: Optional[int]) -> bool:
    """cc 10.0 half d128 decode at cga1 (the single-Q decode tile, whichever row lowers onto it) on a timed part's SM count, causal
    (or single-row), no window or sink, S_q <= 8, not THD: the domain of _SM100_DECODE_SPLIT. cc 10.3 keeps the shared constants."""
    return (
        caps.sm_lo == 100
        and cga in (None, 1)
        and not (caps.is_fp8 or caps.is_mxfp8)
        and tuple(facts.device_cc or ()) == (10, 0)
        and facts.device_sm_count in _SM100_HALF_DECODE_SPLIT_SM_COUNTS
        and facts.dtype in (cudnn.data_type.HALF, cudnn.data_type.BFLOAT16)
        and not (facts.is_fp8 or facts.is_mxfp8)
        and (facts.d_qk, facts.d_v) == (128, 128)
        and facts.window_left is None
        and (facts.causal or facts.s_q == 1)
        and not facts.has_sink
        and not facts.thd
        and facts.s_q <= _SM100_DECODE_SPLIT_MAX_S_Q
    )


def _sm100_d64_quadrant_decode_split(caps: Capabilities, facts, tile_m: Optional[int], tile_n: Optional[int], pack_g: int, cga: Optional[int]) -> bool:
    """A cc 10.0 half paged single-row GQA decode candidate, packed over the whole group, that select_sm100_small_half_geometry
    resolves to the D64 quadrant tile, on the timed part's SM count, no window or sink: the domain of
    _SM100_D64_QUADRANT_DECODE_SPLIT. The split is chosen before the body is resolved, so this asks the selector."""
    if not (
        _sm100_f16(caps, facts)
        and tuple(facts.device_cc or ()) == (10, 0)
        and facts.device_sm_count == _SM100_DECODE_SPLIT_SM_COUNT
        and (facts.d_qk, facts.d_v) == (64, 64)
        and facts.has_paged_kv
        and not facts.thd
        and facts.s_q == 1
        and facts.window_left is None
        and not facts.has_sink
        and facts.h_kv
        and facts.h_q > facts.h_kv
        and pack_g * facts.h_kv == facts.h_q
    ):
        return False
    from .kernels.sm100.small_half_contract import in_domain
    from .kernels.sm100.d64_f16_quadrant.contract import Geometry as Quadrant

    knobs = SdpaFwdKnobs(tile_m=tile_m, tile_n=tile_n, cga=cga, pack_gqa=True, split_kv=2)
    return in_domain(facts) and isinstance(select_sm100_small_half_geometry(facts, knobs), Quadrant)


def _sm80_paged_decode_split(caps: Capabilities, facts) -> bool:
    """The SM80 paged half decode domain whose split model counts two CTAs per SM (_SM80_PAGED_DECODE_SPLIT)."""
    return (
        caps.sm_hi == 80
        and facts.dtype in (cudnn.data_type.HALF, cudnn.data_type.BFLOAT16)
        and facts.has_paged_kv
        and not facts.thd
        and facts.window_left is None
        and facts.d_qk == facts.d_v
        and facts.d_qk in (64, 128)
        and facts.s_q <= _SM80_PAGED_DECODE_MAX_S_Q
    )


def _fp8_paged_d64_swap_ab(caps: Capabilities, facts, pack_g: int, cga: Optional[int]) -> bool:
    """A candidate (packing ``pack_g``, CGA ``cga``) that select_sm100_small_fp8_geometry or select_sm107_small_fp8_geometry
    resolves to the swap-AB tile's D64 flavor on the paged FP8 D64 decode route, every live row in one unit
    (d64_paged_max_rows). The split is chosen before the body is resolved, so this asks the selector."""
    if not (
        caps.is_fp8
        and caps.sm_lo in (100, 107)
        and facts.is_fp8
        and facts.has_paged_kv
        and not facts.thd
        and (facts.d_qk, facts.d_v) == (64, 64)
        and facts.h_kv > 0
    ):
        return False
    from .kernels.sm100.d128_fp8_swap_ab.contract import Geometry as SwapAB, d64_paged_max_rows

    if facts.s_q * (facts.h_q // facts.h_kv) > d64_paged_max_rows(facts.device_cc, facts.h_q // facts.h_kv):
        return False
    knobs = SdpaFwdKnobs(pack_gqa=pack_g > 1, cga=cga)
    if caps.sm_lo == 107:
        from .kernels.sm107.small_fp8_contract import in_domain as in_domain_107

        return in_domain_107(facts) and isinstance(select_sm107_small_fp8_geometry(facts, knobs), SwapAB)
    from .kernels.sm100.small_fp8_contract import in_domain

    return in_domain(facts) and isinstance(select_sm100_small_fp8_geometry(facts, knobs), SwapAB)


def _fp8_d64_folds_in_launch(facts) -> bool:
    """Whether a D64 FP8 swap-AB graph's split can reduce inside the launch (``contract.cluster_reduce_decline`` at two chunks):
    the domain the D64 entries of :data:`FP8_SWAP_AB_SPLIT_COSTS` price. A graph outside it (an FP8 O, a sink, Amax, base-2 Stats)
    keeps ``_SM100_FP8_D64_PAGED_SWAP_SPLIT``."""
    from .kernels.sm100.d128_fp8_swap_ab.contract import cluster_reduce_decline

    reason = cluster_reduce_decline(
        device_cc=facts.device_cc,
        d_shape=(64, 64),
        split_kv=2,
        d_v=facts.d_v,
        thd=facts.thd,
        has_sink=facts.has_sink,
        stats_log2=facts.has_stats_log2,
        half_o=facts.dtype_o in (cudnn.data_type.HALF, cudnn.data_type.BFLOAT16),
        has_amax=facts.amax_o_t is not None,
    )
    return reason is None


def _sm80_chunk_split(caps: Capabilities, facts, tile_m: Optional[int]) -> bool:
    """The SM80 domain whose split model reads the adapter's own grid and SM80 constants (_SM80_SPLIT_KV_CTA_COST)."""
    return (
        caps.sm_hi == 80
        and facts.dtype in (cudnn.data_type.HALF, cudnn.data_type.BFLOAT16)
        and facts.d_qk == facts.d_v == 128
        and not facts.thd
        and not facts.has_paged_kv
        and facts.causal
        and facts.window_left is None
        and not facts.has_bias
        and (tile_m or _sm80_config.default_tile_m(facts.d_qk, facts.d_v, facts.s_q, facts.thd)) == 128
    )


def _split_launch(caps: Capabilities, facts, tile_m, tile_n, cga, pack_g: int, *, physical: bool = True, split_kv: int = 1) -> _SplitKvLaunch:
    """The launch the wave-cost model sees. ``physical=False`` counts the MMA
    width per cluster (the count the model's constants were fitted with);
    ``physical=True`` counts every CTA the cluster launches (D512: 4 for 2)."""
    if caps.implementation == _sm90_decode_fp8.NAME:
        # One CTA per (row chunk, KV head, batch), split or not; the split prices the longest chunk walk.
        chunks, _ = _sm90_decode_fp8.row_chunks(facts.h_q, facts.h_kv, facts.s_q)
        return _SplitKvLaunch(chunks, facts.h_kv, _sm90_decode_fp8_kv_tiles(facts, tile_n or 128), 1)
    if _sm80_chunk_split(caps, facts, tile_m):
        # One CTA per 128-row tile of packed rows (groups may straddle tiles), walking 64-key tiles.
        return _SplitKvLaunch(
            _ceil_div(facts.s_q * pack_g, 128),
            facts.h_q // pack_g,
            _ceil_div(facts.s_kv, tile_n or _sm80_config.default_tile_n(facts.d_qk, facts.d_v, facts.s_q, facts.thd, 128)),
            1,
        )
    if _sm80_paged_thd_split(caps, facts):
        # One CTA per tile_m packed rows of the longest sequence, per (head group, sequence).
        tm = tile_m or _sm80_config.default_tile_m(facts.d_qk, facts.d_v, facts.s_q, facts.thd, pack_g)
        tn = tile_n or _sm80_config.default_tile_n(facts.d_qk, facts.d_v, facts.s_q, facts.thd, tm)
        return _SplitKvLaunch(_ceil_div(facts.s_q * pack_g, tm), facts.h_q // pack_g, _ceil_div(facts.s_kv, tn), 1)
    rows = _pack_gqa_tile_q(caps, facts, tile_m, cga, split_kv=split_kv)
    if (
        _sm100_f16(caps, facts)
        and not facts.thd
        and cga in (None, 1)
        and _selected_d_shape(caps, facts) == (64, 64)
        and facts.s_q * pack_g <= _D64_DECODE_TILE_ROWS
    ):
        # The d64 f16 decode tile (api_dsl._d64_decode_tile): one 128-row Q tile
        # per CTA once S_q x packed heads fit it, in place of the 256-row prefill.
        rows = _D64_DECODE_TILE_ROWS
    # Whole tokens per tile, counted per 128-row slab as the multi-Q grid counts them (CGA_TOKENS): the same count as
    # ceil(S_q * pack_g / rows) when the group divides the slab, and the true one when it does not (G96 at 512 rows: 4).
    tokens = rows // pack_g if rows <= 128 or 128 % pack_g == 0 else (rows // 128) * (128 // pack_g)
    kv_tiles = _ceil_div(facts.s_kv, tile_n or 128)
    ctas = cga or 1
    sm120_f16 = 120 <= caps.sm_lo and facts.dtype in (cudnn.data_type.HALF, cudnn.data_type.BFLOAT16)
    if _fp8_paged_d64_swap_ab(caps, facts, pack_g, cga):
        # The swap-AB tile splits the range its unit walks (_unit_bounds), not a whole Q tile's.
        from .kernels.sm100.d128_fp8_swap_ab.contract import d64_columns

        unit_tile, unit_live = d64_columns(facts.s_q * pack_g, pack_g, facts.device_cc)
        kv_tiles = _fp8_swap_ab_walk_tiles(facts, _fp8_swap_ab_box_tokens(unit_tile, unit_live, pack_g))
    elif _sm100_f16(caps, facts) or sm120_f16 or _sm100_small_fp8(caps, facts):
        # SM120 kernels clip the KV loop to the window too: the whole cache split 4 ways ran 2x (study sm120_swa_split_20261117).
        # So do the SM100 / SM103 per-tensor FP8 D64 / D128 bodies.
        kv_tiles = _swa_kv_tiles(facts, token_span=tokens, tile_n=tile_n or 128)
    elif caps.sm_lo == 107 and facts.is_fp8 and not facts.is_mxfp8 and _selected_d_shape(caps, facts) in ((192, 128), (256, 256), (512, 512)):
        # The Rubin per-tensor FP8 D192 / D256 / D512 bodies clip their KV walk to the window too.
        kv_tiles = _swa_kv_tiles(facts, token_span=tokens, tile_n=tile_n or 128)
    elif caps.sm_lo == 90 and caps.sm_hi == 90 and pack_g > 1 and (tile_m or 64) % pack_g:
        # The three-WG body clips its KV walk to the window too; its whole-group launches price the clipped range.
        kv_tiles = _swa_kv_tiles(facts, token_span=tokens, tile_n=tile_n or 128)
    if _sm100_f16(caps, facts) and physical:
        ctas = cga_ctas(_selected_d_shape(caps, facts)[0], cga)
    return _SplitKvLaunch(_ceil_div(facts.s_q, tokens), facts.h_q // pack_g, kv_tiles, ctas)


def _split_points(
    caps: Capabilities,
    facts,
    tile_m: Optional[int],
    tile_n: Optional[int],
    cga: Optional[int],
    pack_g: int = 1,
    *,
    unsplit_knobs: Optional[SdpaFwdKnobs] = None,
) -> List[Optional[int]]:
    """Ordered split-KV candidates for the chosen tile geometry.

    ``pack_g`` is the packed group of the set the split rides (1 = unpacked;
    :func:`_pack_gqa_group` -- the kernel's ``Cfg.PACK_G``, which is the GQA
    ratio G when it divides the tile (or fits it, where divisibility is not required) and
    a proper divisor of it under partial PackGQA): packing puts ``rows //
    pack_g`` tokens of ``pack_g`` heads in each Q tile and divides the head
    count by ``pack_g``, so the wave-cost model must see the PACKED launch —
    the packed grid is smaller, which is exactly when splitting pays.

    The value comes from :func:`choose_split_kv`'s wave-cost model, fed the
    EXACT launch geometry via :func:`_pack_gqa_tile_q` — the Q rows one grid
    tile covers, which on SM100 is the cluster's ``TILES_Q*TILE_M*CTA_MMA``.
    ``unsplit_knobs`` lets the no-split candidate carry a different complete
    geometry; D192 requires this because split-KV is CGA2-only while its tuned
    unsplit assignment may use CGA1. The generator respects structural limits
    (dense-only, no sink — mismatch() enforces the same, so an emitted >1
    never reaches a kernel that cannot honor it).

    A split the model asks for LEADS, with no-split behind it as the runner-up
    — so a plain ``build_plans()`` runs the split, and autotune / select_plan
    can still reach the unsplit plan. Emitting it the other way round meant the
    default build never used the split the model had just computed.
    """
    no_split = 1
    if not caps.split_kv_supported or _sm90_one_wg_graph(caps, facts):
        return [no_split]
    # The decode tile's ragged-Q leg (cga=1 on a THD-over-paged-KV graph at
    # S_q(max) == 1): the combine places the ragged O / Stats rows, so the
    # split path is the ONLY path -- the leading entry is at least 2 and there
    # is no unsplit runner-up.  On the cga=2 prefill tile the same graph rides
    # the THD leg, which packs its own flat grid and cannot split.
    ragged_decode = facts.thd and cga == 1 and _thd_decode_leg(caps, facts)
    # split_kv_supported is a ROW-wide flag; split_d_shapes narrows it to the
    # flavors that actually wire SplitHelpers. mismatch() already honours that
    # for an explicitly REQUESTED split, but this function proposes one on its
    # own, so it has to consult the same set or it hands back a knob the
    # lowering will reject (d64 wires no split; see config_sm100.CfgD64).
    # Read on the flavor the SPLIT leg lands on (a dense-only small tile walks to d128), as mismatch() does.
    if (
        caps.split_d_shapes is not None
        and _selected_d_shape(caps, facts, SdpaFwdKnobs(split_kv=2, pack_gqa=pack_g > 1, cga=cga)) not in caps.split_d_shapes
        and not _sm90_paged_thd_split(caps, facts)
    ):
        return [no_split]
    # Paged KV is padded by construction and the split composes with the
    # per-batch lengths (it IS the decode lever there) — see mismatch().
    # THD keeps the unsplit plan except a ragged decode and the per-arch paged THD splits (SM90, SM120, SM80, SM100 D64 one-row).
    # A sink splits on the SM100 / SM120 half flavors, on the SM80 half flavors over the whole cache, and,
    # over the whole cache, on the per-tensor FP8 plans mismatch() admits (the combine folds it once).
    # A windowed FP8 sink graph keeps the unsplit plan (its splits are unmeasured), except on the paged D64 swap-AB tile,
    # whose split was fitted under a window; MXFP8 keeps it too, and a gated graph's split (the gate rides its combine) carries no sink.
    if (
        (
            facts.thd
            and not ragged_decode
            and not _sm90_paged_thd_split(caps, facts)
            and not _sm120_paged_thd_split(caps, facts, tile_m)
            and not _sm80_paged_thd_split(caps, facts)
            and not _sm100_paged_thd_d64_decode_split(caps, facts, pack_g, cga)
        )
        or (
            facts.has_sink
            and (
                facts.is_mxfp8
                or (
                    facts.is_fp8
                    and (
                        (facts.window_left is not None and not _fp8_paged_d64_swap_ab(caps, facts, pack_g, cga))
                        or not supports_quantized_split_sink(
                            device_cc=facts.device_cc, pertensor=True, thd=facts.thd, d_shape=(facts.d_qk, facts.d_v), paged=facts.has_paged_kv
                        )
                    )
                )
                or facts.has_epilogue_gate
                or caps.sm_lo not in (80, 90, 100, 107, 120)
                # SM90: the sink folds into the combine on the D64 three-WG body only (#2976)
                or (caps.sm_lo == 90 and (facts.d_qk, facts.d_v) != (64, 64))
                # cc 10.7 / 9.0: a window already bounds the KV walk, and the split's combine measured slower there (sink-split study
                # 2026-11-01; SM90 D64: sm90_d64_decode_pack_split_20261201)
                or (caps.sm_lo in (90, 107) and facts.window_left is not None)
                # SM80: windowed sink splits are unmeasured (sm80_sink_split_20261128 timed the whole cache)
                or (caps.sm_lo == 80 and facts.window_left is not None)
            )
        )
        or (facts.padded and not facts.has_paged_kv)
        or facts.seq_q_trim
    ):
        return [no_split]
    decode_pack_g = _decode_tile_pack_g(facts, pack_g)
    # A gated graph's split exists on the d256 decode tile only (its combine applies
    # the gate: engines.d256_decode_tile_selected's split_kv arm) -- asked for the
    # SPLIT form, since the tile's unsplit form never carries a gate.
    gated_decode_tile = facts.has_epilogue_gate and _d256_decode_tile_selected(caps, facts, decode_pack_g, 2)
    if facts.has_epilogue_gate and not gated_decode_tile:
        # The fused O * sigmoid(G) epilogue lives in the unsplit kernel; the
        # combine would write the un-gated O (mismatch declines the same pair,
        # so this is hygiene: never PROPOSE a knob the row cannot honour).
        return [no_split]
    wide_tail = _sm107_wide_packed_split(caps, facts, cga, pack_g) and _ceil_div(facts.s_kv, tile_n or 128) >= SM107_WIDE_TAIL_SPLIT_MIN_TILES
    if _synth_kv_padding(caps, facts) and not wide_tail:
        # D128 scalar-tail splitting is available explicitly. Keep automatic
        # selection conservative until this tail domain is independently tuned
        # (the Rubin wide flavors are: wide_tail); paged graphs continue to use
        # their existing live-length split rule.
        return [no_split]
    # A quantized O is a legal split target: the partials stay WIDER than the
    # O dtype whatever it is, and the combine performs the only cast down to it.
    sm_count = facts.device_sm_count or 0
    if sm_count <= 0:
        # The ragged-Q leg has no unsplit form, nor has a gated graph on the decode
        # tile: keep a legal split without the SM count.
        return [2] if (ragged_decode or gated_decode_tile) else [no_split]
    if _d256_decode_tile_selected(caps, facts, decode_pack_g, 2):
        # The decode tile is a different machine from the one the prefill model
        # below was fitted on (one cta_group::1 CTA per (KV-head group, batch,
        # split) unit, HBM-bound, ~1 tile of fixed cost -- not cga2 clusters
        # with a 21-tile cost), so it has its own model.  The LEADING entry is
        # the choice that also pays for the split path's second host launch
        # (charged as if serialized with the GPU work -- SUPPORT_MATRIX_TRACKER.md
        # footnote d has the measured eager and replay numbers); the captured
        # caller's optimum, when it differs, is the runner-up -- the other way
        # round for a graph whose caller declared CUDA-graph replay
        # (facts.cuda_graph_replay: the second launch is paid once at capture);
        # no-split closes the list as usual.
        # The row's N extent (16, or the 32-column tile on cc 10.7) and the TOKEN UNITS it cuts a
        # (head group, batch) into: every unit is one more CTA streaming the KV range (the MTP step at
        # 24/2 = two units of two tokens), so the model sees them as streams; the KV range of a unit
        # spans its tokens (token_span = tokens per unit).
        from .kernels.sm100.d256_f16_contract import in_pilot_domain

        if caps.sm_lo == 100 and in_pilot_domain(facts):
            # Cost the same immutable geometry that becomes the public plan;
            # there is no adapter route to predict for these candidates.
            decode_q_tile = select_sm100_d256_geometry(facts, decode_pack_g > 1).query_tile
        elif caps.sm_lo == 100 and sm100_d192_swap_ab_geometry(facts, decode_pack_g > 1) is not None:
            decode_q_tile = sm100_d192_swap_ab_geometry(facts, decode_pack_g > 1).query_tile
        elif caps.sm_lo == 100 and sm100_d512_swap_ab_geometry(facts, decode_pack_g > 1) is not None:
            d512_units = facts.b * (facts.h_q // decode_pack_g)
            d512_tiles = _swa_kv_tiles(facts, token_span=16 // decode_pack_g, tile_n=tile_n or 128)
            eager = choose_d512_decode_split_kv(units=d512_units, kv_tiles=d512_tiles, sm_count=sm_count, launch_cost=decode_tile_split_launch_cost(caps))
            captured = choose_d512_decode_split_kv(units=d512_units, kv_tiles=d512_tiles, sm_count=sm_count)
            lead, runner = (captured, eager) if facts.cuda_graph_replay else (eager, captured)
            return list(dict.fromkeys((lead, runner, no_split)))
        else:
            decode_q_tile = decode_d256_q_tile_for_row(
                caps, facts.s_q, decode_pack_g, wide_launch=d256_wide_decode_launch_for_facts(facts, decode_pack_g), **_facts_decode_form_kw(facts)
            )
        tok_units = decode_d256_q_units(facts.s_q, decode_pack_g, decode_q_tile)
        geometry = dict(
            units=facts.b * (facts.h_q // decode_pack_g) * tok_units,
            kv_tiles=_swa_kv_tiles(facts, token_span=decode_q_tile // decode_pack_g, tile_n=tile_n or 128),
            sm_count=sm_count,
            q_tile=decode_q_tile,
            # the Blackwell line's combine form (its serial walk from S_q 3) and a row's own per-partial price (the cc 10.7 row's)
            serial_combine=facts.s_q >= _SERIAL_COMBINE_MIN_SQ,
            per_split=decode_tile_combine_per_partial(caps),
            # the ARCH LINE the row prices on (the Rubin and Blackwell decode tiles are sibling kernels with their own fits):
            # the row's, not the host device's, so a graph's ranked plans are the same on every host
            device_cc=decode_tile_line_cc(caps),
            # the combine's grid over the graph's REAL heads (the combine reduces one row per (q_row, head, batch)
            # whatever the packing): on cc 10.7 it decides the combine kernel the launch takes and so the combine's price
            combine_grid=(int(facts.b), int(facts.h_q), int(facts.s_q)),
            # the token units of one (head group, batch) stream the same KV range: one HBM stream per split for the pair
            token_units=tok_units,
        )
        eager = choose_decode_tile_split_kv(**geometry, launch_cost=decode_tile_split_launch_cost(caps))
        captured = choose_decode_tile_split_kv(**geometry, launch_cost=0.0)
        if gated_decode_tile:
            # The gate rides the split COMBINE: the tile's unsplit form cannot carry
            # it, so the model's "do not split" becomes the smallest split (its
            # combine is the gate's only home on the tile).  The unsplit entry that
            # closes the list is the d256 PREFILL kernel's fused epilogue -- a
            # different kernel, admissible on a dense cache only (the paged prefill
            # kernel has no gate), so a paged gated graph lists splits alone.
            eager, captured = max(eager, 2), max(captured, 2)
        lead, runner = (captured, eager) if facts.cuda_graph_replay else (eager, captured)
        points = [lead]
        closers = (runner,) if (gated_decode_tile and facts.has_paged_kv) else (runner, no_split)
        for split in closers:
            if split not in points:
                points.append(split)
        return points
    if sm120_decode_tile(caps, tile_m):
        # The SM120 decode tile streams stages through a ring, one CTA per SM: its own model.
        tokens = tile_m // pack_g
        envelope = _sm120_envelope(facts)
        split = choose_sm120_decode_split_kv(
            units=_ceil_div(facts.s_q, tokens) * facts.b * (facts.h_q // pack_g),
            kv_stages=_swa_kv_tiles(facts, token_span=tokens, tile_n=_sm120_decode_kv_stage(*envelope)),
            stage_bytes=_sm120_decode_stage_bytes(*envelope),
            d_v=envelope[1],
            sm_count=sm_count,
            paged=facts.has_paged_kv,
            # the paged rates were fitted counting every Q tile's stream
            streams=None if facts.has_paged_kv else facts.b * (facts.h_q // pack_g),
        )
        return [split, no_split] if split > 1 else [no_split]
    swap_pack_g = _decode_tile_pack_g(facts, pack_g)
    swap_live = sm100_d128_paged_swap_ab(facts, facts.s_q, swap_pack_g, cga, _d128_live16_fused_part(facts))
    if (
        _sm100_f16(caps, facts)
        and _selected_d_shape(caps, facts) == (128, 128)
        and swap_live in (8, 16)
        and (
            swap_live == 8
            or (facts.b * (facts.h_q // swap_pack_g) <= _D128_SWAP_AB_FUSED_PRICED_UNITS and _d128_swap_ab_fitted(sm_count, facts.device_cc))
            or _d128_swap_ab_wave_priced(facts.b * (facts.h_q // swap_pack_g), _ceil_div(facts.s_kv, 128), sm_count, facts.device_cc)
        )
        # the measured domain: eight live columns, or sixteen up to the priced units or under the wave term on a part with fitted
        # reduce rows; every unit
        # owning its KV head's stream (packed, or MHA): an unpacked GQA unit shares the stream with its group's other heads, and
        # that sharing is not modeled
        and (_d128_full_cache_decode(facts) or _d128_swap_ab_mtp_window(facts, sm_count))
        and swap_pack_g * facts.h_kv == facts.h_q
    ):
        # The D128 swap-AB decode tile is the d256 decode tile's machine at half the bytes per KV tile: one CTA per
        # (KV-head group, batch, split) streaming 128-key tiles, HBM-bound. The shared wave model (fitted on the single-Q
        # tile) under-splits it; its own model does not.
        geometry = dict(
            units=facts.b * (facts.h_q // swap_pack_g),
            kv_tiles=_swa_kv_tiles(facts, token_span=facts.s_q, tile_n=128),
            sm_count=sm_count,
            q_tile=16,
            device_cc=decode_tile_line_cc(caps),
            combine_grid=(int(facts.b), int(facts.h_q), int(facts.s_q)),
            stream_bytes=facts.d_v / 256,
        )
        eager_cost = decode_tile_split_launch_cost(caps)
        eager = choose_decode_tile_split_kv(**geometry, launch_cost=eager_cost)
        captured = choose_decode_tile_split_kv(**geometry, launch_cost=0.0)
        if pack_g > 1 and _decode_tile_blackwell_line(geometry["device_cc"]):
            # priced at the swap-AB tile the resolved set carries, not this policy set's tile_m
            eager = _d128_swap_ab_fused_split(facts, geometry["q_tile"], geometry, eager, eager_cost)
            captured = _d128_swap_ab_fused_split(facts, geometry["q_tile"], geometry, captured, 0.0)
        lead, runner = (captured, eager) if facts.cuda_graph_replay else (eager, captured)
        # A fused-only 16-column part whose lead split keeps two launches runs the single-Q tile: the shared model splits it.
        if not (swap_live == 16 and _d128_live16_fused_part(facts) and not _swap_ab_fused_admitted(facts, 16, lead)):
            points = [lead]
            for split in (runner, no_split):
                if split not in points:
                    points.append(split)
            return points
    unsplit_pack_g = None
    if unsplit_knobs is not None:
        unsplit_pack_g = _pack_gqa_group(caps, facts, unsplit_knobs.tile_m, unsplit_knobs.pack_gqa)
    overrides = _split_model_overrides(caps, facts, tile_m, pack_g, cga, tile_n)
    serial_combine_cost = overrides.pop(
        "serial_combine_cost", _SPLIT_KV_SERIAL_COMBINE_COST_QUANTIZED if (facts.is_fp8 or facts.is_mxfp8) else _SPLIT_KV_SERIAL_COMBINE_COST
    )
    swap_tile, swap_priced = None, False
    if _sm100_fp8_swap_ab_split(caps, facts, cga, pack_g) or _sm107_fp8_swap_ab_unit(caps, facts, cga, pack_g):
        # The swap-AB decode body launches its token units on the tile its flavor picks (d64_columns, d128_tile, d256_tile). The tile's own
        # split model prices them (_fp8_swap_ab_priced); a launch it does not price takes the shared model over the units, one CTA per unit,
        # at the CTAs per SM the unit is built for: the D256 flavor's d256_resident_ctas, else one (the D128 64-row body holds a whole SM).
        from .kernels.sm100.d128_fp8_swap_ab.contract import d64_columns, d128_launch_units, d128_tile, d256_resident_ctas, d256_tile

        flavor = fp8_swap_ab_flavor(facts)
        unit_tile = {64: d64_columns, 128: d128_tile, 256: d256_tile}[flavor]
        swap_tile, swap_live = unit_tile(facts.s_q * pack_g, pack_g, facts.device_cc)
        swap_units = d128_launch_units(facts.b, facts.h_q, pack_g, facts.s_q, swap_tile)
        swap_priced = _fp8_swap_ab_priced(facts, swap_tile, swap_live, swap_units, pack_g, sm_count)
        overrides["ctas_per_sm"] = d256_resident_ctas(swap_tile, swap_units, 1, sm_count) if flavor == 256 else 1

    def _choose(physical: bool) -> int:
        split_launch = _split_launch(caps, facts, tile_m, tile_n, cga, pack_g, physical=physical, split_kv=2)
        if swap_tile is not None:
            # The swap-AB unit runs one CTA over its walk, whatever cluster the candidate's policy row names.
            split_launch = split_launch._replace(
                q_tiles=swap_units // (facts.b * split_launch.heads_q),
                kv_tiles=_fp8_swap_ab_walk_tiles(facts, _fp8_swap_ab_box_tokens(swap_tile, swap_live, pack_g)),
                ctas_per_tile=1,
            )
        unsplit_launch = None
        if unsplit_knobs is not None:
            unsplit_launch = _split_launch(caps, facts, unsplit_knobs.tile_m, unsplit_knobs.tile_n, unsplit_knobs.cga, unsplit_pack_g, physical=physical)
            if swap_tile is not None and unsplit_pack_g == pack_g:
                unsplit_launch = split_launch
        return choose_split_kv(
            q_tiles=split_launch.q_tiles,
            heads_q=split_launch.heads_q,
            batch=facts.b,
            kv_tiles=split_launch.kv_tiles,
            sm_count=sm_count,
            # The combine's grid is (S_q, H, B) — the REAL head count, not the
            # packed one: packing folds heads into Q rows for the main kernel, but
            # the combine still reduces one block per (row, head, batch) of the
            # graph's own output.
            combine_rows=facts.s_q * facts.h_q * facts.b,
            ctas_per_tile=split_launch.ctas_per_tile,
            unsplit_launch=unsplit_launch,
            **overrides,
            serial_combine=facts.s_q >= _SERIAL_COMBINE_MIN_SQ,
            serial_combine_cost=serial_combine_cost,
        )

    if swap_priced:
        split = _fp8_swap_ab_unit_split(facts, swap_tile, swap_live, swap_units, pack_g, sm_count)
    elif _sm80_small_grid_split(caps, facts, tile_m, tile_n, pack_g):
        split = _sm80_small_grid_split_choice(facts, tile_m, tile_n, pack_g, sm_count)
        if facts.b > 1:
            # Two equal waves assume equal lengths; a batch may be ragged, where the model's deeper split balances better.
            model = (
                _sm80_d256_decode_split_choice(facts, tile_m, tile_n, pack_g, sm_count)
                if _sm80_d256_decode_split(caps, facts, tile_m)
                else _choose(physical=True)
            )
            split = max(split, model)
    elif _sm80_d256_decode_split(caps, facts, tile_m):
        split = _sm80_d256_decode_split_choice(facts, tile_m, tile_n, pack_g, sm_count)
    elif _sm90_fp8_decode_wave_split(caps, facts):
        split = _sm90_fp8_decode_wave_split_choice(facts, sm_count)
    else:
        split = _choose(physical=True)
    if _sm90_paged_thd_split(caps, facts) and facts.s_q <= SM90_PAGED_THD_DECODE_MAX_S_Q:
        # SM90 THD-Q decode / MTP whose unsplit launch already fills this many waves ran fastest unsplit on every timed row.
        launch = _split_launch(caps, facts, tile_m, tile_n, cga, pack_g)
        if launch.q_tiles * launch.heads_q * facts.b >= SM90_PAGED_THD_DECODE_UNSPLIT_WAVES * sm_count:
            split = no_split
    if _sm80_window_decode(caps, facts):
        split = min(split, _sm80_window_split_cap(facts, tile_m, tile_n, pack_g))
    if _window_split_decode(caps, facts):
        split = _window_split(caps, facts, tile_m, tile_n, cga, pack_g, split)
    if split > 1 and _sm100_fp8_window_unsplit(caps, facts, tile_m, tile_n, cga, pack_g):
        split = 1
    if _sm100_f16(caps, facts) and cga_ctas(_selected_d_shape(caps, facts)[0], cga) != (cga or 1):
        # The physical CTA count is a one-sided correction: every measured win of
        # counting D512's role CTAs is a LOWER split (decode-shaped D512: 64 -> 32,
        # 8 -> 4 on B200); the regime where it asks for MORE splits than the
        # MMA-width count the constants were fitted with (D512, S_q <= 128, long
        # KV) is unmeasured and timed slower on an SM100 board, so keep the
        # fitted answer there.
        split = min(split, _choose(physical=False))
    while caps.sm_lo == 90 and split > 1 and facts.b * facts.h_q * facts.s_q * split * facts.d_v >= _SM90_SPLIT_PARTIAL_ELEMENTS_LIMIT:
        split //= 2
    if ragged_decode:
        # No unsplit runner-up: the ragged final rows exist only through the combine.
        return [max(split, 2)]
    if split <= 1:
        return [no_split]
    return [split, no_split]


# NOTE: the softmax accumulator precision is NOT a knob axis. It changes
# numerics (the Rubin f16x2 exponent arm), so it is the
# sdpa(softmax_precision=) op attribute: a graph FACT that engines.mismatch
# gates against Capabilities.softmax_precisions. Heuristics never propose it —
# auto-proposing it was the CUDNN_SOFTMAX_PRECISION environment-knob failure
# mode this vocabulary exists to avoid.


# ---------------------------------------------------------------------------
# the combiner — complete assignments, Σ growth, never the cartesian product
# ---------------------------------------------------------------------------


# Rubin paged D128 / D256 prefix split envelopes: the declared S_kv bound, and the bound on the one-tile extra-wave arm, which lost
# past it (study paged_thd_long_kv_split_20261127).
SM107_PAGED_PREFIX_SPLIT_MAX_KV = 131072
SM107_PAGED_ONE_TILE_EXTRA_WAVE_MAX_KV = 32768


def paged_d256_prefix_launch(caps: Capabilities, facts) -> Optional[_SplitKvLaunch]:
    """Qualified two-CTA prefix geometry, shared by placement and split choice."""
    if not (
        caps.sm_lo == 107
        and (facts.d_qk, facts.d_v) == (256, 256)
        and paged_thd_split_domain(caps, facts)
        and getattr(cudnn._pybind_module._SdpaThdBinder, "supports_paged_d256_packed_split", False)
        and facts.dtype in (cudnn.data_type.HALF, cudnn.data_type.BFLOAT16)
        and facts.b >= 1
        and 4 <= facts.h_q <= 64
        and facts.h_kv > 0
        and facts.h_q % facts.h_kv == 0
        and facts.h_q // facts.h_kv in (1, 2, 4, 8, 16)
        and facts.page_size in (16, 128)
        and facts.causal
        and facts.bottom_right
        and not facts.right_band_widening
        and facts.window_left is None
        and 64 <= facts.s_q <= 1024
        and 2048 <= facts.s_kv <= SM107_PAGED_PREFIX_SPLIT_MAX_KV
        and facts.s_kv >= 4 * facts.s_q
        and facts.device_sm_count
    ):
        return None
    launch = _split_launch(caps, facts, 128, 128, 2, 1, split_kv=2)
    units = facts.b * launch.heads_q * launch.q_tiles
    resident = facts.device_sm_count // launch.ctas_per_tile
    return launch if units <= resident else None


SM100_PAGED_PACKED_SPLIT_CGA = {(64, 64): 1, (256, 256): 2}  # SM100/103 paged half packed split: D64 decode tile, D256 pair
# GQA groups up to this many heads; each must pack on the flavor (_pack_gqa_group > 1), so D256 declines groups 3 / 5 / 7.
SM100_PAGED_PACKED_SPLIT_MAX_GROUP = 16
# Declared S_q range measured (B200 study sm100_paged_d64_d256_prefill_20261111; 1-15: study sm100_paged_short_declared_q_20261211)
SM100_PAGED_PACKED_SPLIT_Q = (1, 1024)
SM100_PAGED_PACKED_SPLIT_KV = (2048, 131072)  # declared S_kv range measured (to 131072: study paged_thd_long_kv_split_20261127)
SM100_PAGED_PACKED_SPLIT_KV_PER_Q = 2  # declared S_kv >= this x S_q
# Past the first wave (study sm100_paged_packed_split_waves_20261112; B200, B300 transfer): the parts timed, the declared S_q up to which the
# packed split still leads, D64 also to 128 rows over at least this many KV tiles, and at most this many partitions.
SM100_PAGED_PACKED_SPLIT_WAVE_CCS = frozenset({(10, 0), (10, 3)})
SM100_PAGED_PACKED_SPLIT_WAVE_Q = {(64, 64): 64, (256, 256): 128}
SM100_PAGED_PACKED_SPLIT_D64_Q128_KV_TILES = 128
SM100_PAGED_PACKED_SPLIT_WAVE_MAX = 4


def sm80_dense_split_choice(facts) -> int:
    """The KV split the SM80 k_prefetch engine leads with on ``facts`` (its first knob set; 1 = unsplit): the decision
    placement keys the A100 dense chunk regime on, read from the planner rather than re-derived."""
    from .kernels.sm80.f16_k_prefetch.contract import NAME

    spec = next((s for s in ENGINE_SPECS if s.name == NAME), None)
    if spec is None:
        return 1
    sets = _knob_sets(spec, facts)
    return (sets[0].split_kv or 1) if sets else 1


def sm80_small_grid(facts) -> bool:
    """Whether the SM80 engines plan ``facts`` with the small-grid split (``_sm80_small_grid_split``, whole-group PackGQA at the
    engines' default tiles): the regime placement keys A100 small-grid decode on, read from the planner."""
    from .kernels.sm80.f16_k_prefetch.contract import NAME

    spec = next((s for s in ENGINE_SPECS if s.name == NAME), None)
    if spec is None or not facts.h_kv or facts.h_q % facts.h_kv:
        return False
    return _sm80_small_grid_split(spec.capabilities, facts, 0, 0, facts.h_q // facts.h_kv)


def sm100_dense_split_choice(row: str, facts) -> int:
    """The KV split the SM100 / SM107 bf16 forward ``row`` leads with on ``facts`` (its first knob set; 1 = unsplit), read from
    the planner as :func:`sm80_dense_split_choice` is. The SM107 row plans through its legacy policy spec."""
    spec = sm100_legacy_policy_spec(row) if row == "sdpa_fwd_prefill_sm107" else next((s for s in ENGINE_SPECS if s.name == row), None)
    if spec is None:
        return 1
    sets = _knob_sets(spec, facts)
    return (sets[0].split_kv or 1) if sets else 1


def sm100_paged_packed_split_choice(caps: Capabilities, facts) -> int:
    """SM100/103 paged bf16 D64 / D256 GQA prefix: the packed split count (:func:`_sm100_paged_packed_wave_split`, else the packed
    :func:`sm100_paged_tail_split_choice`), 1 when neither splits."""
    splits = _sm100_paged_packed_wave_split(caps, facts)
    if splits > 1 or (facts.d_qk, facts.d_v) not in SM100_PAGED_PACKED_SPLIT_CGA:
        return splits
    tail, packed = sm100_paged_tail_split_choice(caps, facts)
    return tail if packed else 1


def _sm100_paged_packed_wave_split(caps: Capabilities, facts) -> int:
    """SM100/103 paged bf16 D64 / D256 GQA prefix: the packed split count, 1 outside the domain.

    The packed launch (b x KV heads x packed Q tiles) underfills the part on these short-Q / long-KV graphs; split the KV
    loop over the idle clusters (four KV tiles per partition at least, 16 partials at most). With no idle cluster, short
    queries still split two to four ways (``SM100_PAGED_PACKED_SPLIT_WAVE_*``). The declaration bounds the launch: live
    lengths are never read."""
    d_shape = (facts.d_qk, facts.d_v)
    cga = SM100_PAGED_PACKED_SPLIT_CGA.get(d_shape)
    if not (
        cga is not None
        and caps.sm_lo == 100
        and facts.device_cc in ((10, 0), (10, 3))
        and paged_thd_split_domain(caps, facts)
        and facts.dtype in (cudnn.data_type.BFLOAT16, cudnn.data_type.HALF)  # the measured dtype, as the D128 split rule
        and facts.h_kv > 0
        and facts.h_q % facts.h_kv == 0
        and 1 < facts.h_q // facts.h_kv <= SM100_PAGED_PACKED_SPLIT_MAX_GROUP
        and facts.causal
        and facts.bottom_right
        and facts.window_left is None
        and not (facts.has_sink or facts.right_band_widening)
        and SM100_PAGED_PACKED_SPLIT_Q[0] <= facts.s_q <= SM100_PAGED_PACKED_SPLIT_Q[1]
        and SM100_PAGED_PACKED_SPLIT_KV[0] <= facts.s_kv <= SM100_PAGED_PACKED_SPLIT_KV[1]
        and facts.s_kv >= SM100_PAGED_PACKED_SPLIT_KV_PER_Q * facts.s_q
        and facts.device_sm_count
    ):
        return 1
    pack_g = _pack_gqa_group(caps, facts, 128, True, split_kv=2)
    if pack_g <= 1:
        return 1
    launch = _split_launch(caps, facts, 128, 128, cga, pack_g, split_kv=2)
    units = facts.b * launch.heads_q * launch.q_tiles
    slots = facts.device_sm_count // launch.ctas_per_tile
    budget = min(16, slots // max(1, units), launch.kv_tiles // 4)
    if budget >= 2:
        splits = _ceil_div(launch.kv_tiles, _ceil_div(launch.kv_tiles, budget))
    else:
        # No first-wave room: on short queries the packed split still beats the unpacked unsplit default (a THD graph has no
        # packed unsplit plan) -- two to four partitions, the fewest waves x loop tiles.
        if facts.device_cc not in SM100_PAGED_PACKED_SPLIT_WAVE_CCS:
            return 1
        short_q = facts.s_q <= SM100_PAGED_PACKED_SPLIT_WAVE_Q[d_shape] or (
            d_shape == (64, 64) and facts.s_q <= 128 and launch.kv_tiles >= SM100_PAGED_PACKED_SPLIT_D64_Q128_KV_TILES
        )
        if not short_q:
            return 1
        loop = lambda s: (_ceil_div(units * s, slots) * _ceil_div(launch.kv_tiles, s), s)
        splits = min(range(2, min(SM100_PAGED_PACKED_SPLIT_WAVE_MAX, launch.kv_tiles // 4) + 1), key=loop, default=1)
        if splits < 2:
            return 1
    knobs = SdpaFwdKnobs(sched_policy=SCHED_NATURAL, tile_m=128, tile_n=128, cga=cga, pack_gqa=True, split_kv=splits)
    return splits if mismatch(caps, facts, knobs) is None else 1


# Past the choosers above (study sm100_paged_split_v2_20261112; B200 train / holdout, B300 transfer): an SM100/103 paged bf16
# prefix they leave unsplit still splits when its KV loop is long next to the wave load. The equal-length check
# (sm100_paged_tail_split_equal_check_20261112, B200 and B300) kept one Q tile per unit at D64 (always split; D128: its split class) and more Q tiles
# at D256 (KV tiles past 2 x BREAK_EVEN x waves); the other branches lost up to 1.33x on equal-length batches and revert.
# Count = argmin PARTIAL_COST x waves x s + KV tiles / s (a partial's setup and combine vs the loop's tail).
SM100_PAGED_TAIL_SPLIT_CGA = {(64, 64): 1, (256, 256): 2}
SM100_PAGED_TAIL_SPLIT_CCS = frozenset({(10, 0), (10, 3)})
SM100_PAGED_TAIL_SPLIT_MAX_B = 16
SM100_PAGED_TAIL_SPLIT_Q = (1, 1024)  # declared S_q range measured (1-15: study sm100_paged_short_declared_q_20261211)
SM100_PAGED_TAIL_SPLIT_KV = (2048, 131072)  # declared S_kv range measured (to 131072: study paged_thd_long_kv_split_20261127)
SM100_PAGED_TAIL_SPLIT_ONE_TILE_DIMS = frozenset({64})
SM100_PAGED_TAIL_SPLIT_MULTI_TILE_BREAK_EVEN = {256: 74}
SM100_PAGED_TAIL_SPLIT_PARTIAL_COST = 16
SM100_PAGED_TAIL_SPLIT_COUNTS = (2, 3, 4, 6, 8, 12, 16)


def sm100_paged_tail_split_domain(caps: Capabilities, facts) -> bool:
    """FlashInfer's exact paged bf16 prefix on cc 10.0 / 10.3 as study sm100_paged_split_v2_20261112 declared it."""
    return (
        caps.sm_lo == 100
        and facts.d_qk == facts.d_v
        and (facts.d_qk, facts.d_v) in SM100_PAGED_TAIL_SPLIT_CGA
        and facts.device_cc in SM100_PAGED_TAIL_SPLIT_CCS
        and paged_thd_split_domain(caps, facts)
        and not facts.shape_overrides
        and facts.max_total_seq_len_q is None
        and facts.dtype in (cudnn.data_type.BFLOAT16, cudnn.data_type.HALF)
        and 1 <= facts.b <= SM100_PAGED_TAIL_SPLIT_MAX_B
        and facts.h_kv > 0
        and facts.h_q % facts.h_kv == 0
        and facts.h_q // facts.h_kv in (1, 2, 4, 8, 16)
        and facts.causal
        and facts.bottom_right
        and facts.window_left is None
        and not (facts.has_sink or facts.right_band_widening)
        and SM100_PAGED_TAIL_SPLIT_Q[0] <= facts.s_q <= SM100_PAGED_TAIL_SPLIT_Q[1]
        and SM100_PAGED_TAIL_SPLIT_KV[0] <= facts.s_kv <= SM100_PAGED_TAIL_SPLIT_KV[1]
        and facts.s_kv >= 2 * facts.s_q
        and bool(facts.device_sm_count)
        and facts.k_t is not None
        and facts.k_t.get_stride()[2] < facts.k_t.get_stride()[1]
    )


def sm100_paged_tail_split_choice(caps: Capabilities, facts) -> Tuple[int, bool]:
    """(split count, packing) past the measured choosers (``SM100_PAGED_TAIL_SPLIT_*``); (1, False) declines. GQA packs. The
    declaration bounds the launch: live lengths are never read."""
    if not sm100_paged_tail_split_domain(caps, facts):
        return 1, False
    d_shape = (facts.d_qk, facts.d_v)
    group = facts.h_q // facts.h_kv
    pack = group > 1
    cga = SM100_PAGED_TAIL_SPLIT_CGA[d_shape]
    q_tiles = _ceil_div(facts.s_q * (group if pack else 1), 128)
    units = facts.b * (facts.h_kv if pack else facts.h_q) * q_tiles
    slots = facts.device_sm_count // cga
    kv_tiles = _ceil_div(facts.s_kv, 128)
    if q_tiles == 1:
        if facts.d_qk not in SM100_PAGED_TAIL_SPLIT_ONE_TILE_DIMS:
            return 1, False
    else:
        break_even = SM100_PAGED_TAIL_SPLIT_MULTI_TILE_BREAK_EVEN.get(facts.d_qk)
        if break_even is None or kv_tiles * slots <= 2 * break_even * units:
            return 1, False
    counts = [s for s in SM100_PAGED_TAIL_SPLIT_COUNTS if kv_tiles // s >= 4]
    if not counts:
        return 1, False
    splits = min(counts, key=lambda s: (SM100_PAGED_TAIL_SPLIT_PARTIAL_COST * units * s / slots + kv_tiles / s, s))
    sched = SCHED_NATURAL if d_shape in SM100_PAGED_PACKED_SPLIT_CGA else SCHED_LPT
    knobs = SdpaFwdKnobs(sched_policy=sched, tile_m=128, tile_n=128, cga=cga, pack_gqa=pack, split_kv=splits)
    return (splits, pack) if mismatch(caps, facts, knobs) is None else (1, False)


def _paged_d256_thd_split_choice(caps: Capabilities, facts) -> int:
    launch = paged_d256_prefix_launch(caps, facts)
    if launch is None:
        return 1
    units = facts.b * launch.heads_q * launch.q_tiles
    resident = facts.device_sm_count // launch.ctas_per_tile
    # Budget four KV tiles per partition on average, bounding partial traffic.
    # A declared envelope is conservative: never read live lengths to refine it.
    budget = min(16, max(1, resident // units), max(1, launch.kv_tiles // 4))
    return _ceil_div(launch.kv_tiles, _ceil_div(launch.kv_tiles, budget))


def _d128_thd_split_units(facts, pack_g: int) -> int:
    """Bound actual token tiles, including a partial tile per live sequence."""
    token_rows = 128 // pack_g
    tiles = facts.b * _ceil_div(facts.s_q, token_rows)
    total = facts.max_total_seq_len_q
    if total is not None:
        # Each nonempty sequence buys its first tile with one token; every
        # additional tile needs token_rows more. This uses declared capacity,
        # never runtime device lengths, and remains valid for any ragged split.
        nonempty = min(facts.b, max(0, total))
        tiles = min(tiles, nonempty + max(0, total - nonempty) // token_rows)
    return tiles * (facts.h_q // pack_g)


def _d128_thd_split_wave_choice(facts) -> Tuple[int, bool]:
    """Rubin one-tile prefixes: score the physical packed/unpacked grids over one wave, else three; equal work prefers packing."""
    kv_tiles = _ceil_div(facts.s_kv, 128)
    sm_count = facts.device_sm_count or 128
    for waves in (1, 3):
        choices = []
        for pack in ((False, True) if facts.h_q != facts.h_kv else (False,)):
            group = facts.h_q // facts.h_kv if pack else 1
            units = _d128_thd_split_units(facts, group)
            if not units:
                continue
            budget = min(16, waves * sm_count // units, kv_tiles // 4)
            for splits in range(2, budget + 1):
                work = _ceil_div(units * splits, sm_count) * _ceil_div(kv_tiles, splits)
                choices.append((work, splits, not pack, pack))
        if choices:
            _, splits, _, pack = min(choices)
            return splits, pack
    return 1, False


def sm100_paged_d128_split_class(facts) -> Tuple[int, bool]:
    """(2, packing) when the declared class splits (the kernel picks the count), else (1, False); packing: strictly fewer Q tiles. One-tile
    chunks split packed, or unpacked within one wave of units (the multi-Q tile wins past it); longer ones need two partitions per unit."""
    group, one_tile = facts.h_q // facts.h_kv, facts.s_q <= 128
    # Whole-group tiles hold 128 // G tokens (dead tail rows when G does not divide 128).
    pack = group > 1 and _ceil_div(facts.s_q, 128 // group) * facts.h_kv < _ceil_div(facts.s_q, 128) * facts.h_q
    units, sm_count = _d128_thd_split_units(facts, group if pack else 1), facts.device_sm_count or 128
    # One-tile MHA has no group to pack; past one wave of units its single-Q split still beats the multi-Q tile on a 4K+ cache, at any
    # batch within the partials budget.
    mha_wave = (
        group == 1 and facts.s_kv >= SM100_PAGED_D128_MHA_WAVE_SPLIT_MIN_KV and _sm100_paged_d128_split_partials(facts) <= SM100_PAGED_D128_PACKED_SPLIT_BYTES
    )
    fits = (pack or units <= sm_count or mha_wave) if one_tile else 2 * units <= (3 if facts.s_kv >= 4096 else 1) * sm_count
    capped = not one_tile and (facts.s_kv > 16384 or group == 16) and _ceil_div(2 * units, sm_count) > 2
    return (2, pack) if units and fits and not capped else (1, False)


# Paged D128 GQA prefix envelope on the parts its study timed, sm103_paged_d128_envelope_20261112: pages 32 / 64, b <= 16, s_q 16-63
# and S_kv to 131072 split too (holdout new / old 0.113 geomean on B300, 0.126 on B200).
SM100_PAGED_D128_WIDE_CCS = frozenset({(10, 0), (10, 3)})
SM100_PAGED_D128_WIDE_PAGES = (16, 32, 64, 128)
SM100_PAGED_D128_WIDE_MAX_B = 16
SM100_PAGED_D128_PACKED_MAX_B = 512  # cc 10.0 / 10.3: one packed Q tile (s_q * G <= 128), study sm100_paged_d128_wide_batch_split_20261211
SM100_PAGED_D128_PACKED_SPLIT_BYTES = 120 << 20  # its device-split partials; with the plan metadata within a 128 MiB caller workspace
SM100_PAGED_D128_WIDE_MIN_Q = 16  # cc 10.7
SM100_PAGED_D128_SHORT_MIN_Q = 1  # cc 10.0 / 10.3: declared S_q 1-15 (study sm100_paged_short_declared_q_20261211)
SM100_PAGED_D128_WIDE_MAX_KV = 131072
# cc 10.0 / 10.3, packed Q within one 128-row tile (s_q * G <= 128): any head count up to this many query heads splits (past one
# tile, 4-64), and caches past SM100_PAGED_D128_WIDE_MAX_KV up to SM100_PAGED_D128_ONE_TILE_MAX_KV (study
# sm100_paged_d128_mtp_heads_20261229).
SM100_PAGED_D128_ONE_TILE_MAX_HEADS = 256
SM100_PAGED_D128_ONE_TILE_MAX_KV = 262144
# cc 10.0 / 10.3 one-tile MHA splits up to SM100_PAGED_D128_PACKED_MAX_B, and past one wave of units from this cache length (study
# sm100_paged_d128_mha_q1_split_20261230).
SM100_PAGED_D128_MHA_WAVE_SPLIT_MIN_KV = 4096
SM107_PAGED_PREFILL_SPLIT_WAVES = 2  # Rubin paged d128 GQA (group >= 4) split budget past one Q tile, in waves of SMs
# Rubin paged d128 on caches up to SM107_PAGED_SPLIT_WAVE_MAX_KV keys: a split that needs a second wave of CTAs must bring its loop work
# (waves x KV tiles per partition) below SM107_PAGED_SPLIT_WAVE_MAX_WORK of the unsplit launch's (study rubin_paged_split_floor_20261127).
SM107_PAGED_SPLIT_WAVE_MAX_KV = 5120
SM107_PAGED_SPLIT_WAVE_MAX_WORK = 0.6


# Rubin paged bf16 D64 GQA prefixes split on the D128 Rubin budget (the native split is #2502's); study
# sm107_paged_d64_split_20261112 measured these bounds.
SM107_PAGED_D64_SPLIT_MAX_B = 16
SM107_PAGED_D64_SPLIT_Q = (16, 1024)
SM107_PAGED_D64_SPLIT_KV = (2048, 131072)
SM107_PAGED_D64_SPLIT_PAGES = (16, 64)
# A one-tile D64 GQA chunk the budgets above leave unsplit splits on this many waves of SMs (study rubin_d64_one_tile_split_20261223).
SM107_PAGED_D64_ONE_TILE_SPLIT_WAVES = 3


def sm100_paged_d128_one_tile(facts) -> bool:
    """cc 10.0 / 10.3 THD Q whose packed group fits one 128-row tile (s_q * G <= 128): the class SM100_PAGED_D128_ONE_TILE_* widen."""
    group = facts.h_q // facts.h_kv if facts.h_kv and facts.h_q % facts.h_kv == 0 else 0
    return facts.device_cc in SM100_PAGED_D128_WIDE_CCS and facts.thd and group > 0 and facts.s_q * group <= 128


def _sm100_paged_d128_split_partials(facts) -> int:
    """Bytes the device split reserves for partials: twice the declared Q capacity."""
    capacity = facts.b * facts.s_q
    if facts.max_total_seq_len_q is not None:
        capacity = min(capacity, facts.max_total_seq_len_q)
    return 2 * capacity * facts.h_q * (facts.d_v + 1) * 4


def _sm100_paged_d128_max_b(facts) -> int:
    """Past SM100_PAGED_D128_WIDE_MAX_B requests only one Q tile per unit (a packed group, or MHA) splits: unsplit, the pair tile
    leaves most rows idle.

    The device split reserves partials for twice the declared Q capacity. Past SM100_PAGED_D128_PACKED_SPLIT_BYTES a fixed caller
    workspace would deselect the split and fall to the unsplit pair tile, which trails the backend on G2 (#3480)."""
    group = facts.h_q // facts.h_kv if facts.h_kv else 0
    fits = group >= 1 and facts.s_q * group <= 128 and _sm100_paged_d128_split_partials(facts) <= SM100_PAGED_D128_PACKED_SPLIT_BYTES
    return SM100_PAGED_D128_PACKED_MAX_B if fits else SM100_PAGED_D128_WIDE_MAX_B


def _sm107_paged_d64_split_domain(caps: Capabilities, facts) -> bool:
    return (
        caps.sm_lo == 107
        and paged_thd_split_domain(caps, facts)
        and (facts.d_qk, facts.d_v) == (64, 64)
        and getattr(cudnn._pybind_module._SdpaThdBinder, "supports_paged_packed_split", False)
        and facts.dtype in (cudnn.data_type.BFLOAT16, cudnn.data_type.HALF)
        and 1 <= facts.b <= SM107_PAGED_D64_SPLIT_MAX_B
        and facts.h_kv > 0
        and facts.h_q % facts.h_kv == 0
        and facts.h_q // facts.h_kv in (4, 8, 16)
        and facts.page_size in SM107_PAGED_D64_SPLIT_PAGES
        and facts.causal
        and facts.bottom_right
        and facts.window_left is None
        and not (facts.has_sink or facts.right_band_widening)
        and SM107_PAGED_D64_SPLIT_Q[0] <= facts.s_q <= SM107_PAGED_D64_SPLIT_Q[1]
        and SM107_PAGED_D64_SPLIT_KV[0] <= facts.s_kv <= SM107_PAGED_D64_SPLIT_KV[1]
        and facts.k_t is not None
        and facts.k_t.get_stride()[2] < facts.k_t.get_stride()[1]
    )


def paged_thd_split_choice(caps: Capabilities, facts, *, first_wave: bool = False) -> Tuple[int, bool]:
    """:func:`_measured_paged_thd_split_choice`, else :func:`sm100_paged_tail_split_choice`; (1, False) keeps the existing plan."""
    splits, pack = _measured_paged_thd_split_choice(caps, facts, first_wave=first_wave)
    return (splits, pack) if splits > 1 else sm100_paged_tail_split_choice(caps, facts)


def _measured_paged_thd_split_choice(caps: Capabilities, facts, *, first_wave: bool = False) -> Tuple[int, bool]:
    """Measured bounded-graph (split count, packing); one keeps the existing plan.

    Include batch in the grid estimate so multi-request chunks do not receive
    the split budget of an underfilled single request. On Rubin, GQA (group >= 4)
    prefill chunks past one Q tile get a two-wave budget; MHA, group 2 and one-tile
    queries keep the first-wave budget. Small-batch one-tile prefixes can use up to
    three waves when no first-wave split fits. ``first_wave`` scores Rubin with the first-wave budget only (the runner
    listed after the default; a mixed-length KV batch can lose with fewer partials). SM100/103 D128 takes :func:`sm100_paged_d128_split_class`,
    D64 / D256 GQA prefixes :func:`sm100_paged_packed_split_choice` (packed); Rubin D64 GQA prefixes take the Rubin budget below inside
    ``SM107_PAGED_D64_SPLIT_*``. On cc 10.3 and cc 10.7 the D128 envelope also admits pages 32 / 64 / 128 and s_q from 16 (from 1 on cc 10.0 / 10.3)
    (``SM100_PAGED_D128_WIDE_*``, ``SM100_PAGED_D128_SHORT_MIN_Q``); cc 10.3 also S_kv to 131072 and b to 16.
    """
    sm100_splits = sm100_paged_packed_split_choice(caps, facts)
    if sm100_splits > 1:
        return sm100_splits, True
    if (facts.d_qk, facts.d_v) == (256, 256):
        return _paged_d256_thd_split_choice(caps, facts), False
    wide = (caps.sm_lo == 100 and facts.device_cc in SM100_PAGED_D128_WIDE_CCS) or caps.sm_lo == 107
    one_tile = caps.sm_lo == 100 and sm100_paged_d128_one_tile(facts)
    d128 = (
        paged_thd_split_domain(caps, facts)
        and (facts.d_qk, facts.d_v) == (128, 128)
        and getattr(cudnn._pybind_module._SdpaThdBinder, "supports_paged_packed_split", False)
        and facts.dtype in (cudnn.data_type.BFLOAT16, cudnn.data_type.HALF)
        and 1 <= facts.b <= (64 if caps.sm_lo == 107 else _sm100_paged_d128_max_b(facts) if wide else 4)
        and (4 <= facts.h_q <= 64 or (one_tile and 1 <= facts.h_q <= SM100_PAGED_D128_ONE_TILE_MAX_HEADS))
        and facts.h_kv > 0
        and facts.h_q % facts.h_kv == 0
        and (facts.h_q // facts.h_kv in (1, 2, 4, 8, 16) or (caps.sm_lo == 100 and facts.h_q // facts.h_kv <= 16))
        and facts.page_size in (SM100_PAGED_D128_WIDE_PAGES if wide else (16, 128) if caps.sm_lo == 100 else (16,))
        and facts.causal
        and facts.bottom_right
        and facts.window_left is None
        and ((SM100_PAGED_D128_SHORT_MIN_Q if caps.sm_lo == 100 else SM100_PAGED_D128_WIDE_MIN_Q) if wide else 64) <= facts.s_q <= 1024
        and 2048
        <= facts.s_kv
        <= (
            max(SM100_PAGED_D128_WIDE_MAX_KV, SM100_PAGED_D128_ONE_TILE_MAX_KV)
            if one_tile
            else SM100_PAGED_D128_WIDE_MAX_KV if wide else SM107_PAGED_PREFIX_SPLIT_MAX_KV if caps.sm_lo == 107 else 32768
        )
        and facts.k_t is not None
        and (facts.k_t.get_stride()[2] < facts.k_t.get_stride()[1] or facts.device_cc in SM100_PAGED_D128_WIDE_CCS)
    )
    if not (d128 or _sm107_paged_d64_split_domain(caps, facts)):
        return 1, False
    if caps.sm_lo == 100:
        splits, pack = sm100_paged_d128_split_class(facts)
        # A group the tile does not divide splits packed, or unpacked within one Q tile (past it the unpacked split trailed).
        return (splits, pack) if pack or 128 % (facts.h_q // facts.h_kv) == 0 or facts.s_q <= 128 else (1, False)
    # Past one Q tile the declared capacity overstates mixed-length GQA units, so those chunks get a two-wave budget;
    # MHA / group 2 keep one wave.
    kv_tiles, sm_count = _ceil_div(facts.s_kv, 128), facts.device_sm_count or 128
    one_tile = min(facts.s_q, facts.max_total_seq_len_q or facts.s_q) <= 128
    prefill_gqa = facts.h_q // facts.h_kv >= 4 and not one_tile
    choices = _sm107_paged_split_choices(facts, SM107_PAGED_PREFILL_SPLIT_WAVES if prefill_gqa and not first_wave else 1)
    if choices:
        work, splits, units, _, pack = min(choices)
        if (facts.d_qk, facts.d_v) == (128, 128) and facts.s_kv <= SM107_PAGED_SPLIT_WAVE_MAX_KV and units * splits > sm_count:
            # The second wave repeats the CTA prologue and the partials need a combine; on a short cache that can eat the loop it saves.
            unsplit = min(_ceil_div(u, sm_count) for u in (_d128_thd_split_units(facts, g) for g in {1, facts.h_q // facts.h_kv}) if u) * kv_tiles
            if work >= SM107_PAGED_SPLIT_WAVE_MAX_WORK * unsplit:
                return 1, False
        return splits, pack
    if caps.sm_lo == 107 and facts.b <= 4 and facts.s_q <= 128 and 8192 <= facts.s_kv <= SM107_PAGED_ONE_TILE_EXTRA_WAVE_MAX_KV:
        # Preserve first-wave choices. One-tile queries can use more waves;
        # longer queries can already use an efficient backend prefill tile.
        splits, pack = _d128_thd_split_wave_choice(facts)
        if splits > 1:
            return splits, pack
    if one_tile and not first_wave and (facts.d_qk, facts.d_v) == (64, 64):
        # Left unsplit, a one-tile D64 GQA chunk runs the multi-Q tile, which trails the split single-Q plan.
        choices = _sm107_paged_split_choices(facts, SM107_PAGED_D64_ONE_TILE_SPLIT_WAVES)
        if choices:
            _, splits, _, _, pack = min(choices)
            return splits, pack
    return 1, False


def _sm107_paged_split_choices(facts, waves: int):
    """Rubin (loop work, splits, units, unpacked, pack) per grid that splits within ``waves`` waves of SMs.

    The budget comes from the same declared packed-token capacity bound as Blackwell; never read runtime sequence lengths
    here. A partition keeps four KV tiles to amortize setup and combine. Equal loop work prefers fewer partials, then
    fewer physical CTAs, then the packed grid: the declaration bounds the live tokens from above, and packed tiles shrink
    with them while unpacked ones keep a tile per head."""
    kv_tiles = _ceil_div(facts.s_kv, 128)
    sm_count = facts.device_sm_count or 128
    choices = []
    for pack in (False, True):
        units = _d128_thd_split_units(facts, facts.h_q // facts.h_kv if pack else 1)
        if not units:
            continue
        budget = min(16, max(1, waves * sm_count // units), max(1, kv_tiles // 4))
        loop_tiles = _ceil_div(kv_tiles, budget)
        splits = _ceil_div(kv_tiles, loop_tiles)
        if splits > 1:
            choices.append((_ceil_div(units * splits, sm_count) * loop_tiles, splits, units, not pack, pack))
    return choices


THD_D192_SPLIT_MAX_HEADS = 64  # nonpaged THD d192 x 128 MHA splits up to this many heads,
THD_D192_SPLIT_MAX_S_Q = 1024  # ... this many query tokens per request,
THD_D192_SPLIT_MAX_KV = 131072  # ... over a cache of at most this many keys


def nonpaged_thd_split_choice(caps: Capabilities, facts) -> Tuple[int, bool]:
    """(split count, packing) for the underfilled nonpaged tile; one keeps the old choice.

    B200 / released cuDNN 9.26, BF16 THD, Hq=Hkv, Q64..1024/KV2K..32K:
    the smaller tile plus splitting beats the wide unsplit tile and backend
    while the launch is underfilled. Bounded overrides use their declared
    envelope; full prefill and other graph features keep their existing policy.
    Bottom-right prefixes are at least three quarters KV, so the unmasked loop
    bounds their work closely. B200 / released cuDNN 9.27 also qualifies exact
    D128 FP16/BF16 with integral GQA1..16 on Blackwell, fixed or bounded, with
    or without packed Stats; the same first-wave budget avoids splitting
    already-filled/full-prefill grids. Rubin reuses this budget for its native
    packed D128 and MLA paths, with the device's actual SM count. Blackwell and
    Rubin D128 count the CTAs of the actual candidate: a packed CTA holds
    128 / (H_q/H_kv) tokens of one KV head's group, and a declared
    ``max_total_seq_len_q`` bounds ragged batches. It also admits Q8..63, where
    the backend ran 2-16x slower than the split, and may fill a second wave
    when that shortens waves x KV loop.
    """
    if _sm100_short_q_thd_split(caps, facts):
        return _sm100_short_q_split(facts)[0]
    d128 = (facts.d_qk, facts.d_v) == (128, 128)
    if d128:
        # Reuse the MLA launch budget for native half ragged prefixes.
        if caps.sm_lo not in (100, 107) or facts.h_kv <= 0 or facts.h_q % facts.h_kv or facts.h_q // facts.h_kv not in (1, 2, 4, 8, 16):
            return 1, False
    elif (facts.d_qk, facts.d_v) != (192, 128) or facts.h_q != facts.h_kv:
        return 1, False
    counted_d128 = d128 and caps.sm_lo in (100, 107)
    if not (
        thd_split_domain(caps, facts)
        and not facts.has_paged_kv
        and getattr(cudnn._pybind_module._SdpaThdBinder, "supports_nonpaged_d128_packed_split" if d128 else "supports_nonpaged_packed_split", False)
        and (facts.dtype == cudnn.data_type.BFLOAT16 or (d128 and facts.dtype == cudnn.data_type.HALF))
        and 1 <= facts.b <= 4
        and 4 <= facts.h_q <= (64 if d128 else THD_D192_SPLIT_MAX_HEADS)
        and (8 if counted_d128 else 64) <= facts.s_q <= (1024 if d128 else THD_D192_SPLIT_MAX_S_Q)
        and (_SM107_THD_SPLIT_MIN_KV if counted_d128 and caps.sm_lo == 107 else 2048) <= facts.s_kv <= (32768 if d128 else THD_D192_SPLIT_MAX_KV)
        and (facts.s_kv >= 2048 or _SM107_THD_SPLIT_SHORT_KV_RATIO * facts.s_q <= facts.s_kv)
        and 4 * facts.s_q <= facts.s_kv
        and (not facts.causal or facts.bottom_right)
        and not facts.right_band_widening
        and facts.window_left is None
        and facts.device_sm_count
    ):
        return 1, False
    return _thd_split_wave_choice(facts, kv_tiles=_ceil_div(facts.s_kv, 128), counted=counted_d128, rubin=caps.sm_lo == 107)


def _thd_split_wave_choice(facts, *, kv_tiles: int, counted: bool, rubin: bool) -> Tuple[int, bool]:
    """nonpaged_thd_split_choice's (split count, packing) once the graph is in its domain.

    Do not overfill the wave budget (Blackwell/Rubin D128 two, else one): beyond it the extra partials/combine usually cost more
    than the shorter loop saves. Four KV tiles per partition amortize that overhead. Reuse the power-of-two specialization set;
    selection uses host graph facts only, never live device lengths."""
    group = facts.h_q // facts.h_kv
    budget = facts.device_sm_count * (2 if counted else 1)
    choices = []
    for pack in (False, True) if counted and group > 1 else (False,):
        rows = 128 // group if pack else 128
        q_tiles = facts.b * _ceil_div(facts.s_q, rows)
        if counted and facts.max_total_seq_len_q:
            # Each sequence leaves at most one partial tile.
            q_tiles = min(q_tiles, (facts.max_total_seq_len_q + facts.b * (rows - 1)) // rows)
        units = q_tiles * (facts.h_q // group if pack else facts.h_q)
        for s in split_kv_candidates(sm_count=facts.device_sm_count, kv_tiles=kv_tiles):
            if counted and rubin and s > 16:
                break  # Rubin D128 was measured at splits 2-16
            if s > 1 and units * s <= budget and kv_tiles // s >= 4:
                # Fewest waves x loop, then fewer partials, then unpacked (packed on Rubin).
                prefer = not pack if rubin else pack
                choices.append((_ceil_div(units * s, facts.device_sm_count) * _ceil_div(kv_tiles, s), s, prefer, pack))
    if not choices:
        return 1, False
    _, splits, _, pack = min(choices)
    return splits, pack


SM100_THD_SHORT_Q_SPLIT_MAX_S_Q = 7  # nonpaged_thd_split_choice's prefill band starts at 8 query rows
SM100_THD_SHORT_Q_OVERFULL_MIN_TILES = 8  # KV tiles per half when the short-Q split overfills its wave budget


def _device_scale(facts) -> bool:
    from ..graph_analyzer import device_scale

    return device_scale(facts)


def _sm100_short_q_split(facts) -> Tuple[Tuple[int, bool], str]:
    """nonpaged_thd_split_choice's (split count, packing) inside _sm100_short_q_thd_split, and what set it: "wave" (the budget's
    choice, split or not), "overfull" (halving a long cache past the budget), "short_kv" (_sm100_q1_short_kv_split) or "short_q"
    (_sm100_short_q_gqa_split)."""
    kv_tiles = _ceil_div(facts.s_kv, 128)
    choice = _thd_split_wave_choice(facts, kv_tiles=kv_tiles, counted=True, rubin=False)
    if choice[0] > 1:
        return choice, "wave"
    if tuple(facts.device_cc or ()) == (10, 3) and facts.dynamic_scale and not _device_scale(facts):
        # A host runtime attn_scale keeps the unsplit tile there: it trails the backend (placement._runtime_scale_behind_backend).
        # A device-resident one leads it (placement._device_scale_guarded_lead) and halves like a float scale.
        return choice, "wave"
    # Past the wave budget a 1-7 row launch is still bound by its KV loop: halving it beats the unsplit tile.
    if kv_tiles // 2 >= SM100_THD_SHORT_Q_OVERFULL_MIN_TILES:
        return (2, facts.h_q > facts.h_kv), "overfull"
    if _sm100_q1_short_kv_split(facts, kv_tiles):
        return (2, True), "short_kv"
    if _sm100_short_q_gqa_split(facts, kv_tiles):
        return (2, True), "short_q"
    return choice, "wave"


def sm100_short_q_split_reason(caps: Capabilities, facts) -> Optional[str]:
    """What sets nonpaged_thd_split_choice inside _sm100_short_q_thd_split (_sm100_short_q_split's reason); None outside it."""
    return _sm100_short_q_split(facts)[1] if _sm100_short_q_thd_split(caps, facts) else None


def sm100_q1_short_kv_split(caps: Capabilities, facts) -> bool:
    """Whether nonpaged_thd_split_choice splits this launch through the one-row short-cache halving (_sm100_q1_short_kv_split)."""
    return sm100_short_q_split_reason(caps, facts) == "short_kv"


def _sm100_q1_short_kv_split(facts, kv_tiles: int) -> bool:
    """A one-row GQA launch whose cache is too short for the overfull halving still halves it on the packed single-Q split: the unsplit
    multi-Q tile fills a few of its 128 rows per KV head, and at D64 reads K / V once per query head when the group does not divide
    128. D64 power-of-two groups and MHA keep the unsplit tile, which keeps up with the split on caches under eight KV tiles."""
    group = facts.h_q // facts.h_kv
    return tuple(facts.device_cc or ()) == (10, 0) and facts.s_q == 1 and kv_tiles >= 2 and group > 1 and (facts.d_qk == 128 or 128 % group != 0)


def _sm100_short_q_gqa_split(facts, kv_tiles: int) -> bool:
    """The same GQA families at any 1-7 row count halve a cache of eight to fifteen KV tiles on the packed single-Q split; on cc 10.0
    a D64 group that does not divide 128 halves any cache of two or more tiles. D64 power-of-two groups and MHA keep the unsplit tile
    there, and so do shorter D128 caches, where the split's partials and combine cost about what the shorter loop saves."""
    group = facts.h_q // facts.h_kv
    if group <= 1 or not (facts.d_qk == 128 or 128 % group != 0):
        return False
    return kv_tiles >= 8 or (tuple(facts.device_cc or ()) == (10, 0) and facts.d_qk == 64 and kv_tiles >= 2)


def _sm100_short_q_thd_split(caps: Capabilities, facts) -> bool:
    """Native nonpaged half THD at 1-7 query rows on cc 10.0 / 10.3, d64 or d128, MHA or an integral group up to 16, any batch: the
    split single-Q plan leads the unsplit multi-Q tile here, and nonpaged_thd_split_choice's budget picks its split. Declared
    envelopes take the runtime split instead (device_split_domain)."""
    group = facts.h_q // facts.h_kv if facts.h_kv and facts.h_q % facts.h_kv == 0 else 0
    d64 = (facts.d_qk, facts.d_v) == (64, 64)
    return (
        _sm100_f16(caps, facts)
        and tuple(facts.device_cc or ()) in SM100_THD_SHORT_Q_CCS
        and bool(facts.device_sm_count)
        and facts.thd
        and not facts.has_paged_kv
        and not facts.shape_overrides
        and (d64 or (facts.d_qk, facts.d_v) == (128, 128))
        and 1 <= facts.s_q <= SM100_THD_SHORT_Q_SPLIT_MAX_S_Q
        and 1 <= group <= 16
        and (not facts.causal or facts.bottom_right)
        and not facts.right_band_widening
        and facts.window_left is None
        and not facts.has_sink
        and thd_split_domain(caps, facts)
        and getattr(cudnn._pybind_module._SdpaThdBinder, "supports_nonpaged_d64_packed_split" if d64 else "supports_nonpaged_d128_packed_split", False)
    )


def _sm90_d128_knob_sets(spec: EngineSpec, facts) -> List[SdpaFwdKnobs]:
    """Dense D192/V128 with score_max uses 128 x 64 only when there is a full wave of query tiles.
    The SM90 row's 128 x 128 set: the dedicated D128 template (#378). Its tile names the template, and mismatch()
    admits it only on an exact (128, 128) graph the template serves (engines._sm90_d128_tile_mismatch), so the set
    exists there alone and leads the D512 body's 64 x 64 sets (:func:`_knob_sets`). One CTA, unsplit, unpacked, in the
    order the template's route proposes (_sched_points with ``d128``): its other orders measured slower on causal
    graphs on H100 SXM, so the remaining slots go to the D512 body's sets, split and packed runners among them. Empty on
    every other row and graph, and below config_sm90.D128_LEAD_MIN_SQ query rows, where the D512 body's 64-row and
    packed decode tiles keep the row's order (the template stays reachable by pinning its tile). At exact (256, 256) the
    set is the multi-Q body's 128 x 64 tile, and only inside config_sm90.multi_q_d256_lead, where placement leads."""
    from cudnn.sdpa.fwd.config_sm90 import D128_LEAD_MIN_SQ, D192_128_FLAVOR, D256_FLAVOR, FLAVOR_TILES, multi_q_d256_lead

    caps = spec.capabilities
    shape = (facts.d_qk, facts.d_v)
    if shape == D256_FLAVOR and not multi_q_d256_lead(facts):
        return []
    tile_m, tile_n = FLAVOR_TILES[shape if shape in (D192_128_FLAVOR, D256_FLAVOR) else (128, 128)]
    if facts.has_score_max and not facts.thd:
        if shape != D192_128_FLAVOR or facts.b * facts.h_q * _ceil_div(facts.s_q, tile_m) < (facts.device_sm_count or _SM90_MEASURED_SMS):
            return []
        from .config_sm90 import MULTI_Q_MAX_GEOMETRY

        tile_n = MULTI_Q_MAX_GEOMETRY[shape][0]
    lead = SdpaFwdKnobs(tile_m=tile_m, tile_n=tile_n, cga=1, pack_gqa=False, split_kv=1)
    if caps.sm_lo != 90 or 128 not in effective_tile_ms(caps, facts, lead) or mismatch(caps, facts, lead) is not None:
        return []
    # THD runs on the 128 tile when pinned (config_sm90.D128_PINNED_ONLY); no timing yet places it ahead of the D512 body.
    if facts.s_q < D128_LEAD_MIN_SQ or facts.thd:
        return []
    # D256 runs one tile per CTA on causal plans (no walk), in the order the generic oracle proposes.
    scheds = _sched_points(caps, facts, d128=shape != D256_FLAVOR)
    first, _ = _auto_sched_cga(spec, facts, split_kv=1, sched_policy=scheds[0], pack_gqa=False)
    unsplit = replace(lead, sched_policy=first)
    split = _sm90_d192_128_split(caps, facts, tile_m, tile_n) if shape == D192_128_FLAVOR and not facts.has_score_max else 1
    if split == 1:
        return [unsplit]
    sched, _ = _auto_sched_cga(spec, facts, split_kv=split, sched_policy=scheds[0], pack_gqa=False)
    return [replace(lead, sched_policy=sched, split_kv=split), unsplit]


def _sm90_fp8_knob_sets(spec: EngineSpec, facts) -> List[SdpaFwdKnobs]:
    """The SM90 per-tensor FP8 row's lead set: the contract's default KV tile and scheduling policy (the fastest
    measured on H100 SXM; FP8 has no persistent walk). Empty on every other row."""
    from .kernels.sm90.d128_f16_multi_q import contract_fp8

    caps = spec.capabilities
    if caps.implementation != contract_fp8.NAME or not contract_fp8.in_domain(facts):
        return []
    tile_n = contract_fp8.default_kv_tile(facts)
    sched = contract_fp8.default_sched(facts)
    lead = SdpaFwdKnobs(tile_m=128, tile_n=tile_n, cga=1, pack_gqa=False, split_kv=1, sched_policy=sched)
    return [lead] if mismatch(caps, facts, lead) is None else []


def _sm90_d192_128_split(caps: Capabilities, facts, tile_m: int, tile_n: int) -> int:
    """The D192/V128 template's KV split: the shared wave model under the SM90 split constants. It splits a launch at or below
    half a wave of CTAs; a full-wave launch measured slower at every split."""
    sm_count = facts.device_sm_count or 0
    walk = min(facts.s_kv, facts.s_q) if facts.causal and not facts.bottom_right else facts.s_kv
    q_tiles = -(-facts.s_q // tile_m)
    if sm_count <= 0 or 2 * q_tiles * facts.h_q * facts.b > sm_count:
        return 1
    kv_tiles = -(-walk // tile_n)
    split = choose_split_kv(
        q_tiles=q_tiles,
        heads_q=facts.h_q,
        batch=facts.b,
        kv_tiles=kv_tiles,
        sm_count=sm_count,
        combine_rows=facts.s_q * facts.h_q * facts.b,
        candidates=split_kv_candidates(sm_count=sm_count, kv_tiles=kv_tiles),
        cta_cost=_SM90_SPLIT_KV_CTA_COST,
        combine_cost=_SM90_SPLIT_KV_COMBINE_COST,
        combine_floor=_SM90_SPLIT_KV_COMBINE_FLOOR,
    )
    while split > 1 and facts.b * facts.h_q * facts.s_q * split * facts.d_v >= _SM90_SPLIT_PARTIAL_ELEMENTS_LIMIT:
        split //= 2
    return split


def _knob_sets(spec: EngineSpec, facts, device_split: Optional[bool] = None) -> List[SdpaFwdKnobs]:
    """The cell's ordered COMPLETE knob assignments.

    The baseline takes the best value on every axis; runners-up deviate on ONE
    geometry at a time (tiles, sched, pack_gqa, split), recomputing split for
    SM100 f16 geometry runners, capped at ``_MAX_SETS_PER_ENGINE``. Two
    axes carry a structural coupling: a packed set rides the largest tile
    that admits the ratio (a decode-shaped SM120 half graph: its decode tile),
    and a split set rides the plain scheduler. Axis
    interactions the kernels cannot serve are the generators'/mismatch's job
    — nothing here multiplies domains together.

    ``device_split`` overrides :func:`device_split_domain` on ``facts``: a policy row's facts drop the K/V side scales, so
    the caller decides on the real graph's facts.
    """
    caps = spec.capabilities
    tiles = _tile_points(spec, facts)
    generic_scheds = _sched_points(caps, facts)
    unpacked_pack = False if True in caps.pack_gqas else _sole(caps.pack_gqas)
    # A split set rides the plain scheduler: the SM120 config bars a split under
    # the LPT remaps, and in the underfilled regime a split targets, LPT
    # balancing is moot — the split itself levels the grid. The coupling is
    # structural, so it binds whichever leg leads; it cannot live only on the
    # runner-up loop or a leading split would inherit the derived LPT policy.
    plain_sched = SCHED_NATURAL if SCHED_NATURAL in caps.sched_policies else generic_scheds[0]

    unsplit_sched, _ = _auto_sched_cga(spec, facts, split_kv=1, sched_policy=generic_scheds[0])
    scheds = [unsplit_sched] + [policy for policy in generic_scheds if policy != unsplit_sched]

    def _pack_choice(cga: Optional[int], split_value: Optional[int] = None):
        # A packed set rides the largest fitting tile that admits the ratio (a
        # decode-shaped SM120 half graph: the rule's decode tile), on
        # the rule's KV tile where it can. The
        # decision uses this leg's actual CGA span; D192 CGA1 and CGA2 cover a
        # different number of Q rows.  The leg's split is part of the question on
        # a GATED d256 graph: it packs on the decode tile's split only (the gate
        # rides that split's combine), never on the unsplit fused-gate kernel.
        order = sorted(tiles, key=lambda mn: (-(mn[0] or 0), mn[1] != tiles[0][1]))
        if sm120_decode_tile(caps, tiles[0][0]):
            # A decode-shaped SM120 half graph packs on the rule's decode tile (the smallest that holds a KV head's
            # packed rows) first; the prefill tiles follow, largest first.
            order = [tiles[0]] + [mn for mn in order if mn != tiles[0]]
        pack_tile = next(
            ((m, n) for m, n in order if True in _pack_gqa_points(caps, facts, m or 128, cga, split_value)),
            None,
        )
        packed_first = pack_tile is not None and _pack_gqa_points(caps, facts, pack_tile[0] or 128, cga, split_value)[0]
        return (pack_tile if packed_first else tiles[0]), packed_first, pack_tile

    def _leg(split_value: int) -> SdpaFwdKnobs:
        seed_sched = plain_sched if split_value > 1 else scheds[0]
        sched_policy, cga = _auto_sched_cga(spec, facts, split_kv=split_value, sched_policy=seed_sched)
        base_tile, packed_first, _ = _pack_choice(cga, split_value)
        pack_gqa = True if packed_first else unpacked_pack
        if pack_gqa is not True:
            # The width above was judged on the packed leg's rows (the graph-
            # level question); a leg that runs unpacked is re-judged on one
            # head's S_q rows -- the d128 decode-tile fit belongs to the
            # candidate, not the graph.  _pack_choice does not move under the
            # new width: it depends on cga only through _pack_gqa_wins, which
            # is settled the same way at either width for any S_q this can
            # change (an eligible group that does not win has S_q >= 512).
            sched_policy, cga = _auto_sched_cga(spec, facts, split_kv=split_value, sched_policy=seed_sched, pack_gqa=False)
        return SdpaFwdKnobs(
            sched_policy=sched_policy,
            tile_m=base_tile[0],
            tile_n=_resident_arm_tile_n(spec, facts, base_tile[1]),
            cga=cga,
            pack_gqa=pack_gqa,
            split_kv=split_value,
        )

    unsplit_leg = _leg(1)
    split_leg = _leg(2)
    split_pack_g = _pack_gqa_group(caps, facts, split_leg.tile_m, split_leg.pack_gqa, split_kv=2)
    splits = _split_points(
        caps,
        facts,
        split_leg.tile_m,
        split_leg.tile_n,
        split_leg.cga,
        pack_g=split_pack_g,
        unsplit_knobs=unsplit_leg,
    )
    swap_priced = (
        _fp8_paged_d64_swap_ab(caps, facts, split_pack_g, split_leg.cga)
        or _sm100_fp8_swap_ab_split(caps, facts, split_leg.cga, split_pack_g)
        or _sm107_fp8_swap_ab_unit(caps, facts, split_leg.cga, split_pack_g)
    )

    def _resplit(knobs: SdpaFwdKnobs) -> SdpaFwdKnobs:
        # A runner's changed packing/tile/CGA is a different launch, not just
        # a label on the baseline's split. Keep other architecture policies
        # unchanged until they have their own geometry validation.  On SM120 a
        # runner's packing or Q tile sets its unit count (unpacked: G x the
        # packed launch's; G = 6 at S_q = 31: two 128-row packed tiles, four of
        # 64), so every runner takes the split of its own launch. So does a runner whose baseline split was priced on
        # an FP8 swap-AB tile (paged D64, or a D128 unit): an unpacked runner there resolves to multi-Q.
        if not _sm100_f16(caps, facts) and caps.sm_lo != 120 and not swap_priced:
            return knobs

        def leg(split):
            policy, auto_cga = _auto_sched_cga(spec, facts, split_kv=split, sched_policy=plain_sched if split > 1 else scheds[0], pack_gqa=knobs.pack_gqa)
            cga = knobs.cga if knobs.cga in effective_cgas(caps, facts, split) else auto_cga
            return replace(knobs, sched_policy=policy, cga=cga, split_kv=split)

        unsplit, split = leg(1), leg(2)
        points = _split_points(
            caps,
            facts,
            split.tile_m,
            split.tile_n,
            split.cga,
            pack_g=_pack_gqa_group(caps, facts, split.tile_m, split.pack_gqa),
            unsplit_knobs=unsplit,
        )
        return leg(points[0])

    base = _leg(splits[0])
    out = [base]
    for tile_m, tile_n in tiles[1:]:
        # A packed baseline's tile runners keep the packing, so tiles the
        # ratio cannot ride are skipped — emitted, they would only spend
        # set-cap slots for mismatch to drop.
        if base.pack_gqa is True and True not in _pack_gqa_points(caps, facts, tile_m or 128, base.cga, base.split_kv):
            continue
        out.append(_resplit(replace(base, tile_m=tile_m, tile_n=tile_n)))
    # No CGA-width runner here: the width follows each leg's own rows (_auto_sched_cga); the dense d128 other-width
    # runner is added below.
    # Scheduler runners ride an UNSPLIT leg: a split set is pinned to the plain
    # scheduler above, so an LPT runner is only a candidate without one.
    sched_host = unsplit_leg
    for policy in scheds[1:]:
        out.append(replace(sched_host, sched_policy=policy))
    # The opposite pack_gqa leg, riding its own tile (packed: the largest
    # admitting tile; unpacked: the tile rule's best) and its own CGA width:
    # on the d128 f16 SM100 flavor a packed leg that overflows one 128-row
    # tile (S_q * G > 128 >= S_q) keeps the prefill tile while its unpacked
    # runner-up fits the decode tile.  The other flavors' width rules do not
    # read the packing, so this returns base.cga there.
    _, _, pack_tile = _pack_choice(base.cga, base.split_kv)
    if pack_tile is not None:
        if base.pack_gqa is True:
            _, unpacked_cga = _auto_sched_cga(spec, facts, split_kv=base.split_kv, sched_policy=base.sched_policy, pack_gqa=False)
            out.append(_resplit(replace(base, pack_gqa=unpacked_pack, tile_m=tiles[0][0], tile_n=tiles[0][1], cga=unpacked_cga)))
        else:
            _, packed_cga = _auto_sched_cga(spec, facts, split_kv=base.split_kv, sched_policy=base.sched_policy, pack_gqa=True)
            out.append(_resplit(replace(base, pack_gqa=True, tile_m=pack_tile[0], tile_n=pack_tile[1], cga=packed_cga)))
    for split in splits[1:]:
        out.append(_leg(split))
    if _d128_dense_two_widths(caps, facts) and not _d128_decode_tile_fits(caps, facts, base.pack_gqa):
        # Past one decode tile both widths serve a dense d128 graph; the wave rule picks the lead.
        out.insert(1, _resplit(replace(base, cga=3 - base.cga)))
    # A set on the SM120 decode tile rides that tile's own scheduler domain whatever the graph's preferred remap (the
    # causal LPT_L2 of the prefill tiles), or mismatch() would drop it.
    out = [
        replace(knobs, sched_policy=_sole(effective_sched_policies(caps, facts, knobs))) if sm120_decode_tile(caps, knobs.tile_m) else knobs for knobs in out
    ]
    seen, unique = set(), []
    for knobs in out:
        if knobs not in seen:
            seen.add(knobs)
            unique.append(knobs)
    if unsplit_leg.cga == 1 and sm100_nonpaged_d128_thd_single_cta_leg(caps, facts, cga=2, split_kv=1) and 2 in effective_cgas(caps, facts, 1):
        # The pair tile stays a runner on the SM100 nonpaged D128 half THD graphs the single-CTA body leads.
        unique.append(replace(unsplit_leg, cga=2))
    splits, packed = paged_thd_split_choice(caps, facts)
    if splits > 1:
        unique.insert(
            0,
            replace(
                base,
                cga=_sole(effective_cgas(caps, facts, splits)),
                pack_gqa=packed,
                split_kv=splits,
                sched_policy=SCHED_NATURAL if caps.sm_lo == 107 or (facts.d_qk, facts.d_v) in SM100_PAGED_PACKED_SPLIT_CGA else SCHED_LPT,
            ),
        )
        first_splits, first_packed = paged_thd_split_choice(caps, facts, first_wave=True) if caps.sm_lo == 107 else (1, False)
        if first_splits > 1 and (first_splits, first_packed) != (splits, packed):
            unique.insert(
                1,
                replace(base, cga=_sole(effective_cgas(caps, facts, first_splits)), pack_gqa=first_packed, split_kv=first_splits, sched_policy=SCHED_NATURAL),
            )
    nonpaged_splits, nonpaged_packed = nonpaged_thd_split_choice(caps, facts)
    if nonpaged_splits > 1:
        unique.insert(
            0, replace(base, cga=1, pack_gqa=nonpaged_packed, split_kv=nonpaged_splits, sched_policy=SCHED_NATURAL if caps.sm_lo == 107 else SCHED_LPT)
        )
    if device_split_domain(caps, facts) if device_split is None else device_split:
        # The split count is not a placement axis here: the kernel picks it per launch from the live lengths.
        unique = list(dict.fromkeys(replace(knobs, split_kv=2, split_kv_runtime=True) if (knobs.split_kv or 1) > 1 else knobs for knobs in unique))
        if unbounded_override_split(facts):
            # The declaration says nothing about the live shape, and the plan runs its count-1 launches on its unsplit
            # sibling (the next set), so the device split leads.
            unique = list(dict.fromkeys([replace(unique[0], cga=1, split_kv=2, split_kv_runtime=True), *unique]))
    if caps.sm_lo == 90 and facts.has_bias:
        # The SM90 bias leg is unsplit and unpacked (mismatch's SM90 bias block): drop the split and packed sets it would
        # refuse and keep one unsplit, unpacked set, or a graph whose every set splits or packs (short-Q GQA over a long
        # KV) is left with no candidate in this mode.
        sched_policy, cga = _auto_sched_cga(spec, facts, split_kv=1, sched_policy=scheds[0], pack_gqa=False)
        plain = SdpaFwdKnobs(
            sched_policy=sched_policy, tile_m=tiles[0][0], tile_n=_resident_arm_tile_n(spec, facts, tiles[0][1]), cga=cga, pack_gqa=False, split_kv=1
        )
        unique = [knobs for knobs in unique if (knobs.split_kv or 1) == 1 and knobs.pack_gqa is not True]
        if plain not in unique:
            unique.append(plain)
    # SM90 at exact (128, 128): the dedicated D128 template's 128 x 128 set first, where it serves the graph, then the
    # D512 body's 64 x 64 sets above.
    if _sm120_paged_dense_q_prefill_split(caps, facts):
        # The prefill-tile split runs behind the unsplit lead. Where placement timed it leading, the lead itself splits at the count
        # chosen for its query tile and packing (its KV tile and CGA unchanged: the plan that was timed).
        from cudnn.sdpa.placement_table import sm120_dense_q_split_leads

        prefill_split = [k for k in unique if (k.split_kv or 1) > 1 and not sm120_decode_tile(caps, k.tile_m)]
        rest = [k for k in unique if k not in prefill_split]
        own = next((k for k in prefill_split if rest and (k.tile_m, bool(k.pack_gqa)) == (rest[0].tile_m, bool(rest[0].pack_gqa))), None)
        split_lead = []
        if own is not None:
            split_lead = [replace(rest[0], split_kv=own.split_kv, sched_policy=own.sched_policy)]
            split_lead = split_lead if sm120_dense_q_split_leads(facts, spec, split_lead[0]) else []
        body = _sm120_paged_body_split(facts, prefill_split)
        split_lead = [body] if body is not None else split_lead
        unique = split_lead + rest[:1] + [k for k in prefill_split if k not in split_lead] + rest[1:]
    lead = _sm90_fp8_knob_sets(spec, facts) or _sm90_d128_knob_sets(spec, facts)
    return (lead + [knobs for knobs in unique if knobs not in lead])[:_MAX_SETS_PER_ENGINE]


def _fallback_knobs(spec: EngineSpec, facts) -> SdpaFwdKnobs:
    """The config expected to build where the tuned choice may not.

    Today this is the smallest tile the row admits with the plain scheduler
    and no split — the config that asks least of the device, which is the one
    thing a fallback must be.
    """
    caps = spec.capabilities
    sched_policy = SCHED_NATURAL if SCHED_NATURAL in caps.sched_policies else _sole(caps.sched_policies)
    pack_gqa = False if False in caps.pack_gqas else _sole(caps.pack_gqas)
    # An unpacked fallback is judged on one head's rows (the d128 decode tile
    # is also the least-demanding width: one CTA, no cluster); a row that only
    # packs leaves the graph-level question to the rule.
    sched_policy, cga = _auto_sched_cga(spec, facts, split_kv=1, sched_policy=sched_policy, pack_gqa=False if pack_gqa is False else None)
    tile_m, tile_n = min(caps.tile_ms, default=None), min(caps.tile_ns, default=None)
    if caps.sm_lo == 120:
        # The SM120 templates take only their kernel table's (tile_m, tile_n) pairs; the smallest prefill pair builds
        # for every graph the row admits (the decode tile is dense-only and sized to fill the SM).
        tile_m, tile_n = min((m, n) for m, n in tile_domain(facts.d_qk, facts.d_v, facts.is_fp8 or facts.is_mxfp8) if not _sm120_is_decode_tile(m))
    from .kernels.sm90.d128_f16_multi_q import contract_fp8

    if caps.implementation == contract_fp8.NAME and contract_fp8.in_domain(facts):
        # The SM90 FP8 row's tiles depend on the head pair and the O dtype; the row-wide minimum is not always one of them.
        tile_n = min(contract_fp8.kv_tiles(facts))
    return SdpaFwdKnobs(
        sched_policy=sched_policy,
        tile_m=tile_m,
        tile_n=_resident_arm_tile_n(spec, facts, tile_n),
        cga=cga,
        pack_gqa=pack_gqa,
        split_kv=1,  # the fallback never splits: least-demanding means one kernel, no partial workspace
    )


def select_sm100_d256_geometry_for_shape(
    s_q, pack_g, *, batch=None, h_q=None, s_kv=None, windowed=False, thd=False, prefolded=False, gated=False, kv_masked=False
):
    """The sole SM100 half D256 implementation/Q-tile performance choice.

    Both the graph candidate generator and standalone auto use this result.
    A selected engine instead receives a fixed geometry and never calls this
    selector during build or execution.
    """
    from .config_sm100 import decode_d256_q_tile, d256_wide_decode_launch
    from .kernels.sm100.d256_f16_contract import D256Geometry, LOOKAHEAD, SWAP_AB

    # A per-key kv_mask rides the lookahead body's masked softmax at any Q row count.
    if not (thd or prefolded or gated or kv_masked):
        wide = batch is not None and h_q is not None and s_kv is not None and d256_wide_decode_launch(batch, h_q // pack_g, s_kv, windowed)
        q_tile = decode_d256_q_tile(s_q, pack_g, wide_launch=wide)
        if q_tile:
            return D256Geometry(SWAP_AB, q_tile)
    return D256Geometry(LOOKAHEAD, 128)


def select_sm100_d256_geometry(facts, pack_gqa=False, *, pack_g=None):
    return select_sm100_d256_geometry_for_shape(
        facts.s_q,
        (facts.h_q // facts.h_kv if pack_gqa else 1) if pack_g is None else pack_g,
        batch=facts.b,
        h_q=facts.h_q,
        s_kv=facts.s_kv,
        windowed=facts.window_left is not None,
        thd=facts.thd,
        prefolded=facts.attn_scale_prefolded,
        gated=facts.has_epilogue_gate,
        kv_masked=facts.has_kv_mask or facts.has_bias,
    )


def select_sm100_d512_geometry_for_shape(d_qk, *, paged=False, split_kv=1, pack_g=1, prefer_two_by_two=True):
    """Central wide-half body choice; explicit implementation replay never calls it."""
    from .kernels.sm100.d512_f16_contract import D512Geometry, ROLE_SPLIT, TWO_BY_TWO

    two_by_two = d_qk == 576 or (prefer_two_by_two and split_kv == 1 and not paged and 64 % max(1, pack_g) == 0)
    return D512Geometry(TWO_BY_TWO if two_by_two else ROLE_SPLIT, d_qk)


def sm100_d512_swap_ab_geometry(facts, pack_gqa):
    """The swap-AB decode geometry of a D512 half graph its envelope serves, else None. It leads the role-split body there at
    every measured launch once the decode-tile split model sizes its split."""
    from .kernels.sm100.d256_f16_contract import D256Geometry, SWAP_AB
    from .kernels.sm100.d256_f16_swap_ab.contract import d512_decline, d512_live_columns

    group = facts.h_q // facts.h_kv if pack_gqa and facts.h_kv else 1
    if facts.thd or facts.has_epilogue_gate or facts.attn_scale_prefolded or d512_decline(facts, group) is not None:
        return None
    return D256Geometry(SWAP_AB, 16, head_dim=512, live_columns=d512_live_columns(facts.s_q, group))


def select_sm100_d512_geometry(facts, knobs):
    from .kernels.sm100.half_flavor_contract import padded_shape

    swap = sm100_d512_swap_ab_geometry(facts, knobs.pack_gqa)
    if swap is not None:
        return swap
    return select_sm100_d512_geometry_for_shape(
        padded_shape(facts)[0],
        paged=facts.has_paged_kv,
        split_kv=knobs.split_kv or 1,
        pack_g=facts.h_q // facts.h_kv if knobs.pack_gqa else 1,
    )


def _sm100_fp8_swap_ab_semantics(facts) -> bool:
    """The graph semantics the FP8 swap-AB decode body serves at D64, D128 and D256."""
    return (
        facts.o_block_scale == 0
        and facts.dtype_o in (cudnn.data_type.FP8_E4M3, cudnn.data_type.FP8_E5M2, cudnn.data_type.HALF, cudnn.data_type.BFLOAT16)
        and facts.softmax_precision in (None, cudnn.data_type.FLOAT)
        and not facts.attn_scale_prefolded
        and not (facts.has_epilogue_gate or facts.has_bias or facts.has_kv_mask or facts.has_score_max or facts.has_score_sum_exp)
    )


def _sm100_fp8_d128_swap_ab_route(facts, shape, cga: int, rows: int) -> bool:
    """The automatic cc 10.0 / 10.3 paged D128 swap-AB decode route: the packed query rows fit a unit of the tile (:func:`d128_tile`)
    on a CGA1 candidate; past eight rows only without a window."""
    from .kernels.sm100.d128_fp8_swap_ab.contract import PAGED_D128_CCS, d128_tile

    return (
        facts.device_cc in PAGED_D128_CCS
        and shape == (128, 128)
        and cga == 1
        and facts.has_paged_kv
        and not facts.thd
        and 0 < facts.s_q <= rows
        and rows % facts.s_q == 0
        and d128_tile(rows, rows // facts.s_q, facts.device_cc) is not None
        # past eight rows the route serves full caches only; a windowed graph keeps its unpacked or dual-KV plan
        and (rows <= 8 or facts.window_left is None)
        and facts.b <= 65535
        and _sm100_fp8_swap_ab_semantics(facts)
    )


def select_sm100_small_fp8_geometry(facts, knobs):
    """Resolve the existing small-head FP8 policy before compiling an engine.

    The explicit swap-AB request and automatic SM100 paged D128 route precede
    the dual-KV policy, matching the legacy adapter's final parameter override.
    This selector is not used when replaying a fixed implementation record.
    """
    from .config_sm100 import supports_d64_fp8_swap_ab, supports_dense_fp8_swap_ab
    from .kernels.sm100.d128_fp8_multi_q.contract import Geometry as MultiQ
    from .kernels.sm100.d128_fp8_dual_kv.contract import Geometry as DualKV
    from .kernels.sm100.d128_fp8_swap_ab.contract import d64_paged_max_rows
    from .kernels.sm100.small_fp8_contract import in_domain
    from .kernels.sm100.fp8_flavor_contract import padded_shape

    shape = padded_shape(facts)
    if not in_domain(facts):
        raise ValueError("small-head FP8 selection requires SM100/SM103 per-tensor inputs covered by D64 or D128")
    cga = knobs.cga if knobs.cga is not None else 1 if shape[0] == 64 else 2
    group = facts.h_q // facts.h_kv if knobs.pack_gqa else 1
    rows = facts.s_q * group
    decode_semantics = _sm100_fp8_swap_ab_semantics(facts)
    geometry = dict(
        device_cc=facts.device_cc,
        paged=facts.has_paged_kv,
        thd=facts.thd,
        batch_size=facts.b,
        s_q=facts.s_q,
        h_q=facts.h_q,
        h_kv=facts.h_kv,
        pack_gqa=knobs.pack_gqa,
        cga=knobs.cga,
    )
    explicit_decode = knobs.swap_ab == 1 and (supports_d64_fp8_swap_ab(shape, **geometry) or supports_dense_fp8_swap_ab(shape, **geometry, tile_n=knobs.tile_n))
    automatic_decode = (
        # SWAP_AB=0 asks for the 128-row bodies: the automatic D128 route honors it.
        ((knobs.swap_ab == 1 or (knobs.swap_ab is None and rows <= SM100_FP8_SWAP_AB_MAX_ROWS)) and _sm100_fp8_d128_swap_ab_route(facts, shape, cga, rows))
        or (
            facts.device_cc == (10, 0)
            and shape == (64, 64)
            and knobs.swap_ab is None
            and knobs.sched_policy in (None, SCHED_NATURAL)
            and supports_dense_fp8_swap_ab(shape, **geometry, tile_n=knobs.tile_n)
        )
        or (
            # Paged D64 decode with every live row in one swap-AB unit (d64_paged_max_rows): the 128-row multi-Q tile would
            # carry at most 32 live rows. Any scheduler request resolves to swap-AB's own (canonical_knobs). Only the domain the
            # D64 entries of FP8_SWAP_AB_SPLIT_COSTS price: logical D64, and the candidate's rows are the packed S_q x G (an
            # unpacked GQA candidate would be priced as packed).
            (facts.d_qk, facts.d_v) == (64, 64)
            and knobs.swap_ab is None
            and 0 < rows == facts.s_q * (facts.h_q // facts.h_kv) <= d64_paged_max_rows(facts.device_cc, group)
            and supports_d64_fp8_swap_ab(shape, **geometry)
        )
    )
    if decode_semantics and (explicit_decode or automatic_decode):
        from .kernels.sm100.d128_fp8_swap_ab.contract import geometry

        return geometry(facts, knobs)
    if fp8_dual_kv_stream_routed() and shape == (128, 128) and knobs.cga == 1 and not facts.thd and rows <= FP8_DUAL_KV_STREAM_MAX_ROWS:
        return DualKV()
    return MultiQ(d_flavor=shape[0], cga=cga)


def select_sm107_small_fp8_geometry(facts, knobs):
    """Resolve the Rubin native / swap-AB choice before fixed lowering: swap-AB where every live row fits an eight-column unit
    (supports_dense_fp8_swap_ab, a NATURAL set), past eight packed rows of a paged D128 graph a unit of the
    shared tile (d128_tile, any set's scheduler, as on SM100), and a paged D64 graph whose packed rows fit one unit
    (d64_paged_max_rows, as on SM100)."""
    from .kernels.sm107.d128_fp8_multi_q.contract import Geometry as MultiQ
    from .kernels.sm107.d128_fp8_swap_ab.contract import geometry as swap_geometry, mismatch as swap_mismatch
    from .kernels.sm100.d128_fp8_swap_ab.contract import d128_tile, d64_paged_max_rows
    from .kernels.sm107.fp8_flavor_contract import padded_shape
    from .config_sm100 import supports_d64_fp8_swap_ab, supports_dense_fp8_swap_ab

    shape = padded_shape(facts)
    # The decode tile schedules only NATURAL, so up to eight rows a non-NATURAL scheduler keeps multi-Q; past them the route takes
    # any scheduler's set, as on SM100 (swap-AB canonicalizes it).
    eligible = knobs.swap_ab is None and swap_mismatch(facts, None) is None
    automatic = eligible and knobs.sched_policy in (None, SCHED_NATURAL)
    # swap-AB is one CTA; on a paged auto pick the policy's CGA (2 at D128) describes the multi-Q fallback
    one_cta = knobs.cga is None or (facts.has_paged_kv and knobs.swap_ab is None) or knobs.cga == 1
    group = facts.h_q // facts.h_kv if knobs.pack_gqa and facts.h_kv else 1
    rows = facts.s_q * group
    paged_wide = (
        facts.has_paged_kv
        and shape == (128, 128)
        and not facts.thd
        and (knobs.pack_gqa or facts.h_q == facts.h_kv)
        and rows > 8
        and d128_tile(rows, group, facts.device_cc) is not None
    )
    dense_unit = supports_dense_fp8_swap_ab(
        shape,
        device_cc=facts.device_cc,
        paged=facts.has_paged_kv,
        thd=facts.thd,
        batch_size=facts.b,
        s_q=facts.s_q,
        h_q=facts.h_q,
        h_kv=facts.h_kv,
        pack_gqa=knobs.pack_gqa,
        cga=1 if one_cta else knobs.cga,
        tile_n=knobs.tile_n,
    )
    wide_unit = one_cta and knobs.tile_n in (None, 128) and paged_wide
    d64_geometry = dict(
        device_cc=facts.device_cc,
        paged=facts.has_paged_kv,
        thd=facts.thd,
        batch_size=facts.b,
        s_q=facts.s_q,
        h_q=facts.h_q,
        h_kv=facts.h_kv,
        pack_gqa=knobs.pack_gqa,
        cga=1 if one_cta else knobs.cga,
    )
    # Paged D64 decode with every live row in one unit (d64_paged_max_rows), as select_sm100_small_fp8_geometry routes it.
    d64_unit = (
        (facts.d_qk, facts.d_v) == (64, 64)
        and 0 < rows == facts.s_q * (facts.h_q // facts.h_kv) <= d64_paged_max_rows(facts.device_cc, group)
        and supports_d64_fp8_swap_ab(shape, **d64_geometry)
    )
    if ((knobs.swap_ab == 1 or automatic) and dense_unit) or ((knobs.swap_ab == 1 or eligible) and (wide_unit or d64_unit)):
        return swap_geometry(facts, knobs)
    return MultiQ(d_flavor=shape[0], cga=(1 if shape[0] == 64 else 2) if knobs.cga is None else knobs.cga)


def fp8_d256_swap_ab_route(facts, knobs) -> bool:
    """Whether a per-tensor FP8 D256 candidate runs the swap-AB tile's D256 flavor (``contract.d256_tile``) instead of the
    D256 single-Q body: paged K/V, a CGA1 candidate that packs the whole group (or is MHA), every packed row in one unit, the
    tile's graph semantics, and past eight rows a full cache. A knob set with SWAP_AB=0 keeps the single-Q body (a graph plan
    record names its body by engine id instead). Both lines' selectors and the split model read it."""
    from .kernels.sm100.d128_fp8_swap_ab.contract import d256_tile
    from .kernels.sm100.fp8_flavor_contract import padded_shape

    if not (facts.has_paged_kv and not facts.thd and facts.h_kv > 0 and padded_shape(facts) == (256, 256)):
        return False
    if knobs.cga not in (None, 1) or knobs.swap_ab == 0 or not (knobs.pack_gqa or facts.h_q == facts.h_kv):
        return False
    group = facts.h_q // facts.h_kv
    rows = facts.s_q * group
    return (
        d256_tile(rows, group, facts.device_cc) is not None
        and (rows <= 8 or facts.window_left is None)
        and facts.b <= 65535
        and _sm100_fp8_swap_ab_semantics(facts)
    )


def select_sm100_d256_fp8_geometry(facts, knobs):
    """The cc 10.0 / 10.3 per-tensor FP8 D256 body: the swap-AB tile where :func:`fp8_d256_swap_ab_route` takes the candidate,
    else the D256 single-Q body."""
    from .kernels.sm100.d256_fp8_single_q.contract import Geometry as SingleQ

    if fp8_d256_swap_ab_route(facts, knobs):
        from .kernels.sm100.d128_fp8_swap_ab.contract import geometry

        return geometry(facts, knobs)
    return SingleQ()


def select_sm107_d256_fp8_geometry(facts, knobs):
    """The cc 10.7 per-tensor FP8 D256 body: the shared swap-AB tile where :func:`fp8_d256_swap_ab_route` takes the candidate,
    else the D256 single-Q body."""
    from .kernels.sm107.d256_fp8_single_q.contract import Geometry as SingleQ

    if fp8_d256_swap_ab_route(facts, knobs):
        from .kernels.sm107.d128_fp8_swap_ab.contract import geometry

        return geometry(facts, knobs)
    return SingleQ()


def resolve_sm100_half_multi_q_geometry(facts, knobs, *, d_flavor):
    """Resolve local defaults of a fixed multi-Q body, without body selection.

    Keep the shared bias-budget and TILE_N policy used by the existing adapter.
    Explicit knobs remain requests; unsupported pairs are declined by support.
    """
    from .kernels.sm100.d128_f16_multi_q.contract import Geometry

    caps = sm100_legacy_policy_spec().capabilities
    shape = (d_flavor, d_flavor)
    tile_n = knobs.tile_n
    if tile_n is None:
        tile_n = sm100_tile_n_pick(
            d_flavor,
            facts.s_kv,
            has_bias=facts.has_bias,
            has_kv_mask=facts.has_kv_mask,
            kv_mask_fp32=facts.kv_mask_dtype == cudnn.data_type.FLOAT,
            padded=facts.padded,
            domain=dict(caps.tile_ns_by_d_shape).get(shape, frozenset({128})),
        )
    cga = knobs.cga
    if cga is None:
        if facts.has_bias and d_flavor <= 64:
            widths = dict(caps.cgas_by_d_shape).get(shape, caps.cgas)
            cga = sm100_bias_auto_cga(d_flavor, facts.s_kv, widths, tile_n=tile_n) or 1
        else:
            cga = 1 if d_flavor <= 64 else 2
    return Geometry(d_flavor=d_flavor, cga=cga, tile_n=tile_n)


def _d128_full_cache_decode(facts) -> bool:
    """A single-token D128 / D128 decode over the whole cache: no top-left causal diagonal or band (which leaves only the
    first keys visible; a right bound reaching the last key binds nothing), no window and no sink. The domain the D128
    swap-AB split model and its reduce rows were measured in."""
    return (
        facts.s_q == 1
        and (facts.d_qk, facts.d_v) == (128, 128)
        and (facts.bottom_right or not (facts.causal or (facts.right_band_widening and (facts.right_bound or 0) < facts.s_kv - 1)))
        and facts.window_left is None
        and not facts.has_sink
    )


# SM counts on which a bottom-right MTP or windowed single-token D128 decode (:func:`_d128_swap_ab_mtp_window`) takes the D128
# swap-AB split rule and its reduce rows; elsewhere such a set keeps the shared split model and the unmeasured bound.
_D128_SWAP_AB_MTP_WINDOW_SMS = (152,)
# The measured domain there: S_q 2 / 4 whose packed rows fill the 16-column tile; a single token under a window of at least
# _D128_SWAP_AB_MIN_WINDOW keys at a group of at least _D128_SWAP_AB_WINDOW_MIN_GROUP.
_D128_SWAP_AB_MTP_S_Q = (2, 4)
_D128_SWAP_AB_MTP_ROWS = 16
_D128_SWAP_AB_MIN_WINDOW = 4096
_D128_SWAP_AB_WINDOW_MIN_GROUP = 4


def _d128_swap_ab_mtp_window(facts, sm_count: int) -> bool:
    """A bottom-right causal D128 / D128 decode outside :func:`_d128_full_cache_decode` that the swap-AB split rule prices on
    ``sm_count``: S_q 2 or 4 filling the 16-column tile, or a single token under a long left window; no sink, not THD, on a part
    whose swap-AB rows hold (:func:`_d128_swap_ab_fitted`)."""
    if not (
        sm_count in _D128_SWAP_AB_MTP_WINDOW_SMS
        and _d128_swap_ab_fitted(sm_count, facts.device_cc)
        and (facts.d_qk, facts.d_v) == (128, 128)
        and facts.causal
        and facts.bottom_right
        and not facts.has_sink
        and not facts.thd
        and facts.h_kv
    ):
        return False
    group = facts.h_q // facts.h_kv
    if facts.s_q == 1:
        return facts.window_left is not None and facts.window_left + 1 >= _D128_SWAP_AB_MIN_WINDOW and group >= _D128_SWAP_AB_WINDOW_MIN_GROUP
    return facts.window_left is None and facts.s_q in _D128_SWAP_AB_MTP_S_Q and facts.s_q * group == _D128_SWAP_AB_MTP_ROWS


def sm100_d128_paged_swap_ab(facts, s_q: int, group: int, cga: Optional[int], live16: bool = False) -> int:
    """The live Q columns of the swap-AB decode tile (sm100/d256_f16_swap_ab at head_dim 128) a D128 half set of ``s_q``
    rows x the packed ``group`` at ``cga`` runs on, 0 when it does not: the body :func:`select_sm100_small_half_geometry`
    picks and the split model prices (:func:`_split_points`)."""
    from .kernels.sm100.d256_f16_swap_ab.contract import d128_live_columns

    eligible = (
        cga == 1
        and facts.has_paged_kv
        and not facts.thd
        and facts.uniform_dtype
        and facts.dtype_o in (None, facts.dtype)
        and not (facts.has_epilogue_gate or facts.has_bias or facts.has_kv_mask or facts.has_score_max or facts.has_score_sum_exp or facts.attn_scale_prefolded)
    )
    return d128_live_columns(s_q, group, facts.device_cc, live16) if eligible else 0


def select_sm100_small_half_geometry(facts, knobs):
    """Resolve small-half main bodies centrally, preserving the existing policy.

    Width-envelope selection is common legality. Short-Q, quadrant and the
    paged live-column swap-AB choices happen here before a fixed engine is
    compiled; an implementation's host never re-enters this selector.
    """
    from .kernels.sm100.small_half_contract import in_domain
    from .kernels.sm100.d128_f16_single_q.contract import small_geometry as single_q
    from .kernels.sm100.d64_f16_quadrant.contract import Geometry as Quadrant
    from .kernels.sm100.d256_f16_contract import D256Geometry, SWAP_AB

    if not in_domain(facts):
        raise ValueError("small-head half selection requires SM100/SM103 queries covered by the D32/D64/D128 half geometries")
    policy = sm100_legacy_policy_spec()
    flavor = _selected_d_shape(policy.capabilities, facts, knobs)
    if flavor not in ((32, 32), (64, 64), (128, 128)):
        raise ValueError("small-head half selection has no supported width envelope")
    group = facts.h_q // facts.h_kv if knobs.pack_gqa else 1
    rows = facts.s_q * group
    split = knobs.split_kv or 1
    multi_q = resolve_sm100_half_multi_q_geometry(facts, knobs, d_flavor=flavor[0])
    cga = multi_q.cga
    # Optional score outputs, a bias and a kv_mask need the multi-Q body. An omitted
    # CGA must keep that legal default instead of selecting a body without them.
    if knobs.cga is None and flavor == (128, 128) and not (facts.has_score_max or facts.has_score_sum_exp or facts.has_bias or facts.has_kv_mask):
        # The adapter enables ragged decode only for an explicit CGA1 request.
        # An omitted width retains the THD prefill default, even if the graph
        # would qualify for a separately requested split decode plan.
        cga = select_d128_auto_cga(s_q=facts.s_q, pack_g=gcd(group, 128), thd=facts.thd, thd_decode_leg=False)
    decode_tile = False
    if flavor == (64, 64) and facts.uniform_dtype:
        if facts.thd and packed_thd_split(policy.capabilities, facts, knobs):
            decode_tile = True
        elif not (facts.has_bias or facts.has_kv_mask) and knobs.cga in (None, 1):
            if facts.thd:
                decode_tile = facts.has_paged_kv and split == 1 and not knobs.pack_gqa and facts.s_q <= 128
            else:
                decode_tile = rows <= 128
    # On a D128_LIVE16_FUSED_CCS part the 16-column tile serves a split that reduces inside the launch, or an explicit two-launch
    # request; a default set at another split runs the single-Q tile.
    live16 = _d128_live16_fused_part(facts) and (
        knobs.cluster_reduce is False or (bool(knobs.pack_gqa and facts.h_kv) and _swap_ab_fused_admitted(facts, 16, int(split)))
    )
    live = sm100_d128_paged_swap_ab(facts, facts.s_q, group, cga, live16) if flavor == (128, 128) else 0
    if live:
        return D256Geometry(SWAP_AB, 16, head_dim=128, live_columns=live, early_q=True)
    if decode_tile and not facts.thd and rows <= 32:
        return Quadrant()
    if decode_tile or (flavor == (128, 128) and cga == 1 and (not facts.thd or split > 1)):
        return single_q(facts, knobs, d_flavor=flavor[0])
    return replace(multi_q, cga=cga)


def select_sm90_geometry(facts, knobs):
    """Resolve the old candidate's body once; explicit replay never calls this."""
    from .kernels.sm90.d64_f16_one_wg import contract as native
    from .kernels.sm90.f16_three_wg import contract as three_wg
    from .kernels.sm90.d128_f16_multi_q import contract as d128
    from .kernels.sm90.d192x128_f16_multi_q import contract as d192_128

    if native.in_domain(facts) and not (knobs.pack_gqa or (knobs.split_kv or 1) > 1) and native.declaration_mismatch(facts) is None:
        return native.Geometry()
    if not facts.has_score_max and d192_128.in_domain(facts) and knobs.tile_m == d192_128.QUERY_TILE:
        return d192_128.Geometry()
    return d128.geometry(facts) if 128 in (knobs.tile_m, knobs.tile_n) else three_wg.Geometry()


def sm100_d192_swap_ab_geometry(facts, pack_gqa):
    """The swap-AB decode geometry (the D256 envelope at the real widths) of a D192 / V128 half graph whose packed rows it serves,
    else None: it leads the multi-Q body there."""
    from .kernels.sm100.d256_f16_contract import D256Geometry, SWAP_AB
    from .kernels.sm100.d256_f16_swap_ab.contract import d192_decline, d192_query_tile

    group = facts.h_q // facts.h_kv if pack_gqa and facts.h_kv else 1
    if d192_decline(facts, group) is not None:
        return None
    return D256Geometry(SWAP_AB, d192_query_tile(facts.s_q, group))


def select_sm100_d192_half_geometry(facts, knobs):
    """Name the D192 body before entering a fixed engine: the D256 swap-AB decode geometry where
    :func:`sm100_d192_swap_ab_geometry` admits the knob set (MTP, contract.d192_decline), else the
    multi-Q / single-Q D192 body."""
    from .kernels.sm100.d192_half_contract import in_domain
    from .kernels.sm100.d192_f16_multi_q.contract import Geometry as MultiQ
    from .kernels.sm100.d128_f16_single_q.contract import Geometry as SingleQ

    if not in_domain(facts):
        raise ValueError("D192 half selection requires SM100/SM103 half inputs covered by D192/V128")
    swap = sm100_d192_swap_ab_geometry(facts, knobs.pack_gqa)
    if swap is not None:
        return swap
    cga = 2 if knobs.cga is None else knobs.cga
    if facts.thd and not facts.has_paged_kv and cga == 1:
        return SingleQ()
    return MultiQ(cga=cga)


# ---------------------------------------------------------------------------
# CLUSTER_K_REDUCE on the SM100 D256 swap-AB decode tile: the split's partials reduced inside the launch
# ---------------------------------------------------------------------------
# The rule below never chooses a split. It marks knob sets the rules above already list for that engine, where the set's own
# split is one the form reduces and the launch stays inside a recorded cluster count. Clearing the mark in every listed set
# gives the list of a tree without the form: no set is added, removed or reordered and no split count moves.

# The largest count of thread-block clusters of `split` one-SM blocks, keyed (SM count, split), up to which the form has a
# recorded measurement cell on that part with every cluster resident in one wave. A part or a split count without a row is
# never marked: its plans keep two launches and take the form by an explicit knob only. Recorded values only; the planning
# path makes no device query. Each row is confirmed or replaced by the exclusive-device measurement of the part.
#
# 148 SMs: recorded from cells on a shared device, not yet confirmed by that measurement.
# 152 SMs: the exclusive-device measurement at a locked clock (compute capability 10.0). Each value is the part's count of
# co-resident clusters of that size: every cluster count from 1 up to it has a measured cell with the form ahead of the two
# launches, and one cluster more is 18 % to 22 % behind them (level only at 2 chunks with a full cache). Timed: BF16, head
# width 256, a paged cache with Stats, declared lengths of 1,024 to 4,096 keys, and 2-chunk plans also at 8,192 and
# 12,288 keys in a later session (the timed GPU exclusive, other GPUs of the machine in use); the rows apply to every plan
# of the form's domain by its cluster count. The key carries no compute capability; the form's own domain does, so a
# 152-SM part of another capability stays unmarked.
FUSED_CLUSTER_BOUND: Dict[Tuple[int, int], int] = {
    (148, 2): 16,
    (148, 4): 16,
    (148, 8): 8,
    (152, 2): 76,
    (152, 4): 36,
    (152, 8): 15,
}


def fused_cluster_bound(sm_count: int, split: int) -> int:
    """Clusters of ``split`` one-SM thread blocks up to which a part with ``sm_count`` SMs has a recorded cell of the
    in-launch reduction (:data:`FUSED_CLUSTER_BOUND`); 0 where it has none, which keeps every plan on two launches."""
    return FUSED_CLUSTER_BOUND.get((int(sm_count), int(split)), 0)


# The D128 single-Q tile's form, keyed (SM count, split): the most grid units (one cluster of `split` CTAs each) up to which
# the part has a measured cell with the form ahead of the two launches. Same reading as FUSED_CLUSTER_BOUND. Past one wave of
# CTAs the form trails: a chunk that ended holds its SM until its cluster's slowest chunk ends. Clusters of 8 stop fitting
# together before the wave fills, so that row stops short of it. The 152-SM rows stop at one wave of CTAs (152 / split) where
# the form was measured ahead past it, and at 12 units for split 8, as on 148 SMs.
FUSED_SINGLE_Q_UNIT_BOUND: Dict[Tuple[int, int], int] = {
    (148, 2): 64,
    (148, 4): 32,
    (148, 8): 12,
    (152, 2): 76,
    (152, 4): 38,
    (152, 8): 12,
}
# cc 10.3 rows. On 152 SMs (GB300) split 4 stops at 36 units, where its 4-CTA clusters stop fitting together; the 148-SM rows
# (B300) are cc 10.0's. Another cc 10.3 SM count keeps the two launches.
FUSED_SINGLE_Q_UNIT_BOUND_CC103: Dict[Tuple[int, int], int] = {
    (148, 2): 64,
    (148, 4): 32,
    (148, 8): 12,
    (152, 2): 76,
    (152, 4): 36,
    (152, 8): 12,
}


def _fused_single_q_selected(facts, knobs: SdpaFwdKnobs) -> bool:
    """:func:`fused_selected` for a listed set of the SM100 D128 single-Q tile: its contract's ``cluster_reduce_decline``, and
    at most :data:`FUSED_SINGLE_Q_UNIT_BOUND` (:data:`FUSED_SINGLE_Q_UNIT_BOUND_CC103` on cc 10.3) units for the part and the set's split."""
    from .kernels.sm100.d128_f16_single_q.contract import cluster_reduce_decline

    split = int(knobs.split_kv or 1)
    sm_count = int(facts.device_sm_count or 0)
    if split < 2 or sm_count <= 0 or not facts.h_kv:
        return False
    declined = cluster_reduce_decline(
        device_cc=facts.device_cc,
        d_flavor=64 if max(facts.d_qk, facts.d_v) <= 64 else 128,
        split_kv=split,
        sched_policy=knobs.sched_policy,
        thd=facts.thd,
        has_sink=facts.has_sink,
        stats_log2=facts.has_stats_log2,
        gated=facts.has_epilogue_gate,
        o_matches_qkv=facts.dtype_o in (None, facts.dtype),
        uniform_kv=facts.uniform_dtype,
    )
    if declined is not None or max(facts.d_qk, facts.d_v) > 128:
        return False
    from .config_common import decode_tile_packs_whole, pack_gqa_group_size

    group = facts.h_q // facts.h_kv if knobs.pack_gqa else 1
    # The heads the lowering packs per tile: the divisor form (api_dsl._decode_tile_pack_g_divisor) packs gcd(G, 128).
    divisor = (
        128 % group != 0
        and int(knobs.cga or 1) == 1
        and not decode_tile_packs_whole(int(facts.b), int(facts.h_kv), facts.window_left is not None, sm_count, int(facts.s_q), int(facts.d_qk), int(facts.h_q))
    )
    pack = pack_gqa_group_size(group, 128, partial=True, requires_divisible=divisor) or 1
    units = int(facts.b) * (int(facts.h_q) // pack) * _ceil_div(int(facts.s_q), max(128 // pack, 1))
    rows = FUSED_SINGLE_Q_UNIT_BOUND_CC103 if tuple(facts.device_cc or ()) == (10, 3) else FUSED_SINGLE_Q_UNIT_BOUND
    if units <= 0 or units > rows.get((sm_count, split), 0):
        return False
    return bool(getattr(cudnn._pybind_module._SdpaDenseBinder, "supports_fused_split_paged", False))


# The FP8 swap-AB tile's form on its D128 flavor's 16- and 32-column units, keyed (part line (fp8_swap_ab_line), SM count,
# split, MMA columns): the most grid units (one cluster of `split` CTAs each, a unit per batch, KV head and token unit) up to
# which every measured cell has the form ahead of the two launches (the cc 10.7 rows: ahead or within 2 %). Past it a chunk
# that ended holds its SM until its cluster's slowest chunk ends. A part without a row keeps the two launches. The 152-SM rows
# of 2 chunks are the largest unit count measured there. The 64-row body and the D256 flavor have no entries: their form takes
# one wave of one-SM clusters, the D64 flavor one wave of two-CTA-per-SM clusters (resident_clusters).
FUSED_FP8_SWAP_AB_UNIT_BOUND: Dict[Tuple[Tuple[int, int], int, int, int], int] = {
    ((10, 0), 148, 2, 16): 64,
    ((10, 0), 148, 4, 16): 32,
    ((10, 0), 148, 8, 16): 8,
    ((10, 0), 152, 2, 16): 512,
    ((10, 0), 152, 2, 32): 512,
    ((10, 0), 152, 4, 16): 64,
    ((10, 0), 152, 4, 32): 64,
    ((10, 0), 152, 8, 16): 32,
    ((10, 0), 152, 8, 32): 8,
    ((10, 0), 152, 16, 16): 8,
    ((10, 0), 152, 16, 32): 4,
    ((10, 7), 212, 2, 16): 512,
    ((10, 7), 212, 2, 32): 64,
    ((10, 7), 212, 4, 16): 512,
    ((10, 7), 212, 4, 32): 128,
    ((10, 7), 212, 8, 16): 256,
    ((10, 7), 212, 8, 32): 32,
    ((10, 7), 212, 16, 16): 16,
    ((10, 7), 212, 16, 32): 8,
}


# The half D128 swap-AB tile's form (the paged eight / sixteen live-column rendering), keyed (SM count, split): the most
# grid units (batch x KV head) up to which the form leads the two launches. Same reading as FUSED_FP8_SWAP_AB_UNIT_BOUND.
FUSED_D128_SWAP_AB_UNIT_BOUND: Dict[Tuple[int, int], int] = {
    (148, 2): 256,
    (148, 4): 68,
    (148, 8): 64,
    (148, 16): 12,
    (152, 2): 152,
    (152, 4): 72,
    (152, 8): 64,
    (152, 16): 12,
}
# Rows past what a set outside the single-token full-cache decode (:func:`_d128_full_cache_decode`) was measured at: such a
# set (MTP, a window) keeps this bound. On 152 SMs those sets keep the two launches.
FUSED_D128_SWAP_AB_UNMEASURED_UNIT_BOUND: Dict[Tuple[int, int], int] = {
    (148, 4): 128,
    (148, 16): 8,
    (152, 2): 0,
    (152, 4): 0,
    (152, 8): 0,
    (152, 16): 0,
}
# Clusters of the D128 swap-AB form resident in one wave, keyed (SM count, split): where the form's clusters need more waves
# than the same CTAs as two launches (_D128_SWAP_AB_CTAS_PER_SM per SM), it trails them.
FUSED_D128_SWAP_AB_RESIDENT_CLUSTERS: Dict[Tuple[int, int], int] = {
    (148, 4): 70,
    (148, 8): 33,
    (148, 16): 14,
    (152, 2): 152,
    (152, 4): 72,
    (152, 8): 36,
    (152, 16): 14,
}


# The in-launch reduce of the D128 swap-AB tile in lone-CTA tile times, in place of the combine pass (_DECODE_TILE_COMBINE_COST and
# _DECODE_TILE_COMBINE_PER_SPLIT per partial) and the second launch.
_D128_SWAP_AB_FUSED_REDUCE_COST = 0.5
_D128_SWAP_AB_FUSED_PER_SPLIT = 0.14
# Over at least _D128_SWAP_AB_WAVE_MIN_TILES KV tiles a launch is priced in waves of the tile's resident CTAs
# (_D128_SWAP_AB_CTAS_PER_SM per SM: its ring and Q / P slots take under half of an SM's shared memory). Over a shorter cache the
# tail wave does not cost what the term prices: up to this many grid units (batch x KV heads) the reduce is priced without it.
_D128_SWAP_AB_FUSED_PRICED_UNITS = 64
_D128_SWAP_AB_CTAS_PER_SM = 2
_D128_SWAP_AB_WAVE_MIN_TILES = 64


# SM counts whose D128 swap-AB rows were timed on some compute capabilities only: a part of that SM count on another keeps the two
# launches and the two-launch split.
_D128_SWAP_AB_ROWS_CC: Dict[int, Tuple[Tuple[int, int], ...]] = {152: ((10, 0), (10, 3))}
# The compute capabilities on which the wave term also prices launches of at most _D128_SWAP_AB_FUSED_PRICED_UNITS units, each with
# the SM counts it was timed on (None: any).
_D128_SWAP_AB_SHORT_WAVE: Dict[Tuple[int, int], Optional[Tuple[int, ...]]] = {(10, 0): None, (10, 3): (152,)}
# The SM counts on which a D128_LIVE16_FUSED_CCS part takes the in-launch reduce (and so the 16-column tile).
_D128_SWAP_AB_FUSED_CC_SMS: Dict[Tuple[int, int], Tuple[int, ...]] = {(10, 3): (152,)}


def _d128_swap_ab_fitted(sm_count: int, device_cc) -> bool:
    """Whether the D128 swap-AB rows hold on this part: its SM count has rows, timed on its compute capability."""
    ccs = _D128_SWAP_AB_ROWS_CC.get(sm_count)
    return any(sm == sm_count for sm, _ in FUSED_D128_SWAP_AB_UNIT_BOUND) and (ccs is None or tuple(device_cc or ()) in ccs)


def _d128_swap_ab_short_wave(sm_count: int, device_cc) -> bool:
    cc = tuple(device_cc or ())
    return cc in _D128_SWAP_AB_SHORT_WAVE and (_D128_SWAP_AB_SHORT_WAVE[cc] is None or sm_count in _D128_SWAP_AB_SHORT_WAVE[cc])


def _d128_live16_fused_part(facts) -> bool:
    """A part whose 16-column D128 swap-AB tile serves only the in-launch reduce, on an SM count that takes it."""
    return int(facts.device_sm_count or 0) in _D128_SWAP_AB_FUSED_CC_SMS.get(tuple(facts.device_cc or ()), ())


def _d128_swap_ab_wave_priced(units: int, kv_tiles: int, sm_count: int, device_cc) -> bool:
    """Whether the D128 swap-AB split rule prices this launch with the wave term (:func:`_d128_swap_ab_fused_split`)."""
    return (
        kv_tiles >= _D128_SWAP_AB_WAVE_MIN_TILES
        and _d128_swap_ab_fitted(sm_count, device_cc)
        and (units > _D128_SWAP_AB_FUSED_PRICED_UNITS or _d128_swap_ab_short_wave(sm_count, device_cc))
    )


def _d128_swap_ab_fused_split(facts, tile_m: int, geometry: dict, split: int, launch_cost: float) -> int:
    """The D128 swap-AB decode split once the in-launch reduce is priced: ``split`` (the two-launch model's pick,
    :func:`choose_decode_tile_split_kv` on the Blackwell line) or a split the form admits at this launch
    (:func:`_swap_ab_fused_admitted`), whichever :func:`_decode_tile_cost` prices lower. A form split pays the reduce in place of
    the combine pass and the second launch; the per-tile streaming and saturation terms are the two-launch model's. Over a long
    enough cache (:func:`_d128_swap_ab_wave_priced`) every candidate split is priced with the wave term instead: a launch just past
    a wave of resident CTAs runs its tail at a lone CTA's rate, so a split that lands there loses to its neighbours and a full launch
    can still gain from a split. Over a shorter cache past :data:`_D128_SWAP_AB_FUSED_PRICED_UNITS` units ``split`` stands."""
    kw = dict(
        units=geometry["units"],
        kv_tiles=geometry["kv_tiles"],
        sm_count=geometry["sm_count"],
        tile_cost=1.0,
        launch_cost=launch_cost,
        per_split=_DECODE_TILE_COMBINE_PER_SPLIT,
        blackwell=True,
        stream_bytes=geometry["stream_bytes"],
    )
    reduce_cost = lambda s: (  # noqa: E731
        _decode_tile_cost(s, **kw)
        - _DECODE_TILE_COMBINE_COST
        - launch_cost
        + _D128_SWAP_AB_FUSED_REDUCE_COST
        + s * (_D128_SWAP_AB_FUSED_PER_SPLIT - _DECODE_TILE_COMBINE_PER_SPLIT)
    )
    if _d128_swap_ab_wave_priced(geometry["units"], geometry["kv_tiles"], geometry["sm_count"], facts.device_cc):
        # Every split at its wave cost, in the form the plan runs it: the reduce where the form admits the split.
        kw["ctas_per_sm"] = _D128_SWAP_AB_CTAS_PER_SM
        best, best_cost = 1, _decode_tile_cost(1, **kw)
        for s in split_kv_candidates(sm_count=geometry["sm_count"], kv_tiles=geometry["kv_tiles"])[1:]:
            cost = reduce_cost(s) if _swap_ab_fused_admitted(facts, tile_m, s) else _decode_tile_cost(s, **kw)
            if cost < best_cost:
                best, best_cost = s, cost
        return best
    if geometry["units"] > _D128_SWAP_AB_FUSED_PRICED_UNITS or not _d128_swap_ab_fitted(geometry["sm_count"], facts.device_cc):
        return split
    best, best_cost = split, _decode_tile_cost(split, **kw)
    for s in sorted(s for (sm, s) in FUSED_D128_SWAP_AB_UNIT_BOUND if sm == geometry["sm_count"]):
        if s <= geometry["kv_tiles"] and _swap_ab_fused_admitted(facts, tile_m, s):
            cost = reduce_cost(s)
            if cost < best_cost:
                best, best_cost = s, cost
    return best


def _fused_fp8_swap_ab_selected(facts, knobs: SdpaFwdKnobs) -> bool:
    """:func:`fused_selected` for a listed set of the FP8 swap-AB tile (the SM100 or SM107 engine): its architecture
    contract admits the form and the launch is within the form's unit bound: the measured :data:`FUSED_FP8_SWAP_AB_UNIT_BOUND`
    row for the D128 flavor's 16- and 32-column units, and one wave of clusters (:func:`resident_clusters`) for the D64
    flavor, built for two CTAs per SM, and for the 64-row body and the D256 flavor, which hold a whole SM. Past one wave a
    chunk that ended holds its SM until its cluster's slowest chunk ends; the two-launch form frees it at once."""
    from dataclasses import replace

    from .kernels.sm100.d128_fp8_swap_ab.contract import d128_launch_units, live_columns, mismatch as sm100_mismatch
    from .kernels.sm107.d128_fp8_swap_ab.contract import mismatch as sm107_mismatch

    split = int(knobs.split_kv or 1)
    sm_count = int(facts.device_sm_count or 0)
    if split < 2 or sm_count <= 0 or not facts.h_kv or not knobs.pack_gqa:
        return False
    contract_mismatch = sm107_mismatch if facts.device_cc == (10, 7) else sm100_mismatch
    if contract_mismatch(facts, replace(knobs, cluster_reduce=True)) is not None:
        return False

    cols = int(knobs.tile_m or 16)
    # Each token unit is its own cluster of the launch; a unit holds the tokens of its live columns (the kernel's Q box).
    units = d128_launch_units(
        facts.b, facts.h_q, int(facts.h_q) // int(facts.h_kv) if knobs.pack_gqa else 1, facts.s_q, cols * live_columns(facts, knobs) // 16
    )
    flavor = fp8_swap_ab_flavor(facts)
    if flavor == 64:
        bound = resident_clusters(facts, split, 2)
    elif cols == 64 or flavor == 256:
        bound = resident_clusters(facts, split, 1)
    else:
        bound = FUSED_FP8_SWAP_AB_UNIT_BOUND.get((fp8_swap_ab_line(facts.device_cc), sm_count, split, cols), 0)
    if units > bound:
        return False
    return bool(getattr(cudnn._pybind_module._SdpaDenseBinder, "supports_fused_split_fp8", False))


def fused_selected(facts, knobs: SdpaFwdKnobs, implementation: Optional[str] = None) -> bool:
    """Whether a LISTED knob set of the SM100 D256 swap-AB engine reduces its split inside the launch (``CLUSTER_K_REDUCE``).
    ``implementation`` (the set's resolved geometry) routes the D128 single-Q tile's sets to :func:`_fused_single_q_selected`.

    A pure function of the facts, the set and the installed extension: the form's own domain (the swap-AB contract's
    ``cluster_reduce_decline``: the part, the 16-column tile, 2 .. 16 chunks, one token unit, a head width of whole warps, no fold
    the separate pass carries); an extension
    that binds the reduced launch; the packed whole-group set of any head ratio and token count whose rows fit one tile (an
    unpacked set has no recorded cell and takes the form by an explicit knob only); and at most the recorded cluster count
    of the part for the set's split (``units <= fused_cluster_bound``: past one wave of clusters a chunk that ended would
    hold its SM until its cluster's slowest chunk ends, where the two-launch form frees it at once). The split is the set's
    own, so the summation order of a default plan is what it was."""
    from .kernels.sm100.d128_f16_single_q.contract import NAME as SINGLE_Q
    from .kernels.sm100.d128_fp8_swap_ab.contract import NAME as FP8_SWAP_AB
    from .kernels.sm107.d128_fp8_swap_ab.contract import NAME as SM107_FP8_SWAP_AB

    if implementation == SINGLE_Q:
        return _fused_single_q_selected(facts, knobs)
    if implementation in (FP8_SWAP_AB, SM107_FP8_SWAP_AB):
        return _fused_fp8_swap_ab_selected(facts, knobs)
    split = int(knobs.split_kv or 1)
    if split < 2 or knobs.tile_m is None or not (knobs.pack_gqa and facts.h_kv):
        return False
    return _swap_ab_fused_admitted(facts, knobs.tile_m, split)


def _swap_ab_fused_admitted(facts, tile_m: int, split: int) -> bool:
    """Whether the packed whole-group set of the SM100 D256 swap-AB engine at ``tile_m`` and ``split`` takes the in-launch
    reduce: :func:`fused_selected`'s reading, also what the D128 split rule prices (:func:`_d128_swap_ab_fused_split`)."""
    from .kernels.sm100.d256_f16_swap_ab.contract import cluster_reduce_decline
    from .kernels.sm100.half_flavor_contract import padded_shape

    sm_count = int(facts.device_sm_count or 0)
    if split < 2 or sm_count <= 0:
        return False
    pack_g = facts.h_q // facts.h_kv
    declined = cluster_reduce_decline(
        device_cc=facts.device_cc,
        d_shape=padded_shape(facts),
        tile=tile_m,
        split_kv=split,
        q_rows=facts.s_q * pack_g,
        d_v=facts.d_v,
        thd=facts.thd,
        has_sink=facts.has_sink,
        stats_log2=facts.has_stats_log2,
        gated=facts.has_epilogue_gate,
        o_matches_qkv=facts.dtype_o in (None, facts.dtype),
    )
    if declined is not None:
        return False
    units = int(facts.b) * (int(facts.h_q) // pack_g) * decode_d256_q_units(facts.s_q, pack_g, tile_m)
    if tuple(padded_shape(facts)) == (128, 128):
        from .kernels.sm100.d256_f16_swap_ab.contract import D128_LIVE16_FUSED_CCS

        if tuple(facts.device_cc or ()) in D128_LIVE16_FUSED_CCS and not _d128_live16_fused_part(facts):
            return False
        bound = FUSED_D128_SWAP_AB_UNIT_BOUND.get((sm_count, split), 0) if _d128_swap_ab_fitted(sm_count, facts.device_cc) else 0
        if not (_d128_full_cache_decode(facts) or _d128_swap_ab_mtp_window(facts, sm_count)):
            bound = FUSED_D128_SWAP_AB_UNMEASURED_UNIT_BOUND.get((sm_count, split), bound)
        resident = FUSED_D128_SWAP_AB_RESIDENT_CLUSTERS.get((sm_count, split))
        if resident and _ceil_div(units, resident) > _ceil_div(units * split, _D128_SWAP_AB_CTAS_PER_SM * sm_count):
            return False
    else:
        bound = fused_cluster_bound(sm_count, split)
    if units <= 0 or units > bound:
        return False
    # A static property of the installed extension, not a device query: an older extension keeps every set unmarked, so a
    # default graph keeps the two-launch plan of its split instead of falling to another plan.
    return bool(getattr(cudnn._pybind_module._SdpaDenseBinder, "supports_fused_split_paged", False))


# The largest split workspace an automatic full-grid alternative may need: a caller that times every listed plan must be
# able to allocate each one.
BI_SPLIT_ALTERNATIVE_BYTES = 1 << 30
# The most live query rows of a short-unit grid per KV chunk for which the SM100 D64 / D128 split still leads.
BI_SPLIT_ROWS_PER_CHUNK = 512
# On a grid of more than 1 / BI_SPLIT_WAVE_UNITS_DIV of the SMs, the SM100 D64 / D128 split leads only while a unit holds
# at most max(BI_SPLIT_WAVE_ROWS, chunks) live query rows.
BI_SPLIT_WAVE_UNITS_DIV = 4
BI_SPLIT_WAVE_ROWS = 32
# A split swap-AB decode over a GQA group leads the single-Q body up to this many packed query rows.
BI_SWAP_SPLIT_ROWS = 16
# Past the grid where the one-chunk-per-CTA split leads, the swap-AB persistent walk (KV_CHUNK_SPLIT=2) leads over at most
# this many units per SM and a cache of at least this many chunks: its fixed grid follows the live chunks, so a skewed
# batch no longer pays its longest request's envelope on every unit, at a few percent on a uniform one.
BI_PERSIST_LEAD_UNITS_PER_SM = 4
BI_PERSIST_LEAD_MIN_CHUNKS = 16
# The longest cache over which an unsplit D128 swap-AB grid smaller than the SM count still leads the single-Q body.
BI_SWAP_D128_PARTIAL_WAVE_MAX_KV = 4096
# A swap-AB decode over gathered pages (config_swap_ab.BI_GATHER_PAGES) also leads split from this many absolute chunks,
# while its unsplit grid is at most BI_GATHER_SPLIT_MAX_UNITS units.
BI_GATHER_SPLIT_MIN_CHUNKS = 16
BI_GATHER_SPLIT_MAX_UNITS = 512
# A D64 split swap-AB decode of at most 8 packed rows per unit leads the quadrant placement while its split grid (units x
# chunks) is at most this many CTAs per SM.
BI_SWAP_D64_SPLIT_CTAS_PER_SM = 2
# Below this many chunks that lead also needs the swap-AB grid's early programmatic-dependent release.
BI_SWAP_D64_SPLIT_MIN_CHUNKS = 4
# On the SM107 rows a decode split leads only from BI_SM107_SPLIT_MIN_CHUNKS[head dim] chunks, twice that over more than
# BI_SM107_SPLIT_WIDE_UNITS units: below that its partials and fixup launch cost more than the shorter walk saves.
BI_SM107_SPLIT_MIN_CHUNKS = {64: 5, 128: 4, 256: 5}
BI_SM107_SPLIT_WIDE_UNITS = 32
# Without the fixup launch the swap-AB split folded in its cluster (CLUSTER_K_REDUCE) leads from 2 chunks while its grid
# (units x chunks) is at most this many CTAs per SM; at D64 also only over at most BI_SM107_SPLIT_WIDE_UNITS units.
BI_SM107_FOLD_CTAS_PER_SM = 1.25
# Elsewhere the fold leads the two-launch form over at most this many units (clusters of `chunks` CTAs), keyed (SM count,
# chunks): the measured cells. Past them its clusters no longer fit together and wait a wave; a part or chunk count without
# a row runs the two-launch form first.
BI_FOLD_CLUSTER_BOUND: Dict[Tuple[int, int], int] = {(148, 2): 64, (148, 4): 64, (148, 8): 8}
# The decode-optimized class's 2-Q placement leads a dense-Q prefill whose 2-Q grid holds at least this many CTAs per SM
# for each 512-key chunk it merges through memory.
BI_2Q_DECODE_CTAS_PER_SM_CHUNK = 6


def bi_2q_decode_leads(facts) -> bool:
    """Whether the decode-optimized class leads with its 2-Q placement, in the natural order: dense queries over a grid
    wide enough to amortize the per-chunk merge (BI_2Q_DECODE_CTAS_PER_SM_CHUNK). A narrower grid, THD queries or a
    longer cache per CTA lead with the single-Q placement."""
    from .kernels.sm100.d128_f16_multi_q import batch_invariant as _bi2q

    if facts.thd or facts.bi_class == "prefill_optimized" or not facts.h_kv:
        return False
    pack_g = gcd(facts.h_q // facts.h_kv, _bi2q.QUERY_TILE)
    ctas = facts.b * (facts.h_q // pack_g) * -(-facts.s_q * pack_g // _bi2q.SLOT_ROWS)
    return ctas >= BI_2Q_DECODE_CTAS_PER_SM_CHUNK * (facts.device_sm_count or 132) * _bi2q.chunk_count(facts)


def bi_split_partial_bytes(facts, chunks: int) -> int:
    """The batch-invariant split's partials (api_dsl._split_workspace_bytes): FP32 O plus the (ms, L) pair per row."""
    return chunks * facts.b * facts.s_q * facts.h_q * (4 * facts.d_v + 8)


def _recommend_batch_invariant(kind, facts, offered):
    """Plans of the batch-invariant rows, which alone serve a BATCH_INVARIANT graph.

    The class fixes every rounded operation, so each set below computes the same bits: only the placements vary --
    PackGQA (row-local), the scheduler order and KV_CHUNK_SPLIT. GQA queries lead packed (on SM90 only short ones); a
    causal graph leads with its load-balancing order; the split placement (one absolute chunk per CTA, then the
    ordered fixup) leads when the fused grid fills at most half the SMs (a third for prefill units of more than 128 rows,
    which also need enough chunks per unit), and for a swap-AB decode over gathered pages also past that (D64 / D128), over a
    cache of enough chunks on a grid of bounded size whose partials fit BI_SPLIT_ALTERNATIVE_BYTES.
    """
    from cudnn.sdpa.fwd.api_dsl import _causal_sched_policy
    from .kernels.sm90.f16_three_wg import batch_invariant as _sm90_bi
    from .kernels.sm100.d128_f16_single_q import batch_invariant as _sm100_bi
    from .kernels.sm100.d128_f16_single_q import batch_invariant_quad as _sm100_bi_quad
    from .kernels.sm100.d256_f16_swap_ab import batch_invariant as _sm100_bi_swap
    from .kernels.sm100.d256_f16_lookahead import batch_invariant as _sm100_bi_lookahead
    from .kernels.sm100.d128_f16_multi_q import batch_invariant as _sm100_bi_multi_q
    from .kernels.sm107.shared_f16_single_q import batch_invariant as _sm107_bi
    from .kernels.sm107.shared_d256_f16_lookahead import batch_invariant as _sm107_bi_lookahead
    from .kernels.sm107.shared_f16_single_q import batch_invariant_quad as _sm107_bi_quad
    from .kernels.sm107.shared_f16_swap_ab import batch_invariant as _sm107_bi_swap
    from .kernels.sm120.f16_general import batch_invariant as _sm120_bi

    # The Rubin rows run the SM100 bodies and take the SM100 rows' placement rules.
    single_q = (_sm100_bi, _sm107_bi)
    swap_names = (_sm100_bi_swap.NAME, _sm107_bi_swap.NAME)
    # Per class owner: (tile rows, tile keys, the split placement's domain).
    owners = {
        _sm90_bi.NAME: (_sm90_bi, 64, 64, _sm90_bi.split_domain),
        _sm100_bi.NAME: (_sm100_bi, 128, 128, _sm100_bi.split_domain),
        _sm100_bi_quad.NAME: (_sm100_bi_quad, 128, 128, _sm100_bi_quad.split_domain),
        _sm100_bi_swap.NAME: (_sm100_bi_swap, _sm100_bi_swap.QUERY_TILE, 128, _sm100_bi_swap.split_domain),
        _sm100_bi_lookahead.NAME: (_sm100_bi_lookahead, _sm100_bi_lookahead.QUERY_TILE, 128, _sm100_bi_lookahead.split_domain),
        _sm100_bi_multi_q.NAME: (_sm100_bi_multi_q, _sm100_bi_multi_q.QUERY_TILE, 128, _sm100_bi_multi_q.split_domain),
        _sm107_bi.NAME: (_sm107_bi, 128, 128, _sm107_bi.split_domain),
        _sm107_bi_lookahead.NAME: (_sm107_bi_lookahead, _sm107_bi_lookahead.QUERY_TILE, 128, _sm107_bi_lookahead.split_domain),
        _sm107_bi_quad.NAME: (_sm107_bi_quad, 128, 128, _sm107_bi_quad.split_domain),
        _sm107_bi_swap.NAME: (_sm107_bi_swap, _sm107_bi_swap.QUERY_TILE, 128, _sm107_bi_swap.split_domain),
        _sm120_bi.NAME: (_sm120_bi, 128, _sm120_bi.TILE_KEYS, _sm120_bi.split_domain),
    }
    decode_2q = bi_2q_decode_leads(facts)
    out = []
    for spec in ENGINE_SPECS:
        engine_id = offered.get(spec.name)
        if engine_id is None or not spec.capabilities.batch_invariant or mismatch(spec.capabilities, facts) is not None:
            continue
        owner, tile_m, tile_n, split_domain = owners[spec.name]
        if spec.name == _sm100_bi_swap.NAME:
            # FP8 K/V at D256 packs a unit past 16 rows into the 32-row tile.
            tile_m = owner.query_tile(facts, SdpaFwdKnobs(pack_gqa=True))
        # The prefill-optimized class on the 2-Q body leads a causal prefill packed (unpaged THD included) and with the L2
        # fit, as the non-BI 2-Q plan does; a bidirectional unpaged THD prefill measured faster unpacked.
        prefill_2q = owner is _sm100_bi_multi_q and facts.bi_class == "prefill_optimized"
        packs = [False]
        ragged_thd = facts.thd and not facts.has_paged_kv and not (owner is _sm100_bi and _sm100_bi.thd_pack_builds(facts))
        if facts.h_q > facts.h_kv and ((prefill_2q and facts.causal) or not ragged_thd):
            # SM100 prefill leads packed too: the packed tile fills more rows per CTA.
            packs = [True, False] if facts.s_q < 64 or owner is not _sm90_bi else [False, True]
        scheds = [SCHED_NATURAL]
        # A causal prefill leads with its load-balancing order; a decode-shaped query (one tile of rows) has no imbalance
        # to balance and keeps the natural order. The SM90 body walks THD units with the natural decoder only.
        if (facts.causal or facts.right_band_widening) and facts.s_q * (facts.h_q // facts.h_kv) > tile_m and not (facts.thd and owner is _sm90_bi):
            fit = dict(kv_heads=facts.b * facts.h_kv, l2_bytes=facts.device_l2_bytes) if owner is _sm100_bi or prefill_2q else {}
            scheds = list(dict.fromkeys([_causal_sched_policy(facts.s_kv, facts.d_qk, facts.d_v, 2, **fit), SCHED_NATURAL]))
            # Over the wide dense grid it leads, the decode class's 2-Q placement keeps each KV head's CTAs adjacent.
            if owner is _sm100_bi_multi_q and decode_2q:
                scheds = [SCHED_NATURAL] + [p for p in scheds if p != SCHED_NATURAL]
        # The split placement (one absolute chunk per CTA, then the ordered fixup) leads when the fused grid fills at most
        # half the SMs. Past that it stays an alternative only while its FP32 partials fit BI_SPLIT_ALTERNATIVE_BYTES
        # (explicit knobs still reach it).
        # The prefill-optimized class has no KV split.
        chunks = owner.chunk_count(facts) if split_domain(facts) and facts.bi_class != "prefill_optimized" else 1
        splits = [False]
        folds = (True, False)
        if chunks > 1:
            g = facts.h_q // facts.h_kv
            pack_g = 1
            # Units count packed only when the engine serves the packed plan (the swap-AB body declines more live rows than
            # it holds, e.g. a multi-token step at a wide group); otherwise the plans run the unpacked grid.
            if packs[0] and mismatch(spec.capabilities, facts, SdpaFwdKnobs(pack_gqa=True)) is None:
                # The launched group: the swap-AB placement packs a KV head's whole group into one unit, the SM90 body its
                # launched group (whole on its MTP band), the 128-row bodies a divisor of the tile.
                if spec.name in swap_names:
                    pack_g = g
                elif owner is _sm90_bi:
                    pack_g = sm90_pack_group(g, sm90_packs_whole_group(facts), tile_m)
                else:
                    pack_g = gcd(g, tile_m)
            # A whole SM90 group leaves tile_m % G dead rows per tile.
            live_rows = tile_m - tile_m % pack_g if owner is _sm90_bi else tile_m
            units = facts.b * (facts.h_q // pack_g) * -(-facts.s_q * pack_g // live_rows)
            sms = facts.device_sm_count or 132
            # A unit of more than 128 query rows (prefill) pays the partial round trip on every row: its split leads only
            # over a grid of at most a third of the SMs with at least a quarter as many chunks as units. On the SM100 D64 /
            # D128 body a shorter unit's split also needs at most BI_SPLIT_ROWS_PER_CHUNK live query rows of the grid per
            # chunk: past that the partials cost more than the shorter walk saves.
            if facts.s_q * pack_g <= 128:
                # The gather warps copy every key one page at a time, so a gathered unit is latency-bound: more CTAs per
                # unit hide it even past half the SMs once the cache spans enough chunks, within the split workspace budget.
                # D256 is outside it: its partials are twice as wide, and its gathered split measured slower at pages 2 / 4.
                gathered = spec.name in swap_names and facts.page_size in BI_GATHER_PAGES and facts.d_qk <= 128
                gathered_split = chunks >= BI_GATHER_SPLIT_MIN_CHUNKS and units <= BI_GATHER_SPLIT_MAX_UNITS
                gathered_split = gathered and gathered_split and bi_split_partial_bytes(facts, chunks) <= BI_SPLIT_ALTERNATIVE_BYTES
                rows_fit = owner not in single_q or units * facts.s_q * pack_g <= BI_SPLIT_ROWS_PER_CHUNK * chunks
                # A grid of more than a quarter of the SMs runs its split in several waves; there each split CTA's fixed cost
                # outweighs the shorter walk once a unit holds more live rows than BI_SPLIT_WAVE_ROWS and the cache has chunks.
                if owner in single_q and BI_SPLIT_WAVE_UNITS_DIV * units > sms:
                    rows_fit = rows_fit and facts.s_q * pack_g <= max(BI_SPLIT_WAVE_ROWS, chunks)
                split_leads = (2 * units <= sms and rows_fit) or gathered_split
                if spec.capabilities.sm_lo == 107:
                    min_chunks = BI_SM107_SPLIT_MIN_CHUNKS.get(facts.d_qk, 4) * (2 if units > BI_SM107_SPLIT_WIDE_UNITS else 1)
                    fold = SdpaFwdKnobs(
                        sched_policy=SCHED_NATURAL,
                        tile_m=tile_m,
                        tile_n=tile_n,
                        cga=1,
                        pack_gqa=packs[0],
                        split_kv=chunks,
                        kv_chunk_split=1,
                        cluster_reduce=True,
                    )
                    fold_leads = (
                        spec.name in swap_names
                        and units * chunks <= BI_SM107_FOLD_CTAS_PER_SM * sms
                        and (facts.d_qk > 64 or units <= BI_SM107_SPLIT_WIDE_UNITS)
                        and mismatch(spec.capabilities, facts, fold) is None
                    )
                    split_leads = split_leads and (fold_leads or chunks >= min_chunks)
                    folds = (True, False) if fold_leads else (False, True)
                elif units > BI_FOLD_CLUSTER_BOUND.get((sms, chunks), 0):
                    folds = (False, True)
            else:
                split_leads = 3 * units <= sms and 4 * chunks >= units
            if split_leads:
                splits = [True, False]
            elif bi_split_partial_bytes(facts, chunks) <= BI_SPLIT_ALTERNATIVE_BYTES:
                splits = [False, True]
        # KV_CHUNK_SPLIT modes: 0 fused, 1 one chunk per CTA, 2 the persistent walk (swap-AB only, beside or ahead of 1).
        modes = [1 if split else 0 for split in splits]
        if 1 in modes and spec.name in swap_names and _sm100_bi_swap.persistent_domain(facts):
            # Where the one-chunk-per-CTA split already leads, its envelope grid fits the SMs and the walk follows it.
            # A top-left causal row reaches only its first chunks, so the walk would add partials without shortening it.
            reachable = _sm100_bi_swap.reachable_chunks(facts)
            persist_leads = not splits[0] and units <= BI_PERSIST_LEAD_UNITS_PER_SM * sms and reachable >= BI_PERSIST_LEAD_MIN_CHUNKS
            modes = [2] + modes if persist_leads else [m for mode in modes for m in ((1, 2) if mode == 1 else (mode,))]
        # The lookahead pair's walk (2) exists only where the one-chunk split overfills a wave of pairs; it fits the same
        # partials into one wave. It leads the one-chunk split only where the leading pack takes it: an unpacked walk
        # stays behind a packed split that already fits one wave.
        if 1 in modes and spec.name == _sm100_bi_lookahead.NAME and any(_sm100_bi_lookahead.walk_domain(facts, p) for p in packs):
            walk_first = _sm100_bi_lookahead.walk_domain(facts, packs[0])
            modes = [m for mode in modes for m in (((2, 1) if walk_first else (1, 2)) if mode == 1 else (mode,))]
        # The SM100 D128 single-Q body leads a query shorter than its tile unpacked when the unpacked grid (one unit per
        # query head) still fits the SMs: packing then only removes CTAs.
        if owner in single_q and packs == [True, False] and facts.s_q < tile_m and facts.d_qk == facts.d_v == 128:
            launched = facts.b * facts.h_q * -(-facts.s_q // tile_m) * (chunks if splits[0] else 1)
            if launched <= (facts.device_sm_count or 132):
                packs = [False, True]
        # The SM90 D128 body's 128 x 128 placement leads a long D128 prefill: its tile is the faster prefill body.
        if owner is _sm90_bi and _sm90_bi.d128_domain(facts) and facts.s_q >= 128:
            knobs = SdpaFwdKnobs(sched_policy=scheds[0], tile_m=128, tile_n=128, cga=1, pack_gqa=False, split_kv=1)
            if mismatch(spec.capabilities, facts, knobs) is None:
                out.append(PlanConfig(engine_id, knobs))
        tile_ms = [tile_m]
        if owner is _sm120_bi:
            # The query tile does not reach the SM120 class's bits; it leads with the general prefill row's choice.
            tile_ms = [64, 128] if _sm120_prefers_tile_m_64(facts) else [128, 64]
        # The 2-Q placement leads with the CTA pair, as its non-BI body does at D128.
        cgas = [2, 1] if spec.name == _sm100_bi_multi_q.NAME else [2] if spec.name in (_sm100_bi_lookahead.NAME, _sm107_bi_lookahead.NAME) else [1]
        for mode in modes:
            for pack in packs:
                for sched in scheds:
                    for tm in [owner.query_tile(facts, SdpaFwdKnobs(pack_gqa=pack))] if spec.name == _sm100_bi_swap.NAME else tile_ms:
                        for cga in cgas:
                            # The swap-AB split folds its chunks inside the launch where the cluster form serves it, ahead of
                            # the two-launch form (the same bits, without the fixup launch), except past its grid budget.
                            for fold in folds if mode == 1 and spec.name in swap_names else (False,):
                                knobs = SdpaFwdKnobs(
                                    sched_policy=sched,
                                    tile_m=tm,
                                    tile_n=tile_n,
                                    cga=cga,
                                    pack_gqa=pack,
                                    split_kv=chunks if mode else 1,
                                    kv_chunk_split=mode or None,
                                    cluster_reduce=fold or None,
                                )
                                if mismatch(spec.capabilities, facts, knobs) is None:
                                    out.append(PlanConfig(engine_id, knobs))
    # A D64 decode-shaped unit leads with the quadrant placement: the single-Q body has one warp exponentiate every live
    # row, and the quadrant placement spreads those exponentials over the four softmax warps. Elsewhere the swap-AB
    # placement, which exponentiates and merges only the live rows, leads when a KV head's packed rows fit one unit and
    # either the grid is small (its split leads), or the head dim is 128 or 256 (the single-Q body and the lookahead pair
    # leave most of their 128-row tiles empty on a decode step). An unsplit D128 grid of fewer units than SMs over a long
    # cache is the exception: each unit streams its whole cache alone, and the single-Q body streams it faster -- by TMA;
    # over pages its warps gather one at a time it streams slower than the swap-AB placement, which keeps the lead. Where the
    # persistent walk leads the swap-AB plans it spreads every unit's live chunks over the SMs, so the exception lapses: the
    # placement cannot see the request lengths, and on a skewed batch the unsplit single-Q grid waits on its longest one.
    swap_ids = {offered.get(name) for name in swap_names} - {None}
    quad_ids = {offered.get(name) for name in (_sm100_bi_quad.NAME, _sm107_bi_quad.NAME)} - {None}
    # The engines' order is decided on the fused / one-chunk-per-CTA plans; the walk leads only within the swap-AB plans.
    lead = next((plan for plan in out if plan.engine_id in swap_ids and plan.knobs.kv_chunk_split != 2), None)
    swap_units = facts.b * (facts.h_kv if lead is not None and lead.knobs.pack_gqa else facts.h_q)
    walk_leads = next((plan.knobs.kv_chunk_split == 2 for plan in out if plan.engine_id in swap_ids), False)
    d128_long_partial_wave = (
        facts.d_qk == 128
        and not walk_leads
        and swap_units < (facts.device_sm_count or 132)
        and facts.s_kv > BI_SWAP_D128_PARTIAL_WAVE_MAX_KV
        and not _sm100_bi.warp_gathered(facts)
    )

    # Only a quadrant plan that keeps the GQA group leads: unpacked, it streams each KV head once per query head, which
    # loses to the packed single-Q plan once the group's rows pass the quadrant's 32.
    def quad_grouped(plan):
        return plan.engine_id in quad_ids and (facts.h_q == facts.h_kv or bool(plan.knobs.pack_gqa))

    # A short D64 split decode under cross-call PDL: the swap-AB split grid starts beside the previous call and walks only live
    # rows, which beats the quadrant placement while that grid stays within a couple of waves.
    d64_swap_split = (
        facts.d_qk == 64
        and lead is not None
        and bool(lead.knobs.kv_chunk_split)
        and facts.s_q * (facts.h_q // facts.h_kv) <= 8
        and swap_units * lead.knobs.split_kv <= BI_SWAP_D64_SPLIT_CTAS_PER_SM * (facts.device_sm_count or 132)
        # Over a couple of chunks the lead holds only with the swap-AB grid's early release.
        and (lead.knobs.split_kv >= BI_SWAP_D64_SPLIT_MIN_CHUNKS or _sm100_bi_swap.pdl_early_release(facts, lead.knobs))
    )
    quad_leads = not d64_swap_split and any(quad_grouped(plan) for plan in out)
    swap_leads = (
        not quad_leads
        and lead is not None
        # Split over a GQA group, it also leads with up to BI_SWAP_SPLIT_ROWS packed rows.
        and (
            facts.s_q * (facts.h_q // facts.h_kv) <= 8
            or (bool(lead.knobs.kv_chunk_split) and facts.h_q > facts.h_kv and facts.s_q * (facts.h_q // facts.h_kv) <= BI_SWAP_SPLIT_ROWS)
        )
        and (bool(lead.knobs.kv_chunk_split) or (facts.d_qk == 128 and not d128_long_partial_wave) or facts.d_qk == 256)
    )

    # The 2-Q placement, offered only for a D128 prefill (more than one 128-row tile of packed rows), leads it in the
    # prefill-optimized class, where O stays in TMEM. In the decode-optimized class it merges every 512-key chunk through
    # global memory, so it leads only over a grid wide enough to amortize that (bi_2q_decode_leads) and follows the
    # single-Q plans elsewhere.
    multi_q_id = offered.get(_sm100_bi_multi_q.NAME)

    def rank(plan):
        if plan.engine_id in quad_ids:
            return 0 if quad_leads and quad_grouped(plan) else (2 if quad_grouped(plan) else 3)
        if plan.engine_id in swap_ids:
            return 1 if swap_leads else 3
        if plan.engine_id == multi_q_id:
            return 1.5 if facts.bi_class == "prefill_optimized" or decode_2q else 2.5
        return 2

    out.sort(key=rank)
    return out if kind == "A" else out[:1]


def unsplit_sibling(facts) -> Tuple[EngineSpec, SdpaFwdKnobs]:
    """The plan an :func:`unbounded_override_split` device split runs its count-1 launches on: the cell's first unsplit set
    (the plan the graph ranks first without the split), resolved to its implementation."""
    policy = sm100_legacy_policy_spec()
    policy_facts = replace(facts, dynamic_scale=False, scale_t=None) if facts.dynamic_scale else facts
    by_name = {s.name: s for s in ENGINE_SPECS}
    for knobs in _knob_sets(policy, policy_facts, device_split=False):
        if (knobs.split_kv or 1) == 1:
            geometry = select_sm100_small_half_geometry(facts, knobs)
            spec, resolved = by_name[geometry.implementation], geometry.canonical_knobs(knobs)
            if mismatch(spec.capabilities, facts, resolved) is None:
                return spec, resolved
    raise ValueError("no unsplit plan serves this graph's count-1 launches")


def _recommend_sm100_implementation(kind, facts, offered, select_geometry, *, policy=None):
    """Retain the existing candidate budget/order, naming each actual body.

    The old row's policy domain generates pack/split and scheduler combinations.
    It is not an offered engine: each combination resolves to one explicit
    implementation before being returned, and its split model consumes the
    same selected geometry.
    """
    policy = sm100_legacy_policy_spec() if policy is None else policy
    # A runtime attn_scale and FP8 K/V descales are each implementation's admission (checked below on the real facts); the policy
    # only generates knobs.
    policy_facts = replace(facts, dynamic_scale=False, scale_t=None) if facts.dynamic_scale else facts
    if facts.kv_descale_k_t is not None or facts.kv_descale_v_t is not None:
        policy_facts = replace(policy_facts, kv_descale_k_t=None, kv_descale_v_t=None, kv_descale_token_head=False)
    if facts.kv_block_descale_k_t is not None:
        # NVFP4 K/V generates the knob sets of FP8 K/V (the same widen-into-the-half-ring pipeline); only the single-Q
        # body admits the real facts.
        from cudnn import data_type

        policy_facts = replace(
            policy_facts, kv_block_descale_k_t=None, kv_block_descale_v_t=None, kv_block_descale_v_swizzled=False, kv_dtype=data_type.FP8_E4M3
        )
    small_pages = facts.has_paged_kv and 0 < facts.page_size < 8
    if small_pages:
        # Pages below one TMA box: the policy generates the knob sets of 8-key pages; only implementations with a gather stage
        # (Capabilities.small_pages) admit the real facts below.
        policy_facts = replace(policy_facts, page_size=8)
    if mismatch(policy.capabilities, policy_facts) is not None:
        return []
    # Knob generation still sees a host runtime attn_scale (_sm100_short_q_split reads it); only the policy's admission drops it.
    # A device-resident one generates float-scale knobs: the policy row does not admit it, so carrying it would drop every split.
    host_scale = facts.dynamic_scale and not _device_scale(facts)
    knob_facts = replace(policy_facts, dynamic_scale=True, scale_t=facts.scale_t) if host_scale else policy_facts
    sets = (
        _knob_sets(policy, knob_facts, device_split=device_split_domain(policy.capabilities, facts)) if kind == "A" else [_fallback_knobs(policy, policy_facts)]
    )
    by_name = {s.name: s for s in ENGINE_SPECS}

    def resolve(knobs):
        if mismatch(policy.capabilities, policy_facts, knobs) is not None:
            if knobs.split_kv != 1 or launch_grid_mismatch(policy.capabilities, policy_facts, knobs) is None:
                return None
            knobs = next(
                (
                    lpt
                    for lpt in (replace(knobs, sched_policy=p) for p in (SCHED_LPT, SCHED_LPT_L2))
                    if mismatch(policy.capabilities, policy_facts, lpt) is None
                ),
                None,
            )
            if knobs is None:
                return None
        geometry = select_geometry(facts, knobs)
        engine_id = offered.get(geometry.implementation)
        if engine_id is None:
            return None
        resolved = geometry.canonical_knobs(knobs)
        if mismatch(by_name[geometry.implementation].capabilities, facts, resolved) is not None:
            return None
        if True in by_name[geometry.implementation].capabilities.cluster_reduces and fused_selected(facts, resolved, geometry.implementation):
            # Same set, same split; only the launch count differs. Honoured or never listed: the row re-checks the marked set.
            fused = replace(resolved, cluster_reduce=True)
            if mismatch(by_name[geometry.implementation].capabilities, facts, fused) is None:
                resolved = fused
        return PlanConfig(engine_id, resolved)

    out = []
    for knobs in sets:
        plan = resolve(knobs)
        if plan is None and small_pages and knobs.cga not in (None, 1):
            # Only one-CTA bodies gather small pages: a cluster's knob set falls back to its one-CTA twin.
            plan = resolve(replace(knobs, cga=1))
        if plan is not None and plan not in out:
            out.append(plan)
    return out


def _eligible(facts, offered: Dict[str, int]) -> Iterator[Tuple[int, EngineSpec]]:
    """(engine_id, spec) for each offered cell whose capability row admits ``facts``."""
    for spec in ENGINE_SPECS:
        engine_id = offered.get(spec.name)
        if engine_id is not None and mismatch(spec.capabilities, facts, None) is None:
            yield engine_id, spec


# ---------------------------------------------------------------------------
# recommend — the pure, backend-blind core (also the standalone entry point)
# ---------------------------------------------------------------------------


def recommend(kind: str, facts, offered: Dict[str, int]) -> List[PlanConfig]:
    """Ordered candidate plans for ``facts`` — no backend, no graph, no modes.

    ``kind`` is ``"A"`` (candidates worth timing, best guess first) or
    ``"FALLBACK"`` (least-demanding configs). Every returned entry carries a
    complete knob assignment validated through ``mismatch(caps, facts, knobs)``
    — honored-or-never-listed — and NO mode. Standalone callers (wrappers,
    autotuners) use this directly: build a ``SdpaGraphFacts``, pass the
    family's ``offered_ids()``, run or time the sets in order.

    If bias removes every A candidate, reuse validated FALLBACK candidates.
    This restores discovery without changing any existing nonempty list.
    """
    plans = _recommend(kind, facts, offered)
    if kind == "A" and not plans and facts.has_bias:
        plans = _recommend("FALLBACK", facts, offered)
    if _override_may_shorten_split(facts):
        # A dense split launches exactly the declared S_q and refuses a shorter run, except on an owner whose split binds the
        # live S_q; an explicitly built split stays legal.
        live_s_q = {offered[name] for name in LIVE_S_Q_SPLIT_OWNERS if name in offered}
        plans = [p for p in plans if (getattr(p.knobs, "split_kv", None) or 1) == 1 or p.engine_id in live_s_q]
    later = _sm80_later_part_plan(facts, offered)
    return [p for p in plans if p.engine_id not in {q.engine_id for q in later}] + later


def _override_may_shorten_split(facts) -> bool:
    """A dense graph with shape overrides declared at more than one query row: a run may use fewer rows than declared."""
    return bool(facts.shape_overrides and not facts.thd and facts.s_q > 1)


def _sm80_later_part_plan(facts, offered: Dict[str, int]) -> List[PlanConfig]:
    """The SM80 bodies compiled for a later part: one fallback entry, after every row written for the part."""
    for spec in ENGINE_SPECS:
        engine_id = offered.get(spec.name)
        if engine_id is None or spec.name != "sdpa_fwd_prefill_sm80_later_parts":
            continue
        if mismatch(spec.capabilities, facts, None) is not None:
            continue
        knobs = _fallback_knobs(spec, facts)
        if knobs.cga not in (None, 1):
            # These bodies run one CTA on every part; a part's own cluster rule does not apply to them.
            knobs = replace(knobs, cga=1)
        if mismatch(spec.capabilities, facts, knobs) is not None:
            knobs = next(
                (lpt for lpt in (replace(knobs, sched_policy=p) for p in (SCHED_LPT, SCHED_LPT_L2)) if mismatch(spec.capabilities, facts, lpt) is None), None
            )
        if knobs is not None:
            return [PlanConfig(engine_id, knobs)]
    return []


def _sm90_dense_override_plans(kind, facts, offered: Dict[str, int]) -> List[PlanConfig]:
    """The declaration's fixed-shape candidates, in their order, that a bounded SM90 owner serves: the policy row declines
    overrides, and a bounded dense plan launches its live tiles in NATURAL order."""
    fixed = _recommend_sm100_implementation(
        kind, replace(facts, shape_overrides=False), offered, select_sm90_geometry, policy=sm100_legacy_policy_spec("sdpa_fwd_prefill_sm90")
    )
    by_id = {engine_id: spec for spec in ENGINE_SPECS for name, engine_id in offered.items() if name == spec.name}
    out: List[PlanConfig] = []
    for plan in fixed:
        knobs = replace(plan.knobs, sched_policy=SCHED_NATURAL)
        bounded = PlanConfig(plan.engine_id, knobs)
        if bounded not in out and plan.engine_id in by_id and mismatch(by_id[plan.engine_id].capabilities, facts, knobs) is None:
            out.append(bounded)
    return out


def _sm90_override_plan(facts, offered: Dict[str, int]) -> List[PlanConfig]:
    """The SM90 multi-Q owner on its pinned 128-row tile, for a THD or dense graph with shape overrides: the SM90 policy row
    declines overrides, and this owner is the one SM90 body with an override executor."""
    from .kernels.sm90.d128_f16_multi_q import contract as d128

    engine_id = offered.get(d128.NAME)
    if engine_id is None or not (facts.shape_overrides and d128.in_domain(facts)):
        return []
    spec = next(s for s in ENGINE_SPECS if s.name == d128.NAME)
    knobs = d128.geometry(facts).canonical_knobs(_fallback_knobs(spec, facts))
    return [PlanConfig(engine_id, knobs)] if mismatch(spec.capabilities, facts, knobs) is None else []


def _sm80_override_plan(facts, offered: Dict[str, int]) -> List[PlanConfig]:
    """The SM80 K-prefetch body unsplit and unpacked in natural order, its tiles left to the adapter's shape rule, for a dense
    graph with shape overrides: the SM80 policy row declines overrides, and this body is the one SM80 body with an override
    executor."""
    from .kernels.sm80.f16_k_prefetch.contract import NAME

    engine_id = offered.get(NAME)
    if engine_id is None or not facts.shape_overrides or facts.thd:
        return []
    spec = next(s for s in ENGINE_SPECS if s.name == NAME)
    knobs = SdpaFwdKnobs(sched_policy=SCHED_NATURAL, pack_gqa=False, split_kv=1)
    return [PlanConfig(engine_id, knobs)] if mismatch(spec.capabilities, facts, knobs) is None else []


# The 128-wide swap-AB rendering streams half the D256 tile's bytes per KV tile: the decode-tile split model at this weight
# (study l3 split rule, pre-registered seen / holdout fit).
SM107_SHARED_SWAP_STREAM_BYTES = 0.5


def _sm107_shared_swap_plan(facts, offered: Dict[str, int]) -> Optional[PlanConfig]:
    """The leading plan for Rubin half D64 / D128 single-token decode on the SM100 swap-AB body's 128-wide rendering
    (``sm107/shared_f16_swap_ab/contract.py``), split by the decode-tile model, or None outside its measured domain: S_q 1,
    a page pool or a dense cache declared without per-batch lengths (a padded dense cache stays unsplit on this row), no
    sink. The body splits the window-narrowed range, so a window's tiles are what the split prices."""
    from .kernels.sm107.shared_f16_swap_ab import contract as owner

    if owner.NAME not in offered or facts.s_q != 1 or facts.has_sink or (facts.padded and not facts.has_paged_kv) or not facts.device_sm_count:
        return None
    group = facts.h_q // facts.h_kv if facts.h_kv > 0 and facts.h_q % facts.h_kv == 0 else 1
    split = choose_decode_tile_split_kv(
        units=facts.b * (facts.h_kv if group > 1 else facts.h_q),
        kv_tiles=_swa_kv_tiles(facts, token_span=facts.s_q, tile_n=128),
        sm_count=facts.device_sm_count,
        q_tile=owner.QUERY_TILE,
        launch_cost=0.0 if facts.cuda_graph_replay else _DECODE_TILE_SPLIT_LAUNCH_COST_CC107,
        device_cc=(10, 7),
        combine_grid=(facts.b, facts.h_q, facts.s_q),
        stream_bytes=SM107_SHARED_SWAP_STREAM_BYTES,
    )
    knobs = SdpaFwdKnobs(tile_m=owner.QUERY_TILE, tile_n=128, cga=1, sched_policy=0, pack_gqa=group > 1, split_kv=split)
    spec = next(s for s in ENGINE_SPECS if s.name == owner.NAME)
    return PlanConfig(offered[owner.NAME], knobs) if mismatch(spec.capabilities, facts, knobs) is None else None


def _recommend(kind: str, facts, offered: Dict[str, int]) -> List[PlanConfig]:
    """Generate and validate the requested mode before bias recovery."""
    from .kernels.sm107 import d512_half_contract as sm107_wide_half

    from .kernels.sm107 import shared_half_contract as sm107_half

    if facts.batch_invariant:
        return _recommend_batch_invariant(kind, facts, offered)
    if sm107_half.in_domain(facts):
        plans = _recommend_sm100_implementation(kind, facts, offered, select_sm107_half_geometry, policy=sm100_legacy_policy_spec(sm107_half.LEGACY_ROW))
        lead = _sm107_shared_swap_plan(facts, offered) if kind == "A" else None
        return [lead] + [p for p in plans if p != lead] if lead is not None else plans
    if sm107_wide_half.in_domain(facts):
        return _recommend_sm100_implementation(kind, facts, offered, select_sm107_d512_geometry, policy=sm100_legacy_policy_spec(sm107_wide_half.LEGACY_ROW))
    from .kernels.sm100.d256_f16_contract import in_pilot_domain

    if in_pilot_domain(facts):
        # Only the explicit D256 implementations admit this domain. Keep the
        # eligible-row contract test in sync before adding another owner here.
        return _recommend_sm100_implementation(kind, facts, offered, lambda f, k: select_sm100_d256_geometry(f, k.pack_gqa))
    from .kernels.sm100.d512_f16_contract import in_domain as in_wide_half_domain

    if in_wide_half_domain(facts):
        return _recommend_sm100_implementation(kind, facts, offered, select_sm100_d512_geometry)
    from .kernels.sm100.d192_half_contract import in_domain as in_d192_half_domain

    if in_d192_half_domain(facts):
        return _recommend_sm100_implementation(kind, facts, offered, select_sm100_d192_half_geometry)
    from .kernels.sm100.small_half_contract import in_domain as in_small_half_domain

    if in_small_half_domain(facts):
        return _recommend_sm100_implementation(kind, facts, offered, select_sm100_small_half_geometry)
    from .kernels.sm100.d512_fp8_role_split.contract import Geometry as Fp8D512Geometry, LEGACY_ROW as FP8_LEGACY_ROW, in_domain as in_d512_fp8_domain

    if in_d512_fp8_domain(facts):
        return _recommend_sm100_implementation(kind, facts, offered, lambda f, k: Fp8D512Geometry(), policy=sm100_legacy_policy_spec(FP8_LEGACY_ROW))
    from .kernels.sm100.d256_mxfp8_single_q.contract import Geometry as Mxfp8D256Geometry, LEGACY_ROW as MXFP8_LEGACY_ROW, in_domain as in_d256_mxfp8_domain

    from .kernels.sm100.d128_mxfp8_multi_q import contract as small_mxfp8
    from .kernels.sm100.d192_mxfp8_multi_q import contract as mid_mxfp8

    if small_mxfp8.in_domain(facts):
        return _recommend_sm100_implementation(
            kind, facts, offered, lambda f, k: small_mxfp8.Geometry(d_flavor=f.d_qk, cga=k.cga), policy=sm100_legacy_policy_spec(MXFP8_LEGACY_ROW)
        )
    if mid_mxfp8.in_domain(facts):
        return _recommend_sm100_implementation(
            kind, facts, offered, lambda f, k: mid_mxfp8.Geometry(cga=k.cga), policy=sm100_legacy_policy_spec(MXFP8_LEGACY_ROW)
        )
    if in_d256_mxfp8_domain(facts):
        return _recommend_sm100_implementation(kind, facts, offered, lambda f, k: Mxfp8D256Geometry(), policy=sm100_legacy_policy_spec(MXFP8_LEGACY_ROW))
    from .kernels.sm107.small_fp8_contract import in_domain as in_sm107_small_fp8

    if in_sm107_small_fp8(facts):
        return _recommend_sm100_implementation(
            kind, facts, offered, select_sm107_small_fp8_geometry, policy=sm100_legacy_policy_spec("sdpa_fwd_prefill_sm107_fp8")
        )
    from .kernels.sm107.d192_fp8_multi_q import contract as sm107_d192_fp8
    from .kernels.sm107.d256_fp8_single_q import contract as sm107_d256_fp8

    if sm107_d192_fp8.in_domain(facts):
        return _recommend_sm100_implementation(
            kind, facts, offered, lambda f, k: sm107_d192_fp8.Geometry(cga=k.cga), policy=sm100_legacy_policy_spec(sm107_d192_fp8.LEGACY_ROW)
        )
    if sm107_d256_fp8.in_domain(facts):
        return _recommend_sm100_implementation(kind, facts, offered, select_sm107_d256_fp8_geometry, policy=sm100_legacy_policy_spec(sm107_d256_fp8.LEGACY_ROW))
    from .kernels.sm107.d512_fp8_role_split import contract as sm107_d512_fp8

    if sm107_d512_fp8.in_domain(facts):
        return _recommend_sm100_implementation(
            kind, facts, offered, lambda f, k: sm107_d512_fp8.Geometry(), policy=sm100_legacy_policy_spec(sm107_d512_fp8.LEGACY_ROW)
        )
    from .kernels.sm100 import d512_mxfp8_contract as d512_mxfp8

    if d512_mxfp8.in_domain(facts):
        # The SWA band and SPLIT_KV name the body: retained P for exact top-left SWA of one KV tile, unsplit.
        return _recommend_sm100_implementation(kind, facts, offered, d512_mxfp8.select_geometry, policy=sm100_legacy_policy_spec(d512_mxfp8.LEGACY_ROW))
    from .kernels.sm107 import mxfp8_contract as sm107_mxfp8

    if sm107_mxfp8.in_domain(facts):
        # The head shape names the body; the row's policy keeps the candidate order and budget.
        return _recommend_sm100_implementation(kind, facts, offered, sm107_mxfp8.select_geometry, policy=sm100_legacy_policy_spec(sm107_mxfp8.LEGACY_ROW))
    from .kernels.sm100.d256_fp8_single_q.contract import in_domain as in_d256_fp8_domain

    if in_d256_fp8_domain(facts):
        return _recommend_sm100_implementation(kind, facts, offered, select_sm100_d256_fp8_geometry, policy=sm100_legacy_policy_spec(FP8_LEGACY_ROW))
    from .kernels.sm100.d192_fp8_multi_q.contract import Geometry as Fp8D192Geometry, in_domain as in_d192_fp8_domain

    if in_d192_fp8_domain(facts):
        return _recommend_sm100_implementation(kind, facts, offered, lambda f, k: Fp8D192Geometry(cga=k.cga), policy=sm100_legacy_policy_spec(FP8_LEGACY_ROW))
    from .kernels.sm100.small_fp8_contract import in_domain as in_small_fp8_domain

    if in_small_fp8_domain(facts):
        return _recommend_sm100_implementation(kind, facts, offered, select_sm100_small_fp8_geometry, policy=sm100_legacy_policy_spec(FP8_LEGACY_ROW))

    from .kernels.sm120.d512_f16_paired.contract import Geometry as Sm120PairedGeometry, LEGACY_ROW as SM120_LEGACY_ROW, in_domain as in_sm120_paired_domain

    if in_sm120_paired_domain(facts):
        return _recommend_sm100_implementation(kind, facts, offered, lambda f, k: Sm120PairedGeometry(), policy=sm100_legacy_policy_spec(SM120_LEGACY_ROW))
    from .kernels.sm120.d512_fp8_paired import contract as fp8_wide
    from .kernels.sm120.d512_mxfp8_paired import contract as mxfp8_wide

    for wide in (fp8_wide, mxfp8_wide):
        if wide.in_domain(facts):
            return _recommend_sm100_implementation(kind, facts, offered, lambda f, k, g=wide.Geometry: g(), policy=sm100_legacy_policy_spec(wide.LEGACY_ROW))
    from .kernels.sm120 import quantized_general_contract as sm120_quant_general

    owner = sm120_quant_general.owner(facts)
    if owner is not None:
        legacy = sm120_quant_general.explicit_geometry(owner, None).lowering_row_name
        return _recommend_sm100_implementation(kind, facts, offered, sm120_quant_general.select_geometry, policy=sm100_legacy_policy_spec(legacy))
    from .kernels.sm80 import half_flavor_contract as sm80_half

    if sm80_half.in_domain(facts):
        plans = _recommend_sm100_implementation(kind, facts, offered, sm80_half.select_geometry, policy=sm100_legacy_policy_spec(sm80_half.LEGACY_ROW))
        return plans or _sm80_override_plan(facts, offered)
    from .kernels.sm120 import half_exact_contract as sm120_half

    if sm120_half.in_domain(facts):
        # TILE_M names the body: the decode tile (16 / 32), else the all-compute D256 or general tile (64 / 128).
        return _recommend_sm100_implementation(kind, facts, offered, sm120_half.select_geometry, policy=sm100_legacy_policy_spec(sm120_half.LEGACY_ROW))
    if facts.device_cc == (9, 0) and not (facts.is_fp8 or facts.is_mxfp8 or facts.is_backward):
        plans = _recommend_sm100_implementation(kind, facts, offered, select_sm90_geometry, policy=sm100_legacy_policy_spec("sdpa_fwd_prefill_sm90"))
        if not plans and facts.shape_overrides and not facts.thd:
            plans = _sm90_dense_override_plans(kind, facts, offered)
            plans += [p for p in _sm90_override_plan(facts, offered) if p not in plans]
        return plans or _sm90_override_plan(facts, offered)
    out: List[PlanConfig] = []
    for engine_id, spec in _eligible(facts, offered):
        caps = spec.capabilities
        sets = _knob_sets(spec, facts) if kind == "A" else [_fallback_knobs(spec, facts)]
        for knobs in sets:
            if mismatch(caps, facts, knobs) is not None:
                if knobs.split_kv != 1 or launch_grid_mismatch(caps, facts, knobs) is None:
                    continue
                # Past 65535 heads or batch the NATURAL grid cannot launch; the flat LPT grid serves the same set (#1573).
                knobs = next((lpt for lpt in (replace(knobs, sched_policy=p) for p in (SCHED_LPT, SCHED_LPT_L2)) if mismatch(caps, facts, lpt) is None), None)
            if knobs is not None and PlanConfig(engine_id, knobs) not in out:
                out.append(PlanConfig(engine_id, knobs))
    return out


class PlannedLaunch(NamedTuple):
    """The launch of the first plan :func:`recommend` proposes, which the default dispatch runs when FROST leads."""

    implementation: str
    tile_m: Optional[int]
    tile_n: Optional[int]
    pack_g: int  # query heads one tile packs per KV head (1 = unpacked)
    split_kv: int
    ctas: int
    waves: float  # ctas / device_sm_count


_PLANNED = threading.local()


def _launch_of(facts, spec: Optional[EngineSpec], knobs) -> Optional[PlannedLaunch]:
    if spec is None or not isinstance(knobs, SdpaFwdKnobs) or not facts.device_sm_count or not facts.h_kv:
        return None
    split = knobs.split_kv or 1
    # The heads one packed tile holds, as the engine packs them (a partial pack when the ratio overflows the tile).
    pack_g = _pack_gqa_group(spec.capabilities, facts, knobs.tile_m, knobs.pack_gqa, split) or 1
    shape = _split_launch(spec.capabilities, facts, knobs.tile_m, knobs.tile_n, knobs.cga, pack_g, split_kv=split)
    ctas = shape.q_tiles * shape.heads_q * facts.b * split * shape.ctas_per_tile
    return PlannedLaunch(spec.capabilities.implementation or spec.name, knobs.tile_m, knobs.tile_n, pack_g, split, ctas, ctas / facts.device_sm_count)


def planned_plan(facts) -> Optional[Tuple[Optional[EngineSpec], object]]:
    """``(spec, knobs)`` of the first FROST plan for ``facts`` (``spec`` None when no engine spec owns it), or None where FROST
    proposes none: the plan :func:`holding_plan` holds for ``facts``, else :func:`recommend`'s first (kept per thread for the same
    facts object). Placement reads the plan here so it runs ``recommend`` once per graph."""
    held = getattr(_PLANNED, "held", None)
    if held is not None and held[0] is facts:
        return held[1]
    cached = getattr(_PLANNED, "default", None)
    if cached is not None and cached[0] is facts:
        return cached[1]
    from cudnn.engines.manifest import MANIFEST

    offered = next(f for f in MANIFEST if f.name == "frost_sdpa_fwd").offered_ids()
    plans = recommend("A", facts, offered)
    plan = None
    if plans:
        plan = (next((s for s in ENGINE_SPECS if offered.get(s.name) == plans[0].engine_id), None), plans[0].knobs)
    _PLANNED.default = (facts, plan)
    return plan


def planned_launch(facts, spec: Optional[EngineSpec] = None, knobs=None) -> Optional[PlannedLaunch]:
    """The launch of the first FROST plan for ``facts`` (:func:`planned_plan`), or None where FROST proposes none. ``spec`` /
    ``knobs`` name the plan when the caller already holds it. Its CTA count is :func:`_split_launch`'s, the launch model the
    split chooser prices."""
    if spec is None or knobs is None:
        plan = planned_plan(facts)
        if plan is None:
            return None
        spec, knobs = plan
    return _launch_of(facts, spec, knobs)


@contextlib.contextmanager
def holding_plan(facts, spec: EngineSpec, knobs):
    """While open, :func:`planned_plan` answers ``facts`` with this plan (``propose``'s own first plan, handed to placement)
    instead of running :func:`recommend`; the previous holding is restored on exit."""
    previous = getattr(_PLANNED, "held", None)
    _PLANNED.held = (facts, (spec, knobs))
    try:
        yield
    finally:
        _PLANNED.held = previous


def propose(kind: str, facts, offered: Dict[str, int]) -> List[PlanConfig]:
    """The manifest hook: :func:`recommend`'s proposals with the backend's block
    placed per the measured shard (:func:`placement.place`) — ours first where
    FROST is timed ahead of the backend, the backend's block first where it is
    not. ``CUDNN_FRONTEND_ENABLE_FROST_ENGINES`` set means the caller asked for
    FROST (the ``cudnn_oss`` benchmark lane, the FROST suites): ours lead
    everywhere. Recovered bias candidates trail every backend mode by default.
    An empty proposal list stays empty — nothing to place."""
    ours = recommend(kind, facts, offered)
    if not ours or facts.batch_invariant:
        # A BATCH_INVARIANT graph has no backend competitor to place against.
        return ours
    from cudnn.engines.heuristics import BACKEND, LAST_RESORT
    from cudnn.engines.manifest import opt_in_engines_enabled

    from .placement import LEAD, TRAIL_ONLY_ROWS, place

    if opt_in_engines_enabled():
        return ours + [BACKEND]
    if kind == "A" and facts.has_bias and not _recommend("A", facts, offered):
        # Recovered FALLBACK plans: existing placement studies do not qualify
        # them, so preserve the backend default across all modes.
        return [BACKEND, LAST_RESORT] + ours
    spec_of = {offered[s.name]: s for s in ENGINE_SPECS if s.name in offered}
    # A trail-only row still leads where a generated placement_table entry says so.
    last = [p for p in ours if p.engine_id in spec_of and spec_of[p.engine_id].name in TRAIL_ONLY_ROWS and place(spec_of[p.engine_id], facts) != LEAD]
    rest = [p for p in ours if p not in last]
    if not rest:
        return [BACKEND, LAST_RESORT] + last

    def _position(plan: PlanConfig) -> str:
        spec = spec_of[plan.engine_id]
        return place(spec, facts, plan.knobs) if spec.capabilities.implementation else place(spec, facts)

    if _position(rest[0]) != LEAD:
        placed = [BACKEND] + rest
    else:
        leading, trailing = [rest[0]], []
        for plan in rest[1:]:
            (leading if _position(plan) == LEAD else trailing).append(plan)
        placed = leading + [BACKEND] + trailing
    return placed + [LAST_RESORT] + last if last else placed


# Mode blocks, the delegating entry, dedup, the mode strip: placement bookkeeping
# that happens once for every family in ``engines/heuristics._assemble``.
