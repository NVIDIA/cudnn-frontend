# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Rubin (SM107) half D64/D128 decode on the SM100 swap-AB body's 128-wide rendering, compiled for ``sm_107a``.

Dense queries over dense or paged K/V, at most eight live query rows per unit (``S_q`` times the packed group), the
16-column tile with eight live columns, one CTA per (batch, KV-head unit, split). D64 rides the same 128-wide tile: TMA
zero-fills the missing columns and the epilogue stores the graph's ``d_v`` columns only.
"""

from dataclasses import dataclass

from cudnn import data_type
from ...sm100.d256_f16_contract import SWAP_AB, D256Geometry
from ..half_flavor_contract import padded_shape
from ..shared_half_contract import LEGACY_ROW

NAME = "sdpa_fwd_sm107_shared_swap_ab"
D_SHAPES = ((64, 64), (128, 128))
QUERY_TILE = 16
LIVE_COLUMNS = 8


def live_rows(facts, knobs) -> int:
    group = facts.h_q // facts.h_kv if knobs is not None and knobs.pack_gqa and facts.h_kv > 0 else 1
    return facts.s_q * group


def mismatch(facts, knobs):
    if facts.device_cc != (10, 7) or facts.dtype not in (data_type.HALF, data_type.BFLOAT16) or not facts.uniform_dtype:
        return "requires SM107 and same-dtype FP16/BF16 Q/K/V"
    if facts.invalid or facts.is_backward or facts.is_fp8 or facts.is_mxfp8 or facts.batch_invariant:
        return "requires an ordinary half forward graph"
    if padded_shape(facts) not in D_SHAPES:
        return "the 128-wide swap-AB rendering serves D64 and D128"
    if facts.thd or facts.attn_scale_prefolded or facts.has_epilogue_gate:
        return "the swap-AB rendering has dense queries, applies the scale in-kernel and has no gate seams"
    if facts.has_bias or facts.has_kv_mask or facts.has_score_max or facts.has_score_sum_exp:
        return "the swap-AB rendering has no bias, KV-mask or score-output stores"
    if facts.h_kv <= 0 or facts.h_q <= 0 or facts.h_q % facts.h_kv:
        return "requires positive heads and an integral Q/KV head ratio"
    if knobs is not None:
        if knobs.cga not in (None, 1) or knobs.sched_policy not in (None, 0) or knobs.cluster_reduce:
            return "the swap-AB rendering runs one CTA on the direct grid, with the split reduced by the separate pass"
        if knobs.tile_m not in (None, QUERY_TILE) or knobs.tile_n not in (None, 128):
            return "the swap-AB rendering requires TILE_M=16 and TILE_N=128"
    if not 0 < live_rows(facts, knobs) <= LIVE_COLUMNS:
        return "the swap-AB rendering serves at most eight live query rows per unit"
    return None


@dataclass(frozen=True)
class Geometry(D256Geometry):
    lowering_row_name: str = LEGACY_ROW


def geometry():
    return Geometry(SWAP_AB, QUERY_TILE, head_dim=128, live_columns=LIVE_COLUMNS, early_q=True)


def lower(spec, facts, knobs, *, lower_impl, knob_type):
    g = geometry()
    return lower_impl(spec, facts, g.canonical_knobs(knobs or knob_type()), selected_kernel=g)
