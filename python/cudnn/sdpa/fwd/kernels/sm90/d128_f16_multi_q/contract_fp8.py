# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SM90 per-tensor FP8 identity of the multi-Q body: exact D64, D128 or D256, E4M3 / E5M2 Q/K/V, dense uniform lengths."""

from dataclasses import dataclass

from cudnn import data_type
from cudnn.frost.tile_dsl.constants import SCHED_LPT, SCHED_LPT_L2, SCHED_NATURAL

from .contract import Geometry, KERNEL_FILE, LEGACY_ROW, TEMPLATE_NAME

NAME = "sdpa_fwd_sm90_d128_fp8"
# Every KV tile of every head pair (config_sm90.FP8_KV_TILES has them per pair).
KV_TILES = (64, 128, 256)


def in_domain(facts):
    return (
        facts.device_cc == (9, 0)
        and (facts.d_qk, facts.d_v) in ((64, 64), (128, 128), (256, 256))
        and facts.is_fp8
        and not (facts.invalid or facts.is_backward or facts.is_mxfp8)
        and facts.dtype in (data_type.FP8_E4M3, data_type.FP8_E5M2)
    )


@dataclass(frozen=True)
class Fp8Geometry(Geometry):
    implementation: str = NAME
    template: str = TEMPLATE_NAME
    kernel_file: str = KERNEL_FILE
    lowering_row_name: str = LEGACY_ROW


def _fp8_o(facts):
    return facts.dtype_o in (data_type.FP8_E4M3, data_type.FP8_E5M2)


def page_fits(tile, page_size):
    """A paged tile loads whole pages or whole-page parts: the page divides the tile or the tile divides the page."""
    return not page_size or tile % page_size == 0 or page_size % tile == 0


def kv_tiles(facts):
    """The KV tiles this graph builds at: D64 / D128 any of their two; D256 128 only with an FP8 O (staged in Q's rows);
    paged, only tiles its page fits."""
    from cudnn.sdpa.fwd.config_sm90 import FP8_KV_TILES

    tiles = FP8_KV_TILES[(facts.d_qk, facts.d_v)]
    tiles = tiles if facts.d_qk != 256 or _fp8_o(facts) else tuple(t for t in tiles if t != 128)
    return tuple(t for t in tiles if page_fits(t, facts.page_size if facts.has_paged_kv else 0))


# D128 dense causal KV lengths bounding the scheduling ladder: at most SHORT the launch is small enough that NATURAL
# leads; from LONG the 256-key tile and LPT_L2 lead at every group size.
CAUSAL_SHORT_SKV = 1024
CAUSAL_LONG_SKV = 8192


def d128_kv_tile(causal, thd, s_kv, page_size=0):
    """D128: a full band leads on 256-key tiles, a causal band on 128 (its diagonal wastes less) until the walk is long."""
    return 128 if (causal and (thd or s_kv < CAUSAL_LONG_SKV)) or not page_fits(256, page_size) else 256


def default_kv_tile(facts):
    # D64 and D256: the widest tile that fits.
    if facts.d_qk == 128:
        return d128_kv_tile(facts.causal, facts.thd, facts.s_kv, facts.page_size if facts.has_paged_kv else 0)
    return max(kv_tiles(facts))


def lead_sched(causal, thd, d_qk, s_kv, h_q, h_kv):
    """The lead scheduling policy. THD walks its live units in natural order; a D128 dense causal band takes LPT_L2
    except a short walk (NATURAL) and mid-length GQA (LPT)."""
    if not causal or thd:
        return SCHED_NATURAL
    if d_qk != 128:
        return SCHED_LPT
    if s_kv <= CAUSAL_SHORT_SKV:
        return SCHED_NATURAL
    return SCHED_LPT_L2 if s_kv >= CAUSAL_LONG_SKV or h_q == h_kv else SCHED_LPT


def default_sched(facts):
    return lead_sched(facts.causal, facts.thd, facts.d_qk, facts.s_kv, facts.h_q, facts.h_kv)


def geometry(facts, knobs=None) -> Fp8Geometry:
    pinned = getattr(knobs, "tile_n", None) if knobs is not None else None
    return Fp8Geometry(kv_tile=pinned if pinned in kv_tiles(facts) else default_kv_tile(facts), flavor=(facts.d_qk, facts.d_v))


def mismatch(facts, knobs):
    if not in_domain(facts):
        return "requires exact D64, D128 or D256 per-tensor FP8 (E4M3 / E5M2) on SM90"
    if knobs is not None:
        if knobs.tile_m not in (None, 128) or knobs.tile_n not in (None, *kv_tiles(facts)):
            return f"SM90 sdpa_fwd_sm90_d128_fp8 requires TILE_M=128 and TILE_N in {kv_tiles(facts)} for this graph"
        if knobs.cga not in (None, 1):
            return "SM90 sdpa_fwd_sm90_d128_fp8 requires one-CTA clusters"
        if facts.thd and knobs.sched_policy not in (None, SCHED_NATURAL):
            return "SM90 sdpa_fwd_sm90_d128_fp8 walks THD in natural order"
    return None


def declaration_mismatch(facts):
    from cudnn.sdpa.fwd.config_sm90 import fp8_graph_decline

    return fp8_graph_decline(facts)
