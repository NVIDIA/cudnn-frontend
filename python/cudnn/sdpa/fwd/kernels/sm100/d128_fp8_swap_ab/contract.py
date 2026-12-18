# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT

"""Identity of the small-head FP8 swap_ab implementation."""

from dataclasses import dataclass, replace
from typing import Optional, Tuple

from cudnn import data_type
from cudnn.sdpa.fwd.config_fp8_decode_common import TemplateParamsDecode
from ..small_fp8_contract import in_domain
from ..fp8_flavor_contract import padded_shape
from ..d256_f16_swap_ab.contract import d128_live_columns

NAME = "sdpa_fwd_sm100_d128_fp8_swap_ab"
TEMPLATE_NAME = "decode_d128_fp8"
KERNEL_FILE = "sm100/d128_fp8_swap_ab/kernel.py"
LEGACY_ROW = "sdpa_fwd_prefill_sm100_fp8"
# PackGQA packs the whole group when it fits the Q tile; the rows past (tile // G) * G stay dead.
PACK_GQA_REQUIRES_DIVISIBLE = False

# The in-launch reduction of the split partials (the engine's CLUSTER_K_REDUCE knob; kernel.py compile(cluster_combine=True)):
# one unit's chunks form one thread-block cluster and reduce with the separate pass's lean group, which holds 8 splits.
CLUSTER_REDUCE_SPLITS = (2, 8)
# The compute capabilities the form has run on. Another part of the line stays declined until a device run exists for it.
CLUSTER_REDUCE_VERIFIED_CCS = ((10, 0),)
# The form's head widths: whole warps of the epilogue (its range guard sits in front of a warp-collective load).
CLUSTER_REDUCE_WIDTH_STEP = 32


def cluster_reduce_decline(
    *, device_cc, d_shape, split_kv, q_rows, live_columns, d_v=None, thd=False, has_sink=False, stats_log2=False, half_o=True, has_amax=False, use_pdl=False
):
    """Why ``CLUSTER_K_REDUCE=1`` is not served for this FP8 swap-AB plan, or None.

    The one statement of the form's domain, read by the engine row (:func:`mismatch`) and the standalone adapter's support
    check. ``q_rows`` is the plan's tokens times the heads one tile packs, ``live_columns`` the tile's live Q columns and
    ``half_o`` whether O is stored in a half type. A graph outside it keeps its two-launch and unsplit plans."""
    lo, hi = CLUSTER_REDUCE_SPLITS
    if tuple(device_cc) not in CLUSTER_REDUCE_VERIFIED_CCS:
        return "CLUSTER_K_REDUCE=1 on the FP8 swap-AB tile is verified on compute capability 10.0 only; it is unverified on this device"
    if tuple(d_shape) != (128, 128):
        return "CLUSTER_K_REDUCE=1 is implemented on the D128 FP8 swap-AB rendering"
    if not lo <= split_kv <= hi:
        return f"CLUSTER_K_REDUCE=1 needs {lo} to {hi} KV chunks (SPLIT_KV) in one thread-block cluster"
    if q_rows > live_columns:
        return "CLUSTER_K_REDUCE=1 is implemented for one token unit per head group (tokens x packed heads within the live Q columns)"
    if d_v is not None and d_v % CLUSTER_REDUCE_WIDTH_STEP:
        return f"CLUSTER_K_REDUCE=1 is implemented for head widths that are multiples of {CLUSTER_REDUCE_WIDTH_STEP}"
    if thd or has_sink or stats_log2 or not half_o or has_amax:
        return "CLUSTER_K_REDUCE=1 does not carry a sink, base-2 Stats, ragged queries, an FP8 output or Amax; " "the separate reduction pass folds those"
    if use_pdl:
        return "CLUSTER_K_REDUCE=1 has no programmatic-dependent-launch form"
    return None


@dataclass(frozen=True)
class Geometry:
    d_flavor: int = 128
    implementation: str = NAME
    template: str = TEMPLATE_NAME
    kernel_file: str = KERNEL_FILE
    lowering_row_name: str = LEGACY_ROW
    query_tile: int = 16
    cga: int = 1
    cluster_m: int = 1
    cta_group: int = 1
    decode_q_tile: int = 16
    pack_gqa_requires_divisible: bool = PACK_GQA_REQUIRES_DIVISIBLE
    live_columns: int = 8
    # The plan's programmatic-dependent-launch form (the tile and its split combine), read by the lowering.
    use_pdl: bool = False
    # Release the dependent grid after the prologue when the launched grid fits this many CTAs (0: at grid exit).
    pdl_release_ctas: int = 0

    def canonical_knobs(self, knobs):
        return replace(
            knobs,
            tile_m=self.query_tile,
            tile_n=128 if knobs.tile_n is None else knobs.tile_n,
            cga=self.cga,
            sched_policy=0,
            pack_gqa=False if knobs.pack_gqa is None else knobs.pack_gqa,
            split_kv=1 if knobs.split_kv is None else knobs.split_kv,
            swap_ab=None,
        )

    def configure_params(self, params):
        values = vars(params) | dict(
            d_flavor=self.d_flavor,
            cta_mma=1,
            dual_kv_stream=False,
            decode_q_tile=self.decode_q_tile,
            decode_head_dim=128,
            decode_live_columns=self.live_columns,
            decode_pdl_release_ctas=self.pdl_release_ctas,
        )
        return TemplateParamsDecode(**values)


# Parts where paged D64 runs nine to thirty-two packed rows on sixteen-column groups (measured on cc 10.0 only).
D64_WIDE_CCS = ((10, 0),)


def _group(facts, knobs) -> int:
    return facts.h_q // facts.h_kv if knobs is not None and knobs.pack_gqa and facts.h_kv else 1


def d64_paged_max_rows(device_cc, group: int) -> int:
    """Most packed S_q x G rows one paged D64 swap-AB unit holds: 32 for a group dividing 8 on ``D64_WIDE_CCS``, else 8."""
    return 32 if tuple(device_cc) in D64_WIDE_CCS and 0 < group and 8 % group == 0 else 8


def d64_columns(rows: int, group: int, device_cc, tile_m=None) -> Tuple[int, int]:
    """(MMA columns, live columns per sixteen-column group) of a paged D64 unit of ``rows`` packed rows: two full groups for 17
    to 32 rows unless TILE_M is 16 (any other TILE_M, a policy knob set's, is not a request for this body), one full group for
    9 to 16, else eight live columns."""
    wide = d64_paged_max_rows(device_cc, group) == 32
    if wide and 16 < rows <= 32 and tile_m != 16:
        return 32, 16
    return 16, 16 if wide and 8 < rows <= 16 else 8


def _d64_columns(facts, knobs) -> Optional[Tuple[int, int]]:
    if padded_shape(facts) != (64, 64) or not facts.has_paged_kv:
        return None
    group = _group(facts, knobs)
    return d64_columns(facts.s_q * group, group, facts.device_cc, None if knobs is None else knobs.tile_m)


def live_columns(facts, knobs) -> int:
    """Live softmax columns per sixteen-column group: eight, or sixteen for a paged D128 unit of nine to sixteen packed rows
    (d128_live_columns) and a paged D64 unit past eight rows (d64_columns)."""
    if not facts.has_paged_kv:
        return 8
    d64 = _d64_columns(facts, knobs)
    if d64 is not None:
        return d64[1]
    return d128_live_columns(facts.s_q, _group(facts, knobs), facts.device_cc) or 8


def geometry(facts, knobs) -> "Geometry":
    tile = (_d64_columns(facts, knobs) or (16,))[0]
    return Geometry(d_flavor=padded_shape(facts)[0], live_columns=live_columns(facts, knobs), query_tile=tile, decode_q_tile=tile)


def mismatch(facts, knobs):
    if not in_domain(facts):
        return "swap-AB requires per-tensor FP8 covered by D64/D128 on SM100/SM103"
    if facts.thd or not (0 < facts.b <= 65535):
        return "swap-AB requires dense queries and batch in [1, 65535]"
    if facts.o_block_scale or facts.dtype_o not in (data_type.FP8_E4M3, data_type.FP8_E5M2, data_type.HALF, data_type.BFLOAT16):
        return "swap-AB requires scalar half or FP8 output"
    if facts.softmax_precision not in (None, data_type.FLOAT) or facts.attn_scale_prefolded:
        return "swap-AB requires FP32 softmax without pre-folded attention scale"
    if facts.has_epilogue_gate or facts.has_bias or facts.has_kv_mask or facts.has_score_max or facts.has_score_sum_exp:
        return "swap-AB does not carry extra score or output epilogues"
    if facts.h_kv <= 0 or facts.h_q <= 0 or facts.h_q % facts.h_kv:
        return "swap-AB requires an integral Q/KV head ratio"
    if knobs is not None:
        if knobs.cga not in (None, 1) or knobs.tile_n not in (None, 128):
            return "swap-AB requires TILE_N=128 and TILE_CGA_M=1"
        if knobs.tile_m not in (None, 16) and not (knobs.tile_m == 32 and (_d64_columns(facts, knobs) or (16,))[0] == 32):
            return "swap-AB requires TILE_M=16 (32 for 17 to 32 packed paged D64 rows on SM100)"
    group = facts.h_q // facts.h_kv if knobs is not None and knobs.pack_gqa else 1
    if group > 16:
        return "swap-AB packs a whole group into sixteen live softmax columns"
    if facts.has_paged_kv and facts.device_cc != (10, 0) and not (facts.device_cc == (10, 3) and padded_shape(facts) == (64, 64)):
        return "paged swap-AB requires SM100 (paged D64 also SM103)"
    if padded_shape(facts) == (64, 64) and facts.has_paged_kv:
        if not (0 < facts.s_q <= 4 * (8 // group)):
            return "D64 swap-AB supports at most four eight-column token units"
    elif not (
        0 < facts.s_q * group <= 8 or (facts.has_paged_kv and padded_shape(facts) == (128, 128) and d128_live_columns(facts.s_q, group, facts.device_cc))
    ):
        return "swap-AB requires every live query row in eight columns (sixteen for paged D128 on SM100)"
    if knobs is not None and knobs.cluster_reduce:
        return cluster_reduce_decline(
            device_cc=facts.device_cc,
            d_shape=padded_shape(facts),
            split_kv=knobs.split_kv or 1,
            q_rows=facts.s_q * group,
            live_columns=live_columns(facts, knobs),
            d_v=facts.d_v,
            thd=facts.thd,
            has_sink=facts.has_sink,
            stats_log2=facts.has_stats_log2,
            half_o=facts.dtype_o in (data_type.HALF, data_type.BFLOAT16),
            has_amax=facts.amax_o_t is not None,
        )
    return None


def pdl_fields(facts, knobs, live_columns: int) -> dict:
    """The lowering's PDL fields: the tile and its split combine launch with PDL unless opted out, a split sink folds in combine
    entries without a PDL form, or the plan reduces its partials inside the launch (CLUSTER_K_REDUCE has no PDL form). The tile releases its dependent after the prologue only when the grid it is LAUNCHED with fits one wave
    of SMs (checked in the kernel: a plan's batch can exceed the graph's), else at exit. A graph whose grid is wider than one wave
    takes PDL only where that is faster: SM100, and SM107 when each CTA streams at most PDL_WIDE_KEYS keys."""
    from cudnn.frost.pdl import graph_pdl_default

    heads_per_tile = facts.h_q // facts.h_kv if knobs.pack_gqa else 1
    q_box_tokens = max(1, live_columns // heads_per_tile)
    split = knobs.split_kv or 1
    ctas = facts.b * (facts.h_q // heads_per_tile) * -(-facts.s_q // q_box_tokens) * split
    one_wave = ctas <= (facts.device_sm_count or 0)
    wide_ok = facts.device_cc == (10, 0) or (facts.device_cc == (10, 7) and -(-facts.s_kv // split) <= PDL_WIDE_KEYS)
    use_pdl = graph_pdl_default() and not facts.has_sink and not knobs.cluster_reduce and (one_wave or wide_ok)
    return dict(use_pdl=use_pdl, pdl_release_ctas=(facts.device_sm_count or 0) if use_pdl else 0)


PDL_WIDE_KEYS = 2048
