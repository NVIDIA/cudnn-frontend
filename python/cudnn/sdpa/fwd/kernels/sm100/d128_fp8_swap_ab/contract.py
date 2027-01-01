# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT

"""Identity of the per-tensor FP8 swap_ab implementation (D64, D128 and paged D256)."""

from dataclasses import dataclass, replace
from typing import Optional, Tuple

from cudnn import data_type
from cudnn.sdpa.fwd.config_fp8_decode_common import TemplateParamsDecode
from ..small_fp8_contract import in_domain
from ..fp8_flavor_contract import padded_shape
from ..d256_fp8_single_q.contract import in_domain as in_d256_domain

NAME = "sdpa_fwd_sm100_d128_fp8_swap_ab"
TEMPLATE_NAME = "decode_d128_fp8"
KERNEL_FILE = "sm100/d128_fp8_swap_ab/kernel.py"
LEGACY_ROW = "sdpa_fwd_prefill_sm100_fp8"
# PackGQA packs the whole group when it fits the Q tile; the rows past (tile // G) * G stay dead.
PACK_GQA_REQUIRES_DIVISIBLE = False

# The in-launch reduction of the split partials (the engine's CLUSTER_K_REDUCE knob; kernel.py compile(cluster_combine=True)):
# one unit's chunks form one thread-block cluster and reduce with the separate pass's lean group, which holds 8 splits.
# Sixteen chunks run as one non-portable cluster.
CLUSTER_REDUCE_SPLITS = (2, 16)
# The compute capabilities the form has run on. Another part of the line stays declined until a device run exists for it.
CLUSTER_REDUCE_VERIFIED_CCS = ((10, 0), (10, 3), (10, 7))
# The parts whose paged D128 decode takes this tile past eight rows (d128_live_columns, d128_wide).
PAGED_D128_CCS = ((10, 0), (10, 3), (10, 7))
# The parts whose paged D256 decode runs on this tile's D256 flavor (d256_tile).
PAGED_D256_CCS = ((10, 0), (10, 3), (10, 7))
# Packed rows the D256 flavor's widest unit holds: the 64-row body's S, O and P would need 576 tensor-memory columns at D256.
D256_MAX_ROWS = 32
# The form's head widths: whole warps of the epilogue (its range guard sits in front of a warp-collective load).
CLUSTER_REDUCE_WIDTH_STEP = 32


def cluster_reduce_decline(*, device_cc, d_shape, split_kv, d_v=None, thd=False, has_sink=False, stats_log2=False, half_o=True, has_amax=False):
    """Why ``CLUSTER_K_REDUCE=1`` is not served for this FP8 swap-AB plan, or None.

    The one statement of the form's domain, read by the engine row (:func:`mismatch`) and the standalone adapter's support
    check. ``half_o`` says whether O is stored in a half type. Every tile of the D64, D128 and D256 flavors (:func:`d64_columns`,
    :func:`d128_tile`, :func:`d256_tile`) serves the form; every token unit of a head group folds its own cluster, and the form keeps the plan's
    programmatic-dependent launch. A graph outside it keeps its two-launch and unsplit plans."""
    lo, hi = CLUSTER_REDUCE_SPLITS
    if tuple(device_cc) not in CLUSTER_REDUCE_VERIFIED_CCS:
        return "CLUSTER_K_REDUCE=1 on the FP8 swap-AB tile is verified on compute capability 10.0, 10.3 and 10.7 only; it is unverified on this device"
    if tuple(d_shape) not in ((64, 64), (128, 128), (256, 256)):
        return "CLUSTER_K_REDUCE=1 is implemented on the D64, D128 and D256 FP8 swap-AB flavors"
    if not lo <= split_kv <= hi:
        return f"CLUSTER_K_REDUCE=1 needs {lo} to {hi} KV chunks (SPLIT_KV) in one thread-block cluster"
    if d_v is not None and d_v % CLUSTER_REDUCE_WIDTH_STEP:
        return f"CLUSTER_K_REDUCE=1 is implemented for head widths that are multiples of {CLUSTER_REDUCE_WIDTH_STEP}"
    if thd or has_sink or stats_log2 or not half_o or has_amax:
        return "CLUSTER_K_REDUCE=1 does not carry a sink, base-2 Stats, ragged queries, an FP8 output or Amax; " "the separate reduction pass folds those"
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
    # CTAs per SM the unit is built for (d128_wide_resident_ctas, d256_resident_ctas; 0 = the tile's default).
    resident_ctas: int = 0
    # The 64-row body's CTAs are persistent (persist_fields).
    persist: bool = False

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
            decode_head_dim=256 if self.d_flavor == 256 else 128,
            decode_live_columns=self.live_columns,
            decode_pdl_release_ctas=self.pdl_release_ctas,
            decode_resident_ctas=self.resident_ctas,
            decode_persist=int(self.persist),
        )
        return TemplateParamsDecode(**values)


# Parts where paged D64 runs nine to thirty-two packed rows on sixteen-column groups.
D64_WIDE_CCS = ((10, 0), (10, 3))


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


def d128_live_columns(s_q: int, group: int, device_cc) -> int:
    """The paged D128 unit's live Q columns for ``s_q`` tokens of ``group`` packed heads, or 0 where this tile does not serve
    them: eight up to eight rows, sixteen for nine to sixteen rows on ``PAGED_D128_CCS``. Any group fits: the Q box holds
    the unit's whole groups and the rows past them stay dead."""
    rows = s_q * group
    if 0 < rows <= 8:
        return 8
    return 16 if rows <= 16 and tuple(device_cc) in PAGED_D128_CCS else 0


def d128_wide(rows: int, group: int, device_cc) -> bool:
    """Whether the paged D128 tile serves ``rows`` packed rows of ``group`` heads past sixteen rows (:func:`d128_tile` picks the
    unit)."""
    return tuple(device_cc) in PAGED_D128_CCS and 16 < rows and 0 < group <= 16


def d128_launch_units(b: int, h_q: int, group: int, s_q: int, q_tile: int) -> int:
    """CTAs per KV chunk of a launch of the tile: batch x unit heads (``h_q // group``) x token units of ``q_tile // group``
    tokens (one where a unit holds every token)."""
    group = max(int(group), 1)
    return int(b) * (int(h_q) // group) * -(-int(s_q) // max(1, int(q_tile) // group))


def d128_wide_resident_ctas(q_tile: int, units: Optional[int], split: int, sm_count: Optional[int]) -> int:
    """CTAs per SM a 32-column unit is built for: one, with the whole SM's shared memory for a deeper K / V ring, when the
    launch's ``units`` CTAs per chunk (:func:`d128_launch_units`) times ``split`` fit one per SM; else two. Other tiles keep
    their default (0). The residency changes neither the arithmetic nor the stored bytes."""
    if q_tile != 32:
        return 0
    split = max(int(split), 1)
    return 1 if bool(units and sm_count) and units * split <= sm_count else 2


def d256_resident_ctas(q_tile: int, units: Optional[int], split: int, sm_count: Optional[int]) -> int:
    """CTAs per SM a unit of the D256 flavor is built for: one, with six K / V stages, while the launch's ``units`` CTAs per
    chunk (:func:`d128_launch_units`) times ``split`` fit one per SM; past that a 16-column unit is built for two, with three
    stages each, which overlaps one CTA's prologue and epilogue with the other's stream. Two 32-column units do not fit an SM's
    shared memory. The residency changes neither the arithmetic nor the stored bytes."""
    split = max(int(split), 1)
    return 2 if q_tile == 16 and bool(units and sm_count) and units * split > sm_count else 1


def d128_tile(rows: int, group: int, device_cc, tile_m: Optional[int] = None) -> Optional[Tuple[int, int]]:
    """(MMA columns, live columns per sixteen-column group) of the paged D128 unit for ``rows`` packed rows of ``group`` heads, or
    None where this tile does not serve them. The tile follows the rows alone, never the batch, so a sequence's bytes do not
    depend on its batch at a fixed split.

    Up to sixteen rows: the sixteen-column tile (:func:`d128_live_columns`); 17-32 rows the 32-column unit; 33-64 rows the
    64-row body (Q rows on the MMA's M); past 64 rows token units of ``32 // group`` tokens on the 32-column tile. An explicit
    ``tile_m`` (TILE_M) picks among the tiles that serve the rows instead: 16 or 32 past sixteen rows (token units past a unit's
    columns) and 64 for 33-64 rows; None for any other."""
    live = d128_live_columns(rows // max(group, 1), group, device_cc) if 0 < rows <= 16 else 0
    if live:
        return (16, live) if tile_m in (None, 16) else None
    if not d128_wide(rows, group, device_cc):
        return None
    if tile_m is not None:
        return (tile_m, 16) if tile_m in (16, 32) or (tile_m == 64 and 32 < rows <= 64) else None
    return (64, 16) if 32 < rows <= 64 else (32, 16)


def d256_tile(rows: int, group: int, device_cc, tile_m: Optional[int] = None) -> Optional[Tuple[int, int]]:
    """(MMA columns, live columns per sixteen-column group) of the paged D256 unit for ``rows`` packed rows of ``group`` heads, or
    None where this tile does not serve them: eight live columns up to eight rows, sixteen for nine to sixteen rows, and the
    32-column unit for 17 to ``D256_MAX_ROWS`` rows. As with :func:`d128_tile`, the tile follows the rows alone. An explicit
    ``tile_m`` (TILE_M) picks among the tiles that serve the rows instead: 16 at any row count (token units of the sixteen-column
    tile past sixteen rows) and 32 past sixteen rows; None for any other."""
    if tuple(device_cc) not in PAGED_D256_CCS or not (0 < group <= 16 and 0 < rows <= D256_MAX_ROWS):
        return None
    if rows <= 16:
        return (16, 8 if rows <= 8 else 16) if tile_m in (None, 16) else None
    if tile_m is not None:
        return (tile_m, 16) if tile_m in (16, 32) else None
    return (32, 16)


def _unit_columns(facts, knobs) -> Optional[Tuple[int, int]]:
    """(MMA columns, live columns per group) of a paged D64 unit, of a paged D128 unit past sixteen rows, or of a paged D256
    unit; None otherwise."""
    if not facts.has_paged_kv:
        return None
    group = _group(facts, knobs)
    # A candidate of the 128-row family carries its own TILE_M: only a swap-AB width is a tile request.
    tile_m = knobs.tile_m if knobs is not None and knobs.tile_m in (16, 32, 64) else None
    if padded_shape(facts) == (256, 256):
        return d256_tile(facts.s_q * group, group, facts.device_cc, tile_m)
    if padded_shape(facts) == (128, 128):
        rows = facts.s_q * group
        if rows <= 16:
            return None
        return d128_tile(rows, group, facts.device_cc, tile_m)
    if padded_shape(facts) != (64, 64):
        return None
    return d64_columns(facts.s_q * group, group, facts.device_cc, None if knobs is None else knobs.tile_m)


def live_columns(facts, knobs) -> int:
    """Live softmax columns per sixteen-column group: eight, or sixteen for a paged D128 unit of nine to sixteen packed rows
    (d128_live_columns), a paged D64 unit past eight rows (d64_columns) and a paged D256 unit past eight rows (d256_tile)."""
    if not facts.has_paged_kv:
        return 8
    columns = _unit_columns(facts, knobs)
    if columns is not None:
        return columns[1]
    return d128_live_columns(facts.s_q, _group(facts, knobs), facts.device_cc) or 8


def geometry(facts, knobs, kind=None) -> "Geometry":
    """The tile, live columns and residency of the plan for ``facts`` under ``knobs``, as a ``kind`` (an architecture's
    Geometry; this contract's by default)."""
    tile = (_unit_columns(facts, knobs) or (16,))[0]
    resident = 0
    if padded_shape(facts) in ((128, 128), (256, 256)):
        split = (knobs.split_kv if knobs is not None else None) or 1
        units = d128_launch_units(facts.b, facts.h_q, _group(facts, knobs), facts.s_q, tile)
        rule = d256_resident_ctas if padded_shape(facts) == (256, 256) else d128_wide_resident_ctas
        resident = rule(tile, units, split, facts.device_sm_count)
    return (kind or Geometry)(
        d_flavor=padded_shape(facts)[0], live_columns=live_columns(facts, knobs), query_tile=tile, decode_q_tile=tile, resident_ctas=resident
    )


def mismatch(facts, knobs):
    if not (in_domain(facts) or in_d256_domain(facts)):
        return "swap-AB requires per-tensor FP8 covered by D64/D128/D256 on SM100/SM103"
    return unit_mismatch(facts, knobs)


def unit_mismatch(facts, knobs):
    """Why the tile does not serve ``facts`` under ``knobs`` inside an architecture's domain, or None: the graph semantics it
    carries, the requested tile, the packed rows a unit holds and the in-launch reduction's domain. The SM100 / SM103 contract
    (:func:`mismatch`) and the SM107 one share it."""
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
        if knobs.tile_m is not None and (_unit_columns(facts, knobs) or (16,))[0] != knobs.tile_m:
            return "swap-AB takes TILE_M=16 up to sixteen packed rows; past them on paged D128 16 or 32, or 64 for 33-64 rows, and on paged D256 16 or 32 (D64: d64_columns)"
    group = facts.h_q // facts.h_kv if knobs is not None and knobs.pack_gqa else 1
    if group > 16:
        return "swap-AB packs a whole group into sixteen live softmax columns"
    if facts.has_paged_kv and facts.device_cc not in PAGED_D128_CCS:
        return "paged swap-AB requires SM100, SM103 or SM107"
    if padded_shape(facts) == (256, 256):
        if not facts.has_paged_kv:
            return "D256 FP8 swap-AB serves paged K/V"
        if d256_tile(facts.s_q * group, group, facts.device_cc) is None:
            return f"D256 FP8 swap-AB holds at most {D256_MAX_ROWS} packed query rows in a unit"
    elif padded_shape(facts) == (64, 64) and facts.has_paged_kv:
        if not (0 < facts.s_q <= 4 * (8 // group)):
            return "D64 swap-AB supports at most four eight-column token units"
    elif not (
        0 < facts.s_q * group <= 8
        or (facts.has_paged_kv and padded_shape(facts) == (128, 128) and d128_live_columns(facts.s_q, group, facts.device_cc))
        or (facts.has_paged_kv and padded_shape(facts) == (128, 128) and d128_wide(facts.s_q * group, group, facts.device_cc))
    ):
        return "swap-AB requires every live query row in eight columns (paged D128: d128_tile)"
    if knobs is not None and knobs.cluster_reduce:
        return cluster_reduce_decline(
            device_cc=facts.device_cc,
            d_shape=padded_shape(facts),
            split_kv=knobs.split_kv or 1,
            d_v=facts.d_v,
            thd=facts.thd,
            has_sink=facts.has_sink,
            stats_log2=facts.has_stats_log2,
            half_o=facts.dtype_o in (data_type.HALF, data_type.BFLOAT16),
            has_amax=facts.amax_o_t is not None,
        )
    return None


def pdl_fields(facts, knobs, live_columns: int) -> dict:
    """The lowering's PDL fields: the tile and its split combine (or its in-launch reduction) launch with PDL unless opted out,
    or a split sink folds in combine entries without a PDL form. The tile releases its dependent after the prologue only when
    the grid it is LAUNCHED with fits one wave
    of SMs (checked in the kernel: a plan's batch can exceed the graph's), else at exit. A graph whose grid is wider than one wave
    takes PDL only where that is faster: SM100, and SM107 when each CTA streams at most PDL_WIDE_KEYS keys. A one-wave D256
    launch runs one CTA per SM, so a dependent grid released after the prologue runs on the SMs the launch leaves idle. That
    pays while each CTA streams at most PDL_WIDE_KEYS keys and slows a longer stream, so a D256 plan whose CTAs stream more
    releases at grid exit."""
    from cudnn.frost.pdl import graph_pdl_default

    heads_per_tile = facts.h_q // facts.h_kv if knobs.pack_gqa else 1
    q_box_tokens = max(1, live_columns // heads_per_tile)
    split = knobs.split_kv or 1
    ctas = facts.b * (facts.h_q // heads_per_tile) * -(-facts.s_q // q_box_tokens) * split
    one_wave = ctas <= (facts.device_sm_count or 0)
    wide_ok = facts.device_cc == (10, 0) or (facts.device_cc == (10, 7) and -(-facts.s_kv // split) <= PDL_WIDE_KEYS)
    use_pdl = graph_pdl_default() and not facts.has_sink and (one_wave or wide_ok)
    early = use_pdl and (padded_shape(facts) != (256, 256) or -(-facts.s_kv // split) <= PDL_WIDE_KEYS)
    return dict(use_pdl=use_pdl, pdl_release_ctas=(facts.device_sm_count or 0) if early else 0)


# The most keys each CTA streams (the declared s_kv over the split) at which PDL still pays where it is conditional: an SM107
# grid wider than one wave takes PDL, and a one-wave D256 launch releases its dependent grid after the prologue (pdl_fields).
PDL_WIDE_KEYS = 2048


# The 64-row body persists when its grid runs more than PERSIST_WAVES waves of one-CTA-per-SM units, each of at most
# PERSIST_MAX_TILES KV tiles.
PERSIST_WAVES = 2
PERSIST_MAX_TILES = 16


def persist_fields(facts, knobs, geometry) -> dict:
    """Whether the 64-row body's CTAs are persistent: each runs its launch unit, then the units cluster launch control hands it,
    so the next unit's loads overlap the current unit's epilogue and no CTA is relaunched. The body holds one CTA per SM, so
    this pays when the grid runs more than PERSIST_WAVES waves of the device's SMs and each unit is short (at most
    PERSIST_MAX_TILES KV tiles of the declared length). The cluster-launch-control path costs every launch, whether or not it
    requests a unit, so other grids, the in-launch reduction (whose cluster runs its launch unit only) and the 16- and 32-column
    tiles build without it."""
    if geometry.decode_q_tile != 64 or knobs.cluster_reduce or not facts.device_sm_count:
        return dict(persist=False)
    split = knobs.split_kv or 1
    group = facts.h_q // facts.h_kv if knobs.pack_gqa else 1
    ctas = d128_launch_units(facts.b, facts.h_q, group, facts.s_q, geometry.decode_q_tile) * split
    unit_tiles = -(-facts.s_kv // (split * 128))
    return dict(persist=ctas > PERSIST_WAVES * facts.device_sm_count and unit_tiles <= PERSIST_MAX_TILES)
