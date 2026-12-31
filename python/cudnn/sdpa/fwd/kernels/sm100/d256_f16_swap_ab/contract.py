# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The swap-AB body's public identity and local geometry contract."""

from cudnn.sdpa.fwd.config_common import pack_gqa_supported
from ..half_flavor_contract import padded_shape

NAME = "sdpa_fwd_sm100_d256_swap_ab"
TEMPLATE_NAME = "decode_d256_f16"
KERNEL_FILE = "sm100/d256_f16_swap_ab/kernel.py"
QUERY_TILES = (16, 32)
CGA = 1

# The in-launch reduction of the split partials (the engine's CLUSTER_K_REDUCE knob; kernel.py compile(cluster_combine=True)).
# One unit's chunks form one thread-block cluster (non-portable past 8) and reduce with the separate pass's lean group
# (G_LEAN_SMALL up to 8 splits, G_S up to 16).
CLUSTER_REDUCE_SPLITS = (2, 16)
CLUSTER_REDUCE_QUERY_TILE = 16
CLUSTER_REDUCE_D_SHAPES = ((256, 256), (128, 128))
# The form's head widths: whole warps of the epilogue (its range guard sits in front of a warp-collective load).
CLUSTER_REDUCE_WIDTH_STEP = 32
# The compute capabilities the form has run on. Another part of the line stays declined until a device run exists for it.
CLUSTER_REDUCE_VERIFIED_CCS = ((10, 0),)
# The D128 rendering has also run on cc 10.3.
CLUSTER_REDUCE_D128_VERIFIED_CCS = ((10, 0), (10, 3))


# The batch-invariant class's in-launch fold (kernel._bi_fold_quad, the ordered fixup's sequence): one portable thread-block cluster
# of one-chunk CTAs. It carries the sink, the Stats base and the padded-Q trim itself.
BI_FOLD_SPLITS = (2, 8)
BI_FOLD_VERIFIED_CCS = ((10, 0), (10, 7))


def bi_cluster_fold_decline(*, device_cc, split_kv, kv_chunk_split, d_v, gathered, o_matches_qkv=True, low_bit_kv=False, o_scale=False):
    """Why ``CLUSTER_K_REDUCE=1`` is not served on the batch-invariant swap-AB placement, or None. Read by the class's rows
    (``batch_invariant.placement_mismatch``), the standalone adapter and the heuristics' proposal."""
    lo, hi = BI_FOLD_SPLITS
    if tuple(device_cc or ()) not in BI_FOLD_VERIFIED_CCS:
        return "CLUSTER_K_REDUCE=1 on the batch-invariant class is verified on compute capability 10.0 and 10.7 only"
    if kv_chunk_split != 1:
        return "CLUSTER_K_REDUCE=1 on the batch-invariant class folds the one-chunk-per-CTA split (KV_CHUNK_SPLIT=1)"
    if not lo <= split_kv <= hi:
        return f"CLUSTER_K_REDUCE=1 on the batch-invariant class needs {lo} to {hi} KV chunks in one thread-block cluster"
    if d_v % CLUSTER_REDUCE_WIDTH_STEP:
        return f"CLUSTER_K_REDUCE=1 is implemented for head widths that are multiples of {CLUSTER_REDUCE_WIDTH_STEP}"
    if gathered:
        return "CLUSTER_K_REDUCE=1 on the batch-invariant class keeps the ordered fixup over gathered pages (1, 2 or 4 keys)"
    if not o_matches_qkv:
        return "CLUSTER_K_REDUCE=1 stores O in the Q/K/V half type"
    if low_bit_kv or o_scale:
        # The fold rounds acc * inv with no descale_v; FP8 K/V keep the scaled fixup.
        return "CLUSTER_K_REDUCE=1 on the batch-invariant class folds half K/V without descale_v; FP8 K/V keep the two-launch split"
    return None


# Where sixteen live D128 columns beat the single-Q tile: on cc 10.3 one-KV-head launches lost 4-7 %.
D128_LIVE16_CCS = ((10, 0),)
# Where sixteen live D128 columns run only when the caller states it (``live16``): on cc 10.3 a default plan takes them only in
# the in-launch reduce, where the two-launch 16-column tile trails the single-Q tile.
D128_LIVE16_FUSED_CCS = ((10, 3),)


def d512_live_columns(s_q: int, group: int) -> int:
    """The D512 envelope's live Q columns for ``s_q`` tokens of ``group`` packed heads (8 or 16), or 0 where it does not serve
    them: one 16-row tile, whose three 64 KiB half-width K/V slots leave no shared memory for a wider one."""
    rows = s_q * group
    return 8 if 0 < rows <= 8 else 16 if rows <= 16 else 0


def d512_decline(facts, group: int):
    """Why the D512 envelope does not serve this graph, or None: paged K/V of whole TMA boxes, outside the batch-invariant
    class, without per-key or score-output stores."""
    if (facts.d_qk, facts.d_v) != (512, 512):
        return "D512 half swap-AB serves exact D512/V512"
    from cudnn import data_type

    if facts.dtype not in (data_type.HALF, data_type.BFLOAT16) or facts.is_fp8 or facts.is_mxfp8 or not facts.uniform_dtype:
        return "D512 half swap-AB serves matching FP16/BF16 Q/K/V/O"
    if tuple(facts.device_cc or ()) != (10, 0):
        return "D512 half swap-AB is measured on compute capability 10.0 only"
    if not facts.has_paged_kv or facts.page_size < 8:
        return "D512 half swap-AB requires paged K/V with pages of at least 8 keys"
    if facts.batch_invariant:
        return "D512 half swap-AB has no batch-invariant form"
    if facts.has_bias or facts.has_kv_mask or facts.has_score_max or facts.has_score_sum_exp:
        return "D512 half swap-AB has no bias, KV-mask or score-output stores"
    if not d512_live_columns(facts.s_q, group):
        return "D512 half swap-AB serves at most sixteen packed query rows"
    if 16 % group:
        return "D512 half swap-AB packs a KV-head group that divides its 16-row tile"
    # Batch rides gridDim.y (CUDA cap 65535); past it the role-split body's flat LPT grid serves the graph.
    if facts.b > 65535:
        return "D512 half swap-AB launches batch on gridDim.y, at most 65535"
    return None


# D192 / V128 rides the D256 envelope at its real widths (TMA zero-fills K / Q past 192, the epilogue stores d_v columns) up to
# this many packed query rows: two token units of the 32-column tile. Past it the multi-Q body is faster.
D192_MAX_ROWS = 64
# The measured MTP range. Longer query blocks at G <= 2 fit the rows but stream the full KV range once per 32-column token unit.
D192_MAX_S_Q = 8
# Single-token D192 decode leads the backend once the launch streams this much KV (b * h_kv * s_kv, s_kv the declared maximum);
# below it the launch-bound backend decode is as fast or faster.
D192_DECODE_MIN_KV_WORK = 131072


def d192_kv_work(facts) -> int:
    """Keys the launch streams across all KV heads: b * h_kv * s_kv (s_kv the declared maximum)."""
    return int(facts.b) * int(facts.h_kv) * int(facts.s_kv)


def d192_rows(s_q: int, group: int) -> int:
    """Query rows one (KV head, batch) unit carries: the packed group's, or one head's at group 1."""
    return int(s_q) * max(1, int(group))


def d192_query_tile(s_q: int, group: int) -> int:
    """The swap-AB Q tile for D192 / V128 rows: 16 up to 16 rows, else 32 (in token units)."""
    return 16 if d192_rows(s_q, group) <= 16 else 32


def d192_decline(facts, group: int):
    """Why the D256 envelope does not serve this D192 / V128 graph with ``group`` packed heads (1 = unpacked), or None: exact
    D192 / V128 half Q/K/V/O on cc 10.0 / 10.3, MTP (2 <= s_q <= ``D192_MAX_S_Q``) or single-token decode from
    ``D192_DECODE_MIN_KV_WORK`` keys of KV work (:func:`d192_kv_work`), dense queries over paged K/V of at least 16-key pages, unmasked or bottom-right causal, a whole group per unit (unpacked only at MHA) of a size dividing 128 (the
    groups the D192 policy packs) within ``D192_MAX_ROWS`` rows."""
    from cudnn import data_type

    if (facts.d_qk, facts.d_v) != (192, 128):
        return "D192 half swap-AB serves exact D192/V128"
    if tuple(facts.device_cc or ()) not in ((10, 0), (10, 3)):
        return "D192 half swap-AB is measured on compute capability 10.0 and 10.3"
    if facts.dtype not in (data_type.HALF, data_type.BFLOAT16) or facts.is_fp8 or facts.is_mxfp8 or not facts.uniform_dtype or facts.batch_invariant:
        return "D192 half swap-AB serves matching FP16/BF16 Q/K/V/O outside the batch-invariant class"
    if not 1 <= facts.s_q <= D192_MAX_S_Q:
        return f"D192 half swap-AB serves decode and MTP query blocks (s_q <= {D192_MAX_S_Q})"
    if facts.s_q == 1 and d192_kv_work(facts) < D192_DECODE_MIN_KV_WORK:
        return f"D192 half swap-AB serves single-token decode from {D192_DECODE_MIN_KV_WORK} keys of KV work (b * h_kv * s_kv)"
    if facts.thd or not facts.has_paged_kv or facts.page_size < 16:
        return "D192 half swap-AB requires dense queries over paged K/V with pages of at least 16 keys"
    if not ((facts.causal and facts.bottom_right) or (not facts.causal and facts.right_bound is None)) or facts.window_left is not None:
        return "D192 half swap-AB serves unmasked or bottom-right causal graphs without a window"
    if facts.has_sink or facts.right_band_widening or facts.has_bias or facts.has_kv_mask or facts.has_score_max or facts.has_score_sum_exp:
        return "D192 half swap-AB has no sink, band widening, bias, KV-mask or score-output stores"
    if facts.has_epilogue_gate or facts.attn_scale_prefolded:
        return "D192 half swap-AB has no epilogue gate and applies the scale in-kernel"
    full = facts.h_q // facts.h_kv if facts.h_kv > 0 and facts.h_q % facts.h_kv == 0 else 0
    if not full or group not in (1, full) or (group == 1 and full > 1):
        return "D192 half swap-AB packs the whole KV-head group (unpacked only when every query head has its own KV head)"
    if 128 % full:
        # The D192 policy proposes only unpacked sets for these groups, so a pinned swap-AB plan would run untested tail rows.
        return "D192 half swap-AB packs only groups that divide 128"
    if full > 32 or d192_rows(facts.s_q, group) > D192_MAX_ROWS:
        return f"D192 half swap-AB serves at most {D192_MAX_ROWS} packed query rows of a group of at most 32 heads"
    return None


def d128_live_columns(s_q: int, group: int, device_cc, live16: bool = False) -> int:
    """The D128 envelope's live Q columns for ``s_q`` tokens of ``group`` packed heads, or 0 where it does not serve them: up
    to eight rows on two four-warp softmax groups; nine to sixteen on one, for a group that divides the 16-row tile, on
    ``D128_LIVE16_CCS``, and on ``D128_LIVE16_FUSED_CCS`` where the caller asks for them (``live16``). Other groups past eight
    rows keep the single-Q tile, which packs them whole (``engines.pack_gqa_requires_divisible``)."""
    rows = s_q * group
    if 0 < rows <= 8:
        return 8
    cc = tuple(device_cc)
    return 16 if rows <= 16 and 16 % group == 0 and (cc in D128_LIVE16_CCS or (live16 and cc in D128_LIVE16_FUSED_CCS)) else 0


def cluster_reduce_decline(
    *, device_cc, d_shape, tile, split_kv, q_rows=None, d_v=None, thd=False, has_sink=False, stats_log2=False, gated=False, o_matches_qkv=True, use_pdl=False
):
    """Why ``CLUSTER_K_REDUCE=1`` is not served for this plan, or None.

    The one statement of the form's domain: the engine row (:func:`mismatch`), the heuristics' proposal and the standalone
    adapter's support check all read it, so a set the heuristics mark is a set the row admits and the adapter builds.
    ``d_shape`` is the kernel flavor the graph rides, ``tile`` the Q tile, ``q_rows`` the plan's tokens times the heads one
    tile packs and ``d_v`` the head width of O (None = not stated), ``o_matches_qkv`` whether O is stored in the Q/K/V half
    type. A graph outside it keeps its two-launch and unsplit plans; only the request is declined."""
    lo, hi = CLUSTER_REDUCE_SPLITS
    verified = CLUSTER_REDUCE_D128_VERIFIED_CCS if tuple(d_shape) == (128, 128) else CLUSTER_REDUCE_VERIFIED_CCS
    if tuple(device_cc) not in verified:
        return "CLUSTER_K_REDUCE=1 is verified on compute capability 10.0 (and 10.3 for D128) only; it is unverified on this device"
    if tuple(d_shape) not in CLUSTER_REDUCE_D_SHAPES or tile != CLUSTER_REDUCE_QUERY_TILE:
        return "CLUSTER_K_REDUCE=1 is implemented on the 16-column D256 and the paged D128 swap-AB renderings"
    if not lo <= split_kv <= hi:
        return f"CLUSTER_K_REDUCE=1 needs {lo} to {hi} KV chunks (SPLIT_KV) in one thread-block cluster"
    if q_rows is not None and q_rows > tile:
        return "CLUSTER_K_REDUCE=1 is implemented for one token unit per head group (tokens x packed heads within TILE_M)"
    if d_v is not None and d_v % CLUSTER_REDUCE_WIDTH_STEP:
        return f"CLUSTER_K_REDUCE=1 is implemented for head widths that are multiples of {CLUSTER_REDUCE_WIDTH_STEP}"
    if thd or has_sink or stats_log2 or gated or not o_matches_qkv:
        return (
            "CLUSTER_K_REDUCE=1 does not carry a sink, base-2 Stats, ragged queries, an epilogue gate or a quantized output; "
            "the separate reduction pass folds those"
        )
    if use_pdl:
        return "CLUSTER_K_REDUCE=1 has no programmatic-dependent-launch form"
    return None


def mismatch(facts, knobs):
    tile = QUERY_TILES[0] if knobs is None or knobs.tile_m is None else knobs.tile_m
    if facts.thd:
        return "the D256 swap-AB implementation requires dense queries; THD uses lookahead"
    if tile not in QUERY_TILES:
        return "D256 swap-AB TILE_M (N_Q) must be 16 or 32"
    if facts.h_kv <= 0 or facts.h_q <= 0 or facts.h_q % facts.h_kv:
        return "D256 swap-AB requires positive heads and an integral Q/KV head ratio"
    group = facts.h_q // facts.h_kv if knobs is not None and knobs.pack_gqa else 1
    if padded_shape(facts) == (128, 128):
        if not facts.has_paged_kv or tile != 16 or not d128_live_columns(facts.s_q, group, facts.device_cc, live16=True):
            return "D128 half swap-AB requires paged KV, TILE_M=16 and at most eight live Q columns (sixteen for a group dividing the tile)"
        if facts.has_bias or facts.has_kv_mask or facts.has_score_max or facts.has_score_sum_exp:
            return "D128 half swap-AB has no bias, KV-mask or score-output stores"
    if padded_shape(facts) == (512, 512):
        if tile != 16:
            return "D512 half swap-AB requires TILE_M=16"
        reason = d512_decline(facts, group)
        if reason is not None:
            return reason
    if padded_shape(facts) == (192, 128):
        if knobs is None:
            # Graph admission: D192 always packs the whole group, on the tile that holds its rows.
            group = facts.h_q // facts.h_kv
            tile = d192_query_tile(facts.s_q, group)
        reason = d192_decline(facts, group)
        if reason is not None:
            return reason
    if group > tile:
        return "D256 swap-AB packs a whole KV-head group, which must fit TILE_M (N_Q)"
    # The D128 rendering packs any whole group within its live columns; dead columns are tail rows.
    if knobs is not None and knobs.pack_gqa and padded_shape(facts) == (256, 256) and not pack_gqa_supported(facts.h_q, facts.h_kv, partial=True):
        return "D256 swap-AB retains the SM100 half PackGQA head-ratio domain"
    if knobs is not None and knobs.sched_policy not in (None, 0):
        return "D256 swap-AB has the direct grid only (SCHED_POLICY=0)"
    if knobs is not None and knobs.cluster_reduce:
        return cluster_reduce_decline(
            device_cc=facts.device_cc,
            d_shape=padded_shape(facts),
            tile=tile,
            split_kv=knobs.split_kv or 1,
            q_rows=facts.s_q * group,
            d_v=facts.d_v,
            thd=facts.thd,
            has_sink=facts.has_sink,
            stats_log2=facts.has_stats_log2,
            gated=facts.has_epilogue_gate,
            o_matches_qkv=facts.dtype_o in (None, facts.dtype),
        )
    return None
