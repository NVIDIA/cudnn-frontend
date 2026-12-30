# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The swap-AB decode placement of the SM100 / SM103 batch-invariant class.

The same class as ``d128_f16_single_q/batch_invariant.py`` (the same rows, bit for bit), computed with keys on the MMA
M axis and at most 16 live query rows on N, so a decode step exponentiates and merges only its live rows. Served for
exact D64 and D128 over paged K/V with dense queries and at most 16 live rows per unit, both on the body's 128-wide head
envelope (zero K-steps leave the D64 class's scores unchanged), and D256 at the body's native width; fused, or one absolute chunk per CTA (``KV_CHUNK_SPLIT``)
with the ordered fixup, or the persistent live-chunk walk (``KV_CHUNK_SPLIT=2``). At D256 it also takes FP8 K/V
(E4M3 / E5M2, optional per-tensor descales or per-(token, KV head) scales) and NVFP4 K/V (E4M3 block scales, optional
per-tensor descales), widened exactly by the body's converter warps, without a key_mask.
"""

from dataclasses import dataclass, replace

from cudnn import data_type
from ..d128_f16_single_q import batch_invariant as _class
from cudnn.sdpa.fwd.config_common import decode_tile_packs_whole, pack_gqa_supported
from ..d256_f16_contract import SWAP_AB, D256Geometry
from .contract import bi_cluster_fold_decline

NAME = "sdpa_fwd_sm100_bi_swap"
QUERY_TILE = 16
LIVE_COLUMNS = 16
# Low-bit K/V at D256 also runs a 32-row tile (two 16-column softmax groups), so a packed MTP unit of 17 to 32 live rows
# (4 tokens x a group of 8) reads each K/V tile once.
WIDE_QUERY_TILE = 32


def split_domain(facts) -> bool:
    return True


def chunk_count(facts) -> int:
    return _class.chunk_count(facts)


# The persistent walk's CTAs per SM: enough resident CTAs to hide a chunk's load latency (measured best on B200).
PERSIST_CTAS_PER_SM = 4


def gather_warps(facts) -> bool:
    """Whether gather warps copy this graph's K / V pages (pages below 8 keys, FP16 / BF16 K/V). Low-bit K/V's small pages are
    copied by the TMA warp into its raw slots, so every walk keeps its form."""
    return _class.warp_gathered(facts) and facts.kv_dtype not in _LOW_BIT_KV


def persistent_domain(facts) -> bool:
    """Whether the persistent live-chunk walk (KV_CHUNK_SPLIT=2) serves the graph: a split launch (at least two chunks),
    a fixed grid from the SM count, and an in-kernel walk with no window, key-mask or warp-gathered page form."""
    return bool(facts.device_sm_count) and chunk_count(facts) > 1 and facts.window_left is None and not facts.has_key_mask and not gather_warps(facts)


def reachable_chunks(facts) -> int:
    """The chunks a row can reach: a top-left causal band bounds every row's keys by S_q plus its right bound."""
    chunks = chunk_count(facts)
    if (facts.causal or facts.right_band_widening) and not facts.bottom_right:
        keys = facts.s_q + (facts.right_bound if facts.right_band_widening else 0)
        chunks = min(chunks, max(1, -(-keys // (_class.chunk_tiles(facts.d_qk) * _class.TILE_KEYS))))
    return chunks


def _live_rows(facts, knobs) -> int:
    group = facts.h_q // facts.h_kv if knobs is not None and knobs.pack_gqa else 1
    return facts.s_q * group


# The K/V dtypes the D256 tile's converter warps widen.
_LOW_BIT_KV = (data_type.FP8_E4M3, data_type.FP8_E5M2, data_type.FP4_E2M1)


def _fp8_d256(facts) -> bool:
    """Low-bit (FP8 or NVFP4) K/V at D256."""
    return facts.d_qk == 256 and facts.kv_dtype in _LOW_BIT_KV


def query_tile(facts, knobs) -> int:
    """The tile width a unit's live rows need: 16, or 32 for low-bit K/V at D256 past 16 rows."""
    return WIDE_QUERY_TILE if _fp8_d256(facts) and _live_rows(facts, knobs) > LIVE_COLUMNS else QUERY_TILE


def _packs(facts) -> bool:
    """The adapter's PackGQA rule for this placement (``api_dsl`` check_support, 128-row ``tile_m``): the D128 envelope
    packs the whole group, except on a windowed launch below one wave (single-row even groups excepted), where it compiles the divisor form
    (``decode_tile_packs_whole``); that form and D256 need a group sharing a factor with the tile, D64 one dividing it."""
    if facts.d_qk == 128 and decode_tile_packs_whole(
        facts.b, facts.h_kv, facts.window_left is not None, facts.device_sm_count or 0, facts.s_q, facts.d_qk, facts.h_q
    ):
        return True
    return pack_gqa_supported(facts.h_q, facts.h_kv, 128, partial=facts.d_qk != 64)


def mismatch(facts, knobs):
    if not facts.batch_invariant:
        return "serves only graphs that request the BATCH_INVARIANT numerical note"
    if not _class.in_domain(facts):
        return "requires an SM100 / SM103 FP16/BF16 forward graph"
    return placement_mismatch(facts, knobs)


def placement_mismatch(facts, knobs):
    """The placement's rules on a graph its architecture's class serves; shared with the Rubin row, which runs this body
    too."""
    if (facts.d_qk, facts.d_v) not in ((64, 64), (128, 128), (256, 256)):
        return "the batch-invariant swap-AB placement serves exact D64, D128 and D256"
    if facts.thd or not facts.has_paged_kv:
        return "the batch-invariant swap-AB placement serves dense queries over paged K/V"
    if facts.kv_dtype in _LOW_BIT_KV:
        # The key_mask plans bind without the descales.
        if facts.has_key_mask:
            return "key_mask on the batch-invariant swap-AB placement serves FP16 / BF16 K/V"
    if facts.softmax_precision is not None:
        if facts.softmax_precision != data_type.FLOAT:
            return "the batch-invariant class computes the softmax in FP32"
    if facts.scale is not None and not facts.scale > 0:
        return "the batch-invariant class requires a positive attn_scale"
    if facts.h_kv <= 0 or facts.h_q % facts.h_kv:
        return "the batch-invariant swap-AB placement needs an integral Q/KV head ratio"
    if not 0 < _live_rows(facts, knobs) <= (WIDE_QUERY_TILE if _fp8_d256(facts) else LIVE_COLUMNS):
        return "the batch-invariant swap-AB placement serves at most 16 live query rows per unit (32 with low-bit K/V at D256)"
    if knobs is not None and knobs.pack_gqa and not _packs(facts):
        return "PackGQA on the batch-invariant swap-AB placement needs a group the adapter packs at this head dim"
    if knobs is not None:
        if knobs.tile_m not in (None, query_tile(facts, knobs)) or knobs.tile_n not in (None, 128):
            return "the batch-invariant swap-AB placement is the 16-row tile (32-row for low-bit K/V at D256 past 16 rows) over 128-key tiles"
        if knobs.cga not in (None, 1) or knobs.sched_policy not in (None, 0):
            return "the batch-invariant swap-AB placement runs one-CTA units on the direct grid"
        if knobs.cluster_reduce:
            reason = cluster_fold_decline(facts, knobs)
            if reason is not None:
                return reason
        if knobs.kv_chunk_split:
            if knobs.kv_chunk_split == 2 and not persistent_domain(facts):
                return "KV_CHUNK_SPLIT=2 (the persistent walk) serves a split, unwindowed, unmasked graph over TMA-loaded pages on a known SM count"
            if knobs.split_kv not in (None, chunk_count(facts)):
                return "KV_CHUNK_SPLIT runs one CTA per absolute 512-key chunk; SPLIT_KV is that count, never tuned"
        elif (knobs.split_kv or 1) != 1:
            return "the batch-invariant class splits KV only by absolute chunk (KV_CHUNK_SPLIT=1)"
    return None


def cluster_fold_decline(facts, knobs):
    """Why this plan cannot fold its chunks inside the launch (``CLUSTER_K_REDUCE=1``), or None."""
    from cudnn.sdpa.fwd.config_swap_ab import BI_GATHER_PAGES

    return bi_cluster_fold_decline(
        device_cc=facts.device_cc,
        split_kv=chunk_count(facts) if knobs.kv_chunk_split else 1,
        kv_chunk_split=knobs.kv_chunk_split or 0,
        d_v=facts.d_v,
        gathered=bool(facts.has_paged_kv) and facts.page_size in BI_GATHER_PAGES,
        low_bit_kv=not facts.uniform_dtype,
        o_scale=facts.kv_descale_v_t is not None,
    )


@dataclass(frozen=True)
class Geometry(D256Geometry):
    # The template routing reads the swap-AB implementation; ``bi`` marks the class's placement.
    bi: bool = True
    # The plan's programmatic-dependent-launch form (the attention and its ordered fixup), read by the lowering.
    use_pdl: bool = False
    # Release the fixup after the prologue (the grid fits one wave) instead of at grid exit.
    pdl_early_release: bool = False
    # The persistent walk's fixed CTA count (KV_CHUNK_SPLIT=2); 0 = one CTA per absolute chunk.
    persist_ctas: int = 0

    def configure_params(self, params):
        params = replace(params, batch_invariant=1)
        if self.head_dim != 256:
            return replace(
                super().configure_params(params), decode_pdl_early_release=int(self.pdl_early_release), decode_bi_persist_ctas=int(self.persist_ctas > 0)
            )
        from cudnn.sdpa.fwd.config_fp8_decode_common import TemplateParamsDecode

        # The native D256 width keeps the body's own Q and K/V streams; only the live-column softmax is the class's.
        values = vars(replace(params, decode_q_tile=self.query_tile)).copy()
        values.update(
            decode_head_dim=256,
            decode_live_columns=self.live_columns,
            decode_pdl_early_release=int(self.pdl_early_release),
            decode_bi_persist_ctas=int(self.persist_ctas > 0),
        )
        return TemplateParamsDecode(**values)


def pdl_launch(facts) -> bool:
    """Whether the placement launches its attention and ordered fixup with PDL. A split sink folds in the combine entries that
    carry no PDL form (api_dsl declines that pair), so a sink plan launches plain."""
    from cudnn.frost.pdl import graph_pdl_default

    return graph_pdl_default() and not facts.has_sink


def pdl_early_release(facts, knobs) -> bool:
    """Whether the PDL release follows the prologue instead of grid exit: the grid fits one wave. ``knobs.split_kv`` is the
    resolved chunk count (as ``lower`` sets it). One CTA per (batch, head unit, chunk); under an execute-time shape override
    the dense binder caps a split launch at the declared B and S_q (heads are fixed), so the build-time grid bounds it, while
    an unsplit plan may rebind B past it and keeps the grid-exit release."""
    split = knobs.split_kv or 1
    ctas = facts.b * (facts.h_kv if knobs.pack_gqa else facts.h_q) * split
    bounded = not facts.shape_overrides or split > 1
    return pdl_launch(facts) and bounded and ctas <= (facts.device_sm_count or 0)


def lower(spec, facts, knobs, *, lower_impl, knob_type, geometry_type=None):
    knobs = knobs or knob_type()
    knobs = replace(knobs, sched_policy=0, split_kv=chunk_count(facts) if knobs.kv_chunk_split else 1)
    head_dim = 256 if facts.d_qk == 256 else 128
    # Eight live columns whenever the rows fit them, so those plans keep the eight-column cubin.
    live_columns = 8 if _live_rows(facts, knobs) <= 8 else LIVE_COLUMNS
    # The persistent walk keeps the grid-exit release: an early fixup parks its CTAs on the walk's resident slots.
    persist_ctas = PERSIST_CTAS_PER_SM * facts.device_sm_count if knobs.kv_chunk_split == 2 else 0
    geometry = (geometry_type or Geometry)(
        SWAP_AB,
        query_tile(facts, knobs),
        head_dim=head_dim,
        live_columns=live_columns,
        early_q=True,
        use_pdl=pdl_launch(facts),
        pdl_early_release=not persist_ctas and pdl_early_release(facts, knobs),
        persist_ctas=persist_ctas,
    )
    return lower_impl(spec, facts, geometry.canonical_knobs(knobs), selected_kernel=geometry)
