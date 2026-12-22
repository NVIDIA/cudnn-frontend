# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The prefill placement of the SM100 / SM103 batch-invariant class on the 2-Q body: D128, and D64 in the
prefill-optimized class.

The class of ``d128_f16_single_q/batch_invariant.py``: the same per-row steps, so the same O and Stats bits as the
single-Q placement -- a row's tiles beyond its own band are fully masked and change no bit, and a ``cta_group::2`` MMA
rounds every row as ``cta_group::1`` does. The four correction warps serve both Q tiles, so the merged chunks live in a
per-SM merged-O slot of the caller workspace (the lookahead placement's mechanism). Dense, padded, THD or paged
(pages of at least 8 keys) layouts over half K/V, more than one 128-row tile of (packed) query rows; the fused fold only.
"""

from dataclasses import dataclass, replace

from cudnn import data_type

from ..d128_f16_single_q import batch_invariant as _class
from .contract import Geometry as _MultiQGeometry

NAME = "sdpa_fwd_sm100_bi_multi_q"
QUERY_TILE = 128
# The 2-Q CTA's rows: two 128-row Q tiles, each with its own region of the CTA's merged-O slot.
SLOT_ROWS = 2 * QUERY_TILE


def split_domain(facts) -> bool:
    return False


def chunk_count(facts) -> int:
    return _class.chunk_count(facts)


def leads(facts) -> bool:
    """Whether this placement leads the class's plans: a D128 prefill (D64 too in the prefill-optimized class), more than
    one 128-row tile of (packed) rows."""
    return facts.d_qk in _d_flavors(facts) and facts.s_q * (facts.h_q // facts.h_kv) > QUERY_TILE


def _d_flavors(facts) -> tuple:
    # The decode-optimized class's merged-O slot is laid out for D128; the prefill-optimized class has no slot.
    return (128, 64) if _class.template_class(facts) == _class.BI_PREFILL_OPTIMIZED else (128,)


def mismatch(facts, knobs):
    if not facts.batch_invariant:
        return "serves only graphs that request the BATCH_INVARIANT numerical note"
    if not _class.in_domain(facts):
        return "requires an SM100 / SM103 FP16/BF16 forward graph"
    if facts.d_qk != facts.d_v or facts.d_qk not in _d_flavors(facts):
        return "the batch-invariant 2-Q placement serves exact D128 (and D64 in the prefill-optimized class)"
    if facts.kv_dtype not in (None, data_type.HALF, data_type.BFLOAT16) or facts.kv_block_descale_k_t is not None:
        return "the batch-invariant 2-Q placement takes half K/V"
    if facts.has_key_mask:
        return f"{'key_ranges' if facts.key_mask_format == 'ranges' else 'key_mask'} on the batch-invariant class runs the single-Q placement"
    if _class.warp_gathered(facts):
        return "pages below 8 keys are gathered by the single-Q placement"
    if facts.softmax_precision is not None and facts.softmax_precision != data_type.FLOAT:
        return "the batch-invariant class computes the softmax in FP32"
    if facts.scale is not None and not facts.scale > 0:
        return "the batch-invariant class requires a positive attn_scale"
    if not leads(facts):
        return "the batch-invariant 2-Q placement serves prefill: more than 128 (packed) query rows"
    if knobs is not None:
        if knobs.tile_m not in (None, QUERY_TILE) or knobs.tile_n not in (None, 128):
            return "the batch-invariant 2-Q placement is the 128-row tile over 128-key tiles"
        if knobs.cga not in (None, 1, 2):
            return "the batch-invariant 2-Q placement runs one- or two-CTA clusters"
        if knobs.kv_chunk_split or (knobs.split_kv or 1) != 1:
            return "the batch-invariant 2-Q placement runs the fused fold (no KV split)"
        # The single-CTA body addresses unpaged THD sequences at compact origins.
        if facts.thd and knobs.cga == 1 and not facts.has_paged_kv:
            return "THD queries over unpaged K/V run the 2-Q body's CTA pair"
    return None


@dataclass(frozen=True)
class Geometry(_MultiQGeometry):
    implementation: str = NAME
    # ``bi`` marks the class's placement; ``om_slots`` sizes the merged-O scratch (one slot per SM of the build device, so
    # every resident CTA can claim one) and ``om_rows`` its rows per slot.
    bi: bool = True
    om_slots: int = 0
    om_rows: int = SLOT_ROWS
    bi_class: int = _class.BI_DECODE_OPTIMIZED

    def configure_params(self, params):
        return replace(super().configure_params(params), batch_invariant=self.bi_class, bi_om_slots=self.om_slots)


def lower(spec, facts, knobs, *, lower_impl, knob_type):
    from cudnn._device import device_info
    from cudnn.frost.device import current_device

    knobs = knobs or knob_type()
    knobs = replace(knobs, split_kv=1, kv_chunk_split=None, sched_policy=0 if knobs.sched_policy is None else knobs.sched_policy)
    bi_class = _class.template_class(facts)
    # The prefill-optimized class keeps O in TMEM: no merged-O scratch.
    om_slots = 0 if bi_class == _class.BI_PREFILL_OPTIMIZED else device_info(current_device()).sm_count
    geometry = Geometry(d_flavor=facts.d_qk, cga=knobs.cga or 2, tile_n=128, om_slots=om_slots, bi_class=bi_class)
    return lower_impl(spec, facts, geometry.canonical_knobs(knobs), selected_kernel=geometry)
