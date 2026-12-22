# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The D256 placement of the Rubin (SM107) batch-invariant class on the shared SM100 lookahead (CTA-pair) body.

The SM100 class's D256 lookahead placement (``sm100/d256_f16_lookahead/batch_invariant.py``) compiled for ``sm_107a``
under its own engine: the same per-row steps, absolute chunks merged in order into a per-SM merged-O slot, the fused
fold only. Dense, THD or paged layouts.
"""

from dataclasses import dataclass, replace

from ...sm100.d256_f16_lookahead import batch_invariant as _sm100_bi_lookahead
from ..shared_half_contract import LEGACY_ROW
from ..shared_f16_single_q import batch_invariant as _sm107_bi

NAME = "sdpa_fwd_sm107_bi_lookahead"
QUERY_TILE = _sm100_bi_lookahead.QUERY_TILE
chunk_count = _sm100_bi_lookahead.chunk_count


def split_domain(facts) -> bool:
    """No KV split: this placement runs the fused fold only (its lowering launches one unsplit grid)."""
    return False


def mismatch(facts, knobs):
    if not facts.batch_invariant:
        return "serves only graphs that request the BATCH_INVARIANT numerical note"
    if not _sm107_bi.in_domain(facts):
        return "requires an SM107 FP16/BF16 forward graph"
    if (facts.d_qk, facts.d_v) != (256, 256):
        return "the batch-invariant lookahead placement serves exact D256"
    if knobs is not None and (knobs.kv_chunk_split or (knobs.split_kv or 1) != 1):
        return "the SM107 batch-invariant lookahead placement runs the fused fold only (no KV_CHUNK_SPLIT or SPLIT_KV)"
    return _sm100_bi_lookahead.placement_mismatch(facts, knobs)


@dataclass(frozen=True)
class Geometry(_sm100_bi_lookahead.Geometry):
    lowering_row_name: str = LEGACY_ROW


def lower(spec, facts, knobs, *, lower_impl, knob_type):
    from cudnn._device import device_info
    from cudnn.frost.device import current_device

    knobs = replace(knobs or knob_type(), split_kv=1, kv_chunk_split=None)
    geometry = Geometry(_sm100_bi_lookahead.LOOKAHEAD, QUERY_TILE, om_slots=device_info(current_device()).sm_count)
    return lower_impl(spec, facts, geometry.canonical_knobs(knobs), selected_kernel=geometry)
