# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The swap-AB decode placement of the Rubin (SM107) batch-invariant class on the SM100 swap-AB body.

SM100's placement (``sm100/d256_f16_swap_ab/batch_invariant.py``) compiled for ``sm_107a`` under its own engine: exact
D64, D128 and D256, dense queries over paged K/V, at most 16 live rows per unit; fused, one absolute chunk per CTA
(``KV_CHUNK_SPLIT=1``) or the persistent live-chunk walk (``KV_CHUNK_SPLIT=2``), with the ordered fixup.
"""

from dataclasses import dataclass

from ...sm100.d256_f16_swap_ab import batch_invariant as _sm100_bi_swap
from ..shared_half_contract import LEGACY_ROW
from ..shared_f16_single_q import batch_invariant as _sm107_bi

NAME = "sdpa_fwd_sm107_bi_swap"
QUERY_TILE = _sm100_bi_swap.QUERY_TILE
LIVE_COLUMNS = _sm100_bi_swap.LIVE_COLUMNS
split_domain = _sm100_bi_swap.split_domain
chunk_count = _sm100_bi_swap.chunk_count
persistent_domain = _sm100_bi_swap.persistent_domain
reachable_chunks = _sm100_bi_swap.reachable_chunks


def mismatch(facts, knobs):
    if not facts.batch_invariant:
        return "serves only graphs that request the BATCH_INVARIANT numerical note"
    if not _sm107_bi.in_domain(facts):
        return "requires an SM107 FP16/BF16 forward graph"
    return _sm100_bi_swap.placement_mismatch(facts, knobs)


@dataclass(frozen=True)
class Geometry(_sm100_bi_swap.Geometry):
    lowering_row_name: str = LEGACY_ROW


def lower(spec, facts, knobs, *, lower_impl, knob_type):
    return _sm100_bi_swap.lower(spec, facts, knobs, lower_impl=lower_impl, knob_type=knob_type, geometry_type=Geometry)
