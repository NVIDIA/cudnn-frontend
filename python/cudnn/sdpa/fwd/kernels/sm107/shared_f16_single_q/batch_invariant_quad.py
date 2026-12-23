# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The quadrant placement of the Rubin (SM107) batch-invariant class on the shared single-Q body.

SM100's placement (``sm100/d128_f16_single_q/batch_invariant_quad.py``) compiled for ``sm_107a`` under its own engine:
exact D64, dense or padded queries over dense or paged K/V, at most 32 live rows per unit with the packed group
dividing 32; fused, or one absolute chunk per CTA (``KV_CHUNK_SPLIT``).
"""

from dataclasses import dataclass, replace

from ...sm100.d128_f16_single_q import batch_invariant as _sm100_bi
from ...sm100.d128_f16_single_q import batch_invariant_quad as _sm100_bi_quad
from ..shared_half_contract import LEGACY_ROW
from . import batch_invariant as _sm107_bi

NAME = "sdpa_fwd_sm107_bi_quad"
LIVE_ROWS = _sm100_bi_quad.LIVE_ROWS
split_domain = _sm100_bi_quad.split_domain
chunk_count = _sm100_bi_quad.chunk_count


def mismatch(facts, knobs):
    reason = _sm107_bi.mismatch(facts, knobs)
    if reason is not None:
        return reason
    return _sm100_bi_quad.placement_mismatch(facts, knobs)


@dataclass(frozen=True)
class Geometry(_sm100_bi_quad.Geometry):
    implementation: str = NAME
    lowering_row_name: str = LEGACY_ROW


def lower(spec, facts, knobs, *, lower_impl, knob_type):
    knobs = knobs or knob_type()
    if knobs.sched_policy is None:
        knobs = replace(knobs, sched_policy=0)
    knobs = replace(knobs, split_kv=chunk_count(facts) if knobs.kv_chunk_split else 1)
    geometry = Geometry(d_flavor=64, head_dim=128, early_q=True, use_pdl=_sm100_bi.pdl_form(facts, knobs.split_kv))
    return lower_impl(spec, facts, geometry.canonical_knobs(knobs), selected_kernel=geometry)
