# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT

"""Rubin graph domain for the existing shared FP8 swap-AB body."""

from dataclasses import dataclass
from ...sm100.d128_fp8_swap_ab.contract import Geometry as SharedGeometry, geometry as shared_geometry, unit_mismatch
from ..small_fp8_contract import in_domain
from ..fp8_flavor_contract import padded_shape

NAME = "sdpa_fwd_sm107_d128_fp8_swap_ab"
LEGACY_ROW = "sdpa_fwd_prefill_sm107_fp8"


@dataclass(frozen=True)
class Geometry(SharedGeometry):
    implementation: str = NAME
    lowering_row_name: str = LEGACY_ROW


def geometry(facts, knobs) -> Geometry:
    """The shared body's tile, live columns and residency for ``facts`` under ``knobs`` (the SM100 contract's units)."""
    return shared_geometry(facts, knobs, kind=Geometry)


def mismatch(facts, knobs):
    if not in_domain(facts) or padded_shape(facts) not in ((64, 64), (128, 128)):
        return "swap-AB requires a D64 or D128 per-tensor FP8 envelope on SM107"
    if facts.has_paged_kv and padded_shape(facts) != (128, 128):
        return "swap-AB on SM107 takes paged KV only at D128"
    if facts.has_paged_kv and knobs is not None and not knobs.pack_gqa and facts.h_kv > 0 and facts.h_q != facts.h_kv:
        return "paged swap-AB requires a packed GQA group: an unpacked unit re-reads its KV head's pages once per query head"
    return unit_mismatch(facts, knobs)
