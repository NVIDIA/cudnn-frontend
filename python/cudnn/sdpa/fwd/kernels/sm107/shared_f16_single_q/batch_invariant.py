# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The Rubin (SM107) batch-invariant SDPA forward class: the SM100 class definition on the same single-Q body.

The SM100 single-Q kernel compiles for ``sm_107a`` as the shared body, so the class is SM100's
(``sm100/d128_f16_single_q/batch_invariant.py``: absolute 128-key tiles in 512-key chunks, ascending, lazy rescale,
the butterfly-ordered row sum, the ordered fixup) under its own class key: bits are promised per architecture. Rubin
serves it on every layout the SM100 class serves, including dense paged queries that non-invariant plans route to the
native body.
"""

from dataclasses import dataclass, replace

from cudnn import data_type

from ...sm100.d128_f16_single_q import batch_invariant as _sm100_bi
from ..shared_half_contract import LEGACY_ROW

NAME = "sdpa_fwd_sm107_bi"
CHUNK_KEYS = _sm100_bi.CHUNK_KEYS
split_domain = _sm100_bi.split_domain
chunk_count = _sm100_bi.chunk_count


def in_domain(facts):
    return (
        facts.batch_invariant
        and facts.device_cc == (10, 7)
        and not (facts.invalid or facts.is_backward or facts.is_fp8 or facts.is_mxfp8)
        and facts.dtype in (data_type.HALF, data_type.BFLOAT16)
    )


def mismatch(facts, knobs):
    if not facts.batch_invariant:
        return "serves only graphs that request the BATCH_INVARIANT numerical note"
    if not in_domain(facts):
        return "requires an SM107 FP16/BF16 forward graph"
    if _sm100_bi.warp_gathered(facts) and facts.kv_dtype not in (data_type.HALF, data_type.BFLOAT16):
        return "pages below 8 keys with low-bit K/V are gathered on SM100 / SM103 only"
    return _sm100_bi.class_mismatch(facts, knobs)


@dataclass(frozen=True)
class Geometry(_sm100_bi.Geometry):
    implementation: str = NAME
    lowering_row_name: str = LEGACY_ROW


def lower(spec, facts, knobs, *, lower_impl, knob_type):
    knobs = knobs or knob_type()
    if knobs.sched_policy is None:
        knobs = replace(knobs, sched_policy=0)
    knobs = replace(knobs, split_kv=chunk_count(facts) if knobs.kv_chunk_split else 1)
    d_flavor = 64 if max(facts.d_qk, facts.d_v) <= 64 else 128
    # Q stays resident until the epilogue, as the shared non-invariant body runs on Rubin.
    geometry = Geometry(d_flavor=d_flavor, head_dim=128, early_q=False)
    return lower_impl(spec, facts, geometry.canonical_knobs(knobs), selected_kernel=geometry)
