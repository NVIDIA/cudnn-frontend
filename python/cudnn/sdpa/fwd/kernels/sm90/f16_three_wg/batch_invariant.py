# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The SM90 batch-invariant SDPA forward class on the three-warpgroup body.

Served only to graphs that request the ``BATCH_INVARIANT`` numerical note. A row's O and Stats bits then depend only on
its own Q, K, V, position, the head dims, the mask and the dtype: never on the batch, its neighbours, the Q length, the
paged / ragged / dense layout, the SM count or the plan's placement knobs. The arithmetic is
``kernel.online_softmax_bi`` over absolute 64-key tiles, merged in absolute 512-key chunks
(``config_sm90.bi_chunk_tiles``). Placements that keep the bits: the scheduler order and PackGQA.

The class follows FlashInfer's batch-invariant attention contract (absolute chunk merge, sinks as a virtual key).
"""

from dataclasses import dataclass, replace

from cudnn import data_type

from .contract import Geometry as _ThreeWgGeometry

NAME = "sdpa_fwd_sm90_bi"


def in_domain(facts):
    return (
        facts.batch_invariant
        and facts.device_cc == (9, 0)
        and not (facts.invalid or facts.is_backward or facts.is_fp8 or facts.is_mxfp8)
        and facts.dtype in (data_type.HALF, data_type.BFLOAT16)
    )


def mismatch(facts, knobs):
    if not facts.batch_invariant:
        return "serves only graphs that request the BATCH_INVARIANT numerical note"
    if not in_domain(facts):
        return "requires an SM90 FP16/BF16 forward graph"
    # An omitted scale is 1/sqrt(d_qk).
    if facts.scale is not None and not facts.scale > 0:
        return "the batch-invariant class requires a positive attn_scale"
    if knobs is not None:
        if knobs.tile_m not in (None, 64) or knobs.tile_n not in (None, 64):
            return "the batch-invariant class is the 64 x 64 tile"
        if knobs.cga not in (None, 1):
            return "the batch-invariant class runs one-CTA clusters"
        if (knobs.split_kv or 1) != 1:
            return "the batch-invariant class is unsplit"
    return None


@dataclass(frozen=True)
class Geometry(_ThreeWgGeometry):
    implementation: str = NAME


def lower(spec, facts, knobs, *, lower_impl, knob_type):
    knobs = knobs or knob_type()
    if knobs.sched_policy is None:
        knobs = replace(knobs, sched_policy=0)
    geometry = Geometry()
    return lower_impl(spec, facts, geometry.canonical_knobs(knobs), selected_kernel=geometry)
