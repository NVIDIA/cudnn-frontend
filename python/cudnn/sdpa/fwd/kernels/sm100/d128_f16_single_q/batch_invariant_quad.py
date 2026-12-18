# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The quadrant placement of the SM100 / SM103 batch-invariant class (``batch_invariant.py``): the same rows, bit for bit.

A D64 decode-shaped unit has at most 32 live rows, which the single-Q body keeps in one TMEM lane quadrant, so one
softmax warp exponentiates every live row's 128 keys per tile. This placement loads the live rows into all four lane
quadrants and gives each softmax warp one 32-key sigma block of every row; the block maxima and block sums cross between
the warps, and each row still gets the class's max, tile step, exponentials, sigma tree and PV fold
(``kernel._softmax_kv_body_bi_quad``). Served for exact D64, dense or padded queries over dense or paged K/V, at most 32
live rows per unit with the packed group dividing 32; fused, or one absolute chunk per CTA (``KV_CHUNK_SPLIT``).
"""

from dataclasses import dataclass, replace

from . import batch_invariant as _class

NAME = "sdpa_fwd_sm100_bi_quad"
LIVE_ROWS = 32
TILE_KEYS = _class.TILE_KEYS
split_domain = _class.split_domain
chunk_count = _class.chunk_count


def _pack_g(facts, knobs) -> int:
    return facts.h_q // facts.h_kv if knobs is not None and knobs.pack_gqa else 1


def mismatch(facts, knobs):
    reason = _class.mismatch(facts, knobs)
    if reason is not None:
        return reason
    return placement_mismatch(facts, knobs)


def placement_mismatch(facts, knobs):
    """The placement's rules on a graph its architecture's class serves; shared with the Rubin row, which runs this body
    too."""
    if (facts.d_qk, facts.d_v) != (64, 64):
        return "the batch-invariant quadrant placement serves exact D64"
    if facts.thd:
        return "the batch-invariant quadrant placement serves dense or padded queries"
    if facts.h_kv <= 0 or facts.h_q % facts.h_kv:
        return "the batch-invariant quadrant placement needs an integral Q/KV head ratio"
    group = _pack_g(facts, knobs)
    if LIVE_ROWS % group or not 0 < facts.s_q * group <= LIVE_ROWS:
        return "the batch-invariant quadrant placement serves at most 32 live query rows per unit, the packed group dividing 32"
    return None


@dataclass(frozen=True)
class Geometry(_class.Geometry):
    implementation: str = NAME
    # The adapter's batch-invariant gate admits a placement of the class by this mark.
    bi: bool = True

    def configure_params(self, params):
        return replace(super().configure_params(params), decode_quad=True)


def lower(spec, facts, knobs, *, lower_impl, knob_type):
    knobs = knobs or knob_type()
    if knobs.sched_policy is None:
        knobs = replace(knobs, sched_policy=0)
    knobs = replace(knobs, split_kv=chunk_count(facts) if knobs.kv_chunk_split else 1)
    geometry = Geometry(d_flavor=64, head_dim=128, early_q=True, use_pdl=_class.pdl_form(facts, knobs.split_kv))
    return lower_impl(spec, facts, geometry.canonical_knobs(knobs), selected_kernel=geometry)
