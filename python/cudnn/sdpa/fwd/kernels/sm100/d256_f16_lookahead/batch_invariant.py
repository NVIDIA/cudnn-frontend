# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The D256 placement of the SM100 / SM103 batch-invariant class on the lookahead (CTA-pair) body.

The class of ``d128_f16_single_q/batch_invariant.py`` at D256: the same per-row steps, the same rows as the swap-AB
decode placement (``d256_f16_swap_ab/batch_invariant.py``) bit for bit -- a ``cta_group::2`` MMA rounds every row as the
``cta_group::1`` and role-swapped forms do. Absolute chunks fold from the init state and merge, in order, into a per-SM
merged-O slot in the caller workspace (the pair's TMEM holds only O_c). Dense, THD or paged layouts. Dense or padded queries
may also split KV by absolute chunk (``KV_CHUNK_SPLIT``): one chunk per CTA pair (1), or a walk of consecutive chunks per
CTA pair sized to fit one wave of pairs (2), each chunk stored raw, then the ordered fixup. The per-row ``key_mask`` (half
K/V, the fused fold) ANDs into every walked tile's mask.
"""

from dataclasses import dataclass, replace

from cudnn import data_type

from ..d128_f16_single_q import batch_invariant as _class
from ..d256_f16_contract import LOOKAHEAD, D256Geometry

NAME = "sdpa_fwd_sm100_bi_lookahead"
QUERY_TILE = 128
GRID_YZ_MAX = 65535


def split_domain(facts) -> bool:
    """Whether the split placement (KV_CHUNK_SPLIT) serves the graph: dense or padded queries."""
    return _class.split_domain(facts)


def chunk_count(facts) -> int:
    return _class.chunk_count(facts)


def walk_chunks(facts, pack_gqa) -> int:
    """Chunks per CTA pair of the walking split (KV_CHUNK_SPLIT=2): the fewest that fit every unit's walks in one wave of
    CTA pairs (half the SMs). 1 when the one-chunk split already fits, 0 on an unknown SM count."""
    from math import gcd

    if not facts.device_sm_count:
        return 0
    g = facts.h_q // facts.h_kv
    pack_g = gcd(g, QUERY_TILE) if pack_gqa else 1
    units = facts.b * (facts.h_q // pack_g) * -(-facts.s_q * pack_g // (2 * QUERY_TILE))
    walks_per_unit = max(1, (facts.device_sm_count // 2) // units)
    return -(-chunk_count(facts) // walks_per_unit)


def walk_domain(facts, pack_gqa) -> bool:
    """Whether the walk differs from both the one-chunk split and the fused fold: 1 < chunks per pair < chunks."""
    return split_domain(facts) and 1 < walk_chunks(facts, pack_gqa) < chunk_count(facts)


def launch_grid_mismatch(facts, knobs):
    """Why this placement's launch puts more than GRID_YZ_MAX on gridDim.y or .z, else ``None``. THD launches a flat
    persistent grid. Under SCHED_POLICY=NATURAL dense or padded Q launches heads on y and batch x the CTA pairs of one row
    on z: 1 fused, the absolute chunk count under KV_CHUNK_SPLIT=1, ceil(chunks / walk) under KV_CHUNK_SPLIT=2 (the LPT
    policies launch a flat grid). The split's fixup launches heads on y and batch on z under every policy."""
    from cudnn.frost.tile_dsl.constants import SCHED_NATURAL

    if facts.thd:
        return None
    mode = knobs.kv_chunk_split if knobs is not None else 0
    walk = walk_chunks(facts, knobs.pack_gqa) if mode == 2 else 1
    if walk < 1:
        return None  # an unknown SM count: mismatch() declines the walk
    pairs = -(-chunk_count(facts) // walk) if mode else 1
    if mode and max(facts.h_q, facts.b) > GRID_YZ_MAX:
        return f"the KV_CHUNK_SPLIT fixup launches heads={facts.h_q} and batch={facts.b} on gridDim.y/z, past the CUDA limit of {GRID_YZ_MAX}"
    if (knobs is None or knobs.sched_policy in (None, SCHED_NATURAL)) and max(facts.h_q, facts.b * pairs) > GRID_YZ_MAX:
        return (
            f"SCHED_POLICY=NATURAL launches heads={facts.h_q} and batch x CTA pairs per row={facts.b * pairs} on gridDim.y/z, "
            f"past the CUDA limit of {GRID_YZ_MAX}; the LPT policies launch a flat grid"
        )
    return None


def mismatch(facts, knobs):
    if not facts.batch_invariant:
        return "serves only graphs that request the BATCH_INVARIANT numerical note"
    if not _class.in_domain(facts):
        return "requires an SM100 / SM103 FP16/BF16 forward graph"
    if (facts.d_qk, facts.d_v) != (256, 256):
        return "the batch-invariant lookahead placement serves exact D256"
    if facts.has_key_mask:
        if facts.kv_dtype not in (data_type.HALF, data_type.BFLOAT16):
            return "key_mask on the batch-invariant class serves FP16 / BF16 K/V"
        if knobs is not None and knobs.kv_chunk_split:
            return "key_mask on the batch-invariant lookahead placement runs the fused fold, not KV_CHUNK_SPLIT"
    return placement_mismatch(facts, knobs)


def placement_mismatch(facts, knobs):
    """The placement's rules on an exact-D256 graph its architecture serves; shared with the Rubin row, which runs this
    body too."""
    if facts.softmax_precision is not None:
        if facts.softmax_precision != data_type.FLOAT:
            return "the batch-invariant class computes the softmax in FP32"
    # A page below 8 keys loads as one TMA box per page; low-bit K/V land in a raw tile of 64 (FP8) or 32 (NVFP4) bytes per
    # key and box column, and a box's shared-memory destination must be 128-byte aligned.
    raw_row = {data_type.FP8_E4M3: 64, data_type.FP8_E5M2: 64, data_type.FP4_E2M1: 32}.get(facts.kv_dtype)
    if facts.has_paged_kv and raw_row and facts.page_size * raw_row < 128:
        return f"low-bit K/V page_size {facts.page_size} is below one 128-byte box of the lookahead's raw tile (FP8: 2 keys, NVFP4: 4)"
    if facts.scale is not None and not facts.scale > 0:
        return "the batch-invariant class requires a positive attn_scale"
    if knobs is not None:
        if knobs.tile_m not in (None, QUERY_TILE) or knobs.tile_n not in (None, 128):
            return "the batch-invariant lookahead placement is the 128-row tile over 128-key tiles"
        if knobs.cga not in (None, 2) or knobs.cluster_reduce:
            return "the batch-invariant lookahead placement runs the CTA pair"
        if knobs.kv_chunk_split:
            # One chunk has nothing to split and, split, no merged-O slots to fold into: the build would refuse it.
            if chunk_count(facts) < 2:
                return "KV_CHUNK_SPLIT needs at least two absolute 512-key chunks"
            if knobs.kv_chunk_split == 2 and not walk_domain(facts, knobs.pack_gqa):
                return "KV_CHUNK_SPLIT=2 walks consecutive chunks per CTA pair where the one-chunk split overfills a wave of pairs, on a known SM count"
            if not split_domain(facts):
                return "KV_CHUNK_SPLIT serves dense or padded queries"
            if knobs.split_kv not in (None, chunk_count(facts)):
                return "KV_CHUNK_SPLIT runs one CTA pair per absolute 512-key chunk; SPLIT_KV is that count, never tuned"
        elif (knobs.split_kv or 1) != 1:
            return "the batch-invariant class splits KV only by absolute chunk (KV_CHUNK_SPLIT)"
    return None


@dataclass(frozen=True)
class Geometry(D256Geometry):
    # ``bi`` marks the class's placement; ``om_slots`` sizes the merged-O scratch: one slot per SM of the build device, so
    # every resident CTA (one per SM) can claim one.
    bi: bool = True
    om_slots: int = 0
    walk_chunks: int = 1

    def configure_params(self, params):
        return replace(super().configure_params(params), batch_invariant=1, bi_om_slots=self.om_slots, bi_walk_chunks=self.walk_chunks)


def lower(spec, facts, knobs, *, lower_impl, knob_type):
    from cudnn._device import device_info
    from cudnn.frost.device import current_device

    knobs = knobs or knob_type()
    split = bool(knobs.kv_chunk_split)
    knobs = replace(knobs, split_kv=chunk_count(facts) if split else 1)
    # The split merges in the fixup, so it binds no merged-O slots.
    walk = walk_chunks(facts, knobs.pack_gqa) if knobs.kv_chunk_split == 2 else 1
    geometry = Geometry(LOOKAHEAD, QUERY_TILE, om_slots=0 if split else device_info(current_device()).sm_count, walk_chunks=walk)
    return lower_impl(spec, facts, geometry.canonical_knobs(knobs), selected_kernel=geometry)
