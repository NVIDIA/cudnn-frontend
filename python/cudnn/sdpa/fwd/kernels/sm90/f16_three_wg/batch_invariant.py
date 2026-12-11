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

from ..d128_f16_multi_q import contract as _d128
from .contract import Geometry as _ThreeWgGeometry

NAME = "sdpa_fwd_sm90_bi"
# Keys per absolute chunk: config_sm90.BI_CHUNK_TILES tiles of 64.
CHUNK_KEYS = 512


def split_domain(facts) -> bool:
    """Whether the split placement (KV_CHUNK_SPLIT) serves the graph: merged chunks, and dense queries or THD queries
    over paged K/V."""
    return (not facts.thd or facts.has_paged_kv) and max(facts.d_qk, facts.d_v) <= 256


def d128_domain(facts) -> bool:
    """Whether the dedicated D128 body serves the graph as a placement of the class: exact (128, 128), dense uniform
    lengths or dense-K/V THD, no window or sink (its own declines), S_q > 1, unsplit and unpacked."""
    from cudnn.sdpa.fwd.config_sm90 import d128_graph_decline, declares_lengths

    # The D128 body serves dense per-batch lengths, but its batch-invariant step does not clear the V tail past kv_len.
    # THD reads only finite neighbour tokens or TMA-OOB zeros there (config_sm90.validate_params).
    return _d128.in_domain(facts) and (facts.thd or not declares_lengths(facts)) and d128_graph_decline(facts) is None


def chunk_count(facts) -> int:
    """The split placement's CTA count per row: the absolute chunks of the launch's KV envelope (paged: the table
    capacity, rounded up to whole pages as the adapter launches it)."""
    s_kv = facts.s_kv
    if facts.has_paged_kv and facts.page_size:
        s_kv = -(-s_kv // facts.page_size) * facts.page_size
    return -(-s_kv // CHUNK_KEYS)


def in_domain(facts):
    return (
        facts.batch_invariant
        and facts.device_cc == (9, 0)
        and not (facts.invalid or facts.is_backward or facts.is_fp8 or facts.is_mxfp8)
        and facts.dtype in (data_type.HALF, data_type.BFLOAT16)
    )


def fp8_kv(facts) -> bool:
    """FP8 K/V under FP16 / BF16 Q and O (the row's mixed_fp8_kv_d_shapes admit the head dims)."""
    return getattr(facts, "kv_dtype", None) in (data_type.FP8_E4M3, data_type.FP8_E5M2)


def nvfp4_kv(facts) -> bool:
    """NVFP4 (FP4_E2M1) K/V under FP16 / BF16 Q and O (the row's nvfp4_kv_d_shapes admit the head dims)."""
    return getattr(facts, "kv_dtype", None) == data_type.FP4_E2M1


def mismatch(facts, knobs):
    if not facts.batch_invariant:
        return "serves only graphs that request the BATCH_INVARIANT numerical note"
    if not in_domain(facts):
        return "requires an SM90 FP16/BF16 forward graph"
    # An omitted scale is 1/sqrt(d_qk).
    if facts.scale is not None and not facts.scale > 0:
        return "the batch-invariant class requires a positive attn_scale"
    if fp8_kv(facts):
        # The three-warpgroup producer widens raw FP8 tiles whole, one TMA box per page part.
        if facts.has_paged_kv and facts.page_size and facts.page_size < 8:
            return "FP8 K/V needs pages of at least 8 tokens"
        if facts.kv_descale_token_head and knobs is not None and knobs.tile_m == 128:
            return "per-(token, KV head) FP8 descales run the 64 x 64 three-WG placement of the class"
    if nvfp4_kv(facts):
        # The same producer widens raw NVFP4 tiles with their block scales; only the 64 x 64 placement takes them.
        if facts.has_paged_kv and facts.page_size and facts.page_size < 8:
            return "NVFP4 K/V needs pages of at least 8 tokens"
        if knobs is not None and knobs.tile_m == 128:
            return "NVFP4 K/V runs the 64 x 64 three-WG placement of the class"
    if knobs is not None:
        if (knobs.tile_m, knobs.tile_n) not in ((None, None), (64, 64), (128, 128)):
            return "the batch-invariant class runs the 64 x 64 three-WG tile or the 128 x 128 D128 tile"
        if knobs.tile_m == 128:
            if not d128_domain(facts):
                return "the 128 x 128 placement of the class is the D128 body's dense, uniform-length, unwindowed prefill"
            if knobs.pack_gqa or knobs.kv_chunk_split or (knobs.split_kv or 1) != 1:
                return "the 128 x 128 placement of the class is unpacked and unsplit"
        if knobs.cga not in (None, 1):
            return "the batch-invariant class runs one-CTA clusters"
        if knobs.kv_chunk_split:
            if knobs.kv_chunk_split == 2:
                return "KV_CHUNK_SPLIT=2 (the persistent live-chunk walk) is the swap-AB placement's form"
            if not split_domain(facts):
                return "KV_CHUNK_SPLIT serves dense queries, or THD queries over paged K/V, at head dims up to 256"
            if knobs.split_kv not in (None, chunk_count(facts)):
                return "KV_CHUNK_SPLIT runs one CTA per absolute 512-key chunk; SPLIT_KV is that count, never tuned"
        elif (knobs.split_kv or 1) != 1:
            return "the batch-invariant class splits KV only by absolute chunk (KV_CHUNK_SPLIT=1)"
    return None


@dataclass(frozen=True)
class Geometry(_ThreeWgGeometry):
    implementation: str = NAME


@dataclass(frozen=True)
class D128Geometry(_d128.Geometry):
    """The class's 128 x 128 placement: the dedicated D128 body, each 128-key load folded as two class tile steps."""

    implementation: str = NAME


def lower(spec, facts, knobs, *, lower_impl, knob_type):
    knobs = knobs or knob_type()
    if knobs.sched_policy is None:
        knobs = replace(knobs, sched_policy=0)
    knobs = replace(knobs, split_kv=chunk_count(facts) if knobs.kv_chunk_split else 1)
    geometry = D128Geometry() if knobs.tile_m == 128 else Geometry()
    return lower_impl(spec, facts, geometry.canonical_knobs(knobs), selected_kernel=geometry)
