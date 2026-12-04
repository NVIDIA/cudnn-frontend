# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The SM100 / SM103 batch-invariant SDPA forward class on the half single-Q body.

Served only to graphs that request the ``BATCH_INVARIANT`` numerical note. A row's O and Stats bits then depend only on
its own Q, K, V, position, the head dims, the mask and the dtype: never on the batch, its neighbours, the Q length, the
paged or dense layout, the SM count or the plan's placement knobs. Per row, with ``c = scale * log2(e)`` and the state in
scaled units:

- absolute 128-key tiles, folded in ascending order inside absolute chunks (``chunk_tiles(d)`` tiles: 512 keys at D64 /
  D128, 2048 at D256) from
  ``(-inf, 0, +0)``; the chunks are merged in ascending order (``kernel._bi_merge``, ``bi_fixup``);
- the tile step: ``m := mul(rowmax, c)`` when it exceeds the running max by more than the rescale threshold (8), else
  the running max stays; ``alpha = ex2(min(m_safe_old - m_safe, 0))``; ``p = ex2(fma(s, c, -m_safe))``;
  ``l = fma(l, alpha, row_sum_sigma(p))``;
- the merge ``l = fma(l_b, a2, mul(l_a, a1))``, ``O = fma(O_b, a2, mul(O_a, a1))`` with ``a = ex2(m - max(m_a, m_b))``,
  then ``O * rcp(l) + 0`` and ``Stats = m + lg2(l)`` (natural: times ln 2); a sink is one more merge after the last chunk.

Placements that keep the bits: the scheduler order, PackGQA and KV_CHUNK_SPLIT (one chunk per CTA, then the fixup).
"""

from dataclasses import dataclass, replace

from cudnn import data_type

from .contract import Geometry as _SingleQGeometry

NAME = "sdpa_fwd_sm100_bi"
TILE_KEYS = 128
CHUNK_TILES = 4
CHUNK_KEYS = CHUNK_TILES * TILE_KEYS
# D256 folds longer chunks: its prefill merges every finished chunk through the merged-O scratch (the CTA pair's TMEM is
# full), so a chunk pays that round trip once per D256_CHUNK_TILES tiles.
D256_CHUNK_TILES = 16


def chunk_tiles(d: int) -> int:
    """The class's absolute chunk length in 128-key tiles at head dim ``d``."""
    return D256_CHUNK_TILES if d > 128 else CHUNK_TILES


# The FMA-pipe exp2 on a quarter of each row's columns at D64 (pointwise.exp2_mixed). Off: it speeds the B200 up but
# slows the B300 down, and the class must compute the same bits on both.
E2E_D64 = False


def e2e_for(d: int) -> bool:
    return E2E_D64 and d <= 64


def split_domain(facts) -> bool:
    """Whether the split placement (KV_CHUNK_SPLIT) serves the graph: dense or padded queries."""
    return not facts.thd


def chunk_count(facts) -> int:
    """The split placement's CTA count per row: the absolute chunks of the launch's KV envelope (paged: the table
    capacity, rounded up to whole pages as the adapter launches it)."""
    s_kv = facts.s_kv
    if facts.has_paged_kv and facts.page_size:
        s_kv = -(-s_kv // facts.page_size) * facts.page_size
    return max(1, -(-s_kv // (chunk_tiles(facts.d_qk) * TILE_KEYS)))


def _thd_pack_builds(facts) -> bool:
    """Whether the build admits THD PackGQA on this class's fused one-CTA single-Q body: only the paged D128 prefill form
    (api_dsl's THD PackGQA check; the body's D64 form packs THD only under a split, which THD never takes here)."""
    from cudnn.sdpa.fwd.config_sm100 import supports_paged_prefill_cga1

    return supports_paged_prefill_cga1(
        (facts.d_qk, facts.d_v), device_cc=facts.device_cc, fp8=False, thd=True, paged=facts.has_paged_kv, split_kv=1, max_q=facts.s_q
    )


def in_domain(facts):
    return (
        facts.batch_invariant
        and facts.device_cc in ((10, 0), (10, 3))
        and not (facts.invalid or facts.is_backward or facts.is_fp8 or facts.is_mxfp8)
        and facts.dtype in (data_type.HALF, data_type.BFLOAT16)
    )


def mismatch(facts, knobs):
    if not facts.batch_invariant:
        return "serves only graphs that request the BATCH_INVARIANT numerical note"
    if not in_domain(facts):
        return "requires an SM100 / SM103 FP16/BF16 forward graph"
    return class_mismatch(facts, knobs)


def class_mismatch(facts, knobs):
    """The class's rules on a graph its architecture serves; shared with the Rubin row, which runs this body too."""
    if max(facts.d_qk, facts.d_v) > 128:
        return "the SM100 batch-invariant class serves head dims up to 128"
    # The row's capabilities say the same; the Rubin row derives from a body whose own exclusions key on its name.
    if (facts.d_qk, facts.d_v) not in ((64, 64), (128, 128)):
        return "the SM100 batch-invariant class serves exact D64 and D128, no padded envelope"
    if not facts.uniform_dtype:
        return "the batch-invariant class takes Q, K, V and O of one half type (no mixed FP8 K/V)"
    if facts.has_bias or facts.has_kv_mask or facts.has_score_max or facts.has_score_sum_exp:
        return "the batch-invariant class has no additive bias, KV mask or score side outputs"
    if facts.softmax_precision is not None and facts.softmax_precision != data_type.FLOAT:
        return "the batch-invariant class computes the softmax in FP32"
    # An omitted scale is 1/sqrt(d_qk).
    if facts.scale is not None and not facts.scale > 0:
        return "the batch-invariant class requires a positive attn_scale"
    if knobs is not None:
        if knobs.tile_m not in (None, 128) or knobs.tile_n not in (None, 128):
            return "the batch-invariant class is the 128 x 128 tile"
        if knobs.cga not in (None, 1):
            return "the batch-invariant class runs one-CTA clusters"
        if knobs.pack_gqa and facts.thd and not _thd_pack_builds(facts):
            return "THD PackGQA on the fused single-Q body needs paged D128 with S_q > 1 on SM100"
        if knobs.kv_chunk_split:
            if facts.thd:
                return "KV_CHUNK_SPLIT serves dense or padded queries"
            if knobs.split_kv not in (None, chunk_count(facts)):
                return "KV_CHUNK_SPLIT runs one CTA per absolute 512-key chunk; SPLIT_KV is that count, never tuned"
        elif (knobs.split_kv or 1) != 1:
            return "the batch-invariant class splits KV only by absolute chunk (KV_CHUNK_SPLIT=1)"
    return None


@dataclass(frozen=True)
class Geometry(_SingleQGeometry):
    implementation: str = NAME

    def configure_params(self, params):
        return replace(super().configure_params(params), batch_invariant=1)


def lower(spec, facts, knobs, *, lower_impl, knob_type):
    knobs = knobs or knob_type()
    if knobs.sched_policy is None:
        knobs = replace(knobs, sched_policy=0)
    knobs = replace(knobs, split_kv=chunk_count(facts) if knobs.kv_chunk_split else 1)
    d_flavor = 64 if max(facts.d_qk, facts.d_v) <= 64 else 128
    # Early Q release needs O out of the Q slab: the dense direct store or the split's partials; THD keeps the staged store.
    geometry = Geometry(d_flavor=d_flavor, head_dim=128, early_q=not facts.thd)
    return lower_impl(spec, facts, geometry.canonical_knobs(knobs), selected_kernel=geometry)
