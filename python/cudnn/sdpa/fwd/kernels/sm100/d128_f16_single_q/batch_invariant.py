# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The SM100 / SM103 batch-invariant SDPA forward class on the half single-Q body.

Served only to graphs that request the ``BATCH_INVARIANT`` numerical note. A row's O and Stats bits then depend only on
its own Q, K, V, position, the head dims, the mask and the dtype: never on the batch, its neighbours, the Q length, the
paged or dense layout, the SM count or the plan's placement knobs. Per row, with ``c = scale * log2(e)`` and the state in
scaled units:

- absolute 128-key tiles, folded in ascending order inside absolute 512-key chunks from ``(-inf, 0, +0)``; the chunks are merged in ascending order (``kernel._bi_merge``, ``bi_fixup``);
- the tile step: ``m := mul(rowmax, c)`` when it exceeds the running max by more than the rescale threshold (8), else
  the running max stays; ``alpha = ex2(min(m_safe_old - m_safe, 0))``; ``p = ex2(fma(s, c, -m_safe))``;
  ``l = fma(l, alpha, row_sum_sigma(p))``;
- the merge ``l = fma(l_b, a2, mul(l_a, a1))``, ``O = fma(O_b, a2, mul(O_a, a1))`` with ``a = ex2(m - max(m_a, m_b))``,
  then ``O * rcp(l) + 0`` and ``Stats = m + lg2(l)`` (natural: times ln 2); a sink is one more merge after the last chunk.

Placements that keep the bits: the scheduler order, PackGQA and KV_CHUNK_SPLIT (one chunk per CTA, then the fixup).

That is the decode-optimized class. The prefill-optimized class (``sdpa(batch_invariant="prefill_optimized")``) is the
same tile step with one chunk over all of a row's key tiles: no merge but the finish's, and no KV split. Its bits differ
from the decode-optimized class's.
"""

from dataclasses import dataclass, replace

from cudnn import data_type

from .contract import Geometry as _SingleQGeometry

NAME = "sdpa_fwd_sm100_bi"
# TemplateParams.batch_invariant per class: the body folds absolute CHUNK_TILES chunks (1) or one chunk (2).
BI_DECODE_OPTIMIZED = 1
BI_PREFILL_OPTIMIZED = 2


def template_class(facts) -> int:
    return BI_PREFILL_OPTIMIZED if facts.bi_class == "prefill_optimized" else BI_DECODE_OPTIMIZED


TILE_KEYS = 128
CHUNK_TILES = 4
CHUNK_KEYS = CHUNK_TILES * TILE_KEYS


def chunk_tiles(d: int) -> int:
    """The class's absolute chunk length in 128-key tiles at head dim ``d``: the same at every head dim. A longer D256
    chunk would save its prefill a merged-O round trip per chunk, but caps a short cache's decode split count."""
    return CHUNK_TILES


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


def thd_pack_builds(facts) -> bool:
    """Whether the build admits THD PackGQA on this class's fused one-CTA single-Q body: the D128 prefill form, paged or
    ragged (api_dsl's THD PackGQA check; the body's D64 form packs THD only under a split, which THD never takes here)."""
    from cudnn.sdpa.fwd.config_sm100 import supports_bi_ragged_d128_thd_pack_gqa, supports_paged_prefill_cga1

    form = dict(device_cc=facts.device_cc, fp8=False, thd=True, paged=facts.has_paged_kv, split_kv=1, max_q=facts.s_q)
    if supports_paged_prefill_cga1((facts.d_qk, facts.d_v), **form):
        return True
    return facts.bi_class != "prefill_optimized" and supports_bi_ragged_d128_thd_pack_gqa((facts.d_qk, facts.d_v), **form)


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


# Pages of fewer keys than this are gathered by the warps one page at a time instead of by TMA.
TMA_MIN_PAGE = 8


def warp_gathered(facts) -> bool:
    """Whether this graph's K / V pages are gathered by the warps (pages below TMA_MIN_PAGE keys) rather than by TMA."""
    return bool(facts.has_paged_kv) and facts.page_size < TMA_MIN_PAGE


def class_mismatch(facts, knobs):
    """The class's rules on a graph its architecture serves; shared with the Rubin row, which runs this body too."""
    if max(facts.d_qk, facts.d_v) > 128:
        return "the SM100 batch-invariant class serves head dims up to 128"
    if template_class(facts) == BI_PREFILL_OPTIMIZED and facts.kv_dtype not in (data_type.HALF, data_type.BFLOAT16):
        return "the prefill-optimized batch-invariant class serves FP16 / BF16 K/V"
    key_input = "key_ranges" if facts.key_mask_format == "ranges" else "key_mask"
    if template_class(facts) == BI_PREFILL_OPTIMIZED and facts.has_key_mask:
        return f"the prefill-optimized batch-invariant class does not take a {key_input}"
    if facts.has_key_mask and facts.kv_dtype not in (data_type.HALF, data_type.BFLOAT16):
        return f"{key_input} on the batch-invariant class serves FP16 / BF16 K/V"
    if warp_gathered(facts):
        if (facts.d_qk, facts.d_v) not in ((64, 64), (128, 128)):
            return "pages below 8 keys are gathered on the D64 and D128 tiles only"
        if facts.kv_dtype not in (data_type.HALF, data_type.BFLOAT16):
            return "pages below 8 keys are gathered for FP16 / BF16 K/V only"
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
        if knobs.pack_gqa and facts.thd and not thd_pack_builds(facts):
            return "THD PackGQA on the fused single-Q body needs D128 with S_q > 1"
        if knobs.kv_chunk_split:
            if knobs.kv_chunk_split == 2:
                return "KV_CHUNK_SPLIT=2 (the persistent live-chunk walk) is the swap-AB placement's form"
            if facts.bi_class == "prefill_optimized":
                return "the prefill-optimized class folds each row in one CTA (no KV split)"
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
    bi_class: int = BI_DECODE_OPTIMIZED
    # The plan's programmatic-dependent-launch form (the attention and its ordered fixup), read by the lowering.
    use_pdl: bool = False

    def configure_params(self, params):
        return replace(super().configure_params(params), batch_invariant=self.bi_class)


def pdl_form(facts, split_kv) -> bool:
    """Whether a placement of the class launches with PDL. A split sink folds in the combine entries that carry no PDL form
    (api_dsl declines that pair), so such a plan launches plain."""
    from cudnn.frost.pdl import graph_pdl_default

    return graph_pdl_default() and not (facts.has_sink and split_kv > 1)


def lower(spec, facts, knobs, *, lower_impl, knob_type):
    knobs = knobs or knob_type()
    if knobs.sched_policy is None:
        knobs = replace(knobs, sched_policy=0)
    knobs = replace(knobs, split_kv=chunk_count(facts) if knobs.kv_chunk_split else 1)
    d_flavor = 64 if max(facts.d_qk, facts.d_v) <= 64 else 128
    # Early Q release needs O out of the Q slab: the direct store (dense, or decode-optimized THD at its sequence's origin on
    # the measured SM100 / SM103) or the split's partials.
    bi_class = template_class(facts)
    early_q = not facts.thd or (bi_class == BI_DECODE_OPTIMIZED and facts.device_cc in ((10, 0), (10, 3)))
    geometry = Geometry(d_flavor=d_flavor, head_dim=128, early_q=early_q, bi_class=bi_class, use_pdl=pdl_form(facts, knobs.split_kv))
    return lower_impl(spec, facts, geometry.canonical_knobs(knobs), selected_kernel=geometry)
