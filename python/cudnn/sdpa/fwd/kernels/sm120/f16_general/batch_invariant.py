# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The SM120 / SM121 batch-invariant SDPA forward class on the general half body.

Served only to graphs that request the ``BATCH_INVARIANT`` numerical note. A row's O and Stats bits then depend only on
its own Q, K, V, position, the head dims, the mask and the dtype: never on the batch, its neighbours, the Q length, the
paged / ragged / dense layout, the SM count or the plan's placement knobs. The arithmetic is the general body's
(``f16_general/kernel.py``) with its KV tile fixed at ``TILE_KEYS`` and no KV split: per row, the absolute
``TILE_KEYS``-key tiles from the one holding the row's last visible key down to key 0, one ``online_softmax`` step each,
then ``O / l`` and the sink. A tile wholly past the row's last visible key (a longer row of the same CTA) leaves the
state ``(-inf, 0, 0)``, and the paged / ragged / padded loaders zero every row past ``seq_len_kv``, so neither the CTA's
query tile nor the layout reaches the bits. Placements that keep them: the query tile (64 or 128 rows), the scheduler
order and dense PackGQA.

Bits are promised per architecture: this class does not match the SM90 / SM100 classes' chunked arithmetic.
"""

from dataclasses import dataclass, replace

from cudnn import data_type

from ..half_exact_contract import GENERAL, HalfGeometry
from .contract import QUERY_TILES

NAME = "sdpa_fwd_sm120_bi"
TILE_KEYS = 128
# Every head pair whose 128-key K + V tile fits the SM120 parts' shared memory (config_sm120.smem_bytes).
D_SHAPES = frozenset({(64, 64), (128, 128)})
DEVICE_CCS = ((12, 0), (12, 1))


def split_domain(facts) -> bool:
    """The class has no split placement: one CTA walks a row's whole KV range."""
    return False


def chunk_count(facts) -> int:
    return 1


def in_domain(facts):
    return (
        facts.batch_invariant
        and facts.device_cc in DEVICE_CCS
        and not (facts.invalid or facts.is_backward or facts.is_fp8 or facts.is_mxfp8)
        and facts.dtype in (data_type.HALF, data_type.BFLOAT16)
    )


def mismatch(facts, knobs):
    if not facts.batch_invariant:
        return "serves only graphs that request the BATCH_INVARIANT numerical note"
    if not in_domain(facts):
        return "requires an SM120 / SM121 FP16/BF16 forward graph"
    if (facts.d_qk, facts.d_v) not in D_SHAPES:
        return "the SM120 batch-invariant class serves D64 and D128"
    if facts.kv_dtype not in (None, data_type.HALF, data_type.BFLOAT16):
        return "the SM120 batch-invariant class serves FP16 / BF16 K/V"
    if facts.softmax_precision is not None and facts.softmax_precision != data_type.FLOAT:
        return "the batch-invariant class computes the softmax in FP32"
    # An omitted scale is 1/sqrt(d_qk).
    if facts.scale is not None and not facts.scale > 0:
        return "the batch-invariant class requires a positive attn_scale"
    return knob_mismatch(facts, knobs)


def knob_mismatch(facts, knobs):
    """Why a supplied knob value is one the class does not run; an omitted one is filled by ``Geometry``."""
    if knobs is None:
        return None
    if knobs.tile_m not in (None, *QUERY_TILES):
        return f"the SM120 batch-invariant class runs the general body's {QUERY_TILES}-row query tiles"
    if knobs.tile_n not in (None, TILE_KEYS):
        return f"the SM120 batch-invariant class walks {TILE_KEYS}-key tiles"
    if knobs.cga not in (None, 1):
        return "the batch-invariant class runs one-CTA clusters"
    if knobs.kv_chunk_split or knobs.split_kv not in (None, 1):
        return "the SM120 batch-invariant class does not split KV"
    if knobs.pack_gqa and facts.thd:
        return "PackGQA on the SM120 general body serves dense queries"
    return None


@dataclass(frozen=True)
class Geometry(HalfGeometry):
    """The general body at the class's fixed KV tile, unsplit."""

    def canonical_knobs(self, knobs):
        return replace(super().canonical_knobs(knobs), tile_n=TILE_KEYS, split_kv=1, kv_chunk_split=None)


def lower(spec, facts, knobs, *, lower_impl, knob_type):
    knobs = knobs or knob_type()
    geometry = Geometry(GENERAL, knobs.tile_m or QUERY_TILES[-1])
    return lower_impl(spec, facts, geometry.canonical_knobs(knobs), selected_kernel=geometry)
