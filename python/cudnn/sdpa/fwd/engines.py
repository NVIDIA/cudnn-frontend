# Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT

"""FROST SDPA-forward capability declarations + spec table.

One engine per architecture x phase x geometry, named

    sdpa_fwd_<phase>_sm<arch>[_d<dqk>[x<dv>]]

(dtype is NOT part of the identity: a cell's engine serves every dtype its
kernel handles — fp16 and bf16 today — via ``Capabilities.dtypes``.)

The shared analyzer (``cudnn.sdpa.graph_analyzer.analyze``) parses the graph
once into :class:`SdpaGraphFacts`; each engine's probe is a cheap field-by-field
candidate match against its :class:`Capabilities` row below. Architecture
resource feasibility remains a lowering responsibility. Adding an engine is
one ``Capabilities``/spec row plus (usually) one kernel template.

New implementation rows identify one main body and its local variants. Their
``lower`` hook consumes an immutable selection and returns an executor through
the shared parser/binder/launch framework. A fixed helper chain (for example
THD descriptor setup, attention, and split combine) remains one engine.
Performance selection lives in heuristics. Unmigrated legacy rows still select
among multiple bodies internally; the explicit half D256, wide-half and FP8 D256/D512
rows are the migration boundary, not a claim that every row already follows it.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, replace
from functools import lru_cache, partial
from typing import Any, Callable, Optional, Tuple

import cudnn

from cudnn.frost.tile_dsl.constants import SCHED_LPT, SCHED_LPT_L2, SCHED_NATURAL
from cudnn.sdpa.native_sm80 import SM80_ROW_PARTS
from cudnn.frost.buffers import CUTEDSL_MIN_VERSION, cutedsl_arch_requirement_error, cutedsl_compiler_requirement_error, cutedsl_state, cutedsl_too_old
from cudnn.sdpa import band
from .kernels.sm90.d64_f16_one_wg import contract as _sm90_d64_owner
from .kernels.sm90.f16_three_wg import contract as _sm90_three_wg_owner
from .kernels.sm90.f16_three_wg import batch_invariant as _sm90_bi_owner
from .kernels.sm90.d128_f16_multi_q import contract as _sm90_d128_owner
from .kernels.sm80.f16_k_prefetch import contract as _sm80_k_prefetch
from .kernels.sm90.d128_f16_multi_q import contract_fp8 as _sm90_d128_fp8_owner
from .kernels.sm90.decode_fp8 import contract as _sm90_decode_fp8_owner
from .kernels.sm90.d192x128_f16_multi_q import contract as _sm90_d192_128_owner
from cudnn.sdpa import graph_analyzer as ga
from cudnn.sdpa.fwd.config_common import decode_tile_packs_whole
from cudnn.sdpa.fwd.config_sm80 import KV_FP8_D_SHAPES as _SM80_FP8_KV_D_SHAPES, graph_tile_domains as _sm80_graph_tile_domains
from cudnn.sdpa.fwd.config_sm100 import (
    d256_mxfp8_pair_leg,
    supports_d64_fp8_swap_ab,
    supports_dense_fp8_swap_ab,
    SM100_SCORE_STATS_SHAPES,
    SM100_THD_PACK_GQA_SHAPES,
    SM100_PAGED_FP8_THD_SHAPES,
    d256_wide_decode_launch,
    decode_d256_q_tile,
    pack_gqa_supported,
    supports_paged_prefill_cga1,
    supports_paged_d256_pack_gqa,
    supports_nonpaged_d128_thd_prefill,
    supports_sm100_nonpaged_d128_thd_single_cta,
    supports_paged_d128_partial_pack_gqa,
    supports_nonpaged_d128_thd_pack_gqa,
    supports_thd_split,
    supports_scalar_kv_tail_split,
    supports_quantized_split_sink,
    supports_thd_split_sink,
)
from cudnn.sdpa.fwd.config_sm100 import (
    SM100_BIAS_D_SHAPES,
    SM100_GMEM_BIAS_D_SHAPES,
    SM100_MASKED_D_SHAPES,
    SM100_DENSE_ONLY_D_SHAPES,
    SM100_NATIVE_D576_SHAPE,
    SM100_FP32_VECTOR_WITH_BIAS_TILE_N,
    SM100_SMALL_D_CGAS,
    SM100_TILE_NS_BY_D_SHAPE,
    sm100_bias_mode_pick,
    sm100_bias_resident_s_kv_max,
    sm100_tile_n_pick,
)
from cudnn.sdpa.fwd.config_d128_family import BIAS_MODE_RESIDENT, BIAS_MODE_STREAMED
from cudnn.sdpa.fwd import config_sm107 as _config_sm107
from cudnn.sdpa.fwd.kernels.sm107 import d512_half_contract as _sm107_wide_half
from cudnn.sdpa.fwd.kernels.sm107 import small_half_contract as _sm107_small_half
from cudnn.sdpa.fwd.kernels.sm107 import mid_half_contract as _sm107_mid_half
from cudnn.sdpa.fwd.kernels.sm107 import shared_half_contract as _sm107_shared_half

_SM107_HALF_IMPLEMENTATIONS = _sm107_small_half.IMPLEMENTATIONS | _sm107_mid_half.IMPLEMENTATIONS | _sm107_shared_half.IMPLEMENTATIONS
from cudnn.sdpa.fwd.kernels.sm100.d256_f16_contract import (
    LOOKAHEAD as _D256_LOOKAHEAD,
    SWAP_AB as _D256_SWAP_AB,
    IMPLEMENTATIONS as _D256_IMPLEMENTATIONS,
    in_pilot_domain as _in_d256_pilot_domain,
    mismatch as _d256_implementation_mismatch,
)
from .kernels.sm100.d512_f16_contract import (
    ROLE_SPLIT as _D512_ROLE_SPLIT,
    TWO_BY_TWO as _D512_TWO_BY_TWO,
    IMPLEMENTATIONS as _D512_IMPLEMENTATIONS,
    mismatch as _d512_implementation_mismatch,
)
from .kernels.sm100.d192_fp8_multi_q.contract import (
    NAME as _D192_FP8_MULTI_Q,
    mismatch as _d192_fp8_implementation_mismatch,
)
from .kernels.sm100.d128_mxfp8_multi_q import contract as _d128_mxfp8_owner
from .kernels.sm100.d192_mxfp8_multi_q import contract as _d192_mxfp8_owner
from .kernels.sm100.d256_mxfp8_single_q.contract import (
    NAME as _D256_MXFP8_SINGLE_Q,
    mismatch as _d256_mxfp8_implementation_mismatch,
)
from .kernels.sm100.d256_fp8_single_q.contract import (
    NAME as _D256_FP8_SINGLE_Q,
    in_domain as _sm100_d256_fp8_domain,
    mismatch as _d256_fp8_implementation_mismatch,
)
from .kernels.sm100.d512_fp8_role_split.contract import (
    NAME as _D512_FP8_ROLE_SPLIT,
    mismatch as _d512_fp8_implementation_mismatch,
)
from .kernels.sm100 import d512_mxfp8_contract as _d512_mxfp8
from .kernels.sm100.d128_fp8_multi_q import contract as _small_fp8_multi_q
from .kernels.sm107.d512_fp8_role_split import contract as _sm107_d512_fp8_owner
from .kernels.sm107.d192_fp8_multi_q import contract as _sm107_d192_fp8_owner
from .kernels.sm107.d256_fp8_single_q import contract as _sm107_d256_fp8_owner
from .kernels.sm107.d128_fp8_multi_q import contract as _sm107_small_fp8_owner
from .kernels.sm107.d128_fp8_swap_ab import contract as _sm107_swap_fp8_owner
from .kernels.sm107 import mxfp8_contract as _sm107_mxfp8
from .kernels.sm100.d128_fp8_dual_kv import contract as _small_fp8_dual_kv
from .kernels.sm100.d128_fp8_swap_ab import contract as _small_fp8_swap_ab
from .kernels.sm100.small_fp8_contract import in_domain as _sm100_small_fp8_domain
from .kernels.sm107.small_fp8_contract import in_domain as _sm107_small_fp8_domain
from .kernels.sm100.d192_f16_multi_q import contract as _d192_half_multi_q
from .kernels.sm100.d128_f16_single_q import contract as _half_single_q
from .kernels.sm100.d128_f16_single_q import batch_invariant as _sm100_bi_owner
from .kernels.sm100.d128_f16_single_q import batch_invariant_quad as _sm100_bi_quad_owner
from .kernels.sm100.d256_f16_swap_ab import batch_invariant as _sm100_bi_swap_owner
from .kernels.sm100.d256_f16_lookahead import batch_invariant as _sm100_bi_lookahead_owner
from .kernels.sm107.shared_f16_single_q import batch_invariant as _sm107_bi_owner
from .kernels.sm107.shared_d256_f16_lookahead import batch_invariant as _sm107_bi_lookahead_owner
from .kernels.sm107.shared_f16_single_q import batch_invariant_quad as _sm107_bi_quad_owner
from .kernels.sm107.shared_f16_swap_ab import batch_invariant as _sm107_bi_swap_owner
from .kernels.sm107.shared_f16_swap_ab import contract as _sm107_shared_swap_owner
from .kernels.sm120.f16_general import batch_invariant as _sm120_bi_owner
from .kernels.sm100.d128_f16_multi_q import contract as _small_half_multi_q
from .kernels.sm100.d256_f16_lookahead import contract as _sm100_lookahead_owner
from .kernels.sm100.d512_f16_2x2 import contract as _sm100_2x2_owner
from .kernels.sm107.d512_f16_2x2 import contract as _sm107_2x2_owner
from .kernels.sm100.d128_f16_multi_q import batch_invariant as _sm100_bi_multi_q_owner
from .kernels.sm100.d64_f16_quadrant import contract as _half_quadrant

_SMALL_FP8_CONTRACTS = {module.NAME: module for module in (_small_fp8_multi_q, _small_fp8_dual_kv, _small_fp8_swap_ab)}
_HALF_CONTRACTS = {module.NAME: module for module in (_d192_half_multi_q, _half_single_q, _small_half_multi_q, _half_quadrant)}

from .kernels.sm120.d512_f16_paired.contract import (
    DEVICE_CCS as _SM120_DEVICE_CCS,
    NAME as _SM120_D512_PAIRED,
    mismatch as _sm120_d512_paired_mismatch,
)
from .kernels.sm120.d512_fp8_paired.contract import (
    NAME as _SM120_D512_FP8_PAIRED,
    mismatch as _sm120_d512_fp8_paired_mismatch,
)
from .kernels.sm120.d512_mxfp8_paired.contract import (
    NAME as _SM120_D512_MXFP8_PAIRED,
    mismatch as _sm120_d512_mxfp8_paired_mismatch,
)
from .kernels.sm120.quantized_general_contract import (
    FP8 as _SM120_FP8_GENERAL,
    IMPLEMENTATIONS as _SM120_QUANT_GENERAL_IMPLEMENTATIONS,
    MXFP8 as _SM120_MXFP8_GENERAL,
    SHAPES as _SM120_QUANT_GENERAL_SHAPES,
    mismatch as _sm120_quant_general_mismatch,
)
from .kernels.sm80.half_flavor_contract import (
    IMPLEMENTATIONS as _SM80_HALF_IMPLEMENTATIONS,
    SHAPES as _SM80_HALF_SHAPES,
    mismatch as _sm80_half_mismatch,
)
from .kernels.sm120.half_exact_contract import (
    ALL_COMPUTE as _SM120_D256_ALL_COMPUTE,
    D256 as _SM120_D256,
    GENERAL as _SM120_F16_GENERAL,
    IMPLEMENTATIONS as _SM120_HALF_EXACT_IMPLEMENTATIONS,
    KEY_GROUP as _SM120_DECODE_KEY_GROUP,
    SHAPES as _SM120_HALF_EXACT_SHAPES,
    explicit_geometry as _sm120_half_exact_explicit_geometry,
    mismatch as _sm120_half_exact_mismatch,
)

from cudnn.sdpa.fwd.config_sm107 import (
    KV_MASK_ADDITIVE_GRANULE_ELEMS,
    SM107_BIAS_D_SHAPES,
    SM107_EPILOGUE_GATE_SHAPES,
    SM107_F16_SMALL_D_SHAPES,
    SM107_F16_THD_SHAPES,
    SM107_FP8_THD_SHAPES,
    SM107_FP8_SPLIT_SHAPES,
    SM107_MXFP8_SPLIT_SHAPES,
    supports_fp8_padded_split,
    SM107_FP8_PACK_GQA_SHAPES,
    SM107_MXFP8_THD_SHAPES,
    SM107_SCORE_STATS_SHAPES,
    SM107_SMALL_D_CGAS,
    SM107_FP32_VECTOR_WITH_BIAS_TILE_N,
    SM107_TILE_NS_BY_D_SHAPE,
    SM107_FP8_TILE_NS_BY_D_SHAPE,
    supports_native_d128_narrow_tile,
    supports_native_d128_single_q,
)
from cudnn.sdpa.fwd.config_sm120 import (
    D256_FLAVOR as _SM120_D256_FLAVOR,
    D512_FLAVOR,
    WIDE_F16_FLAVORS,
    GENERAL_HEAD_TILE_MAX as _SM120_GENERAL_HEAD_TILE_MAX,
    HEAD_TILE_GRANULE as _SM120_HEAD_TILE_GRANULE,
    SEQ_Q_TILES as _SM120_SEQ_Q_TILES,
    PAGED_D_SHAPES as _SM120_PAGED_D_SHAPES,
    THD_PACK_GQA_SHAPES as _SM120_THD_PACK_GQA_SHAPES,
    paged_head_dims_supported as _sm120_paged_head_dims_supported,
    decode_kv_stage as _sm120_decode_kv_stage,
    head_tiles as _sm120_head_tiles,
    is_decode_tile as _sm120_is_decode_tile,
    tile_domain as _sm120_tile_domain,
    supports_mxfp8_split_sink,
)

# The DSL adapters (api_dsl) and cuda.bindings are LOWERING dependencies, not
# support-check ones: importing them here would drag the CuTe DSL (~1.0 s, 357
# modules) into every process that merely asks whether an engine could serve a
# graph. ENGINE_SPECS therefore names its adapter, and _adapter() resolves it
# at build time. The SM107 target gate lazily probes the DSL once; other
# capability checks stay import-free.
_SM100 = "SdpaFwdDslSm100"
_SM120 = "SdpaFwdDslSm120"
_SM80 = "SdpaFwdDslSm80"
_SM80_LATER_PARTS = "SdpaFwdDslSm80LaterParts"
# The rows that lower straight onto the SM80 adapter: the SM80 row and the rows of the later parts that run its bodies.
SM80_KERNEL_ROWS = frozenset({"sdpa_fwd_prefill_sm80", "sdpa_fwd_prefill_sm80_later_parts"})
_SM90 = "SdpaFwdDslSm90"


def _adapter(name: str):
    from cudnn.sdpa.fwd import api_dsl

    return getattr(api_dsl, name)


def _cuda_driver():
    from cuda.bindings import driver

    return driver


_LOG = logging.getLogger(__name__)

# Arch ranges the spec rows below serve, inclusive, encoded major*10 + minor as
# in engines/manifest.py. RANGES, not the exact device families that exist
# today: an sm100 kernel runs on the whole sm100 line, so enumerating members
# silently declines the parts that ship later. The SM100-line rows stop at 106
# and name Thor (sm110: an SM100-class part, the same 227 KiB SMEM carveout) in
# ``Capabilities.sm_extra``; the Rubin rows own 107-109 (Thor cannot run the
# Rubin kernels, which assume Rubin's 327 KiB carveout).
# Within the range, cc10.3+ additionally enables the fused LDTM.STAT row-max for
# MXFP8 — handled in the lowering, from the device capability.
_BLACKWELL = (100, 119)
_RUBIN = (107, 109)
_THOR = 110
_THD_ORIGIN_CCS = ((10, 0), (10, 3), (11, 0))  # the SM100-line parts whose THD graphs compile the independent-origin specialization
_BLACKWELL_GEFORCE = (120, 129)


@dataclass(frozen=True)
class SdpaFwdKnobs:
    """Per-plan tuning request for the SDPA-forward engines.

    Typed fields internally; ``None`` means "no preference". Travels as
    ``PlanConfig.knobs``; each engine's :class:`Capabilities` row advertises the
    domain it honors, and the probe rejects the engine for any request outside
    that domain (a knob is honored or the engine is ineligible — never silently
    degraded).

    At the public surface every tuning field is one ``cudnn.knob_type`` of the
    shared vocabulary (``to_public`` / ``from_public``), the same dict shape a
    backend plan reports: ``tile_m/tile_n`` and ``cga`` reuse the backend's
    ``TILE_M`` / ``TILE_N`` / ``TILE_CGA_M`` (a cga of 2 IS a 2-CTA M-cluster,
    the backend's own encoding of its 2-CTA SDPA variant); ``sched_policy``,
    ``pack_gqa`` and ``split_kv`` are frontend-only types (the backend's
    split-KV counterpart, ``STREAM_K``, is an on/off mode, not a chunk count,
    hence the distinct ``SPLIT_KV``); ``cluster_reduce`` is the frontend-only
    ``CLUSTER_K_REDUCE``, read here against ``SPLIT_KV``.

    Knobs are performance-only: every value computes the same function, so an
    autotuner may pick any of them. The softmax accumulator precision (the
    cc 10.7 f16x2 exponent arm) changes numerics and is therefore NOT a knob: it
    is the ``sdpa(..., softmax_precision=)`` op attribute, read from the graph
    into ``SdpaGraphFacts.softmax_precision`` and gated by each row's
    ``Capabilities.softmax_precisions`` in :func:`mismatch`.
    """

    sched_policy: Optional[int] = None  # tile-scheduler policy (SCHED_NATURAL, ...)
    tile_m: Optional[int] = None  # Q sequence tile width
    tile_n: Optional[int] = None  # KV sequence tile width
    cga: Optional[int] = None  # physical cluster M width; legacy wide rows retain their historical pair encoding
    pack_gqa: Optional[bool] = None  # Head packing for GQA/MQA
    # KV-split count: each Q tile's KV range cut into this many chunks, each
    # run by its own CTA, recombined by the split_combine pass. 1 = off.
    split_kv: Optional[int] = None
    # Warp-specialization topology: 0 = existing topology, 1 = one full Q tile.
    warp_spec_cfg: Optional[int] = None
    # Explicit MMA operand orientation; unset preserves the existing lowering.
    swap_ab: Optional[int] = None
    # Reduce the split_kv partials inside the launch: the chunks of one unit run as one thread-block cluster and fold their
    # partials there, in the separate reduction pass's own order, instead of a second launch. None and False are the
    # two-launch form. Meaningful with split_kv > 1 only; a row that cannot run it for the plan declines the request.
    cluster_reduce: Optional[bool] = None
    # Batch-invariant rows only: fold every chunk in the row's CTA (None / 0), run each absolute KV chunk in its own CTA
    # (1), or walk the live chunks on a fixed SM-sized grid (2); the ordered fixup folds the split forms. The same bits
    # every way; split_kv then is the chunk count.
    kv_chunk_split: Optional[int] = None
    # The engine chooses the split count at execute from the live sizes (True); split_kv then only marks the split path.
    # None / False: split_kv is the count, as recorded.
    split_kv_runtime: Optional[bool] = None

    # The 0/1 knobs: a public record carries them as ints, the native field is a bool.
    _BOOL_KNOBS = ("pack_gqa", "cluster_reduce", "split_kv_runtime")
    # Enumerated int knobs: field -> admitted values.
    _ENUM_KNOBS = {"kv_chunk_split": (0, 1, 2)}

    # field name -> cudnn.knob_type member name (resolved lazily: the compiled
    # module is not importable at class-definition time in every build).
    _PUBLIC_KNOBS = (
        ("sched_policy", "SCHED_POLICY"),
        ("tile_m", "TILE_M"),
        ("tile_n", "TILE_N"),
        ("cga", "TILE_CGA_M"),
        ("pack_gqa", "PACK_GQA"),
        ("split_kv", "SPLIT_KV"),
        ("warp_spec_cfg", "WARP_SPEC_CFG"),
        ("swap_ab", "SWAP_AB"),
        ("cluster_reduce", "CLUSTER_K_REDUCE"),
        ("kv_chunk_split", "KV_CHUNK_SPLIT"),
        ("split_kv_runtime", "SPLIT_KV_RUNTIME"),
    )

    def to_public(self) -> dict:
        """``{cudnn.knob_type: int}`` for every tuning field that is set (bools as 0/1)."""
        kt = cudnn.knob_type
        out = {}
        for field, member in self._PUBLIC_KNOBS:
            value = getattr(self, field)
            if value is not None:
                out[getattr(kt, member)] = int(value)
        return out

    @classmethod
    def from_public(cls, public: dict) -> "SdpaFwdKnobs":
        """Inverse of :meth:`to_public`. Rejects knob types this operation has no field for."""
        kt = cudnn.knob_type
        by_type = {getattr(kt, member): field for field, member in cls._PUBLIC_KNOBS}
        kwargs = {}
        for knob, value in public.items():
            knob = kt(int(knob)) if not isinstance(knob, kt) else knob
            field = by_type.get(knob)
            if field is None:
                raise ValueError(f"knob {knob.name} is not a tuning axis of the SDPA-forward engines")
            if isinstance(value, bool):
                if field not in cls._BOOL_KNOBS and field not in cls._ENUM_KNOBS:
                    raise ValueError(f"knob {knob.name} value must be an int, got {value!r}")
                value = int(value)
            if not isinstance(value, int):
                # A persisted record carries ints; "0" or 1.0 would round-trip to
                # a different native knob than the one recorded.
                raise ValueError(f"knob {knob.name} value must be an int, got {value!r}")
            if field in cls._BOOL_KNOBS and value not in (0, 1):
                raise ValueError(f"knob {knob.name} must be 0 or 1, got {value}")
            if field in cls._ENUM_KNOBS and value not in cls._ENUM_KNOBS[field]:
                raise ValueError(f"knob {knob.name} must be one of {cls._ENUM_KNOBS[field]}, got {value}")
            kwargs[field] = bool(value) if field in cls._BOOL_KNOBS else value
        return cls(**kwargs)


@dataclass(frozen=True)
class Capabilities:
    """What one ENGINE can serve — the envelope of graphs (and, later, requested
    tuning knobs) its lowering can honor. An engine spanning several kernels
    declares the union its lowering can actually deliver. Compared
    field-by-field against SdpaGraphFacts in the probe."""

    # Arch RANGE, inclusive, encoded major*10 + minor as in engines/manifest.py.
    # A range and not a set of exact device families: an sm100 kernel runs on
    # everything in the sm100 line, so enumerating the parts that exist today
    # silently declines the ones that ship tomorrow. Rubin (sm107) and Thor
    # (sm110) are meant to reuse these kernels and an exact set excluded both.
    sm_lo: int
    sm_hi: int
    phase: str
    # Head-dim DOMAIN. One engine per arch x dtype family: the head dim is a
    # LOWERING concern — the adapter picks the smallest kernel flavor whose
    # native shape covers the graph (api_dsl._pick_flavor) — not an engine
    # identity. ``d_shapes`` is the set of NATIVE flavor shapes (d_qk, d_v)
    # that lowering picks among.
    d_shapes: frozenset
    # Envelope + alignment rule. When > 0: any graph (d_qk, d_v) componentwise
    # <= some native shape AND a multiple of this is served via TMA
    # zero-padding — the kernel's descriptors carry the ACTUAL extents, so
    # padded contraction columns load as exact zeros (S/softmax unchanged) and
    # O stores past d_v are OOB-clipped. 8 = the TMA 16-byte global-stride
    # rule at 2 bytes/elem (f16/bf16), 16 = the same rule at 1 byte/elem
    # (per-tensor FP8), 1 = no constraint (the SM80 lowering pads host-side).
    # 0 = NO envelope: exact native shapes only (MXFP8, whose SF plumbing is
    # not audited for zero-padding).
    d_pad_multiple: int = 8
    # Shapes whose kernels carry the THD leg. None = THD (when the ``thd``
    # capability is set) serves the same head-dim domain as dense — the f16
    # THD compile key carries the head dims, so THD rides the envelope. A set
    # = THD graphs must match one of these NATIVE shapes exactly: the
    # quantized rows' packed THD compile key carries no head-dim entries
    # (native-tile contract), so their envelope is dense-only.
    thd_d_shapes: Optional[frozenset] = None
    # Per-native-shape ENVELOPE FLOOR: a tuple of ``((d_qk, d_v), min_dim)``
    # pairs (a tuple, not a dict, so the row stays hashable). A shape with a
    # floor serves graphs whose head dims are in ``(min_dim, shape]`` rather
    # than ``(0, shape]``, so a kernel whose geometry is tuned for a large head
    # dim does not silently swallow a much smaller graph at a multiple-x
    # zero-padding cost. The floor applies to BOTH head dims and only to
    # ENVELOPE matches — an exact ``d_shapes`` hit always passes. Example: the
    # d512 FP8 flavor floors at 256, so it serves (256, 512] on both dims
    # (at most 2x padding) and a d256 graph is declined rather than routed
    # onto it. ``()`` = no floors.
    d_envelope_floors: tuple = ()
    dtypes: frozenset = frozenset({cudnn.data_type.HALF, cudnn.data_type.BFLOAT16})  # cudnn.data_type, see graph_analyzer
    is_mxfp8: bool = False  # block-scale MXFP8 engine (FP8 in + per-32-block E8M0 SF)
    is_fp8: bool = False  # per-tensor FP8 engine (FP8 in + scalar descales)
    # O dtype domain, declared only by the quantized rows: elsewhere O must
    # equal Q, which facts.uniform_dtype already enforces.
    out_dtypes: frozenset = frozenset()
    # Block-scaled O domain (facts.o_block_scale): 0 = plain O; 16 = FP4_E2M1 O
    # + E4M3 scale per 16 d in ``sf_o``; 32 = FP8_E4M3 O + UE8M0 scale per 32.
    o_block_scales: frozenset = frozenset({0})

    # optional features a graph may request
    bias: bool = False
    dropout: bool = False
    score_mod: bool = False
    paged_kv: bool = False
    alibi: bool = False
    block_mask: bool = False
    rng_dump: bool = False
    score_max: bool = False  # per-row/tile score-max side output
    score_sum_exp: bool = False  # per-row/tile sum-of-exp side output
    # The row serves a runtime attn_scale (a pass-by-value FP32 scalar read at every execute) on every cc it runs on: a
    # positive one, or any sign on a kernel that derives the sign (RUNTIME_SCALE_SIGN). Routing it is placement's call.
    dynamic_scale: bool = True
    unfuse_fma: bool = False
    # Stats written as (max + ln(sum_exp)) * log2(e) (sdpa(stats_use_log2=True)): the
    # kernel epilogue (or the split-KV combine) scales the LSE by log2(e).
    stats_log2: bool = False
    seq_q_trim: bool = False
    right_band_widening: bool = False

    # The band axes a graph may request, as the PRE-MODEL declaration spelling:
    # causal (right bound 0), bottom-right anchor, sliding window (left bound),
    # right-band widening (right bound > 0).  They remain the spelling every
    # long-standing row uses and are mapped ONCE, in __post_init__ below, onto
    # ``band`` -- the canonical set this probe decides with.  A row that needs a
    # RESTRICTED claim (e.g. an unmasked-only future SM89 row) declares ``band``
    # directly and leaves these False; declaring both is allowed only while they
    # agree exactly, and disagreeing raises rather than one silently winning.
    causal: bool = False
    bottom_right: bool = False
    swa: bool = False
    padded: bool = False
    sink: bool = False
    # Optional dtype subset for sink support. None means every dtype served by
    # the engine; a subset lets one exact-shape flavor decline an unsupported
    # low-precision sink path without affecting its non-sink coverage.
    sink_dtypes: Optional[frozenset] = None
    stats: bool = False
    # The adapter accepts lse_tensor=None, so a stats-less graph needs no
    # dummy-LSE workspace chunk. Every row sets True. The SM100/SM120 kernels
    # None-specialize the LSE store (compiled out entirely); the SM80 kernels
    # still compute LSE into a kernel-internal buffer when unbound — a
    # pre-existing allocation on that path, tracked with its other
    # TemplateParams-conversion follow-ups.
    lse_optional: bool = False
    # Most THD forward lowerings derive addresses from compact length prefixes.
    # The SM100/SM103 ungated, unsplit CGA2 half D128/D256/D576 graph lowering
    # reads independent Q/O/Stats origins and nonpaged K/V origins; the SM90
    # D512 graph lowering reads independent Q/K/V/O/Stats origins. See
    # SUPPORT_MATRIX_TRACKER.md for this scope and the remaining sibling gaps;
    # thd=True alone does not promise support for padding between sequences.
    thd: bool = False
    # INT32 (B+1,) prefixes, read on device. THD and dense storage have
    # independent lowerings; a THD claim alone does not enable dense readers.
    cu_seq_len: bool = False
    # Dense padded + stats: the per-batch seq_len_q LSE trim (padded q-rows
    # write LSE=-inf / O=0, cuDNN >= 9.14). Every kernel carries the dense
    # padded-Q trim itself (a graph with per-batch Q lengths compiles the
    # SEQ_Q_LENS_PRESENT specialization), so there is no separate capability.
    padded_stats: bool = False
    # Whether the row serves s_q == 1 (decode-shaped) graphs.
    decode: bool = True

    # Escape hatch for kernels whose persistent multi-wave rescheduling is
    # numerically invalid: eligible only when the whole grid fits in one wave
    # (B*H_q*ceil(S_q/512) <= SM_count / CTA_MMA). NO CURRENT ROW SETS THIS.
    # Historical user: the fp8 d128 row, whose multi-wave wrong-O bug (14-19%
    # mismatched elements, some tiles left unwritten NaN) was root-caused to
    # the classic-pipeline TMEM stats race — the next tile's prologue BMM1
    # overwrote the S_acc-head (total_max, total_sum) before the correction
    # epilogue read them — and fixed by the mb_stats_read barrier (same fix as
    # the f16 kernel's; see sm100/d128_fp8_multi_q/kernel.py / _common_blackwell.Bars).
    single_wave_only: bool = False
    # Serve ragged S_kv on unmasked graphs through the kernel's padded mask
    # compiled against the scalar S_kv (TemplateParams.kv_tail_mask, no
    # per-batch lengths buffer; #1425). Only rows that opt in use it; the
    # KV-tail rule is waived.
    skv_tail_via_padding: bool = False

    # Dense layout envelope this engine accepts:
    #   "bshd"       — Q/K/V/O must be BSHD-physical (stride order 3,1,2,0).
    #   "dense_flex" — any B/H/S stride permutation, padded (oversized)
    #                  strides included, as long as the head dim is
    #                  innermost-contiguous (stride 1) and the strides are
    #                  non-broadcast / non-overlapping (facts.dense_layout;
    #                  see graph_analyzer.dense_layout_ok). The DSL executor
    #                  normalizes such tensors to the kernel's canonical
    #                  BSHD-compact buffers (zero-copy when already BSHD).
    # THD (ragged) graphs always require the BSHD-order packing regardless —
    # the ragged lowering rebuilds packed [1,T,H,D] views and only that
    # packing is defined for it.
    layouts: frozenset[str] = frozenset({"bshd"})
    skv_tile: int = 128  # KV tail rule (waived when padded / causal covers the tail)

    # Tuning-knob domains this engine's lowering honors (see SdpaFwdKnobs).
    sched_policies: frozenset[int] = frozenset({SCHED_NATURAL})
    tile_ms: frozenset[int] = frozenset()
    tile_ns: frozenset[int] = frozenset()
    cgas: frozenset[int] = frozenset()
    # Shape-specific CGA domains for rows that lower several native flavors.
    # ``cgas`` remains the default. A split-specific entry further narrows the
    # domain for split-KV plans without changing the unsplit public domain.
    # Per-d-shape scheduler domain, mirroring cgas_by_d_shape. Needed because
    # sched_policies is row-wide while LPT support is per-KERNEL: the SM107 port
    # dropped `lpt_q_tiles_in_cga_units=True` on most flavors, so a row-wide
    # claim would advertise LPT for kernels that write nothing under it.
    # An entry here OVERRIDES sched_policies for that flavor.
    sched_policies_by_d_shape: tuple[tuple[tuple[int, int], frozenset[int]], ...] = ()
    cgas_by_d_shape: tuple[tuple[tuple[int, int], frozenset[int]], ...] = ()
    split_cgas_by_d_shape: tuple[tuple[tuple[int, int], frozenset[int]], ...] = ()
    pack_gqas: frozenset[bool] = frozenset({False})
    # Does this row's lowering wire the KV-split path (kernel SplitHelpers +
    # adapter carving the partial slabs + launching the combine)? A GATE, not a
    # domain: WHICH splits are worth trying is a device-derived search space
    # (heuristics.split_kv_candidates), not a per-row constant. Fail-closed —
    # a row that accepts split_kv > 1 without the plumbing leaves untouched
    # partial slots at lse_partial = 0, which corrupt the combine's
    # log-sum-exp rather than raising.
    split_kv_supported: bool = False
    # Shapes whose kernel flavors wire SplitHelpers. None = every flavor in
    # d_shapes does (f16/SM120). A set = split_kv > 1 is honored only when
    # the graph's dims are covered by a member (the quantized families wire
    # the split path in the d128 flavor only).
    split_d_shapes: Optional[frozenset] = None
    # Softmax-precision domain (cudnn.data_type values). Empty = unserved.
    # Arch-dependent membership (the f16x2 exponent arm exists only in the
    # cc 10.7 quantized kernels) is expressed by SPLITTING the row per arch line —
    # each row declares exactly what its own lowering carries — not by a
    # knob x arch notch here.
    softmax_precisions: frozenset[int] = frozenset()
    # PackGQA, like split-KV, can be wired per FLAVOR rather than per row: the
    # SM107 line ships it only in the d128 per-tensor FP8 kernel, while the
    # ported d256/d512 siblings skip it.  None = every shape the row serves.
    # APPENDED at the end deliberately: Capabilities evolves append-only, so a
    # positional construction of an older field never silently rebinds.
    pack_gqa_d_shapes: Optional[frozenset] = None
    # THD graphs whose Stats has NO ragged offsets (per-batch padded (b, s_max, h)
    # rows, FlashInfer's form): the kernel stores per batch and the adapter
    # fills the tail rows with -inf. Rows whose kernels lack the per-batch THD
    # store keep False and decline the form (the backend serves it).
    thd_padded_stats: bool = False
    # Fused epilogue gate: the graph tail ``sdpa(virtual O_v) -> sigmoid(G) ->
    # mul(O_v, s)`` (facts.has_epilogue_gate, cudnn._sdpa_tail) lowered as the
    # kernel's ``O := O * sigmoid(G)`` epilogue (TemplateParams.epilogue_gate;
    # the Rubin d256 f16/bf16 and per-tensor FP8 kernels).  A FEATURE, not a
    # knob -- the graph asks for it, so it follows the thd_d_shapes /
    # split_d_shapes / pack_gqa_d_shapes idiom: ``epilogue_gate_d_shapes`` is
    # the set of NATIVE shapes whose kernel carries the gate, matched on the
    # graph's EXACT (d_qk, d_v) -- never through the zero-padding envelope
    # (the gate tile is TILE_O wide and the padded columns would gate garbage).
    # None = every shape in d_shapes (no row says that today).  The standalone
    # adapter's check_support carries the twin of this claim (rule 8b) through
    # the same constant (config_sm107.SM107_EPILOGUE_GATE_SHAPES, rule 8b').
    epilogue_gate: bool = False
    epilogue_gate_d_shapes: Optional[frozenset] = None
    # dtype domain of G.  None = G must equal Q's dtype (the half kernels stage
    # the gate in Q's storage dtype); the quantized rows name the half dtype
    # their kernel stages it in (bf16 on the Rubin FP8 d256 kernel).
    epilogue_gate_dtypes: Optional[frozenset] = None
    # Flavors whose kernel packs a PROPER DIVISOR of the GQA group when the
    # group does not divide tile_m (partial PackGQA: 96/8 packs 4 of its 12
    # heads per token row-group, 48/8 packs 2; config_sm100.pack_gqa_group_size).
    # None = every flavor keeps the full-ratio contract (the group must divide
    # tile_m, or PACK_GQA=1 is declined; SM120 packs any group up to tile_m:
    # pack_gqa_requires_divisible).  Native on the SM100 d128 / d256 f16
    # kernels and the native SM107 dense d512 body; the other d192x128 /
    # d512 kernels pack HEADS_PER_TILE = G.
    # APPENDED after the epilogue-gate fields (append-only contract above):
    # test_capabilities_positional_prefix_is_append_only pins the tail.
    pack_gqa_partial_d_shapes: Optional[frozenset] = None
    # Shapes whose kernel flavors wire the PAGED_KV specialization (block-table
    # indirection on the K/V TMA loads). None = every flavor in d_shapes. A set
    # = a paged graph is served only when the flavor the lowering SELECTS
    # (_selected_d_shape, the smallest covering envelope) is a member — the
    # test is on the selection, not the raw dims, so mixed head dims that ride a
    # wired envelope ((256, 128) -> d256) are served and an unwired selection
    # ((512, 128) -> d512) is declined. Kernel-body gates mirror it
    # (config_sm100._PAGED_KV_FLAVORS is the backstop).  APPENDED after
    # pack_gqa_partial_d_shapes (append-only contract above; the same test
    # pins it).
    paged_d_shapes: Optional[frozenset] = None
    # Native THD prefill flavors whose worklist and Stats index packed query
    # heads. Empty is fail-closed; the separate ragged-Q decode leg is unchanged.
    # Appended to preserve positional construction of existing capabilities.
    thd_pack_gqa_d_shapes: frozenset[tuple[int, int]] = frozenset()
    # attn_scale = 0. The SM100/SM107/SM120 kernels fold the scale into exp2 after an unscaled, -inf-masked
    # running max, which a zero scale turns into NaN (#1435); SM80 and SM90 specialize on the scale's sign. Appended last.
    zero_scale: bool = False
    # Shapes whose kernel flavors carry the pre-folded-scale arm (the op attribute
    # sdpa(attn_scale_prefolded=True): Q carries attn_scale * log2(e), the kernel
    # traces no per-score scale).  None = unserved (the default: a row opts in).
    # Matched on the flavor the lowering SELECTS (_selected_d_shape), like
    # paged_d_shapes.  The paged-KV bodies and the single-CTA half THD legs
    # (packed split / D192 single-Q) run bodies without the arm and are declined
    # by rule in mismatch().  APPENDED after zero_scale (append-only
    # contract above; the same test pins it).
    attn_scale_prefolded_d_shapes: Optional[frozenset] = None
    # Score side outputs -- the graph's optional ``score_max`` / ``score_sum_exp``
    # fp32 (B, H_q, S_q, 1) ports (``score_max`` / ``score_sum_exp`` above are the
    # row-level flags): per Q row the softmax max in NATURAL units (scale * max_j
    # s_j, the sink folded in as one more column) and the fp32 row-sum of
    # exp(s - max), the two operands the LSE is built from, so Stats ==
    # score_max + ln(score_sum_exp) to fp32 rounding; a keyless row reads -inf / 0
    # (with a sink sink_logit / 1), the same SELECT and store guard as the LSE;
    # ``stats_use_log2`` leaves them untouched (natural units always).  This set
    # follows the paged_d_shapes idiom: None = every shape in d_shapes when the
    # flags are set, a set = served only when the flavor the lowering SELECTS
    # (_selected_d_shape) is a member -- the kernel FILE owns the store.  Dense,
    # unsplit, unpaged plans on the 2-CTA prefill tile only (mismatch holds the
    # conditions); the standalone adapter's check_support reads the same constant
    # (config_sm100 / config_sm107.SM10x_SCORE_STATS_SHAPES, rule 8b').  APPENDED
    # after attn_scale_prefolded_d_shapes (append-only contract above).
    score_stats_d_shapes: Optional[frozenset] = None
    # Shapes that carry the row's DENSE leg only -- the Rubin 32- / 64-wide
    # tiles of the f16/bf16 d128 file (config_sm107.SM107_F16_SMALL_D_SHAPES).
    # ``_selected_d_shape`` takes such a shape only for a graph that asks for
    # nothing beyond that leg: no THD, no paged KV, no split_kv > 1, no
    # PackGQA, no score side outputs, and a cga (when requested) inside the
    # shape's cgas_by_d_shape domain.  Any other graph walks PAST it to the
    # next covering shape -- the d128 flavor it rode before the tile existed,
    # where those legs are wired and validated -- instead of a decline, so a
    # new native tile never withdraws a graph the row served through the
    # envelope, and a persisted autotune record keeps working (a cga2 request
    # at D <= 32 lands on the 64-wide tile, the smallest covering shape
    # validated at that width).  Empty on every other row: their native shapes
    # either carry a leg or decline it (the SM100 native d64's split / score
    # declines describe THAT kernel; the row never served d64 through an
    # envelope, so there is no route to fall back to).  The standalone adapter
    # walks the same predicate (config_sm107.sm107_small_tile_leg /
    # sm107_f16_tile_width(leg=, cga=), rule 8b').  APPENDED after
    # score_stats_d_shapes (append-only contract above).
    dense_only_d_shapes: frozenset[tuple[int, int]] = frozenset()
    # Additive bias on the RESIDENT-row-block arm (the Rubin f16/bf16 d128-file
    # tiles, config_sm107.SM107_BIAS_D_SHAPES) -- beside the row-level ``bias``
    # flag above: the native shapes whose kernel carries the block (None = every
    # shape of a ``bias`` row serves it, the SM80 row's semantics), and whether
    # the bias must be the Q/K/V dtype (the SM80 row also takes fp32; the block
    # arm loads the io dtype's 16-bit pairs).  The resident block holds the work item's
    # rows x its whole KV range (``config_sm107.sm107_bias_resident_s_kv_max``); above
    # that budget the kernel streams the bias as a 2- / 3-stage per-kv-tile ring
    # (``BIAS_MODE = 2``), so ``mismatch`` asks ``config_sm107.sm107_bias_mode_pick``
    # (one arithmetic with the adapter and the config factory, rule 8b') and declines
    # typed only where NEITHER form fits at any width of the flavor's domain.
    # Dense, unsplit, unpaged, non-PackGQA, ungated, without the score side
    # outputs; the bias is ``[1|B, 1|H_q, 1|S_q, S_kv]`` with a contiguous key dim
    # and 16-byte strides (S_kv % 8 == 0 for a compact bias: the TMA rule).
    bias_d_shapes: Optional[frozenset] = None
    bias_io_dtype_only: bool = False
    # The per-key mask ``kv_mask`` (python-only input: ``[1|B, 1, 1, S_kv]``), with the
    # dtype set it is served in: BOOLEAN = a key with a False entry is masked for every
    # query (a query whose every key is masked reads O = 0 / Stats = -inf); the Q/K/V
    # dtype or FLOAT = an ADDITIVE per-key vector folded into the scores pre-scale like
    # the bias (the models' finite -1e9 fold, preserved as a value), S_kv % 8 == 0 with
    # 16-byte strides for its granule loads.  Served by the same arm as the bias (the
    # same shapes and S_kv-free legs); a 16-bit vector must be the Q/K/V dtype.
    kv_mask: bool = False
    kv_mask_dtypes: frozenset = frozenset()
    # Per-d-shape KV tile-width domain, mirroring sched_policies_by_d_shape: ``tile_ns``
    # stays the row-wide floor (and the heuristics' default), an entry here REPLACES it
    # for the flavor the lowering selects -- the Rubin f16/bf16 32- / 64-wide tiles
    # render TILE_N 64 as well as 128 (config_sm107.SM107_TILE_NS_BY_D_SHAPE, the
    # adapter's twin), the d128 rendering of the same file keeps 128.  APPENDED after
    # kv_mask_dtypes (append-only contract above).
    tile_ns_by_d_shape: tuple[tuple[tuple[int, int], frozenset[int]], ...] = ()
    # Whether PackGQA requires tile_m to be divisible by the GQA ratio G (or, on
    # a partial flavor, to share a factor with it).  False on the SM120 rows:
    # any G up to tile_m packs, tile_m % G != 0 included
    # (config_sm100.pack_gqa_group_size).  APPENDED after tile_ns_by_d_shape
    # (append-only contract above).
    pack_gqa_requires_divisible: bool = True
    # Native flavors with dense Q only. Unlike thd_d_shapes, this preserves
    # the THD envelope of every other flavor on the row. Append-only.
    thd_excluded_d_shapes: frozenset[tuple[int, int]] = frozenset()
    # Native shapes with half Q/O and independent FP8 K/V storage. SM120
    # paged loads also use the row's existing eight-aligned head envelopes.
    # This is plain sdpa: no FP8-Q quantization or scalar-descale contract.
    mixed_fp8_kv_d_shapes: frozenset[tuple[int, int]] = frozenset()
    # Pure declaration constraints, shared with the standalone adapter.
    # Appended to retain the historical positional constructor.
    declaration_check: Optional[Callable[["ga.SdpaGraphFacts"], Optional[str]]] = None
    # Native flavors with a bounded set of extra legs beyond dense execution.
    # All requested legs must be in the set; unsupported combinations retain
    # the next covering flavor. Appended to preserve positional construction.
    native_legs_by_d_shape: tuple[tuple[tuple[int, int], frozenset[str]], ...] = ()

    # The canonical band-support SET this row claims (cudnn.sdpa.band), the
    # model the probe decides with.  APPENDED at the end for the append-only
    # contract; ``None`` means "derive from the legacy flags above" and a row
    # needing a restricted claim passes an explicit BandSupport instead (e.g.
    # ``band=BandSupport.unmasked_only()`` for an unmasked-only kernel).
    # __post_init__ resolves it, so ``capabilities.band`` is never None after
    # construction -- and a legacy flag that is SET but outside an explicit
    # claim is refused there, rather than letting field order decide.
    band: Optional["band.BandSupport"] = None
    # Independent physical pool capacities are separate from shared H/page geometry.
    independent_paged_pool_counts: bool = False

    def band_for(self, facts: "ga.SdpaGraphFacts") -> "band.BandSupport":
        return self.thd_band if facts.thd and self.thd_band is not None else self.band

    def __post_init__(self) -> None:
        """Single normalization layer: legacy mask flags -> canonical band set."""
        if self.band is None:
            object.__setattr__(
                self,
                "band",
                band.BandSupport.from_legacy_flags(
                    causal=self.causal,
                    bottom_right=self.bottom_right,
                    swa=self.swa,
                    right_band_widening=self.right_band_widening,
                ),
            )
            return
        # A band-only declaration is the point of the model, so only the flags
        # that are actually SET constrain the explicit claim: each of them must
        # name an axis the declared band serves (the legacy spelling is then a
        # redundant, narrower view of the same claim).  The all-default legacy
        # block is the spelling of "nothing declared" and leaves the band alone.
        legacy_axes = (
            ("causal", self.causal, band.RIGHT_CAUSAL in self.band.right),
            ("right_band_widening", self.right_band_widening, band.RIGHT_FINITE in self.band.right),
            ("swa", self.swa, band.LEFT_WINDOW in self.band.left),
            ("bottom_right", self.bottom_right, band.ANCHOR_BOTTOM_RIGHT in self.band.anchors),
        )
        conflicting = sorted(name for name, set_flag, served in legacy_axes if set_flag and not served)
        if conflicting:
            raise ValueError(
                "Capabilities declares an explicit band support "
                f"{self.band.as_dict()} that does not serve the legacy mask flags {conflicting} set with it; the two "
                "spellings must state the same claim (clear the flags or widen the band) -- conflicting declarations "
                "are never silently resolved"
            )

    # Append-only public warp-topology knob domain.
    warp_spec_cfgs: frozenset[int] = frozenset({0})
    swap_abs: frozenset[int] = frozenset()
    # A fixed main implementation, when this row has completed the explicit
    # implementation migration. Empty keeps the unmigrated row's contract.
    implementation: str = ""
    # Exact (target, head-shape) cells transferred to another engine. Retain
    # the old native flavor for its other envelopes/targets, without offering
    # a duplicate automatic route or accepting an obsolete explicit replay.
    delegated_exact: frozenset = frozenset()

    # Per-d-shape Q tile-height domain, the tile_m twin of tile_ns_by_d_shape above, for a
    # row whose Q tile differs by head dims (the SM90 row, whose exact (128, 128) graphs also
    # take a 128 x 128 tile, the dedicated D128 template, beside the 64 x 64 tile of the
    # D512 body).  The sched_policies_by_d_shape idiom: an entry OVERRIDES tile_ms for the
    # d-shape the lowering SELECTS (effective_tile_ms, as effective_tile_ns reads
    # tile_ns_by_d_shape).  () = the row-wide tile_ms holds for every d-shape (every row but
    # SM90).  APPENDED after warp_spec_cfgs (append-only contract above; the same test pins
    # it).
    tile_ms_by_d_shape: tuple[tuple[tuple[int, int], frozenset[int]], ...] = ()
    # Shapes whose kernel flavors carry the own-block-excluded causal bound (the op
    # attribute sdpa_mxfp8(causal_exclude_own_block=32): keys j < 32 * floor(i / 32)).
    # None = unserved (the default: a row opts in).  Matched on the flavor the
    # lowering SELECTS (_selected_d_shape).  Dense, unpadded, unpaged
    # plans only (split-KV and PackGQA included) -- mismatch() holds those conditions.  APPENDED after
    # tile_ms_by_d_shape (append-only contract above).
    causal_exclude_own_block_d_shapes: Optional[frozenset] = None

    # Delegate by the native shape a padded graph selects, so an owner also serves the row's envelope onto its tile.
    delegated_envelope: bool = False
    # cc codes outside [sm_lo, sm_hi] the row also serves (Thor on the SM100-line rows, cc 8.6 / 8.9 on the SM80 rows).
    sm_extra: frozenset[int] = frozenset()
    # CLUSTER_K_REDUCE domain (SdpaFwdKnobs.cluster_reduce): True = the row's split kernel can reduce its partials inside
    # the launch. WHICH plans it does so for is the implementation's own check in mismatch(). APPENDED after sm_extra
    # (append-only contract above).
    cluster_reduces: frozenset[bool] = frozenset({False})
    # Dense (B+1,) prefixes read on device (cu_seq_len covers THD only). APPENDED after cluster_reduces (append-only
    # contract above).
    dense_cu_seq_len: bool = False
    # The row computes the batch-invariant class and serves exactly the graphs that request the BATCH_INVARIANT
    # numerical note (SdpaGraphFacts.batch_invariant). APPENDED after dense_cu_seq_len (append-only contract above).
    batch_invariant: bool = False
    # Pages of 1 / 2 / 4 keys (below one 8-row TMA box), served by a gather load stage. APPENDED after batch_invariant
    # (append-only contract above).
    small_pages: frozenset = frozenset()
    # Granularities of the half sdpa's FP8 K / V descales (the python-only descale_k / descale_v inputs) the row applies
    # in-kernel: "tensor" = a per-tensor scalar (attn_scale * descale_k in the host constant, O times descale_v before its
    # one rounding); "token_head" = FP32 per-(token, KV head) tensors (the score of key k times its K scale before the mask
    # and the max, its PV operand times its V scale before the operand's rounding). A graph without them keeps the
    # pre-folded contract. APPENDED after small_pages (append-only contract above).
    kv_descales: frozenset = frozenset()
    # The row stores score_max / score_sum_exp on THD (ragged) graphs: they share Stats' packed layout and
    # ragged offsets (the owner's mismatch holds the conditions). APPENDED after kv_descales (append-only contract above).
    score_stats_thd: bool = False
    # The per-row key mask (python-only input ``key_mask``, SdpaGraphFacts.has_key_mask). APPENDED after score_stats_thd
    # (append-only contract above).
    key_mask: bool = False
    # (d_qk, d_v) at which FP4_E2M1 K / V with E4M3 block scales (block_descale_k / _v) widen into the 16-bit MMA.
    # APPENDED after key_mask (append-only contract above).
    nvfp4_kv_d_shapes: frozenset[tuple[int, int]] = frozenset()
    # The row folds the key mask over THD (ragged) queries too: the mask keeps its padded (B, 1, S_q, W) form while Q / O /
    # Stats are packed. Callers probe it to route masked steps of mixed query lengths to THD. APPENDED after
    # nvfp4_kv_d_shapes (append-only contract above).
    key_mask_thd: bool = False
    # The batch-invariant classes (SdpaGraphFacts.bi_class) a batch-invariant row computes. APPENDED after
    # key_mask_thd (append-only contract above).
    bi_classes: frozenset[str] = frozenset({"decode_optimized"})
    # The K / V side scales the row also applies over ragged (nonpaged THD) K / V, each scale tensor carrying its K / V
    # tensor's ragged offsets: "token_head" (FP32 per-(token, KV head) descales) and "block" (NVFP4's E4M3 block scales).
    # APPENDED after bi_classes (append-only contract above).
    ragged_kv_descales: frozenset = frozenset()
    # A THD specialization may support a different mask set from the dense body.
    thd_band: Optional["band.BandSupport"] = None
    # Kernel flavors that take an FP32 bias over half Q/K/V although ``bias_io_dtype_only`` is set: the bodies that read
    # the bias from global memory. APPENDED after thd_band (append-only contract above).
    bias_f32_d_shapes: frozenset = frozenset()
    # A device-resident FP32 (1, 1, 1, 1) attn_scale, loaded by the kernel at launch (any sign, no host read).
    # APPENDED after bias_f32_d_shapes (append-only contract above).
    device_scale: bool = False
    # Graph sm_count carve-out mode: "" = unhonored, "persistent_all" = unsplit dense + THD,
    # "persistent_thd" = unsplit THD only. APPENDED after device_scale (append-only contract above).
    sm_carveout_mode: str = ""


# The block sizes the own-block-excluded causal bound is wired for: the MXFP8 V
# scale block.  Any power of two dividing the q sub-tile would keep the kernel's
# unmasked-segment split exact; only the size with a use is claimed.
CAUSAL_EXCLUDE_OWN_BLOCK_SIZES = frozenset({32})


def _sm90_d128_tile_mismatch(facts: "ga.SdpaGraphFacts", knobs: "SdpaFwdKnobs") -> Optional[str]:
    """Why the SM90 row's 128 x 128 tile, the dedicated D128 template (#378), cannot run this graph and knob set, or None.

    A tile of 128 on either axis names that template, so the other axis must be 128 or unset; then the graph's own
    refusal with the knobs' split and packing (config_sm90.d128_graph_decline: config_sm90.d128_decline's exact
    (128, 128) head dims and nothing in config_sm90.D128_NOT_SERVED, then the row's S_q == 1 and unpadded bottom-right
    S_q > S_kv declines)."""
    from cudnn.sdpa.fwd.config_sm90 import (
        D128_FLAVOR,
        D192_128_FLAVOR,
        FLAVOR_TILES,
        multi_q_geometry,
        d128_graph_decline,
        d192_128_graph_decline,
        multi_q_graph_decline,
    )

    shape = (facts.d_qk, facts.d_v)
    d192 = shape == D192_128_FLAVOR and not facts.thd and not facts.has_score_max
    geometry = multi_q_geometry(facts.thd, facts.has_score_max)
    wide = shape in geometry and (facts.thd or shape != D128_FLAVOR)
    tile_m, tile_n = (128, geometry[shape][0]) if wide else FLAVOR_TILES[shape if d192 else D128_FLAVOR]
    if knobs.tile_m not in (None, tile_m) or knobs.tile_n not in (None, tile_n):
        name = "D192/V128" if d192 else f"D{shape[0]} multi-Q" if wide else "D128"
        return f"SM90's {name} template runs a {tile_m} x {tile_n} tile; requested tile_m={knobs.tile_m}/tile_n={knobs.tile_n}"
    decline = d192_128_graph_decline if d192 else multi_q_graph_decline if wide else d128_graph_decline
    return decline(facts, pack_gqa=knobs.pack_gqa is True, split_kv=knobs.split_kv or 1)


def _th_scales_follow_ragged_kv(facts, block=False):
    """Ragged K / V with side scales (per-(token, KV head) FP32 descales, or NVFP4's block scales under ``block``): the
    kernel finds each sequence's scale rows at K's and V's token origins, so each scale tensor must carry its port's
    ragged offset tensor in the same token units. Returns the decline reason, or None."""
    what = "block_descale" if block else "per-(token, KV head) descale"
    scales = (facts.kv_block_descale_k_t, facts.kv_block_descale_v_t) if block else (facts.kv_descale_k_t, facts.kv_descale_v_t)
    for port, scale in zip(("k", "v"), scales):
        kv = getattr(facts, port + "_t")
        kv_off, sf_off = getattr(kv, "ragged_offset", None), getattr(scale, "ragged_offset", None)
        if (kv_off is None) != (sf_off is None) or (kv_off is not None and kv_off.get_uid() != sf_off.get_uid()):
            return f"{what}_{port} over ragged K / V must carry {port.upper()}'s ragged offset tensor"
        if kv_off is not None:
            (mk, sk), (ms, ss) = [(int(t.get_ragged_offset_multiplier() or 1), int(t.get_stride()[2])) for t in (kv, scale)]
            if sk <= 0 or ss <= 0:
                return f"{what}_{port} over ragged K / V needs positive token strides on {port.upper()} and its scale"
            if mk * ss != ms * sk:
                return f"{what}_{port}'s ragged offset multiplier must address the same token rows as {port.upper()}'s"
    return None


def _scale_offsets_need_ragged_kv(facts, block=False):
    """Dense or paged K / V: a side-scale tensor carrying a ragged offset tensor is refused. Its rows would otherwise be
    bound as ragged (token origins, no declared span) while the kernel addresses them by batch or page. Returns the decline
    reason, or None."""
    what = "block_descale" if block else "per-(token, KV head) descale"
    scales = (facts.kv_block_descale_k_t, facts.kv_block_descale_v_t) if block else (facts.kv_descale_k_t, facts.kv_descale_v_t)
    for port, scale in zip(("k", "v"), scales):
        if getattr(scale, "ragged_offset", None) is not None:
            return f"{what}_{port} carries a ragged offset tensor; only the scales of ragged (nonpaged THD) K / V do"
    return None


def _has_kv_descale(facts: "ga.SdpaGraphFacts") -> bool:
    return facts.kv_descale_k_t is not None or facts.kv_descale_v_t is not None


def _nvfp4_kv(capabilities: Capabilities, facts: "ga.SdpaGraphFacts") -> bool:
    return (
        facts.kv_block_descale_k_t is not None
        and not (facts.is_fp8 or facts.is_mxfp8 or facts.is_backward)
        and facts.dtype in (cudnn.data_type.HALF, cudnn.data_type.BFLOAT16)
        and facts.kv_dtype == cudnn.data_type.FP4_E2M1
        and facts.uniform_qo_dtype
        and (facts.d_qk, facts.d_v) in capabilities.nvfp4_kv_d_shapes
    )


_FP8_DTYPES = (cudnn.data_type.FP8_E4M3, cudnn.data_type.FP8_E5M2)


def _device_admitted(capabilities: Capabilities, facts: "ga.SdpaGraphFacts") -> bool:
    """Whether the current device is one of this row's architectures."""
    cc = facts.device_cc
    sm = None if cc is None else cc[0] * 10 + cc[1]
    return sm is not None and (capabilities.sm_lo <= sm <= capabilities.sm_hi or sm in capabilities.sm_extra)


def _wrong_device(capabilities: Capabilities, facts: "ga.SdpaGraphFacts") -> str:
    extra = "".join(f" or SM{code}" for code in sorted(capabilities.sm_extra))
    return f"requires SM{capabilities.sm_lo}-{capabilities.sm_hi}{extra}; current device is {facts.device_cc}"


def _low_bit_kv(capabilities: Capabilities, facts: "ga.SdpaGraphFacts") -> bool:
    return _mixed_fp8_kv(capabilities, facts) or _nvfp4_kv(capabilities, facts)


def _mixed_fp8_kv(capabilities: Capabilities, facts: "ga.SdpaGraphFacts") -> bool:
    return (
        not (facts.is_fp8 or facts.is_mxfp8 or facts.is_backward)
        and facts.dtype in (cudnn.data_type.HALF, cudnn.data_type.BFLOAT16)
        and facts.kv_dtype in _FP8_DTYPES
        and facts.uniform_qo_dtype
        and (
            (facts.d_qk, facts.d_v) in capabilities.mixed_fp8_kv_d_shapes
            or (
                capabilities.sm_lo == 120
                and _selected_d_shape(capabilities, facts) in capabilities.mixed_fp8_kv_d_shapes
                and _sm120_paged_head_dims_supported(facts.d_qk, facts.d_v, d512=True, d576=True)
            )
        )
    )


def _band_covers_kv_tail(facts: "ga.SdpaGraphFacts") -> bool:
    """True when the causal band (plain or right-widened) provably masks every
    KV column >= S_kv, so a ragged KV tail cannot leak into the softmax.

    The band x geometry rule itself lives on the canonical model
    (``band.BandFacts.covers_kv_tail``); this is the facts-taking alias the
    lowering, the split gates and the KV-tail rule below share."""
    return band.BandFacts.from_sdpa_facts(facts).covers_kv_tail(facts.s_q, facts.s_kv)


def _synth_kv_padding(capabilities: Capabilities, facts: "ga.SdpaGraphFacts") -> bool:
    """True when this graph's ragged S_kv is served through the kernel's padded
    mask compiled against the scalar S_kv (the adapter's kv_tail_mask, #1425)
    — the one path split-KV cannot ride.

    Only a DENSE, mask-free graph whose S_kv is not a multiple of the KV tile
    takes it. A padded graph already carries real per-batch lengths; a paged
    graph is padded by construction (per-batch ``seq_len_kv`` is mandatory and
    bounds the walk on device), so a declared ``paged_attention_max_seq_len_kv``
    that is not a tile multiple — FlashInfer passes its true max verbatim,
    e.g. 4000 — never selects this path and must not cost the launch its
    split; THD carries its lengths via cu_seqlens. The split gates in
    :func:`mismatch` and ``heuristics._split_points`` share this predicate with
    the lowering so the three cannot drift apart again (they did: the gates
    lacked the padded/paged terms and declined every paged decode graph whose
    declared max was not a 128-multiple).
    """
    return (
        capabilities.skv_tail_via_padding
        and not facts.padded
        and not facts.has_paged_kv
        and not facts.thd
        and facts.s_kv % (capabilities.skv_tile or 128) != 0
        and not _band_covers_kv_tail(facts)
    )


_RAGGED_OFFSET_DTYPES = (cudnn.data_type.INT32, cudnn.data_type.INT64)


def _ragged_row_divisor(t) -> Optional[int]:
    """Offset-units-per-token divisor of a ragged tensor: its declared TOKEN
    stride (the ``S`` stride of the (B, H, S, D) declaration -- ``H * D`` for a
    packed buffer, larger with a token-stride gap) over the offset multiplier,
    when the tensor carries int32 / int64 ragged offsets and the multiplier
    divides that stride.  cuDNN's contract: ``offset[b] * multiplier`` is the
    ELEMENT offset of sequence ``b``'s first token, so the kernel reads
    ``offset[b] // divisor`` as its token row.  None when the tensor cannot
    be addressed that way."""
    off = getattr(t, "ragged_offset", None)
    if off is None or off.get_data_type() not in _RAGGED_OFFSET_DTYPES:
        return None
    stride = tuple(int(s) for s in t.get_stride())
    if len(stride) != 4:
        return None
    token_stride = stride[2]
    mult = int(t.get_ragged_offset_multiplier() or 1)
    if mult <= 0 or token_stride <= 0 or token_stride % mult != 0:
        return None
    return token_stride // mult


def _thd_decode_leg_int64(facts: "ga.SdpaGraphFacts") -> bool:
    """Whether a ``_thd_decode_leg`` graph's ragged offsets are int64 (one width
    for Q, O and Stats -- a mixed graph is declined by ``_thd_decode_leg``)."""
    return facts.q_t.ragged_offset.get_data_type() == cudnn.data_type.INT64


def _thd_decode_leg(capabilities: Capabilities, facts: "ga.SdpaGraphFacts") -> bool:
    """True when a THD (ragged Q/O/Stats) graph rides the SM100 d128 DECODE tile's
    ragged-Q leg (``sm100/d128_f16_single_q/kernel.py``, ``TemplateParams.ragged_q``)
    instead of the prefill tile's THD leg: the FlashInfer prefill-style paged
    graph at one token per sequence.

    The leg keeps the dense grid over the declared batch, reads each batch's Q
    ragged offset on device as its row coordinate over the packed Q view, and
    always splits the KV walk so the combine pass -- not the kernel -- places
    the final O / Stats rows at their ragged offsets. Hence the shape of the
    predicate: the (128, 128) half flavor on SM100/SM103/SM107,
    S_q(max) == 1, PAGED K/V (a ragged K/V needs the THD leg's
    clamped descriptors), ragged Stats when Stats are requested (a per-batch
    padded Stats has no ragged base to place rows at), int32 offsets whose
    multiplier divides the row, per-batch ``seq_len_kv`` (the dense kernel's
    SEQ_KV read; the cu form is not plumbed) and no fused epilogue gate
    (unsplittable); a sink rides it (the combine folds it once). Twin of
    ``SdpaFwdDslSm100.thd_decode_leg``; keep in lockstep.
    """
    if not (facts.thd and facts.has_paged_kv and facts.s_q == 1) or facts.sm_carveout is not None:
        return False
    if facts.is_fp8 or facts.is_mxfp8 or getattr(facts, "has_epilogue_gate", False):
        return False
    if capabilities.sm_lo not in (100, 107) or capabilities.is_fp8 or capabilities.is_mxfp8:
        return False
    if (facts.d_qk, facts.d_v) != (128, 128) or _selected_d_shape(capabilities, facts) != (128, 128):
        return False
    if facts.cu_seq_kv_t is not None:
        return False
    if _ragged_row_divisor(facts.q_t) is None or _ragged_row_divisor(facts.o_t) is None:
        return False
    if facts.stats_t is not None and _ragged_row_divisor(facts.stats_t) is None:
        return False
    # One offset width for every ragged operand (the kernels compile one read width).
    widths = {t.ragged_offset.get_data_type() for t in (facts.q_t, facts.o_t) + ((facts.stats_t,) if facts.stats_t is not None else ())}
    return len(widths) == 1


def decode_d256_q_tile_for_row(capabilities: Capabilities, s_q: int, pack_g: int, wide_launch: bool = False, paged: bool = False, masked: bool = True) -> int:
    """The d256 decode tile's N extent (the Q rows of one token unit) a ROW routes ``s_q``
    tokens packed ``pack_g`` heads per token onto, or 0 for the prefill tile: the Rubin
    row's rule (``config_sm107.decode_d256_q_tile``, table-driven: the 32- and 64-column
    tiles routed in one unit, then two token units of the widest admitted width for a packed
    MTP step) on cc 10.7, the Blackwell line's (``config_sm100.decode_d256_q_tile``: the
    16-column tile in one unit, and the 32-column one too for a ``wide_launch`` --
    :func:`config_sm100.d256_wide_decode_launch`) otherwise.  ``wide_launch`` (appended) is
    the Blackwell line's launch-size reading (:func:`d256_wide_decode_launch_for_facts`);
    ``paged`` / ``masked`` (appended) are the graph's cache kind and causal / window mask --
    the Rubin 64-column width's form predicate (``config_sm107.decode_d256_wide_tile_admits``)
    declines a mask-free PAGED step, which keeps the (16, 32) table.  Each line reads its own
    arguments only.  The facts-level twin of ``SdpaFwdDslSm100._decode_q_tile_for``'s arch
    dispatch; the heuristics' decode geometry reads it too -- keep the three in lockstep
    (:func:`_facts_decode_form` reads the two Rubin facts off ``SdpaGraphFacts``)."""
    if capabilities.sm_lo == 107:
        return _config_sm107.decode_d256_q_tile(s_q, pack_g, paged=bool(paged), masked=bool(masked))
    return decode_d256_q_tile(s_q, pack_g, wide_launch=wide_launch)


def d256_wide_decode_launch_for_facts(facts: "ga.SdpaGraphFacts", pack_g: int) -> bool:
    """:func:`config_sm100.d256_wide_decode_launch` on a graph's declared shape: batch x
    (heads / ``pack_g``) units over ``s_kv`` keys, never for a windowed graph.  The
    facts-level twin of ``SdpaFwdDslSm100._decode_q_tile_for``'s launch argument."""
    return d256_wide_decode_launch(facts.b, facts.h_q // max(1, pack_g), facts.s_kv, facts.window_left is not None)


def _facts_decode_form(facts: "ga.SdpaGraphFacts") -> Tuple[bool, bool]:
    """``(paged, masked)`` of a graph for :func:`decode_d256_q_tile_for_row`: the paged KV cache, and the causal /
    window mask exactly as the kernels' MASK_CAUSAL / MASK_SWA bits derive (``config_sm100._mask_flags_from``: a right
    band resolved -- ``right_bound`` 0 = causal, ``causal`` its effective reading -- or a left window)."""
    return bool(facts.has_paged_kv), bool(facts.causal) or facts.right_bound is not None or facts.window_left is not None


def _facts_decode_form_kw(facts: "ga.SdpaGraphFacts") -> dict:
    """:func:`_facts_decode_form` as the ``paged`` / ``masked`` keywords of :func:`decode_d256_q_tile_for_row`."""
    paged, masked = _facts_decode_form(facts)
    return dict(paged=paged, masked=masked)


def _decode_tile_d_shapes(capabilities: Capabilities, s_q: int) -> frozenset:
    """The flavors the d256 decode tile serves: (256, 256), and on cc 10.7 single-token (192, 128), which rides the D256
    envelope at its real widths (``sm107/d256_f16_swap_ab/contract.ENVELOPES``). Multi-token D192 / V128 stays on the
    multi-Q bodies: the swap-AB tile is slower there once GQA groups pack past one tile."""
    return _SM107_DECODE_TILE_D_SHAPES if capabilities.sm_lo == 107 and s_q == 1 else _D256_DECODE_TILE_D_SHAPES


_D256_DECODE_TILE_D_SHAPES = frozenset({(256, 256)})
_SM107_DECODE_TILE_D_SHAPES = frozenset({(256, 256), (192, 128)})


def d256_decode_tile_selected(capabilities: Capabilities, facts: "ga.SdpaGraphFacts", pack_g: int = 1, split_kv: Optional[int] = None) -> bool:
    """Whether the f16/bf16 row lowers this graph onto the d256 DECODE tile -- the
    swap-AB tile, ``sm100/d256_f16_swap_ab/kernel.py`` on the Blackwell row and
    ``sm107/d256_f16_swap_ab/kernel.py`` on the Rubin row -- the facts-level twin of
    ``SdpaFwdDslSm100._decode_q_tile`` (and of the heuristics' cost-model gate):
    half inputs, dense (not THD) queries, the (256, 256) flavor, no pre-folded scale
    (not wired on the decode tile), and ``S_q x pack_g`` packed Q rows within the
    row's routed envelope (``decode_d256_q_tile_for_row``: 16 rows in one unit on the
    Blackwell line, which also routes the 32-column tile for a launch big enough to be
    HBM-bound; on cc 10.7 the 32-column tile for every launch, in up to two token units
    for a packed MTP step; ``pack_g`` is the decode tile's WHOLE-group packing when the plan
    packs, else 1).

    The fused epilogue gate: the tile has no gate seams, so a GATED graph rides it only
    when the plan SPLITS (``split_kv`` >= 2) -- the gate then moves into the split
    combine (``sm100/split_combine`` ``gate=True``: ``O *= sigmoid(G)`` on the fp32
    merged value, the fused kernels' own arithmetic; ``SdpaFwdDslSm100._gate_in_combine``)
    on the Rubin row, which claims the gate; unsplit, the d256 prefill kernel's fused
    epilogue serves it.  ``split_kv=None`` asks whether SOME plan rides the tile (the
    facts-only question), so a gated graph answers True there.  A gated graph whose
    caller enabled execute-time shape overrides never rides it: the split combine
    binds G to the plan's declared (B, H_q, S_q, D_v) (``prepared.CombineGate``), so
    such a graph keeps the unsplit fused-gate kernel (``mismatch`` names the
    overrides).  Keep the three in lockstep."""
    if capabilities.implementation in _SM107_HALF_IMPLEMENTATIONS:
        return capabilities.implementation == _sm107_mid_half.SWAP_AB
    if capabilities.implementation in _D256_IMPLEMENTATIONS:
        return capabilities.implementation == _D256_SWAP_AB
    if capabilities.sm_lo == 100 and _in_d256_pilot_domain(facts):
        # Only the central policy generator uses the old union in this slice.
        # Real engines have a fixed implementation and take the branch above.
        from .heuristics import select_sm100_d256_geometry

        return select_sm100_d256_geometry(facts, pack_g=pack_g).implementation == _D256_SWAP_AB
    if capabilities.implementation in _D512_IMPLEMENTATIONS:
        return False
    if not capabilities.implementation and capabilities.sm_lo == 100 and facts.device_cc in ((10, 0), (10, 3)) and (facts.d_qk, facts.d_v) == (192, 128):
        from .heuristics import sm100_d192_swap_ab_geometry

        return sm100_d192_swap_ab_geometry(facts, pack_g > 1) is not None
    if not capabilities.implementation and capabilities.sm_lo == 100 and facts.device_cc in ((10, 0), (10, 3)) and (facts.d_qk, facts.d_v) == (512, 512):
        from .heuristics import sm100_d512_swap_ab_geometry

        return sm100_d512_swap_ab_geometry(facts, pack_g > 1) is not None
    gate_ok = not facts.has_epilogue_gate or (
        capabilities.sm_lo == 107 and capabilities.epilogue_gate and (split_kv is None or split_kv > 1) and not facts.shape_overrides
    )
    return (
        capabilities.sm_lo in (100, 107)
        and capabilities.sm_hi <= _BLACKWELL[1]
        and not (facts.is_fp8 or facts.is_mxfp8)
        and facts.uniform_dtype
        and not facts.thd
        and gate_ok
        and not facts.attn_scale_prefolded
        and _selected_d_shape(capabilities, facts) in _decode_tile_d_shapes(capabilities, facts.s_q)
        and decode_d256_q_tile_for_row(
            capabilities, facts.s_q, pack_g, wide_launch=d256_wide_decode_launch_for_facts(facts, pack_g), **_facts_decode_form_kw(facts)
        )
        > 0
    )


def _decode_tile_pack_g(facts: "ga.SdpaGraphFacts", knobs: Optional[SdpaFwdKnobs]) -> int:
    """The decode tile's packing for a knob set: the whole GQA ratio when it packs, else 1."""
    return (facts.h_q // facts.h_kv) if (knobs is not None and knobs.pack_gqa and facts.h_kv) else 1


def _decode_tile_pack_g_choices(facts: "ga.SdpaGraphFacts", knobs: Optional[SdpaFwdKnobs]) -> Tuple[int, ...]:
    """The packings a decode-tile question may assume: a knob set's own (:func:`_decode_tile_pack_g`); with NO knob set -- the
    facts-only question the heuristics' ``_eligible`` asks before any set is built -- every packing SOME plan may carry: unpacked,
    and the whole group where there is one.  A graph only the packed form serves (4 / 2 at ``S_q`` 33 over pages under the causal
    mask: 66 packed rows = two 64-column units, while 33 unpacked rows are past the 32-column tile) therefore keeps its row on the
    ranked list, where the heuristics propose the packed set (``_pack_gqa_eligible`` reads the same group) and ``mismatch`` declines
    the unpacked one.  Until 2026-10-15 the facts-only reading asked the unpacked question alone and dropped the row, so the ranked
    list offered nothing where the adapter and the facts twins routed the packed form -- the gate behind the graph-level pin of the
    Rubin decode suite (``test_decode_routing_boundary``), which the host twin test there now pins over a grid."""
    if knobs is not None:
        return (_decode_tile_pack_g(facts, knobs),)
    group = (facts.h_q // facts.h_kv) if facts.h_kv else 0
    return (1, group) if (group > 1 and facts.h_q % facts.h_kv == 0) else (1,)


def d256_decode_tile_served(capabilities: Capabilities, facts: "ga.SdpaGraphFacts", knobs: Optional[SdpaFwdKnobs], split_kv: Optional[int] = None) -> bool:
    """:func:`d256_decode_tile_selected` for a knob set's own packing, or -- with no knob set -- for SOME plan: any packing of
    :func:`_decode_tile_pack_g_choices` the row routes onto the tile."""
    return any(d256_decode_tile_selected(capabilities, facts, pack_g, split_kv) for pack_g in _decode_tile_pack_g_choices(facts, knobs))


def _decode_tile_split_kv(knobs: Optional[SdpaFwdKnobs]) -> Optional[int]:
    """The split a knob set lowers with, for the decode tile's gate question: an
    unrequested split (None) lowers unsplit, so it reads 1; no knob set at all
    (``knobs is None``, the facts-only question) reads None (= some plan)."""
    return None if knobs is None else (knobs.split_kv or 1)


def _thd_decode_leg_divisors(facts: "ga.SdpaGraphFacts") -> tuple:
    """The (Q, O, Stats) elements-per-token divisors of a ``_thd_decode_leg`` graph
    (Stats: 1 when no Stats output is declared)."""
    return (
        _ragged_row_divisor(facts.q_t),
        _ragged_row_divisor(facts.o_t),
        _ragged_row_divisor(facts.stats_t) if facts.stats_t is not None else 1,
    )


def rubin_dense_d128_shared_leg(capabilities: Capabilities, facts: "ga.SdpaGraphFacts", knobs: Optional[SdpaFwdKnobs] = None) -> bool:
    """Historical cc 10.7 dense half D128 decode/packing admission predicate (issue #1472).

    This includes the d64 envelope and excludes the pre-folded scale. The loader uses the shared decode tile
    at CGA1 and native SM107 prefill for packed CGA2. The historical predicate name and admission limits
    are retained for policy consumers. Twin of SdpaFwdDslSm100._rubin_shared_dense_leg; keep the gates in lockstep.

    ``knobs`` identifies the selected flavor. Native D64 dense and PackGQA plans
    use their own tile; a split request can still select D128 and this shared
    leg. A knob-less D64 graph selects the native tile and is not a shared leg."""
    return (
        capabilities.sm_lo == 107
        and not (facts.is_fp8 or facts.is_mxfp8)
        and not facts.thd
        and not facts.has_paged_kv
        and _selected_d_shape(capabilities, facts, knobs) == (128, 128)
        and not facts.attn_scale_prefolded
    )


def paged_thd_split_domain(capabilities: Capabilities, facts: "ga.SdpaGraphFacts") -> bool:
    """The paged subset of the bounded THD split contract."""
    return facts.has_paged_kv and thd_split_domain(capabilities, facts)


def thd_split_domain(capabilities: Capabilities, facts: "ga.SdpaGraphFacts") -> bool:
    """Fixed packed-Q bounds whose partial workspace is caller-owned."""
    return (
        capabilities.sm_lo in (100, 107)
        and (
            not facts.shape_overrides
            or (facts.max_total_seq_len_q is not None and 0 < facts.max_total_seq_len_q <= facts.b * facts.s_q)
            or (unbounded_override_split(facts) and device_split_domain(capabilities, facts))
            # D576 partials retain the native binder's B*S_q capacity clamp
            # when the graph omits the optional tighter total-Q bound.
            or ((facts.d_qk, facts.d_v) == SM100_NATIVE_D576_SHAPE and facts.max_total_seq_len_q is None and facts.b * facts.s_q > 0)
        )
        and (
            not facts.has_sink
            or supports_thd_split_sink(
                (facts.d_qk, facts.d_v),
                device_cc=facts.device_cc,
                fp8=facts.is_fp8 or facts.is_mxfp8,
                thd=facts.thd,
                paged=facts.has_paged_kv,
                max_q=facts.s_q,
            )
        )
        and not facts.has_epilogue_gate
        and supports_thd_split(
            (facts.d_qk, facts.d_v),
            device_cc=facts.device_cc,
            fp8=facts.is_fp8 or facts.is_mxfp8,
            thd=facts.thd,
            paged=facts.has_paged_kv,
            max_q=facts.s_q,
            padded_stats=facts.stats_t is not None and getattr(facts.stats_t, "ragged_offset", None) is None,
        )
    )


def _sm80_dense_override_decline(capabilities: Capabilities, facts: "ga.SdpaGraphFacts", split_kv: Optional[int]) -> Optional[str]:
    """The K-prefetch body's bounded dense plan, the one SM80 executor for shape overrides: it binds the live batch, lengths and
    strides of Q / K / V / O / Stats on every launch."""
    if not (
        capabilities.implementation == _sm80_k_prefetch.NAME
        and not (facts.thd or facts.has_paged_kv or facts.padded or (split_kv or 1) > 1)
        and not (facts.has_bias or facts.has_dropout or facts.has_alibi or facts.has_score_mod or facts.has_sink or facts.has_epilogue_gate)
        and not (facts.is_fp8 or facts.is_mxfp8 or _has_kv_descale(facts) or not facts.uniform_dtype)
        and facts.window_left is None
        and facts.right_bound in (None, 0)
        and getattr(cudnn._pybind_module._SdpaSm80FwdBinder, "supports_dense_bounded", False)
    ):
        return "SM80 shape/stride overrides run the K-prefetch body's bounded dense plan: half precision, unsplit, unpaged and unpadded, without bias, sink or window"
    if max(facts.b, facts.h_q) > _GRID_YZ_MAX:
        return f"SM80 dense shape overrides launch heads={facts.h_q} and batch={facts.b} on gridDim.y/z, past the CUDA limit of {_GRID_YZ_MAX}"
    return None


# The owners whose bounded dense split (shape overrides) binds the live S_q: the three-warpgroup owner, as its contract
# declares (BOUNDED_SPLIT, which config_sm90.validate_params and the adapter also read).
LIVE_S_Q_SPLIT_OWNERS = (_sm90_three_wg_owner.NAME,) if _sm90_three_wg_owner.BOUNDED_SPLIT else ()


def _sm90_three_wg_dense_bounded(facts: "ga.SdpaGraphFacts") -> bool:
    """Whether the three-warpgroup body's bounded dense plan serves this shape-override graph: half precision, unpaged, with
    a plain causal / no mask and no sink, bias, window or score outputs. A split runs and combines at the live extents."""
    return (
        not facts.thd
        and not facts.has_paged_kv
        and not (facts.has_bias or facts.has_score_max or facts.has_score_sum_exp or facts.has_sink or facts.is_fp8 or facts.is_mxfp8)
        and getattr(facts, "kv_dtype", None) not in (cudnn.data_type.FP8_E4M3, cudnn.data_type.FP8_E5M2)
        and facts.kv_block_descale_k_t is None
        and facts.window_left is None
        and not facts.right_band_widening
        and not facts.has_dropout
    )


def _prepared_decline_reason(capabilities: Capabilities, facts: "ga.SdpaGraphFacts", split_kv: Optional[int]) -> Optional[str]:
    """Pure admission for the graph's normalized VariantPack executor.

    Shared by planning and lowering; no adapter, tensor framework or compilation.
    ``split_kv=None`` asks whether the provider has a possible prepared plan.
    A complete assignment additionally checks the final O store's layout.
    Runtime geometry still has to fit the compiled binder's per-call contract.
    """
    if (
        capabilities.sm_lo == 90
        and facts.shape_overrides
        and not (
            capabilities.implementation == _sm90_d128_owner.NAME
            and not facts.has_paged_kv
            and (split_kv or 1) == 1
            # Dense overrides use the bounded half-precision body without additive bias or score outputs.
            and (facts.thd or not (facts.has_bias or facts.has_score_max or facts.is_fp8 or facts.is_mxfp8))
        )
        and not (capabilities.implementation == _sm90_three_wg_owner.NAME and _sm90_three_wg_dense_bounded(facts))
    ):
        return "SM90 prepared launch retains fixed graph geometry; shape/stride overrides are unsupported"
    if capabilities.sm_lo == 90 and facts.shape_overrides and not facts.thd and max(facts.b, facts.h_q) > _GRID_YZ_MAX:
        # The bounded dense plan launches in NATURAL order whatever the knobs, the live batch up to the declared one on gridDim.z.
        return f"SM90 dense shape overrides launch heads={facts.h_q} and batch={facts.b} on gridDim.y/z, past the CUDA limit of {_GRID_YZ_MAX}"
    if capabilities.sm_lo == 80 and facts.shape_overrides:
        return _sm80_dense_override_decline(capabilities, facts, split_kv)
    if capabilities.sm_lo not in (90, 100, 107, 120):
        return "this engine has no prepared shape/stride override executor"
    if (facts.is_fp8 or facts.is_mxfp8) and capabilities.sm_lo == 107 and facts.device_cc != (10, 7):
        return "prepared SM107 FP8/MXFP8 requires device cc 10.7"
    if facts.o_block_scale and (facts.sf_o_t is None or facts.dtype_o != {16: cudnn.data_type.FP4_E2M1, 32: cudnn.data_type.FP8_E4M3}.get(facts.o_block_scale)):
        return "prepared block-scaled output requires the matching O and SF_O declarations"
    if facts.o_block_scale and (facts.thd or facts.has_paged_kv or (split_kv or 1) > 1 or facts.shape_overrides or facts.has_epilogue_gate):
        return "prepared block-scaled outputs require fixed dense unsplit plans"
    if facts.is_mxfp8 and (
        capabilities.sm_lo not in (100, 107, 120)
        or (
            capabilities.sm_lo == 107
            and (split_kv or 1) > 1
            and (
                (facts.d_qk, facts.d_v) not in SM107_MXFP8_SPLIT_SHAPES
                or facts.dtype_o not in (cudnn.data_type.HALF, cudnn.data_type.BFLOAT16)
                or facts.has_paged_kv
                or facts.thd
            )
        )
        or not capabilities.is_mxfp8
        or facts.dtype_o not in (cudnn.data_type.HALF, cudnn.data_type.BFLOAT16, cudnn.data_type.FP8_E4M3, cudnn.data_type.FP8_E5M2, cudnn.data_type.FP4_E2M1)
        or (facts.has_epilogue_gate and capabilities.sm_lo != 107)
        or (facts.shape_overrides and not facts.thd)
    ):
        return "prepared MXFP8 serves SM100 fixed dense or bounded THD, SM107 fixed dense (split-KV at D128 with half outputs) or bounded THD scalar outputs, and SM120 fixed dense or THD plans"
    if facts.is_fp8 and (
        capabilities.sm_lo not in (90, 100, 107, 120)
        or facts.dtype_o not in (cudnn.data_type.HALF, cudnn.data_type.BFLOAT16, cudnn.data_type.FP8_E4M3, cudnn.data_type.FP8_E5M2, cudnn.data_type.FP4_E2M1)
        or (facts.has_epilogue_gate and capabilities.sm_lo != 107)
    ):
        return "prepared FP8 serves SM90, SM100, SM107 or SM120 scalar-scaled outputs"
    if capabilities.sm_lo == 120 and facts.has_paged_kv:
        if facts.thd and (facts.is_mxfp8 or capabilities.is_fp8 != facts.is_fp8 or not _sm120_paged_head_dims_supported(facts.d_qk, facts.d_v)):
            return "SM120 THD queries over paged KV are served by the FP16/BF16 and per-tensor FP8 prefill tiles with head dims through 256, divisible by 8"
        if (
            facts.is_mxfp8
            or (facts.is_fp8 and not (capabilities.is_fp8 and capabilities.paged_kv))
            or not _sm120_paged_head_dims_supported(facts.d_qk, facts.d_v, d512=True, d576=True)
        ):
            return "SM120 paged KV requires FP16/BF16 or per-tensor FP8 dense Q with head dims through 256 or D512/D576-V512 wide envelopes, divisible by 8"
    if facts.has_bias and capabilities.sm_lo == 120 and facts.shape_overrides:
        return "SM120 additive bias does not support execute-time shape/stride overrides"
    if facts.has_bias and capabilities.bias_d_shapes is None and capabilities.sm_lo not in (90, 120):
        # The resident-block rows, the SM90 D512 body and the SM120 rows bind the bias through the prepared binder
        # (bind_dense validates its runtime geometry; SM90 refuses overrides above); the SM80 row's bias travels through
        # its own adapter and stays off the prepared path.
        return "prepared overrides cannot use bias"
    if facts.thd:
        if facts.has_epilogue_gate:
            return "prepared THD overrides cannot use an epilogue gate"
        if (split_kv or 1) > 1:
            if facts.has_sink and not getattr(cudnn._pybind_module._SdpaThdBinder, "supports_paged_split_sink", False):
                return "packed split sinks require the matching native cuDNN Frontend extension"
            # Ragged-Q decode binds offsets through its dense launch. The
            # paged D128 THD leg instead owns bounded packed partial regions.
            return (
                None
                if _thd_decode_leg(capabilities, facts)
                or thd_split_domain(capabilities, facts)
                or sm90_paged_thd_domain(capabilities, facts)
                or sm120_thd_split_domain(capabilities, facts)
                else "prepared THD overrides cannot use split-KV"
            )
        return None
    if facts.has_epilogue_gate and (split_kv or 1) > 1 and facts.shape_overrides:
        # The d256 decode tile's split applies the gate in its combine, whose gate binding is fixed to the declared
        # (B, H_q, S_q, D_v) (prepared.CombineGate); an override-enabled graph may change either at execute.
        return (
            "prepared dense overrides cannot ride the gate-in-combine split (its gate binding is fixed to the declared (B, H_q, S_q, D_v)); "
            "a graph with execute-time shape overrides keeps the unsplit fused-gate kernel"
        )
    if facts.cu_seq_q_t is not None or facts.cu_seq_kv_t is not None:
        return "prepared dense overrides require per-batch lengths, not prefix sums"
    from cudnn.sdpa.fwd.config_sm100 import dense_bind_strides

    if capabilities.sm_lo == 90:
        from cudnn.sdpa.fwd.config_sm90 import dense_bind_strides

    tensors = [facts.q_t] + ([] if facts.has_paged_kv else [facts.k_t, facts.v_t])
    if facts.has_epilogue_gate:
        tensors.append(facts.epilogue_gate_t)
    if split_kv is not None and split_kv <= 1:
        tensors.append(facts.o_t)
    for tensor in tensors:
        if tensor is None:
            return "prepared overrides require declared operands"
        from cudnn.graph_types import storage_geometry

        geometry = storage_geometry(tensor.get_dim(), tensor.get_stride(), tensor.get_data_type())
        width = 1 if tensor.get_data_type() in (cudnn.data_type.FP8_E4M3, cudnn.data_type.FP8_E5M2, cudnn.data_type.FP4_E2M1) else 2
        if geometry is None or dense_bind_strides(*geometry, width) is None:
            return "prepared overrides require input and unsplit-output layouts that bind without a copy"
    if facts.o_t is None or not ga.dense_layout_ok(tuple(facts.o_t.get_dim()), tuple(facts.o_t.get_stride())):
        return "prepared overrides require a non-overlapping dense output layout"
    return None


def _beyond_dense_leg(facts: "ga.SdpaGraphFacts", knobs: Optional[SdpaFwdKnobs], allowed_legs: frozenset[str] = frozenset()) -> bool:
    """Whether any requested feature exceeds a tile's dense and allowed native legs."""
    return (
        _config_sm107.sm107_small_tile_leg(
            thd=facts.thd,
            paged=facts.has_paged_kv,
            score_stats=facts.has_score_max or facts.has_score_sum_exp,
            prefolded=facts.attn_scale_prefolded,
            split_kv=knobs.split_kv if knobs is not None else 1,
            pack_gqa=knobs.pack_gqa if knobs is not None else False,
            allowed_legs=allowed_legs,
        )
        is not None
    )


def _selected_d_shape(capabilities: Capabilities, facts: "ga.SdpaGraphFacts", knobs: Optional[SdpaFwdKnobs] = None) -> Optional[tuple[int, int]]:
    """Smallest native flavor whose envelope covers this graph -- honouring the
    per-shape envelope floors, so the knob domains (cga, split) describe the
    flavor the lowering will actually pick (api_dsl._pick_flavor walks the same
    floors). An exact native shape is always its own selection -- except a
    restricted tile, which is taken only when every requested feature fits its
    native legs (``_beyond_dense_leg`` False) at a cga inside its domain (``knobs.cga``
    unset or in ``cgas_by_d_shape``); otherwise the walk continues to the next
    covering shape, the route the graph took before the tile existed.  Callers
    that know the knobs pass them (``mismatch``, ``effective_cgas``); a
    knob-less call sees the graph-fact legs only."""

    exact = (facts.d_qk, facts.d_v)
    if exact in capabilities.d_shapes and exact not in capabilities.dense_only_d_shapes and exact not in dict(capabilities.native_legs_by_d_shape):
        # The exact shape is the smallest covering one; explicit engines declare thousands of exact pairs.
        return exact
    floors = dict(capabilities.d_envelope_floors)
    covering = [
        shape
        for shape in capabilities.d_shapes
        if facts.d_qk <= shape[0] and facts.d_v <= shape[1] and ((facts.d_qk, facts.d_v) == shape or min(facts.d_qk, facts.d_v) > floors.get(shape, 0))
    ]
    if capabilities.dense_only_d_shapes or capabilities.native_legs_by_d_shape:
        native_legs = dict(capabilities.native_legs_by_d_shape)
        restricted = capabilities.dense_only_d_shapes | native_legs.keys()
        cga = knobs.cga if knobs is not None else None
        domains = dict(capabilities.cgas_by_d_shape)
        covering = [
            shape
            for shape in covering
            if shape not in restricted
            or (not _beyond_dense_leg(facts, knobs, native_legs.get(shape, frozenset())) and (cga is None or cga in domains.get(shape, capabilities.cgas)))
        ]
    return min(covering, key=lambda shape: (shape[0], shape[1])) if covering else None


def sm120_decode_tile(capabilities: Capabilities, tile_m: Optional[int]) -> bool:
    """Whether ``tile_m`` runs the SM120 half DECODE tile (sm120/decode_f16_key_group/kernel.py):
    the f16/bf16 SM120 row with ``tile_m`` 16 or 32."""
    return capabilities.sm_lo == 120 and not (capabilities.is_fp8 or capabilities.is_mxfp8) and tile_m is not None and _sm120_is_decode_tile(tile_m)


def _sm120_tile_mismatch(capabilities: Capabilities, facts: "ga.SdpaGraphFacts", knobs: SdpaFwdKnobs) -> Optional[str]:
    """Why the SM120 kernel table has no CTA tile for ``knobs`` at this graph's
    head dims (None when it has one, or on any other row). ``tile_m`` and
    ``tile_n`` each pass their own domain in ``mismatch``; the template serving
    the head dims takes only the pairs ``config_sm120.tile_domain`` lists, and
    the decode tile (tile_m 16 / 32) adds its own graph conditions. Twin of the
    tile lines of ``api_dsl.SdpaFwdDslSm120.check_support``."""
    if capabilities.sm_lo != 120 or (knobs.tile_m is None and knobs.tile_n is None):
        return None
    if sm120_decode_tile(capabilities, knobs.tile_m):
        if facts.thd:
            return "the SM120 decode tile (tile_m 16 / 32) is dense-only; THD graphs run the prefill templates"
        if max(facts.d_qk, facts.d_v) > _SM120_GENERAL_HEAD_TILE_MAX:
            return f"the SM120 decode tile serves head dims up to {_SM120_GENERAL_HEAD_TILE_MAX}; graph has D_QK={facts.d_qk}/D_V={facts.d_v}"
        stage = _sm120_decode_kv_stage(*_sm120_head_tiles(facts.d_qk, facts.d_v, _SM120_HEAD_TILE_GRANULE))
        if knobs.tile_n is not None and knobs.tile_n != stage:
            return f"the SM120 decode tile streams {stage}-key K/V stages at D=({facts.d_qk}, {facts.d_v}); requested tile_n={knobs.tile_n}"
        return None
    domain = _sm120_tile_domain(facts.d_qk, facts.d_v, capabilities.is_fp8 or capabilities.is_mxfp8)
    # An unset tile_m runs the first sequence Q tile the table lists, else the
    # table's largest; an unset tile_n is picked from the table by SMEM fit.
    tile_m = knobs.tile_m
    if tile_m is None:
        tile_m = _SM120_SEQ_Q_TILES[0] if any(m == _SM120_SEQ_Q_TILES[0] for m, _ in domain) else max(m for m, _ in domain)
    served = (tile_m, knobs.tile_n) in domain if knobs.tile_n is not None else any(m == tile_m for m, _ in domain)
    if not served:
        return f"the SM120 kernel for D=({facts.d_qk}, {facts.d_v}) has no tile_m={knobs.tile_m}, tile_n={knobs.tile_n} tile; it takes {sorted(domain)}"
    return None


def sm90_packs_whole_group(facts: "ga.SdpaGraphFacts") -> bool:
    """Whether the SM90 three-WG body launches a packed graph whole-group (config_sm90.packs_whole_group, the adapter's
    rule); its pack group is then config_sm90.pack_group(G, True)."""
    from .config_sm90 import packs_whole_group

    return (
        facts.h_kv > 0
        and facts.h_q % facts.h_kv == 0
        and packs_whole_group(
            facts.h_q // facts.h_kv, facts.s_q, facts.d_qk, facts.d_v, facts.right_band_widening, paged_thd=bool(facts.thd and facts.has_paged_kv)
        )
    )


def pack_gqa_requires_divisible(capabilities: Capabilities, facts: "ga.SdpaGraphFacts", knobs: Optional[SdpaFwdKnobs] = None) -> bool:
    """Whether a packed GQA group must divide tile_m (``pack_gqa_requires_divisible``).

    The Rubin half policy row is not an engine: it answers for the fixed body
    its packed d32-d256 set resolves to, so candidate generation and the study
    keys follow the owner's packing contract.
    """
    if not capabilities.pack_gqa_requires_divisible:
        return False
    if capabilities.implementation == _half_single_q.NAME:
        # The single-Q body packs the whole group on its D64 and D128 flavors (dead tail rows) but for windowed launches
        # below one wave.
        return not (max(facts.d_qk, facts.d_v) <= 128 and _single_q_packs_whole(facts))
    if capabilities.sm_lo == 90 and capabilities.implementation in ("", _sm90_three_wg_owner.NAME, _sm90_bi_owner.NAME):
        # The three-WG body (the SM90 policy row and the batch-invariant class pack only through it) packs a whole
        # non-dividing group on its measured MTP band, gcd(G, 64) elsewhere.
        return not sm90_packs_whole_group(facts)
    if (
        capabilities.implementation in ("", _small_half_multi_q.NAME)
        and 100 <= capabilities.sm_lo
        and capabilities.sm_hi < 107
        and _sm100_multi_q_packs_whole(facts, knobs)
    ):
        return False
    if capabilities.implementation in ("", _D256_LOOKAHEAD) and 100 <= capabilities.sm_lo and capabilities.sm_hi < 107 and _sm100_d256_packs_whole(facts):
        return False
    if capabilities.implementation:
        return capabilities.pack_gqa_requires_divisible
    if capabilities.sm_lo != 107:
        # The SM100 / SM103 FP8 policy row answers for its d64 / d128 / d256 per-tensor bodies, which pack the whole group.
        if capabilities.is_fp8 and not capabilities.is_mxfp8:
            return not (_sm100_small_fp8_domain(facts) or _sm100_d256_fp8_domain(facts))
        # The SM100 / SM103 half row lowers a CGA 1 D128 packed set past swap-AB's eight live columns onto the single-Q
        # tile; it answers for its whole-group form on decode-shaped graphs (S_q tokens within one 128-row tile).
        g = facts.h_q // facts.h_kv if facts.h_kv else 0
        if (
            100 <= capabilities.sm_lo
            and capabilities.sm_hi < 107
            and not (capabilities.is_fp8 or capabilities.is_mxfp8)
            and facts.thd
            and knobs is not None
            and (knobs.split_kv or 1) > 1
            and knobs.cga in (None, 1)
            and max(facts.d_qk, facts.d_v) <= 128
            and 1 < g <= 128
            and _single_q_packs_whole(facts)
        ):
            # A CGA 1 THD split set lowers onto the single-Q body, which packs the whole group on its D64 and D128 flavors.
            return False
        if (
            100 <= capabilities.sm_lo
            and capabilities.sm_hi < 107
            and not (capabilities.is_fp8 or capabilities.is_mxfp8)
            and 64 < max(facts.d_qk, facts.d_v) <= 128
            and (knobs is None or knobs.cga in (None, 1))
            and facts.has_paged_kv
            and not facts.thd
            and 1 < g
            and _d128_live_columns(facts.s_q, g, facts.device_cc)
        ):
            # A paged decode set within the swap-AB tile's live columns packs the whole group (dead tail columns).
            return False
        return not (
            100 <= capabilities.sm_lo
            and capabilities.sm_hi < 107
            and not (capabilities.is_fp8 or capabilities.is_mxfp8)
            and 64 < max(facts.d_qk, facts.d_v) <= 128
            and (knobs is None or knobs.cga in (None, 1))
            and 1 < g <= 128
            and 8 < facts.s_q * g
            and facts.s_q <= 128 // g
            and _single_q_packs_whole(facts)
        )
    if capabilities.is_fp8 and not capabilities.is_mxfp8:
        # The Rubin FP8 policy row answers for its d64 / d128 / d256 per-tensor bodies, which pack the whole group.
        return not (_sm107_small_fp8_domain(facts) or _sm107_d256_fp8_owner.in_domain(facts))
    if capabilities.is_mxfp8 or not _sm107_shared_half.in_domain(facts):
        return True
    try:
        geometry = select_sm107_half_geometry(facts, replace(knobs or SdpaFwdKnobs(), pack_gqa=True))
    except ValueError:
        return True
    return getattr(geometry, "pack_gqa_requires_divisible", True)


def _sm100_multi_q_packs_whole(facts, knobs: Optional[SdpaFwdKnobs]) -> bool:
    """The SM100 / SM103 half D128 multi-Q body packs this graph's group whole (``d128_f16_multi_q.contract.packs_whole_group``)."""
    return (
        facts.h_kv > 0
        and facts.h_q % facts.h_kv == 0
        and not (facts.is_fp8 or facts.is_mxfp8)
        and 64 < max(facts.d_qk, facts.d_v) <= 128
        and _small_half_multi_q.packs_whole_group(
            facts.h_q // facts.h_kv, thd=bool(facts.thd), paged=bool(facts.has_paged_kv), split_kv=(knobs.split_kv if knobs is not None else None) or 1
        )
    )


def _sm100_d256_packs_whole(facts) -> bool:
    """The SM100 / SM103 half D256 lookahead body packs this graph's group whole (``d256_f16_lookahead.contract.packs_whole_group``)."""
    from .kernels.sm100.d256_f16_lookahead.contract import packs_whole_group

    return (
        facts.h_kv > 0
        and facts.h_q % facts.h_kv == 0
        and not (facts.is_fp8 or facts.is_mxfp8)
        and (facts.d_qk, facts.d_v) == (256, 256)
        and packs_whole_group(
            facts.h_q // facts.h_kv,
            thd=bool(facts.thd),
            paged=bool(facts.has_paged_kv),
            batch_invariant=bool(facts.batch_invariant),
            epilogue_gate=bool(facts.has_epilogue_gate),
        )
    )


def _d128_live_columns(s_q: int, group: int, device_cc) -> int:
    from .kernels.sm100.d256_f16_swap_ab.contract import d128_live_columns

    return d128_live_columns(s_q, group, device_cc)


def _single_q_packs_whole(facts) -> bool:
    return decode_tile_packs_whole(facts.b, facts.h_kv, facts.window_left is not None, facts.device_sm_count or 0, facts.s_q, facts.d_qk, facts.h_q)


def pack_gqa_partial(capabilities: Capabilities, facts: "ga.SdpaGraphFacts", knobs: Optional[SdpaFwdKnobs] = None) -> bool:
    """Whether the flavor this graph lowers onto packs a proper divisor of a
    GQA group that does not divide tile_m (``pack_gqa_partial_d_shapes``).

    A pinned plan supplies its knobs: packing can select a wider native tile
    than the graph's unpacked flavor. Fact-only callers retain their domain.
    """
    return capabilities.pack_gqa_partial_d_shapes is not None and _selected_d_shape(capabilities, facts, knobs) in capabilities.pack_gqa_partial_d_shapes


def effective_sched_policies(capabilities: Capabilities, facts: "ga.SdpaGraphFacts", knobs: Optional[SdpaFwdKnobs] = None) -> frozenset[int]:
    """Scheduler domain of the native flavor the lowering will pick.

    Row-wide `sched_policies` is the floor; a `sched_policies_by_d_shape` entry
    for the selected flavor replaces it. That is what lets one Rubin row serve a
    d256 kernel that honours LPT next to flavors that do not.  ``knobs`` (when
    the caller has them) route a dense-only tile's non-dense legs to the flavor
    that carries them (``_selected_d_shape``), and name the SM120 decode tile,
    which walks its units in launch order (SCHED_NATURAL only).
    """
    if capabilities.sm_lo == 90 and facts.thd and capabilities.score_stats_thd:
        from .config_sm90 import D192_128_FLAVOR

        if (
            capabilities.implementation != _sm90_d128_owner.NAME
            and facts.causal
            and (facts.has_score_max or facts.has_score_sum_exp)
            and (facts.d_qk, facts.d_v) == D192_128_FLAVOR
        ):
            return frozenset({SCHED_NATURAL, SCHED_LPT})
        return frozenset({SCHED_NATURAL})
    if knobs is not None and sm120_decode_tile(capabilities, knobs.tile_m):
        return frozenset({SCHED_NATURAL})
    if capabilities.implementation in (_sm90_d128_owner.NAME, _sm90_three_wg_owner.NAME, _sm80_k_prefetch.NAME) and facts.shape_overrides and not facts.thd:
        # The bounded dense plan sizes its grid from the live extents on every launch.
        return frozenset({SCHED_NATURAL})
    selected = _selected_d_shape(capabilities, facts, knobs)
    if selected is not None:
        for shape, shape_domain in capabilities.sched_policies_by_d_shape:
            if shape == selected:
                return shape_domain
    return capabilities.sched_policies


def _sm80_explicit_tile_domains(capabilities: Capabilities, facts: "ga.SdpaGraphFacts", knobs: Optional[SdpaFwdKnobs]):
    if capabilities.sm_lo == 80 and knobs is not None and (knobs.tile_m is not None or knobs.tile_n is not None):
        try:
            return _sm80_graph_tile_domains(facts.d_qk, facts.d_v)
        except ValueError:
            return frozenset(), frozenset()
    return None


def effective_swap_abs(capabilities: Capabilities, facts: "ga.SdpaGraphFacts", knobs: SdpaFwdKnobs) -> frozenset[int]:
    """The existing prefill and swap-AB decode bodies on the same legal graph."""
    if not capabilities.swap_abs or not facts.is_fp8 or facts.o_block_scale or facts.softmax_precision not in (None, cudnn.data_type.FLOAT):
        return frozenset()
    if facts.has_bias or facts.has_kv_mask or facts.has_epilogue_gate or facts.has_score_max or facts.has_score_sum_exp or facts.attn_scale_prefolded:
        return frozenset()
    shape = _selected_d_shape(capabilities, facts, knobs)
    geometry = dict(
        device_cc=facts.device_cc,
        paged=facts.has_paged_kv,
        thd=facts.thd,
        batch_size=facts.b,
        s_q=facts.s_q,
        h_q=facts.h_q,
        h_kv=facts.h_kv,
        pack_gqa=knobs.pack_gqa,
        cga=knobs.cga,
    )
    if not (supports_d64_fp8_swap_ab(shape, **geometry) or supports_dense_fp8_swap_ab(shape, **geometry, tile_n=knobs.tile_n)):
        return frozenset()
    return capabilities.swap_abs


def effective_tile_ms(capabilities: Capabilities, facts: "ga.SdpaGraphFacts", knobs: Optional[SdpaFwdKnobs] = None) -> frozenset[int]:
    """Q tile-height domain of the d-shape the lowering will pick.  Explicit SM80 tile knobs read the native query
    tiles of the graph's head dims (``_sm80_explicit_tile_domains``), which keeps the default proposal domain
    unchanged.  Otherwise row-wide ``tile_ms`` is the floor, and a ``tile_ms_by_d_shape`` entry for the selected
    d-shape replaces it, as ``effective_sched_policies`` does for the scheduler and ``effective_tile_ns`` for the KV
    tile."""
    sm80_domains = _sm80_explicit_tile_domains(capabilities, facts, knobs)
    if sm80_domains is not None:
        return sm80_domains[0]
    selected = _selected_d_shape(capabilities, facts, knobs)
    if selected is not None:
        for shape, shape_domain in capabilities.tile_ms_by_d_shape:
            if shape == selected:
                return shape_domain
    return capabilities.tile_ms


def effective_tile_ns(capabilities: Capabilities, facts: "ga.SdpaGraphFacts", knobs: Optional[SdpaFwdKnobs] = None) -> frozenset[int]:
    """KV tile-width domain of the native flavor the lowering will pick: row-wide ``tile_ns`` is the floor, a
    ``tile_ns_by_d_shape`` entry for the selected flavor replaces it (the Rubin small tiles render 64 and 128, the
    native D128 rendering additionally admits explicit 64 on its double-score pipeline)."""
    sm80_domains = _sm80_explicit_tile_domains(capabilities, facts, knobs)
    if sm80_domains is not None:
        return sm80_domains[1]
    if capabilities.implementation == _sm90_d128_owner.NAME and not facts.thd and facts.has_score_max:
        return frozenset({_sm90_d128_owner.geometry(facts).kv_tile})
    selected = _selected_d_shape(capabilities, facts, knobs)
    if (
        selected == (64, 64)
        and facts.thd
        and not (facts.is_fp8 or facts.is_mxfp8)
        and (capabilities.sm_lo == 100 or (capabilities.sm_lo != 90 and knobs is not None and (knobs.split_kv or 1) > 1))
    ):
        # Native SM100 D64 THD and the shared split body use N128. The N64
        # small-tile factory serves dense, unpacked inputs on SM100 only.
        # SM90's three-WG split body keeps the row's N64.
        return frozenset({128})
    if capabilities.sm_lo == 107 and facts.is_fp8 and not facts.is_mxfp8:
        # Explicit per-tensor widths do not inherit the half-precision resident-arm
        # default picker. Keep the row's default128 while admitting the D64 option.
        return dict(SM107_FP8_TILE_NS_BY_D_SHAPE).get(selected, capabilities.tile_ns)
    if capabilities.sm_lo == 107 and supports_native_d128_narrow_tile(
        selected,
        device_cc=facts.device_cc,
        half_precision=facts.dtype in (cudnn.data_type.HALF, cudnn.data_type.BFLOAT16),
        thd=facts.thd,
        paged=facts.has_paged_kv,
        cga=knobs.cga if knobs is not None else None,
        split_kv=(knobs.split_kv or 1) if knobs is not None else 1,
        has_bias=facts.has_bias,
        has_kv_mask=facts.has_kv_mask,
    ):
        return frozenset({64, 128})
    if selected is not None:
        for shape, shape_domain in capabilities.tile_ns_by_d_shape:
            if shape == selected:
                return shape_domain
    return capabilities.tile_ns


def thd_stats_ragged(facts: "ga.SdpaGraphFacts") -> bool:
    """No Stats output, or Stats in the packed ragged layout a THD split's combine writes (not padded per sequence)."""
    return facts.stats_t is None or getattr(facts.stats_t, "ragged_offset", None) is not None


def sm90_paged_thd_domain(capabilities: Capabilities, facts: "ga.SdpaGraphFacts") -> bool:
    """SM90 half THD queries over paged K/V (the three-WG body): PackGQA and the packed split apply."""
    return (
        capabilities.sm_lo == 90
        and facts.thd
        and facts.has_paged_kv
        and not (facts.is_fp8 or facts.is_mxfp8 or facts.has_epilogue_gate)
        and thd_stats_ragged(facts)
    )


def sm120_thd_split_domain(capabilities: Capabilities, facts: "ga.SdpaGraphFacts") -> bool:
    """SM120 half THD queries over paged K/V on the general tile (D256 on its all-compute tile): compact per-token partials and the
    packed combine. The legacy SM120 policy row (no implementation) delegates these shapes to those tiles, so it proposes the split too."""
    return (
        capabilities.sm_lo == 120
        and (facts.d_qk, facts.d_v) in _SM120_HALF_EXACT_SHAPES
        and capabilities.implementation in ("", _SM120_D256_ALL_COMPUTE if (facts.d_qk, facts.d_v) == _SM120_D256 else _SM120_F16_GENERAL)
        and facts.thd
        and facts.has_paged_kv
        and not (facts.is_fp8 or facts.is_mxfp8 or facts.has_epilogue_gate)
        and thd_stats_ragged(facts)
    )


def sm80_thd_split_domain(capabilities: Capabilities, facts: "ga.SdpaGraphFacts") -> bool:
    """SM80 half THD graphs whose split partials the shared combine can place: O, and Stats when present, carry ragged
    offsets whose multiplier divides the token stride (``_ragged_row_divisor``). The adapter (``SdpaFwdDslSm80``) owns the
    dense partial slabs; a port on a dense batch pitch has no token origin for the combine."""
    return (
        capabilities.sm_lo == 80
        and facts.thd
        and not (facts.is_fp8 or facts.is_mxfp8 or facts.has_epilogue_gate)
        and _ragged_row_divisor(facts.o_t) is not None
        and (facts.stats_t is None or _ragged_row_divisor(facts.stats_t) is not None)
    )


def packed_thd_split(capabilities: Capabilities, facts: "ga.SdpaGraphFacts", knobs: SdpaFwdKnobs) -> bool:
    """Whether these knobs split a THD graph through the prepared packed split host (``_thd_split_host``)."""
    if capabilities.sm_lo == 90:
        return knobs.cga in (None, 1) and (knobs.split_kv or 1) > 1 and sm90_paged_thd_domain(capabilities, facts)
    if capabilities.sm_lo == 120:
        return (knobs.split_kv or 1) > 1 and not sm120_decode_tile(capabilities, knobs.tile_m) and sm120_thd_split_domain(capabilities, facts)
    split_cga = knobs.cga if knobs.cga is not None else (1 if (facts.d_qk, facts.d_v) == (64, 64) else 2)
    return (
        split_cga == (2 if (facts.d_qk, facts.d_v) in ((256, 256), SM100_NATIVE_D576_SHAPE) else 1)
        and (knobs.split_kv or 1) > 1
        and thd_split_domain(capabilities, facts)
    )


# CUDA caps gridDim.y and gridDim.z at 65535 (#1573).
_GRID_YZ_MAX = 65535


def launch_grid_mismatch(capabilities: Capabilities, facts: "ga.SdpaGraphFacts", knobs: SdpaFwdKnobs) -> Optional[str]:
    """Why these knobs' launch grid puts more than 65535 on gridDim.y or .z, else ``None``.

    The NATURAL scheduler launches heads and batch x split_kv on y/z; the LPT
    policies and the SM100+/SM120 ragged grids are flat. The d256 decode tile
    keeps batch on y, the SM80/SM90 ragged grids keep heads and batch x split_kv
    on y/z, and
    the split-KV combine keeps heads and batch on y/z, under every policy; the
    packed THD split combine keeps only heads on y. Packed
    GQA launches fewer head rows; ``h_q`` bounds them from above because the
    packing factor is per kernel flavor.
    """
    if capabilities.implementation == _sm100_bi_lookahead_owner.NAME:
        # Its walk launches fewer CTA pairs per row than split_kv partials.
        return _sm100_bi_lookahead_owner.launch_grid_mismatch(facts, knobs)
    batch, heads = facts.b * (knobs.split_kv or 1), facts.h_q
    if capabilities.implementation in (_sm100_bi_swap_owner.NAME, _sm107_bi_swap_owner.NAME):
        # Direct grid (units, B, chunks) (one chunk per CTA); the persistent walk launches flat. The ordered fixup: (S_q, H, B).
        split = knobs.split_kv or 1
        if knobs.kv_chunk_split != 2 and max(facts.b, split) > _GRID_YZ_MAX:
            return f"the swap-AB placement launches batch={facts.b} on gridDim.y and {split} KV chunks on gridDim.z, past the CUDA limit of {_GRID_YZ_MAX}"
        if split > 1 and max(heads, facts.b) > _GRID_YZ_MAX:
            return f"the ordered fixup launches heads={heads} and batch={facts.b} on gridDim.y/z, past the CUDA limit of {_GRID_YZ_MAX}"
        # The persistent walk counts its items, dead (m, l) slots and Stats planes in Int32. Each head group holds a live
        # (head, token) row and at most 64 box rows, so this product bounds all three.
        if knobs.kv_chunk_split == 2 and heads * max(facts.s_q, 1) * split * max(64, 2 * facts.b) >= 2**31:
            return f"the persistent walk indexes heads={heads} x S_q={facts.s_q} x {split} KV chunks x batch={facts.b} past the 32-bit range"
        return None
    if capabilities.implementation in (_small_fp8_swap_ab.NAME, _sm107_swap_fp8_owner.NAME):
        # Grid (head units x token units, B, chunks); the two-launch form's combine keeps heads and batch x split_kv on
        # gridDim.y/z.
        split = knobs.split_kv or 1
        if max(facts.b, split) > _GRID_YZ_MAX:
            return f"the FP8 swap-AB tile launches batch={facts.b} on gridDim.y and {split} KV chunks on gridDim.z, past the CUDA limit of {_GRID_YZ_MAX}"
        if split > 1 and not knobs.cluster_reduce and max(heads, batch) > _GRID_YZ_MAX:
            return f"the split-KV combine launches heads={heads} and batch x split_kv={batch} on gridDim.y/z, past the CUDA limit of {_GRID_YZ_MAX}"
        return None
    if max(batch, heads) <= _GRID_YZ_MAX:
        return None
    if capabilities.sm_lo in (80, 90) and facts.thd:
        return f"SM{capabilities.sm_lo} THD launches heads={heads} and batch x split_kv={batch} on gridDim.y/z, past the CUDA limit of {_GRID_YZ_MAX}"
    if capabilities.sm_lo in (80, 90) and (knobs.split_kv or 1) > 1:
        if max(facts.b, heads, knobs.split_kv) <= _GRID_YZ_MAX:
            return None
        return "SM80/SM90 split-KV requires batch, heads and split count each at most 65535"
    if packed_thd_split(capabilities, facts, knobs):
        # The packed combine launches ((t_q+3)//4, heads, 1) and the split attention a flat grid.
        if heads <= _GRID_YZ_MAX:
            return None
        return f"the packed split-KV combine launches heads={heads} on gridDim.y, past the CUDA limit of {_GRID_YZ_MAX}"
    if (knobs.split_kv or 1) > 1 and max(facts.b, heads) > _GRID_YZ_MAX:
        return f"the split-KV combine launches heads={heads} and batch={facts.b} on gridDim.y/z, past the CUDA limit of {_GRID_YZ_MAX}"
    if d256_decode_tile_selected(capabilities, facts, _decode_tile_pack_g(facts, knobs), _decode_tile_split_kv(knobs)):
        if facts.b <= _GRID_YZ_MAX:
            return None
        return f"the d256 decode tile launches batch={facts.b} on gridDim.y, past the CUDA limit of {_GRID_YZ_MAX}"
    if facts.thd:
        if capabilities.sm_lo not in (80, 90):
            return None
        return f"the ragged grid launches heads={heads} and batch={facts.b} on gridDim.y/z, past the CUDA limit of {_GRID_YZ_MAX}"
    if knobs.sched_policy not in (None, SCHED_NATURAL):
        return None
    return (
        f"SCHED_POLICY=NATURAL launches heads={heads} and batch x split_kv={batch} on gridDim.y/z, "
        f"past the CUDA limit of {_GRID_YZ_MAX}; the LPT policies launch a flat grid"
    )


def sm100_nonpaged_d128_thd_single_cta_leg(capabilities: Capabilities, facts: "ga.SdpaGraphFacts", *, cga, split_kv) -> bool:
    """The SM100 single-CTA D128 half THD prefill leg of a graph (``config_sm100.supports_sm100_nonpaged_d128_thd_single_cta``):
    half inputs, no pre-folded scale, one query head per KV head, a plain mask."""
    return (
        capabilities.sm_lo == 100
        and not facts.attn_scale_prefolded
        and facts.dtype in (cudnn.data_type.BFLOAT16, cudnn.data_type.HALF)
        and supports_sm100_nonpaged_d128_thd_single_cta(
            (facts.d_qk, facts.d_v),
            device_cc=facts.device_cc,
            fp8=facts.is_fp8 or facts.is_mxfp8,
            thd=facts.thd,
            paged=facts.has_paged_kv,
            cga=cga,
            split_kv=split_kv or 1,
            one_head_per_kv=facts.h_kv > 0 and facts.h_q == facts.h_kv,
            plain_mask=(
                facts.window_left is None
                and not facts.right_band_widening
                and not facts.has_sink
                and not facts.has_bias
                and not facts.has_kv_mask
                and not facts.has_epilogue_gate
            ),
        )
    )


def native_small_half_dense_paged_leg(capabilities: Capabilities, facts: "ga.SdpaGraphFacts", knobs: Optional[SdpaFwdKnobs] = None) -> bool:
    return capabilities.sm_lo == 107 and _config_sm107.supports_native_small_half_dense_paged(
        _selected_d_shape(capabilities, facts, knobs),
        device_cc=facts.device_cc,
        fp8=facts.is_fp8 or facts.is_mxfp8,
        thd=facts.thd,
        paged=facts.has_paged_kv,
    )


def native_d512_dense_leg(capabilities: Capabilities, facts: "ga.SdpaGraphFacts", knobs: Optional[SdpaFwdKnobs] = None) -> bool:
    return capabilities.sm_lo == 107 and _config_sm107.supports_native_d512_dense_pack_split(
        _selected_d_shape(capabilities, facts, knobs),
        device_cc=facts.device_cc,
        fp8=facts.is_fp8 or facts.is_mxfp8,
        thd=facts.thd,
        paged=facts.has_paged_kv,
        cga=knobs.cga if knobs is not None else None,
    )


def native_d192_multi_q_leg(capabilities: Capabilities, facts: "ga.SdpaGraphFacts", knobs: Optional[SdpaFwdKnobs] = None) -> bool:
    return capabilities.sm_lo == 107 and _config_sm107.supports_native_d192_multi_q(
        _selected_d_shape(capabilities, facts, knobs),
        device_cc=facts.device_cc,
        fp8=facts.is_fp8 or facts.is_mxfp8,
        paged=facts.has_paged_kv,
        thd=facts.thd,
        pack_gqa=knobs is not None and knobs.pack_gqa,
        cga=knobs.cga if knobs is not None else None,
        split_kv=(knobs.split_kv or 1) if knobs is not None else 1,
    )


# K/V bytes of a graph (B x KV heads x S_kv x (d_qk + d_v), one byte per element) up to which the single-CTA per-tensor fp8
# d128 / d192x128 builds are listed on the 107 line.
_SM107_D192_PT_CGA1_KV_BYTES_MAX = 96 * 1024 * 1024


def effective_cgas(capabilities: Capabilities, facts: "ga.SdpaGraphFacts", split_kv: Optional[int] = None, cga: Optional[int] = None) -> frozenset[int]:
    """CGA domain of the native flavor and split leg selected by the graph.

    ``cga`` is the REQUESTED width when the caller validates one (``mismatch``):
    on a row with ``dense_only_d_shapes`` the flavor a request lands on depends
    on it (a cga2 request at D <= 32 selects the 64-wide tile, not the
    cga1-only 32-wide one), so the domain returned is that flavor's.  Without
    it (the heuristics' auto pick) the domain is the dense selection's."""

    if capabilities.implementation in _sm107_wide_half.IMPLEMENTATIONS:
        return frozenset({_sm107_wide_half.explicit_geometry(capabilities.implementation, facts).cluster_m})
    if capabilities.implementation in _sm107_mid_half.IMPLEMENTATIONS:
        return frozenset({_sm107_mid_half.explicit_geometry(capabilities.implementation, facts, SdpaFwdKnobs()).cga})
    if capabilities.implementation in _sm107_shared_half.IMPLEMENTATIONS:
        return frozenset({_sm107_shared_half.explicit_geometry(capabilities.implementation, facts, SdpaFwdKnobs()).cga})
    if capabilities.implementation in (_sm107_small_half.BATCH_PAIR, _sm107_swap_fp8_owner.NAME):
        return frozenset({1})
    if capabilities.implementation in _D512_IMPLEMENTATIONS:
        from .kernels.sm100.d512_f16_contract import explicit_geometry

        return frozenset({explicit_geometry(capabilities.implementation, facts).cluster_m})
    if capabilities.sm_lo == 80 and cga is not None:
        return frozenset({1})
    _knobs = SdpaFwdKnobs(split_kv=split_kv, cga=cga) if (split_kv is not None or cga is not None) else None
    selected = _selected_d_shape(capabilities, facts, _knobs)
    if capabilities.sm_lo == 107 and not (facts.is_fp8 or facts.is_mxfp8) and facts.has_paged_kv and selected == (192, 128):
        return frozenset({2})
    if sm100_nonpaged_d128_thd_single_cta_leg(capabilities, facts, cga=cga, split_kv=split_kv):
        return frozenset({1, 2})
    if capabilities.sm_lo == 107 and capabilities.is_fp8 and selected == (128, 128) and not facts.thd and not facts.has_paged_kv and (split_kv or 1) > 1:
        # Native per-tensor D128 has single-CTA FP32 partial stores as well
        # as the collective path. The split domain is independent of the
        # unsplit small-working-set policy below; ranking chooses between them.
        return frozenset({1, 2})
    if (
        capabilities.sm_lo == 107
        and (capabilities.is_fp8 or capabilities.is_mxfp8)
        and selected == (128, 128)
        and not facts.thd
        and not facts.has_paged_kv
        and (split_kv or 1) == 1
        and int(facts.b) * int(facts.h_kv) * int(facts.s_kv) * (int(facts.d_qk) + int(facts.d_v)) <= _SM107_D192_PT_CGA1_KV_BYTES_MAX
    ):
        # Quantized d128 on the 107 line, dense unsplit: both widths.
        return frozenset({1, 2})
    if (
        capabilities.sm_lo == 107
        and (capabilities.is_fp8 or capabilities.is_mxfp8)
        and selected == (192, 128)
        and not facts.thd
        and not facts.has_paged_kv
        and (split_kv or 1) == 1
        and facts.causal
        and int(facts.h_q) == int(facts.h_kv)
        and (capabilities.is_mxfp8 or facts.dtype_o in (cudnn.data_type.FP8_E4M3, cudnn.data_type.FP8_E5M2))
        and int(facts.b) * int(facts.h_kv) * int(facts.s_kv) * (int(facts.d_qk) + int(facts.d_v)) <= _SM107_D192_PT_CGA1_KV_BYTES_MAX
    ):
        # Quantized d192x128 on the 107 line, dense unsplit MHA under a causal band (fp8 O for the per-tensor kernel): both widths.
        return frozenset({1, 2})
    if (
        capabilities.sm_lo == 107
        and not facts.attn_scale_prefolded
        and supports_nonpaged_d128_thd_prefill(
            (facts.d_qk, facts.d_v),
            device_cc=facts.device_cc,
            fp8=facts.is_fp8 or facts.is_mxfp8,
            thd=facts.thd,
            paged=facts.has_paged_kv,
            cga=cga,
            split_kv=split_kv or 1,
        )
    ):
        return frozenset({1, 2})
    if capabilities.sm_lo == 107 and supports_paged_prefill_cga1(
        (facts.d_qk, facts.d_v),
        device_cc=facts.device_cc,
        fp8=facts.is_fp8 or facts.is_mxfp8,
        thd=facts.thd,
        paged=facts.has_paged_kv,
        split_kv=split_kv or 1,
        max_q=facts.s_q,
    ):
        return frozenset({1, 2})
    if capabilities.sm_lo == 107 and (split_kv or 1) > 1 and _thd_decode_leg(capabilities, facts):
        return frozenset({1})
    if (split_kv or 1) > 1 and thd_split_domain(capabilities, facts):
        return frozenset({2 if (facts.d_qk, facts.d_v) in ((256, 256), SM100_NATIVE_D576_SHAPE) else 1})
    if capabilities.sm_lo == 107 and not facts.has_paged_kv and selected == (192, 128):
        # An explicit unsplit request uses no partial workspace, so it does not
        # need the split path's total-Q capacity bound for shape overrides.
        # Keep all other flavor restrictions and the automatic domain intact.
        domain_facts = replace(facts, shape_overrides=False) if cga == 1 and (split_kv or 1) == 1 else facts
        if thd_split_domain(capabilities, domain_facts):
            return frozenset({1, 2})
    if (
        capabilities.sm_lo == 107
        and selected == (128, 128)
        and not (capabilities.is_fp8 or capabilities.is_mxfp8)
        and not rubin_dense_d128_shared_leg(capabilities, facts, _knobs)
        and not native_small_half_dense_paged_leg(capabilities, facts, _knobs)
    ):
        # cc 10.7 half row: the (128, 128) cga1 entry of cgas_by_d_shape names the shared SM100 DECODE tile compiled for
        # cc 10.7 (issue #1472), a DENSE half leg (rubin_dense_d128_shared_leg): a ragged graph outside the single-CTA
        # legs above keeps the cga2 prefill pipeline. Native dense paged D128 has its own domain;
        # the pre-folded scale lives in the Rubin sibling only, and quantized facts never ride this row.
        # Narrow the DOMAIN so neither a proposal nor a pin reaches the tile.
        return frozenset({2})
    if capabilities.sm_lo == 107 and capabilities.is_mxfp8 and selected == (256, 256):
        # d256 MXFP8 on cc 10.7: the dense unsplit legs run the 2-CTA pair, everything else one CTA
        # (config_sm100.d256_mxfp8_pair_leg; heuristics.select_d256_auto_knobs picks the same width).
        pair = d256_mxfp8_pair_leg(device_cc=facts.device_cc, pertensor=False, thd=facts.thd, paged=facts.has_paged_kv, split_kv=split_kv or 1)
        return frozenset({1, 2}) if pair else frozenset({1})
    domain = capabilities.cgas
    if selected is not None:
        for shape, shape_domain in capabilities.cgas_by_d_shape:
            if shape == selected:
                domain = shape_domain
                break
        if (split_kv or 1) > 1:
            for shape, split_domain in capabilities.split_cgas_by_d_shape:
                if shape == selected:
                    domain = split_domain
                    break
    if (facts.has_score_max or facts.has_score_sum_exp) and 2 in domain:
        # The score side outputs are stored by the 2-CTA prefill tile only (the cga1 decode tile of the
        # d128 / d64 f16 flavors carries no store): narrow the domain so the heuristics propose the prefill
        # tile for a decode-shaped graph instead of a candidate mismatch() would decline.
        return frozenset({2})
    return domain


_amax_s_warned = False


def _warn_amax_s_declared_once() -> None:
    """Reached only past the device-arch check, so it fires where a FROST FP8 row would otherwise consider the graph."""
    global _amax_s_warned
    if _amax_s_warned:
        return
    _amax_s_warned = True
    logging.getLogger(__name__).warning(
        "sdpa_fp8: the graph declares the deprecated Amax_S output, which the FROST engines do not produce, so it runs on "
        "cuDNN backend engines only (up to ~2x slower on some shapes). Leave Amax_S virtual and set scale_s from the bounds in "
        "docs/operations/Attention.md, 'Amax S' (448 for E4M3 without dropout)."
    )


def _resident_arm_layout_decline(facts: "ga.SdpaGraphFacts") -> Optional[str]:
    """Resident bias/mask operands share the native dense layout contract.

    Pure-fact capability probes may omit descriptors; real declarations are
    checked here and by the standalone adapter before compilation.
    """
    from cudnn.graph_types import storage_geometry
    from cudnn.sdpa.fwd.config_sm100 import dense_bind_strides

    for name, t in (("Q", facts.q_t), ("K", facts.k_t), ("V", facts.v_t), ("O", facts.o_t)):
        if t is None or not (hasattr(t, "get_dim") and hasattr(t, "get_stride") and hasattr(t, "get_data_type")):
            continue
        geometry = storage_geometry(t.get_dim(), t.get_stride(), t.get_data_type())
        if geometry is None or dense_bind_strides(*geometry, 2) is None:
            return (
                f"the resident-block arms (bias / kv_mask) bind through the prepared launch only, and {name}'s layout (dim {tuple(t.get_dim())}, "
                f"strides {tuple(t.get_stride())}) does not bind without a copy: 16-byte-aligned covering B/H/S strides are required"
            )
    return None


def _bias_arm_decline(capabilities: Capabilities, facts: "ga.SdpaGraphFacts", knobs: Optional[SdpaFwdKnobs]) -> Optional[str]:
    """The resident-bias / kv_mask arm's gates (a row with ``bias_d_shapes`` or ``kv_mask``): the legs it does not carry,
    the flavor the graph selects, the operands' layouts and -- for a graph WITH a bias -- the S_kv budget of the resident
    block (the kv_mask ALONE stages nothing in SMEM and carries no budget) -- at the plan's cga
    when the knobs carry one, else at ANY width of the flavor's domain (the heuristics' row-level probe: the row serves
    the graph when some width holds the block; ``heuristics._auto_sched_cga`` then picks the narrowest such width through
    ``config_sm107.sm107_bias_auto_cga`` and every proposed plan is re-asked here with its own cga) -- every one a typed
    decline, the twin of the adapter's ``check_support`` (rule 8b)."""
    from cudnn.sdpa.fwd.config_sm107 import sm107_softmax_wgs_pick
    from cudnn.sdpa.fwd.config_sm107 import BIAS_MODE_NONE, BIAS_MODE_STREAMED_MULTICAST, sm107_bias_mode_pick, sm107_bias_resident_s_kv_max
    from cudnn.sdpa.fwd.config_sm107 import sm107_pair_item_active, sm107_tile_n_pick

    what = "additive bias" if facts.has_bias else "per-key kv_mask"
    if facts.thd or facts.has_paged_kv or facts.has_score_max or facts.has_score_sum_exp or facts.has_epilogue_gate:
        return f"the {what} is served on dense, unpaged plans without the score side outputs or the epilogue gate (no THD)"
    if knobs is not None and ((knobs.split_kv or 1) > 1 or knobs.pack_gqa):
        return f"the {what} is served on unsplit, non-PackGQA plans only"
    layout_why = _resident_arm_layout_decline(facts)
    if layout_why is not None:
        return layout_why
    selected = _selected_d_shape(capabilities, facts, knobs)
    shapes = capabilities.bias_d_shapes if capabilities.bias_d_shapes is not None else capabilities.d_shapes
    if selected not in shapes:
        wired = ", ".join(f"d{sq}" if sq == sv else f"d{sq}x{sv}" for sq, sv in sorted(shapes))
        return f"the {what} is wired on the {wired} kernel flavors only; head dims ({facts.d_qk}, {facts.d_v}) select {selected}"
    if facts.has_bias:
        dims, st = facts.bias_dim, facts.bias_stride
        elem = 4 if facts.bias_t is not None and facts.bias_t.get_data_type() == cudnn.data_type.FLOAT else 2
        if len(st) == 4 and st[3] != 1:
            return f"the bias must have its key dim contiguous (stride 1); got strides {st}"
        if len(st) == 4 and any(n > 1 and (s * elem) % 16 for n, s in zip(dims[:3], st[:3])):
            return (
                f"every live bias stride must be a 16-byte multiple for TMA (S_kv % {16 // elem} == 0 for a compact {elem}-byte bias); "
                f"got dims {dims} strides {st}"
            )
    if facts.has_kv_mask:
        if facts.kv_mask_dtype not in capabilities.kv_mask_dtypes:
            return f"kv_mask dtype {facts.kv_mask_dtype} not in {sorted(str(d) for d in capabilities.kv_mask_dtypes)}"
        if len(facts.kv_mask_stride) == 4 and facts.kv_mask_stride[3] != 1:
            return f"kv_mask must have its key dim contiguous (stride 1); got strides {facts.kv_mask_stride}"
        if facts.kv_mask_dtype != cudnn.data_type.BOOLEAN:
            # The ADDITIVE vector: the io dtype's 16-bit pairs (never the other half dtype) or fp32, read as warp-uniform
            # 16-byte granules -- a whole-granule extent (S_kv % 8 == 0; the tail granule is clamped in-kernel) and a 16-byte
            # batch stride (config_sm107.KV_MASK_ADDITIVE_GRANULE_ELEMS; the adapter's check_support and the binder read the same rule).
            if facts.kv_mask_dtype != cudnn.data_type.FLOAT and facts.kv_mask_dtype != facts.dtype:
                return f"an additive 16-bit kv_mask must be the Q/K/V dtype ({facts.dtype}) or fp32; got {facts.kv_mask_dtype}"
            if facts.s_kv % KV_MASK_ADDITIVE_GRANULE_ELEMS:
                return f"an additive kv_mask vector needs S_kv % {KV_MASK_ADDITIVE_GRANULE_ELEMS} == 0 (16-byte granule loads); got S_kv={facts.s_kv}"
            elem = ga._ELEM_BYTES.get(facts.kv_mask_dtype, 2)
            if len(facts.kv_mask_stride) == 4 and len(facts.kv_mask_dim) == 4 and facts.kv_mask_dim[0] > 1 and (facts.kv_mask_stride[0] * elem) % 16:
                return f"an additive kv_mask vector's batch stride must be a 16-byte multiple; got strides {facts.kv_mask_stride}"
            if facts.has_bias and facts.kv_mask_dtype == cudnn.data_type.FLOAT and capabilities.sm_lo == 100:
                # The fp32 vector WITH a bias spills on the 128-wide rendering on this line too (STL / LDL 53 / 64): served at the 64-wide KV
                # tile only (config_sm100.sm100_tile_n_pick lands a knob-less plan there; an EXPLICIT 128 is a typed decline, never degraded).
                _tile_n = knobs.tile_n if knobs is not None and knobs.tile_n is not None else SM100_FP32_VECTOR_WITH_BIAS_TILE_N
                if _tile_n != SM100_FP32_VECTOR_WITH_BIAS_TILE_N:
                    return (
                        f"an fp32 additive kv_mask together with a bias is served at TILE_N {SM100_FP32_VECTOR_WITH_BIAS_TILE_N} (the heuristics' pick; the "
                        f"TILE_N knob) or as a vector in the Q/K/V dtype ({facts.dtype}; cast the fp32 mask on the host): the 128-wide rendering spills on "
                        f"the softmax role; got TILE_N {_tile_n}"
                    )
            if facts.has_bias and facts.kv_mask_dtype == cudnn.data_type.FLOAT:
                # The fp32 vector WITH a bias is served at TILE_N 64 only (config_sm107.SM107_FP32_VECTOR_WITH_BIAS_TILE_N: the 128-wide
                # rendering spills on the softmax role -- the measured counts sit on the constant).  The heuristics propose 64 for this
                # form (heuristics._resident_arm_tile_n) and the adapter defaults to it, so a knob-less plan and a record without the knob
                # run the served width; an EXPLICIT 128 is a typed decline, never a degraded plan.  The adapter's check_support is the
                # twin (rule 8b); the rendering pins of test_sdpa_bias_tile_n_additive_sm107.py carry the counts.
                _tile_n = knobs.tile_n if knobs is not None and knobs.tile_n is not None else SM107_FP32_VECTOR_WITH_BIAS_TILE_N
                if _tile_n != SM107_FP32_VECTOR_WITH_BIAS_TILE_N:
                    return (
                        f"an fp32 additive kv_mask together with a bias is served at TILE_N {SM107_FP32_VECTOR_WITH_BIAS_TILE_N} (the heuristics' pick; "
                        f"the TILE_N knob) or as a vector in the Q/K/V dtype ({facts.dtype}; cast the fp32 mask on the host): the 128-wide rendering "
                        f"spills on the softmax role; got TILE_N {_tile_n}"
                    )
    if capabilities.sm_lo == 100:
        # The SM100 line (cc 10.0 / 10.3): the one-batch-entry item with the resident block or the streamed ring, at TILE_N 128 or 64.
        # The (n, n+1) pair item is not on the SM100 file, so a graph no form holds at ANY width of the flavor's domain is a typed
        # decline here (the adapter's check_support is the twin, rule 8b), through the budget arithmetic the heuristics' width pick
        # reads too (rule 8b').
        _tile_ns = effective_tile_ns(capabilities, facts, knobs)
        if knobs is not None and knobs.tile_n is not None and knobs.tile_n not in _tile_ns:
            return f"the {what} is served at TILE_N {sorted(_tile_ns)} on this arch line; got TILE_N {knobs.tile_n}"
        if not facts.has_bias:
            # The kv_mask ALONE stages nothing in SMEM: no block, no S_kv budget (the same statement as the Rubin branch below).
            return None
        if selected in SM100_GMEM_BIAS_D_SHAPES:
            # The bias read per lane from GMEM: no block, no S_kv budget; whole 16-byte granules per row (the tail granule is clamped).
            if facts.s_kv % KV_MASK_ADDITIVE_GRANULE_ELEMS:
                return f"a bias read from global memory needs S_kv % {KV_MASK_ADDITIVE_GRANULE_ELEMS} == 0 (16-byte granule loads); got S_kv={facts.s_kv}"
            return None
        if knobs is not None and knobs.cga is not None:
            widths = (knobs.cga,)
        else:
            widths = tuple(sorted(effective_cgas(capabilities, facts, knobs.split_kv if knobs is not None else None))) or (1,)
        # the budget pick per width: the resident block where it holds S_kv, else the streamed ring where >= 2 stages fit (the
        # multicast form needs the pair item, not on the SM100 file yet); no form at any width = the typed decline
        # the plan's KV tile width: the knob when the record carries one, else the SM100 pick (the row's, the heuristics' and the adapter's one arithmetic)
        _tile_n = (
            knobs.tile_n
            if knobs is not None and knobs.tile_n is not None
            else sm100_tile_n_pick(
                selected[0],
                facts.s_kv,
                has_bias=facts.has_bias,
                has_kv_mask=facts.has_kv_mask,
                kv_mask_fp32=facts.kv_mask_dtype == cudnn.data_type.FLOAT,
                padded=facts.padded,
                domain=_tile_ns,
            )
        )
        forms = {cga: sm100_bias_mode_pick(selected[0], cga, facts.s_kv, tile_n=int(_tile_n)) for cga in widths}
        if not any(f in (BIAS_MODE_RESIDENT, BIAS_MODE_STREAMED) for f in forms.values()):
            held = ", ".join(f"cga {cga}: resident S_kv <= {sm100_bias_resident_s_kv_max(selected[0], cga, tile_n=int(_tile_n))}" for cga in widths)
            return (
                f"no bias form fits at head-dim tile {selected[0]} on this arch line for S_kv {facts.s_kv} ({held}; no 2-stage streamed ring of "
                f"its tiles fits beside the operands); the pair item is not on the SM100 file yet"
            )
        return None
    if capabilities.sm_lo != 107 or not facts.has_bias:
        # The kv_mask ALONE stages nothing in SMEM (4 byte loads + 4 warp ballots per kv tile, folded into the bit-word mask):
        # no resident block, hence no S_kv budget -- any S_kv is served and the flavor's own width rule applies (validated on
        # cc 10.7 across the ring wrap, n_kv = 4 / 5 / 8).  Only a graph WITH a bias carries the block's budget below.
        return None
    if knobs is not None and knobs.cga is not None:
        widths = (knobs.cga,)  # the plan's width: the block it gets
    else:
        # Knob-less (the heuristics' row-level probe, a record without the knob): the row serves the graph when ANY width
        # of the flavor's domain holds the block; the plan-level call above re-asks with the proposed cga.
        domain = effective_cgas(capabilities, facts, knobs.split_kv if knobs is not None else None)
        widths = tuple(sorted(domain)) or (1,)
    # The block of the FORM the plan would run (config_sm107.sm107_bias_pair_form): a batch-broadcast bias on >= 2 flattened
    # rows at cga1 runs the (n, n+1) pair item whose 128-row block holds twice the kv columns (768 / 384 at d32 / d64); a
    # per-batch bias, a single row or a cga2 plan keeps the one-batch-entry item's 256-row block (384 / 128 / 256).  Above the
    # resident budget the STREAMED ring serves the graph wherever a 2- / 3-stage ring of the form's tiles fits beside the
    # operands (config_sm107.sm107_bias_mode_pick, one arithmetic with the heuristics' width pick and the adapter): every width
    # of the small tiles except the one-batch-entry item at the 64-wide tile's cga1 (two 64 KiB stages exceed its spare -- the
    # heuristics take cga2 there); a width where NEITHER form fits is the typed decline below.
    _bias_b = facts.bias_dim[0] if len(facts.bias_dim) == 4 else 1
    # the item form at the plan's KV tile width (the knob when the record carries one, else the heuristics' pick -- the one-batch-entry
    # guard of config_sm107.sm107_n_chunk_pick holds at 128 only; config_sm107.sm107_tile_n_pick is the heuristics' and the adapter's pick)
    _tile_n = (
        knobs.tile_n
        if knobs is not None and knobs.tile_n is not None
        else sm107_tile_n_pick(
            selected[0],
            facts.s_kv,
            has_bias=facts.has_bias,
            has_kv_mask=facts.has_kv_mask,
            padded=facts.padded,
            domain=effective_tile_ns(capabilities, facts, knobs),
        )
    )
    if capabilities.implementation in _sm107_small_half.IMPLEMENTATIONS:
        # A named record fixes its work item independently of the default
        # crossover. Validate the same budget the constructor will receive.
        _pair = {cga: capabilities.implementation == _sm107_small_half.BATCH_PAIR and cga == 1 for cga in widths}
    else:
        _pair = {
            cga: sm107_pair_item_active(
                _bias_b, facts.b, facts.h_q, facts.s_q, facts.device_sm_count or 0, cga, s_kv=facts.s_kv, d_flavor=selected[0], tile_n=int(_tile_n)
            )
            for cga in widths
        }
    # the softmax warp-group count the plan would run at each width (3 on the bias + kv_mask pair form at TILE_N 64 above the measured S_kv;
    # config_sm107.sm107_softmax_wgs_pick -- the adapter's pick, rule 8b'): its third Q / O slab shrinks the resident bias budget
    _wgs = {
        cga: (
            2
            if capabilities.implementation == _sm107_small_half.MULTI_Q
            else sm107_softmax_wgs_pick(
                d_flavor=selected[0],
                s_kv=facts.s_kv,
                tile_n=int(_tile_n),
                pair=_pair[cga],
                has_bias=facts.has_bias,
                has_kv_mask=facts.has_kv_mask,
                padded=_sm107_small_half.kv_padded(facts) if capabilities.implementation in _sm107_small_half.IMPLEMENTATIONS else facts.padded,
                cga=cga,
                b_flat=facts.b,
            )
        )
        for cga in widths
    }
    # the pair ring's cluster-multicast default needs global lengths and the NATURAL scheduler (the pick's two facts; a knob-less graph
    # derives NATURAL on this device) -- with either fact absent the pick is the cga1 ring, exactly the adapter's arithmetic.  GLOBAL
    # lengths = what the adapter will SEE: a dense S_kv tail (S_kv % skv_tile != 0, no mask covering it) is served through the kernel's
    # padded path with SYNTHESIZED per-batch lengths (_synth_kv_padding -- the lowering passes seq_kv_lens_present=True to the adapter,
    # whose _resident_arm_bias_mode then picks the cga1 ring), so the row reads the lowering's predicate too (rule 8b: one form per plan).
    _natural = knobs is None or knobs.sched_policy is None or knobs.sched_policy == SCHED_NATURAL
    _global_lengths = not (facts.padded or facts.seq_q_trim or _synth_kv_padding(capabilities, facts))
    modes = {
        cga: sm107_bias_mode_pick(selected[0], cga, facts.s_kv, pair=_pair[cga], tiles_q=_wgs[cga], global_lengths=_global_lengths, natural=_natural)
        for cga in widths
    }
    if any(mode == BIAS_MODE_STREAMED_MULTICAST for mode in modes.values()):
        # The multicast bias ring (bias_mode 3: the pair ring's measured default at D 32, or the test seam's / the adapter's request):
        # ONE kv-tile sequence streamed to both CTAs of a cluster, so the two chunks' step bounds must be the same function of (q tile,
        # S_q, S_kv) -- per-batch lengths break that lockstep (the synthesized ones of a dense S_kv tail included: the adapter declines
        # them typed, so the row does too); the chunk pairing rides the NATURAL payload (the config validator pins both).
        if not _global_lengths:
            return (
                "the multicast bias ring (bias_mode 3) streams one kv-tile sequence to both CTAs of a cluster; per-batch lengths "
                f"({'synthesized for the dense S_kv tail ' + str(facts.s_kv) if not (facts.padded or facts.seq_q_trim) else 'real'}) are served by the cga1 ring only"
            )
        if knobs is not None and knobs.sched_policy is not None and knobs.sched_policy != SCHED_NATURAL:
            return f"the multicast bias ring (bias_mode 3) pairs chunks through the NATURAL scheduler's payload; got sched_policy={knobs.sched_policy}"
    if all(mode == BIAS_MODE_NONE for mode in modes.values()):
        budgets = {cga: sm107_bias_resident_s_kv_max(selected[0], cga, pair=_pair[cga], tiles_q=_wgs[cga]) for cga in widths}
        held = " / ".join(f"cga {cga}: S_kv <= {s_kv_max}" for cga, s_kv_max in budgets.items())
        return (
            f"no bias form fits at head-dim tile {selected[0]} for S_kv={facts.s_kv}: the resident bias block holds {held} (the SMEM left beside the Q/O "
            f"slabs and the K/V ring; {'the (n, n+1) pair item' if any(_pair.values()) else 'the one-batch-entry item'}) and no 2-stage streamed "
            f"ring of its tiles fits beside the operands at {'these widths' if len(widths) > 1 else 'this width'}"
        )
    return None


def sm90_wide_head_mismatch(facts: "ga.SdpaGraphFacts") -> Optional[str]:
    """Why the SM90 row declines a graph past D 512 (exact MLA decode only, config_sm90.head_dims_mismatch), or None."""
    from cudnn.sdpa.fwd.config_sm90 import head_dims_mismatch

    return head_dims_mismatch(
        facts.d_qk,
        facts.d_v,
        h_kv=facts.h_kv,
        s_q=facts.s_q,
        thd=facts.thd,
        sink=facts.has_sink,
        bias=facts.has_bias,
        causal=facts.causal,
        bottom_right=facts.bottom_right,
        windowed=facts.window_left is not None or facts.right_band_widening,
    )


def _carveout_cga_domain(capabilities: Capabilities, facts: "ga.SdpaGraphFacts", knobs: Optional[SdpaFwdKnobs]) -> frozenset[int]:
    """Admissible unsplit physical cluster widths under a graph ``sm_count`` carve-out."""
    if knobs is not None and knobs.cga is not None:
        return frozenset({int(knobs.cga)})
    domain = effective_cgas(capabilities, facts, split_kv=1, cga=None)
    if capabilities.sm_lo == 100 and facts.thd and 1 in domain and 2 in domain:
        shape = _selected_d_shape(capabilities, facts, SdpaFwdKnobs(split_kv=1))
        if shape == (128, 128) and not capabilities.batch_invariant:
            paged_cga1 = supports_paged_prefill_cga1(
                (facts.d_qk, facts.d_v),
                device_cc=facts.device_cc,
                fp8=facts.is_fp8 or facts.is_mxfp8,
                thd=facts.thd,
                paged=facts.has_paged_kv,
                split_kv=1,
                max_q=facts.s_q,
            )
            nonpaged_cga1 = sm100_nonpaged_d128_thd_single_cta_leg(capabilities, facts, cga=1, split_kv=1)
            if not (paged_cga1 or nonpaged_cga1):
                domain = domain - {1}
        elif shape == (192, 128) and capabilities.implementation == _d192_half_multi_q.NAME and not facts.has_paged_kv:
            domain = domain - {1}
    return domain or frozenset({1})


def mismatch(capabilities: Capabilities, facts: "ga.SdpaGraphFacts", knobs: Optional[SdpaFwdKnobs] = None) -> Optional[str]:
    """First reason this engine is not a candidate for these facts and tuning
    knobs, or ``None`` when lowering should perform the final feasibility check.

    Returns a human-readable reason string rather than a bool on purpose:
    with many engine rows, "why was my engine not eligible" is the first
    debugging question, and the strict-select error surfaces this string.
    Knob requests outside the engine's candidate domain are rejected here;
    architecture-specific resource checks remain in the adapter and must never
    silently degrade a requested value.
    """
    if facts.invalid:
        return facts.invalid
    if facts.mixed_qkv_ragged:
        return "nonpaged FROST SDPA requires Q, K, and V to be all dense or all ragged"
    if facts.is_backward:
        return "this engine serves sdpa() forward graphs only"
    if capabilities.sm_hi < 90 and _device_admitted(capabilities, facts):
        fp8 = "FP8 Q/K/V" if facts.is_fp8 else "MXFP8 Q/K/V" if facts.is_mxfp8 else "FP8 K/V" if facts.kv_dtype in _FP8_DTYPES else None
        if fp8 is not None and not _mixed_fp8_kv(capabilities, facts):
            # Ahead of the per-row envelope checks, so every SM8x row gives the same answer.
            cc = facts.device_cc
            return (
                f"SM{cc[0]}{cc[1]} has no FP8 attention path for this graph: the SM80 engines serve FP16/BF16 Q, K and V, and "
                f"FP8 K/V under FP16/BF16 Q at head dims {sorted(_SM80_FP8_KV_D_SHAPES)}; this graph has {fp8}"
            )
    if knobs is not None and not isinstance(knobs, SdpaFwdKnobs):
        return f"knob request is a {type(knobs).__name__}, not SdpaFwdKnobs — wrong operation's vocabulary"
    if facts.sm_carveout is not None and capabilities.sm_carveout_mode:
        budget, device_sms = facts.sm_carveout
        if capabilities.sm_carveout_mode == "persistent_thd" and not facts.thd:
            return f"sm_count={budget} reserves SMs on a {device_sms}-SM device; this engine is persistent under THD only"
        if knobs is not None and ((knobs.split_kv or 1) > 1 or bool(knobs.kv_chunk_split)):
            return f"sm_count={budget} reserves SMs on a {device_sms}-SM device; split-KV combine is non-persistent"
        req_cga = min(_carveout_cga_domain(capabilities, facts, knobs))
        if req_cga > budget:
            return f"sm_count={budget} reserves SMs on a {device_sms}-SM device, below this plan's {req_cga}-CTA cluster width"
    if knobs is not None and knobs.split_kv_runtime and not _device_split_admits(capabilities, facts, knobs):
        return (
            "SPLIT_KV_RUNTIME=1 (the split count chosen on the device) is served by the SM100/SM103 half single-Q D128 THD split, "
            "with SPLIT_KV > 1 marking the split path"
        )
    if (
        knobs is not None
        and (knobs.split_kv or 1) > 1
        and not knobs.split_kv_runtime
        and unbounded_override_split(facts)
        and device_split_domain(capabilities, facts)
    ):
        return (
            "a THD split under shape overrides without max_total_seq_len_q reserves a fixed partial budget, "
            "so it runs the device-chosen count (SPLIT_KV_RUNTIME=1)"
        )
    if (
        knobs is not None
        and (knobs.split_kv or 1) > 1
        and knobs.split_kv_runtime
        and unbounded_override_split(facts)
        and device_split_domain(capabilities, facts)
    ):
        from .heuristics import unsplit_sibling

        try:
            unsplit_sibling(facts)
        except ValueError:
            return "an unbounded-override THD split runs launches too large for two partials on an unsplit plan, and no unsplit plan serves this graph"
    if knobs is not None and knobs.kv_chunk_split and not capabilities.batch_invariant:
        return "KV_CHUNK_SPLIT (an absolute KV chunk split) is a placement of the batch-invariant rows; this engine has no such form"
    if knobs is not None and knobs.kv_chunk_split and knobs.split_kv is None:
        # The launch checks below must see the split count lower() launches: the graph's absolute chunk count.
        for owner in (
            _sm90_bi_owner,
            _sm100_bi_owner,
            _sm100_bi_quad_owner,
            _sm100_bi_swap_owner,
            _sm100_bi_lookahead_owner,
            _sm107_bi_owner,
            _sm107_bi_quad_owner,
            _sm107_bi_swap_owner,
        ):
            if capabilities.implementation == owner.NAME and owner.split_domain(facts):
                knobs = replace(knobs, split_kv=owner.chunk_count(facts))
    if knobs is not None and knobs.cluster_reduce and True not in capabilities.cluster_reduces:
        return "CLUSTER_K_REDUCE=1 (the split-KV partials reduced inside the launch) is a form of the SM100 split decode tiles (D256 swap-AB, D128 single-Q); this engine has no such form"
    delegated = (facts.d_qk, facts.d_v)
    if capabilities.delegated_envelope and (facts.device_cc, delegated) not in capabilities.delegated_exact:
        delegated = _selected_d_shape(capabilities, facts, knobs) or delegated
    if (facts.device_cc, delegated) in capabilities.delegated_exact:
        precision = "MXFP8" if capabilities.is_mxfp8 else "FP8" if capabilities.is_fp8 else "half"
        major, minor = facts.device_cc
        if delegated == (facts.d_qk, facts.d_v):
            return f"exact sm{major}{minor} {precision} D{facts.d_qk}/V{facts.d_v} is owned by the explicit implementation engines"
        return f"sm{major}{minor} {precision} D{facts.d_qk}/V{facts.d_v} (padded to D{delegated[0]}/V{delegated[1]}) is owned by the explicit implementation engines"
    if capabilities.implementation in _sm107_small_half.IMPLEMENTATIONS:
        if not _sm107_small_half.in_domain(facts):
            return "requires SM107 and supported half small-head graph declarations"
        shape = _selected_d_shape(capabilities, facts, knobs)
        if shape is None:
            return "no native small-half width envelope serves this declaration"
        reason = _sm107_small_half.mismatch(capabilities.implementation, replace(facts, d_qk=shape[0], d_v=shape[1]), knobs)
        if reason is not None:
            return reason
    if capabilities.implementation in _sm107_mid_half.IMPLEMENTATIONS:
        reason = _sm107_mid_half.mismatch(capabilities.implementation, facts, knobs)
        if reason is not None:
            return reason
    if capabilities.implementation in _sm107_shared_half.IMPLEMENTATIONS:
        reason = _sm107_shared_half.mismatch(capabilities.implementation, facts, knobs)
        if reason is not None:
            return reason
    if capabilities.implementation in _SMALL_FP8_CONTRACTS:
        reason = _SMALL_FP8_CONTRACTS[capabilities.implementation].mismatch(facts, knobs)
        if reason is not None:
            return reason
    if capabilities.implementation in _HALF_CONTRACTS:
        reason = _HALF_CONTRACTS[capabilities.implementation].mismatch(facts, knobs)
        if reason is not None:
            return reason
    if capabilities.implementation in _D256_IMPLEMENTATIONS:
        reason = _d256_implementation_mismatch(capabilities.implementation, facts, knobs)
        if reason is not None:
            return reason
    if capabilities.implementation in _sm107_wide_half.IMPLEMENTATIONS:
        reason = _sm107_wide_half.mismatch(capabilities.implementation, facts, knobs)
        if reason is not None:
            return reason
        # The legacy shared checks name the MMA pair and logical 128-row recipe.
        # Physical cluster and actual CTA tile were validated by the owner above.
        legacy_caps = replace(capabilities, implementation="", tile_ms=frozenset({128}), tile_ms_by_d_shape=(), cgas=frozenset({2}))
        legacy_knobs = replace(knobs, tile_m=128, cga=2) if knobs is not None else None
        return mismatch(legacy_caps, facts, legacy_knobs)
    if capabilities.implementation in _D512_IMPLEMENTATIONS:
        reason = _d512_implementation_mismatch(capabilities.implementation, facts, knobs)
        if reason is not None:
            return reason
    if capabilities.implementation == _D192_FP8_MULTI_Q:
        reason = _d192_fp8_implementation_mismatch(facts, knobs)
        if reason is not None:
            return reason
    for owner in (_d128_mxfp8_owner, _d192_mxfp8_owner):
        if capabilities.implementation == owner.NAME:
            reason = owner.mismatch(facts, knobs)
            if reason is not None:
                return reason
    if capabilities.implementation == _D256_MXFP8_SINGLE_Q:
        reason = _d256_mxfp8_implementation_mismatch(facts, knobs)
        if reason is not None:
            return reason
    if capabilities.implementation == _D256_FP8_SINGLE_Q:
        reason = _d256_fp8_implementation_mismatch(facts, knobs)
        if reason is not None:
            return reason
    if capabilities.implementation == _D512_FP8_ROLE_SPLIT:
        reason = _d512_fp8_implementation_mismatch(facts, knobs)
        if reason is not None:
            return reason
    for owner in (_sm107_d192_fp8_owner, _sm107_d256_fp8_owner, _sm107_small_fp8_owner, _sm107_swap_fp8_owner):
        if capabilities.implementation == owner.NAME:
            reason = owner.mismatch(facts, knobs)
            if reason is not None:
                return reason
    if capabilities.implementation == _sm107_d512_fp8_owner.NAME:
        reason = _sm107_d512_fp8_owner.mismatch(facts, knobs)
        if reason is not None:
            return reason
    if capabilities.implementation in _d512_mxfp8.IMPLEMENTATIONS:
        reason = _d512_mxfp8.mismatch(capabilities.implementation, facts, knobs)
        if reason is not None:
            return reason
    if capabilities.implementation in _sm107_mxfp8.IMPLEMENTATIONS:
        reason = _sm107_mxfp8.mismatch(capabilities.implementation, facts, knobs)
        if reason is not None:
            return reason
    if capabilities.implementation == _SM120_D512_PAIRED:
        reason = _sm120_d512_paired_mismatch(facts, knobs)
        if reason is not None:
            return reason
    if capabilities.implementation == _SM120_D512_FP8_PAIRED:
        reason = _sm120_d512_fp8_paired_mismatch(facts, knobs)
        if reason is not None:
            return reason
    if capabilities.implementation == _SM120_D512_MXFP8_PAIRED:
        reason = _sm120_d512_mxfp8_paired_mismatch(facts, knobs)
        if reason is not None:
            return reason
    if capabilities.implementation in _SM80_HALF_IMPLEMENTATIONS:
        reason = _sm80_half_mismatch(capabilities.implementation, facts, knobs)
        if reason is not None:
            return reason
    if capabilities.implementation in _SM120_HALF_EXACT_IMPLEMENTATIONS:
        reason = _sm120_half_exact_mismatch(capabilities.implementation, facts, knobs)
        if reason is not None:
            return reason
        if isinstance(knobs, SdpaFwdKnobs) and knobs.tile_m is None:
            # A partial record runs the owner's fixed Q tile, not the legacy row's default.
            knobs = replace(knobs, tile_m=_sm120_half_exact_explicit_geometry(capabilities.implementation, knobs).query_tile)
    if capabilities.implementation == _sm120_bi_owner.NAME:
        # Supplied knobs are judged before omitted ones are filled: a value the class does not run is declined, never
        # rewritten. Then the general body's own admission.
        reason = _sm120_bi_owner.knob_mismatch(facts, knobs) or _sm120_half_exact_mismatch(_SM120_F16_GENERAL, facts, knobs)
        if reason is not None:
            return reason
        if isinstance(knobs, SdpaFwdKnobs):
            knobs = replace(
                knobs,
                tile_m=knobs.tile_m or _sm120_bi_owner.QUERY_TILES[-1],
                tile_n=knobs.tile_n or _sm120_bi_owner.TILE_KEYS,
                split_kv=knobs.split_kv or 1,
            )
    if capabilities.implementation in _SM120_QUANT_GENERAL_IMPLEMENTATIONS:
        reason = _sm120_quant_general_mismatch(capabilities.implementation, facts, knobs)
        if reason is not None:
            return reason
    if capabilities.sm_lo == 90 and not capabilities.implementation and _sm90_d64_owner.in_domain(facts) and not facts.has_sink:
        # Nonpaged D64 without a sink keeps the one-WG body, which neither packs nor splits; with a sink only the three-WG body serves it.
        why = _sm90_d64_owner.declaration_mismatch(facts)
        if why is not None:
            return why
        if isinstance(knobs, SdpaFwdKnobs) and (knobs.pack_gqa or (knobs.split_kv or 1) > 1):
            return "SM90 nonpaged D64 without a sink runs the one-WG body: PACK_GQA and SPLIT_KV are not available"
    if capabilities.sm_lo == 90 and facts.d_qk > 512:
        reason = sm90_wide_head_mismatch(facts)
        if reason is not None:
            return reason
    if (
        capabilities.sm_lo == 90
        and isinstance(knobs, SdpaFwdKnobs)
        # The FP8 row's owner checks its own tiles (contract_fp8.mismatch).
        and capabilities.implementation not in (_sm90_d128_fp8_owner.NAME, _sm90_decode_fp8_owner.NAME)
        and (
            (128 in (knobs.tile_m, knobs.tile_n) and 128 in effective_tile_ms(capabilities, facts, knobs))
            or (knobs.tile_n == 96 and 96 in effective_tile_ns(capabilities, facts, knobs))
        )
    ):
        why = _sm90_d128_tile_mismatch(facts, knobs)
        if why is not None:
            return why
    if facts.softmax_precision is not None and facts.softmax_precision not in capabilities.softmax_precisions:
        # The op attribute sdpa(softmax_precision=HALF): numerics-changing, so
        # honored only by a row whose lowering carries that arm — never degraded.
        return f"requested softmax_precision={facts.softmax_precision} is outside this engine's domain {sorted(capabilities.softmax_precisions, key=int)}"
    if facts.attn_scale_prefolded:
        # The op attribute sdpa(attn_scale_prefolded=True): Q already carries
        # attn_scale * log2(e) and the kernel must trace no per-score scale --
        # served only by a row whose SELECTED flavor carries that arm, never
        # degraded to the scaled chain (that would scale twice).
        if capabilities.attn_scale_prefolded_d_shapes is None:
            return "attn_scale_prefolded (Q pre-multiplied by attn_scale * log2 e) is not wired in this engine's kernels"
        if facts.has_paged_kv:
            return "attn_scale_prefolded is not wired in the paged-KV kernel bodies"
        if _selected_d_shape(capabilities, facts) not in capabilities.attn_scale_prefolded_d_shapes:
            return (
                f"attn_scale_prefolded is wired only in the {sorted(capabilities.attn_scale_prefolded_d_shapes)} kernel flavors; "
                f"graph has D_QK={facts.d_qk}/D_V={facts.d_v}"
            )
    if facts.causal_exclude_own_block:
        # The op attribute sdpa_mxfp8(causal_exclude_own_block=B): numerics-changing (the
        # query's own block is dropped from the softmax), so only a row whose selected
        # flavor carries the bound serves it -- never degraded to plain causal.
        if capabilities.causal_exclude_own_block_d_shapes is None:
            return "causal_exclude_own_block (keys j < B * floor(i / B)) is not wired in this engine's kernels"
        if facts.causal_exclude_own_block not in CAUSAL_EXCLUDE_OWN_BLOCK_SIZES:
            return f"causal_exclude_own_block={facts.causal_exclude_own_block} is outside the wired block sizes {sorted(CAUSAL_EXCLUDE_OWN_BLOCK_SIZES)}"
        if facts.thd or facts.has_paged_kv or facts.padded or facts.has_sink or facts.has_kv_mask:
            return "causal_exclude_own_block is wired on the dense unpadded prefill body only (no THD, paged KV, padding, sink or kv_mask)"
        if _synth_kv_padding(capabilities, facts):
            return "causal_exclude_own_block is not wired with the scalar KV-tail mask (S_kv not a KV-tile multiple and not covered by the causal band)"
        if _selected_d_shape(capabilities, facts) not in capabilities.causal_exclude_own_block_d_shapes:
            return (
                f"causal_exclude_own_block is wired only in the {sorted(capabilities.causal_exclude_own_block_d_shapes)} kernel flavors; "
                f"graph has D_QK={facts.d_qk}/D_V={facts.d_v}"
            )
    if knobs is not None:
        for value, domain, label in (
            (knobs.sched_policy, effective_sched_policies(capabilities, facts, knobs), "sched_policy"),
            (knobs.tile_m, effective_tile_ms(capabilities, facts, knobs), "tile_m"),
            (knobs.tile_n, effective_tile_ns(capabilities, facts, knobs), "tile_n"),
            (knobs.cga, effective_cgas(capabilities, facts, knobs.split_kv, knobs.cga), "cga"),
            (knobs.pack_gqa, capabilities.pack_gqas, "pack_gqa"),
            (knobs.warp_spec_cfg, capabilities.warp_spec_cfgs, "warp_spec_cfg"),
            (knobs.swap_ab, effective_swap_abs(capabilities, facts, knobs), "swap_ab"),
        ):
            if value is not None and value not in domain:
                return f"requested {label}={value} is outside this engine's domain {sorted(domain, key=int)}"
        if (
            capabilities.sm_lo == 107
            and not (facts.is_fp8 or facts.is_mxfp8)
            and facts.has_paged_kv
            and _selected_d_shape(capabilities, facts, knobs) == (192, 128)
            and not native_d192_multi_q_leg(capabilities, facts, knobs)
        ):
            return "native SM107 paged D192/V128 requires two CTAs and packed dense queries for splitting"
        if knobs.warp_spec_cfg == 1 and not supports_native_d128_single_q(
            (facts.d_qk, facts.d_v),
            device_cc=facts.device_cc,
            half_precision=facts.dtype in (cudnn.data_type.HALF, cudnn.data_type.BFLOAT16),
            thd=facts.thd,
            paged=facts.has_paged_kv,
            cga=knobs.cga,
            split_kv=knobs.split_kv or 1,
            pack_gqa=knobs.pack_gqa,
            tile_m=knobs.tile_m,
            tile_n=knobs.tile_n,
            has_bias=facts.bias_t is not None,
            has_kv_mask=facts.kv_mask_t is not None,
            has_gate=facts.epilogue_gate_t is not None,
            mixed_kv=not facts.uniform_dtype,
        ):
            return "WARP_SPEC_CFG=1 requires native half D128 THD, CTA1 M128 N128, unsplit/unpacked, without bias, KV mask or gate"
        grid_reason = launch_grid_mismatch(capabilities, facts, knobs)
        if grid_reason is not None:
            return grid_reason
        sm120_tile_reason = _sm120_tile_mismatch(capabilities, facts, knobs)
        if sm120_tile_reason is not None:
            return sm120_tile_reason
        # D128 half cga1 uses the decode tile for ragged Q=1 and the split
        # host, or two-slab prefill for admitted paged graphs and native Rubin
        # nonpaged exact D128. effective_cgas gates the unsplit prefill domain.
        # api_dsl.check_support mirrors these lines (keep them in lockstep).
        paged_prefill_cga1 = supports_paged_prefill_cga1(
            (facts.d_qk, facts.d_v),
            device_cc=facts.device_cc,
            fp8=facts.is_fp8 or facts.is_mxfp8,
            thd=facts.thd,
            paged=facts.has_paged_kv,
            split_kv=knobs.split_kv or 1,
            max_q=facts.s_q,
        )
        # The batch-invariant class runs every THD graph fused on its own single-Q leg (no ragged-Q split).
        ragged_decode = knobs.cga == 1 and facts.thd and not paged_prefill_cga1 and not capabilities.batch_invariant and _thd_decode_leg(capabilities, facts)
        packed_split = packed_thd_split(capabilities, facts, knobs)
        ragged_pack = knobs.pack_gqa and supports_nonpaged_d128_thd_pack_gqa(
            (facts.d_qk, facts.d_v),
            device_cc=facts.device_cc,
            fp8=facts.is_fp8 or facts.is_mxfp8,
            thd=facts.thd,
            paged=facts.has_paged_kv,
            cga=knobs.cga,
            split_kv=knobs.split_kv or 1,
        )
        # The d256 DECODE tile (sm107/d256_f16_swap_ab/kernel.py) packs the WHOLE group into its 16-row Q tile
        # over a dense or paged cache (HEADS_PER_TILE = QH_PER_KH) and writes the SM100 tile's fp32 split
        # partials for sm100/split_combine, so a decode-shaped half d256 graph packs and splits whatever
        # its cache form; every other Rubin half packing / d256 split rides the paged / packed-split
        # pipelines.  The four Rubin gates below read this ONE predicate (api_dsl.check_support mirrors
        # each exemption through _decode_q_tile_for, rule 8b); past the tile the d256 prefill kernel
        # serves the graph, and it wires neither PackGQA nor a dense split.  A GATED graph rides the
        # tile only when this set splits (the gate moves into the split combine), so the set's split
        # is part of the question.
        decode_tile = d256_decode_tile_selected(capabilities, facts, _decode_tile_pack_g(facts, knobs), _decode_tile_split_kv(knobs))
        if (
            capabilities.sm_lo == 107
            and capabilities.implementation != _sm107_bi_lookahead_owner.NAME  # the SM100 lookahead body packs D256
            and not (facts.is_fp8 or facts.is_mxfp8)
            and knobs.pack_gqa
            and not facts.has_paged_kv
            and not packed_split
            and not decode_tile
            and not rubin_dense_d128_shared_leg(capabilities, facts, knobs)
            and not ragged_pack
            and not _config_sm107.supports_native_d64_pack(
                _selected_d_shape(capabilities, facts, knobs),
                device_cc=facts.device_cc,
                fp8=facts.is_fp8 or facts.is_mxfp8,
                paged=facts.has_paged_kv,
                split_kv=knobs.split_kv or 1,
                cga=knobs.cga,
                thd=facts.thd,
            )
            and not native_d192_multi_q_leg(capabilities, facts, knobs)
            and not _config_sm107.supports_native_d512_dense_pack_split(
                _selected_d_shape(capabilities, facts, knobs),
                device_cc=facts.device_cc,
                fp8=facts.is_fp8 or facts.is_mxfp8,
                thd=facts.thd,
                paged=facts.has_paged_kv,
                cga=knobs.cga,
            )
        ):
            return "Rubin half PackGQA requires paged KV, the D128 packed split, an unsplit dense or ragged D128 GQA graph without the pre-folded scale, dense D192/D512, or the d256 decode tile (a decode-shaped graph: S_q x G packed rows within its routed envelope)"
        if (
            facts.attn_scale_prefolded
            and capabilities.sm_lo == 107
            and not (facts.is_fp8 or facts.is_mxfp8)
            and facts.thd
            and (packed_split or ragged_pack or (knobs.cga == 1 and _selected_d_shape(capabilities, facts) == (192, 128)))
        ):
            # Preserve the existing public packing / single-Q attribute domain.
            # Unsplit D128 packing now lowers to native SM107; this route migration
            # does not expand the pre-folded-scale combinations.
            return "attn_scale_prefolded is not admitted on the half THD packed split / D128 packing / D192 single-Q legs"
        if (
            packed_split
            and facts.device_cc in _THD_ORIGIN_CCS
            and not facts.has_paged_kv
            and (facts.d_qk, facts.d_v) == (128, 128)
            and not getattr(cudnn._pybind_module._SdpaThdBinder, "supports_nonpaged_d128_split_physical_origins", False)
        ):
            return "nonpaged D128 split physical origins require the matching native cuDNN Frontend extension"
        if (
            packed_split
            and facts.device_cc in (*_THD_ORIGIN_CCS, (10, 7))
            and not facts.has_paged_kv
            and (facts.d_qk, facts.d_v) == (192, 128)
            and not getattr(cudnn._pybind_module._SdpaThdBinder, "supports_nonpaged_d192_split_physical_origins", False)
        ):
            return "nonpaged D192 split physical origins require the matching native cuDNN Frontend extension"
        if (
            packed_split
            and not facts.has_paged_kv
            and (facts.d_qk, facts.d_v) == (256, 256)
            and not getattr(cudnn._pybind_module._SdpaThdBinder, "supports_nonpaged_d256_split_physical_origins", False)
        ):
            return "nonpaged D256 split physical origins require the matching native cuDNN Frontend extension"
        if packed_split and not getattr(
            cudnn._pybind_module._SdpaThdBinder,
            (
                ("supports_paged_d64_packed_split" if facts.has_paged_kv else "supports_nonpaged_d64_packed_split")
                if facts.d_v == 64
                else (
                    ("supports_paged_d256_packed_split" if facts.has_paged_kv else "supports_nonpaged_d256_packed_split")
                    if facts.d_v == 256
                    else (
                        "supports_paged_packed_split"
                        if facts.has_paged_kv
                        else ("supports_nonpaged_d128_packed_split" if facts.d_qk == 128 else "supports_nonpaged_packed_split")
                    )
                )
            ),
            False,
        ):
            return "packed split requires the matching native cuDNN Frontend extension"
        if (
            knobs.cga == 1
            and facts.thd
            and not (
                ragged_decode
                or packed_split
                or paged_prefill_cga1
                or sm100_nonpaged_d128_thd_single_cta_leg(capabilities, facts, cga=1, split_kv=knobs.split_kv or 1)
            )
            and capabilities.sm_lo == 100
            and not capabilities.batch_invariant
            and _selected_d_shape(capabilities, facts, knobs) == (128, 128)
        ):
            return (
                "cga=1 on the d128 flavor supports the decode tile for ragged Q over paged K/V with ragged Stats at S_q == 1, "
                "exact D128 with split_kv > 1, the SM100 paged prefill body at S_q > 1, or the SM100 nonpaged half prefill body with one "
                "query head per KV head under a plain mask; other THD graphs run the cga2 prefill tile"
            )
        if ragged_decode and (knobs.split_kv is None or knobs.split_kv < 2):
            # The ragged final rows exist only through the combine pass.
            return "the d128 decode tile's ragged-Q leg rides the split path (the combine places the ragged O / Stats rows); pin split_kv >= 2"
        if knobs.split_kv is not None and knobs.split_kv < 1:
            return f"requested split_kv={knobs.split_kv} is not a split count (1 = off)"
        if knobs.split_kv is not None and knobs.split_kv > 1:
            if not capabilities.split_kv_supported:
                return "split_kv > 1 is not wired in this engine's lowering"
            if capabilities.sm_lo == 120 and knobs.sched_policy not in (None, SCHED_NATURAL):
                return "SM120 split_kv > 1 requires SCHED_NATURAL: the split index uses the batch grid axis"
            if facts.has_epilogue_gate and not decode_tile:
                if facts.shape_overrides and d256_decode_tile_selected(
                    capabilities, replace(facts, shape_overrides=False), _decode_tile_pack_g(facts, knobs), knobs.split_kv
                ):
                    # The decode tile's split WOULD carry this gate, but its combine binds G to the plan's declared
                    # (B, H_q, S_q, D_v) (prepared.CombineGate) while an override-enabled graph may change either at
                    # execute: declined here by name, never a bind failure at launch.
                    return (
                        "split_kv > 1 with the fused epilogue gate rides the d256 decode tile's split combine only, whose gate binding is fixed to the "
                        "declared (B, H_q, S_q, D_v): a graph with execute-time shape overrides cannot use it (its unsplit plan keeps the fused-gate kernel)"
                    )
                # The combine pass writes the recombined O from un-gated partials;
                # the gate lives in the unsplit kernel's epilogue -- except on the
                # d256 decode tile, whose split carries the gate IN the combine
                # (sm100/split_combine gate=True; api_dsl._gate_in_combine).
                return "split_kv > 1 cannot ride the fused epilogue gate (the combine would write the un-gated O); only the d256 decode tile's split applies the gate in its combine"
            native_fp8_padded_split = supports_fp8_padded_split(
                _selected_d_shape(capabilities, facts, knobs),
                device_cc=facts.device_cc,
                pertensor=facts.is_fp8,
                thd=facts.thd,
                paged=facts.has_paged_kv,
            )
            # Facts x knobs: the split path is structurally dense-only (the
            # per-split LSE is the combine weight; the THD/sink/padded paths
            # do not produce per-split partials). Declined HERE so a split
            # request never reaches a kernel that cannot honor it.
            # Paged KV is padded by construction and its split composes with
            # the per-batch lengths (the decode lever when B*H_kv leaves the
            # machine underfilled), so it is exempt from the padded exclusion.
            if (
                (facts.thd and not (ragged_decode or packed_split or sm80_thd_split_domain(capabilities, facts)))
                # The SM100, SM107 and SM120 half flavors write sink-free partials and fold
                # the sink once in the combine. Qualified per-tensor FP8 plans
                # compile sink-free partials too; a gated split carries no sink, and
                # the packed THD split carries one only where thd_split_domain admits
                # it (supports_thd_split_sink).
                or (
                    facts.has_sink
                    and not packed_split
                    and (
                        (
                            (facts.is_fp8 or facts.is_mxfp8)
                            and not (
                                supports_quantized_split_sink(
                                    device_cc=facts.device_cc,
                                    pertensor=facts.is_fp8,
                                    thd=facts.thd,
                                    d_shape=(facts.d_qk, facts.d_v),
                                    paged=facts.has_paged_kv,
                                )
                                or (
                                    facts.is_mxfp8
                                    and supports_mxfp8_split_sink(
                                        device_cc=facts.device_cc,
                                        d_shape=(facts.d_qk, facts.d_v),
                                        thd=facts.thd,
                                        paged=facts.has_paged_kv,
                                    )
                                )
                            )
                        )
                        or facts.has_epilogue_gate
                        or capabilities.sm_lo not in (80, 90, 100, 107, 120)
                    )
                )
                or (
                    facts.padded
                    and capabilities.sm_lo not in (80, 90)
                    and not facts.has_paged_kv
                    and not packed_split
                    and not native_fp8_padded_split
                    and _selected_d_shape(capabilities, facts, knobs) != SM100_NATIVE_D576_SHAPE
                )
                or (
                    facts.seq_q_trim
                    and capabilities.sm_lo not in (80, 90)
                    and not (facts.padded and (native_fp8_padded_split or _selected_d_shape(capabilities, facts, knobs) == SM100_NATIVE_D576_SHAPE))
                )
                # A split sink over padded query lengths also needs the native dense binder that hands the combine the Q lengths (a padded
                # row must stay O := 0 / LSE := -inf): an older extension declines it here rather than at the spec build.
                or (
                    facts.has_sink
                    and capabilities.sm_lo != 80
                    and not packed_split
                    and not facts.thd
                    and facts.padded
                    and facts.seq_q_t is not None
                    and not getattr(cudnn._pybind_module._SdpaDenseBinder, "supports_combine_q_lens", False)
                )
            ):
                return "split_kv > 1 serves sink-free dense graphs (sinks also split on SM100/SM103/SM107 per-tensor FP8, SM120 exact D128 dense per-tensor FP8 and SM80/SM90/SM100/SM107/SM120 half), the decode tile's ragged-Q leg, or supported native packed splits"
            if (
                facts.has_sink
                and (facts.is_fp8 or facts.is_mxfp8)
                and not getattr(cudnn._pybind_module._SdpaDenseBinder, "supports_quantized_split_sink", False)
            ):
                return "FP8 split attention with a sink needs the native quantized sink-combine binder; rebuild the extension"
            if (
                _synth_kv_padding(capabilities, facts)
                and not native_fp8_padded_split
                and not supports_scalar_kv_tail_split(
                    (facts.d_qk, facts.d_v) if facts.is_fp8 or facts.is_mxfp8 else _selected_d_shape(capabilities, facts, knobs),
                    device_cc=facts.device_cc,
                    fp8=facts.is_fp8 or facts.is_mxfp8,
                    pertensor=facts.is_fp8,
                )
            ):
                return "split_kv > 1 cannot ride the KV-tail mask this S_kv needs"
            # No gate on the O dtype: the partials are never narrower than it,
            # and the combine performs the only cast down to it.
            # _selected_d_shape, not an envelope walk over the raw dims: the
            # set names the flavors whose KERNELS wire SplitHelpers, and the
            # lowering picks the smallest covering one. An envelope test says
            # (64, 64) "fits" (128, 128) and admits a split the d64 kernel
            # cannot serve, so the plan would clear eligibility and then die in
            # the lowering (contract rule 8b'). Mirrors the pack_gqa gate below.
            # ... plus the d256 decode tile's dense / paged split (fp32 partials into the split-major
            # workspace the shared combine reduces, packed or not). Native per-tensor FP8
            # D256 prefill and unpacked half D256 prefill also have dense FP32 partials.
            if (
                capabilities.sm_lo == 107
                and not facts.is_fp8
                and _selected_d_shape(capabilities, facts, knobs) == (256, 256)
                and not packed_split
                and not decode_tile
                and not _mixed_fp8_kv(capabilities, facts)
                and not _config_sm107.supports_native_d256_dense_split(
                    _selected_d_shape(capabilities, facts, knobs),
                    device_cc=facts.device_cc,
                    fp8=facts.is_fp8 or facts.is_mxfp8,
                    thd=facts.thd,
                    paged=facts.has_paged_kv,
                    pack_gqa=knobs.pack_gqa,
                )
            ):
                return "SM107 D256 split requires native dense unpacked prefill, half THD or the d256 decode tile"
            if (
                capabilities.sm_lo == 107
                and facts.is_mxfp8
                and (facts.dtype_o not in (cudnn.data_type.HALF, cudnn.data_type.BFLOAT16) or facts.has_paged_kv or facts.thd)
            ):
                return "SM107 MXFP8 split-KV serves dense graphs with half outputs only"
            # Select with the requested knobs: small half split plans use D64;
            # other restricted flavors retain their larger-envelope walk.
            if (
                capabilities.split_d_shapes is not None
                and _selected_d_shape(capabilities, facts, knobs) not in capabilities.split_d_shapes
                # SM90 paged THD D64 rides the D128 storage tile, whose split is wired.
                and not sm90_paged_thd_domain(capabilities, facts)
            ):
                return f"split_kv > 1 is wired only in the {sorted(capabilities.split_d_shapes)} kernel flavors; graph has D_QK={facts.d_qk}/D_V={facts.d_v}"
        if (
            knobs.pack_gqa
            and capabilities.sm_lo == 107
            and not (facts.is_fp8 or facts.is_mxfp8)
            and _selected_d_shape(capabilities, facts, knobs) == (192, 128)
            and not native_d192_multi_q_leg(capabilities, facts, knobs)
        ):
            return "SM107 half D192 PackGQA requires two CTAs and either dense queries or unsplit paged KV"
        if knobs.pack_gqa and capabilities.pack_gqa_d_shapes is not None:
            # _selected_d_shape, not the raw dims: the FP8 rows carry
            # d_pad_multiple=16, so an inexact graph (D=112) lowers onto the
            # smallest covering NATIVE flavor (d128) -- which is the kernel
            # whose PackGQA wiring the set is describing.
            if _selected_d_shape(capabilities, facts, knobs) not in capabilities.pack_gqa_d_shapes and not sm90_paged_thd_domain(capabilities, facts):
                return f"pack_gqa is wired only in the {sorted(capabilities.pack_gqa_d_shapes)} kernel flavors; graph has D_QK={facts.d_qk}/D_V={facts.d_v}"
            # On the Rubin half row the (256, 256) entry is the decode tile and the paged THD d256 prefill
            # (CGA2, unsplit): the dense d256 prefill kernel runs unpacked, so a packed dense d256 graph is
            # honorable exactly when its whole group rides the decode tile.  The heuristics' _pack_gqa_eligible
            # proposes under the same predicate -- a proposal
            # declined here would leave the engine offering NOTHING whenever its base leg splits.
            if (
                capabilities.sm_lo == 107
                and capabilities.implementation != _sm107_bi_lookahead_owner.NAME  # the SM100 lookahead body packs D256
                and not (facts.is_fp8 or facts.is_mxfp8)
                and _selected_d_shape(capabilities, facts) == (256, 256)
                and not decode_tile
                and not supports_paged_d256_pack_gqa(
                    (facts.d_qk, facts.d_v),
                    device_cc=facts.device_cc,
                    fp8=facts.is_fp8 or facts.is_mxfp8,
                    thd=facts.thd,
                    paged=facts.has_paged_kv,
                    cga=knobs.cga,
                    split_kv=knobs.split_kv or 1,
                )
                and not _config_sm107.supports_paged_thd_pack_gqa(
                    _selected_d_shape(capabilities, facts, knobs),
                    device_cc=facts.device_cc,
                    fp8=facts.is_fp8 or facts.is_mxfp8,
                    thd=facts.thd,
                    paged=facts.has_paged_kv,
                    split_kv=knobs.split_kv or 1,
                    cga=knobs.cga,
                )
            ):
                return "Rubin half PackGQA at D256 is wired on the decode tile (a decode-shaped dense graph: S_q x G packed rows within its routed envelope) and on the paged half THD prefill (CGA2, unsplit) only; the dense d256 prefill kernel runs unpacked"
        if knobs.pack_gqa:
            if (
                capabilities.sm_lo == 107
                and capabilities.implementation != _sm107_bi_lookahead_owner.NAME  # the SM100 lookahead body packs D256
                and not (capabilities.is_fp8 or capabilities.is_mxfp8)
                and _selected_d_shape(capabilities, facts) == (256, 256)
                and not supports_paged_d256_pack_gqa(
                    (facts.d_qk, facts.d_v),
                    device_cc=facts.device_cc,
                    fp8=facts.is_fp8 or facts.is_mxfp8,
                    thd=facts.thd,
                    paged=facts.has_paged_kv,
                    cga=knobs.cga,
                    split_kv=knobs.split_kv or 1,
                )
                and not decode_tile
                and not _config_sm107.supports_paged_thd_pack_gqa(
                    _selected_d_shape(capabilities, facts, knobs),
                    device_cc=facts.device_cc,
                    fp8=facts.is_fp8 or facts.is_mxfp8,
                    thd=facts.thd,
                    paged=facts.has_paged_kv,
                    split_kv=knobs.split_kv or 1,
                    cga=knobs.cga,
                )
            ):
                return "SM107 D256 PackGQA requires exact paged half THD with CGA2 and no split, or the d256 decode tile (a decode-shaped dense graph: S_q x G packed rows within its routed envelope)"
            if (
                facts.thd
                and not ragged_decode
                and not sm90_paged_thd_domain(capabilities, facts)
                and not (packed_split and (facts.d_qk, facts.d_v) == (64, 64))
                and not supports_paged_d256_pack_gqa(
                    (facts.d_qk, facts.d_v),
                    device_cc=facts.device_cc,
                    fp8=facts.is_fp8 or facts.is_mxfp8,
                    thd=facts.thd,
                    paged=facts.has_paged_kv,
                    cga=knobs.cga,
                    split_kv=knobs.split_kv or 1,
                )
                and (facts.d_qk, facts.d_v) not in capabilities.thd_pack_gqa_d_shapes
                and capabilities.sm_lo != 80  # every SM80 half body maps packed rows to (token, head) under THD
                and not _config_sm107.supports_paged_thd_pack_gqa(
                    _selected_d_shape(capabilities, facts, knobs),
                    device_cc=facts.device_cc,
                    fp8=facts.is_fp8 or facts.is_mxfp8,
                    thd=facts.thd,
                    paged=facts.has_paged_kv,
                    split_kv=knobs.split_kv or 1,
                    cga=knobs.cga,
                )
            ):
                return "PackGQA is not supported for this THD/ragged flavor (except the decode tile's ragged-Q leg)"
            if capabilities.is_mxfp8 and facts.o_block_scale:
                return "PackGQA on the MXFP8 d128 flavor serves a plain (not block-scaled) O only"
            if facts.has_epilogue_gate and not decode_tile:
                # The gate tile is one TMA box per (head, Q tile); a packed
                # tile interleaves (token, head) rows the box cannot address.
                # Not on the d256 decode tile's split: its gate is applied by
                # the combine, element-wise on the real O.
                return "PackGQA cannot ride the fused epilogue gate (only the d256 decode tile's split applies the gate in its combine)"
            if knobs.tile_m is not None:
                _pg_tile_m = knobs.tile_m
            elif capabilities.sm_lo == 80:
                try:
                    _pg_tile_m = max(_sm80_graph_tile_domains(facts.d_qk, facts.d_v)[0])
                except ValueError as error:
                    return str(error)
            elif capabilities.sm_lo == _BLACKWELL_GEFORCE[0]:
                # The adapter's own Q tile: the flavor's largest (one 64-row tile on the D=512 templates).
                _pg_tile_m = max(m for m, _ in _sm120_tile_domain(facts.d_qk, facts.d_v, facts.is_fp8 or facts.is_mxfp8))
            else:
                _pg_tile_m = max(capabilities.tile_ms)
            _partial = (
                pack_gqa_partial(capabilities, facts, knobs)
                or native_small_half_dense_paged_leg(capabilities, facts, knobs)
                or ragged_pack
                or supports_paged_d128_partial_pack_gqa(
                    (facts.d_qk, facts.d_v),
                    device_cc=facts.device_cc,
                    fp8=facts.is_fp8 or facts.is_mxfp8,
                    thd=facts.thd,
                    paged=facts.has_paged_kv,
                    cga=knobs.cga,
                    split_kv=knobs.split_kv or 1,
                )
                or _config_sm107.supports_native_d128_dense_partial_pack(
                    _selected_d_shape(capabilities, facts, knobs),
                    device_cc=facts.device_cc,
                    fp8=facts.is_fp8 or facts.is_mxfp8,
                    thd=facts.thd,
                    paged=facts.has_paged_kv,
                    cga=knobs.cga,
                )
            )
            # The decode tile packs the WHOLE group into its 16-row Q tile whatever tile_m (24/2: 12 live
            # rows + 4 zero tail rows), so the prefill tiles' divisibility rule does not apply to a Rubin
            # graph that lowers onto it (api_dsl.check_support exempts the same graphs).  The SM100 line
            # keeps the rule as is: its partial PackGQA already admits such groups on the prefill tile.
            # The SM107 batch-invariant rows run the SM100 bodies, so they keep the SM100 rule.
            # The SM90 FP8 decode body packs the whole group into its MMA N axis; its owner bounds the rows.
            _decode_packs_whole_group = (
                ((capabilities.sm_lo == 107 and not capabilities.batch_invariant and decode_tile) or capabilities.implementation == _sm90_decode_fp8_owner.NAME)
                and facts.h_kv > 0
                and facts.h_q % facts.h_kv == 0
            )
            # SM80 maps each MMA row to (query, subhead), so a group may
            # straddle tile boundaries without padding or a divisibility rule.
            _sm80_packs_across_tiles = capabilities.sm_lo == 80 and facts.h_kv > 0 and facts.h_q > 0 and facts.h_q % facts.h_kv == 0
            _requires_divisible = pack_gqa_requires_divisible(capabilities, facts, knobs)
            if (
                not pack_gqa_supported(facts.h_q, facts.h_kv, _pg_tile_m, partial=_partial, requires_divisible=_requires_divisible)
                and not _decode_packs_whole_group
                and not _sm80_packs_across_tiles
            ):
                return (
                    f"PackGQA requires h_q/h_kv to {'not exceed' if not _requires_divisible else 'share a factor with' if _partial else 'divide'} tile_m: "
                    f"h_q/h_kv = {facts.h_q}/{facts.h_kv} does not pack at tile_m={_pg_tile_m}"
                )
        if facts.has_score_max or facts.has_score_sum_exp:
            # Facts x knobs for the score side outputs: the stores index the dense (B, H_q, S_q) row
            # from the PREFILL tile's correction epilogue.  A split's partials have no such slot (the
            # combine writes no score outputs) and the decode tile (cga=1 on the d128 / d64 f16
            # flavors) carries no store.  api_dsl.check_support mirrors both (keep them in lockstep).
            if knobs.split_kv is not None and knobs.split_kv > 1:
                return "score_max / score_sum_exp cannot be combined with split_kv > 1 (the combine writes no score outputs)"
            if knobs.cga == 1 and not capabilities.score_stats_thd:
                return "score_max / score_sum_exp are stored by the 2-CTA prefill tile; cga=1 selects a tile without the store"
    if not _device_admitted(capabilities, facts):
        return _wrong_device(capabilities, facts)
    cc = facts.device_cc
    if facts.batch_invariant != capabilities.batch_invariant:
        return (
            "the BATCH_INVARIANT numerical note is served by the batch-invariant rows only"
            if facts.batch_invariant
            else "a batch-invariant row serves only graphs that request the BATCH_INVARIANT numerical note"
        )
    if facts.batch_invariant and facts.bi_class not in capabilities.bi_classes:
        return f"computes the batch-invariant class {'/'.join(sorted(capabilities.bi_classes))}, not {facts.bi_class}"
    for owner in (
        _sm90_d64_owner,
        _sm90_three_wg_owner,
        _sm90_d128_owner,
        _sm90_d128_fp8_owner,
        _sm90_decode_fp8_owner,
        _sm90_d192_128_owner,
        _sm90_bi_owner,
        _sm100_bi_owner,
        _sm100_bi_quad_owner,
        _sm100_bi_swap_owner,
        _sm100_bi_lookahead_owner,
        _sm100_bi_multi_q_owner,
        _sm107_bi_owner,
        _sm107_bi_lookahead_owner,
        _sm107_bi_quad_owner,
        _sm107_bi_swap_owner,
        _sm120_bi_owner,
        _sm107_shared_swap_owner,
    ):
        if capabilities.implementation == owner.NAME:
            reason = owner.mismatch(facts, knobs)
            if reason is not None:
                return reason
    installed, version = cutedsl_state()
    if not installed:
        # Said HERE, not when lowering imports the adapter: a decline at build
        # is honest but late -- the plan is already in the ranked list.
        return "requires the cutedsl extra (nvidia-cutlass-dsl), which is not installed"
    if cutedsl_too_old(version):
        want = ".".join(str(v) for v in CUTEDSL_MIN_VERSION)
        return f"requires nvidia-cutlass-dsl >= {want}; found {version[1]}"
    from cudnn.frost.device import dsl_target_error

    target_error = dsl_target_error()
    if target_error is not None:
        return target_error
    arch_error = cutedsl_arch_requirement_error(cc) or cutedsl_compiler_requirement_error(cc)
    if arch_error is not None:
        return arch_error
    if capabilities.d_pad_multiple and (facts.d_qk, facts.d_v) not in capabilities.d_shapes:
        # Envelope family: native flavor shapes are upper bounds (TMA
        # zero-padding semantics — see Capabilities.d_shapes/d_pad_multiple);
        # the lowering picks the smallest covering flavor. An EXACT native
        # shape is served above, so only inexact graphs walk the envelope —
        # where a per-shape floor (d_envelope_floors) may also apply.
        floors = dict(capabilities.d_envelope_floors)
        if not any(facts.d_qk <= sq and facts.d_v <= sv and min(facts.d_qk, facts.d_v) > floors.get((sq, sv), 0) for sq, sv in capabilities.d_shapes):
            return f"no kernel-flavor envelope covers (D_QK={facts.d_qk}, D_V={facts.d_v}); native shapes: {sorted(capabilities.d_shapes)}"
        m = capabilities.d_pad_multiple
        if m > 1 and (facts.d_qk % m != 0 or facts.d_v % m != 0):
            return (
                f"envelope zero-padding requires D_QK/D_V multiples of {m} (TMA 16-byte global-stride constraint); graph has D_QK={facts.d_qk}/D_V={facts.d_v}"
            )
    elif not capabilities.d_pad_multiple and (facts.d_qk, facts.d_v) not in capabilities.d_shapes:
        return f"serves exact native shapes {sorted(capabilities.d_shapes)} (no envelope padding); graph has D_QK={facts.d_qk}/D_V={facts.d_v}"
    if (
        capabilities.sm_lo == 120
        and not facts.thd
        and facts.d_qk > 512
        and (facts.d_qk, facts.d_v) != SM100_NATIVE_D576_SHAPE
        and not getattr(cudnn._pybind_module._SdpaDenseBinder, "supports_d576_envelope", False)
    ):
        return "SM120 D576 envelope requires the matching native cuDNN Frontend extension"
    if _selected_d_shape(capabilities, facts, knobs) == SM100_NATIVE_D576_SHAPE and not getattr(
        cudnn._pybind_module._SdpaDenseBinder, "supports_fp8_d576" if facts.is_fp8 else "supports_native_d576", False
    ):
        return "native D576x512 requires the matching cuDNN Frontend native extension"
    if (
        facts.thd
        and _selected_d_shape(capabilities, facts, knobs) == SM100_NATIVE_D576_SHAPE
        and not getattr(cudnn._pybind_module._SdpaThdBinder, "supports_native_d576", False)
    ):
        return "native D576x512 THD requires the matching cuDNN Frontend native extension"
    if (
        facts.thd
        and _selected_d_shape(capabilities, facts, knobs) == SM100_NATIVE_D576_SHAPE
        and knobs is not None
        and (knobs.split_kv or 1) > 1
        and not getattr(cudnn._pybind_module._SdpaThdBinder, "supports_native_d576_packed_split", False)
    ):
        return "native D576x512 THD split requires the matching cuDNN Frontend native extension"
    if facts.thd and _selected_d_shape(capabilities, facts, knobs) in capabilities.thd_excluded_d_shapes:
        return "this native head-dimension flavor requires dense Q; THD origins are not wired"
    if (
        facts.thd
        and capabilities.thd_d_shapes is not None
        and (facts.d_qk, facts.d_v) not in capabilities.thd_d_shapes
        and not _config_sm107.supports_paged_thd_envelope(
            _selected_d_shape(capabilities, facts, knobs), device_cc=facts.device_cc, fp8=facts.is_fp8 or facts.is_mxfp8, paged=facts.has_paged_kv
        )
    ):
        return f"THD (ragged) rides the packed native-tile leg on this engine (shapes {sorted(capabilities.thd_d_shapes)}); the head-dim envelope is dense-only"
    if facts.thd and capabilities.sm_lo == 107 and not (facts.is_fp8 or facts.is_mxfp8) and (facts.d_qk, facts.d_v) == (64, 64):
        if _selected_d_shape(capabilities, facts, knobs) != (64, 64) or not _config_sm107.supports_native_d64_pack(
            (facts.d_qk, facts.d_v),
            device_cc=facts.device_cc,
            fp8=False,
            paged=facts.has_paged_kv,
            split_kv=(knobs.split_kv or 1) if knobs is not None else 1,
            cga=knobs.cga if knobs is not None else None,
            thd=facts.thd,
        ):
            return "native D64 THD requires half inputs; split plans require one CTA"
    if facts.thd and capabilities.sm_lo == capabilities.sm_hi == 80 and capabilities.phase == "prefill":
        from cudnn.sdpa.native_sm80 import forward_thd_layout_mismatch

        if knobs is not None and knobs.sched_policy not in (None, SCHED_NATURAL):
            return "SM80 THD forward requires the natural scheduler (the varlen grid is 3-D)"
        for name, tensor in (("Q", facts.q_t), ("K", facts.k_t), ("V", facts.v_t), ("O", facts.o_t)):
            if facts.has_paged_kv and name in ("K", "V"):
                continue  # Native pool layout/alignment is checked by declaration_check.
            if tensor is None:  # a facts record built without port tensors (a placement probe, a standalone caller)
                return f"SM80 THD forward needs the {name} tensor to check its layout"
            reason = forward_thd_layout_mismatch(name, tensor.get_dim(), tensor.get_stride())
            if reason is not None:
                return reason
        if (facts.seq_q_t is None and facts.cu_seq_q_t is None) or (facts.seq_kv_t is None and facts.cu_seq_kv_t is None):
            return "SM80 THD forward requires Q and KV lengths (seq_len_* or cu_seq_len_*)"
        if facts.has_bias:
            return "SM80 THD forward does not support bias fusion"
    if facts.s_q == 1 and not capabilities.decode:
        return "s_q == 1 (decode) is out of scope for the SM80 prefill kernels"
    if facts.dtype not in capabilities.dtypes:
        return f"dtype {facts.dtype} not in {sorted(str(d) for d in capabilities.dtypes)}"
    if (facts.is_mxfp8, facts.is_fp8) != (capabilities.is_mxfp8, capabilities.is_fp8):
        quant = "block-scale MXFP8 (sdpa_mxfp8)" if capabilities.is_mxfp8 else "per-tensor FP8 (sdpa_fp8)" if capabilities.is_fp8 else "half (sdpa)"
        return f"this engine serves only {quant} graphs"
    if (capabilities.is_fp8 or capabilities.is_mxfp8) and facts.dtype_o not in capabilities.out_dtypes:
        return f"O dtype {facts.dtype_o} not in {sorted(str(d) for d in capabilities.out_dtypes)}"
    if facts.o_block_scale not in capabilities.o_block_scales:
        return f"block-scaled O (scale block {facts.o_block_scale} along d) is not served by this engine (domain {sorted(capabilities.o_block_scales)})"
    if facts.dtype_o == cudnn.data_type.FP4_E2M1 and facts.o_block_scale != 16:
        # FP4_E2M1 sits in out_dtypes for the block-scaled epilogue only (the
        # analyzer derives o_block_scale = 16 from sf_o); a bare FP4 O has no store.
        return "an FP4_E2M1 O is served only as a block-scaled O (sf_o with 16-element scale blocks)"
    if facts.o_block_scale:
        # The block-scaled epilogue writes SF_O per dense Q row of one
        # sequence; THD / per-batch Q trim / a KV split (fp32 partials) / a
        # packed GQA tile all break that row <-> scale-factor mapping.
        if facts.thd or facts.seq_q_trim:
            return "block-scaled O (sf_o) serves dense, untrimmed Q rows only"
        if knobs is not None and knobs.split_kv is not None and knobs.split_kv > 1:
            return "block-scaled O (sf_o) cannot be combined with split_kv > 1"
        if knobs is not None and knobs.pack_gqa:
            return "block-scaled O (sf_o) cannot be combined with pack_gqa"
        if facts.has_epilogue_gate:
            # Two different epilogues own the O store (quantize + SF_O vs. O *= sigmoid(G)).
            return "block-scaled O (sf_o) cannot be combined with the fused epilogue gate"
    if facts.kv_block_descale_k_t is not None and (facts.d_qk, facts.d_v) not in capabilities.nvfp4_kv_d_shapes:
        return "FP4_E2M1 K / V (block_descale_k / block_descale_v) are not served by this row at the graph's head dims"
    if facts.kv_block_descale_k_t is not None:
        ragged_kv = facts.thd and not facts.has_paged_kv
        if facts.mixed_qkv_ragged or facts.seq_q_trim or (ragged_kv and "block" not in capabilities.ragged_kv_descales):
            return "FP4_E2M1 K / V serve dense BSHD K / V with dense Q rows, paged K / V, or ragged K / V on rows that list them"
        reason = _th_scales_follow_ragged_kv(facts, block=True) if ragged_kv else _scale_offsets_need_ragged_kv(facts, block=True)
        if reason is not None:
            return reason
        if ragged_kv:
            if not getattr(cudnn._pybind_module._SdpaThdBinder, "supports_ragged_nvfp4_kv", False):
                return "FP4_E2M1 K / V over ragged K / V require the matching native cuDNN Frontend extension"
        if facts.shape_overrides:
            return "FP4_E2M1 K / V bind their block scales at the graph's declared geometry (no shape / stride overrides)"
        if facts.kv_block_descale_v_swizzled and not facts.has_paged_kv:
            return "block_descale_v_layout='token_swizzle_4' needs paged K / V"
    if not facts.uniform_dtype and not _low_bit_kv(capabilities, facts):
        return "K/V dtypes must match Q" if (facts.is_mxfp8 or facts.is_fp8) else "K/V/O dtypes must match Q"
    if _has_kv_descale(facts):
        if not _low_bit_kv(capabilities, facts):
            return "descale_k / descale_v need this row's mixed half-Q / FP8-KV path at the graph's head dims"
        if facts.attn_scale_prefolded or facts.dynamic_scale:
            return "descale_k / descale_v need a static attn_scale (not pre-folded into Q, not a tensor)"
        if facts.has_epilogue_gate:
            return "descale_k / descale_v cannot be combined with the fused epilogue gate"
        if facts.kv_descale_token_head:
            ragged_kv = facts.thd and not facts.has_paged_kv
            if facts.mixed_qkv_ragged or facts.seq_q_trim or (ragged_kv and "token_head" not in capabilities.ragged_kv_descales):
                return (
                    "per-(token, KV head) descale_k / descale_v serve dense BSHD K / V with dense Q rows, paged K / V, or ragged K / V on rows that list them"
                )
            reason = _th_scales_follow_ragged_kv(facts) if ragged_kv else _scale_offsets_need_ragged_kv(facts)
            if reason is not None:
                return reason
            if ragged_kv:
                if not getattr(cudnn._pybind_module._SdpaThdBinder, "supports_ragged_kv_scale_th", False):
                    return "per-(token, KV head) descale_k / descale_v over ragged K / V require the matching native cuDNN Frontend extension"
            if facts.shape_overrides:
                return "per-(token, KV head) descale_k / descale_v bind at the graph's declared geometry (no shape / stride overrides)"
            if facts.device_cc not in ((9, 0), (10, 0), (10, 3)) and not (facts.device_cc == (10, 7) and capabilities.batch_invariant):
                return "per-(token, KV head) descale_k / descale_v are served on SM90 / SM100 / SM103, and on SM107 in the batch-invariant class"
            if not getattr(cudnn._pybind_module._SdpaDenseBinder, "supports_kv_scale_th", False):
                return "per-(token, KV head) descale_k / descale_v require the matching native cuDNN Frontend extension"
            reason = _prepared_decline_reason(capabilities, facts, (knobs.split_kv or 1) if knobs is not None else 1)
            if reason is not None:
                return f"per-(token, KV head) descale_k / descale_v require native prepared bindings: {reason}"
    if _nvfp4_kv(capabilities, facts):
        if facts.device_cc not in ((9, 0), (10, 0), (10, 3)) and not (facts.device_cc == (10, 7) and capabilities.batch_invariant):
            return "half-Q/NVFP4-KV is served on SM90 / SM100 / SM103, and on SM107 in the batch-invariant class"
        if not getattr(cudnn._pybind_module._SdpaDenseBinder, "supports_nvfp4_kv", False):
            return "half-Q/NVFP4-KV requires the matching native cuDNN Frontend extension"
        reason = _prepared_decline_reason(capabilities, facts, (knobs.split_kv or 1) if knobs is not None else 1)
        if reason is not None:
            return f"half-Q/NVFP4-KV requires native prepared bindings: {reason}"
    if _mixed_fp8_kv(capabilities, facts) and capabilities.sm_lo == 80:
        # The SM80 prepared launch (prepared_sm80) binds FP8 K/V through its own native binder.
        if facts.thd or facts.has_bias:
            return "SM80 FP8 K/V serves dense or paged BSHD Q and K/V without bias"
        if not getattr(cudnn._pybind_module._SdpaSm80FwdBinder, "supports_fp8_kv", False):
            return "SM80 FP8 K/V requires the matching native cuDNN Frontend extension"
    elif _mixed_fp8_kv(capabilities, facts):
        if capabilities.sm_lo == 120 and (not facts.has_paged_kv or facts.thd):
            return "SM120 mixed FP8 KV requires paged storage with dense Q"
        # The SM100 row also serves Thor (sm_extra); its kernels widen FP8 K/V on cc 10.0 / 10.3 only.
        if capabilities.sm_lo == 100 and facts.device_cc not in ((10, 0), (10, 3)):
            return "SM100 mixed FP8 KV requires cc 10.0 or 10.3"
        if (
            capabilities.sm_lo in (100, 107)
            and (facts.d_qk, facts.d_v) == (512, 512)
            and (facts.thd or facts.has_epilogue_gate or (knobs is not None and knobs.cga not in (None, 2)))
        ):
            return "native mixed D512 requires dense Q, two CTAs and no gate"
        if (
            capabilities.sm_lo in (100, 107)
            and (facts.d_qk, facts.d_v) == (256, 256)
            and (
                facts.has_epilogue_gate
                # The batch-invariant swap-AB decode placement widens FP8 K/V in its converter warps, one CTA per unit.
                or (knobs is not None and knobs.cga not in (None, 2) and capabilities.implementation != _sm100_bi_swap_owner.NAME)
                # The batch-invariant lookahead placement takes THD, packed and split queries over FP8 K/V.
                or (
                    not capabilities.batch_invariant
                    and (facts.thd or (knobs is not None and (knobs.pack_gqa or (capabilities.sm_lo == 100 and (knobs.split_kv or 1) > 1))))
                )
            )
        ):
            return "native mixed D256 requires two CTAs and no gate, and outside the batch-invariant class dense Q without packing (unsplit on SM100)"
        if facts.device_cc == (10, 7) and (facts.d_qk, facts.d_v) == (64, 64) and facts.thd and knobs is not None and (knobs.split_kv or 1) > 1:
            return "native D64 mixed FP8 KV keeps THD execution unsplit"
        binder = cudnn._pybind_module._SdpaThdBinder if facts.thd else cudnn._pybind_module._SdpaDenseBinder
        if not getattr(binder, "supports_mixed_fp8_kv", False):
            return "mixed half-Q/FP8-KV requires the matching native cuDNN Frontend extension"
        reason = _prepared_decline_reason(capabilities, facts, (knobs.split_kv or 1) if knobs is not None else 1)
        if reason is not None:
            return f"mixed half-Q/FP8-KV requires native prepared bindings: {reason}"
    if facts.thd:
        # The THD lowering rebuilds packed [1, T, H, D] views from the token,
        # head and element strides; the batch stride is never read (every
        # sequence base comes from the ragged offsets), so it is not gated --
        # FlashInfer declares it equal to the token stride.
        if not facts.packed_layout:
            return "THD (ragged) Q/K/V/O must be BSHD-physical over (H, S, D): head dim innermost, then heads, then tokens"
    elif "dense_flex" in capabilities.layouts:
        if not facts.dense_layout:
            return (
                "Q/K/V/O must have the head dim innermost-contiguous (stride 1) and "
                "non-broadcast, non-overlapping strides (any B/H/S order, padded strides allowed)"
            )
    elif "bshd" in capabilities.layouts and not facts.bshd_layout:
        return "Q/K/V/O must be BSHD-physical (stride order 3,1,2,0)"

    if facts.has_paged_kv and capabilities.sm_lo in (90, 100, 107, 120):
        # The pool predicate of the binder the plan launches with, so a pool it cannot bind is declined here rather
        # than at execute. Under THD queries that is the native THD binder, except on the single-CTA ragged-Q decode
        # split (``ragged_decode`` above), which launches through the dense binder; knobless discovery keeps a pool
        # either binder the graph may reach can take.
        from cudnn.graph_types import storage_geometry, storage_slot_bytes
        from cudnn.sdpa.fwd.config_sm100 import native_thd_pool_strides_ok, paged_pool_layout

        dense_binder, native_binder = not facts.thd, facts.thd
        if facts.thd and not capabilities.batch_invariant and _thd_decode_leg(capabilities, facts):
            if knobs is None:
                dense_binder = True
            elif knobs.cga == 1 and not supports_paged_prefill_cga1(
                (facts.d_qk, facts.d_v),
                device_cc=facts.device_cc,
                fp8=facts.is_fp8 or facts.is_mxfp8,
                thd=facts.thd,
                paged=facts.has_paged_kv,
                split_kv=knobs.split_kv or 1,
                max_q=facts.s_q,
            ):
                dense_binder, native_binder = True, False
        for role in ("k", "v"):
            tensor = getattr(facts, role + "_t")
            if tensor is None or not hasattr(tensor, "get_dim"):
                continue  # pure-fact probes omit the descriptor or carry only its strides
            geometry = storage_geometry(tensor.get_dim(), tensor.get_stride(), tensor.get_data_type())
            width = storage_slot_bytes(tensor.get_data_type())
            if geometry is None or width is None or len(geometry[0]) != 4:
                return f"{role}: a page pool is a 4-D (n_pages, H_kv, page_size, D) tensor; got {tuple(tensor.get_dim())}"
            reasons = []
            if native_binder:
                if native_thd_pool_strides_ok(*geometry, width):
                    continue
                reasons.append(f"page-pool strides must nest with the page axis outermost and be 16-byte aligned; got {geometry[0]} / {geometry[1]}")
            if dense_binder:
                shape, strides = geometry
                try:
                    paged_pool_layout(shape, strides, width, strides[1] > strides[2], shape[1], shape[2], shape[3])
                    continue
                except ValueError as error:
                    reasons.append(str(error))
            return f"{role}: " + "; ".join(reasons)

    if not facts.thd and capabilities.sm_lo in (90, 100, 107, 120):
        from cudnn.graph_types import storage_geometry, storage_slot_bytes

        if capabilities.sm_lo == 90:
            # The SM90 adapter binds the same TMA maps and refuses the same pitches in check_support.
            from cudnn.sdpa.fwd.config_sm90 import dense_bind_strides
        else:
            from cudnn.sdpa.fwd.config_sm100 import dense_bind_strides

        for role in ("q", "k", "v", "o"):
            if facts.has_paged_kv and role in ("k", "v"):
                continue
            tensor = getattr(facts, role + "_t")
            if tensor is None:
                # Pure-fact capability probes omit descriptors. Real graphs
                # are validated by the analyzer; adapters check every port.
                continue
            dtype = tensor.get_data_type()
            geometry = storage_geometry(tensor.get_dim(), tensor.get_stride(), dtype)
            width = storage_slot_bytes(dtype)
            if geometry is None or width is None or dense_bind_strides(*geometry, width) is None:
                return (
                    f"{role}: native dense forward requires contiguous D, non-overlapping B/H/S strides and 16-byte outer-stride alignment; "
                    f"got shape {tuple(tensor.get_dim())}, strides {tuple(tensor.get_stride())}"
                )

    # The band decision goes through the canonical model: BandFacts is what the
    # GRAPH asks for, ``capabilities.band`` (normalized in __post_init__ from the
    # row's legacy flags, or declared directly by a restricted row) is what this
    # ENGINE serves.  Built HERE, after the cheap arch/dtype/shape declines, so a
    # probe that is going to reject the graph anyway does not pay for it; the
    # checks are spliced in at the positions this probe has always used, so the
    # first reported reason -- part of the contract -- is unchanged.
    # band.BandSupport.decline() is the same decision in a single call.
    band_facts = band.BandFacts.from_sdpa_facts(facts)
    band_support = capabilities.band_for(facts)
    for fact, cap, label in (
        (facts.has_bias, capabilities.bias, "bias"),
        (facts.has_dropout, capabilities.dropout, "dropout"),
        (facts.has_score_mod, capabilities.score_mod, "score_mod"),
        (facts.has_paged_kv, capabilities.paged_kv, "paged attention"),
        (facts.has_alibi, capabilities.alibi, "ALiBi"),
        (facts.has_block_mask, capabilities.block_mask, "block_mask"),
        (facts.has_rng_dump, capabilities.rng_dump, "rng_dump"),
        (facts.has_kv_mask, capabilities.kv_mask, "kv_mask"),
        (_has_kv_descale(facts), ("token_head" if facts.kv_descale_token_head else "tensor") in capabilities.kv_descales, "descale_k / descale_v"),
        (facts.has_key_mask, capabilities.key_mask, "key_mask"),
        (facts.has_key_mask and facts.thd, capabilities.key_mask_thd, "key_mask over THD (ragged) queries"),
        (facts.has_score_max, capabilities.score_max, "score_max output"),
        (facts.has_score_sum_exp, capabilities.score_sum_exp, "score_sum_exp output"),
        (facts.dynamic_scale, capabilities.dynamic_scale, "tensor attn_scale"),
        (facts.scale == 0.0, capabilities.zero_scale, "attn_scale = 0"),
        (facts.has_unfuse_fma, capabilities.unfuse_fma, "unfuse_fma"),
        (facts.has_stats_log2, capabilities.stats_log2, "stats_use_log2 (base-2 stats)"),
        (facts.seq_q_trim, capabilities.seq_q_trim, "seq_len_q without padding mask"),
        # Both sides of the band are SETS, so each axis is asked in BOTH
        # directions: the mode the graph requests has to be one the row claims,
        # INCLUDING the mode it requests by leaving a flag unset.  A row that
        # serves the causal diagonal only must therefore not fall through to the
        # unmasked case -- that fall-through is what the model exists to stop.
        (True, band_support.serves_right_mode(band_facts.right_mode), band.LABEL_RIGHT[band_facts.right_mode]),
        (True, band_support.serves_left_mode(band_facts.left_mode), band.LABEL_LEFT[band_facts.left_mode]),
        (facts.padded, capabilities.padded, "padding mask"),
        (facts.has_sink, capabilities.sink, "sink token"),
        (facts.wants_stats, capabilities.stats, "stats output"),
        (facts.thd, capabilities.thd, "THD / ragged"),
    ):
        if fact and not cap:
            return f"graph uses {label}, which this engine does not support"
    if facts.dynamic_scale:
        reason = ga.runtime_scale_decline(facts, device_ok=capabilities.device_scale)
        if reason is not None:
            return reason
        if ga.device_scale(facts) and (facts.has_bias or facts.has_kv_mask):
            # The additive arms fold 1 / attn_scale on the host.
            return "a device-resident attn_scale is not wired with the bias / kv_mask arms"
        if ga.device_scale(facts) and (_low_bit_kv(capabilities, facts) or _has_kv_descale(facts)):
            return "a device-resident attn_scale is not wired with FP8 / NVFP4 K/V or K/V descales under half Q"
        if ga.device_scale(facts) and (facts.has_score_max or facts.has_score_sum_exp) and capabilities.sm_lo == 90:
            return "a device-resident attn_scale is not wired with the SM90 score_max / score_sum_exp outputs"

    if facts.has_score_max or facts.has_score_sum_exp:
        if facts.thd and not capabilities.score_stats_thd:
            return "score_max / score_sum_exp are served on dense graphs only (no THD / ragged)"
        if not facts.thd and capabilities.sm_lo == 90:
            if facts.has_score_sum_exp:
                return "score_sum_exp requires THD on SM90"
            if any(getattr(port, "ragged_offset", None) is not None for port in (facts.score_max_t, facts.stats_t)):
                return "dense SM90 score_max and Stats cannot use ragged offsets"
        if facts.has_paged_kv:
            return "score_max / score_sum_exp are not wired on the paged-KV flavors"
        if capabilities.score_stats_d_shapes is not None:
            # The ports are graph facts, so even a knob-less selection walks past a dense-only tile: a Rubin
            # d24 / d64 graph with the outputs selects the d128 flavor that stores them (its pre-tile route).
            selected = _selected_d_shape(capabilities, facts, knobs)
            if selected not in capabilities.score_stats_d_shapes:
                wired = ", ".join(f"d{sq}" if sq == sv else f"d{sq}x{sv}" for sq, sv in sorted(capabilities.score_stats_d_shapes))
                return f"score_max / score_sum_exp are wired on the {wired} kernel flavors only; head dims ({facts.d_qk}, {facts.d_v}) select {selected}"

    if facts.has_epilogue_gate:
        # The sdpa -> sigmoid(G) -> mul tail.  Every condition below is a
        # DECLINE with a reason, never facts.invalid: the graph is legal for the
        # backend (three ordinary nodes); only the fused lowering is particular.
        if not capabilities.epilogue_gate:
            return "graph fuses O * sigmoid(G) into the sdpa epilogue, which this engine does not support"
        if capabilities.epilogue_gate_d_shapes is not None and (facts.d_qk, facts.d_v) not in capabilities.epilogue_gate_d_shapes:
            # EXACT dims: a d=200 graph rides the (256, 256) envelope for plain
            # attention, but the gate tile would multiply the zero-padded
            # columns too -- the padded flavor is not claimed (plan §7 Q6).
            return (
                f"the fused epilogue gate is wired only at head dims {sorted(capabilities.epilogue_gate_d_shapes)}; graph has D_QK={facts.d_qk}/D_V={facts.d_v}"
            )
        if facts.thd:
            # The GRAPH lowering binds no gate operand on its THD launch (prepared.PreparedThdLaunch carries
            # no gate uid), so the row keeps declining the graph's THD x gate tail.  The STANDALONE adapter is
            # wider here by design: it serves THD x gate on the f16/bf16 d256 prefill (api_dsl.check_support,
            # the gated attention block's packed `fuse_gate`); a row must never admit what the adapter
            # declines (rule 8b), the reverse is a conservative row.
            return "the fused epilogue gate is dense-only (no THD gate descriptor)"
        # The paged PREFILL kernel has no gate; the d256 decode tile's SPLIT applies the
        # gate in its combine over any cache (knobs None = the facts-only question: some
        # plan -- a split -- rides the tile; a knob set answers for its own split).  A
        # SINK never splits (the shared no-split rule above and in the heuristics), so on a
        # sink graph the facts-only question is the UNSPLIT one: a paged gated sink graph
        # has NO plan on this row and is declined here, never admitted at the facts level
        # with an empty proposal list.
        _gate_split = _decode_tile_split_kv(knobs)
        if _gate_split is None and facts.has_sink:
            _gate_split = 1
        if facts.has_paged_kv and not d256_decode_tile_served(capabilities, facts, knobs, _gate_split):
            return "the fused epilogue gate is not wired on the paged-KV flavor (only the d256 decode tile's split applies the gate in its combine; a sink never splits)"
        if not facts.epilogue_gate_shape_ok:
            return "the gate G must have exactly O's shape (B, H_q, S_q, D_v); a broadcast G is not fused"
        dom = capabilities.epilogue_gate_dtypes if capabilities.epilogue_gate_dtypes is not None else frozenset({facts.dtype})
        if facts.epilogue_gate_dtype not in dom:
            return f"gate dtype {facts.epilogue_gate_dtype} not in {sorted(str(d) for d in dom)}"
        if not facts.epilogue_gate_layout_ok:
            # G is TMA-loaded zero-copy. The standalone adapter's check_support raises
            # on the same G; declining here keeps the row honest (rule 8b).
            return "the gate G must have contiguous D and 16-byte-aligned covering B/H/S strides -- the fused kernel TMA-loads G zero-copy"
        # The kernel never materialises O_v: it gates the fp32 pre-cast
        # accumulator and casts ONCE to O's dtype, so an O_v of AT LEAST O's
        # precision describes that math (the intermediate rounding it implies
        # is finer than or equal to the final one).  Half rows: FLOAT or Q's
        # dtype (== O's).  Quantized rows: FLOAT, a half dtype, or O's own
        # dtype -- never Q's FP8 dtype when O is half, which would spell
        # "quantize to fp8, THEN gate", a rounding the kernel does not do.
        if capabilities.is_fp8 or capabilities.is_mxfp8:
            _o_v_dom = (None, cudnn.data_type.FLOAT, cudnn.data_type.HALF, cudnn.data_type.BFLOAT16, facts.dtype_o)
            _o_v_msg = (
                "the sdpa node's virtual O must be FLOAT, a half dtype, or O's dtype (the fused kernel gates the fp32 pre-cast accumulator and quantizes once)"
            )
        else:
            _o_v_dom = (None, cudnn.data_type.FLOAT, facts.dtype)
            _o_v_msg = "the sdpa node's virtual O must be FLOAT or Q's dtype (the fused kernel gates the fp32 pre-cast accumulator)"
        if facts.sdpa_o_virtual_dtype not in _o_v_dom:
            return _o_v_msg
        if not facts.sdpa_o_virtual_declared:
            # Only user-assigned dim/stride are pushed to the C++ lowering, whose
            # pre-validation needs rank-4 dim + stride on the sdpa node's O.
            return "declare dim AND stride on the sdpa node's virtual O (set_dim/set_stride) -- the classic frontend requires it and FROST binds the mul output as O"

    if facts.has_paged_kv:
        if (
            capabilities.sm_lo == 107
            and not (facts.is_fp8 or facts.is_mxfp8)
            and _selected_d_shape(capabilities, facts, knobs) in ((512, 512), SM100_NATIVE_D576_SHAPE)
            and not native_d512_dense_leg(capabilities, facts, knobs)
        ):
            return "native SM107 half paged D512/D576 requires the two-CTA 2x2 body"
        if capabilities.sm_lo == 120:
            reason = _prepared_decline_reason(capabilities, facts, knobs.split_kv if knobs is not None else None)
            if reason is not None:
                return reason
            # The FP8 general tile pages through TMA boxes at every head tile and split.
            if (
                knobs is not None
                and not capabilities.is_fp8
                and (knobs.split_kv or 1) > 1
                and knobs.tile_m not in (16, 32)
                and _selected_d_shape(capabilities, facts, knobs) not in WIDE_F16_FLAVORS
                and (_mixed_fp8_kv(capabilities, facts) or (_selected_d_shape(capabilities, facts, knobs) == _SM120_D256_FLAVOR and not facts.thd))
            ):
                return "SM120 paged KV split on a prefill tile requires FP16/BF16 K/V and, for the D256 template, THD queries"
            # The D256 template pages through TMA boxes, which cannot widen FP8 pages.
            if (
                knobs is not None
                and _mixed_fp8_kv(capabilities, facts)
                and knobs.tile_m not in (16, 32)
                and _selected_d_shape(capabilities, facts, knobs) == _SM120_D256_FLAVOR
            ):
                return "SM120 mixed FP8 paged KV on the D256 template requires a decode tile (tile_m=16 or 32)"
        if not capabilities.independent_paged_pool_counts and facts.paged_pool_counts[0] != facts.paged_pool_counts[1]:
            return "this engine requires equal K/V page-pool capacities"
        # The paged PREFILL pipeline on cc 10.7 is qualified for THD queries (with or without an
        # attention sink -- the per-row sink fold); the d256 DECODE tile (sm107/d256_f16_swap_ab/kernel.py)
        # walks the block table itself and folds the sink per Q row, so a decode-shaped half d256
        # graph is served paged whatever its THD-ness or sink.  Dense (non-THD) paged queries
        # also use native half D128; the MXFP8 row answers through its own flags above.
        # api_dsl.check_support mirrors this (rule 8b).
        if (
            capabilities.sm_lo == 107
            and not capabilities.is_mxfp8
            and not capabilities.is_fp8
            and not capabilities.batch_invariant  # the class runs the SM100 bodies, which page dense queries too
            and not facts.thd
            and not native_small_half_dense_paged_leg(capabilities, facts, knobs)
            and not (_mixed_fp8_kv(capabilities, facts) and (facts.d_qk, facts.d_v) == (256, 256))
            and not native_d512_dense_leg(capabilities, facts, knobs)
            and not d256_decode_tile_served(capabilities, facts, knobs)
            and not native_d192_multi_q_leg(capabilities, facts, knobs)
        ):
            # knobs None = the facts-only question: SOME packing rides the tile (the packed form alone past 32 unpacked rows)
            return "Rubin paged KV requires THD queries, native dense half D64/D128, native half D192/V128 with two CTAs on supported packed or unsplit records, or a decode-shaped half D256 graph"
        # Served by the PAGED_KV specialization of the f16/bf16 kernels on the
        # flavors in paged_d_shapes and of the d128 per-tensor FP8 kernel (the
        # fp8 row's paged_d_shapes; config_sm100._validate_params mirrors these
        # as its backstop and each unwired kernel file backstops with a
        # module-scope guard on paged_kv). The attention sink composes with it
        # on the f16/bf16 kernels: the sink is a per-row epilogue fold and
        # PAGED_KV only changes the K/V TMA-LDG warp (validated together in
        # test_sdpa_fwd_paged_sm100, S_q 1..4, PackGQA on/off, HND/NHD, with a
        # left window, on the d128, d192x128 and d256 flavors). The per-tensor
        # FP8 d64/d128 epilogue also folds the sink once over paged KV, including
        # keyless rows and padded Q. FP8 sink + split-KV stays declined above:
        # those partials still include the sink. The block-scaled O epilogue
        # (sf_o) over pools remains unvalidated and declined.
        # On cc 10.7 the same composition rides the shared d128 / d256 bodies compiled for sm_107a (the Rubin
        # paged arm of api_dsl._load_sm100_kernel_module); validated there with packed THD queries (1 / 4 / 8
        # tokens per request), PackGQA on / off, cga1 / cga2, HND / NHD pools and keyless rows
        # (test_mhas_v2.py's "P2" block).  Dense (non-THD) paged queries stay declined on cc 10.7.
        # The cc 10.7 MXFP8 row serves dense queries over F8_128x4 pools on d128 / d256 through its own PAGED_KV
        # loader (sm107/prefill_d{128,256}_mxfp8.py); its THD leg and page_size % 128 are governed by the
        # is_mxfp8 clauses below.
        if facts.is_mxfp8:
            if facts.page_size % 128 != 0:
                # A page must hold whole 128-row F8_128x4 SF atoms.
                return f"paged MXFP8 KV needs page_size to be a multiple of 128; got {facts.page_size}"
            if facts.thd:
                return "paged MXFP8 KV with THD queries is not wired"
        sm100_thd = facts.device_cc in ((10, 0), (10, 3)) and (facts.d_qk, facts.d_v) in SM100_PAGED_FP8_THD_SHAPES
        if facts.is_fp8 and facts.thd and capabilities.sm_lo != 120 and not sm100_thd:
            return "paged FP8 THD queries require native per-tensor D128/D256 on SM100/SM103 or the SM120 general tile"
        if (facts.is_fp8 or facts.is_mxfp8) and facts.o_block_scale:
            return "paged KV with a block-scaled O (sf_o) is served on dense K/V only (the block-scaled epilogue over pools is not validated)"
        if not facts.padded:
            return "paged KV requires use_padding_mask with seq_len_kv (the per-batch KV length bounds the block-table walk)"
        if capabilities.paged_d_shapes is not None:
            # The flavor the lowering picks (smallest covering envelope), not
            # the raw dims: (256, 128) and (64, 192) ride the wired d256
            # envelope, (192, 128) is the native d192x128 flavor, and a
            # d512-envelope selection is declined until that kernel wires it.
            # d64 is likewise excluded simply by not appearing in the set.
            selected = _selected_d_shape(capabilities, facts)
            if selected not in capabilities.paged_d_shapes:
                wired = ", ".join(f"d{sq}" if sq == sv else f"d{sq}x{sv}" for sq, sv in sorted(capabilities.paged_d_shapes))
                return f"paged KV is wired on the {wired} kernel flavors only; head dims ({facts.d_qk}, {facts.d_v}) select {selected}"
        p = facts.page_size
        page_tile = 64 if capabilities.sm_lo == 90 else 128
        if p in capabilities.small_pages:
            pass
        elif p % 8 != 0 or (p < page_tile and page_tile % p != 0) or (p > page_tile and p % page_tile != 0):
            return f"page_size {p} must be a multiple of 8 that divides the {page_tile}-row KV tile or is a multiple of it"

    if facts.has_sink and capabilities.sink_dtypes is not None and facts.dtype not in capabilities.sink_dtypes:
        return f"sink token with dtype {facts.dtype} not in {sorted(str(d) for d in capabilities.sink_dtypes)}"

    if facts.has_bias and capabilities.sm_lo == 120 and not (capabilities.is_fp8 or capabilities.is_mxfp8):
        from cudnn.sdpa.fwd.config_sm120 import bias_decline

        why = bias_decline(
            facts.d_qk,
            facts.d_v,
            thd=facts.thd,
            paged=facts.has_paged_kv,
            split_kv=(knobs.split_kv or 1) if knobs else 1,
            pack_gqa=bool(knobs.pack_gqa) if knobs else False,
            tile_m=knobs.tile_m if knobs else None,
            bottom_right=facts.bottom_right,
        )
        if why is not None:
            return why
        why = _resident_arm_layout_decline(facts)
        if why is not None:
            return why
        dims, strides = facts.bias_dim, facts.bias_stride
        elem = 4 if facts.bias_t.get_data_type() == cudnn.data_type.FLOAT else 2
        if len(strides) != 4 or strides[3] != 1 or any(n > 1 and (st * elem) % 16 for n, st in zip(dims[:3], strides[:3])):
            return "SM120 bias requires contiguous keys and 16-byte aligned outer pitches"

    if facts.has_bias and capabilities.sm_lo == 90:
        # The SM90 bias legs (config_sm90.TemplateParams.has_bias) of the D512 body and the D128 template: dense,
        # nonpaged, unsplit and unpacked. The row's own dense_flex checks already cover Q/K/V/O.
        if facts.thd or facts.has_paged_kv:
            return "SM90 additive bias requires dense, nonpaged Q/K/V"
        if knobs is not None and ((knobs.split_kv or 1) > 1 or knobs.pack_gqa):
            return "SM90 additive bias is unsplit and unpacked"
        dims, strides = facts.bias_dim, facts.bias_stride
        elem = 4 if facts.bias_t.get_data_type() == cudnn.data_type.FLOAT else 2
        if len(strides) != 4 or strides[3] != 1 or any(n > 1 and (st * elem) % 16 for n, st in zip(dims[:3], strides[:3])):
            return "SM90 bias requires contiguous keys and 16-byte aligned outer pitches"
        if elem == 4 and max(facts.d_qk, facts.d_v) > 256:
            return "SM90 bias above 256 head columns must be in the Q/K/V dtype: an FP32 bias tile does not fit beside the D512 storage"

    if facts.has_bias and capabilities.sm_lo == 80:
        # prepared_sm80.build_spec binds one compact (1, H_q, S_q, S_kv) plane (#2598).
        dims, strides = facts.bias_dim, facts.bias_stride
        compact = (facts.h_q * facts.s_q * facts.s_kv, facts.s_q * facts.s_kv, facts.s_kv, 1)
        if dims != (1, facts.h_q, facts.s_q, facts.s_kv) or any(n > 1 and st != c for n, st, c in zip(dims, strides, compact)):
            return f"SM80 bias must be one compact (1, H_q, S_q, S_kv) plane; got dims {dims} strides {strides}"

    if facts.has_bias and capabilities.bias and facts.bias_t is not None:
        # uniform_dtype covers K/V/O only; the serving adapters compile the
        # bias load as fp32 or the io dtype, so anything else must decline
        # HERE, not ValueError at execute.
        bias_dt = facts.bias_t.get_data_type()
        if bias_dt not in (cudnn.data_type.FLOAT, facts.dtype):
            return f"bias dtype {bias_dt} must be fp32 or match the Q/K/V dtype ({facts.dtype})"
        if capabilities.bias_io_dtype_only and bias_dt != facts.dtype and _selected_d_shape(capabilities, facts, knobs) not in capabilities.bias_f32_d_shapes:
            return f"bias dtype {bias_dt} must match the Q/K/V dtype ({facts.dtype}) on this engine (the resident block loads the io dtype; cast an fp32 bias first)"
    if (facts.has_bias and capabilities.bias and capabilities.bias_d_shapes is not None) or (facts.has_kv_mask and capabilities.kv_mask):
        reason = _bias_arm_decline(capabilities, facts, knobs)
        if reason is not None:
            return reason

    if band_facts.right_mode == band.RIGHT_FINITE and band_facts.right_bound is not None and band_facts.right_bound < 0:
        return f"negative diagonal_band_right_bound ({band_facts.right_bound}) is not supported"
    reason = band.bound_limit_reason(band_facts)
    if reason is not None:
        return reason

    if facts.has_cu_seq_len:
        if not capabilities.cu_seq_len:
            return "graph uses cu_seq_len_q / cu_seq_len_kv, which this engine does not support"
        if not facts.thd and not capabilities.dense_cu_seq_len:
            return "cu_seq_len_* on dense graphs is not supported yet (kernel CU read mode not plumbed)"
        if not facts.thd and not facts.padded:
            return "dense cu_seq_len_* requires a padding mask"
        if not facts.thd and facts.has_paged_kv:
            return "dense cu_seq_len_* with paged KV is not supported yet"
        if (facts.seq_q_t is not None and facts.cu_seq_q_t is not None) or (facts.seq_kv_t is not None and facts.cu_seq_kv_t is not None):
            return "seq_len_* and cu_seq_len_* on the same side is ambiguous (backend precedence is not replicated here)"

    if facts.amax_s_t is not None:
        # The FROST FP8 kernels no longer compute Amax_S (dropped: nothing
        # consumed it and the atomicMax serialized the epilogue); a graph that
        # DECLARES the output must go to an engine that writes it.
        _warn_amax_s_declared_once()
        return "graph requests the Amax_S output, which the FROST engines do not produce"

    if band_facts.anchor == band.ANCHOR_BOTTOM_RIGHT and not band_facts.has_diagonal:
        return band.REASON_ANCHOR_WITHOUT_DIAGONAL
    if not band_support.serves_anchor(band_facts):
        return band.anchor_reason("kernel", anchor=band_facts.anchor)
    if not band_support.serves_window_with(band_facts):
        return band.window_right_reason(band_support.window_right)
    if facts.padded and facts.wants_stats and not facts.thd and not capabilities.padded_stats:
        return "padding mask with generate_stats is not supported by this kernel"

    if (
        facts.thd
        and facts.wants_stats
        and facts.stats_t is not None
        and getattr(facts.stats_t, "ragged_offset", None) is None
        and not capabilities.thd_padded_stats
    ):
        # A Stats tensor with no ragged offsets is the per-batch padded form,
        # rows at b * s_max; a kernel without the per-batch THD store writes
        # packed (T, h) rows and has no per-sequence stats base to place them at.
        return "THD Stats without ragged offsets is addressed per batch ([b, h, s_max, 1]); this kernel writes packed (T, h) rows -- bind ragged stats offsets"
    if facts.stats_t is not None and not facts.thd:
        if facts.stats_t.get_data_type() != cudnn.data_type.FLOAT:
            return f"stats must be fp32; got {facts.stats_t.get_data_type()}"
        stats_dim = tuple(facts.stats_t.get_dim())
        stats_stride = tuple(facts.stats_t.get_stride())
        expected_dim = (facts.b, facts.h_q, facts.s_q, 1)
        if stats_dim != expected_dim:
            return f"stats must be (B, H_q, S_q, 1) = {expected_dim}; got {stats_dim}"
        if not ga.dense_layout_ok(stats_dim, stats_stride):
            return (
                f"stats must use a dense-compatible B/H/S permutation or padded layout with non-broadcast, non-overlapping-by-span strides; got {stats_stride}"
            )

    if capabilities.single_wave_only:
        # See Capabilities.single_wave_only. 512 = TILES_Q * TILE_M * CTA_MMA
        # rows per cluster; resident clusters = SM count / CTA_MMA (one CTA per
        # SM at this kernel's SMEM footprint). Unknown SM count -> stay gated.
        clusters = facts.b * facts.h_q * ((facts.s_q + 511) // 512)
        resident = (facts.device_sm_count or 0) // 2
        if clusters > resident:
            return (
                f"launch needs {clusters} Q-tile clusters but only {resident} fit in one wave; "
                "the fp8 kernel's persistent multi-wave rescheduling is numerically invalid (gated)"
            )

    if capabilities.skv_tile and facts.s_kv % capabilities.skv_tile != 0 and not capabilities.skv_tail_via_padding:
        if not (facts.padded or _band_covers_kv_tail(facts)):
            return f"S_kv ({facts.s_kv}) must be a multiple of {capabilities.skv_tile} unless a padding mask is given or the causal mask covers the KV tail"
    if capabilities.declaration_check is not None:
        reason = capabilities.declaration_check(facts)
        if reason is not None:
            return reason
    if facts.shape_overrides and capabilities.sm_lo == 80 and knobs is not None and knobs.pack_gqa:
        return "SM80 dense shape overrides launch one query head per grid row (no PackGQA)"
    if facts.shape_overrides or (capabilities.sm_lo in (100, 107) and _selected_d_shape(capabilities, facts, knobs) == SM100_NATIVE_D576_SHAPE):
        return _prepared_decline_reason(capabilities, facts, knobs.split_kv if knobs is not None else None)
    return None


@dataclass(frozen=True)
class EngineSpec:
    name: str
    capabilities: Capabilities
    # Facts and a selected configuration -> executor. New implementation rows
    # fix the main body; a predetermined helper chain stays in the same row.
    # Unmigrated legacy rows retain their internal body dispatch.
    lower: "Callable[[EngineSpec, ga.SdpaGraphFacts, Optional[SdpaFwdKnobs]], Any]"

    # The implementation binds a runtime packed HN Stats head stride.
    packed_hn_stats_override: bool = False

    def supports_stats_stride_override(self, facts: "ga.SdpaGraphFacts", knobs: Optional[SdpaFwdKnobs]) -> bool:
        """Plan-time contract of the prepared half THD HN binder, after admission.

        This describes changing a packed head stride within the declared override
        domain, not changing Stats packing, dtype, or storage capacity. Quantized,
        padded-Stats and ragged-Q dense-decode binders have separate contracts.
        """
        # Admitted mixed FP8 K/V graphs also use the half Q/O template and
        # its FP32 Stats binding. K/V storage does not set the Stats stride.
        if not (self.packed_hn_stats_override and facts.shape_overrides and facts.thd and facts.wants_stats):
            return False
        if facts.is_fp8 or facts.is_mxfp8 or facts.dtype not in (cudnn.data_type.HALF, cudnn.data_type.BFLOAT16):
            return False
        stats = facts.stats_t
        if stats is None or stats.ragged_offset is None:
            return False
        stride = stats.get_stride()
        if ga.thd_stats_packing(stride[1], stride[2], facts.h_q) != "head_major":
            return False
        # Only the single-CTA split decode/combine can bind ragged Q through
        # the dense launch. The same Q=1 paged graph can select THD prefill.
        if knobs is not None and (knobs.split_kv or 1) > 1 and knobs.cga in (None, 1) and _thd_decode_leg(self.capabilities, facts):
            return False
        return bool(getattr(cudnn._pybind_module._SdpaThdBinder, "supports_stats_stride_override", False))


def _sm100_spec() -> EngineSpec:
    """Legacy f16/bf16 SM100 row for widths/envelopes not yet delegated.

    Exact D32/D64/D128, D192/V128 and D256/D512/D576 on SM100/SM103 have explicit implementation owners.
    For retained graphs the adapter picks the smallest kernel flavor (d128 / d192xd128 / d256 / d512) covering the graph's head
    dims (api_dsl._pick_flavor), and every flavor serves its envelope via TMA
    zero-padding. The d128 flavor has two tiles behind one knob: TILE_CGA_M=2
    is the prefill pipeline (512 Q rows per cluster), TILE_CGA_M=1 the decode
    tile (128 rows per CTA, sm100/d128_f16_single_q/kernel.py) -- the "decode vs prefill
    by S_q" kernel choice EngineSpec.lower anticipates, driven by the
    heuristics' cga rule. The separate SM107 row owns Rubin lowering. Thor (cc 11.0) is an SM100-class part and rides this
    row (``sm_extra``)."""
    return EngineSpec(
        name="sdpa_fwd_prefill_sm100",
        capabilities=Capabilities(
            # The policy domain's candidates for every exact width an implementation widens FP8 K/V at.
            mixed_fp8_kv_d_shapes=frozenset({(64, 64), (128, 128), (256, 256)}),
            sm_lo=_BLACKWELL[0],
            sm_hi=106,
            sm_extra=frozenset({_THOR}),
            phase="prefill",
            delegated_exact=frozenset(
                (cc, shape)
                for cc in ((10, 0), (10, 3))
                for shape in ((32, 32), (64, 64), (128, 128), (192, 128), (256, 256), (512, 512), SM100_NATIVE_D576_SHAPE)
            ),
            delegated_envelope=True,
            # (64, 64) is a NATIVE flavor, not an envelope: it compiles the d128
            # file at TILE_K = TILE_O = 64 (TemplateParams.d_flavor) instead of
            # zero-filling a 128-wide tile for gpt-oss-class head dims.  (32, 32)
            # is the same file's 32-wide small tile (d_flavor = 32; config_sm100.make_cfg_d32), the
            # SM100 twin of the Rubin small tile: it carries the row's DENSE leg only
            # (dense_only_d_shapes below) -- THD / paged / split-KV / PackGQA / the score
            # side outputs walk past it onto the native d64 flavor, exactly the route
            # a d <= 32 graph took before the tile existed.
            d_shapes=frozenset({(64, 64), (128, 128), (192, 128), (256, 256), (512, 512), SM100_NATIVE_D576_SHAPE}) | SM100_DENSE_ONLY_D_SHAPES,
            d_envelope_floors=((SM100_NATIVE_D576_SHAPE, 512),),
            dtypes=frozenset({cudnn.data_type.HALF, cudnn.data_type.BFLOAT16}),
            causal=True,
            bottom_right=True,
            right_band_widening=True,
            swa=True,
            padded=True,
            # Paged KV caches (paged_attention_k/v_table + seq_len_kv) on the
            # d128 / d192x128 / d256 / d512 flavors: block-table indirection on
            # the K/V TMA loads, HND and NHD page layouts, K and V pools of
            # different row widths (d192x128, and the d512 envelope's
            # straddling pairs), KV split + combine (mismatch() holds the
            # padded / page-geometry conditions; paged_d_shapes below names the
            # wired flavors -- on d512 the role-split loader issues the K boxes
            # from the sub-group 0 CTAs and the V boxes from the sub-group 1
            # CTAs). Decode shapes on the d128 flavor ride the decode tile
            # (TILE_CGA_M=1, below); d192x128 and d512 have no decode tile
            # yet, so their paged decode runs the prefill geometry (one live
            # row per 128-row Q tile), measured behind the backend's paged
            # decode plan (B200, page 16, bf16: d192x128 b=32 S_q=1 32/32 MHA
            # 788.7 us vs 476.9 us, 32/8 GQA 275.8 vs 199.6 us; d512 b=8 S_q=1
            # 64/1 77.8 vs 65.1 us -- the tracker's gaps table;
            # sdpa/fwd/placement.py keeps the backend first for paged d512
            # S_q == 1 by default). Decode tiles for both are the follow-up, as
            # the d128 tile was: parity is a kernel's job, not an ordering rule's.
            paged_kv=True,
            paged_d_shapes=frozenset({(64, 64), (128, 128), (192, 128), (256, 256), (512, 512), SM100_NATIVE_D576_SHAPE}),
            sink=True,
            stats=True,
            stats_log2=True,
            lse_optional=True,
            thd=True,
            thd_padded_stats=True,
            cu_seq_len=True,
            padded_stats=True,
            # Ragged S_kv with an uncovered tail: the adapter compiles the
            # padded mask against the scalar S_kv (kv_tail_mask, #1425).
            skv_tail_via_padding=True,
            # The f16/bf16 lowering serves any dense B/H/S stride permutation
            # (padded strides included) with the head dim innermost; the
            # FP8/MXFP8 rows stay on the strict BSHD gate until their padded /
            # scale-factor paths are validated against relaxed layouts.
            layouts=frozenset({"bshd", "dense_flex"}),
            sched_policies=frozenset({SCHED_NATURAL, SCHED_LPT, SCHED_LPT_L2}),
            tile_ms=frozenset({128}),
            tile_ns=frozenset({128}),
            cgas=frozenset({2}),
            # (128, 128): TILE_CGA_M=1 IS the d128 DECODE tile
            # (sm100/d128_f16_single_q/kernel.py -- TILES_Q=1, one softmax warpgroup,
            # three KV stages; config_sm100.CfgD128Decode), which the lowering
            # selects for that knob value on dense graphs (THD keeps cga2, see
            # mismatch).  The heuristics propose it when one 128-row tile
            # covers a packed head's Q rows (S_q * pack_g <= 128, pack_g the
            # candidate's own packing: the packed group Cfg.PACK_G -- G, or its
            # largest divisor of 128 under partial PackGQA -- 1 unpacked):
            # decode and MTP.
            # A split rides either width (no split_cgas entry).
            # (64, 64): the native d64 prefill flavor builds at both widths.
            # (32, 32): the 32-wide small tile at its validated width (config_sm100.SM100_SMALL_D_CGAS: cga1).
            cgas_by_d_shape=(
                ((128, 128), frozenset({1, 2})),
                ((192, 128), frozenset({1, 2})),
                ((64, 64), frozenset({1, 2})),
                ((32, 32), SM100_SMALL_D_CGAS[(32, 32)]),
            ),
            split_cgas_by_d_shape=(((192, 128), frozenset({2})),),
            # The 32-wide small tile carries the dense leg only: every other leg (and a cga outside its
            # domain) is routed past it to the native d64 flavor -- see the field's doc.  ONE constant
            # with the adapter's pool (config_sm100, rule 8b').
            dense_only_d_shapes=SM100_DENSE_ONLY_D_SHAPES,
            # The additive bias / per-key kv_mask arms of the small tiles on this arch line: the one-batch-entry item with the resident
            # block where it holds S_kv, else the streamed ring (config_sm100.sm100_bias_mode_pick), and the kv_mask in every form at any
            # S_kv. The pair item and the multicast ring are typed declines (_bias_arm_decline's SM100 branch, rule 8b').
            # The shapes of config_sm100.SM100_GMEM_BIAS_D_SHAPES stage nothing: their bodies read the bias per lane from global memory.
            bias=True,
            bias_d_shapes=SM100_MASKED_D_SHAPES,
            bias_io_dtype_only=True,
            bias_f32_d_shapes=SM100_GMEM_BIAS_D_SHAPES,
            kv_mask=True,
            kv_mask_dtypes=frozenset({cudnn.data_type.BOOLEAN, cudnn.data_type.HALF, cudnn.data_type.BFLOAT16, cudnn.data_type.FLOAT}),
            # The small tiles render the 64-wide KV tile too (the TILE_N knob; config_sm100.SM100_TILE_NS_BY_D_SHAPE): the SM100 default stays
            # 128 (config_sm100.sm100_tile_n_pick) until the GB200 sweep measures the width rule; the fp32 vector WITH a bias lands on 64.
            tile_ns_by_d_shape=SM100_TILE_NS_BY_D_SHAPE,
            # Every f16 flavor kernel wires SplitHelpers, and the adapter carves
            # the partial slabs + launches sm100/split_combine when split_kv > 1
            # (dense f16 only; see mismatch's facts x knobs gate). d64 included:
            # it compiles the same kernel body, and at a NATIVE d_v = TILE_O the
            # fp32 partial store has no surplus columns to clip.
            split_kv_supported=True,
            pack_gqas=frozenset({False, True}),
            # The d128 / d256 f16 kernels pack a GQA group that does not divide
            # the 128-row tile by its largest divisor that does (Cfg.PACK_G:
            # 96/8 -> 4 heads per token row-group); d192x128 / d512 pack the
            # whole group only.
            pack_gqa_partial_d_shapes=frozenset({(128, 128), (256, 256), SM100_NATIVE_D576_SHAPE}),
            thd_pack_gqa_d_shapes=SM100_THD_PACK_GQA_SHAPES,
            # Score side outputs (score_max / score_sum_exp): the d128 f16/bf16 prefill kernel stores
            # them from its correction epilogue (dense / unsplit / unpaged, the cga2 tile); the
            # other flavors decline until their files carry the store (the set is the claim).
            score_max=True,
            score_sum_exp=True,
            score_stats_d_shapes=SM100_SCORE_STATS_SHAPES,
        ),
        packed_hn_stats_override=True,
        lower=partial(lower_dsl_prefill, api_type=_SM100),
    )


def _sm100_d192_half_specs():
    """The D192 multi-Q owner and the shared D64/D128/D192 single-Q owner."""
    from .kernels.sm100.d192_f16_multi_q import host as multi_q_host
    from .kernels.sm100.d128_f16_single_q import host as single_q_host

    shape = frozenset({(192, 128)})
    base = replace(
        _sm100_spec().capabilities,
        delegated_exact=frozenset(),
        delegated_envelope=False,
        d_shapes=shape,
        d_pad_multiple=8,
        d_envelope_floors=(),
        thd_d_shapes=None,
        paged_d_shapes=shape,
        split_d_shapes=shape,
        pack_gqa_d_shapes=shape,
        pack_gqa_partial_d_shapes=frozenset(),
        thd_pack_gqa_d_shapes=shape,
        dense_only_d_shapes=frozenset(),
        mixed_fp8_kv_d_shapes=frozenset(),
        bias=False,
        kv_mask=False,
        score_max=False,
        score_sum_exp=False,
        cgas=frozenset({1, 2}),
        cgas_by_d_shape=(),
        tile_ns_by_d_shape=(),
        sched_policies_by_d_shape=(),
    )
    # The multi-Q body carries the bias and the per-key kv_mask (dense, unsplit, unpaged, non-PackGQA).
    multi_q = replace(base, implementation=_d192_half_multi_q.NAME, bias=True, kv_mask=True, sm_carveout_mode="persistent_thd")
    single_shapes = frozenset({(64, 64), (128, 128), (192, 128)})
    single_q = replace(
        _sm100_spec().capabilities,
        delegated_exact=frozenset(),
        delegated_envelope=False,
        implementation=_half_single_q.NAME,
        sm_carveout_mode="persistent_thd",
        d_shapes=single_shapes,
        d_envelope_floors=(),
        # Preserve the legacy THD envelope; the fixed body contract checks
        # whether this declaration can use single-Q.
        thd_d_shapes=None,
        paged_d_shapes=single_shapes,
        split_d_shapes=single_shapes,
        pack_gqa_d_shapes=single_shapes,
        pack_gqa_partial_d_shapes=frozenset({(128, 128)}),
        thd_pack_gqa_d_shapes=frozenset({(64, 64), (128, 128)}),
        dense_only_d_shapes=frozenset(),
        bias=False,
        kv_mask=False,
        score_max=False,
        score_sum_exp=False,
        cgas=frozenset({1}),
        cgas_by_d_shape=(),
        split_cgas_by_d_shape=(),
        tile_ns_by_d_shape=(),
        sched_policies_by_d_shape=(),
        # FP8 K/V descales: the epilogue's O scale and the host constant of the scores (the batch-invariant row inherits).
        kv_descales=frozenset({"tensor", "token_head"}),
        ragged_kv_descales=frozenset({"token_head"}),
        nvfp4_kv_d_shapes=frozenset({(128, 128)}),
        mixed_fp8_kv_d_shapes=frozenset({(128, 128)}),
        # The gather stage (TMA_GATHER) loads pages smaller than one TMA box; the contract keeps it to its D128 tile.
        small_pages=frozenset({1, 2, 4}),
        # CLUSTER_K_REDUCE: the D128 flavor's in-launch split reduction (contract.cluster_reduce_decline is its domain).
        cluster_reduces=frozenset({False, True}),
        # A device-resident FP32 attn_scale of any sign, half K/V only (the mismatch rule declines low-bit K/V and K/V descales).
        device_scale=True,
    )
    specs = tuple(
        EngineSpec(
            caps.implementation,
            caps,
            partial(host.lower, lower_impl=lower_dsl_prefill, knob_type=SdpaFwdKnobs),
            packed_hn_stats_override=host.PACKED_HN_STATS_OVERRIDE,
        )
        for caps, host in ((multi_q, multi_q_host), (single_q, single_q_host))
    )
    # The SM100 / SM103 batch-invariant class: the single-Q body at D64 / D128, dense, padded or THD queries over dense or
    # paged K/V, unbiased; _sm100_bi_owner.mismatch holds the rest.
    bi_shapes = frozenset({(64, 64), (128, 128)})
    bi = replace(
        single_q,
        implementation=_sm100_bi_owner.NAME,
        d_shapes=bi_shapes,
        d_pad_multiple=0,  # exact D64 and D128, no envelope
        # FP8 K/V is widened exactly into the half KV ring, so the class's terms run over widen(K), widen(V).
        mixed_fp8_kv_d_shapes=bi_shapes,
        nvfp4_kv_d_shapes=bi_shapes,
        paged_d_shapes=bi_shapes,
        split_d_shapes=bi_shapes,
        pack_gqa_d_shapes=bi_shapes,
        thd_pack_gqa_d_shapes=bi_shapes,
        zero_scale=False,  # the class needs a positive scale
        batch_invariant=True,
        dynamic_scale=False,  # batch-invariant rows keep a build-time attn_scale
        device_scale=False,
        key_mask=True,
        key_mask_thd=True,
        # D64 / D128 only (_sm100_bi_owner.mismatch): the TMA-LDG warp gathers pages below one TMA box with cp.async.
        small_pages=frozenset({1, 2, 4}),
        ragged_kv_descales=frozenset({"token_head", "block"}),
        cluster_reduces=frozenset({False}),  # the ordered fixup reduces the class's chunks
        bi_classes=frozenset({"decode_optimized", "prefill_optimized"}),
    )
    bi_spec = EngineSpec(
        _sm100_bi_owner.NAME,
        bi,
        partial(_sm100_bi_owner.lower, lower_impl=lower_dsl_prefill, knob_type=SdpaFwdKnobs),
        packed_hn_stats_override=single_q_host.PACKED_HN_STATS_OVERRIDE,
    )
    # The class's quadrant placement on the same body: exact D64, dense or padded queries, at most 32 live rows per unit;
    # _sm100_bi_quad_owner.mismatch holds the rest.
    quad_shapes = frozenset({(64, 64)})
    bi_quad = replace(
        bi,
        implementation=_sm100_bi_quad_owner.NAME,
        d_shapes=quad_shapes,
        paged_d_shapes=quad_shapes,
        split_d_shapes=quad_shapes,
        pack_gqa_d_shapes=quad_shapes,
        pack_gqa_partial_d_shapes=frozenset(),  # whole groups that divide 32 rows
        mixed_fp8_kv_d_shapes=frozenset(),  # FP8 K/V runs on the 128-row placement, which has the converter warpgroup
        kv_descales=frozenset(),
        nvfp4_kv_d_shapes=frozenset(),
        thd=False,
        thd_padded_stats=False,
        thd_pack_gqa_d_shapes=frozenset(),
        key_mask_thd=False,
        bi_classes=frozenset({"decode_optimized"}),
        sm_carveout_mode="",
    )
    bi_quad_spec = EngineSpec(
        _sm100_bi_quad_owner.NAME,
        bi_quad,
        partial(_sm100_bi_quad_owner.lower, lower_impl=lower_dsl_prefill, knob_type=SdpaFwdKnobs),
        packed_hn_stats_override=single_q_host.PACKED_HN_STATS_OVERRIDE,
    )
    return specs + (bi_spec, bi_quad_spec)


def _resolve_sm100_multi_q_geometry(facts, knobs, *, d_flavor):
    # Defer policy loading until the fixed engine is lowered.
    from .heuristics import resolve_sm100_half_multi_q_geometry

    return resolve_sm100_half_multi_q_geometry(facts, knobs, d_flavor=d_flavor)


def _sm100_small_half_specs():
    """Independent multi-Q and quadrant bodies; exact widths retain legal envelopes."""
    from .kernels.sm100.d128_f16_multi_q import host as multi_q_host
    from .kernels.sm100.d64_f16_quadrant.host import lower as lower_quadrant

    shapes = frozenset({(32, 32), (64, 64), (128, 128)})
    multi_q = replace(
        _sm100_spec().capabilities,
        delegated_exact=frozenset(),
        delegated_envelope=False,
        implementation=_small_half_multi_q.NAME,
        d_shapes=shapes,
        d_envelope_floors=(),
        # The converter warpgroup widens FP8 K/V at the native D64 and D128 widths.
        mixed_fp8_kv_d_shapes=frozenset({(64, 64), (128, 128)}),
        device_scale=True,
        sm_carveout_mode="persistent_thd",
    )
    quadrant = replace(
        multi_q,
        implementation=_half_quadrant.NAME,
        device_scale=False,
        sm_carveout_mode="",
        d_shapes=frozenset({(64, 64)}),
        dense_only_d_shapes=frozenset(),
        mixed_fp8_kv_d_shapes=frozenset(),
        thd=False,
        thd_padded_stats=False,
        bias=False,
        kv_mask=False,
        score_max=False,
        score_sum_exp=False,
        cgas=frozenset({1}),
        cgas_by_d_shape=(),
        tile_ns_by_d_shape=(),
    )
    # The batch-invariant class's prefill placement on this body (D128; D64 in the prefill-optimized class): dense, padded,
    # THD or paged queries over half K/V, fused only; _sm100_bi_multi_q_owner.mismatch holds the rest.
    bi_multi_q = replace(
        multi_q,
        implementation=_sm100_bi_multi_q_owner.NAME,
        d_shapes=frozenset({(128, 128), (64, 64)}),
        d_pad_multiple=0,
        zero_scale=False,
        device_scale=False,
        split_kv_supported=False,
        split_d_shapes=frozenset(),
        dense_only_d_shapes=frozenset(),
        mixed_fp8_kv_d_shapes=frozenset(),
        nvfp4_kv_d_shapes=frozenset(),
        kv_descales=frozenset(),
        bias=False,
        kv_mask=False,
        score_max=False,
        score_sum_exp=False,
        cgas=frozenset({1, 2}),
        cgas_by_d_shape=(),
        tile_ns_by_d_shape=(),
        batch_invariant=True,
        dynamic_scale=False,  # batch-invariant rows keep a build-time attn_scale
        bi_classes=frozenset({"decode_optimized", "prefill_optimized"}),
    )
    return (
        EngineSpec(
            multi_q.implementation,
            multi_q,
            partial(
                multi_q_host.lower,
                lower_impl=lower_dsl_prefill,
                knob_type=SdpaFwdKnobs,
                selected_shape=_selected_d_shape,
                resolve_geometry=_resolve_sm100_multi_q_geometry,
            ),
            packed_hn_stats_override=multi_q_host.PACKED_HN_STATS_OVERRIDE,
        ),
        EngineSpec(quadrant.implementation, quadrant, partial(lower_quadrant, lower_impl=lower_dsl_prefill, knob_type=SdpaFwdKnobs)),
        EngineSpec(
            _sm100_bi_multi_q_owner.NAME,
            bi_multi_q,
            partial(_sm100_bi_multi_q_owner.lower, lower_impl=lower_dsl_prefill, knob_type=SdpaFwdKnobs),
            packed_hn_stats_override=multi_q_host.PACKED_HN_STATS_OVERRIDE,
        ),
    )


def _sm100_d512_specs():
    """Two wide half main implementations with the existing common graph contract."""
    from .kernels.sm100.d512_f16_role_split import host as role_split_host
    from .kernels.sm100.d512_f16_2x2 import host as two_by_two_host

    base = replace(
        _sm100_spec().capabilities,
        delegated_exact=frozenset(),
        delegated_envelope=False,
        d_shapes=frozenset({(512, 512), SM100_NATIVE_D576_SHAPE}),
        d_pad_multiple=8,
        d_envelope_floors=((SM100_NATIVE_D576_SHAPE, 512),),
        paged_d_shapes=frozenset({(512, 512), SM100_NATIVE_D576_SHAPE}),
        pack_gqa_partial_d_shapes=frozenset({SM100_NATIVE_D576_SHAPE}),
        thd_pack_gqa_d_shapes=frozenset({SM100_NATIVE_D576_SHAPE}),
        dense_only_d_shapes=frozenset(),
        mixed_fp8_kv_d_shapes=frozenset(),
        bias=False,
        kv_mask=False,
        score_max=False,
        score_sum_exp=False,
        cgas_by_d_shape=(),
        split_cgas_by_d_shape=(),
        tile_ns_by_d_shape=(),
        sched_policies_by_d_shape=(),
    )
    role_split = replace(
        base,
        implementation=_D512_ROLE_SPLIT,
        d_shapes=frozenset({(512, 512)}),
        tile_ms=frozenset({128}),
        cgas=frozenset({4}),
        pack_gqa_partial_d_shapes=None,
        thd_pack_gqa_d_shapes=frozenset(),
        sm_carveout_mode="persistent_thd",
    )
    two_by_two = replace(base, implementation=_D512_TWO_BY_TWO, tile_ms=frozenset({64}), cgas=frozenset({2, 4}), sm_carveout_mode="persistent_thd")
    return (
        EngineSpec(
            _D512_ROLE_SPLIT,
            role_split,
            partial(role_split_host.lower, lower_impl=lower_dsl_prefill, knob_type=SdpaFwdKnobs),
            packed_hn_stats_override=role_split_host.PACKED_HN_STATS_OVERRIDE,
        ),
        EngineSpec(
            _D512_TWO_BY_TWO,
            two_by_two,
            partial(two_by_two_host.lower, lower_impl=lower_dsl_prefill, knob_type=SdpaFwdKnobs),
            packed_hn_stats_override=two_by_two_host.PACKED_HN_STATS_OVERRIDE,
        ),
    )


def _sm100_d256_specs():
    """Two explicit main implementations; common graph support stays shared."""
    from .kernels.sm100.d256_f16_lookahead import host as lookahead_host
    from .kernels.sm100.d256_f16_swap_ab.host import lower as lower_swap_ab

    base = replace(
        _sm100_spec().capabilities,
        delegated_exact=frozenset(),
        delegated_envelope=False,
        d_shapes=frozenset({(256, 256)}),
        d_pad_multiple=8,
        d_envelope_floors=(),
        paged_d_shapes=frozenset({(256, 256)}),
        pack_gqa_partial_d_shapes=frozenset({(256, 256)}),
        # Nonpaged THD packing was not admitted for exact D256. Its paged
        # packed-split contract is checked separately by the shared support.
        thd_pack_gqa_d_shapes=frozenset(),
        dense_only_d_shapes=frozenset(),
        mixed_fp8_kv_d_shapes=frozenset(),
        bias=False,
        kv_mask=False,
        score_max=False,
        score_sum_exp=False,
        cgas_by_d_shape=(),
        split_cgas_by_d_shape=(),
        tile_ns_by_d_shape=(),
        sched_policies_by_d_shape=(),
    )
    # The lookahead body carries the bias and the per-key kv_mask (dense, unsplit, unpaged, non-PackGQA, ungated).
    lookahead = replace(
        base,
        implementation=_D256_LOOKAHEAD,
        cgas=frozenset({2}),
        tile_ms=frozenset({128}),
        bias=True,
        kv_mask=True,
        # FP8 K/V widened in the load and store warps; dense, unpacked, unsplit queries outside the batch-invariant class.
        mixed_fp8_kv_d_shapes=frozenset({(256, 256)}),
        device_scale=True,
        sm_carveout_mode="persistent_thd",
    )
    swap_ab = replace(
        base,
        implementation=_D256_SWAP_AB,
        # D192 / V128 rides the D256 envelope at its real widths (swap_ab.d192_decline holds its domain).
        d_shapes=frozenset({(128, 128), (192, 128), (256, 256), (512, 512)}),
        paged_d_shapes=frozenset({(128, 128), (192, 128), (256, 256), (512, 512)}),
        thd=False,
        thd_padded_stats=False,
        cgas=frozenset({1}),
        tile_ms=frozenset({16, 32}),
        sched_policies=frozenset({SCHED_NATURAL}),
        pack_gqa_partial_d_shapes=None,
        pack_gqa_requires_divisible=False,
        # The split decode tile's in-launch reduction; the plans it serves are the swap-AB contract's own
        # (d256_f16_swap_ab.contract.cluster_reduce_decline, read by mismatch()).
        cluster_reduces=frozenset({False, True}),
        # The gather stage (kernels/_load_stage.py) loads pages smaller than one TMA box.
        small_pages=frozenset({1, 2, 4}),
    )
    # The swap-AB decode placement of the SM100 batch-invariant class: exact D64 / D128 (both on the 128-wide envelope) or
    # D256 over paged K/V, dense queries, at most eight live rows; _sm100_bi_swap_owner.mismatch holds the rest.
    bi_shapes = frozenset({(64, 64), (128, 128), (256, 256)})
    bi_swap = replace(
        swap_ab,
        implementation=_sm100_bi_swap_owner.NAME,
        d_shapes=bi_shapes,
        paged_d_shapes=bi_shapes,
        split_d_shapes=bi_shapes,
        tile_ms=frozenset({16, 32}),  # 32: FP8 K/V at D256 past 16 live rows (the placement picks the width)
        # CLUSTER_K_REDUCE: the class's in-launch fold (contract.bi_cluster_fold_decline is its domain).
        cluster_reduces=frozenset({False, True}),
        zero_scale=False,  # the class needs a positive scale
        batch_invariant=True,
        dynamic_scale=False,  # batch-invariant rows keep a build-time attn_scale
        key_mask=True,
        # The gather stage (kernels/_load_stage.py) loads pages smaller than one TMA box.
        small_pages=frozenset({1, 2, 4}),
        # FP8 and NVFP4 K/V at D256 widened exactly by the converter warps, with per-tensor descales (descale_v multiplies O
        # before its rounding) or, over FP8, per-(token, KV head) scales (each softmax lane loads its key's), pages of 1 / 2 / 4
        # keys copied by the TMA warp into the raw slots; _sm100_bi_swap_owner.mismatch declines key_mask.
        mixed_fp8_kv_d_shapes=frozenset({(256, 256)}),
        nvfp4_kv_d_shapes=frozenset({(256, 256)}),
        kv_descales=frozenset({"tensor", "token_head"}),
    )
    # The class's D256 placement on the lookahead pair over dense, THD or paged layouts: fused, or under dense queries one
    # absolute chunk per CTA pair (KV_CHUNK_SPLIT); _sm100_bi_lookahead_owner.mismatch holds the rest.
    bi_lookahead = replace(
        lookahead,
        implementation=_sm100_bi_lookahead_owner.NAME,
        small_pages=frozenset({1, 2, 4}),
        split_kv_supported=True,
        split_d_shapes=frozenset({(256, 256)}),
        zero_scale=False,  # the class needs a positive scale
        bias=False,  # the class's fold carries neither the bias nor the per-key kv_mask
        kv_mask=False,
        batch_invariant=True,
        dynamic_scale=False,  # batch-invariant rows keep a build-time attn_scale
        device_scale=False,
        # FP8 and NVFP4 K/V widened exactly in the load and store warps, with per-tensor descales (descale_v multiplies O
        # before its rounding) or, over FP8 K/V on dense or paged K/V, per-(token, KV head) ones.
        mixed_fp8_kv_d_shapes=frozenset({(256, 256)}),
        nvfp4_kv_d_shapes=frozenset({(256, 256)}),
        kv_descales=frozenset({"tensor", "token_head"}),
        ragged_kv_descales=frozenset({"token_head", "block"}),
        # The per-row key mask over half K/V, under dense, padded or THD queries.
        key_mask=True,
        key_mask_thd=True,
    )
    return (
        EngineSpec(
            _D256_LOOKAHEAD,
            lookahead,
            partial(lookahead_host.lower, lower_impl=lower_dsl_prefill, knob_type=SdpaFwdKnobs),
            packed_hn_stats_override=lookahead_host.PACKED_HN_STATS_OVERRIDE,
        ),
        EngineSpec(_D256_SWAP_AB, swap_ab, lower_swap_ab),
        EngineSpec(_sm100_bi_swap_owner.NAME, bi_swap, partial(_sm100_bi_swap_owner.lower, lower_impl=lower_dsl_prefill, knob_type=SdpaFwdKnobs)),
        EngineSpec(
            _sm100_bi_lookahead_owner.NAME,
            bi_lookahead,
            partial(_sm100_bi_lookahead_owner.lower, lower_impl=lower_dsl_prefill, knob_type=SdpaFwdKnobs),
            packed_hn_stats_override=lookahead_host.PACKED_HN_STATS_OVERRIDE,
        ),
    )


def _sm107_spec() -> EngineSpec:
    """f16/bf16 Rubin (SM107) engine — the per-arch-line sibling of
    ``sdpa_fwd_prefill_sm100``, which stops at cc 10.6.

    The lowerings diverge enough to need their own row rather than a widened
    SM100 one: the Rubin kernels build **version-1 tcgen05 SMEM descriptors**
    (a version-0 descriptor addresses only 256 KiB, and Rubin's 327 KiB budget
    puts the d512 flavor's P ring at exactly that boundary).  The f16 line
    carries all four SM100 flavors, d192xd128 included
    (``sm107/d192_f16_multi_q/kernel.py`` — the d128 body with ``make_cfg_d192``);
    the QUANTIZED Rubin rows are the ones that ship a strict subset.

    Every capability below was MEASURED on Rubin (`w2u1g-lc-0030`) against an
    explicit fp32 reference, not inherited from the SM100 row:

    - causal / bottom-right / right-band / SWA: validated on all three flavors,
      cos = 1.000000. ``window_right`` is load-bearing rather than decorative —
      ``bounds_for_tile`` already trims KV *tiles* by it, so a right-banded
      graph is silently wrong unless the element-level mask gets it too.
    - padded: per-batch ``seq_len_kv``, deliberately ragged and NOT tile
      aligned, so a tail tile is partly masked.
    - sink, and GQA 4:1.

    Deliberately NOT claimed, each because the kernels lack the machinery
    rather than because it went untested:

    - ``thd``: SERVED on EVERY f16 flavor as of 2026-09-09.  All four bodies were
      moved onto the FROST THD contract -- the 14-arg setup helper, the 4B+4
      metadata the SHARED decode already read (the two had disagreed, which is
      why ``compile()`` used to raise), the persistent claim-counter scheduler,
      the dead-unit O-store guard, and the packed-total-clamped runtime K/V
      descriptors that keep a NaN capacity tail out of BMM2.
    - ``split_kv_supported``: dense d128 and d192x128 use FP32 partials and
      the shared combine. Bounded D128 THD and nonpaged D192 THD
      also use the shared single-CTA packed partials. Half dense sink splits fold the
      sink once in the combine; nonpaged THD sink splits stay declined.
      On d256 the split is the decode tile's (dense or paged, packed or not:
      fp32 partials into the split-major workspace the shared combine reduces)
      and the paged THD packed split; native half dense unpacked prefill also
      writes FP32 partials and uses the same workspace combine.
    - ``pack_gqas``: D128 dense CGA2 and unsplit nonpaged THD use native SM107 prefill. Dense CGA1 uses the
      shared decode tile; D128 paged/nonpaged split THD and D256 paged unsplit THD use the shared half pipeline.
      Existing packing admission still excludes the pre-folded scale;
      d256 also packs on the decode tile (``pack_gqa_d_shapes`` carries (256, 256) for both routes --
      on the tile the WHOLE group, dense or paged, whatever tile_m; the dense d256 prefill kernel
      runs unpacked, so ``mismatch`` declines a packed dense d256 graph the tile does not serve).
    - ``paged_kv``: D128/D256 half THD -- with or without an attention sink (the
      per-row epilogue fold; a keyless row stores O := 0 / LSE := sink) -- uses the
      shared Blackwell paged pipeline, compiled natively for SM107. The D128 paged THD
      Q>1 sink split uses its sink-aware packed combine; dense D256 decode sink
      splits use the shared dense combine. Other THD sink splits stay declined.
      Dense (non-THD) paged queries stay declined EXCEPT a DECODE-shaped half d256 graph
      (dense Q, ``S_q x G`` packed rows within the tile's routed envelope -- 16 rows, or the
      32-column tile in up to two token units for a packed MTP step -- sink or not), which
      rides the d256 decode tile ``sm107/d256_f16_swap_ab/kernel.py`` instead
      (``d256_decode_tile_selected``), which walks the block table itself.
    - ``decode``: stated, not inherited -- ``S_q == 1`` is served on every
      flavor, and on d256 it is the decode tile above (the swap-AB body ported
      from ``sm100/d256_f16_swap_ab/kernel.py``), with the SM100 tile's whole-group
      PackGQA (24/2: 12 live rows + 4 zero tail rows per unit) and dense / paged
      split-KV -- validated on cc 10.7 against the fp32 reference, paged == dense
      bitwise, packed == unpacked bitwise, split == unsplit within a derived
      budget (one output ulp plus twice the half-precision P quantization term,
      both paths quantizing P independently; test_sdpa_fwd_decode_d256_sm107.py).
      A GATED decode-shaped graph (the ``mul(O_v, sigmoid(G))`` tail) rides the
      tile when its plan SPLITS: the tile has no gate seams, so the split combine
      applies the gate to the fp32 merged value (``sm100/split_combine`` gate=True,
      the fused kernels' arithmetic, one rounding) -- dense or paged, packed or not;
      unsplit, the d256 prefill kernel's fused epilogue serves it as before
      (``d256_decode_tile_selected(..., split_kv)``).
    - ``softmax_precisions``: FLOAT only -- the half kernels run the f32 exponent
      (the f16x2 arm is a quantized-kernel specialization).
    - ``attn_scale_prefolded_d_shapes``: every half prefill body carries the
      pre-folded-scale arm (raw running max, plain subtract shift); the paged
      bodies, the single-CTA THD legs and the shared dense D128 legs (decode
      tile, dense PackGQA) apply the scale in-kernel and decline.

    D32/D64 use native small tiles for the dense feature set. D64 also serves
    exact-D64 nonpaged THD and dense/THD PackGQA at CGA1/CGA2. Smaller aligned
    dense packed heads use the D64 envelope. Every requested extra leg must
    fit native_legs_by_d_shape; split, paged, score-output and pre-folded-scale
    graphs retain the next covering flavor and its admission checks.
    """
    return EngineSpec(
        name="sdpa_fwd_prefill_sm107",
        capabilities=Capabilities(
            layouts=frozenset({"bshd", "dense_flex"}),
            sm_lo=_RUBIN[0],
            sm_hi=_RUBIN[1],
            delegated_exact=frozenset(((10, 7), shape) for shape in _sm107_shared_half.SHAPES | {(512, 512), (576, 512)}),
            delegated_envelope=True,
            phase="prefill",
            # Every f16 flavor has a Rubin module -- api_dsl._SM107_KERNEL_FILES
            # is the other half of this claim, and _pick_flavor lands a d=192
            # graph on the NATIVE kernel rather than the d256 envelope.  The two
            # small shapes are the d128 file's 32- and 64-wide tiles.
            d_shapes=frozenset({(128, 128), (192, 128), (256, 256), (512, 512), SM100_NATIVE_D576_SHAPE}) | SM107_F16_SMALL_D_SHAPES,
            d_envelope_floors=((SM100_NATIVE_D576_SHAPE, 512),),
            dtypes=frozenset({cudnn.data_type.HALF, cudnn.data_type.BFLOAT16}),
            mixed_fp8_kv_d_shapes=frozenset({(64, 64), (128, 128), (256, 256), (512, 512)}),
            causal=True,
            bottom_right=True,
            right_band_widening=True,
            swa=True,
            padded=True,
            sink=True,
            stats=True,
            stats_log2=True,
            # The LSE store is const_expr'd out on a None lse_tensor, and
            # compile(has_lse=False) binds no dummy buffer at any level -- so a
            # stats-less graph reports get_workspace_size() == 0.
            lse_optional=True,
            # Ragged S_kv with an uncovered tail: the adapter compiles the
            # padded mask against the scalar S_kv (kv_tail_mask, #1425).  It is
            # REQUIRED, not an optimization: at MASK_FLAGS == 0 the kernel's
            # kv_right is a floor division and would drop the tail tile.
            skv_tail_via_padding=True,
            # SM107_F16_THD_SHAPES is the single definition, shared with the
            # standalone adapter's gate so the two cannot drift (rule 8b').  It
            # covers the native D64 and larger f16 flavors. D32 remains dense;
            # D64 THD splits require the single-CTA N128 body.
            thd=True,
            thd_padded_stats=True,
            padded_stats=True,
            thd_d_shapes=SM107_F16_THD_SHAPES,
            cu_seq_len=True,
            paged_kv=True,
            paged_d_shapes=frozenset({(64, 64), (128, 128), (192, 128), (256, 256), (512, 512), SM100_NATIVE_D576_SHAPE}),
            decode=True,  # stated, not inherited: S_q == 1 is served; on d256 by the decode tile (see the docstring)
            # FLOAT only: the half kernels run the f32 exponent (a HALF request declines here, never
            # in the adapter); the pre-folded scale is a neutral arm of every half prefill body.
            softmax_precisions=frozenset({cudnn.data_type.FLOAT}),
            attn_scale_prefolded_d_shapes=frozenset({(128, 128), (192, 128), (256, 256), (512, 512), SM100_NATIVE_D576_SHAPE}),
            pack_gqas=frozenset({False, True}),
            # (256, 256) = the d256 DECODE tile's whole-group packing (dense or paged, whatever tile_m) and the
            # paged THD d256 prefill's PackGQA (CGA2, unsplit); mismatch declines a packed dense d256 graph the
            # tile does not serve (the dense d256 prefill kernel runs unpacked).
            pack_gqa_d_shapes=frozenset({(64, 64), (128, 128), (192, 128), (256, 256), (512, 512), SM100_NATIVE_D576_SHAPE}),
            # Native D64 packs gcd(G,128); D512 2x2 tiles pack gcd(G,64).
            # Wide half THD remains declined; dense paging uses the native 2x2 body.
            pack_gqa_partial_d_shapes=frozenset({(64, 64), (192, 128), (512, 512), SM100_NATIVE_D576_SHAPE}),
            thd_pack_gqa_d_shapes=frozenset({(64, 64), (128, 128), (192, 128), (256, 256)}),
            split_kv_supported=True,
            # (256, 256) = native dense unpacked prefill, paged THD packed split and dense / paged decode split.
            split_d_shapes=frozenset({(64, 64), (128, 128), (192, 128), (256, 256), (512, 512), SM100_NATIVE_D576_SHAPE}),
            # NATURAL row-wide; LPT advertised PER D-SHAPE for what is validated.
            #
            # The old note here said the ported decode "does not honor
            # SCHED_LPT". The cause was narrower than that: every SM100 kernel
            # calls `make_sdpa_helpers(CFG, lpt_q_tiles_in_cga_units=True)` and
            # the SM107 port omitted the argument on 9 of 11 flavors. Without
            # it the LPT linearization walks a row range CTA_MMA times too
            # large, no tile is ever claimed, and the kernel writes NOTHING --
            # cosine 0.0000, which reads like a dead kernel rather than a
            # scheduling bug. The two flavors that kept it (d128 FP8, d192 FP8)
            # are exactly the ones previously described as working.
            #
            # Restored on every 2-CTA SM107 flavor. It is a NO-OP under
            # SCHED_NATURAL -- that decode branch never reads q_tiles -- so the
            # shipped path is unchanged.
            #
            # Validated on d256 f16: cos 1.0000 at n_kv 2/3/4/8, dense AND
            # causal. Measured causal SOL on Rubin at S=4096/8192/32768:
            # 53.0/71.1/76.7% under NATURAL -> 62.6/79.3/77.5% under LPT
            # (+18.2/+11.6/+1.1%), recovering 40%/51%/29% of the causal-vs-dense
            # gap; dense itself is neutral. The decay with S is the signature of
            # scheduler imbalance, which is what LPT exists to fix.
            #
            # D128 is also qualified through dense and live-length THD
            # capture/replay, including the shared paged PackGQA pipeline.
            # D192 also supports LPT through dense, ragged and paged replay.
            # D512 remains unqualified: its cga4x1 roles use a different
            # scheduler shape.
            # SCHED_LPT_L2 is claimed by NO f16 flavor -- its decode
            # needs `qh_per_kh` and `seqlen_kv` at every call site, which the
            # f16 kernels do not pass (the d128 / d192x128 FP8 and MXFP8
            # kernels do; see those rows), so it raises rather than
            # miscomputes. Both are follow-ups.
            sched_policies=frozenset({SCHED_NATURAL}),
            sched_policies_by_d_shape=(
                ((64, 64), frozenset({SCHED_NATURAL, SCHED_LPT})),
                ((128, 128), frozenset({SCHED_NATURAL, SCHED_LPT})),
                ((192, 128), frozenset({SCHED_NATURAL, SCHED_LPT})),
                ((256, 256), frozenset({SCHED_NATURAL, SCHED_LPT})),
            ),
            warp_spec_cfgs=frozenset({0, 1}),
            tile_ms=frozenset({128}),
            tile_ns=frozenset({128}),
            cgas=frozenset({2}),
            # (128, 128) half carries two tiles behind TILE_CGA_M on cc 10.7 as on the SM100 row: cga2 = the Rubin prefill
            # pipeline (sm107/d128_f16_multi_q/kernel.py; a packed set runs the shared SM100 prefill body), cga1 = the shared 128-row
            # decode tile (sm100/d128_f16_single_q/kernel.py compiled for cc 10.7, issue #1472).  Dense graphs only: effective_cgas
            # keeps THD, dense paged and the pre-folded scale on cga2.  A split rides either width (no split_cgas entry).
            # The small tiles run at the widths their bodies are validated at (one constant with the config factory, which
            # refuses any other): cga1 for both -- the narrow slabs need no collective MMA to halve K/V, and a 512-row
            # cga2 cluster wastes 25-50 % of its Q rows at the S = 256-384 crops these tiles exist for; d64 also admits
            # cga2 (its per-CTA V operand is the 64-byte atom the SM100 d64 cga2 build runs).
            cgas_by_d_shape=(((128, 128), frozenset({1, 2})),) + tuple((shape, SM107_SMALL_D_CGAS[shape]) for shape in sorted(SM107_SMALL_D_CGAS)),
            # Fused epilogue gate (O := O * sigmoid(G)) on the d256 kernel,
            # f16 AND bf16 (G in Q's dtype).  EXACT (256, 256) only -- the
            # gate tile does not ride the head-dim envelope.  The standalone
            # adapter's twin reads the same constant (rule 8b').  On the d256
            # decode tile's split the gate is applied by the combine instead
            # (d256_decode_tile_selected's split_kv arm; the same claim).
            epilogue_gate=True,
            epilogue_gate_d_shapes=SM107_EPILOGUE_GATE_SHAPES,
            # Score side outputs (score_max / score_sum_exp): the Rubin d128 f16/bf16 prefill kernel
            # stores them from its correction epilogue (dense / unsplit / unpaged); the other flavors
            # decline until their files carry the store (the set is the claim, rule 8b').  A d <= 64
            # graph with the outputs selects the d128 flavor (dense_only_d_shapes below), as before
            # the small tiles.
            score_max=True,
            score_sum_exp=True,
            score_stats_d_shapes=SM107_SCORE_STATS_SHAPES,
            # D32 remains dense-only; D64 carries the extra legs shared with
            # standalone flavor selection. Unsupported combinations retain
            # their covering flavor rather than silently changing semantics.
            dense_only_d_shapes=frozenset({(32, 32)}),
            native_legs_by_d_shape=(((64, 64), _config_sm107.SM107_SMALL_D_NATIVE_LEGS[(64, 64)]),),
            # Additive bias + per-key mask on the small tiles as a RESIDENT SMEM row-block
            # (the d128 file at BIAS_MODE = 1 / KV_MASK_FORM = 1 / 2 / 3): bias [1|B, 1|H_q, 1|S_q, S_kv] in
            # the io dtype, kv_mask [1|B, 1, 1, S_kv] BOOLEAN (the bit word) or an ADDITIVE vector in
            # the io dtype / fp32 (folded pre-scale like the bias; S_kv % 8 == 0, 16-byte strides; the fp32
            # vector WITH a bias at TILE_N 64 only -- the heuristics' pick for that form, a requested 128 a
            # typed decline: its rendering spills, config_sm107.SM107_FP32_VECTOR_WITH_BIAS_TILE_N);
            # dense / unsplit / unpaged / no score outputs; a BIAS as the RESIDENT block up to what the
            # carveout holds beside the operands (3 tiles = 384 at the 32-wide tile, 1 / 2 tiles = 128 / 256 at
            # the 64-wide one at cga 1 / 2; the (n, n+1) pair item's 128-row block 768 / 384 --
            # config_sm107.sm107_bias_resident_s_kv_max at the default TILE_N 128, the budget every plan is
            # asked at) and above it as the STREAMED ring (BIAS_MODE = 2: one bias tile per kv tile through a
            # 2- / 3-stage ring, any S_kv -- config_sm107.sm107_bias_mode_pick; the one-batch-entry item at the
            # 64-wide tile's cga1 has no ring and takes cga2); the shapes = SM107_BIAS_D_SHAPES, the d128 tile has
            # no spare for either form; the kv_mask alone at any S_kv.  The adapter's check_support is the twin
            # (rule 8b').
            bias=True,
            bias_d_shapes=SM107_BIAS_D_SHAPES,
            bias_io_dtype_only=True,
            kv_mask=True,
            kv_mask_dtypes=frozenset({cudnn.data_type.BOOLEAN, cudnn.data_type.HALF, cudnn.data_type.BFLOAT16, cudnn.data_type.FLOAT}),
            # The small tiles render TILE_N 64 as well as 128 (the TILE_N knob; the heuristics' default stays
            # 128 = min(tile_ns)); the d128 rendering of the same file keeps 128.
            tile_ns_by_d_shape=SM107_TILE_NS_BY_D_SHAPE,
        ),
        packed_hn_stats_override=True,
        lower=partial(lower_dsl_prefill, api_type=_SM100),
    )


def _sm107_half_specs():
    """Five native bodies plus two architecture contracts for shared bodies."""
    from .kernels.sm107.d128_f16_multi_q import host as multi_q_host
    from .kernels.sm107.small_f16_batch_pair import host as pair_host
    from .kernels.sm107.d192_f16_multi_q import host as d192_host
    from .kernels.sm107.d256_f16_lookahead import host as lookahead_host
    from .kernels.sm107.d256_f16_swap_ab import host as swap_ab_host
    from .kernels.sm107.shared_f16_single_q import host as shared_single_q_host
    from .kernels.sm107.shared_d256_f16_lookahead import host as shared_lookahead_host

    # The legacy policy owns the legal width envelopes and common features.
    # Each local contract narrows that declaration to one fixed body. Keep
    # the original flavor pool so exact D32 can retain its D64/D128 envelope.
    base = replace(_sm107_spec().capabilities, delegated_exact=frozenset(), delegated_envelope=False, sm_hi=107, tile_ms_by_d_shape=())
    rows = (
        (_sm107_small_half.MULTI_Q, multi_q_host, frozenset({128})),
        (_sm107_small_half.BATCH_PAIR, pair_host, frozenset({128})),
        (_sm107_mid_half.D192, d192_host, frozenset({128})),
        (_sm107_mid_half.LOOKAHEAD, lookahead_host, frozenset({128})),
        (_sm107_mid_half.SWAP_AB, swap_ab_host, frozenset({16, 32, 64})),
        (_sm107_shared_half.SINGLE_Q, shared_single_q_host, frozenset({128})),
        (_sm107_shared_half.LOOKAHEAD, shared_lookahead_host, frozenset({128})),
    )
    body_shapes = {
        _sm107_small_half.BATCH_PAIR: frozenset({(32, 32), (64, 64)}),
        _sm107_mid_half.D192: frozenset({(192, 128)}),
        _sm107_mid_half.LOOKAHEAD: frozenset({(128, 128), (256, 256)}),
        _sm107_mid_half.SWAP_AB: frozenset({(256, 256)}),
        _sm107_shared_half.LOOKAHEAD: frozenset({(256, 256)}),
    }
    return tuple(
        EngineSpec(
            name,
            replace(
                base,
                implementation=name,
                tile_ms=tiles,
                d_shapes=body_shapes.get(name, frozenset({(32, 32), (64, 64), (128, 128), (192, 128)})),
                epilogue_gate=name in (_sm107_mid_half.LOOKAHEAD, _sm107_mid_half.SWAP_AB),
                epilogue_gate_d_shapes=(base.epilogue_gate_d_shapes if name in (_sm107_mid_half.LOOKAHEAD, _sm107_mid_half.SWAP_AB) else None),
                pack_gqa_requires_divisible=name not in _sm107_small_half.IMPLEMENTATIONS or _sm107_small_half.pack_gqa_requires_divisible(name),
                score_max=name == _sm107_small_half.MULTI_Q,
                score_sum_exp=name == _sm107_small_half.MULTI_Q,
                score_stats_d_shapes=base.score_stats_d_shapes if name == _sm107_small_half.MULTI_Q else None,
                split_kv_supported=name != _sm107_small_half.BATCH_PAIR,
                # The native multi-Q and D256 lookahead bodies derive a device-resident attn_scale's sign per role; the shared SM100
                # single-Q and D256 lookahead bodies read one at any sign too.
                device_scale=name in (_sm107_small_half.MULTI_Q, _sm107_mid_half.LOOKAHEAD, _sm107_shared_half.SINGLE_Q, _sm107_shared_half.LOOKAHEAD),
                **({"d_pad_multiple": 8, "d_envelope_floors": ()} if name in body_shapes else {}),
            ),
            partial(
                host.lower,
                lower_impl=lower_dsl_prefill,
                knob_type=SdpaFwdKnobs,
                **({"shape_of": _selected_d_shape} if name in _sm107_small_half.IMPLEMENTATIONS else {}),
            ),
            packed_hn_stats_override=host.PACKED_HN_STATS_OVERRIDE,
        )
        for name, host, tiles in rows
    )


def _sm107_bi_spec():
    """The Rubin batch-invariant class: the SM100 class on the shared single-Q body, over the same layouts as SM100's row;
    _sm107_bi_owner.mismatch holds the rest."""
    from .kernels.sm107.shared_f16_single_q import host as shared_single_q_host

    shared = next(spec.capabilities for spec in _sm107_half_specs() if spec.name == _sm107_shared_half.SINGLE_Q)
    bi_shapes = frozenset({(64, 64), (128, 128)})
    bi = replace(
        shared,
        implementation=_sm107_bi_owner.NAME,
        d_shapes=bi_shapes,
        d_pad_multiple=0,  # exact D64 and D128, no envelope
        # The SM100 body's low-bit K/V paths, widened exactly into the half KV ring: FP8 with per-tensor or
        # per-(token, KV head) descales, and NVFP4 with its block scales.
        mixed_fp8_kv_d_shapes=bi_shapes,
        nvfp4_kv_d_shapes=bi_shapes,
        kv_descales=frozenset({"tensor", "token_head"}),
        ragged_kv_descales=frozenset({"token_head"}),
        # The shared body's bias / KV-mask arms are excluded by its own owner, keyed on its name; the class has neither.
        bias=False,
        kv_mask=False,
        score_max=False,
        score_sum_exp=False,
        paged_d_shapes=bi_shapes,
        split_d_shapes=bi_shapes,
        pack_gqa_d_shapes=bi_shapes,
        thd_pack_gqa_d_shapes=bi_shapes,
        zero_scale=False,  # the class needs a positive scale
        batch_invariant=True,
        dynamic_scale=False,  # batch-invariant rows keep a build-time attn_scale
        device_scale=False,
        key_mask=True,
        key_mask_thd=True,
        # The TMA-LDG warp gathers pages below one TMA box with cp.async (D64 / D128, FP16 / BF16 K/V).
        small_pages=frozenset({1, 2, 4}),
    )
    return EngineSpec(
        _sm107_bi_owner.NAME,
        bi,
        partial(_sm107_bi_owner.lower, lower_impl=lower_dsl_prefill, knob_type=SdpaFwdKnobs),
        packed_hn_stats_override=shared_single_q_host.PACKED_HN_STATS_OVERRIDE,
    )


def _sm107_bi_lookahead_spec():
    """The Rubin class's D256 placement: SM100's lookahead placement on the shared lookahead body, over dense, THD or paged
    layouts, fused only; _sm107_bi_lookahead_owner.mismatch holds the rest."""
    from .kernels.sm100.d256_f16_lookahead import host as lookahead_host

    shared = next(spec.capabilities for spec in _sm107_half_specs() if spec.name == _sm107_shared_half.LOOKAHEAD)
    sm100 = next(spec.capabilities for spec in _sm100_d256_specs() if spec.name == _sm100_bi_lookahead_owner.NAME)
    bi = replace(
        shared,
        implementation=_sm107_bi_lookahead_owner.NAME,
        d_shapes=sm100.d_shapes,
        d_pad_multiple=0,  # exact D256, no envelope
        paged_d_shapes=sm100.paged_d_shapes,
        pack_gqa_d_shapes=sm100.pack_gqa_d_shapes,
        pack_gqa_partial_d_shapes=sm100.pack_gqa_partial_d_shapes,
        thd_pack_gqa_d_shapes=sm100.thd_pack_gqa_d_shapes,
        attn_scale_prefolded_d_shapes=sm100.attn_scale_prefolded_d_shapes,  # the SM100 body does not wire a pre-folded scale
        split_kv_supported=False,
        split_d_shapes=frozenset(),
        cgas=sm100.cgas,
        tile_ms=sm100.tile_ms,
        epilogue_gate=False,
        epilogue_gate_d_shapes=None,
        zero_scale=False,  # the class needs a positive scale
        bias=False,  # the class's fold carries neither the bias nor the per-key kv_mask
        kv_mask=False,
        score_max=False,
        score_sum_exp=False,
        batch_invariant=True,
        dynamic_scale=False,  # batch-invariant rows keep a build-time attn_scale
        device_scale=False,
        mixed_fp8_kv_d_shapes=sm100.mixed_fp8_kv_d_shapes,
        kv_descales=frozenset({"tensor"}),  # per-(token, KV head) scales at D256 stay SM100 / SM103
        # The SM107 row serves D256 key_mask on its swap-AB decode placement only.
        key_mask=False,
        key_mask_thd=False,
    )
    return EngineSpec(
        _sm107_bi_lookahead_owner.NAME,
        bi,
        partial(_sm107_bi_lookahead_owner.lower, lower_impl=lower_dsl_prefill, knob_type=SdpaFwdKnobs),
        packed_hn_stats_override=lookahead_host.PACKED_HN_STATS_OVERRIDE,
    )


def _sm107_shared_swap_spec():
    """Rubin half D64/D128 decode on the SM100 swap-AB body's 128-wide rendering (the body the Rubin batch-invariant class's
    swap-AB placement runs), dense or paged K/V; the owner's mismatch holds the rest."""
    rubin = dict(sm_lo=107, sm_hi=107, sm_extra=frozenset())
    sm100_swap = next(spec.capabilities for spec in _sm100_d256_specs() if spec.name == _D256_SWAP_AB)
    shapes = frozenset(_sm107_shared_swap_owner.D_SHAPES)
    caps = replace(
        sm100_swap,
        implementation=_sm107_shared_swap_owner.NAME,
        d_shapes=shapes,
        paged_d_shapes=shapes,
        tile_ms=frozenset({_sm107_shared_swap_owner.QUERY_TILE}),
        cluster_reduces=frozenset({False}),
        small_pages=frozenset(),
        mixed_fp8_kv_d_shapes=frozenset(),
        kv_descales=frozenset(),
        **rubin,
    )
    return EngineSpec(_sm107_shared_swap_owner.NAME, caps, partial(_sm107_shared_swap_owner.lower, lower_impl=lower_dsl_prefill, knob_type=SdpaFwdKnobs))


def _sm107_bi_decode_specs():
    """The Rubin class's decode placements: SM100's swap-AB and quadrant placements on the same bodies, with SM100's
    admission; the owners' mismatch holds the rest."""
    from .kernels.sm100.d128_f16_single_q import host as single_q_host

    rubin = dict(sm_lo=107, sm_hi=107, sm_extra=frozenset(), bi_classes=frozenset({"decode_optimized"}))
    sm100_swap = next(spec.capabilities for spec in _sm100_d256_specs() if spec.name == _sm100_bi_swap_owner.NAME)
    sm100_quad = next(spec.capabilities for spec in _sm100_d192_half_specs() if spec.name == _sm100_bi_quad_owner.NAME)
    return (
        EngineSpec(
            _sm107_bi_swap_owner.NAME,
            # Low-bit K/V at D256 runs the lookahead placement on SM107; this body's converter warps are verified on SM100 only.
            replace(
                sm100_swap,
                implementation=_sm107_bi_swap_owner.NAME,
                mixed_fp8_kv_d_shapes=frozenset(),
                nvfp4_kv_d_shapes=frozenset(),
                kv_descales=frozenset(),
                **rubin,
            ),
            partial(_sm107_bi_swap_owner.lower, lower_impl=lower_dsl_prefill, knob_type=SdpaFwdKnobs),
        ),
        EngineSpec(
            _sm107_bi_quad_owner.NAME,
            replace(sm100_quad, implementation=_sm107_bi_quad_owner.NAME, **rubin),
            partial(_sm107_bi_quad_owner.lower, lower_impl=lower_dsl_prefill, knob_type=SdpaFwdKnobs),
            packed_hn_stats_override=single_q_host.PACKED_HN_STATS_OVERRIDE,
        ),
    )


def _sm107_wide_half_specs():
    """Native Rubin wide-half owners; common graph semantics stay shared."""
    from .kernels.sm107.d512_f16_role_split import host as role_split_host
    from .kernels.sm107.d512_f16_2x2 import host as two_by_two_host

    base = replace(
        _sm107_spec().capabilities,
        delegated_exact=frozenset(),
        delegated_envelope=False,
        sm_hi=107,
        d_shapes=frozenset({(512, 512), (576, 512)}),
        d_pad_multiple=8,
        d_envelope_floors=((SM100_NATIVE_D576_SHAPE, 512),),
        paged_d_shapes=frozenset({(512, 512), (576, 512)}),
        mixed_fp8_kv_d_shapes=frozenset({(512, 512)}),
        pack_gqa_d_shapes=frozenset({(512, 512), (576, 512)}),
        pack_gqa_partial_d_shapes=frozenset({(512, 512), (576, 512)}),
        thd_d_shapes=frozenset({(512, 512)}),
        thd_pack_gqa_d_shapes=frozenset(),
        dense_only_d_shapes=frozenset(),
        native_legs_by_d_shape=(),
        epilogue_gate=False,
        epilogue_gate_d_shapes=None,
        bias=False,
        kv_mask=False,
        score_max=False,
        score_sum_exp=False,
        cgas_by_d_shape=(),
        split_cgas_by_d_shape=(),
        tile_ms_by_d_shape=(),
        tile_ns_by_d_shape=(),
        sched_policies_by_d_shape=(),
    )
    role_split = replace(
        base,
        implementation=_sm107_wide_half.ROLE_SPLIT,
        d_shapes=frozenset({(512, 512)}),
        tile_ms=frozenset({128}),
        cgas=frozenset({4}),
        paged_kv=False,
        mixed_fp8_kv_d_shapes=frozenset(),
        pack_gqas=frozenset({False}),
        pack_gqa_partial_d_shapes=None,
        split_kv_supported=False,
    )
    two_by_two = replace(base, implementation=_sm107_wide_half.TWO_BY_TWO, tile_ms=frozenset({64}), cgas=frozenset({2, 4}))
    return tuple(
        EngineSpec(
            caps.implementation,
            caps,
            partial(host.lower, lower_impl=lower_dsl_prefill, knob_type=SdpaFwdKnobs),
            packed_hn_stats_override=host.PACKED_HN_STATS_OVERRIDE,
        )
        for caps, host in ((role_split, role_split_host), (two_by_two, two_by_two_host))
    )


def _sm100_mxfp8_spec() -> EngineSpec:
    """Block-scale MXFP8 engine (E4M3/E5M2 + per-32-block E8M0 SF).

    THD/varlen on all four native shapes rides the shared packed lowering
    (write_thd_meta envelope design, issue #552; packed
    Q/K/V/O contract only). The SF tensors travel PACKED
    per-sequence-TILE-padded ([1, H, Σ_b ceil(S_b/128), SF_SMEM] tile sequences
    in cu_seqlens order — see prepared._bind_mxfp8_scales); the graph's declared
    SF dims stay the dense capacity, like the ragged Q/K/V storage.
    """

    return EngineSpec(
        name="sdpa_fwd_prefill_sm100_mxfp8",
        capabilities=Capabilities(
            layouts=frozenset({"bshd", "dense_flex"}),
            sm_lo=_BLACKWELL[0],
            sm_hi=106,  # no Rubin MXFP8 lowering
            phase="prefill",
            # Exact native shapes only (d_pad_multiple=0): the SF plumbing is
            # not audited for envelope zero-padding.
            # (64, 64): the native d64 leg of the d128 MXFP8 file (TemplateParams.d_flavor);
            # dense / unsplit / unpaged for now.
            d_shapes=frozenset({(64, 64), (128, 128), (192, 128), (256, 256), (512, 512)}),
            delegated_exact=frozenset((cc, shape) for cc in ((10, 0), (10, 3)) for shape in ((64, 64), (128, 128), (192, 128), (256, 256), (512, 512))),
            d_pad_multiple=0,
            thd_d_shapes=frozenset({(128, 128), (192, 128), (256, 256), (512, 512)}),
            split_d_shapes=frozenset({(128, 128), (192, 128), (256, 256), (512, 512)}),
            dtypes=frozenset({cudnn.data_type.FP8_E4M3, cudnn.data_type.FP8_E5M2}),
            out_dtypes=frozenset(
                {cudnn.data_type.HALF, cudnn.data_type.BFLOAT16, cudnn.data_type.FP8_E4M3, cudnn.data_type.FP8_E5M2, cudnn.data_type.FP4_E2M1}
            ),
            # Block-scaled O epilogues (FP4_E2M1 + E4M3/16, FP8_E4M3 + UE8M0/32) on
            # the d128 MXFP8 kernel; the adapter declines the wider flavors.
            o_block_scales=frozenset({0, 16, 32}),
            is_mxfp8=True,
            causal=True,
            bottom_right=True,
            right_band_widening=True,
            swa=True,
            padded=True,
            # Ragged S_kv with an uncovered tail: the adapter compiles the
            # padded mask against the scalar S_kv (kv_tail_mask, #1425).  The
            # SF tile count is already ceil(S_kv / 128) and the kernels
            # replace the fully padded V scale blocks of that tail tile.
            skv_tail_via_padding=True,
            sink=True,
            stats=True,
            stats_log2=True,
            lse_optional=True,
            thd=True,
            thd_padded_stats=True,
            padded_stats=True,
            cu_seq_len=True,
            # The SF pools page with K/V. mismatch() gates page_size % 128.
            paged_kv=True,
            paged_d_shapes=frozenset({(128, 128), (192, 128), (256, 256), (512, 512)}),
            sched_policies=frozenset({SCHED_NATURAL, SCHED_LPT, SCHED_LPT_L2}),
            tile_ms=frozenset({128}),
            tile_ns=frozenset({128}),
            cgas=frozenset({2}),
            cgas_by_d_shape=(
                ((64, 64), frozenset({1})),
                ((128, 128), frozenset({1, 2})),
                ((192, 128), frozenset({1, 2})),
                ((256, 256), frozenset({1})),
                ((512, 512), frozenset({1})),
            ),
            split_cgas_by_d_shape=(((192, 128), frozenset({2})),),
            # The split path also needs a half-precision O (mismatch's
            # facts x knobs gate).
            split_kv_supported=True,
            # PackGQA on the d128 flavor: the kernel gathers the packed tile's
            # per-row scale factors out of the group's F8_128x4 atoms (see
            # sm100/d128_mxfp8_multi_q/kernel.py); plain O, dense only -- mismatch() declines
            # the rest.  The other flavors keep the one-atom TMA path.
            pack_gqas=frozenset({False, True}),
            pack_gqa_d_shapes=frozenset({(128, 128)}),
            # sdpa_mxfp8(causal_exclude_own_block=32): keys j < 32 * floor(i / 32) on the
            # dense d128 body (TemplateParams.causal_exclude_own_block).
            causal_exclude_own_block_d_shapes=frozenset({(128, 128)}),
        ),
        lower=partial(lower_dsl_prefill, api_type=_SM100),
    )


def _sm100_fp8_spec(*, arch: str = "sm100") -> EngineSpec:
    """Per-tensor FP8 engine with scalar descales.

    One broad legacy row per ARCH LINE (``arch``: "sm100" = pre-Rubin Blackwell 100-106,
    "sm107" = Rubin line 107-119): the two lowerings genuinely diverge and a
    shared row could only describe their union with knob x arch notches.
    Exact SM100/SM103 D192/V128, D256 and D512 have explicit implementation owners. On the
    remaining legacy domain, the adapter picks the kernel flavor covering the graph. Each row declares
    exactly what its own kernels carry:

    - d_shapes: both rows pick among d128, d192xd128, d256, and d512 (the
      SM107 line carries all four per-tensor FP8 siblings; the SM100 row adds
      the native d64 leg), so a graph outside a row's set is ineligible at
      probe time instead of failing during lowering.
    - The ENVELOPE (d_pad_multiple=16, the TMA 16-byte global-stride rule at
      1 byte/elem): smaller head dims ride TMA zero-padding — exact in FP8,
      and the descales are scalars so no per-column plumbing is affected.
      THD keeps native dims (thd_d_shapes: the packed THD compile key
      carries no head-dim entries).
    - softmax_precisions: the f16x2 exponent arm lives in the cc 10.7 sibling
      kernels (every per-tensor FP8 flavor), so only that row admits HALF.
      FLOAT is the pipeline every flavor already runs.  The pre-folded scale is
      not served on per-tensor FP8: the kernels fold descale_q * descale_k into
      the softmax scale in-kernel.
    - thd_d_shapes: all SM100 native flavors carry the
      write_thd_meta THD leg; the SM107 row carries all four of its per-tensor
      FP8 siblings (config_sm107.SM107_FP8_THD_SHAPES: d128, d192xd128, d256
      and d512, on the FROST THD contract since 2026-09-09).
    - split_kv_supported / split_d_shapes: SM100 d64/d128, d192x128, d256
      and d512 wire SplitHelpers. D512 graph plans share the standalone
      FP32-partial/combine contract, including its dense head envelope.
    - sched_policies: both rows serve the full {NATURAL, LPT, LPT_L2} domain
      (issue #653) — the SM107 sibling threads qh_per_kh/seqlen_kv through
      every decode call site, which is what the shared LPT_L2 decode requires,
      so its remap is in lockstep with the SM100 twin (place() hands the
      adapter an explicit policy from this domain).

    Padding mask (per-batch ``seq_len_kv`` → KV-side masking) is supported: KV-only
    padding leaves every query row real, so each row's total_sum > 0 and the
    per-row softmax normalization stays well-defined — no
    fully-masked row can poison the global amax. THD/varlen rides the shared
    packed lowering on all SM100 native shapes (write_thd_meta envelope
    design, issue #552; packed Q/K/V/O contract only) and on every Rubin
    per-tensor FP8 sibling (SM107_FP8_THD_SHAPES: d128, d192xd128, d256, d512).
    """

    rubin_row = arch == "sm107"
    native_shapes = frozenset({(64, 64), (128, 128), (192, 128), (256, 256), (512, 512)})
    blackwell_shapes = native_shapes | {SM100_NATIVE_D576_SHAPE}
    return EngineSpec(
        name=f"sdpa_fwd_prefill_{arch}_fp8",
        capabilities=Capabilities(
            delegated_exact=(
                frozenset(((10, 7), shape) for shape in ((64, 64), (128, 128), (192, 128), (256, 256), (512, 512)))
                if rubin_row
                else frozenset((cc, shape) for cc in ((10, 0), (10, 3)) for shape in blackwell_shapes)
            ),
            delegated_envelope=True,
            layouts=frozenset({"bshd", "dense_flex"}),
            # Ranges, not the parts that exist today (see sm_lo above): the
            # split point is the Rubin line — 100-106 runs the SM100 modules,
            # 107-119 the SM107 sibling.
            sm_lo=_RUBIN[0] if rubin_row else _BLACKWELL[0],
            sm_hi=_RUBIN[1] if rubin_row else 106,
            phase="prefill",
            # Both architectures carry native D64 through their d128 FP8 body.
            # The record selects 64-wide K/O geometry, including packed/split plans.
            d_shapes=native_shapes if rubin_row else blackwell_shapes,
            d_pad_multiple=16,
            # The d512 flavor serves the (256, 512] band on BOTH head dims —
            # the range no smaller FP8 flavor reaches, at most 2x zero-padding.
            # Below that floor it declines rather than swallowing e.g. a d256
            # graph onto a kernel whose cga4x1 role-split geometry is tuned for
            # d = 512. D192x128 serves its 16-aligned dense head envelope:
            # Q/K and V descriptors retain the actual logical widths. On SM100,
            # a partial Q/K head uses rank-4 K TMA so storage slack zero-fills;
            # exact D192 retains the rank-5 chunk load. SM107 already uses rank-4.
            # D256 also preserves actual K/V widths, including paged SM100 pools;
            # SM100/SM103 partial heads use bounded rank-4 loads and exact heads
            # keep rank-5. Native SM107 uses rank-4 for both exact and partial heads.
            # Both architecture rows mirror api_dsl._SM100_FP8_ENVELOPE_FLOORS
            # so graph admission and prepared lowering agree.
            d_envelope_floors=(((512, 512), 256),) if rubin_row else (((512, 512), 256), (SM100_NATIVE_D576_SHAPE, 512)),
            # Both lines serve THD at every native flavor.  The Rubin arm keeps a
            # NAMED constant (shared with the standalone adapter's gate, rule 8b')
            # rather than collapsing to `d_shapes`, so a future partial arch line
            # stays expressible without reintroducing a boolean that cannot say it.
            thd_d_shapes=SM107_FP8_THD_SHAPES if rubin_row else frozenset({(128, 128), (192, 128), (256, 256), (512, 512)}),
            dtypes=frozenset({cudnn.data_type.FP8_E4M3, cudnn.data_type.FP8_E5M2}),
            out_dtypes=frozenset(
                {cudnn.data_type.HALF, cudnn.data_type.BFLOAT16, cudnn.data_type.FP8_E4M3, cudnn.data_type.FP8_E5M2, cudnn.data_type.FP4_E2M1}
            ),
            # Block-scaled O epilogues (FP4_E2M1 + E4M3/16, FP8_E4M3 + UE8M0/32):
            # the d128 flavor on both arch lines; the adapter declines the
            # wider flavors (config_sm100 backstop).
            o_block_scales=frozenset({0, 16, 32}),
            is_fp8=True,
            causal=True,
            bottom_right=True,
            right_band_widening=True,
            swa=True,
            padded=True,
            sink=True,
            stats=True,
            stats_log2=True,
            lse_optional=True,
            thd=True,
            thd_padded_stats=True,
            cu_seq_len=True,
            padded_stats=True,
            # SM100/103 page loaders use independent K/V block tables and pool
            # strides, including the shared D576/V512 MLA record. Dense Q,
            # scalar-scaled O, padding/causal/windows, sink and legal KV splits
            # compose with the loader. Native Rubin serves dense-Q D512 pools
            # through its role-split pipeline and dense-Q D64/D128/D192xD128/D256 pools through the multi-Q / single-Q bodies.
            # THD D512 and block-scaled O decline.
            paged_kv=True,
            paged_d_shapes=(
                frozenset({(64, 64), (128, 128), (192, 128), (256, 256), (512, 512)})
                if rubin_row
                else frozenset({(64, 64), (128, 128), (192, 128), (256, 256), (512, 512), SM100_NATIVE_D576_SHAPE})
            ),
            # Multi-wave launches are served: the former single_wave_only gate
            # (wrong O past one wave) was removed after the kernel's TMEM stats
            # race was fixed with the mb_stats_read barrier (verified on the
            # gated 132/192/200-cluster repros, 3x each).
            skv_tail_via_padding=True,
            # LPT/LPT_L2 remap is in lockstep with the SM100 sibling (issue
            # #653): every decode call site threads qh_per_kh/seqlen_kv, which
            # is what the shared _common_blackwell LPT_L2 decode demands.  The L2
            # figure the remap blocks against (CFG.L2_SIZE_MIB) is a tuning
            # hint for the grouping, not a chip capacity, so the SM100 number
            # carries to Rubin unchanged.
            # LPT_L2 needs qh_per_kh + seqlen_kv threaded through EVERY decode
            # call site (_common_blackwell._decode_initial raises otherwise).  On the
            # Rubin line only the shipped d128 kernel does that -- d256 and d512
            # have 0/10 sites threaded -- so the row cannot claim the policy for
            # the flavors it now serves.  Heuristics derives its proposals from
            # this domain (heuristics.py:329), so narrowing means those graphs
            # get LPT instead of going unserved: a scheduling trade, not a
            # correctness one.  Re-widen once the args are threaded everywhere.
            # Rubin: NATURAL row-wide, with LPT advertised per-d-shape for the
            # flavors that have been validated under it.
            #
            # The ROOT CAUSE of "the ported kernels do not honor LPT" was a
            # dropped argument, not an incorrect decode: every SM100 kernel calls
            # `make_sdpa_helpers(CFG, lpt_q_tiles_in_cga_units=True)` and the
            # SM107 port omitted it on 9 of 11 flavors. Without it the LPT
            # linearization walks a row range CTA_MMA times too large, no tile
            # is claimed, and the kernel writes NOTHING (cosine 0.0000). The two
            # flavors that kept it -- d128 FP8 and d192 FP8 -- are exactly the
            # ones this comment used to single out as working.
            #
            # Restored on every 2-CTA SM107 flavor; it is a no-op under
            # SCHED_NATURAL, so the shipped path is unchanged (SM107 suite 56
            # passed, block suite 89 passed). Validated under LPT on d256 f16:
            # cos 1.0000 at n_kv 2/3/4/8, dense AND causal. Measured causal SOL
            # on Rubin, S=4096/8192/32768: 53.0/71.1/76.7% NATURAL ->
            # 62.6/79.3/77.5% LPT (+18.2/+11.6/+1.1%); dense is neutral.
            #
            # d512 (cga4x1 role-split) is deliberately untouched: different
            # scheduler shape, and the old NaN report there is unexplained.
            #
            # SCHED_LPT_L2 is claimed PER FLAVOR too, and only where the kernel
            # threads `qh_per_kh` / `seqlen_kv` into every decode call site --
            # the LPT_L2 cost model's inputs, which the shared decode raises
            # without at trace time.  The d128 and d192x128 kernels do (through
            # make_split_helpers); the d256 and d512 kernels do not.
            #
            # The "KNOWN COST" this note used to carry -- that the d128 FP8
            # kernel honours LPT but loses the plan because sched_policies is
            # row-wide -- is what `sched_policies_by_d_shape` below now fixes.
            # d128 FP8 is not listed yet for the tolerance reason given there.
            sched_policies=(frozenset({SCHED_NATURAL}) if rubin_row else frozenset({SCHED_NATURAL, SCHED_LPT, SCHED_LPT_L2})),
            # Rubin: LPT is claimed PER FLAVOR, like the f16 row (`_sm107_spec`).
            # `lpt_q_tiles_in_cga_units=True` is restored on every 2-CTA SM107 FP8
            # kernel (#1001).  VALIDATED under LPT on Rubin (2026-09-11), standalone
            # adapter, E4M3 per-tensor scales, bf16 O, causal + dense + padded,
            # (B, S) in {(1,256), (2,1000), (1,4096)}, against the fp64
            # kernel-mirroring `fp8_ref.compute_ref`:
            #   (256, 256): max|O-ref| 0.0078 causal / <= 0.0019 dense (tol 0.075)
            #   (192, 128): max|O-ref| 0.0397 causal / <= 0.0060 dense (tol 0.04)
            # and on BOTH, O and LSE under LPT are BIT-IDENTICAL to NATURAL (the
            # scheduler reorders whole (batch, head, q-tile) work items; each
            # tile's KV loop is unchanged), sentinel 0, two-launch 0.  Perf node,
            # d256 causal H32/2, LPT vs NATURAL launch-interleaved: +5.2/+5.9/
            # +5.6/+2.0/+2.3 % at S=2K..32K (control pair within 1.9 %).
            # (192, 128) and (128, 128) serve SCHED_LPT_L2 as well (2026-09-14):
            # O and LSE under LPT_L2 are bit-identical to NATURAL on the same
            # inputs (dense and causal, sentinel 0).  (128, 128) joins the LPT
            # claim at the same time: bit-identical too, and the 0.041-0.048
            # its e5m2 causal path reads against the suite's 0.04 comes out of
            # the same bits under every policy, so it is not a scheduler
            # question.  Perf node, kernel-level d128 H64/8 causal vs NATURAL:
            # LPT_L2 +4.2/+7.6/+7.0/+5.9/+5.4 %, LPT +5.3/+5.8/+4.2/+2.0/+1.1 %
            # at S=2K..32K.  What heuristics PROPOSE depends on GQA
            # (heuristics._sched_points): with K/V heads shared across Q heads
            # LPT_L2 leads; with h_q == h_kv (the DSv3 layout) it has nothing to
            # group and measured -9.7 % at S=2K (d192x128 H128), so the Rubin
            # rule picks LPT at few waves (+16 % at S=4K) and NATURAL at many
            # (LPT -6.5 / -13 / -7.9 % at S=8K/16K/32K).  Every policy in the
            # domain stays an autotune runner.
            # D512 counts LPT Q tiles in CGA units: its two role pairs share
            # the same query rows. Packed and unpacked plans use that decode.
            sched_policies_by_d_shape=(
                (
                    ((512, 512), frozenset({SCHED_NATURAL, SCHED_LPT})),
                    ((256, 256), frozenset({SCHED_NATURAL, SCHED_LPT})),
                    ((192, 128), frozenset({SCHED_NATURAL, SCHED_LPT, SCHED_LPT_L2})),
                    ((128, 128), frozenset({SCHED_NATURAL, SCHED_LPT, SCHED_LPT_L2})),
                    ((64, 64), frozenset({SCHED_NATURAL, SCHED_LPT, SCHED_LPT_L2})),
                )
                if rubin_row
                else ()
            ),
            tile_ms=frozenset({128}),
            tile_ns=frozenset({128}),
            cgas=frozenset({2}),
            # Native D64: cga1 on SM100; cga1/2 on Rubin, whose P.V descriptor
            # models the 32-byte per-CTA V swizzle (api_dsl.supported_cgas_for).
            # (128, 128): the per-tensor FP8 d128 kernel builds at both widths on
            # BOTH legs; the heuristic runs a dense graph at cga1 (heuristics.
            # _auto_sched_cga).  The split leg used to be held at cga2: on a
            # decode shape that doubles the MMA work per KV tile (each CTA of the
            # pair runs the full 256-row tile against the same keys) and the
            # kernel is MMA-bound there, so the split could never pay (B300,
            # llama 64/8 e4m3, 128k keys, b=1: 134 us at cga2 x split 8, flat to
            # split 32; b=8 stayed unsplit at 895 us).
            cgas_by_d_shape=(
                (((64, 64), frozenset({1, 2})), ((256, 256), frozenset({1})))
                if rubin_row
                else (((64, 64), frozenset({1})), ((128, 128), frozenset({1, 2})), ((192, 128), frozenset({1, 2})), ((256, 256), frozenset({1})))
            ),
            split_cgas_by_d_shape=(() if rubin_row else (((64, 64), frozenset({1})), ((192, 128), frozenset({2})))),
            swap_abs=frozenset({0, 1}),
            # f16x2-softmax arm: only the cc 10.7 sibling kernels carry the
            # path, in every per-tensor FP8 flavor (MUFU EX2.F16x2 exists below
            # cc10.7 but no other file wires it). FLOAT is the f32 pipeline
            # every flavor already runs.
            softmax_precisions=(frozenset({cudnn.data_type.FLOAT, cudnn.data_type.HALF}) if rubin_row else frozenset({cudnn.data_type.FLOAT})),
            split_kv_supported=True,
            split_d_shapes=(SM107_FP8_SPLIT_SHAPES if rubin_row else blackwell_shapes),
            pack_gqas=frozenset({False, True}),
            # Native SM107 per-tensor FP8 flavors pack whole GQA groups,
            # including the D512 role-split pipeline.
            pack_gqa_d_shapes=(SM107_FP8_PACK_GQA_SHAPES if rubin_row else None),
            # Fused epilogue gate on the Rubin d256 FP8 kernel (E4M3 / E5M2 in,
            # any out dtype): G is staged in BF16 (kernel GATE_STORAGE_DTYPE), so
            # the row names that one dtype rather than inheriting Q's.  The FP8
            # O quantizes the GATED value; Amax_O, when requested, is the amax of
            # the UNGATED normalised O (the sdpa node's output precedes the
            # sigmoid/mul tail, so G cannot move it).  Not on the SM100 line.
            epilogue_gate=rubin_row,
            epilogue_gate_d_shapes=(SM107_EPILOGUE_GATE_SHAPES if rubin_row else None),
            epilogue_gate_dtypes=(frozenset({cudnn.data_type.BFLOAT16}) if rubin_row else None),
        ),
        lower=partial(lower_dsl_prefill, api_type=_SM100),
    )


@lru_cache(maxsize=None)
def sm100_legacy_policy_spec(name="sdpa_fwd_prefill_sm100"):
    """Historical policy domain for migrated candidate generation and study keys.

    This is never an offered engine. Delegation changes ownership, not the
    pack/split decisions on which the existing placement studies were fitted.
    The spec is frozen and built only from module constants, so every caller shares one per row.
    """
    legacy = _sm90_spec() if name == "sdpa_fwd_prefill_sm90" else next(s for s in ENGINE_SPECS if s.name == name)
    return replace(legacy, capabilities=replace(legacy.capabilities, delegated_exact=frozenset()))


def select_sm107_half_geometry(facts, knobs):
    """Resolve capability geometry for the shared policy, never for fixed hosts."""
    from .sm107_half_selection import select_sm107_half_geometry as select

    if not _sm107_shared_half.in_domain(facts):
        raise ValueError("SM107 half selection requires supported small/mid-width forward envelopes")
    caps = sm100_legacy_policy_spec(_sm107_shared_half.LEGACY_ROW).capabilities
    flavor = _selected_d_shape(caps, facts, knobs)
    if flavor not in _sm107_shared_half.SHAPES:
        raise ValueError("SM107 half selection has no supported width envelope")
    group = facts.h_q // facts.h_kv if knobs.pack_gqa else 1
    decode_tile = 0
    if flavor in _decode_tile_d_shapes(caps, facts.s_q) and d256_decode_tile_selected(caps, facts, group, knobs.split_kv or 1):
        decode_tile = decode_d256_q_tile_for_row(caps, facts.s_q, group, **_facts_decode_form_kw(facts))
    return select(
        facts,
        knobs,
        flavor=flavor,
        packed_split=flavor[0] == 64 and knobs.tile_n is None and packed_thd_split(caps, facts, knobs),
        thd_decode=flavor[0] == 128 and knobs.warp_spec_cfg != 1 and _thd_decode_leg(caps, facts),
        decode_tile=decode_tile,
    )


def _sm100_small_fp8_specs():
    """Three fixed pipelines, each reusing the common graph lowering service."""
    from .kernels.sm100.d128_fp8_multi_q.host import lower as lower_multi_q
    from .kernels.sm100.d128_fp8_dual_kv.host import lower as lower_dual_kv
    from .kernels.sm100.d128_fp8_swap_ab.host import lower as lower_swap_ab

    shapes = frozenset({(64, 64), (128, 128)})
    d128 = frozenset({(128, 128)})
    base = replace(
        _sm100_fp8_spec().capabilities,
        delegated_exact=frozenset(),
        delegated_envelope=False,
        d_shapes=shapes,
        d_pad_multiple=16,
        d_envelope_floors=(),
        thd_d_shapes=d128,
        paged_d_shapes=shapes,
        split_d_shapes=shapes,
        pack_gqa_d_shapes=shapes,
        cgas=frozenset({1, 2}),
        cgas_by_d_shape=(((64, 64), frozenset({1})),),
        split_cgas_by_d_shape=(),
        swap_abs=frozenset(),
        pack_gqa_requires_divisible=False,
    )
    multi_q = replace(base, implementation=_small_fp8_multi_q.NAME, sm_carveout_mode="persistent_thd")
    dual_kv = replace(
        base,
        implementation=_small_fp8_dual_kv.NAME,
        d_shapes=d128,
        paged_d_shapes=d128,
        thd=False,
        thd_padded_stats=False,
        thd_d_shapes=frozenset(),
        cgas=frozenset({1}),
        cgas_by_d_shape=(),
    )
    # The swap-AB body also serves the paged D256 flavor (contract.d256_tile).
    swap_shapes = shapes | {(256, 256)}
    swap_ab = replace(
        base,
        implementation=_small_fp8_swap_ab.NAME,
        d_shapes=swap_shapes,
        paged_d_shapes=swap_shapes,
        split_d_shapes=swap_shapes,
        pack_gqa_d_shapes=swap_shapes,
        thd=False,
        thd_padded_stats=False,
        thd_d_shapes=frozenset(),
        cgas=frozenset({1}),
        cgas_by_d_shape=(),
        tile_ms=frozenset({16, 32, 64}),
        sched_policies=frozenset({SCHED_NATURAL}),
        out_dtypes=frozenset({cudnn.data_type.HALF, cudnn.data_type.BFLOAT16, cudnn.data_type.FP8_E4M3, cudnn.data_type.FP8_E5M2}),
        o_block_scales=frozenset({0}),
        # CLUSTER_K_REDUCE: the in-launch split reduction (contract.cluster_reduce_decline is its domain).
        cluster_reduces=frozenset({False, True}),
    )
    return tuple(
        EngineSpec(caps.implementation, caps, partial(lower, lower_impl=lower_dsl_prefill, knob_type=SdpaFwdKnobs))
        for caps, lower in ((multi_q, lower_multi_q), (dual_kv, lower_dual_kv), (swap_ab, lower_swap_ab))
    )


def _sm100_d192_fp8_spec() -> EngineSpec:
    """One per-tensor FP8 body; shared graph binding and launch construction."""
    from .kernels.sm100.d192_fp8_multi_q.host import lower

    shape = frozenset({(192, 128)})
    capabilities = replace(
        _sm100_fp8_spec().capabilities,
        implementation=_D192_FP8_MULTI_Q,
        delegated_exact=frozenset(),
        delegated_envelope=False,
        d_shapes=shape,
        d_pad_multiple=16,
        d_envelope_floors=(),
        thd_d_shapes=shape,
        paged_kv=True,
        paged_d_shapes=shape,
        split_d_shapes=shape,
        pack_gqa_d_shapes=shape,
        out_dtypes=frozenset({cudnn.data_type.HALF, cudnn.data_type.BFLOAT16, cudnn.data_type.FP8_E4M3, cudnn.data_type.FP8_E5M2}),
        o_block_scales=frozenset({0}),
        cgas=frozenset({1, 2}),
        cgas_by_d_shape=(),
        split_cgas_by_d_shape=(((192, 128), frozenset({2})),),
        swap_abs=frozenset(),
        sm_carveout_mode="persistent_thd",
    )
    return EngineSpec(_D192_FP8_MULTI_Q, capabilities, partial(lower, lower_impl=lower_dsl_prefill, knob_type=SdpaFwdKnobs))


def _sm100_small_mxfp8_specs():
    """Two fixed block-scaled bodies sharing graph binding and launch services."""
    from .kernels.sm100.d128_mxfp8_multi_q.host import lower as lower_small
    from .kernels.sm100.d192_mxfp8_multi_q.host import lower as lower_mid

    legacy = _sm100_mxfp8_spec().capabilities
    small_shapes = frozenset({(64, 64), (128, 128)})
    mid_shapes = frozenset({(192, 128)})
    small = replace(
        legacy,
        implementation=_d128_mxfp8_owner.NAME,
        delegated_exact=frozenset(),
        d_shapes=small_shapes,
        thd_d_shapes=frozenset({(128, 128)}),
        paged_d_shapes=frozenset({(128, 128)}),
        split_d_shapes=frozenset({(128, 128)}),
        cgas_by_d_shape=tuple((s, v) for s, v in legacy.cgas_by_d_shape if s in small_shapes),
        split_cgas_by_d_shape=(),
        sm_carveout_mode="persistent_thd",
    )
    mid = replace(
        legacy,
        implementation=_d192_mxfp8_owner.NAME,
        delegated_exact=frozenset(),
        d_shapes=mid_shapes,
        thd_d_shapes=mid_shapes,
        paged_d_shapes=mid_shapes,
        split_d_shapes=mid_shapes,
        pack_gqas=frozenset({False}),
        pack_gqa_d_shapes=frozenset(),
        causal_exclude_own_block_d_shapes=frozenset(),
        out_dtypes=frozenset({cudnn.data_type.HALF, cudnn.data_type.BFLOAT16, cudnn.data_type.FP8_E4M3, cudnn.data_type.FP8_E5M2}),
        o_block_scales=frozenset({0}),
        cgas=frozenset({1, 2}),
        cgas_by_d_shape=(),
        sm_carveout_mode="persistent_thd",
    )
    return tuple(
        EngineSpec(caps.implementation, caps, partial(lower, lower_impl=lower_dsl_prefill, knob_type=SdpaFwdKnobs))
        for caps, lower in ((small, lower_small), (mid, lower_mid))
    )


def _sm100_d256_mxfp8_spec() -> EngineSpec:
    """One block-scaled MXFP8 body; shared graph binding and launch construction."""
    from .kernels.sm100.d256_mxfp8_single_q.host import lower

    shape = frozenset({(256, 256)})
    capabilities = replace(
        _sm100_mxfp8_spec().capabilities,
        implementation=_D256_MXFP8_SINGLE_Q,
        delegated_exact=frozenset(),
        d_shapes=shape,
        thd_d_shapes=shape,
        paged_d_shapes=shape,
        split_d_shapes=shape,
        pack_gqas=frozenset({False}),
        pack_gqa_d_shapes=frozenset(),
        causal_exclude_own_block_d_shapes=frozenset(),
        out_dtypes=frozenset({cudnn.data_type.HALF, cudnn.data_type.BFLOAT16, cudnn.data_type.FP8_E4M3, cudnn.data_type.FP8_E5M2}),
        o_block_scales=frozenset({0}),
        cgas=frozenset({1}),
        cgas_by_d_shape=(),
        split_cgas_by_d_shape=(),
        # The d256 kernel does not pass qh_per_kh / seqlen_kv to every scheduler decode, which SCHED_LPT_L2 needs.
        sched_policies=frozenset({SCHED_NATURAL, SCHED_LPT}),
        sched_policies_by_d_shape=(),
        sm_carveout_mode="persistent_thd",
    )
    return EngineSpec(_D256_MXFP8_SINGLE_Q, capabilities, partial(lower, lower_impl=lower_dsl_prefill, knob_type=SdpaFwdKnobs))


def _sm100_d256_fp8_spec() -> EngineSpec:
    """One per-tensor FP8 body; shared graph binding and launch construction."""
    from .kernels.sm100.d256_fp8_single_q.host import lower

    shape = frozenset({(256, 256)})
    capabilities = replace(
        _sm100_fp8_spec().capabilities,
        implementation=_D256_FP8_SINGLE_Q,
        delegated_exact=frozenset(),
        delegated_envelope=False,
        d_shapes=shape,
        d_pad_multiple=16,
        d_envelope_floors=(),
        thd_d_shapes=shape,
        paged_d_shapes=shape,
        split_d_shapes=shape,
        pack_gqa_d_shapes=shape,
        out_dtypes=frozenset({cudnn.data_type.HALF, cudnn.data_type.BFLOAT16, cudnn.data_type.FP8_E4M3, cudnn.data_type.FP8_E5M2}),
        o_block_scales=frozenset({0}),
        cgas=frozenset({1}),
        cgas_by_d_shape=(),
        split_cgas_by_d_shape=(),
        swap_abs=frozenset(),
        pack_gqa_requires_divisible=False,
        sm_carveout_mode="persistent_thd",
    )
    return EngineSpec(_D256_FP8_SINGLE_Q, capabilities, partial(lower, lower_impl=lower_dsl_prefill, knob_type=SdpaFwdKnobs))


def _sm100_d512_fp8_spec() -> EngineSpec:
    """One per-tensor FP8 body; shared graph binding and launch construction."""
    from .kernels.sm100.d512_fp8_role_split.host import lower

    shape = frozenset({(512, 512), SM100_NATIVE_D576_SHAPE})
    capabilities = replace(
        _sm100_fp8_spec().capabilities,
        implementation=_D512_FP8_ROLE_SPLIT,
        delegated_exact=frozenset(),
        delegated_envelope=False,
        d_shapes=shape,
        d_pad_multiple=16,
        d_envelope_floors=(((512, 512), 256), (SM100_NATIVE_D576_SHAPE, 512)),
        thd_d_shapes=frozenset({(512, 512)}),
        paged_d_shapes=shape,
        split_d_shapes=shape,
        pack_gqa_d_shapes=shape,
        out_dtypes=frozenset({cudnn.data_type.HALF, cudnn.data_type.BFLOAT16, cudnn.data_type.FP8_E4M3, cudnn.data_type.FP8_E5M2}),
        o_block_scales=frozenset({0}),
        cgas=frozenset({4}),
        cgas_by_d_shape=(),
        split_cgas_by_d_shape=(),
        swap_abs=frozenset(),
        sm_carveout_mode="persistent_thd",
    )
    return EngineSpec(_D512_FP8_ROLE_SPLIT, capabilities, partial(lower, lower_impl=lower_dsl_prefill, knob_type=SdpaFwdKnobs))


def _sm107_small_fp8_specs():
    """Native multi-Q and a fixed contract for the existing shared swap-AB body."""
    from .kernels.sm107.d128_fp8_multi_q.host import lower as lower_native
    from .kernels.sm107.d128_fp8_swap_ab.host import lower as lower_swap

    shapes = frozenset({(64, 64), (128, 128)})
    d128 = frozenset({(128, 128)})
    base = replace(
        _sm100_fp8_spec(arch="sm107").capabilities,
        implementation=_sm107_small_fp8_owner.NAME,
        delegated_exact=frozenset(),
        delegated_envelope=False,
        sm_hi=107,
        d_shapes=shapes,
        d_pad_multiple=16,
        d_envelope_floors=(),
        thd_d_shapes=d128,
        paged_kv=True,
        paged_d_shapes=shapes,
        split_d_shapes=shapes,
        pack_gqa_d_shapes=shapes,
        cgas_by_d_shape=(((64, 64), frozenset({1, 2})),),
        split_cgas_by_d_shape=(),
        swap_abs=frozenset(),
        epilogue_gate=False,
        epilogue_gate_d_shapes=None,
        epilogue_gate_dtypes=None,
        pack_gqa_requires_divisible=False,
    )
    # The swap-AB body also serves the paged D256 flavor (sm100 contract.d256_tile).
    swap_shapes = shapes | {(256, 256)}
    swap = replace(
        base,
        implementation=_sm107_swap_fp8_owner.NAME,
        d_shapes=swap_shapes,
        paged_kv=True,
        paged_d_shapes=swap_shapes,
        split_d_shapes=swap_shapes,
        pack_gqa_d_shapes=swap_shapes,
        thd=False,
        thd_padded_stats=False,
        thd_d_shapes=frozenset(),
        cgas=frozenset({1}),
        cgas_by_d_shape=(),
        tile_ms=frozenset({16, 32, 64}),
        sched_policies=frozenset({SCHED_NATURAL}),
        sched_policies_by_d_shape=(),
        out_dtypes=frozenset({cudnn.data_type.HALF, cudnn.data_type.BFLOAT16, cudnn.data_type.FP8_E4M3, cudnn.data_type.FP8_E5M2}),
        o_block_scales=frozenset({0}),
        softmax_precisions=frozenset({cudnn.data_type.FLOAT}),
        cluster_reduces=frozenset({False, True}),
    )
    return tuple(
        EngineSpec(c.implementation, c, partial(fn, lower_impl=lower_dsl_prefill, knob_type=SdpaFwdKnobs))
        for c, fn in ((base, lower_native), (swap, lower_swap))
    )


def _sm107_mid_fp8_specs():
    """Native per-tensor mid-width bodies share graph services, not configs."""
    from .kernels.sm107.d192_fp8_multi_q.host import lower as lower_d192
    from .kernels.sm107.d256_fp8_single_q.host import lower as lower_d256

    base = _sm100_fp8_spec(arch="sm107").capabilities
    specs = []
    for owner, dims, cga, lower in (
        (_sm107_d192_fp8_owner, (192, 128), 2, lower_d192),
        (_sm107_d256_fp8_owner, (256, 256), 1, lower_d256),
    ):
        shape = frozenset({dims})
        capabilities = replace(
            base,
            implementation=owner.NAME,
            delegated_exact=frozenset(),
            delegated_envelope=False,
            sm_hi=107,
            d_shapes=shape,
            d_pad_multiple=16,
            d_envelope_floors=(),
            thd_d_shapes=shape,
            paged_kv=True,
            paged_d_shapes=shape,
            split_d_shapes=shape,
            pack_gqa_d_shapes=shape,
            out_dtypes=frozenset({cudnn.data_type.HALF, cudnn.data_type.BFLOAT16, cudnn.data_type.FP8_E4M3, cudnn.data_type.FP8_E5M2}),
            o_block_scales=frozenset({0}),
            cgas=frozenset({cga}),
            cgas_by_d_shape=(),
            split_cgas_by_d_shape=(),
            swap_abs=frozenset(),
            pack_gqa_requires_divisible=getattr(owner, "PACK_GQA_REQUIRES_DIVISIBLE", base.pack_gqa_requires_divisible),
            epilogue_gate=dims == (256, 256),
            epilogue_gate_d_shapes=base.epilogue_gate_d_shapes if dims == (256, 256) else None,
            epilogue_gate_dtypes=base.epilogue_gate_dtypes if dims == (256, 256) else None,
        )
        specs.append(EngineSpec(owner.NAME, capabilities, partial(lower, lower_impl=lower_dsl_prefill, knob_type=SdpaFwdKnobs)))
    return tuple(specs)


def _sm107_d512_fp8_spec() -> EngineSpec:
    """Native Rubin FP8 role-split body with the shared graph contract."""
    from .kernels.sm107.d512_fp8_role_split.host import lower

    shape = frozenset({(512, 512)})
    capabilities = replace(
        _sm100_fp8_spec(arch="sm107").capabilities,
        implementation=_sm107_d512_fp8_owner.NAME,
        delegated_exact=frozenset(),
        delegated_envelope=False,
        sm_hi=107,
        d_shapes=shape,
        d_pad_multiple=16,
        d_envelope_floors=(((512, 512), 256),),
        thd_d_shapes=shape,
        paged_d_shapes=shape,
        split_d_shapes=shape,
        pack_gqa_d_shapes=shape,
        out_dtypes=frozenset({cudnn.data_type.HALF, cudnn.data_type.BFLOAT16, cudnn.data_type.FP8_E4M3, cudnn.data_type.FP8_E5M2}),
        o_block_scales=frozenset({0}),
        cgas=frozenset({4}),
        cgas_by_d_shape=(),
        split_cgas_by_d_shape=(),
        swap_abs=frozenset(),
        epilogue_gate=False,
        epilogue_gate_d_shapes=None,
        epilogue_gate_dtypes=None,
    )
    return EngineSpec(_sm107_d512_fp8_owner.NAME, capabilities, partial(lower, lower_impl=lower_dsl_prefill, knob_type=SdpaFwdKnobs))


def _sm100_d512_mxfp8_spec(implementation, host_lower) -> EngineSpec:
    """One MXFP8 D512 body; shared graph binding and launch construction."""
    shape = frozenset({_d512_mxfp8.SHAPE})
    capabilities = replace(
        _sm100_mxfp8_spec().capabilities,
        implementation=implementation,
        delegated_exact=frozenset(),
        d_shapes=shape,
        d_pad_multiple=0,
        d_envelope_floors=(),
        thd_d_shapes=shape,
        paged_d_shapes=shape,
        split_d_shapes=shape,
        cgas=frozenset({1}),
        cgas_by_d_shape=(),
        split_cgas_by_d_shape=(),
    )
    if implementation == _d512_mxfp8.RETAINED_P:
        # The retained-P body runs unsplit; a split of the same band runs output-slice recompute.
        capabilities = replace(capabilities, split_kv_supported=False, split_d_shapes=frozenset())
    return EngineSpec(implementation, capabilities, partial(host_lower, lower_impl=lower_dsl_prefill, knob_type=SdpaFwdKnobs))


def _sm100_d512_mxfp8_slice_recompute_spec() -> EngineSpec:
    from .kernels.sm100.d512_mxfp8_slice_recompute.host import lower

    return _sm100_d512_mxfp8_spec(_d512_mxfp8.SLICE_RECOMPUTE, lower)


def _sm100_d512_mxfp8_retained_p_spec() -> EngineSpec:
    from .kernels.sm100.d512_mxfp8_retained_p.host import lower

    return _sm100_d512_mxfp8_spec(_d512_mxfp8.RETAINED_P, lower)


def _sm107_mxfp8_spec() -> EngineSpec:
    """Block-scale MXFP8 on Rubin (E4M3/E5M2 + per-32-block E8M0 SF).

    Rubin's own row rather than a widened SM100 one, for the same reason the
    f16 and FP8 rows split at the arch line: these are the SM107 sibling
    kernels (dense K=64 MMA, version-1 SMEM descriptors).  Rubin also carries a
    d512 MXFP8 flavor, which SM100 does NOT -- so this row is WIDER than its
    Blackwell counterpart at the top end.  d192xd128 now has a Rubin MXFP8
    sibling too, but at cga2 ONLY (SM100 serves it at both widths): the wider K
    pushes this flavor's scale-factor tiles past the 256 KiB version-0
    descriptor window at cga1.

    Declined deliberately, because the ported kernels lack the machinery (not
    because it went untested): split-KV and PackGQA (the dense padded-Q trim is
    carried since #1037).  THD/varlen is served at d256 ONLY
    (``thd_d_shapes = config_sm107.SM107_MXFP8_THD_SHAPES``, one constant with the
    standalone adapter's gate and its ``_can_prepare_mxfp8``, rule 8b'): that body
    rides the FROST THD contract at cga1 with the PACKED per-sequence-TILE-padded
    scale-factor layout the SM100 row and the SM107 MXFP8 backward already use
    (``[1, H, Σ_b ceil(S_b/128), SF_SMEM]`` tile sequences in cu_seqlens order;
    the native binder derives the packed tile extent from the bound buffer's byte
    size, so a producer may hand zero-filled slack tiles past the live total);
    the d128 / d192x128 / d512 MXFP8 bodies keep the pre-upstream THD arm and
    stay declined.  Paged KV IS served on d128 / d256 with dense queries
    (F8_128x4 descale POOLS paging with K/V, page_size % 128 == 0, sinks
    compose); THD queries over pools and the d192x128 / d512 pools are the SM107
    follow-ups in the tracker.  Optional stats IS served (``lse_optional=True`` below -- has_lse=False
    is a real specialization on every Rubin kernel, not an accepted-and-ignored
    flag).  See _sm107_spec for the same list on f16.

    Fused epilogue gate (PR-B, 2026-09-15): the d256 MXFP8 body carries the same
    ``O := O * sigmoid(G)`` hook as the f16 / per-tensor FP8 d256 kernels, so
    this row claims it at EXACTLY (256, 256) through the shared constant, with a
    bf16 G (the kernel's GATE_STORAGE_DTYPE).  A gated e4m3 O is written
    UNSCALED -- the MXFP8 kernel has no per-tensor scale_o (block scales
    dequantize in-MMA), which is the same O the ungated row writes.  Amax_O,
    when requested, is the amax of the UNGATED normalised O -- the sdpa node's
    output precedes the sigmoid/mul tail, so G cannot move it -- in the O's
    own units (the FP8 row's contract, minus the scale_o).
    """
    return EngineSpec(
        name="sdpa_fwd_prefill_sm107_mxfp8",
        capabilities=Capabilities(
            delegated_exact=frozenset((cc, shape) for cc in _sm107_mxfp8.DEVICE_CCS for shape in _sm107_mxfp8.SHAPES),
            layouts=frozenset({"bshd", "dense_flex"}),
            sm_lo=_RUBIN[0],
            sm_hi=_RUBIN[1],
            phase="prefill",
            # Exact native shapes only -- the SF tensors are not zero-padded.
            # (192, 128) deliberately takes NO cgas_by_d_shape entry below, so it
            # stays on the row default cgas={2}: at cga1 its four SF tiles start
            # past the 256 KiB version-0 tcgen05 descriptor window and the UTCCP
            # would read Q data as scale factors.  See make_cfg_d192_mxfp8.
            d_shapes=frozenset({(64, 64), (128, 128), (192, 128), (256, 256), (512, 512)}),
            d_pad_multiple=0,
            dtypes=frozenset({cudnn.data_type.FP8_E4M3, cudnn.data_type.FP8_E5M2}),
            out_dtypes=frozenset(
                {cudnn.data_type.HALF, cudnn.data_type.BFLOAT16, cudnn.data_type.FP8_E4M3, cudnn.data_type.FP8_E5M2, cudnn.data_type.FP4_E2M1}
            ),
            # Block-scaled O epilogues (FP4_E2M1 + E4M3/16, FP8_E4M3 + UE8M0/32) on
            # the d128 MXFP8 kernel; the adapter declines the wider flavors.
            o_block_scales=frozenset({0, 16, 32}),
            is_mxfp8=True,
            # f16x2-exponent arm (softmax_precision=HALF) and the pre-folded scale (attn_scale_prefolded,
            # fused with the f16 arm on stats-less graphs): every MXFP8 flavor carries both.  FLOAT is the
            # f32 pipeline.
            softmax_precisions=frozenset({cudnn.data_type.FLOAT, cudnn.data_type.HALF}),
            attn_scale_prefolded_d_shapes=frozenset({(64, 64), (128, 128), (192, 128), (256, 256), (512, 512)}),
            causal=True,
            bottom_right=True,
            right_band_widening=True,
            swa=True,
            padded=True,
            sink=True,
            stats=True,
            stats_log2=True,
            padded_stats=True,
            # See the f16 SM107 row: has_lse=False is a real specialization on
            # every Rubin kernel, not an accepted-and-ignored flag.
            lse_optional=True,
            skv_tail_via_padding=True,
            # THD/varlen at d256 ONLY (SM107_MXFP8_THD_SHAPES -- shared with the
            # standalone adapter's gate and _can_prepare_mxfp8, rule 8b').  The
            # d256 body rides the FROST THD contract at cga1: packed [1,T,H,D]
            # Q/K/V/O + cu_seqlens (both length forms -> cu_seq_len), PACKED
            # per-sequence-TILE-padded SF tensors, and the ragged Stats in all
            # three layouts -- token-major, head-major and per-batch padded
            # (thd_padded_stats).  The d128 / d192x128 / d512 MXFP8 bodies keep
            # the pre-upstream THD arm (7-arg setup call, 3B+2 metadata, static
            # K/V maps) and stay declined through thd_d_shapes.
            thd=True,
            thd_d_shapes=SM107_MXFP8_THD_SHAPES,
            thd_padded_stats=True,
            split_kv_supported=True,
            split_d_shapes=SM107_MXFP8_SPLIT_SHAPES,
            cu_seq_len=True,
            # Paged KV (issue #920 on cc 10.7; the SM100 MXFP8 row's pool contract verbatim): K/V page pools and the
            # F8_128x4 descale POOLS that page with them through the block tables (page id = TMA batch coordinate of
            # the K/V and SF descriptors, tile-in-page = SF tile coordinate, page -1 past a sequence's live pages =
            # TMA-OOB zero fill), page_size % 128 (mismatch() gates it), the sink composed (epilogue fold vs. loader;
            # validated on w2u1g-lc-0614 incl. keyless rows), softmax_precision=HALF composed, the pre-folded scale
            # declined over paged KV like every row.  Dense queries on the d128 / d256 siblings only: THD queries over
            # pools (the THD arm is a separate leg of the d256 body) and the d192x128 / d512 pools stay declined
            # until their loaders are ported.
            paged_kv=True,
            paged_d_shapes=frozenset({(128, 128), (256, 256)}),
            # NATURAL row-wide; LPT and LPT_L2 claimed PER FLAVOR, like the f16
            # and FP8 rows, where the kernel honours them.
            #
            # This row was NATURAL-only until 2026-09-14.  The report that kept
            # it there -- causal MXFP8 graphs under LPT turning 23 green tests
            # red with max|O-ref| ~ 1.9-4.1 while dense stayed correct -- has
            # the #1001 signature: the SM107 port had dropped
            # `lpt_q_tiles_in_cga_units=True`, so the LPT decode claimed no
            # tile and the kernel wrote nothing (dense graphs rank NATURAL and
            # never took that path).  With the argument restored the d128 and
            # d192x128 MXFP8 kernels honour LPT, and they now thread
            # `qh_per_kh` / `seqlen_kv` into every decode call site (the
            # LPT_L2 cost-model inputs the shared decode raises without), so
            # they honour LPT_L2 as well.  VALIDATED on Rubin through the
            # standalone adapter (E4M3 block scales, bf16 O, dense and causal):
            # O and LSE under LPT and under LPT_L2 are BIT-IDENTICAL to NATURAL
            # -- the scheduler reorders whole (batch, head, q-tile) work items,
            # each tile's KV loop is unchanged -- with a sentinel-filled O
            # (0 unwritten cells); and the MXFP8 suite, whose causal cases now
            # rank LPT_L2 first, stays green.  Pinned by the Rubin e2e
            # test_mxfp8_sched_policies_are_bit_identical_to_natural.
            # NOT claimed: (256, 256) and (512, 512) -- their kernels thread
            # neither argument, and d512 (cga4x1 role-split) still lacks the
            # #1001 argument and writes nothing under LPT.
            sched_policies=frozenset({SCHED_NATURAL}),
            sched_policies_by_d_shape=(
                ((128, 128), frozenset({SCHED_NATURAL, SCHED_LPT, SCHED_LPT_L2})),
                ((192, 128), frozenset({SCHED_NATURAL, SCHED_LPT, SCHED_LPT_L2})),
            ),
            tile_ms=frozenset({128}),
            tile_ns=frozenset({128}),
            cgas=frozenset({2}),
            # d256 MXFP8 serves both widths: the dense unsplit legs run the 2-CTA pair on cc 10.7
            # (config_sm100.d256_mxfp8_pair_leg: -8..-13 % dense / -6..-7 % causal vs one CTA, O bitwise identical);
            # effective_cgas narrows THD, split-KV and paged graphs to cga1.
            cgas_by_d_shape=((((256, 256), frozenset({1, 2})),)),
            pack_gqas=frozenset({False}),
            # Fused epilogue gate: the d256 MXFP8 body carries the seams; ONE
            # constant with the f16 / FP8 rows and the adapter twin (rule 8b').
            # G is bf16 (the kernel stages a bf16 gate tile, never an e4m3 one).
            # The quantized O is the GATED value; Amax_O, when requested, is the
            # amax of the UNGATED normalised O (the sdpa node's output precedes
            # the sigmoid/mul tail, so G cannot move it) in the O's own units --
            # this path has no per-tensor scale_o.
            epilogue_gate=True,
            epilogue_gate_d_shapes=SM107_EPILOGUE_GATE_SHAPES,
            epilogue_gate_dtypes=frozenset({cudnn.data_type.BFLOAT16}),
        ),
        lower=partial(lower_dsl_prefill, api_type=_SM100),
    )


def _sm107_mxfp8_owner_spec(implementation, host_lower) -> EngineSpec:
    """One SM107 MXFP8 body per native head shape; shared graph binding and launch construction."""
    shapes = frozenset(s for s in _sm107_mxfp8.SHAPES if _sm107_mxfp8.owner_of_shape(s) == implementation)
    legacy = _sm107_mxfp8_spec().capabilities
    gated = bool(shapes & legacy.epilogue_gate_d_shapes)
    split = bool(shapes & legacy.split_d_shapes)
    capabilities = replace(
        legacy,
        implementation=implementation,
        delegated_exact=frozenset(),
        sm_hi=107,
        d_shapes=shapes,
        d_pad_multiple=0,
        d_envelope_floors=(),
        epilogue_gate=gated,
        epilogue_gate_d_shapes=legacy.epilogue_gate_d_shapes if gated else None,
        epilogue_gate_dtypes=legacy.epilogue_gate_dtypes if gated else None,
        split_kv_supported=split,
        split_d_shapes=legacy.split_d_shapes if split else None,
    )
    return EngineSpec(implementation, capabilities, partial(host_lower, lower_impl=lower_dsl_prefill, knob_type=SdpaFwdKnobs))


def _sm107_mxfp8_owner_specs() -> tuple:
    from .kernels.sm107.d128_mxfp8_multi_q.host import lower as d128_lower
    from .kernels.sm107.d192_mxfp8_multi_q.host import lower as d192_lower
    from .kernels.sm107.d256_mxfp8_single_q.host import lower as d256_lower
    from .kernels.sm107.d512_mxfp8_role_split.host import lower as d512_lower

    return tuple(
        _sm107_mxfp8_owner_spec(name, lower)
        for name, lower in (
            ("sdpa_fwd_sm107_d128_mxfp8_multi_q", d128_lower),
            ("sdpa_fwd_sm107_d192_mxfp8_multi_q", d192_lower),
            ("sdpa_fwd_sm107_d256_mxfp8_single_q", d256_lower),
            ("sdpa_fwd_sm107_d512_mxfp8_role_split", d512_lower),
        )
    )


def _sm80_spec() -> EngineSpec:
    """SM80 (A100) prefill row: lowers through ``lower_dsl_prefill`` onto the
    ``SdpaFwdDslSm80`` adapter (``fwd/api_dsl.py``), which owns kernel-flavor
    selection through the 576/512 envelope, native eight-aligned head dimensions,
    declared data strides, and per-shape kernel caching. Dense and packed THD
    graphs share the eight-aligned head-dim envelope. Dense graphs expose
    scheduler tuning; THD requires the natural 3-D grid."""
    from cudnn.sdpa.native_sm80 import graph_mismatch

    return EngineSpec(
        name="sdpa_fwd_prefill_sm80",
        capabilities=Capabilities(
            zero_scale=True,  # score_sign specialization (#1435)
            sm_lo=80,
            sm_hi=80,
            sm_extra=frozenset({86, 89}),  # the same sm_80 kernels; api_dsl fits the tiles into the 99 KiB per-CTA budget
            phase="prefill",
            d_shapes=frozenset({(256, 256), (512, 512), (576, 512)}),  # masked native loads
            d_pad_multiple=8,
            declaration_check=graph_mismatch,
            thd_d_shapes=None,  # logical widths reach the masked native packed host
            dtypes=frozenset({cudnn.data_type.HALF, cudnn.data_type.BFLOAT16}),
            bias=True,
            right_band_widening=True,
            causal=True,
            bottom_right=True,
            swa=True,
            padded=True,
            thd=True,
            paged_kv=True,
            independent_paged_pool_counts=True,
            cu_seq_len=True,
            dense_cu_seq_len=True,
            sink=True,
            stats=True,
            stats_log2=True,
            padded_stats=True,
            # FP8 K/V under half Q, widened in shared memory by the f16_k_prefetch body (dense / paged BSHD).
            mixed_fp8_kv_d_shapes=_SM80_FP8_KV_D_SHAPES,
            kv_descales=frozenset({"tensor"}),
            # One live query uses the same predicated native forward body.
            # Dense, THD and paged inputs retain their own addressing contracts.
            decode=True,
            split_kv_supported=True,
            # The kernels implement the dense padded-Q trim natively
            # (per-batch ``seq_len_q`` forward kwarg): rows >= seq_len_q[b]
            # are written explicitly by the kernel (O := 0, LSE := -inf).
            lse_optional=True,
            pack_gqas=frozenset({False, True}),
            pack_gqa_requires_divisible=False,
            layouts=frozenset({"bshd", "dense_flex"}),
            skv_tile=0,  # the kernels' is_even_k path serves ragged S_kv
            # Dense graphs serve all three schedulers; the THD grid is 3-D
            # and the THD-only mismatch above accepts natural scheduling only.
            sched_policies=frozenset({SCHED_NATURAL, SCHED_LPT, SCHED_LPT_L2}),
            # Explicit geometry is admitted by the shared native flavor domains
            # above. Leave the row domains empty to preserve A/FALLBACK choices.
            delegated_exact=frozenset((cc, shape) for cc in SM80_ROW_PARTS for shapes in _SM80_HALF_SHAPES.values() for shape in shapes),
        ),
        lower=partial(lower_dsl_prefill, api_type=_SM80),
    )


def _sm80_later_parts_spec() -> EngineSpec:
    """The SM80 half bodies compiled for a later part: the SM80 row's contract and kernel rules (``sm_lo`` stays 80) on
    cc 9.0, 10.0, 10.3, 10.7, 12.0 and 12.1, one row for the three bodies. It lists after every row written for the part."""
    from cudnn.sdpa.native_sm80 import SM80_FORWARD_LATER_PARTS, graph_mismatch

    def part_and_graph_mismatch(facts, version=None):
        if facts.device_cc is None or tuple(facts.device_cc) not in SM80_FORWARD_LATER_PARTS:
            return "sdpa_fwd_prefill_sm80_later_parts requires cc 9.0, 10.0, 10.3, 10.7, 12.0 or 12.1"
        return graph_mismatch(facts, version)

    capabilities = replace(
        _sm80_spec().capabilities,
        sm_extra=frozenset(major * 10 + minor for major, minor in SM80_FORWARD_LATER_PARTS),
        delegated_exact=frozenset(),
        declaration_check=part_and_graph_mismatch,
        dynamic_scale=False,  # a runtime attn_scale stays with the rows written for the part
        dense_cu_seq_len=False,  # the dense cumulative-length read mode has run on the SM80 row's parts only
        mixed_fp8_kv_d_shapes=frozenset(),  # FP8 K/V stays with the rows written for the part
        kv_descales=frozenset(),
    )
    return EngineSpec(name="sdpa_fwd_prefill_sm80_later_parts", capabilities=capabilities, lower=partial(lower_dsl_prefill, api_type=_SM80_LATER_PARTS))


def _sm80_explicit_spec(implementation: str, host_lower) -> EngineSpec:
    """An SM80 half body on the eight-aligned head dims its flavor envelopes cover; shared graph binding and launch."""
    legacy = _sm80_spec()
    capabilities = replace(
        legacy.capabilities,
        implementation=implementation,
        delegated_exact=frozenset(),
        d_shapes=_SM80_HALF_SHAPES[implementation],
        d_pad_multiple=0,
        d_envelope_floors=(),
        mixed_fp8_kv_d_shapes=legacy.capabilities.mixed_fp8_kv_d_shapes & _SM80_HALF_SHAPES[implementation],
    )
    return EngineSpec(implementation, capabilities, partial(host_lower, lower_impl=partial(lower_dsl_prefill, api_type=_SM80), knob_type=SdpaFwdKnobs))


def _sm80_f16_k_prefetch_spec() -> EngineSpec:
    from .kernels.sm80.f16_k_prefetch.contract import NAME
    from .kernels.sm80.f16_k_prefetch.host import lower

    return _sm80_explicit_spec(NAME, lower)


def _sm80_d256_kv_prefetch_spec() -> EngineSpec:
    from .kernels.sm80.d256_kv_prefetch.contract import NAME
    from .kernels.sm80.d256_kv_prefetch.host import lower

    return _sm80_explicit_spec(NAME, lower)


def _sm80_wide_cooperative_spec() -> EngineSpec:
    from .kernels.sm80.wide_cooperative.contract import NAME
    from .kernels.sm80.wide_cooperative.host import lower

    return _sm80_explicit_spec(NAME, lower)


def _sm120_spec() -> EngineSpec:
    from cudnn.sdpa.fwd.config_sm120 import GENERAL_HEAD_TILE_MAX, GENERAL_HEAD_TILES

    return EngineSpec(
        name="sdpa_fwd_prefill_sm120",
        capabilities=Capabilities(
            sm_lo=_BLACKWELL_GEFORCE[0],
            sm_hi=_BLACKWELL_GEFORCE[1],
            phase="prefill",
            # The general template picks its Q/K and V head tiles independently,
            # so the native shapes are the cross product of the supported tiles;
            # the wide template adds native (512, 512) and (576, 512) head tiles.
            d_shapes=frozenset((tq, tv) for tq in GENERAL_HEAD_TILES for tv in GENERAL_HEAD_TILES) | WIDE_F16_FLAVORS,
            d_envelope_floors=tuple((shape, GENERAL_HEAD_TILE_MAX) for shape in sorted(WIDE_F16_FLAVORS)),
            dtypes=frozenset({cudnn.data_type.HALF, cudnn.data_type.BFLOAT16}),
            bias=True,
            causal=True,
            bottom_right=True,
            swa=True,
            right_band_widening=True,
            paged_kv=True,
            paged_d_shapes=_SM120_PAGED_D_SHAPES,
            mixed_fp8_kv_d_shapes=_SM120_PAGED_D_SHAPES,
            padded=True,
            sink=True,
            stats=True,
            stats_log2=True,
            lse_optional=True,
            padded_stats=True,
            thd=True,
            thd_padded_stats=True,
            # No KV-tail rule: the kernel walks KV tiles right-to-left and its
            # first (masked) step always covers the rightmost — and therefore
            # any partial — tile, comparing columns against seqlen_k regardless
            # of mask flags. Ragged S_kv is served natively with no synthesized
            # padding and no padded-path cost.
            skv_tile=0,
            cu_seq_len=True,
            layouts=frozenset({"bshd", "dense_flex"}),
            sched_policies=frozenset({SCHED_NATURAL, SCHED_LPT, SCHED_LPT_L2}),
            # The kernel's inline chunking + the shared split_combine pass
            # (the combine is one block per row — arch-agnostic). The config
            # backstop bars a split under the LPT remaps, so the heuristic's
            # split sets ride SCHED_NATURAL.
            split_kv_supported=True,
            # 16 / 32 are the half DECODE tile (sm120/decode_f16_key_group/kernel.py, packed rows
            # x the warps on the key axis), whose tile_n is its K/V stage width
            # (config_sm120.decode_kv_stage: 64 keys at head tiles up to 32, 32
            # at 48 and 64, 16 above; config_sm120.tile_domain).
            tile_ms=frozenset({16, 32, 64, 128}),
            # 32 is also the d512 flavor's KV tile (config_sm120.tile_domain).
            tile_ns=frozenset({16, 32, 48, 64, 128}),
            cgas=frozenset({1}),
            pack_gqas=frozenset({False, True}),
            pack_gqa_partial_d_shapes=WIDE_F16_FLAVORS,
            pack_gqa_requires_divisible=False,
            thd_pack_gqa_d_shapes=_SM120_THD_PACK_GQA_SHAPES,
            delegated_exact=frozenset((cc, shape) for cc in _SM120_DEVICE_CCS for shape in WIDE_F16_FLAVORS | _SM120_HALF_EXACT_SHAPES),
            delegated_envelope=True,
        ),
        packed_hn_stats_override=True,
        lower=partial(lower_dsl_prefill, api_type=_SM120),
    )


def _sm120_explicit_spec(legacy: EngineSpec, implementation: str, shapes, tile_ms, host_lower, tile_ns=None, *, packed_hn_stats_override=False) -> EngineSpec:
    """An SM120 body on its native head tiles; shared graph binding and launch. ``tile_ns`` None keeps the legacy domain.

    A row that delegates its envelope keeps the padding rule on the owners, so padded graphs land on the owner's tile."""
    envelope = legacy.capabilities.delegated_envelope
    capabilities = replace(
        legacy.capabilities,
        implementation=implementation,
        delegated_exact=frozenset(),
        delegated_envelope=False,
        d_shapes=frozenset(shapes),
        d_pad_multiple=legacy.capabilities.d_pad_multiple if envelope else 0,
        d_envelope_floors=legacy.capabilities.d_envelope_floors if envelope else (),
        tile_ms=frozenset(tile_ms),
        tile_ns=legacy.capabilities.tile_ns if tile_ns is None else frozenset(tile_ns),
    )
    return EngineSpec(
        implementation,
        capabilities,
        partial(host_lower, lower_impl=partial(lower_dsl_prefill, api_type=_SM120), knob_type=SdpaFwdKnobs),
        packed_hn_stats_override=packed_hn_stats_override,
    )


def _sm120_d512_paired_spec() -> EngineSpec:
    from cudnn.sdpa.fwd.config_sm120 import D512_TILE

    from .kernels.sm120.d512_f16_paired import host

    return _sm120_explicit_spec(
        _sm120_spec(), _SM120_D512_PAIRED, WIDE_F16_FLAVORS, {D512_TILE[0]}, host.lower, {D512_TILE[1]}, packed_hn_stats_override=host.PACKED_HN_STATS_OVERRIDE
    )


def _sm120_d512_fp8_paired_spec() -> EngineSpec:
    from cudnn.sdpa.fwd.config_sm120 import FP8_D512_TILE

    from .kernels.sm120.d512_fp8_paired.host import lower

    legacy = _sm120_fp8_spec()
    # The D512 tile has no page loader; per-tensor FP8 pools stay on the general tiles.
    legacy = replace(legacy, capabilities=replace(legacy.capabilities, paged_kv=False, paged_d_shapes=frozenset()))
    return _sm120_explicit_spec(legacy, _SM120_D512_FP8_PAIRED, {D512_FLAVOR}, {FP8_D512_TILE[0]}, lower, {FP8_D512_TILE[1]})


def _sm120_d512_mxfp8_paired_spec() -> EngineSpec:
    from cudnn.sdpa.fwd.config_sm120 import FP8_D512_TILE

    from .kernels.sm120.d512_mxfp8_paired.host import lower

    return _sm120_explicit_spec(_sm120_mxfp8_spec(), _SM120_D512_MXFP8_PAIRED, {D512_FLAVOR}, {FP8_D512_TILE[0]}, lower, {FP8_D512_TILE[1]})


def _sm120_fp8_general_spec() -> EngineSpec:
    from .kernels.sm120.fp8_general.contract import QUERY_TILES
    from .kernels.sm120.fp8_general.host import lower

    return _sm120_explicit_spec(_sm120_fp8_spec(), _SM120_FP8_GENERAL, _SM120_QUANT_GENERAL_SHAPES, QUERY_TILES, lower)


def _sm120_mxfp8_general_spec() -> EngineSpec:
    from .kernels.sm120.mxfp8_general.contract import QUERY_TILES
    from .kernels.sm120.mxfp8_general.host import lower

    return _sm120_explicit_spec(_sm120_mxfp8_spec(), _SM120_MXFP8_GENERAL, _SM120_QUANT_GENERAL_SHAPES, QUERY_TILES, lower)


def _sm120_d256_all_compute_spec() -> EngineSpec:
    from .kernels.sm120.d256_f16_all_compute.contract import QUERY_TILES
    from .kernels.sm120.d256_f16_all_compute import host

    spec = _sm120_explicit_spec(
        _sm120_spec(), _SM120_D256_ALL_COMPUTE, {_SM120_D256}, QUERY_TILES, host.lower, packed_hn_stats_override=host.PACKED_HN_STATS_OVERRIDE
    )
    # The D256 body loads a device-resident attn_scale like the general body (sm120/_common.device_scale_terms).
    return replace(spec, capabilities=replace(spec.capabilities, device_scale=True))


def _sm120_f16_general_spec() -> EngineSpec:
    from .kernels.sm120.f16_general.contract import QUERY_TILES
    from .kernels.sm120.f16_general import host

    spec = _sm120_explicit_spec(
        _sm120_spec(),
        _SM120_F16_GENERAL,
        _SM120_HALF_EXACT_SHAPES - {_SM120_D256},
        QUERY_TILES,
        host.lower,
        packed_hn_stats_override=host.PACKED_HN_STATS_OVERRIDE,
    )
    # The general body loads a device-resident attn_scale (sm120/_common.device_scale_terms), as does the D256 body.
    return replace(spec, capabilities=replace(spec.capabilities, device_scale=True))


def _sm120_bi_spec() -> EngineSpec:
    """The SM120 / SM121 batch-invariant class: the general half body at a fixed KV tile, unsplit, over dense, padded, THD
    and paged K/V; _sm120_bi_owner.mismatch holds the rest."""
    general = _sm120_f16_general_spec()
    shapes = _sm120_bi_owner.D_SHAPES
    bi = replace(
        general.capabilities,
        implementation=_sm120_bi_owner.NAME,
        d_shapes=shapes,
        d_pad_multiple=0,  # exact D64 and D128, no envelope
        d_envelope_floors=(),
        mixed_fp8_kv_d_shapes=frozenset(),
        paged_d_shapes=shapes,
        tile_ms=frozenset(_sm120_bi_owner.QUERY_TILES),
        tile_ns=frozenset({_sm120_bi_owner.TILE_KEYS}),
        split_kv_supported=False,
        bias=False,
        score_max=False,
        score_sum_exp=False,
        zero_scale=False,  # the class needs a positive scale
        batch_invariant=True,
        dynamic_scale=False,  # batch-invariant rows keep a build-time attn_scale
        device_scale=False,
    )
    return EngineSpec(
        _sm120_bi_owner.NAME,
        bi,
        partial(_sm120_bi_owner.lower, lower_impl=partial(lower_dsl_prefill, api_type=_SM120), knob_type=SdpaFwdKnobs),
        packed_hn_stats_override=general.packed_hn_stats_override,
    )


def _sm120_decode_key_group_spec() -> EngineSpec:
    from .kernels.sm120.decode_f16_key_group.contract import QUERY_TILES
    from .kernels.sm120.decode_f16_key_group.host import lower

    return _sm120_explicit_spec(_sm120_spec(), _SM120_DECODE_KEY_GROUP, _SM120_HALF_EXACT_SHAPES, QUERY_TILES, lower)


def analyze_for(spec: EngineSpec, graph, knobs: Optional[SdpaFwdKnobs] = None):
    """``(facts, reason)``: the parsed graph and the first reason ``spec``
    cannot serve it under ``knobs`` (``None`` when it can).

    The single eligibility entry point, shared by :func:`probe`, :func:`build`
    and ``engine.FrostSdpaFwdEngine.check_support``. ``knobs`` is the plan's
    tuning request (``PlanConfig.knobs``), ``None`` for no preference.
    """
    # The record validate() attached, not a fresh parse: one per graph, shared
    # with whatever ranked these plans before this engine was imported.
    facts = graph._facts_for(ga.analyze)
    if facts is None:
        return None, "graph is not a single sdpa() forward node (optionally followed by O * sigmoid(G))"
    if facts.device_cc is not None and not _device_admitted(spec.capabilities, facts):
        # Ahead of the row's own clauses, so a no-plan error can set other architectures' rows aside.
        return facts, _wrong_device(spec.capabilities, facts)
    return facts, mismatch(spec.capabilities, facts, knobs)


def build(spec: EngineSpec, graph, knobs: Optional[SdpaFwdKnobs] = None):
    """Lower ``spec`` for ``graph``, or raise the bare ineligibility reason (the
    caller — the engine — names itself in the message)."""
    facts, reason = analyze_for(spec, graph, knobs)
    if reason is not None:
        raise ValueError(reason)
    from cudnn._experimental_warnings import lowering_graph_plan

    limit = getattr(graph, "_workspace_limit", None)
    if limit is not None:
        facts = replace(facts, build_workspace_limit=limit)
    with lowering_graph_plan():
        return spec.lower(spec, facts, knobs)


def _table_stride(t) -> tuple:
    """A paged block table's ``(batch, page)`` strides from its ``(B, 1, max_pages, 1)`` IR ref."""
    s = tuple(int(x) for x in t.get_stride())
    return (s[0], s[2])


def _table_view(buf, ir_t, b: int):
    """The kernel's ``(B, max_pages)`` view of a bound ``(B, 1, max_pages, 1)`` table — a
    view of the declared layout (size-1 axes dropped), never a copy."""
    return buf.as_strided((b, int(ir_t.get_dim()[2])), _table_stride(ir_t), buf.storage_offset())


def _epilogue_gate_ctor_kwargs(facts: "ga.SdpaGraphFacts", ctor_params: frozenset, exec_params: frozenset, engine_name: str) -> dict:
    """The standalone adapter's gate / Amax_O constructor kwargs for these facts.

    Contract (frozen, PR-A): ``SdpaFwdDsl.__init__(..., sample_gate=None,
    has_amax_o=True)`` and ``execute(..., gate=None)``.  All are
    FEATURE-DETECTED on the adapter class so a row whose adapter predates them
    keeps lowering unchanged:

    * ``sample_gate`` -- only when the graph carries the gate tail.  An adapter
      without the constructor keyword, or whose ``execute()`` cannot take the
      ``gate=`` buffer (never run the gated specialization without handing it
      G: that would silently write the un-gated O), cannot serve the tail, so
      that is a typed decline (``NotImplementedError`` advances the build walk)
      rather than a ``TypeError`` out of the constructor -- raised HERE, before
      the constructor and the kernel JIT.  Normally unreachable: mismatch()
      admitted the gate only on rows whose adapter carries both.
    * ``has_amax_o`` -- quantized graphs only: ``False`` when the graph did not
      request ``Amax_O`` (facts.amax_o_t is a REAL set_output(True) tensor or
      None), which lets the kernel fold its amax atomic out instead of writing
      a buffer nobody reads.  Half graphs never pass it (the legacy ``True``
      default is exactly their semantics).
    """
    out: dict = {}
    if facts.has_epilogue_gate:
        if "sample_gate" not in ctor_params:
            raise NotImplementedError(f"{engine_name}: this adapter does not carry the epilogue gate (no sample_gate)")
        if "gate" not in exec_params:
            raise NotImplementedError(f"{engine_name}: the adapter's execute() does not accept the epilogue gate (gate=)")
        out["sample_gate"] = ga.tensor_desc_from_ir(facts.epilogue_gate_t, name="gate")
    if (facts.is_fp8 or facts.is_mxfp8) and "has_amax_o" in ctor_params:
        out["has_amax_o"] = facts.amax_o_t is not None
    return out


def _thd_offsets_are_cu_seq_lens(facts):
    """Every bound offset is its side's cu_seq_len tensor in whole tokens (multiplier == token stride), so the origins are
    the length prefixes on every execute and replay."""

    def same(a, b):
        return a is b or (getattr(a, "uid_assigned", False) and getattr(b, "uid_assigned", False) and a.get_uid() == b.get_uid())

    for name in ("q", "k", "v", "o", "stats"):
        tensor = getattr(facts, name + "_t")
        offset = getattr(tensor, "ragged_offset", None) if tensor is not None else None
        if offset is None:
            continue
        cu = facts.cu_seq_kv_t if name in ("k", "v") else facts.cu_seq_q_t
        if cu is None or not same(offset, cu) or int(tensor.get_ragged_offset_multiplier() or 1) != int(tensor.get_stride()[2]):
            return False
    return True


def _thd_offsets_unread(facts, api, samples_offsets):
    """A THD graph whose bound offsets may be padded (they are not the cu_seq_len tensors themselves) on a leg they never
    reach: no per-port origins, no sampled offsets (``samples_offsets``), not the decode leg. Such a leg addresses each
    sequence at the length prefixes and would mis-address a padded layout."""
    if not facts.thd or samples_offsets or getattr(api, "thd_decode_leg", False) or getattr(api, "_thd_origin_specs", None) is not None:
        return False
    from .thd_origins import graph_origin_specs

    return not (all(origin is None for origin in graph_origin_specs(facts)) or _thd_offsets_are_cu_seq_lens(facts))


def unbounded_override_split(facts) -> bool:
    """A nonpaged half THD graph under shape overrides with no total-Q bound: its declared B x S_q bounds no partial workspace,
    so a split reserves a fixed row budget, and a launch whose bound Q tokens leave fewer than two partials of it runs the
    plan's unsplit sibling instead (one prepared call; the binder picks by the bound tokens)."""
    return (
        facts.thd
        and not facts.has_paged_kv
        and facts.shape_overrides
        and facts.max_total_seq_len_q is None
        and facts.dtype in (cudnn.data_type.BFLOAT16, cudnn.data_type.HALF)
        and not (facts.is_fp8 or facts.is_mxfp8)
        and getattr(cudnn._pybind_module._SdpaThdBinder, "supports_unsplit_sibling", False)
    )


def device_split_domain(capabilities, facts) -> bool:
    """SPLIT_KV_RUNTIME's graphs (SM100 / SM103 D128 THD, paged or :func:`unbounded_override_split`, not batch-invariant, no
    K/V side scales): the kernel picks the split count per launch. NVFP4 and per-key-scale K/V keep a compile-time count (the
    runtime-count host binds no scale pointers)."""
    from .heuristics import SM100_PAGED_D128_WIDE_CCS

    d128 = (facts.d_qk, facts.d_v) == (128, 128)
    return (
        capabilities.sm_lo == 100
        and not capabilities.batch_invariant
        and facts.device_cc in SM100_PAGED_D128_WIDE_CCS
        and facts.thd
        and (facts.has_paged_kv or unbounded_override_split(facts))
        and not _thd_decode_leg(capabilities, facts)
        and d128
        and facts.kv_block_descale_k_t is None
        and not facts.kv_descale_token_head
    )


def _device_split_admits(capabilities, facts, knobs) -> bool:
    """SPLIT_KV_RUNTIME on a split plan of :func:`device_split_domain`. Of the implementations only the single-Q contract serves
    it; the policy row, which names no implementation, generates it for that one."""
    from .kernels.sm100.d128_f16_single_q.contract import NAME as _single_q

    return capabilities.implementation in ("", _single_q) and (knobs.split_kv or 1) > 1 and device_split_domain(capabilities, facts)


# Rows whose plans serve a runtime attn_scale of any sign, by the facts they serve it on.
_ANY_SIGN_RUNTIME_SCALE = {
    **{
        owner.NAME: (lambda facts: True)
        for owner in (_small_half_multi_q, _sm100_lookahead_owner, _sm100_2x2_owner, _sm107_2x2_owner)
        if owner.RUNTIME_SCALE_SIGN
    },
    _sm90_d128_owner.NAME: _sm90_d128_owner.signed_runtime_scale,
}


def any_sign_runtime_scale_engine(spec: EngineSpec, facts: "ga.SdpaGraphFacts") -> Optional[str]:
    """The first other offered row that admits these facts and serves a runtime attn_scale of any sign, as "<id> (<name>)"."""
    from cudnn.engines.manifest import offered_engine_id

    for other in ENGINE_SPECS:
        serves = _ANY_SIGN_RUNTIME_SCALE.get(other.name)
        if other.name == spec.name or serves is None or not serves(facts) or mismatch(other.capabilities, facts) is not None:
            continue
        engine_id = offered_engine_id(other.name)
        if engine_id is not None:
            return f"{engine_id} ({other.name})"
    return None


def lower_dsl_prefill(
    spec: EngineSpec,
    facts: "ga.SdpaGraphFacts",
    knobs: Optional[SdpaFwdKnobs] = None,
    api_type: str = _SM100,
    selected_kernel=None,
):
    """Lower one selected SDPA prefill engine through its DSL adapter.

    Every architecture adapter implements the same constructor and execution
    interface — the keyword contract is declared as ``SdpaFwdDsl.execute``.
    ``EngineSpec.lower`` may bind a different implementation through
    ``api_type``; descriptor conversion, adapter lifecycle, variant-pack binding,
    and launch construction remain shared here.
    """
    from cudnn.sdpa.fwd.api_dsl import _parameter_names, _torch_stream_context

    lowering_row_name = getattr(selected_kernel, "lowering_row_name", "sdpa_fwd_prefill_sm100") if selected_kernel is not None else spec.name
    seq_q_t = facts.seq_q_t if facts.padded else None
    seq_kv_t = facts.seq_kv_t if facts.padded else None
    # Mirrors the seq_q_lens_present constructor argument below: a dense padded
    # graph carrying per-batch Q lengths compiles the kernel's trim
    # specialization (every kernel has one), and execute forwards the buffer
    # (THD sources cu_seqlens from it instead).
    seq_q_lens_present = facts.padded and not facts.thd and (facts.seq_q_t is not None or facts.cu_seq_q_t is not None)
    api_cls = _adapter(api_type)
    _ctor_params = _parameter_names(api_cls.__init__)
    _exec_params = _parameter_names(api_cls.execute)
    api = api_cls(
        sample_q=ga.tensor_desc_from_ir(facts.q_t, name="q"),
        sample_k=ga.tensor_desc_from_ir(facts.k_t, name="k"),
        sample_v=ga.tensor_desc_from_ir(facts.v_t, name="v"),
        sample_o=ga.tensor_desc_from_ir(facts.o_t, name="o"),
        sample_lse=ga.tensor_desc_from_ir(facts.stats_t, "lse") if facts.stats_t is not None else None,
        # A right-widened band lowers as the causal mask with a BAND_RIGHT
        # diagonal offset (facts.causal is False when right_bound > 0).
        is_causal=facts.causal or facts.right_band_widening,
        causal_bottom_right=facts.bottom_right,
        window_size_left=facts.window_left,
        window_size_right=(facts.right_bound if facts.right_band_widening else None),
        scale_softmax=None if facts.attn_scale_prefolded else facts.scale,  # the fold: Q carries the scale
        seq_kv_lens_present=facts.padded,
        # Dense padded-Q trim (q rows >= seq_len_q[b] -> O := 0, LSE := -inf):
        # enabled whenever a dense padded graph carries per-batch Q lengths.
        # THD carries Q lengths via cu_seqlens; support is selected per native
        # flavor above because only kernels with a quantized Q-length ABI consume it.
        seq_q_lens_present=seq_q_lens_present,
        # The selected length form is static; execute binds the original
        # (B,) lengths or (B+1,) prefixes without host reads or conversion.
        cu_seq_q_lens=facts.cu_seq_q_t is not None,
        cu_seq_kv_lens=facts.cu_seq_kv_t is not None,
        has_sink=facts.has_sink,
        stats_log2=facts.has_stats_log2,
        thd=facts.thd,
        # THD Stats without ragged offsets = FlashInfer's per-batch padded (b, s_max, h) buffer
        thd_stats_padded=(facts.thd and facts.stats_t is not None and getattr(facts.stats_t, "ragged_offset", None) is None),
        # The decode tile's ragged-Q leg reads the ragged offsets on device as
        # token rows: the (Q, O, Stats) elements-per-token divisors it divides by.
        **(
            {"ragged_divisors": _thd_decode_leg_divisors(facts), "ragged_offsets_int64": _thd_decode_leg_int64(facts)}
            if (_thd_decode_leg(spec.capabilities, facts) and "ragged_divisors" in _ctor_params)
            else {}
        ),
        # Caller-declared packed token totals (issue #624): when present the
        # adapter binds EXACT token extents instead of the buffer-derived
        # capacity, putting an over-allocated buffer's uninitialized tail out
        # of TMA reach. Only ever tightens (see _thd_declared_total).
        max_total_seq_len_q=facts.max_total_seq_len_q,
        max_total_seq_len_kv=facts.max_total_seq_len_kv,
        # Paged KV: K/V samples are the page pools; the adapter needs the page
        # geometry and the declared KV maximum the masks clamp against.
        paged_page_size=facts.page_size if facts.has_paged_kv else 0,
        paged_max_seq_len_kv=facts.s_kv if facts.has_paged_kv else None,
        # The tables' declared (batch, page) strides — the (B, 1, max_pages, 1)
        # IR tensor's axes 0 and 2 — so batch-innermost / padded tables bind
        # as views.
        paged_table_stride=_table_stride(facts.paged_k_table_t) if facts.has_paged_kv else None,
        paged_table_v_stride=_table_stride(facts.paged_v_table_t) if facts.has_paged_kv else None,
        dtype_o=facts.dtype_o if (facts.is_mxfp8 or facts.is_fp8) else None,
        pertensor_fp8=facts.is_fp8,
        # Block-scaled O: the sf_o output's declared geometry selects the
        # per-(b,h)-plane or token-major scale-factor layout (see
        # SdpaFwdDsl._sf_o_geometry).
        sample_sf_o=ga.tensor_desc_from_ir(facts.sf_o_t, name="sf_o") if facts.sf_o_t is not None else None,
        # MXFP8 input: scale_o is a python-only OPTIONAL input (the FP4 global
        # scale) and its presence is a compile form of the kernel (identity fold
        # otherwise). The per-tensor FP8 op's scale_o is a required execute operand.
        sample_scale_o=ga.tensor_desc_from_ir(facts.scale_o_t, name="scale_o") if (facts.is_mxfp8 and facts.scale_o_t is not None) else None,
        sched_policy=knobs.sched_policy if knobs is not None else None,
        tile_m=knobs.tile_m if knobs is not None else None,
        tile_n=knobs.tile_n if knobs is not None else None,
        # The legacy adapter's wide-half cga parameter means MMA group. The
        # explicit engine exposes the physical cluster and lowers its fixed
        # pair here; the selected config remains the source of launch geometry.
        cga=getattr(selected_kernel, "cta_group", knobs.cga if knobs is not None else None),
        pack_gqa=knobs.pack_gqa if knobs is not None else None,
        split_kv=knobs.split_kv if knobs is not None else None,
        **({"split_kv_runtime": True} if knobs is not None and knobs.split_kv_runtime else {}),
        # Fix the work-item form before the adapter computes bias budgets.
        # Deferring this to configure_params would validate the default body
        # and only later substitute the explicitly selected one.
        **({"n_chunk": selected_kernel.n_chunk} if hasattr(selected_kernel, "n_chunk") else {}),
        **(
            {"softmax_wgs": selected_kernel.softmax_wgs}
            if hasattr(selected_kernel, "softmax_wgs")
            else ({"softmax_wgs": 1} if knobs is not None and knobs.warp_spec_cfg == 1 else {})
        ),
        **({"swap_ab": knobs.swap_ab} if knobs is not None and knobs.swap_ab is not None else {}),
        # CLUSTER_K_REDUCE: forwarded only when SET (mismatch admitted it on this row), so only an adapter that declares it sees it.
        **({"cluster_reduce": True} if knobs is not None and knobs.cluster_reduce else {}),
        # A placement that declares the programmatic-dependent-launch form (the SM100 batch-invariant swap-AB decode tile).
        **({"use_pdl": True} if getattr(selected_kernel, "use_pdl", False) else {}),
        # BATCH_INVARIANT: forwarded only by a batch-invariant row, so only the adapter that serves the class sees it.
        **({"batch_invariant": True} if spec.capabilities.batch_invariant else {}),
        # Dense shape overrides: forwarded only to the SM90 multi-Q and three-warpgroup owners and the SM80 K-prefetch body, the dense bodies that read live extents.
        **(
            {"dense_bounded": True}
            if facts.shape_overrides and not facts.thd and spec.name in (_sm90_d128_owner.NAME, _sm90_three_wg_owner.NAME, _sm80_k_prefetch.NAME)
            else {}
        ),
        # FP8 K/V descale_v: compiled in only when the graph declares it (kv_descales admitted the row).
        **({"o_scale": True} if facts.kv_descale_v_t is not None and not facts.kv_descale_token_head else {}),
        # Per-(token, KV head) FP8 K/V descales: forwarded only when SET (kv_descales admitted "token_head" on the row).
        **({"kv_scale_th": True} if facts.kv_descale_token_head else {}),
        # NVFP4 K/V's V block-scale layout: forwarded only when SET (the row's nvfp4_kv_d_shapes admitted it).
        **({"nvfp4_v_sf_swizzled": True} if facts.kv_block_descale_v_swizzled else {}),
        softmax_precision=facts.softmax_precision,  # op attribute (None = the f32 pipeline)
        # Op attribute attn_scale_prefolded -> the adapter's softmax_scale_prefolded (the row's
        # attn_scale_prefolded_d_shapes claim gated it; every forward adapter declares the kwarg).
        softmax_scale_prefolded=facts.attn_scale_prefolded,
        # Op attribute causal_exclude_own_block -> the adapter's kwarg of the same name.  Forwarded only when
        # SET: the row's causal_exclude_own_block_d_shapes claim gated it, so only an adapter declaring it sees it.
        **({"causal_exclude_own_block": facts.causal_exclude_own_block} if facts.causal_exclude_own_block else {}),
        # Epilogue gate (sample_gate=) and the Amax_O fold-out (has_amax_o=):
        # feature-detected on the adapter's constructor, see the helper.
        **_epilogue_gate_ctor_kwargs(facts, _ctor_params, _exec_params, spec.name),
        # SM80 reads physical element offsets independently of logical lengths.
        **(
            {
                **{
                    "sample_ragged_"
                    + ("lse" if name == "stats" else name): (
                        ga.tensor_desc_from_ir(getattr(getattr(facts, name + "_t"), "ragged_offset"), name="ragged_" + name)
                        if getattr(getattr(facts, name + "_t"), "ragged_offset", None) is not None
                        else None
                    )
                    for name in ("q", "k", "v", "o", "stats")
                },
                "ragged_offset_multipliers": tuple(
                    int(t.get_ragged_offset_multiplier() or 1) if t is not None else 1 for t in (facts.q_t, facts.k_t, facts.v_t, facts.o_t, facts.stats_t)
                ),
            }
            if facts.thd and "sample_ragged_q" in _ctor_params
            else {}
        ),
        # Score side outputs (score_max / score_sum_exp): plan-time state of the adapter like
        # sample_lse (None compiles the store out).  Forwarded only to a constructor that declares
        # them -- every other row's mismatch declined the ports already (the row-level flags).
        **(
            {
                "sample_score_max": ga.tensor_desc_from_ir(facts.score_max_t, name="score_max") if facts.score_max_t is not None else None,
                "sample_score_sum_exp": ga.tensor_desc_from_ir(facts.score_sum_exp_t, name="score_sum_exp") if facts.score_sum_exp_t is not None else None,
            }
            if "sample_score_max" in _ctor_params
            else {}
        ),
        # SM80-only PLAN-TIME axes (bias presence/dtype are compile-time
        # specializations of that template): forwarded only to adapters whose
        # constructor declares them — every other row's mismatch gated the
        # operands off already.
        **(
            {
                "bias_present": facts.bias_t is not None,
                "bias_fp32": facts.bias_t is not None and facts.bias_t.get_data_type() == cudnn.data_type.FLOAT,
            }
            if "bias_present" in _ctor_params
            else {}
        ),
        # The resident-block arm (the DSL adapters): the bias and the per-key mask are plan-time SAMPLES like
        # sample_lse (their presence is a compile-time arm of the kernel); forwarded only to a constructor that
        # declares them -- every other row's mismatch declined the operands already.
        **({"sample_bias": ga.tensor_desc_from_ir(facts.bias_t, name="bias")} if ("sample_bias" in _ctor_params and facts.has_bias) else {}),
        **({"sample_kv_mask": ga.tensor_desc_from_ir(facts.kv_mask_t, name="kv_mask")} if ("sample_kv_mask" in _ctor_params and facts.has_kv_mask) else {}),
        **({"sample_key_mask": ga.tensor_desc_from_ir(facts.key_mask_t, name="key_mask")} if facts.has_key_mask else {}),
        # A device-resident attn_scale: the kernel loads it (mismatch admitted it for this row only).
        **({"device_scale": True} if (facts.dynamic_scale and ga.device_scale(facts)) else {}),
    )
    # The immutable implementation selection is attached before support or
    # compilation; the shared host code consumes it without choosing again.
    api._selected_kernel = selected_kernel
    # Per-key K / V scales are bound by the graph's side-scale binding; the SM90 stand-alone execute() has no operand for them.
    api._graph_binds_kv_scale_th = bool(facts.kv_descale_token_head)
    # The plan's count-1 launches run its unsplit sibling (attached below), so the partials keep a fixed row budget.
    api._unsplit_sibling = bool(knobs is not None and knobs.split_kv_runtime and unbounded_override_split(facts))
    if lowering_row_name in SM80_KERNEL_ROWS:
        # Graph carriers expose raw storage; the declaration owns the sink's
        # head pitch, independently of the carrier's observed dimensions.
        api._sm80_sink_stride = int(facts.sink_t.get_stride()[1]) if facts.has_sink else None
    if facts.thd and lowering_row_name in SM80_KERNEL_ROWS:
        # No ragged declaration means the port keeps its dense batch pitch.
        api._thd_origin_batch_strides = tuple(
            int(t.get_stride()[0]) if t is not None and getattr(t, "ragged_offset", None) is None and not (facts.has_paged_kv and i in (1, 2)) else None
            for i, t in enumerate((facts.q_t, facts.k_t, facts.v_t, facts.o_t, facts.stats_t))
        )
    api.check_support()  # raises ValueError / NotImplementedError if unsupported
    if facts.thd and lowering_row_name in SM80_KERNEL_ROWS:
        # Variant-pack buffers may be flat or capacity-shaped; the graph's
        # Stats descriptor, rather than the carrier's shape, owns the packing.
        api._thd_lse_raw_storage = True
    if getattr(api, "thd_decode_leg", False):
        # Physical offsets choose addresses; declared Q lengths choose live rows.
        api._ragged_q_lens = 2 if facts.cu_seq_q_t is not None else 1 if facts.seq_q_t is not None else 0
    if (
        (
            facts.thd
            and lowering_row_name not in SM80_KERNEL_ROWS  # the SM80 bodies sample the offsets themselves, on every part
            and not getattr(api, "thd_decode_leg", False)
            and facts.epilogue_gate_t is None
            and (facts.device_cc in _THD_ORIGIN_CCS or (facts.device_cc == (10, 7) and facts.d_qk == 128 and not (facts.is_fp8 or facts.is_mxfp8)))
            and (facts.d_qk, facts.d_v) in ((128, 128), (256, 256), SM100_NATIVE_D576_SHAPE)
            and (
                (
                    not (facts.is_fp8 or facts.is_mxfp8)
                    and (
                        (
                            (
                                api.split_kv == 1
                                or (facts.d_qk, facts.d_v) == SM100_NATIVE_D576_SHAPE
                                or ((facts.d_qk, facts.d_v) == (256, 256) and facts.has_paged_kv and api.packed_thd_split)
                            )
                            and api.cga in (None, 2)
                        )
                        or (
                            facts.d_qk == 128
                            and api.cga == 1
                            and (
                                facts.has_paged_kv
                                or api.packed_thd_split
                                or (facts.device_cc == (10, 7) and api.split_kv == 1)
                                or (api.split_kv == 1 and sm100_nonpaged_d128_thd_single_cta_leg(spec.capabilities, facts, cga=1, split_kv=1))
                            )
                        )
                    )
                )
                or (facts.is_fp8 and (facts.has_paged_kv or (facts.d_qk, facts.d_v) in ((128, 128), (256, 256))) and api.split_kv == 1)
            )
        )
        or (
            # D64 shares D128's origin-aware body: paged, packed, or unsplit.
            # Explicit live lengths must not replace the graph's Q/O/Stats
            # addresses, including when the split scratch is compact.
            facts.thd
            and not getattr(api, "thd_decode_leg", False)
            and facts.epilogue_gate_t is None
            and lowering_row_name == "sdpa_fwd_prefill_sm100"
            and facts.device_cc in _THD_ORIGIN_CCS
            and (facts.d_qk, facts.d_v) == (64, 64)
            and facts.dtype in (cudnn.data_type.HALF, cudnn.data_type.BFLOAT16)
            and (facts.has_paged_kv or api.pack_gqa or api.split_kv == 1)
        )
        or (
            # Native D64 and paged D192 use the same per-port origins as native D128.
            facts.thd
            and facts.epilogue_gate_t is None
            and lowering_row_name == "sdpa_fwd_prefill_sm107"
            and (api._rubin_native_d64_pack_leg() or api._rubin_native_d192_multi_q_leg())
        )
        or (
            facts.thd
            and facts.epilogue_gate_t is None
            and lowering_row_name in ("sdpa_fwd_prefill_sm100", "sdpa_fwd_prefill_sm107")
            and facts.device_cc in (*_THD_ORIGIN_CCS, (10, 7))
            and (
                (facts.d_qk, facts.d_v) == (192, 128)
                or (lowering_row_name == "sdpa_fwd_prefill_sm100" and facts.device_cc in _THD_ORIGIN_CCS and api.flavor == (192, 128))
                or ((facts.d_qk, facts.d_v) == (64, 64) and api.packed_thd_split)
                or ((facts.d_qk, facts.d_v) == (256, 256) and api.packed_thd_split and api.cga in (None, 2))
            )
            and facts.dtype in (cudnn.data_type.HALF, cudnn.data_type.BFLOAT16)
            and not facts.has_paged_kv
        )
        or (
            # Native D256 unsplit uses sequence-local maps for independent
            # Q/K/V/O origins, including interior padding in every port.
            facts.thd
            and facts.epilogue_gate_t is None
            and lowering_row_name == "sdpa_fwd_prefill_sm107"
            and facts.device_cc == (10, 7)
            and (facts.d_qk, facts.d_v) == (256, 256)
            and facts.dtype in (cudnn.data_type.HALF, cudnn.data_type.BFLOAT16)
            and not facts.has_paged_kv
            and not api.pack_gqa
            and api.split_kv == 1
            and api.cga in (None, 2)
        )
        or (
            facts.thd
            and lowering_row_name in ("sdpa_fwd_prefill_sm100", "sdpa_fwd_prefill_sm100_fp8")
            and api.flavor == (512, 512)
            and (
                not facts.has_paged_kv
                or (lowering_row_name == "sdpa_fwd_prefill_sm100" and facts.device_cc in _THD_ORIGIN_CCS and not (facts.is_fp8 or facts.is_mxfp8))
            )
            and facts.epilogue_gate_t is None
            and api.split_kv == 1
        )
        or (
            facts.thd
            and lowering_row_name == "sdpa_fwd_prefill_sm107"
            and api.flavor == (512, 512)
            and (not facts.has_paged_kv or api._rubin_native_d512_leg())
            and facts.epilogue_gate_t is None
            and api.split_kv == 1
        )
        or (
            # The unsplit D128 multi-Q body at the head sizes it serves below D128 (D96).
            facts.thd
            and not getattr(api, "thd_decode_leg", False)
            and lowering_row_name == "sdpa_fwd_prefill_sm100"
            and facts.device_cc in _THD_ORIGIN_CCS
            and api.flavor == (128, 128)
            and not facts.has_paged_kv
            and facts.dtype in (cudnn.data_type.HALF, cudnn.data_type.BFLOAT16)
            and facts.epilogue_gate_t is None
            and api.split_kv == 1
            and api.cga in (None, 2)
        )
        or (
            # Paged D192/V128: Q/O/Stats read the origins, K/V keep the block-table walk.
            facts.thd
            and lowering_row_name == "sdpa_fwd_prefill_sm100"
            and facts.device_cc in _THD_ORIGIN_CCS
            and api.flavor == (192, 128)
            and facts.has_paged_kv
            and facts.dtype in (cudnn.data_type.HALF, cudnn.data_type.BFLOAT16)
            and facts.epilogue_gate_t is None
            and api.split_kv == 1
        )
        or (
            # The unsplit SM100 lookahead at the head sizes it serves below D256 (D192/V192).
            facts.thd
            and lowering_row_name == "sdpa_fwd_prefill_sm100"
            and facts.device_cc in _THD_ORIGIN_CCS
            and api.flavor == (256, 256)
            and not facts.has_paged_kv
            and not (facts.is_fp8 or facts.is_mxfp8)
            and facts.epilogue_gate_t is None
            and api.split_kv == 1
            and api.cga in (None, 2)
        )
        or (
            # The SM100 lookahead over page pools (shared on Rubin), at D256 and its envelopes (D192/V192).
            facts.thd
            and (lowering_row_name == "sdpa_fwd_prefill_sm107" or (lowering_row_name == "sdpa_fwd_prefill_sm100" and facts.device_cc in _THD_ORIGIN_CCS))
            and api.flavor == (256, 256)
            and facts.has_paged_kv
            and not (facts.is_fp8 or facts.is_mxfp8)
            and facts.epilogue_gate_t is None
            and (api.split_kv == 1 or api.packed_thd_split)
        )
        or (
            facts.thd
            and lowering_row_name == "sdpa_fwd_prefill_sm107_fp8"
            and api.flavor in ((128, 128), (192, 128), (256, 256), (512, 512))
            and not facts.has_paged_kv
            and facts.epilogue_gate_t is None
            and api.split_kv == 1
        )
        or (
            facts.thd
            and lowering_row_name == "sdpa_fwd_prefill_sm107_mxfp8"
            and api.flavor == (256, 256)
            and not facts.has_paged_kv
            and facts.epilogue_gate_t is None
            and api.split_kv == 1
        )
        or (
            facts.thd
            and lowering_row_name in ("sdpa_fwd_prefill_sm100_fp8", "sdpa_fwd_prefill_sm100_mxfp8")
            and api.flavor == (192, 128)
            and not facts.has_paged_kv
            and facts.epilogue_gate_t is None
            and api.split_kv == 1
        )
        or (
            facts.thd
            and lowering_row_name == "sdpa_fwd_prefill_sm100_mxfp8"
            and api.flavor in ((128, 128), (256, 256), (512, 512))
            and not facts.has_paged_kv
            and facts.epilogue_gate_t is None
            and api.split_kv == 1
        )
        or (facts.thd and lowering_row_name == "sdpa_fwd_prefill_sm120" and facts.dtype in (cudnn.data_type.HALF, cudnn.data_type.BFLOAT16))
        or (facts.thd and lowering_row_name in ("sdpa_fwd_prefill_sm120_fp8", "sdpa_fwd_prefill_sm120_mxfp8"))
        or (
            # The SM90 row (f16/bf16, nonpaged, unsplit, ungated by its capabilities) reads every
            # port's offsets: its setup launch builds per-sequence K/V/O maps at the origins.
            facts.thd
            and lowering_row_name == "sdpa_fwd_prefill_sm90"
        )
        or (
            # The SM100 batch-invariant class lowers every THD graph to the fused one-CTA single-Q leg, which reads each
            # port's origins whatever its head grouping, sink or window.
            facts.thd
            and getattr(selected_kernel, "implementation", None) == _sm100_bi_owner.NAME
        )
    ):
        from .thd_origins import graph_origin_specs

        api._thd_origin_specs = graph_origin_specs(facts)
        if lowering_row_name == "sdpa_fwd_prefill_sm90" and all(origin is None for origin in api._thd_origin_specs):
            api._thd_origin_specs = None  # no port binds offsets: the packed layout and its B + 3 maps
    if (
        facts.thd
        and getattr(api, "pack_gqa", False)
        and getattr(api, "_thd_origin_specs", None) is None
        and _config_sm107.supports_paged_thd_pack_gqa(
            getattr(api, "flavor", None),
            device_cc=facts.device_cc,
            fp8=facts.is_fp8 or facts.is_mxfp8,
            thd=True,
            paged=facts.has_paged_kv,
            split_kv=getattr(api, "split_kv", None) or 1,
            cga=getattr(api, "cga", None),
        )
    ):
        # Packing over page pools addresses Q/O/Stats only through the physical origins; never fall back to prefix(lengths).
        raise NotImplementedError("packed THD over page pools on SM107 lowers only with physical Q/O/Stats origins")
    elif _thd_offsets_unread(facts, api, "sample_ragged_q" in _ctor_params):
        raise NotImplementedError(f"{spec.name}: this leg does not read the THD ragged offsets bound by the graph (padded layouts would be mis-addressed)")
    if facts.shape_overrides:
        reason = _prepared_decline_reason(spec.capabilities, facts, getattr(api, "split_kv", 1))
        if reason is not None:
            raise NotImplementedError(reason)
    # Check explicit caller workspace limit before invoking CuTe JIT compilation so tight or zero-workspace
    # builds skip oversized plans without unnecessary compilations.
    limit = getattr(facts, "build_workspace_limit", None)
    if limit is not None:
        need = api.scratch_workspace_bytes()
        if need > limit:
            raise NotImplementedError(f"{spec.name} needs {need} workspace bytes, over the {limit} limit")
    api.compile()
    device_scale = bool(getattr(api, "device_scale", False))
    if facts.dynamic_scale and not api.runtime_scale_sign:
        api.any_sign_engine = any_sign_runtime_scale_engine(spec, facts)
    # The template file that serves this plan (e.g. "prefill_d256_f16" vs the
    # decode-shaped "decode_d256_f16"), when the adapter records one.
    kernel_template = getattr(api, "kernel_template", None)
    # ... and the softmax arms that template traced (api_dsl.softmax_arms_of), when the adapter records them.
    softmax_arms = getattr(api, "softmax_arms", None)
    # ... and the loaded kernel MODULE itself (its PACK / split / paged constants are the geometry the plan
    # really runs: HEADS_PER_TILE, CFG.SPLIT_KV, PAGED_KV), when the adapter keeps one.
    kernel_module = getattr(api, "_k_mod", None)
    implementation_config = None
    if hasattr(selected_kernel, "compiled_mismatch"):
        implementation_config, why = selected_kernel.compiled_mismatch(kernel_template, kernel_module.PARAMS, knobs)
        if why is not None:
            raise RuntimeError(f"{spec.name}: compiled implementation disagrees with the selected configuration ({why}): {implementation_config}")
    elif selected_kernel is not None:
        cfg = kernel_module.CFG
        params = kernel_module.PARAMS
        implementation_config = dict(
            template=kernel_template,
            target="sm" + "".join(map(str, facts.device_cc)),
            query_tile=getattr(cfg, "N_Q", getattr(cfg, "TILE_M", None)),
            cga=getattr(cfg, "CGA_M", 1),
            cta_group=getattr(cfg, "CTA_MMA", 1),
            cluster_m=getattr(cfg, "CGA_M", 1),
            scheduler=getattr(cfg, "SCHEDULER_POLICY", SCHED_NATURAL),
            pack_group=getattr(cfg, "PACK_G", cfg.QH_PER_KH if cfg.PACK_GQA else 1),
            # a runtime-split kernel carries a canonical count; the plan's count is the launch argument
            split_kv=knobs.split_kv if getattr(params, "runtime_split", False) else cfg.SPLIT_KV,
            # whether the split's partials are reduced inside the launch (one launch) or by the separate pass
            cluster_reduce=bool(getattr(api, "_cluster_combine", False)),
        )
        if hasattr(selected_kernel, "persist"):
            # a selection that chooses persistent CTAs (the FP8 swap-AB 64-row body): whether the compiled kernel has them
            implementation_config["persistent"] = bool(getattr(params, "decode_persist", 0))
        # A kernel whose in-launch reduction is the plan's CLUSTER_K_REDUCE knob must have compiled the selected form.
        reduce_by_knob = bool(getattr(kernel_module, "CLUSTER_COMBINE_BY_KNOB", False))
        if (
            kernel_template != selected_kernel.template
            or implementation_config["query_tile"] != selected_kernel.query_tile
            or implementation_config["cga"] != knobs.cga
            or (hasattr(selected_kernel, "cta_group") and implementation_config["cta_group"] != selected_kernel.cta_group)
            or (hasattr(selected_kernel, "cluster_m") and implementation_config["cluster_m"] != selected_kernel.cluster_m)
            or implementation_config["scheduler"] != knobs.sched_policy
            or (params.split_kv > 1) != ((knobs.split_kv or 1) > 1)
            or (not getattr(params, "runtime_split", False) and params.split_kv != knobs.split_kv)
            or bool(params.pack_gqa) != bool(knobs.pack_gqa)
            or (reduce_by_knob and implementation_config["cluster_reduce"] != bool(knobs.cluster_reduce))
            or implementation_config.get("persistent", False) != bool(getattr(selected_kernel, "persist", False))
        ):
            raise RuntimeError(f"{spec.name}: compiled implementation disagrees with the selected configuration: {implementation_config}")

    # Workspace requirement for the compiled geometry: every per-execute scratch
    # buffer is carved from the CALLER's workspace, so its size is fixed here at
    # build time and recorded on the executor as ``workspace_bytes`` — that
    # number is what the plan's CompiledPlan.get_workspace_size() reports.
    #   - api-level scratch (api.scratch_workspace_bytes()): the dense padded
    #     [seq_kv|seq_q] combine and the THD metadata/LSE buffers.
    # No dummy-LSE chunk: every lower_dsl_prefill row is lse_optional (the
    # kernels None-specialize the LSE argument and compile the store out), so
    # a stats-less graph binds no LSE buffer at any level.
    api_scratch_bytes = api.scratch_workspace_bytes()
    total_workspace_bytes = api_scratch_bytes

    # SM80-only feature operand (bias): the row's capability gate admitted it,
    # and the adapter's execute() declares the matching optional keyword —
    # forwarded below only when both hold. ALiBi / block_mask / score-stats
    # graphs never reach a FROST row (every capability row declines them, so
    # the backend serves them).
    # (A gated graph on an adapter whose execute() lacks ``gate=`` was declined
    # by _epilogue_gate_ctor_kwargs BEFORE the constructor and the JIT above.)
    _extra_exec_keys = {"bias_tensor", "gate", "kv_mask_tensor", "key_mask_tensor"} & _exec_params

    binding = ga.SdpaBinding(
        q=facts.q_t,
        k=facts.k_t,
        v=facts.v_t,
        o=facts.o_t,
        stats=facts.stats_t,
        sink_token=facts.sink_t,
        seq_len_kv=seq_kv_t,
        seq_len_q=seq_q_t,
        cu_seq_len_q=facts.cu_seq_q_t,
        cu_seq_len_kv=facts.cu_seq_kv_t,
        paged_k_table=facts.paged_k_table_t,
        paged_v_table=facts.paged_v_table_t,
        bias=facts.bias_t,
        # The per-key boolean mask: a bound operand of a row whose adapter folds it (the Rubin small tiles).
        kv_mask=facts.kv_mask_t if "kv_mask_tensor" in _extra_exec_keys else None,
        key_mask=facts.key_mask_t if "key_mask_tensor" in _extra_exec_keys else None,
        sf_q=facts.sf_q_t,
        sf_k=facts.sf_k_t,
        sf_v=facts.sf_v_t,
        amax_o=facts.amax_o_t,
        sf_o=facts.sf_o_t,
        descale_q=facts.descale_q_t,
        # The per-tensor FP8 graph's quant descales, or the half graph's FP8 K/V descales (host scalars read at execute).
        descale_k=facts.descale_k_t if facts.descale_k_t is not None else facts.kv_descale_k_t,
        descale_v=facts.descale_v_t if facts.descale_v_t is not None else facts.kv_descale_v_t,
        scale_o=facts.scale_o_t,
        descale_s=facts.descale_s_t,
        scale_s=facts.scale_s_t,
        # The gate tail's G is a REQUIRED bound operand; its virtual O_v and s
        # never are (facts.o_t already points at the mul output).
        gate=facts.epilogue_gate_t,
        # Score side outputs: bound operands of a row that serves them (the plan then requires their
        # buffers); a row whose adapter has no such operand never reaches here with the ports set.
        score_max=facts.score_max_t if "sample_score_max" in _ctor_params else None,
        score_sum_exp=facts.score_sum_exp_t if "sample_score_max" in _ctor_params else None,
        # THD ragged offsets: bound operands of the decode tile's ragged-Q leg
        # (read on device as the row bases). The SM100 half D128/D256 unsplit
        # CGA2 prefill path also binds independent origins for all five ports.
        # A stats-less graph has no Stats offsets.
        ragged_q=getattr(facts.q_t, "ragged_offset", None) if facts.thd else None,
        ragged_k=getattr(facts.k_t, "ragged_offset", None) if facts.thd else None,
        ragged_v=getattr(facts.v_t, "ragged_offset", None) if facts.thd else None,
        ragged_o=getattr(facts.o_t, "ragged_offset", None) if facts.thd else None,
        # Score outputs share Stats' offsets (the row's mismatch), so a stats-less graph's offsets are theirs.
        ragged_stats=(
            getattr(next((t for t in (facts.stats_t, facts.score_max_t, facts.score_sum_exp_t) if t is not None), None), "ragged_offset", None)
            if facts.thd
            else None
        ),
        attn_scale=facts.scale_t,
    )
    thd_decode_leg = bool(getattr(api, "thd_decode_leg", False))

    def _ir_view(buf, dim, stride):
        """Reinterpret a variant-pack buffer through the IR tensor's dim/stride.

        cuDNN's execute contract treats variant-pack entries as raw storage laid
        out per the IR tensor descriptor — callers may hand in a torch tensor
        whose *logical* shape is anything with the right bytes (e.g. a
        (B,S,H,D)-contiguous allocation for a (B,H,S,D) BSHD-strided IR tensor,
        as test_mhas_v2's fp8 harness does), so rebuild the IR-shaped view here
        instead of trusting the caller's metadata. No-op when the caller already
        passed an IR-shaped view. THD buffers are packed (fewer elements than
        dim x stride implies), so the caller's view is kept as-is there.
        """
        if tuple(buf.shape) == dim and tuple(buf.stride()) == stride:
            return buf
        return buf.as_strided(dim, stride)

    # What every execute needs that the graph fixed — operand ids, IR layouts,
    # which feature operands the facts demand, the static keywords — resolved
    # once here; an execute is then dict lookups and one adapter call.
    def _layout(t):
        dim, stride = tuple(t.get_dim()), tuple(t.get_stride())
        if t.get_data_type() == cudnn.data_type.FP4_E2M1:
            # Two E2M1 per byte: the buffer is the byte container of the logical
            # geometry (unit-stride extent and every other stride halved); the
            # adapter binds it as FP8-typed bytes (two E2M1 per byte).
            from cudnn.graph_types import storage_geometry

            geom = storage_geometry(dim, stride, t.get_data_type())
            if geom is None:
                raise ValueError(f"FP4 O geometry dim={dim} stride={stride} has no byte-container spelling")
            dim, stride = geom
        return (dim, stride)

    id_q, id_k, id_v, id_o = id(binding.q), id(binding.k), id(binding.v), id(binding.o)
    lay_q, lay_k, lay_v, lay_o = _layout(binding.q), _layout(binding.k), _layout(binding.v), _layout(binding.o)
    id_stats = id(binding.stats) if binding.stats is not None else None
    sink_src = facts.sink_t if facts.has_sink else None
    # Either length form satisfies a side: per-batch seq_len_* or the (B+1,)
    # cu_seq_len_* prefix sums — the cu buffer travels through the same operand
    # slot (the adapter was constructed knowing the form).
    seq_kv_src = (facts.cu_seq_kv_t if facts.cu_seq_kv_t is not None else facts.seq_kv_t) if facts.padded else None
    seq_q_src = (facts.cu_seq_q_t if facts.cu_seq_q_t is not None else facts.seq_q_t) if facts.padded else None
    forward_seq_q = seq_q_lens_present or facts.thd
    bias_src = facts.bias_t if facts.has_bias else None
    forward_bias = bias_src is not None and "bias_tensor" in _extra_exec_keys
    # The DSL adapters bind the bias through its IR dims / strides (a [1|B, 1|H, S_q, S_kv] view over the caller's storage,
    # like the gate); the SM80 adapter takes the buffer as handed.
    lay_bias = _layout(binding.bias) if (forward_bias and "sample_bias" in _ctor_params) else None
    kv_mask_src = facts.kv_mask_t if (facts.has_kv_mask and "kv_mask_tensor" in _extra_exec_keys) else None
    lay_kv_mask = _layout(binding.kv_mask) if kv_mask_src is not None else None
    key_mask_src = facts.key_mask_t if (facts.has_key_mask and "key_mask_tensor" in _extra_exec_keys) else None
    lay_key_mask = _layout(binding.key_mask) if key_mask_src is not None else None
    gate_src = facts.epilogue_gate_t if (getattr(facts, "has_epilogue_gate", False) and "gate" in _extra_exec_keys) else None
    lay_gate = _layout(binding.gate) if gate_src is not None else None
    # Score side outputs: the IR tensors are rank-4 (B, H_q, S_q, 1) like Stats; the adapter views the
    # bound buffer through those dims / strides and squeezes the unit axis itself.
    score_srcs = tuple(
        (name, t, _layout(t))
        for name, t in (("score_max_tensor", binding.score_max), ("score_sum_exp_tensor", binding.score_sum_exp))
        if t is not None and name in _exec_params
    )
    quant_ids = (
        {
            name: id(t)
            for name, t in (
                ("sf_q", binding.sf_q),
                ("sf_k", binding.sf_k),
                ("sf_v", binding.sf_v),
                ("amax_o", binding.amax_o),
                ("descale_q", binding.descale_q),
                ("descale_k", binding.descale_k),
                ("descale_v", binding.descale_v),
                ("scale_o", binding.scale_o),
                ("descale_s", binding.descale_s),
                ("scale_s", binding.scale_s),
                # Block-scaled O: the SF_O output travels with the quantized operands.
                ("sf_o", binding.sf_o),
            )
            if t is not None
        }
        if (facts.is_mxfp8 or facts.is_fp8)
        else {}
    )
    stream_handles: dict = {}  # raw CUstream int -> driver.CUstream, per stream this plan has seen

    def _need(resolved, t, label):
        # A feature the graph requests whose buffer is absent from the variant
        # pack is an error here — the lowering would otherwise fail later and
        # worse (a silently-dense mask, a null-deref in the kernel host code).
        buf = resolved.get(id(t))
        if buf is None:
            raise ValueError(f"cudnn.sdpa: {label} requested but no buffer was provided")
        return buf

    def _execute_resolved(resolved, workspace=None, stream=None):
        q_buf, k_buf, v_buf, o_buf = resolved[id_q], resolved[id_k], resolved[id_v], resolved[id_o]
        if not facts.thd:
            q_buf, k_buf, v_buf, o_buf = _ir_view(q_buf, *lay_q), _ir_view(k_buf, *lay_k), _ir_view(v_buf, *lay_v), _ir_view(o_buf, *lay_o)
        elif facts.has_paged_kv:
            # THD Q/O stay packed; the pools are ordinary dense tensors.
            k_buf, v_buf = _ir_view(k_buf, *lay_k), _ir_view(v_buf, *lay_v)
        # Scratch comes from the CALLER's workspace (never allocated here): the
        # adapter validates it against its scratch_workspace_bytes() and takes
        # fixed offsets into it.
        if total_workspace_bytes and workspace is None:
            raise ValueError(
                f"cudnn.sdpa: {spec.name} requires a {total_workspace_bytes}-byte workspace but execute() received none; "
                "allocate graph.get_workspace_size() bytes (uint8, on the graph's device) and pass the buffer to execute()"
            )
        api_workspace = workspace
        seq_kv_buf = _need(resolved, seq_kv_src, "padding mask (seq_len_kv / cu_seq_len_kv)") if seq_kv_src is not None else None
        seq_q_buf = _need(resolved, seq_q_src, "per-batch query lengths (seq_len_q / cu_seq_len_q)") if seq_q_src is not None else None
        bias_buf = _need(resolved, bias_src, "bias") if bias_src is not None else None
        if stream is None:
            cu_stream = None
        else:
            # Stream from the execute-time handle (raw CUstream int, the
            # ExecutionContext's stream); None keeps the default stream.
            cu_stream = stream_handles.get(stream)
            if cu_stream is None:
                cu_stream = stream_handles[stream] = _cuda_driver().CUstream(stream)
        execute_kwargs = dict(
            q_tensor=q_buf,
            k_tensor=k_buf,
            v_tensor=v_buf,
            o_tensor=o_buf,
            # Stats-less graphs bind lse_tensor=None: every adapter here is
            # lse_optional (the kernel compiles the LSE store out) — no dummy.
            lse_tensor=resolved.get(id_stats) if id_stats is not None else None,
            scale_softmax=(
                None
                if device_scale
                else (
                    api.checked_runtime_scale(ga.read_runtime_scale_buffer(_need(resolved, facts.scale_t, "attn_scale")))
                    if facts.dynamic_scale
                    else None if facts.attn_scale_prefolded else facts.scale  # the fold: Q carries the scale
                )
            ),
            sinks=_need(resolved, sink_src, "sink_token") if sink_src is not None else None,
            seq_kv_lens=seq_kv_buf,
            seq_q_lens=seq_q_buf if forward_seq_q else None,
            current_stream=cu_stream,
        )
        if facts.has_paged_kv:
            # (B, 1, max_pages, 1) int32 tables bound as the kernel's flat
            # (B, max_pages) views — a view, never a copy (Rule 1); the same
            # buffer may back both.
            bt_k = resolved.get(id(binding.paged_k_table))
            bt_v = resolved.get(id(binding.paged_v_table))
            if bt_k is None or bt_v is None:
                raise ValueError("cudnn.sdpa: paged_attention_k_table / paged_attention_v_table requested but no buffer was provided")
            execute_kwargs.update(
                block_table=_table_view(bt_k, binding.paged_k_table, facts.b),
                block_table_v=_table_view(bt_v, binding.paged_v_table, facts.b),
            )
        if facts.thd and ("sample_ragged_q" in _ctor_params or getattr(api, "_thd_origin_specs", None) is not None):
            for name in ("q", "k", "v", "o", "stats"):
                offsets = getattr(binding, "ragged_" + name)
                execute_kwargs["ragged_" + ("lse" if name == "stats" else name)] = (
                    _need(resolved, offsets, name + " ragged offsets") if offsets is not None else None
                )
        if thd_decode_leg:
            # The ragged offsets are bound operands of this leg (device reads).
            execute_kwargs.update(
                ragged_q=_need(resolved, binding.ragged_q, "Q ragged offsets"),
                ragged_o=_need(resolved, binding.ragged_o, "O ragged offsets"),
                ragged_lse=_need(resolved, binding.ragged_stats, "Stats ragged offsets") if binding.ragged_stats is not None else None,
            )
        for name, tid in quant_ids.items():
            execute_kwargs[name] = resolved.get(tid)
        if facts.o_block_scale and execute_kwargs.get("sf_o") is None:
            raise ValueError("cudnn.sdpa: the graph requests the sf_o output but no buffer was provided for it")
        if device_scale:
            execute_kwargs["attn_scale_tensor"] = _need(resolved, facts.scale_t, "attn_scale")
        if forward_bias:
            # The bias operand (mismatch admitted it for this row): the SM80 adapter takes the buffer as handed, the
            # DSL adapters the IR-shaped view (dims / strides declared on the graph tensor).
            execute_kwargs["bias_tensor"] = _ir_view(bias_buf, *lay_bias) if lay_bias is not None else bias_buf
        if kv_mask_src is not None:
            execute_kwargs["kv_mask_tensor"] = _ir_view(_need(resolved, kv_mask_src, "kv_mask"), *lay_kv_mask)
        if key_mask_src is not None:
            execute_kwargs["key_mask_tensor"] = _ir_view(_need(resolved, key_mask_src, "key_mask"), *lay_key_mask)
        if gate_src is not None:
            # Epilogue gate G, reinterpreted through its IR dim/stride like Q/K/V/O.
            execute_kwargs["gate"] = _ir_view(_need(resolved, gate_src, "epilogue gate"), *lay_gate)
        for name, t, lay in score_srcs:
            execute_kwargs[name] = _ir_view(_need(resolved, t, f"{name[:-7]} output"), *lay)
        if api_scratch_bytes:
            execute_kwargs["workspace"] = api_workspace
        api.execute(**execute_kwargs)
        return None

    def _execute(variant_pack, workspace=None, stream=None):
        # Adapter copies, scratch initialization and allocator lifetime must
        # follow the same stream as the kernels launched through the handle.
        with _torch_stream_context(stream, api.q_desc.device):
            return _execute_resolved(ga.resolve_variant_pack(variant_pack, binding), workspace, stream)

    def _execute_by_tensor(resolved, workspace=None, stream=None):
        """The plan's lane: ``{id(ir_tensor): buffer}``, resolved by the plan from its uid table."""
        with _torch_stream_context(stream, api.q_desc.device):
            return _execute_resolved(resolved, workspace, stream)

    # Executor contract (engine._FrostSdpaFwdPlan): a non-zero workspace_bytes
    # means the plan calls _execute(variant_pack, workspace) with the caller's
    # buffer; 0 means _execute(variant_pack) and the buffer is never touched.
    # ``binding`` lets the plan key this executor's operands out of the graph's
    # variant pack (the pack covers every IO tensor of the graph).
    _execute.workspace_bytes = total_workspace_bytes
    _execute.binding = binding
    _execute.kernel_template = kernel_template
    _execute.softmax_arms = softmax_arms
    _execute.kernel_module = kernel_module
    _execute.implementation_config = implementation_config
    _execute.execute_resolved = _execute_by_tensor
    _execute.prepared = None
    runtime_scale = api.runtime_scale_arg if (facts.dynamic_scale and not device_scale) else None
    if getattr(api, "_sm80_spec", None) is not None:
        from cudnn.sdpa.fwd.prepared_sm80 import PreparedSm80Launch

        from cudnn.sdpa.fwd.prepared import KvDescale as _KvDescale

        sm80_descale = _KvDescale(binding, api._sm80_spec.scale) if _has_kv_descale(facts) and not facts.kv_descale_token_head else None
        _execute.prepared = PreparedSm80Launch(api._sm80_spec, binding, runtime_scale=runtime_scale, kv_descale=sm80_descale)
        _execute.default_stream = lambda: api._get_default_stream(None)
    elif facts.thd and getattr(api, "_thd_launch", None) is not None and getattr(api, "_sm80_origin_descs", None) is not None:
        from cudnn.sdpa.fwd.prepared_sm80_thd import graph_launch

        forwards_origins = "sample_ragged_q" in _ctor_params or getattr(api, "_thd_origin_specs", None) is not None
        _execute.prepared = graph_launch(
            api,
            binding,
            facts,
            lens=(seq_q_src if forward_seq_q else None, seq_kv_src),
            origins=tuple(getattr(binding, "ragged_" + n) if forwards_origins else None for n in ("q", "k", "v", "o", "stats")),
            logical_scale=api.scale_softmax if facts.attn_scale_prefolded else facts.scale,
        )
        if _execute.prepared is not None:
            _execute.default_stream = lambda: api._get_default_stream(None)
    if _prepared_decline_reason(spec.capabilities, facts, getattr(api, "split_kv", 1)) is None:
        # The prepared launch (cudnn.sdpa.fwd.prepared): the plan binds the normalized VariantPack itself.
        # THD: the f16 ragged plan without a gate. Dense: the f16 plan whose declared Q/K/V/O layouts TMA
        # binds zero-copy. Split plans bind their partial workspace and final strided O in the same prepared call.
        from cudnn.sdpa.fwd.prepared import KvBlockScales, KvDescale, PreparedDenseLaunch, PreparedThdLaunch

        kv_descale = None
        if _has_kv_descale(facts) and not facts.kv_descale_token_head:
            spec_any = getattr(api, "_thd_spec", None) if facts.thd else getattr(api, "_dense_spec", None)
            # The scale slot: base 2 on most hosts, natural units on SM90's (descale_k multiplies either).
            scale_slot = None if spec_any is None else spec_any.index.get("scale_softmax_log2", spec_any.index.get("scale_softmax"))
            kv_descale = KvDescale(binding, spec_any.template[scale_slot]) if spec_any is not None else None

        kv_block_scales = (
            KvBlockScales(facts.kv_block_descale_k_t, facts.kv_block_descale_v_t, kv=(facts.k_t, facts.v_t))
            if facts.kv_block_descale_k_t is not None
            else KvBlockScales(facts.kv_descale_k_t, facts.kv_descale_v_t, per_key=True, kv=(facts.k_t, facts.v_t)) if facts.kv_descale_token_head else None
        )
        if facts.thd and getattr(api, "_thd_spec", None) is not None:
            # The selected adapter has built a THD launch. Its concrete LSE
            # layout and quantization determine whether the binder can rebind.
            _execute.prepared = PreparedThdLaunch(
                api._thd_spec,
                binding,
                stats_stride_override=spec.packed_hn_stats_override and facts.shape_overrides,
                runtime_scale=runtime_scale,
                kv_descale=kv_descale,
                kv_block_scales=kv_block_scales,
            )
            if api._unsplit_sibling:
                # A launch whose bound Q tokens leave fewer than two partials of the row budget runs this unsplit plan in
                # the same prepared call; it uses the workspace prefix the split plan also lays out first.
                from .heuristics import unsplit_sibling

                sibling_spec, sibling_knobs = unsplit_sibling(facts)
                sibling = sibling_spec.lower(sibling_spec, facts, sibling_knobs)
                if sibling.prepared is None or sibling.workspace_bytes > _execute.workspace_bytes:
                    raise NotImplementedError("the unsplit sibling needs a prepared launch within the split plan's workspace")
                _execute.prepared.spec.native.set_unsplit_sibling(sibling.prepared.spec.native)
                _execute.unsplit_sibling = sibling
        elif getattr(api, "_dense_spec", None) is not None:
            # Dense plans, and the decode tile's ragged-Q leg (a dense split
            # launch whose Q / O / Stats rows come from the bound ragged offsets).
            _execute.prepared = PreparedDenseLaunch(
                api._dense_spec,
                binding,
                seq_kv_src=seq_kv_src,
                seq_q_src=seq_q_src if seq_q_lens_present or getattr(api, "_ragged_q_lens", 0) else None,
                gate_src=gate_src,
                runtime_scale=runtime_scale,
                kv_descale=kv_descale,
                kv_block_scales=kv_block_scales,
            )
        if _execute.prepared is not None:
            _execute.default_stream = lambda: api._get_default_stream(None)
    if _has_kv_descale(facts) and not facts.kv_descale_token_head and getattr(_execute.prepared, "_kv_descale", None) is None:
        raise NotImplementedError("descale_k / descale_v: this plan has no prepared launch to bind them")
    if (facts.kv_block_descale_k_t is not None or facts.kv_descale_token_head) and getattr(_execute.prepared, "_kv_block_scales", None) is None:
        raise NotImplementedError("block_descale_k / block_descale_v: this plan has no prepared launch to bind them")
    if facts.shape_overrides and _execute.prepared is None:
        raise NotImplementedError("this plan has no prepared shape/stride override executor")
    return _execute


def engine_name(
    phase: str = "prefill",
    arch: str = "sm100",
    mxfp8: bool = False,
    fp8: bool = False,
) -> str:
    """The historical broad-row name for a coverage cell (test convenience).

    SM90 has retired this broad row; its public plans name fixed implementations.
    Exact SM100/SM103 half D256/D512/D576
    and per-tensor FP8 D256/D512 have explicit implementation entries; callers
    select them by name or use the ordinary heuristics candidates."""

    suffix = "_mxfp8" if mxfp8 else "_fp8" if fp8 else ""
    return f"sdpa_fwd_{phase}_{arch}" + suffix


# ORDER MATTERS: this is the PREFERENCE order — ``engine.FrostSdpaFwdEngines()``
# wraps the specs in it, so the plans they propose reach graph.plans in this
# order and the build walk tries them top-down. Broad legacy rows still select
# their head-dim flavor during lowering. The exact SM100/SM103 half D256 rows
# overlap legally; heuristics.recommend centrally chooses their implementation,
# cross-engine order and shared candidate budget before this build walk.
# Engine IDS do NOT follow this order — they are pinned per name in
# engines/manifest.py and never move.
def _sm120_fp8_spec() -> EngineSpec:
    """SM120 per-tensor FP8 engine (E4M3/E5M2 in + scalar descales, FP16/BF16/FP8 out).

    P quantization is stateless: a baked 2^8 cast bias preserves fp8 precision
    and is canceled in the epilogue. Graph Scale_S * Descale_S scales O, as on
    the backend engines. Q/K/V descales, Scale_O and the S pair remain runtime
    device scalars.

    Same mma.sync architecture as the f16 SM120 cell with the MMA lowered to
    m16n8k32 e4m3; ``descale_q*descale_k`` folds into the softmax scale and
    ``descale_v*scale_o`` into an epilogue scalar, so beyond those the kernel
    adds only the Amax_O atomic (no Amax_S — the shared mismatch rule declines
    graphs that declare one). E4M3/E5M2 QKV supported; O may
    be FP16, BF16, or FP8 (either flavor — a direct quantizing store applies
    ``scale_o`` before the cast, and Amax_O stays the pre-cast fp32 amax).
    General head TILES are multiples of 32 up to 256 with the QK^T and P@V sides
    independent; actual head dims may be any multiple of 16 up to the tile
    (TMA 16-byte global-stride rule at 1 byte/elem) via TMA zero-padding.
    The D512 flavor serves both head dimensions independently in (256, 512],
    in multiples of 16, with a 64x64 CTA tile. Both templates address
    declared BSHD strides natively (THD views of kv-interleaved records
    included, like the f16 row); the dense path normalizes non-BSHD orders
    to compact storage.
    Attention sinks fold into the softmax denominator: the sink is a virtual
    column with no V row — it rescales O and enters the LSE. THD (ragged) is
    served with token- or head-major Stats. An explicit sink split is qualified
    only for exact D128 unpadded dense graphs; its partials omit the sink and
    the final combine folds it once.
    """
    from cudnn.sdpa.fwd.config_sm120 import GENERAL_HEAD_TILE_MAX, FP8_GENERAL_HEAD_TILES

    return EngineSpec(
        name="sdpa_fwd_prefill_sm120_fp8",
        capabilities=Capabilities(
            sm_lo=_BLACKWELL_GEFORCE[0],
            sm_hi=_BLACKWELL_GEFORCE[1],
            phase="prefill",
            d_shapes=frozenset((tq, tv) for tq in FP8_GENERAL_HEAD_TILES for tv in FP8_GENERAL_HEAD_TILES) | {D512_FLAVOR},
            d_envelope_floors=((D512_FLAVOR, GENERAL_HEAD_TILE_MAX),),
            d_pad_multiple=16,  # TMA 16-byte global-stride rule at 1 byte/elem
            dtypes=frozenset({cudnn.data_type.FP8_E4M3, cudnn.data_type.FP8_E5M2}),
            out_dtypes=frozenset(
                {cudnn.data_type.HALF, cudnn.data_type.BFLOAT16, cudnn.data_type.FP8_E4M3, cudnn.data_type.FP8_E5M2, cudnn.data_type.FP4_E2M1}
            ),
            # Block-scaled O epilogues (d_v = 128; the adapter declines other head dims).
            o_block_scales=frozenset({0, 16, 32}),
            is_fp8=True,
            causal=True,
            bottom_right=True,
            swa=True,
            right_band_widening=True,
            # Dense-Q page pools on the general tiles (sm120/fp8_general page-box TMA loads); not the D512 tile.
            paged_kv=True,
            paged_d_shapes=frozenset(_SM120_QUANT_GENERAL_SHAPES),
            padded=True,
            sink=True,
            stats=True,
            stats_log2=True,
            lse_optional=True,
            thd=True,
            padded_stats=True,
            skv_tile=0,
            layouts=frozenset({"bshd", "dense_flex"}),
            sched_policies=frozenset({SCHED_NATURAL, SCHED_LPT, SCHED_LPT_L2}),
            # The kernel's inline chunking (same shape as the f16 sibling) + the
            # shared split_combine pass. Under a split the kernel stands its amax
            # down and the combine reports the amax of the RECOMBINED O.
            split_kv_supported=True,
            tile_ms=frozenset({64, 128}),
            tile_ns=frozenset({64, 128}),
            cgas=frozenset({1}),
            pack_gqas=frozenset({False, True}),
            pack_gqa_requires_divisible=False,
            delegated_exact=frozenset((cc, shape) for cc in _SM120_DEVICE_CCS for shape in {D512_FLAVOR} | _SM120_QUANT_GENERAL_SHAPES),
            delegated_envelope=True,
        ),
        lower=partial(lower_dsl_prefill, api_type=_SM120),
    )


def _sm120_mxfp8_spec() -> EngineSpec:
    """SM120 block-scaled MXFP8 engine (E4M3/E5M2 + per-32-block E8M0 SF, FP16/BF16/FP8 out).

    General head TILES are multiples of 32 up to 256 with the QK^T and P@V sides
    independent; the D512 flavor serves both head dimensions independently in
    (256, 512], in multiples of 16, with a 64x64 CTA tile (the block-scaled O
    is d128 only).
    """
    from cudnn.sdpa.fwd.config_sm120 import GENERAL_HEAD_TILE_MAX, FP8_GENERAL_HEAD_TILES

    return EngineSpec(
        name="sdpa_fwd_prefill_sm120_mxfp8",
        capabilities=Capabilities(
            sm_lo=_BLACKWELL_GEFORCE[0],
            sm_hi=_BLACKWELL_GEFORCE[1],
            phase="prefill",
            d_shapes=frozenset((tq, tv) for tq in FP8_GENERAL_HEAD_TILES for tv in FP8_GENERAL_HEAD_TILES) | {D512_FLAVOR},
            d_envelope_floors=((D512_FLAVOR, GENERAL_HEAD_TILE_MAX),),
            d_pad_multiple=16,  # TMA 16-byte global-stride rule at 1 byte/elem
            dtypes=frozenset({cudnn.data_type.FP8_E4M3, cudnn.data_type.FP8_E5M2}),
            out_dtypes=frozenset({cudnn.data_type.HALF, cudnn.data_type.BFLOAT16, cudnn.data_type.FP8_E4M3, cudnn.data_type.FP8_E5M2}),
            o_block_scales=frozenset({0, 32}),
            is_mxfp8=True,
            causal=True,
            bottom_right=True,
            swa=True,
            right_band_widening=True,
            padded=True,
            sink=True,
            stats=True,
            stats_log2=True,
            lse_optional=True,
            padded_stats=True,
            thd=True,
            skv_tile=0,
            layouts=frozenset({"bshd", "dense_flex"}),
            sched_policies=frozenset({SCHED_NATURAL, SCHED_LPT, SCHED_LPT_L2}),
            split_kv_supported=True,
            tile_ms=frozenset({64, 128}),
            tile_ns=frozenset({64, 128}),
            cgas=frozenset({1}),
            pack_gqas=frozenset({False, True}),
            pack_gqa_requires_divisible=False,
            delegated_exact=frozenset((cc, shape) for cc in _SM120_DEVICE_CCS for shape in {D512_FLAVOR} | _SM120_QUANT_GENERAL_SHAPES),
            delegated_envelope=True,
        ),
        lower=partial(lower_dsl_prefill, api_type=_SM120),
    )


def _sm90_spec() -> EngineSpec:
    """Private historical SM90 policy domain; never registered as an engine.

    Native D64/D128/D256/D512 with bounded TMA padding. At (128, 128) the tile knob also offers 128 x 128, the dedicated
    D128 template (#378), beside the D512 body's 64 x 64: mismatch() declines that tile for what the template does not
    serve (_sm90_d128_tile_mismatch, config_sm90.d128_decline), so those graphs keep the D512 body. The D128 tile comes
    from the config_sm90 constants the adapter reads (rule 8b')."""
    from cudnn.sdpa.fwd.config_sm90 import D128_FLAVOR, D192_128_FLAVOR, D256_FLAVOR, D_ALIGN, D_TILE, MLA_DECODE_SHAPE, FLAVOR_TILES, TILE_M, TILE_N

    d128_tile_m, d128_tile_n = FLAVOR_TILES[D128_FLAVOR]
    d192_tile_m, d192_tile_n = FLAVOR_TILES[D192_128_FLAVOR]
    packed_split_shapes = frozenset({(128, 128), D192_128_FLAVOR, (256, 256), (D_TILE, D_TILE), MLA_DECODE_SHAPE})
    return EngineSpec(
        name="sdpa_fwd_prefill_sm90",
        capabilities=Capabilities(
            zero_scale=True,
            sm_lo=90,
            sm_hi=90,
            phase="prefill",
            d_shapes=packed_split_shapes | {(64, 64)},
            # Each admitted head pair gets the smallest native storage/contraction
            # tile that covers it. Keep padding bounded on both axes; direct
            # adapters retain their wider eight-aligned envelope. Exact D64
            # keeps its separate dense body and feature bounds.
            d_envelope_floors=(
                ((64, 64), 63),
                ((128, 128), 63),
                (D192_128_FLAVOR, 191),
                ((256, 256), 127),
                ((D_TILE, D_TILE), 256),
                (MLA_DECODE_SHAPE, D_TILE),
            ),
            d_pad_multiple=D_ALIGN,
            dtypes=frozenset({cudnn.data_type.HALF, cudnn.data_type.BFLOAT16}),
            causal=True,
            bottom_right=True,
            right_band_widening=True,
            swa=True,
            padded=True,
            paged_kv=True,
            padded_stats=True,
            sink=True,
            stats=True,
            stats_log2=True,
            lse_optional=True,
            decode=True,  # stated, not inherited: S_q == 1 is served (the sink decode tests pin it)
            thd=True,
            cu_seq_len=True,
            split_kv_supported=True,
            split_d_shapes=packed_split_shapes | {(64, 64)},
            skv_tile=0,
            layouts=frozenset({"bshd", "dense_flex"}),
            sched_policies=frozenset({SCHED_NATURAL, SCHED_LPT, SCHED_LPT_L2}),
            # The row-wide tile is the D512 body's 64 x 64. At (128, 128) the 128 x 128 tile names the D128 template
            # instead; a knob of 128 on either axis is judged by _sm90_d128_tile_mismatch.
            tile_ms=frozenset({TILE_M}),
            tile_ns=frozenset({TILE_N}),
            # The D256 multi-Q geometry's 128-row tile (128 x TILE_N), proposed only inside config_sm90.multi_q_d256_lead.
            tile_ms_by_d_shape=(
                (D128_FLAVOR, frozenset({TILE_M, d128_tile_m})),
                (D192_128_FLAVOR, frozenset({TILE_M, d192_tile_m})),
                (D256_FLAVOR, frozenset({TILE_M, FLAVOR_TILES[D256_FLAVOR][0]})),
            ),
            tile_ns_by_d_shape=((D128_FLAVOR, frozenset({TILE_N, d128_tile_n})), (D192_128_FLAVOR, frozenset({TILE_N, d192_tile_n}))),
            cgas=frozenset({1}),
            pack_gqas=frozenset({False, True}),
            pack_gqa_partial_d_shapes=packed_split_shapes,
            pack_gqa_d_shapes=packed_split_shapes | {(64, 64)},
            softmax_precisions=frozenset({cudnn.data_type.FLOAT}),
            # Additive bias: mismatch's SM90 bias block keeps it dense, nonpaged, unsplit and unpacked; the D64 row
            # below clears it and the D128 row keeps it in the Q/K/V dtype.
            bias=True,
            # The three-WG and multi-Q owners store packed scores and the dense maximum.
            score_max=True,
            score_sum_exp=True,
            score_stats_thd=True,
            # FP8 K/V on the three-warpgroup body at head tile 128 (the policy generates its knob sets).
            mixed_fp8_kv_d_shapes=frozenset({(64, 64), (128, 128)}),
        ),
        lower=partial(lower_dsl_prefill, api_type=_SM90),
    )


def _sm90_specs():
    """One offered row per Hopper body; historical policy remains private."""
    from .kernels.sm90.d64_f16_one_wg.host import lower as native_lower
    from .kernels.sm90.f16_three_wg.host import lower as three_wg_lower
    from .kernels.sm90.d128_f16_multi_q.host import lower as d128_lower
    from .kernels.sm90.d128_f16_multi_q.host_fp8 import lower as fp8_lower
    from .kernels.sm90.decode_fp8.host import lower as decode_fp8_lower
    from .kernels.sm90.d192x128_f16_multi_q.host import lower as d192_128_lower
    from cudnn.sdpa.fwd.config_sm90 import D192_128_FLAVOR, MULTI_Q_GEOMETRY, MULTI_Q_THD_GEOMETRY

    geometries = MULTI_Q_GEOMETRY | MULTI_Q_THD_GEOMETRY

    legacy = _sm90_spec().capabilities
    specs = []
    for owner, lower in (
        (_sm90_d64_owner, native_lower),
        (_sm90_three_wg_owner, three_wg_lower),
        (_sm90_d128_owner, d128_lower),
        (_sm90_d192_128_owner, d192_128_lower),
    ):
        capabilities = replace(
            legacy,
            implementation=owner.NAME,
            delegated_exact=frozenset(),
            tile_ms_by_d_shape=(),
            tile_ns_by_d_shape=(),
        )
        if owner is _sm90_three_wg_owner:
            # The policy row names D192/V128 separately for the 128-row sets. This body admits it through the D256 envelope.
            shapes = legacy.d_shapes - {D192_128_FLAVOR}
            capabilities = replace(
                capabilities,
                d_shapes=shapes,
                d_envelope_floors=tuple(floor for floor in legacy.d_envelope_floors if floor[0] != D192_128_FLAVOR),
                pack_gqa_partial_d_shapes=legacy.pack_gqa_partial_d_shapes - {D192_128_FLAVOR},
                split_d_shapes=shapes,
                pack_gqa_d_shapes=shapes,
                # FP8 K/V widened by the producer warpgroup, per-tensor descales (the owner's mismatch keeps pages of at
                # least 8 tokens and no bias).
                kv_descales=frozenset({"tensor"}),
                # A device-resident attn_scale over half K/V without bias or score outputs (any sign).
                device_scale=True,
            )
        else:
            dim = 64 if owner is _sm90_d64_owner else 128
            shape = (192, 128) if owner is _sm90_d192_128_owner else (dim, dim)
            tile_m, tile_n = (_sm90_d192_128_owner.QUERY_TILE, _sm90_d192_128_owner.KV_TILE) if owner is _sm90_d192_128_owner else (dim, dim)
            shapes, tiles_n = frozenset({shape}), ()
            if owner is _sm90_d128_owner:
                # The multi-Q body's wide geometries, each on its own KV tile (config_sm90.MULTI_Q_GEOMETRY).
                shapes = frozenset(geometries)
                tiles_n = tuple((key, frozenset({geometry[0]})) for key, geometry in sorted(geometries.items()))
            capabilities = replace(
                capabilities,
                d_shapes=shapes,
                d_pad_multiple=0,
                d_envelope_floors=(),
                tile_ms=frozenset({tile_m}),
                tile_ns=frozenset({tile_n} | {geometry[0] for geometry in geometries.values()} if owner is _sm90_d128_owner else {tile_n}),
                tile_ns_by_d_shape=tiles_n,
                pack_gqa_partial_d_shapes=None,
                pack_gqas=frozenset({False}),
                # The D192/V128 body splits dense KV for the shared combine.
                split_kv_supported=owner is _sm90_d192_128_owner,
                split_d_shapes=shapes if owner is _sm90_d192_128_owner else capabilities.split_d_shapes,
                # The multi-Q owner checks dense and pinned THD shapes separately.
                thd=owner is _sm90_d128_owner,
                cu_seq_len=owner is _sm90_d128_owner,
                right_band_widening=False,
                swa=False,
                thd_band=band.BandSupport.full_masks() if owner is _sm90_d128_owner else None,
                padded=owner in (_sm90_d128_owner, _sm90_d192_128_owner),
                paged_kv=False,
                sink=owner is _sm90_d128_owner,
                score_max=owner is _sm90_d128_owner,
                score_sum_exp=owner is _sm90_d128_owner,
                score_stats_thd=owner is _sm90_d128_owner,
                # The dedicated D128 body stages a bias tile in the Q/K/V dtype only; an FP32 bias keeps engine 20540.
                bias=owner is _sm90_d128_owner,
                bias_io_dtype_only=owner is _sm90_d128_owner,
                decode=owner is _sm90_d64_owner,
                band=None,
                mixed_fp8_kv_d_shapes=frozenset(),
                declaration_check=owner.declaration_mismatch,
            )
        specs.append(
            EngineSpec(
                owner.NAME,
                capabilities,
                partial(lower, lower_impl=partial(lower_dsl_prefill, api_type=_SM90), knob_type=SdpaFwdKnobs),
                packed_hn_stats_override=owner is _sm90_d128_owner,
            )
        )
    # The batch-invariant class: the three-warpgroup body's domain (every head dim, dense, THD and paged KV, PackGQA,
    # sinks, windows), unsplit and unbiased; _sm90_bi_owner.mismatch holds the rest.
    three_wg = next(spec.capabilities for spec in specs if spec.name == _sm90_three_wg_owner.NAME)
    bi = replace(
        three_wg,
        implementation=_sm90_bi_owner.NAME,
        split_d_shapes=frozenset(shape for shape in three_wg.d_shapes if max(shape) <= 256),
        # 64: the three-WG body; 128: the D128 body's placement (the owner keeps it to that body's domain).
        tile_ms=frozenset({64, 128}),
        tile_ns=frozenset({64, 128}),
        bias=False,
        zero_scale=False,  # the class needs a positive scale
        batch_invariant=True,
        dynamic_scale=False,  # batch-invariant rows keep a build-time attn_scale
        device_scale=False,
        score_max=False,
        score_sum_exp=False,
        score_stats_thd=False,
        # Pages below the 8-row swizzle atom: a cp.async gather through D256 and at D512 page 1, one TMA box per page otherwise (slower as pages shrink).
        small_pages=frozenset({1, 2, 4}),
        # FP8 K/V widened by the producer warpgroup at head tile 128, with optional per-tensor or per-(token, KV head)
        # descales, and NVFP4 K/V widened with their E4M3 block scales (_sm90_bi_owner.mismatch keeps both to the
        # 64 x 64 placement and pages of at least 8 tokens).
        mixed_fp8_kv_d_shapes=frozenset({(64, 64), (128, 128)}),
        nvfp4_kv_d_shapes=frozenset({(64, 64), (128, 128)}),
        kv_descales=frozenset({"tensor", "token_head"}),
        ragged_kv_descales=frozenset({"token_head"}),
    )
    specs.append(
        EngineSpec(_sm90_bi_owner.NAME, bi, partial(_sm90_bi_owner.lower, lower_impl=partial(lower_dsl_prefill, api_type=_SM90), knob_type=SdpaFwdKnobs))
    )
    from cudnn.sdpa.fwd.config_sm90 import FP8_KV_TILES

    # Per-tensor FP8 on the multi-Q body at D64, D128 and D256 (THD and per-sequence lengths at D128 only; fp8_graph_decline):
    # FP8 or half O, Stats optional, Amax_O.
    d128 = next(spec.capabilities for spec in specs if spec.name == _sm90_d128_owner.NAME)
    fp8 = replace(
        d128,
        implementation=_sm90_d128_fp8_owner.NAME,
        band=None,
        thd_band=None,
        right_band_widening=False,
        swa=False,
        sink=False,
        score_max=False,
        score_sum_exp=False,
        score_stats_thd=False,
        d_shapes=frozenset(FP8_KV_TILES),
        dtypes=frozenset({cudnn.data_type.FP8_E4M3, cudnn.data_type.FP8_E5M2}),
        out_dtypes=frozenset({cudnn.data_type.HALF, cudnn.data_type.BFLOAT16, cudnn.data_type.FP8_E4M3, cudnn.data_type.FP8_E5M2}),
        is_fp8=True,
        tile_ns=frozenset(_sm90_d128_fp8_owner.KV_TILES),
        tile_ns_by_d_shape=tuple((shape, frozenset(tiles)) for shape, tiles in FP8_KV_TILES.items()),
        paged_kv=True,
        bias=False,
        bias_io_dtype_only=False,
        zero_scale=False,
        declaration_check=_sm90_d128_fp8_owner.declaration_mismatch,
    )
    # Per-tensor FP8 decode: D128, dense Q of at most 128 rows per KV head (the owner's declaration_mismatch), dense or
    # paged K/V, split-KV, a sliding window on the causal diagonal. Listed before the multi-Q FP8 row, whose 128-row Q tile
    # it replaces at decode shapes.
    decode_shape = frozenset({(128, 128)})
    decode = replace(
        fp8,
        implementation=_sm90_decode_fp8_owner.NAME,
        band=None,  # re-derived with swa below
        swa=True,
        d_shapes=decode_shape,
        tile_ms=frozenset({_sm90_decode_fp8_owner.MAX_ROWS}),
        tile_ns=frozenset({_sm90_decode_fp8_owner.KV_TILE}),
        tile_ns_by_d_shape=(),
        sched_policies=frozenset({SCHED_NATURAL}),
        sched_policies_by_d_shape=(),
        pack_gqas=frozenset({True, False}),  # unpacked only at MHA: the owner declines it for a group
        pack_gqa_d_shapes=decode_shape,
        pack_gqa_partial_d_shapes=None,
        split_kv_supported=True,
        split_d_shapes=decode_shape,
        thd=False,
        cu_seq_len=False,
        decode=True,
        skv_tile=0,  # the body masks its last KV tile
        declaration_check=_sm90_decode_fp8_owner.declaration_mismatch,
    )
    specs.append(
        EngineSpec(
            _sm90_decode_fp8_owner.NAME, decode, partial(decode_fp8_lower, lower_impl=partial(lower_dsl_prefill, api_type=_SM90), knob_type=SdpaFwdKnobs)
        )
    )
    specs.append(EngineSpec(_sm90_d128_fp8_owner.NAME, fp8, partial(fp8_lower, lower_impl=partial(lower_dsl_prefill, api_type=_SM90), knob_type=SdpaFwdKnobs)))
    return tuple(specs)


ENGINE_SPECS = (
    _sm100_spec(),
    *_sm100_d192_half_specs(),
    *_sm100_small_half_specs(),
    *_sm100_d256_specs(),
    *_sm100_d512_specs(),
    _sm100_mxfp8_spec(),
    _sm100_d256_mxfp8_spec(),
    *_sm100_small_mxfp8_specs(),
    _sm100_d512_mxfp8_slice_recompute_spec(),
    _sm100_d512_mxfp8_retained_p_spec(),
    _sm100_fp8_spec(),
    _sm100_d512_fp8_spec(),
    _sm107_d512_fp8_spec(),
    *_sm107_mid_fp8_specs(),
    *_sm107_small_fp8_specs(),
    _sm100_d256_fp8_spec(),
    _sm100_d192_fp8_spec(),
    *_sm100_small_fp8_specs(),
    _sm100_fp8_spec(arch="sm107"),
    _sm107_spec(),
    *_sm107_half_specs(),
    _sm107_bi_spec(),
    _sm107_bi_lookahead_spec(),
    *_sm107_bi_decode_specs(),
    _sm107_shared_swap_spec(),
    *_sm107_wide_half_specs(),
    _sm107_mxfp8_spec(),
    *_sm107_mxfp8_owner_specs(),
    _sm120_spec(),
    _sm120_d512_paired_spec(),
    _sm120_d256_all_compute_spec(),
    _sm120_decode_key_group_spec(),
    _sm120_f16_general_spec(),
    _sm120_bi_spec(),
    _sm120_fp8_spec(),
    _sm120_d512_fp8_paired_spec(),
    _sm120_fp8_general_spec(),
    _sm120_mxfp8_spec(),
    _sm120_d512_mxfp8_paired_spec(),
    _sm120_mxfp8_general_spec(),
    _sm80_spec(),
    _sm80_f16_k_prefetch_spec(),
    _sm80_d256_kv_prefetch_spec(),
    _sm80_wide_cooperative_spec(),
    *_sm90_specs(),
    _sm80_later_parts_spec(),
)

__all__ = ["Capabilities", "EngineSpec", "ENGINE_SPECS", "SdpaFwdKnobs", "analyze_for", "build", "engine_name", "mismatch"]
