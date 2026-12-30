# Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT

"""FROST SDPA-backward engine registry: capability declarations + spec table.

Explicit engines identify one main implementation or fixed algorithm chain.
Legacy architecture/precision rows remain registered for unmigrated domains
and decline graphs delegated to explicit owners. FP16/BF16 can share one
implementation through ``Capabilities.dtypes``; dtype need not be part of
the engine identity.

The backward opset keeps its own :class:`Capabilities` record rather than
reusing the forward one: the feature model differs (gradient side outputs,
determinism, no phase axis) and the shared analyzer facts already carry
everything both need. The shared analyzer
(``cudnn.sdpa.graph_analyzer.analyze``) parses the graph once into
:class:`SdpaGraphFacts`; each engine's probe is a cheap field-by-field
candidate match against its row below.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, replace
from functools import partial
from typing import Any, Callable, Optional

import cudnn
from cudnn.frost.buffers import CUTEDSL_MIN_VERSION, cutedsl_arch_requirement_error, cutedsl_compiler_requirement_error, cutedsl_state, cutedsl_too_old
from cudnn.sdpa import band
from cudnn.sdpa import graph_analyzer as ga
from cudnn.sdpa.bwd.kernels.sm100.d256_f16_2x2.contract import sm100_head_pair_envelope as _sm100_d256_envelope
from cudnn.sdpa.bwd.kernels.sm100.d256_f16_2x2.contract import sm107_head_pair_envelope as _sm107_d256_envelope

# Lowering dependencies, resolved at build time — see the note in fwd/engines.py:
# importing them here would drag the CuTe DSL into every support check.
_SM120 = "SdpaBwdDslSm120"
_SM80 = "SdpaBwdDslSm80"
_SM89 = "SdpaBwdDslSm89"
_SM100 = "SdpaBwdDslSm100"
_SM100_D512_ROLE_SPLIT = "SdpaBwdDslSm100D512RoleSplit"
_SM100_D512_TWO_BY_TWO = "SdpaBwdDslSm100D512TwoByTwo"
_SM100_MXFP8 = "SdpaBwdDslSm100Mxfp8"
_SM100_D128_MXFP8 = "SdpaBwdDslSm100D128Mxfp8"
_SM107 = "SdpaBwdDslSm107"
_SM107_D256_NATIVE = "SdpaBwdDslSm107D256FourByOne"
_SM107_D256_2X2 = "SdpaBwdDslSm107D256TwoByTwo"
_SM107_D192_2X2 = "SdpaBwdDslSm107D192TwoByTwo"
_SM107_FP8 = "SdpaBwdDslSm107Fp8"
_SM107_MXFP8 = "SdpaBwdDslSm107Mxfp8"
_SM100_D256 = "SdpaBwdDslSm100D256"
_SM107_D256_ENVELOPE = "SdpaBwdDslSm107D256Envelope"
_SM107_D512 = "SdpaBwdDslSm107D512"
_SM100_D128 = "SdpaBwdDslSm100D128"
_SM100_D128_RECOMPUTE = "SdpaBwdDslSm100D128Recompute"
_SM100_D128_PAIR = "SdpaBwdDslSm100D128Pair"
_SM100_D128_ACCUMULATION = "SdpaBwdDslSm100D128Accumulation"
_SM100_D128_ACCUMULATION_TWO_CTA = "SdpaBwdDslSm100D128AccumulationTwoCTA"
_SM90 = "SdpaBwdDslSm90"
_SM90_WIDE = "SdpaBwdDslSm90Wide"
_SM90_TWO_SUBGROUP = "SdpaBwdDslSm90TwoSubgroup"
_SM100_TWO_SUBGROUP = "SdpaBwdDslSm100TwoSubgroup"
_SM100_WIDE576 = "SdpaBwdDslSm100Wide576"
# A part running the SM80 two-subgroup body: its wide adapter when D_QK or D_V is above 256, this one otherwise.
_SM80_BODY_UP_TO_D256 = {_SM90_WIDE: _SM90_TWO_SUBGROUP, _SM100_WIDE576: _SM100_TWO_SUBGROUP}
_SM100_D128_FP8 = "SdpaBwdDslSm100D128Fp8"
_SM100_D192 = "SdpaBwdDslSm100D192"
_SM100_D192_FP8 = "SdpaBwdDslSm100D192Fp8"
_SM100_D256_FP8 = "SdpaBwdDslSm100D256Fp8"
_D512_FP8 = "SdpaBwdDslD512Fp8"
_D512_MXFP8 = "SdpaBwdDslD512Mxfp8"
_SM120_FP8 = "SdpaBwdDslSm120Fp8"
_SM120_MXFP8 = "SdpaBwdDslSm120Mxfp8"


def _adapter(name: str):
    if name == _SM89:
        from cudnn.sdpa.bwd.api_dsl_sm89 import SdpaBwdDslSm89

        return SdpaBwdDslSm89
    if name == _SM107_FP8:
        from .kernels.sm107.d256_fp8.host import SdpaBwdDslSm107Fp8

        return SdpaBwdDslSm107Fp8
    if name == _SM107_MXFP8:
        from .kernels.sm107.d256_mxfp8.host import SdpaBwdDslSm107Mxfp8

        return SdpaBwdDslSm107Mxfp8
    if name == _SM107_D256_NATIVE:
        from .kernels.sm107.d256_f16_4x1.host import SdpaBwdDslSm107D256FourByOne

        return SdpaBwdDslSm107D256FourByOne
    if name in (_SM107_D256_2X2, _SM107_D192_2X2):
        from .kernels.sm100.d256_f16_2x2 import host

        return getattr(host, name)
    if name == _SM100_D128_ACCUMULATION:
        from cudnn.sdpa.bwd.kernels.sm100.d128_f16_accum.host import SdpaBwdDslSm100D128Accumulation

        return SdpaBwdDslSm100D128Accumulation
    if name == _SM100_D128_ACCUMULATION_TWO_CTA:
        from cudnn.sdpa.bwd.kernels.sm100.d128_f16_accum_2cta.host import SdpaBwdDslSm100D128AccumulationTwoCTA

        return SdpaBwdDslSm100D128AccumulationTwoCTA
    if name == _SM100_D128_PAIR:
        from cudnn.sdpa.bwd.kernels.sm100.d128_f16_pair.host import SdpaBwdDslSm100D128Pair

        return SdpaBwdDslSm100D128Pair
    if name == _SM100_D512_ROLE_SPLIT:
        from cudnn.sdpa.bwd.kernels.sm100.d512_f16_role_split.host import SdpaBwdDslSm100D512RoleSplit

        return SdpaBwdDslSm100D512RoleSplit
    if name == _SM100_D512_TWO_BY_TWO:
        from cudnn.sdpa.bwd.kernels.sm100.d512_f16_2x2.host import SdpaBwdDslSm100D512TwoByTwo

        return SdpaBwdDslSm100D512TwoByTwo
    if name == _SM100_D128_RECOMPUTE:
        from cudnn.sdpa.bwd.kernels.sm100.d128_f16_recompute.host import SdpaBwdDslSm100D128Recompute

        return SdpaBwdDslSm100D128Recompute
    if name == _SM100_D128:
        from cudnn.sdpa.bwd.api_dsl_sm100_d128 import SdpaBwdDslSm100D128

        return SdpaBwdDslSm100D128
    if name == _SM90:
        from cudnn.sdpa.bwd.api_dsl_sm90 import SdpaBwdDslSm90

        return SdpaBwdDslSm90
    if name == _SM90_WIDE:
        from cudnn.sdpa.bwd.api_dsl_sm90_wide import SdpaBwdDslSm90Wide

        return SdpaBwdDslSm90Wide
    if name == _SM90_TWO_SUBGROUP:
        from cudnn.sdpa.bwd.api_dsl_sm90_wide import SdpaBwdDslSm90TwoSubgroup

        return SdpaBwdDslSm90TwoSubgroup
    if name == _SM100_TWO_SUBGROUP:
        from cudnn.sdpa.bwd.api_dsl_sm100_wide import SdpaBwdDslSm100TwoSubgroup

        return SdpaBwdDslSm100TwoSubgroup
    if name == _SM100_WIDE576:
        from cudnn.sdpa.bwd.api_dsl_sm100_wide import SdpaBwdDslSm100Wide576

        return SdpaBwdDslSm100Wide576
    if name == _SM100_D128_FP8:
        from cudnn.sdpa.bwd.api_dsl_sm100_d128_fp8 import SdpaBwdDslSm100D128Fp8

        return SdpaBwdDslSm100D128Fp8
    if name == _SM100_D192:
        from cudnn.sdpa.bwd.kernels.sm100.d192_f16_accum.host import SdpaBwdDslSm100D192

        return SdpaBwdDslSm100D192
    if name == _SM100_D192_FP8:
        from cudnn.sdpa.bwd.api_dsl_sm100_d192_fp8 import SdpaBwdDslSm100D192Fp8

        return SdpaBwdDslSm100D192Fp8
    if name == _SM100_MXFP8:
        # Its own module: the MXFP8 lowering's imports stay out of the
        # half-precision adapters' way.
        from cudnn.sdpa.bwd import api_dsl_mxfp8_sm100

        return api_dsl_mxfp8_sm100.SdpaBwdDslSm100Mxfp8
    if name == _SM107:
        # Compatibility for the historical half adapter; fixed graph owners live beside their bodies.
        from cudnn.sdpa.bwd import api_dsl_sm107

        return getattr(api_dsl_sm107, name)
    if name == _SM100_D256:
        # The SM100 d=256 half row: the Rubin half chain's adapter over the 2x2-datapath body.
        from .kernels.sm100.d256_f16_2x2.host_sm100 import SdpaBwdDslSm100D256

        return SdpaBwdDslSm100D256
    if name == _SM107_D256_ENVELOPE:
        from .kernels.sm100.d256_f16_2x2.host_sm100 import SdpaBwdDslSm107D256Envelope

        return SdpaBwdDslSm107D256Envelope
    if name == _SM107_D512:
        # The cc 10.7 d512 half row: the SM100 large-head-dim chain's adapter over the cc 10.7 2x2-datapath stage 2.
        from .kernels.sm107.d512_f16_2x2.host import SdpaBwdDslSm107D512

        return SdpaBwdDslSm107D512
    from cudnn.sdpa.bwd import api_dsl

    return getattr(api_dsl, name)


def _fp8_adapter(name: str):
    if name == _SM107_FP8:
        return _adapter(name)
    if name == _SM120_FP8:
        from cudnn.sdpa.bwd.api_dsl_sm120_fp8 import SdpaBwdDslSm120Fp8

        return SdpaBwdDslSm120Fp8
    if name == _D512_FP8:
        from cudnn.sdpa.bwd.api_dsl_d512_fp8 import SdpaBwdDslD512Fp8

        return SdpaBwdDslD512Fp8
    if name == _SM100_D256_FP8:
        from cudnn.sdpa.bwd.api_dsl_sm100_d256_fp8 import SdpaBwdDslSm100D256Fp8

        return SdpaBwdDslSm100D256Fp8
    if name == _SM100_D128_FP8:
        from cudnn.sdpa.bwd.api_dsl_sm100_d128_fp8 import SdpaBwdDslSm100D128Fp8

        return SdpaBwdDslSm100D128Fp8
    if name == _SM100_D192_FP8:
        from cudnn.sdpa.bwd.api_dsl_sm100_d192_fp8 import SdpaBwdDslSm100D192Fp8

        return SdpaBwdDslSm100D192Fp8
    from cudnn.sdpa.bwd import api_dsl_sm107

    return getattr(api_dsl_sm107, name)


def _mxfp8_adapter(name: str):
    if name == _SM107_MXFP8:
        return _adapter(name)
    if name == _SM120_MXFP8:
        from cudnn.sdpa.bwd.api_dsl_sm120_mxfp8 import SdpaBwdDslSm120Mxfp8

        return SdpaBwdDslSm120Mxfp8
    if name == _D512_MXFP8:
        from cudnn.sdpa.bwd.api_dsl_d512_mxfp8 import SdpaBwdDslD512Mxfp8

        return SdpaBwdDslD512Mxfp8
    if name == _SM100_MXFP8:
        from cudnn.sdpa.bwd import api_dsl_mxfp8_sm100

        return api_dsl_mxfp8_sm100.SdpaBwdDslSm100Mxfp8
    if name == _SM100_D128_MXFP8:
        from cudnn.sdpa.bwd import api_dsl_mxfp8_sm100_d128

        return api_dsl_mxfp8_sm100_d128.SdpaBwdDslSm100D128Mxfp8
    from cudnn.sdpa.bwd import api_dsl_sm107

    return getattr(api_dsl_sm107, name)


def _cuda_driver():
    from cuda.bindings import driver

    return driver


from cudnn.sdpa.bwd.config_sm120 import (
    SEQ_KV_TILES as _SM120_KV_TILES,
    SEQ_Q_TILES as _SM120_Q_TILES,
    SUPPORTED_HEAD_DIMS as _SM120_HEAD_DIMS,
)
from cudnn.sdpa.bwd.kernels.sm107 import d256_half_contract as _sm107_d256_half
from cudnn.sdpa.bwd.kernels.sm100 import d512_half_contract as _sm100_d512_half
from cudnn.sdpa.bwd.kernels.sm120 import half_contract as _sm120_half
from cudnn.sdpa.bwd.kernels.sm80 import half_contract as _sm80_half
from cudnn.sdpa.bwd.kernels.sm100 import quantized_contract as _sm100_q

_LOG = logging.getLogger(__name__)

# Arch range this spec serves, inclusive, major*10 + minor as in
# engines/manifest.py. A range, not the exact device families that exist today:
# an sm120 kernel runs on the sm120 line, and enumerating members silently
# declines whatever ships next.
_BLACKWELL_GEFORCE = (120, 129)
# The SM100 line as fwd/engines.py spells it, and the Rubin (sm107) rows' tile
# of it: 107 up to the line's end, so the part that ships next is not declined.
_BLACKWELL = (100, 119)
_RUBIN = (107, 109)  # Thor (sm110) is an SM100-class part: the SM100 rows name it in ``sm_extra``
_THOR = 110


@dataclass(frozen=True)
class SdpaBwdKnobs:
    """Per-plan tuning request for the SDPA-backward engines.

    Typed fields internally; ``None`` means "no preference". Travels as
    ``PlanConfig.knobs``; each engine's :class:`Capabilities` row advertises the
    domain it honors, and the probe rejects the engine for any request outside
    that domain (a knob is honored or the engine is ineligible — never silently
    degraded). Publicly each field is one ``cudnn.knob_type`` of the shared
    vocabulary (``to_public`` / ``from_public``): ``TILE_M`` / ``TILE_N`` / ``SPLIT_K_SLC``.
    """

    tile_m: Optional[int] = None  # Q sequence tile width (q_tile)
    tile_n: Optional[int] = None  # KV sequence tile width (kv_tile)
    # CTAs sharing one (key tile, KV head) of the dK / dV reduction, each over ratio / split_k of the group's query heads;
    # their fp32 partials are folded in a fixed order, so every value gives repeatable bytes.
    split_k: Optional[int] = None

    _PUBLIC_KNOBS = (("tile_m", "TILE_M"), ("tile_n", "TILE_N"), ("split_k", "SPLIT_K_SLC"))

    def to_public(self) -> dict:
        """``{cudnn.knob_type: int}`` for every field that is set."""
        kt = cudnn.knob_type
        return {getattr(kt, member): int(getattr(self, field)) for field, member in self._PUBLIC_KNOBS if getattr(self, field) is not None}

    @classmethod
    def from_public(cls, public: dict) -> "SdpaBwdKnobs":
        """Inverse of :meth:`to_public`. Rejects knob types this operation has no field for."""
        kt = cudnn.knob_type
        by_type = {getattr(kt, member): field for field, member in cls._PUBLIC_KNOBS}
        kwargs = {}
        for knob, value in public.items():
            knob = kt(int(knob)) if not isinstance(knob, kt) else knob
            field = by_type.get(knob)
            if field is None:
                raise ValueError(f"knob {knob.name} is not a tuning axis of the SDPA-backward engines")
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError(f"knob {knob.name} value must be an int, got {value!r}")
            kwargs[field] = value
        return cls(**kwargs)


@dataclass(frozen=True)
class Capabilities:
    """What one backward ENGINE can serve — the envelope of graphs its
    lowering can honor. Compared field-by-field against SdpaGraphFacts in the
    probe."""

    # Arch RANGE, inclusive, encoded major*10 + minor as in engines/manifest.py.
    # A range and not a set of exact device families: an sm100 kernel runs on
    # everything in the sm100 line, so enumerating the parts that exist today
    # silently declines the ones that ship tomorrow. Rubin (sm107) and Thor
    # (sm110) are meant to reuse these kernels and an exact set excluded both.
    sm_lo: int
    sm_hi: int
    d: frozenset[int]  # supported head dims (d_qk == d_v unless dqk_ge_dv)
    # When True, ``d`` is an ENVELOPE upper bound: the lowering also serves any
    # graph with head dims <= max(d), computing on the smallest covering
    # kernel size (sm120 in place via TMA zero-fill; sm80 via host-side
    # zero-padding). False = exact-set membership.
    d_envelope: bool = False
    # Alignment rule for envelope rows: head dims must be multiples of this
    # (sm120's TMA 16-byte global-stride rule at 2 B/elem -> 8; sm80's
    # host-side padding has no such constraint -> 1).
    d_pad_multiple: int = 1
    # EXCLUSIVE lower bound on an envelope row: head dims must be > this. An
    # envelope with no floor silently claims every small head dim too, and pads
    # it onto the big kernel -- for the sm100 d512 backward that is the whole
    # 512-wide MMA for a d=128 graph, when a d256 flavor exists. 0 = no floor
    # (the sm120/sm80 rows are continuum kernels and want none).
    d_envelope_floor: int = 0
    # When True the lowering serves rectangular head dims with D_QK >= D_V
    # (e.g. 192/128); False requires D_QK == D_V.
    dqk_ge_dv: bool = False
    # True when stats is not contiguous (B, H_q, S_q, 1) in memory.
    strided_stats: bool = False
    dtypes: frozenset = frozenset({cudnn.data_type.HALF, cudnn.data_type.BFLOAT16})  # cudnn.data_type, see graph_analyzer
    # Quantization family (mirrors fwd/engines.py): a row serves exactly one of
    # half ``sdpa_backward`` (both False), block-scale MXFP8
    # ``sdpa_mxfp8_backward`` (is_mxfp8), or per-tensor FP8
    # ``sdpa_fp8_backward`` (is_fp8; no row yet). ``out_dtypes`` is the domain
    # of the half-precision side of a quantized graph (o_f16 / dO_f16 / dQ /
    # dK / dV share it); empty on half rows, where the io dtype IS ``dtypes``.
    is_mxfp8: bool = False
    is_fp8: bool = False
    out_dtypes: frozenset = frozenset()
    # MXFP8 backward: amax_dQ / amax_dK / amax_dV outputs. The kernels write
    # half-precision gradients and do not produce these; a graph requesting
    # one (set_output(True)) is declined rather than left with garbage.
    amax_dgrad: bool = False

    # optional features a backward graph may request
    gqa: bool = False  # h_q != h_kv
    # The band axes a graph may request, in the PRE-MODEL declaration spelling
    # (see cudnn.sdpa.band): causal (right bound 0), bottom-right anchor, sliding
    # window (left bound), right-band widening (right bound > 0).  Mapped ONCE,
    # in __post_init__ below, onto ``band`` -- the canonical set the probe
    # decides with; a restricted row declares ``band`` instead, and declaring
    # both is allowed only while they agree exactly.
    causal: bool = False
    bottom_right: bool = False
    deterministic: bool = False  # use_deterministic_algorithm=True
    dbias: bool = False  # dBias output
    dsink: bool = False  # dSink_token output
    bias: bool = False
    dropout: bool = False
    score_mod: bool = False
    paged_kv: bool = False
    alibi: bool = False
    block_mask: bool = False
    rng_dump: bool = False
    score_max: bool = False
    score_sum_exp: bool = False
    # The row serves a runtime attn_scale (a pass-by-value FP32 scalar read at every execute) on every cc it runs on; a
    # sign its constant admission refuses is refused at execute. Routing a runtime-scale graph to the row is placement's call.
    dynamic_scale: bool = True
    unfuse_fma: bool = False
    seq_q_trim: bool = False
    right_band_widening: bool = False
    swa: bool = False
    padded: bool = False
    sink: bool = False
    thd: bool = False
    # cu_seq_len_q / cu_seq_len_kv prefix sums. No BACKWARD graph can carry
    # them -- the port is forward-only (SDPA_backward_attributes has no
    # CU_SEQ_LEN_* input), so no row claims this and none can be tested.
    cu_seq_len: bool = False
    # THD is a SEPARATE code path (packed views + a blocked S/dS workspace), so
    # a feature the dense path serves is not automatically served under THD.
    #
    # A conjunction flag here is TRANSITIONAL AND MEANT TO BE DELETED, not
    # accumulated: it earns its place only while some row genuinely cannot serve
    # the pair, and once the last one can it is vacuous -- it can never fire --
    # so the field, its branch in mismatch() and its tests all go, rather than
    # sitting at True forever as a widening record of what the packed path once
    # could not do.
    #
    # `thd_causal` and `thd_gqa` were both removed on exactly that rule, once
    # sdpa_bwd_sm100 -- then the only row that set `thd` -- served the causal
    # family and then GQA. NOTHING is left here: the packed path's remaining
    # limits (`thd_declared_totals`, packed BSHD rows, no bias) are not feature
    # conjunctions, they are properties of the path itself and mismatch()
    # applies them to every THD row. Think twice before adding another.
    # True when THD REQUIRES sdpa(max_total_seq_len_q=..., max_total_seq_len_kv=...):
    # the row's workspace is sized from the packed token totals at BUILD time,
    # before any buffer exists.
    thd_declared_totals: bool = False
    # s_q == 1 (decode-shaped) graphs; rows whose kernels are prefill-only gate
    # them off.
    decode: bool = True
    # Dense layout envelope this engine accepts (mirrors fwd/engines.py):
    #   "bshd"       — Q/K/V/O must be BSHD-physical (stride order 3,1,2,0).
    #   "dense_flex" — any B/H/S stride permutation, padded (oversized)
    #                  strides included, as long as the head dim is
    #                  innermost-contiguous (stride 1) and the strides are
    #                  non-broadcast / non-overlapping (facts.dense_layout;
    #                  see graph_analyzer.dense_layout_ok).
    layouts: frozenset[str] = frozenset({"bshd"})

    # Tuning-knob domains this engine's lowering honors (see SdpaBwdKnobs).
    tile_ms: frozenset[int] = frozenset()
    tile_ns: frozenset[int] = frozenset()
    split_ks: frozenset[int] = frozenset()
    # Bottom-right causal is served only when S_q is a multiple of this (1 = any
    # S_q, the default).  A body that derives the bottom-right diagonal S_kv - S_q
    # (and the q-tile trim behind it) from its PADDED q extent is wrong by
    # (pad - S_q) rows on a ragged S_q -- finite, no crash -- so its row declines
    # the shape at eligibility instead of serving it.  Set to the body's q pad
    # (sdpa_bwd_sm107_fp8: 128, no seqlen_q_real in its ABI); a body that
    # threads the real length keeps 1.  Appended last: Capabilities is
    # positional-append-only.
    bottom_right_s_q_multiple: int = 1
    # THD ports may be head-interleaved (head stride >= D, a multiple of 8
    # elements); rows without it require head stride == D.
    thd_head_stride: bool = False
    # attn_scale = 0, claimed by rows qualified on GPU at zero scale, masked and unmasked (#1435).
    zero_scale: bool = False
    # THD caller buffers are addressed at the bound ragged offsets (per-port
    # token origins, whole tokens by precondition), not at prefix(lengths).
    # Appended last: Capabilities is positional-append-only.
    thd_ragged_offsets: bool = False
    # A stricter subset of BSHD-physical: no padding between rows, heads or
    # batches. The single-launch d128 body reconstructs compact tensor maps.
    compact_bshd: bool = False
    # Declaration-only constraints shared by a row's implementation variants.
    # Appended for positional compatibility; no graph parsing, kernel imports,
    # allocation or compilation. The row supplies the verdict from pure facts.
    declaration_check: Optional[Callable[["ga.SdpaGraphFacts", Any], Optional[str]]] = None
    # Logical Q/K and V widths are independently masked within a covering
    # flavor; neither equality nor D_QK >= D_V is required. Append-only.
    independent_head_dims: bool = False

    # The canonical band-support SET this row claims (cudnn.sdpa.band), the
    # model the probe decides with.  APPENDED at the end for the append-only
    # contract; ``None`` means "derive from the legacy flags above", and a row
    # needing a restricted claim passes an explicit BandSupport (the MXFP8
    # backward row: causal + swa with the window paired with the causal
    # diagonal only, ``window_right``).  __post_init__
    # resolves it, so ``capabilities.band`` is never None after construction,
    # and a legacy flag that is SET outside an explicit claim is refused there.
    band: Optional["band.BandSupport"] = None
    # A packed implementation can have a narrower native tile domain than its
    # dense sibling. Empty retains the row's existing dense domain.
    thd_tile_ms: frozenset[int] = frozenset()
    thd_tile_ns: frozenset[int] = frozenset()
    # Joint geometry/resource constraints that independent knob domains cannot
    # express. Declaration-only, with the same resolved geometry as lowering.
    knob_check: Optional[Callable[["ga.SdpaGraphFacts", Any], Optional[str]]] = None
    # The fixed main implementation of an engine that names one body. Append-only.
    implementation: str = ""
    # The bodies a multi-body row can run for a graph, from declaration facts alone: one name, or a tuple
    # of every legal body with the row's default first. The lowering dispatches on the same function. An
    # owner admits any graph it is legal for; the row declines a graph whose default it delegated. None =
    # one body.
    select_implementation: Optional[Callable[["ga.SdpaGraphFacts"], Any]] = None
    # Bodies a row has handed to explicit engines (:func:`explicit_engine`). A graph selecting one is
    # declined here, so neither an automatic route nor an old record reaches the row for it.
    delegated: frozenset[str] = frozenset()
    # cc codes outside [sm_lo, sm_hi] the row also serves (Thor on the SM100-line rows, cc 8.6 on the SM89 rows).
    sm_extra: frozenset[int] = frozenset()
    # A ``bias`` row that reads the bias through its declared strides: ``(1|B, 1|H_q, 1|S_q, S_kv)``, a stride-0 batch /
    # head / query axis broadcasting.  False = the compact ``(1|B, H_q, S_q, S_kv)`` bias.
    bias_strided: bool = False
    # dSink from the shared fixed-order pass after the row's launch (``bwd/dsink_pass.py``); the row's adapter is then built
    # without the sink ports, which its main kernels do not need (Stats carry the sink). Set with ``sink`` and ``dsink``.
    # "always": the row's kernels take no sink. "deterministic": the row's own dSink is not fixed-order, so the pass
    # replaces it only under ``use_deterministic_algorithm``.
    dsink_pass: str = ""
    # Per-tensor FP8: also serve the HYBRID mix (``facts.fp8_hybrid``: E4M3 Q/K/V/O, E5M2 dO).
    fp8_hybrid: bool = False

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


def _thd_offsets_mismatch(capabilities: Capabilities, facts: "ga.SdpaGraphFacts") -> Optional[str]:
    """A THD graph always binds ragged offsets, and whether they equal prefix(lengths) is runtime data. A row that addresses
    sequences at the length prefixes would silently mis-address a padded layout (cu_seqlens_padded), so it declines THD."""
    if facts.thd and capabilities.thd and not capabilities.thd_ragged_offsets:
        return "THD graphs bind ragged offsets (possibly padded), which this row does not read; it addresses sequences at the length prefixes"
    return None


def mismatch(capabilities: Capabilities, facts: "ga.SdpaGraphFacts", requested: Any = None) -> Optional[str]:
    """First reason this engine is not a candidate for these facts and tuning
    knobs, or ``None`` when lowering should perform the final feasibility check.
    """
    reason = _declared_mismatch(capabilities, facts, requested)
    if reason is not None or capabilities.select_implementation is None:
        return reason
    legal = legal_implementations(capabilities, facts)
    if capabilities.implementation and capabilities.implementation not in legal:
        return f"{capabilities.implementation} does not run this graph; its declaration selects {legal[0]}"
    if legal[0] in capabilities.delegated:
        return f"this graph is owned by the explicit implementation engine {legal[0]}"
    return None


def legal_implementations(capabilities: Capabilities, facts: "ga.SdpaGraphFacts") -> tuple:
    """The bodies ``capabilities``' row can run for ``facts``, its default first; ``()`` for a one-body engine."""
    if capabilities.select_implementation is None:
        return ()
    selected = capabilities.select_implementation(facts)
    return (selected,) if isinstance(selected, str) else tuple(selected)


def _declared_mismatch(capabilities: Capabilities, facts: "ga.SdpaGraphFacts", requested: Any) -> Optional[str]:
    if facts.invalid:
        return facts.invalid
    if facts.mixed_qkv_ragged:
        return "nonpaged FROST SDPA requires Q, K, and V to be all dense or all ragged"
    if not facts.is_backward:
        return "this engine serves sdpa_backward() graphs only"
    if requested is not None:
        if not isinstance(requested, SdpaBwdKnobs):
            return f"knob request is a {type(requested).__name__}, not SdpaBwdKnobs — wrong operation's vocabulary"
        for value, domain, label in (
            (requested.tile_m, (capabilities.thd_tile_ms or capabilities.tile_ms) if facts.thd else capabilities.tile_ms, "tile_m"),
            (requested.tile_n, (capabilities.thd_tile_ns or capabilities.tile_ns) if facts.thd else capabilities.tile_ns, "tile_n"),
            (requested.split_k, capabilities.split_ks, "split_k"),
        ):
            if value is not None and value not in domain:
                return f"requested {label}={value} is outside this engine's domain {sorted(domain)}"
    cc = facts.device_cc
    sm = None if cc is None else cc[0] * 10 + cc[1]
    if sm is None or not (capabilities.sm_lo <= sm <= capabilities.sm_hi or sm in capabilities.sm_extra):
        extra = "".join(f" or SM{code}" for code in sorted(capabilities.sm_extra))
        return f"requires SM{capabilities.sm_lo}-{capabilities.sm_hi}{extra}; current device is {cc}"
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
    # AGENTS.md Rule 7, the ARCH half (fwd/engines.py has the same line): the floor (4.7.0) is below what the Rubin rows need
    # (a DSL that knows sm_107a, >= 4.8.0).  Said HERE so a cc 10.7 box on a 4.7.x DSL gets a typed decline at eligibility
    # instead of `KeyError: 'sm_107a'` out of Arch.from_string inside the template compile, after the plan is already ranked --
    # and, for the MXFP8 row (the graph's sole provider on Rubin), cudnnGraphNotSupportedError instead of a crash.
    arch_error = cutedsl_arch_requirement_error(cc) or cutedsl_compiler_requirement_error(cc)
    if arch_error is not None:
        return arch_error
    if (facts.is_mxfp8, facts.is_fp8) != (capabilities.is_mxfp8, capabilities.is_fp8):
        quant = (
            "block-scale MXFP8 (sdpa_mxfp8_backward)"
            if capabilities.is_mxfp8
            else "per-tensor FP8 (sdpa_fp8_backward)" if capabilities.is_fp8 else "half (fp16/bf16) sdpa_backward"
        )
        return f"this engine serves only {quant} graphs"
    if capabilities.dqk_ge_dv and not capabilities.independent_head_dims:
        if facts.d_qk < facts.d_v:
            return f"D_QK must be >= D_V; graph has D_QK={facts.d_qk}/D_V={facts.d_v}"
    elif not capabilities.independent_head_dims and facts.d_qk != facts.d_v:
        return f"D_QK must equal D_V; graph has D_QK={facts.d_qk}/D_V={facts.d_v}"
    if capabilities.d_envelope:
        if max(facts.d_qk, facts.d_v) > max(capabilities.d):
            return f"head dims (D_QK={facts.d_qk}, D_V={facts.d_v}) exceed the {max(capabilities.d)} envelope"
        m = capabilities.d_pad_multiple
        if m > 1 and (facts.d_qk % m != 0 or facts.d_v % m != 0):
            return f"the envelope serves head-dim multiples of {m} (TMA 16-byte global-stride rule); graph has D_QK={facts.d_qk}/D_V={facts.d_v}"
        fl = capabilities.d_envelope_floor
        if fl and min(facts.d_qk, facts.d_v) <= fl:
            return f"the envelope's floor is D > {fl} (a smaller flavor owns these); graph has D_QK={facts.d_qk}/D_V={facts.d_v}"
    elif facts.d_qk not in capabilities.d:
        return f"serves D in {sorted(capabilities.d)}; graph has D={facts.d_qk}"
    elif facts.d_v not in capabilities.d:
        return f"serves D_V in {sorted(capabilities.d)}; graph has D_V={facts.d_v}"
    if facts.dtype not in capabilities.dtypes:
        return f"dtype {facts.dtype} not in {sorted(str(d) for d in capabilities.dtypes)}"
    if capabilities.is_mxfp8 or capabilities.is_fp8:
        if not facts.uniform_dtype and not (capabilities.fp8_hybrid and facts.fp8_hybrid):
            return "the FP8 payloads (K/V/dO and the transposed copies) must share Q's dtype"
        if facts.dtype_o not in capabilities.out_dtypes:
            return f"half-precision O/dO_f16/dQ/dK/dV dtype {facts.dtype_o} not in {sorted(str(d) for d in capabilities.out_dtypes)}"
        if not facts.uniform_out_dtype:
            return "o_f16/dO_f16/dQ/dK/dV dtypes must match"
        if facts.has_amax_dgrad and not capabilities.amax_dgrad:
            return "graph requests amax_dQ/dK/dV outputs, which this engine does not produce"
    elif not facts.uniform_dtype:
        return "K/V/O/dO/dQ/dK/dV dtypes must match Q"
    if facts.h_q != facts.h_kv and not capabilities.gqa:
        return f"GQA / MQA is not supported (H_q={facts.h_q}, H_kv={facts.h_kv})"
    if "dense_flex" in capabilities.layouts:
        if not facts.dense_layout:
            return (
                "Q/K/V/O/dO/dQ/dK/dV must have the head dim innermost-contiguous (stride 1) and "
                "non-broadcast, non-overlapping strides (any B/H/S order, padded strides allowed)"
            )
    elif not facts.bshd_layout:
        ports = "Q/K/V/O/dO/dQ/dK/dV" + ("/q_T/k_T/dO_T/dO_f16" if facts.is_mxfp8 else "")
        return f"{ports} must be BSHD-physical (stride order 3,1,2,0)"
    if capabilities.compact_bshd:
        for name, dim, stride in facts.port_layouts:
            b, h, s, d = (int(n) for n in dim)
            expected = (s * h * d, d, h * d, 1)
            if facts.thd:
                # Ragged offsets own sequence origins, so batch pitch is not
                # addressed. Token pitch still matters for S_max == 1.
                compact = int(stride[2]) == h * d and (h == 1 or int(stride[1]) == d) and int(stride[3]) == 1
            else:
                compact = not any(int(n) != 1 and int(st) != want for n, st, want in zip(dim, stride, expected))
            if not compact:
                return f"{name} must use compact BSHD storage; got stride {tuple(stride)}"

    # The band decision goes through the canonical model (cudnn.sdpa.band):
    # BandFacts is the graph's ask, ``capabilities.band`` the row's claim.  Built
    # HERE, after the cheap arch/dtype/shape declines, so a probe that is going to
    # reject the graph anyway does not pay for it; the checks are spliced in at the
    # positions this probe has always used, so the first reported reason is
    # unchanged.  BandSupport.decline() is the same decision in a single call.
    band_facts = band.BandFacts.from_sdpa_facts(facts)
    band_support = capabilities.band
    for fact, cap, label in (
        # Row-neutral reason: the sm120 / sm80 rows accumulate dQ through fp32 atomics, but the sm107 chains have no atomics at
        # all and simply have not claimed the two-run bitwise guarantee yet -- the old shared text was false for them.
        (facts.deterministic, capabilities.deterministic, "use_deterministic_algorithm (this engine has not claimed the two-run bitwise guarantee)"),
        (facts.has_dbias, capabilities.dbias, "dBias output"),
        (facts.has_dsink, capabilities.dsink, "dSink_token output"),
        (facts.has_bias, capabilities.bias, "bias"),
        (facts.has_dropout, capabilities.dropout, "dropout"),
        (facts.has_score_mod, capabilities.score_mod, "score_mod"),
        (facts.has_paged_kv, capabilities.paged_kv, "paged attention"),
        (facts.has_alibi, capabilities.alibi, "ALiBi"),
        (facts.has_block_mask, capabilities.block_mask, "block_mask"),
        (facts.has_rng_dump, capabilities.rng_dump, "rng_dump"),
        (facts.has_score_max, capabilities.score_max, "score_max"),
        (facts.has_score_sum_exp, capabilities.score_sum_exp, "score_sum_exp"),
        (facts.dynamic_scale, capabilities.dynamic_scale, "tensor attn_scale"),
        (facts.scale == 0.0, capabilities.zero_scale, "attn_scale = 0"),
        (facts.has_unfuse_fma, capabilities.unfuse_fma, "unfuse_fma"),
        (facts.seq_q_trim, capabilities.seq_q_trim, "seq_len_q without padding mask"),
        # Symmetric on every axis (see fwd/engines.py): the mode the graph asks
        # for by leaving a flag unset is part of the row's claim too.
        (True, band_support.serves_right_mode(band_facts.right_mode), band.LABEL_RIGHT[band_facts.right_mode]),
        (True, band_support.serves_left_mode(band_facts.left_mode), band.LABEL_LEFT[band_facts.left_mode]),
        # A ragged graph always sets `padded` (its lengths ARE the mask), but a
        # row may serve the packed path without serving DENSE padding -- the
        # dense mask needs the per-batch length threaded into a kernel that
        # compiles a scalar. Mirrors fwd/engines.py.
        (facts.padded and not facts.thd, capabilities.padded, "padding mask"),
        (facts.has_sink, capabilities.sink, "sink token"),
        (facts.thd, capabilities.thd, "THD / ragged"),
        (facts.has_cu_seq_len, capabilities.cu_seq_len, "cu_seq_len_q / cu_seq_len_kv"),
    ):
        if fact and not cap:
            return f"graph uses {label}, which this engine does not support"
    if facts.dynamic_scale:
        reason = ga.runtime_scale_decline(facts)
        if reason is not None:
            return reason

    reason = _thd_offsets_mismatch(capabilities, facts)
    if reason is not None:
        return reason
    if facts.thd and capabilities.thd:
        if capabilities.thd_declared_totals and any(t is None or int(t) <= 0 for t in (facts.max_total_seq_len_q, facts.max_total_seq_len_kv)):
            return (
                "THD requires positive sdpa_backward(max_total_seq_len_q=..., max_total_seq_len_kv=...): "
                "the packed workspace is sized from the declared token totals at build time"
            )
        # The packed path binds the caller's buffers straight to kernels whose
        # operands are BSHD rows; it has no staging copy to fix a layout up.
        if not facts.bshd_layout:
            return "Q/K/V/O/dO/dQ/dK/dV must be BSHD-physical under THD (the packed path has no staging copy)"
        # PACKED rows, not necessarily compact: the kernels address a row as
        # ``token * token_stride + head * head_stride + col`` with each port's
        # own plan-time strides, so a view into a wider per-token record (a K
        # or V slice of an interleaved [T, 2, H, D] buffer, token stride
        # 2*H*D) or a head-interleaved record (head stride D + gap) is served
        # at those strides. Required: element stride 1, head stride >= D and
        # token stride >= H * head_stride, each a multiple of 8 fp16/bf16
        # elements so every head base stays 16-byte aligned (the cp.async
        # loads move 16-byte chunks). The batch stride is not consulted (a ragged
        # port's sequences start at its ragged offsets). The TOKEN stride is
        # always checked: the packed view walks every token of every sequence
        # with it, so it is load-bearing even when the envelope S_max is 1.
        # The head and element strides wildcard on a size-1 extent, as in
        # bshd_layout_ok. The adapters re-check this at build; declining here
        # keeps the ranked plan list honest.
        for name, dim, stride in facts.port_layouts:
            _, h, _, d = (int(x) for x in dim)
            ts = int(stride[2])
            hs = int(stride[1]) if h > 1 else d
            head_ok = h == 1 or (hs == d if not capabilities.thd_head_stride else (hs >= d and hs % 8 == 0))
            token_ok = ts >= h * hs and ts % 8 == 0
            elem_ok = d == 1 or int(stride[3]) == 1
            if not (head_ok and token_ok and elem_ok):
                return (
                    f"{name} must be packed BSHD rows under THD (element stride 1, "
                    f"{'head stride >= D and ' if capabilities.thd_head_stride else 'head stride D, '}"
                    f"token stride >= H * head stride, each a multiple of 8 elements); got stride {tuple(stride)}"
                )
        # A packed graph has no [B, H, S_q, S_kv] bias: the per-sequence score
        # rectangles are different sizes, and the kernels' bias read is the
        # dense one. Dense-only on every THD row.
        if facts.has_bias or facts.has_dbias:
            return "bias / dBias is dense-only under THD (a packed graph has no [B, H, S_q, S_kv] bias)"

    if capabilities.declaration_check is not None:
        reason = capabilities.declaration_check(facts, version)
        if reason is not None:
            return reason

    if capabilities.knob_check is not None:
        reason = capabilities.knob_check(facts, requested)
        if reason is not None:
            return reason

    if facts.has_dsink and not facts.has_sink:
        return "dSink_token output requires a sink_token input"
    if capabilities.dsink_pass and facts.has_sink:
        from .dsink_pass import port_mismatch, uses_pass

        reason = port_mismatch(facts) if uses_pass(capabilities, facts) else None
        if reason is not None:
            return reason
    if facts.s_q == 1 and not capabilities.decode:
        return "s_q == 1 (decode) is out of scope for the prefill kernels"
    if band_facts.anchor == band.ANCHOR_BOTTOM_RIGHT and not band_facts.has_diagonal:
        return band.REASON_ANCHOR_WITHOUT_DIAGONAL
    if not band_support.serves_anchor(band_facts):
        # The backward probe has always said "engine" here (the forward one says
        # "kernel"); band.anchor_reason keeps both wordings in one definition.
        return band.anchor_reason("engine", anchor=band_facts.anchor)
    if not band_support.serves_window_with(band_facts):
        return band.window_right_reason(band_support.window_right)
    m = capabilities.bottom_right_s_q_multiple
    if facts.bottom_right and m > 1 and facts.s_q % m != 0:
        return (
            f"bottom-right causal on this engine needs S_q % {m} == 0 (the body derives the diagonal S_kv - S_q "
            f"from its padded S_q; follow-up: thread seqlen_q_real like the f16 body); graph has S_q={facts.s_q}"
        )

    if facts.stats_t is not None:
        if facts.stats_t.get_data_type() != cudnn.data_type.FLOAT:
            return f"stats must be fp32; got {facts.stats_t.get_data_type()}"
        s_dim = tuple(facts.stats_t.get_dim())
        s_stride = tuple(facts.stats_t.get_stride())
        expect_dim = (facts.b, facts.h_q, facts.s_q, 1)
        if s_dim != expect_dim:
            return f"stats must be (B, H_q, S_q, 1) = {expect_dim}; got {s_dim}"
        if facts.thd and capabilities.thd:
            # Ragged Stats is PACKED, so its declared strides describe the
            # packing, not the (B, H, S_max, 1) envelope: token-major
            # (stride_h == 1, stride_s == H_q -- cuDNN's ragged-Stats recipe) or
            # head-major (stride_s == 1, stride_h == the head stride, which the
            # FROST forward emits rounded up to a 64-token capacity). Anything
            # else is a packing this row cannot read.
            if getattr(facts.stats_t, "ragged_offset", None) is None:
                # A DENSE (B, H_q, S_max, 1) stats tensor on a ragged graph is a
                # legal cuDNN graph, and its stride reads as head-major
                # (stride_s == 1, stride_h == S_max) while its storage is
                # per-batch rectangles. Declining it is what keeps the packing
                # inference below from mis-reading that layout.
                return "THD stats must be ragged (packed); a dense per-batch stats tensor is not read by the packed path"
            stride_h, stride_s = s_stride[1], s_stride[2]
            packing = ga.thd_stats_packing(stride_h, stride_s, facts.h_q)
            head_major = packing == "head_major"
            if packing is None:
                return (
                    f"THD stats must be packed token-major (stride_h == 1, stride_s == {facts.h_q}) "
                    f"or head-major (stride_s == 1, stride_h == head stride); got stride {s_stride}"
                )
            # Head-major: the head stride is the caller's, and the kernel reads
            # [0, h, row] at it for every row below the packed token extent the
            # adapter binds (min(B * S_max, declared) -- see thd_total_q). A
            # shorter stride would put the later heads past the buffer.
            if head_major and facts.max_total_seq_len_q is not None and stride_h < min(facts.b * facts.s_q, facts.max_total_seq_len_q):
                return (
                    f"THD head-major stats head stride {stride_h} must cover the packed token total " f"{min(facts.b * facts.s_q, facts.max_total_seq_len_q)}"
                )
        elif capabilities.strided_stats:
            if any(st == 0 and d > 1 for d, st in zip(s_dim, s_stride)):
                return f"stats must not broadcast (stride 0 on a size > 1 dim); got stride {s_stride}"
        else:
            expect_stride = (facts.h_q * facts.s_q, facts.s_q, 1, 1)
            if s_stride != expect_stride:
                return f"stats must be contiguous {expect_stride}; got stride {s_stride}"

    if facts.has_dbias and not facts.has_bias:
        return "dBias output requires a bias input"
    for bias_like_t, label in ((facts.bias_t if facts.has_bias else None, "bias"), (facts.dbias_t if facts.has_dbias else None, "dBias")):
        if bias_like_t is None:
            continue
        dim = tuple(bias_like_t.get_dim())
        if capabilities.bias_strided and label == "bias":
            stride = tuple(bias_like_t.get_stride())
            if len(dim) != 4 or dim[0] not in (1, facts.b) or dim[1] not in (1, facts.h_q) or dim[2] not in (1, facts.s_q) or dim[3] != facts.s_kv:
                return f"bias must be (1|B, 1|H_q, 1|S_q, S_kv) = (1|{facts.b}, 1|{facts.h_q}, 1|{facts.s_q}, {facts.s_kv}); got {dim}"
            if any(st < 0 for st in stride) or (facts.s_kv > 1 and stride[3] == 0):
                return f"bias strides must be non-negative with a stepping key axis; got {stride}"
            if bias_like_t.get_data_type() not in (facts.dtype, cudnn.data_type.FLOAT):
                return f"bias must be fp32 or match the io dtype {facts.dtype}; got {bias_like_t.get_data_type()}"
            continue
        if dim not in ((1, facts.h_q, facts.s_q, facts.s_kv), (facts.b, facts.h_q, facts.s_q, facts.s_kv)):
            return f"{label} must be (1|B, H_q, S_q, S_kv) = (1|{facts.b}, {facts.h_q}, {facts.s_q}, {facts.s_kv}); got {dim}"
        expect_bias_stride = (facts.h_q * facts.s_q * facts.s_kv, facts.s_q * facts.s_kv, facts.s_kv, 1)
        if tuple(bias_like_t.get_stride()) != expect_bias_stride:
            return f"{label} must be contiguous {expect_bias_stride}; got stride {tuple(bias_like_t.get_stride())}"
        if bias_like_t.get_data_type() not in (facts.dtype, cudnn.data_type.FLOAT):
            return f"{label} must be fp32 or match the io dtype {facts.dtype}; got {bias_like_t.get_data_type()}"
    if facts.has_dbias and tuple(facts.dbias_t.get_dim()) != tuple(facts.bias_t.get_dim()):
        return f"dBias dims must match the bias dims {tuple(facts.bias_t.get_dim())}; got {tuple(facts.dbias_t.get_dim())}"
    if facts.has_dbias and facts.deterministic and facts.b > 1 and tuple(facts.bias_t.get_dim())[0] == 1:
        return "deterministic dBias requires a per-batch bias when B > 1 (a broadcast bias reduces over B through unordered atomics)"
    return None


@dataclass(frozen=True)
class EngineSpec:
    name: str
    capabilities: Capabilities
    lower: "Callable[[EngineSpec, ga.SdpaGraphFacts, Any], Any]"
    # The row whose candidate position, default tiles and placement decisions this engine inherits
    # (:func:`policy_name`); empty = its own name.
    policy: str = ""


def policy_name(spec: EngineSpec) -> str:
    """The row name the heuristics and ``placement_table`` key ``spec``'s decisions by."""
    return spec.policy or spec.name


def explicit_engine(row: EngineSpec, implementation: str, lower, **narrowed) -> EngineSpec:
    """One of ``row``'s bodies as its own engine: the row's contract, admitted where the row's
    ``select_implementation`` picks ``implementation``. ``narrowed`` replaces fields the body does not span."""
    capabilities = replace(row.capabilities, implementation=implementation, delegated=frozenset(), **narrowed)
    return EngineSpec(implementation, capabilities, lower, policy=row.name)


def _sm120_spec() -> EngineSpec:
    from .sm120_thd_contract import graph_mismatch, knob_mismatch

    return EngineSpec(
        name="sdpa_bwd_sm120",
        capabilities=Capabilities(
            zero_scale=True,
            sm_lo=_BLACKWELL_GEFORCE[0],
            sm_hi=_BLACKWELL_GEFORCE[1],
            # Any head size multipled of 8
            d=frozenset((*_SM120_HEAD_DIMS, 512, 576)),
            d_envelope=True,  # any multiple of 8 computes on the next native size (TMA zero-fill)
            d_pad_multiple=8,
            independent_head_dims=True,  # up to D256 a value head may be wider; the wide body's declaration check bounds D_V
            dtypes=frozenset({cudnn.data_type.HALF, cudnn.data_type.BFLOAT16}),
            gqa=True,
            causal=True,
            bottom_right=True,
            right_band_widening=True,
            swa=True,
            padded=True,
            sink=True,
            dsink=True,
            bias=True,
            dbias=True,
            layouts=frozenset({"bshd", "dense_flex"}),
            strided_stats=True,
            deterministic=True,
            thd=True,
            thd_declared_totals=True,
            thd_ragged_offsets=True,
            thd_head_stride=True,
            thd_tile_ms=frozenset({16, 32, 64}),
            thd_tile_ns=frozenset({16, 32, 64}),
            declaration_check=graph_mismatch,
            knob_check=knob_mismatch,
            tile_ms=frozenset((*_SM120_Q_TILES, 16)),
            tile_ns=frozenset((*_SM120_KV_TILES, 16)),
            select_implementation=_sm120_half.select_implementation,
            delegated=frozenset({_sm120_half.FUSED, _sm120_half.TWO_SUBGROUP}),
        ),
        lower=lower_dsl_bwd,
    )


def _sm120_f16_fused_spec() -> EngineSpec:
    """The row's dense body for D_QK and D_V up to 256."""
    from .kernels.sm120.f16_fused.host import lower

    return explicit_engine(
        _sm120_spec(),
        _sm120_half.FUSED,
        partial(lower, lower_impl=partial(lower_dsl_bwd, api_type=_SM120)),
        d=frozenset(_SM120_HEAD_DIMS),
        tile_ms=frozenset(_SM120_Q_TILES),
        tile_ns=frozenset(_SM120_KV_TILES),
        thd=False,
        thd_declared_totals=False,
        thd_ragged_offsets=False,
        thd_head_stride=False,
        thd_tile_ms=frozenset(),
        thd_tile_ns=frozenset(),
    )


def _sm120_f16_two_subgroup_spec() -> EngineSpec:
    """The SM80 two-subgroup body compiled for SM120: THD graphs and every graph with D_QK or D_V above 256."""
    from .kernels.sm120.f16_two_subgroup.host import lower

    # A dense graph reaches it only with a head dim above 256, where the tile is 16 x 16.
    return explicit_engine(
        _sm120_spec(),
        _sm120_half.TWO_SUBGROUP,
        partial(lower, lower_impl=partial(lower_dsl_bwd, api_type=_SM120)),
        tile_ms=frozenset({16}),
        tile_ns=frozenset({16}),
        dsink_pass="always",
    )


def analyze_for(spec: EngineSpec, graph, knobs: Optional[SdpaBwdKnobs] = None):
    """``(facts, reason)``: the parsed graph and the first reason ``spec``
    cannot serve it under ``knobs`` (``None`` when it can).

    The single eligibility entry point, shared by :func:`probe`, :func:`build`
    and ``engine.FrostSdpaBwdEngine.check_support``. ``knobs`` is the plan's
    tuning request (``PlanConfig.knobs``), ``None`` for no preference.
    """
    # The record validate() attached, not a fresh parse: one per graph, shared
    # with whatever ranked these plans before this engine was imported.
    facts = graph._facts_for(ga.analyze)
    if facts is None:
        return None, "graph is not a single sdpa_backward() node"
    return facts, mismatch(spec.capabilities, facts, knobs)


def build(spec: EngineSpec, graph, knobs: Optional[SdpaBwdKnobs] = None):
    """Lower ``spec`` for ``graph``, or raise the bare ineligibility reason (the
    caller — the engine — names itself in the message)."""
    facts, reason = analyze_for(spec, graph, knobs)
    if reason is not None:
        raise ValueError(reason)
    from cudnn._experimental_warnings import lowering_graph_plan

    with lowering_graph_plan():
        return spec.lower(spec, facts, knobs)


def _thd_ctor_facts(facts: "ga.SdpaGraphFacts", stats_geom) -> dict:
    """The THD plan-time facts every sm107-line adapter constructor takes, derived ONCE for the three lowerings: ``thd``, the
    caller-declared packed token totals (under THD they SIZE the blocked S/dS workspace, which ``scratch_workspace_bytes()``
    has to answer at build time -- why ``mismatch()`` requires them there) and the packed Stats packing, read off the ragged
    declaration exactly as the forward reads it (native forward THD binding): token-major ``(T, H)`` -- cuDNN's ragged-Stats
    recipe -- or head-major ``(1, QH, head_stride)``, which is what the FROST forward emits natively (``mismatch()`` has already
    rejected anything that is neither).  Off a dense graph every fact is its default."""
    thd = facts.thd
    stats_stride_h, stats_stride_s = (int(stats_geom[1][1]), int(stats_geom[1][2])) if thd else (0, 0)
    stats_token_major = thd and ga.thd_stats_packing(stats_stride_h, stats_stride_s, facts.h_q) == "token_major"
    return {
        "thd": thd,
        "max_total_seq_len_q": facts.max_total_seq_len_q,
        "max_total_seq_len_kv": facts.max_total_seq_len_kv,
        "thd_stats_token_major": stats_token_major,
        "thd_stats_head_stride": stats_stride_h if (thd and not stats_token_major) else 0,
    }


def _length_bindings(facts: "ga.SdpaGraphFacts") -> dict:
    """The per-side length operands of a ``SdpaBinding``: a ragged graph always carries them (its lengths ARE the mask), and
    so does a dense padded one; ``None`` on an unpadded dense graph.  NOT the ``(B+1,)`` prefix-sum form -- ``cu_seq_len_q/kv``
    exists only on the FORWARD attributes, so ``facts.has_cu_seq_len`` is always False here (the standalone adapters read
    either form, telling them apart at execute from ``numel() == B + 1``)."""
    return {"seq_len_kv": facts.seq_kv_t if facts.padded else None, "seq_len_q": facts.seq_q_t if facts.padded else None}


# The analyzer fact holding each origin port's IR tensor (``d128_thd_contract.ORIGIN_PORTS_MXFP8`` order).
_ORIGIN_PORT_FACTS = {
    "q": "q_t",
    "k": "k_t",
    "v": "v_t",
    "o": "o_t",
    "do": "do_t",
    "dq": "dq_t",
    "dk": "dk_t",
    "dv": "dv_t",
    "stats": "stats_t",
    "q_T": "q_T_t",
    "k_T": "k_T_t",
    "do_T": "dO_T_t",
    "do_f16": "dO_f16_t",
}


def _ragged_ports(facts, ports=None) -> dict:
    """Per port of ``ports`` (default the nine-row origin table): the IR tensor's bound ragged-offset tensor, its torch dtype and its
    multiplier."""
    import torch

    from .d128_thd_contract import ORIGIN_PORTS

    dtypes = {cudnn.data_type.INT32: torch.int32, cudnn.data_type.INT64: torch.int64}
    ragged = {}
    for port in ports or ORIGIN_PORTS:
        t = getattr(facts, _ORIGIN_PORT_FACTS[port], None)
        ro = getattr(t, "ragged_offset", None) if t is not None else None
        if ro is not None:
            if ro.get_data_type() not in dtypes:
                raise NotImplementedError(f"{port} ragged offset must be INT32 or INT64; got {ro.get_data_type()}")
            ragged[port] = (ro, dtypes[ro.get_data_type()], int(getattr(t, "ragged_offset_multiplier", 1) or 1))
    return ragged


def runtime_scale_refusal(spec: EngineSpec, facts: "ga.SdpaGraphFacts", requested: Any = None) -> Optional[str]:
    """Why the plan refuses a runtime attn_scale <= 0 (None = served): the row's constant-scale admission asked at -1.
    A body that takes a negative scale also takes zero at runtime (the constant zero_scale gate is about folding a
    compile-time 0 and does not apply)."""
    if not facts.dynamic_scale:
        return None
    return mismatch(spec.capabilities, replace(facts, dynamic_scale=False, scale=-1.0), requested)


def runtime_scale_refusal_args(spec: EngineSpec, facts: "ga.SdpaGraphFacts", requested: Any = None) -> dict:
    """PreparedBwdLaunch's refusal arguments: the reason, and the first other offered row that admits the graph and
    serves any sign ("<id> (<name>)")."""
    from cudnn.engines.manifest import offered_engine_id

    refusal = runtime_scale_refusal(spec, facts, requested)
    if refusal is None:
        return {"scale_refusal": None}
    for other in ENGINE_SPECS:
        if other.name == spec.name or mismatch(other.capabilities, facts) is not None or runtime_scale_refusal(other, facts) is not None:
            continue
        engine_id = offered_engine_id(other.name)
        if engine_id is not None:
            return {"scale_refusal": refusal, "any_sign_engine": f"{engine_id} ({other.name})"}
    return {"scale_refusal": refusal}


def lower_dsl_bwd(spec: EngineSpec, facts: "ga.SdpaGraphFacts", requested: Any = None, api_type: str = _SM120):
    """Lower the selected SDPA backward engine through its DSL adapter.

    Descriptor conversion, adapter lifecycle, variant-pack binding, and launch
    construction live here; the adapter owns compilation and the kernel
    execute chain. ``EngineSpec.lower`` binds the implementation through
    ``api_type`` (mirrors ``lower_dsl_prefill``); SM80-only operands (bias →
    dBias, plan-time bias facts) flow only to adapters declaring the matching
    constructor / execute keywords.
    """
    import inspect

    # Per-port geometry from facts.port_layouts, NOT the live IR tensors:
    # build_operation_graph rewrites the backward node's K/V ports to
    # transposed (B, H, D, S) views; the analyzer captured the geometry with
    # that rewrite undone.
    ports = {name: (tuple(dim), tuple(stride)) for name, dim, stride in facts.port_layouts}
    q_geom, k_geom, v_geom, o_geom = ports["q"], ports["k"], ports["v"], ports["o"]
    do_geom, dq_geom, dk_geom, dv_geom = ports["dO"], ports["dQ"], ports["dK"], ports["dV"]
    stats_geom = (tuple(facts.stats_t.get_dim()), tuple(facts.stats_t.get_stride()))

    import torch

    def _desc(geom, dtype, name: str) -> "Any":
        # facts carry cudnn.data_type; torch appears only here, where a real
        # torch tensor is being described.
        dtype = ga.to_torch_dtype(dtype) if dtype in ga._KNOWN_DTYPES else dtype
        from cudnn.api_base import TensorDesc

        dim, stride = geom
        return TensorDesc(
            dtype=dtype,
            shape=dim,
            stride=stride,
            stride_order=TensorDesc._compute_stride_order(dim, stride),
            device=torch.device("cuda", torch.cuda.current_device()),
            name=name,
        )

    # Per-side length operand. A ragged graph always carries them (its lengths
    # ARE the mask), and so does a dense padded one.
    #
    # NOT the (B+1,) prefix-sum form: `cu_seq_len_q/kv` exists only on the
    # FORWARD attributes (SDPA_attributes / SDPA_fp8_attributes, and the
    # standalone mask node) -- `SDPA_backward_attributes` has no such port and
    # `pygraph.sdpa_backward()` no such keyword, so `facts.has_cu_seq_len` is
    # always False here. The adapter reads either form (it tells them apart at
    # execute from numel() == B + 1), so when the backward node gains the port
    # this becomes a one-line pick and a `cu_seq_len=True` row -- with an accept
    # test, which cannot be written today. Verified 2026-09-03 against
    # python/pygraph/sdpa.cpp and graph_properties.h.
    lengths = _length_bindings(facts)
    seq_kv_t, seq_q_t = lengths["seq_len_kv"], lengths["seq_len_q"]
    # THD carries its lengths through the setup launch's metadata buffer, not
    # as a compiled-in padding mask, so the *_present specialization flags stay
    # off there (the adapter refuses them under THD) while the buffers still
    # flow to execute.  The THD plan-time facts (`_thd_ctor_facts`) are shared
    # with the quantized lowerings.
    thd_facts = _thd_ctor_facts(facts, stats_geom)
    thd = thd_facts["thd"]
    stats_token_major, stats_head_stride = thd_facts["thd_stats_token_major"], thd_facts["thd_stats_head_stride"]
    # Sink ports: geometry straight from the IR tensors (fp32 (1, H_q, 1, 1)).
    # Under ``dsink_pass`` the adapter never sees the sink ports; the pass reads them after the row's launch.
    from .dsink_pass import uses_pass

    sink_pass = uses_pass(spec.capabilities, facts)
    sink_geom = (tuple(facts.sink_t.get_dim()), tuple(facts.sink_t.get_stride())) if facts.has_sink and not sink_pass else None
    dsink_geom = (tuple(facts.dsink_t.get_dim()), tuple(facts.dsink_t.get_stride())) if facts.has_dsink and not sink_pass else None
    bias_geom = (tuple(facts.bias_t.get_dim()), tuple(facts.bias_t.get_stride())) if facts.has_bias else None
    dbias_geom = (tuple(facts.dbias_t.get_dim()), tuple(facts.dbias_t.get_stride())) if facts.has_dbias else None

    legal = legal_implementations(spec.capabilities, facts)
    selected = spec.capabilities.implementation if spec.capabilities.implementation in legal else legal[0] if legal else None
    from .sm120_wide_contract import is_wide

    wide = is_wide(facts.d_qk, facts.d_v)
    if selected == _sm120_half.TWO_SUBGROUP and wide:
        from .api_dsl_sm120_wide import SdpaBwdDslSm120Wide

        adapter_cls = SdpaBwdDslSm120Wide
    elif selected == _sm120_half.TWO_SUBGROUP:
        from .api_dsl_sm120_thd import SdpaBwdDslSm120Thd

        adapter_cls = SdpaBwdDslSm120Thd
    elif api_type in (_SM80, _SM89) and wide:
        from .api_dsl_sm80_wide import SdpaBwdDslSm80Wide

        adapter_cls = SdpaBwdDslSm80Wide
    elif api_type in _SM80_BODY_UP_TO_D256 and not wide:
        adapter_cls = _adapter(_SM80_BODY_UP_TO_D256[api_type])
    else:
        adapter_cls = _adapter(api_type)
    # Bound ragged offsets, read on device by rows that declare it.
    _ragged = _ragged_ports(facts) if thd and spec.capabilities.thd_ragged_offsets else {}
    # SM80-only plan-time facts, forwarded only to adapters declaring them.
    _extra_ctor = {
        # THD / ragged (base-ctor parameters, so every adapter declares them;
        # they stay off for the rows whose Capabilities decline THD).
        **thd_facts,
        "has_bias": facts.has_bias,
        "bias_is_fp32": (facts.bias_t.get_data_type() == cudnn.data_type.FLOAT) if facts.bias_t is not None else True,
        "bias_batch": int(facts.bias_t.get_dim()[0]) if facts.bias_t is not None else 1,
        "has_rope": False,  # RoPE-fused multi-node graphs never reach the analyzer
        "thd_ragged_offsets": {port: (dtype, mult) for port, (_, dtype, mult) in _ragged.items()},
        "runtime_scale": facts.dynamic_scale,
    }
    _extra_ctor = {k: v for k, v in _extra_ctor.items() if k in inspect.signature(adapter_cls.__init__).parameters}
    api = adapter_cls(
        sample_q=_desc(q_geom, facts.dtype, "q"),
        sample_k=_desc(k_geom, facts.dtype, "k"),
        sample_v=_desc(v_geom, facts.dtype, "v"),
        sample_o=_desc(o_geom, facts.dtype, "o"),
        sample_do=_desc(do_geom, facts.dtype, "dO"),
        sample_stats=_desc(stats_geom, torch.float32, "stats"),
        sample_dq=_desc(dq_geom, facts.dtype, "dQ"),
        sample_dk=_desc(dk_geom, facts.dtype, "dK"),
        sample_dv=_desc(dv_geom, facts.dtype, "dV"),
        sample_sink=_desc(sink_geom, facts.sink_t.get_data_type(), "sink") if sink_geom is not None else None,
        sample_dsink=_desc(dsink_geom, facts.dsink_t.get_data_type(), "dSink") if dsink_geom is not None else None,
        sample_bias=_desc(bias_geom, facts.bias_t.get_data_type(), "bias") if bias_geom is not None else None,
        sample_dbias=_desc(dbias_geom, facts.dbias_t.get_data_type(), "dBias") if dbias_geom is not None else None,
        is_causal=facts.causal or facts.right_band_widening,
        causal_bottom_right=facts.bottom_right,
        window_size_left=facts.window_left,
        window_size_right=(facts.right_bound if facts.right_band_widening else None),
        deterministic=facts.deterministic,
        scale_softmax=facts.scale,
        tile_m=requested.tile_m if requested is not None else None,
        tile_n=requested.tile_n if requested is not None else None,
        seq_kv_lens_present=seq_kv_t is not None and not thd,
        seq_q_lens_present=seq_q_t is not None and not thd,
        **_extra_ctor,
    )
    api.check_support()  # raises ValueError / NotImplementedError if unsupported
    api.compile()

    # Workspace requirement for the compiled geometry (the FROST executor
    # contract, see engine._check_workspace): the delta and dq_accum fp32
    # scratch is carved from the CALLER's workspace at execute, so its size is
    # fixed here and recorded on the executor as ``workspace_bytes``.
    total_workspace_bytes = api.scratch_workspace_bytes()

    binding = ga.SdpaBinding(
        q=facts.q_t,
        k=facts.k_t,
        v=facts.v_t,
        o=facts.o_t,
        stats=facts.stats_t,
        do=facts.do_t,
        dq=facts.dq_t,
        dk=facts.dk_t,
        dv=facts.dv_t,
        seq_len_kv=seq_kv_t,
        seq_len_q=seq_q_t,
        sink_token=facts.sink_t if facts.has_sink and not sink_pass else None,
        dsink=facts.dsink_t if facts.has_dsink and not sink_pass else None,
        bias=facts.bias_t if facts.has_bias else None,
        dbias=facts.dbias_t if facts.has_dbias else None,
        attn_scale=facts.scale_t,
        **{"ragged_" + port: ro for port, (ro, _, _) in _ragged.items()},
    )
    if sink_pass and getattr(api, "_prepared", None) is None:
        raise NotImplementedError(f"{spec.name}: the dSink pass runs after a prepared launch; this plan has none")

    # Every adapter that records a prepared spec is launched through it (SM120, SM100, SM80 native, SM107); the
    # torch closure below serves only an adapter without one (SM80's staged path executes through its own spec).
    if getattr(api, "_prepared", None) is not None:
        from types import SimpleNamespace
        from .prepared import PreparedBwdLaunch

        prepared = PreparedBwdLaunch(api._prepared, binding, runtime_scale=facts.dynamic_scale, **runtime_scale_refusal_args(spec, facts, requested))
        if sink_pass:
            from .dsink_pass import build_launch

            binding = replace(binding, sink_token=facts.sink_t, dsink=facts.dsink_t if facts.has_dsink else None)
            if facts.has_dsink:
                prepared, total_workspace_bytes = build_launch(
                    facts,
                    ports,
                    stats_geom,
                    _ragged_ports(facts, ("o", "do", "stats")) if thd else {},
                    prepared,
                    total_workspace_bytes,
                    int(api.q_desc.device.index or 0),
                )
        return SimpleNamespace(
            binding=binding,
            workspace_bytes=total_workspace_bytes,
            prepared=prepared,
            default_stream=lambda: _cuda_driver().CUstream(torch.cuda.current_stream(api.q_desc.device).cuda_stream),
        )

    def _canonical_view(buf, geom):
        """Reinterpret a variant-pack buffer through the port's geometry.

        cuDNN's execute contract treats variant-pack entries as raw storage
        laid out per the IR tensor descriptor — callers may hand in a torch
        tensor whose logical shape is anything with the right bytes. The DSL
        executor consumes torch views, so rebuild the port-shaped view here.
        No-op when the caller already passed a matching view.
        """
        dim, stride = geom
        if tuple(buf.shape) == dim and tuple(buf.stride()) == stride:
            return buf
        return buf.as_strided(dim, stride)

    def _thd_view(buf, geom, tokens):
        """The packed ``(1, H, T, D)`` view of a RAGGED port's buffer.

        A ragged graph declares the ENVELOPE ``(B, H, S_max, D)`` plus a device
        ragged offset, so the port geometry describes a rectangle the packed
        buffer does not contain — reinterpreting through it (what
        :func:`_canonical_view` would do) reads past the end. The packed view
        keeps the port's own head / token / element strides and replaces the
        batch+sequence pair with a single T-token axis, which is the
        orientation the adapter consumes (it permutes to ``[1, T, H, D]``).

        ``as_strided`` is the bounds check: it refuses a view that runs past the
        buffer's storage, so a declared total larger than the allocation fails
        here rather than inside a TMA descriptor.
        """
        (_, h, _, d), (_, hs, ts, es) = geom
        return buf.as_strided((1, h, tokens, d), (max(tokens, 1) * ts, hs, ts, es), buf.storage_offset())

    def _thd_stats_view(buf, tokens):
        """The caller's ragged Stats buffer in its declared packing.

        Token-major ``(T, H)`` (cuDNN's ragged-Stats recipe) or head-major
        ``(1, QH, head_stride)`` (what the FROST forward emits). Both are shaped
        here so the adapter's reshape is a no-op — the compiled artifact binds a
        COMPACT fake tensor, so the head stride has to arrive as the third
        EXTENT, not as a stride.
        """
        h = int(stats_geom[0][1])
        if stats_token_major:
            return buf.as_strided((tokens, h), (h, 1), buf.storage_offset())
        hs = stats_head_stride or tokens
        return buf.as_strided((1, h, hs), (h * hs, hs, 1), buf.storage_offset())

    def _execute(variant_pack, workspace=None, stream=None):
        resolved = ga.resolve_variant_pack(variant_pack, binding)
        # Ragged ports bind PACKED views at the adapter's own token extents; the
        # dense ones keep the port-shaped reinterpretation. Q/O/dO/dQ ride the
        # Q-side total, K/V/dK/dV the KV-side one.
        if thd:
            t_q, t_kv = api.thd_total_q, api.thd_total_kv
            _v = lambda ref, geom, tokens: _thd_view(resolved[id(ref)], geom, tokens)
            q_buf, o_buf, do_buf, dq_buf = (_v(r, g, t_q) for r, g in ((binding.q, q_geom), (binding.o, o_geom), (binding.do, do_geom), (binding.dq, dq_geom)))
            k_buf, v_buf, dk_buf, dv_buf = (_v(r, g, t_kv) for r, g in ((binding.k, k_geom), (binding.v, v_geom), (binding.dk, dk_geom), (binding.dv, dv_geom)))
            stats_buf = _thd_stats_view(resolved[id(binding.stats)], t_q)
        else:
            _v = lambda ref, geom: _canonical_view(resolved[id(ref)], geom)
            q_buf, k_buf, v_buf = _v(binding.q, q_geom), _v(binding.k, k_geom), _v(binding.v, v_geom)
            o_buf, do_buf = _v(binding.o, o_geom), _v(binding.do, do_geom)
            dq_buf, dk_buf, dv_buf = _v(binding.dq, dq_geom), _v(binding.dk, dk_geom), _v(binding.dv, dv_geom)
            stats_buf = _v(binding.stats, stats_geom)
        seq_kv_buf = resolved.get(id(binding.seq_len_kv)) if binding.seq_len_kv is not None else None
        seq_q_buf = resolved.get(id(binding.seq_len_q)) if binding.seq_len_q is not None else None
        sink_buf = _canonical_view(resolved[id(binding.sink_token)], sink_geom) if binding.sink_token is not None else None
        dsink_buf = _canonical_view(resolved[id(binding.dsink)], dsink_geom) if binding.dsink is not None else None
        bias_buf = _canonical_view(resolved[id(binding.bias)], bias_geom) if binding.bias is not None else None
        dbias_buf = _canonical_view(resolved[id(binding.dbias)], dbias_geom) if binding.dbias is not None else None
        api.execute(
            q_tensor=q_buf,
            k_tensor=k_buf,
            v_tensor=v_buf,
            o_tensor=o_buf,
            do_tensor=do_buf,
            stats_tensor=stats_buf,
            dq_tensor=dq_buf,
            dk_tensor=dk_buf,
            dv_tensor=dv_buf,
            seq_q_lens=seq_q_buf,
            seq_kv_lens=seq_kv_buf,
            sink_tensor=sink_buf,
            dsink_tensor=dsink_buf,
            bias_tensor=bias_buf,
            dbias_tensor=dbias_buf,
            scale_softmax=(ga.read_runtime_scale_buffer(resolved[id(binding.attn_scale)]) if facts.dynamic_scale else facts.scale),
            # Scratch comes from the CALLER's workspace (never allocated
            # here): the dispatch sized/validated it against workspace_bytes;
            # the adapter's carver re-validates so a direct call cannot
            # silently corrupt memory.
            workspace=workspace,
            # Stream from the execute-time context (raw CUstream int,
            # engine plan passes ctx.stream); None keeps the adapter's
            # torch-current-stream fallback.
            current_stream=_cuda_driver().CUstream(stream) if stream is not None else None,
            **({"thd_ragged_offsets": {port: resolved[id(ro)].reshape(-1) for port, (ro, _, _) in _ragged.items()}} if _ragged else {}),
        )
        return None

    # Executor contract (engine._FrostSdpaBwdPlan): a non-zero workspace_bytes
    # means the plan calls _execute(variant_pack, workspace) with the caller's
    # buffer; 0 means _execute(variant_pack) and the buffer is never touched.
    # ``binding`` lets the plan key this executor's operands out of the graph's
    # variant pack (the pack covers every IO tensor of the graph).
    _execute.workspace_bytes = total_workspace_bytes
    _execute.binding = binding
    return _execute


def _sm80_spec() -> EngineSpec:
    """SM80 (A100) backward row: lowers through the shared ``lower_dsl_bwd``
    onto ``SdpaBwdDslSm80`` (``bwd/api_dsl.py``), which owns kernel-flavor selection
    (head-dim envelopes up to (256, 256), incl. rectangular 192/128),
    native eight-aligned head-dim envelopes, declared data strides, per-shape
    kernel caching, and the dedicated plain-dense d=64 fast path. The whole
    chain is compiled at plan time. Knob domains are empty
    (no tunables wired).  cc 8.6 and cc 8.9 have their own rows (``_sm89_spec``),
    which fit the same body into a 99 KiB per-CTA budget.

    THD / ragged: served on the packed ``[1, T, H, D]`` path (BSHD ports each
    at its own token and head stride -- a K/V slice of an interleaved record
    and a head-interleaved record included --
    per-batch ``seq_len_q/kv`` turned into device ``cu_seqlens`` by a setup
    launch, Stats read in either packed packing, declared totals sizing
    the carved scratch -- hence ``thd_declared_totals``).  Deterministic dQ,
    sinks, GQA, the causal family and head-dim envelope padding all ride it;
    bias / dBias is dense-only (a path property, see mismatch()).  The
    setup launch also reads every port's bound ragged offsets into per-port
    token origins (``thd_ragged_offsets``), so padded THD with gaps between
    sequences (TE's ``cu_seqlens_padded``) is served; whole-token offsets are
    a supported-input precondition.
    """
    from cudnn.sdpa.native_sm80 import graph_mismatch

    return EngineSpec(
        name="sdpa_bwd_sm80",
        capabilities=Capabilities(
            zero_scale=True,
            sm_lo=80,
            sm_hi=80,
            d=frozenset({256, 576}),  # above 256 the wide body (api_dsl_sm80_wide), with its own bounds in the declaration check
            d_envelope=True,  # flavor envelopes; masked native loads
            d_pad_multiple=8,
            declaration_check=graph_mismatch,
            independent_head_dims=True,  # logical widths inside covering MMA flavors
            dtypes=frozenset({cudnn.data_type.HALF, cudnn.data_type.BFLOAT16}),
            gqa=True,
            causal=True,
            bottom_right=True,
            deterministic=True,  # ordered dQ KV-tile reduction
            dbias=True,
            dsink=True,
            dsink_pass="deterministic",  # the chain's own dSink adds per (batch, head) atomically
            bias=True,
            right_band_widening=True,
            seq_q_trim=False,
            swa=True,
            padded=True,
            sink=True,
            thd=True,
            # The packed scratch (fp32 dQ accumulator, per-query-head dK/dV
            # partials, do_dot) is sized from the declared token totals at
            # build time; B * S_max would be the fallback and is far larger
            # than any packed buffer.
            thd_declared_totals=True,
            thd_head_stride=True,
            thd_ragged_offsets=True,
            layouts=frozenset({"bshd", "dense_flex"}),
            # The kernels READ the declared stats strides natively (the
            # #712 analogue for the backward's loads), same as sm120 — no
            # gather staging.
            strided_stats=True,
            select_implementation=_sm80_half.select_implementation,
            delegated=frozenset({_sm80_half.D64, _sm80_half.TWO_SUBGROUP}),
        ),
        lower=partial(lower_dsl_bwd, api_type=_SM80),
    )


def _sm89_implementation(facts):
    """Preserve the shared adapter's D64/two-subgroup choice under Ada's own identities."""
    return "sdpa_bwd_sm89_f16_d64" if _sm80_half.select_implementation(facts) == _sm80_half.D64 else "sdpa_bwd_sm89"


def _sm89_spec(*, d64=False) -> EngineSpec:
    """Fixed owner, on cc 8.6 and cc 8.9, of one existing SM80 mma.sync body under the 99 KiB tile rule.

    The two-subgroup chain serves the original masks, head envelopes and packed
    features. Plain whole-tile MHA D64 keeps its dedicated body under a separate
    identity. The dedicated owner has its own measured placement entries.
    """
    name = "sdpa_bwd_sm89_f16_d64" if d64 else "sdpa_bwd_sm89"
    return EngineSpec(
        name=name,
        capabilities=replace(
            _sm80_spec().capabilities,
            sm_lo=89,
            sm_hi=89,
            implementation=name,
            select_implementation=_sm89_implementation,
            delegated=frozenset(),
            sm_extra=frozenset({86}),  # the same per-CTA budget as cc 8.9 (native_sm80.SM89_BACKWARD_PARTS)
        ),
        lower=partial(lower_dsl_bwd, api_type=_SM89),
        policy="sdpa_bwd_sm89",
    )


def _sm80_f16_d64_spec() -> EngineSpec:
    """The SM80 row's D64 body: plain dense MHA D64 graphs on whole tiles with packed Stats."""
    from .kernels.sm80.f16_d64.host import lower

    return explicit_engine(
        _sm80_spec(),
        _sm80_half.D64,
        partial(lower, lower_impl=partial(lower_dsl_bwd, api_type=_SM80)),
        thd=False,
        thd_declared_totals=False,
        thd_ragged_offsets=False,
        thd_head_stride=False,
    )


def _sm80_f16_two_subgroup_spec() -> EngineSpec:
    """The SM80 row's two-subgroup body: every graph the D64 body does not serve."""
    from .kernels.sm80.f16_two_subgroup.host import lower

    return explicit_engine(_sm80_spec(), _sm80_half.TWO_SUBGROUP, partial(lower, lower_impl=partial(lower_dsl_bwd, api_type=_SM80)))


def _d512_half_launch_mismatch(facts: "ga.SdpaGraphFacts", version) -> Optional[str]:
    return _sm100_d512_half.launch_error(facts.b)


def _sm100_dense_layout_mismatch(facts: "ga.SdpaGraphFacts", version) -> Optional[str]:
    """Use the standalone native TMA admission for each dense data port."""
    error = _d512_half_launch_mismatch(facts, version)
    if error or facts.thd:
        return error
    from types import SimpleNamespace
    from .prepared_sm100 import native_io_layout

    ports = {name.lower(): (tuple(dim), tuple(stride)) for name, dim, stride in facts.port_layouts}
    for name in ("q", "k", "v", "o", "do", "dq", "dk", "dv"):
        geometry = ports.get(name)
        # Synthetic capability probes may omit descriptors. Real graphs carry
        # every data port, and the analyzer already checks their dense cover.
        if geometry is not None and not native_io_layout(SimpleNamespace(shape=geometry[0], stride=geometry[1])):
            return f"{name} requires non-overlapping dense strides with D stride 1 and 16-byte outer pitches"
    return None


def _sm100_spec() -> EngineSpec:
    """SM100 (Blackwell) large-head-dim backward row.

    A three-stage chain rather than one fused kernel, because a fused d=512
    backward does not fit: dV [128 kv, 512] fp32 needs 512 TMEM columns and dK
    another 512, plus the S/dS accumulators -- against 512 per CTA.

        stage 1  do_dot = rowsum(dO * O)          (shared with the sm120 chain)
        stage 2  S and dS workspaces              sm100/d512_f16_role_split/kernel.py
        stage 3  dV = S^T.dO, dK = dS^T.Q, dQ = dS.K   bprop_matmul_blackwell.py

    ``d`` is an ENVELOPE: the kernel's tiles are fixed at 512 and a smaller head
    dim rides the TMA descriptors' real extent, whose overshoot is HW
    zero-filled, so the padded lanes contribute nothing. That costs the full
    512-wide MMA at any d, which is why the lower bound is 264 -- below that the
    d256 flavors are the right kernel. ``d_pad_multiple=8`` is TMA's 16-byte
    innermost-extent rule at 2 B/elem; the stage-3 epilogue store vector narrows
    from 32 B to 16 B when d is not also a multiple of 16.

    THD / ragged is served on the packed path: Q/K/V/O/dO and the gradients are
    PACKED ``[1, T, H, D]``, the S/dS workspace is ROW-BLOCKED (each sequence
    owns a TILE_M-aligned block, columns uniform at pad(S_kv_max)), and a setup
    launch writes the metadata, the per-sequence block offsets and the clipped
    output descriptors -- all device-side, no host cumsum. Both packed Stats
    layouts the forward can emit are read. Lengths arrive as per-batch
    ``seq_len_q/kv`` (the backward node has no ``cu_seq_len_*`` port). The causal
    family is served: stage 2 masks from the per-sequence metadata lengths (the
    bottom-right diagonal included, as ``S_kv[b] - S_q[b]``), and stage 3 is
    rendered UNTRIMMED because its K-trim is in absolute workspace rows -- the
    adapter zero-fills the blocked workspace instead. GQA / MQA is served too,
    by per-Q-head dK/dV partials over the PACKED kv axis plus the shared group
    fold -- so the packed path now matches the dense one feature for feature,
    and both THD conjunction flags are gone. What remains is a property of the
    path, not a feature it declines: it requires
    ``max_total_seq_len_q/kv`` (``scratch_workspace_bytes()`` is a build-time
    function and the blocked row count comes from the packed totals) and
    BSHD-physical io (there is no staging leg).

    A deterministic request is served as is: every launch of the chain owns
    its outputs (the S / dS workspace tiles, the stage-3 GEMM tiles, the GQA
    fold) and reduces in a fixed order, so repeated executions are bitwise
    equal. Everything else is declined for now and each rejection is asserted
    by a test: DENSE padding masks (the kernel compiles a scalar length; THD
    threads the per-sequence machinery, so this is a small follow-up on top of
    it), bias/dbias/sink/dsink, and decode.
    """
    return EngineSpec(
        name="sdpa_bwd_sm100",
        capabilities=Capabilities(
            zero_scale=True,
            sm_lo=100,
            sm_hi=103,
            sm_extra=frozenset({_THOR}),
            d=frozenset({512}),
            d_envelope=True,
            d_pad_multiple=8,
            d_envelope_floor=256,  # <= 256 belongs to the d256 flavors
            deterministic=True,  # the chain has no atomics: workspace tiles, GEMM tiles and the GQA fold each have one owner
            dtypes=frozenset({cudnn.data_type.HALF, cudnn.data_type.BFLOAT16}),
            causal=True,
            bottom_right=True,
            swa=True,
            right_band_widening=True,
            gqa=True,  # per-Q-head dK/dV partials + the shared dkv_reduce group fold
            thd=True,
            thd_declared_totals=True,  # the blocked workspace is sized at build time
            # Every port's bound ragged offsets become its own token origins (sequence-local maps in stage 2 and
            # stage 3, origin-aware delta and GQA fold), so padded THD with gaps between sequences is served.
            thd_ragged_offsets=True,
            # Independent native B/H/S nesting and aligned padding; no layout copies.
            declaration_check=_sm100_dense_layout_mismatch,
            layouts=frozenset({"bshd", "dense_flex"}),
            select_implementation=_sm100_d512_half.select_implementation,
            delegated=frozenset({_sm100_d512_half.ROLE_SPLIT, _sm100_d512_half.TWO_BY_TWO}),
        ),
        lower=partial(lower_dsl_bwd, api_type=_SM100),
    )


def _sm100_d512_role_split_spec() -> EngineSpec:
    # The runtime attn_scale: the backend has no plan for these graphs on cc 10.0 / 10.3.
    return explicit_engine(_sm100_spec(), _sm100_d512_half.ROLE_SPLIT, partial(lower_dsl_bwd, api_type=_SM100_D512_ROLE_SPLIT))


def _sm100_d512_two_by_two_spec() -> EngineSpec:
    return explicit_engine(_sm100_spec(), _sm100_d512_half.TWO_BY_TWO, partial(lower_dsl_bwd, api_type=_SM100_D512_TWO_BY_TWO))


def engine_name(arch: str = "sm120", fp8: bool = False, mxfp8: bool = False) -> str:
    """The legacy architecture/precision row name, retained for compatibility.

    A row may delegate its graph domain to explicit implementation engines.
    Use the recommended public records to select an executable owner."""

    suffix = "_mxfp8" if mxfp8 else "_fp8" if fp8 else ""
    return f"sdpa_bwd_{arch}" + suffix


# Preference order: the ranked plan list offers these in this order (see
# cudnn/sdpa/bwd/engine.py, which wraps each spec as a BaseEngine).
def lower_dsl_bwd_mxfp8(spec: EngineSpec, facts: "ga.SdpaGraphFacts", requested: Any = None, api_type: str = _SM100_MXFP8):
    """Lower the SM100 MXFP8 backward engine through ``SdpaBwdDslSm100Mxfp8``.

    A sibling of :func:`lower_dsl_bwd` rather than a branch inside it: the
    MXFP8 node binds eleven more operands (the transposed-quantization
    payloads, the half-precision dO, seven block-scale tensors), and threading
    those through the half-precision adapters' keyword filter would have every
    one of them declare slots it never reads.
    """
    import torch

    from cudnn.api_base import TensorDesc

    ports = {name: (tuple(dim), tuple(stride)) for name, dim, stride in facts.port_layouts}

    def _desc(t, dtype_hint, name: str):
        """Descriptor from an IR tensor (dims/strides straight from it; a
        reordered SF tensor is an opaque byte layout and only its byte count is
        ever consulted)."""
        dim, stride = tuple(t.get_dim()), tuple(t.get_stride())
        dtype = ga.to_torch_dtype(dtype_hint) if dtype_hint in ga._KNOWN_DTYPES else dtype_hint
        return TensorDesc(
            dtype=dtype,
            shape=dim,
            stride=stride,
            stride_order=TensorDesc._compute_stride_order(dim, stride),
            device=torch.device("cuda", torch.cuda.current_device()),
            name=name,
        )

    def _port_desc(name: str, dtype_hint, ir_t):
        dim, stride = ports[name]
        dtype = ga.to_torch_dtype(dtype_hint) if dtype_hint in ga._KNOWN_DTYPES else dtype_hint
        return TensorDesc(
            dtype=dtype,
            shape=dim,
            stride=stride,
            stride_order=TensorDesc._compute_stride_order(dim, stride),
            device=torch.device("cuda", torch.cuda.current_device()),
            name=name,
        )

    amaxes = dict(amax_dQ=facts.amax_dq_t, amax_dK=facts.amax_dk_t, amax_dV=facts.amax_dv_t)
    fp8, half = facts.dtype, facts.dtype_o
    stats_geom = (tuple(facts.stats_t.get_dim()), tuple(facts.stats_t.get_stride()))
    from .d128_thd_contract import ORIGIN_PORTS_MXFP8

    ragged = _ragged_ports(facts, ORIGIN_PORTS_MXFP8) if facts.thd and spec.capabilities.thd_ragged_offsets else {}
    api = _mxfp8_adapter(api_type)(
        sample_q=_port_desc("q", fp8, facts.q_t),
        sample_k=_port_desc("k", fp8, facts.k_t),
        sample_v=_port_desc("v", fp8, facts.v_t),
        sample_o=_port_desc("o", half, facts.o_t),
        sample_do=_port_desc("dO", fp8, facts.do_t),
        sample_stats=_desc(facts.stats_t, torch.float32, "stats"),
        sample_dq=_port_desc("dQ", half, facts.dq_t),
        sample_dk=_port_desc("dK", half, facts.dk_t),
        sample_dv=_port_desc("dV", half, facts.dv_t),
        sample_q_T=_port_desc("q_T", fp8, facts.q_T_t),
        sample_k_T=_port_desc("k_T", fp8, facts.k_T_t),
        sample_do_T=_port_desc("dO_T", fp8, facts.dO_T_t),
        sample_do_f16=_port_desc("dO_f16", half, facts.dO_f16_t),
        # E8M0 has no torch dtype on the lowering boundary; the descs carry the
        # byte view the adapter consumes.
        sample_sf_q=_desc(facts.sf_q_t, torch.int8, "sf_q"),
        sample_sf_q_T=_desc(facts.sf_q_T_t, torch.int8, "sf_q_T"),
        sample_sf_k=_desc(facts.sf_k_t, torch.int8, "sf_k"),
        sample_sf_k_T=_desc(facts.sf_k_T_t, torch.int8, "sf_k_T"),
        sample_sf_v=_desc(facts.sf_v_t, torch.int8, "sf_v"),
        sample_sf_do=_desc(facts.sf_dO_t, torch.int8, "sf_do"),
        sample_sf_do_T=_desc(facts.sf_dO_T_t, torch.int8, "sf_do_T"),
        is_causal=facts.causal or facts.right_band_widening,
        causal_bottom_right=facts.bottom_right,
        window_size_left=facts.window_left,
        window_size_right=(facts.right_bound if facts.right_band_widening else None),
        deterministic=facts.deterministic,
        scale_softmax=facts.scale,
        tile_m=requested.tile_m if requested is not None else None,
        tile_n=requested.tile_n if requested is not None else None,
        # Derived like the f16 lowering's (a padded graph carries both length tensors; THD routes its lengths through the
        # setup metadata, not the compiled-in padding mask).  Unreachable while the row's `Capabilities.padded` is False --
        # eligibility declines a padded graph before lowering -- and the adapter's typed decline backstops the arm no body
        # threads (per-batch Q lengths).
        seq_kv_lens_present=(facts.seq_kv_t is not None) and facts.padded and not facts.thd,
        seq_q_lens_present=(facts.seq_q_t is not None) and facts.padded and not facts.thd,
        # The THD plan-time facts, shared with the half lowering (one derivation, one constructor contract; the SM100 MXFP8 row
        # declines THD at eligibility, the SM107 one serves it).
        **_thd_ctor_facts(facts, stats_geom),
        **({"amax_requested": tuple(name for name, tensor in amaxes.items() if tensor is not None)} if spec.capabilities.amax_dgrad else {}),
        **({"runtime_scale": facts.dynamic_scale} if api_type == _SM100_D128_MXFP8 else {}),
        **({"thd_ragged_offsets": {port: (dtype, mult) for port, (_, dtype, mult) in ragged.items()}} if ragged else {}),
    )
    api.check_support()  # raises ValueError / NotImplementedError if unsupported
    api.compile()
    total_workspace_bytes = api.scratch_workspace_bytes()

    binding = ga.SdpaBinding(
        q=facts.q_t,
        k=facts.k_t,
        v=facts.v_t,
        o=facts.o_t,
        stats=facts.stats_t,
        do=facts.do_t,
        dq=facts.dq_t,
        dk=facts.dk_t,
        dv=facts.dv_t,
        # The per-side lengths of a ragged (or padded) graph: the THD spec binds them at its slots 9 / 10.
        **_length_bindings(facts),
        q_T=facts.q_T_t,
        k_T=facts.k_T_t,
        dO_T=facts.dO_T_t,
        dO_f16=facts.dO_f16_t,
        sf_q=facts.sf_q_t,
        sf_k=facts.sf_k_t,
        sf_v=facts.sf_v_t,
        sf_q_T=facts.sf_q_T_t,
        sf_k_T=facts.sf_k_T_t,
        sf_dO=facts.sf_dO_t,
        sf_dO_T=facts.sf_dO_T_t,
        **amaxes,
        attn_scale=facts.scale_t,
        **{"ragged_" + port: ro for port, (ro, _, _) in ragged.items()},
    )

    from types import SimpleNamespace
    from .prepared import PreparedBwdLaunch

    return SimpleNamespace(
        binding=binding,
        workspace_bytes=total_workspace_bytes,
        prepared=PreparedBwdLaunch(api._prepared, binding, runtime_scale=facts.dynamic_scale, **runtime_scale_refusal_args(spec, facts, requested)),
        default_stream=lambda: _cuda_driver().CUstream(torch.cuda.current_stream(api.q_desc.device).cuda_stream),
    )


def _sm100_d128_mxfp8_declaration_mismatch(facts: "ga.SdpaGraphFacts", version) -> Optional[str]:
    from cudnn.sdpa.bwd.kernels.sm100.d128_mxfp8.geometry import CUTEDSL_FLOOR, MAX_ROWS, MAX_SCALE, MIN_SCALE, padded_rows

    if cutedsl_too_old(version, floor=CUTEDSL_FLOOR):
        want = ".".join(str(v) for v in CUTEDSL_FLOOR)
        return f"the sm100 d128 MXFP8 backward requires nvidia-cutlass-dsl >= {want}; found {version[1]}"
    if (facts.d_qk, facts.d_v) != (128, 128):
        return f"the sm100 d128 MXFP8 backward serves (D_QK, D_V) = (128, 128); graph has ({facts.d_qk}, {facts.d_v})"
    if facts.s_q != facts.s_kv:
        return f"the sm100 d128 MXFP8 backward serves S_q == S_kv only; graph has S_q={facts.s_q}, S_kv={facts.s_kv}"
    if facts.scale is None and not facts.dynamic_scale:
        return "the sm100 d128 MXFP8 backward needs a plan-time attn_scale; the graph's scale is not modeled"
    # A runtime scale is range-checked at every launch (the adapter's ValueError names attn_scale).
    if facts.scale is not None and not (math.isfinite(facts.scale) and MIN_SCALE <= facts.scale <= MAX_SCALE):
        return f"the sm100 d128 MXFP8 backward serves an attn_scale in [2^-64, 2^12]; graph has {facts.scale!r}"
    if padded_rows(facts.b, facts.h_q, facts.s_q) > MAX_ROWS:
        return "the sm100 d128 MXFP8 backward indexes rows in int32: B * H_q * S (S rounded up to 256) must stay below 2^31"
    for name, dim, stride in facts.port_layouts:
        if name in ("q", "k", "v", "o", "dO", "dQ", "dK", "dV", "q_T", "k_T", "dO_T", "dO_f16"):
            b, h, s, d = (int(x) for x in dim)
            if tuple(int(x) for x in stride) != (h * s * d, s * d, d, 1):
                return f"the sm100 d128 MXFP8 backward needs {name} BHSD-compact (stride (H*S*D, S*D, D, 1)); got stride {tuple(stride)}"
    return None


def _sm100_d128_mxfp8_spec() -> EngineSpec:
    """Opt-in SM100 / SM103 D128 MXFP8 backward for compact BHSD self-attention.

    Dense and causal graphs share the three-kernel chain. Deterministic mode
    chooses the dK/dV walk split per batch element to preserve batch invariance.
    """
    from .kernels.sm100.d128_mxfp8 import contract
    from .kernels.sm100.d128_mxfp8.host import lower

    return EngineSpec(
        name=contract.NAME,
        capabilities=Capabilities(
            implementation=contract.NAME,
            sm_lo=100,
            sm_hi=103,  # measured on cc 10.0 (B200) and cc 10.3 (B300)
            d=frozenset({128}),
            dtypes=frozenset({cudnn.data_type.FP8_E4M3}),
            out_dtypes=frozenset({cudnn.data_type.BFLOAT16}),
            is_mxfp8=True,
            amax_dgrad=True,
            gqa=True,
            causal=True,
            bottom_right=True,  # S_q == S_kv only (declaration check): the bottom-right diagonal is the top-left one
            deterministic=True,
            decode=False,
            layouts=frozenset({"dense_flex"}),
            declaration_check=_sm100_d128_mxfp8_declaration_mismatch,
            band=band.BandSupport.from_legacy_flags(causal=True, bottom_right=True),
        ),
        lower=partial(lower, lower_impl=partial(lower_dsl_bwd_mxfp8, api_type=_SM100_D128_MXFP8)),
    )


_SM100_MXFP8_HEAD_PAIRS = ((64, 64), (128, 128), (192, 128), (256, 256))


def _sm100_mxfp8_declaration_mismatch(facts: "ga.SdpaGraphFacts", version) -> Optional[str]:
    if (facts.d_qk, facts.d_v) not in _SM100_MXFP8_HEAD_PAIRS:
        return f"the mxfp8 row serves (D_QK, D_V) in {_SM100_MXFP8_HEAD_PAIRS}; graph has ({facts.d_qk}, {facts.d_v})"
    if tuple(facts.device_cc) == (10, 7) and (facts.d_qk, facts.d_v) not in _sm100_q.MXFP8_PAIR_HEADS:
        return "on cc 10.7 the mxfp8 row serves the kernel pair heads; sdpa_bwd_sm107_mxfp8 serves D256"
    if facts.window_left is not None and facts.d_qk == 256:
        return "the mxfp8 row serves a sliding window on the kernel pair route (D_QK 64, 128, 192) only"
    # A window without the causal mask is the row's band claim (``window_right``), not a declaration check.
    if facts.window_left is not None and facts.s_q > facts.s_kv + facts.window_left:
        return "the mxfp8 row serves a sliding window while every query row keeps a key (S_q <= S_kv + left offset)"
    if facts.d_qk != 256 and facts.scale is not None and not (math.isfinite(facts.scale) and facts.scale > 0):
        return "the mxfp8 kernel pair (D_QK 64, 128, 192) requires a finite positive attn_scale"
    return _d256_mxfp8_scale_mismatch(facts)


def _d256_mxfp8_scale_mismatch(facts: "ga.SdpaGraphFacts") -> Optional[str]:
    """The D256 MXFP8 kernels fold attn_scale * log2(e) into an FP32 exponent multiplier (a runtime scale is checked at execute)."""
    if facts.d_qk == 256 and facts.scale is not None and not ga.attn_scale_in_range(facts.scale):
        return "the D256 mxfp8 backward requires attn_scale and attn_scale * log2(e) finite in FP32"
    return None


def _sm100_mxfp8_spec() -> EngineSpec:
    """SM100 (Blackwell) d=256 block-scale MXFP8 backward row.

    Two kernels (dQ; fused dK/dV) ported from the ``fmha_mxfp8_large_head_dim``
    repo, preceded by a
    scale-factor repack into the kernels' 2-CTA slot layout (see
    ``api_dsl_mxfp8_sm100`` for the Rule-2 exception this is) at d=256; the
    block-scale mode of the SM100 dK/dV + dQ kernel pair at (64, 64), (128, 128)
    and (192, 128), with a left sliding window under the causal mask. Exact
    (D_QK, D_V) pairs only -- the SF plumbing has no envelope story, as on the
    forward MXFP8 row.

    Served: E4M3 payloads with fp16/bf16 half side, BSHD-physical layout, MHA /
    GQA / MQA, any fixed S_q / S_kv (tails are masked), dense and top-left
    causal, and ``deterministic`` (both kernels own their output tiles; nothing
    accumulates through atomics). dS is always quantized with an in-kernel
    per-block (online) E8M0 scale -- the upstream "fixed scale 1" mode is not
    exposed. Declined: E5M2, bottom-right / band-widened masks, a window at
    d=256 or without the causal mask, padding, THD, bias / dBias, sink / dSink,
    amax_dQ/dK/dV outputs, non-BSHD strides (the kernels derive their head/batch
    strides; no staging copies).
    """
    return EngineSpec(
        name="sdpa_bwd_sm100_mxfp8",
        capabilities=Capabilities(
            sm_lo=100,
            sm_hi=107,  # cc 10.7: the kernel pair heads only (_sm100_mxfp8_declaration_mismatch)
            d=frozenset({64, 128, 192, 256}),
            dqk_ge_dv=True,
            d_envelope=False,
            dtypes=frozenset({cudnn.data_type.FP8_E4M3}),
            out_dtypes=frozenset({cudnn.data_type.HALF, cudnn.data_type.BFLOAT16}),
            is_mxfp8=True,
            causal=True,
            swa=True,
            gqa=True,
            deterministic=True,
            layouts=frozenset({"bshd"}),
            tile_ms=frozenset({128}),
            tile_ns=frozenset({128}),
            declaration_check=_sm100_mxfp8_declaration_mismatch,
            select_implementation=_sm100_q.select_mxfp8,
            delegated=frozenset({_sm100_q.MXFP8_PAIR, _sm100_q.D256_MXFP8}),
            # causal + swa, with the window served under the causal diagonal only
            band=band.BandSupport(
                right=frozenset({band.RIGHT_UNBOUNDED, band.RIGHT_CAUSAL}),
                left=frozenset({band.LEFT_NONE, band.LEFT_WINDOW}),
                window_right=frozenset({band.RIGHT_CAUSAL}),
            ),
        ),
        lower=partial(lower_dsl_bwd_mxfp8, api_type=_SM100_MXFP8),
    )


def _sm100_mxfp8_pair_spec() -> EngineSpec:
    """The MXFP8 row's pair heads on the FP8 dK/dV + dQ pair in block-scale mode."""
    from .kernels.sm100.fp8_pair.host import lower

    lower_impl = partial(lower_dsl_bwd_mxfp8, api_type=_SM100_MXFP8)
    return explicit_engine(_sm100_mxfp8_spec(), _sm100_q.MXFP8_PAIR, partial(lower, lower_impl=lower_impl), d=frozenset({64, 128, 192}))


def _sm100_d256_mxfp8_spec() -> EngineSpec:
    """The MXFP8 row's D256 dK/dV + dQ chain."""
    from .kernels.sm100.d256_mxfp8.host import lower

    lower_impl = partial(lower_dsl_bwd_mxfp8, api_type=_SM100_MXFP8)
    return explicit_engine(
        _sm100_mxfp8_spec(),
        _sm100_q.D256_MXFP8,
        partial(lower, lower_impl=lower_impl),
        d=frozenset({256}),
    )


def _sm107_spec() -> EngineSpec:
    """SM107 (Rubin) d=256 bf16 / fp16 backward row (``api_dsl_sm107.SdpaBwdDslSm107``).

    A TWO-kernel chain: the main kernel computes dV in TMEM (stored per Q head)
    and writes dS to a kv-major ``[B, H, S_kv, S_q]`` GMEM workspace; dK = dS.Q and
    dQ = dS^T.K are the ``bprop_matmul_blackwell`` GEMMs over it; GQA folds the
    per-Q-head partials with the shared ``dkv_reduce`` (fixed order).  Rubin's
    327 KiB SMEM carveout and 576 TMEM columns are what let the d=256 backward
    keep dV resident -- the SM100 d=512 three-stage split is a different shape.

    Exact ``d_qk == d_v == 256`` (the bodies hardcode the tile).  Any S_q / S_kv
    (a non-multiple of the 128-row q tile / 256-row kv block is padded and the
    tail masked).  Dense, top-left and bottom-right causal, sliding window (left),
    MHA / GQA / MQA, BSHD-physical io, contiguous fp32 Stats.

    THD / ragged is served on the packed path (bf16 / fp16 only): Q/K/V/O/dO and
    the gradients are PACKED ``[1, T, H, D]`` (packed BSHD rows; a padded token
    stride is served as declared), the per-sequence ``seq_len_q/kv`` arrive as
    ``(B,)`` tensors (the backward node has no ``cu_seq_len_*`` port) and a setup
    launch builds the metadata on device -- no host cumsum.  Each port's bound ragged
    offsets are its sequences' physical origins (padded THD is served; the lengths still
    come from ``seq_len_q/kv``).  The dS workspace is
    BLOCKED over packed KV tokens (each sequence owns a 256-row-aligned block, the
    kernel's kv block, so no store needs a skip predicate; q columns uniform at the
    padded q envelope), the kernel reads the packed operands through descriptors
    clamped to the live packed totals (a NaN capacity tail is TMA-OOB zero), masks
    each sequence's kv tail and q pad columns (its own lengths, the bottom-right
    diagonal ``S_kv[b] - S_q[b]`` included) and stores dV through per-sequence
    clipped descriptors; stage 3 renders the dense path's two-sided K-trim PER SEQUENCE
    (``thd_rows_kv`` + ``thd_causal_bottom_right``: every bound from the sequence's own
    lengths and diagonal, a tile whose band is empty stored as exact zeros), so the
    blocked workspace is never zero-filled.  Both packed Stats layouts the forward emits
    are read.  GQA / MQA via per-Q-head dK/dV partials over the packed kv axis plus the
    shared fold, bounded on device at the live kv total (dQ once per head chunk:
    ``b_head_group`` = the group).  Degenerate sequences are exact: an empty-KV
    sequence gets no unit and zero dQ, an empty-Q sequence zero dK / dV.  Required:
    ``max_total_seq_len_q/kv`` (``scratch_workspace_bytes()`` is a build-time function;
    the blocked row count comes from the packed totals).

    Declined for now, each asserted by a test: graph padding masks -- a graph
    padding mask carries ``seq_len_q`` AND ``seq_len_kv`` by construction (the
    frontend requires both) and the body threads no per-batch Q length on the DENSE
    path, so the graph form is declined rather than served while ignoring the q
    lengths; the body DOES read per-batch kv lengths, which the adapter serves on its
    standalone surface (``seq_kv_lens_present=True`` + ``execute(seq_kv_lens=)``,
    ``api_dsl_sm107`` module doc; the quantized rows serve the same surface) --
    bias / dBias, right-band widening, decode shapes,
    ``dense_flex`` layouts, and ``deterministic`` THD graphs.  Sink / dSink ride the shared dSink pass (``dsink_pass``).
    Dense graphs are ``deterministic``:
    the chain has no atomics, and replay, batch-reorder and neighbor-isolation tests cover both
    bodies.  The bf16 d256 graph has a native backend competitor (engine 17, which forces its own
    deterministic flag): pin the engine when validating or measuring this row.

    A prepared launch: ``compile()`` builds one pointer-host artifact for the whole
    chain (``bwd/prepared_sm107.py``, ``kernels/sm107/prepared_host.py``) and the graph
    plan binds its variant pack straight into it.
    """
    return EngineSpec(
        name="sdpa_bwd_sm107",
        capabilities=Capabilities(
            declaration_check=_sm107_half_mismatch,
            select_implementation=_sm107_d256_half.select_implementation,
            delegated=frozenset({_sm107_d256_half.NATIVE, _sm107_d256_half.TWO_BY_TWO}),
            zero_scale=True,
            sm_lo=_RUBIN[0],
            sm_hi=_RUBIN[1],
            d=frozenset({256}),
            d_envelope=False,
            dtypes=frozenset({cudnn.data_type.HALF, cudnn.data_type.BFLOAT16}),
            gqa=True,
            causal=True,
            bottom_right=True,
            swa=True,
            # THD / ragged on the packed path (bf16 / fp16): packed [1, T, H, D] operands through packed-total-clamped runtime
            # descriptors, a kv-BLOCKED dS workspace (every sequence's block padded to the kernel's 256-row kv block), per-sequence
            # lengths and the device claim counter from a setup launch's metadata, stage 3 trimmed PER SEQUENCE over the blocked
            # rows (no workspace zero-fill) with per-sequence clipped output descriptors, GQA via per-Q-head partials over the
            # packed kv axis and one dQ launch per head chunk.  Requires the declared totals (the blocked workspace is sized at
            # build time) and packed BSHD rows; the fp8 and MXFP8 rows carry the same leg (the MXFP8 row over packed
            # per-sequence-tile-padded scale factors).  Every port reads its bound ragged offsets (padded THD): the body
            # addresses each sequence through per-port maps at its own origin.
            thd=True,
            thd_declared_totals=True,
            thd_ragged_offsets=True,
            decode=False,  # prefill bodies: a 128-row q tile per iteration
            layouts=frozenset({"bshd"}),
            deterministic=True,  # dense only: _sm107_half_mismatch declines a deterministic THD graph
            sink=True,
            dsink=True,
            dsink_pass="always",
        ),
        lower=partial(lower_dsl_bwd, api_type=_SM107),
    )


def _sm107_d256_native_spec() -> EngineSpec:
    return explicit_engine(
        _sm107_spec(),
        _sm107_d256_half.NATIVE,
        partial(lower_dsl_bwd, api_type=_SM107_D256_NATIVE),
        declaration_check=_sm107_native_half_mismatch,
    )


def _sm107_d256_two_by_two_spec() -> EngineSpec:
    return explicit_engine(
        _sm107_spec(),
        _sm107_d256_half.TWO_BY_TWO,
        partial(lower_dsl_bwd, api_type=_SM107_D256_2X2),
        thd=False,
        thd_declared_totals=False,
        thd_ragged_offsets=False,
    )


def lower_dsl_bwd_fp8(spec: EngineSpec, facts: "ga.SdpaGraphFacts", requested: Any = None, api_type: str = _SM107_FP8):
    """Lower the per-tensor FP8 backward row (``sdpa_fp8_backward``) through its adapter.

    A sibling of :func:`lower_dsl_bwd` like :func:`lower_dsl_bwd_mxfp8`: the FP8
    node binds twelve scalar descales / scales and up to four amax outputs on
    top of the half node's operands, and its gradient dtype (``facts.dtype_o``)
    is independent of the FP8 payloads.
    """
    import torch

    from cudnn.api_base import TensorDesc

    ports = {name: (tuple(dim), tuple(stride)) for name, dim, stride in facts.port_layouts}

    def _desc(geom, dtype_hint, name: str):
        dim, stride = geom
        dtype = ga.to_torch_dtype(dtype_hint) if dtype_hint in ga._KNOWN_DTYPES else dtype_hint
        return TensorDesc(
            dtype=dtype,
            shape=dim,
            stride=stride,
            stride_order=TensorDesc._compute_stride_order(dim, stride),
            device=torch.device("cuda", torch.cuda.current_device()),
            name=name,
        )

    fp8, grad = facts.dtype, facts.dtype_o
    stats_geom = (tuple(facts.stats_t.get_dim()), tuple(facts.stats_t.get_stride()))
    amaxes = dict(amax_dQ=facts.amax_dq_t, amax_dK=facts.amax_dk_t, amax_dV=facts.amax_dv_t, amax_dP=facts.amax_dp_t)
    ragged = _ragged_ports(facts) if facts.thd and spec.capabilities.thd_ragged_offsets else {}
    api = _fp8_adapter(api_type)(
        sample_q=_desc(ports["q"], fp8, "q"),
        sample_k=_desc(ports["k"], fp8, "k"),
        sample_v=_desc(ports["v"], fp8, "v"),
        sample_o=_desc(ports["o"], fp8, "o"),
        sample_do=_desc(ports["dO"], cudnn.data_type.FP8_E5M2 if facts.fp8_hybrid else fp8, "dO"),
        sample_stats=_desc(stats_geom, torch.float32, "stats"),
        sample_dq=_desc(ports["dQ"], grad, "dQ"),
        sample_dk=_desc(ports["dK"], grad, "dK"),
        sample_dv=_desc(ports["dV"], grad, "dV"),
        is_causal=facts.causal or facts.right_band_widening,
        causal_bottom_right=facts.bottom_right,
        window_size_left=facts.window_left,
        window_size_right=(facts.right_bound if facts.right_band_widening else None),
        deterministic=facts.deterministic,
        scale_softmax=facts.scale,
        tile_m=requested.tile_m if requested is not None else None,
        tile_n=requested.tile_n if requested is not None else None,
        # An explicit body engine fixes its body; the row and its siblings derive it from the declaration.
        **({"implementation": spec.capabilities.implementation} if api_type == _SM100_D128_FP8 and spec.capabilities.implementation else {}),
        # Derived like the f16 lowering's (a padded graph carries both length tensors; THD routes its lengths through the
        # setup metadata, not the compiled-in padding mask).  Unreachable while the row's `Capabilities.padded` is False --
        # eligibility declines a padded graph before lowering -- and the adapter's typed decline backstops the arm no body
        # threads (per-batch Q lengths).
        seq_kv_lens_present=(facts.seq_kv_t is not None) and facts.padded and not facts.thd,
        seq_q_lens_present=(facts.seq_q_t is not None) and facts.padded and not facts.thd,
        # A plan fact: which amax pointers the prepared artifact binds (None-specialized otherwise).
        amax_requested=tuple(name for name, t in amaxes.items() if t is not None),
        # The THD plan-time facts, shared with the half lowering: a ragged fp8 graph (both totals declared on the node) reaches
        # check_support as a THD plan and lowers onto the packed fp8 chain (`prepared_sm107.compile_plan_fp8_thd`).
        **_thd_ctor_facts(facts, stats_geom),
        **({"thd_ragged_offsets": {port: (dtype, mult) for port, (_, dtype, mult) in ragged.items()}} if ragged else {}),
        **({"pair_split": requested.split_k} if requested is not None and requested.split_k is not None else {}),
        **({"batch_invariant": True} if api_type in (_SM100_D128, _SM100_D128_FP8) and facts.batch_invariant else {}),
    )
    api.check_support()  # raises ValueError / NotImplementedError if unsupported
    api.compile()
    total_workspace_bytes = api.scratch_workspace_bytes()

    # The scalar set of sdpa_fp8_backward, by the binding's field name; the
    # analyzer's shared-with-forward slots (descale_q/k/v/s, scale_s) and its
    # backward-only ones.  amax outputs bind only when the graph made them real.
    scalars = dict(
        descale_q=facts.descale_q_t,
        descale_k=facts.descale_k_t,
        descale_v=facts.descale_v_t,
        descale_s=facts.descale_s_t,
        scale_s=facts.scale_s_t,
        descale_o=facts.descale_o_t,
        descale_dO=facts.descale_do_t,
        descale_dP=facts.descale_dp_t,
        scale_dQ=facts.scale_dq_t,
        scale_dK=facts.scale_dk_t,
        scale_dV=facts.scale_dv_t,
        scale_dP=facts.scale_dp_t,
    )
    binding = ga.SdpaBinding(
        q=facts.q_t,
        k=facts.k_t,
        v=facts.v_t,
        o=facts.o_t,
        stats=facts.stats_t,
        do=facts.do_t,
        dq=facts.dq_t,
        dk=facts.dk_t,
        dv=facts.dv_t,
        # The per-side lengths of a ragged (or padded) graph: the THD spec (`prepared_sm107.ATTRIBUTES_FP8_THD`) binds them at
        # its slots 9 / 10; on a dense plan they are None and the dense spec's appended `seq_len_kv` slot stays unbound.
        **_length_bindings(facts),
        **scalars,
        **{name: t for name, t in amaxes.items() if t is not None},
        **{"ragged_" + port: ro for port, (ro, _, _) in ragged.items()},
        attn_scale=facts.scale_t,
    )

    # The prepared launch: the graph's normalized variant pack binds straight into the
    # artifact by uid (PreparedBwdLaunch); the twelve scalars and the requested amax
    # outputs are roles of the spec, so they ride the same one-crossing bind.
    from types import SimpleNamespace
    from .prepared import PreparedBwdLaunch

    return SimpleNamespace(
        binding=binding,
        workspace_bytes=total_workspace_bytes,
        prepared=PreparedBwdLaunch(api._prepared, binding, runtime_scale=facts.dynamic_scale, **runtime_scale_refusal_args(spec, facts, requested)),
        default_stream=lambda: _cuda_driver().CUstream(torch.cuda.current_stream(api.q_desc.device).cuda_stream),
    )


def _sm107_fp8_spec() -> EngineSpec:
    """SM107 (Rubin) D256 and D192/V128 per-tensor FP8 E4M3 backward row (``sdpa_fp8_backward``;
    ``api_dsl_sm107.SdpaBwdDslSm107Fp8``).

    The same two-kernel chain as :func:`_sm107_spec` with the cuDNN FP8 contract:
    FP8 Q / K / V / O / dO with the twelve scalar descales / scales (1-element fp32
    device tensors, read in-kernel), fp32 Stats, dQ / dK / dV in the graph's
    gradient dtype -- E4M3 scaled by ``scale_dQ / dK / dV`` (the contract) or
    bf16 / fp16 (the pre-quantization value) -- and the four ``amax_dQ / dK / dV
    / dP`` outputs when requested (``amax_dP`` reduces the fp32 ``dS`` right
    before its cast, as the C++ node does).  dS travels through an E4M3
    workspace -- the kernel writes ``dS_q = e4m3(dS * scale_dP)`` -- and the
    gradient GEMMs render the template's fp8 K64 arm, whose epilogue applies
    ``descale_dP`` (with the payload descale, and ``scale_dQ`` / ``scale_dK`` +
    the amax where it quantizes in place); the bf16-dS twin
    (``api_dsl_sm107.FP8_DS_DTYPE = DTYPE_BF16``: bf16 GEMMs over exactly-upcast
    Q / K, ``descale_dP`` / ``scale_dP`` bound and never applied) is the A/B and
    oracle base, not what ships.

    E4M3 payloads only (no E5M2 body); otherwise the half row's envelope and
    declines, plus: O must be an FP8 payload of Q's dtype and the gradient triple
    must share one dtype (analyzer facts ``uniform_dtype`` / ``uniform_out_dtype``).
    The body takes the REAL lengths on its ABI (``seqlen_q_real`` / ``seqlen_kv_real``),
    so bottom-right causal is served at ANY S_q / S_kv (``bottom_right_s_q_multiple=1``,
    as the half row); it reads per-batch kv lengths under its padded arm and gates its
    amax folds on them, so the adapter serves ``seq_kv_lens_present=True`` +
    ``execute(seq_kv_lens=)`` on the standalone surface (the K / V rows past a length
    must be finite), and takes a caller's TRUE-unit delta under ``external_delta=True``
    (dense and THD plans; ``api_dsl_sm107`` module doc).

    THD / ragged is served on the packed path exactly as on the half row (the same
    kv-blocked workspace, metadata, claim counter and per-sequence clipped stores, in
    e4m3; the fp8 K64 stage-3 arm trimmed per sequence with its descale / quantize
    epilogue; the fold + quantize passes bounded on device at the live totals; every amax
    the max over the packed LIVE region, one ``scale_dP`` per packed batch) and requires
    the declared totals (``thd_declared_totals``): the ``sdpa_fp8_backward`` node and its
    binding carry ``max_total_seq_len_q/kv`` (trailing keywords); a ragged fp8 graph without
    them -- or through a pybind extension built before the attribute, which cannot declare
    them -- is a typed decline at eligibility.

    A prepared launch like the half row (``prepared_sm107.compile_plan_fp8`` /
    ``compile_plan_fp8_thd``): the scalars and the requested amax outputs are roles of
    the launch spec; an amax the graph left virtual is None-specialized out of the artifact.
    """
    return EngineSpec(
        name="sdpa_bwd_sm107_fp8",
        capabilities=Capabilities(
            implementation="sdpa_bwd_sm107_fp8",
            zero_scale=True,
            sm_lo=_RUBIN[0],
            sm_hi=_RUBIN[1],
            d=frozenset({128, 192, 256}),
            dqk_ge_dv=True,
            declaration_check=_sm107_fp8_declaration_mismatch,
            d_envelope=False,
            dtypes=frozenset({cudnn.data_type.FP8_E4M3}),
            is_fp8=True,
            out_dtypes=frozenset({cudnn.data_type.FP8_E4M3, cudnn.data_type.HALF, cudnn.data_type.BFLOAT16}),
            amax_dgrad=True,
            gqa=True,
            causal=True,
            bottom_right=True,
            swa=True,
            # THD / ragged on the packed e4m3 path (the half row's mechanism; the fold + quantize passes bounded at the live
            # totals, every amax over the live region).  Requires the declared totals: the blocked workspace is sized at build time.
            thd=True,
            thd_declared_totals=True,
            # Every port reads its bound ragged offsets (padded THD): the main kernel's per-sequence maps, the origin-aware delta,
            # GEMM stores and dV / dK folds.
            thd_ragged_offsets=True,
            decode=False,
            layouts=frozenset({"bshd"}),
            # The body takes the REAL q length (``seqlen_q_real``) for the bottom-right diagonal and the q-tile trim: any S_q.
            bottom_right_s_q_multiple=1,
        ),
        lower=partial(lower_dsl_bwd_fp8, api_type=_SM107_FP8),
    )


def _sm107_mxfp8_spec() -> EngineSpec:
    """SM107 (Rubin) d=256 block-scale MXFP8 backward row (``sdpa_mxfp8_backward``;
    ``api_dsl_sm107.SdpaBwdDslSm107Mxfp8``, kernel ``sm107/d256_mxfp8/kernel.py``).

    ONE kernel plus scale-factor plumbing (no separate SF-repack or dequant kernels): the per-tensor
    fp8 body's pipeline with the F8_128x4 E8M0 scale factors dequantizing INSIDE every
    tcgen05 block-scale MMA (K / V / Q / dO / dO_T SF ride their operands' TMA barriers
    into TMEM through UTCCP), P quantized to e4m3 with the fixed 2^8 scale (byte 119,
    cuDNN's MXFP8 convention; ``p_scale_log2`` is pinned to 8 -- any other value is a
    typed decline) into the fp8 body's TMEM P ring -- whose dead slot also carries the
    UTCCP'd scale factors of each q iteration -- dV in TMEM (bf16 per-Q-head partials, TRUE
    units), dS = attn_scale * P (dP - delta) from the fp32 P.

    **dS policy: P-b ships behind ``config_sm107.DS_SF_POLICY_DEFAULT = DS_SF_P_B``** (read
    by ``api_dsl_sm107.MXFP8_DS_SF_POLICY`` when the adapter is built): exact 1x32 block-scaled
    e4m3 dS in both orientations -- the kernel writes two payloads (ds_dk per 32-q block, ds_dq
    per 32-kv block) plus their F8_128x4 E8M0 atoms, and dK = ds_dk . q_T / dQ = ds_dq^T . k_T
    render the block-scale GEMM arm over them and the columnwise q_T / k_T scale factors,
    dequantizing in the MMA (no dequant pass).  Its accept cells run the oracle at
    ``quantize_ds=True`` under the fp8 recipe on every gradient.  P-c (bf16 dS workspace; the
    bf16 stage-3 renderings over the EXACTLY dequantized bf16 q_T / k_T -- the oracle twin,
    more accurate than cuDNN's 1x32-quantized dS) stays a built, selectable arm behind
    ``MXFP8_DS_SF_POLICY = DS_SF_P_C`` with the bf16 recipe on dK / dQ.  The flip was a
    numerics change (accept matrix re-run on Rubin, tracker cell re-written), never a knob;
    measured on Rubin (cc 10.7, 212 SMs, SM clock 2376 MHz) at B=1 H=128/128 S=8192, the
    whole row is +22.0 % dense / +17.1 % causal over the bf16-dS chain.

    Served: E4M3 payloads (q / k / v / dO + the transposed-quantization q_T / k_T / dO_T)
    with bf16 ``o_f16`` / ``dO_f16`` / dQ / dK / dV, contiguous fp32 Stats (natural-log
    LSE), BSHD-physical layout, MHA / GQA / MQA, any S_q / S_kv (padded: zero-filled
    staging of the payloads AND of the scale-factor pads -- the producer's SF pad bytes
    are undefined and the kernel reads them), dense / top-left causal / bottom-right
    causal at ANY S_q (the body derives the diagonal from ``seqlen_q_real``;
    ``bottom_right_s_q_multiple=1``) / sliding window (left); per-batch kv lengths
    (``seq_kv_lens_present=True`` + ``execute(seq_kv_lens=)``, the K / V rows past a length
    and their scale-factor atoms finite) and a caller's delta (``external_delta=True``,
    bitwise the row's own dot over the f16 ports) on the standalone surface, as on the
    sibling rows.  Wider than the SM100 MXFP8 row (bottom-right, SWA) and the sole provider of this graph on Rubin:
    cuDNN 9.27 has no MXFP8 d=256 backward kernel on smVersion 1070 (verified
    2026-09-29: a typed decline at plan creation).

    Declined, each asserted by a test: fp16 gradients (both chains' stage-3 GEMMs write
    bf16; the fp16 arm is a follow-up), E5M2, ``amax_dQ / dK / dV`` requested
    as real outputs (no amax in the MXFP8 row -- the backend's canonical
    graph shape declares them, the parity gap is documented in the tracker), a
    ``p_scale_log2`` other than 8, the graph padding mask (it carries ``seq_len_q``, which
    no body threads), sink / dSink, bias / dBias, right-band widening, ``dense_flex``,
    decode shapes, and ``use_deterministic_algorithm`` (no atomics anywhere in the chain;
    the claim waits on the two-run sweep, as on the sibling rows).

    THD / ragged is served on the packed path as on the sibling rows (the same kv-blocked
    workspace, metadata, claim counter and per-sequence clipped stores; the stage-3 GEMMs
    trimmed per sequence -- the bf16 renderings over the exactly dequantized packed q_T /
    k_T under P-c, the block-scale arm's THD leg under P-b with dQ once per GQA group
    member; the GQA fold bounded on device at the live kv total) with the seven
    scale-factor tensors PACKED per-sequence-TILE-padded (the forward's convention: per
    head, every sequence's ``ceil(s_b / 128)`` tiles in cu_seqlens order; the live tile
    count is derived per call from the bound buffer's byte size, one count per side) and
    the five SF tensors whose pad positions are read re-staged per execute with their pad
    bytes zeroed from the device prefixes.  Requires the declared totals
    (``thd_declared_totals``): the ``sdpa_mxfp8_backward`` node and its binding carry
    ``max_total_seq_len_q/kv`` (trailing keywords); a ragged MXFP8 graph without them -- or
    through a pybind extension built before the attribute, which cannot declare them -- is a
    typed decline at eligibility.  Stats comes from the caller (no Rubin MXFP8 THD forward row
    feeds it yet).

    A prepared launch like the siblings (``prepared_sm107.compile_plan_mxfp8`` /
    ``compile_plan_mxfp8_thd``): the four extra payloads bind by geometry, the seven SF
    tensors as opaque byte blobs (packed per-tile blobs under THD).
    """
    return EngineSpec(
        name="sdpa_bwd_sm107_mxfp8",
        capabilities=Capabilities(
            implementation="sdpa_bwd_sm107_mxfp8",
            declaration_check=_sm107_mxfp8_mismatch,
            zero_scale=True,
            sm_lo=_RUBIN[0],
            sm_hi=_RUBIN[1],
            d=frozenset({256}),
            d_envelope=False,
            dtypes=frozenset({cudnn.data_type.FP8_E4M3}),
            is_mxfp8=True,
            # bf16 only for now: the P-c chain's bf16 stage-3 renderings store their io dtype (the template refuses another
            # output dtype under EPI_NONE); the fp16 arm (a final cast pass per gradient) is a follow-up with its own accept case.
            out_dtypes=frozenset({cudnn.data_type.BFLOAT16}),
            amax_dgrad=False,  # no amax in the MXFP8 row (a requesting graph is declined, typed)
            gqa=True,
            causal=True,
            bottom_right=True,
            swa=True,
            # THD / ragged on the packed path (the half row's mechanism over packed per-sequence-tile-padded scale factors; the
            # five hazard SF tensors re-staged with their pads zeroed per execute).  Requires the declared totals: the blocked
            # workspace and the SF staging copies are sized at build time.
            thd=True,
            thd_declared_totals=True,
            # The block-scaled chain reads every port's bound ragged offsets (padded THD): payload maps per sequence, the delta,
            # stage-3 GEMMs and the GQA fold at each port's origin; the scale factors stay packed per sequence tile.
            thd_ragged_offsets=True,
            decode=False,
            deterministic=False,
            layouts=frozenset({"bshd"}),
            # The body derives the bottom-right diagonal from ``seqlen_q_real`` (as the other two bodies): any S_q.
            bottom_right_s_q_multiple=1,
        ),
        lower=partial(lower_dsl_bwd_mxfp8, api_type=_SM107_MXFP8),
    )


def _d192_accumulation_serves(facts: "ga.SdpaGraphFacts", ccs=None, deterministic_ok: bool = False) -> bool:
    from .d128_contract import ACCUMULATION_CCS

    ccs = ACCUMULATION_CCS if ccs is None else ccs
    return (
        (facts.d_qk, facts.d_v) == (192, 128)
        and not facts.thd
        and facts.h_q == facts.h_kv
        and facts.window_left is None
        and not facts.bottom_right
        and (deterministic_ok or not facts.deterministic)
        and facts.device_cc is not None
        and tuple(facts.device_cc) in ccs
    )


def _dense_bshd_physical_mismatch(facts: "ga.SdpaGraphFacts", *, allow_batch_padding: bool = False) -> Optional[str]:
    """Match ``api_dsl_sm107._bshd_physical_ok`` for dense ports without importing torch or cutlass."""
    if facts.thd:
        return None
    from cudnn.sdpa.fwd.config_sm100 import canonical_bhsd_strides

    for name, dim, stride in facts.port_layouts:
        b, h, s, d = (int(x) for x in dim)
        bs, hs, ss, ds = canonical_bhsd_strides((b, h, s, d), tuple(int(x) for x in stride))
        batch_ok = (bs >= s * h * d and bs % 8 == 0) if allow_batch_padding else bs == s * h * d
        if (hs, ss, ds) != (d, h * d, 1) or not batch_ok:
            expect = "compact BSHD rows with 16-byte aligned batch pitch" if allow_batch_padding else "compact BSHD storage"
            return f"{name} must use {expect}; got stride {tuple(stride)}"
    return None


def _sm107_mxfp8_mismatch(facts: "ga.SdpaGraphFacts", version) -> Optional[str]:
    return _sm107_chunk_launch_mismatch(facts, version) or _d256_mxfp8_scale_mismatch(facts) or _dense_bshd_physical_mismatch(facts)


def _sm107_chunk_launch_mismatch(facts: "ga.SdpaGraphFacts", version, *, allow_sm107_subgroups: bool = False) -> Optional[str]:
    from .chunk_grid import GRID_Z_MAX, launch_error

    group = facts.h_q // max(facts.h_kv, 1)
    quantized = facts.is_fp8 or facts.is_mxfp8
    subgroups = False
    # Only the qualified dense BF16 adapters (SM100 2x2 and SM107 native 4x1)
    # have the subgroup path. Consult the host switch only at the boundary that
    # needs it; ordinary declarations do not import the adapter through this check.
    cc = facts.device_cc[0] * 10 + facts.device_cc[1]
    arch_ok = (100 <= cc <= 106) or (allow_sm107_subgroups and _RUBIN[0] <= cc <= _RUBIN[1])
    if group > GRID_Z_MAX and not facts.thd and not quantized and arch_ok and facts.dtype == cudnn.data_type.BFLOAT16:
        from .api_dsl_sm107 import DQ_SINGLE_LAUNCH

        subgroups = DQ_SINGLE_LAUNCH
    return launch_error(facts.b, group, thd=facts.thd, batch_chunking=not quantized, allow_subgroups=subgroups)


def _sm107_half_mismatch(facts: "ga.SdpaGraphFacts", version, *, allow_subgroups: bool = False) -> Optional[str]:
    if facts.deterministic and facts.thd:
        return "the Rubin D256 half bodies serve use_deterministic_algorithm on dense graphs only"
    return _sm107_chunk_launch_mismatch(facts, version, allow_sm107_subgroups=allow_subgroups) or _dense_bshd_physical_mismatch(facts)


def _sm107_native_half_mismatch(facts: "ga.SdpaGraphFacts", version) -> Optional[str]:
    return _sm107_half_mismatch(facts, version, allow_subgroups=True)


def _sm107_d192_mismatch(facts: "ga.SdpaGraphFacts", version) -> Optional[str]:
    return _native_d256_launch_mismatch(facts, version) or _dense_bshd_physical_mismatch(facts, allow_batch_padding=True)


def _native_d256_launch_mismatch(facts: "ga.SdpaGraphFacts", version) -> Optional[str]:
    return _native_d256_head_mismatch(facts, version) or _sm107_chunk_launch_mismatch(facts, version)


def _sm107_fp8_declaration_mismatch(facts: "ga.SdpaGraphFacts", version) -> Optional[str]:
    # The THD chain launches through the origin wrapper with the positive-scale validator (prepared_sm107.compile_plan_fp8_thd),
    # so a scale <= 0 is declined here (and a runtime one refused before launch) rather than failing at execute.
    if facts.thd and facts.scale is not None and not facts.scale > 0:
        return "the sm107 FP8 THD backward needs a positive attn_scale"
    return _native_d256_launch_mismatch(facts, version) or _dense_bshd_physical_mismatch(facts)


def _native_d256_head_mismatch(facts: "ga.SdpaGraphFacts", version) -> Optional[str]:
    pair = (facts.d_qk, facts.d_v)
    if pair == (256, 256):
        return None
    if pair == (192, 128):
        return None
    return "D256 backward serves exact (256, 256) and (192, 128) head dimensions"


def _d192_dense_bounds_mismatch(facts: "ga.SdpaGraphFacts", version, *, input_bytes: int = 2) -> Optional[str]:
    from .d128_contract import ACCUMULATION, select_implementation, validate_dense_bounds

    try:
        validate_dense_bounds(facts.b, facts.h_q, facts.s_q, facts.s_kv)
    except ValueError as error:
        return str(error)
    # Unlike D128, these fixed D192 rows have no recompute fallback. Match
    # their standalone checks, including the FP8 pair's two L2 divisors.
    implementation = select_implementation(
        facts.device_cc,
        version,
        facts.b,
        facts.h_q,
        facts.s_q,
        facts.s_kv,
        192**-0.5 if facts.scale is None else facts.scale,
        d_qk=192,
        d_v=128,
        input_bytes=input_bytes,
    )
    return None if implementation == ACCUMULATION else "the d192 declaration is outside the accumulation envelope"


def _sm100_d256_head_mismatch(facts: "ga.SdpaGraphFacts", version) -> Optional[str]:
    """The native pairs, plus the head pairs below (256, 256) that compute on its geometry (``_sm100_d256_envelope``)."""
    if _native_d256_head_mismatch(facts, version) is None:
        return None
    if not _sm100_d256_envelope(facts.d_qk, facts.d_v):
        return "D256 backward serves D_QK and D_V up to 256 in multiples of 8"
    return None


def _dense_flex_pitch_mismatch(facts: "ga.SdpaGraphFacts") -> Optional[str]:
    """The dense-flex adapters' TMA rule on each dense data port: every extent above one at a multiple of 8 elements."""
    if facts.thd:
        return None
    from cudnn.sdpa.layout import tma_dense_layout_ok

    for name, dim, stride in facts.port_layouts:
        if name.lower() in ("q", "k", "v", "o", "do", "dq", "dk", "dv") and not tma_dense_layout_ok(tuple(dim), tuple(stride)):
            return f"{name} needs non-overlapping dense strides with D stride 1 and 16-byte outer pitches; got stride {tuple(stride)}"
    return None


def _sm100_d256_launch_mismatch(facts: "ga.SdpaGraphFacts", version) -> Optional[str]:
    return _sm100_d256_head_mismatch(facts, version) or _dense_flex_pitch_mismatch(facts) or _sm107_chunk_launch_mismatch(facts, version)


def _sm100_d192_head_mismatch(facts: "ga.SdpaGraphFacts", version) -> Optional[str]:
    if _d192_accumulation_serves(facts):
        return _d192_dense_bounds_mismatch(facts, version)
    from .d128_contract import ACCUMULATION_PARTS

    return f"the d192 accumulation row serves dense MHA (192, 128) without windows on {ACCUMULATION_PARTS}"


def _sm100_d192_fp8_head_mismatch(facts: "ga.SdpaGraphFacts", version) -> Optional[str]:
    from .d128_contract import D192_FP8_CCS

    reason = _positive_scale_mismatch(facts, "sdpa_bwd_sm100_d192_fp8")
    if reason is not None:
        return reason
    if _d192_accumulation_serves(facts, D192_FP8_CCS, deterministic_ok=True):
        return _d192_dense_bounds_mismatch(facts, version, input_bytes=1)
    return "the d192 fp8 kernel pair serves dense MHA (192, 128) without windows on cc 10.0 / 10.3 / 10.7"


def _sm100_d256_spec() -> EngineSpec:
    """SM100 / SM103 (cc 10.0-10.6) d=256 bf16 / fp16 backward row (``api_dsl_sm100_d256.SdpaBwdDslSm100D256``).

    The Rubin half chain (``_sm107_spec``: dot -> main kernel with dV in TMEM and a kv-major dS workspace -> the two
    ``bprop_matmul_blackwell`` GEMMs at the (256, 256) tile -> the GQA fold) over the **2x2-datapath** main kernel
    ``kernels/sm100/d256_f16_2x2/kernel.py`` at profile 1: ``tcgen05.mma.cta_group::2`` with the collective M = 128 (64 kv rows per
    CTA, a 128-row kv block per cga2 pair), every operand an SMEM SS operand, 512 non-exclusive TMEM columns and 210 KiB
    of SMEM -- the footprint that lets a bf16 d=256 backward exist on SM100 at all (the 4x1 body needs Rubin's 576
    columns / 327 KiB).  The kv WRITE PAIR stays 256 rows (``STAGE3_GRAN_ROWS``), so the stage-3 renderings and the
    no-zero-fill contract are the Rubin row's.

    Packed THD accepts independent per-port physical origins and both packed Stats layouts, with declared token capacities.
    Exact ``d_qk == d_v == 256``, plus dense and THD ``(d_qk, d_v) == (192, 128)`` through native 192/128 stage-2 geometry,
    plus every other dense or THD pair with ``d_qk`` and ``d_v`` up to 256 (both multiples of 8, in either order) on the (256, 256) geometry
    (``_sm100_d256_envelope``); such a pair lists after the rows native to it (``heuristics._lists_last``).
    Tensor maps retain each operand's actual width; delta and GQA fold use the value width. Any S_q / S_kv (padded to 128 / 256 and masked), dense, top-left and bottom-right causal,
    sliding window (left), MHA / GQA / MQA, contiguous fp32 Stats, bf16 / fp16.  Dense io takes any nonoverlapping B/H/S
    stride order with 16-byte pitches (``dense_flex``), port by port; packed THD io stays BSHD rows.  A dense additive
    bias ``(1|B, 1|H_q, 1|S_q, S_kv)`` in the io dtype or fp32 is read through its declared strides (``bias_strided``): one
    value per key row when the query axis broadcasts, one per cell otherwise.  Declined, each
    asserted by a test (``test_sdpa_bwd_d256_sm100.py``): dense padding masks, dBias, right-band
    widening and decode shapes. Dense and THD deterministic requests use the same fixed-order chain.  Sink / dSink: the
    shared dSink pass (``dsink_pass``).  ``sm_hi = 106``: 107+ is the native Rubin
    row's.  The native competitor on this box is cuDNN backend ENGINE 5 (``eng5_k14=3_k24=2_k27=0_k38=0_k40=3_k41=2``, the
    FORT flash_bprop 128x128x256 cga2x1x1 chain) -- opt_in, and every test / benchmark pins the FROST plan by name.
    """
    return EngineSpec(
        name="sdpa_bwd_sm100_d256",
        capabilities=Capabilities(
            implementation="sdpa_bwd_sm100_d256",
            zero_scale=True,
            sm_lo=100,
            sm_hi=106,
            sm_extra=frozenset({_THOR}),
            d=frozenset(range(8, 257, 8)),
            independent_head_dims=True,
            declaration_check=_sm100_d256_launch_mismatch,
            d_envelope=False,
            dtypes=frozenset({cudnn.data_type.HALF, cudnn.data_type.BFLOAT16}),
            gqa=True,
            deterministic=True,  # independent output tiles and fixed-order dK/dQ GEMMs / GQA fold
            causal=True,
            bottom_right=True,
            swa=True,
            thd=True,
            thd_declared_totals=True,
            thd_ragged_offsets=True,
            decode=False,  # prefill body: a 128-row q tile per iteration
            layouts=frozenset({"bshd", "dense_flex"}),
            bias=True,
            bias_strided=True,
            sink=True,
            dsink=True,
            dsink_pass="always",
        ),
        lower=partial(lower_dsl_bwd, api_type=_SM100_D256),
    )


def _sm107_d192_spec() -> EngineSpec:
    """Native half D192x128 on SM107-119, sharing the D192 2x2 body and prepared API.

    A separate row keeps the existing D256 eligibility unchanged: independent THD
    origins and deterministic execution are qualified here for the fused dK body.
    """
    return EngineSpec(
        name="sdpa_bwd_sm107_d192",
        capabilities=Capabilities(
            implementation="sdpa_bwd_sm107_d192",
            zero_scale=True,
            sm_lo=_RUBIN[0],
            sm_hi=_RUBIN[1],
            d=frozenset({128, 192}),
            dqk_ge_dv=True,
            declaration_check=_sm107_d192_mismatch,
            d_envelope=False,
            dtypes=frozenset({cudnn.data_type.HALF, cudnn.data_type.BFLOAT16}),
            gqa=True,
            deterministic=True,
            causal=True,
            bottom_right=True,
            swa=True,
            thd=True,
            thd_declared_totals=True,
            thd_ragged_offsets=True,
            decode=False,  # prefill body: a 128-row q tile per iteration
            layouts=frozenset({"bshd"}),
            sink=True,
            dsink=True,
            dsink_pass="always",
        ),
        lower=partial(lower_dsl_bwd, api_type=_SM107_D192_2X2),
    )


def _sm107_d256_envelope_mismatch(facts: "ga.SdpaGraphFacts", version) -> Optional[str]:
    if not _sm107_d256_envelope(facts.d_qk, facts.d_v):
        return "the cc 10.7 D256-geometry backward serves D_QK and D_V up to 256 in multiples of 8, other than (256, 256) and (192, 128)"
    return _dense_flex_pitch_mismatch(facts) or _sm107_chunk_launch_mismatch(facts, version)


def _sm107_d256_envelope_spec() -> EngineSpec:
    """cc 10.7-10.9 bf16 / fp16 backward for the head pairs below (256, 256) without a body of their own on that line.

    The ``sdpa_bwd_sm100_d256`` chain and capabilities on these parts (``SdpaBwdDslSm107D256Envelope``): the 2x2 main
    kernel at profile 1 on the (256, 256) geometry with tensor maps at the real widths, both stage-3 GEMMs at the
    (256, 256) tile. Every pair with ``d_qk`` and ``d_v`` up to 256 in multiples of 8 except (256, 256) (``sdpa_bwd_sm107``) and
    (192, 128) (``sdpa_bwd_sm107_d192``). Sink / dSink: the shared dSink pass (``dsink_pass``). Listed after the rows
    native to a pair and after the backend's plans.
    """
    return EngineSpec(
        name="sdpa_bwd_sm107_d256_envelope",
        capabilities=Capabilities(
            implementation="sdpa_bwd_sm107_d256_envelope",
            zero_scale=True,
            dynamic_scale=False,  # a runtime attn_scale stays with the rows native to a pair
            sm_lo=_RUBIN[0],
            sm_hi=_RUBIN[1],
            d=frozenset(range(8, 257, 8)),
            independent_head_dims=True,
            declaration_check=_sm107_d256_envelope_mismatch,
            d_envelope=False,
            dtypes=frozenset({cudnn.data_type.HALF, cudnn.data_type.BFLOAT16}),
            gqa=True,
            deterministic=True,
            causal=True,
            bottom_right=True,
            swa=True,
            thd=True,
            thd_declared_totals=True,
            thd_ragged_offsets=True,
            decode=False,  # prefill body: a 128-row q tile per iteration
            layouts=frozenset({"bshd", "dense_flex"}),
            bias=True,
            bias_strided=True,
            sink=True,
            dsink=True,
            dsink_pass="always",
        ),
        lower=partial(lower_dsl_bwd, api_type=_SM107_D256_ENVELOPE),
    )


def _sm107_d512_spec() -> EngineSpec:
    """cc 10.7 (the Rubin-line, 107 <= SM <= 119) d in (256, 512] bf16 / fp16 backward row (``api_dsl_sm107_d512.SdpaBwdDslSm107D512``).

    The SM100 large-head-dim chain (``_sm100_spec``: dot -> stage-2 S / dS workspaces -> the three ``bprop_matmul_blackwell``
    GEMMs at the (512, 512) tile -> the GQA fold) with stage 2 ALWAYS the **2x2-datapath** body
    ``kernels/sm107/d512_f16_2x2/kernel.py`` at the cc 10.7 ring arm: two independent ``tcgen05.mma.cta_group::2`` pairs per
    (4,1,1) cluster, 64 q rows per CTA, both BMMs as SMEM SS operands, an 8-stage K / V chunk ring (SM100: 4) and two cast
    stages (SM100: 1) filling 320 of the line's 325 KiB usable SMEM, 256 TMEM columns, descriptor version 0 at zero margin.
    Its own row rather than a widened ``sdpa_bwd_sm100`` because Capabilities cannot vary per cc inside one row: the 4x1 role
    split that row renders by default was never run on this line, and the twin here is unconditional (``api_dsl.STAGE2_2X2``
    does not reach it).  No backend competitor: cuDNN 9.26 builds no d > 256 backward plan on cc 10.7 (probed 2026-10-01).

    The SM100 row's envelope: d in (256, 512], multiples of 8 (TMA 16-byte innermost extent at 2 B/elem), any S_q / S_kv (padded
    to 256 / 128 and masked), dense, top-left and bottom-right causal, right-band widening, sliding window (left), MHA / GQA /
    MQA, BSHD-physical io, contiguous fp32 Stats, bf16 / fp16; THD / ragged as on the SM100 row (packed and padded: every
    port's bound ragged offsets become its token origins; declared totals size the blocked workspace), whose THD stage-2 arm
    the cc 10.7 fork keeps byte-identical.  Declined, each asserted by a test (``test_sdpa_bwd_d512_sm107.py``) and flipped
    only with a board-run accept + tracker line: graph ``dense_flex`` layouts, dense padding masks, sink / dSink, bias /
    dBias, deterministic, decode.

    Rule 7: the public DSL 4.7.0 lacks ``sm_107a``; the adapter's ``check_support`` declines through
    ``cutedsl_arch_requirement_error`` first.  A prepared launch like the SM100 row (``prepared_sm100.compile_plan``, symbol
    ``frost_sdpa_bwd_sm107_d512_prepared``).
    """
    return EngineSpec(
        name="sdpa_bwd_sm107_d512",
        capabilities=Capabilities(
            implementation="sdpa_bwd_sm107_d512",
            declaration_check=_sm100_dense_layout_mismatch,
            zero_scale=True,
            sm_lo=_RUBIN[0],
            sm_hi=_RUBIN[1],
            d=frozenset({512}),
            d_envelope=True,
            d_pad_multiple=8,
            d_envelope_floor=256,  # <= 256 belongs to the d256 rows (sdpa_bwd_sm107 on this line)
            dtypes=frozenset({cudnn.data_type.HALF, cudnn.data_type.BFLOAT16}),
            causal=True,
            bottom_right=True,
            swa=True,
            right_band_widening=True,
            gqa=True,  # per-Q-head dK/dV partials + the shared dkv_reduce group fold
            thd=True,
            thd_declared_totals=True,  # the blocked workspace is sized at build time
            thd_ragged_offsets=True,  # the SM100 chain's per-port token origins; stage 2's THD arm is the SM100 twin's
            decode=False,  # prefill chain: a 256-row q cluster per stage-2 work item
            layouts=frozenset({"bshd"}),  # broader graph layouts remain unvalidated on cc 10.7
        ),
        lower=partial(lower_dsl_bwd, api_type=_SM107_D512),
    )


def _sm100_d128_declaration_mismatch(facts: "ga.SdpaGraphFacts", version) -> Optional[str]:
    """The row's declaration bounds. Determinism unspecified is no constraint: a dense GQA / MQA graph outside the
    accumulation envelope is admitted when the kernel pair serves it, as it would under a deterministic request."""
    reason = _sm100_d128_body_mismatch(facts, version)
    if reason is None or facts.deterministic or facts.thd or facts.h_q == facts.h_kv:
        return reason
    if _sm100_d128_body_mismatch(replace(facts, deterministic=True), version) is not None:
        return reason
    from .d128_selection import PAIR_OWNER, legal_implementations

    return None if legal_implementations(facts, version, grouped_accumulation=False) == (PAIR_OWNER,) else reason


def _sm100_d128_body_mismatch(facts: "ga.SdpaGraphFacts", version) -> Optional[str]:
    """Pure declaration bounds shared with the dense, THD and grouped adapters."""
    grouped = facts.h_q != facts.h_kv
    if facts.deterministic and facts.thd:
        return "d128 deterministic backward requires dense attention; THD dQ accumulation is unordered"
    if facts.deterministic and grouped:
        # The deterministic kernel pair serves dense GQA / MQA under the accumulation gates only; mirrors the adapter.
        import re

        from .d128_contract import PAIR_CCS, validate_accumulation_scale, validate_dense_bounds

        if facts.h_kv <= 0 or facts.h_q % facts.h_kv:
            return "d128 deterministic grouped backward requires an integral head ratio"
        if tuple(facts.device_cc) not in PAIR_CCS:
            return f"d128 deterministic grouped backward requires cc in {PAIR_CCS}"
        match = re.match(r"^(\d+)\.(\d+)\.(\d+)", version[1]) if version and version[0] == "nvidia-cutlass-dsl" else None
        if match is None or tuple(map(int, match.groups())) < (4, 8, 0):
            return f"d128 deterministic grouped backward requires nvidia-cutlass-dsl >= 4.8.0; found {version}"
        try:
            validate_accumulation_scale(facts.d_qk**-0.5 if facts.scale is None else facts.scale)
            validate_dense_bounds(facts.b, facts.h_q, facts.s_q, facts.s_kv, facts.window_left)
        except ValueError as error:
            return "d128 deterministic grouped: " + str(error)
        return None
    if not facts.thd and not grouped:
        from .d128_contract import validate_dense_bounds

        try:
            validate_dense_bounds(facts.b, facts.h_q, facts.s_q, facts.s_kv, facts.window_left)
        except ValueError as error:
            return str(error)
        return None
    if facts.d_qk != 128 or facts.d_v != 128 or facts.window_left is not None:
        return "small head dimensions and sliding windows require dense MHA backward"
    label = "d128 grouped" if grouped else "d128 THD"
    import re

    from .d128_contract import ACCUMULATION_CCS, ACCUMULATION_PARTS, validate_accumulation_scale

    if facts.device_cc not in ACCUMULATION_CCS:
        return f"{label} requires {ACCUMULATION_PARTS}"
    match = re.match(r"^(\d+)\.(\d+)\.(\d+)", version[1]) if version and version[0] == "nvidia-cutlass-dsl" else None
    if match is None or tuple(map(int, match.groups())) < (4, 8, 0):
        return f"{label} requires nvidia-cutlass-dsl >= 4.8.0; found {version}"
    try:
        validate_accumulation_scale(128**-0.5 if facts.scale is None else facts.scale)
    except ValueError as error:
        return label + ": " + str(error)
    b, h, sq, sk = facts.b, facts.h_q, facts.s_q, facts.s_kv
    if grouped:
        if facts.dtype != cudnn.data_type.BFLOAT16:
            return "d128 supports BF16 grouped attention only; FP16 requires wider dK/dV partial storage"
        # These helpers contain only declaration arithmetic, and are also
        # called by standalone check_support. Keep heavy host/kernel imports lazy.
        from .d128_grouped_contract import validate_dense_bounds, validate_thd_bounds

        try:
            if facts.thd:
                validate_thd_bounds(
                    b,
                    h,
                    facts.h_kv,
                    sq,
                    sk,
                    min(b * sq, facts.max_total_seq_len_q),
                    min(b * sk, facts.max_total_seq_len_kv),
                    facts.max_total_seq_len_q,
                    facts.max_total_seq_len_kv,
                )
            else:
                validate_dense_bounds(b, h, facts.h_kv, sq, sk)
        except ValueError as error:
            return label + ": " + str(error)
        if not facts.thd:
            return None
    if not grouped:
        if max(sq, sk) > 2**31 - 128:
            return "d128 THD sequence envelope exceeds safe Int32 tile rounding"
        if b > 65535 or h > 65535 or b * h * ((sk + 127) // 128) > 2**31 - 1:
            return "d128 THD launch envelope exceeds the grid or Int32 work-id range"
        tq, tk = min(b * sq, facts.max_total_seq_len_q), min(b * sk, facts.max_total_seq_len_kv)
        if max(tq, tk) > 2**31 - 1:
            return "d128 THD compact packed capacity exceeds the Int32 prefix ABI"
        # A THD graph has explicit Q/K/V origins. Its physical spans use the
        # declared capacities, including gaps beyond the compact B*S envelope.
        physical = max(facts.max_total_seq_len_q, facts.max_total_seq_len_kv)
        if physical > 2**32 - 1:
            return "d128 THD physical token capacity exceeds the tensor-map dimension range"
        if physical * h * 128 * 2 >= 2**40:
            return "d128 THD physical BSHD byte stride exceeds the tensor-map stride range"
        if ((tq + 127) // 128 * 128) * h * 128 * 4 >= 2**40:
            return "d128 THD FP32 dQ byte stride exceeds the tensor-map stride range"
    if facts.stats_t is not None:
        # Shared validation below owns the logical Stats shape error. Do not
        # index a malformed descriptor before it can report that typed decline.
        if tuple(facts.stats_t.get_dim()) != (b, h, sq, 1):
            return None
        stride = tuple(facts.stats_t.get_stride())
        if len(stride) != 4:
            return "d128 THD Stats strides must have rank 4"
        packing = ga.thd_stats_packing(stride[1], stride[2], h)
        if packing == "head_major" and stride[1] < facts.max_total_seq_len_q:
            return "d128 THD Stats head stride must cover the physical Q-token capacity"
        if packing is not None:
            from .d128_thd_contract import validate_stats_span

            try:
                validate_stats_span(h, facts.max_total_seq_len_q if packing == "token_major" else stride[1])
            except ValueError as error:
                return label + ": " + str(error)
    return None


def _sm100_d128_implementations(facts):
    from .d128_selection import legal_implementations

    version = cutedsl_state()[1]
    grouped_dense = facts.h_q != facts.h_kv and not facts.thd and not facts.deterministic
    accumulation = not grouped_dense or _sm100_d128_body_mismatch(facts, version) is None
    return legal_implementations(facts, version, grouped_accumulation=accumulation)


def _sm100_d128_spec() -> EngineSpec:
    """Dense and packed d128 with plan-time prepared implementation selection.

    Dense MHA declarations take the ``d128_contract.DENSE_SM_RANGE`` envelope (SM100-107: the SM100 line and Rubin, the
    one-launch recompute body compiled per device).  Packed or grouped accumulation requires one of the admitted parts
    (``d128_contract.ACCUMULATION_CCS``: cc 10.0 / 10.3 / 10.7 -- the same bodies, ``--gpu-arch sm_{cc}a`` following the
    device), DSL >= 4.8 and positive FP32 scale.  Grouped variants fold native per-Q-head dK/dV partials in FP32.  On cc
    10.7 the DSL must carry the sm_107a target (``cutedsl_arch_requirement_error`` in :func:`mismatch`, Rule 7); the row's
    placement there follows the cc 10.0 rule (``heuristics.D128_LEAD_CCS``: unwindowed d128 THD ahead of the backend, which
    serves no such plan on cc 10.7; dense behind), measured 2026-11-03.  A dense deterministic request (MHA, GQA or MQA)
    takes the dK/dV + dQ kernel pair under the accumulation gates on the pair's parts (``d128_contract.PAIR_CCS``); dense
    MHA falls back to the one-launch recompute body elsewhere.
    """
    from .d128_contract import DENSE_EXTRA_SMS, DENSE_SM_RANGE

    return EngineSpec(
        name="sdpa_bwd_sm100_d128",
        capabilities=Capabilities(
            sm_lo=DENSE_SM_RANGE[0],
            sm_hi=DENSE_SM_RANGE[1],
            sm_extra=DENSE_EXTRA_SMS,
            d=frozenset({64, 128}),
            causal=True,
            swa=True,
            deterministic=True,  # dense only: the kernel pair (MHA / GQA / MQA), recompute for MHA outside the pair envelope
            compact_bshd=True,
            thd=True,
            thd_declared_totals=True,
            thd_ragged_offsets=True,
            gqa=True,
            declaration_check=_sm100_d128_declaration_mismatch,
            select_implementation=_sm100_d128_implementations,
            delegated=frozenset(
                {"sdpa_bwd_sm100_d128_recompute", "sdpa_bwd_sm100_d128_pair", "sdpa_bwd_sm100_d128_accumulation", "sdpa_bwd_sm100_d128_accumulation_2cta"}
            ),
        ),
        lower=partial(lower_dsl_bwd, api_type=_SM100_D128),
    )


def _sm100_d128_accumulation_spec() -> EngineSpec:
    from .d128_selection import ACCUMULATION_OWNER

    return explicit_engine(_sm100_d128_spec(), ACCUMULATION_OWNER, partial(lower_dsl_bwd, api_type=_SM100_D128_ACCUMULATION), deterministic=False)


def _sm100_d128_accumulation_two_cta_spec() -> EngineSpec:
    from .d128_selection import TWO_CTA_OWNER

    return explicit_engine(
        _sm100_d128_spec(),
        TWO_CTA_OWNER,
        partial(lower_dsl_bwd, api_type=_SM100_D128_ACCUMULATION_TWO_CTA),
        sm_extra=frozenset(),
        d=frozenset({128}),
        dtypes=frozenset({cudnn.data_type.BFLOAT16}),
        deterministic=False,
        swa=False,
        band=None,
    )


def _sm100_d128_recompute_spec() -> EngineSpec:
    from .d128_selection import RECOMPUTE_OWNER

    return explicit_engine(
        _sm100_d128_spec(),
        RECOMPUTE_OWNER,
        partial(lower_dsl_bwd, api_type=_SM100_D128_RECOMPUTE),
        gqa=False,
        thd=False,
        thd_declared_totals=False,
        thd_ragged_offsets=False,
    )


def _sm100_d128_pair_spec() -> EngineSpec:
    from .d128_selection import PAIR_OWNER

    return explicit_engine(
        _sm100_d128_spec(),
        PAIR_OWNER,
        partial(lower_dsl_bwd, api_type=_SM100_D128_PAIR),
        sm_hi=107,
        sm_extra=frozenset(),
        sink=True,
        dsink=True,
        dsink_pass="always",
        thd=False,
        thd_declared_totals=False,
        thd_ragged_offsets=False,
    )


_SM90_HEAD_PAIRS = ((64, 64), (128, 128), (192, 128), (256, 256))


def _sm90_declaration_mismatch(facts: "ga.SdpaGraphFacts", version) -> Optional[str]:
    """The Hopper chain serves dense half-precision graphs: unmasked or causal in either alignment, MHA or an integral head ratio."""
    from cudnn.sdpa.layout import tma_dense_layout_ok

    from .d128_contract import validate_dense_bounds, validate_relay_launch, validate_signed_scale

    if (facts.d_qk, facts.d_v) not in _SM90_HEAD_PAIRS:
        return f"the SM90 backward chain serves (D_QK, D_V) in {_SM90_HEAD_PAIRS}; graph has ({facts.d_qk}, {facts.d_v})"
    if facts.thd or facts.padded:
        return "the SM90 backward chain serves dense graphs without padding masks"
    if facts.bottom_right and facts.s_q > facts.s_kv:
        return "unpadded bottom-right causal requires S_q <= S_kv"
    if facts.window_left is not None:
        return "the SM90 backward chain does not serve sliding windows"
    if facts.has_bias or facts.has_dropout:
        return "the SM90 backward chain serves graphs without bias or dropout"
    if facts.h_kv <= 0 or facts.h_q % facts.h_kv:
        return "the SM90 backward chain requires an integral head ratio"
    for name, dim, stride in facts.port_layouts:
        if not tma_dense_layout_ok(dim, stride):
            return f"the SM90 backward chain needs 16-byte outer pitches on {name}; got stride {tuple(stride)}"
    if version is None or cutedsl_too_old(version, floor=(4, 8, 0)):
        return f"the SM90 backward chain requires nvidia-cutlass-dsl >= 4.8.0; found {version}"
    try:
        validate_signed_scale(facts.d_qk**-0.5 if facts.scale is None else facts.scale)
        validate_dense_bounds(facts.b, facts.h_q, facts.s_q, facts.s_kv, None)
        validate_relay_launch(facts.b, facts.h_q)
    except ValueError as error:
        return "the SM90 backward chain: " + str(error)
    return None


def _sm90_spec() -> EngineSpec:
    """Hopper dense d64 / d128 / d192x128 backward: the key-owner kernel with the ordered dQ relay (cc 9.0 only).

    A deterministic request compiles the relay that orders the dQ adds per query tile; the default request adds them as
    staged. Offered by default behind the backend (``heuristics.TRAIL_ONLY_ROWS``).
    """
    return EngineSpec(
        name="sdpa_bwd_sm90",
        capabilities=Capabilities(
            sm_lo=90,
            sm_hi=90,
            d=frozenset({64, 128, 192, 256}),
            dqk_ge_dv=True,
            causal=True,
            bottom_right=True,
            deterministic=True,
            # Q/K/V/O/dO and the gradients in any B/H/S stride order with 16-byte pitches: TransformerEngine's packed
            # bs3hd / sb3hd / bs2hd views. The tensor maps take each port's strides; interleaved gradients share no address.
            layouts=frozenset({"bshd", "dense_flex"}),
            gqa=True,
            sink=True,
            dsink=True,
            dsink_pass="always",
            # Masks select after the exponential, so any finite scale (zero and negative included) is served.
            zero_scale=True,
            declaration_check=_sm90_declaration_mismatch,
        ),
        lower=partial(lower_dsl_bwd, api_type=_SM90),
    )


def _positive_scale_mismatch(facts: "ga.SdpaGraphFacts", row: str) -> Optional[str]:
    if facts.scale is not None and not (math.isfinite(facts.scale) and facts.scale > 0):
        return f"{row}: attn_scale must be finite and positive"
    return None


def _sm80_body_spec(name: str, sm_lo: int, sm_hi: int, parts: tuple, api_type: str) -> EngineSpec:
    """The SM80 two-subgroup body compiled for a later part, under that part's identity: the SM80 row's contract, up to
    D256 on its flavor tiles and above on the wide 16x16 geometry. It lists after the part's own rows."""
    from cudnn.sdpa.native_sm80 import graph_mismatch

    def part_and_graph_mismatch(facts: "ga.SdpaGraphFacts", version) -> Optional[str]:
        if facts.device_cc is None or tuple(facts.device_cc) not in parts:
            return f"{name} requires " + " or ".join(f"cc {major}.{minor}" for major, minor in parts)
        return graph_mismatch(facts, version)

    return EngineSpec(
        name=name,
        capabilities=replace(
            _sm80_spec().capabilities,
            sm_lo=sm_lo,
            sm_hi=sm_hi,
            sm_extra=frozenset(),
            implementation=name,
            select_implementation=None,
            delegated=frozenset(),
            declaration_check=part_and_graph_mismatch,
            dynamic_scale=False,  # a runtime attn_scale stays with the rows written for the part
        ),
        lower=partial(lower_dsl_bwd, api_type=api_type),
    )


def _sm90_two_subgroup_spec() -> EngineSpec:
    from .sm120_wide_contract import SM90_WIDE_PARTS

    return _sm80_body_spec("sdpa_bwd_sm90_f16_two_subgroup", 90, 90, SM90_WIDE_PARTS, _SM90_WIDE)


def _sm100_two_subgroup_spec() -> EngineSpec:
    from .sm120_wide_contract import SM100_WIDE_PARTS

    return _sm80_body_spec("sdpa_bwd_sm100_f16_two_subgroup", 100, _RUBIN[1], SM100_WIDE_PARTS, _SM100_WIDE576)


def _sm100_d128_fp8_declaration_mismatch(facts: "ga.SdpaGraphFacts", version) -> Optional[str]:
    reason = _positive_scale_mismatch(facts, "sdpa_bwd_sm100_d128_fp8")
    if reason is not None:
        return reason
    if facts.thd:
        from .prepared_sm100_d128_fp8 import thd_declaration_error

        return thd_declaration_error(facts.device_cc, facts.d_qk, facts.window_left, facts.causal, facts.dtype_o == cudnn.data_type.FP8_E4M3)
    if facts.window_left is not None and facts.d_qk != 64:
        return "the fp8 d128 row serves a sliding window at d64 only"
    on_pair = _sm100_q.d128_fp8_on_pair(facts.d_qk, facts.window_left, facts.deterministic)
    pair_serves = _sm100_q.d128_fp8_pair_serves_window(facts.window_left, facts.s_q, facts.s_kv)
    if not on_pair and not _sm100_d128_fp8_accumulation_serves(facts) and not pair_serves:
        return "FP16 gradients are not served on the grouped d64 route"
    if on_pair and not pair_serves:
        return "the fp8 pair serves a sliding window while every query row keeps a key (S_q <= S_kv + left offset)"
    return None


def _sm100_d128_fp8_accumulation_serves(facts: "ga.SdpaGraphFacts") -> bool:
    """The accumulation body's grouped D64 route stores no FP16 gradients."""
    return not (facts.d_qk == 64 and facts.h_q != facts.h_kv and facts.dtype_o == cudnn.data_type.HALF)


def _sm100_d128_fp8_implementations(facts: "ga.SdpaGraphFacts"):
    return _sm100_q.select_d128_fp8(facts, _sm100_d128_fp8_accumulation_serves(facts))


def _sm100_d128_fp8_spec() -> EngineSpec:
    return EngineSpec(
        name="sdpa_bwd_sm100_d128_fp8",
        capabilities=Capabilities(
            sm_lo=100,
            sm_hi=107,
            d=frozenset({64, 128}),
            dtypes=frozenset({cudnn.data_type.FP8_E4M3}),
            is_fp8=True,
            out_dtypes=frozenset({cudnn.data_type.FP8_E4M3, cudnn.data_type.HALF, cudnn.data_type.BFLOAT16}),
            amax_dgrad=True,
            gqa=True,
            causal=True,
            swa=True,
            compact_bshd=True,
            # Packed THD runs on the pair only (the accumulation body narrows it away).
            thd=True,
            thd_declared_totals=True,
            thd_ragged_offsets=True,
            layouts=frozenset({"bshd"}),
            deterministic=True,  # the pair only: the accumulation body declines it
            declaration_check=_sm100_d128_fp8_declaration_mismatch,
            select_implementation=_sm100_d128_fp8_implementations,
            delegated=frozenset({_sm100_q.D128_FP8_PAIR, _sm100_q.D128_FP8_ACCUMULATION}),
        ),
        lower=partial(lower_dsl_bwd_fp8, api_type=_SM100_D128_FP8),
    )


def _sm100_d128_fp8_pair_spec() -> EngineSpec:
    """The D128 FP8 row's unwindowed D128 graphs, every deterministic one (D64 and windowed included) and every packed THD
    one, on the FP8 dK/dV + dQ pair; each kernel owns its output tiles and the amax folds are maxima, so a deterministic
    request is served."""
    from .kernels.sm100.fp8_pair.host import lower

    lower_impl = partial(lower_dsl_bwd_fp8, api_type=_SM100_D128_FP8)
    return explicit_engine(
        _sm100_d128_fp8_spec(),
        _sm100_q.D128_FP8_PAIR,
        partial(lower, lower_impl=lower_impl),
        sm_hi=_RUBIN[1],
        split_ks=frozenset(_sm100_q.FP8_PAIR_SPLITS),
        knob_check=_sm100_q.fp8_pair_split_mismatch,
    )


def _sm100_d128_fp8_accumulation_spec() -> EngineSpec:
    """The D128 FP8 row's accumulation body: D64, windowed graphs, and its grouped GQA launch."""
    from .kernels.sm100.d128_fp8_accumulation.host import lower

    lower_impl = partial(lower_dsl_bwd_fp8, api_type=_SM100_D128_FP8)
    return explicit_engine(
        _sm100_d128_fp8_spec(),
        _sm100_q.D128_FP8_ACCUMULATION,
        partial(lower, lower_impl=lower_impl),
        deterministic=False,
        thd=False,
        thd_declared_totals=False,
        thd_ragged_offsets=False,
    )


def _sm100_d192_half_mismatch(facts: "ga.SdpaGraphFacts", version) -> Optional[str]:
    """The half THD extension does not widen the separate FP8 row."""
    if not facts.thd:
        return _sm100_d192_head_mismatch(facts, version)
    import re

    from .d128_contract import ACCUMULATION_CCS, validate_accumulation_scale
    from .d128_thd_contract import validate_bounds, validate_stats_span

    if (facts.d_qk, facts.d_v) != (192, 128) or facts.h_q != facts.h_kv:
        return "d192 THD requires MHA with exact (192, 128) head dimensions"
    if facts.device_cc not in ACCUMULATION_CCS:
        from .d128_contract import ACCUMULATION_PARTS

        return f"d192 THD requires {ACCUMULATION_PARTS}"
    match = re.match(r"^(\d+)\.(\d+)\.(\d+)", version[1]) if version and version[0] == "nvidia-cutlass-dsl" else None
    if match is None or tuple(map(int, match.groups())) < (4, 8, 0):
        return f"d192 THD requires nvidia-cutlass-dsl >= 4.8.0; found {version}"
    b, h, sq, sk = facts.b, facts.h_q, facts.s_q, facts.s_kv
    tq, tk = facts.max_total_seq_len_q, facts.max_total_seq_len_kv
    try:
        validate_accumulation_scale(192**-0.5 if facts.scale is None else facts.scale)
        if tq is None or tk is None:
            return "d192 THD requires positive declared packed capacities"
        validate_bounds(b, h, sq, sk, min(b * sq, tq), min(b * sk, tk), tq, tk, 192, 192)
    except ValueError as error:
        return str(error)
    if facts.stats_t is not None and tuple(facts.stats_t.get_dim()) == (b, h, sq, 1):
        stride = tuple(facts.stats_t.get_stride())
        if len(stride) != 4:
            return "d192 THD Stats strides must have rank 4"
        packing = ga.thd_stats_packing(stride[1], stride[2], h)
        if packing == "head_major" and stride[1] < tq:
            return "d192 THD Stats head stride must cover the physical Q-token capacity"
        if packing is not None:
            try:
                validate_stats_span(h, tq if packing == "token_major" else stride[1])
            except ValueError as error:
                return str(error)
    return None


def _sm100_d192_spec() -> EngineSpec:
    return EngineSpec(
        name="sdpa_bwd_sm100_d192",
        capabilities=Capabilities(
            sm_lo=100,
            sm_hi=106,
            sm_extra=frozenset({_THOR}),
            d=frozenset({128, 192}),
            dqk_ge_dv=True,
            declaration_check=_sm100_d192_half_mismatch,
            causal=True,
            compact_bshd=True,
            thd=True,
            thd_declared_totals=True,
            thd_ragged_offsets=True,
            layouts=frozenset({"bshd"}),
        ),
        lower=partial(lower_dsl_bwd, api_type=_SM100_D192),
    )


def _sm100_d192_fp8_spec() -> EngineSpec:
    from .kernels.sm100.fp8_pair.host import lower

    return EngineSpec(
        name=_sm100_q.D192_FP8,
        capabilities=Capabilities(
            implementation=_sm100_q.D192_FP8,
            sm_lo=100,
            sm_hi=_RUBIN[1],
            d=frozenset({128, 192}),
            dqk_ge_dv=True,
            declaration_check=_sm100_d192_fp8_head_mismatch,
            dtypes=frozenset({cudnn.data_type.FP8_E4M3}),
            is_fp8=True,
            out_dtypes=frozenset({cudnn.data_type.FP8_E4M3, cudnn.data_type.HALF, cudnn.data_type.BFLOAT16}),
            amax_dgrad=True,
            causal=True,
            deterministic=True,  # kernel pair: each kernel owns its output tiles, the amax folds are maxima
            compact_bshd=True,
            layouts=frozenset({"bshd"}),
        ),
        lower=partial(lower, lower_impl=partial(lower_dsl_bwd_fp8, api_type=_SM100_D192_FP8)),
    )


def _sm100_d256_fp8_mismatch(facts, version):
    from .d128_contract import validate_accumulation_scale, validate_dense_bounds
    from .d512_fp8_contract import launch_error

    if tuple(facts.device_cc) not in ((10, 0), (10, 3)):
        return f"D256 per-tensor FP8 on the D256 chain requires SM100 or SM103; got {facts.device_cc}"
    if facts.d_qk != facts.d_v:
        return "D256 per-tensor FP8 on the D256 chain requires D_QK == D_V"
    try:
        validate_dense_bounds(facts.b, facts.h_q, facts.s_q, facts.s_kv)
        validate_accumulation_scale(facts.d_qk**-0.5 if facts.scale is None else facts.scale)
    except ValueError as error:
        return str(error)
    return launch_error(facts.b, facts.h_q, facts.h_kv, facts.s_q, facts.s_kv, facts.d_qk)


def _sm100_d256_fp8_spec() -> EngineSpec:
    """D256 per-tensor FP8 on the warp-specialized D256 MXFP8 chain (dQ; fused dK/dV) in per-tensor mode.

    Served: uniform E4M3 or E5M2 payloads, or E4M3 payloads with an E5M2 dO (HYBRID: P rounds to E4M3, dS to E5M2);
    E4M3 / E5M2 / FP16 / BF16 gradients, optional amax outputs, MHA / GQA / MQA, any S_q / S_kv, dense and top-left causal,
    compact BSHD, deterministic (each kernel owns its output tiles). Declined: windows, bottom-right / band-widened masks,
    padding, THD, bias, sink; ``sdpa_bwd_d512_fp8`` serves those D256 graphs with uniform payloads.
    """
    from .kernels.sm100.d256_mxfp8.host import lower

    return EngineSpec(
        name=_sm100_q.D256_FP8,
        capabilities=Capabilities(
            implementation=_sm100_q.D256_FP8,
            sm_lo=100,
            sm_hi=103,
            d=frozenset({256}),
            declaration_check=_sm100_d256_fp8_mismatch,
            dtypes=frozenset({cudnn.data_type.FP8_E4M3, cudnn.data_type.FP8_E5M2}),
            is_fp8=True,
            out_dtypes=frozenset({cudnn.data_type.FP8_E4M3, cudnn.data_type.FP8_E5M2, cudnn.data_type.HALF, cudnn.data_type.BFLOAT16}),
            amax_dgrad=True,
            fp8_hybrid=True,
            causal=True,
            gqa=True,
            deterministic=True,
            compact_bshd=True,
            layouts=frozenset({"bshd"}),
        ),
        lower=partial(lower, lower_impl=partial(lower_dsl_bwd_fp8, api_type=_SM100_D256_FP8)),
    )


def _d512_quantized_declaration_mismatch(facts, version):
    from .d128_contract import validate_accumulation_scale, validate_dense_bounds
    from .d512_fp8_contract import environment_error, fp8_format_error, launch_error

    error = environment_error(facts.device_cc, version)
    if error is not None:
        return error
    if not facts.is_mxfp8:
        error = fp8_format_error(facts.device_cc, facts.d_qk, cudnn.data_type.FP8_E5M2 in (facts.dtype, facts.dtype_o))
        if error is not None:
            return error
    try:
        validate_dense_bounds(facts.b, facts.h_q, facts.s_q, facts.s_kv, facts.window_left)
        validate_accumulation_scale(facts.d_qk**-0.5 if facts.scale is None else facts.scale)
    except ValueError as error:
        return str(error)
    return launch_error(facts.b, facts.h_q, facts.h_kv, facts.s_q, facts.s_kv, facts.d_qk)


def _d512_fp8_spec() -> EngineSpec:
    from .kernels.sm100.d512_fp8 import contract
    from .kernels.sm100.d512_fp8.host import lower

    return EngineSpec(
        name=contract.NAME,
        capabilities=Capabilities(
            implementation=contract.NAME,
            sm_lo=100,
            sm_hi=107,
            d=frozenset({256, 512}),
            declaration_check=_d512_quantized_declaration_mismatch,
            dtypes=frozenset({cudnn.data_type.FP8_E4M3, cudnn.data_type.FP8_E5M2}),
            is_fp8=True,
            out_dtypes=frozenset({cudnn.data_type.FP8_E4M3, cudnn.data_type.FP8_E5M2, cudnn.data_type.HALF, cudnn.data_type.BFLOAT16}),
            amax_dgrad=True,
            causal=True,
            swa=True,
            gqa=True,
            deterministic=True,
            compact_bshd=True,
            layouts=frozenset({"bshd"}),
        ),
        lower=partial(lower, lower_impl=partial(lower_dsl_bwd_fp8, api_type=_D512_FP8)),
    )


def _d512_mxfp8_mismatch(facts, version):
    error = _d512_quantized_declaration_mismatch(facts, version)
    if error is not None:
        return error
    if facts.window_left is not None and facts.s_q > facts.s_kv + facts.window_left:
        return "D512 MXFP8 window requires every query row to keep a key"
    if facts.scale is not None and not (math.isfinite(facts.scale) and facts.scale > 0):
        return "D512 MXFP8 backward requires a finite positive attn_scale"
    return None


def _d512_mxfp8_spec() -> EngineSpec:
    from .kernels.sm100.d512_mxfp8 import contract
    from .kernels.sm100.d512_mxfp8.host import lower

    return EngineSpec(
        name=contract.NAME,
        capabilities=Capabilities(
            implementation=contract.NAME,
            sm_lo=100,
            sm_hi=107,
            d=frozenset({512}),
            dtypes=frozenset({cudnn.data_type.FP8_E4M3}),
            out_dtypes=frozenset({cudnn.data_type.HALF, cudnn.data_type.BFLOAT16}),
            is_mxfp8=True,
            causal=True,
            swa=True,
            gqa=True,
            deterministic=True,
            compact_bshd=True,
            layouts=frozenset({"bshd"}),
            tile_ms=frozenset({128}),
            tile_ns=frozenset({128}),
            declaration_check=_d512_mxfp8_mismatch,
            band=band.BandSupport(
                right=frozenset({band.RIGHT_UNBOUNDED, band.RIGHT_CAUSAL}),
                left=frozenset({band.LEFT_NONE, band.LEFT_WINDOW}),
                window_right=frozenset({band.RIGHT_CAUSAL}),
            ),
        ),
        lower=partial(lower, lower_impl=partial(lower_dsl_bwd_mxfp8, api_type=_D512_MXFP8)),
    )


def _sm120_fp8_mismatch(facts, version):
    from .sm120_fp8_contract import environment_error, validate_bounds

    error = environment_error(facts.device_cc, version)
    if error is not None:
        return error
    try:
        validate_bounds(facts.b, facts.h_q, facts.h_kv, facts.s_q, facts.s_kv, facts.d_qk, facts.d_v, facts.scale, facts.window_left)
    except ValueError as error:
        return str(error)
    return None


def _sm120_fp8_spec():
    from .kernels.sm120.fp8 import contract
    from .kernels.sm120.fp8.host import lower

    return EngineSpec(
        name=contract.NAME,
        capabilities=Capabilities(
            sm_lo=120,
            sm_hi=121,
            d=frozenset({512}),
            d_envelope=True,
            d_pad_multiple=8,
            dqk_ge_dv=True,
            declaration_check=_sm120_fp8_mismatch,
            dtypes=frozenset({cudnn.data_type.FP8_E4M3}),
            is_fp8=True,
            out_dtypes=frozenset({cudnn.data_type.FP8_E4M3, cudnn.data_type.HALF, cudnn.data_type.BFLOAT16}),
            amax_dgrad=True,
            causal=True,
            swa=True,
            gqa=True,
            deterministic=True,
            compact_bshd=True,
            layouts=frozenset({"bshd"}),
            implementation=contract.NAME,
        ),
        lower=partial(lower, lower_impl=partial(lower_dsl_bwd_fp8, api_type=_SM120_FP8)),
    )


def _sm120_mxfp8_spec():
    from .kernels.sm120.mxfp8 import contract
    from .kernels.sm120.mxfp8.host import lower

    return EngineSpec(
        name=contract.NAME,
        capabilities=Capabilities(
            sm_lo=120,
            sm_hi=121,
            d=frozenset({512}),
            d_envelope=True,
            d_pad_multiple=8,
            dqk_ge_dv=True,
            declaration_check=_sm120_fp8_mismatch,
            dtypes=frozenset({cudnn.data_type.FP8_E4M3}),
            is_mxfp8=True,
            amax_dgrad=True,
            out_dtypes=frozenset({cudnn.data_type.HALF, cudnn.data_type.BFLOAT16}),
            causal=True,
            swa=True,
            gqa=True,
            deterministic=True,
            compact_bshd=True,
            layouts=frozenset({"bshd"}),
            implementation=contract.NAME,
        ),
        lower=partial(lower, lower_impl=partial(lower_dsl_bwd_mxfp8, api_type=_SM120_MXFP8)),
    )


ENGINE_SPECS = (
    _sm120_spec(),
    _sm120_f16_fused_spec(),
    _sm120_f16_two_subgroup_spec(),
    _sm80_spec(),
    _sm80_f16_d64_spec(),
    _sm80_f16_two_subgroup_spec(),
    _sm100_spec(),
    _sm100_d512_role_split_spec(),
    _sm100_d512_two_by_two_spec(),
    _sm100_d128_mxfp8_spec(),  # BHSD-compact D=128 on cc 10.0 / 10.3; ahead of the MXFP8 kernel pair (BSHD) where both admit
    _sm100_mxfp8_spec(),
    _sm100_mxfp8_pair_spec(),
    _sm100_d256_mxfp8_spec(),
    _sm100_d192_spec(),
    _sm100_d192_fp8_spec(),
    _sm107_spec(),
    _sm107_d256_native_spec(),
    _sm107_d256_two_by_two_spec(),
    _sm107_fp8_spec(),
    _sm107_mxfp8_spec(),
    _sm100_d256_spec(),
    _sm107_d512_spec(),
    _sm100_d128_spec(),
    _sm100_d128_recompute_spec(),
    _sm100_d128_pair_spec(),
    _sm100_d128_accumulation_spec(),
    _sm100_d128_accumulation_two_cta_spec(),
    _sm90_spec(),
    _sm90_two_subgroup_spec(),
    _sm100_two_subgroup_spec(),
    _sm107_d192_spec(),
    _sm107_d256_envelope_spec(),
    _sm100_d128_fp8_spec(),
    _sm100_d128_fp8_pair_spec(),
    _sm100_d128_fp8_accumulation_spec(),
    _sm100_d256_fp8_spec(),  # ahead of the D256/D512 row where both admit; that row keeps windows and E5M2
    _d512_fp8_spec(),
    _d512_mxfp8_spec(),
    _sm120_fp8_spec(),
    _sm120_mxfp8_spec(),
    _sm89_spec(),
    _sm89_spec(d64=True),
)

__all__ = [
    "ENGINE_SPECS",
    "Capabilities",
    "EngineSpec",
    "SdpaBwdKnobs",
    "analyze_for",
    "engine_name",
    "explicit_engine",
    "legal_implementations",
    "mismatch",
    "policy_name",
]
