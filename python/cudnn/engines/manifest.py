# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The engines this version ships — the library's own static table.

No registration call: the library knows which engines it was built with, so
discovery is the library's job, and this table is the ONLY way a python engine
exists. An engine id decodes to a family and a slot here
(:func:`engine_for_id`), so nothing has to be registered for one to be named,
built, or replayed.

This module has ZERO imports of engine code (families are strings and ints), so
``import cudnn`` never pays an engine's import cost just to know the engine
exists.

Dispatch is two stages:

1. CLASSIFY (this file, microseconds). ``_ANCHOR_NODE_TO_FAMILY`` maps a node type to
   the one family that serves that kind of graph, so a graph has 0 or 1
   families and engines across families never compete. Arch range and per-engine
   maturity then say which of that family's engines are on offer.
2. The engine's own ``check_support()`` — imported only now — decides whether it
   can serve this particular graph.

Stage 1 is a NECESSARY condition, never the verdict. It deliberately does NOT
describe what an engine can do: that judgment lives in check_support(), and a
coarser copy of it here would be a second thing to maintain and a place to lie.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from typing import Any, Dict, Mapping, Optional, Tuple

from .engine_ids import (
    FAMILY_BLOCK,
    FROST_GEMM_ID_BASE,
    FROST_NORM_BWD_ID_BASE,
    FROST_NORM_FWD_ID_BASE,
    FROST_SDPA_BWD_ID_BASE,
    FROST_SDPA_FWD_ID_BASE,
    GDN2_ID_BASE,
    GDN_ID_BASE,
    GDP_ID_BASE,
    KDA_ID_BASE,
    FROST_CONV_FPROP_ID_BASE,
    FROST_CONV_WGRAD_ID_BASE,
    FROST_CONV_DGRAD_ID_BASE,
    MAMBA2_ID_BASE,
)

_LOG = logging.getLogger("cudnn.engines.manifest")

# Opt-in for engines that are not enabled by default yet. Read live so it can be
# toggled per process / test.
_ENABLE_ENV = "CUDNN_FRONTEND_ENABLE_FROST_ENGINES"


def opt_in_engines_enabled() -> bool:
    """Whether opt-in engines (``EngineSlot.opt_in``) are offered."""
    return os.environ.get(_ENABLE_ENV, "0").strip().lower() in ("1", "true", "yes", "on")


@dataclass(frozen=True)
class EngineSlot:
    """One engine's place in its family's id block.

    A shipped slot is fixed forever (an autotune result is (engine_id, knobs)):
    append the next free one, never reorder or reuse. ``opt_in`` is per engine
    so one implementation can graduate while a sibling matures; it lives here
    rather than on the engine class because the gate must answer without
    importing the engine.
    """

    slot: int
    opt_in: bool = False
    # Python-only op attributes (spec ``python_only_attrs``) that ONLY this slot serves.  A graph that
    # SETS one is offered the slot even while it is opt-in: the backend cannot lower such a graph and no
    # sibling serves it, so withholding the slot leaves the graph with no plan at all rather than with
    # the backend's.  Every other graph still sees the slot only under the opt-in flag.
    unlocked_by: Tuple[str, ...] = ()
    # A numerical-mode engine is offered only when the caller requests its contract.
    required_numeric_note: Optional[str] = None
    # create_execution_plan(engine_id, knobs) may name this slot for a graph of its own family while the
    # slot is opt-in and the opt-in flag is unset.  Naming an engine id is asking for that engine, so
    # nothing is served unasked: offered_ids() and engine_for_id() do not read this field, and the slot
    # stays out of the ranked list and every heuristic's proposals.  What the engine accepts is still its
    # own check_support().  Read in declared_pin_engine() only.
    pin_without_opt_in: bool = False


@dataclass(frozen=True)
class EngineFamily:
    """One family of in-tree engines, described without importing them.

    A family is a KIND OF GRAPH (roughly the backend's operation-graph mode, at
    a granularity of our choosing), not a group of engines that ship together.
    Every graph belongs to exactly one or to none, so engines within a family
    compete and engines across families never do. Two families may share an
    analyzer (SDPA forward and backward do); what is fixed is that a graph is
    never claimed by two.

    ``slots`` is the single source of every python engine id -- engines are
    handed theirs by :func:`instantiate` and declare none of their own.
    """

    engine_id: int  # first id of the FAMILY_BLOCK-wide block this family owns
    name: str
    module: str
    factory: str
    slots: Mapping[str, EngineSlot] = field(default_factory=dict)
    # ("module", "callable") producing this family's facts from a graph, or None
    # while a family still reads the graph inside its engines.
    analyzer: Optional[Tuple[str, str]] = None
    # ("module", "callable") ranking (engine_id, knobs) for this family, given
    # its facts and offered ids; a BACKEND marker in the list says where the
    # backend's own block goes (engines/heuristics). The family is the smallest
    # scope that can rank -- an engine cannot see its siblings. None falls back
    # to one default plan per accepting engine, ahead of the backend's.
    heuristics: Optional[Tuple[str, str]] = None
    # ("module", "callable") validating a graph of this family natively in
    # python -- ``validate_graph(graph) -> bool`` runs the family's version- and
    # arch-agnostic semantic rules with the classic error types and returns False
    # (having raised nothing) when the graph holds a node it does not cover, so
    # pygraph.validate() takes the classic eager C++ lowering instead. None means
    # the family has no native validator and always validates classically.
    validator: Optional[Tuple[str, str]] = None
    # ("module", "callable") naming ``backend_guard(graph, facts) -> Optional[str]``: a reason the cuDNN
    # backend must NOT be consulted for this graph at planning (a backend whose heuristics take the
    # process down on a contract a python engine serves). Planning records the reason as the backend's
    # decline and ranks the family's own proposals alone; a graph nothing serves then fails with that
    # reason instead of a dead process. None: the backend is always queried. Rare by contract: a
    # documented backend defect on a measured domain, never placement policy.
    backend_guard: Optional[Tuple[str, str]] = None
    # ("module", "callable") naming ``backend_engine_guard(graph, facts) -> Dict[int, str]``: backend engines
    # (global ids) that must not run this graph, each with the reason (an engine that returns a wrong result on
    # a measured domain). Planning drops their configs from the backend's list and an explicit pin of one is a
    # typed decline; the backend's other engines stay. None: no engine is excluded. Same contract as
    # backend_guard: a documented backend defect on a measured domain, never placement policy.
    backend_engine_guard: Optional[Tuple[str, str]] = None
    # ("module", "callable") naming ``backend_plan_guard(graph, facts, engine_id, knobs) -> Optional[str]``:
    # a correctness decline for one backend configuration. Knobs are the public vocabulary, including backend-
    # resolved defaults on explicit replay. The opaque BACKEND_HEURISTIC_ENGINE_ID sentinel may also be declined
    # when its unfiltered fallback cannot be made safe. This is a measured defect, never ranking policy.
    backend_plan_guard: Optional[Tuple[str, str]] = None
    # Skip analyzer/proposal imports and graph analysis when no slot can be offered.
    # Declare only when engines do not need cached facts while disabled and backend
    # guards do not consume those facts. Other families retain their existing hooks.
    skip_hooks_when_disabled: bool = False

    @property
    def id_end(self) -> int:
        return self.engine_id + FAMILY_BLOCK

    def owns(self, engine_id: int) -> bool:
        return self.engine_id <= engine_id < self.id_end

    def offered_ids(self, graph=None) -> Dict[str, int]:
        """``{engine name: engine id}`` for the engines on offer.

        Maturity only -- no arch range. Whether an engine suits a device is the
        engine's own check_support().  With ``graph``, an opt-in slot is also on
        offer when the graph sets one of its ``unlocked_by`` attributes.
        """
        enabled = opt_in_engines_enabled()
        set_attrs = _set_params(graph) if graph is not None else frozenset()
        requested = {note.name for kind, note, keep in getattr(graph, "_note_filters", ()) if kind == "numerical" and keep}
        return {
            name: self.engine_id + slot.slot
            for name, slot in self.slots.items()
            if (
                slot.required_numeric_note in requested
                if slot.required_numeric_note
                else enabled or not slot.opt_in or not set_attrs.isdisjoint(slot.unlocked_by)
            )
        }


def _set_params(graph) -> frozenset:
    """Names of the op parameters the graph's nodes hold with a non-None value -- what
    ``EngineSlot.unlocked_by`` is matched against.  Pure python IR, no engine import."""
    return frozenset(name for node in graph.nodes for name, value in (getattr(node, "params", None) or {}).items() if _param_is_set(value))


def _param_is_set(value) -> bool:
    # An integer 0 is an attribute's off value (``causal_exclude_own_block=0`` is plain causal); a bool is never 0-valued here.
    if value is None:
        return False
    if isinstance(value, int) and not isinstance(value, bool):
        return value != 0
    return True


# Node types that NAME a family -- not a list of what a family can serve.
# POINTWISE, REDUCTION, anything added tomorrow are absent on purpose and
# ignored when classifying, so `matmul + pointwise` is a gemm graph. Names, not
# enum members, so this file imports no engine code.
_ANCHOR_NODE_TO_FAMILY = {
    "ADALAYERNORM": "frost_norm_fwd",
    "ADALAYERNORM_BWD": "frost_norm_bwd",
    "LAYERNORM": "frost_norm_fwd",
    "RMSNORM": "frost_norm_fwd",
    "INSTANCENORM": "frost_norm_fwd",
    "BATCHNORM": "frost_norm_fwd",
    "LAYERNORM_BWD": "frost_norm_bwd",
    "RMSNORM_BWD": "frost_norm_bwd",
    "INSTANCENORM_BWD": "frost_norm_bwd",
    "BATCHNORM_BWD": "frost_norm_bwd",
    "MATMUL": "frost_gemm",
    "MATMUL_FP8": "frost_gemm",
    "MOE_GROUPED_MATMUL": "frost_gemm",
    "CONV_FPROP": "frost_conv_fprop",
    "CONV_WGRAD": "frost_conv_wgrad",
    "CONV_DGRAD": "frost_conv_dgrad",
    "SDPA": "frost_sdpa_fwd",
    "SDPA_FP8": "frost_sdpa_fwd",
    "SDPA_MXFP8": "frost_sdpa_fwd",
    "SDPA_BWD": "frost_sdpa_bwd",
    "SDPA_FP8_BWD": "frost_sdpa_bwd",
    "SDPA_MXFP8_BWD": "frost_sdpa_bwd",
    "GDN": "gdn",
    "GDN_BWD": "gdn",
    "GDN_SUMMARY": "gdn",
    "GDN_SUMMARY_BWD": "gdn",
    "KDA": "kda",
    "KDA_BWD": "kda",
    "KDA_SUMMARY": "kda",
    "KDA_SUMMARY_BWD": "kda",
    "GDN2": "gdn2",
    "GDN2_BWD": "gdn2",
    "GDN2_SUMMARY": "gdn2",
    "GDN2_SUMMARY_BWD": "gdn2",
    "GDP": "gdp",
    "GDP_BWD": "gdp",
    "GDP_SUMMARY": "gdp",
    "GDP_SUMMARY_BWD": "gdp",
    "MAMBA2": "mamba2",
    "MAMBA2_BWD": "mamba2",
    "MAMBA2_SUMMARY": "mamba2",
    "MAMBA2_SUMMARY_BWD": "mamba2",
}

# ---------------------------------------------------------------------------
# The manifest, one entry per family. Ids are pre-release (engine_ids.py), so
# blocks may still be re-cut; once shipped, a slot is fixed forever because an
# autotune result is (engine_id, knobs).
# ---------------------------------------------------------------------------
MANIFEST: Tuple[EngineFamily, ...] = (
    EngineFamily(
        GDN_ID_BASE,
        "gdn",
        "cudnn.linear_attention",
        "GdnEngines",
        slots={
            "gdn_frost": EngineSlot(0),
            "gdn_cutile": EngineSlot(1),
            "gdn_summary_frost": EngineSlot(2),
            "gdn_cake_det": EngineSlot(3, opt_in=True),
            "gdn_hopper_cuda": EngineSlot(4),
        },
        analyzer=("cudnn.linear_attention.graph_analyzer", "analyze"),
        # Ordering only, and only on Hopper: without it the slot-1 cuTile engine
        # wins every sm90 graph ahead of the dedicated sm90 engine at slot 4.
        heuristics=("cudnn.linear_attention.gdn_heuristics", "recommend"),
    ),
    EngineFamily(
        KDA_ID_BASE,
        "kda",
        "cudnn.linear_attention",
        "KdaEngines",
        # kda_cake declines in check_support unless the opt-in flag is set (its
        # forward numerics vs FLA are not reconciled yet); the slot itself is not
        # gated, since no LA family may withhold its only implementations.
        slots={
            "kda_frost": EngineSlot(0),
            "kda_cutile": EngineSlot(1),
            "kda_summary_frost": EngineSlot(2),
            "kda_cake": EngineSlot(3),
            "kda_hopper": EngineSlot(4),
            "kda_hopper_cuda": EngineSlot(5),
            "kda_cake_det": EngineSlot(6, opt_in=True),
            "kda_summary_hopper_cuda": EngineSlot(7),
            "kda_summary_hopper_scan": EngineSlot(8),
        },
        analyzer=("cudnn.linear_attention.graph_analyzer", "analyze"),
        # Ordering only, and only on Hopper: slot order is identity, not
        # preference, so without this the slot-1 cuTile engine wins every sm90
        # graph by default despite the two sm90 engines being faster there.
        heuristics=("cudnn.linear_attention.kda_heuristics", "recommend"),
    ),
    EngineFamily(
        GDN2_ID_BASE,
        "gdn2",
        "cudnn.linear_attention",
        "Gdn2Engines",
        slots={"gdn2_frost": EngineSlot(0), "gdn2_summary_frost": EngineSlot(1)},
        analyzer=("cudnn.linear_attention.graph_analyzer", "analyze"),
    ),
    EngineFamily(
        GDP_ID_BASE,
        "gdp",
        "cudnn.linear_attention",
        "GdpEngines",
        slots={"gdp_frost": EngineSlot(0), "gdp_summary_frost": EngineSlot(1), "gdp_step_frost": EngineSlot(2)},
        analyzer=("cudnn.linear_attention.graph_analyzer", "analyze"),
    ),
    EngineFamily(
        MAMBA2_ID_BASE,
        "mamba2",
        "cudnn.linear_attention",
        "Mamba2Engines",
        slots={"mamba2_frost": EngineSlot(0), "mamba2_summary_frost": EngineSlot(1)},
        analyzer=("cudnn.linear_attention.graph_analyzer", "analyze"),
    ),
    EngineFamily(
        FROST_GEMM_ID_BASE,
        "frost_gemm",
        "cudnn.gemm.frost.engine",
        "FrostGemmEngines",
        slots={
            "frost_gemm": EngineSlot(0, opt_in=True, pin_without_opt_in=True),
            "batch_invariant_gemm": EngineSlot(1, opt_in=True, required_numeric_note="BATCH_INVARIANT"),
        },
        # Facts + heuristics: the plan the engine would build, listed WITH its
        # tile config spelled as public knobs, so a recorded (engine_id, knobs)
        # pins the exact kernel (cudnn.gemm.frost.heuristics). One candidate for
        # now; widening the proposal set is a heuristics-only change.
        analyzer=("cudnn.gemm.frost.heuristics", "analyze_facts"),
        heuristics=("cudnn.gemm.frost.heuristics", "recommend"),
        validator=("cudnn._gemm_validate", "validate_graph"),
    ),
    EngineFamily(
        FROST_SDPA_FWD_ID_BASE,
        "frost_sdpa_fwd",
        "cudnn.sdpa.fwd.engine",
        "FrostSdpaFwdEngines",
        # Slots are FIXED FOREVER; append the next free one, never reorder.
        # RETIRED (never reuse):
        #   0 sm100_d128, 1 sm100_d256, 2 sm100_d512, 3 sm100_d128_mxfp8,
        #   4 sm100_d128_fp8, 6 sm100_d192_d128, 9 sm100_d192_d128_fp8,
        #   10 sm100_d192_d128_mxfp8
        slots={
            "sdpa_fwd_prefill_sm120": EngineSlot(5),
            "sdpa_fwd_prefill_sm120_fp8": EngineSlot(7),
            "sdpa_fwd_prefill_sm80": EngineSlot(8),
            "sdpa_fwd_prefill_sm100": EngineSlot(11),
            # Opt-in, except for a graph setting causal_exclude_own_block: this slot is its only server
            # (backend-unlowerable; the SM107/SM120 MXFP8 rows decline it), so that graph is offered it unasked.
            "sdpa_fwd_prefill_sm100_mxfp8": EngineSlot(12, opt_in=True, unlocked_by=("causal_exclude_own_block",)),
            "sdpa_fwd_prefill_sm100_fp8": EngineSlot(13),
            "sdpa_fwd_prefill_sm107_fp8": EngineSlot(14),
            "sdpa_fwd_prefill_sm107": EngineSlot(15),
            "sdpa_fwd_prefill_sm107_mxfp8": EngineSlot(16),
            # Slot 17 retired: SM90 recipes must replan onto the fixed bodies below; never reuse.
            "sdpa_fwd_sm90_d64_one_wg": EngineSlot(39),
            "sdpa_fwd_sm90_f16_three_wg": EngineSlot(40),
            "sdpa_fwd_sm90_d128_multi_q": EngineSlot(41),
            "sdpa_fwd_sm90_d192x128_multi_q": EngineSlot(79),
            # Per-tensor FP8 Q/K/V on the D128 multi-Q body (dense uniform lengths).
            "sdpa_fwd_sm90_d128_fp8": EngineSlot(82),
            # Per-tensor FP8 decode (swap-AB, up to 64 query rows per KV head; dense or paged K/V, split-KV).
            "sdpa_fwd_sm90_decode_fp8": EngineSlot(87),
            "sdpa_fwd_prefill_sm120_mxfp8": EngineSlot(18),
            "sdpa_fwd_sm100_d256_lookahead": EngineSlot(19),
            "sdpa_fwd_sm100_d256_swap_ab": EngineSlot(20),
            "sdpa_fwd_sm100_d512_role_split": EngineSlot(21),
            "sdpa_fwd_sm100_d512_2x2": EngineSlot(22),
            "sdpa_fwd_sm107_d512_role_split": EngineSlot(54),
            "sdpa_fwd_sm107_d512_2x2": EngineSlot(55),
            "sdpa_fwd_sm107_d192_multi_q": EngineSlot(56),
            "sdpa_fwd_sm107_d256_lookahead": EngineSlot(57),
            "sdpa_fwd_sm107_d256_swap_ab": EngineSlot(58),
            "sdpa_fwd_sm107_d128_multi_q": EngineSlot(59),
            "sdpa_fwd_sm107_small_batch_pair": EngineSlot(60),
            "sdpa_fwd_sm107_shared_single_q": EngineSlot(69),
            "sdpa_fwd_sm107_shared_d256_lookahead": EngineSlot(70),
            "sdpa_fwd_sm100_d512_fp8_role_split": EngineSlot(23),
            "sdpa_fwd_sm100_d256_fp8_single_q": EngineSlot(24),
            "sdpa_fwd_sm100_d256_mxfp8_single_q": EngineSlot(45),
            "sdpa_fwd_sm100_d128_mxfp8_multi_q": EngineSlot(50, unlocked_by=("causal_exclude_own_block",)),
            "sdpa_fwd_sm100_d192_mxfp8_multi_q": EngineSlot(51),
            "sdpa_fwd_sm100_d192_fp8_multi_q": EngineSlot(25),
            "sdpa_fwd_sm120_d512_paired": EngineSlot(26),
            "sdpa_fwd_sm100_d128_fp8_multi_q": EngineSlot(27),
            "sdpa_fwd_sm100_d128_fp8_dual_kv": EngineSlot(28),
            "sdpa_fwd_sm100_d128_fp8_swap_ab": EngineSlot(29),
            "sdpa_fwd_sm100_d192_multi_q": EngineSlot(31),
            "sdpa_fwd_sm100_d128_single_q": EngineSlot(32),
            "sdpa_fwd_sm120_d512_fp8_paired": EngineSlot(33),
            "sdpa_fwd_sm120_d512_mxfp8_paired": EngineSlot(34),
            "sdpa_fwd_sm100_d128_multi_q": EngineSlot(35),
            "sdpa_fwd_sm100_d64_quadrant": EngineSlot(36),
            "sdpa_fwd_sm120_d256_all_compute": EngineSlot(37),
            "sdpa_fwd_sm120_decode_key_group": EngineSlot(38),
            "sdpa_fwd_sm120_fp8_general": EngineSlot(42),
            "sdpa_fwd_sm120_mxfp8_general": EngineSlot(43),
            "sdpa_fwd_sm120_f16_general": EngineSlot(44),
            "sdpa_fwd_sm80_f16_k_prefetch": EngineSlot(46),
            "sdpa_fwd_sm80_d256_kv_prefetch": EngineSlot(47),
            "sdpa_fwd_sm80_wide_cooperative": EngineSlot(48),
            "sdpa_fwd_sm107_d512_fp8_role_split": EngineSlot(49),
            # Offered by default behind the backend (placement.TRAIL_ONLY_ROWS), unlike the opt-in MXFP8 row they split.
            "sdpa_fwd_sm100_d512_mxfp8_slice_recompute": EngineSlot(52),
            "sdpa_fwd_sm100_d512_mxfp8_retained_p": EngineSlot(53),
            "sdpa_fwd_sm107_d192_fp8_multi_q": EngineSlot(61),
            "sdpa_fwd_sm107_d256_fp8_single_q": EngineSlot(62),
            "sdpa_fwd_sm107_d128_fp8_multi_q": EngineSlot(63),
            "sdpa_fwd_sm107_d128_fp8_swap_ab": EngineSlot(64),
            "sdpa_fwd_sm107_d128_mxfp8_multi_q": EngineSlot(65),
            "sdpa_fwd_sm107_d192_mxfp8_multi_q": EngineSlot(66),
            "sdpa_fwd_sm107_d256_mxfp8_single_q": EngineSlot(67),
            "sdpa_fwd_sm107_d512_mxfp8_role_split": EngineSlot(68),
            # The batch-invariant class: offered only to a graph that requests the BATCH_INVARIANT numerical note.
            "sdpa_fwd_sm90_bi": EngineSlot(71, opt_in=True, required_numeric_note="BATCH_INVARIANT"),
            "sdpa_fwd_sm100_bi": EngineSlot(72, opt_in=True, required_numeric_note="BATCH_INVARIANT"),
            "sdpa_fwd_sm100_bi_swap": EngineSlot(73, opt_in=True, required_numeric_note="BATCH_INVARIANT"),
            "sdpa_fwd_sm100_bi_lookahead": EngineSlot(74, opt_in=True, required_numeric_note="BATCH_INVARIANT"),
            "sdpa_fwd_sm107_bi": EngineSlot(77, opt_in=True, required_numeric_note="BATCH_INVARIANT"),
            "sdpa_fwd_sm100_bi_quad": EngineSlot(78, opt_in=True, required_numeric_note="BATCH_INVARIANT"),
            "sdpa_fwd_sm120_bi": EngineSlot(80, opt_in=True, required_numeric_note="BATCH_INVARIANT"),
            "sdpa_fwd_sm100_bi_multi_q": EngineSlot(83, opt_in=True, required_numeric_note="BATCH_INVARIANT"),
            "sdpa_fwd_sm107_bi_lookahead": EngineSlot(84, opt_in=True, required_numeric_note="BATCH_INVARIANT"),
            "sdpa_fwd_sm107_bi_swap": EngineSlot(85, opt_in=True, required_numeric_note="BATCH_INVARIANT"),
            "sdpa_fwd_sm107_bi_quad": EngineSlot(86, opt_in=True, required_numeric_note="BATCH_INVARIANT"),
            # Rubin half D64/D128 decode on the SM100 swap-AB body's 128-wide rendering.
            "sdpa_fwd_sm107_shared_swap_ab": EngineSlot(88),
            # The SM80 half bodies compiled for a later part; it lists after the rows written for that part.
            "sdpa_fwd_prefill_sm80_later_parts": EngineSlot(81),
        },
        analyzer=("cudnn.sdpa.graph_analyzer", "analyze"),
        heuristics=("cudnn.sdpa.fwd.heuristics", "propose"),
        validator=("cudnn._sdpa_validate", "validate_graph"),
        backend_guard=("cudnn.sdpa.fwd.backend_guard", "backend_guard"),
        backend_engine_guard=("cudnn.sdpa.fwd.backend_guard", "backend_engine_guard"),
        backend_plan_guard=("cudnn.sdpa.fwd.backend_guard", "backend_plan_guard"),
    ),
    EngineFamily(
        FROST_SDPA_BWD_ID_BASE,
        "frost_sdpa_bwd",
        "cudnn.sdpa.bwd.engine",
        "FrostSdpaBwdEngines",
        slots={
            "sdpa_bwd_sm120": EngineSlot(0),
            "sdpa_bwd_sm80": EngineSlot(1),
            "sdpa_bwd_sm100": EngineSlot(2),
            "sdpa_bwd_sm100_mxfp8": EngineSlot(3, opt_in=True),
            "sdpa_bwd_sm107": EngineSlot(4),
            "sdpa_bwd_sm107_fp8": EngineSlot(5),
            "sdpa_bwd_sm107_mxfp8": EngineSlot(6),
            "sdpa_bwd_sm100_d256": EngineSlot(7),
            "sdpa_bwd_sm107_d512": EngineSlot(8),
            "sdpa_bwd_sm100_d128": EngineSlot(9),
            "sdpa_bwd_sm107_d192": EngineSlot(10),
            "sdpa_bwd_sm100_d128_fp8": EngineSlot(11, opt_in=True),
            "sdpa_bwd_sm100_d192": EngineSlot(12, opt_in=True),
            "sdpa_bwd_sm100_d192_fp8": EngineSlot(13),
            "sdpa_bwd_d512_fp8": EngineSlot(14),
            "sdpa_bwd_d512_mxfp8": EngineSlot(15),
            "sdpa_bwd_sm120_fp8": EngineSlot(16),
            "sdpa_bwd_sm120_mxfp8": EngineSlot(17),
            "sdpa_bwd_sm120_f16_fused": EngineSlot(18),
            "sdpa_bwd_sm80_f16_d64": EngineSlot(19),
            "sdpa_bwd_sm80_f16_two_subgroup": EngineSlot(20),
            "sdpa_bwd_sm120_f16_two_subgroup": EngineSlot(21),
            "sdpa_bwd_sm100_d128_fp8_pair": EngineSlot(22),
            "sdpa_bwd_sm100_d128_fp8_accumulation": EngineSlot(23),
            "sdpa_bwd_sm100_mxfp8_pair": EngineSlot(24),
            "sdpa_bwd_sm100_d256_mxfp8": EngineSlot(25),
            "sdpa_bwd_sm100_d512_role_split": EngineSlot(26),
            "sdpa_bwd_sm100_d512_2x2": EngineSlot(27, opt_in=True),
            "sdpa_bwd_sm100_d128_recompute": EngineSlot(28),
            "sdpa_bwd_sm100_d128_pair": EngineSlot(29),
            "sdpa_bwd_sm100_d128_accumulation": EngineSlot(30),
            "sdpa_bwd_sm100_d128_accumulation_2cta": EngineSlot(31),
            "sdpa_bwd_sm107_d256_f16_4x1": EngineSlot(32),
            "sdpa_bwd_sm107_d256_f16_2x2": EngineSlot(33, opt_in=True),
            "sdpa_bwd_sm90": EngineSlot(34),
            "sdpa_bwd_sm89": EngineSlot(35),
            "sdpa_bwd_sm89_f16_d64": EngineSlot(36),
            "sdpa_bwd_sm100_d128_mxfp8": EngineSlot(37, opt_in=True),
            "sdpa_bwd_sm107_d256_envelope": EngineSlot(38),
            "sdpa_bwd_sm90_f16_two_subgroup": EngineSlot(39),
            "sdpa_bwd_sm100_f16_two_subgroup": EngineSlot(40),
            "sdpa_bwd_sm100_d256_fp8": EngineSlot(41),
        },
        analyzer=("cudnn.sdpa.graph_analyzer", "analyze"),
        # One entry per eligible row, WITH the tiles the lowering would pick
        # (cudnn.sdpa.bwd.heuristics), so the record pins the kernel.
        heuristics=("cudnn.sdpa.bwd.heuristics", "propose"),
        validator=("cudnn._sdpa_validate", "validate_graph"),
        backend_engine_guard=("cudnn.sdpa.bwd.backend_guard", "backend_engine_guard"),
    ),
    EngineFamily(
        FROST_CONV_FPROP_ID_BASE,
        "frost_conv_fprop",
        "cudnn.conv.frost.fprop_engine",
        "FrostConvFpropEngines",
        slots={
            "frost_conv_fprop": EngineSlot(0, opt_in=True),
            "conv_depthwise": EngineSlot(1, opt_in=True),
            "conv_small_dense": EngineSlot(2, opt_in=True),
            "conv_low_channel": EngineSlot(3, opt_in=True),
        },
        analyzer=("cudnn.conv.frost.fprop_heuristics", "analyze_facts"),
        heuristics=("cudnn.conv.frost.fprop_heuristics", "propose"),
        skip_hooks_when_disabled=True,
    ),
    EngineFamily(
        FROST_CONV_WGRAD_ID_BASE,
        "frost_conv_wgrad",
        "cudnn.conv.frost.wgrad_engine",
        "FrostConvWgradEngines",
        slots={"frost_conv_wgrad": EngineSlot(0, opt_in=True)},
        analyzer=("cudnn.conv.frost.wgrad_heuristics", "analyze_facts"),
        heuristics=("cudnn.conv.frost.wgrad_heuristics", "propose"),
    ),
    EngineFamily(
        FROST_CONV_DGRAD_ID_BASE,
        "frost_conv_dgrad",
        "cudnn.conv.frost.dgrad_engine",
        "FrostConvDgradEngines",
        slots={"frost_conv_dgrad": EngineSlot(0, opt_in=True)},
        analyzer=("cudnn.conv.frost.dgrad_heuristics", "analyze_facts"),
        heuristics=("cudnn.conv.frost.dgrad_heuristics", "propose"),
    ),
    EngineFamily(
        FROST_NORM_FWD_ID_BASE,
        "frost_norm_fwd",
        "cudnn.norm.fprop.engine",
        "FrostNormFwdEngines",
        # Slots are FIXED FOREVER; append the next free one, never reorder.
        slots={
            "norm_fprop_sm100": EngineSlot(0),
            "norm_fprop_sm90": EngineSlot(1, opt_in=True),
            "batch_invariant_rmsnorm": EngineSlot(2, opt_in=True, required_numeric_note="BATCH_INVARIANT"),
        },
        analyzer=("cudnn.norm.graph_analyzer", "analyze"),
        validator=("cudnn._norm_validate", "validate_graph"),
        heuristics=("cudnn.norm.heuristics", "propose"),
    ),
    EngineFamily(
        FROST_NORM_BWD_ID_BASE,
        "frost_norm_bwd",
        "cudnn.norm.bprop.engine",
        "FrostNormBwdEngines",
        slots={"norm_bprop_sm100": EngineSlot(0), "norm_bprop_sm90": EngineSlot(1, opt_in=True)},
        analyzer=("cudnn.norm.graph_analyzer", "analyze"),
        validator=("cudnn._norm_validate", "validate_graph"),
        heuristics=("cudnn.norm.heuristics", "propose"),
    ),
)


_INSTANCES: Dict[int, Any] = {}


def graph_node_types(graph) -> frozenset:
    """The graph's node-type names — the classification key. Pure python IR."""
    return frozenset(node.node_type.name for node in graph.nodes)


def offered_engine_id(name: str) -> Optional[int]:
    """The id engine ``name`` is offered under without a graph (an opt-in slot only when enabled), or None."""
    for family in MANIFEST:
        engine_id = family.offered_ids().get(name)
        if engine_id is not None:
            return engine_id
    return None


def family_for(graph) -> Optional[EngineFamily]:
    """The one family this graph belongs to, or None.

    A pure property of the graph: no ``sm``, no environment. Availability is a
    separate question (``EngineFamily.offered_ids``). Naming two families (a
    matmul and an sdpa together) means neither, and the backend is the only
    candidate.

    Does NOT decide coverage: an unlisted node type is ignored, so
    ``matmul -> reshape`` still classifies as gemm and the analyzer declines it.
    """
    named = {_ANCHOR_NODE_TO_FAMILY[n] for n in graph_node_types(graph) if n in _ANCHOR_NODE_TO_FAMILY}
    if len(named) != 1:
        return None
    name = named.pop()  # once: a generator would re-pop on every iteration
    return next(f for f in MANIFEST if f.name == name)


def _resolve(family: EngineFamily, ref: Optional[Tuple[str, str]], what: str):
    """Import a ("module", "callable") declaration, or None when absent.

    Importing is the caller's decision, not this module's: keeping these
    declarations pairs of strings is what lets the coarse key stay import-free.
    A missing optional dependency makes the hook absent, not the graph
    unplannable -- importing one pulls in its package (cudnn.sdpa.__init__ ->
    cuda.bindings, cutlass), so without this a planning call raises instead of
    falling back to the backend.
    """
    if ref is None:
        return None
    import importlib

    module, attr = ref
    try:
        return getattr(importlib.import_module(module), attr)
    except ImportError as exc:
        _LOG.info("%s for %s is unavailable in this environment: %s", what, family.name, exc)
        return None


def _skip_disabled_hooks(family: EngineFamily) -> bool:
    # Resolvers have no graph: an unlocked_by attribute could still offer a slot.
    return family.skip_hooks_when_disabled and not family.offered_ids() and not any(slot.unlocked_by for slot in family.slots.values())


def resolve_heuristics(family: EngineFamily):
    """The family's proposal callable, or None when it declares none.

    The contract is ``recommend(kind, facts, offered) -> [PlanConfig]``; the
    list may hold the ``BACKEND`` marker once to say where the backend's own
    block goes (ours first when absent). Mode blocks, the delegating entry and
    dedup happen once for every family in ``engines/heuristics._assemble``.
    """
    if _skip_disabled_hooks(family):
        return None
    return _resolve(family, family.heuristics, "heuristics")


def _no_facts(graph):
    """Keep declared analyzers callable without reading a disabled family's graph."""
    return None


def resolve_analyzer(family: EngineFamily):
    """The family's facts callable, or None when it declares no analyzer.

    Planning resolves it and attaches the record to the frozen graph; the
    family's heuristics and engines then read that same record back.
    """
    if _skip_disabled_hooks(family):
        return _no_facts
    return _resolve(family, family.analyzer, "analyzer")


def resolve_validator(family: EngineFamily):
    """The family's python-native graph validator, or None (see EngineFamily.validator)."""

    return _resolve(family, family.validator, "validator")


def resolve_backend_guard(family: EngineFamily):
    """The family's backend-query guard, or None (see EngineFamily.backend_guard)."""

    return _resolve(family, family.backend_guard, "backend_guard")


def resolve_backend_engine_guard(family: EngineFamily):
    """The family's backend-engine guard, or None (see EngineFamily.backend_engine_guard)."""

    return _resolve(family, family.backend_engine_guard, "backend_engine_guard")


def resolve_backend_plan_guard(family: EngineFamily):
    """The family's backend-plan correctness guard, or None."""

    return _resolve(family, family.backend_plan_guard, "backend_plan_guard")


def instantiate(family: EngineFamily, ids: Dict[str, int]):
    """Import the family's module and build the engines named in ``ids``.

    The factory is HANDED the ids its engines are to use. Engines do not carry
    an id of their own, so one cannot claim a number the manifest did not give
    it, and a gated engine is simply absent from ``ids`` rather than built and
    filtered afterwards.

    A MISSING dependency (the CuTe DSL is not installed) makes the family absent
    — a supported configuration, logged at info. Anything else is a bug in the
    engine and is logged at WARNING with its traceback: an engine that quietly
    vanishes from every plan list is the failure mode this design exists to
    remove, so it must be loud even though planning continues without it.
    """
    key = (family.engine_id, tuple(sorted(ids.items())))
    cached = _INSTANCES.get(key)
    if cached is not None:
        return cached
    import importlib

    try:
        module = importlib.import_module(family.module)
        made = getattr(module, family.factory)(dict(ids))
    except ImportError as exc:
        _LOG.info("family %s is unavailable in this environment: %s", family.name, exc)
        made = []
    except Exception:  # noqa: BLE001 — never let one bad family take down planning
        _LOG.warning("family %s failed to load and will not be offered", family.name, exc_info=True)
        made = []
    engines = list(made) if isinstance(made, (list, tuple)) else [made]
    for engine in engines:
        if engine.engine_id != ids.get(engine.name):
            raise ValueError(f"engine {engine.name!r} answers for id {engine.engine_id}, not the {ids.get(engine.name)} the manifest assigned it")
    _INSTANCES[key] = engines
    return engines


def engines_for(graph):
    """Every in-tree engine of the graph's family, in candidate order."""
    family = family_for(graph)
    if family is None:
        return []
    ids = family.offered_ids(graph)  # availability is a separate question from kind
    return list(instantiate(family, ids)) if ids else []


def engine_for_id(engine_id: int, graph=None):
    """The engine that owns ``engine_id``, or None.

    An engine id is fully decodable from this table: the family owning the id
    block, then the slot within it. Nothing has to be registered first, which is
    what lets create_execution_plan() replay an autotune result on a fresh graph
    -- including an engine that is not a candidate for THAT graph, where the
    replay is a deliberate pin rather than a routing decision.  ``graph`` (the
    graph being pinned) lets a slot it unlocks be pinned without the opt-in.
    """
    for family in MANIFEST:
        if not family.owns(engine_id):
            continue
        ids = family.offered_ids(graph)
        if engine_id not in ids.values():
            return None  # a real slot, but gated off in this process
        return next((e for e in instantiate(family, ids) if e.engine_id == engine_id), None)
    return None


def declared_pin_engine(engine_id: int, graph):
    """The engine an explicit plan may name on ``graph`` while its slot is gated off, or None.

    The one reader of ``EngineSlot.pin_without_opt_in``.  It answers from this table alone and imports
    the family's module only for an id it resolves: the id's slot declares the pin, ``graph`` belongs to
    that slot's family, the graph selects no numerical note (a note names its own engine), and the id is
    not on offer already (the caller's ordinary lookup then serves it).  Any other request gets None and
    is answered as if the field did not exist.
    """
    for family in MANIFEST:
        if not family.owns(engine_id):
            continue
        name = next((n for n, slot in family.slots.items() if slot.pin_without_opt_in and family.engine_id + slot.slot == engine_id), None)
        if name is None or graph is None or family_for(graph) is not family:
            return None
        if any(kind == "numerical" and keep for kind, _note, keep in getattr(graph, "_note_filters", ())):
            return None
        if engine_id in family.offered_ids(graph).values():
            return None
        return next((e for e in instantiate(family, {name: engine_id}) if e.engine_id == engine_id), None)
    return None
