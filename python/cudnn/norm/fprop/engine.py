# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""BaseEngine wrapper for the sm_100 norm-forward engines.

The manifest (``cudnn/engines/manifest.py``) names :func:`FrostNormFwdEngines`; this
module is the thin adapter between that framework and the capability/lowering
logic in :mod:`cudnn.norm.fprop.engines`. The split mirrors
``cudnn.sdpa.fprop.engine` / `.engines``: specs and capabilities there,
plan/engine protocol here.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, List, Optional

from cudnn import behavior_note
from cudnn.engines.base import BaseEngine, CompiledPlan, ExecutionContext, PlanConfig
from cudnn.frost.device import current_device

if TYPE_CHECKING:
    from cudnn.norm.fprop.engines import EngineSpec


class _FrostNormPlan(CompiledPlan):
    """Wraps the closure returned by the lowering: it takes the variant pack and
    performs the launch, so there is no workspace and nothing to stage."""

    def __init__(self, name: str, run):
        self._name = name
        self._run = run
        self._device = current_device()  # built inside the graph's device scope: the plan's GPU
        # The lowering sizes its scratch at build time; 0 means the kernels this
        # graph routes to carve nothing, which is most of them.
        self._ws_bytes = int(getattr(run, "workspace_bytes", 0) or 0)

    def get_workspace_size(self) -> int:
        return self._ws_bytes

    def execute(self, graph, variant_pack, ctx: ExecutionContext) -> None:
        from cudnn.norm.utils import Workspace, on_stream

        # Both the kernel launches and the output copies follow torch's current
        # stream, so the handle's stream has to be made current for the whole
        # call -- see on_stream().
        ws = Workspace(getattr(ctx, "workspace", None), device=self._device) if self._ws_bytes else None
        with on_stream(getattr(ctx, "stream", None), self._device):
            self._run(variant_pack, ws)


class FrostNormFwdEngine(BaseEngine):
    """One shipped norm-forward engine spec, bound to its manifest id."""

    behavior_notes = (behavior_note.RUNTIME_COMPILATION,)  # JIT-compiled at build_plans()

    def __init__(self, spec: "EngineSpec", engine_id: int):
        super().__init__()
        self._spec = spec
        self.name = spec.name
        self.engine_id = engine_id

    def _decline_reason(self, graph, knobs) -> Optional[str]:
        from cudnn.norm.fprop.engines import analyze_for, mismatch

        from cudnn.frost.buffers import cutedsl_arch_requirement_error, cutedsl_compiler_requirement_error, cutedsl_primitives_error, cutedsl_requirement_error

        # Rule 7: decline at CHECK time, not when lowering imports the kernels.
        error = cutedsl_requirement_error(self.name)
        if error is not None:
            return error
        facts = analyze_for(graph)
        if facts is None:
            return "graph is not a single norm node this engine serves"
        if facts.invalid:
            return facts.invalid
        if facts.scale_t is None:
            # A norm with no affine at all is legal upstream: the normalization axes
            # come from the MEAN / INV_VARIANCE dims instead of from scale's. These
            # kernels take the axes FROM scale and read gamma per channel, so there is
            # nothing to infer them from here and nothing to read -- and synthesising
            # a unit gamma would allocate inside execute (Rule 1). Let an engine that
            # serves it natively have the graph.
            return "a norm without a scale input is not served"
        if not facts.uniform_dtype and not facts.extended_affine and not facts.quantize_nodes:
            # These kernels read scale/bias/DY at the I/O dtype; a mixed-precision
            # graph would be read wrong rather than merely be slow.
            return "scale/bias/DY must share the input dtype; mixed-precision parameters are not supported"

        reason = mismatch(self._spec.capabilities, facts, knobs)
        if reason is not None:
            return reason
        # Last, because it imports the DSL (~1 s): only reached when the engine
        # would otherwise accept, where lowering is about to import it anyway.
        return cutedsl_arch_requirement_error(facts.device_cc) or cutedsl_compiler_requirement_error(facts.device_cc) or cutedsl_primitives_error(self.name)

    def check_support(self, graph) -> None:
        reason = self._decline_reason(graph, None)
        if reason is not None:
            raise NotImplementedError(f"{self.name}: {reason}")

    def build_plan(self, graph, plan: PlanConfig, ctx: ExecutionContext = None) -> CompiledPlan:
        from cudnn.norm.fprop.engines import build

        knobs = getattr(plan, "knobs", None)
        reason = self._decline_reason(graph, knobs)
        if reason is not None:
            raise NotImplementedError(f"{self.name}: {reason}")
        try:
            return _FrostNormPlan(self.name, build(self._spec, graph, knobs))
        except NotImplementedError:
            raise
        except Exception as exc:
            raise NotImplementedError(f"{self.name}: {exc}") from exc


def FrostNormFwdEngines(ids) -> List[FrostNormFwdEngine]:
    """The norm-forward engines the manifest asked for, in ENGINE_SPECS order.

    ``ids`` is ``{name: engine_id}`` from engines/manifest.py -- the single
    source of engine ids. A spec absent from it is one the manifest is not
    offering, so it is simply not built.
    """
    from .engines import ENGINE_SPECS

    engines = [FrostNormFwdEngine(spec, ids[spec.name]) for spec in ENGINE_SPECS if spec.name in ids]
    if "batch_invariant_rmsnorm" in ids:
        from ..batch_invariant.engine import BatchInvariantRmsNormEngine

        engine = BatchInvariantRmsNormEngine()
        engine.engine_id = ids[engine.name]
        engines.append(engine)
    return engines
