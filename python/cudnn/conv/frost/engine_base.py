# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The shared, fixed-declaration convolution engine lifecycle.

A family supplies a selector, its native SM envelope, and compile(facts,
config, layout). Compilation imports kernels only after support checks and
uses frost.compiled_cache with declaration/configuration keys. It returns a
launch(operands, workspace, stream) callable; that callable owns no CUDA
allocation or cuDNN handle. Nothing is registered by importing this module.
"""

from __future__ import annotations

from dataclasses import replace

import cudnn

from cudnn.datatypes import _cudnn_to_frost_dtype_name
from cudnn.engines.base import BaseEngine, CompiledPlan, require_stream
from cudnn.frost import buffers
from cudnn.frost.device import compute_capability, current_device
from cudnn.frost.workspace import Workspace, WorkspaceLayout

from .configs import Config
from .fprop_heuristics import analyze_facts as analyze
from .family_analyzer import Conv2dAnalysis


def _require_runtime(name, cc=None):
    error = buffers.cutedsl_requirement_error(name)
    if error:
        raise NotImplementedError(error)
    if not buffers.cutedsl_state()[0]:
        floor = ".".join(str(part) for part in buffers.CUTEDSL_MIN_VERSION)
        raise NotImplementedError(f"{name} requires nvidia-cutlass-dsl >= {floor}; package is not installed")
    if cc is not None:
        error = buffers.cutedsl_arch_requirement_error(cc)
        if error:
            raise NotImplementedError(f"{name}: {error}")


def _pointer_device(ptr, expected, owner):
    """Unknown raw-address provenance still must be CUDA storage on this GPU."""
    from cuda.bindings import runtime

    err, attrs = runtime.cudaPointerGetAttributes(ptr)
    if int(err) != 0:
        raise ValueError(f"{owner}: pointer does not address CUDA storage")
    if attrs.type != runtime.cudaMemoryType.cudaMemoryTypeDevice or attrs.device != expected:
        raise ValueError(f"{owner}: buffer must be CUDA device storage on cuda:{expected}")


def _prepare_graph(graph):
    """Finish layout inference before memoizing any family declaration facts."""
    if not graph._cpp_bog_done:
        if not graph._is_validated:
            graph.validate()
        if graph._backend_declined is None:
            # Use the same guarded preparation as automatic planning: a backend
            # lowering failure is its decline, not the family's support verdict.
            graph._finalize_backend_layout()
    cached = graph._facts.get(analyze)
    if isinstance(cached, Conv2dAnalysis) and cached.backend_layout_finalized != graph._cpp_bog_done:
        # Public BOG building or a backend pin may have inferred the layout
        # after the 2D reader cached provisional declarations. Compare the
        # snapshot's state, regardless of who performed the inference.
        graph._facts.pop(analyze, None)


def _binding_metadata(tensor):
    dtype = _cudnn_to_frost_dtype_name(tensor.data_type)
    itemsize = buffers.DTYPE_ITEMSIZE.get(dtype)
    if itemsize is None:
        raise NotImplementedError(f"{tensor.name}: unsupported binding dtype {tensor.data_type}")
    span = itemsize * (1 + sum((extent - 1) * stride for extent, stride in zip(tensor.dim, tensor.stride)))
    return dtype, itemsize, span


class ConvFamilyEngine(BaseEngine):
    """Base for later convolution families; has no production variants or id."""

    name = "conv_family"
    supported_sms = ()
    selector = None
    behavior_notes = (cudnn.behavior_note.RUNTIME_COMPILATION,)

    def _support(self, graph, device):
        # Version checks precede even graph reading and all kernel imports.
        _require_runtime(self.name)
        cc = compute_capability(device)
        _require_runtime(self.name, cc)
        if cc[0] * 10 + cc[1] not in self.supported_sms:
            raise NotImplementedError(f"{self.name}: unsupported SM{cc[0] * 10 + cc[1]}")
        if graph._cpp_graph_kwargs.get("is_override_shape_enabled", False):
            raise NotImplementedError(f"{self.name}: fixed-declaration engine does not serve shape override workloads")
        _prepare_graph(graph)
        analysis = graph._facts_for(analyze)
        if not isinstance(analysis, Conv2dAnalysis):
            raise NotImplementedError(f"{self.name}: requires a rank-4 convolution")
        facts = analysis.require_2d()
        for tensor in facts.bindings:
            _binding_metadata(tensor)
        if facts.device_cc != cc:
            # An execute-supplied handle can select a different build target.
            # Reuse the declaration facts, resolving only this target field.
            facts = replace(facts, device_cc=cc)
        if self.selector is None:
            raise NotImplementedError(f"{self.name}: no family configurations are available")
        return facts

    def check_support(self, graph):
        _require_runtime(self.name)
        device = current_device()
        facts = self._support(graph, device)
        try:
            self.selector.default(facts)
        except ValueError as exc:
            raise NotImplementedError(f"{self.name}: {exc}") from None

    def knobs_to_public(self, knobs):
        return {} if knobs is None else self.selector.schema.to_knobs(knobs)

    def knobs_from_public(self, public):
        return self.selector.schema.from_knobs(public) if public else None

    def build_plan(self, graph, plan, ctx=None):
        _require_runtime(self.name)
        if plan.engine_id != self.engine_id:
            raise ValueError(f"{self.name}: plan belongs to a different engine")
        device = current_device()
        facts = self._support(graph, device)
        config = plan.knobs
        if config is None or isinstance(config, dict) and not config:
            config = None
        elif not isinstance(config, Config):
            config = self.selector.schema.from_knobs(config)
        if config is not None:
            # Malformed assignments remain caller errors. A well-formed
            # pin that is illegal on this build target is a routing decline.
            config = self.selector.schema.validate(config)
        try:
            config = self.selector.default(facts) if config is None else self.selector.validate(facts, config)
        except ValueError as exc:
            raise NotImplementedError(f"{self.name}: {exc}") from None
        layout = WorkspaceLayout()
        launch = self.compile(facts, config, layout)
        if not callable(launch):
            raise TypeError(f"{self.name}: compile must return a launch callable")
        return ConvFamilyPlan(self.name, launch, facts, config, device, layout.size, layout.base_align)

    def compile(self, facts, config, layout):
        raise NotImplementedError(f"{self.name}: family compiler is not implemented")


class ConvFamilyPlan(CompiledPlan):
    takes_variant_pack = True

    def __init__(self, owner, launch, facts, config, device, workspace_bytes, workspace_align):
        self._owner, self._launch, self.facts, self.config = owner, launch, facts, config
        self._device = device
        self._workspace_bytes, self._workspace_align = workspace_bytes, workspace_align
        self._bindings = tuple((tensor, *_binding_metadata(tensor)) for tensor in facts.bindings)

    def get_workspace_size(self):
        return self._workspace_bytes

    def execute(self, graph, variant_pack, ctx):
        launch_device = current_device()
        if launch_device != self._device:
            raise ValueError(f"{self._owner}: plan was built for cuda:{self._device}, launch targets cuda:{launch_device}")
        if variant_pack.overridden:
            raise ValueError(f"{self._owner}: fixed-declaration plan does not support execute-time shape or stride overrides")
        # Resolve the CURRENT pack, never keep buffers/pointers/observations on
        # a plan: concurrent callers and fresh ordered packs can differ.
        indices = []
        for tensor, dtype, itemsize, span in self._bindings:
            try:
                slot = variant_pack.index_of(tensor.uid)
            except KeyError:
                raise ValueError(f"{self._owner}: missing binding for {tensor.name}") from None
            ptr = variant_pack.native.pointer(slot)
            if not ptr or ptr % itemsize:
                raise ValueError(f"{self._owner}: {tensor.name} requires a nonnull {itemsize}-byte aligned pointer")
            observed = variant_pack.observed_bytes(slot)
            if observed >= 0 and observed < span:
                raise ValueError(f"{self._owner}: {tensor.name} storage is smaller than its declaration")
            kind, device = variant_pack.observed_device(slot)
            if kind == -1:
                _pointer_device(ptr, self._device, self._owner)
            elif kind != 2 or device != self._device:
                raise ValueError(f"{self._owner}: {tensor.name} must be CUDA storage on cuda:{self._device}")
            if self._workspace_bytes and variant_pack.workspace:
                # Compare the scratch actually carved by this plan, not whole
                # allocation identities: disjoint slices may share an owner.
                scratch = variant_pack.workspace
                if ptr < scratch + self._workspace_bytes and scratch < ptr + span:
                    raise ValueError(f"{self._owner}: workspace overlaps {tensor.name}")
            indices.append(slot)
        operands = variant_pack.operands(indices)
        for (tensor, expected_dtype, _, _), operand in zip(self._bindings, operands):
            strides = tuple(operand.stride())
            strides_match = len(strides) == len(tensor.stride) and all(
                extent == 1 or actual == declared for extent, actual, declared in zip(tensor.dim, strides, tensor.stride)
            )
            if tuple(operand.shape) != tensor.dim or not strides_match or operand.dtype != expected_dtype:
                raise ValueError(f"{self._owner}: {tensor.name} must match the declared shape, strides and dtype")
        workspace = None
        if self._workspace_bytes:
            workspace = Workspace.over(variant_pack, self._workspace_bytes, self._owner, align=self._workspace_align)
            _pointer_device(variant_pack.workspace, self._device, f"{self._owner} workspace")
        self._launch(operands, workspace, require_stream(ctx.stream, self._owner))
