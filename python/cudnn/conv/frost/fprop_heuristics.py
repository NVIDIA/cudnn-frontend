# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Rank the FROST forward-convolution family, keeping C96 behind backend plans."""

import logging

from cudnn import NodeType, data_type
from cudnn.engines import manifest
from cudnn.engines.base import PlanConfig
from cudnn.engines.heuristics import BACKEND

from .graph_analyzer import FpropGraph, analyze_fprop
from .family_analyzer import Conv2dAnalysis, analyze as analyze_2d
from . import placement

_LOG = logging.getLogger("cudnn.conv.frost.fprop_heuristics")


def analyze_facts(graph):
    """Return supported graph structure, or leave an unmatched graph to cuDNN."""
    # The dense engine consumes rank-5 declarations. Keep the richer 2D
    # grammar private and separate from upstream's dense analysis.
    if any(node.node_type == NodeType.CONV_FPROP and len(node.inputs["image"].dim) == 4 for node in graph.nodes if "image" in node.inputs):
        return analyze_2d(graph)
    try:
        return analyze_fprop(graph)
    except NotImplementedError:
        return None


def propose(kind: str, facts: FpropGraph | Conv2dAnalysis, offered: dict[str, int]) -> list[PlanConfig]:
    """Keep BF16 C96 backend-first while preserving existing dtype and channel preferences."""
    if isinstance(facts, Conv2dAnalysis):
        leading, trailing = [], []
        if facts.conv2d is not None:
            for name, engine_id in offered.items():
                engine = manifest.engine_for_id(engine_id)
                selector = getattr(engine, "selector", None)
                if selector is None:
                    continue
                try:
                    candidates = selector.candidates(facts.conv2d)
                except ValueError as exc:
                    _LOG.debug("engine %s selector declined the graph: %s", name, exc)
                    continue
                for config in candidates:
                    target = leading if placement.position(name, facts.conv2d, config) == placement.LEAD else trailing
                    target.append(PlanConfig(engine_id, config))
        return [*leading, BACKEND, *trailing]
    engine_id = offered.get("frost_conv_fprop")
    if engine_id is None:
        return []
    ours = [PlanConfig(engine_id)]
    # C96 extends coverage; it has no demonstrated complete-operation speed
    # advantage. Explicit selection and OPENSOURCE still expose this plan.
    # Preserve the existing preference for all previously supported channels.
    new_c96 = facts.image.dim[1] == 96 and facts.image.data_type == facts.output.data_type == data_type.BFLOAT16
    return [BACKEND] + ours if new_c96 else ours
