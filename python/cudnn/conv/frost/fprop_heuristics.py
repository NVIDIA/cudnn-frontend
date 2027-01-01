# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Rank FROST forward convolution against backend plans."""

import logging

from cudnn import NodeType, data_type
from cudnn.engines import manifest
from cudnn.engines.base import PlanConfig
from cudnn.engines.heuristics import BACKEND
from cudnn.frost import device

from .graph_analyzer import FpropGraph, analyze_fprop
from .family_analyzer import Conv2dAnalysis, analyze as analyze_2d
from . import placement

_LOG = logging.getLogger("cudnn.conv.frost.fprop_heuristics")

# Input channels in the dense template's 128-byte mainloop tile, per input dtype.
_CHANNEL_TILE = {
    data_type.HALF: 64,
    data_type.BFLOAT16: 64,
    data_type.FLOAT: 32,
    data_type.FP8_E4M3: 128,
    data_type.FP8_E5M2: 128,
}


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
    """Prefer the backend for channel tails and dense SM107 convolutions."""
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
    # Neither partial channel tiles nor dense SM107 consistently beat the backend.
    # Explicit selection and OPENSOURCE still expose the Frost plan.
    channel_tile = _CHANNEL_TILE.get(facts.image.data_type)
    channel_tail = channel_tile is not None and facts.image.dim[1] % channel_tile != 0
    return [BACKEND] + ours if channel_tail or device.compute_capability(device.current_device()) == (10, 7) else ours
