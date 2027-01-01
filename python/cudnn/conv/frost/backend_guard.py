# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""cuDNN backend configurations that return a wrong result for a convolution forward graph (``EngineFamily.backend_plan_guard``)."""

from typing import Optional

import cudnn
from cudnn.datatypes import _library_type
from cudnn.engines.engine_ids import BACKEND_HEURISTIC_ENGINE_ID

# The int8 (71) and FP8 (7) forward engines return a wrong Y at these KERNEL_CFG values when the channel axis of the image or the
# filter is not the innermost one. Their other configurations do not, and the heuristics list both kinds for the same graph.
CHANNELS_LAST_ONLY_ENGINES = (7, 71)
CHANNELS_LAST_ONLY_KERNEL_CFGS = frozenset(range(26, 32))
# First backend version that is right, or None. test_conv_backend_guard.py::test_channels_last_guard_is_current reports it.
CHANNELS_LAST_ONLY_FIXED_IN: Optional[int] = None

_AFFECTED_DTYPES = (cudnn.data_type.INT8, cudnn.data_type.FP8_E4M3, cudnn.data_type.FP8_E5M2)


def _is_channels_last(tensor) -> bool:
    """C is the innermost axis. The order of the other axes and gaps between them do not matter to the defect."""
    return tensor.dim[1] == 1 or tensor.stride[1] == 1


def backend_plan_guard(graph, facts, engine_id, knobs) -> Optional[str]:
    """Decline the channels-last-only configurations for another layout. Reads the graph: the family has no facts while its engines are off."""
    delegated = engine_id == BACKEND_HEURISTIC_ENGINE_ID
    if not delegated and (engine_id not in CHANNELS_LAST_ONLY_ENGINES or (knobs or {}).get(cudnn.knob_type.KERNEL_CFG) not in CHANNELS_LAST_ONLY_KERNEL_CFGS):
        return None
    if CHANNELS_LAST_ONLY_FIXED_IN is not None and cudnn.backend_version() >= CHANNELS_LAST_ONLY_FIXED_IN:
        return None
    for node in graph.nodes:
        if node.node_type != cudnn.NodeType.CONV_FPROP:
            continue
        operands = [node.inputs[port] for port in ("image", "weight")]
        if _library_type(operands[0].data_type) not in _AFFECTED_DTYPES:
            continue
        if graph._cpp_bog_done or all(t.stride_assigned for t in operands):
            if all(_is_channels_last(t) for t in operands):
                continue
        elif not delegated:
            continue  # an inferred stride is provisional until the backend lowers the graph; a pin is checked again after that
        return (
            f"cuDNN {cudnn.backend_version_string()} KERNEL_CFG 26 to 31 of the int8 / FP8 convolution engines return a wrong Y "
            "when the image or the filter is not channels-last (NVIDIA/cudnn-frontend#3001); "
            + ("an opaque backend fallback cannot exclude these configurations" if delegated else "another plan has to serve this graph")
        )
    return None
