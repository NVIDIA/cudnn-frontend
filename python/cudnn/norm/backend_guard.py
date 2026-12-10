# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Graphs the norm-forward family keeps away from the cuDNN backend's planner
(``cudnn.engines.manifest.EngineFamily.backend_guard``).

One documented defect: the backend plans an RMSNorm graph whose Y feeds a ``block_scale_quantize`` with a block and
scale dtype pair other than its own (blocks of 16 with FP8_E4M3 scales, of 32 with FP8_E8M0 scales), and computes it
wrong. Measured on cuDNN 9.28.1, SM100, 128 rows of 1024 BF16 elements, without the ``BATCH_INVARIANT`` note:

- blocks of 32 with FP8_E4M3 scales: the plan writes the scale bytes of blocks of 16, twice the buffer the graph
  declares (4096 bytes past a 4096-byte buffer), and codes other than those of the declared blocks;
- FLOAT scales by row (blocks of 128): scales off by orders of magnitude (3.1e32 where the block's scale is 3.1e-3);
  by column the backend's own lowering rejects the graph.

A ``block_scale_quantize`` of a graph input, without the norm, is not planned by the backend at all. The
batch-invariant engine serves both forms under its note. LayerNorm graphs are not measured and stay unguarded.

Import-light on purpose (no torch, no cutlass; ``cudnn`` is imported inside the function): planning consults it for
every norm-forward graph.
"""

from __future__ import annotations

from typing import Optional


def backend_guard(graph, facts) -> Optional[str]:
    """Why the backend must not plan this RMSNorm graph, or None: a quantize of Y the backend computes wrong."""
    import cudnn
    from cudnn.norm.config_sm100 import NormVariant

    epilogue = getattr(facts, "y_epilogue", None)
    if epilogue is None or facts.variant != NormVariant.RMS_NORM:
        return None
    for quantize in epilogue.quantizes:
        dtype = quantize.sf_t.get_data_type() if quantize.sf_t is not None else None
        if dtype == cudnn.data_type.FLOAT or (quantize.block_size == 32 and dtype == cudnn.data_type.FP8_E4M3):
            return (
                f"the cuDNN backend writes wrong scales for an RMSNorm's block_scale_quantize over blocks of {quantize.block_size} with "
                f"{dtype.name} scales; the BATCH_INVARIANT numerical note serves it"
            )
    return None
