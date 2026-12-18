# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Python-native validation for the norm forward and backward families.

The families' ``EngineFamily.validator``. When a python engine is a candidate for a norm graph, ``pygraph.validate()``
calls :func:`validate_graph`, and a True answer skips the eager C++ lowering: the backend's verdict on the graph waits
for plan selection, where a decline does not stop a python engine from serving the graph. Three kinds of norm graph
qualify:

- extended affine graphs (adaptive scales, or a scale of ``1 + gamma``), whose fusion the backend can reject while
  finalizing its operation graph; ``cudnn.norm.affine.validate_graph`` validates them;
- LayerNorm/RMSNorm graphs whose virtual Y (forward) or DX (backward) feeds ``block_scale_quantize``, in a declaration
  ``cudnn.norm.block_scale`` serves;
- RMSNorm forward graphs that request the ``BATCH_INVARIANT`` numerical note, which only python engines serve, over
  rows the backend may not lay out, such as rows sliced from wider rows or the per-head rows of a fused QKV
  projection, with or without a residual add into X (its sum stored, or kept in FP32 and stored by an identity), a
  scale of ``1 + gamma``, a scale or quantization of Y and an identity that stores a copy of Y.

Every other norm graph keeps the classic validation, in which ``validate()`` raises the backend's rejection.
"""

from __future__ import annotations


def validate_graph(graph) -> bool:
    """Whether ``graph`` is a norm graph validated here, whose C++ lowering waits for plan selection."""
    from .norm.affine import validate_graph as validate_extended_affine

    return validate_extended_affine(graph) or _validate_block_scaled(graph) or _validate_batch_invariant_rmsnorm(graph)


def _validate_block_scaled(graph) -> bool:
    """A norm feeding ``block_scale_quantize`` that :func:`cudnn.norm.block_scale.mismatch` accepts, with a forward
    phase the C++ node accepts."""
    from .norm.block_scale import mismatch
    from .norm.graph_analyzer import _norm_node, analyze

    facts = analyze(graph)
    if facts is None or facts.invalid or not facts.quantize_nodes or mismatch(facts) is not None:
        return False
    if facts.phase == "bprop":
        return True
    phase = _norm_node(graph).params.get("norm_forward_phase")
    return getattr(phase, "name", None) in ("TRAINING", "INFERENCE")


def _validate_batch_invariant_rmsnorm(graph) -> bool:
    """An RMSNorm forward that requests the ``BATCH_INVARIANT`` note, with a scale over trailing normalized axes and a
    phase the C++ node accepts. Adaptive scales follow the extended affine rule alone, but a scale of ``1 + gamma``
    the extended affine rule declines (with a residual add, a quantized Y or rows it does not lay out) qualifies here;
    so do quantizations of Y the block-scale rule declines, since the batch-invariant engine serves them, but a
    quantization of another tensor does not."""
    if not graph._requires_batch_invariant:
        return False
    from .norm.config_sm100 import NormVariant
    from .norm.graph_analyzer import _norm_node, analyze, quantize_coverage_mismatch, rowwise_axes_mismatch

    facts = analyze(graph)
    if facts is None or facts.invalid or facts.adaptive or quantize_coverage_mismatch(facts) is not None:
        return False
    if facts.variant != NormVariant.RMS_NORM or facts.phase != "fprop" or facts.scale_t is None or rowwise_axes_mismatch(facts) is not None:
        return False
    phase = _norm_node(graph).params.get("norm_forward_phase")
    return getattr(phase, "name", None) in ("TRAINING", "INFERENCE")
