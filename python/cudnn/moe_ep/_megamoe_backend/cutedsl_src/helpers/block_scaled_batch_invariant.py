# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Admission and activation selection for batch-invariant block-scaled inference."""

import hashlib

from ..api import ImplDesc, ProblemDesc
from .bi_arithmetic.activation import ActivationVariant


def canonical_tile(kind, *, rubin, genphase):
    k = 256 if kind == "mxfp4" or (kind == "nvfp4" and (rubin or genphase)) else 128
    return (256, 128, k)


def block_scaled_bi(problem: ProblemDesc, impl: ImplDesc, *, rubin: bool, genphase: bool):
    """Validate the arithmetic before component construction or workspace allocation."""
    if not problem.get("batch_invariant", False):
        return problem, ""
    kind = problem["quant_kind"]
    if kind not in ("nvfp4", "mxfp4_mxfp8", "mxfp4") or (kind == "mxfp4" and not rubin):
        raise ValueError("Use BatchInvariantMegaMoE for BF16 and MXFP8. Pure MXFP4 requires SM107.")
    multiple = 64 if kind == "nvfp4" else 128
    h, g = problem["hidden_size"], problem["intermediate_gateup_size"]
    if not all(type(n) is int and n > 0 for n in (h, g, problem["expert_count"])) or h % multiple or g % (2 * multiple):
        raise ValueError(f"batch_invariant {kind} requires static experts and H and I divisible by {multiple}.")
    if problem.get("activation_hidden_size", h) != h:
        raise ValueError("batch_invariant requires full-width input rows.")
    if not 1 <= problem["topk"] <= 32:
        raise ValueError("batch_invariant requires topk in [1,32].")
    for name in ("fc1_bias", "fc2_bias", "use_tanh_sigmoid", "shared_expert", "rms_norm", "adaptive_route_experts"):
        if problem.get(name):
            raise ValueError(f"batch_invariant does not support {name}.")
    if problem.get("gate_activation", "swiglu") not in ("situ", "swiglu"):
        raise ValueError("batch_invariant requires SwiGLU or SiTU.")
    if problem.get("gate_activation") == "situ" and problem.get("situ_beta") is None:
        raise ValueError("SiTU requires situ_beta.")
    scale = problem.get("fc1_activation_per_token_scale", False)
    if scale and (rubin or genphase or kind != "nvfp4"):
        raise ValueError("Per-token scaling requires Blackwell standard NVFP4.")
    if genphase and impl.get("topk_reduce_persistent"):
        raise ValueError("GenPhase does not support persistent reduction.")
    if problem["combine_format"].is_quantized and (genphase or impl.get("skip_topk_reduce")):
        raise ValueError("GenPhase and deferred output require BF16 combine.")
    if impl.get("skip_topk_reduce") and (genphase or rubin):
        raise ValueError("Deferred output requires Blackwell standard inference.")
    for name in (
        "combine_dedup",
        "internode",
        "reduce_topk_in_kernel",
        "fallback_cluster_shape_mn",
        "adaptive_route_experts",
        "helper_expert_count",
        "total_helper_slots",
    ):
        if impl.get(name):
            raise ValueError(f"batch_invariant does not support {name}.")
    if not impl["use_2cta_instrs"] or impl.get("cluster_shape_mn", (4, 1)) != ((4, 1) if genphase else (2, 1)):
        raise ValueError("batch_invariant requires the canonical cluster and two-CTA instructions.")
    if impl["fc2_use_bulk"] != genphase:
        raise ValueError("batch_invariant uses bulk FC2 stores only in GenPhase.")
    tile = canonical_tile(kind, rubin=rubin, genphase=genphase)
    if impl["mma_tiler_mnk"] != tile:
        k = tile[2] * 2
        if (
            genphase
            or impl["mma_tiler_mnk"] != (256, 128, k)
            or scale
            or problem["combine_format"].is_quantized
            or any((n + k - 1) // k * k != (n + k // 2 - 1) // (k // 2) * (k // 2) for n in (h, g // 2))
        ):
            raise ValueError("batch_invariant MMA tile changes the canonical padding or arithmetic.")
    options = {key: problem.get(key) for key in ("swiglu_alpha", "swiglu_beta", "situ_beta", "situ_linear_beta")}
    variant = ActivationVariant(
        "next107" if rubin else "next100",
        "situ" if options["situ_beta"] is not None else "swiglu",
        gate_up_clamp=problem["gate_up_clamp"],
        **options,
    )
    # The token operand ABI and GenPhase routing workspace changed together.
    suffix = "_bi_v2_" + hashlib.sha256(repr(variant.signature).encode()).hexdigest()[:16]
    if all(value is None for value in options.values()):
        variant = None
    return ProblemDesc({**problem, "batch_invariant_activation": variant, "gate_activation": "swiglu"}), suffix
