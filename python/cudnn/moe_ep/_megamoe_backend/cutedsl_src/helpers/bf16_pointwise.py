# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Single-projection activation options shared by the BF16 FC12 and MegaMoE kernels."""

import math
import struct
from typing import Optional

from ..api import ImplDesc, OptionalRequirement, ProblemDesc
from .act_quant import validate_tanh_clamp_scale


PTW_IMPL_REQUIREMENTS = {
    "act_func": str,
    "tanh_clamp_scale": OptionalRequirement(float | int | None),
}


def validate_pointwise(problem: ProblemDesc, impl: ImplDesc, *, gated: bool = False) -> Optional[float]:
    """Check the layout and return the FP32 clamp constant used in code and cache keys."""
    for key in PTW_IMPL_REQUIREMENTS:
        if key in problem:
            raise ValueError(f"Set {key} on ImplDesc for the BF16 PTW kernel.")
    activation = impl.get("act_func")
    scale = impl.get("tanh_clamp_scale")
    if gated:
        if activation is not None or scale is not None:
            raise ValueError("BF16 act_func and tanh_clamp_scale require the PTW kernel.")
        return None
    if activation not in ("identity", "srelu", "tanh_clamp_srelu_act"):
        raise ValueError("BF16 PTW act_func must be 'identity', 'srelu' or 'tanh_clamp_srelu_act'.")
    gated_options = (
        "gate_up_interleave", "gate_up_clamp", "swiglu_alpha", "swiglu_beta", "situ_beta", "situ_linear_beta"
    )
    for key in gated_options:
        if problem.get(key) is not None:
            raise ValueError(f"Pointwise BF16 activation does not support {key}.")
    # Each warp saves one whole 32-feature window, including at the end of a partial tile.
    width = problem["intermediate_gateup_size"]
    if isinstance(width, int) and width % 32:
        raise ValueError("Pointwise BF16 intermediate width must be divisible by 32.")
    if scale is not None:
        if isinstance(scale, bool):
            raise ValueError("tanh_clamp_scale must be a positive finite FP32 value.")
        try:
            scale = struct.unpack(">f", struct.pack(">f", float(scale)))[0]
        except OverflowError as exc:
            raise ValueError("tanh_clamp_scale must be a positive finite FP32 value.") from exc
        if not math.isfinite(scale):
            raise ValueError("tanh_clamp_scale must be a positive finite FP32 value.")
    return validate_tanh_clamp_scale(activation, scale)
