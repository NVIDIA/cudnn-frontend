# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Dependency-free epilogue name and attribute contract for Frost convolutions.

Graph analysis and heuristics read this contract without importing Cutlass or
the CuTe template modules. Callable epilogue implementations in
``templates.epilogue`` validate their dispatch tables against this module when
loaded after the engine's runtime gate.
"""

from __future__ import annotations

UNARY_EPILOGUE_ATTRS: dict[str, frozenset[str]] = {
    "relu": frozenset(("negative_slope", "lower_clip", "upper_clip")),
    "leaky_relu": frozenset(("negative_slope",)),
    "swish": frozenset(("swish_beta",)),
}

SUPPORTED_UNARY_EPILOGUES: frozenset[str] = frozenset(
    (
        "abs",
        "ceil",
        "cos",
        "elu",
        "erf",
        "exp",
        "floor",
        "gelu",
        "gelu_approx_tanh",
        "identity",
        "leaky_relu",
        "log",
        "logical_not",
        "neg",
        "reciprocal",
        "relu",
        "rsqrt",
        "sigmoid",
        "sin",
        "softplus",
        "sqrt",
        "swish",
        "tan",
        "tanh",
    )
)

BACKWARD_EPILOGUE_ATTRS: dict[str, frozenset[str]] = {
    "relu_backward": frozenset(("negative_slope", "lower_clip", "upper_clip")),
    "leaky_relu_backward": frozenset(("negative_slope",)),
    "swish_backward": frozenset(("swish_beta",)),
}

SUPPORTED_BACKWARD_EPILOGUES: frozenset[str] = frozenset(
    (
        "elu_backward",
        "gelu_approx_tanh_backward",
        "gelu_backward",
        "leaky_relu_backward",
        "relu_backward",
        "sigmoid_backward",
        "softplus_backward",
        "swish_backward",
        "tanh_backward",
    )
)

__all__ = [
    "BACKWARD_EPILOGUE_ATTRS",
    "SUPPORTED_BACKWARD_EPILOGUES",
    "SUPPORTED_UNARY_EPILOGUES",
    "UNARY_EPILOGUE_ATTRS",
]
