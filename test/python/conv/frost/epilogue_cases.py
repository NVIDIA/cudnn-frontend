# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared graph builders and references for Frost convolution epilogues."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class EpilogueCase:
    """A graph builder and its FP32 PyTorch reference."""

    name: str
    mode: str
    graph_fn: Callable
    reference_fn: Callable[[torch.Tensor], torch.Tensor]
    input_profile: str = "signed"


def _graph_unary(mode: str) -> Callable:
    def apply(graph, tensor):
        return getattr(graph, mode)(input=tensor, name=mode)

    return apply


def _relu_reference(
    tensor: torch.Tensor,
    *,
    negative_slope: float | None = None,
    lower_clip: float | None = None,
    upper_clip: float | None = None,
) -> torch.Tensor:
    if negative_slope is None:
        lower = 0.0 if lower_clip is None else lower_clip
        result = torch.clamp_min(tensor, lower)
    else:
        result = torch.nn.functional.leaky_relu(tensor, negative_slope=negative_slope)
        if lower_clip is not None:
            result = torch.clamp_min(result, lower_clip)
    if upper_clip is not None:
        result = torch.clamp_max(result, upper_clip)
    return result


_PLAIN_EPILOGUES: dict[str, tuple[Callable[[torch.Tensor], torch.Tensor], str]] = {
    "abs": (torch.abs, "signed"),
    "ceil": (torch.ceil, "signed"),
    "cos": (torch.cos, "signed"),
    "elu": (torch.nn.functional.elu, "signed"),
    "erf": (torch.erf, "signed"),
    "exp": (torch.exp, "signed"),
    "floor": (torch.floor, "signed"),
    "gelu": (torch.nn.functional.gelu, "signed"),
    "gelu_approx_tanh": (lambda x: torch.nn.functional.gelu(x, approximate="tanh"), "signed"),
    "identity": (lambda x: x, "signed"),
    "log": (torch.log, "positive"),
    "logical_not": (lambda x: torch.logical_not(x).to(x.dtype), "logical"),
    "neg": (torch.neg, "signed"),
    "reciprocal": (torch.reciprocal, "positive"),
    "rsqrt": (torch.rsqrt, "positive"),
    "sigmoid": (torch.sigmoid, "signed"),
    "sin": (torch.sin, "signed"),
    "softplus": (torch.nn.functional.softplus, "signed"),
    "sqrt": (torch.sqrt, "positive"),
    "tan": (torch.tan, "signed"),
    "tanh": (torch.tanh, "signed"),
}

EPILOGUE_CASES = tuple(
    EpilogueCase(name, name, _graph_unary(name), reference_fn, input_profile) for name, (reference_fn, input_profile) in _PLAIN_EPILOGUES.items()
) + (
    EpilogueCase(
        "relu",
        "relu",
        lambda graph, x: graph.relu(input=x, name="relu"),
        _relu_reference,
    ),
    EpilogueCase(
        "relu-clipped",
        "relu",
        lambda graph, x: graph.relu(input=x, name="relu", lower_clip=-0.05, upper_clip=0.10),
        lambda x: _relu_reference(x, lower_clip=-0.05, upper_clip=0.10),
    ),
    EpilogueCase(
        "relu-leaky-clipped",
        "relu",
        lambda graph, x: graph.relu(input=x, name="relu", negative_slope=0.2, lower_clip=-0.05, upper_clip=0.10),
        lambda x: _relu_reference(x, negative_slope=0.2, lower_clip=-0.05, upper_clip=0.10),
    ),
    EpilogueCase(
        "leaky-relu",
        "leaky_relu",
        lambda graph, x: graph.leaky_relu(input=x, name="leaky_relu", negative_slope=0.2),
        lambda x: torch.nn.functional.leaky_relu(x, negative_slope=0.2),
    ),
    EpilogueCase(
        "swish",
        "swish",
        lambda graph, x: graph.swish(input=x, name="swish"),
        torch.nn.functional.silu,
    ),
    EpilogueCase(
        "swish-beta",
        "swish",
        lambda graph, x: graph.swish(input=x, name="swish", swish_beta=2.0),
        lambda x: x * torch.sigmoid(2.0 * x),
    ),
)


@dataclass(frozen=True)
class BackwardEpilogueCase:
    """A binary activation-backward graph builder and its FP32 PyTorch reference."""

    name: str
    mode: str
    graph_fn: Callable
    reference_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor]


def _graph_binary_bwd(mode: str, **kwargs) -> Callable:
    def apply(graph, loss, aux):
        return getattr(graph, mode)(loss=loss, input=aux, name=mode, **kwargs)

    return apply


def _relu_bwd_reference(
    dy: torch.Tensor,
    x: torch.Tensor,
    *,
    negative_slope: float | None = None,
    lower_clip: float | None = None,
    upper_clip: float | None = None,
) -> torch.Tensor:
    if not negative_slope and (lower_clip is None or lower_clip == 0.0) and upper_clip is None:
        return torch.where(x <= 0.0, torch.zeros_like(dy), dy)
    lower = 0.0 if lower_clip is None else lower_clip
    below = x <= lower
    mask = torch.where(below, torch.zeros_like(x), torch.ones_like(x))
    if upper_clip is not None:
        mask = torch.where(x >= upper_clip, torch.zeros_like(x), mask)
    if negative_slope is not None:
        mask = torch.where(below, torch.full_like(x, negative_slope), mask)
    return dy * mask


BACKWARD_EPILOGUE_CASES = (
    BackwardEpilogueCase(
        "elu_backward",
        "elu_backward",
        _graph_binary_bwd("elu_backward"),
        lambda dy, x: dy * torch.where(x > 0.0, torch.ones_like(x), torch.exp(torch.clamp_max(x, 0.0))),
    ),
    BackwardEpilogueCase(
        "gelu_backward",
        "gelu_backward",
        _graph_binary_bwd("gelu_backward"),
        lambda dy, x: dy * (0.5 * (1.0 + torch.erf(x * 0.7071067811865476)) + x * 0.3989422804014327 * torch.exp(-0.5 * x * x)),
    ),
    BackwardEpilogueCase(
        "gelu_approx_tanh_backward",
        "gelu_approx_tanh_backward",
        _graph_binary_bwd("gelu_approx_tanh_backward"),
        lambda dy, x: (
            dy
            * (
                0.5 * (1.0 + torch.tanh(0.7978845608028654 * (x + 0.044715 * x * x * x)))
                + 0.5 * x * (1.0 - torch.tanh(0.7978845608028654 * (x + 0.044715 * x * x * x)) ** 2) * 0.7978845608028654 * (1.0 + 0.134145 * x * x)
            )
        ),
    ),
    BackwardEpilogueCase(
        "sigmoid_backward",
        "sigmoid_backward",
        _graph_binary_bwd("sigmoid_backward"),
        lambda dy, x: dy * torch.sigmoid(x) * (1.0 - torch.sigmoid(x)),
    ),
    BackwardEpilogueCase(
        "softplus_backward",
        "softplus_backward",
        _graph_binary_bwd("softplus_backward"),
        lambda dy, x: dy * torch.sigmoid(x),
    ),
    BackwardEpilogueCase(
        "tanh_backward",
        "tanh_backward",
        _graph_binary_bwd("tanh_backward"),
        lambda dy, x: dy * (1.0 - torch.tanh(x) ** 2),
    ),
    BackwardEpilogueCase(
        "relu_backward",
        "relu_backward",
        _graph_binary_bwd("relu_backward"),
        _relu_bwd_reference,
    ),
    BackwardEpilogueCase(
        "relu_backward-clipped",
        "relu_backward",
        _graph_binary_bwd("relu_backward", lower_clip=-0.05, upper_clip=0.10),
        lambda dy, x: _relu_bwd_reference(dy, x, lower_clip=-0.05, upper_clip=0.10),
    ),
    BackwardEpilogueCase(
        "relu_backward-leaky-clipped",
        "relu_backward",
        _graph_binary_bwd("relu_backward", negative_slope=0.2, lower_clip=-0.05, upper_clip=0.10),
        lambda dy, x: _relu_bwd_reference(dy, x, negative_slope=0.2, lower_clip=-0.05, upper_clip=0.10),
    ),
    BackwardEpilogueCase(
        "leaky_relu_backward",
        "leaky_relu_backward",
        _graph_binary_bwd("leaky_relu_backward", negative_slope=0.2),
        lambda dy, x: _relu_bwd_reference(dy, x, negative_slope=0.2),
    ),
    BackwardEpilogueCase(
        "swish_backward",
        "swish_backward",
        _graph_binary_bwd("swish_backward"),
        lambda dy, x: dy * (torch.sigmoid(x) + x * torch.sigmoid(x) * (1.0 - torch.sigmoid(x))),
    ),
    BackwardEpilogueCase(
        "swish_backward-beta",
        "swish_backward",
        _graph_binary_bwd("swish_backward", swish_beta=2.0),
        lambda dy, x: dy * (torch.sigmoid(2.0 * x) + 2.0 * x * torch.sigmoid(2.0 * x) * (1.0 - torch.sigmoid(2.0 * x))),
    ),
)


__all__ = ["BACKWARD_EPILOGUE_CASES", "BackwardEpilogueCase", "EPILOGUE_CASES", "EpilogueCase"]
