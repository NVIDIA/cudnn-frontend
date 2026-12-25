# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from dataclasses import dataclass

import cudnn
import torch


@dataclass(frozen=True)
class InputShape:
    """The input shape definition. Input X has shape (n, d, h, w, c), filter W has shape (k, t, r, s, c)."""

    n: int
    d: int
    h: int
    w: int
    c: int
    k: int
    t: int
    r: int
    s: int
    pre_padding: tuple[int, int, int] = (0, 0, 0)
    post_padding: tuple[int, int, int] = (0, 0, 0)
    stride: tuple[int, int, int] = (1, 1, 1)
    dilation: tuple[int, int, int] = (1, 1, 1)


@dataclass(frozen=True)
class ConvGeometry:
    """A 3D convolution: X/dX is (n, c, d, h, w), the filter W/dW is (k, c, t, r, s)."""

    n: int
    c: int
    d: int
    h: int
    w: int
    k: int
    t: int
    r: int
    s: int
    pre_padding: tuple[int, int, int] = (0, 0, 0)
    post_padding: tuple[int, int, int] | None = None
    stride: tuple[int, int, int] = (1, 1, 1)
    dilation: tuple[int, int, int] = (1, 1, 1)

    @property
    def padding(self) -> tuple[int, int, int]:
        return self.pre_padding

    @property
    def padded_end(self) -> tuple[int, int, int]:
        """Padding after the last filtered input element; defaults to ``pre_padding``."""
        return self.pre_padding if self.post_padding is None else self.post_padding

    @property
    def x_shape(self) -> tuple[int, ...]:
        return (self.n, self.c, self.d, self.h, self.w)

    @property
    def w_shape(self) -> tuple[int, ...]:
        """W/dW is filter-shaped: (k, c) channels times the (t, r, s) filter positions."""
        return (self.k, self.c, self.t, self.r, self.s)

    @property
    def dy_shape(self) -> tuple[int, ...]:
        """dY is the forward output's shape: (n, k, z, p, q)."""
        out = tuple(
            (extent + pre + post - (filter_extent - 1) * dil - 1) // st + 1
            for extent, pre, post, filter_extent, st, dil in zip(
                (self.d, self.h, self.w), self.pre_padding, self.padded_end, (self.t, self.r, self.s), self.stride, self.dilation
            )
        )
        return (self.n, self.k, *out)


def channels_last_3d(shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
    """Empty storage with the channels-innermost compact stride the kernel requires."""
    return torch.empty(shape, dtype=dtype, device="cuda", memory_format=torch.channels_last_3d)


def filled(shape: tuple[int, ...], dtype: torch.dtype, seed: int) -> torch.Tensor:
    generator = torch.Generator(device="cuda").manual_seed(seed)
    values = torch.randn(shape, dtype=torch.float32, device="cuda", generator=generator) * 0.25
    return channels_last_3d(shape, dtype).copy_(values)


def require_dense_frost_env(what: str) -> None:
    """Verify SM100/SM103 and the dense CuTeDSL floor before importing kernel templates."""
    from cudnn.conv.frost.checks import DENSE_CUTEDSL_MIN_VERSION
    from cudnn.frost.buffers import cutedsl_requirement_error

    capability = torch.cuda.get_device_capability()
    if capability not in ((10, 0), (10, 3)):
        raise SystemExit(f"{what} requires SM100 or SM103, found sm_{capability[0]}{capability[1]}")
    error = cutedsl_requirement_error(what, DENSE_CUTEDSL_MIN_VERSION, require_installed=True)
    if error is not None:
        raise SystemExit(error)


def build_frost_conv_plans(g: cudnn.pygraph, engine_name: str = "frost_conv_fprop") -> None:
    g.validate()
    g.build_operation_graph()
    g.create_execution_plans([cudnn.heur_mode.A])
    names = [g.get_plan_name_at_index(i).split("[")[0] for i in range(len(g.plans))]
    g.select_plan(names.index(engine_name))
    g.check_support()
    g.build_plans()
