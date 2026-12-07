# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Example 05: 3D convolution data gradient (dX) with and without fused activation backward.

Demonstrates ``frost_conv_dgrad`` on a unit-stride 3D convolution both:
  1. Without an activation-backward epilogue:
         dX = conv_dgrad(dY, W)
  2. With a fused binary activation-backward epilogue consuming the saved
     pre-activation input U:
         dX_tilde = conv_dgrad(dY, W)
         dU       = act_backward(loss=dX_tilde, input=U)
     where ``act_backward`` is ``relu_backward``, ``swish_backward``, or
     ``gelu_backward`` (keeping the intermediate ``dX_tilde`` in FP32 registers).

Exercises the ``cudnn.pygraph`` API for BF16 and FP32 operands, and verifies
every variant against ``torch.nn.grad.conv3d_input`` composed with the exact
activation derivative in FP64.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from typing import Callable

import cudnn
import torch


@dataclass(frozen=True)
class ConvGeometry:
    """A unit-stride 3D convolution: dX/U is (n, c, d, h, w), the filter W is (k, c, t, r, s)."""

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
        """W is filter-shaped: (k, c) channels times the (t, r, s) filter positions."""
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


def _channels_last_3d(shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
    """Empty storage with the channels-innermost compact stride the kernel requires."""
    return torch.empty(shape, dtype=dtype, device="cuda", memory_format=torch.channels_last_3d)


def _filled(shape: tuple[int, ...], dtype: torch.dtype, seed: int) -> torch.Tensor:
    generator = torch.Generator(device="cuda").manual_seed(seed)
    values = torch.randn(shape, dtype=torch.float32, device="cuda", generator=generator) * 0.25
    return _channels_last_3d(shape, dtype).copy_(values)


def _relu_bwd_ref(dy: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    return torch.where(u <= 0.0, torch.zeros_like(dy), dy)


def _swish_bwd_ref(dy: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    s = torch.sigmoid(u)
    return dy * (s + u * s * (1.0 - s))


# "identity" runs plain conv_dgrad without an activation backward function;
# the *_backward entries fuse the binary activation-backward op with saved pre-activation U.
_BACKWARD_EPILOGUES: dict[str, Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None] = {
    "identity": None,
    "relu_backward": _relu_bwd_ref,
    "swish_backward": _swish_bwd_ref,
}


def _reference(
    geometry: ConvGeometry,
    dy: torch.Tensor,
    w: torch.Tensor,
    u: torch.Tensor | None,
    epilogue: str,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    dx = torch.nn.grad.conv3d_input(
        geometry.x_shape,
        w.double(),
        dy.double(),
        stride=geometry.stride,
        padding=geometry.padding,
        dilation=geometry.dilation,
    )
    bwd_fn = _BACKWARD_EPILOGUES[epilogue]
    if bwd_fn is not None:
        assert u is not None
        dx = bwd_fn(dx, u.double())
    return dx.to(out_dtype)


def _run(geometry: ConvGeometry, torch_dtype: torch.dtype, epilogue: str) -> None:
    os.environ.setdefault("CUDNN_FRONTEND_ENABLE_FROST_ENGINES", "1")
    fe_dtype = {torch.bfloat16: cudnn.data_type.BFLOAT16, torch.float32: cudnn.data_type.FLOAT}[torch_dtype]

    dy_gpu = _filled(geometry.dy_shape, torch_dtype, seed=1)
    w_gpu = _filled(geometry.w_shape, torch_dtype, seed=2)
    u_gpu = None if epilogue == "identity" else _filled(geometry.x_shape, torch_dtype, seed=3)
    out_gpu = _channels_last_3d(geometry.x_shape, torch_dtype).fill_(float("nan"))

    g = cudnn.pygraph(
        io_data_type=fe_dtype,
        intermediate_data_type=cudnn.data_type.FLOAT,
        compute_data_type=cudnn.data_type.FLOAT,
    )
    dy = g.tensor_like(dy_gpu)
    w = g.tensor_like(w_gpu)
    dx = g.conv_dgrad(
        loss=dy,
        filter=w,
        pre_padding=geometry.pre_padding,
        post_padding=geometry.padded_end,
        stride=geometry.stride,
        dilation=geometry.dilation,
    )
    dx.set_dim(geometry.x_shape).set_stride(out_gpu.stride())

    variant_pack: dict = {dy: dy_gpu, w: w_gpu}
    if u_gpu is not None:
        dx.set_data_type(cudnn.data_type.FLOAT)
        u = g.tensor_like(u_gpu)
        dx = getattr(g, epilogue)(loss=dx, input=u, name=epilogue)
        variant_pack[u] = u_gpu
    dx.set_output(True).set_data_type(fe_dtype).set_dim(geometry.x_shape).set_stride(out_gpu.stride())
    variant_pack[dx] = out_gpu

    g.validate()
    g.build_operation_graph()
    g.create_execution_plans([cudnn.heur_mode.A])
    plan_names = [g.get_plan_name_at_index(i).split("[")[0] for i in range(len(g.plans))]
    g.select_plan(plan_names.index("frost_conv_dgrad"))
    g.check_support()
    g.build_plans()

    workspace = torch.empty(max(g.get_workspace_size(), 1), dtype=torch.uint8, device="cuda")
    g.execute(variant_pack, workspace)
    torch.cuda.synchronize()

    assert not torch.isnan(out_gpu).any(), "the graph plan must write every output element"
    want = _reference(geometry, dy_gpu, w_gpu, u_gpu, epilogue, torch_dtype)
    scale = max(want.abs().max().item(), 1.0)
    atol, rtol = {torch.bfloat16: (4e-3, 1e-2), torch.float32: (1e-3, 2e-3)}[torch_dtype]
    torch.testing.assert_close(out_gpu, want, atol=atol * scale, rtol=rtol)
    label = "no epilogue" if epilogue == "identity" else f"fused {epilogue}"
    print(f"[05] PASS    dX {str(torch_dtype).removeprefix('torch.'):>8}  {label:<22} |out|max={want.abs().max().item():.4f}")


def main() -> None:
    from cudnn.conv.frost.checks import DENSE_CUTEDSL_MIN_VERSION
    from cudnn.frost.buffers import cutedsl_requirement_error

    capability = torch.cuda.get_device_capability()
    if capability not in ((10, 0), (10, 3)):
        raise SystemExit(f"FROST conv dgrad requires SM100 or SM103, found sm_{capability[0]}{capability[1]}")
    error = cutedsl_requirement_error("FROST conv dgrad example", DENSE_CUTEDSL_MIN_VERSION, require_installed=True)
    if error is not None:
        raise SystemExit(error)

    # A padded, unit-stride 3x3x3 convolution whose reduction is k*t*r*s = 6912.
    geometry = ConvGeometry(n=2, c=128, d=4, h=8, w=10, k=256, t=3, r=3, s=3, pre_padding=(1, 1, 1))
    for torch_dtype in (torch.bfloat16, torch.float32):
        for epilogue in _BACKWARD_EPILOGUES:
            _run(geometry, torch_dtype, epilogue)


if __name__ == "__main__":
    with torch.inference_mode():
        main()
