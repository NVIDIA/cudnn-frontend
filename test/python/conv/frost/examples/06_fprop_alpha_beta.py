# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Example 06: 3D convolution forward with runtime alpha/beta scaling and residual add.

Demonstrates the graph API expression

    Y = relu(alpha * conv_fprop(X, W) + beta * C)

on the FROST dense forward engine. ``alpha`` and ``beta`` are host FP32
runtime scalars, so one compiled plan serves every scalar combination.
Checks each output against PyTorch evaluated in FP64.
"""

from __future__ import annotations

import os

import cudnn
import torch

from common import InputShape, build_frost_conv_plans, channels_last_3d, filled, require_dense_frost_env


def _reference(shape: InputShape, X: torch.Tensor, W: torch.Tensor, C: torch.Tensor, alpha: float, beta: float) -> torch.Tensor:
    pre_d, pre_h, pre_w = shape.pre_padding
    post_d, post_h, post_w = shape.post_padding
    X_padded = torch.nn.functional.pad(X.double().cpu(), (pre_w, post_w, pre_h, post_h, pre_d, post_d))
    conv = torch.nn.functional.conv3d(X_padded, W.double().cpu(), stride=shape.stride, dilation=shape.dilation)
    blended = alpha * conv + beta * C.double().cpu()
    return torch.relu(blended).to(torch.bfloat16).to(X.device)


def _run(shape: InputShape) -> None:
    X_gpu = filled((shape.n, shape.c, shape.d, shape.h, shape.w), torch.bfloat16, seed=1)
    W_gpu = filled((shape.k, shape.c, shape.t, shape.r, shape.s), torch.bfloat16, seed=2)
    out_shape = (shape.n, shape.k, shape.d, shape.h, shape.w)
    C_gpu = filled(out_shape, torch.bfloat16, seed=3)

    g = cudnn.pygraph(
        io_data_type=cudnn.data_type.BFLOAT16,
        intermediate_data_type=cudnn.data_type.FLOAT,
        compute_data_type=cudnn.data_type.FLOAT,
    )
    X = g.tensor_like(X_gpu, name="X")
    W = g.tensor_like(W_gpu, name="W")
    C = g.tensor_like(C_gpu, name="C")
    alpha = g.tensor_scalar(1.0, cudnn.scalar_type.RUNTIME_PARAM, name="alpha").set_data_type(cudnn.data_type.FLOAT)
    beta = g.tensor_scalar(1.0, cudnn.scalar_type.RUNTIME_PARAM, name="beta").set_data_type(cudnn.data_type.FLOAT)

    conv = g.conv_fprop(
        X,
        W,
        name="conv",
        pre_padding=shape.pre_padding,
        post_padding=shape.post_padding,
        stride=shape.stride,
        dilation=shape.dilation,
    )
    scaled = g.mul(a=conv, b=alpha, name="scale_alpha")
    residual = g.mul(a=C, b=beta, name="scale_beta")
    blended = g.add(a=scaled, b=residual, name="residual_add")
    Y = g.relu(input=blended, name="relu")
    Y.set_output(True).set_data_type(cudnn.data_type.BFLOAT16).set_dim(C_gpu.shape).set_stride(C_gpu.stride())
    build_frost_conv_plans(g)

    alpha_value = 1.5
    beta_value = -0.5
    Y_actual = channels_last_3d(out_shape, torch.bfloat16).fill_(float("nan"))
    alpha_cpu = torch.tensor([alpha_value], dtype=torch.float32)
    beta_cpu = torch.tensor([beta_value], dtype=torch.float32)
    workspace = torch.empty(max(g.get_workspace_size(), 1), device="cuda", dtype=torch.uint8)
    g.execute({X: X_gpu, W: W_gpu, C: C_gpu, alpha: alpha_cpu, beta: beta_cpu, Y: Y_actual}, workspace)
    torch.cuda.synchronize()

    Y_ref = _reference(shape, X_gpu, W_gpu, C_gpu, alpha_value, beta_value)
    torch.testing.assert_close(Y_actual, Y_ref, atol=2e-2, rtol=2e-2)
    print(f"[06] PASS    alpha={alpha_value:+.2f} beta={beta_value:+.2f} relu(alpha*conv + beta*C)")


def main() -> None:
    os.environ.setdefault("CUDNN_FRONTEND_ENABLE_FROST_ENGINES", "1")
    require_dense_frost_env("FROST conv alpha/beta example")

    shape = InputShape(
        n=1,
        d=4,
        h=8,
        w=8,
        c=64,
        k=128,
        t=3,
        r=3,
        s=3,
        pre_padding=(1, 1, 1),
        post_padding=(1, 1, 1),
    )
    _run(shape)


if __name__ == "__main__":
    with torch.inference_mode():
        main()
