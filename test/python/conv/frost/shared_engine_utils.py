# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Synthetic graph declarations shared by the convolution contract tests."""

import cudnn


def channels_last(shape):
    stride = [0] * len(shape)
    step = 1
    for axis in (1, *range(len(shape) - 1, 1, -1), 0):
        stride[axis] = step
        step *= shape[axis]
    return tuple(stride)


def make_graph(*, image=(2, 6, 7, 9), weight=(12, 3, 3, 3), dtype=None, suffix=(), padding=(1, 1), stride=(1, 1), dilation=(1, 1)):
    dtype = cudnn.data_type.HALF if dtype is None else dtype
    graph = cudnn.pygraph(io_data_type=dtype, intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT)

    def tensor(shape, name):
        return graph.tensor(dim=shape, stride=channels_last(shape), data_type=dtype, name=name)

    x, w = tensor(image, "image"), tensor(weight, "weight")
    current = graph.conv_fprop(x, w, padding=padding, stride=stride, dilation=dilation, name="conv")
    shape = (image[0], weight[0], *((image[i + 2] + 2 * padding[i] - dilation[i] * (weight[i + 2] - 1) - 1) // stride[i] + 1 for i in range(len(padding))))
    current.set_dim(shape).set_stride(channels_last(shape))
    for operation in suffix:
        if operation in ("bias", "residual"):
            other = tensor((1, weight[0], 1, 1) if operation == "bias" else shape, operation)
            current = graph.add(current, other, name=operation)
        else:
            current = getattr(graph, operation)(current, name=operation)
        current.set_dim(shape).set_stride(channels_last(shape))
    current.set_output(True).set_data_type(dtype)
    return graph
