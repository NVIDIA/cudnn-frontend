# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Host-only metadata validation for experimental dense NHWC convolution."""


def validate(tensors, shape):
    import torch

    n, hi, wi, ci, co, ho, wo, r, s, sh, sw, ph, pw, groups, bias, side, relu = shape
    x, w, b, z, y = tensors
    assert all(t.data_ptr() % 16 == 0 for t in tensors)
    assert min(n, hi, wi, ci, co, ho, wo, r, s, sh, sw, groups) > 0
    assert min(ph, pw) >= 0 and ci % groups == 0 and co % groups == 0
    assert ho == (hi + 2 * ph - r) // sh + 1 and wo == (wi + 2 * pw - s) // sw + 1
    assert x.dtype in (torch.float16, torch.bfloat16)
    assert tuple(x.shape) == (n, ci, hi, wi) and tuple(w.shape) == (co, ci // groups, r, s)
    assert tuple(y.shape) == (n, co, ho, wo)
    for t in (x, w, y):
        assert t.device == x.device and t.dtype == x.dtype and t.is_cuda
        assert t.is_contiguous(memory_format=torch.channels_last)
        assert t.data_ptr() % 16 == 0 and t.numel() < 2**31
    if bias:
        assert tuple(b.shape) == (1, co, 1, 1) and b.dtype == x.dtype and b.device == x.device and b.is_contiguous()
    if side:
        assert tuple(z.shape) == tuple(y.shape) and z.dtype == x.dtype and z.device == x.device
        assert z.is_contiguous(memory_format=torch.channels_last)
    assert side in (0, 1)
