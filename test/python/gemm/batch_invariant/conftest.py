# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import os

import pytest
import torch


@pytest.fixture
def gemm_device():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() not in ((10, 0), (10, 3), (10, 7)):
        pytest.skip("batch-invariant matmul requires SM100, SM103 or SM107")
    return torch.device("cuda", torch.cuda.current_device())


@pytest.fixture
def bf16_gemm_device():
    """The BF16 matmul classes also run on SM90 (wgmma); the quantized classes and the SM100 placement tests use ``gemm_device``."""
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() not in ((9, 0), (10, 0), (10, 3), (10, 7)):
        pytest.skip("batch-invariant BF16 matmul requires SM90, SM100, SM103 or SM107")
    return torch.device("cuda", torch.cuda.current_device())


@pytest.fixture
def quantized_device(request):
    """Per-tensor scaled E4M3 / E5M2 (``fmt``) also runs on SM90 (wgmma); the block-scaled formats need SM100+, and NVFP4 also runs on SM120."""
    archs = ((10, 0), (10, 3), (10, 7))
    if request.node.callspec.params.get("fmt") in ("e4m3", "e5m2"):
        archs = ((9, 0),) + archs
    if request.node.callspec.params.get("fmt") == "nvfp4":
        archs = archs + ((12, 0),)
    if os.environ.get("SM120_BIT_EXACTNESS_STRICT") == "1" and request.node.callspec.params.get("fmt") == "nvfp4":
        if not torch.cuda.is_available():
            pytest.fail("strict SM120 validation requires an available CUDA device")
        capability = torch.cuda.get_device_capability()
        if capability != (12, 0):
            pytest.fail(f"strict SM120 validation requires cc (12, 0), got {capability}")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() not in archs:
        pytest.skip(f"this batch-invariant quantized matmul requires compute capability {archs}")
    return torch.device("cuda", torch.cuda.current_device())
