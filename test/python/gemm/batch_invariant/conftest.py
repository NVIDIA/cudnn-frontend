# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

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
