# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

ATTENTION_ARCHS = ((10, 0), (10, 3), (10, 7))


@pytest.fixture
def bi_device():
    """The current CUDA device when it is a part the batch-invariant attention class runs on, with a CuTe DSL that can build
    its kernels; otherwise the test is skipped."""
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() not in ATTENTION_ARCHS:
        pytest.skip("batch-invariant attention requires SM100, SM103 or SM107")
    from cudnn.sdpa.batch_invariant.support import check_device

    device = torch.device("cuda", torch.cuda.current_device())
    try:
        check_device(device, "attention.bf16")
    except ImportError as e:
        pytest.skip(str(e))
    return device
