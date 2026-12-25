# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The device gate shared by the batch-invariant sampling suites (class ``lse.row``)."""

import pytest
import torch

from cudnn.sampling.batch_invariant.api import LSE_ROW_ARCHS


@pytest.fixture
def sampling_device():
    """The current CUDA device when it is an SM100 / SM103 / SM107 part with a CuTe DSL that targets it; skips otherwise
    (the DSL gate runs before any kernel module is imported, AGENTS.md Rule 7)."""
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() not in LSE_ROW_ARCHS:
        pytest.skip("batch-invariant sampling (lse.row) requires SM100, SM103 or SM107")
    from cudnn.quantize.batch_invariant.api import _require_cutedsl

    dev = torch.device("cuda", torch.cuda.current_device())
    try:
        _require_cutedsl("batch-invariant sampling", dev)
    except ImportError as exc:
        msg = str(exc)
        if "CuTe DSL" in msg or "nvidia-cutlass-dsl" in msg or "sm_10" in msg:
            pytest.skip(msg)
        raise
    return dev
