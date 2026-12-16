# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from cudnn.frost.buffers import cutedsl_requirement_error
from cudnn.msa.ops import COMPUTE_CAPABILITIES, CUTEDSL_FLOOR


@pytest.fixture(autouse=True)
def _msa_gpu():
    """Skip on a GPU or CuTe DSL the MSA kernels do not support (the ops decline those calls before compiling)."""
    if torch.cuda.get_device_capability() not in COMPUTE_CAPABILITIES:
        pytest.skip(f"MSA kernels target compute capability {', '.join(f'{a}.{b}' for a, b in COMPUTE_CAPABILITIES)}")
    if cutedsl_requirement_error("msa", floor=CUTEDSL_FLOOR):
        pytest.skip(f"MSA kernels need nvidia-cutlass-dsl >= {'.'.join(map(str, CUTEDSL_FLOOR))}")


@pytest.fixture(autouse=True)
def _fp32_reference_matmul():
    """Run the torch references with full FP32 matmuls (``TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=1`` turns TF32 on by default).

    The flag is restored by hand: ``torch.backends.cuda.matmul`` serves ``allow_tf32`` through ``__getattr__`` /
    ``__setattr__``, so ``monkeypatch.setattr`` finds no instance value to restore.
    """
    previous = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    yield
    torch.backends.cuda.matmul.allow_tf32 = previous
