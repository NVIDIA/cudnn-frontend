# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Choose the SDPA test workload for full runs and PR CI."""

import os


def mhas_random_fraction():
    fraction = float(os.environ.get("MHAS_RANDOM_FRACTION", "1"))
    if not 0 < fraction <= 1:
        raise ValueError("MHAS_RANDOM_FRACTION must be in (0, 1]")
    return fraction


def use_cpu_reference():
    """Keep the full-run and CUDA instrumentation oracles on the host."""
    return mhas_random_fraction() == 1 or bool(os.environ.get("CUDA_INJECTION64_PATH"))
