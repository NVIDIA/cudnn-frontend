# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Bounds of the THD device-chosen split count, shared by the host plan and the kernels. A leaf module: it imports nothing, so
kernel modules can read it without importing the prepared host path."""

# The largest THD split count a device-chosen plan can take (the grid envelope and the count rule's cap); cc 10.0 takes
# DEVICE_SPLIT_MAX_CC100 (its count rule, device_split_model 1). DEVICE_SPLIT_LAYOUT_MAX bounds the partial views either way.
DEVICE_SPLIT_MAX = 16
DEVICE_SPLIT_MAX_CC100 = 32
DEVICE_SPLIT_LAYOUT_MAX = DEVICE_SPLIT_MAX_CC100


def device_split_max(device_cc) -> int:
    """The device-chosen count's cap on ``device_cc``."""
    return DEVICE_SPLIT_MAX_CC100 if tuple(device_cc or ()) == (10, 0) else DEVICE_SPLIT_MAX
