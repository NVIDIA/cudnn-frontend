# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Packed d192 backward: the shared packed contract (``d128_thd_contract``) at D_QK 192 / D_V 128 with a 192-wide FP32 dQ."""

ABI_VERSION = 1
IMPLEMENTATION = "accumulation_thd"
WIDTH = 192  # the widest row (Q / K / dQ / dK) and the FP32 dQ accumulator's width
