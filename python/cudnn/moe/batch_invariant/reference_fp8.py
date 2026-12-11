# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0

"""FP32 calibration and saturating E4M3 conversion during expert preparation."""

import torch


def dequant_scale(m):
    return torch.div(torch.ones_like(m), m)


def quantize_e4m3_static(x, m):
    scaled = x.float() * m.to(device=x.device, dtype=torch.float32)
    return scaled.clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
