# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0

"""Device capability and support errors for the routed MoE classes."""

import torch

compute_capability = torch.cuda.get_device_capability


class BatchInvariantUnsupportedError(ValueError):
    """The request is outside the selected MoE numerical contract."""


def unsupported(op, what, limit):
    return BatchInvariantUnsupportedError(f"{op}: unsupported {what}; expected {limit}")
