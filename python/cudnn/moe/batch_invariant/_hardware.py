# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0

"""Shared device geometry of the two expert GEMMs."""

from functools import lru_cache
import torch
from cudnn.gemm.batch_invariant._schedule import _hardware


def _ordinal(device) -> int:
    d = torch.device(device)
    return torch.cuda.current_device() if d.index is None else d.index


@lru_cache(maxsize=None)
def _geometry(ordinal: int):
    return _hardware(ordinal)


def part_of(device):
    part, sms, _, _ = _geometry(_ordinal(device))
    return sms, part.family


def sm_count_of(device):
    return _geometry(_ordinal(device))[1]


def persistent_clusters(device, cfg):
    return cfg.grid_clusters or _geometry(_ordinal(device))[3][cfg.cluster_m * cfg.cluster_n]
