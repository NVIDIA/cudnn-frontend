# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0

"""Shared device geometry of the two expert GEMMs."""

from functools import lru_cache
from cudnn.gemm.batch_invariant._schedule import _hardware


@lru_cache(maxsize=None)
def _geometry(device):
    return _hardware(device.index)


def part_of(device):
    part, sms, _, _ = _geometry(device)
    return sms, part.family


def sm_count_of(device):
    return _geometry(device)[1]


def persistent_clusters(device, cfg):
    return cfg.grid_clusters or _geometry(device)[3][cfg.cluster_m * cfg.cluster_n]
