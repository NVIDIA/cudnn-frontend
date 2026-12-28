# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Packed producer regions shared by both external backward consumers."""

import torch

from ._adapter import _typed_view


def producer_offsets(producer, row_bytes):
    config = producer.config
    kernel = producer.kernel
    if row_bytes != kernel.combine_row_bytes:
        raise RuntimeError("Combine producer and consumer row formats differ")
    workspace = kernel._mega_device_workspace
    rows = workspace.offset(kernel.combine_row_pool_region)
    metadata = kernel._shared_metadata_offset
    counts = workspace.offset(kernel.grad_y2_sizes_region)
    local, shared = kernel.get_workspace_sizes()
    pool = producer.pool_token_capacity
    for name, offset, length, capacity, alignment in (
        ("rows", rows, pool * row_bytes, local, 16),
        ("metadata", metadata, pool * torch.int64.itemsize, shared, 8),
        ("counts", counts, config.num_experts * torch.int32.itemsize, local, 4),
    ):
        if offset < 0 or offset % alignment or offset + length > capacity:
            raise ValueError(f"Invalid Combine producer region for {name}")
    return rows, metadata, counts


def bind_combine_views(prepared, flat, backward):
    config = prepared.producer.config
    resources = prepared.resources
    pool = prepared.producer.pool_token_capacity
    experts = config.num_experts
    rows = backward.local["kernel_local_workspace"].narrow(0, prepared.rows_offset, pool * resources.row_bytes)
    metadata = backward.symmetric["kernel_shared_workspace"].narrow(0, prepared.metadata_offset, pool * torch.int64.itemsize)
    counts = backward.local["kernel_local_workspace"].narrow(0, prepared.counts_offset, experts * torch.int32.itemsize)
    return dict(
        rows=_typed_view(rows, torch.uint8, (pool, resources.row_bytes)),
        metadata=_typed_view(metadata, torch.int64, (pool,)),
        counts=_typed_view(counts, torch.int32, (experts,)),
        landing=_typed_view(flat.symmetric["combine.landing"], torch.uint8, (config.max_tokens_per_rank, config.top_k, resources.row_bytes)),
        counter=_typed_view(flat.symmetric["combine.counter"], torch.int64, (resources.counter_words,)),
        aux=_typed_view(flat.local["combine.aux"], torch.int32, (resources.aux_words,)),
    )
