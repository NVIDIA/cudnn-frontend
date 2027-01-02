# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Dispatch descriptors shared by Blackwell MXFP8 training forward and DGrad."""


def training_rank_mode(mode):
    """Accept tuning descriptors written before the public rank spelling."""
    if mode in ("unique_list", "rank_pair", "rank_packed"):
        return "rank"
    if mode not in ("off", "rank"):
        raise ValueError(f"Unsupported training input_dedup_mode {mode!r}. Choose off or rank (ordered unique list).")
    return mode


def token_comm_dedup_mode(mode, *, is_w4a8):
    """W4A8 deduplicates packed rows directly. MXFP8 uses ordered dispatch."""
    return "unique_list" if mode == "rank" and not is_w4a8 else mode
