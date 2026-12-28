# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tile-count arithmetic shared by the SM80 forward kernels; works on DSL Int32 and on host integers alike."""


def ceil_div(x, tile):
    """ceil(x / tile) for a signed 32-bit ``x`` and a positive ``tile``.

    Exact under floor or truncating division, and it never forms ``x + tile - 1``, which wraps past
    2**31 - tile and turns a live KV length near the Int32 limit into zero tiles."""
    q = x // tile
    return q + (q * tile < x)
