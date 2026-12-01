# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT

"""Local identity and admission for the native SM107 d192_f16_multi_q body."""

from ..d128_f16_multi_q import contract as multi_q
from ..half_flavor_contract import padded_shape

NAME = "sdpa_fwd_sm107_d192_multi_q"
TEMPLATE_NAME = multi_q.TEMPLATE_NAME
KERNEL_FILE = multi_q.KERNEL_FILE


def mismatch(facts, knobs):
    if padded_shape(facts) != (192, 128):
        return "native D192 multi-Q requires a D192/V128 envelope"
    if facts.has_paged_kv and (facts.thd or (knobs is not None and not knobs.pack_gqa)):
        return "D192 paged decode requires packed dense queries"
    if not facts.uniform_dtype:
        return "native D192 multi-Q requires same-dtype Q/K/V/O"
    if knobs is not None and (knobs.cga not in (None, 2) or knobs.tile_m not in (None, 128)):
        return "native D192 multi-Q requires TILE_M=128 and TILE_CGA_M=2"
    return None
