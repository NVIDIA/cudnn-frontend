# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The lookahead body's public identity and local geometry contract."""

NAME = "sdpa_fwd_sm100_d256_lookahead"
TEMPLATE_NAME = "prefill_d256_f16"
KERNEL_FILE = "sm100/d256_f16_lookahead/kernel.py"
QUERY_TILE = 128
CGA = 2

# The kernel derives the sign of a runtime attn_scale itself (runtime_scale_negate_bit): a plan serves any sign.
RUNTIME_SCALE_SIGN = True


def packs_whole_group(group: int, *, thd: bool, paged: bool, batch_invariant: bool, epilogue_gate: bool) -> bool:
    """Whether PackGQA packs ``group`` whole on a paged THD launch although it does not divide the 128-row tile (3, 5, 6, 7,
    ...): each tile holds 128 // G tokens and its last 128 % G rows stay dead. Other graphs pack the largest divisor of the tile."""
    return thd and paged and not batch_invariant and not epilogue_gate and 1 < group < QUERY_TILE and QUERY_TILE % group != 0


def mismatch(facts, knobs):
    if knobs is not None and knobs.tile_m not in (None, QUERY_TILE):
        return "D256 lookahead TILE_M must be 128"
    tables = (facts.paged_k_table_t, facts.paged_v_table_t)
    if facts.has_paged_kv and all(hasattr(t, "get_stride") for t in tables):
        # The lookahead host binds one (batch, page) stride pair for both page tables; pure-fact probes may omit the strides.
        k_stride, v_stride = (tuple(t.get_stride())[::2] for t in tables)
        if k_stride != v_stride:
            return f"D256 lookahead requires matching K and V page table strides, got {k_stride} and {v_stride}"
    return None
