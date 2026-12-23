# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT

"""Fixed half multi-Q implementation with D32/D64/D128 geometry variants."""

from dataclasses import dataclass, replace

from ..small_half_contract import in_domain

NAME = "sdpa_fwd_sm100_d128_multi_q"
TEMPLATE_NAME = "prefill_d128_f16"
KERNEL_FILE = "sm100/d128_f16_multi_q/kernel.py"
LEGACY_ROW = "sdpa_fwd_prefill_sm100"

# The kernel derives the sign of a runtime attn_scale itself (runtime_scale_negate_bit): a plan serves any sign.
RUNTIME_SCALE_SIGN = True


def packs_whole_group(group: int, *, thd: bool, paged: bool, split_kv: int) -> bool:
    """Whether D128 PackGQA packs ``group`` whole on an unsplit THD launch although the 128-row tile does not divide it: an
    odd group (3, 5, 7, ...) nonpaged or paged, and any such group (6, 10, 12, ...) paged. Each tile holds 128 // G tokens and
    its last 128 % G rows stay dead. Other groups pack their largest divisor of the tile."""
    return thd and split_kv <= 1 and 1 < group < 128 and (128 % group != 0 if paged else group % 2 == 1)


@dataclass(frozen=True)
class Geometry:
    d_flavor: int = 128
    cga: int = 2
    tile_n: int = 128
    implementation: str = NAME
    template: str = TEMPLATE_NAME
    kernel_file: str = KERNEL_FILE
    lowering_row_name: str = LEGACY_ROW
    query_tile: int = 128
    decode_q_tile: int = 0

    @property
    def cluster_m(self):
        return self.cga

    @property
    def cta_group(self):
        return self.cga

    def canonical_knobs(self, knobs):
        return replace(
            knobs,
            tile_m=self.query_tile,
            tile_n=self.tile_n if knobs.tile_n is None else knobs.tile_n,
            cga=self.cga,
            sched_policy=0 if knobs.sched_policy is None else knobs.sched_policy,
            pack_gqa=False if knobs.pack_gqa is None else knobs.pack_gqa,
            split_kv=1 if knobs.split_kv is None else knobs.split_kv,
        )

    def configure_params(self, params):
        return replace(
            params, d_flavor=self.d_flavor, cta_mma=self.cga, decode_tile=False, decode_quad=False, decode_q_tile=0, early_q=False, dual_kv_stream=False
        )


def mismatch(facts, knobs):
    if not in_domain(facts):
        return "small-head half multi-Q requires supported dtypes and exact D32/D64/D128 on SM100/SM103"
    if facts.has_paged_kv and facts.k_t is not None and facts.v_t is not None:
        k_hnd = facts.k_t.get_stride()[2] < facts.k_t.get_stride()[1]
        v_hnd = facts.v_t.get_stride()[2] < facts.v_t.get_stride()[1]
        if k_hnd != v_hnd:
            return "half multi-Q requires matching K and V paged pool layouts (NHD or HND)"
    if facts.has_paged_kv and facts.paged_k_table_t is not None and facts.paged_v_table_t is not None:
        # The multi-Q host binds a single (batch, page) stride pair for both page tables.
        k_stride = tuple(facts.paged_k_table_t.get_stride())[::2]
        v_stride = tuple(facts.paged_v_table_t.get_stride())[::2]
        if k_stride != v_stride:
            return f"half multi-Q requires matching K and V page table strides, got {k_stride} and {v_stride}"
    if facts.thd and knobs is not None and (knobs.split_kv or 1) > 1:
        return "THD split-KV requires the single-Q implementation"
    if knobs is not None and (knobs.cga not in (None, 1, 2) or knobs.tile_m not in (None, 128)):
        return "half multi-Q requires TILE_M=128 and one or two CTAs"
    return None
