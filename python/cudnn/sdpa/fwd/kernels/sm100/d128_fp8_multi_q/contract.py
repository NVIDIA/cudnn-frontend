# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT

"""Identity of the small-head FP8 multi_q implementation."""

from dataclasses import dataclass, replace

from ..small_fp8_contract import in_domain
from ..fp8_flavor_contract import padded_shape

NAME = "sdpa_fwd_sm100_d128_fp8_multi_q"
TEMPLATE_NAME = "prefill_d128_fp8"
KERNEL_FILE = "sm100/d128_fp8_multi_q/kernel.py"
LEGACY_ROW = "sdpa_fwd_prefill_sm100_fp8"
# PackGQA packs the whole group when it fits the Q tile; the rows past (tile // G) * G stay dead.
PACK_GQA_REQUIRES_DIVISIBLE = False


@dataclass(frozen=True)
class Geometry:
    d_flavor: int = 128
    cga: int = 2
    implementation: str = NAME
    template: str = TEMPLATE_NAME
    kernel_file: str = KERNEL_FILE
    lowering_row_name: str = LEGACY_ROW
    query_tile: int = 128
    decode_q_tile: int = 0
    pack_gqa_requires_divisible: bool = PACK_GQA_REQUIRES_DIVISIBLE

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
            tile_n=128 if knobs.tile_n is None else knobs.tile_n,
            cga=self.cga,
            sched_policy=0 if knobs.sched_policy is None else knobs.sched_policy,
            pack_gqa=False if knobs.pack_gqa is None else knobs.pack_gqa,
            split_kv=1 if knobs.split_kv is None else knobs.split_kv,
            swap_ab=None,
        )

    def configure_params(self, params):
        return replace(params, d_flavor=self.d_flavor, cta_mma=self.cga, dual_kv_stream=False, decode_q_tile=0)


def mismatch(facts, knobs):
    if not in_domain(facts):
        return "requires per-tensor FP8 covered by D64/D128 on SM100/SM103"
    if knobs is not None:
        widths = (None, 1) if padded_shape(facts) == (64, 64) else (None, 1, 2)
        if knobs.cga not in widths:
            return "multi-Q requires one CTA for D64, or one/two CTAs for D128"
        if knobs.tile_m not in (None, 128):
            return "multi-Q requires TILE_M=128"
    return None
