# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT

"""Fixed per-tensor FP8 D192/V128 identity and geometry; no runtime imports."""

from dataclasses import dataclass, replace

from cudnn import data_type
from ..fp8_flavor_contract import padded_shape

NAME = "sdpa_fwd_sm107_d192_fp8_multi_q"
TEMPLATE_NAME = "prefill_d192_d128_fp8"
KERNEL_FILE = "sm107/d192_fp8_multi_q/kernel.py"
LEGACY_ROW = "sdpa_fwd_prefill_sm107_fp8"


def in_domain(facts):
    return (
        facts.device_cc in ((10, 7),)
        and padded_shape(facts) == (192, 128)
        and not (facts.invalid or facts.is_backward)
        and facts.is_fp8
        and not facts.is_mxfp8
        and facts.dtype in (data_type.FP8_E4M3, data_type.FP8_E5M2)
        and facts.uniform_dtype
    )


# Page pools run the D128-family body at the D192/V128 flavor, which carries the page-table loader.
PAGED_TEMPLATE_NAME = "prefill_d128_fp8"
PAGED_KERNEL_FILE = "sm107/d128_fp8_multi_q/kernel.py"


@dataclass(frozen=True)
class Geometry:
    implementation: str = NAME
    template: str = TEMPLATE_NAME
    kernel_file: str = KERNEL_FILE
    lowering_row_name: str = LEGACY_ROW
    query_tile: int = 128
    cga: int = 2
    decode_q_tile: int = 0
    paged: bool = False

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
        )

    def configure_params(self, params):
        if not self.paged:
            return params
        return replace(params, d_flavor=192, cta_mma=self.cga, dual_kv_stream=False, decode_q_tile=0)


def paged_geometry(cga):
    return Geometry(template=PAGED_TEMPLATE_NAME, kernel_file=PAGED_KERNEL_FILE, cga=cga, paged=True)


def mismatch(facts, knobs):
    if facts.device_cc not in ((10, 7),):
        return f"requires SM107; current device is {facts.device_cc}"
    if not in_domain(facts):
        return "requires a D192/V128 per-tensor FP8 envelope on SM107"
    if knobs is not None:
        if knobs.cga not in (None, 1, 2):
            return "FP8 D192/V128 multi-Q requires TILE_CGA_M=1 or 2 (physical launch cluster)"
        if facts.has_paged_kv and knobs.cga not in (None, 2):
            return "FP8 D192/V128 over page pools requires TILE_CGA_M=2"
        if knobs.tile_m not in (None, 128):
            return "FP8 D192/V128 multi-Q requires TILE_M=128"
    return None
