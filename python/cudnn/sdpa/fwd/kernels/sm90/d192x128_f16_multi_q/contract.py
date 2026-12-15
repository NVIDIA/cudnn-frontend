# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Fixed SM90 dedicated D192/V128 identity, with lightweight legality and geometry."""

from dataclasses import dataclass, replace
from cudnn import data_type

NAME = "sdpa_fwd_sm90_d192x128_multi_q"
TEMPLATE_NAME = "prefill_d192x128_f16"
KERNEL_FILE = "sm90/d192x128_f16_multi_q/kernel.py"
LEGACY_ROW = "sdpa_fwd_prefill_sm90"
QUERY_TILE = 128
KV_TILE = 96


def in_domain(facts):
    return (
        facts.device_cc == (9, 0)
        and (facts.d_qk, facts.d_v) == (192, 128)
        and not (facts.invalid or facts.is_backward or facts.is_fp8 or facts.is_mxfp8)
        and facts.dtype in (data_type.HALF, data_type.BFLOAT16)
    )


@dataclass(frozen=True)
class Geometry:
    implementation: str = NAME
    template: str = TEMPLATE_NAME
    kernel_file: str = KERNEL_FILE
    lowering_row_name: str = LEGACY_ROW
    query_tile: int = QUERY_TILE
    kv_tile: int = KV_TILE
    cga: int = 1
    flavor: tuple = (192, 128)
    native_d64: bool = False

    def canonical_knobs(self, knobs):
        return replace(
            knobs,
            tile_m=self.query_tile,
            tile_n=self.kv_tile,
            cga=1,
            pack_gqa=False if knobs.pack_gqa is None else knobs.pack_gqa,
            split_kv=1 if knobs.split_kv is None else knobs.split_kv,
        )

    def compiled_mismatch(self, template, params, knobs):
        config = dict(
            template=template,
            query_tile=self.query_tile,
            kv_tile=self.kv_tile,
            scheduler=params.sched_policy,
            pack_gqa=bool(params.pack_gqa),
            split_kv=params.split_kv,
        )
        expected = dict(
            template=self.template,
            query_tile=knobs.tile_m,
            kv_tile=knobs.tile_n,
            scheduler=params.sched_policy if knobs.sched_policy is None else knobs.sched_policy,
            pack_gqa=bool(knobs.pack_gqa),
            split_kv=knobs.split_kv,
        )
        from .config import TemplateParams

        if type(params) is not TemplateParams:
            return config, f"compiled parameters belong to {type(params).__module__}, expected {TemplateParams.__module__}"
        return config, None if config == expected else f"expected {expected}"


def mismatch(facts, knobs):
    if not in_domain(facts):
        return "requires exact D192/V128 FP16/BF16 on SM90"
    if knobs is not None:
        if knobs.tile_m not in (None, QUERY_TILE) or knobs.tile_n not in (None, KV_TILE):
            return f"SM90 {NAME} requires TILE_M={QUERY_TILE}, TILE_N={KV_TILE}"
        if knobs.cga not in (None, 1):
            return f"SM90 {NAME} requires one-CTA clusters"
    return None


def declaration_mismatch(facts):
    from cudnn.sdpa.fwd.config_sm90 import d192_128_graph_decline

    return d192_128_graph_decline(facts)
