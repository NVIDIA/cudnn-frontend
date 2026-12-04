# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Fixed SM90 three-warpgroup identity, with lightweight legality and geometry."""

from dataclasses import dataclass, replace
from cudnn import data_type

NAME = "sdpa_fwd_sm90_f16_three_wg"
TEMPLATE_NAME = "prefill_d512_f16"
KERNEL_FILE = "sm90/f16_three_wg/kernel.py"
LEGACY_ROW = "sdpa_fwd_prefill_sm90"


def in_domain(facts):
    return (
        facts.device_cc == (9, 0)
        and not (facts.invalid or facts.is_backward or facts.is_fp8 or facts.is_mxfp8)
        and facts.dtype in (data_type.HALF, data_type.BFLOAT16)
        and ((facts.d_qk, facts.d_v) != (64, 64) or facts.has_score_max or facts.has_paged_kv or facts.has_sink or facts.window_left is not None)
    )


@dataclass(frozen=True)
class Geometry:
    implementation: str = NAME
    template: str = TEMPLATE_NAME
    kernel_file: str = KERNEL_FILE
    lowering_row_name: str = LEGACY_ROW
    query_tile: int = 64
    kv_tile: int = 64
    cga: int = 1
    flavor: tuple = (512, 512)
    native_d64: bool = False
    packed_score_max: bool = False

    def canonical_knobs(self, knobs):
        return replace(
            knobs,
            tile_m=64,
            tile_n=64,
            cga=1,
            sched_policy=0 if knobs.sched_policy is None else knobs.sched_policy,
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
            scheduler=knobs.sched_policy,
            pack_gqa=bool(knobs.pack_gqa),
            split_kv=knobs.split_kv,
        )
        from .config import TemplateParams

        if type(params) is not TemplateParams:
            return config, f"compiled parameters belong to {type(params).__module__}, expected {TemplateParams.__module__}"
        return config, None if config == expected else f"expected {expected}"


def mismatch(facts, knobs):
    if not in_domain(facts):
        return "requires SM90 FP16/BF16 forward and paged KV, score_max, a sink or a window at exact D64"
    if (facts.d_qk, facts.d_v) == (64, 64) and not facts.has_score_max:
        from cudnn.sdpa.fwd.placement import DECODE_SHAPED_MAX_S_Q

        # Unpacked, unsplit paged D64 also serves prefill.
        tuned = knobs is not None and (knobs.pack_gqa or (knobs.split_kv or 1) > 1)
        if not facts.has_paged_kv or (tuned and not facts.thd):
            if facts.thd or facts.has_bias or not (facts.h_q > facts.h_kv and 0 < facts.s_q <= min(DECODE_SHAPED_MAX_S_Q, facts.s_kv)):
                return "D64 three-WG decode requires short dense GQA queries within the KV length and no bias"
    if knobs is not None:
        if knobs.tile_m not in (None, 64) or knobs.tile_n not in (None, 64):
            return "SM90 sdpa_fwd_sm90_f16_three_wg requires TILE_M=TILE_N=64"
        if knobs.cga not in (None, 1):
            return "SM90 sdpa_fwd_sm90_f16_three_wg requires one-CTA clusters"
    return None
