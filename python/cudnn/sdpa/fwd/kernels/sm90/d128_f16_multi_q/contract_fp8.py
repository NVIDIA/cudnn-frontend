# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SM90 per-tensor FP8 identity of the multi-Q body: exact D128, E4M3 / E5M2 Q/K/V, dense uniform lengths."""

from dataclasses import dataclass

from cudnn import data_type

from .contract import Geometry, KERNEL_FILE, LEGACY_ROW, TEMPLATE_NAME

NAME = "sdpa_fwd_sm90_d128_fp8"
# A full band leads on 256-key tiles; a causal band on 128-key tiles (its diagonal wastes less).
KV_TILES = (128, 256)


def in_domain(facts):
    return (
        facts.device_cc == (9, 0)
        and (facts.d_qk, facts.d_v) == (128, 128)
        and facts.is_fp8
        and not (facts.invalid or facts.is_backward or facts.is_mxfp8)
        and facts.dtype in (data_type.FP8_E4M3, data_type.FP8_E5M2)
    )


@dataclass(frozen=True)
class Fp8Geometry(Geometry):
    implementation: str = NAME
    template: str = TEMPLATE_NAME
    kernel_file: str = KERNEL_FILE
    lowering_row_name: str = LEGACY_ROW


def geometry(facts, knobs=None) -> Fp8Geometry:
    pinned = getattr(knobs, "tile_n", None) if knobs is not None else None
    return Fp8Geometry(kv_tile=pinned if pinned in KV_TILES else 128 if facts.causal else 256)


def mismatch(facts, knobs):
    if not in_domain(facts):
        return "requires exact D128/V128 per-tensor FP8 (E4M3 / E5M2) on SM90"
    if knobs is not None:
        if knobs.tile_m not in (None, 128) or knobs.tile_n not in (None, *KV_TILES):
            return "SM90 sdpa_fwd_sm90_d128_fp8 requires TILE_M=128 and TILE_N 128 or 256"
        if knobs.cga not in (None, 1):
            return "SM90 sdpa_fwd_sm90_d128_fp8 requires one-CTA clusters"
    return None


def declaration_mismatch(facts):
    from cudnn.sdpa.fwd.config_sm90 import d128_graph_decline

    return d128_graph_decline(facts)
