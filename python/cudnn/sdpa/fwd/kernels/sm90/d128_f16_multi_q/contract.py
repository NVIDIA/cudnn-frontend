# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SM90 multi-Q identity (D128 and the wide geometries of config_sm90.MULTI_Q_GEOMETRY), with lightweight legality and
geometry."""

from dataclasses import dataclass, replace
from cudnn import data_type

NAME = "sdpa_fwd_sm90_d128_multi_q"
TEMPLATE_NAME = "prefill_d128_f16"
KERNEL_FILE = "sm90/d128_f16_multi_q/kernel.py"
LEGACY_ROW = "sdpa_fwd_prefill_sm90"


def in_domain(facts):
    from cudnn.sdpa.fwd.config_sm90 import MULTI_Q_GEOMETRY, MULTI_Q_THD_GEOMETRY

    return (
        facts.device_cc == (9, 0)
        and (facts.d_qk, facts.d_v) in (MULTI_Q_THD_GEOMETRY if facts.thd else MULTI_Q_GEOMETRY)
        and not (facts.invalid or facts.is_backward or facts.is_fp8 or facts.is_mxfp8)
        and facts.dtype in (data_type.HALF, data_type.BFLOAT16)
    )


@dataclass(frozen=True)
class Geometry:
    implementation: str = NAME
    template: str = TEMPLATE_NAME
    kernel_file: str = KERNEL_FILE
    lowering_row_name: str = LEGACY_ROW
    query_tile: int = 128
    kv_tile: int = 128
    cga: int = 1
    flavor: tuple = (128, 128)
    native_d64: bool = False
    runtime_scale: bool = False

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
            # None is an omitted public tuning value. The shared adapter resolves
            # it using the same persistent/causal-walk rule as standalone.
            scheduler=params.sched_policy if knobs.sched_policy is None else knobs.sched_policy,
            pack_gqa=bool(knobs.pack_gqa),
            split_kv=knobs.split_kv,
        )
        from .config import TemplateParams

        if type(params) is not TemplateParams:
            return config, f"compiled parameters belong to {type(params).__module__}, expected {TemplateParams.__module__}"
        return config, None if config == expected else f"expected {expected}"


def signed_runtime_scale(facts) -> bool:
    """Whether a plan takes a runtime attn_scale of any sign: the signed body runs on persistent THD only."""
    return bool(facts.dynamic_scale and facts.thd)


def geometry(facts) -> Geometry:
    """The geometry of ``facts``' head pair: D128's, or a wide pair's KV tile under its own flavor."""
    from cudnn.sdpa.fwd.config_sm90 import MULTI_Q_GEOMETRY, MULTI_Q_THD_GEOMETRY

    shape = (facts.d_qk, facts.d_v)
    geometries = MULTI_Q_THD_GEOMETRY if facts.thd else MULTI_Q_GEOMETRY
    if shape not in geometries:
        return Geometry()
    # THD compiles the signed runtime-scale body; dense keeps the constant plan's kernel (positive scale only).
    return Geometry(kv_tile=geometries[shape][0], flavor=shape, runtime_scale=signed_runtime_scale(facts))


def mismatch(facts, knobs):
    if not in_domain(facts):
        return "requires exact D128/V128 or D256/V256, dense D192/V192 or THD D64/V64 or D192/V128 FP16/BF16 on SM90"
    if knobs is not None:
        kv_tile = geometry(facts).kv_tile
        if (facts.d_qk, facts.d_v) == (128, 128) and (knobs.tile_m not in (None, 128) or knobs.tile_n not in (None, 128)):
            return "SM90 sdpa_fwd_sm90_d128_multi_q requires TILE_M=TILE_N=128"
        if knobs.tile_m not in (None, 128) or knobs.tile_n not in (None, kv_tile):
            return f"SM90 sdpa_fwd_sm90_d128_multi_q requires TILE_M=128, TILE_N={kv_tile} at D{facts.d_qk}"
        if knobs.cga not in (None, 1):
            return "SM90 sdpa_fwd_sm90_d128_multi_q requires one-CTA clusters"
        if knobs.pack_gqa:
            from cudnn.sdpa.fwd.config_sm90 import MULTI_Q_THD_PACK_GQA

            if not facts.thd or facts.has_paged_kv or (facts.d_qk, facts.d_v) not in MULTI_Q_THD_PACK_GQA:
                return f"SM90 sdpa_fwd_sm90_d128_multi_q packs GQA on nonpaged THD at {sorted(MULTI_Q_THD_PACK_GQA)} only"
            if facts.has_score_max or facts.has_score_sum_exp:
                return "SM90 sdpa_fwd_sm90_d128_multi_q stores score outputs unpacked only"
    return None


def declaration_mismatch(facts):
    # Common band and storage diagnostics run before graph-only body limits.
    # Pack/split are already refused by this owner's declared knob domains.
    from cudnn.sdpa.fwd.config_sm90 import d128_graph_decline, multi_q_graph_decline

    return d128_graph_decline(facts) if not facts.thd and (facts.d_qk, facts.d_v) == (128, 128) else multi_q_graph_decline(facts)
