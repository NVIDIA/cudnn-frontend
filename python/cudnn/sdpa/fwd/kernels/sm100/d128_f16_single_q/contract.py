# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT

"""Fixed half single-Q body with D64/D128 and D192 geometry variants."""

from dataclasses import dataclass, replace

from cudnn import data_type
from ..d192_half_contract import in_domain as in_d192_domain
from ..small_half_contract import in_domain as in_small_domain

NAME = "sdpa_fwd_sm100_d128_single_q"
TEMPLATE_NAME = "decode_d128_f16"
KERNEL_FILE = "sm100/d128_f16_single_q/kernel.py"
LEGACY_ROW = "sdpa_fwd_prefill_sm100"

# The in-launch reduction of the split partials (the engine's CLUSTER_K_REDUCE knob; kernel.py compile(cluster_combine=True)): one
# unit's chunks form one thread-block cluster and reduce with the separate pass's lean group, which holds 8 splits.
CLUSTER_REDUCE_SPLITS = (2, 8)
# The compute capabilities the form has run on. Another part of the line stays declined until a device run exists for it.
CLUSTER_REDUCE_VERIFIED_CCS = ((10, 0), (10, 3))


def cluster_reduce_decline(
    *, device_cc, d_flavor, split_kv, sched_policy, thd=False, has_sink=False, stats_log2=False, gated=False, o_matches_qkv=True, uniform_kv=True, use_pdl=False
):
    """Why ``CLUSTER_K_REDUCE=1`` is not served for this D128 single-Q plan, or None.

    The one statement of the form's domain: the engine row (:func:`mismatch`), the heuristics' proposal and the standalone adapter's
    support check all read it.  ``d_flavor`` is the kernel flavor the graph rides (64 or 128) and ``o_matches_qkv`` whether O is stored
    in the Q/K/V half type.  A graph outside it keeps its two-launch and unsplit plans; only the request is declined."""
    lo, hi = CLUSTER_REDUCE_SPLITS
    if tuple(device_cc) not in CLUSTER_REDUCE_VERIFIED_CCS:
        return "CLUSTER_K_REDUCE=1 on the D128 single-Q tile is verified on compute capability 10.0 and 10.3 only; it is unverified on this device"
    if d_flavor != 128:
        return "CLUSTER_K_REDUCE=1 is implemented on the D128 flavor of the single-Q tile"
    if not lo <= split_kv <= hi:
        return f"CLUSTER_K_REDUCE=1 needs {lo} to {hi} KV chunks (SPLIT_KV) in one thread-block cluster"
    if sched_policy not in (None, 0):
        return "CLUSTER_K_REDUCE=1 runs one unit per CTA on the natural grid (SCHED_POLICY=0)"
    if thd or has_sink or stats_log2 or gated or not o_matches_qkv or not uniform_kv:
        return (
            "CLUSTER_K_REDUCE=1 does not carry THD queries, a sink, base-2 Stats, an epilogue gate, a quantized output or FP8 K/V; "
            "the separate reduction pass folds those"
        )
    if use_pdl:
        return "CLUSTER_K_REDUCE=1 has no programmatic-dependent-launch form"
    return None


@dataclass(frozen=True)
class Geometry:
    implementation: str = NAME
    template: str = TEMPLATE_NAME
    kernel_file: str = KERNEL_FILE
    lowering_row_name: str = LEGACY_ROW
    query_tile: int = 128
    cga: int = 1
    cluster_m: int = 1
    cta_group: int = 1
    decode_q_tile: int = 0
    d_flavor: int = 128
    head_dim: int = 192
    early_q: bool = False
    # The split count is a launch argument (TemplateParams.runtime_split): SM100/SM103 D128 THD split.
    runtime_split: bool = False
    # SPLIT_KV_RUNTIME: the kernel chooses the count on the device (TemplateParams.device_split).
    device_split: bool = False
    # The device count rule (TemplateParams.device_split_model): 1 on cc 10.0, 0 elsewhere.
    device_split_model: int = 0

    @property
    def pack_gqa_requires_divisible(self):
        # The D64 and D128 flavors pack the whole group when it fits the Q tile; the rows past (128 // G) * G stay dead.
        return self.d_flavor not in (64, 128)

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
        if self.runtime_split and params.thd_varlen and params.split_kv > 1 and not params.batch_invariant:
            params = replace(params, split_kv=2, runtime_split=True, device_split=self.device_split, device_split_model=self.device_split_model)
        return replace(
            params,
            d_flavor=self.d_flavor,
            single_q_head_dim=self.head_dim,
            cta_mma=1,
            decode_tile=self.d_flavor == 64,
            decode_quad=False,
            decode_q_tile=0,
            early_q=self.early_q,
            dual_kv_stream=False,
        )


def small_geometry(facts, knobs, *, d_flavor=None):
    """Local geometry of an already-selected single-Q implementation."""
    d_flavor = (64 if max(facts.d_qk, facts.d_v) <= 64 else 128) if d_flavor is None else d_flavor
    split_on = knobs is not None and (knobs.split_kv or 1) > 1
    ragged_q = bool(facts.thd and facts.has_paged_kv and facts.s_q == 1)
    early_q = facts.device_cc in ((10, 0), (10, 3)) and (not facts.thd or (facts.device_cc == (10, 0) and d_flavor == 128 and split_on))
    # K/V side scales (NVFP4 block scales, per-key scales) keep the compile-time split count: _host_split binds no scale pointers.
    side_scales = facts.kv_block_descale_k_t is not None or facts.kv_descale_token_head
    runtime_split = facts.device_cc in ((10, 0), (10, 3)) and facts.thd and not ragged_q and d_flavor == 128 and split_on and not side_scales
    device_split = runtime_split and bool(knobs is not None and knobs.split_kv_runtime)
    model = 1 if device_split and facts.device_cc == (10, 0) else 0
    return Geometry(d_flavor=d_flavor, head_dim=128, early_q=early_q, runtime_split=runtime_split, device_split=device_split, device_split_model=model)


def mismatch(facts, knobs):
    if not (in_d192_domain(facts) or in_small_domain(facts)):
        return "half single-Q requires supported dtypes and a D32/D64/D128 or D192/V128 covering geometry on SM100/SM103"
    if facts.has_bias or facts.has_kv_mask or facts.has_score_max or facts.has_score_sum_exp:
        return "half single-Q has no bias, KV-mask or score-output stores"
    if facts.has_paged_kv and facts.page_size < 8:
        # The gather stage writes whole 128-element FP16 / BF16 rows.
        if (facts.d_qk, facts.d_v) != (128, 128):
            return "half single-Q gathers pages below 8 keys on the D128 tile only"
        if facts.kv_dtype not in (data_type.HALF, data_type.BFLOAT16):
            return "half single-Q gathers pages below 8 keys for FP16 / BF16 K/V only"
    if knobs is not None:
        if knobs.cga not in (None, 1) or knobs.tile_m not in (None, 128) or knobs.tile_n not in (None, 128):
            return "half single-Q requires a 128x128 physical tile and TILE_CGA_M=1"
    if in_d192_domain(facts):
        if not facts.thd or facts.has_paged_kv:
            return "D192 single-Q requires nonpaged THD queries"
        if knobs is not None and knobs.pack_gqa:
            return "D192 single-Q requires unpacked heads"
    elif facts.thd and knobs is not None and (knobs.split_kv or 1) == 1:
        if max(facts.d_qk, facts.d_v) > 64 or not facts.has_paged_kv or knobs.pack_gqa or facts.s_q > 128:
            return "small-head single-Q THD requires split-KV, or unpacked paged D64 with at most 128 query rows"
    if knobs is not None and knobs.cluster_reduce:
        return cluster_reduce_decline(
            device_cc=facts.device_cc,
            d_flavor=64 if max(facts.d_qk, facts.d_v) <= 64 else (192 if in_d192_domain(facts) else 128),
            split_kv=knobs.split_kv or 1,
            sched_policy=knobs.sched_policy,
            thd=facts.thd,
            has_sink=facts.has_sink,
            stats_log2=facts.has_stats_log2,
            gated=facts.has_epilogue_gate,
            o_matches_qkv=facts.dtype_o in (None, facts.dtype),
            uniform_kv=facts.uniform_dtype,
        )
    return None
