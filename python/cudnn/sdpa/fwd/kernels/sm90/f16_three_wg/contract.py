# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Fixed SM90 three-warpgroup identity, with lightweight legality and geometry."""

from dataclasses import dataclass, replace
from cudnn import data_type

NAME = "sdpa_fwd_sm90_f16_three_wg"
TEMPLATE_NAME = "prefill_d512_f16"
KERNEL_FILE = "sm90/f16_three_wg/kernel.py"
LEGACY_ROW = "sdpa_fwd_prefill_sm90"
# A bounded dense plan (shape overrides) may split KV; its partials and combine follow the live (B, S_q)
# (the kernel's PREPARED_SPLIT_LIVE_S_Q), so its split serves a run shorter than the declaration.
BOUNDED_SPLIT = True


def in_domain(facts):
    return (
        facts.device_cc == (9, 0)
        and not (facts.invalid or facts.is_backward or facts.is_fp8 or facts.is_mxfp8)
        and facts.dtype in (data_type.HALF, data_type.BFLOAT16)
        and (
            (facts.d_qk, facts.d_v) != (64, 64)
            or (facts.has_score_max and not facts.thd)
            or facts.has_paged_kv
            or facts.has_sink
            or facts.window_left is not None
        )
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


def _same_tensor(a, b):
    return a is b or (a.get_uid() == b.get_uid() != 0)


def _score_mismatch(facts, knobs):
    """Why a THD graph's score_max / score_sum_exp cannot ride this body, or None.

    The kernel stores them beside Stats through Stats' own packed addressing, so the present Stats-like ports must share
    one declared layout and one ragged-offset tensor. Sink, bias, PackGQA, split-KV and paged KV are not wired with them."""
    for present, feature in (
        (facts.has_paged_kv, "paged KV"),
        (facts.has_sink, "a sink token"),
        (facts.has_bias, "an additive bias"),
        (knobs is not None and bool(knobs.pack_gqa), "PackGQA"),
        (knobs is not None and (knobs.split_kv or 1) > 1, "split-KV"),
    ):
        if present:
            return f"score_max / score_sum_exp are not wired with {feature} on this body"
    ports = [t for t in (facts.stats_t, facts.score_max_t, facts.score_sum_exp_t) if t is not None]
    ref = ports[0]
    for port in ports:
        if getattr(port, "ragged_offset", None) is None:
            return "score_max / score_sum_exp need ragged offsets on every Stats-like port (packed Stats)"
        if port.get_data_type() != data_type.FLOAT:
            return "score_max / score_sum_exp must be FP32"
        if tuple(port.get_dim()) != tuple(ref.get_dim()) or tuple(port.get_stride()) != tuple(ref.get_stride()):
            return "score_max / score_sum_exp must share Stats' declared dims and strides"
        if int(port.get_ragged_offset_multiplier() or 1) != int(ref.get_ragged_offset_multiplier() or 1) or not _same_tensor(
            port.ragged_offset, ref.ragged_offset
        ):
            return "score_max / score_sum_exp must share Stats' ragged-offset tensor"
    return None


def mismatch(facts, knobs):
    if not in_domain(facts):
        return "requires SM90 FP16/BF16 forward and paged KV, a sink, a window or dense score_max at exact D64"
    if (facts.d_qk, facts.d_v) == (64, 64) and not (facts.has_score_max and not facts.thd):
        from cudnn.sdpa.fwd.placement import DECODE_SHAPED_MAX_S_Q

        # Unpacked, unsplit paged D64 also serves prefill.
        tuned = knobs is not None and (knobs.pack_gqa or (knobs.split_kv or 1) > 1)
        if not facts.has_paged_kv or (tuned and not facts.thd):
            if facts.thd or facts.has_bias or not (facts.h_q > facts.h_kv and 0 < facts.s_q <= min(DECODE_SHAPED_MAX_S_Q, facts.s_kv)):
                return "D64 three-WG decode requires short dense GQA queries within the KV length and no bias"
    if facts.thd and (facts.has_score_max or facts.has_score_sum_exp):
        reason = _score_mismatch(facts, knobs)
        if reason is not None:
            return reason
    if getattr(facts, "kv_dtype", None) in (data_type.FP8_E4M3, data_type.FP8_E5M2):
        # The producer warpgroup widens raw FP8 tiles whole, one TMA box per page part.
        if facts.has_paged_kv and facts.page_size and facts.page_size < 8:
            return "FP8 K/V needs pages of at least 8 tokens"
        if facts.thd and not facts.has_paged_kv:
            return "FP8 K/V over nonpaged THD runs the batch-invariant class"
        if facts.has_bias or facts.has_score_max or facts.has_score_sum_exp:
            return "FP8 K/V runs without a bias or score outputs"
    if knobs is not None:
        if knobs.tile_m not in (None, 64) or knobs.tile_n not in (None, 64):
            return "SM90 sdpa_fwd_sm90_f16_three_wg requires TILE_M=TILE_N=64"
        if knobs.cga not in (None, 1):
            return "SM90 sdpa_fwd_sm90_f16_three_wg requires one-CTA clusters"
    return None
