# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Which SM100 FP8 / MXFP8 backward body a declaration runs; no runtime imports."""

D192_FP8 = "sdpa_bwd_sm100_d192_fp8"  # the dK/dV + dQ pair at (192, 128): one body, its own row
D128_FP8_ROW = "sdpa_bwd_sm100_d128_fp8"
D128_FP8_PAIR = "sdpa_bwd_sm100_d128_fp8_pair"
D128_FP8_ACCUMULATION = "sdpa_bwd_sm100_d128_fp8_accumulation"
MXFP8_ROW = "sdpa_bwd_sm100_mxfp8"
MXFP8_PAIR = "sdpa_bwd_sm100_mxfp8_pair"
D256_MXFP8 = "sdpa_bwd_sm100_d256_mxfp8"
D256_FP8 = "sdpa_bwd_sm100_d256_fp8"  # the D256 MXFP8 chain in per-tensor mode: its own row
# api_dsl_mxfp8_sm100._PAIR_ROUTE: the heads the MXFP8 row runs on the pair in block-scale mode.
MXFP8_PAIR_HEADS = ((64, 64), (128, 128), (192, 128))


def d128_fp8_on_pair(d, window_left, deterministic):
    """Unwindowed D128 runs the pair, and so does every deterministic graph: the accumulation body's dQ is atomic."""
    return (window_left is None and d == 128) or bool(deterministic)


def kernel_window(window_left, s_q, s_kv):
    """The quantized kernels' left window in keys (0 = none). A window as wide as the longer sequence masks no score, so a
    wider one is clamped there: the kernels form key-range endpoints from it in Int32, and a window near 2**31 wraps them."""
    return 0 if window_left is None else min(int(window_left), max(int(s_q), int(s_kv))) + 1


def d128_fp8_pair_serves_window(window_left, s_q, s_kv):
    """The pair's dQ consumer waits for a first K stage even when a query tile's window holds no key."""
    return window_left is None or s_q <= s_kv + window_left


def select_d128_fp8(facts, accumulation_serves=True):
    """The legal bodies, default first. Every packed THD graph and the :func:`d128_fp8_on_pair` dense graphs run the pair.
    Any other graph defaults to the accumulation body, and the pair stays a candidate wherever it serves the graph, since
    determinism unspecified is no constraint. ``accumulation_serves`` is False where only the pair takes the graph."""
    if facts.thd or d128_fp8_on_pair(facts.d_qk, facts.window_left, facts.deterministic):
        return D128_FP8_PAIR
    pair = d128_fp8_pair_serves_window(facts.window_left, facts.s_q, facts.s_kv)
    if not accumulation_serves:
        return D128_FP8_PAIR if pair else D128_FP8_ACCUMULATION
    return (D128_FP8_ACCUMULATION, D128_FP8_PAIR) if pair else D128_FP8_ACCUMULATION


def select_mxfp8(facts):
    """api_dsl_mxfp8_sm100._pair_route: the pair heads run the pair in block-scale mode; D256 runs its own chain."""
    return MXFP8_PAIR if (facts.d_qk, facts.d_v) in MXFP8_PAIR_HEADS else D256_MXFP8


FP8_PAIR_SPLITS = (1, 2, 4, 8, 16)
"""Head splits of the FP8 pair's dK / dV kernel (``SdpaBwdKnobs.split_k``): CTAs per (key tile, KV head)."""


def fp8_pair_splits_serve(d, window_left, thd):
    """The split stages fp32 dK / dV tiles in the output region, which only D64 has room for; dense, unwindowed graphs."""
    return d == 64 and window_left is None and not thd


# Fraction of one wave of (key tile, KV head, split) CTAs the default split aims for; causal tiles are uneven, so their
# target is two waves for the CLC scheduler to balance.
_FP8_PAIR_SPLIT_WAVE = 0.85


def fp8_pair_split(batch, heads_kv, ratio, skv, causal, sms, batch_invariant=False):
    """The default head split: the smallest member of FP8_PAIR_SPLITS dividing ``ratio`` that fills the target CTA count,
    else the largest such member. The split follows the batch, so its bytes may change with the batch; a graph that requests
    batch invariance gets the batch-1 split for every batch."""
    splits = [split for split in FP8_PAIR_SPLITS if ratio % split == 0]
    if not sms or sms <= 0:
        return 1
    ctas = (1 if batch_invariant else batch) * heads_kv * ((skv + 127) // 128)
    target = _FP8_PAIR_SPLIT_WAVE * sms * (2 if causal else 1)
    return next((split for split in splits if ctas * split >= target), splits[-1])


def fp8_pair_split_mismatch(facts, requested):
    """Why the pair declines a requested ``split_k`` for this graph, or None."""
    split = None if requested is None else requested.split_k
    if split is None or split == 1:
        return None
    if not fp8_pair_splits_serve(facts.d_qk, facts.window_left, facts.thd):
        return "split_k > 1 serves dense unwindowed D64 graphs only"
    if (facts.h_q // facts.h_kv) % split:
        return f"split_k={split} must divide H_q / H_kv = {facts.h_q // facts.h_kv}"
    return None
