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
