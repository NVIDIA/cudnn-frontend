# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""One cell of the SM100 paged d128 GQA causal prefill study: what the graph declares and what a step runs.

A cell is a dict:
  dtype bf16|f16, g (GQA group), h_kv, b, s_q, s_kv (live maxima), page 16|32|64|128, pool hnd|nhd, qlay thd|padded,
  decl exact|none|bounded_wide|bounded_small, fill, qfill (ragged live lengths drawn in [fill*max, max]).

Declarations follow FlashInfer's cuDNN prefill (flashinfer/cudnn/prefill.py):
  exact          declared = live maxima, max_total_seq_len_q = live token total (THD only)
  none           declared = live maxima, no total
  bounded_wide   is_override_shape_enabled; (b, s_q, s_kv) declared as FlashInfer's default override cache shape
                 (batch max(4096, pow2 b); q / kv classes 1 | 128 | max(65536, pow2)); no total
  bounded_small  FlashInfer's bounded_ragged form (b <= 4, 2 <= s_q <= 1024, 2048 <= s_kv <= 32768, 4 s_q <= s_kv):
                 pow2 of (b, max(128, s_q), s_kv); total = min(declared capacity, live total)
Bounded graphs execute with the live Q / O / ragged-offset / seq_q shapes as overrides, as FlashInfer does; K/V pools,
page tables and the KV-length tensor are declared at the declared batch and overridden to the live one.
"""

import math

OVERRIDE_CACHE_BATCH, OVERRIDE_SHORT_SEQ, OVERRIDE_CACHE_SEQ_LONG = 4096, 128, 65536


def pow2(n):
    return 1 << (max(int(n), 1) - 1).bit_length()


def seq_class(s, is_q):
    if is_q and s == 1:
        return 1
    return OVERRIDE_SHORT_SEQ if s <= OVERRIDE_SHORT_SEQ else max(OVERRIDE_CACHE_SEQ_LONG, pow2(s))


def bounded_small_ok(c):
    return 1 <= c["b"] <= 4 and 2 <= c["s_q"] <= 1024 and 2048 <= c["s_kv"] <= 32768 and 4 * c["s_q"] <= c["s_kv"]


def live_lens(c):
    """Per-request (q, kv) live lengths, seeded per cell; maxima are c['s_q'], c['s_kv']; square cells keep q = kv."""
    import random

    rng = random.Random(hash((c["b"], c["s_q"], c["s_kv"], c["fill"], c["qfill"])) & 0xFFFFFFFF)
    kv = [c["s_kv"] if c["fill"] >= 1 else rng.randint(max(1, math.ceil(c["fill"] * c["s_kv"])), c["s_kv"]) for _ in range(c["b"])]
    kv[0] = c["s_kv"]  # the declared maximum is reached
    if c["s_q"] == c["s_kv"]:
        return list(kv), kv
    q = [c["s_q"] if c["qfill"] >= 1 else rng.randint(max(1, math.ceil(c["qfill"] * c["s_q"])), c["s_q"]) for _ in range(c["b"])]
    q[0] = c["s_q"]
    return q, [max(a, b) for a, b in zip(q, kv)]


def declared(c):
    """(B, S_q, S_kv, max_total_seq_len_q or None, override) the graph declares."""
    q, kv = live_lens(c)
    total = sum(q)
    d = c["decl"]
    if d == "exact":
        return c["b"], c["s_q"], c["s_kv"], (total if c["qlay"] == "thd" else None), False
    if d == "none":
        return c["b"], c["s_q"], c["s_kv"], None, False
    if d == "bounded_small":
        assert bounded_small_ok(c), c
        B, Q, K = pow2(c["b"]), pow2(max(128, c["s_q"])), pow2(c["s_kv"])
        return B, Q, K, min(B * Q, total), True
    if d == "bounded_wide":
        return max(OVERRIDE_CACHE_BATCH, pow2(c["b"])), seq_class(c["s_q"], True), seq_class(c["s_kv"], False), None, True
    raise ValueError(d)


def facts(c, cc, sm_count):
    """Host-side graph facts for the declared graph (the same fields graph_analyzer extracts)."""
    from types import SimpleNamespace

    import cudnn
    from cudnn.sdpa.graph_analyzer import SdpaGraphFacts

    B, Q, K, total, override = declared(c)
    h_kv, page, d = c["h_kv"], c["page"], 128
    st = (h_kv * page * d, page * d, d, 1) if c["pool"] == "hnd" else (page * h_kv * d, d, h_kv * d, 1)
    pool = SimpleNamespace(get_stride=lambda st=st: st)
    return SdpaGraphFacts(
        b=B,
        h_q=h_kv * c["g"],
        h_kv=h_kv,
        s_q=Q,
        s_kv=K,
        d_qk=d,
        d_v=d,
        dtype={"bf16": cudnn.data_type.BFLOAT16, "f16": cudnn.data_type.HALF}[c["dtype"]],
        causal=True,
        bottom_right=True,
        thd=c["qlay"] == "thd",
        padded=True,
        has_paged_kv=True,
        page_size=page,
        k_t=pool,
        v_t=pool,
        max_total_seq_len_q=total,
        shape_overrides=override,
        device_cc=tuple(cc),
        device_sm_count=sm_count,
    )
