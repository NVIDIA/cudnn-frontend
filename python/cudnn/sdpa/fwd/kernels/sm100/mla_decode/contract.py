# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Absorbed-MLA decode (D576/V512, one latent KV head) on SM100/SM103: identity, domain and split rule.

The kernels are the CuTe DSL MLA decode kernels vendored from FlashInfer (PORTING.md). They read V as the 512-element
prefix of the K latent through the K block table, so the graph's V must be that view: same pool strides and block-table
strides here, same storage at execute (``host``).
"""

NAME = "sdpa_fwd_sm100_mla_decode"
FP8_NAME = "sdpa_fwd_sm100_mla_decode_fp8"
LATENT, ROPE = 512, 64
D_SHAPE = (LATENT + ROPE, LATENT)
TILE_M, TILE_N, CGA = 128, 128, 2
MAX_HEADS = 128
MAX_S_Q = 16
MAX_SPLITS = 48
_ARCHES = ((10, 0), (10, 3))


def in_domain(facts) -> bool:
    """The graphs this body owns: absorbed-MLA decode/MTP on a paged latent cache, any precision it may serve."""
    return (
        facts.device_cc in _ARCHES
        and not facts.is_backward
        and (facts.d_qk, facts.d_v) == D_SHAPE
        and facts.h_kv == 1
        and facts.has_paged_kv
        and 1 <= facts.s_q <= MAX_S_Q
    )


def _strides(t):
    return tuple(int(x) for x in t.get_stride())


def mismatch(facts, knobs, fp8: bool):
    """First reason the body cannot serve ``facts`` under ``knobs``, else None."""
    if not in_domain(facts):
        return "serves absorbed-MLA decode only: SM100/SM103, D576/V512, one KV head, paged KV, S_q <= 16"
    if fp8 != facts.is_fp8 or facts.is_mxfp8:
        return "precision is owned by the other MLA decode engine" if not facts.is_mxfp8 else "MXFP8 is not served"
    if not facts.uniform_dtype:
        return "Q, K and V must share one dtype"
    if facts.h_q > MAX_HEADS:
        return f"at most {MAX_HEADS} query heads per KV head"
    if facts.thd or facts.has_cu_seq_len:
        return "dense queries only (no ragged Q)"
    if facts.dynamic_scale:
        return "attn_scale must be a host scalar"
    for flag, label in (
        (facts.has_bias, "bias"),
        (facts.has_dropout, "dropout"),
        (facts.has_score_mod, "score_mod"),
        (facts.has_alibi, "alibi"),
        (facts.has_block_mask, "block mask"),
        (facts.has_kv_mask, "kv_mask"),
        (facts.has_sink, "sink"),
        (facts.wants_stats, "Stats output"),
        (facts.has_score_max or facts.has_score_sum_exp, "score statistics"),
        (facts.window_left is not None or facts.right_band_widening, "sliding window"),
    ):
        if flag:
            return f"{label} is not served"
    if fp8:
        if facts.amax_s_t is not None and not facts.amax_s_t.get_is_virtual():
            return "Amax_S output is not served (P is quantized unscaled)"
        if any(t is None for t in (facts.descale_q_t, facts.descale_k_t, facts.descale_v_t, facts.scale_o_t)):
            return "per-tensor FP8 needs descale_q, descale_k, descale_v and scale_o"
    if facts.s_q > 1 and not (facts.causal and facts.bottom_right):
        return "S_q > 1 requires the bottom-right causal mask (MTP)"
    ps = facts.page_size
    if ps <= 1 or TILE_N % ps:
        return "page size must divide 128"
    if not facts.padded or facts.seq_kv_t is None:
        return "per-request KV lengths (seq_len_kv) are required"
    # Q/O rows flatten (token, head): the token stride must be H head strides, the head dim innermost.
    q, o = _strides(facts.q_t), _strides(facts.o_t)
    if q[3] != 1 or (facts.s_q > 1 and q[2] != facts.h_q * q[1]):
        return "Q must be [B, S_q, H, D] in memory (token stride = H x head stride, head dim innermost)"
    if o != (facts.s_q * facts.h_q * LATENT, LATENT, facts.h_q * LATENT, 1):
        return "O must be compact [B, S_q, H, 512] in memory"
    k, v = _strides(facts.k_t), _strides(facts.v_t)
    if k[3] != 1 or v != k:
        return "V must be the 512-element prefix view of the K latent pool (same strides)"
    kt, vt = _strides(facts.paged_k_table_t), _strides(facts.paged_v_table_t)
    width = int(facts.paged_k_table_t.get_dim()[2])
    if kt != vt or kt[2] != 1 or (facts.b > 1 and kt[0] != width):
        return "K and V share one compact [B, pages] block table"
    if facts.b > 1 and _strides(facts.seq_kv_t)[0] != 1:
        return "seq_len_kv must be a compact [B] tensor"
    if knobs is not None:
        for value, allowed, label in (
            (knobs.tile_m, TILE_M, "tile_m"),
            (knobs.tile_n, TILE_N, "tile_n"),
            (knobs.cga, CGA, "cga"),
        ):
            if value not in (None, allowed):
                return f"{label} is fixed at {allowed}"
        if knobs.pack_gqa is False:
            return "the body always packs the heads into M"
        if knobs.split_kv is not None and not 1 <= knobs.split_kv <= MAX_SPLITS:
            return f"split_kv must be in [1, {MAX_SPLITS}]"
        if knobs.cluster_reduce or knobs.swap_ab or knobs.warp_spec_cfg:
            return "cluster_reduce / swap_ab / warp_spec_cfg are not knobs of this body"
    return None


def q_tiles(h_q: int, s_q: int) -> int:
    return -(-(h_q * s_q) // TILE_M)


def choose_split(b: int, h_q: int, s_q: int, s_kv: int, sm_count: int) -> int:
    """KV splits per (request, query tile): fill the 2-CTA clusters, at most 48, and never an empty trailing split.

    The rule of the vendored kernels' upstream launcher, restated: half the SMs per unit of work, capped at 48."""
    units = b * q_tiles(h_q, s_q)
    split = max(1, min(sm_count // (2 * units), MAX_SPLITS))
    kv_tiles = -(-s_kv // TILE_N)
    per = -(-kv_tiles // split)
    return max(1, -(-kv_tiles // per))
