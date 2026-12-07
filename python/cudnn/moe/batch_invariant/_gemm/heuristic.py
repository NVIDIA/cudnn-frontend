# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0

"""Rank grouped GEMM tiles using the dense model's part data and memory traffic estimate.

The grouped epilogue cost depends on the activation chain and the output element width.
Ranking uses the nominal part scaled to the input device's SM count. The launch separately
queries the input device's actual cluster capacity.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

from cudnn.gemm.batch_invariant._heuristic import CONSTANTS, PART_TABLE, decode_sane as decode_sane, hbm_traffic
from cudnn.moe.batch_invariant._gemm.generator import Knobs
from cudnn.moe.batch_invariant._gemm.spec import A_ELEM_BITS_OF, B_ELEM_BITS_OF, BLOCK_K, FP8_BLOCKSCALE_FMTS, MMA_K_OF, MMA_RATE_OF

FAMILY_OF_CC = {(10, 0): "sm_100", (10, 3): "sm_103", (10, 7): "sm_107"}


def family_of(cc: Tuple[int, int]) -> str:
    """The architecture family of a compute capability; the API passes the operand device's. The family selects the
    block-scaled classes' instruction (`schedule.mx_class_for`), hence the bits, so an unlisted capability raises instead
    of borrowing a family."""
    from cudnn.moe.batch_invariant._support import BatchInvariantUnsupportedError

    key = (int(cc[0]), int(cc[1]))
    if key not in FAMILY_OF_CC:
        raise BatchInvariantUnsupportedError(f"batch_invariant: compute capability {key} is not a part of the mode; the parts are {sorted(FAMILY_OF_CC)}")
    return FAMILY_OF_CC[key]


def estimate_cycles(
    k: Knobs,
    M: int,
    N: int,
    K: int,
    chunks: int,
    b_major: str,
    in_fmt: str,
    family: str,
    sm_count: Optional[int],
    out_bytes: int = 2,
    c: Optional[Dict[str, float]] = None,
    epi_tile_cycles: float = 0.0,
) -> float:
    """SM-cycles of the launch for record ``k`` at the shape: waves of CTA tiles over the part's co-resident cluster
    capacity, each the slower of its MMA and its L2 -> SMEM traffic per k-step plus a floor -- and no shorter than
    ``epi_tile_cycles``, a caller's per-tile epilogue work (the accumulator stages overlap a tile's epilogue with the next
    tile's mainloop, so a tile costs the longer of the two; 0 for the dense bodies) -- bounded below by the shared
    L2 fabric and by the operands' HBM bytes, plus the stall of the bytes the scheduler's tile order fetches again
    (`hbm_traffic`) beyond what the body's duration streams unnoticed, the epilogue and (workspace split) the fixup;
    raster, swizzle and 2-CTA adjustments multiply. ``b_major`` does not enter the estimate (the narrow-tile cost is
    measured alike in both layouts); the layout selects the space. Lower is better, with infinity for a record that cannot tile the shape."""
    p = c or CONSTANTS
    part = PART_TABLE.get(family, PART_TABLE["sm_107"])
    sms = sm_count or part.sm_count
    cap = {size: max(1, round(count * sms / part.sm_count)) for size, count in part.capacity}
    tm, tn = k.mma_tiler_mn
    cm, cn = k.cluster_shape_mn
    group = 2 if k.use_2cta_instrs else 1
    rows = tm // group
    # the kernel-side operands' widths in bytes: the swapped decode record computes C^T with the weight as the kernel's A
    ea, eb = A_ELEM_BITS_OF[in_fmt] / 8.0, B_ELEM_BITS_OF[in_fmt] / 8.0
    if k.swap_ab:
        ea, eb = eb, ea
    kk = MMA_K_OF[in_fmt]
    rate = part.mma_flop_per_clk * MMA_RATE_OF[in_fmt]  # the 8-bit kinds: twice the dense bf16 rate
    # the swapped decode record computes C^T: the kernel's rows are the weights' N, its columns the tokens' M
    pm, pn = (N, M) if k.swap_ab else (M, N)
    m_tiles = -(-pm // tm)
    n_tiles = -(-pn // tn)
    if m_tiles == 0 or n_tiles == 0:
        return float("inf")
    ws = (
        chunks > 1 and not k.cta_chunks and k.cluster_k == 1
    )  # workspace split: `chunks` work items per tile and a fixup kernel (the in-CTA and in-cluster folds store directly)
    items = chunks if ws else 1
    ctas_m = m_tiles * group
    pad_m = -(-ctas_m // cm) * cm
    pad_n = -(-n_tiles // cn) * cn
    clusters = pad_m * pad_n // (cm * cn) * items
    # the in-cluster split record puts its `cluster_k` chunk CTAs in one cluster per tile: the cluster the hardware
    # co-schedules is that many times the (M, N) cluster, and every CTA of it streams its own K slice
    size = cm * cn * k.cluster_k
    capacity = cap.get(size) or max(1, sms // size)
    waves = -(-clusters // capacity)
    ksteps = max(1.0, (K / (chunks if (ws or k.cluster_k > 1) else 1)) / kk)
    flops = 2.0 * rows * tn * kk
    mma_eff = 1.0 if rows >= 128 else p["rows64_eff"]
    mma_cycles = flops / (rate * mma_eff)
    # a narrow N tile (the CTA's share tn / group, in bytes of a one-byte element): its B box wastes transactions for a
    # row-major weight and each MMA's A-operand read is amortised over fewer MACs in either layout; the cost is measured
    # alike in both layouts, per MMA column: a 4-bit element is a column like an 8-bit one
    wb = tn / group * max(eb, 1.0)
    b_eff = p["eff16b"] if wb <= 16 else p["eff32b"] if wb <= 32 else p["eff64b"] if wb <= 64 else 1.0
    if k.swap_ab:
        b_eff = 1.0  # the swapped record's narrow tile is the token tile, one per CTA for the whole K: no such cost is measured for it
    a_bytes = rows * kk * ea / (cn ** p["mcast_pow"])
    b_bytes = tn * kk * eb / (cm ** p["mcast_pow"]) / b_eff
    step = max(mma_cycles, (a_bytes + b_bytes) / part.load_bytes_per_clk) + p["step_floor"]
    if in_fmt in FP8_BLOCKSCALE_FMTS:
        # the block-scale class promotes every accumulator element of the CTA tile once per K block (two promotion warpgroups:
        # a TMEM read and a packed fma per element pair) and ends every block in an accumulator hand-off: the promotion warps
        # wait for the stage, load it, fold, fence and release it before the MMA warp may reuse it. The pass is one more
        # per-k-step term next to the MMA and the operand traffic: a fixed hand-off chain (its latency does not shrink with
        # the tile, so at decode every tile of one wave costs the same per block and the narrowest one-wave tile wins) plus
        # the tile's bytes at the pass rate. In the 2-CTA pair the stage is released by both CTAs' promotion warps and the
        # leader's MMA waits for the peer's arrive across the cluster, so the pair's chain is longer by that remote arrive.
        handoff = p["promote_handoff_clk"] + (p["promote_pair_clk"] if k.use_2cta_instrs else 0.0)
        promote = (handoff + rows * tn * 4.0 / p["promote_bytes_per_clk"]) / (BLOCK_K // kk)
        step = (
            max(
                mma_cycles,
                (a_bytes + b_bytes) / part.load_bytes_per_clk,
                promote,
            )
            + p["step_floor"]
        )
    body = waves * max(ksteps * step, epi_tile_cycles)
    active = ctas_m * n_tiles * items * k.cluster_k
    l2_total = active * ksteps * (a_bytes + b_bytes) / (part.load_bytes_per_clk * sms * p["l2_frac"])
    body = max(body, l2_total)
    epi = waves * rows * tn * (4.0 if ws else out_bytes) / part.load_bytes_per_clk
    if k.cluster_k > 1:
        # the in-cluster fold: the owning CTA of every tile reads the other chunks' fp32 partial tiles from its partners
        epi += waves * (k.cluster_k - 1) * rows * tn * 4.0 / p["fold_rate"]
    fix = (M * N * (chunks * 4.0 + out_bytes)) / (part.hbm_bytes_per_clk * sms) + p["fixup_floor"] if ws else 0.0
    hbm_bytes = hbm_traffic(
        pm,
        pn,
        K,
        eb,
        out_bytes,
        cm * rows,
        cn * tn,
        pad_m // cm,
        pad_n // cn,
        items,
        capacity,
        k.swizzle_size,
        k.raster_along,
        p["l2_resident"] * part.l2_bytes,
        ea,
    )
    unique = (pm * K * ea + K * pn * eb) + pm * pn * out_bytes
    bw = part.hbm_bytes_per_clk * sms
    # the operands' own bytes bound the launch from below (overlapped with the body). The bytes the tile order fetches
    # again are hidden while the HBM is lightly loaded: a fraction `absorb` of the body's time streams them at no cost
    # (less what the operands themselves already take); beyond that the pipeline stalls and `refetch` x the remainder
    # adds to the launch
    slack = max(0.0, p["absorb"] * body - unique / bw)
    t = max(body + epi, unique / bw) + p["refetch"] * max(0.0, (hbm_bytes - unique) / bw - slack) + fix
    # L2 locality. Raster: along the axis with fewer tiles (consecutive CTAs then share the larger operand's panel); the
    # wrong choice costs more the more unbalanced the tile grid. Swizzle: groups of ``swizzle_size`` tiles along the slow
    # axis; a group larger than that axis leaves CTAs idle (the overrun), a valid group helps only when many tiles are in
    # flight on both axes.
    imbalance = max(m_tiles, n_tiles) / min(m_tiles, n_tiles)
    if m_tiles > 1 and n_tiles > 1 and imbalance >= p["raster_min"]:
        good_raster = (k.raster_along == "m") == (m_tiles < n_tiles)
        if not good_raster:
            t *= imbalance ** p["raster_pow"]
    sw = k.swizzle_size
    if sw > 1:
        axis = n_tiles if k.raster_along == "m" else m_tiles
        if sw > axis:
            t *= (sw / axis) ** p["overrun_pow"]
        else:
            t *= p["sw_gain"] if (waves > 1 and min(m_tiles, n_tiles) >= 8) else p["sw_pen"]
            if axis % sw:
                t *= p["sw_partial"]
    if k.use_2cta_instrs and in_fmt not in FP8_BLOCKSCALE_FMTS:
        # the pair's halved per-CTA issue; not for the block-scale class, whose pair runs its promotion in lockstep (the
        # accumulator hand-off above is pair-wide: the block cannot be shorter than either CTA's promotion pass)
        t *= p["two_cta"]
    return t
