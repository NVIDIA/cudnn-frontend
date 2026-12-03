# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The per-row arithmetic of the SM90 batch-invariant SDPA class, shared by every body that computes it.

A body hands :func:`tile_step` one lane's share of one absolute 64-key tile of one row: its 16 keys ``8j + 2q + e``
(``q`` the lane in its quad, ``j`` = 0..7, ``e`` = 0, 1), as scores in slot order ``(j, e)`` with the invalid ones
already set to the sentinel. With ``c = scale * log2(e)``, every operation explicitly rounded (``frost.tile_dsl.fp_rn``):

- ``m' = max(m, max of the tile's valid scores)``, exact;
- ``alpha = ex2(m*c - m'*c)``, two products and an add; 0 when the state had no valid score, 1 when the row still has none;
- ``p = ex2(fma(s, c, -m'*c))``, +0 for an invalid score;
- ``r`` = the adjacent-pairs tree over the lane's 16 keys in slot order, then the quad butterfly at offsets 1 and 2;
- ``l' = fma(l, alpha, r)`` (``r`` alone on a chunk's first step).

The O side is the caller's: ``O = O * alpha`` (unless first), then the PV of the cast probabilities, 16 keys per step,
ascending. :func:`merge` folds a finished chunk into the merged state; :func:`normalize` is the finalization.
"""

import cutlass
import cutlass.cute as cute
from cutlass.experimental import primitives as prims

from cudnn.frost.tile_dsl import fp_rn
from cudnn.sdpa.fwd.kernels.sm90._common_hopper import LN2, LOG2_E, quad_reduce


@cute.jit
def tile_step(scores, validity, old_m, old_l, c, neg_c, p_zero, is_first: cutlass.Constexpr):
    """One class tile step on one lane's 16 keys of one row; returns ``(m', alpha, l', probabilities)``.

    ``scores`` is a list of 16 FP32 values (invalid ones already the sentinel ``-inf``), ``validity`` 8 pairs of
    Booleans. ``is_first``: the chunk state is the init state at compile time (no history to join or rescale).
    """
    sentinel, zero = cutlass.Float32(-cutlass.Float32.inf), cutlass.Float32(0.0)
    chains = list(scores[:4])
    for k in cutlass.range_constexpr(2, 8):
        chain = 2 * (k % 2)
        chains[chain] = cute.arch.fmax(chains[chain], scores[2 * k])
        chains[chain + 1] = cute.arch.fmax(chains[chain + 1], scores[2 * k + 1])
    current = cute.arch.fmax(cute.arch.fmax(chains[0], chains[1]), cute.arch.fmax(chains[2], chains[3]))
    if cutlass.const_expr(not is_first):
        current = cute.arch.fmax(current, old_m)
    current = quad_reduce(current, "max")
    alive = current != sentinel
    neg_m = fp_rn.mul(current if alive else zero, neg_c)
    factor = cutlass.Float32(1.0)
    if cutlass.const_expr(not is_first):
        if alive:
            factor = zero
            if old_m != sentinel:
                factor = fp_rn.ex2(fp_rn.add(fp_rn.mul(old_m, c), neg_m))
    probabilities = []
    for k in cutlass.range_constexpr(8):
        valid0, valid1 = validity[k]
        p0, p1 = p_zero, p_zero
        if valid0:
            p0 = fp_rn.ex2(fp_rn.fma(scores[2 * k], c, neg_m))
        if valid1:
            p1 = fp_rn.ex2(fp_rn.fma(scores[2 * k + 1], c, neg_m))
        probabilities += [p0, p1]
    tile_sum = fp_rn.tree_sum(probabilities)
    for step in cutlass.range_constexpr(2):
        peer = prims.shfl_sync(thread_mask=0xFFFFFFFF, val=tile_sum, offset=1 << step, mask_and_clamp=0x1F, kind=prims.Shfl.BFLY)
        tile_sum = fp_rn.add(tile_sum, peer)
    new_l = tile_sum
    if cutlass.const_expr(not is_first):
        new_l = fp_rn.fma(old_l, factor, tile_sum)
    return current, factor, new_l, probabilities


@cute.jit
def merge(big_m, big_l, chunk_m, chunk_l, c, neg_c):
    """Fold a finished chunk ``(m_c, l_c)`` into the merged ``(M, L)``; returns ``(M', L', a1, a2)`` with
    ``O' = fma(O_c, a2, O * a1)`` for the caller's O. ``a1`` is 0 while M is empty, ``a2`` 0 for an empty chunk."""
    sentinel, zero = cutlass.Float32(-cutlass.Float32.inf), cutlass.Float32(0.0)
    top = cute.arch.fmax(big_m, chunk_m)
    neg_top = fp_rn.mul(top if top != sentinel else zero, neg_c)
    a1, a2 = zero, zero
    if big_m != sentinel:
        a1 = fp_rn.ex2(fp_rn.add(fp_rn.mul(big_m, c), neg_top))
    if chunk_m != sentinel:
        a2 = fp_rn.ex2(fp_rn.add(fp_rn.mul(chunk_m, c), neg_top))
    return top, fp_rn.fma(chunk_l, a2, fp_rn.mul(big_l, a1)), a1, a2


@cute.jit
def normalize(big_m, big_l, c, sink_logit, stats_log2: cutlass.Constexpr):
    """The class's finalization: ``(inv, Stats)`` in the plan's base. See ``kernel.bi_normalize`` of the three-WG body.

    A row with no real key (``L = 0``) keeps ``inv = 0`` and stores ``-inf``, or the sink logit itself in the plan's base.
    """
    zero = cutlass.Float32(0.0)
    inv, lse = zero, cutlass.Float32(-cutlass.Float32.inf)
    if cutlass.const_expr(sink_logit is not None):
        lse = fp_rn.mul(sink_logit, cutlass.Float32(LOG2_E)) if cutlass.const_expr(stats_log2) else sink_logit
    if big_l > zero:
        if cutlass.const_expr(sink_logit is None):
            inv = fp_rn.rcp(big_l)
            lse2 = fp_rn.add(fp_rn.mul(big_m, c), fp_rn.lg2(big_l))
        else:
            s2 = fp_rn.mul(sink_logit, cutlass.Float32(LOG2_E))
            ms = fp_rn.mul(big_m, c)
            sink_top = cute.arch.fmax(ms, s2)
            sink_a = fp_rn.ex2(fp_rn.add(ms, -sink_top))
            mass = fp_rn.fma(big_l, sink_a, fp_rn.ex2(fp_rn.add(s2, -sink_top)))
            inv = fp_rn.mul(sink_a, fp_rn.rcp(mass))
            lse2 = fp_rn.add(sink_top, fp_rn.lg2(mass))
        lse = lse2 if cutlass.const_expr(stats_log2) else fp_rn.mul(lse2, cutlass.Float32(LN2))
    return inv, lse
