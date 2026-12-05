# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The SM100 / SM103 batch-invariant class's per-row scalar steps, shared by its bodies (``d128_f16_single_q`` and the
``d256_f16_swap_ab`` decode placement) so every placement rounds them identically. The ordered fixup
(``sm90/f16_three_wg/bi_fixup.py``) spells the same forms. The max is in scaled log2 units throughout."""

import cutlass
import cutlass.cute as cute
from cutlass._mlir.dialects import arith

from cudnn.frost.tile_dsl import fp_rn
from cudnn.frost.tile_dsl.pointwise import vec_mul_vec_pair, vec_scale_pair
from cudnn.sdpa.fwd.kernels._common_blackwell import row_max_for_exp2
from cutlass.experimental import primitives as nvvm

LOG2_E = 1.4426950408889634
LN2 = 0.6931471805599453


@cute.jit
def tile_step(m_old, ms_old, raw_max, scale_log2, threshold):
    """One tile's max update: ``cur = rawmax * c``; ``m`` moves to ``cur`` only past ``threshold`` (lazy); returns
    ``(m, m_safe, alpha)`` with ``alpha = ex2(min(m_safe_old - m_safe, 0))``."""
    cur = fp_rn.mul(raw_max, scale_log2)
    update = fp_rn.add(cur, -m_old) > threshold
    m_new = cutlass.Float32(arith.select(update.ir_value(), cur.ir_value(), m_old.ir_value()))
    ms_new = row_max_for_exp2(m_new)
    alpha = fp_rn.ex2(cute.math.min(fp_rn.add(ms_old, -ms_new), cutlass.Float32(0.0)))
    return m_new, ms_new, alpha


@cute.jit
def scale_keys(vec, scales, n: cutlass.Constexpr[int]):
    """The per-token-scaled member's per-key step: ``mul.rn(vec[i], scales[i])`` for ``n`` consecutive keys, ``scales`` the
    keys' float32 scales in shared memory (the same for every row, so ``n / 4`` broadcast ``ld.shared.v4``). It forms the
    scaled scores ``s * ks`` ahead of the mask and the maximum, and the PV operands ``p * vs`` ahead of their rounding."""
    vals = []
    for j in cutlass.range_constexpr(n // 4):
        vals += list(
            nvvm.inline_ptx(
                "ld.shared.v4.f32 {$0, $1, $2, $3}, [$4];",
                write_only_types=[cutlass.Float32] * 4,
                read_only_args=[scales.subview(4 * j).data_ptr()],
            )
        )
    return vec_mul_vec_pair(vec, cutlass.Vector.from_elements(tuple(vals), cutlass.Float32), n)


@cute.jit
def soft_cap_score(s, ca):
    """One score's soft-capped leaf, ``tanh.approx.f32(mul.rn(s, ca))``: :func:`soft_cap` for a single value."""
    return nvvm.inline_ptx("tanh.approx.f32 $0, $1;", write_only_types=[cutlass.Float32], read_only_args=[fp_rn.mul(s, cutlass.Float32(ca))])


@cute.jit
def soft_cap(vec, ca, n: cutlass.Constexpr[int]):
    """The soft-capped member's score leaf: ``tanh.approx.f32(mul.rn(s, ca))`` for ``n`` scores, with ``ca = fp32(scale /
    cap)``. The capped scores are read with ``c = fp32(cap * log2(e))`` in place of ``scale * log2(e)``, so the tile step
    and every exponent form ``cap * tanh(scale * s / cap)`` in log2 units."""
    scaled = vec_scale_pair(vec, cutlass.Float32(ca), n)
    capped = [nvvm.inline_ptx("tanh.approx.f32 $0, $1;", write_only_types=[cutlass.Float32], read_only_args=[cutlass.Float32(scaled[i])]) for i in range(n)]
    return cutlass.Vector.from_elements(tuple(capped), cutlass.Float32)


@cute.jit
def merge_coeffs(big_m, chunk_m):
    """The merge of a finished chunk into the merged row: ``(top, a1, a2)`` with ``a1 = ex2(M - top)`` (0 while the row
    is empty) and ``a2 = ex2(m - top)`` (0 for an empty chunk)."""
    neg_inf, zero = cutlass.Float32(float("-inf")), cutlass.Float32(0.0)
    top = cute.arch.fmax(big_m, chunk_m)
    a1, a2 = zero, zero
    if big_m != neg_inf:
        a1 = fp_rn.ex2(fp_rn.add(big_m, -top))
    if chunk_m != neg_inf:
        a2 = fp_rn.ex2(fp_rn.add(chunk_m, -top))
    return top, a1, a2


@cute.jit
def finalize(big_m, big_l, sink_logit, stats_log2: cutlass.Constexpr[bool]):
    """The row finish: ``inv = rcp(L)`` and ``lse2 = M + lg2(L)``; a sink is one more merge with a virtual key of logit
    ``sink`` (natural units) and no value. A row with no real key (``L = 0``) keeps ``inv = 0`` and stores ``-inf``, or the
    sink logit itself, as the split's fixup does. Returns ``(inv, lse)`` in the plan's base."""
    zero = cutlass.Float32(0.0)
    inv, lse = zero, cutlass.Float32(float("-inf"))
    if cutlass.const_expr(sink_logit is not None):
        lse = fp_rn.mul(sink_logit, cutlass.Float32(LOG2_E)) if cutlass.const_expr(stats_log2) else sink_logit
    if big_l > zero:
        if cutlass.const_expr(sink_logit is None):
            inv = fp_rn.rcp(big_l)
            lse2 = fp_rn.add(big_m, fp_rn.lg2(big_l))
        else:
            s2 = fp_rn.mul(sink_logit, cutlass.Float32(LOG2_E))
            sink_top = cute.arch.fmax(big_m, s2)
            sink_a = fp_rn.ex2(fp_rn.add(big_m, -sink_top))
            mass = fp_rn.fma(big_l, sink_a, fp_rn.ex2(fp_rn.add(s2, -sink_top)))
            inv = fp_rn.mul(sink_a, fp_rn.rcp(mass))
            lse2 = fp_rn.add(sink_top, fp_rn.lg2(mass))
        lse = lse2 if cutlass.const_expr(stats_log2) else fp_rn.mul(lse2, cutlass.Float32(LN2))
    return inv, lse
