# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FP32 scalar operations whose rounding the compiler cannot change.

A plain ``a * b + c`` lets ptxas contract the pair into one FMA, and two specializations of one kernel (a masked and an
unmasked tile, a paged and a dense load path) may contract differently. A kernel that promises the same bits across its
specializations writes its arithmetic with these helpers: ``mul``/``add``/``fma`` lower to ``.rn`` instructions, which
ptxas never contracts, ``rcp`` is the correctly rounded reciprocal, and ``ex2``/``lg2`` pin the approximate SFU
instructions (``ex2.approx.ftz.f32``, ``lg2.approx.ftz.f32``).
"""

import cutlass
import cutlass.cute as cute
from cutlass.cute.arch.nvvm_wrappers import inline_ptx
from cutlass.cute.math import RoundingMode

_RN = RoundingMode.NEAREST_EVEN


def mul(a, b):
    return cute.math.mul(a, b, rounding=_RN)


def add(a, b):
    return cute.math.add(a, b, rounding=_RN)


def fma(a, b, c):
    return cute.math.fma(a, b, c, rounding=_RN)


def rcp(a):
    return cute.math.rcp(a, rounding=_RN)


def ex2(a):
    # The operand must be a runtime value: a folded constant reaches inline PTX as an immediate, which ICEs libNVVM
    # (pointwise.opaque_f32_zero).
    return inline_ptx("ex2.approx.ftz.f32 $0, $1;", write_only_types=[cutlass.Float32], read_only_args=[a])


def lg2(a):
    return cute.math.log2(a, approx=True, ftz=True)


def tree_sum(values):
    """The adjacent-pairs tree over ``values`` in list order (an odd tail joins the next level unpaired), every add
    rounded. A plain function, so a jit caller unrolls it at trace time."""
    level = list(values)
    while len(level) > 1:
        paired = [add(level[i], level[i + 1]) for i in range(0, len(level) - 1, 2)]
        level = paired + level[len(paired) * 2 :]
    return level[0]
