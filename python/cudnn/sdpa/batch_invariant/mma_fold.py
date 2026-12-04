# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
#
# Adapted from FlashInfer's flashinfer/gemm/batch_invariant/spec.py (2464c35d8): the bf16 K-fold only.

"""The bf16 tensor-core K-fold the attention specification builds its two MMAs from.

``S = Q K^T`` over the head dim and ``O += P V`` over a tile's keys are each one fold of ``kind::f16`` MMA K-steps of 16
elements from ``+0``, in ascending K order: the GEMM class ``gemm.bf16.kfold``. The fold and its op names are part of the
attention class's terms, so they must stay byte-identical to the GEMM specification they come from (the class
fingerprints hash them).
"""

from __future__ import annotations

from cudnn.sdpa.batch_invariant.canon import Digit, Reduction

#: Elements of K per bf16 MMA step.
MMA_K = 16
#: The opaque instruction of one bf16 K-step (``tcgen05.mma.kind::f16`` with an fp32 accumulator).
MMA_OP = "mma_bf16_k16"
#: Why a kernel may substitute the identity for the zero-filled K remainder (FlashInfer's bf16 note, verbatim).
IDENTITY_NOTE = (
    f"MMA{MMA_K}(D, 0, 0) == D: the zero-filled K remainder (whole padded steps of the last K-block, TMA zero fill of "
    "both operands) adds products that are all +0; every configuration issues the same padded steps (the inner radix "
    "is fixed), so this corner cannot separate two configurations (R3); the fingerprint hashes the raw K so a padded "
    "and an unpadded K are distinct specifications. The kernel's first K step runs the instruction without an accumulator "
    "input (D = the step's products) where the specification writes MMA(+0, ...): the two can differ only in the sign of "
    "an all-zero result (every configuration does the same, so R3 holds; the chunked class's add(+0, P) normalises it)"
)


def k_steps(K: int) -> int:
    """MMA K-steps over ``K`` elements (the remainder is a zero-filled step)."""
    return -(-K // MMA_K)


def kslice_leaf(m: int, n: int):
    """The K-slice leaf of step ``t``: the (A, B) slices of row ``m`` and column ``n``."""

    def leaf(fp, idx):
        t = idx["kstep"]
        return fp.op("ab_kslice", fp.op("a_rows", m, t), fp.op("b_cols", t, n))

    return leaf


def reduction(K: int, m: int, n: int) -> Reduction:
    """The K-fold for output element (m, n): one ``MMA_OP`` step per 16 elements of K, folded from ``+0``."""
    kstep = Digit(
        "kstep",
        k_steps(K),
        "fold",
        init=lambda fp: fp.const(0.0),
        step=lambda fp, acc, tile: fp.op(MMA_OP, acc, tile),
        identity_note=IDENTITY_NOTE,
    )
    return Reduction(f"gemm.bf16.kfold[K={K}]", (kstep,), kslice_leaf(m, n))
