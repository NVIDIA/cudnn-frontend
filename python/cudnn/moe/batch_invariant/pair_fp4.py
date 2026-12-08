# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0

"""FP4 pair descriptors shared by the host runner and the kernel API.

Keep kernel imports inside methods so importing the runner for cubin packaging
or backend discovery does not require CUTLASS DSL.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Tuple

from cudnn.gemm.batch_invariant._schedule import chunks_for, fp4_class_for, mx_class_for
from cudnn.quantize.batch_invariant.layout import padded_sf_cols, sf_numel
from cudnn.moe.batch_invariant import spec as S
from cudnn.moe.batch_invariant._gemm.spec import MX_MIXED_FMTS, MXFP4_FMTS, NVFP4_FMTS
from cudnn.moe.batch_invariant._support import unsupported
from cudnn.moe.batch_invariant.blocks.scheduler import MAX_E
from cudnn.moe.batch_invariant.spec_mxfp4 import CLASS as MX_CLASS
from cudnn.moe.batch_invariant.spec_mxfp4 import MX_BLOCK, expert_classes_mx
from cudnn.moe.batch_invariant.spec_mxfp4w8a import CLASS as MIXED_CLASS
from cudnn.moe.batch_invariant.spec_mxfp4w8a import granule_of
from cudnn.moe.batch_invariant.spec_nvfp4 import CLASS as NV_CLASS
from cudnn.moe.batch_invariant.spec_nvfp4 import NVFP4_BLOCK

ALIGN_FP4 = 32


def check_shape_fp4(
    pair: "Fp4Pair",
    H: Optional[int],
    I: int,
    E: int,
    k: Optional[int] = None,
    gated: bool = True,
    in_fmt: Optional[str] = None,
) -> None:
    """The complete acceptance rule of a pair's classes on ``(H, I, E, k)``."""
    if in_fmt is not None and (not pair.mixed or in_fmt not in pair.fmts):
        raise ValueError(f"{pair.name}: no instruction class {in_fmt!r}")
    gran = granule_of(in_fmt) if in_fmt is not None else ALIGN_FP4

    def bad(what: str, limit: str):
        raise unsupported(
            pair.cls,
            f"{what} (" + (f"H={H}, " if H is not None else "") + f"I={I}, E={E}" + (f", k={k}" if k is not None else "") + ")",
            limit,
        )

    if I <= 0 or I % ALIGN_FP4 or (H is not None and (H <= 0 or H % ALIGN_FP4)):
        bad(
            f"hidden size {H} / intermediate size {I}" if H is not None else f"intermediate size {I}",
            f"positive multiples of {ALIGN_FP4} (16-byte rows of the quantized activations and weights)",
        )
    if gran != ALIGN_FP4 and (I % gran or (H is not None and H % gran)):
        bad(
            f"hidden size {H} / intermediate size {I} on the {in_fmt} class" if H is not None else f"intermediate size {I} on the {in_fmt} class",
            f"multiples of {gran} (the SM100 / SM103 instruction reads the e2m1 weight through the TMA's unpacking format in {gran}-element runs)",
        )
    if not 1 <= E <= MAX_E:
        bad(f"{E} experts", f"1 <= num_experts <= {MAX_E}")
    if k is not None and not 1 <= k <= min(E, S.MAX_TOP_K):
        bad(f"top_k {k}", f"1 <= top_k <= min(num_experts, {S.MAX_TOP_K})")
    if H is None:
        return
    n1 = 2 * I if gated else I
    fmt = in_fmt if in_fmt is not None else (pair.fmts[0] if pair.mixed else pair.name)
    if chunks_for(n1, H, fmt) != 1 or chunks_for(H, I, fmt) != 1:
        bad(
            "the expert weight shapes",
            "unsplit expert weights (the dense class would K-split this shape)",
        )


@dataclass(frozen=True)
class Fp4Pair:
    """A quantization pair of the fp4 backend: ``name`` tags the weight view and the kernel objects; ``cls`` is the registry
    class; ``block`` the elements per scale; ``fmts`` the instruction classes; ``scaled`` whether the pair carries a per-tensor
    alpha per expert and GEMM and a per-token scale per row (the NVFP4 pair, which also serves the static-intermediate
    class) -- the MX pairs' scales are the block scales alone; ``act_fmt`` the activations' form: ``"fp4"`` (bf16 rows the
    pair's class quantizes, or its packed fp4 rows) or ``"mxfp8"`` (the canonical MXFP8 pack of the mixed pair)."""

    name: str
    cls: str
    block: int
    fmts: Tuple[str, ...]
    scaled: bool
    act_fmt: str = field(default="fp4", kw_only=True)

    @property
    def mixed(self) -> bool:
        """The mixed MXFP4-weight x MXFP8-activation pair (its op is :mod:`.api_mxfp4w8a`'s)."""
        return self.act_fmt == "mxfp8"

    def sf_numel(self, rows: int, K: int) -> int:
        """Bytes of the 128x4 swizzled scale buffer of ``rows`` rows of ``K`` elements."""
        return sf_numel(rows, K, self.block, "128x4")

    def sf_cols(self, K: int) -> int:
        """Scale columns of a row of ``K`` elements in the 128x4 layout (whole 4-column groups)."""
        return padded_sf_cols(K, self.block, "128x4")

    def classes(self, H: int, I: int, family: Optional[str], gated: bool = True) -> Tuple[str, str]:
        """The instruction class of each expert GEMM: the dense rule per weight shape (NVFP4), the part's (the MX pairs)."""
        if self.scaled:
            return fp4_class_for(2 * I if gated else I, H, family), fp4_class_for(H, I, family)
        if self.mixed:
            c = mx_class_for("mxfp4w8a", family)
            return c, c
        return expert_classes_mx(family)

    def check_shape(
        self,
        H: Optional[int],
        I: int,
        E: int,
        k: Optional[int] = None,
        gated: bool = True,
        in_fmt: Optional[str] = None,
    ) -> None:
        check_shape_fp4(self, H, I, E, k, gated, in_fmt)


NVFP4 = Fp4Pair("nvfp4", NV_CLASS, NVFP4_BLOCK, NVFP4_FMTS, True)

MXFP4 = Fp4Pair("mxfp4", MX_CLASS, MX_BLOCK, MXFP4_FMTS, False)

MXFP4W8A = Fp4Pair("mxfp4w8a", MIXED_CLASS, MX_BLOCK, MX_MIXED_FMTS, False, act_fmt="mxfp8")
