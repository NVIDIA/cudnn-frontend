# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The arithmetic of the batch-invariant RMSNorm: the class of a row, a function of its length and dtype.

A row ``x[0:H]`` with weight ``w[0:H]`` and epsilon ``eps`` produces

    y[i]   = out(mul.rn(mul.rn(x[i], rstd), w[i]))
    rstd   = div.rn(1, sqrt.rn(add.rn(div.rn(ssq, H), eps)))

where every operand is first widened exactly to fp32, ``out`` is the
round-to-nearest-even conversion to the output dtype, and ``ssq`` is the sum
of squares in this fixed order:

1. The row is cut into granules of ``V`` consecutive elements: the largest
   power of two that divides ``H``, up to one 16-byte vector of the input
   (``V = 8`` for 16-bit inputs, ``4`` for fp32, when ``H`` is a multiple of
   it). Granule ``g`` belongs to lane ``g % L``.
2. Lane ``l`` folds its granules in ascending order, and the elements of a
   granule in ascending order, as ``acc = fma.rn(x, x, acc)`` from ``acc = +0``.
3. The lanes form groups of ``min(L, 32)``. Each group sums its lanes by a
   butterfly with offsets 1, 2, 4, ... (``s[l] = add.rn(s[l], s[l ^ offset])``).
4. The group sums are added in blocks of 32 consecutive groups: each block adds
   its group sums in ascending order with ``add.rn``, starting from its first
   group's sum, and the block sums are added in ascending block order, starting
   from the first block's sum. A class of at most 1024 lanes has one block.

The lane count ``L`` is a power of two. Up to ``CTA_LANES`` (1024, one CTA at
one lane per thread) the class gives each lane about ``VECTORS_PER_LANE``
16-byte vectors, keeping at least ``MIN_LANES`` lanes and at most one lane per
granule:

    L = min(pow2_floor(H / V), max(MIN_LANES, min(CTA_LANES, pow2_floor(row bytes / 64))))

A row that would leave a lane more than ``MAX_ELEMENTS_PER_THREAD`` elements at
that width takes the fewest lanes that fold at most that many,
``pow2_ceil(ceil(H / 64))``, up to ``MAX_LANES``. Such a class has several
blocks in step 4, and only a cluster of CTAs holds it.

A class with a zero-centered scale (``zero_centered``, the dtype ``d`` the graph
declares for its ``1 + w``) multiplies by

    g[i]   = rd(add.rn(w[i], 1))

in place of every ``w[i]`` here and below, where ``rd`` is the
round-to-nearest-even conversion to ``d`` widened back (exact for FP32): a
row's bits are those of the class without it over the FP32 weight ``g``.

A class with a residual add normalizes the sum of two rows ``a`` and ``b`` of the
input dtype, rounded to that dtype and written out as the new residual:

    x[i]   = in(add.rn(a[i], b[i]))

where ``in`` is the round-to-nearest-even conversion to the input dtype (exact
for FP32). The norm then reads ``x`` as above, so a row's ``y`` and ``rstd`` are
those of the class without the add over the written sum.

A class with an FP32 sum (``fp32_sum``) normalizes the sum unrounded,

    x[i]   = add.rn(a[i], b[i])

and writes ``in(x[i])`` as the new residual: the sum of squares, ``rstd`` and
``y`` follow the steps above over the FP32 ``x``. For FP32 inputs the two
classes are one (``class_for`` returns the rounded one).

``V`` and ``L`` depend on the hidden size and the input dtype only, so the bits
of a row never depend on the batch size, the row's position, the SM count or
the placement that computed it. The kernel's placements (``_knobs``) map
several lanes to one thread, several rows to one CTA or one row to a cluster of
CTAs without changing the order above.

A quantized output (:class:`QuantEpilogue`) encodes the *leaf* of each element,
``y`` rounded to the dtype the graph declares for Y and widened back:

    leaf[i] = widen(out(mul.rn(mul.rn(x[i], rstd), w[i])))

which is the fp32 ``y`` itself when Y is declared FP32 (a virtual Y takes the
graph's intermediate dtype). The quantized bits of a row are therefore those of
the same quantization applied to the row's Y as the class without it stores Y.
A stored copy of a quantized Y (an identity of a virtual Y, or Y itself as an
output) is ``cvt.rn`` of the leaf to the stored dtype: for an fp32 leaf, the
row's Y as the class without the quantization stores it in that dtype.
With the per-tensor FP8 recipe

    q[i] = cvt.rn.satfinite.<fmt>(op(leaf[i], s))

where ``fmt`` is e4m3 or e5m2, ``s`` the single FP32 element of the graph's scale
tensor, and ``op`` is ``mul.rn`` for ``mul(Y, s)``, ``div.rn`` for ``div(Y, s)``,
``mul.rn(leaf, div.rn(1, s))`` for ``mul(Y, reciprocal(s))``, or the identity for a
Y declared FP8. ``satfinite`` rounds to nearest even and
saturates a value beyond the largest finite one (an infinity included) to it; a
NaN stays NaN.

The block-scaled recipes cut a row into blocks of ``B`` consecutive elements,
each encoded with one scale from the block's ``amax``, the largest
``fabs(leaf)`` of the block (exact, so any order of the maxima gives it). The
NVFP4 and MX recipes take one scale byte per block, by the classes of
``cudnn.quantize.batch_invariant``:

- NVFP4 (``B = 16``, e2m1 codes, e4m3 scales), class ``nvfp4.quant`` of
  ``nvfp4_spec``, with the global scale ``gs`` the quantize's ``global_scale``
  input (1 without it)::

      sf  = cvt.rn.satfinite.e4m3(mul.rn(amax, mul.rn(gs, rn(1/6))))
      inv = fmin(div.rn(1, mul.rn(sf, div.rn(1, gs))), FLT_MAX)
      q   = cvt.rn.satfinite.e2m1(mul.rn(leaf, inv))

  The chain applies ``gs`` once, to the scale, rather than rounding
  ``y * gs``, so the codes and scales are those
  ``nvfp4_quantize_forward(Y, gs)`` writes for the RMSNorm's Y, and they
  decode as ``q * sf / gs``.
- NVFP4 over blocks of ``B = 32`` (recipe ``nvfp4_b32``): the same chain and
  terms, the ``amax`` taken over 32 elements. No standalone quantizer computes
  this class; its bytes are those of the chain above per block of 32.
- MXFP8 (e4m3 codes) and MXFP4 (e2m1 codes), ``B = 32`` with UE8M0 scales,
  classes ``mxfp8.quant`` and ``mxfp4.quant`` of ``mx_spec`` under its default
  rule::

      sf  = cvt.rp.satfinite.ue8m0(mul.rn(amax, rn(1/max)))
      inv = div.rn(1, sf)
      q   = cvt.rn.satfinite.<fmt>(mul.rn(leaf, inv))

  with ``max`` the largest finite code (448 for e4m3, 6 for e2m1): the bytes
  ``mxfp8_quantize_forward`` / ``mxfp4_quantize_forward`` write for Y.

The 1x128 FP8 recipe (``B = 128``, e4m3 codes, one FP32 scale per block), class
``fp8_1x128`` of :func:`fp8_1x128_floor`, :func:`fp8_1x128_scale`,
:func:`fp8_1x128_inv` and :func:`fp8_1x128_quant_pre`::

    a     = fmax(amax, rn(1e-4))
    scale = div.rn(a, 448)
    inv   = div.rn(448, a)
    q     = cvt.rn.satfinite.e4m3(mul.rn(leaf, inv))

The codes decode as ``q * scale``. ``scale`` is stored as is. The block maximum is
the one the other block recipes take, ``max.f32`` over ``fabs(leaf)``, which skips
a NaN operand. A NaN element therefore leaves its block's scale to the block's
other elements (``a = 1e-4`` when every element is NaN) and encodes as the E4M3
NaN 0x7F. An infinite element makes ``a`` infinite: ``scale`` is +inf, ``inv`` is
+0, the block's finite elements encode as zeros of their sign, and its
infinities as NaN (``inf * 0``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

#: Bytes of the widest granule: one 16-byte vector of the input.
VECTOR_BYTES = 16
#: Lanes one CTA of 1024 threads holds at one lane per thread. A class up to this width adds lanes only after each lane
#: folds ``VECTORS_PER_LANE`` vectors; a longer row takes the fewest lanes that fold at most ``MAX_ELEMENTS_PER_THREAD``.
CTA_LANES = 1024
#: Lanes of the class at most: a cluster of 16 CTAs of 1024 threads holds a row at one lane per thread.
MAX_LANES = 16 * CTA_LANES
#: Lanes of the class at least, unless the row has fewer granules.
MIN_LANES = 32
#: Row elements a lane folds at the widest placement before the class adds lanes, in 16-byte vectors of the input.
VECTORS_PER_LANE = 4
#: Elements of one row that a thread may hold in registers across the reduction.
MAX_ELEMENTS_PER_THREAD = 64
#: Group sums of one block of the fold.
GROUPS_PER_BLOCK = 32

ELEMENT_BYTES = {"bf16": 2, "fp16": 2, "fp32": 4}
#: Bits of one element of each quantized format.
QUANT_ELEMENT_BITS = {"e4m3": 8, "e5m2": 8, "e2m1": 4}
#: Ops that apply a per-tensor scale: the graph's pointwise mode, ``"mul_rcp"`` for a mul by the scale's reciprocal,
#: or ``""`` for none.
FACTOR_OPS = ("mul", "div", "mul_rcp", "")
#: The block-scaled recipe with one FP32 scale per block of 128 elements and E4M3 codes.
FP8_1X128 = "fp8_1x128"
#: Per recipe: elements per scale (0 for one scale per tensor), the code formats and the scale ops it defines.
RECIPES = {
    "tensor": (0, ("e4m3", "e5m2"), FACTOR_OPS),
    "nvfp4": (16, ("e2m1",), ("gs", "")),
    "nvfp4_b32": (32, ("e2m1",), ("gs", "")),
    "mx": (32, ("e4m3", "e2m1"), ("",)),
    FP8_1X128: (128, ("e4m3",), ("",)),
}
#: The block-scaled recipes of the NVFP4 chain (``nvfp4_spec``: E4M3 scales under a global scale); of the others of
#: ``RECIPES`` with blocks, ``FP8_1X128`` takes its own chain (FP32 scales) and the rest the MX chain (``mx_spec``:
#: UE8M0 scales).
NVFP4_RECIPES = ("nvfp4", "nvfp4_b32")
#: The E4M3 magnitude the 1x128 recipe maps a block's maximum to, and the least maximum it scales a block by.
FP8_1X128_MAX = 448.0
FP8_1X128_AMAX_FLOOR = 1e-4
#: Rows each column of FP32 block scales laid out by column is padded to a multiple of.
SCALE_COLUMN_ALIGN = 4
#: Entries of the table of encode scales a block-scaled kernel keeps per CTA: one per scale byte.
SCALE_TABLE_ENTRIES = 256


def fp8_1x128_floor(fp, amax):
    """``a = fmax(amax, 1e-4)`` of a block of the 1x128 FP8 recipe from its maximum ``amax``, on the ``fp`` backend (the
    kernel's ``CuteF32``, or an exact CPU backend). ``fmax`` returns its other operand for a NaN ``amax``."""
    return fp.fmaxc(amax, fp.const(FP8_1X128_AMAX_FLOOR))


def fp8_1x128_scale(fp, a):
    """The stored FP32 scale of a block of the 1x128 FP8 recipe: ``div.rn(a, 448)``."""
    return fp.div(a, fp.const(FP8_1X128_MAX))


def fp8_1x128_inv(fp, a):
    """The factor of a block's codes under the 1x128 FP8 recipe: ``div.rn(448, a)``."""
    return fp.div(fp.const(FP8_1X128_MAX), a)


def fp8_1x128_quant_pre(fp, leaf, inv):
    """The value whose ``cvt.rn.satfinite.e4m3`` is the code of ``leaf`` under the 1x128 recipe: ``mul.rn(leaf, inv)``."""
    return fp.mul(leaf, inv)


@dataclass(frozen=True)
class QuantEpilogue:
    """How a quantized output encodes the leaf of each element (the module docstring states the arithmetic).

    ``recipe`` is a key of ``RECIPES``: ``"tensor"``, one FP32 scale for the whole tensor, or the block-scaled
    ``"nvfp4"``, ``"nvfp4_b32"`` and ``"mx"`` (a scale byte per block) and ``"fp8_1x128"`` (an FP32 scale per block);
    ``fmt`` the code format (a key of ``QUANT_ELEMENT_BITS``); ``factor_op`` the op applying the tensor's FP32 scale (one
    of ``FACTOR_OPS``; ``"gs"`` for the NVFP4 global scale); ``leaf_dtype`` the dtype Y is declared in, to which ``y`` is
    rounded before it is quantized.
    """

    recipe: str
    fmt: str
    factor_op: str
    leaf_dtype: str

    def __post_init__(self):
        _, fmts, ops = RECIPES.get(self.recipe, (0, (), ()))
        if self.fmt not in fmts or self.factor_op not in ops or self.leaf_dtype not in ELEMENT_BYTES:
            raise ValueError(f"batch_invariant_rmsnorm does not define the quantization {self}")

    @property
    def block(self) -> int:
        """Elements per scale; 0 for the per-tensor recipe."""
        return RECIPES[self.recipe][0]

    @property
    def nvfp4_chain(self) -> bool:
        """Whether the blocks are encoded by the NVFP4 chain of ``nvfp4_spec`` (E4M3 scales)."""
        return self.recipe in NVFP4_RECIPES

    @property
    def element_bits(self) -> int:
        return QUANT_ELEMENT_BITS[self.fmt]

    @property
    def scale_bytes(self) -> int:
        """Bytes of one block's scale: 4 for the FP32 scales of the 1x128 recipe, else 1 (0 for the per-tensor recipe)."""
        if not self.block:
            return 0
        return 4 if self.recipe == FP8_1X128 else 1

    @property
    def byte_scales(self) -> bool:
        """The blocks are encoded with one scale byte each, through the table of encode scales (NVFP4, MX)."""
        return self.scale_bytes == 1

    @property
    def float_scales(self) -> bool:
        """The blocks are encoded with one FP32 scale each (the 1x128 recipe)."""
        return self.scale_bytes == 4

    @property
    def name(self) -> str:
        op = f",{self.factor_op}" if self.factor_op else ""
        return f"quant.{self.recipe}.{self.fmt}[leaf={self.leaf_dtype}{op}]"


def _pow2_floor(n: int) -> int:
    return 1 << (n.bit_length() - 1)


def _pow2_ceil(n: int) -> int:
    return 1 << (n - 1).bit_length()


@dataclass(frozen=True)
class RmsNormClass:
    """The arithmetic of one batch-invariant RMSNorm class.

    ``hidden`` is the row length H, ``in_dtype`` the input dtype tag, ``vector``
    the granule size V and ``lanes`` the lane count L. With ``residual`` the row
    is the rounded sum of two rows of ``in_dtype``, which is also written out;
    with ``fp32_sum`` too, the row is their FP32 sum, written out rounded.
    With ``quant`` the row's Y is encoded as that quantization states. With
    ``zero_centered``, a dtype tag, the scale is ``1 + w`` rounded to that dtype.
    """

    hidden: int
    in_dtype: str
    vector: int
    lanes: int
    residual: bool = False
    quant: Optional[QuantEpilogue] = None
    fp32_sum: bool = False
    zero_centered: str = ""

    @property
    def input_rows(self) -> int:
        """Rows read per normalized row: the row, or the two addends of its sum."""
        return 2 if self.residual else 1

    @property
    def granules(self) -> int:
        return self.hidden // self.vector

    @property
    def granules_per_lane(self) -> int:
        """Granules of the lane that folds the most (lanes ``< granules % lanes`` fold one more)."""
        return -(-self.granules // self.lanes)

    @property
    def group(self) -> int:
        """Lanes of one butterfly group."""
        return min(self.lanes, 32)

    @property
    def groups(self) -> int:
        return self.lanes // self.group

    @property
    def blocks(self) -> int:
        """Blocks of ``GROUPS_PER_BLOCK`` groups in the fold of the group sums."""
        return -(-self.groups // GROUPS_PER_BLOCK)

    @property
    def name(self) -> str:
        scale = f",zero-centered-{self.zero_centered}" if self.zero_centered else ""
        add = (",residual-fp32" if self.fp32_sum else ",residual") if self.residual else ""
        quant = f",{self.quant.name}" if self.quant is not None else ""
        return f"rmsnorm.bi.v1[{self.in_dtype},H={self.hidden},V={self.vector},L={self.lanes}{scale}{add}{quant}]"


def class_for(
    hidden: int, in_dtype: str, residual: bool = False, quant: Optional[QuantEpilogue] = None, fp32_sum: bool = False, zero_centered: str = ""
) -> RmsNormClass:
    """The class of a row of ``hidden`` elements of ``in_dtype``, the sum of two such rows with ``residual`` (their
    FP32 sum with ``fp32_sum`` too), its Y encoded by ``quant``, scaled by ``1 + w`` rounded to the dtype
    ``zero_centered`` when it is set.

    Raises ``NotImplementedError`` for shapes the class does not define.
    """
    if in_dtype not in ELEMENT_BYTES:
        raise NotImplementedError(f"batch_invariant_rmsnorm does not support input dtype {in_dtype}")
    if zero_centered and zero_centered not in ELEMENT_BYTES:
        raise NotImplementedError(f"batch_invariant_rmsnorm rounds a zero-centered scale to FP32, FP16 or BF16, got {zero_centered}")
    if hidden <= 0:
        raise NotImplementedError(f"batch_invariant_rmsnorm requires a positive hidden size, got {hidden}")
    vector = min(hidden & -hidden, VECTOR_BYTES // ELEMENT_BYTES[in_dtype])
    granules = hidden // vector
    per_lane = VECTORS_PER_LANE * VECTOR_BYTES // ELEMENT_BYTES[in_dtype]
    lanes = min(_pow2_floor(granules), max(MIN_LANES, min(CTA_LANES, _pow2_floor(max(1, hidden // per_lane)))))
    lanes = max(lanes, _pow2_ceil(-(-granules // (MAX_ELEMENTS_PER_THREAD // vector))))
    if lanes > MAX_LANES:
        raise NotImplementedError(f"batch_invariant_rmsnorm supports at most {MAX_LANES * MAX_ELEMENTS_PER_THREAD} elements per row, got {hidden}")
    if fp32_sum and not residual:
        raise NotImplementedError("batch_invariant_rmsnorm: an FP32 sum is the sum of a residual add")
    return RmsNormClass(hidden, in_dtype, vector, lanes, residual, quant, fp32_sum and in_dtype != "fp32", zero_centered)
