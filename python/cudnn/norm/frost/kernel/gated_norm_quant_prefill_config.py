# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Config of the gated RMSNorm + quantize PREFILL kernel (``gated_norm_quant_prefill_f16.py``): the limits it serves, the form of
one kernel body as a frozen ``Cfg``, and the two tables a reader audits (the barrier ledger, the shared-memory table: both empty).
Importable without the CuTe DSL and without torch (the host entry validates a ``Cfg`` before the DSL version gate runs).

The op, per row and per head of ``HEAD_DIM = 128`` elements (fp32 arithmetic on the bf16 values)::

    ss     = sum_i o[i]^2                                  the balanced 128-leaf tree, in element order
    inv    = rsqrt( ss / 128 + eps )
    out[i] = bf16( ((o[i] * inv) * weight[i]) * (z[i] / (1 + exp(-z[i]))) )     ONE rounding, nearest-even
    codes  = e4m3( out * (1 / scale) )                     the correctly rounded reciprocal, one multiply, saturating at +-448

One thread block per row; a thread owns ``VEC`` consecutive elements of one head, so the ``HEAD_LANES = 16`` lanes of a half-warp
own one head and ``THREADS = HEADS x HEAD_LANES`` threads own the row.  ``weight`` is the norm weight as stored (``w``, not
``1 + w``).

WHAT CHANGES BYTES: the operand values and ``EPS``; ``scale`` moves codes only.  WHAT NEVER DOES: the row count, a row's position,
the row strides, the other rows and heads, ``BF16_OUT`` (the codes of the two forms are equal).

THE FORM IS IN THE KERNEL SYMBOL.  ``str(cfg)`` is a compact text (``h48x128_bf16_e4m3_static_eps358637bd``: the heads of a row and
the head width, the output set, the quantization and the fp32 bits of ``eps``); the DSL appends it to the kernel's name, so two
forms whose kernels differ never share a symbol.  The ``eps`` text is the fp32 value the kernel adds, while ``EPS`` keeps the
caller's ``float``: two configs whose ``EPS`` round to one fp32 value are unequal compile keys of one kernel with one symbol.
``repr(cfg)`` stays the field list.
"""

import math
import struct
from dataclasses import dataclass
from typing import Any, Dict, Tuple

NAME = "the gated RMSNorm + quantize prefill step"

VEC = 8  # elements per thread: one 128-bit load of each bf16 operand, one 64-bit store of codes, one 128-bit store of bf16
WARP = 32
HEAD_DIM = 128  # the width of a head: the tree and the divisor are those of 128; not an argument
HEAD_LANES = HEAD_DIM // VEC  # the lanes that own one head: a half-warp, so a warp holds two heads
#: the structural limit of the head count: full warps of two heads (an even count), at most 1024 threads.
MAX_HEADS = 1024 // HEAD_LANES
#: the head counts the entry serves (each total width is its own tested cell).
SERVED_HEADS: Tuple[int, ...] = (48,)
#: the served row ceiling per call: prompt rows, not requests.  One thread block per row, so a call of this many rows crosses
#: many scheduling waves on every served part.
MAX_ROWS = 16384
#: the quantization vocabulary of the constructor: the served word, and the words it declines by name.
QUANT = "e4m3_static"
UNSERVED_QUANT: Tuple[Any, ...] = ("nvfp4", "e4m3_row", None)
ELEMENT_BYTES = 2  # bf16


def eps_bits(eps: float) -> int:
    """The fp32 bit pattern of ``eps`` -- the constant the kernel adds (``0x358637BD`` for ``1e-6``)."""
    return struct.unpack("<I", struct.pack("<f", eps))[0]


@dataclass(frozen=True)
class Cfg:
    """The form of one kernel body: every field is a compile-time constant and the whole config is the compile key.  ``str`` is
    the compact form text the kernel symbol carries (the module docstring); ``repr`` is the field list."""

    HEADS: int
    EPS: float
    BF16_OUT: bool = False
    QUANT: str = QUANT

    # --- derived (read-only) ---
    @property
    def WIDTH(self) -> int:
        """Elements of a row: ``HEADS`` heads of ``HEAD_DIM``."""
        return self.HEADS * HEAD_DIM

    @property
    def THREADS(self) -> int:
        return self.HEADS * HEAD_LANES

    @property
    def WARPS(self) -> int:
        return self.THREADS // WARP

    @property
    def SMEM_BYTES(self) -> int:
        """Shared memory of one thread block: none."""
        return 0

    def __str__(self) -> str:
        try:
            eps = f"{eps_bits(self.EPS):08x}"
        except (struct.error, OverflowError, TypeError):
            eps = "invalid"
        return f"h{self.HEADS}x{HEAD_DIM}_{'bf16_' if self.BF16_OUT else ''}{self.QUANT}_eps{eps}"


def validate_heads(heads) -> int:
    """``heads`` when it is structurally a head count of this kernel: an ``int`` (``TypeError`` otherwise) that is even and in
    2 .. ``MAX_HEADS`` (``ValueError`` otherwise).  Whether the entry SERVES a structurally valid count is ``SERVED_HEADS``."""
    if isinstance(heads, bool) or not isinstance(heads, int):
        raise TypeError(f"{NAME}: heads must be an int, got {type(heads).__name__}")
    if heads < 2 or heads > MAX_HEADS or heads % 2:
        raise ValueError(
            f"{NAME}: heads must be an even number in 2 .. {MAX_HEADS} (full warps of two {HEAD_DIM}-element heads, at most "
            f"{MAX_HEADS * HEAD_LANES} threads); got {heads}"
        )
    return heads


def validate_eps(eps) -> float:
    """``eps`` as a ``float`` when it is a Python ``float`` or ``int`` whose fp32 value -- the kernel's constant -- is finite and
    positive; ``ValueError`` otherwise, naming the type it got (a value of another type is declined, never converted)."""
    ok = isinstance(eps, (int, float)) and not isinstance(eps, bool)
    if ok:
        try:  # an int past the float range raises in isfinite and in float(): declined like any other value, by name
            ok = math.isfinite(eps) and eps > 0 and 0 < eps_bits(float(eps)) < 0x7F800000
        except (struct.error, OverflowError):
            ok = False
    if not ok:
        raise ValueError(
            f"{NAME}: eps must be a finite positive float (a Python float or int; its fp32 value is the kernel's constant), "
            f"got {type(eps).__name__} {eps!r}"
        )
    return float(eps)


def validate_quant(quant) -> str:
    """``quant`` when it is the served word; ``NotImplementedError`` naming each word of ``UNSERVED_QUANT`` (``None``, a bf16-only
    form, names the function that has one); ``ValueError`` for anything outside the vocabulary."""
    if quant is None:
        raise NotImplementedError(
            f"{NAME} has no bf16-only form (quant=None): its codes are part of every form; cudnn.ops.gated_rmsnorm_forward is "
            f'the gated RMSNorm without a quantization. Served: quant="{QUANT}"'
        )
    if isinstance(quant, str) and quant in UNSERVED_QUANT:
        raise NotImplementedError(f'{NAME} serves quant="{QUANT}" (one static scale per call); got quant={quant!r}')
    if quant != QUANT or not isinstance(quant, str):
        raise ValueError(f'{NAME}: quant must be "{QUANT}"; got {quant!r}')
    return quant


def validate_cfg(cfg) -> Cfg:
    """``cfg`` when it is a form this kernel body has: ``TypeError`` for another type or a field of the wrong type,
    ``ValueError`` / ``NotImplementedError`` naming the argument (the messages name the host entry's arguments ``heads``, ``eps``,
    ``bf16``, ``quant``)."""
    if not isinstance(cfg, Cfg):
        raise TypeError(f"{NAME}: cfg must be a gated_norm_quant_prefill_config.Cfg, got {type(cfg).__name__}")
    validate_heads(cfg.HEADS)
    validate_eps(cfg.EPS)
    if not isinstance(cfg.BF16_OUT, bool):
        raise TypeError(f"{NAME}: bf16 must be a bool, got {type(cfg.BF16_OUT).__name__}")
    validate_quant(cfg.QUANT)
    return cfg


def validate_rows(rows) -> int:
    """``rows`` when a call of that many rows is served: an ``int`` (``TypeError``), at least one (``ValueError``), at most
    ``MAX_ROWS`` (``NotImplementedError``)."""
    if isinstance(rows, bool) or not isinstance(rows, int):
        raise TypeError(f"{NAME}: rows must be an int, got {type(rows).__name__}")
    if rows < 1:
        raise ValueError(f"{NAME}: rows must be at least 1, got {rows}")
    if rows > MAX_ROWS:
        raise NotImplementedError(f"{NAME} serves at most {MAX_ROWS} rows per call (a longer prompt is several calls); got {rows}")
    return rows


def smem_table(cfg: Cfg) -> Tuple[Dict[str, Any], ...]:
    """The kernel's shared-memory buffers: none.  A head's sum crosses threads by warp shuffles (registers), every thread loads
    its own elements from global memory and stores its own, so nothing is handed over through memory and nothing is released."""
    return ()


def barrier_ledger(cfg: Cfg) -> Dict[str, Dict[str, int]]:
    """The kernel's synchronization objects by name: none.  No thread-block barrier, no mbarrier, no named barrier, no copy
    group, no dependent-launch control; the four warp shuffles of a head's tree are warp-synchronous by themselves."""
    return {}
