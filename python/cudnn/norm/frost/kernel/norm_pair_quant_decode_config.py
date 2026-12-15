# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Config of the norm pair + quantize DECODE kernel (``norm_pair_quant_decode_f16.py``): the limits it serves, the form of one
kernel body as a frozen ``Cfg``, and the two tables a reader audits (the barrier ledger, the shared-memory table).  Importable
without the CuTe DSL and without torch (the host entry validates a ``Cfg`` before the DSL version gate runs).

The op, per row of two ``[rows, hidden]`` bf16 slabs ``a`` and ``b`` (fp32 arithmetic on the bf16 values)::

    y_a    = bf16( a * rsqrt(mean(a^2) + eps) * (1 + weight_a) )      the RMSNorm of each half, under its own weight
    y_b    = bf16( b * rsqrt(mean(b^2) + eps) * (1 + weight_b) )
    amax   = max |y_j|                                                 over BOTH halves of the row
    scale  = max( amax / 448, fp32(1 / (448 * 512)) )                  ONE scale per row; the floor is the bits 0x36924925
    codes  = e4m3( clamp(cat(y_a, y_b) * (1 / scale), -448, 448) )     a's half first, 2 x hidden codes per row

One thread block per row, ``VEC`` contiguous elements of EACH half per thread, so ``THREADS = hidden / VEC`` threads in ``WARPS``
full warps.  Each half's sum of squares is a fixed tree whose shape depends on ``hidden`` alone (a fused multiply-add chain over a
thread's ``VEC`` elements, a butterfly over the 32 lanes of a warp, a butterfly over the warps); the row maximum is exact in any
order; everything else is element-wise.

WHAT CHANGES BYTES: ``HIDDEN`` (the two trees and the divisor) and ``EPS``.  WHAT NEVER DOES: the row count, a row's position,
the other rows, ``PDL`` and ``PDL_RELEASE`` (control instructions).

THE FORM IS IN THE KERNEL SYMBOL.  ``str(cfg)`` is a compact text (``h5120_release_wait_eps358637bd``: the width of a half, the
launch arm and the fp32 bits of ``eps``); the DSL appends it to the kernel's name, so two forms whose kernels differ never share a
symbol and the form is readable inside the first 100 characters.  The ``eps`` text is the fp32 value the kernel adds, while
``EPS`` keeps the caller's ``float``: two configs whose ``EPS`` round to one fp32 value are unequal compile keys of one kernel
with one symbol.  ``repr(cfg)`` stays the field list.
"""

import math
import struct
from dataclasses import dataclass
from typing import Any, Dict, Tuple

NAME = "the norm pair + quantize decode step"

VEC = 8  # elements of each half per thread: one 128-bit load of each bf16 operand, one 64-bit store of each half's codes
WARP = 32
#: the structural limits of ``hidden``: full warps of ``VEC``-element threads (a multiple of ``VEC x WARP``), at most 1024 threads.
HIDDEN_STEP = VEC * WARP
MAX_HIDDEN = VEC * 1024
#: the widths of a half the entry serves (each is its own byte class: the sum trees and the divisor follow the width).
SERVED_HIDDEN: Tuple[int, ...] = (5120,)
#: the served row ceiling per call (the ceiling of the other row decode steps of this library).  Above the rows one scheduling
#: wave holds on the served parts (at most ``CTAS_PER_SM`` x the SM count), so a call of this many rows crosses waves.
MAX_ROWS = 1024
#: the most threads one SM of a served part holds: AT MOST ``SM_THREADS // THREADS`` thread blocks co-reside.  A bound over the
#: served parts, not a count: the registers of the compiled kernel bind first when it holds more than 32 per thread at 640
#: threads (three such blocks need more than an SM's register file), and then fewer thread blocks occupy an SM.
SM_THREADS = 2048
ELEMENT_BYTES = 2  # bf16
SCALE_BYTES = 4  # one fp32 scale per row
#: the kernel's block reductions, in the order every thread issues them: the two row sums behind ONE thread-block barrier, then
#: the row maximum behind a second.
REDUCTIONS: Tuple[str, ...] = ("the row sums of a and b", "the row maximum over both halves")
#: per reduction: the name of its slot array and its fp32 words per warp (``tile_dsl.rowwise.slot_words`` of the kernel's call,
#: restated here because this module imports no DSL: 2 for the pair of sums, 1 for the maximum).
SLOT_ARRAYS: Tuple[Tuple[str, int], ...] = (("warp_sums", 2), ("warp_maxima", 1))
#: the alignment, in bytes, the kernel allocates each slot array at: an array starts at the next multiple behind its predecessor.
SLOT_ALIGN_BYTES = 16


def eps_bits(eps: float) -> int:
    """The fp32 bit pattern of ``eps`` -- the constant the kernel adds (``0x358637BD`` for ``1e-6``)."""
    return struct.unpack("<I", struct.pack("<f", eps))[0]


@dataclass(frozen=True)
class Cfg:
    """The form of one kernel body: every field is a compile-time constant and the whole config is the compile key.  ``str`` is
    the compact form text the kernel symbol carries (the module docstring); ``repr`` is the field list."""

    HIDDEN: int
    EPS: float
    PDL: bool = False
    PDL_RELEASE: bool = False

    # --- derived (read-only) ---
    @property
    def THREADS(self) -> int:
        return self.HIDDEN // VEC

    @property
    def WARPS(self) -> int:
        return self.THREADS // WARP

    @property
    def WIDTH(self) -> int:
        """Codes per row: both halves, ``a``'s first."""
        return 2 * self.HIDDEN

    @property
    def SMEM_BYTES(self) -> int:
        """Shared memory of one thread block: the end of the last slot array (``smem_table``), the alignment gap between the
        arrays included."""
        last = smem_table(self)[-1]
        return last["offset"] + last["bytes"]

    @property
    def CTAS_PER_SM(self) -> int:
        """Thread blocks of this form one SM holds AT MOST (the thread limit; the compiled kernel's registers can bind first): the
        most one scheduling wave runs per SM."""
        return SM_THREADS // self.THREADS

    @property
    def LAUNCH_ARM(self) -> str:
        if self.PDL:
            return "release_wait" if self.PDL_RELEASE else "wait"
        return "release" if self.PDL_RELEASE else "plain"

    def __str__(self) -> str:
        try:
            eps = f"{eps_bits(self.EPS):08x}"
        except (struct.error, OverflowError, TypeError):
            eps = "invalid"
        return f"h{self.HIDDEN}_{self.LAUNCH_ARM}_eps{eps}"


def validate_hidden(hidden) -> int:
    """``hidden`` when it is structurally a half's width of this kernel: an ``int`` (``TypeError`` otherwise) that is a multiple
    of 256 in 256 .. 8192 (``ValueError`` otherwise).  Whether the entry SERVES a structurally valid width is ``SERVED_HIDDEN``."""
    if isinstance(hidden, bool) or not isinstance(hidden, int):
        raise TypeError(f"{NAME}: hidden must be an int, got {type(hidden).__name__}")
    if hidden < HIDDEN_STEP or hidden > MAX_HIDDEN or hidden % HIDDEN_STEP:
        raise ValueError(
            f"{NAME}: hidden must be a multiple of {HIDDEN_STEP} in {HIDDEN_STEP} .. {MAX_HIDDEN} (full warps of {VEC}-element threads, at most "
            f"{MAX_HIDDEN // VEC} threads); got {hidden}"
        )
    return hidden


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


def validate_cfg(cfg) -> Cfg:
    """``cfg`` when it is a form this kernel body has: ``TypeError`` for another type or a field of the wrong type, ``ValueError``
    naming the argument outside its structure or the inconsistent pair.  Messages name the host entry's arguments (``hidden``,
    ``eps``, ``pdl``, ``pdl_release``)."""
    if not isinstance(cfg, Cfg):
        raise TypeError(f"{NAME}: cfg must be a norm_pair_quant_decode_config.Cfg, got {type(cfg).__name__}")
    validate_hidden(cfg.HIDDEN)
    validate_eps(cfg.EPS)
    for name, value in (("pdl", cfg.PDL), ("pdl_release", cfg.PDL_RELEASE)):
        if not isinstance(value, bool):
            raise TypeError(f"{NAME}: {name} must be a bool, got {type(value).__name__}")
    if cfg.PDL_RELEASE and not cfg.PDL:
        raise ValueError(f"{NAME}: pdl_release releases dependents in front of this launch's own wait and needs pdl=True")
    return cfg


def validate_rows(rows) -> int:
    """``rows`` when a call of that many rows is served: an ``int`` (``TypeError``), at least one (``ValueError``), at most
    ``MAX_ROWS`` (``NotImplementedError``)."""
    if isinstance(rows, bool) or not isinstance(rows, int):
        raise TypeError(f"{NAME}: rows must be an int, got {type(rows).__name__}")
    if rows < 1:
        raise ValueError(f"{NAME}: rows must be at least 1, got {rows}")
    if rows > MAX_ROWS:
        raise NotImplementedError(f"{NAME} serves at most {MAX_ROWS} rows per call; got {rows}")
    return rows


def smem_table(cfg: Cfg) -> Tuple[Dict[str, Any], ...]:
    """The kernel's shared-memory buffers, one row each (the kernel docstring's table as data).  TWO arrays from the kernel's
    one allocator, one per block reduction, in allocation order: ``warp_sums`` (two fp32 words per warp: word ``w`` the warp sum
    of ``a``, word ``WARPS + w`` that of ``b``) and ``warp_maxima`` (one word per warp).  Each is written once by lane 0 of its
    warp before its reduction's thread-block barrier and read once behind it by lanes ``0 .. WARPS - 1`` of every warp.  No array
    is refilled inside a launch (two reductions never share one), so nothing releases it.  ``offset`` is the array's first byte
    in the thread block's shared memory: the end of its predecessor rounded up to ``SLOT_ALIGN_BYTES``."""
    rows, end = [], 0
    for (name, words_per_warp), reduction in zip(SLOT_ARRAYS, REDUCTIONS):
        offset = -(-end // SLOT_ALIGN_BYTES) * SLOT_ALIGN_BYTES
        size = 4 * words_per_warp * cfg.WARPS
        rows.append(
            dict(
                name=name,
                dtype="float32",
                elements=words_per_warp * cfg.WARPS,
                bytes=size,
                offset=offset,
                lane_stride_bytes=4,
                writers=f"lane 0 of each warp, before the thread-block barrier of {reduction}",
                readers=f"lanes 0 .. {cfg.WARPS - 1} of every warp, behind the thread-block barrier of {reduction}",
                refilled=False,
            )
        )
        end = offset + size
    return tuple(rows)


def barrier_ledger(cfg: Cfg) -> Dict[str, Dict[str, int]]:
    """The kernel's synchronization objects by name: TWO issues of the thread-block barrier, one inside each block reduction,
    in the order of ``REDUCTIONS``.  Every thread of the block takes part in each and issues each exactly once, so the two counts
    are equal by construction (``participants == issuing_lanes == THREADS``).  No other synchronization object exists."""
    return {f"the thread-block barrier of {reduction}": dict(participants=cfg.THREADS, issuing_lanes=WARP * cfg.WARPS) for reduction in REDUCTIONS}
