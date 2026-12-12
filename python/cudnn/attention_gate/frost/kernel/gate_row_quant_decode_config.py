# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Config of the attention gate + row quantization DECODE kernel (``gate_row_quant_decode_f16.py``): the limits it serves, the
form of one kernel body as a frozen ``Cfg``, and the two tables a reader audits (the barrier ledger, the shared-memory table).
Importable without the CuTe DSL and without torch (the host entry validates a ``Cfg`` before the DSL version gate runs).

The op, per row of two bf16 ``[rows, width]`` slabs (fp32 arithmetic on the bf16 values)::

    s_j     = 1 / (1 + 2^(g_j x fp32(-log2 e)))          the sigmoid of the gate: one fp32 multiply, ``ex2.approx.f32``, one fp32
                                                         add, ``div.full.f32``
    y_j     = bf16( a_j x s_j )                          one fp32 multiply, ONE rounding to bf16 (nearest-even): the gated value
    amax    = max |y_j|                                  over the row
    scale   = max( amax / 448, fp32(1 / (448 * 512)) )   one correctly rounded fp32 division, one exact maximum
    inv     = 1 / scale                                  one correctly rounded fp32 division
    code_j  = e4m3( clamp(y_j * inv, -448, 448) )        one fp32 multiplication, nearest-even to E4M3, saturating at +-448
    codes   <- code_j, one byte per element              scales <- scale, one fp32 value per row

One thread block per row.  Thread ``t`` owns ONE vector of ``VEC`` = 8 consecutive elements of its row, the elements
``8 t .. 8 t + 7`` (one 128-bit load of each input, one 64-bit store of the codes), so ``THREADS = width / 8`` and the width is
a multiple of 256: the threads are full warps.  The row maximum is one block reduction over the threads' maxima; everything else
is element-wise.

WHAT CHANGES BYTES: the row's ``(attn, gate)`` values.  WHAT NEVER DOES: the row count, a row's position, the other rows, ``PDL``
and ``PDL_RELEASE`` (control instructions).

THE FORM IS IN THE KERNEL SYMBOL.  ``str(cfg)`` is a compact text (``w6144_release_wait``: the width and the launch arm); the DSL
appends it to the kernel's name, so two forms never share a symbol and the form is readable inside the first 100 characters.
``repr(cfg)`` stays the field list.
"""

from dataclasses import dataclass
from typing import Any, Dict, Tuple

NAME = "the attention gate + row quantize decode step"

VEC = 8  # elements per thread: one 128-bit load of each bf16 input, one 64-bit store of the codes
WARP = 32
MAX_THREADS = 1024  # threads of one thread block
#: the structural limits of ``width``: one vector per thread in full warps (a multiple of ``WIDTH_STEP``), at most ``MAX_THREADS``
#: threads.
WIDTH_STEP = VEC * WARP
MAX_WIDTH = VEC * MAX_THREADS
#: the widths the entry serves.
SERVED_WIDTH: Tuple[int, ...] = (6144,)
#: the served row ceiling per call (the ceiling of the attention-gate decode steps of this library).
MAX_ROWS = 160
#: the most threads one SM of a served part holds: AT MOST ``SM_THREADS // THREADS`` thread blocks co-reside.  A bound over the
#: served parts, not a count: the registers of the compiled kernel can bind first, and then ONE thread block occupies an SM.
SM_THREADS = 2048
ELEMENT_BYTES = 2  # bf16
SCALE_BYTES = 4  # one fp32 scale per row
#: the two fp32 constants of the gate's sigmoid, as bit patterns: ``fp32(-log2 e)`` (the multiplier of the gate in front of the
#: base-2 exponential) and 1 (the addend of the denominator and the numerator of the division).
NEG_LOG2E_BITS = 0xBFB8AA3B
ONE_BITS = 0x3F800000


@dataclass(frozen=True)
class Cfg:
    """The form of one kernel body: every field is a compile-time constant and the whole config is the compile key.  ``str`` is
    the compact form text the kernel symbol carries (the module docstring); ``repr`` is the field list."""

    WIDTH: int
    PDL: bool
    PDL_RELEASE: bool

    # --- derived (read-only) ---
    @property
    def THREADS(self) -> int:
        """Threads per thread block: one per vector of ``VEC`` elements of the row."""
        return self.WIDTH // VEC

    @property
    def WARPS(self) -> int:
        return self.THREADS // WARP

    @property
    def SMEM_BYTES(self) -> int:
        """Shared memory of one thread block: one fp32 word per warp (the warp maxima of the row maximum)."""
        return 4 * self.WARPS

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
        return f"w{self.WIDTH}_{self.LAUNCH_ARM}"


def validate_width(width) -> int:
    """``width`` when it is structurally a row width of this kernel: an ``int`` (``TypeError`` otherwise) that is a multiple of
    256 in 256 .. 8192 (``ValueError`` otherwise).  Whether the entry SERVES a structurally valid width is ``SERVED_WIDTH``."""
    if isinstance(width, bool) or not isinstance(width, int):
        raise TypeError(f"{NAME}: width must be an int, got {type(width).__name__}")
    if width < WIDTH_STEP or width > MAX_WIDTH or width % WIDTH_STEP:
        raise ValueError(
            f"{NAME}: width must be a multiple of {WIDTH_STEP} in {WIDTH_STEP} .. {MAX_WIDTH} (one {VEC}-element vector per thread in full warps, "
            f"at most {MAX_THREADS} threads); got {width}"
        )
    return width


def validate_cfg(cfg) -> Cfg:
    """``cfg`` when it is a form this kernel body has: ``TypeError`` for another type or a field of the wrong type, ``ValueError``
    naming the argument outside its structure or the inconsistent pair.  Messages name the host entry's arguments (``width``,
    ``pdl``, ``pdl_release``)."""
    if not isinstance(cfg, Cfg):
        raise TypeError(f"{NAME}: cfg must be a gate_row_quant_decode_config.Cfg, got {type(cfg).__name__}")
    validate_width(cfg.WIDTH)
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
    """The kernel's shared-memory buffers, one row each: ONE.  Written once and read once per launch, so nothing releases it."""
    return (
        dict(
            name="warp maxima",
            dtype="fp32",
            elems=cfg.WARPS,
            writer="lane 0 of each warp, its own word, before the thread-block barrier",
            reader="behind the barrier: the lanes below the warp count of every warp, word = lane",
            refilled_in_a_launch=False,
        ),
    )


def barrier_ledger(cfg: Cfg) -> Dict[str, int]:
    """The kernel's synchronization objects by name with their participant count: ONE thread-block barrier (inside the block
    reduction of the row maximum), issued once by every thread of the block.  No mbarrier."""
    return {"the thread-block barrier of the row maximum": cfg.THREADS}
