# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Config of the FP4 row quantization DECODE kernel (``row_quantize_fp4_decode_f16.py``): the limits it serves, the form of one kernel
body as a frozen ``Cfg``, and the two tables a reader audits (the barrier ledger, the shared-memory table) -- both EMPTY.  Importable
without the CuTe DSL and without torch (the host entry validates a ``Cfg`` before the DSL version gate runs).

The op, per block of sixteen consecutive elements of a row of a bf16 ``[rows, width]`` slab (fp32 arithmetic on bf16 values)::

    amax          = max |x_j|                                  over the block's sixteen elements
    byte, value   = e4m3( scale * (amax * fp32(1/6)) )         the block scale: nearest-even, saturating at 448
    encode        = 0                                          when value == 0
                  = rcp( value * rcp(scale) )                  otherwise: two approximate reciprocals
    code_j        = e2m1( x_j * encode )                       nearest-even on {0, 0.5, 1, 1.5, 2, 3, 4, 6}, saturating at +-6, sign kept
    codes         <- two codes per byte, the even element in the low nibble
    scales        <- byte, at the block's position in the 128 x 4 scale layout over (rows, blocks)

``scale`` is the GLOBAL scale of the operand: one fp32 value, the reciprocal of the consuming multiply's static input scale.

THE SOURCE of the sixteen values (``Cfg.SOURCE``).  ``None``: they are the block's sixteen elements of ``x``, a ``[rows, width]``
slab.  ``"swiglu"``: ``x`` is a ``[rows, 2 x width]`` slab that holds, per row, the GATE and the UP half of a gate / up product in
tiles of 128 columns -- columns ``128 j .. 128 j + 63`` are gate channels ``64 j .. 64 j + 63``, columns ``128 j + 64 .. 128 j + 127``
the up channels of the same 64 -- and the kernel forms the block's values in registers before the chain above::

    x_j           = bf16( silu(gate_j) * up_j )                silu(g) = g / (1 + 2^(g * fp32(-log2 e))); one rounding to bf16

``width`` stays the width of the QUANTIZED row under both sources: the codes, the block scales, the threads and the launch shape
of a width do not depend on the source.  The source changes which elements of ``x`` a thread reads and adds the SiLU chain and one
rounding in front of the block maximum; nothing behind the block's sixteen values knows it.

ONE THREAD PER BLOCK of sixteen elements.  Up to a width of 16384 a row is ONE thread block of ``width / 16`` threads; above it a
row is TWO thread blocks of ``width / 32`` threads each (``ROW_CTAS``, derived from the width), the second one owning the blocks
behind the first one's.  Either way ``THREADS`` threads in ``WARPS`` full warps, and each thread block owns whole scale atoms.  A
thread reads its own sixteen values and the shared ``scale``; nothing is reduced across threads or thread blocks.

WHAT CHANGES BYTES: the sixteen values of a block (under the ``"swiglu"`` source: the block's sixteen gate and sixteen up values)
and the value of ``scale``.  ``WIDTH`` moves addresses only.  WHAT NEVER DOES: the row count, a row's position, the other rows, the
other blocks of the row, which thread block of its row a block belongs to, ``PDL`` and ``PDL_RELEASE`` (control instructions).

THE FORM IS IN THE KERNEL SYMBOL.  ``str(cfg)`` is a compact text (``w5120_wait_release``: the width and the launch arm;
``w17408_swiglu_plain``: the source between them when there is one); the DSL appends it to the kernel's name, so two forms never
share a symbol and the form is readable inside the first 100 characters.  ``repr(cfg)`` stays the field list.
"""

from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

NAME = "the FP4 row quantization decode step"

BLOCK = 16  # elements per block scale = elements per thread: two 128-bit loads of the bf16 row, one 64-bit store of its codes
WARP = 32
#: the structural limits of ``width``: full warps of one-block threads (a multiple of ``BLOCK x WARP``), at most ``MAX_THREADS``
#: threads in a thread block and at most ``MAX_ROW_CTAS`` thread blocks a row.  A row wider than one thread block holds is split
#: into two of equal size, so its width is a multiple of ``2 x WIDTH_STEP``: each thread block is full warps.  Every such width
#: is also whole scale atoms (four scale columns each) per thread block: the scale buffer has no padded column, and the seam
#: between the two thread blocks of a row sits on an atom boundary.
WIDTH_STEP = BLOCK * WARP
MAX_THREADS = 1024
MAX_ROW_CTAS = 2
ONE_CTA_MAX_WIDTH = BLOCK * MAX_THREADS
MAX_WIDTH = MAX_ROW_CTAS * ONE_CTA_MAX_WIDTH
#: the widths the entry serves (per compute capability: the entry's ``WIDTH_CC``).
SERVED_WIDTH: Tuple[int, ...] = (5120, 17408)
#: the served row ceiling per call: the rows of one prompt of 8192 tokens (a row per token; the ceiling of the add + RMSNorm +
#: quantize decode step), so a decode step's row counts and a prompt's are served by the one compiled kernel.  More rows than one
#: scheduling wave holds on every served part: one wave holds ``CTAS_PER_SM`` x the SM count thread blocks, ``ROW_CTAS`` of them
#: a row.
MAX_ROWS = 8192
#: the element index ``row x width + column`` is a signed 32-bit value: ``MAX_ROWS x MAX_WIDTH`` (8192 x 32768 = 268435456) stays
#: below it, and so does the widest operand of a source, ``SOURCE_MAX_COLUMNS x MAX_ROWS x MAX_WIDTH`` (2 x 268435456) (an
#: invariant of these constants, never a decline of a call).
ROW_ADDRESS_LIMIT = 2**31 - 1
#: the sources of a block's sixteen values (``Cfg.SOURCE``; the module docstring): ``None`` -- the elements of ``x`` themselves --
#: and the gate / up source, whose ``x`` holds both halves of a gate / up product.
SOURCE_SWIGLU = "swiglu"
SOURCES: Tuple[Optional[str], ...] = (None, SOURCE_SWIGLU)
#: the gate / up tile of a row of ``x`` under ``SOURCE_SWIGLU``: ``SWIGLU_TILE`` columns, the first ``SWIGLU_HALF`` of them gate
#: channels and the rest the up channels of the same indices.  One tile holds the channels of one scale atom (four blocks of
#: sixteen), so a thread's gate values start ``SWIGLU_HALF`` columns per earlier atom behind its block's own offset.
SWIGLU_TILE = 128
SWIGLU_HALF = SWIGLU_TILE // 2
#: columns of ``x`` per quantized column, at most (the gate / up source reads two).
SOURCE_MAX_COLUMNS = 2
#: the widths the entry serves under ``SOURCE_SWIGLU`` (per compute capability: the entry's ``SOURCE_CC``).
SWIGLU_SERVED_WIDTH: Tuple[int, ...] = (17408,)
#: threads one SM holds: ``SM_THREADS // THREADS`` thread blocks co-reside (the kernel has no shared memory, and threads bind before
#: registers here).
SM_THREADS = 2048
#: the 128 x 4 scale layout: rows of one band, scale columns of one atom, bytes of one atom.
SF_TILE_ROWS = 128
SF_ATOM_COLS = 4
SF_ATOM_BYTES = SF_TILE_ROWS * SF_ATOM_COLS


@dataclass(frozen=True)
class Cfg:
    """The form of one kernel body: every field is a compile-time constant and the whole config is the compile key.  ``str`` is
    the compact form text the kernel symbol carries (the module docstring); ``repr`` is the field list."""

    WIDTH: int
    PDL: bool
    PDL_RELEASE: bool
    SOURCE: Optional[str] = None

    # --- derived (read-only) ---
    @property
    def SWIGLU(self) -> bool:
        """Whether the block's values are formed from the gate and up halves of ``x`` (``SOURCE_SWIGLU``)."""
        return self.SOURCE == SOURCE_SWIGLU

    @property
    def X_COLUMNS(self) -> int:
        """Columns of a row of ``x``: the width, or twice it under the gate / up source."""
        return SOURCE_MAX_COLUMNS * self.WIDTH if self.SWIGLU else self.WIDTH

    @property
    def ROW_CTAS(self) -> int:
        """Thread blocks a row: one up to ``ONE_CTA_MAX_WIDTH``, two above.  Derived from the width, so it is no field of the
        form: the compile key, the form text and the kernel symbol of a one-thread-block width do not know it."""
        return 1 if self.WIDTH <= ONE_CTA_MAX_WIDTH else MAX_ROW_CTAS

    @property
    def THREADS(self) -> int:
        """Threads of one thread block: one per block of sixteen elements the thread block owns."""
        return self.WIDTH // BLOCK // self.ROW_CTAS

    @property
    def WARPS(self) -> int:
        return self.THREADS // WARP

    @property
    def SMEM_BYTES(self) -> int:
        """The launch requests no shared memory."""
        return 0

    @property
    def SF_BLOCKS(self) -> int:
        """Block scales per row."""
        return self.WIDTH // BLOCK

    @property
    def SF_ATOMS(self) -> int:
        """Scale atoms (four scale columns each) per band of 128 rows."""
        return (self.SF_BLOCKS + SF_ATOM_COLS - 1) // SF_ATOM_COLS

    @property
    def CTAS_PER_SM(self) -> int:
        """Thread blocks of this form one SM holds: what one scheduling wave runs per SM."""
        return SM_THREADS // self.THREADS

    @property
    def LAUNCH_ARM(self) -> str:
        if self.PDL:
            return "wait_release" if self.PDL_RELEASE else "wait"
        return "release" if self.PDL_RELEASE else "plain"

    def __str__(self) -> str:
        return f"w{self.WIDTH}_{self.SOURCE}_{self.LAUNCH_ARM}" if self.SOURCE is not None else f"w{self.WIDTH}_{self.LAUNCH_ARM}"


def validate_width(width) -> int:
    """``width`` when it is structurally a row width of this kernel: an ``int`` (``TypeError`` otherwise) that is a multiple of 512 in
    512 .. 16384 (one thread block a row) or a multiple of 1024 above 16384 up to 32768 (two thread blocks a row); ``ValueError``
    otherwise.  Whether the entry SERVES a structurally valid width is ``SERVED_WIDTH``."""
    if isinstance(width, bool) or not isinstance(width, int):
        raise TypeError(f"{NAME}: width must be an int, got {type(width).__name__}")
    step = WIDTH_STEP if width <= ONE_CTA_MAX_WIDTH else MAX_ROW_CTAS * WIDTH_STEP
    if width < WIDTH_STEP or width > MAX_WIDTH or width % step:
        raise ValueError(
            f"{NAME}: width must be a multiple of {WIDTH_STEP} in {WIDTH_STEP} .. {ONE_CTA_MAX_WIDTH} (one thread block a row) or a multiple of "
            f"{MAX_ROW_CTAS * WIDTH_STEP} above {ONE_CTA_MAX_WIDTH} up to {MAX_WIDTH} (two thread blocks a row); full warps of one-block threads, "
            f"{BLOCK} elements per block scale, at most {MAX_THREADS} threads in a thread block; got {width}"
        )
    return width


def validate_source(source) -> Optional[str]:
    """``source`` when it is a source this kernel body has: ``None`` or a ``str`` (``TypeError`` otherwise) of ``SOURCES``
    (``ValueError`` otherwise).  Whether the entry SERVES a width under a source is ``SWIGLU_SERVED_WIDTH``."""
    if source is not None and not isinstance(source, str):
        raise TypeError(f"{NAME}: source must be a str or None, got {type(source).__name__}")
    if source not in SOURCES:
        raise ValueError(f"{NAME}: source must be None (x holds the values to quantize) or {SOURCE_SWIGLU!r} (x holds the gate and up halves); got {source!r}")
    return source


def validate_cfg(cfg) -> Cfg:
    """``cfg`` when it is a form this kernel body has: ``TypeError`` for another type or a field of the wrong type, ``ValueError``
    naming the argument outside its structure or the inconsistent pair.  Messages name the host entry's arguments (``width``, ``pdl``,
    ``pdl_release``, ``source``)."""
    if not isinstance(cfg, Cfg):
        raise TypeError(f"{NAME}: cfg must be a row_quantize_fp4_decode_config.Cfg, got {type(cfg).__name__}")
    validate_width(cfg.WIDTH)
    validate_source(cfg.SOURCE)
    for name, value in (("pdl", cfg.PDL), ("pdl_release", cfg.PDL_RELEASE)):
        if not isinstance(value, bool):
            raise TypeError(f"{NAME}: {name} must be a bool, got {type(value).__name__}")
    if cfg.PDL_RELEASE and not cfg.PDL:
        raise ValueError(f"{NAME}: pdl_release releases dependents after this launch's own wait and needs pdl=True")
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


def scale_rows(rows: int) -> int:
    """Rows of the 128 x 4 scale buffer that holds ``rows`` rows -- ``ceil(rows / 128) x 128``."""
    return (rows + SF_TILE_ROWS - 1) // SF_TILE_ROWS * SF_TILE_ROWS


def scale_byte_offset(cfg: Cfg, row, block):
    """The byte of block scale ``(row, block)`` in the scale buffer -- the host twin of the kernel's index: bands of 128 rows one
    after the other, ``SF_ATOMS`` atoms of 512 bytes each; inside a band the 128 x 4 atom rule."""
    from cudnn.frost.tile_dsl.sf_layout import sf_band_offset  # plain Python: no DSL import

    return sf_band_offset(row, block, cfg.SF_ATOMS)


def smem_table(cfg: Cfg) -> Tuple[Dict[str, Any], ...]:
    """The kernel's shared-memory buffers, one row each: NONE.  The launch requests no shared memory; every value lives in a
    thread's registers.  Nothing is refilled inside a launch, so nothing is released."""
    return ()


def barrier_ledger(cfg: Cfg) -> Dict[str, int]:
    """The kernel's synchronization objects: NONE.  No barrier, no warp shuffle: a thread owns its whole block, so no value
    crosses a thread, and none crosses the two thread blocks of a wide row.  The only ordering between launches is the
    dependent-launch pair of the launch arm."""
    return {}
