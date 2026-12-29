# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The FP4 row quantization DECODE kernel (bf16 in; E2M1 codes and E4M3 block scales out; one launch): per block of sixteen elements
of a row, the block scale under a global scale and the block's sixteen 4-bit codes, in the convention of the block-scaled multiply
that consumes them.  Config in ``row_quantize_fp4_decode_config.py``, the host entry in ``row_quantize/frost/row_quantize_fp4_decode.py``.
Arch-portable PTX (global loads / stores, ``max.f32``, ``mul.f32``, ``cvt``, ``rcp.approx.ftz``, ``griddepcontrol``; under the gate / up
source also ``ex2.approx.ftz``, ``add.f32`` and ``div.approx``); the arch axis is an admission fact of the host entry, not a directory.

THREAD BLOCKS: ``cfg.ROW_CTAS`` per row -- one up to a width of 16384, two above -- of ``cfg.THREADS`` threads each, in
``cfg.WARPS`` FULL warps.  Thread ``t`` of thread block ``p`` of a row owns the WHOLE block ``b = p x cfg.THREADS + t`` of that
row -- the sixteen contiguous elements ``16 b .. 16 b + 15``, their eight code bytes and their one scale byte; with one thread
block a row ``b`` is ``t`` and the product is not part of the kernel.  Every thread has the same role and no thread reads another
thread's value, in its own thread block or in the other one of its row.

PIPELINE, in order, for every thread:

1. ``gs = scale[0]``: one 32-bit global load, IN FRONT of the wait (a constant of the layer: the PDL-sites paragraph).
2. ``griddepcontrol.wait`` under ``cfg.PDL``; ``griddepcontrol.launch_dependents`` under ``cfg.PDL_RELEASE``, directly behind the wait.
3. Two 128-bit global loads of the thread's sixteen bf16 values at element ``row x width + 16 b`` (a signed 32-bit element index:
   the config bounds ``rows x width``); bf16 -> fp32 is exact.  UNDER THE GATE / UP SOURCE (``cfg.SWIGLU``; ``x`` is
   ``[rows, 2 x width]``) these two loads read the block's sixteen GATE values at element ``row x 2 width + 16 b + 64 (b // 4)`` --
   block ``b`` sits in the gate / up tile ``b // 4`` of its row, 64 columns of up values behind each earlier tile's gate values --
   two more 128-bit loads read its sixteen UP values 64 elements behind them, and the block's values are
   ``x_j = bf16( silu(gate_j) x up_j )``: ``tile_dsl.pointwise.silu_ex2_div_approx``, one ``mul.f32``, ONE rounding to bf16
   (nearest-even) and the exact widening back.  Steps 4 to 7 read these sixteen values and nothing else of the source.
4. ``amax = max |x_j|``: a ternary tree of ``max.f32`` on magnitudes.
5. The block scale ``byte, value = e4m3( gs x (amax x fp32(1/6)) )`` -- ``amax x fp32(1/6)`` FIRST, two fp32 multiplies -- and the
   encode scale: ``0`` when ``value`` is zero, else ``rcp.approx.ftz( value x rcp.approx.ftz(gs) )``.
6. ``code_j = e2m1( x_j x encode scale )`` (nearest-even, saturating at +-6, the sign kept on a zero): sixteen multiplies, eight
   pair converts, ONE 64-bit global store of the block's eight code bytes (two codes per byte, the even element in the low nibble).
7. One byte store of the scale byte at the block's position in the 128 x 4 scale layout over (rows, blocks).

THE ROUNDING CHAIN IS THE CONTRACT.  Steps 5 and 6 are ``tile_dsl.pointwise.nvfp4_block_scale_global`` and
``tile_dsl.rowwise.row_store16_e2m1``: the factor 1/6 is the bit pattern ``0x3E2AAAAB`` inside the helper, never an approximate
reciprocal of a constant that an assembler folds; the two reciprocals of the encode scale are the hardware's approximate ones, inside
the run-time guard of the zero rule; no division appears outside the gate / up source's SiLU.  THE SiLU OF THAT SOURCE is the
decode convention ``g / (1 + 2^(g x fp32(-log2 e)))`` -- ``mul.f32`` by the bit pattern ``0xBFB8AA3B``, ``ex2.approx.ftz``, ``add.f32``
of 1, ``div.approx`` in one opaque block, so nothing contracts across it -- and its product with the up value is rounded to bf16
ONCE; a block of that source is unspecified when one of its sixteen products is not finite as bf16 (a NaN or an infinity among its
operands, or finite operands whose product leaves the bf16 range), exactly as a block of ``x`` that holds such a value is.
The block maximum is exact in any order for a block without a NaN.  THE
MAXIMUM IS ``max.f32``, which returns the OTHER operand when one operand is a NaN, where a compare-and-select maximum keeps the NaN:
on a block that holds a NaN this kernel's bytes are unspecified and may differ from another kernel of the same convention; every
other block is unaffected.  The test module's rendering cell pins these instructions; its reference cells pin the bytes.

BATCH INVARIANCE AND REPLAY.  A thread reads its own sixteen values (under the gate / up source: its block's sixteen gate and
sixteen up values) and the shared ``scale``, and nothing of another block or row; there is no reduction, no atomic and no scratch.
A block's bytes are a function of those values and of ``scale`` alone.  The
row index and the thread block's index in its row enter ADDRESSES only -- including the position of a scale byte in the 128 x 4
layout, which moves with the row index while its value does not.  The three address sites (the row loads, the code store, the
scale byte's store) use the ONE block index ``b``: each of the ``width / 16`` blocks of a row is read and written by exactly one
thread, so no two threads write one byte.  The gate / up source changes the READ addresses only: the four blocks of a tile read
its 64 gate and its 64 up columns once each, and the tiles cover the ``2 x width`` columns of a row once.

BARRIER TABLE.  No mbarrier, no named barrier, no warp shuffle, no cluster operation, no ``cp.async`` group, no loop with a run-time
trip count:

    barrier    kind    participants    issuing lanes    guard
    (none)     --      0               0                every statement is per thread; the only run-time branch (the zero rule's
                                                        guard around the two reciprocals) joins before the sixteen multiplies

``SUM(issuing lanes) == 0 ==`` the count of every barrier: there is none.

The two thread blocks of a wide row share nothing: the table is the same at one and at two thread blocks a row.

SHARED-MEMORY TABLE.  No buffer: the launch requests 0 bytes of shared memory and no tensor memory.  Nothing is refilled inside a
launch, so nothing is released.

PDL SITES.  Under ``cfg.PDL`` the launch carries the programmatic-stream-serialization attribute and every thread issues
``griddepcontrol.wait`` AFTER the load of ``scale[0]`` and BEFORE its first read of ``x`` and before every global store.  CALLER
OBLIGATION: ``scale`` is not written by any launch that may still be running when this one starts (it is a constant of the layer).
Under ``cfg.PDL_RELEASE`` (which needs ``cfg.PDL``) the release follows this launch's OWN wait directly: a dependent's pre-wait part
can run beside this kernel, never beside this kernel's predecessor.  CALLER OBLIGATION: every grid that can start before this one
completes issues its own wait before it reads this launch's outputs and before it writes any operand of this launch.  The kernel
holds no shared and no tensor memory, so a co-resident dependent starves nothing.
"""

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute

from cudnn.frost.tile_dsl.barrier import launch_dependent_grids, wait_on_dependent_grids
from cudnn.frost.tile_dsl.pointwise import abs_max_tree, nvfp4_block_scale_global, silu_ex2_div_approx
from cudnn.frost.tile_dsl.rowwise import ROW_VEC, row_load8, row_store16_e2m1
from cudnn.frost.tile_dsl.sf_layout import sf_band_offset

from .row_quantize_fp4_decode_config import BLOCK, SF_ATOM_COLS, SWIGLU_HALF

BF16, FP32, UINT8 = cutlass.BFloat16, cutlass.Float32, cutlass.Uint8


def silu_times_up_bf16(gate, up):
    """The gate / up source's sixteen values, ``bf16( silu(gate_j) x up_j )`` widened back to fp32: per element the SiLU of the
    decode convention (one opaque block), one fp32 multiply and ONE nearest-even rounding to bf16.  A trace-time helper of the
    kernel body's top level: it emits straight-line code per element and holds no control flow."""
    return [(silu_ex2_div_approx(g) * u).to(BF16).to(FP32) for g, u in zip(gate, up)]


@cute.kernel
def frost_row_quantize_fp4(cfg: cutlass.Constexpr, x: cute.Tensor, scale: cute.Tensor, codes: cute.Tensor, sf: cute.Tensor):
    tid, _, _ = cute.arch.thread_idx()
    row, part, _ = cute.arch.block_idx()
    # the global scale is a constant of the layer: it loads BEFORE the dependent-launch wait; the row behind it
    gs = scale[0]
    if cutlass.const_expr(cfg.PDL):
        wait_on_dependent_grids()
    if cutlass.const_expr(cfg.PDL_RELEASE):
        launch_dependent_grids()  # directly behind this launch's own wait (the config pins PDL_RELEASE -> PDL)
    # the block of sixteen this thread owns: with one thread block a row the thread index itself (no term is traced); with two,
    # the second thread block's blocks follow the first one's
    blk = part * cfg.THREADS + tid if cutlass.const_expr(cfg.ROW_CTAS > 1) else tid
    # the element of the block's first value in its row of x.  Under the gate / up source a row is tiles of 64 gate columns then
    # the 64 up columns of the same channels, and a tile holds the four blocks of one scale atom: the block's gate values start
    # 64 columns per earlier tile behind the block's own offset, its up values 64 columns behind them
    elem = row * cfg.X_COLUMNS + blk * BLOCK + (blk // SF_ATOM_COLS) * SWIGLU_HALF if cutlass.const_expr(cfg.SWIGLU) else row * cfg.WIDTH + blk * BLOCK
    head = row_load8((x.iterator + elem).toint(), dtype=BF16) + row_load8((x.iterator + (elem + ROW_VEC)).toint(), dtype=BF16)
    # byte contract of the gate / up source: SiLU(gate) x up in fp32, ONE rounding to bf16, then the chain every source shares
    vals = (
        silu_times_up_bf16(
            head,
            row_load8((x.iterator + (elem + SWIGLU_HALF)).toint(), dtype=BF16) + row_load8((x.iterator + (elem + SWIGLU_HALF + ROW_VEC)).toint(), dtype=BF16),
        )
        if cutlass.const_expr(cfg.SWIGLU)
        else head
    )
    # byte contract: the block maximum of magnitudes (exact in any order without a NaN), then the block scale and the encode scale
    # of the global-scale convention: gs x (amax x fp32(1/6)), an E4M3 rounding, two approximate reciprocals behind the zero rule
    amax = abs_max_tree(vals)
    byte, encode = nvfp4_block_scale_global(amax, gs)
    # byte contract: sixteen fp32 multiplies, eight saturating nearest-even pair converts, ONE 64-bit store; element j in nibble j
    row_store16_e2m1((codes.iterator + (row * (cfg.WIDTH // 2) + blk * (BLOCK // 2))).toint(), vals, encode)
    sf[sf_band_offset(row, blk, cfg.SF_ATOMS)] = byte.to(UINT8)


frost_row_quantize_fp4.set_name_prefix("cudnn")


@cute.jit
def launch(cfg: cutlass.Constexpr, x, scale, codes, sf, rows: cutlass.Int32, stream: cuda.CUstream):
    """One launch: grid ``(rows, cfg.ROW_CTAS, 1)``, ``cfg.THREADS`` threads, no shared memory, the
    programmatic-stream-serialization attribute under ``cfg.PDL``.  ``rows`` is a runtime argument and the operand views are
    layout-dynamic; the config is the compile key."""
    frost_row_quantize_fp4(cfg, x, scale, codes, sf).launch(grid=(rows, cfg.ROW_CTAS, 1), block=(cfg.THREADS, 1, 1), stream=stream, use_pdl=cfg.PDL)
