# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The add + RMSNorm + quantize DECODE kernel (bf16 in; bf16, E4M3 or NVFP4 out; one launch): per row
``y = bf16( v * rsqrt(mean(v^2) + eps) * (1 + weight) )`` with ``v = x + residual`` (or ``x``), the residual updated in place, and the
codes of ``y`` in the convention of the projection that consumes them.  Config and forms in ``add_norm_quant_decode_config.py``, the
host entry in ``norm/frost/add_norm_quant_decode.py``.  Arch-portable PTX (global loads / stores, ``cvt``, ``div.rn``,
``rsqrt.approx``, ``rcp.approx.ftz``, ``shfl.sync``, ``bar.sync``, ``griddepcontrol``); the arch axis is an admission fact of the host
entry, not a directory.  The row form's warp maximum is ``tile_dsl.rowwise``'s: ``redux.sync.max.f32`` on a compute capability 10.x
target, a butterfly of ``max.f32`` on any other.

THREAD BLOCK: one per row; ``cfg.THREADS = hidden / 8`` threads in ``cfg.WARPS`` FULL warps; thread ``t`` owns the eight contiguous
elements ``8 t .. 8 t + 7`` of its row.  Every thread has the same role; lane 0 of each warp additionally publishes its warp's sum,
lanes ``0 .. WARPS - 1`` of each warp read the published sums, and in the NVFP4 form the even thread of each pair of threads (one
16-element block) stores the block's scale byte.  In the row form the same lanes publish and read the warp maxima, in an array of
their own, and thread 0 stores the row's scale.

PIPELINE, in order, for every thread:

1. ``idx = row x hidden + 8 t`` (signed 32-bit: the host entry bounds ``rows x hidden``).
2. Pre-wait loads: one 128-bit global load of the thread's eight ``weight`` values and, in the static and NVFP4 forms, one 32-bit
   load of ``scale[0]``.  Both are constants of the layer (the PDL-sites paragraph).  The row form takes no ``scale``.
3. ``griddepcontrol.wait`` under ``cfg.PDL``; ``griddepcontrol.launch_dependents`` under ``cfg.PDL_RELEASE``, directly behind the wait.
4. One 128-bit global load of ``x`` (and of ``residual`` under ``cfg.ADD``); bf16 -> fp32 is exact; ``v = x + residual`` is ONE fp32
   addition per element.
5. The thread's partial sum of squares: ``s = fma(v_j, v_j, s)`` for ``j = 0 .. 7`` from ``+0`` -- one FUSED multiply-add per element,
   in element order.  ``g_j = weight_j + 1`` (one fp32 addition).
6. Under ``cfg.ADD`` or ``cfg.STORE_RESIDUAL``: ``residual <- bf16(v)`` (nearest-even), one 128-bit global store.
7. Warp reduction: a butterfly over the 32 lanes with offsets 1, 2, 4, 8, 16 (``shfl.sync.bfly`` + one addition each); every lane of
   a warp then holds the same bits.
8. Lane 0 stores its warp's sum to shared memory (slot = warp index); the thread-block barrier; lanes ``0 .. WARPS - 1`` load slot
   ``lane``, the other lanes hold ``+0``; the same five-step butterfly.  Every thread of the block then holds the same row total.
9. ``inv = rsqrt.approx( div.rn(total, hidden) + eps )``: an IEEE division by the width, one addition, the hardware's approximate
   reciprocal square root.
10. ``y_j = bf16( (v_j x inv) x g_j )``: two fp32 multiplications, then nearest-even to bf16 -- THE normalized value of record; it stays
    in registers, widened back exactly, and the codes read it.  Under ``cfg.BF16_OUT`` one 128-bit global store of the eight values.
11. ``cfg.QUANT == "e4m3_static"``: ``code_j = e4m3( y_j x div.rn(1, scale) )`` (nearest-even, saturating at +-448), eight one-byte
    global stores.
12. ``cfg.QUANT == "nvfp4"``: the block maximum of ``|y|`` over the thread's eight elements and its neighbour's (one ``shfl.sync.bfly``
    of offset 1); the block scale ``byte, value = e4m3( scale x (max x fp32(1/6)) )``; the encode scale ``0`` for a zero block scale,
    else ``rcp.approx.ftz( value x rcp.approx.ftz(scale) )``; ``code_j = e2m1( y_j x encode scale )`` (nearest-even, saturating at
    +-6), two codes per byte (the even element in the low nibble), one 32-bit global store of the thread's four code bytes; the even
    thread of the pair stores the scale byte at its position in the 128 x 4 scale layout over (rows, blocks).
13. ``cfg.QUANT == "e4m3_row"``: the row's largest ``|y|`` -- the thread's maximum over its eight elements, one warp maximum, lane 0
    stores it to the SECOND slot array, the second thread-block barrier, lanes ``0 .. WARPS - 1`` load slot ``lane`` (the other lanes
    hold ``-inf``), one more warp maximum; ``s = max( div.rn(amax, 448), fp32(1 / (448 x 512)) )`` and ``inv = div.rn(1, s)``;
    ``code_j = e4m3( min.xorsign.abs(y_j x inv, 448) )`` (nearest-even, saturating), the thread's eight codes as ONE 64-bit global
    store; thread 0 stores ``s`` -- the value a consumer multiplies by -- as one 32-bit word at byte ``4 x row`` of the scale buffer.

THE SUM TREE AND THE ROUNDING CHAIN ARE THE CONTRACT.  The fused chain in element order is spelled here; steps 7 and 8 are ONE call,
``tile_dsl.rowwise.block_reduce(..., kind="sum", order="ascending")`` -- the butterfly offsets ASCENDING (1, 2, 4, 8, 16) at both
levels, the order named at the call because it is part of the bytes -- on this kernel's own ``lane`` / ``warp`` and its one slot
array; then an IEEE division by the width (never a multiplication by ``1 / hidden``) and the default ``rsqrt``.
``tile_dsl.pointwise.lane_group_sum`` pairs lanes in the opposite order (16, 8, 4, 2, 1)
and ``rmsnorm_rstd`` multiplies by a reciprocal width: the same quantity with other last bits, hence another bf16 value on some
elements.  The fused multiply-add is explicit (``cute.math.fma``), never left to the optimizer's contraction of ``s + v * v``; the
NVFP4 factor 1/6 is the bit pattern ``0x3E2AAAAB`` inside ``nvfp4_block_scale_global``, never an approximate reciprocal of a constant
that an assembler folds.  ``y`` is rounded to bf16 BEFORE any code is formed, so the codes are those of quantizing ``y`` itself.  The
row form's maximum is exact in any order (``block_reduce(..., kind="max", order=None)``; no value is a NaN by the entry's contract),
and its scale, reciprocal and codes are ``tile_dsl.rowwise.fp8_dynamic_row_scale`` and ``row_store8_e4m3``: two IEEE divisions, one
exact maximum against the floor's bit pattern ``0x36924925``, one fp32 multiplication per element.  The test module's rendering cell
pins these instructions; its reference cells pin the bytes.

BATCH INVARIANCE AND REPLAY.  A row's thread block reads its own row of ``x`` / ``residual``, the shared ``weight`` and ``scale``, and
nothing of another row; no reduction leaves the block; there is no atomic and no cross-row scratch.  A row's bytes are a
function of its operands and of (``hidden``, ``eps``, ``ADD``, ``QUANT``) alone.  The row index enters ADDRESSES only -- including the
position of an NVFP4 scale byte in the 128 x 4 layout, which moves with the row index while its value does not, and the position of
a row scale.

BARRIER TABLE.  No mbarrier, no cluster, no ``cp.async`` group, no loop with a run-time trip count.  The only synchronization object
is the thread-block barrier (named barrier 0, the aligned form), issued once per reduction over the block:

    forms              barrier                    site                        participants   issuing lanes           guard
    every form         1: the row sum (8)         block_reduce(kind="sum")    cfg.THREADS    WARPS x 32, once each   none (const_expr-only control flow)
    QUANT "e4m3_row"   2: the row maximum (13)    block_reduce(kind="max")    cfg.THREADS    WARPS x 32, once each   const_expr(cfg.ROW_SCALE): compile time

``SUM(issuing lanes) = 32 x WARPS == THREADS`` for each barrier: every thread the barrier counts reaches it exactly once on every
path.  The barriers and the slot accesses of the table below are emitted by ``block_reduce``; the kernel reaches each call with every
thread, outside any run-time branch.  In the row form the same named barrier is issued twice in sequence: every thread issues each
exactly once and in the same order, so one generation completes before any thread reaches the next site, and no thread returns
early.  THE RUN-TIME BRANCHES ON A THREAD'S WAY TO A BARRIER, each of which rejoins in front of it:

1. lane 0's slot store in front of each barrier (``block_reduce``'s ``if lane == 0``);
2. the slot load of lanes ``0 .. WARPS - 1`` behind each barrier (``block_reduce``'s ``if lane < warps``); in the row form the load
   behind barrier 1 lies in front of barrier 2;
3. in the row form, between barrier 1 and barrier 2, the IEEE division of the row total by the width (step 9).  The source has no
   branch there and the PTX one ``div.rn.f32``; the machine code has a check (``FCHK``) with a conditional call of the compiler's
   division routine.  This path is DATA DEPENDENT: the row total decides whether a thread takes it.  The routine touches no shared
   or global memory and no barrier, and it returns to its call site, in front of the second slot store.

Nothing else is conditional at run time in front of a barrier, and no barrier is issued under a condition, of a lane or of data.
BEHIND the last barrier: the same check of every later IEEE division (the width's in the forms with one barrier, the reciprocal of
the static scale, the row form's maximum by 448 and its reciprocal) and the guards of single global stores (the NVFP4 scale byte,
the row scale).  The config pins ``THREADS == hidden / 8`` in full warps.

SHARED-MEMORY TABLE.  One buffer per reduction, each an allocation of its own; no tensor memory, no descriptor:

    forms              buffer        dtype x elems    writer                          reader                               refilled in a launch
    every form         warp sums     fp32 x WARPS     lane 0 of warp w, slot w,       lanes 0 .. WARPS-1 of every warp,    no: written once, read
                                                      before barrier 1                slot = lane, behind barrier 1        once -> nothing releases it
    QUANT "e4m3_row"   warp maxima   fp32 x WARPS     lane 0 of warp w, slot w,       lanes 0 .. WARPS-1 of every warp,    no: written once, read
                                                      before barrier 2                slot = lane, behind barrier 2        once -> nothing releases it

Lanes address the slots directly at a 4-byte stride (one word per lane in an access phase); no swizzle because no descriptor reads
them.  The two reductions never share an array: a second fill of one array behind a barrier, while loads of the first fill can still
be pending, is the refill hazard ``block_reduce`` forbids.  WHAT KEEPS THE ARRAYS APART: each ``allocate_tensor`` call is an
allocation of its own, and the COMPILER places them -- 4 x WARPS bytes at alignment 16 each, the second where the first ends (byte
80 at 20 warps, without padding).  The allocator object carries no layout from one call to the next, so the placement is a fact of
the rendering, not of this source: the test module's rendering cell pins the second reduction's slot store and slot load at the
first one's addresses + 4 x WARPS bytes, and each slot load behind its own barrier.  Each hand-over between lanes has its own
barrier BETWEEN the writers' stores and the readers' loads, and neither array is written again, so no further synchronization is
owed.

PDL SITES.  Under ``cfg.PDL`` the launch carries the programmatic-stream-serialization attribute and every thread issues
``griddepcontrol.wait`` AFTER the pre-wait loads of step 2 and BEFORE its first read of ``x`` / ``residual`` and before every global
store.  CALLER OBLIGATION: ``weight`` (and ``scale`` under the static and NVFP4 forms) are not written by any launch that may still be
running when this one starts (they are constants of the layer).  Under ``cfg.PDL_RELEASE`` (which needs ``cfg.PDL``) the release
follows this launch's OWN wait directly: a dependent's pre-wait part can run beside this kernel, never beside this kernel's
predecessor.  CALLER OBLIGATION: every grid that can start before this one completes issues its own wait before it reads this launch's
outputs and before it writes any operand of this launch.  The kernel holds no tensor memory and 4 x WARPS bytes of shared memory per
reduction, so a co-resident dependent starves nothing.
"""

from typing import Optional

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.memory

from cudnn.frost.tile_dsl.barrier import launch_dependent_grids, wait_on_dependent_grids
from cudnn.frost.tile_dsl.pointwise import f16x2_to_f32, fp32_times_inv_to_e4m3, fp32_to_e2m1x2, fp32_to_fp16, nvfp4_block_scale_global, rcp_div_rn
from cudnn.frost.tile_dsl.rowwise import block_reduce, fp8_dynamic_row_scale, row_store8_e4m3, slot_words
from cudnn.frost.tile_dsl.sf_layout import sf_atom_offset
from cudnn.frost.tile_dsl.tma import ld_global_v4, st_global, st_global_v4

from .add_norm_quant_decode_config import ROW_SCALE_BYTES, SF_ATOM_BYTES, SF_TILE_ROWS, VEC, WARP

FP32, INT32, BF16, UINT8 = cutlass.Float32, cutlass.Int32, cutlass.BFloat16, cutlass.Uint8
PAIRS = VEC // 2  # element pairs of a thread: one 32-bit word of a 128-bit bf16 load or store, one byte of NVFP4 codes


def _bf16_words(vals):
    """The thread's eight fp32 values as the four 32-bit words of one 128-bit bf16 store (nearest-even, two values per word)."""
    return [fp32_to_fp16(vals[2 * p], vals[2 * p + 1], dtype=BF16) for p in range(PAIRS)]


def _row_values(vals):
    """The thread's eight fp32 values as the list of one eight-element row store (element ``j`` in byte ``j``)."""
    return [vals[j] for j in range(VEC)]


@cute.kernel
def frost_add_rms_norm_quant(
    cfg: cutlass.Constexpr,
    x: cute.Tensor,
    res: Optional[cute.Tensor],  # None unless cfg.ADD or cfg.STORE_RESIDUAL
    w: cute.Tensor,
    scale: Optional[cute.Tensor],  # None unless cfg.TAKES_SCALE (the static and the NVFP4 form)
    y: Optional[cute.Tensor],  # None unless cfg.BF16_OUT
    codes: Optional[cute.Tensor],  # None unless cfg.QUANT is not None
    sf: Optional[cute.Tensor],  # bytes: the NVFP4 block scales, or the row form's fp32 row scales (four per row); None otherwise
):
    tid, _, _ = cute.arch.thread_idx()
    row, _, _ = cute.arch.block_idx()
    lane = tid % WARP
    warp = tid // WARP
    col = tid * VEC
    idx = row * cfg.HIDDEN + col
    # the norm weight and the scale are constants of the layer: they load BEFORE the dependent-launch wait; x and the residual behind it
    wv = ld_global_v4((w.iterator + col).toint(), INT32)
    gs = FP32(0)
    if cutlass.const_expr(cfg.TAKES_SCALE):
        gs = scale[0]
    if cutlass.const_expr(cfg.PDL):
        wait_on_dependent_grids()
    if cutlass.const_expr(cfg.PDL_RELEASE):
        launch_dependent_grids()  # directly behind this launch's own wait (the config pins PDL_RELEASE -> PDL)
    alloc = cutlass.memory.SmemAllocator()  # a slot array per reduction over the block: each its own allocation, placed by the compiler
    smem = alloc.allocate_tensor(FP32, cute.make_layout(cfg.WARPS), byte_alignment=16)
    vals = cute.make_rmem_tensor((VEC,), FP32)
    weights = cute.make_rmem_tensor((VEC,), FP32)

    xv = ld_global_v4((x.iterator + idx).toint(), INT32)
    sumsq = FP32(0)
    rv = None  # bound on every path; the residual's words under cfg.ADD only (the same compile-time condition reads them)
    if cutlass.const_expr(cfg.ADD):
        rv = ld_global_v4((res.iterator + idx).toint(), INT32)
    for p in cutlass.range_constexpr(PAIRS):
        v0, v1 = f16x2_to_f32(xv[p], dtype=BF16)
        if cutlass.const_expr(cfg.ADD):
            r0, r1 = f16x2_to_f32(rv[p], dtype=BF16)
            v0 = v0 + r0
            v1 = v1 + r1
        vals[2 * p] = v0
        vals[2 * p + 1] = v1
        # byte contract: ONE fused multiply-add per element, in element order, from +0 -- explicit, never the optimizer's contraction
        sumsq = cute.math.fma(v0, v0, sumsq)
        sumsq = cute.math.fma(v1, v1, sumsq)
        w0, w1 = f16x2_to_f32(wv[p], dtype=BF16)
        weights[2 * p] = w0 + FP32(1)
        weights[2 * p + 1] = w1 + FP32(1)
    # ADD updates the residual in place; STORE_RESIDUAL (no add) initializes it to x
    if cutlass.const_expr(cfg.ADD or cfg.STORE_RESIDUAL):
        st_global_v4((res.iterator + idx).toint(), _bf16_words(vals), INT32)
    # byte contract: the row total in the ASCENDING order (butterfly offsets 1, 2, 4, 8, 16 inside each warp, then over the warp sums).
    # The call holds the thread-block barrier of the row sum: all cfg.THREADS threads reach it here, under const_expr-only control flow.
    total = block_reduce(sumsq, lane, warp, smem, cfg.WARPS, kind="sum", order="ascending")
    # byte contract: an IEEE division by the width (never a multiplication by 1 / width), then the default rsqrt (rsqrt.approx.f32)
    inv_rms = cute.math.rsqrt(total / FP32(cfg.HIDDEN) + FP32(cfg.EPS))

    amax = FP32(0)
    for j in cutlass.range_constexpr(VEC):
        v = ((vals[j] * inv_rms) * weights[j]).to(BF16).to(FP32)  # the bf16 rounding of record; the codes read this value
        vals[j] = v
        amax = cutlass.max(amax, cute.math.abs(v))
    if cutlass.const_expr(cfg.BF16_OUT):
        st_global_v4((y.iterator + idx).toint(), _bf16_words(vals), INT32)
    if cutlass.const_expr(cfg.QUANT == "e4m3_static"):
        inv = rcp_div_rn(gs)  # the IEEE reciprocal of the consumer's static scale
        for j in cutlass.range_constexpr(VEC):
            codes[idx + j] = fp32_times_inv_to_e4m3(vals[j], inv)
    if cutlass.const_expr(cfg.QUANT == "nvfp4"):
        # two adjacent threads own one 16-element block; gs is the global scale
        amax = cutlass.max(amax, cute.arch.shuffle_sync_bfly(amax, offset=1))
        s8, out_scale = nvfp4_block_scale_global(amax, gs)  # the stored block scale and the block's encode scale
        payload = INT32(0)
        for p in cutlass.range_constexpr(PAIRS):
            byte = fp32_to_e2m1x2(vals[2 * p] * out_scale, vals[2 * p + 1] * out_scale)
            payload = payload | (byte << INT32(p * 8))
        st_global((codes.iterator + (row * (cfg.HIDDEN // 2) + tid * PAIRS)).toint(), payload, INT32)
        if tid % 2 == 0:
            block = tid // 2
            sf[(row // SF_TILE_ROWS) * (cfg.SF_K_TILES * SF_ATOM_BYTES) + sf_atom_offset(row % SF_TILE_ROWS, block)] = s8.to(UINT8)
    if cutlass.const_expr(cfg.ROW_SCALE):
        # byte contract: the row maximum of |y| (exact in any order without a NaN), on its OWN slot array.  The call holds the
        # SECOND thread-block barrier: all cfg.THREADS threads reach it here, under const_expr-only control flow.
        amax_slots = alloc.allocate_tensor(FP32, cute.make_layout(slot_words("max", cfg.WARPS)), byte_alignment=16)
        row_amax = block_reduce(amax, lane, warp, amax_slots, cfg.WARPS, kind="max", order=None)
        # byte contract: scale = max(div.rn(amax, 448), fp32(1 / (448 x 512))), inv = div.rn(1, scale); per element one fp32
        # multiply, the clamp to +-448, the saturating nearest-even convert; the thread's eight codes as one 64-bit store
        row_scale, row_inv = fp8_dynamic_row_scale(row_amax)
        row_store8_e4m3((codes.iterator + idx).toint(), _row_values(vals), row_inv, clamp=True)
        if tid == 0:
            st_global((sf.iterator + row * ROW_SCALE_BYTES).toint(), row_scale, FP32)  # one 32-bit word per row, by address


frost_add_rms_norm_quant.set_name_prefix("cudnn", remove_cutlass_symbol=True)


@cute.jit
def launch(cfg: cutlass.Constexpr, x, res, w, scale, y, codes, sf, rows: cutlass.Int32, stream: cuda.CUstream):
    """One launch: grid ``(rows, 1, 1)``, ``cfg.THREADS`` threads, the programmatic-stream-serialization attribute under ``cfg.PDL``.
    ``rows`` is a runtime argument and the operand views are layout-dynamic; the config is the compile key."""
    frost_add_rms_norm_quant(cfg, x, res, w, scale, y, codes, sf).launch(grid=(rows, 1, 1), block=(cfg.THREADS, 1, 1), stream=stream, use_pdl=cfg.PDL)
