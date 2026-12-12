# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The norm pair + quantize DECODE kernel (two bf16 slabs in; E4M3 codes of both halves and one fp32 scale per row out; one
launch): the RMSNorm of each half under its own weight, then the dynamic FP8 quantization of the two normed halves side by side
under ONE row scale.  Config in ``norm_pair_quant_decode_config.py``, the host entry in ``norm/frost/norm_pair_quant_decode.py``.
Arch-portable PTX (global loads / stores, ``fma``, ``div.rn.f32``, ``rsqrt.approx.f32``, ``mul.f32``, ``max.f32``,
``min.xorsign.abs.f32``, ``cvt``, ``shfl.sync``, ``bar.sync``, ``griddepcontrol``) except the warp maximum, which
``tile_dsl.rowwise.block_reduce`` spells per target; the arch axis is an admission fact of the host entry, not a directory.

THREAD BLOCK: one per row; ``cfg.THREADS = HIDDEN / 8`` threads in ``cfg.WARPS`` FULL warps.  Thread ``t`` owns the elements
``8 t .. 8 t + 7`` of ``a``'s row and the same eight columns of ``b``'s row, and their sixteen code bytes.  Every thread has the
same role; thread 0 additionally stores the row's scale.

PIPELINE, in order, for every thread:

0. ``griddepcontrol.launch_dependents`` under ``cfg.PDL_RELEASE`` -- the kernel's first statement.
1. The thread's coordinates: ``lane = tid % 32``, ``warp = tid // 32`` (the kernel's own two statements).
2. Two 128-bit global loads: the thread's eight values of ``weight_a`` and of ``weight_b`` (constants of the layer).
3. ``griddepcontrol.wait`` under ``cfg.PDL``.
4. The two slot arrays, from ONE allocator.
5. Two 128-bit global loads: the thread's eight values of ``a`` and of ``b``.
6. Per half ``s = fma(v_j, v_j, s)`` over the eight values in element order, from ``+0``.
7. ``total_a, total_b``: ``block_reduce((s_a, s_b), ..., kind="sum_pair", order="ascending")`` -- both row sums behind the
   FIRST thread-block barrier.
8. Per half ``inv = rsqrt(total / HIDDEN + eps)``.
9. Per half, per element ``g = w + 1`` and ``y = bf16((v x inv) x g)``, kept as the fp32 value of that bf16.
10. ``amax``: ``block_reduce(max |y| over the sixteen values, ..., kind="max", order=None)`` -- the second thread-block barrier.
11. ``scale = max( div.rn(amax, 448), fp32(1 / (448 x 512)) )`` and ``inv8 = div.rn(1, scale)``
    (``tile_dsl.rowwise.fp8_dynamic_row_scale``).
12. Per half ONE 64-bit global store of eight code bytes (``tile_dsl.rowwise.row_store8_e4m3``, clamped): ``a``'s at column
    ``8 t`` of the row's codes, ``b``'s at column ``HIDDEN + 8 t``.
13. Thread 0: one 32-bit global store of ``scale``.

THE ROUNDING CHAIN IS THE CONTRACT.  Per half it is the chain of the add + RMSNorm + quantize decode kernel without its add
(``add_norm_quant_decode_f16.py``), at the same thread plan: the bf16 values widen exactly; the partial sum is one fused
multiply-add per element in element order from ``+0``; the row total is the ASCENDING butterfly (offsets 1, 2, 4, 8, 16 inside
each warp, then over the warp sums: the order is part of the bytes; the two halves' totals share one barrier and no addition,
so each is the total the single reduction of that kernel returns); the mean is an IEEE division by the width (never a multiply
by its reciprocal) plus ``eps``; the root is ``rsqrt.approx.f32``; the weight is ``w + 1``; ``y`` is two fp32 multiplies and THE
bf16 rounding of record.  Behind it the per-row FP8 rule (``row_quantize_fp8_decode_f16.py``) on the sixteen ``y`` of a thread:
the maximum of magnitudes over BOTH halves (exact in any order without a NaN), the two correctly rounded divisions, the floor
``0x36924925``, the product rounded to fp32 before it is rounded to E4M3.  So a row's codes and scale are the per-row rule on the
two normed halves side by side.  A row whose normed values hold a NaN or an infinity has unspecified codes and scale; every
other row is unaffected.

BATCH INVARIANCE AND REPLAY.  A thread block reads its own row of each half and nothing of another row; no reduction leaves the
block; there is no atomic and no cross-row scratch.  A row's bytes are a function of its values, the two weights and ``eps``
alone.  The row index enters ADDRESSES only.

BARRIER TABLE.  No mbarrier, no cluster operation, no ``cp.async`` group, no tensor memory, no loop with a run-time trip count.
ONE named barrier, issued twice in sequence by every thread (the same table in the three launch arms):

    barrier                                kind                 participants    issuing lanes            guard
    the thread-block barrier of step 7     named barrier 0,     cfg.THREADS     WARPS x 32, once each    none
    the thread-block barrier of step 10    the aligned form     cfg.THREADS     WARPS x 32, once each    none

``SUM(issuing lanes) = 32 x WARPS == THREADS`` for each: every thread the barrier counts reaches each issue exactly once, in
the same order, so the k-th issue of a thread meets the k-th issue of every other thread.  The barriers and the slot accesses
of the table below are emitted by ``block_reduce``, which elects nobody: the kernel reaches each of the two calls with every
thread, under ``const_expr``-only control flow, never from a warp-role branch and never behind an early return (there is none).
RUN-TIME BRANCHES.  Per call two, both inside the helper: in front of the barrier lane 0's slot stores, which rejoin in front
of it; behind the barrier the slot loads of the lanes below the warp count (the other lanes keep the reduction's identity),
which rejoin in front of the second-level shuffles (the sums) or warp maximum (the maximum).  Four in all; none holds a
shuffle, a warp reduction or a barrier.  The kernel adds a fifth behind the last barrier: thread 0's store of step 13.
``griddepcontrol.wait`` is not a barrier among the threads: every thread issues it, in front of step 4.

SHARED-MEMORY TABLE.  TWO arrays from ONE allocator, in this order; no tensor memory, no descriptor, no swizzle:

    buffer     dtype x words       writer                              reader                               refilled in a launch
    slots_s    fp32 x 2 WARPS      lane 0 of warp w: word w (the       lanes 0 .. WARPS - 1 of every        no: written once, read
                                   warp sum of a) and WARPS + w        warp: words lane and WARPS + lane,   once -> nothing releases it
                                   (of b), before the barrier of       behind it
                                   step 7
    slots_m    fp32 x WARPS        lane 0 of warp w, word w,           lanes 0 .. WARPS - 1 of every        no
                                   before the barrier of step 10       warp, word lane, behind it

Lanes address the slots directly at a 4-byte stride (one word per lane in an access phase); no swizzle because no descriptor
reads them.  Two reductions NEVER share an array: that is what makes "not refilled" true.  The kernel has no release of any
shared-memory stage.  EVERY SLOT LOAD IS READ IN FRONT OF THE NEXT BARRIER, by data dependence and not by source order: what
lane 0 stores to ``slots_m`` in front of the barrier of step 10 is the warp maximum of values normalized by BOTH row totals,
so the second-level shuffles that read the loads of ``slots_s`` precede that store; the loads of ``slots_m`` have no barrier
behind them.  That is why the two sums are one ``"sum_pair"`` call: as two calls, nothing in front of the second sum's
barrier would depend on the first sum's loads.

PDL SITES.  Under ``cfg.PDL`` the launch carries the programmatic-stream-serialization attribute and every thread issues
``griddepcontrol.wait`` behind the two weight loads of step 2 and BEFORE every other global access: every read of ``a`` / ``b``
and every store.  Under ``cfg.PDL_RELEASE`` (which needs ``cfg.PDL``) the release is the kernel's first statement, in front of
its own wait and of every load: it hands out nothing this kernel waits on.  CALLER OBLIGATIONS: (1) the two weights are not
written by any grid that may still be running when this one starts; (2) every grid that can start before this one completes
issues its own wait before it reads this launch's outputs and before it writes any operand of this launch; (3) under
``cfg.PDL_RELEASE`` such a grid can run beside this kernel AND beside this kernel's predecessor, so what it does in front of its
own wait is reads of layer constants only.  The kernel holds no tensor memory and ``cfg.SMEM_BYTES`` bytes of shared memory.

OPERANDS are device ADDRESSES (``Int64``) and the two row strides in bytes: the kernel addresses flat and reads no extent, so
no shape, stride or alignment of an operand enters the compiled kernel (the host entry checks them before every launch).
"""

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.memory

from cudnn.frost.tile_dsl.barrier import launch_dependent_grids, wait_on_dependent_grids
from cudnn.frost.tile_dsl.pointwise import abs_max_tree, f16x2_to_f32
from cudnn.frost.tile_dsl.rowwise import block_reduce, fp8_dynamic_row_scale, row_store8_e4m3, slot_words
from cudnn.frost.tile_dsl.tma import ld_global_v4, st_global

from .norm_pair_quant_decode_config import ELEMENT_BYTES, SCALE_BYTES, SLOT_ALIGN_BYTES, VEC, WARP

FP32, INT32, INT64, BF16 = cutlass.Float32, cutlass.Int32, cutlass.Int64, cutlass.BFloat16
PAIRS = VEC // 2  # element pairs of a thread per half: one 32-bit word of a 128-bit bf16 load


@cute.kernel
def frost_norm_pair_quant(
    cfg: cutlass.Constexpr,
    a: cutlass.Int64,  # device addresses: bf16 [rows, HIDDEN] with the row stride below (the first half of a row's codes)
    a_row: cutlass.Int64,  # byte stride between two rows of a
    b: cutlass.Int64,  # bf16 [rows, HIDDEN] with the row stride below (the second half)
    b_row: cutlass.Int64,  # byte stride between two rows of b
    weight_a: cutlass.Int64,  # bf16 [HIDDEN], contiguous
    weight_b: cutlass.Int64,  # bf16 [HIDDEN], contiguous
    codes: cutlass.Int64,  # E4M3 [rows, 2 x HIDDEN], contiguous
    scales: cutlass.Int64,  # fp32 [rows], contiguous
):
    if cutlass.const_expr(cfg.PDL_RELEASE):
        launch_dependent_grids()  # the first statement: in front of this launch's own wait (the config pins PDL_RELEASE -> PDL)
    tid, _, _ = cute.arch.thread_idx()
    row, _, _ = cute.arch.block_idx()
    lane = tid % WARP
    warp = tid // WARP
    row64 = row.to(INT64)
    tid64 = tid.to(INT64)
    col = tid64 * INT64(VEC * ELEMENT_BYTES)  # the byte of the thread's eight elements inside a row or a weight
    # the two norm weights are constants of the layer: they load BEFORE the dependent-launch wait; a and b behind it
    wa = ld_global_v4(weight_a + col, INT32)
    wb = ld_global_v4(weight_b + col, INT32)
    if cutlass.const_expr(cfg.PDL):
        wait_on_dependent_grids()
    alloc = cutlass.memory.SmemAllocator()  # ONE allocator; one slot array per reduction
    slots_s = alloc.allocate_tensor(FP32, cute.make_layout(slot_words("sum_pair", cfg.WARPS)), byte_alignment=SLOT_ALIGN_BYTES)
    slots_m = alloc.allocate_tensor(FP32, cute.make_layout(slot_words("max", cfg.WARPS)), byte_alignment=SLOT_ALIGN_BYTES)

    # the loaded vectors stay as their four packed 32-bit words; a value is widened (a bit move, exact) where it is used
    av = ld_global_v4(a + row64 * a_row + col, INT32)
    bv = ld_global_v4(b + row64 * b_row + col, INT32)
    # byte contract: ONE fused multiply-add per element, in element order, from +0 -- explicit, never the optimizer's contraction
    sumsq_a = FP32(0)
    sumsq_b = FP32(0)
    for p in cutlass.range_constexpr(PAIRS):
        a0, a1 = f16x2_to_f32(av[p], dtype=BF16)
        sumsq_a = cute.math.fma(a0, a0, sumsq_a)
        sumsq_a = cute.math.fma(a1, a1, sumsq_a)
    for p in cutlass.range_constexpr(PAIRS):
        b0, b1 = f16x2_to_f32(bv[p], dtype=BF16)
        sumsq_b = cute.math.fma(b0, b0, sumsq_b)
        sumsq_b = cute.math.fma(b1, b1, sumsq_b)
    # byte contract: each row total in the ASCENDING order (butterfly offsets 1, 2, 4, 8, 16 inside each warp, then over the warp
    # sums).  ONE call for both sums = ONE issue of the thread-block barrier: all cfg.THREADS threads reach it here, under
    # const_expr-only control flow.  Never two "sum" calls: the first sum's slot loads would have no reader in front of the
    # second sum's barrier (the module docstring's shared-memory table).
    total_a, total_b = block_reduce((sumsq_a, sumsq_b), lane, warp, slots_s, cfg.WARPS, kind="sum_pair", order="ascending")
    # byte contract: an IEEE division by the width (never a multiplication by 1 / width), then the default rsqrt (rsqrt.approx.f32)
    inv_a = cute.math.rsqrt(total_a / FP32(cfg.HIDDEN) + FP32(cfg.EPS))
    inv_b = cute.math.rsqrt(total_b / FP32(cfg.HIDDEN) + FP32(cfg.EPS))

    # byte contract: g = w + 1, y = bf16((v x inv) x g) -- the bf16 rounding of record; the row maximum and the codes read this value
    y_a = []
    y_b = []
    for p in cutlass.range_constexpr(PAIRS):
        a0, a1 = f16x2_to_f32(av[p], dtype=BF16)
        g0, g1 = f16x2_to_f32(wa[p], dtype=BF16)
        y_a.append(((a0 * inv_a) * (g0 + FP32(1))).to(BF16).to(FP32))
        y_a.append(((a1 * inv_a) * (g1 + FP32(1))).to(BF16).to(FP32))
    for p in cutlass.range_constexpr(PAIRS):
        b0, b1 = f16x2_to_f32(bv[p], dtype=BF16)
        g0, g1 = f16x2_to_f32(wb[p], dtype=BF16)
        y_b.append(((b0 * inv_b) * (g0 + FP32(1))).to(BF16).to(FP32))
        y_b.append(((b1 * inv_b) * (g1 + FP32(1))).to(BF16).to(FP32))
    # byte contract: the row maximum of magnitudes over BOTH halves (exact in any order without a NaN).  The call holds the
    # second issue of the thread-block barrier: all cfg.THREADS threads reach it here, outside any run-time branch.  What lane 0
    # stores in front of it depends on both row totals, which is what reads the loads of slots_s before this barrier.
    amax = block_reduce(abs_max_tree(y_a + y_b), lane, warp, slots_m, cfg.WARPS, kind="max", order=None)
    # byte contract: scale = max(div.rn(amax, 448), fp32(1 / (448 x 512))), inv8 = div.rn(1, scale); per element one fp32
    # multiply, the clamp to +-448, the saturating nearest-even convert; element j of a vector in byte j; a's half first
    scale, inv8 = fp8_dynamic_row_scale(amax)
    out = codes + row64 * INT64(cfg.WIDTH) + tid64 * INT64(VEC)
    row_store8_e4m3(out, y_a, inv8, clamp=True)
    row_store8_e4m3(out + INT64(cfg.HIDDEN), y_b, inv8, clamp=True)
    if tid == 0:
        st_global(scales + row64 * INT64(SCALE_BYTES), scale, FP32)


frost_norm_pair_quant.set_name_prefix("cudnn", remove_cutlass_symbol=True)

#: the kernel's operand addresses, in launch order (the host entry builds a launch's arguments by these names)
OPERANDS = ("a", "a_row", "b", "b_row", "weight_a", "weight_b", "codes", "scales")


@cute.jit
def launch(
    cfg: cutlass.Constexpr,
    a: cutlass.Int64,
    a_row: cutlass.Int64,
    b: cutlass.Int64,
    b_row: cutlass.Int64,
    weight_a: cutlass.Int64,
    weight_b: cutlass.Int64,
    codes: cutlass.Int64,
    scales: cutlass.Int64,
    rows: cutlass.Int32,
    stream: cuda.CUstream,
):
    """One launch: grid ``(rows, 1, 1)``, ``cfg.THREADS`` threads, the programmatic-stream-serialization attribute under
    ``cfg.PDL``.  ``rows`` and every address are runtime arguments; the config is the compile key."""
    frost_norm_pair_quant(cfg, a, a_row, b, b_row, weight_a, weight_b, codes, scales).launch(
        grid=(rows, 1, 1), block=(cfg.THREADS, 1, 1), stream=stream, use_pdl=cfg.PDL
    )
