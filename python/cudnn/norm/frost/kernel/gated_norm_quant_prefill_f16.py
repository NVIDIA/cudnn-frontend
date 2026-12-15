# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The gated RMSNorm + quantize PREFILL kernel (two bf16 slabs ``o`` and ``z`` in; E4M3 codes, and under ``cfg.BF16_OUT`` the bf16
values they are formed from, out; one launch): per head of 128 the RMSNorm of ``o`` under the norm weight, times ``SiLU(z)``,
rounded once to bf16 and quantized with one static scale.  Config in ``gated_norm_quant_prefill_config.py``, the host entry in
``norm/frost/gated_norm_quant_prefill.py``.  Arch-portable PTX (global loads / stores, ``mul.rn.f32x2``, ``add.f32``, ``fma``,
``rsqrt.approx.f32``, ``ex2.approx``, ``div.rn.f32``, ``cvt``, ``shfl.sync``); the arch axis is an admission fact of the host
entry, not a directory.

THREAD BLOCK: one per row; ``cfg.THREADS = HEADS x 16`` threads in ``cfg.WARPS`` FULL warps.  Thread ``t`` owns the elements
``8 t .. 8 t + 7`` of the row: head ``t // 16``, columns ``8 (t % 16) ..`` of that head and of the weight.  A half-warp is one
head; every thread has the same role.

PIPELINE, in order, for every thread:

1. One 128-bit global load of the thread's eight weights and one 32-bit load of the scale; ``inv_s = div.rn(1, scale)``.
2. Two 128-bit global loads: the thread's eight values of ``o`` and of ``z``.
3. The eight squares as UNFUSED products (``mul.rn.f32x2``) and their balanced tree ``((s0 + s1) + (s2 + s3)) + ...``.
4. The head's sum: four warp shuffles with the offsets 1, 2, 4, 8 (``tile_dsl.rowwise.lane_group_sum_ascending`` over the 16
   lanes of the head).
5. ``inv = rsqrt(ss / 128 + eps)``.
6. Per element ``y = ((o x inv) x w) x (z / (1 + exp(-z)))`` and ONE rounding to bf16, two elements per convert.
7. Under ``cfg.BF16_OUT`` one 128-bit global store of the eight bf16 values.
8. One 64-bit global store of the eight code bytes of ``bf16 value x inv_s`` (``tile_dsl.rowwise.row_store8_e4m3``, unclamped:
   the convert saturates).

THE ROUNDING CHAIN IS THE CONTRACT: it is the tail of the fused GDN decode step (``linear_attention/frost/kernel/
gdn_decode_fused_f16.py``), so a prompt row has the bytes that step writes for the same ``o``, ``z``, weight, scale and ``eps``.
The bf16 values widen exactly.  Each square is one correctly rounded product that no pass may fuse into the sum.  The sum of a
head is the balanced binary tree over its 128 squares IN ELEMENT ORDER: eight leaves per thread, then lane pairs at the offsets
1, 2, 4, 8 -- fp32 addition commutes, so both lanes of a pair hold the same bits and every lane ends with the head's sum.  The
mean and ``eps``, the root and the gate are that kernel's expressions, spelled the same way.  The product is three
multiplications from the left.  bf16 is rounded once (nearest-even) and the codes are those of that bf16 value times the
correctly rounded reciprocal of the scale, rounded once to E4M3 (nearest-even, saturating at +-448).  A head that holds a NaN
has a NaN in every ``out``; a head that holds an infinity and no NaN has a NaN at that element and signed zeros at its other
elements (the root of an infinite sum is zero); the code of a NaN is unspecified; every other head and row is unaffected.

BATCH INVARIANCE AND REPLAY.  A thread block reads its own row and nothing of another; a head's sum never leaves its
half-warp; there is no atomic, no scratch and no shared memory.  A head's bytes are a function of its values, the weight, the
scale and ``eps`` alone.  The row index enters ADDRESSES only.

BARRIER TABLE.  None: no thread-block barrier, no named barrier, no mbarrier, no cluster operation, no ``cp.async`` group, no
dependent-launch control, no loop with a run-time trip count.  The only value that crosses threads is a head's partial sum,
by ``shfl.sync`` with the full-warp mask: every thread of the ``cfg.WARPS`` full warps reaches each of the four shuffles
exactly once, in straight-line code, and the partner of a lane under an offset below 16 is in its own half-warp.
RUN-TIME BRANCHES.  None in this text.  The IEEE divisions (the scale's reciprocal, one per thread with the same operands in
every lane; the gate's, eight per thread, data-dependent) carry the instruction's own slow path, which holds no shuffle and no
memory access; every shuffle precedes the gate's first division (asserted on every rendering).

SHARED-MEMORY TABLE.  None: 0 bytes.  Nothing is handed over through memory, so nothing is released.  Global memory: every
thread reads its eight weights and the scale; each element of ``o`` / ``z`` is read by ONE thread, each byte of ``codes`` /
``out`` is written by ONE thread; the host entry declines a written operand that overlaps any operand.

OPERANDS are device ADDRESSES (``Int64``) and the two row strides in bytes: the kernel addresses flat and reads no extent, so
no shape, stride or alignment of an operand enters the compiled kernel (the host entry checks them before every launch).
"""

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute

from cudnn.frost.tile_dsl.pointwise import f16x2_to_f32, fp32_to_fp16, rcp_div_rn, vec_mul_vec_pair
from cudnn.frost.tile_dsl.rowwise import lane_group_sum_ascending, row_store8_e4m3
from cudnn.frost.tile_dsl.tma import ld_global, ld_global_v4, st_global_v4

from .gated_norm_quant_prefill_config import ELEMENT_BYTES, HEAD_DIM, HEAD_LANES, VEC

FP32, INT32, INT64, BF16 = cutlass.Float32, cutlass.Int32, cutlass.Int64, cutlass.BFloat16
PAIRS = VEC // 2  # element pairs of a thread: one 32-bit word of a 128-bit bf16 load or store
VEC_BYTES = VEC * ELEMENT_BYTES


def _square_sum(values):
    """The thread's leaf of a head's tree: the balanced sum ``((s0 + s1) + (s2 + s3)) + ...`` of the eight squares, each ONE
    rounded product with an explicit rounding mode (``mul.rn.f32x2``).  Plain Python on purpose, not ``@cute.jit``: the ``while``
    folds a Python list while the kernel is traced and emits eight products and seven additions in a straight line, so there is
    no loop or branch for the DSL to transform (the fused decode kernel spells its ``_balanced_sum`` the same way)."""
    vec = cutlass.Vector.from_elements(tuple(values), FP32)
    squares = vec_mul_vec_pair(vec, vec, VEC)
    parts = [FP32(squares[j]) for j in range(VEC)]
    while len(parts) > 1:
        parts = [parts[j] + parts[j + 1] for j in range(0, len(parts), 2)]
    return parts[0]


@cute.kernel
def frost_gated_norm_quant_prefill(
    cfg: cutlass.Constexpr,
    o: cutlass.Int64,  # device addresses: bf16 [rows, WIDTH] with the row stride below
    o_row: cutlass.Int64,  # byte stride between two rows of o
    z: cutlass.Int64,  # bf16 [rows, WIDTH] with the row stride below
    z_row: cutlass.Int64,  # byte stride between two rows of z
    weight: cutlass.Int64,  # bf16 [HEAD_DIM], contiguous
    scale: cutlass.Int64,  # fp32, one element
    codes: cutlass.Int64,  # E4M3 [rows, WIDTH], contiguous
    out: cutlass.Int64,  # bf16 [rows, WIDTH], contiguous; never addressed unless cfg.BF16_OUT
):
    tid, _, _ = cute.arch.thread_idx()
    row, _, _ = cute.arch.block_idx()
    row64 = row.to(INT64)
    tid64 = tid.to(INT64)
    col = tid64 * INT64(VEC_BYTES)  # the byte of the thread's eight elements inside a row
    wv = ld_global_v4(weight + (tid % HEAD_LANES).to(INT64) * INT64(VEC_BYTES), INT32)
    # byte contract: the correctly rounded reciprocal of the static scale (div.rn), formed once per thread
    inv_s = rcp_div_rn(ld_global(scale, FP32))
    ov = ld_global_v4(o + row64 * o_row + col, INT32)
    zv = ld_global_v4(z + row64 * z_row + col, INT32)

    o_vals = []
    z_vals = []
    w_vals = []
    for p in cutlass.range_constexpr(PAIRS):
        o0, o1 = f16x2_to_f32(ov[p], dtype=BF16)
        z0, z1 = f16x2_to_f32(zv[p], dtype=BF16)
        w0, w1 = f16x2_to_f32(wv[p], dtype=BF16)
        o_vals.extend((o0, o1))
        z_vals.extend((z0, z1))
        w_vals.extend((w0, w1))
    # byte contract: each square is ONE rounded product (explicit rounding mode: never contracted into the sum), and the
    # thread's eight squares add as the balanced tree in element order
    part = _square_sum(o_vals)
    # byte contract: the head's 16 lanes pair at the offsets 1, 2, 4, 8 -- the balanced 128-leaf tree.  Every thread of the
    # block's full warps reaches these four shuffles here, in straight-line code
    ss = lane_group_sum_ascending(part, HEAD_LANES)
    # byte contract: the decode step's own spelling of the mean, eps and the root (rsqrt.approx.f32)
    inv = cute.math.rsqrt(ss / FP32(HEAD_DIM) + FP32(cfg.EPS))

    # byte contract: y = ((o x inv) x w) x (z / (1 + exp(-z))), then THE bf16 rounding of record (nearest-even, two elements
    # per convert); the codes read that bf16 value
    words = []
    for p in cutlass.range_constexpr(PAIRS):
        y0 = ((o_vals[2 * p] * inv) * w_vals[2 * p]) * (z_vals[2 * p] / (FP32(1) + cute.math.exp(-z_vals[2 * p])))
        y1 = ((o_vals[2 * p + 1] * inv) * w_vals[2 * p + 1]) * (z_vals[2 * p + 1] / (FP32(1) + cute.math.exp(-z_vals[2 * p + 1])))
        words.append(fp32_to_fp16(y0, y1, dtype=BF16))
    if cutlass.const_expr(cfg.BF16_OUT):
        st_global_v4(out + row64 * INT64(cfg.WIDTH * ELEMENT_BYTES) + col, words, INT32)
    rounded = []
    for p in cutlass.range_constexpr(PAIRS):
        r0, r1 = f16x2_to_f32(words[p], dtype=BF16)
        rounded.extend((r0, r1))
    # byte contract: per element one fp32 multiply by inv_s and the saturating nearest-even convert; element j in byte j
    row_store8_e4m3(codes + row64 * INT64(cfg.WIDTH) + tid64 * INT64(VEC), rounded, inv_s, clamp=False)


frost_gated_norm_quant_prefill.set_name_prefix("cudnn")

#: the kernel's operand addresses and strides, in launch order (the host entry builds a launch's arguments by these names)
OPERANDS = ("o", "o_row", "z", "z_row", "weight", "scale", "codes", "out")


@cute.jit
def launch(
    cfg: cutlass.Constexpr,
    o: cutlass.Int64,
    o_row: cutlass.Int64,
    z: cutlass.Int64,
    z_row: cutlass.Int64,
    weight: cutlass.Int64,
    scale: cutlass.Int64,
    codes: cutlass.Int64,
    out: cutlass.Int64,
    rows: cutlass.Int32,
    stream: cuda.CUstream,
):
    """One launch: grid ``(rows, 1, 1)``, ``cfg.THREADS`` threads.  ``rows``, every address and the two row strides are runtime
    arguments; the config is the compile key."""
    frost_gated_norm_quant_prefill(cfg, o, o_row, z, z_row, weight, scale, codes, out).launch(grid=(rows, 1, 1), block=(cfg.THREADS, 1, 1), stream=stream)
