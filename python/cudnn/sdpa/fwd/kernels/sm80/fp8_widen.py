# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SM80 FP8 K/V widening in shared memory.

Input: one raw FP8 tile, ``rows`` x ``d`` bytes in unswizzled row-major order (one cp.async 16-byte copy per 16 values).
Output: the same tile as half values in the layout the half path's loads write (rows of ``d`` elements, 128-byte XOR
swizzle), so the ldmatrix / MMA loops read it unchanged. Every finite E4M3 / E5M2 value is exact in FP16 and BF16.
sm_80 has no FP8 conversion instruction, so the widening runs on the integer pipe (``_mixed_kv._alu_widen``).
"""

import hashlib
import math
from pathlib import Path

import cutlass
import cutlass.cute as cute
from cutlass.cute.arch.nvvm_wrappers import inline_ptx

from cudnn.frost.tile_dsl.swizzle import swizzle_xor_128b
from cudnn.sdpa.fwd.kernels._mixed_kv import _alu_widen

# The widening's PTX comes from _mixed_kv too, so both sources key the template.
FROST_SOURCE_DIGEST = hashlib.sha256(Path(__file__).read_bytes() + (Path(__file__).parent.parent / "_mixed_kv.py").read_bytes()).hexdigest()[:16]

# Groups of eight values per asm block: every load is issued before the first store, since the compiler does not move a
# shared load above a shared store to a dynamic address.
_GROUPS_PER_ASM = 4


def _widen_asm(groups: int, src_dtype, out_dtype) -> str:
    """``groups`` loads of eight FP8 values (8 bytes at ``$u``), then each group widened and stored as eight half values
    (16 bytes at ``$(groups + u)``)."""
    regs = ", ".join(f"x{i}" for i in range(2 * groups))
    body = " ".join(f"ld.shared.v2.b32 {{x{2 * u}, x{2 * u + 1}}}, [${u}];" for u in range(groups))
    for u in range(groups):
        for j in range(4):
            body += " " + _alu_widen(f"x{2 * u + j // 2}", f"y{j}", j % 2, src_dtype, out_dtype, sm80=True)
        body += f" st.shared.v4.b32 [${groups + u}], {{y0, y1, y2, y3}};"
    return "{ .reg .b32 " + regs + ", y0, y1, y2, y3, t, m; " + body + " }"


@cute.jit
def widen_tile(
    raw,
    half,
    rows: cutlass.Constexpr[int],
    d: cutlass.Constexpr[int],
    tidx,
    num_threads: cutlass.Constexpr[int],
    src_dtype: cutlass.Constexpr,
    out_dtype: cutlass.Constexpr,
):
    """Widen ``raw`` into ``half``. Called by every thread of the CTA after the raw tile's copies have landed and a CTA
    barrier; the caller owns the barrier between these stores and the half tile's readers."""
    groups_per_row = d // 8
    groups = rows * groups_per_row
    # A small tile with fewer groups than threads widens on a whole subset of the threads.
    active = math.gcd(groups, num_threads)
    per_thread = groups // active
    live = True if cutlass.const_expr(active == num_threads) else tidx < active
    if live:
        for first in cutlass.range_constexpr(0, per_thread, _GROUPS_PER_ASM):
            count = min(_GROUPS_PER_ASM, per_thread - first)
            srcs, dsts = [], []
            for u in cutlass.range_constexpr(count):
                group = cutlass.Int32((first + u) * active) + tidx
                row = group // cutlass.Int32(groups_per_row)
                col = (group % cutlass.Int32(groups_per_row)) * cutlass.Int32(8)
                srcs.append(raw.subview(row * cutlass.Int32(d) + col).data_ptr())
                dsts.append(half.subview(row * cutlass.Int32(d) + swizzle_xor_128b(row, col, elem_bytes=2)).data_ptr())
            inline_ptx(_widen_asm(count, src_dtype, out_dtype), read_only_args=srcs + dsts)
