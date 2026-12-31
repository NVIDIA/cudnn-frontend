# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Generate the saved X operand for dW1 on Blackwell forward compute warps."""

import cutlass
import cutlass.cute as cute
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import Int32, Int64, T, dsl_user_op

from ......communication.nvlink_domain.bf16_dispatch import e8m0_reciprocal_f32, pack_scaled_four
from ......helpers.mxfp8_col_requant import bits_f32, cvt_dn_fp8x2_portable, e8m0_raw_from_bf16, max_xorsign_abs_bf16x2
from ......helpers.ptx_helpers import tma_load_1d


@cute.jit
def issue_column_slice(slab, barrier, row_ptr, column, lane, hidden: cutlass.Constexpr, width: cutlass.Constexpr):
    with cute.arch.elect_one():
        cute.arch.mbarrier_arrive_and_expect_tx(barrier, Int32(32 * width * 2))
    cute.arch.sync_warp()
    local_row = row_ptr + Int64(lane) * Int64(hidden) + column
    tma_load_1d(slab + lane * Int32(width), local_row.toint(), barrier, Int32(2 * width))

@dsl_user_op
def _load_transposed_x4(address, *, loc=None, ip=None):
    regs = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32()] * 4), [Int32(address).ir_value(loc=loc, ip=ip)],
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,r", has_side_effects=True, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc, ip=ip,
    )
    return tuple(Int32(llvm.extractvalue(T.i32(), regs, [i], loc=loc, ip=ip)) for i in range(4))


@cute.jit
def save_column_tile(stage, data, scales, pool_row, column, valid_rows, first, sf_base, sf_atoms,
                     lane, width: cutlass.Constexpr, hidden: cutlass.Constexpr, fp8_type: cutlass.Constexpr,
                     exponent: cutlass.Constexpr, row_stride: cutlass.Constexpr = 0,
                     transpose_load: cutlass.Constexpr = False, packed_cvt: cutlass.Constexpr = False):
    """Convert one saved 32-row expert group to the K-major WGrad operand."""
    stride = cutlass.const_expr(row_stride or width)
    pairs = cute.make_tensor(cute.recast_ptr(stage, dtype=Int32), cute.make_layout((32 * stride // 2,)))
    for k in cutlass.range_constexpr(width // 64):
        pair_col = Int32(k * 32) + lane
        values = cute.make_rmem_tensor((32,), Int32)
        maximum = Int32(0)
        if cutlass.const_expr(transpose_load):
            # Four 8x8 matrices transpose two BF16 columns into each lane across four rows per issue.
            address = stage.toint() + (lane >> Int32(3)) * Int32(2 * width) + Int32(k * 128) + (lane & Int32(7)) * Int32(16)
            for group in cutlass.range_constexpr(8):
                words = _load_transposed_x4(address + Int32(group * 8 * width))
                for j in cutlass.range_constexpr(4):
                    values[group * 4 + j] = words[j]
                    maximum = max_xorsign_abs_bf16x2(maximum, words[j], propagate_nan=True)
        else:
            for row in cutlass.range_constexpr(32):
                value = Int32(0)
                if Int32(row) < valid_rows:
                    value = pairs[Int32(row * (stride // 2)) + pair_col]
                values[row] = value
                maximum = max_xorsign_abs_bf16x2(maximum, value, propagate_nan=True)
        lo = e8m0_raw_from_bf16(maximum & Int32(0x7fff), exponent)
        hi = e8m0_raw_from_bf16((maximum >> Int32(16)) & Int32(0x7fff), exponent)
        inv_lo, inv_hi = e8m0_reciprocal_f32(lo), e8m0_reciprocal_f32(hi)
        even = cute.make_rmem_tensor((8,), Int32)
        odd = cute.make_rmem_tensor((8,), Int32)
        for word in cutlass.range_constexpr(8):
            if cutlass.const_expr(packed_cvt):
                # ldmatrix puts two different output columns in each BF16 word.
                # Group four values of the same column before packed multiply/CVT.
                lows = [bits_f32(values[4 * word + j] << Int32(16)) for j in range(4)]
                highs = [bits_f32(values[4 * word + j] & Int32(-65536)) for j in range(4)]
                even[word] = pack_scaled_four(lows[0], lows[1], lows[2], lows[3], inv_lo, fp8_type)
                odd[word] = pack_scaled_four(highs[0], highs[1], highs[2], highs[3], inv_hi, fp8_type)
            else:
                a, b = Int32(0), Int32(0)
                for j in cutlass.range_constexpr(4):
                    q = cvt_dn_fp8x2_portable(values[4 * word + j], inv_lo, inv_hi, fp8_type)
                    a |= (q & Int32(255)) << Int32(8 * j)
                    b |= ((q >> Int32(8)) & Int32(255)) << Int32(8 * j)
                even[word], odd[word] = a, b
        distance = cutlass.const_expr(8 if transpose_load else 1)
        if cutlass.const_expr(transpose_load):
            col = column + Int32(k * 64) + ((lane & Int32(3)) << Int32(4)) + (lane >> Int32(2))
        else:
            col = column + pair_col * Int32(2)
        base = data.iterator.toint() + Int64(col) * Int64(data.shape[0]) + Int64(pool_row)
        atom = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), Int32, num_bits_per_copy=256)
        for i in cutlass.range_constexpr(2):
            address = cute.make_ptr(Int32, base + Int64(i * distance * data.shape[0]), cute.AddressSpace.gmem, assumed_align=32)
            if cutlass.const_expr(i == 0):
                cute.copy(atom, even, cute.make_tensor(address, cute.make_layout((8,))))
            else:
                cute.copy(atom, odd, cute.make_tensor(address, cute.make_layout((8,))))
            c = col + Int32(i * distance)
            sf_atom = Int64(sf_base // Int32(128)) * Int64(hidden // 128) + Int64(c // Int32(128)) * Int64(sf_atoms) + Int64(first // Int32(128))
            byte = sf_atom * Int64(512) + Int64((c % Int32(32)) * Int32(16) + ((c % Int32(128)) // Int32(32)) * Int32(4) + (first % Int32(128)) // Int32(32))
            scales[byte] = cutlass.Uint8(lo if cutlass.const_expr(i == 0) else hi)
