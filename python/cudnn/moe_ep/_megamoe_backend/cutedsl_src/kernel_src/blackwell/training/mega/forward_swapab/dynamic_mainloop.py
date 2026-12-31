# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
# Dynamic UMMA N for the fused fc1+fc2 swap-AB BF16 kernel.
#
# Same emission strategy as the block-scaled inference module (the UMMA instruction as
# literal PTX text via ``llvm.inline_asm`` so idesc.n_dim_ becomes a runtime SSA value
# = align16(valid_tokens_in_tile) >> 3), narrowed to the dense ``kind::f16`` shape:
# no scale-factor operands, and the descriptor carries a c_format field where the
# block-scaled layout has SF ids.
#
# Bit layout of the dense instruction descriptor:
#
#   bit [ 0, 2) : sparse_id2_     (0)
#   bit [ 2, 3) : sparse_flag_    (0 = dense)
#   bit [ 4, 6) : c_format_       (CFormat: F16=0, F32=1, S32=2)
#   bit [ 7,10) : a_format_       (F16F32Format: F16=0, BF16=1, TF32=2)
#   bit [10,13) : b_format_
#   bit [13,14) : a_negate_       (0)
#   bit [14,15) : b_negate_       (0)
#   bit [15,16) : a_major_        (0 = K-major)
#   bit [16,17) : b_major_        (0 = K-major)
#   bit [17,23) : n_dim_          (runtime, OR'd in: align16(valid) >> 3)
#   bit [24,29) : m_dim_          (M >> 4: 256 -> 16, 128 -> 8)
#   bit [30,32) : max_shift_      (0)

from typing import Optional

import cutlass.cute as cute
from cutlass.cutlass_dsl import dsl_user_op, Int32, Boolean
from cutlass._mlir import ir
from cutlass._mlir.dialects import builtin
from cutlass._mlir.dialects import llvm


# =============================================================================
# Alignment policy (single source of truth)
# =============================================================================


def _align16(x):
    """Round Int32 SSA ``x`` up to a multiple of 16 (mask off bottom 4 bits)."""
    return (Int32(x) + Int32(15)) & Int32(-16)


@dsl_user_op
def compute_non_leader_cta_load_shift(
    *,
    valid_tokens_in_tile,  # Int32 SSA
    mma_tiler_n: int,
    loc: Optional[ir.Location] = None,
    ip: Optional[ir.InsertionPoint] = None,
) -> Int32:
    """Token offset that non-leader CTA's TMA-B read must shift by under 2cta.

    Under dynamic UMMA + 2cta:
      - MMA splits N at align16(valid) / 2
      - TMA static partition splits at mma_tiler_n / 2

    The result ∈ (-mma_tiler_n/2, 0]; apply via
    ``cute.domain_offset((shift, 0, 0), real_b)`` on non-leader CTA only.
    """
    return (_align16(valid_tokens_in_tile) >> Int32(1)) - Int32(mma_tiler_n // 2)


# =============================================================================
# MLIR value plumbing
# =============================================================================


def _smem_desc_to_i64(smem_desc_value: ir.Value) -> ir.Value:
    """Bit-cast cute_nvgpu.smem_desc value -> i64."""
    i64_ty = ir.IntegerType.get_signless(64)
    return builtin.unrealized_conversion_cast([i64_ty], [smem_desc_value])


def _tmem_ptr_to_i32(tmem_ptr_value: ir.Value) -> ir.Value:
    """Bit-cast cute.ptr<tmem> -> i32."""
    i32_ty = ir.IntegerType.get_signless(32)
    return builtin.unrealized_conversion_cast([i32_ty], [tmem_ptr_value])


def _as_value(it) -> ir.Value:
    """Unwrap to underlying ir.Value (cute Pointer has .value)."""
    return it.value if hasattr(it, "value") else it


_BIT_C_FORMAT = 4  # width 2
_BIT_A_FORMAT = 7  # width 3
_BIT_B_FORMAT = 10  # width 3
_BIT_A_MAJOR = 15  # width 1
_BIT_B_MAJOR = 16  # width 1
_BIT_N_DIM = 17  # width 6
_BIT_M_DIM = 24  # width 5

_BF16_FORMAT = 1  # F16F32Format::BF16
_F32_C_FORMAT = 1  # CFormat::F32

# UMMA K is fixed by kind::f16 with 16-bit operands; there is no K field in the idesc.
_INSTRUCTION_K = 16


def build_static_idesc_base(
    *,
    umma_m: int,  # 128 or 256
    a_major: int = 0,  # 0 = K-major
    b_major: int = 0,
) -> int:
    """Pack the static-field portion of the idesc into a u32.

    The runtime field (n_dim_) is left at zero; the call site OR's it in. For
    UMMA_M=256 / BF16 / K-major / F32 accumulate the base is ``0x10000490``;
    for UMMA_M=128 it is ``0x08000490``.
    """
    assert umma_m in (128, 256), f"Unsupported UMMA_M={umma_m}"

    m_dim = umma_m >> 4

    desc = 0
    desc |= (_F32_C_FORMAT & 0x3) << _BIT_C_FORMAT
    desc |= (_BF16_FORMAT & 0x7) << _BIT_A_FORMAT
    desc |= (_BF16_FORMAT & 0x7) << _BIT_B_FORMAT
    desc |= (a_major & 0x1) << _BIT_A_MAJOR
    desc |= (b_major & 0x1) << _BIT_B_MAJOR
    desc |= (m_dim & 0x1F) << _BIT_M_DIM
    return desc & 0xFFFFFFFF


assert build_static_idesc_base(umma_m=256) == 0x10000490
assert build_static_idesc_base(umma_m=128) == 0x08000490


@dsl_user_op
def _tcgen05_mma_f16(
    *,
    cta_group: int,  # 1 or 2 (Python int, folds into the asm mnemonic)
    d_tmem_i32,  # ir.Value (i32) -- accumulator TMEM address
    a_desc_i64,  # ir.Value (i64) -- A operand smem descriptor
    b_desc_i64,  # ir.Value (i64) -- B operand smem descriptor
    idesc_i32,  # ir.Value (i32) -- instruction descriptor
    enable_input_d_i32,  # ir.Value (i32) -- 0/1, D = A@B (+ C if nonzero)
    loc: Optional[ir.Location] = None,
    ip: Optional[ir.InsertionPoint] = None,
) -> None:
    """Emit ``tcgen05.mma.cta_group::{1,2}.kind::f16``."""
    assert cta_group in (1, 2), f"cta_group must be 1 or 2, got {cta_group}"
    llvm.inline_asm(
        None,
        [d_tmem_i32, a_desc_i64, b_desc_i64, idesc_i32, enable_input_d_i32],
        "{\n\t"
        ".reg .pred p;\n\t"
        "setp.ne.b32 p, $4, 0;\n\t"
        f"tcgen05.mma.cta_group::{cta_group}.kind::f16 "
        "[$0], $1, $2, $3, p;\n\t"
        "}\n",
        "r,l,l,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def issue_dynamic_dense_mma_tile(
    *,
    # Logical shape: (V, MMA_M, MMA_N). TMEM tensor for one accumulator stage.
    acc_tensor: cute.Tensor,
    # A/B fragment tensors at current AB pipeline stage (smem_desc iterators),
    # logical shape (V, MMA_M|N, MMA_K).
    a_frag_tile: cute.Tensor,
    b_frag_tile: cute.Tensor,
    # Outer K-tile index (Int32 SSA).  Drives accumulate flag.
    k_tile_idx: Int32,
    # Logical valid token count for this tile (Int32 SSA).  Rounded up to 16
    # before encoding into idesc.n_dim_.
    valid_tokens_in_tile: Int32,
    # ``cta_group`` (1 vs 2) is inferred from M: 256 -> 2cta, 128 -> 1cta
    # (kernel constraint per_cta_m == 128).
    mma_tiler_mnk: tuple = (256, 256, 64),
    loc: Optional[ir.Location] = None,
    ip: Optional[ir.InsertionPoint] = None,
) -> None:
    """Issue (mma_tiler_k / 16) dense BF16 MMAs for one K-tile.

    ``idesc.n_dim_ = align16(valid_tokens_in_tile) >> 3``.

    For 2cta MMA, HW's ``cta_group::2`` semantics encode ``n_dim_ * 8`` as the
    cluster-total N (CTA0 + CTA1 combined).  Each CTA writes half in its own
    TMEM.  The caller aligns the per-CTA TMA load offset with HW's split via
    a ``cute.domain_offset`` on non-leader CTA's GMEM tensor, so we just
    encode the cluster-total directly here.

    Pipeline / mbarrier / TMEM alloc / arrive are owned by the caller.
    """
    static_idesc_base = build_static_idesc_base(umma_m=mma_tiler_mnk[0])

    # Runtime n_dim_ field; no per-instruction SF ids, so the descriptor is
    # invariant across the inner-K instructions.
    n_dim_value = _align16(valid_tokens_in_tile) >> Int32(3)
    idesc = Int32(static_idesc_base) | (Int32(n_dim_value) << Int32(_BIT_N_DIM))

    num_k_inner = mma_tiler_mnk[2] // _INSTRUCTION_K

    # 256 -> 2cta, 128 -> 1cta (kernel constraint per_cta_m == 128).
    cta_group = 2 if mma_tiler_mnk[0] == 256 else 1

    # m / n inner indices both 0 for v1 (m_count = n_count = 1).
    m_inner = 0
    n_inner = 0

    for k_inner in range(num_k_inner):  # Python int -> compile-time unroll
        a_atom = a_frag_tile[(None, m_inner, k_inner)]
        b_atom = b_frag_tile[(None, n_inner, k_inner)]
        acc_atom = acc_tensor[(None, m_inner, n_inner)]

        operand_a = _smem_desc_to_i64(_as_value(a_atom.iterator))
        operand_b = _smem_desc_to_i64(_as_value(b_atom.iterator))
        operand_acc_i32 = _tmem_ptr_to_i32(_as_value(acc_atom.iterator))

        # Accumulate flag: True except for the very first iter
        # (k_tile_idx == 0 AND k_inner == 0).
        if k_inner == 0:
            accum_flag = k_tile_idx != 0
        else:
            accum_flag = True

        with cute.arch.elect_one():
            _tcgen05_mma_f16(
                cta_group=cta_group,
                d_tmem_i32=operand_acc_i32,
                a_desc_i64=operand_a,
                b_desc_i64=operand_b,
                idesc_i32=idesc.ir_value(),
                enable_input_d_i32=Int32(Boolean(accum_flag)).ir_value(),
            )


__all__ = ["build_static_idesc_base", "compute_non_leader_cta_load_shift", "issue_dynamic_dense_mma_tile"]
