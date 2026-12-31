# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Warp-specialized, persistent, TMA column quantization of MXFP8 or BF16 tokens.

Data uses the padded row-major dispatch pool. Destination SF is concatenated
per expert in ``[hidden_atom][token_atom]`` order.

The tile body ``Mxfp8ColRequant._sp_tile_body`` leaves its results in a staging,
shared memory that a bulk store reads afterwards: the kernel's own staging, or,
in place, the tile and the scale atom the input was read from.
``Mxfp8ColRequant.fused_col_quant_block`` runs the body in place on one tile
held in shared memory; its caller is ``FusedColQuant``, the fused routed
col-quant in the FC2 epilogue of the Rubin training forward.
"""

from typing import Literal

import cuda.bindings.driver as cuda

import cutlass
import cutlass.cute as cute
import cutlass.cute.nvgpu.cpasync as cpasync
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
from cutlass.cutlass_dsl import (
    Float32,
    Int32,
    Int64,
    T,
    Uint8,
    dsl_user_op,
)
from cutlass._mlir.dialects import arith, llvm
from cutlass.cute.typing import AddressSpace

from .ptx_helpers import nanosleep
from .constants import Fp8E4M3FNMax, Fp8E5M2Max
from .dsl_helpers import ReadyFlag, wait_ready

# Fixed by the MXFP8 spec and the dispatch pool's 32x4x4 SF atom layout.
Mxfp8BlockSize = 32
SfPaddingBlock = 128


def _align_up(value: int, align: int) -> int:
    return ((value + align - 1) // align) * align


def _lcm(a: int, b: int) -> int:
    from math import gcd

    return a * b // gcd(a, b)


def _smem_capacity() -> int:
    """Max dynamic SMEM per CTA, from CUTLASS's per-arch table."""
    try:
        from cutlass.utils import get_smem_capacity_in_bytes

        return int(get_smem_capacity_in_bytes())
    except Exception:
        return 227 * 1024


# ptxas 13.2 accepts ``scaled::n1`` only on sm_107a -- not sm_107, sm_107f, nor
# the later sm_110a / sm_120a -- so this is an exact set, not a floor.
_SCALED_CVT_ARCHS = frozenset({(10, 7)})


def _target_arch_tuple() -> "tuple[int, int, str]":
    """``(major, minor, suffix)`` of the active cuTeDSL compilation target."""
    from cutlass.cutlass_dsl import CuTeDSL

    arch = CuTeDSL._get_dsl().get_arch_enum()
    return int(arch.major), int(arch.minor), (getattr(arch, "suffix", "") or "")


def _scaled_cvt_available() -> bool:
    """Can this target assemble ``cvt...scaled::n1::ue8m0.e4m3x2.bf16x2``?"""
    major, minor, suffix = _target_arch_tuple()
    if (major, minor) not in _SCALED_CVT_ARCHS:
        return False
    if suffix != "a":
        raise ValueError(
            f"MXFP8 column requant targets sm_{major}{minor}{suffix}, but its "
            f"block-scaled requant instruction "
            f"'cvt.rn.satfinite.scaled::n1::ue8m0.e4m3x2.bf16x2' is accepted by "
            f"ptxas only for the 'a' architecture variant; sm_{major}{minor} and "
            f"sm_{major}{minor}f both fail with \"Arguments mismatch for "
            f"instruction 'cvt'\".  Compile for sm_{major}{minor}a, or pass "
            f"scaled_cvt=False to select the portable requant path."
        )
    return True


_SM_COUNT_CACHE: "list[int | None]" = [None]


def _resolve_sm_count(default: int) -> int:
    """SM count of the current device."""
    if _SM_COUNT_CACHE[0] is None:
        n = 0
        try:
            import ctypes

            lib = ctypes.CDLL("libcuda.so.1")
            lib.cuInit(0)
            dev = ctypes.c_int()
            if lib.cuDeviceGet(ctypes.byref(dev), 0) == 0:
                val = ctypes.c_int()
                # CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT
                if lib.cuDeviceGetAttribute(ctypes.byref(val), 16, dev) == 0:
                    n = int(val.value)
        except Exception:
            n = 0
        _SM_COUNT_CACHE[0] = n
    return _SM_COUNT_CACHE[0] or default


def _address_value(pointer_or_address, *, loc=None, ip=None):
    if isinstance(pointer_or_address, Int64):
        return pointer_or_address.ir_value()
    return pointer_or_address.toint(loc=loc, ip=ip).ir_value()


@dsl_user_op
def tma_load_1d(
    destination_smem, source_gmem, mbarrier_smem, num_bytes, *, loc=None, ip=None,
) -> None:
    """Issue a 1D GMEM-to-SMEM bulk copy."""
    llvm.inline_asm(
        None,
        [
            destination_smem.toint(loc=loc, ip=ip).ir_value(),
            _address_value(source_gmem, loc=loc, ip=ip),
            num_bytes.ir_value(),
            mbarrier_smem.toint(loc=loc, ip=ip).ir_value(),
        ],
        "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [$0], [$1], $2, [$3];",
        "r,l,r,r",
        has_side_effects=True,
        asm_dialect=0,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def cp_async_bulk_s2g(destination_gmem, source_smem, num_bytes, *, loc=None, ip=None) -> None:
    """Issue a 1D SMEM-to-GMEM bulk copy; the caller commits the group."""
    llvm.inline_asm(
        None,
        [
            _address_value(destination_gmem, loc=loc, ip=ip),
            source_smem.toint(loc=loc, ip=ip).ir_value(),
            num_bytes.ir_value(),
        ],
        "cp.async.bulk.global.shared::cta.bulk_group [$0], [$1], $2;",
        "l,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


def _fp8x2_mnemonic(fp8_type) -> str:
    if fp8_type is cutlass.Float8E4M3FN:
        return "e4m3x2"
    if fp8_type is cutlass.Float8E5M2:
        return "e5m2x2"
    raise TypeError(f"unsupported FP8 type {fp8_type}")


@dsl_user_op
def cvt_scaled_up_bf16x2(pair_b32, scale_b32, half: int, fp8_type, *, loc=None, ip=None) -> Int32:
    """Two FP8 values + their E8M0 scale -> BF16x2, in one SASS instruction."""
    mn = _fp8x2_mnemonic(fp8_type)
    asm = (
        "{\n"
        " .reg .b16 a0,a1,s0,s1;\n"
        " mov.b32 {a0,a1}, $1;\n"
        " mov.b32 {s0,s1}, $2;\n"
        f" cvt.rn.scaled::n2::ue8m0.bf16x2.{mn} $0, a{half}, s0;\n"
        "}"
    )
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [Int32(pair_b32).ir_value(loc=loc, ip=ip), Int32(scale_b32).ir_value(loc=loc, ip=ip)],
            asm,
            "=r,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def cvt_scaled_dn_fp8x2(v_bf16x2, raw_b32, fp8_type, *, loc=None, ip=None) -> Int32:
    """BF16x2 + one E8M0 scale -> two FP8 bytes, in one SASS instruction."""
    mn = _fp8x2_mnemonic(fp8_type)
    asm = (
        "{\n"
        " .reg .b16 q, s16, junk;\n"
        " .reg .b8  sb;\n"
        " mov.b32 {s16, junk}, $2;\n"
        " cvt.u8.u16 sb, s16;\n"
        f" cvt.rn.satfinite.scaled::n1::ue8m0.{mn}.bf16x2 q, $1, sb;\n"
        " cvt.u32.u16 $0, q;\n"
        "}"
    )
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [Int32(v_bf16x2).ir_value(loc=loc, ip=ip), Int32(raw_b32).ir_value(loc=loc, ip=ip)],
            asm,
            "=r,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def cvt_dn_fp8x2_portable(v_bf16x2, inv_lo, inv_hi, fp8_type, *, loc=None, ip=None) -> Int32:
    """Two hidden columns of one token, as BF16x2, plus those two columns'
    exact FP32 reciprocal scales -> two FP8 bytes in bits [15:0] (byte 0 from
    the low BF16 half, byte 1 from the high half).

    Same rounding as ``cvt_scaled_dn_fp8x2``, not an approximation of it: BF16
    -> FP32 is an exact left shift, the reciprocal is an exact power of two, and
    ``cvt.rn.satfinite`` is the RNE-and-saturate the hardware instruction
    applies.  Taking a scale per half is what lets the caller skip the transpose
    that the one-scale-per-pair hardware instruction forces.
    """
    mn = _fp8x2_mnemonic(fp8_type)
    asm = (
        "{\n"
        " .reg .b32 a, b;\n"
        " .reg .b16 q;\n"
        " shl.b32 a, $1, 16;\n"
        " and.b32 b, $1, 0xffff0000;\n"
        " mul.f32 a, a, $2;\n"
        " mul.f32 b, b, $3;\n"
        # ``cvt d, a, b`` yields d[15:8] = cvt(a) and d[7:0] = cvt(b), so the
        # HIGH column has to be the first source for byte 0 to be the low one.
        f" cvt.rn.satfinite.{mn}.f32 q, b, a;\n"
        " cvt.u32.u16 $0, q;\n"
        "}"
    )
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [
                Int32(v_bf16x2).ir_value(loc=loc, ip=ip),
                Float32(inv_lo).ir_value(loc=loc, ip=ip),
                Float32(inv_hi).ir_value(loc=loc, ip=ip),
            ],
            asm,
            "=r,r,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def warp_max_u32(value, *, loc=None, ip=None) -> Int32:
    """Return the largest unsigned magnitude across one converged warp."""
    return Int32(llvm.inline_asm(
        T.i32(), [Int32(value).ir_value(loc=loc, ip=ip)],
        "redux.sync.max.u32 $0, $1, 0xffffffff;", "=r,r",
        has_side_effects=False, is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc, ip=ip,
    ))


@dsl_user_op
def max_xorsign_abs_bf16x2(a, b, *, propagate_nan=False, loc=None, ip=None) -> Int32:
    """Packed magnitude max, optionally propagating NaNs to the E8M0 encoder."""
    op = "max.NaN" if propagate_nan else "max"
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [Int32(a).ir_value(loc=loc, ip=ip), Int32(b).ir_value(loc=loc, ip=ip)],
            f"{op}.xorsign.abs.bf16x2 $0, $1, $2;",
            "=r,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def e8m0_raw_from_bf16(bf16_bits, limit_exponent: int, *, loc=None, ip=None) -> Int32:
    """E8M0 raw byte for a non-negative BF16 magnitude."""
    bits = Int32(bf16_bits) << Int32(16)
    biased = (bits + Int32(0x1FFFFF - (limit_exponent << 23))) >> Int32(23)
    return Int32(
        arith.select(
            (bits >= Int32(0x7F800000)).ir_value(loc=loc, ip=ip),
            Int32(254).ir_value(loc=loc, ip=ip),
            cutlass.max(Int32(0), biased).ir_value(loc=loc, ip=ip),
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def bits_f32(x: Int32, *, loc=None, ip=None) -> Float32:
    return Float32(llvm.bitcast(T.f32(), Int32(x).ir_value(loc=loc, ip=ip), loc=loc, ip=ip))


def fp8_limit_exponent(limit: float) -> int:
    """Exponent ``k`` of an FP8 limit written as ``1.75 * 2**k``."""
    scaled = limit / 1.75
    exponent = int(scaled).bit_length() - 1
    if float(1 << exponent) != scaled:
        raise ValueError(
            f"FP8 limit {limit} is not of the form 1.75 * 2**k, which the integer E8M0 encoding assumes."
        )
    return exponent


class Mxfp8ColRequant:
    """Warp-specialized persistent TMA launcher for token-axis MXFP8 requant."""

    # --- fixed MXFP8 / SF-atom geometry (do not retune) ---------------------
    TokensPerBlock: int = Mxfp8BlockSize  # 32: one E8M0 scale covers 32 values
    SfAtomBytes: int = 512
    SfAtomNonK: int = 128
    SfAtomKBanks: int = 4
    # Byte alignment of a K-major tile written by _store_kmajor_token_16: its swizzle repeats every 8
    # lines of 128 bytes.
    KMajorTileAlignment: int = 1024

    TokenPaddingBlocks: tuple = (128, 256)

    # --- this kernel's tile ------------------------------------------------
    TILE_TOK: int = 128  # == SfAtomNonK, so a tile is one whole SF atom row
    NSTAGE: int = 2  # 2 is what leaves shared memory for 2 CTAs per SM
    KMajorStages: int = 1  # Scaled-conversion K-major path (Rubin).
    KMajorStagesPortable: int = 2  # Overlap TMA with portable requant/store on Blackwell.

    # Tile width and per-lane access width, per requant path.  Both are tuned:
    # the two paths have different shared-memory budgets and different
    # instruction mixes, and the pairs below are the measured optima.
    TileHidScaled: int = 512
    ColsPerLaneScaled: int = 8
    TileHidPortable: int = 256
    ColsPerLanePortable: int = 4

    # Sub-tile width of the consumer, in hidden columns.  See _sp_tile_body.
    # Must divide ColsPerLane and divide 32.
    # fused_col_quant_block requantises in place with one sub-tile per lane: sp_lw must stay SfAtomNonK // 32.
    SP_LW: int = 4

    # Declared upper bound on the block size.  ptxas budgets
    # 512//ceil(T/128) registers from it, so 576 yields 96 registers per
    # thread, which is what two resident CTAs need.
    MaxNTidTarget: int = 576

    # Padding between consecutive SF atoms in shared memory, in bytes; it is
    # what keeps the consumer's strided scale accesses off one bank.
    SfInPad: int = 16
    SfOutPad: int = 16

    # Grid depth, in resident waves.  The curve is broad and flat above this.
    GridWaves: int = 24
    KMajorGridWaves: int = 13

    ProducerWarps: int = 1
    # ConsumerWarps is derived:
    #     (TILE_TOK / TokensPerBlock) * (TILE_HID / (32 * ColsPerLane))

    SmCount: int = 148  # only a fallback; _resolve_sm_count queries the driver
    # Upper bound on the grid: below this many tiles per CTA the
    # O(num_experts) prologue dominates.  Stated per 256 experts.
    MinTilesPerCta: int = 4
    MinTilesRefExperts: int = 256

    ConsumerBarrierId: int = 1
    FusedConsumerBarrierId: int = 5

    @classmethod
    def _require_token_padding_block(cls, block) -> int:
        """Refuse any token padding block this kernel is not built for."""
        if isinstance(block, bool) or not isinstance(block, int):
            raise ValueError(
                f"token_padding_block must be an int, got {block!r} "
                f"({type(block).__name__})."
            )
        if block not in cls.TokenPaddingBlocks:
            raise ValueError(
                f"token_padding_block must be one of "
                f"{tuple(cls.TokenPaddingBlocks)}, got {block}.  The work tile is "
                f"TILE_TOK = SfAtomNonK = {cls.SfAtomNonK} tokens, i.e. one "
                f"{cls.SfAtomBytes} B SF atom of {cls.SfAtomNonK}x{cls.SfAtomNonK} "
                f"(token x hidden), so an expert's padded extent has to be a whole "
                f"number of {cls.SfAtomNonK}-token tiles for a tile to belong to "
                f"exactly one expert; {cls.TokenPaddingBlocks} are the only blocks "
                f"the dispatch pool emits and the only ones validated."
            )
        return int(block)

    # Launch as a programmatic dependent (PDL) of the previous kernel on the stream. With pdl:
    #   pdl_wait_start  griddepcontrol.wait at entry (the previous kernel completed + flushed);
    #   pdl_trigger     griddepcontrol.launch_dependents right after entry (lets the next kernel
    #                   co-run; it must not read this kernel's output);
    #   pdl_wait_end    griddepcontrol.wait before exit, so this kernel completing still implies the
    #                   previous one completed (keeps stream completion order across a PDL chain).
    pdl: bool = False
    pdl_wait_start: bool = True
    pdl_trigger: bool = False
    pdl_wait_end: bool = False

    def __init__(
        self,
        hidden: int,
        num_experts: int,
        max_total_tokens: int,
        quant_type: Literal["mxfp8_e4m3", "mxfp8_e5m2"],
        num_persistent_ctas: int = -1,
        token_padding_block: int = SfPaddingBlock,
        sf_padding_block: int = SfPaddingBlock,
        *,
        scaled_cvt: "bool | None" = None,
        dst_k_major: bool = False,
        source_bf16: bool = False,
        bf16_tile_width: int = 0,
        bf16_stages: int = 0,
    ) -> None:
        """``scaled_cvt`` selects the requant path: ``None`` asks the
        compilation target, ``True`` and ``False`` force the block-scaled and
        the portable path so that either can be exercised on one machine.
        Everything else is derived from the problem."""
        self.hidden = int(hidden)
        self.num_experts = int(num_experts)
        self.max_total_tokens = int(max_total_tokens)
        self.quant_type = quant_type
        self.token_padding_block = int(token_padding_block)
        self.sf_padding_block = int(sf_padding_block)
        self.dst_k_major = bool(dst_k_major)
        self.source_bf16 = bool(source_bf16)
        if self.source_bf16 and not self.dst_k_major:
            raise ValueError("Direct BF16 column quantization requires K-major output")
        self.source_element_bytes = 2 if self.source_bf16 else 1

        self._require_token_padding_block(self.token_padding_block)
        if self.sf_padding_block <= 0 or self.sf_padding_block % self.SfAtomNonK:
            raise ValueError(
                f"sf_padding_block must be a positive multiple of {self.SfAtomNonK} "
                f"for the 32x4x4 atom layout, got {self.sf_padding_block}."
            )

        if scaled_cvt is None:
            self.scaled_cvt = _scaled_cvt_available()
        elif scaled_cvt:
            if not _scaled_cvt_available():
                _major, _minor, _suffix = _target_arch_tuple()
                raise ValueError(
                    f"scaled_cvt=True forces the block-scaled cvt consumer, but "
                    f"the target is sm_{_major}{_minor}{_suffix} and "
                    f"'cvt.rn.satfinite.scaled::n1::ue8m0.e4m3x2.bf16x2' is not "
                    f"available there.  Pass scaled_cvt=None to let the target "
                    f"choose."
                )
            self.scaled_cvt = True
        else:
            self.scaled_cvt = False

        if self.hidden <= 0:
            raise ValueError(f"hidden must be positive, got {self.hidden}.")

        # The tile has to be a multiple of lcm(SF atom, 32*C) and divide hidden,
        # so a shape the tuned pair cannot tile falls back to a narrower access.
        if self.scaled_cvt:
            _cols_choices = (self.ColsPerLaneScaled, self.ColsPerLanePortable)
            _preferred_tile_hid = self.TileHidScaled
            # With the extra K-major staging tile, limiting the tile width to 256 columns
            # keeps two CTAs resident on Rubin even though it doubles the hidden groups.
            if self.dst_k_major:
                _preferred_tile_hid = min(
                    _preferred_tile_hid, self.TileHidPortable
                )
        else:
            _cols_choices = (self.ColsPerLanePortable,)
            _preferred_tile_hid = self.TileHidPortable
        if bf16_tile_width or bf16_stages:
            if not self.source_bf16 or self.scaled_cvt or not self.dst_k_major:
                raise ValueError("BF16 column tile overrides require direct BF16 to K-major quantization.")
            if bf16_tile_width not in (0, 128, 256) or bf16_stages not in (0, 1, 2, 3):
                raise ValueError("Unsupported BF16 column tile width or stage count.")
            _preferred_tile_hid = bf16_tile_width or _preferred_tile_hid
        _picked = None
        for _c in _cols_choices:
            _grain = _lcm(self.SfAtomNonK, 32 * _c)
            _choices = [
                t
                for t in range(_grain, _preferred_tile_hid + 1, _grain)
                if self.hidden % t == 0
            ]
            if _choices:
                _picked = (_c, _choices)
                break
        if _picked is None:
            raise ValueError(
                f"hidden={self.hidden} is not supported: it must be a multiple "
                f"of {_lcm(self.SfAtomNonK, 32 * _cols_choices[-1])}."
            )
        self.ColsPerLane, self._tile_hid_choices = _picked
        self.TILE_HID = self._tile_hid_choices[-1]

        # Narrow shapes can end up with fewer columns per lane than the sub-tile
        # width, so clamp instead of refusing; the split is then trivial.
        self.sp_lw = min(self.SP_LW, self.ColsPerLane)
        if self.num_experts <= 0:
            raise ValueError(f"num_experts must be positive, got {self.num_experts}.")
        if self.max_total_tokens <= 0:
            raise ValueError(f"max_total_tokens must be positive, got {self.max_total_tokens}.")

        if quant_type == "mxfp8_e4m3":
            self.quant_dtype = cutlass.Float8E4M3FN
            self._data_limit_exponent = fp8_limit_exponent(float(Fp8E4M3FNMax))
        elif quant_type == "mxfp8_e5m2":
            self.quant_dtype = cutlass.Float8E5M2
            self._data_limit_exponent = fp8_limit_exponent(float(Fp8E5M2Max))
        else:
            raise ValueError(f"Unsupported quant_type: {quant_type!r}")
        self.source_dtype = cutlass.BFloat16 if self.source_bf16 else self.quant_dtype
        self.sf_dtype = cutlass.Float8E8M0FNU

        self.sf_in_pad = self.SfInPad
        self.sf_out_pad = self.SfOutPad
        self.smem_capacity = _smem_capacity()
        self.NumOutStages = 1
        self.NumStages = self.KMajorStages if self.dst_k_major else self.NSTAGE
        if self.dst_k_major and not self.scaled_cvt:
            self.NumStages = bf16_stages or self.KMajorStagesPortable
        while (
            self._smem_bytes_for(self.TILE_HID, self.NumStages) > self.smem_capacity
            and len(self._tile_hid_choices) > 1
        ):
            self._tile_hid_choices.pop()
            self.TILE_HID = self._tile_hid_choices[-1]

        self.TmaBoxHidU32 = self.TILE_HID * self.source_element_bytes // 4

        self._hidden_atoms = self.hidden // self.SfAtomNonK
        self.HidAtomsPerTile = self.TILE_HID // self.SfAtomNonK
        self.HidSegs = self.TILE_HID // (32 * self.ColsPerLane)
        self.TokBlocks = self.TILE_TOK // self.TokensPerBlock  # 4
        self.ConsumerWarps = self.HidSegs * self.TokBlocks
        self.SfInStride = self.SfAtomBytes + self.sf_in_pad
        self.SfTileBytes = 0 if self.source_bf16 else self.HidAtomsPerTile * self.SfInStride
        self.SfTileXferBytes = 0 if self.source_bf16 else self.HidAtomsPerTile * self.SfAtomBytes

        if (self.ProducerWarps + self.ConsumerWarps) * 32 > 1024:
            raise ValueError(
                f"hidden={self.hidden} needs "
                f"{(self.ProducerWarps + self.ConsumerWarps) * 32} threads per "
                f"CTA, over the 1024-thread hardware limit."
            )
        self.WarpsPerCta = self.ProducerWarps + self.ConsumerWarps
        self.ThreadsPerCta = self.WarpsPerCta * 32
        # ``.maxntid`` is an upper bound, so it can never be below the launch.
        self.MaxNTid = max(self.MaxNTidTarget, self.ThreadsPerCta)

        # --- SMEM ------------------------------------------------------------
        self.smem_data_bytes = self.NumStages * self.TILE_TOK * self.TILE_HID * self.source_element_bytes
        # K-major output staging is separate from the input pipeline.
        self.smem_data_out_bytes = (
            self.TILE_TOK * self.TILE_HID if self.dst_k_major else 0
        )
        self.smem_sf_in_bytes = self.NumStages * self.SfTileBytes
        self.SfOutStride = self.SfAtomBytes + self.sf_out_pad
        self.smem_sf_out_bytes = self.HidAtomsPerTile * self.SfOutStride
        self.smem_table_bytes = 3 * (self.num_experts + 1) * 4
        self.smem_bytes = (
            self.smem_data_bytes
            + self.smem_data_out_bytes
            + self.smem_sf_in_bytes
            + self.smem_sf_out_bytes
            + self.smem_table_bytes
            + 2 * self.NumStages * 8
            + (1024 if self.dst_k_major else 256)
        )
        if self.smem_bytes > self.smem_capacity:
            raise ValueError(
                f"hidden={self.hidden} needs {self.smem_bytes} B of shared "
                f"memory per CTA, over this target's "
                f"{self.smem_capacity} B limit."
            )

        self.hidden_groups = self.hidden // self.TILE_HID

        # --- grid ------------------------------------------------------------
        # The grid quantum is RES = (resident CTAs) = CtasPerSm * SM_count: a
        # grid that is not a multiple of RES leaves a fractional resident wave,
        # which is a large loss.  Across multiples of RES the curve is broad and
        # flat, so one tuned wave count serves every production size.
        self.SmCount = _resolve_sm_count(type(self).SmCount)
        # Both gates: SMEM, and the 8-warps-per-scheduler cap (warps go to the
        # 4 schedulers round robin, so one CTA occupies ceil(warps/4) slots).
        _warp_gate = 8 // -(-self.WarpsPerCta // 4)
        self.CtasPerSm = max(1, min(2, self.smem_capacity // self.smem_bytes, _warp_gate))
        self.ResidentCtas = self.CtasPerSm * self.SmCount
        # Every CTA pays an O(num_experts) prefix-table prologue, so the grid has
        # an upper bound, and that bound rises in proportion to the expert count:
        # with too few tiles per CTA the prologue dominates the tile work.
        _min_tiles = self.MinTilesPerCta * max(
            1, -(-self.num_experts // self.MinTilesRefExperts)
        )
        # The wave count is tuned for 2 resident CTAs.  A shape that gets only
        # one keeps a single-wave grid rather than extrapolating that tuning
        # point outside the regime it was taken in.
        if self.CtasPerSm >= 2:
            _want = (
                self.KMajorGridWaves if self.dst_k_major else self.GridWaves
            )
        else:
            _want = 1
        _max_tiles = -(-self.max_total_tokens // self.TILE_TOK) * self.hidden_groups
        _waves = max(1, min(_want, _max_tiles // (_min_tiles * self.ResidentCtas)))
        if num_persistent_ctas > 0:
            self.num_persistent_ctas = int(num_persistent_ctas)
        else:
            self.num_persistent_ctas = _waves * self.ResidentCtas
        self.grid = self.num_persistent_ctas

        # Reported by the runner's PASS line; this kernel has a fixed split.
        self.HiddenPerCta = self.TILE_HID
        self.hidden_tiles_per_work = 1

        # Binary-search ladder over the valid-token prefix table: the powers of
        # two below num_experts, largest first.
        steps = []
        span = 1
        while span < self.num_experts:
            span <<= 1
        span >>= 1
        while span >= 1:
            steps.append(span)
            span >>= 1
        self._search_steps = tuple(steps)
        self._search_needs_guard = (self.num_experts & (self.num_experts - 1)) != 0
        self._experts_per_lane = (self.num_experts + 31) // 32

    # ------------------------------------------------------ fused tail config
    def _compute_fused_smem_layout(
        self, num_pipes: int, tile_hid: int, s_in: int, s_out: int
    ) -> dict:
        """Partition a host SMEM arena into prefix tables and per-pipe double-buffered staging."""
        hid_atoms = tile_hid // self.SfAtomNonK
        sf_in_tile = hid_atoms * self.SfInStride
        sf_out_tile = hid_atoms * self.SfOutStride
        table_len = self.num_experts + 1
        tbl_stride = _align_up(table_len * 4, 16)

        off_tbl_vend = tbl_stride
        off_prev_rows = off_tbl_vend + tbl_stride
        off_pipes = _align_up(off_prev_rows + 16, 1024)

        tile_bytes = self.TILE_TOK * tile_hid
        size_data_in = _align_up(s_in * tile_bytes, 1024)
        pipe_off_data_out = size_data_in
        size_data_out = _align_up(s_out * tile_bytes, 128)
        pipe_off_sf_in = pipe_off_data_out + size_data_out
        size_sf_in = _align_up(s_in * sf_in_tile, 128)
        pipe_off_sf_out = pipe_off_sf_in + size_sf_in
        size_sf_out = _align_up(s_out * sf_out_tile, 128)
        pipe_off_stage_work = pipe_off_sf_out + size_sf_out
        pipe_off_mbar_full = pipe_off_stage_work + _align_up(s_in * 8, 16)
        pipe_off_mbar_empty = pipe_off_mbar_full + _align_up(s_in * 8, 16)
        pipe_stride = _align_up(pipe_off_mbar_empty + _align_up(s_in * 8, 16), 1024)
        total_bytes = off_pipes + num_pipes * pipe_stride
        return dict(
            off_tbl_vend=off_tbl_vend,
            off_prev_rows=off_prev_rows,
            off_pipes=off_pipes,
            pipe_stride=pipe_stride,
            off_data_out=pipe_off_data_out,
            off_sf_in=pipe_off_sf_in,
            off_sf_out=pipe_off_sf_out,
            off_stage_work=pipe_off_stage_work,
            off_mbar_full=pipe_off_mbar_full,
            off_mbar_empty=pipe_off_mbar_empty,
            total_bytes=total_bytes,
        )

    def configure_fused_tail(
        self,
        available_smem_bytes: int,
        *,
        threads_per_cta: int,
        total_ctas: int,
        producer_warp_id: int = 8,
        consumer_reg_cnt: int = 200,
        clear_retired_tail: bool = True,
    ) -> None:
        """Configure this instance for post-epilogue multi-pipe execution inside a shared SMEM arena."""
        if not self.dst_k_major:
            raise ValueError("Fused post-epilogue col_quant requires dst_k_major=True.")
        if self.source_bf16:
            raise ValueError("Fused post-epilogue col_quant does not support source_bf16=True.")
        if self.token_padding_block != self.sf_padding_block:
            raise ValueError(
                f"Fused post-epilogue col_quant requires token_padding_block == sf_padding_block, "
                f"got token_padding_block={self.token_padding_block} and sf_padding_block={self.sf_padding_block}."
            )
        cta_warps = int(threads_per_cta) // 32
        producer_warp_id = int(producer_warp_id)
        cons_per_pipe = self.TILE_TOK // self.TokensPerBlock
        max_pipes = min(2, producer_warp_id // cons_per_pipe, cta_warps - producer_warp_id)
        if max_pipes < 1:
            raise ValueError(
                f"Fused col_quant requires at least {cons_per_pipe} consumer warps before "
                f"producer_warp_id={producer_warp_id} and 1 producer warp "
                f"(cta_warps={cta_warps})."
            )
        tile_widths = (
            (2 * self.SfAtomNonK, self.SfAtomNonK)
            if self.scaled_cvt and self.hidden % (2 * self.SfAtomNonK) == 0
            else (self.SfAtomNonK,)
        )
        candidates = (
            (num_pipes, tile_hid, s_in, s_out, self._compute_fused_smem_layout(num_pipes, tile_hid, s_in, s_out))
            for s_in in (2, 1)
            for num_pipes in range(max_pipes, 0, -1)
            for tile_hid in tile_widths
            for s_out in ((2, 1) if s_in == 2 else (1,))
        )
        chosen = next((c for c in candidates if c[4]["total_bytes"] <= available_smem_bytes), None)
        if chosen is None:
            raise ValueError(
                f"Fused col_quant requires at least "
                f"{self._compute_fused_smem_layout(1, self.SfAtomNonK, 1, 1)['total_bytes']} B of SMEM, "
                f"got {available_smem_bytes} B."
            )
        num_pipes, tile_hid, s_in, s_out, layout = chosen
        self._fused_threads_per_cta = int(threads_per_cta)
        self._fused_total_ctas = int(total_ctas)
        self._fused_producer_warp_id = producer_warp_id
        self._fused_consumer_reg_cnt = int(consumer_reg_cnt)
        self._fused_clear_retired_tail = bool(clear_retired_tail)
        self.NumPipes = num_pipes
        self.TILE_HID = tile_hid
        self.ColsPerLane = tile_hid // 32
        self.sp_lw = min(self.SP_LW, self.ColsPerLane)
        self.NumStages = s_in
        self.NumOutStages = s_out
        self.TmaBoxHidU32 = tile_hid // 4
        self.HidAtomsPerTile = tile_hid // self.SfAtomNonK
        self.hidden_groups = self.hidden // tile_hid
        self.HidSegs = 1
        self.ConsumerWarps = cons_per_pipe
        self.SfTileBytes = self.HidAtomsPerTile * self.SfInStride
        self.SfTileXferBytes = self.HidAtomsPerTile * self.SfAtomBytes
        self.smem_sf_out_bytes = self.HidAtomsPerTile * self.SfOutStride
        self._fused_smem = layout

    def fused_col_quant_tile_smem_layout(self):
        """The layout in which ``fused_col_quant_block`` leaves a tile's data: ``SfAtomNonK`` hidden columns
        by ``TILE_TOK`` tokens; element (column c, row t) is the byte at ``swz(128 c + t)`` from the tile's
        first byte, ``swz`` the swizzle of ``_store_kmajor_token_16``."""
        # _k_major_tma_smem_layout for a tile that is one scale atom of hidden columns wide.
        staged = sm100_utils.make_smem_layout_epi(
            self.quant_dtype, utils.LayoutEnum.ROW_MAJOR, (self.SfAtomNonK, self.TILE_TOK), 1
        )
        return cute.select(staged, mode=[0, 1])

    # ------------------------------------------------------------------ host
    def _k_major_tma_smem_layout(self):
        """Canonical 1-stage swizzled FP8 hidden-by-token TMA staging tile."""
        return cute.select(
            sm100_utils.make_smem_layout_epi(
                self.quant_dtype,
                utils.LayoutEnum.ROW_MAJOR,
                (self.TILE_HID, self.TILE_TOK),
                1,
            ),
            mode=[0, 1],
        )

    def make_tma_atoms(
        self,
        src_data: cute.Tensor,
        dst_data: cute.Tensor,
    ):
        """Construct 2D TMA G2S load and S2G store descriptors on the host."""
        W = cutlass.const_expr(self.TILE_HID)
        HID_U32 = cutlass.const_expr(self.hidden * self.source_element_bytes // 4)
        BOX_H = cutlass.const_expr(self.TmaBoxHidU32)
        BOX_T = cutlass.const_expr(self.TILE_TOK)
        src_u32 = cute.make_tensor(
            cute.recast_ptr(src_data.iterator, dtype=cutlass.Uint32),
            cute.make_layout((src_data.shape[0], HID_U32), stride=(HID_U32, 1)),
        )
        tma_atom, tma_tensor = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(),
            src_u32,
            cute.make_layout((BOX_T, BOX_H), stride=(BOX_H, 1)),
            (BOX_T, BOX_H),
        )

        if cutlass.const_expr(self.dst_k_major):
            k_major_smem_layout = self._k_major_tma_smem_layout()
            dst_u8 = cute.make_tensor(
                cute.recast_ptr(dst_data.iterator, dtype=cutlass.Uint8),
                cute.make_layout(
                    (self.hidden, dst_data.shape[0]),
                    stride=(dst_data.shape[0], 1),
                ),
            )
            tma_atom_st, tma_tensor_st = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileS2GOp(),
                dst_u8,
                k_major_smem_layout,
                (W, BOX_T),
            )
        else:
            dst_u32 = cute.make_tensor(
                cute.recast_ptr(dst_data.iterator, dtype=cutlass.Uint32),
                cute.make_layout((dst_data.shape[0], HID_U32), stride=(HID_U32, 1)),
            )
            tma_atom_st, tma_tensor_st = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileS2GOp(),
                dst_u32,
                cute.make_layout((BOX_T, BOX_H), stride=(BOX_H, 1)),
                (BOX_T, BOX_H),
            )
        return tma_atom, tma_tensor, tma_atom_st, tma_tensor_st

    def _prepare_kernel_args(
        self,
        src_data: cute.Tensor,
        src_sf_u8: cute.Tensor,
        expert_token_sizes: cute.Tensor,
        dst_data: cute.Tensor,
        dst_sf_u8: cute.Tensor,
        token_padding_block: cutlass.Constexpr = None,
        previous_expert_token_sizes: cute.Tensor = None,
    ):
        TOKPAD = cutlass.const_expr(
            self.token_padding_block if token_padding_block is None else token_padding_block
        )
        self._require_token_padding_block(TOKPAD)
        if cutlass.const_expr(TOKPAD != self.token_padding_block):
            raise ValueError(
                f"token_padding_block passed to __call__ ({TOKPAD}) disagrees with "
                f"the one the Mxfp8ColRequant was constructed with "
                f"({self.token_padding_block}); the launch geometry is derived from "
                f"the constructor value, so construct a new instance instead."
            )
        if cutlass.const_expr(src_data.element_type is not self.source_dtype):
            raise TypeError(f"src_data must use {self.source_dtype}, got {src_data.element_type}.")
        if cutlass.const_expr(self.source_bf16 != (src_sf_u8 is None)):
            raise ValueError("BF16 source takes no row scales; MXFP8 source requires row scales.")
        if cutlass.const_expr(dst_data.element_type is not self.quant_dtype):
            raise TypeError(f"dst_data must use {self.quant_dtype}, got {dst_data.element_type}.")

        if cutlass.const_expr(previous_expert_token_sizes is not None):
            if cutlass.const_expr(not self.dst_k_major):
                raise ValueError("Retired-row clearing currently requires K-major output")
            if cutlass.const_expr(previous_expert_token_sizes.shape[0] != self.num_experts):
                raise ValueError("Previous expert counts must match the current expert count")

        tma_atom, tma_tensor, tma_atom_st, tma_tensor_st = self.make_tma_atoms(
            src_data, dst_data
        )
        return (
            src_data,
            src_sf_u8,
            expert_token_sizes,
            dst_data,
            dst_sf_u8,
            tma_atom,
            tma_tensor,
            tma_atom_st,
            tma_tensor_st,
            TOKPAD,
            previous_expert_token_sizes,
        )

    @cute.jit
    def __call__(
        self,
        src_data: cute.Tensor,
        src_sf_u8: cute.Tensor,
        expert_token_sizes: cute.Tensor,
        dst_data: cute.Tensor,
        dst_sf_u8: cute.Tensor,
        cuda_stream: cuda.CUstream,
        token_padding_block: cutlass.Constexpr = None,
        previous_expert_token_sizes: cute.Tensor = None,
        dispatch_ready: cute.Tensor = None,
        required_warps: cutlass.Constexpr = 0,
        wait_for_tiles: cutlass.Constexpr = False,
    ) -> None:
        kernel_args = self._prepare_kernel_args(
            src_data,
            src_sf_u8,
            expert_token_sizes,
            dst_data,
            dst_sf_u8,
            token_padding_block=token_padding_block,
            previous_expert_token_sizes=previous_expert_token_sizes,
        )
        k = self.ws_kernel(*kernel_args, dispatch_ready=dispatch_ready, required_warps=required_warps, wait_for_tiles=wait_for_tiles)
        # Validated in __init__, not here: __call__ is DSL-preprocessed and a
        # plain if/raise in a traced body is rejected at trace time.
        _ntid = cutlass.const_expr(self.MaxNTid)
        k.launch(
            grid=[self.grid, 1, 1],
            block=[self.ThreadsPerCta, 1, 1],
            max_number_threads=[_ntid, 1, 1],
            stream=cuda_stream,
            use_pdl=cutlass.const_expr(self.pdl or dispatch_ready is not None),
        )

    # ------------------------------------------------------- prefix tables
    @cute.jit
    def _pad_up(self, count, block: int):
        if cutlass.const_expr(block > 0 and (block & (block - 1)) == 0):
            return (count + Int32(block - 1)) & Int32(-block)
        return ((count + Int32(block - 1)) // Int32(block)) * Int32(block)

    @cute.jit
    def warp_prefix_sum(self, value, lane_idx):
        acc = Int32(value)
        for shift in cutlass.range_constexpr(0, 5, 1):
            step = 1 << shift
            other = Int32(cute.arch.shuffle_sync_up(acc, Int32(step), mask_and_clamp=0))
            if lane_idx >= Int32(step):
                acc = acc + other
        return acc

    @cute.jit
    def build_prefix_tables(
        self, expert_token_sizes, tbl_vend, tbl_data, tbl_sf, lane_idx,
        token_padding_block: cutlass.Constexpr = None,
        *,
        previous_expert_token_sizes=None,
        previous_data_rows=None,
    ):
        """Exclusive prefixes of the padded-data / padded-SF row counts."""
        E = cutlass.const_expr(self.num_experts)
        EPL = cutlass.const_expr(self._experts_per_lane)
        TOKPAD = cutlass.const_expr(
            self.token_padding_block if token_padding_block is None else token_padding_block
        )
        self._require_token_padding_block(TOKPAD)
        HAS_SF_TBL = cutlass.const_expr(tbl_sf is not None)
        HAS_PREV_ROWS = cutlass.const_expr(
            previous_expert_token_sizes is not None and previous_data_rows is not None
        )

        counts = cute.make_rmem_tensor((EPL,), cutlass.Int32)
        local_data = Int32(0)
        local_sf = Int32(0)
        local_prev = Int32(0)
        for slot in cutlass.range_constexpr(0, EPL, 1):
            expert = lane_idx * Int32(EPL) + Int32(slot)
            count = Int32(0)
            if expert < Int32(E):
                count = Int32(expert_token_sizes[expert])
            counts[slot] = count
            local_data = local_data + self._pad_up(count, TOKPAD)
            if cutlass.const_expr(HAS_SF_TBL):
                local_sf = local_sf + self._pad_up(count, self.sf_padding_block)
            if cutlass.const_expr(HAS_PREV_ROWS):
                if expert < Int32(E):
                    local_prev = local_prev + self._pad_up(
                        Int32(previous_expert_token_sizes[expert]), TOKPAD
                    )

        base_data = self.warp_prefix_sum(local_data, lane_idx) - local_data
        base_sf = Int32(0)
        if cutlass.const_expr(HAS_SF_TBL):
            base_sf = self.warp_prefix_sum(local_sf, lane_idx) - local_sf
        if cutlass.const_expr(HAS_PREV_ROWS):
            total_prev = self.warp_prefix_sum(local_prev, lane_idx)
            if lane_idx == Int32(31):
                previous_data_rows[0] = total_prev

        for slot in cutlass.range_constexpr(0, EPL, 1):
            expert = lane_idx * Int32(EPL) + Int32(slot)
            count = Int32(counts[slot])
            if expert <= Int32(E):
                tbl_vend[expert] = base_data + count
                tbl_data[expert] = base_data
                if cutlass.const_expr(HAS_SF_TBL):
                    tbl_sf[expert] = base_sf
            base_data = base_data + self._pad_up(count, TOKPAD)
            if cutlass.const_expr(HAS_SF_TBL):
                base_sf = base_sf + self._pad_up(count, self.sf_padding_block)

        # When 32 * EPL == E no lane owns index E, so it is written separately.
        if (lane_idx + Int32(1)) * Int32(EPL) == Int32(E):
            tbl_vend[E] = base_data
            tbl_data[E] = base_data
            if cutlass.const_expr(HAS_SF_TBL):
                tbl_sf[E] = base_sf

    @cute.jit
    def find_expert(self, tbl, key):
        E = cutlass.const_expr(self.num_experts)
        lo = Int32(0)
        for step in self._search_steps:
            probe = lo + Int32(step)
            if cutlass.const_expr(self._search_needs_guard):
                if probe < Int32(E) and Int32(tbl[probe]) <= key:
                    lo = probe
            else:
                if Int32(tbl[probe]) <= key:
                    lo = probe
        return lo

    @cute.kernel
    def finish_fused_columns(self, sizes: cute.Tensor, previous_sizes: cute.Tensor,
                             dst_data: cute.Tensor, dst_sf: cute.Tensor):
        """Clear padding beyond the receiver's last K32 block and rows retired since the last forward."""
        tid, _, _ = cute.arch.thread_idx()
        expert, _, _ = cute.arch.block_idx()
        grid, _, _ = cute.arch.grid_dim()
        header = cutlass.utils.SmemAllocator().allocate_tensor(Int32, cute.make_layout((4,)), 16)
        if tid == Int32(0):
            data_prefix, sf_prefix, total, previous = Int32(0), Int32(0), Int32(0), Int32(0)
            for e in cutlass.range(self.num_experts, unroll=1):
                size = sizes[e]
                padded = self._pad_up(size, self.token_padding_block)
                if e < expert:
                    data_prefix += padded
                    sf_prefix += self._pad_up(size, self.sf_padding_block)
                total += padded
                previous += self._pad_up(previous_sizes[e], self.token_padding_block)
            header[0], header[1], header[2], header[3] = data_prefix, sf_prefix, total, previous
        cute.arch.sync_threads()
        count = sizes[expert]
        received = self._pad_up(count, 32)
        padded = self._pad_up(count, self.token_padding_block)
        sf_rows = self._pad_up(count, self.sf_padding_block)
        if received < cutlass.max(padded, sf_rows):
            zero = cute.make_rmem_tensor((4,), Int32)
            for i in cutlass.range_constexpr(4):
                zero[i] = Int32(0)
            store = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), Int32, num_bits_per_copy=128)
            col = tid
            while col < Int32(self.hidden):
                row = received
                while row < padded:
                    byte = Int64(col) * Int64(dst_data.shape[0]) + Int64(header[0] + row)
                    ptr = cute.make_ptr(Int32, dst_data.iterator.toint() + byte, AddressSpace.gmem, assumed_align=16)
                    cute.copy(store, zero, cute.make_tensor(ptr, cute.make_layout((4,))))
                    row += Int32(16)
                row = received
                while row < sf_rows:
                    atom = (Int64(header[1] // Int32(128)) * Int64(self.hidden // 128)
                            + Int64(col // Int32(128)) * Int64(sf_rows // Int32(128)) + Int64(row // Int32(128)))
                    inom = (col % Int32(32)) * Int32(16) + ((col % Int32(128)) // Int32(32)) * Int32(4)
                    dst_sf[atom * Int64(512) + Int64(inom + (row % Int32(128)) // Int32(32))] = Uint8(0)
                    row += Int32(32)
                col += Int32(self.ThreadsPerCta)
        self._clear_retired_data_rows(dst_data, header[2], header[3], tid, expert, grid)

    @cute.jit
    def _clear_retired_data_rows(
        self, dst_data, current_rows, previous_rows, tidx, bidx, grid_dim_x,
        *,
        threads_per_cta: cutlass.Constexpr = None,
    ):
        """Clear only the retired rectangle in the K-major DATA carrier.

        Current and previous counts are immutable for this export launch. The
        preceding main launch snapshots both, so no export CTA publishes state
        that another export CTA still needs to read. Current requantization
        writes [0, current_rows); these stores own [current_rows, previous_rows).
        The carrier starts zeroed, and unchanged/growing extents do no work.
        """
        cta_threads = cutlass.const_expr(
            self.ThreadsPerCta if threads_per_cta is None else threads_per_cta
        )
        if previous_rows > current_rows:
            row_vectors = (previous_rows - current_rows) // Int32(16)
            total_vectors = Int64(row_vectors) * Int64(self.hidden)
            vector_index = Int64(bidx) * Int64(cta_threads) + Int64(tidx)
            vector_stride = Int64(grid_dim_x) * Int64(cta_threads)
            zero = cute.make_rmem_tensor((4,), Int32)
            for element in cutlass.range_constexpr(4):
                zero[element] = Int32(0)
            store_atom = cute.make_copy_atom(
                cute.nvgpu.CopyUniversalOp(), Int32, num_bits_per_copy=128
            )
            while vector_index < total_vectors:
                column = vector_index // Int64(row_vectors)
                row_vector = vector_index - column * Int64(row_vectors)
                byte_offset = (
                    column * Int64(dst_data.shape[0]) + Int64(current_rows)
                    + row_vector * Int64(16)
                )
                destination = cute.make_tensor(
                    cute.make_ptr(
                        Int32, dst_data.iterator.toint() + byte_offset,
                        AddressSpace.gmem, assumed_align=16,
                    ),
                    cute.make_layout((4,)),
                )
                cute.copy(store_atom, zero, destination)
                vector_index = vector_index + vector_stride

    @cute.jit
    def _clear_sf_padding_atoms(self, dst_sf, tbl_vend, tbl_data, tbl_sf, tidx, bidx, grid_dim_x):
        """Clear whole SF atoms beyond each expert's live 128-token tiles.

        For unequal data/SF padding, consumers skip all-padding tiles and
        this helper owns their SF atoms. The stores are disjoint and need no
        grid barrier. Equal padding uses the consumer stores alone.
        """
        zero = cute.make_rmem_tensor((4,), Int32)
        for element in cutlass.range_constexpr(4):
            zero[element] = Int32(0)
        store_atom = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), Int32, num_bits_per_copy=128)
        vector_stride = Int64(grid_dim_x) * Int64(self.ThreadsPerCta)
        vectors_per_atom = cutlass.const_expr(self.SfAtomBytes // 16)
        for expert in cutlass.range(self.num_experts, unroll=1):
            valid_rows = Int32(tbl_vend[expert]) - Int32(tbl_data[expert])
            live_atoms = (valid_rows + Int32(self.SfAtomNonK - 1)) // Int32(self.SfAtomNonK)
            sf_atoms = (Int32(tbl_sf[expert + 1]) - Int32(tbl_sf[expert])) // Int32(self.SfAtomNonK)
            padding_vectors = Int64(sf_atoms - live_atoms) * Int64(vectors_per_atom)
            total_vectors = padding_vectors * Int64(self._hidden_atoms)
            vector_index = Int64(bidx) * Int64(self.ThreadsPerCta) + Int64(tidx)
            while vector_index < total_vectors:
                hidden_atom = vector_index // padding_vectors
                padding_vector = vector_index - hidden_atom * padding_vectors
                byte_offset = (
                    Int64(tbl_sf[expert]) * Int64(self.hidden // self.TokensPerBlock)
                    + (hidden_atom * Int64(sf_atoms) + Int64(live_atoms)) * Int64(self.SfAtomBytes)
                    + padding_vector * Int64(16)
                )
                destination = cute.make_tensor(
                    cute.make_ptr(Int32, dst_sf.iterator.toint() + byte_offset,
                                  AddressSpace.gmem, assumed_align=16),
                    cute.make_layout((4,)),
                )
                cute.copy(store_atom, zero, destination)
                vector_index = vector_index + vector_stride

    @cute.jit
    def _consumer_barrier(self, pipe_idx=None) -> None:
        """Synchronize the consumer warps of one pipe using an independent named barrier per pipe."""
        CONS_THREADS = cutlass.const_expr(self.ConsumerWarps * 32)
        if cutlass.const_expr(pipe_idx is not None and self.NumPipes == 2):
            if pipe_idx == Int32(0):
                cute.arch.barrier(
                    barrier_id=self.FusedConsumerBarrierId,
                    number_of_threads=CONS_THREADS,
                )
            else:
                cute.arch.barrier(
                    barrier_id=self.FusedConsumerBarrierId + 1,
                    number_of_threads=CONS_THREADS,
                )
        else:
            cute.arch.barrier(
                barrier_id=cutlass.const_expr(
                    self.ConsumerBarrierId if pipe_idx is None else self.FusedConsumerBarrierId
                ),
                number_of_threads=CONS_THREADS,
            )

    # ---------------------------------------------------------------- kernel
    @cute.kernel
    def ws_kernel(
        self,
        src_data: cute.Tensor,
        src_sf_u8: cute.Tensor,
        expert_token_sizes: cute.Tensor,
        dst_data: cute.Tensor,
        dst_sf_u8: cute.Tensor,
        tma_atom=None,
        tma_tensor=None,
        tma_atom_st=None,
        tma_tensor_st=None,
        token_padding_block: cutlass.Constexpr = None,
        previous_expert_token_sizes: cute.Tensor = None,
        dispatch_ready: cute.Tensor = None,
        required_warps: cutlass.Constexpr = 0,
        wait_for_tiles: cutlass.Constexpr = False,
    ) -> None:
        # Compile-time constant, folded before a single instruction is emitted.
        TOKPAD = cutlass.const_expr(
            self.token_padding_block if token_padding_block is None else token_padding_block
        )
        self._require_token_padding_block(TOKPAD)
        TOK = cutlass.const_expr(self.TILE_TOK)
        W = cutlass.const_expr(self.TILE_HID)
        S = cutlass.const_expr(self.NumStages)
        SFB = cutlass.const_expr(self.SfTileBytes)
        NCONS = cutlass.const_expr(self.ConsumerWarps)
        table_len = cutlass.const_expr(self.num_experts + 1)

        if cutlass.const_expr(self.pdl and self.pdl_wait_start):
            cute.arch.griddepcontrol_wait()
        if cutlass.const_expr(self.pdl and self.pdl_trigger):
            cute.arch.griddepcontrol_launch_dependents()
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        grid_dim_x, _, _ = cute.arch.grid_dim()
        warp_idx = tidx // Int32(32)
        lane_idx = tidx % Int32(32)
        if cutlass.const_expr(dispatch_ready is not None):
            if lane_idx == Int32(0):
                while cute.arch.load(dispatch_ready.iterator, Int32, sem="acquire", scope="gpu") < Int32(required_warps):
                    nanosleep(128)
            cute.arch.sync_warp()

        smem = cutlass.utils.SmemAllocator()
        mbar_full = smem.allocate_array(cutlass.Int64, S)
        mbar_empty = smem.allocate_array(cutlass.Int64, S)
        tbl_vend = smem.allocate_tensor(cutlass.Int32, cute.make_layout((table_len,)), 16)
        tbl_data = smem.allocate_tensor(cutlass.Int32, cute.make_layout((table_len,)), 16)
        tbl_sf = smem.allocate_tensor(cutlass.Int32, cute.make_layout((table_len,)), 16)
        previous_data_rows = None
        if cutlass.const_expr(previous_expert_token_sizes is not None):
            previous_data_rows = smem.allocate_tensor(
                cutlass.Int32, cute.make_layout((1,)), 16
            )
        smem_sf_in_base = None
        if cutlass.const_expr(not self.source_bf16):
            smem_sf_in_base = smem.allocate_array(self.sf_dtype, S * SFB, byte_alignment=128).toint()
        smem_sf_out = smem.allocate_array(
            self.sf_dtype, cutlass.const_expr(self.smem_sf_out_bytes), byte_alignment=128
        )
        smem_data = smem.allocate_array(
            self.source_dtype, self.NumStages * TOK * W, byte_alignment=128
        )
        smem_data_out = None
        if cutlass.const_expr(self.dst_k_major):
            smem_data_out = smem.allocate_array(
                self.quant_dtype,
                TOK * W,
                byte_alignment=1024,
            )

        if tidx == Int32(0):
            for s in cutlass.range_constexpr(0, S, 1):
                cute.arch.mbarrier_init(mbar_full + s, 1)
                cute.arch.mbarrier_init(mbar_empty + s, NCONS)
        cute.arch.mbarrier_init_fence()

        if warp_idx == Int32(0):
            self.build_prefix_tables(
                expert_token_sizes, tbl_vend, tbl_data, tbl_sf, lane_idx, TOKPAD,
                previous_expert_token_sizes=previous_expert_token_sizes,
                previous_data_rows=previous_data_rows,
            )
        cute.arch.sync_threads()

        if cutlass.const_expr(previous_expert_token_sizes is not None):
            self._clear_retired_data_rows(
                dst_data, Int32(tbl_data[self.num_experts]),
                Int32(previous_data_rows[0]), tidx, bidx, grid_dim_x,
            )

        if cutlass.const_expr(
            self.sf_padding_block > self.SfAtomNonK and TOKPAD != self.sf_padding_block
        ):
            self._clear_sf_padding_atoms(dst_sf_u8, tbl_vend, tbl_data, tbl_sf, tidx, bidx, grid_dim_x)

        total_tiles = Int32(tbl_data[self.num_experts]) // Int32(TOK)

        smem_data_base = smem_data.toint()
        smem_data_out_base = None
        if cutlass.const_expr(self.dst_k_major):
            smem_data_out_base = smem_data_out.toint()
        smem_sf_out_base = smem_sf_out.toint()
        src_sf_base = src_sf_u8.iterator.toint() if cutlass.const_expr(not self.source_bf16) else None
        dst_sf_base = dst_sf_u8.iterator.toint()

        if warp_idx < Int32(self.ProducerWarps):
            self.produce(
                smem_data_base, smem_sf_in_base, mbar_full, mbar_empty,
                tbl_data, tbl_sf, src_sf_base,
                bidx, grid_dim_x, total_tiles, lane_idx,
                tma_atom, tma_tensor, TOKPAD,
                row_ready=dispatch_ready if cutlass.const_expr(wait_for_tiles) else None,
            )
        else:
            self.consume_scaled(
                smem_data_base, smem_data_out_base, smem_sf_in_base,
                smem_sf_out_base, mbar_full, mbar_empty,
                tbl_vend, tbl_data, tbl_sf, dst_sf_base,
                bidx, grid_dim_x, total_tiles,
                warp_idx - Int32(self.ProducerWarps), lane_idx,
                tma_atom_st, tma_tensor_st, TOKPAD,
            )
        if cutlass.const_expr(dispatch_ready is not None or (self.pdl and self.pdl_wait_end)):
            # A later stream operation can consume both dispatch and column-quant outputs.
            cute.arch.griddepcontrol_wait()

    @cute.jit
    def run_device(
        self,
        src_data: cute.Tensor,
        src_sf_u8: cute.Tensor,
        expert_token_sizes: cute.Tensor,
        dst_data: cute.Tensor,
        dst_sf_u8: cute.Tensor,
        tma_atom,
        tma_tensor,
        tma_atom_st,
        tma_tensor_st,
        *,
        tidx: Int32,
        bidx: Int32,
        grid_dim_x: Int32,
        warp_idx: Int32,
        lane_idx: Int32,
        mbar_full: cute.Pointer,
        mbar_empty: cute.Pointer,
        smem_base_1024: cute.Pointer,
        token_padding_block: cutlass.Constexpr = None,
        dispatch_slots=None,
        slot_rows: cutlass.Constexpr = 0,
        direct_store: cutlass.Constexpr = False,
    ) -> None:
        """Execute MXFP8 column requantization in-place inside a persistent CTA."""
        TOKPAD = cutlass.const_expr(
            self.token_padding_block if token_padding_block is None else token_padding_block
        )
        self._require_token_padding_block(TOKPAD)
        TOK = cutlass.const_expr(self.TILE_TOK)
        W = cutlass.const_expr(self.TILE_HID)
        S = cutlass.const_expr(self.NumStages)
        SFB = cutlass.const_expr(self.SfTileBytes)
        NCONS = cutlass.const_expr(self.ConsumerWarps)
        table_len = cutlass.const_expr(self.num_experts + 1)

        data_bytes = cutlass.const_expr(((self.smem_data_bytes + 1023) // 1024) * 1024)
        data_out_bytes = cutlass.const_expr(
            ((TOK * W + 127) // 128) * 128 if self.dst_k_major else 0
        )
        sf_in_bytes = cutlass.const_expr(((S * SFB + 127) // 128) * 128)
        sf_out_bytes = cutlass.const_expr(((self.smem_sf_out_bytes + 127) // 128) * 128)
        tbl_stride_bytes = cutlass.const_expr(((table_len * 4 + 15) // 16) * 16)

        smem_data = cute.recast_ptr(smem_base_1024, dtype=self.source_dtype)
        smem_data_out = (
            cute.recast_ptr(smem_base_1024 + data_bytes, dtype=self.quant_dtype)
            if cutlass.const_expr(self.dst_k_major)
            else None
        )
        off_sf_in = cutlass.const_expr(data_bytes + data_out_bytes)
        smem_sf_in = cute.recast_ptr(smem_base_1024 + off_sf_in, dtype=self.sf_dtype)
        off_sf_out = cutlass.const_expr(off_sf_in + sf_in_bytes)
        smem_sf_out = cute.recast_ptr(smem_base_1024 + off_sf_out, dtype=self.sf_dtype)
        off_tbl = cutlass.const_expr(off_sf_out + sf_out_bytes)
        tbl_vend = cute.make_tensor(
            cute.recast_ptr(smem_base_1024 + off_tbl, dtype=cutlass.Int32),
            cute.make_layout((table_len,)),
        )
        tbl_data = cute.make_tensor(
            cute.recast_ptr(
                smem_base_1024 + cutlass.const_expr(off_tbl + tbl_stride_bytes),
                dtype=cutlass.Int32,
            ),
            cute.make_layout((table_len,)),
        )
        tbl_sf = cute.make_tensor(
            cute.recast_ptr(
                smem_base_1024 + cutlass.const_expr(off_tbl + 2 * tbl_stride_bytes),
                dtype=cutlass.Int32,
            ),
            cute.make_layout((table_len,)),
        )

        slot_state = None
        if cutlass.const_expr(dispatch_slots is not None):
            if cutlass.const_expr(slot_rows < TOK or slot_rows % TOK or TOKPAD != TOK):
                raise ValueError("A column tile must fit in one aligned dispatch slot.")
            slot_prefix = cute.make_tensor(
                cute.recast_ptr(smem_base_1024 + off_tbl + 3 * tbl_stride_bytes, dtype=Int32),
                cute.make_layout((table_len,)),
            )
            slot_state = (dispatch_slots, slot_prefix, tbl_vend)
        ALL_REQ_THREADS = cutlass.const_expr(
            (self.ProducerWarps + self.ConsumerWarps) * 32
        )
        if warp_idx < Int32(self.ProducerWarps + self.ConsumerWarps):
            if tidx == Int32(0):
                for s in cutlass.range_constexpr(0, S, 1):
                    cute.arch.mbarrier_init(mbar_full + s, 1)
                    cute.arch.mbarrier_init(mbar_empty + s, NCONS)
            cute.arch.mbarrier_init_fence()

            if cutlass.const_expr(dispatch_slots is not None):
                if tidx == Int32(0):
                    slot_base = Int32(0)
                    for expert in cutlass.range(self.num_experts, unroll=1):
                        slot_prefix[expert] = slot_base
                        slot_base += (expert_token_sizes[expert] + Int32(slot_rows - 1)) // Int32(slot_rows)
            if warp_idx == Int32(0):
                self.build_prefix_tables(
                    expert_token_sizes, tbl_vend, tbl_data, tbl_sf, lane_idx, TOKPAD
                )
            cute.arch.barrier(barrier_id=2, number_of_threads=ALL_REQ_THREADS)

            if cutlass.const_expr(
                self.sf_padding_block > self.SfAtomNonK and TOKPAD != self.sf_padding_block
            ):
                self._clear_sf_padding_atoms(
                    dst_sf_u8, tbl_vend, tbl_data, tbl_sf, tidx, bidx, grid_dim_x
                )

            total_tiles = Int32(tbl_data[self.num_experts]) // Int32(TOK)

            smem_data_base = smem_data.toint()
            smem_data_out_base = None
            if cutlass.const_expr(self.dst_k_major):
                smem_data_out_base = smem_data_out.toint()
            smem_sf_in_base = smem_sf_in.toint()
            smem_sf_out_base = smem_sf_out.toint()
            src_sf_base = src_sf_u8.iterator.toint() if cutlass.const_expr(not self.source_bf16) else None
            dst_sf_base = dst_sf_u8.iterator.toint()

            if warp_idx < Int32(self.ProducerWarps):
                self.produce(
                    smem_data_base, smem_sf_in_base, mbar_full, mbar_empty,
                    tbl_data, tbl_sf, src_sf_base,
                    bidx, grid_dim_x, total_tiles, lane_idx,
                    tma_atom, tma_tensor, TOKPAD, slot_state=slot_state, slot_rows=slot_rows,
                )
            else:
                self.consume_scaled(
                    smem_data_base, smem_data_out_base, smem_sf_in_base,
                    smem_sf_out_base, mbar_full, mbar_empty,
                    tbl_vend, tbl_data, tbl_sf, dst_sf_base,
                    bidx, grid_dim_x, total_tiles,
                    warp_idx - Int32(self.ProducerWarps), lane_idx,
                    tma_atom_st, tma_tensor_st, TOKPAD,
                    direct_dst=dst_data if cutlass.const_expr(direct_store) else None,
                )
            cute.arch.barrier(barrier_id=2, number_of_threads=ALL_REQ_THREADS)

    @cute.jit
    def _smem_i32_tensor(self, addr: Int32, length: cutlass.Constexpr):
        return cute.make_tensor(
            cute.make_ptr(cutlass.Int32, addr, AddressSpace.smem, assumed_align=16),
            cute.make_layout((length,)),
        )

    @cute.jit
    def _fused_pipe_sync(self, pbase: Int32):
        stage_work_idx = self._smem_i32_tensor(
            pbase + Int32(self._fused_smem["off_stage_work"]),
            cutlass.const_expr(self.NumStages * 2),
        )
        mbar_full = cute.make_ptr(
            cutlass.Int64,
            pbase + Int32(self._fused_smem["off_mbar_full"]),
            AddressSpace.smem,
            assumed_align=8,
        )
        mbar_empty = cute.make_ptr(
            cutlass.Int64,
            pbase + Int32(self._fused_smem["off_mbar_empty"]),
            AddressSpace.smem,
            assumed_align=8,
        )
        return stage_work_idx, mbar_full, mbar_empty

    @cute.jit
    def run_device_fused_tail(
        self,
        *,
        smem_base_1024: Int32,
        owned_sizes: cute.Tensor,
        src_sf_base: Int64,
        dispatch_done_ptr: cute.Pointer,
        work_counter_ptr: cute.Pointer,
        previous_expert_sizes: cute.Tensor,
        dst_data: cute.Tensor,
        dst_sf_u8: cute.Tensor,
        tma_atom_ld,
        tma_tensor_ld,
        tma_atom_st,
        tma_tensor_st,
        tidx: Int32,
        warp_idx: Int32,
        lane_idx: Int32,
        linear_cta_idx: Int32,
    ) -> None:
        """Execute post-epilogue multi-pipe 2D-TMA col_quant reusing a CTA's SMEM arena."""
        S_IN = cutlass.const_expr(self.NumStages)
        NPIPES = cutlass.const_expr(self.NumPipes)
        CONS_PER_PIPE = cutlass.const_expr(self.ConsumerWarps)
        NCONS = cutlass.const_expr(NPIPES * CONS_PER_PIPE)
        PROD0 = cutlass.const_expr(self._fused_producer_warp_id)
        OFF_PIPES = cutlass.const_expr(self._fused_smem["off_pipes"])
        PIPE_STRIDE = cutlass.const_expr(self._fused_smem["pipe_stride"])
        table_len = cutlass.const_expr(self.num_experts + 1)
        TOTAL_PIPES = cutlass.const_expr(self._fused_total_ctas * NPIPES)

        tbl_data = self._smem_i32_tensor(smem_base_1024, table_len)
        tbl_vend = self._smem_i32_tensor(
            smem_base_1024 + Int32(self._fused_smem["off_tbl_vend"]), table_len
        )
        prev_rows = None
        if cutlass.const_expr(self._fused_clear_retired_tail):
            prev_rows = self._smem_i32_tensor(
                smem_base_1024 + Int32(self._fused_smem["off_prev_rows"]), 1
            )

        if tidx == Int32(0):
            for p in cutlass.range_constexpr(0, NPIPES, 1):
                pbase = smem_base_1024 + Int32(OFF_PIPES + p * PIPE_STRIDE)
                _, p_mbar_full, p_mbar_empty = self._fused_pipe_sync(pbase)
                for s in cutlass.range_constexpr(0, S_IN, 1):
                    cute.arch.mbarrier_init(p_mbar_full + s, 1)
                    cute.arch.mbarrier_init(p_mbar_empty + s, 1)
        cute.arch.mbarrier_init_fence()

        if warp_idx == Int32(0):
            self.build_prefix_tables(
                owned_sizes,
                tbl_vend,
                tbl_data,
                None,
                lane_idx,
                self.token_padding_block,
                previous_expert_token_sizes=(
                    previous_expert_sizes
                    if cutlass.const_expr(self._fused_clear_retired_tail)
                    else None
                ),
                previous_data_rows=prev_rows,
            )
        cute.arch.sync_threads()

        if cutlass.const_expr(self._fused_clear_retired_tail):
            self._clear_retired_data_rows(
                dst_data,
                Int32(tbl_data[self.num_experts]),
                Int32(prev_rows[0]),
                tidx,
                linear_cta_idx,
                Int32(self._fused_total_ctas),
                threads_per_cta=self._fused_threads_per_cta,
            )

        total_tiles = Int32(tbl_data[self.num_experts]) // Int32(self.TILE_TOK)
        if tidx == Int32(0):
            wait_ready(ReadyFlag(dispatch_done_ptr, 1))
        cute.arch.sync_threads()

        dst_sf_base = dst_sf_u8.iterator.toint()

        if (warp_idx >= Int32(PROD0)) & (warp_idx < Int32(PROD0 + NPIPES)):
            pipe_idx = warp_idx - Int32(PROD0)
            pbase = smem_base_1024 + Int32(OFF_PIPES) + pipe_idx * Int32(PIPE_STRIDE)
            stage_work_idx, mbar_full, mbar_empty = self._fused_pipe_sync(pbase)
            self.produce(
                pbase,
                pbase + Int32(self._fused_smem["off_sf_in"]),
                mbar_full, mbar_empty, tbl_data, None, src_sf_base,
                Int32(0), Int32(1), total_tiles, lane_idx,
                tma_atom_ld, tma_tensor_ld, self.token_padding_block,
                work_counter_ptr=work_counter_ptr,
                stage_work_idx=stage_work_idx,
                fence_async_global=True,
                static_pipe_id=linear_cta_idx * Int32(NPIPES) + pipe_idx,
                total_pipes=TOTAL_PIPES,
            )
        elif warp_idx < Int32(NCONS):
            # Warps 0..NCONS-1 already hold consumer_reg_cnt registers from the epilogue branch;
            # restating setmaxnreg.inc informs ptxas of their register budget after the
            # post-epilogue CFG merge with lower-register task warps, preventing spills.
            cute.arch.warpgroup_reg_alloc(self._fused_consumer_reg_cnt)
            pipe_idx = warp_idx // Int32(CONS_PER_PIPE)
            cw = warp_idx - pipe_idx * Int32(CONS_PER_PIPE)
            pbase = smem_base_1024 + Int32(OFF_PIPES) + pipe_idx * Int32(PIPE_STRIDE)
            stage_work_idx, mbar_full, mbar_empty = self._fused_pipe_sync(pbase)
            self.consume_scaled(
                pbase,
                pbase + Int32(self._fused_smem["off_data_out"]),
                pbase + Int32(self._fused_smem["off_sf_in"]),
                pbase + Int32(self._fused_smem["off_sf_out"]),
                mbar_full, mbar_empty, tbl_vend, tbl_data, None, dst_sf_base,
                Int32(0), Int32(1), total_tiles, cw, lane_idx,
                tma_atom_st, tma_tensor_st, self.token_padding_block,
                stage_work_idx=stage_work_idx,
                pipe_idx=pipe_idx,
            )

    # -------------------------------------------------------------- producer
    @cute.jit
    def _issue_produce_tile(
        self,
        smem_sf_in_base,
        mbar_full,
        tbl_data,
        tbl_sf,
        src_sf_base,
        lane_idx,
        tma_atom,
        tDgD,
        tDsD,
        stage,
        token_tile,
        hid_grp,
        SF_PREFIX_DIFFERS: cutlass.Constexpr,
    ):
        """Issue 2D TMA data load and 1D bulk SF loads for one tile into ``stage``."""
        TOK = cutlass.const_expr(self.TILE_TOK)
        W = cutlass.const_expr(self.TILE_HID)
        SFB = cutlass.const_expr(self.SfTileBytes)
        EXPECT = cutlass.const_expr(TOK * W * self.source_element_bytes + self.SfTileXferBytes)

        hid_begin = hid_grp * Int32(W)
        data_row0 = token_tile * Int32(TOK)
        sf_row0 = data_row0
        if cutlass.const_expr(SF_PREFIX_DIFFERS and not self.source_bf16):
            owner = self.find_expert(tbl_data, data_row0)
            sf_row0 = Int32(tbl_sf[owner]) + (data_row0 - Int32(tbl_data[owner]))
            sf_row0 = cutlass.min(
                sf_row0, Int32(tbl_sf[owner + Int32(1)]) - Int32(self.SfAtomNonK)
            )

        if lane_idx == Int32(0):
            cute.arch.mbarrier_arrive_and_expect_tx(mbar_full + stage, Int32(EXPECT))
        cute.arch.sync_warp()

        if cutlass.const_expr(not self.source_bf16):
            if lane_idx == Int32(0):
                sf_src = (
                    Int64(src_sf_base)
                    + Int64(sf_row0 // Int32(self.SfAtomNonK)) * Int64(self._hidden_atoms * self.SfAtomBytes)
                    + Int64(hid_begin // Int32(self.SfAtomNonK)) * Int64(self.SfAtomBytes)
                )
                # One copy per SF atom: the atoms are padded apart in shared
                # memory, so they are not one contiguous run.
                for a in cutlass.range_constexpr(0, cutlass.const_expr(self.HidAtomsPerTile), 1):
                    tma_load_1d(
                        cute.make_ptr(
                            self.sf_dtype,
                            smem_sf_in_base + stage * Int32(SFB)
                            + Int32(a * self.SfInStride),
                            AddressSpace.smem, assumed_align=16,
                        ),
                        sf_src + Int64(a * self.SfAtomBytes),
                        mbar_full + stage,
                        Int32(self.SfAtomBytes),
                    )

        cute.copy(
            tma_atom,
            tDgD[(None, token_tile, hid_grp)],
            tDsD[(None, stage)],
            tma_bar_ptr=mbar_full + stage,
        )

    @cute.jit
    def _claim_dynamic_work(self, work_counter_ptr, lane_idx):
        work_idx = Int32(0)
        if lane_idx == Int32(0):
            work_idx = cute.arch.atomic_add(
                work_counter_ptr, Int32(1), sem="relaxed", scope="gpu"
            )
        return Int32(cute.arch.shuffle_sync(work_idx, Int32(0)))

    @cute.jit
    def produce(
        self, smem_data_base, smem_sf_in_base, mbar_full, mbar_empty,
        tbl_data, tbl_sf, src_sf_base,
        bidx, grid_dim_x, total_tiles, lane_idx,
        tma_atom=None, tma_tensor=None,
        token_padding_block: cutlass.Constexpr = None,
        row_ready: cute.Tensor = None,
        slot_state=None,
        slot_rows: cutlass.Constexpr = 0,
        *,
        work_counter_ptr=None,
        stage_work_idx=None,
        fence_async_global: cutlass.Constexpr = False,
        static_pipe_id=None,
        total_pipes: cutlass.Constexpr = 0,
    ):
        TOKPAD = cutlass.const_expr(
            self.token_padding_block if token_padding_block is None else token_padding_block
        )
        self._require_token_padding_block(TOKPAD)
        TOK = cutlass.const_expr(self.TILE_TOK)
        S = cutlass.const_expr(self.NumStages)
        SF_PREFIX_DIFFERS = cutlass.const_expr(TOKPAD != self.sf_padding_block)
        HGROUPS = cutlass.const_expr(self.hidden_groups)
        DYNAMIC = cutlass.const_expr(work_counter_ptr is not None)

        BOX_H = cutlass.const_expr(self.TmaBoxHidU32)
        sD = cute.make_tensor(
            cute.make_ptr(
                cutlass.Uint32, smem_data_base, AddressSpace.smem, assumed_align=128,
            ),
            cute.make_layout((TOK, BOX_H, S), stride=(BOX_H, 1, TOK * BOX_H)),
        )
        gD = cute.group_modes(
            cute.local_tile(tma_tensor, (TOK, BOX_H), (None, None)), 0, 2
        )
        tDsD, tDgD = cpasync.tma_partition(
            tma_atom, 0, cute.make_layout(1), cute.group_modes(sD, 0, 2), gD,
        )
        cpasync.prefetch_descriptor(tma_atom)

        if cutlass.const_expr(fence_async_global):
            # Single async-proxy visibility fence after the CTA-wide dispatch_done acquire +
            # sync_threads so generic-proxy dispatch writes are visible to TMA loads.
            cute.arch.fence_proxy("async.global")

        t = Int32(0)
        total_work = total_tiles * Int32(HGROUPS)
        if cutlass.const_expr(DYNAMIC):
            use_static = total_work <= Int32(total_pipes)
            static_work = (
                Int32(0) if cutlass.const_expr(static_pipe_id is None) else static_pipe_id
            )

            done = Int32(0)
            while done == Int32(0):
                stage = t % Int32(S)
                if t >= Int32(S):
                    cute.arch.mbarrier_wait(
                        mbar_empty + stage, ((t // Int32(S)) - Int32(1)) % Int32(2)
                    )
                work_idx = Int32(0)
                if use_static:
                    work_idx = static_work
                    static_work = static_work + Int32(total_pipes)
                else:
                    work_idx = self._claim_dynamic_work(work_counter_ptr, lane_idx)

                if work_idx >= total_work:
                    if lane_idx == Int32(0):
                        stage_work_idx[stage * Int32(2)] = Int32(-1)
                        cute.arch.mbarrier_arrive(mbar_full + stage)
                    done = Int32(1)
                else:
                    token_tile = work_idx // Int32(HGROUPS)
                    hid_grp = work_idx - token_tile * Int32(HGROUPS)
                    if lane_idx == Int32(0):
                        stage_work_idx[stage * Int32(2)] = token_tile
                        stage_work_idx[stage * Int32(2) + Int32(1)] = hid_grp
                    self._issue_produce_tile(
                        smem_sf_in_base, mbar_full, tbl_data, tbl_sf, src_sf_base,
                        lane_idx, tma_atom, tDgD, tDsD, stage, token_tile, hid_grp,
                        SF_PREFIX_DIFFERS,
                    )
                    t = t + Int32(1)
        else:
            work_idx = Int32(bidx)
            while work_idx < total_work:
                stage = t % Int32(S)
                token_tile = work_idx // Int32(HGROUPS)
                hid_grp = work_idx % Int32(HGROUPS)
                if cutlass.const_expr(row_ready is not None):
                    if lane_idx == Int32(0):
                        while cute.arch.load(row_ready.iterator + Int32(1) + token_tile, Int32, sem="acquire", scope="gpu") == Int32(0):
                            nanosleep(64)
                    cute.arch.sync_warp()
                    cute.arch.fence_proxy("async.global")
                if cutlass.const_expr(slot_state is not None):
                    slots, prefix, valid_end = slot_state
                    data_row0 = token_tile * Int32(TOK)
                    if lane_idx == Int32(0):
                        expert = self.find_expert(tbl_data, data_row0)
                        slot = (data_row0 - tbl_data[expert]) // Int32(slot_rows)
                        goal = cutlass.min(Int32(slot_rows), valid_end[expert] - tbl_data[expert] - slot * Int32(slot_rows))
                        while cute.arch.load(slots + prefix[expert] + slot, Int32, sem="acquire", scope="gpu") < goal:
                            nanosleep(64)
                    cute.arch.sync_warp()
                    cute.arch.fence_proxy("async.global")
                if t >= Int32(S):
                    cute.arch.mbarrier_wait(
                        mbar_empty + stage, ((t // Int32(S)) - Int32(1)) % Int32(2)
                    )
                self._issue_produce_tile(
                    smem_sf_in_base, mbar_full, tbl_data, tbl_sf, src_sf_base,
                    lane_idx, tma_atom, tDgD, tDsD, stage, token_tile, hid_grp,
                    SF_PREFIX_DIFFERS,
                )
                t = t + Int32(1)
                work_idx = work_idx + grid_dim_x

    # ------------------------------------------------- consumer (scaled cvt)
    @cute.jit
    def _tile_sf_meta(
        self,
        tbl_vend,
        tbl_data,
        tbl_sf,
        token_tile,
        SF_PREFIX_DIFFERS: cutlass.Constexpr,
    ):
        """Resolve valid row count and per-expert SF atom coordinates for ``token_tile``."""
        TOK = cutlass.const_expr(self.TILE_TOK)
        data_row0 = token_tile * Int32(TOK)
        owner = self.find_expert(tbl_data, data_row0)
        valid_rows = cutlass.min(Int32(TOK), Int32(tbl_vend[owner]) - data_row0)

        # Destination SF is concatenated by expert, with token atoms
        # contiguous inside each hidden atom.
        _tbl_sf = tbl_data if cutlass.const_expr(tbl_sf is None) else tbl_sf
        expert_sf_base = Int32(_tbl_sf[owner])
        sf_expert_token_atom = expert_sf_base // Int32(TOK)
        sf_token_atom = (data_row0 - Int32(tbl_data[owner])) // Int32(TOK)
        sf_token_atoms = (Int32(_tbl_sf[owner + Int32(1)]) - expert_sf_base) // Int32(TOK)
        sf_live = Int32(1)
        if cutlass.const_expr(SF_PREFIX_DIFFERS):
            sf_live = cutlass.min(Int32(1), cutlass.max(Int32(0), valid_rows))
        return valid_rows, sf_expert_token_atom, sf_token_atom, sf_token_atoms, sf_live

    @cute.jit
    def _store_requant_tile(
        self,
        data_out_cur,
        sfout,
        dst_sf_base,
        mbar_empty,
        stage,
        token_tile,
        hid_grp,
        sf_expert_token_atom,
        sf_token_atom,
        sf_token_atoms,
        sf_live,
        cw,
        lane_idx,
        tma_atom_st,
        k_major_smem_layout,
        gDo,
        tDsDo,
        tDgDo,
        *,
        pipe_idx=None,
        single_arrive_empty: cutlass.Constexpr = False,
        direct_dst=None,
        tb=None,
        seg=None,
    ):
        """Fence SMEM, issue TMA data + 1D bulk SF stores for one tile, and release its input stage."""
        S_OUT = cutlass.const_expr(self.NumOutStages)
        HATOMS = cutlass.const_expr(self.HidAtomsPerTile)

        # Cross-proxy ordering, and it is NOT optional.  The consumer warps
        # wrote this tile's SMEM through the generic proxy; the store below
        # reads it through the async proxy.  Without this fence the store may
        # observe stale bytes, and the kernel becomes nondeterministic: the
        # same input yields different outputs from run to run.
        cute.arch.fence_proxy("async.shared", space="cta")
        self._consumer_barrier(pipe_idx)

        if cutlass.const_expr(self.dst_k_major and single_arrive_empty):
            if cw == Int32(0) and lane_idx == Int32(0):
                cute.arch.mbarrier_arrive(mbar_empty + stage)

        # The whole tile goes out, padding rows included; those were
        # neutralised to zero in shared memory, which is what the pool
        # expects to find there.
        if cutlass.const_expr(direct_dst is not None):
            # The ablation keeps the producer and arithmetic identical to the TMA-store path.
            self._drain_kmajor_direct(
                data_out_cur,
                sfout,
                direct_dst,
                dst_sf_base,
                token_tile * Int32(self.TILE_TOK),
                hid_grp * Int32(self.TILE_HID),
                sf_expert_token_atom,
                sf_token_atom,
                sf_token_atoms,
                tb,
                seg,
                lane_idx,
            )
        elif cutlass.const_expr(self.dst_k_major):
            if cw == Int32(0):
                if cutlass.const_expr(tDsDo is None):
                    sDoT_stage = cute.make_tensor(
                        cute.make_ptr(
                            cutlass.Uint8,
                            data_out_cur,
                            AddressSpace.smem,
                            assumed_align=1024,
                        ),
                        k_major_smem_layout,
                    )
                    tDsDo_stage, tDgDo_stage = cpasync.tma_partition(
                        tma_atom_st,
                        0,
                        cute.make_layout(1),
                        cute.group_modes(sDoT_stage, 0, 2),
                        gDo,
                    )
                    cute.copy(
                        tma_atom_st,
                        tDsDo_stage,
                        tDgDo_stage[(None, hid_grp, token_tile)],
                    )
                else:
                    cute.copy(
                        tma_atom_st,
                        tDsDo,
                        tDgDo[(None, hid_grp, token_tile)],
                    )
        else:
            if cw == Int32(0):
                cute.copy(
                    tma_atom_st,
                    tDsDo[(None, stage)],
                    tDgDo[(None, token_tile, hid_grp)],
                )

        if (
            cutlass.const_expr(direct_dst is None)
            and cw == Int32(0)
            and lane_idx >= Int32(16)
            and lane_idx < Int32(16) + Int32(HATOMS) * sf_live
        ):
            atom = lane_idx - Int32(16)
            cp_async_bulk_s2g(
                Int64(dst_sf_base)
                + (
                    Int64(sf_expert_token_atom) * Int64(self._hidden_atoms)
                    + (Int64(hid_grp * Int32(HATOMS)) + Int64(atom))
                    * Int64(sf_token_atoms)
                    + Int64(sf_token_atom)
                )
                * Int64(self.SfAtomBytes),
                cute.make_ptr(
                    self.sf_dtype,
                    sfout + atom * Int32(self.SfOutStride),
                    AddressSpace.smem,
                    assumed_align=16,
                ),
                Int32(self.SfAtomBytes),
            )

        # Only consumer warp 0 issues async stores.  Its wait followed by
        # the CTA barrier makes completion visible to every consumer before
        # either the output buffer or the producer stage is reused.
        if cutlass.const_expr(direct_dst is None) and cw == Int32(0):
            cute.arch.cp_async_bulk_commit_group()
        if cutlass.const_expr(self.dst_k_major):
            # K-major has a separate output tile: release the input stage
            # while its async store drains, overlapping the next TMA load.
            if cutlass.const_expr(not single_arrive_empty):
                if lane_idx == Int32(0):
                    cute.arch.mbarrier_arrive(mbar_empty + stage)
            if cutlass.const_expr(direct_dst is None) and cw == Int32(0):
                cute.arch.cp_async_bulk_wait_group(S_OUT - 1, read=True)
            self._consumer_barrier(pipe_idx)
        else:
            # Row-major stores directly from the input stage, so it cannot
            # be released until the async store has finished reading it.
            if cutlass.const_expr(direct_dst is None) and cw == Int32(0):
                cute.arch.cp_async_bulk_wait_group(0, read=True)
            self._consumer_barrier(pipe_idx)
            if lane_idx == Int32(0):
                cute.arch.mbarrier_arrive(mbar_empty + stage)

    @cute.jit
    def consume_scaled(
        self, smem_data_base, smem_data_out_base, smem_sf_in_base,
        smem_sf_out_base, mbar_full, mbar_empty,
        tbl_vend, tbl_data, tbl_sf, dst_sf_base,
        bidx, grid_dim_x, total_tiles, cw, lane_idx,
        tma_atom_st=None, tma_tensor_st=None,
        token_padding_block: cutlass.Constexpr = None,
        direct_dst=None,
        *,
        stage_work_idx=None,
        pipe_idx=None,
    ):
        """The single-pass all-BF16 consumer, shared by every target."""
        TOKPAD = cutlass.const_expr(
            self.token_padding_block if token_padding_block is None else token_padding_block
        )
        self._require_token_padding_block(TOKPAD)
        TOK = cutlass.const_expr(self.TILE_TOK)
        W = cutlass.const_expr(self.TILE_HID)
        S = cutlass.const_expr(self.NumStages)
        S_OUT = cutlass.const_expr(self.NumOutStages)
        SFB = cutlass.const_expr(self.SfTileBytes)
        SFB_OUT = cutlass.const_expr(self.smem_sf_out_bytes)
        NB = cutlass.const_expr(self.TokensPerBlock)
        SF_PREFIX_DIFFERS = cutlass.const_expr(TOKPAD != self.sf_padding_block)
        C = cutlass.const_expr(self.ColsPerLane)     # hidden columns per lane
        SEGW = cutlass.const_expr(32 * C)            # columns per consumer segment
        DYNAMIC = cutlass.const_expr(stage_work_idx is not None)

        tb = cw // Int32(self.HidSegs)
        seg = cw % Int32(self.HidSegs)

        LW = cutlass.const_expr(self.sp_lw)
        ldsw = cute.make_copy_atom(
            cute.nvgpu.CopyUniversalOp(), cutlass.Int32, num_bits_per_copy=LW * self.source_element_bytes * 8
        )
        data_lane_off = tb * Int32(NB * W) + seg * Int32(SEGW) + lane_idx * Int32(LW)

        hb0 = seg * Int32(C) + (lane_idx * Int32(LW)) // Int32(32)
        sf_lane_off = tb * Int32(4)

        k_major_smem_layout = None
        tDsDo = None
        tDgDo = None
        if cutlass.const_expr(self.dst_k_major):
            k_major_smem_layout = self._k_major_tma_smem_layout()
            gDo = cute.group_modes(
                cute.local_tile(tma_tensor_st, (W, TOK), (None, None)), 0, 2
            )
            if cutlass.const_expr(S_OUT == 1):
                sDoT = cute.make_tensor(
                    cute.make_ptr(
                        cutlass.Uint8,
                        smem_data_out_base,
                        AddressSpace.smem,
                        assumed_align=128,
                    ),
                    k_major_smem_layout,
                )
                tDsDo, tDgDo = cpasync.tma_partition(
                    tma_atom_st,
                    0,
                    cute.make_layout(1),
                    cute.group_modes(sDoT, 0, 2),
                    gDo,
                )
            cpasync.prefetch_descriptor(tma_atom_st)
        else:
            BOX_HS = cutlass.const_expr(self.TmaBoxHidU32)
            sDo = cute.make_tensor(
                cute.make_ptr(
                    cutlass.Uint32, smem_data_base, AddressSpace.smem, assumed_align=128,
                ),
                cute.make_layout((TOK, BOX_HS, S), stride=(BOX_HS, 1, TOK * BOX_HS)),
            )
            gDo = cute.group_modes(
                cute.local_tile(tma_tensor_st, (TOK, BOX_HS), (None, None)), 0, 2
            )
            tDsDo, tDgDo = cpasync.tma_partition(
                tma_atom_st, 0, cute.make_layout(1), cute.group_modes(sDo, 0, 2), gDo,
            )
            cpasync.prefetch_descriptor(tma_atom_st)

        if cutlass.const_expr(DYNAMIC):
            t = Int32(0)
            done = Int32(0)
            while done == Int32(0):
                in_stage = t % Int32(S)
                cute.arch.mbarrier_wait(
                    mbar_full + in_stage, (t // Int32(S)) % Int32(2)
                )
                token_tile = Int32(stage_work_idx[in_stage * Int32(2)])
                if token_tile < Int32(0):
                    done = Int32(1)
                else:
                    hid_grp = Int32(stage_work_idx[in_stage * Int32(2) + Int32(1)])
                    valid_rows, sf_expert_token_atom, sf_token_atom, sf_token_atoms, sf_live = (
                        self._tile_sf_meta(tbl_vend, tbl_data, tbl_sf, token_tile, SF_PREFIX_DIFFERS)
                    )
                    out_stage = t % Int32(S_OUT) if cutlass.const_expr(S_OUT > 1) else Int32(0)
                    stage_data = (
                        smem_data_base + (in_stage * Int32(TOK * W) + data_lane_off) * self.source_element_bytes
                    )
                    stage_sf = None
                    if cutlass.const_expr(not self.source_bf16):
                        stage_sf = smem_sf_in_base + in_stage * Int32(SFB) + sf_lane_off
                    stage_data_out = (
                        smem_data_out_base + out_stage * Int32(TOK * W)
                        if cutlass.const_expr(self.dst_k_major and S_OUT > 1)
                        else smem_data_out_base
                    )
                    sfout = (
                        smem_sf_out_base + out_stage * Int32(SFB_OUT)
                        if cutlass.const_expr(S_OUT > 1)
                        else smem_sf_out_base
                    )
                    self._sp_tile_body(
                        stage_data, stage_sf, sfout, stage_data_out,
                        ldsw, hb0, seg, tb, lane_idx, valid_rows,
                    )
                    self._store_requant_tile(
                        stage_data_out, sfout, dst_sf_base, mbar_empty, in_stage,
                        token_tile, hid_grp,
                        sf_expert_token_atom, sf_token_atom, sf_token_atoms, sf_live,
                        cw, lane_idx, tma_atom_st, k_major_smem_layout, gDo, tDsDo, tDgDo,
                        pipe_idx=pipe_idx, single_arrive_empty=True,
                    )
                    t = t + Int32(1)
            if cw == Int32(0) and t > Int32(0):
                cute.arch.cp_async_bulk_wait_group(0)
        else:
            # Preserve this control-flow shape (`running`, `work_idx < 0`, `gw`, `ob`):
            # `consume_scaled` is inlined into the CTA-Sp megakernel, where altering the
            # loop structure shifts ptxas register allocation and whole-kernel scheduling.
            t = Int32(0)
            work_idx = Int32(bidx)
            tile_lo = Int32(0)
            tile_hi = total_tiles
            work_base = tile_lo * Int32(self.hidden_groups)
            total_work = (tile_hi - tile_lo) * Int32(self.hidden_groups)
            running = work_idx < total_work
            while running:
              stage = t % Int32(S)
              if work_idx < Int32(0):
                running = cutlass.Boolean(False)
              else:
                gw = work_idx + work_base
                token_tile = gw // Int32(self.hidden_groups)
                hid_grp = work_idx % Int32(self.hidden_groups)
                valid_rows, sf_expert_token_atom, sf_token_atom, sf_token_atoms, sf_live = (
                    self._tile_sf_meta(tbl_vend, tbl_data, tbl_sf, token_tile, SF_PREFIX_DIFFERS)
                )
                cute.arch.mbarrier_wait(
                    mbar_full + stage, (t // Int32(S)) % Int32(2)
                )
                stage_data = (
                    smem_data_base + (stage * Int32(TOK * W) + data_lane_off) * self.source_element_bytes
                )
                stage_sf = None
                if cutlass.const_expr(not self.source_bf16):
                    stage_sf = smem_sf_in_base + stage * Int32(SFB) + sf_lane_off
                ob = Int32(0)
                sfout = smem_sf_out_base + ob * Int32(((self.smem_sf_out_bytes + 127) // 128) * 128)
                data_out_cur = None
                if cutlass.const_expr(self.dst_k_major):
                    data_out_cur = smem_data_out_base + ob * Int32(TOK * W)

                self._sp_tile_body(
                    stage_data, stage_sf, sfout, data_out_cur,
                    ldsw, hb0, seg, tb, lane_idx, valid_rows,
                )
                self._store_requant_tile(
                    data_out_cur, sfout, dst_sf_base, mbar_empty, stage,
                    token_tile, hid_grp,
                    sf_expert_token_atom, sf_token_atom, sf_token_atoms, sf_live,
                    cw, lane_idx, tma_atom_st, k_major_smem_layout, gDo, tDsDo, tDgDo,
                    direct_dst=direct_dst, tb=tb, seg=seg,
                )
                t = t + Int32(1)
                work_idx = work_idx + grid_dim_x
                running = work_idx < total_work

    # ------------------------------- one block of a caller's tile, in place
    @cute.jit
    def fused_col_quant_block(
        self, tile, sf_atom, *, valid_rows, block_in_tile, lane, tile_barrier
    ) -> None:
        """Requantise this thread's share of one block (this warp's 32 rows) of one 128 x 128 tile held in
        shared memory, in place.

        ``tile``           Int32: shared-memory address of a 128 x 128 FP8 tile, aligned to
                           ``KMajorTileAlignment``. On entry byte (row r, column c) is at ``128 r + c``.
        ``sf_atom``        Int32: shared-memory address of the tile's 512-byte scale atom, 16-aligned. On
                           entry the row scales of the tile.
        ``valid_rows``     Int32: 0..128; rows at and behind it are requantised as zero.
        ``block_in_tile``  Int32: 0..3, this warp's 32 rows.
        ``lane``           Int32: 0..31.
        ``tile_barrier``   a named barrier (``pipeline.NamedBarrier``) whose threads are exactly the 128
                           threads that make this call for the tile.

        The caller has loaded the tile and the atom and this thread has waited for the loads; the instance
        is K-major. The tile's 128 threads call this once each, with ``block_in_tile`` their warp among the
        four and the same other arguments; they reach the call without waiting for one another, and none of
        them is waiting on ``tile_barrier`` when they do. No other thread reads or writes the tile or the
        atom from this thread's wait for the loads until every one of the 128 has returned.

        Shared memory is touched only inside the tile's 16,384 bytes and the atom's 512 bytes, through the
        generic proxy. The thread first writes the masks of its rows at and behind ``valid_rows`` (its own
        data words, and scale bytes that only lanes of its warp read and that each of them writes with the
        same value in front of its read) and reads its 4 bytes of each of its 32 rows and each row's scale
        byte. It then takes ``tile_barrier`` once and writes its 4 scale bytes and 8 x 16 data bytes, also
        for a block without a valid row: no thread writes a result over a byte that another thread has yet
        to read. Its last statement is the proxy fence behind those writes.

        When all 128 threads have returned, the tile holds the requantised tile in the layout of
        ``fused_col_quant_tile_smem_layout`` and the atom its column scales, the byte of column c and
        32-row block tb at ``(c % 32) * 16 + (c // 32) * 4 + tb``; every byte of both was written exactly
        once behind the barrier. There is no other barrier, no bulk operation and no access to global
        memory. The bytes are those ``consume_scaled`` stages for the same tile.
        """
        W = cutlass.const_expr(self.SfAtomNonK)  # 128: the tile is one scale atom wide
        C = cutlass.const_expr(self.SfAtomNonK // 32)  # 4 columns per lane
        LW = cutlass.const_expr(self.sp_lw)  # 4: the lane's columns are one sub-tile
        ldsw = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), cutlass.Int32, num_bits_per_copy=LW * 8)
        # The lane's offsets, as consume_scaled forms them for a tile of its own width.
        stage_data = tile + block_in_tile * Int32(self.TokensPerBlock * W) + lane * Int32(LW)
        hb0 = (lane * Int32(LW)) // Int32(32)
        stage_sf = sf_atom + block_in_tile * Int32(4)
        # In place: the staging of the results is the atom and the tile themselves. Segment 0, and the
        # caller's tile: its row stride and columns per lane.
        self._sp_tile_body(
            stage_data, stage_sf, sf_atom, tile, ldsw, hb0, Int32(0), block_in_tile, lane, valid_rows,
            tile_barrier, W, C,
        )
        # The results are generic writes into the tile and the atom; the bulk stores that read them, and
        # the next loads into them, are asynchronous.
        cute.arch.fence_proxy("async.shared", space="cta")

    # ------------- the tile body of consume_scaled and fused_col_quant_block
    @cute.jit
    def _drain_kmajor_direct(
        self, data_smem, sf_smem, dst, sf_dst, row0, hid0, sf_expert, sf_tile, sf_tiles, tb, seg, lane,
    ):
        atom = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), Int32, num_bits_per_copy=128)
        layout = cute.make_layout((4,))
        for part in cutlass.range_constexpr(self.ColsPerLane):
            col = seg * Int32(32 * self.ColsPerLane) + lane + Int32(part * 32)
            for half in cutlass.range_constexpr(2):
                tok = tb * Int32(32) + Int32(half * 16)
                linear = col * Int32(self.TILE_TOK) + tok
                source = data_smem + (linear ^ ((linear & Int32(0x380)) >> Int32(3)))
                target = dst.iterator.toint() + Int64(hid0 + col) * Int64(dst.shape[0]) + Int64(row0 + tok)
                regs = cute.make_rmem_tensor((4,), Int32)
                cute.copy(
                    atom, cute.make_tensor(cute.make_ptr(Int32, source, AddressSpace.smem, assumed_align=16), layout),
                    regs,
                )
                cute.copy(
                    atom, regs,
                    cute.make_tensor(cute.make_ptr(Int32, target, AddressSpace.gmem, assumed_align=16), layout),
                )
            sf_byte = col % Int32(32) * Int32(16) + (col % Int32(128)) // Int32(32) * Int32(4) + tb
            src = cute.make_ptr(Uint8, sf_smem + col // Int32(128) * Int32(self.SfOutStride) + sf_byte, AddressSpace.smem)
            sf_atom = (
                Int64(sf_expert) * Int64(self._hidden_atoms)
                + Int64((hid0 + col) // Int32(128)) * Int64(sf_tiles) + Int64(sf_tile)
            )
            target_sf = cute.make_ptr(Uint8, sf_dst + sf_atom * Int64(self.SfAtomBytes) + Int64(sf_byte), AddressSpace.gmem)
            cute.make_tensor(target_sf, cute.make_layout((1,)))[0] = cute.make_tensor(src, cute.make_layout((1,)))[0]

    @cute.jit
    def _sp_tile_body(
        self,
        stage_data,
        stage_sf_base,
        sfout,
        smem_data_out_base,
        ldsw,
        hb0,
        seg,
        tb,
        lane_idx,
        valid_rows,
        tile_barrier=None,  # named barrier of the tile's threads when the staging is the input tile itself
        tile_hid: cutlass.Constexpr = None,  # row stride of the input tile; None = the instance's own
        cols_per_lane: cutlass.Constexpr = None,  # columns per lane of the input tile; None = the instance's own
    ):
        """The single-pass arithmetic for one lane's share of one tile."""
        TOK = cutlass.const_expr(self.TILE_TOK)
        W = cutlass.const_expr(self.TILE_HID if tile_hid is None else tile_hid)
        NB = cutlass.const_expr(self.TokensPerBlock)
        C = cutlass.const_expr(self.ColsPerLane if cols_per_lane is None else cols_per_lane)
        LW = cutlass.const_expr(min(self.SP_LW, C))
        NWc = cutlass.const_expr(LW // 4)   # 4-byte words per sub-tile row
        NPc = cutlass.const_expr(LW // 2)   # BF16x2 registers per sub-tile row
        NCH = cutlass.const_expr(C // LW)   # sub-tiles per lane per tile
        SEGW = cutlass.const_expr(32 * C)   # columns per consumer segment
        QT = self.quant_dtype

        # Dead rows ARE reachable: token_padding_block constrains an expert's
        # PADDED extent, not its valid count, so counts like 127,127,127 leave a
        # padded tail in every expert's last tile.  Neutralising them here needs
        # no barrier: a consumer thread only reads the bytes it just wrote.
        src_width = cutlass.const_expr(LW * self.source_element_bytes)
        src_words = cutlass.const_expr(src_width // 4)
        src_stride = cutlass.const_expr(W * self.source_element_bytes)
        zeros = cute.make_rmem_tensor((src_words,), cutlass.Int32)
        for w in cutlass.range_constexpr(src_words):
            zeros[w] = Int32(0)

        for ch in cutlass.range_constexpr(0, NCH, 1):
            base = stage_data + Int32(ch * 32 * src_width)
            sfb = None
            if cutlass.const_expr(not self.source_bf16):
                hbc = hb0 + Int32(ch * LW)
                sfb = stage_sf_base + (hbc // Int32(4)) * Int32(self.SfInStride) + hbc % Int32(4)

            dead_tt = cutlass.min(Int32(NB), cutlass.max(Int32(0), valid_rows - tb * Int32(NB)))
            while dead_tt < Int32(NB):
                self._store_words(base + dead_tt * Int32(src_stride), ldsw, zeros, src_words, src_width)
                if cutlass.const_expr(not self.source_bf16):
                    # A zero payload with an uninitialized (possibly NaN) scale need not decode to zero.
                    sf_t = cute.make_tensor(
                        cute.make_ptr(cutlass.Uint8, sfb + dead_tt * Int32(16), AddressSpace.smem, assumed_align=1),
                        cute.make_layout((1,)),
                    )
                    sf_t[0] = Uint8(127)
                dead_tt = dead_tt + Int32(1)

            # Both source formats converge on BF16x2 registers. The column scale
            # and final K-major store are shared, including all padded rows.
            d = [[None] * NPc for _ in range(NB)]
            acc = [Int32(0)] * NPc
            for tt in cutlass.range_constexpr(0, NB, 1):
                words = self._load_words(base + Int32(tt * src_stride), ldsw, src_words, src_width)
                if cutlass.const_expr(self.source_bf16):
                    for k in cutlass.range_constexpr(NPc):
                        d[tt][k] = Int32(words[k])
                else:
                    raw_sf = self._src_scale_raw(sfb + Int32(tt * 16))
                    s16 = raw_sf | (raw_sf << Int32(8))
                    for w in cutlass.range_constexpr(NWc):
                        qw = Int32(words[w])
                        d[tt][2 * w] = cvt_scaled_up_bf16x2(qw, s16, 0, QT)
                        d[tt][2 * w + 1] = cvt_scaled_up_bf16x2(qw, s16, 1, QT)
                for k in cutlass.range_constexpr(NPc):
                    acc[k] = max_xorsign_abs_bf16x2(acc[k], d[tt][k], propagate_nan=self.source_bf16)

            # max.xorsign.abs leaves junk in every sign bit.
            raws = [None] * LW
            for k in cutlass.range_constexpr(0, NPc, 1):
                a = acc[k] & Int32(0x7FFF7FFF)
                raws[2 * k] = e8m0_raw_from_bf16(a & Int32(0xFFFF), self._data_limit_exponent)
                raws[2 * k + 1] = e8m0_raw_from_bf16(
                    (a >> Int32(16)) & Int32(0xFFFF), self._data_limit_exponent
                )
            scs = raws
            if cutlass.const_expr(self.scaled_cvt):
                invs = None
            else:
                # The portable down-convert scales by an exact FP32 reciprocal
                # instead of handing an E8M0 byte to the hardware.
                invs = [
                    bits_f32(
                        cutlass.max(
                            (Int32(254) - raws[j]) << Int32(23), Int32(0x400000)
                        )
                    )
                    for j in range(LW)
                ]

            if cutlass.const_expr(tile_barrier is not None):
                # In place: the results go where the tile's other threads read their input (the transposed
                # bytes of the tile and of the atom), so every thread of the tile finishes its scan first.
                # The in-place tile is one sub-tile per lane wide (fused_col_quant_block), so this is the
                # lane's one scan: a second sub-tile would be scanned behind the first one's writes.
                tile_barrier.arrive_and_wait()

            col0 = seg * Int32(SEGW) + Int32(ch * 32 * LW) + lane_idx * Int32(LW)
            for j in cutlass.range_constexpr(0, LW, 1):
                col = col0 + Int32(j)
                off = (
                    sfout
                    + (col // Int32(128)) * Int32(self.SfOutStride)
                    + (col % Int32(32)) * Int32(16)
                    + ((col % Int32(128)) // Int32(32)) * Int32(4)
                    + tb
                )
                out_t = cute.make_tensor(
                    cute.make_ptr(cutlass.Uint8, off, AddressSpace.smem, assumed_align=1),
                    cute.make_layout((1,)),
                )
                out_t[0] = Uint8(raws[j])

            if cutlass.const_expr(self.dst_k_major):
                for tt in cutlass.range_constexpr(0, NB, 16):
                    # Keep the two-token result column-major and stage it
                    # directly.  The previous implementation first stored
                    # out0/out1 back to row-major SMEM and then reread every
                    # byte in a separate transpose pass.
                    rot = (lane_idx >> Int32(1)) & Int32(3)
                    swap_adjacent = (rot & Int32(1)) != Int32(0)
                    swap_halves = (rot & Int32(2)) != Int32(0)
                    adjacent_rotated = [
                        cute.make_rmem_tensor((4,), cutlass.Int32)
                        for _ in range(LW)
                    ]

                    # Produce only two token pairs at a time and immediately
                    # combine them into one four-token word.  This avoids
                    # keeping all eight pair tensors live until a later pass.
                    for q in cutlass.range_constexpr(0, 4, 1):
                        pair0 = self._requant_token_pair_kmajor(
                            d[tt + 4 * q],
                            d[tt + 4 * q + 1],
                            scs,
                            invs,
                            NPc,
                            NWc,
                            LW,
                        )
                        pair1 = self._requant_token_pair_kmajor(
                            d[tt + 4 * q + 2],
                            d[tt + 4 * q + 3],
                            scs,
                            invs,
                            NPc,
                            NWc,
                            LW,
                        )
                        packed = [None] * LW
                        for j in cutlass.range_constexpr(0, LW, 1):
                            packed[j] = Int32(
                                cute.arch.prmt(
                                    pair0[j],
                                    pair1[j],
                                    Int32(0x5410),
                                )
                            )
                        for j in cutlass.range_constexpr(0, LW, 1):
                            adjacent_rotated[j][q] = Int32(
                                arith.select(
                                    swap_adjacent.ir_value(),
                                    packed[j ^ 1].ir_value(),
                                    packed[j].ir_value(),
                                )
                            )

                    token = tb * Int32(NB) + Int32(tt)
                    # The adjacent-column exchange above applies rot bit 0.
                    # This final exchange applies rot bit 1, preserving the
                    # same XOR-rotated store order with one select per word.
                    for phase in cutlass.range_constexpr(0, LW, 1):
                        j_rot = Int32(phase) ^ rot
                        token_words = cute.make_rmem_tensor(
                            (4,), cutlass.Int32
                        )
                        for q in cutlass.range_constexpr(0, 4, 1):
                            token_words[q] = Int32(
                                arith.select(
                                    swap_halves.ir_value(),
                                    Int32(
                                        adjacent_rotated[phase ^ 2][q]
                                    ).ir_value(),
                                    Int32(
                                        adjacent_rotated[phase][q]
                                    ).ir_value(),
                                )
                            )
                        self._store_kmajor_token_16(
                            smem_data_out_base,
                            col0 + j_rot,
                            token,
                            token_words,
                        )
            else:
                for tt in cutlass.range_constexpr(0, NB, 2):
                    out0, out1 = self._requant_token_pair(
                        d[tt], d[tt + 1], scs, invs, NPc, NWc
                    )
                    self._store_words(base + Int32(tt * W), ldsw, out0, NWc, LW)
                    self._store_words(
                        base + Int32((tt + 1) * W), ldsw, out1, NWc, LW
                    )

    def _requant_token_pair_kmajor(self, d0, d1, scs, invs, NPc, NWc, LW):
        """Return one packed token pair per hidden column for K-major staging."""
        QT = self.quant_dtype
        pairs = cute.make_rmem_tensor((LW,), cutlass.Int32)
        if cutlass.const_expr(self.scaled_cvt):
            for k in range(0, NPc, 1):
                lo = Int32(cute.arch.prmt(d0[k], d1[k], Int32(0x5410)))
                hi = Int32(cute.arch.prmt(d0[k], d1[k], Int32(0x7632)))
                pairs[2 * k] = cvt_scaled_dn_fp8x2(lo, scs[2 * k], QT)
                pairs[2 * k + 1] = cvt_scaled_dn_fp8x2(
                    hi, scs[2 * k + 1], QT
                )
        else:
            for w in range(0, NWc, 1):
                k0 = 2 * w
                k1 = 2 * w + 1
                p00 = cvt_dn_fp8x2_portable(
                    d0[k0], invs[2 * k0], invs[2 * k0 + 1], QT
                )
                p01 = cvt_dn_fp8x2_portable(
                    d0[k1], invs[2 * k1], invs[2 * k1 + 1], QT
                )
                p10 = cvt_dn_fp8x2_portable(
                    d1[k0], invs[2 * k0], invs[2 * k0 + 1], QT
                )
                p11 = cvt_dn_fp8x2_portable(
                    d1[k1], invs[2 * k1], invs[2 * k1 + 1], QT
                )
                pair01 = Int32(cute.arch.prmt(p00, p10, Int32(0x5140)))
                pair23 = Int32(cute.arch.prmt(p01, p11, Int32(0x5140)))
                pairs[4 * w] = pair01 & Int32(0xFFFF)
                pairs[4 * w + 1] = (pair01 >> Int32(16)) & Int32(0xFFFF)
                pairs[4 * w + 2] = pair23 & Int32(0xFFFF)
                pairs[4 * w + 3] = (pair23 >> Int32(16)) & Int32(0xFFFF)
        return pairs

    @cute.jit
    def _store_kmajor_token_16(
        self, smem_data_out_base, col, token, token_words
    ):
        """Store 16 adjacent tokens with one 128-bit R2S copy."""
        linear = col * Int32(self.TILE_TOK) + token
        offset = linear ^ ((linear & Int32(0x380)) >> Int32(3))
        st128 = cute.make_copy_atom(
            cute.nvgpu.CopyUniversalOp(),
            cutlass.Int32,
            num_bits_per_copy=128,
        )
        dst = cute.make_tensor(
            cute.make_ptr(
                cutlass.Int32,
                smem_data_out_base + offset,
                AddressSpace.smem,
                assumed_align=16,
            ),
            cute.make_layout((4,)),
        )
        cute.copy(st128, token_words, dst)

    def _requant_token_pair(self, d0, d1, scs, invs, NPc, NWc):
        """Requantise one lane's two consecutive tokens for row-major output.

        ``d0``/``d1`` are lists of NPc Int32, each a token-major BF16x2: register
        ``k`` is hidden columns ``(2k, 2k+1)`` of one token.  ``out0``/``out1``
        come back as NWc packed FP8 words per token, in the byte order
        ``_load_words`` read, so ``_store_words`` can put them straight back.
        ``scs[j]`` is column ``j``'s output E8M0 raw byte and ``invs[j]`` its
        exact FP32 reciprocal; each arm reads only the one it needs.

        Deliberately NOT ``@cute.jit``: it has to inline into the caller's trace.
        A jitted callee would fail to marshal the Python lists and would change
        the emitted IR.

        The transpose belongs inside this function: it is not a layout
        preference but a consequence of ``scaled::n1`` taking a single scale for
        both halves, which forces the two elements to share a hidden column
        while SMEM is token-major.
        """
        QT = self.quant_dtype
        if cutlass.const_expr(self.scaled_cvt):
            # Allocate the rmem tensors AFTER the cvt chain: the allocation
            # order reaches the IR, so moving them changes the emitted code.
            o = [None] * (2 * NPc)
            # token-major -> column-major: o[j] = (col j of t0, t1)
            for k in range(0, NPc, 1):
                lo = Int32(cute.arch.prmt(d0[k], d1[k], Int32(0x5410)))
                hi = Int32(cute.arch.prmt(d0[k], d1[k], Int32(0x7632)))
                o[2 * k] = cvt_scaled_dn_fp8x2(lo, scs[2 * k], QT)
                o[2 * k + 1] = cvt_scaled_dn_fp8x2(hi, scs[2 * k + 1], QT)

            # column-major -> token-major, one 4-byte word per token/w
            out0 = cute.make_rmem_tensor((NWc,), cutlass.Int32)
            out1 = cute.make_rmem_tensor((NWc,), cutlass.Int32)
            for w in range(0, NWc, 1):
                b = 4 * w
                m01 = (o[b] & Int32(0xFFFF)) | (o[b + 1] << Int32(16))
                m23 = (o[b + 2] & Int32(0xFFFF)) | (o[b + 3] << Int32(16))
                out0[w] = Int32(cute.arch.prmt(m01, m23, Int32(0x6420)))
                out1[w] = Int32(cute.arch.prmt(m01, m23, Int32(0x7531)))
        else:
            # Word w is columns 4w..4w+3; d[2w] is (4w, 4w+1) and d[2w+1] is
            # (4w+2, 4w+3), and each helper returns byte 0 = its low column, so
            # the OR below reproduces the byte order _load_words saw.
            out0 = cute.make_rmem_tensor((NWc,), cutlass.Int32)
            out1 = cute.make_rmem_tensor((NWc,), cutlass.Int32)
            for w in range(0, NWc, 1):
                k0 = 2 * w
                k1 = 2 * w + 1
                p00 = cvt_dn_fp8x2_portable(d0[k0], invs[2 * k0], invs[2 * k0 + 1], QT)
                p01 = cvt_dn_fp8x2_portable(d0[k1], invs[2 * k1], invs[2 * k1 + 1], QT)
                p10 = cvt_dn_fp8x2_portable(d1[k0], invs[2 * k0], invs[2 * k0 + 1], QT)
                p11 = cvt_dn_fp8x2_portable(d1[k1], invs[2 * k1], invs[2 * k1 + 1], QT)
                out0[w] = (p00 & Int32(0xFFFF)) | (p01 << Int32(16))
                out1[w] = (p10 & Int32(0xFFFF)) | (p11 << Int32(16))
        return out0, out1

    @cute.jit
    def _load_words(self, byte_addr, atom, NW, C):
        """One LDS of C raw bytes (no FP8 decode -- the scaled cvt does that)."""
        regs = cute.make_rmem_tensor((NW,), cutlass.Int32)
        cute.copy(
            atom,
            cute.make_tensor(
                cute.make_ptr(cutlass.Int32, byte_addr, AddressSpace.smem, assumed_align=C),
                cute.make_layout((NW,)),
            ),
            regs,
        )
        return regs

    @cute.jit
    def _store_words(self, byte_addr, atom, regs, NW, C):
        cute.copy(
            atom,
            regs,
            cute.make_tensor(
                cute.make_ptr(cutlass.Int32, byte_addr, AddressSpace.smem, assumed_align=C),
                cute.make_layout((NW,)),
            ),
        )

    def _smem_bytes_for(self, tile_hid: int, stages: int) -> int:
        """SMEM a (tile_hid, stages) pair would need, in bytes."""
        hid_atoms = tile_hid // self.SfAtomNonK
        return (
            stages * self.TILE_TOK * tile_hid * self.source_element_bytes
            + (self.TILE_TOK * tile_hid if self.dst_k_major else 0)
            + (0 if self.source_bf16 else stages * hid_atoms * (self.SfAtomBytes + self.sf_in_pad))
            + hid_atoms * (self.SfAtomBytes + self.sf_out_pad)
            + 3 * (self.num_experts + 1) * 4
            + 2 * stages * 8
            + (1024 if self.dst_k_major else 256)
        )

    @cute.jit
    def _src_scale_raw(self, byte_addr):
        """Raw source E8M0 byte, forced to 0..255.

        The mask is load-bearing: the pointer type says unsigned, but the
        emitted load sign-extends, and the caller packs this into both halves
        of a word with `raw | (raw << 8)`. Without the mask a scale byte >=
        0x80 poisons the E8M0 pair. Removing it took the mega suite from 28/28
        to 0/28.
        """
        return (
            Int32(
                cute.make_tensor(
                    cute.make_ptr(cutlass.Uint8, byte_addr, AddressSpace.smem, assumed_align=1),
                    cute.make_layout((1,)),
                )[0]
            )
            & Int32(0xFF)
        )
