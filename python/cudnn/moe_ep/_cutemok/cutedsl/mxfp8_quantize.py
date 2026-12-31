# Copyright 2026 Cursor Research
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Derived from Mixture-of-Kittens (https://github.com/cursor/mixture-of-kittens, commit 22fc95ae);
# ported to CuTe DSL and modified by NVIDIA.

"""Fast BF16 -> MXFP8 quantization kernel on SM100 / SM103 (``cudnn.moe_ep._cutemok.ops.mxfp8_quantize``).

One 128-thread CTA (4 warps) per 128 x 128 tile; each warp independently owns a 32 x 128 subtile
with zero block barriers (warp-local synchronization only):

* Normal-only (``return_normal=True, return_transposed=False``): zero shared memory; each warp
  streams directly from global memory via 16 B ``ld.global.v4.b32`` loads, quantizes in registers
  with ``max.xorsign.abs.bf16x2`` + ``mul.rn.f32x2`` + ``cvt.rn.satfinite.e4m3x2.f32``, stores
  16 B ``st.global.v4.b32`` e4m3 rows, and packs all four e8m0 scale bytes per row into a single
  32-bit ``st.global.u32`` store.
* Transposed / Dual (``return_transposed=True``): each warp loads its 32 x 128 BF16 subtile into
  its private 8 KiB shared-memory buffer (32 KiB/CTA total) using coalesced 16 B vector loads,
  runs ``ldmatrix.m8n8.x4.trans`` for the transposed pass (32 B ``st.global.v8.b32`` sector stores),
  and (when dual) reuses the same shared-memory buffer for the bank-conflict-free normal pass.

All three layout pairs match ``_mxfp8_quant.quantize_tile`` and ``run_mxfp8_quantize_reference``
bit-for-bit.  Callers may optionally pass pre-allocated ``out_normal`` / ``out_transposed`` buffers
for zero-allocation, CUDA-Graph-safe execution.
"""

import threading

from ._arch import COMPILE_OPTIONS as _COMPILE_OPTIONS, check_device

THREADS = 128  # 4 warps; one 32 x 128 subtile per warp
_WARP_ROWS = 32
_CODEGEN_EPOCH = "mxfp8-quantize-warp-v4-bf16copy"

from ._version_gate import require_cutedsl

require_cutedsl()  # CuTe DSL >= 4.8 (cu13), before CUTLASS is imported

import torch
import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
from cutlass import Float32, Int32, Int64, Uint32
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from ._host_common import (
    ValidatedCalls,
    current_cuda_context_key as _current_cuda_context_key,
    current_device_index as _current_device_index,
    current_stream_handle,
    persistent_executor,
    row_major_view as _row_major_view,
    tensor_layout_signature,
    typed_key,
)
from ._mxfp8_quant import (
    BLOCK_ELEMENTS,
    E4M3_MAX_RECIPROCAL,
    QUANT_TILE,
    RECIPROCAL_BIAS,
    SCALE_FLOOR,
    SCALE_TILE_ROWS,
    _abs_max_xorsign_bf16x2,
    _amax_float,
    _ldmatrix_x4_trans,
    _load_shared_v4,
    _shuffle_xor,
    _store_shared_v4_words,
    cvt_e8m0_scale_byte,
)
from .persistent_mxfp8_fwd import dynamic_layout_tensor

_WARP_SUBTILE_BYTES = _WARP_ROWS * QUANT_TILE * 2  # 8 KiB per warp (32 x 128 BF16)
_CTA_SMEM_BYTES = 4 * _WARP_SUBTILE_BYTES  # 32 KiB per CTA
_ROW_STRIDE_BYTES = QUANT_TILE * 2  # 256 B per 128-BF16 row


@dsl_user_op
def _load_global_v4(address: Int64, *, loc=None, ip=None):
    """``ld.global.v4.b32`` (16 B, eight BF16) from immutable global input."""
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
        [Int64(address).ir_value(loc=loc, ip=ip)],
        "ld.global.v4.b32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l",
        has_side_effects=False,
        asm_dialect=0,
        loc=loc,
        ip=ip,
    )
    return [Uint32(llvm.extractvalue(T.i32(), result, [k], loc=loc, ip=ip)) for k in range(4)]


@dsl_user_op
def _store_global_v4(address: Int64, words: list, *, loc=None, ip=None) -> None:
    """``st.global.v4.b32``: 16 B, a lane's e4m3 bytes of one row (normal pass)."""
    llvm.inline_asm(
        None,
        [Int64(address).ir_value(loc=loc, ip=ip)] + [Uint32(w).ir_value(loc=loc, ip=ip) for w in words],
        "st.global.v4.b32 [$0], {$1, $2, $3, $4};",
        "l,r,r,r,r,~{memory}",
        has_side_effects=True,
        asm_dialect=0,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _store_global_v8(address: Int64, words: list, *, loc=None, ip=None) -> None:
    """``st.global.v8.b32``: 32 B, one column's 32 e4m3 bytes of the transposed layout."""
    llvm.inline_asm(
        None,
        [Int64(address).ir_value(loc=loc, ip=ip)] + [Uint32(w).ir_value(loc=loc, ip=ip) for w in words],
        "st.global.v8.b32 [$0], {$1, $2, $3, $4, $5, $6, $7, $8};",
        "l,r,r,r,r,r,r,r,r,~{memory}",
        has_side_effects=True,
        asm_dialect=0,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _store_global_u32(address: Int64, value: Int32, *, loc=None, ip=None) -> None:
    """``st.global.u32``: one packed 4-byte scale word for a row's four 32-element blocks."""
    llvm.inline_asm(
        None,
        [Int64(address).ir_value(loc=loc, ip=ip), Int32(value).ir_value(loc=loc, ip=ip)],
        "st.global.u32 [$0], $1;",
        "l,r,~{memory}",
        has_side_effects=True,
        asm_dialect=0,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _store_global_u8(address: Int64, value: Int32, *, loc=None, ip=None) -> None:
    """``st.global.u8``: one scale byte."""
    llvm.inline_asm(
        None,
        [Int64(address).ir_value(loc=loc, ip=ip), Int32(value).ir_value(loc=loc, ip=ip)],
        "st.global.u8 [$0], $1;",
        "l,r,~{memory}",
        has_side_effects=True,
        asm_dialect=0,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _e4m3x4_f32x2(a: Float32, b: Float32, c: Float32, d: Float32, reciprocal: Float32, *, loc=None, ip=None) -> Uint32:
    """Multiply four FP32 values by ``reciprocal`` via two ``mul.rn.f32x2`` and pack to e4m3x4."""
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Float32(v).ir_value(loc=loc, ip=ip) for v in (a, b, c, d, reciprocal)],
            "{ .reg .b64 x, y, s, u, v; .reg .b32 u0, u1, v0, v1; .reg .b16 p, q; "
            "mov.b64 x, {$1, $2}; mov.b64 y, {$3, $4}; mov.b64 s, {$5, $5}; "
            "mul.rn.f32x2 u, x, s; mul.rn.f32x2 v, y, s; mov.b64 {u0, u1}, u; mov.b64 {v0, v1}, v; "
            "cvt.rn.satfinite.e4m3x2.f32 p, u1, u0; cvt.rn.satfinite.e4m3x2.f32 q, v1, v0; mov.b32 $0, {p, q}; }",
            "=r,f,f,f,f,f",
            has_side_effects=False,
            asm_dialect=0,
            loc=loc,
            ip=ip,
        )
    )


@cute.jit
def _encode_words(words: list, amax: Float32):
    scale = cute.arch.fmax(amax * Float32(E4M3_MAX_RECIPROCAL), Float32(SCALE_FLOOR))
    scale_byte = cvt_e8m0_scale_byte(scale)
    reciprocal = ((Int32(RECIPROCAL_BIAS) - scale_byte) << Int32(23)).bitcast(Float32)
    out = []
    for k in cutlass.range_constexpr(len(words) // 2):
        w0 = words[2 * k]
        w1 = words[2 * k + 1]
        out.append(
            _e4m3x4_f32x2(
                (w0 << Uint32(16)).bitcast(Float32),
                (w0 & Uint32(0xFFFF0000)).bitcast(Float32),
                (w1 << Uint32(16)).bitcast(Float32),
                (w1 & Uint32(0xFFFF0000)).bitcast(Float32),
                reciprocal,
            )
        )
    return scale_byte, out


@cute.jit
def _pack_and_store_normal_scale(scale_byte: Int32, hb: Int32, scale0: Int64, r_local: Int32, unit: Int32) -> None:
    """Pack four blocks' scale bytes across lanes ``hb = 0, 2, 4, 6`` into one 32-bit store on ``hb == 0``."""
    sb = Uint32(scale_byte)
    p01 = sb | (_shuffle_xor(sb, 2) << Uint32(8))
    packed = p01 | (_shuffle_xor(p01, 4) << Uint32(16))
    if hb == Int32(0):
        _store_global_u32(scale0 + Int64(r_local * Int32(16) + unit * Int32(4)), Int32(packed))


@cute.jit
def _quantize_normal_direct(
    src_base: Int64,
    src_row_bytes: Int64,
    out_row0: Int64,
    out_row_bytes: Int64,
    scale0: Int64,
    unit: Int32,
    lane: Int32,
) -> None:
    """Zero-SMEM rowwise quantization of a 32 x 128 subtile directly from global memory."""
    hb = lane & Int32(7)
    r_group = lane >> Int32(3)
    # Process 8 rows per lane in two 4-row batches to hide global load latency while keeping register use low.
    for batch in cutlass.range_constexpr(2):
        rows = [r_group + Int32(4 * (batch * 4 + i)) for i in range(4)]
        first = [_load_global_v4(src_base + Int64(rows[i]) * src_row_bytes + Int64(hb * Int32(32))) for i in range(4)]
        second = [_load_global_v4(src_base + Int64(rows[i]) * src_row_bytes + Int64(hb * Int32(32) + Int32(16))) for i in range(4)]
        amaxes = []
        for i in cutlass.range_constexpr(4):
            a = first[i]
            b = second[i]
            m = _abs_max_xorsign_bf16x2(_abs_max_xorsign_bf16x2(_abs_max_xorsign_bf16x2(a[0], a[1]), a[2]), a[3])
            m = _abs_max_xorsign_bf16x2(
                _abs_max_xorsign_bf16x2(_abs_max_xorsign_bf16x2(_abs_max_xorsign_bf16x2(m, b[0]), b[1]), b[2]),
                b[3],
            )
            amaxes.append(m)
        partners = [_shuffle_xor(value, 1) for value in amaxes]
        for i in cutlass.range_constexpr(4):
            amax = _amax_float(_abs_max_xorsign_bf16x2(amaxes[i], partners[i]))
            scale_byte, e = _encode_words(first[i] + second[i], amax)
            _store_global_v4(out_row0 + Int64(rows[i]) * out_row_bytes + Int64(hb * Int32(16)), e)
            _pack_and_store_normal_scale(scale_byte, hb, scale0, rows[i], unit)


@cute.jit
def _quantize_transposed_smem(
    smem_base: Int32,
    lane: Int32,
    out_t_base: Int64,
    out_t_stride: Int64,
    scale_t0: Int64,
    unit: Int32,
) -> None:
    """Transposed pass over a warp's 32 x 128 BF16 shared-memory subtile (stride 256 B)."""
    q = lane & Int32(3)
    for half in cutlass.range_constexpr(2):
        column_a = Int32(half * 64) + (q << Int32(4)) + (lane >> Int32(2))
        address = smem_base + (lane >> Int32(3)) * Int32(_ROW_STRIDE_BYTES) + Int32(half * 128) + (lane & Int32(7)) * Int32(16)
        registers = []
        for x in cutlass.range_constexpr(BLOCK_ELEMENTS // 4):
            registers.extend(_ldmatrix_x4_trans(address + Int32(4 * x * _ROW_STRIDE_BYTES)))
        amax_pair = registers[0]
        for k in cutlass.range_constexpr(1, len(registers)):
            amax_pair = _abs_max_xorsign_bf16x2(amax_pair, registers[k])
        amax_pair = amax_pair & Uint32(0x7FFF7FFF)
        for h in cutlass.range_constexpr(2):
            if cutlass.const_expr(h == 0):
                amax = (amax_pair << Uint32(16)).bitcast(Float32)
                values = [(r << Uint32(16)).bitcast(Float32) for r in registers]
            else:
                amax = (amax_pair & Uint32(0xFFFF0000)).bitcast(Float32)
                values = [(r & Uint32(0xFFFF0000)).bitcast(Float32) for r in registers]
            scale = cute.arch.fmax(amax * Float32(E4M3_MAX_RECIPROCAL), Float32(SCALE_FLOOR))
            scale_byte = cvt_e8m0_scale_byte(scale)
            reciprocal = ((Int32(RECIPROCAL_BIAS) - scale_byte) << Int32(23)).bitcast(Float32)
            w = [_e4m3x4_f32x2(values[4 * k], values[4 * k + 1], values[4 * k + 2], values[4 * k + 3], reciprocal) for k in range(BLOCK_ELEMENTS // 4)]
            column = column_a + Int32(8 * h)
            _store_global_u8(
                scale_t0 + Int64(unit + (column & Int32(31)) * Int32(16) + (column >> Int32(5)) * Int32(4)),
                scale_byte,
            )
            _store_global_v8(out_t_base + Int64(column) * out_t_stride, w)


@cute.jit
def _quantize_normal_smem(
    smem_base: Int32,
    lane: Int32,
    out_row0: Int64,
    out_row_bytes: Int64,
    scale0: Int64,
    unit: Int32,
) -> None:
    """Bank-conflict-free normal pass over a warp's 32 x 128 BF16 shared-memory subtile (stride 256 B)."""
    hb = lane & Int32(7)
    swap = (lane >> Int32(2)) & Int32(1)
    sel = Uint32(0) - Uint32(swap)
    r_group = lane >> Int32(3)
    rows = [r_group + Int32(4 * i) for i in range(8)]
    first = [_load_shared_v4(smem_base + rows[i] * Int32(_ROW_STRIDE_BYTES) + ((hb << Int32(1)) + swap) * Int32(16)) for i in range(8)]
    second = [_load_shared_v4(smem_base + rows[i] * Int32(_ROW_STRIDE_BYTES) + ((hb << Int32(1)) + (swap ^ Int32(1))) * Int32(16)) for i in range(8)]
    amaxes = []
    for i in cutlass.range_constexpr(8):
        a = first[i]
        b = second[i]
        m = _abs_max_xorsign_bf16x2(_abs_max_xorsign_bf16x2(_abs_max_xorsign_bf16x2(a[0], a[1]), a[2]), a[3])
        m = _abs_max_xorsign_bf16x2(
            _abs_max_xorsign_bf16x2(_abs_max_xorsign_bf16x2(_abs_max_xorsign_bf16x2(m, b[0]), b[1]), b[2]),
            b[3],
        )
        amaxes.append(m)
    partners = [_shuffle_xor(value, 1) for value in amaxes]
    for i in cutlass.range_constexpr(8):
        amax = _amax_float(_abs_max_xorsign_bf16x2(amaxes[i], partners[i]))
        scale_byte, e = _encode_words(first[i] + second[i], amax)
        out_words = [e[k] ^ ((e[k] ^ e[k ^ 2]) & sel) for k in range(4)]
        _store_global_v4(out_row0 + Int64(rows[i]) * out_row_bytes + Int64(hb * Int32(16)), out_words)
        _pack_and_store_normal_scale(scale_byte, hb, scale0, rows[i], unit)


class _Mxfp8Quantize:
    """One compiled variant per requested layout pair (plus optional fused BF16 staging copy)."""

    def __init__(self, return_normal: bool, return_transposed: bool, copy_bf16: bool = False) -> None:
        self.return_normal = return_normal
        self.return_transposed = return_transposed
        self.copy_bf16 = copy_bf16
        if return_transposed:

            @cute.struct
            class SharedStorage:
                tile: cute.struct.Align[cute.struct.MemRange[cutlass.Uint8, _CTA_SMEM_BYTES], 1024]

            self.shared_storage = SharedStorage
        else:
            self.shared_storage = None

    @cute.jit
    def __call__(
        self,
        x: cute.Tensor,
        bf16_copy: cute.Tensor,
        payload: cute.Tensor,
        scales: cute.Tensor,
        payload_t: cute.Tensor,
        scales_t: cute.Tensor,
        row_blocks: Int32,
        col_blocks: Int32,
        experts: Int32,
        stream: cuda.CUstream,
    ):
        smem_bytes = self.shared_storage.size_in_bytes() if self.shared_storage is not None else 0
        self.kernel(x, bf16_copy, payload, scales, payload_t, scales_t, row_blocks, col_blocks).launch(
            grid=(col_blocks, row_blocks, experts),
            block=(THREADS, 1, 1),
            smem=smem_bytes,
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        x: cute.Tensor,
        bf16_copy: cute.Tensor,
        payload: cute.Tensor,
        scales: cute.Tensor,
        payload_t: cute.Tensor,
        scales_t: cute.Tensor,
        row_blocks: Int32,
        col_blocks: Int32,
    ):
        thread = cute.arch.thread_idx()[0]
        unit = thread >> Int32(5)
        lane = thread & Int32(31)
        col_block, row_block, expert = cute.arch.block_idx()

        rows = Int64(row_blocks) << Int64(7)
        cols = Int64(col_blocks) << Int64(7)
        r0 = Int64(row_block * Int32(QUANT_TILE) + unit * Int32(_WARP_ROWS))
        c0 = Int64(col_block * Int32(QUANT_TILE))

        src_base = x.iterator.toint() + ((Int64(expert) * rows + r0) * cols + c0) * Int64(2)
        src_row_bytes = cols * Int64(2)

        if cutlass.const_expr(self.return_normal and not self.return_transposed):
            out_row0 = payload.iterator.toint() + (Int64(expert) * rows + r0) * cols + c0
            scale0 = scales.iterator.toint() + (((Int64(expert) * Int64(row_blocks) + Int64(row_block)) * Int64(col_blocks) + Int64(col_block)) << Int64(9))
            _quantize_normal_direct(src_base, src_row_bytes, out_row0, cols, scale0, unit, lane)
        else:
            storage = utils.SmemAllocator().allocate(self.shared_storage)
            warp_smem = storage.tile.data_ptr().toint() + unit * Int32(_WARP_SUBTILE_BYTES)
            copy_base = Int64(0)
            if cutlass.const_expr(self.copy_bf16):
                copy_base = bf16_copy.iterator.toint() + ((Int64(expert) * rows + r0) * cols + c0) * Int64(2)
            # Coalesced 16 B vector loads: 32 lanes cover 2 full 128-BF16 rows per step x 16 steps = 32 rows.
            chunk = lane & Int32(15)
            row_parity = lane >> Int32(4)
            for step in cutlass.range_constexpr(16):
                r = Int32(step * 2) + row_parity
                w = _load_global_v4(src_base + Int64(r) * src_row_bytes + Int64(chunk * Int32(16)))
                if cutlass.const_expr(self.copy_bf16):
                    _store_global_v4(copy_base + Int64(r) * src_row_bytes + Int64(chunk * Int32(16)), w)
                _store_shared_v4_words(warp_smem + r * Int32(_ROW_STRIDE_BYTES) + chunk * Int32(16), w)
            cute.arch.sync_warp()

            out_t_base = payload_t.iterator.toint() + (Int64(expert) * cols + c0) * rows + r0
            scale_t0 = scales_t.iterator.toint() + (((Int64(expert) * Int64(col_blocks) + Int64(col_block)) * Int64(row_blocks) + Int64(row_block)) << Int64(9))
            _quantize_transposed_smem(warp_smem, lane, out_t_base, rows, scale_t0, unit)

            if cutlass.const_expr(self.return_normal):
                out_row0 = payload.iterator.toint() + (Int64(expert) * rows + r0) * cols + c0
                scale0 = scales.iterator.toint() + (((Int64(expert) * Int64(row_blocks) + Int64(row_block)) * Int64(col_blocks) + Int64(col_block)) << Int64(9))
                _quantize_normal_smem(warp_smem, lane, out_row0, cols, scale0, unit)


_EXECUTOR_CACHE = {}
_EXECUTOR_CACHE_LOCK = threading.Lock()
_EXECUTOR_CACHE_DEVICES = set()
_VALIDATED_CALLS = ValidatedCalls()


def _validate(x_bf16, return_normal, return_transposed):
    if not isinstance(x_bf16, torch.Tensor):
        raise TypeError("x_bf16 must be a torch.Tensor")
    if x_bf16.ndim not in (2, 3):
        raise ValueError("x_bf16 must have shape (M, N) or (E, M, N)")
    if any(extent <= 0 for extent in x_bf16.shape):
        raise ValueError("x_bf16 dimensions must be positive")
    if x_bf16.shape[-2] % QUANT_TILE or x_bf16.shape[-1] % QUANT_TILE:
        raise ValueError("x_bf16 M and N dimensions must be divisible by 128")
    if x_bf16.shape[-2] // QUANT_TILE > 65535 or (x_bf16.ndim == 3 and x_bf16.shape[0] > 65535):
        raise ValueError(f"x_bf16 shape {tuple(x_bf16.shape)} exceeds CUDA grid y/z limit (65535 blocks)")
    if type(return_normal) is not bool or type(return_transposed) is not bool:
        raise TypeError("return_normal and return_transposed must be booleans")
    if not return_normal and not return_transposed:
        raise ValueError("at least one quantized layout must be requested")
    if not x_bf16.is_cuda or x_bf16.dtype is not torch.bfloat16 or not x_bf16.is_contiguous():
        raise ValueError("x_bf16 must be a contiguous bfloat16 CUDA tensor")
    device = x_bf16.device
    device_index = device.index if device.index is not None else _current_device_index()
    if _current_device_index() != device_index:
        raise RuntimeError("the input CUDA device must be current")
    check_device(device, "the CuTe DSL MXFP8 quantizer")
    return device_index


def _validate_out_pair(pair, name, expected_data_shape, expected_scale_shape, device, data_align):
    if not isinstance(pair, tuple) or len(pair) != 2:
        raise TypeError(f"{name} must be a (data, scale) tuple")
    data, scale = pair
    if not isinstance(data, torch.Tensor) or not isinstance(scale, torch.Tensor):
        raise TypeError(f"{name} entries must be torch.Tensors")
    if data.device != device or scale.device != device:
        raise ValueError(f"{name} tensors must be on the input device")
    if data.dtype is not torch.float8_e4m3fn or not data.is_contiguous() or tuple(data.shape) != expected_data_shape:
        raise ValueError(f"{name}[0] must be contiguous float8_e4m3fn of shape {expected_data_shape}")
    if scale.dtype is not torch.uint8 or not scale.is_contiguous() or tuple(scale.shape) != expected_scale_shape:
        raise ValueError(f"{name}[1] must be contiguous uint8 of shape {expected_scale_shape}")
    if data.data_ptr() % data_align:
        raise ValueError(f"{name}[0] must be {data_align}-byte aligned")
    if scale.data_ptr() % 4:
        raise ValueError(f"{name}[1] must be 4-byte aligned")
    return data, scale


def _make_arguments(source, bf16_copy, payload, scales, payload_t, scales_t, row_blocks, col_blocks, experts, stream):
    """The CuTe tensors and scalars ``cute.compile`` traces (the call passes the torch views)."""
    return (
        dynamic_layout_tensor(source),
        dynamic_layout_tensor(bf16_copy),
        dynamic_layout_tensor(payload),
        dynamic_layout_tensor(scales),
        dynamic_layout_tensor(payload_t),
        dynamic_layout_tensor(scales_t),
        Int32(row_blocks),
        Int32(col_blocks),
        Int32(experts),
        stream,
    )


def mxfp8_quantize(
    x_bf16: torch.Tensor,
    return_normal: bool,
    return_transposed: bool,
    *,
    out_normal: tuple[torch.Tensor, torch.Tensor] | None = None,
    out_transposed: tuple[torch.Tensor, torch.Tensor] | None = None,
    out_bf16: torch.Tensor | None = None,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    """Quantize a BF16 matrix to MXFP8 in the normal and/or transposed layout.

    ``x_bf16`` is a contiguous bfloat16 ``(M, N)`` or ``(E, M, N)`` tensor with M and N divisible by 128.
    Returns ``(x_fp8, x_sc, x_fp8_t, x_sc_t)``, None for a layout that was not requested:
        x_fp8:   float8_e4m3fn (M, N) or (E, M, N)
        x_sc:    uint8 (E * M // 128, N // 128, 32, 16)
        x_fp8_t: float8_e4m3fn (N, M) or (E, N, M)
        x_sc_t:  uint8 (E * N // 128, M // 128, 32, 16)

    Optional ``out_normal=(x_fp8, x_sc)`` / ``out_transposed=(x_fp8_t, x_sc_t)`` allow callers
    (and plan workspaces) to reuse pre-allocated output tensors with zero allocations.
    """
    # A negative view shares the layout signature of its underlying tensor.
    if isinstance(x_bf16, torch.Tensor) and x_bf16.is_neg():
        raise NotImplementedError("x_bf16: negative views are not supported; call resolve_neg() first")
    try:
        signature = (
            tensor_layout_signature((x_bf16,)),
            typed_key(return_normal, return_transposed),
            _current_device_index(),
            _current_cuda_context_key(),
        )
        device_index = _VALIDATED_CALLS.get(signature)
    except (AttributeError, TypeError):  # not a tensor / unhashable: the full check reports it
        signature = device_index = None
    if device_index is None:
        device_index = _validate(x_bf16, return_normal, return_transposed)
        if signature is not None:
            _VALIDATED_CALLS.put(signature, device_index)
    if x_bf16.data_ptr() % 16:
        raise ValueError("x_bf16 must be 16-byte aligned")
    device = x_bf16.device

    experts = int(x_bf16.shape[0]) if x_bf16.ndim == 3 else 1
    rows = int(x_bf16.shape[-2])
    columns = int(x_bf16.shape[-1])
    row_blocks = rows // QUANT_TILE
    col_blocks = columns // QUANT_TILE

    x_fp8 = x_sc = x_fp8_t = x_sc_t = None
    if return_normal:
        normal_scale_shape = (experts * row_blocks, col_blocks, SCALE_TILE_ROWS, 16)
        if out_normal is not None:
            x_fp8, x_sc = _validate_out_pair(out_normal, "out_normal", tuple(x_bf16.shape), normal_scale_shape, device, 16)
        else:
            x_fp8 = torch.empty(x_bf16.shape, dtype=torch.float8_e4m3fn, device=device)
            x_sc = torch.empty(normal_scale_shape, dtype=torch.uint8, device=device)
    elif out_normal is not None:
        raise ValueError("out_normal requires return_normal=True")

    if return_transposed:
        transposed_shape = (experts, columns, rows) if x_bf16.ndim == 3 else (columns, rows)
        transposed_scale_shape = (experts * col_blocks, row_blocks, SCALE_TILE_ROWS, 16)
        if out_transposed is not None:
            x_fp8_t, x_sc_t = _validate_out_pair(out_transposed, "out_transposed", transposed_shape, transposed_scale_shape, device, 32)
        else:
            x_fp8_t = torch.empty(transposed_shape, dtype=torch.float8_e4m3fn, device=device)
            x_sc_t = torch.empty(transposed_scale_shape, dtype=torch.uint8, device=device)
    elif out_transposed is not None:
        raise ValueError("out_transposed requires return_transposed=True")

    copy_bf16 = out_bf16 is not None
    if copy_bf16:
        if not return_transposed:
            raise ValueError("out_bf16 requires return_transposed=True")
        if (
            not isinstance(out_bf16, torch.Tensor)
            or out_bf16.device != device
            or out_bf16.dtype is not torch.bfloat16
            or not out_bf16.is_contiguous()
            or tuple(out_bf16.shape) != tuple(x_bf16.shape)
            or out_bf16.data_ptr() % 16
        ):
            raise ValueError("out_bf16 must be a contiguous 16-byte-aligned bfloat16 tensor matching x_bf16")

    # Reject aliasing or byte-range overlap between inputs and output buffers (prevents cross-CTA races).
    def _byte_range(tensor: torch.Tensor) -> tuple[int, int]:
        start = tensor.data_ptr()
        return start, start + tensor.numel() * tensor.element_size()

    def _overlaps(a: torch.Tensor, b: torch.Tensor) -> bool:
        a0, a1 = _byte_range(a)
        b0, b1 = _byte_range(b)
        return a0 < b1 and b0 < a1

    out_buffers = [
        (name, buf)
        for name, buf in (
            ("out_bf16", out_bf16),
            ("out_normal[0]", x_fp8 if out_normal is not None else None),
            ("out_normal[1]", x_sc if out_normal is not None else None),
            ("out_transposed[0]", x_fp8_t if out_transposed is not None else None),
            ("out_transposed[1]", x_sc_t if out_transposed is not None else None),
        )
        if buf is not None
    ]
    for i, (name_i, buf_i) in enumerate(out_buffers):
        if buf_i.is_neg():
            raise NotImplementedError(f"{name_i}: negative views are not supported; call resolve_neg() first")
        if _overlaps(x_bf16, buf_i):
            raise ValueError(f"{name_i} must not alias or overlap x_bf16")
        for name_j, buf_j in out_buffers[i + 1 :]:
            if _overlaps(buf_i, buf_j):
                raise ValueError(f"{name_i} and {name_j} must not alias or overlap")

    source = _row_major_view(x_bf16).reshape(experts, rows, columns)
    bf16_copy = _row_major_view(out_bf16).reshape(experts, rows, columns) if copy_bf16 else source
    payload = x_fp8.view(torch.int32).reshape(experts, rows, columns // 4) if return_normal else None
    scales = x_sc.view(torch.int32) if return_normal else None
    payload_t = x_fp8_t.view(torch.int32).reshape(experts, columns, rows // 4) if return_transposed else None
    scales_t = x_sc_t.view(torch.int32) if return_transposed else None
    # Unrequested layouts are compile-time dead; pass the live pair as stand-ins.
    if payload is None:
        payload, scales = payload_t, scales_t
    if payload_t is None:
        payload_t, scales_t = payload, scales

    stream = current_stream_handle(device_index)
    key = (
        _CODEGEN_EPOCH,
        device_index,
        _current_cuda_context_key(),
        (return_normal, return_transposed, copy_bf16),
        _COMPILE_OPTIONS,
    )
    executor = _EXECUTOR_CACHE.get(key)
    if executor is None:
        with _EXECUTOR_CACHE_LOCK:
            executor = _EXECUTOR_CACHE.get(key)
            if executor is None:
                executor = persistent_executor(
                    ("mxfp8_quantize", key[0], *key[3:]),
                    lambda: cute.compile(
                        _Mxfp8Quantize(return_normal, return_transposed, copy_bf16=copy_bf16),
                        *_make_arguments(source, bf16_copy, payload, scales, payload_t, scales_t, row_blocks, col_blocks, experts, stream),
                        options=_COMPILE_OPTIONS,
                    ),
                )
                _EXECUTOR_CACHE[key] = executor
                _EXECUTOR_CACHE_DEVICES.add(device_index)
    executor(source, bf16_copy, payload, scales, payload_t, scales_t, row_blocks, col_blocks, experts, stream)
    return x_fp8, x_sc, x_fp8_t, x_sc_t


def compile_mxfp8_quantize(device, return_normal: bool, return_transposed: bool, *, copy_bf16: bool = False) -> None:
    """Compile the ``(return_normal, return_transposed, copy_bf16)`` quantizer variant without launching."""
    device_index = device.index if device.index is not None else _current_device_index()
    if _current_device_index() != device_index:
        raise RuntimeError("the target CUDA device must be current")
    check_device(device, "the CuTe DSL MXFP8 quantizer")
    key = (
        _CODEGEN_EPOCH,
        device_index,
        _current_cuda_context_key(),
        (bool(return_normal), bool(return_transposed), bool(copy_bf16)),
        _COMPILE_OPTIONS,
    )
    if key in _EXECUTOR_CACHE:
        return
    src = torch.empty((1, QUANT_TILE, QUANT_TILE), dtype=torch.bfloat16, device=device)
    pay = torch.empty((1, QUANT_TILE, QUANT_TILE // 4), dtype=torch.int32, device=device)
    sc = torch.empty((1, 1, SCALE_TILE_ROWS, 4), dtype=torch.int32, device=device)
    stream = current_stream_handle(device_index)
    with _EXECUTOR_CACHE_LOCK:
        if key not in _EXECUTOR_CACHE:
            _EXECUTOR_CACHE[key] = persistent_executor(
                ("mxfp8_quantize", key[0], *key[3:]),
                lambda: cute.compile(
                    _Mxfp8Quantize(bool(return_normal), bool(return_transposed), copy_bf16=bool(copy_bf16)),
                    *_make_arguments(src, src, pay, sc, pay, sc, 1, 1, 1, stream),
                    options=_COMPILE_OPTIONS,
                ),
            )
            _EXECUTOR_CACHE_DEVICES.add(device_index)


def clear_mxfp8_quantize_executor_cache(*, synchronize: bool = True) -> None:
    with _EXECUTOR_CACHE_LOCK:
        if synchronize and _EXECUTOR_CACHE_DEVICES:
            for device in sorted(_EXECUTOR_CACHE_DEVICES):
                torch.cuda.synchronize(device)
        _EXECUTOR_CACHE.clear()
        _EXECUTOR_CACHE_DEVICES.clear()
        _VALIDATED_CALLS.clear()


__all__ = ["clear_mxfp8_quantize_executor_cache", "compile_mxfp8_quantize", "mxfp8_quantize"]
