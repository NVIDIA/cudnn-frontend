# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""One-launch BF16/FP32 to MXFP8 private symmetric staging."""

from __future__ import annotations

import cuda.bindings.driver as cuda

import cutlass
import cutlass.cute as cute
from cutlass.cute.arch.nvvm_wrappers import inline_ptx
from cutlass.cutlass_dsl import Float32, Int32, Int64, Uint32

from ..cutedsl_src.helpers.bi_arithmetic.mxfp4_spec import input_block_amax
from ..cutedsl_src.helpers.bi_arithmetic.mxfp8_device import ScalarF32
from ..cutedsl_src.helpers.bi_arithmetic.mxfp8_spec import input_quantize_amax_precast
from ..cutedsl_src.helpers.constants import Fp32Max, Fp8E4M3RcpLimit, Fp8E5M2RcpLimit
from ..cutedsl_src.helpers.ptx_helpers import (
    cvt_f32_to_fp8_to_f32,
    cvt_f32x4_to_f8x4_pack_i32,
    ldg_v4_b32,
    stg_b64,
)


@cute.jit
def _fmax_nan(a: Float32, b: Float32) -> Float32:
    return inline_ptx(
        "max.NaN.f32 $0, $1, $2;",
        write_only_types=[Float32],
        read_only_args=[a, b],
    )


@cute.jit
def _bf16x2_absmax4(u0: Int32, u1: Int32, u2: Int32, u3: Int32) -> Float32:
    return inline_ptx(
        "{ .reg .b32 m0, m1, m2, hi, lo; "
        "and.b32 m0, $1, 0x7FFF7FFF; "
        "and.b32 m1, $2, 0x7FFF7FFF; "
        "max.NaN.bf16x2 m0, m0, m1; "
        "and.b32 m1, $3, 0x7FFF7FFF; "
        "and.b32 m2, $4, 0x7FFF7FFF; "
        "max.NaN.bf16x2 m1, m1, m2; "
        "max.NaN.bf16x2 m0, m0, m1; "
        "shl.b32 lo, m0, 16; "
        "and.b32 hi, m0, 0xFFFF0000; "
        "max.NaN.f32 $0, lo, hi; }",
        write_only_types=[Float32],
        read_only_args=[u0, u1, u2, u3],
    )


@cute.jit
def _fmax_abs(acc: Float32, value: Float32) -> Float32:
    return inline_ptx(
        "{ .reg .f32 a; abs.f32 a, $2; max.NaN.f32 $0, $1, a; }",
        write_only_types=[Float32],
        read_only_args=[acc, value],
    )


class Mxfp8TrainingStageKernel:
    """Quantize groups of 32 adjacent values and repack each token's routing metadata."""

    _threads_per_cta = 128
    _sf_vec = 32
    _lanes = 4
    _blocks_per_cta = _threads_per_cta // _lanes

    def __init__(self, hidden: int, top_k: int, *, batch_invariant: bool = False, source_aligned_16: bool = False) -> None:
        self.batch_invariant = bool(batch_invariant)
        self.hidden = int(hidden)
        self.top_k = int(top_k)
        self.source_aligned_16 = bool(source_aligned_16)
        if self.hidden <= 0 or self.hidden % self._sf_vec:
            raise ValueError("MXFP8 training stage requires hidden divisible by 32")
        if self.top_k <= 0 or self.top_k > self._threads_per_cta:
            raise ValueError("MXFP8 training stage requires " f"1 <= top_k <= {self._threads_per_cta}")

    @cute.jit
    def __call__(
        self,
        source: cute.Tensor,
        topk_idx: cute.Tensor,
        topk_weights: cute.Tensor,
        output: cute.Tensor,
        output_sf: cute.Tensor,
        output_topk_idx: cute.Tensor,
        output_topk_weights: cute.Tensor,
        stream: cuda.CUstream,
    ) -> None:
        grid_y = 1 if cutlass.const_expr(self.batch_invariant) else cute.ceil_div(self.hidden // self._sf_vec, self._blocks_per_cta)
        self._kernel(
            source,
            topk_idx,
            topk_weights,
            output,
            output_sf,
            output_topk_idx,
            output_topk_weights,
        ).launch(
            grid=[source.shape[0], grid_y, 1],
            block=[self._threads_per_cta, 1, 1],
            stream=stream,
            min_blocks_per_mp=1,
        )

    @cute.kernel
    def _kernel(
        self,
        source: cute.Tensor,
        topk_idx: cute.Tensor,
        topk_weights: cute.Tensor,
        output: cute.Tensor,
        output_sf: cute.Tensor,
        output_topk_idx: cute.Tensor,
        output_topk_weights: cute.Tensor,
    ) -> None:
        token, tile, _ = cute.arch.block_idx()
        tid = cute.arch.thread_idx()[0]
        if cutlass.const_expr(self.batch_invariant):
            hidden: cutlass.Constexpr[int] = self.hidden
            sf_vec: cutlass.Constexpr[int] = self._sf_vec
            threads: cutlass.Constexpr[int] = self._threads_per_cta
            block_count: cutlass.Constexpr[int] = hidden // sf_vec
            rounds: cutlass.Constexpr[int] = (block_count + threads - 1) // threads

            for block_round in cutlass.range_constexpr(rounds):
                block = tid + Int32(block_round * threads)
                if block < Int32(block_count):
                    values = cute.make_rmem_tensor((sf_vec,), Float32)
                    for element in cutlass.range_constexpr(sf_vec):
                        values[element] = Float32(
                            source[
                                token,
                                block * Int32(sf_vec) + Int32(element),
                            ]
                        )
                    # Match BatchInvariantMegaMoE.input_quantization while fusing route staging.
                    # Its input scale is clamped to the FP32 normal range and omits the FC1 soft mask.
                    kind = "mxfp8_e5m2" if cutlass.const_expr(output.element_type is cutlass.Float8E5M2) else "mxfp8_e4m3"
                    row = tuple(values[i] for i in range(sf_vec))
                    maximum = input_block_amax(ScalarF32, row, "mxfp4_mxfp8")
                    scaled, scale = input_quantize_amax_precast(ScalarF32, row, maximum, kind)
                    for element in cutlass.range_constexpr(sf_vec):
                        output[token, block * Int32(sf_vec) + Int32(element)] = scaled[element].to(output.element_type)
                    output_sf[token, block] = scale
        else:
            lanes: cutlass.Constexpr[int] = self._lanes
            elements: cutlass.Constexpr[int] = self._sf_vec // lanes
            block = tile * self._blocks_per_cta + (tid >> 2)
            lane = tid & 3
            col = block * self._sf_vec + lane * elements
            rcp_limit = cutlass.const_expr(Fp8E5M2RcpLimit if output.element_type is cutlass.Float8E5M2 else Fp8E4M3RcpLimit)
            # Each 4-lane subgroup reads one 32-element scale block (8 contiguous
            # elements per lane). All lanes participate even on the last partial CTA.
            valid = block < self.hidden // self._sf_vec
            values = cute.make_rmem_tensor((elements,), Float32)
            absmax = Float32(0.0)
            if valid:
                if cutlass.const_expr(self.source_aligned_16 and source.element_type is cutlass.BFloat16):
                    src_addr = source.iterator.toint() + (Int64(token) * Int64(self.hidden) + Int64(col)) * Int64(2)
                    w0, w1, w2, w3 = ldg_v4_b32(src_addr)
                    absmax = _bf16x2_absmax4(w0, w1, w2, w3)
                    words = (w0, w1, w2, w3)
                    for p in cutlass.range_constexpr(4):
                        values[2 * p] = (words[p] << Int32(16)).bitcast(Float32)
                        values[2 * p + 1] = (words[p] & Int32(0xFFFF0000)).bitcast(Float32)
                elif cutlass.const_expr(self.source_aligned_16 and source.element_type is cutlass.Float32):
                    src_addr = source.iterator.toint() + (Int64(token) * Int64(self.hidden) + Int64(col)) * Int64(4)
                    w0, w1, w2, w3 = ldg_v4_b32(src_addr)
                    w4, w5, w6, w7 = ldg_v4_b32(src_addr + Int64(16))
                    raw = (w0, w1, w2, w3, w4, w5, w6, w7)
                    for j in cutlass.range_constexpr(8):
                        v = raw[j].bitcast(Float32)
                        values[j] = v
                        absmax = _fmax_abs(absmax, v)
                else:
                    for j in cutlass.range_constexpr(elements):
                        value = Float32(source[token, col + j])
                        values[j] = value
                        absmax = _fmax_abs(absmax, value)
            lane_in_warp = tid & 31
            absmax = _fmax_nan(absmax, cute.arch.shuffle_sync(absmax, lane_in_warp ^ 1))
            absmax = _fmax_nan(absmax, cute.arch.shuffle_sync(absmax, lane_in_warp ^ 2))
            if valid:
                scale_f32 = Float32(cvt_f32_to_fp8_to_f32(absmax * Float32(rcp_limit), cutlass.Float8E8M0FNU))
                reciprocal = cutlass.select_(
                    scale_f32 > Float32(0.0),
                    cute.arch.fmin(cute.arch.rcp_approx(scale_f32), Float32(Fp32Max)),
                    Float32(0.0),
                )
                lo4 = cute.make_rmem_tensor((4,), Float32)
                hi4 = cute.make_rmem_tensor((4,), Float32)
                for j in cutlass.range_constexpr(4):
                    lo4[j] = values[j] * reciprocal
                    hi4[j] = values[j + 4] * reciprocal
                p0 = cvt_f32x4_to_f8x4_pack_i32(lo4, output.element_type)
                p1 = cvt_f32x4_to_f8x4_pack_i32(hi4, output.element_type)
                packed64 = (Int64(Uint32(p1)) << Int64(32)) | Int64(Uint32(p0))
                dst_addr = output.iterator.toint() + Int64(token) * Int64(self.hidden) + Int64(col)
                stg_b64(dst_addr, packed64)
                if lane == 0:
                    output_sf[token, block] = scale_f32.to(cutlass.Float8E8M0FNU)

        if (tile == 0) & (tid < Int32(self.top_k)):
            output_topk_idx[token, tid] = Int32(topk_idx[token, tid])
            output_topk_weights[token, tid] = Float32(topk_weights[token, tid])

    _kernel.set_name_prefix("cudnn")


class PaddedExpertScan:
    """Publish counts and inclusive, padded row ends without CUB temporaries."""

    def __init__(self, experts: int, padding: int) -> None:
        self.experts = experts
        self.padding = padding

    @cute.jit
    def __call__(self, snapshot: cute.Tensor, counts: cute.Tensor, ends: cute.Tensor, stream: cuda.CUstream):
        self._scan(snapshot, counts, ends).launch(grid=(1, 1, 1), block=(32, 1, 1), stream=stream)

    @cute.kernel
    def _scan(self, snapshot: cute.Tensor, counts: cute.Tensor, ends: cute.Tensor):
        lane = cute.arch.thread_idx()[0]
        carry = Int32(0)
        for base in cutlass.range(0, self.experts, 32):
            expert = base + lane
            count = Int32(0)
            if expert < self.experts:
                count = snapshot[expert]
                counts[expert] = count
            total = ((count + self.padding - 1) // self.padding) * self.padding
            for shift in cutlass.range_constexpr(5):
                step = 1 << shift
                other = Int32(cute.arch.shuffle_sync_up(total, Int32(step), mask_and_clamp=0))
                if lane >= step:
                    total = total + other
            total = total + carry
            if expert < self.experts:
                ends[expert] = total
            carry = Int32(cute.arch.shuffle_sync(total, offset=31, mask=0xFFFFFFFF, mask_and_clamp=31))

    _scan.set_name_prefix("cudnn")


__all__ = ["Mxfp8TrainingStageKernel", "PaddedExpertScan"]
