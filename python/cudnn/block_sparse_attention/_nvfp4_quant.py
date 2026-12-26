# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Private CuTe DSL NVFP4 Q/K + Sage FP8 V quantization for SM100/SM103 BSA."""

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import BFloat16, Float8E4M3FN, Float32, Int32, Int64, Uint32
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T

from cudnn._cutlass_compat import SmemAllocator
from cudnn.block_sparse_attention.csrc.utils.cute_dsl_utils import to_cute_tensor

NVFP4_SF_VEC_SIZE = 16
NVFP4_SF_BLOCK_ROWS = 128
_NVFP4_TILE_ROWS = 64
_E2M1_MAX = 6.0


@cute.jit
def _e2m1x8(values) -> Uint32:
    """Pack 8 fp32 values (already divided by the group scale) into one word, element i in nibble i.

    ``cvt.rn.satfinite.e2m1x2.f32 d, a, b`` rounds to nearest-even, saturates to +/-6 and puts
    ``a`` in the upper nibble. Codes whose magnitude rounds to zero drop their sign so -0 is never emitted.
    """
    word = Uint32(
        llvm.inline_asm(
            T.i32(),
            [Float32(value).ir_value() for value in values],
            "{ .reg .b8 b0, b1, b2, b3;\n"
            "cvt.rn.satfinite.e2m1x2.f32 b0, $2, $1;\n"
            "cvt.rn.satfinite.e2m1x2.f32 b1, $4, $3;\n"
            "cvt.rn.satfinite.e2m1x2.f32 b2, $6, $5;\n"
            "cvt.rn.satfinite.e2m1x2.f32 b3, $8, $7;\n"
            "mov.b32 $0, {b0, b1, b2, b3}; }",
            "=r,f,f,f,f,f,f,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
        )
    )
    # Bit 3 of (magnitude + 7) is set exactly when the 3-bit magnitude is nonzero; no nibble carries.
    nonzero = ((word & Uint32(0x77777777)) + Uint32(0x77777777)) & Uint32(0x88888888)
    return word & (nonzero | Uint32(0x77777777))


class _Nvfp4QuantizerSm100:
    """Quantize BF16 BHSD Q/K to NVFP4 (with SM100 block-scaled E4M3 scales) and V to Sage FP8.

    - Q: 16-element head-dim groups share one E4M3 scale ``min(amax / 6, 448)``, values round to E2M1
      and pack two per byte (low nibble first).
    - K: centered by per-(batch, head) token mean reduced in a fixed deterministic order (no atomics),
      then NVFP4-quantized identically to Q.
    - Scale factors: written directly into SM100 tcgen05 ``BlockScaledBasicChunk`` order
      ``[B, H, ceil(S / 128), 1024]`` with padded rows zero-filled.
    - V: per-(head, channel) Sage FP8 quantization, matching ``_SageFp8Quantizer``.
    """

    HEAD_DIM = 128
    GROUPS_PER_ROW = HEAD_DIM // NVFP4_SF_VEC_SIZE
    QUANT_THREADS = _NVFP4_TILE_ROWS * GROUPS_PER_ROW  # 512

    STATS_VEC = 8
    STATS_COL_LANES = HEAD_DIM // STATS_VEC  # 16
    STATS_THREADS = 256
    STATS_ROW_LANES = STATS_THREADS // STATS_COL_LANES  # 16
    STATS_ROWS_PER_CHUNK = 128

    FINALIZE_DIMS = 32
    FINALIZE_LANES = 32

    V_VEC = 8
    V_COL_LANES = HEAD_DIM // V_VEC  # 16
    V_ROWS_PER_CTA = 16
    V_THREADS = V_ROWS_PER_CTA * V_COL_LANES  # 256

    def _rows_view(self, flat: cute.Tensor, num_rows, width):
        # Static row stride so per-thread slices stay 16-byte aligned and vectorize cleanly.
        return cute.make_tensor(flat.iterator, cute.make_layout((num_rows, width), stride=(width, 1)))

    @cute.kernel
    def _kv_stats_partial_kernel(
        self,
        mK: cute.Tensor,
        mV: cute.Tensor,
        mKPartial: cute.Tensor,
        mVPartial: cute.Tensor,
        batch_size: Int32,
        num_heads: Int32,
        seqlen_k: Int32,
        num_k_chunks: Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        chunk_idx, head_idx, batch_idx = cute.arch.block_idx()
        col_lane = tidx % self.STATS_COL_LANES
        row_lane = tidx // self.STATS_COL_LANES
        group_idx = batch_idx * num_heads + head_idx

        smem = SmemAllocator()
        k_sums = smem.allocate_tensor(
            Float32,
            cute.make_layout((self.STATS_ROW_LANES, self.HEAD_DIM), stride=(self.HEAD_DIM, 1)),
            byte_alignment=16,
        )
        v_maxs = smem.allocate_tensor(
            Float32,
            cute.make_layout((self.STATS_ROW_LANES, self.HEAD_DIM), stride=(self.HEAD_DIM, 1)),
            byte_alignment=16,
        )

        k_acc = cute.make_rmem_tensor(cute.make_layout((self.STATS_VEC,)), Float32)
        v_acc = cute.make_rmem_tensor(cute.make_layout((self.STATS_VEC,)), Float32)
        k_acc.fill(0.0)
        v_acc.fill(0.0)
        raw_k = cute.make_rmem_tensor(cute.make_layout((1, self.STATS_VEC)), BFloat16)
        raw_v = cute.make_rmem_tensor(cute.make_layout((1, self.STATS_VEC)), BFloat16)

        for step in cutlass.range_constexpr(self.STATS_ROWS_PER_CHUNK // self.STATS_ROW_LANES):
            seq_idx = chunk_idx * self.STATS_ROWS_PER_CHUNK + step * self.STATS_ROW_LANES + row_lane
            if seq_idx < seqlen_k:
                row = Int64(group_idx) * Int64(seqlen_k) + Int64(seq_idx)
                cute.autovec_copy(cute.local_tile(mK, (1, self.STATS_VEC), (row, col_lane)), raw_k)
                cute.autovec_copy(cute.local_tile(mV, (1, self.STATS_VEC), (row, col_lane)), raw_v)
                for elem in cutlass.range_constexpr(self.STATS_VEC):
                    kv = raw_k[0, elem].to(Float32)
                    vv = raw_v[0, elem].to(Float32)
                    k_acc[elem] += kv
                    v_acc[elem] = cute.arch.fmax(v_acc[elem], cute.arch.fmax(vv, -vv))

        for elem in cutlass.range_constexpr(self.STATS_VEC):
            dim = col_lane * self.STATS_VEC + elem
            k_sums[row_lane, dim] = k_acc[elem]
            v_maxs[row_lane, dim] = v_acc[elem]
        cute.arch.barrier()

        if tidx < self.HEAD_DIM:
            k_total = Float32(0.0)
            v_max = Float32(0.0)
            for lane in cutlass.range_constexpr(self.STATS_ROW_LANES):
                k_total += k_sums[lane, tidx]
                v_max = cute.arch.fmax(v_max, v_maxs[lane, tidx])
            mKPartial[(Int64(group_idx) * Int64(num_k_chunks) + Int64(chunk_idx)) * Int64(self.HEAD_DIM) + Int64(tidx)] = k_total
            num_v_chunks = Int64(batch_size) * Int64(num_k_chunks)
            v_chunk = Int64(batch_idx) * Int64(num_k_chunks) + Int64(chunk_idx)
            mVPartial[(Int64(head_idx) * num_v_chunks + v_chunk) * Int64(self.HEAD_DIM) + Int64(tidx)] = v_max

    _kv_stats_partial_kernel.set_name_prefix("cudnn", remove_cutlass_symbol=True)

    @cute.kernel
    def _k_mean_finalize_kernel(
        self,
        mKPartial: cute.Tensor,
        mKMean: cute.Tensor,
        num_k_chunks: Int32,
        seqlen_k_float: Float32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        group_idx, dim_block, _ = cute.arch.block_idx()
        dim_idx = dim_block * self.FINALIZE_DIMS + tidx % self.FINALIZE_DIMS
        lane = tidx // self.FINALIZE_DIMS
        sums = SmemAllocator().allocate_tensor(
            Float32,
            cute.make_layout((self.FINALIZE_LANES, self.FINALIZE_DIMS), stride=(self.FINALIZE_DIMS, 1)),
            byte_alignment=16,
        )
        total = Float32(0.0)
        group_base = Int64(group_idx) * Int64(num_k_chunks)
        for chunk_idx in cutlass.range(lane, num_k_chunks, self.FINALIZE_LANES, unroll=4):
            total += mKPartial[(group_base + Int64(chunk_idx)) * Int64(self.HEAD_DIM) + Int64(dim_idx)]
        sums[lane, tidx % self.FINALIZE_DIMS] = total
        cute.arch.barrier()
        if tidx < self.FINALIZE_DIMS:
            reduced = Float32(0.0)
            for lane_idx in cutlass.range_constexpr(self.FINALIZE_LANES):
                reduced += sums[lane_idx, tidx]
            mKMean[Int64(group_idx) * Int64(self.HEAD_DIM) + Int64(dim_idx)] = reduced / seqlen_k_float

    _k_mean_finalize_kernel.set_name_prefix("cudnn", remove_cutlass_symbol=True)

    @cute.kernel
    def _v_scale_finalize_kernel(
        self,
        mVPartial: cute.Tensor,
        mVScale: cute.Tensor,
        num_v_chunks: Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        head_idx, dim_block, _ = cute.arch.block_idx()
        dim_idx = dim_block * self.FINALIZE_DIMS + tidx % self.FINALIZE_DIMS
        lane = tidx // self.FINALIZE_DIMS
        maxs = SmemAllocator().allocate_tensor(
            Float32,
            cute.make_layout((self.FINALIZE_LANES, self.FINALIZE_DIMS), stride=(self.FINALIZE_DIMS, 1)),
            byte_alignment=16,
        )
        local_max = Float32(0.0)
        head_base = Int64(head_idx) * Int64(num_v_chunks)
        for chunk_idx in cutlass.range(lane, num_v_chunks, self.FINALIZE_LANES, unroll=4):
            local_max = cute.arch.fmax(
                local_max,
                mVPartial[(head_base + Int64(chunk_idx)) * Int64(self.HEAD_DIM) + Int64(dim_idx)],
            )
        maxs[lane, tidx % self.FINALIZE_DIMS] = local_max
        cute.arch.barrier()
        if tidx < self.FINALIZE_DIMS:
            reduced = Float32(0.0)
            for lane_idx in cutlass.range_constexpr(self.FINALIZE_LANES):
                reduced = cute.arch.fmax(reduced, maxs[lane_idx, tidx])
            mVScale[Int64(head_idx) * Int64(self.HEAD_DIM) + Int64(dim_idx)] = cute.math.div(
                cute.arch.fmax(reduced, Float32(1.0e-3)),
                Float32(448.0),
                full=True,
            )

    _v_scale_finalize_kernel.set_name_prefix("cudnn", remove_cutlass_symbol=True)

    @cute.kernel
    def _quantize_nvfp4_kernel(
        self,
        mX: cute.Tensor,
        mPacked: cute.Tensor,
        mSF: cute.Tensor,
        mMean: cute.Tensor,
        seqlen: Int32,
        num_sf_blocks: Int32,
        smooth: cutlass.Constexpr[bool],
    ):
        tidx, _, _ = cute.arch.thread_idx()
        tile_idx, group_idx, _ = cute.arch.block_idx()
        col = tidx % self.GROUPS_PER_ROW
        seq_idx = tile_idx * _NVFP4_TILE_ROWS + tidx // self.GROUPS_PER_ROW
        scale_e4m3 = Float32(0.0).to(Float8E4M3FN)

        if seq_idx < seqlen:
            row = Int64(group_idx) * Int64(seqlen) + Int64(seq_idx)
            raw = cute.make_rmem_tensor(cute.make_layout((1, NVFP4_SF_VEC_SIZE)), BFloat16)
            cute.autovec_copy(cute.local_tile(mX, (1, NVFP4_SF_VEC_SIZE), (row, col)), raw)
            values = cute.make_rmem_tensor(cute.make_layout((NVFP4_SF_VEC_SIZE,)), Float32)
            if cutlass.const_expr(smooth):
                mean = cute.make_rmem_tensor(cute.make_layout((1, NVFP4_SF_VEC_SIZE)), Float32)
                cute.autovec_copy(cute.local_tile(mMean, (1, NVFP4_SF_VEC_SIZE), (group_idx, col)), mean)
                for elem in cutlass.range_constexpr(NVFP4_SF_VEC_SIZE):
                    values[elem] = raw[0, elem].to(Float32) - mean[0, elem]
            else:
                for elem in cutlass.range_constexpr(NVFP4_SF_VEC_SIZE):
                    values[elem] = raw[0, elem].to(Float32)

            amax = Float32(0.0)
            for elem in cutlass.range_constexpr(NVFP4_SF_VEC_SIZE):
                amax = cute.arch.fmax(amax, cute.arch.fmax(values[elem], -values[elem]))
            scale_e4m3 = cute.arch.fmin(amax / Float32(_E2M1_MAX), Float32(448.0)).to(Float8E4M3FN)
            scale = scale_e4m3.to(Float32)
            divisor = Float32(1.0)
            if scale > Float32(0.0):
                divisor = scale
            # IEEE round-to-nearest division (div.rn) avoids tipping E2M1 midpoint ties.
            for elem in cutlass.range_constexpr(NVFP4_SF_VEC_SIZE):
                values[elem] = values[elem] / divisor
            packed = cute.make_rmem_tensor(cute.make_layout((1, 2)), Uint32)
            packed[0, 0] = _e2m1x8([values[elem] for elem in range(8)])
            packed[0, 1] = _e2m1x8([values[elem] for elem in range(8, 16)])
            cute.autovec_copy(packed, cute.local_tile(mPacked, (1, 2), (row, col)))

        # Store scales directly in SM100 tcgen05 BlockScaledBasicChunk order (1 KB per 128 rows);
        # rows past seqlen store a zero scale.
        sf_block = seq_idx // NVFP4_SF_BLOCK_ROWS
        r = seq_idx - sf_block * NVFP4_SF_BLOCK_ROWS
        within = (col // 4) * 512 + (r % 32) * 16 + (r // 32) * 4 + (col % 4)
        mSF[(Int64(group_idx) * Int64(num_sf_blocks) + Int64(sf_block)) * Int64(1024) + Int64(within)] = scale_e4m3

    _quantize_nvfp4_kernel.set_name_prefix("cudnn", remove_cutlass_symbol=True)

    @cute.kernel
    def _quantize_v_kernel(
        self,
        mV: cute.Tensor,
        mVFp8: cute.Tensor,
        mVScale: cute.Tensor,
        num_heads: Int32,
        seqlen_k: Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        tile_idx, head_idx, batch_idx = cute.arch.block_idx()
        col_lane = tidx % self.V_COL_LANES
        row_in_tile = tidx // self.V_COL_LANES
        seq_idx = tile_idx * self.V_ROWS_PER_CTA + row_in_tile
        if seq_idx < seqlen_k:
            group_idx = batch_idx * num_heads + head_idx
            row = Int64(group_idx) * Int64(seqlen_k) + Int64(seq_idx)
            raw_v = cute.make_rmem_tensor(cute.make_layout((1, self.V_VEC)), BFloat16)
            scales = cute.make_rmem_tensor(cute.make_layout((1, self.V_VEC)), Float32)
            out_v = cute.make_rmem_tensor(cute.make_layout((1, self.V_VEC)), Float8E4M3FN)
            cute.autovec_copy(cute.local_tile(mV, (1, self.V_VEC), (row, col_lane)), raw_v)
            cute.autovec_copy(cute.local_tile(mVScale, (1, self.V_VEC), (head_idx, col_lane)), scales)
            for elem in cutlass.range_constexpr(self.V_VEC):
                reciprocal = cute.math.div(Float32(1.0), scales[0, elem], full=True)
                out_v[0, elem] = (raw_v[0, elem].to(Float32) * reciprocal).to(Float8E4M3FN)
            cute.autovec_copy(out_v, cute.local_tile(mVFp8, (1, self.V_VEC), (row, col_lane)))

    _quantize_v_kernel.set_name_prefix("cudnn", remove_cutlass_symbol=True)

    @cute.jit
    def __call__(
        self,
        mQ: cute.Tensor,
        mK: cute.Tensor,
        mV: cute.Tensor,
        mQ4: cute.Tensor,
        mK4: cute.Tensor,
        mVFp8: cute.Tensor,
        mQSF: cute.Tensor,
        mKSF: cute.Tensor,
        mVScale: cute.Tensor,
        mKPartial: cute.Tensor,
        mKMean: cute.Tensor,
        mVPartial: cute.Tensor,
        batch_size: Int32,
        num_heads: Int32,
        seqlen_q: Int32,
        seqlen_k: Int32,
        num_q_sf_blocks: Int32,
        num_k_sf_blocks: Int32,
        num_k_chunks: Int32,
        seqlen_k_float: Float32,
        stream: cuda.CUstream,
    ):
        num_groups = batch_size * num_heads
        num_v_chunks = batch_size * num_k_chunks

        mQ_rows = self._rows_view(mQ, Int64(num_groups) * Int64(seqlen_q), self.HEAD_DIM)
        mK_rows = self._rows_view(mK, Int64(num_groups) * Int64(seqlen_k), self.HEAD_DIM)
        mV_rows = self._rows_view(mV, Int64(num_groups) * Int64(seqlen_k), self.HEAD_DIM)
        mQ4_rows = self._rows_view(cute.recast_tensor(mQ4, Uint32), Int64(num_groups) * Int64(seqlen_q), self.HEAD_DIM // 8)
        mK4_rows = self._rows_view(cute.recast_tensor(mK4, Uint32), Int64(num_groups) * Int64(seqlen_k), self.HEAD_DIM // 8)
        mVFp8_rows = self._rows_view(mVFp8, Int64(num_groups) * Int64(seqlen_k), self.HEAD_DIM)
        mKMean_rows = self._rows_view(mKMean, num_groups, self.HEAD_DIM)
        mVScale_rows = self._rows_view(mVScale, num_heads, self.HEAD_DIM)

        # 1. Quantize Q immediately (independent of K/V statistics).
        self._quantize_nvfp4_kernel(
            mQ_rows,
            mQ4_rows,
            mQSF,
            mKMean_rows,
            seqlen_q,
            num_q_sf_blocks,
            False,
        ).launch(
            grid=(num_q_sf_blocks * (NVFP4_SF_BLOCK_ROWS // _NVFP4_TILE_ROWS), num_groups, 1),
            block=(self.QUANT_THREADS, 1, 1),
            stream=stream,
        )

        # 2. Reduce K-mean and V-amax in a single pass over K and V.
        self._kv_stats_partial_kernel(
            mK_rows,
            mV_rows,
            mKPartial,
            mVPartial,
            batch_size,
            num_heads,
            seqlen_k,
            num_k_chunks,
        ).launch(
            grid=(num_k_chunks, num_heads, batch_size),
            block=(self.STATS_THREADS, 1, 1),
            smem=2 * self.STATS_ROW_LANES * self.HEAD_DIM * 4,
            stream=stream,
        )

        # 3. Finalize K-mean and V-scale.
        self._k_mean_finalize_kernel(
            mKPartial,
            mKMean,
            num_k_chunks,
            seqlen_k_float,
        ).launch(
            grid=(num_groups, self.HEAD_DIM // self.FINALIZE_DIMS, 1),
            block=(self.FINALIZE_LANES * self.FINALIZE_DIMS, 1, 1),
            smem=self.FINALIZE_LANES * self.FINALIZE_DIMS * 4,
            stream=stream,
        )
        self._v_scale_finalize_kernel(
            mVPartial,
            mVScale,
            num_v_chunks,
        ).launch(
            grid=(num_heads, self.HEAD_DIM // self.FINALIZE_DIMS, 1),
            block=(self.FINALIZE_LANES * self.FINALIZE_DIMS, 1, 1),
            smem=self.FINALIZE_LANES * self.FINALIZE_DIMS * 4,
            stream=stream,
        )

        # 4. Quantize smoothed K to NVFP4 and V to Sage FP8.
        self._quantize_nvfp4_kernel(
            mK_rows,
            mK4_rows,
            mKSF,
            mKMean_rows,
            seqlen_k,
            num_k_sf_blocks,
            True,
        ).launch(
            grid=(num_k_sf_blocks * (NVFP4_SF_BLOCK_ROWS // _NVFP4_TILE_ROWS), num_groups, 1),
            block=(self.QUANT_THREADS, 1, 1),
            stream=stream,
        )
        self._quantize_v_kernel(
            mV_rows,
            mVFp8_rows,
            mVScale_rows,
            num_heads,
            seqlen_k,
        ).launch(
            grid=((seqlen_k + self.V_ROWS_PER_CTA - 1) // self.V_ROWS_PER_CTA, num_heads, batch_size),
            block=(self.V_THREADS, 1, 1),
            stream=stream,
        )


def _ensure_aligned_16(tensor: torch.Tensor) -> torch.Tensor:
    """Copy a contiguous view into 16-byte aligned storage only when its start pointer is misaligned."""
    if tensor.data_ptr() % 16 != 0:
        tensor = tensor.clone()
    return tensor


def _to_dynamic_cute_tensor(tensor: torch.Tensor) -> cute.Tensor:
    if tensor.data_ptr() % 16 != 0:
        raise ValueError(f"Expected 16-byte aligned tensor storage, got data_ptr={tensor.data_ptr():#x}")
    return to_cute_tensor(
        tensor.view(-1),
        assumed_align=16,
        fully_dynamic=True,
        enable_tvm_ffi=False,
    )


def _quantize_nvfp4_qk_sage_v_bhsd(
    q_bhsd: torch.Tensor,
    k_bhsd: torch.Tensor,
    v_bhsd: torch.Tensor,
):
    """Quantize contiguous BF16 BHSD Q/K to NVFP4 (SM100 block-scaled SF layout) and V to Sage FP8.

    Returns ``(q_fp4, k_fp4, v_fp8, q_sf, k_sf, v_scale)`` with:
      - ``q_fp4``: uint8 ``[B, H, Sq, 64]``
      - ``k_fp4``: uint8 ``[B, H, Sk, 64]``
      - ``v_fp8``: float8_e4m3fn ``[B, H, Sk, 128]``
      - ``q_sf``: float8_e4m3fn ``[B, H, ceil(Sq / 128), 1024]``
      - ``k_sf``: float8_e4m3fn ``[B, H, ceil(Sk / 128), 1024]``
      - ``v_scale``: float32 ``[H, 128]``
    """
    tensors = (q_bhsd, k_bhsd, v_bhsd)
    if any(tensor.ndim != 4 for tensor in tensors):
        raise ValueError("Q, K, and V must be rank-4 BHSD tensors")
    if any(tensor.dtype != torch.bfloat16 for tensor in tensors):
        raise TypeError("NVFP4 Q/K + Sage FP8 V quantization requires BF16 inputs")
    if any(not tensor.is_cuda for tensor in tensors):
        raise ValueError("Q, K, and V must be CUDA tensors")
    if any(not tensor.is_contiguous() for tensor in tensors):
        raise ValueError("Q, K, and V must use contiguous BHSD storage")
    if any(tensor.device != q_bhsd.device for tensor in tensors[1:]):
        raise ValueError("Q, K, and V must be on the same CUDA device")

    batch_size, num_heads, seqlen_q, head_dim = q_bhsd.shape
    if batch_size < 1 or num_heads < 1 or seqlen_q < 1:
        raise ValueError("NVFP4 quantization requires positive batch, head, and sequence counts")
    if head_dim != _Nvfp4QuantizerSm100.HEAD_DIM:
        raise ValueError("NVFP4 quantization requires D=128")
    if k_bhsd.shape[:2] != (batch_size, num_heads) or k_bhsd.shape[-1] != head_dim:
        raise ValueError("K must match Q batch, heads, and head dimension")
    if v_bhsd.shape != k_bhsd.shape:
        raise ValueError("V must have the same shape as K")

    seqlen_k = k_bhsd.shape[2]
    if seqlen_k < 1:
        raise ValueError("NVFP4 quantization requires positive batch, head, and sequence counts")

    device = q_bhsd.device
    capability = torch.cuda.get_device_capability(device)
    if capability not in {(10, 0), (10, 3)}:
        raise NotImplementedError(f"SM100 NVFP4 quantization requires SM100 or SM103; got SM{capability[0]}{capability[1]}")

    num_groups = batch_size * num_heads
    num_q_sf_blocks = (seqlen_q + NVFP4_SF_BLOCK_ROWS - 1) // NVFP4_SF_BLOCK_ROWS
    num_k_sf_blocks = (seqlen_k + NVFP4_SF_BLOCK_ROWS - 1) // NVFP4_SF_BLOCK_ROWS
    num_k_chunks = (seqlen_k + _Nvfp4QuantizerSm100.STATS_ROWS_PER_CHUNK - 1) // _Nvfp4QuantizerSm100.STATS_ROWS_PER_CHUNK

    with torch.cuda.device(device):
        q_bhsd = _ensure_aligned_16(q_bhsd)
        k_bhsd = _ensure_aligned_16(k_bhsd)
        v_bhsd = _ensure_aligned_16(v_bhsd)
        q_fp4 = torch.empty((batch_size, num_heads, seqlen_q, head_dim // 2), dtype=torch.uint8, device=device)
        k_fp4 = torch.empty((batch_size, num_heads, seqlen_k, head_dim // 2), dtype=torch.uint8, device=device)
        v_fp8 = torch.empty_like(v_bhsd, dtype=torch.float8_e4m3fn)
        q_sf = torch.empty((batch_size, num_heads, num_q_sf_blocks, 1024), dtype=torch.float8_e4m3fn, device=device)
        k_sf = torch.empty((batch_size, num_heads, num_k_sf_blocks, 1024), dtype=torch.float8_e4m3fn, device=device)
        v_scale = torch.empty((num_heads, head_dim), dtype=torch.float32, device=device)
        k_partial = torch.empty((num_groups, num_k_chunks, head_dim), dtype=torch.float32, device=device)
        k_mean = torch.empty((num_groups, head_dim), dtype=torch.float32, device=device)
        v_partial = torch.empty((num_heads, batch_size * num_k_chunks, head_dim), dtype=torch.float32, device=device)

        runtime_tensors = (
            q_bhsd,
            k_bhsd,
            v_bhsd,
            q_fp4,
            k_fp4,
            v_fp8,
            q_sf,
            k_sf,
            v_scale,
            k_partial,
            k_mean,
            v_partial,
        )
        cute_tensors = tuple(_to_dynamic_cute_tensor(tensor) for tensor in runtime_tensors)
        scalars = (
            Int32(batch_size),
            Int32(num_heads),
            Int32(seqlen_q),
            Int32(seqlen_k),
            Int32(num_q_sf_blocks),
            Int32(num_k_sf_blocks),
            Int32(num_k_chunks),
            Float32(seqlen_k),
        )
        current_stream = cuda.CUstream(torch.cuda.current_stream(device).cuda_stream)
        compile_key = (device.index, capability)
        if compile_key not in _quantize_nvfp4_qk_sage_v_bhsd.compile_cache:
            _quantize_nvfp4_qk_sage_v_bhsd.compile_cache[compile_key] = cute.compile(
                _Nvfp4QuantizerSm100(),
                *cute_tensors,
                *scalars,
                cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=False),
            )
        _quantize_nvfp4_qk_sage_v_bhsd.compile_cache[compile_key](
            *cute_tensors,
            *scalars,
            current_stream,
        )

    return q_fp4, k_fp4, v_fp8, q_sf, k_sf, v_scale


_quantize_nvfp4_qk_sage_v_bhsd.compile_cache = {}

__all__ = []
