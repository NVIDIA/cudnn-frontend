# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tile and pipeline schedule for the SM120 NVFP4 class."""

from dataclasses import dataclass

from cudnn.frost import device as devices

from .._formats import chunk_unit
from .._schedule import chunks_for

_INT32_MAX = 2**31 - 1
_INT64_MAX = 2**63 - 1
_LDA_UNSET = object()

TILE_M: int = 128
TILE_N: int = 128
STEP_K: int = 64
SF_VEC: int = 16
WARPS_PER_CTA: int = 4
THREADS: int = WARPS_PER_CTA * 32
PIPE_DMA_WARP_ID: int = WARPS_PER_CTA
PIPE_THREADS: int = (WARPS_PER_CTA + 1) * 32
SM120_SMEM_CAPACITY_BYTES: int = 101376
SMEM_RESERVE_BYTES: int = 1024
SMEM_BUDGET_BYTES: int = SM120_SMEM_CAPACITY_BYTES - SMEM_RESERVE_BYTES


@dataclass(frozen=True)
class Tile:
    rows: int
    cols: int


@dataclass(frozen=True)
class Sm120Schedule:
    chunks: int
    tile: Tile
    ab_stage: int
    max_active_ctas: int


def _align_up(n: int, align: int) -> int:
    return ((n + align - 1) // align) * align


def shared_storage_bytes(ab_stage: int) -> int:
    return _align_up(ab_stage * 2 * 8, 1024) + _align_up(ab_stage * 4096, 1024) * 2 + _align_up(ab_stage * 512, 1024) * 2


def max_pipeline_stages(budget_bytes: int = SMEM_BUDGET_BYTES) -> int:
    stages = 1
    while shared_storage_bytes(stages + 1) <= budget_bytes:
        stages += 1
    return stages


def _validate_geometry(m: int, n: int, k: int, chunks: int, max_active_ctas: int, *, lda=_LDA_UNSET, ab_stage=None) -> int:
    try:
        m, n, k, chunks, max_active_ctas = (value.__index__() for value in (m, n, k, chunks, max_active_ctas))
    except (TypeError, AttributeError):
        raise NotImplementedError("batch_invariant_gemm requires integer geometry") from None
    if lda is not _LDA_UNSET:
        try:
            lda = lda.__index__()
        except (TypeError, AttributeError):
            raise NotImplementedError("batch_invariant_gemm requires a positive int64 leading dimension") from None
    if min(m, n, k) <= 0 or max(m, n, k) > _INT32_MAX:
        raise NotImplementedError("batch_invariant_gemm requires positive int32 dimensions")
    if n % 8 != 0 or k % 32 != 0:
        raise NotImplementedError("batch_invariant_gemm NVFP4 on SM120 requires N divisible by 8 and K divisible by 32")
    if lda is not _LDA_UNSET:
        if lda <= 0 or lda > _INT64_MAX:
            raise NotImplementedError("batch_invariant_gemm requires a positive int64 leading dimension")
        if lda < k or lda % 32 != 0:
            raise NotImplementedError("batch_invariant_gemm requires aligned K and row-major A with 16-byte aligned rows")
        a_storage_bytes = (m - 1) * (lda // 2) + k // 2
        if a_storage_bytes > _INT64_MAX:
            raise NotImplementedError("batch_invariant_gemm input byte extent exceeds int64")
    if chunks < 1:
        raise NotImplementedError("batch_invariant_gemm requires a positive chunk count")
    if chunks != 1 and k % (chunk_unit("nvfp4") * chunks) != 0:
        raise NotImplementedError(f"batch_invariant_gemm: K={k} does not divide into {chunks} chunks")
    if max_active_ctas <= 0 or max_active_ctas > _INT32_MAX:
        raise NotImplementedError("batch_invariant_gemm requires a positive int32 active CTA count")
    if ab_stage is not None:
        try:
            ab_stage = ab_stage.__index__()
        except (TypeError, AttributeError):
            raise NotImplementedError("batch_invariant_gemm requires an integer pipeline stage count") from None
        if ab_stage < 1 or ab_stage > max_pipeline_stages():
            raise NotImplementedError("batch_invariant_gemm requires ab_stage within the SM120 SMEM budget")
    rows_pad_a = _align_up(m, TILE_M)
    rows_pad_b = _align_up(n, TILE_N)
    k_pad = _align_up(k, STEP_K)
    if max(rows_pad_a, rows_pad_b, k_pad) > _INT32_MAX:
        raise NotImplementedError("batch_invariant_gemm padded geometry exceeds the kernel's int32 extents")
    tiles_m = (m + TILE_M - 1) // TILE_M
    tiles_n = (n + TILE_N - 1) // TILE_N
    k_steps = (k + STEP_K - 1) // STEP_K
    if k_steps < chunks:
        raise NotImplementedError(f"batch_invariant_gemm: K={k} does not provide a step for each of {chunks} chunks")
    l_mode = max(1, chunks)
    total = tiles_m * tiles_n * l_mode
    resident = min(total, max_active_ctas)
    if max(total, total - 1 + resident, tiles_m) > _INT32_MAX:
        raise NotImplementedError("batch_invariant_gemm matrix geometry exceeds the persistent scheduler's int32 counters")
    workspace_bytes = chunks * m * n * 4 if chunks > 1 else 0
    if workspace_bytes > _INT64_MAX:
        raise NotImplementedError("batch_invariant_gemm workspace exceeds int64")
    return workspace_bytes


def sm120_class(n: int, k: int) -> tuple[int, int]:
    chunks = chunks_for(n, k, "nvfp4")
    return chunks, ((k + STEP_K - 1) // STEP_K) // chunks


def sm120_schedule(m: int, n: int, k: int, device: int) -> Sm120Schedule:
    if min(m, n, k) <= 0 or max(m, n, k) >= 2**31:
        raise NotImplementedError("batch_invariant_gemm requires positive int32 dimensions")
    if n % 8 != 0 or k % 32 != 0:
        raise NotImplementedError("batch_invariant_gemm NVFP4 on SM120 requires N divisible by 8 and K divisible by 32")
    chunks = chunks_for(n, k, "nvfp4")
    if chunks != 1 and k % (chunk_unit("nvfp4") * chunks) != 0:
        raise NotImplementedError(f"batch_invariant_gemm: K={k} does not divide into {chunks} chunks")
    ab_stage = max_pipeline_stages()
    sms = devices.multiprocessor_count(device)
    _validate_geometry(m, n, k, chunks, sms)
    return Sm120Schedule(chunks=chunks, tile=Tile(TILE_M, TILE_N), ab_stage=ab_stage, max_active_ctas=sms)
