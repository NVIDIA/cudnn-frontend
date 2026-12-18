# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
#
# Adapted from FlashInfer batch_invariant/{schedule,heuristic,api}.py (e2d163fb3d46).

"""Select the arithmetic from the weight geometry and the placement from the device and input layout."""

import logging
from dataclasses import dataclass
from functools import lru_cache

from cudnn._device import device_info, execution_context

from ._formats import FP8_BLOCKSCALE_FMTS, MX_MIXED_FMTS, chunk_unit
from ._heuristic import DECODE_M, PART_TABLE, TOKEN_BOX_ROWS, decode_sane, estimate_cycles
from ._knobs import CLUSTER_K_DENSE, CLUSTERS, Knobs, can_implement, knob_product, widen_ok, widen_tmem_ok

logger = logging.getLogger(__name__)


SPLIT_MIN_CTAS = 256  # below this many N tiles at 32 wide, a K split is considered
SPLIT_MAX_CHUNKS = 128
SPLIT_MIN_KC = 256  # elements of K per chunk at least
# the mixed classes' chunk rule: the MX rule with a lower bound of MIXED_SPLIT_MIN_CHUNKS chunks for narrow, long weights -- at most
# MIXED_SPLIT_MAX_N columns (so few weight tiles that the unsplit kernel runs on a fraction of the part) and at least MIXED_SPLIT_MIN_K
# elements of K in whole runs of MIXED_SPLIT_MIN_CHUNKS granules; declared empirical, the same on every part, a function of (N, K) only
MIXED_SPLIT_MAX_N = 512
MIXED_SPLIT_MIN_K = 16384
MIXED_SPLIT_MIN_CHUNKS = 8
# bf16 weights of at most CHAIN_MAX_N columns (routers): split K, as far as the granules and SPLIT_MAX_CHUNKS allow, until no
# chunk's fp32 chain exceeds CHAIN_MAX_K elements. Decode on such a weight is bound by that chain; on wider weights the in-CTA fold's cost at large M outweighs it
CHAIN_MAX_K = 2048
CHAIN_MAX_N = 256
# tf32 weights (routers): the same rule at half the chain (twice the bytes per element) and up to TF32_CHAIN_MAX_N columns
TF32_CHAIN_MAX_K = 1024
TF32_CHAIN_MAX_N = 2048
# `widen_in_kernel`: the in-kernel widen up to TF32_WIDEN_KERNEL_DECODE_M rows on weights up to TF32_WIDEN_KERNEL_MAX_N columns,
# and from TF32_WIDEN_KERNEL_NARROW_M rows (and TF32_WIDEN_KERNEL_NARROW_MIN_MK activation elements) on weights up to
# TF32_WIDEN_KERNEL_NARROW_N columns
TF32_WIDEN_KERNEL_MAX_N = 2048
TF32_WIDEN_KERNEL_DECODE_M = 32
# a BF16 activation of at least TF32_WIDEN_TMEM_MIN_MK elements (and TF32_WIDEN_TMEM_MIN_M rows) is widened into tensor memory
# where a placement allows it: the cast pass's extra FP32 round trip grows with M*K, the converter's per-tile fill does not.
# Weights from TF32_WIDEN_TMEM_WIDE_N columns amortize it sooner; under TF32_WIDEN_TMEM_NARROW_N columns half the TMEM tile is
# idle, so short K (under TF32_WIDEN_TMEM_NARROW_K) needs TF32_WIDEN_TMEM_NARROW_MIN_MK
TF32_WIDEN_TMEM_MIN_M = 256
TF32_WIDEN_TMEM_MIN_MK = 2**21
TF32_WIDEN_TMEM_WIDE_N = 1024
TF32_WIDEN_TMEM_WIDE_MIN_MK = 3 * 2**18
TF32_WIDEN_TMEM_NARROW_N = 64
TF32_WIDEN_TMEM_NARROW_K = 4096
TF32_WIDEN_TMEM_NARROW_MIN_MK = 2**23
TF32_WIDEN_TMEM_WIDE_TILE_MAX_MN = 2**20
TF32_WIDEN_KERNEL_NARROW_N = 256
TF32_WIDEN_KERNEL_NARROW_M = 1024
TF32_WIDEN_KERNEL_NARROW_MIN_MK = 2**21
# bytes of weight per smem stage the widened decode placement aims at: below it the per-stage hand-off, not the stream, paces a CTA
TF32_STAGE_B_BYTES = 16384
# ... and the most bytes one stage (FP32 A rows, BF16 landing, weight) may take, so the ring keeps several stages in flight
TF32_STAGE_MAX_BYTES = 49152
# the widened path folds more chunks than this in a cluster only while its clusters fill at most half the SMs (measured: 8-CTA
# clusters on every SM run slower than the workspace split)
TF32_DECODE_MAX_CLUSTER_K = 4


def chunks_for(N: int, K: int, in_fmt: str = "bf16") -> int:
    """Choose power-of-two K chunks from the weight shape, aligned to the format's MMA and scale-factor granules."""
    if in_fmt in FP8_BLOCKSCALE_FMTS:
        return 1  # the block-scale class has no split variant: its block fold already partitions K
    step = chunk_unit(in_fmt)  # the format's MMA step; for the block-scaled classes also a whole scale-factor atom column
    if N <= 0 or -(-N // 32) >= SPLIT_MIN_CTAS:
        return 1
    budget = K // (16 * N)
    C = 1
    while min(budget, SPLIT_MAX_CHUNKS) >= C * 2 and K % (step * C * 2) == 0 and K // (C * 2) >= SPLIT_MIN_KC:
        C *= 2
    chain = {"bf16": (CHAIN_MAX_N, CHAIN_MAX_K), "tf32": (TF32_CHAIN_MAX_N, TF32_CHAIN_MAX_K)}.get(in_fmt)
    if chain and N <= chain[0]:
        while K // C > chain[1] and C * 2 <= SPLIT_MAX_CHUNKS and K % (step * C * 2) == 0 and K // (C * 2) >= SPLIT_MIN_KC:
            C *= 2
    if in_fmt in MX_MIXED_FMTS and N <= MIXED_SPLIT_MAX_N and K >= MIXED_SPLIT_MIN_K and K % (MIXED_SPLIT_MIN_CHUNKS * step) == 0:
        C = max(C, MIXED_SPLIT_MIN_CHUNKS)
    return C


#: The sm_107 instructions' classes of the MX formats (the sm_100 / sm_103 instructions' classes elsewhere).
MX_SM107_CLASS = {
    "mxfp8": "mxfp8_k64",
    "mxfp4": "mxfp4_k128",
    "mxfp4w8a": "mxfp4w8a_k64",
}


def mx_class_for(base: str, family: str) -> str:
    """SM107 uses its native MX instruction width for every batch size."""
    return MX_SM107_CLASS.get(base, base) if family == "sm_107" else base


def fp4_class_for(N: int, K: int, family: str) -> str:
    """The NVFP4 class a part runs for a weight shape: on the sm_107 parts the sm_107 instruction's class (128 elements per
    step, ``nvfp4_k128``) for every weight shape whose chunk rule at that step is unsplit, the sm_100 instruction's class
    (``nvfp4``) for the split shapes; ``nvfp4`` elsewhere. A function of (N, K) and the architecture family only, never of M
    (a token's bits may not depend on the batch), so a weight that takes the wider step at prefill takes it at decode too."""
    if family == "sm_107" and chunks_for(N, K, "nvfp4_k128") == 1:
        return "nvfp4_k128"
    return "nvfp4"


@dataclass(frozen=True)
class Geometry:
    fmt: str
    chunks: int
    knobs: Knobs
    total_clusters: int
    resident_clusters: int
    #: tf32 with a BF16 activation: "kernel" (converter warps widen it in shared memory), "tmem" (converter warps widen it
    #: into tensor memory, which the MMA reads as A), "resident" (the whole chunk widened once into shared memory) or
    #: "prepass" (a cast kernel widens it into the workspace and the GEMM reads FP32); "" otherwise. All read the same
    #: values, so the bits are the same.
    widen: str = ""
    b_prefetch_tiles: int = 0  # the bf16 kernel's early release and weight L2 prefetch (BlockGemm.b_prefetch_tiles)


@lru_cache(maxsize=None)
def _active_clusters(device, size):
    """Cache successful occupancy queries. A transient driver or context error is retried on the next plan."""
    from cutlass.utils import HardwareInfo

    with execution_context(None, device):
        count = int(HardwareInfo(device_id=device).get_max_active_clusters(size))
    if count <= 0:
        raise ValueError(f"invalid active cluster count {count}")
    return count


def _hardware(device):
    info = device_info(device)
    family = {(10, 0): "sm_100", (10, 3): "sm_103", (10, 7): "sm_107"}.get(info.compute_capability)
    if family is None:
        raise NotImplementedError(f"batch_invariant_gemm requires SM100, SM103 or SM107, got {info.compute_capability}")
    part = PART_TABLE[family]
    capacity = {}
    for size in sorted({cm * cn for cm, cn in CLUSTERS} | set(CLUSTER_K_DENSE)):
        try:
            capacity[size] = _active_clusters(device, size)
        except (RuntimeError, ValueError) as exc:
            nominal = dict(part.capacity)[size]
            capacity[size] = max(1, round(nominal * info.sm_count / part.sm_count))
            logger.warning(
                "batch_invariant_gemm could not query occupancy for cluster size %d on device %d, using %d clusters: %s", size, device, capacity[size], exc
            )
    return part, info.sm_count, info.l2_cache_bytes, capacity


def _instruction_format(in_fmt, n, k, family):
    if in_fmt == "e4m3_block128":
        return "e4m3_bs"
    if in_fmt == "nvfp4":
        return fp4_class_for(n, k, family)
    return mx_class_for(in_fmt, family)


def _decode_tile_n(m: int, n: int, chunks: int, sm_count: int) -> int:
    """The widened decode placement's tile N: the narrowest of at least 32 whose tiles fit one wave."""
    return next((tn for tn in (32, 64, 128, 256) if -(-m // 64) * -(-n // tn) * chunks <= sm_count), 256)


def _decode_folds_in_cluster(m: int, n: int, chunks: int, sm_count: int) -> bool:
    """Whether the widened decode placement folds the chunks in a cluster (else it takes the workspace split)."""
    return chunks <= TF32_DECODE_MAX_CLUSTER_K or -(-m // 64) * -(-n // _decode_tile_n(m, n, chunks, sm_count)) * chunks <= sm_count // 2


def widen_in_kernel(m: int, n: int, k: int, chunks: int, sm_count: int) -> bool:
    """Where a BF16 activation is widened (measured, B300 / B200). In the kernel each N tile widens its own copy of A on the
    1-CTA instruction; the cast pass widens A once, at the cost of a launch and 6 bytes per element of traffic. The kernel wins at decode when its placement folds the chunks in a cluster (with
    the workspace split the cast pass is level or ahead), and when one or two N tiles cover the weight at large M."""
    if n > TF32_WIDEN_KERNEL_MAX_N:
        return False
    if m <= TF32_WIDEN_KERNEL_DECODE_M:
        return _decode_folds_in_cluster(m, n, chunks, sm_count)
    return n <= TF32_WIDEN_KERNEL_NARROW_N and m >= TF32_WIDEN_KERNEL_NARROW_M and m * k >= TF32_WIDEN_KERNEL_NARROW_MIN_MK


def _router_decode(m, n, k, b_major, chunks, part, capacity):
    """BF16 activations and TF32 weights on SM103. Keep the weight's chunk count and ordered workspace fold.

    For a handful of tokens the whole A chunk fits in shared memory. A single tile per block is essential here:
    the epilogue warps help load A once, before they take their usual role. For larger batches amortize the
    cost of converting 128 rows by feeding the MMA from TMEM. Target a wave of 128 blocks. For narrow N
    tiles, doubling the K stage halves the number of hand-offs between the TMA, converter and MMA warps.
    """
    if part.family != "sm_103" or b_major != "k" or n != 512 or m > 512 or chunks not in (8, 16) or capacity[1] < 128:
        return None
    if k % (32 * chunks) or not 512 <= k // chunks <= 576:
        return None
    if m * chunks <= 128:
        widen = "resident"
        tm, tn = 64, n * chunks // 128
    else:
        widen = "tmem"
        tm = 128
        target = -(-m // tm) * n * chunks // 128
        # Beyond one wave, two complete passes at 128 beat the padded 192-wide pass.
        tn = target if target in (32, 64, 192) else 128
    kb = 64 if widen == "tmem" and tn <= 64 else 0
    knobs = Knobs((tm, tn), (1, 1), use_2cta_instrs=False, k_block=kb)
    if not can_implement(knobs, m, n, k, b_major, chunks, "tf32"):
        return None
    return widen, knobs


def _ctas(m, n, knobs):
    return -(-m // knobs.cta_tile_mn[0]) * -(-n // knobs.cta_tile_mn[1]) * knobs.cluster_k


def _widened_decode(candidates, m, n, chunks, sm_count):
    """The widened tf32 decode placement: the 64-row 1-CTA instruction with the in-cluster fold of every chunk (the workspace
    split past TF32_DECODE_MAX_CLUSTER_K chunks on a grid filling more than half the SMs), the narrowest
    tile N of at least 32 whose tiles fit one wave, and the k-tile that gives one smem stage TF32_STAGE_B_BYTES of weight
    within TF32_STAGE_MAX_BYTES in all (the widest below that). None when no such record is a candidate (the cost model places
    those)."""
    tm = 64
    tn = _decode_tile_n(m, n, chunks, sm_count)
    rows = min(tm, max(8, 1 << (m - 1).bit_length()))  # the A box rows (`kernel._a_box_rows`): FP32 ring + BF16 landing per K
    want = min(128, max(32, TF32_STAGE_B_BYTES // (4 * tn)), TF32_STAGE_MAX_BYTES // (6 * rows + 4 * tn))
    # the in-cluster fold of every chunk, or the workspace split where that cluster would be too wide for the grid
    ck = chunks if _decode_folds_in_cluster(m, n, chunks, sm_count) else 1
    pool = [c for c in candidates if c.mma_tiler_mn == (tm, tn) and c.cluster_k == ck and not c.cta_chunks and c.raster_along == "m" and c.swizzle_size == 1]
    if not pool:
        return None
    kb = min({c.k_block or 32 for c in pool}, key=lambda kb: (kb > want, -kb))
    return next(c for c in pool if (c.k_block or 32) == kb)


def tf32_admits(knobs, m, n, k, b_major, chunks, widen):
    """Whether the kernel runs the tf32 record ``knobs`` with the widen ``widen`` ("" for an FP32 activation or the cast pass)."""
    if not can_implement(knobs, m, n, k, b_major, chunks, "tf32"):
        return False
    if widen == "tmem":
        return widen_tmem_ok(knobs, k, b_major, chunks)
    if widen == "kernel":
        return widen_ok(knobs, k, b_major, chunks)
    return not knobs.k_block


def _tf32_candidates(m, n, k, b_major, chunks, widen):
    """The tf32 records the cost model ranks for the widen ``widen``: those the kernel runs (``tf32_admits``)."""
    candidates = [knobs for knobs in knob_product(cta_chunks=chunks > 1, in_fmt="tf32") if tf32_admits(knobs, m, n, k, b_major, chunks, widen)]
    if widen == "tmem" and not (chunks == 1 or m * n <= TF32_WIDEN_TMEM_WIDE_TILE_MAX_MN):
        # a 192-wide tile wins only on a one-chunk K or a small grid; elsewhere the cost model ranks it ahead of the faster 128-wide one
        candidates = [c for c in candidates if c.tile_n <= 128]
    return candidates


def candidates_for(m, n, k, b_major, fmt, chunks, sm_count, widen=""):
    """The records the kernel admits for the shape and the widen ``widen`` (``Geometry.widen``); the cost model picks among them."""
    if fmt != "tf32":
        return [knobs for knobs in knob_product(cta_chunks=chunks > 1, in_fmt=fmt) if can_implement(knobs, m, n, k, b_major, chunks, fmt)]
    candidates = _tf32_candidates(m, n, k, b_major, chunks, widen)
    if widen == "kernel":
        candidates = [c for c in candidates if c.cluster_k <= TF32_DECODE_MAX_CLUSTER_K or _ctas(m, n, c) <= sm_count // 2] or candidates
    return candidates


def _pick(m, n, k, b_major, fmt, chunks, part, sm_count, l2, capacity, widen=""):
    widen_a = widen == "kernel"
    candidates = candidates_for(m, n, k, b_major, fmt, chunks, sm_count, widen)
    if not candidates:
        raise NotImplementedError(f"no batch_invariant_gemm placement for {(m, n, k)} in {fmt}, layout {b_major}, chunks {chunks}")
    if widen_a and m <= TF32_WIDEN_KERNEL_DECODE_M:
        knobs = _widened_decode(candidates, m, n, chunks, sm_count)
        if knobs is not None:
            return knobs
    swapped = any(knobs.swap_ab for knobs in candidates)
    blockscale = fmt in FP8_BLOCKSCALE_FMTS
    guarded = [knobs for knobs in candidates if decode_sane(knobs, m, swapped, blockscale)]
    if fmt == "bf16" and m <= DECODE_M and part.cta_stream_bytes_per_clk:
        # at decode the weight is the only HBM stream and cluster_m == 1 never multicasts it; an N cluster multicasts only
        # the token rows, which the L2 serves anyway, and constrains co-scheduling, so its (1, 1) twin dominates it
        guarded = [knobs for knobs in guarded if knobs.cluster_n == 1] or guarded
    if blockscale and m <= TOKEN_BOX_ROWS // 4:
        wide = [knobs for knobs in guarded if knobs.cluster_n == 4 and -(-n // (4 * knobs.tile_n)) <= capacity[4]]
        guarded = wide or guarded

    # min preserves enumeration order for ties, including the order of raster and swizzle choices.
    partials = (fmt == "bf16" and n <= CHAIN_MAX_N) or (fmt == "tf32" and n <= TF32_CHAIN_MAX_N)
    return min(guarded or candidates, key=lambda knobs: estimate_cycles(knobs, m, n, k, chunks, fmt, part, sm_count, capacity, l2, partials))


def select_schedule(m, n, k, b_major, device, *, in_fmt="bf16", batch=1, widen_a=False, widen=None):
    """Select the instruction, chunk fold, persistent tile order and grid for a graph plan. ``widen_a``: the tf32 class with
    a BF16 activation; ``Geometry.widen`` says where it is widened. The chunk count is the FP32 activation's, so both give
    the same bits. ``widen``: place the widen there instead of where the cost model would (the A_WIDEN knob); a choice the
    shape cannot take raises NotImplementedError."""
    if widen is not None and not widen_a:
        raise NotImplementedError("batch_invariant_gemm: A_WIDEN applies to an FP32 weight with a BF16 activation only")
    if min(m, n, k, batch) <= 0 or max(m, n, k, batch) >= 2**31:
        raise NotImplementedError("batch_invariant_gemm requires positive int32 dimensions")
    part, sm_count, l2, capacity = _hardware(device)
    return _schedule_for_profile(m, n, k, b_major, in_fmt, batch, part, sm_count, l2, tuple(sorted(capacity.items())), widen_a, widen)


def _place_widen(m, n, k, b_major, chunks, sm_count):
    """Where the cost model widens a BF16 activation (the bits do not depend on it)."""
    if n >= TF32_WIDEN_TMEM_WIDE_N:
        min_mk = TF32_WIDEN_TMEM_WIDE_MIN_MK
    elif n < TF32_WIDEN_TMEM_NARROW_N and k < TF32_WIDEN_TMEM_NARROW_K:
        min_mk = TF32_WIDEN_TMEM_NARROW_MIN_MK
    else:
        min_mk = TF32_WIDEN_TMEM_MIN_MK
    if m >= TF32_WIDEN_TMEM_MIN_M and m * k >= min_mk and _tf32_candidates(m, n, k, b_major, chunks, "tmem"):
        return "tmem"
    return "kernel" if widen_in_kernel(m, n, k, chunks, sm_count) else "prepass"


@lru_cache(maxsize=4096)
def _schedule_for_profile(m, n, k, b_major, in_fmt, batch, part, sm_count, l2, capacities, widen_a=False, widen=None):
    # Key the placement by queried hardware facts so a plan built with nominal occupancy
    # does not mask a subsequent successful occupancy query.
    capacity = dict(capacities)
    fmt = _instruction_format(in_fmt, n, k, part.family)
    chunks = chunks_for(n, k, fmt)
    decode = None
    if widen is None and widen_a and fmt == "tf32" and batch == 1:
        decode = _router_decode(m, n, k, b_major, chunks, part, capacity)
    if decode is not None:
        widen, knobs = decode
    else:
        if widen is None:
            widen = _place_widen(m, n, k, b_major, chunks, sm_count) if widen_a else ""
        knobs = _pick(m, n, k, b_major, fmt, chunks, part, sm_count, l2, capacity, widen)
    pm, pn = (n, m) if knobs.swap_ab else (m, n)
    cm, cn = knobs.cluster_shape_mn
    rows, cols = knobs.cta_tile_mn
    clusters_m = -(-pm // (rows * cm))
    clusters_n = -(-pn // (cols * cn))
    # Split BMM launches each batch separately. The tensor's third dimension indexes
    # workspace partials for a workspace fold and independent products for unsplit BMM.
    planes = batch if chunks == 1 else chunks if not knobs.cta_chunks and knobs.cluster_k == 1 else 1
    total = clusters_m * clusters_n * planes
    size = cm * cn * knobs.cluster_k
    resident = min(total, capacity[size])
    assert widen != "resident" or total == resident, "the entire A chunk is loaded only for the first tile"
    # The in-cluster fold launches all its output tiles on grid.z with adjacent K collaborators.
    advance = total if knobs.cluster_k > 1 else resident
    slow_axis = clusters_m if knobs.raster_along == "m" else clusters_n
    if max(total * size, total - 1 + advance, slow_axis * knobs.swizzle_size) >= 2**31:
        raise NotImplementedError("batch_invariant_gemm matrix geometry exceeds the persistent scheduler's int32 counters")
    workspace_split = chunks > 1 and not knobs.cta_chunks and knobs.cluster_k == 1
    b_prefetch = part.decode_b_prefetch_tiles if fmt == "bf16" and m <= DECODE_M and not workspace_split else 0
    return Geometry(fmt, chunks, knobs, total, resident, widen, b_prefetch)
