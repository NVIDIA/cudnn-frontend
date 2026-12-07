# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.


from __future__ import annotations

import cutlass
import cutlass.cute as cute
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import dsl_user_op

from .block_scan import block_prefix_sum_kernel, fence_acq_rel_cta, warp_scan

"""
top-k varlen utils. could be used by prefill and decode phase.
"""


DETERMINISTIC_BITMAP_MAX_NUM_COLS = 262144


def resolve_deterministic_ordering(max_num_cols: int, deterministic: bool, ordering: str) -> str:
    """Resolve the internal canonical-ordering strategy for one specialization."""
    if ordering not in ("auto", "bitmap", "bitonic"):
        raise ValueError("deterministic_ordering must be 'auto', 'bitmap', or 'bitonic'")
    if not deterministic:
        if ordering != "auto":
            raise ValueError("deterministic_ordering requires deterministic=True")
        return "auto"
    if ordering == "auto":
        return "bitmap" if max_num_cols <= DETERMINISTIC_BITMAP_MAX_NUM_COLS else "bitonic"
    return ordering


@dsl_user_op
def atomicAdd(dst_ptr: cute.Pointer, val: cutlass.Int32, *, loc=None, ip=None) -> cutlass.Int32:
    """System-scope relaxed atomic add (drop-in for the deprecated
    ``cutlass.utils.distributed.atomicAdd``)."""
    return cute.arch.atomic_add(dst_ptr.llvm_ptr, val, sem="relaxed", scope="sys", loc=loc, ip=ip)


@dsl_user_op
def atomicAdd_cta(dst_ptr: cute.Pointer, val: cutlass.Int32, *, loc=None, ip=None) -> cutlass.Int32:
    """CTA-scoped relaxed atomic add for shared-memory counters and histograms."""
    return cute.arch.atomic_add(dst_ptr.llvm_ptr, val, sem="relaxed", scope="cta", loc=loc, ip=ip)


@dsl_user_op
def atomicMin_cta(dst_ptr: cute.Pointer, val: cutlass.Int32, *, loc=None, ip=None) -> cutlass.Int32:
    """CTA-scoped relaxed atomic signed min for shared-memory bounds."""
    return cute.arch.atomic_min(dst_ptr.llvm_ptr, val, sem="relaxed", scope="cta", loc=loc, ip=ip)


@dsl_user_op
def atomicMax_cta(dst_ptr: cute.Pointer, val: cutlass.Int32, *, loc=None, ip=None) -> cutlass.Int32:
    """CTA-scoped relaxed atomic signed max for shared-memory bounds."""
    return cute.arch.atomic_max(dst_ptr.llvm_ptr, val, sem="relaxed", scope="cta", loc=loc, ip=ip)


@dsl_user_op
def atomicAnd_cta(dst_ptr: cute.Pointer, val: cutlass.Int32, *, loc=None, ip=None) -> cutlass.Int32:
    """CTA-scoped relaxed atomic bitwise AND for shared-memory masks."""
    return cute.arch.atomic_and(dst_ptr.llvm_ptr, val, sem="relaxed", scope="cta", loc=loc, ip=ip)


@dsl_user_op
def atomicOr_cta(dst_ptr: cute.Pointer, val: cutlass.Int32, *, loc=None, ip=None) -> cutlass.Int32:
    """CTA-scoped relaxed atomic bitwise OR for shared-memory masks."""
    return cute.arch.atomic_or(dst_ptr.llvm_ptr, val, sem="relaxed", scope="cta", loc=loc, ip=ip)


def half_as_ushort(half_val):
    """Interpret FP16 value as uint16 bit pattern"""
    return llvm.bitcast(cutlass.Uint16.mlir_type, half_val.ir_value())


def float_as_uint32(float_val):
    """Interpret FP32 value as uint32 bit pattern"""
    return llvm.bitcast(cutlass.Uint32.mlir_type, float_val.ir_value())


@cute.jit
def _warp_flush_sum(local_sum: cutlass.Int32, s_sum_ptr):
    """Reduce thread-local integer sums across the warp and accumulate to SMEM."""
    if cute.arch.vote_any_sync(local_sum != cutlass.Int32(0)):
        w_sum = cutlass.Int32(cute.arch.warp_redux_sync(local_sum, kind="add"))
        if cute.arch.lane_idx() == cutlass.Int32(0):
            atomicAdd_cta(s_sum_ptr, w_sum)


@cute.jit
def _warp_flush_and_or(local_and: cutlass.Int32, local_or: cutlass.Int32, has_any: cutlass.Boolean, s_and_ptr, s_or_ptr):
    """Reduce thread-local AND/OR masks across the warp and commit to SMEM."""
    bm = cutlass.Uint32(cute.arch.vote_ballot_sync(has_any))
    if bm != cutlass.Uint32(0):
        v_and = cutlass.select_(has_any, local_and, cutlass.Int32(-1))
        v_or = cutlass.select_(has_any, local_or, cutlass.Int32(0))
        w_and = cutlass.Int32(cute.arch.warp_redux_sync(v_and, kind="and"))
        w_or = cutlass.Int32(cute.arch.warp_redux_sync(v_or, kind="or"))
        if cute.arch.lane_idx() == cutlass.Int32(0):
            atomicAnd_cta(s_and_ptr, w_and)
            atomicOr_cta(s_or_ptr, w_or)


@cute.jit
def _warp_flush_minmax(local_min: cutlass.Int32, local_max: cutlass.Int32, has_any: cutlass.Boolean, s_min_ptr, s_max_ptr):
    """Reduce thread-local min/max column indices across the warp and commit to SMEM."""
    bm = cutlass.Uint32(cute.arch.vote_ballot_sync(has_any))
    if bm != cutlass.Uint32(0):
        v_min = cutlass.select_(has_any, local_min, cutlass.Int32(0x7FFFFFFF))
        v_max = cutlass.select_(has_any, local_max, cutlass.Int32(-1))
        w_min = cutlass.Int32(cute.arch.warp_redux_sync(v_min, kind="min"))
        w_max = cutlass.Int32(cute.arch.warp_redux_sync(v_max, kind="max"))
        if cute.arch.lane_idx() == cutlass.Int32(0):
            atomicMin_cta(s_min_ptr, w_min)
            atomicMax_cta(s_max_ptr, w_max)


class IndexerTopKKernelVarlen:
    def __init__(
        self,
        dtype: cutlass.Numeric,
        max_num_cols: int,
        top_k: int,
        num_copy_bits: int = 256,
        return_val: bool = True,
        enable_multi_cta: bool = False,
        chunk_size_per_cta: int = 16384,
        num_ctas_per_row: int = 1,
        merge_blocks: bool = False,
        tie_break: int = 0,
        deterministic: bool = False,
        deterministic_ordering: str = "auto",
        large_occupancy: bool = False,
    ):
        self.dtype = dtype
        self.max_num_cols = max_num_cols
        self.top_k = top_k
        self.num_copy_bits = num_copy_bits
        self.enable_multi_cta = enable_multi_cta
        self.chunk_size_per_cta = chunk_size_per_cta
        self.num_ctas_per_row = num_ctas_per_row
        self.merge_blocks = merge_blocks
        self.tie_break = tie_break
        self.deterministic = deterministic
        self.deterministic_ordering = resolve_deterministic_ordering(max_num_cols, deterministic, deterministic_ordering)
        if tie_break not in (0, 1, 2):
            raise ValueError("tie_break must be 0 (none), 1 (small), or 2 (large)")
        if tie_break and merge_blocks:
            raise ValueError("tie_break requires original source-column order, not merged candidates")

        # Note: now we only support top_k <= 2048, we could change the code here to support larger top_k.
        self.indexer_topk_max_k = 2048
        # 8 bits for radix-based filter.
        self.radix = 256

        if cutlass.const_expr(self.dtype == cutlass.Float32):
            self.num_buffer_smem_input_idx = 2
        else:
            self.num_buffer_smem_input_idx = 1

        # 65536 columns (indices 0 through 65535) fit in UINT16.
        if cutlass.const_expr(enable_multi_cta):
            self.per_row_max_num_cols = chunk_size_per_cta * num_ctas_per_row
        else:
            self.per_row_max_num_cols = self.max_num_cols

        # UINT16 is sufficient through column 65535. Bitonic ordering also
        # needs one out-of-range sentinel, so only its exact 65536-column
        # boundary must widen to UINT32; bitmap ordering has no sentinel.
        needs_uint32_sentinel = self.deterministic and self.deterministic_ordering == "bitonic" and self.per_row_max_num_cols == 65536
        if cutlass.const_expr(self.per_row_max_num_cols <= 65536 and not needs_uint32_sentinel):
            self.index_type = cutlass.Uint16
            self.index_sentinel = 0xFFFF
            if cutlass.const_expr(self.num_buffer_smem_input_idx == 2):
                self.max_smem_input_size = 32 * 1024
            else:
                self.max_smem_input_size = 64 * 1024
        else:
            self.index_type = cutlass.Uint32
            self.index_sentinel = 0xFFFFFFFF
            if cutlass.const_expr(self.num_buffer_smem_input_idx == 2):
                self.max_smem_input_size = 16 * 1024
            else:
                self.max_smem_input_size = 32 * 1024

        self.return_val = return_val

        self.vec_size = num_copy_bits // dtype.width
        if cutlass.const_expr(dtype not in [cutlass.Float32, cute.BFloat16, cutlass.Float16]):
            raise ValueError(f"Unsupported dtype: {dtype}")

        if cutlass.const_expr(large_occupancy):
            # Size candidate SMEM for the single-CTA sampled/filtered selector
            # while keeping 4 CTAs/SM on SM90/SM100/SM103 (<= 57 KiB/CTA) and
            # staying within SM120's 99 KiB limit.
            bytes_per_slot = self.num_buffer_smem_input_idx * (self.index_type.width // 8)
            smem_input_budget = 44 * 1024 if (not self.merge_blocks and self.max_num_cols >= 131072) else 32 * 1024
            smem_input_size = smem_input_budget // bytes_per_slot
            if self.merge_blocks or self.max_num_cols < 2048:
                smem_input_size = min(self.max_num_cols, smem_input_size)
            self.indexer_topk_smem_input_size = smem_input_size
            self.enable_gmem_store = self.max_num_cols > self.indexer_topk_smem_input_size

            # set the number of threads per cta to 512.
            if cutlass.const_expr(not self.merge_blocks):
                self.num_threads_per_cta = 512
            else:
                # For merge_blocks, cap num_threads_per_cta so that the tile
                # width (num_threads_per_cta * vec_size) does not exceed
                # max_num_cols. Otherwise, out-of-bounds padding elements
                # created by _fill_oob are counted in the radix histogram
                # and may be selected as top-k candidates with invalid
                # indices, causing incorrect results.
                self.num_threads_per_cta = min(self.max_num_cols // self.vec_size, 512)
        else:
            self.indexer_topk_smem_input_size = min(self.max_smem_input_size, self.max_num_cols)
            self.enable_gmem_store = self.max_num_cols > self.indexer_topk_smem_input_size

            if cutlass.const_expr(dtype == cutlass.Float32):
                if self.max_num_cols >= self.vec_size * 1024:
                    self.num_threads_per_cta = 1024
                else:
                    if cutlass.const_expr(self.max_num_cols > 2048 and self.max_num_cols < 8192):
                        self.num_threads_per_cta = 512
                    else:
                        self.num_threads_per_cta = 256
            else:
                if self.max_num_cols >= 43008:
                    self.num_threads_per_cta = 1024
                else:
                    if cutlass.const_expr(self.max_num_cols > 4096 and self.max_num_cols < 43008):
                        self.num_threads_per_cta = 512
                    else:
                        self.num_threads_per_cta = 256

        # radix-based filter parameters.
        if cutlass.const_expr(dtype == cutlass.Float32):
            self.ordered_type = cute.Uint32
            self.first_refine_shift = 24
            self.num_refine_rounds = 4
        elif cutlass.const_expr(dtype in [cutlass.Float16, cute.BFloat16]):
            self.ordered_type = cute.Uint16
            self.first_refine_shift = 0
            self.num_refine_rounds = 1

        self.deterministic_sort_size = 1 << (self.top_k - 1).bit_length()
        self.use_deterministic_bitmap = self.deterministic_ordering == "bitmap"

    @cute.jit
    def cta_sync(self, s_cta_mbarrier, sync_phase):
        """Synchronize the CTA with sanitizer-tracked ordering in deterministic mode."""
        if cutlass.const_expr(self.deterministic):
            phase = sync_phase[0]
            cute.arch.mbarrier_arrive(s_cta_mbarrier.iterator)
            cute.arch.mbarrier_wait(s_cta_mbarrier.iterator, phase)
            sync_phase[0] = phase ^ cutlass.Int32(1)
        else:
            cute.arch.barrier()

    @cute.jit
    def deterministic_block_prefix_sum(self, value, scratch, s_cta_mbarrier, sync_phase):
        """Inclusive CTA scan using the deterministic path's tracked mbarrier."""
        tidx, _, _ = cute.arch.thread_idx()
        warp_id = tidx // cutlass.Int32(32)
        lane_id = tidx % cutlass.Int32(32)
        num_warps = self.num_threads_per_cta // 32

        value = warp_scan(value, tidx, lane_id, num_threads_per_warp=32)
        if lane_id == 31:
            scratch[warp_id] = value
        self.cta_sync(s_cta_mbarrier, sync_phase)

        if warp_id == 0:
            if lane_id < num_warps:
                warp_value = scratch[lane_id]
                warp_value = warp_scan(warp_value, tidx, lane_id, num_threads_per_warp=num_warps)
                scratch[lane_id] = warp_value
        self.cta_sync(s_cta_mbarrier, sync_phase)

        if warp_id > 0:
            value += scratch[warp_id - 1]
        total = scratch[num_warps - 1]
        # Every warp must consume the prior scan before the next tile reuses
        # the same scratch slots.
        self.cta_sync(s_cta_mbarrier, sync_phase)
        return value, total

    @cute.jit
    def to_coarse_key(self, x):
        """Convert to coarse 8-bit key for histogram"""

        if cutlass.const_expr(self.dtype == cutlass.Float32):
            # Convert to FP16 and extract high 8 bits
            h = x.to(cutlass.Float16)
            bits = half_as_ushort(h)

            key = cutlass.Uint16(0)

            # extract the sign bit
            # key = (bits & 0x8000) ? bits : ~bits & 0x7fff;
            if bits & 0x8000:
                key = cutlass.Uint16(bits)
            else:
                key = (bits ^ cutlass.Uint16(0xFFFF)) & cutlass.Uint16(0x7FFF)

            # high 8 bits
            return cute.Uint8((key >> 8) & 0xFF)
        else:
            # For half/bfloat16, extract high 8 bits directly
            if cutlass.const_expr(self.dtype == cutlass.Float16):
                bits = half_as_ushort(x)
            else:  # BFloat16
                bits = half_as_ushort(x)

            key = cute.Uint16(0)
            if bits & 0x8000:
                key = cutlass.Uint16(bits)
            else:
                key = (bits ^ cutlass.Uint16(0xFFFF)) & cutlass.Uint16(0x7FFF)
            # high 8 bits
            return cute.Uint8((key >> 8) & 0xFF)

    @cute.jit
    def to_ordered(self, x):
        """Convert to ordered integer for comparison"""
        if cutlass.const_expr(self.dtype == cutlass.Float32):
            bits = cutlass.Uint32(float_as_uint32(x))
            sm = cutlass.Int32(bits) >> cutlass.Int32(31)
            return cute.Uint32(bits ^ (cutlass.Uint32(sm ^ cutlass.Int32(-1)) & cutlass.Uint32(0x7FFFFFFF)))
        else:
            bits = cutlass.Uint32(half_as_ushort(x))
            neg = (bits & cutlass.Uint32(0x8000)) != cutlass.Uint32(0)
            return cute.Uint16(cutlass.select_(neg, bits, bits ^ cutlass.Uint32(0x7FFF)))

    @cute.jit
    def _raw_bits(self, x):
        """Return the raw unsigned integer bit pattern of a score element."""
        if cutlass.const_expr(self.dtype == cutlass.Float32):
            return cutlass.Uint32(float_as_uint32(x))
        return cutlass.Uint16(half_as_ushort(x))

    @cute.jit
    def _ordered_to_raw_bits(self, ord_key):
        """Invert ``to_ordered`` (an involution) to recover the exact raw bit pattern."""
        if cutlass.const_expr(self.dtype == cutlass.Float32):
            u = cutlass.Uint32(ord_key)
            sm = cutlass.Int32(u) >> cutlass.Int32(31)
            return cutlass.Uint32(u ^ (cutlass.Uint32(sm ^ cutlass.Int32(-1)) & cutlass.Uint32(0x7FFFFFFF)))
        u = cutlass.Uint16(ord_key)
        neg = (u & cutlass.Uint16(0x8000)) != cutlass.Uint16(0)
        return cutlass.Uint16(cutlass.select_(neg, u, u ^ cutlass.Uint16(0x7FFF)))

    @cute.jit
    def collect_boundary_ties(
        self,
        score,
        row_start,
        length,
        remaining,
        s_indices,
        scan_scratch,
        s_cta_mbarrier,
        sync_phase,
    ):
        """Select cutoff ties in source-column order without sorting output slots."""
        tidx, _, _ = cute.arch.thread_idx()
        # The radix pass already found the exact cutoff and filled these slots.
        # Read its key before any thread replaces one of the provisional winners.
        pivot_index = cutlass.Int32(cutlass.Uint32(s_indices[self.top_k - 1]))
        pivot_key = self.to_ordered(score[pivot_index])
        self.cta_sync(s_cta_mbarrier, sync_phase)
        selected = cutlass.Int32(0)
        tile_start = cutlass.Int32(0)
        # Four adjacent items per thread amortize the block scan and barriers
        # when sparse cutoff ties require traversing a long row.
        items_per_thread = 4
        flags = cute.make_rmem_tensor((items_per_thread,), cutlass.Int32)
        while (tile_start < length) and (selected < remaining):
            count = cutlass.Int32(0)
            for item in cutlass.range(items_per_thread, unroll_full=True):
                offset = tile_start + tidx * items_per_thread + item
                index = row_start + offset
                if cutlass.const_expr(self.tie_break == 2):
                    index = row_start + length - 1 - offset
                flags[item] = 0
                if offset < length:
                    flags[item] = cutlass.Int32(self.to_ordered(score[index]) == pivot_key)
                count += flags[item]
            if cutlass.const_expr(self.deterministic):
                prefix, total = self.deterministic_block_prefix_sum(
                    count,
                    scan_scratch,
                    s_cta_mbarrier,
                    sync_phase,
                )
            else:
                prefix, total = block_prefix_sum_kernel(
                    count,
                    scan_scratch,
                    tidx,
                    self.num_threads_per_cta,
                    self.num_threads_per_cta // 32,
                    need_total_sum=True,
                )
            position = selected + prefix - count
            for item in cutlass.range(items_per_thread, unroll_full=True):
                position += flags[item]
                if flags[item] != 0 and position <= remaining:
                    index = row_start + tile_start + tidx * items_per_thread + item
                    if cutlass.const_expr(self.tie_break == 2):
                        index = row_start + length - 1 - (tile_start + tidx * items_per_thread + item)
                    s_indices[self.top_k - remaining + position - 1] = self.index_type(index)
            # All threads must consume the scan totals before reusing scratch.
            self.cta_sync(s_cta_mbarrier, sync_phase)
            selected += total
            tile_start += self.num_threads_per_cta * items_per_thread

    @cute.jit
    def sort_selected_indices(
        self,
        row_start,
        length,
        s_indices,
        scan_scratch,
        s_cta_mbarrier,
        sync_phase,
        s_index_bits,
    ):
        """Canonicalize selected local indices in ascending source order.

        The radix selection path uses shared-memory atomics to claim output
        slots.  The selected set is deterministic once boundary ties have
        been canonicalized, but those atomics do not provide a repeatable
        slot order.  Sort the selected local indices before the output copy,
        providing a stronger canonical ordering than set repeatability alone.
        """
        tidx, _, _ = cute.arch.thread_idx()
        valid_k = min(cutlass.Int32(self.top_k), length)
        if cutlass.const_expr(self.use_deterministic_bitmap):
            num_words = (length + cutlass.Int32(31)) // cutlass.Int32(32)
            for word in range(tidx, num_words, self.num_threads_per_cta):
                s_index_bits[word] = cutlass.Uint32(0)
            self.cta_sync(s_cta_mbarrier, sync_phase)

            for i in range(tidx, valid_k, self.num_threads_per_cta):
                index = cutlass.Uint32(s_indices[i]) - cutlass.Uint32(row_start)
                word = cutlass.Int32(index >> cutlass.Uint32(5))
                bit = cutlass.Uint32(1) << (index & cutlass.Uint32(31))
                cute.arch.atomic_or(
                    (s_index_bits.iterator + word).llvm_ptr,
                    bit,
                    sem="relaxed",
                    scope="cta",
                )
            self.cta_sync(s_cta_mbarrier, sync_phase)

            lane = tidx % cutlass.Int32(32)
            warp = tidx // cutlass.Int32(32)
            num_warps = cutlass.const_expr(self.num_threads_per_cta // 32)
            bank = cutlass.Int32(0)
            output_base = cutlass.Int32(0)
            word_base = cutlass.Int32(0)
            while word_base < num_words and output_base < valid_k:
                word = word_base + tidx
                bits = cutlass.Uint32(0)
                if word < num_words:
                    bits = s_index_bits[word]
                count = cutlass.Int32(cute.arch.popc(bits))
                w_incl = warp_scan(count, tidx, lane, num_threads_per_warp=32)
                if lane == cutlass.Int32(31):
                    scan_scratch[bank + warp] = w_incl
                self.cta_sync(s_cta_mbarrier, sync_phase)
                wv = cutlass.Int32(0)
                if lane < cutlass.Int32(num_warps):
                    wv = scan_scratch[bank + lane]
                wv = warp_scan(wv, tidx, lane, num_threads_per_warp=32)
                total = cutlass.Int32(cute.arch.shuffle_sync(wv, cutlass.Int32(num_warps - 1)))
                if total > cutlass.Int32(0):
                    src_w = cutlass.select_(warp > cutlass.Int32(0), warp - cutlass.Int32(1), cutlass.Int32(0))
                    prev_w = cutlass.Int32(cute.arch.shuffle_sync(wv, src_w))
                    warp_base = cutlass.select_(warp > cutlass.Int32(0), prev_w, cutlass.Int32(0))
                    slot = output_base + warp_base + w_incl - count
                    b_iter = bits
                    while b_iter != cutlass.Uint32(0):
                        lowbit = b_iter & (cutlass.Uint32(0) - b_iter)
                        bit_idx = cutlass.Int32(cute.arch.popc(lowbit - cutlass.Uint32(1)))
                        s_indices[slot] = self.index_type(row_start + word * cutlass.Int32(32) + bit_idx)
                        slot += cutlass.Int32(1)
                        b_iter = b_iter & (b_iter - cutlass.Uint32(1))
                    output_base += total
                bank = bank ^ cutlass.Int32(32)
                word_base += self.num_threads_per_cta
            self.cta_sync(s_cta_mbarrier, sync_phase)
        else:
            sentinel = self.index_type(self.index_sentinel)

            # s_indices is provisioned for INDEXER_TOPK_MAX_K (2048), so every
            # power-of-two padding slot needed by the in-place bitonic sort exists.
            i = tidx
            while i < self.deterministic_sort_size:
                if i >= valid_k:
                    s_indices[i] = sentinel
                i += self.num_threads_per_cta
            self.cta_sync(s_cta_mbarrier, sync_phase)

            width = cutlass.Int32(2)
            while width <= self.deterministic_sort_size:
                distance = width // cutlass.Int32(2)
                while distance > 0:
                    i = tidx
                    while i < self.deterministic_sort_size:
                        peer = i ^ distance
                        if peer > i:
                            lhs = s_indices[i]
                            rhs = s_indices[peer]
                            ascending = (i // width) % cutlass.Int32(2) == 0
                            descending = (i // width) % cutlass.Int32(2) == 1
                            swap = (ascending and lhs > rhs) or (descending and lhs < rhs)
                            if swap:
                                s_indices[i] = rhs
                                s_indices[peer] = lhs
                        i += self.num_threads_per_cta
                    self.cta_sync(s_cta_mbarrier, sync_phase)
                    distance = distance // cutlass.Int32(2)
                width = width * cutlass.Int32(2)

    @cute.jit
    def _block_scan_find_threshold(
        self,
        s_hist,
        num_bins: cutlass.Constexpr,
        target_k: cutlass.Int32,
        s_warp_scratch,
        s_out_bin,
        s_out_prev,
        s_out_cnt,
        s_cta_mbarrier,
        sync_phase,
        clear_hist: cutlass.Constexpr = True,
        reset_and_or_ptr=None,
        reset_zero_ptr=None,
    ):
        """Find the first bin whose inclusive sum reaches ``target_k`` (2 syncs; requires ``num_bins <= T``)."""
        tidx, _, _ = cute.arch.thread_idx()
        lane = tidx % cutlass.Int32(32)
        warp = tidx // cutlass.Int32(32)
        active_warps = cutlass.const_expr(num_bins // 32)

        c = cutlass.Int32(0)
        if tidx < cutlass.Int32(num_bins):
            c = s_hist[tidx]
            if cutlass.const_expr(clear_hist):
                s_hist[tidx] = cutlass.Int32(0)
        v = warp_scan(c, tidx, lane, num_threads_per_warp=32)
        if warp < cutlass.Int32(active_warps) and lane == cutlass.Int32(31):
            s_warp_scratch[warp] = v
        self.cta_sync(s_cta_mbarrier, sync_phase)

        if warp < cutlass.Int32(active_warps):
            wv = cutlass.Int32(0)
            if lane < cutlass.Int32(active_warps):
                wv = s_warp_scratch[lane]
            wv = warp_scan(wv, tidx, lane, num_threads_per_warp=32)
            src_w = cutlass.select_(warp > cutlass.Int32(0), warp - cutlass.Int32(1), cutlass.Int32(0))
            prev_w = cutlass.Int32(cute.arch.shuffle_sync(wv, src_w))
            warp_base = cutlass.select_(warp > cutlass.Int32(0), prev_w, cutlass.Int32(0))
            excl = warp_base + v - c
            if excl < target_k and (excl + c) >= target_k:
                s_out_bin[0] = tidx
                s_out_prev[0] = excl
                s_out_cnt[0] = c
        if cutlass.const_expr(reset_and_or_ptr is not None):
            if tidx == cutlass.Int32(0):
                reset_and_or_ptr[0] = cutlass.Int32(-1)
                reset_and_or_ptr[1] = cutlass.Int32(0)
        if cutlass.const_expr(reset_zero_ptr is not None):
            if tidx == cutlass.Int32(0):
                reset_zero_ptr[0] = cutlass.Int32(0)
        self.cta_sync(s_cta_mbarrier, sync_phase)
        return s_out_bin[0], s_out_prev[0], s_out_cnt[0]

    @cute.jit
    def _collect_boundary_ties_vectorized(
        self,
        score,
        scan_lo: cutlass.Int32,
        scan_hi: cutlass.Int32,
        remaining: cutlass.Int32,
        pivot_ord,
        s_indices,
        scan_scratch,
        s_cta_mbarrier,
        sync_phase,
        copy_atom,
    ):
        """Vectorized forward/reverse tie collector over ``[scan_lo, scan_hi)`` using raw bit equality."""
        tidx, _, _ = cute.arch.thread_idx()
        lane = tidx % cutlass.Int32(32)
        warp = tidx // cutlass.Int32(32)
        T = cutlass.const_expr(self.num_threads_per_cta)
        num_warps = cutlass.const_expr(T // 32)
        vec_size = cutlass.const_expr(self.vec_size)
        elem_bytes = cutlass.const_expr(self.dtype.width // 8)
        align_bytes = cutlass.const_expr(self.num_copy_bits // 8)
        tile_elems = cutlass.const_expr(T * vec_size)
        prefer_large = cutlass.const_expr(self.tie_break == 2)

        pivot_bits = self._ordered_to_raw_bits(pivot_ord)
        span = max(scan_hi - scan_lo, cutlass.Int32(0))
        lo_mis = cutlass.Int32((score.iterator + scan_lo).toint() & cutlass.Int64(align_bytes - 1))
        fix_bytes = (cutlass.Int32(align_bytes) - lo_mis) & cutlass.Int32(align_bytes - 1)
        pre_elems = min(fix_bytes // cutlass.Int32(elem_bytes), span)
        aligned_lo = scan_lo + pre_elems
        aligned_elems = ((span - pre_elems) // cutlass.Int32(vec_size)) * cutlass.Int32(vec_size)
        aligned_hi = aligned_lo + aligned_elems

        selected = cutlass.Int32(0)
        base_out = cutlass.Int32(self.top_k) - remaining

        # First edge (prologue when forward, epilogue when reverse): <= vec_size - 1 elements.
        first_lo = aligned_hi if prefer_large else scan_lo
        first_hi = scan_hi if prefer_large else aligned_lo
        first_len = first_hi - first_lo
        if first_len > cutlass.Int32(0):
            if tidx == cutlass.Int32(0):
                sel_e = cutlass.Int32(0)
                for e in range(first_len):
                    if sel_e < remaining:
                        col = (first_hi - cutlass.Int32(1) - e) if prefer_large else (first_lo + e)
                        if self._raw_bits(score[col]) == pivot_bits:
                            s_indices[base_out + sel_e] = self.index_type(col)
                            sel_e += cutlass.Int32(1)
                scan_scratch[70] = sel_e
            self.cta_sync(s_cta_mbarrier, sync_phase)
            selected = scan_scratch[70]

        # Vectorized aligned body over [aligned_lo, aligned_hi) with 1 CTA sync per tile (ping-pong scratch).
        if aligned_elems > cutlass.Int32(0) and selected < remaining:
            frag = cute.make_rmem_tensor((vec_size,), self.dtype)
            score_base_addr = score.iterator.toint()
            bank = cutlass.Int32(0)
            tile_off = cutlass.Int32(0)
            while tile_off < aligned_elems and selected < remaining:
                if cutlass.const_expr(prefer_large):
                    vec_col = aligned_hi - tile_off - (tidx + cutlass.Int32(1)) * cutlass.Int32(vec_size)
                    in_bounds = vec_col >= aligned_lo
                else:
                    vec_col = aligned_lo + tile_off + tidx * cutlass.Int32(vec_size)
                    in_bounds = vec_col < aligned_hi

                local_mask = cutlass.Uint32(0)
                if in_bounds:
                    vec_ptr = cute.make_ptr(
                        self.dtype,
                        score_base_addr + cutlass.Int64(vec_col) * cutlass.Int64(elem_bytes),
                        cute.AddressSpace.gmem,
                        assumed_align=align_bytes,
                    )
                    cute.copy(copy_atom, cute.make_tensor(vec_ptr, cute.make_layout((vec_size,))), frag)
                    for j in cutlass.range_constexpr(vec_size):
                        src_j = cutlass.const_expr((vec_size - 1 - j) if prefer_large else j)
                        if self._raw_bits(frag[src_j]) == pivot_bits:
                            local_mask |= cutlass.Uint32(1 << j)

                cnt = cutlass.Int32(cute.arch.popc(local_mask))
                w_incl = warp_scan(cnt, tidx, lane, num_threads_per_warp=32)
                if lane == cutlass.Int32(31):
                    scan_scratch[bank + warp] = w_incl
                self.cta_sync(s_cta_mbarrier, sync_phase)

                wv = cutlass.Int32(0)
                if lane < cutlass.Int32(num_warps):
                    wv = scan_scratch[bank + lane]
                wv = warp_scan(wv, tidx, lane, num_threads_per_warp=32)
                tile_total = cutlass.Int32(cute.arch.shuffle_sync(wv, cutlass.Int32(num_warps - 1)))
                if tile_total > cutlass.Int32(0):
                    src_w = cutlass.select_(warp > cutlass.Int32(0), warp - cutlass.Int32(1), cutlass.Int32(0))
                    prev_w = cutlass.Int32(cute.arch.shuffle_sync(wv, src_w))
                    warp_base = cutlass.select_(warp > cutlass.Int32(0), prev_w, cutlass.Int32(0))
                    if local_mask != cutlass.Uint32(0):
                        pos = selected + warp_base + w_incl - cnt
                        m_iter = local_mask
                        while m_iter != cutlass.Uint32(0):
                            lowbit = m_iter & (cutlass.Uint32(0) - m_iter)
                            bit_i = cutlass.Int32(cute.arch.popc(lowbit - cutlass.Uint32(1)))
                            if pos < remaining:
                                col = (vec_col + cutlass.Int32(vec_size - 1) - bit_i) if prefer_large else (vec_col + bit_i)
                                s_indices[base_out + pos] = self.index_type(col)
                            pos += cutlass.Int32(1)
                            m_iter = m_iter & (m_iter - cutlass.Uint32(1))
                    selected += tile_total
                bank = bank ^ cutlass.Int32(32)
                tile_off += cutlass.Int32(tile_elems)

        # Second edge (epilogue when forward, prologue when reverse): <= vec_size - 1 elements.
        second_lo = scan_lo if prefer_large else aligned_hi
        second_hi = aligned_lo if prefer_large else scan_hi
        second_len = second_hi - second_lo
        if second_len > cutlass.Int32(0) and selected < remaining:
            if tidx == cutlass.Int32(0):
                sel_e2 = selected
                for e in range(second_len):
                    if sel_e2 < remaining:
                        col = (second_hi - cutlass.Int32(1) - e) if prefer_large else (second_lo + e)
                        if self._raw_bits(score[col]) == pivot_bits:
                            s_indices[base_out + sel_e2] = self.index_type(col)
                            sel_e2 += cutlass.Int32(1)
        self.cta_sync(s_cta_mbarrier, sync_phase)

    @cute.jit
    def _align_bounds(self, score, row_start: cutlass.Int32, length: cutlass.Int32):
        """Compute aligned vector bounds [vec_start, left_start) and edge counts."""
        align_bytes = cutlass.const_expr(self.num_copy_bits // 8)
        elem_bytes = cutlass.const_expr(self.dtype.width // 8)
        vec_size = cutlass.const_expr(self.vec_size)
        row_addr_low = cutlass.Int32((score.iterator + row_start).toint() & cutlass.Int64(align_bytes - 1))
        fix_bytes = (cutlass.Int32(align_bytes) - row_addr_low) & cutlass.Int32(align_bytes - 1)
        # A row shorter than the bytes up to the next aligned address is all prologue.
        prologue_elems = min(fix_bytes // cutlass.Int32(elem_bytes), length)
        rem_len = length - prologue_elems
        aligned_size = (rem_len // cutlass.Int32(vec_size)) * cutlass.Int32(vec_size)
        vec_start = row_start + prologue_elems
        left_start = vec_start + aligned_size
        left_size = rem_len - aligned_size
        return prologue_elems, vec_start, aligned_size, left_start, left_size

    @cute.jit
    def _refine_cached_candidates(
        self,
        tidx,
        s_cand_idx,
        s_cand_ord,
        smem_n: cutlass.Int32,
        cand_cap: cutlass.Constexpr,
        init_and: cutlass.Uint32,
        init_or: cutlass.Uint32,
        topk_rem: cutlass.Int32,
        s_histogram,
        s_warp_sums,
        s_counter,
        s_num_input,
        s_threshold_bin_id,
        s_last_remain,
        s_indices,
        s_meta,
        s_cta_mbarrier,
        sync_phase,
        has_init_hist: cutlass.Constexpr = False,
    ):
        """Refine SMEM-cached ``(idx, ordered)`` candidates with in-place ping-pong compaction."""
        T = cutlass.const_expr(self.num_threads_per_cta)
        needs_tie_break = cutlass.const_expr(self.deterministic or self.tie_break != 0)
        prefer_large = cutlass.const_expr(self.tie_break == 2)
        is_fp32 = cutlass.const_expr(self.dtype == cutlass.Float32)

        prefix_key = cutlass.Uint32(0)
        prefix_mask = cutlass.Uint32(0)
        cur_and = init_and
        cur_or = init_or
        rem = topk_rem
        cur_off = cutlass.Int32(0)
        cur_n = smem_n
        hist_ready = cutlass.Boolean(has_init_hist)
        need_hist_sync = cutlass.Boolean(False)

        shifts = (24, 16, 8, 0) if is_fp32 else (8, 0)
        full_mask = cutlass.Uint32(0xFFFFFFFF) if is_fp32 else cutlass.Uint32(0xFFFF)

        for shift in cutlass.range_constexpr(len(shifts)):
            sh = cutlass.const_expr(shifts[shift])
            byte_mask = cutlass.Uint32(0xFF << sh)
            if rem > cutlass.Int32(0):
                if ((cur_and ^ cur_or) & byte_mask) == cutlass.Uint32(0):
                    if hist_ready:
                        if tidx == cutlass.Int32(0):
                            s_histogram[cutlass.Int32((cur_and >> cutlass.Uint32(sh)) & cutlass.Uint32(0xFF))] = cutlass.Int32(0)
                        hist_ready = cutlass.Boolean(False)
                        need_hist_sync = cutlass.Boolean(True)
                    prefix_key = prefix_key | (cur_and & byte_mask)
                    prefix_mask = prefix_mask | byte_mask
                else:
                    if not hist_ready:
                        if need_hist_sync:
                            self.cta_sync(s_cta_mbarrier, sync_phase)
                            need_hist_sync = cutlass.Boolean(False)
                        for i in range(tidx, cur_n, T):
                            ord_v = cutlass.Uint32(s_cand_ord[cur_off + i])
                            if (ord_v & prefix_mask) == prefix_key:
                                b_val = cutlass.Int32((ord_v >> cutlass.Uint32(sh)) & cutlass.Uint32(0xFF))
                                atomicAdd_cta(s_histogram.iterator + b_val, cutlass.Int32(1))
                        self.cta_sync(s_cta_mbarrier, sync_phase)

                    s_out_cnt_t = cute.make_tensor(s_histogram.iterator + cutlass.Int32(256), cute.make_layout((1,)))
                    thr_b, prev_c, bin_c = self._block_scan_find_threshold(
                        s_histogram,
                        256,
                        rem,
                        s_warp_sums,
                        s_threshold_bin_id,
                        s_last_remain,
                        s_out_cnt_t,
                        s_cta_mbarrier,
                        sync_phase,
                        clear_hist=True,
                        reset_and_or_ptr=s_meta,
                        reset_zero_ptr=s_num_input,
                    )

                    take_all_thr = (rem - prev_c) == bin_c
                    do_compact = cutlass.Boolean(False)
                    next_off = cur_off
                    if not take_all_thr:
                        if cur_off == cutlass.Int32(0) and (cur_n + bin_c) <= cutlass.Int32(cand_cap):
                            do_compact = cutlass.Boolean(True)
                            next_off = cur_n
                        elif cur_off > cutlass.Int32(0) and bin_c <= cur_off:
                            do_compact = cutlass.Boolean(True)
                            next_off = cutlass.Int32(0)

                    loc_and = cutlass.Int32(-1)
                    loc_or = cutlass.Int32(0)
                    has_eq = cutlass.Boolean(False)
                    for i2 in range(tidx, cur_n, T):
                        src_i = cur_off + i2
                        ord_v2 = cutlass.Uint32(s_cand_ord[src_i])
                        if (ord_v2 & prefix_mask) == prefix_key:
                            b_val2 = cutlass.Int32((ord_v2 >> cutlass.Uint32(sh)) & cutlass.Uint32(0xFF))
                            if b_val2 < thr_b or (take_all_thr and b_val2 == thr_b):
                                pos = atomicAdd_cta(s_counter.iterator, cutlass.Int32(1))
                                s_indices[pos] = s_cand_idx[src_i]
                            elif (not take_all_thr) and (b_val2 == thr_b):
                                o32 = cutlass.Int32(ord_v2)
                                loc_and = loc_and & o32
                                loc_or = loc_or | o32
                                has_eq = cutlass.Boolean(True)
                                if cutlass.const_expr(shift + 1 < len(shifts)):
                                    next_sh = cutlass.const_expr(shifts[shift + 1])
                                    atomicAdd_cta(
                                        s_histogram.iterator + cutlass.Int32((ord_v2 >> cutlass.Uint32(next_sh)) & cutlass.Uint32(0xFF)),
                                        cutlass.Int32(1),
                                    )
                                if do_compact:
                                    sp = atomicAdd_cta(s_num_input.iterator, cutlass.Int32(1))
                                    s_cand_idx[next_off + sp] = s_cand_idx[src_i]
                                    s_cand_ord[next_off + sp] = self.ordered_type(ord_v2)

                    if take_all_thr:
                        rem = cutlass.Int32(0)
                        hist_ready = cutlass.Boolean(False)
                    else:
                        _warp_flush_and_or(loc_and, loc_or, has_eq, s_meta.iterator, s_meta.iterator + cutlass.Int32(1))
                        self.cta_sync(s_cta_mbarrier, sync_phase)
                        rem = rem - prev_c
                        prefix_key = prefix_key | (cutlass.Uint32(thr_b) << cutlass.Uint32(sh))
                        prefix_mask = prefix_mask | byte_mask
                        cur_and = cutlass.Uint32(s_meta[0])
                        cur_or = cutlass.Uint32(s_meta[1])
                        if do_compact:
                            cur_off = next_off
                            cur_n = bin_c
                        hist_ready = cutlass.Boolean(shift + 1 < len(shifts))
                        if cur_and == cur_or:
                            prefix_key = cur_and
                            prefix_mask = full_mask
                            hist_ready = cutlass.Boolean(False)

        # All exact cutoff ties reside in s_cand[cur_off .. cur_off + cur_n): resolve in SMEM.
        if rem > cutlass.Int32(0):
            pivot_u32 = prefix_key
            if cutlass.const_expr(not needs_tie_break):
                done_eq = cutlass.Boolean(False)
                for i3 in range(tidx, cur_n, T):
                    if not done_eq:
                        src3 = cur_off + i3
                        if cutlass.Uint32(s_cand_ord[src3]) == pivot_u32:
                            pos3 = atomicAdd_cta(s_counter.iterator, cutlass.Int32(1))
                            if pos3 < cutlass.Int32(self.top_k):
                                s_indices[pos3] = s_cand_idx[src3]
                            else:
                                done_eq = cutlass.Boolean(True)
            else:
                if rem == cutlass.Int32(1):
                    self.cta_sync(s_cta_mbarrier, sync_phase)
                    if tidx == cutlass.Int32(0):
                        s_warp_sums[0] = cutlass.Int32(0x7FFFFFFF)
                        s_warp_sums[1] = cutlass.Int32(-1)
                    self.cta_sync(s_cta_mbarrier, sync_phase)
                    lmin = cutlass.Int32(0x7FFFFFFF)
                    lmax = cutlass.Int32(-1)
                    any_t = cutlass.Boolean(False)
                    for i4 in range(tidx, cur_n, T):
                        src4 = cur_off + i4
                        if cutlass.Uint32(s_cand_ord[src4]) == pivot_u32:
                            cid = cutlass.Int32(cutlass.Uint32(s_cand_idx[src4]))
                            lmin = min(lmin, cid)
                            lmax = max(lmax, cid)
                            any_t = cutlass.Boolean(True)
                    _warp_flush_minmax(lmin, lmax, any_t, s_warp_sums.iterator, s_warp_sums.iterator + cutlass.Int32(1))
                    self.cta_sync(s_cta_mbarrier, sync_phase)
                    if tidx == cutlass.Int32(0):
                        s_indices[self.top_k - 1] = self.index_type(s_warp_sums[1] if prefer_large else s_warp_sums[0])
                else:
                    # Multi-slot tie break directly on unique index keys in SMEM.
                    idx_shifts = (8, 0) if self.index_type == cutlass.Uint16 else (24, 16, 8, 0)
                    t_pmask = cutlass.Uint32(0)
                    t_pkey = cutlass.Uint32(0)
                    t_rem = rem
                    self.cta_sync(s_cta_mbarrier, sync_phase)
                    if tidx == cutlass.Int32(0):
                        s_last_remain[0] = cutlass.Int32(self.top_k) - rem
                        s_warp_sums[0] = cutlass.Int32(-1)
                        s_warp_sums[1] = cutlass.Int32(0)
                    self.cta_sync(s_cta_mbarrier, sync_phase)
                    tand_l = cutlass.Int32(-1)
                    tor_l = cutlass.Int32(0)
                    tany_l = cutlass.Boolean(False)
                    for i5 in range(tidx, cur_n, T):
                        src5 = cur_off + i5
                        if cutlass.Uint32(s_cand_ord[src5]) == pivot_u32:
                            raw_id = cutlass.Uint32(s_cand_idx[src5])
                            tk = (cutlass.Uint32(0xFFFFFFFF) ^ raw_id) if prefer_large else raw_id
                            tand_l = tand_l & cutlass.Int32(tk)
                            tor_l = tor_l | cutlass.Int32(tk)
                            tany_l = cutlass.Boolean(True)
                    _warp_flush_and_or(tand_l, tor_l, tany_l, s_warp_sums.iterator, s_warp_sums.iterator + cutlass.Int32(1))
                    self.cta_sync(s_cta_mbarrier, sync_phase)
                    t_and = cutlass.Uint32(s_warp_sums[0])
                    t_or = cutlass.Uint32(s_warp_sums[1])

                    for ts_i in cutlass.range_constexpr(len(idx_shifts)):
                        tsh = cutlass.const_expr(idx_shifts[ts_i])
                        tbmask = cutlass.Uint32(0xFF << tsh)
                        if t_rem > cutlass.Int32(0):
                            if ((t_and ^ t_or) & tbmask) == cutlass.Uint32(0):
                                t_pkey = t_pkey | (t_and & tbmask)
                                t_pmask = t_pmask | tbmask
                            else:
                                if tidx < cutlass.Int32(256):
                                    s_histogram[tidx] = cutlass.Int32(0)
                                self.cta_sync(s_cta_mbarrier, sync_phase)
                                for i6 in range(tidx, cur_n, T):
                                    src6 = cur_off + i6
                                    if cutlass.Uint32(s_cand_ord[src6]) == pivot_u32:
                                        raw6 = cutlass.Uint32(s_cand_idx[src6])
                                        tk6 = (cutlass.Uint32(0xFFFFFFFF) ^ raw6) if prefer_large else raw6
                                        if (tk6 & t_pmask) == t_pkey:
                                            tb6 = cutlass.Int32((tk6 >> cutlass.Uint32(tsh)) & cutlass.Uint32(0xFF))
                                            atomicAdd_cta(s_histogram.iterator + tb6, cutlass.Int32(1))
                                self.cta_sync(s_cta_mbarrier, sync_phase)
                                s_tprev = cute.make_tensor(s_histogram.iterator + cutlass.Int32(256), cute.make_layout((1,)))
                                s_tcnt = cute.make_tensor(s_threshold_bin_id.iterator, cute.make_layout((1,)))
                                s_tbin_tmp = cute.make_tensor(s_counter.iterator, cute.make_layout((1,)))
                                t_thr, t_prev, t_cnt = self._block_scan_find_threshold(
                                    s_histogram, 256, t_rem, s_warp_sums, s_tbin_tmp, s_tprev, s_tcnt, s_cta_mbarrier, sync_phase
                                )
                                take_all_t = (t_rem - t_prev) == t_cnt
                                for i7 in range(tidx, cur_n, T):
                                    src7 = cur_off + i7
                                    if cutlass.Uint32(s_cand_ord[src7]) == pivot_u32:
                                        raw7 = cutlass.Uint32(s_cand_idx[src7])
                                        tk7 = (cutlass.Uint32(0xFFFFFFFF) ^ raw7) if prefer_large else raw7
                                        if (tk7 & t_pmask) == t_pkey:
                                            tb7 = cutlass.Int32((tk7 >> cutlass.Uint32(tsh)) & cutlass.Uint32(0xFF))
                                            if tb7 < t_thr or (take_all_t and tb7 == t_thr):
                                                pos7 = atomicAdd_cta(s_last_remain.iterator, cutlass.Int32(1))
                                                s_indices[pos7] = s_cand_idx[src7]
                                self.cta_sync(s_cta_mbarrier, sync_phase)
                                if take_all_t:
                                    t_rem = cutlass.Int32(0)
                                else:
                                    t_rem = t_rem - t_prev
                                    t_pkey = t_pkey | (cutlass.Uint32(t_thr) << cutlass.Uint32(tsh))
                                    t_pmask = t_pmask | tbmask
        self.cta_sync(s_cta_mbarrier, sync_phase)

    @cute.jit
    def _refine_from_score_full(
        self,
        tidx,
        score,
        copy_atom,
        row_start: cutlass.Int32,
        length: cutlass.Int32,
        s_histogram,
        s_warp_sums,
        s_counter,
        s_threshold_bin_id,
        s_last_remain,
        s_indices,
        s_cta_mbarrier,
        sync_phase,
    ):
        """Compact coalesced multi-pass radix selector (fallback for sample misses and tiny-SMEM shapes)."""
        T = cutlass.const_expr(self.num_threads_per_cta)
        vec_size = cutlass.const_expr(self.vec_size)
        elem_bytes = cutlass.const_expr(self.dtype.width // 8)
        align_bytes = cutlass.const_expr(self.num_copy_bits // 8)
        step_vec = cutlass.const_expr(T * vec_size)
        is_fp32 = cutlass.const_expr(self.dtype == cutlass.Float32)
        prefer_large = cutlass.const_expr(self.tie_break == 2)
        shifts = (24, 16, 8, 0) if is_fp32 else (8, 0)
        full_mask = cutlass.Uint32(0xFFFFFFFF) if is_fp32 else cutlass.Uint32(0xFFFF)

        prologue_elems, vec_start, aligned_size, left_start, left_size = self._align_bounds(score, row_start, length)
        score_base_i64 = score.iterator.toint()
        total_edge = prologue_elems + left_size

        self.cta_sync(s_cta_mbarrier, sync_phase)
        if tidx == cutlass.Int32(0):
            s_counter[0] = cutlass.Int32(0)
        self.cta_sync(s_cta_mbarrier, sync_phase)

        prefix_key = cutlass.Uint32(0)
        prefix_mask = cutlass.Uint32(0)
        cur_and = cutlass.Uint32(0)
        cur_or = full_mask
        rem = cutlass.Int32(self.top_k)

        for shift in cutlass.range_constexpr(len(shifts)):
            sh = cutlass.const_expr(shifts[shift])
            byte_mask = cutlass.Uint32(0xFF << sh)
            if rem > cutlass.Int32(0):
                if ((cur_and ^ cur_or) & byte_mask) == cutlass.Uint32(0):
                    prefix_key = prefix_key | (cur_and & byte_mask)
                    prefix_mask = prefix_mask | byte_mask
                else:
                    if tidx < cutlass.Int32(256):
                        s_histogram[tidx] = cutlass.Int32(0)
                    if cutlass.const_expr(shift == 0):
                        if tidx == cutlass.Int32(0):
                            s_warp_sums[0] = cutlass.Int32(-1)
                            s_warp_sums[1] = cutlass.Int32(0)
                    self.cta_sync(s_cta_mbarrier, sync_phase)

                    r_and = cutlass.Int32(-1)
                    r_or = cutlass.Int32(0)
                    r_any = cutlass.Boolean(False)
                    scan_frag = cute.make_rmem_tensor((vec_size,), self.dtype)

                    col_cur = vec_start + tidx * cutlass.Int32(vec_size)
                    while col_cur < left_start:
                        vptr = cute.make_ptr(
                            self.dtype,
                            score_base_i64 + cutlass.Int64(col_cur) * cutlass.Int64(elem_bytes),
                            cute.AddressSpace.gmem,
                            assumed_align=align_bytes,
                        )
                        cute.copy(copy_atom, cute.make_tensor(vptr, cute.make_layout((vec_size,))), scan_frag)
                        for j in cutlass.range_constexpr(vec_size):
                            o_v = cutlass.Uint32(self.to_ordered(scan_frag[j]))
                            if cutlass.const_expr(shift == 0):
                                r_and = r_and & cutlass.Int32(o_v)
                                r_or = r_or | cutlass.Int32(o_v)
                                r_any = cutlass.Boolean(True)
                            if cutlass.const_expr(shift == 0) or ((o_v & prefix_mask) == prefix_key):
                                atomicAdd_cta(s_histogram.iterator + cutlass.Int32((o_v >> cutlass.Uint32(sh)) & cutlass.Uint32(0xFF)), cutlass.Int32(1))
                        col_cur += cutlass.Int32(step_vec)

                    for ei in range(tidx, total_edge, T):
                        col_e = cutlass.select_(ei < prologue_elems, row_start + ei, left_start + ei - prologue_elems)
                        o_e = cutlass.Uint32(self.to_ordered(score[col_e]))
                        if cutlass.const_expr(shift == 0):
                            r_and = r_and & cutlass.Int32(o_e)
                            r_or = r_or | cutlass.Int32(o_e)
                            r_any = cutlass.Boolean(True)
                        if cutlass.const_expr(shift == 0) or ((o_e & prefix_mask) == prefix_key):
                            atomicAdd_cta(s_histogram.iterator + cutlass.Int32((o_e >> cutlass.Uint32(sh)) & cutlass.Uint32(0xFF)), cutlass.Int32(1))

                    if cutlass.const_expr(shift == 0):
                        _warp_flush_and_or(r_and, r_or, r_any, s_warp_sums.iterator, s_warp_sums.iterator + cutlass.Int32(1))
                    self.cta_sync(s_cta_mbarrier, sync_phase)

                    skip_filter = cutlass.Boolean(False)
                    if cutlass.const_expr(shift == 0):
                        row_and_u = cutlass.Uint32(s_warp_sums[0])
                        row_or_u = cutlass.Uint32(s_warp_sums[1])
                        if row_and_u == row_or_u:
                            for oi in range(tidx, self.top_k, T):
                                col_eq = (row_start + length - cutlass.Int32(self.top_k) + oi) if prefer_large else (row_start + oi)
                                s_indices[oi] = self.index_type(col_eq)
                            rem = cutlass.Int32(0)
                            skip_filter = cutlass.Boolean(True)
                        elif ((row_and_u ^ row_or_u) & byte_mask) == cutlass.Uint32(0):
                            cur_and = row_and_u
                            cur_or = row_or_u
                            prefix_key = prefix_key | (cur_and & byte_mask)
                            prefix_mask = prefix_mask | byte_mask
                            skip_filter = cutlass.Boolean(True)
                        self.cta_sync(s_cta_mbarrier, sync_phase)

                    if not skip_filter:
                        s_out_cnt_t = cute.make_tensor(s_histogram.iterator + cutlass.Int32(256), cute.make_layout((1,)))
                        thr_b, prev_c, bin_c = self._block_scan_find_threshold(
                            s_histogram, 256, rem, s_warp_sums, s_threshold_bin_id, s_last_remain, s_out_cnt_t, s_cta_mbarrier, sync_phase
                        )
                        take_all = (rem - prev_c) == bin_c
                        if tidx == cutlass.Int32(0):
                            s_warp_sums[0] = cutlass.Int32(-1)
                            s_warp_sums[1] = cutlass.Int32(0)
                        self.cta_sync(s_cta_mbarrier, sync_phase)
                        loc_and = cutlass.Int32(-1)
                        loc_or = cutlass.Int32(0)
                        has_eq = cutlass.Boolean(False)

                        col_cur2 = vec_start + tidx * cutlass.Int32(vec_size)
                        while col_cur2 < left_start:
                            vptr2 = cute.make_ptr(
                                self.dtype,
                                score_base_i64 + cutlass.Int64(col_cur2) * cutlass.Int64(elem_bytes),
                                cute.AddressSpace.gmem,
                                assumed_align=align_bytes,
                            )
                            cute.copy(copy_atom, cute.make_tensor(vptr2, cute.make_layout((vec_size,))), scan_frag)
                            for j2 in cutlass.range_constexpr(vec_size):
                                o_v2 = cutlass.Uint32(self.to_ordered(scan_frag[j2]))
                                if (o_v2 & prefix_mask) == prefix_key:
                                    bv2 = cutlass.Int32((o_v2 >> cutlass.Uint32(sh)) & cutlass.Uint32(0xFF))
                                    if bv2 < thr_b or (take_all and bv2 == thr_b):
                                        pos_w = atomicAdd_cta(s_counter.iterator, cutlass.Int32(1))
                                        s_indices[pos_w] = self.index_type(col_cur2 + cutlass.Int32(j2))
                                    elif (not take_all) and (bv2 == thr_b):
                                        loc_and = loc_and & cutlass.Int32(o_v2)
                                        loc_or = loc_or | cutlass.Int32(o_v2)
                                        has_eq = cutlass.Boolean(True)
                            col_cur2 += cutlass.Int32(step_vec)

                        for ei2 in range(tidx, total_edge, T):
                            col_e2 = cutlass.select_(ei2 < prologue_elems, row_start + ei2, left_start + ei2 - prologue_elems)
                            o_e2 = cutlass.Uint32(self.to_ordered(score[col_e2]))
                            if (o_e2 & prefix_mask) == prefix_key:
                                bv_e2 = cutlass.Int32((o_e2 >> cutlass.Uint32(sh)) & cutlass.Uint32(0xFF))
                                if bv_e2 < thr_b or (take_all and bv_e2 == thr_b):
                                    we2 = atomicAdd_cta(s_counter.iterator, cutlass.Int32(1))
                                    s_indices[we2] = self.index_type(col_e2)
                                elif (not take_all) and (bv_e2 == thr_b):
                                    loc_and = loc_and & cutlass.Int32(o_e2)
                                    loc_or = loc_or | cutlass.Int32(o_e2)
                                    has_eq = cutlass.Boolean(True)

                        if take_all:
                            rem = cutlass.Int32(0)
                        else:
                            _warp_flush_and_or(loc_and, loc_or, has_eq, s_warp_sums.iterator, s_warp_sums.iterator + cutlass.Int32(1))
                            self.cta_sync(s_cta_mbarrier, sync_phase)
                            rem = rem - prev_c
                            prefix_key = prefix_key | (cutlass.Uint32(thr_b) << cutlass.Uint32(sh))
                            prefix_mask = prefix_mask | byte_mask
                            cur_and = cutlass.Uint32(s_warp_sums[0])
                            cur_or = cutlass.Uint32(s_warp_sums[1])
                            if cur_and == cur_or:
                                prefix_key = cur_and
                                prefix_mask = full_mask

        if rem > cutlass.Int32(0):
            self._collect_boundary_ties_vectorized(
                score, row_start, row_start + length, rem, self.ordered_type(prefix_key), s_indices, s_histogram, s_cta_mbarrier, sync_phase, copy_atom
            )
        else:
            self.cta_sync(s_cta_mbarrier, sync_phase)

    @cute.jit
    def _select_smem_row_ord(
        self,
        tidx,
        score,
        copy_atom,
        row_start: cutlass.Int32,
        length: cutlass.Int32,
        s_row_ord,
        s_histogram,
        s_warp_sums,
        s_counter,
        s_num_input,
        s_threshold_bin_id,
        s_last_remain,
        s_indices,
        s_cta_mbarrier,
        sync_phase,
    ):
        """Implicit-index SMEM-only selector for rows fitting in ``s_row_ord`` (1.0x GMEM load)."""
        T = cutlass.const_expr(self.num_threads_per_cta)
        lane = tidx % cutlass.Int32(32)
        warp = tidx // cutlass.Int32(32)
        num_warps = cutlass.const_expr(T // 32)
        vec_size = cutlass.const_expr(self.vec_size)
        elem_bytes = cutlass.const_expr(self.dtype.width // 8)
        align_bytes = cutlass.const_expr(self.num_copy_bits // 8)
        step_vec = cutlass.const_expr(T * vec_size)
        is_fp32 = cutlass.const_expr(self.dtype == cutlass.Float32)
        needs_tie_break = cutlass.const_expr(self.deterministic or self.tie_break != 0)
        prefer_large = cutlass.const_expr(self.tie_break == 2)
        shifts = (24, 16, 8, 0) if is_fp32 else (8, 0)
        first_shift = cutlass.const_expr(24 if is_fp32 else 8)
        full_mask = cutlass.Uint32(0xFFFFFFFF) if is_fp32 else cutlass.Uint32(0xFFFF)

        if tidx < cutlass.Int32(256):
            s_histogram[tidx] = cutlass.Int32(0)
        if tidx == cutlass.Int32(0):
            s_counter[0] = cutlass.Int32(0)
            s_num_input[0] = cutlass.Int32(-1)
            s_num_input[1] = cutlass.Int32(0)
        self.cta_sync(s_cta_mbarrier, sync_phase)

        prologue_elems, vec_start, aligned_size, left_start, left_size = self._align_bounds(score, row_start, length)
        score_base_i64 = score.iterator.toint()
        total_edge = prologue_elems + left_size
        r_and = cutlass.Int32(-1)
        r_or = cutlass.Int32(0)
        r_any = cutlass.Boolean(False)
        frag0 = cute.make_rmem_tensor((vec_size,), self.dtype)
        ord_frag = cute.make_rmem_tensor((vec_size,), self.ordered_type)
        ord_cap_vec = cutlass.const_expr((cute.size(s_row_ord) // vec_size) * vec_size)
        s_row_ord_vec = cute.tiled_divide(cute.make_tensor(s_row_ord.iterator, cute.make_layout((ord_cap_vec,))), (vec_size,))

        col_cur0 = vec_start + tidx * cutlass.Int32(vec_size)
        vec_slot = tidx
        while col_cur0 < left_start:
            vptr = cute.make_ptr(
                self.dtype,
                score_base_i64 + cutlass.Int64(col_cur0) * cutlass.Int64(elem_bytes),
                cute.AddressSpace.gmem,
                assumed_align=align_bytes,
            )
            cute.copy(copy_atom, cute.make_tensor(vptr, cute.make_layout((vec_size,))), frag0)
            for j in cutlass.range_constexpr(vec_size):
                ov = self.to_ordered(frag0[j])
                ord_frag[j] = ov
                ov_u = cutlass.Uint32(ov)
                atomicAdd_cta(s_histogram.iterator + cutlass.Int32((ov_u >> cutlass.Uint32(first_shift)) & cutlass.Uint32(0xFF)), cutlass.Int32(1))
                o32 = cutlass.Int32(ov_u)
                r_and = r_and & o32
                r_or = r_or | o32
                r_any = cutlass.Boolean(True)
            if prologue_elems == cutlass.Int32(0):
                cute.autovec_copy(ord_frag, s_row_ord_vec[None, vec_slot])
            else:
                rel0 = col_cur0 - row_start
                for j in cutlass.range_constexpr(vec_size):
                    s_row_ord[rel0 + cutlass.Int32(j)] = ord_frag[j]
            col_cur0 += cutlass.Int32(step_vec)
            vec_slot += cutlass.Int32(T)

        for ei in range(tidx, total_edge, T):
            col_e = cutlass.select_(ei < prologue_elems, row_start + ei, left_start + ei - prologue_elems)
            rel_e = col_e - row_start
            ov_e = self.to_ordered(score[col_e])
            s_row_ord[rel_e] = ov_e
            ov_eu = cutlass.Uint32(ov_e)
            atomicAdd_cta(s_histogram.iterator + cutlass.Int32((ov_eu >> cutlass.Uint32(first_shift)) & cutlass.Uint32(0xFF)), cutlass.Int32(1))
            o32_e = cutlass.Int32(ov_eu)
            r_and = r_and & o32_e
            r_or = r_or | o32_e
            r_any = cutlass.Boolean(True)

        _warp_flush_and_or(r_and, r_or, r_any, s_num_input.iterator, s_num_input.iterator + cutlass.Int32(1))
        self.cta_sync(s_cta_mbarrier, sync_phase)
        cur_and = cutlass.Uint32(s_num_input[0])
        cur_or = cutlass.Uint32(s_num_input[1])

        if cur_and == cur_or:
            for oi in range(tidx, self.top_k, T):
                col_eq = (row_start + length - cutlass.Int32(self.top_k) + oi) if prefer_large else (row_start + oi)
                s_indices[oi] = self.index_type(col_eq)
            self.cta_sync(s_cta_mbarrier, sync_phase)
        else:
            prefix_key = cutlass.Uint32(0)
            prefix_mask = cutlass.Uint32(0)
            rem = cutlass.Int32(self.top_k)
            hist_ready = cutlass.Boolean(True)
            need_hist_sync = cutlass.Boolean(False)

            for shift in cutlass.range_constexpr(len(shifts)):
                sh = cutlass.const_expr(shifts[shift])
                is_last = cutlass.const_expr(shift == len(shifts) - 1)
                fuse_fast_ties = cutlass.const_expr(is_last and (not needs_tie_break))
                byte_mask = cutlass.Uint32(0xFF << sh)
                if rem > cutlass.Int32(0):
                    if ((cur_and ^ cur_or) & byte_mask) == cutlass.Uint32(0):
                        if hist_ready:
                            if tidx == cutlass.Int32(0):
                                s_histogram[cutlass.Int32((cur_and >> cutlass.Uint32(sh)) & cutlass.Uint32(0xFF))] = cutlass.Int32(0)
                            hist_ready = cutlass.Boolean(False)
                            need_hist_sync = cutlass.Boolean(True)
                        prefix_key = prefix_key | (cur_and & byte_mask)
                        prefix_mask = prefix_mask | byte_mask
                    else:
                        if not hist_ready:
                            if need_hist_sync:
                                self.cta_sync(s_cta_mbarrier, sync_phase)
                                need_hist_sync = cutlass.Boolean(False)
                            for hi in range(tidx, length, T):
                                ov_h = cutlass.Uint32(s_row_ord[hi])
                                if (ov_h & prefix_mask) == prefix_key:
                                    atomicAdd_cta(
                                        s_histogram.iterator + cutlass.Int32((ov_h >> cutlass.Uint32(sh)) & cutlass.Uint32(0xFF)),
                                        cutlass.Int32(1),
                                    )
                            self.cta_sync(s_cta_mbarrier, sync_phase)

                        s_out_cnt_t = cute.make_tensor(s_histogram.iterator + cutlass.Int32(256), cute.make_layout((1,)))
                        thr_b, prev_c, bin_c = self._block_scan_find_threshold(
                            s_histogram,
                            256,
                            rem,
                            s_warp_sums,
                            s_threshold_bin_id,
                            s_last_remain,
                            s_out_cnt_t,
                            s_cta_mbarrier,
                            sync_phase,
                            clear_hist=True,
                            reset_and_or_ptr=None if is_last else s_num_input,
                            reset_zero_ptr=s_num_input if fuse_fast_ties else None,
                        )
                        take_all_thr = (rem - prev_c) == bin_c
                        rem_ties = rem - prev_c
                        base_tie = cutlass.Int32(self.top_k) - rem_ties
                        loc_and = cutlass.Int32(-1)
                        loc_or = cutlass.Int32(0)
                        has_eq = cutlass.Boolean(False)
                        for fi in range(tidx, length, T):
                            ov_f = cutlass.Uint32(s_row_ord[fi])
                            if cutlass.const_expr(shift == 0) or ((ov_f & prefix_mask) == prefix_key):
                                bv_f = cutlass.Int32((ov_f >> cutlass.Uint32(sh)) & cutlass.Uint32(0xFF))
                                if bv_f < thr_b or (take_all_thr and bv_f == thr_b):
                                    pos_f = atomicAdd_cta(s_counter.iterator, cutlass.Int32(1))
                                    s_indices[pos_f] = self.index_type(row_start + fi)
                                elif (not take_all_thr) and (bv_f == thr_b):
                                    if cutlass.const_expr(fuse_fast_ties):
                                        tpos = atomicAdd_cta(s_num_input.iterator, cutlass.Int32(1))
                                        if tpos < rem_ties:
                                            s_indices[base_tie + tpos] = self.index_type(row_start + fi)
                                    elif cutlass.const_expr(not is_last):
                                        o32_f = cutlass.Int32(ov_f)
                                        loc_and = loc_and & o32_f
                                        loc_or = loc_or | o32_f
                                        has_eq = cutlass.Boolean(True)
                                        next_sh = cutlass.const_expr(shifts[shift + 1])
                                        atomicAdd_cta(
                                            s_histogram.iterator + cutlass.Int32((ov_f >> cutlass.Uint32(next_sh)) & cutlass.Uint32(0xFF)),
                                            cutlass.Int32(1),
                                        )

                        if cutlass.const_expr(fuse_fast_ties):
                            rem = cutlass.Int32(0)
                            hist_ready = cutlass.Boolean(False)
                        elif take_all_thr:
                            rem = cutlass.Int32(0)
                            hist_ready = cutlass.Boolean(False)
                        else:
                            if cutlass.const_expr(not is_last):
                                _warp_flush_and_or(loc_and, loc_or, has_eq, s_num_input.iterator, s_num_input.iterator + cutlass.Int32(1))
                            self.cta_sync(s_cta_mbarrier, sync_phase)
                            rem = rem - prev_c
                            prefix_key = prefix_key | (cutlass.Uint32(thr_b) << cutlass.Uint32(sh))
                            prefix_mask = prefix_mask | byte_mask
                            if cutlass.const_expr(not is_last):
                                cur_and = cutlass.Uint32(s_num_input[0])
                                cur_or = cutlass.Uint32(s_num_input[1])
                                hist_ready = cutlass.Boolean(True)
                                if cur_and == cur_or:
                                    prefix_key = cur_and
                                    prefix_mask = full_mask
                                    hist_ready = cutlass.Boolean(False)
                            else:
                                hist_ready = cutlass.Boolean(False)

            if rem > cutlass.Int32(0):
                if cutlass.const_expr(not needs_tie_break):
                    done_eq = cutlass.Boolean(False)
                    for ti in range(tidx, length, T):
                        if not done_eq:
                            if cutlass.Uint32(s_row_ord[ti]) == prefix_key:
                                pos_t = atomicAdd_cta(s_counter.iterator, cutlass.Int32(1))
                                if pos_t < cutlass.Int32(self.top_k):
                                    s_indices[pos_t] = self.index_type(row_start + ti)
                                else:
                                    done_eq = cutlass.Boolean(True)
                else:
                    # Ordered SMEM tie scan (forward for small/det, reverse for large), 1 sync per tile.
                    items = cutlass.const_expr(8)
                    tile_elems = cutlass.const_expr(T * items)
                    selected = cutlass.Int32(0)
                    base_out = cutlass.Int32(self.top_k) - rem
                    bank = cutlass.Int32(0)
                    tile_off = cutlass.Int32(0)
                    while tile_off < length and selected < rem:
                        local_mask = cutlass.Uint32(0)
                        for j in cutlass.range_constexpr(items):
                            if cutlass.const_expr(prefer_large):
                                rel_t = length - cutlass.Int32(1) - (tile_off + tidx * cutlass.Int32(items) + cutlass.Int32(j))
                                in_b = rel_t >= cutlass.Int32(0)
                            else:
                                rel_t = tile_off + tidx * cutlass.Int32(items) + cutlass.Int32(j)
                                in_b = rel_t < length
                            if in_b:
                                if cutlass.Uint32(s_row_ord[rel_t]) == prefix_key:
                                    local_mask |= cutlass.Uint32(1 << j)
                        cnt = cutlass.Int32(cute.arch.popc(local_mask))
                        w_incl = warp_scan(cnt, tidx, lane, num_threads_per_warp=32)
                        if lane == cutlass.Int32(31):
                            s_histogram[bank + warp] = w_incl
                        self.cta_sync(s_cta_mbarrier, sync_phase)
                        wv = cutlass.Int32(0)
                        if lane < cutlass.Int32(num_warps):
                            wv = s_histogram[bank + lane]
                        wv = warp_scan(wv, tidx, lane, num_threads_per_warp=32)
                        tile_total = cutlass.Int32(cute.arch.shuffle_sync(wv, cutlass.Int32(num_warps - 1)))
                        if tile_total > cutlass.Int32(0):
                            src_w = cutlass.select_(warp > cutlass.Int32(0), warp - cutlass.Int32(1), cutlass.Int32(0))
                            prev_w = cutlass.Int32(cute.arch.shuffle_sync(wv, src_w))
                            warp_base = cutlass.select_(warp > cutlass.Int32(0), prev_w, cutlass.Int32(0))
                            if local_mask != cutlass.Uint32(0):
                                pos_s = selected + warp_base + w_incl - cnt
                                m_iter = local_mask
                                while m_iter != cutlass.Uint32(0):
                                    lowbit = m_iter & (cutlass.Uint32(0) - m_iter)
                                    bit_i = cutlass.Int32(cute.arch.popc(lowbit - cutlass.Uint32(1)))
                                    if pos_s < rem:
                                        rel_sel = (
                                            (length - cutlass.Int32(1) - (tile_off + tidx * cutlass.Int32(items) + bit_i))
                                            if prefer_large
                                            else (tile_off + tidx * cutlass.Int32(items) + bit_i)
                                        )
                                        s_indices[base_out + pos_s] = self.index_type(row_start + rel_sel)
                                    pos_s += cutlass.Int32(1)
                                    m_iter = m_iter & (m_iter - cutlass.Uint32(1))
                            selected += tile_total
                        bank = bank ^ cutlass.Int32(32)
                        tile_off += cutlass.Int32(tile_elems)
            self.cta_sync(s_cta_mbarrier, sync_phase)

    @cute.jit
    def _fast_select_single_cta(
        self,
        tidx,
        score,
        copy_atom,
        row_start: cutlass.Int32,
        length: cutlass.Int32,
        s_histogram,
        s_counter,
        s_threshold_bin_id,
        s_num_input,
        s_indices,
        s_input_idx,
        s_last_remain,
        s_warp_sums,
        s_cta_mbarrier,
        sync_phase,
    ):
        """Zero-GMEM-spill single-pass selector: SMEM-cached short path + sampled-threshold streaming filter."""
        T = cutlass.const_expr(self.num_threads_per_cta)
        lane = tidx % cutlass.Int32(32)
        warp = tidx // cutlass.Int32(32)
        num_warps = cutlass.const_expr(T // 32)
        vec_size = cutlass.const_expr(self.vec_size)
        elem_bytes = cutlass.const_expr(self.dtype.width // 8)
        align_bytes = cutlass.const_expr(self.num_copy_bits // 8)
        step_vec = cutlass.const_expr(T * vec_size)
        is_fp32 = cutlass.const_expr(self.dtype == cutlass.Float32)
        prefer_large = cutlass.const_expr(self.tie_break == 2)
        shifts = (24, 16, 8, 0) if is_fp32 else (8, 0)

        idx_bytes = cutlass.const_expr(self.index_type.width // 8)
        ord_bytes = cutlass.const_expr(self.ordered_type.width // 8)
        s_input_bytes = cutlass.const_expr(self.num_buffer_smem_input_idx * self.indexer_topk_smem_input_size * idx_bytes)
        ord_cap = cutlass.const_expr(min(8192, s_input_bytes // ord_bytes))
        # Reserve 32 bytes (8 int32) at the tail of s_input_idx for Regime A reduction metadata.
        s_meta_off_i32 = cutlass.const_expr((s_input_bytes // 4) - 8)
        avail_bytes = cutlass.const_expr(s_meta_off_i32 * 4)
        cand_cap = cutlass.const_expr(((avail_bytes // (idx_bytes + ord_bytes)) // 32) * 32)
        idx_region_i32 = cutlass.const_expr((cand_cap * idx_bytes + 3) // 4)
        sample_cap = cutlass.const_expr(min(8192, (avail_bytes // ord_bytes // 1024) * 1024))
        can_sample = cutlass.const_expr((cand_cap >= self.top_k + 512) and (sample_cap >= 1024))
        first_shift = cutlass.const_expr(24 if is_fp32 else 8)

        base_i32 = cute.recast_ptr(s_input_idx.iterator, dtype=cutlass.Int32)
        s_row_ord = cute.make_tensor(cute.recast_ptr(base_i32, dtype=self.ordered_type), cute.make_layout((ord_cap,)))
        if cutlass.const_expr(self.max_num_cols <= ord_cap):
            # Compile-time Regime 0 specialization: avoids emitting dead Regime A / fallback code.
            self._select_smem_row_ord(
                tidx,
                score,
                copy_atom,
                row_start,
                length,
                s_row_ord,
                s_histogram,
                s_warp_sums,
                s_counter,
                s_num_input,
                s_threshold_bin_id,
                s_last_remain,
                s_indices,
                s_cta_mbarrier,
                sync_phase,
            )
            return
        s_sample = cute.make_tensor(cute.recast_ptr(base_i32, dtype=self.ordered_type), cute.make_layout((sample_cap,)))
        s_cand_idx = cute.make_tensor(cute.recast_ptr(base_i32, dtype=self.index_type), cute.make_layout((cand_cap,)))
        s_cand_ord = cute.make_tensor(cute.recast_ptr(base_i32 + idx_region_i32, dtype=self.ordered_type), cute.make_layout((cand_cap,)))
        s_meta = cute.make_tensor(base_i32 + s_meta_off_i32, cute.make_layout((8,)))

        if length <= cutlass.Int32(ord_cap):
            # Regime 0 (rows fitting in SMEM ordered buffer): implicit-index 1.0x GMEM load.
            self._select_smem_row_ord(
                tidx,
                score,
                copy_atom,
                row_start,
                length,
                s_row_ord,
                s_histogram,
                s_warp_sums,
                s_counter,
                s_num_input,
                s_threshold_bin_id,
                s_last_remain,
                s_indices,
                s_cta_mbarrier,
                sync_phase,
            )
        elif cutlass.const_expr(can_sample):
            # Regime A (long rows > ord_cap): Coalesced sample -> threshold -> 1.0x streaming filter.
            s_cur = cutlass.Int32(min(max(512, T), sample_cap))
            if length >= cutlass.Int32(196608):
                s_cur = cutlass.Int32(min(8192, sample_cap))
            elif length >= cutlass.Int32(49152):
                s_cur = cutlass.Int32(min(4096, sample_cap))
            elif length >= cutlass.Int32(16384):
                s_cur = cutlass.Int32(min(max(1024, T), sample_cap))

            num_groups = s_cur // cutlass.Int32(32)
            groups_per_warp = num_groups // cutlass.Int32(num_warps)
            span_s = length - cutlass.Int32(32)

            if tidx < cutlass.Int32(256):
                s_histogram[tidx] = cutlass.Int32(0)
            if tidx == cutlass.Int32(0):
                s_meta[0] = cutlass.Int32(-1)  # s_and
                s_meta[1] = cutlass.Int32(0)  # s_or
                s_meta[2] = cutlass.Int32(0)  # eq_tot
                s_meta[3] = cutlass.Int32(0x7FFFFFFF)  # eq_min
                s_meta[4] = cutlass.Int32(-1)  # eq_max
                s_num_input[0] = cutlass.Int32(0)  # lt_cnt
                s_counter[0] = cutlass.Int32(0)
            self.cta_sync(s_cta_mbarrier, sync_phase)

            s_and_l = cutlass.Int32(-1)
            s_or_l = cutlass.Int32(0)
            for g in range(groups_per_warp):
                global_g = warp + g * cutlass.Int32(num_warps)
                base_col = row_start + cutlass.Int32((cutlass.Int64(global_g) * cutlass.Int64(span_s)) // cutlass.Int64(num_groups))
                ord_s = self.to_ordered(score[base_col + lane])
                s_sample[global_g * cutlass.Int32(32) + lane] = ord_s
                ov_su = cutlass.Uint32(ord_s)
                atomicAdd_cta(s_histogram.iterator + cutlass.Int32((ov_su >> cutlass.Uint32(first_shift)) & cutlass.Uint32(0xFF)), cutlass.Int32(1))
                o32_s = cutlass.Int32(ov_su)
                s_and_l = s_and_l & o32_s
                s_or_l = s_or_l | o32_s

            _warp_flush_and_or(s_and_l, s_or_l, cutlass.Boolean(True), s_meta.iterator, s_meta.iterator + cutlass.Int32(1))
            self.cta_sync(s_cta_mbarrier, sync_phase)

            s_and_u = cutlass.Uint32(s_meta[0])
            s_or_u = cutlass.Uint32(s_meta[1])
            t_sample = s_and_u

            if s_and_u == s_or_u:
                self.cta_sync(s_cta_mbarrier, sync_phase)
                if tidx == cutlass.Int32(0):
                    s_histogram[cutlass.Int32((s_and_u >> cutlass.Uint32(first_shift)) & cutlass.Uint32(0xFF))] = cutlass.Int32(0)
                    s_meta[0] = cutlass.Int32(-1)
                    s_meta[1] = cutlass.Int32(0)
            else:
                # Binomial std dev sigma = sqrt(mu * (S - mu) / S), conservative rank R = mu + 4 * sigma + 5.
                mu_i = min(max((cutlass.Int32(self.top_k) * s_cur + length - cutlass.Int32(1)) // length, cutlass.Int32(1)), s_cur)
                var_i = max((mu_i * (s_cur - mu_i)) // s_cur, cutlass.Int32(1))
                sq = cutlass.Int32(1) << ((cutlass.Int32(32) - cutlass.Int32(cute.arch.clz(cutlass.Uint32(var_i)))) >> cutlass.Int32(1))
                sq = (sq + var_i // sq) >> cutlass.Int32(1)
                sq = (sq + var_i // sq) >> cutlass.Int32(1)
                r_rem = min(mu_i + cutlass.Int32(4) * sq + cutlass.Int32(5), s_cur)

                t_key = cutlass.Uint32(0)
                t_mask = cutlass.Uint32(0)
                step0_done = cutlass.Boolean(False)
                s0_hist_ready = cutlass.Boolean(True)
                s0_need_pre_sync = cutlass.Boolean(False)
                for ss in cutlass.range_constexpr(len(shifts)):
                    ssh = cutlass.const_expr(shifts[ss])
                    sbm = cutlass.Uint32(0xFF << ssh)
                    rem_low_mask = cutlass.Uint32((1 << ssh) - 1)
                    if not step0_done:
                        if ((s_and_u ^ s_or_u) & sbm) == cutlass.Uint32(0):
                            if s0_hist_ready:
                                if tidx == cutlass.Int32(0):
                                    s_histogram[cutlass.Int32((s_and_u >> cutlass.Uint32(ssh)) & cutlass.Uint32(0xFF))] = cutlass.Int32(0)
                                s0_hist_ready = cutlass.Boolean(False)
                                s0_need_pre_sync = cutlass.Boolean(True)
                            t_key = t_key | (s_and_u & sbm)
                            t_mask = t_mask | sbm
                        else:
                            if not s0_hist_ready:
                                if s0_need_pre_sync:
                                    self.cta_sync(s_cta_mbarrier, sync_phase)
                                    s0_need_pre_sync = cutlass.Boolean(False)
                                for si in range(tidx, s_cur, T):
                                    ov_s = cutlass.Uint32(s_sample[si])
                                    if (ov_s & t_mask) == t_key:
                                        sb = cutlass.Int32((ov_s >> cutlass.Uint32(ssh)) & cutlass.Uint32(0xFF))
                                        atomicAdd_cta(s_histogram.iterator + sb, cutlass.Int32(1))
                                self.cta_sync(s_cta_mbarrier, sync_phase)
                            s_scnt_t = cute.make_tensor(s_histogram.iterator + cutlass.Int32(256), cute.make_layout((1,)))
                            sthr, sprev, scnt = self._block_scan_find_threshold(
                                s_histogram,
                                256,
                                r_rem,
                                s_warp_sums,
                                s_threshold_bin_id,
                                s_last_remain,
                                s_scnt_t,
                                s_cta_mbarrier,
                                sync_phase,
                                clear_hist=True,
                                reset_and_or_ptr=s_meta,
                            )
                            s0_hist_ready = cutlass.Boolean(False)
                            t_key = t_key | (cutlass.Uint32(sthr) << cutlass.Uint32(ssh))
                            t_mask = t_mask | sbm
                            if cutlass.const_expr(ssh > 0 and cand_cap > 1024):
                                max_extra = cutlass.select_(length >= cutlass.Int32(262144), cutlass.Int32(256), cutlass.Int32(512))
                                if cutlass.Int64(scnt) * cutlass.Int64(length) <= cutlass.Int64(s_cur) * cutlass.Int64(max_extra):
                                    t_key = t_key | rem_low_mask
                                    step0_done = cutlass.Boolean(True)
                            r_rem = r_rem - sprev
                t_sample = t_key

            # Step 1: Single-pass vectorized streaming filter (s_num_input[0], s_meta[2..4] pre-initialized).
            prologue_elems, vec_start, aligned_size, left_start, left_size = self._align_bounds(score, row_start, length)
            score_base_i64 = score.iterator.toint()
            total_edge = prologue_elems + left_size
            eq_cnt_local = cutlass.Int32(0)
            eq_min_local = cutlass.Int32(0x7FFFFFFF)
            eq_max_local = cutlass.Int32(-1)
            lt_overflow = cutlass.Boolean(False)
            frag1 = cute.make_rmem_tensor((vec_size,), self.dtype)

            col_cur1 = vec_start + tidx * cutlass.Int32(vec_size)
            while col_cur1 < left_start:
                vptr = cute.make_ptr(
                    self.dtype,
                    score_base_i64 + cutlass.Int64(col_cur1) * cutlass.Int64(elem_bytes),
                    cute.AddressSpace.gmem,
                    assumed_align=align_bytes,
                )
                cute.copy(copy_atom, cute.make_tensor(vptr, cute.make_layout((vec_size,))), frag1)
                for j in cutlass.range_constexpr(vec_size):
                    ov = cutlass.Uint32(self.to_ordered(frag1[j]))
                    if ov <= t_sample:
                        col = col_cur1 + cutlass.Int32(j)
                        if ov < t_sample:
                            if not lt_overflow:
                                pos = atomicAdd_cta(s_num_input.iterator, cutlass.Int32(1))
                                if pos < cutlass.Int32(cand_cap):
                                    s_cand_idx[pos] = self.index_type(col)
                                    s_cand_ord[pos] = self.ordered_type(ov)
                                else:
                                    lt_overflow = cutlass.Boolean(True)
                        else:
                            if eq_cnt_local == cutlass.Int32(0):
                                eq_min_local = col
                            eq_max_local = col
                            eq_cnt_local += cutlass.Int32(1)
                col_cur1 += cutlass.Int32(step_vec)

            for ei in range(tidx, total_edge, T):
                col_e = cutlass.select_(ei < prologue_elems, row_start + ei, left_start + ei - prologue_elems)
                ov_e = cutlass.Uint32(self.to_ordered(score[col_e]))
                if ov_e <= t_sample:
                    if ov_e < t_sample:
                        if not lt_overflow:
                            pos_e = atomicAdd_cta(s_num_input.iterator, cutlass.Int32(1))
                            if pos_e < cutlass.Int32(cand_cap):
                                s_cand_idx[pos_e] = self.index_type(col_e)
                                s_cand_ord[pos_e] = self.ordered_type(ov_e)
                            else:
                                lt_overflow = cutlass.Boolean(True)
                    else:
                        eq_cnt_local += cutlass.Int32(1)
                        eq_min_local = min(eq_min_local, col_e)
                        eq_max_local = max(eq_max_local, col_e)

            _warp_flush_sum(eq_cnt_local, s_meta.iterator + cutlass.Int32(2))
            _warp_flush_minmax(
                eq_min_local, eq_max_local, eq_cnt_local > cutlass.Int32(0), s_meta.iterator + cutlass.Int32(3), s_meta.iterator + cutlass.Int32(4)
            )
            self.cta_sync(s_cta_mbarrier, sync_phase)

            n_lt = s_num_input[0]
            n_eq = s_meta[2]
            eq_min_i = s_meta[3]
            eq_max_i = s_meta[4]

            if n_lt == cutlass.Int32(0) and n_eq == length:
                # Case 1: All elements in the row are identical.
                for oi in range(tidx, self.top_k, T):
                    col_eq = (row_start + length - cutlass.Int32(self.top_k) + oi) if prefer_large else (row_start + oi)
                    s_indices[oi] = self.index_type(col_eq)
                self.cta_sync(s_cta_mbarrier, sync_phase)
            elif n_lt >= cutlass.Int32(self.top_k) and n_lt <= cutlass.Int32(cand_cap):
                # Case 2: All true top-K elements (and their exact ties) fit in SMEM.
                # s_histogram[0..255], s_counter[0], and s_meta[0..1] are already clean before Step 1's sync.
                la = cutlass.Int32(-1)
                lo = cutlass.Int32(0)
                lany = cutlass.Boolean(False)
                for li in range(tidx, n_lt, T):
                    lo_u = cutlass.Uint32(s_cand_ord[li])
                    atomicAdd_cta(s_histogram.iterator + cutlass.Int32((lo_u >> cutlass.Uint32(first_shift)) & cutlass.Uint32(0xFF)), cutlass.Int32(1))
                    lo32 = cutlass.Int32(lo_u)
                    la = la & lo32
                    lo = lo | lo32
                    lany = cutlass.Boolean(True)
                _warp_flush_and_or(la, lo, lany, s_meta.iterator, s_meta.iterator + cutlass.Int32(1))
                self.cta_sync(s_cta_mbarrier, sync_phase)
                self._refine_cached_candidates(
                    tidx,
                    s_cand_idx,
                    s_cand_ord,
                    n_lt,
                    cand_cap,
                    cutlass.Uint32(s_meta[0]),
                    cutlass.Uint32(s_meta[1]),
                    cutlass.Int32(self.top_k),
                    s_histogram,
                    s_warp_sums,
                    s_counter,
                    s_num_input,
                    s_threshold_bin_id,
                    s_last_remain,
                    s_indices,
                    s_meta,
                    s_cta_mbarrier,
                    sync_phase,
                    has_init_hist=True,
                )
            elif n_lt < cutlass.Int32(self.top_k) and (n_lt + n_eq) >= cutlass.Int32(self.top_k):
                # Case 3: Exact boundary is t_sample; all n_lt strict winners fit in s_cand_idx.
                for wi in range(tidx, n_lt, T):
                    s_indices[wi] = s_cand_idx[wi]
                rem_eq = cutlass.Int32(self.top_k) - n_lt
                if rem_eq == cutlass.Int32(1):
                    if tidx == cutlass.Int32(0):
                        s_indices[self.top_k - 1] = self.index_type(eq_max_i if prefer_large else eq_min_i)
                    self.cta_sync(s_cta_mbarrier, sync_phase)
                else:
                    self.cta_sync(s_cta_mbarrier, sync_phase)
                    self._collect_boundary_ties_vectorized(
                        score,
                        eq_min_i,
                        eq_max_i + cutlass.Int32(1),
                        rem_eq,
                        self.ordered_type(t_sample),
                        s_indices,
                        s_histogram,
                        s_cta_mbarrier,
                        sync_phase,
                        copy_atom,
                    )
            else:
                # Case 4: Sample miss or candidate overflow -> exact multi-pass fallback.
                self._refine_from_score_full(
                    tidx,
                    score,
                    copy_atom,
                    row_start,
                    length,
                    s_histogram,
                    s_warp_sums,
                    s_counter,
                    s_threshold_bin_id,
                    s_last_remain,
                    s_indices,
                    s_cta_mbarrier,
                    sync_phase,
                )
        else:
            # Tiny-SMEM specialization where cand_cap < top_k + 512.
            self._refine_from_score_full(
                tidx,
                score,
                copy_atom,
                row_start,
                length,
                s_histogram,
                s_warp_sums,
                s_counter,
                s_threshold_bin_id,
                s_last_remain,
                s_indices,
                s_cta_mbarrier,
                sync_phase,
            )

    @cute.jit
    def _store_topk_outputs(self, tidx, score, indices, dst, dst_values, s_indices):
        """Phase 3: gather selected indices (and optional values) from SMEM and store to output."""
        vecsize_out = cutlass.const_expr(
            min(
                self.top_k,
                cute.ceil_div(self.top_k, self.num_threads_per_cta),
                self.num_copy_bits // self.dtype.width,
                # TODO: only tested for float32. need to check for other dtypes.
                # Odd top_k cannot be tiled by width-2 vectorized stores (there is
                # no scalar tail), so fall back to scalar stores in that case.
                2 if self.top_k % 2 == 0 else 1,
            )
        )
        assert self.top_k % vecsize_out == 0

        nvec_per_thread = cutlass.const_expr(cute.ceil_div(self.top_k, vecsize_out * self.num_threads_per_cta))
        topk_vals = cute.make_rmem_tensor((vecsize_out, nvec_per_thread), self.dtype)
        topk_indices = cute.make_rmem_tensor((vecsize_out, nvec_per_thread), cutlass.Int32)

        stride = self.num_threads_per_cta * vecsize_out
        for i in cutlass.range(nvec_per_thread, unroll_full=True):
            idx = i * stride + tidx % self.num_threads_per_cta * vecsize_out
            if idx < self.top_k:
                for v in cutlass.range(vecsize_out, unroll_full=True):
                    index_raw = s_indices[idx + v]
                    index = cutlass.Int32(cutlass.Uint32(index_raw))
                    if cutlass.const_expr(self.return_val):
                        topk_vals[v, i] = score[index]
                    if cutlass.const_expr(self.merge_blocks):
                        topk_indices[v, i] = indices[index]
                    else:
                        topk_indices[v, i] = index
        # [atom, rest_vec]
        mIndices_store = cute.tiled_divide(dst, (vecsize_out,))
        if cutlass.const_expr(self.return_val):
            mValues_store = cute.tiled_divide(dst_values, (vecsize_out,))
        # i represents the index of the vector in the output.
        for i in cutlass.range(cute.size(topk_vals.shape, [1]), unroll_full=True):
            col = i * self.num_threads_per_cta + tidx % self.num_threads_per_cta
            if col < self.top_k // vecsize_out:
                cute.autovec_copy(topk_indices[None, i], mIndices_store[None, col])
                if cutlass.const_expr(self.return_val):
                    cute.autovec_copy(topk_vals[None, i], mValues_store[None, col])

    @cute.jit
    def prefix_sum_and_find_threshold_coarse(
        self,
        tidx,
        s_histogram,
        s_warp_sums,
        num_warps,
        s_threshold_bin_id,
        s_num_input,
        s_counter,
        s_last_remain,
        topk_remaining,
        g_num_input,
        s_cta_mbarrier,
        sync_phase,
        s_num_input_idx=0,
    ):
        """Scan the coarse histogram and publish the selected radix bin."""
        if cutlass.const_expr(self.radix <= self.num_threads_per_cta):
            previous = 0
            if tidx < cutlass.Int32(self.radix):
                val = s_histogram[tidx]
                val, total_sum = block_prefix_sum_kernel(val, s_warp_sums, tidx, self.radix, num_warps, barrier_id=1)
                s_histogram[tidx] = val
                # sync among self.radix threads
                cute.arch.barrier(barrier_id=1, number_of_threads=self.radix)

                if tidx > 0:
                    previous = s_histogram[tidx - 1]
                if previous <= topk_remaining and s_histogram[tidx] > topk_remaining:
                    s_threshold_bin_id[0] = tidx
                    s_num_input[s_num_input_idx] = 0
                    if cutlass.const_expr(self.enable_gmem_store):
                        g_num_input[s_num_input_idx] = 0
                    # TODO: the difference between 1 and 2.
                    s_counter[0] = 0
            # sync among all threads in a cta.
            self.cta_sync(s_cta_mbarrier, sync_phase)
        else:
            assert self.radix % self.num_threads_per_cta == 0
            previous_sum = 0
            val = 0
            total_sum = 0
            for i in range(tidx, self.radix, self.num_threads_per_cta):
                val = s_histogram[i]
                val, total_sum = block_prefix_sum_kernel(
                    val,
                    s_warp_sums,
                    tidx,
                    self.num_threads_per_cta,
                    num_warps,
                    barrier_id=2,
                    need_total_sum=True,
                )
                s_histogram[i] = val + previous_sum
                previous_sum = previous_sum + total_sum
                cute.arch.barrier(barrier_id=2, number_of_threads=self.num_threads_per_cta)
            # sync among all threads in a cta.
            self.cta_sync(s_cta_mbarrier, sync_phase)

            previous = 0
            run_loop = True
            if tidx > 0:
                previous = s_histogram[tidx - 1]
            if previous <= topk_remaining and s_histogram[tidx] > topk_remaining:
                s_threshold_bin_id[0] = tidx
                s_num_input[s_num_input_idx] = 0
                if cutlass.const_expr(self.enable_gmem_store):
                    g_num_input[s_num_input_idx] = 0
                # the difference between coarse and fine-grained.
                s_counter[0] = 0
                run_loop = False

            if run_loop:
                run_next_loop = True
                for i in range(
                    tidx + self.num_threads_per_cta,
                    self.radix,
                    self.num_threads_per_cta,
                ):
                    if run_next_loop:
                        previous = s_histogram[i - 1]
                        if previous <= topk_remaining and s_histogram[i] > topk_remaining:
                            s_threshold_bin_id[0] = i
                            s_num_input[s_num_input_idx] = 0
                            if cutlass.const_expr(self.enable_gmem_store):
                                g_num_input[s_num_input_idx] = 0
                            # the difference between coarse and fine-grained.
                            s_counter[0] = 0
                            run_next_loop = False
            # sync among all threads in a cta.
            self.cta_sync(s_cta_mbarrier, sync_phase)

    @cute.jit
    def prefix_sum_and_find_threshold_fine_grained(
        self,
        tidx,
        s_histogram,
        s_warp_sums,
        num_warps,
        s_threshold_bin_id,
        s_num_input,
        s_counter,
        s_last_remain,
        topk_remaining,
        g_num_input,
        s_cta_mbarrier,
        sync_phase,
        s_num_input_idx=0,
    ):
        """Scan the fine histogram and publish its bin and residual rank."""
        if cutlass.const_expr(self.radix <= self.num_threads_per_cta):
            previous = 0
            if tidx < cutlass.Int32(self.radix):
                val = s_histogram[tidx]
                val, total_sum = block_prefix_sum_kernel(val, s_warp_sums, tidx, self.radix, num_warps, barrier_id=1)
                s_histogram[tidx] = val
                # sync
                cute.arch.barrier(barrier_id=1, number_of_threads=self.radix)

                if tidx > 0:
                    previous = s_histogram[tidx - 1]
                if previous <= topk_remaining and s_histogram[tidx] > topk_remaining:
                    s_threshold_bin_id[0] = tidx
                    s_num_input[s_num_input_idx] = 0
                    if cutlass.const_expr(self.enable_gmem_store):
                        g_num_input[s_num_input_idx] = 0
                    # the first difference between coarse and fine-grained.
                    s_last_remain[0] = topk_remaining - previous
            self.cta_sync(s_cta_mbarrier, sync_phase)
        else:
            assert self.radix % self.num_threads_per_cta == 0
            previous_sum = 0
            val = 0
            total_sum = 0
            for i in range(tidx, self.radix, self.num_threads_per_cta):
                val = s_histogram[i]
                val, total_sum = block_prefix_sum_kernel(
                    val,
                    s_warp_sums,
                    tidx,
                    self.num_threads_per_cta,
                    num_warps,
                    barrier_id=2,
                    need_total_sum=True,
                )
                s_histogram[i] = val + previous_sum
                previous_sum = previous_sum + total_sum
                cute.arch.barrier(barrier_id=2, number_of_threads=self.num_threads_per_cta)
            # sync among all threads in a cta.
            self.cta_sync(s_cta_mbarrier, sync_phase)

            previous = 0
            run_loop = True
            if tidx > 0:
                previous = s_histogram[tidx - 1]
            if previous <= topk_remaining and s_histogram[tidx] > topk_remaining:
                s_threshold_bin_id[0] = tidx
                s_num_input[s_num_input_idx] = 0
                if cutlass.const_expr(self.enable_gmem_store):
                    g_num_input[s_num_input_idx] = 0
                # the difference between coarse and fine-grained.
                s_last_remain[0] = topk_remaining - previous
                run_loop = False
            if run_loop:
                run_next_loop = True
                for i in range(
                    tidx + self.num_threads_per_cta,
                    self.radix,
                    self.num_threads_per_cta,
                ):
                    if run_next_loop:
                        previous = s_histogram[i - 1]
                        if previous <= topk_remaining and s_histogram[i] > topk_remaining:
                            s_threshold_bin_id[0] = i
                            s_num_input[s_num_input_idx] = 0
                            if cutlass.const_expr(self.enable_gmem_store):
                                g_num_input[s_num_input_idx] = 0
                            # the difference between coarse and fine-grained.
                            s_last_remain[0] = topk_remaining - previous
                            run_next_loop = False
            # sync among all threads in a cta.
            self.cta_sync(s_cta_mbarrier, sync_phase)

    @cute.jit
    def indexer_topk_kernel_per_row(
        self,
        input: cute.Tensor,
        # gmem, used for the merge blocks kernel.
        input_indices: cute.Tensor,
        extra_buffer: cute.Tensor,
        output_indices: cute.Tensor,
        output_values: cute.Tensor,
        tiler_mn: cute.Shape,
        copy_atom: cute.CopyAtom,
        tiled_copy: cute.TiledCopy,
        row_start: int,
        length: int,
        bidx: int,
        s_histogram,
        s_counter,
        s_threshold_bin_id,
        s_num_input,
        g_num_input,
        s_indices,
        s_input_idx,
        s_last_remain,
        num_warps,
        s_warp_sums,
        s_cta_mbarrier,
        s_index_bits,
    ):
        """CuTe DSL implementation of TopK kernel based on radix-based filter algorithm."""
        # # Thread and block indexing
        tidx, _, _ = cute.arch.thread_idx()
        sync_phase = cute.make_rmem_tensor((1,), cutlass.Int32)
        sync_phase[0] = 0

        score = input[bidx, None]
        indices = input_indices[bidx, None] if cutlass.const_expr(self.merge_blocks) else None
        if cutlass.const_expr(self.enable_multi_cta):
            dst = output_indices
            dst_values = output_values if cutlass.const_expr(self.return_val) else None
        else:
            dst = output_indices[bidx, None]
            dst_values = output_values[bidx, None] if cutlass.const_expr(self.return_val) else None

        s_input_bytes = cutlass.const_expr(self.num_buffer_smem_input_idx * self.indexer_topk_smem_input_size * (self.index_type.width // 8))
        use_fast_path = cutlass.const_expr(
            (not self.merge_blocks)
            and (not self.enable_multi_cta)
            and (s_input_bytes >= 8192)
            and (self.num_threads_per_cta >= 256)
            and (2048 % self.num_threads_per_cta == 0)
        )
        if cutlass.const_expr(use_fast_path):
            # Trivial case: length <= top_k
            if length <= self.top_k:
                for i in range(tidx, self.top_k, self.num_threads_per_cta):
                    if i < length:
                        col = row_start + i
                        dst[i] = col
                        if cutlass.const_expr(self.return_val):
                            dst_values[i] = score[col]
                    else:
                        dst[i] = -1
                        if cutlass.const_expr(self.return_val):
                            dst_values[i] = dst_values.element_type(dst_values.element_type.inf * dst_values.element_type(-1.0))
            else:
                if cutlass.const_expr(self.deterministic):
                    if tidx == 0:
                        cute.arch.mbarrier_init(s_cta_mbarrier.iterator, self.num_threads_per_cta)
                    cute.arch.mbarrier_init_fence()
                    # Publish initialization before any thread arrives on the mbarrier.
                    cute.arch.barrier()
                self._fast_select_single_cta(
                    tidx,
                    score,
                    copy_atom,
                    cutlass.Int32(row_start),
                    cutlass.Int32(length),
                    s_histogram,
                    s_counter,
                    s_threshold_bin_id,
                    s_num_input,
                    s_indices,
                    s_input_idx,
                    s_last_remain,
                    s_warp_sums,
                    s_cta_mbarrier,
                    sync_phase,
                )
                if cutlass.const_expr(self.deterministic):
                    self.sort_selected_indices(row_start, length, s_indices, s_histogram, s_cta_mbarrier, sync_phase, s_index_bits)
                self._store_topk_outputs(tidx, score, indices, dst, dst_values, s_indices)
            return
        # Note, for multi-cta version, each ctas must have its own extra_buffer.
        if cutlass.const_expr(self.enable_gmem_store):
            if cutlass.const_expr(self.enable_multi_cta):
                _, grid_dim_y, _ = cute.arch.grid_dim()
                bidx_val, bidy_val, _ = cute.arch.block_idx()
                buffer_row_id = cutlass.Int64(bidx_val) * cutlass.Int64(grid_dim_y) + cutlass.Int64(bidy_val)
            else:
                buffer_row_id = cutlass.Int64(bidx)
            buffer = self._slice_row_64bit(extra_buffer, buffer_row_id)

        # for initial scalar load part.
        row_ptr = score.iterator + row_start
        row_addr_u64 = row_ptr.toint()

        # 256/8 = 32bytes
        align_bytes = self.num_copy_bits // 8
        # fp32: 4bytes
        elem_bytes = self.dtype.width // 8

        misalign = row_addr_u64 % align_bytes
        fix_bytes = cutlass.Int64(0)
        if misalign != 0:
            fix_bytes = align_bytes - misalign

        prologue_elems = cutlass.Int32(fix_bytes // elem_bytes)
        # A row shorter than the bytes up to the next aligned address is all prologue.
        if prologue_elems > length:
            prologue_elems = length

        remaining = length - prologue_elems
        aligned_size = (remaining // self.vec_size) * self.vec_size
        left_size = remaining - aligned_size

        vec_start = row_start + prologue_elems
        left_start = vec_start + aligned_size

        shape = input.shape

        idX = cute.make_identity_tensor((shape[0], aligned_size))
        input_ptr = input.iterator + vec_start
        input_addr_u64 = input_ptr.toint()
        input_ptr_aligned = cute.make_ptr(self.dtype, input_addr_u64, input.memspace, assumed_align=align_bytes)

        input_tensor = cute.make_tensor(
            input_ptr_aligned,
            cute.make_layout((shape[0], aligned_size), stride=input.stride),
        )

        # slice for CTAs
        gX, cX = [cute.local_tile(mT, tiler_mn, (bidx, None)) for mT in (input_tensor, idX)]
        # Note, we use gX_aligned here to avoid the alignment issue when the input is not aligned.
        gX_aligned_ptr = cute.make_ptr(self.dtype, gX.iterator.toint(), gX.memspace, assumed_align=align_bytes)
        gX_aligned = cute.make_tensor(gX_aligned_ptr, cute.make_layout(gX.shape, stride=gX.stride))

        self.num_sub_tiles = gX.shape[2]

        thr_copy = tiled_copy.get_slice(tidx)

        tXgX = thr_copy.partition_S(gX_aligned)
        tXcX = thr_copy.partition_S(cX)[(0, None), None, None, None]
        tXrX = cute.make_fragment_like(tXgX[None, None, None, 0])

        tXcX_tile = thr_copy.partition_S(cX)

        # Trivial case: length <= top_k
        if length <= self.top_k:
            for i in range(tidx, self.top_k, self.num_threads_per_cta):
                # TODO: add multi-cta version support here.
                if i < length:
                    col = row_start + i
                    if cutlass.const_expr(self.merge_blocks):
                        dst[i] = indices[col]
                    else:
                        dst[i] = col
                    if cutlass.const_expr(self.return_val):
                        dst_values[i] = score[col]
                else:
                    dst[i] = -1
                    if cutlass.const_expr(self.return_val):
                        dst_values[i] = dst_values.element_type(dst_values.element_type.inf * dst_values.element_type(-1.0))
        else:
            if cutlass.const_expr(self.deterministic):
                if tidx == 0:
                    cute.arch.mbarrier_init(s_cta_mbarrier.iterator, self.num_threads_per_cta)
                cute.arch.mbarrier_init_fence()
                # Publish initialization before any thread arrives on the mbarrier.
                cute.arch.barrier()

            topk_remaining = self.top_k

            val_one = cutlass.Int32(1)
            val_one_negative = cutlass.Int32(-1)

            # Stage 1: Coarse histogram.
            if tidx < self.radix + 1:
                s_histogram[tidx] = 0
            self.cta_sync(s_cta_mbarrier, sync_phase)

            # 1.1 Build histogram with vectorized loads
            vec_size = self.vec_size

            for tile_idx in range(self.num_sub_tiles):
                tXpX_tile = self.predicate_tile(
                    tXcX_tile[None, None, None, tile_idx],
                    cutlass.Int32(aligned_size),
                )
                cute.copy(
                    copy_atom,
                    tXgX[None, None, None, tile_idx],
                    tXrX,
                    pred=tXpX_tile[None, None, None],
                )
                self._fill_oob(
                    tXrX,
                    tXpX_tile[None, None, None],
                    -tXrX.element_type.inf,
                )

                cur_tXcX = tXcX[None, None, None, tile_idx]
                for i in cutlass.range(cute.size(tXrX), unroll_full=True):
                    relative_idx = cutlass.Int32(cur_tXcX[i // vec_size][1] + i % vec_size)
                    # The predicated copy fills lanes outside aligned_size with
                    # -inf, but those lanes are not part of the input row and
                    # must not contribute to the radix histogram.
                    if relative_idx < aligned_size:
                        bin_val = self.to_coarse_key(tXrX[i])
                        atomicAdd(
                            s_histogram.iterator + cutlass.Int32(bin_val),
                            val_one,
                        )

            # for initial scalar load part.
            for j in range(tidx, prologue_elems, self.num_threads_per_cta):
                col_idx = cutlass.Int32(row_start + j)
                raw = score[col_idx]
                bin_val = self.to_coarse_key(raw)
                atomicAdd(
                    s_histogram.iterator + cutlass.Int32(bin_val),
                    val_one,
                )

            # for left part (left_size)
            for j in range(tidx, left_size, self.num_threads_per_cta):
                col_idx = cutlass.Int32(left_start + j)
                raw = score[col_idx]
                bin_val = self.to_coarse_key(raw)
                atomicAdd(
                    s_histogram.iterator + cutlass.Int32(bin_val),
                    val_one,
                )

            self.cta_sync(s_cta_mbarrier, sync_phase)

            # 1.2 and 1.3  Suffix sum to find threshold and find threshold bin
            self.prefix_sum_and_find_threshold_coarse(
                tidx,
                s_histogram,
                s_warp_sums,
                num_warps,
                s_threshold_bin_id,
                s_num_input,
                s_counter,
                s_last_remain,
                topk_remaining,
                g_num_input,
                s_cta_mbarrier,
                sync_phase,
                s_num_input_idx=0,
            )

            threshold_bin = s_threshold_bin_id[0]
            if threshold_bin > 0:
                topk_remaining -= s_histogram[threshold_bin - 1]

            # 1.4 Collect indices
            if topk_remaining == 0:
                # Collect indices where bin > threshold
                for tile_idx in range(self.num_sub_tiles):
                    tXpX_tile = self.predicate_tile(
                        tXcX_tile[None, None, None, tile_idx],
                        cutlass.Int32(aligned_size),
                    )
                    cute.copy(
                        copy_atom,
                        tXgX[None, None, None, tile_idx],
                        tXrX,
                        pred=tXpX_tile[None, None, None],
                    )
                    self._fill_oob(
                        tXrX,
                        tXpX_tile[None, None, None],
                        -tXrX.element_type.inf,
                    )
                    for i in cutlass.range(cute.size(tXrX), unroll_full=True):
                        cur_tXcX = tXcX[None, None, None, tile_idx]
                        relative_idx = cutlass.Int32(cur_tXcX[i // vec_size][1] + i % vec_size)
                        if relative_idx < aligned_size:
                            bin_val = self.to_coarse_key(tXrX[i])
                            if bin_val < threshold_bin:
                                pos = atomicAdd(s_counter.iterator, val_one)
                                idx = self.index_type(relative_idx + vec_start)
                                s_indices[pos] = idx

                # for initial scalar load part.
                for j in range(tidx, prologue_elems, self.num_threads_per_cta):
                    col_idx = cutlass.Int32(row_start + j)
                    raw = score[col_idx]
                    bin_val = self.to_coarse_key(raw)
                    if bin_val < threshold_bin:
                        pos = atomicAdd(s_counter.iterator, val_one)
                        idx = self.index_type(col_idx)
                        s_indices[pos] = idx

                # for left part (left_size)
                for j in range(tidx, left_size, self.num_threads_per_cta):
                    col_idx = cutlass.Int32(left_start + j)
                    raw = score[col_idx]
                    bin_val = self.to_coarse_key(raw)
                    if bin_val < threshold_bin:
                        pos = atomicAdd(s_counter.iterator, val_one)
                        idx = self.index_type(col_idx)
                        s_indices[pos] = idx

                self.cta_sync(s_cta_mbarrier, sync_phase)

            else:
                # Reset histogram for refinement
                self.cta_sync(s_cta_mbarrier, sync_phase)
                if tidx < self.radix + 1:
                    s_histogram[tidx] = 0
                self.cta_sync(s_cta_mbarrier, sync_phase)

                # Filter and build refinement histogram
                for tile_idx in range(self.num_sub_tiles):
                    tXpX_tile = self.predicate_tile(
                        tXcX_tile[None, None, None, tile_idx],
                        cutlass.Int32(aligned_size),
                    )
                    cute.copy(
                        copy_atom,
                        tXgX[None, None, None, tile_idx],
                        tXrX,
                        pred=tXpX_tile[None, None, None],
                    )
                    self._fill_oob(
                        tXrX,
                        tXpX_tile[None, None, None],
                        -tXrX.element_type.inf,
                    )

                    for i in cutlass.range(cute.size(tXrX), unroll_full=True):
                        cur_tXcX = tXcX[None, None, None, tile_idx]
                        relative_idx = cutlass.Int32(cur_tXcX[i // vec_size][1] + i % vec_size)
                        if relative_idx < aligned_size:
                            raw_input = tXrX[i]
                            bin_val = self.to_coarse_key(raw_input)
                            idx = self.index_type(relative_idx + vec_start)
                            if bin_val < threshold_bin:
                                pos = atomicAdd(s_counter.iterator, val_one)
                                s_indices[pos] = idx
                            elif bin_val == threshold_bin:
                                # pos = atomicAdd(s_num_input[0], 1)
                                pos = atomicAdd(s_num_input.iterator, val_one)
                                if cutlass.const_expr(self.enable_gmem_store):
                                    if pos < self.indexer_topk_smem_input_size:
                                        s_input_idx[0, pos] = idx
                                    else:
                                        buffer_pos = atomicAdd(
                                            g_num_input.iterator,
                                            val_one,
                                        )
                                        buffer[0, buffer_pos] = cutlass.Int32(cutlass.Uint32(idx))
                                    ordered = self.to_ordered(raw_input)
                                    sub_bin = (ordered >> self.first_refine_shift) & 0xFF
                                    # atomicAdd(s_histogram[sub_bin], 1)
                                    atomicAdd(
                                        s_histogram.iterator + cutlass.Int32(sub_bin),
                                        val_one,
                                    )
                                else:
                                    if pos < self.indexer_topk_smem_input_size:
                                        s_input_idx[0, pos] = idx
                                    ordered = self.to_ordered(raw_input)
                                    sub_bin = (ordered >> self.first_refine_shift) & 0xFF
                                    # atomicAdd(s_histogram[sub_bin], 1)
                                    atomicAdd(
                                        s_histogram.iterator + cutlass.Int32(sub_bin),
                                        val_one,
                                    )

                # for initial scalar load part.
                for j in range(tidx, prologue_elems, self.num_threads_per_cta):
                    col_idx = cutlass.Int32(row_start + j)
                    raw = score[col_idx]
                    bin_val = self.to_coarse_key(raw)
                    if bin_val < threshold_bin:
                        pos = atomicAdd(s_counter.iterator, val_one)
                        idx = self.index_type(col_idx)
                        s_indices[pos] = idx
                    elif bin_val == threshold_bin:
                        pos = atomicAdd(
                            s_num_input.iterator,
                            val_one,
                        )
                        # TODO: add gmem buffer here.
                        if cutlass.const_expr(self.enable_gmem_store):
                            if pos < self.indexer_topk_smem_input_size:
                                s_input_idx[0, pos] = self.index_type(col_idx)
                            else:
                                buffer_pos = atomicAdd(
                                    g_num_input.iterator,
                                    val_one,
                                )
                                buffer[0, buffer_pos] = cutlass.Int32(col_idx)
                            ordered = self.to_ordered(raw)
                            sub_bin = (ordered >> self.first_refine_shift) & 0xFF
                            atomicAdd(
                                s_histogram.iterator + cutlass.Int32(sub_bin),
                                val_one,
                            )
                        else:
                            # TODO: how to handle the type of sub_bin and ordered?
                            if cutlass.const_expr(self.dtype == cutlass.Float32):
                                ordered = cutlass.Uint32(0)
                                sub_bin = cutlass.Uint32(0)
                            else:
                                ordered = cutlass.Uint16(0)
                                sub_bin = cutlass.Int32(0)
                            if pos < self.indexer_topk_smem_input_size:
                                s_input_idx[0, pos] = self.index_type(col_idx)
                                ordered = self.to_ordered(raw)
                                sub_bin = (ordered >> self.first_refine_shift) & 0xFF
                                atomicAdd(
                                    s_histogram.iterator + cutlass.Int32(sub_bin),
                                    val_one,
                                )

                # for left part
                for j in range(tidx, left_size, self.num_threads_per_cta):
                    col_idx = cutlass.Int32(left_start + j)
                    raw = score[col_idx]
                    bin_val = self.to_coarse_key(raw)
                    if bin_val < threshold_bin:
                        pos = atomicAdd(s_counter.iterator, val_one)
                        idx = self.index_type(col_idx)
                        s_indices[pos] = idx
                    elif bin_val == threshold_bin:
                        pos = atomicAdd(
                            s_num_input.iterator,
                            val_one,
                        )
                        # TODO: add gmem buffer here.
                        if cutlass.const_expr(self.enable_gmem_store):
                            if pos < self.indexer_topk_smem_input_size:
                                s_input_idx[0, pos] = self.index_type(col_idx)
                            else:
                                buffer_pos = atomicAdd(
                                    g_num_input.iterator,
                                    val_one,
                                )
                                buffer[0, buffer_pos] = cutlass.Int32(col_idx)
                            ordered = self.to_ordered(raw)
                            sub_bin = (ordered >> self.first_refine_shift) & 0xFF
                            atomicAdd(
                                s_histogram.iterator + cutlass.Int32(sub_bin),
                                val_one,
                            )
                        else:
                            # TODO: how to handle the type of sub_bin and ordered?
                            if cutlass.const_expr(self.dtype == cutlass.Float32):
                                ordered = cutlass.Uint32(0)
                                sub_bin = cutlass.Uint32(0)
                            else:
                                ordered = cutlass.Uint16(0)
                                sub_bin = cutlass.Int32(0)
                            if pos < self.indexer_topk_smem_input_size:
                                s_input_idx[0, pos] = self.index_type(col_idx)
                                ordered = self.to_ordered(raw)
                                sub_bin = (ordered >> self.first_refine_shift) & 0xFF
                                atomicAdd(
                                    s_histogram.iterator + cutlass.Int32(sub_bin),
                                    val_one,
                                )
                fence_acq_rel_cta()
                self.cta_sync(s_cta_mbarrier, sync_phase)

                # Phase 2: Refinement rounds
                run_next_round = True
                for round in range(self.num_refine_rounds):
                    if run_next_round:
                        r_idx = round % 2

                        self.prefix_sum_and_find_threshold_fine_grained(
                            tidx,
                            s_histogram,
                            s_warp_sums,
                            num_warps,
                            s_threshold_bin_id,
                            s_num_input,
                            s_counter,
                            s_last_remain,
                            topk_remaining,
                            g_num_input,
                            s_cta_mbarrier,
                            sync_phase,
                            s_num_input_idx=r_idx ^ 1,
                        )
                        num_input = min(s_num_input[r_idx], self.indexer_topk_smem_input_size)
                        if cutlass.const_expr(self.enable_gmem_store):
                            cur_g_num_input = g_num_input[r_idx]

                        threshold = s_threshold_bin_id[0]
                        if threshold > 0:
                            topk_remaining -= s_histogram[threshold - 1]
                        offset = self.first_refine_shift - round * 8
                        is_last_round = round == self.num_refine_rounds - 1

                        if topk_remaining == 0:
                            for i in range(tidx, num_input, self.num_threads_per_cta):
                                idx = s_input_idx[r_idx, i]
                                idx = cutlass.Int32(cutlass.Uint32(idx))
                                bin_val = (self.to_ordered(score[idx]) >> offset) & 0xFF
                                if bin_val < threshold:
                                    pos = atomicAdd(s_counter.iterator, val_one)
                                    s_indices[pos] = self.index_type(idx)
                            if cutlass.const_expr(self.enable_gmem_store):
                                for i in range(
                                    tidx,
                                    cur_g_num_input,
                                    self.num_threads_per_cta,
                                ):
                                    idx = buffer[r_idx, i]
                                    bin_val = (self.to_ordered(score[idx]) >> offset) & 0xFF
                                    if bin_val < threshold:
                                        pos = atomicAdd(s_counter.iterator, val_one)
                                        s_indices[pos] = self.index_type(idx)
                            self.cta_sync(s_cta_mbarrier, sync_phase)
                            # break
                            run_next_round = False
                        else:
                            # Reset histogram
                            self.cta_sync(s_cta_mbarrier, sync_phase)
                            if tidx < self.radix + 1:
                                s_histogram[tidx] = 0
                            self.cta_sync(s_cta_mbarrier, sync_phase)

                            for i in range(tidx, num_input, self.num_threads_per_cta):
                                idx = s_input_idx[r_idx, i]
                                idx_int32 = cutlass.Int32(cutlass.Uint32(idx))
                                raw_input = score[idx_int32]
                                idx = self.index_type(idx_int32)
                                bin_val = (self.to_ordered(raw_input) >> offset) & 0xFF
                                if bin_val < threshold:
                                    pos = atomicAdd(s_counter.iterator, val_one)
                                    s_indices[pos] = idx
                                elif bin_val == threshold:
                                    if is_last_round:
                                        cur_pos = atomicAdd(
                                            s_last_remain.iterator,
                                            val_one_negative,
                                        )
                                        if cur_pos > 0:
                                            s_indices[self.top_k - cur_pos] = idx
                                    else:
                                        # pos = atomicAdd(s_num_input[r_idx ^ 1], 1)
                                        cur_pos = atomicAdd(
                                            s_num_input.iterator + (r_idx ^ 1),
                                            val_one,
                                        )
                                        # TODO: remove this if logic for gmem store?
                                        # num_input < filter_topk_smem_input_size
                                        if cutlass.const_expr(self.enable_gmem_store):
                                            if cur_pos < self.indexer_topk_smem_input_size:
                                                s_input_idx[r_idx ^ 1, cur_pos] = idx
                                            else:
                                                buffer_pos = atomicAdd(
                                                    g_num_input.iterator + (r_idx ^ 1),
                                                    val_one,
                                                )
                                                buffer[r_idx ^ 1, buffer_pos] = idx_int32
                                            bin32 = self.to_ordered(raw_input)
                                            sub_bin = (bin32 >> (offset - 8)) & 0xFF
                                            # atomicAdd(s_histogram[sub_bin], 1)
                                            atomicAdd(
                                                s_histogram.iterator + cutlass.Int32(sub_bin),
                                                val_one,
                                            )
                                        else:
                                            # TODO: how to handle the type of sub_bin and bin32?
                                            if cutlass.const_expr(self.dtype == cutlass.Float32):
                                                bin32 = cutlass.Uint32(0)
                                                sub_bin = cutlass.Uint32(0)
                                            else:
                                                bin32 = cutlass.Uint16(0)
                                                sub_bin = cutlass.Int32(0)
                                            if cur_pos < self.indexer_topk_smem_input_size:
                                                s_input_idx[r_idx ^ 1, cur_pos] = idx
                                                bin32 = self.to_ordered(raw_input)
                                                sub_bin = (bin32 >> (offset - 8)) & 0xFF
                                                # atomicAdd(s_histogram[sub_bin], 1)
                                                atomicAdd(
                                                    s_histogram.iterator + cutlass.Int32(sub_bin),
                                                    val_one,
                                                )

                            self.cta_sync(s_cta_mbarrier, sync_phase)
                            if cutlass.const_expr(self.enable_gmem_store):
                                for i in range(
                                    tidx,
                                    cur_g_num_input,
                                    self.num_threads_per_cta,
                                ):
                                    # int32
                                    idx = buffer[r_idx, i]
                                    raw_input = score[idx]
                                    bin_val = (self.to_ordered(raw_input) >> offset) & 0xFF
                                    if bin_val < threshold:
                                        pos = atomicAdd(
                                            s_counter.iterator,
                                            val_one,
                                        )
                                        s_indices[pos] = self.index_type(idx)
                                    elif bin_val == threshold:
                                        if is_last_round:
                                            cur_pos = atomicAdd(
                                                s_last_remain.iterator,
                                                val_one_negative,
                                            )
                                            if cur_pos > 0:
                                                s_indices[self.top_k - cur_pos] = self.index_type(idx)
                                        else:
                                            # pos = atomicAdd(s_num_input[r_idx ^ 1], 1)
                                            cur_pos = atomicAdd(
                                                s_num_input.iterator + (r_idx ^ 1),
                                                val_one,
                                            )
                                            if cutlass.const_expr(self.enable_gmem_store):
                                                if cur_pos < self.indexer_topk_smem_input_size:
                                                    s_input_idx[r_idx ^ 1, cur_pos] = self.index_type(idx)
                                                else:
                                                    buffer_pos = atomicAdd(
                                                        g_num_input.iterator + (r_idx ^ 1),
                                                        val_one,
                                                    )
                                                    buffer[r_idx ^ 1, buffer_pos] = idx
                                                bin32 = self.to_ordered(raw_input)
                                                sub_bin = (bin32 >> (offset - 8)) & 0xFF
                                                # atomicAdd(s_histogram[sub_bin], 1)
                                                atomicAdd(
                                                    s_histogram.iterator + cutlass.Int32(sub_bin),
                                                    val_one,
                                                )
                                            else:
                                                if cur_pos < self.indexer_topk_smem_input_size:
                                                    s_input_idx[r_idx ^ 1, cur_pos] = idx
                                                    bin32 = self.to_ordered(raw_input)
                                                    sub_bin = (bin32 >> (offset - 8)) & 0xFF
                                                    # atomicAdd(s_histogram[sub_bin], 1)
                                                    atomicAdd(
                                                        s_histogram.iterator + cutlass.Int32(sub_bin),
                                                        val_one,
                                                    )
                            fence_acq_rel_cta()
                            self.cta_sync(s_cta_mbarrier, sync_phase)
                            if cutlass.const_expr(self.deterministic or self.tie_break != 0):
                                if is_last_round:
                                    # Only an overfull exact-score boundary reaches this
                                    # branch. Reuse the now-dead histogram for scan scratch.
                                    self.collect_boundary_ties(
                                        score,
                                        row_start,
                                        length,
                                        topk_remaining,
                                        s_indices,
                                        s_histogram,
                                        s_cta_mbarrier,
                                        sync_phase,
                                    )

            if cutlass.const_expr(self.deterministic):
                self.sort_selected_indices(
                    row_start,
                    length,
                    s_indices,
                    s_histogram,
                    s_cta_mbarrier,
                    sync_phase,
                    s_index_bits,
                )

            # Phase 3: Output phase
            self._store_topk_outputs(tidx, score, indices, dst, dst_values, s_indices)

    def _slice_row_64bit(self, buffer, row_id):
        row_offset_elems = row_id * cute.size(buffer.stride[0])
        elem_bytes = buffer.element_type.width // 8
        row_offset_bytes = row_offset_elems * elem_bytes
        row_ptr = cute.make_ptr(
            buffer.element_type,
            buffer.iterator.toint() + row_offset_bytes,
            buffer.memspace,
            assumed_align=elem_bytes,
        )
        return cute.make_tensor(
            row_ptr,
            cute.make_layout(
                (buffer.shape[1], buffer.shape[2]),
                stride=(buffer.stride[1], buffer.stride[2]),
            ),
        )

    def _get_tiled_copy(self):
        threads_per_row = self.num_threads_per_cta
        tiler_mn = (
            1,
            self.vec_size * threads_per_row,
        )

        copy_atom = cute.make_copy_atom(
            cute.nvgpu.CopyUniversalOp(),
            self.dtype,
            num_bits_per_copy=self.num_copy_bits,
        )

        thr_layout = cute.make_ordered_layout(
            (1, threads_per_row),
            order=(1, 0),
        )
        val_layout = cute.make_layout((1, self.vec_size))
        tiled_copy = cute.make_tiled_copy_tv(copy_atom, thr_layout, val_layout)

        return (
            copy_atom,
            tiled_copy,
            tiler_mn,
        )

    @cute.jit
    def predicate_tile(self, tAcA: cute.Tensor, limit: cutlass.Int32) -> cute.Tensor:
        tApA = cute.make_rmem_tensor(
            cute.make_layout(
                (
                    cute.size(tAcA, mode=[0, 1]),
                    cute.size(tAcA, mode=[1]),
                    cute.size(tAcA, mode=[2]),
                ),
                stride=(cute.size(tAcA, mode=[2]), 0, 1),
            ),
            cutlass.Boolean,
        )
        for rest_v in range(tApA.shape[0]):
            for rest_k in range(tApA.shape[2]):
                tApA[rest_v, 0, rest_k] = cute.elem_less(tAcA[(0, rest_v), 0, rest_k][1], limit)
        return tApA

    @cute.jit
    def _fill_oob(self, tXrX: cute.Tensor, tXpX: cute.Tensor, fill_value: cute.Numeric) -> None:
        """Fill out-of-bounds values in register tensor.

        Args:
            tXrX: Register tensor to fill
            tXpX: Predicate tensor indicating valid elements
            fill_value: Value to fill OOB locations with
        """
        tXrX_fill = cute.make_fragment_like(tXrX[(None, 0), None, 0])
        tXrX_fill.fill(fill_value)
        for rest_v in range(tXrX.shape[0][1]):
            for rest_k in range(tXrX.shape[2]):
                if cutlass.const_expr(tXpX is not None):
                    if not tXpX[0, rest_v, rest_k]:
                        cute.autovec_copy(tXrX_fill, tXrX[(None, rest_v), None, rest_k])


def create_random_logits(
    row_starts: torch.Tensor,
    row_ends: torch.Tensor,
    dtype: torch.dtype,
    seed: int,
    pad_to_vec_size: bool = False,
    vec_size: int = 8,
) -> torch.Tensor:
    """Create random logits tensor for testing.

    Args:
        row_starts: Tensor of shape (num_rows,) indicating the start position of each row
        row_ends: Tensor of shape (num_rows,) indicating the end position (exclusive) of each row
        dtype: Data type for the logits tensor
        seed: Random seed for reproducibility

    Returns:
        Tensor of shape (num_rows, max_row_length) with random values and -inf padding
    """
    import torch  # lazy: the JAX path imports this module without torch installed

    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    num_rows = row_starts.shape[0]
    max_len = int(row_ends.max().item())
    if pad_to_vec_size:
        max_len = (max_len + vec_size - 1) // vec_size * vec_size

    # Generate random logits
    logits = torch.randn(num_rows, max_len, dtype=dtype, device="cuda")

    # Vectorized masking: set positions outside [row_start, row_end) to -inf
    col_indices = torch.arange(max_len, device="cuda").unsqueeze(0)  # (1, max_len)
    mask_lo = col_indices < row_starts.unsqueeze(1)  # positions before row_start
    mask_hi = col_indices >= row_ends.unsqueeze(1)  # positions at or after row_end
    mask = mask_lo | mask_hi  # positions outside valid range
    logits[mask] = float("-inf")

    return logits


def run_reference_top_k(logits, row_starts, row_ends, index_topk):
    # Run reference implementation
    torch_indices = logits.topk(min(index_topk, max(row_ends)), dim=-1)[1]
    mask_lo = torch_indices >= 0
    mask_hi = (torch_indices - (row_ends - row_starts)[:, None]) < 0
    mask = mask_lo & mask_hi
    torch_indices = torch_indices.masked_fill(~mask, -1)

    return torch_indices


def compare_top_k_results(
    logits: torch.Tensor,
    cuda_indices: torch.Tensor,
    torch_indices: torch.Tensor,
    row_starts: torch.Tensor,
    row_ends: torch.Tensor,
    top_k: int,
    tolerance: float = 1e-5,
) -> bool:
    """
    Compare results from CUDA top_k_per_row with torch.topk.
    Handles different shapes and -1 placeholders in cuda_indices.

    Args:
        logits: Input logits tensor [num_rows, vocab_size]
        cuda_indices: CUDA implementation output [num_rows, cuda_k], may contain -1
        torch_indices: PyTorch reference output [num_rows, torch_k], may contain -1
        row_starts: Start positions for each row [num_rows]
        row_ends: End positions for each row [num_rows]
        top_k: Target top-k value
        tolerance: Tolerance for floating point comparison

    Returns:
        True if results match within tolerance, False otherwise
    """
    import torch  # lazy: the JAX path imports this module without torch installed

    num_rows = cuda_indices.shape[0]

    # Calculate valid lengths for each row (vectorized)
    row_lengths = row_ends - row_starts

    # For each row, compare only the valid indices (non -1)
    for row_idx in range(num_rows):
        row_len = row_lengths[row_idx].item()
        expected_valid = min(row_len, top_k)

        # Get valid indices from both implementations (filter out -1)
        cuda_row = cuda_indices[row_idx]
        torch_row = torch_indices[row_idx]

        # Filter out -1 (invalid) indices
        cuda_valid_mask = cuda_row != -1
        torch_valid_mask = torch_row != -1

        cuda_valid = cuda_row[cuda_valid_mask]
        torch_valid = torch_row[torch_valid_mask]

        # Check if the number of valid indices matches
        if cuda_valid.shape[0] != torch_valid.shape[0]:
            print(f"Row {row_idx}: Different number of valid indices - " f"CUDA: {cuda_valid.shape[0]}, PyTorch: {torch_valid.shape[0]}")
            return False

        if cuda_valid.shape[0] != expected_valid:
            print(f"Row {row_idx}: Expected {expected_valid} valid indices, got {cuda_valid.shape[0]}")
            return False

        # If no valid indices, continue
        if cuda_valid.shape[0] == 0:
            continue

        # Gather the corresponding logit values
        row_start = row_starts[row_idx].item()
        logits_row = logits[row_idx]

        # Adjust indices to absolute positions (add row_start offset)
        cuda_abs_indices = cuda_valid + row_start
        torch_abs_indices = torch_valid + row_start

        # Get logit values for the selected indices
        cuda_values = logits_row[cuda_abs_indices]
        torch_values = logits_row[torch_abs_indices]

        # Sort both value arrays in descending order
        cuda_values_sorted, _ = torch.sort(cuda_values, descending=True)
        torch_values_sorted, _ = torch.sort(torch_values, descending=True)

        # Compare sorted values
        if not torch.allclose(cuda_values_sorted, torch_values_sorted, rtol=tolerance, atol=tolerance):
            # Additional debug: check if sets are identical
            cuda_set = set(cuda_valid.cpu().tolist())
            torch_set = set(torch_valid.cpu().tolist())
            print(f"row_idx: {row_idx}, row_len: {row_len}, expected_valid: {expected_valid}")
            print(f"cuda_values_sorted: {cuda_values_sorted}")
            print(f"torch_values_sorted: {torch_values_sorted}")
            if cuda_set != torch_set:
                print("  Different indices selected:")
                print(f"    Only in CUDA: {cuda_set - torch_set}")
                print(f"    Only in Torch: {torch_set - cuda_set}")

            return False

    return True
