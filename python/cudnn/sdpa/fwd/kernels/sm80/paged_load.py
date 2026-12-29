# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""SM80 vector copies with independent K/V page-table addressing."""

import hashlib
import math
from pathlib import Path

import cutlass
import cutlass.cute as cute
from cutlass.experimental import primitives as nvvm

from cutlass.base_dsl.typing import Pointer
from cudnn.frost.tile_dsl.swizzle import swizzle_xor_128b
from cudnn.frost.tile_dsl.tma import load_tile_2d

FROST_SOURCE_DIGEST = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16]


@cute.jit
def load_kv_tile(
    smem_dst,
    gmem_src,
    rows: cutlass.Constexpr[int],
    elems_per_row: cutlass.Constexpr[int],
    gmem_row_stride_elems,
    tidx,
    *,
    num_threads: cutlass.Constexpr[int],
    elems_per_copy: cutlass.Constexpr[int],
    elem_bytes: cutlass.Constexpr[int],
    cache: nvvm.LoadCacheModifier = nvvm.LoadCacheModifier.CG,
    swizzle: cutlass.Constexpr[bool] = False,
    cp_size_bytes=None,
    valid_rows=None,
    valid_cols=None,
    row_base=None,
    page_table=None,
    page_size: cutlass.Constexpr[int] = 0,
    pool_base=None,
    page_stride=None,
    batch=None,
    first_row=None,
    row_tile: cutlass.Constexpr[int] = 0,
):
    # Some small KV tiles have fewer complete copy waves than the full CTA
    # can share (for example D192/N16 with eight warps). Use a whole subset
    # of threads so both dense and paged loaders retain complete vector waves.
    # Existing geometries keep all threads and fold this branch away.
    bytes_per_copy = elems_per_copy * elem_bytes
    chunks_per_row = elems_per_row // elems_per_copy
    copy_threads = math.gcd(rows * chunks_per_row, num_threads)
    if cutlass.const_expr(page_table is not None and (bytes_per_copy != 16 or rows * chunks_per_row % copy_threads)):
        raise ValueError("SM80 paged loads require complete 16-byte copy waves")
    copy_active = True if cutlass.const_expr(copy_threads == num_threads) else tidx < copy_threads
    if copy_active:
        if cutlass.const_expr(page_table is None):
            load_tile_2d(
                smem_dst,
                gmem_src,
                rows,
                elems_per_row,
                gmem_row_stride_elems,
                tidx,
                num_threads=copy_threads,
                elems_per_copy=elems_per_copy,
                elem_bytes=elem_bytes,
                cache=cache,
                swizzle=swizzle,
                cp_size_bytes=cp_size_bytes,
                valid_rows=valid_rows,
                valid_cols=valid_cols,
                row_base=row_base,
            )
        else:
            table = Pointer(cutlass.make_array_view(page_table).data_ptr(), dtype=page_table.element_type)
            # Rows before first_row (the request's first visible page, see swa_first_page) zero-fill like dead rows.
            row_lo = cutlass.Int32(0) if cutlass.const_expr(first_row is None) else first_row
            # row_tile > 0 promises row_base is a multiple of it. When pages and that tile divide one another and this thread's rows
            # sit a whole number of pages apart, every copy's page is the tile's first page plus a compile-time step and its row within
            # the page is fixed per thread, so no copy divides its absolute row.
            row_step = copy_threads // chunks_per_row if copy_threads % chunks_per_row == 0 else 0
            whole_pages = row_tile > 0 and row_step > 0 and page_size > 0
            pages_hold_tiles = whole_pages and page_size >= row_tile and page_size % row_tile == 0
            tiles_hold_pages = whole_pages and page_size < row_tile and row_tile % page_size == 0 and row_step % page_size == 0
            table_row = cutlass.Int64(batch) * cutlass.Int64(page_table.stride[0])
            if cutlass.const_expr(pages_hold_tiles or tiles_hold_pages):
                row0 = tidx // chunks_per_row
                tile_page = row_base // cutlass.Int32(page_size)
                if cutlass.const_expr(pages_hold_tiles):
                    page0 = tile_page
                    in_page0 = row_base - tile_page * cutlass.Int32(page_size) + row0
                else:
                    page0 = tile_page + row0 // cutlass.Int32(page_size)
                    in_page0 = row0 % cutlass.Int32(page_size)
            for i in cutlass.range_constexpr(rows * chunks_per_row // copy_threads):
                chunk = i * copy_threads + tidx
                row = chunk // chunks_per_row
                col = (chunk % chunks_per_row) * elems_per_copy
                logical_row = row_base + row
                live = cutlass.Int32((logical_row >= row_lo) & (logical_row < valid_rows))
                if cutlass.const_expr(valid_cols is not None):
                    live = live * cutlass.Int32(col + elems_per_copy <= valid_cols)
                if cutlass.const_expr(cp_size_bytes is not None):
                    live = live * cutlass.Int32(cp_size_bytes != 0)
                # An inactive prefetch or empty sequence must not read its page
                # table, even though cp.async itself would zero-fill the copy.
                offset = cutlass.Int64(0)
                if live != 0:
                    if cutlass.const_expr(pages_hold_tiles):
                        page_idx, in_page = page0, in_page0 + cutlass.Int32(i * row_step)
                    elif cutlass.const_expr(tiles_hold_pages):
                        page_idx, in_page = page0 + cutlass.Int32(i * (row_step // page_size)), in_page0
                    else:
                        page_idx, in_page = logical_row // page_size, logical_row % page_size
                    page = cutlass.Int64(table[table_row + cutlass.Int64(page_idx) * cutlass.Int64(page_table.stride[1])])
                    offset = page * cutlass.Int64(page_stride)
                    offset += cutlass.Int64(in_page) * cutlass.Int64(gmem_row_stride_elems)
                    offset += cutlass.Int64(col)
                smem_col = swizzle_xor_128b(row, col, elem_bytes=elem_bytes) if cutlass.const_expr(swizzle) else col
                dst = smem_dst.subview(row * elems_per_row + smem_col)
                nvvm.cp_async_shared_global(dst, pool_base + offset, bytes_per_copy, cache, cp_size=live * bytes_per_copy)
