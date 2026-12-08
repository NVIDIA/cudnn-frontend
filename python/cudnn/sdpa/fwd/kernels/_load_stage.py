# Copyright (c) 2026 by FlashInfer team.
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Load-side producer stages that fill a body's K / V staging ring beside (or instead of) its TMA warp.

A **ring** (:class:`Ring`) is the body's staging buffer: ``stages`` slots of ``slot_bytes``, ``tile_n`` keys per slot, one
``row_bytes`` row per key and 64-element subtile under a ``swizzle_bytes`` TMA swizzle, and its full / empty mbarrier arrays.
A stage writes **exactly the layout a TMA box writes** into that ring, so the consumer's descriptors never change.

A **stage** is a warp group with a **source** (:class:`PagedSource`: global rows through a page table) that walks the TMA
warp's ring order, so slot index and phase are the TMA warp's. Per step it waits the slot's empty barrier, writes keys
``[key_lo, tile_n)`` (zero past the request's pages and past the head dim, as the box zero-fills), and arrives on the slot's
full barrier once per thread: ``32 * warps`` arrivals belong in that barrier's init count.

The proxy fence belongs to the stage. A ``cp.async ... mbarrier.arrive.noinc`` writer cannot fence copies still in flight,
so it sets ``consumer_fence`` and the consumer fences the async proxy after the full barrier (the gather stage). An
``st.shared`` writer fences before its arrive and leaves ``consumer_fence`` unset.

Gather stage, borrowed from FlashInfer (``flashinfer/attention/batch_invariant/swaps/gather.py`` @
``25878c037bdd862e38df60c368873019fe55fd6a``, flashinfer-ai/flashinfer#9796): gather warps copying K / V rows through the
page table with 16 B ``cp.async``, ``cp.async.mbarrier.arrive.noinc`` arrivals on the slot's full barrier, and page ids
loaded ahead of the copies. Unlike FI's 96-of-128 split with the TMA warp, the gather copies every K and V key: a 128-key
tile of 1-, 2- or 4-key pages is 32 to 128 boxes per operand, and on the swap-AB body any K box measured slower than none.
"""

from dataclasses import dataclass
from typing import Any

import cutlass
import cutlass.cute as cute
from cutlass.cute.arch.nvvm_wrappers import inline_ptx

from cudnn.frost.tile_dsl.barrier import PipelineState, advance

GRAN_BYTES = 16
SUBTILE_ELEMS = 64


@dataclass(frozen=True)
class Ring:
    """A body's K / V staging ring: constexpr geometry plus its smem base (Int64) and full / empty barrier arrays."""

    stages: int
    slot_bytes: int
    tile_n: int
    tile_k: int
    bpe: int
    slots_addr: Any
    full: Any
    empty: Any
    row_bytes: int = 128
    swizzle_bytes: int = 128


@dataclass(frozen=True)
class PagedSource:
    """One operand's rows in a page pool ``(n_pages, page_size, H_kv, head_dim)`` through ``table[batch, page]``; ``n_pages``
    is the request's live page count (later pages read as zeros). Pages before ``first_page`` (wholly before a sliding
    window) also read as zeros: their keys get P = +0, and 0 * NaN from a stale page would still reach O."""

    pool: Any
    table: Any
    n_pages: Any
    kv_head: Any
    page_size: int
    head_dim: int
    first_page: Any = 0


def gather_key_stride(warps: int, tile_k: int, bpe: int, tile_n: int) -> int:
    """Keys between one gather thread's copies: the threads cover a key's granules, then the next keys. It must divide
    ``tile_n``; a stride that is not a multiple of 8 recomputes the swizzle term per copy."""
    granules = tile_k * bpe // GRAN_BYTES
    stride = 32 * warps // granules
    if not (stride > 0 and (32 * warps) % granules == 0 and tile_n % stride == 0):
        raise ValueError(f"gather stage: {warps} warps do not tile a {tile_n}-key slot of {tile_k}-element rows")
    return stride


# The gather stage's writes are cp.async (generic proxy, in flight at its arrive): the consumer fences after the full barrier.
GATHER_CONSUMER_FENCE = True


@cute.jit
def _copy16(dst, src, size):
    inline_ptx("cp.async.cg.shared.global [$0], [$1], 16, $2;", write_only_types=[], read_only_args=[dst, src, size])


@cute.jit
def _arrive_noinc(mbar):
    inline_ptx("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [$0];", write_only_types=[], read_only_args=[mbar])


@cute.jit
def _select_i32(cond, a, b):
    from cutlass._mlir.dialects import arith

    return cutlass.Int32(arith.select(cond.ir_value(), cutlass.Int32(a).ir_value(), cutlass.Int32(b).ir_value()))


@cute.jit
def _thread_terms(src: PagedSource, ring: Ring, ltid, key_stride: cutlass.Constexpr[int]):
    """Thread ``ltid``'s terms that hold for every tile: its first key's page slot within a tile, its destination offset in a
    slot, its source byte address less the page term, the page stride in bytes and its copy size. Its keys are
    ``key_stride`` apart, and ``key_stride`` and ``tile_n`` are multiples of ``page_size``, so its row within a page is fixed."""
    if cutlass.const_expr(key_stride % src.page_size != 0 or ring.tile_n % src.page_size != 0):
        raise ValueError(f"gather stage: page_size {src.page_size} must divide the key stride {key_stride} and the tile")
    elems = GRAN_BYTES // ring.bpe
    key_granules = ring.tile_k * ring.bpe // GRAN_BYTES
    col = ltid % cutlass.Int32(key_granules)
    key0 = ltid // cutlass.Int32(key_granules)
    sub = col // cutlass.Int32(8)
    gran = col % cutlass.Int32(8)
    # The swizzle term of key0; a key_stride that is a multiple of 8 keeps it on every key of this thread.
    dst_off = (
        sub * cutlass.Int32(ring.tile_n * SUBTILE_ELEMS) + key0 * cutlass.Int32(SUBTILE_ELEMS) + (gran ^ (key0 % cutlass.Int32(8))) * cutlass.Int32(elems)
    ) * cutlass.Int32(ring.bpe)
    d0 = col * cutlass.Int32(elems)
    col_ok = d0 < cutlass.Int32(src.head_dim)
    s_page, s_row, s_head = src.pool.stride[0], src.pool.stride[1], src.pool.stride[2]
    row = key0 % cutlass.Int32(src.page_size)
    src_rest = src.pool.iterator.toint() + (
        src.kv_head.to(cutlass.Int64) * s_head + row.to(cutlass.Int64) * s_row + _select_i32(col_ok, d0, cutlass.Int32(0)).to(cutlass.Int64)
    ) * cutlass.Int64(ring.bpe)
    page_bytes = cutlass.Int64(s_page) * cutlass.Int64(ring.bpe)
    size = _select_i32(col_ok, cutlass.Int32(GRAN_BYTES), cutlass.Int32(0))
    sub_off = sub * cutlass.Int32(ring.tile_n * SUBTILE_ELEMS)
    return key0 // cutlass.Int32(src.page_size), dst_off, src_rest, page_bytes, size, key0, sub_off, gran


@cute.jit
def _page_ids(src: PagedSource, ring: Ring, batch_idx, tile, slot0, key_lo: cutlass.Constexpr[int], key_stride: cutlass.Constexpr[int]):
    """The thread's page ids for keys ``[key_lo, tile_n)`` of ``tile`` (-1 before ``first_page`` or past the request's pages), all loaded before any
    copy: the copies are side-effecting asm, so a table load between two of them would wait a full round trip."""
    bt = cutlass.make_array_view(src.table)
    first = tile * cutlass.Int32(ring.tile_n // src.page_size) + slot0
    pages = []
    for i in cutlass.range_constexpr(key_lo // key_stride, ring.tile_n // key_stride):
        slot = first + cutlass.Int32(i * (key_stride // src.page_size))
        live = (slot >= cutlass.Int32(src.first_page)) & (slot < src.n_pages)
        pages.append(_select_i32(live, cutlass.Int32(bt[batch_idx, _select_i32(live, slot, cutlass.Int32(0))]), cutlass.Int32(-1)))
    return pages


@cute.jit
def _copy_slot(ring: Ring, terms, pages, slot_addr, mbar, key_lo: cutlass.Constexpr[int], key_stride: cutlass.Constexpr[int]):
    """The thread's copies of keys ``[key_lo, tile_n)`` into one slot, then its arrival. Destination: key ``k``, granule ``g``
    of subtile ``s`` at element ``s * tile_n * 64 + k * 64 + 8 * (g ^ k % 8)`` (SW128)."""
    _slot0, dst_off, src_rest, page_bytes, size, key0, sub_off, gran = terms
    dst0 = slot_addr + dst_off.to(cutlass.Int64)
    i0 = key_lo // key_stride
    for i in cutlass.range_constexpr(i0, ring.tile_n // key_stride):
        page = pages[i - i0]
        live = page >= cutlass.Int32(0)
        addr = src_rest + _select_i32(live, page, cutlass.Int32(0)).to(cutlass.Int64) * page_bytes
        if cutlass.const_expr(key_stride % 8 == 0):
            dst = dst0 + cutlass.Int64(i * key_stride * SUBTILE_ELEMS * ring.bpe)
        else:
            key = key0 + cutlass.Int32(i * key_stride)
            dst = slot_addr + (
                (sub_off + key * cutlass.Int32(SUBTILE_ELEMS) + (gran ^ (key % cutlass.Int32(8))) * cutlass.Int32(GRAN_BYTES // ring.bpe))
                * cutlass.Int32(ring.bpe)
            ).to(cutlass.Int64)
        _copy16(dst, addr, _select_i32(live, size, cutlass.Int32(0)))
    _arrive_noinc(mbar)


@cute.jit
def _gather_step(state, src: PagedSource, ring: Ring, terms, batch_idx, tile, key_lo: cutlass.Constexpr[int], key_stride: cutlass.Constexpr[int]):
    """Acquire the slot ``state`` names, gather its keys from ``key_lo``, and return the next slot's state. The page ids load
    before the empty wait, so their round trip overlaps it."""
    pages = _page_ids(src, ring, batch_idx, tile, terms[0], key_lo, key_stride)
    ring.empty[state.idx].wait(state.phase)
    _copy_slot(
        ring,
        terms,
        pages,
        ring.slots_addr + (state.idx * cutlass.Int32(ring.slot_bytes)).to(cutlass.Int64),
        ring.full[state.idx].smem_ptr,
        key_lo,
        key_stride,
    )
    return advance(state, ring.stages)


@cute.jit
def gather_tile(state, src: PagedSource, ring: Ring, batch_idx, tile, ltid, key_stride: cutlass.Constexpr[int]):
    """One whole tile into the slot ``state`` names, as gather thread ``ltid``; returns the next slot's state. For a body
    that walks its own ring order."""
    return _gather_step(state, src, ring, _thread_terms(src, ring, ltid, key_stride), batch_idx, tile, 0, key_stride)


@cute.jit
def gather_wait_all():
    """Wait for this thread's gather copies: a gather thread that leaves before the CTA's last full wait calls it."""
    inline_ptx("cp.async.wait_all;", write_only_types=[], read_only_args=[])


@cute.jit
def gather_k_ahead_of_v(
    k_src: PagedSource,
    v_src: PagedSource,
    ring: Ring,
    batch_idx,
    lo,
    n_tiles,
    ltid,
    warps: cutlass.Constexpr[int],
    k_box_keys: cutlass.Constexpr[int] = 0,
):
    """The gather stage over a ring whose order is ``K(lo), K(lo+1), V(lo), K(lo+2), V(lo+1), ...`` (the swap-AB body), as
    gather thread ``ltid``. ``k_box_keys`` keys of each K tile are left to the TMA warp's boxes."""
    key_stride = gather_key_stride(warps, ring.tile_k, ring.bpe, ring.tile_n)
    if cutlass.const_expr(ring.swizzle_bytes != 128 or ring.row_bytes != SUBTILE_ELEMS * ring.bpe):
        raise ValueError("gather stage: writes 64-element SW128 rows")
    if n_tiles > cutlass.Int32(0):
        k_terms = _thread_terms(k_src, ring, ltid, key_stride)
        v_terms = _thread_terms(v_src, ring, ltid, key_stride)
        st = PipelineState.start(phase=1)
        st = _gather_step(st, k_src, ring, k_terms, batch_idx, lo, k_box_keys, key_stride)
        for i in cutlass.range(0, n_tiles, 1, unroll=1):
            if i + cutlass.Int32(1) < n_tiles:
                st = _gather_step(st, k_src, ring, k_terms, batch_idx, lo + i + cutlass.Int32(1), k_box_keys, key_stride)
            st = _gather_step(st, v_src, ring, v_terms, batch_idx, lo + i, 0, key_stride)
