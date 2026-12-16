# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""MSA sparse attention forward for SM100/SM103, 16 query heads per KV head, head dim 128, 128-key blocks.

Contract (``cudnn.msa.ops``): ``q [Tq, Hq, 128]``, ``k``/``v [Tk, Hkv, 128]`` bf16 contiguous with ``Hq = 16 * Hkv``;
``block_ids [Hkv, Tq, 16]`` int32, dense per KV head (any head stride); ``out [Tq, Hq, 128]`` bf16 and ``lse [Tq, Hq]``
fp32 natural log, both contiguous. Row ``(token, head h)`` attends to the keys of the blocks in
``block_ids[h // 16, token]`` at positions ``<= pos``; a row without a visible key stores 0 and ``-inf``.

Kernels on one stream:

1. ``_plan``: one CTA per (128-token window, KV head); each of its 16 warps builds one 8-token group's schedule (the
   ascending union of the 128-key blocks its 8 tokens selected, with a per-block mask of the tokens that selected it)
   and copies it into a global panel. The CTA then routes the window (``route.py``): a block that few of a group's
   tokens selected and that enough of the window's groups share leaves those groups' unions (it is diverted), and the
   route area lists the diverted (token, block) pairs. Windows and groups are anchored at their segment's first token.
2. ``_attention``: one CTA per (8-token group, KV head) runs a warp-specialized pipeline over the group's remaining
   union (TMA loads, tcgen05 MMAs into TMEM, softmax and correction warps): an M = 128 tile of 8 tokens x 16 query
   heads streams K/V in 64-key halves; each row masks the blocks its token did not select and the keys past its
   position, so a masked block is an exact no-op for the row and its result depends only on its own blocks in
   ascending order. It writes every row.
3. ``divert`` (``gather.py``): one cooperative persistent kernel over the chunks of windows that diverted pairs: it lists
   a chunk's pairs, computes each as one row of a key-outer tile into a partial-result pool, and merges every row's
   partials into its result.

A row's result depends only on its own document: its group's union and its window's routing read only that
document's selections and positions, a partial does not depend on the tile that computes it, and the merge order is
fixed. The output is therefore deterministic and independent of the other documents in the pack; through the routing,
a row's bytes can depend on the other tokens of its own window.
"""

import hashlib
from functools import lru_cache
from pathlib import Path

from cuda.bindings import driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import BFloat16, Float32, Int32, Int64, Uint8, Uint32
from cutlass.experimental import cuda as cuda_exp
from cutlass.experimental import primitives as prims

from cudnn.frost.compiled_cache import compile_cached, template_key

from .attend import _CHUNK, _CHUNK_BOX, _packed_half_map, _q_map, _stage_half, _stage_q, attend8
from .common import (
    _BARRIERS,
    _BOX_ELEMS,
    _GROUP,
    _K_READY,
    _P_READY,
    _Q_READY,
    _SOFTMAX_WARPS,
    _THREADS,
    _TILE,
    _TMEM_COLS,
    _TOKENS,
    _V_READY,
    _WINDOW_GROUPS,
    _WINDOW_TOKENS,
    _locate,
    _wait,
)
from .gather import CHUNK_COUNTERS, GATHER_THREADS, PAIR_TOTAL, MAX_PAIRS, PAIR_WORDS, POOL_BYTES, STAT_WORDS, TABLE_WORDS, block_map, divert, q_token_map
from .route import _BLOCK_CAPACITY, _PACKED_WINDOWS, _TABLE, ROUTE_STRIDE, SHARED_WORDS, diverting_windows, init_routing, route_window
from .schedule import _COUNT_WORD, _MASK_BITS, _MEMBERS, _SLOTS, allocate_union_schedule, write_union_schedule

_SOURCES = ("common.py", "schedule.py", "route.py", "attend.py", "gather.py", "kernel.py")
FROST_SOURCE_DIGEST = hashlib.sha256(b"".join(Path(__file__).with_name(name).read_bytes() for name in _SOURCES)).hexdigest()[:16]
_LOG2_E = 1.4426950408889634


# A group's global panel: its schedule; panel 0 of a window also holds the window's (first token, segment end, key
# base, first position, root segment) from the next 16-byte boundary. Panels are 64-byte aligned.
_META = _COUNT_WORD + 4


_PANEL_STRIDE = -(-(_META + 5) // 16) * 16


@cute.jit
def _panel(scratch, window, slot, head, windows):
    row = ((Int64(head) * windows + window) * _WINDOW_GROUPS + slot) * _PANEL_STRIDE
    return cute.make_tensor(scratch + row, cute.make_layout(_PANEL_STRIDE))


@cute.jit
def _route(routes, window, head, windows):
    return cute.make_tensor(routes + (Int64(head) * windows + window) * ROUTE_STRIDE, cute.make_layout(ROUTE_STRIDE))


# A group's union schedule in the planner's shared memory, padded to 16 bytes.
_UNION_STRIDE = -(-(_COUNT_WORD + 1) // 4) * 4


@cute.kernel
def _plan(
    ids: cute.Pointer,
    cu_q: cute.Pointer,
    cu_k: cute.Pointer,
    frag: cute.Pointer,
    scratch: cute.Pointer,
    routes: cute.Pointer,
    counters: cute.Pointer,
    stride: Int64,
    windows: Int32,
    segments: Int32,
    chunk_windows: Int32,
    scale: Float32,
):
    window, head, _ = cute.arch.block_idx()
    tid, _, _ = cute.arch.thread_idx()
    slot = tid // 32
    lane = tid % 32
    smem = cutlass.AddressSpace.smem
    unions = cutlass.Array(Uint32, _WINDOW_GROUPS * _UNION_STRIDE, space=smem, alignment=16)
    keys = cutlass.Array(Int32, _TABLE, space=smem, alignment=16)
    shared = cutlass.Array(Int32, SHARED_WORDS, space=smem, alignment=16)
    blocks = cutlass.Array(Uint32, _BLOCK_CAPACITY, space=smem, alignment=16)
    init_routing(keys, shared, tid)
    first, end, key_base, first_position, root, start = _locate(window, cu_q, cu_k, frag, segments)
    if tid == 0:
        meta = _panel(scratch, window, 0, head, windows)
        meta[_META] = Uint32(first)
        meta[_META + 1] = Uint32(end)
        meta[_META + 2] = Uint32(key_base)
        meta[_META + 3] = Uint32(first_position)
        meta[_META + 4] = Uint32(root)
    token = first + slot * _TOKENS
    position = first_position + slot * _TOKENS
    schedule = unions.subview(slot * _UNION_STRIDE)
    if token < end:
        write_union_schedule(schedule, ids, token, end, position, head, stride, lane)
    elif lane == 0:
        schedule[_COUNT_WORD] = Uint32(0)
    prims.barrier_cta_sync(0)
    panel = _panel(scratch, window, slot, head, windows)
    route = _route(routes, window, head, windows)
    packed = (end - start + _WINDOW_TOKENS - 1) // _WINDOW_TOKENS >= _PACKED_WINDOWS
    route_window(schedule, panel, token < end, keys, shared, blocks, route, position, packed, scale, tid)
    # The window's diverted pairs count toward its chunk's total: a chunk without any skips its gather and combine.
    prims.barrier_cta_sync(0)
    if tid == 0:
        pairs = Int32(route[1])
        if pairs > 0:
            cute.arch.atomic_add(counters + CHUNK_COUNTERS * (window // chunk_windows) + PAIR_TOTAL, pairs)


_plan.set_name_prefix("cudnn", remove_cutlass_symbol=True)


@cute.kernel
def _attention(
    q_map: cutlass.GridConstant[cuda_exp.TensorMap],
    k_map: cutlass.GridConstant[cuda_exp.TensorMap],
    v_map: cutlass.GridConstant[cuda_exp.TensorMap],
    o_map: cutlass.GridConstant[cuda_exp.TensorMap],
    scratch: cute.Pointer,
    output: cute.Pointer,
    lse: cute.Pointer,
    windows: Int32,
    scale: Float32,
    q_heads: cutlass.Constexpr,
):
    cta, head, _ = cute.arch.block_idx()
    tid, _, _ = cute.arch.thread_idx()
    warp = cute.arch.warp_idx()
    # Last group first: later tokens see more blocks, so the longest CTAs start early and the grid's tail is short.
    window = windows - 1 - cta // _WINDOW_GROUPS
    slot = _WINDOW_GROUPS - 1 - cta % _WINDOW_GROUPS
    meta = _panel(scratch, window, 0, head, windows)
    token, end = Int32(meta[_META]) + slot * _TOKENS, Int32(meta[_META + 1])
    if token < end:
        key_base, position = Int32(meta[_META + 2]), Int32(meta[_META + 3]) + slot * _TOKENS
        src = _panel(scratch, window, slot, head, windows)
        count = Int32(src[_COUNT_WORD])
        smem = cutlass.AddressSpace.smem
        sq = cutlass.Array(BFloat16, 2 * _BOX_ELEMS, space=smem, alignment=1024)
        sk = cutlass.Array(BFloat16, 4 * _CHUNK_BOX, space=smem, alignment=1024)
        sv = cutlass.Array(BFloat16, 4 * _CHUNK_BOX, space=smem, alignment=1024)
        bars = cutlass.Array(Int64, _BARRIERS, space=smem, alignment=8)
        tmem = cutlass.Array(Int32, 1, space=smem)
        schedule = allocate_union_schedule()
        if warp == 5:
            for item in cutlass.range(tid % 32, count, 32):
                schedule[item] = src[item]
        elif warp == 4:
            if prims.elect_sync():
                for ready in cutlass.range_constexpr(3):
                    prims.mbarrier_init(bars.subview((_Q_READY, _K_READY, _V_READY)[ready]), 1)
                prims.fence_mbarrier_init()
            cute.arch.sync_warp()
            _stage_q(sq, q_map.get_ptr(), bars, token, head)
            if count > 0:
                start = key_base + Int32(src[0] >> _MASK_BITS) * _TILE
                _stage_half(sk, k_map.get_ptr(), bars.subview(1), start, head)
                _stage_half(sv, v_map.get_ptr(), bars.subview(3), start, head)
        elif warp == 0:
            if prims.elect_sync():
                for index in cutlass.range_constexpr(_BARRIERS):
                    if cutlass.const_expr(index not in (_Q_READY, _K_READY, _V_READY)):
                        prims.mbarrier_init(bars.subview(index), _SOFTMAX_WARPS if index in (_P_READY, _P_READY + 1) else 1)
            prims.fence_mbarrier_init()
            prims.tcgen05_alloc(tmem, _TMEM_COLS, group=prims.CTAGroup.CTA_1)
            prims.tcgen05_relinquish_alloc_permit(group=prims.CTAGroup.CTA_1)
        prims.barrier_cta_sync(0)
        # Two 64-key halves per block, minus the last block's second half when no token that selected it reaches it.
        steps = count * 2
        if count > 0:
            last = schedule[count - 1]
            final_block = Int32(last >> _MASK_BITS)
            last_row = Int32(cute.arch.bfind(last & Uint32(_MEMBERS)))
            if position + last_row < final_block * _TILE + _CHUNK:
                steps -= 1
        if steps == 0:
            _wait(bars.subview(_Q_READY), 0)
        base = prims.TmemAddr(tmem[0])
        attend8(
            base,
            sq,
            sk,
            sv,
            bars,
            schedule,
            steps,
            q_map.get_ptr(),
            k_map.get_ptr(),
            v_map.get_ptr(),
            output,
            lse,
            token,
            end,
            position,
            key_base,
            head,
            tid,
            warp,
            scale,
            q_heads,
        )
        prims.barrier_cta_sync(0)
        if (warp == 5) & (token + _TOKENS <= end):
            if prims.elect_sync():
                prims.cp_async_bulk_tensor_global_shared_cta(o_map.get_ptr(), sq, (0, head * _GROUP, token, 0))
                prims.cp_async_bulk_commit_group()
                prims.cp_async_bulk_wait_group(0)
        if warp == 0:
            prims.tcgen05_fence(prims.Tcgen05Fence.AFTER_THREAD_SYNC)
            prims.tcgen05_dealloc(base.as_ptr(Float32), _TMEM_COLS, group=prims.CTAGroup.CTA_1)


_attention.set_name_prefix("cudnn", remove_cutlass_symbol=True)


@cute.jit
def _plan_host(
    ids: cute.Tensor,
    cu_q: cute.Tensor,
    cu_k: cute.Tensor,
    frag: cute.Tensor,
    scratch: cute.Tensor,
    counters: cute.Tensor,
    stride: Int64,
    total_q: Int32,
    segments: Int32,
    chunk_windows: Int32,
    scale: Float32,
    stream: cuda.CUstream,
    kv_heads: cutlass.Constexpr,
):
    windows = total_q // _WINDOW_TOKENS + segments
    panels = cute.recast_ptr(scratch.iterator, dtype=Uint32)
    routes = panels + Int64(kv_heads) * windows * _WINDOW_GROUPS * _PANEL_STRIDE
    _plan(ids.iterator, cu_q.iterator, cu_k.iterator, frag.iterator, panels, routes, counters.iterator, stride, windows, segments, chunk_windows, scale).launch(
        grid=(windows, kv_heads, 1),
        block=(32 * _WINDOW_GROUPS, 1, 1),
        stream=stream,
    )


@cute.jit
def _union_host(
    q: cute.Tensor,
    k: cute.Tensor,
    v: cute.Tensor,
    out: cute.Tensor,
    lse: cute.Tensor,
    scratch: cute.Tensor,
    total_q: Int32,
    total_k: Int32,
    segments: Int32,
    scale: Float32,
    stream: cuda.CUstream,
    q_heads: cutlass.Constexpr,
    kv_heads: cutlass.Constexpr,
):
    windows = total_q // _WINDOW_TOKENS + segments
    _attention(
        _q_map(q.iterator, total_q, q_heads),
        _packed_half_map(k.iterator, total_k, kv_heads),
        _packed_half_map(v.iterator, total_k, kv_heads),
        _q_map(out.iterator, total_q, q_heads),
        cute.recast_ptr(scratch.iterator, dtype=Uint32),
        out.iterator,
        lse.iterator,
        windows,
        scale,
        q_heads,
    ).launch(
        grid=(windows * _WINDOW_GROUPS, kv_heads, 1),
        block=(_THREADS, 1, 1),
        stream=stream,
        min_blocks_per_mp=2,
    )


@cute.jit
def _divert_host(
    q: cute.Tensor,
    k: cute.Tensor,
    v: cute.Tensor,
    out: cute.Tensor,
    lse: cute.Tensor,
    scratch: cute.Tensor,
    pool: cute.Tensor,
    pool_stats: cute.Tensor,
    records: cute.Tensor,
    table: cute.Tensor,
    counters: cute.Tensor,
    total_q: Int32,
    total_k: Int32,
    segments: Int32,
    width: Int32,
    sms: Int32,
    scale: Float32,
    stream: cuda.CUstream,
    q_heads: cutlass.Constexpr,
    kv_heads: cutlass.Constexpr,
):
    windows = total_q // _WINDOW_TOKENS + segments
    buckets = total_k // _TILE + segments
    panels = cute.recast_ptr(scratch.iterator, dtype=Uint32)
    routes = panels + Int64(kv_heads) * windows * _WINDOW_GROUPS * _PANEL_STRIDE
    divert(
        q_token_map(q.iterator, total_q, q_heads),
        block_map(k.iterator, total_k, kv_heads),
        block_map(v.iterator, total_k, kv_heads),
        panels,
        routes,
        records,
        table,
        counters,
        pool.iterator,
        pool_stats.iterator,
        out.iterator,
        lse.iterator,
        windows,
        width,
        buckets,
        scale,
        kv_heads,
        q_heads,
        _WINDOW_GROUPS * _PANEL_STRIDE,
        _META,
        ROUTE_STRIDE,
        Int32(0),
    ).launch(grid=(sms, 1, 1), block=(GATHER_THREADS, 1, 1), stream=stream, min_blocks_per_mp=1, cooperative=True)


def _flat(dtype, align):
    from cutlass.cute.runtime import make_fake_compact_tensor

    return make_fake_compact_tensor(dtype, (cute.sym_int64(),), assumed_align=align)


def _stream_arg():
    from cutlass.cute.runtime import make_fake_stream

    return make_fake_stream(use_tvm_ffi_env_stream=False)


@lru_cache(maxsize=None)
def _plan_args():
    """Storage-free declarations of every runtime ``_plan_host`` argument; extents are symbolic."""
    ints = _flat(Int32, 4)
    return (
        ints,
        _flat(Int32, 4),
        _flat(Int32, 4),
        _flat(Int32, 4),
        _flat(Int32, 16),
        _flat(Int32, 4),
        Int64(16),
        Int32(1),
        Int32(1),
        Int32(1),
        Float32(1.0),
        _stream_arg(),
    )


@lru_cache(maxsize=None)
def _union_args():
    """Storage-free declarations of every runtime ``_union_host`` argument."""
    bf16 = lambda: _flat(BFloat16, 16)  # noqa: E731
    return (bf16(), bf16(), bf16(), bf16(), _flat(Float32, 4), _flat(Int32, 16), Int32(1), Int32(1), Int32(1), Float32(1.0), _stream_arg())


@lru_cache(maxsize=None)
def _divert_args():
    """Storage-free declarations of every runtime ``_divert_host`` argument."""
    bf16 = lambda: _flat(BFloat16, 16)  # noqa: E731
    return (
        bf16(),
        bf16(),
        bf16(),
        bf16(),  # q, k, v, out
        _flat(Float32, 4),  # lse
        _flat(Int32, 16),  # scratch
        _flat(Uint8, 16),  # pool
        _flat(Int32, 16),  # pool records
        _flat(Int32, 16),  # pair records and key starts
        _flat(Int32, 8),  # block table
        _flat(Int32, 4),  # per-chunk counters, then the grid-sync counter
        Int32(1),
        Int32(1),
        Int32(1),
        Int32(1),
        Int32(1),
        Float32(1.0),
        _stream_arg(),
    )


def _compile_key(q_heads, kv_heads, arch, part):
    return template_key(globals(), {**locals()}, "compile_attention")


def compile_attention(q_heads, kv_heads, arch):
    """The (planner, union, divert) launchers for ``q_heads`` / ``kv_heads`` on ``sm_{arch}a``; cached per device by
    ``compile_cached``."""
    options = f"--enable-tvm-ffi --gpu-arch=sm_{arch}a"

    def build(host, args, constexprs, part):
        return compile_cached(
            host, *args, *constexprs, cache_key=_compile_key(q_heads, kv_heads, arch, part), symbol=f"msa_sparse_attention_{part}_host", options=options
        )

    return (
        build(_plan_host, _plan_args(), (kv_heads,), "plan"),
        build(_union_host, _union_args(), (q_heads, kv_heads), "union"),
        build(_divert_host, _divert_args(), (q_heads, kv_heads), "divert"),
    )


# Partial-result pool budget: windows per chunk = budget // (bytes per window), at most 64; one pool serves every chunk.
POOL_BUDGET_BYTES = 1 << 30


_MAX_CHUNK_WINDOWS = 64


def pool_windows(kv_heads, windows):
    """Windows per chunk: as many as the pool budget holds, at least one."""
    per_window = kv_heads * MAX_PAIRS * (POOL_BYTES + _GROUP * STAT_WORDS * 4)
    return max(1, min(windows, _MAX_CHUNK_WINDOWS, POOL_BUDGET_BYTES // per_window))


def launch(q, k, v, block_ids, cu_seqlens_q, cu_seqlens_k, fragment_indices, scale, out, lse, *, arch, num_sms, stream):
    """Run the forward on ``stream`` into ``out`` and ``lse``; ``fragment_indices`` is int32 ``[B]``.

    Scratch is allocated on the current stream of the current device, which must be ``stream``'s. The planner routes
    every window and counts each chunk's diverted pairs, the union walk writes every row, then ``divert`` takes the
    chunks of ``pool_windows`` windows that have pairs, so that one pool of at most ``POOL_BUDGET_BYTES`` serves them
    all. The pool holds at most the windows that can divert (``diverting_windows``); with none, ``divert`` and its
    scratch are skipped.
    """
    import torch

    total_q, q_heads, _ = q.shape
    total_k, kv_heads, _ = k.shape
    if total_q == 0:
        return
    if total_k == 0:
        # No key anywhere: every row is empty. The tensor maps need a non-empty key extent.
        out.zero_()
        lse.fill_(float("-inf"))
        return
    segments = fragment_indices.shape[0]
    windows = total_q // _WINDOW_TOKENS + segments
    buckets = total_k // _TILE + segments
    diverting = diverting_windows(total_q, total_k, windows)
    chunk = pool_windows(kv_heads, diverting) if diverting else windows
    chunks = -(-windows // chunk)
    table_words = kv_heads * buckets * chunk * TABLE_WORDS if diverting else 0
    device = q.device
    scratch = torch.empty((kv_heads * windows * (_WINDOW_GROUPS * _PANEL_STRIDE + ROUTE_STRIDE),), dtype=torch.int32, device=device)
    # The block table, the per-chunk counters and the grid-sync counter start at zero.
    zeroed = torch.zeros((table_words + CHUNK_COUNTERS * chunks + 1,), dtype=torch.int32, device=device)
    table, counters = zeroed[:table_words], zeroed[table_words:]
    plan, union, divert = compile_attention(q_heads, kv_heads, arch)
    kernel_scale = float(scale) * _LOG2_E
    plan(
        # The kernel reads ids[head * stride + token * 16 + slot]: one flat view over that span.
        block_ids.as_strided(((kv_heads - 1) * block_ids.stride(0) + total_q * _SLOTS,), (1,)),
        cu_seqlens_q,
        cu_seqlens_k,
        fragment_indices,
        scratch,
        counters,
        block_ids.stride(0),
        total_q,
        segments,
        chunk,
        kernel_scale,
        stream,
    )
    flat_q, flat_k, flat_v, flat_out, flat_lse = q.view(-1), k.view(-1), v.view(-1), out.view(-1), lse.view(-1)
    union(flat_q, flat_k, flat_v, flat_out, flat_lse, scratch, total_q, total_k, segments, kernel_scale, stream)
    if not diverting:
        return
    pool = torch.empty((chunk * kv_heads * MAX_PAIRS * POOL_BYTES,), dtype=torch.uint8, device=device)
    pool_stats = torch.empty((chunk * kv_heads * MAX_PAIRS * _GROUP * STAT_WORDS,), dtype=torch.int32, device=device)
    # Pair records of the chunk's windows, then the key start of every bucket.
    records = torch.empty((chunk * kv_heads * MAX_PAIRS * PAIR_WORDS + buckets,), dtype=torch.int32, device=device)
    divert(
        flat_q,
        flat_k,
        flat_v,
        flat_out,
        flat_lse,
        scratch,
        pool,
        pool_stats,
        records,
        table,
        counters,
        total_q,
        total_k,
        segments,
        chunk,
        num_sms,
        kernel_scale,
        stream,
    )
