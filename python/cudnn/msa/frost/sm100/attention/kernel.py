# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""MSA sparse attention forward for SM100/SM103, 16 query heads per KV head, head dim 128, 128-key blocks.

Contract (``cudnn.msa.ops``): ``q [Tq, Hq, 128]``, ``k``/``v [Tk, Hkv, 128]`` bf16 contiguous with ``Hq = 16 * Hkv``;
``block_ids [Hkv, Tq, 16]`` int32, dense per KV head (any head stride); ``out [Tq, Hq, 128]`` bf16 and ``lse [Tq, Hq]``
fp32 natural log, both contiguous. Row ``(token, head h)`` attends to the keys of the blocks in
``block_ids[h // 16, token]`` at positions ``<= pos``; a row without a visible key stores 0 and ``-inf``.

Two kernels on one stream:

1. ``_plan``: one warp per (8-token group, KV head) builds the group's schedule into a global panel: the ascending
   union of the 128-key blocks its 8 tokens selected, with a per-block mask of the tokens that selected it.
2. ``_attention``: one CTA per (8-token group, KV head) runs a warp-specialized pipeline over that union (TMA loads,
   tcgen05 MMAs into TMEM, softmax and correction warps): an M = 128 tile of 8 tokens x 16 query heads streams
   K/V in 64-key halves; each row masks the blocks its token did not select and the keys past its position, so a
   masked block is an exact no-op for the row and its result depends only on its own blocks in ascending order.

Every tile is computed by one CTA from its own tokens' selections, so the output is deterministic and independent
of the other documents in the pack.
"""

import hashlib
from functools import lru_cache
from pathlib import Path

from cuda.bindings import driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import BFloat16, Float32, Int32, Int64, Uint32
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
    _locate,
    _wait,
)
from .schedule import _COUNT_WORD, _MASK_BITS, _MEMBERS, _SLOTS, allocate_union_schedule, write_union_schedule

_SOURCES = ("common.py", "schedule.py", "attend.py", "kernel.py")
FROST_SOURCE_DIGEST = hashlib.sha256(b"".join(Path(__file__).with_name(name).read_bytes() for name in _SOURCES)).hexdigest()[:16]
_LOG2_E = 1.4426950408889634


# A group's global panel: its schedule, then (token, end, key base, position) from the next 16-byte boundary; panels
# are 64-byte aligned.
_META = _COUNT_WORD + 4


_PANEL_STRIDE = -(-(_META + 4) // 16) * 16


_PLAN_WARPS = 4


@cute.jit
def _panel(scratch, group, head, groups):
    row = (Int64(head) * groups + group) * _PANEL_STRIDE
    return cute.make_tensor(scratch + row, cute.make_layout(_PANEL_STRIDE))


@cute.kernel
def _plan(ids: cute.Pointer, cu_q: cute.Pointer, cu_k: cute.Pointer, frag: cute.Pointer, scratch: cute.Pointer, stride: Int64, groups: Int32, segments: Int32):
    panel_group, head, _ = cute.arch.block_idx()
    tid, _, _ = cute.arch.thread_idx()
    group = panel_group * _PLAN_WARPS + tid // 32
    lane = tid % 32
    if group < groups:
        token, end, key_base, pos = _locate(group, cu_q, cu_k, frag, segments)
        dst = _panel(scratch, group, head, groups)
        if lane == 0:
            dst[_META] = Uint32(token)
            dst[_META + 1] = Uint32(end)
            dst[_META + 2] = Uint32(key_base)
            dst[_META + 3] = Uint32(pos)
        if token < end:
            write_union_schedule(dst, ids, token, end, pos, head, stride, lane)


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
    groups: Int32,
    scale: Float32,
    q_heads: cutlass.Constexpr,
):
    group, head, _ = cute.arch.block_idx()
    tid, _, _ = cute.arch.thread_idx()
    warp = cute.arch.warp_idx()
    # Last group first: later tokens see more blocks, so the longest CTAs start early and the grid's tail is short.
    src = _panel(scratch, groups - 1 - group, head, groups)
    token, end = Int32(src[_META]), Int32(src[_META + 1])
    if token < end:
        key_base, position = Int32(src[_META + 2]), Int32(src[_META + 3])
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
def _launch(
    q: cute.Pointer,
    k: cute.Pointer,
    v: cute.Pointer,
    ids: cute.Pointer,
    cu_q: cute.Pointer,
    cu_k: cute.Pointer,
    frag: cute.Pointer,
    out: cute.Pointer,
    lse: cute.Pointer,
    scratch: cute.Pointer,
    stride: Int64,
    total_q: Int32,
    total_k: Int32,
    segments: Int32,
    scale: Float32,
    stream: cuda.CUstream,
    q_heads: cutlass.Constexpr,
    kv_heads: cutlass.Constexpr,
):
    groups = total_q // _TOKENS + segments
    _plan(ids, cu_q, cu_k, frag, scratch, stride, groups, segments).launch(
        grid=(cute.ceil_div(groups, _PLAN_WARPS), kv_heads, 1),
        block=(32 * _PLAN_WARPS, 1, 1),
        stream=stream,
    )
    _attention(
        _q_map(q, total_q, q_heads),
        _packed_half_map(k, total_k, kv_heads),
        _packed_half_map(v, total_k, kv_heads),
        _q_map(out, total_q, q_heads),
        scratch,
        out,
        lse,
        groups,
        scale,
        q_heads,
    ).launch(
        grid=(groups, kv_heads, 1),
        block=(_THREADS, 1, 1),
        stream=stream,
        min_blocks_per_mp=2,
    )


@cute.jit
def _host(
    q: cute.Tensor,
    k: cute.Tensor,
    v: cute.Tensor,
    ids: cute.Tensor,
    cu_q: cute.Tensor,
    cu_k: cute.Tensor,
    frag: cute.Tensor,
    out: cute.Tensor,
    lse: cute.Tensor,
    scratch: cute.Tensor,
    stride: Int64,
    total_q: Int32,
    total_k: Int32,
    segments: Int32,
    scale: Float32,
    stream: cuda.CUstream,
    q_heads: cutlass.Constexpr,
    kv_heads: cutlass.Constexpr,
):
    _launch(
        q.iterator,
        k.iterator,
        v.iterator,
        ids.iterator,
        cu_q.iterator,
        cu_k.iterator,
        frag.iterator,
        out.iterator,
        lse.iterator,
        cute.recast_ptr(scratch.iterator, dtype=Uint32),
        stride,
        total_q,
        total_k,
        segments,
        scale,
        stream,
        q_heads,
        kv_heads,
    )


@lru_cache(maxsize=None)
def _compile_args():
    """Storage-free declarations of every runtime ``_host`` argument; extents are symbolic, so one compile per head
    geometry serves every packed length and segment count."""
    from cutlass.cute.runtime import make_fake_compact_tensor, make_fake_stream

    def flat(dtype, align):
        return make_fake_compact_tensor(dtype, (cute.sym_int64(),), assumed_align=align)

    return (
        flat(BFloat16, 16),  # q
        flat(BFloat16, 16),  # k
        flat(BFloat16, 16),  # v
        flat(Int32, 4),  # block_ids
        flat(Int32, 4),  # cu_seqlens_q
        flat(Int32, 4),  # cu_seqlens_k
        flat(Int32, 4),  # fragment_indices
        flat(BFloat16, 16),  # out
        flat(Float32, 4),  # lse
        flat(Int32, 16),  # scratch panels
        Int64(16),
        Int32(1),
        Int32(1),
        Int32(1),
        Float32(1.0),
        make_fake_stream(use_tvm_ffi_env_stream=False),
    )


def _compile_key(q_heads, kv_heads, arch):
    return template_key(globals(), {**locals()}, "compile_attention")


def compile_attention(q_heads, kv_heads, arch):
    """The launcher for ``q_heads`` / ``kv_heads`` on ``sm_{arch}a``; cached per device by ``compile_cached``."""
    return compile_cached(
        _host,
        *_compile_args(),
        q_heads,
        kv_heads,
        cache_key=_compile_key(q_heads, kv_heads, arch),
        symbol="msa_sparse_attention_forward_host",
        options=f"--enable-tvm-ffi --gpu-arch=sm_{arch}a",
    )


def launch(q, k, v, block_ids, cu_seqlens_q, cu_seqlens_k, fragment_indices, scale, out, lse, *, arch, stream):
    """Run the forward on ``stream`` into ``out`` and ``lse``; ``fragment_indices`` is int32 ``[B]``.

    The planner's scratch is allocated on the current stream of the current device, which must be ``stream``'s.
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
    scratch = torch.empty((kv_heads * (total_q // _TOKENS + segments) * _PANEL_STRIDE,), dtype=torch.int32, device=q.device)
    compile_attention(q_heads, kv_heads, arch)(
        q.view(-1),
        k.view(-1),
        v.view(-1),
        # The kernel reads ids[head * stride + token * 16 + slot]: one flat view over that span.
        block_ids.as_strided(((kv_heads - 1) * block_ids.stride(0) + total_q * _SLOTS,), (1,)),
        cu_seqlens_q,
        cu_seqlens_k,
        fragment_indices,
        out.view(-1),
        lse.view(-1),
        scratch,
        block_ids.stride(0),
        total_q,
        total_k,
        segments,
        float(scale) * _LOG2_E,
        stream,
    )
