# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT
"""Pointer-only host for the native-width SM90 tiles; operands come from the shared binder."""

from typing import Optional, Tuple

import cutlass
import cutlass.cute as cute
from cuda.bindings import driver as cuda_driver

from cudnn.frost.compiled_cache import compile_cached
from cudnn.sdpa.fwd.config_sm90 import thd_meta_words
from cudnn.sdpa.fwd.kernels._quantized import _reset_amax_kernel


@cute.jit
def host(
    q_ptr: cute.Pointer,
    k_ptr: cute.Pointer,
    v_ptr: cute.Pointer,
    o_ptr: cute.Pointer,
    lse_ptr: Optional[cute.Pointer],
    sinks_ptr: cute.Pointer,
    meta_ptr: cute.Pointer,
    o_desc_ptr: cute.Pointer,
    problem_size: Tuple[int, int, int, int, int, int],
    q_strides: Tuple[cutlass.Int64, cutlass.Int64, cutlass.Int64],
    k_strides: Tuple[cutlass.Int64, cutlass.Int64, cutlass.Int64],
    v_strides: Tuple[cutlass.Int64, cutlass.Int64, cutlass.Int64],
    o_strides: Tuple[cutlass.Int64, cutlass.Int64, cutlass.Int64],
    lse_strides: Tuple[cutlass.Int64, cutlass.Int64, cutlass.Int64],
    lse_ext: cutlass.Int64,
    scale_softmax: cutlass.Float32,
    seq_q_lens_addr: cutlass.Int64,
    thd_q_lens_ptr: Optional[cute.Pointer],
    thd_kv_lens_ptr: Optional[cute.Pointer],
    thd_lens_form: Optional[cutlass.Int32],
    n_thd_units: cutlass.Int32,
    thd_max_sq: cutlass.Int32,
    thd_origin_ptrs,
    thd_origin_caps,
    block_table_ptr: Optional[cute.Pointer],
    block_table_v_ptr: Optional[cute.Pointer],
    table_strides: Tuple[cutlass.Int64, cutlass.Int64],
    table_v_strides: Optional[Tuple[cutlass.Int64, cutlass.Int64]],
    n_pages: cutlass.Int32,
    o_scale: Optional[cutlass.Float32],
    sf_k_ptr: Optional[cute.Pointer],
    sf_v_ptr: Optional[cute.Pointer],
    sf_k_strides: Optional[Tuple[cutlass.Int64, cutlass.Int64, cutlass.Int64]],
    sf_v_strides: Optional[Tuple[cutlass.Int64, cutlass.Int64, cutlass.Int64]],
    attn_scale_ptr: Optional[cute.Pointer],
    kernel: cutlass.Constexpr,
    d_qk: cutlass.Constexpr[int],
    d_v: cutlass.Constexpr[int],
    lse_head_major: cutlass.Constexpr[bool],
    stream: cuda_driver.CUstream,
    split_partials: cutlass.Constexpr[bool] = False,
    kernel_shared: cutlass.Constexpr = None,
):
    """Construct DSL views from validated pointer facts and launch the fixed SM90 tile.

    ``kernel_shared`` (appended) is the shared-K/V MLA tile compiled beside ``kernel``: this call launches it when V is
    K's own storage (same address and strides and, paged, the same page table), else ``kernel``.

    ``o_scale`` is the V descale of a three-warpgroup FP8 K/V plan compiled with it (the binders find it by name), None
    in every other plan. ``sf_k_ptr`` .. ``sf_v_strides`` are a ``kv_scale_th`` plan's FP32 per-key K / V scales (K / V's
    dims with D -> 1, strides in (batch-or-page, row, head) order), None in every other plan. ``attn_scale_ptr`` is a
    device-scale plan's FP32 one-element attn_scale, read by the kernel at launch (``scale_softmax`` is then 1); None in
    every other plan.

    ``split_partials`` (THD split only): O/Stats are the compact partial slabs, Stats at the
    given ``lse_strides``, both ``problem_size``'s packed capacity long.

    ``thd_origin_ptrs`` is the shared binder's per-port (Q, K, V, O, Stats) physical-offset
    pointers of a THD plan with ``kernel.thd_origins`` (None elsewhere), and ``thd_origin_caps`` each
    port's own token capacity. Sequences sit at their origins, so one port's bound says nothing about
    another's, and the binder's packed tq / tkv are live-token bounds, not the physical spans of gapped
    buffers. The setup launch clamps every origin into its port's capacity, so a bad offset never
    addresses memory outside the bound buffers."""
    args = (
        q_ptr,
        k_ptr,
        v_ptr,
        o_ptr,
        lse_ptr,
        sinks_ptr,
        meta_ptr,
        o_desc_ptr,
        problem_size,
        q_strides,
        k_strides,
        v_strides,
        o_strides,
        lse_strides,
        lse_ext,
        scale_softmax,
        seq_q_lens_addr,
        thd_q_lens_ptr,
        thd_kv_lens_ptr,
        thd_lens_form,
        n_thd_units,
        thd_max_sq,
        thd_origin_ptrs,
        thd_origin_caps,
        block_table_ptr,
        block_table_v_ptr,
        table_strides,
        table_v_strides,
        n_pages,
    )
    tail = (d_qk, d_v, lse_head_major, stream, None, split_partials)
    sf = (sf_k_ptr, sf_v_ptr, sf_k_strides, sf_v_strides)
    if cutlass.const_expr(kernel_shared is None):
        _launch(*args, kernel, *tail, o_scale=o_scale, sf=sf, attn_scale_ptr=attn_scale_ptr)
    else:
        if _v_aliases_k(k_ptr, v_ptr, k_strides, v_strides, block_table_ptr, block_table_v_ptr, table_strides, table_v_strides):
            _launch(*args, kernel_shared, *tail, o_scale=o_scale, sf=sf, attn_scale_ptr=attn_scale_ptr)
        else:
            _launch(*args, kernel, *tail, o_scale=o_scale, sf=sf, attn_scale_ptr=attn_scale_ptr)


def _v_aliases_k(k_ptr, v_ptr, k_strides, v_strides, block_table_ptr, block_table_v_ptr, table_strides, table_v_strides):
    """Whether V is K's own storage: one base address, equal strides and, paged, one page table. The shared-K/V tile then
    reads V as K's leading columns."""
    same = (k_ptr.toint() == v_ptr.toint()) & (k_strides[0] == v_strides[0]) & (k_strides[1] == v_strides[1]) & (k_strides[2] == v_strides[2])
    if cutlass.const_expr(block_table_ptr is not None):
        same = same & (block_table_ptr.toint() == block_table_v_ptr.toint())
        same = same & (table_strides[0] == table_v_strides[0]) & (table_strides[1] == table_v_strides[1])
    return same


@cute.jit
def host_bias(
    q_ptr: cute.Pointer,
    k_ptr: cute.Pointer,
    v_ptr: cute.Pointer,
    o_ptr: cute.Pointer,
    lse_ptr: Optional[cute.Pointer],
    sinks_ptr: cute.Pointer,
    meta_ptr: cute.Pointer,
    o_desc_ptr: cute.Pointer,
    problem_size: Tuple[int, int, int, int, int, int],
    q_strides: Tuple[cutlass.Int64, cutlass.Int64, cutlass.Int64],
    k_strides: Tuple[cutlass.Int64, cutlass.Int64, cutlass.Int64],
    v_strides: Tuple[cutlass.Int64, cutlass.Int64, cutlass.Int64],
    o_strides: Tuple[cutlass.Int64, cutlass.Int64, cutlass.Int64],
    lse_strides: Tuple[cutlass.Int64, cutlass.Int64, cutlass.Int64],
    lse_ext: cutlass.Int64,
    scale_softmax: cutlass.Float32,
    seq_q_lens_addr: cutlass.Int64,
    thd_q_lens_ptr: Optional[cute.Pointer],
    thd_kv_lens_ptr: Optional[cute.Pointer],
    thd_lens_form: Optional[cutlass.Int32],
    n_thd_units: cutlass.Int32,
    thd_max_sq: cutlass.Int32,
    thd_origin_ptrs,
    thd_origin_caps,
    block_table_ptr: Optional[cute.Pointer],
    block_table_v_ptr: Optional[cute.Pointer],
    table_strides: Tuple[cutlass.Int64, cutlass.Int64],
    table_v_strides: Optional[Tuple[cutlass.Int64, cutlass.Int64]],
    n_pages: cutlass.Int32,
    bias_ptr: Optional[cute.Pointer],
    bias_strides: Tuple[cutlass.Int64, cutlass.Int64, cutlass.Int64],
    bias_extents: Tuple[cutlass.Int32, cutlass.Int32],
    score_max_ptr: Optional[cute.Pointer],
    score_max_strides: Tuple[cutlass.Int64, cutlass.Int64, cutlass.Int64],
    kernel: cutlass.Constexpr,
    d_qk: cutlass.Constexpr[int],
    d_v: cutlass.Constexpr[int],
    lse_head_major: cutlass.Constexpr[bool],
    stream: cuda_driver.CUstream,
):
    """:func:`host` for dense tiles with additive bias or a row maximum.

    ``bias_ptr`` addresses the ``[1|B, 1|H_q, S_q, S_kv]`` bias, ``bias_strides`` its
    (batch, head, row) element strides (0 on a broadcast axis) and ``bias_extents`` its
    (batch, head) extents, as the prepared binder's ``_bias_role`` validated them. Keys are
    contiguous. The optional FP32 score maximum uses its own B/H/S strides."""
    _, _, _, sq, skv, _ = problem_size
    maximum = None
    if cutlass.const_expr(score_max_ptr is not None):
        maximum = cute.make_tensor(score_max_ptr, cute.make_layout((kernel.b, kernel.h_q, sq), stride=score_max_strides))
    bias = None
    if cutlass.const_expr(bias_ptr is not None):
        bias = cute.make_tensor(bias_ptr, cute.make_layout((bias_extents[0], bias_extents[1], sq, skv), stride=(*bias_strides, 1)))
    _launch(
        q_ptr,
        k_ptr,
        v_ptr,
        o_ptr,
        lse_ptr,
        sinks_ptr,
        meta_ptr,
        o_desc_ptr,
        problem_size,
        q_strides,
        k_strides,
        v_strides,
        o_strides,
        lse_strides,
        lse_ext,
        scale_softmax,
        seq_q_lens_addr,
        thd_q_lens_ptr,
        thd_kv_lens_ptr,
        thd_lens_form,
        n_thd_units,
        thd_max_sq,
        thd_origin_ptrs,
        thd_origin_caps,
        block_table_ptr,
        block_table_v_ptr,
        table_strides,
        table_v_strides,
        n_pages,
        kernel,
        d_qk,
        d_v,
        lse_head_major,
        stream,
        bias,
        dense_max=maximum,
    )


@cute.jit
def host_scores(
    q_ptr: cute.Pointer,
    k_ptr: cute.Pointer,
    v_ptr: cute.Pointer,
    o_ptr: cute.Pointer,
    lse_ptr: Optional[cute.Pointer],
    sinks_ptr: cute.Pointer,
    meta_ptr: cute.Pointer,
    o_desc_ptr: cute.Pointer,
    problem_size: Tuple[int, int, int, int, int, int],
    q_strides: Tuple[cutlass.Int64, cutlass.Int64, cutlass.Int64],
    k_strides: Tuple[cutlass.Int64, cutlass.Int64, cutlass.Int64],
    v_strides: Tuple[cutlass.Int64, cutlass.Int64, cutlass.Int64],
    o_strides: Tuple[cutlass.Int64, cutlass.Int64, cutlass.Int64],
    lse_strides: Tuple[cutlass.Int64, cutlass.Int64, cutlass.Int64],
    lse_ext: cutlass.Int64,
    scale_softmax: cutlass.Float32,
    seq_q_lens_addr: cutlass.Int64,
    thd_q_lens_ptr: Optional[cute.Pointer],
    thd_kv_lens_ptr: Optional[cute.Pointer],
    thd_lens_form: Optional[cutlass.Int32],
    n_thd_units: cutlass.Int32,
    thd_max_sq: cutlass.Int32,
    thd_origin_ptrs,
    thd_origin_caps,
    block_table_ptr: Optional[cute.Pointer],
    block_table_v_ptr: Optional[cute.Pointer],
    table_strides: Tuple[cutlass.Int64, cutlass.Int64],
    table_v_strides: Optional[Tuple[cutlass.Int64, cutlass.Int64]],
    n_pages: cutlass.Int32,
    score_max_ptr: Optional[cute.Pointer],
    score_sum_exp_ptr: Optional[cute.Pointer],
    kernel: cutlass.Constexpr,
    d_qk: cutlass.Constexpr[int],
    d_v: cutlass.Constexpr[int],
    lse_head_major: cutlass.Constexpr[bool],
    stream: cuda_driver.CUstream,
):
    """:func:`host` for a THD tile with score side outputs: the same slots plus the two score pointers.

    ``lse_ptr`` is the Stats-layout reference (the Stats tensor, or the first score tensor when the graph has no Stats);
    the score tensors take its shape and strides, which the binder verified. A tile that writes no Stats
    (``kernel.writes_lse`` False) receives the reference only for its layout."""
    _launch(
        q_ptr,
        k_ptr,
        v_ptr,
        o_ptr,
        lse_ptr,
        sinks_ptr,
        meta_ptr,
        o_desc_ptr,
        problem_size,
        q_strides,
        k_strides,
        v_strides,
        o_strides,
        lse_strides,
        lse_ext,
        scale_softmax,
        seq_q_lens_addr,
        thd_q_lens_ptr,
        thd_kv_lens_ptr,
        thd_lens_form,
        n_thd_units,
        thd_max_sq,
        thd_origin_ptrs,
        thd_origin_caps,
        block_table_ptr,
        block_table_v_ptr,
        table_strides,
        table_v_strides,
        n_pages,
        kernel,
        d_qk,
        d_v,
        lse_head_major,
        stream,
        None,
        False,
        (score_max_ptr, score_sum_exp_ptr),
    )


@cute.jit
def host_fp8(
    q_ptr: cute.Pointer,
    k_ptr: cute.Pointer,
    v_ptr: cute.Pointer,
    o_ptr: cute.Pointer,
    lse_ptr: Optional[cute.Pointer],
    sinks_ptr: cute.Pointer,
    meta_ptr: cute.Pointer,
    o_desc_ptr: cute.Pointer,
    problem_size: Tuple[int, int, int, int, int, int],
    q_strides: Tuple[cutlass.Int64, cutlass.Int64, cutlass.Int64],
    k_strides: Tuple[cutlass.Int64, cutlass.Int64, cutlass.Int64],
    v_strides: Tuple[cutlass.Int64, cutlass.Int64, cutlass.Int64],
    o_strides: Tuple[cutlass.Int64, cutlass.Int64, cutlass.Int64],
    lse_strides: Tuple[cutlass.Int64, cutlass.Int64, cutlass.Int64],
    lse_ext: cutlass.Int64,
    scale_softmax: cutlass.Float32,
    seq_q_lens_addr: cutlass.Int64,
    thd_q_lens_ptr: Optional[cute.Pointer],
    thd_kv_lens_ptr: Optional[cute.Pointer],
    thd_lens_form: Optional[cutlass.Int32],
    n_thd_units: cutlass.Int32,
    thd_max_sq: cutlass.Int32,
    thd_origin_ptrs,
    thd_origin_caps,
    block_table_ptr: Optional[cute.Pointer],
    block_table_v_ptr: Optional[cute.Pointer],
    table_strides: Tuple[cutlass.Int64, cutlass.Int64],
    table_v_strides: Optional[Tuple[cutlass.Int64, cutlass.Int64]],
    n_pages: cutlass.Int32,
    descale_q_ptr: cute.Pointer,
    descale_k_ptr: cute.Pointer,
    descale_v_ptr: cute.Pointer,
    scale_o_ptr: Optional[cute.Pointer],
    amax_o_ptr: cute.Pointer,
    descale_s_ptr: cute.Pointer,
    scale_s_ptr: cute.Pointer,
    has_amax: cutlass.Constexpr[bool],
    kernel: cutlass.Constexpr,
    d_qk: cutlass.Constexpr[int],
    d_v: cutlass.Constexpr[int],
    lse_head_major: cutlass.Constexpr[bool],
    stream: cuda_driver.CUstream,
):
    """:func:`host` for a per-tensor FP8 tile. The quant slots carry the SM100 FP8 host's names, so the shared binder
    fills them alike: one-element FP32 device scalars, an omitted scale_o / descale_s / scale_s bound to the binder's identity
    word and an undeclared Amax_O to its scratch word. Amax_O is zeroed on the stream before the launch; the kernel
    takes it before scale_o, so it is published unscaled with no trailing launch."""

    def scalar(ptr):
        return cute.make_tensor(ptr, cute.make_layout((1,), stride=(1,)))

    if cutlass.const_expr(has_amax):
        _reset_amax_kernel(amax_o_ptr).launch(grid=(1, 1, 1), block=(1, 1, 1), stream=stream)
    fp8 = (
        scalar(descale_q_ptr),
        scalar(descale_k_ptr),
        scalar(descale_v_ptr),
        scalar(descale_s_ptr),
        scalar(scale_s_ptr),
        None if cutlass.const_expr(scale_o_ptr is None) else scalar(scale_o_ptr),
        scalar(amax_o_ptr) if cutlass.const_expr(has_amax) else None,
    )
    _launch(
        q_ptr,
        k_ptr,
        v_ptr,
        o_ptr,
        lse_ptr,
        sinks_ptr,
        meta_ptr,
        o_desc_ptr,
        problem_size,
        q_strides,
        k_strides,
        v_strides,
        o_strides,
        lse_strides,
        lse_ext,
        scale_softmax,
        seq_q_lens_addr,
        thd_q_lens_ptr,
        thd_kv_lens_ptr,
        thd_lens_form,
        n_thd_units,
        thd_max_sq,
        thd_origin_ptrs,
        thd_origin_caps,
        block_table_ptr,
        block_table_v_ptr,
        table_strides,
        table_v_strides,
        n_pages,
        kernel,
        d_qk,
        d_v,
        lse_head_major,
        stream,
        None,
        False,
        fp8=fp8,
    )


def _launch(
    q_ptr: cute.Pointer,
    k_ptr: cute.Pointer,
    v_ptr: cute.Pointer,
    o_ptr: cute.Pointer,
    lse_ptr: Optional[cute.Pointer],
    sinks_ptr: cute.Pointer,
    meta_ptr: cute.Pointer,
    o_desc_ptr: cute.Pointer,
    problem_size: Tuple[int, int, int, int, int, int],
    q_strides: Tuple[cutlass.Int64, cutlass.Int64, cutlass.Int64],
    k_strides: Tuple[cutlass.Int64, cutlass.Int64, cutlass.Int64],
    v_strides: Tuple[cutlass.Int64, cutlass.Int64, cutlass.Int64],
    o_strides: Tuple[cutlass.Int64, cutlass.Int64, cutlass.Int64],
    lse_strides: Tuple[cutlass.Int64, cutlass.Int64, cutlass.Int64],
    lse_ext: cutlass.Int64,
    scale_softmax: cutlass.Float32,
    seq_q_lens_addr: cutlass.Int64,
    thd_q_lens_ptr: Optional[cute.Pointer],
    thd_kv_lens_ptr: Optional[cute.Pointer],
    thd_lens_form: Optional[cutlass.Int32],
    n_thd_units: cutlass.Int32,
    thd_max_sq: cutlass.Int32,
    thd_origin_ptrs,
    thd_origin_caps,
    block_table_ptr: Optional[cute.Pointer],
    block_table_v_ptr: Optional[cute.Pointer],
    table_strides: Tuple[cutlass.Int64, cutlass.Int64],
    table_v_strides: Optional[Tuple[cutlass.Int64, cutlass.Int64]],
    n_pages: cutlass.Int32,
    kernel: cutlass.Constexpr,
    d_qk: cutlass.Constexpr[int],
    d_v: cutlass.Constexpr[int],
    lse_head_major: cutlass.Constexpr[bool],
    stream: cuda_driver.CUstream,
    bias,
    split_partials: cutlass.Constexpr[bool] = False,
    scores=None,
    o_scale=None,
    sf=None,
    fp8=None,
    dense_max=None,
    attn_scale_ptr=None,
):
    """Build the kernel's views and launch it; traced inside :func:`host`, :func:`host_bias`, :func:`host_scores` or
    :func:`host_fp8` (``fp8``: the kernel's per-tensor scale tensors)."""
    # A persistent THD launch indexes metadata with the bound batch. Packed tensors still have a single plane.
    live_b, _, _, sq, skv, _ = problem_size
    dynamic_thd = kernel.thd_varlen and getattr(kernel, "persistent", False)
    n_batch = live_b if dynamic_thd else kernel.b
    batch = 1 if kernel.thd_varlen else live_b if getattr(kernel, "dense_bounded", False) else kernel.b
    caps = (sq, skv, skv, sq, sq)
    if cutlass.const_expr(kernel.thd_origins is not None):
        caps = tuple(cutlass.Int32(c) for c in thd_origin_caps)
        if cutlass.const_expr(split_partials):
            caps = (caps[0], caps[1], caps[2], sq, sq)

    def bhsd(ptr, heads, tokens, dim, strides, batches):
        """Map binder BSH strides to the kernel's BHSD view without changing storage."""
        bs, ss, hs = strides
        return cute.make_tensor(ptr, cute.make_layout((batches, heads, tokens, dim), stride=(bs, hs, ss, 1)))

    q = bhsd(q_ptr, kernel.h_q, caps[0], d_qk, q_strides, batch)
    kv_rows = kernel.page_size if kernel.page_size else caps[1]
    kv_batch = n_pages if kernel.page_size else batch
    # NVFP4 K/V: packed bytes, two values each.
    pack = 2 if cutlass.const_expr(getattr(kernel, "nvfp4_kv", False)) else 1
    v_rows = kernel.page_size if kernel.page_size else caps[2]
    k = bhsd(k_ptr, kernel.h_kv, kv_rows, d_qk // pack, k_strides, kv_batch)
    v = bhsd(v_ptr, kernel.h_kv, v_rows, d_v // pack, v_strides, kv_batch)
    o = bhsd(o_ptr, kernel.h_q, caps[3], d_v, o_strides, batch * kernel.split_kv)
    # kv_scale_th: the per-key scales as (batch-or-page, row, head) views over K's / V's row extents (ragged: each
    # port's token capacity). NVFP4: the E4M3 block scales as (batch-or-page, row, head, D / 16) byte views.
    th = {}
    if cutlass.const_expr(getattr(kernel, "kv_scale_th", False)):
        sf_k_ptr, sf_v_ptr, sf_k_strides, sf_v_strides = sf
        th = {
            "sf_k": cute.make_tensor(sf_k_ptr, cute.make_layout((kv_batch, kv_rows, kernel.h_kv), stride=sf_k_strides)),
            "sf_v": cute.make_tensor(sf_v_ptr, cute.make_layout((kv_batch, v_rows, kernel.h_kv), stride=sf_v_strides)),
        }
    if cutlass.const_expr(getattr(kernel, "nvfp4_kv", False)):
        sf_k_ptr, sf_v_ptr, sf_k_strides, sf_v_strides = sf
        th = {
            "sf_k": cute.make_tensor(sf_k_ptr, cute.make_layout((kv_batch, kv_rows, kernel.h_kv, d_qk // 16), stride=(*sf_k_strides, 1))),
            "sf_v": cute.make_tensor(sf_v_ptr, cute.make_layout((kv_batch, kv_rows, kernel.h_kv, d_v // 16), stride=(*sf_v_strides, 1))),
        }

    def stats_view(stats_ptr):
        strides = lse_strides
        if cutlass.const_expr(kernel.thd_varlen and not split_partials):
            pitch = lse_ext if dynamic_thd else cutlass.Int64(kernel.thd_lse_head_stride)
            strides = (0, pitch, 1) if lse_head_major else (0, 1, kernel.h_q)
        # A batch-invariant split's Stats slab holds (ms, L), the FP8 decode split's (max, log-sum): twice the split-major planes.
        planes = batch * kernel.split_kv * getattr(kernel, "stats_planes", 2 if getattr(kernel, "bi_split", False) else 1)
        return cute.make_tensor(stats_ptr, cute.make_layout((planes, kernel.h_q, caps[4]), stride=strides))

    lse = None
    if cutlass.const_expr(lse_ptr is not None and getattr(kernel, "writes_lse", True)):
        lse = stats_view(lse_ptr)
    score_max = score_sum_exp = None
    if cutlass.const_expr(scores is not None):
        if cutlass.const_expr(scores[0] is not None):
            score_max = stats_view(scores[0])
        if cutlass.const_expr(scores[1] is not None):
            score_sum_exp = stats_view(scores[1])
    sinks = None
    if cutlass.const_expr(kernel.has_sink):
        sinks = cute.make_tensor(sinks_ptr, cute.make_layout((kernel.h_q,), stride=(1,)))
    q_lens_ptr = cute.make_ptr(cutlass.Int32, seq_q_lens_addr, cute.AddressSpace.gmem, assumed_align=4)
    q_lens = cute.make_tensor(q_lens_ptr, cute.make_layout((kernel.b,), stride=(1,)))
    kv_lens = cute.make_tensor(
        meta_ptr, cute.make_layout((thd_meta_words(kernel.b, kernel.thd_origins is not None) if kernel.thd_varlen else kernel.b,), stride=(1,))
    )
    thd_q_lens = thd_kv_lens = None
    if cutlass.const_expr(kernel.thd_varlen):
        thd_q_lens = cute.make_tensor(thd_q_lens_ptr, cute.make_layout((n_batch + (thd_lens_form & 1),), stride=(1,)))
        thd_kv_lens = cute.make_tensor(thd_kv_lens_ptr, cute.make_layout((n_batch + ((thd_lens_form >> 1) & 1),), stride=(1,)))
    offsets = [None] * 5
    if cutlass.const_expr(kernel.thd_origins is not None):
        # A plain range: this helper is traced inside the host, outside the DSL preprocessor.
        for port in range(5):
            if cutlass.const_expr(kernel.thd_origins[port] is not None):
                offsets[port] = cute.make_tensor(thd_origin_ptrs[port], cute.make_layout((n_batch + 1,), stride=(1,)))
    if dynamic_thd:
        th["thd_schedule"] = (live_b, n_thd_units)
    if cutlass.const_expr(attn_scale_ptr is not None):
        th["attn_scale"] = cute.make_tensor(attn_scale_ptr, cute.make_layout((1,), stride=(1,)))
    if cutlass.const_expr(kernel.page_size > 0):
        table_shape = (kernel.b, (kernel.s_kv + kernel.page_size - 1) // kernel.page_size)
        table = cute.make_tensor(block_table_ptr, cute.make_layout(table_shape, stride=table_strides))
        table_v = cute.make_tensor(block_table_v_ptr, cute.make_layout(table_shape, stride=table_v_strides))
        kernel(
            q,
            k,
            v,
            o,
            lse,
            sinks,
            q_lens,
            kv_lens,
            scale_softmax,
            thd_max_sq,
            thd_q_lens,
            thd_kv_lens,
            thd_lens_form,
            *offsets,
            stream,
            table,
            table_v,
            *((o_scale,) if cutlass.const_expr(o_scale is not None) else ()),
            **th,
            **({"fp8_scales": fp8} if cutlass.const_expr(fp8 is not None) else {}),
        )
    elif cutlass.const_expr(bias is not None or dense_max is not None):
        kernel(
            q,
            k,
            v,
            o,
            lse,
            sinks,
            q_lens,
            kv_lens,
            scale_softmax,
            thd_max_sq,
            thd_q_lens,
            thd_kv_lens,
            thd_lens_form,
            *offsets,
            stream,
            bias=bias,
            score_max=dense_max,
        )
    else:
        if cutlass.const_expr(scores is not None):
            kernel(
                q,
                k,
                v,
                o,
                lse,
                sinks,
                q_lens,
                kv_lens,
                scale_softmax,
                thd_max_sq,
                thd_q_lens,
                thd_kv_lens,
                thd_lens_form,
                *offsets,
                stream,
                score_max=score_max,
                score_sum_exp=score_sum_exp,
                **th,
            )
        else:
            kernel(
                q,
                k,
                v,
                o,
                lse,
                sinks,
                q_lens,
                kv_lens,
                scale_softmax,
                thd_max_sq,
                thd_q_lens,
                thd_kv_lens,
                thd_lens_form,
                *offsets,
                stream,
                *((None, None, o_scale) if cutlass.const_expr(o_scale is not None) else ()),
                **th,
                **({"fp8_scales": fp8} if cutlass.const_expr(fp8 is not None) else {}),
            )


def compile_host(
    kernel,
    dtype,
    d_qk,
    d_v,
    has_lse,
    lse_head_major,
    cache_key,
    target,
    bias_dtype=None,
    split_host=None,
    scores=None,
    kv_dtype=None,
    fp8_out=None,
    has_amax=False,
    kernel_shared=None,
    device_scale=False,
):
    """Compile/cache the pointer ABI with Int64 strides and an explicit CUDA stream.

    ``bias_dtype`` is the optional bias element type. A bias or dense maximum selects :func:`host_bias`.
    ``split_host`` (appended) is a THD split template's own entry
    (three-WG only), compiled over this host's slots plus the partials; a bias tile has no THD split. ``scores`` (appended)
    is ``(has_score_max, has_score_sum_exp)`` of a THD tile (via :func:`host_scores`) or dense maximum (via :func:`host_bias`); ``has_lse``
    then names the Stats-layout reference slot. ``kv_dtype`` (appended) types the K/V pointers of an FP8 K/V tile, whose
    :func:`host` slot ``o_scale`` is live exactly when the kernel applies it. ``fp8_out`` (appended) is O's element type
    on a per-tensor FP8 tile (``dtype`` then types Q / K / V), which compiles :func:`host_fp8` with ``has_amax``.
    ``kernel_shared`` (appended) is :func:`host`'s shared-K/V tile, dispatched per call. ``device_scale`` (appended) types
    the ``attn_scale_ptr`` slot of :func:`host` and the THD split host as an FP32 pointer (else None)."""

    def ptr(dtype, align=16):
        """Describe a pointer argument for tracing; no device allocation is made."""
        return cute.runtime.make_ptr(dtype, 16, cute.AddressSpace.gmem, assumed_align=align)

    strides = (cutlass.Int64(0),) * 3
    thd_split = split_host is not None
    if thd_split and bias_dtype is not None:
        raise ValueError("SM90 THD split has no additive bias")
    # A bias tile compiles host_bias, whose bias slots follow n_pages; the bias needs only
    # element alignment (the binder still checks its 16-byte pitches).
    dense_max = scores is not None and not kernel.thd_varlen
    if dense_max and scores != (True, False):
        raise ValueError("SM90 dense plans serve only score_max")
    bias_slots = ()
    if bias_dtype is not None or dense_max:
        bias_ptr = ptr(bias_dtype, bias_dtype.width // 8) if bias_dtype is not None else None
        bias_slots = (bias_ptr, strides, (cutlass.Int32(1), cutlass.Int32(1)), ptr(cutlass.Float32, 4) if dense_max else None, strides)
    # A THD split's partial slots follow n_pages too.
    # A batch-invariant split's partial O is its raw FP32 merged state.
    split_slots = (ptr(cutlass.Float32 if getattr(kernel, "bi_split", False) else dtype), ptr(cutlass.Float32), strides) if thd_split else ()
    score_slots = tuple(ptr(cutlass.Float32, 4) if present else None for present in scores) if scores is not None and not dense_max else ()
    if scores is not None and (thd_split or (bias_dtype is not None and not dense_max) or not any(scores)):
        raise ValueError("SM90 score outputs: a THD tile without bias or split")
    fp8 = fp8_out is not None
    if fp8 and (thd_split or bias_dtype is not None or scores is not None):
        raise ValueError("SM90 per-tensor FP8: a dense tile without bias, split or score outputs")
    if kernel_shared is not None and (fp8 or thd_split or bias_dtype is not None or scores is not None):
        raise ValueError("SM90 shared K/V: the plain pointer host only")
    if device_scale and (fp8 or bias_dtype is not None or scores is not None):
        raise ValueError("SM90 device attn_scale: the plain pointer host or the THD split host only")
    if fp8:
        entry = host_fp8
    else:
        entry = split_host if thd_split else host_bias if bias_slots else host_scores if scores is not None else host
    return compile_cached(
        entry,
        ptr(dtype),
        ptr(kv_dtype or dtype),
        ptr(kv_dtype or dtype),
        # A batch-invariant split stores its raw FP32 O partials (three_wg's bi_split).
        ptr(fp8_out) if fp8 else ptr(cutlass.Float32) if getattr(kernel, "bi_split", False) and not thd_split else ptr(dtype),
        ptr(cutlass.Float32, 4) if has_lse else None,
        ptr(cutlass.Float32, 4),
        ptr(cutlass.Int32, 4),
        ptr(cutlass.Int64),
        (0, 0, 0, 0, 0, 0),
        strides,
        strides,
        strides,
        strides,
        strides,
        cutlass.Int64(0),
        cutlass.Float32(0),
        cutlass.Int64(0),
        ptr(cutlass.Int32, 4) if kernel.thd_varlen else None,
        ptr(cutlass.Int32, 4) if kernel.thd_varlen else None,
        cutlass.Int32(0) if kernel.thd_varlen else None,
        cutlass.Int32(0),
        cutlass.Int32(0),
        (
            tuple(ptr({32: cutlass.Int32, 64: cutlass.Int64}[spec[0]], spec[0] // 8) if spec is not None else None for spec in kernel.thd_origins)
            if kernel.thd_origins is not None
            else None
        ),
        (cutlass.Int64(0),) * 5 if kernel.thd_origins is not None else None,
        ptr(cutlass.Int32, 4) if kernel.page_size else None,
        ptr(cutlass.Int32, 4) if kernel.page_size else None,
        # Match the shared frame even when unused: K keeps (0, 0), while
        # the independently introduced V-stride slot is None off paging.
        (cutlass.Int64(0),) * 2,
        (cutlass.Int64(0),) * 2 if kernel.page_size else None,
        cutlass.Int32(0),
        *bias_slots,
        *split_slots,
        *score_slots,
        # host_fp8's quant slots (descale_q, descale_k, descale_v, scale_o, amax_o, descale_s, scale_s) and has_amax.
        *((ptr(cutlass.Float32, 4),) * 7 + (has_amax,) if fp8 else ()),
        # The o_scale and per-key scale slots of host and the THD split host (the bias and score hosts have none).
        *((cutlass.Float32(1.0) if getattr(kernel, "o_scale", False) else None,) if bias_dtype is None and scores is None and not fp8 else ()),
        *(
            (
                (ptr(cutlass.Float32, 4),) * 2 + (strides,) * 2
                if getattr(kernel, "kv_scale_th", False)
                else (ptr(cutlass.Uint8, 1),) * 2 + (strides,) * 2 if getattr(kernel, "nvfp4_kv", False) else (None,) * 4
            )
            if bias_dtype is None and scores is None and not fp8
            else ()
        ),
        *((ptr(cutlass.Float32, 4) if device_scale else None,) if bias_dtype is None and scores is None and not fp8 else ()),
        kernel,
        d_qk,
        d_v,
        lse_head_major,
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=False),
        *((False, kernel_shared) if kernel_shared is not None else ()),
        options=f"--enable-tvm-ffi --gpu-arch={target}",
        cache_key=cache_key,
        # The caller's key carries every device fact its kernel bakes (a baked SM count is a key value: one entry per part).
        portable=True,
        symbol="frost_sdpa_fwd_prepared_thd_split" if thd_split else "frost_sdpa_fwd_prepared",
    )
