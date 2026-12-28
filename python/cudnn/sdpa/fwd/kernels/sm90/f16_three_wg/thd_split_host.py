# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""THD split entry of the three-WG template: the shared SM90 host writes compact partials, then the packed combine."""

from typing import Optional, Tuple

import cutlass
import cutlass.cute as cute
from cuda.bindings import driver as cuda_driver

from cudnn.sdpa.fwd.kernels.sm100.split_combine import _launch_packed
from cudnn.sdpa.fwd.kernels.sm90.f16_three_wg import bi_fixup
from cudnn.sdpa.fwd.kernels.sm90.prepared_host import host


@cute.jit
def host_thd_split(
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
    o_partial_ptr: cute.Pointer,
    lse_partial_ptr: cute.Pointer,
    partial_o_strides: Tuple[cutlass.Int64, cutlass.Int64, cutlass.Int64],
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
):
    """THD split: the SM90 tile writes compact ``[split, token, head, D]`` partials (storage
    dtype O, natural-log FP32 Stats) in the binder's partial regions, then the shared packed
    combine folds sinks and the Stats base and writes the final rows at their origins. ``o_scale`` (FP8 K/V's V
    descale, None unless compiled in) reaches the batch-invariant fixup, which applies it before the one rounding.
    ``attn_scale_ptr`` (a device-scale plan's FP32 scale, else None) reaches the tile's launch."""
    b, qh, _, tq, _, _ = problem_size
    tokens, heads = cutlass.Int64(tq), cutlass.Int64(qh)
    host(
        q_ptr,
        k_ptr,
        v_ptr,
        o_partial_ptr,
        lse_partial_ptr,
        sinks_ptr,
        meta_ptr,
        o_desc_ptr,
        problem_size,
        q_strides,
        k_strides,
        v_strides,
        partial_o_strides,
        (heads * tokens, tokens, cutlass.Int64(1)),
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
        o_scale,
        sf_k_ptr,
        sf_v_ptr,
        sf_k_strides,
        sf_v_strides,
        attn_scale_ptr,
        kernel,
        d_qk,
        d_v,
        lse_head_major,
        stream,
        split_partials=True,
    )
    final_stats_strides = (
        (cutlass.Int64(0), cutlass.Int64(lse_ext), cutlass.Int64(1)) if cutlass.const_expr(lse_head_major) else (cutlass.Int64(0), cutlass.Int64(1), heads)
    )
    splits = kernel.split_kv
    origin_specs, origin_caps = None, None
    if cutlass.const_expr(kernel.thd_origins is not None):
        # The forward setup clamps origins to these capacities; the final stores take the raw offsets.
        origin_caps = (cutlass.Int32(thd_origin_caps[3]), cutlass.Int32(thd_origin_caps[4]))
        # The combine's (row, multiplier, token stride, bits) form; it reads the O and Stats rows.
        stats_stride = 1 if lse_head_major else kernel.h_q
        origin_specs = tuple(None if spec is None else (row, spec[1], stats_stride if row == 4 else 0, spec[0]) for row, spec in enumerate(kernel.thd_origins))
    final_o_strides = (cutlass.Int64(0), o_strides[1], o_strides[2], cutlass.Int64(1))
    cu_q_ptr = meta_ptr + cutlass.Int64(b) if cutlass.const_expr(kernel.thd_origins is not None) else None
    if cutlass.const_expr(kernel.bi_split):
        # The batch-invariant class: raw FP32 chunk states, folded in descending chunk order.
        bi_fixup.launch_thd(
            o_partial_ptr,
            lse_partial_ptr,
            o_ptr,
            lse_ptr,
            (1, qh, tq, d_v),
            splits,
            partial_o_strides,
            final_o_strides,
            final_stats_strides,
            meta_ptr + cutlass.Int64(2) * cutlass.Int64(b),
            kernel.final_stats_log2,
            stream,
            sinks_ptr=sinks_ptr if cutlass.const_expr(kernel.has_sink) else None,
            cu_q_ptr=cu_q_ptr,
            origin_ptrs=thd_origin_ptrs,
            origin_specs=origin_specs,
            n_batch=cutlass.Int32(b),
            origin_caps=origin_caps,
            o_scale=o_scale,
        )
    else:
        _launch_packed(
            o_partial_ptr,
            lse_partial_ptr,
            o_ptr,
            lse_ptr,
            (1, qh, tq, d_v),
            cutlass.Int32(splits),
            final_o_strides,
            final_stats_strides,
            meta_ptr + cutlass.Int64(2) * cutlass.Int64(b),
            kernel.final_stats_log2,
            stream,
            sinks_ptr=sinks_ptr if cutlass.const_expr(kernel.has_sink) else None,
            prefetch_group=(2 if splits <= 2 else 4 if splits <= 4 else 8 if splits <= 8 else 16 if splits <= 16 else 0),
            cu_q_ptr=cu_q_ptr,
            origin_ptrs=thd_origin_ptrs,
            origin_specs=origin_specs,
            n_batch=cutlass.Int32(b),
            origin_caps=origin_caps,
        )
