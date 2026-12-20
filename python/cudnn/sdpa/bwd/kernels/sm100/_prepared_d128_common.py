# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Shared pointer views for the small-half prepared launch entries."""

import cutlass
import cutlass.cute as cute

from cudnn.frost.tile_dsl.constants import THD_WORK_META_WORDS
from cudnn.sdpa.bwd.d128_thd_contract import MAPS_PER_SEQUENCE, ORIGIN_PORTS, workspace_offsets


@cute.jit
def _view(ptr: cute.Pointer, geometry: cutlass.Constexpr):
    return cute.make_tensor(ptr, cute.make_layout(geometry[0], stride=geometry[1]))


@cute.jit
def _scratch_fp32_region(payload: cutlass.Int64, region: cutlass.Constexpr):
    offset, shape, strides = region
    pointer = cute.make_ptr(cutlass.Float32, payload + cutlass.Int64(offset), cute.AddressSpace.gmem, assumed_align=256)
    return _view(pointer, (shape, strides))


@cute.jit
def _scratch_region(payload: cutlass.Int64, region: cutlass.Constexpr, dtype: cutlass.Constexpr):
    offset, shape, strides = region
    pointer = cute.make_ptr(dtype, payload + cutlass.Int64(offset), cute.AddressSpace.gmem, assumed_align=256)
    return _view(pointer, (shape, strides))


@cute.jit
def _io(ptr, tokens, heads: cutlass.Constexpr[int], dim: cutlass.Constexpr[int] = 128):
    return cute.make_tensor(ptr, cute.make_layout((1, tokens, heads, dim), stride=(tokens * heads * dim, heads * dim, dim, 1)))


@cute.jit
def _scratch(payload, offset, dtype: cutlass.Constexpr, shape, strides):
    ptr = cute.make_ptr(dtype, payload + offset, cute.AddressSpace.gmem, assumed_align=256)
    return cute.make_tensor(ptr, cute.make_layout(shape, stride=strides))


# ---------------------------------------------------------------------------------------------- packed THD entry views
@cute.jit
def thd_stats_view(ptr, t_q_phys, heads: cutlass.Constexpr[int], head_stride, token_major: cutlass.Constexpr[bool]):
    """Packed FP32 Stats: token-major ``[T, H]`` or head-major ``[1, H, head_stride]``."""
    if cutlass.const_expr(token_major):
        return cute.make_tensor(ptr, cute.make_layout((t_q_phys, heads), stride=(heads, 1)))
    return cute.make_tensor(ptr, cute.make_layout((1, heads, head_stride), stride=(heads * head_stride, head_stride, 1)))


@cute.jit
def thd_carve(workspace, batch: cutlass.Constexpr[int], heads: cutlass.Constexpr[int], t_q, dq_width: cutlass.Constexpr[int]):
    """``(dq_accum, delta, meta, origins, maps)`` of the ``d128_thd_contract`` carve; ``dq_accum`` is None at ``dq_width`` 0."""
    payload = (workspace + cutlass.Int64(255)) & cutlass.Int64(-256)
    rounded, delta_off, meta_off, origins_off, maps_off, _ = workspace_offsets(batch, heads, t_q, dq_width)
    dq_accum = None
    if cutlass.const_expr(dq_width > 0):
        dq_accum = _scratch(
            payload, cutlass.Int64(0), cutlass.Float32, (1, rounded, heads, dq_width), (rounded * heads * dq_width, heads * dq_width, dq_width, 1)
        )
    delta = _scratch(payload, delta_off, cutlass.Float32, (1, heads, rounded), (heads * rounded, rounded, 1))
    meta = _scratch(payload, meta_off, cutlass.Int32, (THD_WORK_META_WORDS(batch),), (1,))
    origins = _scratch(payload, origins_off, cutlass.Int64, (len(ORIGIN_PORTS), batch), (batch, 1))
    maps = _scratch(payload, maps_off, cutlass.Int64, (MAPS_PER_SEQUENCE * batch * 16,), (1,))
    return dq_accum, delta, meta, origins, maps


@cute.jit
def thd_lengths(q_lens_ptr, kv_lens_ptr, ro_ptrs, batch: cutlass.Constexpr[int]):
    """``(q_lens, kv_lens, ro)``: the two length views (``B`` lengths or a ``B+1`` prefix) and the nine optional origin views."""
    q_lens = cute.make_tensor(q_lens_ptr, cute.make_layout((batch + 1,), stride=(1,)))
    kv_lens = cute.make_tensor(kv_lens_ptr, cute.make_layout((batch + 1,), stride=(1,)))
    ro = tuple(cute.make_tensor(ptr, cute.make_layout((batch + 1,), stride=(1,))) if cutlass.const_expr(ptr is not None) else None for ptr in ro_ptrs)
    return q_lens, kv_lens, ro
