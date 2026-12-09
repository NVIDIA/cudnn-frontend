# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Q/K row L2 normalization helper for GDN.  The main kernels consume the
normalized workspace copies through their usual descriptors.

Normalize every d-element q/k row (d in {64, 128}) into compact io-dtype
workspace buffers and, when the caller carves slots for them, store the fp32
inverse norms.  Only the bprop needs the norms, for the projection through the
normalize Jacobian in its dQ/dK epilogues; the prefill and the summaries pass
no slots and the store compiles out.

The additive epsilon of ``y = x * rsqrt(sum(x * x) + eps)`` is a launch
argument (``L2_NORM_EPS`` unless the graph sets ``qk_l2norm_eps``), never a
compile key: a plan of another epsilon reuses the compiled kernel.  The bprop
projects through ``dx = inv * (dy - y * (y . dy))``, which reads the stored
``inv`` and ``y`` alone, so the epsilon reaches the gradients through this
kernel and nowhere else.
"""

from typing import NamedTuple

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass.cute.runtime import from_dlpack

from cudnn.frost.device import current_device
from cudnn.frost.tile_dsl.pointwise import L2_NORM_EPS, f16x2_to_f32, fmul2, fp32_to_fp16, l2norm_inv, lane_group_sum
from cudnn.frost.tile_dsl.barrier import wait_on_dependent_grids
from cudnn.frost.tile_dsl.tma import ld_global_v4, st_global, st_global_v4

from .thd import expanded_view
from cudnn.frost.pdl import graph_pdl_default

USE_PDL = graph_pdl_default()

THREADS_PER_CTA = 512
FWD_LANES = 4
FWD_ROWS_PER_GROUP = 1


@cute.kernel
def frost_l2norm_qk(
    mQ: cute.Tensor,
    mK: cute.Tensor,
    mQn: cute.Tensor,
    mKn: cute.Tensor,
    mInvQ: cute.Tensor | None,
    mInvK: cute.Tensor | None,
    n_q_rows: cutlass.Int32,
    n_rows: cutlass.Int32,
    h_q: cutlass.Int32,
    h_k: cutlass.Int32,
    eps: cutlass.Float32,
    d: cutlass.Constexpr[int],
    expand_num: cutlass.Constexpr[int],
    expand_phase: cutlass.Constexpr[int],
    expand_fill: cutlass.Constexpr[bool],
    k_slots: cutlass.Constexpr[int],
) -> None:
    """Grid over all q rows then all k rows, FWD_LANES lanes x (d // FWD_LANES)
    elements per row, FWD_ROWS_PER_GROUP consecutive rows per lane group: fp32 sums
    of squares, rsqrt with the additive epsilon ``eps``, normalized rows to the
    compact io workspace, inverse norms to their fp32 slots when the slots are
    given.  Accesses are
    indexed chunk-major, so the lanes of one access cover a contiguous span of
    the row.  Tail rows clamp their loads and skip stores."""
    if cutlass.const_expr(USE_PDL):
        wait_on_dependent_grids()
    vec_chunks = cutlass.const_expr(d // (FWD_LANES * 8))
    bid = cute.arch.block_idx()
    tidx = cutlass.Int32(cute.arch.thread_idx()[0])
    grp = tidx // cutlass.Int32(FWD_LANES)
    lane_idx = tidx % cutlass.Int32(FWD_LANES)
    row0 = (cutlass.Int32(bid[0]) * cutlass.Int32(THREADS_PER_CTA // FWD_LANES) + grp) * cutlass.Int32(FWD_ROWS_PER_GROUP)
    rows = []
    workspace_addrs = []
    nrm_addrs = []
    vals = []
    for r in cutlass.range_constexpr(FWD_ROWS_PER_GROUP):
        row = row0 + cutlass.Int32(r)
        row_r = row if row < n_rows else n_rows - cutlass.Int32(1)
        src_addr = cutlass.Int64(0)
        workspace_addr = cutlass.Int64(0)
        nrm_addr = cutlass.Int64(0)
        on_phase = cutlass.Boolean(True)
        if row_r < n_q_rows:
            if cutlass.const_expr(expand_fill):
                expanded_row = row_r // h_q
                h = row_r % h_q
                t = expanded_row // cutlass.Int32(expand_num)
                on_phase = expanded_row - t * cutlass.Int32(expand_num) == cutlass.Int32(expand_phase)
                out_row = cutlass.Int64(row_r)
            else:
                t = row_r // h_q
                h = row_r % h_q
                if cutlass.const_expr(expand_num > 1):
                    out_row = (t * cutlass.Int64(expand_num) + cutlass.Int64(expand_phase)) * cutlass.Int64(h_q) + cutlass.Int64(h)
                else:
                    out_row = cutlass.Int64(row_r)
            src_elements = t * cutlass.Int64(mQ.stride[0]) + h * cutlass.Int64(mQ.stride[1])
            src_addr = mQ.iterator.toint() + src_elements * cutlass.Int64(2)
            workspace_addr = mQn.iterator.toint() + out_row * cutlass.Int64(d) * cutlass.Int64(2)
            if cutlass.const_expr(mInvQ is not None):
                nrm_addr = mInvQ.iterator.toint() + out_row * cutlass.Int64(4)
        else:
            k_row = row_r - n_q_rows
            t = k_row // h_k
            h = k_row % h_k
            if cutlass.const_expr(k_slots == 1):
                tok = t
                slot = cutlass.Int32(0)
            else:
                tok = t // cutlass.Int32(k_slots)
                slot = t - tok * cutlass.Int32(k_slots)
            src_elements = tok * cutlass.Int64(mK.stride[0]) + slot * cutlass.Int64(mK.stride[1]) + h * cutlass.Int64(mK.stride[2])
            src_addr = mK.iterator.toint() + src_elements * cutlass.Int64(2)
            workspace_addr = mKn.iterator.toint() + cutlass.Int64(k_row) * cutlass.Int64(d) * cutlass.Int64(2)
            if cutlass.const_expr(mInvK is not None):
                nrm_addr = mInvK.iterator.toint() + cutlass.Int64(k_row) * cutlass.Int64(4)
        chunks = []
        for c in cutlass.range_constexpr(vec_chunks):
            voff = (cutlass.Int32(c) * cutlass.Int32(FWD_LANES) + lane_idx) * cutlass.Int32(16)
            packed = [cutlass.Int32(0)] * 4
            if on_phase:
                packed = list(ld_global_v4(src_addr + voff.to(cutlass.Int64), cutlass.Int32))
            pairs = [f16x2_to_f32(w, dtype=mQ.element_type) for w in packed]
            chunks.append(tuple(v for pair in pairs for v in pair))
        rows.append(row)
        workspace_addrs.append(workspace_addr)
        nrm_addrs.append(nrm_addr)
        vals.append(chunks)
    for r in cutlass.range_constexpr(FWD_ROWS_PER_GROUP):
        acc = cutlass.Float32(0.0)
        for c in cutlass.range_constexpr(vec_chunks):
            v = vals[r][c]
            acc = acc + (((v[0] * v[0] + v[1] * v[1]) + (v[2] * v[2] + v[3] * v[3])) + ((v[4] * v[4] + v[5] * v[5]) + (v[6] * v[6] + v[7] * v[7])))
        inv = l2norm_inv(lane_group_sum(acc, FWD_LANES), eps)
        if rows[r] < n_rows:
            for c in cutlass.range_constexpr(vec_chunks):
                voff = (cutlass.Int32(c) * cutlass.Int32(FWD_LANES) + lane_idx) * cutlass.Int32(16)
                f = vals[r][c]
                scaled = [fmul2(f[i], f[i + 1], inv, inv) for i in range(0, len(f), 2)]
                packed = [fp32_to_fp16(lo, hi, dtype=mQ.element_type) for lo, hi in scaled]
                st_global_v4(workspace_addrs[r] + voff.to(cutlass.Int64), packed, cutlass.Int32)
            if cutlass.const_expr(mInvK is not None):
                if lane_idx == cutlass.Int32(0):
                    st_global(nrm_addrs[r], inv, cutlass.Float32)


@cute.jit
def l2norm_qk_launch(
    q: cute.Tensor,
    k: cute.Tensor,
    q_n: cute.Tensor,
    k_n: cute.Tensor,
    inv_q: cute.Tensor | None,
    inv_k: cute.Tensor | None,
    n_q_rows: cutlass.Int32,
    n_rows: cutlass.Int32,
    h_q: cutlass.Int32,
    h_k: cutlass.Int32,
    n_blocks: cutlass.Int32,
    d: cutlass.Constexpr[int],
    expand_num: cutlass.Constexpr[int],
    expand_phase: cutlass.Constexpr[int],
    expand_fill: cutlass.Constexpr[bool],
    k_slots: cutlass.Constexpr[int],
    k_expand_num: cutlass.Constexpr[int],
    stream: cuda.CUstream,
    eps: cutlass.Float32,
):
    k = expanded_view(k, k_slots, k_expand_num)
    frost_l2norm_qk(q, k, q_n, k_n, inv_q, inv_k, n_q_rows, n_rows, h_q, h_k, eps, d, expand_num, expand_phase, expand_fill, k_slots).launch(
        grid=(n_blocks, 1, 1), block=(THREADS_PER_CTA, 1, 1), stream=stream, use_pdl=USE_PDL
    )


compiled_cache = {}


class L2NormQkRecipe(NamedTuple):
    """Build-time facts of one q/k normalize launch.  Produced by
    :func:`build_l2norm_qk`."""

    compiled: object
    n_q_rows: int
    n_rows: int
    h_q: int
    h_k: int
    n_blocks: int


def run_l2norm_qk(r, q, k, q_n, k_n, inv_q, inv_k, stream, eps=L2_NORM_EPS) -> None:
    """The lowered normalize launch: no validation, no key build.  ``eps`` is the launch's additive epsilon."""
    r.compiled(q, k, q_n, k_n, inv_q, inv_k, r.n_q_rows, r.n_rows, r.h_q, r.h_k, r.n_blocks, cuda.CUstream(int(stream)), float(eps))


def build_l2norm_qk(
    q, k, q_n, k_n, inv_q, inv_k, *, expand_num=1, expand_phase=0, expand_fill=False, skip_q=False, skip_k=False, k_slots=1, stream, eps=L2_NORM_EPS
) -> L2NormQkRecipe:
    """Compile (cached), run once, and bake the q/k normalize: rows into the
    compact io workspace copies, fp32 inverse norms to their slots.  ``inv_q``
    and ``inv_k`` are given together or both None; with None the norms are not
    stored and no fp32 slots exist (the prefill and the summaries), since only
    the bprop projects through the normalize Jacobian.  Sources
    are read through their own strides; ``expand_num > 1`` writes the q rows
    onto sub-token ``expand_phase`` of the expanded workspace, leaving the
    off-phase rows untouched.  ``expand_fill`` instead walks every expanded q
    row and normalizes a zero row on the off-phase ones, so q_n and inv_q come
    out fully written on the expanded timeline.  ``skip_q`` walks the k rows
    alone (the state summaries take no q); q is then never read, but the
    compiled signature still carries ``q_n``'s rank and dtype in its place, so
    :func:`run_l2norm_qk` must be handed ``q_n`` (or ``k_n``) as ``q`` as
    well, never the k source.  ``k_slots`` is :func:`common.host.family_slots` of ``k``: 1 for uniform rows
    (expanded ``[rows, HK, K]`` or a dense token-major view), else the token-major ``[token, k_slots, HK, K]`` with its
    own strides; a rank-4 ``k`` carries its rows per token (``num_householder``) as the slot extent, which the view takes
    its row stride from (the ``expand_num`` here is the q-row expansion alone); ``k_n`` is always the dense expanded copy.
    ``skip_k`` walks the q rows alone (the k rows were normalized by the summary and handed over as ``k_n``, which is then
    never written).  ``eps`` is the additive epsilon of the first run; it is a launch argument and absent from the key, so
    :func:`run_l2norm_qk` may replay the recipe at any other."""
    assert (inv_q is None) == (inv_k is None), "inv_q and inv_k are given together or both None"
    if skip_q:
        q = q_n
    total, h_q, d = (int(s_) for s_ in q.shape)
    h_k, d_k = int(k.shape[-2]), int(k.shape[-1])
    total_k = int(k.shape[0]) * (int(k.shape[1]) if len(k.shape) == 4 else 1)
    ROWS = (THREADS_PER_CTA // FWD_LANES) * FWD_ROWS_PER_GROUP
    n_q_rows = 0 if skip_q else total * h_q * (int(expand_num) if expand_fill else 1)
    n_rows = n_q_rows + (0 if skip_k else total_k * h_k)
    args = (n_q_rows, n_rows, h_q, h_k, (n_rows + ROWS - 1) // ROWS)
    cu_stream = cuda.CUstream(int(stream))
    k_expand_num = int(k.shape[1]) if len(k.shape) == 4 else 1
    key = (
        "fwd",
        str(q.dtype),
        int(expand_num),
        int(expand_phase),
        bool(expand_fill),
        inv_k is not None,
        d,
        current_device(),
        int(k_slots),
        len(k.shape),
        k_expand_num,
    )
    if key not in compiled_cache:
        tensors = (q, k, q_n, k_n, inv_q, inv_k)
        compiled_cache[key] = cute.compile(
            l2norm_qk_launch,
            *(
                from_dlpack(t, assumed_align=16).mark_layout_dynamic(leading_dim=lead) if t is not None else None
                for t, lead in zip(tensors, (2, len(k.shape) - 1, 2, 2, 1, 1))
            ),
            *(cutlass.Int32(a) for a in args),
            d,
            int(expand_num),
            int(expand_phase),
            bool(expand_fill),
            int(k_slots),
            k_expand_num,
            cu_stream,
            float(eps),
            options="--enable-tvm-ffi",
        )
    r = L2NormQkRecipe(compiled_cache[key], *args)
    run_l2norm_qk(r, q, k, q_n, k_n, inv_q, inv_k, stream, eps)
    return r


frost_l2norm_qk.set_name_prefix("cudnn", remove_cutlass_symbol=False)
