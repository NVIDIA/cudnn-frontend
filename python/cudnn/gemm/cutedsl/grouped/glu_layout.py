# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GLU branch layout contracts and zero-copy CuTe views.

These views change addresses, not storage. ``gate_then_up`` is the persistent
parameter/checkpoint layout; ``interleaved_32`` is the existing MMA/epilogue order.
"""

import cutlass
import cutlass.cute as cute
from cutlass.cutlass_dsl import dsl_user_op
from cutlass._mlir.dialects import llvm


@dsl_user_op
def release_sfb_shared(*, loc=None, ip=None):
    """Publish local SFB stores before a relaxed remote barrier arrival.

    The handoff contains shared-memory scale data only. PTX permits a
    shared-restricted release fence followed by a relaxed cluster arrival;
    the consumer pairs this with an acquire at cluster scope. Restricting the
    fence avoids ordering unrelated global-memory work from the GEMM pipeline.
    """
    llvm.inline_asm(
        None,
        [],
        "fence.release.sync_restrict::shared::cta.cluster;",
        "~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def wait_sfb_cluster(ptr, phase, *, loc=None, ip=None):
    """Acquire the peer CTA's shared-only release, including across stage wraps."""
    llvm.inline_asm(
        None,
        [cutlass.Int32(ptr.toint()).ir_value(loc=loc, ip=ip), cutlass.Int32(phase).ir_value(loc=loc, ip=ip)],
        "{ .reg .pred done; WAIT: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 done, [$0], $1, 10000000; @!done bra WAIT; }",
        "r,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


GLU_LAYOUTS = ("interleaved_32", "gate_then_up")


def validate_glu_layout(glu_layout: str) -> str:
    if glu_layout not in GLU_LAYOUTS:
        raise ValueError(f"glu_layout must be one of {GLU_LAYOUTS}, got {glu_layout!r}")
    return glu_layout


@cute.jit
def interleaved_glu_view(tensor: cute.Tensor, axis: cutlass.Constexpr, block_size: cutlass.Constexpr = 32):
    """View a flat canonical branch axis in paired ``block_size`` chunks.

    Logical ``r + block_size*p + 2*block_size*q`` addresses canonical
    ``r + (N/2)*p + block_size*q``. The caller validates N divisibility.
    """
    extent = tensor.shape[axis]
    stride = tensor.stride[axis]
    shape = tuple((block_size, 2, extent // (2 * block_size)) if i == axis else tensor.shape[i] for i in range(cute.rank(tensor)))
    strides = tuple((stride, (extent // 2) * stride, block_size * stride) if i == axis else tensor.stride[i] for i in range(cute.rank(tensor)))
    return cute.make_tensor(tensor.iterator, cute.make_layout(shape, stride=strides))


@cute.jit
def paired_glu_sfb_view(tensor: cute.Tensor):
    """Pair whole canonical F8_128x4 scale atoms for one 256-column tile.

    TMA cannot gather the 4-byte quarters needed by interleave32. Load one
    gate128/up128 pair and let the consumer rearrange those quarters in SMEM.
    This view preserves all 16-byte contiguous pieces required by TMA.
    """
    rest_n = tensor.shape[0][1]
    rest_stride = tensor.stride[0][1]
    return cute.make_tensor(
        tensor.iterator,
        cute.make_layout(
            ((tensor.shape[0][0], (2, rest_n // 2)), tensor.shape[1], tensor.shape[2]),
            stride=((tensor.stride[0][0], ((rest_n // 2) * rest_stride, rest_stride)), tensor.stride[1], tensor.stride[2]),
        ),
    )


@cute.jit
def interleave_sfb_in_place(
    sSFB: cute.Tensor,
    stage: cutlass.Int32,
    lane: cutlass.Int32,
    tile_k: cutlass.Constexpr,
    sf_vec_size: cutlass.Constexpr,
    num_stages: cutlass.Constexpr,
    vectorized: cutlass.Constexpr = False,
):
    """Pair scale quarters after TMA, before the existing SMEM->TMEM copy.

    Each lane owns one of the 32 rows in both 128-row atoms and loads all
    eight 4-byte quarters before overwriting any. The transform is entirely
    within a lane. ``tile_atom_to_shape_SF`` orders K atoms before N atoms.
    """
    k_atoms = tile_k // (4 * sf_vec_size)
    words = cute.make_tensor(
        cute.recast_ptr(sSFB.iterator, dtype=cutlass.Uint32),
        cute.make_layout(
            (32, 4, 2, k_atoms, num_stages),
            stride=(4, 1, 128 * k_atoms, 128, 256 * k_atoms),
        ),
    )
    if cutlass.const_expr(vectorized):
        copy_atom = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), cutlass.Uint32, num_bits_per_copy=128)
        values = cute.make_rmem_tensor((4, 2), cutlass.Uint32)
        paired_values = cute.make_rmem_tensor((4, 2), cutlass.Uint32)
        for k_atom in cutlass.range_constexpr(k_atoms):
            for branch in cutlass.range_constexpr(2):
                cute.copy_atom_call(copy_atom, words[(lane, None, branch, k_atom, stage)], values[(None, branch)])
            for quarter in cutlass.range_constexpr(4):
                for branch in cutlass.range_constexpr(2):
                    paired = 2 * quarter + branch
                    paired_values[(paired % 4, paired // 4)] = values[(quarter, branch)]
            for branch in cutlass.range_constexpr(2):
                cute.copy_atom_call(copy_atom, paired_values[(None, branch)], words[(lane, None, branch, k_atom, stage)])
        cute.arch.fence_proxy("async.shared", space="cta")
        cute.arch.sync_warp()
    else:
        values = cute.make_rmem_tensor((8,), cutlass.Uint32)
        for k_atom in cutlass.range_constexpr(k_atoms):
            for branch in cutlass.range_constexpr(2):
                for quarter in cutlass.range_constexpr(4):
                    values[branch * 4 + quarter] = words[(lane, quarter, branch, k_atom, stage)]
            for quarter in cutlass.range_constexpr(4):
                for branch in cutlass.range_constexpr(2):
                    paired = 2 * quarter + branch
                    words[(lane, paired % 4, paired // 4, k_atom, stage)] = values[branch * 4 + quarter]
        cute.arch.sync_warp()
        cute.arch.fence_proxy("async.shared", space="cta")
