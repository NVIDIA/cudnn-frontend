# SPDX-License-Identifier: Apache-2.0
# Optimized with ADAPT (https://gitlab-master.nvidia.com/gkwasniewski/adapt)
"""Compose zero-seeded forward affine GDN pieces in FP32."""

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass.utils import SmemAllocator

WIDTH = 128
ROWS = 16
MMA_ROWS = 16
THREADS = 128
VECTOR = 4
ASYNC_VECTOR = 8


@cute.jit
def packed_transition(state_m: cute.Tensor, slots: cutlass.Int32, heads: cutlass.Int32):
    return cute.make_tensor(
        cute.recast_ptr(state_m.iterator, dtype=cutlass.BFloat16),
        cute.make_layout(
            (slots, heads, WIDTH, 2 * WIDTH),
            stride=(2 * heads * WIDTH * WIDTH, 2 * WIDTH * WIDTH, 2 * WIDTH, 1),
        ),
    )


@cute.jit
def transition_vector(address: cute.Pointer):
    # The caller validates the aligned workspace base and the packed row pitch.
    pointer = cute.make_ptr(cutlass.BFloat16, address.toint(), cute.AddressSpace.gmem, assumed_align=16)
    return cute.make_tensor(pointer, cute.make_layout((ASYNC_VECTOR, 1), stride=(1, ASYNC_VECTOR)))


@cute.jit
def prefetch_transition(matrix: cute.Tensor, high: cute.Tensor, low: cute.Tensor, thread: cutlass.Int32, copy_atom: cute.CopyAtom):
    for item in cutlass.range_constexpr(WIDTH * WIDTH // (THREADS * ASYNC_VECTOR)):
        offset = (thread + item * THREADS) * ASYNC_VECTOR
        row = offset // WIDTH
        col = offset % WIDTH
        tile_coord = (col // ASYNC_VECTOR, row)
        high_address = matrix.iterator + row * (2 * WIDTH) + col
        cute.copy(copy_atom, transition_vector(high_address), cute.local_tile(high, (ASYNC_VECTOR, 1), tile_coord))
        cute.copy(copy_atom, transition_vector(high_address + WIDTH), cute.local_tile(low, (ASYNC_VECTOR, 1), tile_coord))
    cute.arch.cp_async_commit_group()


@cute.jit
def launch_fold(
    state_h: cute.Tensor,
    state_m: cute.Tensor,
    main_rows: cute.Tensor,
    final_state: cute.Tensor,
    num_seqs: cutlass.Int32,
    heads: cutlass.Int32,
    slots: cutlass.Int32,
    first_head: cutlass.Int32,
    stream: cuda.CUstream,
):
    row_warps = ROWS // MMA_ROWS
    mma = cute.make_tiled_mma(
        cute.nvgpu.warp.MmaF16BF16Op(cutlass.BFloat16, cutlass.Float32, (MMA_ROWS, 8, 16)),
        cute.make_layout((row_warps, THREADS // (32 * row_warps), 1)),
    )
    fold_pieces(state_h, packed_transition(state_m, slots, heads), main_rows, final_state, heads, first_head, mma).launch(
        grid=(num_seqs * heads - first_head, WIDTH // ROWS, 1),
        block=(THREADS, 1, 1),
        stream=stream,
    )


@cute.kernel
def fold_pieces(
    state_h: cute.Tensor,
    packed_m: cute.Tensor,
    main_rows: cute.Tensor,
    final_state: cute.Tensor,
    heads: cutlass.Int32,
    first_head: cutlass.Int32,
    mma: cute.TiledMma,
):
    head_tile, tile, _ = cute.arch.block_idx()
    sequence_head = head_tile + first_head
    seq = sequence_head // heads
    head = sequence_head % heads
    thread, _, _ = cute.arch.thread_idx()
    row_base = tile * ROWS
    first = main_rows[seq] // heads
    end = main_rows[seq + 1] // heads

    smem = SmemAllocator()
    swizzle = cute.make_swizzle(3, 3, 3)
    a_layout = cute.make_composed_layout(swizzle, 0, cute.make_layout((ROWS, WIDTH), stride=(WIDTH, 1)))
    b_layout = cute.make_composed_layout(swizzle, 0, cute.make_layout((WIDTH, WIDTH, 2), stride=(1, WIDTH, WIDTH * WIDTH)))
    sh_a_hi = smem.allocate_tensor(cutlass.BFloat16, a_layout, 128)
    sh_a_lo = smem.allocate_tensor(cutlass.BFloat16, a_layout, 128)
    sh_b_hi = smem.allocate_tensor(cutlass.BFloat16, b_layout, 128)
    sh_b_lo = smem.allocate_tensor(cutlass.BFloat16, b_layout, 128)

    thread_mma = mma.get_slice(thread)
    coords = thread_mma.partition_C(cute.make_identity_tensor((ROWS, WIDTH)))
    carry = mma.make_fragment_C(mma.partition_shape_C((ROWS, WIDTH)))
    carry.fill(0.0)

    atom_a = cute.make_copy_atom(cute.nvgpu.warp.LdMatrix8x8x16bOp(False, 4), cutlass.BFloat16)
    atom_b = cute.make_copy_atom(cute.nvgpu.warp.LdMatrix8x8x16bOp(True, 4), cutlass.BFloat16)
    copy_a = cute.make_tiled_copy_A(atom_a, mma)
    copy_b = cute.make_tiled_copy_B(atom_b, mma)
    thread_a = copy_a.get_slice(thread)
    thread_b = copy_b.get_slice(thread)
    sa_hi = thread_a.partition_S(sh_a_hi)
    sa_lo = thread_a.partition_S(sh_a_lo)
    a_shape = thread_mma.partition_A(sh_a_hi)[None, None, 0].shape
    b_shape = thread_mma.partition_B(sh_b_hi[None, None, 0])[None, None, 0].shape
    a_hi = mma.make_fragment_A((a_shape[0], a_shape[1], 1))
    a_lo = mma.make_fragment_A((a_shape[0], a_shape[1], 1))
    b_hi = mma.make_fragment_B((b_shape[0], b_shape[1], 1))
    b_lo = mma.make_fragment_B((b_shape[0], b_shape[1], 1))
    da_hi = thread_a.retile(a_hi)
    da_lo = thread_a.retile(a_lo)
    db_hi = thread_b.retile(b_hi)
    db_lo = thread_b.retile(b_lo)
    copy_transition = cute.make_copy_atom(cute.nvgpu.cpasync.CopyG2SOp(), cutlass.BFloat16, num_bits_per_copy=128)

    if first < end:
        for index in cutlass.range_constexpr(cute.size(carry)):
            row, col = coords[index]
            carry[index] = state_h[first, head, row_base + row, col]

    stage = cutlass.Int32(0)
    if first + 1 < end:
        prefetch_transition(packed_m[first + 1, head, None, None], sh_b_hi[None, None, 0], sh_b_lo[None, None, 0], thread, copy_transition)
    for piece in range(first + 1, end):
        for index in cutlass.range_constexpr(cute.size(carry)):
            value = carry[index]
            high = value.to(cutlass.BFloat16)
            sh_a_hi[coords[index]] = high
            sh_a_lo[coords[index]] = (value - high.to(cutlass.Float32)).to(cutlass.BFloat16)

        cute.arch.cp_async_wait_group(0)
        cute.arch.sync_threads()

        next_stage = 1 - stage
        if piece + 1 < end:
            prefetch_transition(
                packed_m[piece + 1, head, None, None], sh_b_hi[None, None, next_stage], sh_b_lo[None, None, next_stage], thread, copy_transition
            )
        sb_hi = thread_b.partition_S(sh_b_hi[None, None, stage])
        sb_lo = thread_b.partition_S(sh_b_lo[None, None, stage])
        carry.fill(0.0)
        for depth in cutlass.range_constexpr(WIDTH // 16):
            cute.copy(copy_a, sa_hi[None, None, depth], da_hi[None, None, 0])
            cute.copy(copy_a, sa_lo[None, None, depth], da_lo[None, None, 0])
            cute.copy(copy_b, sb_hi[None, None, depth], db_hi[None, None, 0])
            cute.copy(copy_b, sb_lo[None, None, depth], db_lo[None, None, 0])
            cute.gemm(mma, carry, a_hi[None, None, 0], b_lo[None, None, 0], carry)
            cute.gemm(mma, carry, a_lo[None, None, 0], b_hi[None, None, 0], carry)
            cute.gemm(mma, carry, a_hi[None, None, 0], b_hi[None, None, 0], carry)
        for index in cutlass.range_constexpr(cute.size(carry)):
            row, col = coords[index]
            carry[index] = carry[index] + state_h[piece, head, row_base + row, col]
        cute.arch.sync_threads()
        stage = next_stage

    for index in cutlass.range_constexpr(cute.size(carry)):
        row, col = coords[index]
        final_state[seq, head, row_base + row, col] = carry[index]
