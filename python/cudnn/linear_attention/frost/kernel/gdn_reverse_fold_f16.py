# SPDX-License-Identifier: Apache-2.0
# Optimized with ADAPT (https://gitlab-master.nvidia.com/gkwasniewski/adapt)
"""Compose zero-seeded reverse GDN pieces with single-term BF16 products."""

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass.tensor_utils import LayoutEnum
from cutlass.utils import SmemAllocator, hopper_helpers

WIDTH = 128
ROWS = 16
MMA_ROWS = 16
THREADS = 256


@cute.jit
def prefetch_transition(atom: cute.CopyAtom, matrices: cute.Tensor, target: cute.Tensor, piece: cutlass.Int32, head: cutlass.Int32, barrier: cute.Pointer):
    tile = cute.local_tile(matrices, (WIDTH, WIDTH), (0, 0, head, piece))
    smem, gmem = cute.nvgpu.cpasync.tma_partition(atom, 0, cute.make_layout(1), cute.group_modes(target, 0, 2), cute.group_modes(tile, 0, 2))
    with cute.arch.elect_one():
        cute.arch.mbarrier_arrive_and_expect_tx(barrier, WIDTH * WIDTH * 2)
    cute.copy(atom, gmem, smem, tma_bar_ptr=barrier)


@cute.jit
def launch_fold(
    state_h: cute.Tensor,
    state_m: cute.Tensor,
    main_rows: cute.Tensor,
    final_state: cute.Tensor,
    num_seqs: cutlass.Int32,
    heads: cutlass.Int32,
    first_head: cutlass.Int32,
    stream: cuda.CUstream,
):
    row_warps = ROWS // MMA_ROWS
    mma = cute.make_tiled_mma(
        cute.nvgpu.warp.MmaF16BF16Op(cutlass.BFloat16, cutlass.Float32, (MMA_ROWS, 8, 16)),
        cute.make_layout((row_warps, THREADS // (32 * row_warps), 1)),
    )
    matrices = cute.make_tensor(
        state_m.iterator,
        cute.make_layout(
            (WIDTH, WIDTH, heads, state_m.shape[0]),
            stride=(cute.assume(state_m.stride[2], divby=8), 1, cute.assume(state_m.stride[1], divby=8), cute.assume(state_m.stride[0], divby=8)),
        ),
    )
    shared_layout = cute.slice_(
        hopper_helpers.make_smem_layout_b(LayoutEnum.ROW_MAJOR, (ROWS, WIDTH, WIDTH), cutlass.BFloat16, 2),
        (None, None, 0),
    )
    atom, tma_matrices = cute.nvgpu.cpasync.make_tiled_tma_atom(
        cute.nvgpu.cpasync.CopyBulkTensorTileG2SOp(),
        matrices,
        shared_layout,
        (WIDTH, WIDTH),
    )
    fold_pieces(state_h, atom, tma_matrices, main_rows, final_state, heads, first_head, mma).launch(
        grid=(num_seqs * heads - first_head, WIDTH // ROWS, 1),
        block=(THREADS, 1, 1),
        stream=stream,
    )


@cute.kernel
def fold_pieces(
    state_h: cute.Tensor,
    atom: cute.CopyAtom,
    tma_matrices: cute.Tensor,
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
    b_layout = hopper_helpers.make_smem_layout_b(LayoutEnum.ROW_MAJOR, (ROWS, WIDTH, WIDTH), cutlass.BFloat16, 2)
    sh_a_hi = smem.allocate_tensor(cutlass.BFloat16, a_layout, 128)
    sh_b_hi = smem.allocate_tensor(cutlass.BFloat16, b_layout.outer, 1024, b_layout.inner)

    thread_mma = mma.get_slice(thread)
    coords = thread_mma.partition_C(cute.make_identity_tensor((ROWS, WIDTH)))
    carry = mma.make_fragment_C(mma.partition_shape_C((ROWS, WIDTH)))
    carry.fill(0.0)

    atom_a = cute.make_copy_atom(cute.nvgpu.warp.LdMatrix8x8x16bOp(False, 4), cutlass.BFloat16)
    atom_b = cute.make_copy_atom(cute.nvgpu.warp.LdMatrix8x8x16bOp(False, 4), cutlass.BFloat16)
    copy_a = cute.make_tiled_copy_A(atom_a, mma)
    copy_b = cute.make_tiled_copy_B(atom_b, mma)
    thread_a = copy_a.get_slice(thread)
    thread_b = copy_b.get_slice(thread)
    sa_hi = thread_a.partition_S(sh_a_hi)
    a_shape = thread_mma.partition_A(sh_a_hi)[None, None, 0].shape
    b_shape = thread_mma.partition_B(sh_b_hi[None, None, 0])[None, None, 0].shape
    a_hi = mma.make_fragment_A((a_shape[0], a_shape[1], 1))
    b_hi = mma.make_fragment_B((b_shape[0], b_shape[1], 1))
    da_hi = thread_a.retile(a_hi)
    db_hi = thread_b.retile(b_hi)
    barriers = smem.allocate_array(cutlass.Int64, 2)
    if thread == 0:
        cute.arch.mbarrier_init(barriers, 1)
        cute.arch.mbarrier_init(barriers + 1, 1)
        cute.arch.mbarrier_init_fence()
    cute.arch.sync_threads()

    if first < end:
        for index in cutlass.range_constexpr(cute.size(carry)):
            row, col = coords[index]
            carry[index] = state_h[end - 1, head, row_base + row, col]

    stage = cutlass.Int32(0)
    if thread // 32 == 0:
        if first + 1 < end:
            prefetch_transition(atom, tma_matrices, sh_b_hi[None, None, 0], end - 2, head, barriers)
        if first + 2 < end:
            prefetch_transition(atom, tma_matrices, sh_b_hi[None, None, 1], end - 3, head, barriers + 1)
    for step in range(1, end - first):
        piece = end - 1 - step
        for index in cutlass.range_constexpr(cute.size(carry)):
            value = carry[index]
            high = value.to(cutlass.BFloat16)
            sh_a_hi[coords[index]] = high

        cute.arch.mbarrier_wait(barriers + stage, (step - 1) // 2 % 2)
        cute.arch.sync_threads()

        sb_hi = thread_b.partition_S(sh_b_hi[None, None, stage])
        carry.fill(0.0)
        for depth in cutlass.range_constexpr(WIDTH // 16):
            cute.copy(copy_a, sa_hi[None, None, depth], da_hi[None, None, 0])
            cute.copy(copy_b, sb_hi[None, None, depth], db_hi[None, None, 0])
            cute.gemm(mma, carry, a_hi[None, None, 0], b_hi[None, None, 0], carry)
        for index in cutlass.range_constexpr(cute.size(carry)):
            row, col = coords[index]
            carry[index] = carry[index] + state_h[piece, head, row_base + row, col]
        cute.arch.sync_threads()
        if thread // 32 == 0 and piece > first + 1:
            prefetch_transition(atom, tma_matrices, sh_b_hi[None, None, stage], piece - 2, head, barriers + stage)
        stage = 1 - stage

    for index in cutlass.range_constexpr(cute.size(carry)):
        row, col = coords[index]
        final_state[seq, head, row_base + row, col] = carry[index]
