# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
#
# Adapted for cuDNN Frontend from FlashInfer's
# flashinfer/gemm/batch_invariant/blocks/operands.py (e2d163fb3d46).
"""CuTe operand layouts, pipeline storage and TMA descriptors for dense tensor-core GEMMs."""

from __future__ import annotations

from typing import Optional, Tuple

import cutlass
import cutlass.cute as cute
import cutlass.utils as utils

from cutlass.cute.nvgpu import cpasync, tcgen05

from .._knobs import Knobs
from .arithmetic import MMA_K_BLOCKS

ACC_DTYPE = cutlass.Float32
IN_DT = {
    "bf16": cutlass.BFloat16,
    "tf32": cutlass.TFloat32,  # FP32 storage: the kernel views the fp32 operands as TF32
    "e4m3": cutlass.Float8E4M3FN,
    "e5m2": cutlass.Float8E5M2,
    "mxfp8": cutlass.Float8E4M3FN,  # the block-scaled classes: e4m3 elements, UE8M0 scales per 32 (blocks/blockscaled.py)
    "mxfp8_k64": cutlass.Float8E4M3FN,
    "nvfp4": cutlass.Float4E2M1FN,  # e2m1 elements packed two per byte: the kernel views the byte operands as fp4
    "nvfp4_k128": cutlass.Float4E2M1FN,
    "mxfp4": cutlass.Float4E2M1FN,
    "mxfp4_k128": cutlass.Float4E2M1FN,
    "mxfp4w8a": cutlass.Float8E4M3FN,  # the mixed classes: the A (activation) operand's dtype; B is e2m1 (blocks/blockscaled_mx_mixed.py)
    "mxfp4w8a_k64": cutlass.Float8E4M3FN,
    "e4m3_bs": cutlass.Float8E4M3FN,  # the block-scale fp8 class: e4m3 elements, fp32 block scales applied by the epilogue (blocks/blockscale_fp8.py)
}
OUT_DT = {
    "bf16": cutlass.BFloat16,
    "f16": cutlass.Float16,  # the fp8 classes' fp16 output
    "f32": cutlass.Float32,
}  # f32: the split class's workspace partials (and the fp8 direct entry's optional fp32 output)
ALIGN = {
    "bf16": 8,
    "tf32": 4,
    "f16": 8,
    "e4m3": 16,
    "e5m2": 16,
    "mxfp8": 16,
    "mxfp8_k64": 16,
    "nvfp4": 32,
    "nvfp4_k128": 32,
    "mxfp4": 32,
    "mxfp4_k128": 32,
    "mxfp4w8a": 32,  # the mixed classes: the 4-bit weight row's alignment, the stricter of the two operands'
    "mxfp4w8a_k64": 32,
    "e4m3_bs": 16,
    "f32": 4,
}  # elements per 16-byte TMA alignment

NUM_ACC_STAGE = 2  # TMEM accumulator double buffer
NUM_C_STAGE_MIN = 2  # C smem stages before the leftover budget is added
MAX_GRID_Z = 65535  # the hardware's grid.z limit: the in-cluster split's one-cluster-per-tile launch
MBAR_RESERVE_BYTES = 1024  # barriers and the TMEM holding word
OCCUPANCY = 1
TMEM_ARCH = "sm_100"

EPILOGUE_WARPS = (0, 1, 2, 3)
MMA_WARP = 4
TMA_WARP = 5
THREADS = 32 * (len(EPILOGUE_WARPS) + 2)
#: The converter warps of the widened A path (after the TMA warp): they widen each landed BF16 activation stage into the MMA's
#: FP32 stage. One thread per 8 elements of a 32-row slab of the stage.
CONVERT_WARPS = (6, 7, 8, 9)
THREADS_WIDENED = THREADS + 32 * len(CONVERT_WARPS)
BAR_EPILOGUE = 1  # named barrier ids
BAR_TMEM_ALLOC = 2
BAR_RESIDENT_A = 3
RESIDENT_K_TILES = 18  # 576 elements in 32-element stages
RESIDENT_THREADS = RESIDENT_K_TILES * 32  # one warp per stage for eight rows


class StaticPlan:
    """Tiled MMA, tilers, cluster layout, stage counts, smem layouts, TMEM columns."""

    def __init__(
        self,
        knobs: Knobs,
        a_dtype,
        b_dtype,
        c_dtype,
        a_major,
        b_major,
        c_layout,
        c_in_smem: bool = True,
        extra_smem_bytes: int = 2048,
        cta_chunks: bool = False,
        in_fmt: str = "bf16",
        k_blocks: Optional[int] = None,
        acc_stages: Optional[int] = None,
        reserve_smem_bytes: int = 0,
        stage_extra_bytes: int = 0,
        a_in_tmem: bool = False,
        resident_a: bool = False,
    ):
        """``k_blocks`` overrides the instruction K-steps per smem stage (default ``MMA_K_BLOCKS``: one 128-byte swizzle atom
        of K per row; the grouped MoE kernels take two atoms for bf16) -- the lowering's inner radix, a placement of the same
        fold (Lean's ``kblockLoopG_eq_kfoldG`` holds for every radix). ``c_in_smem=False`` reserves no C stages, so the whole leftover budget goes to the A/B ring, minus
        ``extra_smem_bytes`` for a caller's own shared storage (unused by this body). ``cta_chunks``: the in-CTA chunk
        fold of the split class (the chunk count is a runtime value of the kernel, the operands' batch extent) -- the
        TMEM holds the running sum next to the accumulator stages. ``in_fmt`` names the operand format whose knob
        constraints apply. ``acc_stages`` overrides the accumulator ring's depth (the block-scale body: one stage per K
        block in flight); ``reserve_smem_bytes`` is smem the caller allocates itself (its scale ring), off the A/B/C budget."""
        assert knobs.use_tma_store, (knobs, in_fmt)
        self.knobs = knobs
        assert not cta_chunks or knobs.cta_chunks, knobs
        self.cta_chunks = cta_chunks  # the in-CTA chunk fold (its count is dynamic)
        self.c_in_smem = c_in_smem
        self.extra_smem_bytes = extra_smem_bytes
        self.acc_stages = acc_stages
        self.reserve_smem_bytes = reserve_smem_bytes
        self.stage_extra_bytes = stage_extra_bytes
        self.a_dtype, self.b_dtype, self.c_dtype, self.c_layout = (
            a_dtype,
            b_dtype,
            c_dtype,
            c_layout,
        )
        self.use_2cta_instrs = knobs.use_2cta_instrs
        self.cluster_shape_mn = knobs.cluster_shape_mn
        cta_group = tcgen05.CtaGroup.TWO if knobs.use_2cta_instrs else tcgen05.CtaGroup.ONE
        # a_in_tmem: the MMA reads A from a TMEM ring next to the accumulator (K-major); A then takes no smem stage
        self.a_in_tmem = a_in_tmem
        self.resident_a = resident_a
        a_src = tcgen05.OperandSource.TMEM if a_in_tmem else tcgen05.OperandSource.SMEM
        # the instruction variant (A2 surface): kind::f16 K=16 or kind::f8f6f4 K=32, cta_group 1/2, tile MxN
        self.tiled_mma = utils.sm100.make_trivial_tiled_mma(a_dtype, b_dtype, a_major, b_major, ACC_DTYPE, cta_group, knobs.mma_tiler_mn, a_src)
        inst_k = cute.size(self.tiled_mma.shape_mnk, mode=[2])
        self.atom_thr_size = cute.size(self.tiled_mma.thr_id.shape)
        self.mma_tiler = (
            knobs.mma_tiler_mn[0],
            knobs.mma_tiler_mn[1],
            inst_k * (k_blocks or MMA_K_BLOCKS),
        )
        self.cta_tile_shape_mnk = (
            self.mma_tiler[0] // self.atom_thr_size,
            self.mma_tiler[1],
            self.mma_tiler[2],
        )
        self.cluster_layout_vmnk = cute.tiled_divide(
            cute.make_layout((*knobs.cluster_shape_mn, 1)),
            (self.tiled_mma.thr_id.shape,),
        )
        self.num_mcast_ctas_a = cute.size(self.cluster_layout_vmnk.shape[2])
        self.num_mcast_ctas_b = cute.size(self.cluster_layout_vmnk.shape[1])
        self.is_a_mcast = self.num_mcast_ctas_a > 1
        self.is_b_mcast = self.num_mcast_ctas_b > 1
        if a_in_tmem and knobs.tile_n >= 128 and not cta_chunks:
            # Smaller stores leave more room for staging the wide router tiles of a workspace split.
            # With narrow tiles, or the in-CTA chunk fold, the extra stores cost more than that room gains.
            self.epi_tile = (cute.make_layout(128), cute.make_layout(16))
        else:
            self.epi_tile = utils.sm100.compute_epilogue_tile_shape(self.cta_tile_shape_mnk, knobs.use_2cta_instrs, c_layout, c_dtype)
        c_one = utils.sm100.make_smem_layout_epi(c_dtype, c_layout, self.epi_tile, 1)
        self.smem_capacity = cutlass.memory.get_smem_capacity_in_bytes()
        # the in-cluster split's mailbox: one fp32 slot per peer for the CTA tile, one mbarrier per epilogue subtile
        self.cluster_k = knobs.cluster_k
        cta_m, tn = self.cta_tile_shape_mnk[0], self.cta_tile_shape_mnk[1]
        self.subtile_elems = cute.size(self.epi_tile[0]) * cute.size(self.epi_tile[1])
        self.num_subtiles = cta_m * tn // self.subtile_elems
        self.mailbox_elems = (self.cluster_k - 1) * cta_m * tn if self.cluster_k > 1 else 0
        if self.cluster_k > 1:
            self.reserve_smem_bytes += self.mailbox_elems * 4 + self.num_subtiles * 8 + 16
        self.num_acc_stage, self.num_ab_stage, self.num_c_stage = self._stages(c_one)
        if resident_a:
            # A and B never wrap. Keep enough room for the longest supported chunk plus the tail of
            # the last compressed A stage (reserved by the caller).
            assert self.num_ab_stage >= RESIDENT_K_TILES
            self.num_ab_stage = RESIDENT_K_TILES
            self.num_c_stage = NUM_C_STAGE_MIN
        self.a_smem_layout_staged = utils.sm100.make_smem_layout_a(self.tiled_mma, self.mma_tiler, a_dtype, self.num_ab_stage)
        self.b_smem_layout_staged = utils.sm100.make_smem_layout_b(self.tiled_mma, self.mma_tiler, b_dtype, self.num_ab_stage)
        self.c_smem_layout_staged = utils.sm100.make_smem_layout_epi(c_dtype, c_layout, self.epi_tile, self.num_c_stage) if self.c_in_smem else None
        acc_shape = self.tiled_mma.partition_shape_C(self.mma_tiler[:2])
        # the in-CTA chunk fold keeps the running sum in TMEM as one more accumulator-shaped buffer (stage index
        # `num_acc_stage` of the fragment); the accumulator stages shrink to one when three buffers do not fit
        self.sum_stage = self.num_acc_stage if self.cta_chunks else None
        self.num_tmem_stages = self.num_acc_stage + (1 if self.cta_chunks else 0)
        if self.cta_chunks:
            # (stages + sum) x tile N columns, a power of two >= 32 (the library's rule; its layout recast does not take the 64-row
            # tile's 16x4 thread layout at three stages, so the count is formed here); one accumulator stage holds tile N columns
            self.num_tmem_alloc_cols = max(32, 1 << (self.knobs.tile_n * self.num_tmem_stages - 1).bit_length())
        else:
            tCtAcc_fake = self.tiled_mma.make_fragment_C(cute.append(acc_shape, self.num_tmem_stages))
            self.num_tmem_alloc_cols = cutlass.memory.get_num_tmem_alloc_cols(tCtAcc_fake, arch=TMEM_ARCH)
        self.a_tmem_stages = 0
        self.a_tmem_col = 0
        if a_in_tmem:
            # the A ring's columns follow the accumulator stages: one 32-bit column per K element and row
            acc_cols = self.knobs.tile_n * self.num_tmem_stages
            self.a_tmem_stages = min(self.num_ab_stage, (512 - acc_cols) // self.mma_tiler[2])
            assert self.a_tmem_stages >= 2, (knobs, acc_cols, "no room for two TMEM A stages")
            self.a_tmem_col = acc_cols
            self.num_tmem_alloc_cols = 1 << (acc_cols + self.a_tmem_stages * self.mma_tiler[2] - 1).bit_length()
            self.a_tmem_layout_staged = utils.sm100.make_smem_layout_a(self.tiled_mma, self.mma_tiler, a_dtype, self.a_tmem_stages)
        assert self.num_tmem_alloc_cols <= 512, (knobs, self.num_tmem_alloc_cols)

    def _stages(self, c_one) -> Tuple[int, int, int]:
        """A/B ring depth from the smem budget after the barriers and two C stages; the leftover
        becomes extra C stages. A placement: it moves no arithmetic."""
        a_one = utils.sm100.make_smem_layout_a(self.tiled_mma, self.mma_tiler, self.a_dtype, 1)
        b_one = utils.sm100.make_smem_layout_b(self.tiled_mma, self.mma_tiler, self.b_dtype, 1)
        ab_bytes = cute.size_in_bytes(self.a_dtype, a_one) + cute.size_in_bytes(self.b_dtype, b_one) + self.stage_extra_bytes
        c_bytes_per_stage = cute.size_in_bytes(self.c_dtype, c_one)
        num_acc = self.acc_stages or NUM_ACC_STAGE
        if self.a_in_tmem and not self.cta_chunks and num_acc * self.knobs.tile_n + 2 * self.mma_tiler[2] > 512:
            num_acc = 1  # the TMEM A ring needs at least two stages of columns
        if self.cta_chunks:
            # accumulator stages + the running sum: 3 x tile N columns when they fit the 512-column allocation, else one stage; the
            # 64-row CTA tiles (the 16 x 4 thread layout of their accumulator) take one stage too: the DSL's TMEM fragment of three
            # such stages does not compile (a layout-recast limit of DSL 4.8.1, not a budget), two do
            num_acc = 2 if (3 * self.knobs.tile_n <= 512 and self.knobs.cta_tile_mn[0] != 64) else 1
            if self.a_in_tmem and (num_acc + 1) * self.knobs.tile_n + 2 * self.mma_tiler[2] > 512:
                num_acc = 1
        cap = self.smem_capacity - OCCUPANCY * self.reserve_smem_bytes
        if not self.c_in_smem:
            num_ab = (cap // OCCUPANCY - MBAR_RESERVE_BYTES - self.extra_smem_bytes) // ab_bytes  # the caller's tables
            return num_acc, num_ab, 0
        c_bytes = c_bytes_per_stage * NUM_C_STAGE_MIN
        num_ab = (cap // OCCUPANCY - (MBAR_RESERVE_BYTES + c_bytes)) // ab_bytes
        num_c = NUM_C_STAGE_MIN + (cap - OCCUPANCY * ab_bytes * num_ab - OCCUPANCY * (MBAR_RESERVE_BYTES + c_bytes)) // (OCCUPANCY * c_bytes_per_stage)
        return num_acc, num_ab, num_c


class TmaSetup:
    """TMA atoms and coordinate tensors for A, B (loads, zero-fill out of bounds) and C (store,
    clipped), plus the transaction byte count of one A+B stage."""

    def __init__(self, st: StaticPlan, a: cute.Tensor, b: cute.Tensor, c: cute.Tensor = None, a_rows: int = 0, a_landing=None):
        """``c=None``: no TMA store atom (kernels that store from registers). ``a_rows``: an A box of the first ``a_rows`` rows
        of the tile, unicast (the caller loads it into the head of each A stage). ``a_landing``: the widened classes' one-stage
        layout of the BF16 landing stage (rows, K block); A is loaded there, unicast, instead of into the MMA's stage."""
        a_op = utils.sm100.cluster_shape_to_tma_atom_A(st.cluster_shape_mn, st.tiled_mma.thr_id)
        a_one = cute.select(
            st.a_smem_layout_staged,
            mode=list(range(cute.rank(st.a_smem_layout_staged) - 1)),
        )
        if st.resident_a:
            self.atom_a, self.tensor_a = None, a
        elif a_landing is not None:
            a_one = a_landing
            self.atom_a, self.tensor_a = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileG2SOp(), a, a_one, (cute.size(a_landing, mode=[0]), cute.size(a_landing, mode=[1]))
            )
        elif a_rows:
            atom = tcgen05.make_smem_layout_atom(tcgen05.SmemLayoutAtomKind.K_SW128, st.a_dtype)
            assert cute.size(atom, mode=[1]) == st.mma_tiler[2], (st.mma_tiler, "one stage must be one swizzle atom wide")
            a_one = cute.tile_to_shape(atom, (a_rows, st.mma_tiler[2]), (0, 1))
            self.atom_a, self.tensor_a = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), a, a_one, (a_rows, st.mma_tiler[2]))
        else:
            self.atom_a, self.tensor_a = cute.nvgpu.make_tiled_tma_atom_A(a_op, a, a_one, st.mma_tiler, st.tiled_mma, st.cluster_layout_vmnk.shape)
        b_op = utils.sm100.cluster_shape_to_tma_atom_B(st.cluster_shape_mn, st.tiled_mma.thr_id)
        b_one = cute.select(
            st.b_smem_layout_staged,
            mode=list(range(cute.rank(st.b_smem_layout_staged) - 1)),
        )
        self.atom_b, self.tensor_b = cute.nvgpu.make_tiled_tma_atom_B(b_op, b, b_one, st.mma_tiler, st.tiled_mma, st.cluster_layout_vmnk.shape)
        a_dtype = a.element_type if a_landing is not None else st.a_dtype  # the landing stage holds the activation as loaded
        a_bytes = 0 if st.resident_a else cute.size_in_bytes(a_dtype, a_one)
        self.tx_bytes = (a_bytes + cute.size_in_bytes(st.b_dtype, b_one)) * st.atom_thr_size
        self.atom_c = self.tensor_c = None
        if c is not None:
            epi_smem = cute.select(st.c_smem_layout_staged, mode=[0, 1])
            self.atom_c, self.tensor_c = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileS2GOp(), c, epi_smem, st.epi_tile)
