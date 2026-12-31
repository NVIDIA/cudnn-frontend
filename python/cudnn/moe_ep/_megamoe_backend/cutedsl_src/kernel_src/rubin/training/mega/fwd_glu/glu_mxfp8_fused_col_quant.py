# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Fused routed col-quant: the routed column requant done inside the FC2 epilogue.

In an FC2 tile the four epilogue warps (128 threads) store a 128-row x 256-column tile of the FC2 output.
The fused routed col-quant requantises the same two 128 x 128 rectangles of the dispatch pool column-wise.
Per FC2 tile it loads both slots, then transforms and stores each slot:

- ``load_tile``: warp 0 loads both 128 x 128 rectangles and their 512-byte scale atoms into the two slots
  and scale atoms of the epilogue scratch slab (one TMA load and one 1-D bulk load per slot, completing on
  that slot's load barrier).
- ``requant_tile``: every thread of the epilogue waits on the slot's load barrier and requantises its share
  in place with ``Mxfp8ColRequant.fused_col_quant_block``: it reads its share out of the slot and the atom
  and, behind the group barrier, writes its results back into them.
- ``store_tile``: behind the group barrier once more, warp 0 stores the slot to ``col_quant_data`` with one
  TMA store and the atom to ``col_quant_sf`` with one 1-D bulk copy, and waits until both have read the slab.

Without ``fuse_routed_col_quant`` the same requant is a kernel of its own, ``Mxfp8ColRequant``, launched behind
the main kernel: the launch.

The scratch slab in an FC2 tile (offsets from its first byte, which is 1,024-byte aligned):

    [     0, 16,384)   slot 0         columns [  0, 128) of the FC2 CTA tile
    [16,384, 32,768)   slot 1         columns [128, 256) of the FC2 CTA tile
    [32,768, 33,280)   scale atom 0   the 512 scale bytes of slot 0
    [33,280, 33,792)   scale atom 1   the 512 scale bytes of slot 1

A slot and its atom are loaded in one order and stored in the transposed one:

    as loaded   the slot plain row-major, 128 bytes per token row; the atom the row scales
    as stored   the slot the K-major tile of ``Mxfp8ColRequant.fused_col_quant_tile_smem_layout``, 128 bytes
                per hidden column; the atom the column scales

Every byte of the four ranges is written by the tile's own loads before the tile reads it, and written again by
the tile's own requant before the tile's stores read it. A CTA tile without a valid row loads nothing and
stores nothing: it holds no token of this expert.

The loads are issued where the slab is free in the FC2 tile and every valid row of the tile's token block is
stored: behind the tile's accumulator wait when the FC2 output is stored directly (the loads are then in flight
while the FC2 subtiles run), and behind the peer UBLK copies' read of the slab (and a shared-memory proxy fence
plus epilogue barrier) when the FC2 tile stages its own output there. In front of the tile boundary barrier
every thread has waited for the loads and warp 0 has waited until the stores of both slots have read the slab.
So nothing of this tile reads or writes the slab when the next tile of the CTA touches it, whichever kind of
tile it is.

Nothing inside the kernel reads the two outputs: their bulk stores are complete at the drain at the epilogue's
exit.
"""

import dataclasses
from typing import ClassVar

import cutlass
import cutlass.cute as cute
from cutlass.cute.nvgpu import cpasync
from cutlass.cute.typing import AddressSpace, Pointer
from cutlass.cutlass_dsl import Int32, Int64

from ......helpers.iket_compat import iket
from ......helpers.mxfp8_col_requant import Mxfp8ColRequant, cp_async_bulk_s2g, tma_load_1d
from ......helpers.ptx_helpers import red_add_relaxed_gpu_s32, red_async_add_release_gpu_s32
from ......helpers.ptx_helpers import TmaCacheHintEvictFirst


@dataclasses.dataclass(frozen=True)
class FusedColQuant:
    """The fused routed col-quant of one CTA: where each 128 x 128 rectangle and scale atom of the 256-column
    FC2 tile lie in the scratch slab, the loads that bring them there, the call of the shared body on them,
    and the bulk stores that take the results out."""

    # 128 x 128 rectangles per FC2 CTA tile, hence slots, scale atoms and load barriers.
    Slots: ClassVar[int] = 2
    # Rows of the rectangle: one CTA tile.
    TileRows: ClassVar[int] = Mxfp8ColRequant.TILE_TOK
    # Columns of the rectangle: one scale atom.
    TileCols: ClassVar[int] = Mxfp8ColRequant.SfAtomNonK
    # One scale atom.
    SfAtomBytes: ClassVar[int] = Mxfp8ColRequant.SfAtomBytes
    # One rectangle of FP8 bytes.
    SlotBytes: ClassVar[int] = TileRows * TileCols
    # Slab offset of scale atom 0 (behind the slots).
    SfAtomOffset: ClassVar[int] = Slots * SlotBytes
    # What the fused routed col-quant needs in the slab.
    ScratchBytes: ClassVar[int] = Slots * (SlotBytes + SfAtomBytes)
    # Alignment of the slab: a slot is a K-major tile.
    ScratchAlignment: ClassVar[int] = Mxfp8ColRequant.KMajorTileAlignment
    # The bytes one slot's loads complete on its load barrier.
    LoadBytes: ClassVar[int] = SlotBytes + SfAtomBytes

    # The kernel's Mxfp8ColRequant (host object), owner of the body.
    col_quant: Mxfp8ColRequant
    # Tensor map of the dispatch pool with a 128 x 128-byte box, and its coordinate tensor.
    tma_atom: cute.CopyAtom
    tma_tensor: cute.Tensor
    # Address of the first byte of the pool's scale plane.
    src_sf: Int64
    # This rank's live per-expert token counts, the tensor the scheduler reads.
    expert_sizes: cute.Tensor
    # Tensor map of col_quant_data with a box of one rectangle in K-major order, and its coordinate tensor.
    tma_atom_st: cute.CopyAtom
    tma_tensor_st: cute.Tensor
    # Address of the first byte of col_quant_sf.
    dst_sf: Int64
    # Shared-memory pointer to the first byte of the scratch slab.
    scratch: Pointer
    # Shared-memory Int64 pointer to the Slots load barriers.
    load_barriers: Pointer
    # Number of FC1 N tiles per token tile when partitioning hidden atoms across FC1 tiles (0 = FC2 mode).
    num_fc1_n_tiles: int = 0
    # True when active FC1 tiles hold -1/+1 on per-block fc2_done until their col-quant slice has read the ring.

    @staticmethod
    def make_tma_atom(activation: cute.Tensor):
        """Tensor map and coordinate tensor of ``activation`` for one rectangle of 4-byte words."""
        words = cute.make_tensor(
            cute.recast_ptr(activation.iterator, dtype=cutlass.Uint32),
            cute.make_layout(
                (activation.shape[0], activation.shape[1] // 4), stride=(activation.stride[0] // 4, 1)
            ),
        )
        return cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(),
            words,
            cute.make_layout((FusedColQuant.TileRows, FusedColQuant.TileCols // 4), stride=(FusedColQuant.TileCols // 4, 1)),
            (FusedColQuant.TileRows, FusedColQuant.TileCols // 4),
        )

    @staticmethod
    def make_tma_atom_st(col_quant: Mxfp8ColRequant, col_quant_data: cute.Tensor):
        """Tensor map and coordinate tensor of ``col_quant_data`` for one rectangle in K-major order."""
        # Twin of the launch's tensor map (Mxfp8ColRequant.consume_scaled): (hidden, rows) column-major.
        columns = cute.make_tensor(
            cute.recast_ptr(col_quant_data.iterator, dtype=cutlass.Uint8),
            cute.make_layout(
                (col_quant_data.shape[1], col_quant_data.shape[0]), stride=(col_quant_data.shape[0], 1)
            ),
        )
        return cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileS2GOp(),
            columns,
            col_quant.fused_col_quant_tile_smem_layout(),
            (FusedColQuant.TileCols, FusedColQuant.TileRows),
        )

    @staticmethod
    def load_barrier_storage_class():
        """Shared-memory struct of one CTA's load barriers."""

        @cute.struct
        class LoadBarrierStorage:
            barriers: cute.struct.MemRange[cutlass.Int64, FusedColQuant.Slots]

        return LoadBarrierStorage

    @cute.jit
    def tile_has_rows(self, work_tile):
        """Whether this CTA tile holds a valid row; a tile without one is skipped whole."""
        return work_tile.valid_tokens_in_cta_tile > Int32(0)

    @cute.jit
    def next_load_phase(self, load_barrier_phase, work_tile):
        """The load barrier phase behind an FC2 tile: it flips when the tile loaded."""
        if self.tile_has_rows(work_tile):
            load_barrier_phase = load_barrier_phase ^ Int32(1)
        return load_barrier_phase

    @cute.jit
    def load_tile(self, work_tile, sched_ext, warp_idx) -> None:
        """Warp 0 of the epilogue issues the loads of both rectangles and scale atoms of the FC2 tile."""
        if self.tile_has_rows(work_tile):
            if warp_idx == 0:
                iket.range_push("fc2_epi_col_quant_load")
                for slot_idx in cutlass.range_constexpr(self.Slots):
                    self._issue_load(work_tile, sched_ext, Int32(slot_idx))
                iket.range_pop()

    @cute.jit
    def requant_tile(
        self, work_tile, slot_idx, warp_idx, lane_idx, load_barrier_phase, group_barrier
    ) -> None:
        """Every thread of the epilogue waits for ``slot_idx``'s loads and requantises its share in place."""
        if self.tile_has_rows(work_tile):
            if warp_idx == 0:
                iket.range_push("fc2_epi_col_quant")
            # The two loads of the rectangle complete on the slot's load barrier; every reading thread waits itself.
            cute.arch.mbarrier_wait(self.load_barriers + slot_idx, load_barrier_phase)
            # In place: when every thread of the epilogue has returned, the slot holds the rectangle in K-major
            # order and the atom its column scales.
            self.col_quant.fused_col_quant_block(
                self._slot_address(slot_idx),
                self._sf_atom_address(slot_idx),
                valid_rows=work_tile.valid_tokens_in_cta_tile,
                block_in_tile=warp_idx,
                lane=lane_idx,
                tile_barrier=group_barrier,
            )
            if warp_idx == 0:
                iket.range_pop()

    @cute.jit
    def store_tile(self, work_tile, slot_idx, warp_idx, group_barrier) -> None:
        """Warp 0 of the epilogue stores ``slot_idx``'s slot and scale atom once every thread of the
        epilogue has written its results."""
        if self.tile_has_rows(work_tile):
            if warp_idx == 0:
                iket.range_push("fc2_epi_col_quant_store")
            # Every thread of the epilogue has written and fenced its results: the stores may read them.
            group_barrier.arrive_and_wait()
            if warp_idx == 0:
                self._issue_store(work_tile, slot_idx)
                iket.range_pop()

    @cute.jit
    def _rectangle(self, work_tile, slot_idx):
        """First absolute row, first scale row and hidden atom of ``slot_idx``'s rectangle."""
        tile_row0 = work_tile.tile_m_idx * Int32(self.TileRows)
        return (
            work_tile.cumulative_data_physical_row + tile_row0,
            work_tile.cumulative_sf_physical_row + tile_row0,
            work_tile.tile_n_idx * Int32(self.Slots) + slot_idx,
        )

    @cute.jit
    def _slot_address(self, slot_idx):
        """Shared-memory address of ``slot_idx``'s rectangle."""
        return self.scratch.toint() + slot_idx * Int32(self.SlotBytes)

    @cute.jit
    def _sf_atom_address(self, slot_idx):
        """Shared-memory address of ``slot_idx``'s scale atom."""
        return self.scratch.toint() + Int32(self.SfAtomOffset) + slot_idx * Int32(self.SfAtomBytes)

    @cute.jit
    def _issue_load(self, work_tile, sched_ext, slot_idx) -> None:
        """The acquire and the two loads of ``slot_idx``'s rectangle, issued by one warp."""
        # The accumulator wait of this FC2 tile has returned, so the rows of its token block are stored: one
        # acquire load of their count and the proxy fence order this warp's loads behind them.
        sched_ext.acquire_input(work_tile)
        data_row0, sf_row0, hidden_atom = self._rectangle(work_tile, slot_idx)
        if cutlass.const_expr(sched_ext.dispatch_pool_in_ring):
            src_row0 = sched_ext._ring_row_offset(work_tile) + work_tile.tile_m_idx * Int32(self.TileRows)
            data_row0 = src_row0
            sf_row0 = src_row0
        barrier = self.load_barriers + slot_idx
        # The slots as the TMA partition sees them: rows, 4-byte words, slot.
        slots = cute.make_tensor(
            cute.make_ptr(cutlass.Uint32, self.scratch.toint(), AddressSpace.smem, assumed_align=128),
            cute.make_layout(
                (self.TileRows, self.TileCols // 4, self.Slots),
                stride=(self.TileCols // 4, 1, self.SlotBytes // 4),
            ),
        )
        tiles = cute.group_modes(
            cute.local_tile(self.tma_tensor, (self.TileRows, self.TileCols // 4), (None, None)), 0, 2
        )
        slot_tiles, pool_tiles = cpasync.tma_partition(
            self.tma_atom, 0, cute.make_layout(1), cute.group_modes(slots, 0, 2), tiles
        )
        with cute.arch.elect_one():
            # One lane arms the load barrier for both loads and issues the 1-D load of the scale atom.
            cute.arch.mbarrier_arrive_and_expect_tx(barrier, Int32(self.LoadBytes))
            tma_load_1d(
                cute.make_ptr(
                    self.col_quant.sf_dtype, self._sf_atom_address(slot_idx), AddressSpace.smem,
                    assumed_align=16,
                ),
                # Twin of the launch's source address (Mxfp8ColRequant.produce).
                Int64(self.src_sf)
                + (
                    Int64(sf_row0 // Int32(self.TileRows)) * Int64(self.col_quant.hidden // self.TileCols)
                    + Int64(hidden_atom)
                )
                * Int64(self.SfAtomBytes),
                barrier,
                Int32(self.SfAtomBytes),
            )
        # The 2-D load of the rectangle. The copy elects its own lane; the barrier's arrival count is 1, so it
        # cannot complete before the lane above has armed it.
        cute.copy(
            self.tma_atom,
            pool_tiles[(None, data_row0 // Int32(self.TileRows), hidden_atom)],
            slot_tiles[(None, slot_idx)],
            tma_bar_ptr=barrier,
        )

    @cute.jit
    def _issue_store(self, work_tile, slot_idx) -> None:
        """The two bulk stores of ``slot_idx``'s requantised rectangle, issued by one warp, and the wait
        until both have read the slab."""
        data_row0, _, hidden_atom = self._rectangle(work_tile, slot_idx)
        # The slot as the TMA partition sees it: the K-major tile the body left in it. Twin of the launch's
        # partition of its K-major staging (Mxfp8ColRequant.consume_scaled).
        slot = cute.make_tensor(
            cute.make_ptr(cutlass.Uint8, self._slot_address(slot_idx), AddressSpace.smem, assumed_align=128),
            self.col_quant.fused_col_quant_tile_smem_layout(),
        )
        tiles = cute.group_modes(
            cute.local_tile(self.tma_tensor_st, (self.TileCols, self.TileRows), (None, None)), 0, 2
        )
        slot_tile, dst_tiles = cpasync.tma_partition(
            self.tma_atom_st, 0, cute.make_layout(1), cute.group_modes(slot, 0, 2), tiles
        )
        # The live token count the Router published for this expert gives its scale atoms along the token
        # axis.
        expert_tokens = Int32(self.expert_sizes[work_tile.expert_idx])
        with cute.arch.elect_one():
            # One lane stores the scale atom. Twin of the launch's destination address
            # (Mxfp8ColRequant.consume_scaled): the experts one after another, [hidden atom][token atom]
            # inside an expert.
            cp_async_bulk_s2g(
                Int64(self.dst_sf)
                + (
                    Int64(work_tile.cumulative_sf_physical_row // Int32(self.TileRows))
                    * Int64(self.col_quant.hidden // self.TileCols)
                    + Int64(hidden_atom)
                    * Int64((expert_tokens + Int32(self.TileRows - 1)) // Int32(self.TileRows))
                    + Int64(work_tile.tile_m_idx)
                )
                * Int64(self.SfAtomBytes),
                cute.make_ptr(
                    self.col_quant.sf_dtype, self._sf_atom_address(slot_idx), AddressSpace.smem,
                    assumed_align=16,
                ),
                Int32(self.SfAtomBytes),
            )
        # The TMA store of the slot. A TMA copy takes no elect_one around it: it stands behind the elected block.
        cute.copy(
            self.tma_atom_st, slot_tile, dst_tiles[(None, hidden_atom, data_row0 // Int32(self.TileRows))]
        )
        cute.arch.cp_async_bulk_commit_group()
        # The slot and the atom are free for the next tile when both stores have read them. Nothing in the
        # kernel reads the two outputs: their completion is left to the drain at the epilogue's exit.
        cute.arch.cp_async_bulk_wait_group(0, read=True)

    @cute.jit
    def _issue_slice_load(
        self,
        tile_m_idx,
        cum_data_row,
        cum_sf_row,
        cum_block_count,
        hidden_atom,
        slot_idx: Int32,
        sched_ext,
    ) -> None:
        """Issue the scale-atom 1-D bulk load and L2::evict_first 2-D tile TMA load into ``slot_idx``."""
        cute.arch.fence_proxy("async.global")
        tile_row0 = tile_m_idx * Int32(self.TileRows)
        data_row0 = cum_data_row + tile_row0
        sf_row0 = cum_sf_row + tile_row0
        if cutlass.const_expr(sched_ext.dispatch_pool_in_ring):
            offset = sched_ext._ring_row_offset_for_tile(tile_m_idx, cum_block_count)
            data_row0 = offset + tile_row0
            sf_row0 = offset + tile_row0
        barrier = self.load_barriers + slot_idx
        slots = cute.make_tensor(
            cute.make_ptr(cutlass.Uint32, self.scratch.toint(), AddressSpace.smem, assumed_align=128),
            cute.make_layout(
                (self.TileRows, self.TileCols // 4, self.Slots),
                stride=(self.TileCols // 4, 1, self.SlotBytes // 4),
            ),
        )
        tiles = cute.group_modes(
            cute.local_tile(self.tma_tensor, (self.TileRows, self.TileCols // 4), (None, None)), 0, 2
        )
        slot_tiles, pool_tiles = cpasync.tma_partition(
            self.tma_atom, 0, cute.make_layout(1), cute.group_modes(slots, 0, 2), tiles
        )
        with cute.arch.elect_one():
            cute.arch.mbarrier_arrive_and_expect_tx(barrier, Int32(self.LoadBytes))
            tma_load_1d(
                cute.make_ptr(
                    self.col_quant.sf_dtype, self._sf_atom_address(slot_idx), AddressSpace.smem, assumed_align=16
                ),
                Int64(self.src_sf)
                + (
                    Int64(sf_row0 // Int32(self.TileRows)) * Int64(self.col_quant.hidden // self.TileCols)
                    + Int64(hidden_atom)
                )
                * Int64(self.SfAtomBytes),
                barrier,
                Int32(self.SfAtomBytes),
            )
        cute.copy(
            self.tma_atom,
            pool_tiles[(None, data_row0 // Int32(self.TileRows), hidden_atom)],
            slot_tiles[(None, slot_idx)],
            tma_bar_ptr=barrier,
            cache_policy=Int64(TmaCacheHintEvictFirst),
        )

    @cute.jit
    def _issue_slice_store(
        self, tile_m_idx, expert_idx, cum_data_row, cum_sf_row, hidden_atom, slot_idx: Int32
    ) -> None:
        """Issue the 1-D scale bulk store and 2-D K-major TMA store from ``slot_idx`` without waiting yet."""
        data_row0 = cum_data_row + tile_m_idx * Int32(self.TileRows)
        slot = cute.make_tensor(
            cute.make_ptr(cutlass.Uint8, self._slot_address(slot_idx), AddressSpace.smem, assumed_align=128),
            self.col_quant.fused_col_quant_tile_smem_layout(),
        )
        tiles_st = cute.group_modes(
            cute.local_tile(self.tma_tensor_st, (self.TileCols, self.TileRows), (None, None)), 0, 2
        )
        slot_tile, dst_tiles = cpasync.tma_partition(
            self.tma_atom_st, 0, cute.make_layout(1), cute.group_modes(slot, 0, 2), tiles_st
        )
        expert_tokens = Int32(self.expert_sizes[expert_idx])
        with cute.arch.elect_one():
            cp_async_bulk_s2g(
                Int64(self.dst_sf)
                + (
                    Int64(cum_sf_row // Int32(self.TileRows))
                    * Int64(self.col_quant.hidden // self.TileCols)
                    + Int64(hidden_atom)
                    * Int64((expert_tokens + Int32(self.TileRows - 1)) // Int32(self.TileRows))
                    + Int64(tile_m_idx)
                )
                * Int64(self.SfAtomBytes),
                cute.make_ptr(
                    self.col_quant.sf_dtype, self._sf_atom_address(slot_idx), AddressSpace.smem, assumed_align=16
                ),
                Int32(self.SfAtomBytes),
            )
        cute.copy(
            self.tma_atom_st, slot_tile, dst_tiles[(None, hidden_atom, data_row0 // Int32(self.TileRows))]
        )
        cute.arch.cp_async_bulk_commit_group()

    @cute.jit
    def run_fc1_slice(
        self,
        tile_m_idx,
        tile_n_idx,
        expert_idx,
        cum_data_row,
        cum_sf_row,
        valid_rows,
        cum_block_count,
        sched_ext,
        phase0: Int32,
        phase1: Int32,
        warp_idx,
        lane_idx,
        group_barrier,
    ):
        """2-buffer ping-pong requantisation of one FC1 N-tile's proportional share of hidden atoms."""
        n_atoms = Int32(self.col_quant.hidden // self.TileCols)
        n_fc1 = Int32(self.num_fc1_n_tiles)
        c0 = (tile_n_idx * n_atoms) // n_fc1
        c1 = ((tile_n_idx + Int32(1)) * n_atoms) // n_fc1
        cnt = c1 - c0
        if cnt > Int32(0):
            if warp_idx == 0:
                self._issue_slice_load(
                    tile_m_idx, cum_data_row, cum_sf_row, cum_block_count, c0, Int32(0), sched_ext
                )
            for idx in cutlass.range(0, cnt, 1, unroll=1):
                s = idx & Int32(1)
                next_s = Int32(1) - s
                ha = c0 + idx
                if s == Int32(0):
                    cute.arch.mbarrier_wait(self.load_barriers, phase0)
                    phase0 = phase0 ^ Int32(1)
                else:
                    cute.arch.mbarrier_wait(self.load_barriers + Int32(1), phase1)
                    phase1 = phase1 ^ Int32(1)
                if warp_idx == 0:
                    if idx + Int32(1) < cnt:
                        if idx > Int32(0):
                            cute.arch.cp_async_bulk_wait_group(0, read=True)
                        self._issue_slice_load(
                            tile_m_idx, cum_data_row, cum_sf_row, cum_block_count, ha + Int32(1), next_s, sched_ext
                        )
                self.col_quant.fused_col_quant_block(
                    self._slot_address(s),
                    self._sf_atom_address(s),
                    valid_rows=valid_rows,
                    block_in_tile=warp_idx,
                    lane=lane_idx,
                    tile_barrier=group_barrier,
                )
                cute.arch.fence_proxy("async.shared", space="cta")
                group_barrier.arrive_and_wait()
                if warp_idx == 0:
                    self._issue_slice_store(tile_m_idx, expert_idx, cum_data_row, cum_sf_row, ha, s)
            if warp_idx == 0:
                cute.arch.cp_async_bulk_wait_group(0, read=True)
            group_barrier.arrive_and_wait()
        return phase0, phase1


    @cute.jit
    def hold_tile_retirement(self, work_tile, sched_ext, fc2_done_counter, cluster_m: int) -> None:
        """Hold ``-1`` on ``fc2_done_counter`` for ``work_tile``'s ring block until its deferred slices finish."""
        if cutlass.const_expr(sched_ext.dispatch_pool_in_ring and fc2_done_counter is not None):
            block_idx = work_tile.cumulative_token_block_count + work_tile.tile_m_idx // Int32(cluster_m)
            red_add_relaxed_gpu_s32(fc2_done_counter.iterator + block_idx, Int32(-1))

    @cute.jit
    def must_flush_before_tile(self, held_block: Int32, next_tile, sched_ext, cluster_m: int):
        """Whether a deferred slice of ``held_block`` must flush before entering ``next_tile`` on a ring."""
        if cutlass.const_expr(sched_ext.dispatch_pool_in_ring):
            hazard = cutlass.Boolean(False)
            if next_tile.is_valid_tile:
                next_block = next_tile.cumulative_token_block_count + next_tile.tile_m_idx // Int32(cluster_m)
                hazard = next_block >= (held_block + Int32(sched_ext.fc1_ring_slots))
            return hazard
        return False

    @cute.jit
    def release_tile_retirement(self, held_block: Int32, sched_ext, fc2_done_counter) -> None:
        """Release the ``+1`` ``fc2_done_counter`` hold after all deferred slices have drained."""
        if cutlass.const_expr(sched_ext.dispatch_pool_in_ring and fc2_done_counter is not None):
            with cute.arch.elect_one():
                red_async_add_release_gpu_s32(fc2_done_counter.iterator + held_block, Int32(1))


__all__ = ["FusedColQuant"]
