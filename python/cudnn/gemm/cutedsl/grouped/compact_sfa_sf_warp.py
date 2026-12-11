# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The compact-SFA paths of the block-scaled grouped GEMM kernels (cluster (2, 1) with the 2-CTA MMA).

An EP dispatch delivers each token's scales as a compact row ``[K / sf_vec_size]``, not as SF atoms. With
``compact_sfa_sf_warp`` a kernel takes ``sfa`` as those rows:

- SM100 (MXFP8): a dedicated SF warp reads each tile's 128 rows per CTA and stores the stage's SF atom itself, and the TMA
  warp loads no SFA. ``CompactSfaSfWarpMixin`` holds that warp's loop, its checks and the MMA warp's acquire for any
  kernel whose A/B pipeline, sSFA atoms and tile_info slots follow the GLU kernel's layout.
- SM107 (MXFP8 and NVFP4): no SF warp and no SF atoms. A CTA tile's 128 compact rows are already SM107's 128-lane SFA
  TMEM layout (lane r = row r). ``CompactSfaTmem128Mixin``: each CTA's TMA warp loads the rows as 2-D boxes into sSFA,
  and the leader's MMA copies each 16-byte column of a box with one ``tcgen05.cp`` 128x128b into TMEM and issues the
  block-scaled MMA with the instruction descriptor's SFA layout bit (bit 26) set.

The handoff to the leader's MMA (both CTAs' sSFA, read by ``tcgen05.cp``) is the PTX ``sync_restrict`` mbarrier pattern
for shared memory, per K tile on SM100 and per box on SM107:

- SM100 SF warp, each lane: ``st.shared::cta`` of its rows; ``fence.proxy.async.shared::cta``; ``bar.warp.sync``; the
  elected lane: ``fence.release.sync_restrict::shared::cta.cluster``, then ``mbarrier.arrive.relaxed.cluster`` on the
  leader's full barrier.
- SM107 TMA warp: waits for the box's own barrier (the TMA wrote the box through the async proxy), then the elected
  lane: ``fence.release.sync_restrict::shared::cta.cluster`` and ``mbarrier.arrive.relaxed.cluster`` on the leader's full
  barrier of each of the box's stages.
- MMA leader: ``mbarrier.try_wait.relaxed.cluster`` on that barrier, then
  ``fence.acquire.sync_restrict::shared::cluster.cluster``, then ``tcgen05.cp``.

The release covers the warp's ``.shared::cta`` writes (on SM100 the other lanes' stores through ``bar.warp.sync``), the
acquire the ``.shared::cluster`` reads after it, and each SM100 lane's proxy fence hands the generic stores to the async
proxy.  See docs/operations/moe/streaming_signal_contract.md (section 4a).
"""

import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
from cutlass._mlir import ir
from cutlass._mlir.dialects import nvvm, vector
from cutlass.cute.nvgpu import cpasync, tcgen05

from cudnn._cutlass_compat import OperandMajorMode
from cudnn.frost.tile_dsl.consume import consume_then_arrive

from .moe_kernel_helpers import (
    fence_acquire_sync_restrict_shared_cluster_cluster,
    fence_release_sync_restrict_shared_cta_cluster,
    mbarrier_try_wait_parity_relaxed_cluster,
)
from .moe_utils import compute_expert_token_range

#: The recipes ``compact_sfa_sf_warp`` takes, by scale-factor vector size.
COMPACT_SFA_RECIPES = {32: "MXFP8 (sf_vec_size 32)", 16: "NVFP4 (sf_vec_size 16)"}


def check_compact_sfa_options(compact_sfa_sf_warp: bool, sf_vec_size: int, use_2cta_instrs: bool, cluster_shape_mn, sf_vec_sizes=(32,)) -> None:
    """Raise unless the construction options admit ``compact_sfa_sf_warp``: one of ``sf_vec_sizes`` (SM100: MXFP8; SM107:
    MXFP8 and NVFP4)."""
    if compact_sfa_sf_warp and (sf_vec_size not in sf_vec_sizes or not use_2cta_instrs or tuple(cluster_shape_mn) != (2, 1)):
        recipes = " or ".join(COMPACT_SFA_RECIPES[size] for size in sf_vec_sizes)
        raise ValueError(f"compact_sfa_sf_warp requires {recipes}, cluster (2, 1) with the 2-CTA MMA")


class CompactSfaAcquireMixin:
    """The MMA warp's side of the handoff, shared by both paths."""

    @cute.jit
    def compact_sfa_acquire(self, ab_pipeline, ab_consumer_state) -> None:
        """MMA warp, after the stage's full wait: acquire both CTAs' sSFA writes (the module docstring's pattern)."""
        if cutlass.const_expr(self.compact_sfa_sf_warp):
            full_barrier = ab_pipeline.sync_object_full.get_barrier(ab_consumer_state.index)
            sf_acquired = cutlass.Boolean(False)
            while not sf_acquired:
                sf_acquired = mbarrier_try_wait_parity_relaxed_cluster(full_barrier, ab_consumer_state.phase)
            fence_acquire_sync_restrict_shared_cluster_cluster()


class CompactSfaSfWarpMixin(CompactSfaAcquireMixin):
    """The SF warp.  The kernel sets ``compact_sfa_sf_warp``, ``sf_vec_size``, ``num_ab_stage``, ``num_tile_stage`` and
    ``cta_tile_shape_mnk``, counts 2 more producer arrivals per stage on its ab_pipeline (each CTA's SF warp), and calls
    ``compact_sfa_acquire`` in its MMA warp after each A/B full wait."""

    #: K tiles of compact SFA words the SF warp loads at once: one 16-byte L2-only load per row (K % 512 == 0).
    SF_WARP_K_TILES_PER_LOAD = 4

    def check_compact_sfa_attributes(self, a) -> None:
        """In ``__call__`` after ``_setup_attributes``: whole 16-byte loads of the compact rows, the 4 stages the SF warp
        holds between its empty waits and its arrives, and one SF atom (4 scales per row) per K tile."""
        if not self.compact_sfa_sf_warp:
            return
        if cute.is_static(a.shape[1]) and cute.size(a, mode=[1]) % (self.SF_WARP_K_TILES_PER_LOAD * 4 * self.sf_vec_size) != 0:
            raise ValueError(f"compact_sfa_sf_warp requires K % 512 == 0, got K = {cute.size(a, mode=[1])}")
        if self.num_ab_stage < self.SF_WARP_K_TILES_PER_LOAD:
            raise ValueError(f"compact_sfa_sf_warp needs >= {self.SF_WARP_K_TILES_PER_LOAD} A/B stages, got {self.num_ab_stage}")
        if self.cta_tile_shape_mnk[2] != 4 * self.sf_vec_size:
            raise ValueError(f"compact_sfa_sf_warp needs one SF atom (4 scales per row) per K tile, got a K tile of {self.cta_tile_shape_mnk[2]}")

    @cute.jit
    def compact_sfa_sf_warp_loop(self, compact_sfa_words, sSFA, mA_mkl, padded_offsets, sInfo, tile_info_pipeline, ab_pipeline, leader_cta, lane_idx, zero):
        """Per tile and K tile: wait for the stage, store this CTA's SF atom from the compact rows, release it to the
        leader's full barrier.  Lane l owns rows l + 32 r (r < 4) of the CTA's 128 rows; a row's word of a K tile is its
        4 scales."""
        rows_total, k = mA_mkl.shape[0], mA_mkl.shape[1]
        words_per_row = k // (4 * self.sf_vec_size)
        # (row, row_group, K tile) words of the compact rows; (lane, row_group, stage) words of the SF atoms in sSFA.
        words = cute.make_tensor(compact_sfa_words, cute.make_layout((rows_total, 4, words_per_row), stride=(words_per_row, 32 * words_per_row, 1)))
        lines = cute.make_tensor(cute.recast_ptr(sSFA.iterator, dtype=cutlass.Int32), cute.make_layout((32, 4, self.num_ab_stage), stride=(4, 1, 128)))
        group = self.SF_WARP_K_TILES_PER_LOAD
        # Two groups of K tiles in flight: a group's loads are issued right after its slots were stored, 2 groups ahead.
        queue = [cute.make_rmem_tensor(cute.make_layout(4), cutlass.Int32) for _ in range(2 * group)]
        sf_producer_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.num_ab_stage)
        tile_info_consumer_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.num_tile_stage)
        tile_info = cute.make_rmem_tensor((4,), cutlass.Int32)
        is_valid_tile = self._sf_warp_next_tile(sInfo, tile_info, tile_info_pipeline, tile_info_consumer_state, zero)
        tile_info_consumer_state.advance()
        while is_valid_tile:
            k_tile_cnt = tile_info[3]
            token_offset, _ = compute_expert_token_range(padded_offsets, tile_info[0])
            # A 64-bit row: row x words per row passes 2^31 at large M.
            row = cutlass.Int64(token_offset) + cutlass.Int64(tile_info[1]) * self.cta_tile_shape_mnk[0] + cutlass.Int64(lane_idx)
            rows = words[(row, None, None)]
            self._load_compact_sfa_group(queue[:group], rows, 0)
            if group < k_tile_cnt:
                self._load_compact_sfa_group(queue[group:], rows, group)
            sf_producer_state.reset_count()
            # k_tile_cnt % 4 == 0 (K % 512 == 0): whole groups of K tiles.
            for k_tile_base in cutlass.range(0, k_tile_cnt, 2 * group, unroll=1):
                for half in cutlass.range_constexpr(2):
                    if k_tile_base + half * group < k_tile_cnt:
                        for j in cutlass.range_constexpr(group):
                            self._store_compact_sfa_stage(lines, queue[half * group + j], ab_pipeline, sf_producer_state, leader_cta, lane_idx)
                            sf_producer_state.advance()
                        # This group's slots are stored: load the group two ahead into them.
                        if k_tile_base + half * group + 2 * group < k_tile_cnt:
                            self._load_compact_sfa_group(queue[half * group : (half + 1) * group], rows, k_tile_base + half * group + 2 * group)
            is_valid_tile = self._sf_warp_next_tile(sInfo, tile_info, tile_info_pipeline, tile_info_consumer_state, zero)
            tile_info_consumer_state.advance()

    @cute.jit
    def _store_compact_sfa_stage(self, lines, slot, ab_pipeline, state, leader_cta, lane_idx):
        """One K tile: wait for the stage, store this lane's 4 words of the CTA's atom, release them to the leader."""
        ab_pipeline.sync_object_empty.wait(state.index, state.phase)
        # The MMA's tcgen05.cp read this stage through the async proxy: order that before the stores.
        cute.arch.fence_proxy("async.shared", space="cta")
        for row_group in cutlass.range_constexpr(4):
            lines[(lane_idx, row_group, state.index)] = slot[row_group]
        # tcgen05.cp reads the atoms through the async proxy (the peer's from the leader's MMA).
        cute.arch.fence_proxy("async.shared", space="cta")
        cute.arch.sync_warp()
        with cute.arch.elect_one():
            fence_release_sync_restrict_shared_cta_cluster()
            cute.arch.mbarrier_arrive(ab_pipeline.producer_get_barrier(state), leader_cta, relaxed=True, scope=nvvm.MemScopeKind.CLUSTER)

    @cute.jit
    def _load_compact_sfa_group(self, queue, rows, first_k_tile):
        """K tiles ``first_k_tile`` .. + 3 of this lane's 4 rows, one 16-byte L2-only load per row: the producer wrote them
        while this kernel ran, so no L1 line may serve them."""
        for row_group in cutlass.range_constexpr(4):
            vec = cute.arch.load(
                (rows.iterator + cute.crd2idx((row_group, first_k_tile), rows.layout)).llvm_ptr,
                ir.VectorType.get([self.SF_WARP_K_TILES_PER_LOAD], cutlass.Int32.mlir_type),
                cop="cg",
            )
            for j in cutlass.range_constexpr(self.SF_WARP_K_TILES_PER_LOAD):
                queue[j][row_group] = cutlass.Int32(vector.extract(vec, [], [j]))

    @cute.jit
    def _sf_warp_next_tile(self, sInfo, tile_info, tile_info_pipeline, tile_info_consumer_state, zero):
        """Read the next tile_info slot and release it with an arrive that depends on the values read (consume-then-arrive slot release)."""
        tile_info_pipeline.consumer_wait(tile_info_consumer_state)
        for idx in cutlass.range(4, unroll_full=True):
            tile_info[idx] = sInfo[(idx, tile_info_consumer_state.index)]
        consume_then_arrive(tile_info_pipeline.sync_object_empty.get_barrier(tile_info_consumer_state.index), [tile_info[idx] for idx in range(4)], zero)
        return tile_info[0] >= cutlass.Int32(0)


class CompactSfaTmem128Mixin(CompactSfaAcquireMixin):
    """SM107: the compact rows read in the 128-lane SFA TMEM layout.  The kernel sets ``compact_sfa_sf_warp``,
    ``sf_vec_size``, ``cta_group`` and its tiles; calls ``compact_sfa_setup_stages`` right after its stage count,
    ``check_compact_sfa_tensors`` and ``make_compact_sfa_tma`` in ``__call__``; keeps ``num_ab_stage`` box barriers in
    shared memory; counts 2 more producer arrivals per stage on its ab_pipeline (each CTA's handoff); runs
    ``compact_sfa_tma_init``, ``compact_sfa_tma_issue`` and ``compact_sfa_tma_drain`` in its TMA warp, and
    ``compact_sfa_acquire``, ``compact_sfa_copy`` and ``compact_sfa_mma`` in its MMA warp.

    A box is a CTA tile's 128 rows x ``sfa_rows_box_k`` K tiles, loaded by the TMA warp at the box's last K tile into
    the box's stages, on the box's own barrier.  The TMA warp hands the box to the MMA ``sfa_rows_handoff`` K tiles
    later: it waits for that barrier and arrives on the leader's full barrier of each of the box's stages.  Each 16-byte
    column of a box (an image: 128 rows x 16 scale bytes) is one ``tcgen05.cp`` 128x128b into 4 SFA TMEM columns,
    lane r = row r, rotating over the SFA columns' 4-column slots."""

    def compact_sfa_setup_stages(self) -> None:
        """In ``_setup_attributes``, right after the stage count and before the shared memory layouts: the recipe, the
        box, whole boxes of A/B stages and the handoff lag."""
        if not self.compact_sfa_sf_warp:
            return
        if (self.a_dtype.width == 4) != (self.sf_vec_size == 16):
            raise ValueError(f"compact_sfa_sf_warp requires {COMPACT_SFA_RECIPES[32]} with FP8 A or {COMPACT_SFA_RECIPES[16]} with FP4 A, got {self.a_dtype}")
        # A row's scale bytes per K tile: NVFP4 (256-deep K tile) 16, MXFP8 (128-deep K tile) 4.
        self.sfa_rows_ktile_bytes = self.cta_tile_shape_mnk[2] // self.sf_vec_size
        # NVFP4: 2 K tiles = 32 bytes per box, loaded 32-byte swizzled (whole L2 sectors; 16-byte boxes raise the SFA
        # sector traffic).  MXFP8: 4 K tiles = 16 bytes, the TMA's smallest box row.
        self.sfa_rows_box_k = max(2, 16 // self.sfa_rows_ktile_bytes)
        self.sfa_rows_swizzle = cute.make_swizzle(1, 4, 3) if self.sfa_rows_box_k * self.sfa_rows_ktile_bytes == 32 else None
        self.num_ab_stage -= self.num_ab_stage % self.sfa_rows_box_k
        # 3 stages stay the MMA's runway, less half a box.  An MMA that takes each stage as soon as its box lands is
        # slower at short K.
        self.sfa_rows_handoff = self.num_ab_stage - 3 - self.sfa_rows_box_k // 2
        if self.sfa_rows_handoff < 1:
            raise ValueError(f"compact_sfa_sf_warp needs >= {4 + self.sfa_rows_box_k // 2} A/B stages, got {self.num_ab_stage}")

    def check_compact_sfa_tensors(self, a) -> None:
        """In ``__call__`` after ``_setup_attributes``: whole boxes of K (checked when K is static)."""
        if not self.compact_sfa_sf_warp:
            return
        box_depth = self.sfa_rows_box_k * self.cta_tile_shape_mnk[2]
        if cute.is_static(a.shape[1]) and cute.size(a, mode=[1]) % box_depth != 0:
            raise ValueError(f"compact_sfa_sf_warp requires K % {box_depth} == 0, got K = {cute.size(a, mode=[1])}")

    def make_compact_sfa_tma(self, a, sfa):
        """The SFA TMA atom and tensor over the compact rows ``[M, K / sf_vec_size]`` (bytes), one box per load."""
        row_bytes = cute.size(a, mode=[1]) // self.sf_vec_size
        box = (self.cta_tile_shape_mnk[0], self.sfa_rows_box_k * self.sfa_rows_ktile_bytes)
        box_layout = cute.make_layout(box, stride=(box[1], 1))
        if self.sfa_rows_swizzle is not None:
            box_layout = cute.make_composed_layout(self.sfa_rows_swizzle, 0, box_layout)
        rows = cute.make_tensor(sfa.iterator, cute.make_layout((cute.size(a, mode=[0]), row_bytes), stride=(row_bytes, 1)))
        return cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), rows, box_layout, box)

    def _compact_sfa_boxes(self, sSFA):
        """sSFA as (row, box byte, box slot): the box of stages [b * sfa_rows_box_k, (b + 1) * sfa_rows_box_k)."""
        box_bytes = self.sfa_rows_box_k * self.sfa_rows_ktile_bytes
        return cute.make_tensor(
            cute.recast_ptr(sSFA.iterator, self.sfa_rows_swizzle, dtype=self.sf_dtype),
            cute.make_layout((128, box_bytes, self.num_ab_stage // self.sfa_rows_box_k), stride=(box_bytes, 1, 128 * box_bytes)),
        )

    @cute.jit
    def compact_sfa_tma_init(self, sfa_rows_bar, tma_atom_sfa, mSFA_mkl, sSFA):
        """TMA warp, before its tile loop: the box barriers (only this warp waits on them: one arrive with the expected
        bytes per load) and the box TMA partition; returns (smem boxes, gmem boxes by (128-row tile, box))."""
        with cute.arch.elect_one():
            for stage in cutlass.range_constexpr(self.num_ab_stage):
                cute.arch.mbarrier_init(sfa_rows_bar + stage, 1)
        cute.arch.mbarrier_init_fence()
        cute.arch.sync_warp()
        box_bytes = self.sfa_rows_box_k * self.sfa_rows_ktile_bytes
        gmem_boxes = cute.local_tile(mSFA_mkl, (self.cta_tile_shape_mnk[0], box_bytes), (None, None))
        return cpasync.tma_partition(
            tma_atom_sfa, 0, cute.make_layout(1), cute.group_modes(self._compact_sfa_boxes(sSFA), 0, 2), cute.group_modes(gmem_boxes, 0, 2)
        )

    @cute.jit
    def compact_sfa_tma_issue(self, tma_atom_sfa, tRsSFA, tRgSFA, rows_tile, ab_pipeline, sfa_rows_bar, stage, k_tile, issued, done, leader_cta):
        """TMA warp, after K tile ``k_tile``'s A/B loads into ``stage``: at a box's last K tile, load the CTA tile's
        (``rows_tile``) box into its stages; then hand each box to the MMA ``sfa_rows_handoff`` K tiles after its load.
        ``issued`` and ``done`` count the K tiles loaded and handed off over the warp's tiles; returns both."""
        box_k = self.sfa_rows_box_k
        if k_tile % box_k == box_k - 1:
            first_stage = stage + 1 - box_k
            box_bar = sfa_rows_bar + first_stage
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive_and_expect_tx(box_bar, self.cta_tile_shape_mnk[0] * box_k * self.sfa_rows_ktile_bytes)
            cute.copy(tma_atom_sfa, tRgSFA[(None, rows_tile, k_tile // box_k)], tRsSFA[(None, first_stage // box_k)], tma_bar_ptr=box_bar)
            issued = issued + box_k
            if cutlass.const_expr(self.sfa_rows_handoff % box_k == 0):
                # The handoff falls on a load: right after it.
                if issued - done > self.sfa_rows_handoff + box_k - 1:
                    self.compact_sfa_handoff(ab_pipeline, sfa_rows_bar, done, leader_cta)
                    done = done + box_k
        if cutlass.const_expr(self.sfa_rows_handoff % box_k != 0):
            # A box loaded at phase box_k - 1 of its K tiles is handed off at phase (handoff - 1) % box_k, once
            # handoff // box_k later boxes are loaded.
            if k_tile % box_k == (self.sfa_rows_handoff - 1) % box_k and done + self.sfa_rows_handoff // box_k * box_k < issued:
                self.compact_sfa_handoff(ab_pipeline, sfa_rows_bar, done, leader_cta)
                done = done + box_k
        return issued, done

    @cute.jit
    def compact_sfa_tma_drain(self, ab_pipeline, sfa_rows_bar, issued, done, leader_cta):
        """TMA warp, after its last tile: hand the boxes still held to the MMA."""
        while done < issued:
            self.compact_sfa_handoff(ab_pipeline, sfa_rows_bar, done, leader_cta)
            done = done + self.sfa_rows_box_k

    @cute.jit
    def compact_sfa_handoff(self, ab_pipeline, sfa_rows_bar, k_tile, leader_cta):
        """Once the box loaded from K tile ``k_tile`` (a running count) has landed, release its stages to the leader's MMA
        (the module docstring's pattern)."""
        stage = k_tile % self.num_ab_stage
        cute.arch.mbarrier_wait(sfa_rows_bar + stage, (k_tile // self.num_ab_stage) % 2)
        with cute.arch.elect_one():
            fence_release_sync_restrict_shared_cta_cluster()
            for k in cutlass.range_constexpr(self.sfa_rows_box_k):
                cute.arch.mbarrier_arrive(ab_pipeline.sync_object_full.get_barrier(stage + k), leader_cta, relaxed=True, scope=nvvm.MemScopeKind.CLUSTER)

    def compact_sfa_s2t(self, sSFA, sfa_tmem_cols):
        """MMA warp: the ``tcgen05.cp`` 128x128b of an image into 4 SFA TMEM columns (128 lanes x 16 bytes, lane r = row
        r).  ``sfa_tmem_cols``: the SFA's first TMEM column (a 32-bit TMEM pointer).  Returns (tiled copy, the images in
        sSFA by stage // K tiles per image, one destination per 4-column slot)."""
        image = lambda ptr: cute.make_tensor(ptr, cute.make_layout((128, 16), stride=(1 << 18, 1)))
        tiled_copy = tcgen05.make_s2t_copy(
            cute.make_copy_atom(tcgen05.Cp128x128bOp(self.cta_group), self.sf_dtype), image(cute.recast_ptr(sfa_tmem_cols, dtype=self.sf_dtype))
        )
        thr_copy = tiled_copy.get_slice(0)
        images_per_box = self.sfa_rows_box_k * self.sfa_rows_ktile_bytes // 16
        boxes = self._compact_sfa_boxes(sSFA)
        images = cute.make_tensor(
            boxes.iterator,
            cute.make_layout((128, 16, (images_per_box, cute.size(boxes, mode=[2]))), stride=(16 * images_per_box, 1, (16, 128 * 16 * images_per_box))),
        )
        tCsSFA = tcgen05.get_s2t_smem_desc_tensor(tiled_copy, thr_copy.partition_S(images))
        slots = [thr_copy.partition_D(image(cute.recast_ptr(sfa_tmem_cols + 4 * slot, dtype=self.sf_dtype))) for slot in range(self.num_sfa_tmem_cols // 4)]
        return tiled_copy, tCsSFA, slots

    @cute.jit
    def compact_sfa_copy(self, tiled_copy, tCsSFA, slots, sfa_tmem_cols, stage, k_tile, num_kblocks: cutlass.Constexpr):
        """MMA warp, after the stage's acquire: at an image's first K tile, copy it into its slot (the slots rotate, so a
        copy does not overwrite the image the MMAs issued before it read).  Returns K tile ``k_tile``'s SFA as (1, K
        block)."""
        ktiles_per_image = 16 // self.sfa_rows_ktile_bytes
        slot = k_tile // ktiles_per_image % len(slots)
        if k_tile % ktiles_per_image == 0:
            for s in cutlass.range_constexpr(len(slots)):  # a tcgen05.cp destination is static
                if slot == s:
                    cute.copy(tiled_copy, tCsSFA[(None, None, None, stage // ktiles_per_image)], slots[s])
        ktile_cols = self.sfa_rows_ktile_bytes // 4
        first_col = sfa_tmem_cols + 4 * slot + k_tile % ktiles_per_image * ktile_cols
        # (1, K block); MXFP8: 2 scale bytes per K block, the byte within a column the SF id selects.
        return cute.make_tensor(
            cute.recast_ptr(first_col, dtype=self.sf_dtype), cute.make_layout((1, num_kblocks), stride=(0, self.sfa_rows_ktile_bytes // num_kblocks))
        )

    def _compact_sfa_idesc(self):
        """The block-scaled instruction descriptor ``cute.gemm`` builds for this MMA (no SF ids), with the SFA layout bit
        (26) set: lane r of the SFA TMEM columns holds row r's scales."""
        from cutlass.experimental import primitives as prims  # SM107 only: no newer DSL floor for the SM100 kernels

        m, n = self.mma_inst_shape_mn
        scale_format = {cutlass.Float8E8M0FNU: prims.MxScaleFormat.E8M0, cutlass.Float8E4M3FN: prims.MxScaleFormat.UE4M3}.get(
            self.sf_dtype, prims.MxScaleFormat.UE5M3
        )
        fields = dict(
            a_dtype=self.a_dtype,
            b_dtype=self.b_dtype,
            scale_format=int(scale_format),
            a_major=int(self.a_major_mode == OperandMajorMode.MN),
            b_major=int(self.b_major_mode == OperandMajorMode.MN),
            n_dim=n,
            m_dim=m,
            a_sf_layout=1,
        )
        if self.sf_vec_size == 16:
            return prims.Tcgen05MxOmmaInstrDesc.build(k_dim=2, sparsity_version=0, **fields)  # kind::mxf4nvf4, K 128
        return prims.Tcgen05MxInstrDesc.build(k_dim=1, **fields)  # kind::mxf8f6f4, K 64

    @cute.jit
    def compact_sfa_mma(self, acc, a, b, sfa, sfb, accumulate):
        """One block-scaled ``tcgen05.mma`` (cta_group::2) with the SFA in the 128-lane layout.  The MMA atom has no field
        for the layout bit, so this issues the NVVM op with ``_compact_sfa_idesc``, the operands ``cute.gemm`` takes
        (``acc``, ``a``, ``b``: the K block's slices) and the SF ids of the TMEM addresses ORed in as ``cute.gemm`` does."""
        from cutlass.experimental import primitives as prims

        sfa_addr = sfa.iterator.toint()
        sfb_addr = sfb.iterator.toint()
        idesc = cutlass.Int32(self._compact_sfa_idesc()) | ((sfa_addr >> 1) & 0x60000000) | ((sfb_addr >> 26) & 0x30)
        nvfp4 = self.sf_vec_size == 16
        with cute.arch.elect_one():
            prims.tcgen05_mma_block_scale(
                prims.Tcgen05MMAKind.MXF4NVF4 if nvfp4 else prims.Tcgen05MMAKind.MXF8F6F4,
                prims.CTAGroup.CTA_2,
                prims.make_tmem_ptr(acc.iterator.toint(), cutlass.Int32),
                tcgen05.smem_descriptor_to_int(a.iterator),
                tcgen05.smem_descriptor_to_int(b.iterator),
                idesc,
                accumulate,
                prims.make_tmem_ptr(sfa_addr, cutlass.Int32),
                prims.make_tmem_ptr(sfb_addr, cutlass.Int32),
                scale_vec_size=prims.Tcgen05MMABlockScale.BLOCK16 if nvfp4 else prims.Tcgen05MMABlockScale.DEFAULT,
                collector_op=prims.Tcgen05MMACollectorOp.DISCARD,
            )
