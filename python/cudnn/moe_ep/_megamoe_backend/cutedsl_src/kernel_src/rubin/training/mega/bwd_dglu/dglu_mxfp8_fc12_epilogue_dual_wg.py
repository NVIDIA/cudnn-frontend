# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""dGLU epilogue on eight warps (two epilogue warpgroups) for the SM-specialized dispatch.

The kernel with that dispatch (``dispatch_mode`` "sm_specialized", ``token_back_mode`` None: no combine in the kernel)
numbers the CTA so the eight epilogue warps are 0-7 (EWG0 = 0-3, EWG1 = 4-7); warp ``w`` reads TMEM lanes
``32 * (w % 4)``, so each warpgroup sees all 128 accumulator rows. Work split:

* dFC2 tile: EWG ``g`` owns the N32 subtiles ``g, g + 2, g + 4, g + 6``. Each EWG has its own subtile
  NamedBarrier (ids 13 / 14), its own D-store SMEM stage (slots ``[g * S, (g + 1) * S)`` with
  ``S = d_output_slots``; the kernel is built with ``dfc2_d_pipe_stages=2``) and its own one-stage
  ``PipelineTmaStore`` (issued by its warp 0). The preact c_pipeline is consumed in the producer's order by
  both EWGs: the owner reads the stage, the other EWG waits for it to fill and releases it unread (the
  consumer arrive count is 8 warps). Row scales are written per EWG as 2-byte (gate, up) pairs
  (non-interleaved gate/up: single gate / up bytes in the two halves; outputs addressed as ``DgluMxfp8Epilogue``).
* dFC1 tile: for single tiles, EWG0 runs the unchanged tile and EWG1 only joins the accumulator release (count 8 warps
  x 2 CTAs); for dFC1 B-reuse pairs, EWG0 and EWG1 drain the two paired halves in parallel.

The epilogue runs with 200 registers. To keep the dFC2 subtile loop spill-free on every ptxas (13.4 / 13.5), with and
without a gate/up clamp, the subtile (1) widens the bf16 gate / up of the forward recompute in the integer domain,
(2) stores the per-subtile column scales through flat index math and one predicated store, and (3) runs the forward
recompute after the row quantization of d_gate / d_up. All three produce the same values as the 4-warp epilogue.
Memory traffic: each thread reads its preact rows with 128-bit shared loads; the read-once preact TMA loads and the
TMA stores of the col / recompute planes (never read back by this kernel) use L2 EVICT_FIRST.

dFC1 B-reuse pairs (enabled with the kernel's unit ring): a dFC1 work tile is a pair of token blocks in
two consecutive accumulator stages, EWG ``h`` drains half ``h`` with the unchanged M256 tile code and first joins the
release of the other half's stage, so each stage frees as soon as its own EWG has read it.

Without a combine in the kernel (``token_back_mode`` None, the contract of ``DgluMxfp8Epilogue``): dFC1 tiles write
grad_x to the local row pool (``CombinePush.row_layout``) and publish no ``fc2_done`` counter, and dprob is added to
the source rank's plane. The dFC2 -> dFC1 ready publish (each CTA of the pair adds one per dFC2 task to the token
block's ready count, ``dfc2_ready_count``) takes no per-thread
``fence.acq_rel.gpu``: the CTA barrier and the publishing thread's release cover every thread's stores (``run``).
``_run_dfc2_task_tile`` / ``_run_dfc2_subtile`` /
``run`` follow ``DgluMxfp8Epilogue`` (dglu_mxfp8_fc12_epilogue.py); the differences are marked ``DUAL-WG``.
"""

from typing import Optional

import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils.blackwell_helpers as sm100_utils
from cutlass.cute.nvgpu import cpasync, tcgen05
from cutlass.cutlass_dsl import Int32, Int64

from ......helpers.iket_compat import iket
from ......helpers.ptx_helpers import TmaCacheHintEvictFirst, red_async_add_release_gpu_s32, stg_u8, stg_u32
from .....schedulers.fc12_mapping import BlockPhase
from .....schedulers.fc12_mapping import dfc1_pair_half_tile
from ......helpers.act_quant import (
    _scaled_cvt,
    dswiglu_act,
    dswiglu_act_with_recompute,
    quant_sfd_col,
    quant_sfd_row,
    swiglu_act,
)
from .dglu_mxfp8_fc12_epilogue import (
    DgluMxfp8Epilogue,
    EpilogueTileN,
    Fc2OutputDest,
    Fc1EpilogueOutputTileN,
    WarpThreadCount,
    dprob_reduce_gmem,
)

class DgluMxfp8DualWgEpilogue(DgluMxfp8Epilogue):
    """8-warp dGLU epilogue (see module docstring). ``warp_idx`` / ``tidx`` passed to ``run`` are CTA-level."""

    # The preact (C) rows are read once: the c_load warp loads them with L2 EVICT_FIRST. The col / recompute planes,
    # which this kernel never reads back, are stored with EVICT_FIRST too (``tma_store_dfc2_outputs``); grad_y1 is
    # the dFC1 A operand and keeps the default policy. Same data, same order.
    preact_load_cache_policy = TmaCacheHintEvictFirst

    def __init__(self, **kwargs) -> None:
        # DualWG requires early accumulator release; default to True and reject explicit False so direct
        # construction can never silently hang.
        kwargs.setdefault("dfc2_acc_early_release", True)
        super().__init__(**kwargs)
        if not self._dfc2_acc_early_release:
            raise ValueError("DgluMxfp8DualWgEpilogue requires dfc2_acc_early_release=True")
        self._ewg_warps = 4
        self._ewg_threads = self._ewg_warps * WarpThreadCount
        if len(self._epilogue_warp_ids) != 2 * self._ewg_warps:
            raise ValueError(
                f"DgluMxfp8DualWgEpilogue requires {2 * self._ewg_warps} epilogue warps, "
                f"got {len(self._epilogue_warp_ids)}"
            )
        self._ewg_count = len(self._epilogue_warp_ids) // self._ewg_warps
        # Free NamedBarrier ids: 0 sync_threads, 1 epilogue tile boundary, 2/3 TMEM alloc/dealloc, 9-12 token comm;
        # EWGs 0 and 1 take ids _ewg_subtile_bar_base_id + ewg (13 and 14).
        self._ewg_subtile_bar_base_id = 13
        # dFC1 pair halves read TMEM this many subtiles ahead of quantize+store and release their stage after its last
        # read instead of after its last store (the next pair's MMA needs both stages).
        self._dfc1_pair_prefetch = 1
        # Partial last dFC2 N tile: each EWG runs at least two subtiles, the same count (an odd valid count or one
        # below four also runs the next, out-of-range subtiles). Two per EWG keep the dprob exchange ordered: EWG1's
        # second preact stage of a tile is refilled only after EWG0 released it in that tile, i.e. after EWG0 read
        # EWG1's partial of the tile before (``run``). An out-of-range subtile's accumulator columns and preact rows
        # are zero (TMA zero fill past the N extent), its stores are clipped at the tensor bounds and its scales
        # predicated off; the c_load warp loads the same count (``dfc2_valid_subtile_cnt``).
        if self._dfc2_partial_subtile_cnt != 0:
            self._dfc2_partial_subtile_cnt = max(
                2 * self._ewg_count, self._dfc2_partial_subtile_cnt + self._dfc2_partial_subtile_cnt % self._ewg_count)

    @cute.jit
    def _quant_col(self, src: cute.Tensor, dst: cute.Tensor, norm_const):
        return quant_sfd_col(
            src, dst, norm_const, self._sf_vec_size, self.sf_dtype, self.fc1_output_dtype,
        )

    @cute.jit
    def _run_dfc2_task_tile(
        self,
        work_tile_info,
        tmem_acc_tensor: cute.Tensor,
        acc_pipeline,
        acc_consumer_state,
        sched_ext,
        gmem_fc1_output: cute.Tensor,
        gmem_fc1_output_sf: cute.Tensor,
        tma_atom_fc1_recompute: cute.CopyAtom,
        gmem_fc1_recompute: cute.Tensor,
        gmem_fc1_recompute_sf: cute.Tensor,
        tma_atom_fc1_col_output: cute.CopyAtom,
        gmem_fc1_col_output: cute.Tensor,
        gmem_fc1_col_output_sf: cute.Tensor,
        c_pipeline,
        smem_preact_buffer: cute.Tensor,
        c_consumer_state,
        smem_d_buffer: cute.Tensor,
        tma_atom_grad_y1: cute.CopyAtom,
        warp_idx: int,
        tidx,
        norm_const,
        gmem_topk_scores: cute.Tensor,
        gmem_beta: cute.Tensor,
        d_pipeline,
        ewg,
        dprob_exchange,
        col_sf_stage,
    ):
        """dfc2 task-tile — c_pipeline CONSUMER.

        DUAL-WG: ``warp_idx`` / ``tidx`` are warpgroup-local (0-3 / 0-127); ``ewg`` is the epilogue warpgroup and
        ``d_pipeline`` that warpgroup's one-stage TMA-store pipeline. Returns ``(c_consumer_state, dprob, dprob_row)``:
        EWG1 stores its partial dprob into ``dprob_exchange`` (SMEM, one Float32 per tile row) and EWG0 returns its
        own partial and the row's receive-pool index (-1: no add) for ``run`` to merge and add once the task barrier
        has passed.
        """
        real_fc1_output, _    = sched_ext.get_gmem_tensor("d",   gmem_fc1_output,    work_tile_info)
        real_fc1_output_sf, _ = sched_ext.get_gmem_tensor("sfd", gmem_fc1_output_sf, work_tile_info)
        if cutlass.const_expr(self._dfc2_recompute):
            real_fc1_recompute, _    = sched_ext.get_gmem_tensor("recompute",   gmem_fc1_recompute,    work_tile_info)
            real_fc1_recompute_sf, _ = sched_ext.get_gmem_tensor("sfrecompute", gmem_fc1_recompute_sf, work_tile_info)
        else:
            real_fc1_recompute = None
            real_fc1_recompute_sf = None
        if cutlass.const_expr(self._dfc2_col_output):
            real_fc1_col_output, _    = sched_ext.get_gmem_tensor("col_output",   gmem_fc1_col_output,    work_tile_info)
            real_fc1_col_output_sf, _ = sched_ext.get_gmem_tensor("sfcol_output", gmem_fc1_col_output_sf, work_tile_info)
        else:
            real_fc1_col_output = None
            real_fc1_col_output_sf = None

        acc_pipeline.consumer_wait(acc_consumer_state)
        iket.range_push("mxfp8_dfc2_epi_tile")

        subtile_cnt = self._cta_tile_n // EpilogueTileN  # 8 (256 / 32)
        # DUAL-WG: this EWG owns subtiles ewg, ewg + 2, ...; TMEM view starts at its first one.
        tmem_t = self._subtile_dfc12_tmem_tensor(
            tmem_acc_tensor, ewg, warp_idx,
        )
        tmem_forward_cols = self._ewg_count * EpilogueTileN
        d_slot = cutlass.Int32(self._d_output_slots) * ewg

        thread_in_warp = tidx % WarpThreadCount
        token_row_in_cta = cutlass.Int32(warp_idx * WarpThreadCount) + thread_in_warp
        valid_tokens = work_tile_info.valid_tokens_in_cta_tile
        expert_local_token_idx = (
            work_tile_info.tile_m_idx * cutlass.Int32(self._cta_tile_m) + token_row_in_cta
        )

        # beta / prob / dprob setup
        beta_val = gmem_beta[work_tile_info.expert_idx]
        # mProb: load from topk_scores for valid tokens; default 1.0 (unused) for invalid.
        rmem_prob = cute.make_rmem_tensor(cute.make_layout(1).shape, self.acc_dtype)
        rmem_prob[0] = cutlass.Float32(1.0)
        if token_row_in_cta < valid_tokens:
            real_topk, _ = sched_ext.get_gmem_tensor("topk", gmem_topk_scores, work_tile_info)
            rmem_prob[0] = real_topk[expert_local_token_idx]

        # Output col-strips per N-tile.
        n_col_strips_per_tile = (self._cta_tile_n * 2) // EpilogueTileN
        base_token_tile = work_tile_info.tile_m_idx  # 128-row tile index

        # DUAL-WG: one subtile barrier per EWG (the CTA-wide id 1 stays the task-tile boundary).
        _epilog_sync = pipeline.NamedBarrier(
            barrier_id=cutlass.Int32(self._ewg_subtile_bar_base_id) + ewg,
            num_threads=self._ewg_threads,
        )

        # Build tiled copies for SMEM↔REG (reference pattern).
        copy_atom_t2r = sm100_utils.get_tmem_load_op(
            self._mma_tiler,
            self.fc1_output_layout,
            self.fc1_output_dtype,
            self.acc_dtype,
            self.d_epi_tile,
            self._use_2cta_instrs,
        )
        tAcc_epi = cute.flat_divide(
            tmem_acc_tensor[((None, None), 0, 0)],
            self.d_epi_tile,
        )
        tiled_copy_t2r = tcgen05.make_tmem_copy(copy_atom_t2r, tAcc_epi[(None, None, 0, 0)])

        r_layout = cute.make_layout(((1, EpilogueTileN,), 1, 1,), stride=((0, 1,), 0, 0,))
        r_gate_bf = cute.make_rmem_tensor(r_layout, cutlass.BFloat16)
        r_up_bf   = cute.make_rmem_tensor(r_layout, cutlass.BFloat16)
        copy_atom_r2s = sm100_utils.get_smem_store_op(
            self.fc1_output_layout, self.fc1_output_dtype, self.acc_dtype, tiled_copy_t2r
        )
        tiled_copy_r2s = cute.make_tiled_copy_D(copy_atom_r2s, tiled_copy_t2r)

        # Partial last dFC2 N tile: runs ``dfc2_valid_subtile_cnt`` N32 subtiles (rounded up to whole EWG pairs and at
        # least 4 subtiles in ``__init__``; the preact loader issues the exact same count); each EWG takes its half and
        # releases the accumulator stage on the last pair. Full tiles keep the constant trip count.
        ewg_iters = subtile_cnt // self._ewg_count
        last_pair_start = None
        if cutlass.const_expr(self._dfc2_partial_subtile_cnt != 0):
            valid_subtiles = self.dfc2_valid_subtile_cnt(work_tile_info.tile_n_idx)
            ewg_iters = valid_subtiles // cutlass.Int32(self._ewg_count)
            last_pair_start = valid_subtiles - cutlass.Int32(self._ewg_count)

        loop_kwargs = dict(
            ewg_iters=ewg_iters,
            last_pair_start=last_pair_start,
            tmem_t=tmem_t,
            tmem_forward_cols=tmem_forward_cols,
            smem_d_buffer=smem_d_buffer,
            tiled_copy_r2s=tiled_copy_r2s,
            smem_preact_buffer=smem_preact_buffer,
            c_pipeline=c_pipeline,
            c_consumer_state=c_consumer_state,
            acc_pipeline=acc_pipeline,
            acc_consumer_state=acc_consumer_state,
            r_gate_bf=r_gate_bf,
            r_up_bf=r_up_bf,
            work_tile_info=work_tile_info,
            warp_idx=warp_idx,
            tidx=tidx,
            norm_const=norm_const,
            real_fc1_output=real_fc1_output,
            real_fc1_output_sf=real_fc1_output_sf,
            real_fc1_recompute_sf=real_fc1_recompute_sf,
            real_fc1_recompute=real_fc1_recompute,
            real_fc1_col_output_sf=real_fc1_col_output_sf,
            real_fc1_col_output=real_fc1_col_output,
            beta_val=beta_val,
            prob=rmem_prob[0],
            epilog_sync=_epilog_sync,
            d_pipeline=d_pipeline,
            ewg=ewg,
            d_slot=d_slot,
            valid_tokens=valid_tokens,
            n_col_strips_per_tile=n_col_strips_per_tile,
            base_token_tile=base_token_tile,
            tma_atom_grad_y1=tma_atom_grad_y1,
            tma_atom_fc1_col_output=tma_atom_fc1_col_output,
            tma_atom_fc1_recompute=tma_atom_fc1_recompute,
            col_sf_stage=col_sf_stage,
        )
        # Pre-bind for CuTeDSL dynamic ``beta_val == 1.0`` control flow.
        dprob = cutlass.Float32(0.0)
        if cutlass.const_expr(self._dfc2_recompute and self._act_func == "swiglu"):
            if beta_val == cutlass.Float32(1.0):
                c_consumer_state, dprob = self._run_dfc2_subtile_loop(
                    fused_recompute=True, **loop_kwargs
                )
            else:
                c_consumer_state, dprob = self._run_dfc2_subtile_loop(
                    fused_recompute=False, **loop_kwargs
                )
        else:
            c_consumer_state, dprob = self._run_dfc2_subtile_loop(
                fused_recompute=False, **loop_kwargs
            )

        # dprob of the row's (source rank, token, top-k) slot: EWG1 stashes its partial sum in SMEM and EWG0 merges
        # both EWGs into one remote add per row after the task barrier in ``run``.
        dprob_row = cutlass.Int32(-1)
        if ewg == cutlass.Int32(1):
            dprob_exchange[token_row_in_cta] = dprob
        elif token_row_in_cta < valid_tokens:
            dprob_row = (
                work_tile_info.cumulative_data_physical_row
                + work_tile_info.tile_m_idx * cutlass.Int32(self._cta_tile_m)
                + token_row_in_cta
            )
        iket.range_pop()
        return c_consumer_state, dprob, dprob_row

    @cute.jit
    def _add_dprob_remote(self, token_comm_args, pool_token_global, dprob) -> None:
        """One system-scope relaxed add of ``dprob`` into the source rank's dprob slot of a receive-pool row."""
        dprob_output_dest = Fc2OutputDest(
            tensor=token_comm_args.dprob_output,
            metadata=cute.recast_tensor(token_comm_args.token_src_metadata, cutlass.Uint32),
            peer_rank_ptr_mapper=token_comm_args.peer_rank_ptr_mapper,
        )
        dprob_reduce_gmem(
            dprob_output_dest.resolve_token_row(pool_token_global),
            dprob,
            True,
            cutlass.Int32(0),
            system_scope=True,
        )

    @cute.jit
    def _dfc2_skip_c(self, c_pipeline, c_consumer_state):
        """DUAL-WG: release the other EWG's preact stage unread (after it has filled, so arrivals stay in phase)."""
        c_pipeline.consumer_wait(c_consumer_state)
        c_pipeline.consumer_release(c_consumer_state)
        c_consumer_state.advance()
        return c_consumer_state

    @cute.jit
    def _stg_sf_dfc2_subtile(
        self,
        sf_pair: Int32,
        real_fc1_output_sf: cute.Tensor,
        work_tile_info,
        tidx,
        valid_inter,
        ewg,
        subtile_iter,
    ) -> None:
        """DUAL-WG per-subtile ``_stg_sf_dfc2``. Interleaved: each 128-col region holds subtiles 2r (gate, up) and
        2r + 1 (gate, up); this EWG stores the 2-byte (gate, up) pair of its subtile at byte offset 2 * ewg.
        Non-interleaved: the gate scales of subtiles 4r..4r+3 fill gate region r and the up scales the region
        ``intermediate`` columns later; this EWG stores the gate and the up byte of its subtile (byte
        ``subtile % 4``)."""
        if tidx < work_tile_info.valid_tokens_in_cta_tile:
            token_idx = (
                work_tile_info.tile_m_idx * cutlass.Int32(self._cta_tile_m) + tidx
            )
            if cutlass.const_expr(self._gate_up_interleaved):
                region_col = (
                    work_tile_info.tile_n_idx * cutlass.Int32(self._cta_tile_n * 2)
                    + subtile_iter * cutlass.Int32(Fc1EpilogueOutputTileN)
                )
                if region_col < valid_inter:
                    sf_base = cute.local_tile(
                        real_fc1_output_sf, (1, 1, 1),
                        (token_idx, region_col, cutlass.Int32(0)),
                    )
                    sf_ptr = cute.make_ptr(
                        cutlass.Uint16,
                        sf_base.iterator.toint() + Int64(2) * Int64(ewg),
                        cute.AddressSpace.gmem,
                        assumed_align=2,
                    )
                    cute.make_tensor(sf_ptr, cute.make_layout(1))[0] = cutlass.Uint16(sf_pair)
            else:
                half_inter = valid_inter // cutlass.Int32(2)
                tile_col = work_tile_info.tile_n_idx * cutlass.Int32(self._cta_tile_n)
                # This EWG's subtile 2j + ewg: region j // 2 of the tile's gate (up) half, byte (2j + ewg) % 4.
                region_col = tile_col + (subtile_iter >> cutlass.Int32(1)) * cutlass.Int32(Fc1EpilogueOutputTileN)
                pair_half = subtile_iter & cutlass.Int32(1)
                byte = Int64(pair_half * cutlass.Int32(2)) + Int64(ewg)
                valid = Int32(
                    region_col + pair_half * cutlass.Int32(2 * EpilogueTileN) + ewg * cutlass.Int32(EpilogueTileN)
                    < half_inter
                )
                gate_base = cute.local_tile(
                    real_fc1_output_sf, (1, 1, 1), (token_idx, region_col, cutlass.Int32(0)),
                )
                up_base = cute.local_tile(
                    real_fc1_output_sf, (1, 1, 1), (token_idx, region_col + half_inter, cutlass.Int32(0)),
                )
                stg_u8(gate_base.iterator.toint() + byte, sf_pair & cutlass.Int32(0xFF), valid)
                stg_u8(up_base.iterator.toint() + byte, sf_pair >> cutlass.Int32(8), valid)

    @cute.jit
    def _tma_store_tile_evict_first(self, smem_tile: cute.Tensor, tma_atom: cute.CopyAtom,
                                    gmem_tile: cute.Tensor) -> None:
        """``_tma_store_tile`` with an L2 EVICT_FIRST cache policy."""
        tma_smem_src, tma_gmem_dst = cpasync.tma_partition(
            tma_atom, 0, cute.make_layout(1), cute.group_modes(smem_tile, 0, 2), cute.group_modes(gmem_tile, 0, 2),
        )
        cute.copy(tma_atom, tma_smem_src, tma_gmem_dst, cache_policy=cutlass.Int64(TmaCacheHintEvictFirst))

    @cute.jit
    def _run_dfc2_subtile_loop(
        self,
        *,
        fused_recompute: bool,
        ewg_iters,
        last_pair_start,
        tmem_t,
        tmem_forward_cols,
        smem_d_buffer,
        tiled_copy_r2s,
        smem_preact_buffer,
        c_pipeline,
        c_consumer_state,
        acc_pipeline,
        acc_consumer_state,
        r_gate_bf,
        r_up_bf,
        work_tile_info,
        warp_idx,
        tidx,
        norm_const,
        real_fc1_output,
        real_fc1_output_sf,
        real_fc1_recompute_sf,
        real_fc1_recompute,
        real_fc1_col_output_sf,
        real_fc1_col_output,
        beta_val,
        prob,
        epilog_sync,
        d_pipeline,
        ewg,
        d_slot,
        valid_tokens,
        n_col_strips_per_tile,
        base_token_tile,
        tma_atom_grad_y1,
        tma_atom_fc1_col_output,
        tma_atom_fc1_recompute,
        col_sf_stage,
    ):
        dprob = cutlass.Float32(0.0)
        valid_inter = real_fc1_output.shape[1]
        for i in cutlass.range(0, ewg_iters, 1):
            subtile_iter = cutlass.Int32(i)
            subtile_idx = subtile_iter * cutlass.Int32(self._ewg_count) + ewg
            c_consumer_state, subtile_dprob = self._run_dfc2_subtile(
                subtile_idx=subtile_idx,
                subtile_iter=subtile_iter,
                last_pair_start=last_pair_start,
                t_subtile=tmem_t,
                smem_d=smem_d_buffer,
                tiled_copy_r2s=tiled_copy_r2s,
                smem_preact=smem_preact_buffer,
                c_pipeline=c_pipeline,
                c_consumer_state=c_consumer_state,
                acc_pipeline=acc_pipeline,
                acc_consumer_state=acc_consumer_state,
                r_gate_bf=r_gate_bf,
                r_up_bf=r_up_bf,
                work_tile_info=work_tile_info,
                warp_idx=warp_idx,
                tidx=tidx,
                norm_const=norm_const,
                real_fc1_output_sf=real_fc1_output_sf,
                valid_inter=valid_inter,
                real_fc1_recompute_sf=real_fc1_recompute_sf,
                real_fc1_recompute=real_fc1_recompute,
                real_fc1_col_output_sf=real_fc1_col_output_sf,
                real_fc1_col_output=real_fc1_col_output,
                beta=beta_val,
                prob=prob,
                epilog_sync=epilog_sync,
                d_pipeline=d_pipeline,
                ewg=ewg,
                d_slot=d_slot,
                fused_recompute=fused_recompute,
                col_sf_stage=col_sf_stage,
            )
            dprob = dprob + subtile_dprob

            tmem_t = self._advance_fc2_tmem_tensor(tmem_t, tmem_forward_cols)

            cute.arch.fence_proxy("async.shared", space="cta")
            epilog_sync.arrive_and_wait()

            store_valid_tokens = valid_tokens
            if cutlass.const_expr(self._gate_up_interleaved):
                gate_col_idx = (
                    work_tile_info.tile_n_idx * cutlass.Int32(n_col_strips_per_tile)
                    + subtile_idx * cutlass.Int32(2)
                )
                up_col_idx = gate_col_idx + cutlass.Int32(1)
            else:
                half_col_strips = real_fc1_output.shape[1] // cutlass.Int32(2 * EpilogueTileN)
                gate_col_idx = (
                    work_tile_info.tile_n_idx * cutlass.Int32(self._cta_tile_n // EpilogueTileN)
                    + subtile_idx
                )
                up_col_idx = gate_col_idx + half_col_strips
                if gate_col_idx >= half_col_strips:
                    store_valid_tokens = cutlass.Int32(0)
            g_gate = cute.local_tile(
                real_fc1_output,
                (self._cta_tile_m, EpilogueTileN, 1),
                (base_token_tile, gate_col_idx, cutlass.Int32(0)),
            )[(None, None, 0)]
            g_up = cute.local_tile(
                real_fc1_output,
                (self._cta_tile_m, EpilogueTileN, 1),
                (base_token_tile, up_col_idx, cutlass.Int32(0)),
            )[(None, None, 0)]
            g_col_gate = None
            g_col_up = None
            if cutlass.const_expr(self._dfc2_col_output):
                g_col_gate = cute.local_tile(
                    real_fc1_col_output,
                    (self._cta_tile_m, EpilogueTileN, 1),
                    (base_token_tile, gate_col_idx, cutlass.Int32(0)),
                )[(None, None, 0)]
                g_col_up = cute.local_tile(
                    real_fc1_col_output,
                    (self._cta_tile_m, EpilogueTileN, 1),
                    (base_token_tile, up_col_idx, cutlass.Int32(0)),
                )[(None, None, 0)]
            g_recompute = None
            if cutlass.const_expr(self._dfc2_recompute):
                recompute_col_idx = (
                    work_tile_info.tile_n_idx
                    * cutlass.Int32(self._cta_tile_n // EpilogueTileN)
                    + subtile_idx
                )
                g_recompute = cute.local_tile(
                    real_fc1_recompute,
                    (self._cta_tile_m, EpilogueTileN, 1),
                    (base_token_tile, recompute_col_idx, cutlass.Int32(0)),
                )[(None, None, 0)]
            if warp_idx == self._epilogue_warp_ids[0]:
                self.tma_store_dfc2_outputs(
                    smem_d_buffer,
                    tma_atom_grad_y1,
                    g_gate,
                    g_up,
                    tma_atom_fc1_col_output,
                    g_col_gate,
                    g_col_up,
                    tma_atom_fc1_recompute,
                    g_recompute,
                    store_valid_tokens,
                    d_pipeline,
                    d_slot,
                )
        return c_consumer_state, dprob

    @cute.jit
    def tma_store_dfc2_outputs(
        self,
        smem_d_buffer: cute.Tensor,
        tma_atom_grad_y1: cute.CopyAtom,
        g_gate_2d: cute.Tensor,
        g_up_2d: cute.Tensor,
        tma_atom_col_output: cute.CopyAtom,
        g_col_gate_2d,
        g_col_up_2d,
        tma_atom_recompute: cute.CopyAtom,
        g_recompute_2d,
        valid_tokens,
        d_pipeline,
        d_slot,
    ) -> None:
        """DUAL-WG: commit grad_y1 in its own bulk group so task-end publish waits only for
        grad_y1 (dFC1 A operand); col / recompute planes use L2 EVICT_FIRST in the trailing aux group."""
        if valid_tokens > cutlass.Int32(0):
            self._tma_store_tile(cute.slice_(smem_d_buffer, (None, None, d_slot)), tma_atom_grad_y1, g_gate_2d)
            self._tma_store_tile(
                cute.slice_(smem_d_buffer, (None, None, d_slot + cutlass.Int32(1))), tma_atom_grad_y1, g_up_2d,
            )
        cute.arch.cp_async_bulk_commit_group()
        if valid_tokens > cutlass.Int32(0):
            next_slot = d_slot + cutlass.Int32(2)
            if cutlass.const_expr(self._dfc2_col_output):
                self._tma_store_tile_evict_first(
                    cute.slice_(smem_d_buffer, (None, None, next_slot)), tma_atom_col_output, g_col_gate_2d,
                )
                self._tma_store_tile_evict_first(
                    cute.slice_(smem_d_buffer, (None, None, next_slot + cutlass.Int32(1))),
                    tma_atom_col_output, g_col_up_2d,
                )
                next_slot = next_slot + cutlass.Int32(2)
            if cutlass.const_expr(self._dfc2_recompute):
                self._tma_store_tile_evict_first(
                    cute.slice_(smem_d_buffer, (None, None, next_slot)), tma_atom_recompute, g_recompute_2d,
                )
        d_pipeline.producer_commit()

    @cute.jit
    def _dfc2_load_c_rows(self, c_pipeline, c_consumer_state, smem_preact, token_row, r_gate_bf, r_up_bf):
        """DUAL-WG ``_dfc2_load_c``: this thread's 32-element gate / up preact rows (row = TMEM lane = token row, the
        accumulator mapping) with four 128-bit loads each (swizzle-safe 8-element segments, as
        ``_store_aux_row_smem``) instead of the tiled element copy. Same values."""
        c_pipeline.consumer_wait(c_consumer_state)
        c_slot = 2 * c_consumer_state.index
        load_atom = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), cutlass.BFloat16, num_bits_per_copy=128)
        for p in cutlass.range_constexpr(2):
            s_row = cute.slice_(smem_preact, (token_row, None, c_slot + p))
            r_dst = r_gate_bf if p == 0 else r_up_bf
            r_flat = cute.make_tensor(r_dst.iterator, cute.make_layout(EpilogueTileN))
            s_seg = cute.zipped_divide(s_row, (8,))
            r_seg = cute.zipped_divide(r_flat, (8,))
            for seg in cutlass.range_constexpr(EpilogueTileN // 8):
                cute.copy(load_atom, cute.coalesce(s_seg[None, seg]), cute.coalesce(r_seg[None, seg]))
        cute.arch.fence_proxy("async.shared", space="cta")
        c_pipeline.consumer_release(c_consumer_state)
        c_consumer_state.advance()
        return c_consumer_state

    @cute.jit
    def _widen_bf16(self, r_bf: cute.Tensor, r_layout_shape):
        """bf16 fragment -> f32 fragment for the dFC2 forward recompute, widened in the integer domain (bits << 16:
        exact, the same values as ``.to(Float32)``). With a gate/up clamp, LLVM otherwise narrows
        ``fmin(fpext(bf16), clamp)`` to ``fpext(min.bf16)``: scalar bf16 min / max on 16-bit registers, written by ptxas
        as merges into half of a 32-bit register. A merge reads the old register, so ~50 registers stayed falsely
        live around the whole subtile loop."""
        r_bits = cute.make_rmem_tensor(r_layout_shape, cutlass.Uint32)
        packed = cute.recast_tensor(r_bf, cutlass.Uint32)
        for k in cutlass.range_constexpr(cute.size(r_bf) // 2):
            r_bits[2 * k] = packed[k] << cutlass.Uint32(16)
            r_bits[2 * k + 1] = packed[k] & cutlass.Uint32(0xFFFF0000)
        return cute.recast_tensor(r_bits, self.acc_dtype)

    @cute.jit
    def _sf_u8(self, sf_value) -> cutlass.Uint8:
        r_sf = cute.make_rmem_tensor(cute.make_layout(1).shape, self.sf_dtype)
        r_sf[0] = sf_value.to(self.sf_dtype)
        return cute.recast_tensor(r_sf, cutlass.Uint8)[0]

    @cute.jit
    def _sf_byte(self, sf_value) -> Int32:
        return Int32(self._sf_u8(sf_value))

    @cute.jit
    def _stg_col_sf_atom_u32(self, real_sf: cute.Tensor, token_atom, feature, valid, packed_u32) -> None:
        """Coalesced 4-byte store of all four ``token_bank`` bytes (0..3) of one feature column's SF atom."""
        feature_atom = feature >> cutlass.Int32(7)
        feature_bank = (feature >> cutlass.Int32(5)) & cutlass.Int32(3)
        feature_lane = feature & cutlass.Int32(31)
        atom_byte0 = feature_lane * cutlass.Int32(16) + feature_bank * cutlass.Int32(4)
        in_bounds = (valid & (feature_atom < real_sf.shape[0])) & (token_atom < real_sf.shape[1])
        pointer = real_sf.iterator + cute.crd2idx((feature_atom, token_atom, atom_byte0), real_sf.layout)
        stg_u32(pointer.toint(), packed_u32, Int32(in_bounds))

    @cute.jit
    def _run_dfc2_subtile(
        self,
        subtile_idx,
        subtile_iter,
        t_subtile: cute.Tensor,
        smem_d: cute.Tensor,
        tiled_copy_r2s,
        smem_preact: cute.Tensor,
        c_pipeline,
        c_consumer_state,
        acc_pipeline,
        acc_consumer_state,
        r_gate_bf: cute.Tensor,
        r_up_bf: cute.Tensor,
        work_tile_info,
        warp_idx: int,
        tidx,
        norm_const,
        real_fc1_output_sf: cute.Tensor,
        valid_inter,
        real_fc1_recompute_sf: cute.Tensor,
        real_fc1_recompute: cute.Tensor,
        real_fc1_col_output_sf: cute.Tensor,
        real_fc1_col_output: cute.Tensor,
        beta: cutlass.Float32,
        prob: cutlass.Float32,
        epilog_sync,
        d_pipeline,
        ewg,
        d_slot,
        col_sf_stage,
        last_pair_start=None,
        fused_recompute: bool = False,
    ):
        iket.range_push("mxfp8_dfc2_epilogue_subtile")
        EN = EpilogueTileN

        r_layout = cute.make_layout((((EN,), 1),), stride=(((1,), 0),))
        atom_t2r = cute.make_copy_atom(
            tcgen05.Ld32x32bOp(tcgen05.Repetition.x32), self.acc_dtype,
        )
        r_acc = cute.make_rmem_tensor(r_layout.shape, self.acc_dtype)
        cute.copy(atom_t2r, t_subtile, r_acc)
        if cutlass.const_expr(self._dfc2_acc_early_release and last_pair_start is not None):
            # Partial last N tile: the last valid pair ends the stage (each EWG's last valid subtile).
            if subtile_idx >= last_pair_start:
                self._acc_pipeline_consumer_release(
                    acc_pipeline, acc_consumer_state, True
                )
        elif cutlass.const_expr(self._dfc2_acc_early_release):
            # DUAL-WG: the last subtile THIS EWG reads (6 for EWG0, 7 for EWG1); each thread arrives once.
            if subtile_idx >= cutlass.Int32(self._cta_tile_n // EpilogueTileN - self._ewg_count):
                # This is the final N32 TMEM read for the stage.  The view
                # fence keeps the loaded register fragment valid before the
                # producer is allowed to recycle the accumulator stage.
                self._acc_pipeline_consumer_release(
                    acc_pipeline, acc_consumer_state, True
                )

        thread_in_warp = tidx % WarpThreadCount
        token_row_in_cta = cutlass.Int32(warp_idx * WarpThreadCount) + thread_in_warp
        valid_tokens = work_tile_info.valid_tokens_in_cta_tile
        subtile_dprob = cutlass.Float32(0.0)

        # load c from shared memory to registers
        # DUAL-WG: the c_load warp fills one stage per subtile in subtile order; EWG1 first releases EWG0's
        # stage, EWG0 releases EWG1's right after reading its own.
        if ewg == cutlass.Int32(1):
            c_consumer_state = self._dfc2_skip_c(c_pipeline, c_consumer_state)
        c_consumer_state = self._dfc2_load_c_rows(
            c_pipeline, c_consumer_state, smem_preact, token_row_in_cta, r_gate_bf, r_up_bf,
        )
        if ewg == cutlass.Int32(0):
            c_consumer_state = self._dfc2_skip_c(c_pipeline, c_consumer_state)

        # c_gate / c_up declared outside the validity guard: stmatrix (tiled_copy_r2s)
        # is warp-cooperative and all threads must call it regardless of token validity.
        c_shape = cute.make_layout(((1, EN,), 1, 1), stride=((0, 1,), 0, 0)).shape
        c_gate = cute.make_rmem_tensor(c_shape, self.fc1_output_dtype)
        c_up   = cute.make_rmem_tensor(c_shape, self.fc1_output_dtype)
        # c_recompute: flat MXFP8 row for token-major output staging
        c_recompute = cute.make_rmem_tensor(cute.make_layout(EN).shape, self.fc1_output_dtype)

        # Zero invalid rows' inputs (their r_acc/r_gate_bf/r_up_bf are padding garbage) so
        # the warp-wide column amax is not polluted and no NaN propagates into the reduction.
        if token_row_in_cta >= valid_tokens:
            for j in cutlass.range_constexpr(EN):
                r_acc[j] = self.acc_dtype(0.0)
                r_gate_bf[j] = cutlass.BFloat16(0.0)
                r_up_bf[j] = cutlass.BFloat16(0.0)

        # dswiglu backward: acc(grad_h) x (gate, up) -> (d_gate, d_up) ----
        d_gate = cute.make_rmem_tensor(r_layout.shape, self.acc_dtype)
        d_up = cute.make_rmem_tensor(r_layout.shape, self.acc_dtype)
        if cutlass.const_expr(self._act_func == "swiglu" and fused_recompute):
            subtile_dprob = dswiglu_act_with_recompute(
                d_gate, d_up, r_acc, r_gate_bf, r_up_bf, beta, prob, self._gate_up_clamp
            )
        elif cutlass.const_expr(self._act_func == "swiglu"):
            subtile_dprob = dswiglu_act(
                d_gate, d_up, r_acc, r_gate_bf, r_up_bf, beta, prob, self._gate_up_clamp
            )

        # Quantize d_gate (col then row) before d_up so d_gate's 32 f32 registers die before d_up's
        # quantization temporaries are allocated. On sm_107a UE8M0 (_scaled_cvt=True), quant_sfd_col does
        # not mutate its input so we pass d_gate / d_up directly; otherwise copy first.
        if cutlass.const_expr(self._dfc2_col_output):
            if cutlass.const_expr(_scaled_cvt(self.sf_dtype)):
                d_gate_col = d_gate
            else:
                d_gate_col = cute.make_rmem_tensor(r_layout.shape, self.acc_dtype)
                for j in cutlass.range_constexpr(EN):
                    d_gate_col[j] = d_gate[j]
            c_gate_col = cute.make_rmem_tensor(cute.make_layout(EN).shape, self.fc1_output_dtype)
            qg_col = self._quant_col(d_gate_col, c_gate_col, norm_const)
            sf_base = ewg * cutlass.Int32(384) + thread_in_warp * cutlass.Int32(4) + warp_idx
            col_sf_stage[sf_base] = self._sf_u8(qg_col)
        qg = quant_sfd_row(
            d_gate, c_gate, norm_const, self._sf_vec_size, self.sf_dtype, self.fc1_output_dtype,
        )
        if cutlass.const_expr(self._dfc2_col_output):
            if cutlass.const_expr(_scaled_cvt(self.sf_dtype)):
                d_up_col = d_up
            else:
                d_up_col = cute.make_rmem_tensor(r_layout.shape, self.acc_dtype)
                for j in cutlass.range_constexpr(EN):
                    d_up_col[j] = d_up[j]
            c_up_col = cute.make_rmem_tensor(cute.make_layout(EN).shape, self.fc1_output_dtype)
            qu_col = self._quant_col(d_up_col, c_up_col, norm_const)
            col_sf_stage[sf_base + cutlass.Int32(128)] = self._sf_u8(qu_col)
        qu = quant_sfd_row(
            d_up, c_up, norm_const, self._sf_vec_size, self.sf_dtype, self.fc1_output_dtype,
        )
        sf_pair = (self._sf_byte(qu) << cutlass.Int32(8)) | self._sf_byte(qg)

        # DUAL-WG: the forward recompute (swiglu of the bf16 gate / up, column quantization, scale store) runs after
        # the d row quantization, where d_gate / d_up are dead. Between dSwiGLU and the d quantization its f32 inputs /
        # outputs overlapped the 64 live d values, the register peak of the subtile. Independent of the d outputs:
        # same results. dSwiGLU consumed r_acc, which holds the recompute's output.
        if cutlass.const_expr(self._dfc2_recompute):
            if cutlass.const_expr(self._act_func == "swiglu" and not fused_recompute):
                r_gate = self._widen_bf16(r_gate_bf, r_layout.shape)
                r_up = self._widen_bf16(r_up_bf, r_layout.shape)
                swiglu_act(r_acc, r_up, r_gate, prob, self._gate_up_clamp)
            qc = self._quant_col(r_acc, c_recompute, norm_const)
            sf_rec = ewg * cutlass.Int32(384) + cutlass.Int32(256) + thread_in_warp * cutlass.Int32(4) + warp_idx
            col_sf_stage[sf_rec] = self._sf_u8(qc)

        # BARRIER: drain PREVIOUS subtile's TMA BEFORE R2S (also orders col_sf_stage STS.U8 -> LDS.U32 below).
        if warp_idx == self._epilogue_warp_ids[0]:
            d_pipeline.producer_acquire()
        epilog_sync.arrive_and_wait()

        # Write d to smem (DUAL-WG: this EWG's own D stage, slot base d_slot).
        thr_copy_r2s = tiled_copy_r2s.get_slice(tidx)
        sd = thr_copy_r2s.partition_D(smem_d)
        cute.copy(tiled_copy_r2s, c_gate, sd[(None, None, None, d_slot)])
        cute.copy(tiled_copy_r2s, c_up,   sd[(None, None, None, d_slot + cutlass.Int32(1))])

        # Auxiliary data planes use the public token-major ABI.
        next_slot = d_slot + cutlass.Int32(2)
        if cutlass.const_expr(self._dfc2_col_output):
            s_col_gate = cute.slice_(smem_d, (token_row_in_cta, None, next_slot))
            s_col_up = cute.slice_(
                smem_d, (token_row_in_cta, None, next_slot + cutlass.Int32(1))
            )
            self._store_aux_row_smem(c_gate_col, s_col_gate)
            self._store_aux_row_smem(c_up_col, s_col_up)
            next_slot = next_slot + cutlass.Int32(2)
        if cutlass.const_expr(self._dfc2_recompute):
            s_recompute = cute.slice_(smem_d, (token_row_in_cta, None, next_slot))
            self._store_aux_row_smem(c_recompute, s_recompute)

        # Store this subtile's packed (gate, up) E8M0 row SFs after R2S so c_gate..c_recompute are dead first.
        self._stg_sf_dfc2_subtile(
            sf_pair, real_fc1_output_sf, work_tile_info, tidx, valid_inter, ewg, subtile_iter
        )

        # Coalesced 4-byte col-quant SF stores (placed after R2S so c_gate..c_recompute are dead first, avoiding
        # register hoisting across dSwiGLU; warps 1, 2, 3 each emit 1 plane of 32 x STG.E.32, drained by outer sync).
        col_sf_i32 = cute.recast_tensor(col_sf_stage, cutlass.Int32)
        token_atom = work_tile_info.tile_m_idx
        if cutlass.const_expr(self._dfc2_col_output):
            if warp_idx == cutlass.Int32(1):
                valid_col_inter = real_fc1_col_output.shape[1]
                if cutlass.const_expr(self._gate_up_interleaved):
                    gate_col = (work_tile_info.tile_n_idx * cutlass.Int32(self._cta_tile_n * 2)
                                + subtile_idx * cutlass.Int32(2 * EpilogueTileN) + thread_in_warp)
                    gate_valid = gate_col < valid_col_inter
                else:
                    half_inter = valid_col_inter // cutlass.Int32(2)
                    gate_col = (work_tile_info.tile_n_idx * cutlass.Int32(self._cta_tile_n)
                                + subtile_idx * cutlass.Int32(EpilogueTileN) + thread_in_warp)
                    gate_valid = gate_col < half_inter
                self._stg_col_sf_atom_u32(real_fc1_col_output_sf, token_atom, gate_col, gate_valid,
                                          col_sf_i32[ewg * cutlass.Int32(96) + thread_in_warp])
            if warp_idx == cutlass.Int32(2):
                valid_col_inter = real_fc1_col_output.shape[1]
                if cutlass.const_expr(self._gate_up_interleaved):
                    up_col = (work_tile_info.tile_n_idx * cutlass.Int32(self._cta_tile_n * 2)
                              + subtile_idx * cutlass.Int32(2 * EpilogueTileN) + cutlass.Int32(EpilogueTileN)
                              + thread_in_warp)
                    up_valid = up_col < valid_col_inter
                else:
                    half_inter = valid_col_inter // cutlass.Int32(2)
                    gate_col = (work_tile_info.tile_n_idx * cutlass.Int32(self._cta_tile_n)
                                + subtile_idx * cutlass.Int32(EpilogueTileN) + thread_in_warp)
                    up_col = gate_col + half_inter
                    up_valid = gate_col < half_inter
                self._stg_col_sf_atom_u32(real_fc1_col_output_sf, token_atom, up_col, up_valid,
                                          col_sf_i32[ewg * cutlass.Int32(96) + cutlass.Int32(32) + thread_in_warp])
        if cutlass.const_expr(self._dfc2_recompute):
            if warp_idx == cutlass.Int32(3):
                rec_col = (work_tile_info.tile_n_idx * cutlass.Int32(self._cta_tile_n)
                           + subtile_idx * cutlass.Int32(EpilogueTileN) + thread_in_warp)
                self._stg_col_sf_atom_u32(real_fc1_recompute_sf, token_atom, rec_col,
                                          rec_col < real_fc1_recompute.shape[1],
                                          col_sf_i32[ewg * cutlass.Int32(96) + cutlass.Int32(64) + thread_in_warp])

        iket.range_pop()
        return c_consumer_state, subtile_dprob

    @cute.jit
    def _run_dfc1_ewg(
        self,
        work_tile_info,
        tmem_acc_tensor: cute.Tensor,
        acc_pipeline,
        acc_consumer_state,
        sched_ext,
        gmem_fc2_output: cute.Tensor,
        valid_hidden,
        ewg,
        ewg_warp_idx,
        ewg_tidx,
        token_comm_args,
    ):
        """One dFC1 task tile on the 8 epilogue warps; returns the acc consumer state to advance once.

        DUAL-WG: for single tiles, EWG0 runs the unchanged tile and EWG1 only joins the accumulator release (arrive
        count 8 warps); for dFC1 pairs (pair-valid rows above one cluster tile M), EWG0 runs half 0 in stage ``s``
        and EWG1 runs half 1 in stage ``s + 1`` in parallel, returning the state at ``s + 1``.
        """
        out_state = acc_consumer_state.clone()
        if work_tile_info.valid_tokens_in_cluster_tile > cutlass.Int32(self._atom_thr_size * self._cta_tile_m):
            half1_state = acc_consumer_state.clone()
            half1_state.advance()
            if ewg == cutlass.Int32(0):
                self._run_dfc1_pair_half(
                    0, work_tile_info, tmem_acc_tensor, acc_pipeline, acc_consumer_state, half1_state,
                    sched_ext, gmem_fc2_output, valid_hidden, ewg_warp_idx, ewg_tidx, token_comm_args,
                )
            else:
                self._run_dfc1_pair_half(
                    1, work_tile_info, tmem_acc_tensor, acc_pipeline, half1_state, acc_consumer_state,
                    sched_ext, gmem_fc2_output, valid_hidden, ewg_warp_idx, ewg_tidx, token_comm_args,
                )
            out_state = half1_state
        else:
            # A single's pair-format tile equals its half-0 M256 tile (no half 1 rows).
            self._run_dfc1_single_ewg(
                work_tile_info, tmem_acc_tensor, acc_pipeline, acc_consumer_state, sched_ext, gmem_fc2_output,
                valid_hidden, ewg, ewg_warp_idx, ewg_tidx, token_comm_args,
            )
        return out_state

    @cute.jit
    def _run_dfc1_pair_half(
        self,
        half: int,
        work_tile_info,
        tmem_acc_tensor: cute.Tensor,
        acc_pipeline,
        own_state,
        other_state,
        sched_ext,
        gmem_fc2_output: cute.Tensor,
        valid_hidden,
        ewg_warp_idx,
        ewg_tidx,
        token_comm_args,
    ) -> None:
        """EWG ``half`` drains half ``half`` of a dFC1 pair (M256 tile code: direct stores, no SMEM or named barrier
        shared with the other EWG). It never reads the other half's stage and joins its release first (arrive count
        8 warps), so that stage frees as soon as the other EWG has read it; both stages are committed by the same MMA
        tail, so that wait returns at once."""
        acc_pipeline.consumer_wait(other_state)
        self._acc_pipeline_consumer_release(acc_pipeline, other_state, True)
        self._run_dfc1_task_tile(
            work_tile_info=dfc1_pair_half_tile(work_tile_info, half, self._atom_thr_size, self._cta_tile_m),
            tmem_acc_tensor=tmem_acc_tensor[(None, None, None, own_state.index)],
            acc_pipeline=acc_pipeline,
            acc_consumer_state=own_state,
            sched_ext=sched_ext,
            gmem_fc2_output=gmem_fc2_output,
            valid_hidden=valid_hidden,
            warp_idx=ewg_warp_idx,
            tidx=ewg_tidx,
            token_comm_args=token_comm_args,
            prefetch=self._dfc1_pair_prefetch,
        )

    @cute.jit
    def _run_dfc1_single_ewg(
        self,
        work_tile_info,
        tmem_acc_tensor: cute.Tensor,
        acc_pipeline,
        acc_consumer_state,
        sched_ext,
        gmem_fc2_output: cute.Tensor,
        valid_hidden,
        ewg,
        ewg_warp_idx,
        ewg_tidx,
        token_comm_args,
    ) -> None:
        """One M256 dFC1 tile: EWG0 runs it, EWG1 only joins the accumulator release."""
        tmem_acc_stage_tensor = tmem_acc_tensor[(None, None, None, acc_consumer_state.index)]
        if ewg == cutlass.Int32(0):
            self._run_dfc1_task_tile(
                work_tile_info=work_tile_info,
                tmem_acc_tensor=tmem_acc_stage_tensor,
                acc_pipeline=acc_pipeline,
                acc_consumer_state=acc_consumer_state,
                sched_ext=sched_ext,
                gmem_fc2_output=gmem_fc2_output,
                valid_hidden=valid_hidden,
                warp_idx=ewg_warp_idx,
                tidx=ewg_tidx,
                token_comm_args=token_comm_args,
            )
        else:
            acc_pipeline.consumer_wait(acc_consumer_state)
            self._acc_pipeline_consumer_release(acc_pipeline, acc_consumer_state, True)

    @cute.jit
    def run(
        self,
        tmem_acc_tensor: cute.Tensor,
        acc_pipeline,
        sched_consumer,
        sched_ext,
        gmem_fc1_output: cute.Tensor,
        gmem_fc1_output_sf: cute.Tensor,
        tma_atom_fc1_recompute: cute.CopyAtom,
        gmem_fc1_recompute: Optional[cute.Tensor],
        gmem_fc1_recompute_sf: Optional[cute.Tensor],
        tma_atom_fc1_col_output: cute.CopyAtom,
        gmem_fc1_col_output: Optional[cute.Tensor],
        gmem_fc1_col_output_sf: Optional[cute.Tensor],
        smem_preact_buffer: cute.Tensor,
        c_pipeline,
        c_num_stage,
        smem_d_buffer: cute.Tensor,
        tma_atom_grad_y1: cute.CopyAtom,
        gmem_topk_scores: cute.Tensor,
        gmem_fc2_output: cute.Tensor,
        gmem_fc1_done_counter: cute.Tensor,
        warp_idx: int,
        tidx,
        norm_const,
        gmem_beta: cute.Tensor,
        *,
        token_comm_args,
        dprob_exchange,
        col_sf_stage,
        dprob_done_comm,
    ) -> None:
        """
        Run the full MXFP8 dfc2+dfc1-fused (backward) epilogue task-tile loop on 8 warps (DUAL-WG).

        ``token_comm_args`` routes dprob to the source rank's plane and the dFC1 grad_x rows into the local row pool
        (``token_back_mode`` None). ``dprob_exchange`` (SMEM, one Float32 per tile row), ``col_sf_stage`` (768 B SMEM
        for coalesced 4-byte col-quant SF stores), and ``dprob_done_comm`` (token comm providing
        ``epilogue_dprob_done_arrive``, called unconditionally once per CTA when no further dFC2 tiles will run) are
        all required resources for this epilogue.
        """
        # DUAL-WG: warpgroup index and warpgroup-local warp / thread index (TMEM lanes follow warp % 4).
        ewg = cutlass.Int32(warp_idx) // cutlass.Int32(self._ewg_warps)
        ewg_warp_idx = cutlass.Int32(warp_idx) % cutlass.Int32(self._ewg_warps)
        ewg_tidx = tidx % cutlass.Int32(self._ewg_threads)
        ewg_d_pipeline = pipeline.PipelineTmaStore.create(
            num_stages=1,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, self._ewg_threads),
        )
        acc_consumer_state = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Consumer, self._num_acc_pipeline_stages
        )
        task_tile_boundary_bar = pipeline.NamedBarrier(
            barrier_id=self._epilog_sync_bar_id,
            num_threads=32 * len(self._epilogue_warp_ids),
        )

        valid_hidden = cutlass.Int32(gmem_fc2_output.shape[1])

        c_consumer_state = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Consumer, c_num_stage
        )

        work_tile_info = sched_consumer.consume_work()
        dprob_arrived = cutlass.Boolean(False)

        while work_tile_info.is_valid_tile:
            acc_stage_index = acc_consumer_state.index
            tile_dprob = cutlass.Float32(0.0)
            tile_dprob_row = cutlass.Int32(-1)
            tmem_acc_stage_tesnor = tmem_acc_tensor[(None, None, None, acc_stage_index)]

            if work_tile_info.phase == cutlass.Int32(BlockPhase.Linear1):
                c_consumer_state, tile_dprob, tile_dprob_row = self._run_dfc2_task_tile(
                    work_tile_info=work_tile_info,
                    tmem_acc_tensor=tmem_acc_stage_tesnor,
                    acc_pipeline=acc_pipeline,
                    acc_consumer_state=acc_consumer_state,
                    sched_ext=sched_ext,
                    gmem_fc1_output=gmem_fc1_output,
                    gmem_fc1_output_sf=gmem_fc1_output_sf,
                    tma_atom_fc1_recompute=tma_atom_fc1_recompute,
                    gmem_fc1_recompute=gmem_fc1_recompute,
                    gmem_fc1_recompute_sf=gmem_fc1_recompute_sf,
                    tma_atom_fc1_col_output=tma_atom_fc1_col_output,
                    gmem_fc1_col_output=gmem_fc1_col_output,
                    gmem_fc1_col_output_sf=gmem_fc1_col_output_sf,
                    c_pipeline=c_pipeline,
                    smem_preact_buffer=smem_preact_buffer,
                    c_consumer_state=c_consumer_state,
                    smem_d_buffer=smem_d_buffer,
                    tma_atom_grad_y1=tma_atom_grad_y1,
                    warp_idx=ewg_warp_idx,
                    tidx=ewg_tidx,
                    norm_const=norm_const,
                    gmem_topk_scores=gmem_topk_scores,
                    gmem_beta=gmem_beta,
                    d_pipeline=ewg_d_pipeline,
                    ewg=ewg,
                    dprob_exchange=dprob_exchange,
                    col_sf_stage=col_sf_stage,
                )
            else:
                if not dprob_arrived:
                    dprob_done_comm.epilogue_dprob_done_arrive(
                        tidx, task_tile_boundary_bar, token_comm_args.peer_rank_ptr_mapper
                    )
                    dprob_arrived = cutlass.Boolean(True)
                acc_consumer_state = self._run_dfc1_ewg(
                    work_tile_info=work_tile_info,
                    tmem_acc_tensor=tmem_acc_tensor,
                    acc_pipeline=acc_pipeline,
                    acc_consumer_state=acc_consumer_state,
                    sched_ext=sched_ext,
                    gmem_fc2_output=gmem_fc2_output,
                    valid_hidden=valid_hidden,
                    ewg=ewg,
                    ewg_warp_idx=ewg_warp_idx,
                    ewg_tidx=ewg_tidx,
                    token_comm_args=token_comm_args,
                )

            acc_consumer_state.advance()

            cur_was_linear1 = work_tile_info.phase == cutlass.Int32(BlockPhase.Linear1)
            cur_fc1_counter_slot = (
                work_tile_info.cumulative_token_block_count
                + work_tile_info.tile_m_idx // cutlass.Int32(self._atom_thr_size)
            )

            if cur_was_linear1:
                if ewg_warp_idx == cutlass.Int32(0):
                    cute.arch.cp_async_bulk_commit_group()
                    cute.arch.cp_async_bulk_wait_group(2)
                    cute.arch.fence_proxy("async.global")
                # Lean publish: no per-thread fence.acq_rel.gpu. Each thread's tile stores (its generic row-scale
                # stores, and the TMA warps' grad_y1 TMA stores, completed by wait_group(2) and moved to the generic
                # proxy by fence.proxy.async.global) precede the CTA barrier below; bar.sync orders them before the
                # publishing thread's red.async.release.gpu, which is cumulative over them, so the dFC1 producer's
                # acquire of the ready word sees every thread's grad_y1 stores.

            task_tile_boundary_bar.arrive_and_wait()

            if cur_was_linear1:
                # Each completed dFC2 N tile (up to K512 of dFC1 input; shorter on a partial last N tile) adds one per
                # CTA of the pair to the token block's counted ready word after grad_y1 stores drain and the task-
                # boundary fence/barrier above. dFC1 admits only fully counted blocks, so any dFC2 N extent fits.
                if tidx == cutlass.Int32(0):
                    ready_count_ptr = (
                        gmem_fc1_done_counter.iterator + cur_fc1_counter_slot
                    )
                    red_async_add_release_gpu_s32(ready_count_ptr, cutlass.Int32(1))

            # Publish completed producers before waiting for another descriptor: full-ready admission can withhold
            # that descriptor until this very ready count becomes visible.
            work_tile_info = sched_consumer.consume_work()

            # EWG1's partial of this row was stored before the task barrier above; EWG1 stores the next one only
            # after EWG0 has released the next tile's preact stages, i.e. after this read.
            if tile_dprob_row >= cutlass.Int32(0):
                self._add_dprob_remote(token_comm_args, tile_dprob_row,
                                       tile_dprob + dprob_exchange[ewg_tidx])

        if not dprob_arrived:
            dprob_done_comm.epilogue_dprob_done_arrive(
                tidx, task_tile_boundary_bar, token_comm_args.peer_rank_ptr_mapper
            )

        ewg_d_pipeline.producer_tail()


__all__ = ["DgluMxfp8DualWgEpilogue"]
