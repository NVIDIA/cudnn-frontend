# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

from typing import Optional, Tuple, Type, Union

import cutlass
import cutlass.cute as cute
from cutlass.cute.nvgpu import cpasync, tcgen05
from cutlass.cute.typing import AddressSpace
import cutlass.utils as utils
import cutlass.pipeline as pipeline
import cutlass.utils.blackwell_helpers as sm100_utils

from cutlass._mlir import ir
from cutlass._mlir.dialects import arith as _arith
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import dsl_user_op, Int32 as _epi_Int32, Int64
from cutlass.cute.typing import Float32

from ......helpers.iket_compat import iket
from ......helpers.tmem_transpose import _TmemTranspose16x32Core
from ......helpers.flag_batch import GpuReleaseFlagBatchTracker
from ......helpers.ptx_helpers import (
    red_add_relaxed_sys_f32 as _red_add_relaxed_sys_f32,
    red_add_relaxed_sys_v2_bf16x2 as _red_add_relaxed_sys_v2_bf16x2,
    red_add_release_gpu_s32,
    stg_e8m0_from_f32,
    stg_e8m0x8_from_f32,
    stg_v2_b64,
)
from ......helpers.act_quant import swiglu_act, dswiglu_act, quant_sfd_row, quant_sfd_col
from ......quant_def import CombineFormat
from .....schedulers.fc12_mapping import BlockPhase
from ..fwd_glu.glu_mxfp8_fc12_epilogue import Fc2OutputDest

Fc1GateUpInterleave = 32
EpilogueTileN = 32
Fc1EpilogueOutputTileM = 128
Fc1EpilogueOutputTileN = 128
WarpThreadCount = 32
EpiWarpCount = 4
_TMA_L2_EVICT_FIRST = 0x12F0000000000000
_TMA_L2_EVICT_LAST = 0x14F0000000000000


@cute.jit
def dprob_reduce_gmem(
    real_dprob: cute.Tensor,
    dprob_val: cutlass.Float32,
    is_valid: bool,
    expert_local_token_idx,
    system_scope: bool = False,
) -> None:
    """Atomically reduce per-tile dprob accumulator into GMEM."""
    if is_valid:
        if cutlass.const_expr(system_scope):
            _red_add_relaxed_sys_f32(
                real_dprob.iterator + expert_local_token_idx,
                cutlass.Float32(dprob_val),
            )
        else:
            cute.arch.atomic_add(
                real_dprob.iterator + expert_local_token_idx,
                cutlass.Float32(dprob_val),
                sem="relaxed",
                scope="gpu",
            )

# =============================================================================
# DgluMxfp8Epilogue
# =============================================================================

class DgluMxfp8Epilogue:

    _SubtileBarIdBase = 4

    def __init__(
        self,
        *,
        mma_tiler_mnk: Tuple[int, int, int],
        cluster_shape_mn: Tuple[int, int],
        use_2cta_instrs: bool,
        sf_vec_size: int,
        fc1_output_dtype: Type[cutlass.Numeric],
        fc1_output_layout: utils.LayoutEnum,
        acc_dtype: Type[cutlass.Numeric] = cutlass.Float32,
        sf_dtype: Type[cutlass.Numeric] = cutlass.Float8E8M0FNU,
        epilog_sync_bar_id: int = 1,
        epilogue_warp_ids: Tuple[int, ...] = (0, 1, 2, 3),
        static_expert_shape: Optional[Tuple[int, int, int]] = None,
        token_back_by_dispatch: bool = False,
        rows_to_pool: bool = False,
        epi_flag_batch: Optional[Tuple[int, int]] = (1, 1),
        dfc2_recompute: bool = False,
        dfc2_col_output: bool = False,
        dfc2_subtile_publish: bool = False,
        fc2_in_kernel_topk_reduce: bool = False,
        combine_format: Optional[CombineFormat] = None,
        combine_hidden: Optional[int] = None,
        act_func: str = "swiglu",
        gate_up_clamp: Optional[float] = None,
        gate_up_interleaved: bool = True,
        bf16_swiglu_io: bool = False,
    ) -> None:
        self._gate_up_interleaved = gate_up_interleaved
        # The memory/communication options share Rubin's epilogue ABI; the
        # overlapped SM100 accumulator geometry remains architecture-specific.
        for name, value, choices in (
            ("mma_tiler_mnk", mma_tiler_mnk, ((256, 256, 128),)),
            ("use_2cta_instrs", use_2cta_instrs, (True,)),
        ):
            if not any(type(value) is type(choice) and value == choice for choice in choices):
                raise NotImplementedError(
                    f"Blackwell dGLU requires {name} in {choices!r}; got {value!r}."
                )
        if tuple(cluster_shape_mn) != (2, 1):
            raise NotImplementedError("Blackwell dGLU requires cluster_shape_mn=(2, 1).")
        self._act_func = act_func
        self._bf16_swiglu_io = bf16_swiglu_io
        self._gate_up_clamp = (
            cutlass.Float32(gate_up_clamp) if gate_up_clamp is not None else None
        )
        self.fc1_output_dtype = fc1_output_dtype
        self.fc1_output_layout = fc1_output_layout
        self.acc_dtype = acc_dtype
        self.sf_dtype = sf_dtype
        self._sf_vec_size = sf_vec_size
        self._epilog_sync_bar_id = epilog_sync_bar_id
        self._epilogue_warp_ids = epilogue_warp_ids
        self._use_2cta_instrs = use_2cta_instrs

        self._atom_thr_size = 2 if use_2cta_instrs else 1
        self._cta_tile_m = mma_tiler_mnk[0] // self._atom_thr_size
        self._cta_tile_n = mma_tiler_mnk[1]
        self._mma_tiler_k = mma_tiler_mnk[2]
        self._mma_tiler = tuple(mma_tiler_mnk)  # for partition_C in the C-load
        self._cta_tile_n_sfb = ((mma_tiler_mnk[1] + 127) // 128) * 128
        self._static_expert_shape = static_expert_shape
        if (
            static_expert_shape is not None
            and static_expert_shape[2] % (self._cta_tile_m * cluster_shape_mn[0]) == 0
        ):
            self._fc2_stg_needs_predicate: bool = False
        else:
            self._fc2_stg_needs_predicate: bool = True

        self._epi_tile = (EpilogueTileN, Fc1EpilogueOutputTileM)
        self._subtile_cnt = self._cta_tile_n // 2 // EpilogueTileN

        self._num_acc_stage = 2
        # SM100 overlap protocol: one pipeline stage guards two alternating
        # accumulator views, and the first reverse/forward N32 read releases
        # the shared boundary before the producer may overwrite it.
        self._overlapping_accum = True
        self._num_acc_pipeline_stages = 1

        k = self._mma_tiler_k
        self._num_sfa_tmem_cols = self._cta_tile_m * k // sf_vec_size * 4 // 4 // 128
        self._num_sfb_tmem_cols = (
            self._cta_tile_n_sfb * k // sf_vec_size * 4 // 4 // 128
        )
        self._num_sf_tmem_cols = 32 # self._num_sfa_tmem_cols + self._num_sfb_tmem_cols

        self._num_accumulator_tmem_cols = self._cta_tile_n * self._num_acc_stage - self._num_sf_tmem_cols

        self._token_back_by_dispatch = token_back_by_dispatch
        self._rows_to_pool = rows_to_pool
        # In-kernel top-k reduce
        self._reduce_topk_in_epilogue = (
            fc2_in_kernel_topk_reduce and not token_back_by_dispatch
        )
        _fc1_batch, _fc2_batch = (1, 1) if epi_flag_batch is None else epi_flag_batch
        self._epi_fc1_batch = max(1, min(32, int(_fc1_batch)))
        self._epi_fc2_batch = max(1, min(32, int(_fc2_batch)))

        self._dfc2_recompute = dfc2_recompute
        self._dfc2_col_output = dfc2_col_output
        # One PipelineTmaStore stage holds every data plane produced by a dFC2 subtile
        self._d_output_slots = (
            2
            + (2 if dfc2_col_output else 0)
            + (1 if dfc2_recompute else 0)
        )
        self._dfc2_subtile_publish = dfc2_subtile_publish

        # combine_format determines the dfc1 (final grad_x) combine encoding.
        if combine_format is None:
            combine_format = CombineFormat.parse("bf16")
        self._combine_format = combine_format
        self._combine_mxfp8 = combine_format.is_quantized
        if fc2_in_kernel_topk_reduce and self._combine_mxfp8:
            raise ValueError("fc2_in_kernel_topk_reduce requires a non-quantized (bf16) combine.")
        # sf_block_pad for the dfc1 MXFP8 combine
        if self._combine_mxfp8 and combine_hidden is not None:
            _hidden_dfc1 = combine_hidden
            _sf_blocks_dfc1 = _hidden_dfc1 // EpilogueTileN
            self._dfc1_sf_block_pad = ((_sf_blocks_dfc1 + 15) // 16) * 16
            self._hidden_dfc1 = _hidden_dfc1
        else:
            self._dfc1_sf_block_pad = 0
            self._hidden_dfc1 = 0
        # batching stg.64 SF
        self._dfc1_sf_batch8 = (
            self._combine_mxfp8
            and self._hidden_dfc1 > 0
            and (self._hidden_dfc1 % self._cta_tile_n == 0)
            and (self._cta_tile_n // EpilogueTileN == 8)
        )
        # Warp-coalesced 64B (4 x stg.v2.b64) peer-write transpose aliased onto sD (0 extra SMEM).
        self._dfc1_peer_coalesce = (
            (not self._token_back_by_dispatch)
            and (not self._reduce_topk_in_epilogue)
            and ((not self._combine_mxfp8) or (self._hidden_dfc1 > 0 and self._hidden_dfc1 % 64 == 0))
        )

        pass

    # -- Codegen-time queries  --

    @property
    def epi_tile(self) -> Tuple[int, int]:
        return self._epi_tile

    @property
    def overlapping_accum(self) -> bool:
        return self._overlapping_accum

    @property
    def num_acc_pipeline_stages(self) -> int:
        return self._num_acc_pipeline_stages

    @property
    def num_acc_stage(self) -> int:
        return self._num_acc_stage

    @property
    def d_output_slots(self) -> int:
        return self._d_output_slots

    @property
    def subtile_cnt(self) -> int:
        return self._subtile_cnt

    @property
    def cta_tile_n(self) -> int:
        return self._cta_tile_n

    @property
    def num_sf_tmem_cols(self) -> int:
        return self._num_sf_tmem_cols

    @property
    def num_sfa_tmem_cols(self) -> int:
        return self._num_sfa_tmem_cols

    @property
    def num_sfb_tmem_cols(self) -> int:
        return self._num_sfb_tmem_cols

    @property
    def num_accumulator_tmem_cols(self) -> int:
        return self._num_accumulator_tmem_cols

    def staged_smem_layout(
        self,
        n_stages: int,
    ) -> Union[cute.Layout, cute.ComposedLayout]:
        return sm100_utils.make_smem_layout_epi(
            self.fc1_output_dtype,
            self.fc1_output_layout,
            self._epi_tile,
            n_stages,
        )

    @property
    def smem_layout_one_stage(self) -> Union[cute.Layout, cute.ComposedLayout]:
        staged = self.staged_smem_layout(1)
        return cute.select(staged, mode=[0, 1])

    @property
    def bytes_per_stage(self) -> int:
        return cute.size_in_bytes(self.fc1_output_dtype, self.smem_layout_one_stage)

    # -- grad_y1 (dfc2 output) sD staging: reference-style shared (128×32) box --
    @property
    def d_epi_tile(self) -> Tuple[int, int]:
        return (self._cta_tile_m, EpilogueTileN)

    def d_staged_smem_layout(
        self,
        n_stages: int,
    ) -> Union[cute.Layout, cute.ComposedLayout]:
        return sm100_utils.make_smem_layout_epi(
            self.fc1_output_dtype,
            self.fc1_output_layout,
            self.d_epi_tile,
            n_stages,
        )

    @property
    def d_smem_layout_one_stage(self) -> Union[cute.Layout, cute.ComposedLayout]:
        staged = self.d_staged_smem_layout(1)
        return cute.select(staged, mode=[0, 1])

    @property
    def d_bytes_per_stage(self) -> int:
        return cute.size_in_bytes(self.fc1_output_dtype, self.d_smem_layout_one_stage)

    # forward pre-activation (dswiglu C input) staging
    @property
    def preact_epi_tile(self) -> Tuple[int, int]:
        return (self._cta_tile_m, EpilogueTileN)

    def preact_staged_smem_layout(
        self, n_stages: int
    ) -> Union[cute.Layout, cute.ComposedLayout]:
        return sm100_utils.make_smem_layout_epi(
            cutlass.BFloat16,
            self.fc1_output_layout,
            self.preact_epi_tile,
            n_stages,
        )

    @property
    def preact_smem_layout_one_stage(self) -> Union[cute.Layout, cute.ComposedLayout]:
        staged = self.preact_staged_smem_layout(1)
        return cute.select(staged, mode=[0, 1])

    @property
    def preact_bytes_per_stage(self) -> int:
        return cute.size_in_bytes(cutlass.BFloat16, self.preact_smem_layout_one_stage)

    @cute.jit
    def _store_aux_row_smem(self, r_data: cute.Tensor, s_data: cute.Tensor) -> None:
        """Store one 32-byte token row as two swizzle-safe 128-bit segments."""
        segment_elements = 16
        store_atom = cute.make_copy_atom(
            cute.nvgpu.CopyUniversalOp(),
            self.fc1_output_dtype,
            num_bits_per_copy=128,
        )
        r_segments = cute.zipped_divide(r_data, (segment_elements,))
        s_segments = cute.zipped_divide(s_data, (segment_elements,))
        for segment in cutlass.range_constexpr(EpilogueTileN // segment_elements):
            cute.copy(
                store_atom,
                cute.coalesce(r_segments[None, segment]),
                cute.coalesce(s_segments[None, segment]),
            )

    @cute.jit
    def _run_dfc2_task_tile(
        self,
        work_tile_info,
        tmem_acc_tensor: cute.Tensor,
        acc_pipeline,
        acc_consumer_state,
        is_odd_turn,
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
        gmem_dprob: cute.Tensor,
        d_pipeline,
        d_num_stage,
        token_comm_args=None,
    ):
        """dfc2 task-tile — c_pipeline CONSUMER. """
        real_fc1_output, _    = sched_ext.get_gmem_tensor("d",   gmem_fc1_output,    work_tile_info)
        real_fc1_output_sf, _ = sched_ext.get_gmem_tensor("sfd", gmem_fc1_output_sf, work_tile_info)
        if cutlass.const_expr(token_comm_args is None):
            real_dprob, _ = sched_ext.get_gmem_tensor("topk", gmem_dprob, work_tile_info)
        else:
            real_dprob = None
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
        start_subtile = subtile_cnt - 1 if is_odd_turn else 0
        tmem_t = self._subtile_dfc12_tmem_tensor(
            tmem_acc_tensor, cutlass.Int32(start_subtile), warp_idx,
        )
        tmem_forward_cols = EpilogueTileN
        if is_odd_turn:
            tmem_forward_cols = -EpilogueTileN

        rmem_sf = cute.make_rmem_tensor(
            cute.make_layout(2 * (self._cta_tile_n // EpilogueTileN)).shape, self.acc_dtype,
        )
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

        # Per-tile dprob accumulator (single scalar).
        dprob = cutlass.Float32(0.0)

        # Output col-strips per N-tile.
        n_col_strips_per_tile = (self._cta_tile_n * 2) // EpilogueTileN
        base_token_tile = work_tile_info.tile_m_idx  # unwrapped WGrad columns
        row_tile = base_token_tile
        if cutlass.const_expr(sched_ext.ring_slots > 0):
            row_tile = base_token_tile % cutlass.Int32(self._atom_thr_size)

        _epilog_sync = pipeline.NamedBarrier(
            barrier_id=self._epilog_sync_bar_id,
            num_threads=WarpThreadCount * len(self._epilogue_warp_ids),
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
        thr_copy_t2r = tiled_copy_t2r.get_slice(tidx)
        tTR_rAcc_full = thr_copy_t2r.partition_D(tAcc_epi)
        copy_atom_s2r = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), cutlass.BFloat16)
        tiled_copy_s2r = cute.make_tiled_copy_D(copy_atom_s2r, tiled_copy_t2r)
        thr_copy_s2r = tiled_copy_s2r.get_slice(tidx)
        tRS_sPre = thr_copy_s2r.partition_D(smem_preact_buffer)

        r_layout = cute.make_layout(((1, EpilogueTileN,), 1, 1,), stride=((0, 1,), 0, 0,))
        r_gate_bf = cute.make_rmem_tensor(r_layout, cutlass.BFloat16)
        r_up_bf   = cute.make_rmem_tensor(r_layout, cutlass.BFloat16)
        copy_atom_r2s = sm100_utils.get_smem_store_op(
            self.fc1_output_layout, self.fc1_output_dtype, self.acc_dtype, tiled_copy_t2r
        )
        tiled_copy_r2s = cute.make_tiled_copy_D(copy_atom_r2s, tiled_copy_t2r)

        for i in cutlass.range(0, subtile_cnt, 1):
            subtile_idx = cutlass.Int32(i)
            if is_odd_turn:
                subtile_idx = cutlass.Int32(subtile_cnt - 1 - i)
            c_consumer_state, subtile_dprob = self._run_dfc2_subtile(
                subtile_idx=subtile_idx,
                subtile_i=i,
                t_subtile=tmem_t,
                smem_d=smem_d_buffer,
                tiled_copy_r2s=tiled_copy_r2s,
                tiled_copy_s2r=tiled_copy_s2r,
                tRS_sPre=tRS_sPre,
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
                rmem_sf=rmem_sf,
                real_fc1_recompute_sf=real_fc1_recompute_sf,
                real_fc1_recompute=real_fc1_recompute,
                real_fc1_col_output_sf=real_fc1_col_output_sf,
                real_fc1_col_output=real_fc1_col_output,
                beta=beta_val,
                prob=rmem_prob[0],
                epilog_sync=_epilog_sync,
                d_pipeline=d_pipeline,
                d_num_stage=d_num_stage,
            )
            dprob = dprob + subtile_dprob

            tmem_t = self._advance_fc2_tmem_tensor(tmem_t, tmem_forward_cols)

            # BARRIER: fence_proxy makes R2S (stmatrix) writes visible to TMA
            cute.arch.fence_proxy("async.shared", space="cta")
            _epilog_sync.arrive_and_wait()

            # Compute GMEM tile pointers for this subtile.
            store_valid_tokens = valid_tokens
            if cutlass.const_expr(self._gate_up_interleaved):
                gate_col_idx = (
                    work_tile_info.tile_n_idx * cutlass.Int32(n_col_strips_per_tile)
                    + subtile_idx * cutlass.Int32(2)
                )
                up_col_idx = gate_col_idx + cutlass.Int32(1)
            else:
                # Strip s of tile t is gate strip t*8+s and the up strip half the width later.
                half_col_strips = real_fc1_output.shape[1] // cutlass.Int32(2 * EpilogueTileN)
                gate_col_idx = (
                    work_tile_info.tile_n_idx * cutlass.Int32(self._cta_tile_n // EpilogueTileN)
                    + subtile_idx
                )
                up_col_idx = gate_col_idx + half_col_strips
                # A strip past the gate half belongs to no column: it must not land in the up half.
                if gate_col_idx >= half_col_strips:
                    store_valid_tokens = cutlass.Int32(0)
            g_gate = cute.local_tile(
                real_fc1_output,
                (self._cta_tile_m, EpilogueTileN, 1),
                (row_tile, gate_col_idx, cutlass.Int32(0)),
            )[(None, None, 0)]
            g_up = cute.local_tile(
                real_fc1_output,
                (self._cta_tile_m, EpilogueTileN, 1),
                (row_tile, up_col_idx, cutlass.Int32(0)),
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
            # TMA issue (warp 0 only).
            d_outputs_per_stage = cutlass.const_expr(self._d_output_slots)
            d_n_stages = cutlass.const_expr(d_num_stage // d_outputs_per_stage)
            d_slot = cutlass.Int32(d_outputs_per_stage) * (
                cutlass.Int32(i) % cutlass.Int32(d_n_stages)
            )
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

        if cutlass.const_expr(not self._overlapping_accum):
            self._acc_pipeline_consumer_release(
                acc_pipeline, acc_consumer_state, True
            )

        valid_inter = real_fc1_output.shape[1]
        self._stg_sf_dfc2(
            rmem_sf, real_fc1_output_sf, work_tile_info, tidx, valid_inter, row_tile
        )

        # MegaMoE maps the receiver-pool row back to the source rank's combine slot.
        if cutlass.const_expr(token_comm_args is not None):
            if token_row_in_cta < valid_tokens:
                pool_token_global = (
                    work_tile_info.cumulative_data_physical_row
                    + work_tile_info.tile_m_idx * cutlass.Int32(self._cta_tile_m)
                    + token_row_in_cta
                )
                metadata_u32 = cute.recast_tensor(
                    token_comm_args.token_src_metadata, cutlass.Uint32,
                )
                dprob_output_dest = Fc2OutputDest(
                    tensor=token_comm_args.dprob_output,
                    metadata=metadata_u32,
                    peer_rank_ptr_mapper=token_comm_args.peer_rank_ptr_mapper,
                )
                dest_row = dprob_output_dest.resolve_token_row(pool_token_global)
                dprob_reduce_gmem(
                    dest_row,
                    dprob,
                    True,
                    cutlass.Int32(0),
                    system_scope=True,
                )
        else:
            dprob_reduce_gmem(
                real_dprob,
                dprob,
                token_row_in_cta < valid_tokens,
                expert_local_token_idx,
            )
        iket.range_pop()
        return c_consumer_state

    @cute.jit
    def _dfc2_load_c(
        self,
        c_pipeline,
        c_consumer_state,
        tiled_copy_s2r,
        tRS_sPre: cute.Tensor,
        r_gate_bf,
        r_up_bf,
    ):
        """Consume gate then up c_pipeline stages into register tiles."""
        c_pipeline.consumer_wait(c_consumer_state)
        c_slot = 2 * c_consumer_state.index
        cute.copy(
            tiled_copy_s2r,
            tRS_sPre[(None, None, None, c_slot)],
            r_gate_bf,
        )
        cute.copy(
            tiled_copy_s2r,
            tRS_sPre[(None, None, None, c_slot + 1)],
            r_up_bf,
        )
        cute.arch.fence_proxy("async.shared", space="cta")
        c_pipeline.consumer_release(c_consumer_state)
        c_consumer_state.advance()

        return c_consumer_state

    @cute.jit
    def _run_dfc2_subtile(
        self,
        subtile_idx,
        subtile_i,
        t_subtile: cute.Tensor,
        smem_d: cute.Tensor,
        tiled_copy_r2s,
        tiled_copy_s2r,
        tRS_sPre: cute.Tensor,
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
        rmem_sf: cute.Tensor,
        real_fc1_recompute_sf: cute.Tensor,
        real_fc1_recompute: cute.Tensor,
        real_fc1_col_output_sf: cute.Tensor,
        real_fc1_col_output: cute.Tensor,
        beta: cutlass.Float32,
        prob: cutlass.Float32,
        epilog_sync,
        d_pipeline,
        d_num_stage,
    ):
        iket.range_push("mxfp8_dfc2_epilogue_subtile")
        EN = EpilogueTileN

        r_layout = cute.make_layout((((EN,), 1),), stride=(((1,), 0),))
        atom_t2r = cute.make_copy_atom(
            tcgen05.Ld32x32bOp(tcgen05.Repetition.x32), self.acc_dtype,
        )
        r_acc = cute.make_rmem_tensor(r_layout.shape, self.acc_dtype)
        cute.copy(atom_t2r, t_subtile, r_acc)
        # Release exactly once, after the first read in traversal order. On odd
        # turns this is logical subtile 7; on even turns it is logical subtile 0.
        # Both public early-release settings retain this SM100 overlap rule.
        self._acc_pipeline_consumer_release(
            acc_pipeline, acc_consumer_state, subtile_i == 0,
        )

        thread_in_warp = tidx % WarpThreadCount
        token_row_in_cta = cutlass.Int32(warp_idx * WarpThreadCount) + thread_in_warp
        valid_tokens = work_tile_info.valid_tokens_in_cta_tile
        subtile_dprob = cutlass.Float32(0.0)

        # load c from shared memory to registers
        c_consumer_state = self._dfc2_load_c(
            c_pipeline,
            c_consumer_state,
            tiled_copy_s2r,
            tRS_sPre,
            r_gate_bf,
            r_up_bf,
        )

        # c_gate / c_up declared outside the validity guard: stmatrix (tiled_copy_r2s)
        # is warp-cooperative and all threads must call it regardless of token validity.
        c_shape = cute.make_layout(((1, EN,), 1, 1), stride=((0, 1,), 0, 0)).shape
        c_gate = cute.make_rmem_tensor(c_shape, self.fc1_output_dtype)
        c_up   = cute.make_rmem_tensor(c_shape, self.fc1_output_dtype)
        # c_recompute: flat MXFP8 row for token-major output staging
        c_recompute = cute.make_rmem_tensor(cute.make_layout(EN).shape, self.fc1_output_dtype)

        is_valid_row = token_row_in_cta < valid_tokens

        r_gate = cute.make_rmem_tensor(r_layout.shape, self.acc_dtype)
        r_up = cute.make_rmem_tensor(r_layout.shape, self.acc_dtype)
        for j in cutlass.range_constexpr(EN):
            r_gate[j] = r_gate_bf[j].to(self.acc_dtype)
            r_up[j] = r_up_bf[j].to(self.acc_dtype)
        # Zero invalid rows' inputs (their r_acc/r_gate/r_up are padding garbage) so the
        # warp-wide column amax is not polluted and no NaN propagates into the reduction.
        if token_row_in_cta >= valid_tokens:
            for j in cutlass.range_constexpr(EN):
                r_acc[j] = self.acc_dtype(0.0)
                r_gate[j] = self.acc_dtype(0.0)
                r_up[j] = self.acc_dtype(0.0)

        # Round the FC2 input gradient before the activation derivative.
        if cutlass.const_expr(self._bf16_swiglu_io):
            r_acc.store(r_acc.load().to(cutlass.BFloat16).to(self.acc_dtype))
        # dswiglu backward: acc(grad_h) x (gate, up) -> (d_gate, d_up) ----
        d_gate = cute.make_rmem_tensor(r_layout.shape, self.acc_dtype)
        d_up = cute.make_rmem_tensor(r_layout.shape, self.acc_dtype)
        if cutlass.const_expr(self._act_func == "swiglu"):
            subtile_dprob = dswiglu_act(
                d_gate, d_up, r_acc, r_gate, r_up, beta, prob, self._gate_up_clamp
            )

        # Both row and column quantization consume the same rounded gradient.
        if cutlass.const_expr(self._bf16_swiglu_io):
            d_gate.store(d_gate.load().to(cutlass.BFloat16).to(self.acc_dtype))
            d_up.store(d_up.load().to(cutlass.BFloat16).to(self.acc_dtype))
        # dSwiGLU backward has consumed r_acc. Reuse that fragment for the
        # independent forward recompute now so r_gate/r_up die before the two
        # dgrad quantization paths instead of remaining live across them.
        if cutlass.const_expr(self._dfc2_recompute):
            if cutlass.const_expr(self._act_func == "swiglu"):
                swiglu_act(
                    r_acc,
                    r_up,
                    r_gate,
                    prob,
                    self._gate_up_clamp,
                )
            # WGrad must see the same activation boundary as forward.
            if cutlass.const_expr(self._bf16_swiglu_io):
                r_acc.store(r_acc.load().to(cutlass.BFloat16).to(self.acc_dtype))
            qc = quant_sfd_col(
                r_acc, c_recompute, norm_const,
                self._sf_vec_size, self.sf_dtype, self.fc1_output_dtype,
            )
            self._stg_sf_recompute_subtile(
                qc,
                real_fc1_recompute_sf,
                work_tile_info,
                tidx,
                subtile_idx,
                real_fc1_recompute.shape[1],
            )

        if cutlass.const_expr(self._dfc2_col_output):
            # Snapshot d_gate / d_up BEFORE quant_sfd_row mutates them in place; the col
            # path col-quants these copies (quant_sfd_col mutates its input).
            d_gate_col = cute.make_rmem_tensor(r_layout.shape, self.acc_dtype)
            d_up_col   = cute.make_rmem_tensor(r_layout.shape, self.acc_dtype)
            for j in cutlass.range_constexpr(EN):
                d_gate_col[j] = d_gate[j]
                d_up_col[j]   = d_up[j]
            c_gate_col = cute.make_rmem_tensor(cute.make_layout(EN).shape, self.fc1_output_dtype)
            c_up_col   = cute.make_rmem_tensor(cute.make_layout(EN).shape, self.fc1_output_dtype)
            qg_col = quant_sfd_col(
                d_gate_col, c_gate_col, norm_const,
                self._sf_vec_size, self.sf_dtype, self.fc1_output_dtype,
            )
            qu_col = quant_sfd_col(
                d_up_col, c_up_col, norm_const,
                self._sf_vec_size, self.sf_dtype, self.fc1_output_dtype,
            )
            self._stg_sf_col_output_subtile(
                qg_col,
                qu_col,
                real_fc1_col_output_sf,
                work_tile_info,
                tidx,
                subtile_idx,
                real_fc1_col_output.shape[1],
            )

        # Col outputs above consumed copies of the unscaled derivatives. The
        # row quantizers may now mutate d_gate/d_up for dFC1's MXFP8 operand.
        # quantize each half to MXFP8 + E8M0 row SF (per-thread, no warp reduction) ----
        qg = quant_sfd_row(
            d_gate, c_gate, norm_const, self._sf_vec_size, self.sf_dtype, self.fc1_output_dtype,
        )
        qu = quant_sfd_row(
            d_up, c_up, norm_const, self._sf_vec_size, self.sf_dtype, self.fc1_output_dtype,
        )

        # accumulate the 2 E8M0 row SFs into rmem
        for _k in cutlass.range_constexpr(self._cta_tile_n // EN):
            if subtile_idx == cutlass.Int32(_k):
                rmem_sf[2 * _k] = qg
                rmem_sf[2 * _k + 1] = qu

        # BARRIER: drain PREVIOUS subtile's TMA BEFORE R2S.
        if warp_idx == self._epilogue_warp_ids[0]:
            d_pipeline.producer_acquire()
        epilog_sync.arrive_and_wait()

        # Write d to smem.
        d_outputs_per_stage = cutlass.const_expr(self._d_output_slots)
        d_n_stages = cutlass.const_expr(d_num_stage // d_outputs_per_stage)
        # The producer pipeline advances in traversal order even when logical
        # N32 indices run backwards; gate/up and all auxiliary planes share it.
        d_slot = cutlass.Int32(d_outputs_per_stage) * (
            subtile_i % cutlass.Int32(d_n_stages)
        )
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

        iket.range_pop()
        return c_consumer_state, subtile_dprob

    @cute.jit
    def _stg_sf_dfc2(
        self,
        rmem_sf_f32: cute.Tensor,
        real_fc1_output_sf: cute.Tensor,
        work_tile_info,
        tidx,
        valid_inter,
        row_tile,
    ) -> None:
        """Store the dfc2 grad_y1 E8M0 row SFs, 4 blocks per 128-col region."""
        if tidx < work_tile_info.valid_tokens_in_cta_tile:
            token_idx = (
                row_tile * cutlass.Int32(self._cta_tile_m) + tidx
            )
            n_regions = (self._cta_tile_n * 2) // Fc1EpilogueOutputTileN
            region_col = (
                work_tile_info.tile_n_idx * cutlass.Int32(self._cta_tile_n * 2)
            )
            # Non-interleaved: the first half of the regions is gate, the second half is up.
            half_regions = n_regions // 2
            half_inter = valid_inter // cutlass.Int32(2)
            if cutlass.const_expr(not self._gate_up_interleaved):
                region_col = work_tile_info.tile_n_idx * cutlass.Int32(self._cta_tile_n)
            for r in cutlass.range_constexpr(n_regions):
                if cutlass.const_expr(not self._gate_up_interleaved and r == half_regions):
                    region_col = region_col - cutlass.Int32(self._cta_tile_n) + half_inter
                sf_base = cute.local_tile(
                    real_fc1_output_sf, (1, 1, 1),
                    (token_idx, region_col, cutlass.Int32(0)),
                )
                r_sf4_f32 = cute.make_rmem_tensor(cute.make_layout(4).shape, self.acc_dtype)
                region_limit = valid_inter
                for idx in cutlass.range_constexpr(4):
                    if cutlass.const_expr(self._gate_up_interleaved):
                        r_sf4_f32[idx] = rmem_sf_f32[r * 4 + idx]
                    else:
                        # rmem_sf holds (gate, up) per subtile; pick this half's four subtiles.
                        r_sf4_f32[idx] = rmem_sf_f32[
                            2 * ((r % half_regions) * 4 + idx) + r // half_regions
                        ]
                if cutlass.const_expr(not self._gate_up_interleaved):
                    region_limit = half_inter * cutlass.Int32(1 + r // half_regions)
                if region_col < region_limit:
                    sf_ptr = cute.make_ptr(
                        self.sf_dtype,
                        sf_base.iterator.toint(),
                        cute.AddressSpace.gmem,
                        assumed_align=4,
                    )
                    gmem_sf4 = cute.make_tensor(sf_ptr, cute.make_layout(4))
                    r_sf4 = cute.make_rmem_tensor(cute.make_layout(4).shape, self.sf_dtype)
                    r_sf4.store(r_sf4_f32.load().to(self.sf_dtype))
                    cute.autovec_copy(r_sf4, gmem_sf4)
                region_col += cutlass.Int32(Fc1EpilogueOutputTileN)

    @cute.jit
    def _stg_col_sf_atom_value(
        self,
        real_sf: cute.Tensor,
        row_block,
        feature,
        _feature_atoms,
        sf_value,
    ) -> None:
        """Store one SF in a 128-feature × 4-token-block atom."""
        token_atom = row_block // cutlass.Int32(4)
        token_bank = row_block % cutlass.Int32(4)
        feature_atom = feature // cutlass.Int32(128)
        feature_bank = (feature // cutlass.Int32(32)) % cutlass.Int32(4)
        feature_lane = feature % cutlass.Int32(32)
        atom_byte = (
            feature_lane * cutlass.Int32(16)
            + feature_bank * cutlass.Int32(4)
            + token_bank
        )
        if feature_atom < real_sf.shape[0] and token_atom < real_sf.shape[1]:
            real_sf[feature_atom, token_atom, atom_byte] = sf_value.to(self.sf_dtype)

    @cute.jit
    def _stg_sf_recompute_subtile(
        self,
        qc,
        real_fc1_recompute_sf: cute.Tensor,
        work_tile_info,
        tidx,
        subtile_idx,
        valid_inter,
    ) -> None:
        """Store one dFC2 subtile's recompute SF in MN-major 128×4 atoms."""
        EN = EpilogueTileN  # 32
        sf_vec_size = self._sf_vec_size
        warp_lane_idx = tidx % cutlass.Int32(32)
        warp_idx_local = tidx // cutlass.Int32(32)
        hidden_atoms = (valid_inter + cutlass.Int32(127)) // cutlass.Int32(128)

        # Row-block within the M-tile: 4 warps × 1 row-block each (128 / 32).
        row_blocks_per_m_tile = self._cta_tile_m // sf_vec_size
        row_block = (
            work_tile_info.tile_m_idx * cutlass.Int32(row_blocks_per_m_tile)
            + warp_idx_local
        )
        col_base = (
            work_tile_info.tile_n_idx * cutlass.Int32(self._cta_tile_n)
        )
        col = col_base + subtile_idx * cutlass.Int32(EN) + warp_lane_idx
        if col < valid_inter:
            self._stg_col_sf_atom_value(
                real_fc1_recompute_sf,
                row_block,
                col,
                hidden_atoms,
                qc,
            )

    @cute.jit
    def _stg_sf_col_output_subtile(
        self,
        qg_col,
        qu_col,
        real_fc1_col_output_sf: cute.Tensor,
        work_tile_info,
        tidx,
        subtile_idx,
        valid_inter,
    ) -> None:
        """Store one dFC2 subtile's column SFs in MN-major 128×4 atoms."""
        EN = EpilogueTileN  # 32
        sf_vec_size = self._sf_vec_size
        warp_lane_idx = tidx % cutlass.Int32(32)
        warp_idx_local = tidx // cutlass.Int32(32)
        hidden_atoms = (valid_inter + cutlass.Int32(127)) // cutlass.Int32(128)

        row_blocks_per_m_tile = self._cta_tile_m // sf_vec_size
        row_block = (
            work_tile_info.tile_m_idx * cutlass.Int32(row_blocks_per_m_tile)
            + warp_idx_local
        )
        # Doubled N: cta_tile_n * 2 cols per fc1 N-tile.
        col_base = (
            work_tile_info.tile_n_idx * cutlass.Int32(self._cta_tile_n * 2)
        )
        gate_col = (
            col_base
            + subtile_idx * cutlass.Int32(2 * EN)
            + warp_lane_idx
        )
        gate_limit = valid_inter
        up_col_offset = cutlass.Int32(EN)
        if cutlass.const_expr(not self._gate_up_interleaved):
            gate_limit = valid_inter // cutlass.Int32(2)
            up_col_offset = gate_limit
            gate_col = (
                work_tile_info.tile_n_idx * cutlass.Int32(self._cta_tile_n)
                + subtile_idx * cutlass.Int32(EN)
                + warp_lane_idx
            )
        if gate_col < gate_limit:
            self._stg_col_sf_atom_value(
                real_fc1_col_output_sf,
                row_block,
                gate_col,
                hidden_atoms,
                qg_col,
            )
        up_col = gate_col + up_col_offset
        if cutlass.const_expr(not self._gate_up_interleaved):
            if gate_col >= gate_limit:
                up_col = valid_inter
        if up_col < valid_inter:
            self._stg_col_sf_atom_value(
                real_fc1_col_output_sf,
                row_block,
                up_col,
                hidden_atoms,
                qu_col,
            )

    @cute.jit
    def _tma_store_tile(
        self,
        smem_tile: cute.Tensor,
        tma_atom: cute.CopyAtom,
        gmem_tile: cute.Tensor,
        cache_policy=None,
    ) -> None:
        tma_smem_src, tma_gmem_dst = cpasync.tma_partition(
            tma_atom,
            0,
            cute.make_layout(1),
            cute.group_modes(smem_tile, 0, 2),
            cute.group_modes(gmem_tile, 0, 2),
        )
        if cutlass.const_expr(cache_policy is None):
            cute.copy(tma_atom, tma_smem_src, tma_gmem_dst)
        else:
            cute.copy(tma_atom, tma_smem_src, tma_gmem_dst, cache_policy=cache_policy)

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
        """Issue one TMA store group for every dFC2 data plane."""
        tile_is_valid = valid_tokens > cutlass.Int32(0)
        if tile_is_valid:
            # grad_y1 is consumed immediately by dFC1 in phase_interleave; hint L2 retention.
            # Write-once WGrad aux planes (col_output, recompute) are not read until after the
            # megakernel finishes; hint evict_first so they do not displace hot weights or grad_y1.
            evict_last = Int64(_TMA_L2_EVICT_LAST)
            evict_first = Int64(_TMA_L2_EVICT_FIRST)
            self._tma_store_tile(
                cute.slice_(smem_d_buffer, (None, None, d_slot)),
                tma_atom_grad_y1,
                g_gate_2d,
                cache_policy=evict_last,
            )
            self._tma_store_tile(
                cute.slice_(
                    smem_d_buffer, (None, None, d_slot + cutlass.Int32(1))
                ),
                tma_atom_grad_y1,
                g_up_2d,
                cache_policy=evict_last,
            )
            next_slot = d_slot + cutlass.Int32(2)
            if cutlass.const_expr(self._dfc2_col_output):
                self._tma_store_tile(
                    cute.slice_(smem_d_buffer, (None, None, next_slot)),
                    tma_atom_col_output,
                    g_col_gate_2d,
                    cache_policy=evict_first,
                )
                self._tma_store_tile(
                    cute.slice_(
                        smem_d_buffer,
                        (None, None, next_slot + cutlass.Int32(1)),
                    ),
                    tma_atom_col_output,
                    g_col_up_2d,
                    cache_policy=evict_first,
                )
                next_slot = next_slot + cutlass.Int32(2)
            if cutlass.const_expr(self._dfc2_recompute):
                self._tma_store_tile(
                    cute.slice_(smem_d_buffer, (None, None, next_slot)),
                    tma_atom_recompute,
                    g_recompute_2d,
                    cache_policy=evict_first,
                )
        d_pipeline.producer_commit()


    @cute.jit
    def _subtile_dfc12_tmem_tensor(
        self,
        tmem_acc_tensor: cute.Tensor,
        subtile_idx,
        warp_idx,
    ) -> cute.Tensor:
        """
        Per-warp TMEM view for one fc2 subtile (EpilogueTileN=32 cols).
        """
        base = tmem_acc_tensor.iterator
        warp_lane_off = warp_idx * WarpThreadCount
        subtile_col_off = subtile_idx * EpilogueTileN
        total = (warp_lane_off << 16) + subtile_col_off
        subtile_ptr = base + cute.assume(total, divby=16)
        return cute.make_tensor(
            subtile_ptr,
            _TmemTranspose16x32Core._tmem_layout(32, EpilogueTileN),
        )

    @cute.jit
    def _advance_fc2_tmem_tensor(
        self,
        tmem_tensor: cute.Tensor,
        col_offset: int,
    ) -> cute.Tensor:
        new_ptr = tmem_tensor.iterator + cute.assume(col_offset, divby=16)
        return cute.make_tensor(
            new_ptr,
            _TmemTranspose16x32Core._tmem_layout(32, EpilogueTileN),
        )

    @cute.jit
    def _acc_pipeline_consumer_release(
        self,
        acc_pipeline,
        acc_consumer_state,
        is_release: bool,
    ) -> None:
        """Release the acc pipeline consumer."""
        if is_release:
            cute.arch.fence_view_async_tmem_load()
            acc_pipeline.consumer_release(acc_consumer_state)

    @cute.jit
    def _flush_peer_coalesced_64b(
        self,
        smem_64b_buf: cute.Tensor,
        peer_lo: cutlass.Int32,
        peer_hi: cutlass.Int32,
        byte_col_start: Int64,
        warp_idx: int,
        thread_in_warp,
    ) -> None:
        """Re-partition 1 warp (32 rows x 64B in SMEM) so 4 adjacent lanes write 64B contiguous."""
        s_u64 = cute.recast_tensor(smem_64b_buf, Int64)
        grp = thread_in_warp >> cutlass.Int32(2)  # 0..7
        sub = thread_in_warp & cutlass.Int32(3)   # 0..3 (16B chunk)
        col_byte_off = byte_col_start + Int64(sub * cutlass.Int32(16))
        for w in cutlass.range_constexpr(4):
            src_lane = cutlass.Int32(w * 8) + grp
            r_lo = cute.arch.shuffle_sync(peer_lo, src_lane)
            r_hi = cute.arch.shuffle_sync(peer_hi, src_lane)
            row_addr = (Int64(r_hi) << Int64(32)) | (Int64(r_lo) & Int64(0xFFFFFFFF))
            if row_addr != Int64(0):
                src_row = cutlass.Int32(warp_idx * WarpThreadCount) + src_lane
                v0 = s_u64[src_row, sub * cutlass.Int32(2)]
                v1 = s_u64[src_row, sub * cutlass.Int32(2) + cutlass.Int32(1)]
                stg_v2_b64(row_addr + col_byte_off, v0, v1)

    @cute.jit
    def _run_dfc1_subtile(
        self,
        subtile_idx,
        subtile_i,
        t_subtile: cute.Tensor,
        real_fc2_output: cute.Tensor,
        work_tile_info,
        valid_hidden,
        warp_idx: int,
        tidx,
        acc_pipeline,
        acc_consumer_state,
        peer_dest_row_addr,
        peer_lo=cutlass.Int32(0),
        peer_hi=cutlass.Int32(0),
        token_comm_args=None,
        rmem_sf_dfc1=None,
        smem_dfc1_coal_buffer=None,
        *,
        preload_acc=None,
    ) -> None:
        """fc2 subtile: LDTM + fp32->bf16 + STG."""
        iket.range_push("mxfp8_fc2_epilogue_subtile")
        dfc1_subtile_cnt = self._cta_tile_n // EpilogueTileN  # = 8
        r_acc_layout = cute.make_layout((((EpilogueTileN,), 1),), stride=(((1,), 0),))
        atom_t2r = cute.make_copy_atom(
            tcgen05.Ld32x32bOp(tcgen05.Repetition.x32), self.acc_dtype,
        )
        r_acc = cute.make_rmem_tensor(r_acc_layout.shape, self.acc_dtype)
        cute.copy(atom_t2r, t_subtile, r_acc)
        self._acc_pipeline_consumer_release(
            acc_pipeline, acc_consumer_state, subtile_i == 0,
        )

        hidden_group = (
            work_tile_info.tile_n_idx * cutlass.Int32(dfc1_subtile_cnt) + subtile_idx
        )
        hidden_col_start = (
            work_tile_info.tile_n_idx * cutlass.Int32(self._cta_tile_n)
            + subtile_idx * cutlass.Int32(EpilogueTileN)
        )
        thread_in_warp = tidx % WarpThreadCount
        token_row_in_cta = cutlass.Int32(warp_idx * WarpThreadCount) + thread_in_warp
        valid_tokens = work_tile_info.valid_tokens_in_cta_tile
        is_valid = token_row_in_cta < valid_tokens and hidden_col_start < valid_hidden

        if cutlass.const_expr(
            token_comm_args is not None
            and not self._token_back_by_dispatch
            and self._combine_mxfp8
        ):
            fp8_dtype = self._combine_format.act_dtype
            r_fp8 = cute.make_rmem_tensor(r_acc_layout.shape, fp8_dtype)
            qpvscale = quant_sfd_row(
                r_acc, r_fp8, 1.0, EpilogueTileN,
                cutlass.Float8E8M0FNU, fp8_dtype,
            )
            r_fp8_flat = cute.make_tensor(r_fp8.iterator, cute.make_layout(32))
            if cutlass.const_expr(self._dfc1_peer_coalesce and smem_dfc1_coal_buffer is not None):
                s_fp8 = cute.recast_tensor(smem_dfc1_coal_buffer, fp8_dtype)
                half_slot = subtile_idx & cutlass.Int32(1)
                if is_valid:
                    smem_half = cute.local_tile(
                        cute.slice_(s_fp8, (token_row_in_cta, None)),
                        (EpilogueTileN,),
                        (half_slot,),
                    )
                    sts_fp8_atom = cute.make_copy_atom(
                        cute.nvgpu.CopyUniversalOp(), fp8_dtype, num_bits_per_copy=256,
                    )
                    cute.copy(sts_fp8_atom, r_fp8_flat, smem_half)
                    self._write_sf_dfc1_buffer(rmem_sf_dfc1, subtile_idx, qpvscale)
                if (subtile_i & cutlass.Int32(1)) == cutlass.Int32(1):
                    cute.arch.sync_warp()
                    pair_col_start = (
                        work_tile_info.tile_n_idx * cutlass.Int32(self._cta_tile_n)
                        + (subtile_idx >> cutlass.Int32(1)) * cutlass.Int32(64)
                    )
                    if pair_col_start < valid_hidden:
                        self._flush_peer_coalesced_64b(
                            smem_dfc1_coal_buffer, peer_lo, peer_hi,
                            Int64(pair_col_start), warp_idx, thread_in_warp,
                        )
                    cute.arch.sync_warp()
            else:
                stg_fp8_atom = cute.make_copy_atom(
                    cute.nvgpu.CopyUniversalOp(), fp8_dtype, num_bits_per_copy=256,
                )
                dest_fp8_ptr = cute.make_ptr(
                    fp8_dtype,
                    peer_dest_row_addr + Int64(hidden_col_start),
                    cute.AddressSpace.gmem,
                    assumed_align=32,
                )
                if is_valid:
                    cute.copy(
                        stg_fp8_atom, r_fp8_flat,
                        cute.make_tensor(dest_fp8_ptr, cute.make_layout(32)),
                    )
                    self._write_sf_dfc1_buffer(rmem_sf_dfc1, subtile_idx, qpvscale)
        elif cutlass.const_expr(
            self._token_back_by_dispatch and self._combine_mxfp8
        ):
            pool_token_global = (
                work_tile_info.cumulative_data_physical_row
                + work_tile_info.tile_m_idx * cutlass.Int32(self._cta_tile_m)
                + token_row_in_cta
            )
            fp8_dtype = self._combine_format.act_dtype
            r_fp8 = cute.make_rmem_tensor(r_acc_layout.shape, fp8_dtype)
            qpvscale = quant_sfd_row(
                r_acc, r_fp8, 1.0, EpilogueTileN,
                cutlass.Float8E8M0FNU, fp8_dtype,
            )
            fp8_byte_addr = (
                token_comm_args.fc2_output_workspace.iterator.toint()
                + Int64(pool_token_global) * Int64(self._hidden_dfc1)
                + Int64(hidden_col_start)
            )
            stg_fp8_atom = cute.make_copy_atom(
                cute.nvgpu.CopyUniversalOp(), fp8_dtype, num_bits_per_copy=256,
            )
            aligned_fp8_iter = cute.make_ptr(
                fp8_dtype,
                fp8_byte_addr,
                cute.AddressSpace.gmem,
                assumed_align=32,
            )
            r_fp8_flat = cute.make_tensor(r_fp8.iterator, cute.make_layout(EpilogueTileN))
            if is_valid:
                cute.copy(
                    stg_fp8_atom, r_fp8_flat,
                    cute.make_tensor(aligned_fp8_iter, cute.make_layout(EpilogueTileN)),
                )
                self._write_sf_dfc1_buffer(rmem_sf_dfc1, subtile_idx, qpvscale)
        else:
            # BF16 path (default): fp32->bf16.
            r_bf16 = cute.make_rmem_tensor(r_acc_layout.shape, cutlass.BFloat16)
            r_bf16.store(r_acc.load().to(cutlass.BFloat16))
            if cutlass.const_expr(
                token_comm_args is not None
                and not self._token_back_by_dispatch
                and not self._rows_to_pool
                and self._dfc1_peer_coalesce
                and smem_dfc1_coal_buffer is not None
            ):
                s_bf16 = cute.recast_tensor(smem_dfc1_coal_buffer, cutlass.BFloat16)
                if is_valid:
                    cute.autovec_copy(
                        cute.make_tensor(r_bf16.iterator, cute.make_layout(EpilogueTileN)),
                        cute.slice_(s_bf16, (token_row_in_cta, None)),
                    )
                cute.arch.sync_warp()
                if hidden_col_start < valid_hidden:
                    self._flush_peer_coalesced_64b(
                        smem_dfc1_coal_buffer, peer_lo, peer_hi,
                        Int64(hidden_col_start) * Int64(2), warp_idx, thread_in_warp,
                    )
                cute.arch.sync_warp()
            else:
                stg_atom = cute.make_copy_atom(
                    cute.nvgpu.CopyUniversalOp(), cutlass.BFloat16, num_bits_per_copy=256,
                )
                for stg_half in cutlass.range(EpilogueTileN // 16, unroll_full=True):
                    reg_view = cute.make_tensor(
                        r_bf16.iterator + stg_half * 16,
                        cute.make_layout(16),
                    )
                    if cutlass.const_expr(
                        token_comm_args is not None
                        and not self._token_back_by_dispatch
                        and not self._rows_to_pool
                    ):
                        # epi_warps: peer-write grad_x directly to combine_output
                        # using the tile-hoisted peer_dest_row_addr.
                        hidden_off = hidden_col_start + cutlass.Int32(stg_half * 16)
                        if cutlass.const_expr(self._reduce_topk_in_epilogue):
                            if is_valid:
                                reg_u32 = cute.recast_tensor(reg_view, cutlass.Uint32)
                                for redg_i in cutlass.range_constexpr(16 // 4):
                                    chunk_ptr = cute.make_ptr(
                                        cutlass.BFloat16,
                                        peer_dest_row_addr
                                        + (hidden_off + cutlass.Int32(redg_i * 4))
                                        * cutlass.Int64(2),
                                        cute.AddressSpace.gmem,
                                        assumed_align=8,
                                    )
                                    _red_add_relaxed_sys_v2_bf16x2(
                                        chunk_ptr,
                                        cutlass.Uint32(reg_u32[2 * redg_i]),
                                        cutlass.Uint32(reg_u32[2 * redg_i + 1]),
                                    )
                        else:
                            dest_ptr = cute.make_ptr(
                                cutlass.BFloat16,
                                peer_dest_row_addr + hidden_off * cutlass.Int64(2),
                                cute.AddressSpace.gmem,
                                assumed_align=32,
                            )
                            if is_valid:
                                cute.copy(
                                    stg_atom, reg_view,
                                    cute.make_tensor(dest_ptr, cute.make_layout(16)),
                                )
                    else:
                        # Lean, dispatch-push, and WGrad-combine paths store to the local pool.
                        g_fc2_output_tile = cute.local_tile(
                            real_fc2_output,
                            (self._cta_tile_m, EpilogueTileN, 1),
                            (work_tile_info.tile_m_idx, hidden_group, 0),
                        )
                        g_fc2_slice = cute.slice_(g_fc2_output_tile, (None, None, 0))
                        g_thread_row = cute.local_tile(
                            g_fc2_slice, (1, 16), (token_row_in_cta, stg_half),
                        )
                        g_flat = cute.coalesce(g_thread_row)
                        aligned_iter = cute.make_ptr(
                            cutlass.BFloat16,
                            g_flat.iterator.toint(),
                            cute.AddressSpace.gmem,
                            assumed_align=32,
                        )
                        if is_valid:
                            cute.copy(stg_atom, reg_view, cute.make_tensor(aligned_iter, g_flat.layout))

        iket.range_pop()

    @cute.jit
    def _write_sf_dfc1_buffer(self, rmem_sf_dfc1, subtile_idx, qpvscale) -> None:
        """Scatter one subtile's E8M0 scale into the per-tile SF buffer."""
        for j in cutlass.range_constexpr(self._cta_tile_n // EpilogueTileN):
            if subtile_idx == cutlass.Int32(j):
                rmem_sf_dfc1[j] = qpvscale

    @cute.jit
    def _stg_sf_dfc1(
        self,
        rmem_sf_dfc1: cute.Tensor,
        token_comm_args,
        work_tile_info,
        valid_hidden,
        warp_idx: int,
        tidx,
    ) -> None:
        """Flush a task tile's dfc1 E8M0 scales to local fc2_output_sf."""
        dfc1_subtile_cnt = self._cta_tile_n // EpilogueTileN
        thread_in_warp = tidx % WarpThreadCount
        token_row_in_cta = cutlass.Int32(warp_idx * WarpThreadCount) + thread_in_warp
        if token_row_in_cta < work_tile_info.valid_tokens_in_cta_tile:
            pool_token_global = (
                work_tile_info.cumulative_data_physical_row
                + work_tile_info.tile_m_idx * cutlass.Int32(self._cta_tile_m)
                + token_row_in_cta
            )
            hidden_group_base = (
                work_tile_info.tile_n_idx * cutlass.Int32(dfc1_subtile_cnt)
            )
            sf_byte_addr = (
                token_comm_args.fc2_output_sf.iterator.toint()
                + Int64(pool_token_global) * Int64(self._dfc1_sf_block_pad)
                + Int64(hidden_group_base)
            )
            if cutlass.const_expr(self._dfc1_sf_batch8):
                stg_e8m0x8_from_f32(
                    sf_byte_addr,
                    rmem_sf_dfc1[0], rmem_sf_dfc1[1], rmem_sf_dfc1[2], rmem_sf_dfc1[3],
                    rmem_sf_dfc1[4], rmem_sf_dfc1[5], rmem_sf_dfc1[6], rmem_sf_dfc1[7],
                )
            else:
                for j in cutlass.range_constexpr(dfc1_subtile_cnt):
                    block_hidden_start = (
                        work_tile_info.tile_n_idx * cutlass.Int32(self._cta_tile_n)
                        + cutlass.Int32(j * EpilogueTileN)
                    )
                    if block_hidden_start < valid_hidden:
                        stg_e8m0_from_f32(sf_byte_addr + Int64(j), rmem_sf_dfc1[j])


    @cute.jit
    def _run_dfc1_task_tile(
        self,
        work_tile_info,
        tmem_acc_tensor: cute.Tensor,
        acc_pipeline,
        acc_consumer_state,
        is_odd_turn,
        sched_ext,
        gmem_fc2_output: cute.Tensor,
        valid_hidden,
        warp_idx: int,
        tidx,
        token_comm_args=None,
        smem_dfc1_coal_buffer=None,
    ) -> None:
        """fc2 (Linear2) task-tile body following fc1 pattern exactly."""
        real_fc2_output, _ = sched_ext.get_gmem_tensor(
            "fc2_output", gmem_fc2_output, work_tile_info,
        )

        peer_dest_row_addr = Int64(0)
        peer_lo = cutlass.Int32(0)
        peer_hi = cutlass.Int32(0)
        if cutlass.const_expr(
            token_comm_args is not None
            and not self._token_back_by_dispatch
        ):
            thread_in_warp = tidx % WarpThreadCount
            token_row_in_cta = (
                cutlass.Int32(warp_idx * WarpThreadCount) + thread_in_warp
            )
            if token_row_in_cta < work_tile_info.valid_tokens_in_cta_tile:
                pool_token_global = (
                    work_tile_info.cumulative_data_physical_row
                    + work_tile_info.tile_m_idx * cutlass.Int32(self._cta_tile_m)
                    + token_row_in_cta
                )
                metadata_u32 = cute.recast_tensor(
                    token_comm_args.token_src_metadata, cutlass.Uint32,
                )
                fc2_output_dest = Fc2OutputDest(
                    tensor=token_comm_args.combine_output,
                    metadata=metadata_u32,
                    peer_rank_ptr_mapper=token_comm_args.peer_rank_ptr_mapper,
                    reduce_topk_in_kernel=self._reduce_topk_in_epilogue,
                )
                peer_dest_row_addr = (
                    fc2_output_dest.resolve_token_row(
                        pool_token_global
                    ).iterator.toint()
                )
                peer_lo = cutlass.Int32(peer_dest_row_addr & Int64(0xFFFFFFFF))
                peer_hi = cutlass.Int32((peer_dest_row_addr >> Int64(32)) & Int64(0xFFFFFFFF))

        acc_pipeline.consumer_wait(acc_consumer_state)
        iket.range_push("mxfp8_dfc1_epi_tile")

        dfc1_subtile_cnt = self._cta_tile_n // EpilogueTileN  # = 8

        # Start subtile mirrors fc1: last for odd turn, first for even.
        start_subtile = dfc1_subtile_cnt - 1 if is_odd_turn else 0
        tmem_t = self._subtile_dfc12_tmem_tensor(
            tmem_acc_tensor, cutlass.Int32(start_subtile), warp_idx,
        )
        tmem_forward_cols = EpilogueTileN
        if is_odd_turn:
            tmem_forward_cols = -EpilogueTileN

        # Quantized combine: buffer the per-subtile E8M0 scales and flush them
        # in one stg.64 after the loop (see _stg_sf_dfc1).
        if cutlass.const_expr(self._combine_mxfp8 and token_comm_args is not None):
            layout_sf_dfc1 = cute.make_layout(dfc1_subtile_cnt)
            rmem_sf_dfc1 = cute.make_rmem_tensor(layout_sf_dfc1.shape, self.acc_dtype)
        else:
            rmem_sf_dfc1 = None

        for i in cutlass.range(0, dfc1_subtile_cnt, 1, unroll=1):
            subtile_idx = cutlass.Int32(i)
            if is_odd_turn:
                subtile_idx = cutlass.Int32(dfc1_subtile_cnt - 1 - i)
            self._run_dfc1_subtile(
                subtile_idx=subtile_idx,
                subtile_i=i,
                t_subtile=tmem_t,
                real_fc2_output=real_fc2_output,
                work_tile_info=work_tile_info,
                valid_hidden=valid_hidden,
                warp_idx=warp_idx,
                tidx=tidx,
                acc_pipeline=acc_pipeline,
                acc_consumer_state=acc_consumer_state,
                peer_dest_row_addr=peer_dest_row_addr,
                peer_lo=peer_lo,
                peer_hi=peer_hi,
                token_comm_args=token_comm_args,
                rmem_sf_dfc1=rmem_sf_dfc1,
                smem_dfc1_coal_buffer=smem_dfc1_coal_buffer,
            )

            tmem_t = self._advance_fc2_tmem_tensor(tmem_t, tmem_forward_cols)

        # The overlap boundary was released after the first TMEM read.
        if cutlass.const_expr(not self._overlapping_accum):
            self._acc_pipeline_consumer_release(acc_pipeline, acc_consumer_state, True)

        # Flush the buffered E8M0 scales (one stg.64 per thread when aligned).
        if cutlass.const_expr(self._combine_mxfp8 and token_comm_args is not None):
            self._stg_sf_dfc1(
                rmem_sf_dfc1=rmem_sf_dfc1,
                token_comm_args=token_comm_args,
                work_tile_info=work_tile_info,
                valid_hidden=valid_hidden,
                warp_idx=warp_idx,
                tidx=tidx,
            )

        iket.range_pop()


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
        d_pipeline,
        d_num_stage,
        tma_atom_grad_y1: cute.CopyAtom,
        gmem_topk_scores: cute.Tensor,
        gmem_fc2_output: cute.Tensor,
        gmem_fc1_done_counter: cute.Tensor,
        warp_idx: int,
        tidx,
        alpha,
        norm_const,
        gmem_beta: cute.Tensor,
        gmem_dprob: cute.Tensor,
        token_comm_args=None,
        smem_dfc1_coal_buffer=None,
    ) -> None:
        """
        Run the full MXFP8 dfc2+dfc1-fused (backward) epilogue task-tile loop.
        """
        acc_consumer_state = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Consumer, self._num_acc_pipeline_stages
        )
        task_tile_boundary_bar = pipeline.NamedBarrier(
            barrier_id=self._epilog_sync_bar_id,
            num_threads=32 * len(self._epilogue_warp_ids),
        )

        valid_hidden = cutlass.Int32(gmem_fc2_output.shape[1])
        is_odd_turn = cutlass.Int32(1)

        c_consumer_state = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Consumer, c_num_stage
        )

        bidx, bidy, bidz = cute.arch.block_idx()
        work_tile_info = sched_consumer.consume_work()

        flag_tracker = GpuReleaseFlagBatchTracker(
            flag_address=Int64(0),
            accumulated_flags=cutlass.Int32(0),
            phase=cutlass.Int32(work_tile_info.phase),
            thread_idx=tidx % (len(self._epilogue_warp_ids) * WarpThreadCount),
        )

        while work_tile_info.is_valid_tile:
            acc_stage_index = 0 if is_odd_turn else 1
            tmem_acc_stage_tesnor = tmem_acc_tensor[(None, None, None, acc_stage_index)]

            if work_tile_info.phase == cutlass.Int32(BlockPhase.Linear1):
                if cutlass.const_expr(sched_ext.ring_slots > 0):
                    sched_ext.acquire_slot(work_tile_info)
                c_consumer_state = self._run_dfc2_task_tile(
                    work_tile_info=work_tile_info,
                    tmem_acc_tensor=tmem_acc_stage_tesnor,
                    acc_pipeline=acc_pipeline,
                    acc_consumer_state=acc_consumer_state,
                    is_odd_turn=is_odd_turn,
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
                    warp_idx=warp_idx,
                    tidx=tidx,
                    norm_const=norm_const,
                    gmem_topk_scores=gmem_topk_scores,
                    gmem_beta=gmem_beta,
                    gmem_dprob=gmem_dprob,
                    d_pipeline=d_pipeline,
                    d_num_stage=d_num_stage,
                    token_comm_args=token_comm_args,
                )
            else:
                self._run_dfc1_task_tile(
                    work_tile_info=work_tile_info,
                    tmem_acc_tensor=tmem_acc_stage_tesnor,
                    acc_pipeline=acc_pipeline,
                    acc_consumer_state=acc_consumer_state,
                    is_odd_turn=is_odd_turn,
                    sched_ext=sched_ext,
                    gmem_fc2_output=gmem_fc2_output,
                    valid_hidden=valid_hidden,
                    warp_idx=warp_idx,
                    tidx=tidx,
                    token_comm_args=token_comm_args,
                    smem_dfc1_coal_buffer=smem_dfc1_coal_buffer,
                )

            acc_consumer_state.advance()
            is_odd_turn = cutlass.Int32(1) - is_odd_turn

            cur_was_linear1 = work_tile_info.phase == cutlass.Int32(BlockPhase.Linear1)
            cur_fc1_counter_slot = (
                work_tile_info.cumulative_token_block_count
                + work_tile_info.tile_m_idx // cutlass.Int32(self._atom_thr_size)
            )
            cur_dfc2_tile_n_idx = work_tile_info.tile_n_idx
            cur_fc2_expert_idx = work_tile_info.expert_idx

            if cur_was_linear1:
                cute.arch.cp_async_bulk_commit_group()
                cute.arch.cp_async_bulk_wait_group(0)
                cute.arch.fence_proxy("async")
                cute.arch.fence_acq_rel_gpu()

            task_tile_boundary_bar.arrive_and_wait()

            if cur_was_linear1:
                if cutlass.const_expr(self._dfc2_subtile_publish):
                    # One dFC2 N256 task makes one dFC1 K512 chunk visible.
                    # Both CTAs publish independent bits after all task stores
                    # have drained and the task-boundary fence/barrier above.
                    mma_pair_cta = bidx % cutlass.Int32(self._atom_thr_size)
                    ready_bit_idx = (
                        cur_dfc2_tile_n_idx
                        * cutlass.Int32(self._atom_thr_size)
                        + mma_pair_cta
                    )
                    ready_bit = cutlass.Int32(1) << ready_bit_idx
                    if tidx == cutlass.Int32(0):
                        ready_mask_ptr = (
                            gmem_fc1_done_counter.iterator + cur_fc1_counter_slot
                        )
                        cute.arch.red(
                            ready_mask_ptr.llvm_ptr,
                            ready_bit,
                            op="or",
                            dtype="b32",
                            sem="release",
                            scope="gpu",
                        )

            # In ring mode the first publications make the row tile ready.
            # Every dFC1 CTA retires after consuming its accumulator, hence
            # after the last TMA read. Fence async-proxy reads to global before
            # releasing the ring slot via generic-proxy atomic add.
            if cutlass.const_expr(sched_ext.ring_slots > 0):
                if not cur_was_linear1:
                    cute.arch.fence_proxy("async.global")
                if tidx == cutlass.Int32(0):
                    red_add_release_gpu_s32(
                        gmem_fc1_done_counter.iterator + cur_fc1_counter_slot,
                        cutlass.Int32(1),
                    )

            # The rolling scheduler may hold the next consumer descriptor until
            # this task's ready bits are visible.  Publish completion before
            # blocking on that descriptor; phase-dependent flag batching below
            # still observes the next task's phase.
            work_tile_info = sched_consumer.consume_work()

            if cur_was_linear1:
                if cutlass.const_expr(self._dfc2_subtile_publish or sched_ext.ring_slots > 0):
                    # Suppress the legacy completion ADD but still advance the
                    # batched flag tracker's phase/flush state.
                    flag_tracker = flag_tracker.accumulate(
                        work_tile_info.phase,
                        self._epi_fc1_batch,
                        (gmem_fc1_done_counter.iterator + cur_fc1_counter_slot).toint(),
                        True,
                    )
                else:
                    flag_tracker = flag_tracker.accumulate(
                        work_tile_info.phase,
                        self._epi_fc1_batch,
                        (gmem_fc1_done_counter.iterator + cur_fc1_counter_slot).toint(),
                    )
            else:
                if cutlass.const_expr(
                    self._token_back_by_dispatch or self._combine_mxfp8
                ):
                    # Fence before (deferred) counter release: make the fc2
                    # pool-output STG writes device-visible.
                    cute.arch.fence_acq_rel_gpu()
                    fc2_flag_addr = (
                        token_comm_args.fc2_done_counter.iterator + cur_fc2_expert_idx
                    ).toint()
                else:
                    fc2_flag_addr = Int64(0)
                no_fire: cutlass.Constexpr = not (
                    self._token_back_by_dispatch or self._combine_mxfp8
                )
                flag_tracker = flag_tracker.accumulate(
                    work_tile_info.phase,
                    self._epi_fc2_batch,
                    fc2_flag_addr,
                    no_fire,
                )

        flag_tracker.fire()

        d_pipeline.producer_tail()
