# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Autonomous epilogue for the fused fc1+fc2 swap-AB MegaMoE kernel.

Component boundaries use ``TensorWithContract`` to keep per-thread RMEM layout
semantics explicit across transpose, activation, quantization, and store stages.
"""

from typing import Optional, Tuple, Type, Union, Any
import dataclasses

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
from ......helpers.mxfp8_col_requant import (
    warp_max_u32,
    bits_f32,
    cvt_dn_fp8x2_portable,
    cvt_scaled_up_bf16x2,
    e8m0_raw_from_bf16,
    max_xorsign_abs_bf16x2,
)
from ......helpers.bi_arithmetic.activation import ActivationVariant, PackedF32, activation_accumulator
from ......helpers.training_fwd_batch_invariant import quantize_fc1, store_quantized_combine
from ......helpers.tmem_transpose import _TmemTranspose16x32Core
from ......helpers.flag_batch import GpuReleaseFlagBatchTracker
from ......helpers.ptx_helpers import (
    cp_async_bulk_s2g,
    red_async_add_release_gpu_s32,
    cvt_f32_to_ue8m0_raw_i32,
    red_add_relaxed_sys_v2_bf16x2 as _red_add_relaxed_sys_v2_bf16x2,
    red_add_release_gpu_s32,
    stg_e8m0_from_f32,
    stg_e8m0x8_from_f32,
    stg_v2_b64,
)
from ......helpers.act_quant import quant_sfd_row, swiglu_act
from ......quant_def import CombineFormat
from ......communication.token_protocol import TokenSrcMetadata
from .....schedulers.fc12_mapping import BlockPhase

Fc1GateUpInterleave = 32
EpilogueTileN = 32
Fc1EpilogueOutputTileM = 256
WarpThreadCount = 32
EpiWarpCount = 4
Fc1CTMAStages = 1


# =============================================================================
# Fc2OutputDest  (MegaMoE fc2 STG destination resolver, non-swap MXFP8 path)
# =============================================================================


@dataclasses.dataclass(frozen=True)
class Fc2OutputDest:
    """fc2 output destination in MoE-domain ``(token_max, topk, hidden)`` layout."""

    tensor: cute.Tensor
    metadata: Optional[cute.Tensor] = None
    peer_rank_ptr_mapper: Any = None
    reduce_topk_in_kernel: bool = False

    def __post_init__(self) -> None:
        if (self.metadata is None) != (self.peer_rank_ptr_mapper is None):
            raise ValueError(
                "Fc2OutputDest: ``metadata`` and ``peer_rank_ptr_mapper`` must be "
                "both None (direct mode) or both non-None (MegaMoE / indirect "
                "mode).  Got metadata="
                f"{'set' if self.metadata is not None else 'None'}, "
                f"peer_rank_ptr_mapper="
                f"{'set' if self.peer_rank_ptr_mapper is not None else 'None'}."
            )

    @cute.jit
    def resolve_token_row(self, pool_token_global) -> cute.Tensor:
        """Return the ``(hidden,)`` BF16 GMEM row this pool token's STG lands on."""
        if cutlass.const_expr(self.metadata is None):
            # Int64 token coord: the (token, topk, hidden) row offset is token*(topk*hidden),
            # which overflows int32 once max_tokens*topk*hidden > 2^31 (mirrors inference).
            return cute.slice_(self.tensor, (Int64(pool_token_global), 0, None))

        md = TokenSrcMetadata.load(
            self.metadata.iterator.toint()
            + Int64(pool_token_global) * Int64(TokenSrcMetadata.nbytes)
        )
        src_rank = md.src_rank
        src_token = md.src_token
        if cutlass.const_expr(self.reduce_topk_in_kernel):
            src_topk = cutlass.Int32(0)
        else:
            src_topk = md.src_topk
        # Int64 token coord: src_token*(topk*hidden) overflows int32 once
        local_row = cute.slice_(self.tensor, (Int64(src_token), src_topk, None))
        # next's SymmetricBufferDevice exposes ``map_pointer``
        peer_iter = self.peer_rank_ptr_mapper.map_pointer(
            local_row.iterator, src_rank,
        )
        return cute.make_tensor(peer_iter, local_row.layout)


# =============================================================================
# GluMxfp8Epilogue
# =============================================================================

class GluMxfp8Epilogue:

    _SubtileBarIdBase = 4
    # Named barrier for cross-warp sync during raw-C TMA stores.
    _CStoreBarId = 10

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
        c_dtype: Type[cutlass.Numeric] = cutlass.BFloat16,
        glu_clamp: Optional[float] = None,
        epilog_sync_bar_id: int = 1,
        epilogue_warp_ids: Tuple[int, ...] = (0, 1, 2, 3),
        static_expert_shape: Optional[Tuple[int, int, int]] = None,
        fc2_in_kernel_topk_reduce: bool = False,
        token_back_by_dispatch: bool = False,
        epi_flag_batch: Optional[Tuple[int, int]] = (1, 1),
        apply_topk_in_fc1: bool = False,
        generate_c: bool = False,
        use_stg_fc1: bool = False,
        combine_format: Optional[Any] = None,
        act_func: str = "swiglu",
        activation_variant: Optional[ActivationVariant] = None,
        batch_invariant: bool = False,
        fc2_use_bulk: bool = False,
        fc2_tma_stages: Optional[int] = None,
        fc2_bulk_ring: int = 1,
        fc2_row_skew_bytes: int = 0,
        use_stg_fc1_c: bool = False,
        gate_up_interleaved: bool = True,
        fc1_immediate_publish: bool = False,
        ring_enabled: bool = False,
        fc1_only: bool = False,
        bf16_swiglu_io: bool = False,
        enable_token_comm: bool = False,
    ) -> None:
        # False: the fc1 tile holds gate in its first N/2 columns and up in its last N/2.
        self._gate_up_interleaved = gate_up_interleaved
        self._fc1_immediate_publish = fc1_immediate_publish
        self._ring_enabled = ring_enabled
        self._fc1_only = fc1_only
        self._act_func = act_func
        self.activation_variant = activation_variant
        self.batch_invariant = batch_invariant
        self._legacy_quant = activation_variant is not None and activation_variant.family == "mxfp8_legacy"
        self._bf16_swiglu_io = bf16_swiglu_io
        self.fc1_output_dtype = fc1_output_dtype
        self.fc1_output_layout = fc1_output_layout
        self.acc_dtype = acc_dtype
        self.sf_dtype = sf_dtype
        self._sf_vec_size = sf_vec_size
        self._c_dtype = c_dtype
        self._epilog_sync_bar_id = epilog_sync_bar_id
        self._epilogue_warp_ids = epilogue_warp_ids
        self._use_2cta_instrs = use_2cta_instrs

        self._atom_thr_size = 2 if use_2cta_instrs else 1
        self._cta_tile_m = mma_tiler_mnk[0] // self._atom_thr_size
        self._cta_tile_n = mma_tiler_mnk[1]
        self._mma_tiler_k = mma_tiler_mnk[2]
        self._cta_tile_n_sfb = ((mma_tiler_mnk[1] + 127) // 128) * 128
        self._static_expert_shape = static_expert_shape
        if (
            static_expert_shape is not None
            and static_expert_shape[2] % (self._cta_tile_m * cluster_shape_mn[0]) == 0
        ):
            self._fc2_stg_needs_predicate: bool = False
        else:
            self._fc2_stg_needs_predicate: bool = True

        # SwiGLU folds one gate/up pair into each intermediate column.
        self._epi_tile = (EpilogueTileN, self._cta_tile_n // 2)
        self._subtile_cnt = self._cta_tile_n // 2 // EpilogueTileN

        # SM100 uses two logical accumulators whose 32-column overlap is
        # protected by a single producer/consumer stage and early release.
        # A pair of N128 accumulators and their scales fit in disjoint TMEM
        # columns. The wider tile overlaps 32 columns and releases after the
        # first edge read; disjoint rings release only after the final read.
        self._overlapping_accum = self._cta_tile_n == 256
        self._fc1_release_subtile = 0 if self._overlapping_accum else self._subtile_cnt - 1
        self._fc2_release_subtile = 0 if self._overlapping_accum else self._cta_tile_n // EpilogueTileN - 1
        self.warp_gate_tma = False
        self.warp_output_tma = False
        self.compact_output_tma = False
        self.fc1_unroll = False
        self.defer_fc2_remote = False
        self._num_acc_stage = 2
        self._num_acc_pipeline_stages = 1 if self._overlapping_accum else 2

        k = self._mma_tiler_k
        self._num_sfa_tmem_cols = self._cta_tile_m * k // sf_vec_size * 4 // 4 // 128
        self._num_sfb_tmem_cols = (
            self._cta_tile_n_sfb * k // sf_vec_size * 4 // 4 // 128
        )

        self._num_sf_tmem_cols = 32
        self._num_accumulator_tmem_cols = (
            self._cta_tile_n * self._num_acc_stage - (self._num_sf_tmem_cols if self._overlapping_accum else 0)
        )

        self._fc2_in_kernel_topk_reduce = fc2_in_kernel_topk_reduce
        self._token_back_by_dispatch = token_back_by_dispatch
        self._apply_topk_in_fc1 = apply_topk_in_fc1
        self._generate_c = generate_c
        self._use_stg_fc1 = use_stg_fc1
        self._use_stg_fc1_c = use_stg_fc1_c
        # combine_format determines fc2 output encoding: bf16 (default) or quantized.
        if combine_format is None:
            combine_format = CombineFormat.parse("bf16")
        self._combine_format = combine_format
        self._bi_wire = None
        if batch_invariant and combine_format.is_quantized:
            self._bi_wire = "nvfp4" if combine_format.scale_block == 16 else "mxfp8"
        self._combine_mxfp8 = combine_format.is_quantized and self._bi_wire is None
        # sf_block_pad for fc2 MXFP8 combine
        if self._combine_mxfp8 and static_expert_shape is not None:
            _hidden_fc2 = static_expert_shape[2]
            _sf_blocks_fc2 = _hidden_fc2 // EpilogueTileN
            self._fc2_sf_block_pad = ((_sf_blocks_fc2 + 15) // 16) * 16
            self._hidden_fc2 = _hidden_fc2
        else:
            self._fc2_sf_block_pad = 0
            self._hidden_fc2 = 0
        # batching stg.64 SF
        self._fc2_sf_batch8 = (
            self._combine_mxfp8
            and self._hidden_fc2 > 0
            and (self._hidden_fc2 % self._cta_tile_n == 0)
            and (self._cta_tile_n // EpilogueTileN == 8)
        )
        if not gate_up_interleaved and static_expert_shape is None:
            raise ValueError("gate_up_interleaved=False requires static_expert_shape.")
        # Column of the first up element in the raw-C tensor (non-interleaved layout only).
        self._c_up_col_base = (
            static_expert_shape[1] // 2 if not gate_up_interleaved else 0
        )
        # Raw-C TMA tile: one gate+up block when interleaved, one gate or up block otherwise.
        self._epi_tile_c = (
            self._cta_tile_m,
            (2 if gate_up_interleaved else 1) * Fc1GateUpInterleave,
        )
        self._epi_fc1_batch = max(1, epi_flag_batch[0])
        self._epi_fc2_batch = max(1, epi_flag_batch[1])

        self.glu_clamp = (
            cutlass.Float32(glu_clamp) if glu_clamp is not None else None
        )

        self._fc2_subtile_cnt = self._cta_tile_n // EpilogueTileN  # = 8
        self._fc2_use_tma = (
            bool(fc2_use_bulk) and token_back_by_dispatch and self._combine_mxfp8
        )
        _ublk_hidden_ok = (
            self._combine_mxfp8
            and static_expert_shape is not None
            and self._hidden_fc2 % self._cta_tile_n == 0
        )
        self._fc2_use_ublk = (
            bool(fc2_use_bulk) and (not token_back_by_dispatch) and _ublk_hidden_ok
        )
        self._bf16_bulk_combine = bool(fc2_use_bulk) and not self._combine_mxfp8 and not token_back_by_dispatch
        if fc2_bulk_ring not in (1, 2, 4) or (fc2_bulk_ring != 1 and not self._bf16_bulk_combine):
            raise ValueError("fc2_bulk_ring needs direct BF16 bulk combine and a depth of 1, 2, or 4.")
        self._fc2_bulk_ring = fc2_bulk_ring
        if fc2_row_skew_bytes not in (0, 16, 32) or (fc2_row_skew_bytes and not self._bf16_bulk_combine):
            raise ValueError("FC2 row skew requires direct BF16 bulk combine and 0, 16 or 32 bytes.")
        self._fc2_row_skew_bytes = fc2_row_skew_bytes
        self._fc2_use_ublk |= self._bf16_bulk_combine
        self._fc2_needs_staging = self._fc2_use_tma or self._fc2_use_ublk
        if fc2_tma_stages is not None and not 1 <= fc2_tma_stages <= self._fc2_subtile_cnt:
            raise ValueError(
                f"fc2_tma_stages must be in [1, {self._fc2_subtile_cnt}], got {fc2_tma_stages}."
            )
        if self._fc2_needs_staging:
            self._fc2_tma_stages = (
                fc2_tma_stages if fc2_tma_stages is not None else min(2, self._fc2_subtile_cnt)
            )
        else:
            self._fc2_tma_stages = 0
        if self._bf16_bulk_combine and self._fc2_subtile_cnt % self._fc2_tma_stages:
            raise ValueError("BF16 bulk combine groups must divide the number of FC2 subtiles.")
        self._fc2_wire_dtype = (
            self._combine_format.act_dtype if self._combine_mxfp8 else cutlass.BFloat16
        )
        self._fc2_tma_stage_bytes = (
            self._cta_tile_m * EpilogueTileN * self._fc2_wire_dtype.width // 8
        )
        self._fc2_tma_staging_bytes = self.fc2_tma_stages * self._fc2_tma_stage_bytes
        self._fc2_tma_staging_bytes += self._cta_tile_m * self._fc2_row_skew_bytes

        self._fc2_reduce_coalesce = bool(self._fc2_in_kernel_topk_reduce)
        # Warp-coalesced 64B (4 x stg.v2.b64) peer-write transpose over NVLink.
        # Enabled when direct FC1/C stores leave unused SMEM so AB stages stay intact.
        _peer_coal_shape_ok = (not self._combine_mxfp8) or (
            static_expert_shape is not None and static_expert_shape[2] % 64 == 0
        )
        self._fc2_peer_coalesce = (
            bool(enable_token_comm)
            and (not self._token_back_by_dispatch)
            and (not self._fc2_reduce_coalesce)
            and (not self._fc2_needs_staging)
            and self._use_stg_fc1
            and ((not self._generate_c) or self._use_stg_fc1_c)
            and _peer_coal_shape_ok
        )
        # 8 KiB staging tile: (cta_tile_m tokens x EpilogueTileN BF16) = 64 B/row.
        self._fc2_reduce_staging_bytes = (
            self._cta_tile_m * EpilogueTileN * cutlass.BFloat16.width // 8
            if (self._fc2_reduce_coalesce or self._fc2_peer_coalesce)
            else 0
        )

    # -- Codegen-time queries  --

    @property
    def epi_tile(self) -> Tuple[int, int]:
        return self._epi_tile

    @property
    def num_acc_pipeline_stages(self) -> int:
        return self._num_acc_pipeline_stages

    @property
    def num_acc_stage(self) -> int:
        return self._num_acc_stage

    @property
    def overlapping_accum(self) -> bool:
        return self._overlapping_accum

    @property
    def num_sf_tmem_cols(self) -> int:
        return self._num_sf_tmem_cols

    @property
    def subtile_cnt(self) -> int:
        return self._subtile_cnt

    @property
    def cta_tile_n(self) -> int:
        return self._cta_tile_n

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

    @property
    def epi_tile_c(self) -> Tuple[int, int]:
        """TMA tile for raw gate+up output: (cta_tile_m=128, 2*Fc1GateUpInterleave=64) fp32."""
        return self._epi_tile_c

    def staged_c_smem_layout(self, n_stages: int):
        """SMEM layout for n_stages of raw gate+up (Float32, row-major, epi_tile_c)."""
        # Non-interleaved: each stage is a gate tile followed by an up tile.
        return sm100_utils.make_smem_layout_epi(
            self._c_dtype,
            self.fc1_output_layout,  # same N-major direction as fc1 output
            self._epi_tile_c,
            n_stages * (EpiWarpCount if self.warp_gate_tma else 1) * (1 if self._gate_up_interleaved else 2),
        )

    @property
    def c_smem_layout_one_stage(self):
        return cute.select(self.staged_c_smem_layout(1), mode=[0, 1])

    @property
    def c_bytes_per_stage(self) -> int:
        return cute.size_in_bytes(self._c_dtype, self.c_smem_layout_one_stage) * (EpiWarpCount if self.warp_gate_tma else 1) * (
            1 if self._gate_up_interleaved else 2
        )

    # ── FC2 TMASTG staging ───────────────────────────────────────────────
    @property
    def fc2_use_tma(self) -> bool:
        return self._fc2_use_tma

    @property
    def fc2_use_ublk(self) -> bool:
        return self._fc2_use_ublk

    @property
    def fc2_needs_staging(self) -> bool:
        """True when the FC2 store stages into the SMEM tile: either the dispatch
        TMASTG path (``fc2_use_tma``) or the epi_warps UBLK path (``fc2_use_ublk``)."""
        return self._fc2_needs_staging

    @property
    def fc2_tma_stages(self) -> int:
        return self._fc2_tma_stages * self._fc2_bulk_ring

    @property
    def fc2_tma_staging_bytes(self) -> int:
        return self._fc2_tma_staging_bytes

    @property
    def fc2_tma_tile(self) -> Tuple[int, int]:
        """TMA store tile: (cta_tile_m=128 tokens, EpilogueTileN=32 hidden)."""
        return (self._cta_tile_m, EpilogueTileN)

    def fc2_tma_staged_smem_layout(self, n_stages: int):
        """Row-major (128 tokens, 32 hidden, n_stages) staging tile for the FC2
        bulk store.  No swizzle: each thread owns one token row and writes its 32
        contiguous wire-dtype elements as a single 256-bit STS, and a 32-byte
        innermost box is a valid (unswizzled) TMA tile.  ``select(mode=[0,1])``
        yields the single-stage tile used to build the TMA atom."""
        cta_tile_m = self._cta_tile_m
        if self._bf16_bulk_combine:
            # Keep a token's consecutive N subtiles adjacent for a single peer S2G.
            return cute.make_layout((cta_tile_m, EpilogueTileN, n_stages),
                                    stride=(n_stages * EpilogueTileN + self._fc2_row_skew_bytes // 2, 1, EpilogueTileN))
        stage_stride = cta_tile_m * EpilogueTileN
        layout = cute.make_layout(
            (cta_tile_m, EpilogueTileN, n_stages),
            stride=(EpilogueTileN, 1, stage_stride if n_stages > 1 else 0),
        )
        return layout

    @property
    def fc2_tma_smem_layout_one_stage(self):
        return cute.select(self.fc2_tma_staged_smem_layout(1), mode=[0, 1])

    # ── FC2 in-kernel reduce coalescing ──────────────────────────────────
    @property
    def fc2_reduce_coalesce(self) -> bool:
        return self._fc2_reduce_coalesce

    @property
    def fc2_peer_coalesce(self) -> bool:
        return self._fc2_peer_coalesce

    @property
    def fc2_reduce_staging_bytes(self) -> int:
        return self._fc2_reduce_staging_bytes

    def fc2_reduce_smem_layout(self):
        """Row-major (cta_tile_m tokens, EpilogueTileN hidden) bf16 transpose tile.
        Each epi thread writes its token's contiguous hidden row (64 B STS); the
        coalesced-issue re-partition reads 4-elem chunks hidden-major."""
        return cute.make_layout(
            (self._cta_tile_m, EpilogueTileN), stride=(EpilogueTileN, 1)
        )

    @staticmethod
    @cute.jit
    def tma_store_fc1_output(
        warp_idx,
        sC,
        store_idx,
        tma_atom_fc1_output: cute.CopyAtom,
        g_fc1_output_subtile_view: cute.Tensor,
        valid_tokens,
    ) -> None:
        """Per-warp TMA store for FC1 output."""
        cute.arch.fence_proxy("async.shared", space="cta")
        sC_stage = cute.slice_(sC, (None, None, store_idx))
        g_fc1_output_2d = cute.slice_(g_fc1_output_subtile_view, (None, None, 0))
        bSG_sC, bSG_g = cpasync.tma_partition(
            tma_atom_fc1_output,
            0,
            cute.make_layout(1),
            cute.group_modes(sC_stage, 0, 2),
            cute.group_modes(g_fc1_output_2d, 0, 2),
        )

        leader_warp = store_idx
        tile_has_valid = (
            store_idx * cutlass.Int32(EpilogueTileN) < valid_tokens
        )

        bar_id = store_idx + cutlass.Int32(GluMxfp8Epilogue._SubtileBarIdBase)
        bar = pipeline.NamedBarrier(
            barrier_id=bar_id,
            num_threads=EpiWarpCount * WarpThreadCount,
        )
        if warp_idx == leader_warp:
            bar.arrive_and_wait()
            # TMA bulk-tensor stores are all-or-nothing per issue (no per-element
            # `pred` mask, no scalar predicate arg), so guard the whole copy with
            # a runtime `if`.  Skips fully-padding token-tiles that would alias
            # the next expert's region.
            if tile_has_valid:
                cute.copy(tma_atom_fc1_output, bSG_sC, bSG_g)
        else:
            bar.arrive()

    @cute.jit
    def _store_fc1_c_direct(
        self, r_gate, r_up, gmem_c_subtile_view, work_tile_info, warp_idx, tidx,
    ) -> None:
        # Each lane owns one token and two contiguous 32-element BF16 vectors.
        # Padding in C is not an output contract; avoid writing invalid tokens.
        row = cutlass.Int32(warp_idx * WarpThreadCount) + tidx % cutlass.Int32(WarpThreadCount)
        if row < work_tile_info.valid_tokens_in_cta_tile:
            gate = cute.make_rmem_tensor((Fc1GateUpInterleave,), self._c_dtype)
            up = cute.make_rmem_tensor((Fc1GateUpInterleave,), self._c_dtype)
            gate.store(cute.coalesce(r_gate).load().to(self._c_dtype))
            up.store(cute.coalesce(r_up).load().to(self._c_dtype))
            row_view = cute.local_tile(
                gmem_c_subtile_view, (1, self._epi_tile_c[1], 1), (row, 0, 0),
            )
            # Interleaved: up follows its gate block; otherwise it sits half the gate+up width later.
            up_elem_offset = (
                Fc1GateUpInterleave if self._gate_up_interleaved else self._c_up_col_base
            )
            ptr = cute.make_ptr(
                self._c_dtype, row_view.iterator.toint(),
                cute.AddressSpace.gmem, assumed_align=32,
            )
            atom = cute.make_copy_atom(
                cute.nvgpu.CopyUniversalOp(), self._c_dtype, num_bits_per_copy=256,
            )
            cute.copy(atom, gate, cute.make_tensor(ptr, cute.make_layout(Fc1GateUpInterleave)))
            cute.copy(atom, up, cute.make_tensor(
                ptr + up_elem_offset, cute.make_layout(Fc1GateUpInterleave),
            ))

    @cute.jit
    def _store_fc1_c_subtile(
        self,
        r_gate: cute.Tensor,
        r_up: cute.Tensor,
        smem_c_buffer: cute.Tensor,
        tma_atom_c: cute.CopyAtom,
        gmem_c_subtile_view: cute.Tensor,
        c_buffer_idx,
        work_tile_info,
        warp_idx: int,
        tidx,
        c_pipeline,
    ) -> None:
        """Store pre-SwiGLU gate/up accumulators to the global C tensor via SMEM staging."""
        r_layout = cute.make_layout((((Fc1GateUpInterleave,), 1),), stride=(((1,), 0),))

        # Cast acc_dtype (Float32) → c_dtype (e.g. BFloat16) before R2S.
        r_gate_c = cute.make_rmem_tensor(r_layout.shape, self._c_dtype)
        r_up_c = cute.make_rmem_tensor(r_layout.shape, self._c_dtype)
        r_gate_c.store(r_gate.load().to(self._c_dtype))
        r_up_c.store(r_up.load().to(self._c_dtype))

        r2s_c_atom = cute.make_copy_atom(
            cute.nvgpu.CopyUniversalOp(), self._c_dtype, num_bits_per_copy=128,
        )
        thread_in_warp_c = tidx % cutlass.Int32(WarpThreadCount)
        c_row = cutlass.Int32(warp_idx * EpilogueTileN) + thread_in_warp_c
        if cutlass.const_expr(self.warp_gate_tma):
            c_row = thread_in_warp_c
            c_buffer_idx = c_buffer_idx * cutlass.Int32(EpiWarpCount) + warp_idx
        if cutlass.const_expr(self._gate_up_interleaved):
            sC_raw_stage = cute.slice_(smem_c_buffer, (None, None, c_buffer_idx))
            sC_up_stage = sC_raw_stage
            c_up_block = 1
        else:
            sC_raw_stage = cute.slice_(smem_c_buffer, (None, None, c_buffer_idx * 2))
            sC_up_stage = cute.slice_(smem_c_buffer, (None, None, c_buffer_idx * 2 + 1))
            c_up_block = 0
        c_gate_smem = cute.local_tile(
            sC_raw_stage, (1, Fc1GateUpInterleave), (c_row, cutlass.Int32(0)),
        )
        cute.copy(r2s_c_atom, cute.coalesce(r_gate_c), cute.coalesce(c_gate_smem))
        c_up_smem = cute.local_tile(
            sC_up_stage, (1, Fc1GateUpInterleave), (c_row, cutlass.Int32(c_up_block)),
        )
        cute.copy(r2s_c_atom, cute.coalesce(r_up_c), cute.coalesce(c_up_smem))

        # Fence + barrier: ensure all warps have written before TMA issue.
        cute.arch.fence_proxy("async.shared", space="cta")
        c_store_bar = pipeline.NamedBarrier(
            barrier_id=self._CStoreBarId,
            num_threads=EpiWarpCount * WarpThreadCount,
        )
        if cutlass.const_expr(self.warp_gate_tma):
            cute.arch.sync_warp()
        else:
            c_store_bar.arrive_and_wait()

        # Warp 0 issues TMA S2G, commits, then pre-acquires the next stage so
        # smem is guaranteed free before the next call's R2S writes.
        if cutlass.const_expr(self.warp_gate_tma) or warp_idx == 0:
            first_row = cutlass.Int32(0)
            if cutlass.const_expr(self.warp_gate_tma):
                first_row = warp_idx * cutlass.Int32(EpilogueTileN)
            if work_tile_info.valid_tokens_in_cta_tile > first_row:
                g_c_2d = cute.slice_(gmem_c_subtile_view, (None, None, 0))
                bSG_sC, bSG_gC = cpasync.tma_partition(
                    tma_atom_c, 0, cute.make_layout(1),
                    cute.group_modes(sC_raw_stage, 0, 2),
                    cute.group_modes(g_c_2d, 0, 2),
                )
                if cutlass.const_expr(self.evict_saved_gate_up):
                    cute.copy(tma_atom_c, bSG_sC, bSG_gC, cache_policy=Int64(0x12F0000000000000))
                else:
                    cute.copy(tma_atom_c, bSG_sC, bSG_gC)
                if cutlass.const_expr(not self._gate_up_interleaved):
                    g_c_up_2d = cute.domain_offset(
                        (0, self._c_up_col_base), g_c_2d
                    )
                    bSG_sC_up, bSG_gC_up = cpasync.tma_partition(
                        tma_atom_c, 0, cute.make_layout(1),
                        cute.group_modes(sC_up_stage, 0, 2),
                        cute.group_modes(g_c_up_2d, 0, 2),
                    )
                    if cutlass.const_expr(self.evict_saved_gate_up):
                        cute.copy(tma_atom_c, bSG_sC_up, bSG_gC_up, cache_policy=Int64(0x12F0000000000000))
                    else:
                        cute.copy(tma_atom_c, bSG_sC_up, bSG_gC_up)
            c_pipeline.producer_commit()

    def _subtile_local_tmem_tensor_pair(
        self,
        tmem_acc_tensor: cute.Tensor,
        subtile_idx,
        warp_idx,
    ) -> cute.Tensor:
        """
        Build a (gate, up) pair of TMEM tensor views for the MXFP8 fc1 epilogue.
        """
        base = tmem_acc_tensor.iterator
        warp_lane_off = warp_idx * WarpThreadCount
        if self._gate_up_interleaved:
            subtile_col_off = subtile_idx * EpilogueTileN * 2
            up_col_off = Fc1GateUpInterleave
        else:
            subtile_col_off = subtile_idx * EpilogueTileN
            up_col_off = self._cta_tile_n // 2
        total = (warp_lane_off << 16) + subtile_col_off
        subtile_gate_ptr = base + cute.assume(total, divby=16)
        subtile_up_ptr = base + cute.assume(total + up_col_off, divby=16)
        return (
            cute.make_tensor(
                subtile_gate_ptr,
                _TmemTranspose16x32Core._tmem_layout(32, EpilogueTileN),
            ),
            cute.make_tensor(
                subtile_up_ptr,
                _TmemTranspose16x32Core._tmem_layout(32, EpilogueTileN),
            )
        )

    def _subtile_forward_tmem_tensor(
        self,
        tmem_gate_tensor: cute.Tensor,
        tmem_up_tensor: cute.Tensor,
        col_offset: int,
    ) -> (cute.Tensor, cute.Tensor):
        """Move the tmem tensor to the correct position."""
        tmem_gate_ptr = tmem_gate_tensor.iterator + cute.assume(col_offset, divby=16)
        tmem_up_ptr = tmem_up_tensor.iterator + cute.assume(col_offset, divby=16)
        return (
            cute.make_tensor(
                tmem_gate_ptr,
                _TmemTranspose16x32Core._tmem_layout(32, EpilogueTileN),
            ),
            cute.make_tensor(
                tmem_up_ptr,
                _TmemTranspose16x32Core._tmem_layout(32, EpilogueTileN),
            )
        )

    # -- fc1 subtile: SM100 path --
    @cute.jit
    def _run_fc1_task_tile(
        self,
        work_tile_info,
        tmem_acc_tensor: cute.Tensor,
        acc_pipeline,
        acc_consumer_state,
        is_odd_turn,
        smem_fc1_output_buffer: cute.Tensor,
        tma_atom_fc1_output: cute.CopyAtom,
        sched_ext,
        gmem_fc1_output: cute.Tensor,
        gmem_fc1_output_sf: cute.Tensor,
        gmem_topk_scores: cute.Tensor,
        warp_idx: int,
        tidx,
        alpha,
        norm_const,
        smem_c_buffer: cute.Tensor,
        tma_atom_c: cute.CopyAtom,
        gmem_c: cute.Tensor,
        c_pipeline,
        post_act_columns=None,
    ) -> None:
        """MXFP8 fc1 task-tile: TmemTranspose16x32 TMEM loading + cross-warp E8M0 exchange."""
        real_fc1_output, _    = sched_ext.get_gmem_tensor("d",    gmem_fc1_output,    work_tile_info)
        if cutlass.const_expr(self.fc1_output_dtype.width == 8):
            real_fc1_output_sf, _ = sched_ext.get_gmem_tensor("sfd",  gmem_fc1_output_sf, work_tile_info)
        else:
            real_fc1_output_sf = None

        real_topk_scores = gmem_topk_scores
        if cutlass.const_expr(self._apply_topk_in_fc1):
            real_topk_scores, _ = sched_ext.get_gmem_tensor(
                "topk", gmem_topk_scores, work_tile_info
            )

        if cutlass.const_expr(self._generate_c):
            real_c, _ = sched_ext.get_gmem_tensor("c", gmem_c, work_tile_info)
            c_n_base = work_tile_info.tile_n_idx * cutlass.Int32(self._subtile_cnt)

        acc_pipeline.consumer_wait(acc_consumer_state)
        if warp_idx == 0:
            iket.range_push("fc1_epi_tile")

        subtile_cnt  = self._subtile_cnt
        start_subtile = subtile_cnt - 1 if is_odd_turn else 0
        tmem_gate, tmem_up = self._subtile_local_tmem_tensor_pair(
            tmem_acc_tensor, start_subtile, warp_idx,
        )
        tmem_subtile_cols = Fc1GateUpInterleave * (2 if self._gate_up_interleaved else 1)
        tmem_forward_cols = tmem_subtile_cols
        if is_odd_turn:
            tmem_forward_cols = -tmem_subtile_cols

        if cutlass.const_expr(self.fc1_output_dtype.width == 8):
            layout_sf = cute.make_layout(self._subtile_cnt)
            scale_dtype = self.sf_dtype if cutlass.const_expr(self.batch_invariant) else self.acc_dtype
            rmem_sf = cute.make_rmem_tensor(layout_sf.shape, scale_dtype)
        else:
            rmem_sf = None

        # Set up RMEM→SMEM copy atom (direct CopyUniversalOp)
        r2s_copy_atom = cute.make_copy_atom(
            cute.nvgpu.CopyUniversalOp(),
            self.fc1_output_dtype,
            num_bits_per_copy=128,
        )
        tRS_sC = None

        for i in cutlass.range(0, subtile_cnt, 1, unroll=self._subtile_cnt if self.fc1_unroll else 1):
            subtile_idx = cutlass.Int32(i)
            if is_odd_turn:
                subtile_idx = cutlass.Int32(subtile_cnt - 1 - i)

            if cutlass.const_expr(self._generate_c):
                c_buffer_idx = cutlass.Int32(i % self.fc1_c_stages)
                c_tile_row = work_tile_info.tile_m_idx
                if cutlass.const_expr(self.warp_gate_tma):
                    c_tile_row = c_tile_row * cutlass.Int32(EpiWarpCount) + warp_idx
                g_c_subtile = cute.local_tile(
                    real_c,
                    (self._epi_tile_c[0], self._epi_tile_c[1], 1),
                    (c_tile_row, c_n_base + subtile_idx, cutlass.Int32(0)),
                )
                smem_c_buf_arg = smem_c_buffer
                tma_atom_c_arg = tma_atom_c
                gmem_c_subtile_arg = g_c_subtile
            else:
                c_buffer_idx = cutlass.Int32(0)
                smem_c_buf_arg = smem_fc1_output_buffer
                tma_atom_c_arg = tma_atom_fc1_output
                gmem_c_subtile_arg = real_fc1_output

            self._run_fc1_subtile(
                subtile_idx=subtile_idx,
                tmem_gate_tensor=tmem_gate,
                tmem_up_tensor=tmem_up,
                real_fc1_output=real_fc1_output,
                real_fc1_output_sf=real_fc1_output_sf,
                real_topk_scores=real_topk_scores,
                work_tile_info=work_tile_info,
                smem_fc1_output_buffer=smem_fc1_output_buffer,
                tma_atom_fc1_output=tma_atom_fc1_output,
                r2s_copy_atom=r2s_copy_atom,
                warp_idx=warp_idx,
                tidx=tidx,
                alpha=alpha,
                norm_const=norm_const,
                rmem_sf=rmem_sf,
                acc_is_release=(i == cutlass.Int32(self._fc1_release_subtile)),
                acc_pipeline=acc_pipeline,
                acc_consumer_state=acc_consumer_state,
                smem_c_buffer=smem_c_buf_arg,
                tma_atom_c=tma_atom_c_arg,
                gmem_c_subtile_view=gmem_c_subtile_arg,
                c_buffer_idx=c_buffer_idx,
                c_pipeline=c_pipeline,
                post_act_columns=post_act_columns,
            )

            if cutlass.const_expr(self.compact_output_tma):
                if (i & cutlass.Int32(1)) == cutlass.Int32(1):
                    # One warp owns this 32 x 64 stage. Odd TMEM turns drain columns
                    # in reverse order, so address the pair via its lower column.
                    cute.arch.fence_proxy("async.shared", space="cta")
                    cute.arch.sync_warp()
                    if warp_idx * cutlass.Int32(32) < work_tile_info.valid_tokens_in_cta_tile:
                        row_tile = work_tile_info.tile_m_idx * cutlass.Int32(EpiWarpCount) + warp_idx
                        col_tile = work_tile_info.tile_n_idx * cutlass.Int32(2) + subtile_idx // cutlass.Int32(2)
                        tile = cute.local_tile(real_fc1_output, (32, 64, 1), (row_tile, col_tile, 0))
                        src, dst = cpasync.tma_partition(
                            tma_atom_fc1_output, 0, cute.make_layout(1),
                            cute.group_modes(cute.slice_(smem_fc1_output_buffer, (None, None, warp_idx)), 0, 2),
                            cute.group_modes(cute.slice_(tile, (None, None, 0)), 0, 2),
                        )
                        cute.copy(tma_atom_fc1_output, src, dst)
                    cute.arch.cp_async_bulk_commit_group()
                    cute.arch.cp_async_bulk_wait_group(0, read=True)
                    cute.arch.sync_warp()
            tmem_gate, tmem_up = self._subtile_forward_tmem_tensor(tmem_gate, tmem_up, tmem_forward_cols)

        if cutlass.const_expr(self.fc1_output_dtype.width == 8 and not self._fc1_only):
            self._stg_sf_fc1(rmem_sf, real_fc1_output_sf, work_tile_info, tidx)

        # TMA store: 4 stores (one per warp group) after all subtiles
        if cutlass.const_expr(not self._use_stg_fc1 and not self.compact_output_tma and not self._fc1_only):
            base_token_tile = (
                work_tile_info.tile_m_idx * cutlass.Int32(self._cta_tile_m // EpilogueTileN)
            )
            if cutlass.const_expr(self.warp_output_tma):
                # Each warp wrote its own 32-token row slab to stage warp_idx.
                cute.arch.fence_proxy("async.shared", space="cta")
                cute.arch.sync_warp()
                if warp_idx * cutlass.Int32(EpilogueTileN) < work_tile_info.valid_tokens_in_cta_tile:
                    tile = cute.local_tile(real_fc1_output, (EpilogueTileN, self._epi_tile[1], 1),
                                           (base_token_tile + warp_idx, work_tile_info.tile_n_idx, 0))
                    src, dst = cpasync.tma_partition(
                        tma_atom_fc1_output, 0, cute.make_layout(1),
                        cute.group_modes(cute.slice_(smem_fc1_output_buffer, (None, None, warp_idx)), 0, 2),
                        cute.group_modes(cute.slice_(tile, (None, None, 0)), 0, 2),
                    )
                    cute.copy(tma_atom_fc1_output, src, dst)
            else:
                for idx in cutlass.range_constexpr(EpiWarpCount):
                    g_fc1_output_warp_view = cute.local_tile(
                        real_fc1_output,
                        (EpilogueTileN, self._epi_tile[1], 1),
                        (base_token_tile + idx, work_tile_info.tile_n_idx, 0),
                    )
                    GluMxfp8Epilogue.tma_store_fc1_output(
                        warp_idx, smem_fc1_output_buffer, idx,
                        tma_atom_fc1_output, g_fc1_output_warp_view,
                        work_tile_info.valid_tokens_in_cta_tile,
                    )

        if warp_idx == 0:
            iket.range_pop()

    @cute.jit
    def _swiglu_act(
        self,
        t_swiglu: cute.Tensor,
        t_up: cute.Tensor,
        t_gate: cute.Tensor,
        prob: Optional[Float32] = None,
    ) -> None:
        """SwiGLU hook consumed by ``_run_fc1_subtile`` """
        if cutlass.const_expr(self.activation_variant is None):
            swiglu_act(t_swiglu, t_up, t_gate, prob)
        else:
            weight = (prob, prob) if cutlass.const_expr(prob is not None) else None
            for i in cutlass.range_constexpr(0, cute.size(t_swiglu), 2):
                t_swiglu[i], t_swiglu[i + 1] = activation_accumulator(
                    PackedF32,
                    (t_gate[i], t_gate[i + 1]),
                    (t_up[i], t_up[i + 1]),
                    variant=self.activation_variant,
                    weight=weight,
                )

    @cute.jit
    def _save_fc2_columns(self, quant, row_scale, columns, tile, subtile, warp, tid):
        """Derive the dW2 operand from the same saved MXFP8 row consumed by FC2."""
        data, sf, sizes = columns
        lane = tid % cutlass.Int32(32)
        row = tile.tile_m_idx * cutlass.Int32(self._cta_tile_m) + warp * cutlass.Int32(32) + lane
        count = sizes[tile.expert_idx]
        col = (tile.tile_n_idx * cutlass.Int32(self._subtile_cnt) + subtile) * cutlass.Int32(32)
        # BI already encoded the row scale as E8M0. Reuse its exact byte for dW2.
        raw_scale = (cutlass.Int32(row_scale.bitcast(cutlass.Uint8)) if cutlass.const_expr(self.batch_invariant)
                     else cvt_f32_to_ue8m0_raw_i32(row_scale))
        self._store_fc2_column_group(
            cute.recast_tensor(quant, cutlass.Int32), raw_scale,
            data, sf, row, count, col, lane, tile.cumulative_data_physical_row, tile.cumulative_sf_physical_row,
        )

    @cute.jit
    def _store_fc2_column_group(self, source, raw, data, sf, row, count, col, lane, data_base, sf_base):
        hidden = cutlass.const_expr(data.shape[1])
        exp = cutlass.const_expr(8 if self.fc1_output_dtype is cutlass.Float8E4M3FN else 15)
        out = cute.make_rmem_tensor((8,), cutlass.Int32)
        row_scales = raw | (raw << cutlass.Int32(8))
        lane_scale = cutlass.Int32(0)
        for word in cutlass.range_constexpr(8):
            result = cutlass.Int32(0)
            for half in cutlass.range_constexpr(2):
                bf = cvt_scaled_up_bf16x2(source[word], row_scales, half, self.fc1_output_dtype)
                if row >= count:
                    bf = cutlass.Int32(0)
                peak = max_xorsign_abs_bf16x2(bf, cutlass.Int32(0))
                if cutlass.const_expr(self.fc1_column_redux):
                    peak_lo = warp_max_u32(peak & cutlass.Int32(0x7fff))
                    peak_hi = warp_max_u32((peak >> cutlass.Int32(16)) & cutlass.Int32(0x7fff))
                else:
                    for bit in cutlass.range_constexpr(5):
                        peak = max_xorsign_abs_bf16x2(peak, cutlass.Int32(cute.arch.shuffle_sync_bfly(peak, offset=1 << bit)))
                    peak_lo = peak & cutlass.Int32(0x7fff)
                    peak_hi = (peak >> cutlass.Int32(16)) & cutlass.Int32(0x7fff)
                lo = e8m0_raw_from_bf16(peak_lo, exp)
                hi = e8m0_raw_from_bf16(peak_hi, exp)
                inv_lo = bits_f32(cutlass.max((cutlass.Int32(254) - lo) << cutlass.Int32(23), cutlass.Int32(0x400000)))
                inv_hi = bits_f32(cutlass.max((cutlass.Int32(254) - hi) << cutlass.Int32(23), cutlass.Int32(0x400000)))
                q = cvt_dn_fp8x2_portable(bf, inv_lo, inv_hi, self.fc1_output_dtype)
                result |= (q & cutlass.Int32(0xffff)) << cutlass.Int32(16 * half)
                if lane == cutlass.Int32(4 * word + 2 * half):
                    lane_scale = lo
                if lane == cutlass.Int32(4 * word + 2 * half + 1):
                    lane_scale = hi
            out[word] = result
        pad = cutlass.const_expr(self.post_act_token_padding)
        if row < ((count + cutlass.Int32(pad - 1)) // cutlass.Int32(pad)) * cutlass.Int32(pad):
            ptr = data.iterator + Int64(data_base + row) * Int64(hidden) + Int64(col)
            aligned = cute.make_ptr(cutlass.Int32, ptr.toint(), cute.AddressSpace.gmem, assumed_align=16)
            atom = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), cutlass.Int32, num_bits_per_copy=128)
            cute.copy(atom, out, cute.make_tensor(aligned, cute.make_layout((8,))))
        atoms = (count + cutlass.Int32(127)) // cutlass.Int32(128)
        if row // cutlass.Int32(128) < atoms:
            feature = col + lane
            atom = (Int64(sf_base // cutlass.Int32(128)) * Int64(hidden // 128)
                    + Int64(feature // cutlass.Int32(128)) * Int64(atoms) + Int64(row // cutlass.Int32(128)))
            offset = (feature % cutlass.Int32(32)) * cutlass.Int32(16) + (
                (feature % cutlass.Int32(128)) // cutlass.Int32(32)) * cutlass.Int32(4) + (row % cutlass.Int32(128)) // cutlass.Int32(32)
            sf[atom * Int64(512) + Int64(offset)] = cutlass.Uint8(lane_scale)

    @cute.jit
    def _run_fc1_subtile(
        self,
        subtile_idx,
        tmem_gate_tensor: cute.Tensor,
        tmem_up_tensor: cute.Tensor,
        real_fc1_output: cute.Tensor,
        real_fc1_output_sf: cute.Tensor,
        real_topk_scores: cute.Tensor,
        work_tile_info,
        smem_fc1_output_buffer: cute.Tensor,
        tma_atom_fc1_output: cute.CopyAtom,
        r2s_copy_atom: cute.CopyAtom,
        warp_idx: int,
        tidx,
        alpha,
        norm_const,
        rmem_sf: cute.Tensor,
        acc_is_release: bool,
        acc_pipeline,
        acc_consumer_state,
        smem_c_buffer: cute.Tensor,
        tma_atom_c: cute.CopyAtom,
        gmem_c_subtile_view: cute.Tensor,
        c_buffer_idx,
        c_pipeline,
        post_act_columns=None,
    ) -> None:
        """MXFP8 fc1 subtile: GLU + E8M0 SF + fp8 R2S."""
        if warp_idx == 0:
            iket.range_push("fc1_epilogue_subtile")

        r_layout = cute.make_layout((((Fc1GateUpInterleave,), 1),), stride=(((1,), 0),))
        r_gate = cute.make_rmem_tensor(r_layout.shape, self.acc_dtype)
        r_up = cute.make_rmem_tensor(r_layout.shape, self.acc_dtype)

        atom_t2r = cute.make_copy_atom(
            tcgen05.Ld32x32bOp(tcgen05.Repetition.x32), self.acc_dtype,
        )
        cute.copy(atom_t2r, tmem_gate_tensor, r_gate)
        cute.copy(atom_t2r, tmem_up_tensor, r_up)

        # Reading the overlap subtile first makes it safe for the producer to
        # start the next logical accumulator while this epilogue finishes.
        self._acc_pipeline_consumer_release(
            acc_pipeline, acc_consumer_state, acc_is_release
        )

        # ── generate_c: store raw gate+up to GMEM C tensor via SMEM staging ──
        if cutlass.const_expr(self._generate_c):
            if cutlass.const_expr(self._use_stg_fc1_c):
                self._store_fc1_c_direct(
                    r_gate, r_up, gmem_c_subtile_view, work_tile_info, warp_idx, tidx,
                )
            else:
                self._store_fc1_c_subtile(
                    r_gate=r_gate,
                    r_up=r_up,
                    smem_c_buffer=smem_c_buffer,
                    tma_atom_c=tma_atom_c,
                    gmem_c_subtile_view=gmem_c_subtile_view,
                    c_buffer_idx=c_buffer_idx,
                    work_tile_info=work_tile_info,
                    warp_idx=warp_idx,
                    tidx=tidx,
                    c_pipeline=c_pipeline,
                )

        if cutlass.const_expr(self._fc1_only):
            # The preactivation is complete. Replay has no SwiGLU or FC2 reader.
            if warp_idx == 0:
                iket.range_pop()
            return

        # Match the BF16 preactivations saved for backward, without a GMEM round trip.
        if cutlass.const_expr(self._bf16_swiglu_io):
            r_gate.store(r_gate.load().to(cutlass.BFloat16).to(self.acc_dtype))
            r_up.store(r_up.load().to(cutlass.BFloat16).to(self.acc_dtype))
        if cutlass.const_expr(self.glu_clamp is not None and self.activation_variant is None):
            for i in cutlass.range_constexpr(cute.size(r_up)):
                r_gate[i] = cute.arch.fmin(r_gate[i], self.glu_clamp)
                r_up[i] = cute.arch.fmin(r_up[i], self.glu_clamp)
                r_up[i] = cute.arch.fmax(r_up[i], -self.glu_clamp)

        topk = None
        if cutlass.const_expr(self._apply_topk_in_fc1):
            thread_in_warp = tidx % cutlass.Int32(WarpThreadCount)
            row = cutlass.Int32(warp_idx * WarpThreadCount) + thread_in_warp
            topk = Float32(0.0)
            if row < work_tile_info.valid_tokens_in_cta_tile:
                token_in_tile = work_tile_info.tile_m_idx * cutlass.Int32(self._cta_tile_m) + row
                topk = Float32(real_topk_scores[token_in_tile])

        swiglu = cute.make_rmem_tensor(r_layout.shape, self.acc_dtype)
        if cutlass.const_expr(self._act_func == "swiglu"):
            self._swiglu_act(swiglu, r_up, r_gate, topk)

        # Apply the requested rounding before selecting MXFP8 block scales.
        if cutlass.const_expr(self._bf16_swiglu_io):
            swiglu.store(swiglu.load().to(cutlass.BFloat16).to(self.acc_dtype))
        c = cute.make_rmem_tensor(r_layout.shape, self.fc1_output_dtype)
        if cutlass.const_expr(self.fc1_output_dtype.width == 8):
            # Quantized hand-off: fp8 data + E8M0 block scale.
            if cutlass.const_expr(self.batch_invariant):
                qpvscale = quantize_fc1(swiglu, c, legacy=self._legacy_quant)
            else:
                qpvscale = quant_sfd_row(swiglu, c, norm_const, self._sf_vec_size, self.sf_dtype, self.fc1_output_dtype)
            if cutlass.const_expr(post_act_columns is not None):
                self._save_fc2_columns(c, qpvscale, post_act_columns, work_tile_info, subtile_idx, warp_idx, tidx)
            for sf_slot in cutlass.range_constexpr(self._subtile_cnt):
                if subtile_idx == sf_slot:
                    rmem_sf[sf_slot] = qpvscale
        else:
            # Plain-data hand-off: direct cast to the fc1 output dtype (the
            # fc1_output workspace is reloaded as fc2's A operand).
            c.store(swiglu.load().to(self.fc1_output_dtype))

        thread_in_warp = tidx % WarpThreadCount
        if cutlass.const_expr(self._use_stg_fc1):
            # Direct STG.256 to GMEM — no SMEM staging or TMA store needed.
            token_in_tile = cutlass.Int32(warp_idx * EpilogueTileN) + thread_in_warp
            if token_in_tile < work_tile_info.valid_tokens_in_cta_tile:
                tile_m = work_tile_info.tile_m_idx
                if cutlass.const_expr(self._ring_enabled):
                    tile_m = tile_m % cutlass.Int32(self._atom_thr_size)
                abs_token = (
                    tile_m * cutlass.Int32(self._cta_tile_m)
                    + cutlass.Int32(warp_idx * EpilogueTileN) + thread_in_warp
                )
                # absolute column start (element index in the intermediate axis)
                col_elem = (
                    (work_tile_info.tile_n_idx * cutlass.Int32(self._subtile_cnt) + subtile_idx)
                    * cutlass.Int32(Fc1GateUpInterleave)
                )
                g_base = cute.local_tile(
                    real_fc1_output,
                    (1, 1, 1),
                    (abs_token, col_elem, cutlass.Int32(0)),
                )
                stg_atom = cute.make_copy_atom(
                    cute.nvgpu.CopyUniversalOp(), self.fc1_output_dtype, num_bits_per_copy=256,
                )
                # col_elem is always a multiple of Fc1GateUpInterleave=32 (FP8 elements)
                aligned_iter = cute.make_ptr(
                    self.fc1_output_dtype,
                    g_base.iterator.toint(),
                    cute.AddressSpace.gmem,
                    assumed_align=32,
                )
                g_vec = cute.make_tensor(aligned_iter, cute.make_layout(Fc1GateUpInterleave))
                cute.copy(stg_atom, cute.coalesce(c), g_vec)
        else:
            sC_stage = cute.slice_(smem_fc1_output_buffer, (None, None, warp_idx))
            column_slot = subtile_idx
            if cutlass.const_expr(self.compact_output_tma):
                column_slot = subtile_idx & cutlass.Int32(1)
            sC_thread_row = cute.local_tile(
                sC_stage, (1, Fc1GateUpInterleave), (thread_in_warp, column_slot)
            )
            cute.copy(r2s_copy_atom, cute.coalesce(c), cute.coalesce(sC_thread_row))


        if cutlass.const_expr(self._generate_c and not self._use_stg_fc1_c):
            if cutlass.const_expr(self.warp_gate_tma) or warp_idx == 0:
                c_pipeline.producer_acquire()
            c_store_bar = pipeline.NamedBarrier(
                barrier_id=self._CStoreBarId,
                num_threads=EpiWarpCount * WarpThreadCount,
            )
            if cutlass.const_expr(self.warp_gate_tma):
                cute.arch.sync_warp()
            else:
                c_store_bar.arrive_and_wait()

        if warp_idx == 0:
            iket.range_pop()

    @cute.jit
    def _subtile_fc2_tmem_tensor(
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
        """Advance the fc2 TMEM tensor by col_offset cols (mirrors _subtile_forward_tmem_tensor)."""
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
    def _run_fc2_subtile(
        self,
        subtile_idx,
        walk_idx,
        tmem_subtile_tensor: cute.Tensor,
        peer_row_address,
        real_fc2_output: cute.Tensor,
        work_tile_info,
        valid_hidden,
        warp_idx: int,
        tidx,
        acc_pipeline,
        acc_consumer_state,
        acc_is_release: bool,
        peer_dest_row_addr=Int64(0),
        peer_lo=cutlass.Int32(0),
        peer_hi=cutlass.Int32(0),
        token_comm_args=None,
        rmem_sf_fc2=None,
        smem_fc2_tma_buffer=None,
        tma_atom_fc2_output=None,
        gmem_fc2_tma_output=None,
        smem_fc2_reduce_buffer=None,
    ) -> None:
        """fc2 subtile: LDTM + encode + STG."""
        if warp_idx == 0:
            iket.range_push("fc2_epi_subtile")

        fc2_subtile_cnt = self._cta_tile_n // EpilogueTileN  # = 8
        hidden_group = (
            work_tile_info.tile_n_idx * cutlass.Int32(fc2_subtile_cnt) + subtile_idx
        )
        hidden_col_start = (
            work_tile_info.tile_n_idx * cutlass.Int32(self._cta_tile_n)
            + subtile_idx * cutlass.Int32(EpilogueTileN)
        )
        r_acc_layout = cute.make_layout((((EpilogueTileN,), 1),), stride=(((1,), 0),))
        atom_t2r = cute.make_copy_atom(
            tcgen05.Ld32x32bOp(tcgen05.Repetition.x32), self.acc_dtype,
        )
        r_acc = cute.make_rmem_tensor(r_acc_layout.shape, self.acc_dtype)
        cute.copy(atom_t2r, tmem_subtile_tensor, r_acc)

        # The alternating SM100 walk reads the 32 overlapping TMEM columns
        # first. Once they are in r_acc, the next MMA may reuse those columns:
        # quantization/SF generation, bulk stores, and the coalesced reduction
        # below use only registers or SMEM. Fence the TMEM load before release,
        # without making the producer wait for those stores or their barriers.
        self._acc_pipeline_consumer_release(
            acc_pipeline, acc_consumer_state, acc_is_release
        )

        thread_in_warp = tidx % WarpThreadCount
        token_row_in_cta = cutlass.Int32(warp_idx * WarpThreadCount) + thread_in_warp
        valid_tokens = work_tile_info.valid_tokens_in_cta_tile
        if cutlass.const_expr(self.fc2_wait_at_reuse):
            group_size = cutlass.const_expr(self._fc2_tma_stages)
            if (walk_idx >= cutlass.Int32(group_size * self._fc2_bulk_ring)
                    and walk_idx % cutlass.Int32(group_size) == cutlass.Int32(0)):
                cute.arch.cp_async_bulk_wait_group(self._fc2_bulk_ring - 1, read=True)
        if token_row_in_cta < valid_tokens and hidden_col_start < valid_hidden:
            if cutlass.const_expr(self._bi_wire is not None):
                pool_row = (
                    work_tile_info.cumulative_data_physical_row
                    + work_tile_info.tile_m_idx * cutlass.Int32(self._cta_tile_m)
                    + token_row_in_cta
                )
                store_quantized_combine(r_acc, token_comm_args, pool_row, hidden_col_start, wire=self._bi_wire)
            elif cutlass.const_expr(
                token_comm_args is not None
                and not self._token_back_by_dispatch
                and self._combine_mxfp8
            ):
                # MegaMoE Form A, quantized combine:
                # 1. Quantize fp32 → fp8 + compute E8M0 block scale.
                # 2. STG fp8 data to peer's combine_output.
                # 3. Write E8M0 scale to local fc2_output_sf for token-back push.
                fp8_dtype = self._combine_format.act_dtype
                r_fp8 = cute.make_rmem_tensor(r_acc_layout.shape, fp8_dtype)
                qpvscale = quant_sfd_row(
                    r_acc, r_fp8, 1.0, EpilogueTileN,
                    cutlass.Float8E8M0FNU, fp8_dtype,
                )
                r_fp8_flat = cute.make_tensor(
                    r_fp8.iterator, cute.make_layout(EpilogueTileN)
                )
                if cutlass.const_expr(self._fc2_peer_coalesce):
                    # Stage 32 FP8 bytes into the (128, 64) byte SMEM tile; flush 64B every 2 subtiles.
                    s_fp8_u8 = cute.recast_tensor(smem_fc2_reduce_buffer, fp8_dtype)
                    half_slot = subtile_idx & cutlass.Int32(1)
                    smem_half = cute.local_tile(
                        cute.slice_(s_fp8_u8, (token_row_in_cta, None)),
                        (EpilogueTileN,),
                        (half_slot,),
                    )
                    sts_fp8_atom = cute.make_copy_atom(
                        cute.nvgpu.CopyUniversalOp(), fp8_dtype, num_bits_per_copy=256,
                    )
                    cute.copy(sts_fp8_atom, r_fp8_flat, smem_half)
                elif cutlass.const_expr(self._fc2_use_ublk):
                    dest_fp8_ptr = cute.make_ptr(
                        fp8_dtype,
                        peer_dest_row_addr + Int64(hidden_col_start),
                        cute.AddressSpace.gmem,
                        assumed_align=32,
                    )
                    # UBLK: stage this token's 32 fp8 elems into SMEM
                    stage_idx = subtile_idx % cutlass.Int32(self._fc2_tma_stages)
                    smem_row = cute.slice_(
                        smem_fc2_tma_buffer, (token_row_in_cta, None, stage_idx)
                    )
                    sts_fp8_atom = cute.make_copy_atom(
                        cute.nvgpu.CopyUniversalOp(), fp8_dtype, num_bits_per_copy=256,
                    )
                    cute.copy(sts_fp8_atom, r_fp8_flat, smem_row)
                    cute.arch.fence_proxy("async.shared", space="cta")
                    cp_async_bulk_s2g(
                        dest_fp8_ptr,
                        smem_row.iterator,
                        cutlass.Int32(EpilogueTileN * fp8_dtype.width // 8),
                    )
                    cute.arch.cp_async_bulk_commit_group()
                    cute.arch.cp_async_bulk_wait_group(
                        self._fc2_tma_stages - 1, read=True
                    )
                else:
                    dest_fp8_ptr = cute.make_ptr(
                        fp8_dtype,
                        peer_dest_row_addr + Int64(hidden_col_start),
                        cute.AddressSpace.gmem,
                        assumed_align=32,
                    )
                    # STG 32 fp8 elements = 256 bits in one shot.
                    stg_fp8_atom = cute.make_copy_atom(
                        cute.nvgpu.CopyUniversalOp(), fp8_dtype,
                        num_bits_per_copy=256,
                    )
                    cute.copy(
                        stg_fp8_atom, r_fp8_flat,
                        cute.make_tensor(dest_fp8_ptr, cute.make_layout(EpilogueTileN)),
                    )
                # Buffer the E8M0 scale; the whole task tile's 8 scales are
                # flushed together by _stg_sf_fc2 (single stg.64 when aligned).
                self._write_sf_fc2_buffer(rmem_sf_fc2, subtile_idx, qpvscale)
            elif cutlass.const_expr(
                self._token_back_by_dispatch and self._combine_mxfp8
            ):
                # MegaMoE token-back-by-dispatch + quantized combine:
                # Epilogue writes fp8 data to local pool; dispatch warps push
                # both data (fc2_output_workspace) and SF (fc2_output_sf) to peers.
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
                r_fp8_flat = cute.make_tensor(r_fp8.iterator, cute.make_layout(EpilogueTileN))
                if cutlass.const_expr(self._fc2_use_tma):
                    stage_idx = subtile_idx % cutlass.Int32(self._fc2_tma_stages)
                    smem_row = cute.slice_(
                        smem_fc2_tma_buffer, (token_row_in_cta, None, stage_idx)
                    )
                    sts_fp8_atom = cute.make_copy_atom(
                        cute.nvgpu.CopyUniversalOp(), fp8_dtype, num_bits_per_copy=256,
                    )
                    cute.copy(sts_fp8_atom, r_fp8_flat, smem_row)
                else:
                    # Write 32 fp8 elements to local fc2_output_workspace pool.
                    fp8_byte_addr = (
                        token_comm_args.fc2_output_workspace.iterator.toint()
                        + Int64(pool_token_global) * Int64(self._hidden_fc2)
                        + Int64(hidden_col_start)
                    )
                    stg_fp8_atom = cute.make_copy_atom(
                        cute.nvgpu.CopyUniversalOp(), fp8_dtype,
                        num_bits_per_copy=256,
                    )
                    aligned_fp8_iter = cute.make_ptr(
                        fp8_dtype,
                        fp8_byte_addr,
                        cute.AddressSpace.gmem,
                        assumed_align=32,
                    )
                    cute.copy(
                        stg_fp8_atom, r_fp8_flat,
                        cute.make_tensor(aligned_fp8_iter, cute.make_layout(EpilogueTileN)),
                    )
                # Buffer the E8M0 scale; flushed together by _stg_sf_fc2 after
                # the subtile loop (single stg.64 when hidden-aligned).
                self._write_sf_fc2_buffer(rmem_sf_fc2, subtile_idx, qpvscale)
            elif cutlass.const_expr(
                token_comm_args is None and self._combine_mxfp8
            ):
                # Lean path (no token-comm), quantized fc2 output
                fp8_dtype = self._combine_format.act_dtype
                r_fp8 = cute.make_rmem_tensor(r_acc_layout.shape, fp8_dtype)
                qpvscale = quant_sfd_row(
                    r_acc, r_fp8, 1.0, EpilogueTileN,
                    cutlass.Float8E8M0FNU, fp8_dtype,
                )
                g_fc2_output_tile = cute.local_tile(
                    real_fc2_output,
                    (self._cta_tile_m, EpilogueTileN, 1),
                    (work_tile_info.tile_m_idx, hidden_group, 0),
                )
                g_fc2_slice = cute.slice_(g_fc2_output_tile, (None, None, 0))
                g_thread_row = cute.local_tile(
                    g_fc2_slice, (1, EpilogueTileN), (token_row_in_cta, 0),
                )
                g_flat = cute.coalesce(g_thread_row)
                aligned_iter = cute.make_ptr(
                    fp8_dtype,
                    g_flat.iterator.toint(),
                    cute.AddressSpace.gmem,
                    assumed_align=32,
                )
                stg_fp8_atom = cute.make_copy_atom(
                    cute.nvgpu.CopyUniversalOp(), fp8_dtype,
                    num_bits_per_copy=256,
                )
                r_fp8_flat = cute.make_tensor(
                    r_fp8.iterator, cute.make_layout(EpilogueTileN)
                )
                cute.copy(
                    stg_fp8_atom, r_fp8_flat,
                    cute.make_tensor(aligned_iter, cute.make_layout(EpilogueTileN)),
                )
                # Buffer the E8M0 scale; flushed together by _stg_sf_fc2 after
                # the subtile loop (single stg.64 when hidden-aligned).
                self._write_sf_fc2_buffer(rmem_sf_fc2, subtile_idx, qpvscale)
            elif cutlass.const_expr(self._bf16_bulk_combine and token_comm_args is not None):
                group = cutlass.const_expr(self._fc2_tma_stages)
                slot = subtile_idx % cutlass.Int32(group)
                ring_start = (walk_idx // cutlass.Int32(group) % cutlass.Int32(self._fc2_bulk_ring)) * cutlass.Int32(group)
                r_bf16 = cute.make_rmem_tensor(r_acc_layout.shape, cutlass.BFloat16)
                r_bf16.store(r_acc.load().to(cutlass.BFloat16))
                row = cute.slice_(smem_fc2_tma_buffer, (token_row_in_cta, None, ring_start + slot))
                cute.autovec_copy(cute.make_tensor(r_bf16.iterator, cute.make_layout(EpilogueTileN)), row)
                if (walk_idx + cutlass.Int32(1)) % cutlass.Int32(group) == cutlass.Int32(0):
                    # The odd turn visits N in reverse. The physical slot and
                    # peer base always refer to ascending columns.
                    first_col = hidden_col_start - slot * cutlass.Int32(EpilogueTileN)
                    if cutlass.const_expr(self.fc2_prefetch_peer):
                        peer = cute.make_ptr(cutlass.BFloat16, peer_row_address + Int64(first_col) * Int64(2),
                                             cute.AddressSpace.gmem, assumed_align=16)
                    else:
                        pool_row = (work_tile_info.cumulative_data_physical_row
                                    + work_tile_info.tile_m_idx * cutlass.Int32(self._cta_tile_m) + token_row_in_cta)
                        dest = Fc2OutputDest(tensor=token_comm_args.combine_output,
                                             metadata=cute.recast_tensor(token_comm_args.token_src_metadata, cutlass.Uint32),
                                             peer_rank_ptr_mapper=token_comm_args.peer_rank_ptr_mapper)
                        peer = dest.resolve_token_row(pool_row).iterator + first_col
                    first = cute.slice_(smem_fc2_tma_buffer, (token_row_in_cta, None, ring_start))
                    cute.arch.fence_proxy("async.shared", space="cta")
                    cp_async_bulk_s2g(peer, first.iterator, cutlass.Int32(group * EpilogueTileN * 2))
                    cute.arch.cp_async_bulk_commit_group()
                    # The next write can reuse only a group whose SMEM reads are complete.
                    # The task-level drain precedes the shared FC1/FC2 slab handoff.
                    if cutlass.const_expr(not self.fc2_wait_at_reuse):
                        cute.arch.cp_async_bulk_wait_group(self._fc2_bulk_ring - 1, read=True)
            else:
                # BF16 path (default): fp32->bf16, two 256-bit STGs.
                r_bf16 = cute.make_rmem_tensor(r_acc_layout.shape, cutlass.BFloat16)
                r_bf16.store(r_acc.load().to(cutlass.BFloat16))
                stg_atom = cute.make_copy_atom(
                    cute.nvgpu.CopyUniversalOp(), cutlass.BFloat16, num_bits_per_copy=256,
                )
                if cutlass.const_expr(self._fc2_reduce_coalesce or (self._fc2_peer_coalesce and token_comm_args is not None)):
                    # Stage the full bf16 token row (64 B) token-major into SMEM.
                    cute.autovec_copy(
                        cute.make_tensor(r_bf16.iterator, cute.make_layout(EpilogueTileN)),
                        cute.slice_(smem_fc2_reduce_buffer, (token_row_in_cta, None)),
                    )
                if cutlass.const_expr(not (self._fc2_reduce_coalesce or (self._fc2_peer_coalesce and token_comm_args is not None))):
                    for stg_half in cutlass.range_constexpr(EpilogueTileN // 16):
                        reg_view = cute.make_tensor(
                            r_bf16.iterator + stg_half * 16,
                            cute.make_layout(16),
                        )
                        if cutlass.const_expr(
                            token_comm_args is not None and not self._token_back_by_dispatch
                        ):
                            hidden_off = hidden_col_start + cutlass.Int32(stg_half * 16)
                            dest_ptr = cute.make_ptr(
                                cutlass.BFloat16,
                                peer_dest_row_addr + hidden_off * cutlass.Int64(2),
                                cute.AddressSpace.gmem,
                                assumed_align=32,
                            )
                            cute.copy(
                                stg_atom, reg_view,
                                cute.make_tensor(dest_ptr, cute.make_layout(16)),
                            )
                        else:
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
                            cute.copy(stg_atom, reg_view, cute.make_tensor(aligned_iter, g_flat.layout))

        # Warp-coalesced 64B NVLink peer-write flush (all 32 warp lanes participate).
        if cutlass.const_expr(self._fc2_peer_coalesce and token_comm_args is not None):
            if cutlass.const_expr(self._combine_mxfp8):
                if (walk_idx & cutlass.Int32(1)) == cutlass.Int32(1):
                    cute.arch.sync_warp()
                    pair_col_start = (
                        work_tile_info.tile_n_idx * cutlass.Int32(self._cta_tile_n)
                        + (subtile_idx >> cutlass.Int32(1)) * cutlass.Int32(64)
                    )
                    if pair_col_start < valid_hidden:
                        self._flush_peer_coalesced_64b(
                            smem_fc2_reduce_buffer, peer_lo, peer_hi,
                            Int64(pair_col_start), warp_idx, thread_in_warp,
                        )
                    cute.arch.sync_warp()
            else:
                cute.arch.sync_warp()
                if hidden_col_start < valid_hidden:
                    self._flush_peer_coalesced_64b(
                        smem_fc2_reduce_buffer, peer_lo, peer_hi,
                        Int64(hidden_col_start) * Int64(2), warp_idx, thread_in_warp,
                    )
                cute.arch.sync_warp()

        if cutlass.const_expr(self._fc2_use_tma):
            self._issue_fc2_tma_store(
                subtile_idx=subtile_idx,
                smem_fc2_tma_buffer=smem_fc2_tma_buffer,
                tma_atom_fc2_output=tma_atom_fc2_output,
                gmem_fc2_tma_output=gmem_fc2_tma_output,
                work_tile_info=work_tile_info,
                warp_idx=warp_idx,
            )

        # In-kernel reduce: the token-major SMEM tile is now populated; all 128 epi
        # threads re-partition hidden-major and issue coalesced peer red.add.
        if cutlass.const_expr(self._fc2_reduce_coalesce):
            self._issue_fc2_reduce_coalesced(
                subtile_idx=subtile_idx,
                smem_fc2_reduce_buffer=smem_fc2_reduce_buffer,
                token_comm_args=token_comm_args,
                work_tile_info=work_tile_info,
                valid_hidden=valid_hidden,
                warp_idx=warp_idx,
                tidx=tidx,
            )

        if warp_idx == 0:
            iket.range_pop()


    @cute.jit
    def _issue_fc2_tma_store(
        self,
        subtile_idx,
        smem_fc2_tma_buffer: cute.Tensor,
        tma_atom_fc2_output: cute.CopyAtom,
        gmem_fc2_tma_output: cute.Tensor,
        work_tile_info,
        warp_idx: int,
    ) -> None:
        """Issue the FC2 bulk-tensor store for one subtile's staged SMEM tile."""
        stage_idx = subtile_idx % cutlass.Int32(self._fc2_tma_stages)
        smem_stage = cute.slice_(smem_fc2_tma_buffer, (None, None, stage_idx))
        token_base = (
            work_tile_info.cumulative_data_physical_row
            + work_tile_info.tile_m_idx * cutlass.Int32(self._cta_tile_m)
        )
        hidden_col = (
            work_tile_info.tile_n_idx * cutlass.Int32(self._cta_tile_n)
            + subtile_idx * cutlass.Int32(EpilogueTileN)
        )
        token_tile_idx = token_base // cutlass.Int32(self._cta_tile_m)
        hidden_tile_idx = hidden_col // cutlass.Int32(EpilogueTileN)
        tiled_output = cute.flat_divide(
            gmem_fc2_tma_output, (self._cta_tile_m, EpilogueTileN)
        )
        gmem_subtile = tiled_output[None, None, token_tile_idx, hidden_tile_idx]
        bSG_s, bSG_g = cpasync.tma_partition(
            tma_atom_fc2_output,
            0,
            cute.make_layout(1),
            cute.group_modes(smem_stage, 0, 2),
            cute.group_modes(gmem_subtile, 0, 2),
        )
        cute.arch.fence_proxy("async.shared", space="cta")
        bar = pipeline.NamedBarrier(
            barrier_id=self._epilog_sync_bar_id,
            num_threads=EpiWarpCount * WarpThreadCount,
        )
        bar.arrive_and_wait()
        if warp_idx == 0:
            # A fully padded second CTA can alias the next expert's pool rows.
            if work_tile_info.valid_tokens_in_cta_tile > cutlass.Int32(0):
                cute.copy(tma_atom_fc2_output, bSG_s, bSG_g)
            cute.arch.cp_async_bulk_commit_group()
            cute.arch.cp_async_bulk_wait_group(self._fc2_tma_stages - 1, read=True)
        bar.arrive_and_wait()

    @cute.jit
    def _issue_fc2_reduce_coalesced(
        self,
        subtile_idx,
        smem_fc2_reduce_buffer: cute.Tensor,
        token_comm_args,
        work_tile_info,
        valid_hidden,
        warp_idx: int,
        tidx,
    ) -> None:
        """Coalesced peer red.add of one subtile's staged reduce tile."""
        redg_width: cutlass.Constexpr[int] = 4  # bf16 per red.v2.bf16x2
        lanes_per_token: cutlass.Constexpr[int] = EpilogueTileN // redg_width  # 8
        tokens_per_warp: cutlass.Constexpr[int] = WarpThreadCount // lanes_per_token  # 4
        tokens_per_pass: cutlass.Constexpr[int] = tokens_per_warp * EpiWarpCount  # 16
        passes: cutlass.Constexpr[int] = self._cta_tile_m // tokens_per_pass  # 8

        # Rendezvous: make every thread's staged SMEM row visible before the reads.
        bar = pipeline.NamedBarrier(
            barrier_id=self._epilog_sync_bar_id,
            num_threads=EpiWarpCount * WarpThreadCount,
        )
        bar.arrive_and_wait()

        thread_in_warp = tidx % WarpThreadCount
        token_in_warp = thread_in_warp // cutlass.Int32(lanes_per_token)  # 0..tokens_per_warp-1
        chunk = thread_in_warp % cutlass.Int32(lanes_per_token)           # 0..lanes_per_token-1
        hidden_off = (
            work_tile_info.tile_n_idx * cutlass.Int32(self._cta_tile_n)
            + subtile_idx * cutlass.Int32(EpilogueTileN)
            + chunk * cutlass.Int32(redg_width)
        )
        valid_tokens = work_tile_info.valid_tokens_in_cta_tile
        metadata_u32 = cute.recast_tensor(token_comm_args.token_src_metadata, cutlass.Uint32)
        fc2_output_dest = Fc2OutputDest(
            tensor=token_comm_args.combine_output,
            metadata=metadata_u32,
            peer_rank_ptr_mapper=token_comm_args.peer_rank_ptr_mapper,
            reduce_topk_in_kernel=True,
        )
        for p in cutlass.range_constexpr(passes):
            token_in_cta = (
                cutlass.Int32(p * tokens_per_pass)
                + cutlass.Int32(warp_idx) * cutlass.Int32(tokens_per_warp)
                + token_in_warp
            )
            if token_in_cta < valid_tokens and hidden_off < valid_hidden:
                pool_token_global = (
                    work_tile_info.cumulative_data_physical_row
                    + work_tile_info.tile_m_idx * cutlass.Int32(self._cta_tile_m)
                    + token_in_cta
                )
                dest_row = fc2_output_dest.resolve_token_row(pool_token_global)
                # LDS this lane's 4 staged bf16 (contiguous hidden chunk).
                smem_chunk_ptr = cute.slice_(
                    smem_fc2_reduce_buffer, (token_in_cta, None)
                ).iterator + chunk * cutlass.Int32(redg_width)
                r4 = cute.make_rmem_tensor((redg_width,), cutlass.BFloat16)
                cute.autovec_copy(
                    cute.make_tensor(smem_chunk_ptr, cute.make_layout(redg_width)), r4
                )
                r4_u32 = cute.recast_tensor(r4, cutlass.Uint32)  # 2 u32 = 4 bf16
                dest_ptr = cute.make_ptr(
                    cutlass.BFloat16,
                    dest_row.iterator.toint() + Int64(hidden_off) * Int64(2),
                    cute.AddressSpace.gmem,
                    assumed_align=8,
                )
                _red_add_relaxed_sys_v2_bf16x2(
                    dest_ptr,
                    cutlass.Uint32(r4_u32[0]),
                    cutlass.Uint32(r4_u32[1]),
                )
        bar.arrive_and_wait()

    @cute.jit
    def _write_sf_fc2_buffer(self, rmem_sf_fc2, subtile_idx, qpvscale) -> None:
        """Scatter one subtile's E8M0 scale into the per-tile SF buffer."""
        for j in cutlass.range_constexpr(self._cta_tile_n // EpilogueTileN):
            if subtile_idx == cutlass.Int32(j):
                rmem_sf_fc2[j] = qpvscale

    @cute.jit
    def _stg_sf_fc2(
        self,
        rmem_sf_fc2: cute.Tensor,
        sf_base_addr,
        sf_row_stride,
        work_tile_info,
        valid_hidden,
        warp_idx: int,
        tidx,
    ) -> None:
        """Flush a task tile's fc2 E8M0 scales to the local ``fc2_output_sf``."""
        fc2_subtile_cnt = self._cta_tile_n // EpilogueTileN
        thread_in_warp = tidx % WarpThreadCount
        token_row_in_cta = cutlass.Int32(warp_idx * WarpThreadCount) + thread_in_warp
        if token_row_in_cta < work_tile_info.valid_tokens_in_cta_tile:
            pool_token_global = (
                work_tile_info.cumulative_data_physical_row
                + work_tile_info.tile_m_idx * cutlass.Int32(self._cta_tile_m)
                + token_row_in_cta
            )
            hidden_group_base = (
                work_tile_info.tile_n_idx * cutlass.Int32(fc2_subtile_cnt)
            )
            sf_byte_addr = (
                sf_base_addr
                + Int64(pool_token_global) * Int64(sf_row_stride)
                + Int64(hidden_group_base)
            )
            if cutlass.const_expr(self._fc2_sf_batch8):
                stg_e8m0x8_from_f32(
                    sf_byte_addr,
                    rmem_sf_fc2[0], rmem_sf_fc2[1], rmem_sf_fc2[2], rmem_sf_fc2[3],
                    rmem_sf_fc2[4], rmem_sf_fc2[5], rmem_sf_fc2[6], rmem_sf_fc2[7],
                )
            else:
                for j in cutlass.range_constexpr(fc2_subtile_cnt):
                    block_hidden_start = (
                        work_tile_info.tile_n_idx * cutlass.Int32(self._cta_tile_n)
                        + cutlass.Int32(j * EpilogueTileN)
                    )
                    if block_hidden_start < valid_hidden:
                        stg_e8m0_from_f32(sf_byte_addr + Int64(j), rmem_sf_fc2[j])

    @cute.jit
    def _run_fc2_task_tile(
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
        gmem_fc2_output_sf=None,
        smem_fc2_tma_buffer=None,
        tma_atom_fc2_output=None,
        gmem_fc2_tma_output=None,
        smem_fc2_reduce_buffer=None,
    ) -> None:
        """FC2 task tile with the SM100 alternating overlap-first TMEM walk."""
        peer_row_address = Int64(0)
        if cutlass.const_expr(self.fc2_prefetch_peer):
            row = cutlass.Int32(warp_idx * WarpThreadCount) + tidx % cutlass.Int32(WarpThreadCount)
            if row < work_tile_info.valid_tokens_in_cta_tile:
                pool_row = work_tile_info.cumulative_data_physical_row + work_tile_info.tile_m_idx * cutlass.Int32(self._cta_tile_m) + row
                dest = Fc2OutputDest(tensor=token_comm_args.combine_output,
                                     metadata=cute.recast_tensor(token_comm_args.token_src_metadata, cutlass.Uint32),
                                     peer_rank_ptr_mapper=token_comm_args.peer_rank_ptr_mapper)
                peer_row_address = Int64(dest.resolve_token_row(pool_row).iterator.toint())
        real_fc2_output, _ = sched_ext.get_gmem_tensor(
            "fc2_output", gmem_fc2_output, work_tile_info,
        )
        peer_dest_row_addr = Int64(0)
        peer_lo = cutlass.Int32(0)
        peer_hi = cutlass.Int32(0)
        if cutlass.const_expr(
            token_comm_args is not None
            and not self._token_back_by_dispatch
            and not self._fc2_reduce_coalesce
        ):
            thread_in_warp = tidx % WarpThreadCount
            token_row_in_cta = cutlass.Int32(warp_idx * WarpThreadCount) + thread_in_warp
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
                    reduce_topk_in_kernel=self._fc2_in_kernel_topk_reduce,
                )
                peer_dest_row_addr = fc2_output_dest.resolve_token_row(pool_token_global).iterator.toint()
                peer_lo = cutlass.Int32(peer_dest_row_addr & Int64(0xFFFFFFFF))
                peer_hi = cutlass.Int32((peer_dest_row_addr >> Int64(32)) & Int64(0xFFFFFFFF))
        acc_pipeline.consumer_wait(acc_consumer_state)
        if warp_idx == 0:
            iket.range_push("fc2_epi_tile")

        fc2_subtile_cnt = self._cta_tile_n // EpilogueTileN  # = 8

        tmem_t = self._subtile_fc2_tmem_tensor(
            tmem_acc_tensor,
            cutlass.Int32(fc2_subtile_cnt - 1 if is_odd_turn else 0),
            warp_idx,
        )

        tmem_forward_cols = EpilogueTileN
        if is_odd_turn:
            tmem_forward_cols = -EpilogueTileN

        # Quantized combine: buffer the per-subtile E8M0 scales and flush them in
        # one stg.64 after the loop (see _stg_sf_fc2).  Indexed by subtile_idx, so
        # the reversed odd-turn walk fills the same slots.  Both the token-comm
        # combine plane and the lean stand-alone fc2_output_sf plane need it.
        if cutlass.const_expr(self._combine_mxfp8):
            layout_sf_fc2 = cute.make_layout(fc2_subtile_cnt)
            rmem_sf_fc2 = cute.make_rmem_tensor(layout_sf_fc2.shape, self.acc_dtype)
        else:
            rmem_sf_fc2 = None

        for i in cutlass.range(0, fc2_subtile_cnt, 1, unroll=self.fc2_unroll):
            subtile_idx = cutlass.Int32(i)
            if is_odd_turn:
                subtile_idx = cutlass.Int32(fc2_subtile_cnt - 1 - i)

            self._run_fc2_subtile(
                subtile_idx=subtile_idx,
                walk_idx=i,
                tmem_subtile_tensor=tmem_t,
                peer_row_address=peer_row_address,
                real_fc2_output=real_fc2_output,
                work_tile_info=work_tile_info,
                valid_hidden=valid_hidden,
                warp_idx=warp_idx,
                tidx=tidx,
                acc_pipeline=acc_pipeline,
                acc_consumer_state=acc_consumer_state,
                acc_is_release=(i == cutlass.Int32(self._fc2_release_subtile)),
                peer_dest_row_addr=peer_dest_row_addr,
                peer_lo=peer_lo,
                peer_hi=peer_hi,
                token_comm_args=token_comm_args,
                rmem_sf_fc2=rmem_sf_fc2,
                smem_fc2_tma_buffer=smem_fc2_tma_buffer,
                tma_atom_fc2_output=tma_atom_fc2_output,
                gmem_fc2_tma_output=gmem_fc2_tma_output,
                smem_fc2_reduce_buffer=smem_fc2_reduce_buffer,
            )

            tmem_t = self._advance_fc2_tmem_tensor(tmem_t, tmem_forward_cols)

        # Flush the buffered E8M0 scales
        if cutlass.const_expr(self._combine_mxfp8 and token_comm_args is not None):
            self._stg_sf_fc2(
                rmem_sf_fc2=rmem_sf_fc2,
                sf_base_addr=token_comm_args.fc2_output_sf.iterator.toint(),
                sf_row_stride=Int64(self._fc2_sf_block_pad),
                work_tile_info=work_tile_info,
                valid_hidden=valid_hidden,
                warp_idx=warp_idx,
                tidx=tidx,
            )
        elif cutlass.const_expr(
            self._combine_mxfp8 and gmem_fc2_output_sf is not None
        ):
            self._stg_sf_fc2(
                rmem_sf_fc2=rmem_sf_fc2,
                sf_base_addr=gmem_fc2_output_sf.iterator.toint(),
                sf_row_stride=Int64(gmem_fc2_output_sf.stride[0]),
                work_tile_info=work_tile_info,
                valid_hidden=valid_hidden,
                warp_idx=warp_idx,
                tidx=tidx,
            )

        if warp_idx == 0:
            iket.range_pop()


    @cute.jit
    def _stg_sf_fc1(
        self,
        rmem_sf_f32: cute.Tensor,
        real_fc1_output_sf: cute.Tensor,
        work_tile_info,
        tidx,
    ) -> None:
        """Compute gmem SF tile coords and store fc1 scale factors to gmem."""
        sf_idx = work_tile_info.tile_n_idx
        tile_m = work_tile_info.tile_m_idx
        if cutlass.const_expr(self._ring_enabled):
            tile_m = tile_m % cutlass.Int32(self._atom_thr_size)
        token_idx = tile_m * self._cta_tile_m + tidx
        if tidx < work_tile_info.valid_tokens_in_cta_tile:
            sf_base = cute.local_tile(
                real_fc1_output_sf,
                (1, 1, 1),
                (token_idx, sf_idx * cutlass.Int32(self._cta_tile_n // 2), cutlass.Int32(0)),
            )
            sf_ptr = cute.make_ptr(
                self.sf_dtype,
                sf_base.iterator.toint(),
                cute.AddressSpace.gmem,
                assumed_align=self._subtile_cnt,
            )
            # N=128 writes two scales. A four-byte store would overwrite the adjacent tile.
            sf_layout = cute.make_layout(self._subtile_cnt)
            gmem_sf_f8 = cute.make_tensor(sf_ptr, sf_layout)
            r_sf_f8 = cute.make_rmem_tensor(sf_layout.shape, self.sf_dtype)
            scales = cute.make_tensor(rmem_sf_f32.iterator, sf_layout)
            r_sf_f8.store(scales.load().to(self.sf_dtype))
            cute.autovec_copy(r_sf_f8, gmem_sf_f8)


    @cute.jit
    def run(
        self,
        tmem_acc_tensor: cute.Tensor,
        acc_pipeline,
        sched_consumer,
        sched_ext,
        smem_fc1_output_buffer: Optional[cute.Tensor],
        tma_atom_fc1_output: cute.CopyAtom,
        gmem_fc1_output: cute.Tensor,
        gmem_topk_scores: cute.Tensor,
        gmem_fc2_output: cute.Tensor,
        gmem_fc1_done_counter: cute.Tensor,
        warp_idx: int,
        tidx,
        gmem_fc1_output_sf: Optional[cute.Tensor] = None,
        alpha=None,
        norm_const=None,
        token_comm_args=None,
        gmem_fc2_output_sf: Optional[cute.Tensor] = None,
        smem_c_buffer: cute.Tensor = None,
        tma_atom_c: cute.CopyAtom = None,
        gmem_c: cute.Tensor = None,
        smem_fc2_tma_buffer: Optional[cute.Tensor] = None,
        tma_atom_fc2_output: cute.CopyAtom = None,
        gmem_fc2_tma_output: cute.Tensor = None,
        smem_fc2_reduce_buffer: Optional[cute.Tensor] = None,
        post_act_columns=None,
    ) -> None:
        """
        Run the full fc1+fc2-fused epilogue task-tile loop.
        """
        assert self._use_stg_fc1 or smem_fc1_output_buffer is not None, (
            "smem_fc1_output_buffer=None requires use_stg_fc1=True (the TMA "
            "fc1-output store path consumes the sD staging buffer)"
        )
        acc_consumer_state = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Consumer, self._num_acc_pipeline_stages
        )

        if cutlass.const_expr(self._generate_c and not self._use_stg_fc1_c):
            _c_pipeline = pipeline.PipelineTmaStore.create(
                num_stages=self.fc1_c_stages,
                producer_group=pipeline.CooperativeGroup(
                    pipeline.Agent.Thread,
                    EpiWarpCount * WarpThreadCount,
                ),
            )
        else:
            _c_pipeline = None

        task_tile_boundary_bar = pipeline.NamedBarrier(
            barrier_id=self._epilog_sync_bar_id,
            num_threads=32 * len(self._epilogue_warp_ids),
        )

        valid_hidden = cutlass.Int32(gmem_fc2_output.shape[1])

        is_odd_turn = cutlass.Int32(1)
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
            if cutlass.const_expr(not self._overlapping_accum):
                acc_stage_index = acc_consumer_state.index
            tmem_acc_stage_tesnor = tmem_acc_tensor[(None, None, None, acc_stage_index)]

            if work_tile_info.phase == cutlass.Int32(BlockPhase.Linear1):
                if cutlass.const_expr(self._generate_c):
                    _smem_c_buf = smem_c_buffer
                    _tma_atom_c  = tma_atom_c
                    _gmem_c      = gmem_c
                else:
                    _smem_c_buf = smem_fc1_output_buffer
                    _tma_atom_c  = tma_atom_fc1_output
                    _gmem_c      = gmem_fc1_output
                if cutlass.const_expr(sched_ext.ring_slots > 0 and not self._fc1_only):
                    sched_ext.acquire_slot(work_tile_info)
                self._run_fc1_task_tile(
                    work_tile_info=work_tile_info,
                    tmem_acc_tensor=tmem_acc_stage_tesnor,
                    acc_pipeline=acc_pipeline,
                    acc_consumer_state=acc_consumer_state,
                    is_odd_turn=is_odd_turn,
                    smem_fc1_output_buffer=smem_fc1_output_buffer,
                    tma_atom_fc1_output=tma_atom_fc1_output,
                    sched_ext=sched_ext,
                    gmem_fc1_output=gmem_fc1_output,
                    gmem_fc1_output_sf=gmem_fc1_output_sf,
                    gmem_topk_scores=gmem_topk_scores,
                    warp_idx=warp_idx,
                    tidx=tidx,
                    alpha=alpha,
                    norm_const=norm_const,
                    smem_c_buffer=_smem_c_buf,
                    tma_atom_c=_tma_atom_c,
                    gmem_c=_gmem_c,
                    c_pipeline=_c_pipeline,
                    post_act_columns=post_act_columns,
                )
            else:
                self._run_fc2_task_tile(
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
                    gmem_fc2_output_sf=gmem_fc2_output_sf,
                    smem_fc2_tma_buffer=smem_fc2_tma_buffer,
                    tma_atom_fc2_output=tma_atom_fc2_output,
                    gmem_fc2_tma_output=gmem_fc2_tma_output,
                    smem_fc2_reduce_buffer=smem_fc2_reduce_buffer,
                )

            acc_consumer_state.advance()
            is_odd_turn = cutlass.Int32(1) - is_odd_turn

            cur_was_linear1 = work_tile_info.phase == cutlass.Int32(BlockPhase.Linear1)
            cur_fc1_counter_slot = (
                work_tile_info.cumulative_token_block_count
                + work_tile_info.tile_m_idx // cutlass.Int32(self._atom_thr_size)
            )
            cur_fc2_expert_idx = work_tile_info.expert_idx

            if cutlass.const_expr(self._fc1_immediate_publish):
                # Under deferred consumer admission, the rolling scheduler may hold
                # the next Linear2 descriptor until this Linear1 task's completion
                # is visible. Drain stores, synchronize epilogue warps, and publish
                # fc1_done_counter unbatched before blocking in consume_work().
                if cur_was_linear1 or cutlass.const_expr(
                    self._fc2_use_tma or self._fc2_use_ublk
                ):
                    cute.arch.cp_async_bulk_commit_group()
                    if cutlass.const_expr(self.defer_fc2_remote and self._bf16_bulk_combine):
                        if cur_was_linear1:
                            cute.arch.cp_async_bulk_wait_group(0)
                        else:
                            cute.arch.cp_async_bulk_wait_group(0, read=True)
                    else:
                        cute.arch.cp_async_bulk_wait_group(0)
                    cute.arch.fence_proxy("async")
                    cute.arch.fence_acq_rel_gpu()

                task_tile_boundary_bar.arrive_and_wait()

                # The same monotonic counter publishes FC1 readiness and then
                # retires each FC2 reader before a future FC1 reuses the slot.
                # Bridge async-proxy TMA reads to generic-proxy atomic release.
                if cur_was_linear1 or cutlass.const_expr(sched_ext.ring_slots > 0):
                    if cutlass.const_expr(sched_ext.ring_slots > 0):
                        if not cur_was_linear1:
                            cute.arch.fence_proxy("async.global")
                    if tidx == cutlass.Int32(0):
                        red_add_release_gpu_s32(
                            gmem_fc1_done_counter.iterator + cur_fc1_counter_slot,
                            cutlass.Int32(1),
                        )

                work_tile_info = sched_consumer.consume_work()
            else:
                work_tile_info = sched_consumer.consume_work()

                # Drain in-flight bulk stores before publishing the done counter.
                if cur_was_linear1 or cutlass.const_expr(
                    self._fc2_use_tma or self._fc2_use_ublk
                ):
                    cute.arch.cp_async_bulk_commit_group()
                    if cutlass.const_expr(self.defer_fc2_remote and self._bf16_bulk_combine):
                        if cur_was_linear1:
                            cute.arch.cp_async_bulk_wait_group(0)
                        else:
                            cute.arch.cp_async_bulk_wait_group(0, read=True)
                    else:
                        cute.arch.cp_async_bulk_wait_group(0)
                    cute.arch.fence_proxy("async")
                    cute.arch.fence_acq_rel_gpu()

                task_tile_boundary_bar.arrive_and_wait()

            if cur_was_linear1:
                fc1_counter = gmem_fc1_done_counter.iterator + cur_fc1_counter_slot
                if cutlass.const_expr(self.async_ready[0] and not self._fc1_immediate_publish):
                    if warp_idx == 0:
                        with cute.arch.elect_one():
                            red_async_add_release_gpu_s32(fc1_counter, cutlass.Int32(1))
                flag_tracker = flag_tracker.accumulate(
                    work_tile_info.phase,
                    self._epi_fc1_batch,
                    fc1_counter.toint(),
                    no_fire=(self.async_ready[0] or self._fc1_immediate_publish),
                )
            else:
                _fire_fc2_counter: cutlass.Constexpr = (
                    (self._token_back_by_dispatch or self._combine_format.is_quantized)
                    and token_comm_args is not None
                )
                if cutlass.const_expr(self.async_ready[1] and _fire_fc2_counter):
                    if warp_idx == 0:
                        counter = token_comm_args.fc2_done_counter.iterator + cur_fc2_expert_idx
                        with cute.arch.elect_one():
                            red_async_add_release_gpu_s32(counter, cutlass.Int32(1))
                    fc2_flag_addr = Int64(0)
                elif cutlass.const_expr(_fire_fc2_counter):
                    # Fence before (deferred) counter release: make the fc2
                    # pool-output STG writes device-visible.
                    cute.arch.fence_acq_rel_gpu()
                    fc2_flag_addr = (
                        token_comm_args.fc2_done_counter.iterator + cur_fc2_expert_idx
                    ).toint()
                else:
                    fc2_flag_addr = Int64(0)
                no_fire: cutlass.Constexpr = self.async_ready[1] or not _fire_fc2_counter
                flag_tracker = flag_tracker.accumulate(
                    work_tile_info.phase,
                    self._epi_fc2_batch,
                    fc2_flag_addr,
                    no_fire,
                )

        if cutlass.const_expr(self.defer_fc2_remote and self._bf16_bulk_combine):
            cute.arch.cp_async_bulk_wait_group(0)
            cute.arch.fence_acq_rel_sys()
        flag_tracker.fire()
