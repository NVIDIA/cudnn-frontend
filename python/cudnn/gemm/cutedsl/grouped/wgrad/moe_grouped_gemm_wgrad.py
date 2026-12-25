# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
MoE BF16 Grouped GEMM Kernel — Weight Gradient (2Dx2D).

Computes:  A(hidden, tokens_sum) x B(tokens_sum, intermediate)
        -> C(experts, hidden, intermediate)

where C is the weight gradient.  K (tokens) varies per expert;
M (hidden) and N (intermediate) are fixed across all experts.

Supports:
    - CLC-based dynamic persistent tile scheduling, or (atomic_counter_claim)
      persistent clusters claiming tiles from a gmem atomic counter
    - Dense (contiguous 3-D C) / Discrete (per-expert pointer array C) output
    - accumulate_on_output (TMA reduce for atomic accumulation)
    - k_tile_cnt == 0 handling (zero output for empty experts)

This module contains only the kernel class.
Scheduler: moe_persistent_scheduler.py (scenario="2Dx2D": CLC, or the atomic counter)
Extension: moe_sched_extension.py (WgradDense / WgradDiscrete)
"""

from typing import Type, Tuple, Optional

import cuda.bindings.driver as cuda

import cutlass
import cutlass.cute as cute
from cudnn._cutlass_compat import LayoutEnum, SmemAllocator, TmemAllocator, get_smem_capacity_in_bytes
from cutlass.cute.nvgpu import cpasync, tcgen05
import cutlass.utils as utils
import cutlass.pipeline as pipeline
from cutlass.pipeline import pipeline_init_arrive, pipeline_init_wait
import cutlass.utils.blackwell_helpers as sm100_utils
from cutlass.cute.typing import AddressSpace
from cutlass.utils.gemm.sm100 import (
    transform_partitioned_tensor_layout,
    epilogue_tmem_copy_and_partition,
    epilogue_smem_copy_and_partition,
)
from ..moe_persistent_scheduler import (
    MoEPersistentTileScheduler,
    MoESchedulerParams,
    MoEWorkTileInfo,
)
from ..moe_utils import (
    MoEWeightMode,
    WGradInputOrder,
    WgradTensormapConstructor,
)
from ..moe_sched_extension import (
    WgradGemmSchedExtension,
)
from ..moe_kernel_helpers import (
    compute_stages_wgrad_bf16,
)
from ..moe_streaming_input_block_tile_scheduler import pdl_release_placement
from cudnn.frost.tile_dsl.barrier import named_barrier_sync_unaligned

#: ``pdl_mode`` values; the first is the default.
PDL_MODES = ("wait_at_start", "wait_then_trigger", "trigger_then_wait_at_exit")


def wgrad_pdl_release_placement(streaming_signal_rows: int, launch_pdl_dependents_at_entry: bool, producer_is_pdl_primary: bool) -> Tuple[bool, bool]:
    """``pdl_release_placement`` for the wgrad readiness wait: ``(at entry, after the TMA warp's last signal wait)``."""
    if producer_is_pdl_primary and not (streaming_signal_rows and launch_pdl_dependents_at_entry):
        raise ValueError("producer_is_pdl_primary requires streaming_signal_rows and launch_pdl_dependents_at_entry")
    return pdl_release_placement(bool(streaming_signal_rows), launch_pdl_dependents_at_entry, producer_is_pdl_primary)


@cute.jit
def _wait_rows_ready(signal, row_begin, row_end, rows_per_entry: cutlass.Constexpr) -> None:
    """From one warp, before its TMA loads of token rows ``[row_begin, row_end)``: wait until every ``signal`` entry
    covering them is set (lane l takes entries l, l + 32, ...), then order the acquires before the async-proxy loads."""
    first = row_begin // rows_per_entry
    end = (row_end + rows_per_entry - 1) // rows_per_entry
    for entry in cutlass.range(first + cute.arch.lane_idx(), end, cute.arch.WARP_SIZE, unroll=1):
        value = cutlass.Int32(-1)
        while value < 0:
            value = cute.arch.load((signal + entry).llvm_ptr, cutlass.Int32, sem="acquire", scope="gpu")
    cute.arch.sync_warp()
    cute.arch.fence_proxy("async.global")


class MoEGroupedGemmWgradBF16Kernel:
    """BF16 grouped GEMM kernel for MoE weight gradient (2Dx2D).

    :param acc_dtype: Accumulator data type (Float32).
    :param use_2cta_instrs: Use 2-CTA MMA instructions.
    :param mma_tiler_mn: MMA tile shape (M, N).
    :param cluster_shape_mn: Cluster shape (M, N).
    :param accumulate_on_output: Use TMA reduce for atomic accumulation.
    :param expert_cnt: Number of experts.
    :param weight_mode: ``MoEWeightMode.DENSE`` or ``MoEWeightMode.DISCRETE`` for output.
    :param input_order: ``WGradInputOrder.Tensor2D`` (default, single global K
        stride across experts) or ``WGradInputOrder.TensorRagged`` (per-expert
        K-contiguous blocks concatenated in memory). Only the unit-stride axis
        of host-side ``mat_a/mat_b`` is meaningful in ``TensorRagged`` mode;
        the non-unit stride values are ignored.
    :param atomic_counter_claim: Launch persistent clusters that claim output
        tiles from a 4-byte int32 counter in the workspace, which the helper
        kernel resets before every launch, instead of a grid of every tile
        rebalanced by cluster launch control (CLC, the default).
    :param use_pdl: Launch as the programmatic dependent of the kernel before it on the stream, so this kernel's setup
        (shared memory, barriers, scheduler state) overlaps that kernel's tail; every thread waits for that grid before
        its first global memory access. When the call launches the helper kernel (TensorRagged inputs, discrete output,
        ``atomic_counter_claim`` without a caller's ``scheduler_counter``), the helper is launched the same way and waits
        at its start, so the chain is previous kernel -> helper -> this kernel.
    :param launch_pdl_dependents_at_entry: Let this kernel's own programmatic dependent launch at its entry. With
        ``streaming_signal_rows``, each CTA lets it launch once its TMA warp has passed its last ``streaming_signal``
        wait instead (``pdl_release_placement``).
    :param pdl_mode: Where the kernel waits for the grid before it on the stream and where it lets its own dependent
        launch. ``"wait_at_start"`` (default) is the ``use_pdl`` wait above. The other two need ``use_pdl`` and place the
        trigger themselves (no ``launch_pdl_dependents_at_entry``). ``"wait_then_trigger"``: the same wait, then every
        thread lets the dependent launch, so the dependent starts only once that grid (and everything it waited for)
        has ended; with ``streaming_signal_rows``, once each CTA's TMA warp has also passed its last signal wait.
        ``"trigger_then_wait_at_exit"`` lets the kernel's own dependent launch at entry and waits at exit, so the GEMM
        runs beside that grid: the caller guarantees that grid writes no input of this GEMM, other than the
        token rows ``streaming_signal`` covers. The call must launch no helper kernel.
    :param streaming_signal_rows: Token rows each entry of ``streaming_signal`` covers, a multiple of the K tile (64 for
        16-bit inputs); 0 (default) for no signal.
        With it, ``__call__`` takes ``streaming_signal``, a unit-stride rank-1 tensor of at least
        ``ceil(tokens_sum / streaming_signal_rows)`` int32 entries (the caller checks a dynamic extent) a producer sets
        to a value ``>= 0`` (with a gpu-scope release) once token rows ``[i * streaming_signal_rows, (i + 1) *
        streaming_signal_rows)`` of ``mat_a`` and ``mat_b`` are in memory; the caller resets them to -1. Before its
        first load of a tile, the TMA warp waits until every entry covering the tile's expert rows is set.
    :param producer_is_pdl_primary: The ``streaming_signal`` producer is this kernel's programmatic primary on the same
        stream, so ``launch_pdl_dependents_at_entry`` keeps the release at entry. Requires ``streaming_signal_rows`` and
        ``launch_pdl_dependents_at_entry``.
    """

    FIX_PAD_SIZE = 256

    @staticmethod
    def can_implement(
        ab_dtype: Type[cutlass.Numeric],
        out_dtype: Type[cutlass.Numeric],
        acc_dtype: Type[cutlass.Numeric],
        use_2cta_instrs: bool,
        mma_tiler_mn: Tuple[int, int],
        cluster_shape_mn: Tuple[int, int],
        m: int,
        n: int,
        group_k_list: list,
        expert_cnt: int,
        a_major: str,
        b_major: str,
        weight_mode: MoEWeightMode,
        input_order: WGradInputOrder,
    ) -> bool:
        """Check whether a BF16 wgrad testcase is supported."""
        result = True

        if ab_dtype != cutlass.BFloat16:
            result = False
        if out_dtype not in (cutlass.BFloat16, cutlass.Float16, cutlass.Float32):
            result = False
        if acc_dtype != cutlass.Float32:
            result = False

        if a_major not in ("k", "m") or b_major not in ("k", "n"):
            result = False
        if weight_mode not in (MoEWeightMode.DENSE, MoEWeightMode.DISCRETE):
            result = False
        if input_order not in (WGradInputOrder.Tensor2D, WGradInputOrder.TensorRagged):
            result = False

        if m <= 0 or n <= 0 or expert_cnt <= 0:
            result = False
        if group_k_list is None:
            return False
        if len(group_k_list) != expert_cnt:
            result = False

        tokens_sum = 0
        for k_val in group_k_list:
            if k_val < 0 or k_val % MoEGroupedGemmWgradBF16Kernel.FIX_PAD_SIZE != 0:
                result = False
            tokens_sum += k_val

        if len(mma_tiler_mn) != 2 or len(cluster_shape_mn) != 2:
            return False

        tile_m, tile_n = mma_tiler_mn
        cluster_m, cluster_n = cluster_shape_mn
        if not ((not use_2cta_instrs and tile_m == 128) or (use_2cta_instrs and tile_m == 256)):
            result = False
        if tile_n not in range(64, 257, 64):
            result = False
        if cluster_m % (2 if use_2cta_instrs else 1) != 0:
            result = False

        def is_power_of_2(x: int) -> bool:
            return x > 0 and (x & (x - 1)) == 0

        if cluster_m * cluster_n > 16 or not is_power_of_2(cluster_m) or not is_power_of_2(cluster_n):
            result = False

        def is_16b_aligned(dtype: Type[cutlass.Numeric], contiguous_elems: int) -> bool:
            elems_per_16b = 16 * 8 // dtype.width
            return contiguous_elems % elems_per_16b == 0

        a_contiguous_elems = tokens_sum if a_major == "k" else m
        b_contiguous_elems = tokens_sum if b_major == "k" else n
        c_contiguous_elems = n
        if not (
            is_16b_aligned(ab_dtype, a_contiguous_elems) and is_16b_aligned(ab_dtype, b_contiguous_elems) and is_16b_aligned(out_dtype, c_contiguous_elems)
        ):
            result = False

        return result

    def __init__(
        self,
        acc_dtype: Type[cutlass.Numeric] = cutlass.Float32,
        use_2cta_instrs: bool = False,
        mma_tiler_mn: Tuple[int, int] = (128, 128),
        cluster_shape_mn: Tuple[int, int] = (1, 1),
        accumulate_on_output: bool = False,
        expert_cnt: int = 1,
        weight_mode: MoEWeightMode = MoEWeightMode.DENSE,
        input_order: WGradInputOrder = WGradInputOrder.Tensor2D,
        atomic_counter_claim: bool = False,
        use_pdl: bool = False,
        launch_pdl_dependents_at_entry: bool = False,
        pdl_mode: str = "wait_at_start",
        streaming_signal_rows: int = 0,
        producer_is_pdl_primary: bool = False,
        descriptors_only: bool = False,
        descriptors_prebuilt: bool = False,
    ):
        if descriptors_only and descriptors_prebuilt:
            raise ValueError("descriptors_only and descriptors_prebuilt are mutually exclusive")
        if descriptors_only and use_pdl:
            raise ValueError("descriptors_only runs without PDL")
        has_per_expert_descs = input_order == WGradInputOrder.TensorRagged or weight_mode == MoEWeightMode.DISCRETE
        if (descriptors_only or descriptors_prebuilt) and not has_per_expert_descs:
            raise ValueError("descriptors_only and descriptors_prebuilt require TensorRagged input or weight_mode=MoEWeightMode.DISCRETE")
        if pdl_mode not in PDL_MODES:
            raise ValueError(f"pdl_mode must be one of {PDL_MODES}, got {pdl_mode!r}")
        wait_at_exit = pdl_mode == "trigger_then_wait_at_exit"
        if pdl_mode != "wait_at_start" and (not use_pdl or launch_pdl_dependents_at_entry):
            raise ValueError(f"pdl_mode={pdl_mode!r} requires use_pdl and sets the trigger itself (no launch_pdl_dependents_at_entry)")
        if wait_at_exit and ((input_order != WGradInputOrder.Tensor2D or weight_mode != MoEWeightMode.DENSE) and not descriptors_prebuilt):
            raise ValueError(f"pdl_mode={pdl_mode!r}: the kernel reads the descriptors its helper kernel writes; use Tensor2D input and dense output")
        if not isinstance(streaming_signal_rows, int) or streaming_signal_rows < 0:
            raise ValueError(f"streaming_signal_rows must be a non-negative int, got {streaming_signal_rows!r}")
        self.descriptors_only = descriptors_only
        self.descriptors_prebuilt = descriptors_prebuilt
        self.expert_cnt = expert_cnt
        self.acc_dtype = acc_dtype
        self.use_2cta_instrs = use_2cta_instrs
        self.cluster_shape_mn = cluster_shape_mn
        self.mma_tiler = (*mma_tiler_mn, 1)
        self.accumulate_on_output = accumulate_on_output
        self.weight_mode = weight_mode
        self.input_order = input_order
        self.atomic_counter_claim = atomic_counter_claim
        self.use_pdl = use_pdl
        self.launch_pdl_dependents_at_entry = launch_pdl_dependents_at_entry
        self.pdl_mode = pdl_mode
        self.streaming_signal_rows = streaming_signal_rows
        self.producer_is_pdl_primary = producer_is_pdl_primary
        release_at_entry, release_after_signal = wgrad_pdl_release_placement(streaming_signal_rows, launch_pdl_dependents_at_entry, producer_is_pdl_primary)
        # trigger_then_wait_at_exit runs beside its primary, which is the signal's producer: its entry trigger stays.
        self._trigger_at_entry = release_at_entry or wait_at_exit
        self._wait_at_start = use_pdl and not wait_at_exit
        self._wait_at_exit = wait_at_exit
        # wait_then_trigger: the predecessor's end does not make the signal ready, so with it the release also moves past
        # the last signal wait.
        wait_then_trigger = pdl_mode == "wait_then_trigger"
        self._trigger_after_wait = wait_then_trigger and not streaming_signal_rows
        self._trigger_after_signal = release_after_signal or (wait_then_trigger and bool(streaming_signal_rows))
        # Set per trace by __call__: the helper resets the workspace counter only without a caller's scheduler_counter.
        self._caller_counter = False

        self.cta_group = tcgen05.CtaGroup.TWO if use_2cta_instrs else tcgen05.CtaGroup.ONE

        self.occupancy = 1
        self.epilogue_warp_id = (0, 1, 2, 3)
        self.mma_warp_id = 4
        self.tma_warp_id = 5
        self.sched_warp_id = 6
        self.threads_per_cta = 32 * len(
            (
                self.mma_warp_id,
                self.tma_warp_id,
                self.sched_warp_id,
                *self.epilogue_warp_id,
            )
        )

        self.epilog_sync_bar_id = 1
        self.tmem_alloc_sync_bar_id = 2
        self.tmem_dealloc_sync_bar_id = 3

        # The compile target's capacity: SM107 fits more A/B stages than SM100/SM103.
        self.smem_capacity = get_smem_capacity_in_bytes()
        self.num_tmem_alloc_cols = cute.arch.get_max_tmem_alloc_cols("sm_100")

    # ------------------------------------------------------------------
    # Workspace
    # ------------------------------------------------------------------

    def get_desc_workspace_bytes(self) -> int:
        return WgradTensormapConstructor.get_workspace_size(self.input_order, self.weight_mode, self.expert_cnt)

    def get_workspace_bytes(self) -> int:
        # atomic_counter_claim: the scheduler's int32 tile counter follows the TMA descriptors.
        return self.get_desc_workspace_bytes() + (4 if self.atomic_counter_claim else 0)

    def _check_scheduler_counter(self, scheduler_counter) -> bool:
        """Trace time: whether the call claims from a caller's ``scheduler_counter``."""
        if scheduler_counter is None:
            return False
        if not self.atomic_counter_claim:
            raise ValueError("scheduler_counter requires atomic_counter_claim")
        if scheduler_counter.element_type != cutlass.Int32:
            raise ValueError("scheduler_counter must be int32")
        # Every claim, the final empty one included, adds to its one element; a dynamic shape cannot be checked here.
        elements = cute.size(scheduler_counter.shape)
        if not cute.is_static(elements) or elements != 1:
            raise ValueError("scheduler_counter must have one element")
        return True

    def _check_streaming_signal(self, streaming_signal, tokens_sum) -> None:
        """Trace time: ``streaming_signal`` goes with ``streaming_signal_rows``, one int32 word per entry."""
        if (streaming_signal is not None) != (self.streaming_signal_rows > 0):
            raise ValueError("streaming_signal goes with streaming_signal_rows > 0")
        if streaming_signal is None:
            return
        if streaming_signal.element_type != cutlass.Int32:
            raise ValueError("streaming_signal must be int32")
        # The wait reads entry i at word i.
        if cute.rank(streaming_signal.layout) != 1 or not cute.is_static(streaming_signal.stride[0]) or streaming_signal.stride[0] != 1:
            raise ValueError("streaming_signal must be a rank-1 tensor of unit stride")
        entries = streaming_signal.shape[0]
        if cute.is_static(entries) and cute.is_static(tokens_sum) and entries * self.streaming_signal_rows < tokens_sum:
            raise ValueError(f"streaming_signal needs {-(-tokens_sum // self.streaming_signal_rows)} entries for {tokens_sum} token rows, got {entries}")

    @cute.jit
    def _claim_counter_ptr(self, workspace_ptr, scheduler_counter_ptr):
        """The counter the clusters claim from: the caller's, else the workspace's."""
        if cutlass.const_expr(scheduler_counter_ptr is not None):
            return scheduler_counter_ptr
        return self._get_sched_counter_ptr(workspace_ptr)

    @cute.jit
    def _get_sched_counter_ptr(self, workspace_ptr):
        counter_addr = workspace_ptr.toint() + self.get_desc_workspace_bytes()
        return cute.make_ptr(cutlass.Int32, counter_addr, AddressSpace.gmem, assumed_align=4)

    # ------------------------------------------------------------------
    # _setup_attributes
    # ------------------------------------------------------------------

    def _setup_attributes(self) -> None:
        self.mma_inst_shape_mn = (self.mma_tiler[0], self.mma_tiler[1])

        tiled_mma = self._create_tiled_mma()

        mma_inst_shape_k = cute.size(tiled_mma.shape_mnk, mode=[2])
        mma_inst_tile_k = 4
        mma_tiler_k = mma_inst_shape_k * mma_inst_tile_k
        self.mma_tiler = (
            self.mma_inst_shape_mn[0],
            self.mma_inst_shape_mn[1],
            mma_tiler_k,
        )
        self.cta_tile_shape_mnk = (
            self.mma_tiler[0] // cute.size(tiled_mma.thr_id.shape),
            self.mma_tiler[1],
            self.mma_tiler[2],
        )

        self.cluster_layout_vmnk = cute.tiled_divide(
            cute.make_layout((*self.cluster_shape_mn, 1)),
            (tiled_mma.thr_id.shape,),
        )

        self.num_mcast_ctas_a = cute.size(self.cluster_layout_vmnk.shape[2])
        self.num_mcast_ctas_b = cute.size(self.cluster_layout_vmnk.shape[1])
        self.is_a_mcast = self.num_mcast_ctas_a > 1
        self.is_b_mcast = self.num_mcast_ctas_b > 1

        self.epi_tile = sm100_utils.compute_epilogue_tile_shape(
            self.cta_tile_shape_mnk,
            self.use_2cta_instrs,
            self.c_layout,
            self.c_dtype,
        )
        self.epi_tile_n = cute.size(self.epi_tile[1])

        self.num_acc_stage, self.num_ab_stage, self.num_c_stage = compute_stages_wgrad_bf16(
            tiled_mma,
            self.mma_tiler,
            self.a_dtype,
            self.b_dtype,
            self.epi_tile,
            self.c_dtype,
            self.c_layout,
            self.smem_capacity,
            self.occupancy,
        )
        self.num_sched_stages = 2

        self.a_smem_layout_staged = sm100_utils.make_smem_layout_a(
            tiled_mma,
            self.mma_tiler,
            self.a_dtype,
            self.num_ab_stage,
        )
        self.b_smem_layout_staged = sm100_utils.make_smem_layout_b(
            tiled_mma,
            self.mma_tiler,
            self.b_dtype,
            self.num_ab_stage,
        )
        self.c_smem_layout_staged = sm100_utils.make_smem_layout_epi(
            self.c_dtype,
            self.c_layout,
            self.epi_tile,
            self.num_c_stage,
        )

        self.num_acc_pipeline_stages = self.num_acc_stage
        self.num_accumulator_tmem_cols = self.cta_tile_shape_mnk[1] * self.num_acc_stage

        atom_thr_size = cute.size(tiled_mma.thr_id.shape)
        a_smem_layout = cute.slice_(self.a_smem_layout_staged, (None, None, None, 0))
        b_smem_layout = cute.slice_(self.b_smem_layout_staged, (None, None, None, 0))
        a_copy_size = cute.size_in_bytes(self.a_dtype, a_smem_layout)
        b_copy_size = cute.size_in_bytes(self.b_dtype, b_smem_layout)
        self.num_tma_load_bytes = (a_copy_size + b_copy_size) * atom_thr_size

    # ------------------------------------------------------------------
    # MMA helpers
    # ------------------------------------------------------------------

    def _create_tiled_mma(self):
        return sm100_utils.make_trivial_tiled_mma(
            self.a_dtype,
            self.b_dtype,
            self.a_major_mode,
            self.b_major_mode,
            self.acc_dtype,
            self.cta_group,
            self.mma_inst_shape_mn,
        )

    @cute.jit
    def __call__(
        self,
        mat_a: cute.Tensor,  # (hidden, tokens_sum) — activation^T
        mat_b: cute.Tensor,  # (tokens_sum, intermediate) — activation
        out,  # Dense: cute.Tensor (experts, hidden, intermediate)
        # Discrete: cute.Pointer to int64[]
        offs,  # Union[cute.Tensor, cute.Pointer] (experts,) cumsum end offsets, int32 or int64
        workspace: cute.Tensor,  # expert-wise TMA desc (discrete only)
        max_active_clusters: cutlass.Constexpr,
        stream: cuda.CUstream,
        # Discrete-only: template tensor for a single expert's output (M, N) or (M, N, 1)
        out_single_expert: Optional[cute.Tensor] = None,
        scheduler_counter: Optional[cute.Tensor] = None,
        streaming_signal: Optional[cute.Tensor] = None,  # streaming_signal_rows: int32 readiness entries
    ) -> None:
        self._caller_counter = self._check_scheduler_counter(scheduler_counter)
        self._check_streaming_signal(streaming_signal, mat_a.shape[1])

        # =================================================================
        # Step 1: Transform to GEMM domain (2Dx2D)
        # =================================================================
        c1 = cutlass.Int32(1)
        c0 = cutlass.Int32(0)

        # mat_a: (hidden, tokens_sum) -> A: (M=hidden, K=tokens_sum, L=1)
        hidden, tokens_sum = mat_a.shape
        a_gemm = cute.make_tensor(
            mat_a.iterator,
            cute.make_layout(
                (hidden, tokens_sum, c1),
                stride=(mat_a.stride[0], mat_a.stride[1], c0),
            ),
        )
        # mat_b: (tokens_sum, intermediate) -> B: (N=intermediate, K=tokens_sum, L=1)
        tokens_sum_b, intermediate = mat_b.shape
        b_gemm = cute.make_tensor(
            mat_b.iterator,
            cute.make_layout(
                (intermediate, tokens_sum_b, c1),
                stride=(mat_b.stride[1], mat_b.stride[0], c0),
            ),
        )

        if cutlass.const_expr(self.weight_mode == MoEWeightMode.DENSE):
            # out: (experts, hidden, intermediate) -> C: (M=hidden, N=intermediate, L=experts)
            experts, hidden_c, intermediate_c = out.shape
            c_gemm = cute.make_tensor(
                out.iterator,
                cute.make_layout(
                    (hidden_c, intermediate_c, experts),
                    stride=(out.stride[1], out.stride[2], out.stride[0]),
                ),
            )
            expert_cnt = experts
        else:
            # Discrete: out is a Pointer to int64[] of per-expert base addresses
            expert_cnt = self.expert_cnt
            # Normalize out_single_expert to rank-3 (M, N, 1) if rank-2
            if cutlass.const_expr(cute.rank(out_single_expert.layout) == 2):
                out_single_expert = cute.make_tensor(
                    out_single_expert.iterator,
                    cute.make_layout(
                        (*out_single_expert.shape, c1),
                        stride=(*out_single_expert.stride, c0),
                    ),
                )
            c_gemm = out_single_expert

        intermediate_dim = intermediate
        hidden_dim = hidden

        # =================================================================
        # Step 2: Infer dtypes and major modes
        # =================================================================
        self.a_dtype = a_gemm.element_type
        self.b_dtype = b_gemm.element_type
        self.c_dtype = c_gemm.element_type
        self.a_major_mode = LayoutEnum.from_tensor(a_gemm).mma_major_mode()
        self.b_major_mode = LayoutEnum.from_tensor(b_gemm).mma_major_mode()
        self.c_layout = LayoutEnum.from_tensor(c_gemm)

        # =================================================================
        # Step 3: Setup kernel attributes
        # =================================================================
        self._setup_attributes()
        if cutlass.const_expr(self.streaming_signal_rows % self.mma_tiler[2] != 0):
            raise ValueError(f"streaming_signal_rows must be a multiple of the K tile ({self.mma_tiler[2]} token rows), got {self.streaming_signal_rows}")
        tiled_mma = self._create_tiled_mma()

        # =================================================================
        # Step 4: Create TMA ops (atoms built after helper kernel)
        # =================================================================
        # All atoms are built AFTER the helper kernel launch. In ragged
        # input_order, the helper kernel calls make_tiled_tma_atom_A/B with
        # a_op/b_op, which mutates the op's smem_layout with kernel-region
        # block arguments. Re-building the host-region atoms after the launch
        # restores valid host-region values. C follows the same idiom.

        # TMA load A
        a_op = sm100_utils.cluster_shape_to_tma_atom_A(self.cluster_shape_mn, tiled_mma.thr_id)
        a_smem_layout = cute.slice_(self.a_smem_layout_staged, (None, None, None, 0))

        # TMA load B
        b_op = sm100_utils.cluster_shape_to_tma_atom_B(self.cluster_shape_mn, tiled_mma.thr_id)
        b_smem_layout = cute.slice_(self.b_smem_layout_staged, (None, None, None, 0))

        # TMA store/reduce C
        if cutlass.const_expr(self.accumulate_on_output):
            c_tma_op = cpasync.CopyReduceBulkTensorTileS2GOp()
        else:
            c_tma_op = cpasync.CopyBulkTensorTileS2GOp()

        # =================================================================
        # Step 5: Scheduler params and grid
        # =================================================================
        sched_params = MoESchedulerParams(
            scenario="2Dx2D",
            expert_shape=(expert_cnt, intermediate_dim, hidden_dim),
            cta_tile_shape_mnk=self.cta_tile_shape_mnk,
            cluster_shape_mn=self.cluster_shape_mn,
            atomic_counter_claim=self.atomic_counter_claim,
        )
        grid = MoESchedulerParams.get_grid_shape(sched_params, max_active_clusters)

        # =================================================================
        # Step 6: Launch helper kernel when descriptors are needed
        # =================================================================
        # Builds A/B (TensorRagged only) + C (Discrete weight_mode only), and
        # resets the atomic_counter_claim workspace tile counter (block 0).
        # The WgradTensormapConstructor
        # is created inside the kernel body from the raw params — it has too
        # many Constexpr fields for MLIR serialization as a kernel argument.
        epi_smem_layout_helper = cute.select(self.c_smem_layout_staged, mode=[0, 1]) if cutlass.const_expr(self.weight_mode == MoEWeightMode.DISCRETE) else None
        # A/B helper kernel inputs (used only when input_order==TensorRagged)
        if cutlass.const_expr(self.input_order == WGradInputOrder.TensorRagged):
            a_smem_layout_helper = cute.slice_(self.a_smem_layout_staged, (None, None, None, 0))
            b_smem_layout_helper = cute.slice_(self.b_smem_layout_staged, (None, None, None, 0))
            a_gemm_helper = a_gemm
            b_gemm_helper = b_gemm
            a_op_helper = a_op
            b_op_helper = b_op
        else:
            a_smem_layout_helper = None
            b_smem_layout_helper = None
            a_gemm_helper = None
            b_gemm_helper = None
            a_op_helper = None
            b_op_helper = None

        needs_descriptors = (self.input_order == WGradInputOrder.TensorRagged or self.weight_mode == MoEWeightMode.DISCRETE) and not self.descriptors_prebuilt
        # A caller's scheduler_counter leaves the helper no counter to reset.
        needs_counter_reset = self.atomic_counter_claim and not self._caller_counter and not self.descriptors_only
        if cutlass.const_expr((needs_descriptors or needs_counter_reset) and self._wait_at_exit):
            raise ValueError(
                "pdl_mode='trigger_then_wait_at_exit' with atomic_counter_claim needs a caller's scheduler_counter: "
                "the GEMM would claim before its counter reset ends"
            )
        if cutlass.const_expr(needs_descriptors or needs_counter_reset):
            self.helper_kernel(
                offs,
                workspace.iterator,
                tiled_mma,
                self.cluster_layout_vmnk.shape,
                out if cutlass.const_expr(self.weight_mode == MoEWeightMode.DISCRETE and not self.descriptors_prebuilt) else None,
                c_gemm if cutlass.const_expr(self.weight_mode == MoEWeightMode.DISCRETE and not self.descriptors_prebuilt) else None,
                c_tma_op if cutlass.const_expr(self.weight_mode == MoEWeightMode.DISCRETE and not self.descriptors_prebuilt) else None,
                epi_smem_layout_helper if cutlass.const_expr(not self.descriptors_prebuilt) else None,
                self.epi_tile if cutlass.const_expr(self.weight_mode == MoEWeightMode.DISCRETE and not self.descriptors_prebuilt) else None,
                a_gemm_helper if cutlass.const_expr(not self.descriptors_prebuilt) else None,
                b_gemm_helper if cutlass.const_expr(not self.descriptors_prebuilt) else None,
                a_op_helper if cutlass.const_expr(not self.descriptors_prebuilt) else None,
                b_op_helper if cutlass.const_expr(not self.descriptors_prebuilt) else None,
                a_smem_layout_helper if cutlass.const_expr(not self.descriptors_prebuilt) else None,
                b_smem_layout_helper if cutlass.const_expr(not self.descriptors_prebuilt) else None,
            ).launch(
                grid=(expert_cnt if cutlass.const_expr(needs_descriptors) else 1, 1, 1),
                block=(1, 1, 1),
                stream=stream,
                min_blocks_per_mp=1,
                use_pdl=self.use_pdl,
            )
        if cutlass.const_expr(self.descriptors_only):
            return

        # Build A, B, C TMA atoms AFTER the helper kernel launch.
        # make_tiled_tma_atom_*() stores smem_layout on the TMA op object.
        # Because the ops are passed as Constexpr to the helper kernel, the
        # helper's own make_tiled_tma_atom_*() calls contaminate them with
        # kernel-region block arguments.  Creating fresh atoms here re-sets
        # the ops' smem_layout to valid host-region values.
        # A/B atoms are unconditionally rebuilt here: in TensorRagged mode
        # the helper has already mutated a_op/b_op; in Tensor2D mode this is
        # the first build. In TensorRagged mode the host-region atom's
        # internal desc carries Tensor2D-flavored stride that is meaningless
        # at runtime — the actual desc used by TMA load is read from the
        # workspace pointer (see desc_ptr_a/b in the main kernel).
        tma_atom_a, tma_tensor_a = cute.nvgpu.make_tiled_tma_atom_A(
            a_op,
            a_gemm,
            a_smem_layout,
            self.mma_tiler,
            tiled_mma,
            self.cluster_layout_vmnk.shape,
        )
        tma_atom_b, tma_tensor_b = cute.nvgpu.make_tiled_tma_atom_B(
            b_op,
            b_gemm,
            b_smem_layout,
            self.mma_tiler,
            tiled_mma,
            self.cluster_layout_vmnk.shape,
        )
        epi_smem_layout = cute.select(self.c_smem_layout_staged, mode=[0, 1])
        tma_atom_c, tma_tensor_c = cpasync.make_tiled_tma_atom(
            c_tma_op,
            c_gemm,
            epi_smem_layout,
            self.epi_tile,
        )

        # =================================================================
        # Step 7: Launch main kernel
        # =================================================================
        self.kernel(
            tiled_mma,
            tma_atom_a,
            tma_tensor_a,
            tma_atom_b,
            tma_tensor_b,
            tma_atom_c,
            tma_tensor_c,
            a_gemm,
            b_gemm,
            c_gemm,
            offs,
            sched_params,
            workspace.iterator,
            self.cluster_layout_vmnk,
            self.a_smem_layout_staged,
            self.b_smem_layout_staged,
            self.c_smem_layout_staged,
            self.epi_tile,
            scheduler_counter.iterator if cutlass.const_expr(scheduler_counter is not None) else None,
            streaming_signal.iterator if cutlass.const_expr(streaming_signal is not None) else None,
        ).launch(
            grid=grid,
            block=[self.threads_per_cta, 1, 1],
            cluster=(*self.cluster_shape_mn, 1),
            stream=stream,
            min_blocks_per_mp=self.occupancy,
            use_pdl=self.use_pdl,
        )

    # ------------------------------------------------------------------
    # helper_kernel (expert-wise TMA desc init via construct_and_write)
    # ------------------------------------------------------------------

    @cute.kernel
    def helper_kernel(
        self,
        offs: cute.Tensor,
        workspace_ptr,
        tiled_mma: cute.TiledMma,
        cluster_layout_vmnk_shape: cutlass.Constexpr,
        c_ptrs=None,
        c_single_expert=None,
        c_tma_op: cutlass.Constexpr = None,
        epi_smem_layout=None,
        epi_tile=None,
        a_tensor=None,
        b_tensor=None,
        a_tma_op: cutlass.Constexpr = None,
        b_tma_op: cutlass.Constexpr = None,
        a_smem_layout=None,
        b_smem_layout=None,
    ):
        """Build per-expert TMA descriptors and reset the tile counter.

        Builds:
          - A, B when ``input_order == WGradInputOrder.TensorRagged``
          - C    when ``weight_mode == MoEWeightMode.DISCRETE``

        Launched with grid=(expert_cnt, 1, 1) when it builds descriptors, else
        grid=(1, 1, 1). Each block handles one expert. With
        ``atomic_counter_claim``, block 0 also resets the scheduler's tile counter.
        """
        from ..moe_utils import WgradTensormapConstructor

        # use_pdl: the kernel before this one on the stream may still be writing the offsets or the operands.
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()
        if cutlass.const_expr(
            (self.input_order == WGradInputOrder.TensorRagged or self.weight_mode == MoEWeightMode.DISCRETE) and not self.descriptors_prebuilt
        ):
            ctor = WgradTensormapConstructor(
                weight_mode=self.weight_mode,
                tiled_mma=tiled_mma,
                mma_tiler=self.mma_tiler,
                cluster_layout_vmnk_shape=cluster_layout_vmnk_shape,
                offs=offs,
                workspace_ptr=workspace_ptr,
                c_tma_op=c_tma_op,
                epi_smem_layout=epi_smem_layout,
                epi_tile=epi_tile,
                c_ptrs=c_ptrs,
                c_single_expert=c_single_expert,
                expert_cnt=self.expert_cnt,
                input_order=self.input_order,
                a_tma_op=a_tma_op,
                b_tma_op=b_tma_op,
                a_smem_layout=a_smem_layout,
                b_smem_layout=b_smem_layout,
                a_major_mode=self.a_major_mode,
                b_major_mode=self.b_major_mode,
                a_tensor=a_tensor,
                b_tensor=b_tensor,
            )
            expert_idx = cute.arch.block_idx()[0]
            ctor.construct_and_write(expert_idx)
        # A caller's scheduler_counter is never reset here: launches sharing it split one tile list.
        if cutlass.const_expr(self.atomic_counter_claim and not self._caller_counter and not self.descriptors_only):
            if cute.arch.block_idx()[0] == cutlass.Int32(0):
                counter = cute.make_tensor(self._get_sched_counter_ptr(workspace_ptr), cute.make_layout(1))
                counter[0] = cutlass.Int32(0)

    helper_kernel.set_name_prefix("cudnn")

    # ------------------------------------------------------------------
    # kernel (GPU device kernel)
    # ------------------------------------------------------------------

    @cute.kernel
    def kernel(
        self,
        tiled_mma: cute.TiledMma,
        tma_atom_a: cute.CopyAtom,
        mA_mkl: cute.Tensor,
        tma_atom_b: cute.CopyAtom,
        mB_nkl: cute.Tensor,
        tma_atom_c: cute.CopyAtom,
        mC_mnl: cute.Tensor,
        a_gemm: cute.Tensor,
        b_gemm: cute.Tensor,
        c_gemm: cute.Tensor,
        offs: cute.Tensor,
        sched_params: MoESchedulerParams,
        workspace_ptr,
        cluster_layout_vmnk: cute.Layout,
        a_smem_layout_staged: cute.ComposedLayout,
        b_smem_layout_staged: cute.ComposedLayout,
        c_smem_layout_staged: cute.ComposedLayout,
        epi_tile: cute.Tile,
        scheduler_counter_ptr=None,
        streaming_signal_ptr=None,
    ):
        """GPU device kernel for MoE BF16 wgrad with CLC or atomic-counter scheduling."""

        warp_idx = cute.arch.warp_idx()
        warp_idx = cute.arch.make_warp_uniform(warp_idx)
        use_2cta_instrs = cute.size(tiled_mma.thr_id.shape) == 2

        bidx, bidy, bidz = cute.arch.block_idx()
        mma_tile_coord_v = bidx % cute.size(tiled_mma.thr_id.shape)
        is_leader_cta = mma_tile_coord_v == 0
        cta_rank_in_cluster = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
        block_in_cluster_coord_vmnk = cluster_layout_vmnk.get_flat_coord(cta_rank_in_cluster)
        tidx, _, _ = cute.arch.thread_idx()
        if cutlass.const_expr(self._trigger_at_entry):
            cute.arch.griddepcontrol_launch_dependents()

        # =================================================================
        # SharedStorage
        # =================================================================
        SchedulerStorage = MoEPersistentTileScheduler.make_storage_struct(self.num_sched_stages, use_dynamic_sched=True)

        @cute.struct
        class SharedStorage:
            ab_full_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_ab_stage * 2]
            acc_full_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_acc_pipeline_stages * 2]
            scheduler: SchedulerStorage
            tmem_dealloc_mbar_ptr: cutlass.Int64
            tmem_holding_buf: cutlass.Int32

        smem = SmemAllocator()
        storage = smem.allocate(SharedStorage)
        sched_storage = storage.scheduler

        # =================================================================
        # Pipelines
        # =================================================================

        ab_pipeline_producer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread)
        num_tma_producer = self.num_mcast_ctas_a + self.num_mcast_ctas_b - 1
        ab_pipeline_consumer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread, num_tma_producer)
        ab_producer, ab_consumer = pipeline.PipelineTmaUmma.create(
            barrier_storage=storage.ab_full_mbar_ptr.data_ptr(),
            num_stages=self.num_ab_stage,
            producer_group=ab_pipeline_producer_group,
            consumer_group=ab_pipeline_consumer_group,
            tx_count=self.num_tma_load_bytes,
            cta_layout_vmnk=cluster_layout_vmnk,
            defer_sync=True,
        ).make_participants()

        acc_pipeline_producer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread)
        num_acc_consumer_threads = len(self.epilogue_warp_id) * 32 * (2 if use_2cta_instrs else 1)
        acc_pipeline_consumer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread, num_acc_consumer_threads)
        acc_pipeline = pipeline.PipelineUmmaAsync.create(
            barrier_storage=storage.acc_full_mbar_ptr.data_ptr(),
            num_stages=self.num_acc_pipeline_stages,
            producer_group=acc_pipeline_producer_group,
            consumer_group=acc_pipeline_consumer_group,
            cta_layout_vmnk=cluster_layout_vmnk,
            defer_sync=True,
        )

        # Scheduler pipeline (sched warp -> tma/mma/epi warps)
        sched_producer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread, 32)
        num_sched_consumer_threads = 32 * len((self.tma_warp_id, self.mma_warp_id, *self.epilogue_warp_id))
        sched_consumer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread, num_sched_consumer_threads)
        sched_pipeline = pipeline.PipelineAsync.create(
            num_stages=self.num_sched_stages,
            producer_group=sched_producer_group,
            consumer_group=sched_consumer_group,
            barrier_storage=sched_storage.tile_info_mbar.data_ptr(),
            defer_sync=True,
        )

        # TMEM allocator
        tmem_alloc_barrier = pipeline.NamedBarrier(
            barrier_id=self.tmem_alloc_sync_bar_id,
            num_threads=32 * len((self.mma_warp_id, *self.epilogue_warp_id)),
        )
        tmem = TmemAllocator(
            storage.tmem_holding_buf.ptr,
            barrier_for_retrieve=tmem_alloc_barrier,
            allocator_warp_id=self.epilogue_warp_id[0],
            is_two_cta=use_2cta_instrs,
            two_cta_tmem_dealloc_mbar_ptr=storage.tmem_dealloc_mbar_ptr.ptr,
        )

        # Scheduler (2Dx2D: CLC, or the workspace's atomic counter with atomic_counter_claim)
        scheduler = MoEPersistentTileScheduler.create(
            sched_params,
            offs,
            cute.arch.block_idx(),
            cute.arch.grid_dim(),
            counter_ptr=self._claim_counter_ptr(workspace_ptr, scheduler_counter_ptr) if cutlass.const_expr(self.atomic_counter_claim) else None,
            sched_storage=sched_storage,
        )
        scheduler.internal_init()

        # Cluster barrier sync after init
        pipeline_init_arrive(cluster_shape_mn=self.cluster_shape_mn, is_relaxed=True)

        # =================================================================
        # SMEM tensors
        # =================================================================
        sA = smem.allocate_tensor(
            element_type=self.a_dtype,
            layout=a_smem_layout_staged.outer,
            byte_alignment=128,
            swizzle=a_smem_layout_staged.inner,
        )
        sB = smem.allocate_tensor(
            element_type=self.b_dtype,
            layout=b_smem_layout_staged.outer,
            byte_alignment=128,
            swizzle=b_smem_layout_staged.inner,
        )

        acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
        tCtAcc_fake = tiled_mma.make_fragment_C(cute.append(acc_shape, self.num_acc_stage))

        # Scheduler buf tensor for sched_pipeline broadcast
        sched_buf_ptr = sched_storage.sInfo.data_ptr()
        sched_copy_atom = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), cutlass.Int32, num_bits_per_copy=128)
        sched_buf_tensor = cute.make_tensor(
            sched_buf_ptr,
            cute.make_layout((4, self.num_sched_stages), stride=(1, 4)),
        )

        # Build extension
        from ..moe_utils import TensormapWorkspace, WgradTensormapConstructor

        slot_names = WgradTensormapConstructor.slot_names(self.input_order, self.weight_mode)
        desc_workspace = TensormapWorkspace(workspace_ptr, slot_names)
        ext = WgradGemmSchedExtension(
            tensormap_ctor=desc_workspace,
            weight_mode=self.weight_mode,
            input_order=self.input_order,
        )

        # Cluster wait
        pipeline_init_wait(cluster_shape_mn=self.cluster_shape_mn)
        # use_pdl: the setup above touches no global memory; the kernel before this one on the stream (the helper
        # kernel, or the producer of A, B, the offsets, the output or the scheduler_counter) may still be running, so
        # every thread waits for it here. The helper itself waited for the producer, so this covers both.
        # pdl_mode='trigger_then_wait_at_exit' moves this wait to the kernel's end.
        if cutlass.const_expr(self._wait_at_start):
            cute.arch.griddepcontrol_wait()
        if cutlass.const_expr(self._trigger_after_wait):
            cute.arch.griddepcontrol_launch_dependents()

        # =================================================================
        # Scheduler warp (warp 6)
        # =================================================================
        if warp_idx == self.sched_warp_id:
            sched_producer_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.num_sched_stages)

            work_tile_info = scheduler.initial_work_tile_info()

            # atomic_counter_claim: a cluster whose first claim is already past the last tile (more clusters than
            # tiles) publishes only the sentinel. Consumers stop at the first invalid entry they read, so an invalid
            # first entry would leave the sentinel's stage unreleased and producer_tail waiting forever. A CLC grid's
            # first tile is always valid.
            if cutlass.const_expr(not self.atomic_counter_claim):
                sched_pipeline.producer_acquire(sched_producer_state)
                cute.copy(
                    sched_copy_atom,
                    work_tile_info.to_rmem_tensor(),
                    sched_buf_tensor[(None, sched_producer_state.index)],
                )
                cute.arch.fence_proxy("async.shared", space="cta")
                sched_pipeline.producer_commit(sched_producer_state)
                sched_producer_state.advance()

                work_tile_info = scheduler.advance_to_next_work()
            while work_tile_info.is_valid_tile:
                sched_pipeline.producer_acquire(sched_producer_state)
                rmem = work_tile_info.to_rmem_tensor()
                cute.copy(
                    sched_copy_atom,
                    rmem,
                    sched_buf_tensor[(None, sched_producer_state.index)],
                )
                cute.arch.fence_proxy("async.shared", space="cta")
                sched_pipeline.producer_commit(sched_producer_state)
                sched_producer_state.advance()

                work_tile_info = scheduler.advance_to_next_work()

            sched_pipeline.producer_acquire(sched_producer_state)
            sentinel = MoEWorkTileInfo(
                cutlass.Int32(-1),
                cutlass.Int32(0),
                cutlass.Int32(0),
                cutlass.Int32(0),
            )
            rmem = sentinel.to_rmem_tensor()
            cute.copy(
                sched_copy_atom,
                rmem,
                sched_buf_tensor[(None, sched_producer_state.index)],
            )
            cute.arch.fence_proxy("async.shared", space="cta")
            sched_pipeline.producer_commit(sched_producer_state)
            # producer_tail takes the state of the next buffer. Left on the sentinel's state, its first wait reuses the
            # parity the sentinel's acquire passed, which never completes once every consumer has released the sentinel.
            sched_producer_state.advance()
            sched_pipeline.producer_tail(sched_producer_state)

        # =================================================================
        # TMA load warp (warp 5)
        # =================================================================
        if warp_idx == self.tma_warp_id:
            a_full_mcast_mask = None
            b_full_mcast_mask = None
            if cutlass.const_expr(self.is_a_mcast or self.is_b_mcast or use_2cta_instrs):
                a_full_mcast_mask = cpasync.create_tma_multicast_mask(cluster_layout_vmnk, block_in_cluster_coord_vmnk, mcast_mode=2)
                b_full_mcast_mask = cpasync.create_tma_multicast_mask(cluster_layout_vmnk, block_in_cluster_coord_vmnk, mcast_mode=1)

            sched_consumer_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.num_sched_stages)

            sched_pipeline.consumer_wait(sched_consumer_state)
            rmem = cute.make_rmem_tensor((4,), cutlass.Int32)
            cute.copy(
                sched_copy_atom,
                sched_buf_tensor[(None, sched_consumer_state.index)],
                rmem,
            )
            work_tile_info = MoEWorkTileInfo.from_rmem_tensor(rmem)
            cute.arch.fence_acq_rel_cta()
            sched_pipeline.consumer_release(sched_consumer_state)
            sched_consumer_state.advance()

            while work_tile_info.is_valid_tile:
                k_tile_cnt = work_tile_info.k_tile_cnt
                ext.update_expert_info(offs, work_tile_info.expert_idx)

                real_a, desc_ptr_a = ext.get_gmem_tensor(
                    "a",
                    mA_mkl,
                    offs,
                    work_tile_info,
                )
                real_b, desc_ptr_b = ext.get_gmem_tensor(
                    "b",
                    mB_nkl,
                    offs,
                    work_tile_info,
                )

                gA_mkl = cute.local_tile(
                    real_a,
                    cute.slice_(self.mma_tiler, (None, 0, None)),
                    (None, None, None),
                )
                gB_nkl = cute.local_tile(
                    real_b,
                    cute.slice_(self.mma_tiler, (0, None, None)),
                    (None, None, None),
                )

                thr_mma = tiled_mma.get_slice(mma_tile_coord_v)
                tCgA = thr_mma.partition_A(gA_mkl)
                tCgB = thr_mma.partition_B(gB_nkl)

                a_cta_layout = cute.make_layout(cute.slice_(cluster_layout_vmnk, (0, 0, None, 0)).shape)
                tAsA, tAgA = cpasync.tma_partition(
                    tma_atom_a,
                    block_in_cluster_coord_vmnk[2],
                    a_cta_layout,
                    cute.group_modes(sA, 0, 3),
                    cute.group_modes(tCgA, 0, 3),
                )
                b_cta_layout = cute.make_layout(cute.slice_(cluster_layout_vmnk, (0, None, 0, 0)).shape)
                tBsB, tBgB = cpasync.tma_partition(
                    tma_atom_b,
                    block_in_cluster_coord_vmnk[1],
                    b_cta_layout,
                    cute.group_modes(sB, 0, 3),
                    cute.group_modes(tCgB, 0, 3),
                )

                mma_tile_m = work_tile_info.tile_m_idx // cute.size(tiled_mma.thr_id.shape)
                tAgA_slice = tAgA[(None, mma_tile_m, None, 0)]
                tBgB_slice = tBgB[(None, work_tile_info.tile_n_idx, None, 0)]

                if cutlass.const_expr(streaming_signal_ptr is not None):
                    if k_tile_cnt > 0:
                        _wait_rows_ready(streaming_signal_ptr, ext.token_offset, ext.token_offset + ext.tokens_i, self.streaming_signal_rows)

                ab_producer.reset()
                peek_ab_empty_status = ab_producer.try_acquire()

                for k_tile in cutlass.range(0, k_tile_cnt, 1, unroll=1):
                    handle = ab_producer.acquire_and_advance(peek_ab_empty_status)
                    peek_ab_empty_status = cutlass.Boolean(1)
                    if handle.count + 1 < k_tile_cnt:
                        peek_ab_empty_status = ab_producer.try_acquire()
                    cute.copy(
                        tma_atom_a,
                        tAgA_slice[(None, handle.count)],
                        tAsA[(None, handle.index)],
                        tma_bar_ptr=handle.barrier,
                        tma_desc_ptr=desc_ptr_a,
                        mcast_mask=a_full_mcast_mask,
                    )
                    cute.copy(
                        tma_atom_b,
                        tBgB_slice[(None, handle.count)],
                        tBsB[(None, handle.index)],
                        tma_bar_ptr=handle.barrier,
                        tma_desc_ptr=desc_ptr_b,
                        mcast_mask=b_full_mcast_mask,
                    )

                sched_pipeline.consumer_wait(sched_consumer_state)
                rmem = cute.make_rmem_tensor((4,), cutlass.Int32)
                cute.copy(
                    sched_copy_atom,
                    sched_buf_tensor[(None, sched_consumer_state.index)],
                    rmem,
                )
                work_tile_info = MoEWorkTileInfo.from_rmem_tensor(rmem)
                cute.arch.fence_acq_rel_cta()
                sched_pipeline.consumer_release(sched_consumer_state)
                sched_consumer_state.advance()
            # Past its last signal wait: the producer may still need SMs until then, which a dependent grid could take.
            if cutlass.const_expr(self._trigger_after_signal):
                cute.arch.griddepcontrol_launch_dependents()
            ab_producer.tail()

        # =================================================================
        # MMA warp (warp 4)
        # =================================================================
        if warp_idx == self.mma_warp_id:
            tCrA = tiled_mma.make_fragment_A(sA)
            tCrB = tiled_mma.make_fragment_B(sB)

            named_barrier_sync_unaligned(tmem_alloc_barrier.barrier_id, tmem_alloc_barrier.num_threads)
            acc_tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
            tCtAcc_base = cute.make_tensor(acc_tmem_ptr, tCtAcc_fake.layout)

            acc_producer_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, self.num_acc_pipeline_stages)
            sched_consumer_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.num_sched_stages)

            sched_pipeline.consumer_wait(sched_consumer_state)
            rmem = cute.make_rmem_tensor((4,), cutlass.Int32)
            cute.copy(
                sched_copy_atom,
                sched_buf_tensor[(None, sched_consumer_state.index)],
                rmem,
            )
            work_tile_info = MoEWorkTileInfo.from_rmem_tensor(rmem)
            cute.arch.fence_acq_rel_cta()
            sched_pipeline.consumer_release(sched_consumer_state)
            sched_consumer_state.advance()

            while work_tile_info.is_valid_tile:
                k_tile_cnt = work_tile_info.k_tile_cnt
                acc_stage_index = acc_producer_state.index

                if is_leader_cta:
                    tCtAcc = tCtAcc_base[(None, None, None, acc_stage_index)]

                    ab_consumer.reset()
                    peek_ab_full_status = cutlass.Boolean(1)
                    if k_tile_cnt > 0:
                        peek_ab_full_status = ab_consumer.try_wait()
                        acc_pipeline.producer_acquire(acc_producer_state)

                    tiled_mma.set(tcgen05.Field.ACCUMULATE, False)

                    for k_tile in cutlass.range(0, k_tile_cnt, 1, unroll=1):
                        handle = ab_consumer.wait_and_advance(peek_ab_full_status)
                        peek_ab_full_status = cutlass.Boolean(1)
                        if handle.count + 1 < k_tile_cnt:
                            peek_ab_full_status = ab_consumer.try_wait()

                        tiled_mma.set(tcgen05.Field.ACCUMULATE, k_tile != 0)
                        tile_crd = (None, None, None, handle.index)
                        cute.gemm(tiled_mma, tCtAcc, tCrA[tile_crd], tCrB[tile_crd], tCtAcc)
                        handle.release()

                    if k_tile_cnt > 0:
                        acc_pipeline.producer_commit(acc_producer_state)
                if k_tile_cnt > 0:
                    acc_producer_state.advance()

                sched_pipeline.consumer_wait(sched_consumer_state)
                rmem = cute.make_rmem_tensor((4,), cutlass.Int32)
                cute.copy(
                    sched_copy_atom,
                    sched_buf_tensor[(None, sched_consumer_state.index)],
                    rmem,
                )
                work_tile_info = MoEWorkTileInfo.from_rmem_tensor(rmem)
                cute.arch.fence_acq_rel_cta()
                sched_pipeline.consumer_release(sched_consumer_state)
                sched_consumer_state.advance()

            acc_pipeline.producer_tail(acc_producer_state)

        # =================================================================
        # SMEM tensor C (allocated after MMA section)
        # =================================================================
        sC = smem.allocate_tensor(
            element_type=self.c_dtype,
            layout=c_smem_layout_staged.outer,
            byte_alignment=128,
            swizzle=c_smem_layout_staged.inner,
        )

        # =================================================================
        # Epilogue warps (warps 0-3)
        # =================================================================
        if warp_idx < self.mma_warp_id:
            tmem.allocate(self.num_tmem_alloc_cols)
            named_barrier_sync_unaligned(tmem_alloc_barrier.barrier_id, tmem_alloc_barrier.num_threads)
            acc_tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
            tCtAcc_base = cute.make_tensor(acc_tmem_ptr, tCtAcc_fake.layout)

            acc_consumer_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.num_acc_pipeline_stages)
            sched_consumer_state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, self.num_sched_stages)
            c_producer_group = pipeline.CooperativeGroup(
                pipeline.Agent.Thread,
                32 * len(self.epilogue_warp_id),
            )
            c_pipeline = pipeline.PipelineTmaStore.create(num_stages=self.num_c_stage, producer_group=c_producer_group)

            epilog_sync_barrier = pipeline.NamedBarrier(
                barrier_id=self.epilog_sync_bar_id,
                num_threads=32 * len(self.epilogue_warp_id),
            )

            tCtAcc_transformed = transform_partitioned_tensor_layout(tCtAcc_base)

            num_tiles_executed = cutlass.Int32(0)

            sched_pipeline.consumer_wait(sched_consumer_state)
            rmem = cute.make_rmem_tensor((4,), cutlass.Int32)
            cute.copy(
                sched_copy_atom,
                sched_buf_tensor[(None, sched_consumer_state.index)],
                rmem,
            )
            work_tile_info = MoEWorkTileInfo.from_rmem_tensor(rmem)
            cute.arch.fence_acq_rel_cta()
            sched_pipeline.consumer_release(sched_consumer_state)
            sched_consumer_state.advance()

            while work_tile_info.is_valid_tile:
                k_tile_cnt = work_tile_info.k_tile_cnt
                ext.update_expert_info(offs, work_tile_info.expert_idx)

                real_c, desc_ptr_c = ext.get_gmem_tensor(
                    "c",
                    mC_mnl,
                    offs,
                    work_tile_info,
                )

                gC_mnl = cute.local_tile(
                    real_c,
                    cute.slice_(self.mma_tiler, (None, None, 0)),
                    (None, None, None),
                )
                thr_mma = tiled_mma.get_slice(mma_tile_coord_v)
                tCgC = thr_mma.partition_C(gC_mnl)
                tCgC_transformed = transform_partitioned_tensor_layout(tCgC)

                mma_tile_coord_mnl = (
                    work_tile_info.tile_m_idx // cute.size(tiled_mma.thr_id.shape),
                    work_tile_info.tile_n_idx,
                    cutlass.Int32(0),
                )

                tiled_copy_t2r, tTR_tAcc_base_epi, tTR_rAcc = epilogue_tmem_copy_and_partition(
                    self,
                    tidx,
                    tCtAcc_transformed,
                    tCgC_transformed,
                    epi_tile,
                    use_2cta_instrs,
                )
                tTR_rC = cute.make_rmem_tensor(tTR_rAcc.shape, self.c_dtype)
                tiled_copy_r2s, tRS_rC, tRS_sC = epilogue_smem_copy_and_partition(self, tiled_copy_t2r, tTR_rC, tidx, sC)

                tCgC_epi = cute.flat_divide(tCgC_transformed, epi_tile)
                bSG_sC, bSG_gC_partitioned = cpasync.tma_partition(
                    tma_atom_c,
                    0,
                    cute.make_layout(1),
                    cute.group_modes(sC, 0, 2),
                    cute.group_modes(tCgC_epi, 0, 2),
                )
                bSG_gC = bSG_gC_partitioned[(None, None, None, *mma_tile_coord_mnl)]

                acc_stage_index = acc_consumer_state.index
                tTR_tAcc = tTR_tAcc_base_epi[(None, None, None, None, None, acc_stage_index)]

                if k_tile_cnt > 0:
                    acc_pipeline.consumer_wait(acc_consumer_state)

                tTR_tAcc = cute.group_modes(tTR_tAcc, 3, cute.rank(tTR_tAcc))
                bSG_gC = cute.group_modes(bSG_gC, 1, cute.rank(bSG_gC))

                subtile_cnt = cute.size(tTR_tAcc.shape, mode=[3])
                num_prev_subtiles = num_tiles_executed * subtile_cnt

                for subtile_idx in cutlass.range(subtile_cnt):
                    real_subtile_idx = subtile_idx

                    tTR_tAcc_mn = tTR_tAcc[(None, None, None, real_subtile_idx)]
                    if k_tile_cnt > 0:
                        cute.copy(tiled_copy_t2r, tTR_tAcc_mn, tTR_rAcc)

                    acc_vec = cute.zeros_like(tiled_copy_r2s.retile(tTR_rAcc), dtype=tTR_rAcc._dtype)
                    if k_tile_cnt > 0:
                        acc_vec = tiled_copy_r2s.retile(tTR_rAcc).load()
                    acc_vec = acc_vec.to(self.c_dtype)
                    tRS_rC.store(acc_vec)

                    c_buffer = (num_prev_subtiles + subtile_idx) % self.num_c_stage
                    cute.copy(tiled_copy_r2s, tRS_rC, tRS_sC[(None, None, None, c_buffer)])
                    cute.arch.fence_proxy("async.shared", space="cta")
                    named_barrier_sync_unaligned(epilog_sync_barrier.barrier_id, epilog_sync_barrier.num_threads)

                    if warp_idx == self.epilogue_warp_id[0]:
                        cute.copy(
                            tma_atom_c,
                            bSG_sC[(None, c_buffer)],
                            bSG_gC[(None, real_subtile_idx)],
                            tma_desc_ptr=desc_ptr_c,
                        )
                        c_pipeline.producer_commit()
                        c_pipeline.producer_acquire()
                    named_barrier_sync_unaligned(epilog_sync_barrier.barrier_id, epilog_sync_barrier.num_threads)

                if k_tile_cnt > 0:
                    acc_pipeline.consumer_release(acc_consumer_state)
                    acc_consumer_state.advance()
                num_tiles_executed += cutlass.Int32(1)

                sched_pipeline.consumer_wait(sched_consumer_state)
                rmem = cute.make_rmem_tensor((4,), cutlass.Int32)
                cute.copy(
                    sched_copy_atom,
                    sched_buf_tensor[(None, sched_consumer_state.index)],
                    rmem,
                )
                work_tile_info = MoEWorkTileInfo.from_rmem_tensor(rmem)
                cute.arch.fence_acq_rel_cta()
                sched_pipeline.consumer_release(sched_consumer_state)
                sched_consumer_state.advance()

            c_pipeline.producer_tail()

            tmem.relinquish_alloc_permit()
            named_barrier_sync_unaligned(epilog_sync_barrier.barrier_id, epilog_sync_barrier.num_threads)
            tmem.free(acc_tmem_ptr)

        # pdl_mode='trigger_then_wait_at_exit': every thread waits for the grid before this one last, so this grid ends
        # after it.
        if cutlass.const_expr(self._wait_at_exit):
            cute.arch.griddepcontrol_wait()

    kernel.set_name_prefix("cudnn")
