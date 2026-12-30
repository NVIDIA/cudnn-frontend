# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""``CombineWgradKernel``: dW1, dW2 and the combine (push + top-k reduce) of the backward in one launch.

The order of a CTA's work follows the cluster shape the hardware gives it (mixed-CGA launch, 2x2 preferred, 2x1
fallback); every CTA ends in the reduce:

* 2x2 CTA: dW1 / dW2 tiles (``wgrad_role``), then the push if rows are left, then the reduce.
* 2x1 CTA: the push (``CombinePushRole``) from the start, then dW1 / dW2 tiles if no 2x2 cluster has started (a started
  one runs every ticket left), then the reduce.

So any mix of cluster shapes, down to 2x1 clusters only, runs all of dW1 / dW2, the push and the reduce. The reduce
starts once every rank's rows have landed (``sync.wait_rows``); the last CTA frees the landing buffer for the peers'
next launch and resets the per-launch counters, so back-to-back launches need no host work. Work is claimed from GMEM
counters (wgrad tickets by cluster leaders, push rows and reduce tokens by any CTA). The push and the reduce reuse the
wgrad SMEM arena after a cluster barrier, and a 2x1 CTA's wgrad reuses the push's (``combine_smem_plan``).
"""
from typing import Dict, Optional

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass.cute.nvgpu import OperandMajorMode
from cutlass.cutlass_dsl import Int32

from ......api import ImplDesc, KernelClass, OptionalRequirement, ProblemDesc, Requirement
from ......communication.nvlink_domain.combine_push.role import CombinePushRole
from ......communication.nvlink_domain.combine_reduce import TopkReduceRole
from ......communication.nvlink_domain.combine_smem_plan import mbarrier_free_span
from ......helpers.ptx_helpers import mbarrier_inval
from ......quant_def import CombineFormat
from .wgrad_role import DualWgradRole, DualWgradScheduler, gemm_views


class CombineWgradKernel(KernelClass):
    """Overlap backward dW1, dW2, and NVLink combine (push + top-k reduce) in one mixed-CGA launch.

    ``ProblemDesc`` fields: ``expert_count`` (total experts across EP; ``expert_count // world_size`` local experts per
    rank), ``hidden_size``, ``intermediate_gateup_size`` (gate||up width = ``2 * intermediate``; dW1 produces
    ``(local_experts, hidden_size, intermediate_gateup_size)`` and dW2 produces
    ``(local_experts, intermediate_gateup_size // 2, hidden_size)``), ``topk``, ``world_size``, ``quant_kind``,
    ``combine_format: CombineFormat``, and optional ``dw1_a_major_mode: OperandMajorMode`` (default
    ``OperandMajorMode.K``; pass ``OperandMajorMode.MN`` for row-major ``col_quant`` inputs).

    ``ImplDesc`` fields: ``token_padding_block`` (per-expert pool padding, a positive multiple of the wgrad K tile) and
    ``launch_cluster_count`` (persistent grid depth in 2x2 clusters). Ring depths and chain counts follow from the SMEM
    span; no tuning knobs."""

    # registers per thread in the push / reduce code, the same in both roles
    shared_body_regs = 152
    # fallback cluster shape = the push CTAs (a 1x1 fallback is not launchable next to 2x2 clusters, CUDA error 912)
    push_cluster_mn = (2, 1)
    aot_symbol_name = "rubin_training_combine_wgrad_aot"

    @classmethod
    def problem_desc_require(cls) -> Dict[str, Requirement]:
        return {
            "expert_count": int,
            "hidden_size": int,
            "intermediate_gateup_size": int,
            "topk": int,
            "world_size": int,
            "quant_kind": str,
            "combine_format": CombineFormat,
            "dw1_a_major_mode": OptionalRequirement(OperandMajorMode),
        }

    @classmethod
    def impl_desc_require(cls) -> Dict[str, Requirement]:
        return {
            "token_padding_block": int,
            "launch_cluster_count": int,
        }

    @classmethod
    def implementation_error(cls, problem_desc: ProblemDesc, impl_desc: ImplDesc) -> Optional[str]:
        """Host-only feasibility check using the exact constructor's validation."""
        try:
            cls(problem_desc, impl_desc)
        except (TypeError, ValueError, KeyError, NotImplementedError) as error:
            return f"{type(error).__name__}: {error}"
        return None

    @classmethod
    def can_implement(cls, problem_desc: ProblemDesc, impl_desc: ImplDesc) -> bool:
        return cls.implementation_error(problem_desc, impl_desc) is None

    def __init__(self, problem_desc: ProblemDesc, impl_desc: ImplDesc) -> None:
        self._validate_desc_inputs(problem_desc, impl_desc)

        self.expert_count = problem_desc["expert_count"]
        self.hidden_size = problem_desc["hidden_size"]
        self.intermediate_gateup_size = problem_desc["intermediate_gateup_size"]
        self.topk = problem_desc["topk"]
        self.world_size = problem_desc["world_size"]
        self.quant_kind = problem_desc["quant_kind"]
        self.combine_format = problem_desc["combine_format"]
        self.dw1_a_major_mode = problem_desc.get("dw1_a_major_mode", OperandMajorMode.K)

        self.token_padding_block = impl_desc["token_padding_block"]
        self.launch_cluster_count = impl_desc["launch_cluster_count"]

        for field_name in (
            "expert_count",
            "hidden_size",
            "intermediate_gateup_size",
            "topk",
            "world_size",
            "token_padding_block",
            "launch_cluster_count",
        ):
            value = getattr(self, field_name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{field_name} must be a positive int, got {value!r}.")
        if self.expert_count % self.world_size != 0:
            raise ValueError(
                f"expert_count ({self.expert_count}) must be divisible by world_size ({self.world_size})."
            )
        if self.intermediate_gateup_size % 2 != 0:
            raise ValueError(
                f"intermediate_gateup_size ({self.intermediate_gateup_size}) must be even (2 * intermediate)."
            )
        if self.topk > self.expert_count:
            raise ValueError(f"topk ({self.topk}) must be <= expert_count ({self.expert_count}).")
        if self.launch_cluster_count > 65535:
            raise ValueError(f"launch_cluster_count ({self.launch_cluster_count}) must be <= 65535.")
        if self.dw1_a_major_mode not in (OperandMajorMode.K, OperandMajorMode.MN):
            raise ValueError(f"dw1_a_major_mode must be OperandMajorMode.K or MN, got {self.dw1_a_major_mode!r}.")

        self.num_experts_per_rank = self.expert_count // self.world_size
        self.intermediate_downproj_size = self.intermediate_gateup_size // 2
        self.slots = self.launch_cluster_count

        self.wgrad = DualWgradRole(
            experts=self.num_experts_per_rank,
            hidden=self.hidden_size,
            intermediate=self.intermediate_downproj_size,
            quant_kind=self.quant_kind,
            pool_padding=self.token_padding_block,
            slots=self.launch_cluster_count,
            dw1_a_major_mode=self.dw1_a_major_mode,
        )
        k_tile = self.wgrad.mma_tiler_mnk[2]
        if self.token_padding_block % k_tile:
            raise ValueError(
                f"token_padding_block {self.token_padding_block} must be a positive multiple of the wgrad K tile "
                f"{k_tile}"
            )
        self.threads_per_cta = self.wgrad.threads_per_cta
        lo, hi = mbarrier_free_span(self.wgrad.smem_workspace)
        self.span_offset = lo
        self.push = CombinePushRole(
            self.hidden_size,
            self.topk,
            self.world_size,
            str(self.combine_format),
            warps=self.threads_per_cta // 32,
            span_bytes=hi - lo,
            experts=self.num_experts_per_rank,
            pad=self.token_padding_block,
            free_release="after_reads",
            extra_aux_words=1,
        )
        self.sync = self.push.sync   # aux extra word 0: the reduce's token cursor
        self.counter_words, self.aux_words = self.sync.counter_words, self.sync.aux_words
        # the reduce ring reuses the push ring's bytes (the push mbarriers / destination slots stay untouched)
        self.reduce = TopkReduceRole(
            self.hidden_size,
            self.topk,
            self.combine_format,
            row_bytes=self.push.row_bytes,
            data_bytes=self.push.data_bytes,
            span_bytes=hi - lo - self.push.plan.ring_off,
        )

    def name(self) -> str:
        p = self.push.plan
        return (
            f"combine_wgrad_ep{self.world_size}_topk{self.topk}_combine{self.combine_format}_"
            f"s{self.launch_cluster_count}_p{self.push_cluster_mn[0]}x{self.push_cluster_mn[1]}_"
            f"c{p.chains_per_warp}r{p.stages}_rs{self.reduce.stages}_"
            + self.wgrad.name()
        )

    def describe(self) -> str:
        cm, cn = self.wgrad.cluster_shape_mn
        sched = self.wgrad.scheduler
        return (f"overlap: wgrad {cm}x{cn} clusters, "
                f"push fallback {self.push_cluster_mn[0]}x{self.push_cluster_mn[1]}, "
                f"grid {sched.get_grid_shape()} ({self.threads_per_cta} threads), tickets "
                f"{sched.t1}+{sched.ticket_count - sched.t1}; {self.push.describe()} at SMEM offset {self.span_offset}; "
                f"{self.reduce.describe()}")

    def get_workspace_size(self) -> int:
        return max(self.wgrad.device_workspace.total_bytes("local"), 128)

    @property
    def require_zero_workspace_leading_bytes(self) -> int:
        return self.wgrad.device_workspace.zero_on_allocate_bytes("local")

    def aot_compile(self, out_path: Optional[str] = None, **_compile_kwargs):
        """Compile a dynamic-token TVM-FFI callable and optionally export it."""
        from cutlass.cute.runtime import make_fake_compact_tensor, make_fake_stream, make_ptr
        from cutlass.cute.typing import AddressSpace, sym_int64
        from cutlass.cutlass_dsl import Int64

        from ......communication.nvlink_domain.symmetric_buffer import SymmetricBufferHost

        def fake_tensor(dtype, shape, stride_order, alignment):
            return make_fake_compact_tensor(dtype, shape, stride_order=stride_order, assumed_align=alignment)

        def wgrad_fake_operands(wgrad_kernel, prefix: str):
            dynamic_tokens = sym_int64(divisibility=wgrad_kernel.fix_pad_size)
            dynamic_scale_columns = dynamic_tokens // wgrad_kernel.ab_sf_vec_size
            hidden = int(wgrad_kernel.hidden)
            intermediate = int(wgrad_kernel.intermediate)
            hidden_padded = (hidden + 127) // 128 * 128
            intermediate_padded = (intermediate + 127) // 128 * 128
            mat_a_order = (1, 0) if wgrad_kernel.a_major_mode == OperandMajorMode.K else (0, 1)
            mat_b_order = (0, 1) if wgrad_kernel.b_major_mode == OperandMajorMode.K else (1, 0)
            output_order = (2, 1, 0) if wgrad_kernel.output_layout.is_n_major_c() else (2, 0, 1)
            return {
                f"{prefix}_mat_a": fake_tensor(wgrad_kernel.a_dtype, (hidden, dynamic_tokens), mat_a_order, 16),
                f"{prefix}_mat_b": fake_tensor(wgrad_kernel.b_dtype, (dynamic_tokens, intermediate), mat_b_order, 16),
                f"{prefix}_scale_a": fake_tensor(
                    wgrad_kernel.sf_dtype, (hidden_padded, dynamic_scale_columns), (1, 0), 16
                ),
                f"{prefix}_scale_b": fake_tensor(
                    wgrad_kernel.sf_dtype, (intermediate_padded, dynamic_scale_columns), (1, 0), 16
                ),
                f"{prefix}_output": fake_tensor(
                    wgrad_kernel.output_dtype,
                    (wgrad_kernel.expert_count, hidden, intermediate),
                    output_order,
                    16,
                ),
                f"{prefix}_expert_token_prefix_sum": fake_tensor(
                    cutlass.Int32, (wgrad_kernel.expert_count,), (0,), 4
                ),
            }

        fake_arguments = {
            **wgrad_fake_operands(self.wgrad.dw1, "dw1"),
            **wgrad_fake_operands(self.wgrad.dw2, "dw2"),
            "src_pool": fake_tensor(cutlass.Uint8, (sym_int64(divisibility=1), self.push.row_bytes), (1, 0), 16),
            "metadata": fake_tensor(cutlass.Int64, (sym_int64(divisibility=1),), (0,), 8),
            "counts": fake_tensor(cutlass.Int32, (self.num_experts_per_rank,), (0,), 4),
            "landing": fake_tensor(
                cutlass.Uint8,
                (sym_int64(divisibility=1), self.topk, self.push.row_bytes),
                (2, 1, 0),
                16,
            ),
            "counter": fake_tensor(cutlass.Int64, (self.counter_words,), (0,), 8),
            "aux": fake_tensor(cutlass.Int32, (self.aux_words,), (0,), 16),
            "output": fake_tensor(cutlass.BFloat16, (sym_int64(divisibility=1), self.hidden_size), (1, 0), 16),
            "local_workspace": make_ptr(cutlass.Uint8, 0, AddressSpace.gmem, assumed_align=128),
            "peer_rank_ptr_mapper_host": SymmetricBufferHost(
                base_address=Int64(0),
                offsets=tuple(Int64(0) for _ in range(self.world_size)),
                rank=Int32(0),
                max_ranks=self.world_size,
            ),
            "stream": make_fake_stream(),
        }

        compiled = cute.compile[cute.EnableTVMFFI(True)](self, **fake_arguments)
        if out_path is None:
            return compiled
        compiled.export_to_c(out_path, function_name=self.aot_symbol_name, export_only_tvm_ffi_symbols=True)
        return out_path

    @classmethod
    def load_compiled(cls, path: str):
        from cutlass.cute.runtime import load_module

        return load_module(path, enable_tvm_ffi=True)[cls.aot_symbol_name]

    @cute.jit
    def __call__(
        self,
        dw1_mat_a: cute.Tensor,
        dw1_mat_b: cute.Tensor,
        dw1_scale_a: cute.Tensor,
        dw1_scale_b: cute.Tensor,
        dw1_output: cute.Tensor,
        dw1_expert_token_prefix_sum: cute.Tensor,
        dw2_mat_a: cute.Tensor,
        dw2_mat_b: cute.Tensor,
        dw2_scale_a: cute.Tensor,
        dw2_scale_b: cute.Tensor,
        dw2_output: cute.Tensor,
        dw2_expert_token_prefix_sum: cute.Tensor,
        src_pool: cute.Tensor,
        metadata: cute.Tensor,
        counts: cute.Tensor,
        landing: cute.Tensor,
        counter: cute.Tensor,
        aux: cute.Tensor,
        output: cute.Tensor,
        local_workspace: cute.Pointer,
        peer_rank_ptr_mapper_host,
        stream: cuda.CUstream,
    ) -> None:
        self.push.validate_src_pool(src_pool)
        v1 = gemm_views(self.wgrad.dw1, dw1_mat_a, dw1_mat_b, dw1_scale_a, dw1_scale_b, dw1_output)
        v2 = gemm_views(self.wgrad.dw2, dw2_mat_a, dw2_mat_b, dw2_scale_a, dw2_scale_b, dw2_output)
        v1f = gemm_views(self.wgrad.dw1f, dw1_mat_a, dw1_mat_b, dw1_scale_a, dw1_scale_b, dw1_output)   # 2x1-cluster TMA atoms
        v2f = gemm_views(self.wgrad.dw2f, dw2_mat_a, dw2_mat_b, dw2_scale_a, dw2_scale_b, dw2_output)
        mapper = peer_rank_ptr_mapper_host.make_device_object()
        my_rank = peer_rank_ptr_mapper_host.rank
        output_view = cute.make_tensor(
            output.iterator,
            cute.make_layout((output.shape[0], self.reduce.hidden), stride=output.stride),
        )
        kernel = self._kernel(
            *v1,
            dw1_expert_token_prefix_sum,
            *v2,
            dw2_expert_token_prefix_sum,
            *v1f,
            *v2f,
            local_workspace,
            src_pool,
            metadata,
            counts,
            landing,
            counter,
            aux,
            output_view,
            mapper,
            my_rank,
        )
        kernel.launch(
            grid=self.wgrad.scheduler.get_grid_shape(), block=(self.threads_per_cta, 1, 1),
            cluster=(*self.wgrad.cluster_shape_mn, 1), fallback_cluster=(*self.push_cluster_mn, 1), stream=stream,
            min_blocks_per_mp=self.wgrad.occupancy,
        )

    @cute.kernel
    def _kernel(
        self,
        ta1, aa1, tb1, ab1, tsfa1, asfa1, tsfb1, asfb1, tma_c_atom1, tma_c_tensor1, real1, real_c1, offs1,
        ta2, aa2, tb2, ab2, tsfa2, asfa2, tsfb2, asfb2, tma_c_atom2, tma_c_tensor2, real2, real_c2, offs2,
        fa1, fea1, fb1, feb1, fsfa1, fesfa1, fsfb1, fesfb1, f_c_atom1, f_c_tensor1, freal1, freal_c1,
        fa2, fea2, fb2, feb2, fsfa2, fesfa2, fsfb2, fesfb2, f_c_atom2, f_c_tensor2, freal2, freal_c2,
        local_workspace: cute.Pointer, src_pool: cute.Tensor, metadata: cute.Tensor, counts: cute.Tensor,
        landing: cute.Tensor, counter: cute.Tensor, aux: cute.Tensor, output: cute.Tensor, mapper, my_rank: Int32,
    ):
        smem_base = self.wgrad.prologue(local_workspace)
        thread_idx, _, _ = cute.arch.thread_idx()
        warp_idx = cute.arch.make_warp_uniform(thread_idx // 32)
        cm, cn = self.wgrad.cluster_shape_mn
        # role by cluster shape, set once (a reassigned flag would stay live through the hot loops)
        active_m, active_n, _ = cute.arch.block_in_cluster_dim()
        is_wgrad_cta = (active_m * active_n) == Int32(cm * cn)
        span = cute.make_ptr(cutlass.Uint8, smem_base.toint() + self.span_offset, smem_base.memspace,
                             assumed_align=128)

        run_wgrad = is_wgrad_cta
        if not is_wgrad_cta:
            if cutlass.const_expr(self.wgrad.epilogue_register_staging):
                cute.arch.warpgroup_reg_dealloc(self.shared_body_regs)
            self.push.run(span, thread_idx, src_pool, metadata, counts, landing, counter, aux, mapper)
            run_wgrad = self.fallback_joins_wgrad(span, thread_idx, counter, aux)
        if run_wgrad:
            self.wgrad.run_wgrad(
                (ta1, aa1, tb1, ab1, tsfa1, asfa1, tsfb1, asfb1, tma_c_atom1, tma_c_tensor1, real1, real_c1), offs1,
                (ta2, aa2, tb2, ab2, tsfa2, asfa2, tsfb2, asfb2, tma_c_atom2, tma_c_tensor2, real2, real_c2), offs2,
                (fa1, fea1, fb1, feb1, fsfa1, fesfa1, fsfb1, fesfb1, f_c_atom1, f_c_tensor1, freal1, freal_c1),
                (fa2, fea2, fb2, feb2, fsfa2, fesfa2, fsfb2, fesfb2, f_c_atom2, f_c_tensor2, freal2, freal_c2),
                smem_base, thread_idx, warp_idx, not is_wgrad_cta,
            )
            # the wgrad loops end in lane-divergent code; setmaxnreg and the cluster barrier are .aligned
            cute.arch.sync_warp()
            # one register budget for the shared code: releases, cluster barrier, then increases (setmaxnreg order)
            if cutlass.const_expr(self.wgrad.epilogue_register_staging):
                if warp_idx < len(self.wgrad.epilogue_warp_ids):
                    cute.arch.warpgroup_reg_dealloc(self.shared_body_regs)
            # the whole cluster is done with the SMEM arena before the push / reduce reuses it
            cute.arch.cluster_arrive()
            cute.arch.cluster_wait()
            if cutlass.const_expr(self.wgrad.epilogue_register_staging):
                if warp_idx >= len(self.wgrad.epilogue_warp_ids):
                    cute.arch.warpgroup_reg_alloc(self.shared_body_regs)
            cute.arch.fence_proxy("async.shared", space="cta")

        # a 2x2 CTA joins the push only if rows are still unclaimed (a 2x1 CTA has pushed until none were left)
        push_left = Int32(0)
        if is_wgrad_cta:
            push_left = self.push_rows_left(span, warp_idx, thread_idx, counts, aux)
        if push_left != Int32(0):
            self.push.run(span, thread_idx, src_pool, metadata, counts, landing, counter, aux, mapper)
        # reduce once every rank's rows have landed here (a 2x1 CTA waited in ``fallback_joins_wgrad``)
        if is_wgrad_cta:
            if thread_idx == Int32(0):
                self.sync.wait_rows(counter, aux)    # thread 0 is the reduce's only TMA issuer
        cute.arch.sync_threads()
        reduce_region = cute.make_ptr(cutlass.Uint8, span.toint() + self.push.plan.ring_off, span.memspace,
                                      assumed_align=128)
        # after its last landing read a CTA reports; the last one frees the landing for the peers' next launch
        self.reduce.run(reduce_region, thread_idx, self.threads_per_cta, self.sync.extra_ptr(aux, 0), landing,
                        output, lambda: self.arrive_done_and_reset(aux),
                        lambda: self.sync.release_landing_free_last(counter, aux, mapper, my_rank))

    @cute.jit
    def fallback_joins_wgrad(self, span, thread_idx, counter: cute.Tensor, aux: cute.Tensor):
        """Every thread of a 2x1 CTA after its push: whether to run wgrad tickets. One decision per launch, taken by the
        first 2x1 CTA to decide (CAS on a GMEM word, reset by ``end_launch``) and read by all, so the two CTAs of a
        cluster agree with no cluster barrier: run them only if no 2x2 cluster has started. A started 2x2 cluster
        claims tickets until none are left. The 2x1 clusters can then proceed directly to reduction,
        since a WGrad ticket cannot be split and would delay the reduction. Thread 0 reads the decision
        before waiting for every rank's rows, hiding the read latency in that wait. Before joining WGrad,
        the push invalidates its mbarriers and fences its generic SMEM writes against async-proxy loads."""
        plan = self.push.plan
        slots: cutlass.Constexpr[int] = plan.chains * plan.stages
        threads: cutlass.Constexpr[int] = self.threads_per_cta
        # chain 0's first destination slot, free once its chain (thread 0's) is done; the reduce does not touch it
        flag = cute.make_ptr(Int32, span.toint() + plan.dst_off, span.memspace, assumed_align=8)
        if thread_idx == Int32(0):
            mode_ptr = self.wgrad.device_workspace.ptr(DualWgradScheduler.fallback_mode_region)
            mode = cute.arch.load(mode_ptr, Int32, sem="relaxed", scope="gpu")
            started = cute.arch.load(self.wgrad.device_workspace.ptr(DualWgradScheduler.started_region), Int32,
                                     sem="relaxed", scope="gpu")
            self.sync.wait_rows(counter, aux)
            if mode == Int32(0):
                want = Int32(DualWgradScheduler.FALLBACK_SKIPS)
                if started == Int32(0):
                    want = Int32(DualWgradScheduler.FALLBACK_JOINS)
                prev = cute.arch.atomic_cas(mode_ptr, cmp=Int32(0), val=want, sem="relaxed", scope="gpu")
                mode = want
                if prev != Int32(0):
                    mode = prev
            cute.arch.store(flag, mode)
        cute.arch.sync_threads()   # also: every chain of the CTA is drained (``push.run`` returns after its writes)
        joins = cute.arch.load(flag, Int32) == Int32(DualWgradScheduler.FALLBACK_JOINS)
        if joins:
            for i in cutlass.range_constexpr(-(-slots // threads)):
                slot = thread_idx + Int32(i * threads)
                if slot < Int32(slots):
                    mbarrier_inval(cute.make_ptr(cutlass.Int64, span.toint() + plan.mbar_off + Int32(8) * slot,
                                                 span.memspace, assumed_align=8))
            cute.arch.fence_proxy("async.shared", space="cta")
        return joins

    @cute.jit
    def push_rows_left(self, span, warp_idx, thread_idx, counts: cute.Tensor, aux: cute.Tensor) -> Int32:
        """1 if the push still has unclaimed rows, or this rank has no rows (the push then only releases them: with no
        2x1 CTA on this rank nobody else would), else 0. Warp 0 computes it and shares it through one SMEM word in the
        push ring, unused until the next CTA barrier."""
        experts: cutlass.Constexpr[int] = self.push.experts
        flag = cute.make_ptr(Int32, span.toint() + self.push.plan.ring_off, span.memspace, assumed_align=4)
        if warp_idx == Int32(0):
            lane = thread_idx % Int32(32)
            claimed = Int32(0)
            if lane == Int32(0):   # issued first: its latency overlaps the count loads
                claimed = cute.arch.load(self.sync.work_ptr(aux), Int32, sem="relaxed", scope="gpu")
            rows = Int32(0)
            for blk in cutlass.range_constexpr(-(-experts // 32)):
                e = lane + Int32(32 * blk)
                if e < Int32(experts):
                    rows = rows + counts[e]
            for step in cutlass.range_constexpr(5):
                rows = rows + Int32(cute.arch.shuffle_sync_bfly(rows, offset=16 >> step))
            if lane == Int32(0):
                cute.arch.store(flag, Int32((claimed < rows) | (rows == Int32(0))))
        cute.arch.sync_threads()
        return cute.arch.make_warp_uniform(cute.arch.load(flag, Int32))

    @cute.jit
    def arrive_done_and_reset(self, aux: cute.Tensor) -> None:
        """Thread 0, right after the CTA's last counter atomic. The grid's last CTA resets the per-launch counters;
        what a CTA still does after its arrive (in-flight reduce tokens) touches no reset word."""
        if self.sync.arrive_done(aux):
            self.wgrad.device_workspace.reset_tail(Int32(0), 1)   # the wgrad ticket, started-cluster and 2x1 mode words
            self.sync.end_launch(aux)


__all__ = ["CombineWgradKernel"]
