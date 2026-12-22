# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Exported TVM FFI entry for the single-domain Combine–WGrad kernel."""

from typing import NamedTuple

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass.cute.nvgpu import OperandMajorMode
from cutlass.cutlass_dsl import Int32, Int64

from ......api import ImplDesc, KernelClass, ProblemDesc
from ......communication.nvlink_domain.combine_reduce import CombineBuffers
from ......communication.nvlink_domain.symmetric_buffer import SymmetricBufferHost
from .....schedulers.work_id_claim import WorkIdExhaustedSentinel
from .kernel import CombineWgradKernel
from .wgrad_role import WgradOperands, positive_int


class CombineWgradResources(NamedTuple):
    row_bytes: int
    counter_words: int
    aux_words: int
    workspace_bytes: int
    mapper_offset_count: int


class RubinTrainingCombineWgrad(KernelClass):
    """Bind runtime tokens and rank using a scalar mapper ABI for up to eight peers."""

    mapper_offset_count = 8

    @classmethod
    def problem_desc_require(cls):
        return {"num_topk": int, "world": int, "combine_format": str}

    @classmethod
    def impl_desc_require(cls):
        return {"slots": int}

    def __init__(self, problem_desc: ProblemDesc, impl_desc: ImplDesc, *,
                 dw1_problem: ProblemDesc, dw2_problem: ProblemDesc):
        if not isinstance(problem_desc, ProblemDesc) or not isinstance(impl_desc, ImplDesc):
            raise TypeError("Expected ProblemDesc and ImplDesc")
        self._validate_desc_inputs(problem_desc, impl_desc)
        for desc, requirements in ((problem_desc, self.problem_desc_require()), (impl_desc, self.impl_desc_require())):
            for field in desc:
                if field not in requirements:
                    raise ValueError(f"Unknown Combine–WGrad field {field!r}")
        self.world = problem_desc["world"]
        self.num_topk = problem_desc["num_topk"]
        self.combine_format = problem_desc["combine_format"]
        self.slots = impl_desc["slots"]
        if self.world > self.mapper_offset_count:
            raise ValueError("Combine–WGrad export requires 1 to 8 EP ranks")
        self.fused = CombineWgradKernel.from_problems(
            dw1_problem=dw1_problem, dw2_problem=dw2_problem, num_topk=self.num_topk,
            world=self.world, combine_format=self.combine_format, slots=self.slots,
        )
        first, second = self.fused.wgrad.dw1, self.fused.wgrad.dw2
        self.hidden, self.intermediate = first.hidden, second.hidden
        self.experts, self.pool_padding = first.expert_count, first.fix_pad_size
        self.dw1_a_major = first.a_major_mode
        self.quant_kind = first.ab_quant_kind.value
        if self.num_topk > self.world * self.experts:
            raise ValueError("num_topk exceeds the global expert count")

    def name(self):
        return self.fused.name()

    def get_resource_requirements(self):
        return CombineWgradResources(self.fused.push.row_bytes, self.fused.counter_words, self.fused.aux_words,
                                     self.fused.get_workspace_size(), self.mapper_offset_count)

    def validate_launch_geometry(self, *, pool_token_capacity, max_tokens_per_rank):
        positive_int("pool_token_capacity", pool_token_capacity)
        positive_int("max_tokens_per_rank", max_tokens_per_rank)
        if pool_token_capacity % self.pool_padding:
            raise ValueError("pool_token_capacity must be a multiple of fix_pad_size")
        # Reserve terminal work claims by every CTA and push chain.
        push = self.fused.push
        ctas = 4 * self.slots
        terminal = ctas * push.warps * push.plan.chains_per_warp * push.plan.CHUNK_ROWS
        if (max_tokens_per_rank * self.hidden >= 1 << 31 or pool_token_capacity + terminal >= 1 << 31
                or self.fused.wgrad.scheduler.ticket_count + ctas >= WorkIdExhaustedSentinel):
            raise ValueError("Combine–WGrad geometry exceeds the device work counter range")

    def aot_compile(self, *, pool_token_capacity, max_tokens_per_rank, out_path=None):
        """Compile both GEMMs and the scalar peer mapper for a fixed capacity."""
        from cutlass.cute.runtime import make_fake_compact_tensor, make_fake_stream, make_ptr
        from cutlass.cute.typing import AddressSpace

        self.validate_launch_geometry(pool_token_capacity=pool_token_capacity, max_tokens_per_rank=max_tokens_per_rank)
        pool, tmax = pool_token_capacity, max_tokens_per_rank
        req = self.get_resource_requirements()
        u8 = cutlass.Uint8

        def tensor(dtype, shape, order=None, alignment=16):
            return make_fake_compact_tensor(dtype, shape, stride_order=order, assumed_align=alignment)

        def operands(gemm):
            m, n = gemm.hidden, gemm.intermediate
            columns = pool // gemm.ab_sf_vec_size
            a_order = (1, 0) if gemm.a_major_mode == OperandMajorMode.K else (0, 1)
            b_order = (0, 1) if gemm.b_major_mode == OperandMajorMode.K else (1, 0)
            return (
                tensor(gemm.a_dtype, (m, pool), a_order),
                tensor(gemm.b_dtype, (pool, n), b_order),
                tensor(gemm.sf_dtype, ((m + 127) // 128 * 128, columns), (1, 0)),
                tensor(gemm.sf_dtype, ((n + 127) // 128 * 128, columns), (1, 0)),
                tensor(gemm.output_dtype, (self.experts, m, n), (2, 1, 0)),
                tensor(Int32, (self.experts,), alignment=4),
            )

        compiled = cute.compile[cute.EnableTVMFFI(True)](
            self, *operands(self.fused.wgrad.dw1), *operands(self.fused.wgrad.dw2),
            tensor(u8, (pool, req.row_bytes), (1, 0)),
            tensor(Int64, (pool,), alignment=8),
            tensor(Int32, (self.experts,), alignment=4),
            tensor(u8, (tmax, self.num_topk, req.row_bytes), (2, 1, 0)),
            tensor(Int64, (req.counter_words,), alignment=8),
            tensor(Int32, (req.aux_words,), alignment=4),
            tensor(cutlass.BFloat16, (tmax, self.hidden), (1, 0)),
            make_ptr(u8, 128, AddressSpace.gmem, assumed_align=128),
            Int32(0), *(Int64(0) for _ in range(1 + req.mapper_offset_count)), Int32(0),
            make_fake_stream(use_tvm_ffi_env_stream=False),
        )
        if out_path is None:
            return compiled
        compiled.export_to_c(out_path, function_name="combine_wgrad", export_only_tvm_ffi_symbols=True)
        return out_path

    @cute.jit
    def __call__(
        self, a1: cute.Tensor, b1: cute.Tensor, sfa1: cute.Tensor, sfb1: cute.Tensor,
        dw1: cute.Tensor, ends1: cute.Tensor, a2: cute.Tensor, b2: cute.Tensor,
        sfa2: cute.Tensor, sfb2: cute.Tensor, dw2: cute.Tensor, ends2: cute.Tensor,
        rows: cute.Tensor, metadata: cute.Tensor, counts: cute.Tensor, landing: cute.Tensor,
        counter: cute.Tensor, aux: cute.Tensor, dx: cute.Tensor, local: cute.Pointer,
        tokens: Int32, base: Int64, offset0: Int64, offset1: Int64, offset2: Int64, offset3: Int64,
        offset4: Int64, offset5: Int64, offset6: Int64, offset7: Int64, rank: Int32, stream: cuda.CUstream,
    ):
        offsets = (offset0, offset1, offset2, offset3, offset4, offset5, offset6, offset7)
        mapper = SymmetricBufferHost(base, offsets[:self.world], rank, self.world)
        active = cute.make_tensor(dx.iterator, cute.make_layout((tokens, self.hidden), stride=(self.hidden, 1)))
        self.fused(
            WgradOperands(a1, b1, sfa1, sfb1, dw1, ends1),
            WgradOperands(a2, b2, sfa2, sfb2, dw2, ends2),
            CombineBuffers(rows, metadata, counts, landing, counter, aux, active, mapper, rank),
            local, stream,
        )
