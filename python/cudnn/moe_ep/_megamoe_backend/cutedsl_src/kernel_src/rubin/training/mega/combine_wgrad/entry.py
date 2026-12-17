# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Exported TVM FFI entry for the single-domain Combine–WGrad kernel."""

import cuda.bindings.driver as cuda
import cutlass.cute as cute
from cutlass.cute.nvgpu import OperandMajorMode
from cutlass.cutlass_dsl import Int32, Int64

from ......api import KernelClass
from ......communication.nvlink_domain.combine_reduce import CombineBuffers
from ......communication.nvlink_domain.symmetric_buffer import SymmetricBufferHost
from .kernel import CombineWgradKernel
from .wgrad_role import WgradOperands


class RubinTrainingCombineWgrad(KernelClass):
    """Bind runtime tokens and rank using a scalar mapper ABI for up to eight peers."""

    mapper_offset_count = 8

    @classmethod
    def problem_desc_require(cls):
        return {}

    @classmethod
    def impl_desc_require(cls):
        return {}

    def __init__(self, *, experts: int, hidden: int, intermediate: int, num_topk: int, world: int,
                 quant_kind: str, combine_format: str, pool_padding: int, slots: int,
                 dw1_a_major_mode: OperandMajorMode = OperandMajorMode.K):
        if not 1 <= world <= self.mapper_offset_count:
            raise ValueError("Combine–WGrad export requires 1 to 8 EP ranks")
        self.world = world
        self.hidden = hidden
        self.fused = CombineWgradKernel(
            experts=experts, hidden=hidden, intermediate=intermediate, num_topk=num_topk, world=world,
            quant_kind=quant_kind, combine_format=combine_format, pool_padding=pool_padding, slots=slots,
            dw1_a_major_mode=dw1_a_major_mode,
        )

    def name(self):
        return self.fused.name()

    def aot_compile(self, *signature):
        return cute.compile[cute.EnableTVMFFI(True)](self, *signature)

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
