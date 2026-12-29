# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:

# 1. Redistributions of source code must retain the above copyright notice, this
# list of conditions and the following disclaimer.

# 2. Redistributions in binary form must reproduce the above copyright notice,
# this list of conditions and the following disclaimer in the documentation
# and/or other materials provided with the distribution.

# 3. Neither the name of the copyright holder nor the names of its
# contributors may be used to endorse or promote products derived from
# this software without specific prior written permission.

# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

"""Dense dGLU on Rubin: Blackwell's dGLU epilogue (moe_dense_gemm_dglu_sm100.DenseDgluEpilogue) on the BF16 sm107 dense
GEMM, and on Blackwell's block-scaled one with SM107's smem (faster than Rubin's MMA-tile-K-128 one on Rubin MXFP8)."""

from cudnn._cutlass_compat import get_smem_capacity_in_bytes

from ...grouped.moe_kernel_helpers import DGLU_ACTIVATIONS
from .moe_blockscaled_dense_gemm_sm100 import BlockScaledMoEDenseGemmKernel
from .moe_dense_gemm_dglu_sm100 import DenseDgluEpilogue
from .moe_dense_gemm_rubin import MoEDenseGemmBf16Kernel

__all__ = ("DGLU_ACTIVATIONS", "MoEDenseGemmDgluBf16Kernel", "BlockScaledMoEDenseGemmDgluKernel")


class MoEDenseGemmDgluBf16Kernel(DenseDgluEpilogue, MoEDenseGemmBf16Kernel):
    """BF16 dense dGLU (epilogue_activation="dswiglu"): a = dY [M, H], b = W2 as [I, H], c = dH [M, 2I],
    preactivation = (act [M, I] or None, H [M, 2I])."""


class BlockScaledMoEDenseGemmDgluKernel(DenseDgluEpilogue, BlockScaledMoEDenseGemmKernel):
    """Block-scaled (MXFP8) dense dGLU (epilogue_activation="dswiglu"): c_ptr = dH [M, 2N], preactivation_ptr =
    (act pointer or None, H pointer). Blackwell's kernel and ctor; its stages sized from SM107's smem."""

    def __init__(self, *arguments, **keywords):
        super().__init__(*arguments, **keywords)
        self.smem_capacity = get_smem_capacity_in_bytes("sm_107")
