# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""NVFP4 ``x @ W`` on SM120 with warp-scoped ``mma.sync`` and a TMA ring.

Each output element is one FP32 register accumulator over its K range in ascending K order; a split class
(``chunks > 1``) writes one FP32 partial per chunk into a workspace and ``reduce_partials`` folds them in
chunk order, applying the optional ``alpha`` in the fold. An unsplit class applies ``alpha`` and converts
in the kernel epilogue.
"""

from dataclasses import dataclass

import cuda.bindings.driver as cuda
import cutlass
import cutlass.utils.blockscaled_layout as blockscaled_utils
from cutlass import (
    BFloat16,
    Float4E2M1FN,
    Float8E4M3FN,
    Float16,
    Float32,
    Int32,
    Int64,
    cute,
)

from cudnn._cutlass_compat import AddressSpace, LayoutEnum
from cudnn.frost.compiled_cache import compile_cached
from cudnn.frost.device import device_context
from cudnn.frost.pdl import graph_pdl_default

from .._fixup import reduce_partials
from .._quantized.scheduler import SchedParams
from .blockscaled_gemm import (
    _nvfp4_sm120_kernel,
    ab_smem_layouts,
    load_atoms,
    make_fold_tiled_mma,
    sf_smem_layouts,
)
from .schedule import PIPE_THREADS, SF_VEC, STEP_K, TILE_M, TILE_N, _validate_geometry

OUT_DTYPES = {"bf16": BFloat16, "f16": Float16}


class _Gemm120:
    def __init__(self, chunks, out_fmt, has_alpha, ab_stage, max_active_ctas, pdl):
        self.chunks = chunks
        self.out_dtype = OUT_DTYPES[out_fmt]
        self.has_alpha = has_alpha
        self.ab_stage = ab_stage
        self.max_active_ctas = max_active_ctas
        self.pdl = pdl
        self.workspace = chunks > 1

    @cute.jit
    def __call__(
        self,
        a_addr: Int64,
        b_addr: Int64,
        out_addr: Int64,
        sa_addr: Int64,
        sb_addr: Int64,
        alpha_addr: Int64,
        ws_addr: Int64,
        m: Int32,
        n: Int32,
        k: Int32,
        lda: Int64,
        release_mask: Int32,
        stream: cuda.CUstream,
    ):
        n = cute.assume(n, divby=8)
        lda_assumed = cute.assume(lda, divby=32)
        a = cute.make_tensor(
            cute.make_ptr(Float4E2M1FN, a_addr, AddressSpace.gmem, assumed_align=16),
            cute.make_layout((m, k), stride=(lda_assumed, 1)),
        )
        b = cute.make_tensor(
            cute.make_ptr(Float4E2M1FN, b_addr, AddressSpace.gmem, assumed_align=16),
            cute.make_layout((n, k), stride=(k, 1)),
        )
        sfa = cute.make_tensor(
            cute.make_ptr(Float8E4M3FN, sa_addr, AddressSpace.gmem, assumed_align=16),
            cute.make_layout((1,)),
        )
        sfb = cute.make_tensor(
            cute.make_ptr(Float8E4M3FN, sb_addr, AddressSpace.gmem, assumed_align=16),
            cute.make_layout((1,)),
        )
        m64 = Int64(m)
        n64 = Int64(n)
        k64 = Int64(k)
        rows_pad_a = Int32(((m64 + TILE_M - 1) // TILE_M) * TILE_M)
        rows_pad_b = Int32(((n64 + TILE_N - 1) // TILE_N) * TILE_N)
        k_pad = Int32(((k64 + STEP_K - 1) // STEP_K) * STEP_K)
        sfa_t = cute.make_tensor(sfa.iterator, blockscaled_utils.tile_atom_to_shape_SF((rows_pad_a, k_pad, 1), SF_VEC))
        sfb_t = cute.make_tensor(sfb.iterator, blockscaled_utils.tile_atom_to_shape_SF((rows_pad_b, k_pad, 1), SF_VEC))
        if cutlass.const_expr(self.has_alpha):
            alpha = cute.make_tensor(
                cute.make_ptr(Float32, alpha_addr, AddressSpace.gmem, assumed_align=4),
                cute.make_layout((1,)),
            )
        else:
            alpha = None
        n_stride = cute.assume(n64, divby=8)
        if cutlass.const_expr(self.workspace):
            ws = cute.make_tensor(
                cute.make_ptr(Float32, ws_addr, AddressSpace.gmem, assumed_align=16),
                cute.make_layout((m, n, self.chunks), stride=(n_stride, 1, m64 * n_stride)),
            )
        else:
            ws = None
        if cutlass.const_expr(not self.workspace):
            out_2d = cute.make_tensor(
                cute.make_ptr(self.out_dtype, out_addr, AddressSpace.gmem, assumed_align=16),
                cute.make_layout((m, n), stride=(n_stride, 1)),
            )
        else:
            out_2d = None
        tiled_mma = make_fold_tiled_mma()
        a_smem_layout_staged, b_smem_layout_staged = ab_smem_layouts(LayoutEnum.from_tensor(a), LayoutEnum.from_tensor(b), self.ab_stage)
        sfa_smem_layout_staged, sfb_smem_layout_staged = sf_smem_layouts(tiled_mma, self.ab_stage)
        (
            tma_atom_a,
            tma_tensor_a,
            tma_atom_b,
            tma_tensor_b,
            tma_atom_sfa,
            tma_tensor_sfa,
            tma_atom_sfb,
            tma_tensor_sfb,
        ) = load_atoms(
            a,
            b,
            sfa_t,
            sfb_t,
            a_smem_layout_staged,
            b_smem_layout_staged,
            sfa_smem_layout_staged,
            sfb_smem_layout_staged,
        )
        tiles_m = Int32((m64 + TILE_M - 1) // TILE_M)
        tiles_n = Int32((n64 + TILE_N - 1) // TILE_N)
        l_mode = self.chunks if self.workspace else 1
        sched_params = SchedParams((tiles_m, tiles_n, l_mode), (1, 1), 1, True)
        grid = sched_params.grid_shape(self.max_active_ctas)
        _nvfp4_sm120_kernel(
            tma_atom_a,
            tma_tensor_a,
            tma_atom_b,
            tma_tensor_b,
            tma_atom_sfa,
            tma_tensor_sfa,
            tma_atom_sfb,
            tma_tensor_sfb,
            out_2d,
            ws,
            alpha,
            tiled_mma,
            a_smem_layout_staged,
            b_smem_layout_staged,
            sfa_smem_layout_staged,
            sfb_smem_layout_staged,
            sched_params,
            m,
            n,
            k,
            self.chunks,
            self.workspace,
            self.has_alpha,
            self.out_dtype,
            self.ab_stage,
            self.pdl,
            release_mask,
        ).launch(grid=grid, block=[PIPE_THREADS, 1, 1], stream=stream, use_pdl=self.pdl)
        if cutlass.const_expr(self.workspace):
            out_3d = cute.make_tensor(
                cute.make_ptr(self.out_dtype, out_addr, AddressSpace.gmem, assumed_align=16),
                cute.make_layout((m, n, 1), stride=(n_stride, 1, 0)),
            )
            reduce_partials(self.chunks, ws, out_3d, alpha, None, None, stream, pdl=self.pdl)


@dataclass(frozen=True)
class Compiled:
    launch: object
    args: tuple
    workspace_bytes: int

    def execute(self, a, b, out, sa, sb, alpha, workspace, stream):
        self.launch(a, b, out, sa, sb, alpha or 0, workspace or 0, *self.args, cuda.CUstream(stream))


def build(
    m: int,
    n: int,
    k: int,
    lda: int,
    chunks: int,
    ab_stage: int,
    max_active_ctas: int,
    device: int,
    out_fmt: str = "bf16",
    has_alpha: bool = True,
) -> Compiled:
    workspace_bytes = _validate_geometry(m, n, k, chunks, max_active_ctas, lda=lda, ab_stage=ab_stage)
    pdl = chunks > 1 and graph_pdl_default()
    gemm = _Gemm120(chunks, out_fmt, has_alpha, ab_stage, max_active_ctas, pdl)
    with device_context(device):
        launch = compile_cached(
            gemm,
            *([Int64(0)] * 7),
            Int32(0),
            Int32(0),
            Int32(0),
            Int64(0),
            Int32(0),
            cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=False),
            cache_key=f"batch_invariant_sm120_nvfp4_v1_{chunks}_{out_fmt}_{int(has_alpha)}_{ab_stage}_{max_active_ctas}_{int(pdl)}",
            symbol="batch_invariant_gemm_sm120_nvfp4",
            options="--enable-tvm-ffi --divmod-semantics=python",
        )
    return Compiled(launch, (m, n, k, lda, 0), workspace_bytes)
