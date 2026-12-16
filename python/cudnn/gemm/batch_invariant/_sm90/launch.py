# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""BF16 and per-tensor scaled FP8 ``x @ W`` on wgmma with the weight as the MMA's M operand at every batch size.

The weight rows run on the wgmma M axis and the tokens on its N axis, so one operand role serves every M. Each output element is
one FP32 register accumulator over its K range in ascending K order; a split class (``chunks > 1``) writes one FP32 partial per
chunk into a workspace and ``reduce_partials`` folds them in chunk order. FP8 (K-major operands only, as wgmma requires) adds each
128-element K tile's wgmma chain, started from zero, to the accumulator with ``add.rn``; the output is
``cvt(rn(acc * rn(scale_a * scale_b)))``.
"""

from dataclasses import dataclass

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import BFloat16, Float8E4M3FN, Float8E5M2, Float16, Float32, Int32, Int64

from cudnn.frost.compiled_cache import compile_cached
from cudnn.frost.device import device_context

from .._fixup import reduce_partials
from .dense_gemm import HopperWgmmaGemmPersistentKernel

IN_DTYPES = {"bf16": BFloat16, "e4m3": Float8E4M3FN, "e5m2": Float8E5M2}
OUT_DTYPES = {"bf16": BFloat16, "f16": Float16, "f32": Float32}


@dataclass(frozen=True)
class Tile:
    rows: int  # weight rows per CTA (wgmma M): 64 or 128
    tokens: int  # tokens per CTA (wgmma N)
    cluster: tuple = (1, 1)


class _Gemm90:
    def __init__(self, b_major, chunks, biased, out_fmt, tile, max_active_clusters, in_fmt="bf16"):
        self.b_major, self.chunks, self.biased, self.out_dtype = b_major, chunks, biased, OUT_DTYPES[out_fmt]
        self.in_dtype = IN_DTYPES[in_fmt]
        self.scaled = in_fmt != "bf16"
        # the partial-sum workspace carries a split class, and also a biased unsplit one (the fold adds the bias and converts)
        self.via_workspace = chunks > 1 or biased
        self.max_active_clusters = max_active_clusters
        self.body = HopperWgmmaGemmPersistentKernel(Float32, (tile.rows, tile.tokens), tile.cluster, 1, True, promote=self.scaled)

    @cute.jit
    def __call__(
        self,
        w_addr: Int64,
        x_addr: Int64,
        out_addr: Int64,
        bias_addr: Int64,
        scale_a_addr: Int64,
        scale_b_addr: Int64,
        workspace_addr: Int64,
        m: Int32,
        n: Int32,
        k: Int32,
        lda: Int64,
        stream: cuda.CUstream,
    ):
        chunks = self.chunks
        row = 128 // self.in_dtype.width  # elements per 16-byte TMA row unit
        kc = cute.assume(k // chunks, divby=row)
        n = cute.assume(n, divby=8)
        row_pitch = cute.assume(lda, divby=row)
        k_stride = cute.assume(Int64(k), divby=row)
        n_stride = cute.assume(Int64(n), divby=8)
        kc_stride = cute.assume(Int64(kc), divby=row)
        # kernel A = the weight (rows n, K ascending); graph B is (K, N), compact either way
        w_strides = (k_stride, 1, kc_stride) if self.b_major == "k" else (1, n_stride, kc_stride * n_stride)
        w = cute.make_tensor(
            cute.make_ptr(self.in_dtype, w_addr, cute.AddressSpace.gmem, assumed_align=16),
            cute.make_layout((n, kc, chunks), stride=w_strides),
        )
        x = cute.make_tensor(
            cute.make_ptr(self.in_dtype, x_addr, cute.AddressSpace.gmem, assumed_align=16),
            cute.make_layout((m, kc, chunks), stride=(row_pitch, 1, kc_stride)),
        )
        scale_a = scale_b = None
        if cutlass.const_expr(self.scaled):
            scale_a = cute.make_tensor(cute.make_ptr(Float32, scale_a_addr, cute.AddressSpace.gmem, assumed_align=4), cute.make_layout((1,)))
            scale_b = cute.make_tensor(cute.make_ptr(Float32, scale_b_addr, cute.AddressSpace.gmem, assumed_align=4), cute.make_layout((1,)))
        # C^T: kernel rows = n (contiguous in the output), kernel columns = tokens
        if cutlass.const_expr(self.via_workspace):
            partials = cute.make_tensor(
                cute.make_ptr(Float32, workspace_addr, cute.AddressSpace.gmem, assumed_align=16),
                cute.make_layout((m, n, chunks), stride=(n_stride, 1, Int64(m) * n_stride)),
            )
            partials_t = cute.make_tensor(
                cute.make_ptr(Float32, workspace_addr, cute.AddressSpace.gmem, assumed_align=16),
                cute.make_layout((n, m, chunks), stride=(1, n_stride, Int64(m) * n_stride)),
            )
            self.body(w, x, partials_t, self.max_active_clusters, stream)
            out = cute.make_tensor(
                cute.make_ptr(self.out_dtype, out_addr, cute.AddressSpace.gmem, assumed_align=16),
                cute.make_layout((m, n, 1), stride=(n_stride, 1, 0)),
            )
            bias = None
            if cutlass.const_expr(self.biased):
                bias = cute.make_tensor(cute.make_ptr(BFloat16, bias_addr, cute.AddressSpace.gmem, assumed_align=16), cute.make_layout((n,)))
            reduce_partials(chunks, partials, out, scale_a, scale_b, bias, stream)
        else:
            out = cute.make_tensor(
                cute.make_ptr(self.out_dtype, out_addr, cute.AddressSpace.gmem, assumed_align=16),
                cute.make_layout((n, m, 1), stride=(1, n_stride, 0)),
            )
            self.body(w, x, out, self.max_active_clusters, stream, scale_a, scale_b)


@dataclass(frozen=True)
class Compiled:
    launch: object
    args: tuple
    workspace_bytes: int

    def execute(self, x, w, out, bias, workspace, stream):
        # the engine's order: tokens (graph A) then the weight (graph B); the kernel takes the weight first
        self.launch(w, x, out, bias or 0, 0, 0, workspace or 0, *self.args, cuda.CUstream(stream))


@dataclass(frozen=True)
class ScaledCompiled:
    launch: object
    args: tuple
    workspace_bytes: int
    batch: int
    byte_steps: tuple  # per-matrix byte offsets of x, w and out

    def execute(self, x, w, out, scale_a, scale_b, alpha, workspace, stream):
        assert alpha is None
        stream = cuda.CUstream(stream)
        sx, sw, so = self.byte_steps
        for i in range(self.batch):
            self.launch(w + i * sw, x + i * sx, out + i * so, 0, scale_a, scale_b, workspace or 0, *self.args, stream)


def build(m, n, k, lda, b_major, bias, chunks, tile, max_active_clusters, device, out_fmt="bf16", in_fmt="bf16", batch=1, byte_steps=(0, 0, 0)):
    gemm = _Gemm90(b_major, chunks, bias, out_fmt, tile, max_active_clusters, in_fmt)
    with device_context(device):
        launch = compile_cached(
            gemm,
            *([Int64(0)] * 7),
            Int32(0),
            Int32(0),
            Int32(0),
            Int64(0),
            cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=False),
            cache_key=f"batch_invariant_sm90_{in_fmt}_v2_{b_major}_{chunks}_{int(bias)}_{tile}_{max_active_clusters}_{out_fmt}",
            symbol=f"batch_invariant_gemm_sm90_{in_fmt}",
            options="--enable-tvm-ffi",
        )
    workspace_bytes = chunks * m * n * 4 if gemm.via_workspace else 0
    if in_fmt == "bf16":
        return Compiled(launch, (m, n, k, lda), workspace_bytes)
    return ScaledCompiled(launch, (m, n, k, lda), workspace_bytes, batch, byte_steps)
