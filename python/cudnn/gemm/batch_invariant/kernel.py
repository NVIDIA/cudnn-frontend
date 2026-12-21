# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
#
# Adapted for the cuDNN Frontend compiler and launcher from FlashInfer's
# blocks/ and fixup.py in flashinfer/gemm/batch_invariant/ (e2d163fb3d46).

"""BF16 forward GEMM with fixed K16 arithmetic, an optional column bias and a BF16 or FP32 output.

The FP32 output is the value the BF16 output rounds: the same schedule and fold, with the final conversion omitted.

The ``tf32`` class takes an FP32 weight that the MMA reads as TF32 (``kind::tf32``, K8 steps, each operand rounded to TF32 to nearest even)
against an FP32 activation, or a BF16 one widened exactly: in shared or tensor memory, or by a cast kernel into the
workspace first. All placements give the same bits. FP32 accumulate, the
same fixed K chunking and fold order as the other classes, FP32 or BF16 output."""

from dataclasses import dataclass

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import BFloat16, Float32, Int32, Int64, TFloat32

from cudnn._device import device_info
from cudnn.frost.compiled_cache import compile_cached
from cudnn.frost.device import device_context
from cudnn.frost.pdl import graph_pdl_default

from ._fixup import ROW_STRIDE, reduce_partials
from ._quantized.kernel import BiasedBlockGemm, BlockGemm
from ._quantized.operands import OUT_DT
from ._schedule import select_schedule


def _a_box_rows(m, knobs, widen_in_kernel=False):
    """Rows of the A load box for an M-row operand: the smallest power of two >= M (at least 8) when it is below the tile,
    else 0 (the full tile). A full box on a few-row operand is mostly out of bounds, and its load then paces the mainloop
    instead of the weight stream. Only what is loaded changes, so the bits are those of the full box. The in-kernel widen
    lands and widens only those rows, in the in-cluster fold too (each CTA loads its own chunk's rows)."""
    rows = max(8, 1 << (m - 1).bit_length())
    single = not knobs.use_2cta_instrs and knobs.cluster_shape_mn[0] == 1 and (knobs.cluster_k == 1 or widen_in_kernel)
    return rows if single and rows < knobs.tile_m else 0


_CAST_THREADS = 128
_CAST_VEC = 8  # one 16-byte BF16 load, two 16-byte FP32 stores per thread


@cute.kernel
def _widen_kernel(a: cute.Tensor, out: cute.Tensor, pdl: cutlass.Constexpr):
    """``out[r, c] = f32(a[r, c])``, exact (BF16 is a prefix of binary32). K is a multiple of 8."""
    bx, by, _ = cute.arch.block_idx()
    if cutlass.const_expr(pdl):
        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()  # the GEMM's own wait still covers this grid's stores
    vec = bx * _CAST_THREADS + cute.arch.thread_idx()[0]
    m, k = a.shape
    if vec * _CAST_VEC < k:
        for i in cutlass.range((m - 1 - by) // ROW_STRIDE + 1, unroll=1):
            row = by + i * ROW_STRIDE
            src = cute.local_tile(a, (1, _CAST_VEC), (row, vec))
            dst = cute.local_tile(out, (1, _CAST_VEC), (row, vec))
            frag = cute.make_rmem_tensor(src.layout, BFloat16)
            cute.autovec_copy(src, frag)
            wide = cute.make_rmem_tensor(dst.layout, Float32)
            wide.store(frag.load().to(Float32))
            cute.autovec_copy(wide, dst)


_widen_kernel.set_name_prefix("cudnn")


@cute.jit
def _widen(a, out, stream, pdl: cutlass.Constexpr):
    m, k = a.shape
    grid = ((k - 1) // (_CAST_THREADS * _CAST_VEC) + 1, cutlass.min(m, Int32(ROW_STRIDE)), 1)
    _widen_kernel(a, out, pdl).launch(grid=grid, block=(_CAST_THREADS, 1, 1), stream=stream, use_pdl=pdl)


class _Gemm:
    def __init__(self, b_major, chunks, biased, knobs, out_fmt, pdl, a_box_rows=0, in_fmt="bf16", widen="", b_prefetch_tiles=0):
        self.in_fmt = in_fmt
        self.in_dt = TFloat32 if in_fmt == "tf32" else BFloat16
        self.a_widen = widen == "prepass"  # tf32 with a BF16 activation: widen it into the workspace first
        self.a_dt = BFloat16 if widen in ("kernel", "resident", "tmem") else self.in_dt  # ... or in the kernel
        self.pdl = pdl
        self.b_major = b_major
        self.chunks = chunks
        self.biased = biased
        self.out_dtype = OUT_DT[out_fmt]
        self.workspace_split = chunks > 1 and not knobs.cta_chunks and knobs.cluster_k == 1
        body = BiasedBlockGemm if biased and not self.workspace_split else BlockGemm
        self.body = body(
            knobs,
            in_fmt,
            "f32" if self.workspace_split else out_fmt,
            cta_chunks=knobs.cta_chunks,
            enable_pdl=pdl,
            a_box_rows=a_box_rows,
            widen_a=widen in ("kernel", "tmem"),
            widen_tmem=widen == "tmem",
            resident_a=widen == "resident",
            b_prefetch_tiles=b_prefetch_tiles,
        )

    @cute.jit
    def __call__(
        self,
        a_addr: Int64,
        b_addr: Int64,
        out_addr: Int64,
        bias_addr: Int64,
        workspace_addr: Int64,
        m: Int32,
        n: Int32,
        k: Int32,
        lda: Int64,
        resident: Int32,
        stream: cuda.CUstream,
    ):
        chunks = self.chunks
        in_dt = self.in_dt
        kc = cute.assume(k // chunks, divby=8)
        n = cute.assume(n, divby=8)
        row_pitch = cute.assume(lda, divby=8)
        k_stride = cute.assume(Int64(k), divby=8)
        n_stride = cute.assume(Int64(n), divby=8)
        kc_stride = cute.assume(Int64(kc), divby=8)
        partial_addr = workspace_addr
        if cutlass.const_expr(self.a_widen):
            wide_addr = workspace_addr
            partial_addr = workspace_addr + Int64(m) * k_stride * 4
            k8 = cute.assume(k, divby=8)
            src = cute.make_tensor(
                cute.make_ptr(BFloat16, a_addr, cute.AddressSpace.gmem, assumed_align=16),
                cute.make_layout((m, k8), stride=(row_pitch, 1)),
            )
            wide = cute.make_tensor(
                cute.make_ptr(Float32, wide_addr, cute.AddressSpace.gmem, assumed_align=16),
                cute.make_layout((m, k8), stride=(k_stride, 1)),
            )
            _widen(src, wide, stream, self.pdl)
            a_addr = wide_addr
            row_pitch = cute.assume(Int64(k), divby=8)
        a = cute.make_tensor(
            cute.make_ptr(self.a_dt, a_addr, cute.AddressSpace.gmem, assumed_align=16),
            cute.make_layout((m, kc, chunks), stride=(row_pitch, 1, kc_stride)),
        )
        # Graph B has shape (K,N); the MMA instruction consumes the transposed (N,K) view.
        b_strides = (k_stride, 1, kc_stride) if self.b_major == "k" else (1, n_stride, kc_stride * n_stride)
        b = cute.make_tensor(
            cute.make_ptr(in_dt, b_addr, cute.AddressSpace.gmem, assumed_align=16),
            cute.make_layout((n, kc, chunks), stride=b_strides),
        )
        out = cute.make_tensor(
            cute.make_ptr(self.out_dtype, out_addr, cute.AddressSpace.gmem, assumed_align=16),
            cute.make_layout((m, n, 1), stride=(n_stride, 1, 0)),
        )
        bias = None
        if cutlass.const_expr(self.biased):
            bias = cute.make_tensor(cute.make_ptr(BFloat16, bias_addr, cute.AddressSpace.gmem, assumed_align=16), cute.make_layout((n,)))
        if cutlass.const_expr(self.workspace_split):
            partials = cute.make_tensor(
                cute.make_ptr(Float32, partial_addr, cute.AddressSpace.gmem, assumed_align=16),
                cute.make_layout((m, n, chunks), stride=(n_stride, 1, Int64(m) * n_stride)),
            )
            self.body(a, b, partials, resident, stream)
            # Spread narrow TF32 rows across more blocks while each thread folds one column in chunk order.
            if cutlass.const_expr(self.in_fmt == "tf32"):
                reduce_partials(chunks, partials, out, None, None, bias, stream, vec=1, pdl=self.pdl)
            else:
                reduce_partials(chunks, partials, out, None, None, bias, stream)
        else:
            self.body._launch(a, b, out, resident, stream, None, None, bias)


@dataclass(frozen=True)
class _Compiled:
    launch: object
    args: tuple
    workspace_bytes: int

    def execute(self, a, b, out, bias, workspace, stream):
        self.launch(a, b, out, bias or 0, workspace or 0, *self.args, cuda.CUstream(stream))


def build(m, n, k, lda, b_major, bias, device, out_fmt="bf16", in_fmt="bf16", a_widen=False, widen=None):
    """``a_widen``: tf32 with a BF16 activation; the schedule places the widen (``Geometry.widen``), or ``widen`` does."""
    if device_info(device).compute_capability == (9, 0):
        if in_fmt != "bf16":
            raise NotImplementedError("batch_invariant_gemm on SM90 supports BF16 matmul only")
        from ._sm90.launch import build as build_sm90
        from ._sm90.schedule import sm90_schedule

        cfg = sm90_schedule(m, n, k, device)
        return build_sm90(m, n, k, lda, b_major, bias, cfg.chunks, cfg.tile, cfg.max_active_clusters, device, out_fmt)
    cfg = select_schedule(m, n, k, b_major, device, in_fmt=in_fmt, widen_a=a_widen, widen=widen)
    widen = cfg.widen
    knobs, chunks = cfg.knobs, cfg.chunks
    pdl = graph_pdl_default()
    # the TMEM widen stores every one of the CTA's 128 lanes: its landing box is the full tile
    a_rows = 0 if widen == "tmem" else _a_box_rows(m, knobs, widen == "kernel")
    b_prefetch = cfg.b_prefetch_tiles if pdl else 0
    with device_context(device):
        launch = compile_cached(
            _Gemm(b_major, chunks, bias, knobs, out_fmt, pdl, a_rows, in_fmt, widen, b_prefetch),
            *([Int64(0)] * 5),
            Int32(0),
            Int32(0),
            Int32(0),
            Int64(0),
            Int32(0),
            cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=False),
            cache_key=f"batch_invariant_persistent_{in_fmt}_v2_{b_major}_{chunks}_{int(bias)}_{knobs}"
            + ("" if out_fmt == "bf16" else f"_{out_fmt}")
            + (f"_widen{widen}" if widen else "")
            + ("_pdl" if pdl else "")
            + (f"_a{a_rows}" if a_rows else "")
            + (f"_bpf{b_prefetch}" if b_prefetch else ""),
            symbol=f"batch_invariant_gemm_{in_fmt}",
            options="--enable-tvm-ffi",
        )
    workspace_bytes = chunks * m * n * 4 if chunks > 1 and not knobs.cta_chunks and knobs.cluster_k == 1 else 0
    if widen == "prepass":
        workspace_bytes += m * k * 4
    return _Compiled(launch, (m, n, k, lda, cfg.resident_clusters), workspace_bytes)
