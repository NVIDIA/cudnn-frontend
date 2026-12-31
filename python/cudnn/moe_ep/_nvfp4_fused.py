# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prepared TRT-derived single-domain Blackwell fused training forward."""

import logging
import math
import os

import torch
import torch.nn.functional as F
import torch.distributed as dist
import torch.distributed._symmetric_memory as symm
import cutlass
import cutlass.cute as cute
from cutlass.cute.runtime import make_fake_compact_tensor, make_fake_stream, make_fake_tensor
import cutlass.torch as ct
import cutlass.utils
from cutlass.cute.nvgpu import OperandMajorMode
from cuda.bindings import driver as cuda

from cudnn._cutlass_compat import AddressSpace, SmemAllocator
from cudnn._experimental_warnings import warn_experimental_api_once

_logger = logging.getLogger(__name__)
from ._math import NVFP4_INVERSE_SPLIT
from ._nvfp4_peer import _peer_amax
from ._trt_blackwell.api import ProblemDesc, ImplDesc

_AUTO_NORM_TARGET = 672.0
_AUTO_NORM_MIN = 2.0**-30
_AUTO_NORM_MAX = 2.0**30
_FP32_MAX = 3.4028234663852886e38
from ._trt_blackwell.quant_def import CombineFormat
from ._trt_blackwell.communication.nvlink_domain.symmetric_buffer import SymmetricBufferHost
from ._trt_blackwell.helpers.ptx_helpers import cp_async_bulk_s2g_evict_first, match_any_sync_all, tma_load_1d
from ._trt_blackwell.helpers.utils import ceil_div, ring_token_blocks_in_effect, round_up
from ._trt_blackwell.kernel_src.schedulers.fc12_scheduler import (
    minimum_phase_interleave_hint,
    minimum_phase_interleave_ring_token_blocks,
)
from ._trt_blackwell.kernel_src.blackwell.inference.mega.block_scaled_swap_ab_mega_moe_kernel import BlockScaledSwapAbMegaMoeKernel


def make_native_banks(experts, hidden, intermediate, device):
    if min(experts, hidden, intermediate) < 1 or hidden % 128 or intermediate % 128:
        raise ValueError("native weight banks require positive dimensions and H and I divisible by 128")
    return [
        (torch.empty((experts, n, k // 2), device=device, dtype=torch.uint8), torch.empty((experts, n, k // 16), device=device, dtype=torch.float8_e4m3fn))
        for n, k in ((2 * intermediate, hidden), (hidden, intermediate))
    ]


def pack_weights(weights, banks):
    for index, (weight, (dst, sf)) in enumerate(zip((weights.fc1, weights.fc2), banks)):
        e, n, b = weight.data.shape
        data = weight.data
        scales = weight.scale.view(torch.uint8)
        if index == 0:
            dst.view(e, -1, 2, 16, b).copy_(data.reshape(e, 2, -1, 16, b).transpose(1, 2))
            scales = scales.reshape(e, 2, -1, 16, scales.shape[-1]).transpose(1, 2).reshape_as(scales)
        else:
            dst.copy_(data)
        cols = scales.shape[-1]
        sf.view(torch.uint8).view(e, n // 128, cols // 4, 32, 4, 4).copy_(scales.reshape(e, n // 128, 4, 32, cols // 4, 4).permute(0, 1, 4, 3, 2, 5))


TILE = 256
_FORWARD_SCALES = ("input_norm", "fc1_norm_const", "fc31_alpha", "fc2_alpha")


def route_table(ids, first, experts, rows):
    """Map padded expert-local rows to original rank/token/slot, or -1 for padding."""
    keys, order = torch.sort(ids.flatten(), stable=True)
    boundaries = torch.searchsorted(keys, torch.arange(first, first + experts + 1, device=ids.device, dtype=ids.dtype))
    counts = boundaries.diff()
    ends = (((counts + TILE - 1) // TILE) * TILE).cumsum(0)
    row = torch.arange(rows, device=ids.device)
    expert = torch.searchsorted(ends, row, right=True).clamp_max(experts - 1)
    local = row - F.pad(ends, (1, 0))[expert]
    slot = order[(boundaries[expert] + local).clamp_max(order.numel() - 1)]
    return torch.where(local < counts[expert], slot, -1), counts, ends


def _flat_fake(dtype, length, align=16):
    return make_fake_compact_tensor(dtype, (length,), stride_order=(0,), assumed_align=align)


class FastForwardPackX:
    """Single-launch vectorized BF16 -> NVFP4 activation packer with exact TRT-LLM rounding."""

    def __init__(self, max_tokens, h, sf_pitch):
        self.t = max_tokens
        self.h = h
        self.groups = h // 16
        self.sf_pitch = sf_pitch
        self.separate_sf = sf_pitch != self.groups
        self.total_groups = max_tokens * self.groups
        self.grid = min(1024, (self.total_groups + 127) // 128)
        self.launch = cute.compile(
            self,
            _flat_fake(cutlass.BFloat16, cute.sym_int64(), align=16),
            _flat_fake(cutlass.Float32, 1, align=4),
            _flat_fake(cutlass.Int64, self.total_groups, align=16),
            _flat_fake(cutlass.Float8E4M3FN, max_tokens * sf_pitch, align=16),
            _flat_fake(cutlass.Float8E4M3FN, self.total_groups, align=16) if self.separate_sf else None,
            cutlass.Int32(0),
            make_fake_stream(use_tvm_ffi_env_stream=False),
            options="--enable-tvm-ffi",
        )

    @cute.kernel
    def kernel(self, x, norm, data, wire_sf, compact_sf, n_tokens: cutlass.Int32):
        job = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
        encode = norm[0]
        rcp6 = cute.arch.rcp_approx(cutlass.Float32(6.0))
        while job < self.total_groups:
            row = job // self.groups
            block = job % self.groups
            word = cutlass.Int64(0)
            rounded = cutlass.Float8E4M3FN(0.0)
            if row < n_tokens:
                raw = cute.make_rmem_tensor((16,), cutlass.BFloat16)
                src = (x.iterator + cutlass.Int64(job) * 16).align(16)
                cute.autovec_copy(cute.make_tensor(src, cute.make_layout(16)), raw)
                vals = cute.make_rmem_tensor((16,), cutlass.Float32)
                vals.store(raw.load().to(cutlass.Float32))
                amax = cute.math.abs(vals.load()).reduce(cute.ReductionOp.MAX, cutlass.Float32(0), 0)
                split_norm = encode > cutlass.Float32(NVFP4_INVERSE_SPLIT)
                pre_scale = cutlass.select_(split_norm, cutlass.Float32(512.0), cutlass.Float32(1.0))
                eff_enc = cutlass.select_(split_norm, encode * cutlass.Float32(1.0 / 512.0), encode)
                scaled_max = cutlass.select_(
                    split_norm,
                    (amax * cutlass.Float32(512.0)) * (eff_enc * rcp6),
                    encode * (amax * rcp6),
                )
                rounded = cutlass.Float32(cute.math.min(scaled_max, cutlass.Float32(448))).to(cutlass.Float8E4M3FN)
                scale = rounded.to(cutlass.Float32)
                inv = cutlass.Float32(0)
                if scale != cutlass.Float32(0):
                    inv = eff_enc * cute.arch.rcp_approx(scale)
                packed = cute.make_rmem_tensor((16,), cutlass.Float4E2M1FN)
                packed.store(((vals.load() * pre_scale) * inv).to(cutlass.Float4E2M1FN))
                word = cute.recast_tensor(packed, cutlass.Int64)[0]
            data[job] = word
            wire_sf[cutlass.Int64(row) * self.sf_pitch + block] = rounded
            if cutlass.const_expr(self.separate_sf):
                compact_sf[job] = rounded
            job += cute.arch.grid_dim()[0] * 128

    kernel.set_name_prefix("cudnn")

    @cute.jit
    def __call__(self, x, norm, data, wire_sf, compact_sf, n_tokens: cutlass.Int32, stream: cuda.CUstream):
        self.kernel(x, norm, data, wire_sf, compact_sf, n_tokens).launch(grid=(self.grid, 1, 1), block=(128, 1, 1), stream=stream)

    def run(self, x, norm, data, wire_sf, compact_sf, n_tokens, stream):
        csf = compact_sf.view(-1) if self.separate_sf else None
        self.launch(x.view(-1), norm.reshape(1), data.view(torch.int64).view(-1), wire_sf.view(-1), csf, n_tokens, stream)


class FastPeerGatherX:
    """Single-launch 4-stage 1D TMA P2P NVLink pull of packed activation payload & scales (zero NCCL / zero gang-sync)."""

    STAGES = 8
    PREFETCH = 7
    CHUNK_BYTES = 28160  # 27.5 KiB per stage -> 8 * 27.5 KiB = 220 KiB SMEM/CTA, 192.5 KiB NVLink reads in flight per CTA

    def __init__(self, ep, ep_rank, max_tokens, h, sf_pitch, data_off, sf_off, grid_ctas):
        self.ep = ep
        self.ep_rank = ep_rank
        self.t = max_tokens
        self.h = h
        self.sf_pitch = sf_pitch
        self.groups = h // 16
        self.data_off = data_off
        self.sf_off = sf_off
        # h % 128 == 0 => h // 2 is a multiple of 64 B (always 16B aligned for TMA).
        self.data_bytes_per_rank = max_tokens * (h // 2)
        self.sf_bytes_per_rank = max_tokens * self.groups
        self.sf_tma = (sf_pitch == self.groups) and (self.sf_bytes_per_rank % 16 == 0)
        self.data_chunks_per_rank = (self.data_bytes_per_rank + self.CHUNK_BYTES - 1) // self.CHUNK_BYTES
        self.sf_chunks_per_rank = (self.sf_bytes_per_rank + self.CHUNK_BYTES - 1) // self.CHUNK_BYTES if self.sf_tma else 0
        self.total_data_chunks = ep * self.data_chunks_per_rank
        self.total_tma_chunks = self.total_data_chunks + ep * self.sf_chunks_per_rank
        self.sf_words_per_row = self.groups // 8
        self.sf_words_per_rank = max_tokens * self.sf_words_per_row
        self.grid = max(1, grid_ctas)
        self.launch = cute.compile(
            self,
            _flat_fake(cutlass.Int64, ep, align=8),
            cutlass.Int64(0),
            cutlass.Int64(0),
            _flat_fake(cutlass.Int64, ep * self.sf_words_per_rank, align=8) if not self.sf_tma else None,
            make_fake_stream(use_tvm_ffi_env_stream=False),
            options="--enable-tvm-ffi",
        )

    @cute.jit
    def _tma_task_desc(self, task: cutlass.Int32, peer_bases, dst_data_addr: cutlass.Int64, dst_sf_addr: cutlass.Int64):
        src_addr = cutlass.Int64(0)
        dst_addr = cutlass.Int64(0)
        nbytes = cutlass.Int32(0)
        if cutlass.const_expr(self.sf_tma):
            if task < cutlass.Int32(self.total_data_chunks):
                r = task // cutlass.Int32(self.data_chunks_per_rank)
                c = task - r * cutlass.Int32(self.data_chunks_per_rank)
                peer = (cutlass.Int32(self.ep_rank) + r) % cutlass.Int32(self.ep)
                off = cutlass.Int64(c) * cutlass.Int64(self.CHUNK_BYTES)
                rem = cutlass.Int64(self.data_bytes_per_rank) - off
                nbytes = cutlass.Int32(self.CHUNK_BYTES) if rem > cutlass.Int64(self.CHUNK_BYTES) else rem.to(cutlass.Int32)
                src_addr = peer_bases[peer] + cutlass.Int64(self.data_off) + off
                dst_addr = dst_data_addr + cutlass.Int64(peer) * cutlass.Int64(self.data_bytes_per_rank) + off
            else:
                sf_task = task - cutlass.Int32(self.total_data_chunks)
                r = sf_task // cutlass.Int32(self.sf_chunks_per_rank)
                c = sf_task - r * cutlass.Int32(self.sf_chunks_per_rank)
                peer = (cutlass.Int32(self.ep_rank) + r) % cutlass.Int32(self.ep)
                off = cutlass.Int64(c) * cutlass.Int64(self.CHUNK_BYTES)
                rem = cutlass.Int64(self.sf_bytes_per_rank) - off
                nbytes = cutlass.Int32(self.CHUNK_BYTES) if rem > cutlass.Int64(self.CHUNK_BYTES) else rem.to(cutlass.Int32)
                src_addr = peer_bases[peer] + cutlass.Int64(self.sf_off) + off
                dst_addr = dst_sf_addr + cutlass.Int64(peer) * cutlass.Int64(self.sf_bytes_per_rank) + off
        else:
            r = task // cutlass.Int32(self.data_chunks_per_rank)
            c = task - r * cutlass.Int32(self.data_chunks_per_rank)
            peer = (cutlass.Int32(self.ep_rank) + r) % cutlass.Int32(self.ep)
            off = cutlass.Int64(c) * cutlass.Int64(self.CHUNK_BYTES)
            rem = cutlass.Int64(self.data_bytes_per_rank) - off
            nbytes = cutlass.Int32(self.CHUNK_BYTES) if rem > cutlass.Int64(self.CHUNK_BYTES) else rem.to(cutlass.Int32)
            src_addr = peer_bases[peer] + cutlass.Int64(self.data_off) + off
            dst_addr = dst_data_addr + cutlass.Int64(peer) * cutlass.Int64(self.data_bytes_per_rank) + off
        return src_addr, dst_addr, nbytes

    @cute.kernel
    def kernel(self, peer_bases, dst_data_addr: cutlass.Int64, dst_sf_addr: cutlass.Int64, dst_sf_i64):
        bid = cute.arch.block_idx()[0]
        tid = cute.arch.thread_idx()[0]
        gdim = cute.arch.grid_dim()[0]
        smem = SmemAllocator()
        bufs = smem.allocate_tensor(cutlass.Uint8, cute.make_layout(self.STAGES * self.CHUNK_BYTES), byte_alignment=128)
        mbars = smem.allocate_tensor(cutlass.Int64, cute.make_layout(self.STAGES), byte_alignment=8)

        if tid == cutlass.Int32(0):
            for s in cutlass.range_constexpr(self.STAGES):
                cute.arch.mbarrier_init(mbars.iterator + s, 1)
            cute.arch.mbarrier_init_fence()
            cute.arch.fence_proxy("async.global")

            my_steps = (cutlass.Int32(self.total_tma_chunks) - bid + gdim - cutlass.Int32(1)) // gdim
            if my_steps < cutlass.Int32(0):
                my_steps = cutlass.Int32(0)
            prologue = cutlass.Int32(self.PREFETCH) if my_steps > cutlass.Int32(self.PREFETCH) else my_steps
            k = cutlass.Int32(0)
            while k < prologue:
                task = bid + k * gdim
                src_addr, _, nbytes = self._tma_task_desc(task, peer_bases, dst_data_addr, dst_sf_addr)
                mbar = mbars.iterator + k
                cute.arch.mbarrier_arrive_and_expect_tx(mbar, nbytes)
                tma_load_1d(bufs.iterator + k * cutlass.Int32(self.CHUNK_BYTES), src_addr, mbar, nbytes)
                k += 1

            consume = cutlass.Int32(0)
            while consume < my_steps:
                s = consume & cutlass.Int32(self.STAGES - 1)
                phase = (consume >> cutlass.Int32(3)) & cutlass.Int32(1)
                cute.arch.mbarrier_wait(mbars.iterator + s, phase)
                c_task = bid + consume * gdim
                _, dst_addr, c_bytes = self._tma_task_desc(c_task, peer_bases, dst_data_addr, dst_sf_addr)
                dst_ptr = cute.make_ptr(cutlass.Uint8, dst_addr, AddressSpace.gmem, assumed_align=16)
                cp_async_bulk_s2g_evict_first(dst_ptr, bufs.iterator + s * cutlass.Int32(self.CHUNK_BYTES), c_bytes)
                cute.arch.cp_async_bulk_commit_group()

                nxt = consume + cutlass.Int32(self.PREFETCH)
                if nxt < my_steps:
                    cute.arch.cp_async_bulk_wait_group(1, read=True)
                    ns = nxt & cutlass.Int32(self.STAGES - 1)
                    n_task = bid + nxt * gdim
                    n_src, _, n_bytes = self._tma_task_desc(n_task, peer_bases, dst_data_addr, dst_sf_addr)
                    n_mbar = mbars.iterator + ns
                    cute.arch.mbarrier_arrive_and_expect_tx(n_mbar, n_bytes)
                    tma_load_1d(bufs.iterator + ns * cutlass.Int32(self.CHUNK_BYTES), n_src, n_mbar, n_bytes)
                consume += 1

            if my_steps > cutlass.Int32(0):
                cute.arch.cp_async_bulk_wait_group(0)

        if cutlass.const_expr(not self.sf_tma):
            step = gdim * cutlass.Int32(32)
            for r in cutlass.range_constexpr(self.ep):
                peer = (self.ep_rank + r) % self.ep
                src_sf_u8 = peer_bases[peer] + self.sf_off
                dst_sf_base = cutlass.Int64(peer) * self.sf_words_per_rank
                w = bid * cutlass.Int32(32) + tid
                while w < self.sf_words_per_rank:
                    row = w // self.sf_words_per_row
                    col_w = w - row * self.sf_words_per_row
                    src_w_ptr = cute.make_ptr(
                        cutlass.Int64,
                        src_sf_u8 + cutlass.Int64(row) * self.sf_pitch + cutlass.Int64(col_w) * 8,
                        AddressSpace.gmem,
                        assumed_align=8,
                    )
                    dst_sf_i64[dst_sf_base + w] = cute.arch.load(src_w_ptr, cutlass.Int64)
                    w += step

    kernel.set_name_prefix("cudnn")

    @cute.jit
    def __call__(self, peer_bases, dst_data_addr: cutlass.Int64, dst_sf_addr: cutlass.Int64, dst_sf_i64, stream: cuda.CUstream):
        self.kernel(peer_bases, dst_data_addr, dst_sf_addr, dst_sf_i64).launch(grid=(self.grid, 1, 1), block=(32, 1, 1), stream=stream)

    def run(self, peer_bases, fc1_a, fc1_sfa, stream):
        sf_fallback = None if self.sf_tma else fc1_sfa.view(torch.int64).view(-1)
        self.launch(peer_bases, fc1_a.data_ptr(), fc1_sfa.data_ptr(), sf_fallback, stream)


class StageRoutesAndMeta:
    """Stage ids (int64 + int32 peer view), probs, decoupled alpha/norms, tape pointers, and zero fc1_amax in one launch."""

    def __init__(
        self,
        max_tokens,
        k,
        local,
        ids_is_int64,
        *,
        h: int = 256,
        gate_up_clamp: float | None = None,
        input_from_weights: bool = True,
        fc1_from_weights: bool = True,
        auto_fc1_norm: bool = False,
    ):
        self.total = max_tokens * k
        self.k = k
        self.local = local
        self.sqrt_h_div4 = math.sqrt(h) * 0.25
        self.gate_up_clamp = gate_up_clamp
        self.ids_is_int64 = ids_is_int64
        self.input_from_weights = input_from_weights
        self.fc1_from_weights = fc1_from_weights
        self.auto_fc1_norm = auto_fc1_norm
        self.grid = min(512, max(1, (max(self.total, self.local) + 255) // 256))
        ids_dtype = cutlass.Int64 if ids_is_int64 else cutlass.Int32
        self.launch = cute.compile(
            self,
            _flat_fake(ids_dtype, cute.sym_int64(), align=8 if ids_is_int64 else 4),
            _flat_fake(cutlass.Float32, cute.sym_int64(), align=4),
            _flat_fake(cutlass.Int64, self.total, align=8),
            _flat_fake(cutlass.Int32, self.total, align=4),
            _flat_fake(cutlass.Float32, self.total, align=4),
            _flat_fake(cutlass.Float32, local, align=4),
            _flat_fake(cutlass.Float32, local, align=4),
            _flat_fake(cutlass.Float32, local, align=4),
            _flat_fake(cutlass.Float32, 1, align=4),
            _flat_fake(cutlass.Float32, 1, align=4),
            _flat_fake(cutlass.Float32, local, align=4),
            _flat_fake(cutlass.Float32, 3 * local, align=4),
            _flat_fake(cutlass.Float32, 2 * local, align=4),
            _flat_fake(cutlass.Uint32, local, align=4) if auto_fc1_norm else None,
            _flat_fake(cutlass.Int64, 4, align=8),
            cutlass.Int64(0),
            cutlass.Int64(0),
            cutlass.Int64(0),
            cutlass.Int32(0),
            make_fake_stream(use_tvm_ffi_env_stream=False),
            options="--enable-tvm-ffi",
        )

    @cute.kernel
    def kernel(
        self,
        src_ids,
        src_prob,
        dst_i64,
        dst_i32,
        dst_prob,
        w_fc31_alpha,
        w_fc2_alpha,
        w_fc1_norm,
        w_in_norm,
        rt_in_norm,
        rt_fc1_norm,
        alpha_buf,
        act_norms,
        fc1_amax_out,
        tape,
        p1: cutlass.Int64,
        p2: cutlass.Int64,
        p3: cutlass.Int64,
        n_routes: cutlass.Int32,
    ):
        idx = cute.arch.block_idx()[0] * 256 + cute.arch.thread_idx()[0]
        stride = cute.arch.grid_dim()[0] * 256
        if idx == 0:
            tape[1] = p1
            tape[2] = p2
            tape[3] = p3
        e_idx = idx
        while e_idx < self.local:
            w_in = w_in_norm[0]
            if cutlass.const_expr(self.input_from_weights):
                in_n = w_in
                a1 = w_fc31_alpha[e_idx]
            else:
                in_n = rt_in_norm[0]
                a1 = (w_fc31_alpha[e_idx] * w_in) / in_n
            if cutlass.const_expr(self.fc1_from_weights):
                nc = w_fc1_norm[e_idx]
                a2 = w_fc2_alpha[e_idx]
            elif cutlass.const_expr(self.auto_fc1_norm):
                nc = cutlass.Float32(rt_fc1_norm[e_idx])
                nc_u32 = cutlass.Uint32(nc.bitcast(cutlass.Uint32))
                if (nc_u32 == cutlass.Uint32(0)) | (nc_u32 >= cutlass.Uint32(0x7F800000)):
                    # Analytic cold-start estimate tracking (X * W1)^2 (worst-case softmax p <= 1) before delayed history populates.
                    w1_dec = cutlass.Float32(w_fc31_alpha[e_idx]) * cutlass.Float32(w_in)
                    s_g = (
                        (cutlass.Float32(_AUTO_NORM_TARGET) / cutlass.Float32(in_n))
                        * (cutlass.Float32(_AUTO_NORM_TARGET) * w1_dec)
                        * cutlass.Float32(self.sqrt_h_div4)
                    )
                    if cutlass.const_expr(self.gate_up_clamp is not None):
                        s_g = cutlass.Float32(cute.math.min(s_g, cutlass.Float32(self.gate_up_clamp)))
                    est_a = cutlass.Float32(cute.math.max(s_g * s_g, cutlass.Float32(1e-12)))
                    nc = cutlass.Float32(
                        cute.math.min(
                            cute.math.max(cutlass.Float32(_AUTO_NORM_TARGET * 0.5) / est_a, cutlass.Float32(_AUTO_NORM_MIN)),
                            cutlass.Float32(_AUTO_NORM_MAX),
                        )
                    )
                else:
                    nc = cutlass.Float32(cute.math.min(cute.math.max(nc, cutlass.Float32(_AUTO_NORM_MIN)), cutlass.Float32(_AUTO_NORM_MAX)))
                a2 = (w_fc2_alpha[e_idx] * w_fc1_norm[e_idx]) / nc
                fc1_amax_out[e_idx] = cutlass.Uint32(0)
            else:
                nc = rt_fc1_norm[e_idx]
                a2 = (w_fc2_alpha[e_idx] * w_fc1_norm[e_idx]) / nc
            alpha_buf[e_idx] = a1
            alpha_buf[self.local + e_idx] = a2
            alpha_buf[2 * self.local + e_idx] = nc
            act_norms[e_idx * 2] = in_n
            act_norms[e_idx * 2 + 1] = nc
            e_idx += stride
        while idx < self.total:
            if idx < n_routes:
                val = src_ids[idx]
                dst_i64[idx] = val.to(cutlass.Int64)
                dst_i32[idx] = val.to(cutlass.Int32)
                dst_prob[idx] = src_prob[idx]
            else:
                dst_i64[idx] = cutlass.Int64(-1)
                dst_i32[idx] = cutlass.Int32(-1)
                dst_prob[idx] = cutlass.Float32(0.0)
            idx += stride

    kernel.set_name_prefix("cudnn")

    @cute.jit
    def __call__(
        self,
        src_ids,
        src_prob,
        dst_i64,
        dst_i32,
        dst_prob,
        w_fc31_alpha,
        w_fc2_alpha,
        w_fc1_norm,
        w_in_norm,
        rt_in_norm,
        rt_fc1_norm,
        alpha_buf,
        act_norms,
        fc1_amax_out,
        tape,
        p1: cutlass.Int64,
        p2: cutlass.Int64,
        p3: cutlass.Int64,
        n_routes: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            src_ids,
            src_prob,
            dst_i64,
            dst_i32,
            dst_prob,
            w_fc31_alpha,
            w_fc2_alpha,
            w_fc1_norm,
            w_in_norm,
            rt_in_norm,
            rt_fc1_norm,
            alpha_buf,
            act_norms,
            fc1_amax_out,
            tape,
            p1,
            p2,
            p3,
            n_routes,
        ).launch(grid=(self.grid, 1, 1), block=(256, 1, 1), stream=stream)


class UpdateScaleState:
    """Single-CTA GPU update of per-layer delayed-scaling amax history (zero sync, CUDA Graph safe)."""

    def __init__(self, local: int):
        self.local = local
        self.launch = cute.compile(
            self,
            _flat_fake(cutlass.Uint32, local, align=4),
            _flat_fake(cutlass.Float32, cute.sym_int64(), align=4),
            _flat_fake(cutlass.Float32, local, align=4),
            _flat_fake(cutlass.Int64, 1, align=8),
            cutlass.Int32(16),
            cutlass.Float32(2.0),
            make_fake_stream(use_tvm_ffi_env_stream=False),
            options="--enable-tvm-ffi",
        )

    @cute.kernel
    def kernel(self, obs_amax_u32, amax_history, fc1_norm_const, cursor, history_len: cutlass.Int32, headroom: cutlass.Float32):
        tid = cute.arch.thread_idx()[0]
        cur = cursor[0]
        rem = cur % cutlass.Int64(history_len)
        slot = cutlass.select_(rem < cutlass.Int64(0), rem + cutlass.Int64(history_len), rem).to(cutlass.Int32)
        e_idx = tid
        while e_idx < self.local:
            obs_u32 = cutlass.Uint32(obs_amax_u32[e_idx])
            # Defense #1 + #2: commit only strictly positive finite FP32 bit patterns; skip cold (0-token) experts.
            if obs_u32 > cutlass.Uint32(0):
                if obs_u32 < cutlass.Uint32(0x7F800000):
                    amax_history[cutlass.Int64(slot) * self.local + e_idx] = obs_u32.bitcast(cutlass.Float32)
            hist_max = cutlass.Float32(0.0)
            s = cutlass.Int32(0)
            while s < history_len:
                v = cutlass.Float32(amax_history[cutlass.Int64(s) * self.local + e_idx])
                vb = cutlass.Uint32(v.bitcast(cutlass.Uint32) & cutlass.Uint32(0x7FFFFFFF))
                if vb < cutlass.Uint32(0x7F800000):
                    hist_max = cutlass.Float32(cute.math.max(hist_max, v))
                s += 1
            if hist_max > cutlass.Float32(0.0):
                # Defense #3 + #4: headroom safety margin and [2^-30, 2^30] clamp.
                norm = cutlass.Float32(_AUTO_NORM_TARGET) / (headroom * hist_max)
                norm = cute.math.min(cute.math.max(norm, cutlass.Float32(_AUTO_NORM_MIN)), cutlass.Float32(_AUTO_NORM_MAX))
                fc1_norm_const[e_idx] = norm
            e_idx += 256
        cute.arch.sync_threads()
        if tid == 0:
            cursor[0] = cur + cutlass.Int64(1)

    kernel.set_name_prefix("cudnn")

    @cute.jit
    def __call__(self, obs_amax_u32, amax_history, fc1_norm_const, cursor, history_len: cutlass.Int32, headroom: cutlass.Float32, stream: cuda.CUstream):
        self.kernel(obs_amax_u32, amax_history, fc1_norm_const, cursor, history_len, headroom).launch(grid=(1, 1, 1), block=(256, 1, 1), stream=stream)

    def run(self, obs_amax_u32, scale_state, stream):
        self.launch(
            obs_amax_u32.view(-1),
            scale_state.amax_history.view(-1),
            scale_state.fc1_norm_const.view(-1),
            scale_state.cursor.view(1),
            scale_state.history_len,
            float(scale_state.headroom),
            stream,
        )


class FastRouteTable:
    """Zero-allocation deterministic counting-sort route table + inverse map using warp-parallel match.any.sync."""

    def __init__(self, ep, ep_rank, max_tokens, k, first, local, rows, ids_off, inter_i, device, *, zero_saved: bool = True):
        self.ep = ep
        self.ep_rank = ep_rank
        self.rank_slots = max_tokens * k
        self.total_slots = ep * self.rank_slots
        self.first = first
        self.local = local
        self.rows = rows
        self.ids_off = ids_off
        self.zero_saved = zero_saved
        self.saved_a_words = inter_i // 16  # i // 2 bytes -> i // 16 int64 words per row
        self.saved_sf_words = inter_i // 128  # i // 16 bytes -> i // 128 int64 words per row
        # Power-of-two n_chunks <= 256 enables a single-pass parallel scan CTA per expert.
        self.warps_per_cta = 4
        if self.total_slots >= 262144:
            self.n_chunks = 256
        elif self.total_slots >= 32768:
            self.n_chunks = 128
        else:
            self.n_chunks = 32
        self.n_ctas = self.n_chunks // self.warps_per_cta
        # Round chunk_size up to a multiple of 32 so every warp step is coalesced.
        raw_chunk = (self.total_slots + self.n_chunks - 1) // self.n_chunks
        self.chunk_size = ((raw_chunk + 31) // 32) * 32
        self.all_ids = torch.empty(self.total_slots, dtype=torch.int32, device=device)
        # Contiguous [local, n_chunks] layout so each expert's chunk counts are coalesced in scan_chunks.
        self.block_hist = torch.empty((local, self.n_chunks), dtype=torch.int32, device=device)
        self.block_off = torch.empty((local, self.n_chunks), dtype=torch.int32, device=device)
        self.expert_starts = torch.empty(local, dtype=torch.int32, device=device)
        self.gather_hist_launch = cute.compile(
            self.run_gather_hist,
            _flat_fake(cutlass.Int64, ep, align=8),
            _flat_fake(cutlass.Int32, self.total_slots, align=16),
            _flat_fake(cutlass.Int32, local * self.n_chunks, align=4),
            make_fake_stream(use_tvm_ffi_env_stream=False),
            options="--enable-tvm-ffi",
        )
        self.scan_chunks_launch = cute.compile(
            self.run_scan_chunks,
            _flat_fake(cutlass.Int32, local * self.n_chunks, align=4),
            _flat_fake(cutlass.Int32, local * self.n_chunks, align=4),
            _flat_fake(cutlass.Int64, local, align=8),
            make_fake_stream(use_tvm_ffi_env_stream=False),
            options="--enable-tvm-ffi",
        )
        self.scan_experts_launch = cute.compile(
            self.run_scan_experts,
            _flat_fake(cutlass.Int64, local, align=8),
            _flat_fake(cutlass.Int32, local, align=4),
            _flat_fake(cutlass.Int64, local, align=8),
            make_fake_stream(use_tvm_ffi_env_stream=False),
            options="--enable-tvm-ffi",
        )
        self.scatter_launch = cute.compile(
            self.run_scatter,
            _flat_fake(cutlass.Int32, self.total_slots, align=16),
            _flat_fake(cutlass.Int32, local * self.n_chunks, align=4),
            _flat_fake(cutlass.Int32, local, align=4),
            _flat_fake(cutlass.Int64, local, align=8),
            _flat_fake(cutlass.Int64, local, align=8),
            _flat_fake(cutlass.Int64, rows, align=8),
            _flat_fake(cutlass.Int32, self.total_slots + 1, align=4),
            _flat_fake(cutlass.Int64, rows * self.saved_a_words, align=8) if zero_saved else None,
            _flat_fake(cutlass.Int64, rows * self.saved_sf_words, align=8) if zero_saved else None,
            make_fake_stream(use_tvm_ffi_env_stream=False),
            options="--enable-tvm-ffi",
        )

    @cute.kernel
    def gather_hist_kernel(self, peer_bases, all_ids, block_hist):
        tid = cute.arch.thread_idx()[0]
        warp = tid // 32
        lane = tid % 32
        lane_mask = (cutlass.Int32(1) << lane) - cutlass.Int32(1)
        chunk = cute.arch.block_idx()[0] * self.warps_per_cta + warp
        smem = SmemAllocator().allocate_tensor(cutlass.Int32, cute.make_layout(self.warps_per_cta * self.local), byte_alignment=16)
        wbase = warp * self.local
        i = lane
        while i < self.local:
            smem[wbase + i] = cutlass.Int32(0)
            i += 32
        cute.arch.sync_warp()
        start = chunk * self.chunk_size
        end = min(start + self.chunk_size, self.total_slots)
        base = start
        while base < end:
            slot = base + lane
            e_key = cutlass.Int32(-1)
            valid = cutlass.Boolean(False)
            if slot < end:
                peer = slot // self.rank_slots
                off = slot - peer * self.rank_slots
                src_ptr = cute.make_ptr(cutlass.Int32, peer_bases[peer] + self.ids_off, AddressSpace.gmem)
                raw_id = cute.arch.load(src_ptr + off, cutlass.Int32)
                all_ids[slot] = raw_id
                e = raw_id - self.first
                valid = (e >= 0) and (e < self.local)
                if valid:
                    e_key = e
            peer_mask = match_any_sync_all(e_key)
            intra_rank = cute.arch.popc(peer_mask & lane_mask)
            if valid and intra_rank == cutlass.Int32(0):
                smem[wbase + e_key] = smem[wbase + e_key] + cute.arch.popc(peer_mask)
            cute.arch.sync_warp()
            base += 32
        cute.arch.sync_warp()
        i = lane
        while i < self.local:
            block_hist[i * self.n_chunks + chunk] = smem[wbase + i]
            i += 32

    gather_hist_kernel.set_name_prefix("cudnn")

    @cute.jit
    def run_gather_hist(self, peer_bases, all_ids, block_hist, stream: cuda.CUstream):
        self.gather_hist_kernel(peer_bases, all_ids, block_hist).launch(grid=(self.n_ctas, 1, 1), block=(self.warps_per_cta * 32, 1, 1), stream=stream)

    @cute.kernel
    def scan_chunks_kernel(self, block_hist, block_off, counts):
        # One CTA per local expert performs a parallel Hillis-Steele exclusive scan over n_chunks (<= 256)
        # using ping-pong SMEM buffers so each load is consumed into a disjoint SMEM store before sync_threads.
        e = cute.arch.block_idx()[0]
        tid = cute.arch.thread_idx()[0]
        smem = SmemAllocator().allocate_tensor(cutlass.Int32, cute.make_layout(2 * self.n_chunks), byte_alignment=16)
        val = block_hist[e * self.n_chunks + tid]
        cur = val
        src_off = cutlass.Int32(0)
        dst_off = cutlass.Int32(self.n_chunks)
        smem[src_off + tid] = cur
        cute.arch.sync_threads()
        step = cutlass.Int32(1)
        while step < self.n_chunks:
            if tid >= step:
                cur = cur + smem[src_off + tid - step]
            smem[dst_off + tid] = cur
            cute.arch.sync_threads()
            tmp = src_off
            src_off = dst_off
            dst_off = tmp
            step = step * 2
        block_off[e * self.n_chunks + tid] = cur - val
        if tid == self.n_chunks - 1:
            counts[e] = cur.to(cutlass.Int64)

    scan_chunks_kernel.set_name_prefix("cudnn")

    @cute.jit
    def run_scan_chunks(self, block_hist, block_off, counts, stream: cuda.CUstream):
        self.scan_chunks_kernel(block_hist, block_off, counts).launch(grid=(self.local, 1, 1), block=(self.n_chunks, 1, 1), stream=stream)

    @cute.kernel
    def scan_experts_kernel(self, counts, expert_starts, ends):
        if cute.arch.thread_idx()[0] == 0:
            cur = cutlass.Int32(0)
            ex = cutlass.Int32(0)
            while ex < self.local:
                expert_starts[ex] = cur
                c = counts[ex].to(cutlass.Int32)
                cur = cur + ((c + cutlass.Int32(255)) // cutlass.Int32(256)) * cutlass.Int32(256)
                ends[ex] = cur.to(cutlass.Int64)
                ex += 1

    scan_experts_kernel.set_name_prefix("cudnn")

    @cute.jit
    def run_scan_experts(self, counts, expert_starts, ends, stream: cuda.CUstream):
        self.scan_experts_kernel(counts, expert_starts, ends).launch(grid=(1, 1, 1), block=(32, 1, 1), stream=stream)

    @cute.kernel
    def scatter_kernel(self, all_ids, block_off, expert_starts, counts, ends, route_slots, inverse, saved_a_i64, saved_sfa_i64):
        bid = cute.arch.block_idx()[0]
        tid = cute.arch.thread_idx()[0]
        warp = tid // 32
        lane = tid % 32
        lane_mask = (cutlass.Int32(1) << lane) - cutlass.Int32(1)
        chunk = bid * self.warps_per_cta + warp
        smem = SmemAllocator().allocate_tensor(cutlass.Int32, cute.make_layout(self.warps_per_cta * self.local), byte_alignment=16)
        wbase = warp * self.local
        i = lane
        while i < self.local:
            smem[wbase + i] = expert_starts[i] + block_off[i * self.n_chunks + chunk]
            i += 32
        cute.arch.sync_warp()
        start = chunk * self.chunk_size
        end = min(start + self.chunk_size, self.total_slots)
        base = start
        while base < end:
            slot = base + lane
            e_key = cutlass.Int32(-1)
            valid = cutlass.Boolean(False)
            if slot < end:
                e = all_ids[slot] - self.first
                valid = (e >= 0) and (e < self.local)
                if valid:
                    e_key = e
            peer_mask = match_any_sync_all(e_key)
            intra_rank = cute.arch.popc(peer_mask & lane_mask)
            base_pos = cutlass.Int32(0)
            if valid and intra_rank == cutlass.Int32(0):
                base_pos = smem[wbase + e_key]
                smem[wbase + e_key] = base_pos + cute.arch.popc(peer_mask)
            lowest_bit = peer_mask & (cutlass.Int32(0) - peer_mask)
            leader = cute.arch.popc(lowest_bit - cutlass.Int32(1))
            pos = cute.arch.shuffle_sync(base_pos, leader) + intra_rank
            if valid:
                route_slots[pos] = slot.to(cutlass.Int64)
                inverse[slot] = pos
            cute.arch.sync_warp()
            base += 32

        # Fill disjoint per-expert padding tails (route_slots=-1, saved_a/sfa=0) and trailing rows.
        block_threads = self.warps_per_cta * 32
        ex = bid
        while ex < self.local:
            pad_start = expert_starts[ex] + counts[ex].to(cutlass.Int32)
            pad_end = ends[ex].to(cutlass.Int32)
            p = pad_start + tid
            while p < pad_end:
                route_slots[p] = cutlass.Int64(-1)
                p += block_threads
            pad_rows = pad_end - pad_start
            if cutlass.const_expr(self.zero_saved):
                if pad_rows > cutlass.Int32(0):
                    a_total = cutlass.Int64(pad_rows) * cutlass.Int64(self.saved_a_words)
                    a_base = cutlass.Int64(pad_start) * cutlass.Int64(self.saved_a_words)
                    wi = cutlass.Int64(tid)
                    while wi < a_total:
                        saved_a_i64[a_base + wi] = cutlass.Int64(0)
                        wi += cutlass.Int64(block_threads)
                    sf_total = cutlass.Int64(pad_rows) * cutlass.Int64(self.saved_sf_words)
                    sf_base = cutlass.Int64(pad_start) * cutlass.Int64(self.saved_sf_words)
                    si = cutlass.Int64(tid)
                    while si < sf_total:
                        saved_sfa_i64[sf_base + si] = cutlass.Int64(0)
                        si += cutlass.Int64(block_threads)
            ex += self.n_ctas
        tail_start = ends[self.local - 1].to(cutlass.Int32)
        g_idx = tail_start + bid * block_threads + tid
        g_step = self.n_ctas * block_threads
        while g_idx < self.rows:
            route_slots[g_idx] = cutlass.Int64(-1)
            g_idx += g_step

    scatter_kernel.set_name_prefix("cudnn")

    @cute.jit
    def run_scatter(self, all_ids, block_off, expert_starts, counts, ends, route_slots, inverse, saved_a_i64, saved_sfa_i64, stream: cuda.CUstream):
        self.scatter_kernel(all_ids, block_off, expert_starts, counts, ends, route_slots, inverse, saved_a_i64, saved_sfa_i64).launch(
            grid=(self.n_ctas, 1, 1), block=(self.warps_per_cta * 32, 1, 1), stream=stream
        )

    def run(self, peer_bases, record, inverse, stream):
        self.gather_hist_launch(peer_bases, self.all_ids, self.block_hist.view(-1), stream)
        self.scan_chunks_launch(self.block_hist.view(-1), self.block_off.view(-1), record.valid_route_counts, stream)
        self.scan_experts_launch(record.valid_route_counts, self.expert_starts, record.expert_offsets, stream)
        self.scatter_launch(
            self.all_ids,
            self.block_off.view(-1),
            self.expert_starts,
            record.valid_route_counts,
            record.expert_offsets,
            record.route_slots,
            inverse,
            record.saved_a.view(torch.int64).view(-1) if self.zero_saved else None,
            record.saved_sfa.view(torch.int64).view(-1) if self.zero_saved else None,
            stream,
        )


class CheckPeerNorm:
    """Single-thread P2P check that all EP peers published the same FP32 input_norm (zero NCCL)."""

    def __init__(self, ep: int, norm_off: int):
        self.ep = ep
        self.norm_off = norm_off
        self.launch = cute.compile(
            self,
            _flat_fake(cutlass.Int64, ep, align=8),
            _flat_fake(cutlass.Uint8, 1, align=1),
            make_fake_stream(use_tvm_ffi_env_stream=False),
            options="--enable-tvm-ffi",
        )

    @cute.kernel
    def kernel(self, peer_bases, ok):
        ref_ptr = cute.make_ptr(cutlass.Float32, peer_bases[0] + cutlass.Int64(self.norm_off), AddressSpace.gmem)
        ref = cute.arch.load(ref_ptr, cutlass.Float32)
        same = cutlass.Uint8(1)
        for r in cutlass.range_constexpr(1, self.ep):
            p = cute.make_ptr(cutlass.Float32, peer_bases[r] + cutlass.Int64(self.norm_off), AddressSpace.gmem)
            if cute.arch.load(p, cutlass.Float32) != ref:
                same = cutlass.Uint8(0)
        ok[0] = same

    kernel.set_name_prefix("cudnn")

    @cute.jit
    def __call__(self, peer_bases, ok, stream: cuda.CUstream):
        self.kernel(peer_bases, ok).launch(grid=(1, 1, 1), block=(1, 1, 1), stream=stream)

    def run(self, peer_bases, ok, stream):
        self.launch(peer_bases, ok.view(torch.uint8).view(1), stream)


class FusedForward:
    def __init__(self, state):
        warn_experimental_api_once(_logger, "MoeEp(nvfp4_fused_forward=True)")
        dev, self.group = state.device, state.group
        self.t, self.h, self.i, self.k = t, h, i, k = state.max_tokens, state.h, state.i, state.k
        topo = state.topology
        self.ep = topo.ep_size
        self.local_experts = local = topo.experts_per_rank
        if h % 128 or i % 128 or k > 16 or local > 256:
            raise ValueError("fused NVFP4 forward requires H and I divisible by 128, top_k <= 16, and experts_per_rank <= 256")
        with torch.cuda.device(dev):
            max_clusters = int(cutlass.utils.HardwareInfo().get_max_active_clusters(2))
        from ._contracts import gather_training_preflight
        from ._nvfp4_compat import parse_fused_forward_env_overrides, resolve_default_ring_slots

        gather_bytes = self.ep * t * (h // 2 + h // 16)
        if self.ep > 1 and max_clusters >= 16:
            high_gather = gather_bytes >= 256 * 1024 * 1024 or (gather_bytes >= 120 * 1024 * 1024 and k * i <= 16384)
            default_gather_clusters = 3 if high_gather else 2
        else:
            default_gather_clusters = 0
        parse_error = None
        gc_val = 0
        combine_dedup = False
        phase_hint = None
        ring_token_blocks = None
        blocks_fc1 = ceil_div(2 * i, 256)
        blocks_fc2 = ceil_div(h, 256)
        mma_n = 128 if t <= 1024 else 256
        mma_tiler_mnk = (256, mma_n, 256)
        self.recompute_fc1 = bool(state.path.recompute_fc1)
        try:
            default_ring_slots = resolve_default_ring_slots(state.path)
            env_cfg = parse_fused_forward_env_overrides(
                default_gather_clusters=default_gather_clusters,
                default_ring_slots=default_ring_slots,
                ring_overlap=state.path.fc1_ring_overlap,
            )
            gc_val = max(0, min(int(env_cfg["gather_clusters"]), max_clusters - 1))
            launch_clusters = max_clusters - gc_val
            combine_dedup = bool(env_cfg["combine_dedup"]) and self.ep > 1 and mma_n == 256
            min_hint = minimum_phase_interleave_hint(
                blocks_fc1=blocks_fc1,
                blocks_fc2=blocks_fc2,
                launch_cluster_cnt_merge_as_preferred=launch_clusters,
            )
            hint_tag, hint_val = env_cfg["hint_mode"]
            if hint_tag == "unset":
                phase_hint = None if self.recompute_fc1 else max(2, min_hint)
            elif hint_tag == "empty":
                phase_hint = None
            else:
                phase_hint = max(int(hint_val), min_hint)
            requested_ring = env_cfg["ring_blocks"]
            if requested_ring is None or int(requested_ring) > 0:
                eff_hint = min_hint if phase_hint is None else phase_hint
                min_ring = minimum_phase_interleave_ring_token_blocks(
                    blocks_fc1=blocks_fc1,
                    blocks_fc2=blocks_fc2,
                    launch_cluster_cnt_merge_as_preferred=launch_clusters,
                    hint=eff_hint,
                )
                if requested_ring is None:
                    # Auto-size ring with 8-block headroom (min 32 blocks) to avoid wrap stalls and improve L2 locality;
                    # auto-disable when the bounded ring would not shrink the worst-case token/SF pools.
                    auto_candidate = max(32, min_ring + 8)
                    in_effect = ring_token_blocks_in_effect(
                        auto_candidate,
                        tokens_per_block=mma_n,
                        source_tokens=self.ep * t,
                        local_experts=local,
                        topk=k,
                        token_padding_block=64,
                        sf_padding_block=128,
                    )
                    ring_token_blocks = in_effect if in_effect > 0 else None
                else:
                    ring_token_blocks = max(int(requested_ring), min_ring)
        except BaseException as exc:
            parse_error = exc
        effective_env = (gc_val, combine_dedup, phase_hint, ring_token_blocks)
        if self.ep > 1:
            peer_env = gather_training_preflight(
                state.resolved,
                effective_env,
                device=dev,
                stage="NVFP4 fused forward env",
                error=parse_error,
            )
            if len(set(peer_env)) != 1:
                raise ValueError(
                    f"NVFP4 fused forward settings (gather_clusters, combine_dedup, hint, ring_blocks) must match across all EP ranks; got {peer_env}"
                )
        elif parse_error is not None:
            raise parse_error
        self.gather_clusters = gc_val
        launch_clusters = max_clusters - self.gather_clusters
        self.combine_dedup = combine_dedup
        self.out_align = 32 if self.combine_dedup else 16

        if self.combine_dedup:
            token_back_mode = "standalone_warps" if ring_token_blocks else "reuse_dispatch_warps"
            token_in_flag_batch = 1
        else:
            token_back_mode = "epi_warps"
            token_in_flag_batch = 1 if (t <= 1024 or (not self.recompute_fc1 and (h < 1024 or i < 1024))) else 4

        problem = ProblemDesc(
            dict(
                expert_count=local * self.ep,
                intermediate_gateup_size=2 * i,
                hidden_size=h,
                quant_kind="nvfp4",
                a_major_mode=OperandMajorMode.K,
                b_major_mode=OperandMajorMode.K,
                combine_format=CombineFormat.parse("bf16"),
                gate_up_clamp=state.path.gate_up_clamp,
                world_size=self.ep,
                topk=k,
                topk_index_dtype=cutlass.Int64,
                max_tokens_per_rank=t,
                apply_topk_at_fc1=True,
            )
        )
        impl_dict = dict(
            save_training=not self.recompute_fc1,
            mma_tiler_mnk=mma_tiler_mnk,
            cluster_shape_mn=(2, 1),
            use_2cta_instrs=True,
            schedule_policy=("phase_interleave", phase_hint),
            token_padding_block=64,
            sf_padding_block=128,
            work_id_mode="atomic_counter",
            fc2_use_bulk=True,
            epi_async_release=True,
            epi_flag_batches=(1, 1),
            launch_cluster_count=launch_clusters,
            token_in_flag_batch=token_in_flag_batch,
            token_back_mode=token_back_mode,
            reduce_topk_in_kernel=False,
            nvlink_barrier_mode="lockfree_double_buffered",
            sm_arch="sm_100",
        )
        if ring_token_blocks is not None:
            impl_dict["ring_token_blocks"] = ring_token_blocks
        if self.combine_dedup:
            impl_dict["combine_dedup"] = True
        impl = ImplDesc(impl_dict)
        self.kernel = BlockScaledSwapAbMegaMoeKernel(problem, impl)
        lbytes, sbytes = self.kernel.get_workspace_sizes()
        tbytes = self.kernel.get_tmp_buffer_bytes()
        sf_pitch = self.kernel.token_comm.activation_sf_hidden_padded
        # Keep only peer-accessed tensors inside the symmetric arena; output_activation is local-only.
        sizes = (t * h // 2, t * sf_pitch, t * k * 4, t * k * 4, sbytes, 4)
        chunk_offsets = []
        offset = 0
        for nbytes in sizes:
            chunk_offsets.append(offset)
            offset += (nbytes + 255) // 256 * 256
        arena_size = offset
        self.handle = None
        if self.ep > 1:
            self.arena = symm.empty(arena_size, dtype=torch.uint8, device=dev)
            self.handle = symm.rendezvous(self.arena, self.group)
            peer_addrs = [self.handle.get_buffer(r, (arena_size,), torch.uint8).data_ptr() for r in range(self.ep)]
            offsets = tuple(addr - self.arena.data_ptr() for addr in peer_addrs)
        else:
            self.arena = torch.empty(arena_size, dtype=torch.uint8, device=dev)
            peer_addrs = [self.arena.data_ptr()]
            offsets = (0,)
        self.arena.zero_()
        self.peer_bases = torch.tensor(peer_addrs, dtype=torch.int64, device=dev)
        self.local = torch.zeros(lbytes, dtype=torch.uint8, device=dev)
        self.tmp = torch.empty(max(tbytes, 128), dtype=torch.uint8, device=dev)
        chunks = [self.arena[off : off + nbytes] for off, nbytes in zip(chunk_offsets, sizes)]
        data, scale, prob, ids_i32, shared, norm_slot = chunks
        self.data = data.view(t, h // 2)
        self.wire_sf = scale.view(torch.float8_e4m3fn).view(t, sf_pitch)
        self.scale = self.wire_sf if sf_pitch == h // 16 else torch.empty((t, h // 16), device=dev, dtype=torch.float8_e4m3fn)
        self.prob = prob.view(torch.float32).view(t, k)
        self.ids_i32 = ids_i32.view(torch.int32).view(t, k)
        self.norm_slot = norm_slot.view(torch.float32)
        self.indices = torch.empty((t, k), dtype=torch.int64, device=dev)
        self.inverse = torch.empty(t * self.ep * k + 1, device=dev, dtype=torch.int32)
        self.norm_ok = torch.ones((), device=dev, dtype=torch.bool)
        self.input_norm_cfg = state.path.input_norm
        self.fc1_norm_cfg = state.path.fc1_norm
        self.auto_input_norm = self.input_norm_cfg is None
        self.auto_fc1_norm = self.fc1_norm_cfg is None
        self.check_norm = CheckPeerNorm(self.ep, chunk_offsets[5]) if (self.ep > 1 and self.input_norm_cfg == "weights") else None
        self.alpha = torch.empty((3, local), device=dev, dtype=torch.float32)
        self._rt_in_norm = torch.ones((1,), device=dev, dtype=torch.float32)
        self._rt_fc1_norm = torch.zeros((local,), device=dev, dtype=torch.float32)
        if not self.auto_input_norm and self.input_norm_cfg != "weights":
            self._rt_in_norm.fill_(self.input_norm_cfg)
        if not self.auto_fc1_norm and self.fc1_norm_cfg != "weights":
            self._rt_fc1_norm.fill_(self.fc1_norm_cfg)
        self._x_amax = torch.empty((1,), device=dev, dtype=torch.float32) if self.auto_input_norm else None
        self._x_extrema = tuple(torch.empty((), dtype=torch.bfloat16, device=dev) for _ in range(2)) if self.auto_input_norm else None
        self._one = torch.ones((1,), device=dev, dtype=torch.float32) if self.auto_input_norm else None
        self._valid = torch.empty((1,), device=dev, dtype=torch.bool) if self.auto_input_norm else None
        self._pos = torch.empty((1,), device=dev, dtype=torch.bool) if self.auto_input_norm else None
        self._norm_ptrs = (self.peer_bases + chunk_offsets[5]) if (self.ep > 1 and self.auto_input_norm) else None
        self._peer_amax = (
            cute.compile(
                _peer_amax,
                _flat_fake(cutlass.Int64, self.ep, align=8),
                _flat_fake(cutlass.Float32, 1, align=4),
                make_fake_stream(use_tvm_ffi_env_stream=False),
                options="--enable-tvm-ffi",
            )
            if (self.ep > 1 and self.auto_input_norm)
            else None
        )
        self.fc1_amax = torch.zeros((local,), device=dev, dtype=torch.uint32) if self.auto_fc1_norm else None
        self.update_scale_state = UpdateScaleState(local) if self.auto_fc1_norm else None
        # Lazy buffers: allocated only if caller uses logical weights or non-direct output.
        self.native_weights = None
        self.output = None
        self.device = dev
        fp4 = torch.float4_e2m1fn_x2
        base_args = dict(
            activation=self.data.view(fp4),
            activation_sf=self.wire_sf,
            fc1_alpha=self.alpha[0],
            fc2_alpha=self.alpha[1],
            fc1_norm_const=self.alpha[2],
            topk_indices=self.indices,
            topk_scores=self.prob,
        )
        if self.auto_fc1_norm:
            base_args["fc1_amax_out"] = self.fc1_amax
        self.args = {
            n: ct.from_dlpack(v, assumed_align=4 if n in ("fc1_alpha", "fc2_alpha", "fc1_norm_const", "fc1_amax_out") else 16).mark_layout_dynamic(
                leading_dim=ct.get_leading_dim(v)
            )
            for n, v in base_args.items()
        }

        def ptr(v):
            return cute.runtime.make_ptr(cutlass.Uint8, v.data_ptr(), AddressSpace.gmem, assumed_align=128)

        self.args.update(
            local_workspace=ptr(self.local),
            shared_workspace=ptr(shared),
            tmp_buffer=ptr(self.tmp),
            peer_rank_ptr_mapper_host=SymmetricBufferHost(base_address=self.arena.data_ptr(), offsets=offsets, rank=topo.ep_rank, max_ranks=self.ep),
        )
        if self.recompute_fc1:
            self.tape = torch.zeros(4, dtype=torch.int64, device=dev)
        else:
            self.tape = self.local.narrow(0, self.kernel._device_workspace.offset("fe.training_ptrs"), 32).view(torch.int64)
            self.tape[0].fill_(self.inverse.data_ptr())

        # Compile with zero-byte FakeTensors matching runtime ct.from_dlpack(...).mark_layout_dynamic(...) ABI.
        def fake_dlpack_2d(dtype, align):
            return make_fake_tensor(dtype, (cute.sym_int32(), cute.sym_int32()), (cute.sym_int64(), 1), assumed_align=align)

        def fake_dlpack_3d_w(dtype, align):
            return make_fake_tensor(
                dtype,
                (cute.sym_int32(), cute.sym_int32(), cute.sym_int32()),
                (cute.sym_int64(), 1, cute.sym_int64()),
                assumed_align=align,
            )

        compile_args = dict(
            self.args,
            fc1_weight=fake_dlpack_3d_w(cutlass.Float4E2M1FN, 16),
            fc1_weight_sf=fake_dlpack_2d(cutlass.Float8E4M3FN, 16),
            fc2_weight=fake_dlpack_3d_w(cutlass.Float4E2M1FN, 16),
            fc2_weight_sf=fake_dlpack_2d(cutlass.Float8E4M3FN, 16),
            output_activation=fake_dlpack_2d(cutlass.BFloat16, self.out_align),
        )
        self.compiled = cute.compile(self.kernel, **compile_args, stream=cuda.CUstream(torch.cuda.current_stream(dev).cuda_stream))

        # Prepared fast helper kernels.
        self.pack_x = FastForwardPackX(t, h, sf_pitch)
        self.stage_i32 = StageRoutesAndMeta(
            t,
            k,
            local,
            ids_is_int64=False,
            h=h,
            gate_up_clamp=state.path.gate_up_clamp,
            input_from_weights=self.input_norm_cfg == "weights",
            fc1_from_weights=self.fc1_norm_cfg == "weights",
            auto_fc1_norm=self.auto_fc1_norm,
        )
        self.gather_stream = torch.cuda.Stream(device=dev) if (self.ep > 1 and self.gather_clusters > 0) else None
        self.peer_gather = (
            FastPeerGatherX(
                self.ep,
                topo.ep_rank,
                t,
                h,
                sf_pitch,
                chunk_offsets[0],
                chunk_offsets[1],
                2 * self.gather_clusters if self.gather_clusters > 0 else 32,
            )
            if self.ep > 1
            else None
        )
        self.fast_route = FastRouteTable(
            self.ep, topo.ep_rank, t, k, topo.ep_rank * local, local, state.rows, chunk_offsets[3], i, dev, zero_saved=not self.recompute_fc1
        )

    def bind_weights(self, weights, output_tensor):
        from ._types import MoeEpNvfp4FusedForwardWeights

        fp4 = torch.float4_e2m1fn_x2
        if isinstance(weights, MoeEpNvfp4FusedForwardWeights):
            args = dict(self.args)
            for name in ("fc1_weight", "fc1_weight_sf", "fc2_weight", "fc2_weight_sf"):
                value = getattr(weights, name)
                v = value.view(torch.float8_e4m3fn) if name.endswith("_sf") else value.view(fp4).transpose(1, 2)
                args[name] = ct.from_dlpack(v, assumed_align=16).mark_layout_dynamic(leading_dim=ct.get_leading_dim(v))
            args["output_activation"] = ct.from_dlpack(output_tensor, assumed_align=self.out_align).mark_layout_dynamic(
                leading_dim=ct.get_leading_dim(output_tensor)
            )
            return args
        args = dict(self.args)
        if self.native_weights is None:
            self.native_weights = make_native_banks(self.local_experts, self.h, self.i, self.device)
        pack_weights(weights, self.native_weights)
        (w1, s1), (w2, s2) = self.native_weights
        for name, v in (
            ("fc1_weight", w1.view(fp4).transpose(1, 2)),
            ("fc1_weight_sf", s1.view(self.local_experts, -1)),
            ("fc2_weight", w2.view(fp4).transpose(1, 2)),
            ("fc2_weight_sf", s2.view(self.local_experts, -1)),
        ):
            args[name] = ct.from_dlpack(v, assumed_align=16).mark_layout_dynamic(leading_dim=ct.get_leading_dim(v))
        args["output_activation"] = ct.from_dlpack(output_tensor, assumed_align=self.out_align).mark_layout_dynamic(
            leading_dim=ct.get_leading_dim(output_tensor)
        )
        return args

    def forward(self, state, x, ids, prob, weights, record, *, scale_state=None):
        main = torch.cuda.current_stream(self.device)
        stream = cuda.CUstream(main.cuda_stream)
        n = x.shape[0]
        x = x.resolve_neg()
        ids = ids.resolve_neg()
        prob = prob.resolve_neg()
        x_in = x if (x.is_contiguous() and x.data_ptr() % 16 == 0) else x.clone(memory_format=torch.contiguous_format)
        ids_in = ids if (ids.is_contiguous() and ids.data_ptr() % ids.element_size() == 0) else ids.clone(memory_format=torch.contiguous_format)
        prob_in = prob if (prob.is_contiguous() and prob.data_ptr() % 4 == 0) else prob.clone(memory_format=torch.contiguous_format)

        fc31_alpha = weights.fc31_alpha.resolve_neg().contiguous().view(-1)
        fc2_alpha = weights.fc2_alpha.resolve_neg().contiguous().view(-1)
        fc1_norm_const = weights.fc1_norm_const.resolve_neg().contiguous().view(-1)
        w_input_norm = weights.input_norm.resolve_neg().contiguous().reshape(1)

        if self.auto_input_norm:
            local_slot = self.norm_slot if self.ep > 1 else self._x_amax
            if n > 0:
                lo, hi = torch.aminmax(x_in, out=self._x_extrema)
                torch.maximum(hi.view(1), lo.neg_().view(1), out=local_slot)
            else:
                local_slot.zero_()
            if self.ep > 1:
                self.handle.barrier()
                self._peer_amax(self._norm_ptrs, self._x_amax, stream)
            amax = self._x_amax
            torch.gt(amax, 0.0, out=self._valid)
            torch.le(amax, _FP32_MAX, out=self._pos)
            self._valid.logical_and_(self._pos)
            torch.where(self._valid, amax, self._one, out=self._rt_in_norm)
            self._rt_in_norm.reciprocal_().mul_(_AUTO_NORM_TARGET).clamp_(_AUTO_NORM_MIN, _AUTO_NORM_MAX)
            torch.where(self._valid, self._rt_in_norm, self._one, out=self._rt_in_norm)
            rt_in_norm = self._rt_in_norm
        elif self.input_norm_cfg == "weights":
            rt_in_norm = w_input_norm
        else:
            rt_in_norm = self._rt_in_norm

        if self.auto_fc1_norm:
            rt_fc1_norm = self._rt_fc1_norm if scale_state is None else scale_state.fc1_norm_const.view(-1)
        elif self.fc1_norm_cfg == "weights":
            rt_fc1_norm = fc1_norm_const
        else:
            rt_fc1_norm = self._rt_fc1_norm

        self.stage_i32.launch(
            ids_in.view(-1),
            prob_in.view(-1),
            self.indices.view(-1),
            self.ids_i32.view(-1),
            self.prob.view(-1),
            fc31_alpha,
            fc2_alpha,
            fc1_norm_const,
            w_input_norm,
            rt_in_norm,
            rt_fc1_norm,
            self.alpha.view(-1),
            record.activation_norms.view(-1),
            self.fc1_amax.view(-1) if self.auto_fc1_norm else None,
            self.tape,
            0 if self.recompute_fc1 else record.fc1_preact.data_ptr(),
            0 if self.recompute_fc1 else record.saved_a.data_ptr(),
            0 if self.recompute_fc1 else record.saved_sfa.data_ptr(),
            n * self.k,
            stream,
        )

        self.pack_x.run(x_in, rt_in_norm, self.data, self.wire_sf, self.scale, n, stream)

        if self.check_norm is not None:
            self.norm_slot.copy_(rt_in_norm)

        # One NVLink barrier publishes ids_i32, data, wire_sf (and norm_slot when checking peer weights) across all peers.
        if self.handle is not None:
            self.handle.barrier()

        if self.check_norm is not None:
            self.check_norm.run(self.peer_bases, self.norm_ok, stream)
            torch._assert_async(self.norm_ok, "TRT NVFP4 forward requires one checkpoint input scale across EP")

        direct_out = record.output.shape == (self.t, self.h) and record.output.is_contiguous() and record.output.data_ptr() % self.out_align == 0
        if direct_out:
            out_target = record.output
        else:
            if self.output is None:
                self.output = torch.empty((self.t, self.h), dtype=torch.bfloat16, device=self.device)
            out_target = self.output
        args = self.bind_weights(weights, out_target)

        # Launch non-blocking P2P NVLink pull of saved input payload & scales on reserved SMs (zero NCCL / zero gang-sync).
        # When recompute_fc1=True, self.compiled does not consume self.inverse or FastRouteTable outputs, so
        # running FastRouteTable on gstream behind FastPeerGatherX hides all 4 routing kernels behind MegaMoE.
        gstream = self.gather_stream if self.gather_stream is not None else main
        gather_async = self.peer_gather is not None and gstream is not main
        route_async = gather_async and self.recompute_fc1
        try:
            if self.peer_gather is not None:
                if gather_async:
                    gstream.wait_stream(main)
                    record.fc1_a.record_stream(gstream)
                    record.fc1_sfa.record_stream(gstream)
                    if route_async:
                        record.valid_route_counts.record_stream(gstream)
                        record.expert_offsets.record_stream(gstream)
                        record.route_slots.record_stream(gstream)
                        if self.inverse is not None:
                            self.inverse.record_stream(gstream)
                with torch.cuda.stream(gstream):
                    g_custream = cuda.CUstream(gstream.cuda_stream)
                    self.peer_gather.run(self.peer_bases, record.fc1_a, record.fc1_sfa, g_custream)
                    if route_async:
                        self.fast_route.run(self.peer_bases, record, self.inverse, g_custream)
            else:
                record.fc1_a.copy_(self.data)
                record.fc1_sfa.view(torch.uint8).copy_(self.scale.view(torch.uint8))

            if not route_async:
                self.fast_route.run(self.peer_bases, record, self.inverse, stream)
            self.compiled(**args, stream=stream)
        finally:
            if gather_async:
                main.wait_stream(gstream)
        if self.auto_fc1_norm and scale_state is not None:
            self.update_scale_state.run(self.fc1_amax, scale_state, stream)
        if gather_async and self.handle is not None:
            # Ensure all peers finished reading our self.data/wire_sf (and ids_i32 when route_async) before a back-to-back next forward overwrites them.
            self.handle.barrier()

        if not direct_out:
            record.output[:n].copy_(self.output[:n])
        return record.output[:n]

    def close(self):
        self.handle = None
        self.arena = None
        self.data = None
        self.wire_sf = None
        self.scale = None
        self.prob = None
        self.ids_i32 = None
        self.norm_slot = None
        self.peer_bases = None
        self.local = None
        self.tmp = None
        self.tape = None
        self.indices = None
        self.inverse = None
        self.norm_ok = None
        self.alpha = None
        self.native_weights = None
        self.output = None
        self.args = None
        self.compiled = None
        self.pack_x = None
        self.stage_i32 = None
        self.peer_gather = None
        self.fast_route = None
        self.check_norm = None
        self.gather_stream = None


class Nvfp4ForwardState:
    """Self-contained SM100+ NVFP4 MegaMoE forward runtime."""

    weight_storage_mode = "contiguous"

    def __init__(self, resolved, device):
        from ._config import MoeEpFc1WeightLayout, _required_padded_rows
        from ._nvfp4_compat import require_nvfp4_cutedsl
        from ._types import MoeEpNativeWeightStorageMode, MoeFormat

        require_nvfp4_cutedsl("Blackwell NVFP4 MoE forward", device)
        config = resolved.public_config
        self.path = config.data_path
        self.topology = resolved.topology
        self.group = config.parallel.ep_group
        self.resolved = resolved
        self.device = device
        model = config.model
        self.h, self.i, self.k = h, i, k = model.hidden_size, model.intermediate_size, model.top_k
        self.max_tokens = t = config.parallel.max_tokens_per_rank
        if t is None or t <= 0:
            raise ValueError("NVFP4 preparation requires a positive max_tokens_per_rank")
        e = self.topology.experts_per_rank
        if self.topology.ep_size not in (1, 8):
            raise ValueError("NVFP4 MegaMoE supports EP1 or one EP8 NVLink domain")
        if h % 128 or i % 128 or k > 16 or e > 256:
            raise ValueError("NVFP4 MegaMoE forward requires H and I divisible by 128, top_k <= 16, and experts_per_rank <= 256")
        if self.path.fc1_weight_layout is not MoeEpFc1WeightLayout.GATE_THEN_UP:
            raise ValueError("NVFP4 MegaMoE expects logical gate-then-up weights")
        if self.path.output_format is not MoeFormat.BF16 or self.path.combine_format is not MoeFormat.BF16 or not self.path.apply_topk_in_fc1:
            raise ValueError("NVFP4 MegaMoE requires BF16 output/combine and pre-FC2 routing")
        if config.training_weight_storage_mode is not MoeEpNativeWeightStorageMode.CONTIGUOUS or config.parallel.drop_on_overflow:
            raise ValueError("NVFP4 MegaMoE requires contiguous experts and dense routing")

        raw = t * k * self.topology.ep_size
        needed = _required_padded_rows(raw, experts_per_rank=e, padding_block=TILE)
        self.rows = p = resolved.receive_capacity.physical_recv_pool_rows
        if p < needed or p % TILE:
            raise ValueError(f"NVFP4 physical_recv_pool_rows must cover {needed} rows in multiples of {TILE}")

        u8, sf, f32 = torch.uint8, torch.float8_e4m3fn, torch.float32
        self.requirements = {}

        def spec(name, shape, dtype):
            stride = torch.empty(shape, device="meta").stride()
            self.requirements[name] = (shape, stride, dtype, 16)

        self.compact_fc1_a = True
        self.recompute_fc1 = bool(self.path.recompute_fc1)
        fc1_a_rows = t * self.topology.ep_size
        spec("output", (t, h), torch.bfloat16)
        spec("fc1_a", (fc1_a_rows, h // 2), u8)
        spec("fc1_sfa", (fc1_a_rows, h // 16), sf)
        if not self.recompute_fc1:
            spec("fc1_preact", (p, 2 * i), f32)
            spec("saved_a", (p, i // 2), u8)
            spec("saved_sfa", (p, i // 16), sf)
        spec("route_slots", (p,), torch.int64)
        spec("valid_route_counts", (e,), torch.int64)
        spec("expert_offsets", (e,), torch.int64)
        spec("activation_norms", (e, 2), f32)

        self.buffers = {
            "output": torch.empty((t, h), dtype=torch.bfloat16, device=device),
        }
        self.fused = FusedForward(self)
        out_shape, out_stride, out_dtype, _ = self.requirements["output"]
        self.requirements["output"] = (out_shape, out_stride, out_dtype, self.fused.out_align)

    def public_requirements(self):
        return dict(self.requirements)

    def public_symmetric_buffers(self):
        return {"output": self.buffers["output"]}

    def gather(self, tensor, pad=0):
        if self.topology.ep_size == 1:
            return tensor.unsqueeze(0)
        parts = [torch.empty_like(tensor) for _ in range(self.topology.ep_size)]
        dist.all_gather(parts, tensor, group=self.group)
        return torch.stack(parts, dim=0)

    def forward(self, x, ids, prob, weights, out):
        from ._types import MoeEpNvfp4ForwardWeights, MoeEpNvfp4FusedForwardWeights, MoeEpTrainingForwardOutputs, MoeFormat
        from ._validation import _validate_named_buffers, validate_readonly_against_outputs, validate_training_input

        if not isinstance(x, torch.Tensor) or x.dtype != torch.bfloat16:
            raise TypeError(f"NVFP4 MegaMoE forward expects a BF16 torch.Tensor activation; got {type(x).__name__} ({getattr(x, 'dtype', None)})")
        if not isinstance(weights, (MoeEpNvfp4ForwardWeights, MoeEpNvfp4FusedForwardWeights)):
            raise TypeError(f"expected MoeEpNvfp4ForwardWeights or MoeEpNvfp4FusedForwardWeights, got {type(weights).__name__}")
        if not isinstance(out, MoeEpTrainingForwardOutputs):
            raise TypeError(f"expected MoeEpTrainingForwardOutputs, got {type(out).__name__}")
        e_exp = self.topology.experts_per_rank
        h_exp = self.h
        i_exp = self.i
        if isinstance(weights, MoeEpNvfp4FusedForwardWeights):
            if weights.fc1_weight.device != self.device:
                raise ValueError(f"NVFP4 forward weights reside on {weights.fc1_weight.device}, expected {self.device}")
            if tuple(weights.fc1_weight.shape) != (e_exp, 2 * i_exp, h_exp // 2) or tuple(weights.fc2_weight.shape) != (e_exp, h_exp, i_exp // 2):
                raise ValueError(
                    f"NVFP4 fused forward weight shapes {tuple(weights.fc1_weight.shape)} / {tuple(weights.fc2_weight.shape)} "
                    f"do not match prepared plan (E_local={e_exp}, H={h_exp}, I={i_exp})"
                )
        else:
            if weights.fc1.device != self.device or weights.fc2.device != self.device:
                raise ValueError(f"NVFP4 forward weights reside on {weights.fc1.device} / {weights.fc2.device}, expected {self.device}")
            if weights.fc1.format is not MoeFormat.NVFP4 or weights.fc2.format is not MoeFormat.NVFP4 or weights.fc1.axis != 2 or weights.fc2.axis != 2:
                raise ValueError("NVFP4 forward weights must use MoeFormat.NVFP4 with K-axis (axis=2) packing")
            if tuple(weights.fc1.shape) != (e_exp, 2 * i_exp, h_exp) or tuple(weights.fc2.shape) != (e_exp, h_exp, i_exp):
                raise ValueError(
                    f"NVFP4 forward weight shapes {tuple(weights.fc1.shape)} / {tuple(weights.fc2.shape)} "
                    f"do not match prepared plan (E_local={e_exp}, H={h_exp}, I={i_exp})"
                )
        validate_training_input(
            self.resolved,
            "activation",
            x,
            ids,
            prob,
            device=self.device,
            validate_expert_ids=self.resolved.public_config.validation_mode == "strict",
        )
        req_keys = ("output", "fc1_a", "fc1_sfa", "route_slots", "valid_route_counts", "expert_offsets", "activation_norms")
        if self.recompute_fc1:
            for unused in ("fc1_preact", "saved_a", "saved_sfa"):
                if getattr(out, unused) is not None:
                    raise ValueError(f"out.{unused} must be None when recompute_fc1=True")
        else:
            req_keys = (*req_keys, "fc1_preact", "saved_a", "saved_sfa")
        req_sub = {k: self.requirements[k] for k in req_keys}
        _validate_named_buffers({k: getattr(out, k) for k in req_keys}, req_sub, device=self.device)
        readonly = {"activation": x, "topk_idx": ids, "topk_weights": prob}
        if isinstance(weights, MoeEpNvfp4FusedForwardWeights):
            readonly["weights.fc1_weight"] = weights.fc1_weight
            readonly["weights.fc1_weight_sf"] = weights.fc1_weight_sf
            readonly["weights.fc2_weight"] = weights.fc2_weight
            readonly["weights.fc2_weight_sf"] = weights.fc2_weight_sf
        else:
            readonly["weights.fc1.data"] = weights.fc1.data
            readonly["weights.fc1.scale"] = weights.fc1.scale
            readonly["weights.fc2.data"] = weights.fc2.data
            readonly["weights.fc2.scale"] = weights.fc2.scale
        for name in _FORWARD_SCALES:
            readonly[f"weights.{name}"] = getattr(weights, name)
        validate_readonly_against_outputs(readonly, {k: getattr(out, k) for k in req_keys})
        return self.fused.forward(self, x, ids, prob, weights, out)

    def close(self):
        with torch.cuda.device(self.device):
            if self.fused is not None:
                self.fused.close()
                self.fused = None
            self.buffers.clear()
