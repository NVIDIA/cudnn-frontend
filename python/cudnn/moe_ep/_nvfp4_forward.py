# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Expert-grouped forward for one peer-mapped NVLink domain."""

import cutlass
from cutlass import cute
from cutlass.cute.runtime import make_fake_compact_tensor, make_fake_stream
from cuda.bindings import driver as cuda
import torch

from cudnn._cutlass_compat import AddressSpace
from cudnn.quantize.nvfp4_training.primitives import atomic_max_u32_addr, redux_max_u32
from ._nvfp4 import mma_operand
from ._nvfp4_pack import _forward_scale, _gate_values
from ._nvfp4_peer import PeerKernels

_AUTO_NORM_TARGET = 672.0
_AUTO_NORM_MIN = 2.0**-30
_AUTO_NORM_MAX = 2.0**30
_FP32_MAX = 3.4028234663852886e38


def _vector(dtype, length):
    return make_fake_compact_tensor(dtype, (length,), stride_order=(0,), assumed_align=dtype.width // 8)


def _checkpoint_scale():
    return cute.runtime.make_fake_tensor(cutlass.Float32, (cute.sym_int64(),), stride=(cute.sym_int64(),), assumed_align=4)


class ForwardPack:
    """Produce both the saved logical scales and the MMA scale layout in one pass."""

    def __init__(self, state, tiles, *, swiglu):
        self.swiglu = swiglu
        self.limit = state.path.gate_up_clamp
        self.width = state.i if swiglu else state.h
        self.h = state.h
        self.tokens, self.k = state.max_tokens, state.k
        self.rows = tiles * 256
        device = state.device
        self.data = torch.empty((self.rows, self.width // 2), dtype=torch.uint8, device=device)
        self.scales = torch.empty((1, self.rows // 128, self.width // 64, 32, 4, 4), dtype=torch.float8_e4m3fn, device=device)
        f, l, u = cutlass.Float32, cutlass.Int64, cutlass.Float8E4M3FN
        self.launch = cute.compile(
            self,
            _vector(l, state.topology.ep_size),
            _vector(l, cute.sym_int64()),
            _vector(l, tiles),
            _vector(l, 2),
            cutlass.Int32(0),
            _vector(f, self.rows),
            _checkpoint_scale(),
            _checkpoint_scale() if swiglu else None,
            _vector(f, self.rows * 2 * self.width) if swiglu else None,
            _vector(f, cute.sym_int64()) if swiglu else None,
            _vector(l, cute.sym_int64()),
            _vector(u, cute.sym_int64()),
            _vector(l, self.data.numel() // 8),
            _vector(u, self.scales.numel()),
            make_fake_stream(use_tvm_ffi_env_stream=False),
            options="--enable-tvm-ffi",
        )

    @cute.kernel
    def kernel(self, peers, slots, owners, bounds, base, prob, norm, alpha, acc, pre, saved_data, saved_sf, data, sf):
        tid = cute.arch.thread_idx()[0]
        job = cute.arch.block_idx()[0] * 128 + tid
        groups = self.width // 16
        live = min(self.rows, (bounds[1] - base) * 256)
        while job < live * groups:
            row, block = job // groups, job % groups
            global_row = cutlass.Int64(base) * 256 + row
            expert = owners[row // 256]
            vals = cute.make_rmem_tensor((16,), cutlass.Float32)
            if cutlass.const_expr(self.swiglu):
                scale = alpha[expert]
                p = prob[row]
                at = row * 2 * self.width + block * 16
                saved = global_row * 2 * self.width + block * 16
                gate = cute.make_rmem_tensor((16,), cutlass.Float32)
                up = cute.make_rmem_tensor((16,), cutlass.Float32)
                cute.autovec_copy(cute.make_tensor((acc.iterator + at).align(16), cute.make_layout(16)), gate)
                cute.autovec_copy(cute.make_tensor((acc.iterator + at + self.width).align(16), cute.make_layout(16)), up)
                gate.store(gate.load() * scale)
                up.store(up.load() * scale)
                cute.autovec_copy(gate, cute.make_tensor((pre.iterator + saved).align(16), cute.make_layout(16)))
                cute.autovec_copy(up, cute.make_tensor((pre.iterator + saved + self.width).align(16), cute.make_layout(16)))
                for j in cutlass.range_constexpr(16):
                    gc, uc, sigmoid = _gate_values(gate[j], up[j], self.limit)
                    vals[j] = ((uc * gc) * sigmoid) * p
                encode = norm[expert]
            else:
                slot = slots[global_row]
                source = max(slot, cutlass.Int64(0))
                token = source // self.k
                addr = peers[token // self.tokens]
                vals.fill(0.0)
                if slot >= 0:
                    x = cute.make_ptr(cutlass.BFloat16, addr, AddressSpace.gmem)
                    src = x + (token % self.tokens) * self.h + block * 16
                    raw = cute.make_rmem_tensor((16,), cutlass.BFloat16)
                    cute.autovec_copy(cute.make_tensor(src.align(16), cute.make_layout(16)), raw)
                    vals.store(raw.load().to(cutlass.Float32))
                if block == 0:
                    p = cutlass.Float32(0)
                    if slot >= 0:
                        pptr = cute.make_ptr(cutlass.Float32, addr + self.tokens * self.h * 2, AddressSpace.gmem)
                        p = cute.arch.load(pptr + source % (self.tokens * self.k), cutlass.Float32)
                    prob[row] = p
                encode = norm[0]
            amax = cute.math.abs(vals.load()).reduce(cute.ReductionOp.MAX, cutlass.Float32(0), 0)
            rounded, pre_scale, inv = _forward_scale(amax, encode, not self.swiglu)
            packed = cute.make_rmem_tensor((16,), cutlass.Float4E2M1FN)
            packed.store(((vals.load() * pre_scale) * inv).to(cutlass.Float4E2M1FN))
            word = cute.recast_tensor(packed, cutlass.Int64)[0]
            data[job] = word
            saved_data[global_row * groups + block] = word
            saved_sf[global_row * groups + block] = rounded
            atom = row // 128 * (groups // 4) + block // 4
            sf[atom * 512 + row % 32 * 16 + row % 128 // 32 * 4 + block % 4] = rounded
            job += cute.arch.grid_dim()[0] * 128

    kernel.set_name_prefix("cudnn")

    @cute.jit
    def __call__(self, peers, slots, owners, bounds, base: cutlass.Int32, prob, norm, alpha, acc, pre, saved_data, saved_sf, data, sf, stream: cuda.CUstream):
        self.kernel(peers, slots, owners, bounds, base, prob, norm, alpha, acc, pre, saved_data, saved_sf, data, sf).launch(
            grid=(min(1024, self.rows * self.width // (16 * 128)), 1, 1), block=(128, 1, 1), stream=stream
        )


class ForwardReturn:
    def __init__(self, state, tiles):
        self.h, self.k, self.slots = state.h, state.k, state.max_tokens * state.k
        self.rows = tiles * 256
        self.dx_offset = PeerKernels(state.max_tokens, state.h, state.k).dx
        self.multi_rank = state.topology.ep_size > 1
        self.publish = cute.compile(
            self.put,
            _vector(cutlass.Int64, state.topology.ep_size),
            _vector(cutlass.Int64, cute.sym_int64()),
            _vector(cutlass.Int64, tiles),
            _vector(cutlass.Int64, 2),
            cutlass.Int32(0),
            _vector(cutlass.Float32, self.rows * self.h),
            _checkpoint_scale(),
            make_fake_stream(use_tvm_ffi_env_stream=False),
            options="--enable-tvm-ffi",
        )
        self.combine = cute.compile(
            self.reduce,
            _vector(cutlass.BFloat16, cute.sym_int64()),
            _vector(cutlass.BFloat16, cute.sym_int64()),
            cutlass.Int32(0),
            make_fake_stream(use_tvm_ffi_env_stream=False),
            options="--enable-tvm-ffi",
        )

    @cute.kernel
    def scatter(self, peers, slots, owners, bounds, base, acc, alpha):
        at = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
        words = self.h // 4
        live = min(self.rows, (bounds[1] - base) * 256)
        while at < live * words:
            row = at // words
            slot = slots[cutlass.Int64(base) * 256 + row]
            if slot >= 0:
                ptr = cute.make_ptr(cutlass.BFloat16, peers[slot // self.slots] + self.dx_offset, AddressSpace.gmem)
                scale = alpha[owners[row // 256]]
                raw = cute.make_rmem_tensor((4,), cutlass.Float32)
                result = cute.make_rmem_tensor((4,), cutlass.BFloat16)
                cute.autovec_copy(cute.make_tensor((acc.iterator + at * 4).align(16), cute.make_layout(4)), raw)
                result.store((raw.load() * scale).to(cutlass.BFloat16))
                dst = ptr + (slot % self.slots) * self.h + at % words * 4
                cute.autovec_copy(result, cute.make_tensor(dst.align(8), cute.make_layout(4)))
            at += cute.arch.grid_dim()[0] * 128

    scatter.set_name_prefix("cudnn")

    @cute.jit
    def put(self, peers, slots, owners, bounds, base: cutlass.Int32, acc, alpha, stream: cuda.CUstream):
        self.scatter(peers, slots, owners, bounds, base, acc, alpha).launch(grid=(min(1024, self.rows * self.h // 512), 1, 1), block=(128, 1, 1), stream=stream)

    @cute.kernel
    def sum_slots(self, values, out, count):
        at = cutlass.Int64(cute.arch.block_idx()[0]) * 128 + cute.arch.thread_idx()[0]
        while at < cutlass.Int64(count) * self.h:
            row = cutlass.Int64(at) // self.h
            first = row * self.k * self.h + at % self.h
            total = values[first].to(cutlass.Float32)
            if cutlass.const_expr(self.multi_rank):
                # The reference sums each BF16 route with zero on the other ranks.
                if total == 0.0:
                    total = cutlass.Float32(0)
            for slot in cutlass.range_constexpr(1, self.k):
                total += values[first + slot * self.h].to(cutlass.Float32)
            out[at] = total.to(cutlass.BFloat16)
            at += cute.arch.grid_dim()[0] * 128

    sum_slots.set_name_prefix("cudnn")

    @cute.jit
    def reduce(self, values, out, count: cutlass.Int32, stream: cuda.CUstream):
        self.sum_slots(values, out, count).launch(grid=(1024, 1, 1), block=(128, 1, 1), stream=stream)


class ForwardPreactAmax:
    """Save scaled FC1 preactivations and record exact per-expert finite amax(SwiGLU(pre) * p)."""

    def __init__(self, state, tiles):
        self.limit = state.path.gate_up_clamp
        self.width = state.i
        self.rows = tiles * 256
        f, l, u32 = cutlass.Float32, cutlass.Int64, cutlass.Uint32
        self.launch = cute.compile(
            self,
            _vector(l, tiles),
            _vector(l, 2),
            cutlass.Int32(0),
            _vector(f, self.rows),
            _vector(f, cute.sym_int64()),
            _checkpoint_scale(),
            _vector(f, self.rows * 2 * self.width),
            _vector(f, cute.sym_int64()),
            _vector(u32, state.topology.experts_per_rank),
            make_fake_stream(use_tvm_ffi_env_stream=False),
            options="--enable-tvm-ffi",
        )

    @cute.kernel
    def kernel(self, owners, bounds, base, prob, prob_all, alpha, acc, pre, a_amax_u32):
        tid = cute.arch.thread_idx()[0]
        lane = tid & cutlass.Int32(31)
        groups = self.width // 16
        live = min(self.rows, (bounds[1] - base) * 256)
        row = cute.arch.block_idx()[0]
        while row < live:
            global_row = cutlass.Int64(base) * 256 + row
            expert = owners[row // 256]
            scale = alpha[expert]
            p = prob[row]
            if tid == 0:
                prob_all[global_row] = p
            thread_max_u32 = cutlass.Uint32(0)
            block = tid
            while block < groups:
                at = cutlass.Int64(row) * (2 * self.width) + block * 16
                saved = global_row * 2 * self.width + block * 16
                gate = cute.make_rmem_tensor((16,), cutlass.Float32)
                up = cute.make_rmem_tensor((16,), cutlass.Float32)
                cute.autovec_copy(cute.make_tensor((acc.iterator + at).align(16), cute.make_layout(16)), gate)
                cute.autovec_copy(cute.make_tensor((acc.iterator + at + self.width).align(16), cute.make_layout(16)), up)
                gate.store(gate.load() * scale)
                up.store(up.load() * scale)
                cute.autovec_copy(gate, cute.make_tensor((pre.iterator + saved).align(16), cute.make_layout(16)))
                cute.autovec_copy(up, cute.make_tensor((pre.iterator + saved + self.width).align(16), cute.make_layout(16)))
                vals = cute.make_rmem_tensor((16,), cutlass.Float32)
                for j in cutlass.range_constexpr(16):
                    gc, uc, sigmoid = _gate_values(gate[j], up[j], self.limit)
                    vals[j] = ((uc * gc) * sigmoid) * p
                amax = cute.math.abs(vals.load()).reduce(cute.ReductionOp.MAX, cutlass.Float32(0), 0)
                bits = cutlass.Uint32(cutlass.Float32(amax).bitcast(cutlass.Uint32) & cutlass.Uint32(0x7FFFFFFF))
                safe_bits = cutlass.Uint32(cutlass.select_(bits < cutlass.Uint32(0x7F800000), bits, cutlass.Uint32(0)))
                thread_max_u32 = cutlass.Uint32(cutlass.select_(safe_bits > thread_max_u32, safe_bits, thread_max_u32))
                block += 128
            warp_max_u32 = redux_max_u32(thread_max_u32)
            if lane == cutlass.Int32(0):
                if warp_max_u32 > cutlass.Uint32(0):
                    addr = a_amax_u32.iterator.toint() + cutlass.Int64(expert) * cutlass.Int64(4)
                    atomic_max_u32_addr(addr, warp_max_u32)
            row += cute.arch.grid_dim()[0]

    kernel.set_name_prefix("cudnn")

    @cute.jit
    def __call__(self, owners, bounds, base: cutlass.Int32, prob, prob_all, alpha, acc, pre, a_amax_u32, stream: cuda.CUstream):
        self.kernel(owners, bounds, base, prob, prob_all, alpha, acc, pre, a_amax_u32).launch(
            grid=(min(1024, self.rows), 1, 1), block=(128, 1, 1), stream=stream
        )


class ForwardPackAFromPreact:
    """Quantize saved FC1 preactivations via SwiGLU * p using exact per-expert fc1_norm."""

    def __init__(self, state, tiles, data, scales):
        self.limit = state.path.gate_up_clamp
        self.width = state.i
        self.rows = tiles * 256
        f, l, u = cutlass.Float32, cutlass.Int64, cutlass.Float8E4M3FN
        self.launch = cute.compile(
            self,
            _vector(l, tiles),
            _vector(l, 2),
            cutlass.Int32(0),
            _vector(f, cute.sym_int64()),
            _checkpoint_scale(),
            _vector(f, cute.sym_int64()),
            _vector(l, cute.sym_int64()),
            _vector(u, cute.sym_int64()),
            _vector(l, data.numel() // 8),
            _vector(u, scales.numel()),
            make_fake_stream(use_tvm_ffi_env_stream=False),
            options="--enable-tvm-ffi",
        )

    @cute.kernel
    def kernel(self, owners, bounds, base, prob_all, norm, pre, saved_data, saved_sf, data, sf):
        tid = cute.arch.thread_idx()[0]
        job = cute.arch.block_idx()[0] * 128 + tid
        groups = self.width // 16
        live = min(self.rows, (bounds[1] - base) * 256)
        while job < live * groups:
            row, block = job // groups, job % groups
            global_row = cutlass.Int64(base) * 256 + row
            expert = owners[row // 256]
            p = prob_all[global_row]
            saved = global_row * 2 * self.width + block * 16
            gate = cute.make_rmem_tensor((16,), cutlass.Float32)
            up = cute.make_rmem_tensor((16,), cutlass.Float32)
            cute.autovec_copy(cute.make_tensor((pre.iterator + saved).align(16), cute.make_layout(16)), gate)
            cute.autovec_copy(cute.make_tensor((pre.iterator + saved + self.width).align(16), cute.make_layout(16)), up)
            vals = cute.make_rmem_tensor((16,), cutlass.Float32)
            for j in cutlass.range_constexpr(16):
                gc, uc, sigmoid = _gate_values(gate[j], up[j], self.limit)
                vals[j] = ((uc * gc) * sigmoid) * p
            encode = norm[expert]
            amax = cute.math.abs(vals.load()).reduce(cute.ReductionOp.MAX, cutlass.Float32(0), 0)
            rounded, pre_scale, inv = _forward_scale(amax, encode, False)
            packed = cute.make_rmem_tensor((16,), cutlass.Float4E2M1FN)
            packed.store(((vals.load() * pre_scale) * inv).to(cutlass.Float4E2M1FN))
            word = cute.recast_tensor(packed, cutlass.Int64)[0]
            data[job] = word
            saved_data[global_row * groups + block] = word
            saved_sf[global_row * groups + block] = rounded
            atom = row // 128 * (groups // 4) + block // 4
            sf[atom * 512 + row % 32 * 16 + row % 128 // 32 * 4 + block % 4] = rounded
            job += cute.arch.grid_dim()[0] * 128

    kernel.set_name_prefix("cudnn")

    @cute.jit
    def __call__(self, owners, bounds, base: cutlass.Int32, prob_all, norm, pre, saved_data, saved_sf, data, sf, stream: cuda.CUstream):
        self.kernel(owners, bounds, base, prob_all, norm, pre, saved_data, saved_sf, data, sf).launch(
            grid=(min(1024, self.rows * self.width // (16 * 128)), 1, 1), block=(128, 1, 1), stream=stream
        )


class ExpertForward:
    """Two grouped GEMMs over a bounded window. Route counts remain device data."""

    def __init__(self, state):
        h, i, dev = state.h, state.i, state.device
        cap = state.rows // 256
        # Amortize launches on long batches while bounding the FP32 accumulator scratch.
        max_tiles = 128 if state.max_tokens * state.k >= 131072 else 32
        self.tiles = min(max_tiles, 1 << (cap.bit_length() - 1))
        rows = self.tiles * 256
        groups = (cap + self.tiles - 1) // self.tiles
        self.starts = torch.arange(groups * self.tiles, device=dev) * 256
        self.owners = torch.empty_like(self.starts)
        self.bounds = torch.zeros(2, device=dev, dtype=torch.int64)
        self.prob = torch.empty(rows, device=dev, dtype=torch.float32)
        self.x = ForwardPack(state, self.tiles, swiglu=False)
        self.input_norm_cfg = state.path.input_norm
        self.fc1_norm_cfg = state.path.fc1_norm
        self.auto_input_norm = self.input_norm_cfg is None
        self.auto_fc1_norm = self.fc1_norm_cfg is None
        if self.auto_fc1_norm:
            self.act = None
            self.act_data = torch.empty((rows, i // 2), dtype=torch.uint8, device=dev)
            self.act_scales = torch.empty((1, rows // 128, i // 64, 32, 4, 4), dtype=torch.float8_e4m3fn, device=dev)
        else:
            self.act = ForwardPack(state, self.tiles, swiglu=True)
            self.act_data = self.act.data
            self.act_scales = self.act.scales
        self.ret = ForwardReturn(state, self.tiles)
        e = state.topology.experts_per_rank
        self.local_experts = e
        self._rt_in_norm = torch.ones((1,), device=dev, dtype=torch.float32)
        self._rt_fc1_norm = torch.ones((e,), device=dev, dtype=torch.float32)
        self._rt_fc31_alpha = torch.empty((e,), device=dev, dtype=torch.float32)
        self._rt_fc2_alpha = torch.empty((e,), device=dev, dtype=torch.float32)
        self._one = torch.ones((1,), device=dev, dtype=torch.float32)
        self._valid = torch.empty((1,), device=dev, dtype=torch.bool)
        self._pos = torch.empty((1,), device=dev, dtype=torch.bool)
        if self.auto_fc1_norm:
            self.prob_all = torch.empty(state.rows, device=dev, dtype=torch.float32)
            self.a_amax_u32 = torch.zeros((e,), device=dev, dtype=torch.uint32)
            self._e_valid = torch.empty((e,), device=dev, dtype=torch.bool)
            self._e_pos = torch.empty((e,), device=dev, dtype=torch.bool)
            self._e_one = torch.ones((e,), device=dev, dtype=torch.float32)
            self.preact_amax = ForwardPreactAmax(state, self.tiles)
            self.act_from_preact = ForwardPackAFromPreact(state, self.tiles, self.act_data, self.act_scales)
        else:
            self.prob_all = None
            self.a_amax_u32 = None
            self.preact_amax = None
            self.act_from_preact = None
        self.g1, self.g2 = (state.gemms[256, n, k] for n, k in ((2 * i, h), (h, i)))
        for gemm, n, k in ((self.g1, 2 * i, h), (self.g2, h, i)):
            if not hasattr(gemm, "expert_sf"):
                gemm.prepare_expert_bank(e, n, k, dev)
        self.fc1 = self.g1.compile_dgrad(e, 2 * i, h, self.tiles, live=True)
        self.fc2 = self.g2.compile_dgrad(e, h, i, self.tiles, live=True)
        self.acc1, self.acc2 = [torch.empty((1, rows, n), device=dev, dtype=torch.float32).permute(1, 2, 0) for n in (2 * i, h)]

    def run(self, exchange, x, p, weights, record):
        count = x.shape[0]
        stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
        exchange.dy[:count].copy_(x)
        exchange.prob[:count].copy_(p)
        if self.auto_input_norm:
            if count > 0:
                lo, hi = torch.aminmax(x, out=exchange.dy_extrema)
                torch.maximum(hi.view(1), lo.neg_().view(1), out=exchange.local_amax)
            else:
                exchange.local_amax.zero_()
        if exchange.handle is not None:
            exchange.handle.barrier()
        if self.auto_input_norm and exchange.peer_amax is not None:
            exchange.peer_amax(exchange.amax_ptrs, exchange.dy_amax, stream)
        torch.searchsorted(record.expert_offsets, self.starts, right=True, out=self.owners)
        torch.div(record.expert_offsets[-1], 256, rounding_mode="floor", out=self.bounds[1])
        (bank1, sf1), (bank2, sf2) = self.g1.bind_dgrad(weights.fc1), self.g2.bind_dgrad(weights.fc2)
        # CuTe sees storage and strides. Materialize a lazy negative sign on the
        # calling stream so replay observes updates to the checkpoint storage.
        w_in_norm = weights.input_norm.resolve_neg().view(1)
        w_fc1_norm = weights.fc1_norm_const.resolve_neg()
        w_alpha1 = weights.fc31_alpha.resolve_neg()
        w_alpha2 = weights.fc2_alpha.resolve_neg()

        if self.auto_input_norm:
            amax = exchange.dy_amax
            torch.gt(amax, 0.0, out=self._valid)
            torch.le(amax, _FP32_MAX, out=self._pos)
            self._valid.logical_and_(self._pos)
            torch.where(self._valid, amax, self._one, out=self._rt_in_norm)
            self._rt_in_norm.reciprocal_().mul_(_AUTO_NORM_TARGET).clamp_(_AUTO_NORM_MIN, _AUTO_NORM_MAX)
            torch.where(self._valid, self._rt_in_norm, self._one, out=self._rt_in_norm)
            norm1 = self._rt_in_norm
            torch.mul(w_alpha1, w_in_norm, out=self._rt_fc31_alpha)
            self._rt_fc31_alpha.div_(norm1)
            alpha1 = self._rt_fc31_alpha
        elif self.input_norm_cfg == "weights":
            norm1 = w_in_norm
            alpha1 = w_alpha1
        else:
            self._rt_in_norm.fill_(self.input_norm_cfg)
            norm1 = self._rt_in_norm
            torch.mul(w_alpha1, w_in_norm, out=self._rt_fc31_alpha)
            self._rt_fc31_alpha.div_(norm1)
            alpha1 = self._rt_fc31_alpha

        record.activation_norms[:, 0].copy_(norm1.reshape(()))
        slots = record.route_slots

        def packs(data, sf):
            return data.view(torch.int64).view(-1), sf.view(-1)

        x_record = packs(record.fc1_a, record.fc1_sfa)
        a_record = packs(record.saved_a, record.saved_sfa)
        x_pack = packs(self.x.data, self.x.scales)
        a_pack = packs(self.act_data, self.act_scales)

        if self.auto_fc1_norm:
            # Pass 1: FC1 -> save preactivations & exact per-expert finite amax(SwiGLU(pre) * p).
            self.a_amax_u32.zero_()
            for base in range(0, self.starts.numel(), self.tiles):
                owners = self.owners[base : base + self.tiles]
                route = exchange.ptrs, slots, owners, self.bounds, base
                self.x.launch(*route, self.prob, norm1, None, None, None, *x_record, *x_pack, stream)
                self.fc1(mma_operand(self.x.data), bank1, self.x.scales, sf1, self.acc1, self.g1.amax, stream, owners, self.bounds, base)
                self.preact_amax.launch(
                    owners, self.bounds, base, self.prob, self.prob_all, alpha1, self.acc1.view(-1), record.fc1_preact.view(-1), self.a_amax_u32, stream
                )
            a_amax = self.a_amax_u32.view(torch.float32)
            torch.gt(a_amax, 0.0, out=self._e_valid)
            torch.le(a_amax, _FP32_MAX, out=self._e_pos)
            self._e_valid.logical_and_(self._e_pos)
            torch.where(self._e_valid, a_amax, self._e_one, out=self._rt_fc1_norm)
            self._rt_fc1_norm.reciprocal_().mul_(_AUTO_NORM_TARGET).clamp_(_AUTO_NORM_MIN, _AUTO_NORM_MAX)
            torch.where(self._e_valid, self._rt_fc1_norm, self._e_one, out=self._rt_fc1_norm)
            norm2 = self._rt_fc1_norm
            torch.mul(w_alpha2, w_fc1_norm, out=self._rt_fc2_alpha)
            self._rt_fc2_alpha.div_(norm2)
            alpha2 = self._rt_fc2_alpha
            record.activation_norms[:, 1].copy_(norm2)
            # Pass 2: Quantize A with exact per-expert fc1_norm -> FC2 -> publish.
            for base in range(0, self.starts.numel(), self.tiles):
                owners = self.owners[base : base + self.tiles]
                route = exchange.ptrs, slots, owners, self.bounds, base
                self.act_from_preact.launch(owners, self.bounds, base, self.prob_all, norm2, record.fc1_preact.view(-1), *a_record, *a_pack, stream)
                self.fc2(mma_operand(self.act_data), bank2, self.act_scales, sf2, self.acc2, self.g2.amax, stream, owners, self.bounds, base)
                self.ret.publish(*route, self.acc2.view(-1), alpha2, stream)
        else:
            if self.fc1_norm_cfg == "weights":
                norm2 = w_fc1_norm
                alpha2 = w_alpha2
            else:
                self._rt_fc1_norm.fill_(self.fc1_norm_cfg)
                norm2 = self._rt_fc1_norm
                torch.mul(w_alpha2, w_fc1_norm, out=self._rt_fc2_alpha)
                self._rt_fc2_alpha.div_(norm2)
                alpha2 = self._rt_fc2_alpha
            record.activation_norms[:, 1].copy_(norm2)
            for base in range(0, self.starts.numel(), self.tiles):
                owners = self.owners[base : base + self.tiles]
                route = exchange.ptrs, slots, owners, self.bounds, base
                self.x.launch(*route, self.prob, norm1, None, None, None, *x_record, *x_pack, stream)
                self.fc1(mma_operand(self.x.data), bank1, self.x.scales, sf1, self.acc1, self.g1.amax, stream, owners, self.bounds, base)
                self.act.launch(*route, self.prob, norm2, alpha1, self.acc1.view(-1), record.fc1_preact.view(-1), *a_record, *a_pack, stream)
                self.fc2(mma_operand(self.act.data), bank2, self.act.scales, sf2, self.acc2, self.g2.amax, stream, owners, self.bounds, base)
                self.ret.publish(*route, self.acc2.view(-1), alpha2, stream)
        if exchange.handle is not None:
            exchange.handle.barrier()
        self.ret.combine(exchange.dx.view(torch.bfloat16).view(-1), record.output.view(-1), count, stream)
        return record.output[:count]
