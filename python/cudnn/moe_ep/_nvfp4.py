# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Blackwell W4A4 tile operands. Logical scales are grouped along the reduction axis."""

from __future__ import annotations

import os
import torch

from ._math import NVFP4_INVERSE_SPLIT


class MasterWeightPacker:
    """Reuse device FP32 constants over the tiles of one master-weight bank."""

    def __init__(self, norm, device):
        if isinstance(norm, torch.Tensor):
            self.norm = norm.to(dtype=torch.float32, device=device)
            self.input_factor = torch.where(self.norm > NVFP4_INVERSE_SPLIT, self.norm.new_full((), 512.0), 1.0)
        else:
            self.norm = torch.full((), norm, dtype=torch.float32, device=device)
            self.input_factor = 512.0 if norm > NVFP4_INVERSE_SPLIT else None
        self.fp4_max = self.norm.new_full((), 6.0)
        self.payload_norm = self.norm / self.input_factor if self.input_factor is not None else self.norm

    def __call__(self, x):
        blocks = x.float().unflatten(-1, (-1, 16))
        sf = (blocks.abs().amax(-1) * self.norm / self.fp4_max).clamp(max=448).to(torch.float8_e4m3fn)
        scale = sf.float()
        if self.input_factor is not None:
            blocks = blocks * self.input_factor
        value = blocks * torch.where(scale > 0, self.payload_norm / scale, 0.0).unsqueeze(-1)
        mag = value.abs()
        # At each midpoint select the code whose low bit is zero (RN-even).
        codes = (mag > 0.25).byte()
        for threshold, round_up in ((0.75, True), (1.25, False), (1.75, True), (2.5, False), (3.5, True), (5.0, False)):
            codes.add_(mag >= threshold if round_up else mag > threshold)
        codes.bitwise_or_(torch.signbit(value).byte() << 3)
        codes = codes.flatten(-2)
        return codes[..., ::2] | (codes[..., 1::2] << 4), sf


def pack(x, norm):
    """Return K-packed E2M1 bytes and unswizzled E4M3 scales."""
    return MasterWeightPacker(norm, x.device)(x)


def mma_operand(data):
    return data.view(torch.float4_e2m1fn_x2).unsqueeze(0).permute(1, 2, 0)


class TileGemm:
    """Prepared C = A @ B.T. The caller handles the two global factors in FP32."""

    def __init__(self, m, n, k, device, *, communication_sms=0):
        from cudnn.gemm.cutedsl.dense.amax.api import GemmAmaxSm100

        def sample(rows):
            data = torch.empty((rows, k // 2), dtype=torch.uint8, device=device)
            sf = torch.empty((1, (rows + 127) // 128, (k + 63) // 64, 32, 4, 4), dtype=torch.float8_e4m3fn, device=device)
            return mma_operand(data), sf

        a, sfa = sample(m)
        b, sfb = sample(n)
        self.output = torch.empty((1, m, n), dtype=torch.float32, device=device).permute(1, 2, 0)
        self.amax = torch.zeros((1, 1, 1), dtype=torch.float32, device=device)
        self.op = GemmAmaxSm100(a, b, sfa, sfb, self.output, self.amax, sf_vec_size=16)
        self.communication_sms = communication_sms
        self.op.num_cluster_overlap_margin = max(self.op.num_cluster_overlap_margin, communication_sms)
        self.blocked_a = sfa
        self.padded_a = torch.zeros((sfa.shape[1] * 128, sfa.shape[2] * 4), dtype=torch.uint8, device=device)
        self.op.check_support()

    def prepare_expert_bank(self, experts, n, k, device):
        self.expert_sf = torch.empty((experts, *self.op.sfb_desc.shape[1:]), device=device, dtype=torch.float8_e4m3fn)
        self.expert_sf_pad = None
        if n % 128 or k % 64:
            self.expert_sf_pad = torch.zeros((experts, (n + 127) // 128 * 128, (k + 63) // 64 * 4), dtype=torch.uint8, device=device)
        # Eager graphs need stable addresses. An enclosing graph can bind a
        # contiguous, 16-byte aligned caller bank directly to the TMA descriptor.
        self.fallback_weights = torch.empty((experts, n, k // 2), dtype=torch.uint8, device=device)

    def prepare_dgrad(self, experts, n, k, device):
        self.prepare_expert_bank(experts, n, k, device)
        self.direct = self.compile_dgrad(experts, n, k, 1)

    @staticmethod
    def select_dgrad_tiler(n, k, tiles, *, peer_store=False):
        if peer_store:
            # PeerDgradStore drains FP32 subtiles over NVLink inside the epilogue.
            # Keep mma_tiler_mn[1] == 128 so num_acc_stage == 2 double-buffers TMEM
            # and overlaps the next MMA tile with ongoing NVLink peer stores.
            if tiles >= 32 and k >= 512 and n % 256 == 0:
                return (256, 128), (2, 2)
            if tiles >= 8 and k >= 512 and n % 256 == 0:
                return (256, 128), (2, 1)
            return (128, 128), (1, 1)
        if tiles >= 32 and k >= 512 and n % 512 == 0:
            if tiles >= 64:
                return (256, 256), (2, 2)
            return (256, 256), (2, 1)
        if tiles >= 8 and k >= 512 and n % 256 == 0:
            return (256, 128), (2, 1)
        return (128, 128), (1, 1)

    def compile_dgrad(self, experts, n, k, tiles, *, live=False, peer_store=None):
        from cutlass import cute
        import cutlass
        from cutlass.cute.runtime import make_fake_compact_tensor, make_fake_stream

        op = self.op
        mma_tiler_mn, cluster_shape_mn = self.select_dgrad_tiler(n, k, tiles, peer_store=peer_store is not None)
        from ._nvfp4_dgrad_gemm import Sm100BlockScaledPersistentDenseGemmKernel

        impl = Sm100BlockScaledPersistentDenseGemmKernel(sf_vec_size=16, mma_tiler_mn=mma_tiler_mn, cluster_shape_mn=cluster_shape_mn, collect_amax=False)
        cluster_ctas = cluster_shape_mn[0] * cluster_shape_mn[1]
        clusters = cutlass.utils.HardwareInfo().get_max_active_clusters(cluster_ctas)
        env_margin = int(os.getenv("CUDNNFE_CLUSTER_OVERLAP_MARGIN", "0"))
        comm_margin = (self.communication_sms + cluster_ctas - 1) // cluster_ctas if self.communication_sms else 0
        clusters -= max(env_margin, comm_margin)
        if clusters <= 0:
            raise ValueError("max_active_clusters must be > 0 after applying overlap margin; reduce CUDNNFE_CLUSTER_OVERLAP_MARGIN")
        fake = op._make_fake_cute_tensor_from_desc

        def matrix(dtype, m, kk):
            return make_fake_compact_tensor(dtype, (m, kk, 1), stride_order=(1, 0, 2), assumed_align=16)

        store_kwargs = {}
        if peer_store is not None:
            if n % (mma_tiler_mn[1] * cluster_shape_mn[1]):
                raise ValueError("direct dX return requires full output column tiles")

            def vector(dtype, length):
                return make_fake_compact_tensor(dtype, (length,), stride_order=(0,), assumed_align=dtype.width // 8)

            store_kwargs = dict(
                store_subtile=peer_store.store,
                store_args=(vector(cutlass.Int64, peer_store.peer_count), vector(cutlass.Int64, tiles * 256), vector(cutlass.Float32, 1)),
            )

        return cute.compile(
            impl,
            a_tensor=matrix(cutlass.Float4E2M1FN, tiles * 256, k),
            b_tensor=make_fake_compact_tensor(cutlass.Float4E2M1FN, (n, k, experts), stride_order=(1, 0, 2), assumed_align=16),
            sfa_tensor=make_fake_compact_tensor(
                cutlass.Float8E4M3FN, (1, tiles * 2, *self.blocked_a.shape[2:]), stride_order=(5, 4, 3, 2, 1, 0), assumed_align=16
            ),
            sfb_tensor=make_fake_compact_tensor(cutlass.Float8E4M3FN, tuple(self.expert_sf.shape), stride_order=(5, 4, 3, 2, 1, 0), assumed_align=16),
            c_tensor=matrix(cutlass.Float32, tiles * 256, n),
            amax_tensor=fake(op.amax_desc),
            max_active_clusters=clusters,
            stream=make_fake_stream(use_tvm_ffi_env_stream=False),
            **store_kwargs,
            weight_expert=make_fake_compact_tensor(cutlass.Int64, (tiles,), stride_order=(0,), assumed_align=8),
            **(
                {"route_bounds": make_fake_compact_tensor(cutlass.Int64, (2,), stride_order=(0,), assumed_align=8), "route_offset": cutlass.Int32(0)}
                if live
                else {}
            ),
            options="--enable-tvm-ffi",
        )

    def bind_dgrad(self, weight, *, fixed_address=False, scales_swizzled=False):
        """Bind a bank, returning ``(data_bank, sf_tensor)`` with zero-copy when pre-swizzled and aligned.

        When ``scales_swizzled=True`` (produced by ``from_master_2d``) and ``fixed_address=False``
        with 16-byte-aligned contiguous storage, both payload and F8_128x4 scale factors are bound
        zero-copy directly from the caller's buffers without any 5D permute or HBM staging copy.
        """
        sf = weight.scale.view(torch.uint8)
        e, rb, kb = self.expert_sf.shape[:3]
        if scales_swizzled:
            if self.expert_sf_pad is not None:
                raise ValueError("scales_swizzled=True requires unpadded F8_128x4 shapes (N % 128 == 0 and K % 64 == 0)")
            if not fixed_address and sf.is_contiguous() and sf.data_ptr() % 16 == 0:
                bank_sf = sf.view(torch.float8_e4m3fn).view(self.expert_sf.shape)
            else:
                self.expert_sf.view(torch.uint8).reshape(e, -1).copy_(sf.reshape(e, -1))
                bank_sf = self.expert_sf
        else:
            if self.expert_sf_pad is not None:
                self.expert_sf_pad[:, : sf.shape[1], : sf.shape[2]].copy_(sf)
                sf = self.expert_sf_pad
            # Write the TC layout once per complete bank per backward. Replayed
            # graphs consequently also observe in-place weight and scale changes.
            if sf.is_contiguous() and sf.storage_offset() % 4 == 0 and sf.data_ptr() % 4 == 0:
                # The four consecutive K scales are already one Tensor Core word.
                # Move that word intact when transposing the outer scale axes.
                # A contiguous singleton expert axis may have any stride. Flatten
                # before changing itemsize so unused strides do not restrict views.
                words = sf.view(-1).view(torch.int32).view(e, rb, 4, 32, kb)
                self.expert_sf.view(torch.int32).squeeze(-1).copy_(words.permute(0, 1, 4, 3, 2))
            else:
                self.expert_sf.view(torch.uint8).copy_(sf.unflatten(1, (rb, 4, 32)).unflatten(-1, (kb, 4)).permute(0, 1, 4, 3, 2, 5))
            bank_sf = self.expert_sf
        data = weight.data
        if fixed_address or not data.is_contiguous() or data.data_ptr() % 16:
            self.fallback_weights.copy_(data)
            data = self.fallback_weights
        return data.view(torch.float4_e2m1fn_x2).permute(1, 2, 0), bank_sf

    def dgrad(self, lhs, bank, expert, ready=None):
        from cuda.bindings import driver as cuda

        bank_data, bank_sf = bank if isinstance(bank, tuple) else (bank, self.expert_sf)
        a, sf = lhs
        self.block_scale(sf, self.padded_a, self.blocked_a)
        if ready is not None:
            ready.record(torch.cuda.current_stream())
        self.direct(mma_operand(a), bank_data, self.blocked_a, bank_sf, self.output, self.amax, cuda.CUstream(torch.cuda.current_stream().cuda_stream), expert)
        return self.output.squeeze(-1)

    @staticmethod
    def block_scale(sf, pad, blocked):
        pad[: sf.shape[0], : sf.shape[1]].copy_(sf.view(torch.uint8))
        atom = pad.view(blocked.shape[1], 4, 32, blocked.shape[2], 4).permute(0, 3, 2, 1, 4)
        blocked[0].view(torch.uint8).copy_(atom)
