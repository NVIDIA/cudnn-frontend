# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Batch-invariant MXFP8-weight, BF16-activation inference on SM100, SM103 and SM107."""

from hashlib import sha256
from typing import Optional

import cutlass
import cutlass.cute as cute

from .....api import ImplDesc, KernelClass, OptionalRequirement, ProblemDesc
from .....helpers.bi_arithmetic.activation import ActivationVariant
from .....helpers.topk_reduce import TopkReduce
from .....quant_def import CombineFormat
from ..a16 import A16_ABI_VERSION, validate_a16_dispatch, validate_a16_tensor
from .primitives import EpilogueTokenTile, Sm100MegaMoEMxfp8Bf16Kernel, SymBufferHost, get_cutedsl_target_arch

_AOT_SYMBOL = f"megamoe_w8a16_fwd_v{A16_ABI_VERSION}"


class W8A16MegaMoE(Sm100MegaMoEMxfp8Bf16Kernel, KernelClass):
    """Decode E4M3 or E5M2 weights with per-32 E8M0 scales before dense BF16 MMA.

    Both weights use K-major [local_experts, K, N] storage. FC1 interleaves
    gate16/up16 rows. Routing scores multiply the FP32 activation before its
    BF16 handoff. The return buffer resides in the shared workspace.

    Supply -1 IDs for unused slots and rows. With persistent finalization the
    borrowed device Int32 count limits output stores only. With deferred
    finalization, read the BF16 partials via ``topk_reduce_input_region()``.
    """

    @classmethod
    def problem_desc_require(cls):
        return {
            "batch_invariant": bool,
            "expert_count": int,
            "intermediate_gateup_size": int,
            "hidden_size": int,
            "world_size": int,
            "topk": int,
            "max_tokens_per_rank": int,
            "weight_dtype": type,
            "apply_topk_at_fc1": bool,
            "topk_index_dtype": OptionalRequirement(type),
            "combine_format": OptionalRequirement(CombineFormat),
            "gate_up_interleave": OptionalRequirement(int),
            "gate_up_clamp": OptionalRequirement(Optional[float]),
            "swiglu_alpha": OptionalRequirement(Optional[float]),
            "swiglu_beta": OptionalRequirement(Optional[float]),
            "situ_beta": OptionalRequirement(Optional[float]),
            "situ_linear_beta": OptionalRequirement(Optional[float]),
            "skip_topk_reduce": OptionalRequirement(bool),
        }

    @classmethod
    def impl_desc_require(cls):
        return {
            "launch_cluster_count": int,
            "mma_tiler_mnk": OptionalRequirement(tuple),
            "cluster_shape_mn": OptionalRequirement(tuple),
            "use_2cta_instrs": OptionalRequirement(bool),
            "token_padding_block": OptionalRequirement(int),
            "load_balance_mode": OptionalRequirement(str),
            "token_back_mode": OptionalRequirement(str),
            "reduce_topk_in_kernel": OptionalRequirement(bool),
            "topk_reduce_persistent": OptionalRequirement(bool),
        }

    def __init__(self, problem_desc: ProblemDesc, impl_desc: ImplDesc):
        self._validate_desc_inputs(problem_desc, impl_desc)
        for desc, fields in ((problem_desc, self.problem_desc_require()), (impl_desc, self.impl_desc_require())):
            extra = desc.keys() - fields.keys()
            if extra:
                raise ValueError(f"Unsupported W8A16 fields: {sorted(extra)}")
            for name, value in desc.items():
                setattr(self, name, value)
        if not self.batch_invariant or not self.apply_topk_at_fc1:
            raise ValueError("W8A16 requires batch_invariant=True and apply_topk_at_fc1=True.")
        if get_cutedsl_target_arch() not in ("sm_100", "sm_103", "sm_107") or cutlass.CUDA_VERSION.major < 13:
            raise ValueError("W8A16 requires SM100, SM103 or SM107 and CUDA 13+.")
        if self.weight_dtype not in (cutlass.Float8E4M3FN, cutlass.Float8E5M2):
            raise ValueError("W8A16 weight_dtype must be Float8E4M3FN or Float8E5M2.")
        if (
            self.hidden_size <= 0
            or self.hidden_size % 32
            or self.intermediate_gateup_size <= 0
            or self.intermediate_gateup_size % 128
        ):
            raise ValueError("W8A16 requires positive H divisible by 32 and I divisible by 64.")
        if not 1 <= self.world_size <= 32 or self.expert_count <= 0 or self.expert_count % self.world_size:
            raise ValueError("W8A16 requires evenly sharded experts on 1 to 32 ranks in one NVLink domain.")
        if (
            not 1 <= self.topk <= min(32, self.expert_count)
            or min(self.max_tokens_per_rank, self.launch_cluster_count) <= 0
        ):
            raise ValueError("W8A16 requires positive capacity and cluster count, topk in [1, min(32, expert_count)].")
        if self.max_tokens_per_rank * self.topk * self.expert_count * 4 > 2**31:
            raise ValueError("W8A16 route table exceeds the Int32 byte offset range.")
        if (
            problem_desc.get("topk_index_dtype", cutlass.Int64) is not cutlass.Int64
            or problem_desc.get("gate_up_interleave", 16) != 16
            or problem_desc.get("combine_format", CombineFormat.parse("bf16")).is_quantized
        ):
            raise ValueError("W8A16 requires Int64 indices, gate16/up16 and BF16 combine.")
        if (
            impl_desc.get("mma_tiler_mnk", (256, 128, 128)) != (256, 128, 128)
            or impl_desc.get("cluster_shape_mn", (2, 1)) != (2, 1)
            or not impl_desc.get("use_2cta_instrs", True)
            or impl_desc.get("token_padding_block", EpilogueTokenTile) != EpilogueTokenTile
            or impl_desc.get("reduce_topk_in_kernel", False)
        ):
            raise ValueError("W8A16 requires M256/N128/K128, cluster (2, 1), token padding 64 and external reduction.")
        self.local_expert_count = self.expert_count // self.world_size
        self.batch_invariant_activation = ActivationVariant(
            "bf16",
            "situ" if problem_desc.get("situ_beta") is not None else "swiglu",
            problem_desc.get("swiglu_alpha"),
            problem_desc.get("swiglu_beta"),
            problem_desc.get("situ_beta"),
            problem_desc.get("situ_linear_beta"),
            problem_desc.get("gate_up_clamp"),
        )
        carrier = impl_desc.get("token_back_mode", "epi_warps")
        super().__init__(
            mma_tiler_mnk=(256, 128, 128),
            cluster_shape_mnk=(2, 1, 1),
            group_hint=self.launch_cluster_count,
            token_padding_block=EpilogueTokenTile,
            static_expert_shape=(self.local_expert_count, self.intermediate_gateup_size, self.hidden_size),
            world_size=self.world_size,
            local_rank=0,  # The launch obtains its runtime rank from SymBufferHost.
            num_topk=self.topk,
            max_tokens_per_rank=self.max_tokens_per_rank,
            hidden=self.hidden_size,
            combine_format=problem_desc.get("combine_format", CombineFormat.parse("bf16")),
            load_balance_mode=impl_desc.get("load_balance_mode", "static"),
            token_back_by_dispatch=carrier == "reuse_dispatch_warps",
            token_back_mode=carrier,
            skip_topk_reduce=problem_desc.get("skip_topk_reduce", False),
            topk_reduce_persistent=impl_desc.get("topk_reduce_persistent", False),
        )

        if not self.skip_topk_reduce:
            self._topk_reduce = TopkReduce(
                self.hidden, self.num_topk, self.combine_format,
                sm_arch=self.arch, num_experts=self.num_total_experts, batch_invariant=True,
                persistent=self.topk_reduce_persistent, num_sms=self.topk_reduce_num_sms,
            )
            # The persistent scheduler rounds the worker count up to a full warp in Int32.
            padding = 31 if self.topk_reduce_persistent else 0
            if self.max_tokens_per_rank * self._topk_reduce.hidden_tiles + padding >= 2**31:
                raise ValueError("W8A16 top-k reduction exceeds the Int32 worker index range.")

    def name(self):
        activation = sha256(repr(self.batch_invariant_activation.signature).encode()).hexdigest()[:16]
        return (
            f"megamoe_w8a16_bi_v{A16_ABI_VERSION}_{self.arch}_{self.weight_dtype.__name__}_{activation}"
            f"_e{self.expert_count}_h{self.hidden}_i{self.intermediate_downproj}"
            f"_ep{self.world_size}_topk{self.num_topk}_t{self.max_tokens_per_rank}"
            f"_c{self.launch_cluster_count}_{self.token_back_mode}_{self.load_balance_mode}"
            f"_deferred{int(self.skip_topk_reduce)}_persistent{int(self.topk_reduce_persistent)}"
        )

    @cute.jit
    def __call__(
        self,
        activation: cute.Tensor,
        topk_idx: cute.Tensor,
        topk_weights: cute.Tensor,
        fc1_weight: cute.Tensor,
        fc1_weight_sf: cute.Tensor,
        fc2_weight: cute.Tensor,
        fc2_weight_sf: cute.Tensor,
        output_activation: cute.Tensor,
        local_workspace: cute.Tensor,
        shared_workspace: cute.Tensor,
        peer_rank_ptr_mapper_host,
        stream,
        num_valid_tokens: Optional[cute.Tensor] = None,
    ):
        validate_a16_dispatch(self, activation, topk_idx, topk_weights)
        validate_a16_tensor(
            "output_activation", output_activation, cutlass.BFloat16,
            (self.max_tokens_per_rank, self.hidden), (self.hidden, 1), alignment=16,
        )
        if cutlass.const_expr(num_valid_tokens is not None):
            validate_a16_tensor("num_valid_tokens", num_valid_tokens, cutlass.Int32, (1,), (1,))
        if cutlass.const_expr(fc1_weight.element_type is not self.weight_dtype):
            raise TypeError("FC1 weight dtype must match ProblemDesc.weight_dtype.")
        super().__call__(
            activation,
            topk_idx,
            topk_weights,
            fc1_weight,
            fc1_weight_sf,
            fc2_weight,
            fc2_weight_sf,
            output_activation,
            local_workspace,
            shared_workspace,
            peer_rank_ptr_mapper_host,
            self.launch_cluster_count,
            stream,
            num_valid_tokens,
        )

    def aot_compile(self, out_path: Optional[str] = None, **_compile_kwargs):
        from cutlass.cute.runtime import make_fake_compact_tensor, make_fake_stream

        def fake(dtype, shape, align=16, order=None):
            return make_fake_compact_tensor(
                dtype, shape, stride_order=order or tuple(reversed(range(len(shape)))), assumed_align=align
            )

        t, h, k = self.max_tokens_per_rank, self.hidden_size, self.topk
        e, g, i = self.local_expert_count, self.intermediate_gateup_size, self.intermediate_downproj
        local, shared = self.get_workspace_sizes()
        args = dict(
            activation=fake(cutlass.BFloat16, (t, h)),
            topk_idx=fake(cutlass.Int64, (t, k)),
            topk_weights=fake(cutlass.Float32, (t, k), 4),
            fc1_weight=fake(self.weight_dtype, (e, h, g), order=(2, 0, 1)),
            fc1_weight_sf=fake(cutlass.Float8E8M0FNU, (e, self._sf_flat_elements(g, h))),
            fc2_weight=fake(self.weight_dtype, (e, i, h), order=(2, 0, 1)),
            fc2_weight_sf=fake(cutlass.Float8E8M0FNU, (e, self._sf_flat_elements(h, i))),
            output_activation=fake(cutlass.BFloat16, (t, h)),
            local_workspace=fake(cutlass.Uint8, (local,), 128),
            shared_workspace=fake(cutlass.Uint8, (shared,), 128),
            peer_rank_ptr_mapper_host=SymBufferHost(
                cutlass.Int64(0),
                tuple(cutlass.Int64(0) for _ in range(self.world_size)),
                cutlass.Int32(0),
                self.world_size,
            ),
            stream=make_fake_stream(),
        )
        if self.topk_reduce_persistent:
            args["num_valid_tokens"] = fake(cutlass.Int32, (1,), 4)
        compiled = cute.compile[cute.EnableTVMFFI(True)](self, **args)
        if out_path is None:
            return compiled
        compiled.export_to_c(out_path, function_name=_AOT_SYMBOL, export_only_tvm_ffi_symbols=True)
        return out_path

    @staticmethod
    def load_compiled(path: str):
        from cutlass.cute.runtime import load_module

        return load_module(path, enable_tvm_ffi=True)[_AOT_SYMBOL]
