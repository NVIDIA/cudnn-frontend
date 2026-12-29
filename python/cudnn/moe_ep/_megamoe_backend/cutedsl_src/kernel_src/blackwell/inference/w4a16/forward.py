# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Batch-invariant W4A16 MegaMoE inference entry point."""

from typing import Optional

import cutlass
import cutlass.cute as cute

from .....api import ImplDesc, KernelClass, OptionalRequirement, ProblemDesc
from .....helpers.bi_arithmetic.activation import ActivationVariant
from .....helpers.route_reset import ClearInvalidRoutes
from .....quant_def import CombineFormat
from ..a16 import A16_ABI_VERSION
from .megamoe_kernel import _W4A16Forward
from .primitives import SymBufferHost, _round_up, get_cutedsl_target_arch

_AOT_SYMBOL = f"megamoe_w4a16_fwd_v{A16_ABI_VERSION}"


class BlackwellInferenceW4A16MegaMoE(_W4A16Forward, KernelClass):
    """Online NVFP4 decode with BF16 activations, FP32 accumulation and BF16 return.

    Fill unused input rows with expert IDs -1. All ranks participate on every call.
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
            "apply_topk_at_fc1": bool,
            "has_fc1_norm_const": OptionalRequirement(bool),
            "skip_topk_reduce": OptionalRequirement(bool),
            "topk_index_dtype": OptionalRequirement(type),
            "combine_format": OptionalRequirement(CombineFormat),
            "gate_up_interleave": OptionalRequirement(int),
            "gate_up_clamp": OptionalRequirement(Optional[float]),
            "swiglu_alpha": OptionalRequirement(Optional[float]),
            "swiglu_beta": OptionalRequirement(Optional[float]),
            "situ_beta": OptionalRequirement(Optional[float]),
            "situ_linear_beta": OptionalRequirement(Optional[float]),
        }

    @classmethod
    def impl_desc_require(cls):
        return {
            "launch_cluster_count": int,
            "mma_tiler_mnk": OptionalRequirement(tuple),
            "cluster_shape_mn": OptionalRequirement(tuple),
            "use_2cta_instrs": OptionalRequirement(bool),
            "token_padding_block": OptionalRequirement(int),
            "token_back_mode": OptionalRequirement(str),
            "load_balance_mode": OptionalRequirement(str),
            "reduce_topk_in_kernel": OptionalRequirement(bool),
        }

    def __init__(self, problem_desc: ProblemDesc, impl_desc: ImplDesc):
        self._validate_desc_inputs(problem_desc, impl_desc)
        for desc, fields in ((problem_desc, self.problem_desc_require()), (impl_desc, self.impl_desc_require())):
            extra = desc.keys() - fields.keys()
            if extra:
                raise ValueError(f"Unsupported W4A16 batch_invariant fields: {sorted(extra)}")
            for name, value in desc.items():
                setattr(self, name, value)
        if not self.batch_invariant:
            raise ValueError("W4A16 requires batch_invariant=True.")
        if get_cutedsl_target_arch() not in ("sm_100", "sm_103", "sm_107"):
            raise ValueError("W4A16 batch_invariant requires SM100, SM103 or SM107.")
        if (
            min(
                self.expert_count,
                self.world_size,
                self.max_tokens_per_rank,
                self.hidden_size,
                self.intermediate_gateup_size,
                self.launch_cluster_count,
            )
            <= 0
        ):
            raise ValueError("W4A16 dimensions, capacity and launch_cluster_count must be positive.")
        # The single-domain barrier signals one peer per thread in a warp.
        if self.world_size > 32:
            raise ValueError("W4A16 supports up to 32 ranks in one NVLink domain.")
        if self.expert_count % self.world_size or not 1 <= self.topk <= min(32, self.expert_count):
            raise ValueError("W4A16 requires evenly sharded experts and topk in [1, min(32, expert_count)].")
        # Dispatch computes the byte offset into [E_local, EP, T * topk]
        # in signed Int32 before adding the symmetric heap base address.
        if self.max_tokens_per_rank * self.topk * self.expert_count * 4 > 2**31:
            raise ValueError("W4A16 route table exceeds the Int32 byte offset range.")
        if (
            problem_desc.get("topk_index_dtype", cutlass.Int64) is not cutlass.Int64
            or problem_desc.get("gate_up_interleave", 16) != 16
            or problem_desc.get("combine_format", CombineFormat.parse("bf16")).is_quantized
        ):
            raise ValueError("W4A16 requires Int64 indices, gate16/up16 and BF16 combine.")
        if impl_desc.get("token_padding_block", 128) != 128:
            raise ValueError("W4A16 batch_invariant requires token_padding_block=128.")
        self.has_fc1_norm_const = problem_desc.get("has_fc1_norm_const", False)
        self.skip_topk_reduce = problem_desc.get("skip_topk_reduce", False)
        if self.skip_topk_reduce:
            self._route_reset = ClearInvalidRoutes(
                self.max_tokens_per_rank, self.topk, self.expert_count, self.hidden_size * 2
            )
        self.local_expert_count = self.expert_count // self.world_size
        activation = ActivationVariant(
            "w4a16",
            "situ" if problem_desc.get("situ_beta") is not None else "swiglu",
            problem_desc.get("swiglu_alpha"),
            problem_desc.get("swiglu_beta"),
            problem_desc.get("situ_beta"),
            problem_desc.get("situ_linear_beta"),
            problem_desc.get("gate_up_clamp"),
        )
        if activation.activation == "situ" and activation.gate_up_clamp is not None:
            raise ValueError("SiTU does not support gate_up_clamp.")
        super().__init__(
            mma_tiler_mnk=impl_desc.get("mma_tiler_mnk", (256, 128, 256)),
            cluster_shape_mnk=(*impl_desc.get("cluster_shape_mn", (2, 1)), 1),
            use_2cta_instrs=impl_desc.get("use_2cta_instrs", True),
            group_hint=self.launch_cluster_count,
            token_padding_block=128,
            static_expert_shape=(self.local_expert_count, self.intermediate_gateup_size, self.hidden_size),
            world_size=self.world_size,
            num_topk=self.topk,
            max_tokens_per_rank=self.max_tokens_per_rank,
            hidden=self.hidden_size,
            load_balance_mode=impl_desc.get("load_balance_mode", "static"),
            in_kernel_fc2_reduce=impl_desc.get("reduce_topk_in_kernel", False),
            token_back_mode=impl_desc.get("token_back_mode", "epi_warps"),
            apply_routing_weights_before_fc2=self.apply_topk_at_fc1,
            activation_variant=activation,
        )
        if not self.skip_topk_reduce:
            # The last grid-stride increment also has to fit the signed worker index.
            workers_per_cta = self.threads_per_cta - self.token_comm.num_dispatch_threads
            stride = self.launch_cluster_count * self.cluster_shape_mn[0] * workers_per_cta
            if self.max_tokens_per_rank * self.topk_reduce.hidden_tiles + stride > 2**31:
                raise ValueError("W4A16 top-k reduction exceeds the Int32 worker index range.")

    def name(self):
        name = f"{super().name()}_{self.arch}_norm{int(self.has_fc1_norm_const)}"
        return name + ("_skiptopk" if self.skip_topk_reduce else "")

    def aot_compile(self, out_path: Optional[str] = None, **_compile_kwargs):
        """Build a TVM FFI callable with fixed capacity and one packed weight byte per two FP4 values."""
        from cutlass.cute.runtime import make_fake_compact_tensor, make_fake_stream

        def fake(dtype, shape, align=16, order=None):
            order = order or tuple(reversed(range(len(shape))))
            return make_fake_compact_tensor(dtype, shape, stride_order=order, assumed_align=align)

        t, h, k = self.max_tokens_per_rank, self.hidden_size, self.topk
        e, g, i = self.local_expert_count, self.intermediate_gateup_size, self.intermediate_downproj
        local, shared = self.get_workspace_sizes()
        kwargs = dict(
            activation=fake(cutlass.BFloat16, (t, h)),
            topk_idx=fake(cutlass.Int64, (t, k)),
            topk_weights=fake(cutlass.Float32, (t, k), 4),
            fc1_weight=fake(cutlass.Uint8, (e, h // 2, g), order=(2, 0, 1)),
            fc1_weight_sf=fake(cutlass.Uint8, (e, _round_up(g, 128) * _round_up(h // 16, 4))),
            fc1_alpha=fake(cutlass.Float32, (e,), 4),
            fc2_weight=fake(cutlass.Uint8, (e, i // 2, h), order=(2, 0, 1)),
            fc2_weight_sf=fake(cutlass.Uint8, (e, _round_up(h, 128) * _round_up(i // 16, 4))),
            fc2_alpha=fake(cutlass.Float32, (e,), 4),
            combine_output=fake(cutlass.BFloat16, (t, k, h), 32),
            reduced_output=None if self.skip_topk_reduce else fake(cutlass.BFloat16, (t, h)),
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
        if self.has_fc1_norm_const:
            kwargs["fc1_norm_const"] = fake(cutlass.Float32, (e,), 4)
        compiled = cute.compile[cute.EnableTVMFFI(True), cute.PtxasOptions("-maxrregcount=96")](self, **kwargs)
        if out_path is None:
            return compiled
        compiled.export_to_c(out_path, function_name=_AOT_SYMBOL, export_only_tvm_ffi_symbols=True)
        return out_path

    @staticmethod
    def load_compiled(path: str):
        from cutlass.cute.runtime import load_module

        return load_module(path, enable_tvm_ffi=True)[_AOT_SYMBOL]
