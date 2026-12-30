# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Managed BF16 training forward and batch-invariant rollout kernels for MoeEp."""

from __future__ import annotations

from contextlib import nullcontext
from types import MappingProxyType

import torch

from .._config import MoeEpDataPathConfig, ResolvedMoeEpConfig
from .._contracts import _ForwardCall, gather_training_preflight, training_preflight
from .._types import BlockScaledTensor, MoeEpTrainingForwardOutputs, MoeFormat
from ._bi_weights import BiWeights
from ._runtime import get_runtime_manager
from ._workspace import BufferRegion, WorkspaceOwner, WorkspaceRequirements
from .mxfp8._compile import prepare_environment
from .mxfp8._formats import operand_quant_kind
from .mxfp8._overflow import apply_overflow_policy


def _quant_kind(data: MoeEpDataPathConfig) -> str:
    weight = data.operand_format
    if data._activation_format is weight:
        return weight.value
    if weight is MoeFormat.MXFP4:
        return "mxfp4_mxfp8"
    return "bf16_" + (operand_quant_kind(weight) if weight._is_mxfp8 else weight.value)


class _ForwardPlan:
    """One compiled role and one symmetric allocation with a fixed layout on every rank."""

    def __init__(self, config: ResolvedMoeEpConfig, device: torch.device, *, training: bool):
        self.config = config
        self.device = device
        self.training = training
        self._runtime = None
        self._workspace = None
        self._event = None
        self.ep_launch_ready = config.topology.ep_size == 1
        public = config.public_config
        self.capacity = public.parallel.max_tokens_per_rank
        self.hidden = public.model.hidden_size
        self.topk = public.model.top_k
        self.kind = _quant_kind(public.data_path)
        self.a16 = self.kind.startswith("bf16_")
        self.weights = BiWeights(self.kind, fc1_projections=public.data_path._fc1_projections)
        self.output_dtype = torch.float32 if public.data_path.output_format is MoeFormat.FP32 else torch.bfloat16
        self._captured_weights: dict[int, dict[str, torch.Tensor]] = {}

    def _compile(self):
        capability, clusters = prepare_environment(self.device, batch_invariant=True)
        import cutlass
        from cutlass.cutlass_dsl import CuTeDSL

        from .cutedsl_src.api import ImplDesc, ProblemDesc
        from .cutedsl_src.batch_invariant import BatchInvariantMegaMoE

        target = CuTeDSL._get_dsl().get_arch_enum()
        if (target.major, target.minor) != capability:
            raise RuntimeError(f"MoeEp compiler target {target} does not match device capability {capability}")
        public = self.config.public_config
        data = public.data_path
        problem_args = dict(
            batch_invariant=True,
            quant_kind=self.kind,
            expert_count=public.model.num_experts,
            hidden_size=self.hidden,
            intermediate_gateup_size=data._fc1_projections * public.model.intermediate_size,
            world_size=self.config.topology.ep_size,
            topk=self.topk,
            max_tokens_per_rank=self.capacity,
            gate_up_clamp=data.gate_up_clamp,
            apply_topk_at_fc1=data.apply_topk_in_fc1,
        )
        impl = dict(launch_cluster_count=clusters)
        if data._fc1_projections == 1:
            impl.update(act_func=data.act_func, tanh_clamp_scale=data.tanh_clamp_scale)
            problem_args["output_dtype"] = cutlass.Float32 if self.output_dtype is torch.float32 else cutlass.BFloat16
        problem = ProblemDesc(problem_args)
        self.kernel = BatchInvariantMegaMoE(problem, ImplDesc(impl), is_inference=not self.training)
        self.run = self.kernel.aot_compile()
        self.quantize = None
        if not self.a16 and self.kind != "bf16":
            self.quantize = BatchInvariantMegaMoE.input_quantization(problem).aot_compile()
        return capability, clusters

    def _requirements(self) -> WorkspaceRequirements:
        t, h, k = self.capacity, self.hidden, self.topk
        local_bytes, shared_bytes = self.kernel.get_workspace_sizes()
        local = [BufferRegion("kernel_local", local_bytes)]
        symmetric = [
            BufferRegion("kernel_shared", shared_bytes),
            BufferRegion("ids", t * k * 8),
            BufferRegion("scores", t * k * 4),
            BufferRegion("output", t * h * self.output_dtype.itemsize),
        ]
        if self.quantize is None:
            self.payload_dtype = torch.bfloat16
        else:
            self.payload_dtype = torch.float8_e4m3fn if self.kind == "mxfp4_mxfp8" else torch.float4_e2m1fn_x2
            self.scale_dtype = torch.float8_e4m3fn if self.kind == "nvfp4" else torch.float8_e8m0fnu
            symmetric.append(BufferRegion("scales", t * self.kernel.token_comm.activation_sf_hidden_padded))
            local.append(BufferRegion("tmp", self.kernel.get_tmp_buffer_bytes()))
        columns = h // 2 if self.kind in ("mxfp4", "nvfp4") else h
        symmetric.append(BufferRegion("activation", t * columns * self.payload_dtype.itemsize))
        if self.kind == "bf16_nvfp4":
            symmetric.append(BufferRegion("combine", t * k * h * 2))
        if self.kind == "bf16":
            local += [BufferRegion("overflow", 4), BufferRegion("ok", 1)]
        return WorkspaceRequirements(t, tuple(symmetric), tuple(local))

    def prepare(self) -> None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("MoeEp must be warmed up before CUDA Graph capture")
        public = self.config.public_config

        def preflight(stage):
            return training_preflight(self.config, device=self.device, stage=stage)

        # The first inference collective must exchange the signature, as in MXFP8.
        # Otherwise a rank that chose another format could exit one collective early.
        signature = error = None
        try:
            capability, clusters = self._compile()
            requirements = self._requirements()
            signature = (public.model, public.data_path, public.parallel.drop_on_overflow, self.training, capability, clusters, requirements)
        except Exception as exc:
            error = exc
        signatures = gather_training_preflight(self.config, signature, device=self.device, stage="MegaMoE forward configuration", error=error)
        if any(other != signature for other in signatures):
            raise RuntimeError("MoeEp forward configuration and workspace must match on every expert-parallel rank")
        self._runtime = get_runtime_manager().acquire(self.config, self.device)
        with preflight("MegaMoE workspace layout"):
            self._workspace = WorkspaceOwner(requirements, self._runtime)
        self._workspace.allocate_collectively(preflight)
        with preflight("MegaMoE workspace setup"):
            views = self._workspace.views(self.capacity)
            self.local, self.symmetric = views.local, views.symmetric
            self.local["kernel_local"].zero_()
            self.symmetric["kernel_shared"].zero_()
            self.output = self.symmetric["output"].view(self.output_dtype).view(self.capacity, self.hidden)
            mapping = views.peer_mapping
            if self.a16:
                from .cutedsl_src._deps.pre_unification.comm.sym_buffer import SymBufferHost

                self.peer = SymBufferHost(mapping.base_address, mapping.offsets, mapping.rank, mapping.world_size)
            else:
                self.peer = mapping.to_sym_buffer_host()
            self._event = torch.cuda.Event()
            self._event.record()

    def public_symmetric_buffers(self):
        return MappingProxyType({"output": self.output})

    def public_requirements(self):
        shapes = self.kernel.get_aux_output_shapes()
        return MappingProxyType(
            {
                "output": (tuple(self.output.shape), self.output.stride(), self.output.dtype, 16),
                "fc1_preact": (shapes["fc1_c"], (shapes["fc1_c"][1], 1), torch.bfloat16, 16),
                "fc1_a": (shapes["fc1_activation"], (self.hidden, 1), torch.bfloat16, 128),
            }
        )

    def _stage(self, request: _ForwardCall, rows: int, stream):
        t, x = request.token_count, request.activation
        ids = self.symmetric["ids"].view(torch.int64).view(self.capacity, self.topk)[:rows]
        scores = self.symmetric["scores"].view(torch.float32).view(self.capacity, self.topk)[:rows]
        activation = self.symmetric["activation"].view(self.payload_dtype).view(self.capacity, -1)[:rows]
        ids[:t].copy_(request.topk_idx)
        scores[:t].copy_(request.topk_weights)
        if rows > t:
            # A16 has a fixed-capacity ABI. An empty rank must also join the collective.
            ids[t:].fill_(-1)
            scores[t:].zero_()
            activation[t:].view(torch.uint8).zero_()
        if self.quantize is None:
            activation[:t].copy_(x)
            return activation, ids, scores, None
        sf = self.symmetric["scales"].view(self.scale_dtype).view(self.capacity, -1)[:rows]
        if isinstance(x, BlockScaledTensor):
            activation[:t].view(torch.uint8).copy_(x.data.view(torch.uint8))
            sf[:t, : x.scale.shape[1]].view(torch.uint8).copy_(x.scale.view(torch.uint8))
            sf[:t, x.scale.shape[1] :].view(torch.uint8).zero_()
        elif t:
            source = x
            # Materialize only exceptional inputs, without reserving a full
            # capacity BF16 buffer for prequantized or dense activations.
            if x.stride() != (self.hidden, 1) or x.data_ptr() % 16 or x.is_neg():
                source = x.clone(memory_format=torch.contiguous_format)
            self.quantize(source, activation[:t], sf[:t], stream, 1.0 if self.kind == "nvfp4" else None)
        if rows > t:
            sf[t:].view(torch.uint8).zero_()
        return activation, ids, scores, sf

    @torch.no_grad()
    def forward(self, request: _ForwardCall, out: MoeEpTrainingForwardOutputs | None = None):
        from cuda.bindings.driver import CUstream

        current = torch.cuda.current_stream(self.device)
        capturing = torch.cuda.is_current_stream_capturing()
        if capturing and not self.ep_launch_ready:
            raise RuntimeError("MoeEp must be warmed up before CUDA Graph capture")
        if not capturing:
            current.wait_event(self._event)
        try:
            stream = CUstream(current.cuda_stream)
            rows = self.capacity if self.a16 else max(request.token_count, 1)
            # The first pack can fail on one rank. No peer may launch until
            # all ranks have staged their inputs and initialized receive buffers.
            ready = nullcontext() if self.ep_launch_ready else training_preflight(self.config, device=self.device, stage="MegaMoE first launch")
            with ready:
                weights = self.weights.prepare(request)
                x, ids, scores, scales = self._stage(request, rows, stream)
                if not self.ep_launch_ready:
                    current.synchronize()
            self.ep_launch_ready = True
            if capturing:
                # Graphs keep raw pointers. A later eager call may evict this pack.
                self._captured_weights[id(weights)] = weights
            local, shared = self.local["kernel_local"], self.symmetric["kernel_shared"]
            output = self.output[:rows]
            args = dict(activation=x, peer_rank_ptr_mapper_host=self.peer, stream=stream, **weights)
            if self.a16:
                args.update(topk_idx=ids, topk_weights=scores, local_workspace=local, shared_workspace=shared)
            else:
                args.update(topk_indices=ids, topk_scores=scores, local_workspace=local.data_ptr(), shared_workspace=shared.data_ptr())
            if self.kind == "bf16_nvfp4":
                args.update(reduced_output=output, combine_output=self.symmetric["combine"].view(torch.bfloat16).view(rows, self.topk, self.hidden))
            else:
                args["output_activation"] = output
            if scales is not None:
                args.update(activation_sf=scales, tmp_buffer=self.local["tmp"].data_ptr())
            if self.kind == "bf16":
                args["overflow_flag"] = self.local["overflow"].view(torch.int32)
                if out is not None:
                    args.update(fc1_c=out.fc1_preact, fc1_activation=out.fc1_a)
            self.run(**args)
            if self.kind == "bf16":
                apply_overflow_policy(
                    args["overflow_flag"],
                    drop_on_overflow=self.config.public_config.parallel.drop_on_overflow,
                    overflow_ok=self.local["ok"].view(torch.bool),
                    message="MoeEp BF16 receive pool overflow",
                )
            result = output[: request.token_count]
            return result if out is not None else result.clone()
        finally:
            if not capturing:
                self._event.record(current)

    def training_forward(self, request, out):
        return self.forward(request, out)

    def close(self):
        if self._workspace is not None:
            self._workspace.close()
            self._workspace = None
        if self._runtime is not None:
            self._runtime.close()
            self._runtime = None
        self.weights.clear()
        self._captured_weights.clear()


class BatchInvariantForwardBackend:
    """Keep training and rollout storage independent when one MoeEp instance runs both."""

    def __init__(self, config: ResolvedMoeEpConfig, device: torch.device):
        self.resolved_config = config
        self.device = device
        self._inference = None
        self._training = None
        self._pending = None

    def _prepare(self, *, training: bool):
        if self._pending is not None:
            raise RuntimeError("MoeEp requires close() after failed workspace cleanup")
        plan = _ForwardPlan(self.resolved_config, self.device, training=training)
        try:
            plan.prepare()
        except BaseException:
            # Retain the owner for close() if releasing a partial allocation fails.
            self._pending = plan
            plan.close()
            self._pending = None
            raise
        return plan

    @property
    def inference_launch_ready(self) -> bool:
        return self._inference is not None and self._inference.ep_launch_ready

    def forward(self, request):
        with torch.cuda.device(self.device):
            if self._inference is None:
                self._inference = self._prepare(training=False)
            return self._inference.forward(request)

    def prepare_training(self):
        self._training = self._prepare(training=True)
        return self._training

    def close(self):
        with torch.cuda.device(self.device):
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("Cannot close MoeEp during CUDA Graph capture")
            if self._training is not None or self._inference is not None or self._pending is not None:
                torch.cuda.synchronize(self.device)
            if self._pending is not None:
                self._pending.close()
                self._pending = None
            if self._training is not None:
                self._training.close()
                self._training = None
            if self._inference is not None:
                self._inference.close()
                self._inference = None
