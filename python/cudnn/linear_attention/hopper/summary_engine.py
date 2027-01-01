# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FP32 KDA span summaries on SM90, independent of the BF16-MMA apply path.

Packed unseeded forward calls returning both H and M use one CTA per
128-row matrix at 32 or more heads. Eight lanes update four independent rows.
Smaller launches and the general path use one warp per row. Both keep the
direct FP32 recurrence's operation order. Transition rows start from
identity and never read V/dO or the caller's boundary state. Subtracting
ordinary forwards F(I,V)-F(0,V) instead amplifies BF16 operand rounding.
The ordinary KDA forward/backward kernels are unchanged.
"""

import math
import threading
from pathlib import Path

import cudnn
from cudnn.engines.base import BaseEngine, CompiledPlan, bind_ports
from cudnn.frost import buffers
from cudnn.frost.device import build_device, current_device, device_context

from ..graph_analyzer import analyze, to_buffer_dtype
from . import marshal

_LOCK = threading.Lock()
_LIBRARIES = {}


def _library(device):
    from ..cake import compiler

    with _LOCK:
        if device not in _LIBRARIES:
            # Override CAKE's fast-math default: state decay stays FP32, with
            # subnormals preserved. Source/options/NVRTC version key its cubin.
            _LIBRARIES[device] = compiler.KernelLibrary(Path(__file__).with_name("cuda_kernels") / "kda_summary_sm90.cu", "sm_90", device, fast_math=False)
        return _LIBRARIES[device]


def check_contract(facts, node):
    """Reject unsupported features before compilation or any output write."""

    def decline(reason):
        raise NotImplementedError(f"kda_summary_hopper_cuda: {reason}")

    if facts is None or facts.op != "KDA_SUMMARY":
        decline("requires one KDA_SUMMARY or KDA_SUMMARY_BWD node")
    if facts.invalid:
        decline(facts.invalid)
    if not facts.thd_layout or not facts.uniform_io or facts.io_dtype != cudnn.data_type.BFLOAT16:
        decline("requires BF16 THD inputs")
    if facts.d_qk != 128 or facts.d_v != 128 or not (facts.h_q == facts.h_k == facts.h_v == facts.h_o):
        decline("requires K=V=128 and equal head counts")
    if facts.h_o <= 0 or facts.n_seq < 0 or facts.total_t < 0 or facts.h_o * facts.n_seq * 16 >= 2**31:
        decline("invalid dimensions or CUDA grid exceeds signed-int32 range")
    if not facts.gates_at_ho or facts.gate_channels != 128:
        decline("requires g [T,H,128] and beta [T,H]")
    if facts.use_qk_l2norm or facts.safe_gate or facts.use_beta_sigmoid or facts.allow_neg_eigval or facts.beta_guard or facts.gate_domain != "log":
        decline("requires caller-normalized k/q, log-space g and activated beta")
    if facts.checkpoint_every_n_tokens or facts.output_context or facts.input_context or facts.has_state_indices or facts.overwrite_initial_state:
        decline("checkpoints, context and indexed/in-place state are unsupported")
    inputs = {"q", "k", "g", "beta", "dO", "cu_seqlens", "d_final_state"} if facts.is_bwd else {"k", "v", "g", "beta", "cu_seqlens", "initial_state"}
    outputs = {"d_initial_state", "transition"} if facts.is_bwd else {"final_state", "transition"}
    if set(node.inputs) - inputs or set(node.outputs) - outputs:
        decline("unsupported input/output ports")
    t, h, n = facts.total_t, facts.h_o, facts.n_seq
    shapes = {name: (t, h, 128) for name in ("q", "k", "v", "g", "dO")}
    shapes.update(beta=(t, h), cu_seqlens=(n + 1,))
    shapes.update({name: (n, h, 128, 128) for name in ("initial_state", "d_final_state", "final_state", "d_initial_state", "transition")})
    for name, tensor in {**node.inputs, **node.outputs}.items():
        dtype = tensor.get_data_type()
        wants = (
            (cudnn.data_type.INT32, cudnn.data_type.INT64)
            if name == "cu_seqlens"
            else ((cudnn.data_type.BFLOAT16,) if name in ("q", "k", "v", "dO") else (cudnn.data_type.FLOAT,))
        )
        if dtype not in wants:
            decline(f"{name} requires {wants}, got {dtype}")
        if tuple(tensor.dim) != shapes[name]:
            decline(f"{name} must have shape {shapes[name]}")
        stride = tensor.stride
        if stride and (any(s < 0 for s in stride) or (tensor.dim[-1] > 1 and stride[-1] != 1)):
            decline(f"{name} requires nonnegative strides and unit innermost stride")


class KdaSummaryHopperPlan(CompiledPlan):
    """One device's compiled recurrence over caller-owned inputs and outputs.

    Geometry is fixed by the graph; addresses and outer strides are rebound
    per execute. Kernel parameters are private to each invocation. The plan
    keeps no device scratch, and launches only after every binding validates.
    """

    takes_variant_pack = True
    plan_name = "kda_summary_hopper_cuda"

    def __init__(self, graph, facts, *, compile_direct=True):
        node = next(iter(graph.nodes))
        self.device = current_device()
        self.is_bwd = facts.is_bwd
        self.heads = facts.h_o
        self.seqs = facts.n_seq
        self.scale = float(facts.scale) if facts.scale is not None else 128**-0.5
        self.geometry = {name: (tuple(t.dim), to_buffer_dtype(t.get_data_type())) for name, t in {**node.inputs, **node.outputs}.items()}
        self.outputs = set(node.outputs)
        self.cu64 = facts.cu_dtype == cudnn.data_type.INT64
        self.ports = None
        if compile_direct:
            self.library = _library(self.device)
            name = "cudnn_kda_summary_bwd" if self.is_bwd else "cudnn_kda_summary_fwd"
            self.function = self.library.function(name)
            seed = "d_final_state" if self.is_bwd else "initial_state"
            # Two CTAs per head leave too little parallel work for small head counts.
            self.wide = not self.is_bwd and self.heads >= 32
            packed_name = name + ("_packed_wide" if self.wide else "_packed")
            self.packed_function = self.library.function(packed_name) if seed not in node.inputs and "transition" in self.outputs else None
            token_inputs = ("q", "k", "dO", "g", "beta") if self.is_bwd else ("k", "v", "g", "beta")
            self.token_shapes = {port: self.geometry[port][0] for port in token_inputs}

    def get_workspace_size(self):
        return 0

    def _launch(self, params, x, spans, variant_pack, ctx):
        del spans, variant_pack
        from ..cake import compiler

        groups, threads = (16 if "transition" in x else 8), 512
        if self.seqs:
            function = self.function
            if self.packed_function is not None and all(marshal.packed(shape, x[port][1][-len(shape) :]) for port, shape in self.token_shapes.items()):
                function = self.packed_function
                if self.wide:
                    groups, threads = 2, 256
            with device_context(self.device):
                compiler.launch(function, (self.seqs * self.heads * groups, 1, 1), (threads, 1, 1), 0, int(ctx.stream or 0), params, self.plan_name)

    def execute(self, graph, variant_pack, ctx):
        from ..cake import compiler

        if variant_pack.device != self.device:
            raise ValueError(f"{self.plan_name}: build one plan per device (expected cuda:{self.device})")
        if ctx.context is not None:
            raise ValueError(f"{self.plan_name}: no context buffer is supported")
        if self.ports is None:
            (slots,) = bind_ports(graph, variant_pack).values()
            self.ports = tuple(zip(list(slots.inputs) + list(slots.outputs), list(slots.inputs.values()) + list(slots.outputs.values())))
        views = variant_pack.operands([i for _, i in self.ports])
        x, spans = {}, []
        for (name, slot), value in zip(self.ports, views):
            shape, dtype = self.geometry[name]
            if tuple(value.shape) != shape or buffers.dtype_name(value) != dtype:
                raise ValueError(f"{self.plan_name}: {name} requires shape {shape} and dtype {dtype}")
            strides = tuple(value.stride())
            if any(s < 0 or s >= 2**63 for s in strides) or (shape[-1] > 1 and strides[-1] != 1):
                raise ValueError(f"{self.plan_name}: {name} requires nonnegative strides and unit innermost stride")
            itemsize = buffers.DTYPE_ITEMSIZE[dtype]
            span = (1 + sum((d - 1) * s for d, s in zip(shape, strides))) * itemsize if math.prod(shape) else 0
            if span >= 2**63:
                raise ValueError(f"{self.plan_name}: {name} storage span exceeds signed-int64 addressing")
            ptr = value.data_ptr()
            if (span and not ptr) or ptr % itemsize:
                raise ValueError(f"{self.plan_name}: {name} is null or misaligned")
            capacity = variant_pack.observed_bytes(slot)
            if capacity >= 0 and capacity < span:
                raise ValueError(f"{self.plan_name}: {name} storage is too small")
            device = tuple(variant_pack.observed_device(slot))
            if device not in ((-1, -1), (2, self.device)):
                raise ValueError(f"{self.plan_name}: {name} must be on cuda:{self.device}")
            if name in self.outputs:
                extent = 1
                for stride, dim in sorted((s, d) for s, d in zip(strides, shape) if d > 1):
                    if stride < extent:
                        raise ValueError(f"{self.plan_name}: {name} has overlapping output rows")
                    extent = stride * dim
            spans.append((name, ptr, ptr + span))
            x[name] = (ptr, (0,) * (4 - len(strides)) + strides)
        for i, (name, start, end) in enumerate(spans):
            for other, lo, hi in spans[:i]:
                if start < end and lo < hi and start < hi and lo < end and (name in self.outputs or other in self.outputs):
                    raise ValueError(f"{self.plan_name}: {name} overlaps {other}")
        params = compiler.Params()
        names = (
            "q",
            "k",
            "dO" if self.is_bwd else "v",
            "g",
            "beta",
            "cu_seqlens",
            "d_final_state" if self.is_bwd else "initial_state",
            "d_initial_state" if self.is_bwd else "final_state",
            "transition",
        )
        for name in names:
            ptr, strides = x.get(name, (0, (0, 0, 0, 0)))
            params.ptr(ptr)
            for stride in strides:
                params.i64(stride)
        params.i32(self.heads).i32(int(self.cu64)).f32(self.scale)
        self._launch(params, x, spans, variant_pack, ctx)


class KdaSummaryHopperCudaEngine(BaseEngine):
    """SM90 forward/reverse summary provider for the existing KDA graph nodes."""

    name = "kda_summary_hopper_cuda"
    plan_class = KdaSummaryHopperPlan
    behavior_notes = (cudnn.behavior_note.RUNTIME_COMPILATION,)

    def check_support(self, graph):
        facts = graph._facts_for(analyze)
        check_contract(facts, next(iter(graph.nodes), None))
        if buffers.current_sm() != 90:
            raise NotImplementedError(f"{self.name}: requires SM90")
        try:
            from ..cake import compiler

            compiler.cuda_include_dirs()
        except Exception as exc:
            raise NotImplementedError(f"{self.name}: requires NVRTC and CUDA headers: {exc}") from exc

    def build_plan(self, graph, plan, ctx=None):
        handle = ctx.handle if ctx is not None else None
        device = handle.device.ordinal if hasattr(handle, "device") else None
        with build_device(device):
            return self.plan_class(graph, graph._facts_for(analyze))


class KdaSummaryHopperScanPlan(KdaSummaryHopperPlan):
    """G-only reverse summary from the ordinary chunk-parallel backward scan.

    Packed-forward CP already owns the span transition, so this explicit plan
    emits only ``d_initial_state``. It reuses the ordinary backward's prep and
    reverse scan, stops before token gradients, and launches no forward scan
    CTAs. The absent final-state gradient is a compile-time register zero.
    """

    plan_name = "kda_summary_hopper_scan"

    def __init__(self, graph, facts):
        from cudnn.frost.workspace import WorkspaceLayout
        from . import cuda_bwd_host

        super().__init__(graph, facts, compile_direct=False)
        self.total = facts.total_t
        layout = WorkspaceLayout(align=256)
        self.scratch_offset = layout.add(cuda_bwd_host.reverse_workspace_bytes(self.total, self.heads, self.seqs), align=256)
        self.workspace_bytes = layout.size
        # Compile at plan build, never on the first execute/capture.
        self.library = cuda_bwd_host.library(self.device)

    def get_workspace_size(self):
        return self.workspace_bytes

    def _launch(self, params, x, spans, variant_pack, ctx):
        del params
        from cudnn.frost.workspace import Workspace
        from . import cuda_bwd_host

        if not self.seqs:
            return
        for name, (_, strides) in x.items():
            shape, _ = self.geometry[name]
            runtime_strides = strides[-len(shape) :]
            if not marshal.packed(shape, runtime_strides):
                raise ValueError(f"{self.plan_name}: {name} requires packed row-major runtime strides, got {runtime_strides}")
        Workspace.over(variant_pack, self.workspace_bytes, self.plan_name, align=256)
        if type(ctx.workspace) is not int:
            Workspace(ctx.workspace, self.workspace_bytes, self.plan_name, align=256, device=self.device)
        workspace = int(variant_pack.workspace)
        for name, start, end in spans:
            if start < end and workspace < end and start < workspace + self.workspace_bytes:
                raise ValueError(f"{self.plan_name}: workspace overlaps {name}")
        stream = int(ctx.stream or 0)
        addr = {name: value[0] for name, value in x.items()}
        cuda_bwd_host.launch(
            device=self.device,
            stream=stream,
            workspace=workspace + self.scratch_offset,
            dO=addr["dO"],
            q=addr["q"],
            k=addr["k"],
            v=addr["dO"],
            g=addr["g"],
            beta=addr["beta"],
            cu_seqlens=addr["cu_seqlens"],
            initial_state=0,
            d_final_state=0,
            dq=0,
            dk=0,
            dv=0,
            dg=0,
            dbeta=0,
            d_initial_state=addr["d_initial_state"],
            total_tokens=self.total,
            n_heads=self.heads,
            n_seqs=self.seqs,
            scale=self.scale,
            gradient_outputs=False,
        )


class KdaSummaryHopperScanEngine(KdaSummaryHopperCudaEngine):
    """Explicit state-only SM90 reverse summary using the ordinary scan."""

    name = "kda_summary_hopper_scan"
    plan_class = KdaSummaryHopperScanPlan

    def check_support(self, graph):
        super().check_support(graph)
        facts = graph._facts_for(analyze)
        node = next(iter(graph.nodes))
        if not facts.is_bwd:
            raise NotImplementedError(f"{self.name}: reverse summary only")
        if set(node.inputs) != {"q", "k", "g", "beta", "dO", "cu_seqlens"} or set(node.outputs) != {"d_initial_state"}:
            raise NotImplementedError(f"{self.name}: requires an unseeded G-only summary without transition or context")
        if not facts.batch_invariant:
            raise NotImplementedError(f"{self.name}: requires batch_invariant=True")
        if facts.cu_dtype != cudnn.data_type.INT32:
            raise NotImplementedError(f"{self.name}: requires int32 cu_seqlens")
        if facts.n_seq and facts.h_o > 65535:
            raise NotImplementedError(f"{self.name}: prep grid.y exceeds CUDA's 65535 limit")
        if facts.n_seq * facts.h_o > 65535:
            raise NotImplementedError(f"{self.name}: scan grid.y exceeds CUDA's 65535 limit")
        for tensor_name, tensor in {**node.inputs, **node.outputs}.items():
            if not marshal.packed(tensor.dim, tensor.stride):
                raise NotImplementedError(f"{self.name}: {tensor_name} must be packed row-major")
