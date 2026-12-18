# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Dense bf16 gated MLP as a cuDNN autograd op.

``swiglu_mlp`` keeps the Qwen/LLaMA contract:

``out = (silu(x @ Wg^T) * (x @ Wu^T)) @ Wd^T``

``situ_mlp`` is the separate semantic entry point for Kimi K3's bounded variant:

``gate_act = beta * tanh(gate / beta) * sigmoid(gate)``

``up_act = linear_beta * tanh(up / linear_beta)``

``out = (gate_act * up_act) @ Wd^T``

The two entry points share private plan/autograd machinery. Its internal
activation tag and both SiTU betas are semantic plan inputs: they are snapshotted
by autograd and included in every activation-plan cache key, so a plan built for
ordinary SwiGLU, or for different SiTU betas, is never reused.

For ``swiglu_mlp``, the forward fuses the gate GEMM, the up GEMM, ``SiLU`` and
the multiply into ONE cuDNN kernel (the FORT-native runtime-fusion engine on
SM100), which beats two cuBLAS GEMMs plus a torch activation by ~1.05-1.20x on
the Qwen3.5-27B MLP shape;
the down projection is a separate GEMM (a three-GEMM single graph does not
compile). That fused kernel also emits the two pre-activations ``gate = x@Wg^T``
and ``up = x@Wu^T`` (the GEMM accumulators it already computes) as extra outputs,
so the backward reads them instead of recomputing two GEMMs -- still one kernel,
the accumulators stored in the epilogue. This matches torch autograd's
saved-activation policy; an earlier revision that
recomputed gate/up paid two extra GEMMs and ran ~1.3x slower on the backward,
~1.17-1.19x on the full fwd+bwd step. Saving ``{h, gate, up}`` costs ~3x[M,I] of
activation memory, less than the ~4x[M,I] torch autograd already keeps. The
SwiGLU pointwise fallback computes ``dup`` and ``dgate`` in one two-output graph,
reading the inputs once and running ~2x faster than two single-output kernels.
For ``swiglu_mlp`` only, by default,
``dh = dout @ Wd`` dgrad GEMM and the dSwiGLU are fused into one FROST (cuTeDSL)
kernel that never materialises ``dh`` to HBM (set
``CUDNN_GEMM_SWIGLU_FROST_BWD=0`` for the separate nvjet GEMM + one-kernel
pointwise, which it falls back to anyway if FROST cannot serve a
shape/arch/thread). On the first call for a shape, the dense path autotunes the
M128/N128 and M128/N256 variants (cluster2x1, 2-CTA for M > 128) on the actual
inputs and caches the winner; set ``CUDNN_GEMM_SWIGLU_FROST_AUTOTUNE=0`` to use
the static N256-for-I>=256 policy instead. The fused epilogue avoids the ``dh``
HBM round-trip in either case.
Numerically matches torch to bf16 noise on the output and all four gradients.

At the public call boundary the op snapshots GradMode and each input's
``requires_grad`` into a small mask. Inference and Wd-only training use an h-only
forward graph; partial-gradient training retains only the tensors its requested
input gradients consume and skips unrelated backward GEMMs. Full all-gradient
training takes the selected activation route's complete kernel set. The mask
follows ``requires_grad`` at forward time; it cannot infer a narrower target list passed later to
``torch.autograd.grad``.

Weights are the ``[I, H]`` / ``[H, I]`` ``nn.Linear`` tensors; they enter the
GEMMs transposed and are bound as strided ``.t()`` views (cuDNN reads them
column-major), so no transpose copy is materialized.

Requires an SM100 (Blackwell) device for the fused runtime-fusion engine; on
other architectures the graph build declines and the op raises.

CUDA graphs: the first call for a shape builds and times its plans, which cannot
run during capture. Call the op once eagerly with the same shapes on the same
device and thread (any stream); later calls, including under
``torch.cuda.graph``, reuse the selected plans. A first call under capture
raises instead of invalidating the capture.
"""

import atexit
import logging
import math
import os

import torch

import cudnn
from cudnn._handle import ThreadHandlePool

_LOG = logging.getLogger(__name__)

_BF16 = cudnn.data_type.BFLOAT16
_FP32 = cudnn.data_type.FLOAT

# One cuDNN handle per (thread, device), rebound to the caller's stream on every
# call. Plans are keyed by shape/stride/device only, and each call allocates its
# workspace on the current stream, so concurrent streams never share scratch
# memory and a CUDA-graph capture reuses the plan an eager warm-up selected.
_HANDLES = ThreadHandlePool()
_MM_CACHE = {}
_SWIGLU_CACHE = {}
_DSWIGLU_CACHE = {}
_AUTOTUNE_ITERS = 20

_GRAD_X = 1 << 0
_GRAD_WG = 1 << 1
_GRAD_WU = 1 << 2
_GRAD_WD = 1 << 3
_GRAD_FC1 = _GRAD_X | _GRAD_WG | _GRAD_WU

_ACTIVATION_SILU = "silu"
_ACTIVATION_SITU = "situ"
_KIMI_SITU_BETA = 4.0
_KIMI_SITU_LINEAR_BETA = 25.0


def _normalize_activation_config(activation, situ_beta, situ_linear_beta, *, op_name="gated_mlp"):
    """Return the canonical gated-activation contract used by plans/autograd.

    The activation tag is private; public callers select it by choosing
    :func:`swiglu_mlp` or :func:`situ_mlp`. SiTU requires explicit canonical
    beta values here (the public wrapper supplies its published 4/25 defaults).
    """
    prefix = f"cudnn.gemm.{op_name}"
    if activation not in (_ACTIVATION_SILU, _ACTIVATION_SITU):
        raise ValueError(f"{prefix}: internal activation must be 'silu' or 'situ'; got {activation!r}")
    if activation == _ACTIVATION_SILU:
        if situ_beta is not None or situ_linear_beta is not None:
            raise ValueError(f"{prefix}: internal SiTU betas are invalid on the SiLU route")
        return activation, None, None

    def positive_finite(name, value):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(f"{prefix}: {name} must be a positive finite Python number; got {value!r}")
        value = float(value)
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError(f"{prefix}: {name} must be positive and finite; got {value!r}")
        return value

    return (
        activation,
        positive_finite("beta", situ_beta),
        positive_finite("linear_beta", situ_linear_beta),
    )


def _graph_scalar(g, value, name):
    # Runtime-param scalars work with the op's cuDNN 9.x floor; compile-time
    # constants need cuDNN >= 9.22. The graph owns the value, and the cache key
    # owns its identity, so execute() has no extra tensor/scalar argument.
    return g.tensor_scalar(float(value), cudnn.scalar_type.RUNTIME_PARAM, name=name)


def _refuse_under_capture(what, device):
    # Handle creation allocates device memory and autotuning synchronizes; both
    # invalidate a CUDA-graph capture. The query must target the operand's device,
    # not the ambient one.
    with torch.cuda.device(device):
        capturing = torch.cuda.is_current_stream_capturing()
    if capturing:
        raise RuntimeError(
            f"cudnn.gemm.swiglu_mlp: {what} cannot run during CUDA graph capture; "
            "call the op once eagerly with the same shapes on this device and thread before capturing"
        )


def _handle(device):
    """This thread's cuDNN handle for ``device``, bound to the current stream."""

    def create():
        _refuse_under_capture("cuDNN handle creation", device)
        with torch.cuda.device(device):
            return cudnn.create_handle()

    h = _HANDLES.get(device.index, create)
    cudnn.set_stream(handle=h, stream=torch.cuda.current_stream(device).cuda_stream)
    return h


def _destroy_handles():
    for h in _HANDLES.clear():
        try:
            cudnn.destroy_handle(h)
        except Exception:  # noqa: BLE001 -- CUDA may already be torn down at exit
            pass


atexit.register(_destroy_handles)


def _autotune(g, handle, buffers, tensor_uids):
    """Build every candidate plan, time each one that builds and executes, and
    return ``(best_index, workspace_size)``. The top heuristic plan is not always
    fastest. Candidates that fail to build or execute are skipped with a logged
    reason; if none executes, raise instead of caching a known-failing index."""
    g.check_support()
    g.build_plans(cudnn.build_plan_policy.ALL)
    n = g.get_execution_plan_count()
    if n == 0:
        raise RuntimeError("cudnn.gemm.swiglu_mlp: no execution plan was generated for this graph")
    dev = buffers[0].device
    errors = {}
    sizes = {}
    for i in range(n):
        try:
            sizes[i] = g.get_workspace_size_plan_at_index(i)
        except Exception as exc:  # build_plans(ALL) keeps going past plans that fail to build
            errors[i] = f"build: {exc}"
    times = {}
    with torch.cuda.device(dev):  # events/workspace/sync must be on the graph's device
        ws = torch.empty(max(sizes.values(), default=0), device=dev, dtype=torch.uint8)
        start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        for i in sizes:
            try:
                g.execute_plan_at_index(buffers, ws, index=i, handle=handle, tensor_uids=tensor_uids)  # warm up / validity
                torch.cuda.synchronize(dev)
                start.record()
                for _ in range(_AUTOTUNE_ITERS):
                    g.execute_plan_at_index(buffers, ws, index=i, handle=handle, tensor_uids=tensor_uids)
                stop.record()
                stop.synchronize()
                times[i] = start.elapsed_time(stop) / _AUTOTUNE_ITERS
            except Exception as exc:  # a plan may build but fail to execute on this shape
                errors[i] = f"execute: {exc}"
    for i, reason in errors.items():
        _LOG.info("cudnn.gemm.swiglu_mlp: autotune skipped plan %d of %d: %s", i, n, reason)
    if not times:
        raise RuntimeError(f"cudnn.gemm.swiglu_mlp: all {n} autotune plans failed to build or execute; errors: {errors}")
    best = min(times, key=times.__getitem__)
    return best, sizes[best]


def _workspace(size, device):
    return torch.empty(size, device=device, dtype=torch.uint8)


def _mm(a2, b2):
    """``[M,K] @ [K,N] -> [M,N]`` on cuDNN (cached, autotuned graph keyed by shape/stride/dtype/device)."""
    h = _handle(a2.device)
    a, b = a2.unsqueeze(0), b2.unsqueeze(0)
    key = (tuple(a.shape), tuple(a.stride()), tuple(b.shape), tuple(b.stride()), a.dtype, a2.device.index)
    e = _MM_CACHE.get(key)
    if e is None:
        _refuse_under_capture("plan selection", a2.device)
        g = cudnn.pygraph(handle=h, compute_data_type=_FP32)
        A = g.tensor(dim=list(a.shape), stride=list(a.stride()), data_type=_BF16)
        B = g.tensor(dim=list(b.shape), stride=list(b.stride()), data_type=_BF16)
        C = g.matmul(name="mm", A=A, B=B, compute_data_type=_FP32)
        C.set_output(True).set_data_type(_BF16)
        g.validate()
        g.build_operation_graph()
        g.create_execution_plans([cudnn.heur_mode.A, cudnn.heur_mode.FALLBACK])
        out = torch.empty((1, a.shape[1], b.shape[2]), device=a2.device, dtype=a2.dtype)
        tensor_uids = (A.get_uid(), B.get_uid(), C.get_uid())
        best, ws_size = _autotune(g, h, [a, b, out], tensor_uids)
        e = (g, tensor_uids, best, ws_size)
        _MM_CACHE[key] = e
    g, tensor_uids, best, ws_size = e
    out = torch.empty((1, a.shape[1], b.shape[2]), device=a2.device, dtype=a2.dtype)
    g.execute_plan_at_index([a, b, out], _workspace(ws_size, a2.device), index=best, handle=h, tensor_uids=tensor_uids)
    return out.squeeze(0)


def _swiglu_act(
    x,
    Wg,
    Wu,
    *,
    save_preacts=True,
    activation=_ACTIVATION_SILU,
    situ_beta=None,
    situ_linear_beta=None,
):
    """Fused gated activation in ONE cuDNN kernel, optionally emitting preacts.

    ``activation='silu'`` computes ``silu(gate) * up``. ``activation='situ'``
    computes Kimi's bounded gate and bounded up branch with the supplied betas.
    ``x:[M,H]``, ``Wg,Wu:[I,H]`` are bound as strided ``.t()`` views (no copy).
    Returns ``(h, gate, up):[M,I]``; gate/up are ``None`` for h-only.
    """
    activation, situ_beta, situ_linear_beta = _normalize_activation_config(activation, situ_beta, situ_linear_beta)
    h = _handle(x.device)
    M, H = x.shape
    interm = Wg.shape[0]
    xv = x.unsqueeze(0)
    wg, wu = Wg.t().unsqueeze(0), Wu.t().unsqueeze(0)  # [1,H,interm] column-major views, no copy
    key = (
        M,
        H,
        interm,
        x.dtype,
        xv.stride(),
        wg.stride(),
        wu.stride(),
        bool(save_preacts),
        x.device.index,
        activation,
        situ_beta,
        situ_linear_beta,
    )
    e = _SWIGLU_CACHE.get(key)
    if e is None:
        _refuse_under_capture("plan selection", x.device)
        g = cudnn.pygraph(handle=h, compute_data_type=_FP32)
        X = g.tensor(dim=[1, M, H], stride=list(xv.stride()), data_type=_BF16)
        WG = g.tensor(dim=[1, H, interm], stride=list(wg.stride()), data_type=_BF16)
        WU = g.tensor(dim=[1, H, interm], stride=list(wu.stride()), data_type=_BF16)
        gate = g.matmul(name="gate", A=X, B=WG, compute_data_type=_FP32)
        up = g.matmul(name="up", A=X, B=WU, compute_data_type=_FP32)
        # Keep h numerically independent of whether the pre-activations are exposed:
        # Kimi explicitly casts the two Linear outputs to fp32 inside SiTU, so both
        # activation variants first consume the same BF16-rounded Linear results.
        gate.set_data_type(_BF16)
        up.set_data_type(_BF16)
        if activation == _ACTIVATION_SILU:
            gate_act = g.mul(a=gate, b=g.sigmoid(input=gate))
            up_act = up
        else:
            beta = _graph_scalar(g, situ_beta, "situ_beta")
            linear_beta = _graph_scalar(g, situ_linear_beta, "situ_linear_beta")
            gate_act = g.mul(a=g.mul(a=beta, b=g.tanh(input=g.div(a=gate, b=beta))), b=g.sigmoid(input=gate))
            up_act = g.mul(a=linear_beta, b=g.tanh(input=g.div(a=up, b=linear_beta)))
        hh = g.mul(a=gate_act, b=up_act)
        hh.set_output(True).set_data_type(_BF16)
        if save_preacts:
            gate.set_output(True)  # saved for backward -> no recompute GEMM
            up.set_output(True)
        g.validate()
        g.build_operation_graph()
        g.create_execution_plans([cudnn.heur_mode.A, cudnn.heur_mode.FALLBACK])
        hb = torch.empty(M, interm, device=x.device, dtype=x.dtype)
        tensors = (X, WG, WU, hh)
        buffers = [xv, wg, wu, hb.unsqueeze(0)]
        if save_preacts:
            gb = torch.empty(M, interm, device=x.device, dtype=x.dtype)
            ub = torch.empty(M, interm, device=x.device, dtype=x.dtype)
            tensors += (gate, up)
            buffers.extend((gb.unsqueeze(0), ub.unsqueeze(0)))
        tensor_uids = tuple(t.get_uid() for t in tensors)
        best, ws_size = _autotune(g, h, buffers, tensor_uids)
        e = (g, tensor_uids, best, ws_size)
        _SWIGLU_CACHE[key] = e
    g, tensor_uids, best, ws_size = e
    hb = torch.empty(M, interm, device=x.device, dtype=x.dtype)
    buffers = [xv, wg, wu, hb.unsqueeze(0)]
    if save_preacts:
        gb = torch.empty(M, interm, device=x.device, dtype=x.dtype)
        ub = torch.empty(M, interm, device=x.device, dtype=x.dtype)
        buffers.extend((gb.unsqueeze(0), ub.unsqueeze(0)))
    else:
        gb = ub = None
    g.execute_plan_at_index(buffers, _workspace(ws_size, x.device), index=best, handle=h, tensor_uids=tensor_uids)
    return hb, gb, ub


def _dswiglu(
    dh,
    gate,
    up,
    *,
    activation=_ACTIVATION_SILU,
    situ_beta=None,
    situ_linear_beta=None,
):
    """Fused two-output derivative for ordinary SwiGLU or bounded SiTU.

    For SiTU, both derivatives are activation-specific: the gate includes the
    derivative of ``beta*tanh(gate/beta)*sigmoid(gate)``, while the up branch
    includes ``1-tanh(up/linear_beta)^2``. Returns ``(dgate, dup)``.
    """
    activation, situ_beta, situ_linear_beta = _normalize_activation_config(activation, situ_beta, situ_linear_beta)
    h = _handle(dh.device)
    M, interm = dh.shape
    key = (M, interm, dh.dtype, dh.device.index, activation, situ_beta, situ_linear_beta)
    e = _DSWIGLU_CACHE.get(key)
    if e is None:
        _refuse_under_capture("plan selection", dh.device)
        g = cudnn.pygraph(handle=h, compute_data_type=_FP32)
        DH = g.tensor(dim=[1, M, interm], stride=[M * interm, interm, 1], data_type=_BF16)
        GATE = g.tensor(dim=[1, M, interm], stride=[M * interm, interm, 1], data_type=_BF16)
        UP = g.tensor(dim=[1, M, interm], stride=[M * interm, interm, 1], data_type=_BF16)
        s = g.sigmoid(input=GATE)
        if activation == _ACTIVATION_SILU:
            gate_act = g.mul(a=GATE, b=s)
            gate_grad = g.add(a=s, b=g.sub(a=gate_act, b=g.mul(a=gate_act, b=s)))
            up_act = UP
            up_grad = None
        else:
            one = _graph_scalar(g, 1.0, "one")
            beta = _graph_scalar(g, situ_beta, "situ_beta")
            linear_beta = _graph_scalar(g, situ_linear_beta, "situ_linear_beta")
            gate_tanh = g.tanh(input=g.div(a=GATE, b=beta))
            up_tanh = g.tanh(input=g.div(a=UP, b=linear_beta))
            gate_act = g.mul(a=g.mul(a=beta, b=gate_tanh), b=s)
            up_act = g.mul(a=linear_beta, b=up_tanh)
            gate_grad = g.add(
                a=g.mul(a=g.sub(a=one, b=g.mul(a=gate_tanh, b=gate_tanh)), b=s),
                b=g.mul(a=g.mul(a=beta, b=gate_tanh), b=g.mul(a=s, b=g.sub(a=one, b=s))),
            )
            up_grad = g.sub(a=one, b=g.mul(a=up_tanh, b=up_tanh))
        dup = g.mul(a=DH, b=gate_act)
        if up_grad is not None:
            dup = g.mul(a=dup, b=up_grad)
        dgate = g.mul(a=g.mul(a=DH, b=up_act), b=gate_grad)
        dup.set_output(True).set_data_type(_BF16)
        dgate.set_output(True).set_data_type(_BF16)
        g.validate()
        g.build_operation_graph()
        g.create_execution_plans([cudnn.heur_mode.A, cudnn.heur_mode.FALLBACK])
        dgb = torch.empty(M, interm, device=dh.device, dtype=dh.dtype)
        dub = torch.empty(M, interm, device=dh.device, dtype=dh.dtype)
        tensor_uids = (DH.get_uid(), GATE.get_uid(), UP.get_uid(), dup.get_uid(), dgate.get_uid())
        buffers = [dh.unsqueeze(0), gate.unsqueeze(0), up.unsqueeze(0), dub.unsqueeze(0), dgb.unsqueeze(0)]
        best, ws_size = _autotune(g, h, buffers, tensor_uids)
        e = (g, tensor_uids, best, ws_size)
        _DSWIGLU_CACHE[key] = e
    g, tensor_uids, best, ws_size = e
    dgb = torch.empty(M, interm, device=dh.device, dtype=dh.dtype)
    dub = torch.empty(M, interm, device=dh.device, dtype=dh.dtype)
    g.execute_plan_at_index(
        [dh.unsqueeze(0), gate.unsqueeze(0), up.unsqueeze(0), dub.unsqueeze(0), dgb.unsqueeze(0)],
        _workspace(ws_size, dh.device),
        index=best,
        handle=h,
        tensor_uids=tensor_uids,
    )
    return dgb, dub


_FROST_DSWIGLU_CACHE = {}
# ON by default (set CUDNN_GEMM_SWIGLU_FROST_BWD=0 to force the pointwise path). On
# this dense bf16 shape the B200-tuned 2-CTA strategy brings the FROST GEMM core to
# nvjet parity while the fused epilogue avoids materialising ``dh``. It is the
# default so the fusion saving is captured, and because that saving grows as the
# workload gets pointwise-heavier (fp8 halves the GEMM and adds quant/scale
# pointwise; MoE grouped GEMMs are smaller and more memory-bound). Falls back to
# the pointwise path if FROST explicitly declines a shape, architecture, layout,
# or optional dependency.
_FROST_BWD = os.environ.get("CUDNN_GEMM_SWIGLU_FROST_BWD", "1") != "0"
_FROST_BWD_AUTOTUNE = os.environ.get("CUDNN_GEMM_SWIGLU_FROST_AUTOTUNE", "1") != "0"
_FROST_AUTOTUNE_ITERS = 10
_FROST_AUTOTUNE_REPEATS = 3
_FROST_DECLINE_ERRORS = (NotImplementedError, cudnn.cudnnGraphNotSupportedError, ImportError)


def _frost_dswiglu(
    dout2,
    Wd,
    gate,
    up,
    *,
    activation=_ACTIVATION_SILU,
    situ_beta=None,
    situ_linear_beta=None,
):
    """Fused backward dgrad + dSwiGLU in ONE FROST kernel: ``dh = dout2 @ Wd`` with
    ``dup = dh*silu(gate)`` and ``dgate = dh*silu'(gate)*up`` as the GEMM epilogue,
    so the separate dh GEMM + two dSwiGLU pointwise kernels of :func:`_dswiglu`
    collapse into a single cuTeDSL bare-launch kernel. ``dout2:[M,H]``, ``Wd:[H,I]``
    (natural down weight), ``gate, up:[M,I]``. Returns ``(dgate, dup):[M,I]``. Raises
    on any unsupported case so the caller falls back to the pointwise path.

    FROST takes the natural down weight directly (an N-major / I-contiguous B -- no
    transpose copy; the downstream ``dg.t()`` wgrad operand is likewise a free strided
    view) and keeps ``dh`` on-chip (no HBM round-trip). This is the DEFAULT backward
    stage. The first call for each shape autotunes M128/N128 and M128/N256 using
    CUDA events around the actual inputs, then caches the winner. Both candidates
    use cluster2x1, 2CTAMMA for M > 128; small M retains 1CTAMMA/cluster1x1.
    Autotuning can be disabled with ``CUDNN_GEMM_SWIGLU_FROST_AUTOTUNE=0``, which
    retains the static N256-for-I>=256 policy. Not a transpose
    problem (dense bf16 needs none; ``dg.t()`` is a free view) and not a host-
    overhead one (host is ~1% of these compute-bound GEMMs, and #612 already cut
    it). SiTU is deliberately unsupported here: this FROST graph contains
    ``swish``/``swish_backward`` nodes, so accepting SiTU would silently compute
    the wrong derivative. The caller must use the exact cuDNN pointwise graph.
    """
    activation, situ_beta, situ_linear_beta = _normalize_activation_config(activation, situ_beta, situ_linear_beta)
    if activation != _ACTIVATION_SILU:
        raise NotImplementedError(
            "cudnn.gemm.swiglu_mlp: FROST backward only implements activation='silu'; "
            f"activation={activation!r}, situ_beta={situ_beta}, situ_linear_beta={situ_linear_beta} must use the exact cuDNN fallback"
        )
    operands = (("dout", dout2), ("Wd", Wd), ("gate", gate), ("up", up))
    if any(t.dim() != 2 for _, t in operands):
        raise NotImplementedError("cudnn.gemm.swiglu_mlp: FROST backward requires rank-2 dout/Wd/gate/up operands")
    M, H = dout2.shape
    interm = gate.shape[1]
    if Wd.shape != (H, interm) or gate.shape != (M, interm) or up.shape != (M, interm):
        raise NotImplementedError(
            "cudnn.gemm.swiglu_mlp: FROST backward operand shapes must be "
            f"dout[{M},{H}], Wd[{H},I], gate/up[{M},I]; got Wd{tuple(Wd.shape)}, gate{tuple(gate.shape)}, up{tuple(up.shape)}"
        )
    device = dout2.device
    if device.type != "cuda" or any(t.device != device for _, t in operands):
        raise NotImplementedError("cudnn.gemm.swiglu_mlp: FROST backward requires all operands on one CUDA device")
    if any(t.dtype != torch.bfloat16 for _, t in operands):
        raise NotImplementedError("cudnn.gemm.swiglu_mlp: FROST backward requires bfloat16 dout/Wd/gate/up operands")
    bad_strides = [f"{name}{tuple(tensor.stride())}" for name, tensor in operands if tuple(tensor.stride()) != (tensor.shape[1], 1)]
    if bad_strides:
        # The graph below deliberately declares dense strides. Do not bind a view
        # with different strides to that descriptor: square transposes preserve
        # the shape and otherwise make this mismatch particularly easy to miss.
        raise NotImplementedError("cudnn.gemm.swiglu_mlp: FROST backward requires exact row-major strides (cols, 1); " f"got {', '.join(bad_strides)}")
    if H % 8 or interm % 8:
        raise NotImplementedError("cudnn.gemm.swiglu_mlp: FROST backward's bf16 TMA operands require " f"H and I to be multiples of 8; got H={H}, I={interm}")
    # CuTeDSL currently derives its compilation target from visible CUDA
    # ordinal 0, not from the active context. A same-process heterogeneous-GPU
    # call must decline instead of compiling for one architecture and launching
    # that artifact on another; the caller's cuDNN backend path remains valid.
    if torch.cuda.get_device_capability(device) != torch.cuda.get_device_capability(0):  # allow-device-0
        raise NotImplementedError(
            "cudnn.gemm.swiglu_mlp: FROST backward requires the operand device " "architecture to match visible CUDA device 0's CuTeDSL JIT target"
        )
    misaligned = [name for name, tensor in operands if tensor.data_ptr() % 32]
    if misaligned:
        # 32 B is the maximum vector width used by this dense bf16 epilogue and
        # is stronger than the 16 B TMA base-pointer floor. Standard torch
        # allocations satisfy it; offset views decline rather than reaching a
        # runtime descriptor/alignment ValueError after JIT.
        raise NotImplementedError("cudnn.gemm.swiglu_mlp: FROST backward requires 32-byte-aligned operands; " f"misaligned: {', '.join(misaligned)}")

    # FROST's direct JIT path chooses its compile device from the current CUDA
    # context, unlike the cuDNN-handle paths above. Keep cache construction,
    # allocations, and launch under the tensor's device and pass the caller's
    # PyTorch stream explicitly (None would launch on CUDA stream 0).
    with torch.cuda.device(device):
        torch_stream = torch.cuda.current_stream(device)
        stream = torch_stream.cuda_stream
        capability = torch.cuda.get_device_capability(device)
        key = (M, H, interm, dout2.dtype, device.index, capability)
        e = _FROST_DSWIGLU_CACHE.get(key)
        if isinstance(e, _FrostDeclined):
            # Replaying the decline keeps a capture on the fallback the eager warm-up used.
            raise NotImplementedError(e.reason)
        dgate = torch.empty(1, M, interm, device=device, dtype=dout2.dtype)
        dup = torch.empty(1, M, interm, device=device, dtype=dout2.dtype)

        def launch(entry):
            compiled, bd, out_by, aux_by = entry
            compiled(
                {
                    bd.a_operands[0]: dout2.unsqueeze(0),
                    bd.b_operands[0]: Wd.unsqueeze(0),  # natural [1,H,I], N-major — no transpose
                    out_by["dup"]: dup,
                    out_by["dgate"]: dgate,
                    aux_by["gate_pre"]: gate.unsqueeze(0),
                    aux_by["up_pre"]: up.unsqueeze(0),
                },
                stream=stream,
            )

        if e is None:
            _refuse_under_capture("FROST backward compilation", device)
            try:
                e = _build_frost_dswiglu(M, H, interm, launch, torch_stream)
            except _FROST_DECLINE_ERRORS as exc:
                _FROST_DSWIGLU_CACHE[key] = _FrostDeclined(f"cudnn.gemm.swiglu_mlp: FROST backward declined this shape: {exc!r}")
                raise
            _FROST_DSWIGLU_CACHE[key] = e
        launch(e)
    return dgate.squeeze(0), dup.squeeze(0)


class _FrostDeclined:
    def __init__(self, reason):
        self.reason = reason


def _build_frost_dswiglu(M, H, interm, launch, torch_stream):
    """Compile the FROST dgrad+dSwiGLU candidates and return the fastest entry."""
    from cudnn.gemm.frost.compiler import jit_from_cudnn_graph
    from cudnn.gemm.frost.tile_config import CATALOG

    cta_group = 2 if M > 128 else 1
    cluster_m = 2 if cta_group == 2 else 1
    g = cudnn.pygraph(io_data_type=_BF16, intermediate_data_type=_FP32, compute_data_type=_FP32)
    DY = g.tensor(name="dy", dim=[1, M, H], stride=[M * H, H, 1])
    # Natural down weight [H,I] as an N-major (I-contiguous) B -- FROST takes
    # arbitrary t/n operand layouts, so no transpose copy is needed.
    WD = g.tensor(name="Wd", dim=[1, H, interm], stride=[H * interm, interm, 1])
    G = g.tensor(name="gate_pre", dim=[1, M, interm], stride=[M * interm, interm, 1])
    U = g.tensor(name="up_pre", dim=[1, M, interm], stride=[M * interm, interm, 1])
    dh = g.matmul(A=DY, B=WD, name="dgrad")
    g.mul(a=dh, b=g.swish(input=G), name="dup").set_output(True).set_data_type(_BF16)
    g.mul(a=g.swish_backward(loss=dh, input=G), b=U, name="dgate").set_output(True).set_data_type(_BF16)

    if _FROST_BWD_AUTOTUNE and interm >= 256:
        tile_ns = (128, 256)
    else:
        tile_ns = (256 if interm >= 256 else 128,)
    entries = []
    for tn in tile_ns:
        cfg = next(
            c
            for c in CATALOG
            if (c.pipeline, c.cta_tile_m, c.cta_tile_n, c.cta_tile_k_bytes, c.cga_size_m, c.cga_size_n, c.cta_group)
            == ("sm100", 128, tn, 128, cluster_m, 1, cta_group)
        )
        compiled = jit_from_cudnn_graph(g, config=cfg)
        bd = compiled.binding
        out_by = {o.get_name().split("::")[0]: o for o in bd.outputs}
        aux_by = {a.get_name(): a for a in bd.aux}
        entries.append((compiled, bd, out_by, aux_by))

    if len(entries) == 1:
        e = entries[0]
    else:
        # Warm both candidates before timing. Events and launches share
        # torch_stream, so the measured interval excludes JIT and host work.
        for entry in entries:
            launch(entry)
        torch_stream.synchronize()
        samples = [[] for _ in entries]
        start = torch.cuda.Event(enable_timing=True)
        stop = torch.cuda.Event(enable_timing=True)
        for repeat in range(_FROST_AUTOTUNE_REPEATS):
            order = range(len(entries)) if repeat % 2 == 0 else reversed(range(len(entries)))
            for index in order:
                start.record(torch_stream)
                for _ in range(_FROST_AUTOTUNE_ITERS):
                    launch(entries[index])
                stop.record(torch_stream)
                stop.synchronize()
                samples[index].append(start.elapsed_time(stop) / _FROST_AUTOTUNE_ITERS)
        medians = [sorted(values)[len(values) // 2] for values in samples]
        e = entries[min(range(len(entries)), key=medians.__getitem__)]
    return e


class _GatedMLP(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, Wg, Wu, Wd, grad_mask, activation, situ_beta, situ_linear_beta):
        shp = x.shape
        x2 = x.reshape(-1, shp[-1])
        need_fc1_grad = bool(grad_mask & _GRAD_FC1)
        h, gate, up = _swiglu_act(
            x2,
            Wg,
            Wu,
            save_preacts=need_fc1_grad,
            activation=activation,
            situ_beta=situ_beta,
            situ_linear_beta=situ_linear_beta,
        )  # fused: h-only unless an FC1-related backward needs gate/up
        out = _mm(h, Wd.t())  # transposed weight view; cuDNN reads it column-major, no copy

        saved_names = []
        saved_tensors = []

        def save(name, tensor):
            saved_names.append(name)
            saved_tensors.append(tensor)

        if grad_mask & (_GRAD_WG | _GRAD_WU):
            save("x2", x2)
        if grad_mask & _GRAD_X:
            save("Wg", Wg)
            save("Wu", Wu)
        if need_fc1_grad:
            save("Wd", Wd)
            save("gate", gate)
            # P1 keeps the existing dual-output dSwiGLU for every FC1-related
            # backward. A later single-output specialization can omit up for a
            # Wu-only gradient.
            save("up", up)
        if grad_mask & _GRAD_WD:
            save("h", h)

        ctx.save_for_backward(*saved_tensors)
        ctx.saved_names = tuple(saved_names)
        ctx.grad_mask = grad_mask
        ctx.activation = activation
        ctx.situ_beta = situ_beta
        ctx.situ_linear_beta = situ_linear_beta
        ctx.shp = shp
        ctx.out_features = Wd.shape[0]
        return out.reshape(*shp[:-1], Wd.shape[0])

    @staticmethod
    def backward(ctx, dout):
        saved = dict(zip(ctx.saved_names, ctx.saved_tensors))
        grad_mask = ctx.grad_mask
        # Autograd may supply an expanded/zero-stride gradient (for example from
        # out.sum()). Backend GEMMs and the direct FROST descriptor require a
        # dense matrix; contiguous() is a no-op for the normal dense case.
        dout2 = dout.reshape(-1, ctx.out_features).contiguous()

        dWd = _mm(dout2.t(), saved["h"]) if grad_mask & _GRAD_WD else None

        if grad_mask & _GRAD_FC1:
            Wd, gate, up = (saved[name] for name in ("Wd", "gate", "up"))
            # Saved-tensor hooks may restore the internally dense preactivations
            # with a different valid stride. Both the FROST descriptor and the
            # pointwise fallback declare dense gate/up tensors, so normalize at
            # this boundary (a no-op for the ordinary path).
            gate, up = gate.contiguous(), up.contiguous()
            # P1 retains the existing dual-output dSwiGLU whenever either output
            # is needed. It still skips the whole stage for a Wd-only backward.
            # The current FROST epilogue is exactly SwiGLU-specific. SiTU goes
            # directly to its exact cuDNN derivative graph; never launch swish
            # backward and hope the beta contract is close enough.
            if ctx.activation == _ACTIVATION_SILU:
                if _FROST_BWD:
                    try:
                        dgate, dup = _frost_dswiglu(dout2, Wd, gate, up, activation=ctx.activation)
                    except _FROST_DECLINE_ERRORS:
                        # Fall back outside the handler: the exception's frames hold FROST's outputs.
                        dgate = None
                    if dgate is None:
                        dgate, dup = _dswiglu(_mm(dout2, Wd), gate, up)
                else:
                    dgate, dup = _dswiglu(_mm(dout2, Wd), gate, up)
            else:
                dgate, dup = _dswiglu(
                    _mm(dout2, Wd),
                    gate,
                    up,
                    activation=ctx.activation,
                    situ_beta=ctx.situ_beta,
                    situ_linear_beta=ctx.situ_linear_beta,
                )
        else:
            dgate = dup = None

        if grad_mask & _GRAD_X:
            dx = _mm(dgate, saved["Wg"]) + _mm(dup, saved["Wu"])
            dx = dx.reshape(*ctx.shp)
        else:
            dx = None
        dWg = _mm(dgate.t(), saved["x2"]) if grad_mask & _GRAD_WG else None
        dWu = _mm(dup.t(), saved["x2"]) if grad_mask & _GRAD_WU else None
        return dx, dWg, dWu, dWd, None, None, None, None


def _gated_mlp(x, Wg, Wu, Wd, *, activation, situ_beta, situ_linear_beta, op_name):
    activation, situ_beta, situ_linear_beta = _normalize_activation_config(
        activation,
        situ_beta,
        situ_linear_beta,
        op_name=op_name,
    )
    prefix = f"cudnn.gemm.{op_name}"
    for name, t in (("x", x), ("Wg", Wg), ("Wu", Wu), ("Wd", Wd)):
        if t.dtype != torch.bfloat16:
            raise TypeError(f"{prefix}: {name} must be bfloat16, got {t.dtype}")
        if t.device.type != "cuda":
            raise ValueError(f"{prefix}: {name} must be a CUDA tensor, got device {t.device}")
    if any(t.device != x.device for t in (Wg, Wu, Wd)):
        raise ValueError(f"{prefix}: x, Wg, Wu, and Wd must be on the same CUDA device; " f"got x={x.device}, Wg={Wg.device}, Wu={Wu.device}, Wd={Wd.device}")
    if x.dim() < 2 or Wg.dim() != 2 or Wu.dim() != 2 or Wd.dim() != 2:
        raise ValueError(
            f"{prefix}: expected x[...,H] and 2-D Wg/Wu[I,H], Wd[H,I]; " f"got x{tuple(x.shape)} Wg{tuple(Wg.shape)} Wu{tuple(Wu.shape)} Wd{tuple(Wd.shape)}"
        )
    H = x.shape[-1]
    if Wg.shape != Wu.shape or Wg.shape[1] != H or Wd.shape[0] != H or Wd.shape[1] != Wg.shape[0]:
        raise ValueError(
            f"{prefix}: shape mismatch — x[...,{H}], Wg{tuple(Wg.shape)}, Wu{tuple(Wu.shape)}, Wd{tuple(Wd.shape)}; "
            f"expected Wg/Wu = [I, {H}] and Wd = [{H}, I]"
        )
    # A custom Function's forward always runs with GradMode disabled, while
    # ctx.needs_input_grad still mirrors the inputs' requires_grad flags even under
    # an outer no_grad()/inference_mode(). Capture the outer state here so inference
    # selects the h-only graph even when model parameters remain trainable.
    grad_mask = 0
    if torch.is_grad_enabled():
        for bit, tensor in ((_GRAD_X, x), (_GRAD_WG, Wg), (_GRAD_WU, Wu), (_GRAD_WD, Wd)):
            if tensor.requires_grad:
                grad_mask |= bit
    return _GatedMLP.apply(x, Wg, Wu, Wd, grad_mask, activation, situ_beta, situ_linear_beta)


def swiglu_mlp(x, Wg, Wu, Wd):
    """Dense bf16 SwiGLU-MLP ``(silu(x @ Wg^T) * (x @ Wu^T)) @ Wd^T`` on cuDNN.

    Args:
        x: input activations ``[..., H]`` (bf16).
        Wg, Wu: gate / up ``nn.Linear`` weights ``[I, H]`` (bf16).
        Wd: down ``nn.Linear`` weight ``[H, I]`` (bf16).

    Returns:
        ``[..., H]`` (bf16). Differentiable w.r.t. all four inputs.

    Requires an SM100 (Blackwell) device. Raises on a non-bf16 / non-CUDA input
    or a shape mismatch (the kernels are bf16-only; other dtypes are not silently
    reinterpreted).
    """
    return _gated_mlp(
        x,
        Wg,
        Wu,
        Wd,
        activation=_ACTIVATION_SILU,
        situ_beta=None,
        situ_linear_beta=None,
        op_name="swiglu_mlp",
    )


def situ_mlp(x, Wg, Wu, Wd, *, beta=_KIMI_SITU_BETA, linear_beta=_KIMI_SITU_LINEAR_BETA):
    """Dense bf16 Kimi SiTU-MLP with bounded gate and up branches on cuDNN.

    ``gate_act = beta * tanh(gate / beta) * sigmoid(gate)``

    ``up_act = linear_beta * tanh(up / linear_beta)``

    ``out = (gate_act * up_act) @ Wd^T``

    Args:
        x: input activations ``[..., H]`` (bf16).
        Wg, Wu: gate / up ``nn.Linear`` weights ``[I, H]`` (bf16).
        Wd: down ``nn.Linear`` weight ``[H, I]`` (bf16).
        beta: positive finite gate-tanh scale. Defaults to Kimi K3's 4.0.
        linear_beta: positive finite up-branch tanh scale. Defaults to Kimi K3's 25.0.

    Returns:
        ``[..., H]`` (bf16). Differentiable w.r.t. all four inputs. The current
        FROST backward is SwiGLU-only, so SiTU uses the exact cuDNN derivative
        graph rather than substituting a swish derivative.
    """
    return _gated_mlp(
        x,
        Wg,
        Wu,
        Wd,
        activation=_ACTIVATION_SITU,
        situ_beta=beta,
        situ_linear_beta=linear_beta,
        op_name="situ_mlp",
    )
