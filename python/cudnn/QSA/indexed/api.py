# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Packed QSA from selected token IDs in four-token groups."""

from functools import lru_cache
import importlib
import math

import torch
from cuda.bindings import driver as cuda

from cudnn.api_base import APIBase, TupleDict, WorkspaceCarver, ws_align
from cudnn._torch_stream import stream_context
from cudnn.QSA._contract import DTYPES, HEAD_GEOMETRIES, check_tensor

KV_HEADS = dict(HEAD_GEOMETRIES)  # query heads -> KV heads


def _validate(q, k, v, indices, scale, grad=None, out32=None, lse=None, cu_seqlens=None):
    if not isinstance(q, torch.Tensor) or not q.is_cuda or q.ndim != 3:
        raise ValueError("q must be a CUDA tensor with shape [T, Hq, 256]")
    total, hq = q.shape[0], q.shape[1]
    if total < 1 or hq not in KV_HEADS or q.shape[2] != 256 or q.numel() > 2**31 - 1:
        raise NotImplementedError("Indexed QSA requires T > 0, 24Q/2KV, 16Q/2KV, 12Q/1KV, 8Q/1KV or 6Q/1KV, D256 and T * Hq * 256 <= INT32_MAX")
    if q.dtype not in DTYPES:
        raise NotImplementedError("Indexed QSA requires BF16 or FP16 q, k, v and grad_out")
    # the queries are the last T rows of the K/V: query i sits at key position keys - T + i
    keys = k.shape[0] if isinstance(k, torch.Tensor) and k.ndim == 3 else total
    if keys < total:
        raise ValueError(f"k and v must have at least as many rows as q ({total}), got {keys}")
    if keys * hq * 256 > 2**31 - 1:
        raise NotImplementedError("Indexed QSA requires K/V rows * Hq * 256 <= INT32_MAX")
    for name, tensor, rows, heads in (("q", q, total, hq), ("k", k, keys, KV_HEADS[hq]), ("v", v, keys, KV_HEADS[hq])):
        check_tensor(name, tensor, (rows, heads, 256), q.dtype, q.device, 16)
    if isinstance(scale, bool) or not isinstance(scale, (int, float)) or not math.isfinite(scale):
        raise ValueError("scale must be a finite host scalar")
    if not isinstance(indices, torch.Tensor) or indices.ndim != 2:
        raise ValueError("indices must have shape [T, W]")
    width = indices.shape[1]
    if width < 4 or width > 2052 or width % 4:
        raise NotImplementedError("Indexed QSA requires an index width divisible by four in [4, 2052]")
    check_tensor("indices", indices, (total, width), torch.int32, q.device)
    if grad is not None:
        check_tensor("grad_out", grad, q.shape, q.dtype, q.device, 16)
        check_tensor("out_fp32", out32, q.shape, torch.float32, q.device, 16)
        check_tensor("lse", lse, (hq, total), torch.float32, q.device)
    if cu_seqlens is not None:
        if not isinstance(cu_seqlens, torch.Tensor) or cu_seqlens.ndim != 1 or cu_seqlens.shape[0] < 2:
            raise ValueError("cu_seqlens must be a 1-D int32 tensor of at least 2 sequence bounds")
        check_tensor("cu_seqlens", cu_seqlens, (cu_seqlens.shape[0],), torch.int32, q.device)
    return total, keys, width


class _QsaIndexedPlan(APIBase):
    """Immutable geometry and compiled kernels. Execute uses caller storage only.

    The backward runs the dense-prefix and two-pass launch sequence of ``cudnn.QSA._backward`` behind the per-query
    compaction, with packed sequence boundaries described by ``cu_seqlens``
    when the caller has them. ``keys`` K/V rows hold the ``total`` queries as their last rows.
    """

    def __init__(self, total, width, device, direction, num_seqs=0, hq=12, max_seq_len=None, deterministic=False, dtype=torch.bfloat16, keys=None):
        with torch.cuda.device(device):
            super().__init__()
        self.total, self.width, self.device, self.direction, self.hq = total, width, device, direction, hq
        self.hkv = KV_HEADS[hq]
        self.keys = total if keys is None else keys
        self.num_seqs = num_seqs
        self.max_seq_len = max_seq_len
        self.deterministic = deterministic
        self.dtype = dtype
        self.layouts = [
            ("ids", (total, width // 4), torch.int32),
            ("counts", (total,), torch.int32),
            *((name, (total,), torch.int32) for name in ("lo", "hi")),
            *((name, (self.keys,), torch.int32) for name in ("first", "last")),
        ]
        self.engine_plan = None
        self.workspace_bytes = sum(ws_align(math.prod(shape) * dtype.itemsize) for _, shape, dtype in self.layouts)

    def check_support(self):
        from cudnn.frost.buffers import CUTEDSL_MIN_VERSION, cutedsl_arch_requirement_error, cutedsl_requirement_error, cutedsl_state, cutedsl_too_old

        installed, version = cutedsl_state()
        if not installed or cutedsl_too_old(version):
            raise ImportError(
                cutedsl_requirement_error("Indexed QSA") or f"Indexed QSA requires nvidia-cutlass-dsl >= {'.'.join(str(x) for x in CUTEDSL_MIN_VERSION)}"
            )
        cc = torch.cuda.get_device_capability(self.device)
        if cc not in ((9, 0), (10, 0), (10, 3), (10, 7)):
            raise NotImplementedError(f"Indexed QSA requires SM90, SM100, SM103 or SM107, got SM{cc[0]}{cc[1]}")
        reason = cutedsl_arch_requirement_error(cc)
        if reason:
            raise NotImplementedError(reason)
        if self.keys != self.total and cc == (10, 7):
            raise NotImplementedError("Indexed QSA with more K/V rows than queries requires SM90, SM100 or SM103")
        self.arch = cc[0] * 10 + cc[1]
        self.sms = torch.cuda.get_device_properties(self.device).multi_processor_count
        if self.direction == "bprop":
            from cudnn.QSA import _backward as engine

            if self.arch != 90 and engine.dsl_cuda_major() < 13:
                # The CUDA 12 CuTe DSL compiler crashes on the SM100+ 12Q/1KV key-major kernel.
                # SM90 uses a separate WGMMA implementation.
                raise NotImplementedError(
                    "Indexed QSA backward requires the CUDA 13 build of CuTe DSL: install 'nvidia-cutlass-dsl[cu13]>=4.8.0' with a CUDA 13 compatible driver"
                )
            mode = engine.SEQ_CU if self.num_seqs else engine.SEQ_SINGLE
            self.engine_plan = engine.plan_for(
                self.keys,
                self.device,
                self.hkv,
                mode,
                max(self.num_seqs, 1),
                self.hq // self.hkv,
                self.max_seq_len,
                self.deterministic,
                query_len=self.total,
            )
            self.workspace_bytes += self.engine_plan.workspace_bytes()
        self._is_supported = True
        return True

    def compile(self):
        self._ensure_support_checked()
        if self._compiled_kernel is not None:
            return
        import cutlass
        from . import _metadata

        dtype = {torch.bfloat16: cutlass.BFloat16, torch.float16: cutlass.Float16}[self.dtype]
        with torch.cuda.device(self.device):
            self._metadata = _metadata.compile_metadata(self.arch, self.width // 4)
            if self.direction == "fprop":
                if self.arch == 90:
                    module = "fprop_sm90"
                elif self.arch == 107 and self.total >= 32768 and self.hq == 12 * self.hkv:
                    module = "fprop_n64_sm107"  # specialised for 12 heads per KV head
                else:
                    module = "fprop_sm100"
                self.impl = importlib.import_module(f"cudnn.QSA.kernels.{module}")
                if module == "fprop_sm100" and self.arch in (100, 103):
                    self._compiled_kernel = self.impl.compile_kernel(dtype, self.hq, self.hkv, self.arch, use_pdl=True)
                else:
                    self._compiled_kernel = self.impl.compile_kernel(dtype, self.hq, self.hkv, self.arch)
            else:
                from cudnn.QSA import _backward as engine

                self.impl = engine
                self._compiled_kernel = engine.compile_kernels(self.engine_plan, dtype)

    def scratch_workspace_bytes(self):
        return self.workspace_bytes

    def execute(self, q, k, v, indices, outputs, scale, workspace, grad=None, out32=None, lse=None, current_stream=None, cu_seqlens=None):
        if self._compiled_kernel is None:
            raise RuntimeError("Indexed QSA plan must be compiled before execute")
        if self.direction == "bprop" and grad is None:
            raise ValueError("grad_out, out_fp32 and lse are required for backward")
        if self.direction == "fprop" and any(value is not None for value in (grad, out32, lse, cu_seqlens)):
            raise ValueError("forward does not accept backward saved state")
        total, keys, width = _validate(q, k, v, indices, scale, grad, out32, lse, cu_seqlens)
        if (total, keys, width, q.shape[1], q.device, q.dtype) != (self.total, self.keys, self.width, self.hq, self.device, self.dtype):
            raise ValueError("Inputs must match the compiled token count, K/V rows, index width, query heads, device and dtype")
        if (0 if cu_seqlens is None else cu_seqlens.shape[0] - 1) != self.num_seqs:
            raise ValueError("cu_seqlens must match the compiled sequence count")
        if len(outputs) != 3:
            raise ValueError("Indexed QSA requires three preallocated outputs")
        specifications = (
            ((q.shape, q.dtype), (q.shape, torch.float32), ((self.hq, total), torch.float32))
            if self.direction == "fprop"
            else ((q.shape, q.dtype), (k.shape, k.dtype), (v.shape, v.dtype))
        )
        for index, (tensor, (shape, dtype)) in enumerate(zip(outputs, specifications)):
            check_tensor(f"output[{index}]", tensor, shape, dtype, q.device, 4 if self.direction == "fprop" and index == 2 else 16)
        if not isinstance(workspace, torch.Tensor) or workspace.device != q.device:
            raise ValueError(f"workspace must be a torch.Tensor on {q.device}")
        carver = WorkspaceCarver(workspace, self.workspace_bytes, "Indexed QSA")
        inputs = (q, k, v, indices) + (() if grad is None else (grad, out32, lse)) + (() if cu_seqlens is None else (cu_seqlens,))
        span = lambda tensor: (tensor.data_ptr(), tensor.data_ptr() + tensor.numel() * tensor.element_size())
        overlaps = lambda a, b: a[0] < b[1] and b[0] < a[1]
        ws_span = (workspace.data_ptr(), workspace.data_ptr() + self.workspace_bytes)
        for tensor in (*inputs, *outputs):
            if overlaps(ws_span, span(tensor)):
                raise ValueError("workspace must not overlap an input or output")
        for index, tensor in enumerate(outputs):
            if any(overlaps(span(tensor), span(other)) for other in (*inputs, *outputs[:index])):
                raise ValueError("outputs must not overlap inputs or each other")
        scratch = {name: carver.take(math.prod(shape), dtype).view(shape) for name, shape, dtype in self.layouts}
        metadata = tuple(scratch[name] for name in ("ids", "counts", "lo", "hi", "first", "last"))
        with torch.cuda.device(q.device), stream_context(current_stream, q.device):
            stream = cuda.CUstream(torch.cuda.current_stream(q.device).cuda_stream)
            self._metadata(indices, *metadata, stream)
            if self.direction == "fprop":
                self.impl.launch(self._compiled_kernel, q, k, v, *outputs, *metadata, float(scale), stream)
            else:
                ids, counts, lo, hi, first, _ = metadata
                engine_scratch = self.engine_plan.carve(carver)
                self.impl.launch(
                    self.engine_plan,
                    self._compiled_kernel,
                    q,
                    k,
                    v,
                    out32,
                    grad,
                    lse,
                    ids,
                    counts,
                    first,
                    lo,
                    hi,
                    *outputs,
                    engine_scratch,
                    float(scale),
                    stream,
                    cu_seqlens=cu_seqlens,
                )
        return outputs


@lru_cache(maxsize=32)
def _plan(total, width, device, direction, num_seqs=0, hq=12, max_seq_len=None, deterministic=False, dtype=torch.bfloat16, keys=None):
    plan = _QsaIndexedPlan(total, width, device, direction, num_seqs, hq, max_seq_len, deterministic, dtype, keys)
    plan.check_support()
    plan.compile()
    return plan


def qsa_indexed_forward(q, k, v, indices, scale=1 / 16):
    """Return ``(out, out_fp32, lse)`` from complete four-token groups and a tail.

    ``k`` and ``v`` may hold more rows than ``q``: the queries are then the last rows of the K/V, query ``i`` at key
    position ``k.shape[0] - q.shape[0] + i``, the position its causal bound and indices refer to.
    """
    total, keys, width = _validate(q, k, v, indices, scale)
    plan = _plan(total, width, q.device, "fprop", 0, q.shape[1], dtype=q.dtype, keys=keys)
    with torch.cuda.device(q.device):
        outputs = (torch.empty_like(q), torch.empty_like(q, dtype=torch.float32), torch.empty((q.shape[1], total), dtype=torch.float32, device=q.device))
        workspace = torch.empty(plan.scratch_workspace_bytes(), dtype=torch.uint8, device=q.device)
        plan.execute(q, k, v, indices, outputs, scale, workspace)
    return TupleDict(zip(("out", "out_fp32", "lse"), outputs))


def qsa_indexed_backward(
    grad_out,
    q,
    k,
    v,
    out_fp32,
    lse,
    indices,
    scale=1 / 16,
    *,
    selection_mode="general",
    cu_seqlens=None,
    max_seq_len=None,
    deterministic=False,
):
    """Return ``(dq, dk, dv)`` in the input type using forward's FP32 output and LSE.

    ``general`` preserves arbitrary group ordering, padding holes and empty rows and treats the rows as one sequence,
    which stays exact for packed documents (the selection says which keys a query sees) but serves only the first
    document on the dense prefix path. ``causal_topk`` declares the top-512 complete four-token blocks plus causal-tail
    contract described in ``docs/operations/sparse_attention/qsa_indexed.md``. Its packed form takes device int32
    ``cu_seqlens`` (``[B + 1]`` prefix sums) and an optional host ``max_seq_len`` bound. Both modes run the same engine.
    ``deterministic=True`` adds the gradients of the dense prefix in a fixed order, at a lower speed, so the same inputs
    and packed layout return the same bytes on every run when every document's groups lie on one four-token grid.
    ``k`` and ``v`` may hold more rows than ``q``, as in ``qsa_indexed_forward``; ``cu_seqlens`` and ``max_seq_len`` then
    describe the K/V rows, and ``dk`` / ``dv`` cover all of them.
    """
    if not isinstance(deterministic, bool):
        raise ValueError("deterministic must be a bool")
    if not isinstance(selection_mode, str) or selection_mode not in ("general", "causal_topk"):
        raise ValueError("selection_mode must be 'general' or 'causal_topk'")
    if selection_mode == "general" and (cu_seqlens is not None or max_seq_len is not None):
        raise ValueError("cu_seqlens and max_seq_len require selection_mode='causal_topk'; general selection encodes its bounds in indices")
    if grad_out is None:
        raise ValueError("grad_out is required")
    total, keys, width = _validate(q, k, v, indices, scale, grad_out, out_fp32, lse, cu_seqlens)
    if selection_mode == "causal_topk":
        if width != 2052 or scale != 1 / 16:
            raise NotImplementedError("causal_topk requires index width 2052 and scale=1/16")
        if max_seq_len is not None and (type(max_seq_len) is not int or not 1 <= max_seq_len <= keys):
            raise ValueError(f"max_seq_len must be a host integer in [1, {keys}]")
        if cu_seqlens is None and max_seq_len is not None and max_seq_len != keys:
            raise ValueError("Without cu_seqlens, max_seq_len must equal the single sequence's token count")
        # the bound sizes the plan, so one the documents cannot fit under would overrun its buffers
        if cu_seqlens is not None and max_seq_len is not None and max_seq_len * (cu_seqlens.shape[0] - 1) < keys:
            raise ValueError("max_seq_len times the number of documents in cu_seqlens must be at least the token count")
    num_seqs = 0 if cu_seqlens is None else cu_seqlens.shape[0] - 1
    # a bound below the crossover on every document plans no sparse path
    plan = _plan(total, width, q.device, "bprop", num_seqs, q.shape[1], max_seq_len if num_seqs else None, deterministic, q.dtype, keys)
    with torch.cuda.device(q.device):
        outputs = (torch.empty_like(q), torch.empty_like(k), torch.empty_like(v))
        workspace = torch.empty(plan.scratch_workspace_bytes(), dtype=torch.uint8, device=q.device)
        plan.execute(q, k, v, indices, outputs, scale, workspace, grad_out, out_fp32, lse, cu_seqlens=cu_seqlens)
    return TupleDict(zip(("dq", "dk", "dv"), outputs))
