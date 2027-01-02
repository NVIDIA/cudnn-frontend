# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Cached BF16/FP32 staging into private symmetric training scratch."""

from __future__ import annotations

from functools import partial
import threading

import torch

from ..._math import round_up
from ._cutedsl import require_megamoe_cutedsl
from ._launch import _to_cute


def _stage_rows(tensor: torch.Tensor, assumed_align: int):
    # Contiguous singleton dimensions may have arbitrary strides. Keep the same
    # row-major ABI even when a single token is the first call to compile.
    if 1 in tensor.shape:
        tensor = tensor.as_strided(tensor.shape, (tensor.shape[1], 1))
    return _to_cute(tensor, assumed_align=assumed_align, dynamic_layout=False).mark_compact_shape_dynamic(mode=0, stride_order=(0, 1))


class Mxfp8TrainingStager:
    """Reuse one staging kernel across live token counts for each input and output format."""

    def __init__(self, hidden: int, top_k: int) -> None:
        self.hidden = int(hidden)
        self.top_k = int(top_k)
        self._compiled: dict[tuple, object] = {}
        self._lock = threading.RLock()

    def _validate(
        self,
        source: torch.Tensor,
        topk_idx: torch.Tensor,
        topk_weights: torch.Tensor,
        output: torch.Tensor,
        output_sf: torch.Tensor,
        output_topk_idx: torch.Tensor,
        output_topk_weights: torch.Tensor,
    ) -> int:
        if source.dtype not in (torch.bfloat16, torch.float32):
            raise TypeError("training staging source must be BF16 or FP32, " f"got {source.dtype}")
        if source.ndim != 2 or source.shape[1] != self.hidden:
            raise ValueError(f"training staging source must have shape (T, {self.hidden})")
        if not source.is_contiguous():
            raise ValueError("training staging source must be contiguous")
        token_count = int(source.shape[0])
        if topk_idx.shape != (token_count, self.top_k):
            raise ValueError("training staging topk_idx shape mismatch")
        if topk_idx.dtype is not torch.int32 or not topk_idx.is_contiguous():
            raise TypeError("training staging topk_idx must be contiguous Int32")
        if topk_weights.shape != topk_idx.shape:
            raise ValueError("training staging topk_weights shape mismatch")
        if topk_weights.dtype is not torch.float32 or not topk_weights.is_contiguous():
            raise TypeError("training staging topk_weights must be contiguous FP32")
        if output.dtype not in (torch.float8_e4m3fn, torch.float8_e5m2) or output.ndim != 2 or output.shape[1] != self.hidden or not output.is_contiguous():
            raise ValueError("training staging output must be contiguous MXFP8 " f"(capacity, {self.hidden})")
        if output.data_ptr() % 16 != 0:
            raise ValueError("training staging output must be 16-byte aligned")
        if token_count > output.shape[0]:
            raise ValueError(f"token count {token_count} exceeds capacity {output.shape[0]}")
        logical_sf_columns = self.hidden // 32
        if (
            output_sf.dtype is not torch.float8_e8m0fnu
            or output_sf.ndim != 2
            or output_sf.shape[0] != round_up(output.shape[0], 128)
            or output_sf.shape[1] < logical_sf_columns
            or not output_sf.is_contiguous()
        ):
            raise ValueError("training staging output_sf has an invalid ABI")
        for name, tensor, dtype in (
            ("output_topk_idx", output_topk_idx, torch.int32),
            ("output_topk_weights", output_topk_weights, torch.float32),
        ):
            if tensor.shape != (output.shape[0], self.top_k) or tensor.dtype is not dtype or not tensor.is_contiguous():
                raise ValueError(f"training staging {name} has an invalid ABI")
        devices = {
            source.device,
            topk_idx.device,
            topk_weights.device,
            output.device,
            output_sf.device,
            output_topk_idx.device,
            output_topk_weights.device,
        }
        if len(devices) != 1:
            raise ValueError("all training staging tensors must share one device")
        return token_count

    def bind_expert_scan(self, snapshot: torch.Tensor, counts: torch.Tensor, ends: torch.Tensor, padding: int):
        """Bind the scan before peer launch. Run it on the bound stream after the expert counts are written."""
        if padding <= 0:
            raise ValueError(f"expert scan padding must be positive, got {padding}")
        for name, tensor in (("snapshot", snapshot), ("counts", counts), ("ends", ends)):
            if tensor.ndim != 1 or tensor.dtype is not torch.int32 or not tensor.is_contiguous() or not tensor.is_cuda:
                raise ValueError(f"expert scan {name} must be a 1D contiguous Int32 CUDA tensor")
        if counts.shape != snapshot.shape or ends.shape != snapshot.shape:
            raise ValueError("expert scan tensors must share one shape")
        if not (snapshot.device == counts.device == ends.device):
            raise ValueError("expert scan tensors must share one device")
        import cuda.bindings.driver as cuda

        device = snapshot.device
        with torch.cuda.device(device):
            dev_idx = torch.cuda.current_device() if device.index is None else int(device.index)
            stream = torch.cuda.current_stream(device)
            key = ("expert_scan", dev_idx, snapshot.numel(), padding)
            args = tuple(_to_cute(t, assumed_align=4, dynamic_layout=False) for t in (snapshot, counts, ends)) + (cuda.CUstream(stream.cuda_stream),)
            with self._lock:
                compiled = self._compiled.get(key)
                if compiled is None:
                    if torch.cuda.is_current_stream_capturing():
                        raise RuntimeError("warm up the expert scan before CUDA graph capture")
                    require_megamoe_cutedsl()
                    import cutlass.cute as cute

                    from ._training_stage_kernel import PaddedExpertScan

                    compiled = cute.compile(PaddedExpertScan(snapshot.numel(), padding), *args)
                    self._compiled[key] = compiled
            return partial(compiled, *args)

    def stage(
        self,
        source: torch.Tensor,
        topk_idx: torch.Tensor,
        topk_weights: torch.Tensor,
        output: torch.Tensor,
        output_sf: torch.Tensor,
        output_topk_idx: torch.Tensor,
        output_topk_weights: torch.Tensor,
        *,
        batch_invariant: bool = False,
    ) -> None:
        """Enqueue the routing sentinel and fused quant-and-routing launch."""

        token_count = self._validate(
            source,
            topk_idx,
            topk_weights,
            output,
            output_sf,
            output_topk_idx,
            output_topk_weights,
        )
        routing_partially_aliased = (topk_idx.data_ptr() == output_topk_idx.data_ptr()) != (topk_weights.data_ptr() == output_topk_weights.data_ptr())
        if routing_partially_aliased:
            raise ValueError("training staging routing inputs must either both alias " "their outputs or neither alias")
        device = source.device
        with torch.cuda.device(device):
            # The forward and backward kernels read all capacity rows. A shorter
            # call must invalidate its tail even when the live routes are in place.
            if token_count < output.shape[0]:
                output_topk_idx[token_count:].fill_(-1)
            if token_count == 0:
                return

            import cuda.bindings.driver as cuda

            dev_idx = torch.cuda.current_device() if device.index is None else int(device.index)
            stream = torch.cuda.current_stream(device)
            # CuTe reads storage directly. A contiguous PyTorch view can still carry a lazy negation.
            resolved_source = source.resolve_neg()
            source_aligned_16 = (not batch_invariant) and (resolved_source.data_ptr() % 16) == 0
            args = (
                _stage_rows(resolved_source, 16 if source_aligned_16 else resolved_source.element_size()),
                _stage_rows(topk_idx.resolve_neg(), 4),
                _stage_rows(topk_weights.resolve_neg(), 4),
                _stage_rows(output, 16),
                _stage_rows(output_sf, 4),
                _stage_rows(output_topk_idx, 4),
                _stage_rows(output_topk_weights, 4),
                cuda.CUstream(stream.cuda_stream),
            )
            key = (
                dev_idx,
                source.dtype,
                output.dtype,
                self.hidden,
                self.top_k,
                output_sf.shape[1],
                batch_invariant,
                source_aligned_16,
            )
            with self._lock:
                compiled = self._compiled.get(key)
                if compiled is None:
                    if torch.cuda.is_current_stream_capturing():
                        raise RuntimeError("MXFP8 training stager must be compiled before " "CUDA graph capture")
                    require_megamoe_cutedsl()
                    import cutlass.cute as cute

                    from ._training_stage_kernel import Mxfp8TrainingStageKernel

                    kernel = Mxfp8TrainingStageKernel(self.hidden, self.top_k, batch_invariant=batch_invariant, source_aligned_16=source_aligned_16)
                    compiled = cute.compile(kernel, *args)
                    self._compiled[key] = compiled
            compiled(*args)


__all__ = ["Mxfp8TrainingStager"]
