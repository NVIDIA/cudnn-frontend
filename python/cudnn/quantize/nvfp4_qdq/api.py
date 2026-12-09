# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Adapted from radixark/miles (miles/kernels/quant/nvfp4_qdq.py):
#   https://github.com/radixark/miles/pull/2864
#   https://github.com/radixark/miles/pull/5206

"""PyTorch entry points for fused CuTe DSL NVFP4 quantize-dequantize (QDQ).

* :func:`nvfp4_qdq_forward` — register-resident 1x16 NVFP4 quantize-dequantize
  on a single contiguous BF16/FP16 CUDA tensor (standard NVFP4 and full Four
  Over Six MAE/MSE, E4M3-max 256/448, exact and FP16 candidate-error matrix).
* :func:`nvfp4_qdq_grouped_forward` — batched 2D-grid QDQ across a sequence of
  discrete BF16/FP16 tensors with zero hidden host-to-device metadata copies.

When ``amax`` / ``amaxes`` is omitted, per-tensor FP32 amax is computed
internally via the private NaN-propagating, bitwise-deterministic CuTe DSL
reduction kernel.
"""

from __future__ import annotations

import functools
from collections.abc import Callable, Sequence
from typing import Optional, TypeVar

import torch

from cudnn._tupledict import TupleDict
from cudnn.frost.buffers import cutedsl_arch_requirement_error, cutedsl_requirement_error

from .config import NVFP4QDQConfig, NVFP4QDQErrorMode, parse_nvfp4_qdq_config

_T = TypeVar("_T")

#: Supported compute capabilities: SM100 (B200), SM103 (B300), and SM107 (Rubin).
NVFP4_QDQ_ARCHS = ((10, 0), (10, 3), (10, 7))
#: Minimum CuTe DSL release required for NVFP4 QDQ kernels (AGENTS.md Rule 7).
CUTEDSL_FLOOR = (4, 8, 0)
#: Architectures whose CuTe target requires a newer DSL compiler binding.
DSL_COMPILER_FLOORS = {(10, 7): (13, 4)}

_FP4_BLOCK_SIZE = 16
_INLINE_BATCH_MAX = 8
_CUDA_GRID_Y_MAX = 65_535
_INT32_MAX = 2**31 - 1
_AMAX_THREADS = 256
_AMAX_MIN_BLOCKS_PER_SM = 8


def _dsl_compiler_version() -> Optional[tuple[int, int]]:
    try:
        from cutlass.base_dsl.version_info import CUDA_VERSION

        return (int(CUDA_VERSION.major), int(CUDA_VERSION.minor))
    except Exception:  # noqa: BLE001 - do not decline on an unreadable version field
        return None


@functools.cache
def _device_meta(device_index: int) -> tuple[tuple[int, int], int]:
    """Cache immutable compute capability and SM count for ``device_index``."""
    capability = torch.cuda.get_device_capability(device_index)
    multiprocessors = torch.cuda.get_device_properties(device_index).multi_processor_count
    return tuple(capability), int(multiprocessors)


def _check_device(device: torch.device, op_name: str) -> tuple[int, tuple[int, int], int]:
    if device.type != "cuda":
        raise ValueError(f"{op_name}: input must be a CUDA tensor; got device {device}.")
    device_index = device.index
    if device_index is None:
        raise RuntimeError(f"{op_name}: CUDA tensor does not have a concrete device index.")
    cc, sm_count = _device_meta(device_index)
    if cc not in NVFP4_QDQ_ARCHS:
        names = ", ".join(f"SM{major}{minor}" for major, minor in NVFP4_QDQ_ARCHS)
        raise NotImplementedError(f"{op_name}: requires one of {names}; found SM{cc[0]}{cc[1]}.")
    return device_index, cc, sm_count


def _cutedsl_support_error(what: str, cc: tuple[int, int]) -> Optional[str]:
    """Return a user-facing error string if the installed CuTe DSL cannot target ``cc``."""
    error = cutedsl_requirement_error(what, floor=CUTEDSL_FLOOR, require_installed=True)
    if error is None:
        error = cutedsl_arch_requirement_error(cc)
    compiler_floor = DSL_COMPILER_FLOORS.get(cc)
    compiler = _dsl_compiler_version() if error is None and compiler_floor is not None else None
    if compiler is not None and compiler < compiler_floor:
        error = (
            f"{what} on SM{cc[0]}{cc[1]} needs a CuTe DSL that compiles with CUDA "
            f"{compiler_floor[0]}.{compiler_floor[1]} or newer; the installed DSL compiles with "
            f"CUDA {compiler[0]}.{compiler[1]}."
        )
    return error


def _require_cutedsl(what: str, cc: tuple[int, int]) -> None:
    """Decline a missing or sub-floor CuTe DSL before importing kernel modules."""
    error = _cutedsl_support_error(what, cc)
    if error is not None:
        raise ImportError(error)


def _validate_tensor(x: torch.Tensor, op_name: str) -> tuple[int, tuple[int, int], int, int, int]:
    if not isinstance(x, torch.Tensor):
        raise TypeError(f"{op_name}: expected a torch.Tensor, got {type(x).__name__}.")
    if not x.is_cuda:
        raise ValueError(f"{op_name}: input must be a CUDA tensor; got device {x.device}.")
    if x.dtype not in (torch.bfloat16, torch.float16):
        raise TypeError(f"{op_name}: supports BF16 and FP16 inputs; got {x.dtype}.")
    if x.ndim < 1:
        raise ValueError(f"{op_name}: requires an input of rank >= 1; got shape {tuple(x.shape)}.")
    if not x.is_contiguous():
        raise ValueError(f"{op_name}: requires a contiguous tensor.")
    if x.is_neg():
        raise ValueError(f"{op_name}: negative tensor views are not supported; call .resolve_neg() first.")
    x_ptr = x.data_ptr()
    if x_ptr % 16 != 0:
        raise ValueError(f"{op_name}: requires a 16-byte-aligned input tensor; got address 0x{x_ptr:x}.")
    if x.shape[-1] % _FP4_BLOCK_SIZE != 0:
        raise ValueError(f"{op_name}: requires last dimension K divisible by {_FP4_BLOCK_SIZE}; got K={x.shape[-1]}.")
    num_elements = x.numel()
    if num_elements == 0:
        raise ValueError(f"{op_name}: does not support empty tensors.")
    if num_elements > _INT32_MAX:
        raise ValueError(f"{op_name}: supports at most {_INT32_MAX} elements; got {num_elements}.")
    device_index, cc, sm_count = _check_device(x.device, op_name)
    return device_index, cc, sm_count, num_elements, x_ptr


def _validate_amax_tensor(amax: torch.Tensor, device: torch.device, op_name: str) -> int:
    if not isinstance(amax, torch.Tensor):
        raise TypeError(f"{op_name}: amax must be a torch.Tensor, got {type(amax).__name__}.")
    if not amax.is_cuda or amax.device != device:
        raise ValueError(f"{op_name}: FP32 per-tensor amax must reside on the input tensor's CUDA device ({device}); got {amax.device}.")
    if amax.dtype != torch.float32 or amax.numel() != 1:
        raise TypeError(f"{op_name}: per-tensor amax must be a 1-element FP32 tensor; got dtype={amax.dtype}, shape={tuple(amax.shape)}.")
    if amax.is_neg():
        raise ValueError(f"{op_name}: amax negative views are not supported; call .resolve_neg() first.")
    return amax.data_ptr()


def _ranges_overlap(a_ptr: int, a_nbytes: int, b_ptr: int, b_nbytes: int) -> bool:
    """Return whether byte ranges ``[a_ptr, a_ptr + a_nbytes)`` and ``[b_ptr, b_ptr + b_nbytes)`` intersect."""
    return a_ptr < b_ptr + b_nbytes and b_ptr < a_ptr + a_nbytes


def _check_no_partial_overlap(in_ptr: int, out_ptr: int, nbytes: int, op_name: str) -> None:
    """Allow exact in-place aliasing while rejecting unsafe partial overlap."""
    if in_ptr == out_ptr:
        return
    if _ranges_overlap(in_ptr, nbytes, out_ptr, nbytes):
        raise ValueError(f"{op_name}: out tensor partially overlaps an input tensor; pass a disjoint or exact in-place buffer.")


def _bump_output_version(out: torch.Tensor) -> None:
    """Notify PyTorch autograd that a caller-owned output buffer was mutated in place."""
    if not out.is_inference():
        torch.autograd.graph.increment_version(out)


def _validate_qdq_out(out: torch.Tensor, shape: tuple[int, ...], dtype: torch.dtype, device: torch.device, op_name: str) -> int:
    if not isinstance(out, torch.Tensor):
        raise TypeError(f"{op_name}: out must be a torch.Tensor, got {type(out).__name__}.")
    if not out.is_cuda or out.device != device:
        raise ValueError(f"{op_name}: out must reside on {device}; got {out.device}.")
    if out.dtype != dtype:
        raise TypeError(f"{op_name}: out dtype must match input dtype {dtype}; got {out.dtype}.")
    if tuple(out.shape) != shape:
        raise ValueError(f"{op_name}: out shape must be {shape}; got {tuple(out.shape)}.")
    if not out.is_contiguous():
        raise ValueError(f"{op_name}: out must be contiguous.")
    if out.is_neg():
        raise ValueError(f"{op_name}: out negative views are not supported; pass a materialized buffer.")
    out_ptr = out.data_ptr()
    if out_ptr % 16 != 0:
        raise ValueError(f"{op_name}: out must be 16-byte aligned; got address 0x{out_ptr:x}.")
    return out_ptr


def _validate_ptr_table(ptr_table: torch.Tensor, num_weights: int, device: torch.device, op_name: str) -> int:
    if not isinstance(ptr_table, torch.Tensor):
        raise TypeError(f"{op_name}: ptr_table must be a torch.Tensor, got {type(ptr_table).__name__}.")
    if not ptr_table.is_cuda or ptr_table.device != device:
        raise ValueError(f"{op_name}: ptr_table must reside on {device}; got {ptr_table.device}.")
    if ptr_table.dtype != torch.int64:
        raise TypeError(f"{op_name}: ptr_table must have dtype torch.int64; got {ptr_table.dtype}.")
    if ptr_table.ndim != 1 or ptr_table.numel() != 2 * num_weights:
        raise ValueError(f"{op_name}: ptr_table must be 1-D with {2 * num_weights} int64 entries; got shape {tuple(ptr_table.shape)}.")
    if not ptr_table.is_contiguous():
        raise ValueError(f"{op_name}: ptr_table must be contiguous.")
    if ptr_table.is_neg():
        raise ValueError(f"{op_name}: ptr_table negative views are not supported; call .resolve_neg() first.")
    ptr = ptr_table.data_ptr()
    if ptr % 8 != 0:
        raise ValueError(f"{op_name}: ptr_table must be 8-byte aligned; got address 0x{ptr:x}.")
    return ptr


def _run_on_device(device_index: int, fn: Callable[[], _T]) -> _T:
    """Invoke ``fn`` with ``device_index`` active, restoring the caller's device."""
    if torch.cuda.current_device() == device_index:
        return fn()
    with torch.cuda.device(device_index):
        return fn()


def _compute_amaxes_on_current_device(
    in_ptrs: Sequence[int],
    *,
    device: torch.device,
    device_index: int,
    sm_count: int,
    is_bfloat16: bool,
    blocks_per_weight: int,
    align32: bool,
) -> torch.Tensor:
    """Compute per-tensor FP32 amaxes on ``device_index`` into a fresh 1-D buffer."""
    from .cutedsl.kernels import get_amax_specialization

    # Resolve specialization before allocating/zeroing so an unwarmed capture never records stray work.
    kernel_fn = get_amax_specialization(
        device_index,
        is_bfloat16,
        align32,
        is_capturing=torch.cuda.is_current_stream_capturing,
    )
    num_weights = len(in_ptrs)
    amaxes_out = torch.zeros(num_weights, dtype=torch.float32, device=device)
    for start in range(0, num_weights, _INLINE_BATCH_MAX):
        end = min(start + _INLINE_BATCH_MAX, num_weights)
        chunk = in_ptrs[start:end]
        chunk_len = len(chunk)
        ctas_per_weight = max(
            1,
            min(
                (blocks_per_weight + _AMAX_THREADS - 1) // _AMAX_THREADS,
                (sm_count * _AMAX_MIN_BLOCKS_PER_SM + chunk_len - 1) // chunk_len,
            ),
        )
        pad = _INLINE_BATCH_MAX - chunk_len
        ptr_args = (*chunk, *(0,) * pad) if pad else tuple(chunk)
        target = amaxes_out if chunk_len == num_weights else amaxes_out[start:end]
        kernel_fn(target, chunk_len, blocks_per_weight, ctas_per_weight, *ptr_args)
    return amaxes_out


def _launch_single_qdq_on_current_device(
    output: torch.Tensor,
    x_ptr: int,
    amax_ptr: int,
    *,
    num_elements: int,
    spec: object,
    caller_out: Optional[torch.Tensor],
) -> torch.Tensor:
    total_blocks = num_elements // _FP4_BLOCK_SIZE
    blocks_per_cta = spec.blocks_per_cta
    num_ctas = (total_blocks + blocks_per_cta - 1) // blocks_per_cta
    spec.launch(output.detach().view(-1), x_ptr, amax_ptr, total_blocks, num_ctas)
    if caller_out is not None:
        _bump_output_version(caller_out)
    return output


def nvfp4_qdq_forward(
    input: torch.Tensor,
    amax: Optional[torch.Tensor] = None,
    *,
    use_4over6: bool = False,
    e4m3_max: int = 448,
    error_mode: str | NVFP4QDQErrorMode = "MAE",
    error_use_fast_math: bool = False,
    out: Optional[torch.Tensor] = None,
) -> TupleDict:
    """Apply register-resident 1x16 NVFP4 quantize-dequantize (QDQ) to ``input``.

    Keeps the E4M3 block scale and packed E2M1 codes in registers and writes
    only the dequantized BF16/FP16 tensor. Arithmetic matches Transformer
    Engine's 1D, 1x16, per-tensor NVFP4 recipe across standard NVFP4 and the
    full Four Over Six matrix.

    Args:
        input: Contiguous BF16 or FP16 CUDA tensor of shape ``(..., K)`` with
            ``K`` a positive multiple of 16, 16-byte aligned (32-byte alignment
            selects the 256-bit vectorized path), and ``0 < numel <= 2^31 - 1``.
        amax: Optional 1-element FP32 CUDA tensor on ``input.device`` holding
            the per-tensor amax. Computed internally via the fast CuTe DSL
            NaN-propagating amax kernel when omitted.
        use_4over6: Enable Four Over Six adaptive scale-4 vs scale-6 selection.
        e4m3_max: E4M3 scale ceiling (``448`` for standard NVFP4; ``256`` or
            ``448`` when ``use_4over6=True``).
        error_mode: Four Over Six candidate error metric (``"MAE"`` or
            ``"MSE"``).
        error_use_fast_math: When ``use_4over6=True``, select FP16-rounded
            candidate-error evaluation (matching Transformer Engine's
            ``NVTE_NVFP4_4OVER6_ERR_USE_FAST_MATH=1`` contract).
        out: Optional preallocated contiguous output tensor matching ``input``'s
            shape, dtype, and device (exact in-place ``out is input`` is safe
            when ``amax`` storage is disjoint; partial overlap with ``input``
            or any overlap with ``amax`` is rejected).

    Returns:
        :class:`TupleDict` ``(out,)`` (unpacks as a 1-tuple; ``result["out"]``
        by name): dequantized BF16 or FP16 tensor with the same shape and dtype
        as ``input``.
    """
    op_name = "nvfp4_qdq_forward"
    config = parse_nvfp4_qdq_config(
        use_4over6=use_4over6,
        e4m3_max=e4m3_max,
        error_mode=error_mode,
        error_use_fast_math=error_use_fast_math,
    )
    device_index, cc, sm_count, num_elements, x_ptr = _validate_tensor(input, op_name)
    amax_ptr = _validate_amax_tensor(amax, input.device, op_name) if amax is not None else 0
    if out is not None:
        out_nbytes = num_elements * input.element_size()
        out_ptr = _validate_qdq_out(out, tuple(input.shape), input.dtype, input.device, op_name)
        _check_no_partial_overlap(x_ptr, out_ptr, out_nbytes, op_name)
        if amax is not None and _ranges_overlap(out_ptr, out_nbytes, amax_ptr, amax.element_size()):
            raise ValueError(f"{op_name}: out tensor overlaps amax; pass a disjoint amax buffer.")
    _require_cutedsl("NVFP4 QDQ", cc)

    def _run() -> torch.Tensor:
        from .cutedsl.kernels import get_qdq_specialization

        nonlocal amax, amax_ptr
        output = torch.empty_like(input) if out is None else out
        align32 = ((x_ptr | output.data_ptr()) & 31) == 0
        # Resolve QDQ specialization before any internal amax launch so an
        # unwarmed CUDA graph capture raises before recording partial work.
        spec = get_qdq_specialization(
            "single",
            device_index,
            input.dtype == torch.bfloat16,
            config,
            align32,
            is_capturing=torch.cuda.is_current_stream_capturing,
        )
        if amax is None:
            buf = _compute_amaxes_on_current_device(
                (x_ptr,),
                device=input.device,
                device_index=device_index,
                sm_count=sm_count,
                is_bfloat16=input.dtype == torch.bfloat16,
                blocks_per_weight=num_elements // _FP4_BLOCK_SIZE,
                align32=(x_ptr & 31) == 0,
            )
            amax = buf
            amax_ptr = buf.data_ptr()
        return _launch_single_qdq_on_current_device(
            output,
            x_ptr,
            amax_ptr,
            num_elements=num_elements,
            spec=spec,
            caller_out=out,
        )

    return TupleDict(out=_run_on_device(device_index, _run))


def nvfp4_qdq_grouped_forward(
    inputs: Sequence[torch.Tensor],
    amaxes: Optional[Sequence[torch.Tensor]] = None,
    *,
    ptr_table: Optional[torch.Tensor] = None,
    use_4over6: bool = False,
    e4m3_max: int = 448,
    error_mode: str | NVFP4QDQErrorMode = "MAE",
    error_use_fast_math: bool = False,
    out: Optional[torch.Tensor] = None,
) -> TupleDict:
    """Apply register-resident 1x16 NVFP4 QDQ across a sequence of discrete tensors.

    Homogeneous groups (matching shape, dtype, and CUDA device) execute via
    2D-grid batched launches with zero hidden host-to-device transfers:

    * ``ptr_table`` provided: one launch across all ``E`` tensors (``1 <= E <= 65535``)
      reading device pointers from ``ptr_table`` (1-D contiguous ``int64`` CUDA
      tensor of length ``2 * E`` laid out as ``[in_0..in_{E-1}, amax_0..amax_{E-1}]``).
    * ``ptr_table is None`` and ``2 <= E <= 8``: one inline-argument launch with
      zero pointer-table allocation.
    * ``ptr_table is None`` and ``E > 8``: ``ceil(E / 8)`` inline-argument
      chunks (CUDA-graph capture safe with zero H2D copies).

    When ``ptr_table is None`` and ``amaxes is None``, per-tensor amaxes are
    computed internally via the batched CuTe DSL NaN-propagating amax kernel.

    When ``ptr_table`` is provided, the kernel reads input and amax device
    addresses directly from ``ptr_table`` with zero host-to-device transfers or
    host reads of table contents:

    * **Matching contract:** callers must populate ``ptr_table[0:E]`` with the
      exact device addresses of ``inputs[0:E]`` and ``ptr_table[E:2E]`` with the
      device addresses of the corresponding 1-element FP32 amax buffers
      (matching ``amaxes[0:E]`` when ``amaxes`` is provided). Because
      ``ptr_table`` is never read back to the host, 16B/32B alignment selection
      and ``out``-overlap validation are derived from ``inputs`` (and ``amaxes``
      when provided).
    * **``amaxes`` precedence:** whether ``amaxes`` is passed or ``None``, the
      kernel always reads amax addresses from ``ptr_table[E:2E]`` and never
      auto-computes amaxes. Passing ``amaxes`` alongside ``ptr_table`` validates
      dtype/shape/device and ``out`` overlap and keeps those tensors referenced
      during the call, but does not override stale entries in
      ``ptr_table[E:2E]``.
    * **Buffer lifetime through replay:** callers must keep ``ptr_table``, every
      input buffer referenced by ``ptr_table[0:E]``, every amax buffer
      referenced by ``ptr_table[E:2E]``, and the output buffer alive and
      disjoint (aside from exact in-place ``out[i]`` matching ``inputs[i]``)
      throughout kernel execution and all CUDA graph replays, updating the
      referenced amax buffers in place whenever inputs change.

    Heterogeneous sequences (when ``ptr_table is None`` and ``out is None``)
    validate every tensor upfront and dispatch per-tensor QDQ launches.

    Args:
        inputs: Sequence of contiguous BF16/FP16 CUDA tensors of shape ``(..., K)``
            with ``K % 16 == 0``. When ``ptr_table`` is provided, ``ptr_table[0:E]``
            must hold the exact device addresses of ``inputs[0:E]``.
        amaxes: Optional sequence of 1-element FP32 CUDA tensors matching
            ``inputs``. When ``ptr_table`` is also provided, ``amaxes`` is
            validated for shape/dtype/device and ``out`` overlap, while the
            kernel reads amax addresses from ``ptr_table[E:2E]``.
        ptr_table: Optional caller-owned 1-D contiguous ``int64`` CUDA tensor of
            shape ``(2 * len(inputs),)`` laid out as
            ``[in_0..in_{E-1}, amax_0..amax_{E-1}]`` matching ``inputs`` (and
            ``amaxes`` when provided); must not overlap ``out`` and must stay
            alive along with all referenced buffers through execution and any
            CUDA graph replay.
        use_4over6: Enable Four Over Six adaptive scale selection.
        e4m3_max: E4M3 scale ceiling (``256`` or ``448``).
        error_mode: Four Over Six candidate error metric (``"MAE"`` or ``"MSE"``).
        error_use_fast_math: Enable FP16-rounded 4over6 candidate-error evaluation.
        out: Optional preallocated contiguous stacked output tensor of shape
            ``(len(inputs), *inputs[0].shape)`` on ``inputs[0].device``. Exact
            in-place aliasing (``out[i]`` matching ``inputs[i]``) is safe;
            partial/cross-expert overlap or overlap with ``amaxes``/``ptr_table``
            is rejected.

    Returns:
        :class:`TupleDict` ``(outputs,)`` (unpacks as a 1-tuple;
        ``result["outputs"]`` by name): tuple of dequantized BF16/FP16 tensors
        matching ``inputs``.
    """
    op_name = "nvfp4_qdq_grouped_forward"
    if isinstance(inputs, torch.Tensor):
        raise TypeError(f"{op_name}: inputs must be a sequence of tensors, not a single Tensor.")
    config = parse_nvfp4_qdq_config(
        use_4over6=use_4over6,
        e4m3_max=e4m3_max,
        error_mode=error_mode,
        error_use_fast_math=error_use_fast_math,
    )
    num_weights = len(inputs)
    if num_weights == 0:
        if amaxes is not None and len(amaxes) != 0:
            raise ValueError(f"{op_name}: expected equal counts of inputs and amaxes, got 0 and {len(amaxes)}.")
        if ptr_table is not None:
            raise ValueError(f"{op_name}: ptr_table must be None when inputs is empty.")
        if out is not None and (not isinstance(out, torch.Tensor) or not out.is_cuda or out.shape[:1] != (0,) or out.is_neg()):
            raise ValueError(f"{op_name}: for empty inputs, out must be a non-negative-view CUDA tensor with leading dimension 0.")
        return TupleDict(outputs=())
    if num_weights > _CUDA_GRID_Y_MAX:
        raise ValueError(f"{op_name}: supports at most {_CUDA_GRID_Y_MAX} tensors per call; got {num_weights}.")
    if amaxes is not None:
        if isinstance(amaxes, torch.Tensor):
            raise TypeError(f"{op_name}: amaxes must be a sequence of tensors, not a single Tensor.")
        if len(amaxes) != num_weights:
            raise ValueError(f"{op_name}: expected equal counts of inputs and amaxes, got {num_weights} and {len(amaxes)}.")

    validated = [_validate_tensor(x, op_name) for x in inputs]
    amax_ptrs_list: list[int] = []
    if amaxes is not None:
        for x, amax in zip(inputs, amaxes, strict=True):
            amax_ptrs_list.append(_validate_amax_tensor(amax, x.device, op_name))

    seen_ccs: set[tuple[int, int]] = set()
    for _, cc, _, _, _ in validated:
        if cc not in seen_ccs:
            _require_cutedsl("NVFP4 QDQ", cc)
            seen_ccs.add(cc)

    first = inputs[0]
    first_device_index, _, first_sm_count, first_numel, _ = validated[0]
    first_shape = tuple(first.shape)
    homogeneous = all(
        item[0] == first_device_index and x.dtype is first.dtype and tuple(x.shape) == first_shape for x, item in zip(inputs, validated, strict=True)
    )

    if not homogeneous:
        if ptr_table is not None:
            raise ValueError(f"{op_name}: ptr_table requires all inputs to share device, dtype, and shape.")
        if out is not None:
            raise ValueError(f"{op_name}: stacked out tensor requires all inputs to share device, dtype, and shape.")
        # Pre-check specializations for every slice during graph capture so a later
        # unwarmed slice cannot leave earlier slices recorded in the capture.
        from .cutedsl.kernels import get_amax_specialization, get_qdq_specialization

        for x, (dev_idx, _, _, _, x_ptr) in zip(inputs, validated, strict=True):
            is_bf16 = x.dtype == torch.bfloat16
            align32 = (x_ptr & 31) == 0
            with torch.cuda.device(dev_idx):
                if torch.cuda.is_current_stream_capturing():
                    get_qdq_specialization("single", dev_idx, is_bf16, config, align32, is_capturing=lambda: True)
                    if amaxes is None:
                        get_amax_specialization(dev_idx, is_bf16, align32, is_capturing=lambda: True)
        return TupleDict(
            outputs=tuple(
                nvfp4_qdq_forward(
                    x,
                    None if amaxes is None else amaxes[idx],
                    use_4over6=config.use_4over6,
                    e4m3_max=config.e4m3_max,
                    error_mode=config.error_mode,
                    error_use_fast_math=config.error_use_fast_math,
                )["out"]
                for idx, x in enumerate(inputs)
            )
        )

    out_shape = (num_weights, *first_shape)
    out_ptr = 0
    total_out_bytes = 0
    if out is not None:
        out_ptr = _validate_qdq_out(out, out_shape, first.dtype, first.device, op_name)
        slice_bytes = first_numel * first.element_size()
        total_out_bytes = num_weights * slice_bytes
        for idx, item in enumerate(validated):
            in_ptr = item[4]
            if in_ptr == out_ptr + idx * slice_bytes:
                continue
            if _ranges_overlap(in_ptr, slice_bytes, out_ptr, total_out_bytes):
                raise ValueError(f"{op_name}: out tensor overlaps input[{idx}]; pass a disjoint or exact in-place buffer.")
        if amaxes is not None:
            for idx, (amax_tensor, amax_ptr) in enumerate(zip(amaxes, amax_ptrs_list, strict=True)):
                if _ranges_overlap(out_ptr, total_out_bytes, amax_ptr, amax_tensor.element_size()):
                    raise ValueError(f"{op_name}: out tensor overlaps amaxes[{idx}]; pass disjoint amax buffers.")

    in_ptrs = tuple(item[4] for item in validated)
    meta_ptr = 0
    if ptr_table is not None:
        meta_ptr = _validate_ptr_table(ptr_table, num_weights, first.device, op_name)
        if out is not None and _ranges_overlap(out_ptr, total_out_bytes, meta_ptr, ptr_table.numel() * ptr_table.element_size()):
            raise ValueError(f"{op_name}: out tensor overlaps ptr_table; pass a disjoint pointer table.")

    ptr_or = 0
    for ptr in in_ptrs:
        ptr_or |= ptr
    align32_inputs = (ptr_or & 31) == 0
    blocks_per_weight = first_numel // _FP4_BLOCK_SIZE
    is_bfloat16 = first.dtype == torch.bfloat16

    if num_weights == 1 and ptr_table is None:
        single_out = out[0] if out is not None else None

        def _run_single() -> tuple[torch.Tensor, ...]:
            from .cutedsl.kernels import get_qdq_specialization

            output_slice = torch.empty_like(first) if single_out is None else single_out
            align32 = ((in_ptrs[0] | output_slice.data_ptr()) & 31) == 0
            spec = get_qdq_specialization(
                "single",
                first_device_index,
                is_bfloat16,
                config,
                align32,
                is_capturing=torch.cuda.is_current_stream_capturing,
            )
            amax_ptr_0 = amax_ptrs_list[0] if amaxes is not None else 0
            computed_buf: Optional[torch.Tensor] = None
            if amaxes is None:
                computed_buf = _compute_amaxes_on_current_device(
                    in_ptrs,
                    device=first.device,
                    device_index=first_device_index,
                    sm_count=first_sm_count,
                    is_bfloat16=is_bfloat16,
                    blocks_per_weight=blocks_per_weight,
                    align32=align32_inputs,
                )
                amax_ptr_0 = computed_buf.data_ptr()
            res = _launch_single_qdq_on_current_device(
                output_slice,
                in_ptrs[0],
                amax_ptr_0,
                num_elements=first_numel,
                spec=spec,
                caller_out=out,
            )
            return (res,)

        return TupleDict(outputs=_run_on_device(first_device_index, _run_single))

    def _run_batched() -> tuple[torch.Tensor, ...]:
        from .cutedsl.kernels import get_qdq_specialization

        output_buf = torch.empty(out_shape, dtype=first.dtype, device=first.device) if out is None else out
        align32 = align32_inputs and ((output_buf.data_ptr() & 31) == 0)
        kind = "batched_meta" if meta_ptr != 0 else "batched_inline"
        # Resolve QDQ specialization before any internal amax launch so an
        # unwarmed capture raises before recording partial work.
        spec = get_qdq_specialization(
            kind,
            first_device_index,
            is_bfloat16,
            config,
            align32,
            is_capturing=torch.cuda.is_current_stream_capturing,
        )
        computed_amaxes: Optional[torch.Tensor] = None
        if meta_ptr == 0 and amaxes is None:
            computed_amaxes = _compute_amaxes_on_current_device(
                in_ptrs,
                device=first.device,
                device_index=first_device_index,
                sm_count=first_sm_count,
                is_bfloat16=is_bfloat16,
                blocks_per_weight=blocks_per_weight,
                align32=align32_inputs,
            )
            amax_ptrs = tuple(computed_amaxes.data_ptr() + idx * 4 for idx in range(num_weights))
        else:
            amax_ptrs = tuple(amax_ptrs_list)

        blocks_per_cta = spec.blocks_per_cta
        ctas_per_weight = (blocks_per_weight + blocks_per_cta - 1) // blocks_per_cta
        if meta_ptr != 0:
            spec.launch(output_buf.detach().view(-1), meta_ptr, num_weights, blocks_per_weight, ctas_per_weight)
            if out is not None:
                _bump_output_version(out)
        else:
            launched = False
            try:
                for start in range(0, num_weights, _INLINE_BATCH_MAX):
                    end = min(start + _INLINE_BATCH_MAX, num_weights)
                    chunk_in = in_ptrs[start:end]
                    chunk_am = amax_ptrs[start:end]
                    count = len(chunk_in)
                    pad = _INLINE_BATCH_MAX - count
                    if pad:
                        in_args = (*chunk_in, *(0,) * pad)
                        am_args = (*chunk_am, *(0,) * pad)
                    else:
                        in_args = chunk_in
                        am_args = chunk_am
                    target = output_buf if count == num_weights else output_buf[start:end]
                    spec.launch(target.detach().view(-1), count, blocks_per_weight, ctas_per_weight, *in_args, *am_args)
                    launched = True
            finally:
                if out is not None and launched:
                    _bump_output_version(out)
        return output_buf.unbind(0)

    return TupleDict(outputs=_run_on_device(first_device_index, _run_batched))


__all__ = [
    "CUTEDSL_FLOOR",
    "DSL_COMPILER_FLOORS",
    "NVFP4_QDQ_ARCHS",
    "NVFP4QDQConfig",
    "NVFP4QDQErrorMode",
    "nvfp4_qdq_forward",
    "nvfp4_qdq_grouped_forward",
    "parse_nvfp4_qdq_config",
]
