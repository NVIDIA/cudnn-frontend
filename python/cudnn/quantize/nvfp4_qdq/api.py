# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Adapted from radixark/miles (miles/kernels/quant/nvfp4_qdq.py, PRs #2864 and #5206).

"""PyTorch entry points for fused CuTe DSL NVFP4 QDQ and amax operations.

* :func:`nvfp4_qdq_forward` — register-resident 1x16 NVFP4 quantize-dequantize
  on a single contiguous BF16/FP16 CUDA tensor (standard NVFP4 and full Four
  Over Six MAE/MSE, E4M3-max 256/448, exact and FP16 candidate-error matrix).
* :func:`nvfp4_qdq_grouped_forward` — batched 2D-grid QDQ across a sequence of
  discrete BF16/FP16 tensors with zero hidden host-to-device metadata copies.
* :func:`nvfp4_amax_forward` — NaN-propagating, bitwise-deterministic FP32
  per-tensor amax reduction.
* :func:`nvfp4_amax_grouped_forward` — batched NaN-propagating FP32 amax
  reduction across a sequence of BF16/FP16 tensors.
"""

from __future__ import annotations

import functools
from collections.abc import Sequence
from typing import Optional

import torch

from cudnn.frost.buffers import cutedsl_arch_requirement_error, cutedsl_requirement_error

from .config import NVFP4QDQConfig, NVFP4QDQErrorMode, parse_nvfp4_qdq_config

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


def _require_cutedsl(what: str, cc: tuple[int, int]) -> None:
    """Decline a missing or sub-floor CuTe DSL before importing kernel modules."""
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
    if error is not None:
        raise ImportError(error)


def _validate_tensor(x: torch.Tensor, op_name: str, *, require_last_dim_multiple: bool) -> tuple[int, tuple[int, int], int, int, int]:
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
    x_ptr = x.data_ptr()
    if x_ptr % 16 != 0:
        raise ValueError(f"{op_name}: requires a 16-byte-aligned input tensor; got address 0x{x_ptr:x}.")
    if require_last_dim_multiple and x.shape[-1] % _FP4_BLOCK_SIZE != 0:
        raise ValueError(f"{op_name}: requires last dimension K divisible by {_FP4_BLOCK_SIZE}; got K={x.shape[-1]}.")
    num_elements = x.numel()
    if num_elements == 0:
        raise ValueError(f"{op_name}: does not support empty tensors.")
    if num_elements % _FP4_BLOCK_SIZE != 0:
        raise ValueError(f"{op_name}: requires numel divisible by {_FP4_BLOCK_SIZE}; got {num_elements}.")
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
    return amax.data_ptr()


def _check_no_partial_overlap(in_ptr: int, out_ptr: int, nbytes: int, op_name: str) -> None:
    """Allow exact in-place aliasing while rejecting unsafe partial overlap."""
    if in_ptr == out_ptr:
        return
    if in_ptr < out_ptr + nbytes and out_ptr < in_ptr + nbytes:
        raise ValueError(f"{op_name}: out tensor partially overlaps an input tensor; pass a disjoint or exact in-place buffer.")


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
    ptr = ptr_table.data_ptr()
    if ptr % 8 != 0:
        raise ValueError(f"{op_name}: ptr_table must be 8-byte aligned; got address 0x{ptr:x}.")
    return ptr


def _launch_amax_chunks_on_current_device(
    amaxes_out: torch.Tensor,
    in_ptrs: Sequence[int],
    *,
    device_index: int,
    sm_count: int,
    is_bfloat16: bool,
    blocks_per_weight: int,
    align32: bool,
) -> None:
    from .kernels import get_amax_specialization

    amaxes_out.zero_()
    kernel_fn = get_amax_specialization(
        device_index,
        is_bfloat16,
        align32,
        is_capturing=torch.cuda.is_current_stream_capturing,
    )
    num_weights = len(in_ptrs)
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


def nvfp4_amax_forward(
    input: torch.Tensor,
    *,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Compute the NaN-propagating, bitwise-deterministic FP32 per-tensor amax of ``input``.

    Accepts a contiguous BF16 or FP16 CUDA tensor of rank >= 1 whose element
    count is a positive multiple of 16 (<= 2^31 - 1) and whose base address is
    16-byte aligned (32-byte alignment selects the 256-bit vectorized path).
    Returns a 0-D FP32 CUDA tensor (or writes into ``out`` when provided).
    """
    op_name = "nvfp4_amax_forward"
    device_index, cc, sm_count, num_elements, x_ptr = _validate_tensor(input, op_name, require_last_dim_multiple=False)
    if out is not None:
        if not isinstance(out, torch.Tensor):
            raise TypeError(f"{op_name}: out must be a torch.Tensor, got {type(out).__name__}.")
        if not out.is_cuda or out.device != input.device:
            raise ValueError(f"{op_name}: out must reside on {input.device}; got {out.device}.")
        if out.dtype != torch.float32 or out.numel() != 1 or not out.is_contiguous():
            raise ValueError(f"{op_name}: out must be a contiguous 1-element FP32 tensor; got dtype={out.dtype}, shape={tuple(out.shape)}.")
        if out.data_ptr() % 4 != 0:
            raise ValueError(f"{op_name}: out must be 4-byte aligned; got address 0x{out.data_ptr():x}.")
    _require_cutedsl("NVFP4 amax", cc)

    blocks_per_weight = num_elements // _FP4_BLOCK_SIZE
    is_bfloat16 = input.dtype == torch.bfloat16
    align32 = (x_ptr & 31) == 0

    def _run() -> torch.Tensor:
        if out is None:
            buf = torch.empty(1, dtype=torch.float32, device=input.device)
            _launch_amax_chunks_on_current_device(
                buf,
                (x_ptr,),
                device_index=device_index,
                sm_count=sm_count,
                is_bfloat16=is_bfloat16,
                blocks_per_weight=blocks_per_weight,
                align32=align32,
            )
            return buf.squeeze(0)
        buf = out.view(1)
        _launch_amax_chunks_on_current_device(
            buf,
            (x_ptr,),
            device_index=device_index,
            sm_count=sm_count,
            is_bfloat16=is_bfloat16,
            blocks_per_weight=blocks_per_weight,
            align32=align32,
        )
        return out

    if torch.cuda.current_device() == device_index:
        return _run()
    with torch.cuda.device(device_index):
        return _run()


def nvfp4_amax_grouped_forward(
    inputs: Sequence[torch.Tensor],
    *,
    out: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, ...]:
    """Compute NaN-propagating FP32 per-tensor amaxes across a sequence of BF16/FP16 tensors.

    Homogeneous groups (matching device, dtype, and element count) execute in
    batched 2D-grid launches (up to 8 tensors per launch, zero H2D copies).
    Heterogeneous sequences validate every tensor upfront and execute one
    reduction launch per tensor. Returns a tuple of 0-D FP32 CUDA tensors.
    """
    op_name = "nvfp4_amax_grouped_forward"
    if isinstance(inputs, torch.Tensor):
        raise TypeError(f"{op_name}: inputs must be a sequence of tensors, not a single Tensor.")
    num_weights = len(inputs)
    if num_weights == 0:
        if out is not None:
            if not isinstance(out, torch.Tensor) or not out.is_cuda or out.dtype != torch.float32 or tuple(out.shape) != (0,):
                raise ValueError(f"{op_name}: for empty inputs, out must be a 1-D CUDA FP32 tensor of shape (0,).")
        return ()
    if num_weights > _CUDA_GRID_Y_MAX:
        raise ValueError(f"{op_name}: supports at most {_CUDA_GRID_Y_MAX} tensors per call; got {num_weights}.")

    validated = [_validate_tensor(x, op_name, require_last_dim_multiple=False) for x in inputs]
    seen_ccs: set[tuple[int, int]] = set()
    for _, cc, _, _, _ in validated:
        if cc not in seen_ccs:
            _require_cutedsl("NVFP4 amax", cc)
            seen_ccs.add(cc)

    first = inputs[0]
    first_device_index, _, first_sm_count, first_numel, _ = validated[0]
    same_device = all(item[0] == first_device_index for item in validated)
    homogeneous = same_device and all(x.dtype is first.dtype and item[3] == first_numel for x, item in zip(inputs, validated, strict=True))

    if out is not None:
        if not isinstance(out, torch.Tensor):
            raise TypeError(f"{op_name}: out must be a torch.Tensor, got {type(out).__name__}.")
        if not same_device:
            raise ValueError(f"{op_name}: out requires all inputs to reside on one CUDA device.")
        if not out.is_cuda or out.device != first.device:
            raise ValueError(f"{op_name}: out must reside on {first.device}; got {out.device}.")
        if out.dtype != torch.float32 or tuple(out.shape) != (num_weights,) or not out.is_contiguous():
            raise ValueError(f"{op_name}: out must be a contiguous 1-D FP32 tensor of shape ({num_weights},); got dtype={out.dtype}, shape={tuple(out.shape)}.")
        if out.data_ptr() % 4 != 0:
            raise ValueError(f"{op_name}: out must be 4-byte aligned; got address 0x{out.data_ptr():x}.")

    if homogeneous:
        in_ptrs = tuple(item[4] for item in validated)
        ptr_or = 0
        for ptr in in_ptrs:
            ptr_or |= ptr
        align32 = (ptr_or & 31) == 0
        blocks_per_weight = first_numel // _FP4_BLOCK_SIZE
        is_bfloat16 = first.dtype == torch.bfloat16

        def _run_homogeneous() -> tuple[torch.Tensor, ...]:
            target = out if out is not None else torch.empty(num_weights, dtype=torch.float32, device=first.device)
            _launch_amax_chunks_on_current_device(
                target,
                in_ptrs,
                device_index=first_device_index,
                sm_count=first_sm_count,
                is_bfloat16=is_bfloat16,
                blocks_per_weight=blocks_per_weight,
                align32=align32,
            )
            return target.unbind(0)

        if torch.cuda.current_device() == first_device_index:
            return _run_homogeneous()
        with torch.cuda.device(first_device_index):
            return _run_homogeneous()

    if out is not None:
        for i, x in enumerate(inputs):
            nvfp4_amax_forward(x, out=out[i : i + 1])
        return out.unbind(0)
    return tuple(nvfp4_amax_forward(x) for x in inputs)


def _launch_single_qdq_on_current_device(
    x: torch.Tensor,
    x_ptr: int,
    amax_ptr: int,
    *,
    device_index: int,
    num_elements: int,
    config: NVFP4QDQConfig,
    out: Optional[torch.Tensor],
) -> torch.Tensor:
    from .kernels import get_qdq_specialization

    output = torch.empty_like(x) if out is None else out
    align32 = ((x_ptr | output.data_ptr()) & 31) == 0
    spec = get_qdq_specialization(
        "single",
        device_index,
        x.dtype == torch.bfloat16,
        config,
        align32,
        is_capturing=torch.cuda.is_current_stream_capturing,
    )
    total_blocks = num_elements // _FP4_BLOCK_SIZE
    blocks_per_cta = spec.blocks_per_cta
    num_ctas = (total_blocks + blocks_per_cta - 1) // blocks_per_cta
    spec.launch(output.view(-1), x_ptr, amax_ptr, total_blocks, num_ctas)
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
) -> torch.Tensor:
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
            the per-tensor amax. Computed via :func:`nvfp4_amax_forward` when
            omitted.
        use_4over6: Enable Four Over Six adaptive scale-4 vs scale-6 selection.
        e4m3_max: E4M3 scale ceiling (``448`` for standard NVFP4; ``256`` or
            ``448`` when ``use_4over6=True``).
        error_mode: Four Over Six candidate error metric (``"MAE"`` or
            ``"MSE"``).
        error_use_fast_math: When ``use_4over6=True``, select FP16-rounded
            candidate-error evaluation (matching Transformer Engine's
            ``NVTE_NVFP4_4OVER6_ERR_USE_FAST_MATH=1`` contract).
        out: Optional preallocated contiguous output tensor matching ``input``'s
            shape, dtype, and device (exact in-place ``out is input`` is safe;
            partial overlap is rejected).

    Returns:
        De-quantized BF16 or FP16 tensor with the same shape and dtype as
        ``input``.
    """
    op_name = "nvfp4_qdq_forward"
    config = parse_nvfp4_qdq_config(
        use_4over6=use_4over6,
        e4m3_max=e4m3_max,
        error_mode=error_mode,
        error_use_fast_math=error_use_fast_math,
    )
    device_index, cc, _, num_elements, x_ptr = _validate_tensor(input, op_name, require_last_dim_multiple=True)
    if out is not None:
        out_ptr = _validate_qdq_out(out, tuple(input.shape), input.dtype, input.device, op_name)
        _check_no_partial_overlap(x_ptr, out_ptr, num_elements * input.element_size(), op_name)
    amax_ptr = _validate_amax_tensor(amax, input.device, op_name) if amax is not None else 0
    _require_cutedsl("NVFP4 QDQ", cc)

    if amax is None:
        amax = nvfp4_amax_forward(input)
        amax_ptr = amax.data_ptr()

    if torch.cuda.current_device() == device_index:
        return _launch_single_qdq_on_current_device(
            input,
            x_ptr,
            amax_ptr,
            device_index=device_index,
            num_elements=num_elements,
            config=config,
            out=out,
        )
    with torch.cuda.device(device_index):
        return _launch_single_qdq_on_current_device(
            input,
            x_ptr,
            amax_ptr,
            device_index=device_index,
            num_elements=num_elements,
            config=config,
            out=out,
        )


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
) -> tuple[torch.Tensor, ...]:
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
    computed via :func:`nvfp4_amax_grouped_forward`. When ``ptr_table`` is
    provided and ``amaxes is None``, the kernel reads the pre-populated amax
    addresses from ``ptr_table[E:2E]``.

    Heterogeneous sequences (when ``ptr_table is None`` and ``out is None``)
    validate every tensor upfront and dispatch per-tensor QDQ launches.

    Args:
        inputs: Sequence of contiguous BF16/FP16 CUDA tensors of shape ``(..., K)``
            with ``K % 16 == 0``.
        amaxes: Optional sequence of 1-element FP32 CUDA tensors matching
            ``inputs``.
        ptr_table: Optional caller-owned 1-D contiguous ``int64`` CUDA tensor of
            shape ``(2 * len(inputs),)`` holding input and amax device addresses.
        use_4over6: Enable Four Over Six adaptive scale selection.
        e4m3_max: E4M3 scale ceiling (``256`` or ``448``).
        error_mode: Four Over Six candidate error metric (``"MAE"`` or ``"MSE"``).
        error_use_fast_math: Enable FP16-rounded 4over6 candidate-error evaluation.
        out: Optional preallocated contiguous stacked output tensor of shape
            ``(len(inputs), *inputs[0].shape)`` on ``inputs[0].device``.

    Returns:
        Tuple of dequantized BF16/FP16 tensors matching ``inputs``.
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
        if out is not None and (not isinstance(out, torch.Tensor) or not out.is_cuda or out.shape[:1] != (0,)):
            raise ValueError(f"{op_name}: for empty inputs, out must have leading dimension 0 on CUDA.")
        return ()
    if num_weights > _CUDA_GRID_Y_MAX:
        raise ValueError(f"{op_name}: supports at most {_CUDA_GRID_Y_MAX} tensors per call; got {num_weights}.")
    if amaxes is not None:
        if isinstance(amaxes, torch.Tensor):
            raise TypeError(f"{op_name}: amaxes must be a sequence of tensors, not a single Tensor.")
        if len(amaxes) != num_weights:
            raise ValueError(f"{op_name}: expected equal counts of inputs and amaxes, got {num_weights} and {len(amaxes)}.")

    validated = [_validate_tensor(x, op_name, require_last_dim_multiple=True) for x in inputs]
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
    first_device_index, _, _, first_numel, _ = validated[0]
    first_shape = tuple(first.shape)
    homogeneous = all(
        item[0] == first_device_index and x.dtype is first.dtype and tuple(x.shape) == first_shape for x, item in zip(inputs, validated, strict=True)
    )

    if not homogeneous:
        if ptr_table is not None:
            raise ValueError(f"{op_name}: ptr_table requires all inputs to share device, dtype, and shape.")
        if out is not None:
            raise ValueError(f"{op_name}: stacked out tensor requires all inputs to share device, dtype, and shape.")
        resolved_amaxes = nvfp4_amax_grouped_forward(inputs) if amaxes is None else amaxes
        return tuple(
            nvfp4_qdq_forward(
                x,
                amax,
                use_4over6=config.use_4over6,
                e4m3_max=config.e4m3_max,
                error_mode=config.error_mode,
                error_use_fast_math=config.error_use_fast_math,
            )
            for x, amax in zip(inputs, resolved_amaxes, strict=True)
        )

    out_shape = (num_weights, *first_shape)
    if out is not None:
        out_ptr = _validate_qdq_out(out, out_shape, first.dtype, first.device, op_name)
        slice_bytes = first_numel * first.element_size()
        total_out_bytes = num_weights * slice_bytes
        for idx, item in enumerate(validated):
            in_ptr = item[4]
            if in_ptr == out_ptr + idx * slice_bytes:
                continue
            if in_ptr < out_ptr + total_out_bytes and out_ptr < in_ptr + slice_bytes:
                raise ValueError(f"{op_name}: out tensor overlaps input[{idx}]; pass a disjoint or exact in-place buffer.")

    meta_ptr = 0
    if ptr_table is not None:
        meta_ptr = _validate_ptr_table(ptr_table, num_weights, first.device, op_name)
    elif amaxes is None:
        resolved_amaxes = nvfp4_amax_grouped_forward(inputs)
        amax_ptrs_list = [a.data_ptr() for a in resolved_amaxes]

    if num_weights == 1 and ptr_table is None:
        single_out = out[0] if out is not None else None
        if torch.cuda.current_device() == first_device_index:
            res = _launch_single_qdq_on_current_device(
                first,
                validated[0][4],
                amax_ptrs_list[0],
                device_index=first_device_index,
                num_elements=first_numel,
                config=config,
                out=single_out,
            )
        else:
            with torch.cuda.device(first_device_index):
                res = _launch_single_qdq_on_current_device(
                    first,
                    validated[0][4],
                    amax_ptrs_list[0],
                    device_index=first_device_index,
                    num_elements=first_numel,
                    config=config,
                    out=single_out,
                )
        return (res,)

    in_ptrs = tuple(item[4] for item in validated)
    amax_ptrs = tuple(amax_ptrs_list)
    ptr_or = 0
    for ptr in in_ptrs:
        ptr_or |= ptr
    align32_inputs = (ptr_or & 31) == 0
    blocks_per_weight = first_numel // _FP4_BLOCK_SIZE
    is_bfloat16 = first.dtype == torch.bfloat16

    def _run_batched() -> tuple[torch.Tensor, ...]:
        from .kernels import get_qdq_specialization

        output_buf = torch.empty(out_shape, dtype=first.dtype, device=first.device) if out is None else out
        align32 = align32_inputs and ((output_buf.data_ptr() & 31) == 0)
        kind = "batched_meta" if meta_ptr != 0 else "batched_inline"
        spec = get_qdq_specialization(
            kind,
            first_device_index,
            is_bfloat16,
            config,
            align32,
            is_capturing=torch.cuda.is_current_stream_capturing,
        )
        blocks_per_cta = spec.blocks_per_cta
        ctas_per_weight = (blocks_per_weight + blocks_per_cta - 1) // blocks_per_cta
        if meta_ptr != 0:
            spec.launch(output_buf.view(-1), meta_ptr, num_weights, blocks_per_weight, ctas_per_weight)
        else:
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
                spec.launch(target.view(-1), count, blocks_per_weight, ctas_per_weight, *in_args, *am_args)
        return output_buf.unbind(0)

    if torch.cuda.current_device() == first_device_index:
        return _run_batched()
    with torch.cuda.device(first_device_index):
        return _run_batched()


__all__ = [
    "CUTEDSL_FLOOR",
    "DSL_COMPILER_FLOORS",
    "NVFP4_QDQ_ARCHS",
    "NVFP4QDQConfig",
    "NVFP4QDQErrorMode",
    "nvfp4_amax_forward",
    "nvfp4_amax_grouped_forward",
    "nvfp4_qdq_forward",
    "nvfp4_qdq_grouped_forward",
    "parse_nvfp4_qdq_config",
]
