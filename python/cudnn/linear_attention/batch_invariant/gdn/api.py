# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
#
# Adapted from FlashInfer's flashinfer/batch_invariant/gdn/api.py (2cc98cb7b792 + PR #10659).

"""Torch-facing entry of the batch-invariant GDN class ``gdn.bf16.c64``:
:func:`cudnn.ops.gated_delta_net_forward`.

Packed argument form (``[T, heads, 128]`` rows, ``cu_seqlens``). The state is an fp32 pool ``initial_state``
``[S, HV, 128, 128]``, addressed by ``state_indices`` (``arange`` when omitted) and updated in place; a slot holds the
sequence's state at its last 64-token boundary, and the rows since it live next to the pool (:mod:`.pool`). Call shapes:

* decode: one token per sequence (``T == N`` and ``prefix_lens is None``). Appends one token to each slot's open chunk
  and returns its row; the 64th row commits the next boundary state. Host-read-free and CUDA-Graph capturable;
* prefill: more tokens than sequences, no ``prefix_lens``. Every sequence runs from its slot's state as a chunk
  boundary (the slot's open rows are dropped);
* with ``prefix_lens`` (tokens of each sequence consumed before the call): a sequence at a multiple of 64 starts from
  its slot's state as a chunk boundary; any other sequence continues its slot's open chunk, whose row count must equal
  ``prefix_lens[i] % 64``.

Without ``initial_state`` the call is stateless: every sequence runs from the zero state in one pinned launch, no state
pool is read or kept, and optional ``train_states`` stores the state each 64-token chunk starts from (:mod:`.train`).

Returns a :class:`cudnn._tupledict.TupleDict` with key ``"output"``, plus ``"final_state"`` when
``output_final_state=True``.
"""

from __future__ import annotations

import functools
import math
import operator
from typing import List, Optional, Sequence, Tuple, Union

import torch

from cudnn._tupledict import TupleDict
from cudnn.quantize.batch_invariant.api import _check_device, _require_cutedsl

from .pool import (
    _resolved_device,
    byte_range,
    capturing,
    get_pool,
    index_tensors,
    refuse_shared,
    unsupported,
    zero_state_prefill,
)
from .spec import CHUNK, CLASS, GDN_ARCHS, HEAD_DIM, uses_step_kernel

_IO = torch.bfloat16


@functools.cache
def _check_runtime(device: torch.device) -> None:
    """A resolved ordinal and the installed DSL are stable for this process.
    Only successes are cached. Shapes and buffer checks remain per call.
    """
    _check_device(device, CLASS, GDN_ARCHS)
    _require_cutedsl("batch-invariant GDN", device)


def _check_inputs(q, k, v, g, beta) -> Tuple[int, int, int]:
    """``(T, HQ, HV)`` after the dtype and shape checks of the five packed inputs."""
    for t, name in ((q, "q"), (k, "k"), (v, "v")):
        if not isinstance(t, torch.Tensor):
            raise TypeError(f"{name} must be a torch.Tensor, got {type(t).__name__}")
        if t.ndim != 3 or t.shape[-1] != HEAD_DIM:
            raise unsupported(CLASS, f"{name} of shape {tuple(t.shape)}", f"[T, heads, {HEAD_DIM}]")
        if t.dtype != _IO:
            raise unsupported(CLASS, f"{name} dtype {t.dtype}", "bf16 q / k / v")
        if not t.is_contiguous():
            raise unsupported(CLASS, f"a non-contiguous {name}", "contiguous inputs")
    T, HQ = int(q.shape[0]), int(q.shape[1])
    HV = int(v.shape[1])
    if k.shape != q.shape or v.shape[0] != T:
        raise unsupported(CLASS, "q / k / v of different token or head counts", "k.shape == q.shape")
    if T == 0:
        raise unsupported(CLASS, "an empty call", "at least one token")
    if HQ == 0 or HV == 0 or HV % HQ:
        raise unsupported(
            CLASS,
            f"{HQ} q heads with {HV} v heads",
            "a v-head count that is a multiple of the q-head count",
        )
    for t, name in ((g, "g"), (beta, "beta")):
        if t is None:
            raise unsupported(CLASS, f"a call without {name}", "fp32 log gates g and fp32 beta")
        if not isinstance(t, torch.Tensor):
            raise TypeError(f"{name} must be a torch.Tensor, got {type(t).__name__}")
        if t.dtype != torch.float32 or tuple(t.shape) != (T, HV):
            raise unsupported(CLASS, f"{name} of shape {tuple(t.shape)} {t.dtype}", f"fp32 [{T}, {HV}]")
        if not t.is_contiguous():
            raise unsupported(CLASS, f"a non-contiguous {name}", "contiguous inputs")
    return T, HQ, HV


def _check_pool(pool: torch.Tensor, HV: int, device: torch.device) -> None:
    if not isinstance(pool, torch.Tensor):
        raise TypeError(f"initial_state must be a torch.Tensor, got {type(pool).__name__}")
    if pool.dtype != torch.float32:
        raise unsupported(
            CLASS,
            f"a {pool.dtype} state",
            "an fp32 state pool (the class's boundary state is the kernel's fp32 carry)",
        )
    if pool.ndim != 4 or tuple(pool.shape[1:]) != (HV, HEAD_DIM, HEAD_DIM):
        raise unsupported(
            CLASS,
            f"a state of shape {tuple(pool.shape)}",
            f"[slots, {HV}, {HEAD_DIM}, {HEAD_DIM}]",
        )
    if not pool.is_contiguous():
        raise unsupported(CLASS, "a non-contiguous state pool", "a contiguous pool")
    if _resolved_device(pool.device) != _resolved_device(device):
        raise unsupported(CLASS, "a state on another device than the inputs", "one device")
    if pool.requires_grad:
        raise unsupported(CLASS, "an initial_state that requires grad", "a plain fp32 state pool")


def _check_pool_no_overlap(pool: torch.Tensor, others: Sequence[Tuple[str, Optional[torch.Tensor]]]) -> None:
    lo, hi = byte_range(pool)
    # All device tensors have already passed the device check.
    for other_name, other in others:
        if other is not None:
            a, b = byte_range(other)
            if lo < b and a < hi:
                raise unsupported(
                    CLASS,
                    f"initial_state that shares memory with {other_name}",
                    "a state pool in a buffer of its own",
                )


def _check_slot_ids(
    indices: Optional[torch.Tensor],
    N: int,
    device: torch.device,
    S: int,
) -> Optional[torch.Tensor]:
    if indices is None:
        if N > S:
            raise unsupported(
                CLASS,
                f"{N} sequences on a pool of {S} slots",
                "state_indices or a pool of at least N slots",
            )
        return None
    if not isinstance(indices, torch.Tensor):
        raise unsupported(CLASS, f"state_indices of type {type(indices).__name__}", f"int32 [{N}]")
    if indices.dtype != torch.int32 or indices.ndim != 1 or indices.numel() != N:
        raise unsupported(
            CLASS,
            f"state_indices of shape {tuple(indices.shape)} {indices.dtype}",
            f"int32 [{N}] (one slot per sequence; a decode batch passes cu_seqlens = arange(N + 1))",
        )
    if _resolved_device(indices.device) != _resolved_device(device):
        raise unsupported(CLASS, "state_indices on another device", "the inputs' device")
    if not indices.is_contiguous():
        raise unsupported(CLASS, "non-contiguous state_indices", "contiguous int32 state_indices")
    return indices


def _host_offsets(
    cu_seqlens: Optional[torch.Tensor],
    cu_seqlens_cpu: Optional[Union[Sequence[int], torch.Tensor]],
    T: int,
    integers_only: bool = False,
) -> List[int]:
    if cu_seqlens is None and cu_seqlens_cpu is None:
        return [0, T]
    src = cu_seqlens_cpu if cu_seqlens_cpu is not None else cu_seqlens
    if integers_only:
        return _checked_offsets(_integers(src), T)
    cu = [int(x) for x in (src.tolist() if isinstance(src, torch.Tensor) else src)]
    return _checked_offsets(cu, T)


def _integers(src: Union[Sequence[int], torch.Tensor]) -> List[int]:
    cu = None
    if isinstance(src, torch.Tensor):
        whole = src.ndim == 1 and not (src.is_floating_point() or src.is_complex())
        if whole and src.dtype != torch.bool:
            cu = src.tolist()
    else:
        try:
            values = list(src)
            if not any(isinstance(x, bool) for x in values):
                cu = [operator.index(x) for x in values]
        except TypeError:
            # Non-iterable or non-integer sequence elements fall through to raise `unsupported(...)` below.
            cu = None
    if cu is None:
        raise unsupported(CLASS, "offsets that are not 1-D integers", "1-D integer offsets")
    return cu


def _checked_offsets(cu: List[int], T: int) -> List[int]:
    if len(cu) < 2 or cu[0] != 0 or cu[-1] != T or any(b <= a for a, b in zip(cu, cu[1:], strict=False)):
        raise unsupported(
            CLASS,
            "cu_seqlens that are not increasing from 0 to the token count",
            "nonempty sequences tiling the tokens",
        )
    return cu


def _check_output(output: Optional[torch.Tensor], v: torch.Tensor) -> None:
    if output is None:
        return
    if not isinstance(output, torch.Tensor):
        raise unsupported(CLASS, f"output of type {type(output).__name__}", f"a contiguous bf16 [T, HV, {HEAD_DIM}] output")
    if output.shape != v.shape or output.dtype != _IO or not output.is_contiguous():
        raise unsupported(
            CLASS,
            "an output of another shape, dtype or layout than v",
            f"a contiguous bf16 [T, HV, {HEAD_DIM}] output",
        )
    if _resolved_device(output.device) != _resolved_device(v.device):
        raise unsupported(CLASS, "an output on another device", "the inputs' device")
    if output.requires_grad:
        raise unsupported(CLASS, "an output that requires grad", "a plain buffer")


def _check_scale(scale: Optional[float]) -> float:
    if scale is None or scale == 0.0:
        return 1.0 / math.sqrt(HEAD_DIM)
    if isinstance(scale, bool) or not isinstance(scale, (int, float)) or not math.isfinite(float(scale)):
        raise unsupported(CLASS, f"scale={scale!r}", "a finite Python float or None")
    return float(scale)


def _stateless(rows, scale_f, output, cu_seqlens, cu_seqlens_cpu, pool_args, train_states=None) -> TupleDict:
    """The call without a pool: whole sequences from the zero state, rows only, nothing kept."""
    v = rows[2]
    dev = _resolved_device(v.device)
    for name, value in pool_args.items():
        if value is not None and value is not False:
            raise unsupported(
                CLASS,
                f"{name} without initial_state",
                "an fp32 state pool the caller keeps, or none of the state arguments " "(whole sequences from the zero state, rows only)",
            )
    _check_output(output, v)
    if capturing(dev):
        raise unsupported(
            CLASS,
            "a call without initial_state inside a CUDA graph capture",
            "an eager call",
        )
    if cu_seqlens is not None and (not isinstance(cu_seqlens, torch.Tensor) or cu_seqlens.ndim != 1 or cu_seqlens.numel() < 2):
        raise unsupported(CLASS, "a malformed cu_seqlens", "a 1-D [N + 1] tensor")
    if output is not None and output.is_inference() and not torch.is_inference_mode_enabled():
        raise unsupported(
            CLASS,
            "an output allocated under inference_mode in a call outside it",
            "a buffer allocated in the mode of the call",
        )
    offs = _host_offsets(cu_seqlens, cu_seqlens_cpu, int(v.shape[0]), True)
    if cu_seqlens is not None and cu_seqlens.numel() != len(offs):
        raise unsupported(
            CLASS,
            "cu_seqlens and cu_seqlens_cpu of different lengths",
            "the same offsets on the device and on the host",
        )
    cu = cu_seqlens
    if cu_seqlens_cpu is not None or not (cu is not None and cu.dtype == torch.int32 and _resolved_device(cu.device) == dev and cu.is_contiguous()):
        cu = None
    named = [("cu_seqlens", cu_seqlens), ("cu_seqlens_cpu", cu_seqlens_cpu)]
    named += zip(("q", "k", "v", "g", "beta"), rows, strict=True)
    if output is not None:
        refuse_shared("an output", output, named)
    if output is not None:
        out = output
    else:
        with torch.cuda.device(dev.index):
            out = torch.empty_like(v)
    plain = tuple(x.detach() for x in rows)
    if train_states is None:
        zero_state_prefill(plain, cu, offs, scale_f, out)
    else:
        from .train import check_train_states, zero_state_prefill_with_states

        named.append(("output", output))
        check_train_states(train_states, int(v.shape[1]), dev, offs, named)
        zero_state_prefill_with_states(plain, offs, train_states, scale_f, out)
        if not train_states.is_inference():
            torch.autograd.graph.increment_version(train_states)
    if output is not None and not output.is_inference():
        torch.autograd.graph.increment_version(output)
    return TupleDict(output=out)


def gated_delta_net_forward(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    *,
    batch_invariant: bool = False,
    scale: Optional[float] = None,
    initial_state: Optional[torch.Tensor] = None,
    output_final_state: bool = False,
    cu_seqlens: Optional[torch.Tensor] = None,
    cu_seqlens_cpu: Optional[Union[Sequence[int], torch.Tensor]] = None,
    use_qk_l2norm_in_kernel: bool = True,
    gate_domain: str = "log",
    output: Optional[torch.Tensor] = None,
    output_state: Optional[torch.Tensor] = None,
    state_indices: Optional[torch.Tensor] = None,
    prefix_lens: Optional[torch.Tensor] = None,
    train_states: Optional[torch.Tensor] = None,
) -> TupleDict:
    """Batch-invariant Gated Delta Net forward (numerical class ``gdn.bf16.c64``) on SM100, SM103 and SM107.

    Computes the packed chunk-64 Gated Delta Net forward pass without context parallelism, with in-kernel Q/K L2
    normalization (``eps = 1e-6``), FP32 log-domain decay gates ``g``, FP32 update gates ``beta``, and FP32 boundary
    states. Every sequence's output rows and 64-token boundary states are bitwise invariant across batch size, sequence
    order, neighbor contents, pool slot assignment, and prefill / chunked-prefill / multi-token-span / single-token
    decode placements.

    Returns a ``TupleDict`` with ``output`` (``[T, HV, 128]`` BF16), and ``final_state`` (``initial_state`` updated in
    place at the last 64-token boundaries) when ``output_final_state=True``.

    Only ``batch_invariant=True`` is served here; :func:`cudnn.linear_attention.gated_delta_net` serves the other
    Gated Delta Net paths.
    """
    if batch_invariant is not True:
        raise unsupported(CLASS, f"batch_invariant={batch_invariant!r}", "batch_invariant=True (cudnn.linear_attention.gated_delta_net serves the other paths)")
    if not isinstance(output_final_state, bool):
        raise unsupported(CLASS, f"output_final_state={output_final_state!r}", "a bool")
    if gate_domain != "log" or not use_qk_l2norm_in_kernel:
        raise unsupported(
            CLASS,
            'gate_domain != "log" or use_qk_l2norm_in_kernel=False',
            'log-domain gates (gate_domain="log") and the in-kernel Q / K l2-norm',
        )
    T, HQ, HV = _check_inputs(q, k, v, g, beta)
    scale_f = _check_scale(scale)

    if q.device.type != "cuda":
        raise unsupported(CLASS, f"device {q.device}", "a CUDA device of architecture SM100 / SM103 / SM107")
    dev = _resolved_device(q.device)
    _check_runtime(dev)

    for t in (k, v, g, beta):
        if _resolved_device(t.device) != dev:
            raise unsupported(CLASS, "inputs on several devices", "one device")

    if initial_state is None:
        return _stateless(
            (q, k, v, g, beta),
            scale_f,
            output,
            cu_seqlens,
            cu_seqlens_cpu,
            dict(
                output_state=output_state,
                state_indices=state_indices,
                prefix_lens=prefix_lens,
                output_final_state=output_final_state,
            ),
            train_states,
        )
    if train_states is not None:
        raise unsupported(
            CLASS,
            "train_states with initial_state",
            "the stateless call (no initial_state), whose state series it stores, or a pool call",
        )
    _check_pool(initial_state, HV, dev)
    pool = initial_state
    if pool.is_inference() and not torch.is_inference_mode_enabled():
        raise unsupported(
            CLASS,
            "an initial_state allocated under inference_mode in a call outside it",
            "a state pool allocated in the mode of the call",
        )
    if output_state is not None and output_state is not pool:
        raise unsupported(
            CLASS,
            "an output_state other than the pool",
            "the pool updated in place (output_state omitted or initial_state itself)",
        )
    _check_output(output, v)
    if output is not None and output.is_inference() and not torch.is_inference_mode_enabled():
        raise unsupported(
            CLASS,
            "an output allocated under inference_mode in a call outside it",
            "a buffer allocated in the mode of the call",
        )
    if cu_seqlens is not None:
        if not isinstance(cu_seqlens, torch.Tensor) or cu_seqlens.ndim != 1 or cu_seqlens.numel() < 2:
            raise unsupported(CLASS, "a malformed cu_seqlens", "a 1-D [N + 1] tensor")
        if cu_seqlens.dtype not in (torch.int32, torch.int64):
            raise unsupported(CLASS, f"cu_seqlens dtype {cu_seqlens.dtype}", "int32 or int64 offsets")
        if cu_seqlens.device.type == "cpu":
            if cu_seqlens_cpu is None:
                cu_seqlens_cpu = cu_seqlens
                cu_seqlens = None
            else:
                raise unsupported(CLASS, "CPU cu_seqlens alongside cu_seqlens_cpu", "device cu_seqlens or cu_seqlens_cpu")
        elif _resolved_device(cu_seqlens.device) != dev or not cu_seqlens.is_contiguous():
            raise unsupported(CLASS, "cu_seqlens on another device or non-contiguous", "contiguous device offsets on the inputs' device")

    cpu_offs: Optional[List[int]] = None
    if cu_seqlens_cpu is not None:
        cpu_offs = _checked_offsets(_integers(cu_seqlens_cpu), T)
        if cu_seqlens is not None and int(cu_seqlens.numel()) != len(cpu_offs):
            raise unsupported(
                CLASS,
                "cu_seqlens and cu_seqlens_cpu of different lengths",
                "the same offsets on the device and on the host",
            )

    if cu_seqlens is not None:
        N = int(cu_seqlens.numel()) - 1
    elif cpu_offs is not None:
        N = len(cpu_offs) - 1
    else:
        N = 1

    default = state_indices is None
    decode = T == N and prefix_lens is None
    checked_slots = _check_slot_ids(state_indices, N, dev, int(pool.shape[0]))
    if prefix_lens is not None and (
        not isinstance(prefix_lens, torch.Tensor)
        or prefix_lens.ndim != 1
        or prefix_lens.numel() != N
        or prefix_lens.dtype not in (torch.int32, torch.int64)
        or _resolved_device(prefix_lens.device) != dev
        or not prefix_lens.is_contiguous()
    ):
        raise unsupported(CLASS, "a malformed prefix_lens", f"a contiguous int32 or int64 [{N}] tensor on the inputs' device")

    rows = (q, k, v, g, beta)
    pool_others = (
        ("q", q),
        ("k", k),
        ("v", v),
        ("g", g),
        ("beta", beta),
        ("cu_seqlens", cu_seqlens),
        ("state_indices", checked_slots),
        ("prefix_lens", prefix_lens),
    )
    if isinstance(cu_seqlens_cpu, torch.Tensor) and cu_seqlens_cpu.device == dev:
        pool_others += (("cu_seqlens_cpu", cu_seqlens_cpu),)
    if output is not None:
        refuse_shared("an output", output, (*pool_others, ("initial_state", pool)))
        pool_others += (("output", output),)
    _check_pool_no_overlap(pool, pool_others)

    gp = get_pool(pool, HQ)
    if gp.HQ != HQ:
        raise unsupported(
            CLASS,
            f"{HQ} q heads on a pool first used with {gp.HQ}",
            "one head geometry per pool",
        )
    if int(pool.shape[0]) < N or gp.slots < N:
        raise unsupported(
            CLASS,
            f"{N} sequences on a pool of {int(pool.shape[0])} slots",
            "one distinct slot per sequence",
        )

    slots = gp.default_slots_slice(N) if checked_slots is None else checked_slots
    if output is not None:
        out = output
    else:
        with torch.cuda.device(dev.index):
            out = torch.empty_like(v)

    def _finish() -> TupleDict:
        if output is not None and not output.is_inference():
            torch.autograd.graph.increment_version(output)
        if not pool.is_inference():
            torch.autograd.graph.increment_version(pool)
        return TupleDict(output=out, final_state=pool) if output_final_state else TupleDict(output=out)

    if decode:
        if cpu_offs is not None and cpu_offs != list(range(T + 1)):
            raise unsupported(
                CLASS,
                "cu_seqlens_cpu that is not [0, 1, ..., T] on a single-token decode batch",
                "one token per sequence",
            )
        gp.step(pool, slots, *rows, scale_f, out)
        return _finish()

    # fewer than 64 tokens in the call, or per sequence by the host offsets: the step kernel alone, nothing read back
    offs = cpu_offs
    if offs is None and (T >= CHUNK or cu_seqlens is None):
        if cu_seqlens is not None and capturing(dev):
            raise unsupported(
                CLASS,
                "a non-decode call of 64 or more tokens inside a CUDA graph capture without cu_seqlens_cpu",
                "matching host sequence offsets in cu_seqlens_cpu",
            )
        offs = _host_offsets(cu_seqlens, None, T, integers_only=True)

    if offs is None or uses_step_kernel(max(b - a for a, b in zip(offs, offs[1:], strict=False))):
        if cu_seqlens is None and cpu_offs is None:
            empty_cu = gp.empty_cu()
            starts, ends = empty_cu, empty_cu
        elif cu_seqlens is not None:
            starts, ends = cu_seqlens[:-1], cu_seqlens[1:]
        elif capturing(dev):
            raise unsupported(
                CLASS,
                "a multi-sequence span inside a CUDA graph capture without a device cu_seqlens tensor",
                "a preallocated device cu_seqlens tensor",
            )
        else:
            (cu_dev,) = index_tensors("cu", cpu_offs, dev, lambda: (cpu_offs,))
            starts, ends = cu_dev[:-1], cu_dev[1:]
        prefix = gp.zero_prefix_slice(N) if prefix_lens is None else prefix_lens
        gp.rebuild(pool)
        gp.span(pool, slots, starts, ends, prefix, rows, scale_f, out)
        return _finish()

    if cu_seqlens is not None and cu_seqlens_cpu is not None and not capturing(dev):
        dev_offs = _integers(cu_seqlens)
        if dev_offs != offs:
            raise unsupported(
                CLASS,
                "cu_seqlens and cu_seqlens_cpu with different values",
                "matching sequence offsets on the device and on the host",
            )

    # Eager prefill has already verified the host mirror. Keep matching device offsets.
    cu = cu_seqlens if cu_seqlens is not None and cu_seqlens.dtype == torch.int32 else None

    whole = prefix_lens is None and not any((b - a) % CHUNK for a, b in zip(offs, offs[1:], strict=False))
    slot_list = None
    if whole and capturing(dev):
        if cu is None and cu_seqlens is not None:
            cu = cu_seqlens
        elif cu is None:
            raise unsupported(
                CLASS,
                "a whole-chunk prefill inside a CUDA graph capture without a device cu_seqlens tensor",
                "a preallocated device cu_seqlens tensor",
            )
    elif default:
        slot_list = list(range(N))
    else:
        slot_list = slots.tolist()
        if len(set(slot_list)) != N or min(slot_list) < 0 or max(slot_list) >= int(pool.shape[0]):
            raise unsupported(
                CLASS,
                "state_indices that repeat a slot or leave the pool",
                "one distinct in-range slot per sequence",
            )
    if whole:
        gp.extend_whole_chunks(pool, slots, slot_list, offs, cu, rows, scale_f, out, default)
        return _finish()
    if capturing(dev):
        raise unsupported(
            CLASS,
            "a prefill with open tails or prefix_lens >= 64 inside a CUDA graph capture",
            "an eager prefill, a whole-chunk prefill, or a <64-token span / decode",
        )
    if prefix_lens is None:
        counts = [0] * N
    else:
        prefix_vals = prefix_lens.tolist()
        if any(p < 0 for p in prefix_vals):
            raise unsupported(CLASS, "a negative prefix_lens", "token counts")
        counts = [int(p) % CHUNK for p in prefix_vals]
    gp.extend(pool, slots, slot_list, counts, offs, cu, rows, scale_f, out)
    return _finish()
