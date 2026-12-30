# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
#
# Adapted from FlashInfer's flashinfer/batch_invariant/kda/api.py (2cc98cb7b and PR #10659).

"""Torch-facing entry points for batch-invariant recurrent Kimi Delta Attention (class ``kda.bf16.c16``).

Provides :func:`kimi_delta_attention_forward`,
:func:`kimi_delta_attention_extend_forward`,
:func:`kimi_delta_attention_verify_forward`,
:func:`kimi_delta_attention_accept_tokens`, and
:func:`kimi_delta_attention_reset_state` on SM100, SM103, and SM107.

Every sequence's BF16 output rows ``[B, T, HV, 128]`` and its FP32 state at
every 16-token boundary ``[slots, HV, 128, 128]`` match the pinned BT = 16
chunked prefill bit for bit across full-sequence prefill, chunked prefill (cut
at multiples of 16 tokens), single-token decode, multi-token open-chunk extend,
and speculative multi-token verify/accept, independent of batch size, neighbor
sequences, or slot index. Every unsupported argument raises without falling
back.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple, Union

import torch

from cudnn._buffer_utils import tensor_byte_span
from cudnn._tupledict import TupleDict
from cudnn.frost import init_order
from cudnn.quantize.batch_invariant.api import _check_device, _require_cutedsl

from .pool import MISALIGNED_MSG, ExactPool, get_pool
from .spec import CHUNK, CLASS, HEAD_DIM, KDA_ARCHS, append_split, heads_supported

_IO = torch.bfloat16
_F32_OVERFLOW = float.fromhex("0x1.ffffffp+127")
_HostInts = Union[Sequence[int], torch.Tensor]
MAX_SEQUENCES = 65535
_FIXED_LAYOUT: Dict[Tuple[int, int, int], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}


def _unsupported(got: str, expected: str) -> ValueError:
    return ValueError(f"{CLASS}: unsupported {got}; expected {expected}")


def require_batch_invariant(batch_invariant) -> None:
    if batch_invariant is not True:
        raise _unsupported(f"batch_invariant={batch_invariant!r}", "batch_invariant=True (cudnn.linear_attention.kimi_delta_attention serves the other paths)")


def _require_runtime(device: torch.device) -> None:
    _check_device(device, CLASS, KDA_ARCHS)
    _require_cutedsl("batch-invariant recurrent KDA", device)


def _scale(scale) -> float:
    f = HEAD_DIM**-0.5 if scale is None else float(scale)
    if not abs(f) < _F32_OVERFLOW:
        raise _unsupported(f"scale={scale!r}", "a finite scale (as a float32)")
    return f


def _check_params(A_log, dt_bias, lower_bound, HV: int) -> None:
    if A_log is None or dt_bias is None:
        raise _unsupported("a call without A_log / dt_bias", "the fused gate (A_log and dt_bias given)")
    if not isinstance(A_log, torch.Tensor) or not isinstance(dt_bias, torch.Tensor):
        raise TypeError("A_log and dt_bias must be torch.Tensor")
    if A_log.dtype != torch.float32 or tuple(A_log.shape) != (HV,):
        raise _unsupported(f"A_log {tuple(A_log.shape)} {A_log.dtype}", f"fp32 [{HV}]")
    if dt_bias.dtype != torch.float32 or tuple(dt_bias.shape) not in ((HV, HEAD_DIM), (HV * HEAD_DIM,)):
        raise _unsupported(
            f"dt_bias {tuple(dt_bias.shape)} {dt_bias.dtype}",
            f"fp32 [{HV}, {HEAD_DIM}] or [{HV * HEAD_DIM}]",
        )
    if (
        lower_bound is None
        or isinstance(lower_bound, bool)
        or not isinstance(lower_bound, (int, float))
        or not math.isfinite(lower_bound)
        or not lower_bound < 0.0
    ):
        raise _unsupported(
            f"lower_bound={lower_bound!r}",
            "a finite negative gate lower bound (the softplus gate is another kernel)",
        )


def _check_inputs(q, k, v, g, beta) -> Tuple[int, int]:
    for t, name in ((q, "q"), (k, "k"), (v, "v"), (g, "g")):
        if not isinstance(t, torch.Tensor):
            raise TypeError(f"{name} must be a torch.Tensor")
        if t.ndim != 4 or t.shape[-1] != HEAD_DIM:
            raise _unsupported(f"{name} of shape {tuple(t.shape)}", f"[B, T, heads, {HEAD_DIM}]")
        if t.dtype != _IO:
            raise _unsupported(f"{name} dtype {t.dtype}", "bf16 activations")
    if not isinstance(beta, torch.Tensor):
        raise TypeError("beta must be a torch.Tensor")
    if beta.ndim != 3 or beta.dtype != _IO:
        raise _unsupported(f"beta of shape {tuple(beta.shape)} {beta.dtype}", "bf16 [B, T, HV]")
    B, T, H = q.shape[:3]
    HV = v.shape[2]
    if k.shape != q.shape:
        raise _unsupported("k of a different shape than q", "k.shape == q.shape")
    if v.shape[:2] != (B, T) or g.shape != v.shape or beta.shape != (B, T, HV):
        raise _unsupported(
            "v / g / beta shapes that do not match q",
            "[B, T, HV, 128] and [B, T, HV]",
        )
    if HV != H:
        raise _unsupported(f"GQA with H={H}, HV={HV}", "HV == H")
    if not heads_supported(HV):
        raise _unsupported(
            f"{HV} heads",
            "a multiple of 8 heads, or 1 to 10 or 12 heads (what the pinned prefill route carries)",
        )
    return int(H), int(HV)


def _check_pool(pool: torch.Tensor, HV: int, device: torch.device) -> None:
    if not isinstance(pool, torch.Tensor):
        raise TypeError("initial_state must be a torch.Tensor")
    if pool.dtype != torch.float32:
        raise _unsupported(
            f"a {pool.dtype} state",
            "an fp32 state pool (the class's boundary state is the kernel's fp32 carry)",
        )
    if pool.ndim != 4 or tuple(pool.shape[1:]) != (HV, HEAD_DIM, HEAD_DIM):
        raise _unsupported(
            f"a state of shape {tuple(pool.shape)}",
            f"[slots, {HV}, {HEAD_DIM}, {HEAD_DIM}]",
        )
    if pool.shape[0] == 0:
        raise _unsupported("a state pool with no slot", "at least one slot")
    if pool.requires_grad:
        raise _unsupported("a state pool that requires grad", "a plain fp32 buffer")
    _refuse_inference(pool, "initial_state")
    if not pool.is_contiguous():
        raise _unsupported("a non-contiguous state pool", "a contiguous pool")
    if pool.device != device:
        raise _unsupported("a state on another device than the inputs", "one device")


def _host_ints(src: _HostInts, name: str) -> List[int]:
    """Snapshot once so the values checked are exactly the ones uploaded."""
    if type(src) is torch.Tensor and src.device.type == "cpu" and src.ndim == 1 and src.dtype in (torch.int32, torch.int64):
        return src.tolist()
    if isinstance(src, (tuple, list)):
        values = list(src)
        if all(type(i) is int for i in values):
            return values
    raise _unsupported(name, "a 1-D int32/int64 CPU tensor or a list or tuple of Python integers")


def _upload(values, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    return torch.tensor(values, dtype=dtype, device="cpu").to(device, non_blocking=True)


def _check_offsets(offsets: List[int], total: int) -> None:
    if offsets[0] != 0 or offsets[-1] != total or any(b <= a for a, b in zip(offsets, offsets[1:], strict=False)):
        raise _unsupported("cu_seqlens that are not increasing from 0 to the token count", "nonempty sequences tiling the tokens")


def _check_slot_ids(indices: Optional[torch.Tensor], N: int, device: torch.device, S: int) -> None:
    if indices is None:
        if N > S:
            raise _unsupported(
                f"{N} sequences on a pool of {S} slots",
                "ssm_state_indices or a pool of at least N slots",
            )
        return
    if not isinstance(indices, torch.Tensor):
        raise TypeError("ssm_state_indices must be a torch.Tensor")
    if indices.dtype != torch.int32 or indices.ndim != 1 or indices.numel() != N:
        raise _unsupported(
            f"ssm_state_indices of shape {tuple(indices.shape)} {indices.dtype}",
            f"int32 [{N}] (one slot per sequence; the [N, 1 + S] form belongs to checkpointed spec decode)",
        )
    if indices.device != device:
        raise _unsupported("ssm_state_indices on another device", "the inputs' device")


def _slot_ids(indices: Optional[torch.Tensor], N: int, device: torch.device, S: int) -> torch.Tensor:
    _check_slot_ids(indices, N, device, S)
    return torch.arange(N, dtype=torch.int32, device=device) if indices is None else indices.contiguous()


def _checked_slots(slot_list: List[int], S: int) -> List[int]:
    if len(set(slot_list)) != len(slot_list) or any(s < 0 or s >= S for s in slot_list):
        raise _unsupported(
            "ssm_state_indices that repeat a slot or leave the pool",
            f"unique slots in [0, {S})",
        )
    return slot_list


def _pack(q, k, v, g, beta, H: int, HV: int) -> Tuple[torch.Tensor, ...]:
    rows = (
        q.reshape(-1, H, HEAD_DIM),
        k.reshape(-1, H, HEAD_DIM),
        v.reshape(-1, HV, HEAD_DIM),
        g.reshape(-1, HV, HEAD_DIM),
        beta.reshape(-1, HV),
    )
    rows = tuple(t.contiguous() for t in rows)
    return tuple(t if t.data_ptr() % 16 == 0 else t.clone() for t in rows)


def _check_output(output: torch.Tensor, v: torch.Tensor) -> None:
    if not isinstance(output, torch.Tensor):
        raise TypeError("output must be a torch.Tensor")
    if output.shape != v.shape or output.dtype != _IO or not output.is_contiguous():
        raise _unsupported(
            "an output of another shape, dtype or layout than v",
            "a contiguous bf16 [B, T, HV, 128] output",
        )
    if output.device != v.device:
        raise _unsupported("an output on another device", "the inputs' device")


def _ranges_overlap(a: torch.Tensor, b: torch.Tensor) -> bool:
    if a.device != b.device or a.numel() == 0 or b.numel() == 0:
        return False
    a_lo, a_hi = tensor_byte_span(a)
    b_lo, b_hi = tensor_byte_span(b)
    return a_lo < b_hi and b_lo < a_hi


def _refuse_shared(buffer: torch.Tensor, others, what: str) -> None:
    for t in others:
        if t is not None and _ranges_overlap(buffer, t):
            raise _unsupported(what, "a buffer of its own")


def _refuse_inference(buffer: torch.Tensor, name: str) -> None:
    if buffer.is_inference() and not torch.is_inference_mode_enabled():
        raise _unsupported(
            f"an inference tensor as {name} outside inference mode",
            "a plain buffer, or the call inside torch.inference_mode()",
        )


def _bump_version(buffer: torch.Tensor) -> None:
    if not buffer.is_inference():
        torch.autograd.graph.increment_version(buffer)


def _fixed_layout(B: int, T: int, dev: torch.device) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Cached uniform ``cu_seqlens``, identity ``seq_order``, and ``checkpoint_cu_starts`` ordered via ``init_order``."""
    ordinal = torch.cuda.current_device() if dev.index is None else int(dev.index)
    resolved = torch.device("cuda", ordinal)
    key = (ordinal, int(B), int(T))
    pending = init_order.pending_of(resolved)
    got = _FIXED_LAYOUT.get(key)
    with torch.cuda.device(resolved):
        if got is None:
            per = -(-T // CHUNK)
            cu = torch.arange(0, (B + 1) * T, T, dtype=torch.int64, device=resolved)
            order = torch.arange(B, dtype=torch.int32, device=resolved)
            starts = torch.arange(0, (B + 1) * per, per, dtype=torch.int64, device=resolved)
            got = (cu, order, starts)
            if not torch.cuda.is_current_stream_capturing():
                init_order.record(pending, got)
                _FIXED_LAYOUT[key] = got
        if pending:
            init_order.order_behind(pending, torch.cuda.current_stream(resolved), tuple(init_order.span(t) for t in got))
    return got


def _checkpoints(state_checkpoints, checkpoint_cu_starts, lens, v, others, starts_dev):
    HV, dev = v.shape[2], v.device
    counts = [-(-n // CHUNK) for n in lens]
    total = sum(counts)
    ck = state_checkpoints
    if ck is None:
        ck = torch.empty(total, HV, HEAD_DIM, HEAD_DIM, dtype=_IO, device=dev)
    elif (
        not isinstance(ck, torch.Tensor)
        or ck.device != dev
        or ck.dtype not in (_IO, torch.float32)
        or ck.ndim != 4
        or tuple(ck.shape[1:]) != (HV, HEAD_DIM, HEAD_DIM)
        or ck.shape[0] < total
        or not ck.is_contiguous()
        or ck.data_ptr() % 16
        or ck.requires_grad
    ):
        raise _unsupported(
            "state_checkpoints of another shape, dtype, layout, alignment or device, with too few rows, or requiring grad",
            f"a contiguous bf16 or fp32 [rows, {HV}, 128, 128] buffer with one row per started 16-token chunk of every sequence ({total} here)",
        )
    else:
        _refuse_inference(ck, "state_checkpoints")
        _refuse_shared(
            ck,
            (*others, checkpoint_cu_starts),
            "state_checkpoints that share memory with an input or the output",
        )
    starts = [0]
    for c in counts:
        starts.append(starts[-1] + c)
    cs = checkpoint_cu_starts
    if cs is None:
        cs = starts_dev
        if cs is None:
            cs = torch.tensor(starts, dtype=torch.int64, device=dev)
    elif not isinstance(cs, torch.Tensor) or cs.device != dev or cs.dtype != torch.int64 or cs.ndim != 1 or not cs.is_contiguous() or cs.tolist() != starts:
        raise _unsupported(
            "checkpoint_cu_starts that are not the running count of 16-token chunks",
            "a contiguous int64 [N + 1] CUDA tensor of cumulative ceil(length / 16), or None",
        )
    return ck, cs


def _stateless(
    rows,
    A_log,
    dt_bias,
    lower_bound,
    scale_f,
    cu_seqlens,
    output,
    pool_args,
    checkpoints=(None, None, 0),
):
    from .prefill_bt16 import run_kda_engine

    q, k, v, g, beta = (t.detach() for t in rows)
    dev = v.device
    shape = v.shape
    B, T, HV = shape[:3]
    state_checkpoints, checkpoint_cu_starts, every = checkpoints
    for name, value in pool_args.items():
        if value is not None and not (isinstance(value, bool) and not value):
            raise _unsupported(
                f"{name} without initial_state",
                "an fp32 state pool the caller keeps, or none of the state arguments (whole sequences from the zero state, rows only)",
            )
    count = B if cu_seqlens is None else cu_seqlens.numel() - 1
    if count > MAX_SEQUENCES:
        raise _unsupported(
            f"{count} sequences in one call without initial_state",
            f"at most {MAX_SEQUENCES}",
        )
    inputs = (q, k, v, g, beta, A_log, dt_bias, cu_seqlens)
    if output is not None:
        _check_output(output, v)
        if output.requires_grad:
            raise _unsupported("an output that requires grad", "a plain buffer")
        _refuse_inference(output, "output")
        _refuse_shared(output, (*inputs, checkpoint_cu_starts), "an output that shares memory with an input")
    with torch.cuda.device(dev):
        capturing = torch.cuda.is_current_stream_capturing()
    if capturing:
        raise _unsupported(
            "a call without initial_state inside a CUDA graph capture",
            "an eager call",
        )
    order = starts_dev = None
    if cu_seqlens is not None:
        offs = cu_seqlens.tolist()
        _check_offsets(offs, T)
        lens = [b - a for a, b in zip(offs, offs[1:], strict=False)]
        cu = cu_seqlens.to(torch.int64).contiguous()
    else:
        lens = None
        cu, order, starts_dev = _fixed_layout(B, T, dev)
    ck = cs = None
    if every:
        if isinstance(every, bool) or not isinstance(every, int) or every != CHUNK:
            raise _unsupported(f"checkpoint_every_n_tokens={every!r}", f"{CHUNK}, the class's chunk")
        ck, cs = _checkpoints(
            state_checkpoints,
            checkpoint_cu_starts,
            [T] * B if lens is None else lens,
            v,
            (*inputs, output),
            starts_dev,
        )
    elif state_checkpoints is not None or checkpoint_cu_starts is not None:
        raise _unsupported(
            "state_checkpoints or checkpoint_cu_starts without checkpoint_every_n_tokens",
            f"checkpoint_every_n_tokens={CHUNK} with them",
        )
    q_p, k_p, v_p, g_p, beta_p = (t.view(1, B * T, *t.shape[1:]) for t in _pack(q, k, v, g, beta, HV, HV))
    aligned = output is not None and output.data_ptr() % 16 == 0
    out = output if aligned else torch.empty(shape, dtype=_IO, device=dev)
    run_kda_engine(
        q=q_p,
        k=k_p,
        v=v_p,
        g=g_p,
        a_log=A_log.detach().contiguous(),
        dt_bias=dt_bias.detach().reshape(HV, HEAD_DIM).contiguous(),
        beta=beta_p,
        cu_seqlens=cu,
        out=out.view(1, B * T, HV, HEAD_DIM),
        lower_bound=float(lower_bound),
        scale=scale_f,
        initial_state=None,
        final_state=None,
        state_indices=None,
        seq_order=order,
        state_ckpt=ck,
        checkpoint_cu_starts=cs,
        checkpoint_state_indices=None,
        ckpt_interval=CHUNK if ck is not None else 0,
    )
    if output is not None and out is not output:
        output.copy_(out)
    elif output is not None:
        _bump_version(output)
    if state_checkpoints is not None:
        _bump_version(ck)
    return (out if output is None else output), ck


def _pinned(
    packed,
    cu: torch.Tensor,
    init: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    lower_bound: float,
    scale_f: float,
    indices: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Run whole chunks from boundary states ``init`` (updated in place) through the pinned BT = 16 engine kernel."""
    from .prefill_bt16 import run_kda_engine

    q, k, v, g, beta = packed
    HV = int(v.shape[1])
    total_tokens = int(v.shape[0])
    out = torch.empty(1, total_tokens, HV, HEAD_DIM, dtype=_IO, device=v.device)
    run_kda_engine(
        q=q[None],
        k=k[None],
        v=v[None],
        g=g[None],
        a_log=A_log.detach().contiguous(),
        dt_bias=dt_bias.detach().reshape(HV, HEAD_DIM).contiguous(),
        beta=beta[None],
        cu_seqlens=cu.to(torch.int64).contiguous(),
        out=out,
        lower_bound=float(lower_bound),
        scale=scale_f,
        initial_state=init,
        final_state=init,
        state_indices=indices,
        seq_order=None,
    )
    _bump_version(init)
    return out[0], init


def _gathers_tokens(splits, HV: int) -> bool:
    token_bytes = sum(w for _, w, _ in splits) * HV * (4 * HEAD_DIM + 1) * 2
    segments = sum(bool(n) for sp in splits for n in sp)
    return token_bytes <= 3 * segments * HV * HEAD_DIM * HEAD_DIM * 4


def _append(
    ep: ExactPool,
    pool: torch.Tensor,
    slot_ids: torch.Tensor,
    counts: Optional[List[int]],
    lens: List[int],
    packed,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    lower_bound: float,
    scale_f: float,
    *,
    slot_list: List[int],
    cu_dev: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    dev = pool.device
    offs = [0]
    for n in lens:
        offs.append(offs[-1] + n)
    fresh = counts is None
    splits = [append_split(0 if fresh else c, n) for c, n in zip(counts or lens, lens, strict=True)]
    if fresh:
        short = [slot_list[i] for i, (_, w, _) in enumerate(splits) if not w]
        if short:
            ep.begin(pool, _upload(short, torch.int32, dev))
    rows = None
    if any(head or tail for head, _, tail in splits):
        rows = torch.empty_like(packed[2])

    def spans(pieces: List[Tuple[int, int]]) -> None:
        if any(n for _, n in pieces):
            bounds = _upload(list(zip(*pieces, strict=True)), torch.int32, dev)
            ep.span(
                pool,
                slot_ids,
                packed,
                rows,
                A_log,
                dt_bias,
                lower_bound,
                scale_f,
                starts=bounds[0],
                lens=bounds[1],
                checked=False,
            )

    spans([(offs[i], head) for i, (head, _, _) in enumerate(splits)])
    whole = [i for i, (_, w, _) in enumerate(splits) if w]
    if whole and all(head == 0 and tail == 0 for head, _, tail in splits):
        rows, _ = _pinned(
            packed,
            cu_dev if cu_dev is not None else _upload(offs, torch.int64, dev),
            pool,
            A_log,
            dt_bias,
            lower_bound,
            scale_f,
            indices=slot_ids,
        )
        ep.begin(pool, slot_ids)
    elif whole and _gathers_tokens(splits, int(pool.shape[1])):
        pieces = [(offs[i] + splits[i][0], offs[i] + splits[i][0] + splits[i][1]) for i in whole]
        src = _upload([r for a, b in pieces for r in range(a, b)], torch.int64, dev)
        cu = [0]
        for a, b in pieces:
            cu.append(cu[-1] + b - a)
        idx32 = _upload([slot_list[i] for i in whole], torch.int32, dev)
        out, _ = _pinned(
            tuple(x.index_select(0, src) for x in packed),
            _upload(cu, torch.int64, dev),
            pool,
            A_log,
            dt_bias,
            lower_bound,
            scale_f,
            indices=idx32,
        )
        rows.index_copy_(0, src, out)
        ep.begin(pool, idx32)
    elif whole:
        cuts, real = [0], []
        for head, w, tail in splits:
            for n, is_whole in ((head, False), (w, True), (tail, False)):
                if n:
                    if is_whole:
                        real.append(len(cuts) - 1)
                    cuts.append(cuts[-1] + n)
        seg = _upload(real, torch.int64, dev)
        idx = slot_ids.long().index_select(0, _upload(whole, torch.int64, dev))
        init = torch.zeros((len(cuts) - 1, *pool.shape[1:]), dtype=pool.dtype, device=dev)
        init.index_copy_(0, seg, pool.index_select(0, idx))
        full, final = _pinned(
            packed,
            _upload(cuts, torch.int64, dev),
            init,
            A_log,
            dt_bias,
            lower_bound,
            scale_f,
        )
        heads = [r for i, (head, _, _) in enumerate(splits) for r in range(offs[i], offs[i] + head)]
        if heads:
            hsrc = _upload(heads, torch.int64, dev)
            full.index_copy_(0, hsrc, rows.index_select(0, hsrc))
        rows = full
        pool.index_copy_(0, idx, final.index_select(0, seg))
        ep.begin(pool, idx.to(torch.int32))
    spans([(offs[i] + head + w, tail) for i, (head, w, tail) in enumerate(splits)])
    if rows is None:
        raise RuntimeError("an append call without rows")
    return rows


def _accepted(num_accepted_tokens, N: int, device: torch.device) -> torch.Tensor:
    t = num_accepted_tokens
    if not isinstance(t, torch.Tensor) or t.dtype != torch.int32 or t.ndim != 1 or t.numel() != N or t.device != device:
        shape = tuple(t.shape) if isinstance(t, torch.Tensor) else type(t).__name__
        raise _unsupported(
            f"num_accepted_tokens {shape}",
            f"an int32 [{N}] tensor on the inputs' device (one count per sequence)",
        )
    return t.contiguous()


def _verify(
    q,
    k,
    v,
    g,
    beta,
    *,
    A_log,
    dt_bias,
    initial_state,
    lower_bound,
    scale,
    ssm_state_indices,
    num_accepted_tokens,
    output,
    checked: Optional[Tuple[int, int]] = None,
) -> torch.Tensor:
    if checked is None:
        H, HV = _check_inputs(q, k, v, g, beta)
        _check_params(A_log, dt_bias, lower_bound, HV)
        _require_runtime(q.device)
        for t in (k, v, g, beta, A_log, dt_bias):
            if t.device != q.device:
                raise _unsupported("inputs on several devices", "one device")
    else:
        H, HV = checked
    dev = q.device
    scale_f = _scale(scale)
    _check_pool(initial_state, HV, dev)
    N, T = q.shape[:2]
    if N == 0 or T == 0:
        raise _unsupported("an empty call", "at least one token per sequence")
    if T > CHUNK:
        raise _unsupported(
            f"a verify of {T} tokens per sequence",
            f"at most {CHUNK} (a verify crosses one chunk boundary at most); longer appends are kimi_delta_attention_extend_forward",
        )
    S = int(initial_state.shape[0])
    if isinstance(ssm_state_indices, torch.Tensor) and ssm_state_indices.ndim == 2:
        raise _unsupported(
            f"ssm_state_indices of shape {tuple(ssm_state_indices.shape)}",
            f"int32 [{N}]: one slot per sequence (the class keeps the drafts next to the pool, not in checkpoint slots)",
        )
    slot_ids = _slot_ids(ssm_state_indices, N, dev, S)
    accepted = None if num_accepted_tokens is None else _accepted(num_accepted_tokens, N, dev)
    if output is not None:
        if (
            not isinstance(output, torch.Tensor)
            or output.numel() != v.numel()
            or output.shape[-2:] != v.shape[-2:]
            or output.dtype != _IO
            or not output.is_contiguous()
            or output.device != dev
        ):
            raise _unsupported(
                "an output of another size, dtype, layout or device than v",
                "a contiguous bf16 output of v's size on the inputs' device",
            )
        if output.requires_grad:
            raise _unsupported("an output that requires grad", "a plain buffer")
        _refuse_inference(output, "output")
        lo, hi = output.data_ptr(), initial_state.data_ptr()
        if lo < hi + initial_state.numel() * 4 and hi < lo + output.numel() * 2:
            raise _unsupported(
                "an output that shares memory with the state pool",
                "an output buffer of its own",
            )
    with torch.cuda.device(dev):
        ep = get_pool(initial_state)
        packed = _pack(q, k, v, g, beta, H, HV)
        rows = torch.empty_like(packed[2]) if output is None else output.view(N * T, HV, HEAD_DIM)
        ep.verify(
            initial_state,
            slot_ids,
            accepted,
            packed,
            rows,
            A_log,
            dt_bias,
            lower_bound,
            scale_f,
            T,
            caller_output=output is not None,
        )
    if output is not None:
        _bump_version(output)
    return rows


def kimi_delta_attention_forward(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    A_log: Optional[torch.Tensor] = None,
    dt_bias: Optional[torch.Tensor] = None,
    scale: Optional[float] = None,
    initial_state: Optional[torch.Tensor] = None,
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = True,
    use_gate_in_kernel: bool = True,
    lower_bound: Optional[float] = -5.0,
    cu_seqlens: Optional[torch.Tensor] = None,
    ssm_state_indices: Optional[torch.Tensor] = None,
    num_spec_tokens: Optional[int] = None,
    num_accepted_tokens: Optional[torch.Tensor] = None,
    output: Optional[torch.Tensor] = None,
    beta_is_logit: bool = True,
    state_checkpoints: Optional[torch.Tensor] = None,
    checkpoint_cu_starts: Optional[torch.Tensor] = None,
    checkpoint_every_n_tokens: int = 0,
    *,
    batch_invariant: bool = False,
    cu_seqlens_host: Optional[_HostInts] = None,
    ssm_state_indices_host: Optional[_HostInts] = None,
) -> TupleDict:
    """Batch-invariant recurrent Kimi Delta Attention forward (class ``kda.bf16.c16``).

    Supports stateful pool execution (``initial_state`` FP32 ``[S, H, 128, 128]``
    updated in place across prefill, chunked prefill cut at multiples of 16,
    single-token decode, and speculative ``num_spec_tokens`` verify) as well as
    stateless whole-sequence execution (``initial_state=None``, with optional
    ``checkpoint_every_n_tokens=16`` writing BF16 or FP32 ``state_checkpoints``).

    For eager pool prefill and decode, ``cu_seqlens_host`` (N + 1 packed offsets)
    and ``ssm_state_indices_host`` (N distinct pool slots) can each replace or
    accompany the corresponding device tensor. Pass a 1-D int32/int64 CPU tensor
    or a list or tuple of Python integers. The host values take precedence.
    Stateless calls, speculative verify and CUDA graph capture ignore an offset
    hint paired with device offsets and reject host-only offsets and host slots.

    Only ``batch_invariant=True`` is served here; :func:`cudnn.linear_attention.kimi_delta_attention`
    serves the other Kimi Delta Attention paths.

    Returns:
        ``TupleDict`` unpacking as ``(output, final_state)`` (or
        ``(output, None, state_checkpoints)`` when ``checkpoint_every_n_tokens=16``).
    """
    require_batch_invariant(batch_invariant)
    # False and integer 0 ask for no speculative decode, matching FlashInfer's neutral arguments.
    if isinstance(num_spec_tokens, int) and num_spec_tokens == 0:
        num_spec_tokens = None
    if num_spec_tokens is None and isinstance(num_accepted_tokens, int) and num_accepted_tokens == 0:
        num_accepted_tokens = None
    if num_spec_tokens is None and num_accepted_tokens is not None:
        raise _unsupported(
            "num_accepted_tokens without num_spec_tokens",
            "num_spec_tokens >= 1 or kimi_delta_attention_accept_tokens",
        )
    if not (use_qk_l2norm_in_kernel and use_gate_in_kernel and beta_is_logit):
        raise _unsupported(
            "use_qk_l2norm_in_kernel=False, use_gate_in_kernel=False or beta_is_logit=False",
            "the fused contract (in-kernel Q / K l2-norm, gate and beta sigmoid)",
        )
    H, HV = _check_inputs(q, k, v, g, beta)
    _check_params(A_log, dt_bias, lower_bound, HV)
    _require_runtime(q.device)
    dev = q.device
    for t in (k, v, g, beta, A_log, dt_bias):
        if t.device != dev:
            raise _unsupported("inputs on several devices", "one device")
    scale_f = _scale(scale)

    B, T = q.shape[:2]
    if B == 0 or T == 0:
        raise _unsupported("an empty call", "at least one token")
    if cu_seqlens_host is not None or ssm_state_indices_host is not None:
        with torch.cuda.device(dev):
            if initial_state is None or num_spec_tokens is not None or torch.cuda.is_current_stream_capturing():
                if ssm_state_indices_host is not None or cu_seqlens is None:
                    raise _unsupported("ssm_state_indices_host or unpaired cu_seqlens_host", "eager prefill or decode on a state pool")
                # A general caller may always forward an offset hint alongside device offsets.
                cu_seqlens_host = None
    if B != 1 and (cu_seqlens is not None or cu_seqlens_host is not None):
        raise _unsupported(f"cu_seqlens with a batch of {B}", "[1, total_tokens, ...] inputs")
    if cu_seqlens is not None and (
        not isinstance(cu_seqlens, torch.Tensor)
        or cu_seqlens.ndim != 1
        or cu_seqlens.numel() < 2
        or cu_seqlens.device != dev
        or cu_seqlens.dtype not in (torch.int32, torch.int64)
    ):
        raise _unsupported("a malformed cu_seqlens", "a 1-D integer [N + 1] CUDA tensor")
    offsets = None
    if cu_seqlens_host is not None:
        offsets = _host_ints(cu_seqlens_host, "cu_seqlens_host")
        if len(offsets) < 2 or (cu_seqlens is not None and len(offsets) != cu_seqlens.numel()):
            raise _unsupported("cu_seqlens_host length", "N + 1 offsets matching cu_seqlens when supplied")
        _check_offsets(offsets, T)
        N = len(offsets) - 1
    elif cu_seqlens is not None:
        N = int(cu_seqlens.numel()) - 1
    else:
        N = B
    decode = B * T == N

    if num_spec_tokens is not None:
        if isinstance(num_spec_tokens, bool) or not isinstance(num_spec_tokens, int) or num_spec_tokens < 1:
            raise _unsupported(f"num_spec_tokens={num_spec_tokens!r}", "an integer of at least 1")
        per_seq = 1 + num_spec_tokens
        if N * per_seq != B * T:
            raise _unsupported(
                f"{B * T} tokens for {N} sequences with num_spec_tokens={num_spec_tokens}",
                f"{per_seq} tokens per sequence (the cu_seqlens of a verify are taken as that stride, unread)",
            )
        if initial_state is None:
            raise _unsupported("a verify without initial_state", "an fp32 state pool the caller keeps")
        if state_checkpoints is not None or checkpoint_cu_starts is not None or checkpoint_every_n_tokens:
            raise _unsupported(
                "state checkpoints with a verify",
                "the call without initial_state (whole sequences from the zero state)",
            )
        rows = _verify(
            *(t.reshape(N, per_seq, *t.shape[2:]) for t in (q, k, v, g, beta)),
            A_log=A_log,
            dt_bias=dt_bias,
            initial_state=initial_state,
            lower_bound=lower_bound,
            scale=scale_f,
            ssm_state_indices=ssm_state_indices,
            num_accepted_tokens=num_accepted_tokens,
            output=output,
            checked=(H, HV),
        )
        out = output if output is not None else rows.view(v.shape)
        return TupleDict(output=out, final_state=initial_state if output_final_state else None)

    if initial_state is None:
        with torch.cuda.device(dev):
            out, ck = _stateless(
                (q, k, v, g, beta),
                A_log,
                dt_bias,
                lower_bound,
                scale_f,
                cu_seqlens,
                output,
                dict(
                    ssm_state_indices=ssm_state_indices,
                    output_final_state=output_final_state,
                ),
                (state_checkpoints, checkpoint_cu_starts, checkpoint_every_n_tokens),
            )
        if ck is None:
            return TupleDict(output=out, final_state=None)
        return TupleDict(output=out, final_state=None, state_checkpoints=ck)

    for name, value in (
        ("state_checkpoints", state_checkpoints),
        ("checkpoint_cu_starts", checkpoint_cu_starts),
        ("checkpoint_every_n_tokens", checkpoint_every_n_tokens or None),
    ):
        if value is not None:
            raise _unsupported(
                f"{name} with a state pool",
                "the call without initial_state (whole sequences from the zero state)",
            )

    _check_pool(initial_state, HV, dev)
    with torch.cuda.device(dev):
        if not decode and torch.cuda.is_current_stream_capturing():
            # Prefill splits the packed rows on the host. Capturing these temporary offsets would freeze the split.
            raise _unsupported("a pool prefill inside a CUDA graph capture", "eager prefill or captured decode")
        S = int(initial_state.shape[0])
        _check_slot_ids(ssm_state_indices, N, dev, S)
        slot_list = None
        if ssm_state_indices_host is not None:
            slot_list = _host_ints(ssm_state_indices_host, "ssm_state_indices_host")
            if len(slot_list) != N:
                raise _unsupported("ssm_state_indices_host length", f"{N} slots")
            _checked_slots(slot_list, S)
        if output is not None:
            _check_output(output, v)
            if output.requires_grad:
                raise _unsupported("an output that requires grad", "a plain buffer")
            _refuse_inference(output, "output")
            lo, hi = output.data_ptr(), initial_state.data_ptr()
            if lo < hi + initial_state.numel() * 4 and hi < lo + output.numel() * 2:
                raise _unsupported(
                    "an output that shares memory with the state pool",
                    "an output buffer of its own",
                )
        ep = get_pool(initial_state)
        if slot_list is not None:
            slot_ids = _upload(slot_list, torch.int32, dev)
        elif ssm_state_indices is None:
            slot_ids = ep.default_slots(N)
        else:
            slot_ids = ssm_state_indices.contiguous()

        if decode:
            out = output
            if out is None:
                out = torch.empty_like(v, memory_format=torch.contiguous_format)
            rows = out.view(N, HV, HEAD_DIM)
            try:
                ep.step(
                    initial_state,
                    slot_ids,
                    q.reshape(N, H, HEAD_DIM).contiguous(),
                    k.reshape(N, H, HEAD_DIM).contiguous(),
                    v.reshape(N, HV, HEAD_DIM).contiguous(),
                    g.reshape(N, HV, HEAD_DIM).contiguous(),
                    beta.reshape(N, HV).contiguous(),
                    A_log,
                    dt_bias,
                    lower_bound,
                    scale_f,
                    rows,
                    checked=False,
                )
            except RuntimeError as e:
                if MISALIGNED_MSG not in str(e):
                    raise
                raise _unsupported(
                    "a decode input that does not start at a 16-byte boundary (4 bytes for v)",
                    "aligned q / k / v rows (the step loads them 16 and 4 bytes at a time, without a copy)",
                ) from e
            if output is not None:
                _bump_version(output)
            return TupleDict(output=out, final_state=initial_state if output_final_state else None)

        packed = _pack(q, k, v, g, beta, H, HV)
        cu_dev = None
        if offsets is None and cu_seqlens is not None:
            offsets = cu_seqlens.tolist()
            _check_offsets(offsets, T)
            if cu_seqlens.dtype == torch.int64 and cu_seqlens.is_contiguous():
                cu_dev = cu_seqlens
        lens = [T] * N if offsets is None else [b - a for a, b in zip(offsets, offsets[1:], strict=False)]
        if slot_list is None:
            slot_list = list(range(N)) if ssm_state_indices is None else _checked_slots(slot_ids.tolist(), S)
        rows = _append(
            ep,
            initial_state,
            slot_ids,
            None,
            lens,
            packed,
            A_log,
            dt_bias,
            lower_bound,
            scale_f,
            slot_list=slot_list,
            cu_dev=cu_dev,
        )
        if output is not None:
            output.view(-1, HV, HEAD_DIM).copy_(rows)
            out = output
        else:
            out = rows.view(v.shape)
    return TupleDict(output=out, final_state=initial_state if output_final_state else None)


def kimi_delta_attention_extend_forward(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    *,
    batch_invariant: bool = False,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    initial_state: torch.Tensor,
    lower_bound: float = -5.0,
    scale: Optional[float] = None,
    ssm_state_indices: Optional[torch.Tensor] = None,
) -> TupleDict:
    """Append ``T`` tokens per sequence ``[N, T, HV, 128]`` to each slot's open chunk.

    Unlike :func:`kimi_delta_attention_forward` where ``[N, T > 1]``
    starts a fresh prefill from the slot's boundary state, ``extend`` preserves
    each slot's open-chunk rows so row ``t`` at position ``p`` matches row
    ``p + t`` of a full prefill bit for bit. Calls with ``T < 32`` and default
    ``ssm_state_indices=None`` execute in a single device launch and are CUDA
    graph capturable.

    Returns:
        ``TupleDict`` unpacking as ``(output,)`` with ``output`` BF16 ``[N, T, HV, 128]``.
    """
    require_batch_invariant(batch_invariant)
    H, HV = _check_inputs(q, k, v, g, beta)
    _check_params(A_log, dt_bias, lower_bound, HV)
    _require_runtime(q.device)
    for t in (k, v, g, beta, A_log, dt_bias):
        if t.device != q.device:
            raise _unsupported("inputs on several devices", "one device")
    _check_pool(initial_state, HV, q.device)
    scale_f = _scale(scale)
    N, T = q.shape[:2]
    if N == 0 or T == 0:
        raise _unsupported("an empty call", "at least one token per sequence")
    S = int(initial_state.shape[0])
    with torch.cuda.device(q.device):
        slot_ids = _slot_ids(ssm_state_indices, N, q.device, S)
        slot_list = list(range(N)) if ssm_state_indices is None else _checked_slots(slot_ids.tolist(), S)
        ep = get_pool(initial_state)
        packed = _pack(q, k, v, g, beta, H, HV)
        if T < 2 * CHUNK:
            rows = torch.empty_like(packed[2])
            ep.span(
                initial_state,
                slot_ids,
                packed,
                rows,
                A_log,
                dt_bias,
                lower_bound,
                scale_f,
                stride=T,
                checked=False,
            )
            return TupleDict(output=rows.view(v.shape))
        rows = _append(
            ep,
            initial_state,
            slot_ids,
            ep.counts(initial_state, slot_list),
            [T] * N,
            packed,
            A_log,
            dt_bias,
            lower_bound,
            scale_f,
            slot_list=slot_list,
        )
    return TupleDict(output=rows.view(v.shape))


def kimi_delta_attention_verify_forward(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    *,
    batch_invariant: bool = False,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    initial_state: torch.Tensor,
    lower_bound: float = -5.0,
    scale: Optional[float] = None,
    ssm_state_indices: Optional[torch.Tensor] = None,
    num_accepted_tokens: Optional[torch.Tensor] = None,
    output: Optional[torch.Tensor] = None,
) -> TupleDict:
    """Multi-token speculative verify of ``[N, T, HV, 128]`` (``1 <= T <= 16``) for class ``kda.bf16.c16``.

    Settles any pending verify on the active slots using ``num_accepted_tokens``
    (``None`` keeps all previous rows), records the slot state/rows that the new
    draft span may overwrite, and appends ``T`` tokens per sequence in two
    host-read-free launches (CUDA graph capturable after one eager verify on the pool).

    Returns:
        ``TupleDict`` unpacking as ``(output,)`` with ``output`` BF16 ``[N, T, HV, 128]``.
    """
    require_batch_invariant(batch_invariant)
    rows = _verify(
        q,
        k,
        v,
        g,
        beta,
        A_log=A_log,
        dt_bias=dt_bias,
        initial_state=initial_state,
        lower_bound=lower_bound,
        scale=scale,
        ssm_state_indices=ssm_state_indices,
        num_accepted_tokens=num_accepted_tokens,
        output=output,
    )
    out = output if output is not None else rows.view(v.shape)
    return TupleDict(output=out)


def kimi_delta_attention_accept_tokens(
    initial_state: torch.Tensor,
    num_accepted_tokens: Optional[torch.Tensor],
    *,
    ssm_state_indices: Optional[torch.Tensor] = None,
) -> None:
    """Settle the latest speculative verify on each listed slot keeping ``num_accepted_tokens[i]`` rows."""
    if not isinstance(initial_state, torch.Tensor):
        raise TypeError("initial_state must be a torch.Tensor")
    _require_runtime(initial_state.device)
    HV = int(initial_state.shape[1]) if initial_state.ndim == 4 else 0
    _check_pool(initial_state, HV, initial_state.device)
    dev = initial_state.device
    S = int(initial_state.shape[0])
    if ssm_state_indices is not None:
        if not isinstance(ssm_state_indices, torch.Tensor):
            raise TypeError("ssm_state_indices must be a torch.Tensor")
        N = ssm_state_indices.numel()
    elif num_accepted_tokens is not None:
        if not isinstance(num_accepted_tokens, torch.Tensor):
            raise TypeError("num_accepted_tokens must be a torch.Tensor")
        N = num_accepted_tokens.numel()
    else:
        N = S
    if N == 0:
        raise _unsupported("an empty call", "at least one slot")
    with torch.cuda.device(dev):
        slot_ids = _slot_ids(ssm_state_indices, N, dev, S)
        accepted = None if num_accepted_tokens is None else _accepted(num_accepted_tokens, N, dev)
        get_pool(initial_state).settle(initial_state, slot_ids, accepted, 0)


def kimi_delta_attention_reset_state(
    initial_state: torch.Tensor,
    ssm_state_indices: Optional[torch.Tensor] = None,
) -> None:
    """Reset ``ssm_state_indices`` (or all slots when ``None``) in ``initial_state`` to chunk boundaries."""
    if not isinstance(initial_state, torch.Tensor):
        raise TypeError("initial_state must be a torch.Tensor")
    _require_runtime(initial_state.device)
    heads = int(initial_state.shape[1]) if initial_state.ndim == 4 else 0
    _check_pool(initial_state, heads, initial_state.device)
    S = int(initial_state.shape[0])
    n = S if ssm_state_indices is None else ssm_state_indices.numel()
    with torch.cuda.device(initial_state.device):
        slot_ids = _slot_ids(ssm_state_indices, n, initial_state.device, S)
        _checked_slots(slot_ids.tolist(), S)
        get_pool(initial_state).begin(initial_state, slot_ids)
