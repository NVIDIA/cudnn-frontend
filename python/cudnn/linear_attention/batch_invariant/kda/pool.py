# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
#
# Adapted from FlashInfer's flashinfer/batch_invariant/kda/pool.py (2cc98cb7b).

"""Per-pool side state of class ``kda.bf16.c16`` and its placements.

An FP32 state pool ``[S, HV, 128, 128]`` passed as ``initial_state`` holds, per
slot, the state at the sequence's last 16-token boundary. Next to it, keyed by
the pool tensor's storage extent, ``ExactPool`` keeps what the pool itself
cannot hold: per ``(slot, head)`` the open-chunk intermediates that later rows
of the chunk depend on (decayed-inverse keys in BF16 and FP32, ``rhs`` and BF16
``update`` rows, strict-lower ``L`` rows, running log2 decay prefix), a BF16
copy of the boundary state, the open-row count word (low 4 bits hold the count,
upper bits number writes), and a stamp of the state's first FP32 values that
distinguishes a state replaced by the caller from one the class wrote.

Multi-token verify (:meth:`ExactPool.verify`) runs a span behind a ``VerifyRecord``
of what the span overwrites so :meth:`ExactPool.settle` can settle accepted
prefixes back to the exact state that single decode steps leave without
re-running a row.
"""

from __future__ import annotations

import math
import weakref
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

from cudnn.frost import init_order
from cudnn.frost.device import device_context

from .spec import CHUNK, CLASS, GATE_LOG2_E, HEAD_DIM, STAMP

_IO = torch.bfloat16
_Key = Tuple[int, int, Tuple[int, ...]]
_POOLS: Dict[_Key, Tuple["ExactPool", Any]] = {}
#: Side states an overlapping extent took over from: kept with the buffer while a captured graph may still write them.
_RETIRED: Dict[_Key, "ExactPool"] = {}

#: Message raised by step/span entries when a pointer is not aligned for vector loads.
MISALIGNED_MSG = "a tensor read 16 bytes at a time (v of a step: 4) does not start at such a boundary"


def _unsupported(what: str, expected: str) -> ValueError:
    return ValueError(f"{CLASS}: unsupported {what}; expected {expected}")


def _refuse(what: str) -> ValueError:
    return _unsupported(what, "tensors of the shapes the step kernels address")


def _release(storage: int) -> None:
    for table in (_POOLS, _RETIRED):
        for key in [k for k in list(table) if k[0] == storage]:
            table.pop(key, None)


def _own_tensors():
    return torch.inference_mode(False)


def _refuse_inference(buffer: torch.Tensor, name: str) -> None:
    if buffer.is_inference() and not torch.is_inference_mode_enabled():
        raise _unsupported(
            f"an inference tensor as {name} outside inference mode",
            "a plain buffer, or the call inside torch.inference_mode()",
        )


def _bump_version(buffer: torch.Tensor) -> None:
    if not buffer.is_inference():
        torch.autograd.graph.increment_version(buffer)


def _open(cnt: torch.Tensor) -> torch.Tensor:
    """Mask of ``(slot, head)`` cells holding open rows."""
    return (cnt >= 0) & ((cnt & (CHUNK - 1)) > 0)


def pool_key(pool: torch.Tensor) -> _Key:
    """Identity of a state pool: its storage, element offset, and shape."""
    return (pool.untyped_storage()._cdata, pool.storage_offset(), tuple(pool.shape))


def get_pool(pool: torch.Tensor) -> "ExactPool":
    """Return the ``ExactPool`` side state associated with ``pool``, creating it on first use."""
    key = pool_key(pool)
    entry = _POOLS.get(key)
    if entry is not None and not entry[1].expired():
        return entry[0]
    return _new_pool(pool, key)


def _new_pool(pool: torch.Tensor, key: _Key) -> "ExactPool":
    entry = _POOLS.get(key)
    if entry is not None and not entry[1].expired():
        return entry[0]
    with torch.cuda.device(pool.device):
        capturing = torch.cuda.is_current_stream_capturing()
    if capturing:
        raise _unsupported(
            "a pool first used inside a CUDA graph capture",
            "one eager call on the pool before the capture",
        )
    from torch.multiprocessing.reductions import StorageWeakRef

    for k in list(_POOLS):
        found = _POOLS.get(k)
        if found is not None and found[1].expired():
            _release(k[0])
    if pool.data_ptr() % 16:
        raise _unsupported(
            "a state pool that does not start at a 16-byte boundary",
            "a pool whose first element is 16-byte aligned (the kernels load 16 bytes at a time)",
        )
    first, last = key[1], key[1] + pool.numel()
    taken = []
    for other in list(_POOLS):
        storage, offset, shape = other
        if storage != key[0] or offset >= last or first >= offset + math.prod(shape):
            continue
        found = _POOLS.get(other)
        if found is None:
            continue
        tracked = found[0]
        if bool(_open(tracked.cnt).any()) or (tracked.record is not None and bool((tracked.record.meta[..., 0] > 0).any())):
            raise _unsupported(
                "a state pool that overlaps a pool of another shape or offset on the same buffer while that pool has open chunks or a verify to settle",
                "the same pool extent on every call (its open rows and its verify record are kept per extent; settle or reset the slots before another extent takes over)",
            )
        taken.append(other)
    for other in taken:
        gone = _POOLS.pop(other, None)
        if gone is not None:
            _RETIRED[other] = gone[0]
    ep = _RETIRED.pop(key, None)
    if ep is None:
        ep = ExactPool(pool)
    else:
        ep.reset_unbegun()
    storage = pool.untyped_storage()
    if not any(k[0] == key[0] for k in (*list(_POOLS), *list(_RETIRED))):
        weakref.finalize(storage, _release, key[0])
    return _POOLS.setdefault(key, (ep, StorageWeakRef(storage)))[0]


class ExactPool:
    """Per-pool open-chunk cache, boundary stamps, and optional speculative verify record."""

    record: Optional["VerifyRecord"] = None

    def __init__(self, pool: torch.Tensor) -> None:
        S, HV = int(pool.shape[0]), int(pool.shape[1])
        ordinal = torch.cuda.current_device() if pool.device.index is None else int(pool.device.index)
        dev = torch.device("cuda", ordinal)
        self.slots = S
        self.H = HV
        self.ordinal = ordinal
        self.device = dev
        self._pending = init_order.pending_of(dev)
        self._fns: dict = {}

        def zeros(*shape, dtype=_IO):
            return torch.zeros(shape, dtype=dtype, device=dev)

        with _own_tensors(), torch.cuda.device(dev):
            self._default_slots = torch.arange(S, dtype=torch.int32, device=dev)
            self.cnt = torch.full((S, HV), -1, dtype=torch.int32, device=dev)
            self.stamp = zeros(S, HV, STAMP, dtype=torch.float32)
            self.state_bf16 = zeros(S, HV, HEAD_DIM, HEAD_DIM)
            self.prefix = zeros(S, HV, HEAD_DIM, dtype=torch.float32)
            self.k_inv_rows = zeros(S, HV, CHUNK, HEAD_DIM)
            self.k_inv_f32_rows = zeros(S, HV, CHUNK, HEAD_DIM, dtype=torch.float32)
            self.rhs_rows = zeros(S, HV, CHUNK, HEAD_DIM)
            self.update_rows = zeros(S, HV, CHUNK, HEAD_DIM)
            self.l_rows = zeros(S, HV, CHUNK, CHUNK)

            self._side_tensors = (
                self._default_slots,
                self.cnt,
                self.stamp,
                self.state_bf16,
                self.prefix,
                self.k_inv_rows,
                self.k_inv_f32_rows,
                self.rhs_rows,
                self.update_rows,
                self.l_rows,
            )
            self._side_spans = tuple(init_order.span(t) for t in self._side_tensors)
            init_order.record(self._pending, self._side_tensors)

    def reset_unbegun(self) -> None:
        with _own_tensors(), torch.cuda.device(self.device):
            self.cnt.fill_(-1)
            written = [self.cnt]
            if self.record is not None:
                self.record.meta.zero_()
                written.append(self.record.meta)
            init_order.record(self._pending, tuple(written))

    def _order_side_buffers(self, *extra_written: torch.Tensor) -> None:
        if self._pending:
            stream = torch.cuda.current_stream(self.device)
            rec_spans = () if self.record is None else self.record.spans
            ranges = self._side_spans + rec_spans + tuple(init_order.span(t) for t in extra_written)
            init_order.order_behind(self._pending, stream, ranges)

    def default_slots(self, n: int) -> torch.Tensor:
        """The identity slot map may be read by prefill before the first step launch."""
        self._order_side_buffers()
        self._default_slots.record_stream(torch.cuda.current_stream(self.device))
        return self._default_slots[:n]

    def mutable(self) -> Tuple[torch.Tensor, ...]:
        """Tensors a decode step may mutate besides the pool and the newly written open-chunk row."""
        return (self.cnt, self.stamp, self.state_bf16, self.prefix)

    def _check_pool(self, pool: torch.Tensor) -> None:
        if (
            tuple(pool.shape) != (self.slots, self.H, HEAD_DIM, HEAD_DIM)
            or pool.dtype != torch.float32
            or pool.device != self.device
            or not pool.is_contiguous()
            or pool.data_ptr() % 16
        ):
            raise _refuse("a pool of another extent, layout or device than the one this state was made for")
        if pool.requires_grad:
            raise _unsupported("a state pool that requires grad", "a plain fp32 buffer")
        _refuse_inference(pool, "initial_state")

    def _check_ints(self, pool: torch.Tensor, *ids: torch.Tensor) -> None:
        for t in ids:
            if t.ndim != 1 or t.dtype != torch.int32 or t.device != pool.device or not t.is_contiguous() or t.data_ptr() % 4:
                raise _refuse("slot ids, starts or lens that are not contiguous int32 vectors on the pool's device")

    def _check(self, pool, rows: int, tokens, beta, out, A_log, dt_bias) -> None:
        H = self.H
        shape = (rows, H, HEAD_DIM)
        self._check_pool(pool)
        for t, want in (*((t, shape) for t in (*tokens, out)), (beta, (rows, H))):
            if tuple(t.shape) != want or t.dtype != _IO or t.device != pool.device or not t.is_contiguous() or t.data_ptr() % 2:
                raise _refuse(f"a token, beta or output tensor {tuple(t.shape)} {t.dtype}, not contiguous bf16 {want} on the pool's device")
        for t, n in ((A_log, H), (dt_bias, H * HEAD_DIM)):
            if t.numel() != n or t.dtype != torch.float32 or t.device != pool.device or t.data_ptr() % 4:
                raise _refuse("A_log / dt_bias that are not fp32 of the pool's head count on its device")

    def _kernel(self, name: str):
        from .step_kernel import compile_step_kernel

        fn = self._fns[name] = compile_step_kernel(name, self.ordinal)
        return fn

    def step(
        self,
        pool: torch.Tensor,
        slot_ids: torch.Tensor,
        q_t: torch.Tensor,
        k_t: torch.Tensor,
        v_t: torch.Tensor,
        g_t: torch.Tensor,
        beta_t: torch.Tensor,
        A_log: torch.Tensor,
        dt_bias: torch.Tensor,
        lower_bound: float,
        scale: float,
        out: torch.Tensor,
        checked: bool = True,
    ) -> torch.Tensor:
        """Append one token per active slot (``slot_ids`` int32 ``[B]``) and write BF16 ``[B, HV, 128]`` to ``out``."""
        if checked:
            self._check_ints(pool, slot_ids)
            self._check(pool, slot_ids.shape[0], (q_t, k_t, v_t, g_t), beta_t, out, A_log, dt_bias)
        else:
            _refuse_inference(pool, "initial_state")
        if (q_t.data_ptr() | k_t.data_ptr()) % 16 or v_t.data_ptr() % 4:
            raise RuntimeError(MISALIGNED_MSG)
        if slot_ids.numel() == 0:
            return out
        with torch.cuda.device(self.device), device_context(self.ordinal):
            self._order_side_buffers(pool, out)
            fn = self._fns.get("step") or self._kernel("step")
            fn(
                q_t,
                k_t,
                v_t,
                g_t,
                beta_t,
                slot_ids,
                out,
                pool,
                self.state_bf16,
                self.cnt,
                self.prefix,
                self.k_inv_rows,
                self.k_inv_f32_rows,
                self.rhs_rows,
                self.update_rows,
                self.l_rows,
                self.stamp,
                A_log.reshape(self.H).contiguous(),
                dt_bias.reshape(self.H, HEAD_DIM).contiguous(),
                float(scale),
                float(lower_bound) * GATE_LOG2_E * 0.5,
            )
        _bump_version(pool)
        return out

    def begin(self, pool: torch.Tensor, slots: torch.Tensor) -> None:
        """Mark ``slots`` (int32) as chunk boundaries: drop open rows and refresh stamp and BF16 state copy."""
        if slots.numel():
            self._check_ints(pool, slots)
            self._check_pool(pool)
            with torch.cuda.device(self.device), device_context(self.ordinal):
                self._order_side_buffers()
                fn = self._fns.get("begin") or self._kernel("begin")
                fn(slots, pool, self.state_bf16, self.cnt, self.stamp)
                if self.record is not None:
                    with _own_tensors():
                        self.record.meta.index_fill_(0, slots.long(), 0)
                    init_order.record(self._pending, (self.record.meta,))

    def counts(self, pool: torch.Tensor, slot_list: Sequence[int]) -> List[int]:
        """Return open-row counts of ``slot_list`` (one device read), beginning slots whose state was replaced."""
        with torch.cuda.device(self.device):
            self._order_side_buffers()
            idx = torch.as_tensor(list(slot_list), dtype=torch.int64, device=self.device)
            cur = pool[:, :, 0, :STAMP].index_select(0, idx).view(torch.int32)
            old = self.stamp.index_select(0, idx).view(torch.int32)
            fresh = self.cnt.index_select(0, idx) < 0
            moved = ((cur != old).flatten(1).any(1) | fresh.any(1)).tolist()
            self.begin(
                pool,
                torch.tensor(
                    [s for s, m in zip(slot_list, moved, strict=True) if m],
                    dtype=torch.int32,
                    device=self.device,
                ),
            )
            cells = self.cnt.index_select(0, idx) & (CHUNK - 1)
            if bool((cells != cells[:, :1]).any()):
                raise _unsupported(
                    "a slot whose heads hold different open-row counts",
                    "one sequence per slot, every head stepped together",
                )
            return cells[:, 0].tolist()

    def span(
        self,
        pool: torch.Tensor,
        slot_ids: torch.Tensor,
        packed: Tuple[torch.Tensor, ...],
        out: torch.Tensor,
        A_log: torch.Tensor,
        dt_bias: torch.Tensor,
        lower_bound: float,
        scale: float,
        *,
        starts: Optional[torch.Tensor] = None,
        lens: Optional[torch.Tensor] = None,
        stride: int = 0,
        prefix_rows: Optional[torch.Tensor] = None,
        checked: bool = True,
    ) -> None:
        """Append packed spans to ``slot_ids`` and write BF16 rows into ``out`` in one launch."""
        q, k, v, g, beta = packed
        if stride < 0 or (not stride and (starts is None or lens is None)):
            raise _refuse("a span without starts and lens or a positive stride")
        if checked:
            self._check_ints(pool, slot_ids, *(() if stride else (starts, lens)))
            if not (stride or starts.shape == lens.shape == slot_ids.shape):
                raise _refuse("starts and lens that are not one entry per sequence")
            self._check(pool, q.shape[0], (q, k, v, g), beta, out, A_log, dt_bias)
            if stride and slot_ids.shape[0] * int(stride) > q.shape[0]:
                raise _refuse("spans that leave the packed rows")
            if not stride:
                with torch.cuda.device(self.device):
                    capturing = torch.cuda.is_current_stream_capturing()
                if capturing:
                    raise _unsupported(
                        "a checked ragged span inside a CUDA graph capture",
                        "checked=False or a stride (the bounds are read on the host)",
                    )
                past = (starts < 0) | (starts.long() + lens > q.shape[0])
                if bool(((lens > 0) & past).any()):
                    raise _refuse("spans that leave the packed rows")
            if prefix_rows is not None and (
                prefix_rows.ndim != 4
                or tuple(prefix_rows.shape[:2]) != (self.slots, self.H)
                or prefix_rows.shape[3] != HEAD_DIM
                or prefix_rows.dtype != torch.float32
                or prefix_rows.device != pool.device
                or not prefix_rows.is_contiguous()
            ):
                raise _refuse("prefix_rows that is not contiguous fp32 [slots, heads, cap, 128] on the pool's device")
        else:
            _refuse_inference(pool, "initial_state")
        if (q.data_ptr() | k.data_ptr() | v.data_ptr() | g.data_ptr()) % 16:
            raise RuntimeError(MISALIGNED_MSG)
        if slot_ids.numel() == 0:
            return
        with torch.cuda.device(self.device), device_context(self.ordinal):
            self._order_side_buffers(pool, out)
            fn = self._fns.get("span") or self._kernel("span")
            fn(
                q,
                k,
                v,
                g,
                beta,
                slot_ids,
                out,
                pool,
                self.state_bf16,
                self.cnt,
                self.prefix,
                self.k_inv_rows,
                self.k_inv_f32_rows,
                self.rhs_rows,
                self.update_rows,
                self.l_rows,
                self.stamp,
                A_log.reshape(self.H).contiguous(),
                dt_bias.reshape(self.H, HEAD_DIM).contiguous(),
                slot_ids if stride else starts,
                slot_ids if stride else lens,
                self.k_inv_f32_rows if prefix_rows is None else prefix_rows,
                float(scale),
                float(lower_bound) * GATE_LOG2_E * 0.5,
                int(stride),
                0 if prefix_rows is None else int(prefix_rows.shape[2]),
            )
        _bump_version(pool)

    def verify_record(self) -> "VerifyRecord":
        """Allocate (once, outside graph capture) the pool's speculative verify record."""
        if self.record is None:
            with torch.cuda.device(self.device):
                if torch.cuda.is_current_stream_capturing():
                    raise _unsupported(
                        "a verify or a settlement first run on a pool inside a CUDA graph capture",
                        "one eager verify on the pool before the capture",
                    )
                from .settle_kernel import compile_settle_kernel

                rec = VerifyRecord(self.slots, self.H, CHUNK, self.device, self._pending)
                rec.settle = compile_settle_kernel(self.ordinal)
                self.__dict__.setdefault("record", rec)
        return self.record

    def settle(
        self,
        pool: torch.Tensor,
        slot_ids: torch.Tensor,
        accepted: Optional[torch.Tensor],
        tokens: int = 0,
    ) -> None:
        """Settle each slot's pending verify with ``accepted[i]`` rows kept and optionally record ``tokens`` new rows."""
        rec = self.record
        if rec is None:
            with torch.cuda.device(self.device):
                capturing = torch.cuda.is_current_stream_capturing()
            if capturing:
                self.verify_record()
            return
        slot_ids, accepted = (t.view(-1) if t is not None and t.ndim != 1 and t.is_contiguous() else t for t in (slot_ids, accepted))
        self._check_ints(pool, slot_ids, *(() if accepted is None else (accepted,)))
        self._check_pool(pool)
        if (
            not self.slots * self.H
            or not slot_ids.numel()
            or not 0 <= int(tokens) <= min(CHUNK, rec.cap)
            or (accepted is not None and accepted.numel() != slot_ids.numel())
        ):
            raise _refuse("a settlement on a pool without slots, without slot ids, with other counts than slot ids or with more rows than a chunk")
        with torch.cuda.device(self.device), device_context(self.ordinal):
            self._order_side_buffers(pool)
            rec.settle(
                slot_ids,
                slot_ids if accepted is None else accepted,
                pool,
                self.state_bf16,
                self.cnt,
                self.prefix,
                self.k_inv_rows,
                self.k_inv_f32_rows,
                self.rhs_rows,
                self.update_rows,
                self.l_rows,
                self.stamp,
                *rec.buffers(),
                int(accepted is not None),
                int(tokens),
            )
        if accepted is not None:
            _bump_version(pool)

    def verify(
        self,
        pool: torch.Tensor,
        slot_ids: torch.Tensor,
        accepted: Optional[torch.Tensor],
        packed: Tuple[torch.Tensor, ...],
        out: torch.Tensor,
        A_log: torch.Tensor,
        dt_bias: torch.Tensor,
        lower_bound: float,
        scale: float,
        tokens: int,
        caller_output: bool = False,
        checked: bool = True,
    ) -> None:
        """Settle pending verifies with ``accepted`` and append ``tokens`` draft rows per sequence behind a record."""
        rec = self.verify_record()
        if not (A_log.is_contiguous() and dt_bias.is_contiguous()):
            A_log, dt_bias = A_log.contiguous(), dt_bias.contiguous()
        if caller_output:
            lo = out.data_ptr()
            n = out.numel() * 2
            hi = lo + n
            q, k, v, g, beta = packed
            ids = 4 * slot_ids.numel()
            read = (
                (q, n, "q"),
                (k, n, "k"),
                (v, n, "v"),
                (g, n, "g"),
                (beta, n // HEAD_DIM, "beta"),
                (slot_ids, ids, "ssm_state_indices"),
                (slot_ids if accepted is None else accepted, ids, "num_accepted_tokens"),
                (A_log, 4 * self.H, "A_log"),
                (dt_bias, 4 * self.H * HEAD_DIM, "dt_bias"),
            )
            for t, size, name in read:
                a = t.data_ptr()
                if a < hi and lo < a + size:
                    raise _unsupported(
                        f"an output that shares memory with {name}",
                        "an output buffer of its own",
                    )
        if checked:
            q, k, v, g, beta = packed
            lower_bound, scale = float(lower_bound), float(scale)
            self._check_ints(pool, slot_ids, *(() if accepted is None else (accepted,)))
            self._check(pool, q.shape[0], (q, k, v, g), beta, out, A_log, dt_bias)
            if tokens <= 0 or slot_ids.shape[0] * int(tokens) > q.shape[0]:
                raise _refuse("spans that leave the packed rows")
            if (q.data_ptr() | k.data_ptr() | v.data_ptr() | g.data_ptr()) % 16:
                raise RuntimeError(MISALIGNED_MSG)
        if slot_ids.ndim != 1:
            raise _refuse("slot ids that are not a vector")
        self.settle(pool, slot_ids, accepted, tokens)
        self.span(
            pool,
            slot_ids,
            packed,
            out,
            A_log,
            dt_bias,
            lower_bound,
            scale,
            stride=tokens,
            prefix_rows=rec.prefix_rows,
            checked=False,
        )


class VerifyRecord:
    """Per-slot speculative verify record holding overwritten boundary state/rows and per-row decay prefixes."""

    def __init__(self, S: int, HV: int, cap: int, dev: torch.device, pending) -> None:
        self.cap = cap
        self.settle: Any = None

        def zeros(*shape, dtype=_IO):
            return torch.zeros(shape, dtype=dtype, device=dev)

        with _own_tensors():
            self.meta = zeros(S, HV, 4, dtype=torch.int32)
            self.prefix = zeros(S, HV, HEAD_DIM, dtype=torch.float32)
            self.prefix_rows = zeros(S, HV, cap, HEAD_DIM, dtype=torch.float32)
            self.state = zeros(S, HV, HEAD_DIM, HEAD_DIM, dtype=torch.float32)
            self.k_inv_rows = zeros(S, HV, CHUNK, HEAD_DIM)
            self.k_inv_f32_rows = zeros(S, HV, CHUNK, HEAD_DIM, dtype=torch.float32)
            self.rhs_rows = zeros(S, HV, CHUNK, HEAD_DIM)
            self.update_rows = zeros(S, HV, CHUNK, HEAD_DIM)
            self.l_rows = zeros(S, HV, CHUNK, CHUNK)

        bufs = self.buffers()
        self.spans = tuple(init_order.span(t) for t in bufs)
        init_order.record(pending, bufs)

    def buffers(self) -> Tuple[torch.Tensor, ...]:
        return (
            self.meta,
            self.prefix,
            self.prefix_rows,
            self.state,
            self.k_inv_rows,
            self.k_inv_f32_rows,
            self.rhs_rows,
            self.update_rows,
            self.l_rows,
        )
