# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
#
# Adapted from FlashInfer's flashinfer/batch_invariant/gdn/pool.py (2cc98cb7b792 + PR #10659).

"""The per-pool state of the GDN class and its placements.

An fp32 state pool ``[S, HV, 128, 128]`` passed as ``initial_state`` holds, per slot, the state at the sequence's last
64-token boundary. The class keeps next to it, keyed by the pool's storage, what the pool cannot hold: the rows of the
open chunk's solve that the step kernel caches per (slot, v-head) (the normalized keys, the log2 gates and betas, the M
and X rows of the blocked inverse, the VKS and NV rows), a bf16 copy of the boundary state and the open-row count. Two
kernels compute the class's term:

* the step kernel: one launch appends one token per slot and returns its row (:meth:`GdnPool.step`), or, in its span
  form, a run of tokens per slot (:meth:`GdnPool.span`); the 64th row of a chunk commits the next boundary state. It
  reads its count on the device, so neither form needs host metadata;
* the pinned prefill for whole chunks from a boundary (:meth:`GdnPool.extend_whole_chunks`, :meth:`GdnPool.extend`):
  one call in place that also returns the rows of the open tails and stores each sequence's last boundary state as a
  checkpoint. The tails' raw rows are kept next to the pool (one launch) and their cached rows built by one span
  launch before the slot's next step (:meth:`GdnPool.rebuild`); until then the slot's count cell is negative and a
  step launched without that rebuild (a captured graph) returns NaN rows for it.
"""

from __future__ import annotations

import functools
import threading
import weakref
from collections import OrderedDict
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from cudnn.frost import init_order

from .spec import CHUNK, CLASS, HEAD_DIM

_IO = torch.bfloat16
#: Count-cell value of the step kernel that asks for a refresh of the bf16 state copy (negative marks unbuilt rows).
STALE = 256
_POOLS: Dict[Tuple[int, int, int, torch.device], "GdnPool"] = {}
_POOLS_LOCK = threading.RLock()


class BatchInvariantUnsupportedError(ValueError):
    """Raised when an input lies outside the declared batch-invariant GDN class ``gdn.bf16.c64``."""


def unsupported(class_name: str, what: str, limit: str) -> BatchInvariantUnsupportedError:
    return BatchInvariantUnsupportedError(
        f"the class `{class_name}` does not support {what}; expected {limit}. " "The batch-invariant mode never falls back to another kernel."
    )


def byte_range(t: torch.Tensor) -> Tuple[int, int]:
    start = t.data_ptr()
    if t.is_contiguous():
        return (start, start + t.nbytes)
    if t.numel() == 0:
        return (start, start)
    extent = 1 + sum((n - 1) * s for n, s in zip(t.shape, t.stride(), strict=True) if n > 1)
    return (start, start + extent * t.element_size())


def _resolved_device(device: torch.device) -> torch.device:
    if device.type == "cuda" and device.index is None:
        return torch.device("cuda", torch.cuda.current_device())
    return device


@functools.cache
def _module():
    from .step_kernel import StepModule

    return StepModule


def pool_key(pool: torch.Tensor) -> Tuple[int, int, int, torch.device]:
    """The pool's identity: its storage, where it starts in it and its head count (a view from the same first slot is
    the same pool; a view that starts at another slot is another pool with its own open rows)."""
    return (
        pool.untyped_storage().data_ptr(),
        pool.storage_offset(),
        int(pool.shape[1]),
        _resolved_device(pool.device),
    )


def refuse_shared(name: str, buffer: torch.Tensor, others) -> None:
    """A buffer the call writes may share no memory with another argument: ``others`` are ``(name, value)`` pairs."""
    lo, hi = byte_range(buffer)
    for other_name, other in others:
        if isinstance(other, torch.Tensor) and other.device == buffer.device:
            a, b = byte_range(other)
            if lo < b and a < hi:
                raise unsupported(
                    CLASS,
                    f"{name} that shares memory with {other_name}",
                    "a buffer of its own",
                )
    if overlaps_a_pool(buffer):
        raise unsupported(
            CLASS,
            f"{name} that shares memory with a state pool of the class",
            "a buffer of its own",
        )


def overlaps_a_pool(t: torch.Tensor, exclude: Optional[torch.Tensor] = None) -> bool:
    """Whether ``t`` shares memory with any slot of a registered pool on its device (optionally excluding ``exclude``)."""
    lo, hi = byte_range(t)
    t_dev = _resolved_device(t.device)
    ex_key = pool_key(exclude) if exclude is not None else None
    with _POOLS_LOCK:
        items = list(_POOLS.items())
    for key, gp in items:
        if ex_key is not None and key == ex_key:
            continue
        if not gp._alive():
            continue
        base, offset, HV, dev = key
        start = base + 4 * offset
        end = start + 4 * gp.slots * HV * HEAD_DIM * HEAD_DIM
        if dev == t_dev and lo < end and start < hi:
            return True
    return False


def capturing(device: torch.device) -> bool:
    """Whether a CUDA graph capture is open on ``device`` (which need not be the current device)."""
    with torch.cuda.device(device.index):
        return torch.cuda.is_current_stream_capturing()


def get_pool(pool: torch.Tensor, num_q_heads: int) -> "GdnPool":
    """The class's state next to ``pool`` (created on first use for the visible slots of ``pool`` from its offset,
    shared across same-origin prefix views, and released when all storage wrappers for that allocation are freed)."""
    key = pool_key(pool)
    storage = pool.untyped_storage()
    with _POOLS_LOCK:
        gp = _POOLS.get(key)
        if gp is not None and not gp._alive(key[0]):
            _POOLS.pop(key, None)
            gp = None
        # Only a new or growing registration can overlap a second pool. Check it
        # under the registration lock so two overlapping views cannot both enter.
        if (gp is None or pool.shape[0] > gp.slots) and overlaps_a_pool(pool, exclude=pool):
            raise unsupported(CLASS, "initial_state that overlaps another state pool of the class", "disjoint state pools")
        if gp is not None:
            if int(pool.shape[0]) > gp.slots:
                raise unsupported(
                    CLASS,
                    f"a pool of {int(pool.shape[0])} slots on memory the class holds the state of {gp.slots} slots for",
                    "the pool the first call named, or a view of it",
                )
            gp._track_storage(key, storage)
            return gp
        if capturing(pool.device):
            raise RuntimeError("the first call on a pool allocates the class's state next to it: run it outside the CUDA graph" " capture")
        gp = GdnPool(int(pool.shape[0]), pool, num_q_heads)
        gp._track_storage(key, storage)
        _POOLS[key] = gp
        return gp


def _release(key, gp_ref) -> None:
    with _POOLS_LOCK:
        gp = gp_ref()
        if gp is not None and _POOLS.get(key) is gp and not gp._alive(key[0]):
            _POOLS.pop(key, None)


def _raise_if_misaligned(e: Exception) -> None:
    if "% 16 == 0" in str(e) or "Misaligned Tensor data" in str(e) or "16-byte aligned" in str(e):
        raise unsupported(
            CLASS,
            "a buffer that is not 16-byte aligned",
            "16-byte aligned inputs, output and pool",
        ) from e


def _check_aligned_16(*tensors: Optional[torch.Tensor]) -> None:
    for t in tensors:
        if t is not None and t.data_ptr() % 16:
            raise unsupported(
                CLASS,
                "a buffer that is not 16-byte aligned",
                "16-byte aligned inputs, output and pool",
            )


def _pinned(
    rows,
    cu,
    cu_cpu,
    pool,
    read_slots,
    write_slots,
    scale,
    output=None,
    checkpoints=None,
):
    """The class's term: the chunked prefill without context parallelism, from the pool's fp32 states.
    ``checkpoints = (rows, starts)`` stores 64-token boundary states in the pool rows listed (-1 skips one)."""
    from .prefill_bt64 import run_chunked_prefill_bt64

    q, k, v, g, beta = rows
    dev = _resolved_device(q.device)
    _check_aligned_16(q, k, v, pool, output)
    out = output if output is not None else torch.empty_like(v)

    pending = init_order.pending_of(dev)
    if pending:
        written = [init_order.span(out), init_order.span(pool)]
        init_order.order_behind(pending, torch.cuda.current_stream(dev), written)

    extra = {}
    if checkpoints is not None:
        extra = dict(
            checkpoint_every_n_tokens=CHUNK,
            cu_checkpoints=checkpoints[1],
            output_checkpoints=pool,
            checkpoint_state_indices=checkpoints[0],
        )
    try:
        run_chunked_prefill_bt64(
            q=q,
            k=k,
            v=v,
            g_log=g,
            beta=beta,
            output=out,
            cu_seqlens=cu,
            initial_state=pool,
            output_state=pool,
            scale=scale,
            state_indices=read_slots,
            output_state_indices=write_slots,
            **extra,
        )
    except (RuntimeError, ValueError) as e:
        _raise_if_misaligned(e)
        raise
    return out


_ZERO: Dict[Tuple[torch.device, int], Tuple[torch.Tensor, torch.Tensor, object]] = {}
#: replaced index tensors, kept so that a launch still queued on another stream never reads freed memory
_RETIRED: List[torch.Tensor] = []

_ZERO_LOCK = threading.Lock()
_INDEX: "OrderedDict[tuple, Tuple[torch.Tensor, ...]]" = OrderedDict()
_INDEX_LOCK = threading.Lock()


def index_tensors(kind: str, offs: Sequence[int], dev: torch.device, build, dtypes=(torch.int32,)):
    """Device index tensors derived from the host offsets (``build()`` returns one list per dtype), complete on the
    requesting stream and never written. The last 16 are kept, keyed by stream, so a call with the offsets of an earlier
    one copies nothing."""
    dev = _resolved_device(dev)
    stream_id = torch.cuda.current_stream(dev).cuda_stream
    key = (kind, dev, stream_id, tuple(offs))
    with _INDEX_LOCK:
        got = _INDEX.get(key)
        if got is not None:
            _INDEX.move_to_end(key)
            return got
    with torch.cuda.device(dev), torch.inference_mode(False):
        got = tuple(torch.tensor(values, dtype=dtype, device=dev) for values, dtype in zip(build(), dtypes, strict=True))
    with _INDEX_LOCK:
        _INDEX[key] = got
        while len(_INDEX) > 16:
            _INDEX.popitem(last=False)
    return got


def _grown(cached, dev: torch.device, HV: int, N: int) -> Tuple[torch.Tensor, torch.Tensor, torch.cuda.Event]:
    with torch.cuda.device(dev), torch.inference_mode(False):
        if cached is not None:
            state = cached[0]
        else:
            state = torch.zeros(1, HV, HEAD_DIM, HEAD_DIM, dtype=torch.float32, device=dev)
        skip = torch.full((max(2 * N, 64),), -1, dtype=torch.int32, device=dev)
        if cached is not None:
            _RETIRED.append(cached[1])
        ev = torch.cuda.Event()
        ev.record(torch.cuda.current_stream(dev))
    pending = init_order.pending_of(dev)
    init_order.record(pending, (state, skip))
    return state, skip, ev


def zero_state_prefill(rows, cu, offs, scale, out) -> torch.Tensor:
    """The class's term for whole sequences from the zero state: one pinned launch, no pool read or written."""
    v = rows[2]
    dev, HV, N = _resolved_device(v.device), int(v.shape[1]), len(offs) - 1
    cached = _ZERO.get((dev, HV))
    if cached is None or cached[1].numel() < N:
        with _ZERO_LOCK:
            cached = _ZERO.get((dev, HV))
            if cached is None or cached[1].numel() < N:
                cached = _ZERO[(dev, HV)] = _grown(cached, dev, HV, N)
    state, skip, ev = cached
    torch.cuda.current_stream(dev).wait_event(ev)
    if cu is None:
        (cu,) = index_tensors("cu", offs, dev, lambda: (offs,))
    return _pinned(rows, cu, list(offs), state, skip[:N], skip[:N], scale, output=out)


class GdnPool:
    def __init__(self, slots: int, pool: torch.Tensor, num_q_heads: int) -> None:
        S, HV, HQ = int(slots), int(pool.shape[1]), int(num_q_heads)
        dev = _resolved_device(pool.device)
        self.slots, self.HV, self.HQ, self.device = S, HV, HQ, dev
        self._base_ptr = pool.untyped_storage().data_ptr()
        self._storages: List[weakref.ref] = []
        self._pending = init_order.pending_of(dev)
        self._alloc_stream = torch.cuda.current_stream(dev)

        with torch.cuda.device(dev), torch.inference_mode(False):

            def zeros(*shape, dtype=_IO):
                return torch.zeros(shape, dtype=dtype, device=dev)

            self.kn = zeros(S, CHUNK, HV, HEAD_DIM)
            self.state_bf16 = zeros(S, HV, HEAD_DIM, HEAD_DIM)
            self.cnt = torch.full((S, HV), STALE, dtype=torch.int32, device=dev)
            self.ring_l = zeros(S, HV, CHUNK, dtype=torch.float32)
            self.ring_b = zeros(S, HV, CHUNK, dtype=torch.float32)
            self.m_rows = zeros(S, HV, CHUNK, CHUNK)
            self.x_rows = zeros(S, HV, CHUNK, CHUNK)
            self.vks_rows = zeros(S, HV, CHUNK, HEAD_DIM)
            self.nv_rows = zeros(S, HV, CHUNK, HEAD_DIM)
            #: the ``prefix_lens`` of a call whose sequences all start at a chunk boundary
            self.zero_prefix = zeros(S, dtype=torch.int32)
            self.default_slots = torch.arange(S, dtype=torch.int32, device=dev)
            self._empty_i32 = torch.empty((0,), dtype=torch.int32, device=dev)
            self._no_out = torch.empty((0, HV, HEAD_DIM), dtype=_IO, device=dev)

        init_order.record(
            self._pending,
            (
                self.kn,
                self.state_bf16,
                self.cnt,
                self.ring_l,
                self.ring_b,
                self.m_rows,
                self.x_rows,
                self.vks_rows,
                self.nv_rows,
                self.zero_prefix,
                self.default_slots,
            ),
        )
        #: slot -> open rows a prefill left for the next step to build (their raw rows are in ``_hist``)
        self.pending: Dict[int, int] = {}
        self._hist: Optional[Tuple[torch.Tensor, ...]] = None
        self._hist_stream: Optional[torch.cuda.Stream] = None
        # Compile the step/span/stash kernels outside graph capture.
        _module().load(dev)

    def _alive(self, expected_ptr: Optional[int] = None) -> bool:
        ptr = self._base_ptr if expected_ptr is None else expected_ptr
        kept = []
        alive = False
        for ref in self._storages:
            st = ref()
            if st is not None and st.data_ptr() == ptr:
                kept.append(ref)
                alive = True
        self._storages = kept
        return alive

    def _track_storage(self, key, storage) -> None:
        for ref in self._storages:
            if ref() is storage:
                return
        self._storages.append(weakref.ref(storage))
        weakref.finalize(storage, _release, key, weakref.ref(self))

    def _side(self):
        return (
            self.state_bf16,
            self.cnt,
            self.ring_l,
            self.ring_b,
            self.kn,
            self.m_rows,
            self.x_rows,
            self.vks_rows,
            self.nv_rows,
        )

    def _order_and_retain(self, *tensors: torch.Tensor, internal: Sequence[torch.Tensor] = ()) -> None:
        stream = torch.cuda.current_stream(self.device.index)
        if self._pending:
            init_order.order_behind(self._pending, stream, (init_order.span(t) for t in tensors))
        # The allocator already tracks the allocation stream. History may have
        # been allocated later on a different stream, so check both origins.
        if stream == self._alloc_stream and (self._hist_stream is None or self._hist_stream == stream):
            return
        for t in internal:
            if t.numel():
                t.record_stream(stream)

    def _idx(self, values, dtype=torch.int32) -> torch.Tensor:
        with torch.cuda.device(self.device), torch.inference_mode(False):
            return torch.as_tensor(np.asarray(values), dtype=dtype, device=self.device)

    def default_slots_slice(self, n: int) -> torch.Tensor:
        self._order_and_retain(self.default_slots, internal=(self.default_slots,))
        return self.default_slots[:n]

    def zero_prefix_slice(self, n: int) -> torch.Tensor:
        self._order_and_retain(self.zero_prefix, internal=(self.zero_prefix,))
        return self.zero_prefix[:n]

    def empty_cu(self) -> torch.Tensor:
        return self._empty_i32

    def _ensure_hist(self, rows: Tuple[torch.Tensor, ...]) -> Tuple[torch.Tensor, ...]:
        if self._hist is None:
            n = self.slots * CHUNK
            with torch.cuda.device(self.device), torch.inference_mode(False):
                hist = tuple(torch.zeros((n, *x.shape[1:]), dtype=x.dtype, device=self.device) for x in rows)
            init_order.record(self._pending, hist)
            self._hist = hist
            self._hist_stream = torch.cuda.current_stream(self.device)
        return self._hist

    def stash(self, slots, starts, ends, slot_list, tails, packed, pool) -> None:
        """Keep rows ``[starts[i], ends[i])`` of ``packed``, the open tail a prefill left in ``slots[i]``, for
        :meth:`rebuild`; a slot without a tail is marked for a refresh of its bf16 state copy."""
        rows = packed[1:]
        hist = self._ensure_hist(rows)
        self._order_and_retain(self.cnt, *hist, internal=(self.cnt, *hist))
        _module().stash(*rows, slots, starts, ends, pool, self.cnt, *hist)
        for slot, n in zip(slot_list, tails, strict=True):
            if n:
                self.pending[slot] = n
            else:
                self.pending.pop(slot, None)

    def rebuild(self, pool: torch.Tensor) -> None:
        """Build the cached rows of every pending tail ``pool`` can address (a shorter view leaves the others pending):
        one span launch over the kept rows, which skips a slot whose count cell no longer marks it (a later call
        restarted it)."""
        if not self.pending:
            return
        limit = int(pool.shape[0])
        work = [(s, n) for s, n in self.pending.items() if s < limit]
        if not work:
            return
        if capturing(self.device):
            raise RuntimeError("a slot of this pool holds a prefill's open tail: run the first call after the prefill outside the" " CUDA graph capture")
        m = self._idx(
            [
                [s for s, _ in work],
                [s * CHUNK for s, _ in work],
                [s * CHUNK + n for s, n in work],
            ]
        )
        k, v, g, beta = self._hist
        self._order_and_retain(k, v, g, beta, internal=(k, v, g, beta))
        self.span(
            pool,
            m[0],
            m[1],
            m[2],
            self.zero_prefix_slice(len(work)),
            (k, k, v, g, beta),
            1.0,
            self._no_out,
        )
        for s, _ in work:
            del self.pending[s]

    def step(self, pool, slots, q, k, v, g, beta, scale, out) -> None:
        """One token per slot: ``out[i]`` is the row of ``slots[i]``'s sequence at its position."""
        self.rebuild(pool)
        _check_aligned_16(q, k, v, out, pool)
        side = self._side()
        self._order_and_retain(out, pool, slots, *side, internal=side)
        try:
            _module().step(q, k, v, g, beta, slots, out, pool, *side, scale)
        except RuntimeError as e:
            _raise_if_misaligned(e)
            raise

    def span(self, pool, slots, starts, ends, prefix, packed, scale, out) -> None:
        """Rows ``[starts[i], ends[i])`` of ``packed`` appended to ``slots[i]`` in one launch (int32 or int64 offsets/prefix).
        ``prefix[i] % 64`` must be the slot's open-row count, or 0 to start from the slot's state as a chunk boundary;
        the rows of a slot that holds another count are NaN and the slot is left as it was. An empty run at a boundary
        only marks the bf16 state copy for a refresh."""
        q, k, v, g, beta = packed
        _check_aligned_16(q, k, v, out if out.numel() else None, pool)
        side = self._side()
        self._order_and_retain(out, pool, slots, starts, ends, prefix, *side, internal=side)
        try:
            _module().span(
                q,
                k,
                v,
                g,
                beta,
                slots,
                starts,
                ends,
                prefix,
                out,
                pool,
                *side,
                scale,
            )
        except RuntimeError as e:
            _raise_if_misaligned(e)
            raise

    def extend_whole_chunks(self, pool, slots, slot_list, offs, cu, packed, scale, out, default=False) -> None:
        """A prefill of whole chunks from the slots' states, over the caller's tensors as they are; it drops the
        pending tails of ``slot_list`` (None inside a graph capture, where the slots are checked on device)."""
        if cu is None:
            (cu,) = index_tensors("cu", offs, self.device, lambda: (offs,))
        _pinned(packed, cu, list(offs), pool, slots, slots, scale, output=out)
        n_seqs = len(offs) - 1
        if default:
            self._order_and_retain(self.cnt, internal=(self.cnt,))
            with torch.cuda.device(self.device), torch.inference_mode(False):
                self.cnt[:n_seqs].fill_(STALE)
        elif slot_list is not None:
            self._order_and_retain(self.cnt, internal=(self.cnt,))
            with torch.cuda.device(self.device), torch.inference_mode(False):
                self.cnt.index_fill_(0, slots.long(), STALE)
        else:
            # Captured whole-chunk prefill: mark STALE in-kernel with [0, int(pool.shape[0])) bounds, no allocation.
            z = self.zero_prefix_slice(n_seqs)
            rows = packed[1:]
            self._order_and_retain(self.cnt, slots, z, internal=(self.cnt, self.zero_prefix))
            _module().stash(*rows, slots, z, z, pool, self.cnt, *rows)
        init_order.record(self._pending, (self.cnt,))
        if self.pending and slot_list is not None:
            for s in slot_list:
                self.pending.pop(s, None)

    def extend(
        self,
        pool: torch.Tensor,
        slots: torch.Tensor,
        slot_list: Sequence[int],
        counts: Sequence[int],
        offs: Sequence[int],
        cu: Optional[torch.Tensor],
        packed: Tuple[torch.Tensor, ...],
        scale,
        out: torch.Tensor,
    ) -> None:
        """Append tokens ``[offs[i], offs[i + 1])`` of ``packed`` to slot ``slot_list[i]`` (``slots`` and the int32
        offsets ``cu`` on the device), which holds ``counts[i]`` open rows; a slot at 0 starts from its state as a chunk
        boundary. ``out`` receives the rows. At least one sequence brings a whole chunk."""
        N = len(slot_list)
        if not any(counts):
            # one prefill call in place with the last boundary states as checkpoints; the tails' rows are kept
            rows, starts, tail_starts = [], [0], []
            for i, slot in enumerate(slot_list):
                chunks = (offs[i + 1] - offs[i]) // CHUNK
                rows += [-1] * (chunks - 1) + [slot] * (chunks > 0)
                starts.append(len(rows))
                tail_starts.append(offs[i] + chunks * CHUNK)
            # Immutable indices depend on both sequence boundaries and physical
            # slot order. Reuse the same bounded, per-stream cache as stateless prefill.
            (meta,) = index_tensors(
                "checkpoints",
                (*offs, *slot_list),
                self.device,
                lambda: (rows + starts + [-1] * N + tail_starts + list(offs),),
            )
            ck_rows, ck_starts, no_write, t0, cu_up = meta.split((len(rows), N + 1, N, N, N + 1))
            t1 = cu_up[1:]
            _pinned(
                packed,
                cu if cu is not None else cu_up,
                list(offs),
                pool,
                slots,
                no_write,
                scale,
                output=out,
                checkpoints=(ck_rows, ck_starts),
            )
            tails = [offs[i + 1] - t for i, t in enumerate(tail_starts)]
            self.stash(slots, t0, t1, slot_list, tails, packed, pool)
            return
        # open chunks first (to their boundary, or the whole piece), then whole chunks, then open tails
        self.rebuild(pool)
        self._order_and_retain(self.cnt, internal=(self.cnt,))
        cont = [i for i, c in enumerate(counts) if c]
        with torch.cuda.device(self.device), torch.inference_mode(False):
            held = self.cnt[:, 0].index_select(0, self._idx([slot_list[i] for i in cont], torch.int64))
        for i, h in zip(cont, held.tolist(), strict=True):
            if h != counts[i]:
                raise unsupported(
                    CLASS,
                    f"prefix_lens[{i}] at chunk row {counts[i]} on a slot holding {h} open rows",
                    "a sequence continued where its slot's open chunk ends",
                )
        pre, body, post = [], [], []
        for i, slot in enumerate(slot_list):
            c, start, end = counts[i], offs[i], offs[i + 1]
            if c:
                cut = min(end, start + CHUNK - c)
                pre.append((slot, start, cut, c))
                if cut - start < CHUNK - c:
                    continue
                start = cut
            whole = (end - start) // CHUNK * CHUNK
            if whole:
                body.append((slot, start, whole))
            if whole or end > start:
                post.append((slot, start + whole, end, 0))
        for runs in (pre, None, post):
            if runs is None:
                if body:
                    self._pinned_gathered(pool, body, packed, scale, out)
            elif runs:
                m = self._idx(np.asarray(runs).T.copy())
                self.span(pool, m[0], m[1], m[2], m[3], packed, scale, out)

    def _pinned_gathered(self, pool, segs, packed, scale, out) -> None:
        """One pinned call over whole-chunk pieces ``(slot, first row, rows)`` that do not tile the packed rows."""
        cu = [0]
        for _, _, n in segs:
            cu.append(cu[-1] + n)
        slots = self._idx([s for s, _, _ in segs])
        src = self._idx(np.concatenate([st + np.arange(n) for _, st, n in segs]), torch.int64)
        with torch.cuda.device(self.device):
            rows = tuple(x.index_select(0, src) for x in packed)
            o = _pinned(rows, self._idx(cu), cu, pool, slots, slots, scale)
            self._order_and_retain(out)
            out.index_copy_(0, src, o)
