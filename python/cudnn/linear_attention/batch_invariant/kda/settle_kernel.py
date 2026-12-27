# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
#
# Adapted from FlashInfer's flashinfer/batch_invariant/kda/settle_kernel.py (2cc98cb7b).

"""Record and settlement kernel for multi-token speculative verify in ``kda.bf16.c16``.

Moves bytes and updates open-row counts only (one CTA per ``(sequence, head)``,
256 threads, zero shared memory). The only floating-point instruction is
``cvt.rn.bf16x2.f32`` when restoring the BF16 boundary-state copy.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import Int32

from cudnn.frost.compiled_cache import compile_cached, template_key
from cudnn.frost.device import compute_capability, device_context

from . import ptx
from .step_kernel import (
    CH,
    D,
    NTHR,
    STAMP,
    _bf16_words,
    _fake,
    _next_count,
    _p,
    _sel,
    _sel64,
    _stamp_diff,
)

#: Per (slot, head): rows pending, count word after them, open rows before them, cached rows recorded (-1: none).
META = 4

_NAMES = (
    "state",
    "state16",
    "cnt",
    "pref",
    "Kc",
    "Kf",
    "Rc",
    "Uc",
    "Lc",
    "stamp",
    "meta",
    "vpref",
    "phist",
    "vstate",
    "vK",
    "vF",
    "vR",
    "vU",
    "vL",
)

# (live rows, their record, bytes per cached row, 16-byte pieces per thread for a whole chunk)
_ROWS = (
    ("Kc", "vK", D * 2, 1),
    ("Kf", "vF", D * 4, 2),
    ("Rc", "vR", D * 2, 1),
    ("Uc", "vU", D * 2, 1),
    ("Lc", "vL", CH * 2, 1),
)


def _not(cond):
    return _p(cond) == 0


def _copy16(dst, src, nbytes, pieces: int):
    """Copy ``nbytes`` (a multiple of 16) from ``src`` to ``dst``, issuing all loads before stores."""
    tid = ptx.thread_id()
    offs = [(tid + i * NTHR) * 16 for i in range(pieces)]
    on = [_p(u < nbytes) for u in offs]
    words = [ptx.ldg(src + Int32(u), 4, p) for u, p in zip(offs, on, strict=True)]
    for u, p, w in zip(offs, on, words, strict=True):
        ptx.stg(dst + Int32(u), w, p)


def _copy_rows(t, sh, rows, back: bool):
    """Copy the first ``rows`` cached rows of the open chunk into the record, or ``back`` from it."""
    for live, rec, row_bytes, pieces in _ROWS:
        a = ptx.At(t[live], sh, CH * row_bytes)
        b = ptx.At(t[rec], sh, CH * row_bytes)
        _copy16(a if back else b, b if back else a, rows * row_bytes, pieces)


def _restore_state(S32, S16, V32, stamp):
    """Restore recorded boundary state into the pool along with its BF16 copy and stamp."""
    tid = ptx.thread_id()
    e8 = [8 * (tid + i * NTHR) for i in range(D * D // 8 // NTHR)]
    xy = [(ptx.ldg_f(V32 + Int32(e) * 4, 4), ptx.ldg_f(V32 + Int32(e) * 4 + 16, 4)) for e in e8]
    for e, (x, y) in zip(e8, xy, strict=True):
        ptx.stg_f(S32 + Int32(e) * 4, x)
        ptx.stg_f(S32 + Int32(e) * 4 + 16, y)
        ptx.stg(S16 + Int32(e) * 2, _bf16_words(x, y))
    lt = _p(tid < STAMP)
    ptx.stg_f(stamp + Int32(tid) * 4, [ptx.ldg_f(V32 + Int32(tid) * 4, 1, lt)], lt)


def _settle(t, sh, b, n, cap, has_accepted, accepted):
    at = ptx.At
    tid = ptx.thread_id()
    S32 = at(t["state"], sh, D * D * 4)
    V32 = at(t["vstate"], sh, D * D * 4)
    pref = at(t["pref"], sh, D * 4)
    vpref = at(t["vpref"], sh, D * 4)
    cnt = at(t["cnt"], sh, 4)
    meta = at(t["meta"], sh, META * 4)
    pending, after, before, saved = (ptx.ldg(meta + 4 * i) for i in range(META))
    c0 = ptx.ldg(cnt)
    diff = _stamp_diff(S32, at(t["stamp"], sh, STAMP * 4))
    moved = (c0 < 0) | (diff != 0)
    last = at(t["phist"], sh * cap + _sel(pending > 0, pending - 1, 0), D * 4)
    live = (pending > 0) & (c0 == after) & _not(moved) & (_stamp_diff(pref, last) == 0)
    given = ptx.ldg(at(accepted, b, 4), 1, has_accepted)
    a = _sel(has_accepted != 0, _sel(given < 0, 0, given), pending)
    back = live & (a < pending)
    pos = before + a
    undo = back & (saved >= 0) & (pos < CH)
    kept = back & (a > 0)
    src = at(
        _sel64(back, _sel64(a > 0, t["phist"], t["vpref"]), t["pref"]),
        _sel(kept, sh * cap + a - 1, sh),
        D * 4,
    )
    lt_d = _p(tid < D)
    pv = ptx.ldg_f(src + Int32(tid) * 4, 1, lt_d)
    cute.arch.barrier()
    tid = ptx.thread_id()
    lt_d = _p(tid < D)
    ptx.stg_f(pref + Int32(tid) * 4, [pv], lt_d & _p(back))

    def put_back():
        _restore_state(S32, at(t["state16"], sh, D * D * 2), V32, at(t["stamp"], sh, STAMP * 4))
        _copy_rows(t, sh, saved, True)

    cutlass.if_generate(undo, put_back)
    p = _sel(back, pos & (CH - 1), _sel(moved, 0, c0 & (CH - 1)))
    c1 = _sel(back, _next_count(c0, p), c0)

    def settle_only():
        first = _p(ptx.thread_id() == 0)
        ptx.stg(meta, [0], first)
        ptx.stg(cnt, [c1], first & _p(back))

    def record():
        cute.arch.barrier()
        tid = ptx.thread_id()
        rows = p + n - CH
        ptx.stg_f(vpref + Int32(tid) * 4, [pv], _p(tid < D))

        def crossing():
            cutlass.if_generate(
                _not(undo),
                lambda: _copy16(V32, S32, Int32(D * D * 4), D * D * 4 // (16 * NTHR)),
            )
            _copy_rows(t, sh, rows, False)

        cutlass.if_generate(rows >= 0, crossing)
        tid = ptx.thread_id()
        c2 = _next_count(c1, (p + n) & (CH - 1))
        word = _sel(tid == 0, n, _sel(tid == 1, c2, _sel(tid == 2, p, _sel(rows < 0, -1, rows))))
        ptx.stg(meta + Int32(tid) * 4, [word], _p(tid < META))
        ptx.stg(cnt, [c1], _p(tid == 0) & _p(back))

    cutlass.if_generate(n <= 0, settle_only, record)


@cute.kernel
def _settle_kernel(
    slots: cute.Tensor,
    accepted: cute.Tensor,
    state: cute.Tensor,
    state16: cute.Tensor,
    cnt: cute.Tensor,
    pref: cute.Tensor,
    Kc: cute.Tensor,
    Kf: cute.Tensor,
    Rc: cute.Tensor,
    Uc: cute.Tensor,
    Lc: cute.Tensor,
    stamp: cute.Tensor,
    meta: cute.Tensor,
    vpref: cute.Tensor,
    phist: cute.Tensor,
    vstate: cute.Tensor,
    vK: cute.Tensor,
    vF: cute.Tensor,
    vR: cute.Tensor,
    vU: cute.Tensor,
    vL: cute.Tensor,
    has_accepted: Int32,
    n: Int32,
):
    bidx, _, _ = cute.arch.block_idx()
    tensors = (
        state,
        state16,
        cnt,
        pref,
        Kc,
        Kf,
        Rc,
        Uc,
        Lc,
        stamp,
        meta,
        vpref,
        phist,
        vstate,
        vK,
        vF,
        vR,
        vU,
        vL,
    )
    t = {name: x.iterator.toint() for name, x in zip(_NAMES, tensors, strict=True)}
    H = Int32(state.shape[1])
    S = Int32(state.shape[0])
    cap = Int32(phist.shape[2])
    b = bidx // H
    slot = ptx.ldg(ptx.At(slots.iterator.toint(), b, 4))
    cutlass.if_generate(
        (slot >= 0) & (slot < S),
        lambda: _settle(t, slot * H + bidx % H, b, n, cap, has_accepted, accepted.iterator.toint()),
    )


_settle_kernel.set_name_prefix("cudnn")


@cute.jit
def _settle_launch(
    slots: cute.Tensor,
    accepted: cute.Tensor,
    state: cute.Tensor,
    state16: cute.Tensor,
    cnt: cute.Tensor,
    pref: cute.Tensor,
    Kc: cute.Tensor,
    Kf: cute.Tensor,
    Rc: cute.Tensor,
    Uc: cute.Tensor,
    Lc: cute.Tensor,
    stamp: cute.Tensor,
    meta: cute.Tensor,
    vpref: cute.Tensor,
    phist: cute.Tensor,
    vstate: cute.Tensor,
    vK: cute.Tensor,
    vF: cute.Tensor,
    vR: cute.Tensor,
    vU: cute.Tensor,
    vL: cute.Tensor,
    has_accepted: Int32,
    n: Int32,
    stream: cuda.CUstream,
):
    _settle_kernel(
        slots,
        accepted,
        state,
        state16,
        cnt,
        pref,
        Kc,
        Kf,
        Rc,
        Uc,
        Lc,
        stamp,
        meta,
        vpref,
        phist,
        vstate,
        vK,
        vF,
        vR,
        vU,
        vL,
        has_accepted,
        n,
    ).launch(
        grid=[cute.size(slots.shape[0]) * cute.size(state.shape[1]), 1, 1],
        block=[NTHR, 1, 1],
        stream=stream,
    )


def _source_digest() -> str:
    pkg = Path(__file__).resolve().parent
    h = hashlib.sha256()
    for name in ("settle_kernel.py", "step_kernel.py", "cute_ext.py", "ptx.py"):
        h.update(name.encode())
        h.update((pkg / name).read_bytes())
    return h.hexdigest()[:24]


FROST_SOURCE_DIGEST = _source_digest()


def compile_settle_kernel(device: int):
    """Compile (or reload from ``compiled_cache``) ``_settle_launch`` on CUDA ordinal ``device``."""
    # The ordinal is not part of the kernel (the arch is in the options): another GPU of this part reuses the entry.
    cache_key = template_key(globals(), {k: v for k, v in locals().items() if k != "device"}, "compile_settle_kernel")
    ordinal = int(device)
    major, minor = compute_capability(ordinal)
    opts = f"--gpu-arch=sm_{major}{minor}a --enable-tvm-ffi --opt-level 3"
    bf, f32, i32 = cutlass.BFloat16, cutlass.Float32, cutlass.Int32
    rows = (_fake(bf, 4, 16), _fake(f32, 4, 16), *(_fake(bf, 4, 16) for _ in range(3)))
    with device_context(ordinal):
        stream_fake = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
        return compile_cached(
            _settle_launch,
            _fake(i32, 1, 4),
            _fake(i32, 1, 4),
            _fake(f32, 4, 16),
            _fake(bf, 4, 16),
            _fake(i32, 2, 4),
            _fake(f32, 3, 4),
            *rows,
            _fake(f32, 3, 4),
            _fake(i32, 3, 4),
            _fake(f32, 3, 4),
            _fake(f32, 4, 4),
            _fake(f32, 4, 16),
            *rows,
            Int32(0),
            Int32(0),
            stream_fake,
            cache_key=cache_key,
            symbol="cudnn_bi_kda_settle",
            options=opts,
        )
