# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The refusal of a ``train_states`` call's sequences past ``TRAIN_MAX_TOKENS`` tokens, on the device.

A ``train_states`` call runs the uncut plan, whose bytes are those of the call without the buffer only in front of the
anchored schedule's second boundary (the state behind it is the chain's).  This launch follows the forward's on the
stream: a sequence that reaches the boundary gets NaN in its rows of ``O``, in its ``final_state`` row and in its rows
of the buffer.  It reads the offsets itself, as the forward does, so the host knows no length; a call that cannot hold
such a sequence does not launch it.
"""

from typing import Optional

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass.cute.runtime import from_dlpack

from cudnn import cpp_launcher
from cudnn.frost.compiled_cache import compile_cached

from ..common.gdp_slot import BLOCK_TOKENS

BLOCK = 1024
BUFFERS = ("cu_seqlens", "o", "final_state", "train_states", "train_base")

train_refuse_cache = {}


@cute.jit
def fill_rows(mT: cute.Tensor, first, count, tidx, nan):
    """NaN over rows ``first .. first + count`` of ``mT`` that lie in it, this thread's share of their elements."""
    row_elems = cutlass.Int64(1)
    for extent in mT.shape[1:]:
        row_elems = row_elems * cutlass.Int64(extent)
    wide = cutlass.Int64(tidx)
    while wide < count * row_elems:
        row = first + wide // row_elems
        if (row >= cutlass.Int64(0)) and (row < cutlass.Int64(mT.shape[0])):
            rest = wide % row_elems
            at = []
            for extent in reversed(mT.shape[1:]):
                at.append((rest % cutlass.Int64(extent)).to(cutlass.Int32))
                rest = rest // cutlass.Int64(extent)
            mT[(row.to(cutlass.Int32), *reversed(at))] = nan.to(mT.element_type)
        wide = wide + cutlass.Int64(BLOCK)


@cute.kernel
def frost_gdp_train_refuse(
    mCu: cute.Tensor,
    mO: cute.Tensor,
    mFinal: Optional[cute.Tensor],
    mTrain: cute.Tensor,
    mBase: cute.Tensor,
    limit: cutlass.Int32,
    nan: cutlass.Float32,
) -> None:
    tidx = cutlass.Int32(cute.arch.thread_idx()[0])
    num_ctas = cutlass.Int32(cute.arch.grid_dim()[0])
    n_seqs = cutlass.Int32(mBase.shape[0])
    total = cutlass.Int32(mO.shape[0])
    b = cutlass.Int32(cute.arch.block_idx()[0])
    while b < n_seqs:
        # the forward's reading of the offsets: their low 32 bits
        first = cutlass.Int32(mCu[b])
        end = cutlass.Int32(mCu[b + cutlass.Int32(1)])
        # offsets that leave the call's rows name no sequence
        if (first >= cutlass.Int32(0)) and (end <= total) and (end - first > limit):
            length = cutlass.Int64(end - first)
            fill_rows(mO, cutlass.Int64(first), length, tidx, nan)
            if cutlass.const_expr(mFinal is not None):
                fill_rows(mFinal, cutlass.Int64(b), cutlass.Int64(1), tidx, nan)
            blocks = (length + cutlass.Int64(BLOCK_TOKENS - 1)) // cutlass.Int64(BLOCK_TOKENS)
            fill_rows(mTrain, cutlass.Int64(cutlass.Int32(mBase[b])), blocks, tidx, nan)
        b = b + num_ctas


frost_gdp_train_refuse.set_name_prefix("cudnn", remove_cutlass_symbol=False)


@cute.jit
def refuse_host(
    mCu: cute.Tensor,
    mO: cute.Tensor,
    mFinal: Optional[cute.Tensor],
    mTrain: cute.Tensor,
    mBase: cute.Tensor,
    limit: cutlass.Int32,
    nan: cutlass.Float32,
    num_ctas: cutlass.Int32,
    stream: cuda.CUstream,
) -> None:
    frost_gdp_train_refuse(mCu, mO, mFinal, mTrain, mBase, limit, nan).launch(grid=(num_ctas, 1, 1), block=(BLOCK, 1, 1), stream=stream)


def build_train_refuse(buffers, *, device, stream):
    """The compiled launch for the operands ``buffers`` (``BUFFERS``; ``final_state`` may be None)."""
    present = [buffers[name] for name in BUFFERS]
    disk_key = tuple((name, str(t.dtype), len(t.shape)) if t is not None else (name, None, 0) for name, t in zip(BUFFERS, present))
    key = (disk_key, int(device))
    if key not in train_refuse_cache:
        views = [from_dlpack(t, assumed_align=int(t.element_size())).mark_layout_dynamic() if t is not None else None for t in present]
        train_refuse_cache[key] = compile_cached(
            refuse_host,
            *views,
            cutlass.Int32(0),
            cutlass.Float32(0.0),
            cutlass.Int32(1),
            cuda.CUstream(int(stream)),
            cache_key=repr((__name__, disk_key)),
            symbol="frost_la_gdp_train_refuse_f16",
            options="--enable-tvm-ffi --opt-level 2",
        )
    return train_refuse_cache[key]


def run_train_refuse(compiled, buffers, *, limit, num_ctas, stream) -> None:
    cpp_launcher.launch(compiled, *(buffers[name] for name in BUFFERS), int(limit), float("nan"), int(num_ctas), cuda.CUstream(int(stream)))
